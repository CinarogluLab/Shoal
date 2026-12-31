// Rigid Vina only. One block owns four or eight
// independent poses of one ligand. The same body is compiled for both passes.
// The fixed grid entry requires full blocks; the generic entry accepts tails.
// Preserve the original full-force schedule for every larger molecule.
#if defined(SHOAL_THROUGHPUT) && MAX_ATOMS <= WIDTH && MAX_TORSIONS <= 8
#define SHOAL_REUSE_INTRA
#endif
#ifdef SHOAL_GRID_PASS
#if MAX_ATOMS <= WIDTH
extern "C" __global__ __launch_bounds__(WIDTH * SHOAL_BLOCK_POSES, 5) void relax_grid(
#else
extern "C" __global__ __launch_bounds__(WIDTH * SHOAL_BLOCK_POSES, 4) void relax_grid(
#endif
#else
extern "C" __global__ __launch_bounds__(WIDTH * SHOAL_BLOCK_POSES) void relax_batch(
#endif
    const float *initial, float *states, float2 *scores, float4 *output_coords, const float4 *base,
    const uint *membership, const int2 *axes, const float4 *unit_axes, const int *peer_offsets,
    const int *peers, const float *maps, const float4 *receptor, const int *tile_offsets,
    const int *tile_atoms, float4 origin, float inverse_spacing, int4 dims, int4 tiles,
    int requested_steps, float rate, int direct, int pose_offset, const int *jobs,
    int launch_poses) {
#ifdef SHOAL_GRID_PASS
    constexpr int exact = 0, iterations = SHOAL_GRID_STEPS;
#else
    const int exact = direct, iterations = requested_steps;
#endif
    int warp = threadIdx.y;
    int index = blockIdx.x * SHOAL_BLOCK_POSES + warp;
    if (index >= launch_poses) return;
    int lane = threadIdx.x, pose = index + pose_offset;
    const int *job = jobs + 10 * get_group_id(1);
    membership += job[6];
    if (pose >= job[2]) return;
    int atoms = job[0], torsions = job[1];
    initial += job[3];
    states += job[3];
    scores += job[4];
    if (output_coords != 0) output_coords += job[5];
    base += job[6];
    axes += job[7];
    unit_axes += job[7];
    peer_offsets += job[8];
    peers += job[9];
    int stride = 7 + torsions, parameters = 6 + torsions;
    __shared__ float pose_state[SHOAL_BLOCK_POSES][2 * (7 + MAX_TORSIONS) + MAX_PARAMETERS];
    float *p = pose_state[warp], *best = p + 7 + MAX_TORSIONS;
    float *update = best + 7 + MAX_TORSIONS;
    __shared__ float2 pose_trig[SHOAL_BLOCK_POSES][MAX_TORSIONS];
    float2 *trig = pose_trig[warp];
    __shared__ float4 pose_coords[SHOAL_BLOCK_POSES][MAX_ATOMS], pose_grads[SHOAL_BLOCK_POSES][MAX_ATOMS];
    float4 *positions = pose_coords[warp], *gradients = pose_grads[warp];
    float2 best_value = float2(INFINITY);
    float2 first = float2(0), second = float2(0);
    for (int j = lane; j < stride; j += WIDTH) p[j] = initial[pose * stride + j];

    // Atom indices are tiled in warp-width words. Each lane owns one
    // atom per tile. Never shift by a global atom index in a 32-bit word.
    constexpr int words = (MAX_ATOMS + WIDTH - 1) / WIDTH;
    static_assert(words <= 4 && MAX_PARAMETERS <= 2 * WIDTH, "Unsupported packed layout");
    uint hydro[words], donors[words], acceptors[words], memberships[words];
    int types[words];
    float radii[words];
#pragma unroll
    for (int w = 0; w < words; ++w) {
        int a = w * WIDTH + lane;
        int t = a < atoms ? (int)base[a].w : -1;
        types[w] = t;
        memberships[w] = a < atoms ? membership[a] : 0u;
        radii[w] = t >= 0 ? RADII[t] : 0.f;
        hydro[w] = __ballot_sync(0xffffffffu, hydrophobic(t));
        donors[w] = __ballot_sync(0xffffffffu, donor(t));
        acceptors[w] = __ballot_sync(0xffffffffu, acceptor(t));
    }
    // Full blocks can transpose atom work between poses. Partial blocks must
    // keep every write local to the warp and skip block-wide synchronization.
#ifdef SHOAL_GRID_PASS
    constexpr bool full_block = true;
#else
    const bool full_block =
        ((blockIdx.x + 1) * SHOAL_BLOCK_POSES <= launch_poses &&
         (blockIdx.x + 1) * SHOAL_BLOCK_POSES + pose_offset <= job[2]);
#endif
#if MAX_PARAMETERS <= 16
    // Two sets of 16 lanes per warp cover all parameters of two poses.
    int update_pose = full_block ? (warp * 2 + (lane >> 4)) : warp;
    int parameter = full_block ? ((lane & 15)) : lane;
    if (update_pose >= SHOAL_BLOCK_POSES) {
        update_pose = 0;
        parameter = 32;
    }
#else
    // Full warp per pose, revisited for the last six parameters when needed.
    int update_pose = warp, parameter = lane;
#endif
    float *updates = pose_state[update_pose] + 2 * (7 + MAX_TORSIONS);
    const float4 *local_x = pose_coords[update_pose], *local_g = pose_grads[update_pose];
#ifdef SHOAL_WIDE_STREAM
    // Each lane can own two parameters. Cache the first and last affected
    // atom for each parameter, including torsions 27 through 32. A mask
    // check inside the range also supports non-contiguous atom selections.
    int first_atom[2] = {0, 0}, end_atom[2] = {atoms, atoms};
    for (int j = parameter; j < parameters; j += WIDTH) {
        if (j < 6) continue;
        int lo = atoms, hi = 0;
        uint bit = 1u << (j - 6);
        for (int a = 0; a < atoms; ++a) {
            if (membership[a] & bit) {
                if (a < lo) lo = a;
                hi = a + 1;
            }
        }
        first_atom[j / WIDTH] = lo;
        end_atom[j / WIDTH] = hi;
    }
#else
#if MAX_ATOMS <= WIDTH
    using AtomMask = uint;
#else
    using AtomMask = unsigned long long;
#endif
    AtomMask effects = 0;
#pragma unroll
    for (int w = 0; w < words; ++w) {
        for (int a = 0; a < atoms - w * WIDTH && a < WIDTH; ++a) {
            uint word = __shfl_sync(0xffffffffu, memberships[w], a);
            if (word & (1u << ((parameter - 6) & 31)))
                effects |= AtomMask(1) << (w * WIDTH + a);
        }
    }

#endif
    // Group atoms with similar peer counts to limit divergence. Only the
    // scheduling order changes. Each atom visits peers in increasing index
    // order and writes its results back into the original reduction slot.
    __shared__ uint atom_masks[1 + 3 * words][words * WIDTH];
    __shared__ float intra_energies[SHOAL_BLOCK_POSES][MAX_ATOMS];
    constexpr int columns = WIDTH / SHOAL_BLOCK_POSES;
    int target_pose = full_block ? lane / columns : warp;
    int column = warp * columns + lane % columns;
    struct AtomWork {
        int atom, type;
        uint peers[words], hyd[words], hb[words];
    };
    AtomWork work[words];
#pragma unroll
    for (int w = 0; w < words; ++w) {
        if (!full_block || warp == 0) {
            int a = w * WIDTH + lane, t = types[w];
            uint bits[words] = {};
            if (a < atoms) {
                for (int k = peer_offsets[a]; k < peer_offsets[a + 1]; ++k) {
                    int j = peers[k];
#pragma unroll
                    for (int q = 0; q < words; ++q)
                        if (q == j / WIDTH) bits[q] |= 1u << (j % WIDTH);
                }
            }
            int degree = 0;
            uint hyd = 0, hb = 0;
            work[w].atom = a;
            work[w].type = t;
#pragma unroll
            for (int q = 0; q < words; ++q) {
                work[w].peers[q] = bits[q];
                work[w].hyd[q] = hydrophobic(t) ? hydro[q] : 0u;
                work[w].hb[q] = (donor(t) ? acceptors[q] : 0u) | (acceptor(t) ? donors[q] : 0u);
                degree += __popc(bits[q]);
                hyd |= work[w].hyd[q];
                hb |= work[w].hb[q];
            }
            if (full_block) {
                int empty = words * WIDTH - degree;
                int key = (empty / 2) * 4096 + (!!hyd + 2 * !!hb) * 1024 + empty * 32 + lane;
                int seq = w * WIDTH;
#pragma unroll
                for (int k = 0; k < WIDTH; ++k) seq += __shfl_sync(0xffffffffu, key, k) < key;
                atom_masks[0][seq] = lane + WIDTH * (t + 1);
#pragma unroll
                for (int q = 0; q < words; ++q) {
                    atom_masks[1 + 3*q][seq] = bits[q];
                    atom_masks[2 + 3*q][seq] = work[w].hyd[q];
                    atom_masks[3 + 3*q][seq] = work[w].hb[q];
                }
            }
        }
    }
    if (full_block) {
        __syncthreads();
#pragma unroll
        for (int w = 0; w < words; ++w) {
            int slot = w * WIDTH + column;
            work[w].atom = w * WIDTH + (atom_masks[0][slot] & 31);
            work[w].type = (atom_masks[0][slot] >> 5) - 1;
#pragma unroll
            for (int q = 0; q < words; ++q) {
                work[w].peers[q] = atom_masks[1 + 3*q][slot];
                work[w].hyd[q] = atom_masks[2 + 3*q][slot];
                work[w].hb[q] = atom_masks[3 + 3*q][slot];
            }
        }
    }
#ifdef SHOAL_GRID_PASS
    // Cache invariant rotation axes and pivots across all grid updates.
    __shared__ float4 pivots[MAX_TORSIONS], units[MAX_TORSIONS];
    if (lane < torsions && warp == 0) {
        pivots[lane] = base[axes[lane].x];
        units[lane] = unit_axes[lane];
    }
    __syncthreads();
    float3 fixed_point[words];
#pragma unroll
    for (int w = 0; w < words; ++w) {
        int i = lane + w * WIDTH;
        fixed_point[w] = i < atoms ? base[i].xyz() : float3(0.f);
    }
#endif
#ifdef SHOAL_REUSE_INTRA
    // The atom and target pose assigned to this lane are fixed throughout the pass.
    float3 prior = float3(0.f);
#endif
    for (int step = 0; step <= iterations; ++step) {
#ifdef SHOAL_REUSE_INTRA
#ifdef SHOAL_GRID_PASS
        const bool refresh = step % 4 == 0 || step == iterations;
#else
        // A short population can route its whole batch through this entry.
        // Match the fixed grid schedule for every complete eight-pose group
        // belonging to a fully aligned ligand, regardless of its neighbors.
        const bool refresh = exact
            ? (step % 6 == 0 || step >= iterations - 4)
            : (job[2] % 8 != 0 || step % 4 == 0 || step == iterations);
#endif
#endif
        __syncwarp();
        for (int j = lane; j < torsions; j += WIDTH) {
            float cosine;
            float sine = sincos(p[7 + j], &cosine);
            trig[j] = float2(cosine, sine);
        }
        __syncwarp();
#pragma unroll
        for (int w = 0; w < words; ++w) {
            int i = lane + w * WIDTH;
            if (i >= atoms) continue;
#ifdef SHOAL_GRID_PASS
            float3 point = fixed_point[w];
            uint mask = memberships[w];
            while (mask) {
                int j = 31 - __clz(mask);
                float3 center = pivots[j].xyz();
                point = center + turn(point - center, units[j].xyz(), trig[j]);
                mask ^= 1u << j;
            }
            point = rotate(vload4(0, p + 3), point) + vload3(0, p);
#else
            float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, p);
#endif
            positions[i] = float4(point, radii[w]);
        }
        __syncwarp();
        float2 energy = float2(0);
        {
            if (full_block) {
                __syncthreads();
            } else {
                __syncwarp();
            }
#pragma unroll
            for (int w = 0; w < words; ++w) {
                int type = work[w].type, atom = work[w].atom;
                if (atom >= MAX_ATOMS) continue;
                float4 grad = float4(0);
                float intra = 0.f;
                if (type >= 0) {
                    float4 point = pose_coords[target_pose][atom];
#ifndef SHOAL_REUSE_INTRA
                    if (exact)
                        grad = receptor_gradient(point.xyz(), type, receptor, tile_offsets, tile_atoms,
                                                 origin, inverse_spacing, dims, tiles);
                    else
                        grad = map_gradient(point.xyz(), type, maps, dims, origin, inverse_spacing);
#else
                    grad = map_gradient(point.xyz(), type, maps, dims, origin, inverse_spacing);
#ifndef SHOAL_GRID_PASS
                    if (exact && refresh)
                        grad = receptor_gradient(point.xyz(), type, receptor, tile_offsets, tile_atoms,
                                                 origin, inverse_spacing, dims, tiles);
#endif
                    if (refresh) {
                        float3 original = grad.xyz();
#endif
                        // Iterate low words first so the pair sum follows the original peer list.
#pragma unroll
                        for (int q = 0; q < words; ++q) {
                            for (uint todo = work[w].peers[q]; todo; todo &= todo - 1) {
                                int peer = __ffs(todo) - 1;
                                float4 other = pose_coords[target_pose][q * WIDTH + peer];
                                float3 delta = point.xyz() - other.xyz();
                                float r2 = dot(delta, delta);
                                if (r2 < INTRA_CUTOFF2) {
                                    float r = sqrt(fmax(r2, 1e-12f));
                                    uint bit = 1u << peer;
                                    float2 value = pair_meta(r, point.w, other.w, work[w].hyd[q] & bit,
                                                             work[w].hb[q] & bit);
                                    intra += value.x;
                                    grad.add_xyz(delta * (value.y / r));
                                }
                            }
                        }
#ifdef SHOAL_REUSE_INTRA
                        // Reuse only the intramolecular gradient between evaluations.
                        prior = grad.xyz() - original;
                    } else {
                        grad.add_xyz(prior);
                    }
#endif
                }
                pose_grads[target_pose][atom] = grad;
                intra_energies[target_pose][atom] = 0.5f * intra;
            }
            if (full_block) {
                __syncthreads();
            } else {
                __syncwarp();
            }
            energy = float2(gradients[lane].w, intra_energies[warp][lane]);
            // Match the generic kernel's lane-strided floating-point sum.
#pragma unroll
            for (int w = 1; w < words; ++w) {
                int a = lane + w * WIDTH;
                if (a < atoms) energy += float2(gradients[a].w, intra_energies[warp][a]);
            }
        }
#ifdef SHOAL_REUSE_INTRA
        // Only a complete energy can replace the saved best state.
        int improved = 0;
        if (refresh) {
            float2 value = float2(warp_sum(energy.x), warp_sum(energy.y));
            improved = value.x + value.y < best_value.x + best_value.y;
            if (improved) best_value = value;
        }
#else
        float2 value = float2(warp_sum(energy.x), warp_sum(energy.y));
        int improved = value.x + value.y < best_value.x + best_value.y;
        if (improved) best_value = value;
#endif
        __syncwarp();
        if (improved) {
            for (int j = lane; j < stride; j += WIDTH) best[j] = p[j];
        }
        if (step == iterations) break;

        float3 translation = vload3(0, pose_state[update_pose]);
        float decay = (float)(iterations - step) / iterations;
        float scale = rate * (0.035f + 0.965f * decay * decay);
        // One lane per DoF projects the Cartesian energy gradients onto the
        // translation, world-frame rotation and current rotatable bond axes.

        for (int j = parameter; j < parameters; j += WIDTH) {
            float grad = 0.f;
            float3 pivot = translation;
            float3 axis = float3(j == 0 || j == 3 ? 1.f : 0.f, j == 1 || j == 4 ? 1.f : 0.f,
                                 j == 2 || j == 5 ? 1.f : 0.f);
            if (j >= 6) {
                int2 ends = axes[j - 6];
                pivot = local_x[ends.x].xyz();
                axis = normalize(local_x[ends.y].xyz() - pivot);
            }
#ifdef SHOAL_WIDE_STREAM
            for (int i = first_atom[j / WIDTH]; i < end_atom[j / WIDTH]; ++i) {
                if (j >= 6 && !(membership[i] & (1u << (j - 6)))) continue;
                float3 g = local_g[i].xyz();
                if (j < 3) grad += g[j];
                else {
                    float3 t = cross(local_x[i].xyz() - pivot, g);
                    grad += j < 6 ? t[j - 3] : dot(axis, t);
                }
            }
#else
            for (int i = 0; i < atoms; ++i) {
                float3 g = local_g[i].xyz();
                float3 t = cross(local_x[i].xyz() - pivot, g);
                float term = dot(axis, j < 3 ? g : t);
                if (j < 6 || (effects & (AtomMask(1) << i))) grad += term;
            }
#endif
            int slot = j / WIDTH;
            first[slot] = 0.85f * first[slot] + 0.15f * grad;
            second[slot] = 0.98f * second[slot] + 0.02f * grad * grad;
            float weight = j < 3 ? 1.0f : 0.52f;
            updates[j] = -scale * weight * first[slot] / (sqrt(second[slot]) + 1e-5f);
        }

        if (full_block) {
            __syncthreads();
        } else {
            __syncwarp();
        }
        if (lane < 3) {
            p[lane] += update[lane];
        } else if (lane == 3) {
            float4 q = rotation_step(vload4(0, p + 3), vload3(0, update + 3));
            vstore4(q, 0, p + 3);
        }
        for (int j = lane; j < torsions; j += WIDTH) p[7 + j] += update[6 + j];
    }

    for (int j = lane; j < stride; j += WIDTH) states[pose * stride + j] = best[j];
    if (lane == 0) scores[pose] = best_value;
    if (output_coords == 0) return;
    __syncwarp();
    for (int j = lane; j < torsions; j += WIDTH) {
        float cosine;
        float sine = sincos(best[7 + j], &cosine);
        trig[j] = float2(cosine, sine);
    }
    __syncwarp();
    for (int i = lane; i < atoms; i += WIDTH) {
        float3 point = transform_atom(i, base, membership, axes, unit_axes, trig, best);
        output_coords[pose * atoms + i] = float4(point, 0);
    }
}
#undef SHOAL_REUSE_INTRA
