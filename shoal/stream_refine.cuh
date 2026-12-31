// Rigid Vina only, up to 32 scoring atoms and 8 or 12 torsions.
// One block owns eight independent poses of one ligand.
// The same body is compiled for both passes.
// The fixed grid entry requires full blocks; the generic entry accepts tails.
// The 32x12 ligands previously ran on 48x12, which evaluates every
// contact and compares complete energies on every step, even in throughput
// mode. Only 32x8 uses the original reduced gradient refresh schedule.
#if defined(SHOAL_THROUGHPUT) && MAX_TORSIONS == 8
#define SHOAL_REUSE_GRADIENT
#endif
#ifdef SHOAL_GRID_PASS
extern "C" __global__ __launch_bounds__(WIDTH * 8, 5) void relax_grid(
#else
extern "C" __global__ __launch_bounds__(WIDTH * 8) void relax_batch(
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
    int index = blockIdx.x * 8 + warp;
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
    __shared__ float pose_state[8][2 * (7 + MAX_TORSIONS) + MAX_PARAMETERS];
    float *p = pose_state[warp], *best = p + 7 + MAX_TORSIONS;
    float *update = best + 7 + MAX_TORSIONS;
    __shared__ float2 pose_trig[8][MAX_TORSIONS];
    float2 *trig = pose_trig[warp];
    // In the 12-torsion kernels, eight adjacent threads read the same atom
    // across eight poses. Pad each row by one vector to spread those
    // reads across shared memory banks. Keep compact rows for 32x8.
    constexpr int pitch = WIDTH + (MAX_TORSIONS == 12);
    __shared__ float4 pose_coords[8][pitch], pose_grads[8][pitch];
    float4 *positions = pose_coords[warp], *gradients = pose_grads[warp];
    float2 best_value = float2(INFINITY);
    float2 first = float2(0), second = float2(0);
    for (int j = lane; j < stride; j += WIDTH) p[j] = initial[pose * stride + j];

#if MAX_ATOMS == 40
    // Pack scoring atoms in ascending input order. Keep the original slots
    // for the warp energy sum and the complete final coordinate transform.
    uint low = __ballot_sync(0xffffffffu, lane < atoms && base[lane].w >= 0);
    uint high = __ballot_sync(0xffffffffu, lane + WIDTH < atoms && base[lane + WIDTH].w >= 0);
    const ulong active = low | ((ulong)high << WIDTH);
    const int count = __popcll(active);
    const uint before = (1u << lane) - 1;
    int lower = __popc(low & before), upper = __popc(low) + __popc(high & before);
    ulong remaining = active;
    for (int i = 0; i < lane; ++i) remaining &= remaining - 1;
    const int source = __ffsll(remaining) - 1;
#else
    const int count = atoms, source = lane;
#endif
    // The prepared rigid Vina peer lists are unique and in ascending order.
    uint peer_bits = 0;
    if (lane < count) {
        for (int k = peer_offsets[source]; k < peer_offsets[source + 1]; ++k) {
            int peer = peers[k];
#if MAX_ATOMS == 40
            peer = __popcll(active & ((1ULL << peer) - 1));
#endif
            peer_bits |= 1u << peer;
        }
    }
    int type_self = lane < count ? (int)base[source].w : -1;
    float radius_self = type_self >= 0 ? RADII[type_self] : 0.0f;
    uint hyd_mask = __ballot_sync(0xffffffffu, hydrophobic(type_self));
    uint d_mask = __ballot_sync(0xffffffffu, donor(type_self));
    uint a_mask = __ballot_sync(0xffffffffu, acceptor(type_self));
    hyd_mask = hydrophobic(type_self) ? hyd_mask : 0u;
    uint hb_mask = (donor(type_self) ? a_mask : 0u) | (acceptor(type_self) ? d_mask : 0u);
    // Full blocks can transpose atom work between poses. Partial blocks must
    // keep every write local to the warp and skip block-wide synchronization.
#ifdef SHOAL_GRID_PASS
    constexpr bool full_block = true;
#else
    const bool full_block =
        ((blockIdx.x + 1) * 8 <= launch_poses && (blockIdx.x + 1) * 8 + pose_offset <= job[2]);
#endif
#if MAX_TORSIONS == 8
    const int target_pose = full_block ? lane / 4 : warp;
    const int column = warp * 4 + (lane & 3);
    // Two sets of 16 lanes per warp cover all parameters of two poses.
    int update_pose = full_block ? (warp * 2 + (lane >> 4)) : warp;
    int parameter = full_block ? ((lane & 15)) : lane;
    if (update_pose >= 8) {
        update_pose = 0;
        parameter = 32;
    }
#else
    // In a full block each eight-lane group works on one parameter
    // across the eight poses. Warp 0 translates, warp 1 rotates, and
    // successive warps handle four torsions each. Tails stay warp-local.
    const int group = lane >> 3;
    const int column = warp * 4 + group;
    const int target_pose = full_block ? (lane & 7) : warp;
    int parameter = lane;
    if (full_block) {
        if (warp < 2)
            parameter = group < 3 ? 3 * warp + group : parameters;
        else
            parameter = 6 + 4 * (warp - 2) + group;
    }
    const int update_pose = target_pose;
#endif
    float *updates = pose_state[update_pose] + 2 * (7 + MAX_TORSIONS);
    const float4 *local_x = pose_coords[update_pose], *local_g = pose_grads[update_pose];
    uint memberships = lane < count ? membership[source] : 0u;
    uint effects = 0;
    for (int a = 0; a < count; ++a) {
        uint word = __shfl_sync(0xffffffffu, memberships, a);
        if (word & (1u << ((parameter - 6) & 31))) effects |= (1u << a);
    }

    // Group atoms with similar peer counts to limit divergence. Only the
    // scheduling order changes. Each atom visits peers in increasing index
    // order and writes its results back into the original reduction slot.
    __shared__ uint atom_masks[4][32];
    __shared__ float intra_energies[8][pitch];
#if MAX_ATOMS == 40
    // Group the six scalar rigid derivatives by component, pose, atom.
    // A stride of 8*33 staggers the three eight-lane reads by eight banks.
    __shared__ float rigid[6][8][pitch];
#endif
    int atom = lane, type = type_self;
    uint peer_mask = peer_bits, hydrophobic_mask = hyd_mask, hbond_mask = hb_mask;
    if (full_block) {
        if (warp == 0) {
            int seq = 0;
            int key = ((32 - __popc(peer_bits)) / 2) * 4096 + (!!hyd_mask + 2 * !!hb_mask) * 1024 +
                      (32 - __popc(peer_bits)) * 32 + lane;
#pragma unroll
            for (int k = 0; k < 32; k++) seq += __shfl_sync(0xffffffffu, key, k) < key;
            atom_masks[0][seq] = lane + 32 * (type_self + 1);
            atom_masks[1][seq] = peer_bits;
            atom_masks[2][seq] = hyd_mask;
            atom_masks[3][seq] = hb_mask;
        }
        __syncthreads();
        atom = atom_masks[0][column] & 31;
        type = (atom_masks[0][column] >> 5) - 1;
        peer_mask = atom_masks[1][column];
        hydrophobic_mask = atom_masks[2][column];
        hbond_mask = atom_masks[3][column];
    }
#ifdef SHOAL_GRID_PASS
    // Cache invariant rotation axes and pivots across all grid updates.
    __shared__ float4 pivots[MAX_TORSIONS], units[MAX_TORSIONS];
    if (lane < torsions && warp == 0) {
        pivots[lane] = base[axes[lane].x];
        units[lane] = unit_axes[lane];
    }
    __syncthreads();
    float3 fixed_point = lane < count ? base[source].xyz() : float3(0.f);
#endif
#ifdef SHOAL_REUSE_GRADIENT
    // The atom and target pose assigned to this lane are fixed throughout the pass.
    float3 prior = float3(0.f);
#endif
    for (int step = 0; step <= iterations; ++step) {
#ifdef SHOAL_REUSE_GRADIENT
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
        if (lane < count) {
#ifdef SHOAL_GRID_PASS
            float3 point = fixed_point;
            uint mask = memberships;
            while (mask) {
                int j = 31 - __clz(mask);
                float3 center = pivots[j].xyz();
                point = center + turn(point - center, units[j].xyz(), trig[j]);
                mask ^= 1u << j;
            }
            point = rotate(vload4(0, p + 3), point) + vload3(0, p);
#else
            float3 point = transform_atom(source, base, membership, axes, unit_axes, trig, p);
#endif
            positions[lane] = float4(point, radius_self);
        }
#if MAX_TORSIONS == 8
        __syncwarp();
#endif
        float2 energy = float2(0);
        {
            if (full_block) {
                __syncthreads();
            } else {
                __syncwarp();
            }
            float4 grad = float4(0);
            float intra = 0.f;
            if (type >= 0) {
                float4 point = pose_coords[target_pose][atom];
#ifndef SHOAL_REUSE_GRADIENT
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
                    for (uint todo = peer_mask; todo; todo &= todo - 1) {
                        int peer = __ffs(todo) - 1;
                        float4 other = pose_coords[target_pose][peer];
                        float3 delta = point.xyz() - other.xyz();
                        float r2 = dot(delta, delta);
                        if (r2 < INTRA_CUTOFF2) {
                            float r = sqrt(fmax(r2, 1e-12f));
                            uint bit = 1u << peer;
                            float2 value = pair_meta(r, point.w, other.w, hydrophobic_mask & bit,
                                                     hbond_mask & bit);
                            intra += value.x;
                            grad.add_xyz(delta * (value.y / r));
                        }
                    }
#ifdef SHOAL_REUSE_GRADIENT
                    // Reuse only the intramolecular gradient between evaluations.
                    prior = grad.xyz() - original;
                } else {
                    grad.add_xyz(prior);
                }
#endif
#if MAX_ATOMS == 40
                // Produce the six rigid derivatives while this atom's gradient is live.
                // Reductions below still visit scoring atoms in their original order.
                float3 p0 = vload3(0, pose_state[target_pose]);
                float3 torque = cross(point.xyz() - p0, grad.xyz());
                rigid[0][target_pose][atom] = grad.x;
                rigid[1][target_pose][atom] = grad.y;
                rigid[2][target_pose][atom] = grad.z;
                rigid[3][target_pose][atom] = torque.x;
                rigid[4][target_pose][atom] = torque.y;
                rigid[5][target_pose][atom] = torque.z;
#endif
            }
            pose_grads[target_pose][atom] = grad;
            intra_energies[target_pose][atom] = 0.5f * intra;
            if (full_block) {
                __syncthreads();
            } else {
                __syncwarp();
            }
#if MAX_ATOMS == 40
            // The wide kernel adds atom i+32 to i before the butterfly.
            // A sum over consecutive packed lanes would change rounding.
            if (low & (1u << lane))
                energy = float2(gradients[lower].w, intra_energies[warp][lower]);
            if (high & (1u << lane)) {
                energy.x += gradients[upper].w;
                energy.y += intra_energies[warp][upper];
            }
#else
            energy = float2(gradients[lane].w, intra_energies[warp][lane]);
#endif
        }
#ifdef SHOAL_REUSE_GRADIENT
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

#if MAX_ATOMS != 40
        float3 translation = vload3(0, pose_state[update_pose]);
#endif
        float decay = (float)(iterations - step) / iterations;
        float scale = rate * (0.035f + 0.965f * decay * decay);
        // One lane per DoF projects the Cartesian energy gradients onto the
        // translation, world-frame rotation and current rotatable bond axes.

        if (parameter < parameters) {
            int j = parameter;
            float grad = 0.f;
#if MAX_TORSIONS == 8
            float3 pivot = translation;
            float3 axis = float3(j == 0 || j == 3 ? 1.f : 0.f, j == 1 || j == 4 ? 1.f : 0.f,
                                 j == 2 || j == 5 ? 1.f : 0.f);
            if (j >= 6) {
                int2 ends = axes[j - 6];
                pivot = local_x[ends.x].xyz();
                axis = normalize(local_x[ends.y].xyz() - pivot);
            }
            for (int i = 0; i < count; ++i) {
                float3 g = local_g[i].xyz();
                float3 t = cross(local_x[i].xyz() - pivot, g);
                float term = dot(axis, j < 3 ? g : t);
                if (j < 6 || (effects & (1u << i))) grad += term;
            }
#else
            if (j < 6) {
#if MAX_ATOMS == 40
#pragma unroll 4
                for (int i = 0; i < count; ++i) grad += rigid[j][update_pose][i];
#else
                for (int i = 0; i < count; ++i) {
                    float3 g = local_g[i].xyz();
                    if (j >= 3) g = cross(local_x[i].xyz() - translation, g);
                    grad += g[j < 3 ? j : j - 3];
                }
#endif
            } else {
                int2 ends = axes[j - 6];
#if MAX_ATOMS == 40
                ends.x = __popcll(active & ((1ULL << ends.x) - 1));
                ends.y = __popcll(active & ((1ULL << ends.y) - 1));
#endif
                float3 pivot = local_x[ends.x].xyz();
                float3 axis = normalize(local_x[ends.y].xyz() - pivot);
                // Consume the lowest set bit first to preserve the original
                // floating-point accumulation order, including atom 31.
                for (uint todo = effects; todo; todo &= todo - 1) {
                    int i = __ffs(todo) - 1;
                    float3 g = local_g[i].xyz();
                    float3 t = cross(local_x[i].xyz() - pivot, g);
                    grad += dot(axis, t);
                }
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
#undef SHOAL_REUSE_GRADIENT
