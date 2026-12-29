// CUDA pose selection. Normal batches use one block per ligand. Streamed
// populations above 2048 use up to four independently sorted runs per ligand.
// The geometry, tie keys and uncertain-distance fallback match stock Shoal.
// Job layout is the 10-integer rigid-receptor layout used in relax_batch.
// Packet per ligand: count, status (0 ok, 1 ambiguous, 2 invalid), indices, pose states.
constexpr int RESIDENT_RUN = 2048;  // Also the single-block limit in _selection_graph.

DEVICE int resident_order_offset(const int *job, int id) {
#ifdef SHOAL_CUDA_PIPELINE
    return job[4];  // Orders are packed exactly like the per-pose scores.
#else
    return id * RESIDENT_RUN;
#endif
}

DEVICE void rank_run(const float2 *scores, int start, int count, int *status, ulong *block) {
    const int lane = threadIdx.x;
    const int size = count <= 512 ? 512 : (count <= 1024 ? 1024 : RESIDENT_RUN);
    if (lane == 0) *status = 0;
    __syncthreads();
    for (int i=lane; i<size; i+=256) {
        ulong key = ~0ULL;
        if (i < count) {
            float2 s = scores[start+i];
            // A non-finite component or overflow of two finite terms invalidates the sum.
            const float total = __fadd_rn(s.x, s.y);
            if (!isfinite(total)) atomicExch(status, 2);
            key = score_key(total, start+i);
        }
        block[i] = key;
    }
    __syncthreads();
    for (int width=2; width<=size; width*=2) {
        for (int step=width/2; step; step/=2) {
            for (int pair=lane; pair<size/2; pair+=256) {
                int a = pair+(pair/step)*step, b = a+step;
                ulong x = block[a], y = block[b];
                if (((a & width)==0) == (x>y)) { block[a]=y; block[b]=x; }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void rank_resident(const float2 *scores, const int *jobs,
                                          uint *keys, int *packet, int stride) {
    const int id = blockIdx.x, lane = threadIdx.x;
    const int *job = jobs + 10 * id;
    packet += stride * id;
    __shared__ ulong block[RESIDENT_RUN];
    if (lane == 0) packet[0] = 0;
    rank_run(scores + job[4], 0, job[2], packet+1, block);
    keys += resident_order_offset(job, id);
    for (int i=lane; i<job[2]; i+=256) keys[i] = (uint)block[i];
}

#ifdef SHOAL_CUDA_PIPELINE
// Keep the full score/index keys until the merge. Each live run gets its
// own status word in the packet, borrowing unused index slots until pick.
extern "C" __global__ void rank_resident_runs(const float2 *scores, const int *jobs,
                                              ulong *runs, int *packet, int stride) {
    const int id = blockIdx.y, start = blockIdx.x * RESIDENT_RUN;
    const int *job = jobs + 10 * id;
    const int count = min(RESIDENT_RUN, job[2] - start);
    if (count <= 0) return;
    __shared__ ulong block[RESIDENT_RUN];
    rank_run(scores + job[4], start, count, packet + stride*id + 1 + blockIdx.x, block);
    runs += job[4] + start;
    for (int i=threadIdx.x; i<count; i+=256) runs[i] = block[i];
}

// Each key is unique within a ligand, including ties and signed zeros.
// Its global rank is its local rank plus the number of smaller keys in
// every other run. Padding never leaves shared memory.
extern "C" __global__ void merge_resident_runs(const int *jobs, const ulong *runs,
                                               uint *keys, int *packet, int stride) {
    const int id = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const int *job = jobs + 10 * id;
    const int count = job[2];
    if (i >= count) return;
    if (i == 0) {
        packet += stride * id;
        int status = packet[1];
        for (int j=1; j*RESIDENT_RUN<count; ++j) status |= packet[1+j];
        packet[0] = 0;
        packet[1] = status;
    }
    runs += job[4];
    const ulong key = runs[i];
    const int base = (i / RESIDENT_RUN) * RESIDENT_RUN;
    int rank = i - base;
    for (int start=0; start<count; start+=RESIDENT_RUN) {
        if (start == base) continue;
        int lo = start, hi = min(start+RESIDENT_RUN, count);
        while (lo < hi) {
            int mid = (lo+hi)/2;
            if (runs[mid] < key) lo = mid+1;
            else hi = mid;
        }
        rank += lo-start;
    }
    keys[job[4]+rank] = (uint)key;
}
#endif

// Compute the triangular matrix of conflicts for every live ligand in a window.
extern "C" __global__ void pair_resident(const float4 *coords, const int *jobs,
        const uint *keys, const int *heavy, const int *packet, uint2 *mask,
        int stride, int target, int start, int window) {
    int id = blockIdx.z, lane = threadIdx.x;
    const int *job = jobs + 10*id;
    packet += id*stride;
    int previous = packet[0];
    int rows = min(job[2]-start, window);
    int pivot = blockIdx.y*4+threadIdx.y;
    if (packet[1] || previous >= target || rows <= 0 || pivot >= previous+rows) return;
    heavy += id*131;
    int num = heavy[0];
    float cutoff = __int_as_float(heavy[1]), tolerance = __int_as_float(heavy[2]);
    coords += job[5];
    keys += resident_order_offset(job, id)+start;
    int q = blockIdx.x*32+lane;
    uint flag = 0;
    if (q < rows && q > pivot-previous) {
        int a = (pivot < previous ? packet[2+pivot] : (int)keys[pivot-previous])*job[0];
        int b = keys[q]*job[0];
        float sum = 0.0f;
        for (int k=0; k<num; ++k) {
            int i = heavy[3+k];
            float3 d = coords[a+i].xyz() - coords[b+i].xyz();
            sum += dot(d, d);
#ifdef SHOAL_FAST_PAIR
            if (sum > cutoff + tolerance) break;
#endif
        }
        flag = sum < cutoff-tolerance ? 1u :
               (!isfinite(sum) || sum <= cutoff+tolerance ? 2u : 0u);
    }
    uint2 flags(__ballot_sync(0xffffffffu, flag==1u), __ballot_sync(0xffffffffu, flag==2u));
    if (lane == 0) mask[(id*(window+target)+pivot)*(window/32)+blockIdx.x]=flags;
}

// One ordered greedy walk per ligand. Keep the original CPU predicate at the cutoff.
extern "C" __global__ void pick_resident(const int *jobs, const uint *keys, int *packet,
        const uint2 *mask, int stride, int target, int start, int window) {
    int id = blockIdx.x;
    packet += id*stride;
    const int previous = packet[0], rows = min(jobs[10*id+2]-start, window);
    if (packet[1] || previous >= target || rows <= 0) return;
    const int words = window/32;
    mask += id*(window+target)*words;
    keys += resident_order_offset(jobs + 10*id, id)+start;
    __shared__ uint blocked[12], uncertain[12];
    int chosen = previous;
    for (int w=0; w<words; ++w) {
        uint b=0, u=0;
        for (int p=0; p<previous; ++p) {
            uint2 f = mask[p*words+w];
            b |= f.x; u |= f.y;
        }
        blocked[w]=b; uncertain[w]=u;
    }
    for (int w=0; w<words && chosen<target; ++w) {
        while (blocked[w]!=0xffffffffu && chosen<target) {
            int bit = __ffs(~blocked[w])-1, pos=w*32+bit;
            if (pos>=rows) break;
            uint f = 1u<<bit;
            if (uncertain[w]&f) {packet[1]=1; return;}
            packet[2+chosen++] = (int)keys[pos];
            blocked[w] |= f;
            for (int j=w; j<words; ++j) {
                uint2 m=mask[(previous+pos)*words+j];
                blocked[j] |= m.x;
                uncertain[j] |= m.y;
            }
        }
    }
    packet[0]=chosen;
}

// Pack just the selected poses. Leave host-side reseeding and its RNG unchanged.
extern "C" __global__ void gather_resident(const float *states, const int *jobs,
                                            int *packet, int stride, int target) {
    int id = blockIdx.x;
    const int *job = jobs + 10*id;
    packet += stride*id;
    if (packet[1]) return;
    int width = 7+job[1];
    float *out = reinterpret_cast<float*>(packet+2+target);
    states += job[3];
    for (int k=threadIdx.x; k<width*packet[0]; k+=blockDim.x)
        out[k]=states[packet[2+k/width]*width+k%width];
}

#ifdef SHOAL_CUDA_PIPELINE
// The CPU needs only the parent count and the status for each ligand.
extern "C" __global__ void parent_headers(const int *packet, int *headers, int n, int stride) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        headers[2 * id] = packet[id * stride];
        headers[2 * id + 1] = packet[id * stride + 1];
    }
}

// Draws are generated by NumPy for the exact history of parent counts.
// Preserve its separate binary64 intermediates, including the cross product.
// Each plan row holds a table pointer, output offset, parent count and state width.
extern "C" __global__ void seed_children(const int *packet, const unsigned long long *plan,
        float *out, int stride, int target, int mutations, int fresh) {
    int job = blockIdx.y;
    plan += job * 4;
    const double *table = reinterpret_cast<const double *>(plan[0]);
    out += plan[1];
    int count = plan[2], width = plan[3];
    const float *parents = reinterpret_cast<const float *>(packet + job * stride + 2 + target);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count + mutations + fresh) return;
    float *dest = out + i * width;
    if (i < count) {
        for (int j = 0; j < width; ++j) dest[j] = parents[width * i + j];
        return;
    }
    i -= count;
    const double *row = table + i * (width + 1);
    if (i >= mutations) {
        for (int j = 0; j < width; ++j) dest[j] = __double2float_rn(row[1 + j]);
        return;
    }
    const float *src = parents + int(row[0]) * width;
    ++row;
    for (int j = 0; j < 3; ++j)
        dest[j] = __double2float_rn(__dadd_rn(row[j], (double)src[j]));
    const double *v = row + 3;
    double dotv = 0.;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int b = (j + 1) % 3, c = (j + 2) % 3;
        double crosspart = __dsub_rn(__dmul_rn(v[b], src[3 + c]), __dmul_rn(v[c], src[3 + b]));
        double q = __dadd_rn(__dmul_rn(v[3], src[3 + j]), __dmul_rn(src[6], v[j]));
        dest[3 + j] = __double2float_rn(__dadd_rn(q, crosspart));
        dotv = __dadd_rn(dotv, __dmul_rn(v[j], src[3 + j]));
    }
    dest[6] = __double2float_rn(__dsub_rn(__dmul_rn(v[3], src[6]), dotv));
    for (int j = 7; j < width; ++j)
        dest[j] = __double2float_rn(__dadd_rn(src[j], row[j]));
}

// One source pointer, output offset and copy length per ligand (in floats).
extern "C" __global__ void compact_inputs(const unsigned long long *desc, float *out) {
    desc += blockIdx.x * 3;
    const float *in = reinterpret_cast<const float *>(desc[0]);
    out += desc[1];
    for (int i = threadIdx.x; i < desc[2]; i += blockDim.x) out[i] = in[i];
}

// Match the host's first-minimum rule. Validate all finalists even though
// only the winning pose and its two energy components cross the bus.
extern "C" __global__ void compact_output(const float2 *scores, const float4 *coords,
        const int *jobs, float *out, int stride) {
    int id = blockIdx.x;
    const int *job = jobs + 10 * id;
    const int n = job[0], count = job[2];
    coords += job[5];
    scores += job[4];
    out += stride * id;
    __shared__ int winner, invalid;
    if (threadIdx.x == 0) {
        int best = 0, bad = 0;
        float v = __fadd_rn(scores[0].x, scores[0].y);
        for (int i = 0; i < count; ++i) {
            float x = __fadd_rn(scores[i].x, scores[i].y);
            if (!isfinite(x)) bad = 1;
            if (x < v) { best = i; v = x; }
        }
        invalid = bad;
        winner = best;
        out[0] = scores[best].x;
        out[1] = scores[best].y;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count * n; i += blockDim.x) {
        float4 r = coords[i];
        if (!isfinite(r.x) || !isfinite(r.y) || !isfinite(r.z) || !isfinite(r.w))
            atomicExch(&invalid, 1);
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float4 r = coords[winner * n + i];
        out[3 + 3 * i] = r.x;
        out[4 + 3 * i] = r.y;
        out[5 + 3 * i] = r.z;
    }
    __syncthreads();
    if (threadIdx.x == 0) out[2] = float(invalid);
}
#endif
