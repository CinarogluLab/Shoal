// CUDA pose selection. The host limits each population to 2048 in _search_batch.
// The geometry, tie keys and uncertain-distance fallback match stock Shoal.
// Job layout is the 10-integer rigid-receptor layout used in relax_batch.
// Packet per ligand: count, status (0 ok, 1 ambiguous, 2 invalid), indices, pose states.
extern "C" __global__ void rank_resident(const float2 *scores, const int *jobs,
                                          uint *keys, int *packet, int stride) {
    const int id = blockIdx.x, lane = threadIdx.x;
    const int *job = jobs + 10 * id;
    scores += job[4];
    packet += stride * id;
    __shared__ ulong block[2048];
    const int size = job[2] <= 512 ? 512 : (job[2] <= 1024 ? 1024 : 2048);
    if (lane == 0) packet[0] = packet[1] = 0;
    __syncthreads();
    for (int i=lane; i<size; i+=256) {
        ulong key = ~0ULL;
        if (i < job[2]) {
            float2 s = scores[i];
            if (!isfinite(s.x) || !isfinite(s.y)) atomicExch(packet+1, 2);
            key = score_key(s.x+s.y, i);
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
    for (int i=lane; i<job[2]; i+=256) keys[id*2048+i] = (uint)block[i];
}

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
    keys += id*2048+start;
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
    keys += id*2048+start;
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
