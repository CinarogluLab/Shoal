// Rigid receptor only. Infer contacts before dropping hydrogen atoms or cropping to the box.
__device__ __forceinline__ double squared_distance(float4 p, float4 q) {
    double x = (double)p.x - q.x, y = (double)p.y - q.y, z = (double)p.z - q.z;
    return __dadd_rn(__dadd_rn(__dmul_rn(x, x), __dmul_rn(y, y)), __dmul_rn(z, z));
}
extern "C" __global__ void candidates(const float4 *v, const double *r, int n, int *ids,
                                      int *size) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int i = thread >> 5, lane = thread & 31;
    if (i >= n) return;
    int used = 0;
    float4 p = v[i];
    double cutoff = (r[i] + 1.75) * 1.1;
    for (int start = 0; start < n; start += 32) {
        int j = start + lane;
        bool yes = false;
        if (j < n && j != i) {
            float4 q = v[j];
            if (fmaxf(fmaxf(fabsf(p.x - q.x), fabsf(p.y - q.y)), fabsf(p.z - q.z)) < 4.f)
                yes = squared_distance(p, q) < cutoff * cutoff;
        }
        unsigned hit = __ballot_sync(0xffffffffu, yes);
        if (yes) {
            int pos = used + __popc(hit & ((1u << lane) - 1));
            if (pos < 64) ids[i * 64 + pos] = j;
        }
        used += __popc(hit);
    }
    if (!lane) size[i] = used;
}
extern "C" __global__ void classify(const float4 *v, const double *r, int n, const int *ids,
                                    const int *size, const unsigned *flags, unsigned *output) {
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    int i = thread >> 5, lane = thread & 31;
    if (i >= n) return;
    int count = size[i];
    if (count > 64) {
        if (!lane) output[i] = 0x80000000u;
        return;
    }
    float4 p = v[i];
    unsigned bits = 0;
    for (int off = lane; off < count; off += 32) {
        int j = ids[i * 64 + off];
        if (!flags[j]) continue;
        float4 q = v[j];
        double cap = (r[i] + r[j]) * 1.1;
        double distance = squared_distance(p, q);
        if (distance >= cap * cap) continue;
        bool ok = true;
        for (int k = 0; k < count; k++) {
            float4 u = v[ids[i * 64 + k]];
            if (squared_distance(p, u) < distance && squared_distance(q, u) < distance) {
                ok = false;
                break;
            }
        }
        if (ok) bits |= flags[j];
    }
    // Preserve the same result on pre-Ampere devices.
    unsigned united = bits;
    for (int step = 16; step; step /= 2) united |= __shfl_down_sync(0xffffffffu, united, step);
    if (!lane) output[i] = united;
}
