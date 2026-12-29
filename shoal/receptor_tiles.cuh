// One warp per cell. Record membership in receptor-index order and compact without atomics.
extern "C" __global__ void tilemask(const float4 *rec, const float *lo, const float *hi,
                                    unsigned *bits, int *sizes, int nt, int n, int words,
                                    float cutoff2) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (t >= nt) return;
    int lane = threadIdx.x & 31;
    float a = lo[3 * t], b = lo[3 * t + 1], c = lo[3 * t + 2], u = hi[3 * t], v = hi[3 * t + 1],
          w = hi[3 * t + 2];
    int total = 0;
    for (int k = 0; k < words; ++k) {
        int j = (k << 5) + lane;
        bool keep = false;
        if (j < n) {
            float4 p = rec[j];
            float x = fmaxf(0.f, fmaxf(a - p.x, p.x - u));
            float y = fmaxf(0.f, fmaxf(b - p.y, p.y - v));
            float z = fmaxf(0.f, fmaxf(c - p.z, p.z - w));
            float r = __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z));
            keep = r <= cutoff2;
        }
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (!lane) {
            bits[t * words + k] = mask;
            total += __popc(mask);
        }
    }
    if (!lane) sizes[t] = total;
}
extern "C" __global__ void tilepack(const float4 *records, const unsigned *bits, const int *offsets,
                                    int *ids, float4 *values, int nt, int words, int packed) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (t >= nt) return;
    int lane = threadIdx.x & 31;
    int pos = offsets[t];
    for (int k = 0; k < words; ++k) {
        unsigned mask = bits[t * words + k];
        if (mask & (1u << lane)) {
            int target = pos + __popc(mask & ((1u << lane) - 1u));
            int atom = 32 * k + lane;
            if (packed)
                values[target] = records[atom];
            else
                ids[target] = atom;
        }
        pos += __popc(mask);
    }
}
