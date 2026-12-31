// OpenCL 1.2 buffers do not hold pointers. A plan row gives the draw table
// offset, output offset, number of selected poses and width of one state.
kernel void copy_finalists(global const float *packet, global const int4 *plan,
                           global float *out, int stride, int start) {
    int job = get_group_id(0);
    int4 row = plan[job];
    for (int i = get_local_id(0); i < row.z * row.w; i += get_local_size(0))
        out[row.y + i] = packet[job * stride + start + i];
}

#ifdef SHOAL_FP64_DRAWS
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
// Match the separate NumPy operations used for reseeding. Coordinates, pose
// refinement, and all scores remain float32 throughout the search.
#pragma OPENCL FP_CONTRACT OFF
kernel void seed_children(global const float *packet, global const int4 *plan,
                          global const double *draws, global float *out,
                          int stride, int start, int mutations, int fresh) {
    int job = get_global_id(1), i = get_global_id(0);
    int4 row = plan[job];
    int n = row.z, w = row.w;
    if (i >= n + mutations + fresh) return;
    global const float *parents = packet + job * stride + start;
    global float *dest = out + row.y + i * w;
    if (i < n) {
        for (int j = 0; j < w; ++j) dest[j] = parents[i * w + j];
        return;
    }
    i -= n;
    global const double *delta = draws + row.x + i * (w + 1) + 1;
    if (i >= mutations) {
        for (int j = 0; j < w; ++j) dest[j] = (float)delta[j];
        return;
    }
    global const float *src = parents + (int)delta[-1] * w;
    for (int j = 0; j < 3; ++j) dest[j] = (float)(delta[j] + src[j]);
    double3 v = vload3(0, delta + 3);
    double3 old = convert_double3(vload3(0, src + 3));
    double3 q = delta[6] * old + (double)src[6] * v;
    q += v.yzx * old.zxy - v.zxy * old.yzx;
    vstore3(convert_float3(q), 0, dest + 3);
    double3 products = v * old;
    dest[6] = (float)(delta[6] * src[6] - (products.x + products.y + products.z));
    for (int j = 7; j < w; ++j) dest[j] = (float)(delta[j] + src[j]);
}
#endif
