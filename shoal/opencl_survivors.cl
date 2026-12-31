// OpenCL 1.2 selection for packed, rigid-receptor batches.
// Each ten-int job uses the relax_batch offsets for states, scores and float4
// coordinates. Each packet holds count, status, selected indices and states.
// Status 1 requests the original cutoff predicate, 2 reports an invalid score.
#define RESIDENT_RUN 2048

// Index breaks ties, including opposite signed zeros. Invalid scores sort
// after finite scores, ahead of the all-ones padding. Read the last real key
// to propagate errors without a separate pass or global atomics.
static ulong resident_key(float total, uint index) {
    uint raw = as_uint(total);
    if ((raw & 0x7fffffffu) == 0u) raw = 0;
    uint ordered = raw ^ (raw & 0x80000000u ? 0xffffffffu : 0x80000000u);
    if (!isfinite(total)) ordered = 0xffffffffu;
    return ((ulong)ordered << 32) | index;
}

static void sort_resident(global const float2 *scores, int start, int count,
                          local ulong *block) {
    int lane = get_local_id(0);
    int size = count <= 512 ? 512 : (count <= 1024 ? 1024 : RESIDENT_RUN);
    for (int i = lane; i < size; i += 256) {
        ulong key = (ulong)(-1);
        if (i < count) {
            float2 s = scores[start + i];
            key = resident_key(s.x + s.y, start + i);
        }
        block[i] = key;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int width = 2; width <= size; width *= 2) {
        for (int step = width / 2; step; step /= 2) {
            for (int pair = lane; pair < size / 2; pair += 256) {
                int a = pair + (pair / step) * step, b = a + step;
                ulong x = block[a], y = block[b];
                if (((a & width) == 0) == (x > y)) {
                    block[a] = y;
                    block[b] = x;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void rank_resident(global const float2 *scores, global const int *jobs,
                          global uint *keys, global int *packet, int stride) {
    int id = get_group_id(0), lane = get_local_id(0);
    global const int *job = jobs + 10 * id;
    int count = job[2], offset = job[4];
    local ulong block[RESIDENT_RUN];
    sort_resident(scores + offset, 0, count, block);
    if (lane == 0) {
        packet[id * stride] = 0;
        packet[id * stride + 1] = (block[count - 1] >> 32) == 0xffffffffu ? 2 : 0;
    }
    for (int i = lane; i < count; i += 256) keys[offset + i] = (uint)block[i];
}

// Larger populations use up to four sorted runs. Borrow packet index slots
// for the run statuses until the ordering has been merged.
__attribute__((reqd_work_group_size(256, 1, 1)))
kernel void rank_resident_runs(global const float2 *scores, global const int *jobs,
                               global ulong *runs, global int *packet, int stride) {
    int id = get_group_id(1), run = get_group_id(0), start = run * RESIDENT_RUN;
    global const int *job = jobs + 10 * id;
    int count = min(RESIDENT_RUN, job[2] - start);
    if (count <= 0) return;
    local ulong block[RESIDENT_RUN];
    sort_resident(scores + job[4], start, count, block);
    if (get_local_id(0) == 0)
        packet[id * stride + 1 + run] = (block[count - 1] >> 32) == 0xffffffffu ? 2 : 0;
    for (int i = get_local_id(0); i < count; i += 256)
        runs[job[4] + start + i] = block[i];
}

kernel void merge_resident_runs(global const int *jobs, global const ulong *runs,
                                global uint *keys, global int *packet, int stride) {
    int id = get_global_id(1), i = get_global_id(0);
    global const int *job = jobs + 10 * id;
    int count = job[2];
    if (i >= count) return;
    if (i == 0) {
        packet += stride * id;
        int status = 0;
        for (int j = 0; j * RESIDENT_RUN < count; ++j) status |= packet[1 + j];
        packet[0] = 0;
        packet[1] = status;
    }
    runs += job[4];
    ulong key = runs[i];
    int base = (i / RESIDENT_RUN) * RESIDENT_RUN;
    int rank = i - base;
    for (int start = 0; start < count; start += RESIDENT_RUN) {
        if (start == base) continue;
        int lo = start, hi = min(start + RESIDENT_RUN, count);
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (runs[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        rank += lo - start;
    }
    keys[job[4] + rank] = (uint)key;
}

// Four pivot rows per group. All lanes of a partially active group join
// the local barrier, including lanes outside the final candidate window.
__attribute__((reqd_work_group_size(32, 4, 1)))
kernel void pair_resident(global const float4 *coords, global const int *jobs,
                          global const uint *keys, global const int *heavy,
                          global const int *packet, global uint2 *mask,
                          int stride, int target, int start, int window) {
    int id = get_global_id(2), lane = get_local_id(0);
    global const int *job = jobs + 10 * id;
    packet += id * stride;
    int previous = packet[0], rows = min(job[2] - start, window);
    if (packet[1] || previous >= target || rows <= 0 ||
        4 * (int)get_group_id(1) >= previous + rows) return;
    int pivot = get_global_id(1), q = get_global_id(0);
    uint flag = 0;
    if (pivot < previous + rows && q < rows && q > pivot - previous) {
        heavy += id * 131;
        float cutoff = as_float(heavy[1]), tolerance = as_float(heavy[2]);
        coords += job[5];
        keys += job[4] + start;
        int a = (pivot < previous ? packet[2 + pivot] : (int)keys[pivot - previous]) * job[0];
        int b = keys[q] * job[0];
        float sum = 0.0f;
        for (int k = 0; k < heavy[0]; ++k) {
            int atom = heavy[3 + k];
            float3 d = coords[a + atom].xyz - coords[b + atom].xyz;
            sum += dot(d, d);
            if (sum > cutoff + tolerance) break;
        }
        flag = sum < cutoff - tolerance ? 1u :
               (!isfinite(sum) || sum <= cutoff + tolerance ? 2u : 0u);
    }
    int slot = get_local_id(1) * 32;
    local uint tags[128];
    tags[slot + lane] = flag;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && pivot < previous + rows) {
        uint2 bits = (uint2)(0);
        for (int bit = 0; bit < 32; ++bit) {
            uint tag = tags[slot + bit];
            bits.x |= (uint)(tag == 1u) << bit;
            bits.y |= (uint)(tag == 2u) << bit;
        }
        mask[(id * (window + target) + pivot) * (window / 32) + get_group_id(0)] = bits;
    }
}

// Greedy selection is ordered. Conflicts with prior winners take precedence
// over borderline comparisons that no longer affect the result.
__attribute__((reqd_work_group_size(1, 1, 1)))
kernel void pick_resident(global const int *jobs, global const uint *keys,
                          global int *packet, global const uint2 *mask,
                          int stride, int target, int start, int window) {
    int id = get_global_id(0);
    packet += id * stride;
    int previous = packet[0], rows = min(jobs[10 * id + 2] - start, window);
    if (packet[1] || previous >= target || rows <= 0) return;
    int words = window / 32;
    mask += id * (window + target) * words;
    keys += jobs[10 * id + 4] + start;
    local uint2 blocked[12];
    for (int w = 0; w < words; ++w) {
        uint2 bits = (uint2)(0);
        for (int p = 0; p < previous; ++p) bits |= mask[p * words + w];
        blocked[w] = bits;
    }
    int chosen = previous;
    for (int w = 0; w < words && chosen < target; ++w) {
        while (blocked[w].x != 0xffffffffu && chosen < target) {
            uint available = ~blocked[w].x;
            uint bit = available & (0u - available);
            int pos = w * 32 + 31 - clz(bit);
            if (pos >= rows) break;
            if (blocked[w].y & bit) {
                packet[1] = 1;
                return;
            }
            packet[2 + chosen++] = (int)keys[pos];
            blocked[w].x |= bit;
            for (int j = w; j < words; ++j)
                blocked[j] |= mask[(previous + pos) * words + j];
        }
    }
    packet[0] = chosen;
}

kernel void gather_resident(global const float *states, global const int *jobs,
                            global int *packet, int stride, int target) {
    int id = get_group_id(0);
    global const int *job = jobs + 10 * id;
    packet += stride * id;
    if (packet[1]) return;
    int width = 7 + job[1];
    states += job[3];
    global float *out = (global float *)(packet + 2 + target);
    for (int k = get_local_id(0); k < width * packet[0]; k += get_local_size(0))
        out[k] = states[packet[2 + k / width] * width + k % width];
}

kernel void parent_headers(global const int *packet, global int *headers, int n, int stride) {
    int id = get_global_id(0);
    if (id < n) {
        headers[2 * id] = packet[id * stride];
        headers[2 * id + 1] = packet[id * stride + 1];
    }
}

// Return the first minimum and flag non-finite scores and coordinates
// anywhere in the finalist population, even outside the winning pose.
kernel void compact_output(global const float2 *scores, global const float4 *coords,
                           global const int *jobs, global float *out, int stride) {
    int id = get_group_id(0), lane = get_local_id(0);
    global const int *job = jobs + 10 * id;
    int n = job[0], count = job[2];
    coords += job[5];
    scores += job[4];
    out += stride * id;
    local int winner, invalid;
    if (lane == 0) {
        int best = 0, bad = 0;
        float value = scores[0].x + scores[0].y;
        for (int i = 0; i < count; ++i) {
            float x = scores[i].x + scores[i].y;
            if (!isfinite(x)) bad = 1;
            if (x < value) { best = i; value = x; }
        }
        invalid = bad;
        winner = best;
        out[0] = scores[best].x;
        out[1] = scores[best].y;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = lane; i < count * n; i += get_local_size(0)) {
        float4 r = coords[i];
        if (!all(isfinite(r))) atomic_xchg(&invalid, 1);
    }
    for (int i = lane; i < n; i += get_local_size(0))
        vstore3(coords[winner * n + i].xyz, i, out + 3);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) out[2] = (float)invalid;
}
