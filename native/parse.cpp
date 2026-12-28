// Compact fast path for standard small fixed-width ligand records.
// Return false for anything else so Python can give the original diagnostics.
#include "host.h"

#include <charconv>
#include <cmath>
#include <cstring>

using std::string_view;

static string_view trim(string_view field) {
    const auto start = field.find_first_not_of(" \t");
    if (start == field.npos) return {};
    return field.substr(start, field.find_last_not_of(" \t") - start + 1);
}

// Parse the entire token. Bound leading zeros too, so a very long run of
// digits cannot bypass Python's integer conversion limit.
static bool integer(string_view token, int& x) {
    if (token.empty() || token.size() > 10) return false;
    const auto end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, x);
    return result.ec == std::errc{} && result.ptr == end;
}

static bool pair_of_serials(string_view fields, int& u, int& v) {
    fields = trim(fields);
    const auto sep = fields.find_first_of(" \t");
    return sep != fields.npos && integer(fields.substr(0, sep), u)
        && integer(trim(fields.substr(sep)), v);
}

// Parse fixed fields through double, like float(text) followed by np.float32.
// Exponents go to Python. Eight plain decimal characters cannot overflow
// float32, even after computing the squared length of a torsion axis.
static bool coordinate(string_view field, float& x) {
    field = trim(field);
    if (field.empty()) return false;
    double y;
    const auto end = field.data() + field.size();
    const auto result = std::from_chars(field.data(), end, y, std::chars_format::fixed);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(y)) return false;
    x = static_cast<float>(y);
    return true;
}

// Accept only consecutive serials with a complete root and correctly nested
// branches. Each branch owns a contiguous interval including all descendants.
bool read_tree(string_view input, const uint8_t* symbols, uint8_t* kinds, Record& row) {
    int n = 0, t = 0, depth = 0, root = 0, line_id = 0;
    int stack[max_torsions], fragment[max_atoms], start[max_torsions], stop[max_torsions];
    bool in_root = false, seen = false, done = false;
    while (!input.empty()) {
        const auto line = next_line(input);
        const int line_no = line_id++;
        if (line.empty() || line.substr(0, 7) == "REMARK ") continue;
        if (atom_line(line)) {
            if (n == max_atoms || line.size() < 78 || (!in_root && !depth)) return false;
            int serial;
            if (!integer(trim(line.substr(6, 5)), serial) || serial != n + 1) return false;
            for (int k = 0; k < 3; ++k) {
                if (!coordinate(line.substr(30 + 8*k, 8), row.xyz[3*n + k])) return false;
            }
            // Only 7-bit ASCII reaches this point. Preserve case (NA vs Na).
            const auto kind = trim(line.substr(77));
            if (kind.empty() || kind.size() > 2) return false;
            const int code = kind[0] + (kind.size() == 2 ? 128 * kind[1] : 0);
            if (symbols[code] == 255) return false;
            kinds[n] = symbols[code];
            if (in_root) ++root;
            fragment[n] = depth ? stack[depth - 1] : -1;
            row.lines[n++] = line_no;
        } else if (line == "ROOT" && !seen && !depth) {
            seen = in_root = true;
        } else if (line == "ENDROOT" && in_root && root) {
            in_root = false;
        } else if (line.substr(0, 7) == "BRANCH " && seen && !in_root && !done && t < max_torsions) {
            int u, v;
            if (!pair_of_serials(line.substr(7), u, v) || u < 1 || u > n || v <= n || v > max_atoms
                || fragment[u-1] != (depth ? stack[depth-1] : -1)) return false;
            row.axes[2*t] = u - 1;
            row.axes[2*t + 1] = v - 1;
            start[t] = n;
            stack[depth++] = t++;
        } else if (line.substr(0, 10) == "ENDBRANCH " && depth) {
            int u, v;
            const int b = stack[--depth];
            if (!pair_of_serials(line.substr(10), u, v) || v < 1 || v > n
                || u != row.axes[2*b] + 1 || v != row.axes[2*b + 1] + 1 || fragment[v-1] != b)
                return false;
            stop[b] = n;
        } else if (line.substr(0, 8) == "TORSDOF " && root && !in_root && !depth && !done) {
            int d;
            if (!integer(trim(line.substr(8)), d) || d < 0) return false;
            done = true;
        } else {
            return false;
        }
    }
    if (!done || depth || !root || in_root) return false;
    for (int b = 0; b < t; ++b) {
        float q = 0;
        for (int k = 0; k < 3; ++k) {
            const float x = row.xyz[3*row.axes[2*b] + k] - row.xyz[3*row.axes[2*b + 1] + k];
            q += x*x;
        }
        // Let Python decide close calls at the 0.01 axis-length threshold.
        if (!(q > 0.000101f)) return false;
        std::memset(row.affected + b*n, 0, n);
        std::memset(row.affected + b*n + start[b], 1, stop[b] - start[b]);
    }
    row.n = n;
    row.t = t;
    row.root = root;
    return true;
}
