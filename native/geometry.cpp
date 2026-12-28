// Compact rigid-ligand topology for 1..64 atoms and at most 32 torsions.
// Parsing, geometry checks and numeric normalization stay at original precision.
#include "host.h"

// Tags share the low byte (XS type + 1) with the flags built in _cuda_host.py.
constexpr int carbon = 256, polar = 512, donor_h = 1024, hydrogen = 2048, hetero = 4096;

// Use one bit per atom for adjacency and one bit per torsion for membership.
// The parser bounds both counts and checks every axis before this call.
bool topology(Record& row, const uint8_t* kinds, const double* radii, const int* tags) {
    const int n = row.n, t = row.t;
    uint32_t excluded[max_atoms] = {};
    uint64_t adj[max_atoms] = {}, nearby[max_atoms] = {}, active[max_atoms] = {};
    int heavy[max_atoms] = {};
    double d[max_atoms][max_atoms];

    for (int i = 0; i < n; ++i) row.mask[i] = 0;
    for (int k = 0; k < t; ++k) {
        const int a = row.axes[2*k], b = row.axes[2*k + 1];
        const uint32_t bit = 1u << k;
        excluded[a] |= bit;
        excluded[b] |= bit;
        for (int i = 0; i < n; ++i) {
            if (row.affected[k*n + i]) row.mask[i] |= bit;
        }
        adj[a] |= 1ull << b;
        adj[b] |= 1ull << a;
    }
    for (int i = 0; i < n; ++i) {
        const double r = 1.1 * (radii[kinds[i]] + 1.75);
        for (int j = i + 1; j < n; ++j) {
            // A torsion preserves distances to either endpoint of its axis.
            if ((row.mask[i] ^ row.mask[j]) & ~(excluded[i] | excluded[j])) {
                active[i] |= 1ull << j;
                active[j] |= 1ull << i;
                continue;
            }
            const double dx = double(row.xyz[i*3]) - row.xyz[j*3];
            const double dy = double(row.xyz[i*3 + 1]) - row.xyz[j*3 + 1];
            const double dz = double(row.xyz[i*3 + 2]) - row.xyz[j*3 + 2];
            const double s = (dx*dx + dy*dy) + dz*dz;
            d[i][j] = d[j][i] = s;
            const double r2 = 1.1 * (radii[kinds[j]] + 1.75);
            if (s < r*r) nearby[i] |= 1ull << j;
            if (s < r2*r2) nearby[j] |= 1ull << i;
        }
    }

    // Infer a bond only if no shared neighbor is closer to both endpoints.
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (!(nearby[i] & (1ull << j))) continue;
            const double h = 1.1 * (radii[kinds[i]] + radii[kinds[j]]);
            if (d[i][j] >= h*h) continue;
            uint64_t common = nearby[i] & nearby[j];
            bool valid = true;
            for (int k = 0; common && k < n; ++k) {
                if (!(common & (1ull << k))) continue;
                if (d[i][k] < d[i][j] && d[j][k] < d[i][j]) {
                    valid = false;
                    break;
                }
                common &= common - 1;
            }
            if (valid) {
                adj[i] |= 1ull << j;
                adj[j] |= 1ull << i;
            }
        }
    }
    uint64_t enabled = 0;
    for (int i = 0; i < n; ++i) {
        const int mode = tags[kinds[i]];
        int xs = (mode & 255) - 1, neighbors = 0;
        for (int j = 0; j < n; ++j) {
            if (!(adj[i] & (1ull << j))) continue;
            const int tag = tags[kinds[j]];
            neighbors |= tag;
            if (!(tag & hydrogen)) ++heavy[i];
        }
        if (mode & carbon) xs = (neighbors & hetero) ? 1 : 0;
        if ((mode & polar) && (neighbors & donor_h)) ++xs;
        row.types[i] = xs;
        if (xs >= 0) enabled |= 1ull << i;
    }
    if (!enabled) return false;

    // Count half-rotors exactly. Python applies the usual normalization.
    row.rot2 = 0;
    for (int k = 0; k < t; ++k) {
        const int a = row.axes[2*k], b = row.axes[2*k + 1];
        if (row.types[a] >= 0 && row.types[b] >= 0)
            row.rot2 += (heavy[a] > 1) + (heavy[b] > 1);
    }

    // Exclude all neighbors within three bonds and emit sorted peer indices.
    int count = 0;
    row.offsets[0] = 0;
    for (int i = 0; i < n; ++i) {
        if (row.types[i] >= 0) {
            uint64_t near_atoms = adj[i] | (1ull << i);
            for (int layer = 0; layer < 2; ++layer) {
                const uint64_t old = near_atoms;
                for (int j = 0; j < n; ++j) {
                    if (old & (1ull << j)) near_atoms |= adj[j];
                }
            }
            const uint64_t eligible = active[i] & enabled & ~near_atoms;
            for (int j = 0; j < n; ++j) {
                if (eligible & (1ull << j)) row.peers[count++] = j;
            }
        }
        row.offsets[i + 1] = count;
    }
    return true;
}
