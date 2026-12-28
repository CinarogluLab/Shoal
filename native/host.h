// Private Windows x64 ABI for the optional CUDA host pipeline. No CUDA SDK needed.
#pragma once

#include <cstdint>
#include <string_view>

#define PUBLIC extern "C" __declspec(dllexport)

constexpr int max_atoms = 64;
constexpr int max_torsions = 32;
constexpr int max_bytes = 65536;
constexpr int max_jobs = 1024;

// Mirror _RECORD in shoal/_cuda_host.py. Bump the exported ABI version when
// changing the layout or the calling convention, even if the size is unchanged.
struct Record {
    int length;  // Zero means retry this file with the regular Python reader.
    int rot2;
    int n, t, root;
    float xyz[max_atoms * 3];
    int lines[max_atoms];
    int axes[max_torsions * 2];
    uint8_t affected[max_torsions * max_atoms];  // Packed as t rows of n bytes.
    int types[max_atoms];
    uint32_t mask[max_atoms];
    int offsets[max_atoms + 1];
    int peers[max_atoms * max_atoms];
};

static_assert(sizeof(float) == 4 && sizeof(int) == 4 && sizeof(double) == 8);

// Consume a single LF or CRLF line. The reader has already rejected bare CR.
inline std::string_view next_line(std::string_view& input) {
    const auto end = input.find('\n');
    auto line = input.substr(0, end);
    input.remove_prefix(end == input.npos ? input.size() : end + 1);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    return line;
}

inline bool atom_line(std::string_view line) {
    return line.substr(0, 6) == "ATOM  " || line.substr(0, 7) == "HETATM ";
}

bool read_tree(std::string_view input, const uint8_t* symbols, uint8_t* kinds, Record& row);
bool topology(Record& row, const uint8_t* kinds, const double* radii, const int* tags);

PUBLIC int emit_top(const wchar_t* name, const char* raw, int length, const char* header,
                    const float* coords, int atoms) noexcept;
