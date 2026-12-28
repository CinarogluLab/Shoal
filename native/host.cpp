// Windows-only host path. Input and topology construction run outside the
// Python interpreter lock. Unsupported records go to the original parser.
#define NOMINMAX
#include <windows.h>

#include "host.h"

#include <charconv>
#include <cmath>
#include <cstring>
#include <string>

// Check both the ABI version (symbol name) and record stride before use.
PUBLIC size_t shoal_host_v1() noexcept {
    return sizeof(Record);
}

// Read one whole, regular, bounded ASCII file. A short read must never be
// mistaken for a valid PDBQT prefix ending at TORSDOF.
static int fast_read(const wchar_t* name, char* buf, int limit) {
    if (!name) return 0;
    HANDLE h = CreateFileW(name, GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    LARGE_INTEGER size;
    DWORD n = 0;
    const bool ok = GetFileType(h) == FILE_TYPE_DISK && GetFileSizeEx(h, &size)
        && size.QuadPart > 0 && size.QuadPart < limit
        && ReadFile(h, buf, static_cast<DWORD>(size.QuadPart), &n, nullptr)
        && n == size.QuadPart;
    if (!CloseHandle(h) || !ok) return 0;
    for (DWORD i = 0; i < n; ++i) {
        const unsigned char c = buf[i];
        if (c >= 127 || (c < 32 && c != '\n' && c != '\r' && c != '\t')) return 0;
        if (c == '\r' && (i + 1 == n || buf[i + 1] != '\n')) return 0;
    }
    return static_cast<int>(n);
}

// Packed scratch is owned by Python and bounded by the producer's window.
// symbols covers every pair of ASCII characters. radii and tags have one
// entry per possible byte code. Only publish a length after full validation.
PUBLIC int read_window(int jobs, const wchar_t** names, char* text, int stride,
                       Record* data, size_t step, const uint8_t* symbols,
                       const double* radii, const int* tags) noexcept {
    if (jobs < 0 || jobs > max_jobs || stride <= 0 || stride > max_bytes
        || step != sizeof(Record) || !names || !text || !data || !symbols || !radii || !tags)
        return 0;
    for (int j = 0; j < jobs; ++j) {
        auto& row = data[j];
        row.length = 0;
        auto* bytes = text + static_cast<size_t>(j) * stride;
        const int length = fast_read(names[j], bytes, stride);
        uint8_t kinds[max_atoms];
        if (length && read_tree({bytes, static_cast<size_t>(length)}, symbols, kinds, row)
            && topology(row, kinds, radii, tags)) row.length = length;
    }
    return 1;
}

// Render one ordinary top pose while the next GPU batch is active. Match
// Python's eight-character fixed fields, including rounding and signed zero.
static bool fixed8(std::string& out, float value) {
    if (!std::isfinite(value)) return false;
    char field[8];
    const auto r = std::to_chars(field, field + 8, double(value), std::chars_format::fixed, 3);
    if (r.ec != std::errc{}) return false;
    const auto width = r.ptr - field;
    out.append(8 - width, ' ');
    out.append(field, width);
    return true;
}

// Exclusive creation. Never replace an existing output. On a short write,
// mark this handle for deletion before closing it to avoid unlinking a file
// created by another writer under the same name.
static int write_new(const wchar_t* name, const std::string& out) {
    HANDLE h = CreateFileW(name, GENERIC_WRITE | DELETE, FILE_SHARE_READ, nullptr,
                           CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    DWORD done = 0;
    const bool ok = WriteFile(h, out.data(), static_cast<DWORD>(out.size()), &done, nullptr)
        && done == out.size();
    if (!ok) {
        FILE_DISPOSITION_INFO info{TRUE};
        SetFileInformationByHandle(h, FileDispositionInfo, &info, sizeof(info));
    }
    return CloseHandle(h) && ok ? 1 : -2;
}

// Status 0 requests Python fallback before a file has been opened. A negative
// status is a file error and must not cause a second write attempt.
PUBLIC int emit_top(const wchar_t* name, const char* raw, int length, const char* header,
                    const float* coords, int atoms) noexcept {
    if (!name || !raw || !header || !coords || atoms < 1 || atoms > max_atoms
        || length < 1 || length >= max_bytes) return 0;
    try {
        const auto header_size = strnlen_s(header, 2048);
        if (header_size == 2048) return 0;
        std::string out;
        out.reserve(length + header_size + 256);
        out.append(header, header_size);
        int a = 0;
        std::string_view input(raw, static_cast<size_t>(length));
        while (!input.empty()) {
            const auto s = next_line(input);
            if (atom_line(s)) {
                if (s.size() < 54 || a >= atoms) return 0;
                out.append(s.data(), 30);
                for (int d = 0; d < 3; ++d) {
                    if (!fixed8(out, coords[3*a + d])) return 0;
                }
                out.append(s.data() + 54, s.size() - 54);
                ++a;
            } else {
                out.append(s.data(), s.size());
            }
            out.append("\r\n");
        }
        if (a != atoms) return 0;
        out.append("ENDMDL\r\n");
        return write_new(name, out);
    } catch (...) {
        // Do not propagate allocation failures across the C ABI.
        return 0;
    }
}
