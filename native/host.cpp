// Input and topology construction run outside the Python interpreter lock.
// Unsupported records go to the original parser.
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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
static int fast_read(const PathChar* name, char* buf, int limit) {
    if (!name) return 0;
#ifdef _WIN32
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
#else
    // O_NONBLOCK avoids waiting for a writer when a path names a FIFO.
    int fd;
    do {
        fd = open(name, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return 0;
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size >= limit) {
        close(fd);
        return 0;
    }
    int n = 0;
    // Read up to one byte beyond the expected end. Reject growth and short reads.
    while (n <= st.st_size) {
        const ssize_t got = read(fd, buf + n, st.st_size + 1 - n);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) { close(fd); return 0; }
        if (!got) break;
        n += static_cast<int>(got);
    }
    if (close(fd) != 0 || n != st.st_size) return 0;
#endif
    return static_cast<int>(n);
}

// Apply the same validation and float conversion to disk and staged bytes.
static void parse_record(const char* buf, int length, Record& row,
                         const uint8_t* symbols, const double* radii, const int* tags) {
    row.length = 0;
    if (!buf || length <= 0 || length >= max_bytes) return;
    for (int i = 0; i < length; ++i) {
        const unsigned char c = buf[i];
        if (c >= 127 || (c < 32 && c != '\n' && c != '\r' && c != '\t')) return;
        if (c == '\r' && (i + 1 == length || buf[i + 1] != '\n')) return;
    }
    uint8_t kinds[max_atoms];
    if (read_tree({buf, static_cast<size_t>(length)}, symbols, kinds, row)
        && topology(row, kinds, radii, tags)) row.length = length;
}

// Scratch windows retain the input bytes on the caller's side for this call.
PUBLIC int parse_window(int jobs, const char** text, const int* lengths,
                        Record* data, size_t step, const uint8_t* symbols,
                        const double* radii, const int* tags) noexcept {
    if (jobs < 0 || jobs > max_jobs || step != sizeof(Record)
        || !text || !lengths || !data || !symbols || !radii || !tags)
        return 0;
    for (int j = 0; j < jobs; ++j)
        parse_record(text[j], lengths[j], data[j], symbols, radii, tags);
    return 1;
}

// Packed scratch is owned by Python and bounded by the producer's window.
// symbols covers every pair of ASCII characters. radii and tags have one
// entry per possible byte code. Only publish a length after full validation.
PUBLIC int read_window(int jobs, const PathChar** names, char* text, int stride,
                       Record* data, size_t step, const uint8_t* symbols,
                       const double* radii, const int* tags) noexcept {
    if (jobs < 0 || jobs > max_jobs || stride <= 0 || stride > max_bytes
        || step != sizeof(Record) || !names || !text || !data || !symbols || !radii || !tags)
        return 0;
    for (int j = 0; j < jobs; ++j) {
        auto* bytes = text + static_cast<size_t>(j) * stride;
        parse_record(bytes, fast_read(names[j], bytes, stride), data[j], symbols, radii, tags);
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

#ifdef _WIN32
// Exclusive creation. Never replace an existing output. On a short write,
// mark this handle for deletion before closing it to avoid unlinking a file
// created by another writer under the same name.
static int write_new(const PathChar* name, const std::string& out) {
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

#else
// Publish only a completed file. A failed write never exposes a partial pose
// or removes another writer's destination. Creation honors the process umask.
static int write_new(const char* name, const std::string& out) {
    static std::atomic<unsigned long long> serial{0};
    const std::string path(name);
    const auto prefix = path.substr(0, path.rfind('/') + 1)
        + ".shoal-" + std::to_string(getpid()) + "-";
    std::string tmp;
    int fd;
    do {
        tmp = prefix + std::to_string(serial.fetch_add(1, std::memory_order_relaxed));
        if (tmp == path) continue;
        do {
            fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        } while (fd < 0 && errno == EINTR);
        if (fd >= 0) break;
        if (errno != EEXIST) return -1;
    } while (true);

    size_t done = 0;
    while (done < out.size()) {
        const ssize_t n = write(fd, out.data() + done, out.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += static_cast<size_t>(n);
    }
    int status = -2;
    if (close(fd) == 0 && done == out.size()) {
        if (renameat2(AT_FDCWD, tmp.c_str(), AT_FDCWD, name, RENAME_NOREPLACE) == 0)
            return 1;
        status = -1;
        // Older filesystems may lack RENAME_NOREPLACE. link is also exclusive.
        if ((errno == EINVAL || errno == ENOSYS || errno == EOPNOTSUPP)
            && link(tmp.c_str(), name) == 0) status = 1;
    }
    unlink(tmp.c_str());
    return status;
}
#endif

// Use one serializer for ordinary output and recoverable checkpoints.
static bool build_model(std::string& out, const char* raw, int length, const char* header,
                        const float* coords, int atoms) {
    if (!raw || !header || !coords || atoms < 1 || atoms > max_atoms
        || length < 1 || length >= max_bytes) return false;
#ifdef _WIN32
    const auto header_size = strnlen_s(header, 2048);
#else
    const auto header_size = strnlen(header, 2048);
#endif
    if (header_size == 2048) return false;
    out.reserve(length + header_size + 256);
    out.append(header, header_size);
    int a = 0;
    std::string_view input(raw, static_cast<size_t>(length));
    while (!input.empty()) {
        const auto s = next_line(input);
        if (atom_line(s)) {
            if (s.size() < 54 || a >= atoms) return false;
            out.append(s.data(), 30);
            for (int d = 0; d < 3; ++d) {
                if (!fixed8(out, coords[3*a + d])) return false;
            }
            out.append(s.data() + 54, s.size() - 54);
            ++a;
        } else {
            out.append(s.data(), s.size());
        }
        out.append(newline);
    }
    if (a != atoms) return false;
    out.append("ENDMDL").append(newline);
    return true;
}

// Status 0 requests Python fallback before a file has been opened. A negative
// status is a file error and must not cause a second write attempt.
PUBLIC int emit_top(const PathChar* name, const char* raw, int length, const char* header,
                    const float* coords, int atoms) noexcept {
    if (!name) return 0;
    try {
        std::string out;
        if (!build_model(out, raw, length, header, coords, atoms)) return 0;
        return write_new(name, out);
    } catch (...) {
        // Do not propagate allocation failures across the C ABI.
        return 0;
    }
}

// Return the uncompressed pose byte count for the journal, or zero on failure.
PUBLIC int format_top(char* dst, int cap, const char* raw, int length, const char* header,
                      const float* coords, int atoms) noexcept {
    if (!dst || cap <= 0) return 0;
    try {
        std::string out;
        if (!build_model(out, raw, length, header, coords, atoms)
            || out.size() > static_cast<size_t>(cap)) return 0;
        out.copy(dst, out.size());
        return static_cast<int>(out.size());
    } catch (...) {
        return 0;
    }
}

// Publish each committed pose exclusively. Use a protected Windows handle or
// Linux staging file. The journal remains authoritative for missing outputs.
static bool publish_pose(const PathChar* name, const std::string& out) {
#ifdef _WIN32
    // Mark the new file for rollback before writing. With no sharing,
    // a second process cannot read an incomplete record. Clear the flag
    // only after a successful full write, then make the file available.
    HANDLE h = CreateFileW(name, GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    FILE_DISPOSITION_INFO rollback{TRUE}, keep{FALSE};
    DWORD done = 0;
    const bool ok = SetFileInformationByHandle(h, FileDispositionInfo, &rollback, sizeof(rollback))
                 && WriteFile(h, out.data(), static_cast<DWORD>(out.size()), &done, nullptr)
                 && done == out.size()
                 && SetFileInformationByHandle(h, FileDispositionInfo, &keep, sizeof(keep));
    return CloseHandle(h) && ok;
#else
    return write_new(name, out) == 1;
#endif
}

// Publish a journaled writer block outside the GIL. Report the successful prefix.
PUBLIC int publish_many(int count, const PathChar** paths, const char** data,
                        const int* sizes) noexcept {
    if (!paths || !data || !sizes || count < 1 || count > 64) return 0;
    for (int i = 0; i < count; ++i) {
        try {
            if (!paths[i] || !data[i] || sizes[i] <= 0 || sizes[i] > 140000
                || !publish_pose(paths[i], std::string(data[i], sizes[i]))) return i;
        } catch (...) {
            return i;
        }
    }
    return count;
}
