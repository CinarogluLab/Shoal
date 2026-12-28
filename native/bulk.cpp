#include "host.h"

// Top-pose writing uses a single Python/native transition per group, then
// writes distinct, exclusively created files without touching Python objects.
// Keep the prototype's emit_many ABI and return one status per input slot.
PUBLIC void emit_many(int n, const PathChar** paths, const char** raw, const int* lengths,
                      const char** headers, const float** coordinates, const int* atoms,
                      int* statuses) noexcept {
    if (n < 1 || !paths || !raw || !lengths || !headers || !coordinates || !atoms || !statuses)
        return;
    for (int i = 0; i < n; ++i) {
        statuses[i] = emit_top(paths[i], raw[i], lengths[i], headers[i], coordinates[i], atoms[i]);
    }
}
