// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <initializer_list>

namespace hdlab::core {
// Context and batch are independent axes. Callers must isolate padding writes.
struct DecodeGraphPolicy {
    static constexpr unsigned rows[] = {1, 2, 4, 8, 16, 24, 32};
    static unsigned pick_bucket(unsigned live, unsigned limit);
    static constexpr bool eligible(bool decode, int rows, int low, int high) {
        return decode && rows > 0 && rows >= low && rows <= high;
    }
    static constexpr int bucket(int width, int limit) {
        if (width < 0 || width > limit) return -1;
        for (int bound : {0, 256, 1024, 4096, 16384, 65536, 131072, 262144, 524288})
            if (width <= bound && bound <= limit) return bound;
        return limit;
    }
};
} // namespace hdlab::core

namespace hdlab {
// The caller defines the executable layout, padding limit and resource checks.
template<class Graph, class Fits>
const Graph* pick_bucket(const Graph* table, std::size_t count, unsigned rows,
                         bool long_context, unsigned pad_limit, Fits fits) {
    if (!rows) return nullptr;
    const Graph* best = nullptr;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& g = table[i];
        if (!g.exec || g.long_context != long_context || g.rows < rows ||
            (g.rows != rows && g.rows > pad_limit) || !fits(g)) continue;
        if (!best || g.rows < best->rows) best = &g;
    }
    return best;
}
} // namespace hdlab

inline unsigned hdlab::core::DecodeGraphPolicy::pick_bucket(unsigned live, unsigned limit) {
    struct Shape { unsigned rows; bool exec = true, long_context = false; };
    Shape table[sizeof(rows) / sizeof(*rows)];
    for (unsigned i = 0; i < sizeof(rows) / sizeof(*rows); ++i) table[i].rows = rows[i];
    auto shape = hdlab::pick_bucket(table, sizeof(table) / sizeof(*table), live, false,
                                    limit, [=](Shape g) { return g.rows <= limit; });
    return shape ? shape->rows : live;
}
