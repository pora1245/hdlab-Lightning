#pragma once
#include <cstddef>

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
            (g.rows != rows && g.rows > pad_limit) || !fits(g.rows)) continue;
        if (!best || g.rows < best->rows) best = &g;
    }
    return best;
}
} // namespace hdlab
