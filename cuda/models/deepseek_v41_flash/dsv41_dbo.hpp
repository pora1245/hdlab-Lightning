#pragma once
#include "dsv41_page_table.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace hdlab::dsv41 {

struct DboConfig {
    bool enabled{false};
    int min_rows{32};
    int min_segments{2};
};

struct DboSplit {
    bool active{};
    int mb_row_offset[2]{};
    int mb_row_count[2]{};
    int mb_seg_offset[2]{};
    int mb_seg_count[2]{};

    // abs_start is the first token position for a single-segment split.
    static constexpr DboSplit plan(std::span<const int> seg_lengths, const DboConfig& cfg, int abs_start = 0) {
        if (cfg.min_rows < 0 || cfg.min_segments < 0)
            throw std::invalid_argument("invalid DBO thresholds");
        if (abs_start < 0) throw std::invalid_argument("negative DBO start position");
        int rows = 0;
        for (int n : seg_lengths) {
            if (n <= 0 || n > std::numeric_limits<int>::max() - rows)
                throw std::invalid_argument("invalid DBO segment length");
            rows += n;
        }
        const int segments = int(seg_lengths.size());
        const DboSplit bypass{false, {0, rows}, {rows, 0}, {0, segments}, {segments, 0}};
        if (!cfg.enabled || rows < cfg.min_rows || !segments) return bypass;
        const int min_microbatch = std::max(16, cfg.min_rows / 4);

        if (segments == 1) {
            // Both slices refer to segment 0. Rebase mb1's position by its row offset.
            if (rows <= tokens_per_page) return bypass;
            const int64_t midpoint = int64_t(abs_start) + rows / 2;
            const auto page = (midpoint + tokens_per_page / 2) / tokens_per_page;
            const int cut = int(page * tokens_per_page - abs_start);
            if (cut < min_microbatch || rows - cut < min_microbatch) return bypass;
            return {true, {0, cut}, {cut, rows - cut}, {0, 0}, {1, 1}};
        }
        if (segments < cfg.min_segments) return bypass;

        // Every legal contiguous split is a prefix. Prefer the earliest on a tie.
        int cut = 0, pivot = 0, best = rows, prefix = 0;
        for (int i = 1; i < segments; ++i) {
            prefix += seg_lengths[i - 1];
            const int suffix = rows - prefix;
            const int diff = prefix > suffix ? prefix - suffix : suffix - prefix;
            if (diff < best) {
                best = diff;
                cut = prefix;
                pivot = i;
            }
            if (prefix >= suffix) break;
        }
        if (cut < min_microbatch || rows - cut < min_microbatch) return bypass;
        return {true, {0, cut}, {cut, rows - cut}, {0, pivot}, {pivot, segments - pivot}};
    }
};

struct DboScratchLayout {
    size_t offset[2]{};
    size_t size[2]{};

    // Equal aligned arenas. A zero slice means the caller must bypass overlap.
    static constexpr DboScratchLayout partition(size_t total_bytes, size_t align = 256) {
        if (!align) throw std::invalid_argument("zero DBO scratch alignment");
        const size_t half = (total_bytes / 2 / align) * align;
        return {{0, half}, {half, half}};
    }
    constexpr bool disjoint(size_t total_bytes) const {
        // Subtraction avoids wrapping at the end of the address space.
        return offset[0] <= offset[1] && size[0] <= offset[1] - offset[0] &&
               offset[1] <= total_bytes && size[1] <= total_bytes - offset[1];
    }
};

} // namespace hdlab::dsv41
