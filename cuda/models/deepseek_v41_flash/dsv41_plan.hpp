#pragma once
#include <algorithm>
#include <span>

namespace hdlab::dsv41 {
// Each segment has at least one row. Verify emits a prediction for every
// input row, so the number of predictions cannot identify single-token batches.
template <class Segment>
inline bool uniform_positions(std::span<const Segment> segments, std::span<const int> input) {
    return segments.size() == input.size() && std::all_of(segments.begin(), segments.end(), [&](auto &seg) {
        return seg.start == segments.front().start;
    });
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int row_position(int start, int local_row, bool uniform) {
    return start + (uniform ? 0 : local_row);
}

// Replicated projections must choose the same reduction tree on every rank.
inline constexpr int min_sm_count = 108;
inline constexpr int woa_splitk(int rows) { return rows <= 8 ? 1 : 4; }
}
