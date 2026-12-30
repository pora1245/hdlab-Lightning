#pragma once
#include <algorithm>
#include <span>
#include <atomic>
#include <stdexcept>
#include <type_traits>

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
inline constexpr int max_tp = 4;
inline int group_min_sm(std::span<const int> sms) {
    if (sms.empty() || sms.size() > max_tp)
        throw std::invalid_argument("invalid TP group");
    int n = *std::min_element(sms.begin(), sms.end());
    if (n <= 0) throw std::invalid_argument("invalid SM count");
    return n;
}
inline std::atomic<int> group_sms{1};
inline void set_runtime_group_min_sm(int n) {
    if (n <= 0) throw std::invalid_argument("invalid SM count");
    group_sms.store(n, std::memory_order_relaxed);
}
inline int runtime_group_min_sm() { return group_sms.load(std::memory_order_relaxed); }

inline constexpr int woa_splitk(int rows) { return rows <= 8 ? 1 : 4; }
}
