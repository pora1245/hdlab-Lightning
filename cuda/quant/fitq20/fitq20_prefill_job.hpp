// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace hdlab::fitq20::prefill {
struct Job { unsigned expert, first, count; };

// Sum of ceil(population / tile) over nonempty experts. No padding of rows.
inline constexpr unsigned job_capacity(unsigned slots, unsigned experts, unsigned tile) {
    const unsigned live = slots < experts ? slots : experts;
    return live + (slots - live) / tile;
}
// Split only underfilled waves. The two projections share storage with
// the later Down pass, and each K128 produces 128 integer dots per tile.
inline constexpr unsigned split_parts(unsigned slots, unsigned tiles, unsigned blocks, unsigned sms) {
    if (!slots || !tiles || !blocks || !sms) return 0;
    const auto jobs = 1ull*slots*tiles;
    const auto parts = (2ull*sms + jobs-1)/jobs;
    return parts <= 1 ? 0 : parts < blocks ? unsigned(parts) : blocks;
}
inline constexpr unsigned long long split_bytes(unsigned slots, unsigned h, unsigned d) {
    return 2ull*slots*(h/128)*d*sizeof(int);
}
} // namespace hdlab::fitq20::prefill
