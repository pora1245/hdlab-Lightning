// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>

namespace hdlab::fitq {
struct DecodeSplitPlan {
    unsigned tiles{}, splits{1}, threads{256};
    uint64_t partial_bytes{};
};

// Short, wide dense projections can use a second wave with four K blocks per CTA.
// Payload includes any masked route slots, even
// when only a fraction of the slots is expected to be local to this rank.
constexpr DecodeSplitPlan plan_decode_split(unsigned m, unsigned n, unsigned k,
        unsigned groups, unsigned sms, unsigned active_ctas_per_sm, uint64_t bytes,
        unsigned planes = 1, unsigned live_groups = 0, bool allow_short_wide = false) {
    if (!m || m > 64 || !n || n % 128 || !k || k % 128 || !groups ||
        !sms || !active_ctas_per_sm || !planes) return {};
    const uint64_t tiles = uint64_t(n / 128) * groups * ((m + 7) / 8);
    if (tiles > UINT32_MAX || tiles * 128 * m > UINT32_MAX) return {};
    const uint64_t live = live_groups && live_groups < groups
        ? tiles / groups * live_groups : tiles;
    const uint64_t per = 4ull * m * n * groups * planes;
    const bool short_wide = allow_short_wide && groups == 1 && planes == 1 && m <= 8 && n >= k &&
                            k / 128 < 16 && active_ctas_per_sm > 1;
    const auto target = uint64_t(sms) * (short_wide ? 2 : 1);
    const auto want = (target + live - 1) / live;
    const bool narrow_batch = planes == 1 && m > 8 && live < sms && n < k;
    const auto blocks_per_split = short_wide || narrow_batch ? 4u : 8u;
    const auto splits = std::min({want, uint64_t(k / 128 / blocks_per_split), bytes / per, uint64_t(65535)});
    if (splits < 2) return {unsigned(tiles), 1, 256, 0};
    // Use additional in-CTA K warps only when all of them have work.
    const unsigned blocks = unsigned(k / 128 / splits);
    const unsigned units = std::min(blocks, active_ctas_per_sm);
    return {unsigned(tiles), unsigned(splits), units >= 2 ? 512u : 256u, per * splits};
}
constexpr bool fits_wave(uint64_t blocks, unsigned sms, unsigned resident) {
    return blocks && blocks <= uint64_t(sms) * resident;
}
// Count the complete grid, including masked segments and remote routes.
// Keep at least two K blocks per CTA and bound the last-arrival reduction.
constexpr unsigned m1_splits(unsigned k, unsigned live_tiles, unsigned sms,
        unsigned resident, uint64_t bytes, uint64_t plane_bytes) {
    if (!live_tiles || !sms || !resident || !plane_bytes || k % 128) return 1;
    // An extra partial wave can cost as much as the full first wave.
    const uint64_t target = uint64_t(sms) * resident;
    const auto want = target / live_tiles;
    return unsigned(std::max<uint64_t>(1, std::min({want, uint64_t(k / 256),
                                     bytes / plane_bytes, uint64_t(32)})));
}
// Two M8 accumulator sets share a decoded weight. Use the actual
// 256-thread split kernel's capacity, even for masked output segments.
constexpr DecodeSplitPlan plan_dense_wave(unsigned m, unsigned n, unsigned k, unsigned groups,
                                       unsigned sms, unsigned resident, uint64_t bytes) {
    if (m < 2 || m > 32 || !groups || !sms || !resident || !n || n % 128 ||
        !k || k % 128 || uint64_t(n) * groups > UINT32_MAX / m) return {};
    const unsigned tiles = n / 128 * groups * ((m + 15) / 16);
    const uint64_t per = 4ull * m * n * groups;
    const auto want = (uint64_t(sms) + tiles - 1) / tiles;
    const auto cap = uint64_t(sms) * resident / tiles;
    const unsigned splits = unsigned(std::min({want, cap, uint64_t(k / 512),
                                               bytes / per, uint64_t(65535)}));
    if (splits < 2) return {tiles, 1, 256, 0};
    return {tiles, splits, 256, per * splits};
}
constexpr bool pipeline_splits(DecodeSplitPlan& plan, unsigned m, unsigned n, unsigned k,
                               unsigned groups, unsigned sms, uint64_t bytes) {
    if (!plan.tiles || !sms || !groups || !n || !m || k%128) return false;
    if (plan.tiles >= 2ull*sms) {
        plan.splits = 1;
        plan.partial_bytes = 0;
    } else if (plan.splits == 1) {
        const auto need = 8ull*m*n*groups;
        if (k < 256 || bytes < need) return false;
        plan.splits = 2;
        plan.partial_bytes = need;
    }
    return true;
}
} // namespace hdlab::fitq
