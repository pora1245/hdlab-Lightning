// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_prefill_job.hpp"
#include <cstdint>
#include <algorithm>

namespace hdlab::fitq20::prefill::s8 {
struct BatchPlan {
    unsigned batch{}, capacity{};
    uint64_t packed{}, exchange{}, queue{};
};
inline BatchPlan batches(unsigned slots, unsigned h, unsigned d, unsigned experts,
                         uint64_t extra, uint64_t gather, uint64_t partial) {
    const uint64_t exchange=4ull*slots*d, packed=2ull*h*d;
    if (!slots || !experts || !packed || exchange>partial || gather>extra) return {};
    const unsigned cap=job_capacity(slots,experts,64);
    // One size per batch, two prefix words per expert, one counter per row.
    const uint64_t queue=(4ull*(slots+3ull*experts)+sizeof(Job)*cap+255)&~255ull;
    const uint64_t room=extra-gather;
    if (room<queue || room-queue<packed) return {};
    return {unsigned(std::min<uint64_t>(experts,(room-queue)/packed)),cap,packed,exchange,queue};
}
} // namespace hdlab::fitq20::prefill::s8
