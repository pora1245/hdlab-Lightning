// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_prefill_job.hpp"

namespace hdlab::fitq20::prefill::s8 {
#ifdef __CUDACC__
#define FITQ_PLAN_HD __host__ __device__
#else
#define FITQ_PLAN_HD
#endif

// Long jobs precede short jobs. Each projection owns a separate stable
// range per (height, codec). Order inside that range is immaterial.
FITQ_PLAN_HD constexpr unsigned short_jobs(unsigned count) {
    return count%128 && count%128<=64;
}
FITQ_PLAN_HD constexpr unsigned long_jobs(unsigned count) {
    return count/128 + (count%128>64);
}
// Gate and Down share the histogram. The first three buckets are
// 32/64/128 and Down additionally combines consecutive 128-row jobs.
FITQ_PLAN_HD constexpr unsigned bucket(unsigned rows) {
    return rows<=32 ? 0 : rows<=64 ? 1 : rows<=128 ? 2 : 3;
}
FITQ_PLAN_HD constexpr unsigned bucket_jobs(unsigned n,unsigned tile,unsigned b) {
    return (tile==(32u<<b) ? n/tile : 0u) + (n%tile && bucket(n%tile)==b);
}
struct Work { unsigned job, tile; };
struct Layout {
    unsigned full, total, tiles;
    FITQ_PLAN_HD constexpr unsigned tasks() const {
        return full*tiles+(total-full)*((tiles+1)/2);
    }
    // Two half-sized warp groups share one CTA for adjacent N tiles.
    FITQ_PLAN_HD constexpr Work at(unsigned task) const {
        if (task<full*tiles) return {task/tiles,task%tiles};
        task-=full*tiles;
        const unsigned pairs=(tiles+1)/2;
        return {full+task/pairs,2*(task%pairs)};
    }
};
// Positive FP32 bit patterns are monotonic. A 23-bit distance in
// units of 16 bit patterns spans almost 16 exponent steps. Saturation
// is safe: magnitudes that small already round to zero under the block
// peak, hence also under the (no smaller) row peak.
FITQ_PLAN_HD constexpr unsigned pack_delta(unsigned value,unsigned peak) {
    const unsigned sign=(value>>8)&0x800000u;
    const unsigned distance=(peak-(value&0x7fffffffu)+8u)>>4;
    return sign|(distance<0x7fffffu ? distance : 0x7fffffu);
}
FITQ_PLAN_HD constexpr unsigned unpack_delta(unsigned packed,unsigned peak) {
    const unsigned distance=packed&0x7fffffu;
    return distance==0x7fffffu ? 0u : (peak-(distance<<4))|((packed&0x800000u)<<8);
}
#undef FITQ_PLAN_HD
} // namespace hdlab::fitq20::prefill::s8
