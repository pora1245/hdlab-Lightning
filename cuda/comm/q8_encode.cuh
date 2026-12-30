// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "comm/q8_layout.hpp"
#include <cuda_runtime.h>
namespace hdlab::comm::rows {
struct Packet {
    unsigned data;
    float scale;
};

__device__ __forceinline__ Packet encode(float4 x) {
    float peak = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
    for (int off = 8; off; off >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, off, 16));
    // Never publish zero as the scale of a nonzero (subnormal) block.
    peak = peak ? fmaxf(peak, 1.e-30f) : 0.f;
    const float inv = peak ? __fdiv_rn(127.f, peak) : 0.f;
    auto byte = [&](float v) { return unsigned(max(-127, min(127, __float2int_rn(v * inv))) & 255); };
    return {byte(x.x) | (byte(x.y) << 8) | (byte(x.z) << 16) | (byte(x.w) << 24),
            peak ? peak * (1.f / 127.f) : 1.f};
}

} // namespace hdlab::comm::rows
