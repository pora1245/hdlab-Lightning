#pragma once
#include "quant/fitq10/fitq10_device.cuh"

#if HDLAB_FAST_FMAD
#ifndef HDLAB_ROUTED_STREAM_V2
#define HDLAB_ROUTED_STREAM_V2 1
#endif
#if HDLAB_ROUTED_STREAM_V2
namespace hdlab::fitq10::sm80 {
// Adjacent warps share t5 sectors briefly. Allow L1 reuse, but prefer
// replacing these packets over the activation vectors reused across CTAs.
__device__ __forceinline__ uint2 routed_fine_pair(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}

__device__ __forceinline__ unsigned routed_fine_word(const void* p) {
    unsigned v;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
} // namespace hdlab::fitq10::sm80
#endif
#endif
