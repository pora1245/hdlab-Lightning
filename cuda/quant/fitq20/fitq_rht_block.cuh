// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_rht.cuh"

#ifdef __CUDACC__
namespace hdlab::fitq20::gpu {
// One warp owns one 128-value A8 block. Only lane zero consumes the term.
__device__ __forceinline__ float quantize_rht128(float4 v, unsigned lane, unsigned rot_in,
                                                 uint32_t* packed, float* scale_out, int* raw_sum = nullptr) {
    warp_fwht_128(v, lane, rot_in);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 1e-8f);
    const float s_inv = __fdiv_rn(127.0f, amax);
    const float scale = __fdiv_rn(amax, 127.0f);
    int32_t sum_a = 0;
    *packed = pack_a8_4(v, s_inv, sum_a);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
    if (lane == 0u) {
        *scale_out = scale;
        if (raw_sum) *raw_sum = sum_a;
    }
    return __fmul_rn(scale, __int2float_rn(sum_a));
}

} // namespace hdlab::fitq20::gpu
#endif
