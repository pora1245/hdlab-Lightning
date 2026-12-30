// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
namespace hdlab::epilogue {
__device__ __forceinline__ float mhc_mad(float x, float y, float z) {
#if HDLAB_FAST_FMAD
    return fmaf(x, y, z);
#else
    return x * y + z;
#endif
}
__device__ __forceinline__ float mhc_exp(float x) {
#if HDLAB_FAST_FMAD
    return __expf(x);
#else
    return expf(x);
#endif
}
__device__ __forceinline__ float mhc_rcp(float x) {
#if HDLAB_FAST_FMAD
    return __fdividef(1.f, x);
#else
    return 1.f / x;
#endif
}

// One half warp owns a complete 4x4 matrix. XOR 1,2 traverses
// columns within a row and XOR 4,8 traverses rows within a column.
__device__ __forceinline__ void sinkhorn_warp(
    const float* mix, float inv, const float* scale, const float* base,
    float* pre, float* post, float* comb, float pre_eps, float eps, float alpha, int iters) {
    int i = threadIdx.x;
    if (i < 8) {
        float v = mhc_mad(mix[i] * inv, scale[i / 4], base[i]);
        float sig = mhc_rcp(1.f + mhc_exp(-v));
        if (i < 4) pre[i] = sig + pre_eps;
        else post[i - 4] = sig * alpha;
    }
    if (i >= 16) return;
    constexpr unsigned mask = 0xffff;
    float x = mhc_mad(mix[8+i] * inv, scale[2], base[8+i]);
    float peak = fmaxf(x, __shfl_xor_sync(mask, x, 1));
    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, 2));
    x = mhc_exp(x - peak);
    for (int it = 0; it < iters; ++it) {
        float r = x + __shfl_xor_sync(mask, x, 1);
        r += __shfl_xor_sync(mask, r, 2);
        x = mhc_mad(x, mhc_rcp(r + (it ? eps : 0.f)), it ? 0.f : eps);
        float c = x + __shfl_xor_sync(mask, x, 4);
        c += __shfl_xor_sync(mask, c, 8);
        x *= mhc_rcp(c + eps);
    }
    comb[i] = x;
}

} // namespace hdlab::epilogue
