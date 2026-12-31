#pragma once

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
#include "quant/fractional_q4/fractional_q4.cuh"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_rht.cuh"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_rht.cuh"
#endif
#include "models/muse_glimmer15/glimmer15_kv.hpp"
#include "quant/rht_kv/rht_kv.cuh"
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::glimmer15 {

#ifdef __CUDACC__

__device__ __forceinline__ float sum_sq_u4(uint4 v) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    float s = __fmaf_rn(a0.x, a0.x, 0.0f);
    s = __fmaf_rn(a0.y, a0.y, s);
    s = __fmaf_rn(a1.x, a1.x, s);
    s = __fmaf_rn(a1.y, a1.y, s);
    s = __fmaf_rn(a2.x, a2.x, s);
    s = __fmaf_rn(a2.y, a2.y, s);
    s = __fmaf_rn(a3.x, a3.x, s);
    s = __fmaf_rn(a3.y, a3.y, s);
    return s;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 scale_centered_u4(uint4 xv, uint4 wv, float inv) {
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    uint4 o;
    o.x = pack_bf16x2(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
    o.y = pack_bf16x2(x1.x * inv * (1.0f + w1.x), x1.y * inv * (1.0f + w1.y));
    o.z = pack_bf16x2(x2.x * inv * (1.0f + w2.x), x2.y * inv * (1.0f + w2.y));
    o.w = pack_bf16x2(x3.x * inv * (1.0f + w3.x), x3.y * inv * (1.0f + w3.y));
    return o;
}

__device__ __forceinline__ uint4 bf16_add_u4(uint4 a, uint4 b) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));
    uint4 o;
    o.x = pack_bf16x2(a0.x + b0.x, a0.y + b0.y);
    o.y = pack_bf16x2(a1.x + b1.x, a1.y + b1.y);
    o.z = pack_bf16x2(a2.x + b2.x, a2.y + b2.y);
    o.w = pack_bf16x2(a3.x + b3.x, a3.y + b3.y);
    return o;
}

__device__ __forceinline__ float block_reduce_sum(float sum, float* sm) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

// Vectorized Weight-less RMSNorm
__global__ __launch_bounds__(256, 4)
void rmsnorm_weightless_kernel(__nv_bfloat16* __restrict__ out,
                               const __nv_bfloat16* __restrict__ x,
                               uint32_t rows,
                               uint32_t dim,
                               float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(r) * dim);
    uint4* yr = reinterpret_cast<uint4*>(out + size_t(r) * dim);
    __shared__ float sm[8];

    float sum = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum += sum_sq_u4(__ldg(xr + c));
    }
    const float inv = powf(block_reduce_sum(sum, sm) / float(dim) + eps, -0.5f);
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 xv = __ldg(xr + c);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        yr[c] = uint4{
            pack_bf16x2(x0.x * inv, x0.y * inv),
            pack_bf16x2(x1.x * inv, x1.y * inv),
            pack_bf16x2(x2.x * inv, x2.y * inv),
            pack_bf16x2(x3.x * inv, x3.y * inv)
        };
    }
}

// Vectorized Centered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * (1.0 + w)
template<bool FusedResAdd>
__global__ __launch_bounds__(256, 4)
void rmsnorm_centered_kernel(__nv_bfloat16* __restrict__ out,
                             __nv_bfloat16* __restrict__ residual_inout,
                             const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w,
                             uint32_t rows,
                             uint32_t dim,
                             float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(r) * dim);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = FusedResAdd ? nullptr : reinterpret_cast<uint4*>(out + size_t(r) * dim);
    uint4* rr = FusedResAdd ? reinterpret_cast<uint4*>(residual_inout + size_t(r) * dim) : nullptr;
    __shared__ float sm[8];

    float sum = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum += sum_sq_u4(__ldg(xr + c));
    }
    const float inv = rsqrtf(block_reduce_sum(sum, sm) / float(dim) + eps);
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 nrm = scale_centered_u4(__ldg(xr + c), __ldg(wr + c), inv);
        if constexpr (FusedResAdd) {
            rr[c] = bf16_add_u4(rr[c], nrm);
        } else {
            yr[c] = nrm;
        }
    }
}

// Fused Post-Norm + Residual Add + Pre-Norm (eliminates 1 launch & 1 round-trip of residual per layer!)
__global__ __launch_bounds__(256, 4)
void rmsnorm_centered_res_prenorm_kernel(__nv_bfloat16* __restrict__ norm_out,
                                         __nv_bfloat16* __restrict__ residual_inout,
                                         const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ post_w,
                                         const __nv_bfloat16* __restrict__ pre_w,
                                         uint32_t rows,
                                         uint32_t dim,
                                         float post_eps,
                                         float pre_eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(r) * dim);
    const uint4* pw = reinterpret_cast<const uint4*>(post_w);
    const uint4* nw = reinterpret_cast<const uint4*>(pre_w);
    uint4* rr = reinterpret_cast<uint4*>(residual_inout + size_t(r) * dim);
    uint4* yr = reinterpret_cast<uint4*>(norm_out + size_t(r) * dim);
    __shared__ float sm[8];

    float sum1 = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum1 += sum_sq_u4(__ldg(xr + c));
    }
    const float inv1 = rsqrtf(block_reduce_sum(sum1, sm) / float(dim) + post_eps);

    float sum2 = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 nrm1 = scale_centered_u4(__ldg(xr + c), __ldg(pw + c), inv1);
        const uint4 res = bf16_add_u4(rr[c], nrm1);
        rr[c] = res;
        sum2 += sum_sq_u4(res);
    }
    const float inv2 = rsqrtf(block_reduce_sum(sum2, sm) / float(dim) + pre_eps);
    for (uint32_t c = tid; c < d8; c += 256u) {
        yr[c] = scale_centered_u4(rr[c], __ldg(nw + c), inv2);
    }
}


#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
// Fused CenteredRMSNorm + W4A8 ActQ8 prequantization (shared epilogue helper in quant/fractional_q4).
// Eliminates separate prequant launch & global round-trip of normalized hidden state.
__global__ __launch_bounds__(256, 4)
void rmsnorm_centered_prequant_kernel(__nv_bfloat16* __restrict__ out_bf16,
                                      int8_t* __restrict__ q_out,
                                      float* __restrict__ scale_out,
                                      int32_t* __restrict__ gsum_out,
                                      const __nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ w,
                                      uint32_t rows,
                                      uint32_t dim,
                                      float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(r) * dim);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = out_bf16 ? reinterpret_cast<uint4*>(out_bf16 + size_t(r) * dim) : nullptr;
    extern __shared__ uint4 sm_x4[];
    auto* sm_x = reinterpret_cast<__nv_bfloat16*>(sm_x4);
    __shared__ float sm[8];
    __shared__ float sm_max[8];
    __shared__ float sm_inv_scale;

    float sum = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum += sum_sq_u4(__ldg(xr + c));
    }
    const float inv = rsqrtf(block_reduce_sum(sum, sm) / float(dim) + eps);
    float amax = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 nrm = scale_centered_u4(__ldg(xr + c), __ldg(wr + c), inv);
        sm_x4[c] = nrm;
        if (yr) yr[c] = nrm;
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm.w));
        amax = fmaxf(amax, fmaxf(fabsf(a0.x), fabsf(a0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a1.x), fabsf(a1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a2.x), fabsf(a2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a3.x), fabsf(a3.y)));
    }
    const uint32_t num_groups = dim / fq4::GROUP_SIZE;
    fq4::quant_smem_bf16_to_act_q8<8u>(
        sm_x, amax, q_out + size_t(r) * dim, scale_out + r,
        gsum_out + size_t(r) * num_groups, dim, sm_max, sm_inv_scale);
}

// Fused Post-Norm + Residual Add + Pre-Norm + W4A8 ActQ8 prequantization.
__global__ __launch_bounds__(256, 4)
void rmsnorm_centered_res_prenorm_prequant_kernel(__nv_bfloat16* __restrict__ norm_out,
                                                  int8_t* __restrict__ q_out,
                                                  float* __restrict__ scale_out,
                                                  int32_t* __restrict__ gsum_out,
                                                  __nv_bfloat16* __restrict__ residual_inout,
                                                  const __nv_bfloat16* __restrict__ x,
                                                  const __nv_bfloat16* __restrict__ post_w,
                                                  const __nv_bfloat16* __restrict__ pre_w,
                                                  uint32_t rows,
                                                  uint32_t dim,
                                                  float post_eps,
                                                  float pre_eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(r) * dim);
    const uint4* pw = reinterpret_cast<const uint4*>(post_w);
    const uint4* nw = reinterpret_cast<const uint4*>(pre_w);
    uint4* rr = reinterpret_cast<uint4*>(residual_inout + size_t(r) * dim);
    uint4* yr = norm_out ? reinterpret_cast<uint4*>(norm_out + size_t(r) * dim) : nullptr;
    extern __shared__ uint4 sm_x4[];
    auto* sm_x = reinterpret_cast<__nv_bfloat16*>(sm_x4);
    __shared__ float sm[8];
    __shared__ float sm_max[8];
    __shared__ float sm_inv_scale;

    float sum1 = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum1 += sum_sq_u4(__ldg(xr + c));
    }
    const float inv1 = rsqrtf(block_reduce_sum(sum1, sm) / float(dim) + post_eps);

    float sum2 = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 nrm1 = scale_centered_u4(__ldg(xr + c), __ldg(pw + c), inv1);
        const uint4 res = bf16_add_u4(rr[c], nrm1);
        rr[c] = res;
        sm_x4[c] = res;
        sum2 += sum_sq_u4(res);
    }
    const float inv2 = rsqrtf(block_reduce_sum(sum2, sm) / float(dim) + pre_eps);
    float amax = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 nrm2 = scale_centered_u4(sm_x4[c], __ldg(nw + c), inv2);
        sm_x4[c] = nrm2;
        if (yr) yr[c] = nrm2;
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm2.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm2.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm2.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nrm2.w));
        amax = fmaxf(amax, fmaxf(fabsf(a0.x), fabsf(a0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a1.x), fabsf(a1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a2.x), fabsf(a2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a3.x), fabsf(a3.y)));
    }
    const uint32_t num_groups = dim / fq4::GROUP_SIZE;
    fq4::quant_smem_bf16_to_act_q8<8u>(
        sm_x, amax, q_out + size_t(r) * dim, scale_out + r,
        gsum_out + size_t(r) * num_groups, dim, sm_max, sm_inv_scale);
}

#endif

// One vector per thread. Fold the four stripes in the same order as the
// 256-thread kernels before reducing the eight warp sums. Each invocation
// has its own warp sums, so the broadcast needs no trailing CTA barrier.
constexpr uint32_t norm_threads = 1024u;
__device__ __forceinline__ float decode_sum_sq(float v, float* stripes, float* sums) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    stripes[t] = v;
    __syncthreads();
    if (t < 256u) {
        float sum = stripes[t] + stripes[t + 256u];
        sum += stripes[t + 512u];
        sum += stripes[t + 768u];
        #pragma unroll
        for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if (!lane) sums[t >> 5] = sum;
    }
    __syncthreads();
    float sum = sums[lane & 7u];
    #pragma unroll
    for (int off = 4; off; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    return sum;
}

__device__ __forceinline__ float absmax_pair(uint32_t bits) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits));
    return fmaxf(fabsf(v.x), fabsf(v.y));
}

__device__ __forceinline__ float absmax_u4(uint4 v) {
    return fmaxf(fmaxf(absmax_pair(v.x), absmax_pair(v.y)),
                 fmaxf(absmax_pair(v.z), absmax_pair(v.w)));
}

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
// Reuse the backend's exact per-row FP16 scale, signed packing and group sums.
// Its first block barrier also publishes the BF16 values to the quantizing warps.
template<uint32_t Warps>
__device__ __forceinline__ void quant_decode_row(const uint4* values, float amax, fq4::ActQ8View act) {
    __shared__ float maxima[Warps], inv;
    const uint32_t r = blockIdx.x;
    fq4::quant_smem_bf16_to_act_q8<Warps>(
        reinterpret_cast<const __nv_bfloat16*>(values), amax,
        act.q + size_t(r) * act.K, act.scale + r,
        act.gsum + size_t(r) * (act.K / fq4::GROUP_SIZE), act.K, maxima, inv);
}
#endif

template<bool Quantize>
__global__ __launch_bounds__(norm_threads)
void decode_res_prenorm_kernel(__nv_bfloat16* __restrict__ norm_out,
                               __nv_bfloat16* __restrict__ hidden,
                               const __nv_bfloat16* __restrict__ proj,
                               const __nv_bfloat16* __restrict__ post_w,
                               const __nv_bfloat16* __restrict__ pre_w,
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
                               fq4::ActQ8View act,
#else
                               uint32_t dim_arg,
#endif
                               float post_eps, float pre_eps) {
    __shared__ float stripes[norm_threads], post[8], pre[8];
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    extern __shared__ uint4 values[];
    const uint32_t dim = act.K;
#else
    const uint32_t dim = dim_arg;
#endif
    const uint32_t t = threadIdx.x;
    const bool valid = t < dim / 8u;
    const size_t idx = size_t(blockIdx.x) * (dim / 8u) + t;
    uint4* residual = reinterpret_cast<uint4*>(hidden);
    const uint4 x = valid ? __ldg(reinterpret_cast<const uint4*>(proj) + idx) : uint4{};
    const uint4 w = valid ? __ldg(reinterpret_cast<const uint4*>(post_w) + t) : uint4{};
    const uint4 h = valid ? residual[idx] : uint4{};
    const uint4 next = valid ? __ldg(reinterpret_cast<const uint4*>(pre_w) + t) : uint4{};
    const float inv1 = rsqrtf(decode_sum_sq(sum_sq_u4(x), stripes, post) / float(dim) + post_eps);
    // Preserve both BF16 roundings at the residual boundary.
    const uint4 res = bf16_add_u4(h, scale_centered_u4(x, w, inv1));
    if (valid) residual[idx] = res;
    const float inv2 = rsqrtf(decode_sum_sq(sum_sq_u4(res), stripes, pre) / float(dim) + pre_eps);
    const uint4 y = scale_centered_u4(res, next, inv2);
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    if constexpr (Quantize) {
        if (valid) values[t] = y;
        quant_decode_row<norm_threads / 32u>(values, absmax_u4(y), act);
    } else if (valid) {
        reinterpret_cast<uint4*>(norm_out)[idx] = y;
    }
#else
    if (valid) {
        reinterpret_cast<uint4*>(norm_out)[idx] = y;
    }
#endif
}

// Batched Standard RMSNorm (final model.language_model.norm: scale = w, NOT 1.0 + w)
// Uses optional device row-index table so it is 100% CUDA-Graph safe.
__global__ __launch_bounds__(256, 4)
void rmsnorm_standard_indexed_kernel(__nv_bfloat16* __restrict__ out,
                                     const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ w,
                                     const uint32_t* __restrict__ src_rows,
                                     uint32_t num_rows,
                                     uint32_t dim,
                                     float eps) {
    const uint32_t i = blockIdx.x;
    if (i >= num_rows) return;
    const uint32_t src_r = src_rows ? src_rows[i] : i;
    const uint32_t tid = threadIdx.x;
    const uint32_t d8 = dim >> 3;
    const uint4* xr = reinterpret_cast<const uint4*>(x + size_t(src_r) * dim);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    uint4* yr = reinterpret_cast<uint4*>(out + size_t(i) * dim);
    __shared__ float sm[8];

    float sum = 0.0f;
    for (uint32_t c = tid; c < d8; c += 256u) {
        sum += sum_sq_u4(__ldg(xr + c));
    }
    const float inv = powf(block_reduce_sum(sum, sm) / float(dim) + eps, -0.5f);
    for (uint32_t c = tid; c < d8; c += 256u) {
        const uint4 xv = __ldg(xr + c);
        const uint4 wv = __ldg(wr + c);
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        yr[c] = uint4{
            pack_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            pack_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            pack_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            pack_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y)
        };
    }
}

using RhtVector = quant::rht_kv::Warp<128>;
static_assert(RhtVector::width == 8);

__device__ __forceinline__ RhtVector rotate_bf16(const __nv_bfloat16* src) {
    RhtVector v;
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j)
        v.values[j] = __bfloat162float(src[RhtVector::lane() * 16 + j]);
    v.rotate();
    return v;
}

// Fold the 32-word row into the bank index for both the full-warp
// normalization stores and the stride-16 subgroup reads.
__device__ __forceinline__ unsigned key_index(unsigned d) { return d ^ (d >> 5); }

// The legacy normalization uses a full warp. Regroup its FP32 RoPE
// result into one eight-lane vector, with a second group handling V.
template<class Page, bool Reciprocal = false>
__device__ __forceinline__ void store_rht_pair(__nv_bfloat16* pool, KvAddress addr,
                                               uint64_t v_stride, const float* key,
                                               const __nv_bfloat16* value) {
    __syncwarp();
    const unsigned group = (threadIdx.x & 31u) / RhtVector::width;
    if (group >= 2) return;
    RhtVector v;
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        const unsigned d = RhtVector::lane() * 16 + j;
        v.values[j] = group ? __bfloat162float(value[d]) : key[key_index(d)];
    }
    v.rotate();
    auto& page = *reinterpret_cast<Page*>(pool + addr.offset + group * v_stride);
    v.store_rotated<Page::slots, Reciprocal>(page, addr.row);
}

template<class Page>
__device__ __forceinline__ RhtVector load_rht(const __nv_bfloat16* pool, KvAddress addr) {
    RhtVector v{};
    v.load_rotated(*reinterpret_cast<const Page*>(pool + addr.offset), addr.row);
    return v;
}

struct VerifyRow {
    uint32_t base;    // Global index of this slot's root in the packed step.
    uint32_t word;    // Bits start at the root, independent of other slots.
    uint32_t kv_pos;  // Contiguous physical KV storage position during verify (= committed_pos + j).
};

// Return the d-th (0-indexed) set bit position in a 32-bit ancestor mask.
// Branchless POPC binary search: zero loops, zero local memory / register spills.
__device__ __forceinline__ unsigned nth_set_bit_32(unsigned word, unsigned d) {
    unsigned pos = 0;
    unsigned c = __popc(word & 0xffffu);
    if (d >= c) { d -= c; pos += 16; word >>= 16; }
    c = __popc(word & 0xffu);
    if (d >= c) { d -= c; pos += 8; word >>= 8; }
    c = __popc(word & 0xfu);
    if (d >= c) { d -= c; pos += 4; word >>= 4; }
    c = __popc(word & 0x3u);
    if (d >= c) { d -= c; pos += 2; word >>= 2; }
    if (d >= (word & 1u)) { pos += 1; }
    return pos;
}

// Keep all split boundaries, tiles and reduction lanes in logical
// sequence order. For verify tokens (logical > root), map logical depth
// d = logical - root to the d-th ancestor's physical KV offset via word.
// Bit-exact with contiguous gap shifting for linear/root-branched trees
// and exact for arbitrary non-contiguous DDTree paths.
__device__ __forceinline__ unsigned branch_kv(unsigned logical, unsigned root, unsigned word, unsigned gap) {
    if (logical <= root || gap == 0u) return logical;
    const unsigned d = logical - root;
    return d < unsigned(__popc(word)) ? root + nth_set_bit_32(word, d) : root + 32u;
}

// Fused per-head weight-less QK-Norm (+ qk_scale_factor on Q) + optional half-split RoPE + KV cache store
template<bool Decode, bool Rht = false>
__global__ __launch_bounds__(Decode ? 32 : 256, Rht ? 2 : 4)
void qk_norm_rope_store_kv_kernel(__nv_bfloat16* __restrict__ q,
                                  const __nv_bfloat16* __restrict__ k_in,
                                  const __nv_bfloat16* __restrict__ v_in,
                                  const uint32_t* __restrict__ positions,
                                  const uint32_t* __restrict__ slot_ids,
                                  const int32_t* __restrict__ page_tables,
                                  __nv_bfloat16* __restrict__ kv_pool,
                                  uint32_t rows,
                                  uint32_t q_heads,
                                  uint32_t kv_heads,
                                  uint32_t head_dim,
                                  float rms_eps,
                                  float qk_scale,
                                  float rope_theta,
                                  uint32_t is_sliding,
                                  uint32_t window_or_pages,
                                  uint64_t layer_stride_elems,
                                  uint64_t slot_or_page_stride_elems,
                                  const VerifyRow* __restrict__ verify = nullptr) {
    const uint32_t warp_gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_heads = q_heads + kv_heads;
    const uint32_t row = Decode ? blockIdx.y : warp_gid / total_heads;
    if (row >= rows) return;
    const uint32_t h_idx = Decode ? blockIdx.x : warp_gid - row * total_heads;
    const bool is_q = h_idx < q_heads;
    const uint32_t head = is_q ? h_idx : (h_idx - q_heads);
    const uint32_t pos = positions[row];
    if (pos == UINT32_MAX) return;  // Verify padding never owns a KV address.
    const uint32_t slot = slot_ids[row];

    const __nv_bfloat16* src = is_q
        ? (q + (size_t(row) * q_heads + head) * head_dim)
        : (k_in + (size_t(row) * kv_heads + head) * head_dim);

    if (head_dim == 4u * warpSize) {
        const float x0 = __bfloat162float(src[lane]);
        const float x1 = __bfloat162float(src[lane + 32u]);
        const float x2 = __bfloat162float(src[lane + 64u]);
        const float x3 = __bfloat162float(src[lane + 96u]);

        // RoPE angles are independent of the Q/K load and warp reduction.
        float s0, c0, s1, c1;
        if (rope_theta > 0.0f) {
            const float neg_log2_theta = -log2f(rope_theta);
            const float f0 = exp2f((float(2u * lane) / (4u * warpSize)) * neg_log2_theta);
            const float f1 = exp2f((float(2u * (lane + 32u)) / (4u * warpSize)) * neg_log2_theta);
            __sincosf(float(pos) * f0, &s0, &c0);
            __sincosf(float(pos) * f1, &s1, &c1);
        }

        float ss = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, x3 * x3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float ms = ss * (1.0f / (4u * warpSize)) + rms_eps;
        const float inv = rsqrtf(ms) * (is_q ? qk_scale : 1.0f);

        float y0 = x0 * inv;
        float y1 = x1 * inv;
        float y2 = x2 * inv;
        float y3 = x3 * inv;

        float r0 = y0, r1 = y1, r2 = y2, r3 = y3;
        if (rope_theta > 0.0f) {
            r0 = y0 * c0 - y2 * s0;
            r2 = y2 * c0 + y0 * s0;
            r1 = y1 * c1 - y3 * s1;
            r3 = y3 * c1 + y1 * s1;
        }

        if (is_q) {
            __nv_bfloat16* dst = q + (size_t(row) * q_heads + head) * head_dim;
            dst[lane]       = __float2bfloat16_rn(r0);
            dst[lane + 32u] = __float2bfloat16_rn(r1);
            dst[lane + 64u] = __float2bfloat16_rn(r2);
            dst[lane + 96u] = __float2bfloat16_rn(r3);
        } else if constexpr (Rht) {
            __shared__ float keys[Decode ? 1 : 8][128];
            float* key = keys[threadIdx.x >> 5];
            key[key_index(lane)] = r0;
            key[key_index(lane + 32)] = r1;
            key[key_index(lane + 64)] = r2;
            key[key_index(lane + 96)] = r3;
            const uint32_t store_pos = verify ? verify[row].kv_pos : pos;
            const auto addr = target_address(slot, store_pos, head, kv_heads, window_or_pages,
                                             slot_or_page_stride_elems, page_tables);
            store_rht_pair<TargetPage, false>(kv_pool, addr, layer_stride_elems, key,
                                              v_in + (size_t(row) * kv_heads + head) * head_dim);
        } else {
            const uint32_t store_pos = verify ? verify[row].kv_pos : pos;
            __nv_bfloat16* k_dst = nullptr;
            __nv_bfloat16* v_dst = nullptr;
            if (is_sliding) {
                const uint32_t rpos = store_pos % window_or_pages;
                __nv_bfloat16* base = kv_pool + size_t(slot) * slot_or_page_stride_elems;
                const size_t off = (size_t(rpos) * kv_heads + head) * head_dim;
                k_dst = base + off;
                v_dst = base + layer_stride_elems + off;
            } else {
                const uint32_t pg = store_pos >> 6;
                const uint32_t po = store_pos & 63u;
                const int32_t phys = page_tables[size_t(slot) * window_or_pages + pg];
                __nv_bfloat16* base = kv_pool + size_t(phys) * slot_or_page_stride_elems;
                const size_t off = (size_t(po) * kv_heads + head) * head_dim;
                k_dst = base + off;
                v_dst = base + layer_stride_elems + off;
            }
            const __nv_bfloat16* vs = v_in + (size_t(row) * kv_heads + head) * head_dim;
            k_dst[lane]       = __float2bfloat16_rn(r0);
            k_dst[lane + 32u] = __float2bfloat16_rn(r1);
            k_dst[lane + 64u] = __float2bfloat16_rn(r2);
            k_dst[lane + 96u] = __float2bfloat16_rn(r3);
            if constexpr (Decode) {
                reinterpret_cast<uint2*>(v_dst)[lane] = __ldg(reinterpret_cast<const uint2*>(vs) + lane);
            } else {
                v_dst[lane]       = vs[lane];
                v_dst[lane + 32u] = vs[lane + 32u];
                v_dst[lane + 64u] = vs[lane + 64u];
                v_dst[lane + 96u] = vs[lane + 96u];
            }
        }
    }
}

// Four contiguous elements per lane in this vectorized head specialization.
// The target F arena covers decode and the largest supported verify batch.
constexpr uint32_t decode_head_dim = 4u * 32u;

struct alignas(16) AttentionPartial {
    float4 out[decode_head_dim / 4u];
    float max_logit;
    float mass;
};

// Keep short contexts in one CTA. All decisions involving context length
// use the current device position, including on replay of a captured graph.
__device__ __forceinline__ uint32_t active_splits(uint32_t length, uint32_t limit) {
    return min(limit, 1u + (length - 1u) / 64u);
}

// FP32 decode and verify (HDLAB_RHT_VERIFY_TC=0 or ExecMode::Strict) share
// decode_split_limit and identical token partitions for bit-exact reduction order.
// Fast TC verify (HDLAB_RHT_VERIFY_TC=1 by default) matches prefill's BF16 MMA
// precision and uses verify_tc_split_limit for bandwidth-efficient Split-K.
__device__ __forceinline__ unsigned rht_splits(unsigned length, unsigned limit) {
    return min(limit, 1u + (length - 1u) / 32u);
}

// Packed query rows include one anchor per block. The selector omits
// anchors, so block s starts at row_start - s in its output.
struct DraftBlock {
    uint32_t slot_id, pos0, row_start, length;
    int32_t anchor;
    uint32_t confidence;
    double draft_temp{};
    uint32_t stop_count{};
    uint64_t draft_seed{}, draft_rng_offset{};
    int32_t stops[16]{};
    uint32_t roots{}, output_start{}, output_count{};
};

struct DraftBatch {
    const DraftBlock* blocks;
    const uint32_t* row_slots; // index into blocks, including anchor rows

    __device__ __forceinline__ const DraftBlock& at(uint32_t row) const {
        return blocks[row_slots[row]];
    }
};

// Each group works on one token. The drafter's temporary bidirectional
// block stays BF16 in memory and joins the context in rotated FP32 space.
struct RhtAttention {
    const __nv_bfloat16* q;
    const __nv_bfloat16* gate;
    const __nv_bfloat16* pool;
    const uint32_t* positions;
    const uint32_t* slots;
    const int32_t* tables;
    uint32_t heads, kv_heads, capacity, window;
    uint64_t v_stride, stride;
    float scale;
    const VerifyRow* verify;
    const __nv_bfloat16* block_k{};
    const __nv_bfloat16* block_v{};
    uint32_t slot{}, pos0{};
};

// A padded row may exceed the real-row split scratch capacity. Split kernels
// skip it entirely and the merge writes zeros without reading any partials.
template<class Out>
__device__ __forceinline__ void zero_attention(Out* out, size_t head, unsigned heads = 1,
                                               unsigned threads = blockDim.x) {
    for (unsigned i = threadIdx.x & (threads - 1u); i < heads * decode_head_dim; i += threads)
        out[head * decode_head_dim + i] = Out(0.f);
}

template<class Out>
__device__ __forceinline__ void finish_rht(RhtVector& acc, float mass, const __nv_bfloat16* gate,
                                           Out* out, size_t head) {
    const float inv = mass > 0.f ? 1.f / mass : 0.f;
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) acc.values[j] *= inv;
    acc.inverse();
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        const size_t i = head * 128 + RhtVector::lane() * 16 + j;
        float x = acc.values[j];
        if (gate) x /= 1.f + __expf(-__bfloat162float(gate[i]));
        out[i] = Out(x);
    }
}

// Form groups relative to the slot anchor, independent of graph padding.
// Both launches use this predicate so each real partial has exactly one writer.
__device__ __forceinline__ unsigned verify_group(const RhtAttention& a, unsigned first,
                                                 unsigned rows, unsigned limit) {
    if (a.verify[first].kv_pos != a.positions[first]) return 0;
    const unsigned end = a.positions[first] + 1;
    if (!end) return 0;
    const unsigned length = a.window ? min(end, a.window) : end;
    const unsigned splits = rht_splits(length, limit);
    unsigned n = 1;
    #pragma unroll 1
    for (; n < 4 && first + n < rows; ++n) {
        const unsigned row = first + n;
        if (a.positions[row] == UINT32_MAX || a.slots[row] != a.slots[first] ||
            a.verify[row].base != a.verify[first].base) break;
        if (a.verify[row].kv_pos != a.positions[row] || a.positions[row] + 1 != end + n ||
            (a.window && end <= a.window && end + n > a.window) ||
            rht_splits(a.window ? min(end + n, a.window) : end + n, limit) != splits) return 0;
    }
    return n > 1 ? n : 0;
}

template<bool Split, bool Masked, class Out, bool Draft = false, bool Batched = false, bool Fallback = false>
__global__ __launch_bounds__(128, Draft ? 3 : 6)
void rht_attention_kernel(RhtAttention a, Out* out, AttentionPartial* partials, DraftBatch batch = {}) {
    static_assert(!Batched || Draft);
    constexpr unsigned groups = 16;
    const unsigned row = blockIdx.y, h = blockIdx.x;
    const unsigned kvh = h / (a.heads / a.kv_heads);
    const size_t head = size_t(row) * a.heads + h;
    unsigned first = 0, length = gridDim.y;
    if constexpr (Batched) {
        const auto& b = batch.at(row);
        first = b.row_start;
        length = b.length;
        a.pos0 = b.pos0;
        a.slot = b.slot_id;
    }
    const unsigned pos = Draft ? a.pos0 + (row - first) : a.positions[row];
    if (!Draft && pos == UINT32_MAX) {
        if constexpr (!Split) zero_attention(out, head);
        return;
    }
    if constexpr (Fallback) {
        const unsigned base = row - (row - a.verify[row].base) % 4;
        if (verify_group(a, base, gridDim.y, gridDim.z)) return;
    }
    const unsigned slot = Draft ? a.slot : a.slots[row];
    const unsigned start = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    const unsigned end = Draft ? a.pos0 + length : pos + 1;
    const unsigned root = Masked ? a.positions[a.verify[row].base] : end;
    const unsigned word = Masked ? a.verify[row].word : 0;
    const unsigned gap = Masked ? a.verify[row].kv_pos - pos : 0;
    const unsigned splits = Split ? rht_splits(end - start, gridDim.z) : 1;
    if (blockIdx.z >= splits) return;

    const unsigned tid = threadIdx.x;
    const unsigned group = tid / RhtVector::width, lane = RhtVector::lane();
    const unsigned mask = 0xffu << ((group & 3) * 8);
    __shared__ float query[16][8];
    if (!group) {
        const auto q = rotate_bf16(a.q + head * 128);
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) query[j][lane] = q.values[j];
    }
    __syncthreads();
    RhtVector q, acc{};
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) q.values[j] = query[j][lane];
    float m = -1e30f, mass = 0.f;
    const KvSpans spans(start, a.capacity, a.tables);
    for (unsigned i = start + blockIdx.z * groups + group; i < end; i += groups * splits) {
        const unsigned t = Masked ? branch_kv(i, root, word, gap) : i;
        if constexpr (Masked) {
            if (t >= root && ((t - root) >= 32u || !(word & (1u << (t - root))))) continue;
        }
        RhtVector k, v;
        // Issue both cache reads before the dot, keeping V in four
        // registers until its softmax probability is available.
        RhtVector::Codes value;
        float sk = 1.f;
        if constexpr (Draft) {
            if (t >= a.pos0) {
                const size_t off = (size_t(first + (t - a.pos0)) * a.kv_heads + kvh) * 128;
                k = rotate_bf16(a.block_k + off);
                v = rotate_bf16(a.block_v + off);
            } else {
                const auto addr = linear_address<DraftPage>(slot, spans.physical(t), kvh, a.kv_heads, a.stride);
                k = load_rht<DraftPage>(a.pool, addr);
                v = load_rht<DraftPage>(a.pool + a.v_stride, addr);
            }
        } else {
            const auto addr = target_linear_address(slot, spans.physical(t), kvh, a.kv_heads, a.capacity, a.stride, a.tables);
            const auto* base = a.pool + addr.offset;
            const auto key = RhtVector::load_codes(*reinterpret_cast<const TargetPage*>(base), addr.row);
            value = RhtVector::load_codes(*reinterpret_cast<const TargetPage*>(base + a.v_stride), addr.row);
            sk = key.unpack(k);
        }
        float dot = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) dot = __fmaf_rn(q.values[j], k.values[j], dot);
        #pragma unroll
        for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(mask, dot, d, 8);
        dot *= sk;
        dot *= a.scale;
        const float next = fmaxf(m, dot);
        const float alpha = __expf(m - next), p = __expf(dot - next);
        mass = mass * alpha + p;
        float pv = p;
        if constexpr (!Draft) pv *= value.unpack(v);
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            acc.values[j] = __fmaf_rn(pv, v.values[j], acc.values[j] * alpha);
        m = next;
    }

    // Pad by one group so the four groups in a warp use disjoint banks.
    __shared__ float numer[groups][136], maxima[groups], masses[groups], weights[groups];
    if (!lane) { maxima[group] = m; masses[group] = mass; }
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) numer[group][8 * j + lane] = acc.values[j];
    __syncthreads();
    float gm = maxima[tid % groups];
    #pragma unroll
    for (int d = 8; d; d >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, d));
    if (tid < groups) weights[tid] = masses[tid] > 0.f ? __expf(maxima[tid] - gm) : 0.f;
    __syncthreads();
    float sum = 0.f, total = 0.f;
    #pragma unroll
    for (unsigned w = 0; w < groups; ++w) {
        sum = __fmaf_rn(weights[w], numer[w][tid], sum);
        total += weights[w] * masses[w];
    }
    if constexpr (Split) {
        auto& part = partials[(size_t(row) * gridDim.z + blockIdx.z) * a.heads + h];
        // Keep [coordinate within lane][lane] for coalesced split I/O.
        reinterpret_cast<float*>(part.out)[tid] = sum;
        if (!tid) { part.max_logit = gm; part.mass = total; }
    } else {
        numer[0][tid] = sum;
        __syncthreads();
        if (!group) {
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) acc.values[j] = numer[0][8 * j + lane];
            finish_rht(acc, total, Draft ? nullptr : a.gate, out, head);
        }
    }
}

// Target pages are already rotated. Keep their scales separate until after
// the dot and softmax, including Codes::unpack's extreme-scale handling.
template<unsigned Streams>
struct RhtTile {
    float k[Streams][136], v[Streams][136], sk[Streams], sv[Streams];

    __device__ __forceinline__ void load(const RhtAttention& a, unsigned slot, unsigned t,
                                         unsigned kvh, unsigned stream) {
        const auto addr = target_linear_address(slot, t, kvh, a.kv_heads, a.capacity, a.stride, a.tables);
        const auto* base = a.pool + addr.offset;
        const auto key = RhtVector::load_codes(*reinterpret_cast<const TargetPage*>(base), addr.row);
        const auto value = RhtVector::load_codes(*reinterpret_cast<const TargetPage*>(base + a.v_stride), addr.row);
        RhtVector x, y;
        const float sx = key.unpack(x), sy = value.unpack(y);
        const unsigned lane = RhtVector::lane();
        if (!lane) { sk[stream] = sx; sv[stream] = sy; }
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            k[stream][8 * j + lane] = x.values[j];
            v[stream][8 * j + lane] = y.values[j];
        }
    }
};

struct RhtSum {
    RhtVector acc{};
    float m = -1e30f, mass = 0.f;

    template<unsigned Streams>
    __device__ __forceinline__ void update(const RhtVector& q, const RhtTile<Streams>& tile,
                                          unsigned stream, float scale) {
        const unsigned lane = RhtVector::lane(), mask = 0xffu << (threadIdx.x & 24);
        float dot = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            dot = __fmaf_rn(q.values[j], tile.k[stream][8 * j + lane], dot);
        #pragma unroll
        for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(mask, dot, d, 8);
        dot *= tile.sk[stream];
        dot *= scale;
        const float next = fmaxf(m, dot);
        const float alpha = __expf(m - next), p = __expf(dot - next);
        mass = mass * alpha + p;
        const float pv = p * tile.sv[stream];
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            acc.values[j] = __fmaf_rn(pv, tile.v[stream][8 * j + lane], acc.values[j] * alpha);
        m = next;
    }
};

// One 128-thread team per row. Only the cache reads are shared. A
// shifted window needs up to three more tokens at the end of each tile.
__global__ __launch_bounds__(512, 1)
void rht_verify4_kernel(RhtAttention a, AttentionPartial* partials) {
    const unsigned first = blockIdx.y, h = blockIdx.x;
    if (a.positions[first] == UINT32_MAX || (first - a.verify[first].base) % 4) return;
    const unsigned count = verify_group(a, first, gridDim.y, gridDim.z);
    if (!count) return;
    const unsigned end = a.positions[first] + 1;
    const unsigned start = a.window && end > a.window ? end - a.window : 0;
    const unsigned splits = rht_splits(end - start, gridDim.z);
    if (blockIdx.z >= splits) return;
    const unsigned team = threadIdx.x / 128, i = threadIdx.x % 128;
    const unsigned stream = i / 8, lane = i % 8;
    const unsigned row = first + min(team, count - 1);
    const unsigned root = a.positions[a.verify[row].base], word = a.verify[row].word;
    const unsigned shift = start ? team : 0;
    const unsigned kvh = h / (a.heads / a.kv_heads);
    const KvSpans spans(start, a.capacity, a.tables);
    __shared__ union {
        RhtTile<19> kv;
        struct {
            float numer[4][16][136], maxima[4][16], masses[4][16], weights[4][16];
        } reduce;
    } sm;
    const auto q = rotate_bf16(a.q + (size_t(row) * a.heads + h) * 128);
    RhtSum sum{};
    for (unsigned base = start + blockIdx.z * 16; base < end + count - 1; base += 16 * splits) {
        const unsigned load = threadIdx.x / 8;
        __syncthreads();
        if (load < 16 + (start ? count - 1 : 0) && base + load < end + count - 1)
            sm.kv.load(a, a.slots[first], spans.physical(base + load), kvh, load);
        __syncthreads();
        const unsigned t = base + stream + shift;
        if (team < count && t < end + team && (t < root || (word & (1u << (t - root)))))
            sum.update(q, sm.kv, stream + shift, a.scale);
    }
    __syncthreads();
    auto& r = sm.reduce;
    if (!lane) { r.maxima[team][stream] = sum.m; r.masses[team][stream] = sum.mass; }
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) r.numer[team][stream][8 * j + lane] = sum.acc.values[j];
    __syncthreads();
    float gm = r.maxima[team][i % 16];
    #pragma unroll
    for (int d = 8; d; d >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, d));
    if (i < 16) r.weights[team][i] = r.masses[team][i] > 0.f ? __expf(r.maxima[team][i] - gm) : 0.f;
    __syncthreads();
    if (team >= count) return;
    float value = 0.f, total = 0.f;
    #pragma unroll
    for (unsigned w = 0; w < 16; ++w) {
        value = __fmaf_rn(r.weights[team][w], r.numer[team][w][i], value);
        total += r.weights[team][w] * r.masses[team][w];
    }
    auto& part = partials[(size_t(row) * gridDim.z + blockIdx.z) * a.heads + h];
    reinterpret_cast<float*>(part.out)[i] = value;
    if (!i) { part.max_logit = gm; part.mass = total; }
}

// Each four-warp team handles two heads. Keep the original 16 independent
// token streams per head so verify, decode and the per-head fallback round
// identically. Recycle the K/V tile for two passes of four reductions.
template<bool Split, bool Masked, class Out>
__global__ __launch_bounds__(512, 1)
void rht_grouped_kernel(RhtAttention a, Out* out, AttentionPartial* partials) {
    const unsigned row = blockIdx.y, h0 = blockIdx.x * 8;
    if (a.positions[row] == UINT32_MAX) {
        if constexpr (!Split) zero_attention(out, size_t(row) * a.heads + h0, 8);
        return;
    }
    const unsigned pos = a.positions[row], slot = a.slots[row];
    const unsigned end = pos + 1;
    const unsigned start = a.window && pos + 1 > a.window ? pos + 1 - a.window : 0;
    const unsigned splits = Split ? rht_splits(end - start, gridDim.z) : 1;
    if (blockIdx.z >= splits) return;
    const unsigned root = Masked ? a.positions[a.verify[row].base] : end;
    const unsigned word = Masked ? a.verify[row].word : 0;
    const unsigned gap = Masked ? a.verify[row].kv_pos - pos : 0;
    const unsigned tid = threadIdx.x, team = tid / 128, i = tid % 128;
    const unsigned stream = i / 8, lane = i % 8;
    const size_t first = size_t(row) * a.heads + h0;
    __shared__ union {
        float query[8][128];
        RhtTile<16> kv;
        struct {
            float numer[4][16][136], maxima[4][16], masses[4][16], weights[4][16];
        } reduce;
    } sm;
    if (tid < 64) {
        const auto q = rotate_bf16(a.q + (first + tid / 8) * 128);
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) sm.query[tid / 8][8 * j + lane] = q.values[j];
    }
    __syncthreads();
    RhtVector q[2];
    RhtSum sums[2]{};
    #pragma unroll
    for (unsigned b = 0; b < 2; ++b)
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) q[b].values[j] = sm.query[team + b * 4][8 * j + lane];

    const KvSpans spans(start, a.capacity, a.tables);
    for (unsigned base = start + blockIdx.z * 16; base < end; base += 16 * splits) {
        const unsigned logical = base + stream;
        const bool in_range = logical < end;
        const unsigned t = (Masked && in_range) ? branch_kv(logical, root, word, gap) : logical;
        const bool valid = in_range && (!Masked || t < root || ((t - root) < 32u && (word & (1u << (t - root)))));
        __syncthreads();
        if (!team && valid) sm.kv.load(a, slot, spans.physical(t), h0 / 16, stream);
        __syncthreads();
        if (valid) {
            #pragma unroll
            for (unsigned b = 0; b < 2; ++b) sums[b].update(q[b], sm.kv, stream, a.scale);
        }
    }
    auto& r = sm.reduce;
    #pragma unroll
    for (unsigned b = 0; b < 2; ++b) {
        const unsigned h = h0 + team + b * 4;
        auto& s = sums[b];
        __syncthreads();
        if (!lane) { r.maxima[team][stream] = s.m; r.masses[team][stream] = s.mass; }
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) r.numer[team][stream][8 * j + lane] = s.acc.values[j];
        __syncthreads();
        float gm = r.maxima[team][i % 16];
        #pragma unroll
        for (int d = 8; d; d >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, d));
        if (i < 16) r.weights[team][i] = r.masses[team][i] > 0.f ? __expf(r.maxima[team][i] - gm) : 0.f;
        __syncthreads();
        float sum = 0.f, total = 0.f;
        #pragma unroll
        for (unsigned w = 0; w < 16; ++w) {
            sum = __fmaf_rn(r.weights[team][w], r.numer[team][w][i], sum);
            total += r.weights[team][w] * r.masses[team][w];
        }
        if constexpr (Split) {
            auto& part = partials[(size_t(row) * gridDim.z + blockIdx.z) * a.heads + h];
            reinterpret_cast<float*>(part.out)[i] = sum;
            if (!i) { part.max_logit = gm; part.mass = total; }
        } else {
            r.numer[team][0][i] = sum;
            __syncthreads();
            if (!stream) {
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) s.acc.values[j] = r.numer[team][0][8 * j + lane];
                finish_rht(s.acc, total, a.gate, out, first + team + b * 4);
            }
        }
    }
}

// A single row can borrow all 16 decode rows of the partials lease. Spread
// each split's 16 token streams across CTAs without repartitioning tokens.
__global__ __launch_bounds__(64)
void rht_single_kernel(RhtAttention a, AttentionPartial* partials) {
    if (a.positions[0] == UINT32_MAX) return;
    const unsigned end = a.positions[0] + 1, slot = a.slots[0];
    const unsigned start = a.window && end > a.window ? end - a.window : 0;
    const unsigned splits = rht_splits(end - start, gridDim.z);
    if (blockIdx.z >= splits) return;
    const unsigned h = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    const auto q = rotate_bf16(a.q + h * 128);
    __shared__ RhtTile<1> tile;
    RhtSum s{};
    const KvSpans spans(start, a.capacity, a.tables);
    for (unsigned t = start + blockIdx.z * 16 + blockIdx.y; t < end; t += 16 * splits) {
        __syncthreads();
        if (threadIdx.x < 8) tile.load(a, slot, spans.physical(t), h / 16, 0);
        __syncthreads();
        s.update(q, tile, 0, a.scale);
    }
    auto& part = partials[(blockIdx.z * 16 + blockIdx.y) * a.heads + h];
    const unsigned lane = RhtVector::lane();
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j)
        reinterpret_cast<float*>(part.out)[8 * j + lane] = s.acc.values[j];
    if (!lane) { part.max_logit = s.m; part.mass = s.mass; }
}

// First reproduce the ordered 16-way reduction, then merge splits in
// exactly the same order as merge_rht_kernel. No intermediate launch.
template<class Out>
__global__ __launch_bounds__(128)
void merge_rht_single_kernel(const AttentionPartial* partials, RhtAttention a, Out* out, unsigned limit) {
    if (a.positions[0] == UINT32_MAX) return zero_attention(out, blockIdx.x);
    const unsigned h = blockIdx.x, tid = threadIdx.x, length = a.positions[0] + 1;
    const unsigned splits = rht_splits(a.window ? min(a.window, length) : length, limit);
    __shared__ float weights[16], masses[16], result[128];
    float m = -1e30f, mass = 0.f, acc = 0.f;
    for (unsigned s = 0; s < splits; ++s) {
        const auto* base = partials + s * 16 * a.heads + h;
        const auto& stream = base[(tid % 16) * a.heads];
        float gm = stream.max_logit;
        #pragma unroll
        for (int d = 8; d; d >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, d));
        if (tid < 16) {
            masses[tid] = stream.mass;
            weights[tid] = stream.mass > 0.f ? __expf(stream.max_logit - gm) : 0.f;
        }
        __syncthreads();
        float sum = 0.f, total = 0.f;
        #pragma unroll
        for (unsigned w = 0; w < 16; ++w) {
            sum = __fmaf_rn(weights[w], reinterpret_cast<const float*>(base[w * a.heads].out)[tid], sum);
            total += weights[w] * masses[w];
        }
        const float next = fmaxf(m, gm);
        const float alpha = __expf(m - next), p = __expf(gm - next);
        mass = mass * alpha + p * total;
        acc = __fmaf_rn(p, sum, acc * alpha);
        m = next;
        __syncthreads();
    }
    result[tid] = acc;
    __syncthreads();
    if (tid < 8) {
        RhtVector v;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) v.values[j] = result[j * 8 + tid];
        finish_rht(v, mass, a.gate, out, h);
    }
}

// Keep split partials rotated until the last reduction. Eight lanes per head.
template<class Out>
__global__ __launch_bounds__(128, 4)
void merge_rht_kernel(const AttentionPartial* partials, RhtAttention a, Out* out, unsigned limit) {
    const unsigned h = blockIdx.x * 16 + threadIdx.x / 8;
    if (h >= a.heads) return;
    if (a.positions[blockIdx.y] == UINT32_MAX)
        return zero_attention(out, size_t(blockIdx.y) * a.heads + h, 1, 8);
    const unsigned row = blockIdx.y, pos = a.positions[row];
    const unsigned end = pos + 1u;
    const unsigned start = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
    const unsigned splits = rht_splits(end - start, limit);
    const auto* base = partials + size_t(row) * limit * a.heads + h;
    RhtVector acc{};
    float mass = 0.f, m = -1e30f;
    for (unsigned s = 0; s < splits; ++s) {
        const auto& part = base[s * a.heads];
        const float next = fmaxf(m, part.max_logit);
        const float alpha = __expf(m - next), p = __expf(part.max_logit - next);
        mass = mass * alpha + p * part.mass;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            acc.values[j] = __fmaf_rn(p, reinterpret_cast<const float*>(part.out)[j * 8 + RhtVector::lane()],
                                      acc.values[j] * alpha);
        m = next;
    }
    finish_rht(acc, mass, a.gate, out, size_t(row) * a.heads + h);
}

template<bool Split, bool Masked>
__global__ __launch_bounds__(512, 2)
void gqa_attn_gated_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ gate,
                           const __nv_bfloat16* __restrict__ kv_pool,
                           const uint32_t* __restrict__ positions,
                           const uint32_t* __restrict__ slot_ids,
                           const int32_t* __restrict__ page_tables,
                           __nv_bfloat16* __restrict__ out,
                           uint32_t rows,
                           uint32_t q_heads,
                           uint32_t kv_heads,
                           uint32_t is_sliding,
                           uint32_t window_or_pages,
                           uint32_t sliding_window,
                           uint64_t layer_stride_elems,
                           uint64_t slot_or_page_stride_elems,
                           float attn_scale, AttentionPartial* __restrict__ partials,
                           const VerifyRow* __restrict__ verify) {
    constexpr uint32_t WARPS = 16u;
    const uint32_t row = blockIdx.y;
    const uint32_t qh = blockIdx.x;
    if (row >= rows || qh >= q_heads) return;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t pos = positions[row];
    if (pos == UINT32_MAX) {
        if constexpr (!Split) zero_attention(out, size_t(row) * q_heads + qh);
        return;
    }
    const uint32_t slot = slot_ids[row];
    const uint32_t start = (is_sliding && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    const uint32_t end = pos + 1u;
    // Earlier positions are committed prefix. Each verify row's ancestor bitmask
    // maps logical depths > root to exact physical KV offsets (including non-contiguous trees).
    const uint32_t root = Masked ? positions[verify[row].base] : end;
    const uint32_t word = Masked ? verify[row].word : 0u;
    const uint32_t gap = Masked ? verify[row].kv_pos - pos : 0u;
    // The BF16 merge selects splits by logical length, even across physical gaps.
    const uint32_t splits = Split ? active_splits(pos + 1u - start, gridDim.z) : 1u;
    if (Split && blockIdx.z >= splits) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Load Q[row, qh, lane*4 .. lane*4+3] via single coalesced uint2
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + (size_t(row) * q_heads + qh) * decode_head_dim) + lane);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t kv_head_off = kvh * decode_head_dim;
    const uint32_t kv_row_stride = kv_heads * decode_head_dim;
    const __nv_bfloat16* swa_slot_base = is_sliding ? (kv_pool + size_t(slot) * slot_or_page_stride_elems) : nullptr;
    const int32_t* pt_row = is_sliding ? nullptr : (page_tables + size_t(slot) * window_or_pages);

    // A window spans at most one ring wrap. Hoist the variable division
    // out of the token loop and retain the original indexing on fallback.
    const uint32_t ring_base = Split && is_sliding && start >= window_or_pages
        ? (start / window_or_pages) * window_or_pages : 0u;
    const uint32_t first = start + (Split ? blockIdx.z * WARPS : 0u) + warp;
    for (uint32_t logical = first; logical < end; logical += WARPS * splits) {
        const uint32_t t = Masked ? branch_kv(logical, root, word, gap) : logical;
        if constexpr (Masked) {
            if (t >= root && ((t - root) >= 32u || !(word & (1u << (t - root))))) continue;
        }
        const __nv_bfloat16* base = nullptr;
        size_t off = 0;
        if (is_sliding) {
            const uint32_t rel = t - ring_base;
            const uint32_t rpos = Split ? (rel >= window_or_pages ? rel - window_or_pages : rel)
                                        : t % window_or_pages;
            base = swa_slot_base;
            off = size_t(rpos) * kv_row_stride + kv_head_off;
        } else {
            const uint32_t pg = t >> 6;
            const uint32_t po = t & 63u;
            const int32_t phys = __ldg(pt_row + pg);
            base = kv_pool + size_t(phys) * slot_or_page_stride_elems;
            off = size_t(po) * kv_row_stride + kv_head_off;
        }
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(base + off) + lane);
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(base + layer_stride_elems + off) + lane);
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));

        float dot = __fmaf_rn(k01.x, q01.x, __fmaf_rn(k01.y, q01.y, __fmaf_rn(k23.x, q23.x, k23.y * q23.y)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
        dot *= attn_scale;

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;

        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        o0 = __fmaf_rn(p, v01.x, o0 * alpha);
        o1 = __fmaf_rn(p, v01.y, o1 * alpha);
        o2 = __fmaf_rn(p, v23.x, o2 * alpha);
        o3 = __fmaf_rn(p, v23.y, o3 * alpha);
        m_max = m_new;
    }

    __shared__ float sm_m[WARPS];
    __shared__ float sm_l[WARPS];
    __shared__ __align__(16) float sm_o[WARPS][decode_head_dim];

    if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
    reinterpret_cast<float4*>(sm_o[warp])[lane] = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if constexpr (Split) {
        // Compute the warp weights in parallel and distribute the numerator
        // reduction over all head coordinates. Keep the original FMA order.
        __shared__ float weights[WARPS];
        AttentionPartial& partial = partials[(size_t(row) * gridDim.z + blockIdx.z) * q_heads + qh];
        if (warp == 0) {
            const uint32_t w = lane % WARPS;
            float gm = sm_m[w];
            #pragma unroll
            for (int off = WARPS / 2; off; off >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
            if (lane < WARPS) weights[w] = sm_l[w] > 0.0f ? __expf(sm_m[w] - gm) : 0.0f;
            if (!lane) partial.max_logit = gm;
        }
        __syncthreads();
        if (!tid) {
            float mass = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < WARPS; ++w) mass += weights[w] * sm_l[w];
            partial.mass = mass;
        }
        if (tid < decode_head_dim) {
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < WARPS; ++w) acc = __fmaf_rn(weights[w], sm_o[w][tid], acc);
            reinterpret_cast<float*>(partial.out)[tid] = acc;
        }
        return;
    }

    if (warp == 0) {
        const uint32_t c0 = lane * 4u;
        float gm = -1e30f;
        #pragma unroll
        for (uint32_t w = 0; w < WARPS; ++w) gm = fmaxf(gm, sm_m[w]);
        float wt[WARPS];
        float gl = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < WARPS; ++w) {
            wt[w] = sm_l[w] > 0.0f ? __expf(sm_m[w] - gm) : 0.0f;
            gl += wt[w] * sm_l[w];
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gate + (size_t(row) * q_heads + qh) * decode_head_dim) + lane);
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        float res[4];
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < WARPS; ++w) acc = __fmaf_rn(wt[w], sm_o[w][c0 + k], acc);
            res[k] = acc * inv_l;
        }
        uint2 ov;
        ov.x = pack_bf16x2(res[0] / (1.0f + __expf(-g01.x)), res[1] / (1.0f + __expf(-g01.y)));
        ov.y = pack_bf16x2(res[2] / (1.0f + __expf(-g23.x)), res[3] / (1.0f + __expf(-g23.y)));
        reinterpret_cast<uint2*>(out + (size_t(row) * q_heads + qh) * decode_head_dim)[lane] = ov;
    }
}

// One warp per head. Combine unnormalized FP32 partials before the gate
// and preserve the ordinary O projection input and quantization boundary.
__global__ __launch_bounds__(128, 8)
void merge_attention_kernel(const AttentionPartial* __restrict__ partials,
                            const __nv_bfloat16* __restrict__ gate,
                            const uint32_t* __restrict__ positions,
                            uint32_t heads, uint32_t window, uint32_t limit,
                            __nv_bfloat16* __restrict__ out) {
    const uint32_t row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (positions[row] == UINT32_MAX) {
        if (h < heads) zero_attention(out, size_t(row) * heads + h, 1, 32);
        return;
    }
    const uint32_t length = positions[row] + 1u;
    const uint32_t splits = active_splits(window ? min(window, length) : length, limit);
    const AttentionPartial* base = partials + size_t(row) * limit * heads;
    if (h < heads) {
        const size_t idx = (size_t(row) * heads + h) * warpSize + lane;
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(gate) + idx);
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
        float4 v = base[h].out[lane];
        float mass = base[h].mass;
        float m = base[h].max_logit;
        for (uint32_t s = 1; s < splits; ++s) {
            const AttentionPartial& part = base[s * heads + h];
            const float4 u = part.out[lane];
            const float next = fmaxf(m, part.max_logit);
            const float a = __expf(m - next);
            const float b = __expf(part.max_logit - next);
            mass = mass * a + part.mass * b;
            v.x = __fmaf_rn(b, u.x, a * v.x);
            v.y = __fmaf_rn(b, u.y, a * v.y);
            v.z = __fmaf_rn(b, u.z, a * v.z);
            v.w = __fmaf_rn(b, u.w, a * v.w);
            m = next;
        }
        const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
        const uint2 y = {
            pack_bf16x2((v.x * inv) / (1.0f + __expf(-g01.x)), (v.y * inv) / (1.0f + __expf(-g01.y))),
            pack_bf16x2((v.z * inv) / (1.0f + __expf(-g23.x)), (v.w * inv) / (1.0f + __expf(-g23.y)))
        };
        reinterpret_cast<uint2*>(out)[idx] = y;
    }
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Low two bits and bit four select distinct banks for the eight lanes
// writing one RHT vector. XOR preserves the MMA fragment's bank permutation.
__device__ __forceinline__ unsigned tile_swizzle(unsigned lane) {
    return (lane & 3) | ((lane & 4) << 2);
}

template<bool Rht, unsigned Padding>
struct PrefillTile {
    __nv_bfloat16 data[16][128 + (Rht ? 0 : Padding)];

    __device__ __forceinline__ __nv_bfloat16& at(unsigned row, unsigned d) {
        if constexpr (Rht) {
            const unsigned word = row * 4 + (d % 8) / 2;
            return data[d / 8][2 * (word ^ tile_swizzle(d / 16)) + d % 2];
        }
        return data[row][d];
    }

    __device__ __forceinline__ void store(unsigned row, const RhtVector& v) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            *reinterpret_cast<uint32_t*>(&at(row, RhtVector::lane() * 16 + 2 * j)) =
                pack_bf16x2(v.values[2 * j], v.values[2 * j + 1]);
    }
};

// One warp updates 16 heads. A finite initial maximum and explicitly zero masked
// probabilities leave mass and numerator zero even for a completely empty split.
template<bool RoundMass = false, bool Rht, class Valid>
__device__ __forceinline__ void attention_tc_tile(
    PrefillTile<Rht, 0>& sm_q, PrefillTile<Rht, 8>& sm_k, PrefillTile<Rht, 8>& sm_v,
    unsigned kv_base, float attn_scale, Valid valid, float (&o_acc)[16][4],
    float& m0, float& m1, float& l0, float& l1) {
    const unsigned row_t = (threadIdx.x & 31u) >> 2, col_t = threadIdx.x & 3u;
    // 1) S = Q * K^T : [16, 128] x [16, 128]^T -> [16, 16] (2 m16n8 tiles)
    float s0[4] = {0.f, 0.f, 0.f, 0.f};
    float s1[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (uint32_t kt = 0; kt < 8u; ++kt) {
        const uint32_t kc = kt * 16u + col_t * 2u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_q.at(row_t, kc));
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_q.at(row_t + 8u, kc));
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_q.at(row_t, kc + 8u));
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_q.at(row_t + 8u, kc + 8u));

        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sm_k.at(row_t, kc));
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sm_k.at(row_t, kc + 8u));
        mma_bf16_m16n8k16(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b00, b01);

        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm_k.at(row_t + 8u, kc));
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm_k.at(row_t + 8u, kc + 8u));
        mma_bf16_m16n8k16(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b10, b11);
    }

    // 2) Scale & causal/sliding mask
    const uint32_t c0 = kv_base + col_t * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c0 + 9u;
    const bool v0 = valid(c0);
    const bool v1 = valid(c1);
    const bool v2 = valid(c2);
    const bool v3 = valid(c3);

    s0[0] = v0 ? (s0[0] * attn_scale) : -1e30f;
    s0[1] = v1 ? (s0[1] * attn_scale) : -1e30f;
    s0[2] = v0 ? (s0[2] * attn_scale) : -1e30f;
    s0[3] = v1 ? (s0[3] * attn_scale) : -1e30f;
    s1[0] = v2 ? (s1[0] * attn_scale) : -1e30f;
    s1[1] = v3 ? (s1[1] * attn_scale) : -1e30f;
    s1[2] = v2 ? (s1[2] * attn_scale) : -1e30f;
    s1[3] = v3 ? (s1[3] * attn_scale) : -1e30f;

    // 3) Online softmax row max & rescale across the 4 lanes sharing row_t
    float rmax0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    float rmax1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));

    const float m0_new = fmaxf(m0, rmax0);
    const float m1_new = fmaxf(m1, rmax1);
    const float alpha0 = __expf(m0 - m0_new);
    const float alpha1 = __expf(m1 - m1_new);
    m0 = m0_new;
    m1 = m1_new;

    const float p00 = v0 ? __expf(s0[0] - m0_new) : 0.0f;
    const float p01 = v1 ? __expf(s0[1] - m0_new) : 0.0f;
    const float p02 = v0 ? __expf(s0[2] - m1_new) : 0.0f;
    const float p03 = v1 ? __expf(s0[3] - m1_new) : 0.0f;
    const float p10 = v2 ? __expf(s1[0] - m0_new) : 0.0f;
    const float p11 = v3 ? __expf(s1[1] - m0_new) : 0.0f;
    const float p12 = v2 ? __expf(s1[2] - m1_new) : 0.0f;
    const float p13 = v3 ? __expf(s1[3] - m1_new) : 0.0f;

    // Verify normalizes by the same BF16 weights packed for P * V below.
    auto weight = [](float p) {
        if constexpr (RoundMass) return __bfloat162float(__float2bfloat16_rn(p));
        return p;
    };
    float rsum0 = (weight(p00) + weight(p01)) + (weight(p10) + weight(p11));
    float rsum1 = (weight(p02) + weight(p03)) + (weight(p12) + weight(p13));
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
    l0 = l0 * alpha0 + rsum0;
    l1 = l1 * alpha1 + rsum1;

    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o_acc[dt][0] *= alpha0;
        o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1;
        o_acc[dt][3] *= alpha1;
    }

    // 4) Pack P directly into m16n8k16 A fragment (zero shuffles!) and run O += P * V
    const uint32_t pa0 = pack_bf16x2(p00, p01);
    const uint32_t pa1 = pack_bf16x2(p02, p03);
    const uint32_t pa2 = pack_bf16x2(p10, p11);
    const uint32_t pa3 = pack_bf16x2(p12, p13);

    const uint32_t k0 = col_t * 2u;
    const uint32_t k1 = k0 + 1u;
    const uint32_t k2 = k0 + 8u;
    const uint32_t k3 = k0 + 9u;
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        const uint32_t dn = dt * 8u + row_t;
        const __nv_bfloat162 bv0{sm_v.at(k0, dn), sm_v.at(k1, dn)};
        const __nv_bfloat162 bv1{sm_v.at(k2, dn), sm_v.at(k3, dn)};
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
        mma_bf16_m16n8k16(o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                          pa0, pa1, pa2, pa3, b0, b1);
    }
}

__device__ __forceinline__ unsigned tc_verify_splits(const RhtAttention& a, unsigned row, unsigned limit) {
    const unsigned pos = a.positions[row];
    const unsigned end = pos + 1u;
    const unsigned start = a.window && end > a.window ? end - a.window : 0u;
    return rht_splits(end - start, limit);
}

__device__ __forceinline__ bool tc_verify_compatible(const RhtAttention& a, unsigned r0, unsigned r1,
                                                     unsigned limit) {
    return a.positions[r0] != UINT32_MAX && a.positions[r1] != UINT32_MAX &&
           a.slots[r0] == a.slots[r1] && a.verify[r0].base == a.verify[r1].base &&
           tc_verify_splits(a, r0, limit) == tc_verify_splits(a, r1, limit);
}

// Restart the multi-row grouping at every split boundary, slot change or padding gap.
// Only leaders return a nonzero count, including runs ending in a singleton.
// All rows in a compatible run share slot, verify root (base) and split count,
// so linear chains and multi-branch/general trees share a single physical KV pass.
template<unsigned TileRows = 4u>
__device__ __forceinline__ unsigned tc_verify_group(const RhtAttention& a, unsigned first,
                                                    unsigned rows, unsigned limit) {
    unsigned run_start = first;
    while (run_start && tc_verify_compatible(a, run_start - 1u, run_start, limit)) --run_start;
    if ((first - run_start) % TileRows) return 0u;
    unsigned count = 1u;
    #pragma unroll 1
    while (count < TileRows && first + count < rows && tc_verify_compatible(a, first, first + count, limit))
        ++count;
    return count;
}

__device__ __forceinline__ bool tc_verify_token_valid(unsigned t, unsigned root, unsigned my_start,
                                                      unsigned my_end, unsigned my_kv_end, unsigned my_word) {
    if (t < root) return t >= my_start && t < my_end;
    const unsigned rel = t - root;
    if (t >= my_kv_end || rel >= 32u || !(my_word & (1u << rel))) return false;
    return my_start <= root ||
           root + unsigned(__popc(my_word & ((1u << rel) - 1u))) >= my_start;
}

HDLAB_HD constexpr uint32_t verify_tc_tile_rows(uint32_t rows, bool tile16_ready) {
    if (rows > 8u && tile16_ready) return 16u;
    if (rows > 4u) return 8u;
    return 4u;
}

template<unsigned TileRows>
struct alignas(16) VerifyTcShared {
    PrefillTile<true, 8> sm_k;
    PrefillTile<true, 8> sm_v;
    PrefillTile<true, 0> sm_q[TileRows];
    unsigned sm_min_s;
    unsigned sm_max_kv_end;
};

template<unsigned TileRows>
constexpr size_t verify_tc_dynamic_smem_bytes() {
    return TileRows > 8u ? sizeof(VerifyTcShared<TileRows>) : 0u;
}

template<unsigned TileRows, bool Dynamic = (TileRows > 8u)>
struct VerifyTcSmemAccess;

template<unsigned TileRows>
struct VerifyTcSmemAccess<TileRows, false> {
    __device__ __forceinline__ static VerifyTcShared<TileRows>& get() {
        __shared__ __align__(16) VerifyTcShared<TileRows> sm;
        return sm;
    }
};

template<unsigned TileRows>
struct VerifyTcSmemAccess<TileRows, true> {
    __device__ __forceinline__ static VerifyTcShared<TileRows>& get() {
        extern __shared__ __align__(16) unsigned char sm_raw[];
        return *reinterpret_cast<VerifyTcShared<TileRows>*>(sm_raw);
    }
};

template<unsigned TileRows = 4u>
__global__ __launch_bounds__(TileRows * 32u, hdlab::sm90_relax_blocks(16u / TileRows))
void rht_verify_tc_kernel(RhtAttention a, AttentionPartial* partials) {
    static_assert(TileRows == 4u || TileRows == 8u || TileRows == 16u);
    constexpr unsigned TK = 16u;
    const unsigned first = blockIdx.y;
    if (a.positions[first] == UINT32_MAX) return;
    const uint32_t live_splits = tc_verify_splits(a, first, gridDim.z);
    if (blockIdx.z >= live_splits) return;
    const unsigned count = tc_verify_group<TileRows>(a, first, gridDim.y, gridDim.z);
    if (!count) return;

    const unsigned tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    const unsigned qh_base = blockIdx.x * 16u, kvh = qh_base / (a.heads / a.kv_heads);
    const unsigned ref_slot = a.slots[first], my_row = first + warp;
    const unsigned root = a.positions[a.verify[first].base];
    auto& sm = VerifyTcSmemAccess<TileRows>::get();
    auto& sm_k = sm.sm_k;
    auto& sm_v = sm.sm_v;
    auto* sm_q = sm.sm_q;
    if (!tid) {
        unsigned mins = UINT32_MAX, max_kv_e = 0u;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned p_i = a.positions[first + i];
            const unsigned end = p_i + 1u;
            const unsigned kv_end = a.verify[first + i].kv_pos + 1u;
            mins = min(mins, a.window && end > a.window ? end - a.window : 0u);
            max_kv_e = max(max_kv_e, max(end, kv_end));
        }
        sm.sm_min_s = mins;
        sm.sm_max_kv_end = max_kv_e;
    }

    unsigned my_start = 0u, my_end = 0u, my_kv_end = 0u, my_word = 0u;
    if (warp < count) {
        const unsigned my_pos = a.positions[my_row];
        my_end = my_pos + 1u;
        my_start = a.window && my_end > a.window ? my_end - a.window : 0u;
        my_kv_end = max(my_end, a.verify[my_row].kv_pos + 1u);
        my_word = a.verify[my_row].word;
        #pragma unroll 1
        for (unsigned h = lane / 8u; h < 16u; h += 4u)
            sm_q[warp].store(h, rotate_bf16(a.q + (size_t(my_row) * a.heads + qh_base + h) * 128u));
    }
    __syncthreads();

    const unsigned kv_start_all = (sm.sm_min_s / TK) * TK;
    const unsigned kv_end_all = sm.sm_max_kv_end;
    const KvSpans spans(kv_start_all, a.capacity, a.tables);
    float o_acc[16][4]{};
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    for (unsigned kv_base = kv_start_all + blockIdx.z * TK; kv_base < kv_end_all; kv_base += TK * live_splits) {
        // Warps without a query still participate in KV loading and both barriers.
        if constexpr (TileRows >= 8u) {
            if (tid < 256u) {
                const bool is_v = tid >= 128u;
                const unsigned r = (tid & 127u) >> 3;
                const unsigned t = kv_base + r;
                RhtVector kv{};
                if (t < kv_end_all) {
                    const auto addr = target_linear_address(ref_slot, spans.physical(t), kvh, a.kv_heads,
                                                            a.capacity, a.stride, a.tables);
                    kv = load_rht<TargetPage>(a.pool + (is_v ? a.v_stride : 0ull), addr);
                }
                if (is_v) sm_v.store(r, kv);
                else sm_k.store(r, kv);
            }
        } else {
            const unsigned r = tid >> 3;
            const unsigned t = kv_base + r;
            RhtVector k{}, v{};
            if (t < kv_end_all) {
                const auto addr = target_linear_address(ref_slot, spans.physical(t), kvh, a.kv_heads,
                                                        a.capacity, a.stride, a.tables);
                k = load_rht<TargetPage>(a.pool, addr);
                v = load_rht<TargetPage>(a.pool + a.v_stride, addr);
            }
            sm_k.store(r, k);
            sm_v.store(r, v);
        }
        __syncthreads();
        if (warp < count && kv_base < my_kv_end && kv_base + TK > my_start) {
            auto valid = [=](unsigned t) {
                return tc_verify_token_valid(t, root, my_start, my_end, my_kv_end, my_word);
            };
            attention_tc_tile<true>(sm_q[warp], sm_k, sm_v, kv_base, a.scale, valid, o_acc, m0, m1, l0, l1);
        }
        __syncthreads();
    }
    if (warp >= count) return;

    // Keep the rotated numerator unnormalized. The merge consumes eight lanes per head.
    auto* tmp = reinterpret_cast<float*>(sm_q[warp].data);
    #pragma unroll
    for (unsigned half = 0; half < 2u; ++half) {
        #pragma unroll
        for (unsigned dt = 0; dt < 16u; ++dt) {
            tmp[dt * 64u + (lane ^ tile_swizzle(dt / 2u))] = o_acc[dt][half * 2u];
            tmp[dt * 64u + 32u + (lane ^ tile_swizzle(dt / 2u))] = o_acc[dt][half * 2u + 1u];
        }
        __syncwarp();
        #pragma unroll 1
        for (unsigned h = lane / 8u; h < 8u; h += 4u) {
            const float mh = __shfl_sync(0xffffffffu, half ? m1 : m0, int(h * 4u));
            const float lh = __shfl_sync(0xffffffffu, half ? l1 : l0, int(h * 4u));
            auto& part = partials[(size_t(my_row) * gridDim.z + blockIdx.z) * a.heads + qh_base + half * 8u + h];
            #pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned d = RhtVector::lane() * 16u + j;
                reinterpret_cast<float*>(part.out)[j * 8u + RhtVector::lane()] =
                    tmp[(d / 8u) * 64u + (d % 2u) * 32u + ((h * 4u + (d % 8u) / 2u) ^ tile_swizzle(d / 16u))];
            }
            if (!RhtVector::lane()) { part.max_logit = mh; part.mass = lh; }
        }
        __syncwarp();
    }
}

// Tensor-Core FlashAttention-2 Prefill kernel for GQA (head_dim == 128, q_per_kv % 16 == 0).
// Each CTA (4 warps = 128 threads) handles 4 query rows x 16 Q-heads sharing 1 KV head.
// Cooperatively loads TK=16 K/V tiles into shared memory and reuses them across all 64 Q vectors.
template<bool Rht, class Out = __nv_bfloat16>
__global__ __launch_bounds__(128, Rht ? 4 : 2)
void gqa_attn_prefill_tc_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ gate,
                                const __nv_bfloat16* __restrict__ kv_pool,
                                const uint32_t* __restrict__ positions,
                                const uint32_t* __restrict__ slot_ids,
                                const int32_t* __restrict__ page_tables,
                                Out* __restrict__ out,
                                uint32_t rows,
                                uint32_t q_heads,
                                uint32_t kv_heads,
                                uint32_t is_sliding,
                                uint32_t window_or_pages,
                                uint32_t sliding_window,
                                uint64_t layer_stride_elems,
                                uint64_t slot_or_page_stride_elems,
                                float attn_scale) {
    constexpr uint32_t WARPS = 4u;
    constexpr uint32_t TK = 16u;
    constexpr uint32_t D = 128u;
    constexpr uint32_t Q_GRP = 16u;

    const uint32_t q_grp_idx = blockIdx.x;
    const uint32_t qh_base = q_grp_idx * Q_GRP;
    if (qh_base >= q_heads) return;
    const uint32_t kvh = qh_base / (q_heads / kv_heads);
    const uint32_t row_base = blockIdx.y * WARPS;
    if (row_base >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_t = lane >> 2;  // 0..7
    const uint32_t col_t = lane & 3u;  // 0..3

    const uint32_t my_row = row_base + warp;
    // Prefill shares tiles across four warps. Inactive warps must still
    // participate in block barriers until the final output store.
    const uint32_t my_pos = my_row < rows ? positions[my_row] : UINT32_MAX;
    if (my_row < rows && my_pos == UINT32_MAX)
        zero_attention(out, size_t(my_row) * q_heads + qh_base, Q_GRP, 32);
    const bool valid_row = my_pos != UINT32_MAX;
    const uint32_t my_slot = valid_row ? slot_ids[my_row] : slot_ids[row_base];
    const uint32_t my_start = (valid_row && is_sliding && my_pos + 1u > sliding_window)
        ? (my_pos + 1u - sliding_window) : 0u;
    const uint32_t my_end = valid_row ? (my_pos + 1u) : 0u;

    // Shared memory: K[16][128], V[16][128], Q[4][16][128] -> 8KB + 16KB = 24KB
    __shared__ __align__(16) PrefillTile<Rht, 8> sm_k;
    __shared__ __align__(16) PrefillTile<Rht, 8> sm_v;
    __shared__ __align__(16) PrefillTile<Rht, 0> sm_q[WARPS];
    __shared__ uint32_t sm_min_s, sm_max_e;

    if (tid == 0) {
        uint32_t mins = 0xFFFFFFFFu;
        uint32_t maxe = 0u;
        for (uint32_t w = 0; w < WARPS; ++w) {
            const uint32_t r = row_base + w;
            if (r < rows) {
                const uint32_t p = positions[r];
                if (p == UINT32_MAX) continue;
                const uint32_t s = (is_sliding && p + 1u > sliding_window) ? (p + 1u - sliding_window) : 0u;
                mins = min(mins, s);
                maxe = max(maxe, p + 1u);
            }
        }
        sm_min_s = (mins == 0xFFFFFFFFu) ? 0u : mins;
        sm_max_e = maxe;
    }

    // Cooperatively load Q[row_base+w, qh_base..+15, 0..127] into sm_q
    // Each warp loads its own 16x128 Q matrix (2048 bf16 = 256 uint4 -> 8 uint4 per lane)
    if (valid_row && Rht) {
        #pragma unroll 1
        for (unsigned h = lane / 8; h < Q_GRP; h += 4) {
            const auto v = rotate_bf16(q + (size_t(my_row) * q_heads + qh_base + h) * D);
            sm_q[warp].store(h, v);
        }
    } else if (valid_row) {
        const uint4* q_src = reinterpret_cast<const uint4*>(q + (size_t(my_row) * q_heads + qh_base) * D);
        uint4* q_dst = reinterpret_cast<uint4*>(sm_q[warp].data);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            q_dst[i * 32u + lane] = __ldg(q_src + i * 32u + lane);
        }
    }
    __syncthreads();

    const uint32_t kv_start_all = (sm_min_s / TK) * TK;
    const uint32_t kv_end_all = sm_max_e;
    const uint32_t kv_head_off = kvh * D;
    const uint32_t kv_row_stride = kv_heads * D;
    const uint32_t ref_slot = slot_ids[row_base];
    const __nv_bfloat16* swa_slot_base = is_sliding ? (kv_pool + size_t(ref_slot) * slot_or_page_stride_elems) : nullptr;
    const int32_t* pt_row = is_sliding ? nullptr : (page_tables + size_t(ref_slot) * window_or_pages);

    float o_acc[16][4];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    const uint32_t load_k_row = tid >> 3;        // 0..15
    const uint32_t load_k_col = (tid & 7u) * 16u; // 0..112 (16 bf16 = 2 uint4 per thread)

    const KvSpans spans(kv_start_all, window_or_pages, page_tables);
    for (uint32_t kv_base = kv_start_all; kv_base < kv_end_all; kv_base += TK) {
        // Load TK=16 K and V tokens into shared memory (128 threads -> 2 uint4 per thread)
        const uint32_t t_kv = kv_base + load_k_row;
        if constexpr (Rht) {
            RhtVector k{}, v{};
            if (t_kv < kv_end_all) {
                const auto addr = target_linear_address(ref_slot, spans.physical(t_kv), kvh, kv_heads, window_or_pages,
                                                 slot_or_page_stride_elems, page_tables);
                k = load_rht<TargetPage>(kv_pool, addr);
                v = load_rht<TargetPage>(kv_pool + layer_stride_elems, addr);
            }
            sm_k.store(load_k_row, k);
            sm_v.store(load_k_row, v);
        } else if (t_kv < kv_end_all) {
            const __nv_bfloat16* base = nullptr;
            size_t off = 0;
            if (is_sliding) {
                const uint32_t rpos = t_kv % window_or_pages;
                base = swa_slot_base;
                off = size_t(rpos) * kv_row_stride + kv_head_off + load_k_col;
            } else {
                const uint32_t pg = t_kv >> 6;
                const uint32_t po = t_kv & 63u;
                const int32_t phys = __ldg(pt_row + pg);
                base = kv_pool + size_t(phys) * slot_or_page_stride_elems;
                off = size_t(po) * kv_row_stride + kv_head_off + load_k_col;
            }
            const uint4* ks = reinterpret_cast<const uint4*>(base + off);
            const uint4* vs = reinterpret_cast<const uint4*>(base + layer_stride_elems + off);
            uint4* kd = reinterpret_cast<uint4*>(&sm_k.at(load_k_row, load_k_col));
            uint4* vd = reinterpret_cast<uint4*>(&sm_v.at(load_k_row, load_k_col));
            kd[0] = __ldg(ks);
            kd[1] = __ldg(ks + 1);
            vd[0] = __ldg(vs);
            vd[1] = __ldg(vs + 1);
        } else {
            uint4* kd = reinterpret_cast<uint4*>(&sm_k.at(load_k_row, load_k_col));
            uint4* vd = reinterpret_cast<uint4*>(&sm_v.at(load_k_row, load_k_col));
            kd[0] = uint4{0, 0, 0, 0};
            kd[1] = uint4{0, 0, 0, 0};
            vd[0] = uint4{0, 0, 0, 0};
            vd[1] = uint4{0, 0, 0, 0};
        }
        __syncthreads();

        if (valid_row && kv_base < my_end && (kv_base + TK) > my_start) {
            (void)my_slot;
            auto valid = [=](unsigned c) { return c >= my_start && c < my_end; };
            attention_tc_tile(sm_q[warp], sm_k, sm_v, kv_base, attn_scale, valid, o_acc, m0, m1, l0, l1);
        }
        __syncthreads();
    }

    if constexpr (Rht) {
        if (!valid_row) return;
        // Reuse this warp's Q tile for eight FP32 heads at a time. Transpose
        // the MMA fragments to four contiguous eight-lane vectors per pass.
        auto* tmp = reinterpret_cast<float*>(sm_q[warp].data);
        #pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const float mass = half ? l1 : l0;
            const float inv = mass > 0.f ? 1.f / mass : 0.f;
            #pragma unroll
            for (unsigned dt = 0; dt < 16; ++dt) {
                tmp[dt * 64 + (lane ^ tile_swizzle(dt / 2))] = o_acc[dt][half * 2] * inv;
                tmp[dt * 64 + 32 + (lane ^ tile_swizzle(dt / 2))] = o_acc[dt][half * 2 + 1] * inv;
            }
            __syncwarp();
            #pragma unroll 1
            for (unsigned h = lane / 8; h < 8; h += 4) {
                RhtVector acc;
                #pragma unroll
                for (unsigned j = 0; j < 16; ++j) {
                    const unsigned d = RhtVector::lane() * 16 + j;
                    acc.values[j] = tmp[(d / 8) * 64 + (d % 2) * 32 +
                                        ((h * 4 + (d % 8) / 2) ^ tile_swizzle(d / 16))];
                }
                finish_rht(acc, 1.f, gate, out, size_t(my_row) * q_heads + qh_base + half * 8 + h);
            }
            __syncwarp();
        }
    } else if (valid_row) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* o_row0 = out + (size_t(my_row) * q_heads + qh_base + row_t) * D;
        __nv_bfloat16* o_row1 = out + (size_t(my_row) * q_heads + qh_base + row_t + 8u) * D;
        const __nv_bfloat16* g_row0 = gate + (size_t(my_row) * q_heads + qh_base + row_t) * D;
        const __nv_bfloat16* g_row1 = gate + (size_t(my_row) * q_heads + qh_base + row_t + 8u) * D;

        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
            const uint32_t dc = dt * 8u + col_t * 2u;
            const float2 gv0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + dc)));
            const float2 gv1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + dc)));
            const float v0x = (o_acc[dt][0] * inv_l0) / (1.0f + __expf(-gv0.x));
            const float v0y = (o_acc[dt][1] * inv_l0) / (1.0f + __expf(-gv0.y));
            const float v1x = (o_acc[dt][2] * inv_l1) / (1.0f + __expf(-gv1.x));
            const float v1y = (o_acc[dt][3] * inv_l1) / (1.0f + __expf(-gv1.y));
            *reinterpret_cast<uint32_t*>(o_row0 + dc) = pack_bf16x2(v0x, v0y);
            *reinterpret_cast<uint32_t*>(o_row1 + dc) = pack_bf16x2(v1x, v1y);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void swiglu_kernel(const __nv_bfloat16* __restrict__ gate,
                   const __nv_bfloat16* __restrict__ up,
                   __nv_bfloat16* __restrict__ out,
                   uint64_t total) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (idx >= total) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
}

__global__ __launch_bounds__(256, 4)
void logit_softcap_kernel(float* __restrict__ logits, uint64_t total, float mult, float cap) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (idx >= total) return;
    const float x = logits[idx] * mult;
    logits[idx] = (cap > 0.0f) ? (cap * tanhf(x / cap)) : x;
}

// Batched argmax: 1 CTA per logit row (single launch for B=1..N!)
__global__ __launch_bounds__(256, 4)
void argmax_f32_batched_kernel(const float* __restrict__ logits,
                               uint32_t vocab,
                               uint32_t num_rows,
                               int32_t* __restrict__ out_id,
                               float* __restrict__ out_val) {
    const uint32_t row = blockIdx.x;
    if (row >= num_rows) return;
    const float* lrow = logits + size_t(row) * vocab;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < vocab; i += 256u) {
        const float v = lrow[i];
        if (v > best_v) { best_v = v; best_i = int32_t(i); }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float tv = (lane < 8) ? sm_v[lane] : -1e38f;
        int32_t ti = (lane < 8) ? sm_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ti, off);
            if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
        }
        if (lane == 0) { out_id[row] = ti; if (out_val) out_val[row] = tv; }
    }
}

// FITQ feeds FP32 activations directly into the next projection's RHT.
namespace fitq_kernels {
template<class OutT>
__device__ __forceinline__ void glimmer_store(OutT* p, float v) {
    if constexpr (sizeof(OutT) == 2) *p = __float2bfloat16_rn(v);
    else *p = v;
}

// CenteredRMSNorm (weight initialized to 0 -> scale = 1.0 + w) with optional fused residual add!
// If residual != nullptr: computes out_norm = CenteredRMSNorm(x, w, eps) and residual_out = residual + out_norm
template<bool FusedResAdd, class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 4)
void rmsnorm_centered_kernel(OutT* __restrict__ out,
                             __nv_bfloat16* __restrict__ residual_inout,
                             const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w,
                             uint32_t rows,
                             uint32_t dim,
                             float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const __nv_bfloat16* xr = x + size_t(r) * dim;
    OutT* yr = out + size_t(r) * dim;
    __nv_bfloat16* rr = FusedResAdd ? (residual_inout + size_t(r) * dim) : nullptr;
    __shared__ float sm[8];
    __shared__ float inv;

    float sum = 0.0f;
    for (uint32_t c = tid; c < dim; c += 256u) {
        const float v = __bfloat162float(xr[c]);
        sum = __fmaf_rn(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) inv = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float s = inv;
    if ((dim & 3u) == 0u) {
        const uint2* xr4 = reinterpret_cast<const uint2*>(xr);
        const uint2* wr4 = reinterpret_cast<const uint2*>(w);
        const uint32_t d4 = dim >> 2;
        for (uint32_t c = tid; c < d4; c += 256u) {
            const uint2 rx = xr4[c], rw = wr4[c];
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            const float n0 = fx0.x * s * (1.0f + fw0.x);
            const float n1 = fx0.y * s * (1.0f + fw0.y);
            const float n2 = fx1.x * s * (1.0f + fw1.x);
            const float n3 = fx1.y * s * (1.0f + fw1.y);
            if constexpr (FusedResAdd) {
                uint2* rr4 = reinterpret_cast<uint2*>(rr);
                const uint2 oldr = rr4[c];
                const float2 fr0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&oldr.x));
                const float2 fr1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&oldr.y));
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                    fr0.x + __bfloat162float(__float2bfloat16_rn(n0)),
                    fr0.y + __bfloat162float(__float2bfloat16_rn(n1)));
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                    fr1.x + __bfloat162float(__float2bfloat16_rn(n2)),
                    fr1.y + __bfloat162float(__float2bfloat16_rn(n3)));
                rr4[c] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                    *reinterpret_cast<const uint32_t*>(&b1));
            } else if constexpr (sizeof(OutT) == 4) {
                reinterpret_cast<float4*>(yr)[c] = make_float4(n0, n1, n2, n3);
            } else {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(n0, n1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(n2, n3);
                reinterpret_cast<uint2*>(yr)[c] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
    } else {
        for (uint32_t c = tid; c < dim; c += 256u) {
            const float nrm = __bfloat162float(xr[c]) * s * (1.0f + __bfloat162float(w[c]));
            if constexpr (FusedResAdd) {
                const __nv_bfloat16 nb = __float2bfloat16_rn(nrm);
                const float sum_r = __bfloat162float(rr[c]) + __bfloat162float(nb);
                rr[c] = __float2bfloat16_rn(sum_r);
            } else {
                glimmer_store(yr + c, nrm);
            }
        }
    }
}

// Fused post-norm + residual add (exact BF16 rounding) -> next pre-norm!
// Eliminates 1 launch and 1 full residual read/write per sublayer (103 launches/token).
template<class OutT = float>
__global__ __launch_bounds__(256, 4)
void rmsnorm_post_res_pre_kernel(OutT* __restrict__ next_out,
                                 __nv_bfloat16* __restrict__ residual,
                                 const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w_post,
                                 const __nv_bfloat16* __restrict__ w_pre,
                                 uint32_t rows,
                                 uint32_t dim,
                                 float post_eps,
                                 float pre_eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const __nv_bfloat16* xr = x + size_t(r) * dim;
    __nv_bfloat16* rr = residual + size_t(r) * dim;
    OutT* yr = next_out + size_t(r) * dim;
    __shared__ float sm[8];
    __shared__ float inv_post;
    __shared__ float inv_pre;

    float sum_post = 0.0f;
    if ((dim & 3u) == 0u && !(uintptr_t(xr) & 7u)) {
        const uint32_t d4 = dim >> 2;
        const uint2* xr4 = reinterpret_cast<const uint2*>(xr);
        for (uint32_t c = tid; c < d4; c += 256u) {
            const uint2 raw = xr4[c];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            sum_post = __fmaf_rn(f0.x, f0.x, sum_post);
            sum_post = __fmaf_rn(f0.y, f0.y, sum_post);
            sum_post = __fmaf_rn(f1.x, f1.x, sum_post);
            sum_post = __fmaf_rn(f1.y, f1.y, sum_post);
        }
    } else {
        for (uint32_t c = tid; c < dim; c += 256u) {
            const float v = __bfloat162float(xr[c]);
            sum_post = __fmaf_rn(v, v, sum_post);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_post += __shfl_xor_sync(0xffffffffu, sum_post, off);
    if (lane == 0) sm[warp] = sum_post;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) inv_post = rsqrtf(t / float(dim) + post_eps);
    }
    __syncthreads();
    const float sp = inv_post;

    float sum_pre = 0.0f;
    if ((dim & 3u) == 0u && !(uintptr_t(xr) & 7u) && !(uintptr_t(rr) & 7u) && !(uintptr_t(w_post) & 7u)) {
        const uint32_t d4 = dim >> 2;
        const uint2* xr4 = reinterpret_cast<const uint2*>(xr);
        const uint2* wp4 = reinterpret_cast<const uint2*>(w_post);
        uint2* rr4 = reinterpret_cast<uint2*>(rr);
        for (uint32_t c = tid; c < d4; c += 256u) {
            const uint2 rx = xr4[c];
            const uint2 rw = wp4[c];
            const uint2 rres = rr4[c];
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            const float2 fr0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rres.x));
            const float2 fr1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rres.y));
            const float n0 = fx0.x * sp * (1.0f + fw0.x);
            const float n1 = fx0.y * sp * (1.0f + fw0.y);
            const float n2 = fx1.x * sp * (1.0f + fw1.x);
            const float n3 = fx1.y * sp * (1.0f + fw1.y);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(
                fr0.x + __bfloat162float(__float2bfloat16_rn(n0)),
                fr0.y + __bfloat162float(__float2bfloat16_rn(n1)));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(
                fr1.x + __bfloat162float(__float2bfloat16_rn(n2)),
                fr1.y + __bfloat162float(__float2bfloat16_rn(n3)));
            rr4[c] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                *reinterpret_cast<const uint32_t*>(&b1));
            const float2 fn0 = __bfloat1622float2(b0);
            const float2 fn1 = __bfloat1622float2(b1);
            sum_pre = __fmaf_rn(fn0.x, fn0.x, sum_pre);
            sum_pre = __fmaf_rn(fn0.y, fn0.y, sum_pre);
            sum_pre = __fmaf_rn(fn1.x, fn1.x, sum_pre);
            sum_pre = __fmaf_rn(fn1.y, fn1.y, sum_pre);
        }
    } else {
        for (uint32_t c = tid; c < dim; c += 256u) {
            const float nrm = __bfloat162float(xr[c]) * sp * (1.0f + __bfloat162float(w_post[c]));
            const __nv_bfloat16 nb = __float2bfloat16_rn(nrm);
            const __nv_bfloat16 rb = __float2bfloat16_rn(__bfloat162float(rr[c]) + __bfloat162float(nb));
            rr[c] = rb;
            const float rv = __bfloat162float(rb);
            sum_pre = __fmaf_rn(rv, rv, sum_pre);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_pre += __shfl_xor_sync(0xffffffffu, sum_pre, off);
    if (lane == 0) sm[warp] = sum_pre;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) inv_pre = rsqrtf(t / float(dim) + pre_eps);
    }
    __syncthreads();
    const float spr = inv_pre;

    if ((dim & 3u) == 0u && !(uintptr_t(rr) & 7u) && !(uintptr_t(w_pre) & 7u) &&
        !(uintptr_t(yr) & (sizeof(OutT) == 4 ? 15u : 7u))) {
        const uint32_t d4 = dim >> 2;
        const uint2* rr4 = reinterpret_cast<const uint2*>(rr);
        const uint2* wpre4 = reinterpret_cast<const uint2*>(w_pre);
        for (uint32_t c = tid; c < d4; c += 256u) {
            const uint2 rres = rr4[c];
            const uint2 rw = wpre4[c];
            const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rres.x));
            const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rres.y));
            const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.x));
            const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw.y));
            const float n0 = fx0.x * spr * (1.0f + fw0.x);
            const float n1 = fx0.y * spr * (1.0f + fw0.y);
            const float n2 = fx1.x * spr * (1.0f + fw1.x);
            const float n3 = fx1.y * spr * (1.0f + fw1.y);
            if constexpr (sizeof(OutT) == 4) {
                reinterpret_cast<float4*>(yr)[c] = make_float4(n0, n1, n2, n3);
            } else {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(n0, n1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(n2, n3);
                reinterpret_cast<uint2*>(yr)[c] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
    } else {
        for (uint32_t c = tid; c < dim; c += 256u) {
            glimmer_store(yr + c, __bfloat162float(rr[c]) * spr * (1.0f + __bfloat162float(w_pre[c])));
        }
    }
}

// Standard RMSNorm (final model.language_model.norm: scale = w, NOT 1.0 + w)
template<class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 4)
void rmsnorm_standard_kernel(OutT* __restrict__ out,
                             const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w,
                             const uint32_t* src_rows, uint32_t rows,
                             uint32_t dim,
                             float eps) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const __nv_bfloat16* xr = x + size_t(src_rows ? src_rows[r] : r) * dim;
    OutT* yr = out + size_t(r) * dim;
    __shared__ float sm[8];
    __shared__ float inv;

    float sum = 0.0f;
    for (uint32_t c = tid; c < dim; c += 256u) {
        const float v = __bfloat162float(xr[c]);
        sum = __fmaf_rn(v, v, sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) inv = powf(t / float(dim) + eps, -0.5f);
    }
    __syncthreads();
    const float s = inv;
    for (uint32_t c = tid; c < dim; c += 256u) {
        glimmer_store(yr + c, __bfloat162float(xr[c]) * s * __bfloat162float(w[c]));
    }
}


__device__ __forceinline__ float centered_norm_val(float x, float inv, float w) {
    return __fmul_rn(__fmul_rn(x, inv), __fadd_rn(1.0f, w));
}

template<bool Rht = false>
__global__ __launch_bounds__(norm_threads)
void decode_res_prenorm_kernel(float* __restrict__ norm_out,
                               __nv_bfloat16* __restrict__ hidden,
                               const __nv_bfloat16* __restrict__ proj,
                               const __nv_bfloat16* __restrict__ post_w,
                               const __nv_bfloat16* __restrict__ pre_w,
                               uint32_t dim, float post_eps, float pre_eps
#ifdef HDLAB_ENABLE_QUANT_FITQ10
                               , fitq10::sm80::PrequantPlan plan = {}, unsigned rot = 1,
                               const uint8_t* signs = nullptr
#endif
                               ) {
    extern __shared__ float4 centered[];
    __shared__ float stripes[norm_threads], post[8], pre[8];
    const uint32_t t = threadIdx.x;
    const bool valid = t < dim / 8u;
    const size_t idx = size_t(blockIdx.x) * (dim / 8u) + t;
    uint4* residual = reinterpret_cast<uint4*>(hidden);
    const uint4 x = valid ? __ldg(reinterpret_cast<const uint4*>(proj) + idx) : uint4{};
    const uint4 w = valid ? __ldg(reinterpret_cast<const uint4*>(post_w) + t) : uint4{};
    const uint4 h = valid ? residual[idx] : uint4{};
    const uint4 next = valid ? __ldg(reinterpret_cast<const uint4*>(pre_w) + t) : uint4{};
    const float inv1 = rsqrtf(decode_sum_sq(sum_sq_u4(x), stripes, post) / float(dim) + post_eps);
    const uint4 res = bf16_add_u4(h, scale_centered_u4(x, w, inv1));
    if (valid) residual[idx] = res;
    const float inv2 = rsqrtf(decode_sum_sq(sum_sq_u4(res), stripes, pre) / float(dim) + pre_eps);
    if (valid) {
        auto pair = [=](uint32_t a, uint32_t b) {
            const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
            return make_float2(centered_norm_val(v.x, inv2, g.x),
                               centered_norm_val(v.y, inv2, g.y));
        };
        auto* dst = Rht ? reinterpret_cast<float2*>(centered) + t * 4
                        : reinterpret_cast<float2*>(norm_out) + idx * 4;
        dst[0] = pair(res.x, next.x);
        dst[1] = pair(res.y, next.y);
        dst[2] = pair(res.z, next.z);
        dst[3] = pair(res.w, next.w);
    }
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    if constexpr (Rht)
        fitq10::sm80::rht_prenorm_row<norm_threads>(centered, dim, rot, signs, plan);
#endif
}

#ifdef HDLAB_ENABLE_QUANT_FITQ20
__global__ __launch_bounds__(256, 4)
void f32_to_bf16_vec_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, uint64_t n) {
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t base = idx4 << 2;
    if (base + 3ull < n) {
        const float4 v = reinterpret_cast<const float4*>(src)[idx4];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b0);
        packed.y = *reinterpret_cast<const uint32_t*>(&b1);
        reinterpret_cast<uint2*>(dst)[idx4] = packed;
    } else {
        for (uint64_t i = base; i < n && i < base + 4ull; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

// Fused post-norm + residual add + pre-norm + FITQ 2.0 RHT + Block-128 A8 quantization.
// Dynamic SMEM: dim * sizeof(float) (<= 32 KiB for dim <= 8192).
__global__ __launch_bounds__(norm_threads)
void decode_res_prenorm_fitq20_kernel(__nv_bfloat16* __restrict__ hidden,
                                      const __nv_bfloat16* __restrict__ proj,
                                      const __nv_bfloat16* __restrict__ post_w,
                                      const __nv_bfloat16* __restrict__ pre_w,
                                      uint32_t dim, float post_eps, float pre_eps,
                                      uint32_t rot_in, const uint32_t* __restrict__ sign_in,
                                      fitq20::RhtA8Rows out) {
    extern __shared__ float4 centered[];
    __shared__ float stripes[norm_threads], post[8], pre[8];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t warp = t >> 5;
    const uint32_t lane = t & 31u;
    const bool valid = t < dim / 8u;
    const size_t idx = size_t(row) * (dim / 8u) + t;
    uint4* residual = reinterpret_cast<uint4*>(hidden);
    const uint4 x = valid ? __ldg(reinterpret_cast<const uint4*>(proj) + idx) : uint4{};
    const uint4 w = valid ? __ldg(reinterpret_cast<const uint4*>(post_w) + t) : uint4{};
    const uint4 h = valid ? residual[idx] : uint4{};
    const uint4 next = valid ? __ldg(reinterpret_cast<const uint4*>(pre_w) + t) : uint4{};
    const float inv1 = rsqrtf(decode_sum_sq(sum_sq_u4(x), stripes, post) / float(dim) + post_eps);
    const uint4 res = bf16_add_u4(h, scale_centered_u4(x, w, inv1));
    if (valid) residual[idx] = res;
    const float inv2 = rsqrtf(decode_sum_sq(sum_sq_u4(res), stripes, pre) / float(dim) + pre_eps);
    if (valid) {
        // Each thread owns 8 contiguous elements (base = t*8), all 8 sign bits live in 1 byte of sign_in[t >> 2]!
        const uint32_t s8 = sign_in ? ((__ldg(sign_in + (t >> 2)) >> ((t & 3u) * 8u)) & 0xFFu) : 0u;
        auto pair = [=](uint32_t a, uint32_t b, uint32_t s2) {
            const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
            const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
            float y0 = centered_norm_val(v.x, inv2, g.x);
            float y1 = centered_norm_val(v.y, inv2, g.y);
            y0 = __uint_as_float(__float_as_uint(y0) ^ ((s2 & 1u) << 31));
            y1 = __uint_as_float(__float_as_uint(y1) ^ (((s2 >> 1) & 1u) << 31));
            return make_float2(y0, y1);
        };
        auto* dst = reinterpret_cast<float2*>(centered) + t * 4u;
        dst[0] = pair(res.x, next.x, (s8 >> 0) & 3u);
        dst[1] = pair(res.y, next.y, (s8 >> 2) & 3u);
        dst[2] = pair(res.z, next.z, (s8 >> 4) & 3u);
        dst[3] = pair(res.w, next.w, (s8 >> 6) & 3u);
    }
    __syncthreads();

    // Fast path for rot_in == 512 (dim % 512 == 0): 1 warp = 512 elems in 4 float4 regs -> 0 SMEM butterfly passes!
    const uint32_t dim4 = dim >> 2;
    const uint32_t num_warps = norm_threads >> 5;
    if (rot_in == 512u && (dim & 511u) == 0u) {
        const uint32_t n_chunks512 = dim >> 9;
        auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * dim);
        float* sc_row = out.scales + size_t(row) * out.num_blocks;
        const float inv = rsqrtf(512.0f);
        float row_wsum = 0.0f;
        auto warp_fwht128 = [&](float4 v) -> float4 {
            const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
            const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
            v = make_float4(__fadd_rn(x0, x2), __fadd_rn(x1, x3),
                            __fsub_rn(x0, x2), __fsub_rn(x1, x3));
            #pragma unroll
            for (uint32_t d = 1u; d <= 16u; d <<= 1) {
                float4 o;
                o.x = __shfl_xor_sync(0xffffffffu, v.x, static_cast<int>(d));
                o.y = __shfl_xor_sync(0xffffffffu, v.y, static_cast<int>(d));
                o.z = __shfl_xor_sync(0xffffffffu, v.z, static_cast<int>(d));
                o.w = __shfl_xor_sync(0xffffffffu, v.w, static_cast<int>(d));
                v = (lane & d) ? fitq20::gpu::rht_sub4(o, v) : fitq20::gpu::rht_add4(v, o);
            }
            return v;
        };
        for (uint32_t c = warp; c < n_chunks512; c += num_warps) {
            const uint32_t b4 = c * 128u + lane;
            float4 v0 = warp_fwht128(centered[b4 +  0u]);
            float4 v1 = warp_fwht128(centered[b4 + 32u]);
            float4 v2 = warp_fwht128(centered[b4 + 64u]);
            float4 v3 = warp_fwht128(centered[b4 + 96u]);
            { float4 a = fitq20::gpu::rht_add4(v0, v1), b = fitq20::gpu::rht_sub4(v0, v1); v0 = a; v1 = b; }
            { float4 a = fitq20::gpu::rht_add4(v2, v3), b = fitq20::gpu::rht_sub4(v2, v3); v2 = a; v3 = b; }
            { float4 a = fitq20::gpu::rht_add4(v0, v2), b = fitq20::gpu::rht_sub4(v0, v2); v0 = a; v2 = b; }
            { float4 a = fitq20::gpu::rht_add4(v1, v3), b = fitq20::gpu::rht_sub4(v1, v3); v1 = a; v3 = b; }
            auto emit = [&](float4 v, uint32_t sub) {
                v = fitq20::gpu::rht_mul4(v, inv);
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                amax = fmaxf(amax, 1e-8f);
                const float s_inv = __fdiv_rn(127.0f, amax);
                const float scale = __fdiv_rn(amax, 127.0f);
                int32_t sum_a = 0;
                xq_u32[b4 + sub * 32u] = fitq20::gpu::pack_a8_4(v, s_inv, sum_a);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
                if (lane == 0u) {
                    sc_row[c * 4u + sub] = scale;
                    row_wsum = __fadd_rn(row_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
                }
            };
            emit(v0, 0u); emit(v1, 1u); emit(v2, 2u); emit(v3, 3u);
        }
        if (lane == 0u) stripes[warp] = row_wsum;
        __syncthreads();
        if (warp == 0u) {
            float acc = (lane < num_warps) ? stripes[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
            if (lane == 0u) out.weighted_sum[row] = acc;
        }
        return;
    }
    if (rot_in > 128u) {
        for (uint32_t i4 = t; i4 < dim4; i4 += norm_threads) {
            float4 v = centered[i4];
            const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
            const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
            v = make_float4(__fadd_rn(x0, x2), __fadd_rn(x1, x3),
                            __fsub_rn(x0, x2), __fsub_rn(x1, x3));
            #pragma unroll
            for (uint32_t d = 1u; d <= 16u; d <<= 1) {
                float4 o;
                o.x = __shfl_xor_sync(0xffffffffu, v.x, static_cast<int>(d));
                o.y = __shfl_xor_sync(0xffffffffu, v.y, static_cast<int>(d));
                o.z = __shfl_xor_sync(0xffffffffu, v.z, static_cast<int>(d));
                o.w = __shfl_xor_sync(0xffffffffu, v.w, static_cast<int>(d));
                v = (lane & d) ? fitq20::gpu::rht_sub4(o, v) : fitq20::gpu::rht_add4(v, o);
            }
            centered[i4] = v;
        }
        __syncthreads();
        const uint32_t rot4 = rot_in >> 2;
        for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
            const uint32_t pairs = dim4 >> 1;
            for (uint32_t p = t; p < pairs; p += norm_threads) {
                const uint32_t blk = p / h4;
                const uint32_t off = p % h4;
                const uint32_t si = blk * (h4 << 1) + off;
                const float4 a = centered[si];
                const float4 b = centered[si + h4];
                centered[si] = fitq20::gpu::rht_add4(a, b);
                centered[si + h4] = fitq20::gpu::rht_sub4(a, b);
            }
            __syncthreads();
        }
        const float inv = rsqrtf(static_cast<float>(rot_in));
        for (uint32_t i4 = t; i4 < dim4; i4 += norm_threads) {
            centered[i4] = fitq20::gpu::rht_mul4(centered[i4], inv);
        }
        __syncthreads();
    }

    // Block-128 A8 quantization (1 warp per 128-element block).
    const uint32_t n_blocks = out.num_blocks;
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * dim);
    float* sc_row = out.scales + static_cast<size_t>(row) * n_blocks;
    float local_wsum = 0.0f;
    for (uint32_t b = warp; b < n_blocks; b += num_warps) {
        const uint32_t col4 = b * 32u + lane;
        float4 v = centered[col4];
        if (rot_in <= 128u) fitq20::gpu::warp_fwht_128(v, lane, rot_in);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[col4] = fitq20::gpu::pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[b] = scale;
            local_wsum = __fadd_rn(local_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    }
    if (lane == 0u) stripes[warp] = local_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < num_warps) ? stripes[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}
#endif

__global__ __launch_bounds__(512, 2)
void split_attention_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ kv_pool,
                           const uint32_t* __restrict__ positions,
                           const uint32_t* __restrict__ slot_ids,
                           const int32_t* __restrict__ page_tables,
                           uint32_t rows,
                           uint32_t q_heads,
                           uint32_t kv_heads,
                           uint32_t is_sliding,
                           uint32_t window_or_pages,
                           uint32_t sliding_window,
                           uint64_t layer_stride_elems,
                           uint64_t slot_or_page_stride_elems,
                           float attn_scale, AttentionPartial* __restrict__ partials,
                           const VerifyRow* verify) {
    constexpr uint32_t WARPS = 16u;
    const uint32_t row = blockIdx.y;
    const uint32_t qh = blockIdx.x;
    if (row >= rows || qh >= q_heads) return;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t pos = positions[row];
    if (pos == UINT32_MAX) return;
    const uint32_t slot = slot_ids[row];
    const uint32_t start = (is_sliding && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    const uint32_t end = pos + 1u;
    const uint32_t splits = active_splits(end - start, gridDim.z);
    if (blockIdx.z >= splits) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Load Q[row, qh, lane*4 .. lane*4+3] via single coalesced uint2
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q + (size_t(row) * q_heads + qh) * decode_head_dim) + lane);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t kv_head_off = kvh * decode_head_dim;
    const uint32_t kv_row_stride = kv_heads * decode_head_dim;
    const __nv_bfloat16* swa_slot_base = is_sliding ? (kv_pool + size_t(slot) * slot_or_page_stride_elems) : nullptr;
    const int32_t* pt_row = is_sliding ? nullptr : (page_tables + size_t(slot) * window_or_pages);

    // A window spans at most one ring wrap. Hoist the variable division
    // out of the token loop.
    const uint32_t ring_base = is_sliding && start >= window_or_pages
        ? (start / window_or_pages) * window_or_pages : 0u;
    const uint32_t first = start + blockIdx.z * WARPS + warp;
    // Map verify depths > root through the exact ancestor bitmask.
    const uint32_t root = verify ? positions[verify[row].base] : end;
    const uint32_t word = verify ? verify[row].word : 0u;
    const uint32_t gap = verify ? verify[row].kv_pos - pos : 0u;
    for (uint32_t logical = first; logical < end; logical += WARPS * splits) {
        const uint32_t t = verify ? branch_kv(logical, root, word, gap) : logical;
        if (verify && t >= root && ((t - root) >= 32u || !(word & (1u << (t - root))))) continue;
        const __nv_bfloat16* base = nullptr;
        size_t off = 0;
        if (is_sliding) {
            const uint32_t rel = t - ring_base;
            const uint32_t rpos = rel >= window_or_pages ? rel - window_or_pages : rel;
            base = swa_slot_base;
            off = size_t(rpos) * kv_row_stride + kv_head_off;
        } else {
            const uint32_t pg = t >> 6;
            const uint32_t po = t & 63u;
            const int32_t phys = __ldg(pt_row + pg);
            base = kv_pool + size_t(phys) * slot_or_page_stride_elems;
            off = size_t(po) * kv_row_stride + kv_head_off;
        }
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(base + off) + lane);
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(base + layer_stride_elems + off) + lane);
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));

        float dot = __fmaf_rn(k01.x, q01.x, __fmaf_rn(k01.y, q01.y, __fmaf_rn(k23.x, q23.x, k23.y * q23.y)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
        dot *= attn_scale;

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;

        const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.x));
        const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vv.y));
        o0 = __fmaf_rn(p, v01.x, o0 * alpha);
        o1 = __fmaf_rn(p, v01.y, o1 * alpha);
        o2 = __fmaf_rn(p, v23.x, o2 * alpha);
        o3 = __fmaf_rn(p, v23.y, o3 * alpha);
        m_max = m_new;
    }

    __shared__ float sm_m[WARPS];
    __shared__ float sm_l[WARPS];
    __shared__ __align__(16) float sm_o[WARPS][decode_head_dim];

    if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
    reinterpret_cast<float4*>(sm_o[warp])[lane] = make_float4(o0, o1, o2, o3);
    __syncthreads();

    // Compute the warp weights in parallel and distribute the numerator
    // reduction over all head coordinates. Keep the original FMA order.
    __shared__ float weights[WARPS];
    AttentionPartial& partial = partials[(size_t(row) * gridDim.z + blockIdx.z) * q_heads + qh];
    if (warp == 0) {
        const uint32_t w = lane % WARPS;
        float gm = sm_m[w];
        #pragma unroll
        for (int off = WARPS / 2; off; off >>= 1)
            gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, off));
        if (lane < WARPS) weights[w] = sm_l[w] > 0.0f ? __expf(sm_m[w] - gm) : 0.0f;
        if (!lane) partial.max_logit = gm;
    }
    __syncthreads();
    if (!tid) {
        float mass = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < WARPS; ++w) mass += weights[w] * sm_l[w];
        partial.mass = mass;
    }
    if (tid < decode_head_dim) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < WARPS; ++w) acc = __fmaf_rn(weights[w], sm_o[w][tid], acc);
        reinterpret_cast<float*>(partial.out)[tid] = acc;
    }
}

// One warp per head. Combine unnormalized FP32 partials before the gate
// and preserve the ordinary O projection input and quantization boundary.
__global__ __launch_bounds__(128, 8)
void merge_attention_kernel(const AttentionPartial* __restrict__ partials,
                            const __nv_bfloat16* __restrict__ gate,
                            const uint32_t* __restrict__ positions,
                            uint32_t heads, uint32_t window, uint32_t limit,
                            float* __restrict__ out) {
    const uint32_t row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (positions[row] == UINT32_MAX) {
        if (h < heads) zero_attention(out, size_t(row) * heads + h, 1, 32);
        return;
    }
    const uint32_t length = positions[row] + 1u;
    const uint32_t splits = active_splits(window ? min(window, length) : length, limit);
    const AttentionPartial* base = partials + size_t(row) * limit * heads;
    if (h < heads) {
        const size_t idx = (size_t(row) * heads + h) * warpSize + lane;
        const uint2 g = __ldg(reinterpret_cast<const uint2*>(gate) + idx);
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
        float4 v = base[h].out[lane];
        float mass = base[h].mass;
        float m = base[h].max_logit;
        for (uint32_t s = 1; s < splits; ++s) {
            const AttentionPartial& part = base[s * heads + h];
            const float4 u = part.out[lane];
            const float next = fmaxf(m, part.max_logit);
            const float a = __expf(m - next);
            const float b = __expf(part.max_logit - next);
            mass = mass * a + part.mass * b;
            v.x = __fmaf_rn(b, u.x, a * v.x);
            v.y = __fmaf_rn(b, u.y, a * v.y);
            v.z = __fmaf_rn(b, u.z, a * v.z);
            v.w = __fmaf_rn(b, u.w, a * v.w);
            m = next;
        }
        const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            (v.x * inv) / (1.0f + __expf(-g01.x)), (v.y * inv) / (1.0f + __expf(-g01.y)),
            (v.z * inv) / (1.0f + __expf(-g23.x)), (v.w * inv) / (1.0f + __expf(-g23.y)));
    }
}

// GQA Attention + Fused sigmoid(gate) multiply!
// 1 CTA (4 warps = 128 threads) per (row, q_head).
// Warps split the valid KV sequence [start_pos..pos] and merge via online softmax in shared memory.
// Zero register spills, handles both SWA ring and paged global KV, any context length up to max_pos!
template<class OutT = __nv_bfloat16>
__global__ __launch_bounds__(128, 8)
void gqa_attn_gated_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ gate,
                           const __nv_bfloat16* __restrict__ kv_pool,
                           const uint32_t* __restrict__ positions,
                           const uint32_t* __restrict__ slot_ids,
                           const int32_t* __restrict__ page_tables,
                           OutT* __restrict__ out,
                           uint32_t rows,
                           uint32_t q_heads,
                           uint32_t kv_heads,
                           uint32_t is_sliding,
                           uint32_t window_or_pages,
                           uint32_t sliding_window,
                           uint64_t layer_stride_elems,
                           uint64_t slot_or_page_stride_elems,
                           float attn_scale, const VerifyRow* verify) {
    const uint32_t row = blockIdx.y;
    const uint32_t qh = blockIdx.x;
    if (row >= rows || qh >= q_heads) return;
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const uint32_t pos = positions[row];
    if (pos == UINT32_MAX) return zero_attention(out, size_t(row) * q_heads + qh);
    const uint32_t slot = slot_ids[row];
    const uint32_t start = (is_sliding && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    const uint32_t end = pos + 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Coalesced uint2 (4 BF16/lane, 32 lanes = full 128-dim head!)
    const uint2 rq = reinterpret_cast<const uint2*>(q + (size_t(row) * q_heads + qh) * 128u)[lane];
    const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.x));
    const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rq.y));
    const float q0 = qa.x, q1 = qa.y, q2 = qb.x, q3 = qb.y;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t kv_head_off = kvh * 128u;
    // Map verify depths > root through the exact ancestor bitmask.
    const uint32_t root = verify ? positions[verify[row].base] : end;
    const uint32_t word = verify ? verify[row].word : 0u;
    const uint32_t gap = verify ? verify[row].kv_pos - pos : 0u;
    for (uint32_t logical = start + warp; logical < end; logical += 4u) {
        const uint32_t t = verify ? branch_kv(logical, root, word, gap) : logical;
        if (verify && t >= root && ((t - root) >= 32u || !(word & (1u << (t - root))))) continue;
        const __nv_bfloat16* base = nullptr;
        size_t off = 0;
        if (is_sliding) {
            const uint32_t rpos = t % window_or_pages;
            base = kv_pool + size_t(slot) * slot_or_page_stride_elems;
            off = size_t(rpos) * kv_heads * 128u + kv_head_off;
        } else {
            const uint32_t pg = t >> 6;
            const uint32_t po = t & 63u;
            const int32_t phys = page_tables[size_t(slot) * window_or_pages + pg];
            base = kv_pool + size_t(phys) * slot_or_page_stride_elems;
            off = size_t(po) * kv_heads * 128u + kv_head_off;
        }
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(base + off) + lane);
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(base + layer_stride_elems + off) + lane);
        const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.x));
        const float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk.y));
        const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        const float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        float dot = __fmaf_rn(ka.x, q0, __fmaf_rn(ka.y, q1, __fmaf_rn(kb.x, q2, kb.y * q3)));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        dot *= attn_scale;

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float pp = __expf(dot - m_new);
        l_sum = l_sum * alpha + pp;
        o0 = __fmaf_rn(pp, va.x, o0 * alpha);
        o1 = __fmaf_rn(pp, va.y, o1 * alpha);
        o2 = __fmaf_rn(pp, vb.x, o2 * alpha);
        o3 = __fmaf_rn(pp, vb.y, o3 * alpha);
        m_max = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float4 sm_o[4][32];

    if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
    sm_o[warp][lane] = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (warp == 0) {
        const float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        const float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - gm) : 0.0f;
        const float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - gm) : 0.0f;
        const float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - gm) : 0.0f;
        const float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - gm) : 0.0f;
        const float gl = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

        const float4 a0 = sm_o[0][lane], a1 = sm_o[1][lane], a2 = sm_o[2][lane], a3 = sm_o[3][lane];
        const uint2 rg = reinterpret_cast<const uint2*>(gate + (size_t(row) * q_heads + qh) * 128u)[lane];
        const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        const float y0 = (w0 * a0.x + w1 * a1.x + w2 * a2.x + w3 * a3.x) * inv_l * (1.0f / (1.0f + __expf(-ga.x)));
        const float y1 = (w0 * a0.y + w1 * a1.y + w2 * a2.y + w3 * a3.y) * inv_l * (1.0f / (1.0f + __expf(-ga.y)));
        const float y2 = (w0 * a0.z + w1 * a1.z + w2 * a2.z + w3 * a3.z) * inv_l * (1.0f / (1.0f + __expf(-gb.x)));
        const float y3 = (w0 * a0.w + w1 * a1.w + w2 * a2.w + w3 * a3.w) * inv_l * (1.0f / (1.0f + __expf(-gb.y)));
        OutT* dst = out + (size_t(row) * q_heads + qh) * 128u;
        if constexpr (sizeof(OutT) == 4) {
            reinterpret_cast<float4*>(dst)[lane] = make_float4(y0, y1, y2, y3);
        } else {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
            reinterpret_cast<uint2*>(dst)[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1));
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float x, float y) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// Generic GQA=16 Tensor Core FlashAttention kernel (head_dim == 128).
// Uses mma.sync.m16n8k16 (M=16 Q heads sharing 1 KV head, BN=16 tokens/warp/iter).
// 1 CTA (4 warps = 128 threads) per (kv_head, row). Reuses K/V 16x across Q heads!
template<class OutT = __nv_bfloat16>
__global__ __launch_bounds__(128, 4)
void gqa_attn_gated_tc16_kernel(const __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ gate,
                                const __nv_bfloat16* __restrict__ kv_pool,
                                const uint32_t* __restrict__ positions,
                                const uint32_t* __restrict__ slot_ids,
                                const int32_t* __restrict__ page_tables,
                                OutT* __restrict__ out,
                                uint32_t rows,
                                uint32_t q_heads,
                                uint32_t kv_heads,
                                uint32_t is_sliding,
                                uint32_t window_or_pages,
                                uint32_t sliding_window,
                                uint64_t layer_stride_elems,
                                uint64_t slot_or_page_stride_elems,
                                float attn_scale) {
    const uint32_t kvh = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= rows || kvh >= kv_heads) return;
    const uint32_t qh_base = kvh * 16u;
    const uint32_t pos = positions[row];
    if (pos == UINT32_MAX) return zero_attention(out, size_t(row) * q_heads + qh_base, 16);
    const uint32_t slot = slot_ids[row];
    const uint32_t start = (is_sliding && pos + 1u > sliding_window) ? (pos + 1u - sliding_window) : 0u;
    const uint32_t end = pos + 1u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t4 = lane & 3u;

    // SMEM: sm_q[16][66] u32 (4224 B) + sm_kv[4][16][66] u32 (16896 B) = 21120 B
    // Padded to 66 u32 (132 BF16) per row for conflict-free access.
    __shared__ uint32_t sm_q[16][66];
    __shared__ uint32_t sm_kv[4][16][66];
    __shared__ float sm_m[4][16];
    __shared__ float sm_l[4][16];

    // Load 16 Q heads [16, 128 BF16] = 16 * 16 uint4 loads (128 threads -> 2 uint4/thread)
    const __nv_bfloat16* q_src = q + (size_t(row) * q_heads + qh_base) * 128u;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t idx = tid + uint32_t(i) * 128u; // 0..255 (16 rows * 16 uint4)
        const uint32_t qr = idx >> 4;
        const uint32_t qc = (idx & 15u) << 2; // u32 index (0,4,...,60)
        const uint4 v = reinterpret_cast<const uint4*>(q_src + qr * 128u)[idx & 15u];
        sm_q[qr][qc + 0] = v.x;
        sm_q[qr][qc + 1] = v.y;
        sm_q[qr][qc + 2] = v.z;
        sm_q[qr][qc + 3] = v.w;
    }
    __syncthreads();

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    constexpr float kLog2e = 1.4426950408889634f;
    const float scale_log2 = attn_scale * kLog2e;
    const uint32_t kv_head_off = kvh * 128u;
    const uint32_t kv_tok_stride = kv_heads * 128u;
    const __nv_bfloat16* swa_base = is_sliding
        ? (kv_pool + size_t(slot) * slot_or_page_stride_elems)
        : nullptr;
    const int32_t* slot_pages = is_sliding ? nullptr : (page_tables + size_t(slot) * window_or_pages);

    for (uint32_t t_base = start + warp * 16u; t_base < end; t_base += 64u) {
        // Stage K tile [16][128 BF16] into sm_kv[warp] (32 lanes * 8 rows? 16 rows * 16 uint4 = 256 uint4 / 32 lanes = 8 uint4/lane)
        // Each half-row = 8 uint4 -> 16 lanes load 1 row (2 rows per step -> 8 steps for 16 rows!)
        const uint32_t lr0 = lane >> 4; // 0 or 1
        const uint32_t lc  = lane & 15u;
        const uint32_t lc4 = lc << 2;
        auto kv_ptr_for = [&](uint32_t t) -> const __nv_bfloat16* {
            if (is_sliding) {
                uint32_t rpos = (window_or_pages == 2048u) ? (t & 2047u)
                              : (t >= window_or_pages ? (t % window_or_pages) : t);
                return swa_base + size_t(rpos) * kv_tok_stride + kv_head_off;
            }
            const int32_t phys = slot_pages[t >> 6];
            return kv_pool + size_t(phys) * slot_or_page_stride_elems +
                   size_t(t & 63u) * kv_tok_stride + kv_head_off;
        };
        // Cache the 8 token pointers owned by this lane (lr0 = 0 even, 1 odd) in registers — zero stack!
        const __nv_bfloat16* my_ptrs[8];
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const uint32_t t = t_base + uint32_t(step * 2) + lr0;
            my_ptrs[step] = (t < end) ? kv_ptr_for(t) : nullptr;
        }
        // Load K into sm_kv[warp]
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const uint32_t rr = uint32_t(step * 2) + lr0;
            const __nv_bfloat16* p = my_ptrs[step];
            const uint4 vk = p ? __ldg(reinterpret_cast<const uint4*>(p) + lc) : make_uint4(0u, 0u, 0u, 0u);
            sm_kv[warp][rr][lc4 + 0] = vk.x;
            sm_kv[warp][rr][lc4 + 1] = vk.y;
            sm_kv[warp][rr][lc4 + 2] = vk.z;
            sm_kv[warp][rr][lc4 + 3] = vk.w;
        }
        __syncwarp();

        // Compute S = Q @ K^T (two m16n8k16 tiles: S0 cols 0..7, S1 cols 8..15)
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0; ks < 64u; ks += 8u) {
            const uint32_t a0 = sm_q[g][ks + t4];
            const uint32_t a1 = sm_q[g + 8u][ks + t4];
            const uint32_t a2 = sm_q[g][ks + 4u + t4];
            const uint32_t a3 = sm_q[g + 8u][ks + 4u + t4];
            const uint32_t b0_0 = sm_kv[warp][g][ks + t4];
            const uint32_t b0_1 = sm_kv[warp][g][ks + 4u + t4];
            const uint32_t b1_0 = sm_kv[warp][g + 8u][ks + t4];
            const uint32_t b1_1 = sm_kv[warp][g + 8u][ks + 4u + t4];
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0_0, b0_1, s0_0, s0_1, s0_2, s0_3);
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b1_0, b1_1, s1_0, s1_1, s1_2, s1_3);
        }
        // Apply scale and causal/end mask
        const uint32_t c0 = t4 * 2u;
        s0_0 = (t_base + c0      < end) ? (s0_0 * scale_log2) : -1e30f;
        s0_1 = (t_base + c0 + 1u < end) ? (s0_1 * scale_log2) : -1e30f;
        s0_2 = (t_base + c0      < end) ? (s0_2 * scale_log2) : -1e30f;
        s0_3 = (t_base + c0 + 1u < end) ? (s0_3 * scale_log2) : -1e30f;
        s1_0 = (t_base + 8u + c0      < end) ? (s1_0 * scale_log2) : -1e30f;
        s1_1 = (t_base + 8u + c0 + 1u < end) ? (s1_1 * scale_log2) : -1e30f;
        s1_2 = (t_base + 8u + c0      < end) ? (s1_2 * scale_log2) : -1e30f;
        s1_3 = (t_base + 8u + c0 + 1u < end) ? (s1_3 * scale_log2) : -1e30f;

        // Online softmax across 4 lanes per row (only 2 shuffles!)
        float rm0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        float rm1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        const float nm0 = fmaxf(m0, rm0);
        const float nm1 = fmaxf(m1, rm1);
        const float alpha0 = (l0 > 0.0f) ? exp2f(m0 - nm0) : 0.0f;
        const float alpha1 = (l1 > 0.0f) ? exp2f(m1 - nm1) : 0.0f;
        m0 = nm0; m1 = nm1;

        const float p0_0 = (t_base + c0      < end) ? exp2f(s0_0 - m0) : 0.0f;
        const float p0_1 = (t_base + c0 + 1u < end) ? exp2f(s0_1 - m0) : 0.0f;
        const float p0_2 = (t_base + c0      < end) ? exp2f(s0_2 - m1) : 0.0f;
        const float p0_3 = (t_base + c0 + 1u < end) ? exp2f(s0_3 - m1) : 0.0f;
        const float p1_0 = (t_base + 8u + c0      < end) ? exp2f(s1_0 - m0) : 0.0f;
        const float p1_1 = (t_base + 8u + c0 + 1u < end) ? exp2f(s1_1 - m0) : 0.0f;
        const float p1_2 = (t_base + 8u + c0      < end) ? exp2f(s1_2 - m1) : 0.0f;
        const float p1_3 = (t_base + 8u + c0 + 1u < end) ? exp2f(s1_3 - m1) : 0.0f;

        float rsum0 = (p0_0 + p0_1) + (p1_0 + p1_1);
        float rsum1 = (p0_2 + p0_3) + (p1_2 + p1_3);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
        rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
        rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
        l0 = l0 * alpha0 + rsum0;
        l1 = l1 * alpha1 + rsum1;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= alpha0; o[i][1] *= alpha0;
            o[i][2] *= alpha1; o[i][3] *= alpha1;
        }

        // Pack P directly into m16n8k16 operand A registers!
        const uint32_t pa0 = pack_bf16x2_u32(p0_0, p0_1);
        const uint32_t pa1 = pack_bf16x2_u32(p0_2, p0_3);
        const uint32_t pa2 = pack_bf16x2_u32(p1_0, p1_1);
        const uint32_t pa3 = pack_bf16x2_u32(p1_2, p1_3);

        // Overwrite sm_kv[warp] with V tile [16][128 BF16]
        __syncwarp();
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const uint32_t rr = uint32_t(step * 2) + lr0;
            const __nv_bfloat16* p = my_ptrs[step];
            const uint4 vv = p ? __ldg(reinterpret_cast<const uint4*>(p + layer_stride_elems) + lc) : make_uint4(0u, 0u, 0u, 0u);
            sm_kv[warp][rr][lc4 + 0] = vv.x;
            sm_kv[warp][rr][lc4 + 1] = vv.y;
            sm_kv[warp][rr][lc4 + 2] = vv.z;
            sm_kv[warp][rr][lc4 + 3] = vv.w;
        }
        __syncwarp();

        // Accumulate O += P @ V across 16 tiles of 8 head dims (D=128)
        // Operand B col-major (k=16 tokens, n=8 dims): b0 = V[2*t4..2*t4+1, d0+g], b1 = V[8+2*t4..8+2*t4+1, d0+g]
        const uint32_t t_lo0 = 2u * t4;
        const uint32_t t_lo1 = t_lo0 + 1u;
        const uint32_t t_hi0 = t_lo0 + 8u;
        const uint32_t t_hi1 = t_lo1 + 8u;
        const __nv_bfloat16* sm_vb = reinterpret_cast<const __nv_bfloat16*>(&sm_kv[warp][0][0]);
        constexpr uint32_t kRowBf = 132u;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
            const uint32_t dcol = dt * 8u + g;
            const __nv_bfloat162 vb0 = make_bfloat162(sm_vb[t_lo0 * kRowBf + dcol], sm_vb[t_lo1 * kRowBf + dcol]);
            const __nv_bfloat162 vb1 = make_bfloat162(sm_vb[t_hi0 * kRowBf + dcol], sm_vb[t_hi1 * kRowBf + dcol]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
            mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                              pa0, pa1, pa2, pa3, b0, b1,
                              o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
        }
        __syncwarp();
    }

    // Store per-warp (m, l)
    if (t4 == 0u) {
        sm_m[warp][g]      = m0;
        sm_m[warp][g + 8u] = m1;
        sm_l[warp][g]      = l0;
        sm_l[warp][g + 8u] = l1;
    }
    __syncthreads();

    // Reuse sm_kv (16,896 B) as float sm_o[4][16][64] (16,384 B) in 2 halves (dt=0..7, dt=8..15)
    float* sm_o = reinterpret_cast<float*>(&sm_kv[0][0][0]);
    const __nv_bfloat16* g_src = gate + (size_t(row) * q_heads + qh_base) * 128u;
    OutT* o_dst = out + (size_t(row) * q_heads + qh_base) * 128u;
    const uint32_t dc = t4 * 2u;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t dt_base = uint32_t(half) * 8u;
        const uint32_t d_base = dt_base * 8u;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t dt = dt_base + j;
            const uint32_t col = j * 8u + dc;
            float* w_base = sm_o + warp * 1024u;
            w_base[g * 64u + col]           = o[dt][0];
            w_base[g * 64u + col + 1u]      = o[dt][1];
            w_base[(g + 8u) * 64u + col]    = o[dt][2];
            w_base[(g + 8u) * 64u + col + 1u] = o[dt][3];
        }
        __syncthreads();

        // 128 threads = 16 rows * 8 (8 floats? 16 rows * 64 floats = 1024 floats -> 8 floats/thread, 2 float4/thread!)
        // Wait: 16 rows * 16 float4 = 256 float4 / 128 threads = 2 float4/thread!
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx = tid + uint32_t(i) * 128u; // 0..255
            const uint32_t qr = idx >> 4;
            const uint32_t qc4 = idx & 15u; // 0..15 (float4 index in [0..64))
            const float gm = fmaxf(fmaxf(sm_m[0][qr], sm_m[1][qr]), fmaxf(sm_m[2][qr], sm_m[3][qr]));
            const float w0 = sm_l[0][qr] > 0.0f ? exp2f(sm_m[0][qr] - gm) : 0.0f;
            const float w1 = sm_l[1][qr] > 0.0f ? exp2f(sm_m[1][qr] - gm) : 0.0f;
            const float w2 = sm_l[2][qr] > 0.0f ? exp2f(sm_m[2][qr] - gm) : 0.0f;
            const float w3 = sm_l[3][qr] > 0.0f ? exp2f(sm_m[3][qr] - gm) : 0.0f;
            const float gl = w0 * sm_l[0][qr] + w1 * sm_l[1][qr] + w2 * sm_l[2][qr] + w3 * sm_l[3][qr];
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const float4 a0 = reinterpret_cast<const float4*>(sm_o + 0 * 1024u + qr * 64u)[qc4];
            const float4 a1 = reinterpret_cast<const float4*>(sm_o + 1 * 1024u + qr * 64u)[qc4];
            const float4 a2 = reinterpret_cast<const float4*>(sm_o + 2 * 1024u + qr * 64u)[qc4];
            const float4 a3 = reinterpret_cast<const float4*>(sm_o + 3 * 1024u + qr * 64u)[qc4];
            const uint2 rg = reinterpret_cast<const uint2*>(g_src + qr * 128u + d_base)[qc4];
            const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
            const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
            const float y0 = (w0 * a0.x + w1 * a1.x + w2 * a2.x + w3 * a3.x) * inv_l * (1.0f / (1.0f + __expf(-ga.x)));
            const float y1 = (w0 * a0.y + w1 * a1.y + w2 * a2.y + w3 * a3.y) * inv_l * (1.0f / (1.0f + __expf(-ga.y)));
            const float y2 = (w0 * a0.z + w1 * a1.z + w2 * a2.z + w3 * a3.z) * inv_l * (1.0f / (1.0f + __expf(-gb.x)));
            const float y3 = (w0 * a0.w + w1 * a1.w + w2 * a2.w + w3 * a3.w) * inv_l * (1.0f / (1.0f + __expf(-gb.y)));
            OutT* dst = o_dst + qr * 128u + d_base;
            if constexpr (sizeof(OutT) == 4) {
                reinterpret_cast<float4*>(dst)[qc4] = make_float4(y0, y1, y2, y3);
            } else {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
                reinterpret_cast<uint2*>(dst)[qc4] = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&b0),
                    *reinterpret_cast<const uint32_t*>(&b1));
            }
        }
        __syncthreads();
    }
}

template<class OutT = __nv_bfloat16>
__global__ __launch_bounds__(256, 4)
void swiglu_kernel(const __nv_bfloat16* __restrict__ gate,
                   const __nv_bfloat16* __restrict__ up,
                   OutT* __restrict__ out,
                   uint64_t total) {
    const uint64_t idx4 = (uint64_t(blockIdx.x) * 256ull + threadIdx.x) * 4ull;
    if (idx4 + 3ull < total) {
        const uint2 rg = *reinterpret_cast<const uint2*>(gate + idx4);
        const uint2 ru = *reinterpret_cast<const uint2*>(up + idx4);
        const float2 ga = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        const float2 gb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        const float2 ua = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 ub = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        const float y0 = (ga.x / (1.0f + __expf(-ga.x))) * ua.x;
        const float y1 = (ga.y / (1.0f + __expf(-ga.y))) * ua.y;
        const float y2 = (gb.x / (1.0f + __expf(-gb.x))) * ub.x;
        const float y3 = (gb.y / (1.0f + __expf(-gb.y))) * ub.y;
        if constexpr (sizeof(OutT) == 4) {
            *reinterpret_cast<float4*>(out + idx4) = make_float4(y0, y1, y2, y3);
        } else {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(y0, y1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(y2, y3);
            *reinterpret_cast<uint2*>(out + idx4) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1));
        }
        return;
    }
    for (uint64_t i = idx4; i < total; ++i) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        glimmer_store(out + i, (g / (1.0f + __expf(-g))) * u);
    }
}
} // namespace fitq_kernels

#endif // __CUDACC__

// Compact arbitrary non-contiguous accepted tree KV rows for one slot in
// strictly ascending destination order. Each 8-thread group owns one
// (layer, kv_head) across all moves in program order so overlapping paths
// like [0, 1, 4, 9, 13] -> [0, 1, 2, 3, 4] have zero read-after-write hazards.
template<bool Rht>
__global__ __launch_bounds__(256, 4)
void compact_tree_kv_kernel(
    __nv_bfloat16* __restrict__ kv_base,
    const int32_t* __restrict__ page_tables,
    uint32_t slot,
    uint32_t base_pos,
    uint64_t src_nibbles,
    uint64_t dst_nibbles,
    uint32_t move_count,
    uint32_t num_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t is_sliding,
    uint32_t window_or_pages,
    uint64_t layer_stride_elems,
    uint64_t slot_or_page_stride_elems) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = tid & 7u;
    const uint32_t item = tid >> 3;
    const uint32_t total = num_layers * kv_heads;
    if (item >= total) return;
    const uint32_t head = item % kv_heads;
    const uint32_t layer = item / kv_heads;
    __nv_bfloat16* layer_kv = kv_base + size_t(layer) * 2ull * layer_stride_elems;
    for (uint32_t i = 0; i < move_count; ++i) {
        const uint32_t s_pos = base_pos + uint32_t((src_nibbles >> (i * 4u)) & 0xfu);
        const uint32_t d_pos = base_pos + uint32_t((dst_nibbles >> (i * 4u)) & 0xfu);
        if constexpr (Rht) {
            const auto sa = target_address(slot, s_pos, head, kv_heads, window_or_pages,
                                           slot_or_page_stride_elems, is_sliding ? nullptr : page_tables);
            const auto da = target_address(slot, d_pos, head, kv_heads, window_or_pages,
                                           slot_or_page_stride_elems, is_sliding ? nullptr : page_tables);
            const auto* sk = reinterpret_cast<const TargetPage*>(layer_kv + sa.offset);
            auto* dk = reinterpret_cast<TargetPage*>(layer_kv + da.offset);
            const auto* sv = reinterpret_cast<const TargetPage*>(layer_kv + layer_stride_elems + sa.offset);
            auto* dv = reinterpret_cast<TargetPage*>(layer_kv + layer_stride_elems + da.offset);
            reinterpret_cast<int4*>(dk->data[da.row])[lane] = reinterpret_cast<const int4*>(sk->data[sa.row])[lane];
            reinterpret_cast<int4*>(dv->data[da.row])[lane] = reinterpret_cast<const int4*>(sv->data[sa.row])[lane];
            if (lane == 0u) {
                dk->scale[da.row] = sk->scale[sa.row];
                dv->scale[da.row] = sv->scale[sa.row];
            }
        } else {
            auto ptrs = [&](uint32_t p, __nv_bfloat16*& kp, __nv_bfloat16*& vp) {
                if (is_sliding) {
                    __nv_bfloat16* base = layer_kv + size_t(slot) * slot_or_page_stride_elems;
                    const size_t off = (size_t(p % window_or_pages) * kv_heads + head) * head_dim;
                    kp = base + off; vp = base + layer_stride_elems + off;
                } else {
                    const int32_t phys = page_tables[size_t(slot) * window_or_pages + (p >> 6)];
                    __nv_bfloat16* base = layer_kv + size_t(phys) * slot_or_page_stride_elems;
                    const size_t off = (size_t(p & 63u) * kv_heads + head) * head_dim;
                    kp = base + off; vp = base + layer_stride_elems + off;
                }
            };
            __nv_bfloat16 *sk, *sv, *dk, *dv;
            ptrs(s_pos, sk, sv);
            ptrs(d_pos, dk, dv);
            reinterpret_cast<int4*>(dk)[lane]     = reinterpret_cast<const int4*>(sk)[lane];
            reinterpret_cast<int4*>(dk)[lane + 8] = reinterpret_cast<const int4*>(sk)[lane + 8];
            reinterpret_cast<int4*>(dv)[lane]     = reinterpret_cast<const int4*>(sv)[lane];
            reinterpret_cast<int4*>(dv)[lane + 8] = reinterpret_cast<const int4*>(sv)[lane + 8];
        }
    }
}

} // namespace hdlab::glimmer15
