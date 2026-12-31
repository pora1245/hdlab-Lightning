// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_device.cuh"

#ifdef __CUDACC__
namespace hdlab::fitq20::gpu {

__device__ __forceinline__ float4 rht_add4(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                       __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}
__device__ __forceinline__ float4 rht_sub4(float4 a, float4 b) {
    return make_float4(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y),
                       __fsub_rn(a.z, b.z), __fsub_rn(a.w, b.w));
}
__device__ __forceinline__ float4 rht_mul4(float4 a, float s) {
    return make_float4(__fmul_rn(a.x, s), __fmul_rn(a.y, s),
                       __fmul_rn(a.z, s), __fmul_rn(a.w, s));
}

// Normalized Sylvester FWHT on 4 consecutive elements inside a lane + warp shuffles up to block=128.
// Exact for any power-of-2 rot in {1, 2, 4, 8, 16, 32, 64, 128}.
__device__ __forceinline__ void warp_fwht_128(float4& v, uint32_t lane, uint32_t rot) {
    if (rot <= 1u) return;
    // Stage 1: stride 1 within float4
    {
        const float x0 = __fadd_rn(v.x, v.y), x1 = __fsub_rn(v.x, v.y);
        const float x2 = __fadd_rn(v.z, v.w), x3 = __fsub_rn(v.z, v.w);
        v = make_float4(x0, x1, x2, x3);
    }
    if (rot >= 4u) {
        // Stage 2: stride 2 within float4
        const float x0 = __fadd_rn(v.x, v.z), x1 = __fadd_rn(v.y, v.w);
        const float x2 = __fsub_rn(v.x, v.z), x3 = __fsub_rn(v.y, v.w);
        v = make_float4(x0, x1, x2, x3);
    }
    // Stages 3..7: stride 4, 8, 16, 32, 64 across warp lanes (1, 2, 4, 8, 16)
    #pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        if (rot >= (d << 3)) {
            float4 other;
            other.x = __shfl_xor_sync(0xffffffffu, v.x, static_cast<int>(d));
            other.y = __shfl_xor_sync(0xffffffffu, v.y, static_cast<int>(d));
            other.z = __shfl_xor_sync(0xffffffffu, v.z, static_cast<int>(d));
            other.w = __shfl_xor_sync(0xffffffffu, v.w, static_cast<int>(d));
            v = (lane & d) ? rht_sub4(other, v) : rht_add4(v, other);
        }
    }
    const float inv = rsqrtf(static_cast<float>(rot));
    v = rht_mul4(v, inv);
}

// Quantize 4 elements with exact IEEE round-to-nearest-even (FORMAT.md section 4)
// and pack into 4 signed int8 bytes while accumulating int32 sum_a.
__device__ __forceinline__ uint32_t pack_a8_4(float4 v, float s_inv, int32_t& sum_a) {
    const int q0 = max(-127, min(127, __float2int_rn(__fmul_rn(v.x, s_inv))));
    const int q1 = max(-127, min(127, __float2int_rn(__fmul_rn(v.y, s_inv))));
    const int q2 = max(-127, min(127, __float2int_rn(__fmul_rn(v.z, s_inv))));
    const int q3 = max(-127, min(127, __float2int_rn(__fmul_rn(v.w, s_inv))));
    sum_a += q0 + q1 + q2 + q3;
    return (static_cast<uint32_t>(q0 & 0xFF)) |
           (static_cast<uint32_t>(q1 & 0xFF) << 8) |
           (static_cast<uint32_t>(q2 & 0xFF) << 16) |
           (static_cast<uint32_t>(q3 & 0xFF) << 24);
}

__device__ __forceinline__ float4 load_signed_input4(MatrixView input, uint32_t row,
                                                     uint32_t col4, const uint32_t* sign_in) {
    const uint8_t* rptr = static_cast<const uint8_t*>(input.data) +
                          static_cast<size_t>(row) * input.stride_bytes;
    float4 v;
    if (input.dtype == Dtype::Bf16) {
        const uint2 raw = reinterpret_cast<const uint2*>(rptr)[col4];
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        v = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        v = reinterpret_cast<const float4*>(rptr)[col4];
    }
    if (sign_in) {
        const uint32_t base = col4 << 2;
        const uint32_t word = sign_in[base >> 5];
        const uint32_t s = (word >> (base & 31u)) & 0xFu;
        v.x = __uint_as_float(__float_as_uint(v.x) ^ ((s & 1u) << 31));
        v.y = __uint_as_float(__float_as_uint(v.y) ^ (((s >> 1) & 1u) << 31));
        v.z = __uint_as_float(__float_as_uint(v.z) ^ (((s >> 2) & 1u) << 31));
        v.w = __uint_as_float(__float_as_uint(v.w) ^ (((s >> 3) & 1u) << 31));
    }
    return v;
}


__device__ __forceinline__ float swiglu_bf16(float gate, float value, float limit) {
    if (limit > 0.f) {
        gate = fminf(gate, limit);
        value = fminf(fmaxf(value, -limit), limit);
    }
    float v = __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, __expf(-gate))), value);
    return __bfloat162float(__float2bfloat16_rn(v));
}

} // namespace hdlab::fitq20::gpu
#endif // __CUDACC__
