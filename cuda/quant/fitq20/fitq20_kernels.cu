// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_linear.cuh"
#include <cstdlib>
#include <bit>
#include "quant/fitq20/fitq_rht_block.cuh"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#ifdef HDLAB_ENABLE_FITQ20_MOE
#include "quant/fitq20/fitq20_prefill.cuh"
#include "quant/fitq20/fitq20_grouped_prefill.cuh"
#include "quant/fitq20/fitq20_expert_prefill.cuh"
#include "quant/fitq20/fitq20_moe.cuh"
#include "quant/fitq20/fitq_decode_plan.hpp"
#include "quant/fitq20/fitq20_reuse_types.cuh"
#endif

namespace hdlab::fitq20 {
#ifdef HDLAB_ENABLE_FITQ20_MOE
static thread_local DecodePolicy decode_policy{};
DecodePolicy& decode_state() { return decode_policy; }
#endif
namespace gpu {

#ifdef HDLAB_ENABLE_FITQ20_MOE
// FP32 projection storage may be a full global row or just one shared tile.
// Round both inputs before signing/clamping, exactly as at the old BF16 boundary.
struct RoutedInput {
    const float *gate, *up;
    const Fitq20ExpertSlot* expert;
    unsigned first;
};

template<bool SwiGLU>
__device__ __forceinline__ float4 load_epilogue4(RoutedInput input, uint32_t, uint32_t col4,
                                                 const uint32_t* signs, const __nv_bfloat16*, float limit) {
    static_assert(SwiGLU);
    const float4 g = reinterpret_cast<const float4*>(input.gate)[col4];
    const float4 u = reinterpret_cast<const float4*>(input.up)[col4];
    const unsigned base = input.first + col4 * 4;
    auto activate = [&](float gate, float up, unsigned j) {
        const bool live = active_column(*input.expert, j);
        gate = __bfloat162float(__float2bfloat16_rn(live ? gate : 0.f));
        up = __bfloat162float(__float2bfloat16_rn(live ? up : 0.f));
        return swiglu_bf16(gate, apply_sign_bit(up, signs, j), limit);
    };
    return make_float4(activate(g.x, u.x, base), activate(g.y, u.y, base + 1),
                       activate(g.z, u.z, base + 2), activate(g.w, u.w, base + 3));
}
#endif

// Share the RHT and Block-A8 reductions with ordinary input quantization.
// Compile out the activation entirely for the original linear path.
template<bool SwiGLU>
__device__ __forceinline__ float4 load_epilogue4(MatrixView input, uint32_t row, uint32_t col4,
                                                 const uint32_t* signs, const __nv_bfloat16* up,
                                                 float limit) {
    if constexpr (!SwiGLU) return load_signed_input4(input, row, col4, signs);
    float4 g = load_signed_input4(input, row, col4, nullptr);
    input.data = const_cast<__nv_bfloat16*>(up);
    float4 u = load_signed_input4(input, row, col4, signs);
    // Applying the sign to up commutes with the symmetric clamp.
    auto activate = [limit](float gate, float value) { return swiglu_bf16(gate, value, limit); };
    return make_float4(activate(g.x, u.x), activate(g.y, u.y), activate(g.z, u.z), activate(g.w, u.w));
}

// Fast 1-CTA-per-row RHT + Block-128 A8 kernel for rot_in <= 128 and b_a8 == 128.
// Zero SMEM for RHT, exact per-128-block amax/scale/sum_a, computes exact row weighted_sum.
template<bool SwiGLU, class Input>
__device__ __forceinline__ void rht_a8_fast128_row(uint32_t row, Input input, const uint32_t* __restrict__ sign_in,
                           uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up, float limit) {
    if (row >= out.rows) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = out.num_blocks; // K / 128
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * out.cols);
    float* sc_row = out.scales + static_cast<size_t>(row) * n_blocks;

    float local_wsum = 0.0f;
    for (uint32_t b = warp; b < n_blocks; b += 8u) {
        const uint32_t col4 = b * 32u + lane;
        float4 v = load_epilogue4<SwiGLU>(input, row, col4, sign_in, up, limit);
        const float term = quantize_rht128(v, lane, rot_in, xq_u32 + col4, sc_row + b);
        if (lane == 0u) local_wsum = __fadd_rn(local_wsum, term);
    }
    __shared__ float warp_wsum[8];
    if (lane == 0u) warp_wsum[warp] = local_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

template<bool SwiGLU = false>
__global__ __launch_bounds__(256, 4)
void rht_a8_fast128_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                           uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up = nullptr, float limit = 0.f) {
    rht_a8_fast128_row<SwiGLU>(blockIdx.x, input, sign_in, rot_in, out, up, limit);
}

// General RHT + Block-A8 kernel supporting arbitrary rot_in (up to 8192) and arbitrary b_a8 (>= 16, power of 2).
// Dynamic SMEM: max(rot_in, b_a8) * sizeof(float) (<= 32 KiB for chunk <= 8192).
// Fast in-register 512-pt FWHT + Block-128 A8 quantization (rot_in==512, b_a8==128, cols%512==0).
// Each of 8 warps processes independent 512-elem chunks in 4 float4 registers -> 0 SMEM butterflies!
// 1-warp/CTA multi-CTA 512-pt FWHT + Block-128 A8 for small batches (rows < 28): 0 barriers, spreads across all SMs!
__global__ __launch_bounds__(32, 8)
void rht_a8_512_multicta_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                                RhtA8Rows out, float* __restrict__ chunk_wsum) {
    const uint32_t c = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t n_chunks512 = input.columns >> 9;
    if (row >= input.rows || c >= n_chunks512) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t b4 = c * 128u + lane;
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * input.columns);
    float* sc_row = out.scales + size_t(row) * out.num_blocks;
    const float inv = rsqrtf(512.0f);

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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        return v;
    };

    float4 v0 = warp_fwht128(load_signed_input4(input, row, b4 +  0u, sign_in));
    float4 v1 = warp_fwht128(load_signed_input4(input, row, b4 + 32u, sign_in));
    float4 v2 = warp_fwht128(load_signed_input4(input, row, b4 + 64u, sign_in));
    float4 v3 = warp_fwht128(load_signed_input4(input, row, b4 + 96u, sign_in));
    { float4 a = rht_add4(v0, v1), b = rht_sub4(v0, v1); v0 = a; v1 = b; }
    { float4 a = rht_add4(v2, v3), b = rht_sub4(v2, v3); v2 = a; v3 = b; }
    { float4 a = rht_add4(v0, v2), b = rht_sub4(v0, v2); v0 = a; v2 = b; }
    { float4 a = rht_add4(v1, v3), b = rht_sub4(v1, v3); v1 = a; v3 = b; }

    float wsum = 0.0f;
    auto emit = [&](float4 v, uint32_t sub) {
        v = rht_mul4(v, inv);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[b4 + sub * 32u] = pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[c * 4u + sub] = scale;
            wsum = __fadd_rn(wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    };
    emit(v0, 0u); emit(v1, 1u); emit(v2, 2u); emit(v3, 3u);
    if (lane == 0u) chunk_wsum[size_t(row) * n_chunks512 + c] = wsum;
}

__global__ __launch_bounds__(256, 2)
void rht_a8_512_kernel(MatrixView input, const uint32_t* __restrict__ sign_in, RhtA8Rows out) {
    __shared__ float warp_red[8];
    const uint32_t row = blockIdx.x;
    if (row >= input.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks512 = input.columns >> 9;
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * input.columns);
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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        return v;
    };

    for (uint32_t c = warp; c < n_chunks512; c += 8u) {
        const uint32_t b4 = c * 128u + lane;
        float4 v0 = warp_fwht128(load_signed_input4(input, row, b4 +  0u, sign_in));
        float4 v1 = warp_fwht128(load_signed_input4(input, row, b4 + 32u, sign_in));
        float4 v2 = warp_fwht128(load_signed_input4(input, row, b4 + 64u, sign_in));
        float4 v3 = warp_fwht128(load_signed_input4(input, row, b4 + 96u, sign_in));
        { float4 a = rht_add4(v0, v1), b = rht_sub4(v0, v1); v0 = a; v1 = b; }
        { float4 a = rht_add4(v2, v3), b = rht_sub4(v2, v3); v2 = a; v3 = b; }
        { float4 a = rht_add4(v0, v2), b = rht_sub4(v0, v2); v0 = a; v2 = b; }
        { float4 a = rht_add4(v1, v3), b = rht_sub4(v1, v3); v1 = a; v3 = b; }
        auto emit = [&](float4 v, uint32_t sub) {
            v = rht_mul4(v, inv);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 1e-8f);
            const float s_inv = __fdiv_rn(127.0f, amax);
            const float scale = __fdiv_rn(amax, 127.0f);
            int32_t sum_a = 0;
            xq_u32[b4 + sub * 32u] = pack_a8_4(v, s_inv, sum_a);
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
    if (lane == 0u) warp_red[warp] = row_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

// Fast in-register 4096-pt FWHT + Block-128 A8 quantization (o_proj: K==4096, rot_in==4096, b_a8==128).
// Each of 8 warps holds 4 float4s (512 floats) in registers -> 512-pt FWHT in registers,
// then ONLY 3 inter-warp exchanges in SMEM (instead of 12 SMEM butterfly passes)!
__global__ __launch_bounds__(256, 2)
void rht_a8_4096_kernel(MatrixView input, const uint32_t* __restrict__ sign_in, RhtA8Rows out) {
    __shared__ alignas(16) float4 exch[4][256];
    __shared__ float warp_red[8];
    const uint32_t row = blockIdx.x;
    if (row >= input.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        return v;
    };

    const uint32_t base4 = warp * 128u + lane;
    float4 v0 = warp_fwht128(load_signed_input4(input, row, base4 +  0u, sign_in));
    float4 v1 = warp_fwht128(load_signed_input4(input, row, base4 + 32u, sign_in));
    float4 v2 = warp_fwht128(load_signed_input4(input, row, base4 + 64u, sign_in));
    float4 v3 = warp_fwht128(load_signed_input4(input, row, base4 + 96u, sign_in));

    // In-register butterflies for strides 128 and 256 -> exact 512-pt FWHT per warp!
    { float4 a = rht_add4(v0, v1), b = rht_sub4(v0, v1); v0 = a; v1 = b; }
    { float4 a = rht_add4(v2, v3), b = rht_sub4(v2, v3); v2 = a; v3 = b; }
    { float4 a = rht_add4(v0, v2), b = rht_sub4(v0, v2); v0 = a; v2 = b; }
    { float4 a = rht_add4(v1, v3), b = rht_sub4(v1, v3); v1 = a; v3 = b; }

    // Inter-warp exchange for strides 512 (D=1), 1024 (D=2), 2048 (D=4): 4x fewer barriers (6 total)!
    #pragma unroll
    for (uint32_t dw = 1u; dw <= 4u; dw <<= 1) {
        exch[0][tid] = v0;
        exch[1][tid] = v1;
        exch[2][tid] = v2;
        exch[3][tid] = v3;
        __syncthreads();
        const uint32_t peer = tid ^ (dw << 5);
        const float4 p0 = exch[0][peer], p1 = exch[1][peer], p2 = exch[2][peer], p3 = exch[3][peer];
        const bool hi = (warp & dw) != 0u;
        v0 = hi ? rht_sub4(p0, v0) : rht_add4(v0, p0);
        v1 = hi ? rht_sub4(p1, v1) : rht_add4(v1, p1);
        v2 = hi ? rht_sub4(p2, v2) : rht_add4(v2, p2);
        v3 = hi ? rht_sub4(p3, v3) : rht_add4(v3, p3);
        if (dw < 4u) __syncthreads();
    }

    constexpr float inv = 1.0f / 64.0f; // 1 / sqrt(4096) exact!
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + size_t(row) * 4096u);
    float* sc_row = out.scales + size_t(row) * 32u;
    float row_wsum = 0.0f;

    auto emit_blk = [&](float4 v, uint32_t sub) {
        v = rht_mul4(v, inv);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[base4 + sub * 32u] = pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[warp * 4u + sub] = scale;
            row_wsum = __fadd_rn(row_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    };
    emit_blk(v0, 0u);
    emit_blk(v1, 1u);
    emit_blk(v2, 2u);
    emit_blk(v3, 3u);

    if (lane == 0u) warp_red[warp] = row_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

template<bool SwiGLU, class Input>
__device__ __forceinline__ void rht_a8_wide_row(uint32_t row, Input input, const uint32_t* __restrict__ sign_in,
                        uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up, float limit) {
    extern __shared__ float smem[];
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t b_a8 = out.b_a8;
    const uint32_t chunk = (rot_in > b_a8) ? rot_in : b_a8;
    const uint32_t chunk4 = chunk >> 2;
    auto* sm4 = reinterpret_cast<float4*>(smem);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * K);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;

    __shared__ float warp_red[8];
    __shared__ float block_amax;
    float row_wsum = 0.0f;
    const uint32_t padded4 = (chunk4 + 31u) & ~31u;

    for (uint32_t base = 0u; base < K; base += chunk) {
        const uint32_t base4 = base >> 2;
        if (rot_in <= 128u) {
            for (uint32_t i4 = tid; i4 < padded4; i4 += 256u) {
                float4 v = (i4 < chunk4) ? load_epilogue4<SwiGLU>(input, row, base4 + i4, sign_in, up, limit)
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                warp_fwht_128(v, lane, rot_in);
                if (i4 < chunk4) sm4[i4] = v;
            }
            __syncthreads();
        } else {
            for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
                float4 v = load_epilogue4<SwiGLU>(input, row, base4 + i4, sign_in, up, limit);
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
                    v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
                }
                sm4[i4] = v;
            }
            __syncthreads();
            const uint32_t rot4 = rot_in >> 2;
            for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
                const uint32_t pairs = chunk4 >> 1;
                for (uint32_t p = tid; p < pairs; p += 256u) {
                    const uint32_t blk = p / h4;
                    const uint32_t off = p % h4;
                    const uint32_t si = blk * (h4 << 1) + off;
                    const float4 a = sm4[si];
                    const float4 b = sm4[si + h4];
                    sm4[si] = rht_add4(a, b);
                    sm4[si + h4] = rht_sub4(a, b);
                }
                __syncthreads();
            }
            const float inv = rsqrtf(static_cast<float>(rot_in));
            for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
                sm4[i4] = rht_mul4(sm4[i4], inv);
            }
            __syncthreads();
        }

        // Quantize chunk into b_a8 blocks
        const uint32_t nb_chunk = chunk / b_a8;
        const uint32_t b0 = base / b_a8;
        if (b_a8 <= 128u) {
            const uint32_t b4 = b_a8 >> 2; // 4, 8, 16, or 32
            for (uint32_t bi = warp; bi < nb_chunk; bi += 8u) {
                float4 v = (lane < b4) ? sm4[bi * b4 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float amax = (lane < b4) ? fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                amax = fmaxf(amax, 1e-8f);
                const float s_inv = __fdiv_rn(127.0f, amax);
                const float scale = __fdiv_rn(amax, 127.0f);
                int32_t sum_a = 0;
                if (lane < b4) {
                    xq_u32[base4 + bi * b4 + lane] = pack_a8_4(v, s_inv, sum_a);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
                if (lane == 0u) {
                    sc_row[b0 + bi] = scale;
                    row_wsum = __fadd_rn(row_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
                }
            }
            __syncthreads();
        } else {
            // b_a8 > 128: full CTA cooperates per block
            const uint32_t b4 = b_a8 >> 2;
            for (uint32_t bi = 0u; bi < nb_chunk; ++bi) {
                float local_max = 0.0f;
                for (uint32_t i4 = tid; i4 < b4; i4 += 256u) {
                    const float4 v = sm4[bi * b4 + i4];
                    local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
                if (lane == 0u) warp_red[warp] = local_max;
                __syncthreads();
                float amax = 0.0f;
                if (warp == 0u) {
                    amax = (lane < 8u) ? warp_red[lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1)
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                    if (lane == 0u) block_amax = fmaxf(amax, 1e-8f);
                }
                __syncthreads();
                amax = block_amax;
                const float s_inv = __fdiv_rn(127.0f, amax);
                const float scale = __fdiv_rn(amax, 127.0f);
                int32_t local_sum = 0;
                for (uint32_t i4 = tid; i4 < b4; i4 += 256u) {
                    const float4 v = sm4[bi * b4 + i4];
                    xq_u32[base4 + bi * b4 + i4] = pack_a8_4(v, s_inv, local_sum);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
                if (lane == 0u) warp_red[warp] = __int2float_rn(local_sum);
                __syncthreads();
                if (warp == 0u) {
                    float ssum = (lane < 8u) ? warp_red[lane] : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1)
                        ssum = __fadd_rn(ssum, __shfl_xor_sync(0xffffffffu, ssum, off));
                    if (lane == 0u) {
                        sc_row[b0 + bi] = scale;
                        row_wsum = __fadd_rn(row_wsum, __fmul_rn(scale, ssum));
                    }
                }
                __syncthreads();
            }
        }
    }

    if (b_a8 <= 128u) {
        if (lane == 0u) warp_red[warp] = row_wsum;
        __syncthreads();
        if (warp == 0u) {
            float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
            if (lane == 0u) out.weighted_sum[row] = acc;
        }
    } else if (tid == 0u) {
        out.weighted_sum[row] = row_wsum;
    }
}

template<bool SwiGLU = false>
__global__ __launch_bounds__(256, 2)
void rht_a8_wide_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                        uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up = nullptr, float limit = 0.f) {
    rht_a8_wide_row<SwiGLU>(blockIdx.x, input, sign_in, rot_in, out, up, limit);
}


// Exact whole-token A8 kernel (b_a8 == K, arbitrary K % 16 == 0, any power-of-2 rot_in <= 8192).
// Dynamic SMEM: (rot_in > 128) ? rot_in * sizeof(float) : 0.
template<bool SwiGLU, class Input>
__device__ __forceinline__ void rht_a8_whole_token_row(uint32_t row, Input input, const uint32_t* __restrict__ sign_in,
                               uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up, float limit) {
    extern __shared__ float smem[];
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t K4 = K >> 2;
    auto* sm4 = reinterpret_cast<float4*>(smem);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * K);

    __shared__ float warp_red[8];
    __shared__ float block_amax;

    const auto fwht_chunk_smem = [&](uint32_t base4, uint32_t rot4) {
        for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
            float4 v = load_epilogue4<SwiGLU>(input, row, base4 + i4, sign_in, up, limit);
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
                v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
            }
            sm4[i4] = v;
        }
        __syncthreads();
        for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
            const uint32_t pairs = rot4 >> 1;
            for (uint32_t p = tid; p < pairs; p += 256u) {
                const uint32_t blk = p / h4;
                const uint32_t off = p % h4;
                const uint32_t si = blk * (h4 << 1) + off;
                const float4 a = sm4[si];
                const float4 b = sm4[si + h4];
                sm4[si] = rht_add4(a, b);
                sm4[si + h4] = rht_sub4(a, b);
            }
            __syncthreads();
        }
        const float inv = rsqrtf(static_cast<float>(rot_in));
        for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
            sm4[i4] = rht_mul4(sm4[i4], inv);
        }
        __syncthreads();
    };

    // Pass 1: find global row amax across all K elements
    float local_max = 0.0f;
    if (rot_in <= 128u) {
        const uint32_t padded4 = (K4 + 31u) & ~31u;
        for (uint32_t i4 = tid; i4 < padded4; i4 += 256u) {
            float4 v = (i4 < K4) ? load_epilogue4<SwiGLU>(input, row, i4, sign_in, up, limit)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            warp_fwht_128(v, lane, rot_in);
            if (i4 < K4) {
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                                   fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    } else {
        const uint32_t rot4 = rot_in >> 2;
        for (uint32_t base4 = 0u; base4 < K4; base4 += rot4) {
            fwht_chunk_smem(base4, rot4);
            for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
                const float4 v = sm4[i4];
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)),
                                                   fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    if (lane == 0u) warp_red[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0u) block_amax = fmaxf(m, 1e-8f);
    }
    __syncthreads();
    const float amax = block_amax;
    const float s_inv = __fdiv_rn(127.0f, amax);
    const float scale = __fdiv_rn(amax, 127.0f);

    // Pass 2: quantize all K elements using the exact single row scale
    int32_t local_sum = 0;
    if (rot_in <= 128u) {
        const uint32_t padded4 = (K4 + 31u) & ~31u;
        for (uint32_t i4 = tid; i4 < padded4; i4 += 256u) {
            float4 v = (i4 < K4) ? load_epilogue4<SwiGLU>(input, row, i4, sign_in, up, limit)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            warp_fwht_128(v, lane, rot_in);
            if (i4 < K4) {
                xq_u32[i4] = pack_a8_4(v, s_inv, local_sum);
            }
        }
    } else {
        const uint32_t rot4 = rot_in >> 2;
        for (uint32_t base4 = 0u; base4 < K4; base4 += rot4) {
            fwht_chunk_smem(base4, rot4);
            for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
                xq_u32[base4 + i4] = pack_a8_4(sm4[i4], s_inv, local_sum);
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    if (lane == 0u) warp_red[warp] = __int2float_rn(local_sum);
    __syncthreads();
    if (warp == 0u) {
        float ssum = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            ssum = __fadd_rn(ssum, __shfl_xor_sync(0xffffffffu, ssum, off));
        if (lane == 0u) {
            out.scales[row] = scale;
            out.weighted_sum[row] = __fmul_rn(scale, ssum);
        }
    }
}

template<bool SwiGLU = false>
__global__ __launch_bounds__(256, 2)
void rht_a8_whole_token_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                               uint32_t rot_in, RhtA8Rows out, const __nv_bfloat16* up = nullptr, float limit = 0.f) {
    rht_a8_whole_token_row<SwiGLU>(blockIdx.x, input, sign_in, rot_in, out, up, limit);
}

// Fused SwiGLU(gate, up) + RHT (rot_in <= 128) + Block-128 A8 quantization.
__global__ __launch_bounds__(256, 4)
void fused_swiglu_rht_a8_fast128_kernel(const __nv_bfloat16* __restrict__ gate,
                                        const __nv_bfloat16* __restrict__ up,
                                        const uint32_t* __restrict__ sign_in,
                                        uint32_t rot_in, RhtA8Rows out) {
    const uint32_t row = blockIdx.x;
    if (row >= out.rows) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = out.num_blocks;
    const size_t row_off = static_cast<size_t>(row) * out.cols;
    const auto* g_u2 = reinterpret_cast<const uint2*>(gate + row_off);
    const auto* u_u2 = reinterpret_cast<const uint2*>(up + row_off);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + row_off);
    float* sc_row = out.scales + static_cast<size_t>(row) * n_blocks;

    auto silu = [](float x) -> float {
        return __fdiv_rn(x, __fadd_rn(1.0f, __expf(-x)));
    };

    float local_wsum = 0.0f;
    for (uint32_t b = warp; b < n_blocks; b += 8u) {
        const uint32_t col4 = b * 32u + lane;
        const uint2 rg = g_u2[col4];
        const uint2 ru = u_u2[col4];
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
        float4 v = make_float4(__fmul_rn(silu(g0.x), u0.x), __fmul_rn(silu(g0.y), u0.y),
                               __fmul_rn(silu(g1.x), u1.x), __fmul_rn(silu(g1.y), u1.y));
        if (sign_in) {
            const uint32_t base = col4 << 2;
            const uint32_t word = sign_in[base >> 5];
            const uint32_t s = (word >> (base & 31u)) & 0xFu;
            v.x = __uint_as_float(__float_as_uint(v.x) ^ ((s & 1u) << 31));
            v.y = __uint_as_float(__float_as_uint(v.y) ^ (((s >> 1) & 1u) << 31));
            v.z = __uint_as_float(__float_as_uint(v.z) ^ (((s >> 2) & 1u) << 31));
            v.w = __uint_as_float(__float_as_uint(v.w) ^ (((s >> 3) & 1u) << 31));
        }
        warp_fwht_128(v, lane, rot_in);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[col4] = pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[b] = scale;
            local_wsum = __fadd_rn(local_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    }
    __shared__ float warp_wsum[8];
    if (lane == 0u) warp_wsum[warp] = local_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

// Deterministic left-to-right reduction of per-chunk weighted_sum values (zero atomics).
__global__ __launch_bounds__(32, 8)
void reduce_chunk_wsum_kernel(const float* __restrict__ chunk_wsum, uint32_t n_chunks,
                              float* __restrict__ out_wsum) {
    const uint32_t row = blockIdx.x;
    if (threadIdx.x == 0u) {
        const float* src = chunk_wsum + static_cast<size_t>(row) * n_chunks;
        float acc = 0.0f;
        for (uint32_t i = 0u; i < n_chunks; ++i) {
            acc = __fadd_rn(acc, src[i]);
        }
        out_wsum[row] = acc;
    }
}

// Multi-CTA wide RHT + Block-A8 kernel: grid = (K / chunk, rows), chunk = max(rot_in, b_a8) <= 8192.
// Parallelizes across K-chunks for small M (e.g. M=1..64 decode/verify) with 100% deterministic wsum.
__global__ __launch_bounds__(256, 2)
void rht_a8_wide_multicta_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                                 uint32_t rot_in, RhtA8Rows out,
                                 float* __restrict__ chunk_wsum) {
    extern __shared__ float smem[];
    const uint32_t chunk_idx = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t b_a8 = out.b_a8;
    const uint32_t chunk = (rot_in > b_a8) ? rot_in : b_a8;
    const uint32_t base = chunk_idx * chunk;
    const uint32_t base4 = base >> 2;
    const uint32_t chunk4 = chunk >> 2;
    auto* sm4 = reinterpret_cast<float4*>(smem);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * K);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;

    __shared__ float warp_red[8];
    __shared__ float block_amax;
    const uint32_t padded4 = (chunk4 + 31u) & ~31u;

    if (rot_in <= 128u) {
        for (uint32_t i4 = tid; i4 < padded4; i4 += 256u) {
            float4 v = (i4 < chunk4) ? load_signed_input4(input, row, base4 + i4, sign_in)
                                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            warp_fwht_128(v, lane, rot_in);
            if (i4 < chunk4) sm4[i4] = v;
        }
        __syncthreads();
    } else {
        for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
            float4 v = load_signed_input4(input, row, base4 + i4, sign_in);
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
                v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
            }
            sm4[i4] = v;
        }
        __syncthreads();
        const uint32_t rot4 = rot_in >> 2;
        for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
            const uint32_t pairs = chunk4 >> 1;
            for (uint32_t p = tid; p < pairs; p += 256u) {
                const uint32_t blk = p / h4;
                const uint32_t off = p % h4;
                const uint32_t si = blk * (h4 << 1) + off;
                const float4 a = sm4[si];
                const float4 b = sm4[si + h4];
                sm4[si] = rht_add4(a, b);
                sm4[si + h4] = rht_sub4(a, b);
            }
            __syncthreads();
        }
        const float inv = rsqrtf(static_cast<float>(rot_in));
        for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
            sm4[i4] = rht_mul4(sm4[i4], inv);
        }
        __syncthreads();
    }

    const uint32_t nb_chunk = chunk / b_a8;
    const uint32_t b0 = base / b_a8;
    float local_wsum = 0.0f;
    if (b_a8 <= 128u) {
        const uint32_t b4 = b_a8 >> 2;
        for (uint32_t bi = warp; bi < nb_chunk; bi += 8u) {
            float4 v = (lane < b4) ? sm4[bi * b4 + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float amax = (lane < b4) ? fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))) : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 1e-8f);
            const float s_inv = __fdiv_rn(127.0f, amax);
            const float scale = __fdiv_rn(amax, 127.0f);
            int32_t sum_a = 0;
            if (lane < b4) {
                xq_u32[base4 + bi * b4 + lane] = pack_a8_4(v, s_inv, sum_a);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
            if (lane == 0u) {
                sc_row[b0 + bi] = scale;
                local_wsum = __fadd_rn(local_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
            }
        }
        if (lane == 0u) warp_red[warp] = local_wsum;
        __syncthreads();
        if (warp == 0u) {
            float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
            if (lane == 0u) chunk_wsum[static_cast<size_t>(row) * gridDim.x + chunk_idx] = acc;
        }
    } else {
        const uint32_t b4 = b_a8 >> 2;
        for (uint32_t bi = 0u; bi < nb_chunk; ++bi) {
            float local_max = 0.0f;
            for (uint32_t i4 = tid; i4 < b4; i4 += 256u) {
                const float4 v = sm4[bi * b4 + i4];
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
            if (lane == 0u) warp_red[warp] = local_max;
            __syncthreads();
            float amax = 0.0f;
            if (warp == 0u) {
                amax = (lane < 8u) ? warp_red[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                if (lane == 0u) block_amax = fmaxf(amax, 1e-8f);
            }
            __syncthreads();
            amax = block_amax;
            const float s_inv = __fdiv_rn(127.0f, amax);
            const float scale = __fdiv_rn(amax, 127.0f);
            int32_t local_sum = 0;
            for (uint32_t i4 = tid; i4 < b4; i4 += 256u) {
                const float4 v = sm4[bi * b4 + i4];
                xq_u32[base4 + bi * b4 + i4] = pack_a8_4(v, s_inv, local_sum);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
            if (lane == 0u) warp_red[warp] = __int2float_rn(local_sum);
            __syncthreads();
            if (warp == 0u) {
                float ssum = (lane < 8u) ? warp_red[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1)
                    ssum = __fadd_rn(ssum, __shfl_xor_sync(0xffffffffu, ssum, off));
                if (lane == 0u) {
                    sc_row[b0 + bi] = scale;
                    local_wsum = __fadd_rn(local_wsum, __fmul_rn(scale, ssum));
                }
            }
            __syncthreads();
        }
        if (tid == 0u) chunk_wsum[static_cast<size_t>(row) * gridDim.x + chunk_idx] = local_wsum;
    }
}

// Fused SwiGLU(gate, up) + Wide RHT (rot_in in 256..8192) + Block-128 A8 quantization.
// Single-CTA-per-row (prefill M > 64 or exact scratch) and Multi-CTA (decode/verify M <= 64).
__device__ __forceinline__ float4 load_swiglu_signed4(const uint2* __restrict__ g_u2,
                                                      const uint2* __restrict__ u_u2,
                                                      uint32_t col4,
                                                      const uint32_t* __restrict__ sign_in) {
    auto silu = [](float x) -> float {
        return __fdiv_rn(x, __fadd_rn(1.0f, __expf(-x)));
    };
    const uint2 rg = __ldg(g_u2 + col4);
    const uint2 ru = __ldg(u_u2 + col4);
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
    const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
    const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
    float4 v = make_float4(__fmul_rn(silu(g0.x), u0.x), __fmul_rn(silu(g0.y), u0.y),
                           __fmul_rn(silu(g1.x), u1.x), __fmul_rn(silu(g1.y), u1.y));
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

// Fast in-register SwiGLU + 512-pt FWHT + Block-128 A8 quantization (rot_in==512, b_a8==128).
// All 8 warps process 8 distinct 512-elem chunks in parallel in registers -> 0 SMEM, 0 intra-loop barriers!
// 1-warp/CTA multi-CTA SwiGLU + 512-pt FWHT + Block-128 A8 for small batches (rows < 28): 0 barriers, spreads across all SMs!
__global__ __launch_bounds__(32, 8)
void fused_swiglu_rht_a8_512_multicta_kernel(const __nv_bfloat16* __restrict__ gate,
                                             const __nv_bfloat16* __restrict__ up,
                                             const uint32_t* __restrict__ sign_in,
                                             RhtA8Rows out, float* __restrict__ chunk_wsum) {
    const uint32_t c = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t K = out.cols;
    const uint32_t n_chunks512 = K >> 9;
    if (row >= out.rows || c >= n_chunks512) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t b4 = c * 128u + lane;
    const size_t row_off = static_cast<size_t>(row) * K;
    const auto* g_u2 = reinterpret_cast<const uint2*>(gate + row_off);
    const auto* u_u2 = reinterpret_cast<const uint2*>(up + row_off);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + row_off);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;
    const float inv = rsqrtf(512.0f);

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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        return v;
    };

    float4 v0 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 +  0u, sign_in));
    float4 v1 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 32u, sign_in));
    float4 v2 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 64u, sign_in));
    float4 v3 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 96u, sign_in));
    { float4 a = rht_add4(v0, v1), b = rht_sub4(v0, v1); v0 = a; v1 = b; }
    { float4 a = rht_add4(v2, v3), b = rht_sub4(v2, v3); v2 = a; v3 = b; }
    { float4 a = rht_add4(v0, v2), b = rht_sub4(v0, v2); v0 = a; v2 = b; }
    { float4 a = rht_add4(v1, v3), b = rht_sub4(v1, v3); v1 = a; v3 = b; }

    float wsum = 0.0f;
    auto emit = [&](float4 v, uint32_t sub) {
        v = rht_mul4(v, inv);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[b4 + sub * 32u] = pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[c * 4u + sub] = scale;
            wsum = __fadd_rn(wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    };
    emit(v0, 0u); emit(v1, 1u); emit(v2, 2u); emit(v3, 3u);
    if (lane == 0u) chunk_wsum[size_t(row) * n_chunks512 + c] = wsum;
}

__global__ __launch_bounds__(256, 2)
void fused_swiglu_rht_a8_512_kernel(const __nv_bfloat16* __restrict__ gate,
                                    const __nv_bfloat16* __restrict__ up,
                                    const uint32_t* __restrict__ sign_in,
                                    RhtA8Rows out) {
    __shared__ float warp_red[8];
    const uint32_t row = blockIdx.x;
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t n_chunks512 = K >> 9;
    const size_t row_off = static_cast<size_t>(row) * K;
    const auto* g_u2 = reinterpret_cast<const uint2*>(gate + row_off);
    const auto* u_u2 = reinterpret_cast<const uint2*>(up + row_off);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + row_off);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;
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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        return v;
    };

    for (uint32_t c = warp; c < n_chunks512; c += 8u) {
        const uint32_t b4 = c * 128u + lane;
        float4 v0 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 +  0u, sign_in));
        float4 v1 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 32u, sign_in));
        float4 v2 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 64u, sign_in));
        float4 v3 = warp_fwht128(load_swiglu_signed4(g_u2, u_u2, b4 + 96u, sign_in));
        { float4 a = rht_add4(v0, v1), b = rht_sub4(v0, v1); v0 = a; v1 = b; }
        { float4 a = rht_add4(v2, v3), b = rht_sub4(v2, v3); v2 = a; v3 = b; }
        { float4 a = rht_add4(v0, v2), b = rht_sub4(v0, v2); v0 = a; v2 = b; }
        { float4 a = rht_add4(v1, v3), b = rht_sub4(v1, v3); v1 = a; v3 = b; }
        auto emit = [&](float4 v, uint32_t sub) {
            v = rht_mul4(v, inv);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 1e-8f);
            const float s_inv = __fdiv_rn(127.0f, amax);
            const float scale = __fdiv_rn(amax, 127.0f);
            int32_t sum_a = 0;
            xq_u32[b4 + sub * 32u] = pack_a8_4(v, s_inv, sum_a);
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
    if (lane == 0u) warp_red[warp] = row_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

__global__ __launch_bounds__(256, 2)
void fused_swiglu_rht_a8_wide_kernel(const __nv_bfloat16* __restrict__ gate,
                                     const __nv_bfloat16* __restrict__ up,
                                     const uint32_t* __restrict__ sign_in,
                                     uint32_t rot_in, RhtA8Rows out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.x;
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t chunk4 = rot_in >> 2;
    const uint32_t nb_chunk = rot_in >> 7;
    const float inv = rsqrtf(static_cast<float>(rot_in));
    auto* sm4 = reinterpret_cast<float4*>(smem);
    const size_t row_off = static_cast<size_t>(row) * K;
    const auto* g_u2 = reinterpret_cast<const uint2*>(gate + row_off);
    const auto* u_u2 = reinterpret_cast<const uint2*>(up + row_off);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + row_off);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;

    float row_wsum = 0.0f;
    for (uint32_t base = 0u; base < K; base += rot_in) {
        const uint32_t base4 = base >> 2;
        for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
            float4 v = load_swiglu_signed4(g_u2, u_u2, base4 + i4, sign_in);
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
                v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
            }
            sm4[i4] = v;
        }
        __syncthreads();
        const uint32_t rot4 = rot_in >> 2;
        for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
            const uint32_t pairs = chunk4 >> 1;
            for (uint32_t p = tid; p < pairs; p += 256u) {
                const uint32_t blk = p / h4;
                const uint32_t off = p % h4;
                const uint32_t si = blk * (h4 << 1) + off;
                const float4 a = sm4[si];
                const float4 b = sm4[si + h4];
                sm4[si] = rht_add4(a, b);
                sm4[si + h4] = rht_sub4(a, b);
            }
            __syncthreads();
        }
        const uint32_t b0 = base >> 7;
        for (uint32_t bi = warp; bi < nb_chunk; bi += 8u) {
            float4 v = rht_mul4(sm4[bi * 32u + lane], inv);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 1e-8f);
            const float s_inv = __fdiv_rn(127.0f, amax);
            const float scale = __fdiv_rn(amax, 127.0f);
            int32_t sum_a = 0;
            xq_u32[base4 + bi * 32u + lane] = pack_a8_4(v, s_inv, sum_a);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
            if (lane == 0u) {
                sc_row[b0 + bi] = scale;
                row_wsum = __fadd_rn(row_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
            }
        }
        __syncthreads();
    }
    __shared__ float warp_red[8];
    if (lane == 0u) warp_red[warp] = row_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) out.weighted_sum[row] = acc;
    }
}

__global__ __launch_bounds__(256, 2)
void fused_swiglu_rht_a8_wide_multicta_kernel(const __nv_bfloat16* __restrict__ gate,
                                              const __nv_bfloat16* __restrict__ up,
                                              const uint32_t* __restrict__ sign_in,
                                              uint32_t rot_in, RhtA8Rows out,
                                              float* __restrict__ chunk_wsum) {
    extern __shared__ float smem[];
    const uint32_t chunk_idx = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t K = out.cols;
    const uint32_t base = chunk_idx * rot_in;
    const uint32_t base4 = base >> 2;
    const uint32_t chunk4 = rot_in >> 2;
    const uint32_t nb_chunk = rot_in >> 7;
    const float inv = rsqrtf(static_cast<float>(rot_in));
    auto* sm4 = reinterpret_cast<float4*>(smem);
    const size_t row_off = static_cast<size_t>(row) * K;
    const auto* g_u2 = reinterpret_cast<const uint2*>(gate + row_off);
    const auto* u_u2 = reinterpret_cast<const uint2*>(up + row_off);
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + row_off);
    float* sc_row = out.scales + static_cast<size_t>(row) * out.num_blocks;

    for (uint32_t i4 = tid; i4 < chunk4; i4 += 256u) {
        float4 v = load_swiglu_signed4(g_u2, u_u2, base4 + i4, sign_in);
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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        sm4[i4] = v;
    }
    __syncthreads();
    const uint32_t rot4 = rot_in >> 2;
    for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
        const uint32_t pairs = chunk4 >> 1;
        for (uint32_t p = tid; p < pairs; p += 256u) {
            const uint32_t blk = p / h4;
            const uint32_t off = p % h4;
            const uint32_t si = blk * (h4 << 1) + off;
            const float4 a = sm4[si];
            const float4 b = sm4[si + h4];
            sm4[si] = rht_add4(a, b);
            sm4[si + h4] = rht_sub4(a, b);
        }
        __syncthreads();
    }

    const uint32_t b0 = base >> 7;
    float local_wsum = 0.0f;
    for (uint32_t bi = warp; bi < nb_chunk; bi += 8u) {
        float4 v = rht_mul4(sm4[bi * 32u + lane], inv);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        amax = fmaxf(amax, 1e-8f);
        const float s_inv = __fdiv_rn(127.0f, amax);
        const float scale = __fdiv_rn(amax, 127.0f);
        int32_t sum_a = 0;
        xq_u32[base4 + bi * 32u + lane] = pack_a8_4(v, s_inv, sum_a);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum_a += __shfl_xor_sync(0xffffffffu, sum_a, off);
        if (lane == 0u) {
            sc_row[b0 + bi] = scale;
            local_wsum = __fadd_rn(local_wsum, __fmul_rn(scale, __int2float_rn(sum_a)));
        }
    }
    __shared__ float warp_red[8];
    if (lane == 0u) warp_red[warp] = local_wsum;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < 8u) ? warp_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0u) chunk_wsum[static_cast<size_t>(row) * gridDim.x + chunk_idx] = acc;
    }
}

// Output unrotation for wide rot_out > 128 (up to 8192): y = D_out * (H_rot * y_tilde).
// Supports separate FP32 src_in -> BF16 dst_out (zero premature BF16 rounding) or in-place FP32.
// Dynamic SMEM: rot_out * sizeof(float).
__device__ __forceinline__ void apply_rot_out_wide_row(uint32_t row, MatrixView src_in, MatrixView dst_out,
                               const uint32_t* __restrict__ out_signs, uint32_t rot_out, uint32_t blk) {
    extern __shared__ float smem[];
    if (row >= dst_out.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t rot4 = rot_out >> 2;
    const uint32_t base4 = (blk * rot_out) >> 2;
    auto* sm4 = reinterpret_cast<float4*>(smem);
    const uint8_t* sptr = static_cast<const uint8_t*>(src_in.data) + static_cast<size_t>(row) * src_in.stride_bytes;
    uint8_t* rptr = static_cast<uint8_t*>(dst_out.data) + static_cast<size_t>(row) * dst_out.stride_bytes;

    for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
        float4 v;
        if (src_in.dtype == Dtype::Bf16) {
            const uint2 raw = reinterpret_cast<const uint2*>(sptr)[base4 + i4];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            v = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            v = reinterpret_cast<const float4*>(sptr)[base4 + i4];
        }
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
            v = (lane & d) ? rht_sub4(o, v) : rht_add4(v, o);
        }
        sm4[i4] = v;
    }
    __syncthreads();
    for (uint32_t h4 = 32u; h4 < rot4; h4 <<= 1) {
        const uint32_t pairs = rot4 >> 1;
        for (uint32_t p = tid; p < pairs; p += 256u) {
            const uint32_t sb = p / h4;
            const uint32_t off = p % h4;
            const uint32_t si = sb * (h4 << 1) + off;
            const float4 a = sm4[si];
            const float4 b = sm4[si + h4];
            sm4[si] = rht_add4(a, b);
            sm4[si + h4] = rht_sub4(a, b);
        }
        __syncthreads();
    }
    const float inv = rsqrtf(static_cast<float>(rot_out));
    for (uint32_t i4 = tid; i4 < rot4; i4 += 256u) {
        float4 v = rht_mul4(sm4[i4], inv);
        if (out_signs) {
            const uint32_t elem = (base4 + i4) << 2;
            const uint32_t s = (out_signs[elem >> 5] >> (elem & 31u)) & 0xFu;
            v.x = __uint_as_float(__float_as_uint(v.x) ^ ((s & 1u) << 31));
            v.y = __uint_as_float(__float_as_uint(v.y) ^ (((s >> 1) & 1u) << 31));
            v.z = __uint_as_float(__float_as_uint(v.z) ^ (((s >> 2) & 1u) << 31));
            v.w = __uint_as_float(__float_as_uint(v.w) ^ (((s >> 3) & 1u) << 31));
        }
        if (dst_out.dtype == Dtype::Bf16) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&b0);
            packed.y = *reinterpret_cast<const uint32_t*>(&b1);
            reinterpret_cast<uint2*>(rptr)[base4 + i4] = packed;
        } else {
            reinterpret_cast<float4*>(rptr)[base4 + i4] = v;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void apply_rot_out_wide_kernel(MatrixView src_in, MatrixView dst_out,
                               const uint32_t* __restrict__ out_signs, uint32_t rot_out) {
    apply_rot_out_wide_row(blockIdx.y, src_in, dst_out, out_signs, rot_out, blockIdx.x);
}


static constexpr uint32_t M_CTA = 128u;

__device__ __forceinline__ void cta_fwht_out128(float* smem128, uint32_t tid, uint32_t rot_out) {
    __syncthreads();
    float y = (tid < M_CTA) ? smem128[tid] : 0.0f;
    if (tid < M_CTA) {
        const uint32_t lane = tid & 31u;
        #pragma unroll
        for (uint32_t step = 1u; step < 32u; step <<= 1) {
            if (step < rot_out) {
                const float o = __shfl_xor_sync(0xffffffffu, y, static_cast<int>(step));
                y = (lane & step) ? __fsub_rn(o, y) : __fadd_rn(y, o);
            }
        }
        smem128[tid] = y;
    }
    __syncthreads();
    if (rot_out >= 64u) {
        if (tid < M_CTA) {
            const float o = smem128[tid ^ 32u];
            y = (tid & 32u) ? __fsub_rn(o, y) : __fadd_rn(y, o);
        }
        __syncthreads();
        if (tid < M_CTA) smem128[tid] = y;
        __syncthreads();
    }
    if (rot_out >= 128u) {
        if (tid < M_CTA) {
            const float o = smem128[tid ^ 64u];
            y = (tid & 64u) ? __fsub_rn(o, y) : __fadd_rn(y, o);
        }
        __syncthreads();
        if (tid < M_CTA) smem128[tid] = y;
        __syncthreads();
    }
}

// ============================================================================
// 1. Software-Pipelined Decode GEMV (M == 1)
//    - WN in {4 (64 rows, one-sided high-occupancy), 8 (128 rows, two-sided/wide)}
//    - WK in {1, 2, 4} in-CTA K-groups (128..512 threads/CTA -> 32-48 warps/SM!)
//    - Issues 4 K-tile loads concurrently per half-block (hiding HBM latency!)
// ============================================================================
struct GroupLaunch {
    SegTab tab{};
    uint32_t chunk_end[8]{};
};
static_assert(std::is_trivially_copyable_v<GroupLaunch>);

template<Code C, uint32_t WN, uint32_t WK, class Group>
__device__ __forceinline__ void gemv_a8_tile(const Group& grp, RhtA8Rows x,
                                            uint32_t row_limit = UINT32_MAX) {
    static_assert(WN == 4u || WN == 8u);
    static_assert(WK == 1u || WK == 2u || WK == 4u);
    constexpr uint32_t CTA_ROWS = WN * 16u;
    constexpr float eff_c = effective_centre(C);

    uint32_t seg_idx = 0u;
    uint32_t chunk = blockIdx.x;
    if (grp.tab.count > 1u) {
        while (seg_idx + 1u < grp.tab.count && blockIdx.x >= grp.chunk_end[seg_idx]) ++seg_idx;
        if (seg_idx > 0u) chunk = blockIdx.x - grp.chunk_end[seg_idx - 1u];
    }
    const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_total = tid >> 5;
    const uint32_t wn = warp_total & (WN - 1u);
    const uint32_t wk = warp_total / WN;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t nt = chunk * WN + wn;
    // A rebased tile retains w.rows as the input-major pack stride.
    const uint32_t n_tiles = min(w.rows, row_limit) >> 4;
    const bool valid_nt = (nt < n_tiles);
    constexpr bool use_plan = (C != Code::plain8 && geometry(C).W <= 32u);
    struct EmptyPlan {
        __device__ __forceinline__ void init(uint32_t) {}
        __device__ __forceinline__ void decode(const TileRegs<C>& r, uint32_t ln, uint32_t& a0, uint32_t& a1) const {
            decode_tile_regs<C>(r, ln, a0, a1);
        }
    };
    std::conditional_t<use_plan, LaneDecodePlan<C>, EmptyPlan> dplan;
    dplan.init(lane);

    const uint32_t n_blocks = x.num_blocks;
    const uint32_t tiles_per_blk = x.b_a8 >> 4;
    const auto* xq_u32 = reinterpret_cast<const uint32_t*>(x.xq);
    const float* x_sc = x.scales;
    const uint64_t policy = l2_evict_first_policy();

    float dot0_f = 0.0f;
    float dot1_f = 0.0f;

    if (valid_nt) {
        if (tiles_per_blk == 8u) {
            // Hot path: Block-128 A8 (8 K-tiles per block).
            // Issue 4 tiles + 4 activations in flight per half-block, overlapping HBM latency with decode+dp4a!
            for (uint32_t b = wk; b < n_blocks; b += WK) {
                int32_t acc0 = 0;
                int32_t acc1 = 0;
                const uint32_t kt0 = b * 8u;

                if constexpr (use_plan) {
                    // 1-reg TileRegs (W <= 32): overlap 2nd half prefetch while decoding 1st half.
                    TileRegs<C> r0 = fetch_tile_regs<C>(w, nt, kt0 + 0u, lane, policy);
                    TileRegs<C> r1 = fetch_tile_regs<C>(w, nt, kt0 + 1u, lane, policy);
                    TileRegs<C> r2 = fetch_tile_regs<C>(w, nt, kt0 + 2u, lane, policy);
                    TileRegs<C> r3 = fetch_tile_regs<C>(w, nt, kt0 + 3u, lane, policy);
                    const uint32_t x0 = __ldg(xq_u32 + (kt0 + 0u) * 4u + t);
                    const uint32_t x1 = __ldg(xq_u32 + (kt0 + 1u) * 4u + t);
                    const uint32_t x2 = __ldg(xq_u32 + (kt0 + 2u) * 4u + t);
                    const uint32_t x3 = __ldg(xq_u32 + (kt0 + 3u) * 4u + t);

                    TileRegs<C> r4 = fetch_tile_regs<C>(w, nt, kt0 + 4u, lane, policy);
                    TileRegs<C> r5 = fetch_tile_regs<C>(w, nt, kt0 + 5u, lane, policy);

                    uint32_t a0, a1;
                    dplan.decode(r0, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x0), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x0), acc1);

                    TileRegs<C> r6 = fetch_tile_regs<C>(w, nt, kt0 + 6u, lane, policy);
                    dplan.decode(r1, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x1), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x1), acc1);

                    TileRegs<C> r7 = fetch_tile_regs<C>(w, nt, kt0 + 7u, lane, policy);
                    dplan.decode(r2, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x2), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x2), acc1);

                    dplan.decode(r3, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x3), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x3), acc1);

                    const uint32_t x4 = __ldg(xq_u32 + (kt0 + 4u) * 4u + t);
                    const uint32_t x5 = __ldg(xq_u32 + (kt0 + 5u) * 4u + t);
                    const uint32_t x6 = __ldg(xq_u32 + (kt0 + 6u) * 4u + t);
                    const uint32_t x7 = __ldg(xq_u32 + (kt0 + 7u) * 4u + t);

                    dplan.decode(r4, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x4), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x4), acc1);

                    dplan.decode(r5, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x5), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x5), acc1);

                    dplan.decode(r6, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x6), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x6), acc1);

                    dplan.decode(r7, lane, a0, a1);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x7), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x7), acc1);
                } else {
                    // 2-reg TileRegs (W > 32 / plain8): 2-tile pairs keep live regs tight (0 spills across all 9 archs).
                    #pragma unroll
                    for (uint32_t pair = 0u; pair < 4u; ++pair) {
                        const uint32_t kp = kt0 + pair * 2u;
                        const TileRegs<C> r0 = fetch_tile_regs<C>(w, nt, kp + 0u, lane, policy);
                        const TileRegs<C> r1 = fetch_tile_regs<C>(w, nt, kp + 1u, lane, policy);
                        const uint32_t x0 = __ldg(xq_u32 + (kp + 0u) * 4u + t);
                        const uint32_t x1 = __ldg(xq_u32 + (kp + 1u) * 4u + t);
                        uint32_t a0, a1;
                        decode_tile_regs<C>(r0, lane, a0, a1);
                        acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x0), acc0);
                        acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x0), acc1);
                        decode_tile_regs<C>(r1, lane, a0, a1);
                        acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(x1), acc0);
                        acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(x1), acc1);
                    }
                }

                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                const float sc = __ldg(x_sc + b);
                dot0_f = __fadd_rn(dot0_f, __fmul_rn(sc, __int2float_rn(acc0)));
                dot1_f = __fadd_rn(dot1_f, __fmul_rn(sc, __int2float_rn(acc1)));
            }
        } else {
            for (uint32_t b = wk; b < n_blocks; b += WK) {
                int32_t acc0 = 0;
                int32_t acc1 = 0;
                const uint32_t kt_base = b * tiles_per_blk;
                #pragma unroll 1
                for (uint32_t s = 0u; s < tiles_per_blk; ++s) {
                    const uint32_t kt = kt_base + s;
                    const TileRegs<C> r = fetch_tile_regs<C>(w, nt, kt, lane, policy);
                    uint32_t a0, a1;
                    dplan.decode(r, lane, a0, a1);
                    const uint32_t xv = __ldg(xq_u32 + kt * 4u + t);
                    acc0 = __dp4a(static_cast<int32_t>(a0), static_cast<int32_t>(xv), acc0);
                    acc1 = __dp4a(static_cast<int32_t>(a1), static_cast<int32_t>(xv), acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
                const float sc = __ldg(x_sc + b);
                dot0_f = __fadd_rn(dot0_f, __fmul_rn(sc, __int2float_rn(acc0)));
                dot1_f = __fadd_rn(dot1_f, __fmul_rn(sc, __int2float_rn(acc1)));
            }
        }
    }

    __shared__ float smem_red[WK == 1u ? 1u : WK][CTA_ROWS];
    __shared__ float smem_out[WN == 8u ? M_CTA : 1u];

    if constexpr (WK > 1u) {
        if (t == 0u && valid_nt) {
            smem_red[wk][wn * 16u + g] = dot0_f;
            smem_red[wk][wn * 16u + g + 8u] = dot1_f;
        }
        __syncthreads();
        if (wk == 0u && t == 0u && valid_nt) {
            float s0 = smem_red[0][wn * 16u + g];
            float s1 = smem_red[0][wn * 16u + g + 8u];
            #pragma unroll
            for (uint32_t k = 1u; k < WK; ++k) {
                s0 = __fadd_rn(s0, smem_red[k][wn * 16u + g]);
                s1 = __fadd_rn(s1, smem_red[k][wn * 16u + g + 8u]);
            }
            dot0_f = s0;
            dot1_f = s1;
        }
    }

    const MatrixView& out = grp.tab.segments[seg_idx].output;
    const uint32_t r_base = chunk * CTA_ROWS;
    if constexpr (WN == 4u) {
        if (wk == 0u && t == 0u && valid_nt) {
            const float wsum = x.weighted_sum[0];
            const float c_term = __fmul_rn(eff_c, wsum);
            const uint32_t r0 = nt * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(dot0_f, c_term), w.unit), __ldg(w.s_row + r0));
            const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(dot1_f, c_term), w.unit), __ldg(w.s_row + r1));
            write_matrix_elem(out, 0u, r0, y0);
            write_matrix_elem(out, 0u, r1, y1);
        }
    } else {
        if (w.rot_out <= 1u || w.rot_out > M_CTA) {
            if (wk == 0u && t == 0u && valid_nt) {
                const float wsum = x.weighted_sum[0];
                const float c_term = __fmul_rn(eff_c, wsum);
                const uint32_t r0 = nt * 16u + g;
                const uint32_t r1 = r0 + 8u;
                const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(dot0_f, c_term), w.unit), __ldg(w.s_row + r0));
                const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(dot1_f, c_term), w.unit), __ldg(w.s_row + r1));
                write_matrix_elem(out, 0u, r0, y0);
                write_matrix_elem(out, 0u, r1, y1);
            }
            return;
        }
        if (wk == 0u && t == 0u) {
            if (valid_nt) {
                const float wsum = x.weighted_sum[0];
                const float c_term = __fmul_rn(eff_c, wsum);
                const uint32_t r0 = nt * 16u + g;
                const uint32_t r1 = r0 + 8u;
                smem_out[wn * 16u + g] = __fmul_rn(__fmul_rn(__fsub_rn(dot0_f, c_term), w.unit), __ldg(w.s_row + r0));
                smem_out[wn * 16u + g + 8u] = __fmul_rn(__fmul_rn(__fsub_rn(dot1_f, c_term), w.unit), __ldg(w.s_row + r1));
            } else {
                smem_out[wn * 16u + g] = 0.0f;
                smem_out[wn * 16u + g + 8u] = 0.0f;
            }
        }
        cta_fwht_out128(smem_out, tid, w.rot_out);
        if (tid < M_CTA) {
            const uint32_t r = r_base + tid;
            if (r < min(w.rows, row_limit)) {
                float y = __fmul_rn(smem_out[tid], rsqrtf(static_cast<float>(w.rot_out)));
                y = apply_sign_bit(y, w.out_signs, r);
                write_matrix_elem(out, 0u, r, y);
            }
        }
    }
}

template<Code C, uint32_t WN, uint32_t WK>
__global__ __launch_bounds__(32 * WN * WK, (WN * WK <= 8u) ? 4 : ((WN * WK <= 16u) ? 2 : 1))
void gemv_a8_kernel(const __grid_constant__ GroupLaunch grp, RhtA8Rows x) {
    gemv_a8_tile<C, WN, WK>(grp, x);
}

// ============================================================================
// 2. Software-Pipelined Tensor Core IMMA (m16n8k32.s8.s8)
//    - imma_a8_group_kernel<C, WK>: T == 8, fused multi-target GroupLaunch (M <= 8)
//    - imma_a8_kernel<C, T, 1>:     T in {16, 32}, lean Fitq20Weight prefill (high occupancy)
// ============================================================================
template<Code C, uint32_t WK>
__global__ __launch_bounds__(256 * WK, (WK == 1u) ? 4 : 2)
void imma_a8_group_kernel(const __grid_constant__ GroupLaunch grp, RhtA8Rows x) {
    static_assert(WK == 1u || WK == 2u);
    constexpr float eff_c = effective_centre(C);

    uint32_t seg_idx = 0u;
    uint32_t chunk = blockIdx.x;
    if (grp.tab.count > 1u) {
        while (seg_idx + 1u < grp.tab.count && blockIdx.x >= grp.chunk_end[seg_idx]) ++seg_idx;
        if (seg_idx > 0u) chunk = blockIdx.x - grp.chunk_end[seg_idx - 1u];
    }
    const Fitq20Weight& w = grp.tab.segments[seg_idx].weight;

    const uint32_t t_base = blockIdx.y * 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_total = tid >> 5;
    const uint32_t wn = warp_total & 7u;
    const uint32_t wk = warp_total >> 3;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t nt = chunk * 8u + wn;
    const uint32_t n_tiles = w.rows >> 4;
    const bool valid_nt = (nt < n_tiles);
    constexpr bool use_plan = (C != Code::plain8 && geometry(C).W <= 32u);
    struct EmptyPlan {
        __device__ __forceinline__ void init(uint32_t) {}
        __device__ __forceinline__ void decode(const TileRegs<C>& r, uint32_t ln, uint32_t& a0, uint32_t& a1) const {
            decode_tile_regs<C>(r, ln, a0, a1);
        }
    };
    std::conditional_t<use_plan, LaneDecodePlan<C>, EmptyPlan> dplan;
    dplan.init(lane);

    const uint32_t M = x.rows;
    const uint32_t k_words = x.cols >> 2;
    const uint32_t n_blocks = x.num_blocks;
    const uint32_t pairs_per_blk = x.b_a8 >> 5;
    const auto* xq_u32 = reinterpret_cast<const uint32_t*>(x.xq);
    const uint64_t policy = l2_evict_first_policy();

    float acc_f[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (valid_nt) {
        for (uint32_t b = wk; b < n_blocks; b += WK) {
            int32_t d[4] = {0, 0, 0, 0};
            const uint32_t kt_blk = b * (pairs_per_blk << 1);
            if constexpr (use_plan) {
                TileRegs<C> re_cur = fetch_tile_regs<C>(w, nt, kt_blk + 0u, lane, policy);
                TileRegs<C> ro_cur = fetch_tile_regs<C>(w, nt, kt_blk + 1u, lane, policy);
                #pragma unroll 1
                for (uint32_t p = 0u; p < pairs_per_blk; ++p) {
                    const uint32_t kt_even = kt_blk + (p << 1);
                    const uint32_t kt_odd = kt_even + 1u;
                    TileRegs<C> re_nxt{0u, 0u}, ro_nxt{0u, 0u};
                    if (p + 1u < pairs_per_blk) {
                        re_nxt = fetch_tile_regs<C>(w, nt, kt_even + 2u, lane, policy);
                        ro_nxt = fetch_tile_regs<C>(w, nt, kt_odd + 2u, lane, policy);
                    }
                    uint32_t a0, a1, a2, a3;
                    dplan.decode(re_cur, lane, a0, a1);
                    dplan.decode(ro_cur, lane, a2, a3);

                    const uint32_t tok_b = t_base + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_b < M) {
                        const uint32_t* xrow = xq_u32 + static_cast<size_t>(tok_b) * k_words;
                        b0 = __ldg(xrow + kt_even * 4u + t);
                        b1 = __ldg(xrow + kt_odd * 4u + t);
                    }
                    hdlab::row8::mma_m16n8k32_s8(d, a0, a1, a2, a3, b0, b1);
                    re_cur = re_nxt;
                    ro_cur = ro_nxt;
                }
            } else {
                #pragma unroll 1
                for (uint32_t p = 0u; p < pairs_per_blk; ++p) {
                    const uint32_t kt_even = kt_blk + (p << 1);
                    const uint32_t kt_odd = kt_even + 1u;
                    const TileRegs<C> re_cur = fetch_tile_regs<C>(w, nt, kt_even, lane, policy);
                    const TileRegs<C> ro_cur = fetch_tile_regs<C>(w, nt, kt_odd, lane, policy);
                    uint32_t a0, a1, a2, a3;
                    decode_tile_regs<C>(re_cur, lane, a0, a1);
                    decode_tile_regs<C>(ro_cur, lane, a2, a3);

                    const uint32_t tok_b = t_base + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_b < M) {
                        const uint32_t* xrow = xq_u32 + static_cast<size_t>(tok_b) * k_words;
                        b0 = __ldg(xrow + kt_even * 4u + t);
                        b1 = __ldg(xrow + kt_odd * 4u + t);
                    }
                    hdlab::row8::mma_m16n8k32_s8(d, a0, a1, a2, a3, b0, b1);
                }
            }
            const uint32_t tok0 = t_base + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            const float sc0 = (tok0 < M) ? __ldg(x.scales + static_cast<size_t>(tok0) * n_blocks + b) : 0.0f;
            const float sc1 = (tok1 < M) ? __ldg(x.scales + static_cast<size_t>(tok1) * n_blocks + b) : 0.0f;
            acc_f[0] = __fadd_rn(acc_f[0], __fmul_rn(sc0, __int2float_rn(d[0])));
            acc_f[1] = __fadd_rn(acc_f[1], __fmul_rn(sc1, __int2float_rn(d[1])));
            acc_f[2] = __fadd_rn(acc_f[2], __fmul_rn(sc0, __int2float_rn(d[2])));
            acc_f[3] = __fadd_rn(acc_f[3], __fmul_rn(sc1, __int2float_rn(d[3])));
        }
    }

    __shared__ float smem_tile[8][M_CTA];

    const MatrixView& out = grp.tab.segments[seg_idx].output;
    const uint32_t r0 = nt * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const float sr0 = valid_nt ? __ldg(w.s_row + r0) : 0.0f;
    const float sr1 = valid_nt ? __ldg(w.s_row + r1) : 0.0f;
    const uint32_t r_base = chunk * M_CTA;

    if constexpr (WK == 2u) {
        if (wk == 1u && valid_nt) {
            smem_tile[2u * t + 0u][wn * 16u + g]      = acc_f[0];
            smem_tile[2u * t + 1u][wn * 16u + g]      = acc_f[1];
            smem_tile[2u * t + 0u][wn * 16u + g + 8u] = acc_f[2];
            smem_tile[2u * t + 1u][wn * 16u + g + 8u] = acc_f[3];
        }
        __syncthreads();
        if (wk == 0u && valid_nt) {
            acc_f[0] = __fadd_rn(acc_f[0], smem_tile[2u * t + 0u][wn * 16u + g]);
            acc_f[1] = __fadd_rn(acc_f[1], smem_tile[2u * t + 1u][wn * 16u + g]);
            acc_f[2] = __fadd_rn(acc_f[2], smem_tile[2u * t + 0u][wn * 16u + g + 8u]);
            acc_f[3] = __fadd_rn(acc_f[3], smem_tile[2u * t + 1u][wn * 16u + g + 8u]);
        }
        __syncthreads();
    }

    const uint32_t tok0 = t_base + 2u * t;
    const uint32_t tok1 = tok0 + 1u;
    const float wsum0 = (tok0 < M) ? x.weighted_sum[tok0] : 0.0f;
    const float wsum1 = (tok1 < M) ? x.weighted_sum[tok1] : 0.0f;
    const float c0 = __fmul_rn(eff_c, wsum0);
    const float c1 = __fmul_rn(eff_c, wsum1);

    const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[0], c0), w.unit), sr0);
    const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[1], c1), w.unit), sr0);
    const float y2 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[2], c0), w.unit), sr1);
    const float y3 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[3], c1), w.unit), sr1);

    if (w.rot_out <= 1u || w.rot_out > M_CTA) {
        if (wk == 0u && valid_nt) {
            if (tok0 < M) {
                write_matrix_elem(out, tok0, r0, y0);
                write_matrix_elem(out, tok0, r1, y2);
            }
            if (tok1 < M) {
                write_matrix_elem(out, tok1, r0, y1);
                write_matrix_elem(out, tok1, r1, y3);
            }
        }
    } else {
        if (wk == 0u) {
            if (valid_nt) {
                smem_tile[2u * t + 0u][wn * 16u + g]      = y0;
                smem_tile[2u * t + 1u][wn * 16u + g]      = y1;
                smem_tile[2u * t + 0u][wn * 16u + g + 8u] = y2;
                smem_tile[2u * t + 1u][wn * 16u + g + 8u] = y3;
            } else {
                smem_tile[2u * t + 0u][wn * 16u + g]      = 0.0f;
                smem_tile[2u * t + 1u][wn * 16u + g]      = 0.0f;
                smem_tile[2u * t + 0u][wn * 16u + g + 8u] = 0.0f;
                smem_tile[2u * t + 1u][wn * 16u + g + 8u] = 0.0f;
            }
        }
        const float inv = rsqrtf(static_cast<float>(w.rot_out));
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t tok = t_base + j;
            if (tok >= M) break;
            cta_fwht_out128(smem_tile[j], tid, w.rot_out);
            if (tid < M_CTA) {
                const uint32_t r = r_base + tid;
                if (r < w.rows) {
                    float y = __fmul_rn(smem_tile[j][tid], inv);
                    y = apply_sign_bit(y, w.out_signs, r);
                    write_matrix_elem(out, tok, r, y);
                }
            }
            __syncthreads();
        }
    }
}

template<Code C, uint32_t T>
__global__ __launch_bounds__(256, 2)
void imma_a8_kernel(const __grid_constant__ Fitq20Weight w, RhtA8Rows x, MatrixView out) {
    static_assert(T == 16u || T == 32u);
    constexpr uint32_t NT8 = T / 8u;
    constexpr float eff_c = effective_centre(C);

    const uint32_t chunk = blockIdx.x;
    const uint32_t t_base = blockIdx.y * T;
    const uint32_t tid = threadIdx.x;
    const uint32_t wn = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t nt = chunk * 8u + wn;
    const uint32_t n_tiles = w.rows >> 4;
    const bool valid_nt = (nt < n_tiles);

    const uint32_t M = x.rows;
    const uint32_t k_words = x.cols >> 2;
    const uint32_t n_blocks = x.num_blocks;
    const uint32_t pairs_per_blk = x.b_a8 >> 5;
    const auto* xq_u32 = reinterpret_cast<const uint32_t*>(x.xq);
    const uint64_t policy = l2_evict_first_policy();

    float acc_f[NT8][4];
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        acc_f[m8][0] = 0.0f; acc_f[m8][1] = 0.0f;
        acc_f[m8][2] = 0.0f; acc_f[m8][3] = 0.0f;
    }

    if (valid_nt) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            int32_t d[NT8][4];
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                d[m8][0] = 0; d[m8][1] = 0; d[m8][2] = 0; d[m8][3] = 0;
            }
            const uint32_t kt_blk = b * (pairs_per_blk << 1);
            TileRegs<C> re_cur = fetch_tile_regs<C>(w, nt, kt_blk + 0u, lane, policy);
            TileRegs<C> ro_cur = fetch_tile_regs<C>(w, nt, kt_blk + 1u, lane, policy);
            #pragma unroll 1
            for (uint32_t p = 0u; p < pairs_per_blk; ++p) {
                const uint32_t kt_even = kt_blk + (p << 1);
                const uint32_t kt_odd = kt_even + 1u;
                TileRegs<C> re_nxt{0u, 0u}, ro_nxt{0u, 0u};
                if (p + 1u < pairs_per_blk) {
                    re_nxt = fetch_tile_regs<C>(w, nt, kt_even + 2u, lane, policy);
                    ro_nxt = fetch_tile_regs<C>(w, nt, kt_odd + 2u, lane, policy);
                }
                uint32_t a0, a1, a2, a3;
                decode_tile_regs<C>(re_cur, lane, a0, a1);
                decode_tile_regs<C>(ro_cur, lane, a2, a3);

                #pragma unroll
                for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                    const uint32_t tok_b = t_base + m8 * 8u + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_b < M) {
                        const uint32_t* xrow = xq_u32 + static_cast<size_t>(tok_b) * k_words;
                        b0 = __ldg(xrow + kt_even * 4u + t);
                        b1 = __ldg(xrow + kt_odd * 4u + t);
                    }
                    hdlab::row8::mma_m16n8k32_s8(d[m8], a0, a1, a2, a3, b0, b1);
                }
                re_cur = re_nxt;
                ro_cur = ro_nxt;
            }
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                const uint32_t tok0 = t_base + m8 * 8u + 2u * t;
                const uint32_t tok1 = tok0 + 1u;
                const float sc0 = (tok0 < M) ? __ldg(x.scales + static_cast<size_t>(tok0) * n_blocks + b) : 0.0f;
                const float sc1 = (tok1 < M) ? __ldg(x.scales + static_cast<size_t>(tok1) * n_blocks + b) : 0.0f;
                acc_f[m8][0] = __fadd_rn(acc_f[m8][0], __fmul_rn(sc0, __int2float_rn(d[m8][0])));
                acc_f[m8][1] = __fadd_rn(acc_f[m8][1], __fmul_rn(sc1, __int2float_rn(d[m8][1])));
                acc_f[m8][2] = __fadd_rn(acc_f[m8][2], __fmul_rn(sc0, __int2float_rn(d[m8][2])));
                acc_f[m8][3] = __fadd_rn(acc_f[m8][3], __fmul_rn(sc1, __int2float_rn(d[m8][3])));
            }
        }
    }

    __shared__ float smem_tile[8][M_CTA];

    const uint32_t r0 = nt * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const float sr0 = valid_nt ? __ldg(w.s_row + r0) : 0.0f;
    const float sr1 = valid_nt ? __ldg(w.s_row + r1) : 0.0f;
    const uint32_t r_base = chunk * M_CTA;

    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        const uint32_t tok0 = t_base + m8 * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        const float wsum0 = (tok0 < M) ? x.weighted_sum[tok0] : 0.0f;
        const float wsum1 = (tok1 < M) ? x.weighted_sum[tok1] : 0.0f;
        const float c0 = __fmul_rn(eff_c, wsum0);
        const float c1 = __fmul_rn(eff_c, wsum1);

        const float y0 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][0], c0), w.unit), sr0);
        const float y1 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][1], c1), w.unit), sr0);
        const float y2 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][2], c0), w.unit), sr1);
        const float y3 = __fmul_rn(__fmul_rn(__fsub_rn(acc_f[m8][3], c1), w.unit), sr1);

        if (w.rot_out <= 1u || w.rot_out > M_CTA) {
            if (valid_nt) {
                if (tok0 < M) {
                    write_matrix_elem(out, tok0, r0, y0);
                    write_matrix_elem(out, tok0, r1, y2);
                }
                if (tok1 < M) {
                    write_matrix_elem(out, tok1, r0, y1);
                    write_matrix_elem(out, tok1, r1, y3);
                }
            }
        } else {
            if (valid_nt) {
                smem_tile[2u * t + 0u][wn * 16u + g]      = y0;
                smem_tile[2u * t + 1u][wn * 16u + g]      = y1;
                smem_tile[2u * t + 0u][wn * 16u + g + 8u] = y2;
                smem_tile[2u * t + 1u][wn * 16u + g + 8u] = y3;
            } else {
                smem_tile[2u * t + 0u][wn * 16u + g]      = 0.0f;
                smem_tile[2u * t + 1u][wn * 16u + g]      = 0.0f;
                smem_tile[2u * t + 0u][wn * 16u + g + 8u] = 0.0f;
                smem_tile[2u * t + 1u][wn * 16u + g + 8u] = 0.0f;
            }
            const float inv = rsqrtf(static_cast<float>(w.rot_out));
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t tok = t_base + m8 * 8u + j;
                if (tok >= M) break;
                cta_fwht_out128(smem_tile[j], tid, w.rot_out);
                if (tid < M_CTA) {
                    const uint32_t r = r_base + tid;
                    if (r < w.rows) {
                        float y = __fmul_rn(smem_tile[j][tid], inv);
                        y = apply_sign_bit(y, w.out_signs, r);
                        write_matrix_elem(out, tok, r, y);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ============================================================================
// 3. Unrotated A16 Linear Kernel (rot_in == 1, FORMAT.md section 4)
// ============================================================================
__device__ __forceinline__ float dot4_s8_f4(uint32_t packed_s8, float4 xv, float eff_c) {
    const float w0 = __fsub_rn(__int2float_rn(static_cast<int>(static_cast<int8_t>(packed_s8 & 0xFFu))), eff_c);
    const float w1 = __fsub_rn(__int2float_rn(static_cast<int>(static_cast<int8_t>((packed_s8 >> 8) & 0xFFu))), eff_c);
    const float w2 = __fsub_rn(__int2float_rn(static_cast<int>(static_cast<int8_t>((packed_s8 >> 16) & 0xFFu))), eff_c);
    const float w3 = __fsub_rn(__int2float_rn(static_cast<int>(static_cast<int8_t>((packed_s8 >> 24) & 0xFFu))), eff_c);
    float s = __fmul_rn(w0, xv.x);
    s = __fadd_rn(s, __fmul_rn(w1, xv.y));
    s = __fadd_rn(s, __fmul_rn(w2, xv.z));
    s = __fadd_rn(s, __fmul_rn(w3, xv.w));
    return s;
}

template<Code C>
__global__ __launch_bounds__(256, 4)
void linear_a16_kernel(const __grid_constant__ Fitq20Weight w, MatrixView input, MatrixView out) {
    constexpr float eff_c = effective_centre(C);
    const uint32_t chunk = blockIdx.x;
    const uint32_t row_m = blockIdx.y;
    if (row_m >= input.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wn = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t nt = chunk * 8u + wn;
    const uint32_t n_tiles = w.rows >> 4;
    const bool valid_nt = (nt < n_tiles);

    const uint32_t k_tiles = w.cols >> 4;
    const uint64_t policy = l2_evict_first_policy();
    float dot0 = 0.0f;
    float dot1 = 0.0f;

    if (valid_nt) {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const TileRegs<C> r = fetch_tile_regs<C>(w, nt, kt, lane, policy);
            uint32_t a0, a1;
            decode_tile_regs<C>(r, lane, a0, a1);
            const float4 xv = load_signed_input4(input, row_m, kt * 4u + t, nullptr);
            dot0 = __fadd_rn(dot0, dot4_s8_f4(a0, xv, eff_c));
            dot1 = __fadd_rn(dot1, dot4_s8_f4(a1, xv, eff_c));
        }
        dot0 = __fadd_rn(dot0, __shfl_xor_sync(0xffffffffu, dot0, 1));
        dot0 = __fadd_rn(dot0, __shfl_xor_sync(0xffffffffu, dot0, 2));
        dot1 = __fadd_rn(dot1, __shfl_xor_sync(0xffffffffu, dot1, 1));
        dot1 = __fadd_rn(dot1, __shfl_xor_sync(0xffffffffu, dot1, 2));
    }

    __shared__ float smem_out[M_CTA];
    const uint32_t r_base = chunk * M_CTA;
    if (w.rot_out <= 1u || w.rot_out > M_CTA) {
        if (t == 0u && valid_nt) {
            const uint32_t r0 = nt * 16u + g;
            const uint32_t r1 = r0 + 8u;
            write_matrix_elem(out, row_m, r0, __fmul_rn(__fmul_rn(dot0, w.unit), __ldg(w.s_row + r0)));
            write_matrix_elem(out, row_m, r1, __fmul_rn(__fmul_rn(dot1, w.unit), __ldg(w.s_row + r1)));
        }
        return;
    }

    if (t == 0u) {
        if (valid_nt) {
            const uint32_t r0 = nt * 16u + g;
            const uint32_t r1 = r0 + 8u;
            smem_out[wn * 16u + g] = __fmul_rn(__fmul_rn(dot0, w.unit), __ldg(w.s_row + r0));
            smem_out[wn * 16u + g + 8u] = __fmul_rn(__fmul_rn(dot1, w.unit), __ldg(w.s_row + r1));
        } else {
            smem_out[wn * 16u + g] = 0.0f;
            smem_out[wn * 16u + g + 8u] = 0.0f;
        }
    }
    cta_fwht_out128(smem_out, tid, w.rot_out);
    if (tid < M_CTA) {
        const uint32_t r = r_base + tid;
        if (r < w.rows) {
            float y = __fmul_rn(smem_out[tid], rsqrtf(static_cast<float>(w.rot_out)));
            y = apply_sign_bit(y, w.out_signs, r);
            write_matrix_elem(out, row_m, r, y);
        }
    }
}

// Fast BF16 Tensor Core A16 kernel for row-major plain8 (rot_in=1, rot_out<=1).
// Every int8 weight in [-128, 127] converts bit-exactly to BF16 (0 ULP error) and accumulates
// in FP32 via mma.sync.aligned.m16n8k16. Shares one coalesced uint4 weight load across all
// 8*NT8 rows in the tile (up to 16x less DRAM traffic than per-row linear_a16_kernel!).
__device__ __forceinline__ uint4 a16_ld_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void unpack_u8x4_to_bf16x2(uint32_t packed_u8, uint32_t& b01, uint32_t& b23) {
    const uint32_t su = packed_u8 ^ 0x80808080u;
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(
        __int2float_rn(static_cast<int>(static_cast<int8_t>(su & 0xFFu))),
        __int2float_rn(static_cast<int>(static_cast<int8_t>((su >> 8) & 0xFFu))));
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(
        __int2float_rn(static_cast<int>(static_cast<int8_t>((su >> 16) & 0xFFu))),
        __int2float_rn(static_cast<int>(static_cast<int8_t>((su >> 24) & 0xFFu))));
    b01 = *reinterpret_cast<const uint32_t*>(&p0);
    b23 = *reinterpret_cast<const uint32_t*>(&p1);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(float (&d)[4],
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<uint32_t NT8, uint32_t WK>
__global__ __launch_bounds__(128 * WK, (WK == 1u) ? 4 : ((WK == 2u) ? 2 : 1))
void linear_a16_plain8_tc_kernel(const __grid_constant__ Fitq20Weight w, MatrixView input, MatrixView out) {
    static_assert(NT8 == 1u || NT8 == 2u);
    static_assert(WK == 1u || WK == 2u || WK == 4u);

    const uint32_t tid = threadIdx.x;
    const uint32_t ltid = (WK == 1u) ? tid : (tid & 127u);
    const uint32_t wk = (WK == 1u) ? 0u : (tid >> 7);
    const uint32_t wn = ltid >> 5;
    const uint32_t lane = ltid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    const uint32_t nc = blockIdx.x;
    const uint32_t m_base = blockIdx.y * (8u * NT8);
    const uint32_t M = input.rows;
    const uint32_t r0 = nc * 64u + wn * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r = (r0 < w.rows);
    const uint32_t k_chunks = w.cols >> 6;

    float acc[NT8][4];
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        acc[m8][0] = 0.0f; acc[m8][1] = 0.0f;
        acc[m8][2] = 0.0f; acc[m8][3] = 0.0f;
    }

    const uint8_t* w_row0 = valid_r
        ? (static_cast<const uint8_t*>(w.data) + size_t(r0) * w.cols + size_t(wk) * 64u + t * 16u)
        : nullptr;
    const uint8_t* w_row1 = valid_r
        ? (static_cast<const uint8_t*>(w.data) + size_t(r1) * w.cols + size_t(wk) * 64u + t * 16u)
        : nullptr;
    const uint8_t* x_base = static_cast<const uint8_t*>(input.data);
    const uint8_t* x_ptr0 = (m_base + g < M)
        ? (x_base + size_t(m_base + g) * input.stride_bytes + size_t(wk) * 128u + t * 32u)
        : nullptr;
    const uint8_t* x_ptr1 = (NT8 == 2u && (m_base + 8u + g) < M)
        ? (x_base + size_t(m_base + 8u + g) * input.stride_bytes + size_t(wk) * 128u + t * 32u)
        : nullptr;

    if (wk < k_chunks) {
        #pragma unroll 1
        for (uint32_t kc = wk; kc < k_chunks; kc += WK) {
            const bool has_next = (kc + WK < k_chunks);
            const uint4 w0 = w_row0 ? a16_ld_nc_v4(w_row0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = w_row1 ? a16_ld_nc_v4(w_row1) : make_uint4(0u, 0u, 0u, 0u);
            if (has_next && w_row0) {
                w_row0 += size_t(WK) * 64u;
                w_row1 += size_t(WK) * 64u;
            }
            const uint4 x0a = x_ptr0 ? a16_ld_nc_v4(x_ptr0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0b = x_ptr0 ? a16_ld_nc_v4(x_ptr0 + 16u) : make_uint4(0u, 0u, 0u, 0u);
            if (has_next && x_ptr0) x_ptr0 += size_t(WK) * 128u;
            uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
            if constexpr (NT8 == 2u) {
                if (x_ptr1) {
                    x1a = a16_ld_nc_v4(x_ptr1);
                    x1b = a16_ld_nc_v4(x_ptr1 + 16u);
                    if (has_next) x_ptr1 += size_t(WK) * 128u;
                }
            }
            auto step_sub = [&](uint32_t pw0, uint32_t pw1,
                                uint32_t bx0, uint32_t bx1,
                                uint32_t bx0_1, uint32_t bx1_1) {
                uint32_t a0, a1, a2, a3;
                unpack_u8x4_to_bf16x2(pw0, a0, a2);
                unpack_u8x4_to_bf16x2(pw1, a1, a3);
                mma_m16n8k16_bf16_f32(acc[0], a0, a1, a2, a3, bx0, bx1);
                if constexpr (NT8 == 2u) {
                    mma_m16n8k16_bf16_f32(acc[1], a0, a1, a2, a3, bx0_1, bx1_1);
                }
            };
            step_sub(w0.x, w1.x, x0a.x, x0a.y, x1a.x, x1a.y);
            step_sub(w0.y, w1.y, x0a.z, x0a.w, x1a.z, x1a.w);
            step_sub(w0.z, w1.z, x0b.x, x0b.y, x1b.x, x1b.y);
            step_sub(w0.w, w1.w, x0b.z, x0b.w, x1b.z, x1b.w);
        }
    }

    if constexpr (WK > 1u) {
        __shared__ float red[WK - 1u][128][NT8 * 4u];
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                red[wk - 1u][ltid][m8 * 4u + 0u] = acc[m8][0];
                red[wk - 1u][ltid][m8 * 4u + 1u] = acc[m8][1];
                red[wk - 1u][ltid][m8 * 4u + 2u] = acc[m8][2];
                red[wk - 1u][ltid][m8 * 4u + 3u] = acc[m8][3];
            }
        }
        __syncthreads();
        if (wk != 0u) return;
        #pragma unroll
        for (uint32_t k = 0u; k < WK - 1u; ++k) {
            #pragma unroll
            for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
                acc[m8][0] = __fadd_rn(acc[m8][0], red[k][ltid][m8 * 4u + 0u]);
                acc[m8][1] = __fadd_rn(acc[m8][1], red[k][ltid][m8 * 4u + 1u]);
                acc[m8][2] = __fadd_rn(acc[m8][2], red[k][ltid][m8 * 4u + 2u]);
                acc[m8][3] = __fadd_rn(acc[m8][3], red[k][ltid][m8 * 4u + 3u]);
            }
        }
    }

    if (!valid_r) return;
    const float sr0 = __fmul_rn(w.unit, __ldg(w.s_row + r0));
    const float sr1 = __fmul_rn(w.unit, __ldg(w.s_row + r1));
    #pragma unroll
    for (uint32_t m8 = 0u; m8 < NT8; ++m8) {
        const uint32_t tok0 = m_base + m8 * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
            write_matrix_elem(out, tok0, r0, __fmul_rn(acc[m8][0], sr0));
            write_matrix_elem(out, tok0, r1, __fmul_rn(acc[m8][2], sr1));
        }
        if (tok1 < M) {
            write_matrix_elem(out, tok1, r0, __fmul_rn(acc[m8][1], sr0));
            write_matrix_elem(out, tok1, r1, __fmul_rn(acc[m8][3], sr1));
        }
    }
}

// Device lambdas cannot be instantiated by the host launch dispatcher.
template<unsigned I = 0, class Fn>
__device__ __forceinline__ DispatchStatus dispatch_tile(Code code, Fn&& fn) {
    if (code == static_cast<Code>(I)) return fn.template operator()<static_cast<Code>(I)>();
    if constexpr (I < static_cast<unsigned>(Code::plain8))
        return dispatch_tile<I + 1>(code, fn);
    return DispatchStatus::Invalid;
}

template<class Fn>
DispatchStatus dispatch_code(Code c, Fn&& fn) {
    switch (c) {
    case Code::fq0p5:  return fn.template operator()<Code::fq0p5>();
    case Code::fq0p75: return fn.template operator()<Code::fq0p75>();
    case Code::fq1:    return fn.template operator()<Code::fq1>();
    case Code::fq1p25: return fn.template operator()<Code::fq1p25>();
    case Code::fq1p5:  return fn.template operator()<Code::fq1p5>();
    case Code::fq1p75: return fn.template operator()<Code::fq1p75>();
    case Code::fq2:    return fn.template operator()<Code::fq2>();
    case Code::fq2p5:  return fn.template operator()<Code::fq2p5>();
    case Code::fq3:    return fn.template operator()<Code::fq3>();
    case Code::fq3p5:  return fn.template operator()<Code::fq3p5>();
    case Code::fq4:    return fn.template operator()<Code::fq4>();
    case Code::fq4p5:  return fn.template operator()<Code::fq4p5>();
    case Code::fq5:    return fn.template operator()<Code::fq5>();
    case Code::fq5p5:  return fn.template operator()<Code::fq5p5>();
    case Code::fq6:    return fn.template operator()<Code::fq6>();
    case Code::plain8: return fn.template operator()<Code::plain8>();
    default:           return DispatchStatus::Invalid;
    }
}

MatrixView stage_wide_out(const Fitq20Weight& w, MatrixView out,
                          void* f32_scratch, uint64_t f32_scratch_bytes) {
    if (w.rot_out > M_CTA && out.dtype == Dtype::Bf16 && f32_scratch) {
        const uint64_t need = static_cast<uint64_t>(out.rows) * out.columns * sizeof(float);
        if (f32_scratch_bytes >= need) {
            return MatrixView{f32_scratch, need, static_cast<uint64_t>(out.columns) * sizeof(float),
                              out.rows, out.columns, 16u, Dtype::F32};
        }
    }
    return out;
}

inline bool aligned_vec4_view(const MatrixView& v) {
    const uintptr_t align = (v.dtype == Dtype::Bf16) ? 8u : 16u;
    return v.data != nullptr &&
           (reinterpret_cast<uintptr_t>(v.data) & (align - 1u)) == 0u &&
           (v.stride_bytes & (align - 1u)) == 0u;
}

inline bool valid_rht_rows(const RhtA8Rows& x) {
    return x.rows > 0u && x.cols > 0u &&
           x.xq != nullptr && x.scales != nullptr && x.weighted_sum != nullptr &&
           (reinterpret_cast<uintptr_t>(x.xq) & 3u) == 0u &&
           (reinterpret_cast<uintptr_t>(x.scales) & 3u) == 0u &&
           (reinterpret_cast<uintptr_t>(x.weighted_sum) & 3u) == 0u &&
           x.b_a8 >= 16u && (x.b_a8 % 16u) == 0u && x.b_a8 <= 131072u &&
           (x.cols % x.b_a8) == 0u && x.num_blocks == (x.cols / x.b_a8);
}

inline bool valid_matrix_view(const MatrixView& v, uint32_t exp_rows, uint32_t exp_cols) {
    if (!v.data || v.rows == 0u || v.columns == 0u ||
        v.rows != exp_rows || v.columns != exp_cols) return false;
    if (v.dtype != Dtype::Bf16 && v.dtype != Dtype::F32) return false;
    const uint64_t elem_b = (v.dtype == Dtype::Bf16) ? 2ull : 4ull;
    if ((reinterpret_cast<uintptr_t>(v.data) & (elem_b - 1ull)) != 0u ||
        (v.stride_bytes & (elem_b - 1ull)) != 0ull) return false;
    const uint64_t row_bytes = uint64_t(v.columns) * elem_b;
    if (v.stride_bytes < row_bytes || v.bytes < row_bytes) return false;
    if (v.rows > 1u && uint64_t(v.rows - 1u) > (v.bytes - row_bytes) / v.stride_bytes) return false;
    return true;
}

inline DispatchStatus preflight_rot_out_wide(const Fitq20Weight& w, const MatrixView& src_in,
                                             const MatrixView& dst_out) {
    if (w.rot_out <= M_CTA) return DispatchStatus::Ok;
    if (w.rot_out > 8192u || (w.rot_out & (w.rot_out - 1u)) != 0u || (w.rows % w.rot_out) != 0u)
        return DispatchStatus::Unsupported;
    if (dst_out.rows == 0u || dst_out.rows > 65535u) return DispatchStatus::Unsupported;
    if (!aligned_vec4_view(src_in) || !aligned_vec4_view(dst_out)) return DispatchStatus::Unsupported;
    return DispatchStatus::Ok;
}

DispatchStatus maybe_rot_out_wide(const Fitq20Weight& w, MatrixView src_in, MatrixView dst_out, cudaStream_t st) {
    const auto pre = preflight_rot_out_wide(w, src_in, dst_out);
    if (pre != DispatchStatus::Ok || w.rot_out <= M_CTA) return pre;
    const uint32_t blks = w.rows / w.rot_out;
    const size_t smem = static_cast<size_t>(w.rot_out) * sizeof(float);
    apply_rot_out_wide_kernel<<<dim3(blks, dst_out.rows, 1u), 256u, smem, st>>>(src_in, dst_out, w.out_signs, w.rot_out);
    return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
}

#include "quant/fitq20/fitq20_sm80.cuh"
#ifdef HDLAB_ENABLE_FITQ20_MOE
#include "quant/fitq20/fitq_independent.cuh"
#include "quant/fitq20/fitq_split.cuh"
#endif

} // namespace gpu

static bool ranges_overlap(const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a_bytes == 0ull || b_bytes == 0ull) return false;
    if (a0 > UINTPTR_MAX - a_bytes || b0 > UINTPTR_MAX - b_bytes) return true;
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a_bytes);
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b_bytes);
    return (a0 < b1) && (b0 < a1);
}

DispatchStatus repack_packed_kstrip_sm80(const void* src_strip, void* dst_sm80,
                                         Code code, uint32_t rows, uint32_t cols,
                                         uint32_t kc_start, uint32_t kc_count, void* stream_ptr) {
    if (!src_strip || !dst_sm80 || code == Code::plain8 || !can_repack_sm80(code, rows, cols))
        return DispatchStatus::Invalid;
    // Require natural packet alignment on src (16B for v4 codes, 8B for v2 codes) and 16B on dst.
    const bool is_v2_code = (code == Code::fq0p75 || code == Code::fq1p25 || code == Code::fq1p75);
    const uintptr_t src_align_mask = is_v2_code ? 7u : 15u;
    if ((reinterpret_cast<uintptr_t>(src_strip) & src_align_mask) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_sm80) & 15u) != 0u)
        return DispatchStatus::Invalid;
    const uint32_t k_chunks = cols >> 6;
    if (kc_count == 0u || kc_start > k_chunks || kc_count > k_chunks - kc_start)
        return DispatchStatus::Invalid;
    const uint64_t tile_b = static_cast<uint64_t>(tile_words(code)) * 4ull;
    const uint64_t src_bytes = static_cast<uint64_t>(kc_count) * 4ull * (rows >> 4) * tile_b;
    const uint64_t dst_bytes = static_cast<uint64_t>(k_chunks) * 4ull * (rows >> 4) * tile_b;
    if (ranges_overlap(src_strip, src_bytes, dst_sm80, dst_bytes))
        return DispatchStatus::Invalid;
    auto st = static_cast<cudaStream_t>(stream_ptr);
    const uint32_t full_nc = rows >> 7;
    const bool has_tail = (rows & 127u) == 64u;
    const uint32_t lanes_total = full_nc * 32u + (has_tail ? 16u : 0u);
    auto launch = [&]<Code C>() -> DispatchStatus {
        if constexpr (C == Code::plain8) {
            return DispatchStatus::Invalid;
        } else {
            const uint64_t total = uint64_t(kc_count) * gpu::sm80::packet_count<C>() * lanes_total;
            const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
            gpu::sm80::repack_packed_kstrip_kernel<C><<<blocks, 256u, 0, st>>>(
                static_cast<const uint32_t*>(src_strip), static_cast<uint8_t*>(dst_sm80),
                rows, cols, kc_start, kc_count);
            return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
        }
    };
    return gpu::dispatch_code(code, launch);
}

DispatchStatus repack_plain8_nstrip_sm80(const void* src_strip, void* dst_sm80,
                                         uint32_t rows, uint32_t cols,
                                         uint32_t nc_start, uint32_t nc_count, void* stream_ptr) {
    if (!src_strip || !dst_sm80 || !can_repack_sm80(Code::plain8, rows, cols))
        return DispatchStatus::Invalid;
    // Require 16B alignment on both src and dst (uint4 loads/stores & cp.async).
    if ((reinterpret_cast<uintptr_t>(src_strip) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_sm80) & 15u) != 0u)
        return DispatchStatus::Invalid;
    const uint32_t n_chunks = (rows + 127u) >> 7;
    if (nc_count == 0u || nc_start >= n_chunks || nc_count > n_chunks - nc_start)
        return DispatchStatus::Invalid;
    const uint32_t rows_strip = std::min(rows - nc_start * 128u, nc_count * 128u);
    const uint64_t src_bytes = static_cast<uint64_t>(rows_strip) * cols;
    const uint64_t dst_bytes = static_cast<uint64_t>(rows) * cols;
    if (ranges_overlap(src_strip, src_bytes, dst_sm80, dst_bytes))
        return DispatchStatus::Invalid;
    auto st = static_cast<cudaStream_t>(stream_ptr);
    const uint64_t total = uint64_t(cols >> 6) * 16ull * (rows_strip >> 2);
    const uint32_t blocks = static_cast<uint32_t>((total + 255ull) / 256ull);
    gpu::sm80::repack_plain8_nstrip_kernel<<<blocks, 256u, 0, st>>>(
        static_cast<const uint8_t*>(src_strip), static_cast<uint8_t*>(dst_sm80),
        rows, cols, nc_start, nc_count);
    return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
}

DispatchStatus repack_to_sm80(const void* src_canonical, void* dst_sm80,
                              Code code, uint32_t rows, uint32_t cols, void* stream_ptr) {
    if (code == Code::plain8) {
        return repack_plain8_nstrip_sm80(src_canonical, dst_sm80, rows, cols, 0u, (rows + 127u) >> 7, stream_ptr);
    }
    return repack_packed_kstrip_sm80(src_canonical, dst_sm80, code, rows, cols, 0u, cols >> 6, stream_ptr);
}

#ifdef HDLAB_ENABLE_FITQ20_MOE
// Set before engine initialization and keep constant across graph capture/replay.
static bool deterministic_moe() {
    static const bool enabled = [] {
        const char* env = std::getenv("HDLAB_FITQ20_DETERMINISTIC_MOE");
        return env && *env == '1';
    }();
    return enabled;
}
static bool init_m1_residency(M1Residency& m1);

bool configure_reuse();
#endif

DispatchStatus init_gpu() {
#ifdef HDLAB_ENABLE_FITQ20_MOE
    if (!configure_reuse()) return DispatchStatus::Invalid;
    if (!init_m1_residency(decode_policy.m1)) return DispatchStatus::Invalid;
    int resident = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, gpu::split_product<Code::plain8, 1>,
                                                      256, 0) != cudaSuccess || resident < 1)
        return DispatchStatus::Invalid;
    decode_policy.resident = unsigned(resident);
#endif
    auto cfg = [](const void* fn, size_t smem = 0u) -> bool {
        return configure_sm80_kernel_attrs(fn, smem) == cudaSuccess;
    };
    auto cfg_stream = [](const void* fn, int carveout = 25) -> bool {
        return fn && cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) == cudaSuccess;
    };
    if (!cfg(reinterpret_cast<const void*>(gpu::rht_a8_fast128_kernel<false>)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_512_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_512_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_4096_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_512_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_512_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_wide_kernel<false>)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_wide_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_whole_token_kernel<false>)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_fast128_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_wide_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_wide_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::reduce_chunk_wsum_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::apply_rot_out_wide_kernel)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<1u, 1u>)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<1u, 2u>)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<1u, 4u>)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<2u, 1u>)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<2u, 2u>)) ||
        !cfg_stream(reinterpret_cast<const void*>(gpu::linear_a16_plain8_tc_kernel<2u, 4u>))) {
        return DispatchStatus::Invalid;
    }
    auto cfg_code = [&]<Code C>() -> DispatchStatus {
        const bool ok =
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 4u, 1u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 4u, 2u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 4u, 4u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 8u, 1u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 8u, 2u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::gemv_a8_kernel<C, 8u, 4u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::imma_a8_group_kernel<C, 1u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::imma_a8_group_kernel<C, 2u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::imma_a8_kernel<C, 16u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::imma_a8_kernel<C, 32u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::linear_a16_kernel<C>)) &&
            cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 1u, 1u>)) &&
            cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 2u, 1u>)) &&
            cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 4u, 1u>)) &&
            cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 1u, 2u>)) &&
            cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 2u, 2u>)) &&
            cfg(reinterpret_cast<const void*>(gpu::sm80::prefill_imma_sm80_kernel<C, 32u>));
        if constexpr (geometry(C).W <= 32u) {
            if (!ok || !cfg_stream(reinterpret_cast<const void*>(gpu::sm80::stream_imma_sm80_kernel<C, 4u, 2u>)))
                return DispatchStatus::Invalid;
        }
        if constexpr (geometry(C).W > 48u) {
            if (!ok || !cfg(reinterpret_cast<const void*>(gpu::sm80::prefill_imma_sm80_kernel<C, 64u>)))
                return DispatchStatus::Invalid;
        }
        if constexpr (geometry(C).W <= 48u) {
            if (!ok || !cfg(reinterpret_cast<const void*>(gpu::sm80::prefill_imma_sm80_block_kernel<C, 64u>)))
                return DispatchStatus::Invalid;
        }
        if constexpr (geometry(C).W <= 28u) {
            if (!ok || !cfg(reinterpret_cast<const void*>(gpu::sm80::prefill_imma_sm80_block_kernel<C, 128u>)))
                return DispatchStatus::Invalid;
        }
        return ok ? DispatchStatus::Ok : DispatchStatus::Invalid;
    };
    for (uint32_t ci = 0u; ci <= static_cast<uint32_t>(Code::plain8); ++ci) {
        if (gpu::dispatch_code(static_cast<Code>(ci), cfg_code) != DispatchStatus::Ok)
            return DispatchStatus::Invalid;
    }
    return DispatchStatus::Ok;
}

DispatchStatus prequant_rht_a8(MatrixView input, const uint32_t* sign_in, uint32_t rot_in,
                               uint32_t b_a8, Workspace scratch, RhtA8Rows& out) {
    if (!input.data || !input.rows || !input.columns) return DispatchStatus::Invalid;
    if (input.dtype != Dtype::F32 && input.dtype != Dtype::Bf16) return DispatchStatus::Unsupported;
    if (rot_in == 0u || (rot_in & (rot_in - 1u)) != 0u || (input.columns % rot_in) != 0u)
        return DispatchStatus::Invalid;
    if (rot_in > 8192u) return DispatchStatus::Unsupported;
    const bool whole_token = (b_a8 == 0u || b_a8 == input.columns);
    if (whole_token) b_a8 = input.columns;
    if (b_a8 < 16u || (b_a8 % 16u) != 0u || (input.columns % b_a8) != 0u) return DispatchStatus::Invalid;
    if (b_a8 > 131072u || (!whole_token && ((b_a8 & (b_a8 - 1u)) != 0u || b_a8 > 8192u)))
        return DispatchStatus::Unsupported;
    // Consume only an exact signed basis and a contiguous subview. The
    // submitting scope clears the binding when the activation is overwritten.
#ifdef HDLAB_ENABLE_FITQ20_MOE
    const auto& cache = decode_policy.prepacked;
    if (decode_policy.source && input.dtype == Dtype::Bf16 && b_a8 == 128 &&
        input.columns == cache.cols && sign_in == decode_policy.signs && rot_in == decode_policy.rotation &&
        input.stride_bytes == 2ull * input.columns && input.rows <= cache.rows) {
        const auto offset = uintptr_t(input.data) - uintptr_t(decode_policy.source);
        if (offset <= (cache.rows - input.rows) * input.stride_bytes && !(offset % input.stride_bytes)) {
            out = a8_row(cache, unsigned(offset / input.stride_bytes), input.columns, 128);
            out.rows = input.rows;
            ++decode_policy.prepacked_hits;
            return DispatchStatus::Ok;
        }
    }
#endif
    if (!bind_rht_workspace(scratch, input.rows, input.columns, b_a8, out))
        return DispatchStatus::Capacity;

    auto st = static_cast<cudaStream_t>(scratch.stream);
    if (rot_in <= 128u && b_a8 == 128u) {
        gpu::rht_a8_fast128_kernel<<<input.rows, 256u, 0, st>>>(input, sign_in, rot_in, out);
    } else if (rot_in == 512u && b_a8 == 128u && (input.columns & 511u) == 0u) {
        const uint32_t n_chunks = input.columns >> 9;
        const uint64_t base_used = rht_workspace_bytes(input.rows, input.columns, b_a8);
        const uint64_t cws_b = ((uint64_t(input.rows) * n_chunks * sizeof(float)) + 255ull) & ~255ull;
        if (n_chunks > 1u && input.rows < 28u && scratch.bytes >= base_used + cws_b) {
            auto* cws = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data) + base_used);
            gpu::rht_a8_512_multicta_kernel<<<dim3(n_chunks, input.rows, 1u), 32u, 0, st>>>(input, sign_in, out, cws);
            gpu::reduce_chunk_wsum_kernel<<<input.rows, 32u, 0, st>>>(cws, n_chunks, out.weighted_sum);
        } else {
            gpu::rht_a8_512_kernel<<<input.rows, 256u, 0, st>>>(input, sign_in, out);
        }
    } else if (rot_in == 4096u && b_a8 == 128u && input.columns == 4096u) {
        gpu::rht_a8_4096_kernel<<<input.rows, 256u, 0, st>>>(input, sign_in, out);
    } else if (whole_token && (((b_a8 & (b_a8 - 1u)) != 0u) || b_a8 > 8192u)) {
        const size_t smem = (rot_in > 128u) ? (static_cast<size_t>(rot_in) * sizeof(float)) : 0u;
        gpu::rht_a8_whole_token_kernel<<<input.rows, 256u, smem, st>>>(input, sign_in, rot_in, out);
    } else {
        const uint32_t chunk = (rot_in > b_a8) ? rot_in : b_a8;
        if (chunk > 8192u) return DispatchStatus::Unsupported;
        const size_t smem = static_cast<size_t>(chunk) * sizeof(float);
        const uint32_t n_chunks = input.columns / chunk;
        const uint64_t base_used = rht_workspace_bytes(input.rows, input.columns, b_a8);
        const uint64_t cws_b = ((uint64_t(input.rows) * n_chunks * sizeof(float)) + 255ull) & ~255ull;
        if (n_chunks > 1u && input.rows <= 64u && scratch.bytes >= base_used + cws_b) {
            auto* cws = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data) + base_used);
            gpu::rht_a8_wide_multicta_kernel<<<dim3(n_chunks, input.rows, 1u), 256u, smem, st>>>(
                input, sign_in, rot_in, out, cws);
            gpu::reduce_chunk_wsum_kernel<<<input.rows, 32u, 0, st>>>(cws, n_chunks, out.weighted_sum);
        } else {
            gpu::rht_a8_wide_kernel<<<input.rows, 256u, smem, st>>>(input, sign_in, rot_in, out);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
}

DispatchStatus prequant_clamped_swiglu_rht_a8(const void* gate, const void* up,
                                              uint32_t rows, uint32_t cols, float limit,
                                              const uint32_t* sign_in, uint32_t rot_in,
                                              uint32_t b_a8, Workspace scratch, RhtA8Rows& out) {
    if (!gate || !up || !rows || !cols || !std::isfinite(limit) ||
        ((uintptr_t(gate) | uintptr_t(up)) & 7u)) return DispatchStatus::Invalid;
    if (!b_a8) b_a8 = cols;
    if (!rot_in || (rot_in & (rot_in - 1)) || rot_in > 8192 || cols % rot_in ||
        b_a8 % 16 || cols % b_a8 || b_a8 > 131072 ||
        (b_a8 != cols && (b_a8 > 8192 || (b_a8 & (b_a8 - 1))))) return DispatchStatus::Unsupported;
    if (!bind_rht_workspace(scratch, rows, cols, b_a8, out)) return DispatchStatus::Capacity;
    MatrixView g{const_cast<void*>(gate), 2ull * rows * cols, 2ull * cols, rows, cols, 8, Dtype::Bf16};
    auto u = static_cast<const __nv_bfloat16*>(up);
    auto st = static_cast<cudaStream_t>(scratch.stream);
    if (rot_in <= 128 && b_a8 == 128)
        gpu::rht_a8_fast128_kernel<true><<<rows, 256, 0, st>>>(g, sign_in, rot_in, out, u, limit);
    else if (b_a8 == cols && (b_a8 > 8192 || (b_a8 & (b_a8 - 1))))
        gpu::rht_a8_whole_token_kernel<true><<<rows, 256, rot_in * sizeof(float), st>>>(
            g, sign_in, rot_in, out, u, limit);
    else
        gpu::rht_a8_wide_kernel<true><<<rows, 256, std::max(rot_in, b_a8) * sizeof(float), st>>>(
            g, sign_in, rot_in, out, u, limit);
    return cudaGetLastError() == cudaSuccess ? DispatchStatus::Ok : DispatchStatus::Invalid;
}

DispatchStatus prequant_swiglu_rht_a8(const void* gate_bf16, const void* up_bf16,
                                      uint32_t rows, uint32_t cols,
                                      const uint32_t* sign_in, uint32_t rot_in,
                                      uint32_t b_a8, Workspace scratch, RhtA8Rows& out) {
    if (!gate_bf16 || !up_bf16 || !rows || !cols) return DispatchStatus::Invalid;
    if (rot_in == 0u || (rot_in & (rot_in - 1u)) != 0u || rot_in > 8192u ||
        b_a8 != 128u || (cols % 128u) != 0u || (cols % rot_in) != 0u)
        return DispatchStatus::Unsupported;
    if (!bind_rht_workspace(scratch, rows, cols, b_a8, out)) return DispatchStatus::Capacity;
    auto st = static_cast<cudaStream_t>(scratch.stream);
    if (rot_in <= 128u) {
        gpu::fused_swiglu_rht_a8_fast128_kernel<<<rows, 256u, 0, st>>>(
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(up_bf16),
            sign_in, rot_in, out);
    } else if (rot_in == 512u && (cols & 511u) == 0u) {
        const uint32_t n_chunks = cols >> 9;
        const uint64_t base_used = rht_workspace_bytes(rows, cols, b_a8);
        const uint64_t cws_b = ((uint64_t(rows) * n_chunks * sizeof(float)) + 255ull) & ~255ull;
        if (n_chunks > 1u && rows < 28u && scratch.bytes >= base_used + cws_b) {
            auto* cws = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data) + base_used);
            gpu::fused_swiglu_rht_a8_512_multicta_kernel<<<dim3(n_chunks, rows, 1u), 32u, 0, st>>>(
                static_cast<const __nv_bfloat16*>(gate_bf16),
                static_cast<const __nv_bfloat16*>(up_bf16),
                sign_in, out, cws);
            gpu::reduce_chunk_wsum_kernel<<<rows, 32u, 0, st>>>(cws, n_chunks, out.weighted_sum);
        } else {
            gpu::fused_swiglu_rht_a8_512_kernel<<<rows, 256u, 0, st>>>(
                static_cast<const __nv_bfloat16*>(gate_bf16),
                static_cast<const __nv_bfloat16*>(up_bf16),
                sign_in, out);
        }
    } else {
        const size_t smem = static_cast<size_t>(rot_in) * sizeof(float);
        const uint32_t n_chunks = cols / rot_in;
        const uint64_t base_used = rht_workspace_bytes(rows, cols, b_a8);
        const uint64_t cws_b = ((uint64_t(rows) * n_chunks * sizeof(float)) + 255ull) & ~255ull;
        if (n_chunks > 1u && rows <= 64u && scratch.bytes >= base_used + cws_b) {
            auto* cws = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data) + base_used);
            gpu::fused_swiglu_rht_a8_wide_multicta_kernel<<<dim3(n_chunks, rows, 1u), 256u, smem, st>>>(
                static_cast<const __nv_bfloat16*>(gate_bf16),
                static_cast<const __nv_bfloat16*>(up_bf16),
                sign_in, rot_in, out, cws);
            gpu::reduce_chunk_wsum_kernel<<<rows, 32u, 0, st>>>(cws, n_chunks, out.weighted_sum);
        } else {
            gpu::fused_swiglu_rht_a8_wide_kernel<<<rows, 256u, smem, st>>>(
                static_cast<const __nv_bfloat16*>(gate_bf16),
                static_cast<const __nv_bfloat16*>(up_bf16),
                sign_in, rot_in, out);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
}

DispatchStatus linear_prequant(const RhtA8Rows& x, const Fitq20Weight& w, MatrixView output,
                               void* stream_ptr, unsigned sms,
                               void* f32_out_scratch, uint64_t f32_out_scratch_bytes) {
    if (!w.valid() || !gpu::valid_rht_rows(x) || !output.data) return DispatchStatus::Invalid;
    if (x.cols != w.cols || output.rows != x.rows || output.columns != w.rows)
        return DispatchStatus::Invalid;
    if (output.dtype != Dtype::Bf16 && output.dtype != Dtype::F32)
        return DispatchStatus::Unsupported;

    if (w.rot_out > 1u && ((w.rot_out & (w.rot_out - 1u)) != 0u || (w.rows % w.rot_out) != 0u))
        return DispatchStatus::Invalid;
    auto st = static_cast<cudaStream_t>(stream_ptr);
    const uint64_t n_chunks128_u64 = (uint64_t(w.rows) + gpu::M_CTA - 1ull) / gpu::M_CTA;
    const uint64_t n_chunks64_u64 = (uint64_t(w.rows) + 63ull) / 64ull;
    if (n_chunks128_u64 > 0xFFFFFFFFull || n_chunks64_u64 > 0xFFFFFFFFull)
        return DispatchStatus::Unsupported;
    const uint32_t n_chunks128 = static_cast<uint32_t>(n_chunks128_u64);
    const uint32_t n_chunks64 = static_cast<uint32_t>(n_chunks64_u64);
    const uint32_t M = x.rows;
    const bool onesided = (w.rot_out <= 1u || w.rot_out > gpu::M_CTA);
    if (w.layout > 1u) return DispatchStatus::Unsupported;
    if (!gpu::valid_matrix_view(output, x.rows, w.rows)) return DispatchStatus::Invalid;
    const MatrixView proj_out = gpu::stage_wide_out(w, output, f32_out_scratch, f32_out_scratch_bytes);
    const auto rot_pre = gpu::preflight_rot_out_wide(w, proj_out, output);
    if (rot_pre != DispatchStatus::Ok) return rot_pre;

    if (w.layout == 1u) {
        if (!can_repack_sm80(w.code, w.rows, w.cols) || x.b_a8 != 128u ||
            (reinterpret_cast<uintptr_t>(w.data) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(x.xq) & 15u) != 0u)
            return DispatchStatus::Invalid;
        gpu::GroupLaunch grp{};
        grp.tab.count = 1u;
        grp.tab.segments[0] = {w, proj_out};
        grp.chunk_end[0] = n_chunks128;
#ifdef HDLAB_ENABLE_FITQ20_MOE
        const auto split = gpu::try_split(grp.tab, x, sms, f32_out_scratch, f32_out_scratch_bytes, st, false);
        if (split != DispatchStatus::Unsupported) return split;
#endif
        auto launch_sm80 = [&]<Code C>() -> DispatchStatus {
            if (M <= 8u) {
                const bool use_wk4 = (x.num_blocks >= 4u) &&
                                     ((sms && n_chunks128 <= sms) || (!sms && n_chunks128 <= 32u));
                const bool use_wk2 = (x.num_blocks >= 2u) &&
                                     ((sms && n_chunks128 <= sms * 2u) || (!sms && n_chunks128 <= 64u));
                if (use_wk4) {
                    gpu::sm80::stream_imma_sm80_kernel<C, 4u, 1u><<<n_chunks128, 1024u, 0, st>>>(grp, x);
                } else if (use_wk2) {
                    gpu::sm80::stream_imma_sm80_kernel<C, 2u, 1u><<<n_chunks128, 512u, 0, st>>>(grp, x);
                } else {
                    gpu::sm80::stream_imma_sm80_kernel<C, 1u, 1u><<<n_chunks128, 256u, 0, st>>>(grp, x);
                }
            } else if (M <= 16u) {
                const bool use_wk4 = (geometry(C).W <= 32u) && (x.num_blocks >= 4u) &&
                                     ((sms && n_chunks128 <= sms) || (!sms && n_chunks128 <= 32u));
                const bool use_wk2 = (x.num_blocks >= 2u) &&
                                     ((sms && n_chunks128 <= sms * 2u) || (!sms && n_chunks128 <= 64u));
                if constexpr (geometry(C).W <= 32u) {
                    if (use_wk4) {
                        gpu::sm80::stream_imma_sm80_kernel<C, 4u, 2u><<<n_chunks128, 1024u, 0, st>>>(grp, x);
                    } else if (use_wk2) {
                        gpu::sm80::stream_imma_sm80_kernel<C, 2u, 2u><<<n_chunks128, 512u, 0, st>>>(grp, x);
                    } else {
                        gpu::sm80::stream_imma_sm80_kernel<C, 1u, 2u><<<n_chunks128, 256u, 0, st>>>(grp, x);
                    }
                } else {
                    if (use_wk2) {
                        gpu::sm80::stream_imma_sm80_kernel<C, 2u, 2u><<<n_chunks128, 512u, 0, st>>>(grp, x);
                    } else {
                        gpu::sm80::stream_imma_sm80_kernel<C, 1u, 2u><<<n_chunks128, 256u, 0, st>>>(grp, x);
                    }
                }
            } else {
                bool ran = false;
                if constexpr (geometry(C).W <= 28u) {
                    const uint64_t m_tiles128_u64 = (uint64_t(M) + 127ull) >> 7;
                    const uint32_t min_ctas = sms ? (sms * 2u) : 32u;
                    if (M >= 96u && (w.rows & 127u) == 0u &&
                        m_tiles128_u64 <= 65535ull &&
                        uint64_t(n_chunks128) * m_tiles128_u64 >= min_ctas) {
                        gpu::sm80::prefill_imma_sm80_block_kernel<C, 128u><<<dim3(n_chunks128, static_cast<uint32_t>(m_tiles128_u64), 1u), 256u, 0, st>>>(grp, x);
                        ran = true;
                    }
                }
                // Count waves per panel. Three K64 stages fit the wide
                // packets without an opt-in shared memory allocation.
                if (!ran && sms && M >= 64 && !(w.rows & 127)) {
                    const uint64_t tiles = (uint64_t(M) + 63) / 64;
                    if (!ran && tiles <= 65535 && n_chunks128 * tiles >= sms) {
                        if constexpr (geometry(C).W <= 48u)
                            gpu::sm80::prefill_imma_sm80_block_kernel<C,64u>
                                <<<dim3(n_chunks128, unsigned(tiles)),256,0,st>>>(grp, x);
                        else
                            gpu::sm80::prefill_imma_sm80_kernel<C,64u>
                                <<<dim3(n_chunks128, unsigned(tiles)),256,0,st>>>(w, x, proj_out);
                        ran = true;
                    }
                }
                if (!ran) {
                    const uint64_t m_tiles_u64 = (uint64_t(M) + 31ull) >> 5;
                    if (m_tiles_u64 > 65535ull) return DispatchStatus::Unsupported;
                    gpu::sm80::prefill_imma_sm80_kernel<C, 32u><<<dim3(n_chunks128, static_cast<uint32_t>(m_tiles_u64), 1u), 256u, 0, st>>>(w, x, proj_out);
                }
            }
            if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
            return gpu::maybe_rot_out_wide(w, proj_out, output, st);
        };
        return gpu::dispatch_code(w.code, launch_sm80);
    }

    gpu::GroupLaunch grp{};
    grp.tab.count = 1u;
    grp.tab.segments[0] = {w, proj_out};
    grp.chunk_end[0] = onesided ? n_chunks64 : n_chunks128;

    auto launch = [&]<Code C>() -> DispatchStatus {
        if (M == 1u) {
            if (onesided) {
                if (x.num_blocks >= 4u && ((sms && n_chunks64 <= sms * 2u) || (!sms && n_chunks64 <= 128u))) {
                    gpu::gemv_a8_kernel<C, 4u, 4u><<<n_chunks64, 512u, 0, st>>>(grp, x);
                } else if (x.num_blocks >= 2u && ((sms && n_chunks64 <= sms * 4u) || (!sms && n_chunks64 <= 256u))) {
                    gpu::gemv_a8_kernel<C, 4u, 2u><<<n_chunks64, 256u, 0, st>>>(grp, x);
                } else {
                    gpu::gemv_a8_kernel<C, 4u, 1u><<<n_chunks64, 128u, 0, st>>>(grp, x);
                }
            } else {
                const bool use_wk4 = (x.num_blocks >= 4u) &&
                                     ((sms && n_chunks128 <= sms * 3u) || (!sms && n_chunks128 <= 84u));
                const bool use_wk2 = (x.num_blocks >= 2u);
                if (use_wk4) {
                    gpu::gemv_a8_kernel<C, 8u, 4u><<<n_chunks128, 1024u, 0, st>>>(grp, x);
                } else if (use_wk2) {
                    gpu::gemv_a8_kernel<C, 8u, 2u><<<n_chunks128, 512u, 0, st>>>(grp, x);
                } else {
                    gpu::gemv_a8_kernel<C, 8u, 1u><<<n_chunks128, 256u, 0, st>>>(grp, x);
                }
            }
        } else if (x.b_a8 < 32u || (x.b_a8 & 31u) != 0u) {
            grp.chunk_end[0] = n_chunks128;
            for (uint32_t r = 0u; r < M; ++r) {
                RhtA8Rows xr = x;
                xr.rows = 1u;
                xr.xq = x.xq + static_cast<size_t>(r) * x.cols;
                xr.scales = x.scales + static_cast<size_t>(r) * x.num_blocks;
                xr.weighted_sum = x.weighted_sum + r;
                MatrixView orow = proj_out;
                orow.rows = 1u;
                orow.data = static_cast<uint8_t*>(proj_out.data) + static_cast<size_t>(r) * proj_out.stride_bytes;
                grp.tab.segments[0].output = orow;
                gpu::gemv_a8_kernel<C, 8u, 1u><<<n_chunks128, 256u, 0, st>>>(grp, xr);
            }
        } else if (M <= 8u) {
            grp.chunk_end[0] = n_chunks128;
            const bool use_wk2 = (x.num_blocks >= 2u) &&
                                 ((sms && n_chunks128 < sms * 2u) || (!sms && n_chunks128 <= 160u));
            if (use_wk2) {
                gpu::imma_a8_group_kernel<C, 2u><<<dim3(n_chunks128, 1u, 1u), 512u, 0, st>>>(grp, x);
            } else {
                gpu::imma_a8_group_kernel<C, 1u><<<dim3(n_chunks128, 1u, 1u), 256u, 0, st>>>(grp, x);
            }
        } else if (M <= 16u) {
            const uint32_t m_tiles = static_cast<uint32_t>((uint64_t(M) + 15ull) / 16ull);
            gpu::imma_a8_kernel<C, 16u><<<dim3(n_chunks128, m_tiles, 1u), 256u, 0, st>>>(w, x, proj_out);
        } else {
            const uint64_t m_tiles_u64 = (uint64_t(M) + 31ull) / 32ull;
            if (m_tiles_u64 > 65535ull) return DispatchStatus::Unsupported;
            gpu::imma_a8_kernel<C, 32u><<<dim3(n_chunks128, static_cast<uint32_t>(m_tiles_u64), 1u), 256u, 0, st>>>(w, x, proj_out);
        }
        if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
        return gpu::maybe_rot_out_wide(w, proj_out, output, st);
    };

    return gpu::dispatch_code(w.code, launch);
}

DispatchStatus linear_a16(MatrixView input, const Fitq20Weight& w, MatrixView output,
                          void* stream_ptr, unsigned sms,
                          void* f32_out_scratch, uint64_t f32_out_scratch_bytes) {
    if (!w.valid() || w.layout != 0u || !input.data || !output.data || input.rows == 0u)
        return DispatchStatus::Invalid;
    if (w.rot_in > 1u) return DispatchStatus::Unsupported;
    if (w.rot_out > 1u && ((w.rot_out & (w.rot_out - 1u)) != 0u || (w.rows % w.rot_out) != 0u))
        return DispatchStatus::Invalid;
    if (input.dtype != Dtype::F32 && input.dtype != Dtype::Bf16) return DispatchStatus::Unsupported;
    if (output.dtype != Dtype::F32 && output.dtype != Dtype::Bf16) return DispatchStatus::Unsupported;
    if (!gpu::valid_matrix_view(input, input.rows, w.cols) ||
        !gpu::valid_matrix_view(output, input.rows, w.rows))
        return DispatchStatus::Invalid;

    auto st = static_cast<cudaStream_t>(stream_ptr);
    const MatrixView proj_out = gpu::stage_wide_out(w, output, f32_out_scratch, f32_out_scratch_bytes);
    const auto rot_pre = gpu::preflight_rot_out_wide(w, proj_out, output);
    if (rot_pre != DispatchStatus::Ok) return rot_pre;

    const uint64_t m_tiles_u64 = (uint64_t(input.rows) + 15ull) >> 4;
    const uint64_t n_chunks64_u64 = (uint64_t(w.rows) + 63ull) >> 6;
    if (w.code == Code::plain8 && input.dtype == Dtype::Bf16 &&
        (w.rot_out <= 1u || w.rot_out > gpu::M_CTA) &&
        (w.rows & 15u) == 0u && (w.cols & 63u) == 0u &&
        m_tiles_u64 <= 65535ull && n_chunks64_u64 <= 0xFFFFFFFFull &&
        (reinterpret_cast<uintptr_t>(w.data) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(input.data) & 15u) == 0u &&
        (input.stride_bytes & 15u) == 0u) {
        const uint32_t n_chunks64 = static_cast<uint32_t>(n_chunks64_u64);
        const uint32_t k_chunks = w.cols >> 6;
        if (input.rows <= 8u) {
            const uint32_t total_ctas = n_chunks64;
            const bool use_wk4 = (k_chunks >= 4u) && ((sms && total_ctas <= sms) || (!sms && total_ctas <= 32u));
            const bool use_wk2 = (k_chunks >= 2u) && ((sms && total_ctas <= sms * 2u) || (!sms && total_ctas <= 64u));
            if (use_wk4) {
                gpu::linear_a16_plain8_tc_kernel<1u, 4u><<<dim3(n_chunks64, 1u, 1u), 512u, 0, st>>>(w, input, proj_out);
            } else if (use_wk2) {
                gpu::linear_a16_plain8_tc_kernel<1u, 2u><<<dim3(n_chunks64, 1u, 1u), 256u, 0, st>>>(w, input, proj_out);
            } else {
                gpu::linear_a16_plain8_tc_kernel<1u, 1u><<<dim3(n_chunks64, 1u, 1u), 128u, 0, st>>>(w, input, proj_out);
            }
        } else {
            const uint32_t m_tiles = static_cast<uint32_t>(m_tiles_u64);
            const uint64_t total_ctas = uint64_t(n_chunks64) * m_tiles;
            const bool use_wk4 = (k_chunks >= 4u) && ((sms && total_ctas <= sms) || (!sms && total_ctas <= 32u));
            const bool use_wk2 = (k_chunks >= 2u) && ((sms && total_ctas <= sms * 2u) || (!sms && total_ctas <= 64u));
            if (use_wk4) {
                gpu::linear_a16_plain8_tc_kernel<2u, 4u><<<dim3(n_chunks64, m_tiles, 1u), 512u, 0, st>>>(w, input, proj_out);
            } else if (use_wk2) {
                gpu::linear_a16_plain8_tc_kernel<2u, 2u><<<dim3(n_chunks64, m_tiles, 1u), 256u, 0, st>>>(w, input, proj_out);
            } else {
                gpu::linear_a16_plain8_tc_kernel<2u, 1u><<<dim3(n_chunks64, m_tiles, 1u), 128u, 0, st>>>(w, input, proj_out);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
        return gpu::maybe_rot_out_wide(w, proj_out, output, st);
    }

    if (input.rows > 65535u || !gpu::aligned_vec4_view(input)) return DispatchStatus::Unsupported;
    const uint64_t n_chunks_u64 = (uint64_t(w.rows) + gpu::M_CTA - 1ull) / gpu::M_CTA;
    if (n_chunks_u64 > 0xFFFFFFFFull) return DispatchStatus::Unsupported;
    const uint32_t n_chunks = static_cast<uint32_t>(n_chunks_u64);
    auto launch = [&]<Code C>() -> DispatchStatus {
        gpu::linear_a16_kernel<C><<<dim3(n_chunks, input.rows, 1u), 256u, 0, st>>>(w, input, proj_out);
        if (cudaGetLastError() != cudaSuccess) return DispatchStatus::Invalid;
        return gpu::maybe_rot_out_wide(w, proj_out, output, st);
    };
    return gpu::dispatch_code(w.code, launch);
}

#ifdef HDLAB_ENABLE_FITQ20_MOE
DispatchStatus linear_columns(MatrixView input, const Fitq20Weight& w, unsigned begin,
                              MatrixView output, Workspace ws, unsigned sms) {
    using S = DispatchStatus;
    if (!column_window_supported(w, begin, input.columns) || !input.rows ||
        !gpu::valid_matrix_view(output, input.rows, w.rows)) return S::Invalid;
    RhtA8Rows x{};
    auto rc = prequant_rht_a8(input, w.sign_in ? w.sign_in + begin / 32 : nullptr,
                               w.rot_in, 128, ws, x);
    if (rc != S::Ok) return rc;
    SegTab tab{};
    tab.count = 1;
    tab.segments[0] = {w, output};
    // The tile uses x.cols as logical K and w.cols as the storage pitch.
    tab.segments[0].weight.data = static_cast<const uint8_t*>(w.data) +
                                    uint64_t(begin) * 2 * geometry(w.code).W;
    auto stream = static_cast<cudaStream_t>(ws.stream);
    const auto used = rht_workspace_bytes(input.rows, input.columns);
    if (ws.bytes > used) {
        rc = gpu::try_split(tab, x, sms, static_cast<uint8_t*>(ws.data)+used, ws.bytes-used, stream, false, true);
        if (rc != S::Unsupported) return rc;
    }
    const dim3 grid(w.rows/128, (input.rows+7)/8);
    return gpu::dispatch_code(w.code, [&]<Code C>() {
        gpu::independent_stream<C,1,1><<<grid,256,0,stream>>>(tab,x,false);
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    });
}
#endif

DispatchStatus linear(MatrixView input, const Fitq20Weight& w, MatrixView output,
                      Workspace scratch, unsigned sms,
                      void* f32_out_scratch, uint64_t f32_out_scratch_bytes) {
    if (!w.valid()) return DispatchStatus::Invalid;
    if (w.rot_in <= 1u) {
        void* stage = f32_out_scratch ? f32_out_scratch : scratch.data;
        uint64_t stage_b = f32_out_scratch ? f32_out_scratch_bytes : scratch.bytes;
        return linear_a16(input, w, output, scratch.stream, sms, stage, stage_b);
    }
    RhtA8Rows x{};
    const uint32_t b_a8 = resolve_a8_block_size(w.cols, w.a8_block_size);
    const auto st = prequant_rht_a8(input, w.sign_in, w.rot_in, b_a8, scratch, x);
    if (st != DispatchStatus::Ok) return st;
    void* stage = f32_out_scratch;
    uint64_t stage_b = f32_out_scratch_bytes;
    if (!stage && scratch.data) {
        const uint64_t used = rht_workspace_bytes(input.rows, w.cols, b_a8);
        if (scratch.bytes > used) {
            stage = static_cast<uint8_t*>(scratch.data) + used;
            stage_b = scratch.bytes - used;
        }
    }
    return linear_prequant(x, w, output, scratch.stream, sms, stage, stage_b);
}

DispatchStatus linear_group_prequant(const RhtA8Rows& x, const SegTab& tab,
                                     void* stream_ptr, unsigned sms,
                                     void* f32_out_scratch, uint64_t f32_out_scratch_bytes) {
    if (tab.count == 0u || tab.count > 8u || !gpu::valid_rht_rows(x)) return DispatchStatus::Invalid;
    if (tab.count > 1u) {
        const auto& s0 = tab.segments[0];
        const Code code0 = s0.weight.code;
        const uint32_t layout0 = s0.weight.layout;
        const bool onesided0 = (s0.weight.rot_out <= 1u);
        const Dtype dt0 = s0.output.dtype;
        const bool sm80_prefill_cand = (layout0 == 1u && x.rows >= 96u && x.b_a8 == 128u &&
                                        geometry(code0).W <= 28u);
#ifdef HDLAB_ENABLE_FITQ20_MOE
        const uint32_t max_sm80_fuse_rows = decode_policy.split ? 64u : 16u;
#else
        const uint32_t max_sm80_fuse_rows = 16u;
#endif
        bool fusable = (((layout0 == 1u) ? (x.rows <= max_sm80_fuse_rows) : (x.rows <= 8u)) || sm80_prefill_cand) &&
                       (layout0 <= 1u) &&
                       (dt0 == Dtype::Bf16 || dt0 == Dtype::F32) &&
                       (layout0 == 1u ? (x.b_a8 == 128u && (reinterpret_cast<uintptr_t>(x.xq) & 15u) == 0u)
                                      : (x.rows == 1u || (x.b_a8 >= 32u && (x.b_a8 & 31u) == 0u)));
        bool all_full128 = true;
        for (uint32_t i = 0u; i < tab.count; ++i) {
            const auto& seg = tab.segments[i];
            if (!seg.weight.valid() ||
                !gpu::valid_matrix_view(seg.output, x.rows, seg.weight.rows) ||
                (seg.weight.rot_out > 1u &&
                 ((seg.weight.rot_out & (seg.weight.rot_out - 1u)) != 0u ||
                  (seg.weight.rows % seg.weight.rot_out) != 0u))) {
                return DispatchStatus::Invalid;
            }
            if ((seg.weight.rows & 127u) != 0u) all_full128 = false;
            if (fusable &&
                (seg.weight.layout != layout0 ||
                 (layout0 == 1u && (!can_repack_sm80(seg.weight.code, seg.weight.rows, seg.weight.cols) ||
                                    (reinterpret_cast<uintptr_t>(seg.weight.data) & 15u) != 0u)) ||
                 seg.weight.cols != x.cols ||
                 seg.weight.code != code0 || seg.weight.rot_out > gpu::M_CTA ||
                 (seg.weight.rot_out <= 1u) != onesided0 || seg.output.dtype != dt0)) {
                fusable = false;
            }
        }
        if (sm80_prefill_cand && !all_full128) fusable = false;
        if (fusable) {
            auto st = static_cast<cudaStream_t>(stream_ptr);
            const uint32_t M = x.rows;
#ifdef HDLAB_ENABLE_FITQ20_MOE
            const auto split = gpu::try_split(tab, x, sms, f32_out_scratch, f32_out_scratch_bytes, st, false);
            if (split != DispatchStatus::Unsupported) return split;
#endif
            if (layout0 == 1u) {
                gpu::GroupLaunch grp{};
                grp.tab = tab;
                uint64_t total_chunks_u64 = 0ull;
                for (uint32_t i = 0u; i < tab.count; ++i) {
                    total_chunks_u64 += (uint64_t(tab.segments[i].weight.rows) + 127ull) >> 7;
                    if (total_chunks_u64 > 0xFFFFFFFFull) return DispatchStatus::Unsupported;
                    grp.chunk_end[i] = static_cast<uint32_t>(total_chunks_u64);
                }
                const uint32_t total_chunks = static_cast<uint32_t>(total_chunks_u64);
                if (M <= 8u) {
                    auto launch_sm80_grp = [&]<Code C>() -> DispatchStatus {
                        const bool use_wk4 = (x.num_blocks >= 4u) &&
                                             ((sms && total_chunks <= sms) || (!sms && total_chunks <= 32u));
                        const bool use_wk2 = (x.num_blocks >= 2u) &&
                                             ((sms && total_chunks <= sms * 2u) || (!sms && total_chunks <= 64u));
                        if (use_wk4) {
                            gpu::sm80::stream_imma_sm80_kernel<C, 4u, 1u><<<total_chunks, 1024u, 0, st>>>(grp, x);
                        } else if (use_wk2) {
                            gpu::sm80::stream_imma_sm80_kernel<C, 2u, 1u><<<total_chunks, 512u, 0, st>>>(grp, x);
                        } else {
                            gpu::sm80::stream_imma_sm80_kernel<C, 1u, 1u><<<total_chunks, 256u, 0, st>>>(grp, x);
                        }
                        return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
                    };
                    return gpu::dispatch_code(code0, launch_sm80_grp);
                } else if (M <= 16u) {
                    auto launch_sm80_grp16 = [&]<Code C>() -> DispatchStatus {
                        const bool use_wk4 = (geometry(C).W <= 32u) && (x.num_blocks >= 4u) &&
                                             ((sms && total_chunks <= sms) || (!sms && total_chunks <= 32u));
                        const bool use_wk2 = (x.num_blocks >= 2u) &&
                                             ((sms && total_chunks <= sms * 2u) || (!sms && total_chunks <= 64u));
                        if constexpr (geometry(C).W <= 32u) {
                            if (use_wk4) {
                                gpu::sm80::stream_imma_sm80_kernel<C, 4u, 2u><<<total_chunks, 1024u, 0, st>>>(grp, x);
                            } else if (use_wk2) {
                                gpu::sm80::stream_imma_sm80_kernel<C, 2u, 2u><<<total_chunks, 512u, 0, st>>>(grp, x);
                            } else {
                                gpu::sm80::stream_imma_sm80_kernel<C, 1u, 2u><<<total_chunks, 256u, 0, st>>>(grp, x);
                            }
                        } else {
                            if (use_wk2) {
                                gpu::sm80::stream_imma_sm80_kernel<C, 2u, 2u><<<total_chunks, 512u, 0, st>>>(grp, x);
                            } else {
                                gpu::sm80::stream_imma_sm80_kernel<C, 1u, 2u><<<total_chunks, 256u, 0, st>>>(grp, x);
                            }
                        }
                        return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
                    };
                    return gpu::dispatch_code(code0, launch_sm80_grp16);
                } else {
                    const uint32_t m_tiles128 = (M + 127u) >> 7;
                    const uint32_t min_ctas = sms ? (sms * 2u) : 32u;
                    if (m_tiles128 <= 65535u && uint64_t(total_chunks) * m_tiles128 >= min_ctas) {
                        auto launch_sm80_p128 = [&]<Code C>() -> DispatchStatus {
                            if constexpr (geometry(C).W <= 28u) {
                                gpu::sm80::prefill_imma_sm80_block_kernel<C, 128u><<<dim3(total_chunks, m_tiles128, 1u), 256u, 0, st>>>(grp, x);
                                return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
                            }
                            return DispatchStatus::Invalid;
                        };
                        return gpu::dispatch_code(code0, launch_sm80_p128);
                    }
                    // Insufficient CTAs for grouped T=128: route directly to per-segment Sm80 fallback
                    // (NEVER fall through into canonical layout0==0 grouped dispatch!).
                    for (uint32_t i = 0u; i < tab.count; ++i) {
                        const DispatchStatus st_seg = linear_prequant(
                            x, tab.segments[i].weight, tab.segments[i].output,
                            stream_ptr, sms, f32_out_scratch, f32_out_scratch_bytes);
                        if (st_seg != DispatchStatus::Ok) return st_seg;
                    }
                    return DispatchStatus::Ok;
                }
            }
            if (layout0 != 0u) return DispatchStatus::Invalid;
            const uint32_t cta_rows = (M == 1u && onesided0) ? 64u : gpu::M_CTA;
            gpu::GroupLaunch grp{};
            grp.tab = tab;
            uint32_t total_chunks = 0u;
            for (uint32_t i = 0u; i < tab.count; ++i) {
                total_chunks += (tab.segments[i].weight.rows + cta_rows - 1u) / cta_rows;
                grp.chunk_end[i] = total_chunks;
            }
            auto launch_grp = [&]<Code C>() -> DispatchStatus {
                if (M == 1u) {
                    if (onesided0) {
                        if (x.num_blocks >= 4u && ((sms && total_chunks <= sms * 2u) || (!sms && total_chunks <= 128u))) {
                            gpu::gemv_a8_kernel<C, 4u, 4u><<<total_chunks, 512u, 0, st>>>(grp, x);
                        } else if (x.num_blocks >= 2u && ((sms && total_chunks <= sms * 4u) || (!sms && total_chunks <= 256u))) {
                            gpu::gemv_a8_kernel<C, 4u, 2u><<<total_chunks, 256u, 0, st>>>(grp, x);
                        } else {
                            gpu::gemv_a8_kernel<C, 4u, 1u><<<total_chunks, 128u, 0, st>>>(grp, x);
                        }
                    } else {
                        const bool use_wk4 = (x.num_blocks >= 4u) &&
                                             ((sms && total_chunks <= sms * 3u) || (!sms && total_chunks <= 84u));
                        const bool use_wk2 = (x.num_blocks >= 2u);
                        if (use_wk4) {
                            gpu::gemv_a8_kernel<C, 8u, 4u><<<total_chunks, 1024u, 0, st>>>(grp, x);
                        } else if (use_wk2) {
                            gpu::gemv_a8_kernel<C, 8u, 2u><<<total_chunks, 512u, 0, st>>>(grp, x);
                        } else {
                            gpu::gemv_a8_kernel<C, 8u, 1u><<<total_chunks, 256u, 0, st>>>(grp, x);
                        }
                    }
                } else {
                    const bool use_wk2 = (x.num_blocks >= 2u) &&
                                         ((sms && total_chunks < sms * 2u) || (!sms && total_chunks <= 160u));
                    if (use_wk2) {
                        gpu::imma_a8_group_kernel<C, 2u><<<dim3(total_chunks, 1u, 1u), 512u, 0, st>>>(grp, x);
                    } else {
                        gpu::imma_a8_group_kernel<C, 1u><<<dim3(total_chunks, 1u, 1u), 256u, 0, st>>>(grp, x);
                    }
                }
                return (cudaGetLastError() == cudaSuccess) ? DispatchStatus::Ok : DispatchStatus::Invalid;
            };
            return gpu::dispatch_code(code0, launch_grp);
        }
    }
    for (uint32_t i = 0u; i < tab.count; ++i) {
        const auto st = linear_prequant(x, tab.segments[i].weight, tab.segments[i].output,
                                        stream_ptr, sms, f32_out_scratch, f32_out_scratch_bytes);
        if (st != DispatchStatus::Ok) return st;
    }
    return DispatchStatus::Ok;
}

#ifdef HDLAB_ENABLE_FITQ20_MOE
DispatchStatus linear_bases(MatrixView input, const SegTab& tab, RhtA8Rows staging, Workspace partial, unsigned sms, M1Pack pack) {
    using S = DispatchStatus;
    if (!decode_policy.split || tab.count != 2 || staging.rows != 2 * input.rows ||
        input.dtype != Dtype::Bf16 || input.columns != staging.cols || staging.b_a8 != 128 ||
        input.rows > 64 || !gpu::valid_matrix_view(input, input.rows, input.columns)) return S::Unsupported;
    for (unsigned i = 0; i < tab.count; ++i) {
        const auto& w = tab.segments[i].weight;
        if (!w.valid() || w.layout != 1 || w.cols != input.columns || w.rot_in > 128 ||
            !w.rot_in || w.rot_out > 128 || w.a8_block_size != 128 || w.rows % 128 ||
            w.code != tab.segments[0].weight.code || w.rows > tab.segments[0].weight.rows ||
            !gpu::valid_matrix_view(tab.segments[i].output, input.rows, w.rows)) return S::Unsupported;
    }
    auto st = static_cast<cudaStream_t>(partial.stream);
    staging.rows = input.rows;
    const auto& w = tab.segments[0].weight;
    unsigned skip = input.data == decode_policy.source && staging.xq == decode_policy.prepacked.xq &&
        staging.scales == decode_policy.prepacked.scales && staging.weighted_sum == decode_policy.prepacked.weighted_sum &&
        w.sign_in == decode_policy.signs && w.rot_in == decode_policy.rotation;
    const auto& second = tab.segments[1].weight;
    if (skip && input.rows == decode_policy.prepacked.rows &&
        second.sign_in == decode_policy.second_signs && second.rot_in == decode_policy.second_rotation) ++skip;
    decode_policy.prepacked_hits += skip;
    if (skip < tab.count) {
        gpu::pack_bases<<<dim3(input.rows, tab.count - skip),256,0,st>>>(tab, input, staging, skip);
        if (cudaGetLastError() != cudaSuccess) return S::Invalid;
    }
    return gpu::try_split(tab, staging, sms, partial.data, partial.bytes, st, true, false, pack.norm ? pack : M1Pack{});
}

DispatchStatus linear_independent(MatrixView input, const SegTab& tab, Workspace scratch, unsigned sms, M1Pack pack) {
    using S = DispatchStatus;
    if (tab.count < 2 || tab.count > 8 || !input.rows || input.rows > 64 ||
        !tab.cols || tab.cols % 128 || tab.a8_block_size != 128 || !tab.rot_in || tab.rot_in > 128 ||
        (tab.rot_in & (tab.rot_in - 1)) || input.dtype != Dtype::Bf16 ||
        input.columns != uint64_t(tab.cols) * tab.count || !gpu::valid_matrix_view(input, input.rows, input.columns))
        return S::Unsupported;
    const auto& first = tab.segments[0].weight;
    for (unsigned i = 0; i < tab.count; ++i) {
        const auto& w = tab.segments[i].weight;
        if (!w.valid() || !can_repack_sm80(w.code, w.rows, w.cols) || (uintptr_t(w.data) & 15) ||
            !w.rot_out || (w.rot_out & (w.rot_out - 1)) || w.rows % w.rot_out ||
            !gpu::valid_matrix_view(tab.segments[i].output, input.rows, w.rows) ||
            w.layout != 1 || w.rows != first.rows || w.code != first.code || w.rot_out != first.rot_out ||
            w.rot_out > 128 || w.cols != tab.cols || w.sign_in != tab.sign_in ||
            w.rot_in != tab.rot_in || w.a8_block_size != 128) return S::Unsupported;
    }
    RhtA8Rows x{};
    if (!bind_rht_workspace(scratch, input.rows * tab.count, tab.cols, 128, x)) return S::Unsupported;
    auto st = static_cast<cudaStream_t>(scratch.stream);
    input.columns = tab.cols;
    x.rows = input.rows;
    gpu::independent_rht<<<dim3(input.rows, tab.count), 256, 0, st>>>(input, tab.sign_in, tab.rot_in, x);
    if (cudaGetLastError() != cudaSuccess) return S::Invalid;
    const auto used = rht_workspace_bytes(x.rows * tab.count, x.cols);
    const auto rc = gpu::try_split(tab, x, sms, static_cast<uint8_t*>(scratch.data) + used,
                                   scratch.bytes - used, st, true, false, pack.norm ? M1Pack{} : pack);
    if (rc != S::Unsupported) return rc;
    const dim3 grid((first.rows + 127) / 128, tab.count * ((x.rows + 7) / 8));
    const bool split = sms && grid.x * grid.y <= 2ull * sms && x.num_blocks > 1;
    return gpu::dispatch_code(first.code, [&]<Code C>() {
        auto run = [&]<unsigned NT>() {
            if (split)
                gpu::independent_stream<C, 2, NT><<<grid, 512, 0, st>>>(tab, x);
            else
                gpu::independent_stream<C, 1, NT><<<grid, 256, 0, st>>>(tab, x);
        };
        run.template operator()<1>();
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    });
}

#endif
DispatchStatus linear_group(MatrixView input, const SegTab& tab, Workspace scratch,
                            unsigned sms,
                            void* f32_out_scratch, uint64_t f32_out_scratch_bytes) {
    if (tab.count == 0u || tab.count > 8u) return DispatchStatus::Invalid;
    if (tab.rot_in <= 1u) {
        void* stage = f32_out_scratch ? f32_out_scratch : scratch.data;
        uint64_t stage_b = f32_out_scratch ? f32_out_scratch_bytes : scratch.bytes;
        for (uint32_t i = 0u; i < tab.count; ++i) {
            const auto st = linear_a16(input, tab.segments[i].weight, tab.segments[i].output,
                                       scratch.stream, sms, stage, stage_b);
            if (st != DispatchStatus::Ok) return st;
        }
        return DispatchStatus::Ok;
    }
    RhtA8Rows x{};
    const uint32_t b_a8 = resolve_a8_block_size(tab.cols, tab.a8_block_size);
    const auto st = prequant_rht_a8(input, tab.sign_in, tab.rot_in, b_a8, scratch, x);
    if (st != DispatchStatus::Ok) return st;
    void* stage = f32_out_scratch;
    uint64_t stage_b = f32_out_scratch_bytes;
    if (!stage && scratch.data) {
        const uint64_t used = rht_workspace_bytes(input.rows, tab.cols, b_a8);
        if (scratch.bytes > used) {
            stage = static_cast<uint8_t*>(scratch.data) + used;
            stage_b = scratch.bytes - used;
        }
    }
    return linear_group_prequant(x, tab, scratch.stream, sms, stage, stage_b);
}

} // namespace hdlab::fitq20

#ifdef HDLAB_ENABLE_FITQ20_MOE
namespace hdlab::fitq20 {
namespace gpu {
struct DeviceRoutes {
    const int *ids, *map;
    const float* weights;
    const Fitq20ExpertSlot* experts;
    uint32_t count, k, h, d;

    __device__ const Fitq20ExpertSlot* slot(unsigned s) const {
        const int id = local_route(ids[s], map, count);
        return id < 0 ? nullptr : experts + id;
    }
};

// A single-segment adapter keeps the ordinary decode tile's segment
// lookup compile-time constant without materializing an eight-entry table.
struct SingleProjection {
    struct {
        enum { count = 1 };
        Segment segments[1];
    } tab;
    unsigned chunk_end[1];
};

__global__ void routed_projection(DeviceRoutes routes, RhtA8Rows a, float* output, bool down) {
    const unsigned s = blockIdx.y;
    const auto* e = routes.slot(s);
    if (!e) return;
    const auto& w = down ? e->down : blockIdx.z ? e->up : e->gate;
    if (blockIdx.x * 128 >= w.rows) return;
    const unsigned pitch = down ? routes.h : routes.d;
    float* dst = output + size_t(down ? s : 2*s + blockIdx.z) * pitch;
    MatrixView out{dst, 4ull * pitch, 4ull * pitch, 1, w.rows, 16, Dtype::F32};
    auto x = a8_row(a, down ? s : s / routes.k, w.cols, down ? w.a8_block_size : a.b_a8);
    SingleProjection group{{{{w, out}}}, {}};
    dispatch_device(w.code, [&]<Code C>() {
        if (w.layout) sm80::stream_imma_sm80_tile<C, 1, 1>(group, x);
        else gemv_a8_tile<C, 8, 1>(group, x);
        return DispatchStatus::Ok;
    });
}

// The streaming tile handles rotations through 128. Wider inverse RHTs
// must finish in FP32 before crossing the BF16 projection boundary.
__global__ void routed_unrotate(DeviceRoutes routes, float* output, bool down) {
    const unsigned s = blockIdx.y;
    const auto* e = routes.slot(s);
    if (!e) return;
    const auto& w = down ? e->down : blockIdx.z ? e->up : e->gate;
    if (w.rot_out <= 128 || blockIdx.x * w.rot_out >= w.rows) return;
    const unsigned pitch = down ? routes.h : routes.d;
    float* dst = output + size_t(down ? s : 2*s + blockIdx.z) * pitch;
    MatrixView v{dst, 4ull * pitch, 4ull * pitch, 1, w.rows, 16, Dtype::F32};
    apply_rot_out_wide_row(0, v, v, w.out_signs, w.rot_out, blockIdx.x);
}

struct DownBasis {
    const uint32_t* signs;
    unsigned rot;

    __device__ DownBasis resolve(const Fitq20Weight& down) const {
        return down.sign_in || down.rot_in == 1 ? DownBasis{down.sign_in, down.rot_in} : *this;
    }

    __device__ bool tile_local(const Fitq20ExpertSlot& e) const {
        return e.gate.rot_out <= 128 && e.up.rot_out <= 128 && rot <= 128 &&
               e.down.a8_block_size == 128 && e.gate.rows % 128 == 0;
    }
};

#include "quant/fitq20/fitq_decode_tiles.cuh"
#include "quant/fitq20/fitq_grouped_decode.cuh"
#include "quant/fitq20/fitq20_stream_codec.cuh"
#include "quant/fitq20/fitq20_block_a8_stream.cuh"

// The existing decode tiles address both weights and output by blockIdx.x.
// Launch with x=0 and rebase to tile z so the output can be a real 128-float
// shared array. Preserve the original K-tile stride for input-major packs.
__device__ __noinline__ void project_gate_up_tile(const Fitq20Weight& weight, RhtA8Rows x,
                                                   unsigned tile, float* dst) {
    const unsigned first = tile * 128;
    const unsigned remaining = weight.rows - first;
    MatrixView out{dst, 512, 512, 1, min(remaining, 128u), 16, Dtype::F32};
    dispatch_device(weight.code, [&]<Code C>() {
        auto w = weight;
        w.s_row += first;
        if (w.out_signs) w.out_signs += first / 32;
        constexpr unsigned words = geometry(C).W;
        if (w.layout) {
            w.data = static_cast<const uint32_t*>(w.data) + size_t(tile) * (w.cols >> 6) * 32 * words;
            w.rows = remaining;
        } else if constexpr (C == Code::plain8) {
            w.data = static_cast<const uint8_t*>(w.data) + size_t(first) * w.cols;
        } else {
            w.data = static_cast<const uint32_t*>(w.data) + size_t(tile) * 8 * words;
        }
        SingleProjection group{{{{w, out}}}, {}};
        if (w.layout) sm80::stream_imma_sm80_tile<C, 1, 1>(group, x);
        else gemv_a8_tile<C, 8, 1>(group, x, remaining);
        return DispatchStatus::Ok;
    });
}

__global__ __launch_bounds__(256, 2)
void routed_gate_up_swiglu_a8(DeviceRoutes routes, RhtA8Rows input, RhtA8Rows a,
                              float* fallback, float limit, DownBasis basis) {
    const unsigned s = blockIdx.y, b = blockIdx.z, first = b * 128;
    const auto* e = routes.slot(s);
    if (!e || first >= e->gate.rows) return;
    basis = basis.resolve(e->down);
    const bool fuse = basis.tile_local(*e);
    const auto x = a8_row(input, s / routes.k, e->gate.cols, input.b_a8);
    __shared__ alignas(16) float tile[2][128];
    // Reuse the same decode implementation and its shared unrotation storage
    // for both codebooks. Nonlocal rotations still need the FP32 row path.
    #pragma unroll 1
    for (unsigned plane = 0; plane < 2; ++plane) {
        float* dst = fuse ? tile[plane] : fallback + size_t(2 * s + plane) * routes.d + first;
        project_gate_up_tile(plane ? e->up : e->gate, x, b, dst);
        __syncthreads();
    }
    if (!fuse || threadIdx.x >= 32) return;
    const unsigned lane = threadIdx.x;
    const RoutedInput gu{tile[0], tile[1], e, first};
    const float4 v = load_epilogue4<true>(gu, 0, lane, basis.signs, nullptr, limit);
    auto dst = a8_row(a, s, e->gate.rows, 128);
    const float term = quantize_rht128(v, lane, basis.rot,
        reinterpret_cast<uint32_t*>(dst.xq + first) + lane, dst.scales + b);
    // Physical scale pitch is routes.d/16. Use its spare capacity for one
    // weighted block sum per 128 values, avoiding unordered FP32 atomics.
    if (lane == 0) dst.scales[dst.num_blocks + b] = term;
}

__global__ void routed_activation(DeviceRoutes routes, float* gu, RhtA8Rows a,
                                  float limit, DownBasis basis, bool skinny) {
    const unsigned s = blockIdx.x;
    const auto* e = routes.slot(s);
    if (!e) return;
    const unsigned d = e->gate.rows;
    auto dst = a8_row(a, s, d, e->down.a8_block_size);
    const unsigned block = dst.b_a8;
    basis = basis.resolve(e->down);
    if (skinny && basis.tile_local(*e)) {
        // Match the eight strided warp accumulators and XOR tree in
        // rht_a8_fast128_row. No projection or activation data is reread.
        const unsigned lane = threadIdx.x;
        if (lane >= 32) return;
        float acc = 0.f;
        if (lane < 8)
            for (unsigned b = lane; b < dst.num_blocks; b += 8)
                acc = __fadd_rn(acc, dst.scales[dst.num_blocks + b]);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
        if (lane == 0) *dst.weighted_sum = acc;
        return;
    }
    float* gate = gu + size_t(s) * 2 * routes.d;
    // Skinny launches skip the separate gate/up unrotation grid. Only a
    // fallback expert with a wide output basis needs these butterflies.
    if (skinny) {
        for (unsigned plane = 0; plane < 2; ++plane) {
            const auto& w = plane ? e->up : e->gate;
            if (w.rot_out <= 128) continue;
            MatrixView v{gate + plane * routes.d, 4ull*d, 4ull*d, 1, d, 16, Dtype::F32};
            for (unsigned b = 0; b < d / w.rot_out; ++b) {
                apply_rot_out_wide_row(0, v, v, w.out_signs, w.rot_out, b);
                __syncthreads();
            }
        }
    }
    const RoutedInput view{gate, gate + routes.d, e, 0};
    if (block == 128 && basis.rot <= 128)
        rht_a8_fast128_row<true>(0, view, basis.signs, basis.rot, dst, nullptr, limit);
    else if (block == d && (block & (block - 1)))
        rht_a8_whole_token_row<true>(0, view, basis.signs, basis.rot, dst, nullptr, limit);
    else
        rht_a8_wide_row<true>(0, view, basis.signs, basis.rot, dst, nullptr, limit);
}

__global__ void routed_combine(DeviceRoutes routes, const float* partial, MatrixView y) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= routes.h) return;
    float sum = 0.f;
    for (unsigned i = 0; i < routes.k; ++i) {
        const unsigned s = blockIdx.y * routes.k + i;
        if (!routes.slot(s)) continue;
        const float v = __bfloat162float(__float2bfloat16_rn(partial[size_t(s) * routes.h + j]));
        sum = __fadd_rn(sum, __fmul_rn(v, routes.weights[s]));
    }
    write_matrix_elem(y, blockIdx.y, j, sum);
}

// Pass small route batches by value. No device allocator, staging copy,
// stream synchronization or lifetime dependency on a host route array.
struct MoeBatch {
    static constexpr unsigned capacity = 128;
    uint32_t slot[capacity];
    float weight[capacity];
};

template<bool Scatter>
__global__ void moe_rows(const __grid_constant__ MoeBatch batch, MatrixView x, __nv_bfloat16* group,
                         float* partial, unsigned start, unsigned top_k) {
    const unsigned i = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= x.columns) return;
    auto& value = group[size_t(start + i) * x.columns + col];
    const unsigned slot = batch.slot[i];
    if constexpr (Scatter) {
        partial[size_t(slot) * x.columns + col] = batch.weight[i] * __bfloat162float(value);
    } else {
        const auto* row = static_cast<const uint8_t*>(x.data) + size_t(slot / top_k) * x.stride_bytes;
        value = reinterpret_cast<const __nv_bfloat16*>(row)[col];
    }
}

__global__ void moe_combine_rows(const float* partial, MatrixView y, unsigned top_k) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= y.columns) return;
    for (size_t r = blockIdx.y; r < y.rows; r += gridDim.y) {
        float value = 0.f;
        for (unsigned j = 0; j < top_k; ++j) value += partial[(r * top_k + j) * y.columns + col];
        auto* row = static_cast<uint8_t*>(y.data) + r * y.stride_bytes;
        if (y.dtype == Dtype::F32) reinterpret_cast<float*>(row)[col] = value;
        else reinterpret_cast<__nv_bfloat16*>(row)[col] = __float2bfloat16_rn(value);
    }
}
} // namespace gpu

static bool init_m1_residency(M1Residency& m1) {
    auto query = [](auto fn, unsigned& blocks) {
        int value = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&value, fn, 256, 0) != cudaSuccess || value < 1)
            return false;
        blocks = unsigned(value);
        return true;
    };
    for (unsigned i = 0; i < unsigned(Code::invalid); ++i) {
        auto rc = gpu::dispatch_code(Code(i), [&]<Code C>() {
            return query(gpu::dense_m1<C>, m1.dense[i]) &&
                   query(gpu::split_product<C,1,1>, m1.split[0][i]) &&
                   query(gpu::independent_stream<C,1,1>, m1.direct[0][i]) &&
                   query(gpu::split_product<C,1,2>, m1.split[1][i]) &&
                   query(gpu::independent_stream<C,1,2>, m1.direct[1][i]) ? DispatchStatus::Ok : DispatchStatus::Invalid;
        });
        if (rc != DispatchStatus::Ok) return false;
    }
    return query(gpu::routed_stream_decode<true, false, true>, m1.gate[0]) &&
           query(gpu::routed_stream_decode<true, true, true>, m1.gate[1]) &&
           (deterministic_moe()
                ? query(gpu::routed_stream_decode<false, false, false>, m1.down[0]) &&
                  query(gpu::routed_stream_decode<false, true, false>, m1.down[1])
                : query(gpu::routed_stream_decode<false, false, true>, m1.down[0]) &&
                  query(gpu::routed_stream_decode<false, true, true>, m1.down[1]));
}

DispatchStatus moe_routed_forward_device(MatrixView x, MatrixView y, const int* topk_ids,
    const int* expert_map, const float* topk_weights, const Fitq20ExpertSlot* d_experts,
    uint32_t m, uint32_t top_k, uint32_t hidden, uint32_t max_inter_width, uint32_t local_experts,
    float clamp_limit, const uint32_t* sign_in_gu, uint32_t rot_in_gu,
    const uint32_t* sign_in_down, uint32_t rot_in_down, uint32_t b_a8,
    Workspace scratch, cudaStream_t stream, unsigned decode_sms, RouteFamily low, const void** bf16_slots) {
    if (bf16_slots) *bf16_slots = nullptr;
    using S = DispatchStatus;
    const auto need = moe_device_workspace_bytes(m, hidden, max_inter_width, top_k);
    if (!need || !topk_ids || !expert_map || !topk_weights || !d_experts || !local_experts ||
        !std::isfinite(clamp_limit) || !gpu::valid_matrix_view(x, m, hidden) ||
        !gpu::valid_matrix_view(y, m, hidden) || x.dtype != Dtype::Bf16) return S::Invalid;
    if (!scratch.data || scratch.bytes < need || (uintptr_t(scratch.data) & 255)) return S::Capacity;
    const unsigned slots = m * top_k;
    gpu::DeviceRoutes routes{topk_ids, expert_map, topk_weights, d_experts,
                             local_experts, top_k, hidden, max_inter_width};
    if (decode_policy.distinct)
        gpu::count_local_experts<<<1,256,0,stream>>>(routes,slots,decode_policy.distinct);
    auto* proj = static_cast<float*>(scratch.data);
    const auto align = [](uint64_t n) { return (n + 255) & ~255ull; };
    // Keep input and down A8 rows disjoint while skinny CTAs run concurrently.
    // The former BF16 arena has 4 bytes/column. Packed bytes, one scale per
    // 16 columns and a row sum take at most 1.5 bytes/column (d >= 16).
    const size_t elements = size_t(slots) * max_inter_width;
    auto* packed = reinterpret_cast<int8_t*>(scratch.data) +
                   align(4ull * slots * std::max<uint64_t>(2ull * max_inter_width, hidden));
    auto* scales = reinterpret_cast<float*>(packed + elements);
    RhtA8Rows down_a{packed, scales, scales + elements / 16, slots, max_inter_width, 16, max_inter_width / 16};
    auto* base = reinterpret_cast<uint8_t*>(packed) + align(4ull * elements);
    Workspace ws{base, need - uint64_t(base - static_cast<uint8_t*>(scratch.data)), stream};
    RhtA8Rows a{};
    auto rc = prequant_rht_a8(x, sign_in_gu, rot_in_gu, b_a8, ws, a);
    if (rc != S::Ok) return rc;
    const unsigned tiles = (max_inter_width + 127) / 128;
    const bool skinny = m <= 16 && tiles <= 65535;
    const gpu::DownBasis basis{sign_in_down, rot_in_down};
    const bool fast = decode_sms && b_a8 == 128 && rot_in_down <= 128 && slots <= DecodePolicy::ticket_count;
    const bool grouped = m >= 2 && m <= 512 && decode_policy.grouped && fast;
    if (!grouped && !(skinny && fast)) decode_policy.fallback_rows += m;
    auto* tail = static_cast<uint8_t*>(scratch.data) + need;
    const uint64_t available = scratch.bytes - need;
    // The spare half of the padded A8 slab is disjoint from all scales and sums.
    auto* groups = reinterpret_cast<gpu::RouteGroup*>(packed + 2 * elements);
    auto* counters = fast && (skinny || grouped) ? decode_policy.counters(stream) : nullptr;
    const bool stream8 = grouped && counters && decode_policy.stream8 && m <= 32 && low.gate && low.down;
    auto* count = stream8 ? reinterpret_cast<unsigned*>(groups + slots) : nullptr;
    if (grouped) {
        if (2 * elements < slots * sizeof(*groups) + (stream8 ? sizeof(unsigned) : 0)) return S::Capacity;
        if (stream8) ++decode_policy.streamed;
        if (stream8 && slots <= 256 && local_experts < (1u<<24))
            gpu::route_groups_radix<<<1,256,0,stream>>>(routes,slots,groups,count);
        else {
            if (stream8 && cudaMemsetAsync(count,0,sizeof(unsigned),stream) != cudaSuccess) return S::Invalid;
            gpu::route_groups<<<slots, 32, 0, stream>>>(routes, groups, count);
        }
        if (cudaGetLastError() != cudaSuccess) return S::Invalid;
        ++decode_policy.groups;
    }
    const bool compact = m == 1 && counters && decode_policy.split && decode_policy.m1_routed;
    if (compact && y.dtype == Dtype::F32 && !(hidden % 128) && !(max_inter_width % 128) &&
        decode_policy.m1.gate[low.gate] && decode_policy.m1.down[low.down]) {
        // Size against the actual grid, including masked slots. A one-CTA
        // per tile grid is the lower bound even if it exceeds one wave.
        const auto per_split = 8ull * slots * max_inter_width;
        const unsigned splits = uint64_t(tiles + 1) * slots <= DecodePolicy::ticket_count
            ? fitq::m1_splits(hidden, tiles * slots, decode_sms, decode_policy.m1.gate[low.gate],
                              available, per_split) : 1;
        auto* output = static_cast<float*>(y.data);
        auto gate = [&]<bool Low>() {
            gpu::routed_stream_decode<true, Low, true><<<dim3(tiles, slots, splits), 256, 0, stream>>>(
                routes, a, down_a, nullptr, clamp_limit, basis, counters, reinterpret_cast<float*>(tail),
                counters + slots, output);
        };
        if (low.gate) gate.template operator()<true>(); else gate.template operator()<false>();
        if (cudaGetLastError() != cudaSuccess) return S::Invalid;
        const bool ordered = deterministic_moe();
        const unsigned down_splits = !ordered && max_inter_width >= 256 &&
            (hidden/128)*slots <= DecodePolicy::ticket_count &&
            available >= 8ull*slots*hidden ? 2 : 1;
        auto down = [&]<bool Low>() {
            if (ordered)
                gpu::routed_stream_decode<false, Low, false><<<dim3(hidden / 128, slots), 256, 0, stream>>>(
                    routes, a, down_a, proj, clamp_limit, basis, nullptr);
            else
                gpu::routed_stream_decode<false, Low, true><<<dim3(hidden / 128, slots, down_splits), 256, 0, stream>>>(
                    routes, a, down_a, nullptr, clamp_limit, basis, nullptr, reinterpret_cast<float*>(tail), counters, output);
        };
        if (low.down) down.template operator()<true>(); else down.template operator()<false>();
        if (splits > 1) ++decode_policy.routed;
        ++decode_policy.compact_gate;
        if (ordered) {
            if (cudaGetLastError() != cudaSuccess) return S::Invalid;
            gpu::routed_combine<<<dim3((hidden + 255) / 256, m), 256, 0, stream>>>(routes, proj, y);
        } else ++decode_policy.fused_down;
        decode_policy.low_gate += low.gate;
        decode_policy.low_down += low.down;
        decode_policy.gate_wave += fitq::fits_wave(uint64_t(tiles)*slots*splits, decode_sms,
                                                    decode_policy.m1.gate[low.gate]);
        decode_policy.down_wave += fitq::fits_wave(uint64_t(hidden/128)*slots*down_splits, decode_sms,
                                                    decode_policy.m1.down[low.down]);
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    }
    const bool direct_slots = bf16_slots && stream8 && decode_policy.prefetch8 &&
                              !(hidden%128) && y.dtype == Dtype::F32;
    auto project = [&](bool down, unsigned width) {
        const unsigned chunks = (width + 127) / 128;
        const dim3 grid(chunks, slots);
        if (stream8) {
            const unsigned live = std::min(slots,local_experts);
            const dim3 compact_grid(chunks,live+(slots-live)/8);
            auto launch = [&]<bool Prefetch>() {
                if (down)
                    gpu::stream_m8<false,Prefetch><<<compact_grid,256,0,stream>>>(
                        routes,groups,count,down_a,{},proj,0,{},nullptr,direct_slots);
                else
                    gpu::stream_m8<true,Prefetch><<<compact_grid,256,0,stream>>>(
                        routes,groups,count,a,down_a,nullptr,clamp_limit,basis,counters);
            };
            if (decode_policy.prefetch8) launch.template operator()<true>();
            else launch.template operator()<false>();
            return cudaGetLastError() == cudaSuccess;
        }
        if (grouped) {
            if (down)
                gpu::grouped_decode_product<<<grid, 256, 0, stream>>>(routes, groups, down_a, proj);
            else
                gpu::grouped_gate_up<<<grid, 256, 0, stream>>>(routes, groups, a, down_a, clamp_limit, basis, counters);
            return cudaGetLastError() == cudaSuccess;
        }
        if (skinny && fast) {
            const unsigned global = decode_policy.global_experts;
            const unsigned live = global && global > local_experts
                ? unsigned((uint64_t(slots) * local_experts + global - 1) / global) : slots;
            const auto plan = fitq::plan_decode_split(1, width, hidden, slots,
                decode_policy.split ? decode_sms : 0, decode_policy.resident, available, 2, live);
            if (down) {
                gpu::routed_stream_decode<false><<<grid, 256, 0, stream>>>(routes, a, down_a, proj, clamp_limit, basis, counters);
            } else {
                unsigned splits = 1;
                if (counters && plan.tiles && plan.tiles + slots <= DecodePolicy::ticket_count) {
                    splits = std::min(2u, plan.splits);
                }
                gpu::routed_stream_decode<true><<<dim3(chunks, slots, splits), 256, 0, stream>>>(
                    routes, a, down_a, proj, clamp_limit, basis, counters, reinterpret_cast<float*>(tail),
                    counters ? counters + slots : nullptr);
                if (splits > 1) ++decode_policy.routed;
            }
            return cudaGetLastError() == cudaSuccess;
        }
        const unsigned planes = down ? 1 : 2;
        if (!down && skinny) {
            gpu::routed_gate_up_swiglu_a8<<<dim3(1, slots, tiles), 256, 0, stream>>>(
                routes, a, down_a, proj, clamp_limit, basis);
            return cudaGetLastError() == cudaSuccess;
        }
        gpu::routed_projection<<<dim3((width+127)/128, slots, planes), 256, 0, stream>>>(
            routes, down ? down_a : a, proj, down);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (width >= 256)
            gpu::routed_unrotate<<<dim3(width/256, slots, planes), 256,
                                   4 * std::min(width, 8192u), stream>>>(routes, proj, down);
        return cudaGetLastError() == cudaSuccess;
    };
    if (!project(false, max_inter_width)) return S::Invalid;
    if (!counters)
        gpu::routed_activation<<<slots, 256, 4 * std::min(max_inter_width, 8192u), stream>>>(
            routes, proj, down_a, clamp_limit, basis, skinny || grouped);
    if (cudaGetLastError() != cudaSuccess || !project(true, hidden)) return S::Invalid;
    if (direct_slots) *bf16_slots = proj;
    else gpu::routed_combine<<<dim3((hidden+255)/256, m), 256, 0, stream>>>(routes, proj, y);
    return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
}

DispatchStatus moe_routed_forward(MatrixView x, MatrixView y, std::span<const Fitq20ExpertSlot> local_experts,
                                  std::span<const Route> routes, uint32_t top_k, uint32_t inter_width,
                                  float clamp_limit, Workspace scratch, unsigned sms, bool shared_decode) {
    using S = DispatchStatus;
    const unsigned m = x.rows, h = x.columns;
    const auto need = moe_routed_workspace_bytes(m, h, inter_width, top_k);
    if (!need || routes.size() != uint64_t(m) * top_k || !std::isfinite(clamp_limit) ||
        x.dtype != Dtype::Bf16 || !gpu::valid_matrix_view(x, m, h) ||
        !gpu::valid_matrix_view(y, m, h)) return S::Invalid;
    if (!scratch.data || scratch.bytes < need || (uintptr_t(scratch.data) & 255)) return S::Capacity;
    // A unit-routed shared expert already owns contiguous BF16 rows.
    // Elide route vectors, memset, scatter, gather and the final sum.
    if (shared_decode && top_k == 1 && local_experts.size() == 1 && (m <= 16 || (m <= 64 && decode_policy.grouped)) && y.dtype == Dtype::Bf16) {
        const auto& e = local_experts.front();
        const unsigned d = e.gate.rows;
        bool unit = d && d <= inter_width && e.gate.cols == h && e.up.rows == d &&
                    e.down.rows == h && e.down.cols == d && !e.active_start &&
                    (!e.active_width || e.active_width == d);
        for (unsigned i = 0; unit && i < m; ++i)
            unit = routes[i].row == i && !routes[i].expert && routes[i].weight == 1.f;
        const size_t plane = (2ull * m * d + 255) & ~size_t(255);
        const size_t stage = (4ull * m * std::max(h,d) + 255) & ~size_t(255);
        auto* base = static_cast<uint8_t*>(scratch.data);
        auto view = [&](void* ptr) { return MatrixView{ptr, plane, 2ull*d, m, d, 16, Dtype::Bf16}; };
        SegTab pair{};
        if (unit && e.gate.rot_out <= 128 && e.up.rot_out <= 128 &&
            pair.append(e.gate, view(base)) && pair.append(e.up, view(base + plane))) {
            void* wide = base + 2 * plane;
            const size_t used = 2 * plane + stage;
            Workspace ws{base + used, scratch.bytes - used, scratch.stream};
            RhtA8Rows a{};
            auto rc = prequant_rht_a8(x, e.gate.sign_in, e.gate.rot_in, e.gate.a8_block_size, ws, a);
            if (rc != S::Ok) return rc;
            auto* counters = decode_policy.counters(scratch.stream);
            RhtA8Rows dst{};
            if (m == 1 && counters && e.gate.code < Code::fq4 && e.gate.code == e.up.code &&
                e.gate.layout == 1 && e.up.layout == 1 && !(d%128) && !(h%128) &&
                e.gate.a8_block_size == 128 && e.down.a8_block_size == 128 && e.down.rot_in <= 128 &&
                bind_rht_workspace({base,2*plane,scratch.stream},2,d,128,dst)) {
                dst.rows = 1;
                gpu::shared_pair<<<d/128,256,0,static_cast<cudaStream_t>(scratch.stream)>>>(
                    e,a,dst,clamp_limit,counters);
                if (cudaGetLastError() != cudaSuccess) return S::Invalid;
                ++decode_policy.shared;
                return linear_prequant(dst,e.down,y,scratch.stream,sms,wide,scratch.bytes-2*plane);
            }
            const auto split_stage = [&](unsigned cols, unsigned block) -> size_t {
                const auto bytes = rht_workspace_bytes(m, cols, block);
                return bytes <= ws.bytes ? ws.bytes - bytes : 0;
            };
            const size_t gu_bytes = split_stage(h, e.gate.a8_block_size);
            if (gu_bytes >= stage) wide = base + scratch.bytes - gu_bytes;
            // A contiguous shared expert can use the existing cp.async M32 tile
            // directly. Keep independent weight formats and rotation checks.
            const bool tile32 = decode_policy.shared32 && m > 16 && m <= 32 &&
                e.gate.layout == 1 && e.up.layout == 1 && e.down.layout == 1 &&
                a.b_a8 == 128 && e.down.a8_block_size == 128 && e.down.rot_out <= 128;
            if (tile32) {
                for (unsigned p = 0; p < pair.count; ++p) {
                    const auto& seg = pair.segments[p];
                    rc = linear_prequant(a, seg.weight, seg.output, scratch.stream, sms, nullptr, 0);
                    if (rc != S::Ok) return rc;
                }
                ++decode_policy.shared_tiles;
            } else rc = linear_group_prequant(a, pair, scratch.stream, sms, wide, std::max(stage, gu_bytes));
            if (rc != S::Ok) return rc;
            rc = prequant_clamped_swiglu_rht_a8(base, base + plane, m, d, clamp_limit, e.down.sign_in,
                                               e.down.rot_in, e.down.a8_block_size, ws, a);
            if (rc != S::Ok) return rc;
            const size_t down_bytes = split_stage(d, e.down.a8_block_size);
            wide = down_bytes >= stage ? base + scratch.bytes - down_bytes : base + 2 * plane;
            ++decode_policy.shared;
            return linear_prequant(a, e.down, y, scratch.stream, sms, tile32 ? nullptr : wide,
                                   tile32 ? 0 : std::max(stage, down_bytes));
        }
    }
    std::vector<std::vector<unsigned>> groups(local_experts.size());
    for (size_t i = 0; i < routes.size(); ++i) {
        const auto& route = routes[i];
        if (route.expert == UINT32_MAX) continue;
        if (route.expert >= groups.size() || route.row != i / top_k || !std::isfinite(route.weight))
            return S::Invalid;
        auto& ids = groups[route.expert];
        if (!ids.empty() && ids.back() / top_k == route.row) return S::Invalid;
        ids.push_back(i);
    }
    auto st = static_cast<cudaStream_t>(scratch.stream);
    auto* base = static_cast<uint8_t*>(scratch.data);
    auto take = [&](uint64_t bytes) {
        auto* ptr = base;
        base += (bytes + 255) & ~uint64_t(255);
        return ptr;
    };
    const uint64_t partial_bytes = 4ull * m * top_k * h;
    auto* partial = reinterpret_cast<float*>(take(partial_bytes));
    auto* io = reinterpret_cast<__nv_bfloat16*>(take(2ull * m * h));
    auto* gate = take(2ull * m * inter_width);
    auto* up = take(2ull * m * inter_width);
    const uint64_t wide_bytes = 4ull * m * std::max(h, inter_width);
    auto* wide = take(wide_bytes);
    Workspace ws{base, need - uint64_t(base - static_cast<uint8_t*>(scratch.data)), scratch.stream};
    if (cudaMemsetAsync(partial, 0, partial_bytes, st) != cudaSuccess) return S::Invalid;
    const unsigned blocks = (h + 255) / 256;
    for (size_t e = 0; e < groups.size(); ++e) {
        const auto& ids = groups[e];
        const unsigned n = ids.size();
        if (!n) continue;
        const auto& w = local_experts[e];
        const unsigned d = w.gate.rows;
        if (!w.gate.valid() || !w.up.valid() || !w.down.valid() || d > inter_width ||
            w.gate.cols != h || w.up.cols != h || w.up.rows != d || w.down.cols != d ||
            w.down.rows != h) return S::Invalid;
        auto transfer = [&]<bool Scatter>() {
            for (unsigned first = 0; first < n; first += gpu::MoeBatch::capacity) {
                gpu::MoeBatch batch{};
                unsigned count = std::min(n - first, gpu::MoeBatch::capacity);
                for (unsigned i = 0; i < count; ++i) {
                    batch.slot[i] = ids[first + i];
                    batch.weight[i] = routes[batch.slot[i]].weight;
                }
                gpu::moe_rows<Scatter><<<dim3(blocks, count), 256, 0, st>>>(batch, x, io, partial, first, top_k);
            }
            return cudaGetLastError() == cudaSuccess;
        };
        if (!transfer.template operator()<false>()) return S::Invalid;
        auto view = [n](void* p, unsigned cols) {
            return MatrixView{p, 2ull * n * cols, 2ull * cols, n, cols, 16, Dtype::Bf16};
        };
        RhtA8Rows a{};
        auto quant = [&](const Fitq20Weight& proj) {
            return prequant_rht_a8(view(io, h), proj.sign_in, proj.rot_in, proj.a8_block_size, ws, a);
        };
        auto project = [&](const Fitq20Weight& proj, void* dst) {
            return linear_prequant(a, proj, view(dst, proj.rows), st, sms, wide, wide_bytes);
        };
        auto rc = quant(w.gate);
        if (rc != S::Ok) return rc;
        SegTab pair{};
        pair.append(w.gate, view(gate, d));
        const bool same = pair.append(w.up, view(up, d));
        // linear_prequant selects streaming IMMA for 1..16 rows. Larger
        // groups can share a gate/up dispatch when the input bases match.
        if (same && n > 16 && w.gate.rot_out <= 128 && w.up.rot_out <= 128) {
            rc = linear_group_prequant(a, pair, st, sms, wide, wide_bytes);
        } else {
            rc = project(w.gate, gate);
            if (rc == S::Ok && !same) rc = quant(w.up);
            if (rc == S::Ok) rc = project(w.up, up);
        }
        if (rc != S::Ok) return rc;
        if (w.active_width) {
            if (w.active_start >= d || w.active_width > d - w.active_start) return S::Invalid;
            auto clear = [&](unsigned start, unsigned width) {
                return !width || cudaMemset2DAsync(gate + 2ull * start, 2ull * d, 0, 2ull * width, n, st) == cudaSuccess;
            };
            const unsigned end = w.active_start + w.active_width;
            if (!clear(0, w.active_start) || !clear(end, d - end)) return S::Invalid;
        }
        rc = prequant_clamped_swiglu_rht_a8(gate, up, n, d, clamp_limit, w.down.sign_in,
                                             w.down.rot_in, w.down.a8_block_size, ws, a);
        if (rc != S::Ok) return rc;
        rc = project(w.down, io);
        if (rc != S::Ok) return rc;
        if (!transfer.template operator()<true>()) return S::Invalid;
    }
    gpu::moe_combine_rows<<<dim3(blocks, std::min(m, 65535u)), 256, 0, st>>>(partial, y, top_k);
    return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
}
} // namespace hdlab::fitq20
#include "quant/fitq20/fitq20_grouped.cuh"
#include "quant/fitq20/fitq20_dense_lt.cuh"
#include "quant/fitq20/fitq20_twostage.cuh"

#endif // HDLAB_ENABLE_FITQ20_MOE
