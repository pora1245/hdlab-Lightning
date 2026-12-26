// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_linear.cuh"
#include "quant/fitq20/fitq20_rht.cuh"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hdlab::fitq20 {
namespace gpu {

// Fast 1-CTA-per-row RHT + Block-128 A8 kernel for rot_in <= 128 and b_a8 == 128.
// Zero SMEM for RHT, exact per-128-block amax/scale/sum_a, computes exact row weighted_sum.
__global__ __launch_bounds__(256, 4)
void rht_a8_fast128_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                           uint32_t rot_in, RhtA8Rows out) {
    const uint32_t row = blockIdx.x;
    if (row >= out.rows) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = out.num_blocks; // K / 128
    auto* xq_u32 = reinterpret_cast<uint32_t*>(out.xq + static_cast<size_t>(row) * out.cols);
    float* sc_row = out.scales + static_cast<size_t>(row) * n_blocks;

    float local_wsum = 0.0f;
    for (uint32_t b = warp; b < n_blocks; b += 8u) {
        const uint32_t col4 = b * 32u + lane;
        float4 v = load_signed_input4(input, row, col4, sign_in);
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

__global__ __launch_bounds__(256, 2)
void rht_a8_wide_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                        uint32_t rot_in, RhtA8Rows out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.x;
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


// Exact whole-token A8 kernel (b_a8 == K, arbitrary K % 16 == 0, any power-of-2 rot_in <= 8192).
// Dynamic SMEM: (rot_in > 128) ? rot_in * sizeof(float) : 0.
__global__ __launch_bounds__(256, 2)
void rht_a8_whole_token_kernel(MatrixView input, const uint32_t* __restrict__ sign_in,
                               uint32_t rot_in, RhtA8Rows out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.x;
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
            float4 v = (i4 < K4) ? load_signed_input4(input, row, i4, sign_in)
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
            float4 v = (i4 < K4) ? load_signed_input4(input, row, i4, sign_in)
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
__global__ __launch_bounds__(256, 2)
void apply_rot_out_wide_kernel(MatrixView src_in, MatrixView dst_out,
                               const uint32_t* __restrict__ out_signs, uint32_t rot_out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.y;
    const uint32_t blk = blockIdx.x;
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

template<Code C, uint32_t WN, uint32_t WK>
__global__ __launch_bounds__(32 * WN * WK, (WN * WK <= 8u) ? 4 : ((WN * WK <= 16u) ? 2 : 1))
void gemv_a8_kernel(const __grid_constant__ GroupLaunch grp, RhtA8Rows x) {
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
            if (r < w.rows) {
                float y = __fmul_rn(smem_out[tid], rsqrtf(static_cast<float>(w.rot_out)));
                y = apply_sign_bit(y, w.out_signs, r);
                write_matrix_elem(out, 0u, r, y);
            }
        }
    }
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

DispatchStatus init_gpu() {
    auto cfg = [](const void* fn, size_t smem = 0u) -> bool {
        return configure_sm80_kernel_attrs(fn, smem) == cudaSuccess;
    };
    auto cfg_stream = [](const void* fn, int carveout = 25) -> bool {
        return fn && cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) == cudaSuccess;
    };
    if (!cfg(reinterpret_cast<const void*>(gpu::rht_a8_fast128_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_512_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_512_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_4096_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_512_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::fused_swiglu_rht_a8_512_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_wide_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_wide_multicta_kernel)) ||
        !cfg(reinterpret_cast<const void*>(gpu::rht_a8_whole_token_kernel)) ||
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
        bool fusable = (((layout0 == 1u) ? (x.rows <= 16u) : (x.rows <= 8u)) || sm80_prefill_cand) &&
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
