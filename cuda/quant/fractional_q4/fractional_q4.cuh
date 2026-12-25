#pragma once

#include "quant/fractional_q4/fractional_q4.hpp"
#include "core/sm80_common.hpp"
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::fq4 {

// A pair of warps owns one 32-column stripe. Transpose the stripe
// sequence across CTAs so even aligned projections share the same A tile.
struct Stripe { unsigned segment, base; };

template<class Batch>
HDLAB_HD constexpr Stripe projection_stripe(const Batch& b, unsigned tile, unsigned tiles, unsigned pair) {
    unsigned stripe = tile + tiles * pair;
    for (unsigned i = 0; i < b.count; ++i) {
        const unsigned count = 1 + (b.segs[i].N - 1) / 32;
        if (stripe < count) return {i, stripe * 32};
        stripe -= count;
    }
    return {b.count, 0};
}

[[maybe_unused]] constexpr bool fills_imma_wave(unsigned rows, unsigned tiles, unsigned sms) {
    return rows && sms && uint64_t(1 + (rows - 1) / 64) * tiles >= sms;
}

template<bool SwiGLU, bool Multi>
HDLAB_HD constexpr unsigned tile_column(unsigned j) {
    if constexpr (SwiGLU) return (j / 32) * 16 + j % 16;
    if constexpr (Multi) return j % 32;
    return j;
}

#ifdef __CUDACC__

struct MultiSeg {
    const uint8_t* packed{};
    const uint16_t* scale{};
    const uint16_t* offset{};
    uint32_t N{};
    __nv_bfloat16* out{};
};

struct MultiBatch {
    static constexpr uint32_t max_segs = 4;
    uint32_t K{};
    uint32_t count{};
    uint32_t total_rows{};
    MultiSeg segs[max_segs]{};
};

__device__ __forceinline__ void unpack_nibbles_u32(uint32_t w, uint32_t& q0, uint32_t& q1) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    q0 = __byte_perm(lo, hi, 0x5140u);
    q1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                    "l"(src)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))) : "memory");
}

__device__ __forceinline__ uint32_t swz64(uint32_t row, uint32_t vec16) {
    return vec16 ^ ((row >> 1u) & 3u);
}

// Reusable device epilogue helper: quantize one BF16 row already resident in shared memory
// into ActQ8View (1 warp per 256-group, ZERO per-group CTA barriers).
// Caller provides sm_max[NUM_WARPS] and sm_inv_scale; amax_local is per-thread absmax.
template<uint32_t NUM_WARPS>
__device__ __forceinline__ void quant_smem_bf16_to_act_q8(
    const __nv_bfloat16* sm_x,
    float amax_local,
    int8_t* q_row,
    float* scale_ptr,
    int32_t* gsum_row,
    uint32_t K,
    float* sm_max,
    float& sm_inv_scale) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax_local = fmaxf(amax_local, __shfl_xor_sync(0xffffffffu, amax_local, off));
    }
    if (lane == 0) sm_max[warp] = amax_local;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? sm_max[lane] : 0.0f;
        #pragma unroll
        for (int off = (NUM_WARPS >> 1); off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            const float raw_s = fmaxf(v * (1.0f / 127.0f), 5.960464477539063e-8f); // 2^-24
            const __half sh = __float2half_rn(raw_s);
            const float s = __half2float(sh);
            *scale_ptr = s;
            sm_inv_scale = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_scale = sm_inv_scale;
    const uint32_t num_groups = K / GROUP_SIZE;
    const uint4* xrow4 = reinterpret_cast<const uint4*>(sm_x);
    uint2* qrow2 = reinterpret_cast<uint2*>(q_row);

    for (uint32_t g = warp; g < num_groups; g += NUM_WARPS) {
        const uint32_t idx8 = g * 32u + lane;
        const uint4 xv = xrow4[idx8];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));

        int32_t q0 = max(-127, min(127, __float2int_rn(a0.x * inv_scale)));
        int32_t q1 = max(-127, min(127, __float2int_rn(a0.y * inv_scale)));
        int32_t q2 = max(-127, min(127, __float2int_rn(a1.x * inv_scale)));
        int32_t q3 = max(-127, min(127, __float2int_rn(a1.y * inv_scale)));
        int32_t q4 = max(-127, min(127, __float2int_rn(a2.x * inv_scale)));
        int32_t q5 = max(-127, min(127, __float2int_rn(a2.y * inv_scale)));
        int32_t q6 = max(-127, min(127, __float2int_rn(a3.x * inv_scale)));
        int32_t q7 = max(-127, min(127, __float2int_rn(a3.y * inv_scale)));

        uint32_t p0 = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                      ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
        uint32_t p1 = (uint32_t(q4) & 0xFFu) | ((uint32_t(q5) & 0xFFu) << 8) |
                      ((uint32_t(q6) & 0xFFu) << 16) | ((uint32_t(q7) & 0xFFu) << 24);
        qrow2[idx8] = uint2{p0, p1};

        int32_t wsum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) gsum_row[g] = wsum;
    }
}

// Parallelized dynamic per-token symmetric INT8 activation quantizer + exact per-256-group int32 sum.
// 512 threads (16 warps): 1 warp per 256-group, ZERO per-group __syncthreads.
static __global__ __launch_bounds__(512, 2)
void prequant_act_i8_kernel(const __nv_bfloat16* __restrict__ x,
                            int8_t* __restrict__ q_out,
                            float* __restrict__ scale_out,
                            int32_t* __restrict__ gsum_out,
                            uint32_t M,
                            uint32_t K) {
    constexpr uint32_t NUM_WARPS = 16u;
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t k_vec8 = K >> 3;

    const uint4* xrow4 = reinterpret_cast<const uint4*>(x + size_t(m) * K);
    uint2* qrow2 = reinterpret_cast<uint2*>(q_out + size_t(m) * K);
    int32_t* gsrow = gsum_out + size_t(m) * num_groups;

    __shared__ float sm_max[NUM_WARPS];
    __shared__ float sm_inv_scale;

    float amax = 0.0f;
    for (uint32_t k8 = tid; k8 < k_vec8; k8 += NUM_WARPS * 32u) {
        const uint4 xv = __ldg(xrow4 + k8);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        amax = fmaxf(amax, fmaxf(fabsf(a0.x), fabsf(a0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a1.x), fabsf(a1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a2.x), fabsf(a2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a3.x), fabsf(a3.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) sm_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? sm_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            const float raw_s = fmaxf(v * (1.0f / 127.0f), 5.960464477539063e-8f);
            const __half sh = __float2half_rn(raw_s);
            const float s = __half2float(sh);
            scale_out[m] = s;
            sm_inv_scale = (s > 0.0f) ? (1.0f / s) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_scale = sm_inv_scale;

    for (uint32_t g = warp; g < num_groups; g += NUM_WARPS) {
        const uint32_t idx8 = g * 32u + lane;
        const uint4 xv = __ldg(xrow4 + idx8);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));

        int32_t q0 = max(-127, min(127, __float2int_rn(a0.x * inv_scale)));
        int32_t q1 = max(-127, min(127, __float2int_rn(a0.y * inv_scale)));
        int32_t q2 = max(-127, min(127, __float2int_rn(a1.x * inv_scale)));
        int32_t q3 = max(-127, min(127, __float2int_rn(a1.y * inv_scale)));
        int32_t q4 = max(-127, min(127, __float2int_rn(a2.x * inv_scale)));
        int32_t q5 = max(-127, min(127, __float2int_rn(a2.y * inv_scale)));
        int32_t q6 = max(-127, min(127, __float2int_rn(a3.x * inv_scale)));
        int32_t q7 = max(-127, min(127, __float2int_rn(a3.y * inv_scale)));

        uint32_t p0 = (uint32_t(q0) & 0xFFu) | ((uint32_t(q1) & 0xFFu) << 8) |
                      ((uint32_t(q2) & 0xFFu) << 16) | ((uint32_t(q3) & 0xFFu) << 24);
        uint32_t p1 = (uint32_t(q4) & 0xFFu) | ((uint32_t(q5) & 0xFFu) << 8) |
                      ((uint32_t(q6) & 0xFFu) << 16) | ((uint32_t(q7) & 0xFFu) << 24);
        qrow2[idx8] = uint2{p0, p1};

        int32_t wsum = (q0 + q1 + q2 + q3) + (q4 + q5 + q6 + q7);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) gsrow[g] = wsum;
    }
}

__device__ __forceinline__ int32_t dp4a_unpacked(const uint32_t q[8], uint4 xa, uint4 xb) {
    int32_t dot = 0;
    dot = __dp4a(int(q[0]), int(xa.x), dot);
    dot = __dp4a(int(q[1]), int(xa.y), dot);
    dot = __dp4a(int(q[2]), int(xa.z), dot);
    dot = __dp4a(int(q[3]), int(xa.w), dot);
    dot = __dp4a(int(q[4]), int(xb.x), dot);
    dot = __dp4a(int(q[5]), int(xb.y), dot);
    dot = __dp4a(int(q[6]), int(xb.z), dot);
    dot = __dp4a(int(q[7]), int(xb.w), dot);
    return dot;
}

__device__ __forceinline__ void unpack_u4_to_q8(uint4 p, uint32_t q[8]) {
    unpack_nibbles_u32(p.x, q[0], q[1]);
    unpack_nibbles_u32(p.y, q[2], q[3]);
    unpack_nibbles_u32(p.z, q[4], q[5]);
    unpack_nibbles_u32(p.w, q[6], q[7]);
}

__device__ __forceinline__ int32_t qwarp_reduce_sum(int32_t dot, uint32_t qmask) {
    dot += __shfl_xor_sync(qmask, dot, 4);
    dot += __shfl_xor_sync(qmask, dot, 2);
    dot += __shfl_xor_sync(qmask, dot, 1);
    return dot;
}

// Allow more registers for selected Hopper/Blackwell decode and stream tiles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
inline constexpr bool wide_register_budget = true;
#else
inline constexpr bool wide_register_budget = false;
#endif

// W4A8 Decode GEMV supporting M_BATCH in {1, 2, 4, 8, 16}.
// Loads and unpacks each 4-bit weight ONCE and reuses across all M_BATCH tokens (L1/L2 cached activations).
template<uint32_t M_BATCH, uint32_t ROWS_PER_WARP, class OutT, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, (M_BATCH >= 16 || (wide_register_budget && ROWS_PER_WARP == 2)) ? 6 : 8)
void fq4_w4a8_gemv_kernel(const uint8_t* __restrict__ packed,
                          const uint16_t* __restrict__ scale,
                          const uint16_t* __restrict__ offset,
                          const int8_t* __restrict__ x_q,
                          const float* __restrict__ a_scale,
                          const int32_t* __restrict__ x_gsum,
                          OutT* __restrict__ out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * WARPS + warp) * ROWS_PER_WARP;
    if (n0 >= N) return;

    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t lane_g = lane & 7u;
    const uint32_t qwarp = lane >> 3;
    const uint32_t qmask = 0xFFu << (qwarp * 8u);
    const uint4* w_base4 = reinterpret_cast<const uint4*>(packed);

    float acc_f[ROWS_PER_WARP][M_BATCH];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS_PER_WARP; ++r)
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) acc_f[r][m] = 0.0f;

    const bool full_rows = (n0 + ROWS_PER_WARP <= N);
    if (full_rows) {
        #pragma unroll 2
        for (uint32_t g = qwarp; g < num_groups; g += 4u) {
            uint4 pw[ROWS_PER_WARP];
            float sc[ROWS_PER_WARP], off[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                const size_t n = n0 + r;
                pw[r] = __ldg(w_base4 + (n * num_groups + g) * 8u + lane_g);
                if (lane_g == 0) {
                    sc[r] = fp16_bits_to_f32(__ldg(scale + n * num_groups + g));
                    off[r] = fp16_bits_to_f32(__ldg(offset + n * num_groups + g));
                }
            }
            uint32_t q[ROWS_PER_WARP][8];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) unpack_u4_to_q8(pw[r], q[r]);
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                if (m < M) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(
                        x_q + size_t(m) * K + size_t(g) * GROUP_SIZE + lane_g * 32u);
                    const uint4 xa = __ldg(x4);
                    const uint4 xb = __ldg(x4 + 1);
                    const float xs = (lane_g == 0) ? float(__ldg(x_gsum + size_t(m) * num_groups + g)) : 0.0f;
                    #pragma unroll
                    for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                        const int32_t dot = qwarp_reduce_sum(dp4a_unpacked(q[r], xa, xb), qmask);
                        if (lane_g == 0) {
                            acc_f[r][m] = __fmaf_rn(sc[r], __fmaf_rn(off[r], xs, float(dot)), acc_f[r][m]);
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t g = qwarp; g < num_groups; g += 4u) {
            uint4 pw[ROWS_PER_WARP];
            float sc[ROWS_PER_WARP], off[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                const size_t n = n0 + r;
                if (n < N) {
                    pw[r] = __ldg(w_base4 + (n * num_groups + g) * 8u + lane_g);
                    if (lane_g == 0) {
                        sc[r] = fp16_bits_to_f32(__ldg(scale + n * num_groups + g));
                        off[r] = fp16_bits_to_f32(__ldg(offset + n * num_groups + g));
                    }
                }
            }
            uint32_t q[ROWS_PER_WARP][8];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                if (n0 + r < N) unpack_u4_to_q8(pw[r], q[r]);
            }
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                if (m < M) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(
                        x_q + size_t(m) * K + size_t(g) * GROUP_SIZE + lane_g * 32u);
                    const uint4 xa = __ldg(x4);
                    const uint4 xb = __ldg(x4 + 1);
                    const float xs = (lane_g == 0) ? float(__ldg(x_gsum + size_t(m) * num_groups + g)) : 0.0f;
                    #pragma unroll
                    for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                        if (n0 + r < N) {
                            const int32_t dot = qwarp_reduce_sum(dp4a_unpacked(q[r], xa, xb), qmask);
                            if (lane_g == 0) {
                                acc_f[r][m] = __fmaf_rn(sc[r], __fmaf_rn(off[r], xs, float(dot)), acc_f[r][m]);
                            }
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
        if (n0 + r < N) {
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                if (m < M) {
                    float v = acc_f[r][m];
                    v += __shfl_xor_sync(0xffffffffu, v, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    if (lane == 0) {
                        const float y = v * __ldg(a_scale + m);
                        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                            out[size_t(m) * N + (n0 + r)] = __float2bfloat16_rn(y);
                        } else {
                            out[size_t(m) * N + (n0 + r)] = y;
                        }
                    }
                }
            }
        }
    }
}

// Generic fused multi-segment W4A8 decode GEMV (up to 4 projections sharing ActQ8View).
// Explicit pointer selection ensures 0 B stack frame. Supports M_BATCH in {1, 2, 4, 8, 16}.
template<uint32_t M_BATCH, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, M_BATCH >= 16 ? 6 : 8)
void fq4_w4a8_gemv_multi_kernel(MultiBatch b,
                                const int8_t* __restrict__ x_q,
                                const float* __restrict__ a_scale,
                                const int32_t* __restrict__ x_gsum,
                                uint32_t M) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gr = blockIdx.x * WARPS + warp;
    if (gr >= b.total_rows) return;

    const uint8_t* spk = b.segs[0].packed;
    const uint16_t* ssc = b.segs[0].scale;
    const uint16_t* sof = b.segs[0].offset;
    uint32_t sn = b.segs[0].N;
    __nv_bfloat16* sout = b.segs[0].out;
    uint32_t lrow = gr;
    if (b.count > 1u && lrow >= sn) {
        lrow -= sn; spk = b.segs[1].packed; ssc = b.segs[1].scale; sof = b.segs[1].offset; sn = b.segs[1].N; sout = b.segs[1].out;
        if (b.count > 2u && lrow >= sn) {
            lrow -= sn; spk = b.segs[2].packed; ssc = b.segs[2].scale; sof = b.segs[2].offset; sn = b.segs[2].N; sout = b.segs[2].out;
            if (b.count > 3u && lrow >= sn) {
                lrow -= sn; spk = b.segs[3].packed; ssc = b.segs[3].scale; sof = b.segs[3].offset; sn = b.segs[3].N; sout = b.segs[3].out;
            }
        }
    }

    const uint32_t num_groups = b.K / GROUP_SIZE;
    const uint32_t lane_g = lane & 7u;
    const uint32_t qwarp = lane >> 3;
    const uint32_t qmask = 0xFFu << (qwarp * 8u);
    const uint4* w_row4 = reinterpret_cast<const uint4*>(spk) + size_t(lrow) * num_groups * 8u;
    const uint16_t* s_row = ssc + size_t(lrow) * num_groups;
    const uint16_t* o_row = sof + size_t(lrow) * num_groups;

    float acc_f[M_BATCH] = {};
    #pragma unroll 2
    for (uint32_t g = qwarp; g < num_groups; g += 4u) {
        const uint4 p = __ldg(w_row4 + size_t(g) * 8u + lane_g);
        uint32_t q[8];
        unpack_u4_to_q8(p, q);
        float sc = 0.0f, off = 0.0f;
        if (lane_g == 0) {
            sc = fp16_bits_to_f32(__ldg(s_row + g));
            off = fp16_bits_to_f32(__ldg(o_row + g));
        }
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4* x4 = reinterpret_cast<const uint4*>(
                    x_q + size_t(m) * b.K + size_t(g) * GROUP_SIZE + lane_g * 32u);
                const uint4 xa = __ldg(x4);
                const uint4 xb = __ldg(x4 + 1);
                const int32_t dot = qwarp_reduce_sum(dp4a_unpacked(q, xa, xb), qmask);
                if (lane_g == 0) {
                    const float xs = float(__ldg(x_gsum + size_t(m) * num_groups + g));
                    acc_f[m] = __fmaf_rn(sc, __fmaf_rn(off, xs, float(dot)), acc_f[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < M_BATCH; ++m) {
        if (m < M) {
            float v = acc_f[m];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            if (lane == 0) {
                sout[size_t(m) * sn + lrow] = __float2bfloat16_rn(v * __ldg(a_scale + m));
            }
        }
    }
}

// Fused gate + up + SwiGLU W4A8 decode GEMV (M_BATCH in {1, 2, 4, 8, 16}).
template<uint32_t M_BATCH, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, M_BATCH >= 16 ? 4 : (M_BATCH >= 8 ? 6 : 8))
void fq4_w4a8_gemv_swiglu_kernel(const uint8_t* __restrict__ g_packed,
                                 const uint16_t* __restrict__ g_scale,
                                 const uint16_t* __restrict__ g_offset,
                                 const uint8_t* __restrict__ u_packed,
                                 const uint16_t* __restrict__ u_scale,
                                 const uint16_t* __restrict__ u_offset,
                                 const int8_t* __restrict__ x_q,
                                 const float* __restrict__ a_scale,
                                 const int32_t* __restrict__ x_gsum,
                                 __nv_bfloat16* __restrict__ out,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * WARPS + warp;
    if (n >= N) return;

    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t lane_g = lane & 7u;
    const uint32_t qwarp = lane >> 3;
    const uint32_t qmask = 0xFFu << (qwarp * 8u);
    const uint4* gw4 = reinterpret_cast<const uint4*>(g_packed) + size_t(n) * num_groups * 8u;
    const uint4* uw4 = reinterpret_cast<const uint4*>(u_packed) + size_t(n) * num_groups * 8u;
    const uint16_t* gs_row = g_scale + size_t(n) * num_groups;
    const uint16_t* go_row = g_offset + size_t(n) * num_groups;
    const uint16_t* us_row = u_scale + size_t(n) * num_groups;
    const uint16_t* uo_row = u_offset + size_t(n) * num_groups;

    float ag[M_BATCH] = {};
    float au[M_BATCH] = {};
    #pragma unroll 2
    for (uint32_t g = qwarp; g < num_groups; g += 4u) {
        const uint4 pg = __ldg(gw4 + size_t(g) * 8u + lane_g);
        const uint4 pu = __ldg(uw4 + size_t(g) * 8u + lane_g);
        uint32_t qg[8], qu[8];
        unpack_u4_to_q8(pg, qg);
        unpack_u4_to_q8(pu, qu);
        float gsc = 0.0f, gof = 0.0f, usc = 0.0f, uof = 0.0f;
        if (lane_g == 0) {
            gsc = fp16_bits_to_f32(__ldg(gs_row + g));
            gof = fp16_bits_to_f32(__ldg(go_row + g));
            usc = fp16_bits_to_f32(__ldg(us_row + g));
            uof = fp16_bits_to_f32(__ldg(uo_row + g));
        }
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4* x4 = reinterpret_cast<const uint4*>(
                    x_q + size_t(m) * K + size_t(g) * GROUP_SIZE + lane_g * 32u);
                const uint4 xa = __ldg(x4);
                const uint4 xb = __ldg(x4 + 1);
                const int32_t dg = qwarp_reduce_sum(dp4a_unpacked(qg, xa, xb), qmask);
                const int32_t du = qwarp_reduce_sum(dp4a_unpacked(qu, xa, xb), qmask);
                if (lane_g == 0) {
                    const float xs = float(__ldg(x_gsum + size_t(m) * num_groups + g));
                    ag[m] = __fmaf_rn(gsc, __fmaf_rn(gof, xs, float(dg)), ag[m]);
                    au[m] = __fmaf_rn(usc, __fmaf_rn(uof, xs, float(du)), au[m]);
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < M_BATCH; ++m) {
        if (m < M) {
            float vg = ag[m], vu = au[m];
            vg += __shfl_xor_sync(0xffffffffu, vg, 16);
            vg += __shfl_xor_sync(0xffffffffu, vg, 8);
            vu += __shfl_xor_sync(0xffffffffu, vu, 16);
            vu += __shfl_xor_sync(0xffffffffu, vu, 8);
            if (lane == 0) {
                const float as = __ldg(a_scale + m);
                const float g = __bfloat162float(__float2bfloat16_rn(vg * as));
                const float u = __bfloat162float(__float2bfloat16_rn(vu * as));
                out[size_t(m) * N + n] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
            }
        }
    }
}

// Low-register 2-stage cp.async SM80 IMMA kernel for small batches (M=5..32) and narrow N projections.
template<uint32_t BM, uint32_t BN, uint32_t WM_COUNT, uint32_t WN_COUNT,
         uint32_t WT_M, uint32_t WT_N, uint32_t MIN_BLOCKS, class OutT>
static __global__ __launch_bounds__(WM_COUNT * WN_COUNT * 32, MIN_BLOCKS)
void fq4_w4a8_imma_v2_kernel(const uint8_t* __restrict__ packed,
                             const uint16_t* __restrict__ scale,
                             const uint16_t* __restrict__ offset,
                             const int8_t* __restrict__ x_q,
                             const float* __restrict__ a_scale,
                             const int32_t* __restrict__ x_gsum,
                             OutT* __restrict__ out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K) {
    static_assert(BM == WM_COUNT * WT_M * 16u);
    static_assert(BN == WN_COUNT * WT_N * 8u);
    constexpr uint32_t BK = 64u;
    constexpr uint32_t BK_PK = BK / 2u;
    constexpr uint32_t A_STRIDE = BK + 16u;
    constexpr uint32_t B_STRIDE = BK_PK + 16u;
    constexpr uint32_t THREADS = WM_COUNT * WN_COUNT * 32u;
    constexpr uint32_t A_VECS = BM * (BK / 16u);
    constexpr uint32_t B_VECS = BN * (BK_PK / 16u);

    alignas(16) __shared__ int8_t sm_a[2][BM][A_STRIDE];
    alignas(16) __shared__ uint8_t sm_b_pk[2][BN][B_STRIDE];

    const uint32_t m_base = blockIdx.y * BM;
    const uint32_t n_base = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = (warp / WN_COUNT) * (WT_M * 16u);
    const uint32_t wn = (warp % WN_COUNT) * (WT_N * 8u);
    const uint32_t row_t = lane >> 2;
    const uint32_t col_t = lane & 3u;
    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t total_steps = num_groups * 4u;
    const uint32_t stride_pk = K / 2u;

    auto issue_load = [&](uint32_t step) {
        const uint32_t buf = step & 1u;
        const uint32_t k_off = step * BK;
        #pragma unroll
        for (uint32_t idx = tid; idx < A_VECS; idx += THREADS) {
            const uint32_t a_row = idx >> 2;
            const uint32_t a_col = (idx & 3u) * 16u;
            const uint32_t gm = m_base + a_row;
            int8_t* dst = &sm_a[buf][a_row][a_col];
            if (gm < M) cp_async_16(dst, x_q + size_t(gm) * K + k_off + a_col);
            else *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
        }
        #pragma unroll
        for (uint32_t idx = tid; idx < B_VECS; idx += THREADS) {
            const uint32_t b_row = idx >> 1;
            const uint32_t b_col = (idx & 1u) * 16u;
            const uint32_t gn = n_base + b_row;
            uint8_t* dst = &sm_b_pk[buf][b_row][b_col];
            if (gn < N) cp_async_16(dst, packed + size_t(gn) * stride_pk + (k_off >> 1) + b_col);
            else *reinterpret_cast<uint4*>(dst) = uint4{0u, 0u, 0u, 0u};
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc_f[WT_M][WT_N][4] = {};
    int32_t acc_i[WT_M][WT_N][4];
    issue_load(0u);
    for (uint32_t step = 0; step < total_steps; ++step) {
        if (step + 1u < total_steps) {
            issue_load(step + 1u);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        const uint32_t buf = step & 1u;
        const uint32_t sk = step & 3u;
        if (sk == 0u) {
            #pragma unroll
            for (uint32_t mt = 0; mt < WT_M; ++mt)
                #pragma unroll
                for (uint32_t nt = 0; nt < WT_N; ++nt)
                    acc_i[mt][nt][0] = acc_i[mt][nt][1] = acc_i[mt][nt][2] = acc_i[mt][nt][3] = 0;
        }
        #pragma unroll
        for (uint32_t ks = 0; ks < 2u; ++ks) {
            const uint32_t k_a = ks * 32u + col_t * 4u;
            const uint32_t k_b = ks * 16u + col_t * 2u;
            uint32_t af[WT_M][4];
            #pragma unroll
            for (uint32_t mt = 0; mt < WT_M; ++mt) {
                const uint32_t ar = wm + mt * 16u + row_t;
                af[mt][0] = *reinterpret_cast<const uint32_t*>(&sm_a[buf][ar][k_a]);
                af[mt][1] = *reinterpret_cast<const uint32_t*>(&sm_a[buf][ar + 8u][k_a]);
                af[mt][2] = *reinterpret_cast<const uint32_t*>(&sm_a[buf][ar][k_a + 16u]);
                af[mt][3] = *reinterpret_cast<const uint32_t*>(&sm_a[buf][ar + 8u][k_a + 16u]);
            }
            #pragma unroll
            for (uint32_t nt = 0; nt < WT_N; ++nt) {
                const uint32_t br = wn + nt * 8u + row_t;
                const uint32_t pk0 = *reinterpret_cast<const uint16_t*>(&sm_b_pk[buf][br][k_b]);
                const uint32_t pk1 = *reinterpret_cast<const uint16_t*>(&sm_b_pk[buf][br][k_b + 8u]);
                const uint32_t lo0 = pk0 & 0x0F0Fu, hi0 = (pk0 >> 4) & 0x0F0Fu;
                const uint32_t lo1 = pk1 & 0x0F0Fu, hi1 = (pk1 >> 4) & 0x0F0Fu;
                const uint32_t b0 = __byte_perm(lo0, hi0, 0x5140u);
                const uint32_t b1 = __byte_perm(lo1, hi1, 0x5140u);
                #pragma unroll
                for (uint32_t mt = 0; mt < WT_M; ++mt) {
                    int32_t* d = acc_i[mt][nt];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(af[mt][0]), "r"(af[mt][1]), "r"(af[mt][2]), "r"(af[mt][3]), "r"(b0), "r"(b1));
                }
            }
        }
        if (sk == 3u) {
            const uint32_t g = step >> 2;
            float xs0[WT_M], xs1[WT_M];
            #pragma unroll
            for (uint32_t mt = 0; mt < WT_M; ++mt) {
                const uint32_t r0 = m_base + wm + mt * 16u + row_t;
                xs0[mt] = (r0 < M) ? float(__ldg(x_gsum + size_t(r0) * num_groups + g)) : 0.0f;
                xs1[mt] = (r0 + 8u < M) ? float(__ldg(x_gsum + size_t(r0 + 8u) * num_groups + g)) : 0.0f;
            }
            #pragma unroll
            for (uint32_t nt = 0; nt < WT_N; ++nt) {
                const uint32_t nc0 = n_base + wn + nt * 8u + col_t * 2u;
                const uint32_t nc1 = nc0 + 1u;
                const float sc0 = (nc0 < N) ? fp16_bits_to_f32(__ldg(scale + size_t(nc0) * num_groups + g)) : 0.0f;
                const float of0 = (nc0 < N) ? fp16_bits_to_f32(__ldg(offset + size_t(nc0) * num_groups + g)) : 0.0f;
                const float sc1 = (nc1 < N) ? fp16_bits_to_f32(__ldg(scale + size_t(nc1) * num_groups + g)) : 0.0f;
                const float of1 = (nc1 < N) ? fp16_bits_to_f32(__ldg(offset + size_t(nc1) * num_groups + g)) : 0.0f;
                #pragma unroll
                for (uint32_t mt = 0; mt < WT_M; ++mt) {
                    acc_f[mt][nt][0] = __fmaf_rn(sc0, __fmaf_rn(of0, xs0[mt], float(acc_i[mt][nt][0])), acc_f[mt][nt][0]);
                    acc_f[mt][nt][1] = __fmaf_rn(sc1, __fmaf_rn(of1, xs0[mt], float(acc_i[mt][nt][1])), acc_f[mt][nt][1]);
                    acc_f[mt][nt][2] = __fmaf_rn(sc0, __fmaf_rn(of0, xs1[mt], float(acc_i[mt][nt][2])), acc_f[mt][nt][2]);
                    acc_f[mt][nt][3] = __fmaf_rn(sc1, __fmaf_rn(of1, xs1[mt], float(acc_i[mt][nt][3])), acc_f[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }
    auto write_val = [&](uint32_t r, uint32_t c, float y) {
        if (r < M && c < N) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) out[size_t(r) * N + c] = __float2bfloat16_rn(y);
            else out[size_t(r) * N + c] = y;
        }
    };
    #pragma unroll
    for (uint32_t mt = 0; mt < WT_M; ++mt) {
        const uint32_t r0 = m_base + wm + mt * 16u + row_t;
        const uint32_t r1 = r0 + 8u;
        const float as0 = (r0 < M) ? __ldg(a_scale + r0) : 0.0f;
        const float as1 = (r1 < M) ? __ldg(a_scale + r1) : 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < WT_N; ++nt) {
            const uint32_t nc0 = n_base + wn + nt * 8u + col_t * 2u;
            write_val(r0, nc0, acc_f[mt][nt][0] * as0);
            write_val(r0, nc0 + 1u, acc_f[mt][nt][1] * as0);
            write_val(r1, nc0, acc_f[mt][nt][2] * as1);
            write_val(r1, nc0 + 1u, acc_f[mt][nt][3] * as1);
        }
    }
}

// Fractional zero points vary by output and group. Keep the dot product
// integral until the group is complete, then apply the token scale only
// after all groups have been folded in order.
__device__ __forceinline__ void fq4_fold_group(float4& f, int4 d, float xs0, float xs1,
                                               float s0, float s1, float o0, float o1) {
    f.x = __fmaf_rn(s0, __fmaf_rn(o0, xs0, float(d.x)), f.x);
    f.y = __fmaf_rn(s1, __fmaf_rn(o1, xs0, float(d.y)), f.y);
    f.z = __fmaf_rn(s0, __fmaf_rn(o0, xs1, float(d.z)), f.z);
    f.w = __fmaf_rn(s1, __fmaf_rn(o1, xs1, float(d.w)), f.w);
}

__device__ __forceinline__ void fq4_mma_s8(int4& d, uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template<class OutT>
__device__ __forceinline__ void fq4_store_pair(OutT* out, uint32_t N, uint32_t r, uint32_t c,
                                               float x, float y, float scale) {
    if (c < N) out[size_t(r) * N + c] = OutT(x * scale);
    if (c + 1 < N) out[size_t(r) * N + c + 1] = OutT(y * scale);
}

// Original synchronous prefill baseline (HDLAB_FQ4_IMMA_V2=0).
// Tile: BM=32 tokens x BN=64 output rows, 8 warps (2x4 -> each warp computes 16x16 = 2 m16n8 tiles).
// Exact per-256-group accumulation: 8 k=32 steps -> flush int32 dot + offset*x_sum into FP32 acc.
template<class OutT, bool ByteLoads = false>
static __global__ __launch_bounds__(256, 3)
void fq4_w4a8_imma_kernel(const uint8_t* __restrict__ packed,
                          const uint16_t* __restrict__ scale,
                          const uint16_t* __restrict__ offset,
                          const int8_t* __restrict__ x_q,
                          const float* __restrict__ a_scale,
                          const int32_t* __restrict__ x_gsum,
                          OutT* __restrict__ out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K) {
    constexpr uint32_t BM = 32;
    constexpr uint32_t BN = 64;
    constexpr uint32_t BK = 32;

    const uint32_t tile = blockIdx.y + blockIdx.z * gridDim.y;
    if (tile > (M - 1) / BM) return;
    const uint32_t m_base = tile * BM;
    const uint32_t n_base = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t wm = (warp >> 2) * 16u; // 0 or 16
    const uint32_t wn = (warp & 3u) * 16u; // 0, 16, 32, 48
    const uint32_t row_t = lane >> 2;      // 0..7
    const uint32_t col_t = (lane & 3u);    // 0..3

    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t stride_pk = K / 2;

    alignas(4) __shared__ int8_t sm_a[BM][BK + 16]; // pad to avoid bank conflicts
    alignas(4) __shared__ int8_t sm_b[BN][BK + 16];

    float4 acc_f[2]{};

    const uint32_t r0 = m_base + wm + row_t;
    const uint32_t r1 = r0 + 8u;
    const uint32_t n0_base = n_base + wn + col_t * 2u;
    const uint32_t n1_base = n0_base + 8u;

    for (uint32_t g = 0; g < num_groups; ++g) {
        int4 acc_i[2]{};
        const uint32_t k_g = g * GROUP_SIZE;

        #pragma unroll
        for (uint32_t sk = 0; sk < GROUP_SIZE / BK; ++sk) {
            const uint32_t k_off = k_g + sk * BK;

            // Load A: BM x BK = 32 x 32 = 1024 bytes = 256 ints (1 uint32 per thread)
            {
                const uint32_t a_row = tid >> 3;         // 0..31
                const uint32_t a_col = (tid & 7u) * 4u;  // 0..28
                const uint32_t gm = m_base + a_row;
                uint32_t val = 0;
                if (gm < M) {
                    val = *reinterpret_cast<const uint32_t*>(x_q + size_t(gm) * K + k_off + a_col);
                }
                *reinterpret_cast<uint32_t*>(&sm_a[a_row][a_col]) = val;
            }
            // Load & unpack B: BN x BK = 64 x 32 weights = 64 x 16 packed bytes
            // 256 threads -> each thread handles 4 packed bytes (8 weights) -> 64*4 = 256!
            {
                const uint32_t b_row = tid >> 2;          // 0..63
                const uint32_t b_seg = tid & 3u;          // 0..3 (4 packed bytes = 8 weights)
                const uint32_t gn = n_base + b_row;
                uint32_t q0 = 0, q1 = 0;
                if (gn < N) {
                    const auto* p = packed + size_t(gn) * stride_pk + (k_off >> 1) + b_seg * 4u;
                    uint32_t pk4;
                    if constexpr (ByteLoads)
                        pk4 = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16) | (unsigned(p[3]) << 24);
                    else pk4 = *reinterpret_cast<const uint32_t*>(p);
                    unpack_nibbles_u32(pk4, q0, q1);
                }
                *reinterpret_cast<uint32_t*>(&sm_b[b_row][b_seg * 8u]) = q0;
                *reinterpret_cast<uint32_t*>(&sm_b[b_row][b_seg * 8u + 4u]) = q1;
            }
            __syncthreads();

            const uint32_t k_sub = col_t * 4u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[wm + row_t][k_sub]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[wm + row_t + 8u][k_sub]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[wm + row_t][k_sub + 16u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[wm + row_t + 8u][k_sub + 16u]);

            #pragma unroll
            for (uint32_t nt = 0; nt < 2; ++nt) {
                const uint32_t bn = wn + nt * 8u + row_t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[bn][k_sub + 16u]);
                fq4_mma_s8(acc_i[nt], {a0, a1, a2, a3}, b0, b1);
            }
            __syncthreads();
        }

        // Flush per-group int32 accumulator with exact offset * x_sum correction
        const float xs0 = (r0 < M) ? float(x_gsum[size_t(r0) * num_groups + g]) : 0.0f;
        const float xs1 = (r1 < M) ? float(x_gsum[size_t(r1) * num_groups + g]) : 0.0f;

        #pragma unroll
        for (uint32_t nt = 0; nt < 2; ++nt) {
            const uint32_t nc0 = (nt == 0 ? n0_base : n1_base);
            const uint32_t nc1 = nc0 + 1u;
            const float sc0 = (nc0 < N) ? fp16_bits_to_f32(scale[size_t(nc0) * num_groups + g]) : 0.0f;
            const float of0 = (nc0 < N) ? fp16_bits_to_f32(offset[size_t(nc0) * num_groups + g]) : 0.0f;
            const float sc1 = (nc1 < N) ? fp16_bits_to_f32(scale[size_t(nc1) * num_groups + g]) : 0.0f;
            const float of1 = (nc1 < N) ? fp16_bits_to_f32(offset[size_t(nc1) * num_groups + g]) : 0.0f;

            fq4_fold_group(acc_f[nt], acc_i[nt], xs0, xs1, sc0, sc1, of0, of1);
        }
    }

    const float as0 = (r0 < M) ? a_scale[r0] : 0.0f;
    const float as1 = (r1 < M) ? a_scale[r1] : 0.0f;
    #pragma unroll
    for (uint32_t nt = 0; nt < 2; ++nt) {
        const uint32_t nc0 = (nt == 0 ? n0_base : n1_base);
        const float4 f = acc_f[nt];
        if (r0 < M) fq4_store_pair(out, N, r0, nc0, f.x, f.y, as0);
        if (r1 < M) fq4_store_pair(out, N, r1, nc0, f.z, f.w, as1);
    }
}

// Preserve the BF16 projection boundaries of the separate SwiGLU launch.
__device__ __forceinline__ __nv_bfloat16 fq4_swiglu(float gate, float up, float scale) {
    const float g = __bfloat162float(__float2bfloat16_rn(gate * scale));
    const float u = __bfloat162float(__float2bfloat16_rn(up * scale));
    return __float2bfloat16_rn((g / (1.f + __expf(-g))) * u);
}

// Two 2x2 warp groups side by side. A warp owns 32x32 outputs, so both
// the running FP32 sum and the current group's S32 tile fit in registers.
// Each async stage is 8 KiB. Fused tiles use four stages (48 KiB total
// including the two expanded B tiles) to keep three copies in flight
// and make every stage index constant in the unrolled K256 group.
// For SwiGLU, each warp computes 16 gate and 16 up columns together.
// Both projections consume the same A fragments and never leave registers.
template<class OutT, bool SwiGLU, unsigned STAGES, bool Multi = false>
__device__ __forceinline__ void imma128_tile(const uint8_t* __restrict__ packed,
                                const uint16_t* __restrict__ scale,
                                const uint16_t* __restrict__ offset,
                                const int8_t* __restrict__ x_q,
                                const float* __restrict__ a_scale,
                                const int32_t* __restrict__ x_gsum,
                                OutT* __restrict__ out,
                                uint32_t M, uint32_t N, uint32_t K,
                                WeightView up, unsigned n_base) {
    constexpr uint32_t BM = 64, BN = 128, BK = 64;
    static_assert(STAGES == 3 || STAGES == 4);
    static_assert(GROUP_SIZE == 4 * BK);
    struct Stage {
        uint4 a[BM * 4], packed_b[BN * 2];
    };
    __shared__ Stage pipe[STAGES];
    __shared__ uint4 b[2][BN * 4];

    const uint32_t tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const uint32_t wm = (warp % 2) * 32, wn = (warp / 2) * 32;
    const uint32_t m_base = blockIdx.x * BM;
    const uint32_t groups = K / GROUP_SIZE;
    // Duplicate a valid row in partial tiles. Only the stores need masks.
    const uint32_t ar = tid / 4, br = tid / 2;
    const auto* src_a = x_q + size_t(min(m_base + ar, M - 1)) * K + (tid % 4) * 16;
    auto column = [&](unsigned j) {
        return min(n_base + tile_column<SwiGLU, Multi>(j), N - 1);
    };
    const auto* weights = SwiGLU && (br & 16) ? up.packed : packed;
    const auto* src_b = weights + size_t(column(br)) * (K / 2) + (tid % 2) * 16;
    auto issue = [&](uint32_t s, uint32_t k) {
        cp_async_16(pipe[s].a + ar * 4 + swz64(ar, tid % 4), src_a + k * BK);
        cp_async_16(pipe[s].packed_b + tid, src_b + k * (BK / 2));
    };
    // Each thread expands its own completed copy. The publication barrier
    // also retires reads of the stage recycled by the next async issue.
    auto unpack = [&](uint32_t s, uint32_t buf) {
        const uint4 p = pipe[s].packed_b[tid];
        uint4 lo, hi;
        unpack_nibbles_u32(p.x, lo.x, lo.y);
        unpack_nibbles_u32(p.y, lo.z, lo.w);
        unpack_nibbles_u32(p.z, hi.x, hi.y);
        unpack_nibbles_u32(p.w, hi.z, hi.w);
        const uint32_t dst = br * 4 + swz64(br, (tid % 2) * 2);
        b[buf][dst] = lo;
        b[buf][dst ^ 1u] = hi;
    };

    // x4 loads two adjacent N8 fragments in one instruction. In each
    // 16-row slab, lanes 0..7 and 8..15 supply the two K16 packets.
    const uint32_t ra = wm + lane % 16;
    const uint32_t rb = wn + (lane % 8) + (lane / 16) * 8;
    const uint32_t ai = ra * 4 + swz64(ra, lane / 16);
    const uint32_t bi = rb * 4 + swz64(rb, (lane / 8) % 2);
    auto load4 = [](const uint4* ptr) {
        uint4 f;
        ldmatrix_x4(f.x, f.y, f.z, f.w, ptr);
        return f;
    };
    #pragma unroll
    for (unsigned s = 0; s < STAGES - 1; ++s) {
        issue(s, s);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    auto wait_oldest = [] {
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2) : "memory");
    };
    wait_oldest();
    unpack(0, 0);

    float4 sum[2][4]{};
    uint32_t cur = 0;
    const size_t meta_m = size_t(min(m_base + wm + lane, M - 1)) * groups;
    const size_t meta_n = size_t(column(wn + lane)) * groups;
    if (SwiGLU && lane >= 16) {
        scale = up.scale;
        offset = up.offset;
    }
    for (uint32_t g = 0; g < groups; ++g) {
        // One scale/offset and one activation sum per lane. Fetch before
        // the four stages, then broadcast within the warp at the flush.
        const float sc = fp16_bits_to_f32(__ldg(scale + meta_n + g));
        const float off = fp16_bits_to_f32(__ldg(offset + meta_n + g));
        const float xs = float(__ldg(x_gsum + meta_m + g));
        int4 dot[2][4]{};
        #pragma unroll
        for (uint32_t sk = 0; sk < 4; ++sk) {
            __syncthreads();
            if constexpr (STAGES == 4) cur = sk;
            const uint32_t ahead = g * 4 + sk + STAGES - 1;
            if (ahead < groups * 4) issue(cur ? cur - 1 : STAGES - 1, ahead);
            // Empty commits preserve the wait distance during drain.
            asm volatile("cp.async.commit_group;" ::: "memory");

            const uint32_t next = cur + 1 == STAGES ? 0 : cur + 1;
            const auto* a = pipe[cur].a;
            const auto* w = b[sk % 2];
            // Ping-pong K32 fragments. Start loading the high half while
            // the low half is issuing, reusing each B pair for both A tiles.
            uint4 af[2][2], bf[2][2];
            af[0][0] = load4(a + ai);
            af[0][1] = load4(a + ai + 64);
            bf[0][0] = load4(w + bi);
            bf[0][1] = load4(w + bi + 64);
            #pragma unroll
            for (uint32_t h = 0; h < 2; ++h) {
                // All high-half fragments are resident before the next
                // packed tile is expanded. Overlap its unpack with MMA.
                if (h == 1 && (sk < 3 || g + 1 < groups)) {
                    wait_oldest();
                    unpack(next, 1 - sk % 2);
                }
                #pragma unroll
                for (uint32_t j = 0; j < 2; ++j) {
                    if (h == 0) af[1][j] = load4(a + (ai ^ 2u) + j * 64);
                    const uint4 v = bf[h][j];
                    fq4_mma_s8(dot[0][j * 2], af[h][0], v.x, v.y);
                    fq4_mma_s8(dot[0][j * 2 + 1], af[h][0], v.z, v.w);
                    if (h == 0) bf[1][j] = load4(w + (bi ^ 2u) + j * 64);
                    fq4_mma_s8(dot[1][j * 2], af[h][1], v.x, v.y);
                    fq4_mma_s8(dot[1][j * 2 + 1], af[h][1], v.z, v.w);
                }
            }
            cur = next;
        }
        float row_sum[4];
        #pragma unroll
        for (uint32_t i = 0; i < 4; ++i)
            row_sum[i] = __shfl_sync(0xffffffffu, xs, i * 8 + lane / 4);
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t c = j * 8 + (lane % 4) * 2;
            const float s0 = __shfl_sync(0xffffffffu, sc, c);
            const float s1 = __shfl_sync(0xffffffffu, sc, c + 1);
            const float o0 = __shfl_sync(0xffffffffu, off, c);
            const float o1 = __shfl_sync(0xffffffffu, off, c + 1);
            #pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
                fq4_fold_group(sum[i][j], dot[i][j], row_sum[2 * i], row_sum[2 * i + 1], s0, s1, o0, o1);
            }
        }
    }

    // Padding pairs participate in all barriers and stage a valid B stripe.
    if constexpr (Multi) {
        if (!out) return;
    }
    #pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t r = m_base + wm + i * 8 + lane / 4;
        if (r >= M) continue;
        const float as = __ldg(a_scale + r);
        #pragma unroll
        for (uint32_t j = 0; j < (SwiGLU ? 2u : 4u); ++j) {
            const uint32_t c = n_base + tile_column<SwiGLU, Multi>(wn + j * 8 + (lane % 4) * 2);
            const float4 f = sum[i / 2][j];
            const float x = i % 2 ? f.z : f.x, y = i % 2 ? f.w : f.y;
            if constexpr (SwiGLU) {
                const float4 u = sum[i / 2][j + 2];
                if (c < N) out[size_t(r) * N + c] = fq4_swiglu(x, i % 2 ? u.z : u.x, as);
                if (c + 1 < N) out[size_t(r) * N + c + 1] = fq4_swiglu(y, i % 2 ? u.w : u.y, as);
            } else {
                fq4_store_pair(out, N, r, c, x, y, as);
            }
        }
    }
}

template<class OutT, bool SwiGLU = false, unsigned Stages = 4>
static __global__ __launch_bounds__(256, 2)
void fq4_w4a8_imma128_2x2_kernel(const uint8_t* packed, const uint16_t* scale, const uint16_t* offset,
                                const int8_t* x_q, const float* a_scale, const int32_t* x_gsum,
                                OutT* out, unsigned M, unsigned N, unsigned K, WeightView up = {}) {
    const unsigned tile = blockIdx.y + blockIdx.z * gridDim.y;
    constexpr unsigned columns = SwiGLU ? 64 : 128;
    if (tile > (N - 1) / columns) return;
    imma128_tile<OutT, SwiGLU, Stages>(packed, scale, offset, x_q, a_scale, x_gsum, out,
                                      M, N, K, up, tile * columns);
}

static __global__ __launch_bounds__(256, 2)
void fq4_w4a8_imma128_multi_kernel(const __grid_constant__ MultiBatch b, ActQ8View act, unsigned tiles) {
    const unsigned tile = blockIdx.y + blockIdx.z * gridDim.y;
    if (tile >= tiles) return;
    // Both the packed copy (tid/2) and the output (warp/2) map to this pair.
    const auto stripe = projection_stripe(b, tile, tiles, threadIdx.x / 64);
    const bool valid = stripe.segment < b.count;
    const auto& s = b.segs[valid ? stripe.segment : 0];
    imma128_tile<__nv_bfloat16, false, 4, true>(s.packed, s.scale, s.offset, act.q, act.scale,
        act.gsum, valid ? s.out : nullptr, act.M, s.N, act.K, {}, stripe.base);
}

static __global__ __launch_bounds__(256, 4)
void fq4_embed_lookup_kernel(const uint8_t* __restrict__ packed,
                             const uint16_t* __restrict__ scale,
                             const uint16_t* __restrict__ offset,
                             const int32_t* __restrict__ token_ids,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t num_tokens,
                             uint32_t N,
                             uint32_t K) {
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;
    const uint32_t tid = token_ids[t] >= 0 ? static_cast<uint32_t>(token_ids[t]) : 0u;
    const uint32_t row = (tid < N) ? tid : 0u;
    const uint32_t num_groups = K / GROUP_SIZE;
    const uint32_t g = blockIdx.x;
    if (g >= num_groups) return;
    const uint32_t col = threadIdx.x;
    const uint8_t byte = packed[(size_t(row) * num_groups + g) * 128u + (col >> 1)];
    const uint32_t q = (col & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    const float sc = fp16_bits_to_f32(scale[size_t(row) * num_groups + g]);
    const float off = fp16_bits_to_f32(offset[size_t(row) * num_groups + g]);
    out[size_t(t) * K + size_t(g) * GROUP_SIZE + col] = __float2bfloat16_rn((float(q) + off) * sc);
}

inline bool aligned16(const void* p) {
    return p && !(reinterpret_cast<uintptr_t>(p) & 15u);
}

inline bool valid_act(const ActQ8View& a, uint32_t K) {
    return K && K % GROUP_SIZE == 0 && a.K == K && aligned16(a.q) && a.scale && a.gsum;
}

inline bool launch_prequant(cudaStream_t st, const __nv_bfloat16* x, ActQ8View act) {
    if (!act.M || !aligned16(x) || !valid_act(act, act.K)) return false;
    prequant_act_i8_kernel<<<act.M, 512, 0, st>>>(x, act.q, act.scale, act.gsum, act.M, act.K);
    return cudaPeekAtLastError() == cudaSuccess;
}

// Zero-SMEM, zero-barrier coalesced streaming IMMA (m16n8k32.s8.s8) for small batches (M = 2..16).
// Each warp owns 8 output rows (N) matching the B-fragment layout directly, loads 16B packed uint4
// coalesced across col_t=0..3, shuffles within the 4-lane quad, and broadcasts weights across all
// M <= 16 rows in a single Tensor Core instruction per 32-K step. Exact per-256-group FP32 flush.
template<bool HAS_HI_M>
__device__ __forceinline__ void fq4_imma_stream_tile_n8(
    const uint8_t* __restrict__ packed,
    const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ offset,
    const int8_t* __restrict__ x_q,
    const int32_t* __restrict__ x_gsum,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t n0,
    uint32_t lane,
    float (&acc_f)[4]) {
    const uint32_t row_t = lane >> 2;  // 0..7
    const uint32_t col_t = lane & 3u;  // 0..3
    const uint32_t num_groups = K >> 8;
    const uint32_t n_row = n0 + row_t;
    const bool valid_n = (n_row < N);
    const uint4* w_pk4 = reinterpret_cast<const uint4*>(packed) + size_t(valid_n ? n_row : 0u) * num_groups * 8u;
    const uint32_t nc0 = n0 + col_t * 2u;
    const uint32_t nc1 = nc0 + 1u;
    const bool valid_c0 = (nc0 < N);
    const bool valid_c1 = (nc1 < N);
    const uint32_t qbase = (row_t << 2);
    const bool m0_ok = (row_t < M);
    const bool m1_ok = HAS_HI_M && (row_t + 8u < M);
    const int8_t* x0_row = x_q + size_t(m0_ok ? row_t : 0u) * K + col_t * 4u;
    const int8_t* x1_row = x_q + size_t(m1_ok ? (row_t + 8u) : 0u) * K + col_t * 4u;
    const int32_t* gs0_row = x_gsum + size_t(m0_ok ? row_t : 0u) * num_groups;
    const int32_t* gs1_row = x_gsum + size_t(m1_ok ? (row_t + 8u) : 0u) * num_groups;

    // Mirror the four 8-lane GEMV partial sums and its (0+2)+(1+3)
    // reduction. Rotating the registers avoids runtime array indexing.
    float4 sums[HAS_HI_M ? 4 : 2] = {};

    #pragma unroll 1
    for (uint32_t g = 0; g < num_groups; ++g) {
        // Prefetch both 128-K halves (2 * 64B = 128B per row = full 256-weight group)
        const uint4 w0 = valid_n ? __ldg(w_pk4 + size_t(g) * 8u + col_t) : uint4{0u, 0u, 0u, 0u};
        const uint4 w1 = valid_n ? __ldg(w_pk4 + size_t(g) * 8u + 4u + col_t) : uint4{0u, 0u, 0u, 0u};
        const uint32_t kg = g << 8;
        int32_t d[4] = {0, 0, 0, 0};

        #pragma unroll 1
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint4 wh = (h == 0u) ? w0 : w1;
            const uint32_t kh = kg + (h << 7);
            #pragma unroll
            for (uint32_t s = 0; s < 4u; ++s) {
                const uint32_t src = qbase | s;
                const uint32_t qx = __shfl_sync(0xffffffffu, wh.x, src);
                const uint32_t qy = __shfl_sync(0xffffffffu, wh.y, src);
                const uint32_t qz = __shfl_sync(0xffffffffu, wh.z, src);
                const uint32_t qw = __shfl_sync(0xffffffffu, wh.w, src);
                const uint32_t shift = (col_t & 1u) * 16u;
                const uint32_t pk0 = (((col_t & 2u) ? qy : qx) >> shift) & 0xFFFFu;
                const uint32_t pk1 = (((col_t & 2u) ? qw : qz) >> shift) & 0xFFFFu;
                const uint32_t b0 = __byte_perm(pk0 & 0x0F0Fu, (pk0 >> 4) & 0x0F0Fu, 0x5140u);
                const uint32_t b1 = __byte_perm(pk1 & 0x0F0Fu, (pk1 >> 4) & 0x0F0Fu, 0x5140u);
                const uint32_t ks = kh + (s << 5);
                const uint32_t a0 = m0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0_row + ks)) : 0u;
                const uint32_t a2 = m0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x0_row + ks + 16u)) : 0u;
                const uint32_t a1 = m1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1_row + ks)) : 0u;
                const uint32_t a3 = m1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x1_row + ks + 16u)) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        const float xs0 = m0_ok ? float(__ldg(gs0_row + g)) : 0.0f;
        const float xs1 = m1_ok ? float(__ldg(gs1_row + g)) : 0.0f;
        const float sc0 = valid_c0 ? fp16_bits_to_f32(__ldg(scale + size_t(nc0) * num_groups + g)) : 0.0f;
        const float of0 = valid_c0 ? fp16_bits_to_f32(__ldg(offset + size_t(nc0) * num_groups + g)) : 0.0f;
        const float sc1 = valid_c1 ? fp16_bits_to_f32(__ldg(scale + size_t(nc1) * num_groups + g)) : 0.0f;
        const float of1 = valid_c1 ? fp16_bits_to_f32(__ldg(offset + size_t(nc1) * num_groups + g)) : 0.0f;
        #pragma unroll
        for (int i = 0; i < (HAS_HI_M ? 4 : 2); ++i) {
            const float dot = __fmaf_rn(i & 1 ? of1 : of0, i < 2 ? xs0 : xs1, float(d[i]));
            const float next = __fmaf_rn(i & 1 ? sc1 : sc0, dot, sums[i].x);
            sums[i] = float4{sums[i].y, sums[i].z, sums[i].w, next};
        }
    }
    #pragma unroll
    for (int i = 0; i < (HAS_HI_M ? 4 : 2); ++i) {
        const float4 v = sums[i];
        acc_f[i] = (v.x + v.z) + (v.y + v.w);
    }
}

template<bool HAS_HI_M, class OutT, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, 4)
void fq4_w4a8_imma_stream_kernel(const uint8_t* __restrict__ packed,
                                 const uint16_t* __restrict__ scale,
                                 const uint16_t* __restrict__ offset,
                                 const int8_t* __restrict__ x_q,
                                 const float* __restrict__ a_scale,
                                 const int32_t* __restrict__ x_gsum,
                                 OutT* __restrict__ out,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * WARPS + warp) * 8u;
    if (n0 >= N) return;
    float acc[4];
    fq4_imma_stream_tile_n8<HAS_HI_M>(
        packed, scale, offset, x_q, x_gsum, M, N, K, n0, lane, acc);
    const uint32_t row_t = lane >> 2;
    const uint32_t col_t = lane & 3u;
    const uint32_t nc0 = n0 + col_t * 2u;
    const uint32_t nc1 = nc0 + 1u;
    auto put = [&](uint32_t r, uint32_t c, float v) {
        if (r < M && c < N) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) out[size_t(r) * N + c] = __float2bfloat16_rn(v);
            else out[size_t(r) * N + c] = v;
        }
    };
    if (row_t < M) {
        const float as0 = __ldg(a_scale + row_t);
        put(row_t, nc0, acc[0] * as0);
        put(row_t, nc1, acc[1] * as0);
    }
    if constexpr (HAS_HI_M) {
        const uint32_t r1 = row_t + 8u;
        if (r1 < M) {
            const float as1 = __ldg(a_scale + r1);
            put(r1, nc0, acc[2] * as1);
            put(r1, nc1, acc[3] * as1);
        }
    }
}

template<bool HAS_HI_M, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, 4)
void fq4_w4a8_imma_stream_multi_kernel(MultiBatch b,
                                       const int8_t* __restrict__ x_q,
                                       const float* __restrict__ a_scale,
                                       const int32_t* __restrict__ x_gsum,
                                       uint32_t M) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0_global = (blockIdx.x * WARPS + warp) * 8u;
    if (n0_global >= b.total_rows) return;
    uint32_t n0 = n0_global;
    const uint8_t* spk = b.segs[0].packed;
    const uint16_t* ssc = b.segs[0].scale;
    const uint16_t* sof = b.segs[0].offset;
    uint32_t sn = b.segs[0].N;
    __nv_bfloat16* sout = b.segs[0].out;
    if (b.count > 1u && n0 >= sn) {
        n0 -= sn; spk = b.segs[1].packed; ssc = b.segs[1].scale; sof = b.segs[1].offset; sn = b.segs[1].N; sout = b.segs[1].out;
        if (b.count > 2u && n0 >= sn) {
            n0 -= sn; spk = b.segs[2].packed; ssc = b.segs[2].scale; sof = b.segs[2].offset; sn = b.segs[2].N; sout = b.segs[2].out;
            if (b.count > 3u && n0 >= sn) {
                n0 -= sn; spk = b.segs[3].packed; ssc = b.segs[3].scale; sof = b.segs[3].offset; sn = b.segs[3].N; sout = b.segs[3].out;
            }
        }
    }
    float acc[4];
    fq4_imma_stream_tile_n8<HAS_HI_M>(
        spk, ssc, sof, x_q, x_gsum, M, sn, b.K, n0, lane, acc);
    const uint32_t row_t = lane >> 2;
    const uint32_t col_t = lane & 3u;
    const uint32_t nc0 = n0 + col_t * 2u;
    const uint32_t nc1 = nc0 + 1u;
    if (row_t < M) {
        const float as0 = __ldg(a_scale + row_t);
        if (nc0 < sn) sout[size_t(row_t) * sn + nc0] = __float2bfloat16_rn(acc[0] * as0);
        if (nc1 < sn) sout[size_t(row_t) * sn + nc1] = __float2bfloat16_rn(acc[1] * as0);
    }
    if constexpr (HAS_HI_M) {
        const uint32_t r1 = row_t + 8u;
        if (r1 < M) {
            const float as1 = __ldg(a_scale + r1);
            if (nc0 < sn) sout[size_t(r1) * sn + nc0] = __float2bfloat16_rn(acc[2] * as1);
            if (nc1 < sn) sout[size_t(r1) * sn + nc1] = __float2bfloat16_rn(acc[3] * as1);
        }
    }
}

template<bool HAS_HI_M, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, 4)
void fq4_w4a8_imma_stream_swiglu_kernel(const uint8_t* __restrict__ g_packed,
                                        const uint16_t* __restrict__ g_scale,
                                        const uint16_t* __restrict__ g_offset,
                                        const uint8_t* __restrict__ u_packed,
                                        const uint16_t* __restrict__ u_scale,
                                        const uint16_t* __restrict__ u_offset,
                                        const int8_t* __restrict__ x_q,
                                        const float* __restrict__ a_scale,
                                        const int32_t* __restrict__ x_gsum,
                                        __nv_bfloat16* __restrict__ out,
                                        uint32_t M,
                                        uint32_t N,
                                        uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * WARPS + warp) * 8u;
    if (n0 >= N) return;
    float ag[4], au[4];
    fq4_imma_stream_tile_n8<HAS_HI_M>(
        g_packed, g_scale, g_offset, x_q, x_gsum, M, N, K, n0, lane, ag);
    fq4_imma_stream_tile_n8<HAS_HI_M>(
        u_packed, u_scale, u_offset, x_q, x_gsum, M, N, K, n0, lane, au);
    const uint32_t row_t = lane >> 2;
    const uint32_t col_t = lane & 3u;
    const uint32_t nc0 = n0 + col_t * 2u;
    const uint32_t nc1 = nc0 + 1u;
    auto swiglu_bf16 = [](float gv, float uv) -> __nv_bfloat16 {
        const float g = __bfloat162float(__float2bfloat16_rn(gv));
        const float u = __bfloat162float(__float2bfloat16_rn(uv));
        return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
    };
    if (row_t < M) {
        const float as0 = __ldg(a_scale + row_t);
        if (nc0 < N) out[size_t(row_t) * N + nc0] = swiglu_bf16(ag[0] * as0, au[0] * as0);
        if (nc1 < N) out[size_t(row_t) * N + nc1] = swiglu_bf16(ag[1] * as0, au[1] * as0);
    }
    if constexpr (HAS_HI_M) {
        const uint32_t r1 = row_t + 8u;
        if (r1 < M) {
            const float as1 = __ldg(a_scale + r1);
            if (nc0 < N) out[size_t(r1) * N + nc0] = swiglu_bf16(ag[2] * as1, au[2] * as1);
            if (nc1 < N) out[size_t(r1) * N + nc1] = swiglu_bf16(ag[3] * as1, au[3] * as1);
        }
    }
}

// A CTA covers 64 columns. Each team of eight warps processes every WK-th
// group independently, keeping GEMV's four FP32 partial sums in the same order.
template<class OutT>
struct StreamBatch {
    struct Segment {
        const uint8_t* packed;
        const uint16_t* scale;
        const uint16_t* offset;
        uint32_t N;
        OutT* out;
    };
    Segment segs[MultiBatch::max_segs];
    uint32_t count;
};

template<unsigned Rows>
union StreamScratch {
    struct {
        uint4 x[2][Rows * 16];
        uint4 w[8 * 32];
    } tile;
    float4 partial[256];
};

__device__ __forceinline__ uint4 stream_weight(const uint4* p) {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 v;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

// XOR the vector index within a row. Both the 16-byte stores and the
// ldmatrix reads (one vector from each of eight rows) cover all banks.
__device__ __forceinline__ unsigned stream_w_index(unsigned row, unsigned vec) {
    return row * 4 + (vec ^ (row / 2));
}

template<unsigned Rows, unsigned WK, bool DeferHi, class Segment>
__device__ __forceinline__ float4 stream_product(
    const Segment& w, const int8_t* x, const int32_t* gsum, uint32_t M,
    uint32_t K, uint32_t n0, StreamScratch<Rows> (&scratch)[WK]) {
    const unsigned team = threadIdx.x / 256, tid = threadIdx.x % 256;
    const unsigned lane = tid % 32, row = lane / 4, col = lane % 4;
    const unsigned groups = K / GROUP_SIZE;
    auto& tile = scratch[team].tile;
    uint4* wp = tile.w + (tid / 32) * 32;
    const unsigned wi = stream_w_index(row, col);
    const unsigned ri = stream_w_index(lane % 8, lane / 8);
    const unsigned xr = tid / 16, xv = tid % 16;
    const auto* xp = reinterpret_cast<const uint4*>(x + size_t(min(xr, M - 1)) * K) + xv;
    const auto* weights = reinterpret_cast<const uint4*>(w.packed)
                        + size_t(min(n0 + row, w.N - 1)) * groups * 8 + col;
    const size_t n = size_t(min(n0 + 2 * col, w.N - 1)) * groups;
    const size_t n1 = size_t(min(n0 + 2 * col + 1, w.N - 1)) * groups;
    // At most 16 rows of K/256 group sums fit in 32-bit offsets.
    using RowOffset = std::conditional_t<DeferHi, unsigned, size_t>;
    const RowOffset m = RowOffset(min(row, M - 1)) * groups;
    const RowOffset m1 = RowOffset(min(row + 8, M - 1)) * groups;
    auto stage_x = [&](unsigned stage, unsigned g) {
        if (xr < Rows)
            cp_async_16(tile.x[stage] + xr * 16 + (xv ^ ((xr % 4) * 2)), xp + g * 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Prime the register pipeline. Dispatch guarantees at least WK groups.
    stage_x(0, team);
    uint4 lo = stream_weight(weights + team * 8);
    uint4 hi = stream_weight(weights + team * 8 + 4);
    constexpr unsigned Slots = 4 / WK;
    float4 sums[Slots]{};
    // All teams reach the same barriers. Clamp the final partial round
    // to valid addresses and discard its inactive teams' contributions.
    for (unsigned base = 0; base < groups; base += WK) {
        const unsigned g = min(base + team, groups - 1);
        // Reuse the team's first valid group for a discarded SM120 prefetch.
        const unsigned next_group = base + team + WK;
        const unsigned ahead = DeferHi ? (next_group < groups ? next_group : team)
                                       : min(next_group, groups - 1);
        const uint4 cur_lo = lo, cur_hi = hi;
        if (base + WK < groups) {
            lo = stream_weight(weights + ahead * 8);
            if constexpr (!DeferHi) hi = stream_weight(weights + ahead * 8 + 4);
        }
        wp[wi] = cur_lo;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const unsigned stage = (base / WK) % 2;
        if (base + WK < groups) stage_x(stage ^ 1, ahead);

        // Each ldmatrix word carries eight consecutive K nibbles. Apply
        // the same permutation to A and B: lane c uses K[8c..8c+7],
        // split between the two K16 halves of the MMA. No warp shuffles.
        int4 d{};
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            if (h == 1) {
                __syncwarp();
                wp[wi] = cur_hi;
                // At 1024 threads the CTA already has a one-block minimum.
                // Retire cur_hi before prefetching the next four words.
                if constexpr (DeferHi) {
                    if (base + WK < groups) hi = stream_weight(weights + ahead * 8 + 4);
                }
                __syncwarp();
            }
            uint32_t p[4];
            ldmatrix_x4(p[0], p[1], p[2], p[3], wp + ri);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned k = ((4 * h + j) ^ (row % 4)) * 4 + col;
                const auto* a = reinterpret_cast<const uint2*>(tile.x[stage]) + row * 32 + k;
                const uint2 a0 = *a;
                const uint2 a1 = Rows == 16 ? a[8 * 32] : uint2{};
                uint32_t b0, b1;
                unpack_nibbles_u32(p[j], b0, b1);
                fq4_mma_s8(d, {a0.x, a1.x, a0.y, a1.y}, b0, b1);
            }
        }
        __syncwarp();
        const float s0 = fp16_bits_to_f32(__ldg(w.scale + n + g));
        const float o0 = fp16_bits_to_f32(__ldg(w.offset + n + g));
        const float s1 = fp16_bits_to_f32(__ldg(w.scale + n1 + g));
        const float o1 = fp16_bits_to_f32(__ldg(w.offset + n1 + g));
        const float xs0 = float(__ldg(gsum + m + g));
        const float xs1 = Rows == 16 ? float(__ldg(gsum + m1 + g)) : 0.0f;
        float4 next = sums[0];
        if (base + team < groups) fq4_fold_group(next, d, xs0, xs1, s0, s1, o0, o1);
        #pragma unroll
        for (unsigned i = 1; i < Slots; ++i) sums[i - 1] = sums[i];
        sums[Slots - 1] = next;
    }

    auto add = [](float4 a, float4 b) {
        return float4{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    };
    if constexpr (WK == 1) {
        return add(add(sums[0], sums[2]), add(sums[1], sums[3]));
    } else {
        // Recycle the staging buffers only after all reads have retired.
        __syncthreads();
        float4 sum = sums[0];
        if constexpr (WK == 2) sum = add(sum, sums[1]);
        if (team) scratch[team].partial[tid] = sum;
        __syncthreads();
        if (!team) {
            float4 other = scratch[1].partial[tid];
            if constexpr (WK == 4) {
                sum = add(sum, scratch[2].partial[tid]);
                other = add(other, scratch[3].partial[tid]);
            }
            sum = add(sum, other);
        }
        return sum;
    }
}

// SM120 needs the wider single-team budget for both 16-row projections.
template<unsigned Rows, unsigned WK, class OutT, bool SwiGLU>
static __global__ __launch_bounds__(256 * WK, (Rows == 16 && WK == 1 && (SwiGLU || wide_register_budget)) ? 3 : (Rows == 16 && WK == 2 && SwiGLU && wide_register_budget) ? 1 : 4 / WK)
void fq4_w4a8_stream_v2_kernel(const __grid_constant__ StreamBatch<OutT> batch,
                                const int8_t* x, const float* scale, const int32_t* gsum,
                                uint32_t M, uint32_t K) {
    __shared__ StreamScratch<Rows> scratch[WK];
    // Round each projection to whole CTAs so even an odd N has its own stride.
    unsigned tile = blockIdx.x, seg = 0;
    if constexpr (!SwiGLU) {
        while (seg + 1 < batch.count) {
            const unsigned tiles = 1 + (batch.segs[seg].N - 1) / 64;
            if (tile < tiles) break;
            tile -= tiles;
            ++seg;
        }
    }
    const auto& w = batch.segs[seg];
    const unsigned n0 = tile * 64 + (threadIdx.x / 32 % 8) * 8;
    constexpr bool defer_hi = wide_register_budget && Rows == 16 && WK == 4 && SwiGLU;
    float4 f = stream_product<Rows, WK, defer_hi>(w, x, gsum, M, K, n0, scratch);
    float4 up{};
    if constexpr (SwiGLU) {
        // Park the gate while the up projection needs multiple FP32
        // partials per thread. WK=4 keeps its single partial in registers.
        constexpr bool stage_gate = WK < 4 && Rows == 16;
        __shared__ float4 gate[stage_gate ? 256 : 1];
        if constexpr (stage_gate) {
            if (threadIdx.x < 256) gate[threadIdx.x] = f;
        }
        __syncthreads();
        up = stream_product<Rows, WK, defer_hi>(batch.segs[1], x, gsum, M, K, n0, scratch);
        if constexpr (stage_gate) {
            if (threadIdx.x < 256) f = gate[threadIdx.x];
        }
    }
    if (threadIdx.x >= 256) return;
    const unsigned c = n0 + (threadIdx.x % 4) * 2;
    auto emit = [&](unsigned r, float v0, float v1, float u0, float u1) {
        if (r >= M) return;
        const float as = __ldg(scale + r);
        if constexpr (SwiGLU) {
            auto activate = [&](float gv, float uv) {
                const float g = __bfloat162float(__float2bfloat16_rn(gv * as));
                const float u = __bfloat162float(__float2bfloat16_rn(uv * as));
                return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
            };
            if (c < w.N) w.out[size_t(r) * w.N + c] = activate(v0, u0);
            if (c + 1 < w.N) w.out[size_t(r) * w.N + c + 1] = activate(v1, u1);
        } else {
            fq4_store_pair(w.out, w.N, r, c, v0, v1, as);
        }
    };
    const unsigned r = threadIdx.x / 4 % 8;
    emit(r, f.x, f.y, up.x, up.y);
    if constexpr (Rows == 16) emit(r + 8, f.z, f.w, up.z, up.w);
}

// One warp computes 32x8. Four or eight warps share a 32x128
// activation stage, with independent teams handling alternate K groups.
struct Stream32Pair {
    float4 lo, hi;
};

template<unsigned BN>
union Stream32Scratch {
    struct {
        uint4 x[2][32 * 8];
        uint4 w[2][BN * 4];
    } tile;
    Stream32Pair partial[BN * 4];
};

template<unsigned BN, class Segment>
__device__ __forceinline__ Stream32Pair stream32_product(
    const Segment& w, const int8_t* x, const int32_t* gsum, unsigned M, unsigned K,
    unsigned m0, unsigned n0, Stream32Scratch<BN>* scratch) {
    static_assert(BN == 32 || BN == 64);
    constexpr unsigned Threads = BN * 4, WK = 512 / Threads;
    const unsigned tid = threadIdx.x % Threads, team = threadIdx.x / Threads;
    const unsigned lane = tid % 32, row = lane / 4, col = lane % 4;
    const unsigned groups = K / GROUP_SIZE;
    auto& tile = scratch[team].tile;
    const unsigned wi = (tid / 32) * 32 + stream_w_index(row, col);
    const unsigned ri = (tid / 32) * 32 + stream_w_index(lane % 8, lane / 8);
    const auto* weights = reinterpret_cast<const uint4*>(w.packed)
                        + size_t(min(n0 + row, w.N - 1)) * groups * 8 + col;
    const size_t n = size_t(min(n0 + lane % 8, w.N - 1)) * groups;
    auto stage = [&](unsigned h, unsigned g) {
        #pragma unroll
        for (unsigned i = 0; i < 256; i += Threads) {
            const unsigned r = (tid + i) / 8, v = tid % 8;
            const auto* src = x + size_t(min(m0 + r, M - 1)) * K;
            cp_async_16(tile.x[h] + r * 8 + (v ^ ((r % 4) * 2)),
                        src + g * GROUP_SIZE + h * 128 + v * 16);
        }
        cp_async_16(tile.w[h] + wi, weights + g * 8 + h * 4);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    Stream32Pair sum[4 / WK]{};
    if (team < groups) stage(0, team);
    for (unsigned g = team; g < groups; g += WK) {
        int4 d0{}, d1{};
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            // Publish this half and retire reads of the other half. Each
            // team has its own barrier so a short last round needs no padding.
            asm volatile("barrier.sync %0, %1;" :: "r"(team + 1), "n"(Threads) : "memory");
            if (!h || g + WK < groups) stage(h ^ 1, h ? g + WK : g);
            uint32_t p[4];
            ldmatrix_x4(p[0], p[1], p[2], p[3], tile.w[h] + ri);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned k = (j ^ (row % 4)) * 4 + col;
                const auto* a = reinterpret_cast<const uint2*>(tile.x[h]) + row * 16 + k;
                const uint2 a0 = a[0], a1 = a[8 * 16], a2 = a[16 * 16], a3 = a[24 * 16];
                uint32_t b0, b1;
                unpack_nibbles_u32(p[j], b0, b1);
                fq4_mma_s8(d0, {a0.x, a1.x, a0.y, a1.y}, b0, b1);
                fq4_mma_s8(d1, {a2.x, a3.x, a2.y, a3.y}, b0, b1);
            }
        }

        // Load metadata for eight columns and broadcast
        // the adjacent pair owned by each lane.
        const float sc = fp16_bits_to_f32(__ldg(w.scale + n + g));
        const float off = fp16_bits_to_f32(__ldg(w.offset + n + g));
        const float s0 = __shfl_sync(0xffffffffu, sc, col * 2);
        const float s1 = __shfl_sync(0xffffffffu, sc, col * 2 + 1);
        const float o0 = __shfl_sync(0xffffffffu, off, col * 2);
        const float o1 = __shfl_sync(0xffffffffu, off, col * 2 + 1);
        auto xs = [&](unsigned i) {
            return float(__ldg(gsum + size_t(min(m0 + row + i, M - 1)) * groups + g));
        };
        Stream32Pair next = sum[0];
        fq4_fold_group(next.lo, d0, xs(0), xs(8), s0, s1, o0, o1);
        fq4_fold_group(next.hi, d1, xs(16), xs(24), s0, s1, o0, o1);
        if constexpr (WK == 2) sum[0] = sum[1];
        sum[4 / WK - 1] = next;
    }

    // WK=2 pairs opposite slots locally. WK=4 pairs them across teams.
    auto add = [](Stream32Pair a, Stream32Pair b) {
        auto plus = [](float4 x, float4 y) {
            return float4{x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w};
        };
        return Stream32Pair{plus(a.lo, b.lo), plus(a.hi, b.hi)};
    };
    __syncthreads();
    Stream32Pair f = sum[0];
    if constexpr (WK == 2) f = add(f, sum[1]);
    if (team) scratch[team].partial[tid] = f;
    __syncthreads();
    if (!team) {
        auto other = scratch[1].partial[tid];
        if constexpr (WK == 4) {
            f = add(f, scratch[2].partial[tid]);
            other = add(other, scratch[3].partial[tid]);
        }
        f = add(f, other);
    }
    return f;
}

template<unsigned BN, class OutT, bool SwiGLU>
static __global__ __launch_bounds__(512, (SwiGLU || wide_register_budget) ? 1 : 2)
void fq4_w4a8_stream32_kernel(const __grid_constant__ StreamBatch<OutT> batch,
                              const int8_t* x, const float* scale, const int32_t* gsum,
                              unsigned M, unsigned K) {
    constexpr unsigned Threads = BN * 4;
    __shared__ Stream32Scratch<BN> scratch[512 / Threads];
    // Adjacent CTAs consume the same weight tile for different rows.
    unsigned tile = blockIdx.y + blockIdx.z * gridDim.y, seg = 0;
    if constexpr (!SwiGLU) {
        while (seg + 1 < batch.count) {
            const unsigned tiles = 1 + (batch.segs[seg].N - 1) / BN;
            if (tile < tiles) break;
            tile -= tiles;
            ++seg;
        }
    }
    const auto& w = batch.segs[seg];
    if (tile > (w.N - 1) / BN) return;
    const unsigned m0 = blockIdx.x * 32;
    const unsigned n0 = tile * BN + (threadIdx.x % Threads / 32) * 8;
    auto f = stream32_product(w, x, gsum, M, K, m0, n0, scratch);
    Stream32Pair up{};
    if constexpr (SwiGLU) {
        __syncthreads();
        up = stream32_product(batch.segs[1], x, gsum, M, K, m0, n0, scratch);
    }
    if (threadIdx.x >= Threads) return;
    const unsigned c = n0 + (threadIdx.x % 4) * 2;
    auto emit = [&](unsigned r, float v0, float v1, float u0, float u1) {
        if (r >= M) return;
        const float as = __ldg(scale + r);
        if constexpr (SwiGLU) {
            if (c < w.N) w.out[size_t(r) * w.N + c] = fq4_swiglu(v0, u0, as);
            if (c + 1 < w.N) w.out[size_t(r) * w.N + c + 1] = fq4_swiglu(v1, u1, as);
        } else {
            fq4_store_pair(w.out, w.N, r, c, v0, v1, as);
        }
    };
    const unsigned r = m0 + threadIdx.x / 4 % 8;
    emit(r, f.lo.x, f.lo.y, up.lo.x, up.lo.y);
    emit(r + 8, f.lo.z, f.lo.w, up.lo.z, up.lo.w);
    emit(r + 16, f.hi.x, f.hi.y, up.hi.x, up.hi.y);
    emit(r + 24, f.hi.z, f.hi.w, up.hi.z, up.hi.w);
}

// Preserve contiguous tiles in x, splitting only oversized y grids.
inline dim3 prefill_grid(uint32_t x, uint32_t y) {
    const uint32_t z = 1u + (y - 1u) / 65535u;
    return dim3(x, 1u + (y - 1u) / z, z);
}

inline bool use_imma_v2() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_FQ4_IMMA_V2");
        return !value || value[0] != '0';
    }();
    return enabled;
}

inline bool use_stream_v2() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_FQ4_STREAM_V2");
        return !value || value[0] != '0';
    }();
    return enabled;
}

inline bool fuse_opt() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_FQ4_FUSE_OPT");
        return !value || value[0] != '0';
    }();
    return enabled;
}

inline bool use_imma_swiglu(unsigned rows) {
    if (rows < (fuse_opt() ? 48u : 128u)) return false;
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_FQ4_IMMA_OPT");
        return !value || value[0] != '0';
    }();
    return enabled && use_imma_v2();
}

inline unsigned live_sms(unsigned sms) {
    if (sms > 1) return sms;
    static thread_local int cached = -1, count = 0;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (cached != device) {
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;
        cached = device;
    }
    return unsigned(count);
}

inline bool use_stream32(uint32_t M) {
    return M > 16 && M <= 128 && use_stream_v2() && use_imma_v2();
}

template<unsigned WK, bool SwiGLU, class OutT>
inline void launch_stream_tile(cudaStream_t st, uint32_t grid, const StreamBatch<OutT>& batch,
                               const ActQ8View& act) {
    if (act.M <= 8) {
        fq4_w4a8_stream_v2_kernel<8, WK, OutT, SwiGLU><<<grid, 256 * WK, 0, st>>>(
            batch, act.q, act.scale, act.gsum, act.M, act.K);
    } else {
        fq4_w4a8_stream_v2_kernel<16, WK, OutT, SwiGLU><<<grid, 256 * WK, 0, st>>>(
            batch, act.q, act.scale, act.gsum, act.M, act.K);
    }
}

template<bool SwiGLU, class OutT>
inline bool launch_stream_v2(cudaStream_t st, const StreamBatch<OutT>& batch, const ActQ8View& act, unsigned sms) {
    sms = live_sms(sms);
    if (!sms) return false;
    auto tiles = [&](unsigned width) {
        uint32_t count = 0;
        for (uint32_t i = 0; i < (SwiGLU ? 1u : batch.count); ++i)
            count += 1 + (batch.segs[i].N - 1) / width;
        return count;
    };
    const unsigned grid = tiles(64);

    if (act.M > 16) {
        // Use the wider tile when it still fills one wave.
        const unsigned rows = (act.M + 31) / 32;
        if (uint64_t(grid) * rows >= sms) {
            fq4_w4a8_stream32_kernel<64, OutT, SwiGLU><<<prefill_grid(rows, grid), 512, 0, st>>>(
                batch, act.q, act.scale, act.gsum, act.M, act.K);
        } else {
            fq4_w4a8_stream32_kernel<32, OutT, SwiGLU><<<prefill_grid(rows, tiles(32)), 512, 0, st>>>(
                batch, act.q, act.scale, act.gsum, act.M, act.K);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Split K only on short grids with enough independent groups.
    const uint32_t groups = act.K / GROUP_SIZE;
    if (10ull * grid <= 13ull * sms && groups >= 4) launch_stream_tile<4, SwiGLU>(st, grid, batch, act);
    else if (grid < 3ull * sms && groups >= 2) launch_stream_tile<2, SwiGLU>(st, grid, batch, act);
    else launch_stream_tile<1, SwiGLU>(st, grid, batch, act);
    return cudaGetLastError() == cudaSuccess;
}

template<class OutT>
inline bool launch_w4a8(cudaStream_t st, const WeightView& w, const ActQ8View& act, OutT* out,
                        unsigned sms = 1, [[maybe_unused]] bool prefer_stream32 = false) {
    if (!act.M || !w.valid() || !aligned16(w.packed) || !valid_act(act, w.K) || !out) return false;
    if (act.M == 1u) {
        sms = live_sms(sms);
        if (!sms) return false;
        if (w.N >= sms * 16ull) {
            const uint32_t grid = (w.N + 7u) / 8u;
            fq4_w4a8_gemv_kernel<1, 2, OutT, 4><<<grid, 128, 0, st>>>(
                w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
        } else {
            const uint32_t grid = (w.N + 3u) / 4u;
            fq4_w4a8_gemv_kernel<1, 1, OutT, 4><<<grid, 128, 0, st>>>(
                w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
        }
    } else if ((act.M <= 16u && use_stream_v2()) || use_stream32(act.M)) {
        StreamBatch<OutT> batch{};
        batch.count = 1;
        batch.segs[0] = {w.packed, w.scale, w.offset, w.N, out};
        return launch_stream_v2<false>(st, batch, act, sms);
    } else if (act.M <= 16u) {
        const uint32_t grid = (w.N + 31u) / 32u;
        if (act.M <= 8u) {
            fq4_w4a8_imma_stream_kernel<false, OutT, 4><<<grid, 128, 0, st>>>(
                w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
        } else {
            fq4_w4a8_imma_stream_kernel<true, OutT, 4><<<grid, 128, 0, st>>>(
                w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
        }
    } else if (act.M > 128u && use_imma_v2()) {
        // Three 8 KiB async stages plus two 8 KiB unpacked s8 tiles.
        const dim3 grid = prefill_grid(1u + (act.M - 1u) / 64u, 1u + (w.N - 1u) / 128u);
        fq4_w4a8_imma128_2x2_kernel<OutT, false, 3><<<grid, 256, 0, st>>>(
            w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
    } else if (act.M >= 128u) {
        const dim3 grid = prefill_grid(1u + (w.N - 1u) / 64u, 1u + (act.M - 1u) / 32u);
        fq4_w4a8_imma_kernel<OutT><<<grid, 256, 0, st>>>(
            w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
    } else if (act.M <= 32u || w.N < 1024u) {
        const dim3 grid((w.N + 31u) / 32u, (act.M + 15u) / 16u);
        fq4_w4a8_imma_v2_kernel<16u, 32u, 1u, 4u, 1u, 1u, 8u, OutT><<<grid, 128, 0, st>>>(
            w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
    } else {
        // 2-stage cp.async 64x128 IMMA (22 KiB smem, 125 regs -> 2 CTAs/SM for latency hiding)
        const dim3 grid((w.N + 127u) / 128u, (act.M + 63u) / 64u);
        fq4_w4a8_imma_v2_kernel<64u, 128u, 2u, 4u, 2u, 4u, 2u, OutT><<<grid, 256, 0, st>>>(
            w.packed, w.scale, w.offset, act.q, act.scale, act.gsum, out, act.M, w.N, w.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_w4a8_multi(cudaStream_t st, const MultiBatch& b, const ActQ8View& act,
                              unsigned sms = 1, bool prefer_stream32 = false) {
    if (act.M == 0 || b.count == 0 || b.total_rows == 0) return false;
    if (b.count > MultiBatch::max_segs || !valid_act(act, b.K)) return false;
    uint64_t total = 0;
    unsigned stripes = 0;
    bool aligned = true;
    for (uint32_t i = 0; i < b.count; ++i) {
        const auto& seg = b.segs[i];
        if (!seg.N || !seg.packed || !seg.scale || !seg.offset || !seg.out) return false;
        aligned &= aligned16(seg.packed);
        stripes += 1 + (seg.N - 1) / 32;
        // A warp cannot straddle two independent output strides. Let the
        // caller dispatch separate tail-masked projections in this case.
        if (act.M > 1 && act.M <= 16 && !use_stream_v2() && i + 1 < b.count && (seg.N & 7u))
            return false;
        total += seg.N;
    }
    if (total != b.total_rows) return false;
    const unsigned tiles = (stripes + 3) / 4;
    const bool fuse = act.M >= 48 && fuse_opt() && use_imma_v2();
    if (!aligned && !fuse) return false;
    if (act.M > 128u && fuse && aligned) {
        fq4_w4a8_imma128_multi_kernel<<<prefill_grid(1 + (act.M - 1) / 64, tiles), 256, 0, st>>>(b, act, tiles);
        return cudaGetLastError() == cudaSuccess;
    }
    if (!aligned || (act.M > 16 && !use_stream32(act.M))) {
        // Every prefill projection consumes the same prequantized activation.
        for (uint32_t i = 0; i < b.count; ++i) {
            const auto& s = b.segs[i];
            const WeightView w{s.packed, s.scale, s.offset, s.N, b.K};
            if (!aligned16(s.packed)) {
                const dim3 grid = prefill_grid(1 + (s.N - 1) / 64, 1 + (act.M - 1) / 32);
                fq4_w4a8_imma_kernel<__nv_bfloat16, true><<<grid, 256, 0, st>>>(
                    s.packed, s.scale, s.offset, act.q, act.scale, act.gsum, s.out, act.M, s.N, b.K);
                if (cudaGetLastError() != cudaSuccess) return false;
            } else if (!launch_w4a8(st, w, act, s.out, sms, prefer_stream32)) return false;
        }
        return true;
    }
    if (act.M > 1 && use_stream_v2()) {
        StreamBatch<__nv_bfloat16> batch{};
        batch.count = b.count;
        for (uint32_t i = 0; i < b.count; ++i) {
            const auto& s = b.segs[i];
            batch.segs[i] = {s.packed, s.scale, s.offset, s.N, s.out};
        }
        return launch_stream_v2<false>(st, batch, act, sms);
    }
    const uint32_t grid = (b.total_rows + 3u) / 4u;
    if (act.M == 1u) {
        fq4_w4a8_gemv_multi_kernel<1, 4><<<grid, 128, 0, st>>>(b, act.q, act.scale, act.gsum, act.M);
    } else if (act.M <= 8u) {
        const uint32_t g8 = (b.total_rows + 31u) / 32u;
        fq4_w4a8_imma_stream_multi_kernel<false, 4><<<g8, 128, 0, st>>>(b, act.q, act.scale, act.gsum, act.M);
    } else {
        const uint32_t g8 = (b.total_rows + 31u) / 32u;
        fq4_w4a8_imma_stream_multi_kernel<true, 4><<<g8, 128, 0, st>>>(b, act.q, act.scale, act.gsum, act.M);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_w4a8_swiglu(cudaStream_t st, const WeightView& gate, const WeightView& up,
                               const ActQ8View& act, __nv_bfloat16* out, unsigned sms,
                               bool prefer_stream32 = false) {
    const bool stream32 = use_stream32(act.M);
    const bool imma = !(prefer_stream32 && stream32) && use_imma_swiglu(act.M);
    if (!act.M || (act.M > 16 && !stream32 && !imma) ||
        gate.N != up.N || gate.K != up.K) return false;
    if (!gate.valid() || !up.valid() || !aligned16(gate.packed) || !aligned16(up.packed) ||
        !valid_act(act, gate.K) || !out) return false;
    if (imma) {
        const dim3 grid = prefill_grid(1u + (act.M - 1u) / 64u, 1u + (gate.N - 1u) / 64u);
        fq4_w4a8_imma128_2x2_kernel<__nv_bfloat16, true><<<grid, 256, 0, st>>>(
            gate.packed, gate.scale, gate.offset, act.q, act.scale, act.gsum, out, act.M, gate.N, gate.K, up);
        return cudaGetLastError() == cudaSuccess;
    }
    if (act.M > 1 && use_stream_v2()) {
        StreamBatch<__nv_bfloat16> batch{};
        batch.count = 2;
        batch.segs[0] = {gate.packed, gate.scale, gate.offset, gate.N, out};
        batch.segs[1] = {up.packed, up.scale, up.offset, up.N, out};
        return launch_stream_v2<true>(st, batch, act, sms);
    }
    const uint32_t grid = (gate.N + 3u) / 4u;
    if (act.M == 1u) {
        fq4_w4a8_gemv_swiglu_kernel<1, 4><<<grid, 128, 0, st>>>(
            gate.packed, gate.scale, gate.offset, up.packed, up.scale, up.offset,
            act.q, act.scale, act.gsum, out, act.M, gate.N, gate.K);
    } else if (act.M <= 8u) {
        const uint32_t g8 = (gate.N + 31u) / 32u;
        fq4_w4a8_imma_stream_swiglu_kernel<false, 4><<<g8, 128, 0, st>>>(
            gate.packed, gate.scale, gate.offset, up.packed, up.scale, up.offset,
            act.q, act.scale, act.gsum, out, act.M, gate.N, gate.K);
    } else {
        const uint32_t g8 = (gate.N + 31u) / 32u;
        fq4_w4a8_imma_stream_swiglu_kernel<true, 4><<<g8, 128, 0, st>>>(
            gate.packed, gate.scale, gate.offset, up.packed, up.scale, up.offset,
            act.q, act.scale, act.gsum, out, act.M, gate.N, gate.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline void launch_embed_lookup(cudaStream_t st, const WeightView& w, const int32_t* token_ids, uint32_t num_tokens, __nv_bfloat16* out) {
    if (num_tokens == 0) return;
    const dim3 grid(w.num_groups(), num_tokens);
    fq4_embed_lookup_kernel<<<grid, 256, 0, st>>>(w.packed, w.scale, w.offset, token_ids, out, num_tokens, w.N, w.K);
}

#endif // __CUDACC__
} // namespace hdlab::fq4
