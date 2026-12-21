#pragma once

#include "core/bf16_gemv.cuh"
#include <cstdint>
#include <type_traits>
#ifdef __CUDACC__
#include "core/bf16_tc_gemm.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::bf16_lin {

struct WeightView {
    const uint16_t* data{}; // [N, K] BF16 row-major
    uint32_t N{};
    uint32_t K{};
    bool valid() const { return data && N > 0 && K > 0; }
};

#ifdef __CUDACC__

struct MultiSeg {
    const uint16_t* w{};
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

__device__ __forceinline__ float dot_u4_bf16(uint4 wv, uint4 xv, float acc) {
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    acc = __fmaf_rn(w0.x, x0.x, acc);
    acc = __fmaf_rn(w0.y, x0.y, acc);
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    acc = __fmaf_rn(w1.x, x1.x, acc);
    acc = __fmaf_rn(w1.y, x1.y, acc);
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    acc = __fmaf_rn(w2.x, x2.x, acc);
    acc = __fmaf_rn(w2.y, x2.y, acc);
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
    acc = __fmaf_rn(w3.x, x3.x, acc);
    acc = __fmaf_rn(w3.y, x3.y, acc);
    return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template<class OutT>
__device__ __forceinline__ void store_out(OutT* p, float v) {
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *p = __float2bfloat16_rn(v);
    } else {
        *p = v;
    }
}

// Weights stream once. Preserve cache space for the shared input vector.
template<uint32_t M_BATCH>
__device__ __forceinline__ uint4 load_weight(const uint4* p) {
    if constexpr (M_BATCH == 1u) return __ldcs(p);
    return __ldg(p);
}

// Fast vectorized uint4 warp-per-row BF16 GEMV for small decode batches (M = 1..2).
// Keep two independent loads in flight. The single-row path budgets
// registers for 12 CTAs so the larger grid can improve occupancy.
template<uint32_t M_BATCH, uint32_t ROWS_PER_WARP, class OutT, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, (M_BATCH == 1u && ROWS_PER_WARP == 1u ? 12 : 8))
void bf16_gemv_vec_kernel(const __nv_bfloat16* __restrict__ w,
                          const __nv_bfloat16* __restrict__ x,
                          OutT* __restrict__ out,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0 = (blockIdx.x * WARPS + warp) * ROWS_PER_WARP;
    if (n0 >= N) return;

    if constexpr (M_BATCH == 2u) {
        const uint32_t first = blockIdx.y * M_BATCH;
        x += size_t(first) * K;
        out += size_t(first) * N;
        M -= first;
    }
    const uint32_t k_vec = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);

    float acc0[ROWS_PER_WARP][M_BATCH];
    float acc1[ROWS_PER_WARP][M_BATCH];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            acc0[r][m] = 0.0f;
            acc1[r][m] = 0.0f;
        }
    }

    const bool full_rows = (n0 + ROWS_PER_WARP <= N);
    if (full_rows) {
        uint32_t k = lane;
        #pragma unroll 1
        for (; k + 32u < k_vec; k += 64u) {
            uint4 xv0[M_BATCH], xv1[M_BATCH];
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                xv0[m] = (m < M) ? __ldg(x4 + size_t(m) * k_vec + k) : uint4{0, 0, 0, 0};
                xv1[m] = (m < M) ? __ldg(x4 + size_t(m) * k_vec + k + 32u) : uint4{0, 0, 0, 0};
            }
            uint4 wv0[ROWS_PER_WARP], wv1[ROWS_PER_WARP];
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                const uint4* wr = w4 + size_t(n0 + r) * k_vec + k;
                wv0[r] = load_weight<M_BATCH>(wr);
                wv1[r] = load_weight<M_BATCH>(wr + 32u);
            }
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                #pragma unroll
                for (uint32_t m = 0; m < M_BATCH; ++m) {
                    acc0[r][m] = dot_u4_bf16(wv0[r], xv0[m], acc0[r][m]);
                    acc1[r][m] = dot_u4_bf16(wv1[r], xv1[m], acc1[r][m]);
                }
            }
        }
        for (; k < k_vec; k += 32u) {
            uint4 xv0[M_BATCH];
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                xv0[m] = (m < M) ? __ldg(x4 + size_t(m) * k_vec + k) : uint4{0, 0, 0, 0};
            }
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                const uint4 wv0 = load_weight<M_BATCH>(w4 + size_t(n0 + r) * k_vec + k);
                #pragma unroll
                for (uint32_t m = 0; m < M_BATCH; ++m) {
                    acc0[r][m] = dot_u4_bf16(wv0, xv0[m], acc0[r][m]);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < k_vec; k += 32u) {
            uint4 xv[M_BATCH];
            #pragma unroll
            for (uint32_t m = 0; m < M_BATCH; ++m) {
                xv[m] = (m < M) ? __ldg(x4 + size_t(m) * k_vec + k) : uint4{0, 0, 0, 0};
            }
            #pragma unroll
            for (uint32_t r = 0; r < ROWS_PER_WARP; ++r) {
                if (n0 + r < N) {
                    const uint4 wv = load_weight<M_BATCH>(w4 + size_t(n0 + r) * k_vec + k);
                    #pragma unroll
                    for (uint32_t m = 0; m < M_BATCH; ++m) {
                        acc0[r][m] = dot_u4_bf16(wv, xv[m], acc0[r][m]);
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
                    const float s = warp_sum(acc0[r][m] + acc1[r][m]);
                    if (lane == 0) store_out(out + size_t(m) * N + (n0 + r), s);
                }
            }
        }
    }
}

// Generic fused multi-segment BF16 GEMV (up to 4 projections sharing x[M, K]).
// Explicit pointer selection avoids copying MultiBatch to local stack (0 B stack frame).
template<uint32_t M_BATCH, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, 8)
void bf16_gemv_multi_kernel(MultiSeg s0, MultiSeg s1, MultiSeg s2, MultiSeg s3,
                            uint32_t total_rows, uint32_t K,
                            const __nv_bfloat16* __restrict__ x, uint32_t M) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t lrow = blockIdx.x * WARPS + warp;
    if (lrow >= total_rows) return;

    MultiSeg seg = s0;
    if (lrow >= seg.N) {
        lrow -= seg.N;
        seg = s1;
        if (lrow >= seg.N) {
            lrow -= seg.N;
            seg = s2;
            if (lrow >= seg.N) {
                lrow -= seg.N;
                seg = s3;
            }
        }
    }

    const uint32_t k_vec = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(seg.w) + size_t(lrow) * k_vec;

    float acc0[M_BATCH] = {};
    float acc1[M_BATCH] = {};
    uint32_t k = lane;
    #pragma unroll (M_BATCH == 1u ? 2 : 1)
    for (; k + 32u < k_vec; k += 64u) {
        const uint4 wv0 = load_weight<M_BATCH>(w4 + k);
        const uint4 wv1 = load_weight<M_BATCH>(w4 + k + 32u);
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4 xv0 = __ldg(x4 + size_t(m) * k_vec + k);
                const uint4 xv1 = __ldg(x4 + size_t(m) * k_vec + k + 32u);
                acc0[m] = dot_u4_bf16(wv0, xv0, acc0[m]);
                acc1[m] = dot_u4_bf16(wv1, xv1, acc1[m]);
            }
        }
    }
    for (; k < k_vec; k += 32u) {
        const uint4 wv0 = load_weight<M_BATCH>(w4 + k);
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4 xv0 = __ldg(x4 + size_t(m) * k_vec + k);
                acc0[m] = dot_u4_bf16(wv0, xv0, acc0[m]);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < M_BATCH; ++m) {
        if (m < M) {
            const float sum = warp_sum(acc0[m] + acc1[m]);
            if (lane == 0) seg.out[size_t(m) * seg.N + lrow] = __float2bfloat16_rn(sum);
        }
    }
}

// Fused gate + up + SwiGLU BF16 GEMV for small decode batches (M = 1..2).
// 2x unrolled uint4 prefetch hides DRAM latency while reusing x vectors in registers.
template<uint32_t M_BATCH, uint32_t WARPS = 4>
static __global__ __launch_bounds__(WARPS * 32, 8)
void bf16_gemv_swiglu_kernel(const __nv_bfloat16* __restrict__ w_gate,
                             const __nv_bfloat16* __restrict__ w_up,
                             const __nv_bfloat16* __restrict__ x,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * WARPS + warp;
    if (n >= N) return;

    const uint32_t k_vec = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* g4 = reinterpret_cast<const uint4*>(w_gate) + size_t(n) * k_vec;
    const uint4* u4 = reinterpret_cast<const uint4*>(w_up) + size_t(n) * k_vec;

    float ag0[M_BATCH] = {}, ag1[M_BATCH] = {};
    float au0[M_BATCH] = {}, au1[M_BATCH] = {};
    uint32_t k = lane;
    #pragma unroll (M_BATCH == 1u ? 2 : 1)
    for (; k + 32u < k_vec; k += 64u) {
        const uint4 gv0 = load_weight<M_BATCH>(g4 + k);
        const uint4 uv0 = load_weight<M_BATCH>(u4 + k);
        const uint4 gv1 = load_weight<M_BATCH>(g4 + k + 32u);
        const uint4 uv1 = load_weight<M_BATCH>(u4 + k + 32u);
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4 xv0 = __ldg(x4 + size_t(m) * k_vec + k);
                const uint4 xv1 = __ldg(x4 + size_t(m) * k_vec + k + 32u);
                ag0[m] = dot_u4_bf16(gv0, xv0, ag0[m]);
                au0[m] = dot_u4_bf16(uv0, xv0, au0[m]);
                ag1[m] = dot_u4_bf16(gv1, xv1, ag1[m]);
                au1[m] = dot_u4_bf16(uv1, xv1, au1[m]);
            }
        }
    }
    for (; k < k_vec; k += 32u) {
        const uint4 gv0 = load_weight<M_BATCH>(g4 + k);
        const uint4 uv0 = load_weight<M_BATCH>(u4 + k);
        #pragma unroll
        for (uint32_t m = 0; m < M_BATCH; ++m) {
            if (m < M) {
                const uint4 xv0 = __ldg(x4 + size_t(m) * k_vec + k);
                ag0[m] = dot_u4_bf16(gv0, xv0, ag0[m]);
                au0[m] = dot_u4_bf16(uv0, xv0, au0[m]);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0; m < M_BATCH; ++m) {
        if (m < M) {
            const float gsum = warp_sum(ag0[m] + ag1[m]);
            const float usum = warp_sum(au0[m] + au1[m]);
            if (lane == 0) {
                const float g = __bfloat162float(__float2bfloat16_rn(gsum));
                const float u = __bfloat162float(__float2bfloat16_rn(usum));
                out[size_t(m) * N + n] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
            }
        }
    }
}

static __global__ __launch_bounds__(256, 4)
void bf16_embed_lookup_kernel(const __nv_bfloat16* __restrict__ table,
                              const int32_t* __restrict__ token_ids,
                              __nv_bfloat16* __restrict__ out,
                              uint32_t num_tokens,
                              uint32_t N,
                              uint32_t K) {
    const uint32_t t = blockIdx.y;
    if (t >= num_tokens) return;
    const uint32_t tid = token_ids[t] >= 0 ? static_cast<uint32_t>(token_ids[t]) : 0u;
    const uint32_t row = (tid < N) ? tid : 0u;
    const __nv_bfloat16* src = table + size_t(row) * K;
    __nv_bfloat16* dst = out + size_t(t) * K;
    for (uint32_t k = blockIdx.x * 256u + threadIdx.x; k < K; k += gridDim.x * 256u) {
        dst[k] = src[k];
    }
}

inline void launch_embed_lookup(cudaStream_t st, const WeightView& w, const int32_t* token_ids,
                                uint32_t num_tokens, __nv_bfloat16* out) {
    if (num_tokens == 0) return;
    const dim3 grid((w.K + 255u) / 256u, num_tokens);
    bf16_embed_lookup_kernel<<<grid, 256, 0, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(w.data), token_ids, out, num_tokens, w.N, w.K);
}

inline bool is_vec_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template<class OutT>
inline bool launch_linear(cudaStream_t st, unsigned sms, const WeightView& w,
                          const __nv_bfloat16* x, uint32_t M, OutT* out) {
    if (M == 0) return true;
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w.data);
    if (M <= 2u && (w.K % 8u) == 0u && is_vec_aligned(wb) && is_vec_aligned(x)) {
        if (M == 1u) {
            // Keep one warp per row until even paired rows supply 32 warps/SM.
            if (w.N >= sms * 64u) {
                const uint32_t grid = (w.N + 7u) / 8u;
                bf16_gemv_vec_kernel<1, 2, OutT, 4><<<grid, 128, 0, st>>>(wb, x, out, M, w.N, w.K);
            } else {
                const uint32_t grid = (w.N + 3u) / 4u;
                bf16_gemv_vec_kernel<1, 1, OutT, 4><<<grid, 128, 0, st>>>(wb, x, out, M, w.N, w.K);
            }
        } else {
            if (w.N >= sms * 16u) {
                const uint32_t grid = (w.N + 7u) / 8u;
                bf16_gemv_vec_kernel<2, 2, OutT, 4><<<grid, 128, 0, st>>>(wb, x, out, M, w.N, w.K);
            } else {
                const uint32_t grid = (w.N + 3u) / 4u;
                bf16_gemv_vec_kernel<2, 1, OutT, 4><<<grid, 128, 0, st>>>(wb, x, out, M, w.N, w.K);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return bf16_tc::launch_gemm(st, sms, wb, x, M, w.N, w.K, out);
}

inline bool launch_multi_bf16(cudaStream_t st, unsigned sms, const MultiBatch& b,
                              const __nv_bfloat16* x, uint32_t M) {
    if (!M || M > 16 || !b.count || b.count > MultiBatch::max_segs || !b.total_rows) return false;
    if (M > 2) {
        bf16_tc::MultiSeg segments[4]{};
        for (uint32_t i = 0; i < b.count; ++i) {
            const auto& s = b.segs[i];
            segments[i] = {reinterpret_cast<const __nv_bfloat16*>(s.w), s.N, s.out};
        }
        return bf16_tc::launch_multi_bf16(st, sms, segments, b.count, b.total_rows, b.K, x, M);
    }
    if ((b.K % 8u) != 0u || !is_vec_aligned(x)) return false;
    for (uint32_t i = 0; i < b.count; ++i) {
        if (!b.segs[i].w || !b.segs[i].out || !is_vec_aligned(b.segs[i].w)) return false;
    }
    const uint32_t grid = (b.total_rows + 3u) / 4u;
    if (M == 1u) {
        bf16_gemv_multi_kernel<1, 4><<<grid, 128, 0, st>>>(
            b.segs[0], b.segs[1], b.segs[2], b.segs[3], b.total_rows, b.K, x, M);
    } else {
        bf16_gemv_multi_kernel<2, 4><<<grid, 128, 0, st>>>(
            b.segs[0], b.segs[1], b.segs[2], b.segs[3], b.total_rows, b.K, x, M);
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_gate_up_swiglu(cudaStream_t st, unsigned sms,
                                  const WeightView& gate, const WeightView& up,
                                  const __nv_bfloat16* x, uint32_t M, __nv_bfloat16* out) {
    if (!M) return true;
    if (gate.N != up.N || gate.K != up.K) return false;
    const auto* gb = reinterpret_cast<const __nv_bfloat16*>(gate.data);
    const auto* ub = reinterpret_cast<const __nv_bfloat16*>(up.data);
    if (M >= 3) return bf16_tc::launch_swiglu_bf16(st, sms, gb, ub, x, M, gate.N, gate.K, out);
    if (gate.K % 8u == 0 && is_vec_aligned(gb) && is_vec_aligned(ub) && is_vec_aligned(x)) {
        const uint32_t grid = (gate.N + 3u) / 4u;
        if (M == 1u) {
            bf16_gemv_swiglu_kernel<1, 4><<<grid, 128, 0, st>>>(gb, ub, x, out, M, gate.N, gate.K);
        } else {
            bf16_gemv_swiglu_kernel<2, 4><<<grid, 128, 0, st>>>(gb, ub, x, out, M, gate.N, gate.K);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

#endif // __CUDACC__
} // namespace hdlab::bf16_lin
