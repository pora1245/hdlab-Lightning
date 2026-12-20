#pragma once

#include "core/bf16_gemv.cuh"
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#ifdef __CUDACC__
#include <cublasLt.h>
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

namespace detail {

struct LtKey {
    int dev{};
    uint32_t M{};
    uint32_t N{};
    uint32_t K{};
    uint32_t ld_out{};
    uint32_t out_dt{};
    size_t ws_bytes{};

    bool operator==(const LtKey& o) const {
        return dev == o.dev && M == o.M && N == o.N && K == o.K &&
               ld_out == o.ld_out && out_dt == o.out_dt && ws_bytes == o.ws_bytes;
    }
};

struct LtKeyHash {
    size_t operator()(const LtKey& k) const noexcept {
        size_t h = size_t(k.dev) * 1315423911u;
        h ^= size_t(k.M) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= size_t(k.N) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= size_t(k.K) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= size_t(k.ld_out) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= size_t(k.out_dt) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= k.ws_bytes + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t layout_w{};
    cublasLtMatrixLayout_t layout_x{};
    cublasLtMatrixLayout_t layout_out{};
    cublasLtMatmulAlgo_t algo{};
    bool valid{false};
};

inline bool get_or_create_lt_plan(cublasLtHandle_t lt, const LtKey& key, LtPlan& out_plan,
                                  uint64_t* post_seal_allocs) {
    static std::mutex mu;
    static std::unordered_map<LtKey, LtPlan, LtKeyHash> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(key);
        if (it != cache.end()) {
            out_plan = it->second;
            return out_plan.valid;
        }
    }

    // Sealed contexts may only reuse prewarmed plans. Count an attempted
    // creation before it can allocate a descriptor or grow the cache.
    if (post_seal_allocs) {
        ++*post_seal_allocs;
        return false;
    }
    LtPlan plan{};
    const cublasOperation_t trans_t = CUBLAS_OP_T;
    const cublasOperation_t trans_n = CUBLAS_OP_N;
    const cudaDataType_t out_dt = static_cast<cudaDataType_t>(key.out_dt);

    if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return false;
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));

    cublasLtMatrixLayoutCreate(&plan.layout_w, CUDA_R_16BF, key.K, key.N, key.K);
    cublasLtMatrixLayoutCreate(&plan.layout_x, CUDA_R_16BF, key.K, key.M, key.K);
    cublasLtMatrixLayoutCreate(&plan.layout_out, out_dt, key.N, key.M, key.ld_out);

    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &key.ws_bytes, sizeof(key.ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
        lt, plan.desc, plan.layout_w, plan.layout_x, plan.layout_out, plan.layout_out,
        pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
        plan.algo = heur.algo;
        plan.valid = true;
    } else {
        cublasLtMatrixLayoutDestroy(plan.layout_out);
        cublasLtMatrixLayoutDestroy(plan.layout_x);
        cublasLtMatrixLayoutDestroy(plan.layout_w);
        cublasLtMatmulDescDestroy(plan.desc);
        plan = LtPlan{};
    }

    std::lock_guard<std::mutex> lk(mu);
    auto [it, inserted] = cache.emplace(key, plan);
    if (!inserted && plan.valid) {
        cublasLtMatrixLayoutDestroy(plan.layout_out);
        cublasLtMatrixLayoutDestroy(plan.layout_x);
        cublasLtMatrixLayoutDestroy(plan.layout_w);
        cublasLtMatmulDescDestroy(plan.desc);
    }
    out_plan = it->second;
    return out_plan.valid;
}

} // namespace detail

template<class OutT>
inline bool launch_cublaslt_gemm_strided(cublasLtHandle_t lt, cudaStream_t st,
                                         void* lt_workspace, size_t lt_workspace_bytes,
                                         const __nv_bfloat16* w, const __nv_bfloat16* x,
                                         uint32_t M, uint32_t N, uint32_t K, uint32_t ld_out,
                                         OutT* out, uint64_t* post_seal_allocs) {
    int dev = 0;
    cudaGetDevice(&dev);
    const cudaDataType_t out_dt = std::is_same_v<OutT, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_32F;
    const detail::LtKey key{dev, M, N, K, ld_out, uint32_t(out_dt), lt_workspace_bytes};
    detail::LtPlan plan{};
    if (!detail::get_or_create_lt_plan(lt, key, plan, post_seal_allocs)) return false;
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(lt, plan.desc, &alpha, w, plan.layout_w, x, plan.layout_x, &beta,
                          out, plan.layout_out, out, plan.layout_out, &plan.algo,
                          lt_workspace, lt_workspace_bytes, st) == CUBLAS_STATUS_SUCCESS;
}

template<class OutT>
inline bool launch_cublaslt_gemm(cublasLtHandle_t lt, cudaStream_t st,
                                 void* lt_workspace, size_t lt_workspace_bytes,
                                 const __nv_bfloat16* w, const __nv_bfloat16* x,
                                 uint32_t M, uint32_t N, uint32_t K, OutT* out,
                                 uint64_t* post_seal_allocs) {
    return launch_cublaslt_gemm_strided<OutT>(lt, st, lt_workspace, lt_workspace_bytes,
                                              w, x, M, N, K, N, out, post_seal_allocs);
}

inline bool is_vec_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// The shared Lt heuristic uses the default 256-byte pointer alignment.
inline bool is_lt_aligned(const void* p) {
    return p && (reinterpret_cast<uintptr_t>(p) & 255u) == 0u;
}

inline bool use_m1_cublas() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_BF16_M1_CUBLAS");
        return value && value[0] == '1';
    }();
    return enabled;
}

// The concatenated GEMM produces [M,sum(N)]. Scatter vectors to the
// independent [M,N_i] matrices expected by the caller, without padding.
static __global__ __launch_bounds__(128)
void bf16_scatter_kernel(const uint4* __restrict__ src, uint32_t stride,
                         uint4* y0, uint32_t n0, uint4* y1, uint32_t n1,
                         uint4* y2, uint32_t n2, uint4* y3, uint32_t n3) {
    const uint32_t m = blockIdx.y;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= stride) return;
    const uint4 v = src[size_t(m) * stride + j];
    if (j < n0) { y0[size_t(m) * n0 + j] = v; return; }
    j -= n0;
    if (j < n1) { y1[size_t(m) * n1 + j] = v; return; }
    j -= n1;
    if (j < n2) { y2[size_t(m) * n2 + j] = v; return; }
    y3[size_t(m) * n3 + j - n2] = v;
}

inline bool launch_concat_bf16(cublasLtHandle_t lt, cudaStream_t st, void* workspace,
                               size_t workspace_bytes, const MultiBatch& b, const __nv_bfloat16* x,
                               uint32_t M, void* scratch, uint64_t scratch_bytes, uint64_t* post_seal_allocs) {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_BF16_MULTI_CUBLAS");
        return !value || value[0] != '0';
    }();
    if (!enabled || !lt || !is_lt_aligned(scratch) || !b.K ||
        b.count < 2u || b.count > MultiBatch::max_segs ||
        !is_lt_aligned(x) || b.K % 8u || uint64_t(M) * b.total_rows * 2u > scratch_bytes)
        return false;
    const auto& s = b.segs;
    if (!is_lt_aligned(s[0].w)) return false;
    uintptr_t next = reinterpret_cast<uintptr_t>(s[0].w);
    for (uint32_t i = 0; i < b.count; ++i) {
        if (!s[i].w || !s[i].N || s[i].N % 8u || !is_vec_aligned(s[i].w) ||
            !is_vec_aligned(s[i].out) || reinterpret_cast<uintptr_t>(s[i].w) != next)
            return false;
        next += size_t(s[i].N) * b.K * sizeof(__nv_bfloat16);
    }
    if (!launch_cublaslt_gemm(lt, st, workspace, workspace_bytes,
                               reinterpret_cast<const __nv_bfloat16*>(s[0].w), x, M,
                               b.total_rows, b.K, static_cast<__nv_bfloat16*>(scratch), post_seal_allocs))
        return false;
    const uint32_t stride = b.total_rows / 8u;
    bf16_scatter_kernel<<<dim3((stride + 127u) / 128u, M), 128, 0, st>>>(
        static_cast<const uint4*>(scratch), stride,
        reinterpret_cast<uint4*>(s[0].out), s[0].N / 8u,
        reinterpret_cast<uint4*>(s[1].out), s[1].N / 8u,
        reinterpret_cast<uint4*>(s[2].out), s[2].N / 8u,
        reinterpret_cast<uint4*>(s[3].out), s[3].N / 8u);
    return cudaGetLastError() == cudaSuccess;
}

template<class OutT>
inline bool launch_linear(cublasLtHandle_t lt, cudaStream_t st, unsigned sms,
                          void* lt_workspace, size_t lt_workspace_bytes,
                          const WeightView& w, const __nv_bfloat16* x,
                          uint32_t M, OutT* out, uint64_t* post_seal_allocs) {
    if (M == 0) return true;
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(w.data);
    if (M <= 2u && (w.K % 8u) == 0u && is_vec_aligned(wb) && is_vec_aligned(x)) {
        if (M == 1u) {
            if (use_m1_cublas() && lt && is_lt_aligned(wb) && is_lt_aligned(x) && is_lt_aligned(out) &&
                launch_cublaslt_gemm(lt, st, lt_workspace, lt_workspace_bytes, wb, x, M, w.N, w.K, out, post_seal_allocs))
                return true;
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
    if (!lt) {
        // Native BF16 weights (e.g. draft convolution and selector projections)
        // remain BF16 even when the target uses an integer backend.
        if (w.K % 8u || !is_vec_aligned(wb) || !is_vec_aligned(x) || M > 2u * 65535u) return false;
        const dim3 grid((w.N + 3u) / 4u, (M + 1u) / 2u);
        bf16_gemv_vec_kernel<2, 1, OutT><<<grid, 128, 0, st>>>(wb, x, out, M, w.N, w.K);
        return cudaGetLastError() == cudaSuccess;
    }
    return launch_cublaslt_gemm<OutT>(lt, st, lt_workspace, lt_workspace_bytes,
                                      wb, x, M, w.N, w.K, out, post_seal_allocs);
}

inline bool launch_multi_bf16(cudaStream_t st, const MultiBatch& b,
                              const __nv_bfloat16* x, uint32_t M) {
    if (M == 0 || M > 2u || b.count == 0 || b.total_rows == 0) return false;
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

inline bool launch_gate_up_swiglu(cublasLtHandle_t lt, cudaStream_t st, unsigned sms,
                                  void* lt_workspace, size_t lt_workspace_bytes,
                                  const WeightView& gate, const WeightView& up,
                                  const __nv_bfloat16* x, uint32_t M, __nv_bfloat16* out) {
    (void)lt; (void)sms; (void)lt_workspace; (void)lt_workspace_bytes;
    if (M == 0) return true;
    if (M == 1u && use_m1_cublas()) return false;
    if (M <= 2u && gate.N == up.N && gate.K == up.K && (gate.K % 8u) == 0u &&
        is_vec_aligned(gate.data) && is_vec_aligned(up.data) && is_vec_aligned(x)) {
        const auto* gb = reinterpret_cast<const __nv_bfloat16*>(gate.data);
        const auto* ub = reinterpret_cast<const __nv_bfloat16*>(up.data);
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
