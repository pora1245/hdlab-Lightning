#include "epilogue/mhc_sinkhorn.cuh"
// SPDX-License-Identifier: Apache-2.0
// HDLAB Clean-Room SM80+ Fused mHC CUDA Kernels (Prefill & Decode)
//
// Replaces 3 separate TileLang/Triton kernels at every sublayer boundary
// (80 calls per forward pass on DeepSeek-V4.1-Flash) with:
//   1. hdlab_mhc_post_collapse_rmsnorm:
//      Single-pass vectorized (uint4 = 8x bf16) post-mix update + residual
//      writeback + pre-mix collapse in shared memory + RMSNorm + inv_rms.
//   2. hdlab_mhc_mix_gemm_fp32:
//      Low-latency split-K GEMM for small/medium decode batches (M <= 192)
//      reading the 1.97 MB FP32 fn matrix once in coalesced float4 loads.
//      (High-M prefill M > 192 uses BF16 TensorCore GEMM.)
//   3. hdlab_mhc_sinkhorn:
//      Register-resident 20-iteration Sinkhorn-Knopp + sigmoid pre/post mix.
//   4. HDLAB_DSV41_FAST_MHC=0 restores the fused FP32 mix kernels.
//      The default uses BF16 MMA partials and a per-token tail.
//      The small-M tail overlaps Sinkhorn with RMSNorm, or leaves the
//      former to the caller when the deferred flag is set.

#include "dsv41_plan.hpp"
#include "dsv41_mhc_plan.hpp"
#include "dsv41_ops.hpp"
#include "core/bf16_tc_gemm.cuh"
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float mhc_mad(float x, float y, float z) {
#if HDLAB_FAST_FMAD
    return fmaf(x, y, z);
#else
    return x * y + z;
#endif
}

// One block (256 threads) per token. Each thread processes H/256 elements in
// uint4 (8x bf16) vectors. For H=5120: 5120/8 = 640 uint4s -> 2.5 uint4/thread.
// Dynamic shared memory holds collapsed[H] as bf16 (10 KiB for H=5120).
// The vector stride and warp reductions require exactly 256 threads.
// One CTA owns a row. Each lane reads all four vectors for its disjoint
// eight-column slice before writing it. Allow res_ptr == res_out_ptr.
template <bool DO_POST, bool HAS_PRE_MIX, bool HAS_NORM, class Input = __nv_bfloat16>
__global__ void __launch_bounds__(256) mhc_post_collapse_rmsnorm_kernel(
    const Input* __restrict__ x_ptr,          // [M, H] (nullable if !DO_POST)
    const __nv_bfloat16* res_ptr,        // [M, 4, H]
    const float* __restrict__ post_ptr,               // [M, 4] (nullable if !DO_POST)
    const float* __restrict__ comb_ptr,               // [M, 4, 4] (nullable if !DO_POST)
    const float* __restrict__ pre_ptr,                // [M, 4] (nullable if !HAS_PRE_MIX)
    const __nv_bfloat16* __restrict__ norm_w_ptr,     // [H] (nullable if !HAS_NORM)
    __nv_bfloat16* res_out_ptr,          // [M, 4, H]
    __nv_bfloat16* __restrict__ layer_in_ptr,         // [M, H]
    float* __restrict__ inv_rms_ptr,                  // [M]
    int M,
    int H,
    float rms_eps,
    float norm_eps) {
    extern __shared__ __nv_bfloat16 s_col[];
    __shared__ float s_warp_a[8];
    __shared__ float s_warp_b[8];

    int t = blockIdx.x;
    if (t >= M) return;

    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
    if constexpr (DO_POST) {
        const float* pm = post_ptr + (size_t)t * 4;
        p0 = pm[0]; p1 = pm[1]; p2 = pm[2]; p3 = pm[3];
        const float* cm = comb_ptr + (size_t)t * 16;
        // comb[i, j] = cm[i*4 + j]; output j sums over i
        c00 = cm[0];  c01 = cm[1];  c02 = cm[2];  c03 = cm[3];
        c10 = cm[4];  c11 = cm[5];  c12 = cm[6];  c13 = cm[7];
        c20 = cm[8];  c21 = cm[9];  c22 = cm[10]; c23 = cm[11];
        c30 = cm[12]; c31 = cm[13]; c32 = cm[14]; c33 = cm[15];
    }

    float q0 = 1.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if constexpr (HAS_PRE_MIX) {
        const float* qm = pre_ptr + (size_t)t * 4;
        q0 = qm[0]; q1 = qm[1]; q2 = qm[2]; q3 = qm[3];
    }

    const int vec_n = H >> 3;  // 8 bf16 per uint4
    const size_t r_base = (size_t)t * 4 * vec_n;
    const uint4* r0_in = reinterpret_cast<const uint4*>(res_ptr) + r_base;
    const uint4* r1_in = r0_in + vec_n;
    const uint4* r2_in = r1_in + vec_n;
    const uint4* r3_in = r2_in + vec_n;

    uint4* r0_out = reinterpret_cast<uint4*>(res_out_ptr) + r_base;
    uint4* r1_out = r0_out + vec_n;
    uint4* r2_out = r1_out + vec_n;
    uint4* r3_out = r2_out + vec_n;

    const uint4* x_in = DO_POST ? (reinterpret_cast<const uint4*>(x_ptr) + (size_t)t * vec_n) : nullptr;
    uint4* s_col_v = reinterpret_cast<uint4*>(s_col);
    uint4* li_out = reinterpret_cast<uint4*>(layer_in_ptr) + (size_t)t * vec_n;

    float res_sq = 0.0f;
    float col_sq = 0.0f;

    for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
        uint4 v0 = r0_in[vi];
        uint4 v1 = r1_in[vi];
        uint4 v2 = r2_in[vi];
        uint4 v3 = r3_in[vi];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 vx;
        const __nv_bfloat162* bx = nullptr;
        if constexpr (DO_POST) {
            if constexpr (std::is_same_v<Input, float>) {
                auto src = reinterpret_cast<const float2*>(x_ptr + (size_t)t * H + vi * 8);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    reinterpret_cast<__nv_bfloat162*>(&vx)[j] = __float22bfloat162_rn(src[j]);
            } else {
                vx = x_in[vi];
            }
            bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
        }

        uint4 o0, o1, o2, o3, oc;
        __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
        __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
        __nv_bfloat162* bo2 = reinterpret_cast<__nv_bfloat162*>(&o2);
        __nv_bfloat162* bo3 = reinterpret_cast<__nv_bfloat162*>(&o3);
        __nv_bfloat162* boc = reinterpret_cast<__nv_bfloat162*>(&oc);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f0 = __bfloat1622float2(b0[k]);
            float2 f1 = __bfloat1622float2(b1[k]);
            float2 f2 = __bfloat1622float2(b2[k]);
            float2 f3 = __bfloat1622float2(b3[k]);

            float n0x, n0y, n1x, n1y, n2x, n2y, n3x, n3y;
            if constexpr (DO_POST) {
                float2 fx = __bfloat1622float2(bx[k]);
                // Match the reference BF16 rounding point
                __nv_bfloat162 t0 = __float22bfloat162_rn(make_float2(
                    mhc_mad(p0, fx.x, mhc_mad(c30, f3.x, mhc_mad(c20, f2.x, mhc_mad(c10, f1.x, c00 * f0.x)))),
                    mhc_mad(p0, fx.y, mhc_mad(c30, f3.y, mhc_mad(c20, f2.y, mhc_mad(c10, f1.y, c00 * f0.y))))));
                __nv_bfloat162 t1 = __float22bfloat162_rn(make_float2(
                    mhc_mad(p1, fx.x, mhc_mad(c31, f3.x, mhc_mad(c21, f2.x, mhc_mad(c11, f1.x, c01 * f0.x)))),
                    mhc_mad(p1, fx.y, mhc_mad(c31, f3.y, mhc_mad(c21, f2.y, mhc_mad(c11, f1.y, c01 * f0.y))))));
                __nv_bfloat162 t2 = __float22bfloat162_rn(make_float2(
                    mhc_mad(p2, fx.x, mhc_mad(c32, f3.x, mhc_mad(c22, f2.x, mhc_mad(c12, f1.x, c02 * f0.x)))),
                    mhc_mad(p2, fx.y, mhc_mad(c32, f3.y, mhc_mad(c22, f2.y, mhc_mad(c12, f1.y, c02 * f0.y))))));
                __nv_bfloat162 t3 = __float22bfloat162_rn(make_float2(
                    mhc_mad(p3, fx.x, mhc_mad(c33, f3.x, mhc_mad(c23, f2.x, mhc_mad(c13, f1.x, c03 * f0.x)))),
                    mhc_mad(p3, fx.y, mhc_mad(c33, f3.y, mhc_mad(c23, f2.y, mhc_mad(c13, f1.y, c03 * f0.y))))));
                bo0[k] = t0;
                bo1[k] = t1;
                bo2[k] = t2;
                bo3[k] = t3;
                float2 g0 = __bfloat1622float2(t0);
                float2 g1 = __bfloat1622float2(t1);
                float2 g2 = __bfloat1622float2(t2);
                float2 g3 = __bfloat1622float2(t3);
                n0x = g0.x; n0y = g0.y;
                n1x = g1.x; n1y = g1.y;
                n2x = g2.x; n2y = g2.y;
                n3x = g3.x; n3y = g3.y;
            } else {
                n0x = f0.x; n0y = f0.y;
                n1x = f1.x; n1y = f1.y;
                n2x = f2.x; n2y = f2.y;
                n3x = f3.x; n3y = f3.y;
            }

            res_sq += n0x * n0x + n0y * n0y + n1x * n1x + n1y * n1y
                    + n2x * n2x + n2y * n2y + n3x * n3x + n3y * n3y;

            __nv_bfloat162 col_bf16;
            if constexpr (HAS_PRE_MIX) {
                col_bf16 = __float22bfloat162_rn(make_float2(
                    mhc_mad(q3, n3x, mhc_mad(q2, n2x, mhc_mad(q1, n1x, q0 * n0x))),
                    mhc_mad(q3, n3y, mhc_mad(q2, n2y, mhc_mad(q1, n1y, q0 * n0y)))));
            } else {
                col_bf16 = DO_POST ? bo0[k] : b0[k];
            }
            boc[k] = col_bf16;
            if constexpr (HAS_NORM) {
                float2 fc = __bfloat1622float2(col_bf16);
                col_sq += fc.x * fc.x + fc.y * fc.y;
            }
        }

        if constexpr (DO_POST) {
            r0_out[vi] = o0;
            r1_out[vi] = o1;
            r2_out[vi] = o2;
            r3_out[vi] = o3;
        }
        if constexpr (HAS_NORM) {
            s_col_v[vi] = oc;
        } else {
            li_out[vi] = oc;
        }
    }

    // Reduce both statistics across warps with a single block barrier.
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    res_sq = warp_reduce_sum(res_sq);
    if constexpr (HAS_NORM) col_sq = warp_reduce_sum(col_sq);
    if (!lane) {
        s_warp_a[warp] = res_sq;
        if constexpr (HAS_NORM) s_warp_b[warp] = col_sq;
    }
    __syncthreads();
    if (!warp) {
        float sum = warp_reduce_sum(lane < 8 ? s_warp_a[lane] : 0.f);
        if (!lane) inv_rms_ptr[t] = rsqrtf(sum / (float)(4 * H) + rms_eps);
    }
    if constexpr (HAS_NORM) {
        float total_col_sq = warp_reduce_sum(lane < 8 ? s_warp_b[lane] : 0.f);
        float inv_col = rsqrtf(total_col_sq / (float)H + norm_eps);
        const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w_ptr);
        for (int vi = threadIdx.x; vi < vec_n; vi += 256) {
            uint4 vc = s_col_v[vi];
            uint4 vw = nw_v[vi];
            const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vc);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw);
            uint4 vo;
            __nv_bfloat162* bvo = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fc = __bfloat1622float2(bc[k]);
                float2 fw = __bfloat1622float2(bw[k]);
                bvo[k] = __float22bfloat162_rn(make_float2(
                    fc.x * inv_col * fw.x,
                    fc.y * inv_col * fw.y));
            }
            li_out[vi] = vo;
        }
    }
}

// Low-latency split-K GEMM for small/medium decode batches (M <= 192):
// computes mixes[M, 24] = res_flat[M, K_flat] (bf16) @ fn[24, K_flat]^T (fp32).
// Grid: (num_splits, num_m_tiles), block = 256 threads (8 warps).
// Each warp computes 3 output rows (8 * 3 = 24 outputs) for up to BM=8 tokens,
// reading fn once per m-tile and keeping it hot in L2 across splits.
// Also serves the non-K16 fallback in the fused API.
template <int BM>
__device__ __forceinline__ void mhc_mix_splitk_tile(
    const __nv_bfloat16* __restrict__ res_flat,  // [M, K_flat]
    const float* __restrict__ fn_ptr,            // [24, K_flat]
    float* __restrict__ partial_ptr,             // [num_splits, M, 24]
    int M,
    int K_flat,
    int num_splits,
    int split_id,
    int m_base,
    int m_cnt) {
    int wid = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;  // 0..31

    // Partition K_flat (multiple of 4) across num_splits in chunks of 4 floats (float4)
    int k_vec = K_flat >> 2;
    int chunk = (k_vec + num_splits - 1) / num_splits;
    int k0 = split_id * chunk;
    int k1 = min(k_vec, k0 + chunk);

    // 3 output channels per warp -> 8 warps * 3 = 24 channels
    int o0 = wid * 3;
    int o1 = o0 + 1;
    int o2 = o0 + 2;

    float acc0[BM], acc1[BM], acc2[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
        acc2[m] = 0.0f;
    }

    const float4* fn0 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o0 * K_flat);
    const float4* fn1 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o1 * K_flat);
    const float4* fn2 = reinterpret_cast<const float4*>(fn_ptr + (size_t)o2 * K_flat);
    const uint2* res_v = reinterpret_cast<const uint2*>(res_flat);  // 4 bf16 = 8 bytes

    for (int kv = k0 + lane; kv < k1; kv += 32) {
        float4 w0 = fn0[kv];
        float4 w1 = fn1[kv];
        float4 w2 = fn2[kv];

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
                uint2 rv = res_v[(size_t)(m_base + m) * k_vec + kv];
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 a = __bfloat1622float2(bp[0]);
                float2 b = __bfloat1622float2(bp[1]);
                acc0[m] += a.x * w0.x + a.y * w0.y + b.x * w0.z + b.y * w0.w;
                acc1[m] += a.x * w1.x + a.y * w1.y + b.x * w1.z + b.y * w1.w;
                acc2[m] += a.x * w2.x + a.y * w2.y + b.x * w2.z + b.y * w2.w;
            }
        }
    }

    float* out_base = partial_ptr + ((size_t)split_id * M + m_base) * 24;
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = warp_reduce_sum(acc1[m]);
            float s2 = warp_reduce_sum(acc2[m]);
            if (lane == 0) {
                out_base[m * 24 + o0] = s0;
                out_base[m * 24 + o1] = s1;
                out_base[m * 24 + o2] = s2;
            }
        }
    }
}

// 8 warps x 3 output channels: requires exactly 256 threads.
template <int BM>
__global__ void __launch_bounds__(256) mhc_mix_gemm_splitk_kernel(
    const __nv_bfloat16* __restrict__ res_flat,  // [M, K_flat]
    const float* __restrict__ fn_ptr,            // [24, K_flat]
    float* __restrict__ partial_ptr,             // [num_splits, M, 24]
    int M,
    int K_flat,
    int num_splits) {
    int m_base = blockIdx.y * BM;
    int m_cnt = min(BM, M - m_base);
    if (m_cnt <= 0) return;
    mhc_mix_splitk_tile<BM>(res_flat, fn_ptr, partial_ptr, M, K_flat, num_splits,
                            blockIdx.x, m_base, m_cnt);
}

// Per-token sigmoid pre/post mix + 4x4 Sinkhorn-Knopp on register-resident
// mixes.  mval holds the 24 raw mix sums (pre[4], post[4], comb[16]).
// Shared by every Sinkhorn entry point.  TREE=false keeps the sequential
// 4-term sums of the original kernel (bit-exact path); TREE=true sums
// (a+b)+(c+d) to shorten the serial 20-iteration dependency chain.
template <bool TREE = false>
__device__ __forceinline__ float mhc_sum4(float a, float b, float c, float d) {
    if constexpr (TREE) return (a + b) + (c + d);
    else return a + b + c + d;
}

template <bool TREE = false>
__device__ __forceinline__ void mhc_sinkhorn_token(
    const float (&mval)[24],
    float inv_rms,
    float sc0,
    float sc1,
    float sc2,
    const float* __restrict__ hc_base,  // [24]
    float* __restrict__ po,             // [4]
    float* __restrict__ qout,           // [4]
    float* __restrict__ co,             // [16]
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v_pre = mval[i] * inv_rms * sc0 + hc_base[i];
        po[i] = 1.0f / (1.0f + expf(-v_pre)) + hc_pre_eps;
        float v_post = mval[4 + i] * inv_rms * sc1 + hc_base[4 + i];
        qout[i] = (1.0f / (1.0f + expf(-v_post))) * hc_post_alpha;
    }

    float C[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float row_max = -1e38f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = mval[8 + i * 4 + j] * inv_rms * sc2 + hc_base[8 + i * 4 + j];
            C[i][j] = v;
            row_max = fmaxf(row_max, v);
        }
        float rsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = expf(C[i][j] - row_max);
            rsum += C[i][j];
        }
        float inv_r = 1.0f / rsum;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = C[i][j] * inv_r + hc_sinkhorn_eps;
        }
    }

    // First column normalization
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float csum = mhc_sum4<TREE>(C[0][j], C[1][j], C[2][j], C[3][j]) + hc_sinkhorn_eps;
        float inv_c = 1.0f / csum;
#pragma unroll
        for (int i = 0; i < 4; ++i) C[i][j] *= inv_c;
    }

    for (int it = 1; it < sinkhorn_iters; ++it) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float rsum = mhc_sum4<TREE>(C[i][0], C[i][1], C[i][2], C[i][3]) + hc_sinkhorn_eps;
            float inv_r = 1.0f / rsum;
#pragma unroll
            for (int j = 0; j < 4; ++j) C[i][j] *= inv_r;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float csum = mhc_sum4<TREE>(C[0][j], C[1][j], C[2][j], C[3][j]) + hc_sinkhorn_eps;
            float inv_c = 1.0f / csum;
#pragma unroll
            for (int i = 0; i < 4; ++i) C[i][j] *= inv_c;
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            co[i * 4 + j] = C[i][j];
        }
    }
}

// Register-resident Sinkhorn-Knopp (20 iterations) + sigmoid pre/post mix.
// If num_splits > 1, sums partial[0..num_splits-1, t, 0..23] in registers first.
__global__ void mhc_sinkhorn_24_kernel(
    const float* __restrict__ mixes_or_partial,  // [num_splits, M, 24] or [M, 24]
    const float* __restrict__ inv_rms_ptr,       // [M]
    const float* __restrict__ hc_scale,          // [3]
    const float* __restrict__ hc_base,           // [24]
    float* __restrict__ pre_out,                 // [M, 4]
    float* __restrict__ post_out,                // [M, 4] (viewable as [M, 4, 1])
    float* __restrict__ comb_out,                // [M, 4, 4]
    int M,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M) return;

    float inv_rms = inv_rms_ptr[t];
    float sc0 = hc_scale[0];
    float sc1 = hc_scale[1];
    float sc2 = hc_scale[2];

    float mval[24];
#pragma unroll
    for (int c = 0; c < 24; ++c) mval[c] = 0.0f;

    for (int s = 0; s < num_splits; ++s) {
        const float* mp = mixes_or_partial + ((size_t)s * M + t) * 24;
#pragma unroll
        for (int c = 0; c < 24; ++c) mval[c] += mp[c];
    }

    mhc_sinkhorn_token(mval, inv_rms, sc0, sc1, sc2, hc_base,
                       pre_out + (size_t)t * 4, post_out + (size_t)t * 4, comb_out + (size_t)t * 16,
                       hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
}

// ---------------------------------------------------------------------------
// Cross-CTA ticket helpers
// ---------------------------------------------------------------------------
constexpr int kMixMaxTiles = 64;

// Ticket pattern (as in CUTLASS semaphores): every thread's global writes are
// ordered before __syncthreads(); one thread then publishes them with a
// gpu-scope release (cumulative over the barrier) and, being acq_rel, also
// acquires everything published by earlier arrivals.  Consumers read
// cross-CTA data with L1-bypassing loads after a __syncthreads().
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

// Each warp consumes K16 at a time. Four adjacent lanes read eight
// consecutive FP32 weights per channel. Pack to BF16 in registers, keeping
// the original weight ABI and FP32 accumulators without a conversion cache.
struct MixFragment {
    float acc[3][4];

    template<class Coefficient>
    __device__ __forceinline__ void step(const __nv_bfloat16* x, int stride, int rows,
                                         const Coefficient* fn, int K) {
        const int lane = threadIdx.x % 32, r = lane / 4, k = 2 * (lane % 4);
        auto row = [&](int t) {
            return reinterpret_cast<const unsigned*>(x + size_t(min(t, rows - 1)) * stride + k);
        };
        uint4 a = make_uint4(row(r)[0], row(r + 8)[0], row(r)[4], row(r + 8)[4]);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const auto* src = fn + size_t(8 * j + r) * K + k;
            uint2 packed;
            if constexpr (sizeof(Coefficient) == 2) {
                const auto* b = reinterpret_cast<const unsigned*>(src);
                packed = make_uint2(b[0], b[4]);
            } else {
                const auto* b = reinterpret_cast<const float2*>(src);
                auto pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
                pairs[0] = __float22bfloat162_rn(b[0]);
                pairs[1] = __float22bfloat162_rn(b[4]);
            }
            hdlab::bf16_tc::detail::mma(acc[j], a, packed.x, packed.y);
        }
    }

    __device__ __forceinline__ void store(float* partial, int rows, int pitch) {
        __shared__ float2 red[8][3][2][32];
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                red[warp][j][h][lane] = make_float2(acc[j][2*h], acc[j][2*h+1]);
        __syncthreads();
        const int t = lane / 4 + (warp % 2) * 8;
        if (warp < 6 && t < rows) {
            float2 v = {};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                float2 p = red[w][warp / 2][warp % 2][lane];
                v.x += p.x;
                v.y += p.y;
            }
            float* dst = partial + t * pitch + (warp / 2) * 8 + (lane % 4) * 2;
            dst[0] = v.x;
            dst[1] = v.y;
        }
    }
};

template<class Coefficient>
__global__ void __launch_bounds__(256) mhc_mix_tc_partial(
    const __nv_bfloat16* res, const Coefficient* fn, float* ws, int M, int K) {
    const int base = blockIdx.y * 16, rows = min(M - base, 16);
    MixFragment mix{};
    for (int k = (blockIdx.x * 8 + threadIdx.x / 32) * 16; k < K; k += gridDim.x * 128)
        mix.step(res + size_t(base) * K + k, K, rows, fn + k, K);
    mix.store(ws + (size_t(blockIdx.x) * M + base) * 24, rows, 24);
}

constexpr int kSmallMaxM = 16;
constexpr int kSmallHC = 64;
constexpr int kSmallWs = 26;  // 24 mix + sq + csq

__device__ __forceinline__ void cp_async_ca16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}

bool fast_mhc() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_DSV41_FAST_MHC");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

namespace legacy {
// Fused split-K mix GEMM + split reduction + Sinkhorn.  Every CTA writes its
// split partial exactly as mhc_mix_gemm_splitk_kernel does; the last CTA to
// arrive for a token tile then sums the partials in split order 0..S-1 (the
// order mhc_sinkhorn_24_kernel uses) and runs the Sinkhorn for that tile, so
// the outputs are bit-identical to the two-launch path.
template <int BM>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__global__ void __launch_bounds__(256, 1) mhc_mix_gemm_sinkhorn_kernel(
#else
__global__ void __launch_bounds__(256) mhc_mix_gemm_sinkhorn_kernel(
#endif
    const __nv_bfloat16* __restrict__ res_flat,  // [M, K_flat]
    const float* __restrict__ fn_ptr,            // [24, K_flat]
    float* __restrict__ partial_ptr,             // [num_splits, M, 24]
    const float* __restrict__ inv_rms_ptr,       // [M]
    const float* __restrict__ hc_scale,          // [3]
    const float* __restrict__ hc_base,           // [24]
    float* __restrict__ pre_out,                 // [M, 4]
    float* __restrict__ post_out,                // [M, 4]
    float* __restrict__ comb_out,                // [M, 16]
    int M,
    int K_flat,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    __shared__ float s_mix[BM][24];
    __shared__ float s_hc[28];  // hc_scale[3] | pad | hc_base[24], prefetched off the tail
    __shared__ int s_last;
    const int m_base = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m_base);  // grid is exact: m_cnt >= 1
    if (threadIdx.x < 28)
        s_hc[threadIdx.x] = (threadIdx.x < 3) ? hc_scale[threadIdx.x]
                                              : ((threadIdx.x >= 4) ? hc_base[threadIdx.x - 4] : 0.0f);

    mhc_mix_splitk_tile<BM>(res_flat, fn_ptr, partial_ptr, M, K_flat, num_splits,
                            blockIdx.x, m_base, m_cnt);

    // Publish this split's partials, then take a ticket for the token tile.
    __syncthreads();
    if (threadIdx.x == 0) {
        // The tile owns its output. Its first pre value is scratch until
        // the final arrival, which overwrites it after the block barrier.
        auto* ticket = reinterpret_cast<int*>(pre_out + size_t(m_base) * 4);
        s_last = atom_add_acq_rel_gpu(ticket, 1) == num_splits - 1;
    }
    __syncthreads();
    if (!s_last) return;

    for (int i = threadIdx.x; i < m_cnt * 24; i += blockDim.x) {
        const int m = i / 24;
        const int c = i - m * 24;
        const float* mp = partial_ptr + (size_t)(m_base + m) * 24 + c;
        const size_t stride = (size_t)M * 24;
        // Same summation order as mhc_sinkhorn_24_kernel (0 + p0 + p1 + ...);
        // loads are batched so a batch costs one L2 round trip.
        float v = 0.0f;
        int s = 0;
        for (; s + 16 <= num_splits; s += 16) {
            float b[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = __ldcg(mp + (size_t)(s + k) * stride);
#pragma unroll
            for (int k = 0; k < 16; ++k) v += b[k];
        }
        for (; s < num_splits; ++s) v += __ldcg(mp + (size_t)s * stride);
        s_mix[m][c] = v;
    }
    __syncthreads();

    if (threadIdx.x < m_cnt) {
        const int t = m_base + threadIdx.x;
        float mval[24];
#pragma unroll
        for (int c = 0; c < 24; ++c) mval[c] = s_mix[threadIdx.x][c];
        mhc_sinkhorn_token(mval, inv_rms_ptr[t], s_hc[0], s_hc[1], s_hc[2], s_hc + 4,
                           pre_out + (size_t)t * 4, post_out + (size_t)t * 4, comb_out + (size_t)t * 16,
                           hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    }
}

// ---------------------------------------------------------------------------
// Small-M (M <= 16) single-launch mHC sublayer boundary.
//
// Phase 1 (every CTA owns 64 hidden positions; the CTA's residual / x slice
// for all tokens is staged into SMEM with one cp.async round trip):
//   1a. one warp per token, lane = hidden pair:
//         n_j = bf16(c3j*r3 + c2j*r2 + c1j*r1 + p_j*x + c0j*r0)   (post mapping)
//         col = bf16(q3*n3 + q2*n2 + q1*n1 + q0*n0)               (delayed pre mix)
//         sq  = sum n_j^2,  csq = sum col^2
//       writes res_out, the un-normalized col (into layer_in), sq/csq, and
//       the post-mapped residual n (fp32) into SMEM.
//   1b. mix_o = sum_{j,h} n_j[h] * fn[o, j*H + h]: warp w owns a 32-wide k
//       slice, lane o < 24 owns output o
//       with its fn slice in registers, so no cross-lane reduction is needed;
//       the 8 warp partials are summed in fixed order.
// Partials go to ws[g][t][0..25] (24 mix, sq, csq).
//
// Only the final arrival continues. It reduces fixed-order stripes, runs
// the optional Sinkhorn, and normalizes the collapsed input.
// ---------------------------------------------------------------------------
constexpr int kSmallRedParts = 8;
constexpr int kSmallMaxCols = 64;  // columns reduced per shared-memory batch

// Sum of src[g * gstride] over g = part, part + 8, ... < G (one of 8
// interleaved stripes): loads are issued 16 at a time (one L2 round trip),
// then added in fixed order; out-of-range slots add +0.  The caller sums the
// 8 stripes in order 0..7, so every reduction of the same column is
// bit-identical wherever it runs (inline tail or deferred Sinkhorn kernel).
__device__ __forceinline__ float small_stripe_sum(const float* src, size_t gstride, int G, int part) {
    float v = 0.0f;
    for (int g0 = part; g0 < G; g0 += 16 * kSmallRedParts) {
        float b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int gk = g0 + k * kSmallRedParts;
            b[k] = (gk < G) ? __ldcg(src + (size_t)gk * gstride) : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) v += b[k];
    }
    return v;
}

// WITH_SK=true : the tail also reduces mix/sq and runs the Sinkhorn (inline).
// WITH_SK=false: the tail only reduces csq and normalizes; pre/post/comb come
//                from mhc_small_m_sinkhorn_kernel, which the caller may run
//                on a side stream off the critical path.
template <bool DO_POST, bool WITH_SK>
__global__ void __launch_bounds__(256) mhc_small_m_fused_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, H] (unused if !DO_POST)
    const __nv_bfloat16* __restrict__ res_ptr,   // [M, 4, H]
    const float* __restrict__ post_ptr,          // [M, 4] (unused if !DO_POST)
    const float* __restrict__ comb_ptr,          // [M, 16] (unused if !DO_POST)
    const float* __restrict__ pre_ptr,           // [M, 4]  delayed pre mix
    const float* __restrict__ fn_ptr,            // [24, 4H]
    const float* __restrict__ hc_scale,          // [3]
    const float* __restrict__ hc_base,           // [24]
    const __nv_bfloat16* __restrict__ norm_w,    // [H]
    __nv_bfloat16* __restrict__ res_out_ptr,     // [M, 4, H] (unused if !DO_POST)
    __nv_bfloat16* layer_in_ptr,                 // [M, H] col scratch, normalized in place
    float* __restrict__ post_out,                // [M, 4]
    float* __restrict__ comb_out,                // [M, 16]
    float* __restrict__ pre_out,                 // [M, 4]
    float* __restrict__ inv_rms_out,             // [M] or nullptr
    float* ws,                                   // [G, M, 26] partials + [M, 26] reduced
    int* __restrict__ tickets,                   // workspace-owned arrival count
    int M,
    int H,
    float rms_eps,
    float norm_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    // s_in (phase 1a input) and s_mixp (phase 1b output) are never live together.
    union __align__(16) Phase1Smem {
        __nv_bfloat16 in[kSmallMaxM][5][kSmallHC];   // r0..r3, x
        float mixp[8][kSmallMaxM][24];               // per-warp mix partials
    };
    __shared__ Phase1Smem s_p1;
    __shared__ __align__(16) float s_n[kSmallMaxM][4 * kSmallHC];  // post-mapped residual (fp32 of bf16)
    __shared__ float s_coef[kSmallMaxM][24];   // p0..3 | c00..c33 | q0..3
    __shared__ float s_part[kSmallMaxCols][kSmallRedParts];
    __shared__ float s_red[kSmallMaxM][kSmallWs];
    __shared__ float s_inv_col[kSmallMaxM];
    __shared__ float s_hc[28];                 // hc_scale[3] | pad | hc_base[24]
    __shared__ int s_ticket;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int G = gridDim.x;
    const int g = blockIdx.x;
    const int hb = g * kSmallHC;
    if (tid < 28) s_hc[tid] = (tid < 3) ? hc_scale[tid] : ((tid >= 4) ? hc_base[tid - 4] : 0.0f);
    const size_t K4 = (size_t)4 * H;

    // Stage residual (and x) rows for all tokens: 16B per cp.async.
    {
        constexpr int kRows = DO_POST ? 5 : 4;
        const int n_chunks = M * kRows * (kSmallHC / 8);
        for (int i = tid; i < n_chunks; i += blockDim.x) {
            const int t = i / (kRows * 8);
            const int rem = i - t * (kRows * 8);
            const int r = rem >> 3;
            const int ch = rem & 7;
            const __nv_bfloat16* src = (r < 4) ? res_ptr + ((size_t)t * 4 + r) * H + hb + ch * 8
                                               : x_ptr + (size_t)t * H + hb + ch * 8;
            cp_async_ca16(&s_p1.in[t][r][ch * 8], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int i = tid; i < M * 24; i += blockDim.x) {
        const int t = i / 24;
        const int c = i - t * 24;
        float v;
        if (c < 4) v = DO_POST ? post_ptr[t * 4 + c] : 0.0f;
        else if (c < 20) v = DO_POST ? comb_ptr[t * 16 + (c - 4)] : 0.0f;
        else v = pre_ptr[t * 4 + (c - 20)];
        s_coef[t][c] = v;
    }

    // Mix-GEMM mapping: warp w owns the 32-wide k slice (stream j = w/2,
    // hidden hb + (w&1)*32 ..+31); lane o < 24 owns output o and keeps its
    // fn slice in registers (issued now, overlapping the staging round trip).
    const int kj = wid >> 1;
    const int kh = (wid & 1) * 32;
    float4 f[8];
    if (lane < 24) {
        const float4* fp = reinterpret_cast<const float4*>(fn_ptr + (size_t)lane * K4 + (size_t)kj * H + hb + kh);
#pragma unroll
        for (int q = 0; q < 8; ++q) f[q] = __ldg(fp + q);
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();

    // ---- 1a. post mapping / collapse / sums: one warp per token, lane = h pair
    for (int t = wid; t < M; t += 8) {
        const int h0 = hb + 2 * lane;
        float2 n[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            n[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_p1.in[t][j][2 * lane]));
        }
        const float* cf = s_coef[t];
        if constexpr (DO_POST) {
            const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_p1.in[t][4][2 * lane]));
            const float2 r[4] = {n[0], n[1], n[2], n[3]};
            __nv_bfloat16* ot = res_out_ptr + (size_t)t * K4 + h0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // comb[i, j] = cf[4 + 4i + j]; output stream j sums over input stream i.
                const float pj = cf[j];
                const float c0 = cf[4 + j], c1 = cf[8 + j], c2 = cf[12 + j], c3 = cf[16 + j];
                const float vx = __fmaf_rn(c3, r[3].x, __fmaf_rn(c2, r[2].x, __fmaf_rn(c1, r[1].x,
                                 __fmaf_rn(pj, xv.x, __fmul_rn(c0, r[0].x)))));
                const float vy = __fmaf_rn(c3, r[3].y, __fmaf_rn(c2, r[2].y, __fmaf_rn(c1, r[1].y,
                                 __fmaf_rn(pj, xv.y, __fmul_rn(c0, r[0].y)))));
                const __nv_bfloat162 nb = __float22bfloat162_rn(make_float2(vx, vy));
                *reinterpret_cast<__nv_bfloat162*>(ot + (size_t)j * H) = nb;
                n[j] = __bfloat1622float2(nb);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) *reinterpret_cast<float2*>(&s_n[t][j * kSmallHC + 2 * lane]) = n[j];

        const float q0 = cf[20], q1 = cf[21], q2 = cf[22], q3 = cf[23];
        const __nv_bfloat162 cb = __float22bfloat162_rn(make_float2(
            __fmaf_rn(q3, n[3].x, __fmaf_rn(q2, n[2].x, __fmaf_rn(q1, n[1].x, __fmul_rn(q0, n[0].x)))),
            __fmaf_rn(q3, n[3].y, __fmaf_rn(q2, n[2].y, __fmaf_rn(q1, n[1].y, __fmul_rn(q0, n[0].y))))));
        *reinterpret_cast<__nv_bfloat162*>(layer_in_ptr + (size_t)t * H + h0) = cb;
        const float2 cfv = __bfloat1622float2(cb);
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sq += n[j].x * n[j].x + n[j].y * n[j].y;
        float csq = cfv.x * cfv.x + cfv.y * cfv.y;
        sq = warp_reduce_sum(sq);
        csq = warp_reduce_sum(csq);
        if (lane == 0) {
            float* wt = ws + ((size_t)g * M + t) * kSmallWs;
            wt[24] = sq;
            wt[25] = csq;
        }
    }
    __syncthreads();  // s_n complete; s_p1.in is dead from here on

    // ---- 1b. mix partials: lane o, warp k slice, no cross-lane reduction ----
    if (lane < 24) {
        for (int t = 0; t < M; ++t) {
            const float4* nv = reinterpret_cast<const float4*>(&s_n[t][kj * kSmallHC + kh]);
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 v = nv[q];  // broadcast
                acc = __fmaf_rn(f[q].x, v.x, acc);
                acc = __fmaf_rn(f[q].y, v.y, acc);
                acc = __fmaf_rn(f[q].z, v.z, acc);
                acc = __fmaf_rn(f[q].w, v.w, acc);
            }
            s_p1.mixp[wid][t][lane] = acc;
        }
    }
    __syncthreads();
    for (int i = tid; i < M * 24; i += blockDim.x) {
        const int t = i / 24;
        const int o = i - t * 24;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += s_p1.mixp[w][t][o];
        ws[((size_t)g * M + t) * kSmallWs + o] = v;
    }

    // ---- a. arrival ----------------------------------------------------------
    __syncthreads();
    if (tid == 0) s_ticket = atom_add_acq_rel_gpu(&tickets[0], 1);
    __syncthreads();
    if (s_ticket != G - 1) return;

    const size_t gstride = (size_t)M * kSmallWs;
    if constexpr (!WITH_SK) {
        // ---- b'. deferred Sinkhorn: only csq per token is needed --
        for (int i = tid; i < M * kSmallRedParts; i += blockDim.x) {
            const int t = i / kSmallRedParts;
            const int part = i - t * kSmallRedParts;
            s_part[t][part] = small_stripe_sum(ws + (size_t)t * kSmallWs + (kSmallWs - 1), gstride, G, part);
        }
        __syncthreads();
        if (tid < M) {
            float v = 0.0f;
#pragma unroll
            for (int part = 0; part < kSmallRedParts; ++part) v += s_part[tid][part];
            s_inv_col[tid] = rsqrtf(v / (float)H + norm_eps);
        }
        __syncthreads();
    } else {
        const int ncols = M * kSmallWs;
        for (int base = 0; base < ncols; base += kSmallMaxCols) {
            const int count = min(kSmallMaxCols, ncols - base);
            for (int i = tid; i < count * kSmallRedParts; i += blockDim.x) {
                const int col = i / kSmallRedParts;
                const int part = i % kSmallRedParts;
                s_part[col][part] = small_stripe_sum(ws + base + col, gstride, G, part);
            }
            __syncthreads();
            for (int col = tid; col < count; col += blockDim.x) {
                float v = 0.0f;
#pragma unroll
                for (int part = 0; part < kSmallRedParts; ++part) v += s_part[col][part];
                s_red[(base + col) / kSmallWs][(base + col) % kSmallWs] = v;
            }
            __syncthreads();
        }
        if (tid < M) s_inv_col[tid] = rsqrtf(s_red[tid][kSmallWs - 1] / (float)H + norm_eps);
        __syncthreads();

        // ---- d. Sinkhorn (warp 0) || collapse RMSNorm (everyone else) ----
        if (wid == 0) {
            if (lane < M) {
                const int t = lane;
                const float inv_rms = rsqrtf(s_red[t][24] / (float)(4 * H) + rms_eps);
                if (inv_rms_out) inv_rms_out[t] = inv_rms;
                float mval[24];
#pragma unroll
                for (int c = 0; c < 24; ++c) mval[c] = s_red[t][c];
                mhc_sinkhorn_token<true>(mval, inv_rms, s_hc[0], s_hc[1], s_hc[2], s_hc + 4,
                                         pre_out + (size_t)t * 4, post_out + (size_t)t * 4, comb_out + (size_t)t * 16,
                                         hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
            }
            return;
        }
    }  // WITH_SK
    const int vec_h = H >> 3;
    const int total = M * vec_h;
    const int worker = WITH_SK ? tid - 32 : tid;
    const int nworkers = WITH_SK ? (int)blockDim.x - 32 : (int)blockDim.x;
    uint4* li_v = reinterpret_cast<uint4*>(layer_in_ptr);
    const uint4* nw_v = reinterpret_cast<const uint4*>(norm_w);
    constexpr int kBatch = 4;  // loads of a batch are in flight together
    for (int v0 = worker; v0 < total; v0 += kBatch * nworkers) {
        uint4 vc[kBatch], vw[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int v = v0 + b * nworkers;
            if (v < total) {
                vc[b] = __ldcg(li_v + v);
                vw[b] = __ldg(nw_v + (v % vec_h));
            }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int v = v0 + b * nworkers;
            if (v < total) {
                const float inv_col = s_inv_col[v / vec_h];
                const __nv_bfloat162* bc = reinterpret_cast<const __nv_bfloat162*>(&vc[b]);
                const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&vw[b]);
                uint4 vo;
                __nv_bfloat162* bvo = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 fc = __bfloat1622float2(bc[k]);
                    float2 fw = __bfloat1622float2(bw[k]);
                    bvo[k] = __float22bfloat162_rn(make_float2(fc.x * inv_col * fw.x, fc.y * inv_col * fw.y));
                }
                li_v[v] = vo;
            }
        }
    }
}

// Deferred Sinkhorn for the small-M chain: one CTA per token reduces the 24
// mix columns and sq over the G partial rows of a finished
// mhc_small_m_fused_kernel<*, false> workspace (same stripes and order as the
// inline tail, so results are bit-identical to WITH_SK=true) and runs the
// Sinkhorn.  Needs no tickets, so it can run on any stream.
__global__ void __launch_bounds__(256) mhc_small_m_sinkhorn_kernel(
    const float* __restrict__ ws,      // [G, M, 26]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float* __restrict__ pre_out,
    float* __restrict__ inv_rms_out,   // nullable
    int M,
    int H,
    int G,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    __shared__ float s_part[25][kSmallRedParts];
    __shared__ float s_mv[25];
    __shared__ float s_hc[28];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < 28) s_hc[tid] = (tid < 3) ? hc_scale[tid] : ((tid >= 4) ? hc_base[tid - 4] : 0.0f);
    if (tid < 25 * kSmallRedParts) {
        const int c = tid / kSmallRedParts;
        const int part = tid - c * kSmallRedParts;
        s_part[c][part] = small_stripe_sum(ws + (size_t)t * kSmallWs + c, (size_t)M * kSmallWs, G, part);
    }
    __syncthreads();
    if (tid < 25) {
        float v = 0.0f;
#pragma unroll
        for (int part = 0; part < kSmallRedParts; ++part) v += s_part[tid][part];
        s_mv[tid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        const float inv_rms = rsqrtf(s_mv[24] / (float)(4 * H) + rms_eps);
        if (inv_rms_out) inv_rms_out[t] = inv_rms;
        float mval[24];
#pragma unroll
        for (int c = 0; c < 24; ++c) mval[c] = s_mv[c];
        mhc_sinkhorn_token<true>(mval, inv_rms, s_hc[0], s_hc[1], s_hc[2], s_hc + 4,
                                 pre_out + (size_t)t * 4, post_out + (size_t)t * 4, comb_out + (size_t)t * 16,
                                 hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    }
}
}  // namespace legacy

template <bool DO_POST, int HC>
__global__ void __launch_bounds__(256) mhc_small_m_fused_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [M, H] (unused if !DO_POST)
    const __nv_bfloat16* __restrict__ res_ptr,   // [M, 4, H]
    const float* __restrict__ post_ptr,          // [M, 4] (unused if !DO_POST)
    const float* __restrict__ comb_ptr,          // [M, 16] (unused if !DO_POST)
    const float* __restrict__ pre_ptr,           // [M, 4]  delayed pre mix
    const float* __restrict__ fn_ptr,            // [24, 4H]
    __nv_bfloat16* __restrict__ res_out_ptr,     // [M, 4, H] (unused if !DO_POST)
    __nv_bfloat16* layer_in_ptr,                 // [M, H] col scratch, normalized in place
    float* ws, int M, int H) {
    __shared__ __align__(16) __nv_bfloat16 input[kSmallMaxM][5][HC];
    __shared__ float s_coef[kSmallMaxM][24];
    const int tid = threadIdx.x, lane = tid % 32, wid = tid / 32;
    const int g = blockIdx.x, hb = g * HC;
    const size_t K4 = (size_t)4 * H;

    // Stage residual (and x) rows for all tokens: 16B per cp.async.
    {
        constexpr int kRows = DO_POST ? 5 : 4;
        const int n_chunks = M * kRows * (HC / 8);
        for (int i = tid; i < n_chunks; i += blockDim.x) {
            constexpr int chunks = HC / 8;
            const int t = i / (kRows * chunks);
            const int rem = i - t * (kRows * chunks);
            const int r = rem / chunks;
            const int ch = rem % chunks;
            const __nv_bfloat16* src = (r < 4) ? res_ptr + ((size_t)t * 4 + r) * H + hb + ch * 8
                                               : x_ptr + (size_t)t * H + hb + ch * 8;
            cp_async_ca16(&input[t][r][ch * 8], src);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int i = tid; i < M * 24; i += blockDim.x) {
        const int t = i / 24;
        const int c = i - t * 24;
        float v;
        if (c < 4) v = DO_POST ? post_ptr[t * 4 + c] : 0.0f;
        else if (c < 20) v = DO_POST ? comb_ptr[t * 16 + (c - 4)] : 0.0f;
        else v = pre_ptr[t * 4 + (c - 20)];
        s_coef[t][c] = v;
    }

    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();

    // ---- 1a. post mapping / collapse / sums: one warp per token, lane = h pair
    for (int t = wid; t < M; t += 8) {
        if (lane >= HC / 2) continue;
        const int h0 = hb + 2 * lane;
        float2 n[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            n[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&input[t][j][2 * lane]));
        }
        const float* cf = s_coef[t];
        if constexpr (DO_POST) {
            const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&input[t][4][2 * lane]));
            const float2 r[4] = {n[0], n[1], n[2], n[3]};
            __nv_bfloat16* ot = res_out_ptr + (size_t)t * K4 + h0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // comb[i, j] = cf[4 + 4i + j]; output stream j sums over input stream i.
                const float pj = cf[j];
                const float c0 = cf[4 + j], c1 = cf[8 + j], c2 = cf[12 + j], c3 = cf[16 + j];
                const float vx = __fmaf_rn(c3, r[3].x, __fmaf_rn(c2, r[2].x, __fmaf_rn(c1, r[1].x,
                                 __fmaf_rn(pj, xv.x, __fmul_rn(c0, r[0].x)))));
                const float vy = __fmaf_rn(c3, r[3].y, __fmaf_rn(c2, r[2].y, __fmaf_rn(c1, r[1].y,
                                 __fmaf_rn(pj, xv.y, __fmul_rn(c0, r[0].y)))));
                const __nv_bfloat162 nb = __float22bfloat162_rn(make_float2(vx, vy));
                *reinterpret_cast<__nv_bfloat162*>(ot + (size_t)j * H) = nb;
                *reinterpret_cast<__nv_bfloat162*>(&input[t][j][2 * lane]) = nb;
                n[j] = __bfloat1622float2(nb);
            }
        }
        const float q0 = cf[20], q1 = cf[21], q2 = cf[22], q3 = cf[23];
        const __nv_bfloat162 cb = __float22bfloat162_rn(make_float2(
            __fmaf_rn(q3, n[3].x, __fmaf_rn(q2, n[2].x, __fmaf_rn(q1, n[1].x, __fmul_rn(q0, n[0].x)))),
            __fmaf_rn(q3, n[3].y, __fmaf_rn(q2, n[2].y, __fmaf_rn(q1, n[1].y, __fmul_rn(q0, n[0].y))))));
        *reinterpret_cast<__nv_bfloat162*>(layer_in_ptr + (size_t)t * H + h0) = cb;
        const float2 cfv = __bfloat1622float2(cb);
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sq += n[j].x * n[j].x + n[j].y * n[j].y;
        float csq = cfv.x * cfv.x + cfv.y * cfv.y;
        constexpr unsigned active = HC == 64 ? 0xffffffffu : 0xffffu;
#pragma unroll
        for (int d = HC / 4; d; d >>= 1) {
            sq += __shfl_xor_sync(active, sq, d);
            csq += __shfl_xor_sync(active, csq, d);
        }
        if (lane == 0) {
            float* wt = ws + ((size_t)g * M + t) * kSmallWs;
            wt[24] = sq;
            wt[25] = csq;
        }
    }
    __syncthreads();
    MixFragment mix{};
    const int j = wid / 2, kh = (wid % 2) * (HC / 2);
#pragma unroll
    for (int i = 0; i < HC / 2; i += 16)
        mix.step(&input[0][j][kh + i], 5 * HC, M,
                 fn_ptr + size_t(j) * H + hb + kh + i, 4 * H);
    mix.store(ws + size_t(g) * M * kSmallWs, M, kSmallWs);
}

using hdlab::epilogue::sinkhorn_warp;

// One token uses just the first MMA row. Partition the 24 coefficients
// into three independent planes while preserving MixFragment's K order.
// The last CTA reduces the same eight warp subtotals as mhc_finish and
// runs the existing register Sinkhorn, without another launch.
__global__ void mhc_mix_one(const __nv_bfloat16* x, const __nv_bfloat16* fn, int k,
        float* ws, unsigned* ticket, const float* inv, const float* scale, const float* base,
        float* pre, float* post, float* comb, float pre_eps, float eps, float alpha, int iters) {
    const unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
    const unsigned col=8*blockIdx.y, splits=gridDim.x;
    float acc[4]{};
    for (int off=(blockIdx.x*8+warp)*16; off<k; off+=splits*128) {
        const auto* a=reinterpret_cast<const unsigned*>(x+off+2*(lane%4));
        const auto* b=reinterpret_cast<const unsigned*>(fn+(col+lane/4)*k+off+2*(lane%4));
        const uint4 av=make_uint4(a[0],a[0],a[4],a[4]);
        hdlab::bf16_tc::detail::mma(acc,av,b[0],b[4]);
    }
    __shared__ float part[8][24];
    if (lane<4) {
        part[warp][lane*2]=acc[0];
        part[warp][lane*2+1]=acc[1];
    }
    __syncthreads();
    if (threadIdx.x<8) {
        float sum=0;
#pragma unroll
        for (unsigned w=0; w<8; ++w) sum+=part[w][lane];
        ws[24*blockIdx.x+col+lane]=sum;
    }
    __syncthreads();
    __shared__ unsigned last;
    if (!threadIdx.x) {
        cuda::atomic_ref<unsigned,cuda::thread_scope_device> count(*ticket);
        last=count.fetch_add(1,cuda::memory_order_acq_rel)==splits*gridDim.y-1;
        if (last) count.store(0,cuda::memory_order_release);
    }
    __syncthreads();
    if (!last) return;
    if (lane<24) {
        float sum=0;
        for (unsigned s=warp; s<splits; s+=8) sum+=ws[24*s+lane];
        part[warp][lane]=sum;
    }
    __syncthreads();
    if (warp) return;
    if (lane<24) {
        float sum=0;
#pragma unroll
        for (unsigned w=0; w<8; ++w) sum+=part[w][lane];
        part[0][lane]=sum;
    }
    __syncwarp();
    sinkhorn_warp(part[0],*inv,scale,base,pre,post,comb,pre_eps,eps,alpha,iters);
}

// Stream ordering publishes all partials. Warp zero handles the matrix
// while the other warps normalize this token. The deferred-only launch
// ignores column 25, which is undefined for the split-norm API.
template <bool SMALL, bool NORM, bool SK>
__global__ void __launch_bounds__(256) mhc_finish(
    const float* ws, int M, int H, int splits, const float* inv_in,
    const float* scale, const float* base, float* pre, float* post, float* comb, float* inv_out,
    __nv_bfloat16* layer, const __nv_bfloat16* norm, float rms_eps, float norm_eps,
    float pre_eps, float eps, float alpha, int iters) {
    constexpr int pitch = SMALL ? kSmallWs : 24;
    __shared__ float part[8][32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    float sum = 0.f;
    if (lane < pitch && (SK || lane == 25) && (NORM || lane != 25)) {
        const float* src = ws + (size_t(t) * pitch + lane);
        const size_t stride = size_t(M) * pitch;
#pragma unroll 8
        for (int g = warp; g < splits; g += 8) sum += src[g * stride];
    }
    part[warp][lane] = sum;
    __syncthreads();
    if (!warp) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += part[w][lane];
        part[0][lane] = v;
    }
    __syncthreads();
    if (SK && !warp) {
        float inv = SMALL ? rsqrtf(part[0][24] / (4.f * H) + rms_eps) : inv_in[t];
        if (!lane && inv_out) inv_out[t] = inv;
        sinkhorn_warp(part[0], inv, scale, base, pre + t*4, post + t*4, comb + t*16,
                      pre_eps, eps, alpha, iters);
        return;
    }
    if constexpr (NORM) {
        float inv = rsqrtf(part[0][25] / H + norm_eps);
        auto values = reinterpret_cast<uint4*>(layer + size_t(t) * H);
        auto weights = reinterpret_cast<const uint4*>(norm);
        for (int i = tid - (SK ? 32 : 0); i < H / 8; i += SK ? 224 : 256) {
            uint4 v = values[i], w = weights[i];
            auto x = reinterpret_cast<__nv_bfloat16*>(&v);
            auto y = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = __float2bfloat16_rn(float(x[k]) * inv * float(y[k]));
            values[i] = v;
        }
    }
}

__global__ void fp32_to_bf16_vec4_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n_elems) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + idx);
        uint2 out;
        __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&out);
        bp[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
        bp[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2*>(dst + idx) = out;
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
}

}  // namespace

extern "C" {

// No device-global buffers. Warm the only per-device state before capture.
int hdlab_mhc_init(int dev) {
    return hdlab::dsv41::device_sms(dev) > 0 ? 0 : -1;
}

int hdlab_mhc_fused_init(int dev) {
    return hdlab_mhc_init(dev);
}

// FP32 output tensor-core GEMM using caller scratch or in-register conversion.
int hdlab_mhc_mix_gemm_tc(
    const void* res_flat,     // [M, K_flat] row-major bf16
    const void* fn_fp32,      // [24, K_flat] row-major fp32
    void* fn_bf16_scratch,    // [24, K_flat] row-major bf16 (shared 1 MiB scratch)
    void* mixes_fp32_out,     // [M, 24] row-major fp32
    int M,
    int K_flat,
    void* stream_ptr) {
    if (M <= 0 || K_flat <= 0 || (K_flat & 3) != 0) return -1;
    // The fp32 -> bf16 conversion of fn reads float4 and writes 8-byte groups (scratch may be null).
    if (!res_flat || !fn_fp32 || !mixes_fp32_out ||
        (reinterpret_cast<uintptr_t>(fn_fp32) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(fn_bf16_scratch) & 7) != 0)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto fn_bf16 = static_cast<__nv_bfloat16*>(fn_bf16_scratch);
    if (!fn_bf16) {
        if (K_flat % 16 || (uintptr_t(res_flat) & 3) || M > 65535 * 16) return -1;
        mhc_mix_tc_partial<<<dim3(1, (M + 15) / 16), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(res_flat), static_cast<const float*>(fn_fp32),
            static_cast<float*>(mixes_fp32_out), M, K_flat);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
    }
    const size_t numel = size_t{24} * K_flat;
    fp32_to_bf16_vec4_kernel<<<(numel + 1023) / 1024, 256, 0, stream>>>(
        static_cast<const float*>(fn_fp32), fn_bf16, numel);
    if (cudaGetLastError() != cudaSuccess) return -2;
    return hdlab::bf16_tc::launch_gemm(stream, hdlab::dsv41::runtime_group_min_sm(), fn_bf16,
        static_cast<const __nv_bfloat16*>(res_flat), M, 24, K_flat,
        static_cast<float*>(mixes_fp32_out)) ? 0 : -4;
}

int residual_collapse_f32(const float* values, __nv_bfloat16* h, const float* post,
                          const float* comb, const float* pre, const __nv_bfloat16* norm,
                          __nv_bfloat16* x, float* inv, int m, cudaStream_t stream) {
    constexpr int H = 5120;
    mhc_post_collapse_rmsnorm_kernel<true, true, true, float>
        <<<m, 256, H * sizeof(__nv_bfloat16), stream>>>(
            values, h, post, comb, pre, norm, h, x, inv, m, H, 1e-20f, 1e-20f);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int hdlab_mhc_post_collapse_rmsnorm(
    const void* x_ptr,
    const void* res_ptr,
    const void* post_ptr,
    const void* comb_ptr,
    const void* pre_ptr,
    const void* norm_w_ptr,
    void* res_out_ptr,
    void* layer_in_ptr,
    void* inv_rms_ptr,
    int M,
    int H,
    int do_post,
    int has_pre_mix,
    int has_norm,
    float rms_eps,
    float norm_eps,
    void* stream_ptr) {
    if (M <= 0 || H <= 0 || (H & 7) != 0) return -1;
    // uint4 (16 B) rows: res, layer_in, plus x / res_out (do_post) and norm_w (has_norm).
    // fp32 scalars: inv_rms, plus post / comb (do_post) and pre (has_pre_mix). Unused inputs may be null.
    if (!res_ptr || !layer_in_ptr || !inv_rms_ptr ||
        (do_post && (!x_ptr || !post_ptr || !comb_ptr || !res_out_ptr)) ||
        (has_pre_mix && !pre_ptr) || (has_norm && !norm_w_ptr))
        return -1;
    const uintptr_t a16 = reinterpret_cast<uintptr_t>(res_ptr) | reinterpret_cast<uintptr_t>(layer_in_ptr) |
                          (do_post ? (reinterpret_cast<uintptr_t>(x_ptr) |
                                      reinterpret_cast<uintptr_t>(res_out_ptr)) : 0u) |
                          (has_norm ? reinterpret_cast<uintptr_t>(norm_w_ptr) : 0u);
    const uintptr_t a4 = reinterpret_cast<uintptr_t>(inv_rms_ptr) |
                         (do_post ? (reinterpret_cast<uintptr_t>(post_ptr) |
                                     reinterpret_cast<uintptr_t>(comb_ptr)) : 0u) |
                         (has_pre_mix ? reinterpret_cast<uintptr_t>(pre_ptr) : 0u);
    if ((a16 & 15) != 0 || (a4 & 3) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    size_t smem = has_norm ? ((size_t)H * sizeof(__nv_bfloat16)) : 0;

    auto launch = [&](auto dp, auto hp, auto hn) {
        mhc_post_collapse_rmsnorm_kernel<dp.value, hp.value, hn.value>
            <<<M, 256, smem, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_ptr),
                reinterpret_cast<const __nv_bfloat16*>(res_ptr),
                reinterpret_cast<const float*>(post_ptr),
                reinterpret_cast<const float*>(comb_ptr),
                reinterpret_cast<const float*>(pre_ptr),
                reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
                reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
                reinterpret_cast<float*>(inv_rms_ptr),
                M, H, rms_eps, norm_eps);
    };

    if (do_post) {
        if (has_pre_mix && has_norm)
            launch(std::true_type{}, std::true_type{}, std::true_type{});
        else if (has_pre_mix && !has_norm)
            launch(std::true_type{}, std::true_type{}, std::false_type{});
        else if (!has_pre_mix && has_norm)
            launch(std::true_type{}, std::false_type{}, std::true_type{});
        else
            launch(std::true_type{}, std::false_type{}, std::false_type{});
    } else {
        if (has_pre_mix && has_norm)
            launch(std::false_type{}, std::true_type{}, std::true_type{});
        else if (has_pre_mix && !has_norm)
            launch(std::false_type{}, std::true_type{}, std::false_type{});
        else if (!has_pre_mix && has_norm)
            launch(std::false_type{}, std::false_type{}, std::true_type{});
        else
            launch(std::false_type{}, std::false_type{}, std::false_type{});
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_mhc_mix_gemm_splitk(
    const void* res_flat,
    const void* fn_ptr,
    void* partial_ptr,
    int M,
    int K_flat,
    int num_splits,
    void* stream_ptr) {
    if (M <= 0 || K_flat <= 0 || (K_flat & 3) != 0 || num_splits <= 0) return -1;
    // res_flat is read as uint2 (4 x bf16), fn as float4; one CTA row per 8 tokens (grid.y <= 65535).
    if (!res_flat || !fn_ptr || !partial_ptr || M > 8 * 65535 ||
        (reinterpret_cast<uintptr_t>(res_flat) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(fn_ptr) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(partial_ptr) & 3) != 0)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (M <= 8) {
        dim3 grid(num_splits, (M + 7) / 8);
        mhc_mix_gemm_splitk_kernel<8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_flat),
            reinterpret_cast<const float*>(fn_ptr),
            reinterpret_cast<float*>(partial_ptr),
            M, K_flat, num_splits);
    } else {
        dim3 grid(num_splits, (M + 7) / 8);
        mhc_mix_gemm_splitk_kernel<8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_flat),
            reinterpret_cast<const float*>(fn_ptr),
            reinterpret_cast<float*>(partial_ptr),
            M, K_flat, num_splits);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int hdlab_mhc_sinkhorn_24(
    const void* mixes_or_partial,
    const void* inv_rms_ptr,
    const void* hc_scale,
    const void* hc_base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int M,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    void* stream_ptr) {
    if (M <= 0 || num_splits <= 0) return -1;
    if (!mixes_or_partial || !inv_rms_ptr || !hc_scale || !hc_base || !pre_out || !post_out || !comb_out ||
        ((reinterpret_cast<uintptr_t>(mixes_or_partial) | reinterpret_cast<uintptr_t>(inv_rms_ptr) |
          reinterpret_cast<uintptr_t>(hc_scale) | reinterpret_cast<uintptr_t>(hc_base) |
          reinterpret_cast<uintptr_t>(pre_out) | reinterpret_cast<uintptr_t>(post_out) |
          reinterpret_cast<uintptr_t>(comb_out)) & 3) != 0)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    mhc_sinkhorn_24_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(mixes_or_partial),
        reinterpret_cast<const float*>(inv_rms_ptr),
        reinterpret_cast<const float*>(hc_scale),
        reinterpret_cast<const float*>(hc_base),
        reinterpret_cast<float*>(pre_out),
        reinterpret_cast<float*>(post_out),
        reinterpret_cast<float*>(comb_out),
        M, num_splits, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Reduce partials and compute the gates and Sinkhorn in the same tail.
// partial_ws: [num_splits, M, 24] fp32 scratch (contents undefined on return).
// Returns 0, -1 (bad arguments), or -2 (CUDA error).
int hdlab_mhc_mix_decode_one(const void* x, const void* fn, int k, void* ws, unsigned* ticket,
        const float* inv, const float* scale, const float* base, float* pre, float* post, float* comb,
        unsigned splits, float pre_eps, float eps, float alpha, int iters, void* stream) {
    if (!ticket || !splits || k<=0 || k%16) return -1;
    mhc_mix_one<<<dim3(splits,3),256,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(x),static_cast<const __nv_bfloat16*>(fn),k,
        static_cast<float*>(ws),ticket,inv,scale,base,pre,post,comb,pre_eps,eps,alpha,iters);
    return cudaGetLastError()==cudaSuccess ? 0 : -2;
}

int hdlab_mhc_mix_gemm_sinkhorn_fused(
    const void* res_flat, bool packed_fn,
    const void* fn_ptr,
    void* partial_ws,
    const void* inv_rms_ptr,
    const void* hc_scale,
    const void* hc_base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int M,
    int K_flat,
    int num_splits,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    void* stream_ptr) {
    if (M <= 0 || K_flat <= 0 || (K_flat & 3) != 0 || num_splits <= 0 || sinkhorn_iters < 1 ||
        M > 8 * kMixMaxTiles || !res_flat || !fn_ptr || !partial_ws || !inv_rms_ptr ||
        !hc_scale || !hc_base || !pre_out || !post_out || !comb_out)
        return -1;
    if (((reinterpret_cast<uintptr_t>(fn_ptr) & 15) | (reinterpret_cast<uintptr_t>(res_flat) & 7)) != 0)
        return -1;
    if (((reinterpret_cast<uintptr_t>(partial_ws) | reinterpret_cast<uintptr_t>(inv_rms_ptr) |
          reinterpret_cast<uintptr_t>(hc_scale) | reinterpret_cast<uintptr_t>(hc_base) |
          reinterpret_cast<uintptr_t>(pre_out) | reinterpret_cast<uintptr_t>(post_out) |
          reinterpret_cast<uintptr_t>(comb_out)) & 3) != 0)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (packed_fn && (!fast_mhc() || K_flat % 16)) return -1;
    if (!fast_mhc()) {
        // Reset per-tile tickets on every replay, without device-global state.
        if (cudaMemsetAsync(pre_out, 0, size_t(M) * 4 * sizeof(float), stream) != cudaSuccess) return -2;
        dim3 grid(num_splits, (M + 7) / 8);
        legacy::mhc_mix_gemm_sinkhorn_kernel<8><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_flat),
            reinterpret_cast<const float*>(fn_ptr),
            reinterpret_cast<float*>(partial_ws),
            reinterpret_cast<const float*>(inv_rms_ptr),
            reinterpret_cast<const float*>(hc_scale),
            reinterpret_cast<const float*>(hc_base),
            reinterpret_cast<float*>(pre_out),
            reinterpret_cast<float*>(post_out),
            reinterpret_cast<float*>(comb_out),
            M, K_flat, num_splits, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
    auto res = static_cast<const __nv_bfloat16*>(res_flat);
    auto fn = static_cast<const float*>(fn_ptr);
    auto ws = static_cast<float*>(partial_ws);
    if (K_flat % 16 == 0) {
        const int sm = hdlab::dsv41::runtime_group_min_sm();
        int tiles = (M + 15) / 16;
        // Bound traffic by the caller's scratch and avoid empty K slices.
        num_splits = hdlab::dsv41::mhc_tc_splits(M, K_flat, sm, num_splits);
        if (packed_fn)
            mhc_mix_tc_partial<<<dim3(num_splits, tiles), 256, 0, stream>>>(
                res, static_cast<const __nv_bfloat16*>(fn_ptr), ws, M, K_flat);
        else
            mhc_mix_tc_partial<<<dim3(num_splits, tiles), 256, 0, stream>>>(res, fn, ws, M, K_flat);
    } else {
        mhc_mix_gemm_splitk_kernel<8><<<dim3(num_splits, (M + 7) / 8), 256, 0, stream>>>(
            res, fn, ws, M, K_flat, num_splits);
    }
    if (cudaGetLastError() != cudaSuccess) return -2;
    mhc_finish<false, false, true><<<M, 256, 0, stream>>>(
        ws, M, 0, num_splits, static_cast<const float*>(inv_rms_ptr),
        static_cast<const float*>(hc_scale), static_cast<const float*>(hc_base),
        static_cast<float*>(pre_out), static_cast<float*>(post_out), static_cast<float*>(comb_out),
        nullptr, nullptr, nullptr, 0.f, 0.f, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Scratch bytes for hdlab_mhc_fused_small_m (0 if the shape is unsupported).
size_t hdlab_mhc_fused_small_m_workspace_bytes(int M, int H) {
    if (M <= 0 || M > kSmallMaxM || H <= 0 || H > INT32_MAX / 4 || (H % kSmallHC) != 0) return 0;
    return ((size_t)(H / kSmallHC) + 1) * (size_t)M * kSmallWs * sizeof(float);
}

// Stream-ordered small-M (1 <= M <= 16) mHC sublayer boundary. Semantics match
// dsv41_mhc_post_pre (post mapping, bf16 residual, delayed pre-mix collapse,
// RMSNorm, mix GEMM, sigmoid pre/post, Sinkhorn):
//   x [M,H] bf16 (ignored if !do_post), res [M,4,H] bf16, post [M,4] f32,
//   comb [M,16] f32 (comb[i*4+j]: input stream i -> output stream j),
//   pre_mix [M,4] f32, fn [24,4H] f32, hc_scale [3] f32, hc_base [24] f32,
//   norm_w [H] bf16.
// Outputs: res_out [M,4,H] bf16 (untouched if !do_post; the caller keeps
// res), layer_in [M,H] bf16, post_out [M,4], comb_out [M,16], pre_out [M,4]
// f32, inv_rms_out [M] f32 (nullable).
// flags bit 0 (HDLAB_MHC_SMALL_DEFER_SK): skip the Sinkhorn; post/comb/pre/
// inv_rms are then produced by hdlab_mhc_fused_small_m_sinkhorn on the same
// workspace (any stream ordered after this call; outputs may be null here).
// workspace >= hdlab_mhc_fused_small_m_workspace_bytes(M, H). res, x, fn,
// layer_in, norm_w and workspace must be 16B aligned.
// Returns 0, -1 (bad arguments), or -2 (CUDA error).
int hdlab_mhc_fused_small_m(
    const void* x_ptr,
    const void* res_ptr,
    const void* post_ptr,
    const void* comb_ptr,
    const void* pre_ptr,
    const void* fn_ptr,
    const void* hc_scale,
    const void* hc_base,
    const void* norm_w_ptr,
    void* res_out_ptr,
    void* layer_in_ptr,
    void* post_out,
    void* comb_out,
    void* pre_out,
    void* inv_rms_out,
    void* workspace,
    size_t workspace_bytes,
    int M,
    int H,
    int do_post,
    float rms_eps,
    float norm_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    int flags,
    void* stream_ptr) {
    const size_t need = hdlab_mhc_fused_small_m_workspace_bytes(M, H);
    const bool defer = (flags & 1) != 0;
    if (need == 0 || workspace_bytes < need || sinkhorn_iters < 1 || (flags & ~1) != 0 || !res_ptr ||
        !pre_ptr || !fn_ptr || !hc_scale || !hc_base || !norm_w_ptr || !layer_in_ptr || !workspace)
        return -1;
    if (!defer && (!post_out || !comb_out || !pre_out)) return -1;
    if (do_post && (!x_ptr || !post_ptr || !comb_ptr || !res_out_ptr)) return -1;
    const uintptr_t a16 = reinterpret_cast<uintptr_t>(res_ptr) | reinterpret_cast<uintptr_t>(fn_ptr) |
                          reinterpret_cast<uintptr_t>(do_post ? x_ptr : nullptr) |
                          reinterpret_cast<uintptr_t>(layer_in_ptr) |
                          reinterpret_cast<uintptr_t>(norm_w_ptr) | reinterpret_cast<uintptr_t>(workspace);
    // 4-byte accesses: bf16x2 res_out stores and every fp32 array (unused or deferred outputs may be null).
    const uintptr_t a4 = reinterpret_cast<uintptr_t>(do_post ? res_out_ptr : nullptr) |
                         reinterpret_cast<uintptr_t>(do_post ? post_ptr : nullptr) |
                         reinterpret_cast<uintptr_t>(do_post ? comb_ptr : nullptr) |
                         reinterpret_cast<uintptr_t>(pre_ptr) | reinterpret_cast<uintptr_t>(hc_scale) |
                         reinterpret_cast<uintptr_t>(hc_base) | reinterpret_cast<uintptr_t>(post_out) |
                         reinterpret_cast<uintptr_t>(comb_out) | reinterpret_cast<uintptr_t>(pre_out) |
                         reinterpret_cast<uintptr_t>(inv_rms_out);
    if ((a4 & 3) || (a16 & 15)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (!fast_mhc()) {
        const int grid = H / kSmallHC;
        auto* tickets = reinterpret_cast<int*>(static_cast<float*>(workspace) + (size_t)grid * M * kSmallWs);
        if (cudaMemsetAsync(tickets, 0, sizeof(*tickets), stream) != cudaSuccess) return -2;
        auto launch = [&](auto dp, auto sk) {
            legacy::mhc_small_m_fused_kernel<decltype(dp)::value, decltype(sk)::value><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_ptr),
                reinterpret_cast<const __nv_bfloat16*>(res_ptr),
                reinterpret_cast<const float*>(post_ptr),
                reinterpret_cast<const float*>(comb_ptr),
                reinterpret_cast<const float*>(pre_ptr),
                reinterpret_cast<const float*>(fn_ptr),
                reinterpret_cast<const float*>(hc_scale),
                reinterpret_cast<const float*>(hc_base),
                reinterpret_cast<const __nv_bfloat16*>(norm_w_ptr),
                reinterpret_cast<__nv_bfloat16*>(res_out_ptr),
                reinterpret_cast<__nv_bfloat16*>(layer_in_ptr),
                reinterpret_cast<float*>(post_out),
                reinterpret_cast<float*>(comb_out),
                reinterpret_cast<float*>(pre_out),
                reinterpret_cast<float*>(inv_rms_out),
                reinterpret_cast<float*>(workspace),
                tickets,
                M, H, rms_eps, norm_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha,
                sinkhorn_iters);
        };
        if (do_post) {
            if (defer) launch(std::true_type{}, std::false_type{});
            else launch(std::true_type{}, std::true_type{});
        } else {
            if (defer) launch(std::false_type{}, std::false_type{});
            else launch(std::false_type{}, std::true_type{});
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }

    int grid = H / kSmallHC;
    // The deferred API infers the pitch from H. Only the inline tail can
    // subdivide a tile, and only when the existing workspace has room.
    const bool narrow = !defer && grid < hdlab::dsv41::runtime_group_min_sm() &&
        workspace_bytes >= size_t(2 * grid) * M * kSmallWs * sizeof(float);
    if (narrow) grid *= 2;
    auto ws = static_cast<float*>(workspace);
    auto layer = static_cast<__nv_bfloat16*>(layer_in_ptr);
    auto launch = [&](auto dp, auto hc) {
        mhc_small_m_fused_kernel<decltype(dp)::value, decltype(hc)::value><<<grid, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_ptr), static_cast<const __nv_bfloat16*>(res_ptr),
            static_cast<const float*>(post_ptr), static_cast<const float*>(comb_ptr),
            static_cast<const float*>(pre_ptr), static_cast<const float*>(fn_ptr),
            static_cast<__nv_bfloat16*>(res_out_ptr), layer, ws, M, H);
    };
    auto dispatch = [&](auto hc) {
        if (do_post) launch(std::true_type{}, hc);
        else launch(std::false_type{}, hc);
    };
    if (narrow) dispatch(std::integral_constant<int, kSmallHC / 2>{});
    else dispatch(std::integral_constant<int, kSmallHC>{});
    if (cudaGetLastError() != cudaSuccess) return -2;
    auto finish = [&](auto sk) {
        mhc_finish<true, true, decltype(sk)::value><<<M, 256, 0, stream>>>(
            ws, M, H, grid, nullptr, static_cast<const float*>(hc_scale), static_cast<const float*>(hc_base),
            static_cast<float*>(pre_out), static_cast<float*>(post_out), static_cast<float*>(comb_out),
            static_cast<float*>(inv_rms_out), layer, static_cast<const __nv_bfloat16*>(norm_w_ptr),
            rms_eps, norm_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
    };
    if (defer) finish(std::false_type{});
    else finish(std::true_type{});
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Deferred half of hdlab_mhc_fused_small_m(..., flags=1): reduces the mix and
// sq partials of that call's workspace and writes post_out [M,4], comb_out
// [M,16], pre_out [M,4] (and inv_rms_out [M] if non-null). The inline API
// can use finer K partitions. No ticket state is needed, so this can run on a side
// stream that waits for the main call.  Returns 0, -1 or -2.
int hdlab_mhc_fused_small_m_sinkhorn(
    const void* workspace,
    const void* hc_scale,
    const void* hc_base,
    void* post_out,
    void* comb_out,
    void* pre_out,
    void* inv_rms_out,
    int M,
    int H,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    void* stream_ptr) {
    if (hdlab_mhc_fused_small_m_workspace_bytes(M, H) == 0 || sinkhorn_iters < 1 || !workspace ||
        !hc_scale || !hc_base || !post_out || !comb_out || !pre_out)
        return -1;
    if (((reinterpret_cast<uintptr_t>(workspace) | reinterpret_cast<uintptr_t>(hc_scale) |
          reinterpret_cast<uintptr_t>(hc_base) | reinterpret_cast<uintptr_t>(post_out) |
          reinterpret_cast<uintptr_t>(comb_out) | reinterpret_cast<uintptr_t>(pre_out) |
          reinterpret_cast<uintptr_t>(inv_rms_out)) & 3) != 0)
        return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (!fast_mhc()) {
        legacy::mhc_small_m_sinkhorn_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const float*>(workspace),
            reinterpret_cast<const float*>(hc_scale),
            reinterpret_cast<const float*>(hc_base),
            reinterpret_cast<float*>(post_out),
            reinterpret_cast<float*>(comb_out),
            reinterpret_cast<float*>(pre_out),
            reinterpret_cast<float*>(inv_rms_out),
            M, H, H / kSmallHC, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
    mhc_finish<true, false, true><<<M, 256, 0, stream>>>(
        static_cast<const float*>(workspace), M, H, H / kSmallHC, nullptr,
        static_cast<const float*>(hc_scale), static_cast<const float*>(hc_base),
        static_cast<float*>(pre_out), static_cast<float*>(post_out), static_cast<float*>(comb_out),
        static_cast<float*>(inv_rms_out), nullptr, nullptr, rms_eps, 0.f, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_alpha, sinkhorn_iters);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

}  // extern "C"

// Deferred small-M path. The RMSNorm and GEMM grids share one launch.
// Each RMSNorm group computes its own rounded post-map so it can finish
// as soon as its token's collapse is ready, independently of all GEMM CTAs.
namespace {
namespace small_m_split_norm {
using bf16 = __nv_bfloat16;
constexpr int hidden = 5120;
constexpr int splits = hidden / 64;
constexpr int norm_chunk = 256;
constexpr int norm_chunks = hidden / norm_chunk;

struct Args {
    const bf16 *x, *res;
    const float *post, *comb, *pre;
    const float* __restrict__ fn;
    const bf16 *norm_weight;
    bf16 *res_out, *layer_input;
    float *workspace;
    int *tickets;
};

__device__ __forceinline__ void post_map(const Args& a, int token, int h, float (&v)[4]) {
    float r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = float(a.res[(4 * token + j) * hidden + h]);
    const float x = float(a.x[token * hidden + h]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float* c = a.comb + 16 * token + j;
        float z = __fmul_rn(c[0], r[0]);
        z = fmaf(a.post[4 * token + j], x, z);
        z = fmaf(c[4], r[1], z);
        z = fmaf(c[8], r[2], z);
        v[j] = float(bf16(fmaf(c[12], r[3], z)));
    }
}

template<int M>
__device__ __forceinline__ void normalize(const Args& a, int token, int chunk, float norm_eps) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int h = chunk * norm_chunk + tid;
    float mapped[4];
    post_map(a, token, h, mapped);
    float col = __fmul_rn(a.pre[4 * token], mapped[0]);
#pragma unroll
    for (int j = 1; j < 4; ++j) col = fmaf(a.pre[4 * token + j], mapped[j], col);
    const bf16 rounded(col);
    bf16* output = a.layer_input + token * hidden;
    output[h] = rounded;

    // The stock boundary reserves an extra M*26 floats at the end.
    // The tail holds M*norm_chunks floats followed by M arrival tickets.
    // The deferred Sinkhorn consumes columns 0..24 of each split, never 25.
    float* partial = a.workspace + splits * M * 26 + token * norm_chunks;
    __shared__ float warps[8];
    const float square = float(rounded) * float(rounded);
    const float warp_sum = warp_reduce_sum(square);
    if (lane == 0) warps[warp] = warp_sum;
    __syncthreads();
    if (warp == 0) {
        const float sum = warp_reduce_sum(lane < 8 ? warps[lane] : 0.0f);
        if (lane == 0) partial[chunk] = sum;
    }
    __syncthreads();
    __shared__ int last;
    if (tid == 0) last = atom_add_acq_rel_gpu(a.tickets + token, 1) == norm_chunks - 1;
    __syncthreads();
    if (!last) return;

    __shared__ float inverse;
    if (warp == 0) {
        const float sum = warp_reduce_sum(lane < norm_chunks ? __ldcg(partial + lane) : 0.0f);
        if (lane == 0) {
            inverse = rsqrtf(sum / float(hidden) + norm_eps);
        }
    }
    __syncthreads();
    auto* values = reinterpret_cast<uint4*>(output);
    auto* weights = reinterpret_cast<const uint4*>(a.norm_weight);
    for (int i = tid; i < hidden / 8; i += blockDim.x) {
        uint4 value = __ldcg(values + i);
        const uint4 weight = __ldg(weights + i);
        auto* v = reinterpret_cast<bf16*>(&value);
        const auto* w = reinterpret_cast<const bf16*>(&weight);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = bf16(float(v[j]) * inverse * float(w[j]));
        values[i] = value;
    }
}

template<int M>
__global__ void __launch_bounds__(256) boundary(Args a, float norm_eps) {
    const int block = blockIdx.x;
    if (block < M * norm_chunks) {
        normalize<M>(a, block / norm_chunks, block % norm_chunks, norm_eps);
        return;
    }

    constexpr int rows = M == 1 ? 8 : 16;
    constexpr int row_tiles = (24 + rows - 1) / rows;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int tile = block - M * norm_chunks;
    const int split = tile % splits, row_tile = tile / splits % row_tiles;
    const int token0 = tile / (splits * row_tiles) * 4;
    if constexpr (M == 1) {
        const int out = row_tile * rows + warp;
        float weight[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                weight[k][j] = __ldg(a.fn + (4 * out + j) * hidden + split * 64 + k * 32 + lane);
        }
        float acc = 0.0f, sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int h = split * 64 + k * 32 + lane;
            float v[4];
            post_map(a, 0, h, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(v[j], weight[k][j], acc);
                if (out == 0) {
                    a.res_out[j * hidden + h] = bf16(v[j]);
                    sq = fmaf(v[j], v[j], sq);
                }
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) a.workspace[split * 26 + out] = acc;
        if (out == 0) {
            sq = warp_reduce_sum(sq);
            if (lane == 0) a.workspace[split * 26 + 24] = sq;
        }
    } else {
        // One warp per output, adjacent lanes read adjacent hidden elements.
        // Share the rounded residual across output rows and reuse fn across tokens.
        float weight[2][2][4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int out = row_tile * rows + warp + q * 8;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    weight[q][k][j] = out < 24
                        ? __ldg(a.fn + (4 * out + j) * hidden + split * 64 + k * 32 + lane) : 0.0f;
            }
        }
        __shared__ float mapped[4][4][64];
        __shared__ float square_sum[4][2];
        const int mt = tid / 64, h = split * 64 + tid % 64;
        const int token = token0 + mt;
        if (token < M) {
            float v[4], sq = 0.0f;
            post_map(a, token, h, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                mapped[mt][j][tid % 64] = v[j];
                if (row_tile == 0) {
                    a.res_out[(4 * token + j) * hidden + h] = bf16(v[j]);
                    sq = fmaf(v[j], v[j], sq);
                }
            }
            if (row_tile == 0) {
                sq = warp_reduce_sum(sq);
                if (lane == 0) square_sum[mt][warp % 2] = sq;
            }
        }
        __syncthreads();
        if (row_tile == 0 && tid < 4 && token0 + tid < M)
            a.workspace[(split * M + token0 + tid) * 26 + 24] = square_sum[tid][0] + square_sum[tid][1];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int out = row_tile * rows + warp + q * 8;
            if (out < 24) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (token0 + t < M) {
                        float acc = 0.0f;
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc = fmaf(mapped[t][j][k * 32 + lane], weight[q][k][j], acc);
                        }
                        acc = warp_reduce_sum(acc);
                        if (lane == 0) a.workspace[(split * M + token0 + t) * 26 + out] = acc;
                    }
                }
            }
        }
    }
}

template<int M> void enqueue(Args args, float norm_eps, cudaStream_t stream) {
    constexpr int output_tiles = M == 1 ? 3 : 2;
    constexpr int blocks = M * norm_chunks + splits * output_tiles * ((M + 3) / 4);
    boundary<M><<<blocks, 256, 0, stream>>>(args, norm_eps);
}
}  // namespace small_m_split_norm
}  // namespace

// Post-map + split norm for the deferred Sinkhorn. res and res_out are
// disjoint [M,4,H] bf16 buffers: other CTAs still read res during writeback.
// The caller owns the workspace, including arrival tickets.
// Only the boundary uses the device tickets; Sinkhorn may run on a side stream.
extern "C" int hdlab_mhc_small_m_split_norm(
    const void* x, const void* res, const void* post, const void* comb,
    const void* pre_mix, const void* fn, const void* norm_w,
    void* res_out, void* layer_in, void* workspace, size_t workspace_bytes,
    int M, int H, float norm_eps, void* stream_ptr) {
    if ((M < 1 || M > 8) || H != small_m_split_norm::hidden ||
        !x || !res || !post || !comb || !pre_mix || !fn || !norm_w || !res_out ||
        !layer_in || !workspace || workspace_bytes < hdlab_mhc_fused_small_m_workspace_bytes(M, H))
        return -1;
    const uintptr_t src = reinterpret_cast<uintptr_t>(res);
    const uintptr_t dst = reinterpret_cast<uintptr_t>(res_out);
    const size_t residual_bytes = size_t(M) * 4 * H * sizeof(__nv_bfloat16);
    if ((src < dst ? dst - src : src - dst) < residual_bytes) return -1;
    const uintptr_t a16 = reinterpret_cast<uintptr_t>(x) | src | reinterpret_cast<uintptr_t>(fn) |
                          reinterpret_cast<uintptr_t>(layer_in) | reinterpret_cast<uintptr_t>(norm_w) |
                          reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t a4 = dst | reinterpret_cast<uintptr_t>(post) |
                         reinterpret_cast<uintptr_t>(comb) | reinterpret_cast<uintptr_t>(pre_mix);
    if ((a16 & 15) || (a4 & 3)) return -1;

    static_assert(small_m_split_norm::norm_chunks + 1 <= kSmallWs);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* tickets = reinterpret_cast<int*>(static_cast<float*>(workspace) +
        M * (small_m_split_norm::splits * kSmallWs + small_m_split_norm::norm_chunks));
    if (cudaMemsetAsync(tickets, 0, M * sizeof(int), stream) != cudaSuccess) return -2;
    small_m_split_norm::Args args{
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(res),
        static_cast<const float*>(post), static_cast<const float*>(comb),
        static_cast<const float*>(pre_mix), static_cast<const float*>(fn),
        static_cast<const __nv_bfloat16*>(norm_w), static_cast<__nv_bfloat16*>(res_out),
        static_cast<__nv_bfloat16*>(layer_in), static_cast<float*>(workspace), tickets};
    switch (M) {
        case 1: small_m_split_norm::enqueue<1>(args, norm_eps, stream); break;
        case 2: small_m_split_norm::enqueue<2>(args, norm_eps, stream); break;
        case 3: small_m_split_norm::enqueue<3>(args, norm_eps, stream); break;
        case 4: small_m_split_norm::enqueue<4>(args, norm_eps, stream); break;
        case 5: small_m_split_norm::enqueue<5>(args, norm_eps, stream); break;
        case 6: small_m_split_norm::enqueue<6>(args, norm_eps, stream); break;
        case 7: small_m_split_norm::enqueue<7>(args, norm_eps, stream); break;
        case 8: small_m_split_norm::enqueue<8>(args, norm_eps, stream); break;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
