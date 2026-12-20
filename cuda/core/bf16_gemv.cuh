#pragma once

#include "core/sm80_common.hpp"
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <type_traits>
#endif

namespace hdlab {

// Prefer the most CTAs that fit in one wave, then the widest legal tile.
constexpr unsigned packed_decode_tile(unsigned n, unsigned rows, unsigned cols, unsigned sms) {
    if (!n || n > 32 || !rows || rows%8 || !cols || cols%32 || !sms) return 0;
    if (rows/8 <= sms) return 8;
    if (rows%16) return 8;
    if (rows/16 <= sms || rows%32) return 16;
    return 32;
}

constexpr bool packed_decode_split_k(unsigned n, unsigned rows, unsigned cols, unsigned sms) {
    return cols >= 1024 && rows/8 < sms && packed_decode_tile(n,rows,cols,sms) == 8;
}

// Shared model-portable multi-output BF16 GEMV & small-batch TC descriptor.
// Batches up to 4 BF16 projections sharing the same FP32 activation vector x
// (e.g., GDN in_proj_a+b, QSA k+v+index, DeepSeek MLA q_a+kv_a, GLM k+v, SwiGLU gate+up,
// and TP1..8 shards) into a single launch with zero extra VRAM or workspace at n<=2.
struct Bf16GemvSeg {
    const uint8_t* w{};
    float* y{};
    uint32_t rows{};
};

struct Bf16GemvBatch {
    static constexpr unsigned max_segs = 4;
    const float* x{};
    uint32_t cols{};
    uint32_t count{};
    uint32_t total_rows{};
    Bf16GemvSeg segs[max_segs]{};
};

#ifdef __CUDACC__
namespace bf16_gemv {

__device__ __forceinline__ float4 unpack4(unsigned lo, unsigned hi) {
    const float2 a = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(lo), uint16_t(lo >> 16)});
    const float2 b = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(hi), uint16_t(hi >> 16)});
    return {a.x, a.y, b.x, b.y};
}

__device__ __forceinline__ float fma4(float a, float4 w, float4 x) {
    a = __fmaf_rn(w.x, x.x, a);
    a = __fmaf_rn(w.y, x.y, a);
    a = __fmaf_rn(w.z, x.z, a);
    return __fmaf_rn(w.w, x.w, a);
}

__device__ __forceinline__ uint32_t pack_pair(float2 x) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x.x, x.y);
    return uint32_t(h.x) | (uint32_t(h.y) << 16);
}

__device__ __forceinline__ void copy16(void* dst, const void* src, unsigned bytes = 16u) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(unsigned(__cvta_generic_to_shared(addr))) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void resolve_seg(const Bf16GemvBatch& b, unsigned r,
                                            unsigned& seg, unsigned& lrow) {
    unsigned idx = 0u;
    bool done = false;
#pragma unroll
    for (unsigned i = 0u; i + 1u < Bf16GemvBatch::max_segs; ++i) {
        if (!done && i + 1u < b.count) {
            if (r < b.segs[i].rows) done = true;
            else { r -= b.segs[i].rows; idx = i + 1u; }
        }
    }
    seg = idx;
    lrow = r;
}

template<unsigned N>
__device__ __forceinline__ void dot_step(float (&sum)[N], const uint4* w, const float* x_base,
                                         unsigned cols, unsigned k) {
    const uint4 bits = __ldcs(w + k);
    const float4 a = unpack4(bits.x, bits.y);
    const float4 b = unpack4(bits.z, bits.w);
#pragma unroll
    for (unsigned t = 0u; t < N; ++t) {
        const auto* xp = reinterpret_cast<const float4*>(x_base + uint64_t(t) * cols) + 2u * k;
        sum[t] = fma4(fma4(sum[t], a, __ldg(xp)), b, __ldg(xp + 1u));
    }
}

// Short-K wide-M exact FP32 BF16 GEMV (n=1..2, e.g. 2560x640 shared_down).
// 16 threads (half-warp) per row, 4 rows per 64-thread CTA -> 0 SMEM, 0 barriers,
// 5.00 exact iterations at K=640, 5.00 exact CTAs/SM on 128-SM GPUs.
template<unsigned N>
__global__ __launch_bounds__(64, 16)
void bf16_gemv_halfwarp_kernel(const __grid_constant__ Bf16GemvBatch batch) {
    static_assert(N == 1u || N == 2u);
    const unsigned tid = threadIdx.x;
    const unsigned row = blockIdx.x * 4u + (tid >> 4);
    const bool valid = row < batch.total_rows;
    const unsigned safe_row = valid ? row : 0u;
    unsigned seg_idx = 0u, lrow = 0u;
    resolve_seg(batch, safe_row, seg_idx, lrow);
    const auto& seg = batch.segs[seg_idx];
    const unsigned cols = batch.cols, cols8 = cols >> 3;
    const auto* w = reinterpret_cast<const uint4*>(seg.w) + uint64_t(lrow) * cols8;
    float sum[N]{};
    if (valid) {
#pragma unroll 2
        for (unsigned k = tid & 15u; k < cols8; k += 16u)
            dot_step<N>(sum, w, batch.x, cols, k);
    }
#pragma unroll
    for (unsigned t = 0u; t < N; ++t) {
#pragma unroll
        for (unsigned off = 8u; off; off >>= 1)
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off, 16);
    }
    if (valid && (tid & 15u) == 0u) {
#pragma unroll
        for (unsigned t = 0u; t < N; ++t)
            seg.y[uint64_t(t) * seg.rows + lrow] = sum[t];
    }
}

// Long-K medium/wide-M exact FP32 BF16 GEMV (n=1..2, total_rows >= 768, e.g. fused k+v+index).
// 32 threads (1 warp) per row, 4 rows per 128-thread CTA -> 0 SMEM, 0 barriers,
// 10.0 exact full-warp iterations at K=2560 (zero idle lanes).
template<unsigned N>
__global__ __launch_bounds__(128, 8)
void bf16_gemv_warp1_kernel(const __grid_constant__ Bf16GemvBatch batch) {
    static_assert(N == 1u || N == 2u);
    const unsigned tid = threadIdx.x;
    const unsigned row = blockIdx.x * 4u + (tid >> 5);
    if (row >= batch.total_rows) return;
    unsigned seg_idx = 0u, lrow = 0u;
    resolve_seg(batch, row, seg_idx, lrow);
    const auto& seg = batch.segs[seg_idx];
    const unsigned cols = batch.cols, cols8 = cols >> 3;
    const auto* w = reinterpret_cast<const uint4*>(seg.w) + uint64_t(lrow) * cols8;
    float sum[N]{};
#pragma unroll 2
    for (unsigned k = tid & 31u; k < cols8; k += 32u)
        dot_step<N>(sum, w, batch.x, cols, k);
#pragma unroll
    for (unsigned t = 0u; t < N; ++t) {
#pragma unroll
        for (unsigned off = 16u; off; off >>= 1)
            sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
    }
    if ((tid & 31u) == 0u) {
#pragma unroll
        for (unsigned t = 0u; t < N; ++t)
            seg.y[uint64_t(t) * seg.rows + lrow] = sum[t];
    }
}

// Long-K narrow/medium-M exact FP32 BF16 GEMV (n=1..2, e.g. fused a+b 96x2560 or router 512x2560).
// 64 threads (2 warps) per row -> 5.0 exact iterations at K=2560 (0% idle lanes vs 75% idle
// on iter 2 of 8-warp kernel). RowsPerCta=2 gives 256 CTAs (exact 2.00/SM on 128 SMs) for 512 rows.
template<unsigned N, unsigned RowsPerCta>
__global__ __launch_bounds__(RowsPerCta * 64u, 8)
void bf16_gemv_warp2_kernel(const __grid_constant__ Bf16GemvBatch batch) {
    static_assert((N == 1u || N == 2u) && (RowsPerCta == 1u || RowsPerCta == 2u));
    __shared__ float part[RowsPerCta][N][2];
    const unsigned tid = threadIdx.x;
    const unsigned row_in_cta = RowsPerCta == 1u ? 0u : (tid >> 6);
    const unsigned tid_in_row = tid & 63u;
    const unsigned warp_in_row = tid_in_row >> 5;
    const unsigned lane = tid & 31u;
    const unsigned row = blockIdx.x * RowsPerCta + row_in_cta;
    const bool valid = row < batch.total_rows;
    unsigned seg_idx = 0u, lrow = 0u;
    if (valid) {
        resolve_seg(batch, row, seg_idx, lrow);
        const auto& seg = batch.segs[seg_idx];
        const unsigned cols = batch.cols, cols8 = cols >> 3;
        const auto* w = reinterpret_cast<const uint4*>(seg.w) + uint64_t(lrow) * cols8;
        float sum[N]{};
        // Unroll full stripes without assuming a particular hidden width.
#pragma unroll 5
        for (unsigned k = tid_in_row; k < cols8; k += 64u)
            dot_step<N>(sum, w, batch.x, cols, k);
#pragma unroll
        for (unsigned t = 0u; t < N; ++t) {
#pragma unroll
            for (unsigned off = 16u; off; off >>= 1)
                sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
            if (!lane) part[row_in_cta][t][warp_in_row] = sum[t];
        }
    }
    __syncthreads();
    if (valid && tid_in_row == 0u) {
        const auto& seg = batch.segs[seg_idx];
#pragma unroll
        for (unsigned t = 0u; t < N; ++t)
            seg.y[uint64_t(t) * seg.rows + lrow] = part[row_in_cta][t][0] + part[row_in_cta][t][1];
    }
}

// Multi-output wide-M BF16 Tensor Core kernel (n=3..32, total_rows > 640, seg rows % 8 == 0).
// 3-stage K128 cp.async.cg + ldmatrix.x2, zero Split-K, zero atomics, zero workspace.
// Fuses QSA k+v+index (1664x2560 -> 208 CTAs, 1 launch instead of 3 Split-K launches).
template<unsigned N_CAP>
__global__ __launch_bounds__(N_CAP == 32 ? 256 : 128, N_CAP == 32 ? 4 : 8)
void bf16_tc_m8_batch_kernel(const __grid_constant__ Bf16GemvBatch batch, unsigned count) {
    static_assert(N_CAP == 32 || N_CAP == 8u || N_CAP == 16u);
    // Two four-warp groups consume the same staged weights at T=32.
    // Keep activation and reduction indices local to each 16-token slice.
    constexpr unsigned groups = N_CAP == 32 ? 2 : 1;
    constexpr unsigned slice = N_CAP/groups;
    const unsigned group = groups == 2 ? threadIdx.x/128 : 0;
    __shared__ union {
        __align__(16) uint32_t w[3][8][64];
        float red[groups][4][slice][9];
    } sm;
    const unsigned tid = threadIdx.x%128, warp = tid >> 5, lane = tid & 31u;
    const unsigned g_id = lane >> 2, t4 = lane & 3u;
    unsigned seg_idx = 0u, row_base = 0u;
    resolve_seg(batch, blockIdx.x * 8u, seg_idx, row_base);
    const auto& seg = batch.segs[seg_idx];
    const unsigned rows = seg.rows, cols = batch.cols;
    const unsigned tok_base = blockIdx.y * N_CAP + group * slice;
    const unsigned tokens = tok_base < count ? min(count - tok_base, slice) : 0u;

    const unsigned r_cp = tid >> 4, c_cp = tid & 15u;
    const unsigned c_cp_swz = c_cp ^ r_cp;
    const unsigned cp_row = min(row_base + r_cp, rows - 1u);
    const uint8_t* w_row = seg.w + uint64_t(cp_row) * cols * 2u;

    const unsigned r_ld = lane & 7u, half_ld = (lane >> 3) & 1u;
    const unsigned c_ld0 = (warp * 4u + half_ld) ^ r_ld;
    const unsigned c_ld1 = (warp * 4u + 2u + half_ld) ^ r_ld;

    const float* x0 = g_id < tokens ? batch.x + uint64_t(tok_base + g_id) * cols : nullptr;
    [[maybe_unused]] const float* x1 = (slice == 16u && g_id + 8u < tokens)
        ? batch.x + uint64_t(tok_base + g_id + 8u) * cols : nullptr;

    float d[4]{};
    // The full 32-token hidden-width plane needs neither zero-fill nor
    // per-fragment masks. Keep the generic path for tails and other widths.
    auto accumulate = [&]<bool Full>() {
        auto stage = [&](unsigned slot, unsigned k) {
            const unsigned col = k + c_cp * 8u;
            const bool valid = Full || col < cols;
            if (group == 0)
                copy16(&sm.w[slot][r_cp][4u * c_cp_swz], w_row + uint64_t(valid ? col : 0u) * 2u, valid ? 16u : 0u);
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        const unsigned steps = (cols + 127u) >> 7;
        if (steps > 0u) stage(0u, 0u);
        if (steps > 1u) stage(1u, 128u);

        unsigned cur = 0u;
#pragma unroll 1
        for (unsigned step = 0u; step < steps; ++step) {
            if (step + 1u < steps)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            const unsigned k = step << 7;
            if (step + 2u < steps) stage(cur ? cur - 1u : 2u, k + 256u);

            // The staged tile is zero-filled past K. Load both K16 fragments
            // together, retaining the bounds check for the FP32 input.
            [[maybe_unused]] uint4 weights{};
            if constexpr (groups == 2) {
                const unsigned col = lane < 16u ? c_ld0 : c_ld1;
                const auto addr = __cvta_generic_to_shared(&sm.w[cur][r_ld][4u * col]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(weights.x), "=r"(weights.y), "=r"(weights.z), "=r"(weights.w)
                             : "r"(unsigned(addr)) : "memory");
            }
#pragma unroll
            for (unsigned sub = 0u; sub < 2u; ++sub) {
                const unsigned k_sub = k + warp * 32u + sub * 16u;
                if (Full || k_sub < cols) {
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (Full || x0) {
                        const auto* p0 = reinterpret_cast<const float2*>(x0 + k_sub);
                        a0 = pack_pair(p0[t4]);
                        a2 = pack_pair(p0[t4 + 4u]);
                    }
                    if constexpr (slice == 16u) {
                        if (Full || x1) {
                            const auto* p1 = reinterpret_cast<const float2*>(x1 + k_sub);
                            a1 = pack_pair(p1[t4]);
                            a3 = pack_pair(p1[t4 + 4u]);
                        }
                    }
                    uint32_t b0, b1;
                    if constexpr (groups == 2) {
                        b0 = sub ? weights.z : weights.x;
                        b1 = sub ? weights.w : weights.y;
                    } else {
                        const unsigned c_ld = sub == 0u ? c_ld0 : c_ld1;
                        ldmatrix_x2(b0, b1, &sm.w[cur][r_ld][4u * c_ld]);
                    }
                    mma_m16n8k16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
                }
            }
            cur = cur == 2u ? 0u : cur + 1u;
        }
    };
    if (groups == 2 && count == N_CAP && cols%128u == 0) accumulate.template operator()<true>();
    else accumulate.template operator()<false>();

    __syncthreads();
    auto& red = sm.red[group];
    red[warp][g_id][2u * t4] = d[0];
    red[warp][g_id][2u * t4 + 1u] = d[1];
    if constexpr (slice == 16u) {
        red[warp][g_id + 8u][2u * t4] = d[2];
        red[warp][g_id + 8u][2u * t4 + 1u] = d[3];
    }
    __syncthreads();

    if (tid < tokens * 8u) {
        const unsigned t = tid >> 3, m = tid & 7u;
        const unsigned row = row_base + m;
        if (row < rows) {
            const float v = red[0][t][m] + red[1][t][m] + red[2][t][m] + red[3][t][m];
            seg.y[uint64_t(tok_base + t) * rows + row] = v;
        }
    }
}

// Multi-output narrow-M BF16 Tensor Core Split-K kernel (n=3..32, seg rows % 16 == 0).
// Fuses GDN in_proj_a+b (96x2560 -> 6 tiles x S=20 = 120 CTAs, 1 launch instead of 2).
template<unsigned R_CAP>
__global__ __launch_bounds__(128, 4)
void bf16_tc_split_batch_kernel(const __grid_constant__ Bf16GemvBatch batch, unsigned count,
                                float* ws, unsigned* cnt) {
    static_assert(R_CAP == 16u || R_CAP == 8u || R_CAP == 4u);
    constexpr unsigned NP = R_CAP == 16u ? 2u : 1u;
    __shared__ float sm_red[4][16][R_CAP + 1];
    __shared__ __align__(16) uint32_t w[2][16][32];
    __shared__ unsigned s_last;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned g_id = lane >> 2, t4 = lane & 3u;
    const unsigned tile_m = blockIdx.x, split_id = blockIdx.y, S = gridDim.y;
    const unsigned tok_base = blockIdx.z * R_CAP;
    unsigned seg_idx = 0u, row_base = 0u;
    resolve_seg(batch, tile_m * 16u, seg_idx, row_base);
    const auto& seg = batch.segs[seg_idx];
    const unsigned rows = seg.rows, cols = batch.cols;
    const unsigned total_k64 = cols >> 6;
    const unsigned k_beg = (total_k64 * split_id / S) * 64u;
    const unsigned k_end = (total_k64 * (split_id + 1u) / S) * 64u;

    const float* xb[NP];
    float d_hi[NP][4]{};
#pragma unroll
    for (unsigned p = 0u; p < NP; ++p) {
        const unsigned tok = R_CAP == 4u ? (tok_base + (g_id & 3u)) : (tok_base + p * 8u + g_id);
        xb[p] = batch.x + uint64_t(tok < count ? tok : 0u) * cols;
    }

    auto stage = [&](unsigned k) {
        const unsigned r = tid >> 3, c = tid & 7u;
        const unsigned row = min(row_base + r, rows - 1u);
        copy16(&w[(k >> 6) & 1u][r][4u * (c ^ (r & 7u))],
               seg.w + 2u * (uint64_t(row) * cols + k + 8u * c));
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (k_beg < k_end) stage(k_beg);
    for (unsigned k = k_beg; k < k_end; k += 64u) {
        if (k + 64u < k_end) {
            stage(k + 64u);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const auto& a = w[(k >> 6) & 1u];
        // Four 8x8 matrices in MMA A order, undoing the copy swizzle.
        const unsigned r = lane & 15u;
        const unsigned c = (2u * warp + lane / 16u) ^ (r & 7u);
        const auto addr = __cvta_generic_to_shared(&a[r][4u * c]);
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(unsigned(addr)) : "memory");
#pragma unroll
        for (unsigned p = 0u; p < NP; ++p) {
            const auto* xp = reinterpret_cast<const float2*>(xb[p] + k + warp * 16u);
            auto& h = d_hi[p];
            mma_m16n8k16(h[0], h[1], h[2], h[3], a0, a1, a2, a3,
                         pack_pair(xp[t4]), pack_pair(xp[t4 + 4u]));
        }
        // Only a refill two iterations ahead can overwrite this bank.
        // A two-tile split never reuses either bank.
        if (k + 128u < k_end) __syncthreads();
    }

#pragma unroll
    for (unsigned p = 0u; p < NP; ++p) {
        auto& d = d_hi[p];
        if (R_CAP != 4u || t4 < 2u) {
            const unsigned t = p * 8u + 2u * t4;
            sm_red[warp][g_id][t] = d[0];
            sm_red[warp][g_id][t + 1u] = d[1];
            sm_red[warp][g_id + 8u][t] = d[2];
            sm_red[warp][g_id + 8u][t + 1u] = d[3];
        }
    }
    __syncthreads();

    constexpr unsigned tile_size = 16u * R_CAP;
    const unsigned tile_id = blockIdx.z * gridDim.x + tile_m;
    const uint64_t base = uint64_t(tile_id) * S * tile_size;
    for (unsigned idx = tid; idx < tile_size; idx += 128u) {
        const unsigned m = idx / R_CAP, t = idx % R_CAP;
        const float val = sm_red[0][m][t] + sm_red[1][m][t] + sm_red[2][m][t] + sm_red[3][m][t];
        if (S > 1u) ws[base + split_id * tile_size + idx] = val;
        else if (tok_base + t < count && row_base + m < rows)
            seg.y[uint64_t(tok_base + t) * rows + row_base + m] = val;
    }
    if (S == 1u) return;

    __threadfence();
    __syncthreads();
    if (!tid) s_last = atomicAdd(cnt + tile_id, 1u) == S - 1u;
    __syncthreads();
    if (!s_last) return;
    for (unsigned idx = tid; idx < tile_size; idx += 128u) {
        const unsigned m = row_base + idx / R_CAP, t = tok_base + idx % R_CAP;
        if (t < count && m < rows) {
            float sum = 0.f;
            for (unsigned sp = 0u; sp < S; ++sp)
                sum += __ldcg(ws + base + sp * tile_size + idx);
            seg.y[uint64_t(t) * rows + m] = sum;
        }
    }
    __syncthreads();
    if (!tid) cnt[tile_id] = 0u;
}

// X[n,cols] * W[rows,cols]^T. Each stripe covers the same output tile
// and advances by Stripes K tiles. Warps in a stripe share X.
template<unsigned M, unsigned N, bool FusedSwiglu, class OutT, unsigned Warps = 4>
__global__ __launch_bounds__(32*Warps,16/Warps) void bf16_packed_tc_decode_kernel(
        const uint4* x, const uint4* w, const uint4* up, OutT* out,
        unsigned n, unsigned rows, unsigned cols) {
    static_assert((M == 8 || M == 16 || M == 32) && (N == 16 || N == 32));
    static_assert(!FusedSwiglu || std::is_same_v<OutT,__nv_bfloat16>);
    static_assert(Warps == 4 || (Warps == 8 && M == 8 && !FusedSwiglu));
    constexpr unsigned Groups = M/8, Stripes = Warps/Groups, P = FusedSwiglu ? 2 : 1;
    struct Stage {
        uint4 a[Stripes][N][4];
        uint4 b[P][Warps][8][4];
    };
    union Storage {
        Stage stage[2];
        float partial[P][N/16][4][32*Warps];
    };
    static_assert(sizeof(Storage) <= 48*1024);
    __shared__ Storage sm;
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned stripe = warp/Groups, group = warp%Groups;
    const unsigned row = blockIdx.x*M + group*8, stride = cols/8;
    // XOR the vector index so each ldmatrix octet spans all banks.
    auto vec = [](unsigned r, unsigned v) { return v ^ ((r/2)%4); };
    auto load = [&](unsigned i) {
        auto& s = sm.stage[i%2];
        const unsigned k = (i*Stripes + stripe)*4;
        const bool valid = k < stride;
        #pragma unroll
        for (unsigned j = tid%(32*Groups); j < N*4; j += 32*Groups) {
            const unsigned t = j/4, v = j%4;
            const bool active = valid && t < n;
            copy16(&s.a[stripe][t][vec(t,v)], active ? x+t*stride+k+v : x, active ? 16 : 0);
        }
        const unsigned r = lane/4, v = lane%4;
        const size_t offset = size_t(row+r)*stride+k+v;
        copy16(&s.b[0][warp][r][vec(r,v)], valid ? w+offset : w, valid ? 16 : 0);
        if constexpr (FusedSwiglu)
            copy16(&s.b[1][warp][r][vec(r,v)], valid ? up+offset : up, valid ? 16 : 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[P][N/16][4] = {};
    const unsigned steps = (cols/32+Stripes-1)/Stripes;
    load(0);
    for (unsigned i = 0; i < steps; ++i) {
        if (i+1 < steps) {
            load(i+1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        auto& s = sm.stage[i%2];
        #pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            uint32_t b[P][2];
            #pragma unroll
            for (unsigned p = 0; p < P; ++p)
                ldmatrix_x2(b[p][0],b[p][1],&s.b[p][warp][lane%8][vec(lane%8,h*2+lane/8%2)]);
            #pragma unroll
            for (unsigned t = 0; t < N/16; ++t) {
                const unsigned r = t*16+lane%16;
                const auto* ptr = &s.a[stripe][r][vec(r,h*2+lane/16)];
                uint32_t a0,a1,a2,a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3)
                    : "r"(unsigned(__cvta_generic_to_shared(ptr))) : "memory");
                #pragma unroll
                for (unsigned p = 0; p < P; ++p) {
                    auto& d = acc[p][t];
                    mma_m16n8k16(d[0],d[1],d[2],d[3],a0,a1,a2,a3,b[p][0],b[p][1]);
                }
            }
        }
        // Before reusing a stage, all warps sharing its input must finish.
        if constexpr (Groups > 1) __syncthreads();
        else __syncwarp();
    }
    if constexpr (Stripes > 1) {
        __syncthreads();
        #pragma unroll
        for (unsigned p = 0; p < P; ++p)
            #pragma unroll
            for (unsigned t = 0; t < N/16; ++t)
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    sm.partial[p][t][j][tid] = acc[p][t][j];
        __syncthreads();
        if (stripe) return;
        #pragma unroll
        for (unsigned p = 0; p < P; ++p)
            #pragma unroll
            for (unsigned t = 0; t < N/16; ++t)
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j)
                    #pragma unroll
                    for (unsigned z = 1; z < Stripes; ++z)
                        acc[p][t][j] += sm.partial[p][t][j][tid+z*Groups*32];
    }
    #pragma unroll
    for (unsigned t = 0; t < N/16; ++t)
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned token = t*16+lane/4+8*(j/2);
            if (token >= n) continue;
            float y = acc[0][t][j];
            if constexpr (FusedSwiglu) {
                const float g = __bfloat162float(__float2bfloat16_rn(y));
                const float u = __bfloat162float(__float2bfloat16_rn(acc[1][t][j]));
                y = (g/(1.f+__expf(-g)))*u;
            }
            out[size_t(token)*rows+row+2*(lane%4)+j%2] = OutT(y);
        }
}

inline auto split_k_kernel(unsigned n) {
    return n <= 16 ? bf16_packed_tc_decode_kernel<8,16,false,float,8>
                   : bf16_packed_tc_decode_kernel<8,32,false,float,8>;
}

inline bool launch_split_k(cudaStream_t st, unsigned n, unsigned rows, unsigned cols,
                           const void* x, const void* w, float* out) {
    auto kernel = split_k_kernel(n);
    kernel<<<rows/8,256,0,st>>>(static_cast<const uint4*>(x),static_cast<const uint4*>(w),
                                 nullptr,out,n,rows,cols);
    return cudaGetLastError() == cudaSuccess;
}

template<bool Fused, class OutT>
inline auto packed_kernel(unsigned m, unsigned n) {
    if (m == 8) return n <= 16 ? bf16_packed_tc_decode_kernel<8,16,Fused,OutT>
                                : bf16_packed_tc_decode_kernel<8,32,Fused,OutT>;
    if (m == 16) return n <= 16 ? bf16_packed_tc_decode_kernel<16,16,Fused,OutT>
                                 : bf16_packed_tc_decode_kernel<16,32,Fused,OutT>;
    return n <= 16 ? bf16_packed_tc_decode_kernel<32,16,Fused,OutT>
                   : bf16_packed_tc_decode_kernel<32,32,Fused,OutT>;
}

template<bool Fused, class OutT>
inline bool launch_packed(cudaStream_t st, unsigned m, unsigned n, unsigned rows, unsigned cols,
                          const void* x, const void* w, const void* up, OutT* out) {
    auto kernel = packed_kernel<Fused,OutT>(m,n);
    kernel<<<rows/m,128,0,st>>>(static_cast<const uint4*>(x),static_cast<const uint4*>(w),
        static_cast<const uint4*>(up),out,n,rows,cols);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace bf16_gemv
#endif

} // namespace hdlab
