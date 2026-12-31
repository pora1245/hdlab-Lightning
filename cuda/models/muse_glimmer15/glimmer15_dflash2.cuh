#pragma once

#include "core/sampling_ops.hpp"

#include "models/muse_glimmer15/glimmer15_dflash2.hpp"
#include "models/muse_glimmer15/glimmer15_driver.hpp"
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include "quant/linear_backend.hpp"
#include "quant/safetensors/safetensors.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "glimmer15_pinned.cuh"

namespace hdlab::glimmer15::dflash2 {

inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1ull) & ~(a - 1ull); }

// Residual add only: res += x
__global__ __launch_bounds__(256, 4)
void dflash2_res_add_kernel(__nv_bfloat16* __restrict__ res,
                            const __nv_bfloat16* __restrict__ x,
                            uint64_t n) {
    const uint64_t idx = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    if (idx < n) res[idx] = __float2bfloat16_rn(__bfloat162float(res[idx]) + __bfloat162float(x[idx]));
}

// 2) Grouped causal 2-tap conv for DFlash-2:
//    base: [2, 2, H] -> side selects base[side][tap][h]
//    delta: [M, 2, 2, ng] -> side selects delta[m, side, tap, g]
//    The second tap is disabled at each block start.
template<bool Batched>
__global__ __launch_bounds__(256, 4)
void dflash2_grouped_conv_kernel(const __nv_bfloat16* __restrict__ h_in,
                                 const __nv_bfloat16* __restrict__ delta_all,
                                 const __nv_bfloat16* __restrict__ base_all,
                                 __nv_bfloat16* __restrict__ h_out,
                                 uint32_t M,
                                 uint32_t H,
                                 uint32_t ng,
                                 uint32_t gs,
                                 uint32_t side, DraftBatch batch) {
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= H) return;
    const uint32_t g = idx / gs;
    const uint32_t proj_stride = 4u * ng; // [2 sides][2 taps][ng]
    const size_t d_base = size_t(m) * proj_stride + size_t(side) * 2u * ng + g;
    const size_t b_base = size_t(side) * 2u * H + idx;
    const float c0 = __bfloat162float(base_all[b_base]) + __bfloat162float(delta_all[d_base]);
    const float x0 = __bfloat162float(h_in[size_t(m) * H + idx]);
    float acc = c0 * x0;
    if (m > (Batched ? batch.at(m).row_start : 0u)) {
        const float c1 = __bfloat162float(base_all[b_base + H]) + __bfloat162float(delta_all[d_base + ng]);
        const float x1 = __bfloat162float(h_in[size_t(m - 1u) * H + idx]);
        acc += c1 * x1;
    }
    h_out[size_t(m) * H + idx] = __float2bfloat16_rn(acc);
}

// Helper: half-split RoPE (theta=500000) for head_dim=128 (4 dims per lane across 32 lanes)
// Matches modeling_muse_glimmer_assistant.py rotate_half!
__device__ __forceinline__ void apply_half_rope_128(float (&v)[4], uint32_t lane, uint32_t pos, float theta) {
    const float log_theta = __logf(theta);
    // Pairs are (d, d+64) for d in 0..63; lane handles dims [lane*4 .. lane*4+3].
    // lane 0..15 holds lower half d in [0..63]; lane 16..31 holds upper half d+64.
    float partner[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        partner[i] = __shfl_xor_sync(0xffffffffu, v[i], 16);
    }
    const bool upper = (lane >= 16u);
    const uint32_t base_d = (lane & 15u) * 4u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t d = base_d + uint32_t(i);
        const float freq = __expf(-float(2u * d) * (1.0f / 128.0f) * log_theta);
        const float ang = float(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        v[i] = upper ? (v[i] * c + partner[i] * s) : (v[i] * c - partner[i] * s);
    }
}

// 3a) Context K-norm + RoPE + store K/V into drafter sliding KV ring (per layer)
// One contiguous accepted span per slot. Destination spans are disjoint
// from all source taps, including rejected gaps between verify chains.
__global__ void gather_context(const __nv_bfloat16* src, __nv_bfloat16* dst,
                               uint32_t* positions, uint32_t* slots, uint32_t width,
                               uint32_t position, uint32_t slot) {
    const unsigned row = blockIdx.x;
    if (!threadIdx.x) {
        positions[row] = position + row;
        slots[row] = slot;
    }
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        const size_t k = size_t(row) * width + i;
        dst[k] = src[k];
    }
}

// Compact arbitrary non-contiguous accepted tap rows in-place within one slot's
// slice [0..count-1] in strictly ascending destination order (src >= i).
// Each thread owns one column slice across all rows -> zero data races.
__global__ __launch_bounds__(256, 4)
void compact_taps_inplace(__nv_bfloat16* __restrict__ tap_base,
                          uint32_t* __restrict__ positions,
                          uint32_t width,
                          uint32_t position0,
                          uint32_t count,
                          uint64_t local_nibbles) {
    if (blockIdx.x == 0u && threadIdx.x < count) {
        positions[threadIdx.x] = position0 + threadIdx.x;
    }
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if ((width & 7u) == 0u) {
        const uint32_t w8 = width >> 3;
        if (col >= w8) return;
        auto* base = reinterpret_cast<uint4*>(tap_base);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t src = uint32_t((local_nibbles >> (i * 4u)) & 0xfu);
            if (src != i) base[size_t(i) * w8 + col] = base[size_t(src) * w8 + col];
        }
    } else {
        if (col >= width) return;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t src = uint32_t((local_nibbles >> (i * 4u)) & 0xfu);
            if (src != i) tap_base[size_t(i) * width + col] = tap_base[size_t(src) * width + col];
        }
    }
}

template<bool Rht, bool Batched>
__global__ __launch_bounds__(256, Rht ? 2 : 4)
void dflash2_ctx_store_kv_batched_kernel(const __nv_bfloat16* __restrict__ k_in,
                                 const __nv_bfloat16* __restrict__ v_in,
                                 const __nv_bfloat16* __restrict__ k_norm_w,
                                 const uint32_t* __restrict__ positions,
                                 uint32_t slot_id, const uint32_t* slot_ids,
                                 __nv_bfloat16* __restrict__ layer_kv_ring,
                                 uint32_t rows,
                                 uint32_t n_kv,
                                 uint32_t ring_cap,
                                 uint64_t slot_stride_elems,
                                 uint64_t layer_stride_elems,
                                 float eps,
                                 float theta) {
    const uint32_t widx = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (widx >= rows * n_kv) return;
    const uint32_t row = widx / n_kv;
    const uint32_t h = widx % n_kv;
    if constexpr (Batched) slot_id = slot_ids[row];
    const uint32_t pos = positions[row];
    const uint32_t ring_pos = pos % ring_cap;
    const size_t in_off = (size_t(row) * n_kv + h) * 128ull + lane * 4u;
    const size_t dst_off = size_t(slot_id) * slot_stride_elems +
                           (size_t(ring_pos) * n_kv + h) * 128ull + lane * 4u;
    float kv[4], vv[4], sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = __bfloat162float(k_in[in_off + i]);
        vv[i] = __bfloat162float(v_in[in_off + i]);
        sq += kv[i] * kv[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = __bfloat162float(__float2bfloat16_rn(kv[i] * inv)) * __bfloat162float(k_norm_w[lane * 4u + i]);
    }
    apply_half_rope_128(kv, lane, pos, theta);
    if constexpr (Rht) {
        __shared__ float keys[8][128];
        float* key = keys[threadIdx.x >> 5];
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) key[key_index(lane * 4 + j)] = kv[j];
        const auto addr = ring_address<DraftPage>(slot_id, pos, ring_cap, h, n_kv, slot_stride_elems);
        store_rht_pair<DraftPage>(layer_kv_ring, addr, layer_stride_elems, key, v_in + size_t(widx) * 128);
        return;
    }
    __nv_bfloat16* k_dst = layer_kv_ring;
    __nv_bfloat16* v_dst = layer_kv_ring + layer_stride_elems;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        k_dst[dst_off + i] = __float2bfloat16_rn(kv[i]);
        v_dst[dst_off + i] = __float2bfloat16_rn(vv[i]);
    }
}

// 3b) Query-block Q/K standard RMSNorm + half-split RoPE in-place
template<bool Batched>
__global__ __launch_bounds__(256, 4)
void dflash2_qk_norm_rope_kernel(__nv_bfloat16* __restrict__ q,
                                 __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ q_norm_w,
                                 const __nv_bfloat16* __restrict__ k_norm_w,
                                 uint32_t pos0,
                                 uint32_t M,
                                 uint32_t n_q,
                                 uint32_t n_kv,
                                 float eps,
                                 float theta, DraftBatch batch) {
    const uint32_t widx = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total = M * (n_q + n_kv);
    if (widx >= total) return;
    const uint32_t per_row = n_q + n_kv;
    const uint32_t row = widx / per_row;
    const uint32_t rem = widx % per_row;
    const bool is_q = (rem < n_q);
    const uint32_t h = is_q ? rem : (rem - n_q);
    __nv_bfloat16* buf = is_q ? (q + (size_t(row) * n_q + h) * 128ull)
                              : (k + (size_t(row) * n_kv + h) * 128ull);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    float v[4], sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(buf[lane * 4u + i]);
        sq += v[i] * v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(__float2bfloat16_rn(v[i] * inv)) * __bfloat162float(nw[lane * 4u + i]);
    }
    uint32_t pos = pos0 + row;
    if constexpr (Batched) {
        const auto& b = batch.at(row);
        pos = b.pos0 + (row - b.row_start);
    }
    apply_half_rope_128(v, lane, pos, theta);
    #pragma unroll
    for (int i = 0; i < 4; ++i) buf[lane * 4u + i] = __float2bfloat16_rn(v[i]);
}

// 4) Non-causal bidirectional sliding GQA attention for DFlash-2 query block (M <= 16).
//    grid = (n_q, M), block = 256 (8 warps).
//    Each query row qrow at pos = pos0 + qrow attends to:
//      - committed context KV ring positions p in [max(0, pos - win + 1) .. pos0 - 1]
//      - ALL query-block positions b in [0 .. M - 1] (bidirectional!)
template<bool Batched>
__global__ __launch_bounds__(256, 4)
void dflash2_attn_kernel(const __nv_bfloat16* __restrict__ q,
                         const __nv_bfloat16* __restrict__ k_blk,
                         const __nv_bfloat16* __restrict__ v_blk,
                         const __nv_bfloat16* __restrict__ layer_kv_ring,
                         __nv_bfloat16* __restrict__ out,
                         uint32_t slot_id,
                         uint32_t pos0,
                         uint32_t M,
                         uint32_t n_q,
                         uint32_t n_kv,
                         uint32_t ring_cap,
                         uint32_t win,
                         uint64_t slot_stride_elems,
                         uint64_t layer_stride_elems,
                         float scale, DraftBatch batch) {
    const uint32_t qh = blockIdx.x;
    const uint32_t qr = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kvh = qh / (n_q / n_kv);

    uint32_t first = 0;
    if constexpr (Batched) {
        const auto& b = batch.at(qr);
        first = b.row_start;
        slot_id = b.slot_id;
        pos0 = b.pos0;
        M = b.length;
    }
    const uint32_t q_pos = pos0 + (qr - first);
    const uint32_t ctx_start = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
    const uint32_t ctx_len = (pos0 > ctx_start) ? (pos0 - ctx_start) : 0u;
    const uint32_t total_len = ctx_len + M;

    const __nv_bfloat16* q_ptr = q + (size_t(qr) * n_q + qh) * 128ull;
    const __nv_bfloat16* k_ring = layer_kv_ring + size_t(slot_id) * slot_stride_elems;
    const __nv_bfloat16* v_ring = k_ring + layer_stride_elems;

    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q_ptr[lane * 4u + i]) * scale;

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t t = warp; t < total_len; t += 8u) {
        const __nv_bfloat16* kp;
        const __nv_bfloat16* vp;
        if (t < ctx_len) {
            const uint32_t rp = (ctx_start + t) % ring_cap;
            const size_t off = (size_t(rp) * n_kv + kvh) * 128ull;
            kp = k_ring + off;
            vp = v_ring + off;
        } else {
            const uint32_t b = first + (t - ctx_len);
            const size_t off = (size_t(b) * n_kv + kvh) * 128ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __bfloat162float(kp[lane * 4u + i]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float nmax = fmaxf(max_s, dot);
        const float alpha = __expf(max_s - nmax);
        const float w = __expf(dot - nmax);
        sum_e = sum_e * alpha + w;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + w * __bfloat162float(vp[lane * 4u + i]);
        max_s = nmax;
    }

    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float sm_acc[8][128];
    if (lane == 0) { sm_max[warp] = max_s; sm_sum[warp] = sum_e; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sm_acc[warp][lane * 4u + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float gm = -1e30f;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, sm_max[w]);
        float gs = 0.0f;
        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < 8; ++w) {
            if (sm_sum[w] > 0.0f) {
                const float fac = __expf(sm_max[w] - gm);
                gs += sm_sum[w] * fac;
                #pragma unroll
                for (int i = 0; i < 4; ++i) out_v[i] += sm_acc[w][lane * 4u + i] * fac;
            }
        }
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        __nv_bfloat16* dst = out + (size_t(qr) * n_q + qh) * 128ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane * 4u + i] = __float2bfloat16_rn(out_v[i] * inv);
    }
}

// 5) Capture target hidden states into tap buffer:
//    tap_buf[row, tap_idx * H + col] = hidden[row, col]
__global__ __launch_bounds__(256, 4)
void dflash2_capture_tap_kernel(const __nv_bfloat16* __restrict__ hidden,
                                __nv_bfloat16* __restrict__ tap_buf,
                                uint32_t rows,
                                uint32_t H,
                                uint32_t num_taps,
                                uint32_t tap_idx) {
    const uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const uint32_t col = blockIdx.x * 256u + threadIdx.x;
    if (col < H) {
        tap_buf[(size_t(row) * num_taps + tap_idx) * H + col] = hidden[size_t(row) * H + col];
    }
}

// For the Golden geometry 99 sorted tile lists fit in the dead d_h row.
struct DraftWinner { float value; int id; };
constexpr unsigned tile_count = (202048 + 2047) / 2048;

__device__ inline DraftWinner draft_better(DraftWinner a, DraftWinner b) {
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ inline DraftWinner draft_warp(DraftWinner a) {
    #pragma unroll
    for (int d=16; d; d/=2)
        a = draft_better(a, {__shfl_xor_sync(~0u,a.value,d), __shfl_xor_sync(~0u,a.id,d)});
    return a;
}
// Each lane owns four values in registers. Only the lane that supplied
// the winner needs to advance. The v4 floor also excludes NaNs.
template<bool Merge>
__global__ void dflash2_topk_tiles(const float* logits, DraftWinner* tiles,
                                   int* ids, float* vals) {
    constexpr DraftWinner floor{-1e30f,0};
    unsigned t = threadIdx.x, row = blockIdx.y;
    unsigned base = blockIdx.x*2048 + 4*t;
    auto* lists = tiles + size_t(row)*tile_count*16;
    DraftWinner local[4];
    unsigned pos = 0;
    DraftWinner head = floor;
    if constexpr (Merge) {
        if (t < tile_count) head = lists[16*t];
    } else {
        if (base < 202048) {
            float4 f = *reinterpret_cast<const float4*>(logits + size_t(row)*202048 + base);
            local[0] = {f.x,int(base)};
            local[1] = {f.y,int(base+1)};
            local[2] = {f.z,int(base+2)};
            local[3] = {f.w,int(base+3)};
        } else {
            #pragma unroll
            for (int i=0;i<4;++i) local[i] = floor;
        }
    }
    __shared__ DraftWinner warps[16], picked;
    for (int k=0;k<16;++k) {
        if constexpr (!Merge) {
            head = floor;
            #pragma unroll
            for (int i=0;i<4;++i) head = draft_better(head,local[i]);
        }
        auto a = draft_warp(head);
        if (!(t&31)) warps[t/32] = a;
        __syncthreads();
        if (t<32) {
            a = draft_warp(t<blockDim.x/32 ? warps[t] : floor);
            if (!t) {
                picked = a;
                if constexpr (Merge) {
                    ids[row*16+k] = a.id;
                    vals[row*16+k] = a.value;
                } else lists[16*blockIdx.x+k] = a;
            }
        }
        __syncthreads();
        if constexpr (Merge) {
            if (t<tile_count && head.id==picked.id && k<15) head = lists[16*t + ++pos];
        } else {
            #pragma unroll
            for (int i=0;i<4;++i) if (local[i].id == picked.id) local[i] = floor;
        }
    }
}

// Each pass selects one more token, keeping the exclusion list in shared memory.
__global__ __launch_bounds__(512, 2)
void dflash2_topk_kernel(const float* __restrict__ logits,
                         int32_t* __restrict__ out_ids,
                         float* __restrict__ out_vals,
                         uint32_t S,
                         uint32_t V,
                         uint32_t K) {
    const uint32_t row = blockIdx.x;
    if (row >= S) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* lrow = logits + size_t(row) * V;

    __shared__ float sm_val[16];
    __shared__ int32_t sm_idx[16];
    __shared__ int32_t picked[32];

    for (uint32_t k = 0; k < K; ++k) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (uint32_t i = tid; i < V; i += 512u) {
            const float v = lrow[i];
            if (v > best_v) {
                bool excl = false;
                for (uint32_t j = 0; j < k; ++j) {
                    if (picked[j] == int32_t(i)) { excl = true; break; }
                }
                if (!excl) { best_v = v; best_i = int32_t(i); }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { sm_val[warp] = best_v; sm_idx[warp] = best_i; }
        __syncthreads();
        if (warp == 0) {
            float bv = (lane < 16u) ? sm_val[lane] : -1e30f;
            int32_t bi = (lane < 16u) ? sm_idx[lane] : 0;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                picked[k] = bi;
                out_ids[size_t(row) * K + k] = bi;
                out_vals[size_t(row) * K + k] = bv;
            }
        }
        __syncthreads();
    }
}

struct SelectorRowsBF16 {
    const __nv_bfloat16* values{};

    __device__ __forceinline__ float at(uint32_t token, uint32_t rank, uint32_t col) const {
        return __bfloat162float(values[size_t(token) * rank + col]);
    }
};

inline constexpr uint32_t kDdtreeMode = 1u << 31;
inline constexpr uint32_t kDdtreePrimaryBit = 0x80u;
inline constexpr uint32_t kDdtreeParentMask = 0x7fu;

struct DraftPick {
    int32_t id;
    float log_confidence;
    uint32_t parent; // DDTree: bits 0..6 = parent local row (0..14), bit 7 = primary q child.
};

struct DdtreeNode {
    float path_lp;
    float cond_lp;
    int32_t token_id;
    uint8_t parent_local;
    uint8_t depth;
    uint8_t is_primary;
    uint8_t valid;
};

__device__ __forceinline__ bool ddtree_worse(const DdtreeNode& a, const DdtreeNode& b) {
    if (a.path_lp != b.path_lp) return a.path_lp < b.path_lp;
    if (a.parent_local != b.parent_local) return a.parent_local > b.parent_local;
    return a.token_id > b.token_id;
}

__device__ __forceinline__ void ddtree_frontier_push(DdtreeNode* frontier, const DdtreeNode& entry) {
    int slot = -1;
    for (int f = 0; f < 16; ++f) {
        if (!frontier[f].valid) {
            slot = f;
            break;
        }
    }
    if (slot >= 0) {
        frontier[slot] = entry;
        return;
    }
    int worst = 0;
    for (int f = 1; f < 16; ++f) {
        if (ddtree_worse(frontier[f], frontier[worst])) worst = f;
    }
    if (ddtree_worse(frontier[worst], entry)) {
        frontier[worst] = entry;
    }
}

// Exclude terminal children before drawing. Dropping them after sampling
// would condition the proposal on survival without renormalizing q.
// One lane per candidate. Each lane accumulates its prefix in the original
// order so even a draw exactly on a Philox cell boundary is replayable.
__device__ inline void sample_selector(const DraftBlock& block, unsigned step, unsigned branch,
                                      const int32_t* ids, double* scores, unsigned k,
                                      DraftProposal& q, DraftPick& pick) {
    __shared__ double weights[32], merged[32], upper[32];
    __shared__ int tokens[32];
    unsigned t = threadIdx.x;
    if (t >= 32) return;
    float v = t < k ? float(scores[t]) : -INFINITY;
    if (t < k) {
        for (unsigned j=0;j<block.stop_count;++j)
            if (ids[t] == block.stops[j]) v = -INFINITY;
        scores[t] = v;
    }
    float peak = v;
    for (int d=16;d;d/=2) peak = fmaxf(peak,__shfl_xor_sync(~0u,peak,d));
    if (peak == -INFINITY) {
        if (!t) scores[0] = v = 0;
        peak = 0;
    }
    weights[t] = exp((double(v)-peak)/block.draft_temp);
    __syncwarp();
    double w = 0;
    bool first = weights[t] != 0;
    if (first) {
        for (unsigned i=0;i<k;++i) if (ids[t]==ids[i]) {
            if (i<t && weights[i]) first = false;
            w += weights[i];
        }
    }
    unsigned mask = __ballot_sync(~0u,first);
    unsigned n = __popc(mask);
    if (first) {
        unsigned m = __popc(mask & ((1u<<t)-1));
        tokens[m] = ids[t];
        merged[m] = w;
    }
    __syncwarp();
    double total = 0, prefix = 0;
    for (unsigned i=0;i<n;++i) {
        total += merged[i];
        if (i==t) prefix = total;
    }
    upper[t] = ceil((prefix/total)*0x1p32-0.5)*0x1p-32;
    __syncwarp();
    double u = uniform_word(philox_word(block.draft_seed ^ (draft_seed_tag + branch),
                                         block.draft_rng_offset + step));
    unsigned hit = __ballot_sync(~0u, t < n && u < upper[t]);
    unsigned chosen = hit ? __ffs(hit) - 1 : n - 1;
    if (t<16) {
        q.ids[t] = t<n ? tokens[t] : 0;
        q.probs[t] = t<n ? upper[t] - (t ? upper[t-1] : 0.) : 0.;
    }
    if (!t) {
        q.count = n;
        q.chosen_id = tokens[chosen];
        q.chosen_prob = upper[chosen] - (chosen ? upper[chosen-1] : 0.);
        pick = {q.chosen_id, block.confidence ? logf(fmaxf(q.chosen_prob,1e-30f)) : 0.f, 0u};
    }
}

inline double draft_temperature_scale() {
    static const double scale = [] {
        const char* value = std::getenv("HDLAB_GLIMMER_DRAFT_TEMP_SCALE");
        if (!value) return 1.0;
        char* end = nullptr;
        const double x = std::strtod(value, &end);
        return !*end && x > 0.05 && x <= 4.0 ? x : 1.0;
    }();
    return scale;
}

// A single bidirectional block supplies one shortlist per depth. Each
// continuation rescored below uses its own preceding token and proposal.
template<class Rows, bool Batched>
__global__ __launch_bounds__(256, 1)
void dflash2_selector_walk_kernel(const int32_t* __restrict__ cand_ids,
                                  const float* __restrict__ unary_vals,
                                  const __nv_bfloat16* __restrict__ sel_h,
                                  Rows pred_cb,
                                  Rows succ_cb,
                                  int32_t anchor_id,
                                  uint32_t K,
                                  uint32_t R,
                                  DraftPick* __restrict__ picks,
                                  bool log_confidence,
                                  DraftBatch batch, const __grid_constant__ DraftBlock single,
                                  DraftProposal* proposals, uint32_t max_k) {
    const auto& block = Batched ? batch.blocks[blockIdx.x] : single;
    __shared__ double scores[32];
    uint32_t first = 0;
    if constexpr (Batched) {
        const auto& b = batch.blocks[blockIdx.x];
        first = b.row_start - blockIdx.x;
        anchor_id = b.anchor;
        log_confidence = b.confidence;
    }
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t sm_prev_tok;
    __shared__ DdtreeNode dd_frontier[16];
    __shared__ int32_t dd_tok[16];
    __shared__ uint8_t dd_depth[16];
    __shared__ float dd_cum_lp[16];
    __shared__ uint32_t dd_expand_parent;
    __shared__ uint32_t dd_expand_step;
    __shared__ uint32_t dd_stop_expand;
    if (!block.output_count) return; // graph padding
    const uint32_t out = block.output_start;
    const unsigned lane = tid & 31, warp = tid >> 5;
    if (block.roots == kDdtreeMode) {
        // GPU-native 16-node Best-First DDTree over top-K bilinear selector scores.
        // Zero dynamic allocation, zero host sync, 100% CUDA Graph safe.
        const uint32_t max_depth = block.length > 0 ? (block.length - 1u) : 0u;
        if (!tid) {
            dd_tok[0] = anchor_id;
            dd_depth[0] = 0u;
            dd_cum_lp[0] = 0.f;
            for (int f = 0; f < 16; ++f) dd_frontier[f].valid = 0u;
            dd_expand_parent = 0u;
            dd_expand_step = 0u;
            dd_stop_expand = (max_depth == 0u) ? 1u : 0u;
            sm_prev_tok = anchor_id;
        }
        __syncthreads();
        for (uint32_t iter = 0; iter < block.output_count; ++iter) {
            const uint32_t stop_expand = dd_stop_expand;
            __syncthreads();
            if (!stop_expand) {
                const uint32_t s = first + dd_expand_step;
                const int32_t ptok = sm_prev_tok;
                const size_t h_off = size_t(s) * R;
                const auto* ids = cand_ids + size_t(s) * K;
                for (unsigned c = warp; c < K; c += 8) {
                    float parts[8];
                    #pragma unroll
                    for (unsigned g = 0; g < 8; ++g) {
                        float x = 0;
                        for (unsigned r = lane + 32 * g; r < R; r += 256)
                            x += (pred_cb.at(ptok, R, r) * __bfloat162float(sel_h[h_off + r]))
                                 * succ_cb.at(ids[c], R, r);
                        parts[g] = x;
                    }
                    #pragma unroll
                    for (unsigned g = 0; g < 8; ++g) {
                        #pragma unroll
                        for (int d = 16; d; d /= 2) parts[g] += __shfl_xor_sync(~0u, parts[g], d);
                    }
                    #pragma unroll
                    for (int d = 4; d; d /= 2)
                        for (int i = 0; i < d; ++i) parts[i] += parts[i + d];
                    if (!lane) scores[c] = unary_vals[size_t(s) * K + c] + parts[0];
                }
                const uint32_t parent_idx = dd_expand_parent;
                const uint8_t child_depth = uint8_t(dd_expand_step + 1u);
                __syncthreads();
                if (block.draft_temp > 0) {
                    DraftPick tmp_pick{};
                    auto& q = proposals[size_t(block.slot_id) * max_k + parent_idx];
                    sample_selector(block, dd_expand_step, parent_idx, ids, scores, K, q, tmp_pick);
                    __syncthreads();
                    if (!tid) {
                        const float base_lp = dd_cum_lp[parent_idx];
                        float peak_p = 1e-13f;
                        for (unsigned m = 0; m < q.count; ++m) {
                            const double pm = q.probs[m];
                            if (pm > 0.0 && pm <= 1.0 && float(pm) > peak_p) peak_p = float(pm);
                        }
                        for (unsigned m = 0; m < q.count; ++m) {
                            const int32_t cid = q.ids[m];
                            const double pm = q.probs[m];
                            const float prob = (pm > 0.0 && pm <= 1.0) ? float(pm) : 1e-13f;
                            const bool is_chosen = (cid == q.chosen_id);
                            const float cond_lp = logf(fmaxf(prob, 1e-30f));
                            // Prioritize q.chosen_id ahead of non-chosen residual siblings of the
                            // same parent so speculative rejection sampling q remains attachable;
                            // discount residual siblings by 0.5x (-ln 2) to reflect mismatch mass.
                            const float rank_step = is_chosen
                                ? logf(fmaxf(fmaxf(prob, peak_p), 1e-30f))
                                : (logf(fmaxf(prob, 1e-13f)) - 0.69314718f);
                            DdtreeNode entry{base_lp + rank_step, cond_lp, cid,
                                             uint8_t(parent_idx), child_depth,
                                             uint8_t(is_chosen ? 1u : 0u), 1u};
                            ddtree_frontier_push(dd_frontier, entry);
                        }
                    }
                } else if (!tid) {
                    const float base_lp = dd_cum_lp[parent_idx];
                    // Deduplicate identical token IDs under the same parent in-place.
                    for (uint32_t c = 0; c < K; ++c) {
                        float sc = float(scores[c]);
                        if (isnan(sc) || isinf(sc)) sc = -1e30f;
                        bool dup = false;
                        for (uint32_t p = 0; p < c; ++p) {
                            if (ids[p] == ids[c]) {
                                if (sc > float(scores[p])) scores[p] = double(sc);
                                dup = true;
                                break;
                            }
                        }
                        scores[c] = dup ? -INFINITY : double(sc);
                    }
                    float peak = -1e30f;
                    for (uint32_t c = 0; c < K; ++c) {
                        if (scores[c] > -INFINITY && float(scores[c]) > peak) peak = float(scores[c]);
                    }
                    float mass = 0.f;
                    for (uint32_t c = 0; c < K; ++c) {
                        if (scores[c] > -INFINITY) mass += __expf(float(scores[c]) - peak);
                    }
                    const float log_mass = __logf(fmaxf(mass, 1e-30f));
                    for (uint32_t c = 0; c < K; ++c) {
                        if (scores[c] == -INFINITY) continue;
                        const float cond_lp = (float(scores[c]) - peak) - log_mass;
                        DdtreeNode entry{base_lp + cond_lp, cond_lp, ids[c],
                                         uint8_t(parent_idx), child_depth, 0u, 1u};
                        ddtree_frontier_push(dd_frontier, entry);
                    }
                }
            }
            if (!tid) {
                int best = -1;
                for (int f = 0; f < 16; ++f) {
                    if (!dd_frontier[f].valid) continue;
                    if (best < 0 || ddtree_worse(dd_frontier[best], dd_frontier[f])) best = f;
                }
                const uint32_t node_local = iter + 1u;
                if (best >= 0) {
                    const DdtreeNode chosen = dd_frontier[best];
                    dd_frontier[best].valid = 0u;
                    picks[out + iter] = {
                        chosen.token_id,
                        log_confidence ? chosen.cond_lp : 0.f,
                        uint32_t(chosen.parent_local) | (chosen.is_primary ? kDdtreePrimaryBit : 0u)
                    };
                    dd_tok[node_local] = chosen.token_id;
                    dd_depth[node_local] = chosen.depth;
                    dd_cum_lp[node_local] = chosen.path_lp;
                    if (iter + 1u < block.output_count && chosen.depth < max_depth) {
                        dd_expand_parent = node_local;
                        dd_expand_step = chosen.depth;
                        sm_prev_tok = chosen.token_id;
                        dd_stop_expand = 0u;
                    } else {
                        dd_stop_expand = 1u;
                    }
                } else {
                    const int32_t fallback_tok = iter > 0u ? dd_tok[1] : cand_ids[size_t(first) * K];
                    picks[out + iter] = {fallback_tok, log_confidence ? -30.f : 0.f, 0u};
                    dd_tok[node_local] = fallback_tok;
                    dd_depth[node_local] = 1u;
                    dd_cum_lp[node_local] = -30.f;
                    dd_stop_expand = 1u;
                }
            }
            __syncthreads();
        }
        return;
    }
    uint32_t step = 0, branch = 0;
    if (!tid) sm_prev_tok = anchor_id;
    __syncthreads();
    for (uint32_t j = 0; j < block.output_count; ++j) {
        if (j && (block.roots & (1u << j))) {
            // Sibling roots were selected together at depth zero.
            ++branch;
            step = 1;
            if (!tid) sm_prev_tok = picks[out + j].id;
            __syncthreads();
            continue;
        }
        const uint32_t s = first + step;
        const int32_t ptok = sm_prev_tok;
        const size_t h_off = size_t(s) * R;
        const auto* ids = cand_ids + size_t(s) * K;
        // One warp reproduces the eight old warp partials per candidate.
        // The second xor tree is evaluated in the same order as before.
        for (unsigned c=warp;c<K;c+=8) {
            float parts[8];
            #pragma unroll
            for (unsigned g=0;g<8;++g) {
                float x = 0;
                for (unsigned r=lane+32*g;r<R;r+=256)
                    x += (pred_cb.at(ptok,R,r) * __bfloat162float(sel_h[h_off+r]))
                         * succ_cb.at(ids[c],R,r);
                parts[g] = x;
            }
            #pragma unroll
            for (unsigned g=0;g<8;++g) {
                #pragma unroll
                for (int d=16;d;d/=2) parts[g] += __shfl_xor_sync(~0u,parts[g],d);
            }
            #pragma unroll
            for (int d=4;d;d/=2)
                for (int i=0;i<d;++i) parts[i] += parts[i+d];
            if (!lane) scores[c] = unary_vals[size_t(s)*K+c] + parts[0];
        }
        __syncthreads();
        auto& pick = picks[out+j];
        if (block.draft_temp > 0) {
            sample_selector(block,step,branch,ids,scores,K,
                            proposals[size_t(block.slot_id)*max_k+j],pick);
            __syncthreads();
        }
        if (!tid) {
            if (!block.draft_temp) {
                float best_score = -1e30f, mass = 0;
                unsigned best_c = 0;
                for (unsigned c=0;c<K;++c) {
                    float sc = scores[c];
                    if (log_confidence) {
                        float peak = fmaxf(sc,best_score);
                        mass = mass * __expf(best_score-peak) + __expf(sc-peak);
                    }
                    if (sc>best_score) { best_score = sc; best_c = c; }
                }
                pick = {ids[best_c], log_confidence ? -__logf(mass) : 0.f, 0u};
            }
            sm_prev_tok = pick.id;
            if (!j && block.roots) {
                // Rank merged proposal masses. Nonterminal zero-mass
                // candidates can still be useful residual hits.
                if (block.draft_temp > 0) {
                    const auto& q = proposals[size_t(block.slot_id) * max_k];
                    for (uint32_t c = 0; c < K; ++c) {
                        if (scores[c] == -INFINITY) continue;
                        scores[c] = 0;
                        for (unsigned i = 0; i < q.count; ++i)
                            if (ids[c] == q.ids[i]) scores[c] = q.probs[i];
                    }
                }
                uint32_t remaining = block.roots & ~1u;
                int32_t used = pick.id;
                while (remaining) {
                    const unsigned dst = __ffs(remaining) - 1;
                    remaining &= remaining - 1;
                    int best = -1;
                    for (uint32_t c = 0; c < K; ++c) {
                        if (ids[c] == used) scores[c] = -INFINITY;
                        if (scores[c] > -INFINITY && (best < 0 || scores[c] > scores[best])) best = c;
                    }
                    // No distinct nonterminal left: duplicate roots are
                    // discarded by the planner, never used as proposals.
                    used = best < 0 ? pick.id : ids[best];
                    picks[out + dst] = {used, 0.f, 0u};
                }
            }
        }
        ++step;
        __syncthreads();
    }
}

#if defined(HDLAB_ENABLE_QUANT_FITQ10) && HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
// Q/K/V have different sign masks. Each 128-column tile selects its own
// prequantized rows, but all three T4 products share one grid. The FITQ
// drafter has full tiles and no output rotation.
struct DraftProjection {
    fitq10::Sm80Weight w;
    fitq10::sm80::RhtRows x;
    __nv_bfloat16* dst;
};
struct DraftQkv {
    DraftProjection proj[3];
};

__global__ __launch_bounds__(256, 2)
void dflash2_qkv_kernel(const __grid_constant__ DraftQkv qkv) {
    using namespace fitq10::sm80;
    constexpr unsigned T = 32;
    static_assert(Stage<T>::threads == 256 && Stage<T>::groups == 1);
    __shared__ Stage<T> stage;
    unsigned tile = blockIdx.x, index = 0;
    while (tile >= qkv.proj[index].w.layout.n_tiles()) {
        tile -= qkv.proj[index].w.layout.n_tiles();
        ++index;
    }
    const auto& p = qkv.proj[index];
    const unsigned first = blockIdx.y * T;
    Acc sums[T / 8][Stage<T>::groups]{};
    accumulate<fitq10::Code::t4, false, T, false, true, true>(
        stage, p.w, tile, p.x, first, 0, p.w.layout.k_tiles(), sums);

    const unsigned lane = threadIdx.x % 32;
    const unsigned col = tile * M_CTA + mrow(threadIdx.x / 32, lane / 4, 0);
    #pragma unroll
    for (unsigned v = 0; v < T / 8; ++v) {
        const auto a = sums[v][0];
        #pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned r = first + 8 * v + out_col(lane, j);
            if (r >= p.x.rows) continue;
            const int sum = p.x.xsum[r];
            const float amax = p.x.xamax[r];
            const float lo = epi_fitq_rne(j ? a.y : a.x, sum, amax, p.w, col);
            const float hi = epi_fitq_rne(j ? a.w : a.z, sum, amax, p.w, col + 1);
            auto* dst = p.dst + size_t(r) * p.w.layout.rows + col;
            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(lo, hi);
        }
    }
}
#endif

struct LayerWeights {
    const __nv_bfloat16* input_norm{};
    const __nv_bfloat16* post_attn_norm{};
    const __nv_bfloat16* attn_conv_base{};
    qlinear::Weight attn_conv_proj;
    const __nv_bfloat16* mlp_conv_base{};
    qlinear::Weight mlp_conv_proj;
    qlinear::Weight q_proj, k_proj, v_proj, o_proj;
    const __nv_bfloat16* q_norm{};
    const __nv_bfloat16* k_norm{};
    qlinear::Weight mlp_gate, mlp_up, mlp_down;
};

using DFlash2Trace = TraceHooks;

// FITQ projections run serially with the target and reuse its F arena. Each
// drafter projection has its own input signs, so they cannot share an RHT.
struct DraftLinear {
    const qlinear::Context* legacy{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10::Mode mode{};
#else
    int mode{};
#endif
    unsigned sms{};
    float* input{};
    uint64_t input_elems{};
    float* output{};
    uint64_t output_elems{};
    void* workspace{};
    uint64_t workspace_bytes{};

#if defined(HDLAB_ENABLE_QUANT_FITQ10) && HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    bool fused_qkv(cudaStream_t st, const qlinear::MultiTarget (&targets)[3],
                   const __nv_bfloat16* src, uint32_t rows) const {
        if (mode != fitq10::Mode::Fast) return false;
        for (const auto& target : targets) {
            if (!target.w || target.w->kind != qlinear::QuantKind::Fitq10) return false;
        }
        unsigned tiles = 0;
        for (const auto& target : targets) tiles += target.w->fitq.w.layout.n_tiles();
        if (uint64_t(tiles) * ((rows + 31) / 32) < sms) return false;
        const uint32_t k = targets[0].w->K();
        const uint64_t elems = uint64_t(rows) * k;
        if (elems > input_elems) return false;
        fitq10_lin::bf16_to_f32_vec_kernel<<<(elems + 1023) / 1024, 256, 0, st>>>(src, input, elems);
        const MatrixView in{input, elems * sizeof(float), k * sizeof(float), rows, k, 16u, Dtype::F32};
        // Keep the three quantized inputs live in disjoint slices of F.
        const uint64_t stride = (workspace_bytes / 3) & ~255ull;
        DraftQkv qkv{};
        for (unsigned i = 0; i < 3; ++i) {
            const auto& w = targets[i].w->fitq.w;
            const uint32_t n = w.layout.rows;
            if (w.layout.code != fitq10::Code::t4 || w.rot_out != 1 || n % 128 || w.layout.columns != k)
                return false;
            const MatrixView out{targets[i].out, uint64_t(rows) * n * 2, n * 2ull, rows, n, 8u, Dtype::Bf16};
            fitq10::SegTab table{};
            if (table.append(w.group(uintptr_t(src), 0, 0), {w, out, false}) != DispatchStatus::Ok) return false;
            const Workspace lease{static_cast<uint8_t*>(workspace) + i * stride, stride, st};
            fitq10::sm80::PrequantPlan plan{};
            if (fitq10::sm80::launch_prequant_rht(in, table, lease, {mode, 1}, plan) != DispatchStatus::Ok)
                return false;
            qkv.proj[i] = {w, plan.x, targets[i].out};
        }
        dflash2_qkv_kernel<<<dim3(tiles, (rows + 31) / 32), 256, 0, st>>>(qkv);
        return true;
    }
#endif

    template<class Out>
    bool linear(cudaStream_t st, const qlinear::Weight& w, const __nv_bfloat16* x,
                uint32_t rows, Out* out) const {
        if (legacy) return legacy->linear(st, w, x, rows, out, /*prefer_stream32=*/true);
        if (w.kind == qlinear::QuantKind::Bf16) {
            return bf16_lin::launch_linear<Out>(st, sms, w.bf16, x, rows, out);
        }
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (w.kind == qlinear::QuantKind::Fitq20) {
            const uint32_t K = w.fitq20.K(), N = w.fitq20.N();
            const Dtype out_dt = std::is_same_v<Out, float> ? Dtype::F32 : Dtype::Bf16;
            MatrixView in_v{const_cast<__nv_bfloat16*>(x), uint64_t(rows) * K * 2ull,
                            uint64_t(K) * 2ull, rows, K, 16u, Dtype::Bf16};
            MatrixView out_v{out, uint64_t(rows) * N * sizeof(Out),
                             uint64_t(N) * sizeof(Out), rows, N, 16u, out_dt};
            Workspace ws{workspace, workspace_bytes, st};
            return fitq20::linear(in_v, w.fitq20.w, out_v, ws, sms,
                                  output, output_elems * sizeof(float)) == DispatchStatus::Ok;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (w.kind == qlinear::QuantKind::Fitq10) {
            return fitq10_lin::launch_linear(st, mode, sms, w.fitq, x, rows, uintptr_t(x), out,
                                             input, input_elems, output, output_elems, workspace, workspace_bytes);
        }
#endif
        return false;
    }

#ifdef HDLAB_ENABLE_QUANT_FITQ20
    enum class FusedSwigluStatus { Ineligible, Ok, Error };

    // Fuses drafter SwiGLU + input RHT + A8 quantization directly in FP32 before mlp_down,
    // matching the FITQ 2.0 target driver (glimmer15_driver.cu) and avoiding a d_mlp_act BF16
    // round-trip. Intentional numerical contract: FP32 SwiGLU before RHT (same as target;
    // draft outputs are losslessly verified by the target model).
    // Returns Ineligible only on pre-launch eligibility checks; any post-eligibility failure
    // returns Error so GPU dispatch failures are propagated rather than masked by fallback.
    FusedSwigluStatus fitq20_swiglu_linear(cudaStream_t st, const qlinear::Weight& w,
                                           const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                           uint32_t rows, __nv_bfloat16* out) const {
        if (legacy || w.kind != qlinear::QuantKind::Fitq20) return FusedSwigluStatus::Ineligible;
        const auto& fw = w.fitq20.w;
        const uint32_t K = fw.cols, N = fw.rows;
        if (rows == 0u || !gate || !up || !out || !workspace || !fw.valid() || !fw.sign_in ||
            fw.rot_in <= 1u || fw.rot_in > 8192u || fw.a8_block_size != 128u ||
            (K % 128u) != 0u || (K % fw.rot_in) != 0u ||
            workspace_bytes < fitq20::rht_workspace_bytes(rows, K, 128u)) {
            return FusedSwigluStatus::Ineligible;
        }
        fitq20::RhtA8Rows preq{};
        Workspace ws{workspace, workspace_bytes, st};
        if (fitq20::prequant_swiglu_rht_a8(gate, up, rows, K, fw.sign_in, fw.rot_in, 128u, ws, preq) != DispatchStatus::Ok) {
            return FusedSwigluStatus::Error;
        }
        MatrixView out_v{out, uint64_t(rows) * N * 2ull, uint64_t(N) * 2ull, rows, N, 16u, Dtype::Bf16};
        if (fitq20::linear_prequant(preq, fw, out_v, st, sms,
                                    output, output_elems * sizeof(float)) != DispatchStatus::Ok) {
            return FusedSwigluStatus::Error;
        }
        return FusedSwigluStatus::Ok;
    }
#endif
};

// Host and device share this packed header. The owner table maps both
// anchor and draft rows to blocks, and src skips anchors for final norm.
struct DraftInput {
    int32_t* ids;
    uint32_t* owners;
    uint32_t* src;
    DraftBlock* blocks;

    DraftInput(int32_t* data, size_t rows)
        : ids(data), owners(reinterpret_cast<uint32_t*>(data + rows)),
          src(owners + rows), blocks(reinterpret_cast<DraftBlock*>(src + align_up(rows, 2))) {}
};

// The same layout pass sizes the arena in probe and binds its views at init.
// Ingestion and proposal run at different times on the target stream. Only
// the KV rings survive between them.
struct DraftScratch {
    uint64_t bytes{}, header_bytes{};
    uint32_t batch_rows{}, input_rows{};
    __nv_bfloat16 *d_tap_buf{}, *d_ctx_norm{}, *d_ctx_k{}, *d_ctx_v{}, *d_ctx_proj{};
    __nv_bfloat16 *d_h{}, *d_norm{}, *d_conv_in{}, *d_conv_proj{};
    __nv_bfloat16 *d_q{}, *d_k{}, *d_v{}, *d_attn_out{};
    __nv_bfloat16 *d_mlp_gate{}, *d_mlp_up{}, *d_mlp_act{}, *d_sel_h{};
    int32_t *d_block_toks{}, *d_cand_ids{};
    float* d_cand_vals{};
    DraftPick* d_picks{};
    DraftProposal* d_proposals{};

    void layout(const DFlash2Config& cfg, uint32_t slots, uint32_t rows, uint32_t win_cap,
                uint32_t verify_slots, uint8_t* base = nullptr) {
        const uint64_t h = cfg.hidden_size, kv = cfg.num_key_value_heads * cfg.head_dim;
        const uint64_t q = cfg.num_attention_heads * cfg.head_dim;
        const uint64_t ring = align_up(slots * cfg.kv_ring_bytes_per_slot(cfg.ring_capacity(win_cap)), 4096);
        uint64_t end = ring;
        auto take = [&]<class T>(T*& ptr, uint64_t count) {
            ptr = base ? reinterpret_cast<T*>(base + end) : nullptr;
            end += align_up(count * sizeof(T), 256);
        };
        // Must survive target forward, tap ingest and other slots' proposals.
        take(d_proposals, uint64_t(slots) * cfg.max_draft_k());
        const uint64_t transient = end;
        take(d_tap_buf, rows * h * cfg.num_taps());
        take(d_ctx_norm, rows * h);
        take(d_ctx_proj, rows * h);
        take(d_ctx_k, rows * kv);
        take(d_ctx_v, rows * kv);
        bytes = end;

        end = transient;
        batch_rows = uint32_t(std::min<uint64_t>(rows, uint64_t(verify_slots) * cfg.block_size));
        const uint64_t m = batch_rows;
        // Propose has one input row per slot and may exceed verify capacity.
        // Stage the full request, but bound layer scratch by the verify batch.
        input_rows = std::min(slots, rows) * cfg.block_size;
        // One upload: IDs, row owners, final-norm indices, blocks, then
        // (for host embeddings only) the gathered BF16 rows in d_norm.
        header_bytes = align_up(align_up(3ull * input_rows * sizeof(uint32_t), 8) + slots * sizeof(DraftBlock), 256);
        take(d_block_toks, header_bytes / sizeof(int32_t));
        take(d_norm, input_rows * h);
        take(d_picks, input_rows);
        take(d_h, m * h);
        take(d_conv_in, m * h); // also the output of each second convolution
        take(d_conv_proj, m * cfg.conv_proj_dim());

        // Attention, MLP and selection temporaries have disjoint lifetimes.
        const uint64_t temp = end;
        take(d_q, m * q);
        take(d_k, m * kv);
        take(d_v, m * kv);
        take(d_attn_out, m * q);
        bytes = std::max(bytes, end);
        end = temp;
        take(d_mlp_gate, m * cfg.intermediate_size);
        take(d_mlp_up, m * cfg.intermediate_size);
        take(d_mlp_act, m * cfg.intermediate_size);
        bytes = std::max(bytes, end);
        end = temp;
        take(d_sel_h, m * cfg.selector_rank);
        take(d_cand_ids, m * cfg.selector_top_k);
        take(d_cand_vals, m * cfg.selector_top_k);
        bytes = std::max(bytes, end);
    }
};

struct DFlash2Engine : DraftScratch {
    DraftLinear lctx;
    DFlash2Config cfg;
    bool loaded{false};
    uint32_t max_slots{1};
    uint32_t ring_cap{};
    uint32_t max_chunk_rows{};

    uint8_t* w_buf{};
    uint64_t w_bytes{};
    uint8_t* s_buf{}; // KV rings + scratch (single static alloc at init time)
    uint64_t s_bytes{};
    uint8_t* h_cb_buf{}; // pinned host-mapped selector codebooks (when host_codebooks=true)
    uint8_t* h_cb_dev{};
    uint64_t h_cb_bytes{};

    qlinear::Weight fc_w;
    const __nv_bfloat16* hidden_norm{};
    const __nv_bfloat16* final_norm{};
    qlinear::Weight sel_proj;
    SelectorRowsBF16 pred_cb{};
    SelectorRows8 pred_cb8{};
    SelectorRowsBF16 succ_cb{};
    SelectorRows8 succ_cb8{};
    std::vector<LayerWeights> layers;

    // BF16 ring layout (RHT uses [page][head] within each slot): [layer][2(K/V)][slot][ring_cap][n_kv][head_dim]
    __nv_bfloat16* kv_ring_base{};
    uint64_t kv_slot_stride_elems{};
    uint64_t kv_layer_stride_elems{};

    PinnedArray<uint8_t> h_input;
    PinnedArray<DraftPick> h_picks;

    struct ProposalGraph {
        uint32_t count, length;
        cudaGraphExec_t exec;
    };
    std::vector<ProposalGraph> graphs;

    void destroy_graphs() {
        for (auto& g : graphs)
            if (g.exec) cudaGraphExecDestroy(g.exec);
        graphs.clear();
    }

    // Resolve placement before the worker queries W, retaining a successful
    // mapping through init. On failure append both books to the device plan.
    void place_codebooks() {
        auto try_map = [&](uint64_t host_bytes) -> bool {
            int dev{};
            cudaDeviceProp prop{};
            h_cb_bytes = align_up(host_bytes, 4096);
            void* mapped = nullptr;
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                prop.canMapHostMemory && cudaHostAlloc(&h_cb_buf, h_cb_bytes, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&mapped, h_cb_buf, 0) == cudaSuccess) {
                h_cb_dev = static_cast<uint8_t*>(mapped);
                std::fprintf(stderr, "[DFlash2] mapped %zu bytes of codebooks in host memory\n", size_t(h_cb_bytes));
                return true;
            }
            cudaGetLastError();
            if (h_cb_buf) cudaFreeHost(h_cb_buf);
            h_cb_buf = h_cb_dev = nullptr;
            h_cb_bytes = 0;
            return false;
        };
        if (cfg.fitq && cfg.fitq->host_codebooks && cfg.fitq->host_bytes && !h_cb_buf) {
            if (try_map(cfg.fitq->host_bytes)) return;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            auto& f = *cfg.fitq;
            const auto base = align_up(f.bytes, 256);
            for (auto& entry : f.slots)
                if (entry.second.codebook) entry.second.offset += base;
            f.bytes = align_up(base + f.host_bytes, 4096);
            f.host_bytes = 0;
            f.host_codebooks = false;
#endif
        } else if (cfg.fitq20 && cfg.fitq20->host_codebooks && cfg.fitq20->host_bytes && !h_cb_buf) {
            if (try_map(cfg.fitq20->host_bytes)) return;
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            auto& f = *cfg.fitq20;
            const auto base = align_up(f.bytes, 256);
            for (auto& entry : f.slots)
                if (entry.second.codebook) entry.second.offset += base;
            f.bytes = align_up(base + f.host_bytes, 4096);
            f.host_bytes = 0;
            f.host_codebooks = false;
#endif
        }
    }

    void cleanup(bool keep_mapping = false) {
        destroy_graphs();
        h_input.reset();
        h_picks.reset();
        if (w_buf) { cudaFree(w_buf); w_buf = nullptr; }
        if (s_buf) { cudaFree(s_buf); s_buf = nullptr; }
        if (!keep_mapping && h_cb_buf) { cudaFreeHost(h_cb_buf); h_cb_buf = nullptr; h_cb_dev = nullptr; h_cb_bytes = 0; }
        w_bytes = s_bytes = 0;
        loaded = false;
    }

    uint64_t estimate_w_bytes() const {
        if (cfg.fitq) return cfg.fitq->bytes;
        if (cfg.fitq20) return cfg.fitq20->bytes;
        const uint64_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
        const uint64_t Q = uint64_t(cfg.num_attention_heads) * cfg.head_dim;
        const uint64_t KV = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
        auto mat_b = [&](uint64_t n, uint64_t k) -> uint64_t {
            if (cfg.quant_kind == qlinear::QuantKind::Bf16) return align_up(n * k * 2, 256);
            return align_up(n * (k / 2), 256) + 2ull * align_up(n * (k / cfg.quant_group_size) * 2, 256);
        };
        uint64_t wb = mat_b(H, H * cfg.num_taps()) + align_up(H * 2, 256) * 2 +
                      align_up(cfg.selector_rank * H * 2, 256) + align_up(V * cfg.selector_rank * 2, 256) * 2;
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            wb += mat_b(Q, H) + mat_b(KV, H) * 2 + mat_b(H, Q) + mat_b(I, H) * 2 + mat_b(H, I);
            wb += align_up(cfg.conv_proj_dim() * H * 2, 256) * 2 + align_up(4ull * H * 2, 256) * 2 +
                  align_up(H * 2, 256) * 2 + align_up(cfg.head_dim * 2, 256) * 2;
        }
        return align_up(wb, 4096);
    }

    uint64_t scratch_bytes(uint32_t slots, uint32_t rows, uint32_t win_cap, uint32_t verify_slots) const {
        DraftScratch scratch;
        scratch.layout(cfg, slots, rows, win_cap, verify_slots);
        return scratch.bytes;
    }

    template<class Allocate>
    bool init(const std::string& dir, uint32_t slots, uint32_t max_rows, uint32_t win_cap, uint32_t verify_slots,
              cudaStream_t st, std::string* err, Allocate allocate) {
        cleanup(true);
        struct InitRollbackGuard {
            DFlash2Engine* self;
            bool armed{true};
            ~InitRollbackGuard() { if (armed) self->cleanup(true); }
        } rollback_guard{this};
        if (!cfg.hidden_size && !DFlash2Config::load(dir, cfg, err)) return false;
        place_codebooks();
        max_slots = std::max(1u, slots);
        max_chunk_rows = std::max(16u, max_rows);
        ring_cap = cfg.ring_capacity(win_cap);

        safetensors::Checkpoint ckpt;
        if (!cfg.is_fitq() && !ckpt.open_dir(dir, {}, err)) return false;

        uint64_t wb = cfg.fitq ? cfg.fitq->bytes : (cfg.fitq20 ? cfg.fitq20->bytes : 0);
        for (const auto& [name, tv] : ckpt.tensors()) {
            (void)name;
            wb = align_up(wb, 256) + tv.nbytes;
        }
        w_bytes = align_up(wb, 4096);
        if (allocate(&w_buf, w_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc DFlash-2 weights failed";
            return false;
        }

#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (cfg.fitq) {
            try {
                cfg.fitq->upload(
                    [&](uint64_t dst, fitq10::Bytes b) {
                        return cudaMemcpy(w_buf + dst, b.data(), b.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    },
                    [&](uint64_t dst, fitq10::Bytes b) {
                        if (!h_cb_buf || dst + b.size() > h_cb_bytes) return false;
                        std::memcpy(h_cb_buf + dst, b.data(), b.size());
                        return true;
                    });
            } catch (const std::exception& e) {
                if (err) *err = e.what();
                return false;
            }
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        // Engine-local set of SM80-repacked tensors (never mutates shared cfg.fitq20 slots).
        std::unordered_set<std::string> sm80_repacked_names;
        if (cfg.fitq20) {
            if (fitq20::init_gpu() != DispatchStatus::Ok) {
                if (err) *err = "fitq20::init_gpu failed for DFlash-2 drafter";
                cleanup(true);
                return false;
            }
            const char* no_repack_env = std::getenv("HDLAB_FITQ20_NO_REPACK");
            const bool enable_sm80_repack = !(no_repack_env && no_repack_env[0] == '1');
            struct DraftRepackStage {
                uint8_t* ptr{};
                uint64_t bytes{};
                cudaStream_t s{};
                ~DraftRepackStage() {
                    if (ptr) {
                        cudaStreamSynchronize(s);
                        cudaFree(ptr);
                    }
                }
            } repack_stage{nullptr, 0ull, st};
            if (enable_sm80_repack) {
                for (uint64_t cap : {8ull << 20, 2ull << 20}) {
                    const cudaError_t cerr = cudaMalloc(reinterpret_cast<void**>(&repack_stage.ptr), cap);
                    if (cerr == cudaSuccess) {
                        repack_stage.bytes = cap;
                        break;
                    }
                    cudaGetLastError();
                    if (cerr != cudaErrorMemoryAllocation) {
                        if (err) *err = std::string("FITQ20 drafter repack staging alloc failed: ") + cudaGetErrorString(cerr);
                        cleanup(true);
                        return false;
                    }
                }
                if (!repack_stage.ptr) {
                    std::fprintf(stderr, "[DFlash2] warning: transient SM80 repack staging unavailable; falling back to canonical layout\n");
                }
            }
            try {
                cfg.fitq20->upload(
                    [&](uint64_t dst, fitq20::Bytes b) {
                        return cudaMemcpy(w_buf + dst, b.data(), b.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    },
                    [&](uint64_t dst, fitq20::Bytes b) {
                        if (!h_cb_buf || dst + b.size() > h_cb_bytes) return false;
                        std::memcpy(h_cb_buf + dst, b.data(), b.size());
                        return true;
                    },
                    [&](const std::string& tname, const fitq20::Tensor& t, const DFlash2Fitq20::Slot& slot, fitq20::Bytes raw) -> bool {
                        if (!enable_sm80_repack || !repack_stage.ptr || t.rot_in <= 1u) return false;
                        if (t.shape.size() != 2u || t.shape[0] > UINT32_MAX || t.shape[1] > UINT32_MAX) return false;
                        const uint32_t rows = static_cast<uint32_t>(t.shape[0]);
                        const uint32_t cols = static_cast<uint32_t>(t.shape[1]);
                        const uint32_t b_a8 = fitq20::resolve_a8_block_size(cols, cfg.fitq20->file.a8_block_size);
                        const fitq20::Code code = (t.kind == fitq20::Kind::Plain8) ? fitq20::Code::plain8 : t.code;
                        if (b_a8 != 128u || !fitq20::can_repack_sm80(code, rows, cols)) return false;

                        uint64_t expected = 0ull;
                        if (t.kind == fitq20::Kind::Packed) {
                            const uint64_t k_chunks = cols >> 6;
                            const uint64_t bytes_per_kc = 4ull * (rows >> 4) * fitq20::tile_words(code) * 4ull;
                            expected = k_chunks * bytes_per_kc;
                        } else if (t.kind == fitq20::Kind::Plain8) {
                            expected = uint64_t(rows) * uint64_t(cols);
                        } else {
                            return false;
                        }
                        if (raw.size() != expected || expected > slot.stage.data_bytes ||
                            slot.stage.data_off > slot.bytes || expected > slot.bytes - slot.stage.data_off ||
                            slot.offset > w_bytes || slot.stage.data_off + expected > w_bytes - slot.offset) {
                            throw std::runtime_error("FITQ20 drafter SM80 repack payload bounds mismatch: " + tname);
                        }
                        uint8_t* dst_ptr = w_buf + slot.offset + slot.stage.data_off;
                        if (t.kind == fitq20::Kind::Packed) {
                            const uint32_t k_chunks = cols >> 6;
                            const uint64_t bytes_per_kc = 4ull * (rows >> 4) * fitq20::tile_words(code) * 4ull;
                            const uint32_t max_kc = static_cast<uint32_t>(repack_stage.bytes / bytes_per_kc);
                            if (max_kc == 0u) { std::fprintf(stderr, "[DFlash2] staging (%llu B) < 1 K-strip (%llu B) for %s; using canonical layout\n", (unsigned long long)repack_stage.bytes, (unsigned long long)bytes_per_kc, tname.c_str()); return false; }
                            for (uint32_t kc = 0u; kc < k_chunks; kc += max_kc) {
                                const uint32_t cnt = std::min(max_kc, k_chunks - kc);
                                const uint64_t sb = uint64_t(cnt) * bytes_per_kc;
                                if (cudaMemcpyAsync(repack_stage.ptr, raw.data() + uint64_t(kc) * bytes_per_kc,
                                                    sb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                                    fitq20::repack_packed_kstrip_sm80(repack_stage.ptr, dst_ptr,
                                                                      code, rows, cols, kc, cnt, st) != DispatchStatus::Ok) {
                                    throw std::runtime_error("FITQ20 drafter SM80 K-strip repack failed: " + tname);
                                }
                            }
                        } else {
                            const uint32_t n_chunks = (rows + 127u) >> 7;
                            const uint64_t bytes_per_nc = 128ull * cols;
                            const uint32_t max_nc = static_cast<uint32_t>(repack_stage.bytes / bytes_per_nc);
                            if (max_nc == 0u) { std::fprintf(stderr, "[DFlash2] staging (%llu B) < 1 N-strip (%llu B) for %s; using canonical layout\n", (unsigned long long)repack_stage.bytes, (unsigned long long)bytes_per_nc, tname.c_str()); return false; }
                            for (uint32_t nc = 0u; nc < n_chunks; nc += max_nc) {
                                const uint32_t cnt = std::min(max_nc, n_chunks - nc);
                                const uint32_t rows_strip = std::min(rows - nc * 128u, cnt * 128u);
                                const uint64_t sb = uint64_t(rows_strip) * cols;
                                if (cudaMemcpyAsync(repack_stage.ptr, raw.data() + uint64_t(nc) * bytes_per_nc,
                                                    sb, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                                    fitq20::repack_plain8_nstrip_sm80(repack_stage.ptr, dst_ptr,
                                                                      rows, cols, nc, cnt, st) != DispatchStatus::Ok) {
                                    throw std::runtime_error("FITQ20 drafter SM80 plain8 repack failed: " + tname);
                                }
                            }
                        }
                        const cudaError_t sync_err = cudaStreamSynchronize(st);
                        if (sync_err != cudaSuccess) {
                            throw std::runtime_error("FITQ20 drafter SM80 repack sync failed: " + tname + ": " + cudaGetErrorString(sync_err));
                        }
                        sm80_repacked_names.insert(tname);
                        return true;
                    });
            } catch (const std::exception& e) {
                if (err) *err = e.what();
                cleanup(true);
                return false;
            }
        }
#endif
        std::unordered_map<std::string, uint8_t*> ptrs;
        uint64_t off = 0;
        for (const auto& [name, tv] : ckpt.tensors()) {
            off = align_up(off, 256);
            uint8_t* dst = w_buf + off;
            if (cudaMemcpy(dst, tv.data, tv.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (err) *err = "cudaMemcpy DFlash-2 tensor failed: " + name;
                return false;
            }
            ptrs[name] = dst;
            off += tv.nbytes;
        }

        auto matches = [&](const std::string& key, safetensors::Dtype dtype, uint64_t elements) {
            const auto* tv = ckpt.find(key);
            return tv && tv->dtype == dtype && tv->numel() == elements;
        };
        auto get_bf16 = [&](const std::string& k, uint64_t elements) -> const __nv_bfloat16* {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            if (cfg.fitq) {
                const auto& slot = cfg.fitq->slots.at(k);
                if (slot.bytes != elements * 2) return nullptr;
                return reinterpret_cast<const __nv_bfloat16*>(w_buf + slot.offset);
            }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            if (cfg.fitq20) {
                const auto& slot = cfg.fitq20->slots.at(k);
                if (!slot.is_bf16 || slot.bytes != elements * 2) return nullptr;
                const auto* base = (slot.codebook && cfg.fitq20->host_codebooks) ? h_cb_dev : w_buf;
                return reinterpret_cast<const __nv_bfloat16*>(base + slot.offset);
            }
#endif
            if (!matches(k, safetensors::Dtype::BF16, elements)) return nullptr;
            auto it = ptrs.find(k);
            return it == ptrs.end() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(it->second);
        };
        auto bind_lin = [&](const std::string& pfx, uint32_t N, uint32_t K, qlinear::Weight& w, bool force_bf16 = false) -> bool {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            if (cfg.fitq) {
                const auto& slot = cfg.fitq->slots.at(pfx + ".weight");
                w.kind = qlinear::QuantKind::Fitq10;
                w.fitq.w = slot.matrix;
                w.fitq.w.data = w_buf + slot.offset;
                return w.valid() && w.N() == N && w.K() == K;
            }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            if (cfg.fitq20) {
                const auto& slot = cfg.fitq20->slots.at(pfx + ".weight");
                const auto& t = *slot.tensor;
                uint8_t* dst = w_buf + slot.offset;
                if (slot.is_bf16) {
                    w.kind = qlinear::QuantKind::Bf16;
                    w.bf16 = {reinterpret_cast<const uint16_t*>(dst), N, K};
                    return w.valid();
                }
                fitq20::Fitq20Weight fw{};
                fw.data = dst + slot.stage.data_off;
                fw.s_row = reinterpret_cast<const float*>(dst + slot.stage.s_row_off);
                fw.sign_in = (t.rot_in > 1u)
                    ? reinterpret_cast<const uint32_t*>(w_buf + cfg.fitq20->sign_offs.at(t.sign_in)) : nullptr;
                fw.out_signs = (t.rot_out > 1u)
                    ? reinterpret_cast<const uint32_t*>(dst + slot.stage.out_signs_off) : nullptr;
                fw.rows = N;
                fw.cols = K;
                fw.code = (t.kind == fitq20::Kind::Plain8) ? fitq20::Code::plain8 : t.code;
                fw.unit = (t.kind == fitq20::Kind::Plain8) ? 1.0f : t.unit;
                fw.rot_in = t.rot_in;
                fw.rot_out = t.rot_out;
                fw.a8_block_size = (t.rot_in == 1u)
                    ? 0u : fitq20::resolve_a8_block_size(K, cfg.fitq20->file.a8_block_size);
                fw.layout = sm80_repacked_names.count(pfx + ".weight") ? 1u : 0u;
                w.kind = qlinear::QuantKind::Fitq20;
                w.fitq20.w = fw;
                return w.valid() && w.N() == N && w.K() == K;
            }
#endif
            if (force_bf16 || cfg.quant_kind == qlinear::QuantKind::Bf16) {
                const auto* data = get_bf16(pfx + ".weight", uint64_t(N) * K);
                if (!data) {
                    if (err) *err = "missing or invalid BF16 tensor: " + pfx;
                    return false;
                }
                w.kind = qlinear::QuantKind::Bf16;
                w.bf16 = {reinterpret_cast<const uint16_t*>(data), N, K};
                return true;
            }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            if (!force_bf16) {
                auto ip = ptrs.find(pfx + ".weight_packed");
                auto is = ptrs.find(pfx + ".weight_scale");
                auto io = ptrs.find(pfx + ".weight_offset");
                const uint64_t elems = uint64_t(N) * K;
                if (matches(pfx + ".weight_packed", safetensors::Dtype::U8, elems / 2) &&
                    matches(pfx + ".weight_scale", safetensors::Dtype::F16, elems / fq4::GROUP_SIZE) &&
                    matches(pfx + ".weight_offset", safetensors::Dtype::F16, elems / fq4::GROUP_SIZE)) {
                    w.kind = qlinear::QuantKind::FractionalQ4;
                    w.fq4 = {ip->second,
                             reinterpret_cast<const uint16_t*>(is->second),
                             reinterpret_cast<const uint16_t*>(io->second), N, K};
                    return true;
                }
            }
#else
            (void)force_bf16;
#endif
            if (err) *err = "missing DFlash-2 weight: " + pfx;
            return false;
        };

        const uint32_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
        const uint32_t Q = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t CP = cfg.conv_proj_dim();
        const uint32_t R = cfg.selector_rank;

        auto bind_book = [&](const std::string& name, SelectorRowsBF16& bf, SelectorRows8& plain) {
            const uint64_t count = uint64_t(V) * R;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            if (cfg.fitq) {
                const auto& slot = cfg.fitq->slots.at(name);
                const auto* base = (slot.codebook && cfg.fitq->host_codebooks) ? h_cb_dev : w_buf;
                const auto* data = base + slot.offset;
                plain = {reinterpret_cast<const int8_t*>(data), reinterpret_cast<const float*>(data + count)};
                return true;
            }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            if (cfg.fitq20) {
                const auto& slot = cfg.fitq20->slots.at(name);
                const auto* base = (slot.codebook && cfg.fitq20->host_codebooks) ? h_cb_dev : w_buf;
                const auto* data = base + slot.offset;
                if (slot.is_rows8) {
                    const uint64_t scale_off = (count + 3ull) & ~3ull;
                    plain = {reinterpret_cast<const int8_t*>(data), reinterpret_cast<const float*>(data + scale_off)};
                    return true;
                }
                bf.values = reinterpret_cast<const __nv_bfloat16*>(data);
                return bf.values != nullptr;
            }
#endif
#if !defined(HDLAB_ENABLE_QUANT_FITQ10) && !defined(HDLAB_ENABLE_QUANT_FITQ20)
            (void)plain;
#endif
            bf.values = get_bf16(name, count);
            return bf.values != nullptr;
        };
        if (!bind_lin("fc", H, H * cfg.num_taps(), fc_w) ||
            !(hidden_norm = get_bf16("hidden_norm.weight", H)) ||
            !(final_norm = get_bf16("norm.weight", H)) ||
            !bind_lin("candidate_selector.hidden_projection", R, H, sel_proj, true) ||
            !bind_book("candidate_selector.predecessor_codebook", pred_cb, pred_cb8) ||
            !bind_book("candidate_selector.successor_codebook", succ_cb, succ_cb8)) {
            if (err && err->empty()) *err = "missing top-level DFlash-2 tensor";
            return false;
        }
        layers.resize(cfg.num_hidden_layers);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            if (!(lw.input_norm = get_bf16(p + "input_layernorm.weight", H)) ||
                !(lw.post_attn_norm = get_bf16(p + "post_attention_layernorm.weight", H)) ||
                !(lw.attn_conv_base = get_bf16(p + "attention_conv.base_kernel", 4ull * H)) ||
                !bind_lin(p + "attention_conv.kernel_projection", CP, H, lw.attn_conv_proj, true) ||
                !(lw.mlp_conv_base = get_bf16(p + "mlp_conv.base_kernel", 4ull * H)) ||
                !bind_lin(p + "mlp_conv.kernel_projection", CP, H, lw.mlp_conv_proj, true) ||
                !bind_lin(p + "self_attn.q_proj", Q, H, lw.q_proj) ||
                !bind_lin(p + "self_attn.k_proj", KV, H, lw.k_proj) ||
                !bind_lin(p + "self_attn.v_proj", KV, H, lw.v_proj) ||
                !bind_lin(p + "self_attn.o_proj", H, Q, lw.o_proj) ||
                !(lw.q_norm = get_bf16(p + "self_attn.q_norm.weight", cfg.head_dim)) ||
                !(lw.k_norm = get_bf16(p + "self_attn.k_norm.weight", cfg.head_dim)) ||
                !bind_lin(p + "mlp.gate_proj", I, H, lw.mlp_gate) ||
                !bind_lin(p + "mlp.up_proj", I, H, lw.mlp_up) ||
                !bind_lin(p + "mlp.down_proj", H, I, lw.mlp_down)) {
                if (err && err->empty()) *err = "missing DFlash-2 layer tensor: " + p;
                return false;
            }
        }

        // Single preallocated KV ring + scratch arena
        kv_slot_stride_elems = uint64_t(ring_cap) * cfg.num_key_value_heads * kv_row_bytes(cfg.kv_format) / 2;
        kv_layer_stride_elems = uint64_t(max_slots) * kv_slot_stride_elems;
        s_bytes = scratch_bytes(max_slots, max_chunk_rows, win_cap, verify_slots);
        if (allocate(&s_buf, s_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc DFlash-2 scratch/KV failed";
            return false;
        }
        kv_ring_base = reinterpret_cast<__nv_bfloat16*>(s_buf);
        layout(cfg, max_slots, max_chunk_rows, win_cap, verify_slots, s_buf);
        if (!h_input.allocate(header_bytes) || !h_picks.allocate(input_rows)) return false;
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        loaded = true;
        rollback_guard.armed = false;
        return true;
    }

    int32_t tap_slot_for_layer(uint32_t layer_idx) const {
        for (size_t i = 0; i < cfg.capture_layer_zero.size(); ++i) {
            if (cfg.capture_layer_zero[i] == layer_idx) return int32_t(i);
        }
        return -1;
    }

    // Ingest num_rows committed taps from first_row at positions d_positions[0..num_rows-1]
    // into slot_id drafter sliding KV ring.
    bool ingest_context(cudaStream_t st,
                        uint32_t slot_id,
                        const uint32_t* d_positions,
                        uint32_t num_rows,
                        uint32_t first_row,
                        std::string* err = nullptr,
                        DFlash2Trace* trace = nullptr) {
        if (!loaded || slot_id >= max_slots || !num_rows || num_rows > ring_cap ||
            num_rows > max_chunk_rows || first_row > max_chunk_rows - num_rows) return false;
        const auto* taps = d_tap_buf + size_t(first_row) * cfg.hidden_size * cfg.num_taps();
        return ingest_context_batched<false>(st, taps, d_positions, nullptr, num_rows, err, {}, slot_id, trace);
    }

    // BF16 changes its K reduction at 2 and 32 rows. Group accepted
    // spans by their original dispatch so batching preserves rounding.
    struct ProjectionRows {
        uint32_t gemv{}, decode{};
        static unsigned group(uint32_t rows) { return rows <= 2 ? 0 : rows <= 32 ? 1 : 2; }
    };

    template<bool Batched = true>
    bool ingest_context_batched(cudaStream_t st, const __nv_bfloat16* taps,
                                const uint32_t* d_positions, const uint32_t* slot_ids,
                                uint32_t num_rows, std::string* err, ProjectionRows groups, uint32_t slot_id = 0,
                                DFlash2Trace* trace = nullptr) {
        if (!loaded || !num_rows || num_rows > max_chunk_rows || (Batched && !slot_ids)) return false;
        const uint32_t H = cfg.hidden_size;
        const uint32_t tap_k = H * cfg.num_taps();
        auto project = [&](const qlinear::Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y) {
            if (!Batched || w.kind != qlinear::QuantKind::Bf16)
                return lctx.linear(st, w, x, num_rows, y);
            const auto* weights = reinterpret_cast<const __nv_bfloat16*>(w.bf16.data);
            const uint32_t n = w.N(), k = w.K();
            if (groups.gemv) {
                const dim3 grid((n + 3) / 4, (groups.gemv + 1) / 2);
                bf16_lin::bf16_gemv_vec_kernel<2, 1, __nv_bfloat16><<<grid, 128, 0, st>>>(
                    weights, x, y, groups.gemv, n, k);
                x += size_t(groups.gemv) * k;
                y += size_t(groups.gemv) * n;
            }
            if (groups.decode) {
                const dim3 grid((n + 31) / 32, (groups.decode + 15) / 16);
                bf16_tc::detail::decode<__nv_bfloat16, false, false><<<grid, 128, 0, st>>>(
                    weights, nullptr, x, groups.decode, n, k, y, bf16_tc::detail::Batch{});
                x += size_t(groups.decode) * k;
                y += size_t(groups.decode) * n;
            }
            const uint32_t rest = num_rows - groups.gemv - groups.decode;
            return !rest || lctx.linear(st, w, x, rest, y);
        };
        if (!project(fc_w, taps, d_ctx_proj)) {
            if (err) *err = "dflash2 fc failed";
            return false;
        }
        rmsnorm_standard_indexed_kernel<<<num_rows, 256, 0, st>>>(
            d_ctx_norm, d_ctx_proj, hidden_norm, nullptr, num_rows, H, cfg.rms_norm_eps);
        if (trace && trace->on_tensor) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            trace->on_tensor("tap_concat", taps + size_t(num_rows - 1) * tap_k, tap_k, false);
            trace->on_tensor("ctx_proj_norm", d_ctx_norm + size_t(num_rows - 1) * H, H, false);
        }

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            const qlinear::MultiTarget kv[] = {{&lw.k_proj, d_ctx_k}, {&lw.v_proj, d_ctx_v}};
            if (((Batched && lw.k_proj.kind == qlinear::QuantKind::Bf16) || !lctx.legacy ||
                 !lctx.legacy->try_fused_multi(st, kv, 2, d_ctx_norm, num_rows, nullptr, true)) &&
                (!project(lw.k_proj, d_ctx_norm, d_ctx_k) || !project(lw.v_proj, d_ctx_norm, d_ctx_v))) {
                if (err) *err = "dflash2 ctx kv proj failed";
                return false;
            }
            __nv_bfloat16* layer_kv = kv_ring_base + size_t(l) * 2ull * kv_layer_stride_elems;
            const uint32_t warps = num_rows * cfg.num_key_value_heads;
            auto store = [&]<bool Rht>() {
                dflash2_ctx_store_kv_batched_kernel<Rht, Batched><<<(warps + 7u) / 8u, 256, 0, st>>>(
                    d_ctx_k, d_ctx_v, lw.k_norm, d_positions, slot_id, slot_ids, layer_kv,
                    num_rows, cfg.num_key_value_heads, ring_cap,
                    kv_slot_stride_elems, kv_layer_stride_elems,
                    cfg.rms_norm_eps, cfg.rope_theta);
            };
            if (cfg.kv_format == KvFormat::RhtInt8Kv) store.template operator()<true>();
            else store.template operator()<false>();
        }
        return cudaGetLastError() == cudaSuccess;
    }

    DraftBlock proposal_block(const SlotStepDescC& d, int32_t anchor, uint32_t row,
                              const int32_t* stops, bool exact) const {
        const auto& a = d.sampler;
        DraftBlock block{d.slot_id, uint32_t(d.committed_pos), row, 1 + d.draft_k,
                         anchor, uint32_t(a.logprobs_requested)};
        block.output_count = d.draft_k;
        // On proposal only, verify_kind is either kDdtreeMode or a bitset of branch starts.
        block.roots = d.verify_kind;
        if (block.roots && block.roots != kDdtreeMode) {
            uint32_t longest = 0, start = 0;
            for (uint32_t i = 1; i <= d.draft_k; ++i) {
                if (i == d.draft_k || (block.roots & (1u << i))) {
                    longest = std::max(longest, i - start);
                    start = i;
                }
            }
            block.length = longest + 1;
        }
        if (!exact && a.temperature > 0 && cfg.selector_top_k <= 16 && a.stop_count <= 16) {
            block.draft_temp = double(a.temperature) * draft_temperature_scale();
            block.draft_seed = a.rng_seed;
            block.draft_rng_offset = a.rng_offset;
            block.stop_count = a.stop_count;
            if (a.stop_count) std::copy_n(stops + a.stop_start, a.stop_count, block.stops);
        }
        return block;
    }

    template<class Embed>
    bool propose_block(cudaStream_t st, Embed embed, const qlinear::Weight& target_lm_head,
                       float* target_logits, uint32_t max_logit_rows, DraftBlock block,
                       std::string* err, DFlash2Trace* trace) {
        const auto anchor_id = block.anchor;
        const auto draft_k = block.length - 1;
        if (!loaded || block.slot_id >= max_slots || uint32_t(anchor_id) >= cfg.vocab_size ||
            !draft_k || draft_k > cfg.max_draft_k()) return false;
        const uint32_t M = 1u + draft_k;
        auto* h_blk = reinterpret_cast<int32_t*>(h_input.data());
        h_blk[0] = anchor_id;
        std::fill_n(h_blk + 1, draft_k, int32_t(cfg.mask_token_id));
        if (!embed(h_blk, d_block_toks, M, d_norm, 0)) return false;
        return run_blocks<false>(st, target_lm_head, target_logits, max_logit_rows, M, 1,
                                 block, {}, nullptr, d_norm, d_picks,
                                 block.confidence, err, trace) && download(st, block.output_count);
    }

    // Capture only the device computation. Tokens, gathered embeddings and
    // all request-dependent fields are staged on the same stream before replay.
    template<class Note, class QueryMem>
    bool prepare_graphs(cudaStream_t st, const qlinear::Weight& head, float* logits,
                        uint32_t logit_rows, uint32_t limit, uint64_t headroom, Note note,
                        std::string* err, QueryMem query_mem, uint64_t min_free_bytes = (64ull << 20)) {
        const DraftInput device(d_block_toks, input_rows);
        // Priority order for tight VRAM headroom: capture single-slot (n=1) adaptive lengths
        // first (limit+1, 16, 8, 4, 2, then remaining ascending), then multi-slot batches (n>1).
        std::vector<uint32_t> len_order;
        len_order.reserve(limit);
        auto push_len = [&](uint32_t v) {
            if (v < 2u || v > limit + 1u) return;
            for (uint32_t x : len_order) if (x == v) return;
            len_order.push_back(v);
        };
        push_len(limit + 1u);
        push_len(16u);
        push_len(8u);
        push_len(4u);
        push_len(2u);
        for (uint32_t v = 2u; v <= limit + 1u; ++v) {
            push_len(v);
        }
        // Returns: 1 = captured, 2 = low headroom / OOM (stop capturing), 0 = hard error.
        auto capture_shape = [&](uint32_t n, uint32_t len) -> int {
            size_t free_bytes = 0, total_bytes = 0;
            if (!query_mem(free_bytes, total_bytes)) {
                if (err) *err = "draft graph memory query failed";
                return 0;
            }
            if (free_bytes < min_free_bytes + headroom) {
                std::fprintf(stderr,
                             "glimmer15: low local VRAM headroom (%.1f MiB), remaining draft shapes use eager\n",
                             double(free_bytes) / 1048576.0);
                return 2;
            }
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            auto status = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (status == cudaSuccess) {
                const bool ok = run_blocks<true>(st, head, logits, logit_rows, n * len, n, {},
                    {device.blocks, device.owners}, device.src, d_norm, d_picks, false, err, nullptr);
                status = cudaStreamEndCapture(st, &graph);
                if (ok && status == cudaSuccess) {
                    note();
                    status = cudaGraphInstantiate(&exec, graph, 0);
                }
                if (graph) cudaGraphDestroy(graph);
                if (!ok && status == cudaSuccess) return 0;
                if (status == cudaSuccess) status = cudaGraphUpload(exec, st);
                if (status == cudaSuccess) status = cudaStreamSynchronize(st);
            }
            if (status != cudaSuccess) {
                if (exec) cudaGraphExecDestroy(exec);
                if (status == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    if (err) err->clear();
                    std::fprintf(stderr, "glimmer15: draft graph OOM, remaining shapes use eager\n");
                    return 2;
                }
                if (err) *err = std::string("draft graph setup failed: ") + cudaGetErrorString(status);
                return 0;
            }
            graphs.push_back({n, len, exec});
            return 1;
        };
        for (uint32_t len : len_order) {
            const uint32_t cap = std::min(max_slots, batch_rows / len);
            if (cap < 1u) continue;
            const int rc = capture_shape(1u, len);
            if (rc == 0) return false;
            if (rc == 2) return true;
        }
        for (uint32_t len : len_order) {
            const uint32_t cap = std::min(max_slots, batch_rows / len);
            for (uint32_t n = 2u; n <= cap; n = std::min(n * 2u, cap)) {
                const int rc = capture_shape(n, len);
                if (rc == 0) return false;
                if (rc == 2) return true;
                if (n == cap) break;
            }
        }
        return true;
    }

    template<class Note>
    bool prepare_graphs(cudaStream_t st, const qlinear::Weight& head, float* logits,
                        uint32_t logit_rows, uint32_t limit, uint64_t headroom, Note note, std::string* err) {
        return prepare_graphs(
            st, head, logits, logit_rows, limit, headroom, note, err,
            [](size_t& f, size_t& t) { return cudaMemGetInfo(&f, &t) == cudaSuccess; });
    }

    // The driver has validated the slot ranges, anchors and draft depths.
    template<class Embed>
    bool propose_blocks(cudaStream_t st, Embed embed, const qlinear::Weight& target_lm_head,
                        float* target_logits, uint32_t max_logit_rows, const SlotStepDescC* slots,
                        const int32_t* anchors, uint32_t count, const int32_t* stops, bool exact, std::string* err) {
        if (!loaded || !count || count > std::min(max_slots, max_chunk_rows)) return false;
        const DraftInput host(reinterpret_cast<int32_t*>(h_input.data()), input_rows);
        const DraftInput device(d_block_toks, input_rows);
        uint32_t M = 0, K = 0, outputs = 0, first_row = 0, first_slot = 0;
        bool uniform = true;
        for (uint32_t s = 0; s < count; ++s) {
            const auto& d = slots[s];
            const int32_t anchor = anchors[d.row_start];
            auto& block = host.blocks[s];
            block = proposal_block(d, anchor, 0, stops, exact);
            block.output_start = outputs;
            outputs += d.draft_k;
            if (outputs > input_rows) return false;
            const uint32_t len = block.length;
            if (M - first_row + len > batch_rows) {
                first_row = M;
                first_slot = s;
            }
            const uint32_t local = M - first_row;
            block.row_start = local;
            uniform &= len == host.blocks[0].length;
            host.ids[M] = anchor;
            std::fill_n(host.ids + M + 1, len - 1, int32_t(cfg.mask_token_id));
            std::fill_n(host.owners + M, len, s - first_slot);
            for (uint32_t j = 1; j < len; ++j) host.src[K++] = local + j;
            M += len;
        }
        if (uniform && !first_row) {
            for (const auto& g : graphs) {
                if (g.length != host.blocks[0].length || g.count < count) continue;
                // Append independent blocks with empty context. Never extend
                // a real block: attention within each block is bidirectional.
                for (uint32_t s = count; s < g.count; ++s) {
                    const uint32_t row = s * g.length;
                    host.blocks[s] = {0, 0, row, g.length, 0, 0};
                    std::fill_n(host.ids + row, g.length, 0);
                    std::fill_n(host.owners + row, g.length, s);
                    for (uint32_t j = 1; j < g.length; ++j) host.src[row - s + j - 1] = row + j;
                }
                return embed(host.ids, device.ids, g.count * g.length, d_norm, header_bytes) &&
                       cudaGraphLaunch(g.exec, st) == cudaSuccess && download(st, outputs);
            }
        }
        if (!embed(host.ids, device.ids, M, d_norm, header_bytes)) return false;

        // All verify-sized plans take one pass. Larger proposal-only plans
        // reuse the same scratch at block boundaries. Only the consumed
        // prefix of the embedding buffer may be overwritten by norms.
        first_row = 0;
        for (uint32_t s = 0; s < count; ) {
            first_slot = s;
            do { ++s; } while (s < count && host.blocks[s].row_start != 0);
            const auto& last = host.blocks[s - 1];
            const uint32_t rows = last.row_start + last.length;
            const uint32_t out = first_row - first_slot;
            const DraftBatch batch{device.blocks + first_slot, device.owners + first_row};
            if (!run_blocks<true>(st, target_lm_head, target_logits, max_logit_rows, rows, s - first_slot,
                                  {}, batch, device.src + out, d_norm + size_t(first_row) * cfg.hidden_size,
                                  d_picks, false, err, nullptr)) return false;
            first_row += rows;
        }
        return download(st, outputs);
    }

    template<bool Batched>
    bool run_blocks(cudaStream_t st, const qlinear::Weight& target_lm_head, float* target_logits,
                    uint32_t max_logit_rows, uint32_t M, uint32_t count, DraftBlock single,
                    DraftBatch batch, const uint32_t* draft_rows, const __nv_bfloat16* embeddings,
                    DraftPick* picks, bool confidence, std::string* err, DFlash2Trace* trace) {
        const uint32_t total_k = M - count;
        const uint32_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
        const uint32_t ng = cfg.num_conv_groups();
        const uint32_t gs = cfg.conv_group_size;
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));

        auto* d_proj_out = d_conv_in;
        if (cudaMemcpyAsync(d_h, embeddings, size_t(M) * H * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            if (err) *err = "dflash2 raw_embed copy failed";
            return false;
        }

        const dim3 conv_grid((H + 255u) / 256u, M);
        const uint32_t qk_warps = M * (cfg.num_attention_heads + cfg.num_key_value_heads);
        const dim3 attn_grid(cfg.num_attention_heads, M);

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            // Attention block
            rmsnorm_standard_indexed_kernel<<<M, 256, 0, st>>>(d_norm, d_h, lw.input_norm, nullptr, M, H, cfg.rms_norm_eps);
            if (!lctx.linear(st, lw.attn_conv_proj, d_norm, M, d_conv_proj)) {
                if (err) *err = "dflash2 attn_conv_proj failed";
                return false;
            }
            dflash2_grouped_conv_kernel<Batched><<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.attn_conv_base, d_conv_in, M, H, ng, gs, 0u, batch);

            const qlinear::MultiTarget qkv[] = {{&lw.q_proj, d_q}, {&lw.k_proj, d_k}, {&lw.v_proj, d_v}};
            bool fused = lctx.legacy && lctx.legacy->try_fused_multi(st, qkv, 3, d_conv_in, M, nullptr, true);
#if defined(HDLAB_ENABLE_QUANT_FITQ10) && HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            if constexpr (Batched) {
                if (count > 1 && !lctx.legacy) fused = lctx.fused_qkv(st, qkv, d_conv_in, M);
            }
#endif
            if (!fused && (!lctx.linear(st, lw.q_proj, d_conv_in, M, d_q) ||
                           !lctx.linear(st, lw.k_proj, d_conv_in, M, d_k) ||
                           !lctx.linear(st, lw.v_proj, d_conv_in, M, d_v))) {
                if (err) *err = "dflash2 qkv failed";
                return false;
            }
            dflash2_qk_norm_rope_kernel<Batched><<<(qk_warps + 7u) / 8u, 256, 0, st>>>(
                d_q, d_k, lw.q_norm, lw.k_norm, single.pos0, M,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rms_norm_eps, cfg.rope_theta, batch);

            __nv_bfloat16* layer_kv = kv_ring_base + size_t(l) * 2ull * kv_layer_stride_elems;
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                const RhtAttention a{d_q, nullptr, layer_kv, nullptr, nullptr, nullptr,
                                     cfg.num_attention_heads, cfg.num_key_value_heads, ring_cap, cfg.sliding_window,
                                     kv_layer_stride_elems, kv_slot_stride_elems, attn_scale, nullptr,
                                     d_k, d_v, single.slot_id, single.pos0};
                rht_attention_kernel<false, false, __nv_bfloat16, true, Batched><<<attn_grid, 128, 0, st>>>(
                    a, d_attn_out, nullptr, batch);
            } else {
                dflash2_attn_kernel<Batched><<<attn_grid, 256, 0, st>>>(
                    d_q, d_k, d_v, layer_kv, d_attn_out, single.slot_id, single.pos0, M,
                    cfg.num_attention_heads, cfg.num_key_value_heads, ring_cap, cfg.sliding_window,
                    kv_slot_stride_elems, kv_layer_stride_elems, attn_scale, batch);
            }

            if (!lctx.linear(st, lw.o_proj, d_attn_out, M, d_norm)) {
                if (err) *err = "dflash2 o_proj failed";
                return false;
            }
            dflash2_grouped_conv_kernel<Batched><<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.attn_conv_base, d_proj_out, M, H, ng, gs, 1u, batch);
            dflash2_res_add_kernel<<<uint32_t((uint64_t(M) * H + 255ull) / 256ull), 256, 0, st>>>(
                d_h, d_proj_out, uint64_t(M) * H);

            // MLP block
            rmsnorm_standard_indexed_kernel<<<M, 256, 0, st>>>(d_norm, d_h, lw.post_attn_norm, nullptr, M, H, cfg.rms_norm_eps);
            if (!lctx.linear(st, lw.mlp_conv_proj, d_norm, M, d_conv_proj)) {
                if (err) *err = "dflash2 mlp_conv_proj failed";
                return false;
            }
            dflash2_grouped_conv_kernel<Batched><<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.mlp_conv_base, d_conv_in, M, H, ng, gs, 0u, batch);
            bool down_done = false;
            if (!lctx.legacy ||
                !lctx.legacy->try_fused_gate_up_swiglu(st, lw.mlp_gate, lw.mlp_up, d_conv_in, M, d_mlp_act,
                                                       nullptr, /*prefer_stream32=*/true)) {
                if (!lctx.linear(st, lw.mlp_gate, d_conv_in, M, d_mlp_gate) ||
                    !lctx.linear(st, lw.mlp_up, d_conv_in, M, d_mlp_up)) {
                    if (err) *err = "dflash2 mlp gate/up failed";
                    return false;
                }
#ifdef HDLAB_ENABLE_QUANT_FITQ20
                if (lw.mlp_down.kind == qlinear::QuantKind::Fitq20) {
                    const auto fst = lctx.fitq20_swiglu_linear(st, lw.mlp_down, d_mlp_gate, d_mlp_up, M, d_norm);
                    if (fst == DraftLinear::FusedSwigluStatus::Error) {
                        if (err) *err = "dflash2 fused swiglu+mlp_down failed";
                        return false;
                    }
                    down_done = (fst == DraftLinear::FusedSwigluStatus::Ok);
                }
#endif
                if (!down_done) {
                    const uint64_t ti = uint64_t(M) * I;
                    swiglu_kernel<<<uint32_t((ti + 255ull) / 256ull), 256, 0, st>>>(d_mlp_gate, d_mlp_up, d_mlp_act, ti);
                }
            }
            if (!down_done) {
                if (!lctx.linear(st, lw.mlp_down, d_mlp_act, M, d_norm)) {
                    if (err) *err = "dflash2 mlp_down failed";
                    return false;
                }
            }
            dflash2_grouped_conv_kernel<Batched><<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.mlp_conv_base, d_proj_out, M, H, ng, gs, 1u, batch);
            dflash2_res_add_kernel<<<uint32_t((uint64_t(M) * H + 255ull) / 256ull), 256, 0, st>>>(
                d_h, d_proj_out, uint64_t(M) * H);

            if (trace && trace->on_tensor && l == 0) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                trace->on_tensor("d_l0_out", d_h + size_t(M - 1) * H, H, false);
            }
        }
        rmsnorm_standard_indexed_kernel<<<total_k, 256, 0, st>>>(
            d_norm, Batched ? d_h : d_h + H, final_norm, draft_rows, total_k, H, cfg.rms_norm_eps);

        if (trace && trace->on_tensor) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            trace->on_tensor("d_final_norm", d_norm + size_t(total_k - 1) * H, H, false);
        }
        for (uint32_t first = 0; first < total_k; ) {
            const uint32_t n = std::min(max_logit_rows, total_k - first);
            if (!n || !lctx.linear(st, target_lm_head, d_norm + size_t(first) * H, n, target_logits)) {
                if (err) *err = "dflash2 lm_head failed";
                return false;
            }
            const size_t offset = size_t(first) * cfg.selector_top_k;
            if (V == 202048 && cfg.selector_top_k == 16 &&
                H * sizeof(*d_h) >= tile_count * 16 * sizeof(DraftWinner)) {
                auto* tiles = reinterpret_cast<DraftWinner*>(d_h);
                dflash2_topk_tiles<false><<<dim3(tile_count,n),512,0,st>>>(
                    target_logits,tiles,nullptr,nullptr);
                dflash2_topk_tiles<true><<<dim3(1,n),128,0,st>>>(
                    nullptr,tiles,d_cand_ids+offset,d_cand_vals+offset);
            } else {
                dflash2_topk_kernel<<<n,512,0,st>>>(
                    target_logits,d_cand_ids+offset,d_cand_vals+offset,n,V,cfg.selector_top_k);
            }
            first += n;
        }
        if (!lctx.linear(st, sel_proj, d_norm, total_k, d_sel_h)) {
            if (err) *err = "dflash2 selector hidden_proj failed";
            return false;
        }
        auto walk = [&]<class Rows>(Rows pred, Rows succ) {
            dflash2_selector_walk_kernel<Rows, Batched><<<count, 256, 0, st>>>(
                d_cand_ids, d_cand_vals, d_sel_h, pred, succ,
                single.anchor, cfg.selector_top_k, cfg.selector_rank, picks, confidence, batch,
                single, d_proposals, cfg.max_draft_k());
        };
        const bool use_cb8 = (cfg.quant_kind == qlinear::QuantKind::Fitq10) ||
                             (cfg.fitq20 && cfg.fitq20->codebooks_u8);
        if (use_cb8) walk(pred_cb8, succ_cb8);
        else walk(pred_cb, succ_cb);
        if (trace && trace->on_tensor) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            if (trace->on_ids) trace->on_ids("cand_ids", d_cand_ids, uint64_t(total_k) * cfg.selector_top_k);
            trace->on_tensor("unary_logits", d_cand_vals, uint64_t(total_k) * cfg.selector_top_k, true);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool download(cudaStream_t st, uint32_t total_k) {
        return cudaMemcpyAsync(h_picks.data(), d_picks, total_k * sizeof(DraftPick),
                               cudaMemcpyDeviceToHost, st) == cudaSuccess &&
               cudaStreamSynchronize(st) == cudaSuccess;
    }
};

} // namespace hdlab::glimmer15::dflash2
