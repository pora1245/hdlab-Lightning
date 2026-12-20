#pragma once

#include "models/muse_glimmer15/glimmer15_dflash2.hpp"
#include "models/muse_glimmer15/glimmer15_driver.hpp"
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include "quant/linear_backend.hpp"
#include "quant/safetensors/safetensors.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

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
//    pos within block is m (since M <= block_size).
__global__ __launch_bounds__(256, 4)
void dflash2_grouped_conv_kernel(const __nv_bfloat16* __restrict__ h_in,
                                 const __nv_bfloat16* __restrict__ delta_all,
                                 const __nv_bfloat16* __restrict__ base_all,
                                 __nv_bfloat16* __restrict__ h_out,
                                 uint32_t M,
                                 uint32_t H,
                                 uint32_t ng,
                                 uint32_t gs,
                                 uint32_t side) {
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
    if (m >= 1u) {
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
template<bool Rht>
__global__ __launch_bounds__(256, Rht ? 2 : 4)
void dflash2_ctx_store_kv_kernel(const __nv_bfloat16* __restrict__ k_in,
                                 const __nv_bfloat16* __restrict__ v_in,
                                 const __nv_bfloat16* __restrict__ k_norm_w,
                                 const uint32_t* __restrict__ positions,
                                 uint32_t slot_id,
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
                                 float theta) {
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
    apply_half_rope_128(v, lane, pos0 + row, theta);
    #pragma unroll
    for (int i = 0; i < 4; ++i) buf[lane * 4u + i] = __float2bfloat16_rn(v[i]);
}

// 4) Non-causal bidirectional sliding GQA attention for DFlash-2 query block (M <= 16).
//    grid = (n_q, M), block = 256 (8 warps).
//    Each query row qrow at pos = pos0 + qrow attends to:
//      - committed context KV ring positions p in [max(0, pos - win + 1) .. pos0 - 1]
//      - ALL query-block positions b in [0 .. M - 1] (bidirectional!)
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
                         float scale) {
    const uint32_t qh = blockIdx.x;
    const uint32_t qr = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kvh = qh / (n_q / n_kv);

    const uint32_t q_pos = pos0 + qr;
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
            const uint32_t b = t - ctx_len;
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

// Greedy walk over the selector logits conditioned on the preceding choice.
template<class Rows>
__global__ __launch_bounds__(256, 1)
void dflash2_selector_walk_kernel(const int32_t* __restrict__ cand_ids,
                                  const float* __restrict__ unary_vals,
                                  const __nv_bfloat16* __restrict__ sel_h,
                                  Rows pred_cb,
                                  Rows succ_cb,
                                  int32_t anchor_id,
                                  uint32_t S,
                                  uint32_t K,
                                  uint32_t R,
                                  int32_t* __restrict__ out_draft_ids,
                                  float* __restrict__ log_confidence) {
    const uint32_t tid = threadIdx.x;
    __shared__ float sm_red[8];
    __shared__ int32_t sm_prev_tok;

    if (tid == 0) sm_prev_tok = anchor_id;
    __syncthreads();

    for (uint32_t s = 0; s < S; ++s) {
        const int32_t ptok = sm_prev_tok;
        const size_t h_off = size_t(s) * R;
        float best_score = -1e30f;
        float mass = 0.0f;
        int32_t best_c = 0;
        for (uint32_t c = 0; c < K; ++c) {
            const int32_t ctok = cand_ids[size_t(s) * K + c];
            float dot = 0.0f;
            for (uint32_t r = tid; r < R; r += 256u) {
                const float pv = pred_cb.at(ptok, R, r);
                const float hv = __bfloat162float(sel_h[h_off + r]);
                const float sv = succ_cb.at(ctok, R, r);
                dot += (pv * hv) * sv;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const uint32_t warp = tid >> 5;
            const uint32_t lane = tid & 31u;
            if (lane == 0) sm_red[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float val = (lane < 8u) ? sm_red[lane] : 0.0f;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
                if (lane == 0) {
                    const float sc = unary_vals[size_t(s) * K + c] + val;
                    // Optional confidence is normalized over the selector shortlist.
                    if (log_confidence) {
                        const float peak = fmaxf(sc, best_score);
                        mass = mass * __expf(best_score - peak) + __expf(sc - peak);
                    }
                    if (sc > best_score) { best_score = sc; best_c = int32_t(c); }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t chosen = cand_ids[size_t(s) * K + best_c];
            out_draft_ids[s] = chosen;
            if (log_confidence) log_confidence[s] = -__logf(mass);
            sm_prev_tok = chosen;
        }
        __syncthreads();
    }
}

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
    fitq10::Mode mode{};
    unsigned sms{};
    float* input{};
    uint64_t input_elems{};
    float* output{};
    uint64_t output_elems{};
    void* workspace{};
    uint64_t workspace_bytes{};

    template<class Out>
    bool linear(cudaStream_t st, const qlinear::Weight& w, const __nv_bfloat16* x,
                uint32_t rows, Out* out) const {
        if (legacy) return legacy->linear(st, w, x, rows, out);
        return w.kind == qlinear::QuantKind::Fitq10 &&
               fitq10_lin::launch_linear(st, mode, sms, w.fitq, x, rows, uintptr_t(x), out,
                                        input, input_elems, output, output_elems, workspace, workspace_bytes);
    }
};

struct DFlash2Engine {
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

    // Preallocated scratch (zero post-seal allocs)
    __nv_bfloat16* d_tap_buf{};        // [max_chunk_rows, num_taps * H]
    __nv_bfloat16* d_ctx_norm{};       // [max_chunk_rows, H]
    __nv_bfloat16* d_ctx_k{};          // [max_chunk_rows, n_kv * D]
    __nv_bfloat16* d_ctx_v{};          // [max_chunk_rows, n_kv * D]
    __nv_bfloat16* d_blocks{};         // Per slot: hidden, norm, conv input, output, conv projection
    uint64_t hidden_stride{}, block_stride{}; // BF16 elements
    __nv_bfloat16* d_q{};              // [16, n_q * D]
    __nv_bfloat16* d_k{};              // [16, n_kv * D]
    __nv_bfloat16* d_v{};              // [16, n_kv * D]
    __nv_bfloat16* d_attn_out{};       // [16, n_q * D]
    __nv_bfloat16* d_mlp_gate{};       // [16, I]
    __nv_bfloat16* d_mlp_up{};         // [16, I]
    __nv_bfloat16* d_mlp_act{};        // [16, I]
    __nv_bfloat16* d_sel_h{};          // [16, R]
    float* d_logits{};                 // [16, V]
    int32_t* d_cand_ids{};             // [16, top_k]
    float* d_log_confidence{};
    float* d_cand_vals{};              // [16, top_k]
    int32_t* d_draft_ids{};            // [16]
    int32_t* d_block_toks{};           // [16]
    __nv_bfloat16* d_ctx_proj{};       // [max_chunk_rows, H]

    void cleanup() {
        if (w_buf) { cudaFree(w_buf); w_buf = nullptr; }
        if (s_buf) { cudaFree(s_buf); s_buf = nullptr; }
        w_bytes = s_bytes = 0;
        loaded = false;
    }

    uint64_t estimate_w_bytes() const {
        if (cfg.fitq) return cfg.fitq->bytes;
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

    uint64_t scratch_bytes(uint32_t slots, uint32_t rows, uint32_t win_cap) const {
        const uint64_t h = cfg.hidden_size;
        const uint64_t q = cfg.num_attention_heads * cfg.head_dim;
        const uint64_t kv = cfg.num_key_value_heads * cfg.head_dim;
        auto block = [](uint64_t cols) { return align_up(16ull * cols * 2, 256); };
        return align_up(slots * cfg.kv_ring_bytes_per_slot(cfg.ring_capacity(win_cap)), 4096) +
               align_up(rows * cfg.num_taps() * h * 2, 256) +
               2 * (align_up(rows * h * 2, 256) + align_up(rows * kv * 2, 256)) +
               slots * (4 * block(h) + block(cfg.conv_proj_dim())) +
               2 * (block(q) + block(kv)) + 3 * block(cfg.intermediate_size) + block(cfg.selector_rank) +
               block(2ull * cfg.vocab_size) + 2 * block(2ull * cfg.selector_top_k) + 768;
    }

    template<class Allocate>
    bool init(const std::string& dir, uint32_t slots, uint32_t max_rows, uint32_t win_cap,
              cudaStream_t st, std::string* err, Allocate allocate) {
        cleanup();
        if (!cfg.hidden_size && !DFlash2Config::load(dir, cfg, err)) return false;
        max_slots = std::max(1u, slots);
        max_chunk_rows = std::max(16u, max_rows);
        ring_cap = cfg.ring_capacity(win_cap);

        safetensors::Checkpoint ckpt;
        if (!cfg.fitq && !ckpt.open_dir(dir, {}, err)) return false;

        uint64_t wb = cfg.fitq ? cfg.fitq->bytes : 0;
        for (const auto& [name, tv] : ckpt.tensors()) {
            (void)name;
            wb = align_up(wb, 256) + tv.nbytes;
        }
        w_bytes = align_up(wb, 4096);
        if (allocate(&w_buf, w_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc DFlash-2 weights failed";
            return false;
        }

        if (cfg.fitq) {
            try {
                cfg.fitq->upload([&](uint64_t dst, fitq10::Bytes b) {
                    return cudaMemcpy(w_buf + dst, b.data(), b.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                });
            } catch (const std::exception& e) {
                if (err) *err = e.what();
                return false;
            }
        }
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
            if (cfg.fitq) {
                const auto& slot = cfg.fitq->slots.at(k);
                if (slot.bytes != elements * 2) return nullptr;
                return reinterpret_cast<const __nv_bfloat16*>(w_buf + slot.offset);
            }
            if (!matches(k, safetensors::Dtype::BF16, elements)) return nullptr;
            auto it = ptrs.find(k);
            return it == ptrs.end() ? nullptr : reinterpret_cast<const __nv_bfloat16*>(it->second);
        };
        auto bind_lin = [&](const std::string& pfx, uint32_t N, uint32_t K, qlinear::Weight& w, bool force_bf16 = false) -> bool {
            if (cfg.fitq) {
                const auto& slot = cfg.fitq->slots.at(pfx + ".weight");
                w.kind = qlinear::QuantKind::Fitq10;
                w.fitq.w = slot.matrix;
                w.fitq.w.data = w_buf + slot.offset;
                return w.valid() && w.N() == N && w.K() == K;
            }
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
            if (cfg.fitq) {
                const auto* data = w_buf + cfg.fitq->slots.at(name).offset;
                plain = {reinterpret_cast<const int8_t*>(data), reinterpret_cast<const float*>(data + count)};
                return true;
            }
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
        const uint64_t kv_bytes = uint64_t(cfg.num_hidden_layers) * 2ull * kv_layer_stride_elems * 2ull;
        const uint64_t tap_b = align_up(uint64_t(max_chunk_rows) * cfg.num_taps() * H * 2ull, 256);
        const uint64_t ctx_norm_b = align_up(uint64_t(max_chunk_rows) * H * 2ull, 256);
        const uint64_t ctx_kv_b = align_up(uint64_t(max_chunk_rows) * KV * 2ull, 256);
        const uint64_t blk_h_b = align_up(16ull * H * 2ull, 256);
        const uint64_t blk_q_b = align_up(16ull * Q * 2ull, 256);
        const uint64_t blk_kv_b = align_up(16ull * KV * 2ull, 256);
        const uint64_t blk_cp_b = align_up(16ull * CP * 2ull, 256);
        const uint64_t blk_i_b = align_up(16ull * I * 2ull, 256);
        const uint64_t blk_r_b = align_up(16ull * R * 2ull, 256);
        const uint64_t logits_b = align_up(16ull * V * 4ull, 256);
        const uint64_t cand_i_b = align_up(16ull * cfg.selector_top_k * 4ull, 256);
        const uint64_t cand_v_b = align_up(16ull * cfg.selector_top_k * 4ull, 256);

        hidden_stride = blk_h_b / sizeof(__nv_bfloat16);
        block_stride = 4 * hidden_stride + blk_cp_b / sizeof(__nv_bfloat16);
        const uint64_t blocks_b = max_slots * block_stride * sizeof(__nv_bfloat16);
        s_bytes = scratch_bytes(max_slots, max_chunk_rows, win_cap);
        if (allocate(&s_buf, s_bytes) != cudaSuccess) {
            if (err) *err = "cudaMalloc DFlash-2 scratch/KV failed";
            return false;
        }
        uint8_t* p = s_buf;
        auto take = [&](uint64_t n) { uint8_t* r = p; p += align_up(n, 256); return r; };
        kv_ring_base = reinterpret_cast<__nv_bfloat16*>(p); p += align_up(kv_bytes, 4096);
        d_tap_buf    = reinterpret_cast<__nv_bfloat16*>(take(tap_b));
        d_ctx_norm   = reinterpret_cast<__nv_bfloat16*>(take(ctx_norm_b));
        d_ctx_k      = reinterpret_cast<__nv_bfloat16*>(take(ctx_kv_b));
        d_ctx_v      = reinterpret_cast<__nv_bfloat16*>(take(ctx_kv_b));
        d_blocks     = reinterpret_cast<__nv_bfloat16*>(take(blocks_b));
        d_q          = reinterpret_cast<__nv_bfloat16*>(take(blk_q_b));
        d_attn_out   = reinterpret_cast<__nv_bfloat16*>(take(blk_q_b));
        d_k          = reinterpret_cast<__nv_bfloat16*>(take(blk_kv_b));
        d_v          = reinterpret_cast<__nv_bfloat16*>(take(blk_kv_b));
        d_mlp_gate   = reinterpret_cast<__nv_bfloat16*>(take(blk_i_b));
        d_mlp_up     = reinterpret_cast<__nv_bfloat16*>(take(blk_i_b));
        d_mlp_act    = reinterpret_cast<__nv_bfloat16*>(take(blk_i_b));
        d_sel_h      = reinterpret_cast<__nv_bfloat16*>(take(blk_r_b));
        d_logits     = reinterpret_cast<float*>(take(logits_b));
        d_cand_ids   = reinterpret_cast<int32_t*>(take(cand_i_b));
        d_cand_vals  = reinterpret_cast<float*>(take(cand_v_b));
        d_draft_ids  = reinterpret_cast<int32_t*>(take(256));
        d_log_confidence = reinterpret_cast<float*>(take(256));
        d_block_toks = reinterpret_cast<int32_t*>(take(256));
        d_ctx_proj   = reinterpret_cast<__nv_bfloat16*>(take(ctx_norm_b));
        if (uint64_t(p - s_buf) != s_bytes) {
            if (err) *err = "DFlash-2 scratch layout mismatch";
            return false;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        loaded = true;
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
        const uint32_t H = cfg.hidden_size;
        const uint32_t tap_k = H * cfg.num_taps();
        // fc: [num_rows, 5*H] -> [num_rows, H], then hidden_norm
        const auto* taps = d_tap_buf + size_t(first_row) * tap_k;
        if (!lctx.linear(st, fc_w, taps, num_rows, d_ctx_proj)) {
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
            if ((!lctx.legacy || !lctx.legacy->try_fused_multi(st, kv, 2, d_ctx_norm, num_rows)) &&
                (!lctx.linear(st, lw.k_proj, d_ctx_norm, num_rows, d_ctx_k) ||
                 !lctx.linear(st, lw.v_proj, d_ctx_norm, num_rows, d_ctx_v))) {
                if (err) *err = "dflash2 ctx kv proj failed";
                return false;
            }
            __nv_bfloat16* layer_kv = kv_ring_base + size_t(l) * 2ull * kv_layer_stride_elems;
            const uint32_t warps = num_rows * cfg.num_key_value_heads;
            auto store = [&]<bool Rht>() {
                dflash2_ctx_store_kv_kernel<Rht><<<(warps + 7u) / 8u, 256, 0, st>>>(
                    d_ctx_k, d_ctx_v, lw.k_norm, d_positions, slot_id, layer_kv,
                    num_rows, cfg.num_key_value_heads, ring_cap,
                    kv_slot_stride_elems, kv_layer_stride_elems,
                    cfg.rms_norm_eps, cfg.rope_theta);
            };
            if (cfg.kv_format == KvFormat::RhtInt8Kv) store.template operator()<true>();
            else store.template operator()<false>();
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Parallel DFlash-2 block draft: predicts draft_k tokens starting at pos0+1.
    // Writes draft_k token IDs to device d_draft_ids (and optionally host_draft_out).
    template<class Embed>
    bool propose_block(cudaStream_t st, Embed embed,
                       const qlinear::Weight& target_lm_head,
                       uint32_t slot_id,
                       int32_t anchor_id,
                       uint32_t pos0,
                       uint32_t draft_k,
                       int32_t* host_draft_out,
                       float* host_confidence,
                       std::string* err = nullptr,
                       DFlash2Trace* trace = nullptr) {
        if (!loaded || slot_id >= max_slots || uint32_t(anchor_id) >= cfg.vocab_size || draft_k == 0 || draft_k > cfg.max_draft_k()) return false;
        const uint32_t M = 1u + draft_k;
        const uint32_t H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
        const uint32_t ng = cfg.num_conv_groups();
        const uint32_t gs = cfg.conv_group_size;
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));

        auto* d_h = d_blocks + slot_id * block_stride;
        auto* d_norm = d_h + hidden_stride;
        auto* d_conv_in = d_norm + hidden_stride;
        auto* d_proj_out = d_conv_in + hidden_stride;
        auto* d_conv_proj = d_proj_out + hidden_stride;
        int32_t h_blk[16];
        h_blk[0] = anchor_id;
        for (uint32_t i = 1; i < M; ++i) h_blk[i] = int32_t(cfg.mask_token_id);
        if (!embed(h_blk, d_block_toks, M, d_norm)) return false;
        rmsnorm_weightless_kernel<<<M, 256, 0, st>>>(d_h, d_norm, M, H, 1e-5f);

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
            dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.attn_conv_base, d_conv_in, M, H, ng, gs, 0u);

            const qlinear::MultiTarget qkv[] = {{&lw.q_proj, d_q}, {&lw.k_proj, d_k}, {&lw.v_proj, d_v}};
            if ((!lctx.legacy || !lctx.legacy->try_fused_multi(st, qkv, 3, d_conv_in, M)) &&
                (!lctx.linear(st, lw.q_proj, d_conv_in, M, d_q) ||
                 !lctx.linear(st, lw.k_proj, d_conv_in, M, d_k) ||
                 !lctx.linear(st, lw.v_proj, d_conv_in, M, d_v))) {
                if (err) *err = "dflash2 qkv failed";
                return false;
            }
            dflash2_qk_norm_rope_kernel<<<(qk_warps + 7u) / 8u, 256, 0, st>>>(
                d_q, d_k, lw.q_norm, lw.k_norm, pos0, M,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rms_norm_eps, cfg.rope_theta);

            __nv_bfloat16* layer_kv = kv_ring_base + size_t(l) * 2ull * kv_layer_stride_elems;
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                const RhtAttention a{d_q, nullptr, layer_kv, nullptr, nullptr, nullptr,
                                     cfg.num_attention_heads, cfg.num_key_value_heads, ring_cap, cfg.sliding_window,
                                     kv_layer_stride_elems, kv_slot_stride_elems, attn_scale, nullptr,
                                     d_k, d_v, slot_id, pos0};
                rht_attention_kernel<false, false, __nv_bfloat16, true><<<attn_grid, 128, 0, st>>>(
                    a, d_attn_out, nullptr);
            } else {
                dflash2_attn_kernel<<<attn_grid, 256, 0, st>>>(
                    d_q, d_k, d_v, layer_kv, d_attn_out, slot_id, pos0, M,
                    cfg.num_attention_heads, cfg.num_key_value_heads, ring_cap, cfg.sliding_window,
                    kv_slot_stride_elems, kv_layer_stride_elems, attn_scale);
            }

            if (!lctx.linear(st, lw.o_proj, d_attn_out, M, d_norm)) {
                if (err) *err = "dflash2 o_proj failed";
                return false;
            }
            dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.attn_conv_base, d_proj_out, M, H, ng, gs, 1u);
            dflash2_res_add_kernel<<<uint32_t((uint64_t(M) * H + 255ull) / 256ull), 256, 0, st>>>(
                d_h, d_proj_out, uint64_t(M) * H);

            // MLP block
            rmsnorm_standard_indexed_kernel<<<M, 256, 0, st>>>(d_norm, d_h, lw.post_attn_norm, nullptr, M, H, cfg.rms_norm_eps);
            if (!lctx.linear(st, lw.mlp_conv_proj, d_norm, M, d_conv_proj)) {
                if (err) *err = "dflash2 mlp_conv_proj failed";
                return false;
            }
            dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.mlp_conv_base, d_conv_in, M, H, ng, gs, 0u);
            if (!lctx.legacy ||
                !lctx.legacy->try_fused_gate_up_swiglu(st, lw.mlp_gate, lw.mlp_up, d_conv_in, M, d_mlp_act)) {
                if (!lctx.linear(st, lw.mlp_gate, d_conv_in, M, d_mlp_gate) ||
                    !lctx.linear(st, lw.mlp_up, d_conv_in, M, d_mlp_up)) {
                    if (err) *err = "dflash2 mlp gate/up failed";
                    return false;
                }
                const uint64_t ti = uint64_t(M) * I;
                swiglu_kernel<<<uint32_t((ti + 255ull) / 256ull), 256, 0, st>>>(d_mlp_gate, d_mlp_up, d_mlp_act, ti);
            }
            if (!lctx.linear(st, lw.mlp_down, d_mlp_act, M, d_norm)) {
                if (err) *err = "dflash2 mlp_down failed";
                return false;
            }
            dflash2_grouped_conv_kernel<<<conv_grid, 256, 0, st>>>(
                d_norm, d_conv_proj, lw.mlp_conv_base, d_proj_out, M, H, ng, gs, 1u);
            dflash2_res_add_kernel<<<uint32_t((uint64_t(M) * H + 255ull) / 256ull), 256, 0, st>>>(
                d_h, d_proj_out, uint64_t(M) * H);

            if (trace && trace->on_tensor && l == 0) {
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                trace->on_tensor("d_l0_out", d_h + size_t(M - 1) * H, H, false);
            }
        }
        // Final norm on rows 1..draft_k
        rmsnorm_standard_indexed_kernel<<<draft_k, 256, 0, st>>>(
            d_norm, d_h + H, final_norm, nullptr, draft_k, H, cfg.rms_norm_eps);

        if (trace && trace->on_tensor) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            trace->on_tensor("d_final_norm", d_norm + size_t(draft_k - 1) * H, H, false);
        }
        // Target lm_head on rows 1..draft_k -> raw FP32 logits (no softcap, multiplier=1.0)
        if (!lctx.linear(st, target_lm_head, d_norm, draft_k, d_logits)) {
            if (err) *err = "dflash2 lm_head failed";
            return false;
        }
        dflash2_topk_kernel<<<draft_k, 512, 0, st>>>(
            d_logits, d_cand_ids, d_cand_vals, draft_k, V, cfg.selector_top_k);
        if (!lctx.linear(st, sel_proj, d_norm, draft_k, d_sel_h)) {
            if (err) *err = "dflash2 selector hidden_proj failed";
            return false;
        }
        auto walk = [&]<class Rows>(Rows pred, Rows succ) {
            dflash2_selector_walk_kernel<Rows><<<1, 256, 0, st>>>(
                d_cand_ids, d_cand_vals, d_sel_h, pred, succ,
                anchor_id, draft_k, cfg.selector_top_k, cfg.selector_rank,
                d_draft_ids, host_confidence ? d_log_confidence : nullptr);
        };
        if (cfg.fitq) walk(pred_cb8, succ_cb8);
        else walk(pred_cb, succ_cb);
        if (trace && trace->on_tensor) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            if (trace->on_ids) trace->on_ids("cand_ids", d_cand_ids, uint64_t(draft_k) * cfg.selector_top_k);
            trace->on_tensor("unary_logits", d_cand_vals, uint64_t(draft_k) * cfg.selector_top_k, true);
        }
        if (host_confidence && cudaMemcpyAsync(host_confidence, d_log_confidence, draft_k * sizeof(float),
                                                cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        if (host_draft_out) {
            if (cudaMemcpyAsync(host_draft_out, d_draft_ids, draft_k * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) return false;
        }
        return cudaGetLastError() == cudaSuccess;
    }
};

} // namespace hdlab::glimmer15::dflash2
