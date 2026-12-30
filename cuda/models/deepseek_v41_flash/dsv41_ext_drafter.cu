#include "dsv41_yarn.hpp"
// SPDX-License-Identifier: Apache-2.0
#include "dsv41_ext_drafter.hpp"
#include "quant/bf16/bf16_linear.cuh"
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <stdexcept>

namespace hdlab::dsv41 {

ExtDrafterRank ExtDrafterCheckpoint::load_rank(void *arena, uint64_t bytes, ExtTargetHead target) const {
    return stage_rank(arena, bytes, [](void *dst, const void *src, size_t n) {
        auto rc = cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }, target);
}

namespace {
using BF = __nv_bfloat16;
using Status = DispatchStatus;

__global__ void dsv41_ext_fuse_taps_kernel(ExtDraftInput in, unsigned taps, unsigned h, uint16_t *out) {
    unsigned row = blockIdx.x;
    size_t rows = in.batch * in.k;
    for (unsigned i = threadIdx.x; i < taps * h; i += blockDim.x) {
        size_t tap = i / h;
        size_t src = in.broadcast_taps ? tap * in.batch + row / in.k : tap * rows + row;
        out[size_t(row) * taps * h + i] = in.taps[src * h + i % h];
    }
}

__global__ void residual(uint16_t *x, const uint16_t *delta, unsigned d) {
    size_t base = size_t(blockIdx.x) * d;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        size_t i = base + j;
        x[i] = quant::to_bf16(quant::from_bf16(x[i]) + quant::from_bf16(delta[i]));
    }
}

__global__ void normalize(const uint16_t *x, const uint16_t *scale, unsigned d, float eps, uint16_t *y) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ Reduce::TempStorage temp;
    __shared__ float inv;
    size_t base = size_t(blockIdx.x) * d;
    float sum = 0;
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x) {
        float val = quant::from_bf16(x[base + j]);
        sum += val * val;
    }
    sum = Reduce(temp).Sum(sum);
    if (!threadIdx.x) inv = rsqrtf(sum / d + eps);
    __syncthreads();
    for (unsigned j = threadIdx.x; j < d; j += blockDim.x)
        y[base + j] = quant::to_bf16(quant::from_bf16(x[base + j]) * inv * quant::from_bf16(scale[j]));
}

// One warp per query/head. No KV traffic between requests or ranks.
__global__ void attend(const uint16_t *q, const uint16_t *key, const uint16_t *v, uint16_t *y,
                       unsigned d, unsigned heads, unsigned k, bool causal) {
    __shared__ float scores[8][64];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned head = blockIdx.x * 8 + warp, row = blockIdx.y;
    if (head >= heads) return;
    const unsigned width = d / heads, count = causal ? row % k + 1 : k;
    const size_t base = size_t(row - row % k) * d + head * width;
    const size_t query = size_t(row) * d + head * width;
    float peak = -CUDART_INF_F;
    for (unsigned t = 0; t < count; ++t) {
        float dot = 0;
        for (unsigned j = lane; j < width; j += 32)
            dot += quant::from_bf16(q[query + j]) * quant::from_bf16(key[base + size_t(t) * d + j]);
        for (int shift = 16; shift; shift /= 2) dot += __shfl_down_sync(~0u, dot, shift);
        if (!lane) {
            scores[warp][t] = dot * rsqrtf(float(width));
            peak = fmaxf(peak, scores[warp][t]);
        }
    }
    peak = __shfl_sync(~0u, peak, 0);
    __syncwarp();
    float sum = 0;
    for (unsigned t = lane; t < count; t += 32) {
        float p = expf(scores[warp][t] - peak);
        scores[warp][t] = p;
        sum += p;
    }
    for (int shift = 16; shift; shift /= 2) sum += __shfl_down_sync(~0u, sum, shift);
    sum = __shfl_sync(~0u, sum, 0);
    __syncwarp();
    for (unsigned j = lane; j < width; j += 32) {
        float acc = 0;
        for (unsigned t = 0; t < count; ++t)
            acc += scores[warp][t] * quant::from_bf16(v[base + size_t(t) * d + j]);
        y[query + j] = quant::to_bf16(acc / sum);
    }
}

// Pre-rotated target keys already contain the YaRN tail. Normalize and
// rotate only draft Q/K. Slot starts are device inputs, never graph constants.
__global__ void draft_qk(uint16_t *q, uint16_t *key, const ExtMlaContext *contexts, unsigned k,
                         unsigned heads, float eps, YarnFrequencies freq) {
    unsigned j = 2*threadIdx.x, row = blockIdx.x / heads;
    auto a = (blockIdx.y ? key : q) + size_t(blockIdx.x)*512;
    float x = quant::from_bf16(a[j]), y = quant::from_bf16(a[j+1]);
    using Reduce = cub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float inv;
    float sum = Reduce(storage).Sum(x*x+y*y);
    if (!j) inv = rsqrtf(sum/512+eps);
    __syncthreads();
    x *= inv;
    y *= inv;
    float co = 1, sn = 0;
    if (j >= 448) yarn_pair(freq.f[1][(j-448)/2],contexts[row/k].start+row%k,co,sn);
    a[j] = quant::to_bf16(x*co-y*sn);
    a[j+1] = quant::to_bf16(x*sn+y*co);
}

// One CTA per query/head, eight parallel score warps. Both sources
// participate in a single softmax. No materialized KV or per-call allocation.
__global__ void attend_sparse(const uint16_t *q, const uint16_t *key, const uint16_t *v, uint16_t *y,
                              unsigned d, unsigned k, const ExtMlaContext *contexts, unsigned plane) {
    __shared__ float scores[576], query[512], peak, mass;
    using Reduce = cub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage storage;
    unsigned row = blockIdx.y, j = threadIdx.x, lane = j%32;
    size_t offset = size_t(row)*d + blockIdx.x*512, base = offset - (row%k)*d;
    const auto ctx = contexts[row/k];
    for (unsigned u = j; u < 512; u += 256) query[u] = quant::from_bf16(q[offset+u]);
    __syncthreads();
    for (unsigned t = j/32; t < k+512; t += 8) {
        int id = t < k ? 0 : ctx.selected(plane,t-k);
        float dot = 0;
        if (id >= 0) {
#pragma unroll 1
            for (unsigned u = lane; u < 512; u += 32)
                dot += query[u] * (t < k ? quant::from_bf16(key[base+t*d+u]) : ctx.value(id,u));
            for (int i = 16; i; i >>= 1) dot += __shfl_down_sync(~0u,dot,i);
        }
        if (!lane) scores[t] = id < 0 ? -CUDART_INF_F : dot * rsqrtf(512.f);
    }
    __syncthreads();
    float high = -CUDART_INF_F;
    for (unsigned t = j; t < k+512; t += 256) high = fmaxf(high,scores[t]);
    high = Reduce(storage).Reduce(high,cuda::maximum<>());
    if (!j) peak = high;
    __syncthreads();
    float sum = 0;
    for (unsigned t = j; t < k+512; t += 256) sum += (scores[t] = expf(scores[t]-peak));
    sum = Reduce(storage).Sum(sum);
    if (!j) mass = sum;
    __syncthreads();
    float a = 0, b = 0;
    for (unsigned t = 0; t < k; ++t) {
        a += scores[t]*quant::from_bf16(v[base+t*d+j]);
        b += scores[t]*quant::from_bf16(v[base+t*d+j+256]);
    }
    for (unsigned t = 0; t < 512; ++t) {
        int id = ctx.selected(plane,t);
        if (id >= 0) {
            a += scores[k+t]*ctx.value(id,j);
            b += scores[k+t]*ctx.value(id,j+256);
        }
    }
    y[offset+j] = quant::to_bf16(a/mass);
    y[offset+j+256] = quant::to_bf16(b/mass);
}

__global__ void swiglu(uint16_t *gate, const uint16_t *up, unsigned width) {
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        size_t i = size_t(blockIdx.x) * width + j;
        float g = quant::from_bf16(gate[i]);
        gate[i] = quant::to_bf16(g / (1.f + expf(-g)) * quant::from_bf16(up[i]));
    }
}

__global__ void predecessor(const int *anchors, const ExtDraftStep *steps, unsigned k, unsigned t,
                            const uint16_t *table, unsigned vocab, unsigned rank, uint16_t *dst) {
    unsigned b = blockIdx.x;
    unsigned token = t ? steps[b * k + t - 1].tokens[0] : anchors[b];
    for (unsigned j = threadIdx.x; j < rank; j += blockDim.x)
        dst[size_t(b) * rank + j] = token < vocab ? table[size_t(token) * rank + j] : 0;
}

struct Entry {
    float value;
    int id;
};
struct Best {
    __device__ Entry operator()(Entry a, Entry b) const {
        return a.value > b.value || (a.value == b.value && a.id < b.id) ? a : b;
    }
};

// A thread owns one sorted list. On each reduction only the winning list
// advances. A second pass merges up to 256 vocabulary tiles per row.
__device__ void merge_lists(const Entry *list, ExtDraftStep *out) {
    using Reduce = cub::BlockReduce<Entry, 256>;
    __shared__ Reduce::TempStorage temp;
    __shared__ Entry winner;
    unsigned cursor = 0;
    for (unsigned j = 0; j < 16; ++j) {
        Entry best = Reduce(temp).Reduce(list[cursor], Best{});
        if (!threadIdx.x) {
            winner = best;
            out->tokens[j] = best.id == INT_MAX ? -1 : best.id;
            out->logits[j] = best.value;
        }
        __syncthreads();
        if (list[cursor].id == winner.id) ++cursor;
        __syncthreads();
    }
}

__global__ void dsv41_ext_markov_step_kernel(const float *base, const float *bias, unsigned vocab,
                                              unsigned offset, unsigned cols, unsigned stride, unsigned t,
                                              ExtDraftStep *tiles) {
    const unsigned b = blockIdx.y, row = b * stride + t;
    __shared__ Entry lists[256][16];
    Entry* list = lists[threadIdx.x];
    for (unsigned i = 0; i < 16; ++i) list[i] = {-CUDART_INF_F, INT_MAX};
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < cols; j += gridDim.x * blockDim.x) {
        float value = base[size_t(row) * cols + j];
        if (bias) value += bias[size_t(b) * vocab + offset + j];
        Entry e{isnan(value) ? -CUDART_INF_F : value, int(offset + j)};
        int pos = 15;
        if (Best{}(e, list[pos]).id != e.id) continue;
        while (pos && Best{}(e, list[pos - 1]).id == e.id) {
            list[pos] = list[pos - 1];
            --pos;
        }
        list[pos] = e;
    }
    merge_lists(list, tiles + size_t(b) * gridDim.x + blockIdx.x);
}

__global__ void finish_top(const ExtDraftStep *tiles, unsigned count, unsigned stride, unsigned t,
                           ExtDraftStep *out) {
    __shared__ Entry lists[256][16];
    Entry* list = lists[threadIdx.x];
    for (unsigned j = 0; j < 16; ++j) {
        list[j] = {-CUDART_INF_F, INT_MAX};
        if (threadIdx.x < count) {
            const auto &src = tiles[size_t(blockIdx.x) * count + threadIdx.x];
            if (src.tokens[j] >= 0) list[j] = {src.logits[j], src.tokens[j]};
        }
    }
    merge_lists(list, out + blockIdx.x * stride + t);
}

__global__ void dsv41_ext_confidence_kernel(const float *scores, float threshold, unsigned k, ExtDraftOutput out) {
    unsigned t = threadIdx.x, row = blockIdx.x * k + t;
    float p = t < k && scores ? 1.f / (1.f + expf(-scores[row])) : 1.f;
    if (t < k) out.steps[row].confidence = p;
    unsigned length = __reduce_min_sync(~0u, t < k && !(p >= threshold) ? t : k);
    __shared__ unsigned first;
    if (!t) first = length;
    __syncthreads();
    if (t == 32) out.lengths[blockIdx.x] = min(first, length);
}

template<class T>
Status project(const ExtMatrix &matrix, const uint16_t *input, unsigned m, T *out,
               Workspace ws, unsigned sms, const uint16_t *up = nullptr) {
    auto stream = static_cast<cudaStream_t>(ws.stream);
    using Output = std::conditional_t<sizeof(T) == 2, BF, float>;
    if (matrix.bf16) {
        bool ok = bf16_lin::launch_linear(stream, sms, {matrix.bf16, matrix.rows, matrix.cols},
                                          reinterpret_cast<const BF *>(input), m, reinterpret_cast<Output *>(out));
        return ok ? Status::Ok : Status::Invalid;
    }
    const auto &w = matrix.fq;
    MatrixView x{const_cast<uint16_t *>(input), 2ull * m * w.cols, 2ull * w.cols, m, w.cols, 16, Dtype::Bf16};
    MatrixView y{out, sizeof(T) * size_t(m) * w.rows, sizeof(T) * size_t(w.rows), m, w.rows, 16,
                 sizeof(T) == 2 ? Dtype::Bf16 : Dtype::F32};
    fitq20::RhtA8Rows a{};
    auto status = up ? fitq20::prequant_swiglu_rht_a8(input, up, m, w.cols, w.sign_in, w.rot_in,
                                                      w.a8_block_size, ws, a)
                     : fitq20::prequant_rht_a8(x, w.sign_in, w.rot_in, w.a8_block_size, ws, a);
    if (status != Status::Ok) return status;
    auto used = fitq20::rht_workspace_bytes(m, w.cols, w.a8_block_size);
    return fitq20::linear_prequant(a, w, y, ws.stream, sms, static_cast<uint8_t *>(ws.data) + used,
                                    ws.bytes - used);
}

Status propose(DrafterKind kind, const ExtDrafterRank &r, ExtDraftInput in, ExtDraftOutput out,
               Workspace ws, unsigned sms, const ExtMlaContext *context) {
    if (r.config.kind != kind || !ext_detail::valid_input(r, in, context) || !out.steps || !out.lengths)
        return Status::Invalid;
    if (!ws.data || uintptr_t(ws.data) % 256 || ws.bytes < r.workspace_bytes(in.batch, in.k))
        return Status::Capacity;
    const auto &c = r.config;
    const unsigned m = in.batch * in.k, d = c.draft_hidden_size;
    const unsigned heads = c.num_attention_heads;
    auto st = static_cast<cudaStream_t>(ws.stream);
    ext_detail::Scratch s(r, in.batch, in.k, ws);
    auto linear = [&](const ExtMatrix &w, const uint16_t *x, auto *y, const uint16_t *up = nullptr) {
        return project(w, x, m, y, s.linear, sms, up);
    };
    auto norm = [&](const ExtMatrix &w) {
        normalize<<<m, 256, 0, st>>>(s.hidden, w.bf16, d, c.rms_norm_eps, s.norm);
    };
    dsv41_ext_fuse_taps_kernel<<<m, 256, 0, st>>>(in, c.target_layer_ids.size(), c.hidden_size, s.features);
    auto rc = linear(r.fc, s.features, s.hidden);
    if (rc != Status::Ok) return rc;
    if (in.seeds) residual<<<m, 256, 0, st>>>(s.hidden, in.seeds, d);
    for (auto &l : r.layers) {
        norm(l.input_norm);
        if ((rc = linear(l.q, s.norm, s.q)) != Status::Ok ||
            (rc = linear(l.k, s.norm, s.key)) != Status::Ok ||
            (rc = linear(l.v, s.norm, s.v)) != Status::Ok) return rc;
        if (c.sparse_mla) {
            static const auto freq = yarn_frequencies();
            draft_qk<<<dim3(m*heads,2),256,0,st>>>(s.q,s.key,context,in.k,heads,c.rms_norm_eps,freq);
            attend_sparse<<<dim3(heads,m),256,0,st>>>(s.q,s.key,s.v,s.norm,d,in.k,context,
                                                       unsigned(&l-r.layers.data()));
        } else attend<<<dim3((heads + 7) / 8, m), 256, 0, st>>>(s.q, s.key, s.v, s.norm, d, heads, in.k,
                                                         kind == DrafterKind::Eagle3);
        if ((rc = linear(l.o, s.norm, s.q)) != Status::Ok) return rc;
        residual<<<m, 256, 0, st>>>(s.hidden, s.q, d);
        norm(l.post_norm);
        if ((rc = linear(l.gate, s.norm, s.gate)) != Status::Ok ||
            (rc = linear(l.up, s.norm, s.up)) != Status::Ok) return rc;
        bool fused = l.down.fq.data && l.down.fq.a8_block_size == 128;
        if (!fused) swiglu<<<m, 256, 0, st>>>(s.gate, s.up, c.intermediate_size);
        if ((rc = linear(l.down, s.gate, s.q, fused ? s.up : nullptr)) != Status::Ok) return rc;
        residual<<<m, 256, 0, st>>>(s.hidden, s.q, d);
    }
    norm(r.norm);
    if (s.confidence && (rc = linear(r.confidence, s.norm, s.confidence)) != Status::Ok) return rc;
    auto *last = s.norm;
    if (r.output_proj.rows) {
        if ((rc = linear(r.output_proj, s.norm, s.features)) != Status::Ok) return rc;
        last = s.features;
    }
    if ((rc = linear(r.head.weight, last, s.logits)) != Status::Ok) return rc;

    // Only the predecessor chain is sequential. With no Markov head all
    // batch * k rows are selected by the same two launches.
    unsigned stride = c.markov_rank ? in.k : 1, rows = m / stride;
    for (unsigned t = 0; t < stride; ++t) {
        if (c.markov_rank) {
            predecessor<<<rows, 128, 0, st>>>(in.anchors, out.steps, stride, t, r.markov_embed.bf16,
                                              c.vocab_size, c.markov_rank, s.predecessor);
            rc = project(r.markov_head, s.predecessor, rows, s.bias, s.linear, sms);
            if (rc != Status::Ok) return rc;
        }
        dsv41_ext_markov_step_kernel<<<dim3(s.tiles, rows), 256, 0, st>>>(
            s.logits, s.bias, c.vocab_size, r.head.offset, r.head.weight.rows, stride, t, s.partials);
        finish_top<<<rows, 256, 0, st>>>(s.partials, s.tiles, stride, t, out.steps);
    }
    dsv41_ext_confidence_kernel<<<in.batch, 64, 0, st>>>(s.confidence, in.confidence_cutoff, in.k, out);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
}
} // namespace

DispatchStatus eagle3_propose_rank(const ExtDrafterRank &r, const ExtDraftInput &in, ExtDraftOutput out,
                                   Workspace ws, unsigned sms, const ExtMlaContext *context) {
    return propose(DrafterKind::Eagle3, r, in, out, ws, sms, context);
}
DispatchStatus dflash2_propose_rank(const ExtDrafterRank &r, const ExtDraftInput &in, ExtDraftOutput out,
                                    Workspace ws, unsigned sms, const ExtMlaContext *context) {
    return propose(DrafterKind::DFlash2, r, in, out, ws, sms, context);
}
} // namespace hdlab::dsv41
