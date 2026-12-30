#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20_ops.cuh"
#endif
#include <cuda_fp8.h>
#include "dsv41_forward.hpp"
#include "core/sampling_parallel.hpp"
#include "dsv41_kernels.cuh"
#include "core/bf16_tc_gemm.cuh"

namespace hdlab::dsv41 {
namespace {
constexpr int H = 5120;
__global__ void concat(const BFloat *taps, BFloat *dst, int stride) {
    int j = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    dst[r * 3 * H + j] = taps[(j / H * stride + r) * H + j % H];
}
__global__ void normalize(BFloat *x, const BFloat *weight) {
    __shared__ float sums[256];
    int t = threadIdx.x;
    x += blockIdx.x * H;
    float sum = 0;
    for (int i = t; i < H; i += 256)
        sum += float(x[i]) * float(x[i]);
    sums[t] = sum;
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            sums[t] += sums[t + d];
    }
    __syncthreads();
    for (int i = t; i < H; i += 256)
        x[i] = float(x[i]) * rsqrtf(sums[0] / H + 1.e-20f) * float(weight[i]);
}
__global__ void lookup_confidence(const BFloat *hidden, const int *tokens, const int64_t *chain,
                                  const BFloat *table, BFloat *embeddings, const float *projection,
                                  float *prob, int step, int k) {
    int r = blockIdx.x, t = threadIdx.x, row = r * k + step;
    auto prev = step ? chain[(step - 1) * gridDim.x + r] : tokens[r * k];
    BFloat value = table[prev * 256 + t];
    embeddings[r * 256 + t] = value;
    float sum = 0;
    for (int i = t; i < H; i += 256)
        sum += float(hidden[row * H + i]) * projection[i];
    __shared__ float sums[256];
    sums[t] = sum + float(value) * projection[H + t];
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            sums[t] += sums[t + d];
    }
    if (!t)
        prob[row] = 1.f / (1.f + expf(-sums[0]));
}
// EOS must stay a pending target draw. Remove stops before normalization,
// preserving the sorted shard order required by the bitonic rank merge.
__global__ void exclude_stops(DraftTopK *local, const DraftControls *controls) {
    unsigned r = blockIdx.x, j = threadIdx.x;
    if (!controls->stop_count[r])
        return;
    local += r * 16;
    DraftTopK item = local[j];
    bool keep = true;
    for (unsigned k = 0; k < controls->stop_count[r]; ++k)
        keep &= item.token_id != unsigned(controls->stops[r][k]);
    unsigned mask = __ballot_sync(0xffff, keep);
    __syncwarp(0xffff); // All in-place readers must finish before compaction.
    unsigned index = __popc(mask & ((1u << j) - 1));
    if (keep)
        local[index] = item;
    if (j >= unsigned(__popc(mask)))
        local[j] = prob_draft::empty;
}
__global__ void add_base(float *bias, const float *base, int step, int k, int width, uint64_t *bad) {
    int r = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    float v = bias[r * width + j] + base[(k * r + step) * width + j];
    bias[r * width + j] = v;
    if (!isfinite(v))
        atomicOr(reinterpret_cast<unsigned long long *>(bad), 1ull);
}
} // namespace
namespace {
__global__ void draft_mask(const int *len, int *ids, int *offsets, int k) {
    int r = blockIdx.x, j = threadIdx.x, keys = 128 + k;
    if (j < keys)
        ids[r * keys + j] = draft_index(*len, j, k);
    if (!j)
        offsets[r] = keys * r;
    if (!r && !j)
        offsets[k] = keys * k;
}
struct DraftBatch {
    int count, k;
    const uint8_t *rings[max_draft_slots];
    int rows[max_draft_slots];
    int lens[max_draft_slots];
};
__global__ void unpack_draft_kv_batch(const __grid_constant__ DraftBatch b,
                                      const uint8_t *packed_kv, BFloat *dense) {
    int index = blockIdx.x;
    int s = index / (192 + b.k);
    int r = index - s * (192 + b.k);
    const uint8_t *row = r < 192
        ? b.rings[s] + size_t(r) * 584
        : packed_kv + size_t(b.rows[s] + (r - 192)) * 584;
    int d = threadIdx.x;
    __nv_fp8_e4m3 x;
    x.__x = row[d];
    dense[size_t(index) * 512 + d] = ldexpf(float(x), int(row[512 + d / 32]) - 127);
}
__global__ void draft_mask_batch(const __grid_constant__ DraftBatch b, int *ids, int *offsets) {
    int q_idx = blockIdx.x, j = threadIdx.x, keys = 128 + b.k;
    int s = q_idx / b.k;
    if (j < keys) {
        int idx = draft_index(b.lens[s], j, b.k);
        ids[q_idx * keys + j] = idx >= 0 ? s * (192 + b.k) + idx : -1;
    }
    if (!j)
        offsets[q_idx] = keys * q_idx;
    if (!q_idx && !j)
        offsets[b.k * b.count] = keys * b.k * b.count;
}
struct IngestBatch {
    int count;
    int src_row[max_resident_slots];
    int dst_off[max_resident_slots];
    int len[max_resident_slots];
};
__global__ void concat_ingest_batch(const BFloat *taps, BFloat *dst, int stride,
                                    const int64_t *in_pos, int64_t *out_pos,
                                    const __grid_constant__ IngestBatch b) {
    int out_r = blockIdx.y;
    int src_r = 0;
    for (int s = 0; s < b.count; ++s) {
        if (out_r >= b.dst_off[s] && out_r < b.dst_off[s] + b.len[s]) {
            src_r = b.src_row[s] + (out_r - b.dst_off[s]);
            break;
        }
    }
    int j = blockIdx.x * 256 + threadIdx.x;
    dst[size_t(out_r) * 3 * H + j] = taps[(size_t(j / H) * stride + src_r) * H + j % H];
    if (!blockIdx.x && !threadIdx.x)
        out_pos[out_r] = in_pos[src_r];
}
} // namespace
void Rank::draft_attention(const Segment &seg, int layer, const float *sink) {
    const int k = seg.length;
    if (!k) return;
    if (unsigned(seg.slot) >= std::size(mtp) || unsigned(k) > max_draft_k ||
        192 + k > mla_dense_rows || k * (128 + k) > mla_index_cap)
        throw std::invalid_argument("draft attention capacity");
    auto &w = mtp[seg.slot][layer];
    unpack_rows(w.ring, mla.dense, 192, st);
    unpack_rows(packed_kv + seg.row * 584, mla.dense + 192 * 512, k, st);
    // Additional eager proposals already have their validated length in the anchor position.
    auto len = seg.row ? pos + seg.row : d_mtp_len + layer;
    draft_mask<<<k, 192, 0, st>>>(len, mla.indices, mla.offsets, k);
    check(cudaGetLastError());
    if (dsv41_mla64(reinterpret_cast<const uint16_t *>(q + seg.row * (64 * 512)), mla.dense, mla.indices,
                    mla.offsets, sink, reinterpret_cast<uint16_t *>(o + seg.row * (64 * 512)), k, 192 + k,
                    1.f / sqrtf(512.f), false, nullptr, 0, st))
        throw std::runtime_error("DSpark attention");
}
void Rank::draft_attention_batch(std::span<const Segment> segments, int layer, const float *sink) {
    int n = int(segments.size());
    if (!n) return;
    const int k = segments.front().length;
    if (unsigned(k) > max_draft_k || n > int(max_draft_slots))
        throw std::invalid_argument("draft attention shape");
    bool contiguous = k && n > 1 && n * (192 + k) <= mla_dense_rows &&
                      n * k * (128 + k) <= mla_index_cap;
    for (int s = 0; contiguous && s < n; ++s)
        if (unsigned(segments[s].slot) >= std::size(mtp) || segments[s].row != s * k || segments[s].length != k)
            contiguous = false;
    if (!contiguous) {
        for (const auto &seg : segments)
            draft_attention(seg, layer, sink);
        return;
    }
    DraftBatch b{};
    b.count = n;
    b.k = k;
    for (int s = 0; s < n; ++s) {
        const auto &seg = segments[s];
        auto &w = mtp[seg.slot][layer];
        b.rings[s] = w.ring;
        b.rows[s] = seg.row;
        b.lens[s] = w.len;
    }
    unpack_draft_kv_batch<<<n * (192 + k), 512, 0, st>>>(b, packed_kv, mla.dense);
    draft_mask_batch<<<k * n, 192, 0, st>>>(b, mla.indices, mla.offsets);
    check(cudaGetLastError());
    if (dsv41_mla64(reinterpret_cast<const uint16_t *>(q), mla.dense, mla.indices,
                    mla.offsets, sink, reinterpret_cast<uint16_t *>(o), k * n, (192 + k) * n,
                    1.f / sqrtf(512.f), false, nullptr, 0, st))
        throw std::runtime_error("DSpark attention batch");
}
void Rank::ingest(const Segment &seg, int committed, int stride) {
    // Only the last 192 committed tokens can survive this write.
    int m = std::min(committed, 192), end = seg.start + committed, row = seg.row + committed - m;
    concat<<<dim3(60, m), 256, 0, st>>>(taps + row * H, q, stride);
    if (!weights.main_proj.fq) activation(q, m * 3 * H, st);
    auto project = [&](BFloat *src, MX w, BFloat *dst, int n, int k) {
        if (
#if HDLAB_DSV41_QUANT_FITQ20
            w.fq ? project_fitq20(matrix_view(src, m, k), *w.fq, matrix_view(dst, m, n),
                                     {ws, bytes, st}, local_sm) :
#endif
#if HDLAB_DSV41_QUANT_MXFP
            dsv41_linear(src, w.w, w.s, dst, m, n, k, 0, n, ws, bytes, st))
#else
            -1)
#endif
            throw std::runtime_error("MTP projection");
    };
    project(q, weights.main_proj, x, H, 3 * H);
    normalize<<<m, 256, 0, st>>>(x, weights.main_norm);
    if (!weights.main_proj.fq) activation(x, m * H, st);
    for (int l = 0; l < 3; l++) {
        auto &w = mtp[seg.slot][l];
        auto &layer = weights.mtp[l];
        project(x, layer.kv, kv, 512, H);
        if (pack_window(kv, layer.kvn, positions + row, rope[0], packed_kv, m, st))
            throw std::runtime_error("MTP KV");
        int first = (end - m) % 192, n = std::min(m, 192 - first);
        check(cudaMemcpyAsync(w.ring + first * 584, packed_kv, n * 584, cudaMemcpyDeviceToDevice, st));
        if (m > n)
            check(cudaMemcpyAsync(w.ring, packed_kv + n * 584, (m - n) * 584, cudaMemcpyDeviceToDevice, st));
        w.len = end;
    }
    check(cudaGetLastError());
}
void Rank::ingest_batch(std::span<const Segment> segments, std::span<const int> committed, int stride) {
    IngestBatch b{};
    int slots[max_resident_slots]{}, ends[max_resident_slots]{};
    int total_m = 0;
    bool overflow = false;
    for (size_t j = 0; j < segments.size(); ++j) {
        if (!segments[j].ingest) continue;
        int c = committed[j];
        int m = std::min(c, 192);
        if (b.count >= int(max_resident_slots)) {
            overflow = true;
            break;
        }
        slots[b.count] = segments[j].slot;
        ends[b.count] = segments[j].start + c;
        b.src_row[b.count] = segments[j].row + c - m;
        b.dst_off[b.count] = total_m;
        b.len[b.count] = m;
        ++b.count;
        total_m += m;
    }
    if (!overflow && b.count == 0) return;
    if (overflow || b.count == 1 || total_m > stride || total_m > 512 ||
        size_t(total_m) * sizeof(int64_t) > shared_ws_bytes) {
        for (size_t j = 0; j < segments.size(); ++j)
            if (segments[j].ingest)
                ingest(segments[j], committed[j], stride);
        return;
    }
    auto *gathered_pos = reinterpret_cast<int64_t *>(shared_ws);
    concat_ingest_batch<<<dim3(60, total_m), 256, 0, st>>>(taps, q, stride, positions, gathered_pos, b);
    if (!weights.main_proj.fq) activation(q, total_m * 3 * H, st);
    auto project = [&](BFloat *src, MX w, BFloat *dst, int n, int k) {
        if (
#if HDLAB_DSV41_QUANT_FITQ20
            w.fq ? project_fitq20(matrix_view(src, total_m, k), *w.fq, matrix_view(dst, total_m, n),
                                     {ws, bytes, st}, local_sm) :
#endif
#if HDLAB_DSV41_QUANT_MXFP
            dsv41_linear(src, w.w, w.s, dst, total_m, n, k, 0, n, ws, bytes, st))
#else
            -1)
#endif
            throw std::runtime_error("MTP projection batch");
    };
    project(q, weights.main_proj, x, H, 3 * H);
    normalize<<<total_m, 256, 0, st>>>(x, weights.main_norm);
    if (!weights.main_proj.fq) activation(x, total_m * H, st);
    for (int l = 0; l < 3; ++l) {
        auto &layer = weights.mtp[l];
        project(x, layer.kv, kv, 512, H);
        if (pack_window(kv, layer.kvn, gathered_pos, rope[0], packed_kv, total_m, st))
            throw std::runtime_error("MTP KV batch");
        for (int s = 0; s < b.count; ++s) {
            auto &w = mtp[slots[s]][l];
            int m = b.len[s], end = ends[s];
            int first = (end - m) % 192, n = std::min(m, 192 - first);
            const uint8_t *src = packed_kv + size_t(b.dst_off[s]) * 584;
            check(cudaMemcpyAsync(w.ring + size_t(first) * 584, src, size_t(n) * 584,
                                  cudaMemcpyDeviceToDevice, st));
            if (m > n)
                check(cudaMemcpyAsync(w.ring, src + size_t(n) * 584, size_t(m - n) * 584,
                                      cudaMemcpyDeviceToDevice, st));
            w.len = end;
        }
    }
    check(cudaGetLastError());
}
void Rank::draft_head(int n) {
    const unsigned ranks = unsigned(comm_config.topology);
    auto v = draft_shard(plan, id, ranks);
    if (!v.rows) throw std::invalid_argument("invalid draft rank");
    const int k = controls.k;
    if (unsigned(n) > max_draft_slots || unsigned(k) > max_draft_k)
        throw std::invalid_argument("draft head shape");
    if (!k || !n) return;
    int m = n * k;
    if (prob_draft && size_t(m) * sizeof(DraftProposal) > bytes)
        throw std::invalid_argument("draft proposal capacity");
    if (hdlab_mhc_post_collapse_rmsnorm(nullptr, h, nullptr, nullptr, pre, nullptr, nullptr, final_hidden,
                                        inv, m, H, 0, 1, 0, 1e-20f, 1e-20f, st))
        throw std::runtime_error("MTP final collapse");
    check(cudaMemcpyAsync(x, final_hidden, m * H * 2, cudaMemcpyDeviceToDevice, st));
    normalize<<<m, 256, 0, st>>>(x, weights.draft_norm);
    if (
#if HDLAB_DSV41_QUANT_FITQ20
        weights.fq_head ? project_fitq20(matrix_view(x, m, H), *weights.fq_head, matrix_view(logits, m, v.rows),
                                        {ws, bytes, st}, local_sm) :
#endif
        !bf16_tc::launch_gemm(st, local_sm, weights.head, x, m, v.rows, H, logits))
        throw std::runtime_error("MTP base head");
    auto chain = reinterpret_cast<int64_t *>(o);
    for (int i = 0; i < k; i++) {
        lookup_confidence<<<n, 256, 0, st>>>(final_hidden, tokens, chain, weights.markov_embed, y,
                                             weights.confidence, prob, i, k);
        if (!bf16_tc::launch_gemm(st, local_sm, weights.markov_head, y, n, v.rows, 256, bias_logits))
            throw std::runtime_error("MTP Markov head");
        if (prob_draft) {
            auto *local = reinterpret_cast<DraftTopK *>(send);
            check(dsv41_draft_add_and_topk16(bias_logits, logits, n, v.rows, v.offset, i, local,
                                             hashes + 120, st, k));
            exclude_stops<<<n, 16, 0, st>>>(local, draft_controls);
            check(cudaGetLastError());
            constexpr unsigned stride = 16 * sizeof(DraftTopK);
            size_t packet = n * stride;
            if (!comm.hdlab_comm_allgather_bytes({1, seq++, 41, unsigned(n), stride}, {send, packet},
                                                 {reinterpret_cast<std::byte *>(gathered), ranks * packet},
                                                 ticket, st))
                throw std::runtime_error("draft top16 exchange");
            // Identical Philox counters and rank order keep all Markov chains in sync.
            check(dsv41_draft_merge_sample_step(gathered, ranks, n, draft_controls->params, i, chain,
                                                reinterpret_cast<DraftProposal *>(ws), hashes + 120, st, k));
            continue;
        }
        add_base<<<dim3(v.rows / 128, n), 128, 0, st>>>(bias_logits, logits, i, k, v.rows, hashes + 120);
        argmax(bias_logits, n);
        check(cudaMemcpyAsync(chain + i * n, result, n * 8, cudaMemcpyDeviceToDevice, st));
    }
}
void Rank::read_draft(int n) {
    const int k = controls.k;
    if (unsigned(n) > max_draft_slots || unsigned(k) > max_draft_k)
        throw std::invalid_argument("draft readback shape");
    if (!k || !n) return;
    int m = n * k;
    auto chain = reinterpret_cast<int64_t *>(o);
    std::vector<int64_t> ids(m);
    out.confidence.resize(m);
    check(cudaMemcpyAsync(ids.data(), chain, m * 8, cudaMemcpyDeviceToHost, st));
    check(cudaMemcpyAsync(out.confidence.data(), prob, m * 4, cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    for (int r = 0; r < n; r++)
        for (int i = 0; i < k; i++) {
            if (!std::isfinite(out.confidence[r * k + i]) || unsigned(ids[i * n + r]) >= 129280)
                throw std::runtime_error("invalid draft");
            out.tokens.push_back(ids[i * n + r]);
        }
}
} // namespace hdlab::dsv41
