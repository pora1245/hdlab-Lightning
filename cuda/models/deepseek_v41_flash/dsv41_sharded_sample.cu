// SPDX-License-Identifier: Apache-2.0
#include "dsv41_sharded_sample.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>

namespace hdlab::dsv41 {
namespace {
using sharded_detail::OnlineLse;

// Larger keys sort first. Canonicalize signed zero, then break ties by
// increasing global token ID. Zero is reserved for padding.
__device__ uint64_t pair_key(float logit, int id) {
    const unsigned bits = logit == 0 ? 0 : __float_as_uint(logit);
    const unsigned ordered = bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
    return (uint64_t(ordered) << 32) | ~unsigned(id);
}

__device__ TopK64Pair decode_pair(uint64_t key) {
    if (!key) return sharded_detail::empty;
    const unsigned hi = key >> 32;
    const unsigned bits = hi ^ (hi >> 31 ? 0x80000000u : 0xffffffffu);
    return {__uint_as_float(bits), int32_t(~unsigned(key))};
}

constexpr int threads = 256;
constexpr int items = 4;
constexpr int capacity = threads * items;

__global__ void extract_kernel(const float* logits, int width, int offset, float temperature,
                               TopK64Row* local, const DraftProposal* draft) {
    using Sort = cub::BlockRadixSort<uint64_t, threads, items>;
    using Reduce = cub::BlockReduce<OnlineLse, threads>;
    __shared__ union {
        Sort::TempStorage sort;
        Reduce::TempStorage reduce;
    } scratch;
    __shared__ uint64_t candidates[capacity], cutoff;
    __shared__ int used;
    __shared__ float tile[threads];
    const int t = threadIdx.x;
    if (!t) {
        used = 0;
        cutoff = 0;
    }
    __syncthreads();

    logits += size_t(blockIdx.x) * width;
    auto& row = local[blockIdx.x];
    // Lanes 0..15 collect the target scores at the sparse draft IDs from
    // each in-flight tile, without a second access to the logits buffer.
    int support_id = -1;
    if (draft && t < 16 && unsigned(t) < draft[blockIdx.x].count)
        support_id = draft[blockIdx.x].ids[t];
    const size_t support_col = support_id >= offset ? size_t(support_id - offset) : size_t(width);
    TopK64Pair support = sharded_detail::empty;
    OnlineLse stats{};
    // Read each logit once, including those below the current 64th key.
    // Compact only when another full tile might overflow the candidate buffer.
    for (size_t base = 0; base < size_t(width); base += threads) {
        const size_t col = base + t;
        if (col < size_t(width)) {
            const float x = logits[col];
            if (draft) tile[t] = x;
            stats.add(x, temperature);
            if (x >= -FLT_MAX && x <= FLT_MAX) {
                const auto key = pair_key(x, offset + int(col));
                if (key > cutoff) candidates[atomicAdd(&used, 1)] = key;
            }
        }
        __syncthreads();
        if (support_col < size_t(width) && support_col - base < threads) {
            const float x = tile[support_col - base];
            if (x >= -FLT_MAX && x <= FLT_MAX) support = {x, support_id};
        }
        const bool last = base + threads >= size_t(width);
        if (last || used > capacity - threads) {
            uint64_t keys[items];
            #pragma unroll
            for (int j = 0; j < items; ++j) {
                const int i = j * threads + t;
                keys[j] = i < used ? candidates[i] : 0;
            }
            __syncthreads();
            Sort(scratch.sort).SortDescendingBlockedToStriped(keys);
            if (t < 64) {
                candidates[t] = keys[0];
                if (last) row.top[t] = decode_pair(keys[0]);
            }
            if (t == 63) cutoff = keys[0];
            if (!t) used = 64;
        }
        __syncthreads();
    }
    if (t < 16) row.support[t] = support;
    const auto total = Reduce(scratch.reduce).Reduce(stats, [=] (OnlineLse a, OnlineLse b) {
        a.merge(b, temperature);
        return a;
    });
    if (!t) total.finish(row, temperature);
}

__global__ void merge_kernel(const TopK64Row* gathered, int m, int ranks, float top_p,
                             TopK64Row* global, uint8_t* fallback) {
    const int i = blockIdx.x, t = threadIdx.x;
    auto& row = global[i];
    if (t < 16) row.support[t] = sharded_detail::merge_support(gathered + i, m, ranks, t);
    if (t < 64) row.top[t] = sharded_detail::empty;
    __syncthreads();
    for (int r = t / 64; r < ranks; r += threads / 64)
        sharded_detail::merge_pair(gathered + i, m, ranks, r, t % 64, row.top);
    __syncthreads();
    if (!t) fallback[i] = sharded_detail::merge_stats(gathered + i, m, ranks, top_p, row);
}

__global__ __launch_bounds__(128, 4) void verify_kernel(const TopK64Row* global, const int32_t* candidates,
                              const uint8_t* thinking, const DraftProposal* draft, int m,
                              RelaxVerifyConfig cfg, uint8_t* accepted, const uint8_t* strict) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        accepted[i] = verify_relaxed_row(global[i], candidates[i], thinking && thinking[i], cfg,
                                         draft ? draft + i : nullptr, strict ? int(strict[i]) : -1);
}
} // namespace

cudaError_t dsv41_extract_local_topk64_lse(const float* logits, int m, int width, int offset,
                                         float temperature, TopK64Row* local, cudaStream_t stream,
                                         const DraftProposal* draft) {
    if (!logits || !local || m <= 0 || width <= 0 || offset < 0 || offset > INT_MAX - (width - 1) ||
        !(temperature >= 0 && temperature <= FLT_MAX)) return cudaErrorInvalidValue;
    extract_kernel<<<m, threads, 0, stream>>>(logits, width, offset, temperature, local, draft);
    return cudaGetLastError();
}

cudaError_t dsv41_merge_sharded_topk64_lse(const TopK64Row* gathered, int m, int ranks, float top_p,
                                          TopK64Row* global, uint8_t* fallback, cudaStream_t stream) {
    if (!gathered || !global || !fallback || m <= 0 || ranks <= 0 || !(top_p >= 0 && top_p <= 1))
        return cudaErrorInvalidValue;
    merge_kernel<<<m, threads, 0, stream>>>(gathered, m, ranks, top_p, global, fallback);
    return cudaGetLastError();
}

cudaError_t dsv41_verify_relaxed_batch(const TopK64Row* global, const int32_t* candidates,
                                      const uint8_t* thinking, const DraftProposal* draft, int m,
                                      RelaxVerifyConfig cfg, uint8_t* accepted, cudaStream_t stream,
                                      const uint8_t* strict_accept) {
    if (!global || !candidates || !accepted || m <= 0) return cudaErrorInvalidValue;
    verify_kernel<<<1 + (m - 1) / 128, 128, 0, stream>>>(global, candidates, thinking, draft, m,
                                                        cfg, accepted, strict_accept);
    return cudaGetLastError();
}
} // namespace hdlab::dsv41

#include "dsv41_forward.hpp"

namespace hdlab::dsv41 {
namespace {
// The transport's fixed 64 pairs + LSE are accompanied by the exact shifted
// sums and sparse draft support. The latter avoid reconstructing small gaps
// by subtracting two large, rounded FP32 partition functions.
struct Moments {
    TopK64Pair support[16];
    double sum, raw, gap;
    float temperature;
    int count;
};
__global__ void pack_top(const TopK64Row *rows, comm::ScoredPair *pairs, float *lse, Moments *stats) {
    unsigned r = blockIdx.x, j = threadIdx.x;
    auto &in = rows[r];
    pairs[r * 64 + j] = {in.top[j].logit, unsigned(in.top[j].global_id)};
    if (j < 16) stats[r].support[j] = in.support[j];
    if (!j) {
        lse[r] = in.lse;
        stats[r].sum = in.sum;
        stats[r].raw = in.raw_sum;
        stats[r].gap = in.gap_sum;
        stats[r].temperature = in.temperature;
        stats[r].count = in.count;
    }
}
__global__ void unpack_top(TopK64Row *rows, const comm::ScoredPair *pairs, const float *lse, const Moments *stats) {
    unsigned r = blockIdx.x, j = threadIdx.x;
    auto &out = rows[r];
    auto p = pairs[r * 64 + j];
    out.top[j] = {p.score, int(p.global_id)};
    if (j < 16) out.support[j] = stats[r].support[j];
    if (!j) {
        out.max_logit = p.score;
        out.argmax = p.global_id;
        out.lse = lse[r];
        out.sum = stats[r].sum;
        out.raw_sum = stats[r].raw;
        out.gap_sum = stats[r].gap;
        out.temperature = stats[r].temperature;
        out.count = stats[r].count;
    }
}
__global__ void point_mass(DraftProposal *q, const int *ids, int count) {
    int i = threadIdx.x;
    if (i < count) {
        q[i].ids[0] = ids[i];
        q[i].probs[0] = 1;
        q[i].count = 1;
    }
}
} // namespace

void Rank::sample_target(std::span<const Segment> segments, std::span<const int> input, bool verify,
                         bool full, const Options &opt, std::span<int64_t> chosen) {
    const bool relax = verify && opt.relax.enabled;
    if (full || (plan.tp == 1 && !relax) ||
        std::any_of(segments.begin(), segments.end(), [](auto &seg) {
            return seg.sampling.mask || seg.sampling.penalties() || seg.sampling.logprobs_k > 64;
        })) {
        sample(segments, input, verify, chosen);
        return;
    }
    // The projection arena is idle until ingest. Keep slot_proposals separate
    // because they remain live across unrelated panels.
    unsigned n = chosen.size(), tp = plan.tp;
    size_t cursor = 0;
    auto take = [&]<class T>(T *, unsigned count) {
        auto *ptr = reinterpret_cast<T *>(ws + cursor);
        cursor += (sizeof(T) * count + 255) & ~size_t(255);
        if (cursor > bytes) throw std::logic_error("compact sampling scratch");
        return ptr;
    };
    auto local = take((TopK64Row *)nullptr, n);
    auto global = take(local, n);
    auto all = take(local, n * tp);
    auto fallback = take((uint8_t *)nullptr, n);
    auto eligible = take(fallback, n);
    auto accepted = take(fallback, n);
    auto strict = take(fallback, n);
    auto draft = take((DraftProposal *)nullptr, n);
    auto candidates = take((int *)nullptr, n);
    std::vector<uint8_t> mask(n), flags(n), decisions(n);
    std::vector<int> ids(n, -1);
    std::vector<TopK64Row> merged(n);
    auto v = plan.head[id];
    bool dense = false;
    std::vector<DraftProposal> proposals;
    float top_p = 0;
    unsigned row = 0;
    if (relax) check(cudaMemsetAsync(draft, 0, n * sizeof(*draft), st));
    for (const auto &seg : segments) {
        auto &s = seg.sampling;
        unsigned count = verify ? seg.length : 1;
        if (seg.use_proposal) {
            if (!verify || count - 1 > controls.k) throw std::invalid_argument("proposal length");
            if (proposals.empty()) proposals.resize(n);
            check(cudaMemcpyAsync(proposals.data() + row, slot_proposals + seg.slot * controls.k,
                                  (count - 1) * sizeof(*draft), cudaMemcpyDeviceToHost, st));
        }
        // Explicit truncation is checked per row by draw_topk64.
        if (!s.top_k && !s.min_p) top_p = std::max(top_p, s.top_p);
        if (relax && seg.verifiable()) {
            const auto k = seg.verifiable();
            std::copy_n(input.data() + row + 1, k, ids.data() + row);
            for (unsigned j = 0; j < k; ++j)
                mask[row + j] = (seg.relax_rows >> 63) ? (seg.relax_rows >> j) & 1 : !opt.relax.thinking_only;
            if (seg.use_proposal || seg.external_proposal)
                check(cudaMemcpyAsync(draft + row, slot_proposals + seg.slot * controls.k,
                                      k * sizeof(*draft), cudaMemcpyDeviceToDevice, st));
            else
                point_mass<<<1, 64, 0, st>>>(draft + row, tokens + row + 1, k);
        }
        check(dsv41_extract_local_topk64_lse(logits + row * v.rows, count, v.rows, v.offset,
                                             s.temperature, local + row, st, relax ? draft + row : nullptr));
        row += count;
    }
    if (tp > 1) {
        auto pairs = take((comm::ScoredPair *)nullptr, n * 64);
        auto gathered = take(pairs, n * 64 * tp);
        auto lse = take((float *)nullptr, n);
        auto all_lse = take(lse, n * tp);
        auto stats = take((Moments *)nullptr, n);
        auto all_stats = take(stats, n * tp);
        pack_top<<<n, 64, 0, st>>>(local, pairs, lse, stats);
        if (!comm.hdlab_comm_allgather_topk_lse({1, seq++, 41, n, 64}, {pairs, n * 64}, {lse, n},
                {gathered, n * 64 * tp}, {all_lse, n * tp}, 64, ticket, st) ||
            !comm.hdlab_comm_allgather_bytes({1, seq++, 41, n, sizeof(Moments)},
                std::as_bytes(std::span(stats, n)), std::as_writable_bytes(std::span(all_stats, n * tp)), ticket, st))
            throw std::runtime_error("sharded top-64 exchange");
        unpack_top<<<n * tp, 64, 0, st>>>(all, gathered, all_lse, all_stats);
    } else all = local;
    check(dsv41_merge_sharded_topk64_lse(all, n, tp, top_p, global, fallback, st));
    if (relax) {
        auto cfg = opt.relax;
        cfg.thinking_only = true; // mask includes thinking policy, tool boundaries and adaptive backoff
        check(cudaMemcpyAsync(candidates, ids.data(), n * sizeof(int), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(eligible, mask.data(), n, cudaMemcpyHostToDevice, st));
        check(cudaMemsetAsync(strict, 0, n, st)); // consult only for a strict rejection
        check(dsv41_verify_relaxed_batch(global, candidates, eligible, draft, n, cfg, accepted, st, strict));
        check(cudaMemcpyAsync(decisions.data(), accepted, n, cudaMemcpyDeviceToHost, st));
    }
    check(cudaMemcpyAsync(flags.data(), fallback, n, cudaMemcpyDeviceToHost, st));
    check(cudaMemcpyAsync(merged.data(), global, n * sizeof(*global), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    auto &results = exchange->host->results;
    row = 0;
    for (auto &seg : segments) {
        for (int j = 0; j < (verify ? seg.length : 1); ++j, ++row) {
            if (merged[row].count != sample_vocab) throw std::runtime_error("nonfinite target logits");
            SampleOutput output{};
            Logprob top[64];
            auto q = seg.use_proposal && size_t(j) < seg.verifiable() ? &proposals[row] : nullptr;
            if (flags[row] || !draw_topk64(merged[row], seg.sampling.params(j), output, top, q)) {
                dense = true;
                continue;
            }
            chosen[row] = output.chosen.token;
            if (!id) {
                results.outputs[row] = output;
                std::copy_n(top, output.top_count, results.top[row]);
            }
        }
    }
    if (dense) sample(segments, input, verify, chosen);
    if (!relax) return;
    // Every rank commits its own KV, compressor state and taps. Apply the
    // same decisions on every rank before the forward pass counts matches.
    for (const auto &seg : segments) {
        const unsigned start = seg.row, k = seg.verifiable();
        apply_relaxed_verify(chosen.subspan(start, k), std::span(ids).subspan(start, k),
                             std::span(decisions).subspan(start, k), std::span(mask).subspan(start, k),
                             seg.sampling.stops, [&](size_t offset) {
            if (id) return;
            relaxed_masks[seg.slot] |= uint64_t{1} << offset;
            const unsigned j = start + offset;
            const auto &r = merged[j];
            // Dense fallback peers may still be reading chosen.token. Keep
            // that strict draw intact and publish the emitted token's score.
            auto &score = results.outputs[j].chosen.logprob;
            for (auto pair : r.support)
                if (pair.global_id == ids[j])
                    score = sampling_detail::finite_logprob(
                        (double(pair.logit) - r.max_logit) / (r.temperature ? r.temperature : 1) - std::log(r.sum));
            for (unsigned i = 0; i < results.outputs[j].top_count; ++i)
                if (results.top[j][i].token == unsigned(ids[j])) score = results.top[j][i].logprob;
        });
    }
}
} // namespace hdlab::dsv41
