#include "dsv41_prob_draft.hpp"

namespace hdlab::dsv41 {
namespace {
using namespace prob_draft;
constexpr unsigned threads = 512;
constexpr unsigned full = 0xffffffffu;

__device__ void flag(uint64_t* bad) {
    atomicOr(reinterpret_cast<unsigned long long*>(bad), 1ull);
}

__device__ DraftTopK exchange(DraftTopK v, int distance, bool take_best) {
    DraftTopK peer{__shfl_xor_sync(full, v.logit, distance),
                  __shfl_xor_sync(full, v.token_id, distance)};
    return better(peer, v) == take_best ? peer : v;
}

// Merge two sorted lists held in opposite orders. Each half warp is independent.
__device__ DraftTopK merge16(DraftTopK a, DraftTopK reversed) {
    DraftTopK v = better(a, reversed) ? a : reversed;
#pragma unroll
    for (int d = 8; d; d >>= 1)
        v = exchange(v, d, !(threadIdx.x & d));
    return v;
}

// Low lanes hold sorted winners. Sort only the new half in reverse order,
// then discard the losing half of the bitonic merge.
__device__ DraftTopK update(DraftTopK best, DraftTopK incoming) {
    const unsigned lane = threadIdx.x % 16;
#pragma unroll
    for (int span = 2; span <= 16; span *= 2) {
#pragma unroll
        for (int d = span / 2; d; d >>= 1)
            incoming = exchange(incoming, d, bool(lane & span) != bool(lane & d));
    }
    return merge16(best, incoming);
}

// One CTA per slot. Compact only competitive scores into each warp's FIFO.
// At most 15 unprocessed entries plus 32 new ones are live at once.
__global__ void dsv41_draft_extract_topk16(const float* bias, const float* base, unsigned width,
    unsigned first_id, unsigned step, DraftTopK* local, uint64_t* bad, unsigned stride) {
    __shared__ DraftTopK queue[threads / 32][64];
    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const size_t slot = blockIdx.x;
    bias += slot * width;
    base += (slot * stride + step) * width;
    DraftTopK best = empty;
    unsigned head = 0, tail = 0;
    bool invalid = false;
    for (unsigned start = warp * 32; start < width; start += threads) {
        const unsigned j = start + lane;
        DraftTopK v = empty;
        if (j < width) {
            const float score = bias[j] + base[j];
            if (sampling_detail::finite_float(score)) v = {score, first_id + j};
            else invalid = true;
        }
        const DraftTopK cutoff{__shfl_sync(full, best.logit, 15),
                               __shfl_sync(full, best.token_id, 15)};
        const bool keep = better(v, cutoff);
        const unsigned mask = __ballot_sync(full, keep);
        if (!mask) continue;
        if (keep) queue[warp][(tail + __popc(mask & ((1u << lane) - 1))) % 64] = v;
        tail += __popc(mask);
        __syncwarp();
        while (tail - head >= 16) {
            best = update(best, queue[warp][(head + lane % 16) % 64]);
            head += 16;
        }
        __syncwarp();
    }
    if (__any_sync(full, invalid) && !lane) flag(bad);
    if (tail != head) {
        const auto v = lane % 16 < tail - head ? queue[warp][(head + lane % 16) % 64] : empty;
        best = update(best, v);
    }
    __syncwarp();
    if (lane < 16) queue[warp][lane] = best;
    // Pair the first and second halves in place. No other warp reads a
    // destination in this round, and the next round waits for all writers.
#pragma unroll
    for (unsigned pairs = threads / 64; pairs; pairs >>= 1) {
        __syncthreads();
        if (warp < pairs) {
            best = merge16(best, queue[warp + pairs][15 - lane % 16]);
            if (lane < 16) queue[warp][lane] = best;
        }
    }
    if (t < 16) local[slot * 16 + t] = best;
}

__global__ void merge_step(const DraftTopK* gathered, unsigned ranks, const SamplingParams* params,
                           unsigned step, int64_t* chain, DraftProposal* proposals, uint64_t* bad, unsigned stride) {
    const unsigned lane = threadIdx.x, j = lane % 16;
    const size_t slot = blockIdx.x, n = gridDim.x;
    const auto& p = params[slot];
    const bool greedy = p.temperature == 0;
    DraftTopK v = gathered[slot * 16 + j];
    bool ok = sampling_detail::finite_float(v.logit) &&
              (v.token_id <= INT32_MAX || v.token_id == UINT32_MAX);
    for (unsigned r = 1; r < ranks; ++r) {
        const auto x = gathered[(r * n + slot) * 16 + (greedy ? j : 15 - j)];
        ok &= sampling_detail::finite_float(x.logit) &&
              (x.token_id <= INT32_MAX || x.token_id == UINT32_MAX);
        // For greedy rows only the maximum of the sorted shard heads matters.
        v = greedy ? (better(x, v) ? x : v) : merge16(v, x);
    }
    auto& q = proposals[slot * stride + step];
    auto& token = chain[step * n + slot];
    if (!__all_sync(full, ok && (j || v.token_id != UINT32_MAX)) || !valid(p, step)) {
        if (!lane) {
            q = {};
            token = 0;
            flag(bad);
        }
        return;
    }
    if (lane >= 16) return;
    if (greedy) {
        q.ids[j] = j ? 0 : int32_t(v.token_id);
        q.probs[j] = j ? 0.f : 1.f;
        if (!j) {
            q.count = 1;
            q.chosen_id = int32_t(v.token_id);
            q.chosen_prob = 1;
            token = v.token_id;
        }
        return;
    }
    constexpr unsigned mask = 0xffff;
    const float peak = __shfl_sync(mask, v.logit, 0);
    const double w = weight(v, peak, j, p);
    double prefix = w;
#pragma unroll
    for (unsigned d = 1; d < 16; d *= 2) {
        const double prev = __shfl_up_sync(mask, prefix, d);
        if (j >= d) prefix += prev;
    }
    const double total = __shfl_sync(mask, prefix, 15);
    // Include the first token reaching top_p, even at top_p=0.
    const unsigned boundary = __ballot_sync(mask, prefix >= p.top_p * total);
    const int last = p.top_p < 1 ? __ffs(boundary) - 1 : 15;
    const double mass = __shfl_sync(mask, prefix, last);
    const float prob = int(j) <= last ? float(w / mass) : 0;
    const double target = draw(p, step) * mass;
    const unsigned chosen = __ffs(__ballot_sync(mask, prefix > target)) - 1;
    const unsigned count = __popc(__ballot_sync(mask, prob > 0));
    q.ids[j] = prob ? int32_t(v.token_id) : 0;
    q.probs[j] = prob;
    if (j == chosen) {
        q.count = count;
        q.chosen_id = int32_t(v.token_id);
        q.chosen_prob = prob;
        token = v.token_id;
    }
}

__global__ void verify_chain(const SampleOutput* out, const SampleStatus* status,
    const int64_t* chain, unsigned n, unsigned k, const DraftStops* stops, DraftCommit* commits,
    unsigned row_stride) {
    const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n) verify_into(commits[slot], out, status, chain, n, slot, k, stops, row_stride);
}
} // namespace

cudaError_t dsv41_draft_add_and_topk16(const float* bias, const float* base, unsigned n,
    unsigned width, unsigned first_id, unsigned step, DraftTopK* local, uint64_t* bad, cudaStream_t st, unsigned stride) {
    if (!bias || !base || !n || !width || uint64_t(first_id) + width > uint64_t(INT32_MAX) + 1 ||
        n > max_draft_slots || stride > max_draft_k || step >= stride || !local || !bad) return cudaErrorInvalidValue;
    dsv41_draft_extract_topk16<<<n, threads, 0, st>>>(bias, base, width, first_id, step, local, bad, stride);
    return cudaGetLastError();
}

cudaError_t dsv41_draft_merge_sample_step(const DraftTopK* gathered, unsigned ranks, unsigned n,
    const SamplingParams* params, unsigned step, int64_t* chain, DraftProposal* proposals,
    uint64_t* bad, cudaStream_t st, unsigned stride) {
    if (!gathered || !ranks || ranks > max_draft_ranks || !n || n > max_draft_slots ||
        !params || stride > max_draft_k || step >= stride || !chain || !proposals || !bad)
        return cudaErrorInvalidValue;
    merge_step<<<n, 32, 0, st>>>(gathered, ranks, params, step, chain, proposals, bad, stride);
    return cudaGetLastError();
}

cudaError_t dsv41_verify_chain_accept(const SampleOutput* out, const SampleStatus* status,
    const int64_t* chain, unsigned n, unsigned k, const DraftStops* stops, DraftCommit* commits,
    cudaStream_t st, unsigned row_stride) {
    if (!out || !status || (k && !chain) || !n || n > max_draft_slots ||
        k > max_draft_k || row_stride <= k || !commits) return cudaErrorInvalidValue;
    verify_chain<<<1 + (n - 1) / 32, 32, 0, st>>>(out, status, chain, n, k, stops, commits, row_stride);
    return cudaGetLastError();
}
} // namespace hdlab::dsv41
