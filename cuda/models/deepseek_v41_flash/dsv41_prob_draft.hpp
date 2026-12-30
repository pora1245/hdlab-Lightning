#pragma once
#include "dsv41_sampling_types.hpp"
namespace hdlab::dsv41 {

// All arrays are device resident. Use a zeroed sticky bad word per transaction.
// bias[n,width], base[n,proposal_stride,width] -> local[n,16], sorted best first.
// Disjoint shards must use global IDs representable by DraftProposal (int32).
cudaError_t dsv41_draft_add_and_topk16(const float* bias, const float* base, unsigned n,
    unsigned width, unsigned first_id, unsigned step, DraftTopK* local, uint64_t* bad,
    cudaStream_t, unsigned proposal_stride = block_size);

// Gather local rows in rank order [ranks,n,16]. Run on rank zero and broadcast
// chain[step*n : (step+1)*n], or replay identically on each rank. params[n]
// holds the draft filters and starting RNG counters. Bind proposals[slot*proposal_stride+i]
// to SampleInput::proposal for i<K only. The bonus row always has null proposal.
// On invalid inputs count=0 and chain=0 (safe embedding index), discard if bad.
cudaError_t dsv41_draft_merge_sample_step(const DraftTopK* gathered, unsigned ranks, unsigned n,
    const SamplingParams* params, unsigned step, int64_t* chain, DraftProposal* proposals,
    uint64_t* bad, cudaStream_t, unsigned proposal_stride = block_size);

// outputs/status[n,row_stride], chain[k,n], optional stops[n], commits[n]. K in [0,63].
// Ignore unused rows after the first rejection/stop. An error invalidates the whole slot.
cudaError_t dsv41_verify_chain_accept(const SampleOutput* outputs, const SampleStatus* status,
    const int64_t* chain, unsigned n, unsigned k, const DraftStops* stops, DraftCommit* commits,
    cudaStream_t, unsigned row_stride = block_size + 1);

namespace prob_draft {
inline constexpr DraftTopK empty{-FLT_MAX, UINT32_MAX};

HDLAB_HD bool better(DraftTopK a, DraftTopK b) {
    return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id);
}

HDLAB_HD bool valid(const SamplingParams& p, unsigned step) {
    // Step K is the bonus row. Proposal generation uses steps strictly below K.
    return step <= max_draft_k && sampling_detail::finite_float(p.temperature) && p.temperature >= 0 &&
        p.top_p >= 0 && p.top_p <= 1 && p.min_p >= 0 && p.min_p <= 1 &&
        (!p.temperature || p.rng_offset < UINT64_MAX - step);
}

HDLAB_HD double weight(DraftTopK v, float peak, unsigned i, const SamplingParams& p) {
    if (v.token_id == UINT32_MAX || (p.top_k && i >= p.top_k)) return 0;
    if (!p.temperature) return i == 0;
    const double w = ::exp((double(v.logit) - peak) / p.temperature);
    return w >= p.min_p ? w : 0;
}

// Use the core's independent draft key, leaving both verifier lanes untouched.
HDLAB_HD double draw(const SamplingParams& p, unsigned step) {
    return uniform_word(philox_word(p.rng_seed ^ draft_seed_tag, p.rng_offset + step));
}

// Mirror the warp inclusive scan, including the order of double additions.
inline DraftProposal sample(const DraftTopK* top, const double* weights, const SamplingParams& p,
                            unsigned step) {
    double prefix[16];
    for (unsigned i = 0; i < 16; ++i) prefix[i] = weights[i];
    for (int d = 1; d < 16; d *= 2)
        for (int i = 15; i >= d; --i) prefix[i] += prefix[i-d];

    DraftProposal q{};
    if (!prefix[15]) return q;
    unsigned last = 15;
    if (p.top_p < 1) {
        last = 0;
        while (last < 15 && prefix[last] < p.top_p * prefix[15]) ++last;
    }
    const double target = p.temperature ? draw(p, step) * prefix[last] : 0;
    unsigned chosen = 0;
    for (unsigned i = 0; i <= last; ++i) {
        const float prob = float(weights[i] / prefix[last]);
        if (!prob) break;
        if (!i || prefix[i-1] <= target) chosen = i;
        q.ids[i] = int32_t(top[i].token_id);
        q.probs[i] = prob;
        ++q.count;
    }
    q.chosen_id = q.ids[chosen];
    q.chosen_prob = q.probs[chosen];
    return q;
}

HDLAB_HD void verify_into(DraftCommit& result, const SampleOutput* out, const SampleStatus* status,
                          const int64_t* chain, unsigned n, unsigned slot, unsigned k,
                          const DraftStops* stops = nullptr, unsigned row_stride = block_size + 1) {
    result = {};
    if (!out || !status || (k && !chain) || slot >= n || n > max_draft_slots ||
        k > max_draft_k || row_stride <= k || (stops && stops[slot].count && !stops[slot].ids)) {
        result.status = SampleStatus::Invalid;
        return;
    }
    for (unsigned i = 0; i <= k; ++i) {
        const size_t row = size_t(slot) * row_stride + i;
        if (status[row] != SampleStatus::Ok) {
            result = {};
            result.status = status[row];
            return;
        }
        const auto token = out[row].chosen.token;
        // A rejected x has p(x)<q(x), hence zero residual mass at x.
        const bool match = i < k && chain[size_t(i) * n + slot] == token;
        result.accepted += match;
        result.tokens[result.count++] = token;
        if (stops) {
            for (unsigned j = 0; j < stops[slot].count; ++j)
                if (token == stops[slot].ids[j]) {
                    result.stopped = true;
                    return;
                }
        }
        if (!match) break;
    }
}

// Independent insertion reference for both shard extraction and rank merge.
inline void insert(DraftTopK* top, DraftTopK v) {
    if (!better(v, top[15])) return;
    unsigned i = 15;
    while (i && better(v, top[i-1])) {
        top[i] = top[i-1];
        --i;
    }
    top[i] = v;
}

inline bool local_top16(const float* bias, const float* base, unsigned width,
                        unsigned first_id, DraftTopK* top) {
    for (unsigned i = 0; i < 16; ++i) top[i] = empty;
    if (!width || uint64_t(first_id) + width > uint64_t(INT32_MAX) + 1) return false;
    bool ok = true;
    for (unsigned j = 0; j < width; ++j) {
        const float v = bias[j] + base[j];
        if (sampling_detail::finite_float(v)) insert(top, {v, first_id + j});
        else ok = false;
    }
    return ok;
}

inline DraftProposal merge(const DraftTopK* gathered, unsigned ranks, unsigned n,
                           unsigned slot, const SamplingParams& p, unsigned step) {
    if (!gathered || !ranks || ranks > max_draft_ranks || n > max_draft_slots ||
        slot >= n || step >= max_draft_k || !valid(p, step)) return {};
    DraftTopK top[16];
    for (auto& v : top) v = empty;
    for (unsigned r = 0; r < ranks; ++r)
        for (unsigned j = 0; j < 16; ++j) {
            const auto v = gathered[(size_t(r) * n + slot) * 16 + j];
            if (!sampling_detail::finite_float(v.logit) ||
                (v.token_id > INT32_MAX && v.token_id != UINT32_MAX)) return {};
            if (v.token_id != UINT32_MAX) insert(top, v);
        }
    double weights[16];
    for (unsigned i = 0; i < 16; ++i) weights[i] = weight(top[i], top[0].logit, i, p);
    return sample(top, weights, p, step);
}

// Host oracle for normalized dense p. A zero-mass proposal is invalid, as in
// sampling_detail::valid. Reuse the sampler's sparse lookup and strict test.
inline double accept_probability(double px, double qx) {
    return qx > 0 && px > 0 ? (px >= qx ? 1 : px / qx) : 0;
}

inline double residual_distribution(const double* p, unsigned vocab, const DraftProposal& q,
                                    double* residual) {
    double z = 0;
    for (unsigned i = 0; i < vocab; ++i) {
        residual[i] = q.residual(i, p[i]);
        z += residual[i];
    }
    if (z > 0)
        for (unsigned i = 0; i < vocab; ++i) residual[i] /= z;
    return z;
}

inline uint32_t reject_sample(const double* p, unsigned vocab, const DraftProposal& q,
                              PhiloxPair rng, double* scratch) {
    const unsigned x = unsigned(q.chosen_id);
    if (x >= vocab || !q.count || q.count > 16 || !(q.chosen_prob > 0 && q.chosen_prob <= 1))
        return UINT32_MAX;
    if (q.accepts(p[x], uniform_word(rng.x))) return x;
    if (!residual_distribution(p, vocab, q, scratch)) return UINT32_MAX;
    double cdf = 0;
    unsigned last = UINT32_MAX;
    for (unsigned i = 0; i < vocab; ++i) {
        if (scratch[i] > 0) last = i;
        cdf += scratch[i];
        if (uniform_word(rng.y) < cdf) break;
    }
    return last;
}
} // namespace prob_draft
} // namespace hdlab::dsv41
