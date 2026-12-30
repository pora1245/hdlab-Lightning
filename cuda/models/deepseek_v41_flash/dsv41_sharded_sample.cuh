// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/sampling_ops.hpp"
#include <algorithm>
#include <cmath>
#include <span>
#include <cuda_runtime_api.h>

namespace hdlab::dsv41 {

// A verified candidate needs its own live row for the following prediction.
constexpr size_t verifiable_candidates(size_t length, unsigned active_rows) {
    return length && active_rows ? std::min<size_t>(length - 1, active_rows - 1) : 0;
}

struct RelaxVerifyConfig {
    bool enabled{false};
    bool thinking_only{true};
    int relax_topk{1};
    float relax_logit_delta{0.0f};
    bool typical_enabled{false};
    float typical_eps{0.0f};
    float typical_alpha{0.0f};
    float fuzzy_js_max{0.0f};
};

// Each target prediction precedes its draft token by one input row. Rewrite
// only the accepted prefix, leaving the rejection and bonus rows untouched.
template<class OnRelax>
inline size_t apply_relaxed_verify(std::span<int64_t> chosen, std::span<const int> ids,
                                   std::span<const uint8_t> decisions, std::span<const uint8_t> eligible,
                                   std::span<const int> stops, OnRelax on_relax) {
    auto stop = [&](int token) { return std::find(stops.begin(), stops.end(), token) != stops.end(); };
    for (size_t j = 0; j < ids.size(); ++j) {
        if (chosen[j] == ids[j]) continue;
        if (!eligible[j] || !decisions[j] || stop(chosen[j]) || stop(ids[j])) return j;
        chosen[j] = ids[j];
        on_relax(j);
    }
    return ids.size();
}

struct TopK64Pair {
    float logit;
    int32_t global_id;
};

// One contiguous record per row for rank-major exchange. Logits and LSE
// are unscaled. Keep both shifted partition sums to avoid subtracting large
// nearly equal logits, and the scaled first moment for exact target entropy.
struct TopK64Row {
    TopK64Pair top[64];
    // Optional target scores in DraftProposal order, including IDs below
    // the Top-64 cutoff. Only one shard owns each token.
    TopK64Pair support[16];
    int32_t argmax;
    float max_logit;
    double lse;
    double raw_sum, sum, gap_sum;
    int count;
    float temperature; // zero selects greedy decoding and unit-T verifier stats

    HDLAB_HD double probability(float logit) const {
        const double t = temperature > 0 ? temperature : 1;
        return sum > 0 ? ::exp((double(logit) - max_logit) / t) / sum : 0;
    }
    HDLAB_HD double entropy() const { return sum > 0 ? ::log(sum) + gap_sum / sum : 0; }
};

namespace sharded_detail {
inline constexpr TopK64Pair empty{-INFINITY, -1};

HDLAB_HD bool better(TopK64Pair a, TopK64Pair b) {
    return a.logit > b.logit || (a.logit == b.logit && a.global_id < b.global_id);
}

struct OnlineLse {
    float peak;
    int count;
    double raw_sum, sum, gap_sum;

    // gap_sum = sum_i exp(-gap_i) * gap_i, gap_i = (peak - logit_i) / T.
    HDLAB_HD void merge(OnlineLse b, float temperature) {
        if (!b.count) return;
        if (!count) {
            *this = b;
            return;
        }
        if (peak < b.peak) {
            const OnlineLse tmp = *this;
            *this = b;
            b = tmp;
        }
        const double gap = double(peak) - b.peak;
        const double scaled = temperature > 0 ? gap / temperature : gap;
        const double raw = ::exp(-gap);
        const double w = scaled == gap ? raw : ::exp(-scaled);
        raw_sum += b.raw_sum * raw;
        sum += b.sum * w;
        gap_sum += (b.gap_sum + b.sum * scaled) * w;
        count += b.count;
    }

    HDLAB_HD void add(float x, float temperature) {
        if (x >= -FLT_MAX && x <= FLT_MAX) merge({x, 1, 1, 1, 0}, temperature);
    }

    HDLAB_HD void finish(TopK64Row& row, float temperature) const {
        row.argmax = row.top[0].global_id;
        row.max_logit = count ? peak : -INFINITY;
        row.lse = count ? double(peak) + ::log(raw_sum) : -INFINITY;
        row.raw_sum = raw_sum;
        row.sum = sum;
        row.gap_sum = gap_sum;
        row.count = count;
        row.temperature = temperature;
    }
};

inline void insert(TopK64Pair* top, TopK64Pair item) {
    if (!better(item, top[63])) return;
    int j = 63;
    while (j && better(item, top[j - 1])) {
        top[j] = top[j - 1];
        --j;
    }
    top[j] = item;
}

// Each candidate's global rank equals its local rank plus the number of
// strictly better items on all other (disjoint) ranks. No atomic writes.
HDLAB_HD void merge_pair(const TopK64Row* rows, int stride, int ranks, int rank, int slot,
                         TopK64Pair* out) {
    const auto item = rows[size_t(rank) * stride].top[slot];
    if (item.global_id < 0) return;
    int pos = slot;
    for (int r = 0; r < ranks && pos < 64; ++r) {
        if (r == rank) continue;
        const auto* top = rows[size_t(r) * stride].top;
        int lo = 0, hi = 64;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (better(top[mid], item)) lo = mid + 1;
            else hi = mid;
        }
        pos += lo;
    }
    if (pos < 64) out[pos] = item;
}

HDLAB_HD TopK64Pair merge_support(const TopK64Row* rows, int stride, int ranks, int j) {
    for (int r = 0; r < ranks; ++r) {
        auto pair = rows[size_t(r) * stride].support[j];
        if (pair.global_id >= 0) return pair;
    }
    return empty;
}

HDLAB_HD bool merge_stats(const TopK64Row* rows, int stride, int ranks, float top_p, TopK64Row& out) {
    OnlineLse stats{};
    const float t = rows->temperature;
    for (int r = 0; r < ranks; ++r) {
        const auto& s = rows[size_t(r) * stride];
        stats.merge({s.max_logit, s.count, s.raw_sum, s.sum, s.gap_sum}, t);
    }
    stats.finish(out, t);
    if (t <= 0 || stats.count <= 64) return false;
    if (top_p == 1) return true;
    double mass = 0;
    for (const auto& pair : out.top) mass += out.probability(pair.logit);
    return mass < top_p;
}

// JS in nats for a sparse draft. Outside the draft support the target
// contributes p*ln(2)/2, including the entire unlisted target tail. If a
// draft ID was neither extracted nor in the top 64, assuming zero overlap
// gives a conservative upper bound, never a spurious fuzzy acceptance.
HDLAB_HD double draft_js(const TopK64Row& target, const DraftProposal& draft) {
    if (!draft.count || draft.count > 16) return INFINITY;
    double js = 0, remaining = 1;
    for (unsigned j = 0; j < draft.count; ++j) {
        const double q = draft.probs[j];
        if (!(q > 0 && q <= 1) || draft.ids[j] < 0) return INFINITY;
        double p = 0;
        if (target.support[j].global_id == draft.ids[j]) {
            p = target.probability(target.support[j].logit);
        } else {
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
            for (const auto& pair : target.top) {
                if (pair.global_id == draft.ids[j]) {
                    p = target.probability(pair.logit);
                    break;
                }
            }
        }
        remaining -= p;
        if (p > 0) js += p * ::log(2 * p / (p + q));
        js += q * ::log(2 * q / (p + q));
    }
    // Nearly identical distributions can cancel to a tiny negative value.
    return ::fmax(0., 0.5 * (js + ::fmax(0., remaining) * ::log(2.)));
}
} // namespace sharded_detail

// CPU reference for a single row. Non-finite logits are excluded, unused
// slots are (-inf,-1). Use identical temperatures and disjoint IDs on all ranks.
inline TopK64Row extract_local_topk64_lse_host(const float* logits, int width, int offset,
                                              float temperature, const DraftProposal* draft = nullptr) {
    TopK64Row row;
    for (auto& pair : row.support) pair = sharded_detail::empty;
    for (auto& pair : row.top) pair = sharded_detail::empty;
    sharded_detail::OnlineLse stats{};
    for (int i = 0; i < width; ++i) {
        const float x = logits[i];
        if (!(x >= -FLT_MAX && x <= FLT_MAX)) continue;
        stats.add(x, temperature);
        sharded_detail::insert(row.top, {x, offset + i});
        if (draft)
            for (unsigned j = 0; j < draft->count && j < 16; ++j)
                if (draft->ids[j] == offset + i) row.support[j] = {x, offset + i};
    }
    stats.finish(row, temperature);
    return row;
}

inline bool merge_sharded_topk64_lse_host(const TopK64Row* rows, int stride, int ranks, float top_p,
                                         TopK64Row& out) {
    for (int j = 0; j < 16; ++j) out.support[j] = sharded_detail::merge_support(rows, stride, ranks, j);
    for (auto& pair : out.top) pair = sharded_detail::empty;
    for (int r = 0; r < ranks; ++r)
        for (int k = 0; k < 64; ++k)
            sharded_detail::merge_pair(rows, stride, ranks, r, k, out.top);
    return sharded_detail::merge_stats(rows, stride, ranks, top_p, out);
}

// Rank is zero-based, -1 for unavailable, 64 for a known posterior outside
// the sorted list. Only the first 64 ranks are eligible for relaxed Top-K.
// Pass a strict decision for stochastic verification, otherwise use greedy argmax.
HDLAB_HD bool accept_draft_candidate(const RelaxVerifyConfig& cfg, bool thinking, int rank,
                                     float top1_logit, float draft_logit, double posterior,
                                     double entropy, double js = INFINITY, int strict = -1) {
    if (strict >= 0 ? strict != 0 : rank == 0) return true;
    if (!cfg.enabled || (cfg.thinking_only && !thinking) || rank < 0) return false;
    if (cfg.relax_topk > 1 && rank < 64 && rank < cfg.relax_topk &&
        cfg.relax_logit_delta >= 0 && cfg.relax_logit_delta <= FLT_MAX &&
        top1_logit - draft_logit <= cfg.relax_logit_delta) return true;
    if (cfg.typical_enabled && cfg.typical_eps > 0 && cfg.typical_alpha > 0 &&
        posterior > ::fmin(double(cfg.typical_eps), cfg.typical_alpha * ::exp(-entropy))) return true;
    return cfg.fuzzy_js_max > 0 && js >= 0 && js <= cfg.fuzzy_js_max;
}

HDLAB_HD bool verify_relaxed_row(const TopK64Row& row, int32_t candidate, bool thinking,
                                 const RelaxVerifyConfig& cfg, const DraftProposal* draft = nullptr,
                                 int strict = -1) {
    if (candidate < 0 || row.argmax < 0) return false;
    if (strict >= 0 ? strict != 0 : row.argmax == candidate) return true;
    if (!cfg.enabled || (cfg.thinking_only && !thinking)) return false;
    int rank = 0;
    while (rank < 64 && row.top[rank].global_id != candidate) ++rank;
    float x;
    if (rank < 64) {
        x = row.top[rank].logit;
    } else {
        int j = 0;
        while (j < 16 && row.support[j].global_id != candidate) ++j;
        if (j == 16) return false;
        x = row.support[j].logit;
    }
    const double js = cfg.fuzzy_js_max > 0 && draft ? sharded_detail::draft_js(row, *draft) : INFINITY;
    return accept_draft_candidate(cfg, thinking, rank, row.max_logit, x, row.probability(x),
                                  row.entropy(), js, strict);
}

// The list is sorted by original token ID on ties. Preserve the full mass
// for uncapped nucleus sampling and recompute it after explicit truncation.
inline bool draw_topk64(const TopK64Row &row, SamplingParams p, SampleOutput &out, Logprob *top,
                        const DraftProposal *proposal = nullptr) {
    if (row.argmax < 0 || p.logprobs_k > 64) return false;
    unsigned count = 64, choice = 0;
    double mass = row.raw_sum;
    const double temp = p.temperature ? p.temperature : 1;
    auto score = [&](unsigned j) { return (double(row.top[j].logit) - row.max_logit) / temp; };
    if (p.temperature) {
        if (p.top_k > 64 || (p.min_p && (!p.top_k || p.top_k > 64) &&
                              std::exp(score(63)) >= p.min_p)) return false;
        count = p.top_k ? p.top_k : 64;
        mass = row.sum;
        if (p.top_k || p.min_p) {
            mass = 0;
            for (unsigned i = 0; i < count; ++i) {
                double w = std::exp(score(i));
                if (!sampling_detail::kept_weight(p, w)) { count = i; break; }
                mass += w;
            }
        }
        double prefix = 0, target = p.top_p * mass;
        for (unsigned i = 0; i < count; ++i) {
            prefix += std::exp(score(i));
            if (prefix >= target) { count = i + 1; break; }
        }
        if (!p.top_k && !p.min_p && prefix < target) return false;
        mass = prefix;
        const auto rng = philox_pair(p.rng_seed, p.rng_offset);
        double total = mass;
        bool accepted = false;
        if (proposal) {
            total = 0;
            for (unsigned j = 0; j < count; ++j) {
                double prob = std::exp(score(j)) / mass;
                int id = row.top[j].global_id;
                if (id == proposal->chosen_id && proposal->accepts(prob, uniform_word(rng.x))) {
                    choice = j;
                    accepted = true;
                    break;
                }
                total += proposal->residual(id, prob);
            }
        }
        if (!accepted && proposal && total <= 1e-15) {
            choice = count > 1 && row.argmax == proposal->chosen_id;
        } else if (!accepted) {
            double target = uniform_word(proposal ? rng.y : rng.x) * total, cumulative = 0;
            for (unsigned j = 0; j < count; ++j) {
                double w = std::exp(score(j));
                cumulative += proposal ? proposal->residual(row.top[j].global_id, w / mass) : w;
                if (target < cumulative) { choice = j; break; }
            }
        }
    }
    auto entry = [&](unsigned j) {
        return Logprob{unsigned(row.top[j].global_id), sampling_detail::finite_logprob(score(j) - std::log(mass))};
    };
    out = {entry(choice), std::min(count, p.logprobs_k), p.rng_offset + bool(p.temperature)};
    if (!proposal && !p.logprobs_requested && !p.logprobs_k) out.chosen.logprob = 0;
    for (unsigned j = 0; j < out.top_count; ++j) top[j] = entry(j);
    return true;
}

// Asynchronous launchers. All arrays are device-resident. Gather only the m
// output records per rank into gathered[ranks,m] before launching the merge.
// local/global must not alias. Remaining inputs/outputs have one item per row.
// For exact fuzzy JS even outside Top-64, supply the same sparse draft on
// every rank at extraction and again at verification.
cudaError_t dsv41_extract_local_topk64_lse(const float* logits, int m, int shard_width, int vocab_offset,
                                         float temperature, TopK64Row* local, cudaStream_t stream,
                                         const DraftProposal* draft = nullptr);
cudaError_t dsv41_merge_sharded_topk64_lse(const TopK64Row* gathered, int m, int ranks, float top_p,
                                          TopK64Row* global, uint8_t* needs_full_fallback, cudaStream_t stream);
// Null thinking means outside <think>. Null draft disables fuzzy matching.
// strict_accept is optional, for callers with an existing stochastic decision.
cudaError_t dsv41_verify_relaxed_batch(const TopK64Row* global, const int32_t* candidates,
                                      const uint8_t* thinking, const DraftProposal* draft, int m,
                                      RelaxVerifyConfig cfg, uint8_t* accepted, cudaStream_t stream,
                                      const uint8_t* strict_accept = nullptr);

} // namespace hdlab::dsv41
