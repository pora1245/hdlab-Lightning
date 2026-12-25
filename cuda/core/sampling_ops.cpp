#include "sampling_ops.hpp"

#include <cmath>

namespace hdlab {
namespace {

using namespace sampling_detail;
HDLAB_HD bool better(Candidate a, Candidate b) {
    return a.score > b.score || (a.score == b.score && a.token < b.token);
}
HDLAB_HD void swap_items(Candidate& a, Candidate& b) {
    const Candidate tmp = a;
    a = b;
    b = tmp;
}
// Worst at the root, so extraction builds descending score order in place.
HDLAB_HD void sift(Candidate* items, uint32_t i, uint32_t n) {
    while (i < n / 2) {
        uint32_t child = 2 * i + 1;
        if (child + 1 < n && better(items[child], items[child + 1])) ++child;
        if (!better(items[i], items[child])) break;
        swap_items(items[i], items[child]);
        i = child;
    }
}
HDLAB_HD void sort_scores(Candidate* items, uint32_t n) {
    for (uint32_t i = n / 2; i > 0; --i) sift(items, i - 1, n);
    for (uint32_t i = n; i > 1; --i) {
        swap_items(items[0], items[i - 1]);
        sift(items, 0, i - 1);
    }
}

HDLAB_HD SampleStatus sample_impl(const SampleInput& in, SampleBuffers b, SampleOutput& out) {
    const auto& p = in.params;
    if (!valid(in)) return SampleStatus::Invalid;
    const bool greedy = p.temperature == 0;
    if ((!greedy && (!b.scratch || b.capacity < in.vocab)) ||
        (p.logprobs_k && (!b.top || b.top_capacity < p.logprobs_k))) return SampleStatus::Capacity;
    if (!greedy && p.rng_offset == UINT64_MAX) return SampleStatus::RngExhausted;

    Candidate best{};
    auto* items = b.scratch;
    uint32_t n = 0;
    for (uint32_t id = 0; id < in.vocab; ++id) {
        const float logit = in.logits[id];
        if (logit == -INFINITY) continue;
        if (!finite_float(logit)) return SampleStatus::Numerical;
        const double score = penalized(in,id,logit);
        if (!allows(in.grammar, id) || !allows(in.lang_guard, id)) continue;
        Candidate c{score, id};
        if (!n || better(c, best)) best = c;
        if (!greedy) items[n] = c;
        ++n;
    }
    if (!n) return SampleStatus::Empty;
    if (greedy) {
        out = {{best.token, 0}, 0, p.rng_offset};
        if (!p.logprobs_requested && !p.logprobs_k) return SampleStatus::Ok;
        // Keep the scratch-free greedy contract. Rank by original double
        // scores, even when two output logprobs round to the same float.
        const unsigned k = p.logprobs_k < n ? p.logprobs_k : n;
        Candidate current = best;
        double mass = 0;
        for (unsigned rank = 0; rank < k || !rank; ++rank) {
            Candidate next{-INFINITY,0};
            for (uint32_t id = 0; id < in.vocab; ++id) {
                if (in.logits[id] == -INFINITY || !allows(in.grammar,id) || !allows(in.lang_guard,id)) continue;
                Candidate c{penalized(in,id,in.logits[id]),id};
                if (!rank) mass += ::exp(c.score-best.score);
                if (better(current,c) && better(c,next)) next = c;
            }
            if (k) b.top[rank] = {current.token,finite_logprob(current.score-best.score-::log(mass))};
            current = next;
        }
        out = {{best.token,finite_logprob(-::log(mass))},k,p.rng_offset};
        return SampleStatus::Ok;
    }

    // Positive temperature preserves order. Center first for tiny temperatures.
    sort_scores(items, n);
    if (p.top_k && p.top_k < n) n = p.top_k;
    double mass = 0;
    for (uint32_t i = 0; i < n; ++i) {
        items[i].score = (items[i].score - best.score) / p.temperature;
        const double weight = ::exp(items[i].score);
        if (!kept_weight(p, weight)) {
            n = i;
            break;
        }
        mass += weight;
    }
    if (!n) return SampleStatus::Empty;
    if (p.top_p < 1) {
        const double target = p.top_p * mass;
        mass = 0;
        for (uint32_t i = 0; i < n; ++i) {
            mass += ::exp(items[i].score);
            if (mass >= target) {
                n = i + 1;
                break;
            }
        }
    }
    const auto rng = philox_pair(p.rng_seed, p.rng_offset);
    const auto* q = in.proposal;
    uint32_t chosen = 0;
    double total = mass;
    bool accepted = false;
    if (q) {
        total = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const double pv = ::exp(items[i].score) / mass;
            if (items[i].token == uint32_t(q->chosen_id) && q->accepts(pv, uniform_word(rng.x))) {
                chosen = i;
                accepted = true;
                break;
            }
            total += q->residual(items[i].token, pv);
        }
    }
    if (!accepted && q && total <= 1e-15) {
        chosen = n > 1 && items[0].token == uint32_t(q->chosen_id) ? 1 : 0;
    } else if (!accepted) {
        double cumulative = 0;
        const double target = uniform_word(q ? rng.y : rng.x) * total;
        for (uint32_t i = 0; i < n; ++i) {
            const double weight = ::exp(items[i].score);
            cumulative += q ? q->residual(items[i].token, weight / mass) : weight;
            if (target < cumulative) {
                chosen = i;
                break;
            }
        }
    }
    const double log_mass = ::log(mass);
    const uint32_t k = p.logprobs_k < n ? p.logprobs_k : n;
    for (uint32_t i = 0; i < k; ++i)
        b.top[i] = {items[i].token, finite_logprob(items[i].score - log_mass)};
    out = {{items[chosen].token, (q || p.logprobs_requested) ?
             finite_logprob(items[chosen].score - log_mass) : 0.f}, k, p.rng_offset + 1};
    return SampleStatus::Ok;
}

} // namespace

SampleStatus sample_token(const SampleInput& in, SampleBuffers buffers, SampleOutput& out) {
    return sample_impl(in, buffers, out);
}

#ifdef __CUDACC__
__global__ void sample_rows(const SampleInput* inputs, const SampleBuffers* buffers,
                            SampleOutput* outputs, SampleStatus* status, uint32_t active_rows) {
    const uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < active_rows) status[row] = sample_impl(inputs[row], buffers[row], outputs[row]);
}
#endif

} // namespace hdlab

#ifdef __CUDACC__
#include "sampling_parallel.cuh"
#endif
