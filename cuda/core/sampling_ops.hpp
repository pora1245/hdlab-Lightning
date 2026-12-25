#pragma once

#include "sm80_common.hpp"
#include <cfloat>

namespace hdlab {

struct SamplingParams {
    float temperature{1}, top_p{1}, min_p{}, repetition_penalty{1};
    float presence_penalty{}, frequency_penalty{};
    uint32_t top_k{}, logprobs_k{};
    bool logprobs_requested{};
    uint64_t rng_seed{}, rng_offset{};
};
struct TokenMask {
    const uint32_t* words{};
    uint32_t count{};
};
struct DraftProposal {
    int32_t ids[16];
    // Exactly represents every probability on the 32-bit Philox grid.
    double probs[16];
    int32_t chosen_id;
    double chosen_prob;
    uint32_t count;

    HDLAB_HD double residual(uint32_t id, double probability) const {
        for (unsigned i = 0; i < count; ++i)
            if (uint32_t(ids[i]) == id)
                return probability > probs[i] ? probability - probs[i] : 0.;
        return probability;
    }
    HDLAB_HD bool accepts(double px, double u) const {
        return px > 0 && (px >= chosen_prob || u * chosen_prob < px);
    }
};
inline constexpr uint64_t draft_seed_tag = 0x44464c3250524f50ULL;

struct SampleInput {
    const float* logits{};
    uint32_t vocab{};
    // Optional chain IDs follow the dense histogram at counts[vocab].
    // This length occupies existing padding and includes the current row.
    uint32_t extra_count{};
    const uint32_t* counts{};
    TokenMask grammar{}, lang_guard{};
    SamplingParams params{};
    const DraftProposal* proposal{};

    HDLAB_HD SampleInput(const float* scores = nullptr, uint32_t size = 0,
                         const uint32_t* history = nullptr, TokenMask mask = {},
                         TokenMask language = {}, SamplingParams sampling = {}, uint32_t chain = 0,
                         const DraftProposal* q = nullptr)
        : logits(scores), vocab(size), extra_count(chain), counts(history),
          grammar(mask), lang_guard(language), params(sampling), proposal(q) {}
};
struct Candidate {
    double score{};
    uint32_t token{};
};
struct Logprob {
    uint32_t token{};
    float logprob{};
};
struct SampleOutput {
    Logprob chosen{};
    uint32_t top_count{};
    uint64_t next_rng_offset{};
};
struct SampleBuffers {
    Candidate* scratch{};
    uint32_t capacity{};
    Logprob* top{};
    uint32_t top_capacity{};
};
enum class SampleStatus : uint32_t { Ok, Invalid, Capacity, Empty, Numerical, RngExhausted };

namespace sampling_detail {
HDLAB_HD bool kept_weight(const SamplingParams& p, double w) {
    return !p.temperature || (w > 0.0 && w >= p.min_p);
}
HDLAB_HD float finite_logprob(double lp) {
    if (!(lp == lp)) return 0.f;
    const double lo = -static_cast<double>(FLT_MAX);
    return static_cast<float>(lp < lo ? lo : (lp > 0.0 ? 0.0 : lp));
}
HDLAB_HD bool finite_float(float x) { return x >= -FLT_MAX && x <= FLT_MAX; }
HDLAB_HD bool valid_mask(TokenMask m, uint32_t vocab) {
    if (!m.words) return !m.count;
    if (m.count != ceil_div(vocab, 32)) return false;
    return !(vocab % 32) || !(m.words[m.count - 1] >> (vocab % 32));
}
HDLAB_HD bool allows(TokenMask m, uint32_t id) {
    return !m.words || (m.words[id / 32] & (1u << (id % 32)));
}
HDLAB_HD unsigned uniform_candidates(const SampleInput& in) {
    const unsigned k = in.params.top_k;
    return k && k < in.vocab ? k : in.vocab;
}
HDLAB_HD bool valid(const SampleInput& in) {
    const auto& p = in.params;
    return (!p.temperature || !in.proposal ||
            (in.proposal->count && in.proposal->count <= 16 &&
             uint32_t(in.proposal->chosen_id) < in.vocab &&
             in.proposal->chosen_prob > 0 && in.proposal->chosen_prob <= 1)) &&
        in.vocab && in.logits && (!in.extra_count || in.counts) && finite_float(p.temperature) && p.temperature >= 0 &&
        finite_float(p.repetition_penalty) && p.repetition_penalty > 0 &&
        finite_float(p.presence_penalty) && finite_float(p.frequency_penalty) &&
        p.min_p >= 0 && finite_float(p.min_p) && p.top_p >= 0 && p.top_p <= 1 &&
        p.top_k <= in.vocab && p.logprobs_k <= in.vocab &&
        (p.logprobs_requested || !p.logprobs_k) &&
        valid_mask(in.grammar, in.vocab) && valid_mask(in.lang_guard, in.vocab);
}

HDLAB_HD double penalized(const SampleInput& in, uint32_t id, float logit) {
    const auto& p = in.params;
    double score = logit;
    uint32_t count = in.counts ? in.counts[id] : 0;
    for (uint32_t j = 0; j < in.extra_count; ++j)
        count += in.counts[in.vocab + j] == id;
    if (count) {
        score = score > 0 ? score / p.repetition_penalty : score * p.repetition_penalty;
        score -= p.presence_penalty + double(count) * p.frequency_penalty;
    }
    return score;
}
} // namespace sampling_detail

// Philox4x32-10. One counter per draw, with independent acceptance and correction lanes.
struct PhiloxPair { uint32_t x, y; };
HDLAB_HD double uniform_word(uint32_t word) { return (double(word) + 0.5) * 0x1p-32; }
HDLAB_HD PhiloxPair philox_pair(uint64_t seed, uint64_t offset) {
    uint32_t x = uint32_t(offset), y = uint32_t(offset >> 32), z = 0, w = 0;
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for (unsigned i = 0; i < 10; ++i) {
        uint64_t a = 0xd2511f53ULL * x, b = 0xcd9e8d57ULL * z;
        x = uint32_t(b >> 32) ^ y ^ k0;
        y = uint32_t(b);
        z = uint32_t(a >> 32) ^ w ^ k1;
        w = uint32_t(a);
        k0 += 0x9e3779b9u;
        k1 += 0xbb67ae85u;
    }
    return {x, y};
}
HDLAB_HD uint32_t philox_word(uint64_t seed, uint64_t offset) {
    return philox_pair(seed, offset).x;
}

// Greedy top logprobs use the full penalized distribution at unit temperature.
// All buffers are prebound and per row. Greedy needs no scratch. Stochastic
// needs vocab candidates. Publish the returned offset only on commit.
SampleStatus sample_token(const SampleInput&, SampleBuffers, SampleOutput&);

#ifdef __CUDACC__
__global__ void sample_rows(const SampleInput* inputs, const SampleBuffers* buffers,
                            SampleOutput* outputs, SampleStatus* status, uint32_t active_rows);
#endif

} // namespace hdlab
