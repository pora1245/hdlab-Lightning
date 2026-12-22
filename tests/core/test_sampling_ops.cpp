#include "core/sampling_ops.hpp"
#include "check.hpp"
#include "sampling_extremes.hpp"
#include <algorithm>
#include <cmath>

using namespace hdlab;

static bool close_to(float logprob, double probability) {
    return std::abs(std::exp(double(logprob)) - probability) < 1e-6;
}

int main() {
    // A shared committed histogram plus the inclusive verify prefix must
    // score exactly like a separately materialized history at every depth.
    {
        const float logits[]{4, 2, -1, -3};
        uint32_t packed[20]{2, 0, 1, 0}, dense[]{2, 0, 1, 0};
        SamplingParams params{};
        params.repetition_penalty = 1.25f;
        params.presence_penalty = 0.3f;
        params.frequency_penalty = 0.7f;
        for (unsigned j = 0; j < 16; ++j) {
            packed[4 + j] = (j * j + j / 3) % 4;
            ++dense[packed[4 + j]];
            SampleInput chain{logits, 4, packed, {}, {}, params, j + 1};
            SampleInput full{logits, 4, dense, {}, {}, params};
            for (unsigned i = 0; i < 4; ++i)
                CHECK(sampling_detail::penalized(chain, i, logits[i]) ==
                      sampling_detail::penalized(full, i, logits[i]));
        }
    }
    for (const auto& test : sampling_extremes) {
        const uint32_t counts[]{1,1,0};
        SampleInput in{test.logits,test.vocab,counts};
        in.params = test.params();
        Candidate work[3]{};
        Logprob top[2]{};
        SampleOutput out{};
        CHECK(sample_token(in,{work,3,top,2},out) == SampleStatus::Ok);
        CHECK(out.chosen.token == 0 && out.chosen.logprob == 0);
        CHECK(out.top_count == (test.temperature ? 1u : 2u));
        CHECK(top[0].token == 0 && top[0].logprob == 0);
        if (!test.temperature) CHECK(top[1].token == 1 && top[1].logprob == -FLT_MAX);
    }
    {
        float equal[]{0,0};
        SampleInput pair{equal,2};
        pair.params.temperature = 0;
        pair.params.logprobs_requested = true;
        SampleOutput result{};
        CHECK(sample_token(pair,{},result) == SampleStatus::Ok);
        CHECK(result.top_count == 0 && close_to(result.chosen.logprob,0.5));
    }
    CHECK(philox_word(0, 0) == 0x6627e8d5u);
    CHECK(philox_word(1, 0) != philox_word(0, 0));
    CHECK(philox_word(0, 0) != philox_word(0, 1ULL << 32));
    CHECK(philox_word(0, 0) != philox_word(1ULL << 32, 0));
    float scores[]{4, 2, -1, 8, 9};
    uint32_t counts[]{2, 0, 1, 0, 0};
    uint32_t grammar = 0b01111, language = 0b10111;
    SampleInput in{scores, 5, counts, {&grammar, 1}, {&language, 1}};
    auto& p = in.params;
    p.repetition_penalty = 2;
    p.temperature = 0;
    p.rng_offset = 345;
    p.logprobs_requested = true;
    p.logprobs_k = 3;
    Candidate work[5]{};
    Logprob top[5]{};
    SampleBuffers b{work, 5, top, 5};
    SampleOutput out{};
    CHECK(sample_token(in, {nullptr, 0, top, 3}, out) == SampleStatus::Ok);
    CHECK(out.chosen.token == 0 && out.next_rng_offset == 345 && out.top_count == 3);
    const double greedy_mass = 2 + std::exp(-4.);
    CHECK(top[0].token == 0 && top[1].token == 1 && top[2].token == 2);
    CHECK(out.chosen.logprob == top[0].logprob && close_to(top[0].logprob,1/greedy_mass));
    CHECK(top[1].logprob == top[0].logprob && close_to(top[2].logprob,std::exp(-4.)/greedy_mass));
    p.presence_penalty = 0.5;
    p.frequency_penalty = 0.25;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok && out.chosen.token == 1);
    p.temperature = 2;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok);
    CHECK(out.next_rng_offset == 346 && top[0].token == 1 && top[1].token == 0 && top[2].token == 2);
    const double mass = std::exp(1.) + std::exp(.5) + std::exp(-1.375);
    CHECK(close_to(top[0].logprob, std::exp(1.) / mass));
    CHECK(close_to(top[1].logprob, std::exp(.5) / mass));
    CHECK(close_to(top[2].logprob, std::exp(-1.375) / mass));
    SampleOutput again{};
    CHECK(sample_token(in, b, again) == SampleStatus::Ok);
    CHECK(again.chosen.token == out.chosen.token && again.chosen.logprob == out.chosen.logprob);
    language = 16;
    CHECK(sample_token(in, b, out) == SampleStatus::Empty);
    language = 32;
    CHECK(sample_token(in, b, out) == SampleStatus::Invalid);
    language = 31;
    in.grammar = {};
    in.lang_guard = {};
    in.counts = nullptr;
    p = {};
    p.logprobs_requested = true;
    p.logprobs_k = 5;
    // Weights in sorted order are 8,4,2,1,1. The first filtering stage
    // drops id 4, the second drops id 0, the third keeps exactly two.
    float logits[]{0, std::log(2.f), std::log(8.f), std::log(4.f), 0};
    in.logits = logits;
    p.top_k = 4;
    p.min_p = .2;
    p.top_p = .8;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok);
    CHECK(out.top_count == 2 && top[0].token == 2 && top[1].token == 3);
    CHECK(close_to(top[0].logprob, 2. / 3) && close_to(top[1].logprob, 1. / 3));
    CHECK(out.chosen.token == 2 && out.chosen.logprob == top[0].logprob);
    p.top_p = .55;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok && out.top_count == 1);
    CHECK(out.chosen.logprob == 0 && out.next_rng_offset == 1);
    p.top_p = 1;
    p.min_p = 0;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok && out.top_count == 4);
    CHECK(top[3].token == 0 && close_to(top[3].logprob, 1. / 15));
    std::fill_n(logits, 5, 0.f);
    p.top_p = .5;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok && out.top_count == 2);
    CHECK(top[0].token == 0 && top[1].token == 1 && close_to(top[1].logprob, .5));
    p.top_p = 0;
    CHECK(sample_token(in,b,out) == SampleStatus::Ok && out.top_count == 1);
    p.min_p = 2;
    CHECK(sample_token(in,b,out) == SampleStatus::Empty);
    p.min_p = 0;
    p.rng_offset = UINT64_MAX;
    CHECK(sample_token(in, b, out) == SampleStatus::RngExhausted);
    p.temperature = 0;
    CHECK(sample_token(in, b, out) == SampleStatus::Ok && out.next_rng_offset == UINT64_MAX);
    p = {};
    CHECK(sample_token(in, b, out) == SampleStatus::Ok);
    CHECK(!out.top_count && out.chosen.logprob == 0);
    CHECK(sample_token(in, {}, out) == SampleStatus::Capacity);
    logits[4] = NAN;
    CHECK(sample_token(in, b, out) == SampleStatus::Numerical);
    logits[4] = -INFINITY;
    p.top_k = 6;
    CHECK(sample_token(in, b, out) == SampleStatus::Invalid);
    p.top_k = 0;
    p.repetition_penalty = 0;
    CHECK(sample_token(in, b, out) == SampleStatus::Invalid);
    p.repetition_penalty = 1;
    p.temperature = INFINITY;
    CHECK(sample_token(in, b, out) == SampleStatus::Invalid);

    // FP32 exp rounds the second weight up to min_p. Double excludes it.
    float boundary[]{0.f,-.1f};
    SampleInput edge{boundary,2};
    edge.params.min_p = 0.904837429523468f;
    edge.params.logprobs_requested = true;
    edge.params.logprobs_k = 2;
    CHECK(sample_token(edge,b,out) == SampleStatus::Ok && out.top_count == 1);
    CHECK(out.chosen.token == 0 && out.chosen.logprob == 0);

    float wide[35]{};
    uint32_t bits[]{0, 4};
    SampleInput mask{wide, 35, nullptr, {bits, 2}};
    mask.params.temperature = 0;
    CHECK(sample_token(mask, {}, out) == SampleStatus::Ok && out.chosen.token == 34);
    mask.grammar.count = 1;
    CHECK(sample_token(mask, {}, out) == SampleStatus::Invalid);
    // Independent rows with a shared guard and different grammar masks.
    float mixed[]{6, 3, 3, 0, 9};
    uint32_t seen[]{1, 0, 0, 0, 0};
    uint32_t row_masks[]{0b00101, 0b11111}, guard = 0b01111;
    SampleInput rows[2]{};
    SampleOutput results[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        rows[i] = {mixed, 5, seen, {row_masks+i, 1}, {&guard, 1}};
        auto& q = rows[i].params;
        q.temperature = float(i);
        q.top_p = .9f;
        q.min_p = .1f;
        q.repetition_penalty = 2;
        q.presence_penalty = .25f;
        q.frequency_penalty = .25f;
        q.logprobs_requested = true;
        q.logprobs_k = 5;
        q.rng_offset = 100+i;
        CHECK(sample_token(rows[i], b, results[i]) == SampleStatus::Ok);
    }
    CHECK(results[0].chosen.token == 2 && results[0].next_rng_offset == 100);
    CHECK(results[1].top_count == 3 && results[1].next_rng_offset == 102);
    CHECK(top[0].token == 1 && top[1].token == 2 && top[2].token == 0);
    CHECK(close_to(top[2].logprob, std::exp(-.5)/(2+std::exp(-.5))));
    mixed[4] = INFINITY; // Even masked nonfinite logits are errors.
    CHECK(sample_token(rows[1], b, out) == SampleStatus::Numerical);
    std::fill_n(mixed, 5, -INFINITY);
    CHECK(sample_token(rows[1], b, out) == SampleStatus::Empty);

    // A tie crossing both the compact-set size and the nucleus boundary.
    constexpr unsigned width = 4097;
    float flat[width]{};
    Candidate candidates[width]{};
    SampleInput uniform{flat, width};
    uniform.params.top_p = .9f;
    uniform.params.logprobs_requested = true;
    uniform.params.logprobs_k = 5;
    unsigned kept = unsigned(std::ceil(double(uniform.params.top_p)*width));
    uniform.params.top_k = width+37;
    CHECK(sampling_detail::uniform_candidates(uniform) == width);
    CHECK(sample_token(uniform, {candidates,width,top,5}, out) == SampleStatus::Invalid);
    for (unsigned k : {0u, width}) {
        uniform.params.top_k = k;
        for (uint64_t offset : {0ULL, 1ULL, 1ULL << 40}) {
            uniform.params.rng_offset = offset;
            CHECK(sample_token(uniform, {candidates,width,top,5}, out) == SampleStatus::Ok);
            double u = (double(philox_word(0,offset))+.5)*0x1p-32;
            CHECK(out.chosen.token == unsigned(u*kept) && out.next_rng_offset == offset+1);
            CHECK(out.top_count == 5 && close_to(out.chosen.logprob, 1./kept));
            for (unsigned i=0; i<5; ++i) CHECK(top[i].token == i);
        }
    }
    std::puts("sampling_ops passed");
}
