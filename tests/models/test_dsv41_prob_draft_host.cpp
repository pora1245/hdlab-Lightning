#include "models/deepseek_v41_flash/dsv41_prob_draft.hpp"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace hdlab;
using namespace hdlab::dsv41;
using namespace hdlab::dsv41::prob_draft;

namespace {
void check_top() {
    // Unequal shard widths, nonzero base, ties within and across ranks.
    for (unsigned n = 1; n <= 16; ++n) {
        std::vector<DraftTopK> gathered(3 * n * 16);
        for (unsigned slot = 0; slot < n; ++slot) {
            std::vector<DraftTopK> all;
            for (unsigned r = 0; r < 3; ++r) {
                const unsigned width = 13 + r * 29;
                float b[80], a[80];
                for (unsigned j = 0; j < width; ++j) {
                    b[j] = float((j * 7 + slot) % 11);
                    a[j] = float((j + r + slot) % 3);
                    all.push_back({b[j] + a[j], 100 * r + j});
                }
                assert(local_top16(b, a, width, 100 * r, &gathered[(r * n + slot) * 16]));
            }
            std::sort(all.begin(), all.end(), [](auto a, auto b) {
                if (a.logit == b.logit) return a.token_id < b.token_id;
                return a.logit > b.logit;
            });
            SamplingParams p{};
            p.temperature = 0;
            auto q = merge(gathered.data(), 3, n, slot, p, 0);
            assert(q.count == 1 && unsigned(q.chosen_id) == all[0].token_id && q.chosen_prob == 1);
            p.temperature = 0.8f;
            q = merge(gathered.data(), 3, n, slot, p, 4);
            assert(q.count == 16);
            double total = 0;
            for (unsigned i = 0; i < 16; ++i) total += std::exp((all[i].logit-all[0].logit)/double(p.temperature));
            for (unsigned i = 0; i < 16; ++i) {
                assert(unsigned(q.ids[i]) == all[i].token_id);
                assert(q.probs[i] == float(std::exp((all[i].logit-all[0].logit)/double(p.temperature))/total));
            }
        }
    }
}

void check_large_shards() {
    // Cross a full warp, a CTA and many queue wraps, with an uneven last shard.
    constexpr unsigned widths[]{43008, 43008, 43264};
    DraftTopK gathered[48];
    std::vector<float> scores;
    unsigned offset = 0;
    for (unsigned r = 0; r < 3; ++r) {
        std::vector<float> bias(widths[r]), base(widths[r]);
        for (unsigned j = 0; j < widths[r]; ++j) {
            bias[j] = float(philox_word(7, offset+j) % 4096);
            base[j] = float(j % 13);
            scores.push_back(bias[j] + base[j]);
        }
        assert(local_top16(bias.data(), base.data(), widths[r], offset, gathered + 16*r));
        offset += widths[r];
    }
    SamplingParams p{};
    p.temperature = 0;
    const auto q = merge(gathered, 3, 1, 0, p, 0);
    SampleOutput out{};
    assert(sample_token({scores.data(), offset, nullptr, {}, {}, p}, {}, out) == SampleStatus::Ok);
    assert(out.chosen.token == unsigned(q.chosen_id));
    p.temperature = 1;
    const auto all = merge(gathered, 3, 1, 0, p, 0);
    assert(all.count == 16);
    for (unsigned i = 0; i < all.count; ++i) {
        const auto best = std::max_element(scores.begin(), scores.end());
        assert(best - scores.begin() == all.ids[i]);
        *best = -INFINITY;
    }
}

void check_filters() {
    float a[18]{}, b[18]{};
    DraftTopK row[16];
    assert(local_top16(a, b, 18, 10, row));
    SamplingParams p{};
    p.top_k = 8;
    p.top_p = .5f;
    p.rng_seed = 77;
    p.rng_offset = 1ull << 40;
    for (unsigned step = 0; step < max_draft_k; ++step) {
        const auto q = merge(row, 1, 1, 0, p, step);
        const auto word = philox_word(p.rng_seed ^ draft_seed_tag, p.rng_offset + step);
        assert(q.count == 4 && q.chosen_prob == .25f && q.chosen_id == 10 + int(word >> 30));
    }
    p.top_p = 0;
    assert(merge(row, 1, 1, 0, p, 2).count == 1);
    p.top_p = 1;
    p.rng_offset = UINT64_MAX - 1;
    assert(!merge(row, 1, 1, 0, p, 1).count);
    p.rng_offset = 0;
    p.temperature = NAN;
    assert(!merge(row, 1, 1, 0, p, 0).count);
    p.temperature = 1;
    a[0] = NAN;
    a[1] = INFINITY;
    a[2] = -INFINITY;
    a[3] = b[3] = FLT_MAX;
    a[4] = -FLT_MAX;
    assert(!local_top16(a, b, 5, 0, row));
    assert(row[0].token_id == 4 && row[1].token_id == UINT32_MAX);
    assert(!local_top16(a, b, 4, 0, row));
    assert(!merge(row, 1, 1, 0, p, 0).count);
    row[0] = {INFINITY, 1};
    assert(!merge(row, 1, 1, 0, p, 0).count);
    a[0] = FLT_MAX;
    a[1] = -FLT_MAX;
    p.min_p = .05f;
    row[0] = {0, 0};
    row[1] = {-3, 1};
    assert(merge(row, 1, 1, 0, p, 0).count == 1);
    p.min_p = 0;
    assert(merge(row, 1, 1, 0, p, 0).count == 2);
    assert(local_top16(a, b, 2, 0, row));
    p.temperature = FLT_MIN;
    assert(merge(row, 1, 1, 0, p, 0).count == 1);
}

void check_verify() {
    for (unsigned n = 1; n <= 16; ++n) {
        std::vector<int64_t> chain(n * 5);
        std::vector<SampleOutput> out(n * 6);
        std::vector<SampleStatus> status(n * 6);
        std::vector<DraftStops> stops(n);
        for (unsigned s = 0; s < n; ++s)
            for (unsigned i = 0; i < 5; ++i) chain[i*n+s] = 10*s+i;
        for (unsigned k = 0; k <= 5; ++k)
            for (unsigned fail = 0; fail <= k; ++fail)
                for (unsigned s = 0; s < n; ++s) {
                    for (unsigned i = 0; i <= k; ++i) {
                        status[6*s+i] = i > fail ? SampleStatus::Invalid : SampleStatus::Ok;
                        out[6*s+i].chosen.token = i == fail ? 999 : 10*s+i;
                    }
                    DraftCommit c{};
                    verify_into(c, out.data(), status.data(), chain.data(), n, s, k);
                    assert(c.status == SampleStatus::Ok && !c.stopped && c.accepted == fail);
                    assert(c.count == fail + 1 && c.tokens[fail] == 999);
                    for (unsigned i = 0; i < fail; ++i) assert(c.tokens[i] == 10*s+i);
                    const uint32_t ids[]{777, 999, 10*s+1};
                    stops[s] = {ids, 3};
                    verify_into(c, out.data(), status.data(), chain.data(), n, s, k, stops.data());
                    assert(c.stopped && c.count == std::min(2u, fail+1) && c.accepted == std::min(2u, fail));
                    stops[s] = {};
                    status[6*s+fail] = SampleStatus::Numerical;
                    verify_into(c, out.data(), status.data(), chain.data(), n, s, k);
                    assert(!c.count && !c.accepted && c.status == SampleStatus::Numerical);
                }
    }
}

void check_residual() {
    assert(accept_probability(.25, .5) == .5 && accept_probability(.75, .5) == 1);
    assert(!accept_probability(0, .5) && !accept_probability(.5, 0));
    DraftProposal q{{0,1}, {.5f,.5f}, 0, .5f, 2};
    assert(q.accepts(.25, .49999) && !q.accepts(.25, .5));
    double p[]{.5, .5, 0}, r[3];
    assert(residual_distribution(p, 3, q, r) == 0 && !r[0] && !r[1] && !r[2]);
    assert(reject_sample(p, 3, q, {UINT32_MAX, 0}, r) == 0);
    p[0] = 0;
    p[1] = .625;
    p[2] = .375;
    assert(residual_distribution(p, 3, q, r) == .5 && !r[0] && r[1] == .25 && r[2] == .75);
    assert(reject_sample(p, 3, q, {0, 0}, r) == 1);
    assert(reject_sample(p, 3, q, {0, UINT32_MAX}, r) == 2);
    q.chosen_prob = 0;
    assert(reject_sample(p, 3, q, {}, r) == UINT32_MAX);
}

void statistical(float temperature) {
    constexpr unsigned vocab = 8, draws = 100000, reference_draws = 10 * draws;
    const float target[vocab]{2.3f, 1.8f, 1.45f, .7f, .25f, -.1f, -1, -4};
    const float draft[vocab]{1.7f, 2.2f, 1.1f, .2f, 1.8f, -.1f, -1, -4};
    const float zero[vocab]{};
    DraftTopK row[16];
    assert(local_top16(draft, zero, vocab, 0, row));
    SamplingParams p{};
    p.temperature = temperature;
    p.top_p = .95f;
    p.min_p = .05f;
    p.rng_seed = 0x71cb02;
    SampleInput in{target, vocab, nullptr, {}, {}, p};
    Candidate scratch[vocab];
    SampleBuffers buffers{scratch, vocab};
    SampleOutput out{};
    // Independently filter the already descending target, without rounding
    // through float log probabilities. Use a larger direct control histogram
    // so its sampling noise does not dominate the two-sample comparison.
    double expected[vocab]{}, residual[vocab], mass = 0;
    for (unsigned i = 0; i < vocab; ++i) {
        const double w = std::exp((double(target[i]) - target[0]) / temperature);
        if (w >= p.min_p) {
            expected[i] = w;
            mass += w;
        }
    }
    const double limit = mass * p.top_p;
    mass = 0;
    for (auto& w : expected) {
        if (mass >= limit) w = 0;
        mass += w;
    }
    for (auto& w : expected) w /= mass;
    assert(std::abs(std::accumulate(expected, expected+vocab, 0.) - 1) < 1e-12);
    unsigned corrected[vocab]{}, direct[vocab]{}, accepted = 0;
    in.params = p;
    for (unsigned i = 0; i < draws; ++i) {
        p.rng_offset = i;
        const auto q = merge(row, 1, 1, 0, p, 0);
        in.params.rng_offset = i;
        in.proposal = &q;
        assert(sample_token(in, buffers, out) == SampleStatus::Ok);
        const auto token = reject_sample(expected, vocab, q, philox_pair(p.rng_seed, i), residual);
        assert(token < vocab && token == out.chosen.token);
        ++corrected[token];
        accepted += token == unsigned(q.chosen_id);
    }
    in.proposal = nullptr;
    for (unsigned i = 0; i < reference_draws; ++i) {
        in.params.rng_offset = i;
        assert(sample_token(in, buffers, out) == SampleStatus::Ok);
        ++direct[out.chosen.token];
    }
    double tv = 0, baseline = 0, pair = 0;
    for (unsigned i = 0; i < vocab; ++i) {
        tv += .5 * std::abs(double(corrected[i])/draws - expected[i]);
        baseline += .5 * std::abs(double(direct[i])/reference_draws - expected[i]);
        pair += .5 * std::abs(double(corrected[i])/draws - double(direct[i])/reference_draws);
    }
    std::printf("T=%.1f draws=%u direct_draws=%u accepted=%u TVD corrected=%.6f direct=%.6f paired=%.6f\n",
                temperature, draws, reference_draws, accepted, tv, baseline, pair);
    assert(accepted && accepted < draws && tv < .005 && baseline < .005 && pair < .005);
}
} // namespace

int main() {
    check_top();
    check_large_shards();
    check_filters();
    check_verify();
    check_residual();
    for (float t : {.6f, .8f, 1.f}) statistical(t);
    std::puts("DSpark probabilistic draft host tests passed");
}
