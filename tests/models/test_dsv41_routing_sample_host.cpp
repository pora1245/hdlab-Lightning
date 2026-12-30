// SPDX-License-Identifier: Apache-2.0
#include "models/deepseek_v41_flash/dsv41_routing_policy.hpp"
#include "models/deepseek_v41_flash/dsv41_sharded_sample.cuh"

#include "models/deepseek_v41_flash/dsv41_dspark.hpp"
#include <algorithm>
#include "core/decode_graph_policy.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

using namespace hdlab;
using namespace hdlab::dsv41;

namespace {
void check_policy() {
    // Deliberately shuffled. Top four hold 98.4375%, top five 99.479...%.
    constexpr std::array<int32_t, 6> original_ids{4, 0, 2, 5, 1, 3};
    constexpr std::array<float, 6> original{.015625f, .5f, .3125f, .0078125f, .4375f, .2265625f};
    const uint8_t mask[]{1, 0};
    RoutingPolicy p{};
    auto ids = original_ids;
    auto w = original;
    apply_routing_policy_row(p, 0, 6, ids.data(), w.data());
    p.active_row_mask = mask;
    apply_routing_policy_row(p, 0, 6, ids.data(), w.data());
    assert(ids == original_ids && !std::memcmp(w.data(), original.data(), sizeof(w)));
    apply_routing_policy_row(p, 1, 6, ids.data(), w.data());
    for (int j = 0; j < 6; ++j) assert(ids[j] == -1 && w[j] == 0 && !std::signbit(w[j]));

    auto check = [&](float mass, int floor, float tau, bool renorm, int expected) {
        ids = original_ids;
        w = original;
        p.mass_threshold = mass;
        p.min_experts = floor;
        p.relative_drop_tau = tau;
        p.renorm_surviving = renorm;
        apply_routing_policy_row(p, 0, 6, ids.data(), w.data());
        const float prefix = expected == 4 ? 1.4765625f : 1.4921875f;
        for (int j = 0; j < 6; ++j) {
            if (j >= expected) {
                assert(ids[j] == -1 && w[j] == 0);
                continue;
            }
            assert(ids[j] == j);
            const auto idx = std::find(original_ids.begin(), original_ids.end(), j) - original_ids.begin();
            assert(std::abs(w[j] - original[idx] * (renorm ? 1.5f / prefix : 1.f)) < 2e-7f);
        }
        assert(std::accumulate(w.begin(), w.end(), 0.f) == (renorm ? 1.5f : prefix));
    };
    check(.99f, 4, 0, true, 5);
    check(.98f, 4, 0, true, 4);
    check(.98f, 5, 0, true, 5);
    check(.984375f, 1, 0, false, 4);
    check(1, 4, .01f, true, 5);
    check(1, 4, .02f, false, 4);
    check(.99f, 4, .02f, true, 4);
    check(1, 5, .9f, true, 5);

    // Strict less-than for relative drop. Oversized floors clamp to topk.
    float equal[]{.75f, .375f, .375f};
    int32_t small[]{2, 1, 0};
    p = {.min_experts = 1, .relative_drop_tau = .25f};
    apply_routing_policy_row(p, 0, 3, small, equal);
    assert(small[2] == 0 && equal[2] == .375f);
    p.min_experts = 6;
    p.mass_threshold = .1f;
    apply_routing_policy_row(p, 0, 3, small, equal);
    assert(small[2] == 0 && equal[2] == .375f);
    std::puts("T-08/15/16 mask, mass, floors, relative drop and renormalization passed");
}

void check_sere() {
    constexpr int m = 32, experts = 384, k = 5;
    std::array<int32_t, m * 6> ids{};
    std::vector<int32_t> neighbors(experts * k, -1);
    std::vector<float> sims(experts * k);
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < 6; ++j) {
            const int e = j ? m + 5 * r + j - 1 : r;
            ids[r * 6 + j] = e;
            // Four clusters of eight rows. Self and inactive neighbors have
            // higher similarity than any eligible destination.
            const int dst = r / 8 * 8 + (r + j + 1) % 8;
            const int base = e * k;
            neighbors[base] = e;
            neighbors[base + 1] = experts - 1;
            neighbors[base + 2] = (dst + 8) % m;
            neighbors[base + 3] = dst;
            neighbors[base + 4] = experts;
            sims[base] = 1;
            sims[base + 1] = .99f;
            sims[base + 2] = j == 5 ? .88f : .90f;
            sims[base + 3] = j == 5 ? .89f : (j == 4 ? .90f : .95f);
            sims[base + 4] = 1;
        }
    }
    std::array<float, m * 6> mass{};
    const auto baseline = ids;
    RoutingPolicy p{.sere_threshold = .90f, .sere_top_neighbors = neighbors.data(),
                    .sere_top_sims = sims.data(), .sere_k = k};
    apply_sere_batch_host(p, 1, 6, experts, ids.data(), mass.data());
    assert(ids == baseline);
    apply_sere_batch_host(p, m, 6, experts, ids.data(), mass.data());
    const std::set<int> before(baseline.begin(), baseline.end()), after(ids.begin(), ids.end());
    for (int i = 0; i < m * 6; ++i) {
        const int base = baseline[i] * k;
        if (i % 6 == 0 || i % 6 == 5) {
            assert(ids[i] == baseline[i]);
        } else {
            int best = i % 6 == 4 ? std::min(neighbors[base + 2], neighbors[base + 3])
                                   : neighbors[base + 3];
            assert(ids[i] == best && before.contains(best));
            assert(sims[base + 3] >= p.sere_threshold);
        }
    }
    assert(before.size() == 192 && after.size() == 64);
    // A masked row cannot supply a SERE destination. The surviving row
    // keeps its original secondary when both other candidates are inactive.
    const uint8_t mask[]{1, 0};
    p.active_row_mask = mask;
    const int src = baseline[1];
    int32_t pair[]{0, src, neighbors[src * k + 3], neighbors[src * k + 2]};
    float weights[]{1, .5f, 1, .5f};
    for (int r = 0; r < 2; ++r)
        apply_routing_policy_row(p, r, 2, pair + 2 * r, weights + 2 * r);
    apply_sere_batch_host(p, 2, 2, experts, pair, weights);
    assert(pair[0] == 0 && pair[1] == src && pair[2] == -1 && pair[3] == -1);

    // Mutual nearest neighbors in secondary slots must never swap.
    const int32_t mutual[]{-1, -1, 3, 2};
    const float scores[]{0, 0, 1, 1};
    p = {.sere_threshold = .9f, .sere_top_neighbors = mutual, .sere_top_sims = scores, .sere_k = 1};
    const std::array<int32_t, 4> original{0, 2, 1, 3};
    auto routes = original;
    apply_sere_batch_host(p, 2, 2, 4, routes.data(), weights);
    assert(routes == original);

    // Two secondary routes collide in row zero and both hit the anchor in row one.
    const int32_t destinations[]{-1, -1, 1, 1};
    p.sere_top_neighbors = destinations;
    int32_t collision[]{0, 2, 3, 1, 2, 3};
    float w[]{.5f, .25f, .125f, .5f, .25f, .125f};
    apply_sere_batch_host(p, 2, 3, 4, collision, w);
    for (int row : {0, 3}) {
        std::set<int> unique;
        float sum = 0;
        for (int j = row; j < row + 3; ++j) {
            if (collision[j] >= 0) assert(unique.insert(collision[j]).second);
            else assert(w[j] == 0);
            sum += w[j];
        }
        assert(sum == .875f);
    }
    assert(collision[1] == 1 && w[1] == .375f && w[3] == .875f);
    std::printf("T-17 C=32 distinct experts %zu -> %zu\n", before.size(), after.size());
}

void check_compact_draws() {
    constexpr unsigned n = 256;
    float logits[n];
    for (unsigned i = 0; i < n; ++i) logits[i] = -.08f * ((i * 17) % n);
    DraftProposal q{};
    q.count = 2;
    q.ids[0] = q.chosen_id = 0;
    q.ids[1] = 241;
    q.probs[0] = q.chosen_prob = .8;
    q.probs[1] = .2;
    for (float temperature : {0.f, .7f}) {
        auto row = extract_local_topk64_lse_host(logits, n, 0, temperature);
        SamplingParams p{};
        p.temperature = temperature;
        p.logprobs_requested = true;
        p.rng_seed = 717;
        SampleOutput compact{}, dense{};
        Candidate scratch[n];
        Logprob actual[64], expected[64];
        p.logprobs_k = 65;
        assert(!draw_topk64(row, p, compact, actual));
        p.logprobs_k = 16;
        if (temperature) assert(!draw_topk64(row, p, compact, actual));
        for (int mode = 0; mode < 3; ++mode) {
            p.top_p = mode == 0 ? .8f : 1.f;
            p.top_k = mode == 1 ? 12 : 0;
            p.min_p = mode == 2 ? .08f : 0;
            for (unsigned i = 0; i < 64; ++i) {
                const auto *proposal = temperature && (i % 2) ? &q : nullptr;
                p.rng_offset = i;
                assert(draw_topk64(row, p, compact, actual, proposal));
                assert(sample_token({logits, n, nullptr, {}, {}, p, 0, proposal},
                                    {scratch, n, expected, 64}, dense) == SampleStatus::Ok);
                assert(compact.chosen.token == dense.chosen.token &&
                       compact.next_rng_offset == dense.next_rng_offset && compact.top_count == dense.top_count);
                assert(std::abs(compact.chosen.logprob - dense.chosen.logprob) < 1e-6);
                for (unsigned j = 0; j < compact.top_count; ++j)
                    assert(actual[j].token == expected[j].token &&
                           std::abs(actual[j].logprob - expected[j].logprob) < 1e-6);
            }
        }
    }
}

void check_shards(int ranks) {
    constexpr int vocab = 129280, m = 3;
    const int width = vocab / ranks;
    std::vector<float> logits(vocab);
    std::vector<TopK64Row> gathered(ranks * m);
    std::vector<int> order(vocab);
    double max_err = 0;
    for (int row = 0; row < m; ++row) {
        const float temp = row == 0 ? .7f : (row == 1 ? 4.f : 0.f);
        for (int j = 0; j < vocab; ++j)
            logits[j] = row == 1 ? 3.f : float((int64_t(j) * 7919) % 131071) / 8192 - 10;
        if (row != 1) {
            logits[width - 1] = logits[vocab - 3] = 18;
            logits[2] = -INFINITY;
        }
        std::iota(order.begin(), order.end(), 0);
        auto better = [&](int a, int b) {
            return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
        };
        for (int r = 0; r < ranks; ++r) {
            const float* shard = logits.data() + r * width;
            auto& local = gathered[r * m + row];
            local = extract_local_topk64_lse_host(shard, width, r * width, temp);
            auto first = order.begin() + r * width;
            std::partial_sort(first, first + 64, first + width, better);
            for (int k = 0; k < 64; ++k)
                assert(local.top[k].global_id == first[k] && local.top[k].logit == logits[first[k]]);
            const float peak = *std::max_element(shard, shard + width);
            double z = 0;
            for (int j = 0; j < width; ++j) z += std::exp(double(shard[j]) - peak);
            assert(local.max_logit == peak && std::abs(local.lse - (peak + std::log(z))) < 1e-5);
        }
        TopK64Row out;
        bool fallback = merge_sharded_topk64_lse_host(gathered.data() + row, m, ranks, .95f, out);
        assert(fallback == (row == 1));
        std::partial_sort(order.begin(), order.begin() + 64, order.end(), better);
        assert(out.argmax == order[0] && out.max_logit == logits[order[0]]);
        const double peak = logits[order[0]];
        const double t = temp > 0 ? temp : 1;
        double z = 0, scaled_z = 0, moment = 0;
        for (float x : logits) {
            if (!std::isfinite(x)) continue;
            z += std::exp(x - peak);
            const double w = std::exp((x - peak) / t);
            scaled_z += w;
            moment += w * (peak - x) / t;
        }
        const double ref = peak + std::log(z);
        max_err = std::max(max_err, std::abs(out.lse - ref));
        assert(std::abs(out.lse - ref) < 1e-5);
        assert(std::abs(out.entropy() - (std::log(scaled_z) + moment / scaled_z)) < 1e-9);
        for (int i = 0; i < 64; ++i) {
            const auto& item = out.top[i];
            assert(item.global_id == order[i] && item.logit == logits[order[i]]);
            assert(std::abs(out.probability(item.logit) - std::exp((item.logit - peak) / t) / scaled_z) < 1e-10);
            assert(std::abs(std::exp(item.logit - out.lse) - std::exp(item.logit - ref)) < 1e-10);
        }
        assert(merge_sharded_topk64_lse_host(gathered.data() + row, m, ranks, 1, out) == (temp > 0));
    }
    // Identical logits, different temperature. Raw LSE is invariant.
    std::array<float, 128> peaked{};
    peaked[100] = 10;
    auto cold = extract_local_topk64_lse_host(peaked.data(), 128, 0, .5f);
    auto hot = extract_local_topk64_lse_host(peaked.data(), 128, 0, 5.f);
    TopK64Row merged;
    assert(cold.lse == hot.lse);
    assert(!merge_sharded_topk64_lse_host(&cold, 1, 1, .95f, merged));
    assert(merge_sharded_topk64_lse_host(&hot, 1, 1, .95f, merged));
    std::printf("T-31 TP=%d width=%d max absolute LSE error %.3g, Top-64 and fallback passed\n",
                ranks, width, max_err);
}

void check_verify() {
    const float logits[]{4, 3.5f, 3, -INFINITY};
    const float masked[]{-INFINITY};
    const TopK64Row shards[]{extract_local_topk64_lse_host(masked, 1, 0, 1),
                             extract_local_topk64_lse_host(logits, 4, 1, 1)};
    TopK64Row row;
    assert(!merge_sharded_topk64_lse_host(shards, 1, 2, 1, row));
    assert(row.argmax == 1 && row.top[3].global_id == -1 && row.count == 3);
    RelaxVerifyConfig cfg{};
    assert(verify_relaxed_row(row, 1, false, cfg));
    assert(!verify_relaxed_row(row, 2, true, cfg));
    assert(!verify_relaxed_row(row, 1, true, cfg, nullptr, 0));
    assert(verify_relaxed_row(row, 2, true, cfg, nullptr, 1));

    cfg.enabled = true;
    assert(!verify_relaxed_row(row, 1, true, cfg, nullptr, 0));
    cfg.relax_topk = 2;
    cfg.relax_logit_delta = INFINITY;
    assert(!verify_relaxed_row(row, 2, true, cfg));
    cfg.relax_logit_delta = .5f;
    assert(!verify_relaxed_row(row, 2, false, cfg));
    assert(verify_relaxed_row(row, 2, true, cfg));
    cfg.relax_logit_delta = std::nextafter(.5f, 0.f);
    assert(!verify_relaxed_row(row, 2, true, cfg));
    cfg.relax_logit_delta = 1;
    assert(!verify_relaxed_row(row, 3, true, cfg));
    cfg.thinking_only = false;
    assert(verify_relaxed_row(row, 2, false, cfg));
    assert(!verify_relaxed_row(row, 4, false, cfg));

    cfg = {.enabled = true, .typical_enabled = true, .typical_eps = .25f};
    assert(!accept_draft_candidate(cfg, true, 1, 2, 1, 1e-10, 0));
    cfg.typical_alpha = .5f;
    cfg.typical_eps = 0;
    assert(!accept_draft_candidate(cfg, true, 1, 2, 1, 1e-10, 0));
    cfg.typical_eps = .25f;
    assert(!accept_draft_candidate(cfg, true, 1, 2, 1, .25, 0));
    assert(accept_draft_candidate(cfg, true, 1, 2, 1, .250001, 0));
    assert(accept_draft_candidate(cfg, true, 1, 2, 1, .2, std::log(4.)));
    assert(!accept_draft_candidate(cfg, false, 1, 2, 1, .9, 0));
    assert(verify_relaxed_row(row, 2, true, cfg));
    assert(verify_relaxed_row(row, 3, true, cfg));
    cfg.typical_alpha = .6f;
    assert(!verify_relaxed_row(row, 3, true, cfg));

    cfg = {.enabled = true, .fuzzy_js_max = .125f};
    assert(accept_draft_candidate(cfg, true, 1, 2, 1, .1, 1, .125));
    assert(!accept_draft_candidate(cfg, true, 1, 2, 1, .1, 1, std::nextafter(.125, 1.)));
    assert(!accept_draft_candidate(cfg, false, 1, 2, 1, .1, 1, 0));
    assert(!verify_relaxed_row(row, 2, true, cfg));
    DraftProposal q{};
    q.count = 2;
    q.ids[0] = 1;
    q.ids[1] = 2;
    q.probs[0] = q.probs[1] = .5;
    const float almost_flat[]{0, -4e-12f};
    const auto close = extract_local_topk64_lse_host(almost_flat, 2, 1, 1, &q);
    const double near_js = sharded_detail::draft_js(close, q);
    assert(near_js >= 0 && near_js < 1e-15);
    assert(verify_relaxed_row(close, 2, true, cfg, &q, 0));
    double js = 0;
    for (int i = 0; i < 3; ++i) {
        const double p = row.probability(logits[i]);
        const double d = i < 2 ? .5 : 0;
        const double mean = (p + d) / 2;
        js += .5 * p * std::log(p / mean);
        if (d) js += .5 * d * std::log(d / mean);
    }
    assert(std::abs(sharded_detail::draft_js(row, q) - js) < 1e-12);
    assert(verify_relaxed_row(row, 2, true, cfg, &q));
    q.ids[0] = 99;
    assert(!verify_relaxed_row(row, 2, true, cfg, &q));

    // The target is uniform. Both proposed IDs are outside the Top-64 and
    // lie on different ranks. The omitted tail still contributes to JS.
    std::array<float, 256> flat{};
    q.ids[0] = 125;
    q.ids[1] = 240;
    const TopK64Row support[]{
        extract_local_topk64_lse_host(flat.data(), 128, 0, 2, &q),
        extract_local_topk64_lse_host(flat.data() + 128, 128, 128, 2, &q)};
    assert(!merge_sharded_topk64_lse_host(support, 1, 2, .25f, row));
    assert(merge_sharded_topk64_lse_host(support, 1, 2, std::nextafter(.25f, 1.f), row));
    assert(row.top[63].global_id == 63);
    const double p = 1. / 256;
    const double exact = p * std::log(2 * p / (p + .5)) + .5 * std::log(1 / (p + .5))
                       + .5 * (1 - 2 * p) * std::log(2.);
    assert(std::abs(sharded_detail::draft_js(row, q) - exact) < 1e-12);
    cfg.fuzzy_js_max = float(exact + 1e-6);
    assert(verify_relaxed_row(row, 240, true, cfg, &q));
    cfg.fuzzy_js_max = float(exact - 1e-6);
    assert(!verify_relaxed_row(row, 240, true, cfg, &q));
    std::puts("T-09/10/11/12 strict, thinking, rank, logit gap, posterior and JS passed");
}
} // namespace

static void check_relaxed_chain() {
    const int ids[]{11, 12, 13, 14, 15};
    const uint8_t decisions[]{1, 1, 1, 1, 0};
    const float logits[]{2.f, 1.9f, 0.f};
    const auto row = extract_local_topk64_lse_host(logits, 3, 0, 0);
    RelaxVerifyConfig cfg{true, true, 2, .2f};
    for (auto decision : decisions)
        assert(verify_relaxed_row(row, decision ? 1 : 2, true, cfg) == bool(decision));
    auto check = [&](int stop, int masked, int strict, int expected) {
        int64_t chosen[]{21, 22, 23, 24, 25, 26};
        uint8_t eligible[]{1, 1, 1, 1, 1};
        if (masked >= 0) eligible[masked] = 0;
        if (strict >= 0) chosen[strict] = ids[strict];
        std::vector<int> changed;
        auto count = apply_relaxed_verify(chosen, ids, decisions, eligible, std::span(&stop, 1),
                                          [&](int j) { changed.push_back(j); });
        std::vector<int> tokens(std::begin(chosen), std::end(chosen));
        assert(count == unsigned(expected) && accepted(ids, tokens) == expected);
        assert(changed.size() == count - (strict >= 0 && strict < expected));
        for (int j = expected; j < 6; ++j) assert(chosen[j] == 21 + j);
    };
    static_assert(verifiable_candidates(6, 0) == 0 && verifiable_candidates(6, 99) == 5);
    for (unsigned live = 1; live <= 5; ++live) {
        const auto k = verifiable_candidates(6, live);
        auto candidates = std::span(ids).first(k);
        // Even exact matches throughout the padding cannot advance the cursor.
        assert(accepted(candidates, ids) + 1 == int(live));
        int64_t chosen[]{21, 12, 23, 24, 25, 26};
        const auto bonus = chosen[k];
        uint64_t mask = 0;
        auto matched = apply_relaxed_verify(chosen, candidates, decisions, decisions, {},
                                            [&](size_t j) { mask |= uint64_t{1} << j; });
        assert(matched + 1 == live && chosen[matched] == bonus);
        assert(mask == (((uint64_t{1} << k) - 1) & ~uint64_t{2})); // row one was strict
    }
    check(-1, -1, -1, 4);
    check(-1, -1, 1, 4);
    check(13, -1, -1, 2);
    check(24, -1, -1, 3);
    check(-1, 1, -1, 1);
    check(-1, -1, 4, 5);
}

int main() {
    using Policy = core::DecodeGraphPolicy;
    for (unsigned live = 1; live <= 32; ++live) {
        auto bucket = Policy::pick_bucket(live, 32);
        assert(bucket == *std::lower_bound(std::begin(Policy::rows), std::end(Policy::rows), live));
    }
    assert(Policy::pick_bucket(1, 32) == 1 && Policy::pick_bucket(7, 7) == 7);
    assert(Policy::pick_bucket(33, 64) == 33 && Policy::pick_bucket(0, 32) == 0);
    struct Row { Sampling sampling; };
    std::array<Row,2> rows{};
    auto tp = PartitionPlan::uniform(2);
    assert(draft_shard(tp, 1, 2).offset == tp.head[0].rows);
    assert(!parallel_sampling(rows, false, false));
    auto one = std::span(rows).first(1);
    assert(Policy::pick_bucket(1, 32) == 1);
    assert(!parallel_sampling(one, false, false));
    assert(graph_mask(one, false, true) == GraphMask::None);
    unsigned mask = 1;
    rows[0].sampling.mask = &mask;
    assert(graph_mask(one, false, true) == GraphMask::Shared);
    assert(graph_mask(one, false, false) == GraphMask::PerRow);
    assert(graph_mask(rows, false, true) == GraphMask::PerRow);
    assert(graph_mask(rows, true, true) == GraphMask::None);
    rows[0].sampling.mask = nullptr;
    rows[1].sampling.temperature = .7f;
    assert(parallel_sampling(rows, false, false));
    rows[1].sampling.temperature = 0;
    rows[0].sampling.logprobs_requested = true;
    assert(parallel_sampling(rows, false, false));
    assert(!parallel_sampling(rows, true, false));
    check_relaxed_chain();
    check_policy();
    check_sere();
    check_compact_draws();
    check_shards(2);
    check_shards(4);
    check_verify();
}
