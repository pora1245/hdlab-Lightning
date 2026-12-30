#include "models/deepseek_v41_flash/dsv41_dspark.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
using namespace hdlab::dsv41;
namespace {
constexpr int vocab = 129280;
void checkpoint_test(const char *path) {
    Config c(path, true);
    auto conf = validate_mtp(c);
    assert(std::all_of(conf.begin(), conf.end(), [](float x) { return std::isfinite(x); }));
    assert(std::any_of(conf.begin(), conf.end(), [](float x) { return x != 0; }));
    std::set<std::string> shards;
    for (auto &[name, file] : c.files)
        if (name.starts_with("mtp."))
            shards.insert(file);
    assert(shards.size() == 3);
    for (auto &f : shards)
        printf("validated %s\n", f.c_str());
    auto reject = [&] {
        try {
            validate_mtp(c);
        } catch (const std::runtime_error &) {
            return;
        }
        assert(false);
    };
    auto key = "mtp.2.confidence_head.proj.weight";
    auto original = c.files.at(key);
    c.files.erase(key);
    reject();
    c.files[key] = c.files.at("mtp.0.main_norm.weight");
    reject();
    c.files[key] = original;
    c.files["mtp.3.unexpected"] = original;
    reject();
    c.files.erase("mtp.3.unexpected");
    c.files.at("mtp.1.ffn.experts.127.w3.scale") = original;
    reject();
    puts("2401 tensors, finite FP32 confidence weights and 4 corrupt indices passed");
}
void partitions() {
    int owners[128]{}, offset = 0;
    for (int r = 0; r < 3; r++) {
        auto v = uniform_shard(r, 3, vocab / 128, 128);
        assert(v.offset == offset && v.rows % 128 == 0 && v.rows == (r == 2 ? 43008 : 43136));
        offset += v.rows;
        int local = 0;
        for (int e = 0; e < 128; e++) {
            int id = expert_local(uniform_shard(r, 3, 128, 1), e);
            if (e / 43 == r) {
                assert(id == local++);
                owners[e]++;
            } else
                assert(id == -1);
        }
        assert(local == (r == 2 ? 42 : 43));
    }
    for (int n : owners)
        assert(n == 1);
    assert(offset == vocab);
    for (auto sms : {std::array{128, 110, 108}, std::array{110, 128, 108}, std::array{108, 110, 128}}) {
        auto plan = PartitionPlan::asymmetric(sms);
        int seen[128]{};
        for (auto part : plan.dspark_ep) {
            int local = 0;
            for (int e = 0; e < 128; ++e) {
                int i = expert_local(part, e);
                if (i >= 0) {
                    assert(i == local++ && e == part.offset + i);
                    ++seen[e];
                }
            }
            assert(local == part.rows);
        }
        for (int count : seen)
            assert(count == 1);
    }
    puts("EP3 cover and aligned TP3 vocabulary passed");
}
void mask() {
    for (int s : {0, 1, 5, 126, 127, 128, 191, 192, 500}) {
        int ring[192]{}, reference[128]{};
        for (int p = 0; p <= s; p++)
            ring[p % 192] = reference[p % 128] = p;
        int n = std::min(s + 1, 128);
        for (int j = 0; j < 133; j++) {
            int id = draft_index(s + 1, j);
            if (j < n)
                assert(id >= 0 && id < 192 && ring[id] == reference[j]);
            else if (j < n + 5)
                assert(id == 192 + j - n);
            else
                assert(id == -1);
        }
    }
    puts("9 reference bidirectional masks passed (up to 133 keys)");
}
void rollback() {
    for (int p : {126, 127, 190, 191, 192, 193, 500, 501})
        for (int a = 0; a <= 5; a++) {
            int draft[]{2, 3, 4, 5, 6}, target[]{2, 3, 4, 5, 6, 7};
            target[a] = 9;
            int matched = accepted(draft, target);
            assert(matched == a);
            int end = p + matched + 1;
            std::array<int, 192> ring{};
            for (int i = 0; i < p + 6; i++)
                ring[i % 192] = i;
            for (int i = std::max(0, end - 128); i < end; i++)
                assert(ring[i % 192] == i);
            for (int ratio : {1, 2}) {
                std::vector<int> groups;
                for (int i = 0; i < p + 6; i++)
                    if ((i + 1) % ratio == 0)
                        groups.push_back(i);
                groups.resize(end / ratio);
                int carry = carry_row(ratio, p, end);
                assert(carry == (end % ratio ? a : -1));
                if (carry >= 0)
                    assert(p + carry == end - 1);
                assert(groups.back() == end - end % ratio - 1);
            }
        }
    DraftState state;
    assert(state.enabled(1, 1) && !state.enabled(2, 1) && !state.enabled(1, 1));
    state = {};
    assert(state.enabled(3, 3) && !state.enabled(4, 3));
    float confidence[]{.75f, .5f, .125f, .8f, .9f};
    assert(cutoff(confidence, 0) == 5 && cutoff(confidence, .5f) == 2 && cutoff(confidence, .9f) == 0);
    puts("48 prefix cuts, odd/even compressor carry, ring rollback, skip/desync and cutoff passed");
}
void markov() {
    int prev = 43, ref = 43;
    for (int i = 0; i < 5; i++) {
        // A one-hot embedding selects column prev % 256 of the Markov head.
        // Maxima rotate across shards. Step two has an exact three-way tie.
        auto base = [&](int t) { return i == 2 || t / 43136 == i % 3 ? 10.f : 0.f; };
        auto weight = [](int t, int d) { return (t % 43136) == (d + 17) % 256 ? 16.f : 0.f; };
        std::array<float, 256> embedding{};
        embedding[ref % 256] = 1;
        std::vector<float> full(vocab);
        for (int t = 0; t < vocab; t++) {
            float dot = 0;
            for (int d = 0; d < 256; d++)
                dot += embedding[d] * weight(t, d);
            full[t] = base(t) + dot;
        }
        ref = std::max_element(full.begin(), full.end()) - full.begin();
        hdlab::comm::ScoredPair best{-INFINITY, UINT32_MAX};
        for (int r = 2; r >= 0; r--) {
            auto v = uniform_shard(r, 3, vocab / 128, 128);
            std::vector<float> local(v.rows);
            for (int j = 0; j < v.rows; j++)
                local[j] = base(j + v.offset) + weight(j + v.offset, prev % 256);
            auto it = std::max_element(local.begin(), local.end());
            hdlab::comm::ScoredPair winner{*it, unsigned(v.offset + (it - local.begin()))};
            if (hdlab::comm::scored_pair_before(winner, best))
                best = winner;
        }
        prev = best.global_id;
        assert(prev == ref && ref / 43136 == (i == 2 ? 0 : i % 3));
    }
    puts("5 sequential Markov draws vs full 129280 logits, cross-shard lowest-ID ties passed");
}
void proposal_binding() {
    Sampling s{};
    s.temperature = .8f;
    s.slot_generation = 17;
    s.proposal_generation = 9;
    s.seed = 23;
    s.offset = 31;
    ProposalBinding q{4, 120, 42, 3, 17, 9, 23, 31, {3, 5, 8}};
    int input[]{42, 3, 5, 8, 9};
    auto prefix = std::span(input).first(4);
    assert(q.matches(4, 120, prefix, s));
    assert(q.matches(4, 120, prefix.first(2), s));
    assert(!q.matches(4, 120, prefix.first(1), s));
    assert(!q.matches(4, 120, input, s));
    assert(!q.matches(1, 120, prefix, s));
    assert(!q.matches(4, 121, prefix, s));
    for (auto field : {&Sampling::slot_generation, &Sampling::proposal_generation,
                       &Sampling::seed, &Sampling::offset}) {
        auto changed = s;
        ++(changed.*field);
        assert(!q.matches(4, 120, prefix, changed));
    }
    for (int &token : prefix) {
        ++token;
        assert(!q.matches(4, 120, prefix, s));
        --token;
    }
    s.temperature = 0;
    assert(!q.matches(4, 120, prefix, s));
}
void sampling() {
    using namespace hdlab;
    static_assert(sampler_bytes(17, 262144) < 120ull << 20);
    Sampling s{};
    assert(!s.parallel());
    s.frequency_penalty = 1;
    assert(s.parallel());
    s.presence_penalty = .25f;
    s.repetition_penalty = 2;
    s.logprobs_k = 2;
    s.seed = 73;
    s.offset = 42;
    float logits[]{6, 4, 3, 100};
    unsigned mask = 7;
    // One committed zero, then anchor 1, draft 2, draft 0.
    unsigned counts[]{1, 0, 0, 0, 1, 2, 0};
    Logprob top[2]{};
    Candidate scratch[4]{};
    auto draw = [&](unsigned j) {
        SampleInput in{logits, 4, counts, {&mask, 1}, {}, s.params(j), j + 1};
        SampleOutput out{};
        assert(sample_token(in, {scratch, 4, top, 2}, out) == SampleStatus::Ok);
        assert(out.chosen.token < 3 && out.top_count <= 2 && std::isfinite(out.chosen.logprob));
        return out;
    };
    auto first = draw(0);
    assert(first.chosen.token == 2 && first.next_rng_offset == 42 && first.top_count == 2);
    assert(top[0].token == 2 && top[1].token == 0 && top[0].logprob == first.chosen.logprob);
    assert(draw(1).chosen.token == 0);
    assert(draw(2).chosen.token == 0);
    s.temperature = .6f;
    s.top_p = .95f;
    s.min_p = .9f;
    auto stochastic = draw(0);
    assert(stochastic.chosen.token == 2 && stochastic.top_count == 1 && stochastic.next_rng_offset == 43);
    assert(draw(1).next_rng_offset == 44);
    printf("Verify penalties, masks, min_p, logprobs and RNG offsets passed, workspace %zu bytes\n",
           sampler_bytes(17, 262144));
}
} // namespace
int main(int argc, char **argv) {
    partitions();
    mask();
    rollback();
    markov();
    proposal_binding();
    sampling();
    for (int tp = 1; tp <= max_tp; ++tp) {
        auto plan = PartitionPlan::uniform(tp);
        int total = 0;
        for (int rank = 0; rank < tp; ++rank)
            total += draft_shard(plan, rank, tp).rows;
        assert(total == vocab);
    }
    const char *root = argc > 1 ? argv[1] : std::getenv("HDLAB_DSV41_HOST_FIXTURE");
    if (root) checkpoint_test(root);
}
