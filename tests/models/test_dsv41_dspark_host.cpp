#include <filesystem>
#include "models/deepseek_v41_flash/dsv41_dspark.hpp"
#include <cassert>
#include <barrier>
#include <thread>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <random>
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
        auto v = shard(r);
        assert(v.offset == offset && v.rows % 128 == 0 && v.rows == (r == 2 ? 43008 : 43136));
        offset += v.rows;
        int local = 0;
        for (int e = 0; e < 128; e++) {
            int id = expert_local(r, e);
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
        Pair best{-INFINITY, UINT32_MAX};
        for (int r = 2; r >= 0; r--) {
            auto v = shard(r);
            std::vector<float> local(v.rows);
            for (int j = 0; j < v.rows; j++)
                local[j] = base(j + v.offset) + weight(j + v.offset, prev % 256);
            auto winner = candidates_for(local, 1, v.offset, 1).front();
            if (hdlab::comm::scored_pair_before(winner, best))
                best = winner;
        }
        prev = best.global_id;
        assert(prev == ref && ref / 43136 == (i == 2 ? 0 : i % 3));
    }
    puts("5 sequential Markov draws vs full 129280 logits, cross-shard lowest-ID ties passed");
}
void sampling() {
    std::vector<Sampling> cases{Sampling{.01f, 1, 0, 42},     Sampling{50, .95f, 0, 71},
                                Sampling{.8f, .95f, 100, 13}, Sampling{1, 1, 1, 17},
                                Sampling{2, .73f, 514, 0},    Sampling{1, 1, 90000, 832},
                                Sampling{1, .95f, 0, 99}};
    for (unsigned k : {0, 1, 16, 512, 1000, 50000, 129280})
        for (float p : {.1f, .9f, 1.f})
            for (int seed : {42, 99})
                cases.push_back({1, p, k, unsigned(seed)});
    for (auto s : cases) {
        std::vector<float> x(vocab);
        for (int t = 0; t < vocab; t++)
            x[t] = s.seed == 99 ? 0.f : float(t % 719) * .03125f;
        auto local = x;
        float maximum = -INFINITY;
        for (int r = 0; r < 3; r++) {
            auto v = shard(r);
            maximum = std::max(
                maximum, *std::max_element(local.begin() + v.offset, local.begin() + v.offset + v.rows));
        }
        double sum = 0;
        for (int r = 0; r < 3; r++) {
            auto v = shard(r);
            sum += exponentiate(std::span(local).subspan(v.offset, v.rows), maximum, s.temperature);
        }
        std::vector<Pair> merged;
        for (int r = 2; r >= 0; r--) {
            auto v = shard(r);
            auto pairs = candidates_for(std::span(local).subspan(v.offset, v.rows), sum, v.offset, s.count());
            merged.insert(merged.end(), pairs.begin(), pairs.end());
        }
        auto draw = [&](const PartitionPlan &plan) {
            std::barrier sync(3);
            std::array<std::vector<std::byte>, 3> data;
            std::thread ranks[3];
            int results[3]{};
            for (int r = 0; r < 3; r++)
                ranks[r] = std::thread([&, r] {
                    auto v = plan.head[r];
                    results[r] = distributed_draw(
                        std::span(x).subspan(v.offset, v.rows), r, s, plan,
                        [&](auto src, auto dst, size_t bytes) {
                            assert(bytes <= 8960);
                            data[r].resize(bytes);
                            std::memcpy(data[r].data(), src, bytes);
                            sync.arrive_and_wait();
                            for (int j = 0; j < 3; j++) {
                                assert(data[j].size() == bytes);
                                std::memcpy(static_cast<std::byte *>(dst) + j * bytes, data[j].data(), bytes);
                            }
                            sync.arrive_and_wait();
                        });
                });
            for (auto &thread : ranks)
                thread.join();
            int actual = results[0];
            assert(results[1] == actual && results[2] == actual);
            return actual;
        };
        int actual = draw(PartitionPlan::uniform());
        for (auto sms : {std::array{128, 110, 108}, std::array{110, 128, 108}, std::array{108, 110, 128}})
            assert(draw(PartitionPlan::asymmetric(sms)) == actual);
        std::partial_sort(merged.begin(), merged.begin() + s.count(), merged.end(),
                          hdlab::comm::scored_pair_before);
        // Independent dense softmax, stable sort, then truncate and invert the CDF.
        float peak = *std::max_element(x.begin(), x.end());
        double z = 0;
        for (auto &value : x) {
            value = std::exp((value - peak) / s.temperature);
            z += value;
        }
        for (auto &value : x)
            value = float(value / z);
        std::vector<int> ids(vocab);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return x[a] > x[b]; });
        ids.resize(s.count());
        std::vector<double> cdf;
        for (unsigned j = 0; j < ids.size(); j++) {
            assert(merged[j].global_id == unsigned(ids[j]) && merged[j].score == x[ids[j]]);
            cdf.push_back((j ? cdf.back() : 0) + x[ids[j]]);
        }
        auto mass = *std::lower_bound(cdf.begin(), cdf.end(), s.top_p * cdf.back());
        double u = (std::mt19937_64(s.seed)() >> 11) * 0x1p-53;
        assert(actual == ids[std::upper_bound(cdf.begin(), cdf.end(), mass * u) - cdf.begin()]);
    }
    puts("3-rank FP32 probabilities, candidate IDs and draws match dense reference (high/low T, top-k, "
         "nucleus, ties)");
}
} // namespace
int main(int argc, char **argv) {
    partitions();
    mask();
    rollback();
    markov();
    sampling();
    const char *ckpt = argc > 1 ? argv[1] : "./deepseek-v41-flash-fitq";
    if (argc > 1 || std::filesystem::exists(std::filesystem::path(ckpt) / "config.json"))
        checkpoint_test(ckpt);
}
