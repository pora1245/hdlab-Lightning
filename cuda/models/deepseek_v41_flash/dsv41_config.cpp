#include "dsv41_config.hpp"
#include "dsv41_index.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <cstdlib>

namespace hdlab::dsv41 {
using namespace std;
using namespace checkpoint;
ExecutionOptions ExecutionOptions::parse(const char *host, const char *fused, const char *graph,
                                         const char *split, const char *threshold, const char *overlap,
                                         const char *fast, const char *async_l1,
                                         const char *batch, const char *mhc) {
    auto flag = [](const char *value, const char *name) {
        string_view v = value ? value : "";
        if (v.empty() || v == "1")
            return true;
        if (v == "0")
            return false;
        throw invalid_argument(string("invalid HDLAB_DSV41_") + name);
    };
    int min_m = 128;
    if (threshold && *threshold) {
        auto end = threshold + strlen(threshold);
        auto [ptr, ec] = from_chars(threshold, end, min_m);
        if (ec != errc{} || ptr != end || min_m < 32 || min_m > 2048)
            throw invalid_argument("invalid HDLAB_DSV41_ATTN_SP_MIN_M");
    }
    return {flag(host, "HOST_EMBED"), flag(fused, "FUSED_PATH"), flag(graph, "CUDA_GRAPH"),
            (split && string_view(split) == "auto") || flag(split, "ATTN_SP"), min_m,
            flag(overlap, "OVERLAP_SHARED"), flag(fast, "FAST_MLA"), flag(async_l1, "ASYNC_ENGRAM_L1"),
            flag(batch, "BATCH_INDEX"), flag(mhc, "FUSED_MHC")};
}
ExecutionOptions ExecutionOptions::environment() {
    return parse(getenv("HDLAB_DSV41_HOST_EMBED"), getenv("HDLAB_DSV41_FUSED_PATH"),
                 getenv("HDLAB_DSV41_CUDA_GRAPH"), getenv("HDLAB_DSV41_ATTN_SP"),
                 getenv("HDLAB_DSV41_ATTN_SP_MIN_M"), getenv("HDLAB_DSV41_OVERLAP_SHARED"),
                 getenv("HDLAB_DSV41_FAST_MLA"), getenv("HDLAB_DSV41_ASYNC_ENGRAM_L1"),
                 getenv("HDLAB_DSV41_BATCH_INDEX"), getenv("HDLAB_DSV41_FUSED_MHC"));
}
array<Vocab, 3> AttnSplitPlan::compute(int rows, array<int, 3> sms) {
    if (rows < 0 || *min_element(sms.begin(), sms.end()) <= 0)
        throw invalid_argument("invalid attention split");
    int64_t total = int64_t(sms[0]) + sms[1] + sms[2];
    array<Vocab, 3> result{};
    array<int, 3> order{0, 1, 2};
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return sms[a] > sms[b]; });
    int left = rows;
    for (int i : order) {
        result[i].rows = int64_t(rows) * sms[i] / total;
        left -= result[i].rows;
    }
    // Give the remaining rows to the fastest ranks, breaking ties by rank.
    for (int i = 0; i < left; ++i)
        ++result[order[i]].rows;
    for (int i = 1; i < 3; ++i)
        result[i].offset = result[i - 1].offset + result[i - 1].rows;
    return result;
}
AttnSplitPlan AttnSplitPlan::partition(int rows, array<int, 3> sms) {
    AttnSplitPlan plan;
    if (rows < 1 || rows > int(plan.panels.size()) * 512)
        throw invalid_argument("invalid attention panel count");
    for (int base = 0; base < rows; base += 512) {
        auto &panel = plan.panels[plan.count++];
        panel = compute(min(512, rows - base), sms);
        for (int r = 0; r < 3; ++r) {
            panel[r].offset += base;
            plan.totals[r] += panel[r].rows;
        }
    }
    plan.longest = *max_element(plan.totals.begin(), plan.totals.end());
    return plan;
}
vector<uint16_t> load_embedding(const Config &cfg) {
    safetensors::MappedShard shard;
    unordered_map<string, safetensors::TensorView> tensors;
    string error;
    if (!shard.open(cfg.root + "/" + file_for(cfg.files, "embed.weight"), tensors, {}, &error))
        throw runtime_error(error);
    const auto &t = tensors.at("embed.weight");
    expect(t.dtype == safetensors::Dtype::BF16 && t.shape == vector<int64_t>{129280, 5120}, "embed.weight");
    vector<uint16_t> result(t.numel());
    memcpy(result.data(), t.data, t.nbytes);
    return result;
}
void gather_embedding(span<const uint16_t> table, span<const int> tokens, uint16_t *stage) {
    for (int token : tokens) {
        if (unsigned(token) >= table.size() / 5120)
            throw invalid_argument("embedding index");
        memcpy(stage, table.data() + token * 5120, 10240);
        stage += 5120;
    }
}
Config::Config(const string &dir, bool dspark) : root(dir) {
    string data;
    expect(safetensors::detail::read_file_bytes(dir + "/config.json", data));
    Cursor c(data);
    unordered_map<string, double> yarn{
        {"factor", 16}, {"beta_fast", 32}, {"beta_slow", 1}, {"original_max_position_embeddings", 65536}};
    bool ratios = false, targets = false, scaling = false, yarn_type = false;
    unordered_map<string, double> dims{{"rope_theta", 10000},
                                       {"compress_rope_theta", 160000},
                                       {"swiglu_limit", 10},
                                       {"rms_norm_eps", 1e-20},
                                       {"candidate_source_layer_id", 20},
                                       {"candidate_block_size", 8},
                                       {"candidate_topk_blocks", 2048},
                                       {"hidden_size", 5120},
                                       {"num_hidden_layers", 40},
                                       {"vocab_size", 129280},
                                       {"moe_intermediate_size", 2304},
                                       {"n_routed_experts", 384},
                                       {"num_experts_per_tok", 6},
                                       {"routed_scaling_factor", 1.5},
                                       {"index_topk", 512},
                                       {"sliding_window", 128},
                                       {"hc_sinkhorn_iters", 20},
                                       {"dspark_block_size", 5},
                                       {"dspark_noise_token_id", 128799},
                                       {"dspark_markov_rank", 256},
                                       {"dspark_n_routed_experts", 128},
                                       {"dspark_num_experts_per_tok", 3},
                                       {"num_nextn_predict_layers", 3},
                                       {"hc_mult", 4},
                                       {"hc_eps", 1e-6},
                                       {"num_attention_heads", 64},
                                       {"head_dim", 512}};
    unordered_map<string, bool> seen;
    object(c, [&](auto key) {
        if (key != "text_config" && key != "quantization_config") {
            expect(c.skip_value());
            return;
        }
        object(c, [&](auto k) {
            if (key == "text_config") {
                expect(seen.emplace(k, true).second, k);
                if (k == "rope_scaling") {
                    scaling = true;
                    object(c, [&](auto field) {
                        if (field == "rope_type") {
                            string type;
                            expect(!yarn_type && c.parse_string(type) && type == "yarn", field);
                            yarn_type = true;
                        } else {
                            double v;
                            expect(yarn.contains(field) && c.parse_number(v) && v == yarn.at(field), field);
                            yarn.erase(field);
                        }
                    });
                    return;
                }
                if (k == "dspark_target_layer_ids") {
                    expect(c.eat('['), k);
                    for (int layer = 37; layer <= 39; ++layer) {
                        int64_t id;
                        expect((layer == 37 || c.eat(',')) && c.parse_int64(id) && id == layer, k);
                    }
                    expect(c.eat(']'), k);
                    targets = true;
                    return;
                }
                if (k == "compress_ratios") {
                    expect(c.eat('['));
                    for (int i = 0; i < 43; i++) {
                        int64_t ratio;
                        expect((!i || c.eat(',')) && c.parse_int64(ratio) && ratio == compression(i), k);
                    }
                    expect(c.eat(']'));
                    ratios = true;
                    return;
                }
            }
            if (key == "text_config" && dims.contains(k)) {
                double v;
                expect(c.parse_number(v) && v == dims.at(k), k);
                dims.erase(k);
                return;
            }
            auto ids = key == "quantization_config"    ? (k == "source_expert_layers" ? &mx : nullptr)
                       : k == "kv_source_layer_ids"    ? &kv
                       : k == "index_source_layer_ids" ? &index
                       : k == "engram_layer_ids"       ? &engram
                                                       : nullptr;
            if (!ids) {
                expect(c.skip_value());
                return;
            }
            expect(c.eat('['));
            do {
                uint64_t v;
                expect(c.parse_uint64(v) && v < 40 && !ids->at(v), k);
                ids->at(v) = true;
            } while (c.eat(','));
            expect(c.eat(']'));
        });
    });
    c.skip_ws();
    expect(c.empty() && ratios && targets && scaling && yarn_type && yarn.empty() && dims.empty() &&
           count(mx.begin(), mx.end(), true) == 6);
    for (int i = 0; i < 40; i++)
        expect(kv[i] == (i >= 2 && i <= 20 && (i - 2) % 6 == 0) &&
               index[i] == (kv[i] || (i > 20 && i % 4 == 0)) && engram[i] == (i == 1 || i == 14));
    files = read_index(dir, [dspark](const string &k) {
        return (dspark && k.starts_with("mtp.")) || k.starts_with("layers.") || k == "head.weight" ||
               k == "embed.weight" || k == "norm.weight";
    });
}
} // namespace hdlab::dsv41
