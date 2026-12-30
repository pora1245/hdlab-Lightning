#include "dsv41_config.hpp"
#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20.hpp"
#endif
#include "dsv41_index.hpp"
#include <algorithm>
#include "quant/bf16/bf16.hpp"
#include <charconv>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <climits>
#include <limits>
#include <thread>
#include <semaphore>
#include <sched.h>

namespace hdlab::dsv41 {
using namespace std;
using namespace checkpoint;
uint64_t TapLayout::mask(span<const unsigned> ids, unsigned layers) {
    if (ids.empty() || layers > 64) throw invalid_argument("tap layer count");
    uint64_t bits = 0;
    for (auto id : ids) {
        if (id >= layers || (bits & (uint64_t{1} << id))) throw invalid_argument("tap layer id");
        bits |= uint64_t{1} << id;
    }
    return bits;
}
ExecutionOptions ExecutionOptions::parse(const char *host, const char *fused, const char *graph,
                                         const char *overlap,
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
    return {flag(host, "HOST_EMBED"), flag(fused, "FUSED_PATH"), flag(graph, "CUDA_GRAPH"),
            flag(overlap, "OVERLAP_SHARED"), flag(fast, "FAST_MLA"), flag(async_l1, "ASYNC_ENGRAM_L1"),
            flag(batch, "BATCH_INDEX"), flag(mhc, "FUSED_MHC")};
}
ExecutionOptions ExecutionOptions::environment() {
    auto options = parse(getenv("HDLAB_DSV41_HOST_EMBED"), getenv("HDLAB_DSV41_FUSED_PATH"),
                         getenv("HDLAB_DSV41_CUDA_GRAPH"), getenv("HDLAB_DSV41_OVERLAP_SHARED"),
                         getenv("HDLAB_DSV41_FAST_MLA"), getenv("HDLAB_DSV41_ASYNC_ENGRAM_L1"),
                         getenv("HDLAB_DSV41_BATCH_INDEX"), getenv("HDLAB_DSV41_FUSED_MHC"));
    return options;
}

static auto ranges(array<int, max_tp> counts, size_t tp, int alignment = 1) {
    vector<Vocab> parts(tp);
    int offset = 0;
    for (size_t r = 0; r < tp; ++r) {
        parts[r] = {offset, counts[r] * alignment};
        offset += parts[r].rows;
    }
    return parts;
}
PartitionPlan PartitionPlan::sm_weighted(span<const int> sms, int vocab, int inter, int draft) {
    group_min_sm(sms);
    if (vocab <= 0 || inter <= 0 || draft < 0) throw invalid_argument("invalid partition dimensions");
    PartitionPlan p;
    p.tp = sms.size();
    copy(sms.begin(), sms.end(), p.sms.begin());
    p.is_asymmetric = true;
    auto split = [&](int size, int align) {
        align = gcd(size, align);
        return ranges(apportion(size / align, sms), sms.size(), align);
    };
    p.embed = p.head = split(vocab, 128);
    p.shared = split(inter, 64);
    p.dspark_ep = split(draft, 1);
    return p;
}
PartitionPlan PartitionPlan::uniform(int tp, int vocab, int inter, int draft) {
    if (tp < 1 || tp > max_tp) throw invalid_argument("invalid TP");
    array<int, max_tp> sms;
    sms.fill(1);
    auto p = sm_weighted(span(sms).first(tp), vocab, inter, draft);
    p.is_asymmetric = false;
    return p;
}
PartitionPlan PartitionPlan::select(span<const int> sms, const char *env, int vocab, int inter, int draft) {
    const int lo = group_min_sm(sms);
    string_view mode = env ? env : "";
    if (!mode.empty() && mode != "auto" && mode != "1" && mode != "0")
        throw invalid_argument("invalid partition policy");
    bool weighted = mode == "1" || (mode != "0" && *max_element(sms.begin(), sms.end()) - lo >= 8);
    auto plan = weighted ? sm_weighted(sms, vocab, inter, draft) : uniform(sms.size(), vocab, inter, draft);
    copy(sms.begin(), sms.end(), plan.sms.begin());
    set_runtime_group_min_sm(lo);
    return plan;
}
PartitionPlan PartitionPlan::asymmetric(array<int, 3> sms) {
    auto plan = sm_weighted(sms);
    array<int, 3> order{0, 1, 2};
    stable_sort(order.begin(), order.end(), [&](int a, int b) { return sms[a] > sms[b]; });
    auto legacy = [&](array<int, 3> sizes) {
        array<int, max_tp> counts{};
        for (size_t i = 0; i < order.size(); ++i) counts[order[i]] = sizes[i];
        return ranges(counts, sms.size());
    };
    plan.embed = legacy({0, 64640, 64640});
    plan.head = legacy({47744, 41088, 40448});
    plan.shared = legacy({896, 704, 704});
    plan.dspark_ep = legacy({47, 41, 40});
    return plan;
}
PartitionPlan PartitionPlan::select(array<int, 3> sms, const char *env) {
    auto p = select(span<const int>(sms), env);
    return p.is_asymmetric ? asymmetric(sms) : p;
}

vector<uint16_t> load_embedding(const Config &cfg) {
#if HDLAB_DSV41_QUANT_FITQ20
    if (cfg.format == CheckpointFormat::Fitq20) return load_fitq20_embedding(cfg);
#endif
    safetensors::MappedShard shard;
    unordered_map<string, safetensors::TensorView> tensors;
    string error;
    if (!shard.open(cfg.root + "/" + file_for(cfg.files, "embed.weight"), tensors, {}, &error))
        throw runtime_error(error);
    const auto &t = tensors.at("embed.weight");
    expect(t.dtype == safetensors::Dtype::BF16 && t.shape == vector<int64_t>{cfg.vocab_size, cfg.hidden_size}, "embed.weight");
    vector<uint16_t> result(t.numel());
    memcpy(result.data(), t.data, t.nbytes);
    return result;
}
static void embedding_row(span<const uint16_t> table, const uint8_t* codes, size_t token,
                          uint16_t *stage, int hidden) {
    if (!codes) {
        memcpy(stage, table.data() + token * hidden, size_t(hidden) * 2);
        return;
    }
    float scale = quant::from_fp16(table[token]);
    codes += token * hidden;
    for (int col = 0; col < hidden; ++col)
        stage[col] = quant::to_bf16(scale * float(int(codes[col]) - 128));
}
void gather_embedding(span<const uint16_t> table, span<const int> tokens, uint16_t *stage, int hidden,
                      const uint8_t* codes) {
    if (hidden <= 0 || (!codes && table.size() % hidden)) throw invalid_argument("embedding width");
    for (int token : tokens) {
        if (unsigned(token) >= (codes ? table.size() : table.size() / hidden))
            throw invalid_argument("embedding index");
        embedding_row(table, codes, token, stage, hidden);
        stage += hidden;
    }
}
int gather_unique_embedding(span<const uint16_t> table, span<const int> tokens, uint16_t *stage,
                            int hidden, span<int> slots, span<int> inverse, span<const int> helper_cpus, const uint8_t* codes) {
    if (hidden <= 0 || table.size() != slots.size() * size_t(codes ? 1 : hidden) || inverse.size() != tokens.size())
        throw invalid_argument("embedding dimensions");
    // A decode typically touches only a few entries in a large vocabulary.
    // Clear only this request's keys, including keys from an aborted gather.
    for (int id : tokens) {
        if (unsigned(id) >= slots.size()) throw invalid_argument("embedding index");
        slots[id] = -1;
    }
    constexpr size_t threshold = 512;
    auto copy_row = [&](int dst, int src) {
        embedding_row(table, codes, src, stage + size_t(dst)*hidden, hidden);
    };
    int count = 0;
    if (tokens.size() < threshold) {
        for (size_t i = 0; i < tokens.size(); ++i) {
            int& slot = slots[tokens[i]];
            if (slot < 0) {
                slot = count++;
                copy_row(slot, tokens[i]);
            }
            inverse[i] = slot;
        }
        return count;
    }
    // Assign first-occurrence indices serially. Each copy range then owns
    // disjoint contiguous destination rows, including the final remainder.
    vector<int> unique;
    unique.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        int& slot = slots[tokens[i]];
        if (slot < 0) {
            slot = count++;
            unique.push_back(tokens[i]);
        }
        inverse[i] = slot;
    }
    int lanes = unique.size() < threshold ? 1 : min(8, (count + 255) / 256);
    if (!helper_cpus.empty()) lanes = min(lanes, 1 + int(helper_cpus.size()));
    auto copy_range = [&](int lane) {
        if (lane && !helper_cpus.empty()) {
            cpu_set_t cpus;
            CPU_ZERO(&cpus);
            CPU_SET(helper_cpus[lane-1], &cpus);
            (void)sched_setaffinity(0, sizeof(cpus), &cpus);
        }
        for (int i = count*lane/lanes; i < count*(lane+1)/lanes; ++i)
            copy_row(i, unique[i]);
    };
    if (lanes == 1) {
        copy_range(0);
        return count;
    }
    // Rank workers persist across steps. Start helpers lazily and leave
    // them asleep during decode. Finish construction before publishing a
    // stack reference, so a failed thread start cannot strand a copy.
    struct Helper {
        binary_semaphore start{0}, done{0};
        decltype(copy_range)* job{};
        jthread worker;
        ~Helper() {
            job = nullptr;
            start.release();
        }
    };
    static thread_local array<Helper, 7> helpers;
    for (int i = 1; i < lanes; ++i) {
        auto& h = helpers[i-1];
        if (h.worker.joinable()) continue;
        h.worker = jthread([&h,i] {
            for (;;) {
                h.start.acquire();
                if (!h.job) return;
                (*h.job)(i);
                h.done.release();
            }
        });
    }
    for (int i = 1; i < lanes; ++i) {
        helpers[i-1].job = &copy_range;
        helpers[i-1].start.release();
    }
    copy_range(0);
    for (int i = 1; i < lanes; ++i) helpers[i-1].done.acquire();
    return count;
}
Config::Config(const string &dir, bool dspark, CheckpointFormat req) : root(dir) {
    string data;
    expect(safetensors::detail::read_file_bytes(dir + "/config.json", data));
    Cursor c(data);
    const bool manifest = filesystem::exists(dir + "/fitq_manifest.json");
    unordered_map<string, double> yarn{
        {"factor", 16}, {"beta_fast", 32}, {"beta_slow", 1}, {"original_max_position_embeddings", 65536}};
    bool yarn_type = false, source = false;
    vector<int> targets, ratios;
    string method, dtype;
    vector<int> mx_ids, kv_ids, index_ids, engram_ids;
    unordered_map<string, int *> dynamic{
        {"num_hidden_layers", &num_layers}, {"n_routed_experts", &num_routed_experts},
        {"moe_intermediate_size", &moe_intermediate_size}, {"hidden_size", &hidden_size},
        {"vocab_size", &vocab_size}, {"num_attention_heads", &num_heads},
        {"max_position_embeddings", &max_position_embeddings}, {"num_experts_per_tok", &top_k}};
    unordered_map<string, double> dims{{"rope_theta", 10000},
                                       {"compress_rope_theta", 160000},
                                       {"swiglu_limit", 10},
                                       {"rms_norm_eps", 1e-20},
                                       {"candidate_source_layer_id", 20},
                                       {"candidate_block_size", 8},
                                       {"candidate_topk_blocks", 2048},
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
                if (dynamic.contains(k)) {
                    int64_t value{};
                    expect(c.parse_int64(value) && value > 0 && value <= INT_MAX, k);
                    *dynamic.at(k) = int(value);
                    return;
                }
                if (manifest && k == "swiglu_limit") {
                    double limit{};
                    expect(c.parse_number(limit) && limit >= 0 && limit <= numeric_limits<float>::max(), k);
                    clamp_limit = float(limit);
                    return;
                }
                if (!dspark && manifest && (k.starts_with("dspark_") || k == "num_nextn_predict_layers")) {
                    expect(c.skip_value(), k);
                    return;
                }
                if (k == "rope_scaling") {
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
                    expect(yarn_type && yarn.empty(), k);
                    return;
                }
                if (k == "dspark_target_layer_ids" || k == "compress_ratios") {
                    auto& values = k == "compress_ratios" ? ratios : targets;
                    expect(c.eat('['), k);
                    if (!c.eat(']')) {
                        do {
                            int64_t value{};
                            expect(c.parse_int64(value) && value >= 0 && value <= INT_MAX, k);
                            values.push_back(int(value));
                        } while (c.eat(','));
                        expect(c.eat(']'), k);
                    }
                    return;
                }
            }
            if (key == "quantization_config" && (k == "quant_method" || k == "expert_dtype")) {
                expect(c.parse_string(k == "quant_method" ? method : dtype), k);
                return;
            }
            if (key == "text_config" && dims.contains(k)) {
                double v;
                expect(c.parse_number(v) && v == dims.at(k), k);
                dims.erase(k);
                return;
            }
            auto ids = key == "quantization_config" ? (k == "source_expert_layers" ? &mx_ids : nullptr)
                     : k == "kv_source_layer_ids" ? &kv_ids
                     : k == "index_source_layer_ids" ? &index_ids
                     : k == "engram_layer_ids" ? &engram_ids : nullptr;
            if (!ids) {
                expect(c.skip_value());
                return;
            }
            if (ids == &mx_ids) source = true;
            expect(c.eat('['), k);
            if (c.eat(']')) return;
            do {
                uint64_t v{};
                expect(c.parse_uint64(v) && v <= INT_MAX, k);
                ids->push_back(int(v));
            } while (c.eat(','));
            expect(c.eat(']'), k);
        });
    });
    c.skip_ws();
    expect(c.empty() && num_layers && num_routed_experts && moe_intermediate_size && hidden_size &&
           vocab_size && num_heads && max_position_embeddings <= 1048576, "model dimensions");
    if (seen.contains("compress_ratios")) {
        expect(ratios.size() >= size_t(num_layers), "compress_ratios");
        for (size_t i = 0; i < ratios.size(); ++i)
            expect(ratios[i] == (i < size_t(num_layers) ? compression(i) : 0), "compress_ratios");
    }
    for (size_t i = 0; i < targets.size(); ++i)
        expect(targets[i] == num_layers - int(targets.size()) + int(i), "dspark_target_layer_ids");
    if (dspark) {
        expect(targets.size() == 3, "dspark_target_layer_ids");
        for (auto &[k, v] : dims)
            expect(!k.starts_with("dspark_") && k != "num_nextn_predict_layers", k);
    }
#if HDLAB_DSV41_QUANT_FITQ20
    if (manifest) format = CheckpointFormat::Fitq20;
#endif
#if HDLAB_ENABLE_QUANT_FITQ10 && HDLAB_DSV41_QUANT_MXFP
    if (!manifest && source) format = CheckpointFormat::FitqHybrid;
#endif
#if HDLAB_DSV41_QUANT_MXFP
    if (!manifest && !source && method == "fp8" && dtype == "fp4") format = CheckpointFormat::Mxfp4Fp8;
#endif
    expect(format != CheckpointFormat::Auto && (req == CheckpointFormat::Auto || req == format),
           "checkpoint format");
    auto mark = [&](vector<bool> &mask, const vector<int> &ids) {
        mask.resize(num_layers);
        for (int i : ids) {
            expect(i < num_layers && !mask[i], "layer id");
            mask[i] = true;
        }
    };
    mark(kv, kv_ids);
    mark(index, index_ids);
    mark(engram, engram_ids);
    // Candidate and compression layout validated above. Unknown global dependencies
    // must never enter the encoder-only path.
    ced = {num_layers, kv_ids.empty() ? -1 : *max_element(kv_ids.begin(),kv_ids.end()), 128, 128,
           num_layers == 40 && kv_ids == vector<int>{2,8,14,20} &&
           index_ids == vector<int>{2,8,14,20,24,28,32,36} && engram_ids == vector<int>{1,14}};
    mx.resize(num_layers, format == CheckpointFormat::Mxfp4Fp8);
    if (format == CheckpointFormat::FitqHybrid) mark(mx, mx_ids);
    if (format == CheckpointFormat::Fitq20) return;
    files = read_index(dir, [dspark](const string &k) {
        return (dspark && k.starts_with("mtp.")) || k.starts_with("layers.") || k == "head.weight" ||
               k == "embed.weight" || k == "norm.weight";
    });
}
} // namespace hdlab::dsv41
