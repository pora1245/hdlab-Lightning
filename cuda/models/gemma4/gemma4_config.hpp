#pragma once

#include "quant/safetensors/safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hdlab::gemma4 {

struct ModelConfig {
    uint32_t hidden_size{};
    uint32_t intermediate_size{};
    uint32_t num_hidden_layers{};
    uint32_t num_attention_heads{};
    uint32_t num_key_value_heads{};
    uint32_t head_dim{};
    uint32_t vocab_size{};
    uint32_t sliding_window{};
    uint32_t max_position_embeddings{};
    uint32_t pad_token_id{};
    uint32_t bos_token_id{};
    std::vector<uint32_t> eos_token_ids;
    std::vector<uint8_t> is_sliding;  // 1 = sliding_attention, 0 = full_attention
    std::vector<int32_t> sliding_idx; // layer -> index in SWA ring (or -1)
    std::vector<int32_t> global_idx;  // layer -> index in paged global KV (or -1)
    uint32_t num_sliding_layers{};
    uint32_t num_global_layers{};
    uint32_t global_head_dim{}, num_global_key_value_heads{};
    float rms_norm_eps{1e-6f}, final_logit_softcapping{30.f};

    uint64_t kv_bytes_per_global_token() const {
        return uint64_t(num_global_layers) * 2ull * num_global_key_value_heads * global_head_dim * 2;
    }
    uint32_t ring_capacity(uint32_t rows) const {
        // Writing a whole chunk must preserve the oldest row's window.
        return sliding_window + rows - 1u;
    }
    uint64_t swa_ring_bytes_per_slot(uint32_t rows = 1) const {
        return uint64_t(num_sliding_layers) * 2ull * ring_capacity(rows) * num_key_value_heads * head_dim * 2;
    }
    uint64_t global_page_bytes(uint32_t page_tokens = 64) const {
        return kv_bytes_per_global_token() * page_tokens;
    }

    // Simple minimal JSON DOM parser (only for tiny ~5 KiB config.json)
    struct Val {
        enum Kind { Null, Bool, Num, Str, Arr, Obj } kind{Null};
        bool b{};
        double d{};
        std::string s;
        std::vector<Val> a;
        std::vector<std::pair<std::string, Val>> o;
        const Val* get(std::string_view k) const {
            for (const auto& [ek, ev] : o)
                if (ek == k) return &ev;
            return nullptr;
        }
    };

    static bool parse_config(std::string_view input, Val& root) {
        auto parse_val = [](auto&& self, std::string_view& sv, Val& v) -> bool {
            auto ws = [&] {
                while (!sv.empty() && (sv[0] == ' ' || sv[0] == '\t' || sv[0] == '\r' || sv[0] == '\n'))
                    sv.remove_prefix(1);
            };
            ws();
            if (sv.empty()) return false;
            char ch = sv[0];
            if (ch == '"') {
                safetensors::detail::JsonCursor jc(sv);
                if (!jc.parse_string(v.s)) return false;
                // advance sv using quote scan
                sv.remove_prefix(1);
                while (!sv.empty()) {
                    char c = sv[0];
                    sv.remove_prefix(1);
                    if (c == '"') break;
                    if (c == '\\' && !sv.empty()) {
                        if (sv[0] == 'u' && sv.size() >= 5)
                            sv.remove_prefix(5);
                        else
                            sv.remove_prefix(1);
                    }
                }
                v.kind = Val::Str;
                return true;
            }
            if (ch == '{') {
                sv.remove_prefix(1);
                v.kind = Val::Obj;
                ws();
                if (!sv.empty() && sv[0] == '}') {
                    sv.remove_prefix(1);
                    return true;
                }
                while (true) {
                    Val key, elem;
                    if (!self(self, sv, key) || key.kind != Val::Str) return false;
                    ws();
                    if (sv.empty() || sv[0] != ':') return false;
                    sv.remove_prefix(1);
                    if (!self(self, sv, elem)) return false;
                    v.o.emplace_back(std::move(key.s), std::move(elem));
                    ws();
                    if (!sv.empty() && sv[0] == ',') {
                        sv.remove_prefix(1);
                        continue;
                    }
                    if (!sv.empty() && sv[0] == '}') {
                        sv.remove_prefix(1);
                        return true;
                    }
                    return false;
                }
            }
            if (ch == '[') {
                sv.remove_prefix(1);
                v.kind = Val::Arr;
                ws();
                if (!sv.empty() && sv[0] == ']') {
                    sv.remove_prefix(1);
                    return true;
                }
                while (true) {
                    Val elem;
                    if (!self(self, sv, elem)) return false;
                    v.a.push_back(std::move(elem));
                    ws();
                    if (!sv.empty() && sv[0] == ',') {
                        sv.remove_prefix(1);
                        continue;
                    }
                    if (!sv.empty() && sv[0] == ']') {
                        sv.remove_prefix(1);
                        return true;
                    }
                    return false;
                }
            }
            if (sv.starts_with("true")) {
                sv.remove_prefix(4);
                v.kind = Val::Bool;
                v.b = true;
                return true;
            }
            if (sv.starts_with("false")) {
                sv.remove_prefix(5);
                v.kind = Val::Bool;
                v.b = false;
                return true;
            }
            if (sv.starts_with("null")) {
                sv.remove_prefix(4);
                v.kind = Val::Null;
                return true;
            }
            // Number
            size_t len = 0;
            while (len < sv.size()) {
                char c = sv[len];
                if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
                    ++len;
                else
                    break;
            }
            if (len == 0) return false;
            std::string num(sv.substr(0, len));
            char* endp = nullptr;
            v.d = std::strtod(num.c_str(), &endp);
            if (endp != num.c_str() + num.size()) return false;
            sv.remove_prefix(len);
            v.kind = Val::Num;
            return true;
        };

        return parse_val(parse_val, input, root) && root.kind == Val::Obj;
    }

    static bool load(const std::string& checkpoint_dir, ModelConfig& out, std::string* err = nullptr) {
        auto fail = [&](const char* m) {
            if (err) *err = m;
            return false;
        };
        std::string txt;
        if (!safetensors::detail::read_file_bytes(checkpoint_dir + "/config.json", txt))
            return fail("cannot read config.json");
        out = ModelConfig{};
        Val root;
        if (!parse_config(txt, root)) return fail("invalid config.json");
        const Val* tc = root.get("text_config");
        if (!tc || tc->kind != Val::Obj) return fail("missing text_config");

        auto req_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            const Val* x = obj->get(k);
            if (!x || x->kind != Val::Num || !(x->d >= 0 && x->d <= UINT32_MAX) || x->d != std::floor(x->d))
                return false;
            dst = static_cast<uint32_t>(x->d);
            return true;
        };
        auto opt_f32 = [&](const Val* obj, const char* k, float& dst) {
            if (const Val* x = obj->get(k); x && x->kind == Val::Num) dst = static_cast<float>(x->d);
        };

        if (!req_u32(tc, "hidden_size", out.hidden_size) ||
            !req_u32(tc, "intermediate_size", out.intermediate_size) ||
            !req_u32(tc, "num_hidden_layers", out.num_hidden_layers) ||
            !req_u32(tc, "num_attention_heads", out.num_attention_heads) ||
            !req_u32(tc, "num_key_value_heads", out.num_key_value_heads) ||
            !req_u32(tc, "vocab_size", out.vocab_size) || !req_u32(tc, "sliding_window", out.sliding_window))
            return fail("missing required text_config dimensions");

        if (!out.num_attention_heads) return fail("invalid attention heads");
        if (!req_u32(tc, "head_dim", out.head_dim)) out.head_dim = out.hidden_size / out.num_attention_heads;
        req_u32(tc, "max_position_embeddings", out.max_position_embeddings);
        req_u32(tc, "pad_token_id", out.pad_token_id);
        req_u32(tc, "bos_token_id", out.bos_token_id);
        opt_f32(tc, "rms_norm_eps", out.rms_norm_eps);
        opt_f32(tc, "final_logit_softcapping", out.final_logit_softcapping);
        if (!req_u32(tc, "global_head_dim", out.global_head_dim) ||
            !req_u32(tc, "num_global_key_value_heads", out.num_global_key_value_heads) ||
            out.hidden_size != 5376 || out.intermediate_size != 21504 || out.num_attention_heads != 32 ||
            out.num_hidden_layers != 60 || out.head_dim != 256 || out.num_key_value_heads != 16 ||
            out.global_head_dim != 512 || out.num_global_key_value_heads != 4 || out.sliding_window != 1024 ||
            out.vocab_size != 262144 || out.rms_norm_eps != 1e-6f || out.final_logit_softcapping != 30.f)
            return fail("expected Gemma 4 31B text dimensions");
        for (auto key : {"attention_k_eq_v", "tie_word_embeddings"})
            if (auto x = tc->get(key); x && !x->b) return fail("expected tied embeddings and shared global K/V");
        for (auto key : {"enable_moe_block", "hidden_size_per_layer_input", "num_kv_shared_layers"})
            if (auto x = tc->get(key); x && (x->b || x->d != 0)) return fail("unsupported Gemma variant");
        // The kernels specialize the rotation range and frequencies for this checkpoint.
        if (auto rope = tc->get("rope_parameters")) {
            for (bool sliding : {true, false}) {
                auto params = rope->get(sliding ? "sliding_attention" : "full_attention");
                if (!params) continue;
                auto type = params->get("rope_type");
                auto theta = params->get("rope_theta");
                auto factor = params->get("partial_rotary_factor");
                if ((type && type->s != (sliding ? "default" : "proportional")) ||
                    (theta && theta->d != (sliding ? 10000. : 1000000.)) ||
                    (factor && factor->kind == Val::Num && factor->d != (sliding ? 1. : 0.25)))
                    return fail("unsupported Gemma RoPE parameters");
            }
        }
        auto types = tc->get("layer_types");
        for (unsigned l = 0; l < 60; l++) {
            bool sliding = l % 6 != 5;
            if (types &&
                (types->a.size() != 60 || types->a[l].s != (sliding ? "sliding_attention" : "full_attention")))
                return fail("invalid layer_types");
            out.is_sliding.push_back(sliding);
            out.sliding_idx.push_back(sliding ? int(out.num_sliding_layers++) : -1);
            out.global_idx.push_back(sliding ? -1 : int(out.num_global_layers++));
        }
        out.eos_token_ids = {1, 106};
        return true;
    }
};
} // namespace hdlab::gemma4
