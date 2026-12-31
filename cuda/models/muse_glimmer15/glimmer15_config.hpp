#pragma once

#include "models/muse_glimmer15/glimmer15_kv.hpp"
#include "quant/linear_backend.hpp"
#include "quant/safetensors/safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <string>
#include <vector>

namespace hdlab::glimmer15 {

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
    float rms_norm_eps{1e-5f};
    float post_norm_eps{1e-8f};
    float qk_scale_factor{1.0f};
    float output_multiplier{1.0f};
    float final_logit_softcapping{0.0f};
    float rope_theta{500000.0f};
    std::vector<uint8_t> is_sliding;   // 1 = sliding_attention, 0 = full_attention
    std::vector<float> layer_rope;     // 0.0f = NoPE, else theta
    std::vector<uint32_t> layer_intermediate_sizes; // optional per-layer MLP width

    uint32_t layer_intermediate(uint32_t layer) const {
        return (layer < layer_intermediate_sizes.size() && layer_intermediate_sizes[layer] > 0u)
            ? layer_intermediate_sizes[layer] : intermediate_size;
    }
    std::vector<int32_t> sliding_idx;  // layer -> index in SWA ring (or -1)
    std::vector<int32_t> global_idx;   // layer -> index in paged global KV (or -1)
    uint32_t num_sliding_layers{};
    uint32_t num_global_layers{};
    qlinear::QuantKind quant_kind{qlinear::QuantKind::Bf16};
    uint32_t quant_group_size{256};

    KvFormat kv_format{KvFormat::RhtInt8Kv};

    uint64_t kv_bytes_per_global_token() const {
        return uint64_t(num_global_layers) * 2ull * num_key_value_heads * kv_row_bytes(kv_format);
    }
    uint32_t ring_capacity(uint32_t rows) const {
        // Writing a whole chunk must preserve the oldest row's window.
        return kv_capacity<TargetPage>(kv_format, sliding_window + rows - 1u);
    }
    uint64_t swa_ring_bytes_per_slot(uint32_t rows = 1) const {
        return uint64_t(num_sliding_layers) * 2ull * ring_capacity(rows) *
               num_key_value_heads * kv_row_bytes(kv_format);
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
            for (const auto& [ek, ev] : o) if (ek == k) return &ev;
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
                    char c = sv[0]; sv.remove_prefix(1);
                    if (c == '"') break;
                    if (c == '\\' && !sv.empty()) {
                        if (sv[0] == 'u' && sv.size() >= 5) sv.remove_prefix(5);
                        else sv.remove_prefix(1);
                    }
                }
                v.kind = Val::Str;
                return true;
            }
            if (ch == '{') {
                sv.remove_prefix(1); v.kind = Val::Obj; ws();
                if (!sv.empty() && sv[0] == '}') { sv.remove_prefix(1); return true; }
                while (true) {
                    Val key, elem;
                    if (!self(self, sv, key) || key.kind != Val::Str) return false;
                    ws(); if (sv.empty() || sv[0] != ':') return false; sv.remove_prefix(1);
                    if (!self(self, sv, elem)) return false;
                    v.o.emplace_back(std::move(key.s), std::move(elem));
                    ws();
                    if (!sv.empty() && sv[0] == ',') { sv.remove_prefix(1); continue; }
                    if (!sv.empty() && sv[0] == '}') { sv.remove_prefix(1); return true; }
                    return false;
                }
            }
            if (ch == '[') {
                sv.remove_prefix(1); v.kind = Val::Arr; ws();
                if (!sv.empty() && sv[0] == ']') { sv.remove_prefix(1); return true; }
                while (true) {
                    Val elem;
                    if (!self(self, sv, elem)) return false;
                    v.a.push_back(std::move(elem));
                    ws();
                    if (!sv.empty() && sv[0] == ',') { sv.remove_prefix(1); continue; }
                    if (!sv.empty() && sv[0] == ']') { sv.remove_prefix(1); return true; }
                    return false;
                }
            }
            if (sv.starts_with("true")) { sv.remove_prefix(4); v.kind = Val::Bool; v.b = true; return true; }
            if (sv.starts_with("false")) { sv.remove_prefix(5); v.kind = Val::Bool; v.b = false; return true; }
            if (sv.starts_with("null")) { sv.remove_prefix(4); v.kind = Val::Null; return true; }
            // Number
            size_t len = 0;
            while (len < sv.size()) {
                char c = sv[len];
                if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E') ++len;
                else break;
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
        auto fail = [&](const char* m) { if (err) *err = m; return false; };
        std::string txt;
        if (!safetensors::detail::read_file_bytes(checkpoint_dir + "/config.json", txt))
            return fail("cannot read config.json");
        out = ModelConfig{};
        Val root;
        if (!parse_config(txt, root)) return fail("invalid config.json");
        const Val* tc = root.get("text_config");
        if (!tc || tc->kind != Val::Obj) tc = &root;

        auto req_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            const Val* x = obj->get(k);
            if (!x || x->kind != Val::Num || !(x->d >= 0.0 && x->d <= double(UINT32_MAX)) ||
                x->d != std::floor(x->d))
                return false;
            dst = static_cast<uint32_t>(std::llround(x->d));
            return true;
        };
        auto opt_f32 = [&](const Val* obj, const char* k, float& dst) {
            if (const Val* x = obj->get(k); x && x->kind == Val::Num) dst = static_cast<float>(x->d);
        };

        if (!req_u32(tc, "hidden_size", out.hidden_size) ||
            !req_u32(tc, "num_hidden_layers", out.num_hidden_layers) ||
            !req_u32(tc, "num_attention_heads", out.num_attention_heads) ||
            !req_u32(tc, "num_key_value_heads", out.num_key_value_heads) ||
            !req_u32(tc, "vocab_size", out.vocab_size) ||
            !req_u32(tc, "sliding_window", out.sliding_window))
            return fail("missing required text_config dimensions");
        uint32_t scalar_i = 0u;
        const bool has_scalar_key = tc->get("intermediate_size") != nullptr && tc->get("intermediate_size")->kind != Val::Null;
        const bool has_i = req_u32(tc, "intermediate_size", scalar_i);
        if (has_scalar_key && (!has_i || scalar_i == 0u))
            return fail("invalid text_config.intermediate_size");
        if (const Val* li = tc->get("layer_intermediate_sizes"); li && li->kind != Val::Null) {
            if (li->kind != Val::Arr || li->a.size() != out.num_hidden_layers)
                return fail("invalid text_config.layer_intermediate_sizes");
            out.layer_intermediate_sizes.reserve(out.num_hidden_layers);
            uint32_t max_i = 0u;
            for (const auto& item : li->a) {
                if (item.kind != Val::Num || !(item.d >= 1.0 && item.d <= double(UINT32_MAX)) ||
                    item.d != std::floor(item.d))
                    return fail("invalid text_config.layer_intermediate_sizes entry");
                const uint32_t v = static_cast<uint32_t>(std::llround(item.d));
                out.layer_intermediate_sizes.push_back(v);
                if (v > max_i) max_i = v;
            }
            out.intermediate_size = max_i;
        } else if (!has_i || scalar_i == 0u) {
            return fail("missing text_config.intermediate_size");
        } else {
            out.intermediate_size = scalar_i;
        }

        if (!out.num_attention_heads) return fail("invalid attention heads");
        if (!req_u32(tc, "head_dim", out.head_dim))
            out.head_dim = out.hidden_size / out.num_attention_heads;
        req_u32(tc, "max_position_embeddings", out.max_position_embeddings);
        req_u32(tc, "pad_token_id", out.pad_token_id);
        req_u32(tc, "bos_token_id", out.bos_token_id);
        if (const Val* e = tc->get("eos_token_id")) {
            if (e->kind == Val::Num) out.eos_token_ids.push_back(static_cast<uint32_t>(std::llround(e->d)));
            else if (e->kind == Val::Arr) {
                for (const auto& item : e->a)
                    if (item.kind == Val::Num) out.eos_token_ids.push_back(static_cast<uint32_t>(std::llround(item.d)));
            }
        }
        opt_f32(tc, "rms_norm_eps", out.rms_norm_eps);
        opt_f32(tc, "post_norm_eps", out.post_norm_eps);
        opt_f32(tc, "qk_scale_factor", out.qk_scale_factor);
        opt_f32(tc, "output_multiplier", out.output_multiplier);
        opt_f32(tc, "final_logit_softcapping", out.final_logit_softcapping);
        if (const Val* rp = tc->get("rope_parameters"); rp && rp->kind == Val::Obj)
            opt_f32(rp, "rope_theta", out.rope_theta);

        out.is_sliding.assign(out.num_hidden_layers, 0);
        out.layer_rope.assign(out.num_hidden_layers, out.rope_theta);
        if (const Val* lt = tc->get("layer_types"); lt && lt->kind == Val::Arr && lt->a.size() == out.num_hidden_layers) {
            for (uint32_t l = 0; l < out.num_hidden_layers; ++l)
                out.is_sliding[l] = (lt->a[l].kind == Val::Str && lt->a[l].s == "sliding_attention") ? 1 : 0;
        }
        if (const Val* lr = tc->get("layer_rope_theta"); lr && lr->kind == Val::Arr && lr->a.size() == out.num_hidden_layers) {
            for (uint32_t l = 0; l < out.num_hidden_layers; ++l)
                if (lr->a[l].kind == Val::Num) out.layer_rope[l] = static_cast<float>(lr->a[l].d);
        }

        out.sliding_idx.assign(out.num_hidden_layers, -1);
        out.global_idx.assign(out.num_hidden_layers, -1);
        for (uint32_t l = 0; l < out.num_hidden_layers; ++l) {
            if (out.is_sliding[l]) out.sliding_idx[l] = int32_t(out.num_sliding_layers++);
            else out.global_idx[l] = int32_t(out.num_global_layers++);
        }
        if (out.num_global_layers == 0u || out.num_key_value_heads == 0u || out.head_dim == 0u)
            return fail("config must have at least one global attention layer and nonzero KV geometry");

        out.quant_kind = qlinear::QuantKind::Bf16;
        std::error_code ec;
        if (std::filesystem::exists(checkpoint_dir + "/fitq_manifest.json", ec) && !ec) {
            out.quant_kind = qlinear::QuantKind::Fitq20;
        } else if (std::filesystem::exists(checkpoint_dir + "/model.fitq", ec) && !ec) {
            out.quant_kind = qlinear::QuantKind::Fitq10;
        } else if (const Val* qc = root.get("quantization_config"); qc && qc->kind == Val::Obj) {
            const Val* qm = qc->get("quant_method");
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            if (qm && qm->kind == Val::Str && qm->s == "fractional_q4") {
                out.quant_kind = qlinear::QuantKind::FractionalQ4;
                req_u32(qc, "group_size", out.quant_group_size);
            } else
#endif
            if (qm && qm->kind == Val::Str && qm->s == "fitq") {
                out.quant_kind = qlinear::QuantKind::Fitq20;
            } else {
                return fail("unsupported quantization_config.quant_method");
            }
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        if (out.quant_kind == qlinear::QuantKind::FractionalQ4) {
            bool bad_i = (out.intermediate_size % fq4::GROUP_SIZE) != 0u;
            for (uint32_t l = 0; !bad_i && l < out.num_hidden_layers; ++l)
                if ((out.layer_intermediate(l) % fq4::GROUP_SIZE) != 0u) bad_i = true;
            if (out.quant_group_size != fq4::GROUP_SIZE || out.hidden_size % fq4::GROUP_SIZE ||
                bad_i || (out.num_attention_heads * out.head_dim) % fq4::GROUP_SIZE)
                return fail("invalid fractional_q4 group geometry");
        }
#endif
        if (out.head_dim != 128 || out.num_attention_heads == 0 ||
            out.num_key_value_heads == 0 || (out.num_attention_heads % out.num_key_value_heads) != 0)
            return fail("invalid attention geometry");
        return true;
    }
};

} // namespace hdlab::glimmer15
