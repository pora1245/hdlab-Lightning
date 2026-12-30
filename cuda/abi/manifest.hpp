#pragma once
#include <cmath>

#include "abi_shim.hpp"
#include "platform_handle.hpp"
#include <charconv>
#include <set>
#include <string_view>

namespace hdlab::abi::detail {

// Both formats have a closed set of scalar fields. Only legacy key=value
// pairs allow text or 0/1 in place of typed JSON values.
class ManifestReader {
    using Text = std::string_view;
    ManifestSpec& spec;
    Text input;
    std::set<std::string, std::less<>> keys;

    bool eat(char c) {
        if (!input.starts_with(c)) return false;
        input.remove_prefix(1);
        return true;
    }
    Text until(Text delimiters) {
        auto word = input.substr(0, input.find_first_of(delimiters));
        input.remove_prefix(word.size());
        return word;
    }
    void space() {
        while (!input.empty() && Text(" \t\r\n").find(input.front()) != Text::npos)
            input.remove_prefix(1);
    }
    bool hex4(uint32_t& n) {
        if (input.size() < 4) return false;
        auto end = input.data() + 4;
        auto r = std::from_chars(input.data(), end, n, 16);
        if (r.ec != std::errc{} || r.ptr != end) return false;
        input.remove_prefix(4);
        return true;
    }
    bool unicode(std::string& out) {
        uint32_t u;
        if (!hex4(u) || !u) return false;
        if (u >= 0xd800 && u <= 0xdfff) {
            uint32_t low;
            if (u >= 0xdc00 || !eat('\\') || !eat('u') || !hex4(low) ||
                low < 0xdc00 || low > 0xdfff) return false;
            u = 0x10000 + ((u - 0xd800) << 10) + (low - 0xdc00);
        }
        if (u < 0x80) {
            out += char(u);
        } else {
            if (u >= 0x10000) out += char(0xf0 | (u >> 18));
            if (u >= 0x800) out += char((u >= 0x10000 ? 0x80 : 0xe0) | ((u >> 12) & 63));
            out += char((u >= 0x800 ? 0x80 : 0xc0) | ((u >> 6) & 63));
            out += char(0x80 | (u & 63));
        }
        return true;
    }
    bool quoted(std::string& out) {
        if (!eat('"')) return false;
        while (!input.empty()) {
            if (eat('"')) return true;
            if (eat('\\')) {
                if (eat('u')) {
                    if (!unicode(out)) return false;
                    continue;
                }
                if (input.empty()) return false;
                auto i = Text("\"\\/bfnrt").find(input.front());
                if (i == Text::npos) return false;
                out += "\"\\/\b\f\n\r\t"[i];
            } else {
                if (static_cast<unsigned char>(input.front()) < 32) return false;
                out += input.front();
            }
            input.remove_prefix(1);
        }
        return false;
    }

    enum class Kind { JsonString, JsonLiteral, Pair };

    static bool set(std::string& field, Text value, Kind kind) {
        if (kind == Kind::JsonLiteral) return false;
        field = value;
        return true;
    }
    static bool set(bool& field, Text value, Kind kind) {
        if (kind == Kind::JsonString) return false;
        if (value == "true" || (kind == Kind::Pair && value == "1")) field = true;
        else if (value == "false" || (kind == Kind::Pair && value == "0")) field = false;
        else return false;
        return true;
    }
    template<class T> static bool set(T& field, Text value, Kind kind) {
        if (kind == Kind::JsonString || value.empty()) return false;
        if (kind == Kind::JsonLiteral && value.size() > 1 && value.front() == '0' && value[1] != '.') return false;
        auto end = value.data() + value.size();
        auto r = std::from_chars(value.data(), end, field);
        if constexpr (std::is_floating_point_v<T>)
            if (!std::isfinite(field)) return false;
        return r.ec == std::errc{} && r.ptr == end;
    }
    bool assign(Text key, Text value, Kind kind) {
        if (key == "rht_sign_mask_version") key = "sign_mask_version";
        if (key == "engram_dir") key = "ple_table_path";
        if (key == "dspark_confidence_threshold") key = "confidence_threshold";
        if (key.empty() || !keys.emplace(key).second) return false;
        auto put = [&](auto& field) { return set(field, value, kind); };
        if (key == "model") return put(spec.model);
        if (key == "draft") return put(spec.draft);
        if (key == "table_mode") return put(spec.table_mode);
        if (key == "quant") return put(spec.quant);
        if (key == "checkpoint_dir") return put(spec.checkpoint_dir);
        if (key == "ple_table") return put(spec.ple_table);
        if (key == "ple_table_path") return put(spec.ple_table_path);
        if (key == "drafter_path") return put(spec.drafter_path);
        if (key == "vision_path") return put(spec.vision_path);
        if (key == "exec_mode") return put(spec.exec_mode);
        if (key == "linear_state_dtype") return put(spec.linear_state_dtype);
        if (key == "hw_fp8") return put(spec.hw_fp8);
        if (key == "fast_math") return put(spec.fast_math);
        if (key == "router_precision") {
            // Rust serializes RouterPrecision::Fp32 as "fp32" in launch JSON.
            if (kind == Kind::JsonString && value == "fp32") value = "fp32_fma";
            return put(spec.router_precision);
        }
        if (key == "kv_format") return put(spec.kv_format);
        if (key == "v_rot_enabled") return put(spec.v_rot_enabled);
        if (key == "sign_mask_version") return put(spec.sign_mask_version);
        if (key == "draft_kv_format") return put(spec.draft_kv_format);
        if (key == "draft_window_cap") return put(spec.draft_window_cap);
        if (key == "draft_sink_tokens") return put(spec.draft_sink_tokens);
        if (key == "dspark_skip_multi_ingest") return put(spec.dspark_skip_multi_ingest);
        if (key == "attn_mode") return put(spec.attn_mode);
        if (key == "moe_balance") return put(spec.moe_balance);
        if (key == "comm_mode") return put(spec.comm_mode);
        if (key == "engram_prefetch") return put(spec.engram_prefetch);
        if (key == "ram_kv_offload") return put(spec.ram_kv_offload);
        if (key == "ram_kv_budget_bytes") {
            // An unset optional budget serializes as null in Launch::manifest.
            if (kind == Kind::JsonLiteral && value == "null") {
                spec.ram_kv_budget_bytes = 0;
                return true;
            }
            return put(spec.ram_kv_budget_bytes);
        }
        if (key == "tp_fused_ar") return put(spec.tp_fused_ar);
        if (key == "target_verify") return put(spec.target_verify);
        if (key == "prompt_lookup") return put(spec.prompt_lookup);
        if (key == "suffix_draft") return put(spec.suffix_draft);
        if (key == "token_recycle") return put(spec.token_recycle);
        if (key == "copy_verify") return put(spec.copy_verify);
        if (key == "varlen_verify_budget") return put(spec.varlen_verify_budget);
        if (key == "relax_thinking_only") return put(spec.relax_thinking_only);
        if (key == "relax_auto_backoff") return put(spec.relax_auto_backoff);
        if (key == "draft_typical") return put(spec.draft_typical);
        if (key == "moe_renorm") return put(spec.moe_renorm);
        if (key == "green_ctx") return put(spec.green_ctx);
        if (key == "dbo") return put(spec.dbo);
        if (key == "draft_verify_row_budget") return put(spec.draft_verify_row_budget);
        if (key == "draft_proposal_max_k") return put(spec.draft_proposal_max_k);
        if (key == "relax_topk") return put(spec.relax_topk);
        if (key == "moe_min_experts") return put(spec.moe_min_experts);
        if (key == "prefill_version") return put(spec.prefill_version);
        if (key == "prefill_ced_mode") return put(spec.prefill_ced_mode);
        if (key == "yoco_replay_tokens") return put(spec.yoco_replay_tokens);
        if (key == "priority_sm_count") return put(spec.priority_sm_count);
        if (key == "dbo_min_rows") return put(spec.dbo_min_rows);
        if (key == "relax_logit_delta") return put(spec.relax_logit_delta);
        if (key == "draft_typical_eps") return put(spec.draft_typical_eps);
        if (key == "draft_typical_alpha") return put(spec.draft_typical_alpha);
        if (key == "draft_fuzzy_js") return put(spec.draft_fuzzy_js);
        if (key == "moe_mass_threshold") return put(spec.moe_mass_threshold);
        if (key == "moe_relative_drop") return put(spec.moe_relative_drop);
        if (key == "draft_cum_conf")
            return put(spec.draft_cum_conf) && spec.draft_cum_conf >= 0 && spec.draft_cum_conf <= 1;
        if (key == "dead_row_tau")
            return put(spec.dead_row_tau) && spec.dead_row_tau >= 0 && spec.dead_row_tau <= 1;
        if (key == "sere_threshold") return put(spec.sere_threshold);
        if (key == "priority_sm_pct") return put(spec.priority_sm_pct);
        if (key == "drafter_ko") return put(spec.drafter_ko);
        if (key == "drafter_batch") return put(spec.drafter_batch);
        if (key == "draft_max_k") return put(spec.draft_max_k);
        if (key == "draft_max_active") return put(spec.draft_max_active);
        if (key == "confidence_threshold") return put(spec.confidence_threshold);
        if (key == "draft_kv_offload") return put(spec.draft_kv_offload);
        if (key == "cp_kv_degree") return put(spec.cp_kv_degree);
        if (key == "attn_kv_shard_mode") return put(spec.attn_kv_shard_mode);
        if (key == "available_bytes") return put(spec.available_bytes);
        if (key == "vision") return put(spec.vision_enabled);
        if (key == "drafter") return put(spec.drafter_mode);
        if (key == "mock") return put(spec.mock);
        if (key == "synthetic_fallback") return put(spec.synthetic_fallback);
        return false;
    }

    bool object() {
        if (!eat('{')) return false;
        do {
            space();
            std::string key, decoded;
            if (!quoted(key)) return false;
            space();
            if (!eat(':')) return false;
            space();
            if (input.starts_with('"')) {
                if (!quoted(decoded) || !assign(key, decoded, Kind::JsonString)) return false;
            } else {
                if (!assign(key, until(",} \t\r\n"), Kind::JsonLiteral)) return false;
            }
            space();
        } while (eat(','));
        return eat('}');
    }

    bool pairs() {
        while (!input.empty()) {
            if (eat('#')) {
                until("\n");
            } else {
                auto key = until("= \t\r\n");
                space();
                if (!eat('=')) return false;
                while (eat(' ') || eat('\t')) {}
                std::string decoded;
                Text value;
                if (input.starts_with('"')) {
                    if (!quoted(decoded)) return false;
                    value = decoded;
                } else if (eat('\'')) {
                    value = until("'\r\n");
                    if (!eat('\'')) return false;
                } else {
                    value = until(" \t\r\n,;#");
                    if (value.empty()) return false;
                }
                if (!assign(key, value, Kind::Pair)) return false;
                if (!input.empty() && Text(" \t\r\n,;#").find(input.front()) == Text::npos)
                    return false;
            }
            space();
            if (eat(',') || eat(';')) space();
        }
        return true;
    }

public:
    explicit ManifestReader(ManifestSpec& s) : spec(s), input(s.raw_manifest) {}
    bool parse() {
        if (input.find('\0') != Text::npos) return false;
        space();
        if (input.starts_with('{')) {
            if (!object()) return false;
            space();
        } else if (!pairs()) return false;
        return input.empty() && !keys.empty() && (spec.draft.empty() || spec.draft == spec.drafter_mode) &&
               (spec.cp_kv_degree == 1 || spec.cp_kv_degree == 2 || spec.cp_kv_degree == 4);
    }
};

inline StatusC read_manifest(const OpenC& o, ManifestSpec& spec) {
    constexpr uint64_t limit = 1u << 20;
    if (!handles::valid(o.manifest_fd) || !o.manifest_bytes || o.manifest_bytes > limit)
        return status(1, "invalid manifest fd or byte count");
    auto& raw = spec.raw_manifest;
    raw.resize(o.manifest_bytes);
    int32_t error{};
    if (!handles::read_manifest_bytes(o.manifest_fd, raw.data(), raw.size(), error)) {
        auto s = status(7, error ? "manifest read failed" : "short manifest");
        s.native_code = error;
        return s;
    }
    if (!ManifestReader(spec).parse()) return status(1, "invalid deployment manifest");
    return spec.validate_sm80();
}
} // namespace hdlab::abi::detail
