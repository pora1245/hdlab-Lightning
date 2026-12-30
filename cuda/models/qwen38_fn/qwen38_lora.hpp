#pragma once
#include "quant/bf16/bf16.hpp"
#if HDLAB_ENABLE_QUANT_FITQ10
// Preserve the existing header order for the shared Qwen CUDA translation unit.
#include "core/platform_os.hpp"
#include "quant/fitq10/canonical_json.hpp"
#endif
#include "quant/safetensors/safetensors.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <set>

namespace hdlab::qwen38::lora {
constexpr unsigned MAX_LORA_SLOTS = 16;
enum Module : unsigned { Query, Key, Value, Output, QKV, Z, A, B, Out, Gate, Up, Down, Count };
struct Shape {
    const char *name;
    unsigned in, out;
};
inline constexpr Shape shapes[] = {
    {"self_attn.q_proj", 2560, 6144},         {"self_attn.k_proj", 2560, 512},
    {"self_attn.v_proj", 2560, 512},          {"self_attn.o_proj", 6144, 2560},
    {"linear_attn.in_proj_qkv", 2560, 10240}, {"linear_attn.in_proj_z", 2560, 6144},
    {"linear_attn.in_proj_a", 2560, 48},      {"linear_attn.in_proj_b", 2560, 48},
    {"linear_attn.out_proj", 6144, 2560},     {"mlp.shared_expert.gate_proj", 2560, 640},
    {"mlp.shared_expert.up_proj", 2560, 640}, {"mlp.shared_expert.down_proj", 640, 2560}};
constexpr unsigned stride = 48 * Count;
struct Pair {
    const uint16_t *a{}, *b{};
    unsigned rank{};
    float scaling{};
};
static_assert(sizeof(Pair) == 24);
constexpr unsigned full_qg_bit = 1u << 31;
constexpr unsigned qg_width = 2 * shapes[Query].out;
HDLAB_HD constexpr unsigned pair_rank(unsigned packed) { return packed & ~full_qg_bit; }
HDLAB_HD constexpr bool pair_full_qg(unsigned packed) { return packed & full_qg_bit; }
struct Plan {
    std::string spec;
    unsigned slots{}, max_rank{};
    uint64_t bytes{};
    std::array<unsigned, 48> mask{};
    bool has_full_qg{}, has_qsa_lora{}, has_gdn_in_lora{}, has_gdn_out_lora{}, has_shared_lora{};
};
inline void check(bool ok, const char *msg = "invalid Qwen LoRA adapter") {
    if (!ok)
        throw std::runtime_error(msg);
}
inline std::pair<unsigned, float> config(const std::string &path) {
    std::string text;
    check(safetensors::detail::read_file_bytes(path, text));
    safetensors::detail::JsonCursor c(text);
    check(c.eat('{'));
    unsigned rank = 0;
    float alpha = 0;
    bool rslora = false;
    std::set<std::string> keys;
    do {
        std::string key;
        check(c.parse_string(key) && c.eat(':'));
        check(keys.insert(key).second, "duplicate LoRA config key");
        c.skip_ws();
        if (c.peek() == 'n' && (key == "use_rslora" || key == "use_dora" ||
                                key == "alpha_pattern" || key == "rank_pattern")) {
            for (char ch : std::string_view("null"))
                check(c.peek() == ch && c.eat(ch), "invalid LoRA null literal");
            continue;
        }
        if (key == "use_rslora" || key == "use_dora") {
            bool enabled = c.peek() == 't';
            for (char ch : std::string_view(enabled ? "true" : "false"))
                check(c.peek() == ch && c.eat(ch), "use_rslora and use_dora must be booleans");
            if (key == "use_rslora")
                rslora = enabled;
            else
                check(!enabled, "LoRA use_dora=true is unsupported");
        } else if (key == "alpha_pattern" || key == "rank_pattern") {
            check(c.eat('{') && c.eat('}'), key == "alpha_pattern" ? "LoRA alpha_pattern must be empty"
                                                                  : "LoRA rank_pattern must be empty");
        } else if (key == "r" || key == "lora_alpha") {
            std::string token;
            while (c.peek() && std::string_view("0123456789.eE+-").find(c.peek()) != std::string_view::npos) {
                token += c.peek();
                c.eat(c.peek());
            }
            auto number = [&](auto &x) {
                auto end = token.data() + token.size();
                auto r = std::from_chars(token.data(), end, x);
                check(r.ec == std::errc{} && r.ptr == end);
            };
            if (key == "r") {
                number(rank);
                check(rank && rank <= 128, "LoRA rank must be 1..128");
            } else {
                number(alpha);
                check(std::isfinite(alpha));
            }
        } else
            check(c.skip_value());
    } while (c.eat(','));
    check(c.eat('}') && rank && keys.count("lora_alpha"));
    c.skip_ws();
    check(c.empty());
    return {rank, alpha / (rslora ? std::sqrt(float(rank)) : float(rank))};
}
inline uint64_t aligned(uint64_t n) { return (n + 255) & ~uint64_t(255); }
// Query visits metadata only. Bind repeats validation before writing each bounded slice.
template <class Upload> Plan visit(std::string_view spec, Upload upload) {
    Plan p;
    p.spec = spec;
    std::set<std::string> names;
    std::vector<Pair> table;
    p.slots = 1 + std::count(spec.begin(), spec.end(), ',');
    check(p.slots <= MAX_LORA_SLOTS);
    table.resize(p.slots * stride);
    p.bytes = aligned(table.size() * sizeof(Pair));
    for (unsigned slot = 0; slot < p.slots; ++slot) {
        auto end = spec.find(',');
        auto item = spec.substr(0, end);
        if (end != spec.npos)
            spec.remove_prefix(end + 1);
        auto eq = item.find('=');
        auto name = item.substr(0, eq);
        check(eq != item.npos && eq && eq <= 64 &&
              name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") ==
                  name.npos &&
              names.emplace(name).second);
        std::string dir(item.substr(eq + 1));
        check(dir.starts_with('/'));
        auto [rank, scaling] = config(dir + "/adapter_config.json");
        p.max_rank = std::max(rank, p.max_rank);
        safetensors::MappedShard shard;
        std::unordered_map<std::string, safetensors::TensorView> tensors;
        check(shard.open(dir + "/adapter_model.safetensors", tensors, {}) && !tensors.empty());
        std::array<unsigned, stride> seen{};
        for (auto &[key, t] : tensors) {
            std::string_view k = key;
            for (std::string_view prefix : {"base_model.model.model.language_model.",
                                            "base_model.model.model.", "model.language_model.", "model."})
                if (k.starts_with(prefix)) {
                    k.remove_prefix(prefix.size());
                    break;
                }
            check(k.starts_with("layers."));
            k.remove_prefix(7);
            unsigned layer;
            auto last = k.data() + k.size();
            auto r = std::from_chars(k.data(), last, layer);
            check(r.ec == std::errc{} && layer < 48 && r.ptr != last && *r.ptr == '.', "invalid LoRA layer index");
            k.remove_prefix(r.ptr + 1 - k.data());
            auto cut = k.find(".lora_");
            check(cut != k.npos);
            unsigned m = 0;
            while (m < Count && k.substr(0, cut) != shapes[m].name)
                ++m;
            check(m < Count && (m >= Gate || ((m <= Output) == (layer % 4 == 3))));
            k.remove_prefix(cut + 6);
            bool a = k == "A.weight" || k == "A.default.weight";
            check(a || k == "B.weight" || k == "B.default.weight");
            auto idx = layer * Count + m;
            unsigned bit = a ? 1 : 2;
            check(!(seen[idx] & bit), "duplicate LoRA A/B tensor");
            seen[idx] |= bit;
            bool full_qg = !a && m == Query && t.shape == std::vector<int64_t>{qg_width, rank};
            check(full_qg || t.shape == std::vector<int64_t>{a ? rank : shapes[m].out, a ? shapes[m].in : rank},
                  "LoRA tensor shape or rank mismatch");
            using D = safetensors::Dtype;
            check(t.dtype == D::BF16 || t.dtype == D::F16 || t.dtype == D::F32);
            auto &pair = table[slot * stride + idx];
            // B may precede A in the shard iteration.
            pair.rank |= rank | (full_qg ? full_qg_bit : 0);
            p.has_full_qg |= full_qg;
            pair.scaling = scaling;
            (a ? pair.a : pair.b) = upload(p.bytes, &t, nullptr, t.numel() * 2);
            p.bytes += aligned(t.numel() * 2);
            p.mask[layer] |= 1u << m;
            p.has_qsa_lora |= m <= Output;
            p.has_gdn_in_lora |= m >= QKV && m <= B;
            p.has_gdn_out_lora |= m == Out;
            p.has_shared_lora |= m >= Gate;
        }
        shard.close();
        for (auto bits : seen)
            check(!bits || bits == 3, "missing LoRA A/B pair");
    }
    upload(0, nullptr, table.data(), table.size() * sizeof(Pair));
    return p;
}
inline Plan inspect(std::string_view spec) {
    return visit(spec,
                 [](uint64_t, const safetensors::TensorView *, const Pair *, uint64_t) -> const uint16_t * {
                     return nullptr;
                 });
}
} // namespace hdlab::qwen38::lora
