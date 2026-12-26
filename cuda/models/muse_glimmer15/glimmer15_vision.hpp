#pragma once
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_loader.hpp"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_loader.hpp"
#include "quant/fitq20/fitq20_linear.cuh"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hdlab::glimmer15::vision {

struct Param {
    std::string name;
    uint64_t offset{}, size{};
    unsigned n{}, k{};
    bool packed{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10::Sm80Weight plan{};
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    bool packed20{};
    fitq20::Fitq20Weight plan20{};
    uint64_t v2_data_off{}, v2_srow_off{}, v2_osign_off{}, v2_isign_off{};
#endif
};
struct Group {
    uint64_t start{}, bytes{};
    std::vector<Param> params;
};

struct Layout {
    std::array<Group, 54> groups;
    uint64_t bytes{}, bank{};
    bool needs_f32_out{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10::RepackOptions options{};

    static fitq10::Container open(const std::string& path, bool probe) {
        fitq10::ReadOptions ro{};
        ro.allow_unpinned = true;
        if (probe) ro.verify = fitq10::VerifyMode::Streamed;
        return fitq10::Container::open(path, ro);
    }

    Layout(const fitq10::Container& c, fitq10::Mode mode) {
        options.mode = mode;
        const std::string base = "model.vision_tower.";
        unsigned count = 0;
        for (int i = 0; i < 54; ++i) {
            auto& g = groups[i];
            g.start = bytes;
            auto add = [&](std::string name, unsigned n, unsigned k = 0, bool packed = false, bool position = false) {
                auto& t = c.tensors.at(name);
                std::vector<uint64_t> shape{n};
                if (k) shape.push_back(k);
                const bool t4 = t.code == fitq10::Code::t4 && t.weight;
                const bool exact = t.format == QuantFormatId::Exact && t.dtype == "BF16" &&
                                   t.parts.at("data").byte_size() == 2ull * n * (k ? k : 1);
                if (t.shape != shape || !(exact || ((packed || position) && t4)))
                    throw std::runtime_error("invalid Glimmer vision parameter " + name);
                Param p{};
                p.name = std::move(name);
                p.offset = g.bytes;
                p.size = 2ull * n * (k ? k : 1);
                p.n = n;
                p.k = k;
                p.packed = packed && t4;
                if (p.packed) {
                    p.plan = c.sm80_plan(p.name, options);
                    p.size = p.plan.bytes();
                }
                g.bytes += (p.size + 255) & ~255ull;
                g.params.push_back(std::move(p));
                ++count;
            };
            auto norm = [&](std::string s) { add(s + ".weight", 1536); add(s + ".bias", 1536); };
            if (!i) {
                add(base + "patch_embedder.patch_embedding.weight", 1536, 1176);
                add(base + "patch_embedder.position_embedding_table.weight", 1024, 1536, false, true);
                norm(base + "ln_pre");
                norm(base + "ln_post");
            } else if (i <= 50) {
                auto l = base + "layers." + std::to_string(i - 1) + ".";
                norm(l + "norm1");
                norm(l + "norm2");
                auto linear = [&](std::string s, unsigned n, unsigned k) {
                    add(l + s + ".weight", n, k, true);
                    add(l + s + ".bias", n);
                };
                for (auto s : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"})
                    linear(s, 1536, 1536);
                linear("mlp.fc1", 8960, 1536);
                linear("mlp.fc2", 1536, 8960);
            } else if (i == 51) {
                add("model.vision_adapter.fc1.weight", 4096, 6144, true);
            } else if (i == 52) {
                add("model.vision_adapter.fc2.weight", 4096, 4096, true);
            } else {
                add("model.vision_projection.weight", 6656, 4096, true);
            }
            bytes += g.bytes;
            bank = std::max(bank, g.bytes);
        }
        if (count != 809) throw std::runtime_error("incomplete Glimmer vision layout");
        for (auto& [name, t] : c.tensors) if (t.format == QuantFormatId::Signs) ++count;
        if (count != c.tensors.size()) throw std::runtime_error("unexpected Glimmer vision tensors");
    }

    void load(const fitq10::Container& c, uint8_t* host) const {
        std::vector<uint8_t> strip(fitq10::min_strip_bytes);
        for (auto& g : groups) for (auto& p : g.params) {
            auto dst = host + g.start + p.offset;
            auto& t = c.tensors.at(p.name);
            if (p.packed) {
                c.repack_sm80(p.name, strip, [&](uint64_t off, fitq10::Bytes b) {
                    if (off > p.size || b.size() > p.size - off) return false;
                    std::memcpy(dst + off, b.data(), b.size());
                    return true;
                }, options);
            } else if (t.format == QuantFormatId::Exact) {
                std::memcpy(dst, t.parts.at("data").bytes.data(), p.size);
            } else {
                std::vector<float> table(1024 * 1536);
                if (!fitq10::decode_matrix(*t.weight, table)) throw std::runtime_error("invalid position table");
                for (size_t j = 0; j < table.size(); ++j) {
                    uint32_t u;
                    std::memcpy(&u, &table[j], 4);
                    reinterpret_cast<uint16_t*>(dst)[j] = (u + 0x7fff + ((u >> 16) & 1)) >> 16;
                }
            }
        }
    }
#endif

#ifdef HDLAB_ENABLE_QUANT_FITQ20
    static fitq20::Container open_v2(const std::string& dir, bool probe) {
        fitq20::ReadOptions ro{};
        ro.verify = probe ? fitq20::VerifyMode::Lazy : fitq20::VerifyMode::Immediate;
        ro.verify_threads = 8;
        return fitq20::Container::open(dir, ro);
    }

    explicit Layout(const fitq20::Container& c) {
        const auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
        const std::string base = "model.vision_tower.";
        unsigned count = 0;
        for (int i = 0; i < 54; ++i) {
            auto& g = groups[i];
            g.start = bytes;
            auto add = [&](std::string name, unsigned n, unsigned k = 0, bool packed = false, bool position = false) {
                const auto* tp = c.find_tensor(name);
                if (!tp) throw std::runtime_error("missing FITQ20 Glimmer vision parameter " + name);
                const auto& t = *tp;
                std::vector<uint64_t> shape{n};
                if (k) shape.push_back(k);
                const bool quant = (t.kind == fitq20::Kind::Packed || t.kind == fitq20::Kind::Plain8);
                const bool row_quant = (t.kind == fitq20::Kind::Int8Row || t.kind == fitq20::Kind::PackedRow);
                const bool exact = (t.kind == fitq20::Kind::Exact && t.dtype == "BF16" &&
                                    t.part("data").nbytes == 2ull * n * (k ? k : 1));
                if (t.shape != shape || !(exact || (packed && quant) || (position && (quant || row_quant))))
                    throw std::runtime_error("invalid FITQ20 Glimmer vision parameter " + name);
                Param p{};
                p.name = std::move(name);
                p.offset = g.bytes;
                p.size = 2ull * n * (k ? k : 1);
                p.n = n;
                p.k = k;
                p.packed20 = packed && quant;
                if (p.packed20) {
                    if (t.rot_in > 8192u || t.rot_out > 8192u)
                        throw std::runtime_error("FITQ20 vision rot > 8192 unsupported: " + p.name);
                    if (t.rot_in > 1u) {
                        const uint32_t b_a8 = fitq20::resolve_a8_block_size(k, c.a8_block_size);
                        const bool whole = (b_a8 == k);
                        if (b_a8 < 16u || (k % b_a8) != 0u ||
                            (!whole && (((b_a8 & (b_a8 - 1u)) != 0u) || b_a8 > 8192u)))
                            throw std::runtime_error("FITQ20 vision unsupported a8_block_size: " + p.name);
                    }
                    const auto sp = fitq20::plan_weight_stage(t);
                    p.v2_data_off = sp.data_off;
                    p.v2_srow_off = sp.s_row_off;
                    p.v2_osign_off = sp.out_signs_off;
                    uint64_t end = sp.total_bytes;
                    if (t.rot_in > 1u) {
                        const auto& st = c.tensor(t.sign_in);
                        if (st.kind != fitq20::Kind::Signs)
                            throw std::runtime_error("FITQ20 vision sign_in is not Signs: " + t.sign_in);
                        p.v2_isign_off = align256(end);
                        end = align256(p.v2_isign_off + st.part("bits").nbytes);
                    }
                    p.size = end;
                    p.plan20.rows = n;
                    p.plan20.cols = k;
                    p.plan20.code = (t.kind == fitq20::Kind::Plain8) ? fitq20::Code::plain8 : t.code;
                    p.plan20.unit = (t.kind == fitq20::Kind::Plain8) ? 1.0f : t.unit;
                    p.plan20.rot_in = t.rot_in;
                    p.plan20.rot_out = t.rot_out;
                    if (t.rot_out > 128u) needs_f32_out = true;
                    p.plan20.a8_block_size = (t.rot_in == 1u)
                        ? 0u : fitq20::resolve_a8_block_size(k, c.a8_block_size);
                }
                g.bytes += align256(p.size);
                g.params.push_back(std::move(p));
                ++count;
            };
            auto norm = [&](std::string s) { add(s + ".weight", 1536); add(s + ".bias", 1536); };
            if (!i) {
                add(base + "patch_embedder.patch_embedding.weight", 1536, 1176);
                add(base + "patch_embedder.position_embedding_table.weight", 1024, 1536, false, true);
                norm(base + "ln_pre");
                norm(base + "ln_post");
            } else if (i <= 50) {
                auto l = base + "layers." + std::to_string(i - 1) + ".";
                norm(l + "norm1");
                norm(l + "norm2");
                auto linear = [&](std::string s, unsigned n, unsigned k) {
                    add(l + s + ".weight", n, k, true);
                    add(l + s + ".bias", n);
                };
                for (auto s : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"})
                    linear(s, 1536, 1536);
                linear("mlp.fc1", 8960, 1536);
                linear("mlp.fc2", 1536, 8960);
            } else if (i == 51) {
                add("model.vision_adapter.fc1.weight", 4096, 6144, true);
            } else if (i == 52) {
                add("model.vision_adapter.fc2.weight", 4096, 4096, true);
            } else {
                add("model.vision_projection.weight", 6656, 4096, true);
            }
            bytes += g.bytes;
            bank = std::max(bank, g.bytes);
        }
        if (count != 809) throw std::runtime_error("incomplete FITQ20 Glimmer vision layout");
    }

    void load(const fitq20::Container& c, uint8_t* host) const {
        for (const auto& g : groups) for (const auto& p : g.params) {
            uint8_t* dst = host + g.start + p.offset;
            const auto& t = c.tensor(p.name);
            if (p.packed20) {
                const auto& dp = (t.kind == fitq20::Kind::Packed) ? t.part("streams") : t.part("u8");
                const auto& sr = t.part("s_row");
                std::memcpy(dst + p.v2_data_off, dp.ptr, dp.nbytes);
                std::memcpy(dst + p.v2_srow_off, sr.ptr, sr.nbytes);
                if (t.rot_out > 1u) {
                    const auto& os = t.part("out_signs");
                    std::memcpy(dst + p.v2_osign_off, os.ptr, os.nbytes);
                }
                if (t.rot_in > 1u) {
                    const auto& is = c.tensor(t.sign_in).part("bits");
                    std::memcpy(dst + p.v2_isign_off, is.ptr, is.nbytes);
                }
            } else if (t.kind == fitq20::Kind::Exact) {
                const auto& dp = t.part("data");
                std::memcpy(dst, dp.ptr, p.size);
            } else {
                std::vector<float> table;
                c.decode_tensor_f32(p.name, table);
                if (table.size() != 1024ull * 1536ull)
                    throw std::runtime_error("invalid FITQ20 vision position table");
                for (size_t j = 0; j < table.size(); ++j) {
                    uint32_t u = 0;
                    std::memcpy(&u, &table[j], 4);
                    if ((u & 0x7fffffffu) > 0x7f800000u)
                        reinterpret_cast<uint16_t*>(dst)[j] = static_cast<uint16_t>((u >> 16) | 0x0040u);
                    else
                        reinterpret_cast<uint16_t*>(dst)[j] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
                }
            }
        }
    }
#endif
};

} // namespace hdlab::glimmer15::vision
