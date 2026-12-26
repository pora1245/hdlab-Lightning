// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/bf16/bf16.hpp"
#include <cstdint>
#include <string_view>

namespace hdlab::fitq20 {

enum class Code : uint32_t {
    fq0p5 = 0,
    fq0p75 = 1,
    fq1 = 2,
    fq1p25 = 3,
    fq1p5 = 4,
    fq1p75 = 5,
    fq2 = 6,
    fq2p5 = 7,
    fq3 = 8,
    fq3p5 = 9,
    fq4 = 10,
    fq4p5 = 11,
    fq5 = 12,
    fq5p5 = 13,
    fq6 = 14,
    plain8 = 15,
    invalid = 16
};

inline constexpr uint32_t kNumTrellisCodes = 15u;

enum class ModeId : uint8_t {
    Plain8 = 0,
    Q2 = 1,
    Q3 = 2,
    Q4 = 3,
    U4_V8 = 16,
    V16_TERN = 17,
    V16_LIN = 19
};

struct Geometry {
    ModeId mode_id{ModeId::Plain8};
    uint32_t V{};
    uint32_t L{};
    uint32_t kS_c{};
    uint32_t f_bits{};
    uint32_t sc{};
    uint32_t delta{};
    uint32_t W{};
    uint32_t q_max{};
    float centre{};
    uint32_t unit_bits{};
    bool signed_xor{};
};

HDLAB_HD constexpr Geometry geometry(Code c) {
    switch (c) {
    case Code::fq0p5:  return {ModeId::V16_LIN,  16, 32,  8, 0, 1, 0,  4,   3,   1.5f, 0x3F40BFF2u, false};
    case Code::fq0p75: return {ModeId::V16_TERN, 16, 32, 12, 0, 1, 0,  6,   2,   1.0f, 0x3FA43882u, false};
    case Code::fq1:    return {ModeId::U4_V8,     8, 32,  8, 0, 1, 0,  8,  15,   7.5f, 0x3E56958Au, false};
    case Code::fq1p25: return {ModeId::Q2,        8, 32, 10, 0, 1, 0, 10,  30,  15.0f, 0x3E18AD25u, false};
    case Code::fq1p5:  return {ModeId::Q2,        8, 32, 12, 0, 1, 0, 12,  30,  15.0f, 0x3E19EED5u, false};
    case Code::fq1p75: return {ModeId::Q2,        4, 32,  7, 0, 1, 0, 14,  30,  15.0f, 0x3E24ED9Bu, false};
    case Code::fq2:    return {ModeId::Q3,        4, 32,  8, 0, 1, 0, 16,  45,  22.5f, 0x3E004030u, false};
    case Code::fq2p5:  return {ModeId::Q3,        4, 32, 10, 0, 1, 0, 20,  45,  22.5f, 0x3E05617Au, false};
    case Code::fq3:    return {ModeId::Q2,        4, 32,  8, 1, 1, 8, 24,  38,  19.0f, 0x3E18A01Cu, false};
    case Code::fq3p5:  return {ModeId::Q2,        4, 24,  6, 2, 1, 4, 28,  42,  21.0f, 0x3E14F4B8u, false};
    case Code::fq4:    return {ModeId::Q3,        4, 32,  8, 2, 1, 4, 32,  57,  28.5f, 0x3DF62ACFu, false};
    case Code::fq4p5:  return {ModeId::Q3,        4, 32, 10, 2, 1, 4, 36,  57,  28.5f, 0x3DFCE181u, false};
    case Code::fq5:    return {ModeId::Q3,        4, 32,  8, 3, 4, 7, 40, 229, 114.5f, 0x3D073D59u, true};
    case Code::fq5p5:  return {ModeId::Q3,        4, 24,  6, 4, 3, 4, 44, 195,  97.5f, 0x3D1DDC2Bu, true};
    case Code::fq6:    return {ModeId::Q4,        4, 32,  8, 4, 3, 4, 48, 240, 120.0f, 0x3D116618u, true};
    case Code::plain8: return {ModeId::Plain8,    4,  0,  0, 0, 1, 0, 64, 255, 128.0f, 0x3F800000u, true};
    default:           return {};
    }
}

HDLAB_HD constexpr bool is_trellis_code(Code c) {
    return static_cast<uint32_t>(c) < kNumTrellisCodes;
}

HDLAB_HD constexpr float effective_centre(Code c) {
    const Geometry g = geometry(c);
    return g.signed_xor ? (g.centre - 128.0f) : g.centre;
}

HDLAB_HD constexpr uint32_t tile_words(Code c) {
    return geometry(c).W;
}

HDLAB_HD constexpr uint32_t tile_steps(Code c) {
    const Geometry g = geometry(c);
    return g.V ? (256u / g.V) : 0u;
}

HDLAB_HD constexpr void ring_word_counts(Geometry g, uint32_t n_steps,
                                         uint32_t& wc, uint32_t& wf) {
    wc = (n_steps * g.kS_c + 31u) / 32u;
    if (g.f_bits == 0u)      wf = 0u;
    else if (g.f_bits == 1u) wf = (n_steps + 7u) / 8u;
    else if (g.f_bits == 2u) wf = n_steps / 4u;
    else if (g.f_bits == 3u) wf = (3u * n_steps + 7u) / 8u;
    else                     wf = n_steps / 2u;
}

HDLAB_HD constexpr uint32_t packedrow_words(Code c, uint32_t d) {
    if (!is_trellis_code(c) || d == 0u || (d % 32u) != 0u) return 0u;
    const Geometry g = geometry(c);
    if (g.V == 16u && (d % 64u) != 0u) return 0u;
    uint32_t total = (d / 256u) * g.W;
    const uint32_t rem = d % 256u;
    if (rem) {
        const uint32_t n_steps = rem / g.V;
        if ((n_steps % 4u) != 0u || n_steps * g.kS_c < g.L) return 0u;
        uint32_t wc = 0u, wf = 0u;
        ring_word_counts(g, n_steps, wc, wf);
        total += wc + wf;
    }
    return total;
}

inline bool is_legacy_v1_code(std::string_view name) {
    return name == "t2" || name == "t2p5" || name == "t3" || name == "t3p5" ||
           name == "t4" || name == "t5" || name == "t6";
}

inline Code parse_code(std::string_view name) {
    if (name == "fq0p5")  return Code::fq0p5;
    if (name == "fq0p75") return Code::fq0p75;
    if (name == "fq1")    return Code::fq1;
    if (name == "fq1p25") return Code::fq1p25;
    if (name == "fq1p5")  return Code::fq1p5;
    if (name == "fq1p75") return Code::fq1p75;
    if (name == "fq2")    return Code::fq2;
    if (name == "fq2p5")  return Code::fq2p5;
    if (name == "fq3")    return Code::fq3;
    if (name == "fq3p5")  return Code::fq3p5;
    if (name == "fq4")    return Code::fq4;
    if (name == "fq4p5")  return Code::fq4p5;
    if (name == "fq5")    return Code::fq5;
    if (name == "fq5p5")  return Code::fq5p5;
    if (name == "fq6")    return Code::fq6;
    return Code::invalid;
}

inline constexpr std::string_view code_name(Code c) {
    switch (c) {
    case Code::fq0p5:  return "fq0p5";
    case Code::fq0p75: return "fq0p75";
    case Code::fq1:    return "fq1";
    case Code::fq1p25: return "fq1p25";
    case Code::fq1p5:  return "fq1p5";
    case Code::fq1p75: return "fq1p75";
    case Code::fq2:    return "fq2";
    case Code::fq2p5:  return "fq2p5";
    case Code::fq3:    return "fq3";
    case Code::fq3p5:  return "fq3p5";
    case Code::fq4:    return "fq4";
    case Code::fq4p5:  return "fq4p5";
    case Code::fq5:    return "fq5";
    case Code::fq5p5:  return "fq5p5";
    case Code::fq6:    return "fq6";
    case Code::plain8: return "plain8";
    default:           return "invalid";
    }
}

HDLAB_HD constexpr uint32_t K0(uint32_t phase) {
    return phase == 0u ? 0xA4B0A0D3u :
           phase == 1u ? 0x56A38BFBu :
           phase == 2u ? 0x67BC822Du : 0xED744423u;
}
HDLAB_HD constexpr uint32_t K1(uint32_t phase) {
    return phase == 0u ? 0xCA260199u :
           phase == 1u ? 0xE0A3BAE7u :
           phase == 2u ? 0x30541CA5u : 0x6764AA37u;
}

} // namespace hdlab::fitq20
