#pragma once

#include "quant/bf16/bf16.hpp"
#include <span>

namespace hdlab::gguf {

// GGML type IDs in a v3 tensor descriptor.
enum class Type : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, IQ4_NL = 20, Bf16 = 30 };

HDLAB_HD constexpr uint32_t elements(Type t) {
    return t == Type::Q4_K ? 256 : (t == Type::Q8_0 || t == Type::IQ4_NL ? 32 : 1);
}
HDLAB_HD constexpr uint32_t block_bytes(Type t) {
    switch (t) {
    case Type::Q4_K: return 144;
    case Type::Q8_0: return 34;
    case Type::IQ4_NL: return 18;
    case Type::F32: return 4;
    case Type::F16: case Type::Bf16: return 2;
    default: return 0;
    }
}

template<Type T>
HDLAB_HD float value(const uint8_t* row, uint32_t col) {
    using namespace quant;
    const uint8_t* p = row + uint64_t(col / elements(T)) * block_bytes(T);
    const uint32_t i = col % elements(T);
    if constexpr (T == Type::F32) return as_float(load32(p));
    if constexpr (T == Type::Bf16) return from_bf16(load16(p));
    const float d = from_fp16(load16(p));
    if constexpr (T == Type::Q8_0) {
        return mul(d, float(int8_t(p[2 + i])));
    } else if constexpr (T == Type::IQ4_NL) {
        const uint32_t q = (p[2 + i % 16] >> (4 * (i / 16))) & 15;
        // Four words of signed bytes keep the lookup in registers.
        const uint32_t word = q < 4 ? 0xbfad9881u : q < 8 ? 0xf6eaddcfu :
                              q < 12 ? 0x26190d01u : 0x71594535u;
        return mul(d, float(int8_t(word >> ((q % 4) * 8))));
    } else if constexpr (T == Type::Q4_K) {
        const auto* s = p + 4;
        const uint32_t g = i / 32, j = g % 4;
        const int sc = g < 4 ? s[j] & 63 : (s[j + 8] & 15) | ((s[j] >> 6) << 4);
        const int mn = g < 4 ? s[j + 4] & 63 : (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
        const int q = (p[16 + (g / 2) * 32 + i % 32] >> (4 * (g % 2))) & 15;
        return mul(mul(d, sc), q) - mul(from_fp16(load16(p + 2)), mn);
    } else return d;
}
bool decode_row(Type type, std::span<const uint8_t> bytes, std::span<float> out);
} // namespace hdlab::gguf
