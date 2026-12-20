#include "quant/gguf/gguf_codecs.hpp"

namespace hdlab::gguf {
bool decode_row(Type type, std::span<const uint8_t> bytes, std::span<float> out) {
    if (out.empty() || out.size() > UINT32_MAX || out.size() % elements(type) ||
        bytes.size() != out.size() / elements(type) * block_bytes(type)) return false;
    auto decode = [&]<Type T>() {
        for (uint32_t i = 0; i < out.size(); ++i) out[i] = value<T>(bytes.data(), i);
        return true;
    };
    switch (type) {
    case Type::IQ4_NL: return decode.operator()<Type::IQ4_NL>();
    case Type::Q4_K: return decode.operator()<Type::Q4_K>();
    case Type::Q8_0: return decode.operator()<Type::Q8_0>();
    case Type::F32: return decode.operator()<Type::F32>();
    case Type::F16: return decode.operator()<Type::F16>();
    case Type::Bf16: return decode.operator()<Type::Bf16>();
    default: return false;
    }
}
} // namespace hdlab::gguf
