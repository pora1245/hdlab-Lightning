#pragma once

#if defined(HDLAB_ENABLE_QUANT_GGUF) && HDLAB_ENABLE_QUANT_GGUF
#include "quant/gguf/gguf_codecs.hpp"
#include <map>
#include <string>
#include <vector>

namespace hdlab::gguf {
struct Tensor {
    Type type{};
    std::vector<uint64_t> dimensions; // Fastest axis first.
    uint64_t offset{};
    std::span<const uint8_t> data;
};
struct Header {
    uint32_t alignment{32};
    uint64_t data_offset{};
    std::map<std::string, Tensor> tensors;
};
// Tensor spans borrow the validated input.
Header read_v3(std::span<const uint8_t> file);
} // namespace hdlab::gguf
#endif
