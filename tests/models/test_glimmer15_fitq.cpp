// CPU-only parity between the FITQ codec and the selector's resident row view.
#include "models/muse_glimmer15/glimmer15_dflash2.hpp"
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>

using namespace hdlab;

int main() {
    constexpr uint32_t rank = 256;
    // Both ends of the FP16 subnormal and normal ranges, plus non-power-of-two scales.
    constexpr std::array<uint16_t, 16> scales{
        0x0001, 0x0002, 0x03ff, 0x0400, 0x0401, 0x0800, 0x1537, 0x2000,
        0x3155, 0x3800, 0x3bff, 0x3c00, 0x3c01, 0x4000, 0x7bfe, 0x7bff};
    std::array<uint8_t, scales.size() * rank> codes{};
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = uint8_t(i + i / rank);

    fitq10::Tensor tensor;
    tensor.format = QuantFormatId::Plain8;
    tensor.shape = {scales.size(), rank};
    auto& w = tensor.weight.emplace();
    w.format = tensor.format;
    w.rows = scales.size();
    w.columns = rank;
    w.data = {codes.data(), codes.size(), rank, 1, Dtype::U8};
    w.scales = {scales.data(), sizeof(scales), 2, 2, Dtype::F16};

    std::vector<uint8_t> resident(fitq10::row8_size(w.rows, rank));
    auto write = [&](uint64_t offset, fitq10::Bytes bytes) {
        if (offset + bytes.size() > resident.size()) std::abort();
        std::memcpy(resident.data() + offset, bytes.data(), bytes.size());
    };
    fitq10::stage_rows8(tensor, 0, {reinterpret_cast<const uint8_t*>(scales.data()), sizeof(scales)}, write);
    // A large StreamRaw tensor can arrive in multiple chunks.
    constexpr size_t split = rank + 1;
    fitq10::stage_rows8(tensor, sizeof(scales), fitq10::Bytes(codes).first(split), write);
    fitq10::stage_rows8(tensor, sizeof(scales) + split, fitq10::Bytes(codes).subspan(split), write);

    const glimmer15::SelectorRows8 book{reinterpret_cast<const int8_t*>(resident.data()),
                                        reinterpret_cast<const float*>(resident.data() + codes.size())};
    for (uint32_t r = 0; r < w.rows; ++r) {
        std::array<float, rank> reference{};
        if (!fitq10::decode_row(w, r, reference)) return 1;
        for (uint32_t c = 0; c < rank; ++c) {
            if (std::bit_cast<uint32_t>(book.at(r, rank, c)) != std::bit_cast<uint32_t>(reference[c])) {
                std::fprintf(stderr, "selector decode mismatch at row %u column %u\n", r, c);
                return 1;
            }
        }
    }
    std::printf("plain8 selector parity passed for %zu elements\n", codes.size());
}
