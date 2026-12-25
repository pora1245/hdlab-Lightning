#pragma once
#include "quant/safetensors/safetensors.hpp"
#include <span>
#include "dsv41_config.hpp"

namespace hdlab::dsv41 {
// Concatenate N rows before tiling (one matrix, or gate followed by up).
struct Marlin {
    int n{}, k{};
    std::vector<uint8_t> weights, scales;
};
struct Projection {
    safetensors::TensorView weight, scale;
};
struct Slice {
    Vocab range{};
    bool columns{};
};
// Column slices need contiguous storage until repack completes.
void slice_mxfp8(Projection &, Slice, std::array<std::vector<uint8_t>, 2> &);
Marlin repack(std::span<const Projection> projections);
} // namespace hdlab::dsv41
