#pragma once

#include <cstdint>

namespace hdlab::fq4 {

constexpr uint32_t GROUP_SIZE = 256;

struct WeightView {
    const uint8_t* packed{};  // [N, K/2] uint8, low nibble = even col, high nibble = odd col
    const uint16_t* scale{};  // [N, K/256] fp16
    const uint16_t* offset{}; // [N, K/256] fp16 fractional zero-point: w = (q + offset) * scale
    uint32_t N{};
    uint32_t K{};
    uint32_t group_size{GROUP_SIZE};

    bool valid() const {
        return packed && scale && offset && N > 0 && K > 0 &&
               group_size == GROUP_SIZE && (K % GROUP_SIZE) == 0;
    }
    uint32_t num_groups() const { return K / GROUP_SIZE; }
    uint64_t packed_bytes() const { return uint64_t(N) * (K / 2); }
    uint64_t meta_bytes() const { return uint64_t(N) * (K / GROUP_SIZE) * sizeof(uint16_t); }
    uint64_t total_bytes() const { return packed_bytes() + 2 * meta_bytes(); }
};

struct ActQ8View {
    int8_t* q{};       // [M, K] signed int8 in [-127, 127]
    float* scale{};    // [M] float32 (rounded from fp16(max(amax/127, 2^-24)))
    int32_t* gsum{};   // [M, K/256] exact int32 sum per 256-element group
    uint32_t M{};
    uint32_t K{};
};

} // namespace hdlab::fq4
