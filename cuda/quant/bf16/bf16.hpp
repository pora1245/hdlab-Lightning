#pragma once

#include "core/sm80_common.hpp"
#include <bit>

namespace hdlab::quant {

HDLAB_HD uint32_t bits(float x) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    return std::bit_cast<uint32_t>(x);
#endif
}
HDLAB_HD float as_float(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}
HDLAB_HD bool finite(float x) { return (bits(x) & 0x7fffffff) < 0x7f800000; }
HDLAB_HD uint16_t load16(const uint8_t* p) { return p[0] | (uint16_t(p[1]) << 8); }
HDLAB_HD uint32_t load32(const uint8_t* p) {
    return load16(p) | (uint32_t(load16(p + 2)) << 16);
}
HDLAB_HD void store16(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}
HDLAB_HD float from_bf16(uint16_t b) { return as_float(uint32_t(b) << 16); }
HDLAB_HD uint16_t to_bf16(float x) {
    const uint32_t u = bits(x);
    if ((u & 0x7fffffff) > 0x7f800000) return uint16_t((u >> 16) | 64);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
HDLAB_HD float from_fp16(uint16_t h) {
    const uint32_t exp = (h >> 10) & 31, mant = h & 1023;
    if (!exp) return float(mant) * (h & 0x8000 ? -0x1p-24f : 0x1p-24f);
    return as_float((uint32_t(h & 0x8000) << 16) |
                    ((exp == 31 ? 255 : exp + 112) << 23) | (mant << 13));
}
HDLAB_HD float mul(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
HDLAB_HD float add(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

} // namespace hdlab::quant
