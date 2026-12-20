#pragma once

#include "quant/bf16/bf16.hpp"

// Exact and block-scaled matrix projections can read FP8 weights independently
// of the KV format. The host KV comparison codec shares these two conversions.
namespace hdlab::quant::fp8_weights {

HDLAB_HD float decode(uint8_t b) {
    const uint32_t a = b & 127;
    if (a == 127) return as_float(0x7fc00000);
    const float v = a < 8 ? a * 0x1p-9f : as_float((a + (120 << 3)) << 20);
    return b & 128 ? -v : v;
}

HDLAB_HD float scale(uint8_t e) {
    if (e == 255) return as_float(0x7fc00000);
    return e ? as_float(uint32_t(e) << 23) : 0x1p-127f;
}

} // namespace hdlab::quant::fp8_weights
