#pragma once

// Keep the comparison codec on the host. Even an opt-in build must never
// instantiate these KV helpers for sm_80.
#if !defined(__CUDA_ARCH__) || \
    (defined(HDLAB_ENABLE_HW_FP8_KV) && HDLAB_ENABLE_HW_FP8_KV && __CUDA_ARCH__ >= 890)
#include "hdlab/model_descriptor.hpp"
#include "quant/fp8/weights.hpp"
#include <span>

namespace hdlab::quant {

// E4M3FN. The spacing at 2^14 is exactly 2^-9, the subnormal quantum.
HDLAB_HD uint8_t to_e4m3fn(float x) {
    const uint32_t a = bits(x) & 0x7fffffff;
    const uint32_t sign = (bits(x) >> 24) & 128;
    if (a > 0x7f800000) return 127;
    if (a >= bits(448.f)) return uint8_t(sign | 126);
    if (a < bits(0x1p-6f)) {
        const uint32_t m = bits(add(as_float(a), 0x1p14f)) - bits(0x1p14f);
        return m ? uint8_t(sign | m) : 0;
    }
    const uint32_t rounded = (a + 0x7ffff + ((a >> 20) & 1)) >> 20;
    return uint8_t(sign | (rounded - (120 << 3)));
}
HDLAB_HD float from_e4m3fn(uint8_t b) {
    return fp8_weights::decode(b);
}

HDLAB_HD bool fp16_scale(float amax, uint16_t& out) {
    if (!finite(amax) || amax < 0 || amax > 448.f * 65504.f) return false;
    if (amax == 0) { out = 0x3c00; return true; }
    if (amax <= 448.f * 0x1p-14f) { out = 0x400; return true; }
    // Truncate then check coverage against the original amax. Multiplying
    // a binary16 number by 448 is exact in binary32.
    out = uint16_t((bits(amax / 448.f) >> 13) - (112 << 10));
    if (from_fp16(out) * 448.f < amax) ++out;
    return out < 0x7c00;
}
HDLAB_HD float from_ue8m0(uint8_t e) {
    return fp8_weights::scale(e);
}
HDLAB_HD bool ue8m0_scale(float amax, uint8_t& out) {
    if (!finite(amax) || amax < 0) return false;
    if (amax == 0) { out = 127; return true; }
    if (amax <= 224.f * 0x1p-127f) return false;
    // Compare significands instead of dividing into the subnormal range.
    const uint32_t u = bits(amax);
    const int e = int(u >> 23) - 8 + ((u & 0x7fffff) > 0x600000);
    if (e < 0 || e >= 255) return false;
    out = uint8_t(e);
    return true;
}

// One group, shared by CPU and device callers. A group never spans tokens.
template<bool PowerOfTwo>
HDLAB_HD bool pack_group(const float* x, uint32_t n, uint8_t* q, uint8_t* scale) {
    if (!n || n > 64) return false;
    float amax = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!finite(x[i])) return false;
        const float a = as_float(bits(x[i]) & 0x7fffffff);
        if (a > amax) amax = a;
    }
    float s;
    if constexpr (PowerOfTwo) {
        if (!ue8m0_scale(amax, *scale)) return false;
        s = from_ue8m0(*scale);
    } else {
        uint16_t h;
        if (!fp16_scale(amax, h)) return false;
        store16(scale, h);
        s = from_fp16(h);
    }
    for (uint32_t i = 0; i < n; ++i) q[i] = to_e4m3fn(x[i] / s);
    return true;
}

template<bool PowerOfTwo>
HDLAB_HD bool unpack_group(const uint8_t* q, uint32_t n, const uint8_t* scale, float* x) {
    if (!n || n > 64) return false;
    const float s = PowerOfTwo ? from_ue8m0(*scale) : from_fp16(load16(scale));
    if (!finite(s) || s <= 0 || (!PowerOfTwo && s < 0x1p-14f)) return false;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = mul(from_e4m3fn(q[i]), s);
        if (!finite(x[i])) return false;
    }
    return true;
}

// Pointer overloads are also usable inside CUDA append/gather kernels.
// Callers own the indicated extents. Span overloads check host extents.
template<bool PowerOfTwo>
HDLAB_HD bool pack_plane(const float* x, uint32_t n, uint8_t* dst) {
    for (uint64_t i = 0; i < n; i += 64)
        if (!pack_group<PowerOfTwo>(x + i, n - i < 64 ? n - i : 64, dst + i,
                                    dst + n + (i / 64) * (PowerOfTwo ? 1 : 2))) return false;
    return true;
}
template<bool PowerOfTwo>
HDLAB_HD bool unpack_plane(const uint8_t* src, uint32_t n, float* x) {
    for (uint64_t i = 0; i < n; i += 64)
        if (!unpack_group<PowerOfTwo>(src + i, n - i < 64 ? n - i : 64,
                                      src + n + (i / 64) * (PowerOfTwo ? 1 : 2), x + i)) return false;
    return true;
}

// One K or V vector. The contiguous scale plane follows the code plane.
struct QsaFp8 {
    static constexpr uint32_t tokens_per_page = 64;
    HDLAB_HD static constexpr uint64_t vector_bytes(uint32_t n) { return n + 2 * ceil_div(n, 64); }
    HDLAB_HD static bool pack(const float* x, uint32_t n, uint8_t* dst) {
        return n && pack_plane<false>(x, n, dst);
    }
    HDLAB_HD static bool unpack(const uint8_t* src, uint32_t n, float* x) {
        return n && unpack_plane<false>(src, n, x);
    }
    static bool pack(std::span<const float> x, std::span<uint8_t> dst) {
        return x.size() <= UINT32_MAX && dst.size() == vector_bytes(x.size()) &&
               pack(x.data(), x.size(), dst.data());
    }
    static bool unpack(std::span<const uint8_t> src, std::span<float> x) {
        return x.size() <= UINT32_MAX && src.size() == vector_bytes(x.size()) &&
               unpack(src.data(), x.size(), x.data());
    }
};

HDLAB_HD bool pack_mla_vector(MlaFp8Split split, const float* x, uint8_t* dst) {
    const auto n = split.nope_dim;
    if (n > 512 || split.rope_dim != 512 - n || !pack_plane<true>(x, n, dst)) return false;
    auto* scales = dst + n;
    for (uint32_t i = ceil_div(n, 64); n && i < 8; ++i) scales[i] = 0;
    auto* tail = scales + (n ? 8 : 0);
    for (uint32_t i = 0; i < split.rope_dim; ++i) {
        const uint16_t h = to_bf16(x[n + i]);
        if (!finite(from_bf16(h))) return false;
        store16(tail + 2 * i, h);
    }
    return true;
}
HDLAB_HD bool unpack_mla_vector(MlaFp8Split split, const uint8_t* src, float* x) {
    const auto n = split.nope_dim;
    if (n > 512 || split.rope_dim != 512 - n || !unpack_plane<true>(src, n, x)) return false;
    const auto* scales = src + n;
    for (uint32_t i = ceil_div(n, 64); n && i < 8; ++i) if (scales[i]) return false;
    const auto* tail = scales + (n ? 8 : 0);
    for (uint32_t i = 0; i < split.rope_dim; ++i) {
        x[n + i] = from_bf16(load16(tail + 2 * i));
        if (!finite(x[n + i])) return false;
    }
    return true;
}
inline bool pack_mla(MlaFp8Split split, std::span<const float> x, std::span<uint8_t> dst) {
    return split.valid() && x.size() == 512 && dst.size() == split.vector_bytes() &&
           pack_mla_vector(split, x.data(), dst.data());
}
inline bool unpack_mla(MlaFp8Split split, std::span<const uint8_t> src, std::span<float> x) {
    return split.valid() && x.size() == 512 && src.size() == split.vector_bytes() &&
           unpack_mla_vector(split, src.data(), x.data());
}

} // namespace hdlab::quant
#endif
