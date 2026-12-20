#pragma once

#include "quant/bf16/bf16.hpp"

namespace hdlab::quant::rht_kv {

// Part of the KV layout identity. Version 1 uses the first D bits of the
// same 512-bit sequence. Bit lane of word j negates coordinate 16*lane+j.
inline constexpr unsigned sign_mask_version = 1;

namespace detail {
HDLAB_HD constexpr uint32_t sign_word(unsigned j) {
    constexpr uint32_t words[] = {
        0x10ce55b3u, 0xda6395bbu, 0x25cfd28eu, 0x8d14cecau,
        0xb960fd22u, 0x580eb395u, 0xf7d76443u, 0x043cd355u,
        0x36fdb1adu, 0x2fc69024u, 0x5f4dda6bu, 0xf2440ccau,
        0xc8342ac1u, 0x4307c563u, 0x0909ddb4u, 0xf53b7747u
    };
    return words[j];
}

HDLAB_HD float signed_value(float x, unsigned lane, unsigned j) {
    return as_float(bits(x) ^ ((sign_word(j) >> lane) << 31));
}

template<unsigned D>
HDLAB_HD constexpr float normalization() {
    static_assert(D == 128 || D == 256 || D == 512);
    return D == 128 ? 0x1.6a09e6p-4f : D == 256 ? 0x1p-4f : 0x1.6a09e6p-5f;
}

HDLAB_HD float divide(float x, float y) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(x, y);
#else
    return x / y;
#endif
}

HDLAB_HD float vector_scale(float amax) {
    return amax > 0.f ? divide(amax, 127.f) : 1.f;
}

HDLAB_HD int8_t quantize_one(float x, float scale) {
    const float v = divide(x, scale);
    if (v >= 127.f) return 127;
    if (v <= -127.f) return -127;
#ifdef __CUDA_ARCH__
    return int8_t(__float2int_rn(v));
#else
    const int i = int(v);
    const float rest = v < 0.f ? i - v : v - i;
    const bool up = rest > .5f || (rest == .5f && (i & 1));
    return int8_t(i + (up ? (v < 0.f ? -1 : 1) : 0));
#endif
}

// The unnormalized butterfly can overflow even when the normalized result
// is finite. Only in that range, move nine exponent bits to the final factor.
HDLAB_HD bool needs_shift(float x) {
    return (bits(x) & 0x7fffffffu) >= bits(0x1p119f);
}

// At the last FP32 binade, rounding a scale up can put 127 * scale or
// the reconstructed coordinate just outside the finite range. Move +/-Inf
// one representable step toward zero on the decode path only.
HDLAB_HD float clamp_overflow(float x) {
    const uint32_t u = bits(x);
    return (u & 0x7fffffffu) == 0x7f800000u ? as_float(u - 1) : x;
}

template<unsigned D, bool Transpose>
inline void transform(float* x) {
    bool shift = false;
    for (unsigned i = 0; i < D; ++i) shift |= needs_shift(x[i]);
    for (unsigned i = 0; i < D; ++i) {
        if constexpr (!Transpose) x[i] = signed_value(x[i], i / 16, i % 16);
        if (shift) x[i] = mul(x[i], 0x1p-9f);
    }
    // Match Warp's FP32 addition order by applying H_16 at strides
    // 1, 2, 4, 8, then H_{D/16} across lanes at strides 16 through D/2.
    for (unsigned step = 1; step < D; step *= 2) {
        for (unsigned base = 0; base < D; base += 2 * step) {
            for (unsigned i = base; i < base + step; ++i) {
                const float a = x[i], b = x[i + step];
                x[i] = add(a, b);
                x[i + step] = add(a, -b);
            }
        }
    }
    const float norm = normalization<D>() * (shift ? 512.f : 1.f);
    for (unsigned i = 0; i < D; ++i) {
        x[i] = mul(x[i], norm);
        if constexpr (Transpose) {
            if (shift) x[i] = clamp_overflow(x[i]);
            x[i] = signed_value(x[i], i / 16, i % 16);
        }
    }
}
} // namespace detail

// In-place scalar reference. Rotate queries once after positional encoding,
// and apply the transpose once to the accumulated output before gating.
template<unsigned D> inline void rotate(float* x) { detail::transform<D, false>(x); }
template<unsigned D> inline void inverse(float* x) { detail::transform<D, true>(x); }

// Input is already rotated. Reject unrepresentable scales before writing.
template<unsigned D>
inline bool quantize(const float* y, int8_t* q, float& scale) {
    static_assert(D == 128 || D == 256 || D == 512);
    float amax = 0.f;
    for (unsigned i = 0; i < D; ++i) {
        if (!finite(y[i])) return false;
        const float a = as_float(bits(y[i]) & 0x7fffffffu);
        if (a > amax) amax = a;
    }
    const float s = detail::vector_scale(amax);
    if (s == 0.f) return false;
    for (unsigned i = 0; i < D; ++i) q[i] = detail::quantize_one(y[i], s);
    scale = s;
    return true;
}

// Two contiguous planes per head and per K or V. Never interleave a scale
// with a code row. D is a multiple of 16, so every row is vector aligned.
template<unsigned D, unsigned Slots>
struct alignas(16) Planes {
    static_assert(D == 128 || D == 256 || D == 512);
    static_assert(Slots > 0);
    static constexpr unsigned slots = Slots;
    int8_t data[Slots][D];
    float scale[Slots];

    HDLAB_HD int8_t* row(unsigned t) { return t < Slots ? data[t] : nullptr; }
    HDLAB_HD const int8_t* row(unsigned t) const { return t < Slots ? data[t] : nullptr; }

    bool store(unsigned t, const float* x) {
        if (t >= Slots) return false;
        float y[D];
        for (unsigned i = 0; i < D; ++i) y[i] = x[i];
        rotate<D>(y);
        return quantize<D>(y, data[t], scale[t]);
    }

    bool load_rotated(unsigned t, float* y) const {
        if (t >= Slots || !finite(scale[t]) || scale[t] <= 0.f) return false;
        for (unsigned i = 0; i < D; ++i)
            y[i] = detail::clamp_overflow(mul(float(data[t][i]), scale[t]));
        return true;
    }
};

template<unsigned D> using Page = Planes<D, page_tokens>;

// Window includes the pinned prefix. Slack extends the circular part only.
// Keep the cursor in absolute positions, rewinding it on rejection. At most
// Slack speculative writes can be outstanding beyond the committed cursor.
template<unsigned D, unsigned Window, unsigned Sink = 0, unsigned Slack = 16>
struct Ring : Planes<D, Window + Slack> {
    static_assert(Sink < Window && Window <= UINT32_MAX - Slack);
    HDLAB_HD static constexpr unsigned slot(uint64_t position) {
        return position < Sink ? unsigned(position)
                               : Sink + (position - Sink) % (Window - Sink + Slack);
    }
};

} // namespace hdlab::quant::rht_kv
