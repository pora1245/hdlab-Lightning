#pragma once

#include "quant/rht_kv/rht_kv.hpp"

#ifdef __CUDACC__
namespace hdlab::quant::rht_kv {

// One aligned group of 8, 16 or 32 lanes per vector. All lanes of a group
// participate with the same row. Each lane owns one contiguous 16-byte chunk
// in the cache and the corresponding 16 floats in the query or accumulator.
template<unsigned D>
struct Warp {
    static_assert(D == 128 || D == 256 || D == 512);
    static constexpr unsigned width = D / 16;
    float values[16];

    __device__ __forceinline__ static unsigned lane() { return cta_thread() % width; }

    __device__ __forceinline__ void rotate() { transform<false>(); }
    __device__ __forceinline__ void inverse() { transform<true>(); }

    template<unsigned Slots, bool Reciprocal = false>
    __device__ __forceinline__ bool store_rotated(Planes<D, Slots>& planes, unsigned t) const {
        auto* row = planes.row(t);
        if (!row) return false;
        // Unsigned magnitude ordering also propagates nonfinite inputs.
        uint32_t peak = 0;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const uint32_t a = bits(values[j]) & 0x7fffffffu;
            if (a > peak) peak = a;
        }
        const float amax = as_float(__reduce_max_sync(mask(), peak));
        if (!finite(amax)) return false;
        const float s = detail::vector_scale(amax);
        if (s == 0.f) return false;

        // One reciprocal per lane. Near half-integers the extra rounding
        // can change a code by one. Keep IEEE division at extreme scales.
        reinterpret_cast<uint4*>(row)[lane()] = Reciprocal && s >= 0x1p-120f && s < 0x1p120f
            ? pack<true>(__frcp_rn(s)) : pack<false>(s);
        if (lane() == 0) planes.scale[t] = s;
        return true;
    }

    struct Codes {
        uint4 q;
        float scale;

        // Return the factor to apply after FP32 accumulation. Only
        // extreme scales need saturation before the dot or weighted sum.
        __device__ __forceinline__ float unpack(Warp& v) const {
            const uint32_t words[] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                v.values[j] = float(int8_t(words[j / 4] >> (8 * (j % 4))));
            if (scale < 0x1p121f) return scale;
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                v.values[j] = detail::clamp_overflow(mul(v.values[j], scale));
            return 1.f;
        }
    };

    // Read-only attention cache. All lanes in a group read the same
    // scale address, avoiding a separate lane-zero load and shuffle.
    template<unsigned Slots>
    __device__ __forceinline__ static Codes load_codes(const Planes<D, Slots>& planes, unsigned t) {
        const auto* row = planes.row(t);
        if (!row) return {};
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(row) + lane());
        const float s = __ldg(planes.scale + t);
        return finite(s) && s > 0.f ? Codes{q, s} : Codes{};
    }

    // Keep this path in rotated space for both the dot product and weighted sum.
    template<unsigned Slots>
    __device__ __forceinline__ bool load_rotated(const Planes<D, Slots>& planes, unsigned t) {
        const auto* row = planes.row(t);
        if (!row) return false;
        const uint4 q = reinterpret_cast<const uint4*>(row)[lane()];
        const float s = __shfl_sync(mask(), lane() == 0 ? planes.scale[t] : 0.f, 0, width);
        if (!finite(s) || s <= 0.f) return false;
        const uint32_t words[] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            values[j] = mul(float(int8_t(words[j / 4] >> (8 * (j % 4)))), s);
        // Keep the normal decode loop to a signed conversion and multiply.
        if (s >= 0x1p121f) {
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) values[j] = detail::clamp_overflow(values[j]);
        }
        return true;
    }

private:
    template<bool Reciprocal>
    __device__ __forceinline__ uint4 pack(float factor) const {
        uint32_t words[4];
        #pragma unroll
        for (unsigned w = 0; w < 4; ++w) {
            uint32_t word = 0;
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const float x = values[4 * w + i];
                const int q = Reciprocal
                    ? max(-127, min(127, __float2int_rn(__fmul_rn(x, factor))))
                    : detail::quantize_one(x, factor);
                word |= uint32_t(uint8_t(q)) << (8 * i);
            }
            words[w] = word;
        }
        return make_uint4(words[0], words[1], words[2], words[3]);
    }

    __device__ __forceinline__ static unsigned mask() {
        return (0xffffffffu >> (32 - width)) << (lane_id(cta_thread()) & ~(width - 1));
    }

    template<bool Transpose>
    __device__ __forceinline__ void transform() {
        bool large = false;
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) large |= detail::needs_shift(values[j]);
        const bool shift = __any_sync(mask(), large);
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            if constexpr (!Transpose) values[j] = detail::signed_value(values[j], lane(), j);
            if (shift) values[j] = mul(values[j], 0x1p-9f);
        }

        // H_16 acts on the low four coordinate bits, all in this lane.
        #pragma unroll
        for (unsigned step = 1; step < 16; step *= 2) {
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                if (j & step) continue;
                const float a = values[j], b = values[j + step];
                values[j] = add(a, b);
                values[j + step] = add(a, -b);
            }
        }

        // H_width pairs the same register across lanes at stride 16 * step.
        #pragma unroll
        for (unsigned step = 1; step < width; step *= 2) {
            #pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                const float a = values[j];
                const float b = __shfl_xor_sync(mask(), a, step, width);
                values[j] = (lane() & step) ? add(b, -a) : add(a, b);
            }
        }
        const float norm = detail::normalization<D>() * (shift ? 512.f : 1.f);
        #pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            values[j] = mul(values[j], norm);
            if constexpr (Transpose) {
                if (shift) values[j] = detail::clamp_overflow(values[j]);
                values[j] = detail::signed_value(values[j], lane(), j);
            }
        }
    }
};

} // namespace hdlab::quant::rht_kv
#endif
