#pragma once
#include "quant/common/epilogues.hpp"
#include "quant/common/views.hpp"
#include "quant/fp8/weights.hpp"
#if HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_decode.hpp"
#endif
#if HDLAB_ENABLE_GGUF_CODECS
#include "quant/gguf/gguf_codecs.hpp"
#endif

namespace hdlab::quant::detail {
using F = QuantFormatId;
using Status = DispatchStatus;

template<F Format>
constexpr bool enabled = Format == F::Bf16 || Format == F::Exact || Format == F::Fp8E4M3
#if HDLAB_ENABLE_QUANT_FITQ10
    || Format == F::FitqPacked || Format == F::PackedRow || Format == F::Plain8 || Format == F::Int8Row
#endif
#if HDLAB_ENABLE_GGUF_CODECS
    || Format == F::GgufCompat
#endif
    ;

template<class E>
constexpr bool gated = std::is_same_v<E, SwiGLUEpilogue> || std::is_same_v<E, ClampedSwiGLUEpilogue>;

inline bool matrix(MatrixView m, bool output) {
    return (m.dtype == Dtype::F32 || m.dtype == Dtype::Bf16 || (!output && m.dtype == Dtype::F16))
        && valid_storage({m.data, m.bytes, m.stride_bytes, m.alignment, m.dtype},
                         m.rows, uint64_t(m.columns) * item_bytes(m.dtype));
}

inline Status validate(const WeightView& w) {
    if (!valid_rank(w)) return Status::Invalid;
    const auto dtype = w.data.dtype;
    const auto n = w.rows, k = w.columns;
    bool ok;
    switch (w.format) {
#if HDLAB_ENABLE_QUANT_FITQ10
    case F::FitqPacked: case F::PackedRow: case F::Int8Row: case F::Plain8:
        return fitq10::valid_view(w) ? Status::Ok : Status::Invalid;
#endif
    case F::Bf16: case F::Exact:
        if (w.format == F::Bf16 && dtype != Dtype::Bf16) return Status::Invalid;
        if (dtype != Dtype::Bf16 && dtype != Dtype::F16 && dtype != Dtype::F32 &&
            dtype != Dtype::Fp8E4M3 && dtype != Dtype::I8 && dtype != Dtype::U8 && dtype != Dtype::U32)
            return Status::Unsupported;
        ok = valid_storage(w.data, n, uint64_t(k) * item_bytes(dtype));
        break;
    case F::Fp8E4M3:
        ok = dtype == Dtype::Fp8E4M3 && valid_storage(w.data, n, k) &&
             (w.scales.dtype == Dtype::F16 || w.scales.dtype == Dtype::E8M0) &&
             valid_storage(w.scales, n, ceil_div(k, 64) * item_bytes(w.scales.dtype));
        break;
#if HDLAB_ENABLE_GGUF_CODECS
    case F::GgufCompat: {
        const auto type = gguf::Type(w.code);
        const auto len = gguf::elements(type);
        if (!gguf::block_bytes(type)) return Status::Unsupported;
        ok = dtype == Dtype::U8 && k % len == 0 &&
             valid_storage(w.data, n, uint64_t(k / len) * gguf::block_bytes(type));
        break;
    }
#endif
    default: return Status::Unsupported;
    }
    return ok && w.input_rotation == 1 && w.output_rotation == 1 &&
           !w.input_signs.data && !w.output_signs.data ? Status::Ok : Status::Invalid;
}

template<F Format, uint32_t Code>
HDLAB_HD float weight_at(const WeightView& w, uint32_t r, uint32_t c) {
#if HDLAB_ENABLE_QUANT_FITQ10
    if constexpr (Format == F::Plain8 || Format == F::Int8Row)
        return fitq10::rotated<Format>(w, r, c);
#endif
    const uint8_t* row = static_cast<const uint8_t*>(w.data.data) + r * w.data.stride_bytes;
#if HDLAB_ENABLE_GGUF_CODECS
    if constexpr (Format == F::GgufCompat) return gguf::value<gguf::Type(Code)>(row, c);
#endif
    if constexpr (Format == F::Fp8E4M3) {
        const auto* p = static_cast<const uint8_t*>(w.scales.data) + r * w.scales.stride_bytes;
        const float s = w.scales.dtype == Dtype::F16 ? from_fp16(load16(p + (c / 64) * 2))
                                                      : fp8_weights::scale(p[c / 64]);
        return mul(fp8_weights::decode(row[c]), s);
    }
    if constexpr (Format == F::Exact) {
        if (w.data.dtype == Dtype::Fp8E4M3) return fp8_weights::decode(row[c]);
        if (w.data.dtype == Dtype::I8) return float(int8_t(row[c]));
        if (w.data.dtype == Dtype::U8) return float(row[c]);
        if (w.data.dtype == Dtype::U32) return float(load32(row + uint64_t(c) * 4));
    }
    return read_float(row + uint64_t(c) * item_bytes(w.data.dtype), w.data.dtype);
}

// Every four decoded bytes feed the accumulator immediately. No dense
// intermediate weight plane or quantization of the floating point activation.
template<F Format, uint32_t Code>
HDLAB_HD float dot(const WeightView& w, uint32_t r, uint32_t first, const float* x,
                   uint32_t len, float sum) {
#if HDLAB_ENABLE_QUANT_FITQ10
    if constexpr (Format == F::FitqPacked || Format == F::PackedRow) {
        constexpr auto g = fitq10::geometry(fitq10::Code(Code));
        const auto* data = static_cast<const uint8_t*>(w.data.data);
        const float s = fitq10::scale(w, r), u = fitq10::unit(w, g);
        for (uint32_t i = 0; i < len; i += 4) {
            const uint32_t c = first + i;
            uint32_t q;
            if constexpr (Format == F::FitqPacked) {
                const auto* tile = data + r / 16 * w.data.stride_bytes + uint64_t(c / 16) * g.words * 4;
                q = fitq10::decode_four(g, tile, 64, (r % 16) * 4 + (c % 16) / 4);
            } else {
                const auto* piece = data + r * w.data.stride_bytes + uint64_t(c / 256) * g.words * 4;
                const auto left = w.columns - (c / 256) * 256;
                q = fitq10::decode_four(g, piece, left < 256 ? left / 4 : 64, (c % 256) / 4);
            }
            for (uint32_t j = 0; j < 4; ++j) {
                const float d = float((q >> (j * 8)) & 255) - g.centre;
                sum = add(sum, mul(mul(mul(d, u), s), x[i + j]));
            }
        }
    } else
#endif
    {
        for (uint32_t i = 0; i < len; ++i)
            sum = add(sum, mul(weight_at<Format, Code>(w, r, first + i), x[i]));
    }
    return sum;
}

#ifdef __CUDACC__
#define HDLAB_PROJECT __device__ __forceinline__
HDLAB_PROJECT void barrier() { __syncthreads(); }
#else
#define HDLAB_PROJECT inline
inline void barrier() {}
#endif

constexpr uint32_t chunk = 4096, max_rows = 1024;
struct Tile {
    float x[chunk], acc[max_rows], gate[max_rows];
};

HDLAB_PROJECT void transform(float* x, uint32_t size, uint32_t block, uint32_t tid, uint32_t threads) {
    for (uint32_t delta = 1; delta < block; delta *= 2) {
        for (uint32_t j = tid; j < size / 2; j += threads) {
            const auto i = (j / delta) * 2 * delta + j % delta;
            const float a = x[i], b = x[i + delta];
            x[i] = add(a, b);
            x[i + delta] = add(a, -b);
        }
        barrier();
    }
}

HDLAB_HD float direction(const StorageView& s, uint32_t i) {
    const auto* p = static_cast<const uint8_t*>(s.data);
    return p && (p[i / 8] & (1u << (i % 8))) ? -1.f : 1.f;
}

struct Job {
    WeightView weight;
    Route route;
    uint32_t index;
};

template<F Format, uint32_t Code, class E>
HDLAB_PROJECT void project(MatrixView input, const WeightView& w, MatrixView output,
                           Route route, uint32_t out_index, E epi, Tile& tile,
                           uint32_t first_row, uint32_t count, uint32_t tid, uint32_t threads) {
    bool pair = false;
    if constexpr (gated<E>) pair = !epi.up.data;
    for (uint32_t pass = 0; pass < (pair ? 2u : 1u); ++pass) {
        const uint32_t row = first_row + pass * output.columns;
        for (uint32_t i = tid; i < count; i += threads) tile.acc[i] = 0;
        for (uint64_t start = 0; start < w.columns; start += chunk) {
            const uint32_t len = w.columns - start < chunk ? w.columns - start : chunk;
            for (uint32_t i = tid; i < len; i += threads)
                tile.x[i] = mul(input_at(input, route.row, start + i), direction(w.input_signs, start + i));
            barrier();
            transform(tile.x, len, w.input_rotation, tid, threads);
            if (w.input_rotation > 1) {
                for (uint32_t i = tid; i < len; i += threads)
                    tile.x[i] /= ::sqrtf(float(w.input_rotation));
                barrier();
            }
            for (uint32_t i = tid; i < count; i += threads)
                tile.acc[i] = dot<Format, Code>(w, row + i, start, tile.x, len, tile.acc[i]);
            barrier();
        }
        transform(tile.acc, count, w.output_rotation, tid, threads);
        for (uint32_t i = tid; i < count; i += threads) {
            const uint32_t c = first_row + i;
            float y = mul(tile.acc[i], direction(w.output_signs, row + i)) / ::sqrtf(float(w.output_rotation));
            if constexpr (gated<E>) {
                if (pair && !pass) { tile.gate[i] = y; continue; }
                y = pair ? epi.combine(tile.gate[i], y) : epi(y, route.row, c);
            } else y = epi(y, route.row, c);
            write_output(output, out_index, c, mul(route.weight, y));
        }
        barrier();
    }
}
#undef HDLAB_PROJECT
} // namespace hdlab::quant::detail
