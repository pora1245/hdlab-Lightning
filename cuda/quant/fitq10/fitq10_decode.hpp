#pragma once

#include "hdlab/quant_ops.hpp"
#include "quant/fitq10/fitq10_codes.hpp"
#include <array>

namespace hdlab::fitq10 {

enum class Mode { Strict, Fast };
HDLAB_HD constexpr bool use_u4v(Code c, Mode mode, uint32_t rows) {
    return mode == Mode::Fast && rows && rows <= 4 && (c == Code::t3p5 || c == Code::t4);
}
HDLAB_HD constexpr uint32_t tile_words(Code c) {
    return c == Code::plain8 ? 64 : geometry(c).words;
}

// Coordinates are 128-row block, 64-column block, 16-byte packet and
// lane = 4 * file tile row + file tile column (both local to the block).
struct Sm80Chunk128x64 {
    uint32_t rows{}, columns{};
    Code code{Code::invalid};

    HDLAB_HD constexpr uint32_t n_tiles() const { return ceil_div(rows, 128); }
    HDLAB_HD constexpr uint32_t k_tiles() const { return ceil_div(columns, 64); }
    HDLAB_HD constexpr uint32_t lanes(uint32_t n) const {
        const auto rest = rows - 128 * n;
        return rest >= 128 ? 32 : rest / 4;
    }
    HDLAB_HD constexpr uint64_t bytes() const {
        return uint64_t(rows) * k_tiles() * tile_words(code);
    }
    HDLAB_HD constexpr uint64_t offset(uint32_t n, uint32_t k, uint32_t packet = 0,
                                       uint32_t lane = 0) const {
        const uint64_t tiles = uint64_t(n) * 32 * k_tiles() + k * lanes(n);
        return tiles * tile_words(code) * 4 + (packet * lanes(n) + lane) * 16;
    }
};

using SignDigest = std::array<uint8_t, 32>;
SignDigest sign_digest(std::span<const uint8_t> bits);
struct SharedRhtGroupSpec {
    uint64_t source_ptr_id{};
    uint32_t K{}, rot_in{};
    SignDigest sign_in_digest{};
    uint32_t quant_rounding_policy{}, tp_reduction_domain{};
    bool operator==(const SharedRhtGroupSpec&) const = default;
};

// A single allocation in W. Scales are raw half bits, even for custom
// units (the scalar has already been folded into g).
struct Sm80Weight {
    Sm80Chunk128x64 layout;
    uint32_t rot_in{}, rot_out{};
    float g{};
    bool has_row_sum{};
    SignDigest sign_in_digest{};
    const uint8_t* data{};
    float clamp_limit = 0.0f; // Only used by fused gate/up projections.

    HDLAB_HD constexpr uint64_t in_offset() const { return layout.bytes() + 2ull * layout.rows; }
    HDLAB_HD constexpr uint64_t out_offset() const {
        return in_offset() + (rot_in > 1 ? 4 * ceil_div(layout.columns, 32) : 0);
    }
    HDLAB_HD constexpr uint64_t sum_offset() const {
        return out_offset() + (rot_out > 1 ? 4 * ceil_div(layout.rows, 32) : 0);
    }
    HDLAB_HD constexpr uint64_t bytes() const {
        return sum_offset() + (has_row_sum ? 4ull * layout.rows : 0);
    }
    HDLAB_HD float s_row(uint32_t r) const {
        return quant::from_fp16(quant::load16(data + layout.bytes() + 2ull * r));
    }
    HDLAB_HD int32_t row_sum(uint32_t r) const {
        return int32_t(quant::load32(data + sum_offset() + 4ull * r));
    }
    SharedRhtGroupSpec group(uint64_t source, uint32_t rounding, uint32_t domain) const {
        return {source, layout.columns, rot_in, sign_in_digest, rounding, domain};
    }
};

// Invert the lane interleave into a single canonical 16x16 tile. Inactive
// lanes in a compact final block are logical zero tiles with no storage.
bool unswizzle_tile(Sm80Chunk128x64 layout, std::span<const uint8_t> packed,
                    uint32_t tile_row, uint32_t tile_col, std::span<uint8_t> tile);
bool verify_sm80(const WeightView& source, std::span<const uint8_t> packed);
bool valid_sm80(const Sm80Chunk128x64& layout, uint32_t rot_in, uint32_t rot_out);
// Replay one integer dot on a prepared host matrix and a padded I8 row.
int32_t host_dot(const Sm80Weight& w, const int8_t* xq, uint32_t row, uint32_t rows,
                 Mode mode, uint32_t splits = 1);

namespace detail {
// Used by the bounded loader before each strip leaves host memory.
bool verify_chunk(const WeightView& source, Sm80Chunk128x64 layout, uint32_t n, uint32_t k,
                  const uint8_t* chunk);
int32_t weight_row_sum(const WeightView& source, uint32_t row);
void weight_row_sums_16(const WeightView& source, uint32_t tile_row, int32_t out[16]);
} // namespace detail

HDLAB_HD constexpr uint64_t row_words(Code c, uint32_t cols) {
    return ceil_div(uint64_t(cols) * geometry(c).kS, 128);
}

namespace detail {
using quant::load32;

// Read up to 32 MSB-first bits. Never read a word past the end of a part.
HDLAB_HD uint32_t slice(const uint8_t* p, uint32_t start, uint32_t len) {
    const uint8_t* word = p + 4 * (start / 32);
    const uint32_t s = start % 32;
    uint32_t x = load32(word) << s;
    if (s + len > 32) x |= load32(word + 4) >> (32 - s);
    return x >> (32 - len);
}
HDLAB_HD uint32_t window(const uint8_t* p, uint32_t bits, uint32_t end, uint32_t len) {
    if (end >= len) return slice(p, end - len, len);
    const uint32_t wrap = len - end;
    return (slice(p, bits - wrap, wrap) << end) | slice(p, 0, end);
}

// Each fine word carries four independent byte lanes. Three-bit groups
// use six contiguous slots and two slots spanning adjacent words.
HDLAB_HD uint32_t fine(const uint8_t* p, uint32_t t, uint32_t width) {
    if (width == 2) return (load32(p + 4 * (t / 4)) >> (2 * (t % 4))) & 0x03030303u;
    if (width == 4) return (load32(p + 4 * (t / 2)) >> (4 * (t % 2))) & 0x0f0f0f0fu;
    p += 12 * (t / 8);
    const uint32_t i = t % 8;
    if (i < 6) return (load32(p + 4 * (i / 2)) >> (3 * (i % 2))) & 0x07070707u;
    if (i == 6) return ((load32(p) >> 6) & 0x03030303u) | ((load32(p + 4) >> 4) & 0x04040404u);
    return ((load32(p + 4) >> 7) & 0x01010101u) | ((load32(p + 8) >> 5) & 0x06060606u);
}
} // namespace detail

// A file tile or one row piece. Earliest value is the least significant byte.
// Only the coarse symbols participate in a split code's tail-biting state.
HDLAB_HD uint32_t decode_four(Geometry g, const uint8_t* p, uint32_t steps, uint32_t t) {
    const uint32_t bits = steps * g.coarse_bits, phase = t % 4;
    const uint32_t state = detail::window(p, bits, (t + 1) * g.coarse_bits, g.L);
    if (!g.fine_bits) {
        const uint32_t r = state * K_T2(phase);
        return r + (r & syav_mask) * syav_mul;
    }
    constexpr uint32_t mask = 0x0f0f0f0fu;
    const uint32_t a = state * K_FITQ10_0(phase);
    uint32_t coarse = (a & mask) + ((a >> 4) & mask);
    if (g.nibbles == 3) coarse += (state * K_FITQ10_1(phase)) & mask;
    const auto* planes = p + 4 * ceil_div(bits, 32);
    return coarse * g.sc + detail::fine(planes, t, g.fine_bits) * g.delta;
}

HDLAB_HD bool valid_tail(Code code, const uint8_t* row, uint32_t cols) {
    if (code >= Code::invalid || !cols || cols % 32) return false;
    const auto g = geometry(code);
    const uint32_t bits = (cols % 256) / 4 * g.coarse_bits;
    if (!(bits % 32)) return true;
    const uint64_t i = uint64_t(cols / 256) * g.words + bits / 32;
    return !(quant::load32(row + 4 * i) & (0xffffffffu >> (bits % 32)));
}
HDLAB_HD float sign(const StorageView& s, uint32_t i) {
    const auto* p = static_cast<const uint8_t*>(s.data);
    return p && (p[i / 8] & (1u << (i % 8))) ? -1.f : 1.f;
}

// WeightView has no scalar unit field. Standard units use raw F16 scales.
// For a nonstandard unit the U8 scale buffer is [LE f32 unit, LE f16 rows].
HDLAB_HD float unit(const WeightView& w, Geometry g) {
    return quant::as_float(w.scales.dtype == Dtype::U8 ?
        quant::load32(static_cast<const uint8_t*>(w.scales.data)) : g.unit_bits);
}
HDLAB_HD float scale(const WeightView& w, uint32_t row) {
    const auto* p = static_cast<const uint8_t*>(w.scales.data);
    return quant::from_fp16(quant::load16(p + (w.scales.dtype == Dtype::U8 ? 4 : 0)
                                          + uint64_t(row) * w.scales.stride_bytes));
}

template<QuantFormatId F>
HDLAB_HD float rotated(const WeightView& w, uint32_t r, uint32_t c, Geometry g = {}) {
    const auto* p = static_cast<const uint8_t*>(w.data.data);
    const auto stride = w.data.stride_bytes;
    if constexpr (F == QuantFormatId::Plain8 || F == QuantFormatId::Int8Row) {
        return quant::mul(float(int(p[r * stride + c]) - 128), scale(w, r));
    } else {
        uint32_t q;
        if constexpr (F == QuantFormatId::FitqPacked) {
            p += (r / 16) * stride + uint64_t(c / 16) * g.words * 4;
            q = decode_four(g, p, 64, (r % 16) * 4 + (c % 16) / 4);
        } else {
            p += r * stride + uint64_t(c / 256) * g.words * 4;
            const uint32_t left = w.columns - (c / 256) * 256;
            q = decode_four(g, p, left < 256 ? left / 4 : 64, (c % 256) / 4);
        }
        const float centered = float((q >> (8 * (c % 4))) & 255) - g.centre;
        return quant::mul(quant::mul(centered, unit(w, g)), scale(w, r));
    }
}

// Host reference entry points. Rows of rotated matrices are in the stored basis.
bool decode_piece(Code code, std::span<const uint8_t> stream, std::span<uint8_t> q);
bool valid_view(const WeightView& w);
// Zero-copy slicing of a complete packed or plain matrix. Row partitions
// split N and column partitions split K. The parent owns all storage.
DispatchStatus matrix_shard(const WeightView& source, Shard axis, uint32_t rank,
                            uint32_t count, WeightView& result);
bool decode_row(const WeightView& w, uint32_t row, std::span<float> out);
bool decode_matrix(const WeightView& w, std::span<float> out);

} // namespace hdlab::fitq10
