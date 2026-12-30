// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_codes.hpp"
#include <cstdint>
#include <span>

namespace hdlab::fitq20 {

namespace detail {

HDLAB_HD uint32_t load_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

HDLAB_HD uint16_t load_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

// Extract len MSB-first bits (1 <= len <= 32) starting at bit offset pos
// from little-endian uint32 word array w.
HDLAB_HD uint32_t slice_msb(const uint32_t* w, uint32_t pos, uint32_t len) {
    const uint32_t idx = pos >> 5;
    const uint32_t off = pos & 31u;
    uint32_t v = w[idx] << off;
    if (off + len > 32u) v |= w[idx + 1u] >> (32u - off);
    return v >> (32u - len);
}

// Circular L-bit window ending at end_bit (1 <= L <= 32, B >= L) in w.
HDLAB_HD uint32_t circular_window(const uint32_t* w, uint32_t B,
                                         uint32_t end_bit, uint32_t L) {
    if (end_bit >= L) return slice_msb(w, end_bit - L, L);
    const uint32_t wrap = L - end_bit;
    return (slice_msb(w, B - wrap, wrap) << end_bit) | slice_msb(w, 0u, end_bit);
}

// Unpack 4-byte planar fine word for step t (V == 4).
HDLAB_HD uint32_t fine_word(const uint32_t* pw, uint32_t t, uint32_t f_bits) {
    if (f_bits == 0u) return 0u;
    if (f_bits == 1u) return (pw[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (f_bits == 2u) return (pw[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (f_bits == 4u) return (pw[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    // f_bits == 3: 8 steps in 3 words (or 4 steps in 2 words at half-group tail).
    const uint32_t g = t >> 3;
    const uint32_t i = t & 7u;
    const uint32_t* gp = pw + 3u * g;
    if (i < 6u) return (gp[i >> 1] >> (3u * (i & 1u))) & 0x07070707u;
    if (i == 6u) return ((gp[0] >> 6) & 0x03030303u) | ((gp[1] >> 4) & 0x04040404u);
    return ((gp[1] >> 7) & 0x01010101u) | ((gp[2] >> 5) & 0x06060606u);
}

// Each byte holds at most 3*15. The masks prevent inter-byte carries
// and expose three independent operands for IADD3 after the two products.
HDLAB_HD uint32_t q3_nibble_sum(uint32_t a, uint32_t b) {
    constexpr uint32_t mask = 0x0f0f0f0fu;
    return (a & mask) + ((a >> 4) & mask) + (b & mask);
}

// Evaluate coarse 4-byte packed word for quad q (0 .. V/4 - 1) at phase ph.
HDLAB_HD uint32_t eval_coarse_quad(ModeId mode, uint32_t state, uint32_t ph, uint32_t q) {
    const uint32_t A = state * K0(ph);
    switch (mode) {
    case ModeId::V16_LIN:
        return (A >> (2u * q)) & 0x03030303u;
    case ModeId::V16_TERN: {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2u * q)) & 0x03030303u;
    }
    case ModeId::U4_V8:
        return (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    case ModeId::Q2: {
        const uint32_t X = (q == 0u) ? A : (state * K1(ph));
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    }
    case ModeId::Q3: {
        const uint32_t Bw = state * K1(ph);
        return q3_nibble_sum(A, Bw);
    }
    case ModeId::Q4: {
        const uint32_t Bw = state * K1(ph);
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
    }
    default:
        return 0u;
    }
}

// Decode a single 4-byte quad (4 consecutive values along a tile row) for any FITQ 2.0 trellis code.
// tile_quad is in 0..63 (row = tile_quad >> 2, col_quad = tile_quad & 3).
HDLAB_HD uint32_t decode_tile_quad(Code c, const uint32_t* tile_words_ptr, uint32_t tile_quad) {
    const Geometry g = geometry(c);
    const uint32_t n_steps = 256u / g.V;
    const uint32_t B = n_steps * g.kS_c;
    const uint32_t q_per_step = g.V >> 2;
    const uint32_t step = (q_per_step == 1u) ? tile_quad :
                          (q_per_step == 2u) ? (tile_quad >> 1) : (tile_quad >> 2);
    const uint32_t q = tile_quad & (q_per_step - 1u);
    const uint32_t state = circular_window(tile_words_ptr, B, (step + 1u) * g.kS_c, g.L);
    const uint32_t cw = eval_coarse_quad(g.mode_id, state, step & 3u, q);
    if (g.f_bits == 0u) return cw;
    const uint32_t wc = (B + 31u) >> 5;
    const uint32_t fw = fine_word(tile_words_ptr + wc, step, g.f_bits);
    return g.sc * cw + g.delta * fw;
}

} // namespace detail

// Validate ring length and mandatory zero pad bits per FORMAT.md section 3.
// Returns 0 on success, negative error code on refusal.
HDLAB_HD int check_pad_bits(Code c, const uint32_t* w, uint32_t ring_vals) {
    if (!is_trellis_code(c)) return -1;
    const Geometry g = geometry(c);
    if (ring_vals == 0u || ring_vals > 256u || (ring_vals % 32u) != 0u) return -1;
    if (g.V == 16u && (ring_vals % 64u) != 0u) return -1;
    const uint32_t n_steps = ring_vals / g.V;
    if (n_steps * g.kS_c < g.L || (n_steps % 4u) != 0u) return -1;
    uint32_t wc = 0u, wf = 0u;
    ring_word_counts(g, n_steps, wc, wf);
    const uint32_t cpad = 32u * wc - n_steps * g.kS_c;
    if (cpad > 0u && (w[wc - 1u] & ((1u << cpad) - 1u)) != 0u) return -2;
    if (g.f_bits == 1u && (n_steps % 8u) == 4u) {
        if ((w[wc + wf - 1u] & 0xF0F0F0F0u) != 0u) return -3;
    } else if (g.f_bits == 3u && (n_steps % 8u) == 4u) {
        if (((w[wc + wf - 2u] | w[wc + wf - 1u]) & 0xC0C0C0C0u) != 0u) return -3;
    }
    return 0;
}

// Decode a full or short ring of ring_vals unsigned uint8 code values.
HDLAB_HD void decode_ring(Code c, const uint32_t* w, uint32_t ring_vals, uint8_t* out_q) {
    const Geometry g = geometry(c);
    const uint32_t n_steps = ring_vals / g.V;
    const uint32_t B = n_steps * g.kS_c;
    uint32_t wc = 0u, wf = 0u;
    ring_word_counts(g, n_steps, wc, wf);
    const uint32_t nq = g.V >> 2;
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t state = detail::circular_window(w, B, (t + 1u) * g.kS_c, g.L);
        const uint32_t ph = t & 3u;
        const uint32_t fw = g.f_bits ? detail::fine_word(w + wc, t, g.f_bits) : 0u;
        for (uint32_t q = 0u; q < nq; ++q) {
            const uint32_t cw = detail::eval_coarse_quad(g.mode_id, state, ph, q);
            const uint32_t qw = g.f_bits ? (g.sc * cw + g.delta * fw) : cw;
            const uint32_t base = t * g.V + 4u * q;
            out_q[base + 0u] = static_cast<uint8_t>(qw & 0xFFu);
            out_q[base + 1u] = static_cast<uint8_t>((qw >> 8) & 0xFFu);
            out_q[base + 2u] = static_cast<uint8_t>((qw >> 16) & 0xFFu);
            out_q[base + 3u] = static_cast<uint8_t>((qw >> 24) & 0xFFu);
        }
    }
}

void fwht_f64(double* data, uint32_t rows, uint32_t cols, uint32_t block);

// manifest_a8_block_size == 0 means whole-token A8 (b_a8 = K).
uint32_t resolve_a8_block_size(uint32_t K, uint32_t manifest_a8_block_size);
void quantize_a8_host(const float* x_rot, uint32_t M, uint32_t K, uint32_t b_a8,
                      int8_t* out_q, float* out_scale, int32_t* out_block_sum);

bool decode_packed_u8(Code c, const uint32_t* streams, uint32_t N, uint32_t K, uint8_t* out_q);
bool decode_packedrow_u8(Code c, const uint32_t* streams, uint32_t R, uint32_t d, uint8_t* out_q);

void dequant_and_unrotate_packed(Code c, const uint8_t* q_u8, uint32_t N, uint32_t K,
                                 float unit, const float* s_row,
                                 uint32_t rot_in, const uint32_t* sign_in_words,
                                 uint32_t rot_out, const uint32_t* sign_out_words,
                                 float* out_w_rot, float* out_w_orig);

void dequant_and_unrotate_plain8(const uint8_t* u8, uint32_t N, uint32_t K,
                                 const float* s_row,
                                 uint32_t rot_in, const uint32_t* sign_in_words,
                                 uint32_t rot_out, const uint32_t* sign_out_words,
                                 float* out_w_rot, float* out_w_orig);

void dequant_int8row(const uint8_t* u8, const uint16_t* scales_f16,
                     uint32_t R, uint32_t d, float* out_w);

void dequant_packedrow(Code c, const uint8_t* q_u8, float unit,
                       const uint16_t* scales_f16, uint32_t R, uint32_t d, float* out_w);

} // namespace hdlab::fitq20
