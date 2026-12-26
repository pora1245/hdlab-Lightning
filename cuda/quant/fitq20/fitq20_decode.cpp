// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_decode.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <vector>

namespace hdlab::fitq20 {

namespace {

inline bool sign_bit(const uint32_t* words, uint32_t idx) {
    if (!words) return false;
    return ((words[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

inline void fwht_1d_inplace(double* x, uint32_t b) {
    for (uint32_t h = 1u; h < b; h <<= 1) {
        for (uint32_t i = 0u; i < b; i += (h << 1)) {
            for (uint32_t j = i; j < i + h; ++j) {
                const double u = x[j];
                const double v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(b));
    for (uint32_t i = 0u; i < b; ++i) x[i] *= inv;
}

inline uint32_t largest_pow2_divisor(uint32_t x) {
    return x ? (x & (~x + 1u)) : 0u;
}

} // namespace

void fwht_f64(double* data, uint32_t rows, uint32_t cols, uint32_t block) {
    if (block <= 1u) return;
    for (uint32_t r = 0u; r < rows; ++r) {
        double* row = data + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; c += block) {
            fwht_1d_inplace(row + c, block);
        }
    }
}

uint32_t resolve_a8_block_size(uint32_t K, uint32_t manifest_a8_block_size) {
    if (manifest_a8_block_size == 0u || manifest_a8_block_size >= K) return K;
    const uint32_t p2 = largest_pow2_divisor(K);
    return std::min(manifest_a8_block_size, p2);
}

void quantize_a8_host(const float* x_rot, uint32_t M, uint32_t K, uint32_t b_a8,
                      int8_t* out_q, float* out_scale, int32_t* out_block_sum) {
    const int saved_round = std::fegetround();
    std::fesetround(FE_TONEAREST);
    const uint32_t n_blocks = K / b_a8;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* row = x_rot + static_cast<size_t>(m) * K;
        int8_t* qrow = out_q + static_cast<size_t>(m) * K;
        float* srow = out_scale + static_cast<size_t>(m) * n_blocks;
        int32_t* brow = out_block_sum ? (out_block_sum + static_cast<size_t>(m) * n_blocks) : nullptr;
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            const float* xb = row + static_cast<size_t>(b) * b_a8;
            int8_t* qb = qrow + static_cast<size_t>(b) * b_a8;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < b_a8; ++i) {
                const float a = std::fabs(xb[i]);
                if (a > amax) amax = a;
            }
            if (amax < 1e-8f) amax = 1e-8f;
            const float s_inv = 127.0f / amax;
            srow[b] = amax / 127.0f;
            int32_t sum = 0;
            for (uint32_t i = 0u; i < b_a8; ++i) {
                float r = std::nearbyintf(xb[i] * s_inv);
                if (r < -127.0f) r = -127.0f;
                if (r > 127.0f) r = 127.0f;
                const int8_t qi = static_cast<int8_t>(static_cast<int>(r));
                qb[i] = qi;
                sum += static_cast<int32_t>(qi);
            }
            if (brow) brow[b] = sum;
        }
    }
    std::fesetround(saved_round);
}

bool decode_packed_u8(Code c, const uint32_t* streams, uint32_t N, uint32_t K, uint8_t* out_q) {
    if (!is_trellis_code(c) || !streams || !out_q || !N || !K || (N % 16u) != 0u || (K % 16u) != 0u)
        return false;
    const Geometry g = geometry(c);
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_tiles = K / 16u;
    uint8_t tile_q[256];
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        for (uint32_t nt = 0u; nt < n_tiles; ++nt) {
            const uint32_t* tw = streams + (static_cast<size_t>(kt) * n_tiles + nt) * g.W;
            decode_ring(c, tw, 256u, tile_q);
            for (uint32_t r = 0u; r < 16u; ++r) {
                std::memcpy(out_q + static_cast<size_t>(nt * 16u + r) * K + kt * 16u,
                            tile_q + r * 16u, 16u);
            }
        }
    }
    return true;
}

bool decode_packedrow_u8(Code c, const uint32_t* streams, uint32_t R, uint32_t d, uint8_t* out_q) {
    const uint32_t rw = packedrow_words(c, d);
    if (!rw || !streams || !out_q || !R) return false;
    const Geometry g = geometry(c);
    const uint32_t full = d / 256u;
    const uint32_t rem = d % 256u;
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t* row_w = streams + static_cast<size_t>(r) * rw;
        uint8_t* dst = out_q + static_cast<size_t>(r) * d;
        for (uint32_t p = 0u; p < full; ++p) {
            decode_ring(c, row_w + static_cast<size_t>(p) * g.W, 256u, dst + p * 256u);
        }
        if (rem) {
            decode_ring(c, row_w + static_cast<size_t>(full) * g.W, rem, dst + full * 256u);
        }
    }
    return true;
}

static void unrotate_matrix_f64(const float* w_rot, uint32_t N, uint32_t K,
                                uint32_t rot_in, const uint32_t* sign_in_words,
                                uint32_t rot_out, const uint32_t* sign_out_words,
                                float* out_w_orig) {
    const size_t total = static_cast<size_t>(N) * K;
    if (rot_in <= 1u && rot_out <= 1u) {
        std::memcpy(out_w_orig, w_rot, total * sizeof(float));
        return;
    }
    std::vector<double> buf(total);
    for (size_t i = 0; i < total; ++i) buf[i] = static_cast<double>(w_rot[i]);

    if (rot_in > 1u) {
        fwht_f64(buf.data(), N, K, rot_in);
        if (sign_in_words) {
            for (uint32_t r = 0u; r < N; ++r) {
                double* row = buf.data() + static_cast<size_t>(r) * K;
                for (uint32_t c = 0u; c < K; ++c) {
                    if (sign_bit(sign_in_words, c)) row[c] = -row[c];
                }
            }
        }
    }
    if (rot_out > 1u) {
        std::vector<double> col_tmp(rot_out);
        for (uint32_t r0 = 0u; r0 < N; r0 += rot_out) {
            for (uint32_t c = 0u; c < K; ++c) {
                for (uint32_t i = 0u; i < rot_out; ++i)
                    col_tmp[i] = buf[static_cast<size_t>(r0 + i) * K + c];
                fwht_1d_inplace(col_tmp.data(), rot_out);
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    double v = col_tmp[i];
                    if (sign_out_words && sign_bit(sign_out_words, r0 + i)) v = -v;
                    buf[static_cast<size_t>(r0 + i) * K + c] = v;
                }
            }
        }
    }
    for (size_t i = 0; i < total; ++i) out_w_orig[i] = static_cast<float>(buf[i]);
}

void dequant_and_unrotate_packed(Code c, const uint8_t* q_u8, uint32_t N, uint32_t K,
                                 float unit, const float* s_row,
                                 uint32_t rot_in, const uint32_t* sign_in_words,
                                 uint32_t rot_out, const uint32_t* sign_out_words,
                                 float* out_w_rot, float* out_w_orig) {
    const float centre = geometry(c).centre;
    std::vector<float> tmp_rot;
    float* wr = out_w_rot;
    if (!wr) {
        tmp_rot.resize(static_cast<size_t>(N) * K);
        wr = tmp_rot.data();
    }
    for (uint32_t r = 0u; r < N; ++r) {
        const float sr = s_row[r];
        const uint8_t* qr = q_u8 + static_cast<size_t>(r) * K;
        float* dst = wr + static_cast<size_t>(r) * K;
        for (uint32_t col = 0u; col < K; ++col) {
            const float t1 = static_cast<float>(qr[col]) - centre;
            const float t2 = t1 * unit;
            dst[col] = t2 * sr;
        }
    }
    if (out_w_orig) {
        unrotate_matrix_f64(wr, N, K, rot_in, sign_in_words, rot_out, sign_out_words, out_w_orig);
    }
}

void dequant_and_unrotate_plain8(const uint8_t* u8, uint32_t N, uint32_t K,
                                 const float* s_row,
                                 uint32_t rot_in, const uint32_t* sign_in_words,
                                 uint32_t rot_out, const uint32_t* sign_out_words,
                                 float* out_w_rot, float* out_w_orig) {
    std::vector<float> tmp_rot;
    float* wr = out_w_rot;
    if (!wr) {
        tmp_rot.resize(static_cast<size_t>(N) * K);
        wr = tmp_rot.data();
    }
    for (uint32_t r = 0u; r < N; ++r) {
        const float sr = s_row[r];
        const uint8_t* ur = u8 + static_cast<size_t>(r) * K;
        float* dst = wr + static_cast<size_t>(r) * K;
        for (uint32_t col = 0u; col < K; ++col) {
            dst[col] = sr * static_cast<float>(static_cast<int>(ur[col]) - 128);
        }
    }
    if (out_w_orig) {
        unrotate_matrix_f64(wr, N, K, rot_in, sign_in_words, rot_out, sign_out_words, out_w_orig);
    }
}

void dequant_int8row(const uint8_t* u8, const uint16_t* scales_f16,
                     uint32_t R, uint32_t d, float* out_w) {
    for (uint32_t r = 0u; r < R; ++r) {
        const float sc = quant::from_fp16(scales_f16[r]);
        const uint8_t* ur = u8 + static_cast<size_t>(r) * d;
        float* dst = out_w + static_cast<size_t>(r) * d;
        for (uint32_t c = 0u; c < d; ++c) {
            dst[c] = sc * static_cast<float>(static_cast<int>(ur[c]) - 128);
        }
    }
}

void dequant_packedrow(Code c, const uint8_t* q_u8, float unit,
                       const uint16_t* scales_f16, uint32_t R, uint32_t d, float* out_w) {
    const float centre = geometry(c).centre;
    for (uint32_t r = 0u; r < R; ++r) {
        const float sc = quant::from_fp16(scales_f16[r]);
        const uint8_t* qr = q_u8 + static_cast<size_t>(r) * d;
        float* dst = out_w + static_cast<size_t>(r) * d;
        for (uint32_t col = 0u; col < d; ++col) {
            dst[col] = ((static_cast<float>(qr[col]) - centre) * unit) * sc;
        }
    }
}

} // namespace hdlab::fitq20
