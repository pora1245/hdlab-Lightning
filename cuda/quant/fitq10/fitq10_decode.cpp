#include "core/platform_os.hpp"
#include "quant/fitq10/fitq10_decode.hpp"
#include "quant/fitq10/fitq10_device.cuh"
#include "quant/common/views.hpp"
#include <cmath>
#include <cstring>
#include <vector>

#if (defined(_M_X64) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))) && !defined(__CUDA_ARCH__)
#define HDLAB_X86_DECODE_SIMD 1
#include <immintrin.h>
#else
#define HDLAB_X86_DECODE_SIMD 0
#endif

namespace hdlab::fitq10 {
using F = QuantFormatId;

bool valid_sm80(const Sm80Chunk128x64& l, uint32_t ri, uint32_t ro) {
    // 65535 * 255 * 128 fits in signed INT32, including signed I8 input.
    return l.rows && !(l.rows % 16) && l.columns && !(l.columns % 16) &&
           l.columns <= 65535 && tile_words(l.code) && power_of_two(ri) && ri <= 8192 &&
           !(l.columns % ri) && power_of_two(ro) && ro <= 128 && !(l.rows % ro);
}

static void gather_tile(const uint8_t* chunk, uint32_t lanes, uint32_t lane,
                        uint32_t words, uint8_t* dst) {
    if (lane >= lanes) {
        std::memset(dst, 0, 4 * words);
        return;
    }
    for (uint32_t i = 0; i < words / 4; ++i)
        std::memcpy(dst + 16 * i, chunk + 16 * (i * lanes + lane), 16);
}

bool unswizzle_tile(Sm80Chunk128x64 l, std::span<const uint8_t> packed,
                    uint32_t tr, uint32_t tc, std::span<uint8_t> tile) {
    if (!valid_sm80(l, 1, 1) || packed.size() != l.bytes() || tile.size() != tile_words(l.code) * 4 ||
        tr / 8 >= l.n_tiles() || tc / 4 >= l.k_tiles()) return false;
    gather_tile(packed.data() + l.offset(tr / 8, tc / 4), l.lanes(tr / 8),
                (tr % 8) * 4 + tc % 4, tile_words(l.code), tile.data());
    return true;
}

bool detail::verify_chunk(const WeightView& w, Sm80Chunk128x64 l, uint32_t n, uint32_t k,
                          const uint8_t* chunk) {
    const auto* src = static_cast<const uint8_t*>(w.data.data);
    const uint32_t words = tile_words(l.code);
    const uint32_t packets = words / 4;
    const uint32_t lanes = l.lanes(n);
    const uint32_t row_tiles = lanes / 4;
    const uint32_t col_tiles = w.columns / 16;
    const uint32_t valid_tc = (4 * k < col_tiles) ? std::min<uint32_t>(4, col_tiles - 4 * k) : 0;
    const size_t stride = w.data.stride_bytes;
    const size_t tile_bytes = size_t(words) * 4;
#if HDLAB_X86_DECODE_SIMD
    __m128i diff = _mm_setzero_si128();
    const uint8_t* cp = chunk;
    if (valid_tc == 4 && l.code != Code::plain8) {
        const uint8_t* rbase[8];
        for (uint32_t tr = 0; tr < row_tiles; ++tr)
            rbase[tr] = src + size_t(8 * n + tr) * stride + size_t(4 * k) * tile_bytes;
        for (uint32_t p = 0; p < packets; ++p) {
            const size_t poff = size_t(p) * 16;
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                const uint8_t* sp = rbase[tr] + poff;
                const __m128i d0 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 0)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)));
                const __m128i d1 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 16)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + tile_bytes)));
                const __m128i d2 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 32)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 2 * tile_bytes)));
                const __m128i d3 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 48)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 3 * tile_bytes)));
                diff = _mm_or_si128(diff, _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3)));
                cp += 64;
            }
        }
    } else if (valid_tc == 4) {
        const size_t col_off = size_t(64) * k;
        for (uint32_t p = 0; p < packets; ++p) {
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                const uint8_t* sp = src + size_t(128 * n + 16 * tr + p) * stride + col_off;
                const __m128i d0 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 0)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0)));
                const __m128i d1 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 16)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)));
                const __m128i d2 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 32)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)));
                const __m128i d3 = _mm_xor_si128(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + 48)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)));
                diff = _mm_or_si128(diff, _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3)));
                cp += 64;
            }
        }
    } else {
        for (uint32_t p = 0; p < packets; ++p) {
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                for (uint32_t tc = 0; tc < 4; ++tc) {
                    const __m128i cv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cp));
                    if (tc >= valid_tc) {
                        diff = _mm_or_si128(diff, cv);
                    } else if (l.code == Code::plain8) {
                        const uint8_t* sp = src + size_t(128 * n + 16 * tr + p) * stride +
                                            size_t(64 * k + 16 * tc);
                        diff = _mm_or_si128(diff, _mm_xor_si128(
                            cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp))));
                    } else {
                        const uint8_t* sp = src + size_t(8 * n + tr) * stride +
                                            size_t(4 * k + tc) * tile_bytes + size_t(p) * 16;
                        diff = _mm_or_si128(diff, _mm_xor_si128(
                            cv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp))));
                    }
                    cp += 16;
                }
            }
        }
    }
    return _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) == 0xFFFF;
#else
    uint64_t diff = 0;
    const uint8_t* cp = chunk;
    auto xor16 = [](const uint8_t* a, const uint8_t* b) {
        uint64_t a0, a1, b0, b1;
        std::memcpy(&a0, a, 8); std::memcpy(&a1, a + 8, 8);
        std::memcpy(&b0, b, 8); std::memcpy(&b1, b + 8, 8);
        return (a0 ^ b0) | (a1 ^ b1);
    };
    auto nz16 = [](const uint8_t* a) {
        uint64_t a0, a1;
        std::memcpy(&a0, a, 8); std::memcpy(&a1, a + 8, 8);
        return a0 | a1;
    };
    for (uint32_t p = 0; p < packets; ++p) {
        for (uint32_t tr = 0; tr < row_tiles; ++tr) {
            for (uint32_t tc = 0; tc < 4; ++tc) {
                if (tc >= valid_tc) diff |= nz16(cp);
                else if (l.code == Code::plain8)
                    diff |= xor16(cp, src + size_t(128 * n + 16 * tr + p) * stride +
                                      size_t(64 * k + 16 * tc));
                else
                    diff |= xor16(cp, src + size_t(8 * n + tr) * stride +
                                      size_t(4 * k + tc) * tile_bytes + size_t(p) * 16);
                cp += 16;
            }
        }
    }
    return diff == 0;
#endif
}

bool verify_sm80(const WeightView& w, std::span<const uint8_t> packed) {
    if ((w.format != F::Plain8 && w.format != F::FitqPacked) || !valid_view(w)) return false;
    const Sm80Chunk128x64 l{w.rows, w.columns, w.format == F::Plain8 ? Code::plain8 : Code(w.code)};
    if (!valid_sm80(l, w.input_rotation, w.output_rotation) || packed.size() != l.bytes()) return false;
    for (uint32_t n = 0; n < l.n_tiles(); ++n)
        for (uint32_t k = 0; k < l.k_tiles(); ++k)
            if (!detail::verify_chunk(w, l, n, k, packed.data() + l.offset(n, k))) return false;
    return true;
}

namespace {
inline uint32_t sum_u8_lanes(uint32_t v) {
    const uint32_t pairs = (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
    return (pairs + (pairs >> 16)) & 0xffffu;
}
inline uint32_t fine2_bytes_scaled4(uint32_t fw) {
    const uint32_t f2 = (fw & 0x33333333u) + ((fw >> 2) & 0x33333333u);
    const uint32_t f4 = (f2 & 0x0f0f0f0fu) + ((f2 >> 4) & 0x0f0f0f0fu);
    return f4 << 2;
}
inline uint32_t coarse_t4_phase(uint32_t s, uint32_t k0, uint32_t k1) {
    constexpr uint32_t nib = 0x0f0f0f0fu;
    const uint32_t a = s * k0;
    return (a & nib) + ((a >> 4) & nib) + ((s * k1) & nib);
}
inline uint32_t coarse_t3p5_phase(uint32_t s, uint32_t k0) {
    constexpr uint32_t nib = 0x0f0f0f0fu;
    const uint32_t a = s * k0;
    return (a & nib) + ((a >> 4) & nib);
}

static void weight_row_sums_16_t4_scalar(const uint8_t* p, uint32_t col_tiles, int32_t out[16]) {
    int32_t acc[16]{};
    for (uint32_t k = 0; k < col_tiles; ++k, p += 128) {
        uint32_t w[16], f[16];
        for (uint32_t r = 0; r < 16; ++r) {
            w[r] = quant::load32(p + 4 * r);
            f[r] = quant::load32(p + 64 + 4 * r);
        }
        uint32_t prev = w[15];
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t curr = w[r];
            const uint32_t s0 = (prev << 8) | (curr >> 24);
            const uint32_t s1 = (prev << 16) | (curr >> 16);
            const uint32_t s2 = (prev << 24) | (curr >> 8);
            const uint32_t s3 = curr;
            prev = curr;
            const uint32_t c = coarse_t4_phase(s0, K_FITQ10_0(0), K_FITQ10_1(0)) +
                               coarse_t4_phase(s1, K_FITQ10_0(1), K_FITQ10_1(1)) +
                               coarse_t4_phase(s2, K_FITQ10_0(2), K_FITQ10_1(2)) +
                               coarse_t4_phase(s3, K_FITQ10_0(3), K_FITQ10_1(3));
            acc[r] += int32_t(sum_u8_lanes(c + fine2_bytes_scaled4(f[r])));
        }
    }
    std::memcpy(out, acc, sizeof(acc));
}

static void weight_row_sums_16_t3p5_scalar(const uint8_t* p, uint32_t col_tiles, int32_t out[16]) {
    int32_t acc[16]{};
    for (uint32_t k = 0; k < col_tiles; ++k, p += 112) {
        uint32_t w[12];
        for (uint32_t i = 0; i < 12; ++i) w[i] = quant::load32(p + 4 * i);
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t wm1 = w[(3 * g + 11) % 12];
            const uint32_t w0 = w[3 * g];
            const uint32_t w1 = w[3 * g + 1];
            const uint32_t w2 = w[3 * g + 2];
            const uint64_t b[4] = {
                ((uint64_t(wm1) << 32) | w0) >> 8,
                ((uint64_t(w0) << 32) | w1) >> 16,
                (uint64_t(w0 & 3u) << 40) | (uint64_t(w1) << 8) | (w2 >> 24),
                (uint64_t(w1) << 32) | w2
            };
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t r = 4 * g + d;
                const uint64_t br = b[d];
                const uint32_t c = coarse_t3p5_phase(uint32_t(br >> 18) & 0xFFFFFFu, K_FITQ10_0(0)) +
                                   coarse_t3p5_phase(uint32_t(br >> 12) & 0xFFFFFFu, K_FITQ10_0(1)) +
                                   coarse_t3p5_phase(uint32_t(br >> 6)  & 0xFFFFFFu, K_FITQ10_0(2)) +
                                   coarse_t3p5_phase(uint32_t(br)       & 0xFFFFFFu, K_FITQ10_0(3));
                const uint32_t fw = quant::load32(p + 48 + 4 * r);
                acc[r] += int32_t(sum_u8_lanes(c + fine2_bytes_scaled4(fw)));
            }
        }
    }
    std::memcpy(out, acc, sizeof(acc));
}

#if HDLAB_X86_DECODE_SIMD
static bool has_avx2() {
    static const bool supported = platform::has_avx2();
    return supported;
}

#if !defined(_MSC_VER)
__attribute__((target("avx2")))
#else
__declspec(noinline)
#endif
static void weight_row_sums_16_t4_avx2(const uint8_t* p, uint32_t col_tiles, int32_t out[16]) {
    const __m256i k0_0 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(0)));
    const __m256i k0_1 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(1)));
    const __m256i k0_2 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(2)));
    const __m256i k0_3 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(3)));
    const __m256i k1_0 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_1(0)));
    const __m256i k1_1 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_1(1)));
    const __m256i k1_2 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_1(2)));
    const __m256i k1_3 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_1(3)));
    const __m256i nib = _mm256_set1_epi32(0x0f0f0f0f);
    const __m256i m33 = _mm256_set1_epi32(0x33333333);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

#define HDLAB_T4_HALF(PREV, CURR, FINE_PTR, ACC) do {     const __m256i s0_ = _mm256_or_si256(_mm256_slli_epi32((PREV), 8),  _mm256_srli_epi32((CURR), 24));     const __m256i s1_ = _mm256_or_si256(_mm256_slli_epi32((PREV), 16), _mm256_srli_epi32((CURR), 16));     const __m256i s2_ = _mm256_or_si256(_mm256_slli_epi32((PREV), 24), _mm256_srli_epi32((CURR), 8));      const __m256i s3_ = (CURR);     const __m256i a0_ = _mm256_mullo_epi32(s0_, k0_0);     const __m256i a1_ = _mm256_mullo_epi32(s1_, k0_1);     const __m256i a2_ = _mm256_mullo_epi32(s2_, k0_2);     const __m256i a3_ = _mm256_mullo_epi32(s3_, k0_3);     __m256i c_ = _mm256_add_epi8(         _mm256_add_epi8(_mm256_and_si256(a0_, nib), _mm256_and_si256(_mm256_srli_epi32(a0_, 4), nib)),         _mm256_and_si256(_mm256_mullo_epi32(s0_, k1_0), nib));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(         _mm256_add_epi8(_mm256_and_si256(a1_, nib), _mm256_and_si256(_mm256_srli_epi32(a1_, 4), nib)),         _mm256_and_si256(_mm256_mullo_epi32(s1_, k1_1), nib)));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(         _mm256_add_epi8(_mm256_and_si256(a2_, nib), _mm256_and_si256(_mm256_srli_epi32(a2_, 4), nib)),         _mm256_and_si256(_mm256_mullo_epi32(s2_, k1_2), nib)));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(         _mm256_add_epi8(_mm256_and_si256(a3_, nib), _mm256_and_si256(_mm256_srli_epi32(a3_, 4), nib)),         _mm256_and_si256(_mm256_mullo_epi32(s3_, k1_3), nib)));     const __m256i fw_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(FINE_PTR));     const __m256i f2_ = _mm256_add_epi8(_mm256_and_si256(fw_, m33), _mm256_and_si256(_mm256_srli_epi32(fw_, 2), m33));     const __m256i f4_ = _mm256_add_epi8(_mm256_and_si256(f2_, nib), _mm256_and_si256(_mm256_srli_epi32(f2_, 4), nib));     const __m256i tot_ = _mm256_add_epi8(c_, _mm256_slli_epi32(f4_, 2));     const __m256i pairs_ = _mm256_maddubs_epi16(tot_, ones_u8);     (ACC) = _mm256_add_epi32((ACC), _mm256_madd_epi16(pairs_, ones_i16)); } while (0)

    for (uint32_t k = 0; k < col_tiles; ++k, p += 128) {
        const __m256i curr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i curr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        const __m256i prev0 = _mm256_alignr_epi8(curr0, _mm256_permute2x128_si256(curr0, curr1, 0x03), 12);
        const __m256i prev1 = _mm256_alignr_epi8(curr1, _mm256_permute2x128_si256(curr0, curr1, 0x21), 12);
        HDLAB_T4_HALF(prev0, curr0, p + 64, acc0);
        HDLAB_T4_HALF(prev1, curr1, p + 96, acc1);
    }
#undef HDLAB_T4_HALF

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8), acc1);
}

#if !defined(_MSC_VER)
__attribute__((target("avx2")))
#else
__declspec(noinline)
#endif
static void weight_row_sums_16_t3p5_avx2(const uint8_t* p, uint32_t col_tiles, int32_t out[16]) {
    const __m256i k0_0 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(0)));
    const __m256i k0_1 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(1)));
    const __m256i k0_2 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(2)));
    const __m256i k0_3 = _mm256_set1_epi32(static_cast<int>(K_FITQ10_0(3)));
    const __m256i nib = _mm256_set1_epi32(0x0f0f0f0f);
    const __m256i m33 = _mm256_set1_epi32(0x33333333);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();

#define HDLAB_T3P5_HALF(OFF, FINE_PTR, ACC) do {     const __m256i s0_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s0 + (OFF)));     const __m256i s1_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s1 + (OFF)));     const __m256i s2_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s2 + (OFF)));     const __m256i s3_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s3 + (OFF)));     const __m256i a0_ = _mm256_mullo_epi32(s0_, k0_0);     const __m256i a1_ = _mm256_mullo_epi32(s1_, k0_1);     const __m256i a2_ = _mm256_mullo_epi32(s2_, k0_2);     const __m256i a3_ = _mm256_mullo_epi32(s3_, k0_3);     __m256i c_ = _mm256_add_epi8(_mm256_and_si256(a0_, nib), _mm256_and_si256(_mm256_srli_epi32(a0_, 4), nib));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(_mm256_and_si256(a1_, nib), _mm256_and_si256(_mm256_srli_epi32(a1_, 4), nib)));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(_mm256_and_si256(a2_, nib), _mm256_and_si256(_mm256_srli_epi32(a2_, 4), nib)));     c_ = _mm256_add_epi8(c_, _mm256_add_epi8(_mm256_and_si256(a3_, nib), _mm256_and_si256(_mm256_srli_epi32(a3_, 4), nib)));     const __m256i fw_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(FINE_PTR));     const __m256i f2_ = _mm256_add_epi8(_mm256_and_si256(fw_, m33), _mm256_and_si256(_mm256_srli_epi32(fw_, 2), m33));     const __m256i f4_ = _mm256_add_epi8(_mm256_and_si256(f2_, nib), _mm256_and_si256(_mm256_srli_epi32(f2_, 4), nib));     const __m256i tot_ = _mm256_add_epi8(c_, _mm256_slli_epi32(f4_, 2));     const __m256i pairs_ = _mm256_maddubs_epi16(tot_, ones_u8);     (ACC) = _mm256_add_epi32((ACC), _mm256_madd_epi16(pairs_, ones_i16)); } while (0)

    for (uint32_t k = 0; k < col_tiles; ++k, p += 112) {
        uint32_t w[12];
        std::memcpy(w, p, 48);
        uint32_t s0[16], s1[16], s2[16], s3[16];
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t wm1 = w[(3 * g + 11) % 12];
            const uint32_t w0 = w[3 * g];
            const uint32_t w1 = w[3 * g + 1];
            const uint32_t w2 = w[3 * g + 2];
            const uint64_t b0 = ((uint64_t(wm1) << 32) | w0) >> 8;
            const uint64_t b1 = ((uint64_t(w0) << 32) | w1) >> 16;
            const uint64_t b2 = (uint64_t(w0 & 3u) << 40) | (uint64_t(w1) << 8) | (w2 >> 24);
            const uint64_t b3 = (uint64_t(w1) << 32) | w2;
            const uint32_t base = 4 * g;
            s0[base + 0] = uint32_t(b0 >> 18) & 0xFFFFFFu;
            s1[base + 0] = uint32_t(b0 >> 12) & 0xFFFFFFu;
            s2[base + 0] = uint32_t(b0 >> 6)  & 0xFFFFFFu;
            s3[base + 0] = uint32_t(b0)       & 0xFFFFFFu;
            s0[base + 1] = uint32_t(b1 >> 18) & 0xFFFFFFu;
            s1[base + 1] = uint32_t(b1 >> 12) & 0xFFFFFFu;
            s2[base + 1] = uint32_t(b1 >> 6)  & 0xFFFFFFu;
            s3[base + 1] = uint32_t(b1)       & 0xFFFFFFu;
            s0[base + 2] = uint32_t(b2 >> 18) & 0xFFFFFFu;
            s1[base + 2] = uint32_t(b2 >> 12) & 0xFFFFFFu;
            s2[base + 2] = uint32_t(b2 >> 6)  & 0xFFFFFFu;
            s3[base + 2] = uint32_t(b2)       & 0xFFFFFFu;
            s0[base + 3] = uint32_t(b3 >> 18) & 0xFFFFFFu;
            s1[base + 3] = uint32_t(b3 >> 12) & 0xFFFFFFu;
            s2[base + 3] = uint32_t(b3 >> 6)  & 0xFFFFFFu;
            s3[base + 3] = uint32_t(b3)       & 0xFFFFFFu;
        }
        HDLAB_T3P5_HALF(0, p + 48, acc0);
        HDLAB_T3P5_HALF(8, p + 80, acc1);
    }
#undef HDLAB_T3P5_HALF

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), acc0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8), acc1);
}
#endif
} // namespace

void detail::weight_row_sums_16(const WeightView& w, uint32_t tile_row, int32_t out[16]) {
    const auto code = Code(w.code);
    const auto* p = static_cast<const uint8_t*>(w.data.data) + size_t(tile_row) * w.data.stride_bytes;
    const uint32_t col_tiles = w.columns / 16;
    if (code == Code::t4) {
#if HDLAB_X86_DECODE_SIMD
        if (has_avx2()) { weight_row_sums_16_t4_avx2(p, col_tiles, out); return; }
#endif
        weight_row_sums_16_t4_scalar(p, col_tiles, out);
        return;
    }
    if (code == Code::t3p5) {
#if HDLAB_X86_DECODE_SIMD
        if (has_avx2()) { weight_row_sums_16_t3p5_avx2(p, col_tiles, out); return; }
#endif
        weight_row_sums_16_t3p5_scalar(p, col_tiles, out);
        return;
    }
    const auto g = geometry(code);
    int32_t acc[16]{};
    for (uint32_t k = 0; k < col_tiles; ++k, p += g.words * 4)
        for (uint32_t r = 0; r < 16; ++r)
            for (uint32_t j = 0; j < 4; ++j) {
                const auto v = decode_four(g, p, 64, r * 4 + j);
                acc[r] += uint8_t(v) + uint8_t(v >> 8) + uint8_t(v >> 16) + uint8_t(v >> 24);
            }
    std::memcpy(out, acc, sizeof(acc));
}

int32_t detail::weight_row_sum(const WeightView& w, uint32_t row) {
    const auto code = Code(w.code);
    const auto* p = static_cast<const uint8_t*>(w.data.data) + size_t(row / 16) * w.data.stride_bytes;
    const uint32_t r = row % 16;
    const uint32_t col_tiles = w.columns / 16;
    if (code == Code::t4) {
        const uint32_t prev_idx = (r + 15) % 16;
        int32_t sum = 0;
        for (uint32_t k = 0; k < col_tiles; ++k, p += 128) {
            const uint32_t prev = quant::load32(p + 4 * prev_idx);
            const uint32_t curr = quant::load32(p + 4 * r);
            const uint32_t c = coarse_t4_phase((prev << 8) | (curr >> 24), K_FITQ10_0(0), K_FITQ10_1(0)) +
                               coarse_t4_phase((prev << 16) | (curr >> 16), K_FITQ10_0(1), K_FITQ10_1(1)) +
                               coarse_t4_phase((prev << 24) | (curr >> 8), K_FITQ10_0(2), K_FITQ10_1(2)) +
                               coarse_t4_phase(curr, K_FITQ10_0(3), K_FITQ10_1(3));
            const uint32_t fw = quant::load32(p + 64 + 4 * r);
            sum += int32_t(sum_u8_lanes(c + fine2_bytes_scaled4(fw)));
        }
        return sum;
    }
    if (code == Code::t3p5) {
        const uint32_t g = r / 4, d = r % 4;
        int32_t sum = 0;
        for (uint32_t k = 0; k < col_tiles; ++k, p += 112) {
            uint64_t br = 0;
            if (d == 0) {
                const uint32_t wm1 = quant::load32(p + 4 * ((3 * g + 11) % 12));
                const uint32_t w0 = quant::load32(p + 4 * (3 * g));
                br = ((uint64_t(wm1) << 32) | w0) >> 8;
            } else if (d == 1) {
                const uint32_t w0 = quant::load32(p + 4 * (3 * g));
                const uint32_t w1 = quant::load32(p + 4 * (3 * g + 1));
                br = ((uint64_t(w0) << 32) | w1) >> 16;
            } else if (d == 2) {
                const uint32_t w0 = quant::load32(p + 4 * (3 * g));
                const uint32_t w1 = quant::load32(p + 4 * (3 * g + 1));
                const uint32_t w2 = quant::load32(p + 4 * (3 * g + 2));
                br = (uint64_t(w0 & 3u) << 40) | (uint64_t(w1) << 8) | (w2 >> 24);
            } else {
                const uint32_t w1 = quant::load32(p + 4 * (3 * g + 1));
                const uint32_t w2 = quant::load32(p + 4 * (3 * g + 2));
                br = (uint64_t(w1) << 32) | w2;
            }
            const uint32_t c = coarse_t3p5_phase(uint32_t(br >> 18) & 0xFFFFFFu, K_FITQ10_0(0)) +
                               coarse_t3p5_phase(uint32_t(br >> 12) & 0xFFFFFFu, K_FITQ10_0(1)) +
                               coarse_t3p5_phase(uint32_t(br >> 6)  & 0xFFFFFFu, K_FITQ10_0(2)) +
                               coarse_t3p5_phase(uint32_t(br)       & 0xFFFFFFu, K_FITQ10_0(3));
            const uint32_t fw = quant::load32(p + 48 + 4 * r);
            sum += int32_t(sum_u8_lanes(c + fine2_bytes_scaled4(fw)));
        }
        return sum;
    }
    const auto g = geometry(code);
    int32_t sum = 0;
    for (uint32_t k = 0; k < col_tiles; ++k, p += g.words * 4)
        for (uint32_t j = 0; j < 4; ++j) {
            const auto v = decode_four(g, p, 64, r * 4 + j);
            sum += uint8_t(v) + uint8_t(v >> 8) + uint8_t(v >> 16) + uint8_t(v >> 24);
        }
    return sum;
}

int32_t host_dot(const Sm80Weight& w, const int8_t* xq, uint32_t row, uint32_t rows,
                 Mode mode, uint32_t splits) {
    const auto l = w.layout;
    const bool u4 = w.has_row_sum && use_u4v(l.code, mode, rows);
    int32_t result = 0;
    for (uint32_t part = 0; part < splits; ++part) {
        int32_t low = 0, high = 0;
        for (uint32_t k = l.k_tiles() * part / splits; k < l.k_tiles() * (part + 1) / splits; ++k) {
            const auto* chunk = w.data + l.offset(row / 128, k);
            for (unsigned t = 0; t < 4; ++t) {
                uint8_t tile[256];
                gather_tile(chunk, l.lanes(row / 128), (row / 16 % 8) * 4 + t, tile_words(l.code), tile);
                const auto* x = xq + k * 64 + t * 16;
                for (unsigned i = 0; i < 4; i += u4 ? 2 : 1) {
                    const unsigned step = row % 16 * 4 + i;
                    if (u4) {
                        const auto a = l.code == Code::t4 ? sm80::u4_packet<Code::t4>(tile, step)
                                                         : sm80::u4_packet<Code::t3p5>(tile, step);
                        const auto* b = reinterpret_cast<const uint8_t*>(x + i * 4);
                        const auto x0 = quant::load32(b), x1 = quant::load32(b + 4);
                        const auto lo = sm80::u4_input(x0, x1, 0), hi = sm80::u4_input(x0, x1, 4);
                        for (auto term : {a.c0, a.c1, a.c2, a.fine})
                            for (unsigned shift = 0; shift < 32; shift += 4) {
                                const int q = (term >> shift) & 15;
                                low += q * int((lo >> shift) & 15);
                                high += q * int((hi >> shift) & 15);
                            }
                    } else {
                        const auto q = l.code == Code::plain8 ? sm80::decode_step<Code::plain8>(tile, step)
                                                              : decode_four(geometry(l.code), tile, 64, step);
                        for (unsigned b = 0; b < 4; ++b) low += uint8_t(q >> (8 * b)) * x[i * 4 + b];
                    }
                }
            }
        }
        result += low + 16 * high;
    }
    return u4 ? sm80::finish_u4v(result, 0, w.row_sum(row)) : result;
}

bool decode_piece(Code code, std::span<const uint8_t> stream, std::span<uint8_t> q) {
    if (q.size() > 256 || stream.size() != row_words(code, q.size()) * 4 ||
        !valid_tail(code, stream.data(), q.size())) return false;
    for (uint32_t i = 0; i < q.size(); i += 4) {
        const auto v = decode_four(geometry(code), stream.data(), q.size() / 4, i / 4);
        for (unsigned j = 0; j < 4; ++j) q[i + j] = uint8_t(v >> (8 * j));
    }
    return true;
}

static bool rotation(StorageView signs, uint32_t block, uint32_t n) {
    if (block == 1) return !signs.data && !signs.bytes;
    return power_of_two(block) && !(n % block) && signs.dtype == Dtype::U32 &&
           quant::valid_storage(signs, ceil_div(n, 32), 4) && signs.stride_bytes == 4;
}

bool valid_view(const WeightView& w) {
    if (!quant::valid_rank(w)) return false;
    const bool packed = w.format == F::FitqPacked || w.format == F::PackedRow;
    const bool matrix = w.format == F::FitqPacked || w.format == F::Plain8;
    if (!packed && w.format != F::Plain8 && w.format != F::Int8Row) return false;
    if (matrix && (w.rows % 16 || w.columns % 16)) return false;
    if (!matrix && (w.input_rotation != 1 || w.output_rotation != 1)) return false;
    if (!rotation(w.input_signs, w.input_rotation, w.columns) ||
        !rotation(w.output_signs, w.output_rotation, w.rows)) return false;
    uint64_t width = w.columns, rows = w.rows;
    if (packed) {
        const auto code = Code(w.code);
        if (code >= Code::invalid || w.data.dtype != Dtype::U32) return false;
        if (matrix) {
            width = uint64_t(w.columns / 16) * geometry(code).words * 4;
            rows /= 16;
        } else {
            if (w.columns % 32) return false;
            width = row_words(code, w.columns) * 4;
        }
        if (w.blocks && w.blocks != (matrix ? w.columns / 16 : ceil_div(w.columns, 256))) return false;
    } else if (w.data.dtype != Dtype::U8) return false;
    const uint64_t prefix = packed && w.scales.dtype == Dtype::U8 ? 4 : 0;
    return (prefix || w.scales.dtype == Dtype::F16) &&
           w.scales.bytes >= prefix && quant::valid_storage(w.data, rows, width) &&
           quant::valid_storage(w.scales, w.rows, 2) &&
           w.scales.bytes - prefix >= (w.rows - 1) * w.scales.stride_bytes + 2;
}

DispatchStatus matrix_shard(const WeightView& source, Shard axis, uint32_t rank,
                            uint32_t count, WeightView& result) {
    using S = DispatchStatus;
    if (!valid_view(source) || source.rank_count != 1 || rank >= count ||
        axis > Shard::Column || (axis == Shard::Local && count != 1)) return S::Invalid;
    if (source.format != F::FitqPacked && source.format != F::Plain8) return S::Unsupported;
    auto w = source;
    w.rank = rank;
    w.rank_count = count;
    w.shard = axis;
    if (count > 1 && axis != Shard::Replicated) {
        const bool rows = axis == Shard::Row, packed = w.format == F::FitqPacked;
        auto& extent = rows ? w.rows : w.columns;
        auto& signs = rows ? w.output_signs : w.input_signs;
        const auto rotation = rows ? w.output_rotation : w.input_rotation;
        if (extent % count) return S::Invalid;
        extent /= count;
        if (extent % 16 || extent % rotation) return S::Invalid;
        // A slice with a partial sign word or shared scalar prefix requires
        // repacking. Never expose a view with an implicit offset into a word.
        if ((signs.data && extent % 32) || (rows && w.scales.dtype == Dtype::U8))
            return S::Unsupported;
        auto slice = [](StorageView& s, uint64_t start, uint64_t bytes) {
            s.data = static_cast<const uint8_t*>(s.data) + start;
            s.bytes = bytes;
            while (s.alignment > 1 && start % s.alignment) s.alignment /= 2;
        };
        const uint64_t first = uint64_t(extent) * rank;
        if (signs.data) slice(signs, first / 8, extent / 8);
        if (rows) slice(w.scales, first * w.scales.stride_bytes,
                        (extent - 1) * w.scales.stride_bytes + 2);
        const uint64_t height = packed ? w.rows / 16 : w.rows;
        const uint64_t tile = packed ? geometry(Code(w.code)).words * 4 : 1;
        const uint64_t width = packed ? w.columns / 16 * tile : w.columns;
        const auto offset = rows ? (packed ? first / 16 : first) * w.data.stride_bytes
                                 : (packed ? first / 16 : first) * tile;
        slice(w.data, offset, (height - 1) * w.data.stride_bytes + width);
        if (packed) w.blocks = w.columns / 16;
    }
    if (!valid_view(w)) return S::Invalid;
    result = w;
    return S::Ok;
}

bool decode_row(const WeightView& w, uint32_t r, std::span<float> out) {
    if (r >= w.rows || out.size() != w.columns || !valid_view(w)) return false;
    if (!quant::finite(scale(w, r)) || scale(w, r) == 0) return false;
    const auto g = geometry(Code(w.code));
    if ((w.format == F::FitqPacked || w.format == F::PackedRow) &&
        (!quant::finite(unit(w, g)) || unit(w, g) <= 0)) return false;
    if (w.format == F::PackedRow && !valid_tail(Code(w.code),
            static_cast<const uint8_t*>(w.data.data) + r * w.data.stride_bytes, w.columns)) return false;
    auto decode = [&]<F Format>() {
        for (uint32_t c = 0; c < w.columns; ++c) out[c] = rotated<Format>(w, r, c, g);
    };
    switch (w.format) {
    case F::FitqPacked: decode.operator()<F::FitqPacked>(); break;
    case F::PackedRow: decode.operator()<F::PackedRow>(); break;
    case F::Int8Row: case F::Plain8: decode.operator()<F::Plain8>(); break;
    default: return false;
    }
    return true;
}

static void hadamard(double* v, uint32_t block, size_t stride) {
    for (uint32_t step = 1; step < block; step *= 2)
        for (uint32_t base = 0; base < block; base += 2 * step)
            for (uint32_t j = base; j < base + step; ++j) {
                const double a = v[j * stride], b = v[(j + step) * stride];
                v[j * stride] = a + b;
                v[(j + step) * stride] = a - b;
            }
}

bool decode_matrix(const WeightView& w, std::span<float> out) {
    const size_t n = w.rows, k = w.columns;
    if (out.size() != n * k || !valid_view(w)) return false;
    for (size_t r = 0; r < n; ++r)
        if (!decode_row(w, r, out.subspan(r * k, k))) return false;
    if (w.input_rotation == 1 && w.output_rotation == 1) return true;
    // V^T W~ U. Both diagonal signs act after their respective transforms.
    std::vector<double> values(out.begin(), out.end());
    for (size_t i = 0; i < n * k; i += w.input_rotation)
        hadamard(values.data() + i, w.input_rotation, 1);
    for (size_t r = 0; r < n; r += w.output_rotation)
        for (size_t c = 0; c < k; ++c)
            hadamard(values.data() + r * k + c, w.output_rotation, k);
    const double norm = std::sqrt(double(w.input_rotation) * w.output_rotation);
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < k; ++c)
            out[r * k + c] = float(values[r * k + c] * sign(w.input_signs, c)
                                   * sign(w.output_signs, r) / norm);
    return true;
}

} // namespace hdlab::fitq10
