// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

#if (defined(_M_X64) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))) && !defined(__CUDA_ARCH__)
#define HDLAB_FITQ20_X86_SHANI 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define HDLAB_FITQ20_X86_SHANI 0
#endif

namespace hdlab::fitq20::detail {

inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

#if HDLAB_FITQ20_X86_SHANI
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sha,ssse3,sse4.1")))
#endif
inline void sha256_blocks_shani(uint32_t state[8], const uint8_t* p, size_t blocks) {
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);
    const __m128i shuf_mask = _mm_set_epi64x(
        static_cast<long long>(0x0c0d0e0f08090a0bULL),
        static_cast<long long>(0x0405060700010203ULL));

#define FQ2_SHA256_RNDS4(W, IDX) do { \
    __m128i m_ = _mm_add_epi32((W), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + (IDX)))); \
    state1 = _mm_sha256rnds2_epu32(state1, state0, m_); \
    m_ = _mm_shuffle_epi32(m_, 0x0E); \
    state0 = _mm_sha256rnds2_epu32(state0, state1, m_); \
} while (0)

#define FQ2_SHA256_NEXT4(M0, M1, M2, M3) do { \
    __m128i t_ = _mm_sha256msg1_epu32((M0), (M1)); \
    t_ = _mm_add_epi32(t_, _mm_alignr_epi8((M3), (M2), 4)); \
    (M0) = _mm_sha256msg2_epu32(t_, (M3)); \
} while (0)

    for (size_t b = 0; b < blocks; ++b, p += 64) {
        const __m128i abef = state0, cdgh = state1;
        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), shuf_mask);

        FQ2_SHA256_RNDS4(msg0, 0);
        FQ2_SHA256_RNDS4(msg1, 4);
        FQ2_SHA256_RNDS4(msg2, 8);
        FQ2_SHA256_RNDS4(msg3, 12);
        FQ2_SHA256_NEXT4(msg0, msg1, msg2, msg3); FQ2_SHA256_RNDS4(msg0, 16);
        FQ2_SHA256_NEXT4(msg1, msg2, msg3, msg0); FQ2_SHA256_RNDS4(msg1, 20);
        FQ2_SHA256_NEXT4(msg2, msg3, msg0, msg1); FQ2_SHA256_RNDS4(msg2, 24);
        FQ2_SHA256_NEXT4(msg3, msg0, msg1, msg2); FQ2_SHA256_RNDS4(msg3, 28);
        FQ2_SHA256_NEXT4(msg0, msg1, msg2, msg3); FQ2_SHA256_RNDS4(msg0, 32);
        FQ2_SHA256_NEXT4(msg1, msg2, msg3, msg0); FQ2_SHA256_RNDS4(msg1, 36);
        FQ2_SHA256_NEXT4(msg2, msg3, msg0, msg1); FQ2_SHA256_RNDS4(msg2, 40);
        FQ2_SHA256_NEXT4(msg3, msg0, msg1, msg2); FQ2_SHA256_RNDS4(msg3, 44);
        FQ2_SHA256_NEXT4(msg0, msg1, msg2, msg3); FQ2_SHA256_RNDS4(msg0, 48);
        FQ2_SHA256_NEXT4(msg1, msg2, msg3, msg0); FQ2_SHA256_RNDS4(msg1, 52);
        FQ2_SHA256_NEXT4(msg2, msg3, msg0, msg1); FQ2_SHA256_RNDS4(msg2, 56);
        FQ2_SHA256_NEXT4(msg3, msg0, msg1, msg2); FQ2_SHA256_RNDS4(msg3, 60);
        state0 = _mm_add_epi32(state0, abef);
        state1 = _mm_add_epi32(state1, cdgh);
    }
#undef FQ2_SHA256_NEXT4
#undef FQ2_SHA256_RNDS4

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);
    state1 = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), state1);
}

inline bool cpu_has_shani() {
    static const bool has = []() {
#if defined(_MSC_VER)
        int info[4]{};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        int f1[4]{}, f7[4]{};
        __cpuid(f1, 1);
        __cpuidex(f7, 7, 0);
        return ((f1[2] & (1 << 9)) != 0) && ((f1[2] & (1 << 19)) != 0) && ((f7[1] & (1 << 29)) != 0);
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid_max(0, nullptr) < 7) return false;
        __cpuid(1, eax, ebx, ecx, edx);
        const bool ssse3 = (ecx & (1u << 9)) != 0u;
        const bool sse41 = (ecx & (1u << 19)) != 0u;
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        return ssse3 && sse41 && ((ebx & (1u << 29)) != 0u);
#endif
    }();
    return has;
}
#endif

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline void sha256_blocks_scalar(uint32_t h[8], const uint8_t* p, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = bb; bb = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
}

class Sha256 {
    uint32_t h_[8]{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf_[64]{};
    size_t fill_{0};
    uint64_t total_{0};

    void compress(const uint8_t* p, size_t blocks) {
        if (!blocks) return;
#if HDLAB_FITQ20_X86_SHANI
        if (cpu_has_shani()) { sha256_blocks_shani(h_, p, blocks); return; }
#endif
        sha256_blocks_scalar(h_, p, blocks);
    }

public:
    void update(const uint8_t* data, size_t n) {
        total_ += n;
        if (fill_) {
            const size_t take = (64u - fill_ < n) ? (64u - fill_) : n;
            std::memcpy(buf_ + fill_, data, take);
            fill_ += take;
            data += take;
            n -= take;
            if (fill_ == 64u) {
                compress(buf_, 1);
                fill_ = 0;
            }
        }
        if (n >= 64u) {
            const size_t blocks = n / 64u;
            compress(data, blocks);
            data += blocks * 64u;
            n -= blocks * 64u;
        }
        if (n) {
            std::memcpy(buf_, data, n);
            fill_ = n;
        }
    }
    void update(std::span<const uint8_t> b) { update(b.data(), b.size()); }
    void update(std::string_view sv) { update(reinterpret_cast<const uint8_t*>(sv.data()), sv.size()); }

    std::array<uint8_t, 32> digest() {
        uint8_t pad[128]{};
        std::memcpy(pad, buf_, fill_);
        pad[fill_] = 0x80u;
        const size_t pad_len = (fill_ < 56u) ? 64u : 128u;
        const uint64_t bits = total_ * 8ull;
        for (int i = 0; i < 8; ++i) pad[pad_len - 1 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
        compress(pad, pad_len / 64u);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

    std::string hex() {
        static constexpr char kHex[] = "0123456789abcdef";
        const auto d = digest();
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[2 * i] = kHex[d[i] >> 4];
            s[2 * i + 1] = kHex[d[i] & 0xFu];
        }
        return s;
    }
};

inline std::string sha256_hex(std::span<const uint8_t> b) {
    Sha256 h;
    h.update(b);
    return h.hex();
}
inline std::string sha256_hex(std::string_view sv) {
    Sha256 h;
    h.update(sv);
    return h.hex();
}

} // namespace hdlab::fitq20::detail
