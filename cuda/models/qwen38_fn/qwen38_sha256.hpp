#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace hdlab::qwen38 {
// FIPS 180-4, sections 5.1.1 and 6.2. Consume the verified shard digests
// in discovery order, without retaining the concatenation.
class Sha256 {
    using U = uint32_t;
    std::array<U,8> state{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                          0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint64_t bytes{};
    uint8_t block[64]{};
    void compress() {
        constexpr U k[] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        using std::rotr;
        U w[64]{};
        for (int i = 0; i < 64; ++i) w[i/4] = (w[i/4]<<8) | block[i];
        auto [a,b,c,d,e,f,g,h] = state;
        for (int i = 0; i < 64; ++i) {
            if (i >= 16) {
                const U x = w[i-15], y = w[i-2];
                w[i] = w[i-16] + (rotr(x,7) ^ rotr(x,18) ^ (x>>3)) + w[i-7]
                     + (rotr(y,17) ^ rotr(y,19) ^ (y>>10));
            }
            const U t = h + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25))
                      + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const U m = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & b) ^ (b & c) ^ (a & c));
            h = g; g = f; f = e; e = d+t;
            d = c; c = b; b = a; a = t+m;
        }
        const U result[] = {a,b,c,d,e,f,g,h};
        for (int i = 0; i < 8; ++i) state[i] += result[i];
    }
    void put(uint8_t b) {
        block[bytes++ % 64] = b;
        if (bytes % 64 == 0) compress();
    }
public:
    void update(const void* data, size_t n) {
        auto src = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) put(src[i]);
    }
    std::array<uint8_t,32> finish() {
        const uint64_t bits = bytes*8;
        put(0x80);
        while (bytes % 64 != 56) put(0);
        for (int i = 7; i >= 0; --i) put(uint8_t(bits >> (8*i)));
        std::array<uint8_t,32> digest;
        for (int i = 0; i < 32; ++i) digest[i] = uint8_t(state[i/4] >> (24-8*(i%4)));
        return digest;
    }
};
} // namespace hdlab::qwen38
