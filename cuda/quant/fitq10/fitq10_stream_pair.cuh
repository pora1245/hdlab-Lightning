#pragma once
#include "quant/fitq10/fitq10_device.cuh"

namespace hdlab::fitq10::sm80 {
// Two adjacent rows of a single 16x16 file tile. p points at the lane's
// first packet. Plane stride is 32 packets, never the file tile byte size.
template<Code C>
struct StreamRowPair {
    uint32_t prev, a, b, c, f0, f1, f2, f3;

    HDLAB_HD static StreamRowPair load(const uint32_t* p, unsigned j) {
        static_assert(tile_words(C) % 4 == 0);
        auto word = [&](unsigned i) {
            const auto* q = p + (i / 4) * 128 + i % 4;
#ifdef __CUDA_ARCH__
            return __ldg(q);
#else
            return *q;
#endif
        };
        StreamRowPair v{};
        if constexpr (C == Code::plain8) {
#ifdef __CUDA_ARCH__
            const auto* q = reinterpret_cast<const uint4*>(p) + j * 64;
            const uint4 x = __ldcs(q), y = __ldcs(q + 32);
            return {x.x,x.y,x.z,x.w,y.x,y.y,y.z,y.w};
#else
            const unsigned i = j * 8;
            return {word(i),word(i+1),word(i+2),word(i+3),word(i+4),word(i+5),word(i+6),word(i+7)};
#endif
        } else {
            constexpr auto g = geometry(C);
            constexpr unsigned words = 2 * g.coarse_bits;
            const unsigned i = j * g.coarse_bits / 4;
            v.prev = word(i ? i-1 : words-1);
            // For 8-bit coarse symbols each pair begins at word 2*j.
            // Other widths can begin on odd words or straddle packets.
#ifdef __CUDA_ARCH__
            if constexpr (g.coarse_bits == 8) {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(p + (i/4)*128 + i%4));
                v.a = u.x; v.b = u.y;
            } else
#endif
            {
                v.a = word(i);
                v.b = word(i+1);
                if constexpr (g.coarse_bits > 8) v.c = word(i+2);
            }
            if constexpr (g.fine_bits == 2) {
                // Even word within a packet, including the 12-word t3p5 prefix.
                const unsigned f = words + 2*j;
#ifdef __CUDA_ARCH__
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(p + (f/4)*128 + f%4));
                v.f0 = u.x; v.f1 = u.y;
#else
                v.f0 = word(f); v.f1 = word(f+1);
#endif
            } else if constexpr (C == Code::t5) {
                // Three words can straddle a packet. Never vectorize this address.
                v.f0 = word(16+3*j); v.f1 = word(17+3*j); v.f2 = word(18+3*j);
            } else if constexpr (C == Code::t6) {
#ifdef __CUDA_ARCH__
                const uint4 u = __ldcs(reinterpret_cast<const uint4*>(p) + (4+j)*32);
                v.f0 = u.x; v.f1 = u.y; v.f2 = u.z; v.f3 = u.w;
#else
                v.f0 = word(16+4*j); v.f1 = word(17+4*j);
                v.f2 = word(18+4*j); v.f3 = word(19+4*j);
#endif
            }
            return v;
        }
    }

    template<unsigned I>
    HDLAB_HD unsigned decode(unsigned j) const {
        static_assert(I < 8);
        if constexpr (C == Code::plain8) {
            return I == 0 ? prev : I == 1 ? a : I == 2 ? b : I == 3 ? c :
                   I == 4 ? f0 : I == 5 ? f1 : I == 6 ? f2 : f3;
        } else {
            constexpr auto g = geometry(C);
            const unsigned end = (j*8*g.coarse_bits)%32 + (I+1)*g.coarse_bits;
            const unsigned cur = end <= 32 ? a : end <= 64 ? b : c;
            const unsigned prior = end <= 32 ? prev : end <= 64 ? a : b;
            const unsigned shift = (end-1)%32+1;
#ifdef __CUDA_ARCH__
            const unsigned bits = __funnelshift_lc(cur,prior,shift);
#else
            const unsigned bits = unsigned(((uint64_t(prior)<<32) | cur) >> (32-shift));
#endif
            const unsigned state = bits & (0xffffffffu >> (32-g.L));
            if constexpr (!g.fine_bits) {
                const unsigned r = state*K_T2(I%4);
                return r + (r & syav_mask)*syav_mul;
            } else {
                constexpr unsigned mask = 0x0f0f0f0fu;
                const unsigned r = state*K_FITQ10_0(I%4);
                unsigned coarse = (r & mask) + ((r >> 4) & mask);
                if constexpr (g.nibbles == 3) coarse += (state*K_FITQ10_1(I%4)) & mask;
                unsigned fine;
                if constexpr (g.fine_bits == 2)
                    fine = ((I < 4 ? f0 : f1) >> (2*(I%4))) & 0x03030303u;
                else if constexpr (g.fine_bits == 4)
                    fine = ((I < 2 ? f0 : I < 4 ? f1 : I < 6 ? f2 : f3) >> (4*(I%2))) & mask;
                else if constexpr (I < 6)
                    fine = ((I < 2 ? f0 : I < 4 ? f1 : f2) >> (3*(I%2))) & 0x07070707u;
                else if constexpr (I == 6)
                    fine = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
                else
                    fine = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
                return coarse*g.sc + fine*g.delta;
            }
        }
    }
};
} // namespace hdlab::fitq10::sm80
