#include "check.hpp"
#include "quant/fitq10/fitq10_linear.cuh"
#include "quant/fitq10/fitq10_stream_pair.cuh"
#include <random>
#include <utility>

using namespace hdlab::fitq10;

template<Code C>
void check_pairs(std::mt19937& rng) {
    constexpr unsigned words = tile_words(C);
    alignas(16) uint32_t planes[32 * words];
    for (unsigned trial = 0; trial < 256; ++trial) {
        for (auto& v : planes) v = trial == 0 ? 0 : trial == 1 ? ~0u : rng();
        for (unsigned lane = 0; lane < 32; ++lane) {
            uint32_t tile[64]{};
            for (unsigned i = 0; i < words; ++i)
                tile[i] = planes[128*(i/4)+4*lane+i%4];
            for (unsigned j = 0; j < 8; ++j) {
                const auto v = sm80::StreamRowPair<C>::load(planes+4*lane,j);
                if constexpr (C == Code::t3) {
                    sm80::Frag lo, hi;
                    sm80::t3_pair(tile, j).fragments(lo, hi);
                    CHECK(lo.x == v.template decode<0>(j) && lo.y == v.template decode<4>(j));
                    CHECK(lo.z == v.template decode<1>(j) && lo.w == v.template decode<5>(j));
                    CHECK(hi.x == v.template decode<2>(j) && hi.y == v.template decode<6>(j));
                    CHECK(hi.z == v.template decode<3>(j) && hi.w == v.template decode<7>(j));
                }
                auto compare = [&]<unsigned I>() {
                    const unsigned step = 8*j+I;
                    const unsigned ref = C == Code::plain8 ? tile[step] :
                        decode_four(geometry(C),reinterpret_cast<const uint8_t*>(tile),64,step);
                    CHECK(v.template decode<I>(j) == ref);
                };
                [&]<unsigned... I>(std::integer_sequence<unsigned,I...>) {
                    (compare.template operator()<I>(), ...);
                }(std::make_integer_sequence<unsigned,8>{});
            }
        }
    }
}

// Sweep all 12-bit symbols at every phase, including the wrapped predecessor.
static void check_t3_fragments() {
    for (unsigned code = 0; code < 4096; ++code) {
        uint32_t tile[64]{};
        for (unsigned i = 0; i < 64; ++i) {
            const unsigned symbol = (code + 109u * i) & 4095u;
            for (unsigned b = 0; b < 12; ++b) {
                const unsigned bit = 12 * i + b;
                tile[bit / 32] |= ((symbol >> (11 - b)) & 1u) << (31 - bit % 32);
            }
        }
        int signed_dot = 0, unsigned_dot = 0, xsum = 0;
        for (unsigned j = 0; j < 8; ++j) {
            sm80::Frag lo, hi;
            sm80::t3_pair(tile, j).fragments(lo, hi);
            const uint32_t words[]{lo.x, lo.z, hi.x, hi.z, lo.y, lo.w, hi.y, hi.w};
            for (unsigned i = 0; i < 8; ++i) {
                const uint32_t ref = decode_four(geometry(Code::t3),
                    reinterpret_cast<const uint8_t*>(tile), 64, 8 * j + i);
                CHECK(words[i] == ref);
                for (unsigned b = 0; b < 4; ++b) {
                    const int x = int((code + 32 * j + 4 * i + b) % 255) - 127;
                    signed_dot += int8_t((words[i] >> (8 * b)) ^ 0x80u) * x;
                    unsigned_dot += uint8_t(ref >> (8 * b)) * x;
                    xsum += x;
                }
            }
        }
        CHECK(signed_dot + 128 * xsum == unsigned_dot);
    }
}

int main() {
    using hdlab::fitq10_lin::packed_splits;
    static_assert(packed_splits(28, 52, 64) == 1 && packed_splits(28, 68, 104) == 1);
    static_assert(packed_splits(84, 52, 64) == 2 && packed_splits(84, 68, 104) == 2);
    static_assert(packed_splits(126, 52, 64) == 3 && packed_splits(126, 68, 104) == 2);
    check_t3_fragments();
    std::mt19937 rng(29);
    check_pairs<Code::t2>(rng);
    check_pairs<Code::t2p5>(rng);
    check_pairs<Code::t3>(rng);
    check_pairs<Code::t3p5>(rng);
    check_pairs<Code::t4>(rng);
    check_pairs<Code::t5>(rng);
    check_pairs<Code::t6>(rng);
    check_pairs<Code::plain8>(rng);
}
