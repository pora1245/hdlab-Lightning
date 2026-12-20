#include "check.hpp"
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

int main() {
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
