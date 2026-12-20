#include "check.hpp"
#include "core/bf16_gemv.cuh"
#include <array>

#ifdef __CUDACC__
// Compile with nvcc -x cu -c to instantiate every output mode without a GPU.
bool compile_packed_decode(unsigned m, unsigned n, const void* x, float* y, __nv_bfloat16* z) {
    using hdlab::bf16_gemv::launch_packed;
    return launch_packed<false>(nullptr,m,n,m,32,x,x,nullptr,y) &&
           launch_packed<false>(nullptr,m,n,m,32,x,x,nullptr,z) &&
           launch_packed<true>(nullptr,m,n,m,32,x,x,x,z);
}
#endif

int main() {
    using hdlab::packed_decode_tile;
    using hdlab::packed_decode_split_k;
    CHECK(packed_decode_split_k(16,512,2560,65));
    CHECK(!packed_decode_split_k(16,512,2560,64));
    CHECK(!packed_decode_split_k(32,512,992,65));
    CHECK(!packed_decode_split_k(33,512,2560,65));
    CHECK(!packed_decode_tile(0,32,32,1));
    CHECK(!packed_decode_tile(33,32,32,1));
    CHECK(!packed_decode_tile(9,31,32,1));
    CHECK(!packed_decode_tile(9,32,48,1));
    CHECK(!packed_decode_tile(9,32,32,0));
    CHECK(packed_decode_tile(9,48,32,1) == 16);
    CHECK(packed_decode_tile(9,40,32,1) == 8);
    CHECK(packed_decode_tile(9,64,32,1) == 32);
    for (unsigned n = 1; n <= 32; ++n) {
        for (unsigned sms : {108u,126u}) {
            CHECK(packed_decode_tile(n,512,2560,sms) == 8);
            CHECK(packed_decode_tile(n,640,2560,sms) == 8);
            CHECK(packed_decode_tile(n,2560,640,sms) == 32);
        }
        for (unsigned m : {8u,16u,32u}) {
            CHECK(packed_decode_tile(n,32,32,32/m) == m);
            // Model the MMA output coordinates and count each K tile once
            // per result, including incomplete final groups of stripes.
            for (unsigned warps : {4u,8u}) {
                if (warps == 8 && m != 8) continue;
                for (unsigned tiles : {1u,3u,5u,20u,80u}) {
                    std::array<unsigned,32*32> hits{};
                    for (unsigned tid = 0; tid < 32*warps; ++tid) {
                        const unsigned group = (tid/32)%(m/8), stripe = (tid/32)/(m/8);
                        for (unsigned k = stripe; k < tiles; k += warps/(m/8))
                            for (unsigned t = 0; t < (n <= 16 ? 1u : 2u); ++t)
                                for (unsigned j = 0; j < 4; ++j) {
                                    const unsigned token = t*16+(tid%32)/4+8*(j/2);
                                    const unsigned row = group*8+2*(tid%4)+j%2;
                                    if (token < n) ++hits[token*m+row];
                                }
                    }
                    for (unsigned i = 0; i < hits.size(); ++i)
                        CHECK(hits[i] == (i < n*m ? tiles : 0u));
                }
            }
        }
    }
}
