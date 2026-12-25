#pragma once
#include <array>
#include <cstdint>

namespace hdlab::qwen38::vit {
constexpr unsigned width=1152, intermediate=4304, merged=4608, output=2560;
constexpr unsigned patch=1536, depth=27, max_tokens=4096, tile=128;
constexpr uint64_t mma_bytes=32ull<<20;
constexpr uint64_t scratch_bytes(unsigned tokens) {
    // X, fused QKV, attention / LN. Reuse QKV for the input patches
    // and merger. Two bounded BF16 tiles and two FP32 conversion tiles.
    return 2ull*tokens*4*5*width+12ull*tile*merged+mma_bytes;
}
// The lease is the number of merged rows before this chunk. While an
// image is split, the slot keeps its incoming delta, so a restored prefix
// can recover the same base from the absolute cursor and lease alone.
inline bool coordinates(unsigned absolute,int64_t& delta,unsigned offset,unsigned count,
                        unsigned h,unsigned w,int64_t expected,int32_t* axes) {
    if (delta>0 || delta < -int64_t(absolute) || offset>absolute) return false;
    const unsigned extent=(h>w?h:w)/2;
    const int64_t base=int64_t(absolute)+delta-offset;
    if (base<0 || base>INT32_MAX-extent) return false;
    const unsigned total=h*w/4;
    const auto after=offset+count==total ? delta+int64_t(extent)-total : delta;
    if (after!=expected) return false;
    delta=after;
    for (unsigned j=0;j<count;++j) {
        axes[3*j]=int32_t(base);
        axes[3*j+1]=int32_t(base+(offset+j)/(w/2));
        axes[3*j+2]=int32_t(base+(offset+j)%(w/2));
    }
    return true;
}
template<class T> struct Weights {
    struct Affine { T weight,bias; };
    struct Block { Affine norm1,qkv,proj,norm2,fc1,fc2; };
    Affine embed;
    T position;
    std::array<Block,depth> blocks;
    Affine norm,fc1,fc2;
};
}
