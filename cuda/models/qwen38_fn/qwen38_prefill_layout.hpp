#pragma once
#include "core/sm80_common.hpp"

namespace hdlab::qwen38::prefill_layout {
// Transpose each complete strip of eight token tiles in launch order.
// The short final strip retains its original mapping (no padding CTAs).
struct Tile { unsigned col, row; };
HDLAB_HD constexpr Tile grouped_tile(unsigned x,unsigned y,unsigned nx,unsigned ny) {
    const unsigned base = y & ~7u;
    if (base+8 > ny) return {x,y};
    const unsigned i = (y-base)*nx+x;
    return {i/8,base+i%8};
}

// Pad after each pair of 16-column rows. Eight lanes reading float4
// span 32 consecutive banks, while the MMA scatter advances 8 banks
// between row pairs (40 mod 32).
HDLAB_HD constexpr unsigned pair_offset(unsigned row) {
    return (row/2)*40+(row%2)*16;
}

// Aim for two CTAs per SM. Accept 7/8 of that grid to avoid doubling
// partial traffic near the boundary (14*16 and 28*8 on 128 SMs).
constexpr unsigned down_splits(unsigned n,unsigned sms,uint64_t bytes) {
    const uint64_t plane = uint64_t(n)*320*sizeof(float);
    const uint64_t tiles = 2*((uint64_t(n)+63)/64);
    unsigned splits = 1;
    while (splits < 16 && tiles*splits*4 < 7ull*sms && plane*2*splits <= bytes)
        splits *= 2;
    return splits;
}

// Coordinates of one FP32 result in the W x X^T MMA fragment.
HDLAB_HD constexpr unsigned token(unsigned tid,unsigned p,unsigned i) {
    return 8*p+2*(tid%4)+i%2;
}
HDLAB_HD constexpr unsigned column(unsigned tid,unsigned i) {
    return 16*(tid/32)+(tid%32)/4+8*(i/2);
}
HDLAB_HD constexpr unsigned chunk(unsigned r,unsigned j) {
    return j ^ ((r>>1)&3u);
}
HDLAB_HD constexpr unsigned route_entries(unsigned slots,unsigned experts) {
    return ((slots+experts-1)/experts)*experts;
}
} // namespace hdlab::qwen38::prefill_layout
