// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included by the FITQ 2.0 adapter. Transpose the group and token axes
// while packing. Each stream tile then sees its usual contiguous rows.
__device__ __forceinline__ RhtA8Rows group_input(RhtA8Rows x, unsigned group) {
    const size_t first = size_t(group) * x.rows;
    x.xq += first * x.cols;
    x.scales += first * x.num_blocks;
    x.weighted_sum += first;
    return x;
}

__global__ void independent_rht(MatrixView input, const uint32_t* signs, unsigned rot, RhtA8Rows x) {
    input.data = static_cast<__nv_bfloat16*>(input.data) + size_t(blockIdx.y) * x.cols;
    rht_a8_fast128_row<false>(blockIdx.x, input, signs, rot, group_input(x, blockIdx.y), nullptr, 0.f);
}

// Select a segment on grid.y instead of searching descriptors on grid.x.
// Keep the original common stream kernel unchanged for ordinary projections.
template<Code C, unsigned WK, unsigned NT>
__global__ __launch_bounds__(256 * WK, NT == 2 ? 3 : 1)
void independent_stream(const __grid_constant__ SegTab tab, RhtA8Rows x, bool separate = true) {
    struct View {
        enum { independent = 1 };
        struct {
            enum { count = 1 };
            const Segment* segments;
        } tab;
        unsigned chunk_end[1];
    };
    const unsigned g = blockIdx.y % tab.count, row = blockIdx.y / tab.count * (8 * NT);
    Segment seg = tab.segments[g];
    if (blockIdx.x * 128 >= seg.weight.rows) return;
    auto& out = seg.output;
    out.data = static_cast<uint8_t*>(out.data) + row * out.stride_bytes;
    View group{{&seg}, {}};
    auto a = a8_row(separate ? group_input(x, g) : x, row, x.cols, 128);
    a.rows = min(8u * NT, x.rows - row);
    sm80::stream_imma_sm80_tile<C, WK, NT>(group, a);
}


// Two outputs may share their BF16 input while using different signed bases.
// Pack the second basis in a disjoint slab, leaving the first available for
// reuse from a preceding normalized epilogue.
__global__ void pack_bases(const __grid_constant__ SegTab tab, MatrixView in, RhtA8Rows x, unsigned skip) {
    const unsigned g = blockIdx.y + skip;
    const auto& w = tab.segments[g].weight;
    rht_a8_fast128_row<false>(blockIdx.x, in, w.sign_in, w.rot_in, group_input(x, g), nullptr, 0.f);
}
