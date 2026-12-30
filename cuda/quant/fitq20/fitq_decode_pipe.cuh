// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included in fitq20::gpu. Transfer each packed K128 block once, even
// where neighbouring warps decode overlapping fractional packets.
template<Code C>
__device__ __forceinline__ void piped_product(const Fitq20Weight& w,
        RhtA8Rows x, unsigned tile_index, uint8_t* pipe, float (&acc)[2][4]) {
    constexpr unsigned nt = 2;
    constexpr unsigned half = sm80::chunk_k_bytes<C>(32), bytes = 2*half;
    constexpr unsigned stages = bytes*3 > 46*1024 ? 2 : 3;
    const unsigned tid = threadIdx.x, lane = tid%32, t = lane%4;
    const unsigned start = x.num_blocks * blockIdx.z / gridDim.z;
    const unsigned end = x.num_blocks * (blockIdx.z+1) / gridDim.z;
    const size_t origin = size_t(tile_index)*(w.cols/128);
    auto stage = [&](unsigned b) {
        if (b < end) {
            auto* src = static_cast<const uint8_t*>(w.data) + (origin+b)*bytes;
            auto* dst = pipe + (b%stages)*bytes;
#pragma unroll
            for (unsigned i=16*tid; i<bytes; i+=4096) {
                unsigned addr = __cvta_generic_to_shared(dst+i);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(addr), "l"(src+i) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    sm80::SlicePlan<C> plan;
    plan.init(tid/32,32*sm80::packet_bytes<C>());
    stage(start);
    stage(start+1);
#pragma unroll 1
    for (unsigned b=start; b<end; ++b) {
        int dot[nt][4]{};
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if constexpr (stages == 3) stage(b+2);
#pragma unroll
        for (unsigned h=0; h<2; ++h) {
            uint4 input[nt];
#pragma unroll
            for (unsigned m=0; m<nt; ++m) {
                const unsigned r = lane/4 + 8*m;
                input[m] = sm80::ld_nc_v4(x.xq + size_t(r)*x.cols + b*128 + h*64 + t*16);
            }
            const auto* src = pipe + (b%stages)*bytes + h*half + lane*sm80::packet_bytes<C>();
            const auto s = sm80::load_slice_fast<C,true>(src,plan);
            unsigned lo[4], hi[4];
            sm80::decode_slice_mma<C>(s,tid/32,plan.sh,lo,hi);
#pragma unroll
            for (unsigned m=0; m<nt; ++m) {
                auto& d = dot[m];
                const auto v = input[m];
                row8::mma_m16n8k32_s8(d,lo[0],lo[1],lo[2],lo[3],v.x,v.y);
                row8::mma_m16n8k32_s8(d,hi[0],hi[1],hi[2],hi[3],v.z,v.w);
            }
        }
        if constexpr (stages == 2) {
            __syncthreads();
            stage(b+2);
        }
#pragma unroll
        for (unsigned p=0; p<nt; ++p) {
#pragma unroll
            for (unsigned j=0; j<4; ++j) {
                const unsigned r = 8*p+2*t+(j%2);
                const float scale = x.scales[size_t(r)*x.num_blocks+b];
                acc[p][j] = __fadd_rn(acc[p][j],__fmul_rn(scale,__int2float_rn(dot[p][j])));
            }
        }
    }
    // Only M16 aliases the retired pipe. The last committed group is empty.
    __syncthreads();
}

// Full tiles only. Store the MMA fragments in thread order so both the
// publisher and the last reader use contiguous float4 transactions.
template<Code C>
__global__ __launch_bounds__(256,3)
void dense_pipe16(const __grid_constant__ SegTab tab, RhtA8Rows x, float* partial,
                  bool separate, unsigned* tickets) {
    const unsigned g = blockIdx.y%tab.count, row = blockIdx.y/tab.count*16;
    const auto& seg = tab.segments[g];
    const auto& w = seg.weight;
    const unsigned base = blockIdx.x*128;
    if (base >= w.rows) return;
    if (separate) x = group_input(x,g);
    auto a = a8_row(x,row,x.cols,128);
    constexpr unsigned bytes = 2*sm80::chunk_k_bytes<C>(32);
    union alignas(16) Storage {
        uint8_t pipe[bytes*(bytes*3 > 46*1024 ? 2 : 3)];
        float y[16][132];
    };
    __shared__ Storage tile;
    float z[2][4]{};
    piped_product<C>(w,a,blockIdx.x,tile.pipe,z);
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    if (gridDim.z > 1) {
        const size_t pitch = size_t(gridDim.x)*gridDim.y*512;
        auto* buf = reinterpret_cast<float4*>(partial) +
                    (size_t(blockIdx.y)*gridDim.x+blockIdx.x)*512 + tid;
#pragma unroll
        for (unsigned m=0;m<2;++m)
            buf[blockIdx.z*pitch+m*256] = make_float4(z[m][0],z[m][1],z[m][2],z[m][3]);
        if (!last_split(tickets)) return;
#pragma unroll
        for (unsigned m=0;m<2;++m) {
            float4 sum{};
            for (unsigned s=0;s<gridDim.z;++s) {
                const float4 v = buf[s*pitch+m*256];
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            z[m][0]=sum.x; z[m][1]=sum.y; z[m][2]=sum.z; z[m][3]=sum.w;
        }
    }
    const unsigned col = lane/4*16+warp*2;
#pragma unroll
    for (unsigned m=0;m<2;++m) {
#pragma unroll
        for (unsigned j=0;j<2;++j) {
            const unsigned r = 8*m+2*(lane%4)+j;
            const float centre = effective_centre(C)*a.weighted_sum[r];
            tile.y[r][col] = (z[m][j]-centre)*w.unit*w.s_row[base+col];
            tile.y[r][col+1] = (z[m][j+2]-centre)*w.unit*w.s_row[base+col+1];
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned r=warp;r<16;r+=8)
        sm80::warp_fwht_store_row(tile.y[r],lane,row+r,base,w,seg.output);
}
