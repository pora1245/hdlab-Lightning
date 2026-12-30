// SPDX-License-Identifier: Apache-2.0
#pragma once
// M8 group pass from the shared block A8 stream. Each lane consumes two
// K64 packets per plane. Keep the input pitch for unequal expert shards.
template<unsigned P, bool Prefetch, class Codec>
__device__ __forceinline__ void stream_rows(const Codec& codec, const RouteGroup& job,
        const Fitq20Weight& w, const Fitq20Weight& up, RhtA8Rows a, unsigned divisor,
        float (*z)[8][132], uint8_t* pipe) {
    const unsigned lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const unsigned col = 16*g + 2*(threadIdx.x/32);
    const unsigned blocks = w.cols/128;
    auto row = [&](unsigned i) { return job.slots[i < job.rows ? i : 0]/divisor; };
    const unsigned r0 = row(2*t), r1 = row(2*t+1);
    const auto* input = reinterpret_cast<const uint4*>(a.xq + size_t(row(g))*a.cols) + t;
    constexpr unsigned stride = Codec::half_bytes;
    const size_t start = size_t(blockIdx.x)*blocks*2*stride;
    // Each packet is shared by several warps. Fetch it once per CTA,
    // bypassing registers, with two outstanding K128 stages. A third
    // slot lets the next barrier retire the previous consumers as well.
    constexpr unsigned bytes = 2*stride;
    static_assert(bytes % sizeof(uint4) == 0);
    auto stage = [&](unsigned b) {
        if (b < blocks) {
#pragma unroll
            for (unsigned p=0; p<P; ++p) {
                const auto* src = static_cast<const uint8_t*>(p ? up.data : w.data) + start + size_t(b)*bytes;
                auto* dst = pipe + ((b%3)*P+p)*bytes;
#pragma unroll
                for (unsigned i=threadIdx.x*16; i<bytes; i+=256*16) {
                    const unsigned to = __cvta_generic_to_shared(dst+i);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(to), "l"(src+i) : "memory");
                }
            }
        }
        // Also commit the empty tail so wait_group 1 drains the last read.
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[P][4]{};
    if constexpr (Prefetch) { stage(0); stage(1); }
#pragma unroll 1
    for (unsigned b=0; b<blocks; ++b) {
        const uint4 x = input[8*b], y = input[8*b+4];
        const float sc0 = a.scales[size_t(r0)*a.num_blocks+b];
        const float sc1 = a.scales[size_t(r1)*a.num_blocks+b];
        if constexpr (Prefetch) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            stage(b+2);
        }
#pragma unroll
        for (unsigned p=0; p<P; ++p) {
            int d[4]{};
            unsigned lo[4],hi[4];
            auto consume = [&](unsigned half) {
                const uint8_t* src;
                if constexpr (Prefetch) src = pipe + ((b%3)*P+p)*bytes;
                else src = static_cast<const uint8_t*>(p ? up.data : w.data) + start + size_t(b)*bytes;
                codec.unpack(src+half*stride,lo,hi);
            };
            consume(0);
            row8::mma_m16n8k32_s8(d,lo[0],lo[1],lo[2],lo[3],x.x,x.y);
            row8::mma_m16n8k32_s8(d,hi[0],hi[1],hi[2],hi[3],x.z,x.w);
            consume(1);
            row8::mma_m16n8k32_s8(d,lo[0],lo[1],lo[2],lo[3],y.x,y.y);
            row8::mma_m16n8k32_s8(d,hi[0],hi[1],hi[2],hi[3],y.z,y.w);
#pragma unroll
            for (unsigned i=0; i<4; ++i)
                acc[p][i] += (i&1 ? sc1 : sc0)*__int2float_rn(d[i]);
        }
    }
    if constexpr (Prefetch) __syncthreads(); // reuse the retired pipe for z
#pragma unroll
    for (unsigned j=0; j<2; ++j) {
        const float bias = effective_centre(w.code)*a.weighted_sum[j ? r1 : r0];
#pragma unroll
        for (unsigned p=0; p<P; ++p) {
            const auto& plane = p ? up : w;
            const auto* scale = plane.s_row + blockIdx.x*128 + col;
            z[p][2*t+j][col] = (acc[p][j]-bias)*plane.unit*scale[0];
            z[p][2*t+j][col+1] = (acc[p][j+2]-bias)*plane.unit*scale[1];
        }
    }
}

// A bounded grid drains dense job IDs. Blocks that would correspond to
// remote or duplicate slots retire after the count check.
template<bool Pair, bool Prefetch>
__global__ __launch_bounds__(256, Prefetch ? (Pair ? 3 : 4) : (Pair ? 2 : 3))
void stream_m8(DeviceRoutes routes, const RouteGroup* groups, const unsigned* size,
               RhtA8Rows a, RhtA8Rows down, float* output, float limit, DownBasis basis,
               unsigned* counters, bool bf16_slots = false) {
    if (blockIdx.y >= *size) return;
    const auto& job = groups[blockIdx.y];
    const auto* e = routes.slot(job.slots[0]);
    const auto& w = Pair ? e->gate : e->down;
    const unsigned base = blockIdx.x * 128;
    if (base >= w.rows) return;
    constexpr unsigned planes = Pair ? 2 : 1;
    constexpr unsigned max_half = sm80::chunk_k_bytes<Code::fq3p5>(32);
    union alignas(16) Tile {
        float z[planes][8][132];
        uint8_t pipe[Prefetch ? 3*planes*2*max_half : 1];
    };
    __shared__ Tile tile;
    dispatch_device<0,unsigned(Code::fq4)>(w.code,[&]<Code C>() {
        static_assert(StreamCodec<C,Prefetch>::half_bytes <= max_half);
        stream_rows<planes,Prefetch>(StreamCodec<C,Prefetch>{},job,w,e->up,a,Pair ? routes.k : 1u,tile.z,tile.pipe);
        return DispatchStatus::Ok;
    });
    __syncthreads();
    const unsigned r = threadIdx.x/32;
    if (r >= job.rows) return;
    const unsigned slot = job.slots[r];
    if constexpr (Pair)
        gate_epilogue(tile.z[0][r],tile.z[1][r],base,slot,e,down,limit,basis,counters);
    else {
        // Stream eligibility guarantees a full 128-channel tile and
        // scratch is 256-byte aligned. Down never needs scalar tail stores.
        const unsigned lane=threadIdx.x%32, col=base+4*lane;
        float4 v=reinterpret_cast<float4*>(tile.z[0][r])[lane];
        warp_fwht_128(v,lane,w.rot_out);
        v.x=apply_sign_bit(v.x,w.out_signs,col);
        v.y=apply_sign_bit(v.y,w.out_signs,col+1);
        v.z=apply_sign_bit(v.z,w.out_signs,col+2);
        v.w=apply_sign_bit(v.w,w.out_signs,col+3);
        const size_t i=(size_t(slot)*routes.h+col)/4;
        if (bf16_slots) {
            const auto lo=__floats2bfloat162_rn(v.x,v.y), hi=__floats2bfloat162_rn(v.z,v.w);
            reinterpret_cast<uint2*>(output)[i]=make_uint2(*reinterpret_cast<const unsigned*>(&lo),
                                                         *reinterpret_cast<const unsigned*>(&hi));
        } else reinterpret_cast<float4*>(output)[i]=v;
    }
}
