// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_grouped_prefill.cuh"

namespace hdlab::fitq20::prefill {
// Eight warps cover one N128 stripe. For short expert lists the packed
// fragments go straight to registers. Only the output transpose needs a
// CTA barrier. In split mode the columns of the MMA replicate one token.
template<unsigned P, bool Split, class Codec, class Input, class Finish>
__device__ __forceinline__ void stream_rows(const Codec& codec, const Input& x,
        const Finish& finish, float* storage, int* dots, unsigned tiles) {
    const unsigned lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const unsigned col = 16*g + 2*(threadIdx.x/32);
    const unsigned blocks = x.cols/128;
    const unsigned row = x.row(Split ? 0 : g);
    const unsigned r0 = x.row(Split ? 0 : 2*t), r1 = x.row(Split ? 0 : 2*t+1);
    const auto* input = reinterpret_cast<const uint4*>(x.a.xq + size_t(row)*x.a.cols) + t;
    float acc[P][4]{};
    #pragma unroll 1
    for (unsigned b = Split ? blockIdx.z : 0; b < blocks; b += Split ? gridDim.z : 1) {
        const uint4 a = input[8*b], c = input[8*b+4];
        #pragma unroll
        for (unsigned p=0; p<P; ++p) {
            const auto* w = codec.data(p) + size_t(b)*Codec::block_bytes;
            int d[4]{};
            unsigned lo[4],hi[4];
            codec.decode_global(w,lo,hi);
            row8::mma_m16n8k32_s8(d,lo[0],lo[1],lo[2],lo[3],a.x,a.y);
            row8::mma_m16n8k32_s8(d,hi[0],hi[1],hi[2],hi[3],a.z,a.w);
            codec.decode_global(w+Codec::block_bytes/2,lo,hi);
            row8::mma_m16n8k32_s8(d,lo[0],lo[1],lo[2],lo[3],c.x,c.y);
            row8::mma_m16n8k32_s8(d,hi[0],hi[1],hi[2],hi[3],c.z,c.w);
            if constexpr (Split) {
                if (!t) {
                    // Down shards may have unequal K. Use the allocation pitch.
                    const size_t j = (size_t(blockIdx.y)*P+p)*tiles + blockIdx.x;
                    *reinterpret_cast<int2*>(dots+(j*x.a.num_blocks+b)*128+col) = make_int2(d[0],d[2]);
                }
            } else {
                #pragma unroll
                for (unsigned i=0; i<4; ++i)
                    acc[p][i] += x.a.scales[size_t(i&1 ? r1 : r0)*x.a.num_blocks+b]*__int2float_rn(d[i]);
            }
        }
    }
    if constexpr (!Split) {
        auto z = reinterpret_cast<float (*)[8][132]>(storage);
        #pragma unroll
        for (unsigned j=0; j<2; ++j) {
            const float bias = Codec::centre*x.a.weighted_sum[j ? r1 : r0];
            #pragma unroll
            for (unsigned p=0; p<P; ++p) {
                z[p][2*t+j][col] = codec.scale(p,col,acc[p][j]-bias);
                z[p][2*t+j][col+1] = codec.scale(p,col+1,acc[p][j+2]-bias);
            }
        }
        __syncthreads();
        const unsigned i = threadIdx.x/32;
        if (i < x.job.count) finish(x.slot(i),z[0][i],P==2 ? z[1][i] : nullptr);
    }
}

// Keep block-scale FP32 order exactly. A split writes one signed dot per
// K128, no atomic counters, per-replay memset, or rounded partition sums.
template<unsigned P, class Codec, class Input, class Finish>
__device__ __forceinline__ void join_rows(const Codec& codec, const Input& x,
        const Finish& finish, float* storage, const int* dots, unsigned tiles) {
    const unsigned col = threadIdx.x, blocks = x.cols/128, row = x.row(0);
    #pragma unroll
    for (unsigned p=0; p<P; ++p) {
        // Down shards may have unequal K. Use the allocation pitch.
        const size_t j = (size_t(blockIdx.y)*P+p)*tiles + blockIdx.x;
        float sum = 0.f;
        #pragma unroll 4
        for (unsigned b=0; b<blocks; ++b)
            sum += x.a.scales[size_t(row)*x.a.num_blocks+b]*__int2float_rn(dots[(j*x.a.num_blocks+b)*128+col]);
        storage[p*128+col] = codec.scale(p,col,sum-Codec::centre*x.a.weighted_sum[row]);
    }
    __syncthreads();
    if (col<32) finish(x.slot(0),storage,P==2 ? storage+128 : nullptr);
}

enum class Phase { Group, Split, Join };

template<bool Pair, Phase Pass, class Adapter>
__global__ __launch_bounds__((Pass==Phase::Join ? 128 : 256), 2)
void routed_stream(const __grid_constant__ Adapter op, const __grid_constant__ DeviceQueue q, int* dots) {
    extern __shared__ __align__(16) float stream_storage[];
    Job job;
    if constexpr (Pass == Phase::Group) {
        if (blockIdx.y >= q.size[0]) return;
        job = q.jobs[blockIdx.y];
    } else {
        const int e = op.routes.local(blockIdx.y);
        if (e < 0) return;
        job = {unsigned(e),blockIdx.y,1};
    }
    op.template run<Pair,Pass>(job,Pass==Phase::Group ? q.slots : nullptr,stream_storage,dots);
}

template<bool Pair, class Adapter>
inline void launch_stream(Adapter op, DeviceQueue q, unsigned slots, unsigned tiles,
                          unsigned parts, int* dots, cudaStream_t st) {
    if (parts) {
        routed_stream<Pair,Phase::Split><<<dim3(tiles,slots,parts),256,0,st>>>(op,q,dots);
        routed_stream<Pair,Phase::Join><<<dim3(tiles,slots),128,(Pair?2:1)*128*4,st>>>(op,q,dots);
    } else {
        const unsigned jobs = job_capacity(slots,op.routes.experts,8);
        routed_stream<Pair,Phase::Group><<<dim3(tiles,jobs),256,(Pair?2:1)*8*132*4,st>>>(op,q,nullptr);
    }
}
} // namespace hdlab::fitq20::prefill
