// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_s8_imma.cuh"
#include "quant/fitq20/fitq20_grouped_prefill.cuh"
#include "quant/fitq20/fitq20_reuse_plan.hpp"

namespace hdlab::fitq20::prefill::s8 {
// Count both projections from the same slot histogram. No host count
// readback or per-code empty grids, including under stream capture.
template<unsigned Codes,class Routes>
__global__ void compact_jobs(Routes routes,DeviceQueue q,unsigned capacity) {
    __shared__ unsigned offsets[7][Codes],cursor;
    const unsigned t=threadIdx.x;
    if (!t) cursor=0;
    if (t<Codes) for (auto& group:offsets) group[t]=0;
    __syncthreads();
    for (unsigned e=t;e<routes.experts;e+=blockDim.x) {
        const unsigned n=q.counts[e];
        q.cursor[e]=atomicAdd(&cursor,n);
        if (!n) continue;
        for (unsigned p=0;p<2;++p) {
            const auto c=p ? routes.template code<false>(e) : routes.template code<true>(e);
            for (unsigned b=0;b<3+p;++b) {
                const unsigned count=bucket_jobs(n,128u<<p,b);
                if (count) atomicAdd(&offsets[p*3+b][c],count);
            }
        }
    }
    __syncthreads();
    if (t<2) {
        unsigned prefix=0;
        for (unsigned b=3*t;b<3+4*t;++b) {
            for (unsigned c=0;c<Codes;++c) {
                const unsigned n=offsets[b][c];
                offsets[b][c]=prefix;
                prefix+=n;
            }
            q.size[b]=prefix;
        }
    }
    __syncthreads();
    for (unsigned e=t;e<routes.experts;e+=blockDim.x) {
        const unsigned n=q.counts[e],first=q.cursor[e];
        if (!n) continue;
        for (unsigned p=0;p<2;++p) {
            const auto c=p ? routes.template code<false>(e) : routes.template code<true>(e);
            auto* jobs=q.jobs+p*capacity;
            const unsigned tile=128u<<p;
            for (unsigned b=0;b<3+p;++b) {
                const unsigned count=bucket_jobs(n,tile,b);
                if (!count) continue;
                const unsigned base=atomicAdd(&offsets[p*3+b][c],count);
                for (unsigned j=0;j<count;++j) {
                    const unsigned off=(32u<<b)==tile ? j*tile : n-n%tile;
                    jobs[base+j]={e,first+off,min(tile,n-off)};
                }
            }
        }
    }
}

template<unsigned T,unsigned P,unsigned Bytes>
union ReusePanel {
    struct {
        uint4 a[3][T*4];
        uint4 packed[2][P][Bytes/16];
        uint4 weights[2][P][512];
    } pipe;
    int rows[P][32][132];
};

__device__ __forceinline__ unsigned weight_packet(unsigned row,unsigned col) {
    return packet(row ^ ((row>>4)&1),col);
}

template<unsigned T,unsigned P,class Codec,class Input,class Finish>
__device__ __forceinline__ void reuse_product(ReusePanel<T,P,Codec::block_bytes/2>& s,
        const Codec& codec,const Input& x,const Finish& finish) {
    constexpr unsigned panel=Codec::block_bytes/2, threads=P*T*2, workers=threads/P;
    const unsigned bytes=codec.bytes;
    const unsigned tid=threadIdx.x%threads,warp=tid/32,lane=tid%32;
    const unsigned plane=tid/workers,worker=tid%workers;
    const unsigned wm=warp/(2*P),wn=warp%(2*P);
    const unsigned col=tid%4,row=tid/4,stride=x.cols;
    const auto* a=x.a.xq+size_t(x.row(row))*stride+16*col;
    const auto* a1=P==1 ? x.a.xq+size_t(x.row(row+T/2))*stride+16*col : nullptr;
    const auto* w=codec.data(plane);
    const unsigned adst=__cvta_generic_to_shared(&s.pipe.a[0][packet(row,col)]);
    const unsigned packed=__cvta_generic_to_shared(&s.pipe.packed[0][plane][0]);
    auto issue_a=[&](unsigned stage,unsigned step) {
        const unsigned addr=adst+64*T*stage;
        copy16(addr,a+64*step);
        if constexpr (P==1) copy16(addr+32*T,a1+64*step);
    };
    auto issue_w=[&](unsigned stage,unsigned step) {
        #pragma unroll
        for (unsigned i=worker;i<bytes/16;i+=workers)
            copy16(packed+stage*P*panel+16*i,reinterpret_cast<const int8_t*>(w)+size_t(step)*bytes+16*i);
    };
    const unsigned left=__cvta_generic_to_shared(&s.pipe.a[0][packet(lane%16,lane/16)])+wm*2048;
    const unsigned right=__cvta_generic_to_shared(
        &s.pipe.weights[0][wn/2][weight_packet(lane%8+8*(lane/16),(lane/8)%2)])+(wn%2)*4096;
    constexpr unsigned groups=(256+workers-1)/workers;
    typename Codec::Plan plans[groups];
    #pragma unroll
    for (unsigned i=0;i<groups;++i)
        codec.prepare(plans[i],(worker%256)/32+i*(workers/32));
    auto decode=[&](unsigned stage) {
        #pragma unroll
        for (unsigned i=0;i<groups && worker<256;++i) {
            unsigned lo[4],hi[4];
            const unsigned group=worker/32+i*(workers/32);
            codec.unpack(plans[i],reinterpret_cast<const uint8_t*>(s.pipe.packed[stage][plane]),group,lo,hi);
            const unsigned wr=lane/4*16+group*2;
            #pragma unroll
            for (unsigned r=0;r<2;++r)
                s.pipe.weights[stage][plane][weight_packet(wr+r,col)]=make_uint4(lo[r],lo[r+2],hi[r],hi[r+2]);
        }
    };
    int d[2][8][4]{};
    auto consume=[&](unsigned step) {
        if (wm*32<x.job.count) {
            const unsigned lhs=left+64*T*(step%3),rhs=right+P*8192*(step&1);
            mma_strip<true>(d,lhs,rhs);
            mma_strip<true>(d,lhs^32,rhs^32);
        }
    };
    const unsigned steps=stride/64;
    issue_a(0,0);
    issue_w(0,0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    // A[k+1] cannot alias A[k-1] while its ldmatrix readers are live.
    // Three A stages allow both copies to lead decode by one K64.
    #pragma unroll 1
    for (unsigned step=0;step<steps;++step) {
        const unsigned cur=step&1;
        if (step+1<steps) {
            issue_a((step+1)%3,step+1);
            issue_w(cur^1,step+1);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        decode(cur);
        if (step) consume(step-1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    consume(steps-1);
    __syncthreads();
    transpose<P==2,T,threads/32>(s,x.job.count,wm,wn,d,finish);
}

template<bool Pair,unsigned T,class Op>
__global__ __launch_bounds__(Op::threads,512/Op::threads)
void reuse_imma(const __grid_constant__ Op op,const __grid_constant__ DeviceQueue q) {
    extern __shared__ uint4 storage[];
    constexpr unsigned b=bucket(T);
    const unsigned first=b ? q.size[b-1] : 0;
    const unsigned tasks=(q.size[b]-first)*op.tiles;
    for (unsigned t=blockIdx.x;t<tasks;t+=gridDim.x) {
        op.run(storage,q.jobs[first+t/op.tiles],t%op.tiles,q.slots);
        __syncthreads();
    }
}
} // namespace hdlab::fitq20::prefill::s8
