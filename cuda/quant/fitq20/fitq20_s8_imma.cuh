// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "core/int8_mma.cuh"

namespace hdlab::fitq20::prefill::s8 {
// All operands are row-major [rows,K]. Four 16B packets per line.
// XOR the two low bits of the row pair into the packet index so every
// ldmatrix group of eight rows visits eight different banks of 16 bytes.
__device__ __forceinline__ unsigned packet(unsigned row, unsigned col) {
    return row*4 + (col ^ ((row>>1)&3));
}
__device__ __forceinline__ uint4 fragment(unsigned addr) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr));
    return v;
}
__device__ __forceinline__ void copy16(unsigned dst, const int8_t* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst),"l"(src) : "memory");
}

// Pure K32 fragment issue. Packed and expanded producers use exactly
// the same accumulator mapping. The caller owns the publication barrier.
template<bool Swizzle = false>
__device__ __forceinline__ void mma_strip(int (&d)[2][8][4], unsigned lhs, unsigned rhs) {
    uint4 left[2];
    #pragma unroll
    for (unsigned i=0; i<2; ++i) left[i]=fragment(lhs+1024*i);
    #pragma unroll
    for (unsigned j=0; j<4; ++j) {
        const uint4 right=fragment((rhs+1024*j) ^ (Swizzle ? 64*(j%2) : 0));
        #pragma unroll
        for (unsigned i=0; i<2; ++i) {
            const auto v=left[i];
            row8::mma_m16n8k32_s8(d[i][2*j],v.x,v.y,v.z,v.w,right.x,right.y);
            row8::mma_m16n8k32_s8(d[i][2*j+1],v.x,v.y,v.z,v.w,right.z,right.w);
        }
    }
}

struct Tile {
    const int8_t *x, *w, *up;
    unsigned k, rows;
};
template<bool Pair, unsigned Stages = Pair ? 2 : 3>
struct Panel {
    static constexpr unsigned M = Pair ? 64 : 128, N = Pair ? 256 : 128;
    static constexpr unsigned bytes = (M+N)*64;
    union {
        uint4 stage[Stages][bytes/16];
        int rows[Pair ? 2 : 1][32][132];
    };
};

template<bool Pair, unsigned M, unsigned Warps, class Storage, class Finish>
__device__ __forceinline__ void transpose(Storage& s, unsigned rows, unsigned wm, unsigned wn,
                                          int (&d)[2][8][4], const Finish& finish) {
    const unsigned warp=(threadIdx.x/32)%Warps, lane=threadIdx.x%32;
    // Transpose in strips. Each warp then owns all columns of one RHT
    // block. Never expose the integer accumulator outside the CTA.
    #pragma unroll
    for (unsigned strip=0; strip<M/32; ++strip) {
        if (strip*32>=rows) break;
        if (wm==strip) {
            #pragma unroll
            for (unsigned i=0; i<2; ++i)
                #pragma unroll
                for (unsigned j=0; j<8; ++j) {
                    const unsigned col=(wn%2)*64+8*j+2*(lane%4);
                    int* z=&s.rows[wn/2][i*16+lane/4][col];
                    *reinterpret_cast<int2*>(z)=make_int2(d[i][j][0],d[i][j][1]);
                    *reinterpret_cast<int2*>(z+8*132)=make_int2(d[i][j][2],d[i][j][3]);
                }
        }
        __syncthreads();
        #pragma unroll 1
        for (unsigned rr=warp; rr<32 && strip*32+rr<rows; rr+=Warps) {
            const int4 v=reinterpret_cast<const int4*>(s.rows[0][rr])[lane];
            int4 other{};
            if constexpr (Pair) other=reinterpret_cast<const int4*>(s.rows[1][rr])[lane];
            finish(strip*32+rr,v,other);
        }
        __syncthreads();
    }
}

// A warp computes 32 rows by 64 columns. Four x4 loads supply the
// 8-column B operands, two supply the 16-row A operands, per K32.
// One barrier per K64 both publishes
// the next panel and retires readers of the panel about to be overwritten.
template<bool Pair, unsigned Stages, class Finish>
__device__ __forceinline__ void product(Panel<Pair,Stages>& s, Tile t, const Finish& finish) {
    using P = Panel<Pair,Stages>;
    constexpr unsigned M = P::M, N = P::N;
    const unsigned tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const unsigned wm=warp/(N/64), wn=warp%(N/64);
    const unsigned r=tid/4, byte=16*(tid%4), stride=t.k;
    const unsigned base=__cvta_generic_to_shared(&s.stage[0][0]);
    const unsigned dst=base+16*packet(r,tid%4);
    const auto* a=t.x+size_t(min(r,t.rows-1))*stride+byte;
    const auto* a1=t.x+size_t(min(r+64,t.rows-1))*stride+byte;
    const auto* b=t.w+size_t(r)*stride+byte;
    const auto* u=Pair ? t.up+size_t(r)*stride+byte : nullptr;
    auto issue = [&](unsigned Stage,unsigned k) {
        const unsigned p=dst + Stage*P::bytes;
        copy16(p,a+k);
        if constexpr (!Pair) copy16(p+4096,a1+k);
        copy16(p+64*M,b+k);
        copy16(p+64*M+4096,b+64*stride+k);
        if constexpr (Pair) {
            copy16(p+64*M+8192,u+k);
            copy16(p+64*M+12288,u+64*stride+k);
        }
    };
    int d[2][8][4]{};
    // A is ordered (row0,K0),(row8,K0),(row0,K16),(row8,K16).
    // For B put both halves of each N8 in adjacent registers so IMMA
    // consumes LDSM results directly, without a register permutation.
    const unsigned left_addr=base+16*packet(lane%16,lane/16)+64*wm*32;
    const unsigned right_addr=base+16*packet(lane%8+8*(lane/16),(lane/8)%2)+64*(M+wn*64);
    auto consume = [&](unsigned Stage) {
        #pragma unroll
        for (unsigned h=0; h<2; ++h) {
            const unsigned lhs=(left_addr ^ (h*32))+Stage*P::bytes;
            const unsigned rhs=(right_addr ^ (h*32))+Stage*P::bytes;
            mma_strip(d,lhs,rhs);
        }
    };
    #pragma unroll
    for (unsigned i=0; i<Stages-1; ++i) {
        issue(i,i*64);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    unsigned cur=0;
    #pragma unroll 1
    for (unsigned k=0; k<stride; k+=64) {
        const unsigned next=k+64*(Stages-1);
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
        __syncthreads();
        if (next<stride) issue(cur ? cur-1 : Stages-1,next);
        asm volatile("cp.async.commit_group;" ::: "memory");
        consume(cur);
        cur=cur==Stages-1 ? 0 : cur+1;
    }
    __syncthreads();
    transpose<Pair,M,8>(s,t.rows,wm,wn,d,finish);
}

template<unsigned Stages, class Batch, class Finish>
__global__ __launch_bounds__(256,2)
void dense_s8_imma(const __grid_constant__ Batch batch, const int8_t* weights) {
    __shared__ Panel<false,Stages> s;
    const auto& g=batch.group[blockIdx.z];
    const auto& w=g.weight;
    const auto& a=batch.a[blockIdx.z];
    const unsigned row=128*blockIdx.y, col=128*blockIdx.x;
    product(s,{a.xq+size_t(row)*w.cols,weights+(size_t(blockIdx.z)*w.rows+col)*w.cols,
               nullptr,w.cols,min(128u,a.rows-row)},Finish{&g,&a,row,col});
}
} // namespace hdlab::fitq20::prefill::s8
