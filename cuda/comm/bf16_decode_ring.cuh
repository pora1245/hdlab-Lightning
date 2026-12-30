// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included in comm::rows. One lane owns four consecutive values through
// the mHC epilogue. Even lanes publish both halves of a uint4. Never use
// a vector store as a flag: take4 waits for all four nonzero words.
struct RegisterRow {
    float4 quad;
};

__global__ __launch_bounds__(256,2)
void true_ring_mhc_bf16(const __grid_constant__ TpFusedRing ring, unsigned rank, uint64_t eager,
                        const float* partial, const __grid_constant__ TpFusedArgs a, unsigned polls) {
    static_assert(Q8::tile == 256*4 && Q8::tile_words(2) >= Q8::tile/2);
    __shared__ unsigned index;
    const unsigned t=threadIdx.x, width=ring.width;
    if (!t) index=atomicInc(&ring.q8.control[rank]->next_tile,gridDim.x*gridDim.y-1);
    __syncthreads();
    const unsigned row=index/gridDim.y, stripe=index%gridDim.y;
    const unsigned first=stripe*Q8::tile, end=min(first+Q8::tile,width);
    const size_t offset=(a.epoch(eager)&1)*ring.q8.ring_words(width,2)+size_t(index)*Q8::tile_words(2);
    auto* tx=ring.q8.scratch[rank^1]+offset;
    auto* rx=ring.q8.scratch[rank]+offset;
    const unsigned d=first+4*t;
    float4 x=d<end ? sum4(a,partial,size_t(row)*width+d,row,width) : float4{};
    bool bad=invalid(x);
    const auto lo=pair_bits(x.x,x.y), hi=pair_bits(x.z,x.w);
    const auto next_lo=__shfl_xor_sync(~0u,lo,1), next_hi=__shfl_xor_sync(~0u,hi,1);
    uint4 packet{};
    if (!(t&1) && d<end) {
        asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(tx+2*t),"r"(lo),"r"(hi),"r"(next_lo),"r"(next_hi) : "memory");
        packet=take4(rx+2*t,polls,bad);
    }
    const unsigned other_lo=__shfl_xor_sync(~0u,packet.z,1);
    const unsigned other_hi=__shfl_xor_sync(~0u,packet.w,1);
    const auto peer=pairs(t&1 ? other_lo : packet.x,t&1 ? other_hi : packet.y);
    const auto value=plus(pairs(lo,hi),peer);
    if (__syncthreads_or(bad || invalid(value))) return abort_group(ring);
    const RegisterRow read{value};
    const bool ok=a.activation
        ? epilogue::MhcPost<true,true>::apply(a,width,read,first,end,row,stripe)
        : epilogue::MhcPost<false,true>::apply(a,width,read,first,end,row,stripe);
    if (!ok) abort_group(ring);
}
