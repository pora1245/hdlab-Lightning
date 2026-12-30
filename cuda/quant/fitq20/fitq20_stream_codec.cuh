// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included in fitq20::gpu. Each K64 half starts at a packet boundary.
// The shared variant consumes the same cyclic packet layout as the direct
// reader, including fractional formats and the final wrap to packet zero.
template<Code C, bool Staged>
struct StreamCodec {
    static constexpr unsigned half_bytes = sm80::chunk_k_bytes<C>(32);
    sm80::SlicePlan<C> plan;
    __device__ StreamCodec() { plan.init(threadIdx.x/32, 32*sm80::packet_bytes<C>()); }

    __device__ __forceinline__ void unpack(const uint8_t* src, unsigned (&lo)[4], unsigned (&hi)[4]) const {
        src += threadIdx.x%32 * sm80::packet_bytes<C>();
        const auto s = sm80::load_slice_fast<C,Staged>(src,plan);
        sm80::decode_slice_mma<C>(s,threadIdx.x/32,plan.sh,lo,hi);
    }
};
