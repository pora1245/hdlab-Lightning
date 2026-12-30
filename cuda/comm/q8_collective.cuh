// SPDX-License-Identifier: Apache-2.0
// Adapted from pcie_ar/pcie.cu (block-64 pack, one-shot CE and retirement),
// ce_gap.cuh (peer copies), and the cut-through neighbour ring patch.
#pragma once
#include "comm/tp_fused.cuh"
#include "comm/q8_encode.cuh"
#include "epilogue/mhc_post.cuh"

namespace hdlab::comm::rows {
using BF = __nv_bfloat16;
using Q8 = Q8Transport;

// FITQ hands off an already accumulated routed FP32 row. Keep this add in
// registers through packing. DP owners have disjoint contiguous row ranges.
template<bool Weighted = false>
__device__ __forceinline__ float4 sum4(const TpFusedArgs& a, const float* partial, size_t i, unsigned row, unsigned width) {
    if (a.gather && (row < a.owned_begin || row >= a.owned_end)) return {};
    float4 x = partial ? reinterpret_cast<const float4*>(partial)[i / 4] : float4{};
    if constexpr (Weighted) x = a.slots.weighted(i,row,width,a.slot_weights);
    else if (a.slots.values) x = a.slots.sum(i, row, width);
    if (a.addend) {
        const uint2 raw = reinterpret_cast<const uint2*>(a.addend)[i / 4];
        const auto u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const auto v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        x.x += u.x; x.y += u.y; x.z += v.x; x.w += v.y;
        if (!Weighted && a.slots.values) x = epilogue::MoeSlots::rounded(x);
    }
    return x;
}

__device__ __forceinline__ float4 unpack(Packet p) {
    auto at = [&](int sh) { return float(int8_t(p.data >> sh)) * p.scale; };
    return {at(0), at(8), at(16), at(24)};
}
__device__ __forceinline__ float4 plus(float4 x, float4 y) {
    return {x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w};
}
__device__ __forceinline__ bool invalid(float4 x) {
    return !isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) || !isfinite(x.w);
}

// A single aligned nonzero word is both payload and signal. Biased INT8
// codes cannot contain zero. For BF16 pairs reserve +0,+0 and send -0,-0.
// Poll local L2 only. No flag can overtake a partial packet across PCIe.
__device__ __forceinline__ unsigned take(unsigned* p, unsigned polls, bool& bad) {
    unsigned v;
    do {
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        if (v) {
            asm volatile("st.volatile.global.u32 [%0], 0;" :: "l"(p) : "memory");
            return v;
        }
    } while (--polls);
    bad = true;
    return 0;
}
__device__ __forceinline__ void send(unsigned* p, unsigned v) {
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned pair_bits(float x, float y) {
    const auto bf = __floats2bfloat162_rn(x, y);
    const auto bits = *reinterpret_cast<const unsigned*>(&bf);
    return bits ? bits : 0x80008000u;
}
__device__ __forceinline__ float4 pairs(unsigned lo, unsigned hi) {
    auto a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lo));
    auto b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hi));
    return {a.x, a.y, b.x, b.y};
}

// A resident CTA takes the next logical tile before polling. This avoids
// relying on identical block scheduling (or full grid residency) on peers.
// Epoch parity selects a clean bank: the following exchange cannot finish
// until the predecessor started it after draining the previous launch.
// A vector PCIe store is not an atomic publication. Every biased
// payload word is nonzero, so tolerate torn reads until all four arrive.
__device__ __forceinline__ uint4 take4(unsigned* p, unsigned polls, bool& bad) {
    uint4 q;
    do {
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "l"(p) : "memory");
        if (q.x && q.y && q.z && q.w) {
            asm volatile("st.volatile.global.v4.u32 [%0], {0,0,0,0};" :: "l"(p) : "memory");
            return q;
        }
    } while (--polls);
    bad = true;
    return {};
}

#include "comm/bf16_decode_ring.cuh"

template<bool Multi = false, bool Vector = false, bool Weighted = false>
__global__ void __launch_bounds__(256, 2) true_ring_mhc(
    const __grid_constant__ TpFusedRing ring, unsigned rank, uint64_t eager,
    const float* partial, const __grid_constant__ TpFusedArgs a, unsigned polls) {
    __shared__ unsigned index;
    const unsigned t = threadIdx.x, peers = ring.tp_size, width = ring.width;
    if (!t) index = atomicInc(&ring.q8.control[rank]->next_tile, gridDim.x * gridDim.y - 1);
    __syncthreads();
    const unsigned row = index / gridDim.y, stripe = index % gridDim.y;
    const unsigned first = stripe * Q8::tile, end = min(width, first + Q8::tile);
    const size_t bank = (a.epoch(eager) & 1) * ring.q8.ring_words(width, peers);
    const size_t offset = bank + size_t(index) * Q8::tile_words(peers);
    unsigned* rx = ring.q8.scratch[rank] + offset;
    unsigned* tx = ring.q8.scratch[(rank + 1) % peers] + offset;
    const unsigned chunk = Q8::stage_blocks(peers) * 16;
    const unsigned n = (end - first) / 4;
    const size_t base = size_t(row) * width + first;
    extern __shared__ __align__(16) float mix[];
    auto* dest = reinterpret_cast<float4*>(mix + first);
    bool bad = false;
    // Stage zero pushes chunk rank-1. A single neighbour can exchange the
    // entire row in both directions and omit the redundant return hop.
    const unsigned c0 = (rank + peers - 1) % peers;
    const unsigned v = peers == 2 ? t : c0 * chunk + t;
    const bool live = t < chunk && v < n;
    float4 x = live ? sum4<Weighted>(a, partial, base + 4 * v, row, width) : float4{};
    bad |= invalid(x);
    // TP2 DP has exactly one producer per row. Preserve local Q8 rounding
    // so both ranks feed identical BF16 inputs into the residual update.
    const bool gather = peers == 2 && a.gather;
    const bool owned = row >= a.owned_begin && row < a.owned_end;
    const bool push = !gather || owned, pull = !gather || !owned;
    const auto packet = encode(x);
    if constexpr (Multi) {
        // Coalesce the first hop's strided scale writes into a single
        // contiguous warp store. Tail chunks publish only live blocks.
        __shared__ unsigned scales[Q8::tile / Q8::block];
        if (live) {
            if constexpr (!Vector) if (push) send(tx + t, packet.data ^ 0x80808080u);
            if (!(t & 15)) scales[t/16] = __float_as_uint(packet.scale);
        }
        __shared__ __align__(16) unsigned payload[Vector ? Q8::tile/4 : 1];
        if constexpr (Vector) payload[t] = packet.data ^ 0x80808080u;
        __syncthreads();
        const unsigned start = peers == 2 ? 0 : c0*chunk;
        if constexpr (Vector) {
            if (push && 4*t < chunk && start+4*t < n) {
                const auto q = reinterpret_cast<const uint4*>(payload)[t];
                asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                    :: "l"(tx+4*t),"r"(q.x),"r"(q.y),"r"(q.z),"r"(q.w) : "memory");
            }
        }
        if (push && t < chunk/16 && start + 16*t < n) send(tx + chunk + t, scales[t]);
    } else {
        if (live && push) {
            send(tx + t, packet.data ^ 0x80808080u);
            if (!(t & 15)) send(tx + chunk + t / 16, __float_as_uint(packet.scale));
        }
        __syncthreads();
    }
    for (unsigned s = 1; s < peers; ++s) {
        const unsigned c = (rank + 2 * peers - 1 - s) % peers;
        const unsigned j = peers == 2 ? t : c * chunk + t;
        const bool active = t < chunk && j < n;
        auto* in = rx + (s - 1) * (2 * chunk);
        float4 r{};
        if (s == 1 && pull) {
            unsigned scale = 0;
            if (active && !(t & 15)) scale = take(in + chunk + t / 16, polls, bad);
            scale = __shfl_sync(0xffffffff, scale, 0, 16);
            if constexpr (Vector) {
                __shared__ __align__(16) unsigned recv[Q8::tile/4];
                const unsigned start = peers == 2 ? 0 : c*chunk;
                if (4*t < chunk && start+4*t < n)
                    reinterpret_cast<uint4*>(recv)[t] = take4(in+4*t,polls,bad);
                __syncthreads();
                if (active) r = unpack({recv[t] ^ 0x80808080u,__uint_as_float(scale)});
            } else if (active) r = unpack({take(in + t, polls, bad) ^ 0x80808080u, __uint_as_float(scale)});
        } else if (s > 1 && active) {
            const unsigned lo = take(in + 2*t, polls, bad);
            const unsigned hi = take(in + 2*t + 1, polls, bad);
            r = pairs(lo, hi);
        }
        if (active) {
            const auto local = peers == 2 ? unpack(packet) : sum4<Weighted>(a, partial, base + 4 * j, row, width);
            r = plus(local, r);
            if (peers == 2) dest[j] = r;
            else {
                auto* out = tx + s * (2 * chunk);
                const unsigned lo = pair_bits(r.x, r.y), hi = pair_bits(r.z, r.w);
                send(out + 2*t, lo);
                send(out + 2*t + 1, hi);
                if (s == peers - 1) dest[j] = pairs(lo, hi);
            }
        }
    }
    // All-gather the completed BF16 chunks unchanged, including the tail.
    if (peers > 2 && t < chunk) {
        for (unsigned s = 0; s < peers - 1; ++s) {
            const unsigned j = ((rank + 2 * peers - 1 - s) % peers) * chunk + t;
            if (j >= n) continue;
            auto* in = rx + (peers - 1 + s) * (2 * chunk);
            const unsigned lo = take(in + 2*t, polls, bad);
            const unsigned hi = take(in + 2*t + 1, polls, bad);
            dest[j] = pairs(lo, hi);
            if (s + 2 < peers) {
                auto* out = tx + (peers + s) * (2 * chunk);
                send(out + 2*t, lo);
                send(out + 2*t + 1, hi);
            }
        }
    }
    if (__syncthreads_or(bad)) return abort_group(ring);
    auto read = [&](unsigned d) { return mix[d]; };
    const bool ok = a.activation ? epilogue::MhcPost<true,Multi>::apply(a, width, read, first, end, row, stripe)
                                 : epilogue::MhcPost<false,Multi>::apply(a, width, read, first, end, row, stripe);
    if (!ok) abort_group(ring);
}

__device__ __forceinline__ bool await_ce(uint64_t& flag, uint64_t gen, unsigned polls) {
    if (!gen) return true;
    do {
        if (SystemWord<uint64_t>(flag).load(cuda::memory_order_acquire) >= gen) return true;
        __nanosleep(64);
    } while (--polls);
    return false;
}

// The sender never overwrites a peer landing slot until all consumers of
// the previous CE epoch have retired. The local pack may overlap this wait.
__global__ void q8_moe_sum_pack(const __grid_constant__ TpFusedRing ring, unsigned rank,
                                const float* partial, const __grid_constant__ TpFusedArgs a,
                                unsigned* dst, unsigned polls, unsigned first, unsigned end, const float* weights) {
    const unsigned row = blockIdx.y;
    const unsigned d = first + blockIdx.x * Q8::tile + threadIdx.x * 4;
    const size_t i = size_t(row) * ring.width + d;
    float4 x{};
    if (d<end) {
        if (weights) {
            x=a.slots.weighted(i,row,ring.width,weights);
            auto* v=static_cast<const BF*>(a.addend)+i;
            x.x+=float(v[0]); x.y+=float(v[1]); x.z+=float(v[2]); x.w+=float(v[3]);
        } else x=sum4(a,partial,i,row,ring.width);
    }
    const Packet pack = encode(x);
    if (d < end) {
        const auto at = ce_index(a.rows,ring.width,row,d);
        dst[at.data] = pack.data;
        if (!(d % Q8::block)) dst[at.scale] = __float_as_uint(pack.scale);
    }
    bool bad = invalid(x);
    if (!first && !blockIdx.x && !row) {
        auto& local = *ring.q8.control[rank];
        const auto gen = local.generation;
        if (threadIdx.x < ring.tp_size && threadIdx.x != rank)
            bad |= !await_ce(local.retired[threadIdx.x], gen, polls);
        __syncthreads();
        if (!threadIdx.x) local.generation = gen + 1;
    }
    if (__syncthreads_or(bad)) abort_group(ring);
}

__global__ void q8_sync_scatter(const __grid_constant__ TpFusedRing ring, unsigned rank, unsigned polls) {
    auto& local = *ring.q8.control[rank];
    const unsigned p = threadIdx.x;
    const uint64_t gen = local.generation;
    bool bad = false;
    if (p < ring.tp_size && p != rank) {
        SystemWord<uint64_t>(ring.q8.control[p]->ready[rank]).store(gen, cuda::memory_order_release);
        bad = !await_ce(local.ready[p], gen, polls);
    }
    if (__syncthreads_or(bad)) abort_group(ring);
}

// CE has one CTA per row. Two adjacent words share a block-64 scale.
// Read through L2 even on replay. Odd pitches can occur for a 64-col tail.
struct CeRead {
    const unsigned* slots;
    size_t pitch;
    unsigned rows, width, row, peers;

    __device__ __forceinline__ uint4 packet(unsigned d) const {
        const auto at = ce_index(rows,width,row,d);
        float4 lo{}, hi{};
        for (unsigned p = 0; p < peers; ++p) {
            const auto* src = slots + p*pitch;
            const auto* data = src + at.data;
            const uint2 q = !(uintptr_t(data) & 7) ? __ldcg(reinterpret_cast<const uint2*>(data))
                                                   : make_uint2(__ldcg(data), __ldcg(data+1));
            const float scale = __uint_as_float(__ldcg(src + at.scale));
            lo = plus(lo, unpack({q.x,scale}));
            hi = plus(hi, unpack({q.y,scale}));
        }
        auto bits = [](float x, float y) {
            const auto pair = __floats2bfloat162_rn(x,y);
            return *reinterpret_cast<const unsigned*>(&pair);
        };
        return make_uint4(bits(lo.x,lo.y), bits(lo.z,lo.w), bits(hi.x,hi.y), bits(hi.z,hi.w));
    }
    __device__ __forceinline__ float operator()(unsigned d) const {
        const auto at = ce_index(rows,width,row,d);
        float acc = 0;
        for (unsigned p = 0; p < peers; ++p) {
            const auto* src = slots + p*pitch;
            const float scale = __uint_as_float(__ldcg(src + at.scale));
            acc += float(int8_t(__ldcg(src + at.data) >> (8*(d%4)))) * scale;
        }
        return acc;
    }
};

__global__ void __maxnreg__(96) q8_unpack_mhc_signal(
    const __grid_constant__ TpFusedRing ring, unsigned rank, const __grid_constant__ TpFusedArgs a,
    const unsigned* slots, size_t pitch) {
    const unsigned row = blockIdx.x, width = ring.width, t = threadIdx.x;
    const CeRead read{slots, pitch, a.rows, width, row, ring.tp_size};
    const bool ok = a.activation ? epilogue::MhcPost<true, false, true>::apply(a, width, read, 0, width)
                                 : epilogue::MhcPost<false, false, true>::apply(a, width, read, 0, width);
    if (!ok) abort_group(ring);
    __syncthreads();
    __shared__ bool last;
    auto& local = *ring.q8.control[rank];
    if (!t) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(local.arrived);
        last = count.fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1;
        if (last) count.store(0, cuda::memory_order_release);
    }
    __syncthreads();
    if (last && t < ring.tp_size && t != rank)
        SystemWord<uint64_t>(ring.q8.control[t]->retired[rank]).store(local.generation, cuda::memory_order_release);
}

inline cudaError_t send_columns(const TpFusedRing& ring, unsigned rank, const float* partial,
                                const TpFusedArgs& a, cudaStream_t compute, cudaStream_t copy,
                                cudaEvent_t packed, unsigned polls, unsigned first, unsigned end,
                                const float* weights=nullptr, bool encoded=false) {
    const size_t pitch = Q8::bytes(size_t(ring.q8.capacity)*ring.width)/sizeof(unsigned);
    const size_t base = 2*ring.q8.ring_words(ring.width,ring.tp_size) + rank*pitch;
    auto* src = ring.q8.scratch[rank] + base;
    // A direct producer has filled the local wire. The empty first
    // tile retains the previous-epoch retirement handshake before DMA.
    if (!encoded || !first)
        q8_moe_sum_pack<<<encoded ? dim3(1) : dim3(Q8::tiles(end-first),a.rows),256,0,compute>>>(
            ring,rank,partial,a,src,polls,first,encoded ? 0 : end,weights);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    if (packed) {
        if ((rc = cudaEventRecord(packed,compute)) != cudaSuccess) return rc;
        if ((rc = cudaStreamWaitEvent(copy,packed,0)) != cudaSuccess) return rc;
    }
    const size_t offset = Q8::bytes(size_t(a.rows)*first)/sizeof(unsigned);
    for (unsigned step = 1; step < ring.tp_size; ++step) {
        const unsigned p = (rank+step)%ring.tp_size;
        auto* dst = ring.q8.scratch[p] + base;
        rc = cudaMemcpyAsync(dst+offset,src+offset,Q8::bytes(size_t(a.rows)*(end-first)),
                             cudaMemcpyDeviceToDevice,copy);
        if (rc != cudaSuccess) return rc;
    }
    return cudaSuccess;
}

inline cudaError_t launch_q8(const TpFusedRing& ring, unsigned rank, uint64_t epoch,
                             const float* partial, const TpFusedArgs& a, cudaStream_t stream,
                             unsigned polls, cudaEvent_t ready, cudaEvent_t join, bool vector_ring, cudaEvent_t ce_done) {
    const unsigned width = ring.width, peers = ring.tp_size;
    if (!polls || !a.residual || width % Q8::block || !a.completed || !a.moments ||
        (a.gather && (a.owned_begin > a.owned_end || a.owned_end > a.rows)) ||
        (reinterpret_cast<uintptr_t>(partial) & 15) || (reinterpret_cast<uintptr_t>(a.addend) & 7))
        return cudaErrorInvalidValue;
    for (unsigned p = 0; p < peers; ++p)
        if (!ring.q8.control[p] || !ring.q8.scratch[p]) return cudaErrorInvalidValue;
    const auto smem = width * sizeof(float);
    cudaError_t rc;
    if (a.rows < Q8::ce_rows) {
        if (Q8::tiles(width) > ring.stripes || a.rows > ring.capacity) return cudaErrorInvalidValue;
        if (join && (rc = cudaStreamWaitEvent(stream, join, 0)) != cudaSuccess) return rc;
        const dim3 grid(a.rows,Q8::tiles(width));
        static_assert(TpFusedRing::stripes <= 32);
        // stage_blocks, tile_words and both banks are multiples of four
        // words. Arbitrary callers may supply a misaligned scratch base.
        bool vector = vector_ring && a.rows > 1 && grid.y > 1;
        for (unsigned p=0; p<peers; ++p) vector &= !(uintptr_t(ring.q8.scratch[p]) & 15);
        if (a.raw_decode && peers == 2 && a.rows <= 2 && !a.gather && !a.slots.values &&
            grid.y > 1 && !(width%128) && (!a.activation || a.weighted_sum) &&
            !((uintptr_t(a.residual)|uintptr_t(a.activation)|uintptr_t(a.norm))&7) &&
            !((uintptr_t(ring.q8.scratch[0])|uintptr_t(ring.q8.scratch[1]))&15))
            true_ring_mhc_bf16<<<grid,256,0,stream>>>(ring,rank,epoch,partial,a,polls);
        else if (a.slot_weights) {
            // The stream producer hands off aligned, full tiles only.
            if (!vector) return cudaErrorInvalidValue;
            true_ring_mhc<true,true,true><<<grid,256,smem,stream>>>(ring,rank,epoch,partial,a,polls);
        } else if (vector)
            true_ring_mhc<true,true><<<grid, 256, smem, stream>>>(ring, rank, epoch, partial, a, polls);
        else if (a.rows > 1 && a.rows <= 32 && grid.y > 1)
            true_ring_mhc<true><<<grid, 256, smem, stream>>>(ring, rank, epoch, partial, a, polls);
        else
            true_ring_mhc<<<grid, 256, smem, stream>>>(ring, rank, epoch, partial, a, polls);
        if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        return ready ? cudaEventRecord(ready, stream) : cudaSuccess;
    }
    const size_t pitch = Q8::bytes(size_t(ring.q8.capacity) * width) / sizeof(unsigned);
    const size_t prefix = 2 * ring.q8.ring_words(width, peers);
    auto* slots = ring.q8.scratch[rank] + prefix;
    if (!a.ce_prepacked) {
        rc = send_columns(ring,rank,partial,a,stream,stream,nullptr,polls,0,width);
        if (rc != cudaSuccess) return rc;
    } else {
        // All packs precede done. Capture its record before publishing ready
        // or permitting the next generation on this same compute stream.
        if (!ce_done) return cudaErrorInvalidValue;
        if ((rc = cudaStreamWaitEvent(stream, ce_done, 0)) != cudaSuccess) return rc;
    }
    q8_sync_scatter<<<1, 32, 0, stream>>>(ring, rank, polls);
    if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
    if (ready && (rc = cudaEventRecord(ready, stream)) != cudaSuccess) return rc;
    if (join && (rc = cudaStreamWaitEvent(stream, join, 0)) != cudaSuccess) return rc;
    q8_unpack_mhc_signal<<<a.rows, 256, a.activation ? smem : 0, stream>>>(ring, rank, a, slots, pitch);
    return cudaGetLastError();
}
} // namespace hdlab::comm::rows
