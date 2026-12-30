// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace hdlab::comm {
enum class RowWire : uint8_t { Float, Bf16, Q8 };
constexpr size_t row_payload_bytes(RowWire wire, unsigned width) {
    return wire == RowWire::Q8 ? width + sizeof(float) * (width / 32) :
           wire == RowWire::Bf16 ? 2ull * width : 4ull * width;
}
} // namespace hdlab::comm

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda/atomic>
namespace hdlab::comm::rows {
template<class T> using SystemWord = cuda::atomic_ref<T, cuda::thread_scope_system>;

template<class Ring>
__device__ __forceinline__ void abort_group(const Ring& ring) {
    if (!threadIdx.x)
        for (unsigned p = 0; p < ring.tp_size; ++p)
            SystemWord<uint32_t>(*ring.local_abort[p]).store(1, cuda::memory_order_release);
}

// A source cannot lap an unfinished consumer in this four-bank protocol.
// Each stripe publishes its own completion. All polls are local.
template<class Ring, class Args>
__global__ void push_rows(const __grid_constant__ Ring ring, unsigned rank, uint64_t epoch,
                          const float* partial, const __grid_constant__ Args a) {
    epoch = a.epoch(epoch);
    const unsigned row = blockIdx.y, t = threadIdx.x;
    const size_t i = ring.index(epoch, rank, row);
    const size_t flag = i * Ring::stripes + blockIdx.x;
    bool bad = false;
    if (!t) {
        bad = SystemWord<uint32_t>(*ring.local_abort[rank]).load(cuda::memory_order_acquire) ||
              SystemWord<uint64_t>(ring.ready[rank][flag]).load(cuda::memory_order_relaxed) >= epoch + 1;
    }
    if (__syncthreads_or(bad)) return abort_group(ring);
    if (a.wire == RowWire::Bf16 && !(ring.width % 8)) {
        const unsigned n = ring.width / 8;
        for (unsigned v = n * blockIdx.x / gridDim.x + t; v < n * (blockIdx.x + 1) / gridDim.x; v += blockDim.x) {
            uint4 pack{};
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                size_t src = size_t(row) * ring.width + 8 * v + j;
                float x = partial ? partial[src] : 0.f;
                if (a.addend) x += float(static_cast<const __nv_bfloat16*>(a.addend)[src]);
                bad |= !isfinite(x);
                reinterpret_cast<__nv_bfloat16*>(&pack)[j] = __float2bfloat16_rn(x);
            }
            for (unsigned p = 0; p < ring.tp_size; ++p)
                reinterpret_cast<uint4*>(ring.inbox[p] + i * ring.width)[v] = pack;
        }
    } else for (unsigned d = t; d < ring.width; d += blockDim.x) {
        const size_t src = size_t(row) * ring.width + d;
        float value = partial ? partial[src] : 0.f;
        if (a.addend) value += float(static_cast<const __nv_bfloat16*>(a.addend)[src]);
        bad |= !isfinite(value);
        // One warp owns a complete scale block. Leave FP32 bank spacing
        // unchanged so compact and reference epochs can safely alternate.
        float peak = fabsf(value);
        int q = 0;
        if (a.wire == RowWire::Q8) {
#pragma unroll
            for (int off = 16; off; off >>= 1)
                peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, off));
            if (peak > 0 && isfinite(peak)) q = __float2int_rn((value / peak) * 127.f);
        }
        for (unsigned p = 0; p < ring.tp_size; ++p) {
            float* dst = ring.inbox[p] + i * ring.width;
            if (a.wire == RowWire::Q8) {
                if (!(d % 32)) dst[d / 32] = peak / 127.f;
                reinterpret_cast<int8_t*>(dst + ring.width / 32)[d] = int8_t(q);
            } else if (a.wire == RowWire::Bf16) {
                reinterpret_cast<__nv_bfloat16*>(dst)[d] = __float2bfloat16_rn(value);
            } else dst[d] = value;
        }
    }
    // Each lane drains its own peer payload before the CTA elects the
    // publisher. A stripe has exactly one producer CTA and one ready word.
    // No CTA waits on another CTA or polls a remote address.
    __threadfence_system();
    if (__syncthreads_or(bad)) return abort_group(ring);
    if (!t)
        for (unsigned p = 0; p < ring.tp_size; ++p)
            SystemWord<uint64_t>(ring.ready[p][flag]).store(epoch + 1, cuda::memory_order_release);
}

template<class Ring>
__device__ __forceinline__ bool await_row(const Ring& ring, unsigned rank, uint64_t epoch,
                                         unsigned polls, unsigned stripes) {
    const unsigned p = gridDim.y == 1 ? threadIdx.x / stripes : threadIdx.x;
    if (p >= ring.tp_size) return true;
    const unsigned stripe = gridDim.y == 1 ? threadIdx.x % stripes : blockIdx.y;
    const auto i = ring.index(epoch, p, blockIdx.x) * Ring::stripes + stripe;
    SystemWord<uint64_t> flag(ring.ready[rank][i]);
    while (polls--) {
        if (SystemWord<uint32_t>(*ring.local_abort[rank]).load(cuda::memory_order_acquire)) return false;
        const uint64_t seen = flag.load(cuda::memory_order_acquire);
        if (seen >= epoch + 1) return seen == epoch + 1;
        __nanosleep(128);
    }
    return false;
}

template<class Ring>
__global__ void probe_ready(const __grid_constant__ Ring ring, unsigned rank, uint64_t epoch,
                            unsigned polls, unsigned stripes) {
    if (__syncthreads_or(!await_row(ring, rank, epoch, polls, stripes))) abort_group(ring);
}

template<class Epilogue, class Ring, class Args>
__global__ void fused_rows(const __grid_constant__ Ring ring, unsigned rank, uint64_t epoch,
                           const __grid_constant__ Args a, unsigned polls, unsigned stripes) {
    epoch = a.epoch(epoch);
    const unsigned width = ring.width;
    const size_t row = blockIdx.x;
    if (__syncthreads_or(!await_row(ring, rank, epoch, polls, stripes))) return abort_group(ring);
    // The vector path consumes only this stripe's local landing slots.
    // Its shared staging can be reused by the epilogue after the CTA fence.
    extern __shared__ float gathered[];
    unsigned first = 0, end = width;
    if (gridDim.y > 1) {
        first = width / 8 * blockIdx.y / stripes * 8;
        end = width / 8 * (blockIdx.y + 1) / stripes * 8;
        for (unsigned d = first + 8 * threadIdx.x; d < end; d += 8 * blockDim.x) {
            float v[8]{};
            for (unsigned p = 0; p < ring.tp_size; ++p) {
                const auto* src = ring.inbox[rank] + ring.index(epoch, p, row) * width;
                // Peer writes target local L2. Bypass any cached copy of a
                // previous epoch in this SM's L1 when reusing a bank.
                const uint4 packet = __ldcg(reinterpret_cast<const uint4*>(src) + d / 8);
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    v[j] += float(reinterpret_cast<const __nv_bfloat16*>(&packet)[j]);
            }
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) gathered[d + j] = v[j];
        }
        __syncthreads();
    }
    auto read = [&](unsigned d) {
        if (gridDim.y > 1) return gathered[d];
        float ar = 0;
        for (unsigned p = 0; p < ring.tp_size; ++p) {
            const float* src = ring.inbox[rank] + ring.index(epoch, p, row) * width;
            const float v = a.wire == RowWire::Q8
                ? src[d / 32] * float(reinterpret_cast<const int8_t*>(src + width / 32)[d])
                : a.wire == RowWire::Bf16 ? float(reinterpret_cast<const __nv_bfloat16*>(src)[d]) : src[d];
            ar = __fadd_rn(ar, v);
        }
        return ar;
    };
    if (!Epilogue::apply(a, width, read, first, end)) abort_group(ring);
}
} // namespace hdlab::comm::rows
#endif
