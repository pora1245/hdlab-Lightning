#include "collective_sm80.cuh"

#ifdef __CUDACC__
#include <algorithm>

namespace hdlab::comm::detail {
namespace {
constexpr uint32_t threads = 256;
constexpr uint32_t warps = threads / 32;

__global__ void acquire_ticket(const __grid_constant__ Batch b) { begin(b); }
__global__ void sync_phase(const __grid_constant__ Batch b, Phase phase) { barrier(b, phase); }

// A guarded UVA push on the copy stream keeps the bank choice on device.
// A queued transfer after a ticket failure must never write a peer bank.
__global__ void push_bank(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.send_words(); i += uint64_t(gridDim.x) * threads)
        send_item(b, x, i);
}

__global__ void unpack_bank(const __grid_constant__ Batch b, const __grid_constant__ Exchange x) {
    if (failed(b)) return;
    const uint64_t incoming = b.allgather() ? b.send_count : b.slots[b.rank]->incoming;
    if (x.received && !blockIdx.x && !threadIdx.x) *x.received = incoming;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.transfer_size(incoming); i += uint64_t(gridDim.x) * threads)
        receive_item(b, x, i);
}

__global__ void scatter(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.elements(); i += uint64_t(gridDim.x) * threads)
        send_float(b, i);
}

__global__ void local_reduce(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    for (uint64_t i = uint64_t(blockIdx.x) * threads + threadIdx.x;
         i < b.elements(); i += uint64_t(gridDim.x) * threads)
        sum_owned(b, i);
}

// One warp per row block. Both halves stay in registers through the max
// reduction. A tail never borrows elements from the next row.
__global__ void pack_block64_int8(const __grid_constant__ Batch b) {
    constexpr unsigned mask = 0xffffffffu;
    const unsigned lane = threadIdx.x % 32;
    if (__any_sync(mask, lane == 0 && failed(b))) return;
    auto* packed = b.bank<Block64>(b.rank);
    for (uint64_t k = uint64_t(blockIdx.x) * warps + threadIdx.x / 32;
         k < b.blocks(); k += uint64_t(gridDim.x) * warps) {
        const auto row = k / b.blocks_per_row();
        const auto col = (k % b.blocks_per_row()) * 64 + lane;
        const uint64_t i = row * b.op.columns + col;
        const float x = col < b.op.columns ? b.values[i] : 0.0f;
        const float y = col + 32 < b.op.columns ? b.values[i + 32] : 0.0f;
        if (__any_sync(mask, !finite(x) || !finite(y))) {
            if (lane == 0) fence_group(b);
            return;
        }
        float peak = fmaxf(magnitude(x), magnitude(y));
#pragma unroll
        for (int offset = 16; offset; offset /= 2)
            peak = fmaxf(peak, __shfl_xor_sync(mask, peak, offset));
        const float scale = block_scale(peak);
        const auto a = quantize(x, scale);
        const auto d = quantize(y, scale);
        if (lane == 0) packed[k].scale = scale;
        packed[k].codes[lane] = a;
        packed[k].codes[lane + 32] = d;
        if (uses_staging(b.count, b.path)) {
            auto& send = b.staging(b.rank)[k];
            if (lane == 0) send.scale = scale;
            send.codes[lane] = a;
            send.codes[lane + 32] = d;
        }
    }
}

__global__ void gather(const __grid_constant__ Batch b) {
    if (failed(b)) return;
    const uint64_t first = uint64_t(blockIdx.x) * threads + threadIdx.x;
    const uint64_t step = uint64_t(gridDim.x) * threads;
    if (b.path == Path::Bf16) {
        // Consume all four components of each aligned PCIe read. Ready
        // has already acquired the payload, which is immutable until Done.
        for (uint64_t i = first; 4 * i < b.elements(); i += step) {
            float sum[4]{};
            for (uint32_t src = 0; src < b.count; ++src) {
                const auto word = b.bank<uint64_t>(src)[i];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float x = widen(static_cast<uint16_t>(word >> (16 * j)));
                    sum[j] = src ? sum[j] + x : x;
                }
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                if (4 * i + j >= b.elements()) break;
                if (finite(sum[j])) b.values[4 * i + j] = sum[j];
                else fence_group(b);
            }
        }
        return;
    }
    for (uint64_t i = first; i < b.elements(); i += step) finish_element(b, i);
}

uint32_t grid(uint64_t count, uint32_t per_cta, uint32_t sms) {
    return static_cast<uint32_t>(std::min((count + per_cta - 1) / per_cta, uint64_t(sms) * 4));
}

bool handoff(cudaStream_t from, cudaStream_t to, void* event) {
    auto ready = static_cast<cudaEvent_t>(event);
    return cudaEventRecord(ready, from) == cudaSuccess &&
           cudaStreamWaitEvent(to, ready, 0) == cudaSuccess;
}

// The acquire on each peer's ready happens before the stream handoff. CE
// reads fixed send addresses and writes only private receive scratch. Even
// on a device timeout, queued copies cannot publish values or touch a bank.
bool pull_peers(const Batch& b, const int* ids, const RankBuffers& local, cudaStream_t compute) {
    auto copy = static_cast<cudaStream_t>(local.copy_stream);
    if (!handoff(compute, copy, local.pack_done)) return false;
    for (uint32_t src = 0; src < b.count; ++src) {
        if (src == b.rank) continue;
        if (cudaMemcpyPeerAsync(b.staging(src), ids[b.rank], b.payload(src, 2 + src),
                                ids[src], b.staging_bytes(), copy) != cudaSuccess)
            return false;
    }
    return handoff(copy, compute, local.copy_done);
}

bool launched() { return cudaGetLastError() == cudaSuccess; }
} // namespace

// Lazy kernel loading can synchronize the context while an earlier
// kernel is waiting for another rank. Resolve every entry before launch.
bool preload_kernels() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, acquire_ticket) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, sync_phase) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, push_bank) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, unpack_bank) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, scatter) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, local_reduce) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, pack_block64_int8) == cudaSuccess &&
           cudaFuncGetAttributes(&attr, gather) == cudaSuccess;
}

bool launch(const Batch& b, const Exchange& x, const int* ids, const RankBuffers& local, void* stream,
            uint32_t local_sms, uint32_t min_sms) {
    auto compute = static_cast<cudaStream_t>(stream);
    const auto shared_grid = grid(b.elements(), threads, min_sms);
    acquire_ticket<<<1, 1, 0, compute>>>(b);
    if (!launched()) return false;
    if (b.allgather()) {
        push_bank<<<grid(b.send_count, threads, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.exchange()) {
        if (b.send_count) {
            auto copy = static_cast<cudaStream_t>(local.copy_stream);
            if (!handoff(compute, copy, local.pack_done)) return false;
            const auto blocks = grid(b.send_words(), threads, local_sms);
            push_bank<<<blocks, threads, 0, copy>>>(b, x);
            if (!launched() || !handoff(copy, compute, local.copy_done)) return false;
        }
    } else if (b.path == Path::BlockInt8)
        pack_block64_int8<<<grid(b.blocks(), warps, local_sms), threads, 0, compute>>>(b);
    else
        scatter<<<shared_grid, threads, 0, compute>>>(b);
    if (!launched()) return false;
    sync_phase<<<1, 1, 0, compute>>>(b, Phase::Ready);
    if (!launched()) return false;
    if (uses_staging(b.count, b.path)) {
        if (!pull_peers(b, ids, local, compute)) return false;
    } else if (b.path == Path::SplitFloat) {
        local_reduce<<<grid(b.elements(), threads, local_sms), threads, 0, compute>>>(b);
        if (!launched()) return false;
        sync_phase<<<1, 1, 0, compute>>>(b, Phase::Sums);
        if (!launched()) return false;
    }
    if (b.allgather()) {
        unpack_bank<<<grid(b.send_count, threads, local_sms), threads, 0, compute>>>(b, x);
    } else if (b.exchange()) {
        // Publish the count even when both lists are empty.
        const auto blocks = grid(b.transfer_size(b.recv_capacity), threads, local_sms);
        unpack_bank<<<std::max(1u, blocks), threads, 0, compute>>>(b, x);
    } else {
        // On a three-way PCIe group, too many simultaneous peer reads
        // congest the links. Four CTAs gave the best latency in the soak.
        const auto blocks = b.path == Path::Bf16 && b.count == Tp3BlockInt8::rank_count
            ? std::min(4u, shared_grid) : shared_grid;
        gather<<<blocks, threads, 0, compute>>>(b);
    }
    if (!launched()) return false;
    sync_phase<<<1, 1, 0, compute>>>(b, Phase::Done);
    return launched();
}

} // namespace hdlab::comm::detail
#endif
