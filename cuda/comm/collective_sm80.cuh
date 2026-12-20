#pragma once

#include "collective.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define COMM_DEVICE __device__ __forceinline__
#define COMM_HD __host__ __device__ __forceinline__
#else
#include <atomic>
#include <thread>
#define COMM_DEVICE inline
#define COMM_HD inline
#endif
#include <cstddef>

namespace hdlab::comm::detail {

struct Ticket {
    Collective op;
    Path path;
    Tp2Mode mode;
    uint32_t rank, count;
    uint64_t stride, offer, sums;
    uint64_t send_count, recv_capacity;
};

struct alignas(workspace_alignment) Header {
    DeviceSequence seq;
    uint32_t bank;
    uint64_t incoming;
    Ticket tickets[2];
};
static_assert(offsetof(Header, seq) == 0);

struct Batch {
    Header* slots[max_ranks];
    float* values;
    Collective op;
    uint64_t stride;
    uint32_t rank, count, polls;
    Path path;
    Tp2Mode mode;
    // Counts are pairs or heads per batch. Both bounds are equal for heads.
    uint64_t send_count{}, recv_capacity{};

    COMM_HD uint64_t elements() const { return uint64_t(op.rows) * op.columns; }
    COMM_HD uint64_t blocks_per_row() const { return (uint64_t(op.columns) + 63) / 64; }
    COMM_HD uint64_t blocks() const { return uint64_t(op.rows) * blocks_per_row(); }
    COMM_HD uint64_t split() const { return uint64_t(op.rows / 2) * op.columns; }
    COMM_HD bool exchange() const {
        return path == Path::TopkPairs || path == Path::HeadBf16 || path == Path::HeadFloat;
    }
    COMM_HD uint64_t transfer_size(uint64_t count) const {
        return path == Path::TopkPairs ? count : count * op.columns;
    }

    // Slots 0 and 1 are banks. TP4 additionally has one fixed CE slot per
    // source: our own send area and three private receive areas.
    COMM_HD unsigned char* payload(uint32_t owner, uint32_t slot) const {
        return reinterpret_cast<unsigned char*>(slots[owner]) + sizeof(Header) + slot * stride;
    }
    COMM_HD Block64* staging(uint32_t source) const {
        return reinterpret_cast<Block64*>(payload(rank, 2 + source));
    }
    template<class T> COMM_DEVICE T* bank(uint32_t owner) const {
        return reinterpret_cast<T*>(payload(owner, slots[rank]->bank));
    }
};

#ifdef __CUDACC__
template<class T> using Atomic = cuda::atomic_ref<T, cuda::thread_scope_system>;
#else
template<class T> using Atomic = std::atomic_ref<T>;
#endif

template<class T> COMM_DEVICE T load(T& word) {
#ifdef __CUDACC__
    return Atomic<T>(word).load(cuda::memory_order_acquire);
#else
    return Atomic<T>(word).load(std::memory_order_acquire);
#endif
}

COMM_DEVICE void publish(uint64_t& flag, uint64_t seq) {
#ifdef __CUDACC__
    DeviceSequence::publish(flag, seq);
#else
    Atomic<uint64_t>(flag).store(seq + 1, std::memory_order_release);
#endif
}

COMM_DEVICE bool failed(const Batch& b) {
    return load(b.slots[b.rank]->seq.error) != 0;
}

COMM_DEVICE bool fence_group(const Batch& b) {
    for (uint32_t i = 0; i < b.count; ++i)
        Atomic<uint32_t>(b.slots[i]->seq.error).store(1);
    return false;
}

COMM_DEVICE bool wait_for(const Batch& b, uint64_t& word, uint64_t expected) {
    for (uint32_t i = 0; i < b.polls; ++i) {
        const auto seen = load(word);
        if (seen == expected) return true;
        if (seen > expected || failed(b)) break;
#ifdef __CUDACC__
        __nanosleep(64);
#else
        if ((i & 63) == 0) std::this_thread::yield();
#endif
    }
    return fence_group(b);
}

// One leader per rank. Reuse both metadata and data only after all readers
// of seq-2 have left. Agreement covers the full operation, without a hash.
COMM_DEVICE bool begin(const Batch& b) {
    auto& local = *b.slots[b.rank];
    const auto& op = b.op;
    const uint64_t seq = load(local.seq.collective_seq);
    if (failed(b) || seq == UINT64_MAX || op.collective_seq != seq ||
        op.group_epoch != local.seq.group_epoch)
        return fence_group(b);
    const uint32_t bank = seq & 1;
    if (seq >= 2) {
        for (uint32_t i = 0; i < b.count; ++i)
            if (!wait_for(b, b.slots[i]->seq.done[bank], seq - 1)) return false;
    }
    auto& mine = local.tickets[bank];
    mine.op = op;
    mine.path = b.path;
    mine.mode = b.mode;
    mine.rank = b.rank;
    mine.count = b.count;
    mine.stride = b.stride;
    mine.send_count = b.send_count;
    mine.recv_capacity = b.recv_capacity;
    publish(mine.offer, seq);
    for (uint32_t i = 0; i < b.count; ++i) {
        auto& peer = b.slots[i]->tickets[bank];
        if (!wait_for(b, peer.offer, seq + 1)) return false;
        const auto& p = peer.op;
        if (p.group_epoch != op.group_epoch || p.collective_seq != seq || p.op_id != op.op_id ||
            p.rows != op.rows || p.columns != op.columns || p.prefill != op.prefill ||
            peer.rank != i || peer.count != b.count ||
            peer.path != b.path || peer.mode != b.mode || peer.stride != b.stride)
            return fence_group(b);
        if (b.exchange() && i != b.rank) {
            if (peer.send_count > b.recv_capacity || b.send_count > peer.recv_capacity)
                return fence_group(b);
            local.incoming = peer.send_count;
        }
    }
    if (failed(b)) return false;
#ifdef __CUDACC__
    if (!local.seq.acquire(op, local.bank)) return fence_group(b);
#else
    uint64_t expected = seq;
    if (!Atomic<uint64_t>(local.seq.collective_seq).compare_exchange_strong(expected, seq + 1))
        return fence_group(b);
    local.bank = bank;
#endif
    return true;
}

enum class Phase { Ready, Sums, Done };

COMM_DEVICE uint64_t& signal(Header& h, uint32_t bank, Phase phase) {
    if (phase == Phase::Ready) return h.seq.ready[bank];
    if (phase == Phase::Sums) return h.tickets[bank].sums;
    return h.seq.done[bank];
}

// Each barrier follows all local work for that phase on the compute stream.
// Waiting for every done also protects the unbanked CE areas on the next call.
COMM_DEVICE bool barrier(const Batch& b, Phase phase) {
    if (failed(b)) return false;
    auto& local = *b.slots[b.rank];
    publish(signal(local, local.bank, phase), b.op.collective_seq);
    for (uint32_t i = 0; i < b.count; ++i)
        if (!wait_for(b, signal(*b.slots[i], local.bank, phase), b.op.collective_seq + 1))
            return false;
    return !failed(b);
}

COMM_HD float magnitude(float x) { return as_float(bits(x) & 0x7fffffffU); }
COMM_HD uint16_t bf16(float x) {
    const auto u = bits(x);
    return static_cast<uint16_t>((u + 0x7fffU + ((u >> 16) & 1)) >> 16);
}

struct Exchange {
    const void* send{};
    void* recv{};
    const float* lse{};
    float* peer_lse{};
    uint64_t* received{};
    uint32_t half_heads{};
};

// Transfer directly to the peer's device-selected bank. The FP32 LSE plane
// comes first so even an odd number of BF16 words needs no wire padding.
template<class T> COMM_DEVICE T* head_plane(const Batch& b, uint32_t owner) {
    return reinterpret_cast<T*>(b.bank<float>(owner) + b.send_count);
}

COMM_DEVICE void send_item(const Batch& b, const Exchange& x, uint64_t i) {
    const uint32_t peer = 1 - b.rank;
    if (b.path == Path::TopkPairs) {
        b.bank<ScoredPair>(peer)[i] = static_cast<const ScoredPair*>(x.send)[i];
        return;
    }
    // Adjacent lanes write adjacent LSEs as well as adjacent components.
    const uint64_t half = x.half_heads;
    if (i < b.send_count)
        b.bank<float>(peer)[i] = x.lse[i + (i / half + peer) * half];
    const uint64_t span = half * b.op.columns;
    const uint64_t source = i + (i / span + peer) * span;
    if (b.path == Path::HeadBf16)
        head_plane<uint16_t>(b, peer)[i] = static_cast<const uint16_t*>(x.send)[source];
    else
        head_plane<float>(b, peer)[i] = static_cast<const float*>(x.send)[source];
}

COMM_DEVICE void receive_item(const Batch& b, const Exchange& x, uint64_t i) {
    if (b.path == Path::TopkPairs) {
        static_cast<ScoredPair*>(x.recv)[i] = b.bank<ScoredPair>(b.rank)[i];
        return;
    }
    if (i < b.send_count) x.peer_lse[i] = b.bank<float>(b.rank)[i];
    if (b.path == Path::HeadBf16)
        static_cast<uint16_t*>(x.recv)[i] = head_plane<uint16_t>(b, b.rank)[i];
    else
        static_cast<float*>(x.recv)[i] = head_plane<float>(b, b.rank)[i];
}

COMM_HD float block_scale(float peak) {
    const float scale = peak / 127.0f;
    // Preserve the smallest representable step for a nonzero subnormal block.
    return peak != 0 && scale == 0 ? as_float(1) : scale;
}
COMM_HD int8_t quantize(float x, float scale) {
    if (scale == 0) return 0;
    const float v = x / scale;
    if (v >= 127) return 127;
    if (v <= -127) return -127;
#ifdef __CUDA_ARCH__
    return static_cast<int8_t>(__float2int_rn(v));
#else
    int q = static_cast<int>(v);
    const float frac = magnitude(v - static_cast<float>(q));
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) q += v < 0 ? -1 : 1;
    return static_cast<int8_t>(q);
#endif
}

COMM_DEVICE void send_float(const Batch& b, uint64_t i) {
    const float x = b.values[i];
    if (!finite(x)) {
        fence_group(b);
    } else if (b.path == Path::Bf16) {
        const auto word = bf16(x);
        if (!finite(widen(word))) fence_group(b);
        else b.bank<uint16_t>(b.rank)[i] = word;
    } else if (b.path == Path::SplitFloat) {
        // Scatter only the other owner's rows, directly into its UVA bank.
        if ((i < b.split()) != (b.rank == 0)) b.bank<float>(1 - b.rank)[i] = x;
    } else {
        b.bank<float>(b.rank)[i] = x;
    }
}

COMM_DEVICE void sum_owned(const Batch& b, uint64_t i) {
    if ((i < b.split()) != (b.rank == 0)) return;
    auto& remote = b.bank<float>(b.rank)[i];
    const float local = b.values[i];
    remote = b.rank == 0 ? local + remote : remote + local;
    if (!finite(remote)) fence_group(b);
}

COMM_DEVICE void finish_element(const Batch& b, uint64_t i) {
    float sum = 0;
    if (b.path == Path::BlockInt8) {
        const auto col = i % b.op.columns;
        const auto block = (i / b.op.columns) * b.blocks_per_row() + col / 64;
        for (uint32_t src = 0; src < b.count; ++src) {
            // Self always uses the identical codec. Only remote TP4 slots use CE.
            const auto* data = b.count == 4 && src != b.rank ? b.staging(src) : b.bank<Block64>(src);
            const auto& q = data[block];
            sum += static_cast<float>(q.codes[col % 64]) * q.scale;
        }
    } else if (b.path == Path::SplitFloat) {
        sum = b.bank<float>(i < b.split() ? 0 : 1)[i];
    } else if (b.path == Path::Bf16) {
        sum = widen(b.bank<uint16_t>(0)[i]) + widen(b.bank<uint16_t>(1)[i]);
    } else {
        sum = b.bank<float>(0)[i] + b.bank<float>(1)[i];
    }
    if (finite(sum)) b.values[i] = sum;
    else fence_group(b);
}

#ifdef __CUDACC__
bool launch(const Batch&, const Exchange&, const int* ids, const RankBuffers&, void* stream,
            uint32_t local_sms, uint32_t min_sms);
#endif

} // namespace hdlab::comm::detail

#undef COMM_DEVICE
#undef COMM_HD
