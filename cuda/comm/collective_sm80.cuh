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
#include <cstring>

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
    // Counts are pairs, heads or 8-byte words per batch. Both bounds are equal for heads.
    uint64_t send_count{}, recv_capacity{};

    const uint64_t* base_seq{};

    COMM_HD bool allgather() const { return path == Path::AllGather || path == Path::AllGatherStaged; }
    COMM_DEVICE uint64_t* gather_words(uint32_t src) const {
        return path == Path::AllGatherStaged ? reinterpret_cast<uint64_t*>(payload(rank, 2 + src))
                                             : bank<uint64_t>(src);
    }
    COMM_HD uint64_t elements() const { return uint64_t(op.rows) * op.columns; }
    COMM_HD uint64_t blocks_per_row() const { return (uint64_t(op.columns) + 63) / 64; }
    COMM_HD uint64_t blocks() const { return uint64_t(op.rows) * blocks_per_row(); }
    COMM_HD uint64_t split() const { return uint64_t(op.rows / 2) * op.columns; }
    COMM_HD bool exchange() const {
        return path == Path::TopkPairs || path == Path::HeadBf16 || path == Path::HeadFloat;
    }
    COMM_HD uint64_t send_words() const {
        if (path == Path::TopkPairs || allgather()) return send_count;
        const uint64_t width = path == Path::HeadBf16 ? 2 : 4;
        return (send_count * (4 + width * op.columns) + 7) / 8;
    }
    COMM_HD uint64_t transfer_size(uint64_t count) const {
        return (path == Path::TopkPairs || allgather()) ? count : count * op.columns;
    }

    // Slots 0 and 1 are banks. TP3/TP4 also have one fixed CE slot per
    // source: our own send area and private receive areas.
    COMM_HD unsigned char* payload(uint32_t owner, uint32_t slot) const {
        return reinterpret_cast<unsigned char*>(slots[owner]) + sizeof(Header) + slot * stride;
    }
    COMM_HD uint16_t* staging_bf16(uint32_t source) const {
        return reinterpret_cast<uint16_t*>(payload(rank, 2 + source));
    }
    COMM_HD uint64_t staging_bytes() const {
        if (path == Path::AllGatherStaged) return send_count * 8;
        return path == Path::Bf16Staged ? elements() * sizeof(uint16_t) : blocks() * sizeof(Block64);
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

// Only the owner modifies its sequence via CAS. The sole multi-writer
// exception is a sticky error word. All writers store the same value and
// only initialization (after all streams drain) can clear it.
COMM_DEVICE bool fence_group(const Batch& b) {
    for (uint32_t i = 0; i < b.count; ++i) {
#ifdef __CUDACC__
        *reinterpret_cast<volatile uint32_t*>(&b.slots[i]->seq.error) = 1;
#else
        Atomic<uint32_t>(b.slots[i]->seq.error).store(1);
#endif
    }
#ifdef __CUDACC__
    __threadfence_system();
#endif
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

// After the acquire, metadata and payloads are immutable until Done.
// Read subwords through their containing aligned word, including tails
// (each bank is padded to workspace_alignment).
template<class T> COMM_DEVICE T read_field(const T& value) {
#ifdef __CUDA_ARCH__
    static_assert(sizeof(T) <= 8 && alignof(T) == sizeof(T));
    const auto address = reinterpret_cast<uintptr_t>(&value);
    const auto word = *reinterpret_cast<const volatile uint64_t*>(address & ~uintptr_t(7));
    const uint64_t bits = word >> (8 * (address & 7));
    T result;
    memcpy(&result, &bits, sizeof(T));
    return result;
#else
    return value;
#endif
}

// One leader per rank. Reuse both metadata and data only after all readers
// of seq-2 have left. Agreement covers the full operation, without a hash.
COMM_DEVICE bool begin(const Batch& b) {
    auto& local = *b.slots[b.rank];
    const auto& op = b.op;
    const uint64_t seq = load(local.seq.collective_seq);
    const uint64_t base = b.base_seq ? *b.base_seq : 0;
    const uint64_t op_seq = base + op.collective_seq;
    if (failed(b) || seq == UINT64_MAX || base > UINT64_MAX - op.collective_seq || op_seq != seq ||
        op.group_epoch != local.seq.group_epoch)
        return fence_group(b);
    const uint32_t bank = seq & 1;
    if (seq >= 2) {
        for (uint32_t i = 0; i < b.count; ++i)
            if (!wait_for(b, b.slots[i]->seq.done[bank], seq - 1)) return false;
    }
    auto& mine = local.tickets[bank];
    mine.op = op;
    mine.op.collective_seq = op_seq;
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
        if (read_field(p.group_epoch) != op.group_epoch || read_field(p.collective_seq) != op_seq ||
            read_field(p.op_id) != op.op_id ||
            read_field(p.rows) != op.rows || read_field(p.columns) != op.columns ||
            read_field(p.prefill) != op.prefill ||
            read_field(p.precision) != op.precision ||
            read_field(peer.rank) != i || read_field(peer.count) != b.count ||
            read_field(peer.path) != b.path || read_field(peer.mode) != b.mode ||
            read_field(peer.stride) != b.stride)
            return fence_group(b);
        if (b.exchange() && i != b.rank) {
            if (read_field(peer.send_count) > b.recv_capacity ||
                b.send_count > read_field(peer.recv_capacity))
                return fence_group(b);
            local.incoming = read_field(peer.send_count);
        }
    }
    if (failed(b)) return false;
#ifdef __CUDACC__
    if (!local.seq.acquire(mine.op, local.bank)) return fence_group(b);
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
    const auto seq = local.tickets[local.bank].op.collective_seq;
    publish(signal(local, local.bank, phase), seq);
    for (uint32_t i = 0; i < b.count; ++i)
        if (!wait_for(b, signal(*b.slots[i], local.bank, phase), seq + 1))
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
    if (b.allgather()) {
        memcpy(b.gather_words(b.rank) + i, static_cast<const unsigned char*>(x.send) + i * 8, 8);
        return;
    }
    const uint32_t peer = 1 - b.rank;
    uint64_t word = 0;
    if (b.path == Path::TopkPairs) {
        memcpy(&word, static_cast<const ScoredPair*>(x.send) + i, 8);
    } else {
        // Each lane owns a whole wire word, even at a plane boundary.
        const uint64_t half = x.half_heads;
        const uint64_t span = half * b.op.columns;
        const uint64_t width = b.path == Path::HeadBf16 ? 2 : 4;
        const uint64_t lse_bytes = b.send_count * 4;
        const uint64_t bytes = lse_bytes + b.send_count * b.op.columns * width;
        for (unsigned offset = 0; offset < 8;) {
            const auto pos = i * 8 + offset;
            if (pos >= bytes) {
#ifndef __CUDA_ARCH__
                memcpy(b.bank<uint64_t>(peer) + i, &word, offset);
                return;
#else
                break;
#endif
            }
            const auto shift = offset * 8;
            if (pos < lse_bytes) {
                const auto j = pos / 4;
                word |= uint64_t(bits(x.lse[j + (j / half + peer) * half])) << shift;
                offset += 4;
            } else {
                const auto j = (pos - lse_bytes) / width;
                const auto src = j + (j / span + peer) * span;
                const uint32_t part = width == 2 ? static_cast<const uint16_t*>(x.send)[src]
                                                 : bits(static_cast<const float*>(x.send)[src]);
                word |= uint64_t(part) << shift;
                offset += width;
            }
        }
    }
    b.bank<uint64_t>(peer)[i] = word;
}

COMM_DEVICE void receive_item(const Batch& b, const Exchange& x, uint64_t i) {
    if (b.allgather()) {
        for (uint32_t src = 0; src < b.count; ++src) {
            const auto word = read_field(b.gather_words(src)[i]);
            memcpy(static_cast<unsigned char*>(x.recv) + (src * b.send_count + i) * 8, &word, 8);
        }
        return;
    }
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
    } else if (b.path == Path::Bf16 || b.path == Path::Bf16Staged) {
        const auto word = bf16(x);
        if (!finite(widen(word))) fence_group(b);
        else if (b.path == Path::Bf16Staged) b.staging_bf16(b.rank)[i] = word;
        else b.bank<uint16_t>(b.rank)[i] = word;
    } else if (b.path == Path::SplitFloat) {
        // One lane writes both halves. Padding can fall outside the owned
        // rows but never outside the bank. Only the owner reads its rows.
#ifdef __CUDA_ARCH__
        if (i & 1) return;
        const auto first = b.rank ? 0 : b.split();
        const auto end = b.rank ? b.split() : b.elements();
        if (i >= end || i + 1 < first) return;
        uint64_t word = i >= first ? bits(x) : 0;
        if (i + 1 < end) word |= uint64_t(bits(b.values[i + 1])) << 32;
        b.bank<uint64_t>(1 - b.rank)[i / 2] = word;
#else
        if ((i < b.split()) != (b.rank == 0)) b.bank<float>(1 - b.rank)[i] = x;
#endif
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
            // Self always uses the identical codec. Remote staging uses CE.
            const auto* data = uses_staging(b.count, b.path) && src != b.rank ? b.staging(src) : b.bank<Block64>(src);
            const auto& q = data[block];
            const bool remote = src != b.rank && !uses_staging(b.count, b.path);
            const auto code = remote ? read_field(q.codes[col % 64]) : q.codes[col % 64];
            sum += static_cast<float>(code) * (remote ? read_field(q.scale) : q.scale);
        }
    } else if (b.path == Path::SplitFloat) {
        sum = read_field(b.bank<float>(i < b.split() ? 0 : 1)[i]);
    } else {
        for (uint32_t src = 0; src < b.count; ++src) {
            const float x = b.path == Path::Bf16Staged ? widen(b.staging_bf16(src)[i])
                          : b.path == Path::Bf16 ? widen(read_field(b.bank<uint16_t>(src)[i]))
                                                : read_field(b.bank<float>(src)[i]);
            sum = src ? sum + x : x;
        }
    }
    if (finite(sum)) b.values[i] = sum;
    else fence_group(b);
}

#ifdef __CUDACC__
bool preload_kernels();
bool launch(const Batch&, const Exchange&, const int* ids, const RankBuffers&, void* stream,
            uint32_t local_sms, uint32_t min_sms);
#endif

} // namespace hdlab::comm::detail

#undef COMM_DEVICE
#undef COMM_HD
