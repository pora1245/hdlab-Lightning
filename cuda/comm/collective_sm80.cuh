#pragma once

#include "collective.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define COMM_DEVICE __device__ __forceinline__
#define COMM_HD __host__ __device__ __forceinline__
#else
#include <thread>
#define COMM_DEVICE inline
#define COMM_HD inline
#endif
#include <atomic>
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

// Offer carries the absolute sequence + 1. A source cannot publish the
// next ticket or Ready until this receiver has sent Done. Done itself
// needs two banks since its sender can finish before the receiver returns.
struct PackedTicket {
    uint64_t epoch, id, shape, stride, tags;
};
struct Inbox {
    PackedTicket ticket;
    uint64_t offer, ready, done[2];
};
struct Mailbox {
    Inbox peers[max_ranks - 1];
    // Exchanges and split sums only exist at TP2, with a single writer.
    uint64_t send_count, recv_capacity, sums;
    Path path;

    COMM_HD Inbox& from(uint32_t owner, uint32_t src) {
        return peers[src - (src > owner)];
    }
};

struct alignas(workspace_alignment) Header {
    DeviceSequence seq;
    uint32_t bank;
    uint32_t arrive;
    uint64_t incoming;
    union {
        Ticket tickets[2]{};
        Mailbox mail;
    };
};
static_assert(offsetof(Header, seq) == 0);
static_assert(sizeof(Header) == 320, "Preserve the original two-ticket arena layout");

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
    bool local_mailbox{};
    Header* device_header{}; // non-null only for mapped host mailboxes

    COMM_HD bool block_wire() const {
        if (path == Path::CeRing || path == Path::HostMailbox)
            return count == 2 ? mode == Tp2Mode::CompressedInt8
                              : op.precision != CollectivePrecision::Bf16;
        return path == Path::BlockInt8 || path == Path::BlockInt8Push ||
               path == Path::BlockInt8Direct || path == Path::BlockInt8Staged;
    }
    COMM_HD bool bf_wire() const {
        if (path == Path::CeRing || path == Path::HostMailbox)
            return count == 2 ? mode == Tp2Mode::Bf16DirectP2P
                              : op.precision == CollectivePrecision::Bf16;
        return path == Path::Bf16 || path == Path::Bf16Staged || path == Path::Bf16Push;
    }
    COMM_HD bool stage_data() const {
        return !device_header && path != Path::CeRing && uses_staging(count, path);
    }

    COMM_HD bool direct_gather() const {
        return path == Path::AllGather || path == Path::TopkLse ||
               (path == Path::TopkPairs && count > 2);
    }
    COMM_HD bool allgather() const { return direct_gather() || path == Path::AllGatherStaged; }
    COMM_DEVICE uint64_t* gather_words(uint32_t src) const {
        return path == Path::AllGatherStaged ? reinterpret_cast<uint64_t*>(payload(rank, 2 + src))
                                             : bank<uint64_t>(src);
    }
    COMM_HD uint64_t elements() const { return uint64_t(op.rows) * op.columns; }
    COMM_HD uint64_t blocks_per_row() const { return (uint64_t(op.columns) + 63) / 64; }
    COMM_HD uint64_t blocks() const { return uint64_t(op.rows) * blocks_per_row(); }
    // Store one BF16 absolute peak per 32 values followed by dense codes.
    // The final block of each row has no padding on the wire.
    COMM_HD uint64_t groups_per_row() const { return (uint64_t(op.columns) + 31) / 32; }
    COMM_HD uint64_t groups() const { return op.rows * groups_per_row(); }
    COMM_DEVICE uint16_t* peaks(uint32_t src) const {
        return count >= 2 && !device_header ? staging_bf16(src) : bank<uint16_t>(src);
    }
    COMM_DEVICE int8_t* codes(uint32_t src) const {
        return reinterpret_cast<int8_t*>(peaks(src) + groups());
    }
    COMM_HD uint64_t split() const { return uint64_t(op.rows / 2) * op.columns; }
    COMM_HD bool exchange() const {
        return count == 2 && (path == Path::TopkPairs || path == Path::HeadBf16 || path == Path::HeadFloat);
    }
    COMM_HD uint64_t send_words() const {
        if (path == Path::TopkPairs || allgather()) return send_count;
        const uint64_t width = path == Path::HeadBf16 ? 2 : 4;
        return (send_count * (4 + width * op.columns) + 7) / 8;
    }
    COMM_HD uint64_t transfer_size(uint64_t count) const {
        return (path == Path::TopkPairs || allgather()) ? count : count * op.columns;
    }

    // Slots 0 and 1 are banks. Multi-rank layouts have one fixed CE slot per
    // source: our own send area and private receive areas.
    COMM_HD unsigned char* payload(uint32_t owner, uint32_t slot) const {
        return reinterpret_cast<unsigned char*>(slots[owner]) + sizeof(Header) + slot * stride;
    }
    // Ready publishes all pushes. Done protects reuse of these fixed,
    // source-disjoint slots even across a change of wire format.
    template<class T> COMM_HD T* inbox(uint32_t dst, uint32_t src) const {
        return reinterpret_cast<T*>(payload(dst, 2 + src));
    }
    COMM_HD uint16_t* staging_bf16(uint32_t source) const {
        return reinterpret_cast<uint16_t*>(payload(rank, 2 + source));
    }
    COMM_HD uint64_t staging_bytes() const {
        if (path == Path::FloatStaged) return elements() * sizeof(float);
        if (path == Path::AllGatherInt8) return elements() + 2 * groups();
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

COMM_DEVICE void mirror_sequence(const Batch& b) {
    auto& dst = *b.device_header;
    auto& src = *b.slots[b.rank];
    dst.bank = src.bank;
    dst.seq.collective_seq = load(src.seq.collective_seq);
    for (unsigned i = 0; i < 2; ++i) {
        dst.seq.ready[i] = load(src.seq.ready[i]);
        dst.seq.done[i] = load(src.seq.done[i]);
    }
    dst.seq.error = load(src.seq.error);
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

// Each field has its own bits, including the full TP2 mode and precision.
COMM_HD PackedTicket pack_ticket(const Batch& b, uint32_t src) {
    static_assert(max_ranks <= 255 && uint32_t(Path::TopkLse) <= 127);
    const auto& op = b.op;
    return {op.group_epoch, op.op_id, uint64_t(op.rows) << 32 | op.columns, b.stride,
            uint64_t(b.mode) << 32 | uint64_t(op.precision) << 24 |
            uint64_t(op.prefill) << 23 | uint64_t(b.path) << 16 |
            uint64_t(b.count) << 8 | src};
}

// Fence all destinations together, then release each flag exactly once.
COMM_DEVICE void release_flag(uint64_t& flag, uint64_t seq) {
#ifdef __CUDACC__
    Atomic<uint64_t>(flag).store(seq + 1, cuda::memory_order_release);
#else
    publish(flag, seq);
#endif
}

COMM_DEVICE bool agree_local(const Batch& b, uint64_t seq) {
    auto& local = b.slots[b.rank]->mail;
    local.path = b.path;
    const auto ticket = pack_ticket(b, b.rank);
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i == b.rank) continue;
        auto& dst = b.slots[i]->mail;
        dst.from(i, b.rank).ticket = ticket;
        if (b.exchange()) {
            dst.send_count = b.send_count;
            dst.recv_capacity = b.recv_capacity;
        }
    }
#ifdef __CUDACC__
    __threadfence_system();
#endif
    for (uint32_t i = 0; i < b.count; ++i)
        if (i != b.rank) release_flag(b.slots[i]->mail.from(i, b.rank).offer, seq);
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i == b.rank) continue;
        auto& box = local.from(b.rank, i);
        if (!wait_for(b, box.offer, seq + 1)) return false;
        const auto expected = pack_ticket(b, i);
        const auto& t = box.ticket;
        if (t.epoch != expected.epoch || t.id != expected.id || t.shape != expected.shape ||
            t.stride != expected.stride || t.tags != expected.tags) return fence_group(b);
        if (b.exchange()) {
            if (local.send_count > b.recv_capacity || b.send_count > local.recv_capacity)
                return fence_group(b);
            b.slots[b.rank]->incoming = local.send_count;
        }
    }
    return true;
}

COMM_DEVICE bool agree_legacy(const Batch& b, uint64_t seq, uint32_t bank) {
    auto& local = *b.slots[b.rank];
    const auto& op = b.op;
    auto& mine = local.tickets[bank];
    mine.op = op;
    mine.op.collective_seq = seq;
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
        if (read_field(p.group_epoch) != op.group_epoch || read_field(p.collective_seq) != seq ||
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
    return true;
}

// One ordered compute stream per rank. Absolute sequence is resolved on
// device on every graph replay, before either protocol publishes anything.
COMM_DEVICE bool begin(const Batch& b) {
    auto& local = *b.slots[b.rank];
    auto op = b.op;
    const uint64_t seq = load(local.seq.collective_seq);
    const uint64_t base = b.base_seq ? *b.base_seq : 0;
    if (failed(b) || seq == UINT64_MAX || base > UINT64_MAX - op.collective_seq ||
        base + op.collective_seq != seq || op.group_epoch != local.seq.group_epoch)
        return fence_group(b);
    op.collective_seq = seq;
    const uint32_t bank = seq & 1;
#ifdef __CUDACC__
    if (b.local_mailbox && seq >= 1) {
        const uint32_t prev_bank = (seq - 1) & 1;
        for (uint32_t i = 0; i < b.count; ++i) {
            if (i != b.rank && !wait_for(b, local.mail.from(b.rank, i).done[prev_bank], seq))
                return false;
        }
    }
#endif
    if (seq >= 2) {
        for (uint32_t i = 0; i < b.count; ++i) {
            auto& done = b.local_mailbox && i != b.rank
                ? local.mail.from(b.rank, i).done[bank] : b.slots[i]->seq.done[bank];
            if (!wait_for(b, done, seq - 1)) return false;
        }
    }
    if (!(b.local_mailbox ? agree_local(b, seq) : agree_legacy(b, seq, bank))) return false;
    if (failed(b)) return false;
#ifdef __CUDACC__
    // A CAS on mapped host memory is not portable. Only the owner takes
    // a device ticket, then publishes its sequence in the mapped header.
    auto& owner = b.device_header ? *b.device_header : local;
    if (!owner.seq.acquire(op, owner.bank)) return fence_group(b);
    if (b.device_header) {
        local.bank = bank;
        publish(local.seq.collective_seq, seq);
    }
#else
    uint64_t expected = seq;
    if (!Atomic<uint64_t>(local.seq.collective_seq).compare_exchange_strong(expected, seq + 1))
        return fence_group(b);
    local.bank = bank;
#endif
    // No rank can poll the ring counter until the Ready barrier.
    if (b.path == Path::CeRing) local.incoming = 0;
    return true;
}

#ifdef __CUDACC__
// Local-only sequence/bank acquisition for fused local_mailbox collectives.
// Skips the separate Offer PCIe barrier and absorbs the deferred Done check of
// seq-1 (already satisfied in local HBM L2 during the ~300-600 us compute gap).
COMM_DEVICE bool begin_local_only(const Batch& b) {
    auto& local = *b.slots[b.rank];
    auto op = b.op;
    const uint64_t seq = load(local.seq.collective_seq);
    const uint64_t base = b.base_seq ? *b.base_seq : 0;
    if (failed(b) || seq == UINT64_MAX || base > UINT64_MAX - op.collective_seq ||
        base + op.collective_seq != seq || op.group_epoch != local.seq.group_epoch)
        return fence_group(b);
    op.collective_seq = seq;
    const uint32_t bank = seq & 1;
    if (seq >= 1) {
        const uint32_t prev_bank = (seq - 1) & 1;
        for (uint32_t i = 0; i < b.count; ++i) {
            if (i != b.rank && !wait_for(b, local.mail.from(b.rank, i).done[prev_bank], seq))
                return false;
        }
    }
    if (seq >= 2) {
        for (uint32_t i = 0; i < b.count; ++i) {
            auto& done = i != b.rank ? local.mail.from(b.rank, i).done[bank] : b.slots[i]->seq.done[bank];
            if (!wait_for(b, done, seq - 1)) return false;
        }
    }
    if (failed(b)) return false;
    if (!local.seq.acquire(op, local.bank)) return fence_group(b);
    return true;
}

// Combined ticket+ready barrier for fused local_mailbox paths.
// Flushes local payload and peer tickets with one system fence and one PCIe round-trip.
COMM_DEVICE bool barrier_ready_with_ticket(const Batch& b) {
    if (failed(b)) return false;
    auto& local = *b.slots[b.rank];
    const auto seq = load(local.seq.collective_seq) - 1;
    local.mail.path = b.path;
    const auto ticket = pack_ticket(b, b.rank);
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i == b.rank) continue;
        b.slots[i]->mail.from(i, b.rank).ticket = ticket;
    }
    __threadfence_system();
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i == b.rank) continue;
        release_flag(b.slots[i]->mail.from(i, b.rank).ready, seq);
    }
    release_flag(local.seq.ready[local.bank], seq);
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i == b.rank) continue;
        auto& box = local.mail.from(b.rank, i);
        if (!wait_for(b, box.ready, seq + 1)) return false;
        const auto expected = pack_ticket(b, i);
        const auto& t = box.ticket;
        if (t.epoch != expected.epoch || t.id != expected.id || t.shape != expected.shape ||
            t.stride != expected.stride || t.tags != expected.tags)
            return fence_group(b);
    }
    return !failed(b);
}

// Non-blocking Done publication for fused local_mailbox paths.
// Eliminates the trailing ~20-25 us Done PCIe round-trip; the next op checks
// done[(seq - 1) & 1] in begin_local_only/begin (already local in HBM L2).
COMM_DEVICE void publish_done_only(const Batch& b) {
    if (failed(b)) return;
    auto& local = *b.slots[b.rank];
    const auto seq = load(local.seq.collective_seq) - 1;
    __threadfence_system();
    for (uint32_t i = 0; i < b.count; ++i) {
        if (i != b.rank)
            release_flag(b.slots[i]->mail.from(i, b.rank).done[local.bank], seq);
    }
    release_flag(local.seq.done[local.bank], seq);
    __threadfence_system();
}
#endif

enum class Phase { Ready, Sums, Done };

COMM_DEVICE uint64_t& signal(Header& h, uint32_t bank, Phase phase) {
    if (phase == Phase::Ready) return h.seq.ready[bank];
    if (phase == Phase::Sums) return h.tickets[bank].sums;
    return h.seq.done[bank];
}

COMM_DEVICE uint64_t& inbox_signal(Header& h, uint32_t owner, uint32_t src,
                                   uint32_t bank, Phase phase) {
    auto& box = h.mail.from(owner, src);
    if (phase == Phase::Ready) return box.ready;
    if (phase == Phase::Sums) return h.mail.sums;
    return box.done[bank];
}

// Each barrier follows all local work for that phase on the compute stream.
// Waiting for every done also protects the unbanked CE areas on the next call.
COMM_DEVICE bool barrier(const Batch& b, Phase phase) {
    if (failed(b)) return false;
    auto& local = *b.slots[b.rank];
    const auto seq = load(local.seq.collective_seq) - 1;
    if (b.local_mailbox) {
#ifdef __CUDACC__
        __threadfence_system();
#endif
        for (uint32_t i = 0; i < b.count; ++i) {
            if (i != b.rank)
                release_flag(inbox_signal(*b.slots[i], i, b.rank, local.bank, phase), seq);
        }
        if (phase != Phase::Sums) release_flag(signal(local, local.bank, phase), seq);
        for (uint32_t i = 0; i < b.count; ++i)
            if (i != b.rank && !wait_for(b, inbox_signal(local, b.rank, i, local.bank, phase), seq + 1))
                return false;
        return !failed(b);
    }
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
        // A separate LSE plane keeps every pair aligned, including odd K.
        if (b.path == Path::TopkLse && i >= b.elements())
            b.gather_words(b.rank)[i] = bits(x.lse[i - b.elements()]);
        else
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

COMM_DEVICE void store_gather_word(const Batch& b, const Exchange& x, uint32_t src,
                                    uint64_t i, uint64_t word) {
    if (b.path == Path::TopkLse && i >= b.elements()) {
        x.peer_lse[uint64_t(src) * b.op.rows + i - b.elements()] = as_float(uint32_t(word));
        return;
    }
    if (b.path == Path::TopkPairs) {
        if (src == b.rank) {
            if (i == 0) *x.received = (b.count - 1) * b.send_count;
            return;
        }
        if (src > b.rank) --src;
    }
    const auto stride = b.path == Path::TopkLse ? b.elements() : b.send_count;
    memcpy(static_cast<unsigned char*>(x.recv) + (src * stride + i) * 8, &word, 8);
}

COMM_DEVICE void receive_item(const Batch& b, const Exchange& x, uint64_t i) {
    if (b.allgather()) {
        for (uint32_t src = 0; src < b.count; ++src) {
            const auto word = read_field(b.gather_words(src)[i]);
            store_gather_word(b, x, src, i, word);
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

COMM_DEVICE void decode_group_item(const Batch& b, const Exchange& x, uint64_t k,
                                   uint64_t i, uint32_t src) {
    const bool remote = b.device_header && src != b.rank;
    const auto peak = widen(remote ? read_field(b.peaks(src)[k]) : b.peaks(src)[k]);
    const int code = remote ? read_field(b.codes(src)[i]) : b.codes(src)[i];
    // Avoid overflow at the largest finite BF16 peak.
    const float value = (float(code) / 127.f) * peak;
    static_cast<uint16_t*>(x.recv)[src * b.elements() + i] = bf16(value);
}

COMM_DEVICE void send_float(const Batch& b, uint64_t i) {
    const float x = b.values[i];
    if (!finite(x)) {
        fence_group(b);
    } else if (b.bf_wire()) {
        const auto word = bf16(x);
        if (!finite(widen(word))) fence_group(b);
        else if (b.path == Path::Bf16Staged) b.staging_bf16(b.rank)[i] = word;
        else if (b.path == Path::Bf16Push) {
            for (uint32_t dst = 0; dst < b.count; ++dst) b.inbox<uint16_t>(dst, b.rank)[i] = word;
        } else b.bank<uint16_t>(b.rank)[i] = word;
    } else if (b.path == Path::FloatStaged) {
        b.inbox<float>(b.rank, b.rank)[i] = x;
    } else if (b.path == Path::FloatPush) {
        for (uint32_t dst = 0; dst < b.count; ++dst) b.inbox<float>(dst, b.rank)[i] = x;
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

// Keep the same rounding boundary whether the term crosses a ring hop
// or goes straight into the accumulator in a single kernel.
COMM_HD float block_value(int8_t code, float scale) {
#ifdef __CUDA_ARCH__
    return __fmul_rn(static_cast<float>(code), scale);
#else
    return static_cast<float>(code) * scale;
#endif
}

COMM_DEVICE void finish_element(const Batch& b, uint64_t i) {
    float sum = 0;
    if (b.block_wire()) {
        const auto col = i % b.op.columns;
        const auto block = (i / b.op.columns) * b.blocks_per_row() + col / 64;
        for (uint32_t src = 0; src < b.count; ++src) {
            const bool remote = src != b.rank && !b.stage_data() && b.path != Path::BlockInt8Push;
            const auto* data = src == b.rank || remote ? b.bank<Block64>(src) : b.staging(src);
            const auto& q = data[block];
            const auto code = remote ? read_field(q.codes[col % 64]) : q.codes[col % 64];
            sum += block_value(code, remote ? read_field(q.scale) : q.scale);
        }
    } else if (b.path == Path::SplitFloat) {
        sum = read_field(b.bank<float>(i < b.split() ? 0 : 1)[i]);
    } else {
        for (uint32_t src = 0; src < b.count; ++src) {
            const float x = (b.path == Path::Bf16Staged || b.path == Path::Bf16Push) ? widen(b.staging_bf16(src)[i])
                          : b.bf_wire() ? widen(read_field(b.bank<uint16_t>(src)[i]))
                          : b.path == Path::FloatStaged || b.path == Path::FloatPush
                              ? b.inbox<float>(b.rank, src)[i]
                          : read_field(b.bank<float>(src)[i]);
            sum = src ? sum + x : x;
        }
    }
    if (finite(sum)) b.values[i] = sum;
    else fence_group(b);
}

// A rank starts with slice rank and sends clockwise. After count-1 hops
// it owns slice rank+1. The next count-1 hops distribute the sums.
struct RingSlice {
    uint64_t offset, size;
    uint32_t index;
};
COMM_HD RingSlice ring_slice(const Batch& b, uint32_t step) {
    const auto index = (b.rank + 2 * b.count - step) % b.count;
    const auto width = b.elements() / b.count;
    const auto tail = b.elements() % b.count;
    return {width * index + (index < tail ? index : tail), width + (index < tail), index};
}

// Preserve FP32 source order across the wrap at rank zero. For slice j>0
// carry terms j..count-1 separately, followed by the running sum starting
// at zero. Only the final owner folds those high terms into the low sum.
COMM_HD uint64_t ring_words(const Batch& b, uint32_t step) {
    const auto part = ring_slice(b, step);
    if (!part.index || step >= b.count - 1) return part.size;
    const auto high = b.count - part.index;
    return part.size * (step < high ? step + 1 : high + 1);
}
COMM_HD float* ring_in(const Batch& b, uint32_t rank) {
    return reinterpret_cast<float*>(b.payload(rank, 2));
}
COMM_HD float* ring_out(const Batch& b, uint32_t step) {
    if (step >= b.count - 1) return b.values + ring_slice(b, step).offset;
    // Input is immutable in the selected bank. Reuse the in/out vector for
    // partial sums. Tiny slices can require more planes than input words.
    // At most count-1 planes of ceil(elements/count) floats. For TP <= 4
    // the only oversize cases fit one alignment unit each for in and out.
    static_assert(max_ranks <= 4 && workspace_alignment >= 16 * sizeof(float));
    return ring_words(b, step) > b.elements()
        ? reinterpret_cast<float*>(b.payload(b.rank, 3)) : b.values;
}
COMM_DEVICE float ring_input(const Batch& b, uint64_t i) {
    if (b.block_wire()) {
        const auto col = i % b.op.columns;
        const auto& q = b.bank<Block64>(b.rank)[i / b.op.columns * b.blocks_per_row() + col / 64];
        return 0.f + block_value(q.codes[col % 64], q.scale);
    }
    return b.bf_wire() ? widen(b.bank<uint16_t>(b.rank)[i]) : b.bank<float>(b.rank)[i];
}
COMM_DEVICE void ring_element(const Batch& b, uint32_t step, uint64_t k) {
    const auto part = ring_slice(b, step);
    const auto* in = ring_in(b, b.rank) + k;
    auto* out = ring_out(b, step) + k;
    if (step >= b.count) {
        *out = *in;
        return;
    }
    const float x = ring_input(b, part.offset + k);
    const auto high = part.index ? b.count - part.index : 0;
    const auto held = step < high ? step : high;
    float sum = step > high ? in[high * part.size] + x : x;
    if (step == b.count - 1) {
        for (uint32_t j = 0; j < held; ++j) sum += in[j * part.size];
        *out = sum;
    } else {
        for (uint32_t j = 0; j < held; ++j) out[j * part.size] = in[j * part.size];
        out[held * part.size] = sum;
    }
    if (!finite(sum)) fence_group(b);
}

// Ready publishes the counter reset. A progress barrier follows each
// copy and each consume, so no sender can overwrite an unread inbox.
COMM_DEVICE bool ring_barrier(const Batch& b, uint32_t phase) {
    if (failed(b)) return false;
    publish(b.slots[b.rank]->incoming, phase - 1);
    for (uint32_t src = 0; src < b.count; ++src) {
        uint32_t left = b.polls;
        while (load(b.slots[src]->incoming) < phase) {
            if (!--left || failed(b)) return fence_group(b);
#ifdef __CUDACC__
            __nanosleep(64);
#else
            if ((left & 63) == 0) std::this_thread::yield();
#endif
        }
    }
    return !failed(b);
}

#ifdef __CUDACC__
bool preload_kernels();
bool launch(const Batch&, const Exchange&, const RankBuffers&, void* stream,
            uint32_t local_sms, uint32_t min_sms);
#endif

} // namespace hdlab::comm::detail

namespace hdlab::comm::fused {

// Each inbox has [4][count][stride] BF16 words. Initialize headers with
// the group epoch and zero flags. One ordered producer group per rank:
// join all writers before the leader arrives, then join all readers before
// starting the next sequence. A rank can lead by at most one barrier.
COMM_HD constexpr uint32_t ring_slot(uint64_t seq) { return seq & 3u; }
struct FusedRingHeader {
    uint64_t epoch{};
    uint64_t ready[4][max_ranks]{};
};
struct FusedRingView {
    uint32_t count{}, rank{};
    uint64_t epoch{};
    uint16_t* peer_inboxes[max_ranks]{};
    FusedRingHeader* peer_flags[max_ranks]{};
    uint32_t* abort_flag{}; // shared by all ranks, reset only after drain
    uint32_t polls{};
    uint64_t stride{};
};

template<class T> COMM_HD T acquire(T& word) {
#ifdef __CUDA_ARCH__
    return cuda::atomic_ref<T, cuda::thread_scope_system>(word).load(cuda::memory_order_acquire);
#else
    return std::atomic_ref<T>(word).load(std::memory_order_acquire);
#endif
}
template<class T> COMM_HD void release(T& word, T value) {
#ifdef __CUDA_ARCH__
    cuda::atomic_ref<T, cuda::thread_scope_system>(word).store(value, cuda::memory_order_release);
#else
    std::atomic_ref<T>(word).store(value, std::memory_order_release);
#endif
}
COMM_HD bool abort_ring(const FusedRingView& v) {
    if (v.abort_flag) release(*v.abort_flag, 1u);
    return false;
}
COMM_HD bool valid(const FusedRingView& v, uint64_t seq, uint64_t offset, uint64_t words) {
    return v.abort_flag && !acquire(*v.abort_flag) && v.count >= 2 && v.count <= max_ranks &&
           v.rank < v.count && v.epoch && seq != UINT64_MAX &&
           v.stride <= SIZE_MAX / (4 * v.count * sizeof(uint16_t)) &&
           offset <= v.stride && words <= v.stride - offset;
}
COMM_HD uint64_t position(const FusedRingView& v, uint64_t seq, uint32_t src, uint64_t offset) {
    return (ring_slot(seq) * v.count + src) * v.stride + offset;
}
COMM_HD void store_word(uint16_t* dst, uint16_t word) {
#ifdef __CUDA_ARCH__
    asm volatile("st.global.wt.u16 [%0], %1;" :: "l"(dst), "h"(word) : "memory");
#else
    *dst = word;
#endif
}
COMM_HD bool push_bf16_scalar_to_peers(const FusedRingView& v, uint64_t seq,
                                       uint64_t offset, float value) {
    const auto word = detail::bf16(value);
    if (!valid(v, seq, offset, 1) || !detail::finite(value) || !detail::finite(detail::widen(word)))
        return abort_ring(v);
    for (uint32_t dst = 0; dst < v.count; ++dst) {
        if (!v.peer_inboxes[dst]) return abort_ring(v);
        store_word(v.peer_inboxes[dst] + position(v, seq, v.rank, offset), word);
    }
    return true;
}
COMM_HD bool push_bf16_vec4_to_peers(const FusedRingView& v, uint64_t seq,
                                     uint64_t offset, const float* values) {
    if (!values || !valid(v, seq, offset, 4)) return abort_ring(v);
    uint64_t packed = 0;
    for (unsigned j = 0; j < 4; ++j) {
        const auto word = detail::bf16(values[j]);
        if (!detail::finite(values[j]) || !detail::finite(detail::widen(word))) return abort_ring(v);
        packed |= uint64_t(word) << (16 * j);
    }
    for (uint32_t dst = 0; dst < v.count; ++dst) {
        if (!v.peer_inboxes[dst]) return abort_ring(v);
        auto* out = v.peer_inboxes[dst] + position(v, seq, v.rank, offset);
#ifdef __CUDA_ARCH__
        if (!(reinterpret_cast<uintptr_t>(out) & 7)) {
            asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(out), "l"(packed) : "memory");
            continue;
        }
#endif
        for (unsigned j = 0; j < 4; ++j) store_word(out + j, uint16_t(packed >> (16 * j)));
    }
    return true;
}
COMM_HD bool arrive_and_wait_peers(const FusedRingView& v, uint64_t seq) {
    if (!valid(v, seq, 0, 1) || !v.polls) return abort_ring(v);
    const auto slot = ring_slot(seq);
    for (uint32_t dst = 0; dst < v.count; ++dst) {
        const auto* h = v.peer_flags[dst];
        if (!h || h->epoch != v.epoch) return abort_ring(v);
    }
    auto& local = *v.peer_flags[v.rank];
    if (acquire(local.ready[slot][v.rank]) >= seq + 1) return abort_ring(v);
#ifdef __CUDA_ARCH__
    __threadfence_system();
#endif
    for (uint32_t dst = 0; dst < v.count; ++dst)
        release(v.peer_flags[dst]->ready[slot][v.rank], seq + 1);
    for (uint32_t src = 0; src < v.count; ++src) {
        for (uint32_t left = v.polls; ; --left) {
            const auto seen = acquire(local.ready[slot][src]);
            if (seen == seq + 1) break;
            if (seen > seq + 1 || left == 1 || acquire(*v.abort_flag)) return abort_ring(v);
#ifdef __CUDA_ARCH__
            __nanosleep(64);
#elif !defined(__CUDACC__)
            if ((left & 63) == 0) std::this_thread::yield();
#endif
        }
    }
    return !acquire(*v.abort_flag);
}
// offset and words may describe a lane's register tile or a whole row.
COMM_HD bool ordered_reduce_bf16_row(const FusedRingView& v, uint64_t seq,
                                      uint64_t offset, uint64_t words, float* out) {
    if (!out || !valid(v, seq, offset, words) || !v.peer_inboxes[v.rank]) return abort_ring(v);
    for (uint64_t j = 0; j < words; ++j) {
        float sum = 0;
        for (uint32_t src = 0; src < v.count; ++src) {
            const auto value = detail::widen(v.peer_inboxes[v.rank][position(v, seq, src, offset + j)]);
            sum = src ? sum + value : value;
        }
        if (!detail::finite(sum)) return abort_ring(v);
        out[j] = sum;
    }
    return true;
}

} // namespace hdlab::comm::fused

#undef COMM_DEVICE
#undef COMM_HD
