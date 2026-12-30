#include "collective_sm80.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>

namespace hdlab {
CommMode parse_comm_mode(const char* value) {
    if (!value) return CommMode::Auto;
    auto matches = [value](const char* name) {
        auto p = value;
        for (; *p; ++p) {
            if (*p == '-' || *p == '_') continue;
            const char c = *p >= 'A' && *p <= 'Z' ? *p + ('a' - 'A') : *p;
            if (c != *name++) return false;
        }
        return !*name;
    };
    if (matches("direct")) return CommMode::Direct;
    if (matches("staged")) return CommMode::Staged;
    if (matches("push")) return CommMode::Push;
    if (matches("cering")) return CommMode::CeRing;
    if (matches("hostmailbox")) return CommMode::HostMailbox;
    return CommMode::Auto;
}
} // namespace hdlab

namespace hdlab::comm {

Path path_for(const Config& config, const Collective& op) {
    if (config.topology == Topology::Tp1Local) return Path::Local;
    if (!op.rows || !op.columns || op.rows > config.max_rows ||
        op.columns > config.max_columns || !config.polls)
        return Path::Invalid;
    if (config.topology == Topology::Tp3BlockInt8 || config.topology == Topology::Tp4BlockInt8) {
        switch (op.precision) {
        case CollectivePrecision::Default:
        case CollectivePrecision::BlockInt8: return Path::BlockInt8;
        case CollectivePrecision::Bf16: {
            if (!config.allow_bf16_override) return Path::Invalid;
            return op.rows >= config.staged_min_rows ? Path::Bf16Staged : Path::Bf16;
        }
        default: return Path::Invalid;
        }
    }
    if (config.topology != Topology::Tp2Selector) return Path::Invalid;
    if (op.precision != CollectivePrecision::Default) {
        if (op.precision == CollectivePrecision::FullFloat &&
            config.tp2 == Tp2Mode::LosslessReduceScatterAllGather) return Path::FullFloat;
        if (op.precision == CollectivePrecision::Bf16 &&
            config.tp2 == Tp2Mode::Bf16DirectP2P) return Path::Bf16;
        if (op.precision == CollectivePrecision::BlockInt8 &&
            config.tp2 == Tp2Mode::CompressedInt8) return Path::BlockInt8;
        return Path::Invalid;
    }
    switch (config.tp2) {
    case Tp2Mode::Bf16DirectP2P: return Path::Bf16;
    case Tp2Mode::LosslessReduceScatterAllGather:
        // Decode and short prefills keep the original precision and all-reduce.
        return Tp2Selector{config.tp2}.supports(op) ? Path::SplitFloat : Path::FullFloat;
    case Tp2Mode::CompressedInt8: return Path::BlockInt8;
    default: return Path::Invalid;
    }
}

Path transfer_path_for(const Config& config, const Collective& op) {
    const auto path = path_for(config, op);
    if (path == Path::Invalid || path == Path::Local) return path;
    const bool bf = path == Path::Bf16 || path == Path::Bf16Staged;
    const bool block = path == Path::BlockInt8;
    switch (config.comm_mode) {
    case CommMode::Direct:
        return bf ? Path::Bf16 : block ? Path::BlockInt8Direct : Path::FullFloat;
    case CommMode::Staged:
        return bf ? Path::Bf16Staged : block ? Path::BlockInt8Staged : Path::FloatStaged;
    case CommMode::Push:
        return bf ? Path::Bf16Push : block ? Path::BlockInt8Push : Path::FloatPush;
    case CommMode::CeRing: return Path::CeRing;
    case CommMode::HostMailbox: return Path::HostMailbox;
    case CommMode::Auto:
        if (uint64_t(op.rows) * op.columns > SIZE_MAX / sizeof(float)) return Path::Invalid;
        if (uint64_t(op.rows) * op.columns * sizeof(float) >= config.ce_ring_min_bytes)
            return Path::CeRing;
        break;
    default: return Path::Invalid;
    }
    if (config.topology == Topology::Tp3BlockInt8 || config.topology == Topology::Tp4BlockInt8) {
        if (path == Path::Bf16 && config.peer_push) return Path::Bf16Push;
        if (config.peer_push && path == Path::BlockInt8 && op.rows >= 4 && op.rows <= 24) return Path::BlockInt8Push;
    }
    return path;
}

bool plan_collective(const Config& c, Layout& out) {
    const auto count = static_cast<uint32_t>(c.topology);
    if (c.shard_degree != 1 && c.shard_degree != count) return false;
    if (c.shard_degree > 2 && (c.max_heads || c.max_head_dim)) return false;
    const auto path = path_for(c, Collective{0, 0, 0, c.max_rows, c.max_columns, true});
    if (path == Path::Invalid) return false;
    if (path == Path::Local && !c.allgather_bytes_per_row) {
        out = {0, Tp1Local::workspace_bytes};
        return true;
    }
    if (!c.max_rows || !c.polls || c.allgather_bytes_per_row % 8) return false;
    const uint64_t elements = path == Path::Local ? 0 : uint64_t(c.max_rows) * c.max_columns;
    if (elements > SIZE_MAX / sizeof(float)) return false;
    const uint64_t units = path == Path::BlockInt8
        ? uint64_t(c.max_rows) * ((uint64_t(c.max_columns) + 63) / 64) : elements;
    const uint64_t width = path == Path::BlockInt8 ? sizeof(Block64)
                         : path == Path::Bf16 ? sizeof(uint16_t) : sizeof(float);
    const auto transfer = transfer_path_for(c, {0, 0, 0, c.max_rows, c.max_columns, true});
    if (transfer == Path::Invalid) return false;
    // A ring receives up to count-1 FP32 planes of ceil(elements/count)
    // words in the contiguous staging area, even for compressed input.
    const uint64_t slots = count > 1 ? count + 2 : 2;
    const uint64_t mask = workspace_alignment - 1;
    const uint64_t limit = ((SIZE_MAX - sizeof(detail::Header)) / slots) & ~mask;
    if (units > limit / width) return false;
    uint64_t bytes = std::max(units * width, uint64_t(c.max_rows) * c.allgather_bytes_per_row);
    if (c.allow_bf16_override && uses_staging(count, path))
        bytes = std::max(bytes, elements * sizeof(uint16_t));
    if (bytes > limit) return false;
    if (c.shard_degree > 1 && c.topk_stride) {
        // One extra wire word per row for LSE. Wider legacy pair lists
        // already have room for a full top-64 row and its LSE.
        const uint64_t words = uint64_t(c.max_rows) *
            (uint64_t(c.topk_stride) + (c.topk_stride <= ShardedTopkLse::capacity));
        if (words > limit / sizeof(ScoredPair)) return false;
        bytes = std::max(bytes, words * sizeof(ScoredPair));
    }
    if (c.shard_degree == 2) {
        if (c.max_heads % 2 || (!c.max_heads != !c.max_head_dim)) return false;
        const uint64_t heads = uint64_t(c.max_rows) * (c.max_heads / 2);
        const uint64_t per_head = (uint64_t(c.max_head_dim) + 1) * sizeof(float);
        if (heads > limit / per_head) return false;
        bytes = std::max(bytes, heads * per_head);
    }
    const uint64_t stride = (bytes + mask) & ~mask;
    out = {stride, sizeof(detail::Header) + slots * stride};
    return true;
}

uint64_t host_mailbox_size(const Layout& layout) {
    return layout.bytes ? sizeof(detail::Header) + 2 * layout.stride : 0;
}

bool pack_block64_int8(const float* src, uint32_t count, Block64& out) {
    if (!src || reinterpret_cast<uintptr_t>(src) % alignof(float) ||
        count == 0 || count > Tp4BlockInt8::block_elements) return false;
    float peak = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!detail::finite(src[i])) return false;
        peak = std::max(peak, detail::magnitude(src[i]));
    }
    out = {};
    out.scale = detail::block_scale(peak);
    for (uint32_t i = 0; i < count; ++i) out.codes[i] = detail::quantize(src[i], out.scale);
    return true;
}

namespace {
bool valid_slice(const RankBuffers& r, uint64_t bytes) {
    const auto start = reinterpret_cast<uintptr_t>(r.data);
    return start && start % workspace_alignment == 0 && bytes <= r.bytes &&
           start <= UINTPTR_MAX - bytes;
}

bool overlaps(const void* a, uint64_t an, const void* b, uint64_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return an && bn && x < y + bn && y < x + an;
}

bool valid_mailbox(const RankBuffers& r, const Layout& layout) {
    const auto size = host_mailbox_size(layout);
    if (!valid_slice({r.host_mailbox, r.host_mailbox_bytes}, size) ||
        overlaps(r.host_mailbox, size, r.data, layout.bytes)) return false;
#ifdef __CUDACC__
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, r.host_mailbox) != cudaSuccess ||
        attr.type != cudaMemoryTypeHost || attr.devicePointer != r.host_mailbox ||
        attr.hostPointer != r.host_mailbox) return false;
#endif
    return true;
}

struct Range {
    const void* ptr;
    uint64_t bytes, alignment;
};

bool valid_ranges(std::initializer_list<Range> ranges, const RankBuffers* buffers,
                  uint32_t count, uint64_t bytes) {
    for (const auto& a : ranges) {
        if (!a.bytes) continue;
        const auto start = reinterpret_cast<uintptr_t>(a.ptr);
        if (!start || start % a.alignment || start > UINTPTR_MAX - a.bytes) return false;
        for (auto p = ranges.begin(); p != &a; ++p)
            if (overlaps(a.ptr, a.bytes, p->ptr, p->bytes)) return false;
        for (uint32_t i = 0; i < count; ++i)
            if (overlaps(a.ptr, a.bytes, buffers[i].data, bytes) ||
                overlaps(a.ptr, a.bytes, buffers[i].host_mailbox, buffers[i].host_mailbox_bytes))
                return false;
    }
    return true;
}

#ifndef __CUDACC__
bool run_host(const detail::Batch& b, const detail::Exchange& x) {
    using namespace detail;
    if (!begin(b)) return false;
    if (b.path == Path::AllGatherInt8) {
        const auto* input = static_cast<const uint16_t*>(x.send);
        for (uint64_t k = 0; k < b.groups(); ++k) {
            const auto col = k % b.groups_per_row() * 32;
            const auto start = k / b.groups_per_row() * b.op.columns + col;
            const auto n = std::min<uint64_t>(32, b.op.columns - col);
            float peak = 0;
            for (uint64_t j = 0; j < n; ++j) {
                const float value = widen(input[start + j]);
                if (!finite(value)) return fence_group(b);
                peak = std::max(peak, magnitude(value));
            }
            b.peaks(b.rank)[k] = bf16(peak);
            for (uint64_t j = 0; j < n; ++j)
                b.codes(b.rank)[start + j] = quantize(widen(input[start + j]), block_scale(peak));
        }
    } else if (b.allgather()) {
        for (uint64_t i = 0; i < b.send_count; ++i) send_item(b, x, i);
    } else if (b.exchange()) {
        for (uint64_t i = 0; i < b.send_words(); ++i) send_item(b, x, i);
        if (!barrier(b, Phase::Ready)) return false;
        const auto incoming = b.slots[b.rank]->incoming;
        if (x.received) *x.received = incoming;
        for (uint64_t i = 0; i < b.transfer_size(incoming); ++i) receive_item(b, x, i);
        return barrier(b, Phase::Done);
    } else if (b.block_wire()) {
        auto* packed = b.bank<Block64>(b.rank);
        for (uint64_t k = 0; k < b.blocks(); ++k) {
            const uint64_t col = (k % b.blocks_per_row()) * 64;
            const uint64_t row = k / b.blocks_per_row();
            const auto n = std::min<uint64_t>(64, b.op.columns - col);
            if (!pack_block64_int8(b.values + row * b.op.columns + col, n, packed[k]))
                return fence_group(b);
            if (b.path == Path::BlockInt8Push) {
                for (uint32_t dst = 0; dst < b.count; ++dst)
                    if (dst != b.rank) b.inbox<Block64>(dst, b.rank)[k] = packed[k];
            } else if (b.stage_data()) b.staging(b.rank)[k] = packed[k];
        }
    } else {
        for (uint64_t i = 0; i < b.elements(); ++i) send_float(b, i);
    }
    if (!barrier(b, Phase::Ready)) return false;
    if (b.path == Path::CeRing) {
        for (uint32_t step = 0; step < 2 * b.count - 1; ++step) {
            const auto part = ring_slice(b, step);
            for (uint64_t k = 0; k < part.size; ++k) ring_element(b, step, k);
            if (step == 2 * (b.count - 1)) break;
            if (!ring_barrier(b, 2 * step + 1)) return false;
            std::memcpy(ring_in(b, (b.rank + 1) % b.count), ring_out(b, step),
                        ring_words(b, step) * sizeof(float));
            if (!ring_barrier(b, 2 * step + 2)) return false;
        }
        return barrier(b, Phase::Done);
    }
    if (b.stage_data()) {
        for (uint32_t src = 0; src < b.count; ++src) {
            if (src != b.rank)
                std::memcpy(b.staging(src), b.payload(src, 2 + src), b.staging_bytes());
        }
    } else if (b.path == Path::SplitFloat) {
        for (uint64_t i = 0; i < b.elements(); ++i) sum_owned(b, i);
        if (!barrier(b, Phase::Sums)) return false;
    }
    if (b.path == Path::AllGatherInt8) {
        for (uint64_t i = 0; i < b.elements(); ++i) {
            const auto k = i / b.op.columns * b.groups_per_row() + i % b.op.columns / 32;
            for (uint32_t src = 0; src < b.count; ++src) decode_group_item(b, x, k, i, src);
        }
    } else if (b.allgather()) {
        for (uint64_t i = 0; i < b.send_count; ++i) receive_item(b, x, i);
    } else {
        for (uint64_t i = 0; i < b.elements(); ++i) finish_element(b, i);
    }
    return barrier(b, Phase::Done);
}
#endif
} // namespace

bool initialize_rank(const Config& c, const RankBuffers& r, uint64_t epoch, uint64_t first_seq) {
    Layout layout;
    if (!plan_collective(c, layout)) return false;
    if (!layout.bytes) return true;
    if (!valid_slice(r, layout.bytes) || !epoch || first_seq == UINT64_MAX) return false;
    detail::Header header{};
    header.seq.group_epoch = epoch;
    header.seq.collective_seq = first_seq;
    // No prior readers exist in a fresh arena. Seed the last two acknowledgements.
    if (first_seq) header.seq.done[(first_seq - 1) & 1] = first_seq;
    if (first_seq >= 2) header.seq.done[first_seq & 1] = first_seq - 1;
    if (c.local_mailbox) {
        header.mail = {};
        for (auto& box : header.mail.peers)
            for (unsigned k = 0; k < 2; ++k) box.done[k] = header.seq.done[k];
    }
    const bool host = c.comm_mode == CommMode::HostMailbox && c.topology != Topology::Tp1Local;
    if (host || r.host_mailbox || r.host_mailbox_bytes) {
        if (!valid_mailbox(r, layout)) return false;
        std::memcpy(r.host_mailbox, &header, sizeof(header));
    }
#ifdef __CUDACC__
    return cudaMemcpy(r.data, &header, sizeof(header), cudaMemcpyHostToDevice) == cudaSuccess;
#else
    std::memcpy(r.data, &header, sizeof(header));
    return true;
#endif
}

bool Transport::bind(const Config& c, const ProbeTable& t, uint32_t rank,
                     std::span<const RankBuffers> buffers) {
    Layout layout;
    const bool host = t.count > 1 && (c.comm_mode == CommMode::HostMailbox ||
                                      t.host_mailbox_fallback || needs_host_mailbox(t));
    if (count_ || !plan_collective(c, layout) ||
        validate_topology_with_fallback(t, host) != ProbeStatus::Ok ||
        t.count != static_cast<uint32_t>(c.topology) || rank >= t.count ||
        (layout.bytes && buffers.size() != t.count))
        return false;
#ifdef __CUDACC__
    int current = -1;
    if (layout.bytes && (cudaGetDevice(&current) != cudaSuccess ||
                         current != static_cast<int>(t.devices[rank].device_id)))
        return false;
#endif
    const auto mail_bytes = host_mailbox_size(layout);
    for (uint32_t i = 0; i < t.count && layout.bytes; ++i) {
        const auto& r = buffers[i];
        if ((!host && t.mapped[i] != t.devices[i].peer_mask) || !valid_slice(r, layout.bytes))
            return false;
        if (host) {
            if (!valid_mailbox(r, layout)) return false;
            for (uint32_t j = 0; j < t.count; ++j) {
                if (overlaps(r.host_mailbox, mail_bytes, buffers[j].data, layout.bytes) ||
                    (j < i && overlaps(r.host_mailbox, mail_bytes, buffers[j].host_mailbox, mail_bytes)))
                    return false;
            }
        }
        for (uint32_t j = 0; j < i; ++j)
            if (overlaps(r.data, layout.bytes, buffers[j].data, layout.bytes)) return false;
#ifdef __CUDACC__
        cudaPointerAttributes attr{};
        if ((!host || i == rank) &&
            (cudaPointerGetAttributes(&attr, r.data) != cudaSuccess ||
             attr.type != cudaMemoryTypeDevice || attr.devicePointer != r.data ||
             attr.device != static_cast<int>(t.devices[i].device_id)))
            return false;
        if (!host && t.count >= 2 &&
            (!r.copy_stream || !r.pack_done || !r.copy_done || r.pack_done == r.copy_done))
            return false;
#endif
        buffers_[i] = r;
    }
#ifdef __CUDACC__
    if (layout.bytes && !detail::preload_kernels()) return false;
#endif
    rank_ = rank;
    config_ = c;
    if (host) config_.comm_mode = CommMode::HostMailbox;
    layout_ = layout;
    count_ = t.count;
    local_sms_ = t.devices[rank].sm_count;
    min_sms_ = min_sm_count(t);
    return true;
}

bool Transport::enqueue(const Collective& op, void* values, DeviceSequence* device, void* stream) {
    if (!count_) return false;
    if (count_ == 1) return Tp1Local::run(op);
    const Path path = transfer_path_for(config_, op);
    if (path == Path::Invalid) return false;
    detail::Batch b{{}, static_cast<float*>(values), op, layout_.stride, rank_, count_,
                    config_.polls, path, config_.tp2};
    if (!valid_ranges({{values, b.elements() * sizeof(float), alignof(float)}},
                      buffers_, count_, layout_.bytes)) return false;
    return submit(b, {}, device, stream);
}

bool Transport::enqueue_slices(const Collective& op, float* values, uint32_t slices,
                               DeviceSequence* device, void* primary, void* aux) {
    if (slices != 1 && slices != 2) return false;
    if (slices == 1 || op.rows < 2 || count_ == 1) return enqueue(op, values, device, primary);
    if (!count_ || op.collective_seq >= UINT64_MAX - 1 ||
        transfer_path_for(config_, op) == Path::Invalid ||
        !valid_ranges({{values, uint64_t(op.rows) * op.columns * sizeof(float), alignof(float)}},
                      buffers_, count_, layout_.bytes)) return false;
    Collective first = op, second = op;
    first.rows = op.rows / 2;
    second.rows -= first.rows;
    if (aux && aux != primary) {
        // Sharing the ticket or staging banks across streams would race
        // begin()/Done. Fork after the producer and join both reductions.
        auto* lane = slice_lane_;
        if (!lane || lane == this || lane->rank_ != rank_ || lane->count_ != count_ ||
            base_seq_ || lane->base_seq_ || slice_seq_ == UINT64_MAX ||
            transfer_path_for(lane->config_, second) == Path::Invalid) return false;
        const auto& other = lane->buffers_[rank_];
        second.collective_seq = slice_seq_;
#ifdef __CUDACC__
        const auto& local = buffers_[rank_];
        auto fork = static_cast<cudaEvent_t>(local.pack_done);
        auto join = static_cast<cudaEvent_t>(other.copy_done);
        auto main = static_cast<cudaStream_t>(primary);
        auto side = static_cast<cudaStream_t>(aux);
        if (!main || !fork || !join || aux == local.copy_stream || primary == other.copy_stream ||
            cudaEventRecord(fork, main) != cudaSuccess || cudaStreamWaitEvent(side, fork, 0) != cudaSuccess)
            return false;
#endif
        if (!enqueue(first, values, device, primary)) return false;
        bool ok = lane->enqueue(second, values + uint64_t(first.rows) * op.columns, other.sequence(), aux);
#ifdef __CUDACC__
        if (cudaEventRecord(join, side) != cudaSuccess || cudaStreamWaitEvent(main, join, 0) != cudaSuccess)
            return false;
#endif
        if (ok) ++slice_seq_;
        return ok;
    }
    if (!enqueue(first, values, device, primary)) return false;
    ++second.collective_seq;
    return enqueue(second, values + uint64_t(first.rows) * op.columns, device, primary);
}

bool Transport::hdlab_comm_allgather_bytes(const Collective& op,
        std::span<const std::byte> send, std::span<std::byte> recv,
        DeviceSequence* device, void* stream) {
    const uint64_t bytes = uint64_t(op.rows) * op.columns;
    if (!count_ || !op.rows || op.rows > config_.max_rows || !op.columns || op.columns % 8 ||
        op.columns > config_.allgather_bytes_per_row || bytes > layout_.stride ||
        bytes > SIZE_MAX / count_ || send.size() != bytes || recv.size() < bytes * count_ ||
        !valid_ranges({{send.data(), bytes, 8}, {recv.data(), bytes * count_, 8}},
                      buffers_, count_, layout_.bytes)) return false;
    detail::Batch b{{}, nullptr, op, layout_.stride, rank_, count_, config_.polls,
                    count_ >= 2 && config_.comm_mode != CommMode::HostMailbox && bytes >= 65536 ? Path::AllGatherStaged : Path::AllGather,
                    config_.tp2, bytes / 8, bytes / 8};
    return submit(b, {send.data(), recv.data()}, device, stream);
}

bool Transport::hdlab_comm_allgather_bf16_int8(const Collective& op,
        std::span<const uint16_t> send, std::span<uint16_t> recv,
        DeviceSequence* device, void* stream) {
    if (!count_ || !op.rows || op.rows > config_.max_rows || !op.columns ||
        op.columns > config_.allgather_bytes_per_row / sizeof(uint16_t)) return false;
    detail::Batch b{{}, nullptr, op, layout_.stride, rank_, count_, config_.polls,
                    Path::AllGatherInt8, config_.tp2};
    const auto bytes = b.elements() * sizeof(uint16_t);
    if (bytes > SIZE_MAX / count_ || b.staging_bytes() > layout_.stride ||
        send.size() != b.elements() || recv.size() < b.elements() * count_ ||
        !valid_ranges({{send.data(), bytes, alignof(uint16_t)},
                       {recv.data(), bytes * count_, alignof(uint16_t)}},
                      buffers_, count_, layout_.bytes)) return false;
    return submit(b, {send.data(), recv.data()}, device, stream);
}

bool Transport::hdlab_comm_allgather_topk_lse(const Collective& op,
        std::span<const ScoredPair> local_pairs, std::span<const float> local_lse,
        std::span<ScoredPair> gathered_pairs, std::span<float> gathered_lse,
        uint32_t k_per_rank, DeviceSequence* device, void* stream) {
    if (!count_ || config_.shard_degree != count_ || !op.rows || op.rows > config_.max_rows ||
        !k_per_rank || k_per_rank > ShardedTopkLse::capacity || k_per_rank > config_.topk_stride ||
        op.columns != k_per_rank) return false;
    const uint64_t n = uint64_t(op.rows) * k_per_rank;
    const uint64_t rows = op.rows;
    if (n > SIZE_MAX / sizeof(ScoredPair) / count_ ||
        local_pairs.size() != n || local_lse.size() != rows ||
        gathered_pairs.size() < n * count_ || gathered_lse.size() < rows * count_ ||
        !valid_ranges({{local_pairs.data(), local_pairs.size_bytes(), alignof(ScoredPair)},
                       {local_lse.data(), local_lse.size_bytes(), alignof(float)},
                       {gathered_pairs.data(), n * count_ * sizeof(ScoredPair), alignof(ScoredPair)},
                       {gathered_lse.data(), rows * count_ * sizeof(float), alignof(float)}},
                      buffers_, count_, layout_.bytes)) return false;
    if (count_ == 1) {
#ifdef __CUDACC__
        auto compute = static_cast<cudaStream_t>(stream);
        return compute && cudaMemcpyAsync(gathered_pairs.data(), local_pairs.data(), local_pairs.size_bytes(),
                                          cudaMemcpyDeviceToDevice, compute) == cudaSuccess &&
               cudaMemcpyAsync(gathered_lse.data(), local_lse.data(), local_lse.size_bytes(),
                               cudaMemcpyDeviceToDevice, compute) == cudaSuccess;
#else
        std::memcpy(gathered_pairs.data(), local_pairs.data(), local_pairs.size_bytes());
        std::memcpy(gathered_lse.data(), local_lse.data(), local_lse.size_bytes());
        return true;
#endif
    }
    const auto words = n + rows;
    if (words > layout_.stride / sizeof(uint64_t)) return false;
    detail::Batch b{{}, nullptr, op, layout_.stride, rank_, count_, config_.polls,
                    Path::TopkLse, config_.tp2, words, words};
    return submit(b, {local_pairs.data(), gathered_pairs.data(), local_lse.data(), gathered_lse.data()},
                  device, stream);
}

bool Transport::hdlab_comm_exchange_topk_pairs(const Collective& op,
        std::span<const ScoredPair> send, std::span<ScoredPair> recv, uint64_t* received,
        DeviceSequence* device, void* stream) {
    if (!count_) return false;
    if (config_.shard_degree == 1) return true;
    const uint64_t limit = uint64_t(op.rows) * op.columns;
    if (!op.rows || op.rows > config_.max_rows || !op.columns ||
        op.columns > config_.topk_stride || send.size() > limit ||
        limit > SIZE_MAX / sizeof(ScoredPair) / (count_ - 1)) return false;
    const auto peer_pairs = limit * (count_ - 1);
    if (count_ > 2 && (send.size() != limit || recv.size() < peer_pairs)) return false;
    const auto capacity = std::min<uint64_t>(peer_pairs, recv.size());
    if (!valid_ranges({{send.data(), send.size_bytes(), alignof(ScoredPair)},
                       {recv.data(), capacity * sizeof(ScoredPair), alignof(ScoredPair)},
                       {received, sizeof(uint64_t), alignof(uint64_t)}},
                      buffers_, count_, layout_.bytes)) return false;
    detail::Batch b{{}, nullptr, op, layout_.stride, rank_, count_, config_.polls,
                    Path::TopkPairs, config_.tp2, send.size(), capacity};
    return submit(b, {send.data(), recv.data(), nullptr, nullptr, received}, device, stream);
}

bool Transport::hdlab_comm_exchange_head_partials_lse(const Collective& op,
        const HeadPartials& x, DeviceSequence* device, void* stream) {
    if (!count_) return false;
    if (config_.shard_degree == 1) return true;
    if (count_ != 2) return false;
    if (!op.rows || op.rows > config_.max_rows || !op.columns ||
        op.columns > config_.max_head_dim || !x.heads || x.heads % 2 ||
        x.heads > config_.max_heads ||
        (x.type != PartialType::Bf16 && x.type != PartialType::Float32))
        return false;
    const bool bf = x.type == PartialType::Bf16;
    const uint64_t width = bf ? sizeof(uint16_t) : sizeof(float);
    const uint64_t heads = uint64_t(op.rows) * (x.heads / 2);
    const uint64_t bytes = heads * op.columns * width;
    if (!valid_ranges({{x.partials, 2 * bytes, width},
                       {x.lse, 2 * heads * sizeof(float), alignof(float)},
                       {x.peer_partials, bytes, width},
                       {x.peer_lse, heads * sizeof(float), alignof(float)}},
                      buffers_, count_, layout_.bytes)) return false;
    detail::Batch b{{}, nullptr, op, layout_.stride, rank_, count_, config_.polls,
                    bf ? Path::HeadBf16 : Path::HeadFloat, config_.tp2, heads, heads};
    return submit(b, {x.partials, x.peer_partials, x.lse, x.peer_lse, nullptr, x.heads / 2},
                  device, stream);
}

bool Transport::submit(detail::Batch& b, const detail::Exchange& x,
                       DeviceSequence* device, void* stream) {
    b.local_mailbox = config_.local_mailbox;
    b.base_seq = base_seq_;
    if (device != buffers_[rank_].sequence()) return false;
    const bool host = config_.comm_mode == CommMode::HostMailbox && count_ > 1;
    if (host) b.device_header = static_cast<detail::Header*>(buffers_[rank_].data);
    for (uint32_t i = 0; i < count_; ++i)
        b.slots[i] = static_cast<detail::Header*>(host ? buffers_[i].host_mailbox : buffers_[i].data);
#ifdef __CUDACC__
    if (!stream || (!host && (uses_staging(count_, b.path) || b.exchange()) &&
                    stream == buffers_[rank_].copy_stream))
        return false;
    return detail::launch(b, x, buffers_[rank_], stream, local_sms_, min_sms_);
#else
    (void)stream;
    const bool ok = run_host(b, x);
    if (host) detail::mirror_sequence(b);
    return ok;
#endif
}

} // namespace hdlab::comm
