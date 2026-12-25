#include "collective_sm80.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>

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
            return op.rows >= bf16_staged_min_rows ? Path::Bf16Staged : Path::Bf16;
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

bool plan_collective(const Config& c, Layout& out) {
    if (c.shard_degree != 1 &&
        (c.shard_degree != 2 || c.topology != Topology::Tp2Selector))
        return false;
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
    const auto count = static_cast<uint32_t>(c.topology);
    const uint64_t slots = uses_staging(count, path) ? 2 + count : 2;
    const uint64_t mask = workspace_alignment - 1;
    const uint64_t limit = ((SIZE_MAX - sizeof(detail::Header)) / slots) & ~mask;
    if (units > limit / width) return false;
    uint64_t bytes = std::max(units * width, uint64_t(c.max_rows) * c.allgather_bytes_per_row);
    if (c.allow_bf16_override && uses_staging(count, path))
        bytes = std::max(bytes, elements * sizeof(uint16_t));
    if (bytes > limit) return false;
    if (c.shard_degree == 2) {
        const uint64_t pairs = uint64_t(c.max_rows) * c.topk_stride;
        if (pairs > limit / sizeof(ScoredPair)) return false;
        bytes = std::max(bytes, pairs * sizeof(ScoredPair));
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
            if (overlaps(a.ptr, a.bytes, buffers[i].data, bytes)) return false;
    }
    return true;
}

#ifndef __CUDACC__
bool run_host(const detail::Batch& b, const detail::Exchange& x) {
    using namespace detail;
    if (!begin(b)) return false;
    if (b.allgather()) {
        for (uint64_t i = 0; i < b.send_count; ++i) send_item(b, x, i);
    } else if (b.exchange()) {
        for (uint64_t i = 0; i < b.send_words(); ++i) send_item(b, x, i);
        if (!barrier(b, Phase::Ready)) return false;
        const auto incoming = b.slots[b.rank]->incoming;
        if (x.received) *x.received = incoming;
        for (uint64_t i = 0; i < b.transfer_size(incoming); ++i) receive_item(b, x, i);
        return barrier(b, Phase::Done);
    } else if (b.path == Path::BlockInt8) {
        auto* packed = b.bank<Block64>(b.rank);
        for (uint64_t k = 0; k < b.blocks(); ++k) {
            const uint64_t col = (k % b.blocks_per_row()) * 64;
            const uint64_t row = k / b.blocks_per_row();
            const auto n = std::min<uint64_t>(64, b.op.columns - col);
            if (!pack_block64_int8(b.values + row * b.op.columns + col, n, packed[k]))
                return fence_group(b);
            if (uses_staging(b.count, b.path)) b.staging(b.rank)[k] = packed[k];
        }
    } else {
        for (uint64_t i = 0; i < b.elements(); ++i) send_float(b, i);
    }
    if (!barrier(b, Phase::Ready)) return false;
    if (uses_staging(b.count, b.path)) {
        for (uint32_t src = 0; src < b.count; ++src) {
            if (src != b.rank)
                std::memcpy(b.staging(src), b.payload(src, 2 + src), b.staging_bytes());
        }
    } else if (b.path == Path::SplitFloat) {
        for (uint64_t i = 0; i < b.elements(); ++i) sum_owned(b, i);
        if (!barrier(b, Phase::Sums)) return false;
    }
    if (b.allgather()) {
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
    if (count_ || !plan_collective(c, layout) || validate_topology(t) != ProbeStatus::Ok ||
        t.count != static_cast<uint32_t>(c.topology) || rank >= t.count ||
        (layout.bytes && buffers.size() != t.count))
        return false;
#ifdef __CUDACC__
    int current = -1;
    if (layout.bytes && (cudaGetDevice(&current) != cudaSuccess ||
                         current != static_cast<int>(t.devices[rank].device_id)))
        return false;
#endif
    uint32_t min_sms = t.devices[rank].sm_count;
    for (uint32_t i = 0; i < t.count && layout.bytes; ++i) {
        const auto& r = buffers[i];
        if (t.mapped[i] != t.devices[i].peer_mask || !valid_slice(r, layout.bytes)) return false;
        for (uint32_t j = 0; j < i; ++j)
            if (overlaps(r.data, layout.bytes, buffers[j].data, layout.bytes)) return false;
#ifdef __CUDACC__
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, r.data) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice || attr.devicePointer != r.data ||
            attr.device != static_cast<int>(t.devices[i].device_id))
            return false;
        if ((t.count >= 3 || c.shard_degree == 2) &&
            (!r.copy_stream || !r.pack_done || !r.copy_done || r.pack_done == r.copy_done))
            return false;
#endif
        min_sms = std::min(min_sms, t.devices[i].sm_count);
        buffers_[i] = r;
        ids_[i] = static_cast<int>(t.devices[i].device_id);
    }
#ifdef __CUDACC__
    if (layout.bytes && !detail::preload_kernels()) return false;
#endif
    rank_ = rank;
    config_ = c;
    layout_ = layout;
    count_ = t.count;
    local_sms_ = t.devices[rank].sm_count;
    min_sms_ = min_sms;
    return true;
}

bool Transport::enqueue(const Collective& op, void* values, DeviceSequence* device, void* stream) {
    if (!count_) return false;
    if (count_ == 1) return Tp1Local::run(op);
    const Path path = path_for(config_, op);
    if (path == Path::Invalid) return false;
    detail::Batch b{{}, static_cast<float*>(values), op, layout_.stride, rank_, count_,
                    config_.polls, path, config_.tp2};
    if (!valid_ranges({{values, b.elements() * sizeof(float), alignof(float)}},
                      buffers_, count_, layout_.bytes)) return false;
    return submit(b, {}, device, stream);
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
                    count_ >= 3 && bytes >= 65536 ? Path::AllGatherStaged : Path::AllGather,
                    config_.tp2, bytes / 8, bytes / 8};
    return submit(b, {send.data(), recv.data()}, device, stream);
}

bool Transport::hdlab_comm_exchange_topk_pairs(const Collective& op,
        std::span<const ScoredPair> send, std::span<ScoredPair> recv, uint64_t* received,
        DeviceSequence* device, void* stream) {
    if (!count_) return false;
    if (config_.shard_degree == 1) return true;
    const uint64_t limit = uint64_t(op.rows) * op.columns;
    if (!op.rows || op.rows > config_.max_rows || !op.columns ||
        op.columns > config_.topk_stride || send.size() > limit)
        return false;
    const auto capacity = std::min<uint64_t>(limit, recv.size());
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
    b.base_seq = base_seq_;
    if (device != buffers_[rank_].sequence()) return false;
    for (uint32_t i = 0; i < count_; ++i)
        b.slots[i] = static_cast<detail::Header*>(buffers_[i].data);
#ifdef __CUDACC__
    if (!stream || ((uses_staging(count_, b.path) || b.exchange()) && stream == buffers_[rank_].copy_stream))
        return false;
    return detail::launch(b, x, ids_, buffers_[rank_], stream, local_sms_, min_sms_);
#else
    (void)stream;
    return run_host(b, x);
#endif
}

} // namespace hdlab::comm
