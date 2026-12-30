#include "dsv41_forward.hpp"
#include "core/sampling_parallel.hpp"
#include "dsv41_kernels.cuh"

namespace hdlab::dsv41 {
void Rank::argmax(const float *data, int n) {
    const unsigned ranks = unsigned(comm_config.topology);
    auto v = draft_shard(plan, id, ranks);
    if (!v.rows) throw std::invalid_argument("invalid draft rank");
    if (sm80_tp_local_argmax_pack(data, send, n, v.rows, 4 * v.rows, v.offset, 0, st) ||
        !comm.hdlab_comm_allgather_bytes({1, seq++, 41, unsigned(n), 16}, {send, size_t(n) * 16},
                                         {recv, size_t(n) * 16 * ranks}, ticket, st))
        throw std::runtime_error("argmax exchange");
    for (unsigned r = 0; r < ranks; r++)
        check(cudaMemcpy2DAsync(ws + 16 * r, 16 * ranks, recv + 16 * r * n, 16, 16, n,
                                cudaMemcpyDeviceToDevice, st));
    if (sm80_tp_ag_reduce_argmax(ws, result, n, ranks, st))
        throw std::runtime_error("argmax reduce");
}
namespace {
// Peer access is enabled before Rank::init. Each producer owns disjoint
// columns, including when the head is partitioned asymmetrically.
__global__ void check_finite_vec4(const float *src, int total, uint64_t *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((reinterpret_cast<uintptr_t>(src) & 15) == 0) {
        int v4 = total >> 2;
        if (i < v4) {
            float4 a = reinterpret_cast<const float4 *>(src)[i];
            if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) || !isfinite(a.w))
                atomicOr(reinterpret_cast<unsigned long long *>(bad), 1ull);
        } else if (i == v4) {
            for (int k = v4 << 2; k < total; ++k)
                if (!isfinite(src[k]))
                    atomicOr(reinterpret_cast<unsigned long long *>(bad), 1ull);
        }
    } else {
        for (int k = i; k < total; k += gridDim.x * blockDim.x)
            if (!isfinite(src[k]))
                atomicOr(reinterpret_cast<unsigned long long *>(bad), 1ull);
    }
}
// One dense histogram per penalized segment, shared by all its Verify rows.
__global__ void histogram(const unsigned *ids, const HistorySlice *slices, unsigned *bins) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    auto slice = slices[blockIdx.y];
    bins += blockIdx.y * (sample_vocab + chain_rows);
    if (i < slice.committed)
        atomicAdd(bins + ids[slice.start + i], 1u);
    else if (i < slice.committed + slice.chain)
        bins[sample_vocab + i - slice.committed] = ids[slice.start + i];
}
} // namespace

void Rank::init_sampler(const Options &opt) {
    if (id) {
        auto &event = exchange->ready[id];
        check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        if (!opt.replicate_lm_head) return;
    }
    auto &sampler = id ? local_sampler : *exchange;
    // Projection scratch is dead through the local sample's stream fence.
    if (id && bytes < sizeof(SampleWorkspace)) throw std::logic_error("DP sampler scratch");
    sampler.device = id ? reinterpret_cast<SampleWorkspace*>(ws) : mem.get<SampleWorkspace>(1);
    if (!id && plan.tp > 1 && comm_config.comm_mode == comm::CommMode::HostMailbox)
        check(cudaMallocHost(&exchange->host_logits, sizeof(exchange->device->logits)));
    const unsigned slots = opt.slots;
    counts = mem.get<unsigned>(slots * (sample_vocab + chain_rows));
    history_cap = opt.history_capacity();
    history_ids = mem.get<unsigned>(history_cap);
    check(cudaMallocHost(&host_ids, history_cap * sizeof(unsigned)));
    check(cudaMallocHost(&sampler.host, sizeof(SampleStaging)));
    sampler.host->desc.histogram_slots = slots;
}

void Rank::sample(std::span<const Segment> segments, std::span<const int> input, bool verify,
                  std::span<int64_t> chosen, bool local) {
    auto &batch = local && id ? local_sampler : *exchange;
    auto *dev = batch.device;
    auto *results = &batch.host->results;
    if (chosen.empty() || chosen.size() > sample_rows || segments.size() > max_draft_slots)
        throw std::invalid_argument("sampling capacity");
    unsigned n = chosen.size();
    const unsigned ranks = local ? 1 : unsigned(comm_config.topology);
    auto v = local ? Vocab{0, sample_vocab} : draft_shard(plan, id, ranks);
    if (!v.rows) throw std::invalid_argument("invalid draft rank");
    int total_logits = int(n) * v.rows;
    int vec_elems = (total_logits >> 2) + 1;
    check_finite_vec4<<<(vec_elems + 255) / 256, 256, 0, st>>>(logits, total_logits, hashes + 120);
    check(cudaGetLastError());
    // Mailbox groups cannot issue peer copies. Each producer writes disjoint pinned columns.
    float *dst = batch.host_logits ? batch.host_logits : dev->logits[0];
    if (!local) check(cudaMemcpy2DAsync(dst + v.offset, sizeof(dev->logits[0]), logits, size_t(v.rows) * sizeof(float),
                            size_t(v.rows) * sizeof(float), n,
                            batch.host_logits ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, st));
    if (id && !local) {
        check(cudaEventRecord(batch.ready[id], st));
        batch.publish(1u << (id - 1));
    }
    if (!id || local) {
        unsigned stride = (sampling_parts(n) * part_bytes + compact_bytes) / sizeof(Candidate);
        if (size_t(stride) * n > std::size(dev->scratch))
            throw std::runtime_error("sampling scratch capacity");
        auto &desc = batch.host->desc;
        unsigned row = 0, cursor = 0, top_rows = 0, masks = 0, commits = 0;
        unsigned histories = 0, longest = 0;
        for (const auto &seg : segments) {
            if (seg.length <= 0 || size_t(seg.row) > input.size() || size_t(seg.length) > input.size() - seg.row ||
                (verify && (unsigned(seg.length) > max_chain_rows || unsigned(seg.row) != row)) ||
                row + (verify ? seg.length : 1) > n || unsigned(seg.slot) >= std::size(dev->results.commits))
                throw std::invalid_argument("invalid sample segment");
            if (seg.use_proposal) {
                if (!verify || controls.k > max_draft_k || unsigned(seg.length - 1) > controls.k)
                    throw std::invalid_argument("invalid proposal length");
                commits = std::max(commits, unsigned(seg.slot + 1));
            }
            const auto &s = seg.sampling;
            unsigned *bins = nullptr;
            if (s.penalties()) {
                if (histories >= desc.histogram_slots) throw std::runtime_error("sampler histogram capacity");
                bins = counts + histories * (sample_vocab + chain_rows);
                // Rebuild from committed state, including restored prefixes.
                // Verify appends [anchor, draft...] after the dense histogram.
                if (cursor + seg.history.size() + seg.length > history_cap)
                    throw std::runtime_error("sampler history overflow");
                unsigned start = cursor;
                auto end = std::copy(seg.history.begin(), seg.history.end(), host_ids + cursor);
                auto ids = input.subspan(seg.row, seg.length);
                cursor = std::copy(ids.begin(), ids.end(), end) - host_ids;
                unsigned chain = verify ? seg.length : 0;
                desc.history[histories++] = {start, cursor - start - chain, chain};
                longest = std::max(longest, cursor - start);
            }
            TokenMask mask{};
            if (s.mask) {
                mask = {dev->masks[masks], sample_vocab / 32};
                if (masks < std::size(batch.host->masks))
                    std::copy_n(s.mask, mask.count, batch.host->masks[masks]);
                else
                    check(cudaMemcpyAsync(dev->masks[masks], s.mask, sizeof(dev->masks[0]),
                                          cudaMemcpyHostToDevice, st));
                ++masks;
            }
            for (int j = 0; j < (verify ? seg.length : 1); ++j, ++row) {
                desc.inputs[row] = {local ? logits + size_t(row) * sample_vocab : dev->logits[row], sample_vocab, bins, mask, {}, s.params(j),
                                    verify && bins ? unsigned(j + 1) : 0u,
                                    seg.use_proposal && size_t(j) < seg.verifiable()
                                        ? slot_proposals + seg.slot * controls.k + j : nullptr};
                if (seg.use_proposal && size_t(j) < seg.verifiable())
                    desc.chain[row] = input[row + 1];
                desc.buffers[row] = {dev->scratch + row * stride, stride,
                                     dev->results.top[row], sample_top};
                if (s.logprobs_k)
                    top_rows = row + 1;
            }
        }
        if (row != n) throw std::invalid_argument("missing sample rows");
        const size_t staged = std::min<size_t>(masks, std::size(batch.host->masks));
        if (staged)
            check(cudaMemcpyAsync(dev->masks, batch.host->masks, staged * sizeof(dev->masks[0]),
                                  cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(&dev->desc, &desc, sizeof(desc), cudaMemcpyHostToDevice, st));
        if (histories) {
            check(cudaMemsetAsync(counts, 0, histories * (sample_vocab + chain_rows) * sizeof(unsigned), st));
            check(cudaMemcpyAsync(history_ids, host_ids, cursor * sizeof(unsigned), cudaMemcpyHostToDevice, st));
            histogram<<<dim3((longest + 255) / 256, histories), 256, 0, st>>>(history_ids, dev->desc.history,
                                                                            counts);
            check(cudaGetLastError());
        }
        batch.wait((1u << (ranks - 1)) - 1);
        for (unsigned peer = 1; peer < ranks; ++peer)
            check(cudaStreamWaitEvent(st, batch.ready[peer], 0));
        if (!local && batch.host_logits)
            check(cudaMemcpyAsync(dev->logits, batch.host_logits, n * sizeof(dev->logits[0]),
                                  cudaMemcpyHostToDevice, st));
        auto &r = dev->results;
        check(launch_sample_parallel(dev->desc.inputs, dev->desc.buffers, r.outputs, r.status, n, st));
        // Rows are packed with variable K. Each segment is a single chain,
        // so its step-major stride is one and its bonus follows the prefix.
#if HDLAB_DSV41_DRAFTER
        for (const auto &seg : segments)
            if (seg.use_proposal)
                check(dsv41_verify_chain_accept(r.outputs + seg.row, r.status + seg.row,
                                                dev->desc.chain + seg.row, 1, seg.verifiable(), nullptr,
                                                r.commits + seg.slot, st, seg.length));
#else
        for (const auto &seg : segments)
            if (seg.use_proposal)
                throw std::logic_error("drafter disabled in this build");
#endif
        // Avoid copying 128 long chains back for an ordinary decode.
        size_t bytes = top_rows ? offsetof(SampleResults, top) + top_rows * sizeof(r.top[0])
                                : offsetof(SampleResults, commits) + commits * sizeof(r.commits[0]);
        check(cudaMemcpyAsync(results, &r, bytes, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));
        for (unsigned i = 0; i < n; ++i)
            if (results->status[i] != SampleStatus::Ok ||
                results->outputs[i].chosen.token >= sample_vocab ||
                results->outputs[i].top_count > desc.inputs[i].params.logprobs_k)
                throw std::runtime_error("invalid parallel sample");
        for (const auto &seg : segments)
            if (seg.use_proposal && results->commits[seg.slot].status != SampleStatus::Ok)
                throw std::runtime_error("invalid draft verification");
        if (!local) batch.publish(SampleExchange::complete);
    } else {
        batch.wait(SampleExchange::complete);
    }
    for (unsigned i = 0; i < n; ++i)
        chosen[i] = results->outputs[i].chosen.token;
}
} // namespace hdlab::dsv41
