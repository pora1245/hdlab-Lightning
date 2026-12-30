#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20_ops.cuh"
#include "quant/fitq20/fitq20_prefill.cuh"
#endif
#include "dsv41_attn_plan.hpp"
#include "dsv41_yoco.hpp"
#include "dsv41_dbo.hpp"
#if HDLAB_DSV41_EXPERIMENTAL
#include "dsv41_dcp.hpp"
#endif
#include <cuda_fp16.h>
#include <exception>
#include "dsv41_forward.hpp"
#include "comm/collective_sm80.cuh"
#include "dsv41_kernels.cuh"
#include "dsv41_plan.hpp"
#include "dsv41_mhc_plan.hpp"
#include "core/bf16_tc_gemm.cuh"
#include <numeric>
#include <optional>
#if HDLAB_DSV41_QUANT_MXFP
#include "dsv41_mxfp4_int8.hpp"
#endif
#include <cstdlib>
#include <cstdio>
#include <utility>
#if HDLAB_ENABLE_QUANT_FITQ20
#include "epilogue/prefill_dense.cuh"
#endif

unsigned dsv41_mla_v2_launches();

namespace hdlab::dsv41 {
namespace {
bool trace_mla_ranks() {
    const char* flag=std::getenv("HDLAB_DSV41_MLA_RANK_TRACE");
    return flag && flag[0]=='1';
}
constexpr int H = 5120, attention_width = 64 * 512;
#if !HDLAB_DSV41_EXPERIMENTAL
constexpr int dcp_top_k = 512;
#endif
constexpr size_t mid_bytes = 512ull * 6 * 2304 * sizeof(BFloat);
#define RUN(call)                                                                                            \
    do {                                                                                                     \
        int rc = (call);                                                                                     \
        if (rc)                                                                                              \
            throw std::runtime_error(std::string(#call) + " returned " + std::to_string(rc));                \
    } while (0)
template <typename T, typename U>
__global__ void convert_rows(T *to, const U *from) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    to[i] = T(from[i]);
}
// Build the similarity table once from the replicated BF16 router rows.
// Row order keeps the table deterministic even on heterogeneous ranks.
__global__ void router_cosines(const BFloat *gate, float *similarity) {
    int a = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    float xy = 0, xx = 0, yy = 0;
    for (int j = t; j < H; j += 32) {
        float x = float(gate[a * H + j]), y = float(gate[b * H + j]);
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    for (int k = 16; k; k >>= 1) {
        xx += __shfl_down_sync(~0u, xx, k);
        yy += __shfl_down_sync(~0u, yy, k);
        xy += __shfl_down_sync(~0u, xy, k);
    }
    if (!t) similarity[a * 384 + b] = xx && yy ? xy * rsqrtf(xx * yy) : 0;
}

// One warp per source expert. Exclude self and break ties by global ID.
__global__ void select_neighbors(const float *cosines, int *neighbors, float *similarity) {
    int row = blockIdx.x, lane = threadIdx.x;
    float scores[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        int col = lane + 32 * j;
        scores[j] = col == row ? -INFINITY : cosines[row * 384 + col];
    }
    for (int k = 0; k < sere_neighbors; ++k) {
        float best = -INFINITY;
        int id = 384;
#pragma unroll
        for (int j = 0; j < 12; ++j)
            if (scores[j] > best) {
                best = scores[j];
                id = lane + 32 * j;
            }
        for (int d = 16; d; d >>= 1) {
            float other = __shfl_xor_sync(~0u, best, d);
            int col = __shfl_xor_sync(~0u, id, d);
            if (other > best || (other == best && col < id)) {
                best = other;
                id = col;
            }
        }
        if (!lane) {
            neighbors[row * sere_neighbors + k] = id;
            similarity[row * sere_neighbors + k] = best;
        }
        #pragma unroll
        for (int j = 0; j < 12; ++j)
            if (lane + 32 * j == id) scores[j] = -INFINITY;
    }
}
__global__ void rebase_dense_top(int *top, int delta) {
    int j = blockIdx.x * dcp_top_k + threadIdx.x;
    top[j] = rebase_dense_id(top[j], delta);
}
// Invalidate the part of a decoder ring preceding a bounded replay.
__global__ void clip_history(int *ids, int start, int floor) {
    int pos = start + blockIdx.x, j = threadIdx.x;
    if (max(0, pos - 127) + j < floor) ids[blockIdx.x * 128 + j] = -1;
}
__global__ void mask_logits(float *data, const unsigned *mask, Vocab v) {
    int j = blockIdx.x * 256 + threadIdx.x, id = v.offset + j;
    if (j < v.rows && !(mask[id / 32] & (1u << (id % 32))))
        data[blockIdx.y * v.rows + j] = -INFINITY;
}
__global__ void init_indptr(int *main, int *extra, int m) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r <= m) {
        main[r] = r * 128;
        extra[r] = r * 512;
    }
}
__global__ void init_rows(int *pos, int64_t *positions, float *pre, int start, bool batch, int count,
                          const int *starts = nullptr) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < count) {
        pos[r] = starts ? starts[r] : row_position(start, r, batch);
        positions[r] = pos[r];
        reinterpret_cast<float4 *>(pre)[r] = make_float4(1, 0, 0, 0);
    }
}
__global__ void lookup(const int *tokens, Vocab v, const BFloat *embed, const uint8_t *codes,
                       const uint16_t *scale, float *values, int *pos,
                       int64_t *positions, int start, float *pre, bool batch) {
    int r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, t = tokens[r] - v.offset;
    values[r * H + j] = (unsigned)t < (unsigned)v.rows ?
        (codes ? (int(codes[size_t(t) * H + j]) - 128) * __half2float(__ushort_as_half(scale[t]))
               : float(embed[size_t(t) * H + j])) : 0.f;
    if (!j && pos) {
        pos[r] = row_position(start, r, batch);
        positions[r] = pos[r];
        reinterpret_cast<float4 *>(pre)[r] = make_float4(1, 0, 0, 0);
    }
}
__global__ void residual(BFloat *h, const float *values, const BFloat *y, const float *post,
                         const float *comb, BFloat *tap, const int *row_map = nullptr) {
    int r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    h += r * 4 * H + j;
    float a[4];
    for (int k = 0; k < 4; k++)
        a[k] = post || tap ? float(h[k * H]) : 0.f;
    if (tap) {
        tap[r * H + j] = .25f * (a[0] + a[1] + a[2] + a[3]);
        return;
    }
    float x = values ? float(BFloat(values[r * H + j])) : float(y[(row_map ? row_map[r] : r) * H + j]);
    for (int k = 0; k < 4; k++) {
        float z = 0;
        if (post)
            for (int t = 0; t < 4; t++)
                z += a[t] * comb[r * 16 + t * 4 + k];
        h[k * H] = post ? z + x * post[r * 4 + k] : x;
    }
}
__global__ void qnorm(BFloat *x, const BFloat *w) {
    __shared__ float sum[256];
    int t = threadIdx.x;
    x += blockIdx.x * 1280;
    float v = 0;
    for (int i = t; i < 1280; i += 256)
        v += float(x[i]) * float(x[i]);
    sum[t] = v;
    for (int i = 128; i; i /= 2) {
        __syncthreads();
        if (t < i)
            sum[t] += sum[t + i];
    }
    __syncthreads();
    for (int i = t; i < 1280; i += 256)
        x[i] = float(x[i]) * rsqrtf(sum[0] / 1280 + 1e-20f) * float(w[i]);
}
#if HDLAB_ENABLE_QUANT_FITQ10
__global__ void prepare_routes(const BFloat *x, float *input, const int *ids, const int *map,
                               const float *weights, Route *routes, unsigned topk) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    input[i] = float(x[i]);
    if (i < gridDim.x / 20 * topk)
        routes[i] = {i / topk, ids[i] < 0 ? UINT32_MAX : unsigned(map[ids[i]]), weights[i], i % topk};
}
#endif
#if HDLAB_DSV41_QUANT_MXFP
__global__ void swiglu(BFloat *gate, const BFloat *up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float g = gate[i], u = up[i];
    g = g > 10 ? 10 : g;
    u = u > 10 ? 10 : u < -10 ? -10 : u;
    gate[i] = g / (1 + expf(-g)) * u;
}
#endif
__global__ void combine(float *values, const BFloat *shared, const float *fitq, const BFloat *mx,
                        int count, bool round_shared) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = fitq ? fitq[i] : 0.f;
    if (mx)
        for (int k = 0; k < count; k++)
            v += float(mx[(i / H * count + k) * H + i % H]);
    if (shared)
        v += float(shared[i]);
    // Match small_m's fused BF16 add before the collective (including INT8 collectives).
    values[i] = round_shared ? float(BFloat(v)) : v;
}
__global__ void digest(const unsigned *data, int n, uint64_t *hash, uint64_t *flag, bool bf) {
    unsigned long long h = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        unsigned x = data[i];
        if (bf && ((x & 0x7f80) == 0x7f80 || (x & 0x7f800000) == 0x7f800000))
            atomicOr((unsigned long long *)flag, 1ull);
        unsigned long long z = (uint64_t(i) << 32) | x;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h ^= z ^ (z >> 31);
    }
    for (int i = 16; i; i /= 2)
        h ^= __shfl_xor_sync(0xffffffff, h, i);
    if (!(threadIdx.x % 32))
        atomicXor(reinterpret_cast<unsigned long long *>(hash), h);
}
__global__ void finite_logits(const float *p, int n, uint64_t *flag) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && !isfinite(p[i]))
        atomicOr(reinterpret_cast<unsigned long long *>(flag), 1ull);
}
} // namespace
void Rank::clear_decode_graphs() {
    cudaSetDevice(device);
    for (auto bank : {std::span<DecodeGraphs>(decode_graphs), std::span<DecodeGraphs>(lane_graphs)}) {
        for (auto& key : bank) {
            for (auto& part : key.parts)
                if (part.exec) cudaGraphExecDestroy(part.exec);
            key = {};
        }
    }
}
void Rank::drain() noexcept {
    if (device < 0) return;
    cudaSetDevice(device);
    for (auto stream : {st, aux, dma, engram_stream, copy, slice_copy, ce_copy})
        if (stream) cudaStreamSynchronize(stream);
}
Rank::~Rank() {
    if (device < 0) return;
    drain();
#if HDLAB_ENABLE_QUANT_FITQ20
    fitq20::destroy_dense_plan(prefill_lt);
    fitq20::destroy_dense_plan(engram_lt);
    fitq20::destroy_dense_plan(shared_plan);
#endif
    for (auto e : engram_ready) if (e) cudaEventDestroy(e);
    for (auto e : engram_begin) if (e) cudaEventDestroy(e);
    if (host_mailbox) cudaFreeHost(host_mailbox);
    if (!id && exchange && exchange->host_logits) cudaFreeHost(exchange->host_logits);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    for (auto &r : external)
        if (r.proposal_graph) cudaGraphExecDestroy(r.proposal_graph);
#endif
    for (auto &step : graphs)
        for (auto &part : step.parts)
            if (part.exec)
                cudaGraphExecDestroy(part.exec);
    clear_decode_graphs();
    for (auto ptr : h_comp_slots)
        if (ptr)
            cudaFreeHost(ptr);
    if (h_verify_accepted)
        cudaFreeHost(h_verify_accepted);
    if (exchange && exchange->ready[id])
        cudaEventDestroy(exchange->ready[id]);
    if (local_sampler.host) cudaFreeHost(local_sampler.host);
    if (host_ids)
        cudaFreeHost(host_ids);
    if (!id && exchange && exchange->host)
        cudaFreeHost(exchange->host);
    if (host_embed_ids) cudaFreeHost(host_embed_ids);
    if (host_embed_stage)
        cudaFreeHost(host_embed_stage);
    for (auto event : events)
        if (event)
            cudaEventDestroy(event);
    for (auto event : {ce_packed, ce_done, kv_fence, packed, done, slice_packed, slice_done, aux_fork, aux_join, mhc_join, ev_step_start, ev_step_end})
        if (event)
            cudaEventDestroy(event);
    for (auto s : {fallback, copy, dma, engram_stream, primary_aux, slice_copy, ce_copy})
        if (s)
            cudaStreamDestroy(s);
}
void Rank::init(int rank, const Options &opt, const Config &cfg, const PartitionPlan &partition,
                const ExpertPartitionPlan &ep, int sm_count,
                comm::Config cc, comm::RankBuffers &rb, const float *confidence) {
    id = rank;
    device = opt.device_ids.at(rank);
    if (!owner) {
        windows.resize(opt.slots);
        if (opt.enable_dspark) mtp.resize(opt.slots);
        compressors.resize(opt.slots);
    }
    graphs.resize(decode_keys + opt.slots);
    controls.k = opt.draft_proposal_max_k;
    comm_config = cc;
#if HDLAB_DSV41_DRAFTER
    prob_draft = opt.enable_dspark && enabled_by_default("HDLAB_DSV41_PROB_DRAFT");
#endif
    plan = partition;
    if (plan.replicate_lm_head != opt.replicate_lm_head)
        throw std::logic_error("inconsistent lm_head placement");
    if (!owner && opt.replicate_lm_head) mem.limit = opt.rank_budget.at(id);
    for (int i = 0, src = -1; i < 40; ++i)
        sources[i] = cfg.kv[i] ? ++src : src;
    local_sm = sm_count;
#if HDLAB_DSV41_QUANT_MXFP
    auto quant = Int8Options::parse(std::getenv("HDLAB_DSV41_MXFP4_INT8"),
                                    std::getenv("HDLAB_DSV41_MXFP4_INT8_MIN_M"));
    mxfp4_int8_enabled = quant.enabled;
    mxfp4_int8_min_m = quant.min_m;
#endif
    check(cudaSetDevice(device));
    for (auto s : {&copy, &dma})
        check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    if (owner) {
        priority = partitioned = true;
        st = static_cast<cudaStream_t>(owner->lane->priority_stream());
        aux = static_cast<cudaStream_t>(owner->lane->priority_aux_stream());
    } else {
        total_sm = sm_count;
        check(cudaStreamCreateWithFlags(&fallback, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&primary_aux, cudaStreamNonBlocking));
        select_worker(false);
    }
    for (auto e : {&kv_fence, &packed, &done, &aux_fork, &aux_join, &mhc_join})
        check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    if (opt.timetable_events) {
        check(cudaEventCreate(&ev_step_start));
        check(cudaEventCreate(&ev_step_end));
        if (opt.timetable_detail && (!id || trace_mla_ranks() || std::getenv("HDLAB_FITQ20_RANK_TIMING")))
            for (auto &event : events)
                check(cudaEventCreate(&event));
    }
    RUN(hdlab_mhc_init(device));
    RUN(sm80_router_align_init(device));
    comm::Layout layout;
    if (!comm::plan_collective(cc, layout))
        throw std::runtime_error("collective plan");
    rb = {mem.get<uint8_t>(layout.bytes), layout.bytes, copy, packed, done};
    if (cc.comm_mode == comm::CommMode::HostMailbox && plan.tp > 1) {
        rb.host_mailbox_bytes = comm::host_mailbox_size(layout);
        check(cudaHostAlloc(&host_mailbox, rb.host_mailbox_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(host_mailbox, 0, rb.host_mailbox_bytes);
        rb.host_mailbox = host_mailbox;
    }
#if HDLAB_ENABLE_QUANT_FITQ20
    if (cfg.format == CheckpointFormat::Fitq20) {
        constexpr unsigned words = 2 * fitq20::DecodePolicy::ticket_count;
        split_tickets = mem.get<unsigned>(words);
        if (opt.expert_diagnostics)
            expert_counts = mem.get<unsigned>(cfg.num_layers);
        check(cudaMemsetAsync(split_tickets, 0, words * sizeof(unsigned), st));
    }
#endif
    decode_tiles = enabled_by_default("HDLAB_FITQ20_DECODE_TILES");
    split_decode = enabled_by_default("HDLAB_FITQ20_SPLIT_K");
    short_wide_split = std::getenv("HDLAB_FITQ20_SHORT_WIDE_SPLIT") &&
                       enabled_by_default("HDLAB_FITQ20_SHORT_WIDE_SPLIT");
    group_decode = enabled_by_default("HDLAB_FITQ20_GROUPED_MOE");
    if (fused_ring && cfg.format == CheckpointFormat::Fitq20) {
        const char* env = std::getenv("HDLAB_TP_DECODE_WIRE");
        const std::string_view wire = env ? env : "q8";
        if (wire == "q8") decode_wire = comm::RowWire::Q8;
        else if (wire == "bf16") decode_wire = comm::RowWire::Bf16;
        else if (wire != "legacy") throw std::invalid_argument("invalid HDLAB_TP_DECODE_WIRE");
        std::fprintf(stderr, "decode_wire rank=%d mode=%s bytes_per_row=%zu tiles=%d\n", id, wire.data(),
                     decode_wire == comm::RowWire::Q8 ? comm::Q8Transport::bytes(fused_ring->width) :
                     comm::row_payload_bytes(decode_wire, fused_ring->width), int(decode_tiles));
    }
    if (fused_ring) {
        auto &ring = *fused_ring;
        if (decode_wire == comm::RowWire::Q8)
            check(ring.q8.initialize(id, ring.width, ring.tp_size, mem, st));
        ring.inbox[id] = mem.get<float>(ring.floats_per_rank());
        ring.ready[id] = mem.get<uint64_t>(ring.flags_per_rank());
        check(cudaMemsetAsync(ring.ready[id], 0, ring.flags_per_rank() * sizeof(uint64_t), st));
        ring.moments[id] = mem.get<float>(2 * ring.capacity * ring.stripes);
        ring.completed[id] = mem.get<unsigned>(ring.capacity);
        check(cudaMemsetAsync(ring.completed[id], 0, ring.capacity * sizeof(unsigned), st));
        ring.local_abort[id] = mem.get<uint32_t>(1);
        check(cudaMemsetAsync(ring.local_abort[id], 0, sizeof(uint32_t), st));
        if (!id) ring.abort = ring.local_abort[id];
    }
    if (!comm::initialize_rank(cc, rb, 1))
        throw std::runtime_error("rank initialization");
    ticket = rb.sequence();
    if (opt.use_slices()) {
        auto second = opt.slice_config();
        if (!comm::plan_collective(second, layout)) throw std::runtime_error("slice plan");
        check(cudaStreamCreateWithFlags(&slice_copy, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&slice_packed, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&slice_done, cudaEventDisableTiming));
        slice_buffers = {mem.get<uint8_t>(layout.bytes), layout.bytes, slice_copy, slice_packed, slice_done};
        if (!comm::initialize_rank(second, slice_buffers, 1)) throw std::runtime_error("slice initialization");
    }
    int m = opt.rows, n = opt.context, pages = (n + 63) / 64;
    d_base_seq = mem.get<uint64_t>(3);
    if (opt.enable_dspark) d_mtp_len = mem.get<int>(3);
    if (options.host_embed) {
        check(cudaMallocHost(&host_embed_stage, size_t(m) * H * sizeof(*host_embed_stage)));
        check(cudaMallocHost(&host_embed_ids, 2ull * m * sizeof(int)));
        embed_slots.resize(cfg.vocab_size);
    }
    if (opt.batch_comp) {
        for (int i = 0; i < 4; ++i) {
            d_comp_slots[i] = mem.get<BatchCompSlot>(opt.slots);
            check(cudaMallocHost(&h_comp_slots[i], opt.slots * sizeof(BatchCompSlot)));
        }
        d_verify_accepted = mem.get<int>(opt.slots);
        check(cudaMallocHost(&h_verify_accepted, opt.slots * sizeof(int)));
    }
    int *pt = nullptr;
    if (!owner) {
        if (opt.pool_pages) {
            pages = opt.pool_pages;
            if (!page_tables.configure(opt.slots, opt.logical_pages(), pages) ||
                !initialize_pages(page_tables, mem.get<int>(page_tables.entries())))
                throw std::runtime_error("page table initialization");
            check(cudaDeviceSynchronize());
        } else {
            std::vector<int> page(pages);
            std::iota(page.begin(), page.end(), 0);
            pt = mem.get<int>(pages, page.data());
        }
#if HDLAB_DSV41_QUANT_FITQ20
        if (cfg.format == CheckpointFormat::Fitq20 && fitq20::init_gpu() != DispatchStatus::Ok)
            throw std::runtime_error("FITQ20 pre-seal kernel setup failed");
        if (cfg.format == CheckpointFormat::Fitq20)
            split_resident = fitq20::decode_state().resident;
#endif
        storage->weights.load(mem, cfg, id, plan, ep, confidence, options.host_embed);
        if (plan.replicate_lm_head)
            std::fprintf(stderr, "lm_head_loaded rank=%d allocated=%zu budget=%zu\n", id, mem.allocated, mem.limit);
#if HDLAB_DSV41_QUANT_FITQ20
        if (cfg.format == CheckpointFormat::Fitq20)
            storage->weights.fitq20_rank.m1 = fitq20::decode_state().m1;
        for (const auto &layer : weights.fitq20_rank.experts) {
            if (layer.empty()) throw std::invalid_argument("empty routed expert table");
            const auto &basis = layer.front().gate;
            for (const auto &slot : layer)
                for (auto *w : {&slot.gate, &slot.up})
                    if (w->rot_in != basis.rot_in || w->sign_in != basis.sign_in ||
                        w->a8_block_size != basis.a8_block_size)
                        throw std::invalid_argument("routed FITQ20 gate/up require a shared input rotation");
            storage->weights.fitq20_rank.stream_decode.push_back(fitq20::supports_stream_decode(layer));
            storage->weights.fitq20_rank.families.push_back(fitq20::route_family(layer));
            storage->d_experts.push_back(mem.get<fitq20::Fitq20ExpertSlot>(layer.size(), layer.data()));
        }
#endif
    }
    const int local = weights.local_experts, inter = weights.inter_width;
    router_barrier = mem.get<int32_t>(64);
    check(cudaMemsetAsync(router_barrier, 0, 256, st));
    vocab_mask = mem.get<unsigned>(129280 / 32);
    map = weights.routed_map;
    active_row_mask = mem.get<uint8_t>(m);
    if (owner) {
        neighbors = owner->neighbors;
        similarity = owner->similarity;
        std::copy_n(owner->keys, 4, keys);
        std::copy_n(owner->indices, 4, indices);
        std::copy_n(owner->window_layer_base, 40, window_layer_base);
    } else {
        for (int i = 0; i < 4; i++) {
            int ratio = i == 3 ? 1 : 2;
            for (auto &slot : compressors)
                slot[i] = {ratio, 0, mem.get<float>(512), mem.get<float>(512)};
            int size = opt.pool_pages ? rows_per_page(ratio) : 64;
            int count = opt.pool_pages ? pages : (pages + ratio - 1) / ratio;
            size_t rows = size_t(pages) * 64 / ratio + 64;
            keys[i] = {mem.get<uint8_t>(rows * 384), pt, size, count};
            indices[i] = {mem.get<uint8_t>(rows * 68), pt, size, count};
        }
        auto ring = mem.get<uint8_t>(opt.slots * 40 * Window::slots * Window::bytes);
        for (int i = 0; i < 40; ++i) {
            window_layer_base[i] = ring;
            for (auto &slot : windows) {
                slot[i].ring = ring;
                ring += Window::slots * Window::bytes;
            }
        }
    }
    d_slots = mem.get<int>(batch_rows);
    d_starts = mem.get<int>(batch_rows);
    d_batch_visible = mem.get<int>(batch_rows);
    d_kv_offsets = mem.get<int>(batch_rows);
    d_batch_page_table = mem.get<int>(opt.batch_table_entries());
    if (opt.capture_taps || opt.enable_dspark)
        tap_layout.internal = TapLayout::mask(opt.tap_layer_ids, cfg.num_layers);
#if HDLAB_DSV41_QUANT_MXFP
    static_assert(dsv41_mxfp4_int8_workspace_bytes(512, 6, H, 2304) <= mid_bytes);
#endif
    const bool fitq = cfg.format == CheckpointFormat::Fitq20;
    if (fitq) {
        bytes = projection_bytes(m, local, inter);
        shared_ws_bytes = shared_bytes(m);
    } else {
    bytes = std::max({logits_cap,
#if HDLAB_ENABLE_QUANT_FITQ10
                      size_t(fitq_bytes(std::min(m, 512))),
#endif
#if HDLAB_DSV41_QUANT_MXFP
                      sm80_mxfp8_decode_workspace_bytes(std::min(m, 192), attention_width),
                      size_t(sm80_woa_workspace_bytes(std::min(m, 512), 8, 1024, 4096, 4)),
                      sm80_mxfp4_moe_mid_m_workspace_bytes(224, 6, local, H, inter),
                      sm80_mxfp4_moe_small_m_ep_n_workspace_bytes(24, local, inter),
#endif
#if HDLAB_DSV41_QUANT_FITQ20
                      size_t(fitq20::moe_device_workspace_bytes(std::min(m, 512), H, inter, 6)),
#endif
                     });
    shared_ws_bytes = std::max({
#if HDLAB_DSV41_QUANT_FITQ20
                                size_t(fitq20::moe_routed_workspace_bytes(std::min(m, 512), H, 2304, 1)),
#endif
#if HDLAB_DSV41_QUANT_MXFP
                                sm80_mxfp8_decode_workspace_bytes(std::min(m, 192), H),
#endif
                                size_t(max_shared_rows) * H * sizeof(BFloat),
                                size_t(32) * 512 * 24 * sizeof(float),
                                size_t(512) * H * sizeof(BFloat)});
    }
    auto layout_bytes = bind(nullptr, opt, local, plan.head[id].rows, bytes, shared_ws_bytes, fitq);
    bind(mem.get<uint8_t>(layout_bytes), opt, local, plan.head[id].rows, bytes, shared_ws_bytes, fitq);
#if HDLAB_ENABLE_QUANT_FITQ20
    if (m >= 64 && weights.format == CheckpointFormat::Fitq20 &&
        enabled_by_default("HDLAB_FITQ20_PLAN2") && enabled_by_default("HDLAB_FITQ20_DENSE_LT"))
        prefill_lt = fitq20::create_dense_plan();
#endif
    if (!owner && opt.routing.sere_threshold > 0) {
        constexpr unsigned pairs = 384 * sere_neighbors;
        static_assert(logits_cap >= 384 * 384 * sizeof(float));
        auto cosines = reinterpret_cast<float *>(ws);
        neighbors = mem.get<int>(40 * pairs);
        similarity = mem.get<float>(40 * pairs);
        for (int i = 0; i < 40; ++i) {
            router_cosines<<<dim3(384, 384), 32, 0, st>>>(weights.layers[i].router, cosines);
            select_neighbors<<<384, 32, 0, st>>>(cosines, neighbors + i * pairs, similarity + i * pairs);
        }
        check(cudaGetLastError());
    }
    static_assert(max_shared_rows <= shared_x_offset && shared_x_offset + H <= slice_width);
    if (plan.shared[id].rows > max_shared_rows)
        throw std::logic_error("shared projection exceeds scratch capacity");
#if HDLAB_ENABLE_QUANT_FITQ20
    // After attention, Q is dead until the next layer. Its entire allocation
    // is exclusive to shared experts from aux_fork through aux_join. Keep
    // gate/up in slice, routed scratch in ws, and the mHC mix in shared_ws.
    shared_prefill = {shared_ws,shared_ws_bytes,aux};
    const size_t q_bytes = size_t(m)*attention_width*sizeof(*q);
    if (q_bytes > shared_ws_bytes && !(uintptr_t(q)&255))
        shared_prefill = {q,q_bytes,aux};
    if (prefill_lt) {
        shared_plan = fitq20::create_dense_plan();
        if (!shared_plan) throw std::runtime_error("shared FITQ LT initialization");
        if (fused_ring && decode_wire == comm::RowWire::Q8 &&
            epilogue::OutputColumns::supported(H) && enabled_by_default("HDLAB_Q8_COLUMNS")) {
            check(cudaStreamCreateWithFlags(&ce_copy,cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&ce_packed,cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&ce_done,cudaEventDisableTiming));
        }
    }
#endif
    hashes = mem.get<uint64_t>(121 + out.panels.size());
    init_sampler(opt);
#if HDLAB_DSV41_DRAFTER
    if (prob_draft || (opt.external() && opt.relax.fuzzy_js_max > 0))
        slot_proposals = owner ? owner->slot_proposals : mem.get<DraftProposal>(opt.slots * controls.k);
    if (prob_draft) {
        gathered = mem.get<DraftTopK>(opt.slots * plan.tp * 16);
        draft_controls = mem.get<DraftControls>(1);
        if (bytes < opt.slots * controls.k * sizeof(DraftProposal))
            throw std::logic_error("draft scratch capacity");
    }
#endif
    int max_head = opt.head_rows();
#if HDLAB_DSV41_DRAFTER
    if (opt.enable_dspark) {
        bias_logits = mem.get<float>(opt.slots * plan.head[id].rows);
        final_hidden = mem.get<BFloat>(max_head * H);
        prob = mem.get<float>(max_head);
        if (!owner) {
            auto p = mem.get<uint8_t>(opt.slots * 3 * 192 * 584);
            check(cudaMemsetAsync(p, 0, opt.slots * 3 * 192 * 584, st));
            for (auto &slot : mtp)
                for (auto &w : slot) {
                    w.ring = p;
                    p += 192 * 584;
                }
        }
    }
#endif
    if (opt.target_verify) {
        for (auto &scratch : verify)
            scratch = {mem.get<float>(max_head * 512),
                       mem.get<float>(max_head * 512),
                       mem.get<BFloat>(max_head * 512),
                       mem.get<BFloat>(max_head * 128),
                       cs.visible,
                       mem.get<int>(max_head),
                       mem.get<int>(max_head)};
    }
    check(cudaStreamSynchronize(st));
    const bool trace_engram = opt.engram_prefetch && opt.timetable_detail && opt.timetable_events && !id;
    for (auto &event : engram_ready)
        check(cudaEventCreateWithFlags(&event, trace_engram ? cudaEventDefault : cudaEventDisableTiming));
    if (trace_engram)
        for (auto &event : engram_begin) check(cudaEventCreate(&event));
    if (opt.engram_prefetch) {
        check(cudaStreamCreateWithFlags(&engram_stream, cudaStreamNonBlocking));
    }
#if HDLAB_ENABLE_QUANT_FITQ20
    // Warm the in-house dense kernels
    // before the first timed prefill. Only disposable activation scratch
    // is used. No KV, history, routing or decoder state is published.
    if (prefill_lt && !owner && enabled_by_default("HDLAB_FITQ20_LT_WARMUP")) {
        const auto &first = weights.layers[0];
        auto warm = [&](MX mx, BFloat* src, unsigned capacity, BFloat* dst, unsigned width, bool integer) {
            if (!mx.fq || mx.fq->cols > capacity || mx.fq->rows > width) return;
            const auto &w = *mx.fq;
            check(cudaMemsetAsync(src,0,size_t(m)*w.cols*sizeof(BFloat),st));
            fitq20::DenseGroup g{matrix_view(src,m,w.cols),matrix_view(dst,m,w.rows),w};
            const auto required=fitq20::rht_workspace_bytes(m,w.cols,w.cols)+size_t(w.rows)*w.cols;
            Workspace a{ws,bytes,st}, b{partial,size_t(m)*6*H*sizeof(*partial),st};
            if (required>a.bytes && required<=b.bytes) std::swap(a,b);
            auto rc = fitq20::plan2_dense(prefill_lt,{&g,1},a,false,integer,nullptr,b);
            if (rc == DispatchStatus::Invalid) throw std::runtime_error("FITQ LT prefill warmup");
        };
        warm(first.qa,x,H,qr,1280,true);
        warm(first.qb,qr,1280,q,attention_width,true);
        warm(first.ob,slice,slice_width,y,H,true);
        check(cudaStreamSynchronize(st));
        const auto& shared = weights.fitq20_rank.shared.front();
        const unsigned d = shared.gate.rows;
        if (d && d <= slice_width/2) {
            check(cudaMemsetAsync(x,0,size_t(m)*H*sizeof(*x),aux));
            auto status = fitq20::plan2_shared(shared_plan,matrix_view(x,m,H),matrix_view(y,m,H),
                shared,weights.clamp_limit,shared_prefill,matrix_view(slice,m,d),
                matrix_view(slice+size_t(m)*d,m,d));
            if (status == DispatchStatus::Invalid) throw std::runtime_error("shared FITQ LT warmup");
            check(cudaStreamSynchronize(aux));
        }
    }
    if (prefill_lt && opt.engram_prefetch) engram_lt = fitq20::create_dense_plan();
#endif
#if HDLAB_DSV41_QUANT_FITQ20
    uint8_t *engram_ws = nullptr;
#endif
    layer_views = weights.layers;
    for (auto &layer : layer_views) {
        layer.indexer.scratch = ws;
        layer.indexer.bytes = bytes;
        if (opt.engram_prefetch && layer.engram.q && enabled_by_default("HDLAB_ENGRAM_LOCAL_ABORT"))
            layer.engram.local_abort = mem.get<uint32_t>(1);
#if HDLAB_DSV41_QUANT_FITQ20
        if (layer.engram.fq) {
            // Keep space for the A8 basis and at least one weight/output tile at long M.
            const size_t scratch = std::max<size_t>(32ull << 20,
                fitq20::rht_workspace_bytes(m,layer.engram.fq->cols,layer.engram.fq->cols) + (16ull << 20));
            if (!engram_ws) engram_ws = mem.get<uint8_t>(scratch);
            layer.engram.scratch = engram_ws;
            layer.engram.lt = engram_lt;
            layer.engram.bytes = scratch;
        }
#endif
    }
}
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
void Rank::init_external(const Options &opt, std::span<const ExternalModel> models) {
    for (auto &entry : models) {
        auto &cp = entry.checkpoint;
        auto &c = cp.config();
        ExtTargetHead target{};
        if (c.shares_target_lm_head)
            target = ExtTargetHead::bind(weights, plan.head[id], H);
        auto &r = external.emplace_back();
        r.role = entry.role;
        auto bytes = cp.plan_vram_bytes();
        const auto *base = owner ? &owner->external.at(external.size() - 1) : nullptr;
        r.model = base ? base->model :
            std::make_shared<ExtDrafterRank>(cp.load_rank(mem.get<uint8_t>(bytes), bytes, target));
        unsigned k = std::min<unsigned>(c.max_block_k, opt.draft_proposal_max_k);
        unsigned batch = opt.external_batch();
        if (c.sparse_mla) {
            for (auto layer : {28,32,36})
                if (sources[layer] != 3 || !layer_views[layer].indexer.weights_proj)
                    throw std::invalid_argument("DFly2 requires L28/32/36 on the final KV plane");
            if (!sparse_top) {
                sparse_top = mem.get<int>(3ull * opt.rows * 512);
                accepted_top = owner ? owner->accepted_top : mem.get<int>(3ull * opt.slots * 512);
            }
            r.context = mem.get<ExtMlaContext>(batch);
        }
        auto workspace = r.model->workspace_bytes(batch, k);
        r.workspace = {mem.get<uint8_t>(workspace), workspace};
        tap_layout.external |= TapLayout::mask(c.target_layer_ids, layer_views.size());
        r.capture = mem.get<BFloat>(size_t(opt.rows) * c.tap_width());
        r.committed = base ? base->committed : mem.get<BFloat>(size_t(opt.slots) * c.tap_width());
        r.seeds = mem.get<BFloat>(size_t(batch) * k * c.draft_hidden_size);
        r.output = {mem.get<ExtDraftStep>(batch * k), mem.get<unsigned>(batch)};
    }
}

__global__ void external_seed(const BFloat *embedding, BFloat *seeds, int width, int start) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j < width) {
        float phase = float(start + t) * powf(10000.f, -float(j & ~1) / width);
        // Bound the intrinsic argument even at the largest position.
        const double turns = nearbyint(double(phase) * 0.15915494309189533577);
        const float angle = float(__fma_rn(turns, -6.28318530717958647693, double(phase)));
        seeds[t * width + j] = float(embedding[t * H + j % H]) + (j & 1 ? __cosf(angle) : __sinf(angle));
    }
}

void Rank::propose_external(int model, std::span<const ExternalSlot> slots, unsigned k, float threshold,
                            std::span<ExtDraftStep> result) {
    auto &r = external.at(model);
    auto &c = r.model->config;
    // A private DFlash head has a single producer. Other ranks participate
    // only in a sharded embedding lookup when the host table is disabled.
    const bool producer = !result.empty();
    if (!producer && options.host_embed) return;
    unsigned batch = slots.size(), rows = batch * k;
    std::vector<int> ids(rows, noise_token), anchors(batch);
    for (unsigned b = 0; b < batch; ++b) {
        ids[b * k] = anchors[b] = slots[b].anchor;
        if (!producer) continue;
        // Capture storage is idle between target passes. Pack only committed
        // features, transposing [slot,tap,H] into [tap,batch,H].
        check(cudaMemcpy2DAsync(r.capture + b * H, batch * H * 2,
                                r.committed + size_t(slots[b].slot) * c.tap_width(), H * 2,
                                H * 2, c.target_layer_ids.size(), cudaMemcpyDeviceToDevice, st));
    }
    check(cudaMemcpyAsync(tokens, ids.data(), rows * sizeof(int), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(pos, anchors.data(), batch * sizeof(int), cudaMemcpyHostToDevice, st));
    if (options.host_embed) {
        gather_embedding(host_embed, ids, host_embed_stage, H, embed_codes);
        check(cudaMemcpyAsync(y, host_embed_stage, rows * H * 2, cudaMemcpyHostToDevice, st));
    } else {
        lookup<<<dim3(20, rows), 256, 0, st>>>(tokens, plan.embed[id], weights.embed, weights.embed_codes,
                                             weights.embed_scale, values, nullptr, nullptr, 0, nullptr, false);
        if (plan.tp > 1 && !comm.enqueue({1, seq++, 0, rows, H, false, CollectivePrecision::Bf16},
                                         values, ticket, st))
            throw std::runtime_error("external embedding reduction");
        if (!producer) {
            check(cudaStreamSynchronize(st));
            return;
        }
        convert_rows<<<rows * H / 256, 256, 0, st>>>(y, values);
    }
    for (unsigned b = 0; b < batch; ++b)
        external_seed<<<dim3((c.draft_hidden_size + 255) / 256, k), 256, 0, st>>>(
            y + b * k * H, r.seeds + b * k * c.draft_hidden_size, c.draft_hidden_size, slots[b].start);
    ExtDraftInput input{batch, k, reinterpret_cast<uint16_t *>(r.capture),
                        reinterpret_cast<uint16_t *>(r.seeds), pos, threshold, true};
    std::vector<ExtMlaContext> contexts;
    if (r.context) {
        const auto &p = keys[3];
        for (auto &slot : slots)
            contexts.push_back({p.data, accepted_top + size_t(slot.slot)*3*512, unsigned(slot.start),
                                unsigned(p.size*p.count), unsigned(p.size)});
        check(cudaMemcpyAsync(r.context,contexts.data(),batch*sizeof(ExtMlaContext),cudaMemcpyHostToDevice,st));
    }
    r.workspace.stream = st;
    auto propose = c.kind == DrafterKind::Eagle3 ? eagle3_propose_rank : dflash2_propose_rank;
    auto submit = [&] {
        RUN(int(propose(*r.model, input, r.output, r.workspace, local_sm, r.context)));
    };
    // Capture only device work. Inputs, page views and anchors were refreshed
    // above. One warm shape per model bounds graph memory under varying K.
    if (!r.context || !options.cuda_graph || partitioned) {
        submit();
    } else if (r.graph_batch != batch || r.graph_k != k || r.graph_cutoff != threshold) {
        if (r.proposal_graph) check(cudaGraphExecDestroy(std::exchange(r.proposal_graph, nullptr)));
        r.graph_batch = batch;
        r.graph_k = k;
        r.graph_cutoff = threshold;
        submit();
    } else {
        if (!r.proposal_graph) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            try {
                submit();
            } catch (...) {
                cudaStreamEndCapture(st, &graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            check(cudaStreamEndCapture(st, &graph));
            auto status = cudaGraphInstantiate(&r.proposal_graph, graph, 0);
            cudaGraphDestroy(graph);
            check(status);
        }
        check(cudaGraphLaunch(r.proposal_graph, st));
    }
    check(cudaMemcpyAsync(result.data(), r.output.steps, rows * sizeof(ExtDraftStep), cudaMemcpyDeviceToHost, st));
    DeviceSequence state{};
    check(cudaMemcpyAsync(&state, ticket, sizeof(state), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    if (state.error || state.collective_seq != seq)
        throw std::runtime_error("external drafter collective sequence failure");
}
#endif

Pages Rank::slot_pages(Pages p, int slot, int count, int stride) const {
    if (page_tables.device.data) {
        p.table = page_tables.device[slot];
        return p;
    }
    p.count /= count;
    p.data += size_t(slot) * p.count * p.size * stride;
    return p;
}
namespace {
CompressionScratch at_row(CompressionScratch scratch, int row) {
    scratch.kv += row * 512;
    scratch.score += row * 512;
    scratch.latent += row * 512;
    scratch.key += row * 128;
    scratch.visible += row;
    scratch.positions += row;
    scratch.slots += row;
    return scratch;
}
} // namespace
// Commit only the accepted row. Dense selections include the SWA prefix,
// DCP publishes logical IDs, and fast MLA already uses global physical IDs.
__global__ void publish_selection(const int *selected, int stride, int *dst, Pages cache,
                                  int prefix, int base, int visible, bool physical_ids) {
    unsigned j = threadIdx.x;
    int id = selected[blockIdx.x * stride + j];
    if (!physical_ids) {
        id -= prefix;
        id = unsigned(id) < unsigned(visible) ? physical_row<64>(cache.table,id) : -1;
        if (id >= 0) id += base;
    }
    dst[blockIdx.x*512+j] = id;
}
void Rank::finish_verify(const Segment &seg, int matched, int partitions) {
    for (auto &w : windows[seg.slot])
        RUN(w.verify(matched, st));
    for (int i = 0; i < 4; i++) {
        auto k = slot_pages(keys[i], seg.slot, partitions, 384);
        auto index = slot_pages(indices[i], seg.slot, partitions, 68);
        RUN(compressors[seg.slot][i].commit_or_rollback(seg.start + matched + 1, at_row(verify[i], seg.row),
                                                        k, index, rope[compressors[seg.slot][i].ratio] + 64 * seg.row, st, true));
    }
}
void Rank::finish_verify_batch(std::span<const Segment> segs, std::span<const int> matched) {
    for (size_t k = 0; k < segs.size(); ++k) {
        if (matched[k] < 0 || matched[k] >= segs[k].length)
            throw std::runtime_error("invalid accepted prefix");
        h_verify_accepted[k] = matched[k] + 1;
    }
    check(cudaMemcpyAsync(d_verify_accepted, h_verify_accepted, segs.size() * sizeof(int),
                          cudaMemcpyHostToDevice, st));
    for (int s = 0; s < 4; ++s) {
        RUN(finish_comp_batch(verify[s], compressors[0][s].ratio, d_comp_slots[s], segs.size(),
                              d_verify_accepted, st));
        for (size_t k = 0; k < segs.size(); ++k)
            finish_comp_slot(compressors[segs[k].slot][s], h_comp_slots[s][k], h_verify_accepted[k]);
    }
    for (size_t k = 0; k < segs.size(); ++k)
        for (auto &w : windows[segs[k].slot])
            RUN(w.verify(matched[k], st));
}
void Rank::emit_timeline(bool detail, bool draft) const {
    const auto ctx = timetable::current;
    auto elapsed = [&](cudaEvent_t event) {
        float ms;
        check(cudaEventElapsedTime(&ms, ev_step_start, event));
        return uint64_t(ms * 1e6);
    };
    const auto start_ns = end_ns - elapsed(ev_step_end);
    // Reuse formatted rank labels across steps.
    static const auto names = [] {
        std::array<std::pair<std::string, std::string>, max_tp> result;
        for (int r = 0; r < max_tp; ++r)
            result[r] = {r ? "gpu_rank" + std::to_string(r) + "_busy" : "gpu_step_busy",
                         "rank=" + std::to_string(r)};
        return result;
    }();
    timetable::sink(names[id].first.c_str(), start_ns, end_ns, ctx.step, ctx.rows, names[id].second.c_str());
    if (detail && !draft && trace_mla_ranks()) {
        for (int j=0; j+1<ne; ++j)
            if (bucket[j]==ProfMla)
                timetable::sink("gpu_rank_mla",start_ns+elapsed(events[j]),start_ns+elapsed(events[j+1]),
                                ctx.step,ctx.rows,names[id].second.c_str());
    }
    if (id && detail && ne>1 && std::getenv("HDLAB_FITQ20_RANK_TIMING")) {
        static constexpr const char* labels[]{"gpu_embed","gpu_mhc","gpu_qkv","gpu_comp_index",
            "gpu_mla","gpu_wo","gpu_attn_sp","gpu_router","gpu_fitq","gpu_mxfp4","gpu_shared",
            "gpu_allreduce","gpu_engram","gpu_head","gpu_ingest"};
        static_assert(std::size(labels)==ProfHostGap);
        for (int i=1; i<ne; ++i) {
            const auto b=unsigned(bucket[i-1]);
            if (b<std::size(labels))
                timetable::sink(labels[b],start_ns+elapsed(events[i-1]),start_ns+elapsed(events[i]),
                                ctx.step,ctx.rows,names[id].second.c_str());
        }
    }
    if (id || !detail) return;
    // These intervals overlap the bucket totals. Anchor both streams to
    // the same clock and preserve the original ProfEmbed boundaries.
    if (!draft && engram_begin[0]) {
        for (int j=0; j<2; ++j) {
            float begin{}, duration{};
            check(cudaEventElapsedTime(&begin,ev_step_start,engram_begin[j]));
            check(cudaEventElapsedTime(&duration,engram_begin[j],engram_ready[j]));
            const auto t = int64_t(start_ns) + int64_t(begin*1e6);
            timetable::sink(j ? "gpu_wkv_l14" : "gpu_wkv_l1", t, t+int64_t(duration*1e6),
                            ctx.step,ctx.rows,"timeline=overlap");
        }
    }
    if (ne >= 4 && bucket[0] == ProfEmbed && bucket[1] == ProfEmbed && bucket[2] == ProfEmbed) {
        static constexpr const char* spans[]{"gpu_embed_setup","gpu_embed_gather_h2d","gpu_embed_init"};
        for (int j=0; j<3; ++j)
            timetable::sink(spans[j],start_ns+elapsed(events[j]),start_ns+elapsed(events[j+1]),
                            ctx.step,ctx.rows,"timeline=detail");
    }
    // The Engram mark precedes the stream dependency. Its successor is
    // the first mHC mark after the Engram kernel. Draft has only a head.
    uint64_t cursor = start_ns;
    auto stage = [&](const char *name, cudaEvent_t event) {
        auto stop = event == ev_step_end ? end_ns : start_ns + elapsed(event);
        timetable::sink(name, cursor, stop, ctx.step, ctx.rows, "timeline=exact");
        cursor = stop;
    };
    bool first = true;
    for (int i = 0; i + 1 < ne; ++i) {
        if (bucket[i] == ProfEngram) {
            stage(first ? "gpu_stage_pre_l1" : "gpu_stage_pre_l14", events[i]);
            stage(first ? "gpu_stage_engram_l1" : "gpu_stage_engram_l14", events[i + 1]);
            first = false;
        } else if (bucket[i] == ProfHead) {
            if (!draft)
                stage("gpu_stage_post_l14", events[i]);
            else
                cursor = start_ns + elapsed(events[i]);
            stage("gpu_stage_head", ev_step_end);
        }
    }
}
void Rank::run(std::span<const int> input, std::span<const Segment> segments, Phase phase, int partitions,
               const Options &opt, const EngramTables &tables,
               const std::array<std::shared_future<void>, 2> &ready,
               bool full, bool timing) {
    struct GraphAbortGuard {
        SampleExchange *ex;
        int uncaught = std::uncaught_exceptions();
        ~GraphAbortGuard() {
            if (ex && std::uncaught_exceptions() > uncaught)
                ex->graph_abort();
        }
    } graph_abort_guard{exchange};
    const auto host = !id && timetable::sink ? timetable::current : timetable::Context{};
    timetable::Span launch("drv_gpu_launch", "", host);
    // Both marks stay outside fixed() so graph replay measures this invocation.
    if (ev_step_start)
        check(cudaEventRecord(ev_step_start, st));
    int m = input.size();
    bool draft = phase == Phase::Propose, verifying = phase == Phase::Verify;
    const auto &first_segment = segments.front();
    const int chunk_start = first_segment.start;
    const int chunk_len = m;
    const bool prefill = phase == Phase::Prefill;
    const bool kv_only = prefill && first_segment.kv_only;
    const int ced_cut = opt.ced_geometry.cut;
    const int crossing = first_segment.ced_prefix;
    const auto compressed = [&](int i) { return crossing && i==ced_cut; };
    const int floor = first_segment.swa_floor;
    const bool replay = opt.yoco_replay_tokens && phase == Phase::Prefill;
    const auto yoco = YocoPrefillPlan::plan(std::max(first_segment.prompt_tokens, chunk_start + m), replay,
        {opt.yoco_replay_tokens, 21, 40, 128, opt.draft_max_k});
    const auto suffix = yoco.slice_rows_for_layer(21, chunk_start, m);
    Segment decoder = first_segment;
    const bool skip_decoder = !suffix.row_count;
    bool masked = std::any_of(segments.begin(), segments.end(), [](auto &seg) {
        return seg.active_rows < unsigned(seg.length);
    });
    if (masked)
        for (auto &seg : segments) {
            check(cudaMemsetAsync(active_row_mask + seg.row, 1, seg.active_rows, st));
            if (seg.active_rows < unsigned(seg.length))
                check(cudaMemsetAsync(active_row_mask + seg.row + seg.active_rows, 0, seg.length - seg.active_rows, st));
        }
    bool capture = !draft && (opt.capture_taps || std::any_of(segments.begin(), segments.end(),
                                                              [](auto &seg) { return seg.ingest; }));
    auto v = plan.head[id];
    for (auto &seg : segments)
        if (seg.slot >= 0 && !seg.start && !draft) {
            if (opt.enable_dspark)
                for (auto &w : mtp[seg.slot]) {
                    w.len = 0;
                    check(cudaMemsetAsync(w.ring, 0, 192 * 584, st));
                }
            for (auto &c : compressors[seg.slot])
                c.len = 0;
            for (auto &w : windows[seg.slot])
                w.len = 0;
        }
    ne = 0;
    out = {};
    if (verifying) relaxed_masks.fill(0);
    // Each mark starts an interval. Keep the original seven component boundaries
    // alongside the finer buckets (-1 precedes the first legacy interval).
    const bool profile = timing && (!opt.timetable_detail || !id || (m>32 && events[0]));
    auto mark = [&](ProfileBucket op, int part) {
        if (profile) {
            if (ne >= timing_capacity)
                throw std::logic_error("timing event capacity");
            // Only standalone, unsealed benchmark calls request timing without a timetable.
            if (!opt.timetable_detail && !events[ne])
                check(cudaEventCreate(&events[ne]));
            bucket[ne] = op;
            component[ne] = part;
            check(cudaEventRecord(events[ne++], st));
        }
    };
    bool kv_aux_pending = false, mhc_aux_pending = false, aux_armed = false;
    int tc_panels = 0;
    const bool trace_prefill = timing && opt.timetable_detail && !draft && !verifying && m >= int(comm::Q8Transport::ce_rows);
    const unsigned mla_begin = trace_prefill ? dsv41_mla_v2_launches() : 0;
    unsigned row_panels = 0, wo_parts = 0, down_parts = 0;
    unsigned grouped_panels = 0, fallback_rows = 0, wo_batches = 0, router_panels = 0;
    unsigned dense_i8 = 0, shared_lt = 0;
    unsigned staged_panels = 0, reuse_panels = 0;
    auto reduce_slice = [&](int op, int offset, int count, cudaStream_t stream) {
        if (plan.tp == 1) return;
        auto precision = plan.tp == 2 ? CollectivePrecision::Default : !op || count <= 3 ? CollectivePrecision::Bf16 : CollectivePrecision::BlockInt8;
        Collective collective{1, seq++, unsigned(op), unsigned(count), H, count > 8, precision};
        // The slice lane cannot consume the graph sequence base. Keep
        // 64-row Verify on one ticket for both warmup and replay.
        if (!verifying && count >= 64 && stream == st && slice_buffers.data &&
            !aux_armed && !kv_aux_pending && !mhc_aux_pending) {
            if (!comm.enqueue_slices(collective, values + offset * H, 2, ticket, stream, aux))
                throw std::runtime_error("sliced allreduce");
        } else if (!comm.enqueue(collective, values + offset * H, ticket, stream))
            throw std::runtime_error("allreduce");
    };
    const bool fq = weights.format == CheckpointFormat::Fitq20;
    bool fused = options.fused_path;
    const bool overlap_mhc = fused && enabled_by_default("HDLAB_DSV41_OVERLAP_MHC");
    const bool tile_step = decode_tiles && phase == Phase::Target && input.size() == segments.size();
#if HDLAB_ENABLE_QUANT_FITQ20
    auto& dispatch = fitq20::decode_state();
    struct RestorePolicy {
        fitq20::DecodePolicy& active;
        fitq20::DecodePolicy saved;
        ~RestorePolicy() { active = saved; }
    } restore_policy{dispatch, dispatch};
    dispatch = {fq && tile_step && split_decode, fq && tile_step && group_decode, split_resident};
    dispatch.m1 = weights.fitq20_rank.m1;
    dispatch.tickets = split_tickets;
    dispatch.auxiliary = aux;
    dispatch.short_wide = short_wide_split;
    dispatch.m1_dense = enabled_by_default("HDLAB_FITQ20_M1_DENSE");
    dispatch.dense16 = enabled_by_default("HDLAB_FITQ20_DENSE16");
    dispatch.stream8 = enabled_by_default("HDLAB_FITQ20_STREAM8");
    dispatch.prefetch8 = enabled_by_default("HDLAB_FITQ20_PREFETCH8");
    // Pair gate/up in one submitted group, retaining the split workspace.
    // Separate M32 submissions remain available as an ablation.
    dispatch.shared32 = std::getenv("HDLAB_FITQ20_SHARED32") &&
                        enabled_by_default("HDLAB_FITQ20_SHARED32");
    const bool stripe_pack = enabled_by_default("HDLAB_FITQ20_STRIPE_PACK");
    const bool index_local = enabled_by_default("HDLAB_FITQ20_INDEX_LOCAL");
    dispatch.m1_routed = enabled_by_default("HDLAB_FITQ20_M1_ROUTED");
#endif
    const bool overlap_kv = (!fq || tile_step) &&
                            fused && enabled_by_default("HDLAB_DSV41_OVERLAP_KV");
    // Single-pass small-M mHC is only used when mHC overlap is disabled.
    const bool fused_mhc = !overlap_mhc && options.fused_mhc && fused && !draft && m <= 8;
    BFloat *cur_h = h, *alt_h = h_alt;
    float *cur_pre = pre, *alt_pre = pre_alt, *cur_post = post, *alt_post = post_alt;
    float *cur_comb = comb, *alt_comb = comb_alt;
    auto swap_mix = [&] {
        std::swap(cur_pre, alt_pre);
        std::swap(cur_post, alt_post);
        std::swap(cur_comb, alt_comb);
    };
    // Only DP slot allocation follows the worker split. TP must retain
    // the head ranges used to load the static weight shards.
    // A sharded proposal needs the same selection on both ranks.
    // With a local head the last DP owner proposes directly from its KV.
    const bool allow_dp = (!sparse_top || plan.replicate_lm_head) && !draft && replicate_full_attn &&
        (segments.size() > 1 || phase == Phase::Target) &&
        (opt.attn_mode == AttnModePolicy::Dp || (opt.attn_mode == AttnModePolicy::Auto &&
         phase == Phase::Target && segments.size() == input.size()));
    const bool worker_dp = partitioned && !priority && allow_dp;
    const auto attn_step = DynamicAttnScheduler::plan_step(segments.size(), worker_dp ? worker_sms : sms, plan.tp,
                                                          allow_dp,
                                                          opt.attn_mode == AttnModePolicy::Dp ? AttnPolicy::DpOnly : AttnPolicy::Auto, priority ? 0 : -1);
    const bool sp = attn_step.mode == AttnStepMode::DpAttention;
#if HDLAB_ENABLE_QUANT_FITQ20
    dispatch.pipe16 = tile_step && sp && m == 32 && enabled_by_default("HDLAB_W21_DENSE16");
#endif
    const auto owned = attn_step.ranks[id];
    const int heads = draft ? 64 : owned.head_count;
    const int head_offset = draft ? 0 : owned.head_begin;
    const bool tp_attention = !draft && !sp && plan.tp > 1;
    // Replication controls storage. TP owns contiguous complete head groups,
    // while DP consumes the full tensor for its own rows. Keep the masked
    // reference path for rotations crossing a shard boundary.
    bool sliced_replica = false;
#if HDLAB_ENABLE_QUANT_FITQ20
    if (tp_attention && !plan.attn.rows && fq && heads > 0 && !(heads % 8) && !(head_offset % 8)) {
        sliced_replica = std::all_of(layer_views.begin(), layer_views.end(), [&](const Layer& l) {
            fitq20::Fitq20Weight tmp{};
            return l.qb.fq && l.ob.fq &&
                fitq20::row_window(*l.qb.fq, head_offset * 512, heads * 512, tmp) &&
                fitq20::column_window_supported(*l.ob.fq, head_offset * 128, heads * 128);
        });
    }
#endif
    const int group_start = sliced_replica ? head_offset / 8 : 0;
    const int q_offset = !plan.attn.rows && !sliced_replica ? head_offset * 512 : 0;
    const int width_q = sliced_replica ? heads * 512 :
        draft || !plan.attn.rows ? attention_width : plan.attn.rows * 512;
    const int width_o = width_q / 4;
#if HDLAB_ENABLE_QUANT_FITQ20
    const unsigned o_begin = sliced_replica ? head_offset * (width_o / heads) : 0;
#endif
    const bool batch_comp = opt.batch_comp && !draft;
    auto boundary = [&](int segment) { return segment == int(segments.size()) ? m : segments[segment].row; };
    const auto owned_segments = segments.subspan(owned.slot_begin, owned.slot_count);
    const int first_owned = boundary(owned.slot_begin);
    const int owned_rows = boundary(owned.slot_begin + owned.slot_count) - first_owned;
    int max_end = 0;
    for (const auto &seg : owned_segments)
        max_end = std::max(max_end, seg.start + seg.length);
    // DCP stripes a temporary view, never the backing KV. A short
    // direct read of the replicated pages requires no LSE exchange.
    const bool direct = options.fast_mla && !replay && (!opt.pool_pages ||
        (options.batch_index && m <= batch_rows && (owner || verifying ||
            (phase == Phase::Target && segments.size() == input.size())))) &&
        std::all_of(segments.begin(), segments.end(), [](auto &seg) { return seg.length <= 65; });
#if HDLAB_DSV41_EXPERIMENTAL
    const bool dcp = !direct && tp_attention && opt.cp_kv_degree > 1 &&
                     plan.tp >= opt.cp_kv_degree && max_end >= dcp_top_k;
#else
    const bool dcp = false;
#endif
    const bool short_rows = !dcp && !draft && !replay && options.fast_mla &&
        std::all_of(segments.begin(), segments.end(), [](const auto &seg) {
            return direct_window_span(seg.start,seg.length,seg.swa_floor,seg.kv_only);
        });
    // The worker also serves priority tails (including a 65th row). Once
    // past the clamp it must translate page IDs exactly as the small lane does.
    const bool paged_prefill = prefill && opt.pool_pages && segments.size() == 1;
    const bool batch_index = short_rows && options.batch_index && m <= batch_rows &&
        (owner || paged_prefill || verifying || (phase == Phase::Target && segments.size() == input.size()));
    // The scalar indexer produces logical IDs. Only the batched indexer translates
    // them for direct physical MLA reads. Dense gather accepts logical IDs.
    const bool fuse_inverse = !dcp && !draft && !verifying && m > 16 && enabled_by_default("HDLAB_DSV41_MLA_INV_ROPE");
    const bool fast_mla = short_rows && (!opt.pool_pages || batch_index);
    // Validate every cursor before setting any pending rows. Never repair
    // a stale slot merely by changing its logical length.
    if (batch_index)
        for (const auto &seg : segments)
            if (seg.slot >= 0 && !direct_windows_ready(windows[seg.slot],seg.start))
                throw std::runtime_error("inconsistent direct MLA state");
    std::array<int, batch_rows> slots{}, starts{};
    for (auto &seg : segments) {
        if (seg.slot < 0) {
            if (!batch_index || !batch_comp) throw std::logic_error("invalid graph padding");
            slots[seg.row] = -1;
            continue;
        }
        if (!draft && opt.pool_pages &&
            (page_tables.count[seg.slot] < (seg.start + seg.length + 63) / 64 ||
             !upload_pages(page_tables, seg.slot, st)))
            throw std::runtime_error("missing KV pages");
        if (batch_index) {
            // Distinct ring destinations and integer-only causal IDs. MLA reads
            // the ring in a subsequent kernel after every row has been written.
            for (int j = 0; j < seg.length; ++j) {
                slots[seg.row + j] = seg.slot;
                starts[seg.row + j] = seg.start + j;
            }
            for (auto &w : windows[seg.slot]) w.pending = seg.length;
        }
    }
    if (batch_comp)
        for (int s = 0; s < 4; ++s) {
            for (size_t j = 0; j < segments.size(); ++j) {
                const auto &seg = segments[j];
                if (seg.slot < 0) {
                    auto &pad = h_comp_slots[s][j];
                    pad = {};
                    pad.row_start = seg.row;
                    pad.slot_id = -1;
                    continue;
                }
                auto &c = compressors[seg.slot][s];
                auto &desc = h_comp_slots[s][j];
                auto k = slot_pages(keys[s], seg.slot, partitions, 384);
                auto index = slot_pages(indices[s], seg.slot, partitions, 68);
                desc = make_comp_slot(seg.slot, seg.row, seg.length, c, k, index,
                                      verifying ? CompAction::Preview : CompAction::Commit,
                                      k.table, nullptr, opt.pool_pages ? opt.logical_pages() : k.count);
                if (c.len != seg.start || !desc.valid(c, compressors[0][s].ratio, m))
                    throw std::runtime_error("invalid compressor slot");
            }
            check(cudaMemcpyAsync(d_comp_slots[s], h_comp_slots[s], segments.size() * sizeof(BatchCompSlot),
                                  cudaMemcpyHostToDevice, st));
        }
    if (batch_index) {
        check(cudaMemcpyAsync(d_slots, slots.data(), m * sizeof(int), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_starts, starts.data(), m * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    if (fast_mla && owned_rows)
        init_indptr<<<owned_rows / 256 + 1, 256, 0, st>>>(fast_main_indptr, fast_extra_indptr, owned_rows);
    // Replicate ring writes for future owner changes. Only owned queries need IDs.
    auto prepare_windows = [&](int layer, cudaStream_t stream) {
        auto prepare = [&](int start, int count, int *ids) {
            if (count)
                RUN(batched_prepare_window(packed_kv + start * Window::bytes, window_layer_base[layer],
                                           ids, d_slots + start, d_starts + start, count, stream));
        };
        prepare(first_owned, owned_rows, win_ids + first_owned * 128);
        prepare(0, first_owned, nullptr);
        prepare(first_owned + owned_rows, m - first_owned - owned_rows, nullptr);
    };
    auto slices = [&](int rank, int rows, auto fn) {
        if (!sp) return fn(0, rows);
        const auto slice = attn_step.ranks[rank];
        const int first = boundary(slice.slot_begin);
        if (slice.slot_count) fn(first, boundary(slice.slot_begin + slice.slot_count) - first);
    };
    // Keep L20 block ownership fixed through the four restricted layers.
    // Rebased YOCO rows and DCP have different ownership rules.
    const bool split_index = prefill && tp_attention && !dcp && !batch_index && !replay &&
        m >= 512 && enabled_by_default("HDLAB_DSV41_SPLIT_INDEX");
    unsigned split_panels = 0, pruned_panels = 0, inline_rows = 0, rope_panels = 0;
    auto exchange_index = [&](int* dst, int length, int layer_id) {
        // QX is idle until the MLA gather. The compact control transport
        // holds batch_rows x H BF16 bytes, i.e. five int32 ID rows per slot.
        const int peers = plan.tp;
        const auto local = index_range(length,id,peers);
        constexpr int row_bytes = 512*sizeof(int), pack = H*2/row_bytes;
        const int chunk = index_range(length,0,peers).count;
        for (int base=0; base<chunk;) {
            const auto packet = index_packet(chunk-base,batch_rows,pack);
            const int count = packet.count();
            auto* src = reinterpret_cast<std::byte*>(dst) + size_t(local.first+std::min(base,local.count))*row_bytes;
            auto* recv = reinterpret_cast<std::byte*>(qx);
            const size_t bytes = size_t(count)*row_bytes;
            if (base+count > local.count) {
                // Only the final owner can be short. Never read past top.
                auto* pad = recv + bytes*peers;
                const auto live = size_t(packet.live(local,base))*row_bytes;
                if (live) check(cudaMemcpyAsync(pad,src,live,cudaMemcpyDeviceToDevice,st));
                check(cudaMemsetAsync(pad+live,0xff,bytes-live,st));
                src = pad;
            }
            Collective op{1,seq++,unsigned(123+layer_id),unsigned(packet.groups),
                          unsigned(packet.rows_per_group*row_bytes)};
            if (!comm.hdlab_comm_allgather_bytes(op,{src,bytes},{recv,bytes*peers},ticket,st))
                throw std::runtime_error("index row exchange");
            for (int r=0; r<peers; ++r) if (r!=id) {
                auto range = index_range(length,r,peers);
                const auto live = packet.live(range,base);
                if (live>0) check(cudaMemcpyAsync(dst+(range.first+base)*512,recv+r*bytes,
                                          size_t(live)*row_bytes,cudaMemcpyDeviceToDevice,st));
            }
            base += count;
        }
        ++split_panels;
    };
#if HDLAB_ENABLE_QUANT_FITQ20
    const bool inline_a8 = prefill && fq && !sp && !replay &&
        enabled_by_default("HDLAB_DSV41_PREFILL_MHC_A8");
    fitq20::RhtA8Rows row_basis{};
    const fitq20::Fitq20Weight* row_weight = nullptr;
    auto packed_basis = [&](const fitq20::Fitq20Weight& w, const void* src, int count) {
        if (row_weight && src == x && row_basis.rows == unsigned(count) && row_basis.cols == w.cols &&
            row_weight->sign_in == w.sign_in && row_weight->rot_in == w.rot_in) {
            inline_rows += count;
            return &row_basis;
        }
        return static_cast<fitq20::RhtA8Rows*>(nullptr);
    };
#endif
    void* dense = nullptr;
    auto linear = [&](BFloat *src, MX w, BFloat *dst, int n, int k, int first, int count,
                      int offset = 0, int width = 0, bool query = true) {
#if HDLAB_DSV41_QUANT_FITQ20
        if (w.fq && dense && count >= 64) {
            fitq20::DenseGroup group{matrix_view(src + first*k,count,k),matrix_view(dst + first*n,count,n),*w.fq};
            // Only the activation basis and expanded signed weights need space.
            Workspace a{ws,bytes,st}, b{partial,size_t(m)*6*H*sizeof(*partial),st};
            const auto required=fitq20::rht_workspace_bytes(count,k,k)+size_t(n)*k;
            if (required>a.bytes && required<=b.bytes) std::swap(a,b);
            bool integer = false;
            const auto rc = fitq20::plan2_dense(dense,{&group,1},a,false,true,&integer,b,
                                               packed_basis(*w.fq,group.input.data,count));
            dense_i8 += integer;
            if (rc == DispatchStatus::Ok) return;
            if (rc != DispatchStatus::Capacity && rc != DispatchStatus::Unsupported)
                throw std::runtime_error("dense FITQ projection");
        }
        const int panel = w.fq ? fitq_panel(*w.fq, count, bytes) : 512;
#else
        const int panel = 512;
#endif
        for (int b = first; b < first + count; b += panel) {
            int rows = std::min(first + count - b, panel);
#if HDLAB_DSV41_QUANT_FITQ20
            if (w.fq)
                RUN(project_fitq20(matrix_view(src + b * k, rows, k), *w.fq,
                                   matrix_view(dst + b * n, rows, n), {ws, bytes, st}, query && sp ? local_sm : runtime_group_min_sm()));
#endif
#if HDLAB_DSV41_QUANT_MXFP
#if HDLAB_DSV41_QUANT_FITQ20
            else
#endif
            if (query && sp)
                RUN(dsv41_linear_sharded(src + b * k, w.w, w.s, dst + b * n, rows, n, k, offset,
                                         width ? width : n, ws, bytes, local_sm, st));
            else
                RUN(dsv41_linear(src + b * k, w.w, w.s, dst + b * n, rows, n, k, offset, width ? width : n,
                                 ws, bytes, st));
#endif
        }
    };
    auto collapse = [&](BFloat *norm) {
        RUN(hdlab_mhc_post_collapse_rmsnorm(nullptr, cur_h, nullptr, nullptr, cur_pre, norm, nullptr, x, inv, m, H, 0,
                                            1, 1, 1e-20f, 1e-20f, st));
    };
    auto mix_on = [&](Mix w, void *scratch, cudaStream_t stream) {
        // Only the encoder still spans both logical calls. The decoder
        // already starts at the suffix and uses its own local panel origin.
        for (int base = 0, n = 0; base < m; base += n) {
            n = mhc_panel_rows(base, m, chunk_len, crossing);
#if HDLAB_ENABLE_QUANT_FITQ20
            if (m == 1 && tile_step && w.fn_bf16 && dispatch.counters(stream)) {
                RUN(hdlab_mhc_mix_decode_one(cur_h, w.fn_bf16, H*4, scratch, dispatch.counters(stream),
                       inv, w.scale, w.base, cur_pre, cur_post, cur_comb, 32, 1e-6f, 1e-6f, 2.f, 20, stream));
                continue;
            }
#endif
            RUN(hdlab_mhc_mix_gemm_sinkhorn_fused(cur_h + base * 4 * H, w.fn_bf16 != nullptr,
                                                  w.fn_bf16 ? static_cast<const void*>(w.fn_bf16) : w.fn, scratch, inv + base, w.scale, w.base,
                                                  cur_pre + base * 4, cur_post + base * 4, cur_comb + base * 16, n, H * 4,
                                                  32, 1e-6f, 1e-6f, 2.f, 20, stream));
        }
    };
    auto mix = [&](Mix w) { mix_on(w, ws, st); };
    mark(ProfEmbed, -1);
    check(cudaMemsetAsync(hashes, 0, (121 + out.panels.size()) * 8, st));
    int *top = top_storage;
    check(cudaMemsetAsync(top, 255, m * 512 * 4, st));
    // The inverse map lives in router scratch only until initialize().
    // Always upload it on this path, even for a fully distinct replay.
    const bool compact_embed = options.host_embed && !draft && !verifying && m > 1 &&
                               enabled_by_default("HDLAB_COMPACT_EMBED");
    const int* token_src = input.data();
    if (compact_embed) {
        std::copy(input.begin(), input.end(), host_embed_ids);
        token_src = host_embed_ids;
    }
    check(cudaMemcpyAsync(tokens, token_src, m * sizeof(int), cudaMemcpyHostToDevice, st));
    dim3 grid(20, m);
    int n = verifying ? m : int(segments.size());
    const bool parallel = parallel_sampling(segments, draft, verifying && opt.relax.enabled);
    bool uniform = uniform_positions(segments, input);
    // All ranks must select the same graph key, including empty DP slices.
    int step_end = 0;
    for (auto &seg : segments) step_end = std::max(step_end, seg.start + seg.length);
    const int capacity = width_bucket(first_segment.slot < 0 && partitioned ? warm_capacity : step_end);
    const bool target_rows = phase == Phase::Target && segments.size() == input.size();
    const bool local_head = local_sampling(plan.replicate_lm_head, sp, target_rows, full, m);
    // Padding participates in captured projections, never in host sampling.
    int live_rows = int(segments.size());
    while (live_rows && segments[live_rows - 1].slot < 0) --live_rows;
    sample_begin = local_head ? std::min(first_owned, live_rows) : 0;
    sample_count = local_head ? std::clamp(live_rows - first_owned, 0, owned_rows) : 0;
    const bool decode = core::DecodeGraphPolicy::eligible(target_rows, m, opt.graph_min_rows, opt.graph_max_rows);
    // A uniform chain width and m determine segment count, DP slices and
    // compressor launch shapes. Slot IDs and positions stay device inputs.
    const int verify_width = verifying && m <= 64 &&
        std::all_of(segments.begin(), segments.end(), [&](auto &seg) { return seg.length == first_segment.length; })
        ? first_segment.length : 0;
    // The producer has already padded token IDs, hashes and descriptors.
    // Never replay a graph whose launch width differs from those buffers.
    if (decode && segments.back().slot < 0 && first_segment.slot >= 0) {
        const unsigned live = std::count_if(segments.begin(), segments.end(),
                                             [](auto& seg) { return seg.slot >= 0; });
        if (core::DecodeGraphPolicy::pick_bucket(live, m) != unsigned(m))
            throw std::logic_error("decode bucket mismatch");
    }
    const bool three = (decode || verify_width) && opt.three_graph && batch_index && batch_comp && capacity >= 0;
    const auto mask_mode = graph_mask(segments, parallel || local_head, three);
    // An all-ones mask makes the captured greedy path valid for unmasked requests too.
    const bool shared_mask = three && !parallel && !local_head && mask_mode != GraphMask::PerRow;
    const bool lane_replay_only = partitioned && first_segment.slot >= 0;
    std::span<DecodeGraphs> cache = partitioned ? std::span<DecodeGraphs>(lane_graphs) : std::span<DecodeGraphs>(decode_graphs);
    std::span<GraphPart> parts;
    // A TP graph instantiation requires all peer spin-wait kernels quiescent.
    // During concurrent TP execution the other lane can still be submitting.
    const bool graph_blocked = full || (lane_replay_only && !three) || dcp || timing || opt.debug_check_rank_determinism;
    if (options.cuda_graph && !graph_blocked &&
        (three || (decode && uniform) || (draft && n == 1 && m == opt.draft_proposal_max_k)) && (!sp || three) &&
        mask_mode != GraphMask::PerRow) {
        if (three) {
            auto found = std::find_if(cache.begin(), cache.end(), [&](const auto &key) {
                return key.rows == m && key.width == capacity && key.verify_width == verify_width &&
                       key.vocab_masked == shared_mask &&
                       key.taps == capture && key.masked == masked && key.priority == priority &&
                       key.partitioned == partitioned && key.parallel == parallel && key.partitions == partitions;
            });
            if (found != cache.end()) {
                found->last_used = ++graph_clock;
                if (!lane_replay_only || found->parts.front().exec) parts = found->parts;
            } else if (!lane_replay_only) {
                auto &key = decode_victim(cache);
                for (auto &part : key.parts)
                    if (part.exec)
                        check(cudaGraphExecDestroy(std::exchange(part.exec, nullptr)));
                key = {{}, m, capacity, partitions, capture, parallel, masked, priority, partitioned, ++graph_clock, verify_width, shared_mask}; // one eager warmup
            }
        } else {
            // A draft graph also binds a particular slot's three ring addresses.
            int begin = draft ? decode_keys + segments.front().slot : 0;
            int end = draft ? begin + 1 : decode_keys;
            for (int j = begin; j < end; ++j) {
                auto &key = graphs[j];
                if (!key.rows) {
                    key.rows = m;
                    key.taps = capture;
                    key.masked = masked;
                    key.priority = priority;
                    key.partitioned = partitioned;
                    break; // One eager warmup, including all lazy kernel caches.
                }
                if (key.rows == m && key.taps == capture && key.masked == masked && key.priority == priority &&
                    key.partitioned == partitioned) {
                    parts = key.parts;
                    break;
                }
            }
        }
    }
    if (three && step_generation && !parts.empty()) parts = parts.first(1);
    const bool graph = !parts.empty();
    const bool cached = graph && parts.front().exec;
    if (graph && shared_mask) {
        if (first_segment.sampling.mask)
            check(cudaMemcpyAsync(vocab_mask, first_segment.sampling.mask, sample_vocab / 8, cudaMemcpyHostToDevice, st));
        else check(cudaMemsetAsync(vocab_mask, 255, sample_vocab / 8, st));
    }
    // A full hit requires all three segments to have been launched previously.
    // Report once per reason even when another row bucket is already replaying.
    const unsigned reason = !options.cuda_graph ? 0 : !decode ? 1 : lane_replay_only && !graph ? 2 :
        dcp ? 3 : timing ? 4 : opt.debug_check_rank_determinism ? 5 :
        !three ? 6 : !graph && mask_mode == GraphMask::PerRow
            ? 7 : !graph ? 8 : !cached ? 9 : 10;
    if (!draft && !verifying && !graph && m >= 64) dense = prefill_lt;
    auto split_rows = [&] {
        // A single histogram and a single CE ticket cover the whole panel, including tails.
        if (fq && fused && fused_ring && decode_wire == comm::RowWire::Q8 && !draft) return 0;
        if (opt.dbo && !graph && !draft && m >= opt.dbo_min_rows) {
            std::array<int, max_resident_slots> lengths{};
            for (size_t j = 0; j < segments.size(); ++j) lengths[j] = segments[j].length;
            auto split = DboSplit::plan(std::span(lengths).first(segments.size()), {true, opt.dbo_min_rows},
                                        segments.front().start);
            if (split.active && split.mb_row_count[0] == split.mb_row_offset[1] &&
                split.mb_row_offset[1] + split.mb_row_count[1] == m) return split.mb_row_offset[1];
        }
        return opt.use_prefill_pipe(m, draft, verifying, graph) ? m / 2 : 0;
    };
    int cut = split_rows();
    const bool grouped = graph && three;
    const uint64_t base = seq;
    const uint64_t bases[]{base, fused_epoch, step_generation};
    if (graph)
        check(cudaMemcpyAsync(d_base_seq, bases, sizeof(bases), cudaMemcpyHostToDevice, st));
    int part_index = 0;
    // Record offsets from the start of the entire step. Dynamic regions never
    // take tickets. Each replay advances the host counter by its recorded delta.
    auto fixed = [&](auto body) {
        if (!graph) {
            body();
            return;
        }
        if (size_t(part_index) >= parts.size())
            throw std::logic_error("graph boundary overflow");
        auto &part = parts[part_index++];
        if (!part.exec) {
            // One-time capture path (0 overhead on replay): keep all ranks quiescent across
            // capture/instantiate so P2P memcpy graph instantiation never collides with peer spin-waits.
            auto start = seq, fused_start = fused_epoch;
            cudaGraph_t captured{};
            try {
                // Capture can fork onto aux. Finish both host submissions first
                // so the broadcast thread cannot enqueue Engram inside the graph.
                if (!draft) ready[1].get();
                check(cudaStreamSynchronize(st));
                if (exchange)
                    exchange->graph_sync();
                check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                try {
                    struct ResetGraphBase {
                        comm::Transport &transport;
                        ~ResetGraphBase() { transport.set_graph_seq_base(nullptr); }
                    } reset{comm};
                    comm.set_graph_seq_base(d_base_seq);
                    seq -= base;
                    body();
                } catch (...) {
                    seq = start;
                    fused_epoch = fused_start;
                    cudaStreamEndCapture(st, &captured);
                    if (captured)
                        cudaGraphDestroy(captured);
                    throw;
                }
                part.alternate_h = cur_h == h_alt;
                part.alternate_mix = cur_pre == pre_alt;
                part.operations = seq - (start - base);
                part.fused_operations = fused_epoch - fused_start;
                fused_epoch = fused_start;
                seq = start;
                check(cudaStreamEndCapture(st, &captured));
                auto status = cudaGraphInstantiate(&part.exec, captured, 0);
                cudaGraphDestroy(captured);
                check(status);
            } catch (...) {
                if (exchange)
                    exchange->graph_abort();
                throw;
            }
            if (exchange)
                exchange->graph_sync();
        } else if (fused_mhc) {
            // Replay skips body(), including the swaps needed by uncaptured Engram calls.
            if ((cur_h == h_alt) != part.alternate_h)
                std::swap(cur_h, alt_h);
            if ((cur_pre == pre_alt) != part.alternate_mix)
                swap_mix();
        }
        check(cudaGraphLaunch(part.exec, st));
        seq += part.operations;
        fused_epoch += part.fused_operations;
        ++out.graph_launches;
    };
#if HDLAB_DSV41_DRAFTER
    std::array<int, 3> lengths{};
    if (draft) {
        for (auto &seg : segments)
            for (int i = 0; i < 3; ++i) {
                auto len = mtp[seg.slot][i].len;
                if (len != seg.start)
                    throw std::runtime_error("stale draft window");
                if (!seg.row)
                    lengths[i] = len;
            }
        if (prob_draft) {
            if (n > opt.slots)
                throw std::logic_error("draft batch capacity");
            for (int r = 0; r < n; ++r) {
                const auto &s = segments[r].sampling;
                controls.params[r] = s.params(0);
                controls.stop_count[r] = s.stops.size();
                std::copy(s.stops.begin(), s.stops.end(), controls.stops[r]);
            }
            check(cudaMemcpyAsync(draft_controls, &controls, sizeof(controls), cudaMemcpyHostToDevice, st));
        }
        check(cudaMemcpyAsync(d_mtp_len, lengths.data(), 3 * sizeof(int), cudaMemcpyHostToDevice, st));
    }
#endif
    int distinct = m;
    if (options.host_embed) {
        if (trace_prefill) mark(ProfEmbed,-1);
        timetable::Span embed("drv_host_embed", "", host);
        if (compact_embed) {
            // ids is idle until the first router. Keep the true token IDs intact.
            distinct = gather_unique_embedding(host_embed, input, host_embed_stage, H, embed_slots,
                                               {host_embed_ids + m, size_t(m)}, embed_cpus, embed_codes);
            check(cudaMemcpyAsync(ids, host_embed_ids + m, m * sizeof(int), cudaMemcpyHostToDevice, st));
        } else gather_embedding(host_embed, input, host_embed_stage, H, embed_codes);
        check(cudaMemcpyAsync(y, host_embed_stage, size_t(distinct) * H * sizeof(*host_embed_stage),
                              cudaMemcpyHostToDevice, st));
        if (trace_prefill) mark(ProfEmbed,-1);
    }
    // Positions change on each replay. Keep them outside all captured nodes.
    {
        if (uniform)
            init_rows<<<(m + 255) / 256, 256, 0, st>>>(pos, positions, cur_pre, segments.front().start, true, m);
        else if (grouped || (compact_embed && batch_index))
            init_rows<<<(m + 255) / 256, 256, 0, st>>>(pos, positions, cur_pre, 0, true, m, d_starts);
        else
            for (auto &seg : segments)
                init_rows<<<(seg.length + 255) / 256, 256, 0, st>>>(
                    pos + seg.row, positions + seg.row, cur_pre + seg.row * 4, seg.start, false, seg.length);
    }
    RUN(live_rope(rope[0], rope[1], rope[2], pos, rope_ids, positions, m, st));
    auto initialize = [&] {
        if (options.host_embed) {
            residual<<<grid, 256, 0, st>>>(cur_h, nullptr, y, nullptr, nullptr, nullptr, compact_embed ? ids : nullptr);
            return;
        }
        lookup<<<grid, 256, 0, st>>>(tokens, plan.embed[id], weights.embed, weights.embed_codes,
                                     weights.embed_scale, values, nullptr, nullptr, 0, nullptr, false);
        mark(ProfAllReduce, 5);
        reduce_slice(0, 0, m, st);
        mark(ProfEmbed, 5);
        residual<<<grid, 256, 0, st>>>(cur_h, values, nullptr, nullptr, nullptr, nullptr);
    };
    int topk = draft ? 3 : 6, global = draft ? 128 : 384, local = draft ? plan.dspark_ep[id].rows : weights.local_experts;
    const int inter = draft ? 2304 : weights.inter_width;
#if HDLAB_ENABLE_QUANT_FITQ20
    dispatch.global_experts = global;
#endif
    auto mapping = draft ? weights.expert_map : map;
    int layers = draft ? 3 : skip_decoder ? 21 : 40;
    const int full_layers = kv_only ? ced_cut : layers;
    auto layer = [&](int i) -> const Layer & { return draft ? weights.mtp[i] : layer_views[i]; };
    auto precollapse = [&](int next) {
        return fused && !(replay && next == 21) && next < layers && !layer(next).engram.q &&
               (draft || tap_layout.permits_precollapse(next, capture));
    };
    const bool cross_attn_aux = !graph || grouped || draft;
    const bool early_compression = fq && tile_step && m == 1 && !verifying && overlap_kv &&
        cross_attn_aux && batch_comp && enabled_by_default("HDLAB_DSV41_EARLY_COMPRESSION");
    struct LayerAuxGuard {
        Rank &rank;
        bool &kv_pending;
        bool &mhc_pending;
        bool &armed;
        ~LayerAuxGuard() {
            if (armed || kv_pending || mhc_pending) {
                if (cudaEventRecord(rank.mhc_join, rank.aux) != cudaSuccess ||
                    cudaStreamWaitEvent(rank.st, rank.mhc_join, 0) != cudaSuccess)
                    cudaStreamSynchronize(rank.aux);
            }
            armed = false;
            kv_pending = false;
            mhc_pending = false;
        }
    } layer_aux_guard{*this, kv_aux_pending, mhc_aux_pending, aux_armed};
    auto write_kv_only = [&](int prefix) {
        const auto &l = layer(ced_cut);
        if (!precollapse(ced_cut)) collapse(l.attn.norm);
        const int source = sources[ced_cut], slot = first_segment.slot;
        auto &c = compressors[slot][source];
        mark(ProfCompIndex, 0);
        if (batch_comp) {
            RUN(compress_batch(x,m,l.compressor,cs,rope[1],c.ratio,d_comp_slots[source],1,st,true));
        } else {
            auto k = slot_pages(keys[source],slot,partitions,384);
            auto index = slot_pages(indices[source],slot,partitions,68);
            RUN(c.prepare(x,m,l.compressor,cs,rope[1],st,true));
            RUN(c.commit_or_rollback(chunk_start+m,cs,k,index,rope[1],st,true));
        }
        for (int j=ced_cut; j<layers; ++j) {
            auto &w = windows[slot][j];
            if (w.pending || w.len != chunk_start) throw std::logic_error("stale CED window");
            w.len += prefix; // absolute cursor only, gap is private until tail convergence
        }
    };
    auto before_attention = [&](int i) {
        const auto &l = layer(i);
        mark(ProfMhc, 0);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
        if (!draft)
            for (auto &r : external) {
                auto &ids = r.model->config.target_layer_ids;
                auto it = std::find(ids.begin(), ids.end(), unsigned(i));
                if (it != ids.end())
                    residual<<<grid, 256, 0, st>>>(cur_h, nullptr, nullptr, nullptr, nullptr,
                        r.capture + (it - ids.begin()) * opt.rows * H);
            }
#endif
        if (capture) {
            const auto& ids = opt.tap_layer_ids;
            auto it = std::find(ids.begin(), ids.end(), unsigned(i));
            if (it != ids.end())
                residual<<<grid, 256, 0, st>>>(cur_h, nullptr, nullptr, nullptr, nullptr,
                                               taps + (it - ids.begin()) * opt.rows * H);
        }
        if (fused_mhc && (!i || !precollapse(i))) {
            RUN(hdlab_mhc_fused_small_m(nullptr, cur_h, nullptr, nullptr, cur_pre, l.attn.fn, l.attn.scale,
                                        l.attn.base, l.attn.norm, nullptr, x, alt_post, alt_comb, alt_pre,
                                        inv, ws, bytes, m, H, 0, 1e-20f, 1e-20f, 1e-6f, 1e-6f, 2.f, 20, 0, st));
            swap_mix();
        } else {
            if (!i || !precollapse(i))
                collapse(l.attn.norm);
            if (!overlap_mhc)
                mix(l.attn);
        }
        mark(ProfQkv, 0);
        auto table = rope[!draft && i >= 2];
        const int source = draft ? -1 : sources[i];
        const int ratio = source < 0 ? 1 : compressors[0][source].ratio;
        auto input_x = fused && !l.compressor.kv && !l.indexer.weights_proj ? x : qx;
        if (fq) input_x = x;
        else if (fused)
            activation(x, input_x, m * H, st);
        else {
            check(cudaMemcpyAsync(input_x, x, m * H * 2, cudaMemcpyDeviceToDevice, st));
            activation(input_x, m * H, st);
        }
        // Compression reads the collapsed activation and owns separate
        // scratch. Start it before the fused query norm. The second fork
        // below still orders the window reader after the KV producer.
        const bool compress_first = early_compression && l.compressor.kv && !compressed(i);
        auto compress_on_aux = [&] {
            RUN(compress_batch(x, m, l.compressor, verifying ? verify[source] : cs, rope[ratio], ratio,
                               d_comp_slots[source], segments.size(), aux, true));
        };
        auto fork_aux = [&] {
            check(cudaEventRecord(aux_fork, st));
            check(cudaStreamWaitEvent(aux, aux_fork, 0));
            aux_armed = true;
        };
        if (compress_first) {
            fork_aux();
            compress_on_aux();
        }
        bool paired_qkv = false, packed_query = false;
#if HDLAB_DSV41_QUANT_FITQ20
        // Project KV before Q_b reuses ws. Share only an identical input
        // slice and sign basis, with no competing KV producer on aux.
        if (dense && !tile_step && !sp && !overlap_kv && m>=64 && l.qa.fq && l.kv.fq &&
            l.qa.fq->sign_in==l.kv.fq->sign_in && l.qa.fq->rot_in==l.kv.fq->rot_in) {
            const auto src=matrix_view(input_x,m,H);
            const fitq20::DenseGroup qa{src,matrix_view(qr,m,1280),*l.qa.fq};
            const fitq20::DenseGroup ka{src,matrix_view(kv,m,512),*l.kv.fq};
            bool integer=false;
            auto basis = packed_basis(*l.qa.fq,input_x,m);
            auto rc=prefill ? fitq20::gpu::concat_dense(qa,ka,{ws,bytes,st},basis) : DispatchStatus::Unsupported;
            if (rc==DispatchStatus::Ok) { paired_qkv=true; dense_i8+=2; }
            else if (rc==DispatchStatus::Unsupported || rc==DispatchStatus::Capacity)
                rc=fitq20::plan2_dense(dense,{&qa,1},{ws,bytes,st},false,true,&integer,{},basis);
            if (rc==DispatchStatus::Ok && integer) {
                rc=fitq20::plan2_dense(dense,{&ka,1},{ws,bytes,st},true,true,&integer,{},basis);
                paired_qkv=rc==DispatchStatus::Ok;
                if (paired_qkv) dense_i8+=2;
            }
            if (rc==DispatchStatus::Invalid) throw std::runtime_error("prefill Q/KV projection");
        }
        if (fq && !sp && tile_step && split_decode && m <= 64 && l.qa.fq && l.kv.fq) {
            fitq20::SegTab pair{};
            pair.count = 2;
            pair.segments[0] = {*l.qa.fq, matrix_view(qr, m, l.qa.fq->rows)};
            pair.segments[1] = {*l.kv.fq, matrix_view(kv, m, l.kv.fq->rows)};
            fitq20::RhtA8Rows packed{};
            if (fitq20::bind_rht_workspace({mid, mid_bytes, st}, 2 * m, H, 128, packed)) {
                fitq20::M1Pack chain{};
                if (m == 1 && l.qb.fq && l.qn) {
                    const auto used = fitq20::rht_workspace_bytes(2*m, H);
                    const auto arena = Workspace{reinterpret_cast<uint8_t*>(mid) + used,
                                                 mid_bytes - used, st};
                    chain = fitq20::plan_m1_pack(arena, *l.qb.fq, 0, l.qa.fq->rows, l.qn);
                }
                auto rc = fitq20::linear_bases(matrix_view(input_x, m, H), pair, packed,
                                                {ws, bytes, st}, local_sm, chain);
                packed_query = rc == DispatchStatus::Ok && dispatch.source == qr;
                if (rc != DispatchStatus::Unsupported && rc != DispatchStatus::Ok)
                    throw std::runtime_error("paired Q/KV projection");
                paired_qkv = rc == DispatchStatus::Ok;
            }
        }
#endif
        // Fork KV branch (+ prepare_window + compress_batch) and deferred attention mHC mix onto aux.
        // shared_ws is completely idle during attention; x, input_x, cur_h, inv are read-only here.
        if (overlap_kv || overlap_mhc) {
            fork_aux();
            if (overlap_kv) {
                for (int b = 0; !paired_qkv && b < m; b += 512) {
                    int rows = std::min(m - b, 512);
#if HDLAB_DSV41_QUANT_FITQ20
                    if (l.kv.fq) {
                        RUN(project_fitq20(matrix_view(input_x + b * H, rows, H), *l.kv.fq,
                                           matrix_view(kv + b * 512, rows, 512),
                                           {shared_ws, shared_ws_bytes, aux}, local_sm));
                        continue;
                    }
#endif
#if HDLAB_DSV41_QUANT_MXFP
                    RUN(dsv41_linear(input_x + b * H, l.kv.w, l.kv.s, kv + b * 512, rows, 512, H, 0, 512,
                                     shared_ws, shared_ws_bytes, aux));
#else
                    throw std::logic_error("missing KV projection backend for overlapped decode");
#endif
                }
                RUN(pack_window(kv, l.kvn, positions, table, packed_kv, m, aux));
                if (cross_attn_aux && batch_index)
                    prepare_windows(i, aux);
                if (cross_attn_aux && batch_comp && l.compressor.kv && !compress_first && !compressed(i))
                    compress_on_aux();
            }
            if (!cross_attn_aux && overlap_mhc)
                mix_on(l.attn, shared_ws, aux);
            if (overlap_kv || !cross_attn_aux) {
                check(cudaEventRecord(aux_join, aux));
                kv_aux_pending = true;
            }
            if (cross_attn_aux && overlap_mhc) {
                mix_on(l.attn, shared_ws, aux);
                check(cudaEventRecord(mhc_join, aux));
                mhc_aux_pending = true;
            }
        }
        slices(id, m, [&](int first, int count) {
            if (!paired_qkv) linear(input_x, l.qa, qr, 1280, H, first, count);
            const bool fuse_norm=prefill && fq && !packed_query && count>=64;
            if (!packed_query && !fuse_norm) qnorm<<<count, 256, 0, st>>>(qr + first * 1280, l.qn);
            if (!fq) activation(qr + first * 1280, count * 1280, st);
            auto qb = l.qb;
#if HDLAB_ENABLE_QUANT_FITQ20
            fitq20::Fitq20Weight local_q{};
            if (sliced_replica) {
                if (!fitq20::row_window(*qb.fq, head_offset * 512, width_q, local_q))
                    throw std::logic_error("invalid query head range");
                qb.fq = &local_q;
            }
            if (prefill && dense && qb.fq && count>=64 && fast_projection() &&
                enabled_by_default("HDLAB_DSV41_PREFILL_Q_ROPE")) {
                const fitq20::DenseGroup g{matrix_view(qr+first*1280,count,1280),
                                           matrix_view(q+first*width_q,count,width_q),*qb.fq};
                Workspace arena{ws,bytes,st};
                if (fitq20::rht_workspace_bytes(count,1280,1280)+size_t(width_q)*1280 > bytes)
                    arena = {partial,size_t(m)*6*H*sizeof(*partial),st};
                auto rc = fitq20::gpu::rope::project(g,arena,rope_ids+first,table,512,fuse_norm ? l.qn : nullptr);
                if (rc == DispatchStatus::Ok) { ++dense_i8; ++rope_panels; return; }
                if (rc == DispatchStatus::Invalid) throw std::runtime_error("Q RoPE projection");
            }
#endif
            if (fuse_norm) qnorm<<<count,256,0,st>>>(qr+first*1280,l.qn);
            linear(qr, qb, q, width_q, 1280, first, count);
            RUN(rotate(q + first * width_q, count, width_q / 512, 512, rope_ids + first, table, false, st));
        });
        if (!overlap_kv) {
            if (!paired_qkv) linear(input_x, l.kv, kv, 512, H, 0, m, 0, 512, false);
            RUN(pack_window(kv, l.kvn, positions, table, packed_kv, m, st));
        }
#if HDLAB_ENABLE_QUANT_FITQ20
        dispatch.source = nullptr;
        row_weight = nullptr;
#endif
        mark(ProfCompIndex, 0);
        if (l.indexer.weights_proj) {
            auto query_rows = [&](int first, int count) {
#if HDLAB_ENABLE_QUANT_FITQ20
                // The short side projection competes with KV compression.
                // Leave both projection chains on the compact split path.
                const bool split = dispatch.split;
                if (count == 1 && index_local) dispatch.split = false;
#endif
                RUN(index_queries(x + first * H, qr + first * 1280, l.indexer, rope_ids + first, table,
                                  idx + first * 4096, iw + first * 32, count, st));
#if HDLAB_ENABLE_QUANT_FITQ20
                dispatch.split = split;
#endif
            };
            if (split_index) {
                for (const auto& seg : segments) {
                    auto part = index_range(seg.length,id,plan.tp);
                    if (part.count) query_rows(seg.row+part.first,part.count);
                }
            } else slices(id,m,query_rows);
        }
        if (!cross_attn_aux && kv_aux_pending) {
            check(cudaStreamWaitEvent(st, aux_join, 0));
            kv_aux_pending = false;
            aux_armed = false;
        }
    };
    DenseKvReuse dense_reuse{};
    auto attention = [&](int i) {
        if (sparse_top && !draft && (i == 28 || i == 32 || i == 36))
            top = sparse_top + (i-28)/4 * opt.rows * 512;
        const auto &l = layer(i);
        auto table = rope[!draft && i >= 2];
        const int source = draft ? -1 : sources[i];
        const int ratio = source < 0 ? 1 : compressors[0][source].ratio;
        if (kv_aux_pending) {
            check(cudaStreamWaitEvent(st, aux_join, 0));
            kv_aux_pending = false;
            if (!mhc_aux_pending) aux_armed = false;
        }
        if (!(overlap_kv && cross_attn_aux)) {
            if (batch_index)
                prepare_windows(i, st);
            if (batch_comp && l.compressor.kv && !compressed(i))
                RUN(compress_batch(x, m, l.compressor, verifying ? verify[source] : cs, rope[ratio], ratio,
                                   d_comp_slots[source], segments.size(), st, true));
        }
        int max_width = source < 0 ? 0 : max_end / ratio;
        if (grouped && source >= 0) {
            // Derive every captured width solely from the key. For a partially
            // filled last bucket, never address beyond the allocated table.
            const auto &p = indices[source];
            int pages = opt.pool_pages ? std::min(p.count, opt.logical_pages()) : p.count / partitions;
            max_width = std::min(width_bucket(capacity / ratio), pages * p.size);
        }
        if (tp_attention && !plan.attn.rows && !sliced_replica)
            check(cudaMemsetAsync(o, 0, size_t(m) * width_q * sizeof(BFloat), st));
#if HDLAB_DSV41_DRAFTER
        if (draft) {
            mark(ProfMla, 0);
            draft_attention_batch(segments, i, l.sink);
        } else
#endif
        if (!batch_index || !batch_comp) {
            for (auto &seg : segments) {
                if (seg.row && !batch_index)
                    mark(ProfCompIndex, 0);
                int slot = seg.slot, row = seg.row, length = seg.length, start = seg.start, end = start + length;
                auto k = slot_pages(keys[std::max(source, 0)], slot, partitions, 384);
                auto index = slot_pages(indices[std::max(source, 0)], slot, partitions, 68);
                auto &c = compressors[slot][std::max(source, 0)];
                uint8_t *view = nullptr;
                auto &w = windows[slot][i];
                const int lower = i >= ced_cut ? seg.swa_floor : 0;
                if (lower && start == lower && length < Window::slots)
                    check(cudaMemsetAsync(w.ring,0,Window::slots*Window::bytes,st));
                auto ids = win_ids + row * 128;
                if (!batch_index)
                    RUN(w.prepare(packed_kv + row * 584, length, window, view, ids, st,
                                  fast_mla ? slot * Window::slots : 0, lower));
                if (lower && length <= 65 && start-lower < 127)
                    clip_history<<<length,128,0,st>>>(ids,start,lower);
                if (yoco.layer_uses_replay(i) && start < yoco.replay_start + 127 && start >= yoco.replay_start)
                    clip_history<<<std::min(length, 127), 128, 0, st>>>(ids, start, yoco.replay_start);
                const int win = mla_window_rows(length, start-lower);
                auto scratch = at_row(verifying ? verify[std::max(source, 0)] : cs, row);
                if (!batch_comp && l.compressor.kv && !compressed(i)) {
                    RUN(c.prepare(x + row * H, length, l.compressor, scratch, rope[c.ratio] + 64 * row, st, true));
                    // Preview writes only beyond the published group count. Retain
                    // each source's raw rows until the accepted cut is known.
                    if (verifying)
                        RUN(c.preview(scratch, k, index, rope[c.ratio] + 64 * row, st, true));
                    else
                        RUN(c.commit_or_rollback(end, scratch, k, index, rope[c.ratio] + 64 * row, st, true));
                }
                // KV is refreshed everywhere so changing slot owners needs no migration.
                if (sp && (row < boundary(owned.slot_begin) ||
                           row >= boundary(owned.slot_begin + owned.slot_count))) {
                    if (!verifying && !fast_mla) RUN(w.commit(length, view, st));
                    continue;
                }
                int width = i < 2 ? 0 : end / c.ratio;
                // Reuse the idle routed projection arena for scored local IDs.
#if HDLAB_DSV41_EXPERIMENTAL
                const auto path = dcp_path(dcp, width, l.indexer.weights_proj != nullptr);
                auto local_top = path == DcpPath::Merge
                    ? reinterpret_cast<DcpCandidate *>(partial) : nullptr;
#else
                DcpCandidate *local_top = nullptr;
#endif
                if (l.indexer.weights_proj && !batch_index) {
                    auto part = split_index ? index_range(length,id,plan.tp) : IndexRange{0,length};
                    if (part.count) {
                        int offset = part.first, count = part.count;
                        int r = row + offset;
                        auto blocks = candidates + r * candidate_blocks;
                        // No later layer can consume candidates when even the
                        // uncompressed sequence fits the full candidate set.
                        const bool prune = m <= 16 || end > candidate_blocks * 8;
                        Selection selection{top + r * 512, prune && i == 20 ? blocks : nullptr,
                                            prune && i > 20 ? blocks : nullptr,
                                            fast_mla ? slot * k.count * 64 : local_top ? 0 : win,
                                            local_top, opt.cp_kv_degree, id};
                        if (trace_prefill && count > 1 && width &&
                            enabled_by_default("HDLAB_DSV41_MQA_TC_PREFILL")) ++tc_panels;
                        RUN(index_select(idx + r * 4096, iw + r * 32, index, scratch.visible + offset, count,
                                         width, selection, ws, bytes, st));
                        if (count > 1 && selection.restrict_to && !local_top && width > candidate_keys &&
                            enabled_by_default("HDLAB_DSV41_MQA_PRUNE")) ++pruned_panels;
                    }
                    if (split_index) exchange_index(top+row*512,length,i);
                }
                if (fast_mla)
                    continue;
                mark(ProfMla, 0);
#if HDLAB_DSV41_EXPERIMENTAL
                if (path != DcpPath::Dense) {
                    dcp_attention(opt.cp_kv_degree, i, attn_step, q + row * width_q + q_offset,
                                  o + row * width_q + q_offset, width_q, head_offset, l.sink, view, win,
                                  ids, k, width, local_top, length, top + size_t(row) * dcp_top_k);
                    dense_reuse = {};
                    if (!verifying) RUN(w.commit(length, view, st));
                    continue;
                }
#endif
                // The projection arena is idle from the final index launch
                // through MLA. A subsequent projection invalidates this view.
                const bool gather = width + win > mla_dense_rows;
                if (reinterpret_cast<void*>(mla.dense) == ws || gather) dense_reuse = {};
                RUN(prepare_prefill_kv(dense_reuse, slot, source, row, view, win, k,
                                       scratch.visible + length - 1, gather ? 0 : width, mla, st,
                                       start-std::min(127,start-lower), lower));
                int panel = gather ? (mla_dense_rows - win) / 512 : length;
                if (panel < 1) throw std::logic_error("short MLA tile");
                for (int offset = 0; offset < length; offset += panel) {
                    int count = std::min(panel, length - offset);
                    int r = row + offset;
                    auto selected = top + r * 512;
                    if (gather) {
                        // The joined index array is distinct from the remap.
                        // win_ids and cached top IDs survive subsequent layers.
                        auto compact = reinterpret_cast<int*>(qx);
                        gather_top_rows(k, selected, width, win, count, mla.dense, compact, st);
                        selected = compact;
                    }
                    RUN(sparse_attention_prepared(q + r * width_q + q_offset, win, ids + offset * 128, gather ? count * 512 : width,
                                                  selected, l.sink + head_offset, mla,
                                                  o + r * width_q + q_offset, count, st, heads, width_q,
                                                  fuse_inverse ? rope_ids + r : nullptr, table));
                }
                if (!verifying)
                    RUN(w.commit(length, view, st));
            }
        }
        if (batch_index && l.indexer.weights_proj) {
            const auto &index = indices[source];
            const int chunk = index_rows_per_chunk(max_width);
            for (int r = first_owned; r < first_owned + owned_rows; r += chunk) {
                const int count = std::min(chunk, first_owned + owned_rows - r);
                BatchLengths lengths{d_starts + r, ratio, d_batch_visible + r};
                auto blocks = i == 20 ? candidates + r * candidate_blocks : nullptr;
                auto restrict_to = i > 20 ? candidates + r * candidate_blocks : nullptr;
                if (opt.pool_pages)
                    RUN(index_select_batched(idx + r * 4096, iw + r * 32, index.data, index.count, page_tables.device,
                                             d_slots + r, lengths, count, max_width, top + r * 512, blocks, restrict_to,
                                             d_batch_page_table, ws, bytes, st));
                else
                    RUN(index_select_batched(idx + r * 4096, iw + r * 32, index.data, index.count, index.size,
                                             index.count / partitions, keys[source].count / partitions, d_slots + r,
                                             lengths, count, max_width, top + r * 512, blocks, restrict_to,
                                             d_batch_page_table, d_kv_offsets, ws, bytes, st));
            }
        }
        if (fast_mla && owned_rows) {
            mark(ProfMla, 0);
            const auto &extra = keys[std::max(source, 0)];
            RUN(dsv41_mla64_decode_fast(reinterpret_cast<const uint16_t *>(q + first_owned * width_q + q_offset), window_layer_base[i],
                                         win_ids + first_owned * 128, fast_main_indptr, extra.data, top + first_owned * 512, fast_extra_indptr,
                                         l.sink + head_offset, reinterpret_cast<uint16_t *>(o + first_owned * width_q + q_offset), owned_rows,
                                         opt.slots * Window::slots, extra.count * extra.size, max_width > 0,
                                         rope_ids + first_owned, table, ws, bytes, st, extra.size, heads, width_q));
        }
    };
    unsigned q8_exchanges = 0, ce_exchanges = 0, column_exchanges = 0, shared_aux_i8 = 0;
    bool ce_prepacked = false;
    unsigned stripe_packs = 0, shared_forks = 0, local_gates = 0;
    size_t ce_bytes = 0;
    auto compact_step = [&] {
        if (!fq || !fused || !fused_ring || draft) return false;
        return decode_wire == comm::RowWire::Q8 ? unsigned(m) <= fused_ring->q8.capacity :
               !cut && decode && decode_wire == comm::RowWire::Bf16 && unsigned(m) <= fused_ring->capacity;
    };
#if HDLAB_ENABLE_QUANT_FITQ20
    const bool slot_decode = tile_step && m == 32 && enabled_by_default("HDLAB_W21_SLOTS");
    const bool raw_decode = tile_step && m <= 2 && enabled_by_default("HDLAB_W21_BF16");
    const void* decode_slots = nullptr;
#endif
    auto post_reduce = [&](const float* partial_input, const BFloat* addend, const BFloat* norm,
                           int next, bool attention) {
        const bool compact = compact_step();
        TpFusedArgs args{};
        args.mode = norm ? TpFusedMode::ArHcPostPreNormA8 : TpFusedMode::ArHcPostOnly;
        args.rows = m;
        args.comb = cur_comb;
        args.post = cur_post;
        args.next_pre = cur_pre;
        args.residual = cur_h;
        args.activation = norm ? x : nullptr;
        args.norm = norm;
        args.inv_rms = inv;
        args.addend = addend;
#if HDLAB_ENABLE_QUANT_FITQ20
        args.raw_decode = raw_decode;
        if (attention && decode_slots) {
            args.slots = {std::exchange(decode_slots,nullptr),ids,mapping,unsigned(global),unsigned(topk)};
            args.slot_weights = scores;
            partial_input = nullptr;
        }
#endif
        if (compact) args.wire = decode_wire;
        args.ce_prepacked = std::exchange(ce_prepacked,false);
        column_exchanges += args.ce_prepacked;
        if (args.wire == comm::RowWire::Q8) {
            ++q8_exchanges;
            if (unsigned(m) >= comm::Q8Transport::ce_rows) {
                ++ce_exchanges;
                ce_bytes += comm::Q8Transport::bytes(size_t(m) * H);
            }
            args.gather = !attention && sp;
            args.owned_begin = first_owned;
            args.owned_end = first_owned + owned_rows;
        }
#if HDLAB_ENABLE_QUANT_FITQ20
        dispatch.source = nullptr;
        row_weight = nullptr;
        // QX is disjoint from projection and expert scratch. Its previous
        // reader (Wo/Gather) retired on st. The next user follows both joins.
        if (norm && compact && inline_a8 && dense && !cut && args.wire == comm::RowWire::Q8 &&
            unsigned(m) >= comm::Q8Transport::ce_rows && (!attention || next < full_layers) &&
            (attention || (m >= 1024 && group_decode && shared_plan &&
                           enabled_by_default("HDLAB_FITQ20_MOE_ROW_A8")))) {
            const auto* w = attention ? layer(next).qa.fq : &weights.fitq20_rank.experts[next].front().gate;
            const auto* peer = attention ? w : &weights.fitq20_rank.shared[next].gate;
            if (w && w->cols == H && w->rot_in && w->rot_in <= 128 && !(128%w->rot_in) &&
                peer->sign_in == w->sign_in && peer->rot_in == w->rot_in &&
                fitq20::bind_rht_workspace({qx,size_t(m)*8192*sizeof(*qx),st},m,H,H,row_basis)) {
                args.ce_row_a8 = true;
                args.xq = row_basis.xq;
                args.scales = row_basis.scales;
                args.weighted_sum = row_basis.weighted_sum;
                args.signs = w->sign_in;
                args.rotation = w->rot_in;
                row_weight = w;
            }
        }
        if (norm && compact && tile_step) {
            const auto* w = attention ? layer(next).qa.fq : &weights.fitq20_rank.experts[next].front().gate;
            // FITQ does not use the dense MXFP4 intermediate. Keep this slab
            // alive through both consumers, independent of either stream's scratch.
            if (w && w->cols == H && w->a8_block_size == 128 && w->rot_in && w->rot_in <= 128 &&
                fitq20::bind_rht_workspace({mid, mid_bytes, st}, 2 * m, H, 128, dispatch.prepacked)) {
                dispatch.prepacked.rows = m;
                const size_t used = fitq20::rht_workspace_bytes(2*m,H);
                if (stripe_pack && args.wire == comm::RowWire::Q8 && unsigned(m) < comm::Q8Transport::ce_rows &&
                    used + 2ull*m*(H/128)*sizeof(int) <= mid_bytes)
                    args.block_sums = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(mid) + used);
                stripe_packs += args.block_sums != nullptr;
                args.xq = dispatch.prepacked.xq;
                args.scales = dispatch.prepacked.scales;
                args.weighted_sum = dispatch.prepacked.weighted_sum;
                args.signs = dispatch.signs = w->sign_in;
                args.rotation = dispatch.rotation = w->rot_in;
                dispatch.second_rotation = 0;
                // The paired projection would otherwise launch one CTA just
                // to re-read the same normalized row with different signs.
                if (attention && !sp && split_decode && m <= 8) {
                    auto* kv_basis = layer(next).kv.fq;
                    if (kv_basis && kv_basis->cols == H && kv_basis->a8_block_size == 128 &&
                        kv_basis->code == w->code && kv_basis->rot_in && kv_basis->rot_in <= 128) {
                        args.second_signs = dispatch.second_signs = kv_basis->sign_in;
                        args.second_rotation = dispatch.second_rotation = kv_basis->rot_in;
                    }
                }
                dispatch.source = x;
            }
        }
#endif
        if (graph) {
            args.d_epoch_base = d_base_seq + 1;
            args.epoch_offset = fused_epoch - bases[1];
        }
        cudaEvent_t ready_event{};
        if (profile && opt.timetable_detail && (unsigned(m) >= comm::Q8Transport::ce_rows || std::getenv("HDLAB_PROBE_READY"))) {
            mark(ProfAllReduce, 5);
            if (ne >= timing_capacity) throw std::logic_error("peer timing capacity");
            bucket[ne] = ProfMhc;
            component[ne] = 0;
            ready_event = events[ne++];
        }
        check(tp_fused_launch(*fused_ring, id, fused_epoch++, partial_input, args, st, 1u << 22,
                              ready_event, mhc_aux_pending ? mhc_join : nullptr, true, ce_done));
        if (mhc_aux_pending) mhc_aux_pending = aux_armed = false;
    };
    auto after_attention = [&](int i) {
        const auto &l = layer(i);
        mark(ProfWo, 0);
        const bool compact = compact_step();
        const bool q8 = compact && decode_wire == comm::RowWire::Q8;
        const bool ring_attention = compact && (tp_attention || q8) && !fused_mhc;
        const bool pipeline = q8 && dense && ce_copy && !cut && !sp && unsigned(m) >= comm::Q8Transport::ce_rows;
        auto column_sender = [&](const float* input, cudaEvent_t dependency = nullptr) {
            TpFusedArgs args{};
            args.rows = m;
            args.addend = y;
            return comm::Q8Columns{*fused_ring,unsigned(id),st,ce_copy,ce_packed,ce_done,input,args,dependency};
        };
        auto project_o = [&](int first, int count) {
            if (!fast_mla && !fuse_inverse)
                RUN(rotate(o + first * width_q, count, width_q / 512, 512, rope_ids + first, rope[!draft && i >= 2], true, st));
            if (!fq) activation(o + first * width_q, count * width_q, st);
#if HDLAB_DSV41_QUANT_FITQ20
            const int panel = fq ? fitq_panel(*l.oa_groups[0].fq, count, bytes) : 512;
#else
            const int panel = 512;
#endif
            for (int b = first; b < first + count; b += panel) {
                int n = std::min(first + count - b, panel);
#if HDLAB_DSV41_QUANT_FITQ20
                if (fq) {
#if HDLAB_ENABLE_QUANT_FITQ20
                    if (n <= 64 && tile_step) {
                        const auto& w = *l.oa_groups[group_start].fq;
                        fitq20::SegTab tab{};
                        const unsigned groups = width_o / w.rows;
                        for (unsigned g = 0; g < groups; ++g)
                            if (!tab.append(*l.oa_groups[group_start + g].fq,
                                    matrix_view(qx + b * width_o + g * w.rows, n, w.rows, width_o))) break;
                        if (tab.count == groups) {
                            fitq20::M1Pack chain{};
                            if (m == 1 && l.ob.fq)
                                chain = fitq20::plan_m1_pack({mid, mid_bytes, st},
                                    *l.ob.fq, o_begin, width_o);
                            const auto rc = fitq20::linear_independent(matrix_view(o + b * width_q, n, width_q),
                                                                      tab, {ws, bytes, st}, local_sm, chain);
                            if (rc == DispatchStatus::Ok) continue;
                            if (rc != DispatchStatus::Unsupported) throw std::runtime_error("independent projection");
                        }
                    }
                    if (n >= 64) {
                        fitq20::DenseGroup groups[std::size(l.oa_groups)]{};
                        const int num_groups = width_o / 1024;
                        for (int g = 0; g < num_groups; ++g)
                            groups[g] = {matrix_view(o + b * width_q + g * 4096, n, 4096, width_q),
                                         matrix_view(qx + b * width_o + g * 1024, n, 1024, width_o),
                                         *l.oa_groups[group_start + g].fq};
                        const auto batch = std::span(groups,size_t(num_groups));
                        bool integer = false;
                        // The column sender first borrows partial in Wo_b,
                        // after all Wo_a groups have consumed their INT32 sums.
                        Workspace a{ws,bytes,st}, b_sums{q,size_t(m)*topk*H*sizeof(*partial),st};
                        const auto& w = groups[0].weight;
                        const size_t fixed = num_groups * (fitq20::rht_workspace_bytes(n,w.cols,w.cols)
                                                         + size_t(w.rows)*w.cols);
                        if (fixed > a.bytes && fixed <= b_sums.bytes) std::swap(a,b_sums);
                        auto rc = fitq20::plan2_dense(dense,batch,a,false,true,&integer,b_sums);
                        dense_i8 += integer;
                        if (rc == DispatchStatus::Capacity || rc == DispatchStatus::Unsupported)
                            rc = fitq20::dense_prefill(batch,{ws,bytes,st},local_sm);
                        if (rc == DispatchStatus::Ok) {
                            ++wo_batches;
                            continue;
                        }
                        if (rc != DispatchStatus::Capacity && rc != DispatchStatus::Unsupported)
                            throw std::runtime_error("batched FITQ projection");
                    }
#endif
                    for (int g = 0; g < width_o / 1024; ++g)
                        RUN(project_fitq20(matrix_view(o + b * width_q + g * 4096, n, 4096, width_q),
                                           *l.oa_groups[group_start + g].fq,
                                           matrix_view(qx + b * width_o + g * 1024, n, 1024, width_o),
                                           {ws, bytes, st}, local_sm));
                }
#endif
#if HDLAB_DSV41_QUANT_MXFP
                if (!fq)
                    RUN(sm80_woa_mxfp8_splitk_ws(o + b * width_q, l.oa.w, l.oa.s, qx + b * width_o, ws, bytes,
                                                 n, width_o / 1024, 1024, 4096, woa_splitk(n), st));
#endif
            }
            if (!fq) activation(qx + first * width_o, count * width_o, st);
#if HDLAB_ENABLE_QUANT_FITQ20
            if (sliced_replica) {
                for (int b = first; b < first + count; b += 512) {
                    const int n = std::min(first + count - b, 512);
                    RUN(int(fitq20::linear_columns(matrix_view(qx + b * width_o, n, width_o), *l.ob.fq,
                            o_begin, matrix_view(y + b * H, n, H), {ws, bytes, st}, local_sm)));
                }
                return;
            }
            if (pipeline && ring_attention && l.ob.fq && !first && count == m) {
                auto sender = column_sender(nullptr);
                const auto* wo_slices = std::getenv("HDLAB_PREFILL_WO_COL_SLICES");
                const auto parts = wo_slices ? epilogue::OutputColumns::parse_parts(wo_slices) : 4u;
                const fitq20::DenseGroup g{matrix_view(qx,m,width_o),matrix_view(y,m,H),*l.ob.fq};
                bool integer = false;
                auto rc=prefill && enabled_by_default("HDLAB_PREFILL_WO_Q8")
                    ? fitq20::gpu::dense_q8_columns(g,{ws,bytes,st},sender,parts) : DispatchStatus::Unsupported;
                if (rc==DispatchStatus::Ok) integer=true;
                else if (rc==DispatchStatus::Unsupported || rc==DispatchStatus::Capacity)
                    rc = fitq20::plan2_dense_columns(dense,g,{ws,bytes,st},
                    {partial,size_t(m)*topk*H*sizeof(*partial),st},sender.output(parts),integer);
                if (rc == DispatchStatus::Ok) {
                    wo_parts += sender.submitted;
                    ce_prepacked = true;
                    dense_i8 += integer;
                    return;
                }
                if (rc != DispatchStatus::Capacity && rc != DispatchStatus::Unsupported)
                    throw std::runtime_error("FITQ output slice");
            }
#endif
            linear(qx, l.ob, y, H, width_o, first, count);
        };
        slices(id, m, project_o);
#if HDLAB_ENABLE_QUANT_FITQ20
        dispatch.source = nullptr;
#endif
        if (tp_attention && !ring_attention) {
            mark(ProfAllReduce, 5);
            convert_rows<<<m * H / 256, 256, 0, st>>>(values, y);
            reduce_slice(43 + i, 0, m, st);
            convert_rows<<<m * H / 256, 256, 0, st>>>(y, values);
        }
        BFloat* attention_result = y;
        if (sp && !ring_attention) {
            mark(ProfAttnSp, 5);
            static_assert(max_tp * H <= attention_width);
            int longest = 0;
            for (int r = 0; r < plan.tp; ++r)
                slices(r, m, [&](int, int count) { longest = std::max(longest, count); });
            size_t packet = size_t(longest) * H * 2, used = 0;
            auto tx = reinterpret_cast<std::byte *>(q), rx = reinterpret_cast<std::byte *>(o);
            // The owner already has a contiguous result. Only a short
            // packet needs a padded copy. Never copy our own packet back.
            slices(id, m, [&](int first, int count) {
                used = size_t(count) * H * 2;
                if (used == packet) tx = reinterpret_cast<std::byte*>(y + first * H);
                else check(cudaMemcpyAsync(tx, y + first * H, used, cudaMemcpyDeviceToDevice, st));
            });
            if (used < packet)
                check(cudaMemsetAsync(tx + used, 0, packet - used, st));
            Collective op{1, seq++, unsigned(43 + i), unsigned(longest), H * 2};
            if (!comm.hdlab_comm_allgather_bytes(op, {tx, packet}, {rx, plan.tp * packet}, ticket, st))
                throw std::runtime_error("attention exchange");
            // Equal contiguous owner ranges already have the consumer's
            // row order. Keep the gathered buffer live through mHC.
            if (longest * plan.tp == m) attention_result = o;
            else for (int r = 0; r < plan.tp; ++r) {
                if (r == id) continue;
                auto src = rx + r * packet;
                slices(r, m, [&](int first, int count) {
                    check(cudaMemcpyAsync(y + first * H, src, count * H * 2, cudaMemcpyDeviceToDevice, st));
                    src += count * H * 2;
                });
            }
        }
        mark(ProfMhc, 0);
        if (mhc_aux_pending && !ring_attention) {
            check(cudaStreamWaitEvent(st, mhc_join, 0));
            mhc_aux_pending = false;
            aux_armed = false;
        }
        if (ring_attention) {
            post_reduce(nullptr, attention_result, l.ffn.norm, i, false);
            if (!overlap_mhc) mix(l.ffn);
        } else if (fused_mhc) {
            RUN(hdlab_mhc_fused_small_m(attention_result, cur_h, cur_post, cur_comb, cur_pre, l.ffn.fn, l.ffn.scale,
                                        l.ffn.base, l.ffn.norm, alt_h, x, alt_post, alt_comb, alt_pre,
                                        inv, ws, bytes, m, H, 1, 1e-20f, 1e-20f, 1e-6f, 1e-6f, 2.f, 20, 0, st));
            std::swap(cur_h, alt_h);
            swap_mix();
        } else {
            if (fused)
                RUN(hdlab_mhc_post_collapse_rmsnorm(attention_result, cur_h, cur_post, cur_comb, cur_pre, l.ffn.norm,
                                                    cur_h, x, inv, m, H, 1, 1, 1, 1e-20f, 1e-20f, st));
            else {
                residual<<<grid, 256, 0, st>>>(cur_h, nullptr, attention_result, cur_post, cur_comb, nullptr);
                collapse(l.ffn.norm);
            }
            if (!overlap_mhc)
                mix(l.ffn);
        }
#if HDLAB_ENABLE_QUANT_FITQ10
        const bool routed_fitq = fq || l.experts;
#else
        const bool routed_fitq = fq;
#endif
#if HDLAB_DSV41_QUANT_FITQ20
        const int layer_index = draft ? 40 + i : i;
#endif
        const bool ring_step = q8 || (fused_ring && !cut && !draft &&
            unsigned(m) <= fused_ring->capacity && precollapse(i + 1));
        int part = routed_fitq ? 1 : 2;
#if HDLAB_DSV41_QUANT_MXFP
        bool int8 = !routed_fitq && mxfp4_int8_enabled && m >= mxfp4_int8_min_m;
#else
        constexpr bool int8 = false;
#endif
        RoutingPolicy policy = draft ? RoutingPolicy{} : opt.routing;
        policy.router_barrier = router_barrier;
        if (similarity && !draft) {
            policy.sere_top_neighbors = neighbors + i * 384 * sere_neighbors;
            policy.sere_top_sims = similarity + i * 384 * sere_neighbors;
            policy.sere_k = sere_neighbors;
        }
        bool align = int8 || (!routed_fitq && (m > 224 || cut || masked ||
                     policy.mass_threshold < 1 || policy.relative_drop_tau > 0));
        bool small_fused = fused && !routed_fitq && !align && m <= 24;
        // The shared branch has a separate plan and never borrows routed ws.
        bool overlap = cut ? plan.tp == 1 : options.overlap_shared;
        bool fuse_shared = small_fused && !overlap;
        // Unwind before fixed() ends capture, even if either branch throws.
        struct AuxGuard {
            Rank &rank;
            bool active = false;
            void fork() {
                check(cudaEventRecord(rank.aux_fork, rank.st));
                check(cudaStreamWaitEvent(rank.aux, rank.aux_fork, 0));
                active = true;
            }
            void join(bool published = false) {
                if (!published) check(cudaEventRecord(rank.aux_join, rank.aux));
                check(cudaStreamWaitEvent(rank.st, rank.aux_join, 0));
                active = false;
            }
            ~AuxGuard() {
                if (active && cudaEventRecord(rank.aux_join, rank.aux) == cudaSuccess)
                    cudaStreamWaitEvent(rank.st, rank.aux_join, 0);
            }
        } guard{*this};
        // The auxiliary reduction owns only its output interval. The next
        // microbatch may immediately reuse the projection and routing scratch.
        auto ffn_microbatch = [&](int offset, int count) {
            const int end = offset + count;
            auto output = values + offset * H;
            auto partial_rows = partial + offset * topk * H;
#if HDLAB_ENABLE_QUANT_FITQ20
            // Some arena layouts alias the routed partial with O. In that
            // case borrow only Q beyond the bounded shared expert scratch.
            // Both readers of the common basis retire at the aux join.
            Workspace shared_scratch=shared_prefill;
            Workspace idle{o,size_t(m)*attention_width*sizeof(*o),st};
            if (partial==o && fq && count>=1024) {
                idle.data=q;
                if (shared_scratch.data==q) {
                    const auto d=weights.fitq20_rank.shared[layer_index].gate.rows;
                    const auto reserve=fitq20::rht_workspace_bytes(count,H,H)+2ull*d*H;
                    if (reserve<=shared_ws_bytes) shared_scratch={shared_ws,shared_ws_bytes,aux};
                    else if (reserve<idle.bytes) {
                        shared_scratch.bytes=reserve;
                        idle.data=static_cast<uint8_t*>(idle.data)+reserve;
                        idle.bytes-=reserve;
                    } else idle={};
                }
            }
            fitq20::RhtA8Rows common{};
            const fitq20::RhtA8Rows* basis=nullptr;
            if (fq && dense && shared_plan && group_decode && count>=1024 && idle.data &&
                enabled_by_default("HDLAB_FITQ20_MOE_ROW_A8")) {
                const auto& shared=weights.fitq20_rank.shared[layer_index].gate;
                const auto& routed_gate=weights.fitq20_rank.experts[layer_index].front().gate;
                const auto need=fitq20::rht_workspace_bytes(count,H,H);
                if (shared.sign_in==routed_gate.sign_in && shared.rot_in==routed_gate.rot_in &&
                    shared.cols==H && routed_gate.cols==H && need<idle.bytes) {
                    basis = packed_basis(shared,x+offset*H,count);
                    if (!basis) {
                        const auto rc=fitq20::prequant_rht_a8(matrix_view(x+offset*H,count,H),
                            shared.sign_in,shared.rot_in,H,{idle.data,need,st},common);
                        if (rc!=DispatchStatus::Ok) throw std::runtime_error("common expert A8");
                        basis=&common;
                        idle.data=static_cast<uint8_t*>(idle.data)+need;
                        idle.bytes-=need;
                    }
                }
            }
#endif
            auto shared_experts = [&](cudaStream_t stream) {
#if HDLAB_DSV41_QUANT_FITQ20
                if (fq) {
                    const auto &shared = weights.fitq20_rank.shared[layer_index];
                    Workspace scratch = shared_scratch;
                    scratch.stream = stream;
                    if (dense && shared_plan && count >= 64 && shared.gate.rows <= slice_width/2) {
                        const unsigned d = shared.gate.rows;
                        bool integer = false;
                        auto rc = fitq20::plan2_shared(shared_plan,matrix_view(x + offset*H,count,H),
                            matrix_view(y + offset*H,count,H),shared,weights.clamp_limit,scratch,
                            matrix_view(slice,count,d),matrix_view(slice + size_t(count)*d,count,d),&integer,basis);
                        if (rc == DispatchStatus::Ok) {
                            ++shared_lt;
                            shared_aux_i8 += integer && stream == aux;
                            return;
                        }
                        if (rc != DispatchStatus::Capacity && rc != DispatchStatus::Unsupported)
                            throw std::runtime_error("shared FITQ projection");
                    }
                    if (!tile_step && count > 16 && enabled_by_default("HDLAB_FITQ20_FUSED_SHARED")) {
                        auto rc = fitq20::moe_prefill(matrix_view(x + offset * H, count, H),
                            matrix_view(y + offset * H, count, H), nullptr, nullptr, nullptr,
                            {&shared, 1}, nullptr, 1, weights.clamp_limit, {}, scratch, local_sm);
                        if (rc == DispatchStatus::Ok) return;
                        if (rc != DispatchStatus::Capacity && rc != DispatchStatus::Unsupported)
                            throw std::runtime_error("shared FITQ prefill");
                    }
                    std::array<Route, 512> unit;
                    for (unsigned j = 0; j < unit.size(); ++j) unit[j] = {j, 0, 1.f, 0};
                    for (int b = offset; b < end; b += 512) {
                        int rows = std::min(end - b, 512);
                        RUN(int(fitq20::moe_routed_forward(matrix_view(x + b * H, rows, H),
                                matrix_view(y + b * H, rows, H), {&shared, 1}, {unit.data(), size_t(rows)},
                                1, shared.gate.rows, weights.clamp_limit, {shared_ws, shared_ws_bytes, stream},
                                local_sm, tile_step)));
                    }
                    return;
                }
#endif
#if HDLAB_DSV41_QUANT_MXFP
                // Attention is complete. Only this branch writes slice, qx and y during FFN.
                auto shared_x = slice + m * shared_x_offset;
                activation(x + offset * H, shared_x, count * H, stream);
                auto sh = plan.shared[id];
                auto shared = [&](BFloat *src, MX w, BFloat *dst, int n, int k) {
                    // The decode launcher clears its counters on the supplied stream.
                    for (int b = 0; b < count; b += 512)
                        RUN(dsv41_linear_sharded(src + b * k, w.w, w.s, dst + b * n, std::min(count - b, 512), n, k,
                                                 0, n, shared_ws, shared_ws_bytes, local_sm, stream));
                };
                shared(shared_x, l.gate, qx, sh.rows, H);
                shared(shared_x, l.up, slice, sh.rows, H);
                swiglu<<<(count * sh.rows + 255) / 256, 256, 0, stream>>>(qx, slice, count * sh.rows);
                activation(qx, count * sh.rows, stream);
                shared(qx, l.down, y + offset * H, H, sh.rows);
#endif
            };
            mark(ProfRouter, part);
            // The shared expert depends on x, never on route IDs. Start it
            // before top-k for the shorter grouped decode, and publish its
            // completion event before launching the routed branch.
            const bool early_shared = overlap && tile_step && fq && group_decode && count >= 2 &&
                                      count <= 32 && enabled_by_default("HDLAB_FITQ20_EARLY_SHARED");
            const bool defer_shared = overlap && fq && group_decode &&
                ((tile_step && count >= 2 && !early_shared) ||
                 (prefill && count > 16 && enabled_by_default("HDLAB_DSV41_DEFER_SHARED")));
            if (overlap && !defer_shared) {
                guard.fork();
                shared_experts(aux);
                if (early_shared) {
                    check(cudaEventRecord(aux_join, aux));
                    ++shared_forks;
                }
            }
            int bm = count >= 225 ? 32 : 16;
            if (align)
                check(cudaMemsetAsync(partial_rows, 0, count * topk * H * sizeof(*partial_rows), st));
            const bool full_router = fq && !align && !masked && count > 512 && count <= 65535 &&
                policy.mass_threshold >= 1 && policy.relative_drop_tau <= 0 && !sere_enabled(policy,count) &&
                size_t(count)*global*8*sizeof(float) <= bytes;
            if (full_router) {
                ++router_panels;
                RUN(sm80_router_topk_panel(x + offset*H, l.router, l.bias, scores + offset*topk,
                    ids + offset*topk, ws, bytes, count, H, global, topk, 1.5f, st));
            }
            for (int b = full_router ? end : offset; b < end; b += 512) {
                ++router_panels;
                int n = std::min(end - b, 512), cap = n * topk + local * (bm - 1), blocks = (cap + bm - 1) / bm;
                if (align && b != offset)
                    mark(ProfRouter, part);
                policy.active_row_mask = masked ? active_row_mask + b + (i >= ced_cut ? crossing : 0) + (i >= 21 ? suffix.row_offset : 0) : nullptr;
                RUN(sm80_fused_gate_topk_align_policy(x + b * H, l.router, l.bias, mapping, nullptr, nullptr,
                                               scores + b * topk, ids + b * topk, align ? sorted : nullptr,
                                               align ? experts : nullptr, align ? padded : nullptr, ws, n, H,
                                               global, local, topk, bm, cap, blocks, 1.5f, 1, 0, policy, st));
#if HDLAB_DSV41_QUANT_MXFP
                if (align)
                    mark(ProfMxfp4, part);
                if (int8) {
                    Q8Workspace buf(mid, n, topk, H, inter);
                    AlignedRoutes routes8{sorted, experts, padded, blocks, bm, n * topk, topk, local};
                    RUN(dsv41_quantize_bf16_to_q8_32(x + b * H, buf.input, n, H, st));
                    RUN(dsv41_mxfp4_int8_w13_swiglu_quant(buf.input, l.w13.w, l.w13.s, buf.mid, routes8, H, inter,
                                                          st));
                    RUN(dsv41_mxfp4_int8_w2_gemm(buf.mid, l.w2.w, l.w2.s, partial + b * topk * H, routes8, H,
                                                 inter, scores + b * topk, 1, st));
                } else if (align) {
                    RUN(sm80_mxfp4_moe_w13_swiglu(x + b * H, l.w13.w, l.w13.s, mid, sorted, experts, padded,
                                                  scores + b * topk, n, 2 * inter, H, blocks, bm, topk, 0, 10, st));
                    RUN(sm80_mxfp4_moe_gemm(mid, l.w2.w, l.w2.s, partial + b * topk * H, sorted, experts, padded,
                                            scores + b * topk, n * topk, H, inter, blocks, bm, 1, 1, st));
                }
#endif
            }
            if (defer_shared) {
                guard.fork();
                shared_experts(aux);
            }
            if (fuse_shared) {
                mark(ProfShared, 3);
                shared_experts(st);
            }
            if (!align)
                mark(routed_fitq ? ProfFitq : ProfMxfp4, part);
#if HDLAB_DSV41_QUANT_FITQ20 || HDLAB_ENABLE_QUANT_FITQ10
            if (routed_fitq) {
                // Router panels have already populated all IDs. The BF16
                // MXFP4 partial arena is idle throughout FITQ projection.
                int start = offset;
#if HDLAB_ENABLE_QUANT_FITQ20
                if (fq && group_decode && !tile_step && (count > 32 || (!draft && !verifying && count > 16))) {
                    const auto &table = weights.fitq20_rank.experts[layer_index];
                    int panel = count;
                    while (start < end) {
                        const int n = std::min(panel, end-start);
                        fitq20::RoutedPath route{};
                        std::optional<comm::Q8Columns> sender;
                        if (pipeline && overlap && guard.active && n == m) {
                            // Only the first pack needs the shared BF16 addend.
                            // The router, gate/up and first Down slice run ahead.
                            check(cudaEventRecord(aux_join,aux));
                            sender.emplace(column_sender(routed,aux_join));
                        }
                        const auto* setting=std::getenv("HDLAB_PREFILL_DOWN_COL_SLICES");
                        // Use the active layer height, including the shorter CED suffix.
                        const unsigned default_parts = m >= 8000 ? 8u : 4u;
                        auto columns=sender ? sender->output(setting ? epilogue::OutputColumns::parse_parts(setting) : default_parts)
                                            : epilogue::OutputColumns{};
                        auto submit=[&](unsigned first,unsigned last) {
                            if (route==fitq20::RoutedPath::SmemReuse) {
                                sender->partial=nullptr;
                                sender->args.slots={partial,ids,mapping,unsigned(global),unsigned(topk)};
                                sender->slot_weights=scores;
                            }
                            return sender->submit(first,last)==cudaSuccess;
                        };
                        if (sender && prefill && !start && enabled_by_default("HDLAB_PREFILL_MOE_SLOTS")) {
                            columns.context=&submit;
                            columns.accept_slots=true;
                            columns.publish=[](void* ctx,unsigned first,unsigned last) {
                                return (*static_cast<decltype(submit)*>(ctx))(first,last);
                            };
                        }
                        auto rc = fitq20::moe_prefill(matrix_view(x + start*H, n, H),
                            matrix_view(routed + start*H, n, H), ids + start*topk, mapping, scores + start*topk,
                            table, d_experts[layer_index], topk, weights.clamp_limit,
                            matrix_view(partial + start*topk*H, n*topk, H), {ws, bytes, st}, local_sm, global, &route,
                            columns,idle,n==count ? basis : nullptr);
                        if (sender && sender->next) {
                            if (sender->next != H || rc != DispatchStatus::Ok)
                                throw std::runtime_error("partial routed CE");
                            down_parts += sender->submitted;
                            // The first successful submit waited on aux_join.
                            // No more work was enqueued on aux since its record.
                            guard.active = false;
                            ce_prepacked = true;
                        }
                        if (rc == DispatchStatus::Unsupported) break;
                        if (rc == DispatchStatus::Capacity && n > 32) {
                            panel = n/2;
                            continue;
                        }
                        if (rc != DispatchStatus::Ok) throw std::runtime_error("routed FITQ prefill");
                        staged_panels += route == fitq20::RoutedPath::TwoStage;
                        reuse_panels += route == fitq20::RoutedPath::SmemReuse;
                        row_panels += route == fitq20::RoutedPath::RowA8 || route == fitq20::RoutedPath::TwoStage ||
                                      route == fitq20::RoutedPath::SmemReuse;
                        ++grouped_panels;
                        start += n;
                    }
                }
#endif
                fallback_rows += end - start;
                for (int b = start; b < end; b += 512) {
                    int n = std::min(end - b, 512);
#if HDLAB_DSV41_QUANT_FITQ20
                    if (fq) {
                        const auto &w = weights.fitq20_rank.experts[layer_index].front();
                        dispatch.distinct = expert_counts && tile_step && m == 32 && n == m
                            ? expert_counts + layer_index : nullptr;
                        RUN(int(fitq20::moe_routed_forward_device(matrix_view(x + b * H, n, H),
                                matrix_view(routed + b * H, n, H), ids + b * topk, mapping, scores + b * topk,
                                d_experts[layer_index], n, topk, H, inter, local, weights.clamp_limit,
                                w.gate.sign_in, w.gate.rot_in, w.down.sign_in, w.down.rot_in,
                                w.gate.a8_block_size, {ws, bytes, st}, st,
                                tile_step && weights.fitq20_rank.stream_decode[layer_index] ? local_sm : 0,
                                weights.fitq20_rank.families[layer_index],
                                slot_decode && ring_step && compact && !cut && !b && n == m &&
                                decode_wire == comm::RowWire::Q8 ? &decode_slots : nullptr)));
                        continue;
                    }
#endif
#if HDLAB_ENABLE_QUANT_FITQ10
                    prepare_routes<<<20 * n, 256, 0, st>>>(x + b * H, output, ids + b * topk, mapping,
                                                           scores + b * topk, routes, topk);
                    if (!fitq_moe(output, routed + b * H, n, l.experts, routes, l.code,
                                  {ws, bytes, st}, FitqPath::StreamBoth, local, inter))
                        throw std::runtime_error("FITQ projection");
#endif
                }
            }
#endif
#if HDLAB_DSV41_QUANT_MXFP
            if (!routed_fitq && !align && m <= 24) {
#if HDLAB_DSV41_DRAFTER
                if (draft)
                    RUN(sm80_mxfp4_moe_small_m_dspark_ep3(x, l.w13.w, l.w13.s, l.w2.w, l.w2.s, ids, mapping,
                        scores, fuse_shared ? y : nullptr, partial, ws, bytes, m, st));
                else
#endif
                    RUN(sm80_mxfp4_moe_small_m_ep_n(x, l.w13.w, l.w13.s, l.w2.w, l.w2.s, ids, mapping,
                        scores, fuse_shared ? y : nullptr, partial, ws, bytes, m, local, inter, st));
            } else if (!routed_fitq && !align) {
                RUN(sm80_mxfp4_moe_mid_m(x, l.w13.w, l.w13.s, l.w2.w, l.w2.s, ids, mapping, scores, partial, ws,
                                         bytes, m, topk, local, global, H, inter, 10, st));
            }
#endif
            if (!fuse_shared) {
                mark(ProfShared, 3);
                if (overlap) {
                    if (guard.active) guard.join(early_shared);
                    // The shared output is ready for the sender at aux_join.
                    // Mix reads only the previous residual and inverse RMS.
                    // Queue it immediately after shared, without waiting for
                    // the routed projection. Only the receiver needs mhc_join.
                    if (ring_step && compact && overlap_mhc) {
                        aux_armed = true;
                        mix_on(l.ffn, shared_ws, aux);
                        check(cudaEventRecord(mhc_join, aux));
                        mhc_aux_pending = true;
                    }
                } else
                    shared_experts(st);
            }
            // The compact sender adds routed FP32 and shared BF16 directly.
            if (ring_step && compact) return;
            combine<<<20 * count, 256, 0, st>>>(output, fuse_shared ? nullptr : y + offset * H,
                                                routed_fitq ? routed + offset * H : nullptr,
                                                routed_fitq ? nullptr : partial_rows, !align && m <= 24 ? 1 : topk,
                                                overlap && small_fused);
        };
        if (cut && !q8) {
            // Attention exchanges use 43..82. All ranks issue the same consecutive pair per layer.
            const int half = cut, op = 83 + 2 * i;
            ffn_microbatch(0, half);
            if (plan.tp > 1) {
                guard.fork();
                reduce_slice(op, 0, half, aux);
            }
            ffn_microbatch(half, m - half);
            // Charge only the exposed wait and second reduction to the main stream timeline.
            mark(ProfAllReduce, 5);
            if (plan.tp > 1) guard.join();
            if (overlap_mhc) {
                check(cudaEventRecord(aux_fork, st));
                check(cudaStreamWaitEvent(aux, aux_fork, 0));
                aux_armed = true;
                mix_on(l.ffn, shared_ws, aux);
                check(cudaEventRecord(mhc_join, aux));
                mhc_aux_pending = true;
            }
            reduce_slice(op + 1, half, m - half, st);
        } else {
            // Both partitions write disjoint output intervals. Ship their
            // concatenation once, including any uneven final partition.
            if (cut) {
                ffn_microbatch(0, cut);
                ffn_microbatch(cut, m - cut);
            } else ffn_microbatch(0, m);
            mark(ProfAllReduce, 5);
            if (overlap_mhc && !mhc_aux_pending) {
                check(cudaEventRecord(aux_fork, st));
                check(cudaStreamWaitEvent(aux, aux_fork, 0));
                aux_armed = true;
                mix_on(l.ffn, shared_ws, aux);
                check(cudaEventRecord(mhc_join, aux));
                mhc_aux_pending = true;
            }
            if (!ring_step) reduce_slice(i + 1, 0, m, st);
        }
        mark(ProfMhc, 0);
        if (mhc_aux_pending && !ring_step) {
            check(cudaStreamWaitEvent(st, mhc_join, 0));
            mhc_aux_pending = false;
            aux_armed = false;
        }
#if HDLAB_ENABLE_QUANT_FITQ20
        dispatch.source = nullptr;
#endif
        if (ring_step) {
            post_reduce(compact ? routed : values, compact ? y : nullptr,
                        precollapse(i + 1) ? layer(i + 1).attn.norm : nullptr, i + 1, true);
        } else if (precollapse(i + 1))
            RUN(residual_collapse_f32(values, cur_h, cur_post, cur_comb, cur_pre, layer(i + 1).attn.norm, x, inv, m, st));
        else
            residual<<<grid, 256, 0, st>>>(cur_h, values, nullptr, cur_post, cur_comb, nullptr);
        if (opt.debug_check_rank_determinism) {
            auto hash = [&](const void *ptr, int n, int j) {
                digest<<<std::min(512, (n + 255) / 256), 256, 0, st>>>(static_cast<const unsigned *>(ptr), n,
                                                                       hashes + 3 * i + j, hashes + 120, !j);
            };
            hash(cur_h, m * 2 * H, 0);
            if (!sp)
                hash(top, m * 512, 1);
            hash(ids, m * topk, 2);
            if (!id && m % 512 == 0) {
                for (int panel = 0; panel < m / 512; panel++)
                    digest<<<512, 256, 0, st>>>(reinterpret_cast<const unsigned *>(cur_h + panel * 512 * 4 * H),
                                                512 * 2 * H, hashes + 121 + 40 * panel + i, hashes + 120,
                                                true);
            }
        }
        check(cudaGetLastError());
    };
    std::vector<int64_t> token(n);
#if HDLAB_DSV41_DRAFTER
    if (draft) {
        fixed([&] {
            initialize();
            for (int i = 0; i < layers; ++i) {
                before_attention(i);
                attention(i);
                after_attention(i);
            }
            mark(ProfHead, 6);
            draft_head(n);
        });
        launch.end();
        timetable::Span readback("drv_draft_read", "", host);
        // Merge writes dense batch rows. Preserve unrelated pending slots across batches.
        if (prob_draft)
            for (const auto &seg : segments)
                check(cudaMemcpyAsync(slot_proposals + seg.slot * controls.k,
                                      reinterpret_cast<DraftProposal *>(ws) + seg.row,
                                      controls.k * sizeof(DraftProposal), cudaMemcpyDeviceToDevice, st));
        read_draft(n);
    } else
#endif
    {
        auto head = [&] {
            collapse(weights.norm);
            auto src = x;
            if (n == 1)
                src = x + (m - 1) * H;
            else if (n != m) {
                int r = 0;
                for (auto &seg : segments) {
                    check(cudaMemcpyAsync(y + r * H, x + (seg.row + seg.length - 1) * H, H * 2,
                                          cudaMemcpyDeviceToDevice, st));
                    ++r;
                }
                src = y;
            }
#if HDLAB_DSV41_QUANT_FITQ20
            if (local_head) {
                if (owned_rows)
                    RUN(project_fitq20(matrix_view(src + first_owned * H, owned_rows, H), *weights.target_lm_head(),
                                       matrix_view(logits, owned_rows, sample_vocab), {ws, bytes, st}, local_sm));
                return;
            }
            if (weights.fq_head)
                RUN(project_fitq20(matrix_view(src, n, H), *weights.fq_head,
                                   matrix_view(logits, n, v.rows), {ws, bytes, st}, local_sm));
            else
#endif
            if (!bf16_tc::launch_gemm(st, local_sm, weights.head, src, n, v.rows, H, logits))
                throw std::runtime_error("head");
            if (parallel)
                return;
            finite_logits<<<(n * v.rows + 255) / 256, 256, 0, st>>>(logits, n * v.rows, hashes + 120);
            if (graph && shared_mask) {
                mask_logits<<<dim3((v.rows + 255) / 256, n), 256, 0, st>>>(logits, vocab_mask, v);
            } else if (!graph) {
                int head_row = 0;
                for (const auto &seg : segments) {
                    int count = verifying ? seg.length : 1;
                    if (seg.sampling.mask) {
                        check(cudaMemcpyAsync(vocab_mask, seg.sampling.mask, 129280 / 8, cudaMemcpyHostToDevice,
                                              st));
                        mask_logits<<<dim3((v.rows + 255) / 256, count), 256, 0, st>>>(logits + head_row * v.rows,
                                                                                       vocab_mask, v);
                    }
                    head_row += count;
                }
            }
            argmax(logits, n);
        };
        auto submit_engram = [&] {
#if HDLAB_ENABLE_QUANT_FITQ20
            // WKV uses a third stream. Never share the main or auxiliary
            // split-K ticket arrays with an independently running projection.
            RestorePolicy restore_engram{dispatch,dispatch};
            dispatch.split = false;
            dispatch.tickets = nullptr;
            dispatch.source = nullptr;
#endif
            check(cudaEventRecord(aux_fork, st));
            check(cudaStreamWaitEvent(engram_stream, aux_fork, 0));
            for (int j = 0; j < 2; ++j) {
                RUN(engram_prefetch_wkv(tables.gate(j,id), step_generation, rows[j],
                    layer(j ? 14 : 1).engram, engram_e, engram_kv[j], m, engram_stream,
                    engram_polls, grouped ? d_base_seq + 2 : nullptr));
                check(cudaEventRecord(engram_ready[j], engram_stream));
            }
        };
        if (step_generation && !grouped) submit_engram();

        bool projected_l14=false;
        auto project_l14 = [&](bool force) {
            if (step_generation || projected_l14 || !prefill || m<=batch_rows || !opt.engram_prefetch || partitioned) return;
            if (!force && ready[1].wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
            ready[1].get();
            if (!l14_generation) return;
            // DMA and the L1 consumer are independent predecessors. Snapshot
            // the DMA event before re-recording it for projection completion.
            check(cudaStreamWaitEvent(engram_stream,engram_ready[1],0));
            if (engram_begin[1]) check(cudaEventRecord(engram_begin[1],engram_stream));
            RUN(engram_prefetch_wkv(tables.gate(true,id),l14_generation,rows[1],
                                    layer(14).engram,engram_e,engram_kv[0],m,engram_stream));
            check(cudaEventRecord(engram_ready[1],engram_stream));
            projected_l14=true;
        };
        auto await_engram = [&](int j) {
            if (step_generation) {
                check(cudaStreamWaitEvent(st, engram_ready[j], 0));
                return;
            }
            ready[j].get();
            if (j) project_l14(true);
            check(cudaStreamWaitEvent(st, engram_ready[j], 0));
        };
        auto apply_engram = [&](int index) {
            int j = index == 14;
            auto w = layer(index).engram;
            local_gates += m > 1 && w.local_abort;
            if (opt.engram_prefetch && (!j || m <= batch_rows || projected_l14))
                RUN(engram_apply_prefetched(nullptr,w,cur_h,engram_kv[j && !projected_l14],m,st,tables.gate(j,id)));
            else RUN(engram(rows[j], nullptr, w, cur_h, qx, q, m, st));
        };
        if (grouped && step_generation) {
            fixed([&] {
                submit_engram();
                initialize();
                for (int i = 0; i < 40; ++i) {
                    if (i == 1 || i == 14) {
                        await_engram(i == 14);
                        apply_engram(i);
                    }
                    before_attention(i);
                    attention(i);
                    after_attention(i);
                }
                head();
            });
        } else if (grouped) {
            constexpr int boundaries[] = {0, 1, 14, 40};
            for (int part = 0; part < 3; ++part) {
                int first = boundaries[part];
                if (part) {
                    timetable::Span wait(part == 2 ? "drv_engram_wait_l14" : "drv_engram_wait_l1", "", host);
                    await_engram(part - 1);
                }
                fixed([&] {
                    if (!part)
                        initialize();
                    else
                        apply_engram(first);
                    for (int i = first; i < boundaries[part + 1]; ++i) {
                        before_attention(i);
                        attention(i);
                        after_attention(i);
                    }
                    if (part == 2)
                        head();
                });
            }
        } else {
            fixed([&] {
                initialize();
                before_attention(0);
            });
            for (int i = 0; i < full_layers; ++i) {
                if (i>=1 && i<14) project_l14(false);
                attention(i);
                int next = i + 1;
                bool engram_next = next < full_layers && layer(next).engram.q;
                fixed([&] {
                    after_attention(i);
                    if (compressed(next) || (next == 21 && yoco.active && !skip_decoder)) {
                        // L20 produced the full compressed plane and candidate blocks.
                        // Rebase only decoder inputs. Compressor metadata stays full.
                        // CED needs all compressed L20 keys, but only suffix
                        // queries/windows. The device slot and its commit stay full.
                        const auto slice = crossing ? YocoPrefillPlan::RowSlice{crossing,chunk_len-crossing}
                                                    : yoco.slice_rows_for_layer(next, chunk_start, chunk_len);
                        if (crossing) {
                            write_kv_only(crossing);
                            decoder.swa_floor=chunk_start+crossing;
                            decoder.active_rows-=std::min(decoder.active_rows,unsigned(crossing));
                        }
                        int offset = slice.row_offset;
                        decoder.start += offset;
                        decoder.length = m = slice.row_count;
                        segments = {&decoder, 1};
                        grid.y = m;
                        cur_h += size_t(offset) * 4 * H;
                        cur_pre += offset * 4;
                        if (offset) {
                            // Move overlapping slices through idle workspace.
                            auto rebase = [&](auto *ptr, size_t stride) {
                                auto size = m * stride * sizeof(*ptr);
                                if (size > bytes) throw std::logic_error("replay scratch overflow");
                                check(cudaMemcpyAsync(ws, ptr + offset * stride, size, cudaMemcpyDeviceToDevice, st));
                                check(cudaMemcpyAsync(ptr, ws, size, cudaMemcpyDeviceToDevice, st));
                            };
                            rebase(pos, 1);
                            rebase(positions, 1);
                            rebase(rope_ids, 1);
                            if (crossing) {
                                if (precollapse(next)) {
                                    rebase(x,H);
                                    rebase(inv,1);
                                }
#if HDLAB_ENABLE_QUANT_FITQ20
                                row_weight=nullptr;
                                dispatch.source=nullptr;
#endif
                            } else {
                                rebase(candidates, candidate_blocks);
                                top = slice.top_rows(top_storage);
                            }
                            // L20 has compression ratio one. DCP stores logical IDs,
                            // while dense IDs include the original window extent.
                            if (!crossing && !dcp) {
                                const int delta = mla_window_rows(m, decoder.start) -
                                                  mla_window_rows(chunk_len, chunk_start);
                                if (delta) rebase_dense_top<<<m, dcp_top_k, 0, st>>>(top, delta);
                            }
                            rebase(cs.visible, 1);
                            if (capture)
                                for (size_t j = 0; j < opt.tap_layer_ids.size(); ++j)
                                    if (opt.tap_layer_ids[j] < unsigned(next))
                                        rebase(taps + j * opt.rows * H, H);
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
                            for (auto &r : external) {
                                const auto &ids = r.model->config.target_layer_ids;
                                for (size_t j = 0; j < ids.size(); ++j)
                                    if (ids[j] < unsigned(next))
                                        rebase(r.capture + j * opt.rows * H, H);
                            }
#endif
                        }
                        for (int l = next; l < layers; ++l) {
                            auto &w = windows[decoder.slot][l];
                            if (w.len < decoder.start) w.len = decoder.start;
                        }
                        cut = split_rows();
                    }
                    if (next < full_layers && !engram_next)
                        before_attention(next);
                });
                if (engram_next) {
                    mark(ProfEngram, 4);
                    timetable::Span wait(next == 14 ? "drv_engram_wait_l14" : "drv_engram_wait_l1", "", host);
                    await_engram(next == 14);
                    wait.end();
                    apply_engram(next);
                    if (next==1 && prefill && m>batch_rows && opt.engram_prefetch && !partitioned) {
                        check(cudaEventRecord(aux_fork,st));
                        check(cudaStreamWaitEvent(engram_stream,aux_fork,0));
                    }
                    fixed([&] { before_attention(next); });
                }
            }
            mark(ProfHead, 6);
            if (parallel)
                ++part_index;
            if (kv_only) write_kv_only(chunk_len);
            if (!skip_decoder && !prefill) fixed(head);
        }
        // Replay skips captured host code. Publish state once after all launches.
        if (batch_comp)
            for (int s = 0; s < 4; ++s)
                for (size_t j = 0; j < segments.size(); ++j)
                    if (segments[j].slot >= 0)
                        advance_comp_slot(compressors[segments[j].slot][s], h_comp_slots[s][j]);
        if (fast_mla && !verifying)
            for (auto &seg : segments)
                if (seg.slot >= 0)
                    for (auto &w : windows[seg.slot])
                        RUN(w.commit(seg.length, w.ring, st));
        launch.end();
        if (prefill && opt.timetable_detail)
            std::fprintf(stderr,"ced_dispatch rank=%d mode=%u P=%d start=%d rows=%d S=%d T=%d "
                "floor=%d full_compute_layers=%d kv_only_layer=%d kv_only_rows=%d full_rows=%d "
                "direct=%d priority_lane=%d\n",
                id,unsigned(opt.ced_mode),first_segment.prompt_tokens,chunk_start,chunk_len,
                opt.ced_plan(first_segment.prompt_tokens).split,opt.ced_plan(first_segment.prompt_tokens).tail,
                floor,full_layers,(kv_only || crossing) ? ced_cut : -1,kv_only ? chunk_len : crossing,kv_only ? 0 : chunk_len-crossing,
                int(batch_index && fast_mla),int(owner != nullptr));
        if (trace_prefill)
            std::fprintf(stderr,"pipeline_dispatch rank=%d rows=%d split_index=%u pruned=%u inline_rows=%u rope=%u\n",
                         id,chunk_len,split_panels,pruned_panels,inline_rows,rope_panels);
        if (trace_prefill && options.host_embed)
            std::fprintf(stderr,"embed_dispatch rank=%d rows=%d distinct=%d bytes=%zu local_abort=%d\n",
                         id,chunk_len,distinct,size_t(distinct)*H*sizeof(*host_embed_stage),int(layer_views[1].engram.local_abort != nullptr));
        if (trace_prefill)
            std::fprintf(stderr,"twostage_dispatch rank=%d rows=%d panels=%u reuse=%u\n",id,chunk_len,staged_panels,reuse_panels);
        if (trace_prefill)
            std::fprintf(stderr, "prefill_dispatch rank=%d rows=%d attn=%s owned=%d q_width=%d split=%d "
                "wo_batches=%u router_panels=%u grouped=%u fallback_rows=%u dense_i8=%u shared_lt=%u "
                "shared_aux_i8=%u column_ce=%u inv_rope=%d ce_int8=%u layers=%d row_a8=%u wo_parts=%u down_parts=%u mqa_tc=%d mla_heads=%d mla_v2=%u\n",
                id, chunk_len, sp ? "dp" : "tp", owned_rows, width_q, cut, wo_batches, router_panels,
                grouped_panels, fallback_rows, dense_i8, shared_lt, shared_aux_i8, column_exchanges, int(fuse_inverse && !fast_mla), ce_exchanges, full_layers, row_panels, wo_parts, down_parts, tc_panels,
                heads, dsv41_mla_v2_launches()-mla_begin);
        // Parity only. Observe the actual local or sharded head before
        // sampling. Asking for "full" here would disable the local head.
        if (opt.trace_replica_logits && target_rows && live_rows && !full) {
            const size_t elements = local_head ? size_t(sample_count) * sample_vocab : size_t(live_rows) * v.rows;
            out.logits.resize(elements);
            if (elements)
                check(cudaMemcpyAsync(out.logits.data(), logits, elements * sizeof(float), cudaMemcpyDeviceToHost, st));
        }
        if (skip_decoder || prefill) {
            // Interior prefill chunks have no requested sample or decoder taps.
            token.front() = 0;
        } else if (parallel || local_head) {
            timetable::Span sampling("drv_sample_total", "", host);
            const auto live = size_t(live_rows);
            if (local_head) {
                if (sample_count) sample(owned_segments.first(sample_count), input, false,
                    std::span(token).subspan(sample_begin, sample_count), true);
            } else if (live == segments.size()) sample_target(segments, input, verifying, full, opt, token);
            else sample_target(segments.first(live), input.first(live), false, false, opt,
                               std::span(token).first(live));
        } else {
            check(cudaMemcpyAsync(token.data(), result, n * 8, cudaMemcpyDeviceToHost, st));
            if (verifying)
                check(cudaStreamSynchronize(st));
        }
        if (verifying)
            out.tokens.assign(token.begin(), token.end());
        mark(ProfIngest, 6);
        std::vector<int> matched(opt.slots);
        if (verifying) {
            if (segments.size() > opt.slots)
                throw std::logic_error("verify segment capacity");
            for (size_t j = 0; j < segments.size(); ++j) {
                const auto &seg = segments[j];
                matched[j] = accepted(input.subspan(seg.row + 1, seg.verifiable()),
                                      std::span(out.tokens).subspan(seg.row, seg.length));
                if (!batch_comp)
                    finish_verify(seg, matched[j], partitions);
            }
            if (batch_comp)
                finish_verify_batch(segments, std::span(matched).first(segments.size()));
        }
#if HDLAB_DSV41_DRAFTER
        if (!skip_decoder && !kv_only) {
            std::vector<int> ingest_counts(opt.slots);
            for (size_t j = 0; j < segments.size(); ++j)
                ingest_counts[j] = verifying ? matched[j] + 1 : segments[j].length;
            ingest_batch(segments, std::span(ingest_counts).first(segments.size()), opt.rows);
            if (sparse_top) {
                for (size_t j = 0; j < segments.size(); ++j) {
                    const auto &seg = segments[j];
                    int last = seg.row + ingest_counts[j] - 1;
                    int producer = 0;
                    if (sp) {
                        while (producer+1 < plan.tp && int(j) >= attn_step.ranks[producer+1].slot_begin)
                            ++producer;
                    }
                    if (!id) (owner ? owner : this)->selection_owner[seg.slot] = producer;
                    if (sp && id != producer) continue;
                    auto cache = slot_pages(keys[3],seg.slot,partitions,384);
                    int base_row = int((cache.data - keys[3].data)/384);
                    int prefix = dcp && seg.start + seg.length >= dcp_top_k ? 0 :
                                 mla_window_rows(seg.length,seg.start);
                    publish_selection<<<3,512,0,st>>>(sparse_top + last*512,opt.rows*512,
                        accepted_top + seg.slot*3*512,cache,prefix,base_row,seg.start+ingest_counts[j],fast_mla);
                }
            }
#if HDLAB_DSV41_QUANT_FITQ20
            // Retain the accepted row, never a rejected suffix or a different slot's tap.
            for (auto &r : external)
                for (size_t j = 0; j < segments.size(); ++j) {
                    auto &cfg = r.model->config;
                    int last = segments[j].row + ingest_counts[j] - 1;
                    check(cudaMemcpy2DAsync(r.committed + size_t(segments[j].slot) * cfg.tap_width(), H * 2,
                        r.capture + last * H, opt.rows * H * 2, H * 2, cfg.target_layer_ids.size(),
                        cudaMemcpyDeviceToDevice, st));
                }
#endif
        }
#endif
    }
    mark(ProfMhc, 0);
    timetable::Span sync("drv_sync_wait", "", host);
    DeviceSequence state;
    uint64_t bad;
    auto read = [&](void *dst, const void *src, size_t size) {
        check(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, st));
    };
    if (!id && opt.debug_check_rank_determinism && m % 512 == 0)
        read(out.panels.data(), hashes + 121, out.panels.size() * 8);
    read(&state, ticket, sizeof(state));
#if HDLAB_ENABLE_QUANT_FITQ20
    std::array<unsigned,std::tuple_size_v<decltype(sources)>> active_counts{};
    const bool audit_experts = expert_counts && tile_step && m == 32 && !cut && layers == int(active_counts.size());
    if (audit_experts) read(active_counts.data(),expert_counts,sizeof(active_counts));
#endif
    DeviceSequence slice_state{};
    if (slice_buffers.data && chunk_len >= 64)
        read(&slice_state, slice_buffers.sequence(), sizeof(slice_state));

    read(&bad, hashes + 120, 8);
    if (opt.debug_check_rank_determinism)
        read(out.hashes.data(), hashes, 120 * 8);
    if (full) {
        out.logits.resize(n * v.rows);
        read(out.logits.data(), logits, n * v.rows * 4);
    }
    if (ev_step_end)
        check(cudaEventRecord(ev_step_end, st));
    check(cudaStreamSynchronize(st));
    const auto fence = sync.end();
#if HDLAB_ENABLE_QUANT_FITQ20
    if (audit_experts) {
        for (int l=0; l<layers; ++l)
            std::fprintf(stderr,"decode_experts rank=%d rows=%d layer=%d local=%u path=%s\n",
                         id,m,l,active_counts[l],dispatch.stream8 && weights.fitq20_rank.families[l].gate &&
                         weights.fitq20_rank.families[l].down ? "stream_m8" : "grouped_decode");
    }
    if (ce_exchanges && !target_rows)
        std::fprintf(stderr, "comm_mhc rank=%d rows=%d path=ce_int8 exchanges=%u layers=%d total_bytes_per_peer=%zu\n",
                     id, chunk_len, ce_exchanges, full_layers, ce_bytes);
    if (fq && target_rows && m > 0 && m <= 64 && !cached && !(reported_shapes & (1ull << (m - 1)))) {
        reported_shapes |= 1ull << (m - 1);
        if (q8_exchanges)
            std::fprintf(stderr, "comm_mhc rank=%d rows=%d path=%s exchanges=%u layers=%d\n",
                         id, m, unsigned(m) < comm::Q8Transport::ce_rows ? "true_ring" : "ce_int8", q8_exchanges, layers);
        if (m > 1)
            std::fprintf(stderr, "decode_overlap rank=%d rows=%d stripe_packs=%u shared_forks=%u local_gates=%u compact_embed=%d distinct=%d\n",
                         id, m, stripe_packs, shared_forks, local_gates, int(compact_embed), distinct);
        std::fprintf(stderr, "lm_head rank=%d rows=%d replica=%d local_rows=%d vocab=%d\n",
                     id, m, int(plan.replicate_lm_head), sample_count, local_head ? int(sample_vocab) : v.rows);
        const auto& families = weights.fitq20_rank.families;
        const auto eligible_gate = std::count_if(families.begin(), families.end(), [](auto f) { return f.gate; });
        const auto eligible_down = std::count_if(families.begin(), families.end(), [](auto f) { return f.down; });
        std::fprintf(stderr, "decode_tiles rank=%d rows=%d dense_split=%u routed_split=%u grouped=%u shared=%u sms=%d resident=%u layers=%d attn=%s replica=%d fallback_rows=%u prepacked_hits=%u head_begin=%d head_count=%d q_width=%d replica_slice=%d m1_dense=%u m1_gate=%u m1_down=%u low_gate=%u low_down=%u q_pack=%u o_pack=%u wave_dense=%u wave_gate=%u wave_down=%u low_resident=%u/%u eligible=%u/%u tiles16=%u wave16=%u stream8=%u shared32=%u\n",
                     id, m, dispatch.dense, dispatch.routed, dispatch.groups, dispatch.shared, local_sm, dispatch.resident, layers,
                     sp ? "dp" : "tp", int(replicate_full_attn), dispatch.fallback_rows, dispatch.prepacked_hits, head_offset, heads, width_q, int(sliced_replica),
                     dispatch.compact_dense, dispatch.compact_gate, dispatch.fused_down,
                     dispatch.low_gate, dispatch.low_down, dispatch.fused_norm, dispatch.fused_pack,
                     dispatch.dense_wave, dispatch.gate_wave, dispatch.down_wave, dispatch.m1.gate[1], dispatch.m1.down[1],
                     unsigned(eligible_gate), unsigned(eligible_down), dispatch.tiles16,
                     dispatch.wave16, dispatch.streamed, dispatch.shared_tiles);
    }
#endif
    if (target_rows) {
        const bool complete = grouped && out.graph_launches == int(parts.size());
        // Capture executes the launchers once, replay skips them. Associate
        // the recorded M8 count with the same width as the graph hit.
#if HDLAB_ENABLE_QUANT_FITQ20
        if (complete && !cached && fq)
            std::fprintf(stderr, "capture_tiles rank=%d rows=%d width=%d parts=%d stream_m8=%u layers=%d\n",
                         id,m,capacity,out.graph_launches,dispatch.streamed,layers);
#endif
        const auto count = complete ? (cached ? ++graph_hits : ++graph_captures) : ++graph_eager;
        const bool first = !(graph_reasons & (1u << reason));
        const auto row_hits = complete && cached ? ++row_replays.at(m) : 0;
        graph_reasons |= 1u << reason;
        if (first || row_hits == 1 || (complete && (!cached || (count & (count - 1)) == 0))) {
            constexpr const char *labels[]{"disabled", "row_range", "partitioned", "dcp", "timing",
                "debug", "segmented_or_ineligible", "mask", "warmup", "capture", "replay"};
            std::fprintf(stderr, "decode_graph rank=%d rows=%d width=%d mode=%s parts=%d "
                         "row_hits=%llu graph_hits=%llu captures=%llu eager_or_partial=%llu sampler=%s resident_keys=%zu lane=%s\n",
                         id, m, capacity, labels[reason], out.graph_launches,
                         (unsigned long long)row_hits, (unsigned long long)graph_hits, (unsigned long long)graph_captures,
                         (unsigned long long)graph_eager, parallel ? "sample" : "argmax",
                         size_t(std::count_if(cache.begin(), cache.end(),
                                              [](const auto& key) { return key.last_used != 0; })),
                         !partitioned ? "solo" : priority ? "priority" : "worker");
        }
    }
    if (ev_step_end && first_segment.slot >= 0) {
        end_ns = fence ? fence : timetable::now();
        emit_timeline(opt.timetable_detail, draft);
    }
    if (slice_buffers.data && chunk_len >= 64 &&
        (slice_state.error || slice_state.collective_seq != comm.slice_sequence()))
        throw std::runtime_error("auxiliary collective sequence failure");
    if (state.error || state.collective_seq != seq) {
        comm::detail::Header hdr{};
        uint64_t dev_base = 0;
        cudaMemcpy(&hdr, ticket, sizeof(hdr), cudaMemcpyDeviceToHost);
        if (d_base_seq) cudaMemcpy(&dev_base, d_base_seq, sizeof(dev_base), cudaMemcpyDeviceToHost);
        char msg[512];
        std::snprintf(msg, sizeof(msg),
                      "collective sequence failure (rank=%d draft=%d m=%d graph=%d base=%llu dev_base=%llu exp_seq=%llu got_seq=%llu err=%u bank=%u arrive=%u r0=%llu r1=%llu d0=%llu d1=%llu | p0[r=%llu d0=%llu d1=%llu] p1[r=%llu d0=%llu d1=%llu])",
                      id, int(draft), m, int(graph), (unsigned long long)base, (unsigned long long)dev_base,
                      (unsigned long long)seq, (unsigned long long)state.collective_seq,
                      state.error, hdr.bank, hdr.arrive,
                      (unsigned long long)state.ready[0], (unsigned long long)state.ready[1],
                      (unsigned long long)state.done[0], (unsigned long long)state.done[1],
                      (unsigned long long)hdr.mail.peers[0].ready, (unsigned long long)hdr.mail.peers[0].done[0], (unsigned long long)hdr.mail.peers[0].done[1],
                      (unsigned long long)hdr.mail.peers[1].ready, (unsigned long long)hdr.mail.peers[1].done[0], (unsigned long long)hdr.mail.peers[1].done[1]);
        throw std::runtime_error(msg);
    }
    if (!draft) {
        for (auto t : token)
            if (t < 0 || t >= 129280)
                throw std::runtime_error("invalid target token");
        out.token = token.front();
        if (!verifying)
            out.tokens.assign(token.begin(), token.end());
    }
    if (bad)
        throw std::runtime_error("nonfinite activations");
    for (int i = 1; i < ne; i++) {
        float ms;
        check(cudaEventElapsedTime(&ms, events[i - 1], events[i]));
        out.profile_ms[bucket[i - 1]] += ms;
        if (component[i - 1] >= 0)
            out.milliseconds[component[i - 1]] += ms;
    }
}
} // namespace hdlab::dsv41
