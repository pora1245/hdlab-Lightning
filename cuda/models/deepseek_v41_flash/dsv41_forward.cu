#include "dsv41_forward.hpp"
#include "dsv41_kernels.cuh"
#include "dsv41_plan.hpp"
#include "core/bf16_tc_gemm.cuh"
#include <numeric>
#include "dsv41_mxfp4_int8.hpp"
#include <cstdlib>

namespace hdlab::dsv41 {
namespace {
constexpr int H = 5120;
#define RUN(call)                                                                                            \
    do {                                                                                                     \
        int rc = (call);                                                                                     \
        if (rc)                                                                                              \
            throw std::runtime_error(std::string(#call) + " returned " + std::to_string(rc));                \
    } while (0)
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
__global__ void init_rows(int *pos, int64_t *positions, float *pre, int start, bool batch, int count) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < count) {
        pos[r] = row_position(start, r, batch);
        positions[r] = pos[r];
        reinterpret_cast<float4 *>(pre)[r] = make_float4(1, 0, 0, 0);
    }
}
__global__ void lookup(const int *tokens, Vocab v, const BFloat *embed, float *values, int *pos,
                       int64_t *positions, int start, float *pre, bool batch) {
    int r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, t = tokens[r] - v.offset;
    values[r * H + j] = (unsigned)t < (unsigned)v.rows ? float(embed[size_t(t) * H + j]) : 0.f;
    if (!j && pos) {
        pos[r] = row_position(start, r, batch);
        positions[r] = pos[r];
        reinterpret_cast<float4 *>(pre)[r] = make_float4(1, 0, 0, 0);
    }
}
__global__ void residual(BFloat *h, const float *values, const BFloat *y, const float *post,
                         const float *comb, BFloat *tap) {
    int r = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x;
    h += r * 4 * H + j;
    float a[4];
    for (int k = 0; k < 4; k++)
        a[k] = post || tap ? float(h[k * H]) : 0.f;
    if (tap) {
        tap[r * H + j] = .25f * (a[0] + a[1] + a[2] + a[3]);
        return;
    }
    float x = values ? float(BFloat(values[r * H + j])) : float(y[r * H + j]);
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
__global__ void prepare_routes(const BFloat *x, float *input, const int *ids, const int *map,
                               const float *weights, Route *routes) {
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    input[i] = float(x[i]);
    if (i < gridDim.x / 20 * 6)
        routes[i] = {i / 6, unsigned(map[ids[i]]), weights[i], i % 6};
}
__global__ void swiglu(BFloat *gate, const BFloat *up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float g = gate[i], u = up[i];
    g = g > 10 ? 10 : g;
    u = u > 10 ? 10 : u < -10 ? -10 : u;
    gate[i] = g / (1 + expf(-g)) * u;
}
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
Rank::~Rank() {
    cudaSetDevice(id);
    for (auto &step : graphs)
        for (auto &part : step.parts)
            if (part.exec)
                cudaGraphExecDestroy(part.exec);
    if (host_embed_stage)
        cudaFreeHost(host_embed_stage);
    for (auto event : events)
        if (event)
            cudaEventDestroy(event);
    for (auto event : {packed, done, aux_fork, aux_join, ev_step_start, ev_step_end})
        if (event)
            cudaEventDestroy(event);
    for (auto s : {st, copy, dma, aux})
        if (s)
            cudaStreamDestroy(s);
}
void Rank::init(int rank, const Options &opt, const Config &cfg, const PartitionPlan &partition, int sms,
                comm::Config cc, comm::RankBuffers &rb, const float *confidence) {
    id = rank;
    plan = partition;
    local_sm = sms;
    auto quant = Int8Options::parse(std::getenv("HDLAB_DSV41_MXFP4_INT8"),
                                    std::getenv("HDLAB_DSV41_MXFP4_INT8_MIN_M"));
    mxfp4_int8_enabled = quant.enabled;
    mxfp4_int8_min_m = quant.min_m;
    check(cudaSetDevice(id));
    for (auto s : {&st, &copy, &dma, &aux})
        check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    for (auto e : {&packed, &done, &aux_fork, &aux_join})
        check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    if (opt.timetable_events) {
        check(cudaEventCreate(&ev_step_start));
        check(cudaEventCreate(&ev_step_end));
        if (!id && opt.timetable_detail)
            for (auto &event : events)
                check(cudaEventCreate(&event));
    }
    RUN(hdlab_mhc_init(id));
    RUN(sm80_router_align_init(id));
    comm::Layout layout;
    if (!comm::plan_collective(cc, layout))
        throw std::runtime_error("collective plan");
    rb = {mem.get<uint8_t>(layout.bytes), layout.bytes, copy, packed, done};
    if (!comm::initialize_rank(cc, rb, 1))
        throw std::runtime_error("rank initialization");
    ticket = rb.sequence();
    int m = opt.rows, n = opt.context, pages = (n + 63) / 64;
    d_base_seq = mem.get<uint64_t>(1);
    d_mtp_len = mem.get<int>(3);
    if (options.host_embed)
        check(cudaMallocHost(&host_embed_stage, std::min(m, 2048) * H * 2));
    std::vector<int> page(pages), mapping(384, -1);
    std::iota(page.begin(), page.end(), 0);
    std::iota(mapping.begin() + 128 * id, mapping.begin() + 128 * (id + 1), 0);
    auto pt = mem.get<int>(pages, page.data());
    vocab_mask = mem.get<unsigned>(129280 / 32);
    map = mem.get<int>(384, mapping.data());
    for (int i = 0; i < 4; i++) {
        int ratio = i == 3 ? 1 : 2;
        for (auto &slot : compressors)
            slot[i] = {ratio, 0, mem.get<float>(512), mem.get<float>(512)};
        keys[i] = {mem.get<uint8_t>(pages * 64 * 384 / ratio + 64 * 384), pt, 64,
                   (pages + ratio - 1) / ratio};
        indices[i] = {mem.get<uint8_t>(pages * 64 * 68 / ratio + 64 * 68), pt, 64,
                      (pages + ratio - 1) / ratio};
    }
    auto ring = mem.get<uint8_t>(resident_slots * 40 * Window::slots * Window::bytes);
    for (int i = 0; i < 40; ++i) {
        window_layer_base[i] = ring;
        for (auto &slot : windows) {
            slot[i].ring = ring;
            ring += Window::slots * Window::bytes;
        }
    }
    d_slots = mem.get<int>(resident_slots);
    d_starts = mem.get<int>(resident_slots);
    d_batch_visible = mem.get<int>(resident_slots);
    d_kv_offsets = mem.get<int>(resident_slots);
    const int max_pages_per_slot = pages + 1;
    // For long contexts the compact table needs at most partitions * floor(pages / partitions).
    d_batch_page_table = mem.get<int>(std::min(resident_slots * max_pages_per_slot, 70 * 1024 / 4));
    fast_main_indptr = mem.get<int>(m + 1);
    fast_extra_indptr = mem.get<int>(m + 1);
    for (auto &t : rope)
        t = mem.get<float>(64 * n);
    RUN(rope_tables(rope[0], rope[1], n, st));
    cs = {mem.get<float>(m * 512),  mem.get<float>(m * 512), mem.get<BFloat>(m * 512),
          mem.get<BFloat>(m * 128), mem.get<int>(m),         mem.get<int>(m),
          mem.get<int>(m)};
    mla = {mem.get<BFloat>((n + m + 192) * 512), mem.get<int>(m * 640), mem.get<int>(m + 1)};
    tokens = mem.get<int>(m);
    pos = mem.get<int>(m);
    positions = mem.get<int64_t>(m);
    top = mem.get<int>(m * 512);
    candidates = mem.get<int>(m * 2048);
    win_ids = mem.get<int>(m * 128);
    for (auto &p : rows)
        p = mem.get<uint8_t>(m * 6336);
    packed_kv = mem.get<uint8_t>(m * 584);
    window = mem.get<uint8_t>((m + 192) * 584);
    h_alt = mem.get<BFloat>(8 * 4 * H);
    pre_alt = mem.get<float>(8 * 4);
    post_alt = mem.get<float>(8 * 4);
    comb_alt = mem.get<float>(8 * 16);
    h = mem.get<BFloat>(m * 4 * H);
    x = mem.get<BFloat>(m * H);
    y = mem.get<BFloat>(m * H);
    qx = mem.get<BFloat>(m * 8192);
    qr = mem.get<BFloat>(m * 1280);
    q = mem.get<BFloat>(m * 32768);
    o = mem.get<BFloat>(m * 32768);
    slice = mem.get<BFloat>(m * slice_width);
    kv = mem.get<BFloat>(m * 512);
    idx = mem.get<BFloat>(m * 4096);
    if (opt.capture_taps || opt.enable_dspark)
        taps = mem.get<BFloat>(3 * m * H);
    pre = mem.get<float>(m * 4);
    post = mem.get<float>(m * 4);
    comb = mem.get<float>(m * 16);
    inv = mem.get<float>(m);
    iw = mem.get<float>(m * 32);
    values = mem.get<float>(m * H);
    routed = mem.get<float>(m * H);
    ids = mem.get<int>(m * 6);
    scores = mem.get<float>(m * 6);
    routes = mem.get<Route>(m * 6);
    sorted = mem.get<int>(512 * 6 + 128 * 31);
    experts = mem.get<int>(512);
    static_assert(dsv41_mxfp4_int8_workspace_bytes(512, 6, H, 2304) <= 512 * 6 * 2304 * sizeof(BFloat));
    padded = mem.get<int>(1);
    mid = mem.get<BFloat>(512 * 6 * 2304);
    partial = mem.get<BFloat>(m * 6 * H);
    bytes = std::max({size_t(fitq_bytes(std::min(m, 512))), logits_cap,
                      sm80_mxfp8_decode_workspace_bytes(std::min(m, 192), 32768),
                      size_t(sm80_woa_workspace_bytes(std::min(m, 512), 8, 1024, 4096, 4)),
                      sm80_mxfp4_moe_mid_m_workspace_bytes(224, 6, 128, H, 2304),
                      sm80_mxfp4_moe_small_m_ep3_workspace_bytes(24)});
    ws = mem.get<uint8_t>(bytes);
    static_assert(max_shared_rows <= shared_x_offset && shared_x_offset + H <= slice_width);
    if (plan.shared[id].rows > max_shared_rows)
        throw std::logic_error("shared projection exceeds scratch capacity");
    shared_ws_bytes = std::max(sm80_mxfp8_decode_workspace_bytes(std::min(m, 192), H),
                               size_t(max_shared_rows) * H * sizeof(BFloat));
    shared_ws = mem.get<uint8_t>(shared_ws_bytes);
    hashes = mem.get<uint64_t>(121 + out.panels.size());
    int max_head = opt.enable_dspark ? std::min(m, 96) : resident_slots;
    logits = mem.get<float>(max_head * plan.head[id].rows);
    result = mem.get<int64_t>(max_head);
    if (opt.enable_dspark) {
        bias_logits = mem.get<float>(std::min(m, 16) * plan.head[id].rows);
        final_hidden = mem.get<BFloat>(max_head * H);
        prob = mem.get<float>(max_head);
        auto p = mem.get<uint8_t>(resident_slots * 3 * 192 * 584);
        check(cudaMemsetAsync(p, 0, resident_slots * 3 * 192 * 584, st));
        for (auto &slot : mtp)
            for (auto &w : slot) {
                w.ring = p;
                p += 192 * 584;
            }
        for (auto &scratch : verify)
            scratch = {mem.get<float>(max_head * 512),
                       mem.get<float>(max_head * 512),
                       mem.get<BFloat>(max_head * 512),
                       mem.get<BFloat>(max_head * 128),
                       cs.visible,
                       mem.get<int>(max_head),
                       mem.get<int>(max_head)};
    }
    send = mem.get<std::byte>(64 * m);
    recv = mem.get<std::byte>(192 * m);
    check(cudaStreamSynchronize(st));
    weights.load(mem, cfg, id, plan, confidence, options.host_embed);
}
namespace {
Pages partition(Pages p, int slot, int count, int stride) {
    p.count /= count;
    p.data += size_t(slot) * p.count * p.size * stride;
    return p;
}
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
void Rank::finish_verify(const Segment &seg, int matched, int partitions) {
    for (auto &w : windows[seg.slot])
        RUN(w.verify(matched, st));
    for (int i = 0; i < 4; i++) {
        auto k = partition(keys[i], seg.slot, partitions, 384);
        auto index = partition(indices[i], seg.slot, partitions, 68);
        RUN(compressors[seg.slot][i].commit_or_rollback(seg.start + matched + 1, at_row(verify[i], seg.row),
                                                        k, index, rope[1], st));
    }
}
void Rank::emit_timeline(bool detail, bool draft) const {
    const auto ctx = timetable::current;
    auto elapsed = [&](cudaEvent_t event) {
        float ms;
        check(cudaEventElapsedTime(&ms, ev_step_start, event));
        return uint64_t(ms * 1e6);
    };
    const auto start_ns = end_ns - elapsed(ev_step_end);
    static constexpr const char *busy[]{"gpu_step_busy", "gpu_rank1_busy", "gpu_rank2_busy"};
    static constexpr const char *rank[]{"rank=0", "rank=1", "rank=2"};
    timetable::sink(busy[id], start_ns, end_ns, ctx.step, ctx.rows, rank[id]);
    if (id || !detail)
        return;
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
    const auto host = !id && timetable::sink ? timetable::current : timetable::Context{};
    timetable::Span launch("drv_gpu_launch", "", host);
    // Both marks stay outside fixed() so graph replay measures this invocation.
    if (ev_step_start)
        check(cudaEventRecord(ev_step_start, st));
    int m = input.size();
    bool draft = phase == Phase::Propose, verifying = phase == Phase::Verify;
    bool capture = !draft && (opt.capture_taps || std::any_of(segments.begin(), segments.end(),
                                                              [](auto &seg) { return seg.ingest; }));
    auto v = plan.head[id];
    for (auto &seg : segments)
        if (!seg.start && !draft) {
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
    // Each mark starts an interval. Keep the original seven component boundaries
    // alongside the finer buckets (-1 precedes the first legacy interval).
    const bool profile = timing && (!opt.timetable_detail || !id);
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
    auto reduce = [&](int op) {
        mark(ProfAllReduce, 5);
        auto precision = !op || m <= 8 ? CollectivePrecision::Bf16 : CollectivePrecision::BlockInt8;
        if (!comm.enqueue({1, seq++, unsigned(op), unsigned(m), H, m > 8, precision}, values, ticket, st))
            throw std::runtime_error("allreduce");
    };
    bool fused = options.fused_path;
    // Single-pass small-M mHC wins for m <= 8 (-0.35..-0.40 ms) but regresses at m = 16 (+0.72 ms).
    const bool fused_mhc = options.fused_mhc && fused && !draft && m <= 8;
    BFloat *cur_h = h, *alt_h = h_alt;
    float *cur_pre = pre, *alt_pre = pre_alt, *cur_post = post, *alt_post = post_alt;
    float *cur_comb = comb, *alt_comb = comb_alt;
    auto swap_mix = [&] {
        std::swap(cur_pre, alt_pre);
        std::swap(cur_post, alt_post);
        std::swap(cur_comb, alt_comb);
    };
    bool sp = options.attn_sp && !draft && !verifying && segments.size() == 1 && m >= options.attn_sp_min_m;
    const bool fast_mla = options.fast_mla && !draft && !sp &&
                          std::all_of(segments.begin(), segments.end(), [](auto &seg) { return seg.length <= 65; });
    const bool batch_index = fast_mla && phase == Phase::Target && options.batch_index &&
                             segments.size() == input.size();
    std::array<int, resident_slots> slots{}, starts{};
    if (batch_index) {
        for (auto &seg : segments) {
            slots[seg.row] = seg.slot;
            starts[seg.row] = seg.start;
        }
        check(cudaMemcpyAsync(d_slots, slots.data(), m * sizeof(int), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(d_starts, starts.data(), m * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    if (fast_mla)
        init_indptr<<<m / 256 + 1, 256, 0, st>>>(fast_main_indptr, fast_extra_indptr, m);
    const auto split = sp ? AttnSplitPlan::partition(m, sms) : AttnSplitPlan{};
    auto slices = [&](int rank, int rows, auto fn) {
        if (!sp) {
            fn(0, rows);
            return;
        }
        for (int p = 0; p < split.count; ++p) {
            auto [first, count] = split.panels[p][rank];
            if (count)
                fn(first, count);
        }
    };
    auto linear = [&](BFloat *src, MX w, BFloat *dst, int n, int k, int first, int count,
                      int offset = 0, int width = 0, bool query = true) {
        for (int b = first; b < first + count; b += 512) {
            int rows = std::min(first + count - b, 512);
            if (query && sp)
                RUN(dsv41_linear_sharded(src + b * k, w.w, w.s, dst + b * n, rows, n, k, offset,
                                         width ? width : n, ws, bytes, local_sm, st));
            else
                RUN(dsv41_linear(src + b * k, w.w, w.s, dst + b * n, rows, n, k, offset, width ? width : n,
                                 ws, bytes, st));
        }
    };
    auto collapse = [&](BFloat *norm) {
        RUN(hdlab_mhc_post_collapse_rmsnorm(nullptr, cur_h, nullptr, nullptr, cur_pre, norm, nullptr, x, inv, m, H, 0,
                                            1, 1, 1e-20f, 1e-20f, st));
    };
    auto mix = [&](Mix w) {
        for (int base = 0; base < m; base += 512) {
            int n = std::min(512, m - base);
            RUN(hdlab_mhc_mix_gemm_sinkhorn_fused(cur_h + base * 4 * H, w.fn, ws, inv + base, w.scale, w.base,
                                                  cur_pre + base * 4, cur_post + base * 4, cur_comb + base * 16, n, H * 4,
                                                  32, 1e-6f, 1e-6f, 2.f, 20, st));
        }
    };
    mark(ProfEmbed, -1);
    check(cudaMemsetAsync(hashes, 0, (121 + out.panels.size()) * 8, st));
    check(cudaMemsetAsync(top, 255, m * 512 * 4, st));
    check(cudaMemcpyAsync(tokens, input.data(), m * 4, cudaMemcpyHostToDevice, st));
    dim3 grid(20, m);
    int n = verifying ? m : int(segments.size());
    bool uniform = uniform_positions(segments, input);
    // BF16 collectives switch to peer-copy staging at bf16_staged_min_rows, which cannot be stream-captured.
    bool decode = phase == Phase::Target && uniform && m < int(comm::bf16_staged_min_rows);
    GraphStep *graph = nullptr;
    if (options.cuda_graph && !timing && !opt.debug_check_rank_determinism &&
        (decode || (draft && n == 1 && m == 5)) &&
        std::none_of(segments.begin(), segments.end(), [](auto &seg) { return seg.sampling.mask; })) {
        // A draft graph also binds a particular slot's three ring addresses.
        int begin = draft ? decode_keys + segments.front().slot : 0;
        int end = draft ? begin + 1 : decode_keys;
        for (int j = begin; j < end; ++j) {
            auto &key = graphs[j];
            if (!key.rows) {
                key.rows = m;
                key.taps = capture;
                break; // One eager warmup, including all lazy kernel caches.
            }
            if (key.rows == m && key.taps == capture) {
                graph = &key;
                break;
            }
        }
    }
    const uint64_t base = seq;
    if (graph)
        check(cudaMemcpyAsync(d_base_seq, &base, sizeof(base), cudaMemcpyHostToDevice, st));
    int part_index = 0;
    // Record offsets from the start of the entire step. Dynamic regions never
    // take tickets. Each replay advances the host counter by its recorded delta.
    auto fixed = [&](auto body) {
        if (!graph) {
            body();
            return;
        }
        auto &part = graph->parts.at(part_index++);
        if (!part.exec) {
            auto start = seq;
            cudaGraph_t captured{};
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
                cudaStreamEndCapture(st, &captured);
                if (captured)
                    cudaGraphDestroy(captured);
                throw;
            }
            part.alternate_h = cur_h == h_alt;
            part.alternate_mix = cur_pre == pre_alt;
            part.operations = seq - (start - base);
            seq = start;
            check(cudaStreamEndCapture(st, &captured));
            auto status = cudaGraphInstantiate(&part.exec, captured, 0);
            cudaGraphDestroy(captured);
            check(status);
        } else if (fused_mhc) {
            // Replay skips body(), including the swaps needed by uncaptured Engram calls.
            if ((cur_h == h_alt) != part.alternate_h)
                std::swap(cur_h, alt_h);
            if ((cur_pre == pre_alt) != part.alternate_mix)
                swap_mix();
        }
        check(cudaGraphLaunch(part.exec, st));
        seq += part.operations;
        ++out.graph_launches;
    };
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
        check(cudaMemcpyAsync(d_mtp_len, lengths.data(), 3 * sizeof(int), cudaMemcpyHostToDevice, st));
    }
    if (options.host_embed) {
        timetable::Span embed("drv_host_embed", "", host);
        for (int r = 0; r < m; r += 2048) {
            if (r)
                check(cudaStreamSynchronize(st)); // reuse the capped pinned stage
            int size = std::min(2048, m - r);
            gather_embedding(host_embed, input.subspan(r, size), host_embed_stage);
            check(cudaMemcpyAsync(y + r * H, host_embed_stage, size * H * 2, cudaMemcpyHostToDevice, st));
        }
    }
    // Positions change on each replay. Keep them outside all captured nodes.
    if (options.host_embed || graph) {
        if (uniform)
            init_rows<<<(m + 255) / 256, 256, 0, st>>>(pos, positions, cur_pre, segments.front().start, true, m);
        else
            for (auto &seg : segments)
                init_rows<<<(seg.length + 255) / 256, 256, 0, st>>>(
                    pos + seg.row, positions + seg.row, cur_pre + seg.row * 4, seg.start, false, seg.length);
    }
    auto initialize = [&] {
        if (options.host_embed) {
            residual<<<grid, 256, 0, st>>>(cur_h, nullptr, y, nullptr, nullptr, nullptr);
            return;
        }
        if (graph)
            lookup<<<grid, 256, 0, st>>>(tokens, plan.embed[id], weights.embed, values, nullptr, nullptr, 0,
                                         nullptr, false);
        else if (uniform)
            lookup<<<grid, 256, 0, st>>>(tokens, plan.embed[id], weights.embed, values, pos, positions,
                                         segments.front().start, cur_pre, true);
        else
            for (auto &seg : segments) {
                int r = seg.row;
                lookup<<<dim3(20, seg.length), 256, 0, st>>>(tokens + r, plan.embed[id], weights.embed,
                                                             values + r * H, pos + r, positions + r,
                                                             seg.start, cur_pre + r * 4, false);
            }
        reduce(0);
        mark(ProfEmbed, 5);
        residual<<<grid, 256, 0, st>>>(cur_h, values, nullptr, nullptr, nullptr, nullptr);
    };
    int topk = draft ? 3 : 6, global = draft ? 128 : 384, local = draft ? plan.dspark_ep[id].rows : 128;
    auto mapping = draft ? weights.expert_map : map;
    int layers = draft ? 3 : 40;
    auto layer = [&](int i) -> const Layer & { return draft ? weights.mtp[i] : weights.layers[i]; };
    auto precollapse = [&](int next) {
        return fused && next < layers && !layer(next).engram.marlin && !(next >= 37 && capture);
    };
    auto before_attention = [&](int i) {
        const auto &l = layer(i);
        mark(ProfMhc, 0);
        if (i >= 37 && capture)
            residual<<<grid, 256, 0, st>>>(cur_h, nullptr, nullptr, nullptr, nullptr,
                                           taps + (i - 37) * opt.rows * H);
        if (fused_mhc && (!i || !precollapse(i))) {
            RUN(hdlab_mhc_fused_small_m(nullptr, cur_h, nullptr, nullptr, cur_pre, l.attn.fn, l.attn.scale,
                                        l.attn.base, l.attn.norm, nullptr, x, alt_post, alt_comb, alt_pre,
                                        inv, ws, bytes, m, H, 0, 1e-20f, 1e-20f, 1e-6f, 1e-6f, 2.f, 20, 0, st));
            swap_mix();
        } else {
            if (!i || !precollapse(i))
                collapse(l.attn.norm);
            mix(l.attn);
        }
        mark(ProfQkv, 0);
        auto table = rope[!draft && i >= 2];
        auto input_x = fused && !l.compressor.kv && !l.indexer.marlin ? x : qx;
        if (fused)
            activation(x, input_x, m * H, st);
        else {
            check(cudaMemcpyAsync(input_x, x, m * H * 2, cudaMemcpyDeviceToDevice, st));
            activation(input_x, m * H, st);
        }
        slices(id, m, [&](int first, int count) {
            linear(input_x, l.qa, qr, 1280, H, first, count);
            qnorm<<<count, 256, 0, st>>>(qr + first * 1280, l.qn);
            activation(qr + first * 1280, count * 1280, st);
            if ((sp || fused) && count <= 192)
                linear(qr, l.qb, q, 32768, 1280, first, count);
            else
                for (int j = 0; j < 32768; j += 8192) {
                    linear(qr, l.qb, slice, 8192, 1280, first, count, j, 32768);
                    check(cudaMemcpy2DAsync(q + first * 32768 + j, 65536, slice + first * 8192, 16384,
                                            16384, count, cudaMemcpyDeviceToDevice, st));
                }
            RUN(rotate(q + first * 32768, count, 64, 512, pos + first, table, false, st));
        });
        linear(input_x, l.kv, kv, 512, H, 0, m, 0, 512, false);
        RUN(pack_window(kv, l.kvn, positions, table, packed_kv, m, st));
        mark(ProfCompIndex, 0);
        if (l.indexer.marlin)
            slices(id, m, [&](int first, int count) {
                RUN(index_queries(x + first * H, qr + first * 1280, l.indexer, pos + first, table,
                                  idx + first * 4096, iw + first * 32, count, st));
            });
    };
    int source = -1;
    auto attention = [&](int i) {
        const auto &l = layer(i);
        auto table = rope[!draft && i >= 2];
        if (l.compressor.kv)
            ++source;
        const bool batch_select = batch_index && segments.size() > 1;
        if (batch_index)
            RUN(batched_prepare_window(packed_kv, window_layer_base[i], win_ids, d_slots, d_starts, m, st));
        int max_width = 0;
        for (auto &seg : segments) {
            if (draft) {
                mark(ProfMla, 0);
                draft_attention(seg, i, l.sink);
                continue;
            }
            if (seg.row && !batch_index)
                mark(ProfCompIndex, 0);
            int slot = seg.slot, row = seg.row, length = seg.length, start = seg.start, end = start + length;
            auto k = partition(keys[std::max(source, 0)], slot, partitions, 384);
            auto index = partition(indices[std::max(source, 0)], slot, partitions, 68);
            auto &c = compressors[slot][std::max(source, 0)];
            uint8_t *view = nullptr;
            auto &w = windows[slot][i];
            auto ids = win_ids + row * 128;
            if (batch_index) {
                if (w.pending || w.len != start)
                    throw std::runtime_error("stale target window");
                w.pending = 1;
            } else {
                RUN(w.prepare(packed_kv + row * 584, length, window, view, ids, st,
                              fast_mla ? slot * Window::slots : 0));
            }
            int win = length <= 65 ? 192 : length + std::min(127, start);
            auto scratch = at_row(verifying ? verify[std::max(source, 0)] : cs, row);
            if (l.compressor.kv) {
                RUN(c.prepare(x + row * H, length, l.compressor, scratch, table, st));
                // Preview writes only beyond the published group count. Retain
                // each source's raw rows until the accepted cut is known.
                if (verifying)
                    RUN(c.preview(scratch, k, index, table, st));
                else
                    RUN(c.commit_or_rollback(end, scratch, k, index, table, st));
            }
            int width = i < 2 ? 0 : end / c.ratio;
            max_width = std::max(max_width, width);
            if (l.indexer.marlin && !batch_select)
                slices(id, length, [&](int offset, int count) {
                    int r = row + offset;
                    auto blocks = candidates + r * 2048;
                    Selection selection{top + r * 512, i == 20 ? blocks : nullptr, i > 20 ? blocks : nullptr,
                                        fast_mla ? slot * k.count * 64 : win};
                    RUN(index_select(idx + r * 4096, iw + r * 32, index, scratch.visible + offset, count,
                                     width, selection, ws, bytes, st));
                });
            if (fast_mla)
                continue;
            mark(ProfMla, 0);
            // All panels share the last visible KV extent, even on ranks owning only early queries.
            RUN(prepare_sparse_attention_kv(view, win, k, scratch.visible + length - 1, width, mla, st));
            slices(id, length, [&](int offset, int count) {
                int r = row + offset;
                RUN(sparse_attention_prepared(q + r * 32768, win, ids + offset * 128, width,
                                              top + r * 512, l.sink, mla, o + r * 32768, count, st));
            });
            if (!verifying)
                RUN(w.commit(length, view, st));
        }
        if (batch_select && l.indexer.marlin) {
            const auto &index = indices[source];
            const int ratio = compressors[0][source].ratio;
            BatchLengths lengths{d_starts, ratio, d_batch_visible};
            RUN(index_select_batched(idx, iw, index.data, index.count, index.size, index.count / partitions,
                                     keys[source].count / partitions, d_slots, lengths, m, max_width, top,
                                     i == 20 ? candidates : nullptr, i > 20 ? candidates : nullptr,
                                     d_batch_page_table, d_kv_offsets, ws, bytes, st));
        }
        if (fast_mla) {
            mark(ProfMla, 0);
            const auto &extra = keys[std::max(source, 0)];
            RUN(dsv41_mla64_decode_fast(reinterpret_cast<const uint16_t *>(q), window_layer_base[i],
                                         win_ids, fast_main_indptr, extra.data, top, fast_extra_indptr,
                                         l.sink, reinterpret_cast<uint16_t *>(o), m,
                                         resident_slots * Window::slots, extra.count * 64, max_width > 0,
                                         pos, table, ws, bytes, st));
            if (!verifying)
                for (auto &seg : segments) {
                    auto &w = windows[seg.slot][i];
                    RUN(w.commit(seg.length, w.ring, st));
                }
        }
    };
    auto after_attention = [&](int i) {
        const auto &l = layer(i);
        mark(ProfWo, 0);
        slices(id, m, [&](int first, int count) {
            if (!fast_mla)
                RUN(rotate(o + first * 32768, count, 64, 512, pos + first, rope[!draft && i >= 2], true, st));
            activation(o + first * 32768, count * 32768, st);
            for (int b = first; b < first + count; b += 512) {
                int n = std::min(first + count - b, 512);
                RUN(sm80_woa_mxfp8_splitk_ws(o + b * 32768, l.oa.w, l.oa.s, qx + b * 8192, ws, bytes,
                                             n, 8, 1024, 4096, woa_splitk(n), st));
            }
            activation(qx + first * 8192, count * 8192, st);
            linear(qx, l.ob, y, H, 8192, first, count);
        });
        if (sp) {
            mark(ProfAttnSp, 5);
            // Each rank owns at most m rows. Even all three padded packets fit in o.
            static_assert(3 * H <= 32768);
            size_t packet = size_t(split.longest) * H * 2, used = 0;
            auto tx = reinterpret_cast<std::byte *>(q), rx = reinterpret_cast<std::byte *>(o);
            slices(id, m, [&](int first, int count) {
                check(cudaMemcpyAsync(tx + used, y + first * H, count * H * 2, cudaMemcpyDeviceToDevice, st));
                used += count * H * 2;
            });
            if (used < packet)
                check(cudaMemsetAsync(tx + used, 0, packet - used, st));
            if (!comm.hdlab_comm_allgather_bytes({1, seq++, unsigned(43 + i), unsigned(split.longest), H * 2},
                                                 {tx, packet}, {rx, 3 * packet}, ticket, st))
                throw std::runtime_error("attention exchange");
            for (int r = 0; r < 3; ++r) {
                auto src = rx + r * packet;
                slices(r, m, [&](int first, int count) {
                    check(cudaMemcpyAsync(y + first * H, src, count * H * 2, cudaMemcpyDeviceToDevice, st));
                    src += count * H * 2;
                });
            }
        }
        mark(ProfMhc, 0);
        if (fused_mhc) {
            RUN(hdlab_mhc_fused_small_m(y, cur_h, cur_post, cur_comb, cur_pre, l.ffn.fn, l.ffn.scale,
                                        l.ffn.base, l.ffn.norm, alt_h, x, alt_post, alt_comb, alt_pre,
                                        inv, ws, bytes, m, H, 1, 1e-20f, 1e-20f, 1e-6f, 1e-6f, 2.f, 20, 0, st));
            std::swap(cur_h, alt_h);
            swap_mix();
        } else {
            if (fused)
                RUN(hdlab_mhc_post_collapse_rmsnorm(y, cur_h, cur_post, cur_comb, cur_pre, l.ffn.norm,
                                                    cur_h, x, inv, m, H, 1, 1, 1, 1e-20f, 1e-20f, st));
            else {
                residual<<<grid, 256, 0, st>>>(cur_h, nullptr, y, cur_post, cur_comb, nullptr);
                collapse(l.ffn.norm);
            }
            mix(l.ffn);
        }
        int part = l.experts ? 1 : 2;
        bool int8 = !l.experts && mxfp4_int8_enabled && m >= mxfp4_int8_min_m;
        bool align = int8 || (!l.experts && m > 224);
        bool small_fused = fused && !l.experts && !align && m <= 24;
        bool overlap = options.overlap_shared;
        bool fuse_shared = small_fused && !overlap;
        auto shared_experts = [&](cudaStream_t stream) {
            // Attention is complete. Only this branch writes slice, qx and y during FFN.
            auto shared_x = slice + m * shared_x_offset;
            activation(x, shared_x, m * H, stream);
            auto sh = plan.shared[id];
            auto shared = [&](BFloat *src, MX w, BFloat *dst, int n, int k) {
                // The decode launcher clears its counters on the supplied stream.
                for (int b = 0; b < m; b += 512)
                    RUN(dsv41_linear_sharded(src + b * k, w.w, w.s, dst + b * n, std::min(m - b, 512), n, k,
                                             0, n, shared_ws, shared_ws_bytes, local_sm, stream));
            };
            shared(shared_x, l.gate, qx, sh.rows, H);
            shared(shared_x, l.up, slice, sh.rows, H);
            swiglu<<<(m * sh.rows + 255) / 256, 256, 0, stream>>>(qx, slice, m * sh.rows);
            activation(qx, m * sh.rows, stream);
            shared(qx, l.down, y, H, sh.rows);
        };
        // Unwind before fixed() ends capture, even if either branch throws.
        struct AuxGuard {
            Rank &rank;
            bool active = false;
            void join() {
                check(cudaEventRecord(rank.aux_join, rank.aux));
                check(cudaStreamWaitEvent(rank.st, rank.aux_join, 0));
                active = false;
            }
            ~AuxGuard() {
                if (active && cudaEventRecord(rank.aux_join, rank.aux) == cudaSuccess)
                    cudaStreamWaitEvent(rank.st, rank.aux_join, 0);
            }
        } guard{*this};
        mark(ProfRouter, part);
        if (overlap) {
            check(cudaEventRecord(aux_fork, st));
            check(cudaStreamWaitEvent(aux, aux_fork, 0));
            guard.active = true;
            shared_experts(aux);
        }
        int bm = m >= 225 ? 32 : 16;
        if (align)
            check(cudaMemsetAsync(partial, 0, m * topk * H * 2, st));
        for (int b = 0; b < m; b += 512) {
            int n = std::min(m - b, 512), cap = n * topk + local * (bm - 1), blocks = (cap + bm - 1) / bm;
            if (align && b)
                mark(ProfRouter, part);
            RUN(sm80_fused_gate_topk_align(x + b * H, l.router, l.bias, mapping, nullptr, nullptr,
                                           scores + b * topk, ids + b * topk, align ? sorted : nullptr,
                                           align ? experts : nullptr, align ? padded : nullptr, ws, n, H,
                                           global, local, topk, bm, cap, blocks, 1.5f, 1, 0, st));
            if (align)
                mark(ProfMxfp4, part);
            if (int8) {
                Q8Workspace buf(mid, n, topk, H, 2304);
                AlignedRoutes routes8{sorted, experts, padded, blocks, bm, n * topk, topk, local};
                RUN(dsv41_quantize_bf16_to_q8_32(x + b * H, buf.input, n, H, st));
                RUN(dsv41_mxfp4_int8_w13_swiglu_quant(buf.input, l.w13.w, l.w13.s, buf.mid, routes8, H, 2304,
                                                      st));
                RUN(dsv41_mxfp4_int8_w2_gemm(buf.mid, l.w2.w, l.w2.s, partial + b * topk * H, routes8, H,
                                             2304, scores + b * topk, 1, st));
            } else if (align) {
                RUN(sm80_mxfp4_moe_w13_swiglu(x + b * H, l.w13.w, l.w13.s, mid, sorted, experts, padded,
                                              scores + b * 6, n, 4608, H, blocks, 32, 6, 0, 10, st));
                RUN(sm80_mxfp4_moe_gemm(mid, l.w2.w, l.w2.s, partial + b * 6 * H, sorted, experts, padded,
                                        scores + b * 6, n * 6, H, 2304, blocks, 32, 1, 1, st));
            }
        }
        if (fuse_shared) {
            mark(ProfShared, 3);
            shared_experts(st);
        }
        if (!align)
            mark(l.experts ? ProfFitq : ProfMxfp4, part);
        if (l.experts) {
            for (int b = 0; b < m; b += 512) {
                int n = std::min(m - b, 512);
                prepare_routes<<<20 * n, 256, 0, st>>>(x + b * H, values, ids + b * 6, map, scores + b * 6,
                                                       routes);
                if (!fitq_moe(values, routed + b * H, n, l.experts, routes, l.code, {ws, bytes, st}))
                    throw std::runtime_error("FITQ projection");
            }
        } else if (!align && m <= 24) {
            auto small = draft ? sm80_mxfp4_moe_small_m_dspark_ep3 : sm80_mxfp4_moe_small_m_ep3;
            RUN(small(x, l.w13.w, l.w13.s, l.w2.w, l.w2.s, ids, mapping, scores, fuse_shared ? y : nullptr,
                      partial, ws, bytes, m, st));
        } else if (!align) {
            RUN(sm80_mxfp4_moe_mid_m(x, l.w13.w, l.w13.s, l.w2.w, l.w2.s, ids, mapping, scores, partial, ws,
                                     bytes, m, topk, local, global, H, 2304, 10, st));
        }
        if (!fuse_shared) {
            mark(ProfShared, 3);
            if (overlap)
                guard.join();
            else
                shared_experts(st);
        }
        combine<<<20 * m, 256, 0, st>>>(values, fuse_shared ? nullptr : y, l.experts ? routed : nullptr,
                                        l.experts ? nullptr : partial, !align && m <= 24 ? 1 : topk,
                                        overlap && small_fused);
        reduce(i + 1);
        mark(ProfMhc, 0);
        if (precollapse(i + 1))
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
        read_draft(n);
    } else {
        fixed([&] {
            initialize();
            before_attention(0);
        });
        for (int i = 0; i < layers; ++i) {
            attention(i);
            int next = i + 1;
            bool engram_next = next < layers && layer(next).engram.marlin;
            fixed([&] {
                after_attention(i);
                if (next < layers && !engram_next)
                    before_attention(next);
            });
            if (engram_next) {
                mark(ProfEngram, 4);
                timetable::Span wait(next == 14 ? "drv_engram_wait_l14" : "drv_engram_wait_l1", "", host);
                ready[next == 14].get();
                tables.wait(next == 14, id, st);
                wait.end();
                RUN(engram(rows[next == 14], nullptr, layer(next).engram, cur_h, qx, q, m, st));
                fixed([&] { before_attention(next); });
            }
        }
        mark(ProfHead, 6);
        fixed([&] {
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
            if (!bf16_tc::launch_gemm(st, local_sm, weights.head, src, n, v.rows, H, logits))
                throw std::runtime_error("head");
            finite_logits<<<(n * v.rows + 255) / 256, 256, 0, st>>>(logits, n * v.rows, hashes + 120);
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
            argmax(logits, n);
        });
        launch.end();
        check(cudaMemcpyAsync(token.data(), result, n * 8, cudaMemcpyDeviceToHost, st));
        if (verifying)
            check(cudaStreamSynchronize(st));
        const bool trace_sample = host.step && std::any_of(segments.begin(), segments.end(), [](auto &seg) {
            return seg.sampling.temperature > 0;
        });
        timetable::Span sampling("drv_sample_total", "", trace_sample ? host : timetable::Context{});
        int row = 0;
        for (auto &seg : segments) {
            auto params = seg.sampling;
            for (int j = 0; j < (verifying ? seg.length : 1); j++, row++) {
                if (params.temperature > 0)
                    token[row] = sample(logits + row * v.rows, params, opt.rows);
                params.seed++;
            }
        }
        sampling.end();
        if (verifying)
            out.tokens.assign(token.begin(), token.end());
        mark(ProfIngest, 6);
        for (auto &seg : segments) {
            int keep = seg.length;
            if (verifying) {
                int a = accepted(input.subspan(seg.row + 1, seg.length - 1),
                                 std::span(out.tokens).subspan(seg.row, seg.length));
                finish_verify(seg, a, partitions);
                keep = a + 1;
            }
            if (seg.ingest)
                ingest(seg, keep, opt.rows);
        }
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
    if (ev_step_end) {
        end_ns = fence ? fence : timetable::now();
        emit_timeline(opt.timetable_detail, draft);
    }
    if (state.error || state.collective_seq != seq)
        throw std::runtime_error("collective sequence failure");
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
