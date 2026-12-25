#include "core/static_arena.hpp"
#include "check.hpp"

using namespace hdlab;
constexpr uint64_t GiB = 1ULL << 30;
constexpr uint64_t MiB = 1ULL << 20;

static void contracts() {
    static_assert(sm80_carveout_percent == 75);
    static_assert(ExecMode{} == ExecMode::Strict && ExecMode::Fast != ExecMode::Strict);
    static_assert(smem_stride_u32(16) == 20); // t2
    static_assert(smem_stride_u32(20) == 20); // t2p5
    static_assert(smem_stride_u32(24) == 28); // t3
    static_assert(smem_stride_u32(28) == 28); // t3p5
    static_assert(smem_stride_u32(32) == 36); // t4
    static_assert(smem_stride_u32(40) == 44); // t5
    static_assert(smem_stride_u32(48) == 52); // t6
    static_assert(smem_stride_u32(64) == 68); // plain8
    static_assert(valid_cta(128) && !valid_cta(0) && !valid_cta(33) && !valid_cta(1056));
    static_assert(lane_id(63) == 31 && warp_id(65) == 2);
    static_assert(MlaFp8Split{512, 0}.vector_bytes() == 520);
    static_assert(MlaFp8Split{448, 64}.vector_bytes() == 584);
    static_assert(!MlaFp8Split{UINT32_MAX, 513}.valid());
    static_assert(uint32_t(KvFormat::QsaFp8) == 0 && uint32_t(KvFormat::MlaFp8Split) == 1);
    constexpr auto policy = ModelDescriptor{}.rht_kv;
    static_assert(policy.kv_format == KvFormat::RhtInt8Kv && policy.v_rot_enabled);
    static_assert(policy.sign_mask_version == 1 && policy.draft_kv_format == KvFormat::RhtInt8Kv);
    static_assert(policy.draft_window_cap == 4096 && policy.draft_sink_tokens == 16);
    static_assert(!policy.draft_kv_offload);
    constexpr RhtKvPolicy custom{KvFormat::RhtInt8K, false, 2, KvFormat::Bf16, 2048, 0, true};
    static_assert(custom.kv_format != KvFormat::RhtInt8Latent && custom.draft_kv_offload);
    uint64_t out = 7;
    CHECK(!checked_add(UINT64_MAX, 1, out) && out == 7);
    CHECK(!checked_mul(UINT64_MAX, 2, out));
    CHECK(checked_mul(UINT64_MAX, 0, out) && out == 0);
    CHECK(!align_up(UINT64_MAX, 64, out) && !align_up(9, 3, out));
    CHECK(align_up(65, 64, out) && out == 128);
    CHECK(ceil_div(UINT64_MAX, 64) == 1ULL << 58);
    Tp2Selector selector;
    Collective op{1, 2, 3, 64, 17, true};
    CHECK(selector.mode == Tp2Mode::Unset && !selector.supports(op));
    selector.mode = Tp2Mode::LosslessReduceScatterAllGather;
    CHECK(selector.supports(op));
    op.rows = 63;
    CHECK(!selector.supports(op));
    selector.mode = Tp2Mode::Bf16DirectP2P;
    CHECK(selector.supports(op));
    selector.mode = Tp2Mode::CompressedInt8;
    CHECK(selector.supports(op));
    CHECK(Tp1Local::workspace_bytes == 0 && Tp1Local::run(op));
    CHECK(Linear<QuantFormatId::FitqPacked>({}, {}, {}, {}) == DispatchStatus::Unsupported);
    WeightView w{};
    CHECK(MoE<QuantFormatId::Exact>({}, {}, {&w, 1}, {}, {}) == DispatchStatus::Invalid);
    CHECK(IdentityEpilogue{}(1, 0, 0) == 1);
    LayerKind kind[]{LayerKind::RecurrentLinear, LayerKind::SparseFullAttn};
    LayerSpec layers[2]{};
    for (auto& l : layers) l.alignment = 64;
    ModelDescriptor m{};
    m.n_layers = 2;
    m.layer_kinds = kind;
    m.layers = layers;
    m.hidden_dim = 17;
    m.vocab_size = 31;
    m.S_slot = m.state_align = m.page_align = 64;
    m.page_bytes = 128;
    m.kv_bytes_per_token = 2;
    m.layout_fingerprint = 1;
    StateSection section{StateKind::RopeDelta, 0, 56, 8, 8};
    m.state = {&section, 1};
    CHECK(validate_descriptor(m));
    for (unsigned n : {0, 3, 5, 8}) {
        m.topology = static_cast<Topology>(n);
        CHECK(validate_descriptor(m) == (n == 3));
    }
    m.topology = Topology::Tp3BlockInt8;
    section.offset = 64;
    CHECK(!validate_descriptor(m));
    section.offset = 56;
    layers[1].page_offset = 3;
    CHECK(!validate_descriptor(m));
}

static void expert_placement() {
    uint8_t owners[288]{};
    for (uint32_t i = 0; i < 288; ++i) owners[i] = 1u << ((i / 2) % 2);
    Ep2DispatchPlan first{0, 288, 144, owners}, second{1, 288, 144, owners};
    CHECK(first.valid() && second.valid());
    for (uint32_t i = 0; i < first.total_experts; ++i)
        CHECK(first.owns(i) != second.owns(i));
    CHECK(first.owns(1) && second.owns(2) && !first.owns(288));
    Ep2CombineOp combine{second, {1, 2, 3, 64, 17, true}};
    CHECK(combine.dispatch.owns(287));
    CHECK(Tp2Selector{Tp2Mode::Bf16DirectP2P}.supports(combine.collective));

    CHECK(!Ep2DispatchPlan{2, 288, 144, owners}.valid());
    CHECK(!Ep2DispatchPlan{0, 288, 143, owners}.valid());
    CHECK(!Ep2DispatchPlan{0, 288, 144, {owners, 287}}.valid());
    owners[0] = 0;
    CHECK(!second.valid());
    owners[0] = 3;
    CHECK(!second.valid());
}

static void prefetch_stages() {
    constexpr TablePrefetchHint hints[]{{0, 0, 1, true, true}, {1, 1, 14, true, false}};
    TableDescriptor table{};
    CHECK(table.prefetch_hints.empty());
    table.prefetch_hints = hints;
    const auto& first = table.prefetch_hints[0];
    const auto& next = table.prefetch_hints[1];
    CHECK(first.stage_id == 0 && first.overlap_start_layer == 0 && first.ready_step_op_index == 1);
    CHECK(first.prefer_hugepage && first.mlock_resident);
    CHECK(next.stage_id == 1 && next.overlap_start_layer == 1 && next.ready_step_op_index == 14);
    CHECK(next.prefer_hugepage && !next.mlock_resident);
}

static void planning() {
    ArenaRequest r{};
    r.generation = 42;
    r.layout_fingerprint = 77;
    r.available = 82 * GiB;
    r.ceiling = 80 * GiB;
    r.n_active = 32;
    r.n_pm = r.n_transit = 1;
    r.S_slot = 112 * MiB + 608 * 1024;
    r.W = 65 * GiB + GiB / 2;
    r.G = (14 * GiB + 9) / 10;
    r.kv_bytes_per_token = 14208;
    r.page_bytes = 64 * r.kv_bytes_per_token;
    ArenaPlan p{};
    for (unsigned n : {0, 3, 5, 8}) {
        auto request = r;
        request.topology = static_cast<Topology>(n);
        CHECK(plan_arena(request, p) == (n == 3));
    }
    CHECK(plan_arena(r, p));
    CHECK(p.S.bytes == 34 * r.S_slot && p.shadows == 0 && !p.C.bytes);
    CHECK(p.usable_bytes == r.ceiling && p.init_peak == p.serve_peak);
    CHECK(p.max_pages == (80 * GiB - r.W - 34 * r.S_slot - r.G) / 909312);
    r.page_count = p.max_pages;
    CHECK(plan_arena(r, p) && p.residual < p.page_bytes);
    CHECK(p.G.offset + p.G.bytes + p.residual == p.usable_bytes);
    ++r.page_count;
    CHECK(!plan_arena(r, p));
    r.page_count = 0;
    r.n_verify_cap = 4;
    CHECK(!plan_arena(r, p));
    r.draft = DraftStrategy::ExternalMtp;
    r.S_slot += 7168;
    r.kv_bytes_per_token += 1184;
    r.page_bytes = 64 * r.kv_bytes_per_token;
    r.metadata_per_page = 33;
    r.input_bytes = 12160;
    r.output_bytes = 1024;
    r.penalty_vocab = 248320;
    r.decode = 1024;
    r.verify = 2047;
    r.concurrent_io = 1;
    CHECK(plan_arena(r, p));
    CHECK(p.shadows == 4 && p.S.bytes == 38 * r.S_slot && p.page_bytes == 985088);
    CHECK(p.T.bytes == 2304 && p.pinned_bytes == 2 * (12288 + 1024));
    CHECK(p.F.bytes == p.pinned_bytes + 34 * 4 * r.penalty_vocab);
    r.n_verify_cap = 99;
    CHECK(plan_arena(r, p) && p.shadows == 32 && p.S.bytes == 66 * r.S_slot);
    r.page_count = p.max_pages;
    CHECK(plan_arena(r, p));
    ++r.page_count;
    CHECK(!plan_arena(r, p));
    r.page_count = 2;
    r.available = 79 * GiB;
    r.repack = 9 * GiB;
    CHECK(plan_arena(r, p) && p.init_peak > p.serve_peak);
    CHECK(p.init_peak == p.W.bytes + p.F.bytes + r.repack + p.G.bytes);
    ArenaPlan ranks[]{p, p};
    ranks[1].max_pages = 2;
    uint64_t limit = 0;
    CHECK(group_page_limit(ranks, limit) && limit == 2);
    CHECK(!group_page_limit({}, limit));
    ArenaPlan group[8]{p, p, p};
    group[2].max_pages = 1;
    CHECK(group_page_limit({group, 3}, limit) && limit == 1);
    CHECK(!group_page_limit({group, 5}, limit));
    CHECK(!group_page_limit(group, limit));

    auto aligned = r;
    aligned.state_align = 512;
    aligned.page_align = 4096;
    aligned.S_slot += 1;
    aligned.page_bytes += 1;
    ArenaPlan padded{};
    CHECK(plan_arena(aligned, padded));
    CHECK(padded.base_alignment == 4096 && padded.P.offset % 4096 == 0);
    CHECK(padded.S.offset % 512 == 0 && padded.S_slot % 512 == 0);
    CHECK(padded.page_bytes % 4096 == 0 && padded.C.bytes == 0);
    CHECK(padded.F.offset + padded.F.bytes == padded.S.offset);
    CHECK(padded.S.offset + padded.S.bytes == padded.P.offset);
    StaticArena failed;
    CHECK(failed.query(r) && failed.initialize(r));
    CHECK(!failed.seal(p.init_peak + 1, p.serve_peak));
    CHECK(!failed.allocation_allowed() && !failed.seal(0, 0) && !failed.query(r));

    StaticArena arena;
    CHECK(!arena.initialize(r) && !arena.seal(0, 0));
    CHECK(arena.query(r) && !arena.allocation_allowed());
    auto changed = r;
    ++changed.generation;
    CHECK(!arena.initialize(changed));
    CHECK(arena.initialize(r) && arena.allocation_allowed());
    CHECK(arena.seal(p.init_peak, p.serve_peak) && !arena.allocation_allowed());
    CHECK(!arena.query(r) && !arena.initialize(r) && !arena.seal(0, 0));
    r.repack = 20 * GiB;
    CHECK(!plan_arena(r, p));
    r.repack = 0;
    r.n_transit = 0;
    CHECK(!plan_arena(r, p));
    r.n_transit = 1;
    r.page_count = UINT64_MAX;
    CHECK(!plan_arena(r, p));
    r.page_count = 0;
    r.draft = DraftStrategy::BlockTapDrafter;
    r.separate_draft_kv = 4 * GiB + 1;
    CHECK(!plan_arena(r, p));
    r.separate_draft_kv = 4 * GiB;
    CHECK(plan_arena(r, p) && p.P.bytes == 4 * GiB);
    r.available = p.serve_peak - 1;
    CHECK(!plan_arena(r, p));
}

static void host_and_bundle() {
    HostPlan h{};
    constexpr uint64_t table = 320001536ULL * (160 + 2);
    HostBudget b{304 * GiB - table, 158 * GiB - table, 158 * GiB, table, 0, 8 * GiB};
    CHECK(plan_host(b, h));
    CHECK(h.host_headroom == 296 * GiB - table && h.bundle_budget == b.shm_free);
    b = {304 * GiB, 158 * GiB, 158 * GiB, 0, table, 8 * GiB};
    CHECK(plan_host(b, h) && h.host_headroom == 296 * GiB - table);
    b.pending_cgroup = 40 * GiB;
    CHECK(plan_host(b, h) && h.bundle_budget == 118 * GiB);
    b.available = 50 * GiB;
    CHECK(plan_host(b, h) && h.bundle_budget == 0);
    b.pending_ram = UINT64_MAX;
    CHECK(!plan_host(b, h));
    BundleLayout l{{130, 1}, {67, 128}, {64, 256}};
    BundleExtent e{};
    BundleLayout triple{{130, 1, 32}, {67, 128, 64}, {64, 256, 64}};
    CHECK(bundle_extent(triple, 3, 65, 2, e));
    CHECK(e.rank_offsets[2] == 1024 && e.shm_bytes == 1280);
    for (unsigned n : {0, 5, 8}) CHECK(!bundle_extent(triple, n, 65, 2, e));
    CHECK(bundle_extent(l, 2, 65, 2, e));
    CHECK(e.alignment == 256 && e.rank_offsets[1] == 512 && e.shm_bytes == 1024);
    CHECK(validate_bundle_extent(l, 2, 65, 2, 256, 1024, 1280));
    CHECK(!validate_bundle_extent(l, 2, 65, 2, 64, 1024, 1280));
    CHECK(!validate_bundle_extent(l, 2, 65, 2, 256, 1024, 1279));
    CHECK(!validate_bundle_extent(l, 2, 65, 2, 0, 1023, 1280));
    CHECK(!validate_bundle_extent(l, 2, 65, 2, UINT64_MAX - 255, 1024, UINT64_MAX));
    CHECK(!bundle_extent(l, 1, 65, 2, e));
    CHECK(!bundle_extent(l, 2, 65, 1, e));
    CHECK(bundle_extent(l, 2, 0, 0, e) && e.shm_bytes == 512);
    l.bundle_page_bytes[1] = UINT64_MAX;
    CHECK(!bundle_extent(l, 2, 65, 2, e));
    l.bundle_align[1] = 32;
    CHECK(!bundle_extent(l, 2, 0, 0, e));
}
int main() {
    contracts();
    expert_placement();
    prefetch_stages();
    planning();
    host_and_bundle();
    std::puts("static_arena passed");
}
