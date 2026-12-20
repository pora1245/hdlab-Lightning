#include "static_arena.hpp"

#include <initializer_list>

namespace hdlab {
namespace {
bool valid_ranks(uint64_t count) { return count == 1 || count == 2 || count == 4; }

uint64_t peak(std::initializer_list<uint64_t> sizes) {
    uint64_t result = 0;
    for (auto size : sizes)
        if (size > result) result = size;
    return result;
}

bool append(uint64_t& cursor, uint64_t bytes, uint64_t alignment, Partition& section) {
    section.offset = cursor;
    return align_up(bytes, alignment, section.bytes) &&
           checked_add(cursor, section.bytes, cursor);
}

bool rank_plan(const ArenaRequest& r, uint64_t pages, ArenaPlan& p) {
    const auto a = r.arena_align;
    p.base_alignment = peak({a, r.state_align, r.page_align});
    p.usable_bytes = r.ceiling < r.available ? r.ceiling : r.available;
    p.leases = uint64_t{r.n_active} + r.n_pm + r.n_transit;
    p.shadows = r.n_verify_cap < r.n_active ? r.n_verify_cap : r.n_active;
    uint64_t fixed = 0, staging = 0, counters = 0, state = 0, pool = 0, extra = 0;
    if (!align_up(r.S_slot, peak({a, r.state_align}), p.S_slot) ||
        !align_up(r.page_bytes, peak({a, r.page_align}), p.page_bytes) ||
        !checked_mul(p.leases + p.shadows, p.S_slot, state) ||
        !checked_mul(pages, p.page_bytes, pool) ||
        !align_up(r.separate_draft_kv, a, extra) || !checked_add(pool, extra, pool) ||
        !align_up(r.input_bytes, a, staging) || !align_up(r.output_bytes, a, extra) ||
        !checked_add(staging, extra, staging) || !checked_mul(staging, 2, p.pinned_bytes) ||
        !checked_mul(p.leases, uint64_t{4} * r.penalty_vocab, counters) ||
        !align_up(counters, a, counters) || !checked_mul(pages, r.metadata_per_page, fixed) ||
        !align_up(fixed, a, fixed) || !checked_add(fixed, counters, fixed) ||
        !checked_add(fixed, p.pinned_bytes, fixed) || !checked_add(fixed, r.F, fixed))
        return false;

    uint64_t scratch = peak({r.prefill, r.decode, r.encode, r.propose, r.verify});
    if (!align_up(scratch, a, scratch) || !checked_add(scratch, r.concurrent_io, scratch))
        return false;
    uint64_t cursor = 0;
    if (!append(cursor, r.W, a, p.W) || !append(cursor, fixed, a, p.F) ||
        !append(cursor, r.C, a, p.C)) return false;
    // Charge inter-section padding to F, keeping C, S and P exact. S is
    // a multiple of state_align, so shifting its end to the next page
    // boundary preserves its start alignment for power-of-two strides.
    uint64_t begin = 0, end = 0;
    if (!align_up(cursor, r.state_align, begin) || !checked_add(begin, state, end) ||
        !align_up(end, r.page_align, end)) return false;
    const uint64_t pad = end - state - cursor;
    p.F.bytes += pad;
    p.C.offset += pad;
    cursor += pad;
    uint64_t init = cursor;
    if (!append(cursor, state, a, p.S) || !append(cursor, pool, a, p.P) ||
        !append(cursor, scratch, a, p.T) || !append(cursor, r.G, a, p.G) ||
        !align_up(r.repack, a, extra) || !checked_add(init, extra, init) ||
        !checked_add(init, p.G.bytes, init) || !align_up(r.warmup_extra, a, extra) ||
        !checked_add(cursor, extra, p.init_peak)) return false;
    p.serve_peak = cursor;
    p.init_peak = peak({init, p.init_peak});
    if (p.init_peak > p.usable_bytes) return false;
    p.residual = p.usable_bytes - cursor;
    return true;
}
} // namespace

bool validate_descriptor(const ModelDescriptor& m) {
    if (!m.n_layers || !m.hidden_dim || !m.vocab_size || !m.layout_fingerprint ||
        m.layer_kinds.size() != m.n_layers || m.layers.size() != m.n_layers ||
        m.moe_topk > m.moe_expert_count || !valid_ranks(uint32_t(m.topology)) ||
        !power_of_two(m.state_align) || !power_of_two(m.page_align) ||
        m.S_slot % m.state_align || !m.page_bytes || m.page_bytes % m.page_align ||
        m.kv_bytes_per_token > m.page_bytes / page_tokens ||
        (m.kv_format != KvFormat::QsaFp8 &&
         (m.kv_format != KvFormat::MlaFp8Split || !m.split.valid()))) return false;
    for (uint32_t i = 0; i < m.n_layers; ++i) {
        const auto& l = m.layers[i];
        if ((m.layer_kinds[i] != LayerKind::RecurrentLinear &&
             m.layer_kinds[i] != LayerKind::SparseFullAttn) ||
            !power_of_two(l.alignment) || l.alignment > m.page_align ||
            l.page_offset % l.alignment || !fits(l.page_offset, l.page_bytes, m.page_bytes))
            return false;
    }
    uint64_t end = 0;
    for (const auto& s : m.state) {
        if (!power_of_two(s.alignment) || s.alignment > m.state_align ||
            s.offset % s.alignment || s.offset < end || !s.bytes ||
            !fits(s.offset, s.bytes, m.S_slot)) return false;
        end = s.offset + s.bytes;
    }
    return true;
}

bool plan_arena(const ArenaRequest& r, ArenaPlan& out) {
    if (!r.n_transit || !valid_ranks(uint32_t(r.topology)) ||
        (r.topology == Topology::Tp1Local && r.C) || !power_of_two(r.arena_align) ||
        !power_of_two(r.state_align) || !power_of_two(r.page_align) ||
        !r.page_bytes || r.kv_bytes_per_token > r.page_bytes / page_tokens ||
        (r.draft == DraftStrategy::Off && (r.n_verify_cap || r.separate_draft_kv ||
                                          r.propose || r.verify)) ||
        (r.draft == DraftStrategy::BlockTapDrafter && r.separate_draft_kv > (4ULL << 30)) ||
        (r.draft != DraftStrategy::Off &&
         (!power_of_two(uint32_t(r.draft)) || uint32_t(r.draft) > 8))) return false;
    ArenaPlan plan{};
    if (!rank_plan(r, r.page_count, plan)) return false;
    // Include page-dependent F and alignment in the whole-page limit.
    uint64_t lo = r.page_count, hi = plan.usable_bytes / plan.page_bytes;
    while (lo < hi) {
        const uint64_t mid = hi - (hi - lo) / 2;
        ArenaPlan probe{};
        if (rank_plan(r, mid, probe)) lo = mid;
        else hi = mid - 1;
    }
    plan.max_pages = lo;
    out = plan;
    return true;
}

bool group_page_limit(std::span<const ArenaPlan> ranks, uint64_t& pages) {
    if (!valid_ranks(ranks.size())) return false;
    pages = UINT64_MAX;
    for (const auto& rank : ranks)
        if (rank.max_pages < pages) pages = rank.max_pages;
    return true;
}

bool StaticArena::query(const ArenaRequest& r) {
    if ((state_ != State::Empty && state_ != State::Planned) || !plan_arena(r, plan_))
        return false;
    request_ = r;
    state_ = State::Planned;
    return true;
}
bool StaticArena::initialize(const ArenaRequest& selected) {
    ArenaPlan check{};
    if (state_ != State::Planned || request_ != selected ||
        !plan_arena(selected, check) || check != plan_) return false;
    state_ = State::Initialized;
    return true;
}
bool StaticArena::seal(uint64_t measured_init, uint64_t measured_serve) {
    if (state_ != State::Initialized) return false;
    if (measured_init > plan_.init_peak || measured_serve > plan_.serve_peak) {
        state_ = State::Failed;
        return false;
    }
    state_ = State::Sealed;
    return true;
}

bool plan_host(const HostBudget& b, HostPlan& out) {
    for (uint64_t v : {b.available, b.shm_free, b.cgroup_headroom, b.pinned_tables,
                       b.cache_tables, b.os_margin, b.unaccounted_pinned,
                       b.pending_ram, b.pending_shm, b.pending_cgroup})
        if (v > INT64_MAX) return false;
    const auto tables = b.pinned_tables + b.cache_tables;
    if (tables > INT64_MAX) return false;
    auto subtract = [](int64_t x, int64_t y) { return x > y ? x - y : 0; };
    int64_t ram = b.available; // Already excludes populated pinned tables.
    for (auto v : {b.cache_tables, b.os_margin, b.unaccounted_pinned, b.pending_ram})
        ram = subtract(ram, v);
    auto budget = ram;
    for (auto cap : {subtract(b.shm_free, b.pending_shm),
                     subtract(b.cgroup_headroom, b.pending_cgroup)})
        if (cap < budget) budget = cap;
    out = {tables, uint64_t(ram), uint64_t(budget)};
    return true;
}

bool bundle_extent(const BundleLayout& b, uint32_t ranks, uint64_t anchor_pos,
                   uint64_t page_count, BundleExtent& out) {
    if (!valid_ranks(ranks) || page_count != ceil_div(anchor_pos, page_tokens) ||
        page_count > UINT32_MAX) return false;
    BundleExtent e{};
    for (unsigned i = 0; i < 4; ++i) {
        const auto a = b.bundle_align[i];
        if (i >= ranks) {
            if (a || b.bundle_state_bytes[i] || b.bundle_page_bytes[i]) return false;
        } else {
            if (!power_of_two(a) || a < 64 || !b.bundle_page_bytes[i] ||
                (!i && !b.bundle_state_bytes[i])) return false;
            e.alignment = peak({e.alignment, a});
        }
    }
    for (unsigned i = 0; i < ranks; ++i) {
        e.rank_offsets[i] = e.shm_bytes;
        uint64_t bytes = 0;
        if (!checked_mul(page_count, b.bundle_page_bytes[i], bytes) ||
            !checked_add(bytes, b.bundle_state_bytes[i], bytes) ||
            !align_up(bytes, e.alignment, e.rank_bytes[i]) ||
            !checked_add(e.shm_bytes, e.rank_bytes[i], e.shm_bytes)) return false;
    }
    out = e;
    return true;
}
bool validate_bundle_extent(const BundleLayout& b, uint32_t ranks, uint64_t pos,
                            uint64_t pages, uint64_t offset, uint64_t bytes, uint64_t fd) {
    BundleExtent e{};
    return bundle_extent(b, ranks, pos, pages, e) && offset % e.alignment == 0 &&
           bytes == e.shm_bytes && fits(offset, bytes, fd);
}

} // namespace hdlab
