// CPU-only regression for the arena strides, cache indexing and scalar codec.
#include "abi/abi_shim.hpp"
#include "models/muse_glimmer15/glimmer15_dflash2.hpp"
#include <bit>
#include <array>
#include <cstdio>
#include <random>

using namespace hdlab;
using namespace hdlab::glimmer15;

namespace {
using Vec = std::array<float, 128>;

void check(bool ok) {
    if (!ok) std::abort();
}

template<class Page>
void prefixes(KvFormat format, uint32_t cap, unsigned heads) {
    const auto stride = cap * heads * kv_row_bytes(format);
    for (uint64_t anchor = 0; anchor <= 2ull * cap; ++anchor) {
        const auto active = active_ring_tokens<Page>(format, anchor, cap);
        const auto live = std::min<uint64_t>(cap, anchor);
        check(active >= live && active <= cap);
        if (format == KvFormat::Bf16) check(active == live);
        else check(active % Page::slots == 0 && active - live < Page::slots);
        const auto bytes = active * heads * kv_row_bytes(format);
        check(bytes <= stride && (anchor < cap || bytes == stride));
        if (live && format != KvFormat::Bf16) {
            const auto last = ring_address<Page>(1, uint32_t(live - 1), cap, heads - 1, heads, stride / 2);
            check(last.offset * 2 + sizeof(Page) == stride + bytes);
        }
    }
}

void accounting() {
    ModelConfig target;
    target.num_sliding_layers = 39;
    target.num_global_layers = 13;
    target.num_key_value_heads = 2;
    target.sliding_window = 2048;
    target.head_dim = 128;
    DFlash2Config draft;
    draft.num_hidden_layers = 5;
    draft.num_key_value_heads = 8;
    draft.head_dim = 128;
    check(target.kv_format == KvFormat::RhtInt8Kv && draft.kv_format == target.kv_format);
    for (bool bf16 : {false, true}) {
        draft.kv_format = target.kv_format = bf16 ? KvFormat::Bf16 : KvFormat::RhtInt8Kv;
        check(target.swa_ring_bytes_per_slot(512) == (bf16 ? 102196224 : 52715520));
        check(target.swa_ring_bytes_per_slot(1024) == (bf16 ? 122643456 : 63258624));
        check(target.global_page_bytes() == (bf16 ? 851968 : 439296));
        prefixes<TargetPage>(target.kv_format, target.ring_capacity(1024), target.num_key_value_heads);
        prefixes<DraftPage>(draft.kv_format, draft.ring_capacity(0), draft.num_key_value_heads);
        check(draft.ring_capacity(0) == 2064);
        check(draft.kv_ring_bytes_per_slot(draft.ring_capacity(0)) == (bf16 ? 42270720 : 21795840));
    }
}

float bf(float x) { return quant::from_bf16(quant::to_bf16(x)); }

// Match the device's separate rotate/store_rotated calls against Planes::store.
template<class Page>
void store(Page& page, unsigned row, Vec x) {
    check(page.store(row, x.data()));
    quant::rht_kv::rotate<128>(x.data());
    int8_t codes[128];
    float scale;
    check(quant::rht_kv::quantize<128>(x.data(), codes, scale));
    check(quant::bits(scale) == quant::bits(page.scale[row]));
    check(std::equal(codes, codes + 128, page.data[row]));
}

struct Sum {
    Vec acc{};
    float mass{}, maximum{-1e30f};
    void add(const Vec& q, const Vec& k, const Vec& v) {
        float dot = 0;
        for (unsigned i = 0; i < 128; ++i) dot = std::fma(q[i], k[i], dot);
        dot /= std::sqrt(128.f);
        const float next = std::max(maximum, dot);
        const float alpha = std::exp(maximum - next), w = std::exp(dot - next);
        for (unsigned i = 0; i < 128; ++i) acc[i] = std::fma(w, v[i], acc[i] * alpha);
        mass = mass * alpha + w;
        maximum = next;
    }
};

template<class Page>
void attention(const char* name, bool global) {
    constexpr bool draft = Page::slots == 16;
    constexpr unsigned slots = 64, heads = draft ? 8 : 2, cap = 192, pages = cap / Page::slots;
    constexpr unsigned slab = pages * heads, units = sizeof(Page) / 2;
    // Target rings are slot-major. The drafter stores all K slots before V.
    const unsigned stride = global ? 2 * heads : (draft ? slab : 2 * slab);
    const unsigned v_offset = global ? heads : (draft ? slots * slab : slab);
    std::vector<Page> cache(2 * slots * slab);
    std::array<int32_t, slots * pages> tables;
    for (unsigned i = 0; i < tables.size(); ++i) tables[i] = int32_t(tables.size() - 1 - i);
    auto address = [&](unsigned slot, unsigned pos) {
        const unsigned h = slot % heads;
        if constexpr (draft) return ring_address<Page>(slot, pos, cap, h, heads, stride * units);
        return target_address(slot, pos, h, heads, global ? pages : cap, stride * units,
                              global ? tables.data() : nullptr);
    };

    std::mt19937 rng(1502);
    std::normal_distribution<float> normal;
    auto random_vec = [&] {
        Vec x;
        for (float& v : x) v = bf(normal(rng));
        return x;
    };
    const unsigned end = global ? cap - 5 : 2 * cap + 37;
    std::vector<Vec> keys(slots * cap), values(slots * cap);
    for (unsigned t = 0; t < end; ++t) {
        for (unsigned s = 0; s < slots; ++s) {
            const auto [off, row] = address(s, t);
            const unsigned idx = s * cap + t % cap;
            check(row == t % Page::slots && off % units == 0);
            const unsigned page = global ? tables[s * pages + t / 64] * stride
                                         : s * stride + (t % cap) / Page::slots * heads;
            check(off / units == page + s % heads);
            store(cache.at(off / units), row, keys[idx] = random_vec());
            store(cache.at(off / units + v_offset), row, values[idx] = random_vec());
        }
    }

    double min_cos = 1, max_err = 0;
    for (unsigned s = 0; s < slots; ++s) {
        const Vec q = random_vec();
        Vec rq = q;
        quant::rht_kv::rotate<128>(rq.data());
        Sum ref, rotated;
        for (unsigned t = global ? 0 : end - 157; t < end; ++t) {
            if (!draft && t >= end - 16 && !(0xa935u & (1u << (t - (end - 16))))) continue;
            const auto [off, row] = address(s, t);
            Vec k, v;
            check(cache.at(off / units).load_rotated(row, k.data()));
            check(cache.at(off / units + v_offset).load_rotated(row, v.data()));
            const unsigned idx = s * cap + t % cap;
            ref.add(q, keys[idx], values[idx]);
            rotated.add(rq, k, v);
        }
        if constexpr (draft) {
            // All 16 fresh query-block rows are visible in both directions.
            for (unsigned b = 0; b < 16; ++b) {
                Vec k = random_vec(), v = random_vec();
                ref.add(q, k, v);
                quant::rht_kv::rotate<128>(k.data());
                quant::rht_kv::rotate<128>(v.data());
                rotated.add(rq, k, v);
            }
        }
        for (float& x : rotated.acc) x /= rotated.mass;
        quant::rht_kv::inverse<128>(rotated.acc.data());
        double xy = 0, xx = 0, yy = 0;
        for (unsigned i = 0; i < 128; ++i) {
            const double x = bf(ref.acc[i] / ref.mass), y = bf(rotated.acc[i]);
            xy += x * y;
            xx += x * x;
            yy += y * y;
            max_err = std::max(max_err, std::abs(x - y));
        }
        const double cos = xy / std::sqrt(xx * yy);
        check(cos >= 0.999);
        min_cos = std::min(min_cos, cos);
    }
    std::printf("%s min_cos=%.9f max_err=%.9f\n", name, min_cos, max_err);
}
} // namespace


struct HostVerifyRow {
    uint32_t base;
    uint32_t word;
    uint32_t kv_pos;
};

// Mirror of rht_verify_tc_kernel grouping, tile selection and physical-KV tree mask predicates.
unsigned tc_verify_splits_for_pos(unsigned pos, unsigned window, unsigned limit) {
    const unsigned end = pos + 1u;
    const unsigned start = window && end > window ? end - window : 0u;
    const unsigned length = end - start;
    return std::min(limit, 1u + (length - 1u) / 32u);
}

bool tc_verify_compatible_rows(const uint32_t* positions, const uint32_t* slots,
                               const HostVerifyRow* verify, unsigned window,
                               unsigned r0, unsigned r1, unsigned limit) {
    return positions[r0] != UINT32_MAX && positions[r1] != UINT32_MAX &&
           slots[r0] == slots[r1] && verify[r0].base == verify[r1].base &&
           tc_verify_splits_for_pos(positions[r0], window, limit) ==
               tc_verify_splits_for_pos(positions[r1], window, limit);
}

template<unsigned TileRows>
unsigned tc_verify_group_rows(const uint32_t* positions, const uint32_t* slots,
                              const HostVerifyRow* verify, unsigned window,
                              unsigned first, unsigned rows, unsigned limit) {
    unsigned run_start = first;
    while (run_start &&
           tc_verify_compatible_rows(positions, slots, verify, window, run_start - 1u, run_start, limit))
        --run_start;
    if ((first - run_start) % TileRows) return 0u;
    unsigned count = 1u;
    while (count < TileRows && first + count < rows &&
           tc_verify_compatible_rows(positions, slots, verify, window, first, first + count, limit))
        ++count;
    return count;
}

bool tc_verify_token_valid(unsigned t, unsigned root, unsigned my_start,
                           unsigned my_end, unsigned my_kv_end, unsigned my_word) {
    if (t < root) return t >= my_start && t < my_end;
    const unsigned rel = t - root;
    if (t >= my_kv_end || rel >= 32u || !(my_word & (1u << rel))) return false;
    return my_start <= root ||
           root + unsigned(std::popcount(my_word & ((1u << rel) - 1u))) >= my_start;
}

constexpr uint32_t verify_tc_tile_rows(uint32_t rows, bool tile16_ready) {
    if (rows > 8u && tile16_ready) return 16u;
    if (rows > 4u) return 8u;
    return 4u;
}


template<unsigned TileRows>
void verify_tc_partition_and_attention(const std::vector<uint32_t>& positions,
                                       const std::vector<uint32_t>& slots,
                                       const std::vector<HostVerifyRow>& verify,
                                       unsigned window, unsigned limit,
                                       unsigned expected_leaders = UINT32_MAX,
                                       bool check_sparse_split1_empty = false) {
    const unsigned rows = unsigned(positions.size());
    std::vector<unsigned> covered(rows, 0u);
    unsigned leaders = 0u;

    // Build deterministic KV cache per slot for exact Split-K attention parity.
    constexpr unsigned max_slots = 4u, cap = 576u;
    std::mt19937 rng(202604 + TileRows * 17 + window);
    std::normal_distribution<float> normal;
    auto rand_vec = [&] {
        Vec v;
        for (float& x : v) x = bf(normal(rng));
        return v;
    };
    unsigned max_pos_seen = 0u;
    for (unsigned r = 0; r < rows; ++r) {
        if (positions[r] == UINT32_MAX) continue;
        max_pos_seen = std::max(max_pos_seen, std::max(positions[r], verify[r].kv_pos));
    }
    const unsigned kv_len = window ? cap : (max_pos_seen + 32u);
    std::vector<Vec> K(max_slots * kv_len), V(max_slots * kv_len), Q(rows);
    for (auto& v : K) v = rand_vec();
    for (auto& v : V) v = rand_vec();
    for (auto& v : Q) v = rand_vec();

    auto kv_idx = [&](unsigned slot, unsigned phys) {
        return size_t(slot) * kv_len + (window ? (phys % cap) : phys);
    };

    // Simulate rht_verify_tc_kernel<TileRows> + merge_rht_kernel split-by-split.
    struct Partial {
        Vec acc{};
        float mass = 0.f;
        float max_logit = -1e30f;
        bool written = false;
    };
    std::vector<Partial> partials(size_t(rows) * limit);

    for (unsigned first = 0; first < rows; ++first) {
        if (positions[first] == UINT32_MAX) continue;
        const unsigned count = tc_verify_group_rows<TileRows>(
            positions.data(), slots.data(), verify.data(), window, first, rows, limit);
        if (!count) continue;
        ++leaders;
        check(count >= 1u && count <= TileRows && first + count <= rows);
        const unsigned live_splits = tc_verify_splits_for_pos(positions[first], window, limit);
        const unsigned ref_slot = slots[first];
        const unsigned root = positions[verify[first].base];
        unsigned mins = UINT32_MAX, max_kv_e = 0u;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned r = first + i;
            ++covered[r];
            check(positions[r] != UINT32_MAX && slots[r] == ref_slot && verify[r].base == verify[first].base);
            check(tc_verify_splits_for_pos(positions[r], window, limit) == live_splits);
            const unsigned end = positions[r] + 1u;
            const unsigned kv_end = verify[r].kv_pos + 1u;
            mins = std::min(mins, window && end > window ? end - window : 0u);
            max_kv_e = std::max(max_kv_e, std::max(end, kv_end));
        }
        const unsigned kv_start_all = (mins / 16u) * 16u;
        const KvSpans spans(kv_start_all, window ? cap : kv_len, window ? nullptr : reinterpret_cast<const int32_t*>(1));
        for (unsigned z = 0; z < live_splits; ++z) {
            for (unsigned w = 0; w < count; ++w) {
                const unsigned r = first + w;
                const unsigned my_pos = positions[r];
                const unsigned my_end = my_pos + 1u;
                const unsigned my_start = window && my_end > window ? my_end - window : 0u;
                const unsigned my_kv_end = std::max(my_end, verify[r].kv_pos + 1u);
                const unsigned my_word = verify[r].word;
                Sum s;
                for (unsigned kv_base = kv_start_all + z * 16u; kv_base < max_kv_e; kv_base += 16u * live_splits) {
                    if (!(kv_base < my_kv_end && kv_base + 16u > my_start)) continue;
                    for (unsigned off = 0; off < 16u; ++off) {
                        const unsigned t = kv_base + off;
                        if (t >= max_kv_e) continue;
                        if (!tc_verify_token_valid(t, root, my_start, my_end, my_kv_end, my_word)) continue;
                        const unsigned phys = spans.physical(t);
                        if (window) check(phys == t % cap);
                        else check(phys == t);
                        s.add(Q[r], K[kv_idx(ref_slot, phys)], V[kv_idx(ref_slot, phys)]);
                    }
                }
                auto& part = partials[size_t(r) * limit + z];
                check(!part.written);
                part = {s.acc, s.mass, s.maximum, true};
            }
        }
    }

    if (expected_leaders != UINT32_MAX) check(leaders == expected_leaders);
    if (check_sparse_split1_empty) {
        const auto& empty = partials[size_t(1) * limit + 1u];
        check(empty.written && empty.mass == 0.f && empty.max_logit == -1e30f);
        for (float v : empty.acc) check(v == 0.f);
    }

    // Verify exact coverage and numerical parity against single-row ground truth.
    for (unsigned r = 0; r < rows; ++r) {
        if (positions[r] == UINT32_MAX) {
            check(covered[r] == 0u);
            continue;
        }
        check(covered[r] == 1u);
        const unsigned live_splits = tc_verify_splits_for_pos(positions[r], window, limit);
        Vec merged{};
        float mass = 0.f, m = -1e30f;
        for (unsigned z = 0; z < live_splits; ++z) {
            const auto& part = partials[size_t(r) * limit + z];
            check(part.written);
            const float next = std::max(m, part.max_logit);
            const float alpha = std::exp(m - next), p = std::exp(part.max_logit - next);
            mass = mass * alpha + p * part.mass;
            for (unsigned d = 0; d < 128u; ++d) merged[d] = std::fma(p, part.acc[d], merged[d] * alpha);
            m = next;
        }
        for (float& x : merged) x /= mass;

        // Ground truth: committed prefix + exact set bits of verify[r].word (arbitrary tree!).
        const unsigned root = positions[verify[r].base];
        const unsigned my_end = positions[r] + 1u;
        const unsigned my_start = window && my_end > window ? my_end - window : 0u;
        const unsigned my_kv_end = std::max(my_end, verify[r].kv_pos + 1u);
        Sum ref;
        for (unsigned t = my_start; t < std::min(root, my_end); ++t)
            ref.add(Q[r], K[kv_idx(slots[r], window ? (t % cap) : t)], V[kv_idx(slots[r], window ? (t % cap) : t)]);
        unsigned depth = 0u;
        for (unsigned b = 0; b < 32u; ++b) {
            if (!(verify[r].word & (1u << b))) continue;
            const unsigned t = root + b;
            if (t >= my_kv_end) continue;
            const unsigned logical = root + depth;
            ++depth;
            if (logical >= my_start)
                ref.add(Q[r], K[kv_idx(slots[r], window ? (t % cap) : t)], V[kv_idx(slots[r], window ? (t % cap) : t)]);
        }
        double err2 = 0.0, ref2 = 0.0;
        for (unsigned d = 0; d < 128u; ++d) {
            const double x = ref.acc[d] / ref.mass, y = merged[d];
            err2 += (x - y) * (x - y);
            ref2 += x * x;
        }
        const double rel_l2 = std::sqrt(err2) / (ref2 > 1e-12 ? std::sqrt(ref2) : 1.0);
        check(rel_l2 < 1e-5);
    }
}

void verify_tc_tiling() {
    // 1) Tile dispatch selection across bucket sizes and init readiness.
    for (uint32_t r = 1; r <= 224; ++r) {
        check(verify_tc_tile_rows(r, true) == (r > 8u ? 16u : r > 4u ? 8u : 4u));
        check(verify_tc_tile_rows(r, false) == (r > 4u ? 8u : 4u));
    }

    // 2) Arbitrary per-slot linear row counts 1..20 (including partial last tile for 16-row).
    for (unsigned rows = 1; rows <= 20; ++rows) {
        std::vector<uint32_t> pos(rows), slots(rows, 0u);
        std::vector<HostVerifyRow> vr(rows);
        for (unsigned i = 0; i < rows; ++i) {
            pos[i] = 512u + i;
            vr[i] = {0u, (2u << i) - 1u, 512u + i};
        }
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 0u, 16u, (rows + 15u) / 16u);
        verify_tc_partition_and_attention<8u>(pos, slots, vr, 0u, 16u, (rows + 7u) / 8u);
        verify_tc_partition_and_attention<4u>(pos, slots, vr, 0u, 16u, (rows + 3u) / 4u);
    }

    // 3) 16-row DFlash-2 4-branch tree (4 branches x 4 tokens, gaps 0,3,7,11) -> ONE single 16-row CTA!
    {
        constexpr unsigned rows = 16u, root = 1000u;
        std::vector<uint32_t> pos(rows), slots(rows, 1u);
        std::vector<HostVerifyRow> vr(rows);
        pos[0] = root; vr[0] = {0u, 1u, root};
        for (unsigned j = 1; j < 4; ++j) {
            pos[j] = root + j;
            vr[j] = {0u, vr[j - 1].word | (1u << j), root + j};
        }
        for (unsigned b = 1; b < 4; ++b) {
            for (unsigned d = 0; d < 4; ++d) {
                const unsigned j = b * 4u + d;
                const unsigned parent = d == 0 ? 0u : j - 1u;
                pos[j] = pos[parent] + 1u;
                vr[j] = {0u, vr[parent].word | (1u << j), root + j};
            }
        }
        // Global (0) and SWA wraparound (window=512, root=1000 > ring 576) and tiny window (window=8 < 32).
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 0u, 16u, 1u);
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 512u, 16u, 1u);
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 8u, 16u, 1u);
    }

    // 4) Arbitrary 3-level general tree (branching off non-root nodes, Track E style) -> ONE single 16-row CTA!
    {
        constexpr unsigned rows = 16u, root = 1150u;
        const unsigned parents[16] = {0, 0, 1, 2, 1, 4, 4, 2, 7, 0, 9, 9, 10, 11, 5, 14};
        std::vector<uint32_t> pos(rows), slots(rows, 2u);
        std::vector<HostVerifyRow> vr(rows);
        pos[0] = root; vr[0] = {0u, 1u, root};
        for (unsigned j = 1; j < rows; ++j) {
            const unsigned p = parents[j];
            pos[j] = pos[p] + 1u;
            vr[j] = {0u, vr[p].word | (1u << j), root + j};
        }
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 0u, 16u, 1u);
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 512u, 16u, 1u);
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 4u, 16u, 1u);
    }

    // 5) Multi-slot (C=3) mixed-depth batch + padding gaps + split-boundary crossings!
    {
        constexpr unsigned rows = 24u;
        std::vector<uint32_t> pos(rows, UINT32_MAX), slots(rows, UINT32_MAX);
        std::vector<HostVerifyRow> vr(rows, {UINT32_MAX, 0u, UINT32_MAX});
        auto add_chain = [&](unsigned first, unsigned cnt, unsigned slot_id, unsigned start) {
            for (unsigned i = 0; i < cnt; ++i) {
                pos[first + i] = start + i;
                slots[first + i] = slot_id;
                vr[first + i] = {first, (2u << i) - 1u, start + i};
            }
        };
        add_chain(0u, 6u, 2u, 30u);    // crosses split boundary 31->32 (2 groups: 2 + 4)
        add_chain(6u, 7u, 0u, 600u);   // 1 group of 7
        add_chain(13u, 8u, 1u, 62u);   // crosses split boundary 63->64 (2 groups: 2 + 6)
        // rows 21..23 remain UINT32_MAX padding
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 0u, 16u, 5u);
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 512u, 16u, 5u);
    }

    // 6) Sparse branch empty-split test (matches test_glimmer15_phase1_gpu.cu).
    {
        std::vector<uint32_t> pos = {1u, 32u};
        std::vector<uint32_t> slots = {0u, 0u};
        std::vector<HostVerifyRow> vr = {{0u, 1u, 1u}, {0u, 0x80000001u, 32u}};
        verify_tc_partition_and_attention<16u>(pos, slots, vr, 0u, 16u, 2u, true);
    }
    std::printf("verify_tc 4/8/16-row partition + tree + Split-K parity passed\n");
}

void vram_ram_state_layout() {
    const uint64_t page_bytes = 439296;
    const uint64_t packed = 256 + 63258624 + 21795840;
    const uint64_t stride = (packed + 4095) & ~4095ull;
    const uint64_t extent = stride * 4;
    // Page-aligned 2-tier save (0 VRAM pages) and restore (full shared pages).
    auto save = abi::record<OffloadC>();
    save.direction = 2;
    save.anchor_pos = 128;
    save.shm_offset = stride;
    save.shm_bytes = packed;
    save.page_count = 0;
    save.pages = nullptr;
    abi::VramLayout vs(save, page_bytes);
    check(!vs.tail && vs.full == 2 && vs.state_start == 0);
    check(vs.valid_ram_state(save, packed, 256, extent));
    check(!vs.valid_ram_state(save, packed, 256, stride + packed - 1));
    check(!vs.valid(save, packed));
    PageRefC shared[2] = {abi::record<PageRefC>(), abi::record<PageRefC>()};
    shared[0].id = 17;
    shared[1].id = 42;
    auto restore = save;
    restore.direction = 3;
    restore.page_count = 2;
    restore.pages = shared;
    abi::VramLayout vr(restore, page_bytes);
    check(!vr.tail && vr.full == 2 && vr.state_start == 2);
    check(vr.valid_ram_state(restore, packed, 256, extent));
    const int32_t table[2] = {17, 42};
    check(vs.kv_digest(save, [&](size_t i) { return table[i]; }) ==
          vr.kv_digest(restore, [&](size_t) { return -1; }));
    // Partial-tail 2-tier save (2 pages: [src_tail, saved_tail]) and restore (full + 2).
    PageRefC save_tail[2] = {abi::record<PageRefC>(), abi::record<PageRefC>()};
    save_tail[0].id = 99;
    save_tail[1].id = 105;
    save.anchor_pos = 145;
    save.page_count = 2;
    save.pages = save_tail;
    abi::VramLayout vst(save, page_bytes);
    check(vst.tail && vst.full == 2 && vst.k == 3 && vst.state_start == 2);
    check(vst.valid_ram_state(save, packed, 256, extent));
    PageRefC rest_tail[4] = {shared[0], shared[1], abi::record<PageRefC>(), save_tail[1]};
    rest_tail[2].id = 200;
    restore.anchor_pos = 145;
    restore.page_count = 4;
    restore.pages = rest_tail;
    abi::VramLayout vrt(restore, page_bytes);
    check(vrt.tail && vrt.state_start == 4);
    check(vrt.valid_ram_state(restore, packed, 256, extent));
    check(vst.kv_digest(save, [&](size_t i) { return table[i]; }) ==
          vrt.kv_digest(restore, [&](size_t) { return -1; }));
}

int main() {
    accounting();
    vram_ram_state_layout();
    attention<TargetPage>("SWA", false);
    attention<TargetPage>("global", true);
    attention<DraftPage>("DFlash-2", false);
    verify_tc_tiling();
}
