#include "dsv41_attn_plan.hpp"
#include "dsv41_kv_batch.hpp"
#include "dsv41_ram_kv.hpp"
#include "dsv41_snapshot.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

using namespace hdlab::dsv41;

namespace {
constexpr uint64_t GiB = 1ull << 30;

void test_planning() {
    static_assert(index_rows_per_chunk(1 << 20) < 32);
    static_assert(index_rows_per_chunk(1024) >= 32);
    constexpr int width = 1 << 20;
    constexpr size_t row_bytes = 4ull * (width + width/8 + 2);
    static_assert(row_bytes * index_rows_per_chunk(width) <= logits_cap);
    static_assert(row_bytes * (index_rows_per_chunk(width) + 1) > logits_cap);
    // Synthetic per-rank budgets, with attention counted separately.
    using Planner = AttnReplicationPlanner;
    auto fitq = Planner::decide(2, 80 * GiB, 58 * GiB, 4 * GiB, 6 * GiB, 12 * GiB);
    assert(fitq.fits && fitq.replicated && fitq.hot_kv_multiplier == 2 && fitq.kv_bytes_per_rank == 6 * GiB);
    auto mx = Planner::decide(4, 80 * GiB, 49 * GiB, 5 * GiB, 8 * GiB, 16 * GiB);
    assert(mx.fits && mx.replicated && mx.hot_kv_multiplier == 4 && mx.kv_bytes_per_rank == 10 * GiB);
    auto tight = Planner::decide(4, 24 * GiB, 15 * GiB, 2 * GiB, 3 * GiB, 16 * GiB);
    assert(tight.fits && !tight.replicated && tight.attention_bytes_per_rank == 4 * GiB);
    assert(tight.hot_kv_multiplier == 1 && tight.kv_bytes_per_rank == 3 * GiB);
    assert(!Planner::decide(4, 24 * GiB, 15 * GiB, 2 * GiB, 3 * GiB, 16 * GiB + 1).fits);
    assert(!Planner::decide(2, UINT64_MAX, UINT64_MAX, 1, 1, 2).fits);
    assert(!Planner::decide(2, 80 * GiB, 0, 0, 0, 12 * GiB, AttnPolicy::TpOnly).replicated);

    using Scheduler = DynamicAttnScheduler;
    int sms[] = {96, 94, 78, 76};
    auto verify_tp = [](const AttnStepPlan& plan, int slots) {
        assert(plan.mode == AttnStepMode::TpAttention && plan.attention_allreduces_per_layer == 1);
        int first = 0;
        for (int i = 0; i < 4; ++i) {
            auto rank = plan.ranks[i];
            assert(rank.head_begin == first && rank.head_count > 0 && rank.head_count % 8 == 0);
            assert(!rank.slot_begin && rank.slot_count == slots);
            first += rank.head_count;
        }
        assert(first == 64);
    };
    verify_tp(Scheduler::plan_step(1, sms, 4, true), 1);
    const auto forced = Scheduler::plan_step(1, sms, 4, true, AttnPolicy::DpOnly);
    assert(forced.mode == AttnStepMode::DpAttention);
    int owned = 0;
    for (int rank = 0; rank < 4; ++rank) owned += forced.ranks[rank].slot_count;
    assert(owned == 1);
    verify_tp(Scheduler::plan_step(32, sms, 4, true, AttnPolicy::Auto, 17), 32);
    verify_tp(Scheduler::plan_step(32, sms, 4, false), 32);
    verify_tp(Scheduler::plan_step(32, sms, 4, true, AttnPolicy::TpOnly), 32);
    int skewed[] = {120, 40, 40, 40};
    auto uneven = Scheduler::plan_step(1, skewed, 4, true);
    verify_tp(uneven, 1);
    assert(uneven.ranks[0].head_count == 32);
    int extreme[] = {100, 1, 1, 1};
    verify_tp(Scheduler::plan_step(1, extreme, 4, true), 1);
    verify_tp(Scheduler::plan_step(2, sms, 4, true), 2);
    auto pair = Scheduler::plan_step(2, sms, 4, true, AttnPolicy::DpOnly);
    assert(pair.mode == AttnStepMode::DpAttention && pair.ranks[0].slot_count == 1 &&
           pair.ranks[1].slot_count == 1 && !pair.ranks[2].slot_count && !pair.ranks[3].slot_count);
    int alt[] = {128, 126, 110, 108};
    for (auto workers : {sms, alt}) {
        auto dp = Scheduler::plan_step(32, std::span(workers, 4), 4, true);
        assert(dp.mode == AttnStepMode::DpAttention && dp.attention_allreduces_per_layer == 0);
        int first = 0;
        for (int i = 0; i < 4; ++i) {
            auto rank = dp.ranks[i];
            assert(!rank.head_begin && rank.head_count == 64 && rank.slot_begin == first);
            assert(rank.slot_count == (i < 2 ? 9 : 7));
            first += rank.slot_count;
        }
        assert(first == 32);
    }
    puts("TP2 FITQ, TP4 MXFP4, 24 GiB fallback, TP priority and DP [9,9,7,7] passed");
}

void test_offsets() {
    constexpr int high = max_physical_pages - 1;
    static_assert(page_byte_offset(high, 64, 384) > 4 * GiB);
    static_assert(page_byte_offset(high, 64, 584) > 4 * GiB);
    static_assert(page_byte_offset(1048575, 64, 68) == 4563398400LL);
    alignas(16) uint8_t dummy[16]{};
    int table[max_logical_pages]{};
    table[max_logical_pages - 1] = high;
    Pages pages{dummy, table, 64, max_physical_pages};
    Compressor c{1, max_position - 1, nullptr, nullptr};
    auto s = make_comp_slot(31, 0, 1, c, pages, pages, CompAction::Commit, table, nullptr, max_logical_pages);
    assert(s.valid(c, 1, 1));
    int row = comp_detail::physical(s, max_position - 1);
    assert(row == high * 64 + 63);
    assert(page_byte_offset(row / 64, 64, 384) == int64_t(row - 63) * 384);
    puts("64-bit page offsets above 4 GiB passed");
}

struct HostDma {
    std::span<uint8_t> ring;
    size_t transfers{};
    bool fail{};
    static bool copy(void* context, RamKvWarehouse::Direction direction,
                     void* dst, const void* src, size_t bytes) {
        auto& dma = *static_cast<HostDma*>(context);
        const void* bank = direction == RamKvWarehouse::Direction::D2H ? dst : src;
        assert(bank == dma.ring.data() + (dma.transfers % 3) * bytes);
        ++dma.transfers;
        if (dma.fail) return false;
        std::memcpy(dst, src, bytes);
        return true;
    }
};

void test_warehouse() {
    constexpr size_t n = snapshot_page;
    const size_t unit = size_t(sysconf(_SC_PAGESIZE));
    const size_t stride = (n + unit - 1) / unit * unit;
    KvVariant key{7, 11, {42}};
    std::vector<uint8_t> hot(4 * n), ring(3 * n), page(n), out(n);
    HostDma dma{ring};
    static_assert(RamKvWarehouse::max_staging_bytes == 64 * 1024 * 1024);
    auto invalid = [&](size_t budget, int roots, std::span<uint8_t> staging) {
        try {
            RamKvWarehouse bad(key, budget, n, roots, hot, staging, HostDma::copy, &dma);
            assert(false);
        } catch (const std::invalid_argument&) {}
    };
    invalid(stride - 1, 0, ring);
    invalid(7 * stride, 5, ring);
    invalid(7 * stride, 2, std::span(ring).first(n - 1));
    auto large = std::make_unique_for_overwrite<uint8_t[]>(RamKvWarehouse::max_staging_bytes + 1);
    invalid(7 * stride, 2, {large.get(), RamKvWarehouse::max_staging_bytes + 1});
    RamKvWarehouse kv(key, 7 * stride, n, 2, hot, ring, HostDma::copy, &dma);
    assert(kv.allocated_bytes() == 0);
    auto pattern = [&](int id) {
        for (size_t i = 0; i < n; ++i) page[i] = uint8_t(i * 13 + id * 17 + (id >> 8));
    };
    // A prefix snapshot restores directly into fresh worker leases. It needs
    // no independently addressable hot cache.
    {
        HostDma cold_dma{ring};
        RamKvWarehouse cold(key, stride, n, 0, {}, ring, HostDma::copy, &cold_dma);
        pattern(7);
        assert(cold.store(key, max_logical_pages - 1, page.data()));
        assert(cold.mount(key, max_logical_pages - 1) < 0);
        assert(cold.restore(key, max_logical_pages - 1, out.data()) && out == page);
        assert(cold.backing_fd() >= 0 && cold.is_ram_backed());
    }
    for (int id = 0; id < 1024; ++id) {
        pattern(id);
        assert(kv.store(key, id, page.data()));
        int frame = kv.mount(key, id);
        assert(frame >= 0 && frame < 4 && (id < 2 ? frame == id : frame >= 2));
        assert(!memcmp(hot.data() + size_t(frame) * n, page.data(), n));
        assert(kv.mount(key, id) == frame);
        assert(kv.restore(key, id, out.data()) && out == page);
    }
    assert(kv.allocated_bytes() == 7 * stride);
    assert(!kv.restore(key, 2, out.data()) && kv.mount(key, 2) < 0);
    for (int root : {0, 1}) {
        pattern(root);
        assert(!kv.evict(key, root) && !kv.store(key, root, page.data()));
        assert(kv.mount(key, root) == root && !memcmp(hot.data() + root * n, page.data(), n));
        assert(kv.restore(key, root, out.data()) && out == page);
    }
    assert(kv.stats().root_evictions == 0 && kv.stats().cold_evictions == 1017);
    assert(kv.stats().hot_evictions == 1020 && kv.stats().hot_hits == 1026);
    assert(kv.stats().punched_bytes == 1017 * stride);
    assert(kv.evict(key, 1023) && kv.allocated_bytes() == 6 * stride);
    assert(!kv.restore(key, 1023, out.data()) && kv.mount(key, 1023) < 0);
    for (int i = 0; i < 3; ++i) {
        auto bad = key;
        if (i == 0) ++bad.namespace_epoch;
        if (i == 1) ++bad.cache_salt;
        if (i == 2) ++bad.doc_digest.back();
        size_t transfers = dma.transfers;
        assert(kv.mount(bad, 0) < 0 && kv.mount(bad, 1020) < 0);
        assert(!kv.restore(bad, 1, out.data()) && !kv.store(bad, 1023, page.data()));
        assert(!kv.evict(bad, 1022) && transfers == dma.transfers);
    }
    dma.fail = true;
    assert(!kv.store(key, 1024, page.data()) && kv.mount(key, 1020) < 0);
    dma.fail = false;
    assert(kv.mount(key, 1024) < 0 && kv.mount(key, 1020) >= 2);
    assert(kv.stats().d2h_bytes == 1024 * n && kv.stats().h2d_bytes == 2051 * n);
    assert(kv.is_ram_backed() && kv.stats().root_evictions == 0);
    puts("1024-page bounce parity, both eviction tiers, root protection, hole reclaim, NK-04 passed");
}

void test_parked_windows() {
    constexpr size_t n = snapshot_page;
    std::vector<uint8_t> ring(2*n), data(5*n), output(2*n);
    std::vector<void*> sources;
    for (int i = 0; i < 5; ++i) {
        auto* page = data.data() + i*n;
        sources.push_back(page);
        auto* index = page + n - 64*index_stride;
        std::memset(index + 64*index_payload, 127, 64*4);
        // Peak at token 132. The last page has one valid row and poisoned padding.
        if (i == 2) index[4*64] = 7;
        if (i == 4) index[64*index_payload + 4] = 255;
        page[0] = i;
    }
    int drains = 0;
    auto copy = +[](void*, RamKvWarehouse::Direction, void* dst, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return true;
    };
    auto sync = +[](void* p) { ++*static_cast<int*>(p); return true; };
    RamKvCatalog catalog(2 << 20, 1); // Exercise eviction beyond a custom one-page root.
    KvVariant a{3, 7, {}, 101, 5, 0, 257}, b = a;
    ++b.bundle_id;
    auto park = [&](KvVariant key, uint64_t offset) {
        return catalog.park(key, offset, 4096, sources, ring, copy, &drains, sync);
    };
    {
        RamKvCatalog defaults(8 << 20);
        KvVariant large = a;
        large.tokens = 65 * 64;
        std::vector<void*> pages(65, sources[0]);
        assert(defaults.park(large, 0, 4096, pages, ring, copy, nullptr, nullptr));
        auto *warehouse = defaults.find(large);
        assert(warehouse && !warehouse->evict(large, 63) && warehouse->evict(large, 64));
    }
    assert(park(a, 0) && drains == 3);
    assert(park(b, 4096) && drains == 6);
    auto* pages = catalog.find(a);
    assert(pages && catalog.find(b) && pages != catalog.find(b));
    char path[64], target[128]{};
    snprintf(path, sizeof(path), "/proc/self/fd/%d", pages->backing_fd());
    assert(pages->is_ram_backed() && readlink(path, target, sizeof(target)-1) > 0);
    assert(std::string_view(target).starts_with("/memfd:dsv41-ram-kv"));
    std::array<float, 128> query{1.f};
    assert(!pages->index_ready() && !catalog.find(b)->index_ready());
    auto hits = catalog.retrieve_halo_window(std::array{a}, query, 1, 65);
    assert(pages->index_ready() && !catalog.find(b)->index_ready());
    assert(hits.size() == 1 && hits[0].begin == 100 && hits[0].end == 165);
    const int logical[]{1, 2};
    void* dest[]{output.data(), output.data()+n};
    assert(pages->mount(a, logical, dest) && drains == 7);
    assert(!memcmp(output.data(), data.data()+n, 2*n));
    for (int j = 0; j < 4; ++j) {
        auto bad = a;
        if (j == 0) ++bad.cache_salt;
        if (j == 1) ++bad.namespace_epoch;
        if (j == 2) ++bad.bundle_generation;
        if (j == 3) ++bad.rank;
        assert(!catalog.find(bad) && !pages->mount(bad, logical, dest) && drains == 7);
    }
    assert(!pages->evict(a, 0) && pages->evict(a, 2) && !pages->mount(a, logical, dest));
    hits = pages->retrieve_halo_window(a, query, 1);
    assert(hits.size() == 1 && hits[0].begin == 0 && hits[0].end == 33);
    assert(pages->store(a, 2, sources[2]));
    assert(pages->retrieve_halo_window(a, query, 1).front().begin == 100);
    auto fresh = a;
    ++fresh.bundle_generation;
    assert(park(fresh, 0) && !catalog.find(a) && catalog.find(b) && catalog.find(fresh));
    // A hit on the first row of the second part must include the previous part's tail.
    auto c = a;
    c.tokens = 320;
    c.bundle_id = 103;
    std::fill(data.begin(), data.end(), 0);
    assert(park(c, 8192));
    data[n - 64 * index_stride] = 7;
    data[n - 64 * index_stride + 64 * index_payload] = 127;
    auto d = c;
    ++d.bundle_id;
    assert(park(d, 12288));
    assert(!catalog.find(c)->index_ready() && !catalog.find(d)->index_ready());
    hits = catalog.retrieve_halo_window(std::array{c,d}, query, 1, 65);
    assert(catalog.find(c)->index_ready() && catalog.find(d)->index_ready());
    assert(hits.size() == 1 && hits[0].begin == 288 && hits[0].end == 353);
    puts("memfd, batched park, Path B mount, eviction/rebuild, bundle generation and budget passed");
}

void test_catalog_lru() {
    const size_t charge = RamKvCatalog::bundle_bytes(1);
    RamKvCatalog catalog(3 * charge);
    std::vector<uint8_t> ring(snapshot_page), data(snapshot_page);
    void* sources[]{data.data(), data.data(), data.data(), data.data()};
    int copies = 0;
    auto copy = +[](void* ctx, RamKvWarehouse::Direction, void* dst, const void* src, size_t n) {
        ++*static_cast<int*>(ctx);
        std::memcpy(dst, src, n);
        return true;
    };
    auto park = [&](KvVariant key, bool protect = false) {
        return catalog.park(key, key.bundle_id * 4096, 4096, std::span(sources).first(key.tokens / 64),
                            ring, copy, &copies, nullptr, protect);
    };
    KvVariant root{1, 2, {}, 1, 1, 0, 64}, a = root, b = root, c = root;
    a.bundle_id = 2;
    b.bundle_id = 3;
    c.bundle_id = 4;
    assert(park(root, true) && park(a) && park(b));
    // Keep the victim's fd alive so close alone cannot satisfy the reclaim check.
    auto* victim = catalog.find(b);
    const size_t stride = victim->allocated_bytes();
    int fd = dup(victim->backing_fd());
    assert(fd >= 0 && stride >= snapshot_page);
    assert(catalog.find(a)); // b is now least recently used, root is older but protected.
    assert(catalog.can_fit_or_evict(2 * charge) && !catalog.can_fit_or_evict(2 * charge + 1));
    assert(park(c) && !catalog.find(b));
    struct stat st{};
    assert(!fstat(fd, &st) && st.st_blocks == 0 && size_t(st.st_size) == stride);
    close(fd);
    assert(catalog.find(root) && catalog.find(a) && catalog.find(c));
    assert(catalog.stats().cold_evictions == 1 && catalog.stats().punched_bytes == stride);
    KvVariant large = c;
    ++large.bundle_id;
    large.tokens = 4 * 64;
    assert(!park(large) && copies == 4); // larger than the entire budget
    large.tokens = 3 * 64;
    assert(RamKvCatalog::bundle_bytes(3) <= 3 * charge);
    assert(!park(large) && copies == 4); // would require evicting the root
    assert(catalog.find(a) && catalog.find(c) && catalog.stats().cold_evictions == 1);
    large.tokens = 2 * 64;
    assert(park(large) && copies == 6 && !catalog.find(a) && !catalog.find(c));
    assert(catalog.find(root) && catalog.find(large));
    assert(catalog.stats().cold_evictions == 3 && catalog.stats().punched_bytes == 3 * stride);
    assert(!catalog.stats().root_evictions);
    // An explicit SHM replacement may reuse a protected entry's charge.
    RamKvCatalog pinned(charge);
    auto replace = [&](KvVariant key, uint64_t offset) {
        return pinned.park(key, offset, 4096, std::span(sources).first(1), ring, copy, &copies, nullptr, true);
    };
    assert(replace(root, 0) && !pinned.can_fit_or_evict(1));
    assert(!replace(a, 4096) && copies == 7 && pinned.find(root));
    assert(replace(a, 0) && !pinned.find(root) && pinned.find(a));
    assert(!pinned.stats().root_evictions);
    puts("RAM KV LRU, multi-bundle hole punching and protected-root admission passed");
}

void test_recall() {
    constexpr int tokens = 4097, dims = 32, k = 23;
    std::mt19937 rng(73);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<float> keys(tokens * dims), query(dims);
    std::vector<KvHit> truth(tokens), hits(k);
    for (int ratio : {1, 4, 40, 400}) {
        // Correlated coordinates within each block let some envelopes prune.
        for (int start = 0; start < tokens; start += 64) {
            float scale = start % 192 == 0 ? float(ratio) : 1.f;
            for (int d = 0; d < dims; ++d) {
                float center = sample(rng);
                for (int i = start; i < std::min(tokens, start + 64); ++i)
                    keys[i * dims + d] = scale * (center + 0.1f * sample(rng));
            }
        }
        // Hide the best isolated score from the quarter-mean ranking.
        keys[64 * dims] = 10.f * ratio;
        keys[65 * dims] = -10.f * ratio;
        FlatPseudoIndex index(keys, dims);
        size_t pruned = 0;
        for (int trial = 0; trial < 32; ++trial) {
            for (auto& q : query) q = trial < 2 ? 0.f : sample(rng);
            if (!trial) query[0] = 1;
            for (int i = 0; i < tokens; ++i) {
                double dot = 0;
                for (int d = 0; d < dims; ++d) dot += double(query[d]) * keys[i * dims + d];
                truth[i] = {i, dot};
            }
            std::sort(truth.begin(), truth.end(), [](KvHit a, KvHit b) {
                if (a.score != b.score) return a.score > b.score;
                return a.token < b.token;
            });
            assert(index.top_k(query, hits) == k);
            pruned += index.pruned_blocks();
            for (int j = 0; j < k; ++j)
                assert(truth[j].token == hits[j].token && truth[j].score == hits[j].score);
        }
        assert(pruned > 0);
        printf("%dx scale: 100.0%% exact top-%d recall (32 queries, %zu blocks pruned)\n", ratio, k, pruned);
    }
}

void test_halo() {
    // Exercise global offsets beyond 10M without allocating a full KV image.
    constexpr int last = 10 * 1024 * 1024;
    FlatPseudoIndex large(last + 1, 1, [](int block, float* out) {
        std::fill_n(out, 64, 0.f);
        if (block == last / 64) out[0] = 1.f;
        return true;
    });
    std::array<KvHit, 1> best;
    assert(large.top_k(std::array{1.f}, best) == 1 && best[0].token == last);
    auto tail = large.halo32(best);
    assert(tail.size() == 1 && tail.front().begin == last - 32 && tail.front().end == last + 1);

    std::vector<float> keys(max_position);
    FlatPseudoIndex index(keys, 1);
    KvHit hits[] = {{max_position - 1, 7}, {120, 6}, {0, 5}, {100, 4}, {120, 3}, {185, 2}};
    auto intervals = index.halo32(hits);
    assert(intervals.size() == 3);
    assert(intervals[0].begin == 0 && intervals[0].end == 33);
    assert(intervals[1].begin == 68 && intervals[1].end == 218);
    assert(intervals[2].begin == max_position - 33 && intervals[2].end == max_position);
    intervals = index.halo32(hits, 33);
    assert(intervals.size() == 1 && intervals[0].end == max_position);
    std::vector<KvHit> many;
    for (int i = max_position - 50; i >= 32; i -= 100) many.push_back({i, double(i)});
    intervals = index.halo32(many, max_position);
    int count = 0, end = -1;
    for (auto interval : intervals) {
        assert(interval.begin > end && interval.end - interval.begin == 65);
        count += interval.end - interval.begin;
        end = interval.end;
    }
    assert(count <= 262144 && count + 65 > 262144 && end == max_position - 17);
    puts("Halo-32 chronology, overlap, boundaries and 262144-token cap passed");
}
} // namespace

int main() {
    for (bool draft : {false,true}) {
        std::vector<uint8_t> state(snapshot_state(draft));
        assert(!valid_snapshot_payload(state.data(),state.size()));
        seal_snapshot_payload(state.data(),state.size());
        for (size_t pos : {snapshot_header-1, snapshot_header, state.size()-1}) {
            state[pos] ^= 1;
            assert(!valid_snapshot_payload(state.data(),state.size()));
            state[pos] ^= 1;
            assert(valid_snapshot_payload(state.data(),state.size()));
        }
    }
    test_planning();
    test_offsets();
    test_warehouse();
    test_parked_windows();
    test_catalog_lru();
    test_recall();
    test_halo();
}
