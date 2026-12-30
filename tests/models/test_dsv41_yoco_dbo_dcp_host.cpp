// Standalone C++20 host test. Build with -Icuda, no CUDA runtime required.
#include "models/deepseek_v41_flash/dsv41_dbo.hpp"
#include "models/deepseek_v41_flash/dsv41_dcp.hpp"
#include "models/deepseek_v41_flash/dsv41_yoco.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <filesystem>
#include <fstream>

using namespace hdlab::dsv41;

namespace {
void check_ced() {
    std::ifstream rows(std::filesystem::path(__FILE__).parent_path() / "ced_vectors.csv");
    assert(rows);
    int p, gold[4], seen=0;
    char sep;
    while (rows >> p >> sep >> gold[0] >> sep >> gold[1] >> sep >> gold[2] >> sep >> gold[3]) {
        ++seen;
        assert(CedPlan::make(p,{},CedMode::Off,false).split == 0);
        for (int i=0; i<4; ++i) {
            auto plan = CedPlan::make(p,{},i<2 ? CedMode::Exact : CedMode::Fast,i%2);
            assert(plan.split == gold[i] && plan.tail == (i<2 ? 2560 : 128) + i%2*128);
            if (!plan.split) continue;
            assert(plan.classify(plan.split-1,2) == CedPlan::Crossing);
            assert(!plan.publishable(plan.split+plan.tail-1) && plan.publishable(plan.split+plan.tail));
            for (int cap : {1,63,64,65,66,127,128,4096,8192}) {
                CedProgress state{};
                for (int pos=0; pos<p;) {
                    int stop = pos < plan.split ? plan.split : p;
                    int n = std::min(cap,stop-pos);
                    state.commit(plan,pos,n);
                    pos += n;
                    assert(bool(state.floor) == !plan.publishable(pos));
                }
            }
            CedProgress state{};
            state.commit(plan,0,plan.split);
            bool stale=false;
            try { state.check(plan.split,CedPlan::make(p+1,{},CedMode::Exact,false)); }
            catch (const std::invalid_argument&) { stale=true; }
            assert(stale);
        }
    }
    assert(seen >= 20);
    auto g = CedGeometry{};
    g.supported = false;
    assert(CedPlan::make(8192,g,CedMode::Exact,false).split == 0);
}



void check_yoco() {
    auto check = [](YocoConfig cfg, int n, int expected, bool prefill = true) {
        auto p = YocoPrefillPlan::plan(n, prefill, cfg);
        assert(p.active == (expected < n) && p.full_tokens == n);
        assert(p.replay_count == expected && p.replay_start == n - expected);
        assert(p.encoder_end_layer == cfg.encoder_layers);
        assert(p.estimated_decoder_compute_ratio() == (n ? double(expected) / n : 1.0));
        for (int layer = 0; layer < cfg.total_layers; ++layer) {
            const int count = layer < cfg.encoder_layers ? n : expected;
            assert(p.layer_uses_replay(layer) == (count < n));
            const auto [offset, rows] = p.slice_rows_for_layer(layer, 0, n);
            assert(offset == n - count && rows == count);
        }
    };
    static_assert(YocoConfig{}.encoder_layers == 21 && YocoConfig{}.total_layers == 40);
    // The L20 index producer fills the entire chunk. Decoder row zero
    // begins 87 rows into it. Reuse must leave the next chunk unshifted.
    auto replay = YocoPrefillPlan::plan(1024, true, {425});
    auto slice = replay.slice_rows_for_layer(21, 512, 512);
    assert(slice.row_offset == 87 && slice.row_count == 425);
    std::vector<int> top(512 * dcp_top_k);
    std::iota(top.begin(), top.end(), 0);
    for (int layer : {21, 22, 23}) {
        int *view = replay.slice_rows_for_layer(layer, 512, 512).top_rows(top.data());
        for (int j = 0; j < slice.row_count * dcp_top_k; ++j)
            assert(view[j] == (replay.replay_start - 512) * dcp_top_k + j);
    }
    assert(replay.slice_rows_for_layer(20, 512, 512).top_rows(top.data()) == top.data());
    for (int remaining : {425, 65, 1}) {
        auto plan = YocoPrefillPlan::plan(1536, true, {512 + remaining});
        auto suffix = plan.slice_rows_for_layer(21, 512, 512);
        assert(suffix.row_count == remaining);
        int *view = suffix.top_rows(top.data());
        const int before = mla_window_rows(512, 512);
        const int after = mla_window_rows(remaining, 512 + suffix.row_offset);
        assert(before == 639 && after == (remaining == 425 ? 552 : 192));
        for (int j = 0; j < remaining * dcp_top_k; ++j) {
            const int logical = j % 7 ? j % 512 : -1;
            view[j] = logical < 0 ? -1 : before + logical;
            view[j] = rebase_dense_id(view[j], after - before);
            assert(view[j] == (logical < 0 ? -1 : after + logical));
        }
    }
    check({}, 1 << 20, 1 << 20);
    check({1}, 0, 0);
    check({1}, 128, 128);
    check({1}, 144, 144);
    check({1}, 145, 144);
    check({1}, 4096, 4096, false);
    for (int n : {128 << 10, 262144, 1 << 20})
        for (int replay : {512, 2560}) check({replay}, n, replay);
    check({.replay_tokens = 140, .max_draft_k = 31}, 4096, 160);
    check({2, 4, 8, 256, 7}, 4096, 264);
    check({1, 4, 8, INT_MAX, 31}, 4096, 4096);
    static_assert(exact_replay_floor(19, 128, 15) == 2448);
    check({.replay_tokens = 1, .exact = false}, 4096, 144);
    check({.replay_tokens = 1, .exact = true}, 4096, 2448);
    check({.replay_tokens = 1, .exact = true}, 2048, 2048);
    check({.replay_tokens = 2560, .exact = true}, 4096, 2560);

    constexpr int prompt = 128 << 10, chunk = 4096;
    for (int replay : {2560, chunk, chunk + 37}) {
        const auto plan = YocoPrefillPlan::plan(prompt, true, {replay});
        for (int layer = 0; layer < 40; ++layer) {
            const int expected = layer < 21 ? prompt : replay;
            int total = 0;
            for (int start = 0; start < prompt; start += chunk) {
                const auto [offset, rows] = plan.slice_rows_for_layer(layer, start, chunk);
                if (start + chunk <= prompt - expected) {
                    assert(offset == 0 && rows == 0);
                    continue;
                }
                assert(start + offset == prompt - expected + total);
                assert(rows > 0 && offset + rows == chunk);
                total += rows;
            }
            assert(total == expected);
        }
    }
}

void check_dbo() {
    const DboConfig cfg{true};
    std::array<int, 32> lengths{};
    for (int i = 0; i < 32; ++i) lengths[i] = 1 + (i * 17) % 23;
    lengths[5] = 211;
    const int rows = std::accumulate(lengths.begin(), lengths.end(), 0);
    assert(!DboSplit::plan(lengths, {}).active);
    const auto split = DboSplit::plan(lengths, cfg);
    const int pivot = split.mb_seg_count[0], cut = split.mb_row_count[0];
    assert(split.active && pivot > 0 && pivot < 32);
    assert(split.mb_seg_offset[0] == 0 && split.mb_seg_offset[1] == pivot);
    assert(split.mb_seg_count[1] == 32 - pivot && split.mb_row_offset[0] == 0);
    assert(split.mb_row_offset[1] == cut && split.mb_row_count[1] == rows - cut);
    assert(cut == std::accumulate(lengths.begin(), lengths.begin() + pivot, 0));
    for (int i = 1; i < 32; ++i) {
        const int other = std::accumulate(lengths.begin(), lengths.begin() + i, 0);
        assert(std::abs(rows - 2 * cut) <= std::abs(rows - 2 * other));
    }
    for (int n : {1, 31, 64, 65, 79, 80, 1024, 1091}) {
        const auto s = DboSplit::plan({&n, 1}, cfg);
        assert(s.active == (n >= 80));
        assert(s.mb_row_count[0] + s.mb_row_count[1] == n);
        if (!s.active) {
            assert(s.mb_row_count[0] == n && s.mb_seg_count[0] == 1);
            continue;
        }
        assert(s.mb_seg_offset[0] == 0 && s.mb_seg_offset[1] == 0);
        assert(s.mb_seg_count[0] == 1 && s.mb_seg_count[1] == 1);
        assert(s.mb_row_offset[1] == s.mb_row_count[0] && s.mb_row_offset[1] % 64 == 0);
        assert(std::abs(s.mb_row_count[0] - s.mb_row_count[1]) <= 64);
        if (n == 1024) assert(s.mb_row_count[0] == 512);
    }
    assert(!DboSplit::plan(std::array{4, 8}, cfg).active);
    assert(!DboSplit::plan(std::array{4095, 1}, cfg).active);
    assert(!DboSplit::plan(std::array{1, 4095}, cfg).active);
    const auto shifted = DboSplit::plan(std::array{1024}, cfg, 17);
    assert(shifted.active && (17 + shifted.mb_row_offset[1]) % tokens_per_page == 0);
    assert(std::abs(shifted.mb_row_count[0] - shifted.mb_row_count[1]) <= tokens_per_page);
    assert(!DboSplit::plan(std::array{128, 128}, {true, 32, 3}).active);
    assert(DboSplit::plan(std::array{16, 16, 16}, cfg).mb_seg_count[0] == 1);

    for (size_t align : {1, 64, 256, 1024}) {
        for (size_t bytes = 0; bytes < 8192; ++bytes) {
            auto s = DboScratchLayout::partition(bytes, align);
            assert(s.disjoint(bytes));
            assert(s.offset[0] == 0 && s.offset[1] % align == 0);
            assert(s.offset[0] + s.size[0] <= s.offset[1] && s.offset[1] + s.size[1] <= bytes);
            if (bytes >= 2 * align) {
                assert(s.size[0] && s.size[1]);
                --s.offset[1];
                assert(!s.disjoint(bytes));
            }
        }
    }
    auto s = DboScratchLayout::partition(SIZE_MAX);
    assert(s.disjoint(SIZE_MAX));
    s.size[1] = SIZE_MAX;
    assert(!s.disjoint(SIZE_MAX));
}

void check_layout(int degree) {
    const int shift = degree == 1 ? 0 : degree == 2 ? 1 : 2;
    for (int page_rows : {32, 64}) {
        const DcpLayout layout(degree, 4, page_rows);
        for (int page = 0; page < max_logical_pages_1m; ++page) {
            assert(layout.page_owner(page) == (page & (degree - 1)));
            assert(layout.local_page_index(page) == (page >> shift));
        }
        std::array<int, 4> counts{};
        for (int n = 0; n <= (1 << 20); ++n) {
            for (int r = 0; r < degree; ++r)
                assert(layout.local_visible_rows(n, r) == counts[r]);
            ++counts[(n / page_rows) % degree];
        }
    }
}

void check_topk(int degree) {
    constexpr int k = 512;
    static_assert(dcp_top_k == k);
    constexpr std::array lengths{0, 23, 511, 512, 513, 16387, 4096};
    constexpr int m = lengths.size();
    const DcpLayout layout(degree, 4, 32);
    std::mt19937 rng(41);
    std::vector<DcpCandidate> local(degree * m * k, {INFINITY, -1});
    std::vector<DcpCandidate> expected(m * k, {-INFINITY, -1}), merged(m * k);
    const auto before = [](DcpCandidate a, DcpCandidate b) {
        if (a.score != b.score) return a.score > b.score;
        return a.global_row_id < b.global_row_id;
    };
    for (int i = 0; i < m; ++i) {
        std::vector<DcpCandidate> all;
        std::vector<std::vector<DcpCandidate>> shards(degree);
        for (int id = 0; id < lengths[i]; ++id) {
            const float score = i == m - 1 ? 1.f : id % 17 == 0 ? -INFINITY : float(int(rng() % 31) - 15);
            all.push_back({score, id});
            shards[(id / 32) % degree].push_back(all.back());
        }
        std::sort(all.begin(), all.end(), before);
        std::copy_n(all.begin(), std::min(k, lengths[i]), expected.begin() + i * k);
        for (int r = 0; r < degree; ++r) {
            auto& shard = shards[r];
            std::sort(shard.begin(), shard.end(), before);
            auto dst = local.begin() + (r * m + i) * k;
            std::copy_n(shard.begin(), std::min(k, int(shard.size())), dst);
            std::shuffle(dst, dst + k, rng);
        }
    }
    std::vector<int> top((m + 2) * k, -2);
    dcp_merge_topk_host(layout, local.data(), merged.data(), m, top.data() + k);
    for (int i = 0; i < m * k; ++i) assert(top[k + i] == expected[i].global_row_id);
    static_assert(dcp_path(true, 511, true) == DcpPath::Dense);
    static_assert(dcp_path(false, 512, false) == DcpPath::Dense);
    static_assert(dcp_path(true, 512, true) == DcpPath::Merge);
    static_assert(dcp_path(true, 512, false) == DcpPath::Reuse);
    // Discard the merge scratch and rebase a decoder view into canonical IDs.
    const YocoPrefillPlan::RowSlice suffix{3, m - 3};
    const int *reuse = suffix.top_rows(top.data() + k);
    for (int j = 0; j < suffix.row_count * k; ++j) {
        const int key = expected[3 * k + j].global_row_id;
        assert(reuse[j] == key);
        for (int r = 0; r < degree; ++r) {
            int local = key >= 0 && (key / 32) % degree == r ? (key / (32 * degree)) * 32 + key % 32 : -1;
            for (int win : {639, 552, 192})
                assert(layout.dense_row(reuse[j], r, win) == (local < 0 ? -1 : win + local));
        }
    }
    assert(layout.dense_row(-1, 0, 192) == -1);
    assert(top[k - 1] == -2 && top[(m + 1) * k] == -2);
    assert(std::memcmp(expected.data(), merged.data(), merged.size() * sizeof(DcpCandidate)) == 0);
}

// Compute each local softmax in double. Independently normalize all keys in
// one pass over the unsharded sequence for the reference, including one sink.
double check_lse(int degree, bool use_sink, std::span<const int> lengths,
                 std::mt19937& rng, bool wide) {
    constexpr int heads = 3, dim = 512;
    const int m = int(lengths.size()), n = m * heads;
    constexpr float sink[heads]{-500.f, 0.f, 500.f};
    // Exercise raw +/-500 directly. For a separate uniform [-500,500]
    // distribution use its known upper bound as a shared origin.
    const float origin = wide ? 500.f : 0.f;
    const float shifted_sink[]{sink[0] - origin, sink[1] - origin, sink[2] - origin};
    const DcpLayout layout(degree, 4, 32);
    std::vector<float> partial(degree * n * dim, NAN), lse(degree * n, -INFINITY);
    std::vector<float> raw_lse(degree * n, -INFINITY);
    std::vector<float> merged(n * dim, NAN);
    std::vector<double> expected(n * dim);
    std::uniform_real_distribution<float> sample(-1.f, 1.f);
    for (int i = 0; i < n; ++i) {
        const int row = i / heads, keys = lengths[row];
        std::vector<double> logits(keys), values(keys * dim);
        for (int j = 0; j < keys; ++j) {
            logits[j] = sample(rng) * 6;
            if (row == 3) logits[j] = j % 5 ? -500 : 500;
            if (row == 4) logits[j] = -500;
            if (wide) logits[j] = sample(rng) * 500;
        }
        for (double& v : values) v = sample(rng);

        if (keys) {
            double peak = *std::max_element(logits.begin(), logits.end());
            if (use_sink) peak = std::max(peak, double(sink[i % heads]));
            double z = use_sink ? std::exp(sink[i % heads] - peak) : 0;
            for (double x : logits) z += std::exp(x - peak);
            for (int j = 0; j < keys; ++j) {
                const double p = std::exp(logits[j] - peak) / z;
                for (int d = 0; d < dim; ++d) expected[i * dim + d] += p * values[j * dim + d];
            }
        }
        for (int r = 0; r < degree; ++r) {
            const int idx = r * n + i;
            double peak = -INFINITY;
            for (int j = 0; j < keys; ++j)
                if ((j / 32) % degree == r) peak = std::max(peak, logits[j]);
            if (peak == -INFINITY) continue; // leave partials poisoned
            double z = 0;
            std::array<double, dim> sum{};
            for (int j = 0; j < keys; ++j) {
                if ((j / 32) % degree != r) continue;
                const double w = std::exp(logits[j] - peak);
                z += w;
                for (int d = 0; d < dim; ++d) sum[d] += w * values[j * dim + d];
            }
            raw_lse[idx] = float(peak + std::log(z));
            lse[idx] = dcp_partial_lse(float(peak), float(z), origin);
            for (int d = 0; d < dim; ++d) partial[idx * dim + d] = float(sum[d] / z);
        }
    }
    dcp_merge_lse_host(layout, partial.data(), raw_lse.data(), merged.data(), m, heads, dim,
                       use_sink ? sink : nullptr);
    // Check even the wide random distribution against a double merge of the
    // supplied FP32 masses. At 500, an FP32 LSE already has a 3.05e-5 ULP.
    double raw_err = 0, merge_err = 0;
    for (int i = 0; i < n; ++i) {
        double z = use_sink ? std::exp(double(sink[i % heads])) : 0;
        std::array<double, dim> sum{};
        for (int r = 0; r < degree; ++r) {
            const int idx = r * n + i;
            const double w = std::exp(double(raw_lse[idx]));
            if (!w) continue;
            z += w;
            for (int d = 0; d < dim; ++d) sum[d] += w * partial[idx * dim + d];
        }
        for (int d = 0; d < dim; ++d) {
            const int j = i * dim + d;
            assert(std::isfinite(merged[j]));
            merge_err = std::max(merge_err, std::abs((z ? sum[d] / z : 0) - merged[j]));
            raw_err = std::max(raw_err, std::abs(expected[j] - merged[j]));
        }
    }
    assert(merge_err < 1e-6);
    if (!wide) assert(raw_err < 1e-5);
    else std::printf("  wide logits, sink %d: raw FP32 LSE vs full %.9g, vs FP64 merge %.9g\n",
                     use_sink, raw_err, merge_err);

    dcp_merge_lse_host(layout, partial.data(), lse.data(), merged.data(), m, heads, dim,
                       use_sink ? shifted_sink : nullptr);
    double max_err = 0;
    for (size_t j = 0; j < merged.size(); ++j) {
        assert(std::isfinite(merged[j]));
        max_err = std::max(max_err, std::abs(expected[j] - merged[j]));
    }
    assert(max_err < 1e-5);
    return max_err;
}

void check_bf16() {
    // Two equal masses at +infinity and two empty ranks.
    const uint16_t partial[]{0x3f80, 0x7fc0, 0x4040, 0x7fc0};
    const float lse[]{INFINITY, -INFINITY, INFINITY, -INFINITY};
    uint16_t out{};
    dcp_merge_lse_host({4, 4}, partial, lse, &out, 1, 1, 1);
    assert(out == 0x4000); // (1 + 3) / 2
}
} // namespace

int main() {
    check_ced();
    check_yoco();
    check_dbo();
    check_bf16();
    assert(dcp_partial_lse(-INFINITY, 0.f) == -INFINITY);
    for (auto [degree, tp] : {std::pair{0, 4}, {3, 4}, {4, 2}, {8, 8}}) {
        try {
            (void)DcpLayout(degree, tp);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    for (int degree : {1, 2, 4}) {
        check_layout(degree);
        check_topk(degree);
        std::printf("DCP degree %d: page layout and top-512 passed\n", degree);
        for (bool sink : {false, true}) {
            std::mt19937 rng(2026);
            const double direct = check_lse(degree, sink, std::array{0, 7, 57, 313, 1025}, rng, false);
            const double wide = check_lse(degree, sink, std::array{259}, rng, true);
            std::printf("  max_abs_err %.9g, wide with shared origin %.9g\n", direct, wide);
        }
    }
    std::puts("YoCo, DBO and DCP host tests passed");
}
