// Standalone CPU test. Compile with -Icuda, toolkit headers, -ffp-contract=off
// and -DHDLAB_FAST_FMAD=1. No CUDA runtime or device is needed.
#include "models/deepseek_v41_flash/dsv41_kv_batch.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace hdlab::dsv41;

// Record the requested unpack width without linking the CUDA runtime.
namespace hdlab::dsv41 {
static int unpack_width;
int prepare_sparse_attention_kv(const uint8_t*, int, Pages, const int*, int width, MlaScratch, cudaStream_t) {
    unpack_width = width;
    return 0;
}
} // namespace hdlab::dsv41

namespace {
using Row = std::array<float, 512>;

// Independent token-at-a-time reference, beginning at the projected KV and
// gate outputs. Keep the first token of each unfinished pair in local state.
struct Reference {
    Row kv, score;
    int position;
    std::vector<Row> groups;

    void append(int ratio, const float* x, const float* gate) {
        bool first = !(position++ & 1);
        if (ratio == 2 && first) {
            std::copy_n(x, 512, kv.begin());
            std::copy_n(gate, 512, score.begin());
            return;
        }
        auto& out = groups.emplace_back();
        for (int d = 0; d < 512; ++d) {
            if (ratio == 1) {
                out[d] = x[d];
                continue;
            }
            float peak = std::max(score[d], gate[d]);
            float left = std::exp(score[d] - peak), right = std::exp(gate[d] - peak);
            float scale = 1.f / (left + right);
            out[d] = kv[d] * (left * scale) + x[d] * (right * scale);
        }
    }
};

void check(int ratio, int count, int length, int parity, CompAction action) {
    std::mt19937 rng(41 + count + parity);
    std::uniform_real_distribution<float> value(-12.f, 12.f);
    auto fill = [&](auto& v) { for (float& x : v) x = value(rng); };
    std::vector<Row> carries(count), scores(count);
    std::vector<BatchCompSlot> slots;
    alignas(16) uint8_t page_stub{};
    std::vector<Compressor> states;
    const int table[] = {3, 2, 1, 0};
    int rows = 0;
    for (int i = 0; i < count; ++i) {
        fill(carries[i]);
        fill(scores[i]);
        int n = length ? length : i % 6 + 1;
        int start = ratio * 3 + ((i + parity) & 1);
        states.push_back({ratio, start, ratio == 2 ? carries[i].data() : nullptr,
                          ratio == 2 ? scores[i].data() : nullptr});
        Pages pages{&page_stub, nullptr, 4, 4};
        slots.push_back(make_comp_slot(count - 1 - i, rows, n, states.back(), pages, pages,
                                       action, (i + parity) % 2 ? table : nullptr, nullptr, 4));
        rows += n;
    }
    std::vector<float> kv(int64_t(rows) * 512), gate(int64_t(rows) * 512);
    fill(kv);
    fill(gate);
    const auto old_kv = carries, old_score = scores;
    std::vector<Row> pooled(rows);
    for (int r = 0; r < rows; ++r) {
        const auto& s = comp_detail::owner(slots.data(), count, r);
        int g = r - s.row_start;
        assert(g >= 0 && g < s.length);
        if (g < comp_detail::groups(s, ratio))
            for (int d = 0; d < 512; ++d)
                pooled[r][d] = comp_detail::pooled(s, ratio, g, d, kv.data(),
                                                   ratio == 1 ? nullptr : gate.data());
    }
    for (int i = 0; i < count; ++i) {
        auto& c = states[i];
        const auto& s = slots[i];
        assert(s.valid(c, ratio, rows));
        advance_comp_slot(c, s);
        assert(!s.valid(c, ratio, rows));
        bool preview = action == CompAction::Preview;
        assert(c.pending == (preview ? s.length : 0));
        assert(c.len == s.pos_start + (preview ? 0 : s.length));
        Reference ref{old_kv[i], old_score[i], s.pos_start, {}};
        for (int n = 0; n <= s.length; ++n) {
            if (n) {
                int64_t base = int64_t(s.row_start + n - 1) * 512;
                ref.append(ratio, kv.data() + base, gate.data() + base);
                assert(comp_detail::visible(s, ratio, n - 1) == ref.position / ratio);
            }
            if (!preview && n < s.length) continue;
            assert(carries[i] == old_kv[i] && scores[i] == old_score[i]);
            for (int d = 0; d < 512; ++d)
                comp_detail::update_carry(s, ratio, n, kv.data(), gate.data(), d);
            if (preview) {
                auto resolved = c;
                finish_comp_slot(resolved, s, n);
                assert(resolved.len == ref.position && !resolved.pending);
            }
            bool replace = ratio == 2 && n && (ref.position & 1);
            assert(carries[i] == (replace ? ref.kv : old_kv[i]));
            assert(scores[i] == (replace ? ref.score : old_score[i]));
            carries[i] = old_kv[i];
            scores[i] = old_score[i];
            for (int g = 0; g < int(ref.groups.size()); ++g) {
                assert(ref.groups[g] == pooled[s.row_start + g]);
                int j = s.pos_start / ratio + g;
                int physical = s.page_table_ptr ? (3 - j / 4) * 4 + j % 4 : j;
                assert(comp_detail::physical(s, j) == physical);
            }
        }
        assert(comp_detail::groups(s, ratio) == int(ref.groups.size()));
    }
}
void check_slots() {
    alignas(16) uint8_t data[16]{};
    Row kv{}, score{};
    Compressor c{2, 0, kv.data(), score.data()};
    Pages pages{data, nullptr, 4, 2};
    auto make = [&](int n) {
        return make_comp_slot(0, 0, n, c, pages, pages, CompAction::Preview);
    };
    auto s = make(1);
    assert(s.valid(c, 2, 1) && comp_detail::groups(s, 2) == 0);
    c.len = 1;
    s = make(1);
    assert(s.valid(c, 2, 1) && comp_detail::groups(s, 2) == 1);
    assert(comp_detail::visible(s, 2, 0) == 1);
    auto invalid = [&](auto field, auto value) {
        auto bad = s;
        bad.*field = value;
        assert(!bad.valid(c, 2, 1));
    };
    invalid(&BatchCompSlot::slot_id, -1);
    invalid(&BatchCompSlot::row_start, -1);
    invalid(&BatchCompSlot::row_start, 1);
    invalid(&BatchCompSlot::length, 0);
    invalid(&BatchCompSlot::length, -1);
    invalid(&BatchCompSlot::pos_start, 0);
    invalid(&BatchCompSlot::carry_ptr, nullptr);
    invalid(&BatchCompSlot::carry_score_ptr, nullptr);
    invalid(&BatchCompSlot::key_pages_ptr, nullptr);
    invalid(&BatchCompSlot::key_pages_ptr, data + 1);
    invalid(&BatchCompSlot::index_pages_ptr, nullptr);
    invalid(&BatchCompSlot::page_size, 0);
    invalid(&BatchCompSlot::page_size, max_position + 1);
    invalid(&BatchCompSlot::page_count, 0);
    invalid(&BatchCompSlot::page_count, INT_MAX / s.page_size + 1);
    assert(!s.valid(c, 2, 0) && !s.valid(c, 1, 1));
    c.pending = 1;
    assert(!s.valid(c, 2, 1));
    c.pending = 0;
    c.ratio = 3;
    assert(!s.valid(c, 3, 1));
    c.ratio = 2;
    c.len = -1;
    assert(!make(1).valid(c, 2, 1));

    c.len = max_position - 1;
    pages.count = max_position / 8;
    assert(make(1).valid(c, 2, 1));
    assert(comp_detail::visible(make(1), 2, 0) == max_position / 2);
    assert(!make(2).valid(c, 2, 2));
    c = {1, 4, nullptr, nullptr};
    pages.count = 1;
    assert(!make(1).valid(c, 1, 1));
    assert(comp_detail::physical(make(1), 4) == -1);
    int table[] = {1, 0}, other[] = {0, 1};
    pages = {data, table, 4, 2};
    auto mapped = [&](Pages index, int len, const int* override_table = nullptr) {
        return make_comp_slot(0, 0, 1, c, pages, index, CompAction::Commit, override_table, nullptr, len);
    };
    s = mapped(pages, 1);
    assert(!s.valid(c, 1, 1) && comp_detail::physical(s, 4) == -1);
    s = mapped(pages, 2);
    assert(s.valid(c, 1, 1) && s.page_table_ptr == table && comp_detail::physical(s, 4) == 0);
    for (int bad : {-1, s.page_count, s.page_count + 1}) {
        table[1] = bad;
        assert(comp_detail::physical(s, 4) == -1);
    }
    assert(!mapped({data, table, 8, 2}, 2).valid(c, 1, 1));
    assert(!mapped({data, table, 4, 3}, 2).valid(c, 1, 1));
    assert(!mapped({data, other, 4, 2}, 2).valid(c, 1, 1));
    assert(mapped(pages, 2, other).page_table_ptr == other);
}

void check_padding() {
    alignas(16) uint8_t data{};
    Pages pages{&data, nullptr, 4, 1};
    Compressor c{1, 0, nullptr, nullptr};
    int visible[] = {-1, -1, -1};
    BatchCompSlot slots[] = {
        make_comp_slot(0, 2, 1, c, pages, pages, CompAction::Commit, nullptr, visible),
        make_comp_slot(1, 4, 2, c, pages, pages, CompAction::Commit, nullptr, visible + 1),
        make_comp_slot(2, 7, 0, c, {}, {}, CompAction::Preview)
    };
    float kv[9 * 512]{};
    std::array<int, 9> latent{}, inserted{};
    for (int r = 0; r < 9; ++r) {
        kv[int64_t(r) * 512] = r + 1;
        const auto& s = comp_detail::owner(slots, 3, r);
        int g = r - s.row_start;
        if (unsigned(g) >= unsigned(s.length)) {
            latent[r] = 0;
            continue;
        }
        s.visible_out_ptr[g] = comp_detail::visible(s, 1, g);
        latent[r] = int(comp_detail::pooled(s, 1, g, 0, kv, nullptr));
        inserted[r] = 1 + comp_detail::physical(s, g);
    }
    assert((latent == std::array<int, 9>{0,0,3,0,5,6,0,0,0}));
    assert((inserted == std::array<int, 9>{0,0,1,0,1,2,0,0,0}));
    assert(visible[0] == 1 && visible[1] == 1 && visible[2] == 2);
    c.len = 5;
    finish_comp_slot(c, slots[2], 0);
    assert(c.len == 5);
}

void check_reuse() {
    BFloat dense[2]{};
    uint8_t data[2]{};
    int table[2]{}, visible[2]{};
    Pages pages{data, table, 4, 16};
    DenseKvReuse cache{dense, pages, 0, 2, 192, 64, 7, visible};
    assert(cache.matches(cache));
    auto miss = [&](auto change) {
        auto next = cache;
        change(next);
        assert(!cache.matches(next));
    };
    miss([&](auto& n) { n.dense = dense + 1; });
    miss([&](auto& n) { n.pages.data = data + 1; });
    miss([&](auto& n) { n.pages.table = table + 1; });
    miss([](auto& n) { ++n.pages.size; });
    miss([](auto& n) { ++n.pages.count; });
    miss([](auto& n) { ++n.slot; });
    miss([](auto& n) { ++n.source; });
    miss([](auto& n) { ++n.window_rows; });
    miss([](auto& n) { ++n.width; });
    miss([](auto& n) { ++n.generation; });
    miss([](auto& n) { ++n.origin; });
    miss([](auto& n) { ++n.floor; });
    miss([&](auto& n) { n.visible = visible + 1; });
    miss([](auto& n) { n.visible = nullptr; });
    auto prepare = [&](const int* length, int width) {
        unpack_width = -1;
        return prepare_prefill_kv(cache, 0, 2, 7, data, 192, pages, length, width,
                                  {dense, nullptr, nullptr}, nullptr);
    };
    assert(prepare(visible, 64) == 0 && unpack_width == 0);
    assert(prepare(nullptr, 64) == -1 && unpack_width == -1 && !cache.dense);
    assert(prepare(visible, 64) == 0 && unpack_width == 64);
    assert(prepare(visible + 1, 64) == 0 && unpack_width == 64);
    assert(prepare(nullptr, 0) == 0 && unpack_width == 0 && !cache.dense);
    assert(prepare(visible + 1, 64) == 0 && unpack_width == 64);
    cache.width = 0;
    assert(!cache.matches(cache));
}
} // namespace

int main() {
    for (int ratio : {1, 2})
        for (int count : {1, 4, 6, 16})
            for (int parity : {0, 1})
                for (int length = 0; length <= 6; ++length)
                    for (auto action : {CompAction::Preview, CompAction::Commit})
                        check(ratio, count, length, parity, action);
    for (float a : {-3.125f, 0.f, 1.25f}) {
        float b = 1.46875f, c = std::cos(a), sn = std::sin(a);
        for (bool fused : {false, true}) {
            bool fast = fused && HDLAB_FAST_FMAD;
            assert(comp_detail::rotate_key(a,b,c,sn,false,fused) ==
                   (fast ? std::fma(a,c,-b*sn) : a*c-b*sn));
            assert(comp_detail::rotate_key(a,b,c,sn,true,fused) ==
                   (fast ? std::fma(a,sn,b*c) : a*sn+b*c));
        }
    }
    check(2, 32, 16, 1, CompAction::Preview);
    check_slots();
    check_padding();
    check_reuse();
    std::puts("CPU batch compressor reference passed (all prefix cuts)");
}
