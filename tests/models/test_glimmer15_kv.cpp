// CPU-only regression for the arena strides, cache indexing and scalar codec.
#include "models/muse_glimmer15/glimmer15_dflash2.hpp"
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

int main() {
    accounting();
    attention<TargetPage>("SWA", false);
    attention<TargetPage>("global", true);
    attention<DraftPage>("DFlash-2", false);
}
