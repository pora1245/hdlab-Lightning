#pragma once
#include "dsv41_driver.hpp"
#if HDLAB_ENABLE_QUANT_FITQ10
#include "dsv41_fitq_loader.hpp"
#endif
#if HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_prefill.cuh"
#endif

namespace hdlab::dsv41 {
// Run the same layout with a null base during pool search and with one
// device allocation before seal. No graph node ever owns this storage.
struct ScratchArena {
    uint8_t *base;
    size_t cursor{};
    template<class T> T *get(size_t count) {
        auto offset = cursor;
        cursor += (count * sizeof(T) + 255) & ~size_t(255);
        return base ? reinterpret_cast<T*>(base + offset) : nullptr;
    }
};

struct RankScratch {
    BFloat *h_alt{};
    float *pre_alt{}, *post_alt{}, *comb_alt{};
    int *fast_main_indptr{}, *fast_extra_indptr{};
    float *rope[3]{};
    int *rope_ids{};
    int *tokens{}, *pos{}, *top_storage{}, *candidates{}, *win_ids{}, *ids{}, *sorted{}, *experts{},
        *padded{};
    int64_t *positions{}, *result{};
    uint8_t *rows[2]{}, *packed_kv{}, *window{}, *ws{};
    uint8_t *shared_ws{};
    size_t bytes{}, shared_ws_bytes{};
    BFloat *h{}, *x{}, *y{}, *qx{}, *qr{}, *q{}, *o{}, *slice{}, *kv{}, *idx{}, *mid{}, *partial{}, *taps{};
    float *pre{}, *post{}, *comb{}, *inv{}, *values{}, *routed{}, *scores{}, *iw{}, *logits{};
    Route *routes{};
    CompressionScratch cs{};
    MlaScratch mla{};
    int mla_dense_rows{}, mla_index_cap{};
    std::byte *send{}, *recv{};
    BFloat *engram_e{}, *engram_kv[2]{};
    static size_t projection_bytes(int m, int local, int inter) {
#if HDLAB_ENABLE_QUANT_FITQ20
        return std::max({logits_cap, sizeof(SampleWorkspace),
            size_t(fitq20::moe_device_workspace_bytes(std::min(m,512),5120,inter,6)),
            size_t(fitq20::prefill_bytes(m,5120,inter,6,local))});
#else
        (void)m; (void)local; (void)inter;
        return std::max(logits_cap, sizeof(SampleWorkspace));
#endif
    }
    static size_t shared_bytes(int m) {
#if HDLAB_ENABLE_QUANT_FITQ20
        return std::max(size_t(fitq20::moe_routed_workspace_bytes(std::min(m,512),5120,2304,1)),
                        size_t(max_shared_rows) * 5120 * sizeof(BFloat));
#else
        (void)m;
        return size_t(max_shared_rows) * 5120 * sizeof(BFloat);
#endif
    }
    size_t bind(uint8_t *base, const Options &opt, int local, unsigned vocab,
                size_t projection, size_t shared, bool fitq) {
        constexpr int H = 5120, attention_width = 64 * 512;
        constexpr size_t mid_bytes = 512ull * 6 * 2304 * sizeof(BFloat);
        const int m = opt.rows;
        ScratchArena mem{base};
        fast_main_indptr = mem.get<int>(m + 1);
        fast_extra_indptr = mem.get<int>(m + 1);
        // Lane-local: concurrent priority replay must never rewrite worker phases.
        for (auto &t : rope) t = mem.get<float>(64 * m);
        rope_ids = mem.get<int>(m);
        cs = {mem.get<float>(m * 512),  mem.get<float>(m * 512), mem.get<BFloat>(m * 512),
              mem.get<BFloat>(m * 128), mem.get<int>(m),         mem.get<int>(m),
              mem.get<int>(m)};
        mla_dense_rows = opt.stripe_rows();
        mla_index_cap = m * 640;
        mla = {mla_dense_rows ? mem.get<BFloat>(size_t(mla_dense_rows) * 512) : nullptr, mem.get<int>(mla_index_cap), mem.get<int>(m + 1)};
        tokens = mem.get<int>(m);
        pos = mem.get<int>(m);
        positions = mem.get<int64_t>(m);
        top_storage = mem.get<int>(m * 512);
        candidates = mem.get<int>(m * candidate_blocks);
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
        q = mem.get<BFloat>(m * attention_width);
        o = mem.get<BFloat>(m * attention_width);
        slice = mem.get<BFloat>(m * slice_width);
        kv = mem.get<BFloat>(m * 512);
        idx = mem.get<BFloat>(m * 4096);
        if (opt.capture_taps || opt.enable_dspark) {
            if (opt.enable_dspark && opt.tap_layer_ids.size() != 3)
                throw std::invalid_argument("DSpark requires three taps");
            taps = mem.get<BFloat>(TapLayout::elements(opt.tap_layer_ids, m, H));
        }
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
        sorted = mem.get<int>(512 * 6 + local * 31);
        experts = mem.get<int>(512 * 6 / 16 + local + 1);
        padded = mem.get<int>(1);
        mid = mem.get<BFloat>(mid_bytes / sizeof(BFloat));
        // QKV borrows O for sums. Wo_a borrows the retired Q. After mHC
        // the routed branch owns O, while the shared branch owns Q on aux.
        // DCP local candidates must survive earlier writes to O.
        static_assert(6 * H <= attention_width);
        partial = fitq && !opt.stripe_rows()
            ? o : mem.get<BFloat>(m * 6 * H);
        bytes = projection;
        ws = mem.get<uint8_t>(bytes);
        if (!mla_dense_rows) {
            mla.dense = reinterpret_cast<BFloat *>(ws);
            mla_dense_rows = int(bytes / (512 * sizeof(BFloat)));
        }
        shared_ws_bytes = shared;
        shared_ws = mem.get<uint8_t>(shared);
        int max_head = opt.head_rows();
        logits = mem.get<float>(max_head * (opt.replicate_lm_head ? sample_vocab : vocab));
        result = mem.get<int64_t>(max_head);
        send = mem.get<std::byte>(128 * m);
        recv = mem.get<std::byte>(opt.device_ids.size() * 128 * m);
        if (opt.engram_prefetch) {
            engram_e = mem.get<BFloat>(size_t(m) * 6144);
            engram_kv[0] = mem.get<BFloat>(size_t(m) * 25600);
            engram_kv[1] = mem.get<BFloat>(size_t(std::min(m, batch_rows)) * 25600);
        }
        return mem.cursor;
    }
};
} // namespace hdlab::dsv41
