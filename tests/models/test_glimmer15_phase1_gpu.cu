// Opt-in SM80/86 certification. No checkpoint or external oracle required.
// Compile the driver and its private fixture in one CUDA translation unit
// so the fixture can inspect resident pages without exporting a debug ABI.
#include "models/muse_glimmer15/glimmer15_driver.cu"
#include "../core/check.hpp"

using namespace hdlab;
using namespace hdlab::glimmer15;
using BF = __nv_bfloat16;

static void geometry() {
    static_assert(attention_splits(28, 32, 1) == 1);
    static_assert(attention_splits(46, 32, 1) == 2);
    static_assert(attention_splits(84, 32, 1) == 3);
    static_assert(attention_splits(108, 32, 1) == 4);
    static_assert(attention_splits(128, 32, 1) == 4);
    static_assert(attention_splits(170, 32, 1) == 4);
    static_assert(attention_splits(170, 32, 1, 16) == 6);
    static_assert(attention_splits(170, 32, 2, 16) == 3);
    ModelConfig target;
    target.num_attention_heads = 32;
    target.num_key_value_heads = 2;
    target.head_dim = 128;
    target.kv_format = KvFormat::RhtInt8Kv;
    for (unsigned rows : {0u, 32u, 64u, 256u}) {
        const LinearScratch scratch(target, 256, qlinear::QuantKind::FractionalQ4, 28, rows);
        const unsigned limit = !rows ? 1 : rows <= 64 ? 16 : 8;
        CHECK(scratch.decode_split_limit == 1);
        CHECK(scratch.verify_tc_split_limit == limit);
        CHECK(scratch.split_bytes == std::max(16u, rows) * 32 * limit * sizeof(AttentionPartial));
    }
    for (unsigned sms : {82u, 97u}) {
        const LinearScratch scratch(target, 256, qlinear::QuantKind::FractionalQ4, sms, 64);
        CHECK(scratch.decode_split_limit == (sms == 82 ? 3 : 4));
        CHECK(scratch.verify_tc_split_limit == 16);
    }
    DFlash2Config cfg;
    cfg.hidden_size = 6656;
    cfg.num_hidden_layers = 3;
    cfg.intermediate_size = 9984;
    cfg.num_attention_heads = 32;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 202048;
    cfg.target_layer_ids = cfg.capture_layer_zero = {1, 13, 25, 37, 49};
    CHECK(cfg.valid_fitq_geometry());
    CHECK(cfg.kv_ring_bytes_per_slot(cfg.ring_capacity(0)) == 6ull * 2064 * 8 * 132);
    for (unsigned width : {0u, 9983u, 9985u}) {
        cfg.intermediate_size = width;
        CHECK(!cfg.valid_fitq_geometry());
    }
    cfg.intermediate_size = 19968;
    for (unsigned layers : {0u, 6u}) {
        cfg.num_hidden_layers = layers;
        CHECK(!cfg.valid_fitq_geometry());
    }
    cfg.num_hidden_layers = 5;
    CHECK(cfg.valid_fitq_geometry());
    cfg.target_layer_ids.pop_back();
    CHECK(!cfg.valid_fitq_geometry());
    for (unsigned start : {0u, 2111u, 2112u, 64567u}) {
        KvSpans spans(start, 2112, nullptr);
        for (unsigned j = 0; j < 2112; ++j) CHECK(spans.physical(start+j) == (start+j) % 2112);
    }
}

struct Fixture {
    std::vector<void*> allocations;
    template<class T> T* array(size_t n) {
        T* p{};
        CHECK(cudaMallocManaged(&p, n * sizeof(T)) == cudaSuccess);
        allocations.push_back(p);
        return p;
    }
    ~Fixture() {
        for (auto p : allocations) CHECK(cudaFree(p) == cudaSuccess);
    }
    BF* activation(size_t n) {
        auto p = array<BF>(n);
        for (size_t i = 0; i < n; ++i) p[i] = __float2bfloat16((int(i * 7919 % 2039) - 1019) / 1024.f);
        return p;
    }
    qlinear::Weight matrix(unsigned n, unsigned k, unsigned seed, fitq10::Code code = fitq10::Code::t4) {
        qlinear::Weight result{};
        result.kind = qlinear::QuantKind::Fitq10;
        auto& w = result.fitq.w;
        w.layout = {n, k, code};
        w.rot_in = 512;
        w.rot_out = 1;
        w.g = 0.001f;
        auto data = array<uint8_t>(w.bytes());
        for (size_t j = 0; j < w.layout.bytes(); ++j) {
            seed = seed * 1664525u + 1013904223u;
            data[j] = seed >> 24;
        }
        std::fill_n(reinterpret_cast<uint16_t*>(data + w.layout.bytes()), n, uint16_t(0x3c00));
        std::memset(data + w.in_offset(), 0x59, w.bytes() - w.in_offset());
        w.data = data;
        return result;
    }
    qlinear::Context context() {
        qlinear::Context c{};
        c.sms = fitq10::sm80::decode_sms();
        c.fitq_in_elems = c.fitq_out_elems = 1 << 20;
        c.fitq_in = array<float>(c.fitq_in_elems);
        c.fitq_out = array<float>(c.fitq_out_elems);
        c.fitq_ws_bytes = 32 << 20;
        c.fitq_ws = array<uint8_t>(c.fitq_ws_bytes);
        return c;
    }
};

static void mixed_geometry() {
    using fitq10::Code;
    LayerWeights lw{};
    auto& q = lw.q_proj.fitq.w;
    q.layout = {4096, 6656, Code::t2};
    q.rot_in = 512;
    q.rot_out = 1;
    lw.gate_attn = lw.k_proj = lw.v_proj = lw.q_proj;
    CHECK(qkvg_fused_ok(lw, 512, false));
    auto& k = lw.k_proj.fitq.w;
    k.layout = {256, 6656, Code::t4};
    lw.v_proj = lw.k_proj;
    for (unsigned rows = 1; rows <= 32; ++rows) {
        CHECK(qkvg_fused_ok(lw, rows, true));
        CHECK(!qkvg_fused_ok(lw, rows, false));
    }
    CHECK(!qkvg_fused_ok(lw, 33, true));
    k.sign_in_digest[7] = 1;
    CHECK(!qkvg_fused_ok(lw, 1, true));
    k.sign_in_digest[7] = 0;
    k.rot_in = 256;
    CHECK(!qkvg_fused_ok(lw, 1, true));
    k.rot_in = 512;
    k.rot_out = 256;
    CHECK(!qkvg_fused_ok(lw, 1, true));
    k.rot_out = 1;
    k.layout.rows = 192;
    CHECK(!qkvg_fused_ok(lw, 1, true));
    k.layout.rows = 128 * 62;
    CHECK(qkvg_fused_ok(lw, 16, true));
    CHECK(!qkvg_fused_ok(lw, 24, true)); // 128 chunks select T=32.
    k.layout.code = Code::t2p5;
    CHECK(!qkvg_fused_ok(lw, 1, true));
}

#if HDLAB_FAST_FMAD
static void mixed_prenorm(fitq10::Code code) {
    Fixture f;
    auto c = f.context();
    c.fitq_out = nullptr; // Fast production arenas need direct BF16.
    constexpr unsigned h = 6656, max_rows = 32, id = 17;
    const qlinear::Weight w[]{f.matrix(4096, h, 7, code), f.matrix(256, h, 8),
                              f.matrix(256, h, 9), f.matrix(4096, h, 10, code)};
    const qlinear::Weight qg[]{w[0], w[3]};
    BF* out[4], *ref[4];
    for (unsigned i = 0; i < 4; ++i) {
        out[i] = f.array<BF>(max_rows * w[i].N());
        ref[i] = f.array<BF>(max_rows * w[i].N());
    }
    BF* qg_ref[]{ref[0], ref[3]};
    const auto initial = f.activation(h * max_rows), proj = f.activation(h * max_rows);
    const auto hidden = f.array<BF>(h * max_rows), post = f.activation(h), pre = f.activation(h);
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    for (unsigned rows : {1u, 6u, 8u, 12u, 16u, 17u, 20u, 24u, 32u}) {
        c.sms = rows == 1 ? 28 : 108;
        const auto plan = c.plan_fitq_input(st, w, out, 4, rows, h, id);
        CHECK(plan.ok && plan.splits == (rows == 1 ? 1 : rows <= 16 ? 4 : 2));
        std::memcpy(hidden, initial, rows * h * sizeof(BF));
        fitq_kernels::decode_res_prenorm_kernel<false><<<rows, norm_threads, 0, st>>>(
            c.fitq_in, hidden, proj, post, pre, h, 1e-5f, 1e-5f);
        CHECK(c.linear_fitq_group(st, qg, qg_ref, 2, nullptr, rows, id));
        CHECK(c.linear_fitq_group(st, w + 1, ref + 1, 2, nullptr, rows, id + 4));
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);

        const auto& q = w[0].fitq.w;
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        fitq_kernels::decode_res_prenorm_kernel<true><<<rows, norm_threads, h * sizeof(float), st>>>(
            nullptr, hidden, proj, post, pre, h, 1e-5f, 1e-5f, plan, q.rot_in, q.data + q.in_offset());
        CHECK(c.linear_fitq_group(st, w, out, 4, nullptr, rows, id, plan.splits));
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess);
        size_t nodes{};
        CHECK(cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 2);
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        for (unsigned replay = 0; replay < 2; ++replay) {
            std::memcpy(hidden, initial, rows * h * sizeof(BF));
            std::memset(c.fitq_ws, 0xa5, 2 << 20);
            for (unsigned i = 0; i < 4; ++i) std::memset(out[i], 0xff, rows * w[i].N() * sizeof(BF));
            CHECK(cudaGraphLaunch(exec, st) == cudaSuccess);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess);
            for (unsigned i = 0; i < 4; ++i)
                CHECK(!std::memcmp(out[i], ref[i], rows * w[i].N() * sizeof(BF)));
        }
        CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
        CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    }
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
}
#endif

// Bind small resident weights to the actual 52-layer forward loop. Compare
// all cache bytes, including the unused part of each page, after each pass.
namespace hdlab::glimmer15 {
struct DriverFixture {
    static void verify_tc_attention();
    static void run() {
        Fixture f;
        Driver::Impl b;
        constexpr unsigned h = 2048, rows = 17, layers = 52;
        auto& cfg = b.cfg;
        cfg.quant_kind = qlinear::QuantKind::Fitq10;
        cfg.num_hidden_layers = layers;
        cfg.hidden_size = cfg.vocab_size = h;
        cfg.intermediate_size = h * 2;
        cfg.num_attention_heads = h / 128;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 128;
        cfg.sliding_window = 32;
        b.lctx = f.context();
#if HDLAB_FAST_FMAD
        b.lctx.fitq_out_elems = 0;
        b.lctx.sms = 108;
#endif
        b.sms = b.lctx.sms;
        b.decode_split_limit = 4;
        b.partials = f.array<AttentionPartial>(rows * cfg.num_attention_heads * b.decode_split_limit);
        b.embed_w.kind = qlinear::QuantKind::Bf16;
        b.embed_w.bf16 = {reinterpret_cast<uint16_t*>(f.activation(h * h)), h, h};
        b.lm_head_w = f.matrix(h, h, 101);
        auto norm = f.activation(h);
        b.final_norm = norm;
        LayerWeights lw{};
        lw.input_norm = lw.post_attn_norm = lw.pre_ffn_norm = lw.post_ffn_norm = norm;
        lw.q_proj = f.matrix(h, h, 12);
        lw.gate_attn = f.matrix(h, h, 23);
        lw.k_proj = f.matrix(128, h, 34);
        lw.v_proj = f.matrix(128, h, 45);
        lw.o_proj = f.matrix(h, h, 56);
        lw.mlp_gate = lw.mlp_up = lw.mlp_down = f.matrix(h, h, 67);
        b.layers.assign(layers, lw);
        b.layers[3].k_proj = f.matrix(128, h, 33, fitq10::Code::t2);
        b.layers[3].v_proj = f.matrix(128, h, 44, fitq10::Code::t2);
        b.layers.back().q_proj = f.matrix(h, h, 53, fitq10::Code::t2);
        b.layers.back().gate_attn = f.matrix(h, h, 54, fitq10::Code::t2);
        b.layers[1].mlp_gate = b.layers[1].mlp_up = f.matrix(h * 2, h, 78);
        b.layers[1].mlp_down = f.matrix(h, h * 2, 89);
        for (unsigned l = 0; l < layers; ++l) {
            const bool sliding = l % 4 != 3;
            cfg.is_sliding.push_back(sliding);
            cfg.layer_rope.push_back(sliding ? cfg.rope_theta : 0.f);
            cfg.sliding_idx.push_back(sliding ? int(cfg.num_sliding_layers++) : -1);
            cfg.global_idx.push_back(sliding ? -1 : int(cfg.num_global_layers++));
        }
        b.swa_capacity = 64;
        b.max_pages_per_slot = 1;
        b.swa_layer_stride_elems = b.swa_slot_stride_elems = b.global_layer_stride_elems = sizeof(TargetPage) / 2;
        b.global_page_stride_elems = 2 * cfg.num_global_layers * b.global_layer_stride_elems;
        b.d_page_tables = f.array<int32_t>(1);
        b.d_page_tables[0] = 0;
        b.d_hidden = f.array<BF>(rows * h);
        b.d_norm = f.array<BF>(rows * h);
        b.d_proj_out = b.d_norm;
        b.d_q = f.array<BF>(rows * h);
        b.d_gate = f.array<BF>(rows * h);
        b.d_k = f.array<BF>(rows * 128);
        b.d_v = f.array<BF>(rows * 128);
        b.d_mlp_gate = f.array<BF>(rows * h * 2);
        b.d_mlp_up = f.array<BF>(rows * h * 2);
        b.d_logits = f.array<float>(rows * h);
        b.d_greedy_out = f.array<int32_t>(rows);
        b.d_greedy_val = f.array<float>(rows);
        b.d_positions = f.array<unsigned>(rows);
        b.d_slot_ids = f.array<unsigned>(rows);
        b.d_token_ids = f.array<int32_t>(rows);
        auto mask = f.array<VerifyRow>(rows);
        for (unsigned j = 0; j < rows; ++j) {
            b.d_positions[j] = j;
            b.d_slot_ids[j] = 0;
            b.d_token_ids[j] = j + 10;
            mask[j] = {0, (2u << j) - 1, j};
        }
        constexpr size_t bytes = layers * 2 * sizeof(TargetPage);
        auto cache = f.array<BF>(bytes / 2);
        b.global_kv_base = cache;
        b.swa_kv_base = cache + b.global_page_stride_elems;
        std::vector<uint8_t> expected(bytes);
        std::string error;
        auto compare_cache = [&](unsigned n) {
            for (bool headless : {false, true}) {
                CHECK(cudaMemset(cache, 0x55, bytes) == cudaSuccess);
                CHECK(b.run_forward_eager(n, nullptr, headless ? 0 : n, true, &error));
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                if (!headless) std::memcpy(expected.data(), cache, bytes);
                else CHECK(!std::memcmp(expected.data(), cache, bytes));
            }
        };
        for (unsigned n : {1u, 8u, rows}) compare_cache(n);
        // Include downstream projection, MLP and LM head rounding in the oracle.
#if HDLAB_FAST_FMAD
        const auto& mixed = b.layers[3];
        const qlinear::Weight weights[]{mixed.q_proj, mixed.k_proj, mixed.v_proj, mixed.gate_attn};
        BF* outputs[]{b.d_q, b.d_k, b.d_v, b.d_gate};
        CHECK(qkvg_fused_ok(mixed, rows, true));
        const auto plan = b.lctx.plan_fitq_input(nullptr, weights, outputs, 4, rows, h, 3 * 16 + 1);
        CHECK(plan.ok && plan.splits == 2 && plan.num_cnt == 68);
#endif
        constexpr unsigned chain = rows;
        CHECK(b.run_forward_eager(chain, nullptr, chain, true, &error, mask));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<float> verified(b.d_logits, b.d_logits + chain * h);
        // Capture the real forward loop with a verify bucket but no draft taps.
        CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess);
        b.draft.loaded = true;
        b.draft.cfg.capture_layer_zero.clear();
        b.d_verify_rows = mask;
        b.verify_slot_limit = 1;
        b.draft_limit = chain - 1;
        b.max_logit_rows = chain;
        CHECK(b.prepare_decode_graphs(&error));
        CHECK(b.decode_graphs[1] && b.verify_graphs.size() > chain && b.verify_graphs[chain]);
        b.sealed = true;
        for (unsigned n : {8u, chain}) {
            CHECK(b.verify_graphs[n]);
            CHECK(cudaMemsetAsync(cache, 0, bytes, b.stream) == cudaSuccess);
            CHECK(cudaMemsetAsync(b.d_logits, 0xff, n * h * sizeof(float), b.stream) == cudaSuccess);
            CHECK(cudaGraphLaunch(b.verify_graphs[n], b.stream) == cudaSuccess);
            CHECK(cudaStreamSynchronize(b.stream) == cudaSuccess);
            CHECK(!std::memcmp(verified.data(), b.d_logits, n * h * sizeof(float)));
        }
        CHECK(b.post_seal_allocs == 0);
        b.sealed = false;
        b.draft.loaded = false;
        b.destroy_graphs();
        CHECK(cudaStreamDestroy(b.stream) == cudaSuccess);
        b.stream = nullptr;
        CHECK(cudaMemset(cache, 0, bytes) == cudaSuccess);
        for (unsigned j = 0; j < chain; ++j) {
            b.d_positions[0] = j;
            b.d_token_ids[0] = j + 10;
            CHECK(b.run_forward_eager(1, nullptr, 1, true, &error));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(!std::memcmp(verified.data() + j * h, b.d_logits, h * sizeof(float)));
        }
        b.d_positions[0] = 0;
        b.d_token_ids[0] = 10;
        cfg.quant_kind = qlinear::QuantKind::Bf16;
        b.d_attn_out = f.array<BF>(rows * h);
        b.d_proj_out = f.array<BF>(rows * h);
        b.d_mlp_act = f.array<BF>(rows * h);
        lw.q_proj = lw.gate_attn = lw.o_proj = b.lm_head_w = b.embed_w;
        lw.mlp_gate = lw.mlp_up = lw.mlp_down = b.embed_w;
        lw.k_proj = lw.v_proj = b.embed_w;
        lw.k_proj.bf16.N = lw.v_proj.bf16.N = 128;
        b.layers.assign(layers, lw);
        for (unsigned n : {1u, 8u, rows}) compare_cache(n);
    }
};
} // namespace hdlab::glimmer15

static void kv_parity() {
    Fixture f;
    auto c = f.context();
    constexpr unsigned h = 6656, heads = 32, kv = 2, rows = 17;
    const auto x = f.activation(rows * h), norm = f.activation(h);
    const qlinear::Weight w[]{f.matrix(heads * 128, h, 1), f.matrix(kv * 128, h, 2),
                              f.matrix(kv * 128, h, 3), f.matrix(heads * 128, h, 4)};
    BF* out[]{f.array<BF>(rows * heads * 128), f.array<BF>(rows * kv * 128),
              f.array<BF>(rows * kv * 128), f.array<BF>(rows * heads * 128)};
    auto pos = f.array<unsigned>(rows), slots = f.array<unsigned>(rows);
    auto tables = f.array<int32_t>(3);
    tables[0] = 2; tables[1] = 0; tables[2] = 1;
    for (unsigned i = 0; i < rows; ++i) { pos[i] = 121 + i; slots[i] = 0; }
    for (bool ring : {false, true}) {
        constexpr size_t page = kv * sizeof(TargetPage) / 2;
        const size_t stride = ring ? 2 * page : page;
        const size_t elems = ring ? 4 * page : 6 * page;
        BF* pool[]{f.array<BF>(elems), f.array<BF>(elems)};
        for (unsigned only = 0; only <= 1; ++only) {
            CHECK(cudaMemset(pool[only], 0x55, elems * 2) == cudaSuccess);
            for (unsigned j : {1u, 2u}) CHECK(cudaMemset(out[j], only, rows * kv * 256) == cudaSuccess);
            fitq_kernels::rmsnorm_centered_kernel<false, float><<<rows, 256>>>(
                c.fitq_in, nullptr, x, norm, rows, h, 1e-5f);
            CHECK(c.linear_fitq_group<BF>(nullptr, w + only, out + only, only ? 2 : 4, nullptr, rows, 51 * 16 + 1));
            const unsigned q = only ? 0 : heads;
            qk_norm_rope_store_kv_kernel<false, true><<<(rows * (q + kv) + 7) / 8, 256>>>(
                out[0], out[1], out[2], pos, slots, ring ? nullptr : tables, pool[only],
                rows, q, kv, 128, 1e-5f, 1.f, ring ? 500000.f : 0.f, ring, ring ? 128 : 3,
                stride, 2 * page);
        }
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(!std::memcmp(pool[0], pool[1], elems * 2));
        CHECK(reinterpret_cast<TargetPage*>(pool[0])[0].scale[0] != 0.f);
    }
}

static void attention() {
    Fixture f;
    constexpr unsigned rows = 16, heads = 2, limit = 4, pages = 66, width = heads * 128;
    auto pool = f.array<TargetPage>(pages * 2);
    auto table = f.array<int32_t>(pages);
    for (unsigned i = 0; i < pages; ++i) table[i] = pages - 1 - i;
    for (unsigned p = 0; p < 2 * pages; ++p) {
        for (unsigned t = 0; t < 64; ++t) {
            pool[p].scale[t] = (1 + (t * 7 + p) % 13) / 1024.f;
            for (unsigned j = 0; j < 128; ++j)
                pool[p].data[t][j] = int((j * 173 + p * 73 + t * 137) % 255) - 127;
        }
    }
    auto q = f.activation(rows * width), gate = f.activation(rows * width);
    auto pos = f.array<unsigned>(rows), slots = f.array<unsigned>(rows);
    auto mask = f.array<VerifyRow>(rows);
    auto reference = f.array<float>(rows * width), actual = f.array<float>(rows * width);
    auto partial = f.array<AttentionPartial>(rows * heads * limit);
    for (unsigned mode : {0u, 1u, 2u}) {
        const unsigned cap = mode == 2 ? 2112 : pages * 64;
        const uint64_t plane = pages * sizeof(TargetPage) / 2;
        RhtAttention a{q, gate, reinterpret_cast<BF*>(pool), pos, slots, mode ? nullptr : table,
                       heads, 1, mode ? cap : pages, mode ? 2048u : 0u, plane,
                       mode ? plane : sizeof(TargetPage) / 2, 0.0883883476f, mask};
        for (unsigned length : {17u, 64u, 129u, 1024u, 2048u, 4096u}) {
            for (unsigned k = 1; k <= 15; ++k) {
                for (unsigned i = 0; i < rows; ++i) {
                    pos[i] = i <= k ? (mode == 2 ? cap : 0) + length - 1 + i : UINT32_MAX;
                    slots[i] = 0;
                    mask[i] = {0, (2u << i) - 1, pos[i]};
                }
                for (unsigned i = 0; i <= k; ++i) {
                    auto d = a;
                    d.q += i * width; d.gate += i * width;
                    d.positions += i; d.slots += i; d.verify = nullptr;
                    auto out = reference + i * width;
                    rht_attention_kernel<true, false, float><<<dim3(heads, 1, limit), 128>>>(d, out, partial);
                    merge_rht_kernel<float><<<1, 128>>>(partial, d, out, limit);
                }
                CHECK(cudaMemset(partial, 0xff, rows * heads * limit * sizeof(*partial)) == cudaSuccess);
                const dim3 grid(heads, rows, limit);
                rht_verify4_kernel<<<grid, 512>>>(a, partial);
                rht_attention_kernel<true, true, float, false, false, true><<<grid, 128>>>(a, actual, partial);
                merge_rht_kernel<float><<<dim3(1, rows), 128>>>(partial, a, actual, limit);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(!std::memcmp(reference, actual, (k + 1) * width * sizeof(float)));
                for (unsigned i = 0; i < rows * width; ++i)
                    CHECK(i < (k + 1) * width ? std::isfinite(actual[i]) : actual[i] == 0.f);
            }
        }
    }
}

void DriverFixture::verify_tc_attention() {
    Fixture f;
    constexpr unsigned heads = 32, kv = 2, width = heads * 128, max_rows = 24;
    constexpr unsigned pages = 257, slots = 3, plane_pages = slots * pages * kv;
    constexpr size_t page = sizeof(TargetPage) / sizeof(BF);
    auto pool = f.array<TargetPage>(2 * plane_pages);
    auto table = f.array<int32_t>(slots * pages);
    for (unsigned i = 0; i < slots * pages; ++i) table[i] = slots * pages - 1 - i;
    uint32_t seed = 12345;
    for (unsigned p = 0; p < 2 * plane_pages; ++p) {
        for (unsigned t = 0; t < 64; ++t) {
            pool[p].scale[t] = (4 + (p + t) % 5) / 1024.f;
            for (auto& code : pool[p].data[t]) {
                seed = seed * 1664525u + 1013904223u;
                code = int(seed >> 24) - 128;
            }
        }
    }
    auto q = f.activation(max_rows * width), gate = f.activation(max_rows * width);
    auto pos = f.array<unsigned>(max_rows), slot = f.array<unsigned>(max_rows);
    auto mask = f.array<VerifyRow>(max_rows);
    auto partials = f.array<AttentionPartial>(max_rows * heads * 16);
    auto reference = f.array<float>(max_rows * width);
    auto fp = f.array<float>(max_rows * width);
    auto bf = f.array<BF>(max_rows * width);
    Driver::Impl b;
    auto& stream = b.stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    double worst_rel_l2 = 0;
    auto compare = [&](auto* out, unsigned rows) {
        for (unsigned r = 0; r < rows; ++r) {
            double dot = 0, xx = 0, yy = 0, err2 = 0;
            float max_err = 0;
            for (unsigned j = r * width; j < (r + 1) * width; ++j) {
                const float x = reference[j], y = float(out[j]);
                CHECK(std::isfinite(x) && std::isfinite(y));
                if (pos[r] == UINT32_MAX) CHECK(x == 0.f && y == 0.f);
                max_err = std::max(max_err, std::abs(x - y));
                dot += double(x) * y;
                xx += double(x) * x;
                yy += double(y) * y;
                err2 += double(x - y) * (x - y);
            }
            if (pos[r] == UINT32_MAX) continue;
            const double norm = std::sqrt(xx);
            const double rel_l2 = std::sqrt(err2) / (norm > 1e-6f ? norm : 1.0);
            worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
            CHECK(rel_l2 <= 0.015f);
            CHECK(max_err <= 0.025f);
            CHECK(dot / std::sqrt(xx * yy) >= 0.9999);
        }
    };
    auto chain = [&](unsigned first, unsigned count, unsigned id, unsigned start) {
        for (unsigned i = 0; i < count; ++i) {
            pos[first + i] = start + i;
            slot[first + i] = id;
            mask[first + i] = {first, (2u << i) - 1, start + i};
        }
    };
    b.sms = 28;
    b.cfg.num_attention_heads = heads;
    b.cfg.num_key_value_heads = kv;
    b.cfg.head_dim = 128;
    b.cfg.kv_format = KvFormat::RhtInt8Kv;
    b.opts.exec_mode = ExecMode::Fast;
    const LinearScratch scratch(b.cfg, 256, qlinear::QuantKind::FractionalQ4, b.sms, 64);
    b.decode_split_limit = scratch.decode_split_limit;
    b.verify_tc_split_limit = scratch.verify_tc_split_limit;
    CHECK(b.verify_rows.allocate(64));
    b.partials = partials;
    b.d_q = q;
    b.d_gate = gate;
    b.d_positions = pos;
    b.d_slot_ids = slot;
    b.d_page_tables = table;
    b.max_pages_per_slot = pages;
    b.global_layer_stride_elems = plane_pages * page;
    b.global_page_stride_elems = kv * page;
    constexpr unsigned batch = 8;
    constexpr size_t bytes = batch * width * sizeof(float);
    auto dispatch = [&](unsigned rows, float* out, const VerifyRow* verify) {
        b.launch_rht_attention(rows, false, reinterpret_cast<BF*>(pool), out, 0.0883883476f,
                               true, b.decode_split_limit, verify);
    };
    // Check the actual first kernel geometry as well as its output. A silent
    // FP32 fallback would otherwise satisfy every TC accuracy bound.
    auto check_dispatch = [&](unsigned grid_x, unsigned grid_z, unsigned threads) {
        CHECK(cudaMemsetAsync(fp, 0xff, bytes, stream) == cudaSuccess);
        cudaGraph_t graph{};
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
        dispatch(batch, fp, mask);
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        cudaGraphNode_t root{};
        size_t count = 1;
        CHECK(cudaGraphGetRootNodes(graph, &root, &count) == cudaSuccess && count == 1);
        cudaKernelNodeParams params{};
        CHECK(cudaGraphKernelNodeGetParams(root, &params) == cudaSuccess);
        CHECK(params.gridDim.x == grid_x && params.gridDim.y == batch && params.gridDim.z == grid_z);
        CHECK(params.blockDim.x == threads);
        cudaGraphExec_t exec{};
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
        CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    };
    for (unsigned start : {128u, 4096u}) {
        chain(0, batch, 1, start);
        dispatch(batch, reference, nullptr);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        check_dispatch(heads / 16, 16, 256);
        compare(fp, batch);

        b.use_verify_tc = false;
        check_dispatch(heads, 1, 512);
        CHECK(!std::memcmp(reference, fp, bytes));
        b.use_verify_tc = true;
        b.opts.exec_mode = ExecMode::Strict;
        check_dispatch(heads, 1, 128);
        CHECK(!std::memcmp(reference, fp, bytes));
        b.opts.exec_mode = ExecMode::Fast;
        b.rht_gqa = true;
        check_dispatch(heads / 8, 1, 512);
        CHECK(!std::memcmp(reference, fp, bytes));
        b.opt_decode = false;
        // Make ignoring splits == 0 observable even on a one-split device.
        b.decode_split_limit = attention_splits(82, heads, 1, 4);
        CHECK(cudaMemsetAsync(fp, 0xff, bytes, stream) == cudaSuccess);
        dispatch(1, fp, nullptr);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(!std::memcmp(reference, fp, width * sizeof(float)));
        b.rht_gqa = false;
        dispatch(batch, fp, nullptr);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(!std::memcmp(reference, fp, bytes));
        b.opt_decode = true;
        b.decode_split_limit = scratch.decode_split_limit;
    }

    auto run = [&](unsigned rows, unsigned window, unsigned limit, std::initializer_list<unsigned> starts,
                   bool mixed = false) {
        constexpr unsigned ring = 576;
        RhtAttention a{q, gate, reinterpret_cast<BF*>(pool), pos, slot, window ? nullptr : table,
                       heads, kv, window ? ring : pages, window, plane_pages * page,
                       (window ? ring / 64 : 1) * kv * page, 0.0883883476f, mask};
        auto launch = [&] {
            rht_verify_tc_kernel<<<dim3(heads / 16, rows, limit), 128, 0, stream>>>(a, partials);
            merge_rht_kernel<float><<<dim3(heads / 16, rows), 128, 0, stream>>>(partials, a, fp, limit);
            merge_rht_kernel<BF><<<dim3(heads / 16, rows), 128, 0, stream>>>(partials, a, bf, limit);
        };
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
        launch();
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        for (unsigned start : starts) {
            // Reuse the captured graph as the live split count and group leaders change.
            if (mixed) {
                // Move the gaps, change slots and ancestry, and cross both the
                // 32-token split threshold and the 512-token sliding window.
                const unsigned gap = start == 30 ? 4 : 6;
                for (unsigned r = 0; r < rows; ++r) {
                    pos[r] = slot[r] = UINT32_MAX;
                    mask[r] = {UINT32_MAX, 0, UINT32_MAX};
                }
                chain(0, gap, gap == 4 ? 0 : 2, start);
                chain(gap + 2, rows - gap - 2, gap == 4 ? 1 : 0, start == 30 ? 510 : 62);
                mask[gap - 1].word &= ~2u;
            } else if (start != UINT32_MAX) {
                chain(0, rows, 0, start);
            }
            rht_attention_kernel<false, true, float><<<dim3(heads, rows), 128, 0, stream>>>(a, reference, nullptr);
            for (bool replay : {false, true}) {
                CHECK(cudaMemsetAsync(partials, 0xff, rows * heads * limit * sizeof(*partials), stream) == cudaSuccess);
                CHECK(cudaMemsetAsync(fp, 0xff, rows * width * sizeof(float), stream) == cudaSuccess);
                CHECK(cudaMemsetAsync(bf, 0xff, rows * width * sizeof(BF), stream) == cudaSuccess);
                if (replay) CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
                else launch();
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
                compare(fp, rows);
                compare(bf, rows);
            }
        }
        CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
        CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    };
    for (unsigned rows : {6u, 8u, 16u}) {
        run(rows, 0, 16, {19, 30, 62, 511, 4095, 16383});
        run(rows, 512, 16, {510, 574, 1150});
    }
    run(16, 512, 16, {30, 574}, true);
    chain(0, 6, 2, 30);
    chain(6, 7, 0, 4095);
    chain(13, 8, 1, 62);
    for (unsigned r = 21; r < max_rows; ++r) {
        pos[r] = slot[r] = UINT32_MAX;
        mask[r] = {UINT32_MAX, 0, UINT32_MAX};
    }
    run(max_rows, 0, 8, {UINT32_MAX});

    // A sparse branch at position 32 sees only 0, 1 and 32. Its second split
    // (positions 16..31) must contribute zero mass and a finite zero numerator.
    chain(0, 2, 0, 1);
    pos[1] = 32;
    mask[1].kv_pos = 32; // No branch gap. Keep physical and logical positions aligned.
    mask[1].word = 0x80000001u;
    run(2, 0, 16, {UINT32_MAX});
    for (unsigned h = 0; h < heads; ++h) {
        const auto& empty = partials[(16 + 1) * heads + h];
        CHECK(empty.mass == 0.f && empty.max_logit == -1e30f);
        for (auto v : empty.out) CHECK(v.x == 0.f && v.y == 0.f && v.z == 0.f && v.w == 0.f);
    }
    std::printf("RHT TC verify worst per-row rel_l2 = %.9g\n", worst_rel_l2);
}

// Three small real FITQ layers exercise the production graph builder and the
// packed row metadata, including convolution boundaries and selector feedback.
static void proposals() {
    Fixture f;
    auto c = f.context();
    dflash2::DFlash2Engine e;
    auto& cfg = e.cfg;
    constexpr unsigned h = 512, slots = 4, rows = 64, vocab = 512;
    cfg.hidden_size = cfg.intermediate_size = h;
    cfg.quant_kind = qlinear::QuantKind::Fitq10;
    cfg.num_hidden_layers = 3;
    cfg.num_attention_heads = cfg.num_key_value_heads = 4;
    cfg.head_dim = 128;
    cfg.sliding_window = 32;
    cfg.vocab_size = vocab;
    cfg.mask_token_id = vocab - 1;
    e.max_slots = slots;
    e.max_chunk_rows = rows;
    e.ring_cap = cfg.ring_capacity(0);
    e.kv_slot_stride_elems = e.ring_cap * cfg.num_key_value_heads * kv_row_bytes(cfg.kv_format) / 2;
    e.kv_layer_stride_elems = slots * e.kv_slot_stride_elems;
    e.layout(cfg, slots, rows, 0, slots);
    CHECK(cudaMalloc(&e.s_buf, e.bytes) == cudaSuccess);
    e.layout(cfg, slots, rows, 0, slots, e.s_buf);
    CHECK(cudaMemset(e.s_buf, 0, e.bytes) == cudaSuccess);
    e.kv_ring_base = reinterpret_cast<BF*>(e.s_buf);
    CHECK(e.h_input.allocate(e.header_bytes) && e.h_picks.allocate(e.input_rows));
    e.lctx = {nullptr, fitq10::Mode::Fast, c.sms, c.fitq_in, c.fitq_in_elems,
              c.fitq_out, c.fitq_out_elems, c.fitq_ws, c.fitq_ws_bytes};
    auto norm = f.array<BF>(h);
    std::fill_n(norm, h, __float2bfloat16(1.f));
    e.final_norm = norm;
    for (unsigned l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& layer = e.layers.emplace_back();
        layer.input_norm = layer.post_attn_norm = layer.q_norm = layer.k_norm = norm;
        layer.attn_conv_base = layer.mlp_conv_base = f.activation(h * 4);
        layer.attn_conv_proj = layer.mlp_conv_proj = f.matrix(cfg.conv_proj_dim(), h, 5 + l);
        layer.q_proj = f.matrix(h, h, 11 + l);
        layer.k_proj = f.matrix(h, h, 19 + l);
        layer.v_proj = f.matrix(h, h, 25 + l);
        layer.o_proj = f.matrix(h, h, 33 + l);
        layer.mlp_gate = layer.mlp_up = layer.mlp_down = f.matrix(h, h, 44 + l);
    }
    e.sel_proj = f.matrix(cfg.selector_rank, h, 57);
    auto scales = f.array<float>(vocab);
    auto codes = f.array<int8_t>(vocab * cfg.selector_rank);
    std::fill_n(scales, vocab, 1.f / 128);
    for (unsigned i = 0; i < vocab * cfg.selector_rank; ++i) codes[i] = int(i % 99) - 49;
    e.pred_cb8 = e.succ_cb8 = {codes, scales};
    const auto head = f.matrix(vocab, h, 66);
    auto logits = f.array<float>(rows * vocab);
    auto embeddings = f.activation(vocab * h);
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    e.loaded = true;
    std::string error;
    unsigned captures = 0;
    CHECK(e.prepare_graphs(st, head, logits, rows, 15, 0, [&]{ ++captures; }, &error));
    CHECK(captures == 45 && e.graphs.size() == captures);
    unsigned staged = 0;
    auto embed = [&](const int32_t* ids, int32_t* device, unsigned n, BF* dst, size_t bytes) {
        staged = n;
        CHECK(cudaMemcpyAsync(device, ids, bytes ? bytes : n * sizeof(int32_t),
                              cudaMemcpyHostToDevice, st) == cudaSuccess);
        bf16_lin::launch_embed_lookup(st, {reinterpret_cast<uint16_t*>(embeddings), vocab, h}, device, n, dst);
        return cudaGetLastError() == cudaSuccess;
    };
    SlotStepDescC desc[slots]{};
    int32_t anchors[slots]{};
    for (unsigned repeat : {0u, 1u, 2u, 3u}) {
        for (unsigned n : {1u, 3u}) {
            for (unsigned k = 1; k <= 15; ++k) {
                for (unsigned j = 0; j < n; ++j) {
                    auto& d = desc[j];
                    d.slot_id = slots - j - 1;
                    d.row_start = j;
                    d.committed_pos = j + repeat;
                    d.draft_k = k;
                    d.sampler.logprobs_requested = (j + repeat) % 2;
                    d.sampler.temperature = repeat < 2 ? 0.f : repeat == 2 ? .7f : 1.f;
                    d.sampler.rng_seed = 371 + j;
                    d.sampler.rng_offset = repeat * 100 + k;
                    anchors[j] = 42 + j + 9 * repeat;
                }
                std::vector<dflash2::DFlash2Engine::ProposalGraph> saved;
                e.graphs.swap(saved);
                if (n == 1) {
                    CHECK(e.propose_block(st, embed, head, logits, rows,
                                          e.proposal_block(desc[0], anchors[0], 0, nullptr, false), &error, nullptr));
                } else {
                    CHECK(e.propose_blocks(st, embed, head, logits, rows, desc, anchors, n, nullptr, false, &error));
                }
                CHECK(staged == n * (k + 1));
                std::vector<dflash2::DraftPick> ref(e.h_picks.data(), e.h_picks.data() + n * k);
                auto distributions = [&] {
                    std::vector<DraftProposal> q(n * k);
                    for (unsigned j = 0; j < n; ++j)
                        CHECK(cudaMemcpy(q.data() + j*k, e.d_proposals + desc[j].slot_id * cfg.max_draft_k(),
                                         k * sizeof(DraftProposal), cudaMemcpyDeviceToHost) == cudaSuccess);
                    return q;
                };
                auto expected = distributions();
                e.graphs.swap(saved);
                CHECK(e.propose_blocks(st, embed, head, logits, rows, desc, anchors, n, nullptr, false, &error));
                if (repeat >= 2) {
                    const auto actual = distributions();
                    CHECK(!std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(DraftProposal)));
                    for (unsigned i = 0; i < n*k; ++i)
                        CHECK(actual[i].chosen_id == ref[i].id && actual[i].chosen_prob > 0);
                }
                CHECK(staged == (n == 1 ? 1 : 4) * (k + 1));
                CHECK(!std::memcmp(ref.data(), e.h_picks.data(), ref.size() * sizeof(ref[0])));
                for (unsigned j = 0; j < n * k; ++j) {
                    CHECK(unsigned(ref[j].id) < vocab && std::isfinite(ref[j].log_confidence));
                    if (!desc[j/k].sampler.logprobs_requested) CHECK(ref[j].log_confidence == 0.f);
                }
            }
        }
    }
    CHECK(captures == 45 && e.graphs.size() == captures);
    e.cleanup();
    CHECK(cudaStreamDestroy(st) == cudaSuccess);
}

int main(int argc, char** argv) {
    geometry();
    mixed_geometry();
    if (argc == 2 && !std::strcmp(argv[1], "--host-only")) return 0;
    CHECK(fitq10::init_sm80() == DispatchStatus::Ok);
#if HDLAB_FAST_FMAD
    mixed_prenorm(fitq10::Code::t2);
    mixed_prenorm(fitq10::Code::t3);
#endif
    DriverFixture::run();
    kv_parity();
    attention();
    DriverFixture::verify_tc_attention();
    proposals();
    std::puts("Glimmer 1.5 Phase 1 parity passed");
}
