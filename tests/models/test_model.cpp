#include "../core/check.hpp"
#include "models/qwen38_fn/qwen38_sm80.cuh"
#include "models/registry.hpp"
#include "abi/manifest.hpp"
#include "models/qwen38_fn/qwen38_live.hpp"
#include "models/qwen38_fn/qwen38_dspark.cuh"
#include "models/qwen38_fn/qwen38_dsampler.cuh"
#include "capabilities/drafter/drafter_suite.hpp"
#include "models/qwen38_fn/qwen38_sha256.hpp"
#include <set>
#include <unistd.h>
#include <algorithm>
#include <vector>
#include <cstring>

using namespace hdlab;
using namespace hdlab::qwen38;
static_assert(sm80_carveout_percent == 75);
static_assert(smem_stride_u32(16) == 20 && smem_stride_u32(20) == 20 &&
              smem_stride_u32(28) == 28 && smem_stride_u32(32) == 36);
static void shard_hashes() {
    auto check = [](std::string_view input, std::string_view expected) {
        Sha256 hash;
        const auto n = input.size()/2;
        hash.update(input.data(),n);
        hash.update(input.data()+n,input.size()-n);
        std::string hex;
        for (auto byte : hash.finish()) {
            hex += "0123456789abcdef"[byte>>4];
            hex += "0123456789abcdef"[byte&15];
        }
        CHECK(hex == expected);
    };
    check("","e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check("abc","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    std::string blocks;
    for (int i = 0; i < 128; ++i) blocks += char(i);
    check(blocks,"471fb943aa23c511f6f72f8d1652d9c880cfa392ad80503120547703e56a2be5");
}
static void layout() {
    CHECK(models::make_driver("qwen38-fn"));
    CHECK(models::make_driver("qwen38-fn",ExecMode::Fast));
    CHECK(!models::make_driver("qwen38-fn",ExecMode(2)));
    CHECK(!models::make_driver("other") && !models::make_driver(""));
    auto c = abi::record<ArenaConfigC>();
    c.bucket_rows = 19;
    c.chunk_tokens = 128;
    c.logits_rows = 4;
    c.n_pm = 3;
    c.n_transit = 2;
    c.pages = 10;
    c.guard_bytes = 1<<20;
    Descriptor d;
    for (auto active : {1u,7u,16u,24u,32u}) {
        c.n_active = active;
        CHECK(d.build(c,1,80*gib));
        auto& m = d.model;
        CHECK(d.valid_layout() && m.S_slot == 118063104 && m.page_bytes == 897024 &&
              m.kv_bytes_per_token == 14016 && !m.vision && !m.drafter);
        CHECK(d.rank.S == uint64_t(active+5)*base_state && !d.rank.C && !d.request.encode &&
              !d.request.propose && !d.request.verify && !d.request.separate_draft_kv);
        CHECK(d.rank.init_peak_bytes+d.rank.G <= d.rank.usable_bytes);
        CHECK(m.tables[0].parts.size() == 2 && d.pinned_tables == 51840248832ULL);
        for (unsigned l = 0; l < 48; ++l) {
            CHECK((m.layer_kinds[l] == LayerKind::SparseFullAttn) == (l%4 == 3));
            if (l%4 == 3) CHECK(m.layers[l].page_offset == l/4*sizeof(QsaPage));
        }
        BundleExtent e;
        CHECK(bundle_extent(m,1,65,2,e));
        CHECK(e.shm_bytes == m.bundle_state_bytes[0]+2*m.bundle_page_bytes[0]);
        CHECK(!bundle_extent(m,1,65,1,e));
    }
    Descriptor compact;
    compact.bf16_state = true;
    CHECK(compact.build(c,1,80*gib) && compact.valid_layout());
    constexpr uint64_t saved = 54ULL << 20;
    CHECK(compact.rank.S_slot + saved == d.rank.S_slot &&
          compact.rank.S + saved*37 == d.rank.S &&
          compact.model.bundle_state_bytes[0] + saved == d.model.bundle_state_bytes[0] &&
          compact.layout_id != d.layout_id);
    for (const auto& part : compact.model.state)
        if (part.kind == StateKind::Recurrent) CHECK(part.bytes == recurrent_bytes/2);
    CHECK(d.table.layer == 1 && d.table.row_count == 320001536 &&
          d.table.prefetch_hints.size() == 1);
    const auto hint = d.table.prefetch_hints.front();
    CHECK(hint.overlap_start_layer == 0 && hint.ready_step_op_index == 1 &&
          hint.prefer_hugepage && hint.mlock_resident);
    CHECK(!d.tree_bytes && !d.journal_bytes &&
          d.dbuf_bytes == 128ULL*10*hidden*4 && d.rank.T >= d.dbuf_bytes);
    const auto fingerprint = d.layout_id;
    d.exec_mode = ExecMode::Fast;
    CHECK(d.build(c,1,80*gib) && d.layout_id != fingerprint);
    auto caps = abi::record<ModelCapsC>();
    auto rank = abi::record<RankCapsC>();
    caps.rank_capacity = 1;
    caps.ranks = &rank;
    CHECK(d.caps(caps,0) && caps.layout_id == d.layout_id);
    d.exec_mode = ExecMode::Strict;
    CHECK(d.build(c,1,80*gib) && d.layout_id == fingerprint);
    c.draft_mask = 4;
    c.max_k = 3;
    c.n_verify_cap = 4;
    CHECK(d.build(c,1,80*gib));
    CHECK(d.journal_bytes == 4*verify_journal_bytes && d.tree_bytes == 24ULL*1024*1024);
    CHECK(verify_journal_bytes == 8ULL*36*(2*16*128+48*128+2*48)*4);
    CHECK(d.rank.T >= d.request.decode+d.tree_bytes+d.journal_bytes);
    c.max_k = 8;
    CHECK(!d.build(c,1,80*gib));
    c.max_k = 3;
    CHECK(d.build(c,1,80*gib));
    CHECK(d.rank.kv_bytes_per_token == 15184 && d.rank.page_bytes == 971776);
    CHECK(d.rank.S_slot >= base_state+7168 && d.rank.S == d.rank.S_slot*41);
    CHECK(d.layout_id != fingerprint);
    c.vision = 1;
    c.max_image_tiles = 8;
    c.max_vision_pixels = 8192;
    CHECK(d.build(c,1,80*gib) && d.model.state.back().kind == StateKind::RopeDelta);
    c.draft_mask = 8;
    c.draft_kv_bytes = 4*gib;
    CHECK(d.build(c,1,80*gib) && d.rank.P == c.pages*897024+d.request.separate_draft_kv);
    ++c.draft_kv_bytes;
    CHECK(!d.build(c,1,80*gib));
    c.draft_kv_bytes = 0;
    c.draft_mask = 5;
    CHECK(!d.build(c,1,80*gib));
    c.draft_mask = 0;
    CHECK(!d.build(c,1,80*gib));
    c.n_verify_cap = 0;
    c.table_mode = 2;
    c.row_cache_bytes = 16*gib;
    CHECK(d.build(c,1,80*gib) && d.pinned_tables == c.row_cache_bytes);
    c.pages = UINT64_MAX;
    CHECK(!d.build(c,1,80*gib));
    CHECK(resolve_role("model.language_model.layers.3.self_attn.q_proj.weight").rotation_group == 1);
    CHECK(resolve_role("model.language_model.layers.1.linear_attn.in_proj_b.weight").format ==
          QuantFormatId::Exact);
    CHECK(resolve_role("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight").host);
    CHECK(resolve_role("model.language_model.layers.1.mlp.experts.gate_up_proj").name == "experts");
    CHECK(resolve_role("model.language_model.embed_tokens.weight").format == QuantFormatId::Int8Row);
    CHECK(resolve_role("lm_head.weight").format == QuantFormatId::Plain8);
    CHECK(resolve_role("mtp.fc_embedding.weight").sidecar);
    CHECK(resolve_role("model.visual.blocks.0.norm1.weight").sidecar);
    CHECK(resolve_role("DRAFT.in.model.visual.blocks.0.attn.qkv").name=="signs");
    CHECK(!resolve_role("DRAFT.in.model.language_model.layers.0.attn.qkv"));
    CHECK(!resolve_role("model.language_model.layers.0.self_attn.k_proj.weight"));
    CHECK(!resolve_role("model.language_model.layers.48.mlp.gate.weight"));
    CHECK(!resolve_role("model.language_model.layers.0.bad.weight"));
    LoaderPlan plan;
    std::array<uint8_t,64> data{};
    uint16_t scales[16]{};
    WeightView w;
    w.rows = w.columns = 16;
    w.blocks = 1;
    w.data = {data.data(),64,0,1,Dtype::U8};
    w.scales = {scales,32,2,2,Dtype::F16};
    constexpr auto q = "model.language_model.layers.3.self_attn.q_proj.weight";
    constexpr auto k = "model.language_model.layers.3.self_attn.k_proj.weight";
    CHECK(plan.place(q,w) == Destination::Device);
    CHECK(plan.compatible_group(resolve_role(q),w,resolve_role(k),w));
    CHECK(plan.place("mtp.fc_embedding.weight",w) == Destination::Reject);
    plan.mtp = true;
    CHECK(plan.place("mtp.fc_embedding.weight",w) == Destination::ExternalMtp);
    w.data.bytes = 1;
    CHECK(plan.place(q,w) == Destination::Reject);
}
static void quantizer_overrides() {
    using Format = QuantFormatId;
    using fitq10::Code;
    const auto expert = resolve_role("model.language_model.layers.3.mlp.experts.0.gate_up");
    const auto mtp = resolve_role("mtp.layers.0.mlp.experts.0.down");
    const auto router = resolve_role("model.language_model.layers.3.mlp.gate.weight");
    const auto shared = resolve_role("model.language_model.layers.3.mlp.shared_expert_gate.weight");
    uint16_t data[256]{}, scales[16]{};
    WeightView w;
    w.rows = w.columns = 16;
    w.format = Format::Exact;
    w.data = {data,sizeof(data),32,2,Dtype::Bf16};
    CHECK(!accepts(expert,w) && !accepts(mtp,w));
    for (auto suffix : {"mlp.shared_expert.up_proj.weight","attn_hyper_connection.input_mix_weight_down.weight",
                        "mlp_hyper_connection.input_mix_weight_up.weight","self_attn.k_proj.weight",
                        "self_attn.v_proj.weight","self_attn.indexer.index_qk_proj.weight"}) {
        auto role = resolve_role(std::string("model.language_model.layers.3.")+suffix);
        CHECK(accepts(role,w));
        auto bad = w;
        --bad.data.bytes;
        CHECK(!accepts(role,bad));
        bad.data.dtype = Dtype::U8;
        CHECK(!accepts(role,bad));
    }
    CHECK(accepts(router,w) && accepts(shared,w));
    data[0] = data[1] = data[2] = quant::to_bf16(1.f);
    const float x[16] = {1.f,0x1p-12f,-1.f};
    Tensor gate{.raw=reinterpret_cast<const uint8_t*>(data),.type=w.data.dtype,.rows=16,.cols=16};
    CHECK(gate.dot(x,0) == 0x1p-12f);
    w.data.dtype = Dtype::F16;
    CHECK(accepts(router,w));
    float fp32[256]{};
    w.data = {fp32,sizeof(fp32),64,4,Dtype::F32};
    CHECK(accepts(router,w) && accepts(shared,w));
    w.data.dtype = Dtype::U8;
    CHECK(!accepts(router,w));
    w.scales = {scales,sizeof(scales),2,2,Dtype::F16};
    auto dense = resolve_role("model.language_model.layers.1.ple.key_proj.weight");
    for (auto code : {Code::t3,Code::t3p5,Code::t4,Code::t5,Code::t6,Code::plain8}) {
        const bool plain = code == Code::plain8;
        w.format = plain ? Format::Plain8 : Format::FitqPacked;
        w.code = uint32_t(code);
        const auto bytes = 4ULL*fitq10::tile_words(code);
        w.data = {data,bytes,plain ? 16 : bytes,2,plain ? Dtype::U8 : Dtype::U32};
        CHECK(accepts(dense,w) && accepts(expert,w) && accepts(mtp,w));
        CHECK(!accepts(router,w));
    }
}
static void routing() {
    for (unsigned n : {1,409,410}) {
        std::vector<float> scores(n*experts);
        std::vector<Route> routes(n*top_k);
        scores[experts-1] = 2;
        CHECK(route(scores,routes));
        CHECK(routes[0].expert == 511 && routes[1].expert == 0);
        CHECK(std::abs(routes[0].weight-std::exp(2.f)/(std::exp(2.f)+9)) < 1e-6);
        for (unsigned i = 0; i < n; ++i) {
            float mass = 0;
            for (unsigned k = 0; k < top_k; ++k) {
                const auto& r = routes[top_k*i+k];
                if (i) CHECK(r.expert == k);
                CHECK(r.output_order == i*top_k+k && r.row == i);
                mass += r.weight;
            }
            CHECK(std::abs(mass-1.f) < 1e-6f);
        }
        scores.back() = NAN;
        CHECK(!route(scores,routes));
    }
    const float weights[] = {1.f,1.00000012f}, input[] = {-1.f,.99999988f};
    CHECK(router_dot(input,weights,2) == std::fma(input[1],weights[1],-1.f));
    CHECK(router_dot(input,weights,2) < 0);
    // Non-associative values catch arbitrary expert / launch order.
    float dbuf[2*top_k*3]{}, combined[6];
    for (unsigned r = 0; r < 2; ++r) for (unsigned j = 0; j < 3; ++j) {
        auto base = r*top_k*3+j;
        dbuf[base] = 1e20f;
        dbuf[base+3] = -1e20f;
        dbuf[base+9*3] = float(1+r*3+j);
    }
    CHECK(moe_combine(dbuf,combined,3));
    for (unsigned i = 0; i < 6; ++i) CHECK(combined[i] == i+1);
    CHECK(!moe_combine({dbuf,59},combined,3));
    float x[] = {0,2,4,6}, gate[4]{}, out[1];
    CHECK(hc_mix(x,gate,out) && out[0] == 1.5f);
    CHECK(hc_inject(x,gate,out) && x[0] == 1.5f && x[3] == 7.5f);
    float channels[] = {1,1,1,1,1,1,1,1}, mix[] = {0,2,0,2,0,2,0,2}, both[2];
    CHECK(hc_mix(channels,mix,both) && both[0] == .5f && both[1] == sigmoid(2.f));
    Tail tail;
    advance(tail,11,0);
    advance(tail,22,1);
    PleRows rows;
    CHECK(ple_ids({},tail,33,rows) && rows[0] == 11011879 && rows[8] == 169252732);
    advance(tail,eos_id,2);
    CHECK(!tail.count && tail.last_eos == 2);
    auto bad = PleConstants{};
    bad.head_vocab_sizes[8] = 0;
    CHECK(!ple_ids(bad,tail,33,rows));
    PleIndex index;
    CHECK(!index.bind(bad));
    for (unsigned pass = 0; pass < 2; ++pass) {
        PleConstants constants;
        if (pass) {
            for (unsigned j = 0; j < 16; ++j) constants.head_vocab_sizes[j] = 1ULL << j;
            constants.layer_multipliers[0] = 1ULL << 63;
        }
        CHECK(index.bind(constants));
        Tail history;
        for (unsigned j = 0; j < 16384; ++j) {
            const auto token = j%101 == 0 ? eos_id : j%97 == 0 ? image_id : (j*2654435761u)%vocab;
            PleRows fast;
            CHECK(ple_ids(constants,history,token,rows) && index.ids(history,token,fast) && fast == rows);
            advance(history,token,j);
        }
        CHECK(!index.ids(history,vocab,rows));
    }
    TableDescriptor table{};
    table.row_count = 1;
    table.width = 160;
    table.format = QuantFormatId::Int8Row;
    uint8_t values[160] = {128,127,130};
    uint16_t scale = 0x3800;
    float decoded[160];
    StorageView parts[] = {{values,160,160,1,Dtype::U8},{&scale,2,2,2,Dtype::F16}};
    CHECK(decode_ple(table,parts,{decoded,sizeof(decoded),640,1,160,4,Dtype::F32},{}) == DispatchStatus::Ok);
    CHECK(decoded[0] == 0 && decoded[1] == -.5f && decoded[2] == 1);
}
static void ple_order() {
    float key[] = {2,-2,0,2}, value[] = {2}, norm[] = {0,0,0,0};
    float hyper[] = {1,1,1,1}, next[4]{}, conv[16]{}, hist[36]{};
    for (unsigned i = 0; i < 4; ++i) {
        conv[4*i] = .01f;
        conv[4*i+1] = .02f;
        conv[4*i+2] = .03f;
        conv[4*i+3] = .04f;
        hist[i] = 2;
        hist[3*4+i] = 3;
        hist[6*4+i] = 5;
    }
    CHECK(ple_mix({key,value,norm,norm,norm,conv,hyper},hist,9,next));
    float plain[] = {1,1,1,1}, plain_next[4]{};
    CHECK(ple_mix({key,value,{},{},{},conv,plain},hist,9,plain_next));
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(plain[i] == hyper[i] && plain_next[i] == next[i]);
        const float dot = key[i]/std::sqrt(key[i]*key[i]+1e-6f)/std::sqrt(1.f+1e-6f);
        const float gv = 2*sigmoid(std::copysign(std::sqrt(std::abs(dot)),dot));
        const float gvn = gv/std::sqrt(gv*gv+1e-6f);
        const float acc = .02f+.06f+.15f+.04f*gvn;
        CHECK(std::abs(hyper[i]-(1+gv+acc*sigmoid(acc))) < 1e-6f);
        CHECK(std::abs(next[i]-gvn) < 1e-6f && hist[i] == 2);
    }
    CHECK(hyper[0] > hyper[2] && hyper[2] > hyper[1]);
}
static void recurrence() {
    std::vector<float> q(129,.5f), k(129,.25f), v(129,2), beta(129,.75f), decay(129,.5f);
    std::vector<float> out(129), split(129);
    float s[1]{}, replay[1]{};
    uint64_t cut = 0, other = 0;
    GdnBatch batch{1,1,1,0,129,q,k,v,decay,beta,out};
    CHECK(gdn_scan(batch,s,cut) && cut == 129 && out[0] == .1875f);
    CHECK(!gdn_scan(batch,s,cut));
    for (uint64_t end : {1,63,64,65,127,128,129,129}) {
        auto part = [&](auto& vec){return std::span{vec}.subspan(other,end-other);};
        GdnBatch b{1,1,1,other,end,part(q),part(k),part(v),part(decay),part(beta),part(split)};
        CHECK(gdn_scan(b,replay,other));
    }
    CHECK(out == split && s[0] == replay[0]);
    std::vector<float> full(gdn_heads*state_dim*state_dim);
    std::vector<float> keys(key_heads*state_dim,.125f), value(gdn_heads*state_dim,.25f);
    std::vector<float> gates(gdn_heads,.5f), result(value.size());
    uint64_t zero = 0;
    CHECK(gdn_scan({gdn_heads,key_heads,state_dim,0,1,keys,keys,value,gates,gates,result},full,zero));
    CHECK(result.front() == .25f && result.back() == .25f);
    struct Snapshot {
        float recurrent[2],conv[3],ple[9],raw[4];
        Tail tail;
        int64_t delta;
        uint16_t mtp[4];
    } snap{};
    snap.recurrent[0] = snap.conv[0] = snap.ple[1] = snap.raw[2] = 5.f;
    snap.tail = {3,{11,12},2};
    snap.delta = -12;
    snap.mtp[3] = 77;
    auto saved = snap;
    std::byte buf[sizeof(snap)]{};
    auto bytes = std::as_writable_bytes(std::span{&snap,1});
    VerifyShadow shadow(buf);
    StateCursor cursor{{1,2,3,4,5,6,7},64,64};
    CHECK(shadow.save(cursor,bytes));
    snap = {};
    CHECK(shadow.rollback(cursor.owner,bytes,cursor));
    CHECK(!std::memcmp(&snap,&saved,sizeof(snap)));
}
static void attention() {
    CHECK(attention_path(4) == AttentionPath::Decode);
    QsaPage a{}, b{}, copy{};
    RawKeys raw;
    std::vector<float> k(512), v(512), index(128), query(512,1), q(q_heads*head_dim), y(q.size());
    const QsaPage* pages[] = {&a,&b};
    for (unsigned j = 0; j < 65; ++j) {
        index[0] = float(j);
        v[0] = j < 64 ? 1.f : 2.f;
        CHECK(append_qsa(j < 64 ? a : b,raw,j,k,v,index));
    }
    CHECK(a.pooled[0][0] == 1.5 && raw.key[0][0] == 64);
    CHECK(copy_prefix(a,5,copy) && copy.pooled[1][0] == 0 &&
          copy.v[0].data[5][0] == 0 && copy.v[0].data[4][0] != 0);
    Selection best[1];
    unsigned count;
    CHECK(select_groups(pages,65,query,best,count) && count == 1 && best[0].group == 15);
    CHECK(qsa_decode(pages,65,best,q,y));
    constexpr unsigned length = (index_top_k+1)*pool_ratio;
    std::vector<const QsaPage*> history(ceil_div(length,page_tokens),&a);
    std::array<Selection,strict_index_top_k> selected{};
    CHECK(select_groups(history,length,query,selected,count) && count == index_top_k+1);
    CHECK(select_groups(history,length,query,{selected.data(),index_top_k},count) && count == index_top_k);
    CHECK(std::abs(y[0]-1.2f) < .002f && !y[12*head_dim]);
    float lse[q_heads]{};
    CHECK(qsa_decode(pages,65,best,q,y,lse));
    for (float x : lse) CHECK(std::abs(x-std::log(5.f)) < 1e-6f); // Group plus tail.
    best[0].group = 16;
    CHECK(!qsa_decode(pages,65,best,q,y));
    k[0] = NAN;
    CHECK(!append_qsa(b,raw,65,k,v,index));
}
static void attention_lse() {
    constexpr unsigned length = 3*pool_ratio;
    QsaPage page{};
    const QsaPage* pages[] = {&page};
    const Selection groups[] = {{1.f,0},{.5f,2}}; // Skip the middle group.
    std::array<float,kv_heads*head_dim> k{}, v{};
    for (unsigned t = 0; t < length; ++t) {
        for (unsigned h = 0; h < kv_heads; ++h) {
            k[h*head_dim] = float(t)-5.5f;
            k[(h+1)*head_dim-1] = float(h+1);
        }
        for (unsigned j = 0; j < v.size(); ++j) v[j] = (float((t+j)%17)-8.f)/8.f;
        for (unsigned h = 0; h < kv_heads; ++h)
            CHECK(page.k[h].store(t,k.data()+h*head_dim) && page.v[h].store(t,v.data()+h*head_dim));
    }
    std::array<float,q_heads*head_dim> q{}, ordinary{}, full{}, left{}, right{};
    for (unsigned h = 0; h < q_heads; ++h) {
        q[h*head_dim] = (float(h)-11.5f)*.5f;
        q[(h+1)*head_dim-1] = 4.f;
    }
    q[head_dim-1] = 1600.f; // Direct expf(score) would overflow.
    float lse[q_heads]{}, lse_left[q_heads]{}, lse_right[q_heads]{};
    CHECK(qsa_decode(pages,length,groups,q,ordinary,nullptr));
    CHECK(qsa_decode(pages,length,groups,q,full,lse));
    CHECK(!std::memcmp(ordinary.data(),full.data(),full.size()*sizeof(float)));
    CHECK(qsa_decode(pages,length,{groups,1},q,left,lse_left));
    CHECK(qsa_decode(pages,length,{groups+1,1},q,right,lse_right));
    for (unsigned h = 0; h < q_heads; ++h) {
        // Reference the stored rotated keys using direct, double-precision sums.
        const unsigned base = h/(q_heads/kv_heads);
        float query[head_dim];
        std::copy_n(q.data()+h*head_dim,head_dim,query);
        quant::rht_kv::rotate<head_dim>(query);
        double mass[2]{};
        for (unsigned s = 0; s < 2; ++s) {
            for (unsigned i = 0; i < pool_ratio; ++i) {
                const auto t = groups[s].group*pool_ratio+i;
                double dot = 0;
                for (unsigned j = 0; j < head_dim; ++j)
                    dot += double(query[j])*load(page.k[base],t,j);
                mass[s] += std::exp(dot/std::sqrt(double(head_dim)));
            }
        }
        auto check_lse = [](float actual, double sum) {
            const double expected = std::log(sum);
            CHECK(std::abs(actual-expected) < 2e-5*std::max(1.,std::abs(expected)));
        };
        check_lse(lse[h],mass[0]+mass[1]);
        check_lse(lse_left[h],mass[0]);
        check_lse(lse_right[h],mass[1]);
        const float m = std::max(lse_left[h],lse_right[h]);
        const float a = std::exp(lse_left[h]-m), b = std::exp(lse_right[h]-m);
        for (unsigned j = h*head_dim; j < (h+1)*head_dim; ++j) {
            const float merged = (a*left[j]+b*right[j])/(a+b);
            CHECK(std::abs(merged-full[j]) < 4e-6f);
        }
    }

    // Ordinary decode still attends to a short tail without a pooled group.
    CHECK(qsa_decode(pages,1,{},q,ordinary));
    float ref[head_dim];
    CHECK(page.v[0].load_rotated(0,ref));
    quant::rht_kv::inverse<head_dim>(ref);
    CHECK(ordinary[0] == ref[0]);
    CHECK(!qsa_decode(std::span<const QsaPage* const>{},0,{},q,ordinary));
    CHECK(!qsa_decode(pages,length,{},q,ordinary));
    auto check_empty = [&](unsigned len, std::span<const Selection> selected) {
        full.fill(NAN);
        std::fill_n(lse,q_heads,NAN);
        CHECK(qsa_decode(std::span<const QsaPage* const>{},len,selected,q,full,lse));
        for (float x : full) CHECK(std::isfinite(x) && x == 0.f);
        for (float x : lse) CHECK(x == -INFINITY);
    };
    check_empty(0,{});
    check_empty(0,groups);
    check_empty(length,{});
    check_empty(1,{});
}
static void dspark_layout() {
    abi::ManifestSpec spec;
    spec.model = "qwen38-fn";
    spec.ple_table = "int8row";
    spec.drafter_mode = "block-tap";
    spec.synthetic_fallback = true;
    DriverOptions opt;
    CHECK(configure(spec,opt) && opt.manifest_draft == 8);
    CHECK(accepts_format(resolve_role("lm_head.weight"),QuantFormatId::FitqPacked));
    spec.checkpoint_dir = "target";
    CHECK(!configure(spec,opt));
    spec.drafter_path = "drafter.fitq";
    CHECK(configure(spec,opt) && opt.manifest_draft == 8 && opt.drafter_path == spec.drafter_path);
    auto c = abi::record<ArenaConfigC>();
    c.bucket_rows = c.logits_rows = 7;
    c.chunk_tokens = 64;
    c.max_k = 6;
    c.n_active = c.n_verify_cap = c.n_transit = 1;
    c.draft_mask = 8;
    drafter::DraftLayout layout{};
    c.draft_kv_bytes = layout.allocation(2);
    Weights weights{};
    weights.block_drafter = 590552064;
    Descriptor d;
    CHECK(d.build(c,1,80*gib,weights));
    const auto before = Live::scratch_bytes(c,d);
    d.dspark = true;
    weights.live_scratch = Live::scratch_bytes(c,d);
    CHECK(weights.live_scratch == before + dspark_scratch_bytes() +
          (dspark::L-1)*std::max(c.chunk_tokens,c.bucket_rows)*hidden*sizeof(uint16_t));
    drafter::BlockTapDrafter adapter;
    CHECK(adapter.bind_activations({1,1,c.draft_kv_bytes,weights.block_drafter,hidden,vocab,
        c.chunk_tokens,layers,opt.tap_layers,0,layout,2}));
    CHECK(!adapter.tap_bytes() && adapter.cost().host_bytes >= 5*64*hidden*2);
    CHECK(d.build(c,1,80*gib,weights,{},adapter.cost()));
    CHECK(d.request.W == weights.trunk+weights.block_drafter);
    CHECK(d.request.propose == weights.live_scratch && d.request.verify == weights.live_scratch);
    CHECK(d.draft_bundle_bytes == layout.bundle_bytes() && d.rank.P == c.draft_kv_bytes);
    auto graphs = c;
    graphs.bucket_rows = graphs.logits_rows = 32;
    graphs.graph_count = 2;
    graphs.graph_rows[0] = 1;
    graphs.graph_rows[1] = 32;
    CHECK(!d.build(graphs,1,80*gib,weights,{},adapter.cost()));
    d.exec_mode = ExecMode::Fast;
    CHECK(d.build(graphs,1,80*gib,weights,{},adapter.cost()));
    graphs.n_active = graphs.n_verify_cap = 32;
    graphs.n_transit = 4;
    graphs.draft_kv_bytes = layout.allocation(graphs.n_active+graphs.n_transit);
    CHECK(d.build(graphs,1,80*gib,weights,{},adapter.cost()));
    const auto fixed = d.request.F;
    graphs.chunk_tokens = 4096;
    weights.live_scratch = Live::scratch_bytes(graphs,d);
    CHECK(d.build(graphs,1,80*gib,weights,{},adapter.cost()));
    CHECK(d.request.F == fixed && d.rank.F <= 96*mib);
    const auto graph_bytes = d.rank.F;
    std::printf("4K two-pool descriptor F_bytes=%llu F_mib=%.6f\n",
                static_cast<unsigned long long>(graph_bytes),double(graph_bytes)/mib);
    auto eager = graphs;
    eager.graph_count = eager.graph_rows[0] = eager.graph_rows[1] = 0;
    CHECK(d.build(eager,1,80*gib,weights,{},adapter.cost()));
    CHECK(graph_bytes == d.rank.F+32*mib);
    d.dspark = false;
    CHECK(!d.build(graphs,1,80*gib,weights,{},adapter.cost()));
    graphs.draft_mask = uint32_t(DraftStrategy::ExternalMtp);
    graphs.draft_kv_bytes = 0;
    weights.mtp = weights.block_drafter;
    CHECK(!d.build(graphs,1,80*gib,weights));
    DrafterConfig cfg{};
    cfg.block_size = 7;
    cfg.tap_layers = opt.tap_layers;
    CHECK(adapter.init(cfg,{}) && adapter.ring(1) && !adapter.ring(1)->committed());
}

static void manifest() {
    abi::ManifestSpec spec;
    spec.synthetic_fallback = true;
    spec.model = "qwen38-fn";
    CHECK(!abi::create_driver_from_manifest(spec));
    spec.ple_table = "unknown";
    CHECK(!abi::create_driver_from_manifest(spec));
    spec.ple_table = "int8row";
    for (int i = 0; i < 9; ++i) {
        auto bad = spec;
        if (i == 0) bad.hw_fp8 = true;
        if (i == 1) bad.linear_state_dtype = "fp16";
        if (i == 2) bad.router_precision = "fp16";
        if (i == 3) bad.drafter_mode = "unknown";
        if (i == 4) bad.vision_path = "unused";
        if (i == 5) bad.drafter_path = "unused";
        if (i == 6) bad.drafter_mode = "external-mtp";
        if (i == 7) bad.vision_enabled = true;
        if (i == 8) bad.ple_table_path = "unused";
        CHECK(!abi::create_driver_from_manifest(bad));
    }
    for (auto model : {"qwen38-fn","qwen38_fn","Qwen3.8-FN","Qwen3.8-Flash-Next",
                       "qwen38-fn-uncensored-4.50bpw","qwen4_exp"}) {
        spec.model = model;
        CHECK(abi::create_driver_from_manifest(spec));
    }
    spec.kv_format = "fp8";
    CHECK(!abi::create_driver_from_manifest(spec));
    spec.kv_format = "rht_int8_kv";
    spec.linear_state_dtype = "bf16";
    CHECK(abi::create_driver_from_manifest(spec));
    spec.linear_state_dtype = "fp32";
    spec.kv_format = "bf16";
    spec.sign_mask_version = 2;
    CHECK(!abi::create_driver_from_manifest(spec));
    spec.sign_mask_version = 1;
    spec.draft_window_cap = 4097;
    CHECK(!abi::create_driver_from_manifest(spec));
    FILE* f = std::tmpfile();
    CHECK(f);
    const char data[] = R"({"model":"qwen4_exp","ple_table":"int8row","synthetic_fallback":true,"exec_mode":"fast","kv_format":"QSA_RHT_INT8_256_K","v_rot_enabled":false,"draft_window_cap":2048,"draft_sink_tokens":4,"draft_kv_offload":true,"dspark_skip_multi_ingest":true,"available_bytes":80530636800})";
    CHECK(std::fwrite(data,1,sizeof(data)-1,f) == sizeof(data)-1 && !std::fflush(f));
    auto o = abi::record<OpenC>();
    o.manifest_fd = fileno(f);
    o.manifest_bytes = sizeof(data)-1;
    abi::ManifestSpec parsed;
    DriverOptions options;
    CHECK(!options.dspark_skip_multi_ingest);
    CHECK(!abi::detail::read_manifest(o,parsed).code);
    CHECK(configure(parsed,options) && options.dspark_skip_multi_ingest);
    o.bundle_fd = -1;
    o.generation = o.device_count = 1;
    int device = 0;
    o.device_ids = &device;
    auto p = abi::record<ProbeC>();
    auto dev = abi::record<DeviceC>();
    p.device_capacity = 1;
    p.devices = &dev;
    auto g = abi::record<GroupC>();
    Driver d;
    CHECK(!d.probe(o,g,p).code && dev.available_bytes == 75*gib);
    std::fclose(f);
    auto c = abi::record<ArenaConfigC>();
    c.n_active = c.n_transit = c.chunk_tokens = c.bucket_rows = 1;
    auto rank = abi::record<RankCapsC>();
    auto caps = abi::record<ModelCapsC>();
    caps.ranks = &rank;
    caps.rank_capacity = 1;
    CHECK(!d.query(g,c,caps).code);
    auto policy = d.descriptor()->model.rht_kv;
    CHECK(policy.kv_format == KvFormat::RhtInt8K && !policy.v_rot_enabled &&
          policy.draft_window_cap == 2048 && policy.draft_sink_tokens == 4 &&
          policy.draft_kv_offload && d.descriptor()->exec_mode == ExecMode::Fast);
#if defined(HDLAB_FAST_FMAD) && HDLAB_FAST_FMAD
    CHECK(d.descriptor()->math_flags & 2);
    Driver strict;
    o.manifest_fd = -1;
    o.manifest_bytes = 0;
    auto strict_group = abi::record<GroupC>();
    CHECK(!strict.probe(o,strict_group,p).code);
    const auto result = strict.query(strict_group,c,caps);
    CHECK(result.code == 2 && !std::strcmp(result.message,"strict math unavailable"));
    CHECK(!strict.shutdown(strict_group).code);
#endif
    CHECK(!d.shutdown(g).code);
    c.draft_mask = 8;
    c.n_active = 15;
    Descriptor desc;
    std::set<uint64_t> layouts;
    std::set<PolicyKey> keys;
    for (auto format : {KvFormat::RhtInt8K,KvFormat::RhtInt8Kv,KvFormat::Bf16})
        for (bool rot : {false,true}) for (auto window : {2048u,4096u})
            for (unsigned sink : {0u,4u,16u}) for (bool save : {false,true}) {
                desc.policy = {format,rot,1,KvFormat::RhtInt8Kv,window,sink,save};
                CHECK(desc.build(c,1,80*gib) && desc.valid_layout());
                CHECK(layouts.insert(desc.layout_id).second);
                CHECK(keys.insert(policy_key(desc.model.rht_kv)).second);
                CHECK(desc.request.separate_draft_kv == 16ULL*(window+16)*10560);
                CHECK(desc.draft_bundle_bytes == (save ? 10560ULL*window : 0));
                CHECK(desc.model.kv_bytes_per_token == 12*(format == KvFormat::Bf16 ? 2176 : 1168));
            }
    c.n_active = 100;
    CHECK(!desc.build(c,1,80*gib));
}

static void rotation_order() {
    float norm[head_dim], x[head_dim], expected[head_dim], wrong[head_dim];
    float ss = 0;
    for (unsigned j = 0; j < head_dim; ++j) {
        x[j] = std::cos(float(j)*.17f);
        norm[j] = 1.f+j*.001f;
        ss = std::fma(x[j],x[j],ss);
    }
    int32_t pos[] = {int32_t(context-1),-32771,19};
    for (unsigned j = 0; j < head_dim; ++j)
        wrong[j] = expected[j] = x[j]*((1.f+norm[j])/std::sqrt(ss/head_dim+1e-6f));
    for (unsigned j = 0; j < 32; ++j) {
        float t = pos[j%3]*std::pow(1e7f,-float(j)/32);
        auto a = expected[j], b = expected[j+32];
        expected[j] = a*std::cos(t)-b*std::sin(t);
        expected[j+32] = a*std::sin(t)+b*std::cos(t);
    }
    quant::rht_kv::rotate<256>(expected);
    quant::rht_kv::rotate<256>(wrong);
    CHECK(apply_mrope(wrong,pos) && prepare_qk(x,norm,pos));
    std::array<float,512> k{}, v{};
    std::copy_n(x,head_dim,k.data());
    for (unsigned i = 0; i < v.size(); ++i) v[i] = std::sin(.13f*i);
    QsaPage page{};
    RawKeys raw{};
    std::array<float,index_dim> index{};
    CHECK(append_qsa(page,raw,0,k,v,index));
    float diff = 0;
    for (unsigned j = 0; j < head_dim; ++j) {
        CHECK(std::abs(load(page.k[0],0,j)-expected[j]) <= page.k[0].scale[0]*.51f);
        diff += std::abs(load(page.k[0],0,j)-wrong[j]);
    }
    CHECK(diff > 5 && uintptr_t(page.v[1].data[63])%16 == 0);
    const QsaPage* pages[] = {&page};
    std::array<float,q_heads*head_dim> q{}, gate{}, out{};
    for (unsigned j = 0; j < gate.size(); ++j) gate[j] = (int(j%11)-5)*.5f;
    CHECK(qsa_decode(pages,1,{},q,out,nullptr,{},gate));
    CHECK(page.v[0].load_rotated(0,expected));
    quant::rht_kv::inverse<head_dim>(expected);
    for (unsigned j = 0; j < head_dim; ++j)
        CHECK(out[j] == expected[j]*sigmoid(gate[j]));
    RhtKvPolicy only{.kv_format=KvFormat::RhtInt8K};
    CHECK(append_qsa(page,raw,0,k,v,index,only));
    CHECK(qsa_decode(pages,1,{},q,out,nullptr,only,gate));
    CHECK(out[11] == load(page.v[0],0,11)*sigmoid(gate[11]));
    Bf16Page reference{};
    const Bf16Page* refs[] = {&reference};
    CHECK(append_qsa(reference,raw,0,k,v,index));
    CHECK(qsa_decode(refs,1,{},q,out));
    CHECK(out[11] == quant::from_bf16(quant::to_bf16(v[11])));
    for (float a : {0.f,1.f,1e-28f,1e30f}) {
        std::fill(k.begin(),k.end(),a);
        CHECK(append_qsa(page,raw,1,k,k,index));
        float scale = page.k[0].scale[1];
        CHECK(std::isfinite(scale) && (a ? scale*127 < 4*a : scale == 1));
    }
}
static void device_prefix() {
    ds::Scratch scratch{};
    ds::Entry result{};
    ds::Job j{};
    j.scratch = &scratch;
    j.result = &result;
    j.rows = verify_rows;
    j.pos = 4110;
    j.remaining = verify_rows+1;
    for (unsigned r = 0; r < j.rows; ++r) {
        j.input[r] = r;
        scratch.draws[r].chosen.token = r+1;
    }
    const auto& a = scratch.accept;
    for (unsigned n = 1; n <= j.rows; ++n) {
        scratch.draws[n-1].chosen.token = 42;
        ds::prefix(j,&result);
        CHECK(a.valid && a.writes == n && result.pos == j.pos+n && a.bonus_root == 42);
        CHECK(!a.finish_reason && a.seq_count == j.rows && a.count == result.count);
        const Accepted path{a.first,a.writes,a.path_bits};
        for (unsigned i = 0; i < n; ++i) CHECK(path.row(i) == i);
        scratch.draws[n-1].chosen.token = n;
    }
    j.remaining = 2;
    scratch.status[2] = SampleStatus::Empty;
    ds::prefix(j,&result);
    CHECK(a.valid && a.finish_reason == 3 && a.writes == 3 && result.accepted == 2);
    j.remaining = 4;
    ds::prefix(j,&result);
    CHECK(result.error && !a.valid && !a.writes);
    scratch.status[2] = SampleStatus::Ok;
    uint32_t bad = 1u<<5;
    j.stage_bad = &bad;
    ds::prefix(j,&result);
    CHECK(a.valid && a.writes == 5);
    bad = 1u<<4;
    ds::prefix(j,&result);
    CHECK(result.error && !a.valid && !a.writes);
    bad = 0;
    j.uva = true;
    scratch.bad_ple = 1;
    ds::prefix(j,&result);
    CHECK(result.error && !a.valid && !a.writes);
}
int main() {
    device_prefix();
    dspark_layout();
    shard_hashes();
    manifest();
    rotation_order();
    layout();
    quantizer_overrides();
    routing();
    ple_order();
    recurrence();
    attention();
    attention_lse();
    std::puts("Descriptor, roles, FP32 router, HC, PLE, GDN and RHT QSA passed");
}
