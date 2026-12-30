#include "dsv41_weight_plan.hpp"
#include "dsv41_yarn.hpp"
#include "dsv41_panels.hpp"
#include "quant/fitq20/fitq20_decode.hpp"
#include <bit>
#include <cstring>
#include <numeric>
#include <cassert>
#include <cstdio>

using namespace hdlab;
using namespace hdlab::dsv41;
void budget() {
    Options o;
    o.device_ids = {0,1};
    o.format = CheckpointFormat::Fitq20;
    o.slots = 35;
    o.context = 1 << 20;
    o.pool_pages = o.context / 64;
    ArenaConfigC c{};
    c.pages = o.pool_pages;
    comm::ProbeTable t{};
    t.count = 2;
    RankCapsC caps[2]{};
    RankWeightsPlan weights[2]{};
    int sms[] = {128,126};
    for (auto &w : weights) {
        w.hidden = 5120;
        w.head_rows = sample_vocab / 2;
        w.local_experts = 192;
        w.lm_extra = 64640ull * 3840 + 64640 * 4 + 8192;
    }
    unsetenv("HDLAB_DSV41_PANEL_PREFILL");
    assert(o.panel_rows(8192) == 8192 && o.panel_rows(4096) == 4096);
    setenv("HDLAB_DSV41_PANEL_PREFILL","1",1);
    assert(o.panel_rows(8192) == 3584);
    unsetenv("HDLAB_DSV41_PANEL_PREFILL");
    for (int rows : {2048, 3584, 4096, 8192, max_chunk_tokens}) {
        o.rows = rows;
        plan_workspaces(o, t, c, weights, {}, caps, false);
        const auto &w = weights[0];
        const auto arena = RankScratch{}.bind(nullptr,o,w.local_experts,w.head_rows,
            RankScratch::projection_bytes(o.rows,w.local_experts,w.inter),RankScratch::shared_bytes(o.rows),true);
        comm::Layout transport{}, legacy{}, slices{};
        auto cfg = o.collective_config();
        assert(comm::plan_collective(cfg,transport));
        cfg.max_rows = rows;
        assert(comm::plan_collective(cfg,legacy));
        cfg.max_rows /= 2;
        cfg.allgather_bytes_per_row = 0;
        assert(comm::plan_collective(cfg,slices));
        uint64_t fixed = o.rows + 2 * 4096 * sizeof(unsigned) + ring_bytes(o,5120) +
            o.metadata_delta() + sampler_bytes(o.slots,o.history_capacity());
        uint64_t before = fixed + slices.bytes + uint64_t(o.context) * 1536 +
            std::min((512ull<<20) + (uint64_t(rows)<<20), (1536ull<<20) + rows*640ull*1024 + legacy.bytes);
        auto after = caps[0].F;
        assert(after >= fixed + arena + transport.bytes && after < before);
        assert(after - caps[1].F == sampler_bytes(o.slots,o.history_capacity()));
        // Doubling the diagnostic panel limit adds 16 hashes per layer.
        constexpr auto panel_delta = (max_chunk_tokens - 8192) / 512 * 40 * sizeof(uint64_t);
        if (rows == 3584) assert(after == 1745200136 + panel_delta + sizeof(uint64_t));
        if (rows == 4096) assert(before == 6318983496 && after == 1946228232 + panel_delta + sizeof(uint64_t));
        if (rows == 2048) assert(before == 4476370952 && after == 1146293768 + panel_delta + sizeof(uint64_t));
        if (rows == 8192) assert(before == 9299564872 && after == 3584316680 + panel_delta + sizeof(uint64_t));
        o.replicate_lm_head = true;
        plan_workspaces(o,t,c,weights,{},caps,false);
        o.replicate_lm_head = false;
        assert(caps[0].F - after == ((35ull * 64640 * 4 + 255) & ~255ull));
        printf("replica F=%llu W_delta=%llu ", (unsigned long long)caps[0].F, (unsigned long long)w.lm_extra);
        constexpr double mb = 1048576;
        printf("rows=%d before=%llu after=%llu slab=%zu MiB %.3f -> %.3f saved %.3f\n",
               rows,(unsigned long long)before,(unsigned long long)after,arena,before/mb,after/mb,(before-after)/mb);
    }
    for (auto &d : t.devices) d.available_bytes = 80ull << 30;
    assert(plan_placement(o,t,c,sms,weights,{},caps,false) && o.replicate_lm_head);
    for (const auto &w : weights) assert(w.full == w.lm_extra);
    t.devices[1].available_bytes = caps[1].F + caps[1].P + caps[1].S;
    assert(plan_placement(o,t,c,sms,weights,{},caps,false) && !o.replicate_lm_head);
}
void replica_pool() {
    // Fix the attention layout and exercise the ABI's page-dependent history
    // and table sizes. Only whole pages may be assigned to the KV pool.
    constexpr uint64_t mib = 1ull << 20, guard = 512 * mib;
    constexpr uint64_t extra = 248484352;
    int sms[]{128,126};
    comm::ProbeTable t{};
    t.count = 2;
    for (auto &d : t.devices) d.available_bytes = 80618 * mib;
    for (int chunk : {2048, 4096, 8192}) {
        auto maximum = [&](bool replicate, bool green=false) {
            Options opt;
            opt.device_ids = {0,1};
            opt.format = CheckpointFormat::Fitq20;
            opt.attn_mode = AttnModePolicy::Dp;
            opt.slots = 37;
            opt.green_cfg.enabled = green;
            opt.rows = chunk;
            ArenaConfigC c{};
            c.guard_bytes = guard;
            RankWeightsPlan weights[2]{};
            for (auto &w : weights) {
                w.full = w.sharded = 73745 * mib;
                w.hidden = 5120;
                w.local_experts = 192;
                w.head_rows = sample_vocab/2;
                w.transient = 8 * mib;
                w.lm_extra = replicate ? extra : 0;
            }
            std::array<RankCapsC,2> caps{};
            auto fits = [&](int pages) {
                c.pages = opt.pool_pages = pages;
                opt.context = std::min(max_position, pages*64);
                return plan_placement(opt,t,c,sms,weights,{},caps,false,replicate);
            };
            int low = 0, high = 1<<17;
            while (low < high) {
                int mid = (low+high+1)/2;
                if (fits(mid)) low = mid;
                else high = mid-1;
            }
            assert(low > 0 && !fits(low+1) && fits(low) && fits(low));
            assert(opt.replicate_lm_head == replicate);
            for (int rank=0; rank<2; ++rank) {
                const auto &r = caps[rank];
                assert(r.W == 73745*mib + (replicate ? extra : 0));
                assert(r.P == low*snapshot_page);
                assert(r.init_peak_bytes + guard <= r.usable_bytes);
                assert(opt.rank_budget[rank] == r.serve_peak_bytes);
                assert(r.serve_peak_bytes == r.W + r.F + r.S + r.P);
            }
            return caps[0];
        };
        auto off = maximum(false), on = maximum(true), dual = maximum(true,true);
        assert(dual.G >= guard && dual.P < on.P && dual.F > on.F);
        assert(dual.W == on.W && dual.S == on.S);
        assert(dual.usable_bytes - dual.init_peak_bytes - dual.G < snapshot_page + 512);
        printf("green chunk=%d fixed_delta=%llu pool_delta=%llu\n",chunk,
            (unsigned long long)(dual.F-on.F),(unsigned long long)(on.P-dual.P));
        auto residue = [](const RankCapsC &r) { return r.usable_bytes - r.G - r.init_peak_bytes; };
        assert(off.P > on.P && on.W-off.W == extra);
        assert(residue(on) < snapshot_page+256 && residue(off) < snapshot_page+256);
        // At the same context, the sole extra F allocation on rank 0 is
        // full-width logits. Each removed page also saves 64 history IDs.
        assert(on.F + (off.P-on.P)/snapshot_page*256 - off.F == ((37ull*64640*4+255)&~255ull));
        assert(off.P-on.P == (on.W-off.W) + (on.F-off.F) + residue(on)-residue(off));
        printf("chunk=%d P_off=%llu P_on=%llu W_delta=%llu F_delta=%llu\n",chunk,
            (unsigned long long)off.P,(unsigned long long)on.P,(unsigned long long)(on.W-off.W),
            (unsigned long long)(on.F-off.F));
    }
}
void heads() {
    // Two 128-row fq6 output tiles with independent scales and signs.
    using namespace hdlab::fitq20;
    std::vector<uint8_t> data(256*128*6/8);
    uint32_t seed = 42;
    for (auto &b : data) {
        seed = 1664525 * seed + 1013904223;
        b = seed >> 24;
    }
    std::vector<float> scales(256);
    std::iota(scales.begin(),scales.end(),1.f);
    uint32_t in[4]{7,11,23,37}, out[8]{2,3,5,7,11,13,17,19};
    Fitq20Weight head{data.data(),scales.data(),in,out,256,128,Code::fq6,1,128,128,128,1};
    // Invert the SM80 packet permutation on CPU. Compare the FQ6
    // projections, including both signed rotations, before sampling.
    auto project = [](const Fitq20Weight &w, unsigned row) {
        constexpr unsigned words = geometry(Code::fq6).W;
        std::vector<uint32_t> canonical(w.n_tiles()*w.k_tiles()*words);
        for (unsigned nt = 0; nt < w.n_tiles(); ++nt)
            for (unsigned kt = 0; kt < w.k_tiles(); ++kt)
                for (unsigned packet = 0; packet < words/4; ++packet) {
                    auto lane = (nt%8)*4 + kt%4;
                    auto offset = (((nt/8)*(w.cols/64)+kt/4)*(words/4)+packet)*32+lane;
                    memcpy(canonical.data()+(kt*w.n_tiles()+nt)*words+packet*4,
                           static_cast<const uint8_t*>(w.data)+offset*16,16);
                }
        std::vector<uint8_t> codes(w.rows*w.cols);
        assert(decode_packed_u8(w.code,canonical.data(),w.rows,w.cols,codes.data()));
        std::vector<float> rotated(codes.size()), matrix(codes.size()), logits(w.rows);
        dequant_and_unrotate_packed(w.code,codes.data(),w.rows,w.cols,w.unit,w.s_row,
            w.rot_in,w.sign_in,w.rot_out,w.out_signs,rotated.data(),matrix.data());
        for (unsigned n = 0; n < w.rows; ++n)
            for (unsigned k = 0; k < w.cols; ++k)
                logits[n] += (int((k+row)%19)-9)*matrix[n*w.cols+k];
        return logits;
    };
    for (unsigned i : {0,128}) {
        Fitq20Weight view;
        assert(row_window(head,i,128,view));
        assert(view.data == data.data()+i*96 && view.s_row == scales.data()+i);
        assert(view.sign_in == in && view.out_signs == out+i/32);
        for (unsigned row = 0; row < 16; ++row) {
            auto tp = project(view,row), dp = project(head,row);
            assert(std::equal(tp.begin(),tp.end(),dp.begin()+i));
        }
    }
}
void sparse() {
    ExtDrafterConfig cfg{};
    cfg.kind = DrafterKind::DFlash2;
    cfg.draft_hidden_size = 512;
    cfg.num_attention_heads = 1;
    cfg.sparse_mla = true;
    std::vector<uint8_t> pages(128*384);
    std::vector<int> ids(3*512,-1);
    ExtMlaContext ctx{pages.data(),ids.data(),0,128,64};
    auto tail = pages.data()+64*384+352+224;
    auto one = quant::to_bf16(1.f);
    memcpy(tail,&one,2);
    pages[64*384+352] = 2;
    pages[64*384+352*64+32] = 56;
    assert(ctx.value(65,0) == 1 && ctx.value(65,448) == 1);
    ExtDraftInput in{1,1};
    std::vector<float> q(512),zero(512);
    auto run = [&](unsigned plane) {
        return ext_detail::attention_ref(cfg,in,plane,q,zero,zero,&ctx);
    };
    ids[511] = 65;
    ids[512] = 128;
    ids[1024] = 65;
    assert(run(0)[0] == .5f && run(1)[0] == 0 && run(2)[448] == .5f);
    q[448] = 1;
    auto at0 = run(0)[0];
    assert(at0 > .7f);
    ctx.start = 3;
    assert(run(0)[0] < .3f);
    ids[511] = -1;
    assert(run(0)[0] == 0);
}
void panels() {
    int a[] = {10,11,12,13,14}, b[] = {20,21,22};
    Request qs[] = {{0,a,{},true},{1,b,{},true}};
    Output out[2];
    std::vector<int> seen;
    prefill_panels(qs,3,out,[&](auto &part) {
        std::vector<Output> result;
        for (auto &q : part) {
            assert(q.reset == (q.input.front()%10 == 0));
            seen.insert(seen.end(),q.input.begin(),q.input.end());
            result.emplace_back().token = q.input.back();
        }
        return result;
    });
    assert((seen == std::vector<int>{10,11,12,13,14,20,21,22}));
    assert(out[0].token == 14 && out[1].token == 22);
    unsigned parents[] = {0,0,1,0,3};
    seen.clear();
    verify_tree(qs,out,[&](unsigned, unsigned j) {return parents[j];},[&](auto &part) {
        std::vector<Output> result;
        for (auto &q : part) {
            int token = q.input.front();
            seen.push_back(token);
            result.emplace_back().token = token == 10 ? 13 : token == 13 ? 14 : 99;
        }
        return result;
    });
    assert((seen == std::vector<int>{10,20,13,14}));
    assert(out[0].matched == 2 && out[1].matched == 0);
}
int main() {
    heads();
    sparse();
    panels();
    budget();
    replica_pool();
    assert(local_sampling(true,true,true,false,16));
    assert(local_sampling(true,true,true,false,8));
    assert(!local_sampling(true,false,true,false,32));
    auto freq = yarn_frequencies();
    for (int j = 0; j < 32; ++j) {
        auto correct = [](double r) { return 32 * log(65536 / (r * 2 * M_PI)) / log(160000.); };
        int lo = floor(correct(32)), hi = ceil(correct(1));
        float f = 1.f / powf(160000.f, j / 32.f);
        float ramp = 1 - std::clamp(float(j-lo)/(hi-lo),0.f,1.f);
        float ref[] = {1.f / powf(10000.f,j/32.f), f / 16 * (1-ramp) + f * ramp};
        for (int p = 0; p <= 1048576; ++p) {
            for (int t = 0; t < 2; ++t) {
                float c,s;
                yarn_pair(freq.f[t][j],p,c,s);
                assert(std::bit_cast<unsigned>(c) == std::bit_cast<unsigned>(cosf(p*ref[t])));
                assert(std::bit_cast<unsigned>(s) == std::bit_cast<unsigned>(sinf(p*ref[t])));
            }
            assert(p + group_end_row(p,j,2) - 1 == (p / 2 + j) * 2);
        }
    }
}
