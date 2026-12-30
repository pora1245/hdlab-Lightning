#include "comm/q8_transport.cuh"
#include "dsv41_fitq_fixture.hpp"
#include "quant/fitq20/fitq_decode_plan.hpp"
#include "models/deepseek_v41_flash/dsv41_fitq20.hpp"
#include "models/deepseek_v41_flash/dsv41_weight_plan.hpp"
#include "quant/bf16/bf16.hpp"
#include "quant/fitq20/fitq20_sha256.hpp"
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::dsv41;
using namespace std;
namespace fs = std::filesystem;

namespace {
template<class F> void rejects(F fn) {
    try { fn(); } catch (const exception&) { return; }
    assert(false);
}
void partitions() {
    array sms{128, 126, 110, 108};
    for (int tp = 1; tp <= max_tp; ++tp) {
        auto group = span(sms).first(tp);
        for (auto plan : {PartitionPlan::uniform(tp), PartitionPlan::sm_weighted(group),
                          PartitionPlan::select(group, "auto")}) {
            auto check = [&](const auto& parts, int sum, int align) {
                int end = 0;
                assert(int(parts.size()) == tp);
                for (auto v : parts) {
                    assert(v.offset == end && v.rows % align == 0);
                    end += v.rows;
                }
                assert(end == sum);
            };
            check(plan.embed, 129280, 128);
            check(plan.head, 129280, 128);
            check(plan.shared, 2304, 64);
            check(plan.dspark_ep, 128, 1);
        }
        assert(group_min_sm(group) == sms[tp-1] && runtime_group_min_sm() == sms[tp-1]);
        auto col = ExpertPartitionPlan::build(384, 2304, group, MoeBalanceMode::RotatedColumnSplit);
        array<int, max_tp> sizes{};
        for (int e = 0; e < 384; ++e) {
            int end = 0;
            for (int r = 0; r < tp; ++r) {
                auto sh = col.ranks[r].at(e);
                assert(sh.offset == end && sh.width == 128 * (18 / tp + ((r + e) % tp < 18 % tp)));
                assert(col.local_for_token(r, e, 42) == e);
                sizes[r] += sh.width;
                end += sh.width;
            }
            assert(end == 2304);
        }
        auto ep = ExpertPartitionPlan::build(384, 2304, group, MoeBalanceMode::SmWeightedEp);
        auto hot = ExpertPartitionPlan::build(384, 2304, group, MoeBalanceMode::HybridHotReplica, array{9,321});
        for (int r = 0; r < tp; ++r) {
            assert(sizes[r] == 384 * 2304 / tp);
            if (tp == 4) assert((ep.ranks[r].size() == array<unsigned,4>{104,102,90,88}[r]));
            if (tp == 2) assert((ep.ranks[r].size() == array<unsigned,2>{194,190}[r]));
            for (int e : {9,321}) {
                int local = hot.local_ids[r][e];
                assert(local >= 0 && hot.ranks[r][local].global_expert == e);
                int selected = 0;
                for (int t = 0; t < tp; ++t) selected += hot.local_for_token(r,e,t) == local;
                assert(selected == 1);
            }
        }
        assert(hot.owner_for_token(10, 42) == ep.owner_for_token(10, 1));
    }
    auto odd = ExpertPartitionPlan::build(7, 384, array{1,2,3}, MoeBalanceMode::SmWeightedEp);
    assert(odd.ranks[0].size() == 1 && odd.ranks[1].size() == 2 && odd.ranks[2].size() == 4);
    auto skew = ExpertPartitionPlan::build(4, 128, array{1,3}, MoeBalanceMode::SmWeightedEp);
    assert(skew.ranks[0].size() == 1 && skew.ranks[1].size() == 3);
    rejects([] { PartitionPlan::uniform(0); });
    rejects([] { PartitionPlan::uniform(5); });
    rejects([] { set_runtime_group_min_sm(0); });
    rejects([] { group_min_sm(array{20,0}); });
    rejects([] { ExpertPartitionPlan::build(4, 129, array{1,1}, MoeBalanceMode::RotatedColumnSplit); });
    rejects([] { ExpertPartitionPlan::build(4, 128, array{1}, MoeBalanceMode::HybridHotReplica, array{4}); });
    EplbTracker tracker(4);
    tracker.record(array{1,1,1,2,2,0});
    assert(tracker.imbalance_ratio() == 2 && tracker.recommend_hot_experts(2) == vector<int>({1,2}));
    for (float g : {-30.f, -11.f, -2.f, 0.f, 1.f, 10.f, 30.f})
        for (float u : {-40.f, -3.f, 4.f, 20.f})
            for (float limit : {0.f, 3.f, 10.f}) {
                double x = limit ? min(g,limit) : g, y = limit ? clamp(u,-limit,limit) : u;
                double ref = x * y / (1. + exp(-x));
                assert(abs(fitq20::clamped_swiglu_ref(g,u,limit) - ref) <= 2e-6 * abs(ref));
            }
    for (unsigned m = 1; m <= 16; ++m)
        assert(fitq20::moe_routed_workspace_bytes(m,5120,2304,6) > 4ull*m*6*5120);
    assert(!fitq20::moe_routed_workspace_bytes(UINT32_MAX,5120,2304,6));
}

void routed_slots() {
    using namespace fitq20;
    Fitq20ExpertSlot experts[2]{};
    experts[0].gate.rows = 4;
    experts[0].active_start = 1;
    experts[0].active_width = 2;
    experts[1].gate.rows = 2;
    const int ids[]{1, 0, 2, -1, 1, 1}, map[]{1, -1, 0};
    const float weights[]{99, .25f, .75f, 9, 8, 7};
    const float gate[]{12, -4, 6, 15}, up[]{-6, 9, 2, 2};
    float y[2]{};
    for (int s = 0; s < 6; ++s) {
        int e = local_route(ids[s], map, 2);
        if (e < 0) continue;
        float down = 0;
        for (unsigned j = 0; j < 4; ++j)
            if (active_column(experts[e], j))
                down += (e + 1) * clamped_swiglu_ref(gate[j], up[j], 3);
        y[s/3] += weights[s] * down;
    }
    const double a = -9 / (1 + exp(-3.)), b = -12 / (1 + exp(4.)), c = 6 / (1 + exp(-3.));
    assert(abs(y[0] - (0.25 * 2 * (a+b) + 0.75 * (b+c))) < 1e-5 && y[1] == 0);
    assert(moe_device_workspace_bytes(512, 5120, 2304, 6) <= (128ull << 20));
    assert(!moe_device_workspace_bytes(UINT32_MAX, 5120, 2304, 6));
}

using test::Fixture;
void checkpoints(const fs::path& root) {
    auto config = [&](string quant) {
        ofstream(root / "config.json") << R"({"text_config":{"num_hidden_layers":1,"n_routed_experts":4,
          "moe_intermediate_size":512,"hidden_size":128,"vocab_size":512,"num_attention_heads":2,
          "max_position_embeddings":1048576,"num_experts_per_tok":2},"quantization_config":)" << quant << "}";
    };
    const auto index = root / "model.safetensors.index.json";
    ofstream(index) << R"({"weight_map":{"head.weight":"x.safetensors"}})";
    config(R"({"expert_dtype":"fp4","quant_method":"fp8"})");
    Config mx(root);
    assert(mx.format == CheckpointFormat::Mxfp4Fp8 && mx.mx[0] && mx.num_heads == 2);
    rejects([&] { Config c(root, true); });
    rejects([&] { Config c(root, false, CheckpointFormat::FitqHybrid); });
    config(R"({"source_expert_layers":[]})");
    Config hybrid(root);
    assert(hybrid.format == CheckpointFormat::FitqHybrid && !hybrid.mx[0]);
    fs::remove(index);
    const uint64_t expert_bytes = 3 * 512 * 128 / 4 + 4 * (512 * 2 + 128);
    for (bool stacked : {false,true}) {
        Fixture f;
        f.add("embed.weight",stacked ? "exact" : "int8row",512,128);
        f.add("head.weight",stacked ? "exact" : "plain8",512,128);
        f.add("layers.0.engram.wkv.weight",stacked ? "packed" : "plain8",128,128);
        const string base = "layers.0.ffn.experts.";
        if (stacked) {
            f.add("down.signs","signs",512,1);
            f.add(base + "gate_up_proj.weight","packed",4096,128);
            f.add(base + "down_proj.weight","packed",512,512);
        } else for (int e = 0; e < 4; ++e) {
            string key = base + to_string(e) + ".";
            const string suffix = e % 2 ? "" : ".weight";
            f.add(key + "w1" + suffix,"packed",512,128);
            f.add(key + "w3" + suffix,"packed",512,128);
            f.add(key + "w2" + suffix,"packed",128,512);
        }
        f.save(root);
        auto cp = inspect_fitq20_checkpoint(root);
        cp.container.verify_full(1);
        const string wo = "layers.0.attn.wo_b.weight";
        auto& projection = cp.container.tensors[wo];
        projection.kind = fitq20::Kind::Packed;
        projection.rot_in = 4096;
        assert(!fitq20_attention_slice_supported(cp, {8, 32}));
        assert(!fitq20_attention_slice_supported(cp, {0, 24}));
        assert(fitq20_attention_slice_supported(cp, {32, 32}));
        cp.container.tensors.erase(wo);
        assert(cp.config.format == CheckpointFormat::Fitq20 && !cp.has_mtp && cp.stacked[0] == stacked);
        assert(load_fitq20_embedding(cp.config).at(1) == (stacked ? 0 : 0x3f80));
        for (int tp = 1; tp <= 4; ++tp) {
            vector<int> sms(tp, 32);
            auto ep = ExpertPartitionPlan::build(4,512,sms,MoeBalanceMode::UniformEp);
            uint64_t sum = 0;
            for (int r = 0; r < tp; ++r) {
                auto plan = plan_fitq20_rank_bytes(cp, ep, r);
                auto host = plan_fitq20_rank_bytes(cp, ep, r, true);
                auto parts = PartitionPlan::uniform(tp, 512, 512);
                assert(plan_fitq20_rank_bytes(cp, ep, r, false, false, &parts).device_bytes == plan.device_bytes);
                assert(plan.local_experts == ep.ranks[r].size() && plan.repack_bytes != 0);
                assert(plan.device_bytes > plan.expert_bytes && host.device_bytes < plan.device_bytes);
                assert(host.host_bytes == (stacked ? 512*128*2 : 512*130));
                sum += plan.expert_bytes;
            }
            // Each gate/up output gets its own sign words, while all down
            // projections on this rank share one input-sign allocation.
            assert(sum == 4 * expert_bytes + (stacked ? (8 + tp) * 256 : 0));
            auto split = ExpertPartitionPlan::build(4,512,sms,MoeBalanceMode::RotatedColumnSplit);
            auto column = plan_fitq20_rank_bytes(cp,split,0);
            assert(column.local_experts == 4);
            if (stacked && tp == 4) {
                // Each 128-column logical slice needs its enclosing 256-column RHT.
                assert(column.expert_bytes == 4 * (3*256*128/4 + 4*(256*2+128) + 512) + 256);
            }
            rejects([&] { plan_fitq20_rank_bytes(cp,ep,0,false,true); });
        }
    }
}

void fused_rotation(const fs::path& root) {
    ofstream(root / "config.json") << R"({"text_config":{"num_hidden_layers":1,"n_routed_experts":1,
        "moe_intermediate_size":128,"hidden_size":256,"vocab_size":256,"num_attention_heads":1}})";
    for (int rotation : {128, 256}) {
        Fixture f;
        f.add("embed.weight", "exact", 256, 256);
        f.add("head.weight", "exact", 256, 256);
        f.add("layers.0.ffn.experts.0.gate_up.weight", "packed", 256, 256, fitq20::Code::fq1, rotation);
        f.add("layers.0.ffn.experts.0.down.weight", "packed", 256, 128);
        f.save(root);
        // The container permits 256, but the rotation would mix gate and up.
        if (rotation == 256) rejects([&] { inspect_fitq20_checkpoint(root); });
        else assert(!inspect_fitq20_checkpoint(root).stacked[0]);
    }
}

void stage2_checkpoint(const fs::path& root) {
    using fitq20::Code;
    // Keep the real matrix dimensions but use one layer, four experts and
    // ten vocabulary blocks so TP4 has unequal, rotation-aligned head shards.
    constexpr int h = 5120, d = 2304, vocab = 1280;
    ofstream(root / "config.json") << R"({"text_config":{"num_hidden_layers":1,"n_routed_experts":4,
        "moe_intermediate_size":2304,"hidden_size":5120,"vocab_size":1280,"num_attention_heads":64,
        "kv_source_layer_ids":[0],"num_experts_per_tok":2}})";
    const string a = "layers.0.attn.", wk = a + "indexer.wk.weight";
    Fixture f;
    f.add("embed.weight", "exact", vocab, h);
    f.add("head.weight", "packed", vocab, h, Code::fq6, 128);
    f.add(wk, "packed", 128, 512, Code::fq2, 128);
    f.add(a + "compressor.wkv.weight", "plain8", 512, h, Code::plain8, 128);
    f.add(a + "compressor.wgate.weight", "packed", 512, h, Code::fq2, 128);
    f.add(a + "wo_a.weight", "packed", 8192, 4096, Code::fq6, 128);
    f.add(a + "wo_b.weight", "packed", h, 8192, Code::fq5p5, 128);
    for (int e = 0; e < 4; ++e) {
        const auto key = "layers.0.ffn.experts." + to_string(e) + ".";
        f.add(key + "gate_up", "packed", 2*d, h, e % 2 ? Code::fq1 : Code::fq0p5, 128);
        f.add(key + "down", "packed", h, d, e % 2 ? Code::fq1 : Code::fq0p75, 128);
    }
    f.save(root);
    auto cp = inspect_fitq20_checkpoint(root, false);
    cp.container.verify_full(1);
    assert(!cp.has_mtp && !cp.stacked[0]);
    vector<float> reference;
    cp.container.decode_tensor_f32(wk, reference);
    auto bf16 = decode_fitq20_bf16(cp.container, wk);
    assert(bf16.size() == 128 * 512 && reference.size() == bf16.size());
    assert(any_of(reference.begin(), reference.end(), [](float x) { return abs(x) > 0; }));
    for (size_t i = 0; i < bf16.size(); ++i) assert(bf16[i] == quant::to_bf16(reference[i]));

    auto signs = [](int n) { return (n + 2047) / 2048 * 256; };
    auto packed = [&](int n, int k, Code code) {
        return uint64_t(n/16) * (k/16) * fitq20::tile_words(code) * 4 + 4*n + signs(n);
    };
    for (int tp : {2, 4}) {
        vector<int> sms(tp, 32);
        auto parts = PartitionPlan::uniform(tp, vocab, d);
        for (auto mode : {MoeBalanceMode::UniformEp, MoeBalanceMode::RotatedColumnSplit}) {
            Options opt;
            opt.checkpoint = root;
            opt.moe_balance = mode;
            const auto weights = plan_weights(opt, sms);
            auto ep = ExpertPartitionPlan::build(4, d, sms, mode);
            for (int r = 0; r < tp; ++r) {
                const int rows = parts.head[r].rows;
                assert(rows % 128 == 0 && parts.head[r].offset % 128 == 0);
                assert(weights[r].head_rows == unsigned(rows) && weights[r].head_a8 == 128);
                assert(weights[r].shardable && weights[r].sharded < weights[r].full);
                for (bool shard : {false, true}) {
                    parts.attn = shard ? Vocab{r * 64/tp, 64/tp} : Vocab{};
                    const int groups = shard ? 8/tp : 8;
                    auto plan = plan_fitq20_rank_bytes(cp, ep, r, false, false, &parts);
                    assert(plan.local_experts == (mode == MoeBalanceMode::UniformEp ? 4u/tp : 4u));
                    assert(plan.matrices == 3 * plan.local_experts + groups + 2);
                    // Each input rotation is shared across all matching slices.
                    const auto tables = 2ull * rows*h + packed(rows, h, Code::fq6) + signs(h);
                    const auto compressor = 2ull * (128*512 + 2*512*h);
                    const auto output = groups * packed(1024, 4096, Code::fq6) + signs(4096)
                                      + packed(h, groups*1024, Code::fq5p5) + signs(groups*1024);
                    assert(plan.device_bytes - plan.expert_bytes == tables + compressor + output);
                }
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    using fitq::plan_decode_split;
    // Exhaust the two source bytes with different adjacent lane values.
    for (unsigned a = 0; a < 256; ++a) for (unsigned b = 0; b < 256; ++b) {
        const uint32_t x = (a * 0x01010101u) ^ 0x70a1ff00u;
        const uint32_t y = (b * 0x01010101u) ^ 0xff125400u;
        const auto expected = x - 15u * ((x >> 4) & 0x0f0f0f0fu) + (y & 0x0f0f0f0fu);
        assert(fitq20::detail::q3_nibble_sum(x,y) == expected);
    }
    for (unsigned c=0;c<unsigned(fitq20::Code::invalid);++c) {
        fitq20::Fitq20Weight w{}, v{};
        w.rows=512; w.cols=1024; w.rot_in=w.rot_out=128; w.layout=1;
        w.code=fitq20::Code(c);
        const auto pitch=2*w.cols*fitq20::geometry(w.code).W;
        std::vector<unsigned char> data(pitch*4);
        std::vector<float> scales(w.rows);
        std::vector<uint32_t> signs(w.rows/32);
        w.data=data.data(); w.s_row=scales.data(); w.out_signs=signs.data();
        assert(fitq20::row_window(w,256,256,v) && v.data==data.data()+2*pitch);
        assert(v.out_signs==w.out_signs+8 && v.s_row==w.s_row+256 && v.rows==256);
        assert(!fitq20::row_window(w,384,256,v) && !fitq20::row_window(w,64,128,v));
        assert(fitq20::column_window_supported(w,384,640));
        assert(!fitq20::column_window_supported(w,512,640));
        alignas(256) unsigned char space[2048]{};
        w.sign_in=signs.data();
        auto pack=fitq20::plan_m1_pack({space,sizeof(space),nullptr},w,384,640);
        assert(pack.signs==signs.data()+12 && pack.dst.num_blocks==5);
        assert(pack.dst.weighted_sum>=pack.dst.scales+2*pack.dst.num_blocks);
        assert(!fitq20::plan_m1_pack({space,512,nullptr},w,384,640).dst.xq);
        fitq20::Fitq20ExpertSlot slots[2]{{w,w,w},{w,w,w}};
        const auto low=fitq20::route_family(slots);
        assert(low.gate==(w.code<fitq20::Code::fq4) && low.down==low.gate);
        slots[1].down.code=fitq20::Code::plain8;
        const auto mixed=fitq20::route_family(slots);
        assert(mixed.gate==low.gate && !mixed.down);
        w.rot_in=256;
        assert(!fitq20::column_window_supported(w,384,640));
    }
    constexpr auto room = uint64_t(1) << 30;
    using fitq::m1_splits;
    static_assert(fitq::fits_wave(384,128,3) && !fitq::fits_wave(385,128,3));
    static_assert(m1_splits(5120,505,128,4,room,258560)==1);
    static_assert(m1_splits(5120,505,126,4,room,258560)==1);
    static_assert(m1_splits(4096,40,126,3,room,20480)==9);
    static_assert(m1_splits(5120,14,128,4,room,10240)==20);
    static_assert(m1_splits(1280,128,126,4,room,65536)==3);
    static_assert(m1_splits(4096,32,128,4,room,16384)==16);
    static_assert(m1_splits(4096,40,128,4,room,20480)==12);
    static_assert(m1_splits(5120,54,128,4,room,55296)==9);
    static_assert(m1_splits(1152,240,128,4,room,122880)==2);
    static_assert(m1_splits(2304,120,128,4,room,122880)==4);
    static_assert(m1_splits(5120,14,128,4,20479,10240)==1);
    static_assert(m1_splits(5120,14,128,4,20480,10240)==2);
    static_assert(m1_splits(5120,14,128,0,room,10240)==1);
    for (unsigned k=128; k<=16384; k+=128)
        for (unsigned live : {1u,14u,54u,128u,240u,512u}) {
            const auto z=m1_splits(k,live,126,4,room,4096);
            assert(z>=1 && z<=32 && z*4096<=room);
            assert(z==1 || uint64_t(z)*live<=126*4);
            unsigned consumed=0;
            for (unsigned i=0;i<z;++i) {
                const unsigned end=(k/128)*(i+1)/z;
                assert(end>consumed && (z==1 || end-consumed>=2));
                consumed=end;
            }
            assert(consumed==k/128);
        }
    using fitq::plan_dense_wave;
    for (unsigned sm : {32u, 80u, 126u, 128u, 192u}) {
        for (unsigned tiles : {sm/2,sm,2*sm-1,2*sm,2*sm+1}) {
            const unsigned n=128*tiles;
            auto p=plan_dense_wave(16,n,1280,1,sm,3,room);
            assert(fitq::pipeline_splits(p,16,n,1280,1,sm,room));
            assert((p.splits==1)==(tiles>=2*sm));
            assert(p.partial_bytes==(p.splits==1 ? 0 : 4ull*16*n*p.splits));
        }
        auto p=plan_dense_wave(16,128*sm,1280,1,sm,3,0);
        assert(!fitq::pipeline_splits(p,16,128*sm,1280,1,sm,0));
        assert(p.splits==1 && !p.partial_bytes);
    }
    // Two banks have exactly enough words for a full raw one-hop tile.
    static_assert(comm::Q8Transport::tile_words(2)*4 == 2*comm::Q8Transport::tile);

    static_assert(plan_dense_wave(16,1024,4096,8,126,2,room).tiles == 64);
    static_assert(plan_dense_wave(16,1024,4096,8,126,2,room).splits == 2);
    static_assert(plan_dense_wave(16,5120,8192,1,126,1,room).splits == 3);
    static_assert(plan_dense_wave(16,5120,8192,1,126,2,room).splits == 4);
    static_assert(plan_dense_wave(16,32768,1280,1,126,3,room).splits == 1);
    static_assert(plan_dense_wave(16,5120,8192,1,126,2,0).splits == 1);
    for (unsigned m=2; m<=32; ++m)
        for (unsigned sm : {17u, 64u, 126u, 128u, 192u})
            for (unsigned resident=1; resident<=4; ++resident) {
                const auto p = plan_dense_wave(m,1024,4096,8,sm,resident,room);
                assert(p.tiles == 64*((m+15)/16) && p.threads == 256);
                assert(p.splits == 1 || fitq::fits_wave(p.tiles*p.splits,sm,resident));
                assert(p.partial_bytes <= room);
            }
    static_assert(plan_decode_split(1,512,5120,1,128,2,room).splits == 5);
    static_assert(plan_decode_split(1,1280,5120,1,128,2,room).splits == 5);
    static_assert(plan_decode_split(1,1024,4096,4,128,2,room).splits == 4);
    static_assert(plan_decode_split(1,1024,4096,4,128,4,room).threads == 512);
    static_assert(plan_decode_split(1,512,5120,1,128,4,room).threads == 512);
    static_assert(plan_decode_split(1,1280,5120,1,128,4,room).threads == 512);
    static_assert(plan_decode_split(1,2304,5120,6,128,2,room,2,3).splits == 3);
    static_assert(plan_decode_split(1,5120,2304,6,128,2,room,1,3).splits == 2);
    static_assert(plan_decode_split(16,512,5120,1,128,2,0).splits == 1);
    static_assert(plan_decode_split(1,512,128,1,128,2,room).splits == 1);
    static_assert(plan_decode_split(1,16384,1280,1,128,4,room).splits == 1);
    static_assert(plan_decode_split(1,16384,1280,1,128,4,room,1,0,true).splits == 2);
    static_assert(plan_decode_split(1,32768,1280,1,128,4,room).splits == 1);
    static_assert(plan_decode_split(1,16384,1280,1,128,4,0).splits == 1);
    static_assert(plan_decode_split(1,512,5120,1,128,0,room).splits == 1);
    static_assert(plan_decode_split(1,512,5120,1,128,2,4096).splits == 2);
    static_assert(plan_decode_split(17,512,5120,1,128,2,room).splits == 10);
    static_assert(plan_decode_split(16,1280,5120,1,128,4,room).splits == 7);
    static_assert(plan_decode_split(32,512,5120,1,128,4,room).splits == 8);
    for (unsigned sms : {16u, 72u, 126u, 128u, 144u, 192u})
        for (unsigned m = 1; m <= 64; ++m) {
            const auto p = plan_decode_split(m, 1280, 5120, 1, sms, 2, room);
            assert((p.tiles * p.splits >= sms || p.splits == 5) && p.partial_bytes <= room);
            unsigned cursor = 0;
            for (unsigned s = 0; s < p.splits; ++s) {
                assert(cursor == s * 40 / p.splits);
                cursor = (s + 1) * 40 / p.splits;
            }
            assert(cursor == 40);
        }
    partitions();
    routed_slots();
    {
        using namespace fitq20;
        unsigned data{};
        float scale{};
        Fitq20Weight w{&data, &scale};
        w.rows = 256;
        w.cols = 1024;
        w.code = Code::fq2;
        w.rot_in = 1024;
        w.rot_out = 128;
        w.layout = 1;
        Fitq20ExpertSlot a{w, w, w};
        swap(a.down.rows, a.down.cols);
        a.down.rot_in = 128;
        array batch{a, a};
        assert(supports_stream_decode(batch));
        batch[1].up.code = Code::fq3;
        assert(!supports_stream_decode(batch));
        batch[1] = a;
        batch[1].down.rot_in = 256;
        assert(!supports_stream_decode(batch));
        batch[1] = a;
        batch[1].gate.layout = 0;
        assert(!supports_stream_decode(batch));
        batch[1] = a;
        batch[1].down.rot_out = 256;
        assert(!supports_stream_decode(batch));
        assert(!supports_stream_decode({}));
    }
    char temp[] = "/tmp/dsv41-dual-XXXXXX";
    assert(mkdtemp(temp));
    checkpoints(temp);
    fused_rotation(temp);
    stage2_checkpoint(temp);
    fs::remove_all(temp);
    if (argc > 1) {
        Config c(argv[1]);
        assert(c.format == CheckpointFormat::Mxfp4Fp8 && c.num_layers == 40 && c.num_heads == 64);
        assert(c.num_routed_experts == 384 && c.max_position_embeddings == 1048576);
        assert(count(c.mx.begin(), c.mx.end(), true) == 40 && c.files.contains("layers.39.ffn.experts.383.w2.weight"));
        cout << "PASS original MXFP4/FP8 config and index\n";
    }
    cout << "PASS TP1-4, T-13, T-14, T-29 reference, hybrid and FITQ v2 rank plans\n";
}
