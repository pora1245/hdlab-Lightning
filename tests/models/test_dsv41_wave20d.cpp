#include "dsv41_weight_plan.hpp"
#include "dsv41_attn_plan.hpp"
#include <cassert>
#include <string>

using namespace hdlab;
using namespace hdlab::dsv41;

int main() {
    constexpr auto dp = "HDLAB_DSV41_DP_ATTN_MIN_ROWS";
    constexpr auto local = "HDLAB_DSV41_LOCAL_SAMPLE_MIN_ROWS";
    int sms[]{108, 108};
    auto use_dp = [&](int m, int priority = -1) {
        return DynamicAttnScheduler::plan_step(m, sms, 2, true, AttnPolicy::Auto, priority).mode
            == AttnStepMode::DpAttention;
    };
    unsetenv(dp);
    unsetenv(local);
    assert(!use_dp(16) && !use_dp(23) && use_dp(24) && use_dp(32) && !use_dp(32, 0));
    assert(!local_sampling(true,true,true,false,1) && local_sampling(true,true,true,false,2));
    for (int cutoff : {1,2,4,8,16,24,32,999}) {
        for (auto key : {dp,local}) setenv(key,std::to_string(cutoff).c_str(),1);
        for (int m = 1; m <= 32; ++m) {
            assert(use_dp(m) == (m >= cutoff));
            assert(local_sampling(true,true,true,false,m) == (m >= cutoff));
            assert(!local_sampling(true,false,true,false,m));
        }
    }
    setenv(dp, "0", 1);
    setenv(local, "3x", 1);
    assert(!use_dp(15) && local_sampling(true,true,true,false,2));
    // L14 must use the second hash plane both before and after compaction.
    std::vector<HashRow> hashes(8);
    for (unsigned i=0; i<hashes.size(); ++i)
        for (unsigned j=0; j<24; ++j) {
            hashes[i][0][j]=0;
            hashes[i][1][j]=1+(i*24+j)%37;
        }
    EngramUnique unique;
    unique.reserve(8);
    std::vector<uint64_t> keys(8*24);
    auto count=unique.compact(hashes,1,keys);
    assert(count==37);
    auto compact=unique.resident(count);
    std::vector<uint8_t> src(264*48), dst(264*8*24);
    for (unsigned j=0; j<count; ++j)
        src[j*264]=compact[j/24][1][j%24];
    unique.expand_range(src.data(), dst.data(), 0, 8*24);
    for (unsigned j=0; j<8*24; ++j)
        assert(dst[j*264]==hashes[j/24][1][j%24]);

    // Each owned TP2 row publishes one packet and the other rank consumes it.
    for (int m=1; m<=32; ++m) {
        auto step=DynamicAttnScheduler::plan_step(m,sms,2,true,AttnPolicy::DpOnly);
        int sends=0, takes=0;
        for (int j=0; j<m; ++j) for (int r=0; r<2; ++r) {
            const auto slice=step.ranks[r];
            bool owned=j>=slice.slot_begin && j<slice.slot_begin+slice.slot_count;
            sends+=owned;
            takes+=!owned;
        }
        assert(sends==m && takes==m);
    }
    unsigned masks[2]{};
    std::vector<Request> q(31);
    int token[]{1};
    for (int i = 0; i < 31; ++i) {
        q[i].slot = i;
        q[i].input = token;
        q[i].active_rows = 1;
    }
    assert(can_pad_decode(q));
    for (auto& s : q) s.sampling.mask = masks;
    assert(can_pad_decode(q));
    q.back().sampling.mask = masks + 1;
    assert(!can_pad_decode(q));
    q.back().sampling.mask = nullptr;
    assert(!can_pad_decode(q));
    Options o;
    o.device_ids = {0,1};
    o.rows = 4096;
    o.slots = 32;
    o.context = 65536;
    o.format = CheckpointFormat::Fitq20;
    o.draft_max_k = 200;
    assert(o.priority_rows() == 128);
    o.draft_max_k = 4;
    assert(o.priority_rows() == 64);
    PanelSplit split;
    q.front().priority = true;
    assert(split.prepare(o, Phase::Target, q, 32));
    assert(split.priority_reqs.size()==1 && split.worker_reqs.size()==30);
    comm::ProbeTable t{};
    t.count = 2;
    RankWeightsPlan w[2]{};
    for (auto& rank : w) {
        rank.hidden = 5120;
        rank.local_experts = 192;
        rank.head_rows = sample_vocab / 2;
    }
    RankCapsC base[2]{}, green[2]{};
    ArenaConfigC c{};
    c.pages = o.pool_pages = o.context / 64;
    plan_workspaces(o,t,c,w,{},base,false);
    o.green_cfg.enabled = true;
    plan_workspaces(o,t,c,w,{},green,false);
    auto lane = o;
    lane.rows = o.priority_rows();
    auto delta = green[0].F - base[0].F;
    assert(delta == green[1].F - base[1].F + sampler_bytes(o.slots,lane.history_capacity()));
    assert(delta >= (32ull<<20) + ring_bytes(lane,5120));
    constexpr uint64_t budget = 80ull<<30, guard = 512ull<<20, page = 1ull<<20;
    assert((budget - guard - green[0].F)/page < (budget - guard - base[0].F)/page);
}
