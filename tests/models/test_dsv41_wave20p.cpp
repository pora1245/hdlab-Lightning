// SPDX-License-Identifier: Apache-2.0
// CPU-only checks for the same dispatch and placement helpers used by SM80.
#include "dsv41_ops.hpp"
#include "dsv41_mhc_plan.hpp"
#include "dsv41_expert_plan.hpp"
#include "dsv41_yoco.hpp"
#include "dsv41_panels.hpp"
#include "quant/fitq20/fitq20_prefill.cuh"
#include "quant/fitq20/fitq20_reuse_plan.hpp"
#include <cassert>
#include <iostream>

using namespace hdlab;
using namespace hdlab::dsv41;

// Sparse BF16 dot with one nonzero product per occupied K128 stripe.
// Model the warp-zero partial in mhc_mix_tc_partial, then mhc_finish's
// eight strided sums. All other warp contributions are exactly zero.
static float mix_witness(int splits) {
    float partial[32]{}, lane[8]{};
    for (int stripe : {0,8,16}) {
        float product = stripe == 0 ? 0x1p25f : stripe == 8 ? -0x1p25f : 1.f;
        partial[stripe % splits] += product;
    }
    for (int i=0; i<splits; ++i) lane[i%8] += partial[i];
    return std::accumulate(lane,lane+8,0.f);
}

static void mix_schedule(int rows,int prefix) {
    const int suffix = rows-prefix;
    auto schedule = [rows](int n,int cut) {
        std::vector<int> result;
        for (int base=0; base<n;) {
            int count = mhc_panel_rows(base,n,rows,cut);
            assert(count>0 && count<=512 && base+count<=n);
            result.insert(result.end(),count,mhc_tc_splits(count,20480,126,32));
            base += count;
        }
        return result;
    };
    const auto old = schedule(rows,0);
    const auto merged = schedule(rows,prefix);
    auto ref = schedule(prefix,0);
    const auto tail = schedule(suffix,0);
    ref.insert(ref.end(),tail.begin(),tail.end());
    assert(merged==ref && schedule(suffix,prefix)==tail);
    assert(merged[prefix-385]==16 && merged[prefix-384]==21 && merged[prefix]==16);
    assert(merged[rows-128]==16 && merged[rows-127]==32);
    assert(old[prefix-1]==16 && old.back()==16);
    assert(std::inner_product(old.begin(),old.end(),ref.begin(),0,
                              std::plus<int>{},std::not_equal_to<int>{})==511);
    assert(mix_witness(old.back())==0.f && mix_witness(merged.back())==1.f);
    assert(mix_witness(merged[prefix-1])==1.f);
}

static void crossing(int end,int start,int prefix) {
    mix_schedule(end-start,prefix);
    auto plan=CedPlan::make(end,{},CedMode::Exact,false);
    assert(plan.crossing_prefix(start,end-start)==prefix && end-start-prefix==2687);
    assert(plan.crossing_prefix(start,prefix)==0 && plan.crossing_prefix(plan.split,2687)==0);
    CedProgress split{},merged{};
    if (start) {
        split.commit(plan,0,start);
        merged.commit(plan,0,start);
    }
    split.commit(plan,start,prefix);
    split.commit(plan,plan.split,128);
    merged.commit(plan,start,prefix+128);
    assert(merged.floor==plan.split && merged.floor==split.floor && merged.valid_after==split.valid_after);
    assert(!plan.publishable(plan.split+128) && !direct_window_span(plan.split,1,merged.floor,false));
    merged.commit(plan,plan.split+128,end-plan.split-128);
    assert(!merged.floor && plan.publishable(end));
    std::vector<int> tokens(end);
    std::iota(tokens.begin(),tokens.end(),0);
    Request req{0,tokens};
    Output out{};
    int cursor=0;
    prefill_panels({&req,1},16384,{&out,1},[&](const auto& batch) {
        assert(batch.size()==1 && batch[0].input.front()==cursor);
        cursor+=batch[0].input.size();
        if (cursor<end) assert(batch[0].next_input.front()==cursor && batch[0].next_input.back()==end-1);
        else assert(batch[0].next_input.empty());
        return std::vector<Output>(1);
    });
    assert(cursor==end);
}

static void reuse() {
    using namespace fitq20;
    using namespace fitq20::prefill;
    static_assert(geometry(Code::fq2p5).mode_id==ModeId::Q3);
    for (unsigned i=0;i<unsigned(Code::invalid);++i) {
        auto c=Code(i);
        assert(geometry(reuse_cap(c)).W==(geometry(c).W<=24 ? 24u : 64u));
    }
    for (unsigned n=0;n<4097;++n) for (auto tile:{128u,256u}) {
        unsigned rows=0,jobs=0;
        for (unsigned b=0;b<4;++b) {
            const auto count=s8::bucket_jobs(n,tile,b);
            for (unsigned j=0;j<count;++j) {
                const unsigned off=(32u<<b)==tile ? j*tile : n-n%tile;
                const auto length=std::min(tile,n-off);
                assert(s8::bucket(length)==b && length>0 && off+length<=n);
                rows+=length;
                ++jobs;
            }
        }
        assert(rows==n && jobs==(n+tile-1)/tile);
    }
}

static void candidates() {
    // Compare register loads with baseline swizzled ldmatrix.x4. Each
    // 8x8 matrix is addressed by the corresponding group of eight lanes.
    int shared[2048],seen[2048]{};
    for (int j=0;j<512;++j) for (int k=0;k<4;++k)
        shared[4*(j^((j/16)&7))+k]=4*j+k;
    for (int h=0;h<2;++h) for (int d=0;d<8;++d)
        for (int lane=0;lane<32;++lane) for (int reg=0;reg<4;++reg) {
            int owner=8*reg+lane/4;
            int j=16*(16*h+owner%16)+2*d+owner/16;
            int ref=shared[4*(j^(owner&7))+lane%4];
            int direct=candidate_fragment(lane,h,d,reg);
            assert(direct==ref && !seen[direct]++);
        }
    for (int n:seen) assert(n==1);
    std::vector<int> blocks(candidate_blocks);
    std::iota(blocks.rbegin(),blocks.rend(),1);
    blocks[17]=-1;
    for (int n:{1,15,16,17,31,32,511,512}) {
        std::vector<int> hits(n);
        for (int y=0;y<(n+15)/16;++y) for (int w=0;w<8;++w) for (int pass=0;pass<2;++pass) {
            int r=candidate_query(y,w,pass);
            if (r>=n) continue;
            ++hits[r];
            const int visible=candidate_keys-9+r;
            for (int j=0;j<candidate_keys;++j) {
                int ref=visible<=candidate_keys ? j : 8*blocks[j/8]+j%8;
                if (ref<0 || ref>=visible) ref=-1;
                assert(candidate_key(blocks.data(),visible,j)==ref);
            }
        }
        for (auto h:hits) assert(h==1);
    }
}

static void traffic() {
    int sms[]={128,126};
    unsetenv("HDLAB_DSV41_EP_TRAFFIC");
    setenv("HDLAB_DSV41_EP_WEIGHT_R0","0.50",1);
    auto p=ExpertPartitionPlan::build(384,2304,sms,MoeBalanceMode::UniformEp);
    for (int e=0;e<384;++e) assert(p.owners[e]==e/192);
    std::vector<double> w(384);
    std::iota(w.begin(),w.end(),1.);
    p.balance_traffic(w,.53);
    double share=0;
    for (int e=0;e<384;++e) {
        int r=p.owners[e];
        if (!r) share+=w[e];
        assert(p.ranks[r][p.local_ids[r][e]].global_expert==e && p.local_ids[1-r][e]==-1);
    }
    assert(std::abs(share/std::accumulate(w.begin(),w.end(),0.)-.53)<.0001);
    setenv("HDLAB_DSV41_EP_WEIGHT_R0","0.53",1);
    auto q=ExpertPartitionPlan::build(384,2304,sms,MoeBalanceMode::UniformEp);
    for (int r=0;r<2;++r) assert(p.ranks[r].size()==192 && q.ranks[r].size()==192);
    double z=0,load=0;
    for (int e=0;e<384;++e) z+=std::pow(e+1.,-1.2);
    for (int e=0;e<384;++e) if (!q.owners[e]) load+=.75/384+.25*std::pow(e+1.,-1.2)/z;
    assert(std::abs(load-.53)<.002);
    unsetenv("HDLAB_DSV41_EP_WEIGHT_R0");
    assert(ExpertPartitionPlan::build(384,2304,sms,MoeBalanceMode::UniformEp).owners == q.owners);
}

int main() {
    crossing(8191,0,5504);
    crossing(32767,16384,13696);
    reuse();
    candidates();
    traffic();
    std::cout<<"PASS crossing, panel lookahead, codec bounds, queue, candidate mapping and EP\n";
}
