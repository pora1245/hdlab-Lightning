// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_prefill.cuh"
#include "quant/fitq20/fitq20_decode.hpp"
#include "comm/q8_layout.hpp"
#include "quant/fitq20/fitq20_twostage_plan.hpp"
#include <array>
#include <vector>
#include <cstdio>
#include <cstdlib>
using namespace hdlab::fitq20;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed line %d\n",__LINE__); std::abort(); } } while (0)
int main() {
    // Same low byte, different Q3 quads. A byte-indexed LUT cannot
    // represent this checkpoint's circular state.
    for (unsigned phase = 0; phase < 4; ++phase) {
        CHECK(detail::eval_coarse_quad(ModeId::Q3,0,phase,0) !=
              detail::eval_coarse_quad(ModeId::Q3,256,phase,0));
    }
    // Fold after the wrapping phase multiplications. The sum of three
    // nibbles is at most 45, so no carries cross byte boundaries.
    unsigned state = 0;
    for (unsigned phase=0; phase<4; ++phase) {
        for (unsigned i=0; i<65536; ++i) {
            state = 1664525u*state + 1013904223u;
            const unsigned a = state*K0(phase), b = state*K1(phase);
            const unsigned fold = (a&0x0f0f0f0fu) + ((a>>4)&0x0f0f0f0fu) + (b&0x0f0f0f0fu);
            CHECK(fold == detail::eval_coarse_quad(ModeId::Q3,state,phase,0));
        }
    }
    // A hot expert must produce parallel strips, not a single serial job.
    // The last strip alone may be short. Check the worst case queue bound.
    for (unsigned n=1; n<=65535; ++n) {
        for (bool wide : {false,true}) {
            const unsigned small = wide ? unsigned(n%64 && n%64<=32) : (n+31)/32;
            const unsigned large = wide ? (n+63)/64-small : 0;
            CHECK(large+small == hdlab::fitq20::prefill::job_capacity(n,1,wide?64:32));
            const unsigned padded = 64*large+32*small;
            CHECK(n <= padded && padded-n < 32);
            CHECK(!wide || small<=1);
        }
    }
    static_assert(sizeof(hdlab::fitq20::prefill::Job)==12);
    alignas(16) float storage[4]{};
    for (auto [h,d,k,experts] : {std::array<unsigned,4>{2560,640,10,512},
                                 {6144,2048,8,288}, {4096,2048,6,384}, {5120,2304,6,192}}) {
        auto weight = [&](unsigned n,unsigned c) {
            return Fitq20Weight{storage,storage,nullptr,nullptr,n,c,Code::fq2,1.f,1,1,128,1};
        };
        Fitq20ExpertSlot e{weight(d,h),weight(d,h),weight(h,d)};
        for (unsigned rot : {1,128,512,1024}) {
            if (h%rot) continue;
            e.gate.rot_in = e.up.rot_in = rot;
            CHECK(!prefill_plan({&e,1},h,16,k,1).tile);
            CHECK(prefill_plan({&e,1},h,17,k,10000).tile == 32);
            CHECK(prefill_plan({&e,1},h,32,k,1).tile == 32);
            CHECK(prefill_plan({&e,1},h,33,k,1).tile == 64);
            CHECK(prefill_plan({&e,1},h,256,k,1).tile == 64);
        }
        std::vector<Fitq20ExpertSlot> local(experts/2,e);
        CHECK(prefill_plan(local,h,32*experts/k,k,1,experts).tile == 64);
        CHECK(prefill_plan(local,h,(64*experts+k-1)/k,k,1,experts).tile == 64);
        e.down.rot_in = 256;
        CHECK(!prefill_plan({&e,1},h,256,k,1).tile);
        e.down.rot_in = 128;
        e.gate.code = e.up.code = Code::fq4;
        CHECK(prefill_plan({&e,1},h,256,k,1).tile == 32);
        e.up.code = Code::fq2;
        CHECK(!prefill_plan({&e,1},h,256,k,1).tile);
        const auto bytes = prefill_bytes(2048,h,d,k,experts);
        CHECK(bytes && bytes <= (128ull<<20));
        std::printf("h=%u d=%u k=%u experts=%u bytes=%llu\n",h,d,k,experts,(unsigned long long)bytes);
    }
    CHECK(!prefill_bytes(65536,128,128,1,1));
    CHECK(!prefill_bytes(1,128,128,2,0));
    CHECK(prefill_bytes(2048,5120,1152,1,0) < (2304ull*5120*2));
    using Columns = hdlab::epilogue::OutputColumns;
    CHECK(Columns::parse_parts(nullptr)==4 && Columns::parse_parts("2")==2 && Columns::parse_parts("11")==4);
    CHECK(Columns::parse_parts("1")==1 && Columns::parse_parts("4")==4);
    CHECK(Columns::parse_parts("8")==8 && Columns::parse_parts("0")==4);
    CHECK(Columns::fit(512,8)==4 && Columns::fit(1024,8)==8);
    CHECK(!Columns::supported(384) && !Columns::supported(576));
    for (unsigned width : {512u,640u,2560u,3584u,5120u,6144u}) {
        CHECK(Columns::supported(width));
        for (unsigned requested : {1u,2u,4u,8u}) for (unsigned m : {64u,1147u,3103u,4063u,4096u,8192u}) {
            const unsigned parts = Columns::fit(width,requested);
            size_t words = 0;
            for (unsigned i=0; i<parts; ++i) {
                const auto first = Columns::boundary(width,i,parts), end = Columns::boundary(width,i+1,parts);
                CHECK(first < end && !((first|end)%128));
                CHECK(words == size_t(first)*m/64*17);
                for (unsigned col=first; col<end; col+=128) {
                    const size_t scales = words + size_t(m)*32;
                    const size_t next = size_t(col+128)*m/64*17;
                    CHECK(scales+2*m == next);
                    for (unsigned r : {0u,m/2,m-1}) {
                        const auto lo = hdlab::comm::rows::ce_index(m,width,r,col);
                        const auto hi = hdlab::comm::rows::ce_index(m,width,r,col+124);
                        CHECK(lo.data == words+32*r && hi.data == lo.data+31);
                        CHECK(lo.scale == scales+2*r && hi.scale == lo.scale+1);
                        CHECK(hi.data < scales && hi.scale < next);
                    }
                    words = next;
                }
            }
            CHECK(words == size_t(width)*m/64*17);
        }
    }
    namespace pf = hdlab::fitq20::prefill;
    for (unsigned rows : {64u,65u,1147u,2048u,3103u,4063u,4096u,8192u}) {
        for (auto [width,count] : {std::array<unsigned,2>{2304,192}, {1152,384}}) {
            const auto bytes = prefill_bytes(rows,5120,width,6,count);
            CHECK(bytes && bytes%256==0 && bytes<=uint64_t(rows)*32768);
            CHECK(rows>4096 || bytes<=128ull*1024*1024);
            std::printf("rows=%u width=%u experts=%u routed_bytes=%llu\n",
                        rows,width,count,(unsigned long long)bytes);
        }
    }
    // Exact capacity checks for TP2 EP and column-sharded experts.
    for (unsigned m : {1024u,4096u,8192u,16384u}) {
        const unsigned slots=6*m;
        for (auto [d,e] : {std::array<unsigned,2>{2304,192},{1152,384}}) {
            const auto ax=rht_workspace_bytes(slots,5120,5120);
            const auto partial=2ull*slots*5120;
            const auto extra=2ull*m*32768-rht_workspace_bytes(m,5120,5120);
            const auto p=pf::s8::batches(slots,5120,d,e,extra,ax,partial);
            CHECK(p.batch && p.batch<=e && p.exchange<=partial);
            const auto bytes=ax+p.queue+p.packed*p.batch;
            CHECK(bytes<=extra);
            CHECK(pf::s8::batches(slots,5120,d,e,bytes-1,ax,partial).batch==p.batch-1);
            CHECK(!pf::s8::batches(slots,5120,d,e,extra,ax,p.exchange-1).batch);
            CHECK(prefill_bytes(m,5120,d,6,e) && prefill_bytes(m,5120,d,6,e)<=m*32768ull);
            // The compact arena aliases partial with O. Q also holds both
            // shared projections and the shared/routed activation basis.
            const auto reserve=rht_workspace_bytes(m,5120,5120)+2ull*2304*5120;
            const auto shared=std::max<uint64_t>(2304ull*5120*2,moe_routed_workspace_bytes(512,5120,2304,1));
            const auto idle=extra-(reserve>shared ? reserve : 0);
            const auto q=pf::s8::batches(slots,5120,d,e,idle,ax,partial);
            CHECK(q.batch<=p.batch && (!q.batch || ax+q.queue+q.batch*q.packed<=idle));
            CHECK(q.batch>0);
            std::printf("Q-only m=%u width=%u batch=%u available=%llu\n",m,d,q.batch,idle);
            for (auto code : {Code::fq2,Code::fq2p5,Code::fq3,Code::fq3p5,Code::fq4,Code::fq4p5,Code::plain8}) {
                const auto weight=[&](unsigned n,unsigned k) {
                    return Fitq20Weight{storage,storage,nullptr,nullptr,n,k,code,1.f,1,1,128,1};
                };
                std::vector<Fitq20ExpertSlot> table(e,{weight(d,5120),weight(d,5120),weight(5120,d)});
                CHECK(prefill_plan(table,5120,m,6,127).tile);
            }
            std::printf("m=%u slots=%u width=%u batch=%u bytes=%llu available=%llu\n",m,slots,d,
                        p.batch,(unsigned long long)bytes,(unsigned long long)extra);
        }
    }
    CHECK(pf::split_bytes(6,5120,2304) == 6*2*40*2304*4);
    for (unsigned sms : {1u,32u,92u,128u,200u}) {
        for (unsigned slots : {1u,6u,19u,128u,4096u}) {
            const auto parts=pf::split_parts(slots,18,40,sms);
            CHECK(parts<=40 && (parts!=0)==(slots*18<2*sms));
            if (parts) {
                std::array<unsigned,40> visited{};
                for (unsigned z=0; z<parts; ++z)
                    for (unsigned k=z; k<40; k+=parts) ++visited[k];
                for (auto n : visited) CHECK(n==1);
            }
        }
    }
    for (unsigned t : {8,32,64}) for (unsigned n=1;n<2048;++n) {
        for (unsigned e : {1,2,3,7,31,33,128,257}) {
            unsigned q=0;
            for (unsigned i=0;i<e;++i) q += (n/e + unsigned(i<n%e) + t-1)/t;
            const unsigned cap = hdlab::fitq20::prefill::job_capacity(n,e,t);
            CHECK(q<=cap && cap<=n);
            const auto live = std::min(n,e);
            CHECK((live-1)+(n-live+t)/t==cap);
        }
    }
}
