// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_reuse_plan.hpp"
#include "wave18_routes.hpp"
#include <bit>
#include <iostream>
#include <numeric>
#include <set>

using namespace hdlab::fitq20::prefill;
using namespace hdlab::fitq20::prefill::s8;
using namespace mixed;
static void check(bool v) { if (!v) throw std::runtime_error("queue invariant"); }
static size_t seen[2],visits,launched;
static void verify(const Codes& codes,const std::vector<unsigned>& counts,unsigned phase,unsigned tiles,bool measured) {
    const unsigned slots=std::accumulate(counts.begin(),counts.end(),0u);
    unsigned prefix[2][16]{};
    for (unsigned e=0;e<local;++e) {
        prefix[0][codes[e][phase]]+=long_jobs(counts[e]);
        prefix[1][codes[e][phase]]+=short_jobs(counts[e]);
    }
    Layout layout{0,0,tiles};
    std::vector<unsigned> expected;
    for (unsigned h=0;h<2;++h) {
        for (unsigned c=0;c<16;++c) {
            const auto n=prefix[h][c];
            prefix[h][c]=layout.total;
            layout.total+=n;
            expected.insert(expected.end(),n,c);
        }
        if (!h) layout.full=layout.total;
    }
    check(layout.total<=job_capacity(slots,local,128));
    std::vector<Job> jobs(layout.total);
    for (unsigned e=0;e<local;++e)
        for (unsigned f=0;f<counts[e];f+=128) {
            const unsigned n=std::min(128u,counts[e]-f);
            const auto idx=prefix[n<=64][codes[e][phase]]++;
            check(idx<layout.total && (idx>=layout.full)==(n<=64));
            jobs[idx]={e,f,n};
            ++seen[n<=64];
        }
    std::vector<unsigned> done(jobs.size()*tiles);
    const unsigned grid=std::min(2u*128,job_capacity(2*slots,local,128)*tiles);
    if (measured) { check(grid<=layout.tasks()); launched+=grid; }
    for (unsigned t=0;t<grid;++t) for (unsigned i=t;i<layout.tasks();i+=grid) {
        const auto task=layout.at(i);
        const Job job=jobs.at(task.job);
        check(job.count && expected[task.job]==codes[job.expert][phase] && task.tile<tiles);
        for (unsigned n=task.tile;n<std::min(tiles,task.tile+1+(job.count<=64));++n) {
            check(++done.at(task.job*tiles+n)==1);
            visits+=job.count;
        }
    }
    for (auto v:done) check(v==1);
}
// Cover all producer groups, including T64's second decode pass and
// the lane split between the two T64 subtiles.
static void producers() {
    for (unsigned t:{64u,128u}) for (unsigned planes:{1u,2u}) {
        const unsigned workers=2*t,threads=workers*planes;
        std::vector<unsigned> hits(512*planes*(128/t));
        for (unsigned raw=0;raw<256*planes;++raw) {
            const unsigned tid=raw%threads,lane=tid%32;
            const unsigned tile=raw/threads,plane=tid/workers;
            for (unsigned k=0;k<256/workers;++k) {
                const unsigned group=tid%workers/32+k*(workers/32);
                for (unsigned i=0;i<2;++i) {
                    const unsigned row=lane/4*16+group*2+i,col=lane%4;
                    const unsigned addr=(tile*planes+plane)*512+row*4+col;
                    check(++hits.at(addr)==1);
                }
            }
        }
        check(std::count(hits.begin(),hits.end(),0u)==0);
    }
    for (unsigned slots:{1u,33u,64u,65u,127u,128u,129u,192u,4096u,98304u,393210u})
        for (unsigned e:{1u,3u,192u,384u,513u})
            check(2*job_capacity(slots,e,128)<=e+job_capacity(slots,e,64));
    for (float peak:{1.e-8f,1.f,127.f,1.e20f}) {
        const unsigned base=std::bit_cast<unsigned>(peak);
        for (float v:{0.f,peak,-peak,peak/65536,-peak/65536,peak/256}) {
            const unsigned q=pack_delta(std::bit_cast<unsigned>(v),base);
            check(q<(1u<<24));
            const float u=std::bit_cast<float>(unpack_delta(q,base));
            check(std::nearbyint(127.f*v/peak)==std::nearbyint(127.f*u/peak));
        }
    }
}
static void precision() {
    // Deliberately unequal block maxima. Compare against exact row A8
    // before a dot, independent of device execution or model weights.
    std::mt19937 gen(38);
    std::normal_distribution<float> normal;
    double ref=0,block=0,packed=0;
    for (unsigned r=0;r<512;++r) {
        float x[2304],peaks[18]{},peak=1.e-8f;
        for (unsigned j=0;j<2304;++j) {
            x[j]=normal(gen)*(1+j/128);
            peak=std::max(peak,std::abs(x[j]));
            peaks[j/128]=std::max(peaks[j/128],std::abs(x[j]));
        }
        for (unsigned j=0;j<2304;++j) {
            auto q=[](float x,float p){return std::nearbyint(x*(127.f/p))*(p/127.f);};
            const float y=q(x[j],peak);
            const auto base=std::bit_cast<unsigned>(peaks[j/128]);
            const float z=std::bit_cast<float>(unpack_delta(pack_delta(std::bit_cast<unsigned>(x[j]),base),base));
            ref+=y*y;
            block+=std::pow(q(x[j],peaks[j/128])-y,2);
            packed+=std::pow(q(z,peak)-y,2);
        }
    }
    std::cout<<"CPU activation rel_l2 block="<<std::sqrt(block/ref)<<" packed="<<std::sqrt(packed/ref)<<'\n';
    check(block>1.e-6*ref && packed<=1.e-6*ref);
}
// End-to-end CPU sensitivity check for the bridge, followed by a
// representative signed dot, output rotation and BF16 rounding.
static float bf16(float v) {
    const auto b=std::bit_cast<unsigned>(v);
    return std::bit_cast<float>((b+0x7fffu+((b>>16)&1u))&0xffff0000u);
}
static void fwht(float* x) {
    for (unsigned d=1;d<128;d*=2) for (unsigned j=0;j<128;++j) if (!(j&d)) {
        const float a=x[j],b=x[j+d];
        x[j]=a+b;
        x[j+d]=a-b;
    }
    for (unsigned j=0;j<128;++j) x[j]*=1.f/std::sqrt(128.f);
}
static void dot_precision() {
    constexpr unsigned k=2304,n=128;
    std::mt19937 gen(973);
    std::normal_distribution<float> normal;
    std::vector<int> weights(k*n);
    for (auto& v:weights) v=int(gen()%46)-22;
    double power=0,diff=0,block=0;
    for (unsigned r=0;r<512;++r) {
        float x[k],peaks[k/128]{},peak=1.e-8f;
        for (auto& v:x) {
            const float g=std::min(1.5f,bf16(normal(gen)));
            v=bf16(g/(1.f+std::exp(-g))*std::clamp(bf16(normal(gen)),-1.5f,1.5f));
        }
        for (unsigned b=0;b<k/128;++b) {
            fwht(x+128*b);
            for (unsigned j=0;j<128;++j) peaks[b]=std::max(peaks[b],std::abs(x[128*b+j]));
            peak=std::max(peak,peaks[b]);
        }
        int a[k],q[k],local[k];
        for (unsigned j=0;j<k;++j) {
            const auto base=std::bit_cast<unsigned>(peaks[j/128]);
            const auto bits=pack_delta(std::bit_cast<unsigned>(x[j]),base);
            const auto lo=static_cast<unsigned short>(bits);
            const auto hi=static_cast<unsigned char>(bits>>16);
            float z=std::bit_cast<float>(unpack_delta(lo|(unsigned(hi)<<16),base));
            a[j]=int(std::nearbyint(x[j]*(127.f/peak)));
            q[j]=int(std::nearbyint(z*(127.f/peak)));
            local[j]=int(std::nearbyint(x[j]*(127.f/peaks[j/128])));
        }
        float y[n],packed[n],blocks[n];
        for (unsigned i=0;i<n;++i) {
            int u=0,v=0;
            float tmp=0;
            for (unsigned b=0;b<k/128;++b) {
                int t=0;
                for (unsigned j=128*b;j<128*(b+1);++j) {
                    const int w=weights[i*k+j];
                    u+=w*a[j]; v+=w*q[j]; t+=w*local[j];
                }
                tmp+=t*(peaks[b]/127.f);
            }
            y[i]=u*(peak/127.f);
            packed[i]=v*(peak/127.f);
            blocks[i]=tmp;
        }
        fwht(y); fwht(packed); fwht(blocks);
        for (unsigned j=0;j<n;++j) {
            power+=std::pow(bf16(y[j]),2);
            diff+=std::pow(bf16(y[j])-bf16(packed[j]),2);
            block+=std::pow(bf16(y[j])-bf16(blocks[j]),2);
        }
    }
    std::cout<<"CPU synthetic BF16 Down rel_l2 block="<<std::sqrt(block/power)
             <<" packed="<<std::sqrt(diff/power)<<'\n';
    check(power>0 && diff<=1.e-6*power && block>1.e-6*power);
}
int main(int argc,char** argv) {
    check(argc==2);
    std::ifstream f(argv[1]);
    std::set<unsigned> active;
    const auto tables=load(f);
    for (const auto& layer:tables) for (const auto& table:layer) {
        for (auto pair:table) for (auto c:pair) active.insert(c);
        for (unsigned m:{2687u,8192u,16384u}) for (bool skew:{false,true}) {
            std::vector<unsigned> counts(local);
            for (unsigned e:routes(m,skew)) if (e<local) ++counts[e];
            verify(table,counts,0,18,true);
            for (auto n:{10u,5u,1u}) verify(table,counts,1,n,n==10);
        }
        std::vector<unsigned> counts(local);
        for (unsigned n:{0u,1u,63u,64u,65u,127u,128u,129u,192u,193u,257u}) {
            counts[0]=n;
            verify(table,counts,0,3,false);
        }
    }
    check(seen[0] && seen[1] && active.size()==9);
    std::cout<<"PASS codes=9 rank_layers=80 pooled=2 grid_CTAs="<<launched<<" empty_code_CTAs=0 T128="<<seen[0]
             <<" T64="<<seen[1]<<" row_tiles="<<visits<<'\n';
    producers();
    precision();
    dot_precision();
}
