// SPDX-License-Identifier: Apache-2.0
#include "models/deepseek_v41_flash/dsv41_ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace hdlab::dsv41;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr,"CUDA %s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}
struct Buffers {
    std::vector<void*> items;
    template<class T> T* copy(const std::vector<T>& v) {
        T* p{};
        check(cudaMalloc(&p,v.size()*sizeof(T)));
        items.push_back(p);
        check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Buffers() { for (auto p:items) check(cudaFree(p)); }
};


static bool compare(int page, int width, bool holes) {
    constexpr int m=35;
    int count=(width+page-1)/page;
    std::vector<int> pages(count),visible(m);
    for (int i=0;i<count;++i) pages[i]=count-1-i;
    if (holes) { pages[2]=-1; pages[5]=count; }
    std::vector<uint8_t> kv(count*page*68);
    unsigned seed=7;
    auto next=[&]{ return seed=1664525u*seed+1013904223u; };
    for (int i=0;i<count;++i) for (int j=0;j<page*68;++j)
        kv[i*page*68+j]=j<page*64 ? next()>>24 : 122+(next()>>28)%9;
    std::vector<BFloat> q(m*4096);
    std::vector<float> weights(m*32);
    for (auto& x:q) x=__float2bfloat16((int(next()>>16)-32768)*.025f);
    for (auto& w:weights) w=(int(next()>>16)-32768)*.000013f;
    const int edge[]{0,1,page-1,page,page+1,127,128,129,511,512,513,width-1,width};
    for (int i=0;i<m;++i) visible[i]=i<13 ? edge[i] : width;
    std::fill_n(weights.end()-64,32,0x1p-130f); // verify non-FTZ weights
    std::fill_n(weights.end()-32,32,0.f); // every key ties across the cutoff
    Buffers mem;
    auto* x=mem.copy(q);
    auto* w=mem.copy(weights);
    Pages p{mem.copy(kv),mem.copy(pages),page,count};
    auto* lens=mem.copy(visible);
    std::vector<int> top(m*512), baseline;
    auto* ids=mem.copy(top);
    const size_t bytes=16<<20;
    auto* scratch=mem.copy(std::vector<uint8_t>(bytes));
    std::vector<float> scores(m*width),reference;
    for (auto flag : {"0","1"}) {
        setenv("HDLAB_DSV41_MQA_TC_PREFILL",flag,1);
        check(cudaMemset(scratch,0xff,bytes));
        if (index_select(x,w,p,lens,m,width,{ids,nullptr,nullptr,0},scratch,bytes,nullptr)) return false;
        check(cudaMemcpy(top.data(),ids,top.size()*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(scores.data(),scratch,scores.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (*flag=='0') { baseline=top; reference=scores; continue; }
        if (top!=baseline) { std::fprintf(stderr,"Top-512 mismatch page=%d width=%d\n",page,width); return false; }
        for (int r=0;r<m;++r) {
            std::vector<int> expected;
            const auto* row=scores.data()+r*width;
            for (int c=0;c<width;++c) {
                if (c>=visible[r] || unsigned(pages[c/page])>=unsigned(count)) {
                    if (row[c]!=-INFINITY) return false;
                } else {
                    if (!std::isfinite(row[c]) || std::memcmp(row+c,&reference[r*width+c],sizeof(float))) return false;
                    expected.push_back(c);
                }
            }
            std::stable_sort(expected.begin(),expected.end(),[&](int a,int b){return row[a]>row[b];});
            if (expected.size()>512) expected.resize(512);
            std::sort(expected.begin(),expected.end());
            expected.resize(512,-1);
            if (!std::equal(expected.begin(),expected.end(),top.begin()+r*512)) return false;
        }
    }
    if (width > candidate_keys) {
        // Produce actual L20 lists, including short/empty rows, and compare
        // restricted scores from an independent query with the dense mask.
        visible[13]=candidate_keys;
        visible[14]=candidate_keys+1;
        visible[15]=width-3;
        lens=mem.copy(visible);
        auto* blocks=mem.copy(std::vector<int>(m*candidate_blocks));
        if (index_select(x,w,p,lens,m,width,{ids,blocks,nullptr,0},scratch,bytes,nullptr)) return false;
        std::reverse(q.begin(),q.end());
        x=mem.copy(q);
        std::vector<int> selected(m*candidate_blocks);
        check(cudaMemcpy(selected.data(),blocks,selected.size()*4,cudaMemcpyDeviceToHost));
        for (auto flag : {"0","1"}) {
            setenv("HDLAB_DSV41_MQA_PRUNE",flag,1);
            check(cudaMemset(scratch,0xff,bytes));
            if (index_select(x,w,p,lens,m,width,{ids,nullptr,blocks,193},scratch,bytes,nullptr)) return false;
            check(cudaMemcpy(top.data(),ids,top.size()*4,cudaMemcpyDeviceToHost));
            check(cudaMemcpy(scores.data(),scratch,scores.size()*4,cudaMemcpyDeviceToHost));
            if (*flag=='0') { baseline=top; reference=scores; continue; }
            if (top!=baseline) { std::fprintf(stderr,"restricted Top-512 mismatch width=%d\n",width); return false; }
            for (int r=0;r<m;++r) for (int c=0;c<candidate_keys;++c) {
                int key=candidate_key(selected.data()+r*candidate_blocks,visible[r],c);
                const float expected=key<0 ? -INFINITY : reference[r*width+key];
                if (std::memcmp(&expected,&scores[r*candidate_keys+c],sizeof(float))) {
                    std::fprintf(stderr,"candidate mismatch r=%d col=%d key=%d\n",r,c,key);
                    return false;
                }
            }
        }
        if (width==32767) std::printf("restricted width=%d columns=%d holes=%d bit_diff=0\n",
                                      width,candidate_keys,int(holes));
    }
    return true;
}
int main() {
    int devices{};
    check(cudaGetDeviceCount(&devices));
    if (!devices) return 1;
    for (int i=0;i<devices;++i) {
        check(cudaSetDevice(i));
        for (int page : {32,64,33})
            for (bool holes : {false,true})
                if (!compare(page,1031,holes)) return 1;
        if (!compare(64,16385,true) || !compare(64,32767,false) || !compare(33,32767,true)) return 1;
        std::printf("MQA device=%d exact=1\n",i);
    }
    std::puts("PASS paged MQA Top-512");
}
