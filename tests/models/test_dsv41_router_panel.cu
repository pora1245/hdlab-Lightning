// SPDX-License-Identifier: Apache-2.0
#include "models/deepseek_v41_flash/dsv41_ops.hpp"
#include "models/deepseek_v41_flash/dsv41_plan.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"router line %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)
#define CU(x) CHECK((x)==cudaSuccess)

namespace {
template<class T> struct Device {
    T* p{};
    explicit Device(size_t n) { CU(cudaMalloc(&p,n*sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        CU(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    void read(std::vector<T>& v) const {
        CU(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost));
    }
    ~Device() { CU(cudaFree(p)); }
};

void panel(int device, int m) {
    constexpr int k=5120, n=384, top=6;
    const size_t bytes=size_t(m)*n*8*sizeof(float);
    unsigned seed=997;
    auto random=[&] {
        seed=1664525u*seed+1013904223u;
        return __float2bfloat16(float(int((seed>>8)%2049)-1024)/8192);
    };
    std::vector<__nv_bfloat16> x(m*k), w(n*k);
    std::generate(x.begin(),x.end(),random);
    std::generate(w.begin(),w.end(),random);
    // Row zero ties all global IDs. Row one has a close sixth/seventh
    // boundary and equal winners spanning warps and N panels.
    std::fill_n(x.begin(),2*k,__float2bfloat16(0.f));
    x[k]=__float2bfloat16(1.f);
    constexpr int winners[]{1,34,127,193,256,383};
    for (int i=0;i<n;++i) w[i*k]=__float2bfloat16(0.f);
    for (int e:winners) w[e*k]=__float2bfloat16(.001f);
    w[0]=__float2bfloat16(.00099f);
    Device<__nv_bfloat16> input(x), gate(w);
    Device<float> bias(std::vector<float>(n,0.f)), weights(m*top);
    Device<int> ids(m*top);
    Device<unsigned char> scratch(bytes);
    std::vector<int> ref_ids, actual(m*top);
    std::vector<float> ref_weights, scores(m*top);
    auto run=[&](cudaStream_t stream=nullptr) {
        CHECK(!sm80_router_topk_panel(input.p,gate.p,bias.p,weights.p,ids.p,scratch.p,bytes,
                                      m,k,n,top,1.5f,stream));
    };
    cudaEvent_t a{},b{};
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int on:{0,1,1,0}) {
        CHECK(!setenv("HDLAB_DSV41_ROUTER_WIDE_TILE",on?"1":"0",1));
        CU(cudaMemset(ids.p,0xff,m*top*sizeof(int)));
        CU(cudaMemset(weights.p,0xff,m*top*sizeof(float)));
        run();
        // Capture a separate untimed launch after lazy initialization.
        // Equal output alone cannot detect a silent mode-2 fallback.
        cudaStream_t probe{};
        cudaGraph_t graph{};
        CU(cudaStreamCreateWithFlags(&probe,cudaStreamNonBlocking));
        CU(cudaStreamBeginCapture(probe,cudaStreamCaptureModeThreadLocal));
        run(probe);
        CU(cudaStreamEndCapture(probe,&graph));
        size_t count{};
        CU(cudaGraphGetNodes(graph,nullptr,&count));
        CHECK(count==2);
        cudaGraphNode_t nodes[2];
        CU(cudaGraphGetNodes(graph,nodes,&count));
        int gemms=0;
        for (auto node:nodes) {
            cudaKernelNodeParams p{};
            CU(cudaGraphKernelNodeGetParams(node,&p));
            if (p.gridDim.z==unsigned(m/64)) {
                CHECK(p.gridDim.y==1 && p.gridDim.x==(on?6u:12u) && p.blockDim.x==(on?256u:128u));
                ++gemms;
            }
        }
        CHECK(gemms==1);
        CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(probe));
        CU(cudaEventRecord(a));
        constexpr int repeat=20;
        for (int i=0;i<repeat;++i) run();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms{};
        CU(cudaEventElapsedTime(&ms,a,b));
        CHECK(ms>0);
        ids.read(actual);
        weights.read(scores);
        for (int i=0;i<top;++i) CHECK(actual[i]==i && actual[top+i]==winners[i]);
        for (int r=0;r<m;++r) {
            float sum=0;
            for (int t=0;t<top;++t) {
                const int i=r*top+t;
                CHECK(actual[i]>=0 && actual[i]<n && scores[i]>=0);
                for (int j=r*top;j<i;++j) CHECK(actual[j]!=actual[i]);
                sum+=scores[i];
            }
            CHECK(std::abs(sum-1.5f)<1.e-5f);
        }
        if (ref_ids.empty()) {
            ref_ids=actual;
            ref_weights=scores;
        }
        CHECK(ref_ids==actual && !std::memcmp(scores.data(),ref_weights.data(),scores.size()*sizeof(float)));
        std::printf("PASS router device=%d m=%d on=%d top6=exact ties=exact bit_diff=0 ms=%.6f\n",
                    device,m,on,ms/repeat);
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
}
} // namespace

int main() {
    int count{};
    CU(cudaGetDeviceCount(&count));
    CHECK(count>0);
    for (int dev=0;dev<count;++dev) {
        CU(cudaSetDevice(dev));
        const int sms=hdlab::dsv41::device_sms(dev);
        CHECK(sms>0 && sms<=(2048/64)*(384/64));
        hdlab::dsv41::set_runtime_group_min_sm(sms);
        for (int m : {2048,4096,8192}) panel(dev,m);
    }
}
