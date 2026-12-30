// SPDX-License-Identifier: Apache-2.0
// Standalone GPU test. All buffers and test inputs are created before timing.
#include "fitq20_bench.cuh"

static unsigned sms;
static void* handle;
template<class T,class Fn>
void ab(Arena& a,const char* name,Code code,unsigned m,unsigned skew,T* y,size_t n,
        double ops,const char* toggle,Fn run,bool deterministic=false) {
    T* reference=a.alloc<T>(n);
    auto* repeated=deterministic ? a.alloc<T>(n) : nullptr;
    auto* error=a.alloc<Error>(1);
    cudaEvent_t start{},stop{};
    CU(cudaEventCreate(&start)); CU(cudaEventCreate(&stop));
    for (int pass=0; pass<4; ++pass) {
        const bool on=pass==1 || pass==2;
        CHECK(setenv(toggle,on ? "1" : "0",1)==0);
        run(on);
        CU(cudaMemset(y,255,n*sizeof(T)));
        CU(cudaEventRecord(start));
        for (int i=0; i<3; ++i) run(on);
        CU(cudaEventRecord(stop));
        CU(cudaEventSynchronize(stop));
        float ms;
        CU(cudaEventElapsedTime(&ms,start,stop));
        ms/=3;
        if (!pass) CU(cudaMemcpy(reference,y,n*sizeof(T),cudaMemcpyDeviceToDevice));
        CU(cudaMemset(error,0,sizeof(Error)));
        compare<<<512,256>>>(reference,y,n,error);
        Error e{};
        CU(cudaMemcpy(&e,error,sizeof(e),cudaMemcpyDeviceToHost));
        const double rel=std::sqrt(e.diff/e.power), tops=ops/(1.e9*ms);
        const float max_abs=std::bit_cast<float>(e.max_abs);
        const double peak=double(sms)*4096*1.47e-3;
        const bool ok=!e.invalid && e.power>0 && ms>0 && rel<=1.e-6 && max_abs<=1.e-4;
        std::printf("path=%s code=%s m=%u skew=%u pass=%d on=%d ms=%.6f TOPS=%.3f SOL_pct=%.3f rel_l2=%.9g max_abs=%.9g status=%s\n",
                    name,code_name(code).data(),m,skew,pass,int(on),ms,tops,100*tops/peak,rel,max_abs,ok?"PASS":"FAIL");
        std::fflush(stdout);
        CHECK(ok);
        if (deterministic && pass==1) CU(cudaMemcpy(repeated,y,n*sizeof(T),cudaMemcpyDeviceToDevice));
        if (deterministic && pass==2) {
            CU(cudaMemset(error,0,sizeof(Error)));
            compare<<<512,256>>>(repeated,y,n,error);
            CU(cudaMemcpy(&e,error,sizeof(e),cudaMemcpyDeviceToHost));
            CHECK(!e.invalid && e.diff==0 && e.max_abs==0);
        }
    }
    CU(cudaEventDestroy(start)); CU(cudaEventDestroy(stop));
}

void routed(Code code,unsigned m) {
    constexpr unsigned h=5120,d=2304,k=6,experts=192;
    Arena a;
    const auto* basis=a.packets(h/32);
    std::vector<Fitq20ExpertSlot> table;
    std::vector<int> mapping(2*experts,-1);
    for (unsigned i=0; i<experts; ++i) {
        mapping[i]=i;
        table.push_back({a.weight(d,h,code,basis),a.weight(d,h,code,basis),a.weight(h,d,code,a.packets(d/32))});
    }
    auto* dev=a.send(table);
    auto* map=a.send(mapping);
    auto x=a.input(m,h);
    auto* dst=a.alloc<float>(m*h);
    MatrixView out{dst,4ull*m*h,4*h,m,h,16,Dtype::F32};
    MatrixView partial{a.alloc<BF>(m*k*h),2ull*m*k*h,2*h,m*k,h,16,Dtype::Bf16};
    auto ws=a.scratch(prefill_bytes(m,h,d,k,experts));
    auto extra=a.scratch(2ull*m*32768-rht_workspace_bytes(m,h,h));
    std::vector<float> scores(m*k);
    for (unsigned s=0; s<m*k; ++s) scores[s]=float(s%k+1)/21.f;
    auto* weights=a.send(scores);
    std::mt19937 gen(244);
    std::vector<double> zipf(experts);
    for (unsigned i=0;i<experts;++i) zipf[i]=1./std::pow(i+1,1.2);
    std::discrete_distribution<unsigned> pick(zipf.begin(),zipf.end());
    for (unsigned skew : {0u,1u}) {
        std::vector<int> ids(m*k);
        std::vector<unsigned> counts(experts);
        for (unsigned r=0; r<m; ++r) {
            for (unsigned j=0; j<3; ++j) {
                unsigned e=(r*3+j)%experts;
                if (skew) {
                    const auto begin=ids.begin()+r*k;
                    do e=pick(gen); while (std::find(begin,begin+j,int(e))!=begin+j);
                }
                ids[r*k+j]=e;
                ids[r*k+j+3]=experts+e;
                ++counts[e];
            }
        }
        unsigned hot=0;
        for (auto count:counts) if (count>=64) hot+=count;
        CHECK(hot && (!skew || hot<3*m));
        std::printf("routes=%u hot_rows=%u experts=%u\n",3*m,hot,experts);
        auto* routes=a.send(ids);
        for (bool staged : {false,true}) {
            CHECK(setenv("HDLAB_FITQ20_MOE_TWOSTAGE",staged ? "1" : "0",1)==0);
            ab(a,staged ? "twostage_vs_reuse" : "grouped_vs_reuse",code,m,skew,dst,m*h,6.*m*3*h*d,
               "HDLAB_FITQ20_MOE_SMEM_REUSE",[&](bool on) {
                RoutedPath path{};
                const Workspace lease=on ? Workspace{} : extra;
                CHECK(moe_prefill(x,out,routes,map,weights,table,dev,k,1.5f,partial,ws,sms,384,&path,{},lease)
                      ==DispatchStatus::Ok);
                CHECK(path==(on ? RoutedPath::SmemReuse : staged ? RoutedPath::TwoStage : RoutedPath::RowA8));
            },true);
        }
        a.verify(ws); a.verify(extra);
    }
}

void dense(const char* name,unsigned m,unsigned k,unsigned n,Code code,bool shared=false) {
    Arena a;
    const auto x=a.input(m,k);
    auto* signs=a.packets(k/32);
    auto w=a.weight(n,k,code,signs);
    const auto width=shared ? k : n;
    auto* dst=a.alloc<BF>(m*width);
    MatrixView out{dst,2ull*m*width,2*width,m,width,16,Dtype::Bf16};
    const DenseGroup g{x,out,w};
    Fitq20ExpertSlot e{};
    MatrixView gate{},up{};
    if (shared) {
        e={w,a.weight(n,k,code,signs),a.weight(k,n,code,a.packets(n/32))};
        auto* buf=a.alloc<BF>(2ull*m*n);
        gate={buf,2ull*m*n,2*n,m,n,16,Dtype::Bf16};
        up={buf+size_t(m)*n,2ull*m*n,2*n,m,n,16,Dtype::Bf16};
    }
    auto ws=a.scratch(rht_workspace_bytes(m,k,k)+(shared?2ull:1ull)*k*n);
    ab(a,name,code,m,0,dst,size_t(m)*width,(shared ? 6. : 2.)*m*k*n,
       "HDLAB_FITQ20_DENSE_FUSED_IMMA",[&](bool) {
        bool used=false;
        auto rc=shared ? plan2_shared(handle,x,out,e,1.5f,ws,gate,up,&used) :
                         plan2_dense(handle,{&g,1},ws,false,true,&used);
        CHECK(rc==DispatchStatus::Ok && used);
    });
    a.verify(ws);
}
int main() {
    int devices=0;
    CU(cudaGetDeviceCount(&devices)); CHECK(devices>0);
    CHECK(setenv("HDLAB_FITQ20_MOE_TWOSTAGE_MIN_M","64",1)==0);
    CHECK(setenv("HDLAB_FITQ20_MOE_ROW_A8","1",1)==0);
    for (int device=0; device<devices; ++device) {
        CU(cudaSetDevice(device));
        cudaDeviceProp prop{};
        CU(cudaGetDeviceProperties(&prop,device));
        sms=prop.multiProcessorCount;
        std::printf("device=%d sm=%u nominal_mhz=1470\n",device,sms);
        CHECK(init_gpu()==DispatchStatus::Ok);
        handle=create_dense_plan();
        for (unsigned m : {8192u,16384u}) {
            for (auto c : {Code::fq2,Code::fq2p5,Code::fq3,Code::fq3p5,Code::fq4,Code::fq4p5,Code::plain8})
                routed(c,m);
            dense("wq_a",m,5120,1280,Code::plain8);
            dense("wkv_a",m,5120,512,Code::plain8);
            dense("wq_b",m,1280,16384,Code::fq4);
            // Synthetic second KV projection for engines with a KV expansion.
            dense("wkv_b",m,512,16384,Code::fq4);
            dense("wo_a",m,4096,1024,Code::fq4);
            dense("wo_b",m,4096,5120,Code::fq6);
            dense("shared",m,5120,2304,Code::fq4,true);
        }
        destroy_dense_plan(handle);
    }
    std::puts("PASS Wave16A");
}
