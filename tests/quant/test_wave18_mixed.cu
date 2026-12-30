// SPDX-License-Identifier: Apache-2.0
// Load both certified ABIs locally. Only the CPU harness looks up the
// mangled names, and the candidate must export exactly the same signatures.
#include "fitq20_bench.cuh"
#include "wave18_routes.hpp"
#include <dlfcn.h>
#include <thread>

struct Backend {
    void* handle;
    decltype(&init_gpu) init;
    decltype(&moe_prefill) run;
    Backend(const char* path,const char* init_name,const char* run_name) {
        handle=dlopen(path,RTLD_LOCAL|RTLD_NOW);
        if (!handle) std::fprintf(stderr,"%s\n",dlerror());
        CHECK(handle);
        init=reinterpret_cast<decltype(init)>(dlsym(handle,init_name));
        run=reinterpret_cast<decltype(run)>(dlsym(handle,run_name));
        CHECK(init && run);
    }
};

static void bench(const Backend (&lib)[2],const mixed::Codes& codes,unsigned rank,unsigned layer,unsigned sms) {
    constexpr unsigned h=5120,d=2304,k=mixed::topk,experts=mixed::local;
    Arena weights;
    auto* basis=weights.packets(h/32);
    std::vector<Fitq20ExpertSlot> table;
    std::vector<int> mapping(2*experts,-1);
    for (unsigned i=0;i<experts;++i) {
        mapping[i]=i;
        const Code g=Code(codes[i][0]),b=Code(codes[i][1]);
        table.push_back({weights.weight(d,h,g,basis),weights.weight(d,h,g,basis),
                         weights.weight(h,d,b,weights.packets(d/32))});
    }
    auto* device=weights.send(table);
    auto* map=weights.send(mapping);
    for (unsigned m:{2687u,8192u,16384u}) {
        Arena a;
        auto x=a.input(m,h);
        const size_t n=size_t(m)*h;
        auto* dst=a.alloc<float>(n);
        auto* ref=a.alloc<float>(n);
        auto* err=a.alloc<Error>(1);
        MatrixView out{dst,4*n,4*h,m,h,16,Dtype::F32};
        MatrixView partial{a.alloc<BF>(k*n),2*k*n,2*h,m*k,h,16,Dtype::Bf16};
        auto ws=a.scratch(prefill_bytes(m,h,d,k,experts));
        std::vector<float> scores(m*k);
        for (unsigned s=0;s<m*k;++s) scores[s]=float(s%k+1)/21.f;
        auto* probs=a.send(scores);
        cudaEvent_t begin{},end{};
        CU(cudaEventCreate(&begin));
        CU(cudaEventCreate(&end));
        for (bool skew:{false,true}) {
            auto* ids=a.send(mixed::routes(m,skew));
            for (unsigned pass=0;pass<4;++pass) {
                const unsigned on=pass==1 || pass==2;
                auto run=[&] {
                    RoutedPath path{};
                    epilogue::OutputColumns cols{nullptr,[](void*,unsigned,unsigned){return true;},4};
                    CHECK(lib[on].run(x,out,ids,map,probs,table,device,k,1.5f,partial,ws,sms,384,
                                      &path,cols,{},nullptr)==DispatchStatus::Ok);
                    CHECK(path==RoutedPath::SmemReuse);
                };
                run();
                CU(cudaMemset(dst,255,n*sizeof(float)));
                CU(cudaEventRecord(begin));
                for (int i=0;i<3;++i) run();
                CU(cudaEventRecord(end));
                CU(cudaEventSynchronize(end));
                float ms;
                CU(cudaEventElapsedTime(&ms,begin,end));
                ms/=3;
                if (!pass) CU(cudaMemcpy(ref,dst,n*sizeof(float),cudaMemcpyDeviceToDevice));
                CU(cudaMemset(err,0,sizeof(Error)));
                compare<<<512,256>>>(ref,dst,n,err);
                Error e{};
                CU(cudaMemcpy(&e,err,sizeof(e),cudaMemcpyDeviceToHost));
                double rel=std::sqrt(e.diff/e.power);
                const double tops=6.*m*3*h*d/(1.e9*ms),sol=100*tops/(sms*4096.*1.47e-3);
                bool ok=!e.invalid && e.power>0 && rel<=(on ? .001 : 0.) && ms>0;
                std::printf("rank=%u layer=%u m=%u skew=%u pass=%u on=%u ms=%.6f TOPS=%.3f SOL_pct=%.4f rel_l2=%.9g max_abs=%.9g status=%s\n",
                            rank,layer,m,unsigned(skew),pass,on,ms,tops,sol,rel,std::bit_cast<float>(e.max_abs),ok?"PASS":"FAIL");
                std::fflush(stdout);
                CHECK(ok);
            }
            Arena::verify(ws);
        }
        CU(cudaEventDestroy(begin));
        CU(cudaEventDestroy(end));
    }
}
int main(int argc,char** argv) {
    CHECK(argc==6);
    const Backend lib[]={{argv[1],argv[4],argv[5]},{argv[2],argv[4],argv[5]}};
    std::ifstream input(argv[3]);
    int count{};
    CU(cudaGetDeviceCount(&count));
    CHECK(count==2);
    const auto tables=mixed::load(input);
    auto run=[&](unsigned r) {
        CU(cudaSetDevice(r));
        cudaDeviceProp prop{};
        CU(cudaGetDeviceProperties(&prop,r));
        for (auto& backend:lib) CHECK(backend.init()==DispatchStatus::Ok);
        std::printf("device=%u sms=%d nominal_mhz=1470\n",r,prop.multiProcessorCount);
        // Stress all nine codecs together before the full EP replay.
        bench(lib,tables[mixed::layers][r],r,mixed::layers,prop.multiProcessorCount);
        for (unsigned l=0;l<mixed::layers;++l)
            bench(lib,tables[l][r],r,l,prop.multiProcessorCount);
    };
    std::thread peer(run,1);
    run(0);
    peer.join();
    std::puts("PASS Healed mixed 40 layers 2 ranks");
}
