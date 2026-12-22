#include "../core/check.hpp"
#include "models/qwen38_fn/qwen38_moe.cuh"
#include <bit>
#include <cmath>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::qwen4_35b;

template<class T> T* upload(const std::vector<T>& host) {
    T* p{};
    CHECK(cudaMalloc(&p,host.size()*sizeof(T))==cudaSuccess);
    CHECK(cudaMemcpy(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess);
    return p;
}

int main() {
    int devices{};
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    // A subset of the stack exercises repeated experts, partial tiles and
    // multi-tile jobs while keeping the test below 128 MiB of device memory.
    constexpr unsigned E=13, rows=128, stride=expert_width*hidden;
    std::mt19937 rng(42);
    std::vector<uint16_t> gu(E*2*stride),down(E*stride);
    for (auto* stack : {&gu,&down})
        for (auto& w : *stack)
            w = std::bit_cast<unsigned>(float(int(rng()%33)-16)/512.f)>>16;
    std::vector<float> x(rows*hidden),actual(x.size()),expected(x.size());
    for (auto& v : x) v = float(int(rng()%65)-32)/64.f;
    std::vector<Route> routes(rows*top_k);
    for (unsigned i=0;i<routes.size();++i)
        routes[i] = {i/top_k,(i*5+i/top_k)%E,float(i%top_k+1)/36.f,i};
    auto dot = [](const uint16_t* w,const float* input,unsigned k) {
        float acc=0;
        for (unsigned j=0;j<k;++j)
            acc += std::bit_cast<float>(unsigned(w[j])<<16)*input[j];
        return acc;
    };
    for (auto route : routes) {
        const float* input = x.data()+route.row*hidden;
        const auto* g = gu.data()+route.expert*2*stride;
        const auto* d = down.data()+route.expert*stride;
        float mid[expert_width];
        for (unsigned j=0;j<expert_width;++j) {
            float gate = dot(g+j*hidden,input,hidden);
            mid[j] = gate/(1.f+std::exp(-gate))*dot(g+stride+j*hidden,input,hidden);
        }
        for (unsigned j=0;j<hidden;++j)
            expected[route.row*hidden+j] += route.weight*dot(d+j*expert_width,mid,expert_width);
    }

    auto* g=upload(gu);
    auto* d=upload(down);
    auto* r=upload(routes);
    auto* input=upload(x);
    auto* out=upload(actual);
    auto size=fitq10::routed_bytes(rows,top_k,hidden,expert_width);
    Workspace queue{nullptr,size.queues},work{nullptr,size.scratch};
    CHECK(cudaMalloc(&queue.data,queue.bytes)==cudaSuccess);
    CHECK(cudaMalloc(&work.data,work.bytes)==cudaSuccess);
    for (unsigned n : {1,4,16,64,128}) {
        CHECK(routed::launch_bf16(n,input,out,reinterpret_cast<uint8_t*>(g),
              reinterpret_cast<uint8_t*>(d),r,queue,work,nullptr));
        CHECK(cudaMemcpy(actual.data(),out,n*hidden*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
        double aa=0,ab=0,bb=0,err=0;
        for (unsigned i=0;i<n*hidden;++i) {
            double a=expected[i],b=actual[i];
            aa+=a*a;
            ab+=a*b;
            bb+=b*b;
            err=std::max(err,std::abs(a-b));
        }
        std::printf("n=%u cosine=%.9f max_abs_err=%.9g\n",n,ab/std::sqrt(aa*bb),err);
        CHECK(ab/std::sqrt(aa*bb)>=0.99999 && err<1e-3);
    }
    for (void* ptr : {queue.data,work.data,(void*)g,(void*)d,(void*)input,(void*)out,(void*)r})
        CHECK(cudaFree(ptr)==cudaSuccess);
}
