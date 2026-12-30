// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_prefill.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <bit>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq20;
using BF=__nv_bfloat16;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"FAIL line %d %s\n",__LINE__,#expr); std::exit(1); } } while (0)
#define CU(expr) do { auto status_=(expr); if (status_!=cudaSuccess) { std::fprintf(stderr,"FAIL line %d %s\n",__LINE__,cudaGetErrorString(status_)); std::exit(1); } } while (0)

static __global__ void fill(unsigned* data,size_t count,unsigned seed) {
    for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=gridDim.x*blockDim.x) {
        unsigned x=unsigned(i)+seed;
        x=(x^(x>>16))*0x7feb352du;
        x=(x^(x>>15))*0x846ca68bu;
        data[i]=x^(x>>16);
    }
}
static __global__ void activations(BF* data,unsigned n) {
    for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=gridDim.x*blockDim.x)
        data[i]=__float2bfloat16(float(int((i*2654435761u)>>16)-32768)/32768.f);
}
struct Arena {
    std::vector<void*> buffers;
    unsigned seed=917;
    ~Arena() { for (auto p:buffers) CU(cudaFree(p)); }
    template<class T> T* alloc(size_t n) {
        T* ptr{};
        CU(cudaMalloc(&ptr,n*sizeof(T)));
        buffers.push_back(ptr);
        return ptr;
    }
    template<class T> T* send(const std::vector<T>& v) {
        auto* p=alloc<T>(v.size());
        CU(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    unsigned* packets(size_t count) {
        auto* p=alloc<unsigned>(count);
        fill<<<512,256>>>(p,count,seed+=18371);
        return p;
    }
    MatrixView input(unsigned m,unsigned k) {
        auto* x=alloc<BF>(size_t(m)*k);
        activations<<<512,256>>>(x,m*k);
        return {x,2ull*m*k,2*k,m,k,16,Dtype::Bf16};
    }
    Fitq20Weight weight(unsigned n,unsigned k,Code code,const unsigned* signs) {
        // All packet bytes are legal in the SM80 ring layout. Use different
        // storage and signs per expert, including both phases of Gate+Up.
        auto* data=packets(size_t(n/16)*(k/16)*geometry(code).W);
        const float scale=(code==Code::plain8 ? .013f : 1.f)/std::sqrt(float(k));
        const float unit=std::bit_cast<float>(geometry(code).unit_bits);
        return {data,send(std::vector<float>(n,scale)),signs,packets(n/32),n,k,code,unit,128,128,128,1};
    }
    Workspace scratch(size_t bytes) {
        auto* ptr=alloc<unsigned char>(bytes+256);
        CU(cudaMemset(ptr+bytes,0x5a,256));
        return {ptr,bytes,nullptr};
    }
    static void verify(Workspace w) {
        unsigned char guard[256];
        CU(cudaMemcpy(guard,static_cast<unsigned char*>(w.data)+w.bytes,256,cudaMemcpyDeviceToHost));
        for (auto c:guard) CHECK(c==0x5a);
    }
};
struct Error { double power, diff; unsigned max_abs, invalid; };
template<class T>
__global__ void compare(const T* ref,const T* y,size_t n,Error* result) {
    double power=0,diff=0;
    float peak=0;
    for (size_t i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=blockDim.x*gridDim.x) {
        const float a=float(ref[i]),b=float(y[i]);
        if (!isfinite(a) || !isfinite(b)) { atomicExch(&result->invalid,1u); break; }
        power+=double(a)*a;
        diff+=double(a-b)*(a-b);
        peak=fmaxf(peak,fabsf(a-b));
    }
    atomicAdd(&result->power,power);
    atomicAdd(&result->diff,diff);
    atomicMax(&result->max_abs,__float_as_uint(peak));
}
