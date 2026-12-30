// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cstring>
#include <stdexcept>
#include "quant/rht_kv/rht_kv.hpp"

#ifndef MLA_CPU_ONLY
extern "C" int hdlab_sparse_mla_prefill_h16_d512(
    const void*,const void*,const void*,const void*,const void*,void*,
    int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int,float,int,void*);
extern "C" int hdlab_sparse_mla_prefill_h16_d512_inv_rope(
    const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int,int,int,int,int,float,int,void*);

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

// CPU softmax and inverse GPT-J rotation. Include empty, masked, partial,
// multi-tile, padded-head and non-vectorized output cases.
static bool test(int heads, int rope, int stride) {
    constexpr int D=512, keys=83, rows=7;
    constexpr float scale=0.043f;
    unsigned seed=1337;
    auto sample=[&] {
        seed=seed*1664525u+1013904223u;
        return __float2bfloat16(float(int(seed%2049)-1024)/1024);
    };
    std::vector<__nv_bfloat16> q(rows*heads*D),kv(keys*D),out(rows*heads*stride,__float2bfloat16(-7.f));
    for (auto& v:q) v=sample();
    for (auto& v:kv) v=sample();
    std::vector<int> ids,ptr{0},pos{0,0,0,-1,0,0,0};
    for (int count : {0,1,31,32,33,64,81}) {
        for (int i=0;i<count;++i) ids.push_back(i%11==7 ? -1 : (i*13)%keys);
        ptr.push_back(int(ids.size()));
    }
    std::vector<float> sink(heads,.37f),cs(128);
    for (int i=0;i<rope/2;++i) {
        cs[i]=std::cos(.13f*(i+1));
        cs[rope/2+i]=std::sin(.13f*(i+1));
    }
    Buffers mem;
    auto* y=mem.copy(out);
    auto* x=mem.copy(q);
    auto* values=mem.copy(kv);
    auto* indices=mem.copy(ids);
    auto* indptr=mem.copy(ptr);
    auto* bias=mem.copy(sink);
    int rc = rope ? hdlab_sparse_mla_prefill_h16_d512_inv_rope(x,values,indices,indptr,bias,
        mem.copy(pos),mem.copy(cs),y,heads*D,D,D,heads*stride,stride,128,rows,heads,keys,rope,1,scale,1,nullptr)
        : hdlab_sparse_mla_prefill_h16_d512(x,values,indices,indptr,bias,y,heads*D,D,D,heads*stride,stride,
                                             rows,heads,keys,scale,1,nullptr);
    if (rc) { std::fprintf(stderr,"MLA launch %d\n",rc); return false; }
    check(cudaMemcpy(out.data(),y,out.size()*sizeof(*y),cudaMemcpyDeviceToHost));
    double diff=0, power=0, worst=0;
    for (int r=0;r<rows;++r) for (int h=0;h<heads;++h) {
        int row=r*heads+h;
        double den=std::exp(double(sink[h])), ref[D]{};
        for (int i=ptr[r];i<ptr[r+1];++i) {
            if (ids[i]<0) continue;
            const auto* v=kv.data()+ids[i]*D;
            double dot=0;
            for (int j=0;j<D;++j) dot+=__bfloat162float(q[row*D+j])*__bfloat162float(v[j]);
            const double p=std::exp(dot*scale);
            den+=p;
            for (int j=0;j<D;++j) ref[j]+=p*__bfloat162float(v[j]);
        }
        if (pos[r]>=0) for (int i=0;i<rope/2;++i) {
            const int j=D-rope+2*i;
            const double a=ref[j], b=ref[j+1];
            ref[j]=a*cs[i]+b*cs[rope/2+i];
            ref[j+1]=b*cs[i]-a*cs[rope/2+i];
        }
        for (int j=0;j<D;++j) {
            double v=ref[j]/den, d=__bfloat162float(out[row*stride+j])-v;
            diff+=d*d;
            power+=v*v;
            worst=std::max(worst,std::abs(d));
        }
        for (int j=D;j<stride;++j) if (__bfloat162float(out[row*stride+j])!=-7.f) return false;
    }
    std::printf("mla heads=%d rope=%d stride=%d rel_l2=%g max_abs=%g\n",heads,rope,stride,std::sqrt(diff/power),worst);
    return power>0 && diff<=.01*.01*power && worst<=.01;
}
int dsv41_mla_heads(const uint16_t*,const void*,const int*,const int*,const float*,uint16_t*,
                     int,int,int,int,cudaStream_t,const int*,const float*);
int dsv41_mla_prefill_explicit(const uint16_t*,const void*,const int*,const int*,const float*,uint16_t*,
                     int,int,int,int,cudaStream_t,const int*,const float*,const int*,bool,int);
unsigned dsv41_mla_v2_launches();
#endif

namespace {
using BF=__nv_bfloat16;
namespace rht=hdlab::quant::rht_kv;
constexpr int D=512, rope_dim=64;
using Page=rht::Page<D>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Inputs {
    int rows, heads, keys, stride;
    std::vector<int> ptr{0}, ids, visible, pos;
    std::vector<BF> q, kv;
    std::vector<Page> packed;
    std::vector<float> cs, sink;
    size_t valid=0;
    Inputs(int m, int h, int n, int max_pos, int pad):
        rows(m),heads(h),keys(n),stride(h*D+pad),visible(m,n),pos(m),
        q(size_t(m)*stride),kv(size_t(n)*D),cs(size_t(max_pos+1)*rope_dim),sink(h) {
        unsigned seed=1337;
        auto sample=[&] {
            seed=seed*1664525u+1013904223u;
            return __float2bfloat16(float(int(seed>>20)-2048)/2048);
        };
        for (auto& v:q) v=sample();
        for (auto& v:kv) v=sample();
        for (int i=0;i<h;++i) sink[i]=(i%9-3)*.6f;
        for (int p=0;p<=max_pos;++p)
            for (int i=0;i<32;++i) {
                cs[size_t(p)*64+i]=std::cos(.013f*(p+1)*(i+1));
                cs[size_t(p)*64+32+i]=std::sin(.013f*(p+1)*(i+1));
            }
    }
    void encode() {
        packed.resize((keys+Page::slots-1)/Page::slots);
        for (int k=0;k<keys;++k) {
            float x[D];
            auto& page=packed[k/Page::slots];
            for (int j=0;j<D;++j) x[j]=__bfloat162float(kv[k*D+j]);
            require(page.store(k%Page::slots,x) && page.load_rotated(k%Page::slots,x),"RHT page");
            rht::inverse<D>(x);
            for (int j=0;j<D;++j) kv[k*D+j]=__float2bfloat16(x[j]);
        }
    }
    void validate() {
        require(ptr.size()==size_t(rows)+1 && ptr.back()==int(ids.size()),"CSR extent");
        valid=0;
        for (int r=0;r<rows;++r) {
            require(ptr[r]<=ptr[r+1] && visible[r]>=0 && visible[r]<=keys,"CSR bounds");
            require(pos[r]<0 || size_t(pos[r]+1)*64<=cs.size(),"RoPE extent");
            for (int i=ptr[r];i<ptr[r+1];++i) valid+=unsigned(ids.at(i))<unsigned(visible[r]);
        }
    }
};

Inputs edge(bool quantized) {
    constexpr int lengths[]={0,1,31,32,33,127,128,129,511,512,513,2048};
    Inputs x(36,64,2048,32767,16);
    for (int r=0;r<x.rows;++r) {
        const int n=lengths[r%12];
        const int mode=r/12;
        x.pos[r]=r==11 ? 32767 : r%7==3 ? -1 : 1025+r;
        if (mode==2) x.visible[r]=n/2;
        for (int i=0;i<n;++i) {
            int id=mode==0 ? i : (i*37)%x.keys;
            if (mode==1 && (n==32 || (i>=32 && i<64) || i%11==7)) id=-1;
            if (mode==1 && i%31==9) id=x.keys;
            if (mode==2 && i%5==0) id=i;
            x.ids.push_back(id);
        }
        x.ptr.push_back(int(x.ids.size()));
    }
    if (quantized) x.encode();
    x.validate();
    return x;
}

// Scalar double precision oracle, independent of tile order and masking.
std::vector<float> oracle(const Inputs& x, bool sink, bool rope) {
    std::vector<float> out(x.q.size(),-7.f);
    std::vector<float> q(x.q.size()),kv(x.kv.size());
    for (size_t i=0;i<q.size();++i) q[i]=__bfloat162float(x.q[i]);
    for (size_t i=0;i<kv.size();++i) kv[i]=__bfloat162float(x.kv[i]);
    for (int r=0;r<x.rows;++r) for (int h=0;h<x.heads;++h) {
        const size_t base=size_t(r)*x.stride+h*D;
        double den=sink ? std::exp(double(x.sink[h])) : 0., acc[D]{};
        for (int i=x.ptr[r];i<x.ptr[r+1];++i) {
            const int k=x.ids.at(i);
            if (unsigned(k)>=unsigned(x.visible[r])) continue;
            double dot=0;
            for (int j=0;j<D;++j) dot+=double(q[base+j])*kv[k*D+j];
            const double weight=std::exp(dot/std::sqrt(double(D)));
            den+=weight;
            for (int j=0;j<D;++j) acc[j]+=weight*kv[k*D+j];
        }
        if (rope && x.pos[r]>=0) for (int j=0;j<32;++j) {
            const size_t k=size_t(x.pos[r])*64+j;
            const int col=448+2*j;
            const double a=acc[col],b=acc[col+1],c=x.cs.at(k),s=x.cs.at(k+32);
            acc[col]=a*c+b*s;
            acc[col+1]=b*c-a*s;
        }
        for (int j=0;j<D;++j) out.at(base+j)=den ? float(acc[j]/den) : 0.f;
    }
    return out;
}

void compare(const Inputs& x, const std::vector<float>& ref, const std::vector<BF>& y) {
    require(y.size()==ref.size(),"output size");
    double diff=0, power=0, worst=0;
    for (size_t i=0;i<ref.size();++i) {
        const double value=__bfloat162float(y[i]),err=value-ref[i];
        require(std::isfinite(value),"nonfinite");
        if (i%x.stride>=size_t(x.heads*D)) { require(value==-7,"padding clobber"); continue; }
        const auto r=i/x.stride;
        if (x.ptr[r]==x.ptr[r+1] || r==15) require(value==0,"masked row");
        diff+=err*err;
        power+=double(ref[i])*ref[i];
        worst=std::max(worst,std::abs(err));
    }
    std::printf("rel_l2=%.6g max_abs=%.6g\n",std::sqrt(diff/power),worst);
    require(power>0 && diff<=1.e-4*power && worst<=.01,"MLA parity");
}

Inputs workload(int start, int heads, int slots) {
    constexpr int m=8192;
    Inputs x(m,heads,start+m,start+m-1,0);
    x.ids.reserve(size_t(m)*slots);
    for (int r=0;r<m;++r) {
        const int n=start+r+1;
        x.pos[r]=n-1;
        x.visible[r]=n;
        for (int j=0;j<slots;++j) {
            // Dense prefix, then stratified sparse samples without replacement.
            // H32 uses a 128-key sliding window plus 512 compressed slots.
            int id=-1;
            if (slots==640) {
                if (j<128) id=n-1-j;
                else if (j-128<n/2) id=(j-128)*(n/2)/std::min(512,n/2);
            } else if (j<n) {
                const int width=std::min(slots,n);
                const int bin=n<=slots ? j : (j*149+r)%width;
                id=bin*n/width;
            }
            x.ids.push_back(id);
        }
        x.ptr.push_back(int(x.ids.size()));
    }
    x.validate();
    return x;
}

#ifndef MLA_CPU_ONLY
struct DeviceInputs {
    Buffers mem;
    const Inputs& x;
    uint16_t *q,*out;
    const void* kv;
    int *ids,*ptr,*pos,*limits,*masked;
    float *sink,*cs;
    explicit DeviceInputs(const Inputs& data): x(data) {
        q=reinterpret_cast<uint16_t*>(mem.copy(x.q));
        out=reinterpret_cast<uint16_t*>(mem.copy(std::vector<BF>(x.q.size(),__float2bfloat16(-7))));
        kv=mem.copy(x.kv);
        ids=mem.copy(x.ids);
        masked=ids;
        if (!x.packed.empty() || x.rows<64) {
            auto valid=x.ids;
            for (int r=0;r<x.rows;++r) for (int j=x.ptr[r];j<x.ptr[r+1];++j)
                if (unsigned(valid[j])>=unsigned(x.visible[r])) valid[j]=-1;
            masked=mem.copy(valid);
        }
        ptr=mem.copy(x.ptr); pos=mem.copy(x.pos); limits=mem.copy(x.visible);
        sink=mem.copy(x.sink); cs=mem.copy(x.cs);
    }
    void run(int tile,bool bias=true,bool rotate=true,const void* packed=nullptr,bool explicit_call=false) {
        const auto before=dsv41_mla_v2_launches();
        const int rc=explicit_call ? dsv41_mla_prefill_explicit(q,packed ? packed : kv,ids,ptr,
            bias?sink:nullptr,out,x.rows,x.keys,x.heads,x.stride,nullptr,rotate?pos:nullptr,
            rotate?cs:nullptr,limits,packed!=nullptr,tile) :
            dsv41_mla_heads(q,kv,masked,ptr,bias?sink:nullptr,out,x.rows,x.keys,x.heads,x.stride,
                             nullptr,rotate?pos:nullptr,rotate?cs:nullptr);
        require(rc==0,"MLA launch or insufficient shared memory");
        if (!explicit_call) require(dsv41_mla_v2_launches()-before==unsigned(tile!=0),"dispatch fallback");
    }
};

void select(int tile) {
    require(!setenv("HDLAB_DSV41_MLA_PREFILL_V2",tile?"1":"0",1) &&
            !setenv("HDLAB_DSV41_MLA_PREFILL_TILE",tile==64?"64":"32",1),"setenv");
}

void parity(bool quantized) {
    const auto x=edge(quantized);
    DeviceInputs d(x);
    const void* pages=quantized ? d.mem.copy(x.packed) : nullptr;
    for (bool bias:{false,true}) for (bool rotate:{false,true}) {
        const auto ref=oracle(x,bias,rotate);
        for (int tile:{0,32,64}) {
            select(tile);
            for (int direct=0;direct<=int(tile!=0);++direct) {
                std::vector<BF> y(x.q.size(),__float2bfloat16(-7));
                check(cudaMemcpy(d.out,y.data(),y.size()*sizeof(BF),cudaMemcpyHostToDevice));
                d.run(tile,bias,rotate,pages,direct);
                check(cudaMemcpy(y.data(),d.out,y.size()*sizeof(BF),cudaMemcpyDeviceToHost));
                std::printf("tile=%d direct=%d rht=%d sink=%d rope=%d ",tile,direct,quantized,bias,rotate);
                compare(x,ref,y);
            }
        }
    }
}

void bench(const Inputs& x,int slots,int tile) {
    DeviceInputs d(x);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    for (int mode:{0,tile}) { select(mode); d.run(mode); }
    check(cudaDeviceSynchronize());
    double ms[2]{};
    constexpr int repeats=5;
    for (int bit:{0,1,1,0}) {
        const int mode=bit*tile;
        select(mode);
        check(cudaEventRecord(a));
        for (int i=0;i<repeats;++i) d.run(mode);
        check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
        float elapsed=0;
        check(cudaEventElapsedTime(&elapsed,a,b));
        require(std::isfinite(elapsed) && elapsed>0,"invalid timer");
        const double t=elapsed/repeats;
        ms[bit]+=t/2;
        const double bytes=double(x.valid)*D*2*(x.heads/(mode?mode:16));
        const double ops=double(x.valid)*x.heads*4*D;
        std::printf("pos=%d..%d rows=%d H=%d slots=%d tile=%d bit=%d ms=%.4f logical_KV_GB/s=%.2f useful_TFLOP/s=%.2f\n",
            x.pos.front(),x.pos.back(),x.rows,x.heads,slots,tile,bit,t,bytes/t/1e6,ops/t/1e9);
    }
    std::printf("baseline_ms=%.4f v2_ms=%.4f speedup=%.3fx\n",ms[0],ms[1],ms[0]/ms[1]);
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
}
#endif
} // namespace

int main(int argc,char** argv) try {
#ifdef MLA_CPU_ONLY
    (void)argc; (void)argv;
    for (bool quantized:{false,true}) {
        const auto x=edge(quantized);
        for (bool bias:{false,true}) for (bool rotate:{false,true}) {
            const auto ref=oracle(x,bias,rotate);
            std::vector<BF> y(ref.size());
            for (size_t i=0;i<ref.size();++i) y.at(i)=__float2bfloat16(ref[i]);
            compare(x,ref,y);
        }
    }
    for (int start:{0,24576}) for (int slots:{640,2048})
        require(workload(start,slots==640?32:64,slots).valid>0,"empty workload");
    std::puts("PASS host buffers, CPU oracle and shape construction");
#else
    const bool timing=argc==2 && std::strcmp(argv[1],"--bench")==0;
    require(argc==1 || timing,"usage: test_dsv41_mla_prefill [--bench]");
    int count{};
    check(cudaGetDeviceCount(&count));
    require(count>0,"no devices");
    for (int i=0;i<count;++i) {
        check(cudaSetDevice(i));
        std::printf("device=%d\n",i);
        if (timing) {
            for (int start:{0,24576}) {
                bench(workload(start,32,640),640,32);
                const auto x=workload(start,64,2048);
                for (int tile:{32,64}) bench(x,2048,tile);
            }
        } else {
            for (int rope:{0,64,128}) require(test(16,rope,512) && test(11,rope,514),"H16");
            for (bool quantized:{false,true}) parity(quantized);
        }
    }
    std::puts(timing ? "PASS MLA benchmark" : "PASS sparse MLA prefill");
#endif
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
