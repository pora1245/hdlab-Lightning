// Live integration test. Pass the hybrid checkpoint directory as argv[1].
#include "models/deepseek_v41_flash/dsv41_plan.hpp"
#include "models/deepseek_v41_flash/dsv41_fitq_loader.hpp"
#include "models/deepseek_v41_flash/dsv41_marlin_repack.hpp"
#include "models/deepseek_v41_flash/dsv41_kernels.cuh"
#include "core/bf16_tc_gemm.cuh"
#include <cuda_fp8.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <future>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace hdlab;
using namespace hdlab::dsv41;
using BF = __nv_bfloat16;
using Byte = uint8_t;
using std::vector;
using std::string;
using fitq10::Code;
#define CHECK(c) do { if (!(c)) throw std::runtime_error(string(#c)+" at line "+std::to_string(__LINE__)); } while(0)
#define GPU(c) do { auto err_=(c); if(err_) throw std::runtime_error(string(#c)+" "+cudaGetErrorString(err_)); } while(0)

template<class T> struct Buffer {
    T* p{};
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        GPU(cudaMalloc(&p,n*sizeof(T)));
        GPU(cudaMemset(p,0,n*sizeof(T)));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
    void put(const void* src, size_t count, size_t off=0) {
        CHECK(count+off<=n);
        GPU(cudaMemcpy(p+off,src,count*sizeof(T),cudaMemcpyHostToDevice));
    }
    vector<T> read(size_t count=0) const {
        if (!count) count=n;
        CHECK(count<=n);
        vector<T> v(count);
        GPU(cudaMemcpy(v.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Shard {
    safetensors::MappedShard shard;
    std::unordered_map<string,safetensors::TensorView> tensors;
    explicit Shard(string path) {
        string error;
        if (!shard.open(path,tensors,{},&error)) throw std::runtime_error(path+" "+error);
    }
    Projection matrix(string key) const { return {tensors.at(key+".weight"),tensors.at(key+".scale")}; }
};

string official(string dir,int i) {
    char file[80];
    snprintf(file,sizeof(file),"/official-model-%05d-of-00048.safetensors",i);
    return dir+file;
}

template<class T> void fill(Buffer<T>& v,float scale=1.f) {
    vector<T> h(v.n);
    uint32_t seed=31337;
    for (auto& x:h) {
        seed=seed*1664525u+1013904223u;
        x=T((int(seed>>24)-128)*(scale/128));
    }
    v.put(h.data(),h.size());
}

template<class T,class U>
void compare(const vector<T>& actual,const vector<U>& reference,double limit,bool zero=false) {
    CHECK(actual.size()==reference.size());
    double err=0,norm=0;
    for (size_t i=0;i<actual.size();++i) {
        double r=float(reference[i]),d=float(actual[i])-r;
        err+=d*d;
        norm+=r*r;
    }
    printf(" rel_l2=%.9g norm=%.6g\n",norm?sqrt(err/norm):sqrt(err),sqrt(norm));
    CHECK(zero ? err==0 && norm==0 : norm>0 && sqrt(err/norm)<limit);
}

template<class Fn> float time_us(Fn fn) {
    cudaEvent_t a,b;
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
    fn();
    GPU(cudaEventRecord(a));
    for (int i=0;i<10;++i) fn();
    GPU(cudaEventRecord(b));
    GPU(cudaEventSynchronize(b));
    float ms;
    GPU(cudaEventElapsedTime(&ms,a,b));
    GPU(cudaEventDestroy(a));
    GPU(cudaEventDestroy(b));
    return ms*100;
}

// Oracle reads the original [K/16,N/16,words] tensors, including signed FP16 scales.
struct Raw {
    const Byte* trellis;
    const uint16_t *su,*sv;
};
__device__ float half_value(uint16_t h) { return __half2float(__ushort_as_half(h)); }

__device__ void hadamard(float* v,int i) {
    for (int d=1;d<128;d*=2) {
        __syncthreads();
        float x=v[i],y=v[i^d];
        __syncthreads();
        v[i]=i&d?y-x:x+y;
    }
    __syncthreads();
}

__global__ void rotate(const Raw* w,const Route* routes,const float* x,float* q,bool down) {
    int slot=blockIdx.x,t=threadIdx.x,e=routes[slot].expert;
    if (unsigned(e)>=128) return;
    auto a=w[3*e+(down?2:0)];
    int k=down?2304:5120;
    __shared__ float data[5120],maxima[128];
    float mx=0;
    for (int j=0;j<k;j+=128) {
        data[j+t]=x[(down?slot:slot/6)*k+j+t]*half_value(a.su[j+t]);
        hadamard(data+j,t);
        mx=fmaxf(mx,fabsf(data[j+t]));
    }
    maxima[t]=mx;
    for (int d=64;d;d/=2) {
        __syncthreads();
        if(t<d) maxima[t]=fmaxf(maxima[t],maxima[t+d]);
    }
    __syncthreads();
    for(int j=t;j<k;j+=128)
        q[slot*5121+j]=maxima[0]?nearbyintf(127.f*data[j]/maxima[0]):0;
    if(!t) q[slot*5121+k]=maxima[0];
}

__global__ void fitq_ref(const Raw* w,const Route* routes,const float* q,float* y,
                          Code code,bool down,unsigned* clamped) {
    int slot=blockIdx.y,e=routes[slot].expert,t=threadIdx.x,r=blockIdx.x*128+t;
    if (unsigned(e)>=128) return;
    int n=down?5120:2304,k=down?2304:5120;
    q+=slot*5121;
    auto g=fitq10::geometry(code);
    __shared__ float tile[128];
    float gate=0;
    for(int pass=0;pass<(down?1:2);++pass) {
        Raw a=w[e*3+(down?2:pass)];
        float acc=0,sum=0;
        for(int c=0;c<k;c+=4) {
            auto src=a.trellis+((c/16)*(n/16)+r/16)*g.words*4;
            unsigned word=fitq10::decode_four(g,src,64,(r%16)*4+c%16/4);
            for(int i=0;i<4;++i) {
                acc+=float((word>>(8*i))&255)*q[c+i];
                sum+=q[c+i];
            }
        }
        const float sv=half_value(a.sv[r]);
        tile[t]=(acc-g.centre*sum)*((q[k]*(__uint_as_float(g.unit_bits)/(127.f*sqrtf(128.f)*sqrtf(128.f))))*fabsf(sv));
        hadamard(tile,t);
        float v=sv<0?-tile[t]:tile[t];
        if(down) y[slot*n+r]=v;
        else if(!pass) gate=v;
        else {
            if(gate>10 || fabsf(v)>10) atomicAdd(clamped,1u);
            gate=fminf(gate,10.f);
            y[slot*n+r]=(gate/(1+expf(-gate)))*fminf(fmaxf(v,-10.f),10.f);
        }
        __syncthreads();
    }
}

__global__ void sum_routes(const float* y,const Route* routes,float* out) {
    int r=blockIdx.x*256+threadIdx.x;
    float v=0;
    for(int i=blockIdx.y*6;i<blockIdx.y*6+6;++i)
        if(routes[i].expert<128) v+=routes[i].weight*y[i*5120+r];
    out[blockIdx.y*5120+r]=v;
}

void fitq_test(string dir,int layer) {
    using fitq10::ExpertDesc;
    Shard shard(dir+"/fitq-L"+std::to_string(layer)+".safetensors");
    Buffer<Byte> packed(1800ull<<20),original(1800ull<<20);
    size_t off=0,src=0;
    vector<ExpertDesc> desc;
    vector<Raw> raw;
    load_fitq(dir,layer,0,[&](unsigned i,ExpertDesc e) {
        for(auto w:{&e.gate_up,&e.down}) {
            off=(off+127)&~size_t(127);
            packed.put(w->data,w->bytes(),off);
            w->data=packed.p+off;
            off+=w->bytes();
        }
        desc.push_back(e);
        for(auto name:{"w1","w3","w2"}) {
            auto key="layers."+std::to_string(layer)+".ffn.experts."+std::to_string(i)+"."+name+".";
            auto copy=[&](string suffix) {
                auto& a=shard.tensors.at(key+suffix);
                original.put(a.data,a.nbytes,src);
                auto p=original.p+src;
                src+=a.nbytes;
                return p;
            };
            raw.push_back({copy("trellis"),(uint16_t*)copy("suh"),(uint16_t*)copy("svh")});
        }
    }, 10, {}, 3);
    Buffer<ExpertDesc> table(128);
    Buffer<Raw> source(384);
    table.put(desc.data(),128);
    source.put(raw.data(),384);
    Code code=layer?Code::t3:Code::t2p5;
    CHECK(desc.front().gate_up.layout.code==code);
    for(unsigned m:{1,6,16,32,64,256,512}) {
        unsigned slots=m*6;
        Buffer<Route> routes(slots);
        Buffer<Byte> ws(fitq_bytes(m));
        Buffer<float> x(m*5120),out(x.n),ref(x.n),q(slots*5121),h(slots*2304),down(slots*5120);
        Buffer<unsigned> hits(1);
        fill(x,m==32?.025f:64.f);
        for(int mode=0;mode<(m==1?3:m==16?2:m==32?4:1);++mode) {
            vector<Route> host(slots);
            for(unsigned i=0;i<slots;++i) {
                unsigned e=mode==0?i%128:mode==2 && i==5?127:i%2?UINT32_MAX:128;
                if(mode==3) e=(i/6)%3==0 ? UINT32_MAX : i%6;
                host[i]={i/6,e,float(i%6+1)/32,i%6};
            }
            routes.put(host.data(),slots);
            GPU(cudaMemset(hits.p,0,sizeof(unsigned)));
            auto run=[&](FitqPath path) {
                CHECK(fitq_moe(x.p,out.p,m,table.p,routes.p,code,{ws.p,ws.n,nullptr},path,128,2304));
            };
            printf("FITQ L%d M=%u mode=%d ",layer,m,mode);
            float base=time_us([&]{run(FitqPath::Gemv);});
            auto baseline=out.read();
            float down_only=time_us([&]{run(FitqPath::StreamDown);});
            auto intermediate=out.read();
            float fast=time_us([&]{run(FitqPath::StreamBoth);});
            printf("gemv_us=%.2f stream_down_us=%.2f stream_us=%.2f rows/s=%.0f",
                   base,down_only,fast,m*1e6/fast);
            rotate<<<slots,128>>>(source.p,routes.p,x.p,q.p,false);
            fitq_ref<<<dim3(18,slots),128>>>(source.p,routes.p,q.p,h.p,code,false,hits.p);
            rotate<<<slots,128>>>(source.p,routes.p,h.p,q.p,true);
            fitq_ref<<<dim3(40,slots),128>>>(source.p,routes.p,q.p,down.p,Code::t3,true,hits.p);
            sum_routes<<<dim3(20,m),256>>>(down.p,routes.p,ref.p);
            GPU(cudaGetLastError());
            auto reference=ref.read();
            printf(" clamped=%u",hits.read()[0]);
            compare(out.read(),reference,1e-3,mode==1);
            printf("  StreamDown");
            compare(intermediate,reference,1e-3,mode==1);
            printf("  Gemv");
            compare(baseline,reference,1e-3,mode==1);
            if(mode==0 && m!=32) CHECK(hits.read()[0]>0);
        }

    }
}

__global__ void dequant(const Byte* raw,const Byte* scale,BF* out,int k,int group,bool fp4) {
    int i=blockIdx.x*256+threadIdx.x,r=i/k,c=i%k;
    float value;
    if(fp4) {
        int b=(raw[i/2]>>(4*(i%2)))&15;
        int e=(b>>1)&3;
        value=e?ldexpf(float(2+(b&1)),e-2):float(b&1)*.5f;
        if(b&8) value=-value;
    } else {
        __nv_fp8_e4m3 f;
        f.__x=raw[i];
        value=float(f);
    }
    out[i]=BF(ldexpf(value,int(scale[(r/group)*(k/32)+c/32])-127));
}

__global__ void diff_bits(const uint16_t* a,const uint16_t* b,unsigned* count) {
    int i=blockIdx.x*256+threadIdx.x;
    if(a[i]!=b[i]) atomicAdd(count,1u);
}

// One warp per scalar dot product. Only the documented activation and
// projection boundaries round to BF16, with FP32 reduction throughout.
__global__ void matvec(const BF* x,const BF* w,BF* out,int n,int k,int topk,
                       const int* ids,int local,bool gate,float* fp32=nullptr) {
    int slot=blockIdx.y,t=threadIdx.x%32,r=blockIdx.x*8+threadIdx.x/32;
    int e=ids?ids[slot]:0;
    if(unsigned(e)>=unsigned(local)) return;
    w+=(size_t(e)*n*(gate?2:1)+r)*k;
    x+=slot/topk*k;
    float a=0,b=0;
    for(int c=t;c<k;c+=32) {
        a+=float(w[c])*float(x[c]);
        if(gate) b+=float(w[n*k+c])*float(x[c]);
    }
    for(int d=16;d;d/=2) {
        a+=__shfl_down_sync(~0u,a,d);
        b+=__shfl_down_sync(~0u,b,d);
    }
    if(!t) {
        if(gate) {
            a=fminf(float(BF(a)),10.f);
            b=fminf(fmaxf(float(BF(b)),-10.f),10.f);
            a=(a/(1+expf(-a)))*b;
        }
        if(fp32) fp32[slot*n+r]=a;
        else out[slot*n+r]=BF(a);
    }
}

struct Matrix {
    int n,k;
    Buffer<Byte> w,s;
    Buffer<BF> reference;
    Matrix(int rows,int cols,int e,bool fp4)
        :n(rows),k(cols),w(size_t(e)*n*k/(fp4?2:1)),s(size_t(e)*n*k/32),reference(size_t(e)*n*k) {}
    void load(std::initializer_list<Projection> parts,int e=0) {
        auto m=repack({parts.begin(),parts.size()});
        CHECK(m.n==n && m.k==k);
        w.put(m.weights.data(),m.weights.size(),e*m.weights.size());
        s.put(m.scales.data(),m.scales.size(),e*m.scales.size());
        size_t off=size_t(e)*n*k;
        for(auto& a:parts) {
            Buffer<Byte> raw(a.weight.nbytes),sc(a.scale.nbytes);
            raw.put(a.weight.data,raw.n);
            sc.put(a.scale.data,sc.n);
            dequant<<<a.weight.shape[0]*k/256,256>>>(raw.p,sc.p,reference.p+off,k,
                a.scale.shape[0]==a.weight.shape[0]?1:32,a.weight.dtype==safetensors::Dtype::I8);
            off+=a.weight.shape[0]*k;
        }
    }
    void verify4(int e,Buffer<BF>& tmp,Buffer<unsigned>& diff) {
        CHECK(!dsv41_unpack4(w.p+size_t(e)*n*k/2,s.p+size_t(e)*n*k/32,tmp.p,n,k,nullptr));
        diff_bits<<<n*k/256,256>>>((uint16_t*)tmp.p,(uint16_t*)(reference.p+size_t(e)*n*k),diff.p);
        GPU(cudaGetLastError());
    }
};

void fp8_test(string dir) {
    for(auto [idx,key]:std::array<std::pair<int,string>,5>{{
        {3,"layers.0.attn.wq_b"},{3,"layers.0.attn.wo_b"},{3,"layers.0.ffn.shared_experts.w1"},
        {47,"layers.1.engram.wkv"},{44,"mtp.0.main_proj"}}}) {
        Shard shard(official(dir,idx));
        auto a=shard.matrix(key);
        int n=a.weight.shape[0],k=a.weight.shape[1];
        if(key.ends_with("w1")) {
            n=768;
            a.weight.shape[0]=n;
            a.scale.shape[0]=n/32;
            a.weight.nbytes=a.weight.numel();
            a.scale.nbytes=a.scale.numel();
        }
        Matrix mat(n,k,1,false);
        mat.load({a});
        if(n==768) {
            // Expanding the checkpoint block scales must yield the same Marlin bytes.
            vector<Byte> expanded(n*k/32);
            for(int r=0;r<n;++r)
                std::memcpy(expanded.data()+r*k/32,a.scale.data+(r/32)*(k/32),k/32);
            auto rowwise=a;
            rowwise.scale.data=expanded.data();
            rowwise.scale.shape[0]=n;
            rowwise.scale.nbytes=expanded.size();
            auto packed=repack({&rowwise,1});
            CHECK(packed.scales==mat.s.read() && packed.weights==mat.w.read());
        }
        Buffer<Byte> ws(std::max(size_t(n)*k*2,sm80_mxfp8_decode_workspace_bytes(6,n)));
        for(int m:{1,6,256}) {
            Buffer<BF> x(m*k),out(m*n);
            Buffer<float> ref(m*n);
            fill(x);
            CHECK(!dsv41_linear(x.p,mat.w.p,mat.s.p,out.p,m,n,k,0,n,ws.p,ws.n,nullptr));
            if(m>192) {
                Buffer<unsigned> diff(1);
                diff_bits<<<n*k/256,256>>>((uint16_t*)ws.p,(uint16_t*)mat.reference.p,diff.p);
                printf("%s dequant bit_diff=%u\n",key.c_str(),diff.read()[0]);
                CHECK(diff.read()[0]==0);
            }
            matvec<<<dim3(n/8,m),256>>>(x.p,mat.reference.p,nullptr,n,k,1,nullptr,1,false,ref.p);
            GPU(cudaGetLastError());
            printf("FP8 %s M=%d",key.c_str(),m);
            auto oracle=ref.read();
            compare(out.read(),oracle,2e-3);
            if(n==32768) {
                for(int offset=0;offset<n;offset+=8192) {
                    CHECK(!dsv41_linear(x.p,mat.w.p,mat.s.p,out.p,m,8192,k,offset,n,ws.p,ws.n,nullptr));
                    vector<float> slice(m*8192);
                    for(int i=0;i<m;++i)
                        std::copy_n(oracle.data()+i*n+offset,8192,slice.data()+i*8192);
                    printf("FP8 wq_b offset=%d M=%d",offset,m);
                    compare(out.read(slice.size()),slice,2e-3);
                }
            }
        }
    }
}

__global__ void combine(const BF* partial,BF* out,int topk,const float* weights,float* fp32=nullptr) {
    int i=blockIdx.x*256+threadIdx.x;
    float sum=0;
    for(int j=0;j<topk;++j) {
        int slot=blockIdx.y*topk+j;
        float a=float(partial[slot*5120+i]);
        sum+=weights?float(BF(a*float(BF(weights[slot])))):a;
    }
    if(fp32) fp32[blockIdx.y*5120+i]=sum;
    else out[blockIdx.y*5120+i]=BF(sum);
}

void fp4_test(string dir,bool draft) {
    int local=draft?43:128,global=draft?128:384,top=draft?3:6;
    Shard shard(official(dir,draft?44:12));
    Matrix gu(4608,5120,local,true),down(5120,2304,local,true);
    Buffer<BF> tmp(4608*5120);
    Buffer<unsigned> diff(1);
    for(int e=0;e<local;++e) {
        string key=(draft?"mtp.0":"layers.9")+string(".ffn.experts.")+std::to_string(e)+".";
        gu.load({shard.matrix(key+"w1"),shard.matrix(key+"w3")},e);
        down.load({shard.matrix(key+"w2")},e);
        gu.verify4(e,tmp,diff);
        down.verify4(e,tmp,diff);
    }
    printf("MXFP4 local=%d dequant bit_diff=%u\n",local,diff.read()[0]);
    CHECK(diff.read()[0]==0);
    vector<int> mapping(global,-1);
    std::iota(mapping.begin(),mapping.begin()+local,0);
    Buffer<int> map(global);
    map.put(mapping.data(),global);
    for(int m:(draft?vector<int>{1,5,15,24}:vector<int>{1,6,16,24,48,128,256,512})) {
        int slots=m*top;
        Buffer<BF> x(m*5120),out(x.n),mid(slots*2304),partial(slots*5120),expected(partial.n);
        Buffer<float> ref(x.n);
        Buffer<int> ids(slots);
        Buffer<float> weights(slots);
        vector<float> values(slots);
        for(int i=0;i<slots;++i) values[i]=float(i%top+1)/32;
        weights.put(values.data(),slots);
        fill(x,8.f);
        for(int mode=0;mode<(m==1?3:m==24 && !draft?4:m==24?2:1);++mode) {
            vector<int> routes(slots);
            for(int i=0;i<slots;++i)
                routes[i]=!mode?(i+(draft?32:0))%local:mode==2 && i==slots-1?local-1:i%2?global-1:-1;
            if(mode==3) {
                // Two experts with nine rows each plus 126 singletons require 130 slots.
                int next=2;
                for(int i=0;i<slots;++i) routes[i]=(i/6<9 && i%6<2)?i%6:next++;
                CHECK(next==128);
            }
            ids.put(routes.data(),slots);
            GPU(cudaMemset(expected.p,0,expected.n*2));
            GPU(cudaMemset(out.p,0xff,out.n*2));
            if(m<=24) {
                auto bytes=draft?sm80_mxfp4_moe_small_m_dspark_ep3_workspace_bytes:sm80_mxfp4_moe_small_m_ep3_workspace_bytes;
                auto fn=draft?sm80_mxfp4_moe_small_m_dspark_ep3:sm80_mxfp4_moe_small_m_ep3;
                Buffer<Byte> ws(bytes(m));
                CHECK(!fn(x.p,gu.w.p,gu.s.p,down.w.p,down.s.p,ids.p,map.p,weights.p,nullptr,out.p,ws.p,ws.n,m,nullptr));
            } else if(m<=128) {
                Buffer<Byte> ws(sm80_mxfp4_moe_mid_m_workspace_bytes(m,top,local,5120,2304));
                CHECK(!sm80_mxfp4_moe_mid_m(x.p,gu.w.p,gu.s.p,down.w.p,down.s.p,ids.p,map.p,weights.p,
                    partial.p,ws.p,ws.n,m,top,local,global,5120,2304,10,nullptr));
            } else {
                vector<int> order,experts;
                for(int e=0;e<local;++e) {
                    for(int i=0;i<slots;++i) if(routes[i]==e) order.push_back(i);
                    while(order.size()%32) order.push_back(slots);
                    experts.resize(order.size()/32,e);
                }
                Buffer<int> sorted(order.size()),tiles(experts.size()),padded(1);
                int total=order.size(),blocks=experts.size();
                sorted.put(order.data(),total);
                tiles.put(experts.data(),blocks);
                padded.put(&total,1);
                CHECK(!sm80_mxfp4_moe_w13_swiglu(x.p,gu.w.p,gu.s.p,mid.p,sorted.p,tiles.p,padded.p,
                    weights.p,m,4608,5120,blocks,32,top,0,10,nullptr));
                CHECK(!sm80_mxfp4_moe_gemm(mid.p,down.w.p,down.s.p,partial.p,sorted.p,tiles.p,padded.p,
                    weights.p,slots,5120,2304,blocks,32,1,1,nullptr));
            }
            if(m>24) combine<<<dim3(20,m),256>>>(partial.p,out.p,top,nullptr);
            matvec<<<dim3(288,slots),256>>>(x.p,gu.reference.p,mid.p,2304,5120,top,ids.p,local,true);
            matvec<<<dim3(640,slots),256>>>(mid.p,down.reference.p,expected.p,5120,2304,1,ids.p,local,false);
            combine<<<dim3(20,m),256>>>(expected.p,nullptr,top,weights.p,ref.p);
            GPU(cudaGetLastError());
            printf("MXFP4 local=%d M=%d mode=%d",local,m,mode);
            compare(out.read(),ref.read(),2e-3,mode==1);
        }
    }
}

void clamp_test() {
    // Single nonzero K term gives exact inputs, including a gate below -limit.
    for(int k:{7,32}) for(int m:{1,64,256}) {
        Buffer<BF> x(m*k),gate(4*k),up(4*k),out(4*m);
        vector<BF> v(x.n,BF(1.f));
        x.put(v.data(),v.size());
        const float gates[]={12,-12,3,-3}, ups[]={20,-20,-11,2};
        for(int r=0;r<4;++r) {
            BF a(gates[r]),b(ups[r]);
            gate.put(&a,1,r*k);
            up.put(&b,1,r*k);
        }
        for(float limit:{-1.f,0.f,10.f}) {
            CHECK(bf16_tc::launch_swiglu_bf16(nullptr,runtime_group_min_sm(),gate.p,up.p,x.p,m,4,k,out.p,limit));
            auto actual=out.read();
            for(int i=0;i<m*4;++i) {
                float g=gates[i%4],u=ups[i%4];
                if(limit>0) {
                    g=std::min(g,limit);
                    u=std::clamp(u,-limit,limit);
                }
                CHECK(float(actual[i])==float(BF(g/(1+std::exp(-g))*u)));
            }
        }
    }
    puts("BF16 scalar/decode/prefill SwiGLU limits -1, 0, 10 passed");
}

struct Outputs {
    vector<std::pair<string,vector<Byte>>> data;
    template<class T> void save(string key,const Buffer<T>& b,size_t count=0) {
        auto v=b.read(count);
        if constexpr (std::is_same_v<T,BF> || std::is_same_v<T,float>) {
            for(auto x:v) CHECK(std::isfinite(float(x)));
        }
        auto* p=reinterpret_cast<Byte*>(v.data());
        data.emplace_back(key,vector<Byte>(p,p+v.size()*sizeof(T)));
    }
};

Outputs rank_test(int rank,const Marlin& q) {
    GPU(cudaSetDevice(rank));
    CHECK(!hdlab_mhc_init(rank));
    Outputs tensors;
    Buffer<Byte> w(q.weights.size()),s(q.scales.size()),ws(128<<20);
    w.put(q.weights.data(),w.n);
    s.put(q.scales.data(),s.n);
    Buffer<BF> x(512*32768),dense(384*5120),norm(5120);
    Buffer<float> fn(24*20480),post(8*4),comb(8*16),pre(8*4),bias(384);
    fill(x); fill(dense); fill(norm); fill(fn,.01f); fill(post); fill(comb); fill(pre); fill(bias);
    Buffer<Byte> wo(8192*4096);
    vector<Byte> host(wo.n);
    for(size_t i=0;i<host.size();++i) host[i]=(i*37+i/127)%119;
    wo.put(host.data(),host.size());
    Buffer<float> scales(8192*4096/1024);
    vector<float> ones(scales.n,1.f/128);
    scales.put(ones.data(),ones.size());
    for(int m:{1,2,3,5,6,7,64,512}) {
        string id=" M="+std::to_string(m);
        if(m<=8) {
            Buffer<BF> res(m*20480),layer(m*5120);
            CHECK(!hdlab_mhc_small_m_split_norm(x.p,x.p+8*5120,post.p,comb.p,pre.p,fn.p,norm.p,
                        res.p,layer.p,ws.p,ws.n,m,5120,1e-6f,nullptr));
            tensors.save("mhc.res"+id,res);
            tensors.save("mhc.norm"+id,layer);
        }
        if(m==2 || m==5 || m==7) continue;
        Buffer<float> mix(m*24);
        CHECK(!hdlab_mhc_mix_gemm_tc(x.p,fn.p,ws.p,mix.p,m,20480,nullptr));
        tensors.save("mhc.mix"+id,mix);
        Buffer<BF> out(m*32768);
        CHECK(!dsv41_linear(x.p,w.p,s.p,out.p,m,32768,1280,0,32768,ws.p,ws.n,nullptr));
        tensors.save("wq_b"+id,out);
        for(int i=0;i<4;++i) {
            CHECK(!dsv41_linear(x.p,w.p,s.p,out.p,m,8192,1280,i*8192,32768,ws.p,ws.n,nullptr));
            tensors.save("wq_b.slice"+std::to_string(i)+id,out,m*8192);
        }
        CHECK(bf16_tc::launch_gemm(nullptr,runtime_group_min_sm(),dense.p,x.p,m,384,5120,out.p));
        tensors.save("bf16"+id,out,m*384);
        CHECK(bf16_tc::launch_swiglu_bf16(nullptr,runtime_group_min_sm(),dense.p,dense.p+192*5120,x.p,m,192,5120,out.p,10));
        tensors.save("bf16.swiglu"+id,out,m*192);
        const int split=woa_splitk(m);
        CHECK(sm80_woa_workspace_bytes(m,8,1024,4096,split)<=int64_t(ws.n));
        CHECK(!sm80_woa_mxfp8_splitk_ws(x.p,wo.p,scales.p,out.p,ws.p,ws.n,m,8,1024,4096,split,nullptr));
        tensors.save("wo_a"+id,out,m*8192);
        for(int e:{384,128}) {
            const int k=e==384?6:3,local=e==384?128:43,cap=m*k+15*local;
            Buffer<int> map(e),ids(m*k),sorted(cap),experts((cap+15)/16),padded(1);
            Buffer<float> weights(m*k);
            vector<int> mapping(e,-1);
            std::iota(mapping.begin(),mapping.begin()+local,0);
            map.put(mapping.data(),e);
            CHECK(!sm80_fused_gate_topk_align(x.p,dense.p,bias.p,map.p,nullptr,nullptr,
                weights.p,ids.p,sorted.p,experts.p,padded.p,ws.p,m,5120,e,local,k,16,
                cap,experts.n,1.f,1,0,nullptr));
            auto key="router"+std::to_string(e)+id;
            tensors.save(key+".ids",ids);
            tensors.save(key+".weights",weights);
            tensors.save(key+".sorted",sorted);
            tensors.save(key+".experts",experts);
            tensors.save(key+".count",padded);
            if(m==1) {
                Buffer<BF> zeros(e*5120);
                Buffer<float> no_bias(e);
                CHECK(!sm80_fused_gate_topk_align(x.p,zeros.p,no_bias.p,map.p,nullptr,nullptr,
                    weights.p,ids.p,sorted.p,experts.p,padded.p,ws.p,m,5120,e,local,k,16,
                    cap,experts.n,1.f,1,0,nullptr));
                auto ties=ids.read();
                for(int j=0;j<k;++j) CHECK(ties[j]==j);
                tensors.save(key+".tied_ids",ids);
                tensors.save(key+".tied_weights",weights);
                tensors.save(key+".tied_sorted",sorted);
                tensors.save(key+".tied_experts",experts);
                tensors.save(key+".tied_count",padded);
            }
        }
        Buffer<float> logits(m*128),heads(m*32);
        fill(heads);
        Buffer<int> starts(m),ends(m),offsets(m+1),indices(m*128);
        vector<int> ptr(m+1),idx(m*128);
        for(int i=0;i<=m;++i) ptr[i]=i*128;
        for(int i=0;i<m*128;++i) idx[i]=i%128;
        offsets.put(ptr.data(),ptr.size());
        indices.put(idx.data(),idx.size());
        std::fill(ptr.begin(),ptr.end(),128);
        ends.put(ptr.data(),m);
        CHECK(!hdlab_mqa_logits_tc_h32_d128(x.p,dense.p,scales.p,heads.p,starts.p,ends.p,logits.p,m,128,128,nullptr));
        tensors.save("mqa"+id,logits);
        Buffer<Byte> cache(128*584);
        vector<Byte> page(cache.n,124);
        for(int r=0;r<128;++r) {
            int base=(r/64)*64*584+(r%64)*576;
            for(int i=0;i<448;++i) page[base+i]=(r+i)%64;
            for(int i=448;i<576;i+=2) {
                page[base+i]=(r+i)%128;
                page[base+i+1]=61;
            }
        }
        cache.put(page.data(),page.size());
        for(bool decode:{false,true}) {
            CHECK(!dsv41_mla64((uint16_t*)x.p,decode?(void*)cache.p:(void*)dense.p,indices.p,offsets.p,
                bias.p,(uint16_t*)out.p,m,128,1.f/sqrtf(512),decode,ws.p,ws.n,nullptr));
            tensors.save((decode?"mla.decode":"mla.prefill")+id,out);
        }
    }
    GPU(cudaDeviceSynchronize());
    return tensors;
}

void determinism(string dir) {
    Shard shard(official(dir,3));
    auto a=shard.matrix("layers.0.attn.wq_b");
    auto q=repack({&a,1});
    std::array<std::future<Outputs>,3> futures;
    for(int rank=0;rank<3;++rank)
        futures[rank]=std::async(std::launch::async,[&,rank]{return rank_test(rank,q);});
    auto ref=futures[0].get();
    for(int rank=1;rank<3;++rank) {
        auto got=futures[rank].get();
        CHECK(got.data.size()==ref.data.size());
        for(size_t i=0;i<ref.data.size();++i) {
            auto& [name,v]=ref.data[i];
            auto& [key,b]=got.data[i];
            CHECK(name==key && b.size()==v.size());
            size_t diff=0;
            for(size_t j=0;j<v.size();++j) diff+=__builtin_popcount(v[j]^b[j]);
            printf("rank=%d %s bytes=%zu bit_diff=%zu\n",rank,name.c_str(),v.size(),diff);
            CHECK(diff==0);
        }
    }
}
}

int main(int argc,char** argv) try {
    setbuf(stdout,nullptr);
    CHECK(argc>=2 && argc<=3);
    CHECK(getenv("CUDA_DEVICE_ORDER") && string(getenv("CUDA_DEVICE_ORDER"))=="PCI_BUS_ID");
    CHECK(getenv("CUDA_VISIBLE_DEVICES") && string(getenv("CUDA_VISIBLE_DEVICES"))=="1,2,3");
    int count;
    GPU(cudaGetDeviceCount(&count));
    CHECK(count==3);
    int sms[]={128,110,108};
    for(int i=0;i<3;++i) {
        cudaDeviceProp p;
        GPU(cudaGetDeviceProperties(&p,i));
        printf("rank=%d PCI=%02x SMs=%d\n",i,p.pciBusID,p.multiProcessorCount);
        CHECK(p.multiProcessorCount==sms[i]);
    }
    string mode=argc==3?argv[2]:"all";
    CHECK(mode=="all" || mode=="tp3" || mode=="fitq" || mode=="mx");
    if(mode=="all" || mode=="tp3") determinism(argv[1]);
    GPU(cudaSetDevice(0));
    clamp_test();
    if(mode=="all" || mode=="fitq") for(int layer:{0,21}) fitq_test(argv[1],layer);
    if(mode=="all" || mode=="mx") {
        fp8_test(argv[1]);
        fp4_test(argv[1],true);
        fp4_test(argv[1],false);
    }
    GPU(cudaDeviceSynchronize());
    printf("Stage 1BC %s passed\n",mode.c_str());
    return 0;
} catch(const std::exception& e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
