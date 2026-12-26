#pragma once
#include <math_constants.h>
#include "models/muse_glimmer15/glimmer15_vision.hpp"
#include "quant/linear_backend.hpp"

namespace hdlab::glimmer15::vision {
using B=__nv_bfloat16;
constexpr int D=1536, tile=128, out_dim=6656;
constexpr uint64_t work_bytes= (54ull<<20);
inline void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}

// Decode a window-major row without allocating index arrays. Edge windows
// contain just their valid pixels, including a short final strip of rows.
struct Grid {
    int h,w;
    __device__ int raster(int i,int& begin,int& end) const {
        int y=i/(32*w)*32, sh=min(32,h-y);
        int x=(i-y*w)/(32*sh)*32, sw=min(32,w-x);
        begin=y*w+x*sh;
        end=begin+sh*sw;
        return (y+(i-begin)/sw)*w+x+(i-begin)%sw;
    }
};
static __global__ void position(B* dst,const B* src,const B* table,Grid grid) {
    int a,b,r=grid.raster(blockIdx.x,a,b);
    float x=(r%grid.w+.5f)*32/grid.w-.5f,y=(r/grid.w+.5f)*32/grid.h-.5f;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        float pos=0;
        for(int j=0;j<4;j++){
            int u=int(floorf(x))+(j&1),v=int(floorf(y))+(j>>1);
            if(unsigned(u)<32 && unsigned(v)<32)
                pos+=float(table[(v*32+u)*D+d])*((1-fabsf(x-u))*(1-fabsf(y-v)));
        }
        dst[blockIdx.x*D+d]=B(float(src[r*D+d])+float(B(pos)));
    }
}
static __device__ float sum(float x){
    for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}
// Weightless RMSNorm on each projected row, before caching or scattering.
static __global__ void perception_norm(B* output) {
    B* row=output+blockIdx.x*out_dim;
    __shared__ float partial[8];
    float squares=0.f;
    for(int d=threadIdx.x;d<out_dim;d+=256) {
        float x=float(row[d]);
        squares+=x*x;
    }
    squares=sum(squares);
    int lane=threadIdx.x%32;
    if(!lane)partial[threadIdx.x/32]=squares;
    __syncthreads();
    float scale=rsqrtf(sum(lane<8?partial[lane]:0.f)/out_dim+1.e-5f);
    for(int d=threadIdx.x;d<out_dim;d+=256)
        row[d]=B(float(row[d])*scale);
}
static __global__ void norm(B* dst,const B* src,const B* weight,const B* bias,Grid shuffle={}) {
    int i=blockIdx.x;
    src+=i*D;
    __shared__ float s[8];
    float mu=0,var=0;
    for(int pass=0;pass<2;pass++){
        float accum=0;
        for(int d=threadIdx.x;d<D;d+=256){
            float z=float(src[d])-mu;
            accum+=pass?z*z:z;
        }
        accum=sum(accum);
        __syncthreads();
        if(!(threadIdx.x%32))s[threadIdx.x/32]=accum;
        __syncthreads();
        float v=sum(threadIdx.x%32<8?s[threadIdx.x%32]:0.f)/D;
        if(pass)var=rsqrtf(v+1.e-5f);else mu=v;
    }
    int stride=1;
    if(shuffle.w){
        int a,b,r=shuffle.raster(i,a,b),y=r/shuffle.w,x=r%shuffle.w;
        i=(y/2*(shuffle.w/2)+x/2)*4;
        dst+=(y%2)*2+x%2;
        stride=4;
    }
    for(int d=threadIdx.x;d<D;d+=256)
        dst[i*D+d*stride]=B((float(src[d])-mu)*var*float(weight[d])+float(bias[d]));
}
static __global__ void finish(B* x,const B* bias,int width,B* residual,bool gelu) {
    int i=blockIdx.x*256+threadIdx.x;
    float z=float(x[i]);
    if(bias)z=float(B(z+float(bias[i%width])));
    if(gelu)z=.5f*z*(1+erff(z*.7071067811865475f));
    if(residual)residual[i]=B(float(residual[i])+z);
    else x[i]=B(z);
}
static __global__ void rope(B* q,B* k,Grid grid){
    int a,b,r=grid.raster(blockIdx.x,a,b);
    int d=threadIdx.x%48;
    float angle=(1+(d<24?r%grid.w:r/grid.w))*float(exp2(double(-float(d%24)/24.f)*13.2877123795494493914817761139845));
    double ax=double(angle)*0.318309886183790671537767526745028724;
    float sv,cv;
    sincospif(float(ax-rint(ax*0.5)*2.0),&sv,&cv);
    float c=float(B(cv)),s=float(B(sv));
    for(int j=threadIdx.x;j<D/2;j+=192){
        int i=blockIdx.x*D+j/48*96+d;
        for(int z=0;z<2;z++){
            B* p=(z?k:q)+i;
            float x=float(p[0]),y=float(p[48]);
            p[0]=B(x*c-y*s);p[48]=B(y*c+x*s);
        }
    }
}
// One warp per head and query. Online softmax keeps storage linear in rows.
static __global__ void attend(B* dst,const B* q,const B* k,const B* v,int first,Grid grid,bool full){
    int head=blockIdx.y*4+threadIdx.x/32,lane=threadIdx.x%32;
    int i=first+blockIdx.x,lo,hi;
    grid.raster(i,lo,hi);
    if(full){lo=0;hi=grid.h*grid.w;}
    int d=head*96+lane;
    float x=q[i*D+d],y=q[i*D+d+32],z=q[i*D+d+64];
    float a=0,b=0,c=0,m=-CUDART_INF_F,t=0;
    for(int j=lo;j<hi;j++){
        int p=j*D+d;
        float score=sum(x*float(k[p])+y*float(k[p+32])+z*float(k[p+64]))*.102062072616f;
        float top=fmaxf(score,m),old=expf(m-top),w=expf(score-top);
        a=a*old+w*float(v[p]);b=b*old+w*float(v[p+32]);c=c*old+w*float(v[p+64]);
        t=t*old+w;m=top;
    }
    dst+=blockIdx.x*D+d;
    dst[0]=B(a/t);dst[32]=B(b/t);dst[64]=B(c/t);
}
inline void scatter(cudaStream_t st,B* hidden,int row,const B* image,int offset,int count) {
    check(cudaMemcpyAsync(hidden+row*out_dim,image+offset*out_dim,size_t(count)*out_dim*2,cudaMemcpyDefault,st));
}

class GlimmerVisionTower {
    Layout layout;
    uint8_t *host{},*weights{},*scratch{};
    cudaStream_t copy{};
    cudaEvent_t ready[2]{},done[2]{};
    B* large{};
    B* large_host{};
    uint64_t large_bytes{};
    // A full Exact BF16 block takes ~71 MiB. Use one bank on the compute
    // stream when two would exceed the 130 MiB tail including page rounding.
    bool double_buffered() const { return layout.bank <= (36ull<<20); }
    template<class LoadFn>
    void init_impl(LoadFn load_fn,uint8_t* w,uint8_t* work,unsigned max_tokens,uint64_t c_bytes){
        weights=w;scratch=work;
        if(streaming){
            check(cudaHostAlloc(&host,layout.bytes,cudaHostAllocDefault));
            load_fn(host);
            if(double_buffered()){
                check(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
                for(int i=0;i<2;++i){
                    check(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming));
                    check(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming));
                }
            }
        }else{
            std::vector<uint8_t> tmp(layout.bytes);
            load_fn(tmp.data());
            check(cudaMemcpy(w,tmp.data(),layout.bytes,cudaMemcpyHostToDevice));
        }
        // At the maximum 16K-patch grid one plane is exactly 48 MiB.
        // Keep the repeatedly scanned attention planes in device memory
        // ahead of Q and X, which are read only once per layer.
        large_bytes=uint64_t(max_tokens)*4*D*8;
        if(max_tokens>1024 && large_bytes/4*3>c_bytes){
            int device{};
            cudaDeviceProp prop{};
            check(cudaGetDevice(&device));
            check(cudaGetDeviceProperties(&prop,device));
            if(!prop.canMapHostMemory)throw std::runtime_error("vision overflow needs mapped host memory");
            check(cudaHostAlloc(&large_host,large_bytes,cudaHostAllocMapped));
            void* mapped=nullptr;
            check(cudaHostGetDevicePointer(&mapped,large_host,0));
            large=static_cast<B*>(mapped);
        }
    }
public:
    bool streaming{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    explicit GlimmerVisionTower(const fitq10::Container& c,fitq10::Mode mode):layout(c,mode){}
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    explicit GlimmerVisionTower(const fitq20::Container& c):layout(c){}
#endif
    GlimmerVisionTower(const GlimmerVisionTower&)=delete;
    ~GlimmerVisionTower(){
        if(copy)cudaStreamDestroy(copy);
        for(int i=0;i<2;++i){if(ready[i])cudaEventDestroy(ready[i]);if(done[i])cudaEventDestroy(done[i]);}
        if(host)cudaFreeHost(host);
        if(large_host)cudaFreeHost(large_host);
    }
    void sync_copy() { if (copy) cudaStreamSynchronize(copy); }
    uint64_t pinned_weights()const{return streaming?layout.bytes:0;}
    bool needs_f32_out()const{return layout.needs_f32_out;}
    uint64_t weight_bytes()const{return streaming?0:layout.bytes;}
    uint64_t scratch_bytes()const{return work_bytes+(streaming?(double_buffered()?2:1)*layout.bank:0);}
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    void init(const fitq10::Container& c,uint8_t* w,uint8_t* work,unsigned max_tokens,uint64_t c_bytes){
        init_impl([&](uint8_t* dst){ layout.load(c,dst); },w,work,max_tokens,c_bytes);
    }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    void init(const fitq20::Container& c,uint8_t* w,uint8_t* work,unsigned max_tokens,uint64_t c_bytes){
        init_impl([&](uint8_t* dst){ layout.load(c,dst); },w,work,max_tokens,c_bytes);
    }
#endif
    B* encode(cudaStream_t st,qlinear::Context ctx,const B* patches,Grid grid,B* output,
              B* text_c=nullptr,uint64_t c_bytes=0){
        if(grid.h<=0 || grid.w<=0 || ((grid.h|grid.w)&1) ||
           uint64_t(grid.h)*grid.w>large_bytes/(D*8))
            throw std::runtime_error("invalid image grid");
        int n=grid.h*grid.w;
        const size_t plane=size_t(n)*D;
        auto* x=reinterpret_cast<B*>(scratch);
        B *q,*k,*v;
        if(n<=4096){
            q=x+plane;k=q+plane;v=k+plane;
            // K and V are dead after the last attention layer.
            if(!output)output=k;
        }else{
            k=x;
            const auto available=c_bytes/(plane*sizeof(B));
            if((available && !text_c) || (available<3 && !large))
                throw std::runtime_error("short vision overflow scratch");
            v=available>=1?text_c:large;
            q=available>=2?text_c+plane:large+plane;
            x=available>=3?text_c+2*plane:large+2*plane;
            if(!output)throw std::runtime_error("large image needs projection storage");
        }
        auto* a=reinterpret_cast<B*>(scratch+(48ull<<20));
        B* b=a+tile*D,*mlp=b+tile*D,*post=mlp+tile*8960;
        int chunk=tile;
#if defined(HDLAB_ENABLE_QUANT_FITQ10) || defined(HDLAB_ENABLE_QUANT_FITQ20)
        if(ctx.fitq_in_elems)chunk=std::min(chunk,int(ctx.fitq_in_elems/8960));
        if(layout.needs_f32_out || ctx.fitq_out_elems)chunk=std::min(chunk,int(ctx.fitq_out_elems/8960));
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if(ctx.fitq_ws_bytes){
            while(chunk>0 && fitq20::rht_workspace_bytes(uint32_t(chunk),8960u,16u)>ctx.fitq_ws_bytes) --chunk;
        }
#else
        if(ctx.fitq_ws_bytes)chunk=std::min(chunk,int((ctx.fitq_ws_bytes>4096?ctx.fitq_ws_bytes-4096:0)/9472));
#endif
#endif
        if(!chunk)throw std::runtime_error("short vision F scratch");
        auto stage=[&](int i){
            if(!copy)return;
            auto& g=layout.groups[i];
            check(cudaStreamWaitEvent(copy,done[i%2]));
            check(cudaMemcpyAsync(scratch+work_bytes+(i%2)*layout.bank,host+g.start,g.bytes,cudaMemcpyHostToDevice,copy));
            check(cudaEventRecord(ready[i%2],copy));
        };
        if(copy)for(auto e:done)check(cudaEventRecord(e,st));
        stage(0);
        for(int i=0;i<54;i++){
            auto& g=layout.groups[i];
            uint8_t* base;
            if(copy){
                base=scratch+work_bytes+(i%2)*layout.bank;
                check(cudaStreamWaitEvent(st,ready[i%2]));
                if(i<53)stage(i+1);
            }else if(streaming){
                base=scratch+work_bytes;
                check(cudaMemcpyAsync(base,host+g.start,g.bytes,cudaMemcpyHostToDevice,st));
            }else{
                base=weights+g.start;
            }
            auto ptr=[&](int j){return reinterpret_cast<B*>(base+g.params[j].offset);};
            auto linear=[&](int j,B* src,B* dst,int rows,B* res=nullptr,bool gelu=false){
                const auto& p=g.params[j];
                bool ok;
                if(p.packed) {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
                    qlinear::Weight w{};
                    w.kind=qlinear::QuantKind::Fitq10;
                    w.fitq.w=p.plan;
                    w.fitq.w.data=base+p.offset;
                    ok=ctx.linear(st,w,src,rows,dst);
#else
                    ok=false;
#endif
                }
#ifdef HDLAB_ENABLE_QUANT_FITQ20
                else if(p.packed20) {
                    qlinear::Weight w{};
                    w.kind=qlinear::QuantKind::Fitq20;
                    w.fitq20.w=p.plan20;
                    const uint8_t* pbase=base+p.offset;
                    w.fitq20.w.data=pbase+p.v2_data_off;
                    w.fitq20.w.s_row=reinterpret_cast<const float*>(pbase+p.v2_srow_off);
                    if(w.fitq20.w.rot_out>1u)
                        w.fitq20.w.out_signs=reinterpret_cast<const uint32_t*>(pbase+p.v2_osign_off);
                    if(w.fitq20.w.rot_in>1u)
                        w.fitq20.w.sign_in=reinterpret_cast<const uint32_t*>(pbase+p.v2_isign_off);
                    ok=ctx.linear(st,w,src,rows,dst);
                }
#endif
                else {
                    ok=bf16_lin::launch_linear(st,ctx.sms,
                        {reinterpret_cast<const uint16_t*>(ptr(j)),p.n,p.k},src,rows,dst);
                }
                if(!ok)throw std::runtime_error("vision linear "+p.name);
                if(i<=50||gelu)finish<<<rows*p.n/256,256,0,st>>>(dst,i<=50?ptr(j+1):nullptr,p.n,res,gelu);
            };
            if(!i){
                const auto bytes=size_t(n)*1176*2;
                if(v==large) {
                    // Use the CPU alias of the mapped plane. Drain any
                    // preceding image access before writing them on the CPU.
                    check(cudaStreamSynchronize(st));
                    std::memcpy(large_host,patches,bytes);
                } else {
                    check(cudaMemcpyAsync(v,patches,bytes,cudaMemcpyHostToDevice,st));
                }
                if(!bf16_lin::launch_linear(st,ctx.sms,{reinterpret_cast<uint16_t*>(ptr(0)),D,1176},v,n,k))
                    throw std::runtime_error("vision patch embedding");
                position<<<n,256,0,st>>>(q,k,ptr(1),grid);
                norm<<<n,256,0,st>>>(x,q,ptr(2),ptr(3),Grid{});
                check(cudaMemcpyAsync(post,ptr(4),2*D*sizeof(B),cudaMemcpyDeviceToDevice,st));
            }else if(i<=50){
                for(int r=0;r<n;r+=chunk){
                    int m=std::min(n-r,chunk);
                    norm<<<m,256,0,st>>>(a,x+r*D,ptr(0),ptr(1),Grid{});
                    linear(4,a,q+r*D,m);linear(6,a,k+r*D,m);linear(8,a,v+r*D,m);
                }
                rope<<<n,192,0,st>>>(q,k,grid);
                for(int r=0;r<n;r+=chunk){
                    int m=std::min(n-r,chunk);
                    attend<<<dim3(m,4),128,0,st>>>(a,q,k,v,r,grid,i%4==0||i==50);
                    linear(10,a,b,m,x+r*D);
                    norm<<<m,256,0,st>>>(a,x+r*D,ptr(2),ptr(3),Grid{});
                    linear(12,a,mlp,m,nullptr,true);
                    linear(14,mlp,b,m,x+r*D);
                }
                if(i==50)norm<<<n,256,0,st>>>(q,x,post,post+D,grid);
            }else{
                int width=i==51?6144:4096;
                for(int r=0;r<n/4;r+=chunk)
                    linear(0,(i==52?x:q)+r*width,(i==51?x:i==52?q:output)+r*(i==53?6656:4096),
                           std::min(n/4-r,chunk),nullptr,i!=53);
            }
            if(copy)check(cudaEventRecord(done[i%2],st));
        }
        perception_norm<<<n/4,256,0,st>>>(output);
        check(cudaGetLastError());
        return output;
    }
};
}
