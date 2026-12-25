#pragma once
#include "qwen38_vision.hpp"
#include "quant/bf16/bf16_linear.cuh"
#include "quant/fitq10/fitq10_linear.cuh"
#include <math_constants.h>

namespace hdlab::qwen38::vit {
using B=__nv_bfloat16;
struct Grid {
    unsigned h,w;
    __device__ unsigned row(unsigned p) const { return (p/4/(w/2))*2+(p/2)%2; }
    __device__ unsigned col(unsigned p) const { return (p/4%(w/2))*2+p%2; }
};
static __global__ void position(B* x,const B* table,Grid grid) {
    const unsigned p=blockIdx.x;
    float y=grid.row(p)*47.f/(grid.h-1),u=grid.col(p)*47.f/(grid.w-1);
    int y0=int(y),x0=int(u),y1=min(y0+1,47),x1=min(x0+1,47);
    float wy=y-y0,wx=u-x0;
    for (unsigned d=threadIdx.x;d<width;d+=blockDim.x) {
        auto at=[&](int r,int c){return float(table[(48*r+c)*width+d]);};
        float a=(1-wx)*at(y0,x0)+wx*at(y0,x1);
        float b=(1-wx)*at(y1,x0)+wx*at(y1,x1);
        x[p*width+d]=B(float(x[p*width+d])+((1-wy)*a+wy*b));
    }
}
static __device__ float warp_sum(float x) {
    for (int s=16;s;s/=2) x+=__shfl_xor_sync(0xffffffff,x,s);
    return x;
}
static __global__ void norm(B* out,const B* in,const B* gain,const B* bias) {
    __shared__ float partial[8];
    in+=blockIdx.x*width;
    out+=blockIdx.x*width;
    float mean=0,scale=0;
    for (int pass=0;pass<2;++pass) {
        float acc=0;
        for (unsigned d=threadIdx.x;d<width;d+=256) {
            float x=float(in[d])-mean;
            acc+=pass?x*x:x;
        }
        acc=warp_sum(acc);
        __syncthreads();
        unsigned lane=threadIdx.x%32;
        if (!lane) partial[threadIdx.x/32]=acc;
        __syncthreads();
        float m=warp_sum(lane<8?partial[lane]:0.f)/width;
        if (pass) scale=rsqrtf(m+1.e-6f);
        else mean=m;
    }
    for (unsigned d=threadIdx.x;d<width;d+=256)
        out[d]=B((float(in[d])-mean)*scale*float(gain[d])+float(bias[d]));
}
enum Activation { Identity,TanhGelu,ExactGelu };
static __global__ void finish(B* out,const B* bias,unsigned cols,unsigned count,B* residual,Activation act) {
    unsigned j=blockIdx.x*256+threadIdx.x;
    if (j>=count) return;
    float x=float(out[j])+float(bias[j%cols]);
    if (act==TanhGelu) x=.5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));
    if (act==ExactGelu) x=.5f*x*(1+erff(x*.7071067811865475f));
    if (residual) residual[j]=B(float(residual[j])+x);
    else out[j]=B(x);
}
// [patch, Q/K/V, head, 72]. Frequencies are [height, width], repeated
// across the two halves. V remains unrotated.
static __global__ void rope(B* qkv,Grid grid) {
    unsigned p=blockIdx.x,d=threadIdx.x%36;
    float angle=(d<18?grid.row(p):grid.col(p))/powf(10000.f,float(d%18)/18);
    float s,c;
    // Coordinates are bounded by 8191. Reduce by a split 2*pi before
    // the intrinsic so even the widest grid stays in its accurate range
    // without libdevice's large-angle stack frame.
    float turns=nearbyintf(angle*.15915494309189535f);
    float reduced=__fmaf_rn(-turns,6.2831854820251465f,angle);
    reduced=__fmaf_rn(turns,1.7484555314695172e-7f,reduced);
    __sincosf(reduced,&s,&c);
    for (unsigned i=threadIdx.x;i<width;i+=144) {
        auto pair=qkv+p*3*width+i/36*72+d;
        float x=pair[0],y=pair[36];
        pair[0]=B(x*c-y*s);
        pair[36]=B(y*c+x*s);
    }
}
// Four warps per CTA. Each warp streams all keys for one query/head,
// holding 72 numerator components and the running normalizer in registers.
static __global__ void attention(B* out,const B* qkv,unsigned n) {
    unsigned lane=threadIdx.x%32,d=(blockIdx.y*4+threadIdx.x/32)*72+lane;
    auto q=qkv+blockIdx.x*3*width+d;
    float a=q[0],b=q[32],c=lane<8?float(q[64]):0.f;
    float x=0,y=0,z=0,den=0,peak=-CUDART_INF_F;
    for (unsigned i=0;i<n;++i) {
        auto k=qkv+i*3*width+width+d,v=k+width;
        float score=warp_sum(a*float(k[0])+b*float(k[32])+(lane<8?c*float(k[64]):0.f))*rsqrtf(72.f);
        float next=fmaxf(peak,score),old=expf(peak-next),w=expf(score-next);
        x=x*old+w*float(v[0]);
        y=y*old+w*float(v[32]);
        if (lane<8) z=z*old+w*float(v[64]);
        den=den*old+w;
        peak=next;
    }
    out+=blockIdx.x*width+d;
    out[0]=B(x/den);
    out[32]=B(y/den);
    if (lane<8) out[64]=B(z/den);
}

struct Context {
    cudaStream_t stream;
    unsigned sms;
    fitq10::Mode mode;
    float* conversion;
    template<class A>
    bool linear(const A& a,const B* src,B* dst,unsigned rows,Activation act=Identity,B* residual=nullptr) const {
        const auto& w=a.weight;
        constexpr unsigned elems=tile*merged;
        if (w.raw) {
            if (!bf16_lin::launch_linear(stream,sms,
                {reinterpret_cast<const uint16_t*>(w.raw),w.rows,w.cols},src,rows,dst)) return false;
        } else {
            // launch_group stages FP32 input and dispatches integer_mma.
            // Its FP32 output fallback handles the 4304 column tail.
            fitq10_lin::WeightView view{w.matrix};
            if (!fitq10_lin::launch_group(stream,mode,sms,&view,&dst,1,src,rows,1,
                conversion,elems,conversion+elems,elems,conversion+2*elems,mma_bytes)) return false;
        }
        const unsigned count=rows*w.rows;
        finish<<<(count+255)/256,256,0,stream>>>(dst,reinterpret_cast<const B*>(a.bias.raw),w.rows,count,residual,act);
        return cudaGetLastError()==cudaSuccess;
    }
};
template<class T>
bool encode(cudaStream_t st,unsigned sms,fitq10::Mode mode,const Weights<T>& w,Grid grid,
            const void* host,B* work,B* result) {
    unsigned n=grid.h*grid.w;
    B *x=work,*qkv=x+n*width,*tmp=qkv+n*3*width,*a=tmp+n*width,*b=a+tile*merged;
    Context ctx{st,sms,mode,reinterpret_cast<float*>(b+tile*merged)};
    auto ln=[&](const auto& l,B* dst,const B* src,unsigned rows) {
        norm<<<rows,256,0,st>>>(dst,src,reinterpret_cast<const B*>(l.weight.raw),
                                reinterpret_cast<const B*>(l.bias.raw));
    };
    if (cudaMemcpyAsync(qkv,host,2ull*n*patch,cudaMemcpyHostToDevice,st)!=cudaSuccess ||
        !ctx.linear(w.embed,qkv,x,n)) return false;
    position<<<n,256,0,st>>>(x,reinterpret_cast<const B*>(w.position.raw),grid);
    for (auto& l:w.blocks) {
        ln(l.norm1,tmp,x,n);
        for (unsigned i=0;i<n;i+=tile)
            if (!ctx.linear(l.qkv,tmp+i*width,qkv+i*3*width,std::min(tile,n-i))) return false;
        rope<<<n,144,0,st>>>(qkv,grid);
        attention<<<dim3(n,4),128,0,st>>>(tmp,qkv,n);
        for (unsigned i=0;i<n;i+=tile) {
            unsigned rows=std::min(tile,n-i);
            auto r=x+i*width;
            if (!ctx.linear(l.proj,tmp+i*width,a,rows,Identity,r)) return false;
            ln(l.norm2,a,r,rows);
            if (!ctx.linear(l.fc1,a,b,rows,TanhGelu) || !ctx.linear(l.fc2,b,a,rows,Identity,r)) return false;
        }
    }
    ln(w.norm,tmp,x,n);
    for (unsigned i=0;i<n/4;i+=tile) {
        unsigned rows=std::min(tile,n/4-i);
        if (!ctx.linear(w.fc1,tmp+i*merged,a,rows,ExactGelu) ||
            !ctx.linear(w.fc2,a,result+i*output,rows)) return false;
    }
    return cudaGetLastError()==cudaSuccess;
}
}
