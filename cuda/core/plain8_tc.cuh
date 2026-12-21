#pragma once
#ifdef __CUDACC__
#include "int8_mma.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace hdlab::plain8_tc {
struct Rows {
    const int8_t* data;
    const float* scale;
};

namespace detail {
template<class T>
static __global__ void quantize(const T* x,int8_t* q,float* scale,int k) {
    int r=blockIdx.x, t=threadIdx.x;
    x+=r*k;
    q+=r*k;
    float peak=0;
    for (int i=t;i<k;i+=256) peak=fmaxf(peak,fabsf(float(x[i])));
    __shared__ float peaks[8];
    peak=row8::warp_peak(peak);
    if (!(t&31)) peaks[t/32]=peak;
    __syncthreads();
    peak=row8::warp_peak(peaks[t%8]);
    float s=peak/127.f;
    if (!t) scale[r]=s;
    float inv=s ? 1.f/s : 0.f;
    for (int i=t;i<k;i+=256) q[i]=row8::quantize(float(x[i]),inv);
}

template<class T>
__device__ __forceinline__ T sum(T v) {
    #pragma unroll
    for (int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
    return v;
}

static __global__ void router_dot(const float* x,const __nv_bfloat16* w,float* out,int k,bool logits) {
    int t=threadIdx.x, r=blockIdx.x;
    float a=0;
    for (int i=t;i<k;i+=256) a=fmaf(x[r*k+i],float(w[i]),a);
    __shared__ float part[8];
    a=sum(a);
    if (!(t&31)) part[t/32]=a;
    __syncthreads();
    if (t<32) {
        a=sum(t<8 ? part[t] : 0.f);
        if (!t) out[r]=logits ? a : 1.f/(1.f+expf(-a));
    }
}

struct Problem {
    Rows x,w,u;
    float* out;
    int m,n,k;

    template<bool Gate>
    __device__ __forceinline__ void store(int r,int c,int g,int up) const {
        float y=float(g)*(w.scale[c]*x.scale[r]);
        if constexpr (Gate) y=(y/(1.f+expf(-y)))*(float(up)*(u.scale[c]*x.scale[r]));
        out[r*n+c]=y;
    }
};

__device__ __forceinline__ int dot(int4 a,int4 b,int v) {
    v=__dp4a(a.x,b.x,v);
    v=__dp4a(a.y,b.y,v);
    v=__dp4a(a.z,b.z,v);
    return __dp4a(a.w,b.w,v);
}

// Four warps split K. Each weight vector feeds all live token rows.
template<bool Gate,int M>
static __global__ void gemv(Problem p) {
    int t=threadIdx.x, c=blockIdx.x;
    int g[M]={},u[M]={};
    for (int i=t*16;i<p.k;i+=128*16) {
        int4 w=*reinterpret_cast<const int4*>(p.w.data+c*p.k+i);
        int4 b{};
        if constexpr (Gate) b=*reinterpret_cast<const int4*>(p.u.data+c*p.k+i);
        #pragma unroll
        for (int r=0;r<M;r++) {
            int4 x=*reinterpret_cast<const int4*>(p.x.data+r*p.k+i);
            g[r]=dot(x,w,g[r]);
            if constexpr (Gate) u[r]=dot(x,b,u[r]);
        }
    }
    __shared__ int2 part[M][4];
    #pragma unroll
    for (int r=0;r<M;r++) {
        int a=sum(g[r]),b=Gate ? sum(u[r]) : 0;
        if (!(t&31)) part[r][t/32]={a,b};
    }
    __syncthreads();
    if (t<M) {
        int a=0,b=0;
        #pragma unroll
        for (int i=0;i<4;i++) {
            a+=part[t][i].x;
            b+=part[t][i].y;
        }
        p.store<Gate>(t,c,a,b);
    }
}

__device__ __forceinline__ void copy16(int8_t* dst,const int8_t* src,bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(unsigned(__cvta_generic_to_shared(dst))),"l"(src),"r"(valid ? 16 : 0) : "memory");
}

// Each stage covers K=32. Pad by 16 bytes to spread fragment reads across banks.
template<bool Gate>
__device__ __forceinline__ void stage(int8_t* sm,Problem p,int r,int c,int k) {
    if (k<p.k) {
        int i=threadIdx.x/2, j=(threadIdx.x%2)*16;
        sm+=i*48+j;
        int a=(r+i<p.m ? r+i : 0)*p.k+k+j;
        int b=(c+i<p.n ? c+i : 0)*p.k+k+j;
        copy16(sm,p.x.data+a,r+i<p.m);
        copy16(sm+64*48,p.w.data+b,c+i<p.n);
        if constexpr (Gate) copy16(sm+128*48,p.u.data+b,c+i<p.n);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ unsigned word(const int8_t* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

// A is token-major, B is output-major. Decode streams directly from cache
// with one 16x8 tile per warp. Prefill shares a 64x64 tile across four warps.
template<bool Gate,bool Pipeline>
static __global__ __launch_bounds__(128) void mma(Problem p) {
    constexpr int I=Pipeline ? 2 : 1, J=Pipeline ? 4 : 1, S=(Gate ? 3 : 2)*64*48;
    __shared__ __align__(16) int8_t sm[Pipeline ? 3*S : 1];
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int r0=blockIdx.y*(Pipeline ? 64 : 16), c0=blockIdx.x*(Pipeline ? 64 : 8);
    int r=r0+(Pipeline ? warp/2*32 : 0), c=c0+(Pipeline ? warp%2*32 : 0);
    int g[I][J][4]={},u[I][J][4]={};
    if constexpr (Pipeline) {
        stage<Gate>(sm,p,r0,c0,0);
        stage<Gate>(sm+S,p,r0,c0,32);
    }
    for (int k=0;k<p.k;k+=32) {
        int8_t* tile=sm;
        if constexpr (Pipeline) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            stage<Gate>(sm+((k/32+2)%3)*S,p,r0,c0,k+64);
            tile=sm+(k/32%3)*S;
        }
        int off=lane%4*4;
        unsigned a[I][4];
        #pragma unroll
        for (int i=0;i<I;i++) {
            #pragma unroll
            for (int h=0;h<2;h++) {
                int row=r+16*i+8*h+lane/4;
                auto x=Pipeline ? tile+(row-r0)*48+off : p.x.data+(row<p.m ? row : 0)*p.k+k+off;
                a[i][h]=word(x);
                a[i][h+2]=word(x+16);
            }
        }
        #pragma unroll
        for (int j=0;j<J;j++) {
            int col=c+8*j+lane/4;
            auto w=Pipeline ? tile+(64+col-c0)*48+off : p.w.data+col*p.k+k+off;
            #pragma unroll
            for (int i=0;i<I;i++) {
                auto& v=a[i];
                row8::mma_m16n8k32_s8(g[i][j],v[0],v[1],v[2],v[3],word(w),word(w+16));
                if constexpr (Gate) {
                    auto b=Pipeline ? w+64*48 : p.u.data+col*p.k+k+off;
                    row8::mma_m16n8k32_s8(u[i][j],v[0],v[1],v[2],v[3],word(b),word(b+16));
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<I;i++)
        #pragma unroll
        for (int j=0;j<J;j++)
            #pragma unroll
            for (int h=0;h<4;h++) {
                int row=r+16*i+lane/4+h/2*8,col=c+8*j+lane%4*2+h%2;
                if (row<p.m && col<p.n) p.store<Gate>(row,col,g[i][j][h],u[i][j][h]);
            }
}

template<bool Gate>
inline bool launch(cudaStream_t st,Problem p) {
    if (p.m<=0 || p.n<=0 || p.k<=0 || p.k%32 || p.n%32 || !p.out ||
        !p.x.data || !p.x.scale || !p.w.data || !p.w.scale ||
        (Gate && (!p.u.data || !p.u.scale)) ||
        ((uintptr_t(p.x.data)|uintptr_t(p.w.data)|uintptr_t(p.u.data))&15)) return false;
    switch (p.m) {
        case 1: gemv<Gate,1><<<p.n,128,0,st>>>(p); break;
        case 2: gemv<Gate,2><<<p.n,128,0,st>>>(p); break;
        case 3: gemv<Gate,3><<<p.n,128,0,st>>>(p); break;
        case 4: gemv<Gate,4><<<p.n,128,0,st>>>(p); break;
        default:
            if (p.m<=32) mma<Gate,false><<<dim3(p.n/8,(p.m+15)/16),32,0,st>>>(p);
            else mma<Gate,true><<<dim3((p.n+63)/64,(p.m+63)/64),128,0,st>>>(p);
    }
    return cudaGetLastError()==cudaSuccess;
}
} // namespace detail

template<class T>
inline bool launch_quantize_rows_i8(cudaStream_t st,const T* x,int m,int k,int8_t* q,float* scale) {
    if (!x || !q || !scale || m<=0 || k<=0) return false;
    detail::quantize<<<m,256,0,st>>>(x,q,scale,k);
    return cudaGetLastError()==cudaSuccess;
}

inline bool launch_gemm_i8(cudaStream_t st,Rows x,Rows w,int m,int n,int k,float* out) {
    return detail::launch<false>(st,{x,w,{},out,m,n,k});
}

struct Router {
    const __nv_bfloat16* weight;
    const float* input;
    float* scale;
    bool logits=false; // For consumers that already apply sigmoid.
};

// For byte-only output supply m*n temporary floats in scratch. Row maxima
// span multiple CTAs, so rescale after all fused epilogues on this stream.
inline bool launch_swiglu_i8(cudaStream_t st,Rows x,Rows gate,Rows up,int m,int n,int k,
        float* out,int8_t* q=nullptr,float* scale=nullptr,Router router={},float* scratch=nullptr) {
    float* y=out ? out : scratch;
    if ((!out && !q) || bool(q)!=bool(scale) ||
        (router.weight && (!router.input || !router.scale))) return false;
    if (!detail::launch<true>(st,{x,gate,up,y,m,n,k})) return false;
    if (router.weight) {
        detail::router_dot<<<m,256,0,st>>>(router.input,router.weight,router.scale,k,router.logits);
        if (cudaGetLastError()!=cudaSuccess) return false;
    }
    return !q || launch_quantize_rows_i8(st,y,m,n,q,scale);
}
} // namespace hdlab::plain8_tc
#endif
