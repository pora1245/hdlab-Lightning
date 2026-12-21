#include "core/plain8_tc.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace hdlab::plain8_tc;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)
void check(cudaError_t e) {
    if (e!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T>
struct Buffer {
    size_t n;
    T* p;
    explicit Buffer(size_t count): n(count) {
        check(cudaMalloc(&p,(n+128)*sizeof(T)));
        check(cudaMemset(p,0xa5,(n+128)*sizeof(T)));
        p+=64;
    }
    Buffer(const Buffer&)=delete;
    ~Buffer() {
        for (auto edge : {p-64,p+n}) {
            unsigned char bytes[64*sizeof(T)];
            check(cudaMemcpy(bytes,edge,sizeof(bytes),cudaMemcpyDeviceToHost));
            for (auto b : bytes) CHECK(b==0xa5);
        }
        check(cudaFree(p-64));
    }
    void set(const std::vector<T>& h) {
        CHECK(h.size()==n);
        check(cudaMemcpy(p,h.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return h;
    }
};

// Scalar FP32 oracle. Binary scales and bounded codes make all partial
// sums exactly representable, independently of the production reduction.
__global__ void reference(const float* x,Rows g,Rows u,int m,int n,int k,float* down,float* act) {
    int c=blockIdx.x, r=blockIdx.y*128+threadIdx.x;
    if (r>=m) return;
    float a=0,b=0;
    for (int j=0;j<k;j++) {
        a+=x[r*k+j]*(g.data[c*k+j]*g.scale[c]);
        b+=x[r*k+j]*(u.data[c*k+j]*u.scale[c]);
    }
    down[r*n+c]=a;
    act[r*n+c]=a/(1.f+expf(-a))*b;
}

void compare(const std::vector<float>& got,const std::vector<float>& ref) {
    double a=0,b=0,d=0;
    for (size_t i=0;i<got.size();i++) {
        double x=got[i],y=ref[i];
        CHECK(std::isfinite(x) && std::isfinite(y));
        a+=x*x; b+=y*y; d+=x*y;
    }
    double cos = (a>0 && b>0) ? d/std::sqrt(a*b) : -1.0;
    if (!(cos>=0.9998 && std::abs(a/b-1)<0.005)) {
        std::fprintf(stderr,"compare FAIL: cos=%.6f norm_ratio=%.6f a=%.4e b=%.4e\n",cos,a/b,a,b);
    }
    CHECK(a>0 && b>0 && cos>=0.9998);
    CHECK(std::abs(a/b-1)<0.005);
}

void run(int m,int n,int k) {
    std::printf("M=%d N=%d K=%d\n",m,n,k);
    std::mt19937 rng(m+n+k);
    std::vector<float> x(m*k),gs(n),us(n),expected(m);
    std::vector<__nv_bfloat16> router(k);
    std::vector<int8_t> w(n*k),v(n*k);
    for (auto& z : router) z=float(int(rng()%17)-8)/256;
    for (int i=0;i<n;i++) {
        gs[i]=std::ldexp(1.f,-9-i%3);
        us[i]=std::ldexp(1.f,-10-i%2);
    }
    for (auto& z : w) z=int(rng()%63)-31;
    for (auto& z : v) z=int(rng()%63)-31;
    for (int r=0;r<m;r++) {
        float dot=0;
        for (int j=0;j<k;j++) {
            float z=(r && r%7==0) ? 0 : j ? int(rng()%255)-127 : 127;
            x[r*k+j]=z*std::ldexp(1.f,-7-r%3);
            dot+=x[r*k+j]*float(router[j]);
        }
        expected[r]=1.f/(1.f+std::exp(-dot));
    }
    Buffer<float> input(m*k),wg(n),wu(n),xs(m),ys(m),scale(m),out(m*n),down(m*n),act(m*n);
    Buffer<int8_t> g(n*k),u(n*k),qx(m*k),qy(m*n);
    Buffer<__nv_bfloat16> rw(k),bf(m*k);
    input.set(x); g.set(w); u.set(v); wg.set(gs); wu.set(us); rw.set(router);
    bf.set(std::vector<__nv_bfloat16>(x.begin(),x.end()));
    Rows a{qx.p,xs.p},b{g.p,wg.p},c{u.p,wu.p};
    reference<<<dim3(n,(m+127)/128),128>>>(input.p,b,c,m,n,k,down.p,act.p);
    check(cudaGetLastError());
    for (bool use_bf : {true,false}) {
        CHECK(use_bf ? launch_quantize_rows_i8(nullptr,bf.p,m,k,qx.p,xs.p)
                     : launch_quantize_rows_i8(nullptr,input.p,m,k,qx.p,xs.p));
        auto q=qx.get();
        auto s=xs.get();
        for (int i=0;i<m*k;i++) {
            CHECK(q[i]*s[i/k]==x[i]);
            if (i/k && (i/k)%7==0) CHECK(s[i/k]==0 && q[i]==0);
        }
    }
    CHECK(launch_gemm_i8(nullptr,a,b,m,n,k,out.p));
    compare(out.get(),down.get());
    auto ref=act.get();
    CHECK(launch_swiglu_i8(nullptr,a,b,c,m,n,k,out.p));
    compare(out.get(),ref);
    check(cudaMemset(out.p,0xff,m*n*sizeof(float)));
    CHECK(launch_swiglu_i8(nullptr,a,b,c,m,n,k,nullptr,qy.p,ys.p,
                            {rw.p,input.p,scale.p},out.p));
    compare(scale.get(),expected);
    auto y=out.get();
    compare(y,ref);

    auto codes=qy.get();
    auto scales=ys.get();
    // Compare byte output to the FP32 oracle with the same row format.
    // Check the rounding error against the unrounded product separately.
    for (int r=0;r<m;r++) {
        float peak=0;
        for (int j=0;j<n;j++) peak=std::max(peak,std::abs(ref[r*n+j]));
        float s=peak/127.f;
        CHECK(std::abs(scales[r]-s)<=1e-5f*s);
        if (s) for (int j=0;j<n;j++) ref[r*n+j]=std::nearbyint(ref[r*n+j]/s)*s;
    }
    for (int i=0;i<m*n;i++) {
        float s=scales[i/n];
        CHECK(std::isfinite(s) && s>=0);
        CHECK(std::abs(y[i]-codes[i]*s)<=0.501f*s);
        if (s==0) CHECK(codes[i]==0);
        y[i]=codes[i]*s;
    }
    compare(y,ref);

    // Replay the complete path with the same storage lifetimes as inference.
    if (n==640 && (m<=4 || m==32 || m==33 || m==4096)) {
        Buffer<float> result(m*k),oracle(m*k),transposed_scale(k);
        transposed_scale.set(std::vector<float>(k,1.f/512));
        Rows weights{g.p,transposed_scale.p};
        // Precompute independent FP32 down projection of rounded products.
        act.set(ref);
        reference<<<dim3(k,(m+127)/128),128>>>(act.p,weights,weights,m,k,n,oracle.p,result.p);
        check(cudaDeviceSynchronize());
        cudaStream_t st;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        CHECK(launch_quantize_rows_i8(st,input.p,m,k,qx.p,xs.p));
        CHECK(launch_swiglu_i8(st,a,b,c,m,n,k,nullptr,qy.p,ys.p,
                               {rw.p,input.p,scale.p,true},result.p));
        CHECK(launch_gemm_i8(st,{qy.p,ys.p},weights,m,k,n,result.p));
        check(cudaStreamEndCapture(st,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        for (int i=0;i<2;i++) check(cudaGraphLaunch(exec,st));
        check(cudaStreamSynchronize(st));
        compare(result.get(),oracle.get());
        auto logits=scale.get();
        for (float& z : logits) z=1.f/(1.f+std::exp(-z));
        compare(logits,expected);
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaStreamDestroy(st));
    }
}
}

int main() {
    int count=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    for (int m : {1,2,3,4,5,7,8,16,24,32,33,48,64,128,512,4096}) {
        run(m,640,2560);
        run(m,2560,640);
        run(m,128,512);
        run(m,96,128);
    }
    run(65,96,32);
    run(97,96,96);
}
