#include "models/qwen38_fn/qwen38_vision.cuh"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace hdlab::qwen38::vit;
using Host=std::vector<float>;

static void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Buffer {
    B* ptr{};
    explicit Buffer(size_t n) { check(cudaMalloc(&ptr,n*sizeof(B))); }
    ~Buffer() { cudaFree(ptr); }
    void upload(const Host& a) {
        std::vector<B> b(a.begin(),a.end());
        check(cudaMemcpy(ptr,b.data(),2*a.size(),cudaMemcpyHostToDevice));
    }
    void compare(const char* name,const Host& ref,float tol=.005f) {
        std::vector<B> b(ref.size());
        check(cudaMemcpy(b.data(),ptr,2*b.size(),cudaMemcpyDeviceToHost));
        for (size_t i=0;i<b.size();++i) {
            float x=b[i],y=ref[i];
            if (!(std::abs(x-y)<=tol*(1+std::abs(y)))) {
                std::fprintf(stderr,"%s[%zu] got %.8g expected %.8g\n",name,i,x,y);
                throw std::runtime_error(name);
            }
        }
    }
};
static Host values(unsigned size,unsigned seed) {
    Host x(size);
    for (auto& v:x) {
        seed=1664525*seed+1013904223;
        v=float(int(seed>>24)-128)/128;
    }
    return x;
}
static void round_bf16(Host& x) { for (auto& v:x) v=float(B(v)); }

// Sparse weights give exact, independently computable FP32 dot products
// while exercising the real dense GEMM and both non-square projections.
static Host projection(Context ctx,Buffer& src,Buffer& dst,const Host& x,unsigned k,unsigned n,Activation act) {
    Host weights(k*n),bias=values(n,8),ref(x.size()/k*n);
    for (unsigned d=0;d<n;++d) {
        unsigned j=(d*113+31)%k;
        weights[d*k+j]=.5f;
        weights[d*k+(j+1)%k]=-.25f;
        for (unsigned r=0;r<x.size()/k;++r) {
            float y=.5f*x[r*k+j]-.25f*x[r*k+(j+1)%k];
            y=float(B(y))+bias[d];
            if (act==ExactGelu) y=.5f*y*(1+std::erf(y/std::sqrt(2.f)));
            ref[r*n+d]=y;
        }
    }
    Buffer w(weights.size()),b(n);
    w.upload(weights);
    b.upload(bias);
    struct Matrix {
        const uint8_t* raw;
        unsigned rows,cols;
        hdlab::fitq10::Sm80Weight matrix{};
    };
    struct Affine { Matrix weight,bias; };
    Affine layer{{reinterpret_cast<uint8_t*>(w.ptr),n,k},{reinterpret_cast<uint8_t*>(b.ptr),1,n}};
    if (!ctx.linear(layer,src.ptr,dst.ptr,x.size()/k,act)) throw std::runtime_error("linear");
    dst.compare("projection",ref);
    round_bf16(ref);
    return ref;
}
static void test(Grid g,unsigned sms) {
    const unsigned n=g.h*g.w;
    Context ctx{nullptr,sms,hdlab::fitq10::Mode::Strict,nullptr};
    Buffer a(n*3*width),b(n*3*width),pos(2304*width),gain(width),bias(width);
    Host pixels=values(n*patch,1),table=values(2304*width,2);
    a.upload(pixels);
    auto x=projection(ctx,a,b,pixels,patch,width,Identity);
    pos.upload(table);
    position<<<n,256>>>(b.ptr,pos.ptr,g);
    auto index=[&](unsigned y,unsigned u){return ((y/2)*(g.w/2)+u/2)*4+(y%2)*2+u%2;};
    for (unsigned y=0;y<g.h;++y) for (unsigned u=0;u<g.w;++u) {
        float row=47.f*y/(g.h-1),col=47.f*u/(g.w-1);
        for (unsigned d=0;d<width;++d) {
            float value=0;
            for (unsigned i=unsigned(row);i<=unsigned(row)+1 && i<48;++i)
                for (unsigned j=unsigned(col);j<=unsigned(col)+1 && j<48;++j)
                    value+=table[(48*i+j)*width+d]*(1-std::abs(row-i))*(1-std::abs(col-j));
            x[index(y,u)*width+d]+=value;
        }
    }
    b.compare("position",x);
    round_bf16(x);
    // Use identical BF16 input on both sides of each comparison.
    b.upload(x);
    auto scale=values(width,3),offset=values(width,4);
    gain.upload(scale);
    bias.upload(offset);
    norm<<<n,256>>>(a.ptr,b.ptr,gain.ptr,bias.ptr);
    for (unsigned r=0;r<n;++r) {
        float* row=x.data()+r*width;
        float mean=0,var=0;
        for (unsigned d=0;d<width;++d) mean+=row[d];
        mean/=width;
        for (unsigned d=0;d<width;++d) var+=(row[d]-mean)*(row[d]-mean);
        for (unsigned d=0;d<width;++d)
            row[d]=(row[d]-mean)/std::sqrt(var/width+1.e-6f)*scale[d]+offset[d];
    }
    a.compare("norm",x);
    round_bf16(x);
    a.upload(x);
    auto m=projection(ctx,a,b,x,merged,merged,ExactGelu);
    b.upload(m);
    projection(ctx,b,a,m,merged,output,Identity);
    auto mlp=values(n*intermediate,7),bias1=values(intermediate,9);
    Buffer bias2(intermediate),ff(mlp.size());
    bias2.upload(bias1);
    ff.upload(mlp);
    finish<<<(mlp.size()+255)/256,256>>>(ff.ptr,bias2.ptr,intermediate,mlp.size(),nullptr,TanhGelu);
    for (unsigned i=0;i<mlp.size();++i) {
        float t=mlp[i]+bias1[i%intermediate];
        mlp[i]=.5f*t*(1+std::tanh(std::sqrt(2.f/3.14159265359f)*(t+.044715f*t*t*t)));
    }
    ff.compare("tanh GELU",mlp);
    Host qkv=values(n*3*width,5);
    a.upload(qkv);
    rope<<<n,144>>>(a.ptr,g);
    for (unsigned y=0;y<g.h;++y) for (unsigned u=0;u<g.w;++u)
        for (unsigned h=0;h<32;++h) for (unsigned j=0;j<36;++j) {
            auto p=qkv.data()+index(y,u)*3*width+72*h+j;
            float t=(j<18?y:u)*std::pow(10000.f,-float(2*(j%18))/36.f);
            float left=p[0],right=p[36];
            p[0]=left*std::cos(t)-right*std::sin(t);
            p[36]=left*std::sin(t)+right*std::cos(t);
        }
    a.compare("rope",qkv);
    round_bf16(qkv);
    a.upload(qkv);
    attention<<<dim3(n,4),128>>>(b.ptr,a.ptr,n);
    Host ref(n*width),scores(n);
    for (unsigned r=0;r<n;++r) for (unsigned h=0;h<16;++h) {
        auto q=qkv.data()+r*3*width+h*72;
        for (unsigned i=0;i<n;++i) {
            auto k=qkv.data()+i*3*width+width+h*72;
            float dot=0;
            for (unsigned j=0;j<72;++j) dot+=q[j]*k[j];
            scores[i]=dot/std::sqrt(72.f);
        }
        float peak=*std::max_element(scores.begin(),scores.end()),sum=0;
        for (auto& s:scores) {s=std::exp(s-peak);sum+=s;}
        for (unsigned i=0;i<n;++i) for (unsigned j=0;j<72;++j)
            ref[r*width+h*72+j]+=scores[i]/sum*qkv[i*3*width+2*width+h*72+j];
    }
    b.compare("full attention",ref,.0025f);
}
int main() {
    int count=0,sms=0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    for (auto grid:{Grid{4,4},Grid{6,8},Grid{12,16}}) test(grid,sms);
}
