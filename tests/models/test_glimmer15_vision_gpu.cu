#include "models/muse_glimmer15/glimmer15_vision.cuh"
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include <fstream>
#include <cstdio>
#include <cmath>
using namespace hdlab;
using namespace hdlab::glimmer15::vision;
static std::vector<float> read_floats(const std::string& path,size_t n){
    std::ifstream f(path,std::ios::binary);
    std::vector<float> v(n);
    if(!f.read(reinterpret_cast<char*>(v.data()),n*4)||f.peek()!=EOF)throw std::runtime_error(path);
    return v;
}
// Replay the input rotation of layer 0's down projection independently.
// K=8960 has a short 768-element final RHT window and cannot use reg512.
static void check_down(cudaStream_t st, qlinear::Context ctx, const Layout& layout, uint8_t* arena) {
    const auto& g=layout.groups[1];
    const auto& p=g.params.at(14);
    qlinear::Weight w{};
    w.kind=qlinear::QuantKind::Fitq10;
    w.fitq.w=p.plan;
    w.fitq.w.data=arena+g.start+p.offset;
    constexpr unsigned k=8960;
    if(w.K()!=k || w.N()!=1536 || p.plan.rot_in!=256 || p.plan.rot_out!=1)
        throw std::runtime_error("unexpected down geometry");
    std::vector<uint8_t> signs(k/8);
    check(cudaMemcpy(signs.data(),w.fitq.w.data+p.plan.in_offset(),signs.size(),cudaMemcpyDeviceToHost));
    auto host=p.plan;
    std::vector<uint8_t> packed(host.bytes());
    check(cudaMemcpy(packed.data(),w.fitq.w.data,packed.size(),cudaMemcpyDeviceToHost));
    host.data=packed.data();
    B *src,*dst;
    check(cudaMalloc(&src,tile*k*sizeof(B)));
    check(cudaMalloc(&dst,tile*D*sizeof(B)));
    std::vector<B> input(tile*k);
    for(unsigned i=0;i<input.size();++i)input[i]=B(float(int((i*73u+5u)%251u)-125));
    check(cudaMemcpyAsync(src,input.data(),input.size()*2,cudaMemcpyHostToDevice,st));
    for(unsigned m:{8u,unsigned(tile)}) {
        if(!ctx.linear(st,w,src,m,dst))throw std::runtime_error("K=8960 dispatch");
        // layout_workspace puts signed activation bytes first, then maxima and sums.
        std::vector<int8_t> got(k);
        std::vector<B> y(D);
        check(cudaMemcpyAsync(y.data(),dst+(m-1)*D,D*2,cudaMemcpyDeviceToHost,st));
        check(cudaMemcpyAsync(got.data(),static_cast<int8_t*>(ctx.fitq_ws)+(m-1)*k,
                              k,cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        std::vector<float> x(k);
        for(unsigned i=0;i<k;++i)
            x[i]=fitq10::sm80::fneg_if(float(input[(m-1)*k+i]),signs.data(),i);
        for(unsigned d=1;d<256;d*=2)for(unsigned i=0;i<k;++i)if(!(i&d)){
            float a=x[i],b=x[i+d];x[i]=a+b;x[i+d]=a-b;
        }
        float peak=0;
        for(float v:x)peak=std::max(peak,std::abs(v));
        for(unsigned i=0;i<k;++i)if(got[i]!=fitq10::sm80::quantize_rne(x[i],peak))
            throw std::runtime_error("K=8960 activation mismatch");
        int sum=0;
        for(int q:got)sum+=q;
        for(unsigned r=0;r<D;++r){
            int acc=fitq10::host_dot(host,got.data(),r,m,fitq10::Mode::Strict);
            B expected=fitq10::sm80::epi_fitq_rne(acc,sum,peak,host,r);
            if(float(y[r])!=float(expected))throw std::runtime_error("K=8960 projection mismatch");
        }
    }
    check(cudaFree(src));check(cudaFree(dst));
}
int main(int argc,char** argv) try {
    auto c=Layout::open(argc>1?argv[1]:"/srv/hot/models/fitq-glimmer15/vision_t4/vision_t4.fitq",false);
    std::string root=argc>2?argv[2]:"/srv/hot/workspaces/hdlab-lightning-phase3-handoff/vision_oracle";
    if(fitq10::init_sm80()!=DispatchStatus::Ok)throw std::runtime_error("FITQ init");
    cudaStream_t st;check(cudaStreamCreate(&st));
    qlinear::Context ctx{};
    int sms;check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    ctx.sms=sms;ctx.fitq_in_elems=tile*8960;ctx.fitq_ws_bytes=64<<20;
    check(cudaMalloc(&ctx.fitq_in,ctx.fitq_in_elems*4));check(cudaMalloc(&ctx.fitq_ws,ctx.fitq_ws_bytes));
    std::vector<B> reference[2];
    for(bool stream:{false,true}){
        GlimmerVisionTower tower(c,fitq10::Mode::Fast);
        tower.streaming=stream;
        uint8_t *w=nullptr,*work;
        if(stream && (tower.weight_bytes() || tower.scratch_bytes() >= (130ull<<20)))
            throw std::runtime_error("streaming arena budget");
        if(!stream)check(cudaMalloc(&w,tower.weight_bytes()));
        check(cudaMalloc(&work,tower.scratch_bytes()));
        tower.init(c,w,work,1024,0);
        if(!stream)check_down(st,ctx,Layout(c,fitq10::Mode::Fast),w);
        for(int i=0;i<2;i++){
            Grid grid=i?Grid{24,32}:Grid{16,16};
            auto name=root+(i?"/rect448x336":"/sq224");
            int n=grid.h*grid.w,rows=n/4;
            auto pv=read_floats(name+"_pv.f32",n*1176);
            auto oracle=read_floats(name+"_proj.f32",rows*out_dim);
            std::vector<B> input(pv.begin(),pv.end()),got(oracle.size());
            B *output,*hidden,*text;
            size_t bytes=got.size()*2,all=bytes+4*out_dim;
            check(cudaMalloc(&output,bytes));check(cudaMalloc(&hidden,all));check(cudaMalloc(&text,all));
            tower.encode(st,ctx,input.data(),grid,output);
            check(cudaMemcpyAsync(got.data(),output,bytes,cudaMemcpyDeviceToHost,st));
            check(cudaStreamSynchronize(st));
            // The fixtures end at vision_projection. HF normalizes each row
            // independently before exposing pooler_output, including L49 spikes.
            for(int r=0;r<rows;++r){
                double ref_sq=0,got_sq=0;
                for(int j=r*out_dim;j<(r+1)*out_dim;++j){
                    double x=oracle[j],y=float(got[j]);
                    ref_sq+=x*x;
                    got_sq+=y*y;
                }
                double rms=std::sqrt(got_sq/out_dim);
                if(!(rms>=.995 && rms<=1.005))
                    throw std::runtime_error(name+" invalid RMS at row "+std::to_string(r));
                double scale=1./std::sqrt(ref_sq/out_dim+1.e-5);
                for(int j=r*out_dim;j<(r+1)*out_dim;++j)oracle[j]*=scale;
            }
            double a=0,b=0,d=0;
            for(size_t j=0;j<got.size();j++){
                double x=float(got[j]),y=oracle[j];
                a+=x*x;b+=y*y;d+=x*y;
            }
            double cos=d/std::sqrt(a*b);
            std::printf("%s streaming=%d cosine=%.9f\n",name.c_str(),stream,cos);
            if(!(cos>=.90))throw std::runtime_error("pooler_output parity");
            if(stream&&std::memcmp(reference[i].data(),got.data(),bytes))throw std::runtime_error("storage mismatch");
            reference[i]=got;
            std::vector<B> before(all/2,B(.25f)),after(all/2);
            check(cudaMemcpyAsync(text,before.data(),all,cudaMemcpyHostToDevice,st));
            glimmer15::rmsnorm_weightless_kernel<<<rows+2,256,0,st>>>(hidden,text,rows+2,out_dim,1e-5f);
            check(cudaMemcpyAsync(before.data(),hidden,all,cudaMemcpyDeviceToHost,st));
            scatter(st,hidden,1,output,0,rows);
            check(cudaMemcpyAsync(after.data(),hidden,all,cudaMemcpyDeviceToHost,st));
            check(cudaStreamSynchronize(st));
            std::memcpy(before.data()+out_dim,got.data(),bytes);
            if(std::memcmp(before.data(),after.data(),all))throw std::runtime_error("embedding injection");
            cudaFree(output);cudaFree(text);cudaFree(hidden);
        }
        cudaFree(w);cudaFree(work);
    }
    cudaFree(ctx.fitq_in);cudaFree(ctx.fitq_ws);cudaStreamDestroy(st);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
