#include "../serving_tolerance.hpp"
#if HDLAB_FAST_FMAD
#include "quant/common/epilogues.hpp"
#endif
#include "models/qwen38_fn/qwen38_sm80.cuh"
#include "core/router_topk.cuh"
#ifndef HDLAB_QWEN38_TEST_GDN32
#include "models/qwen38_fn/qwen38_live.hpp"
#include "quant/fitq10/fitq10_prefill_imma64.cuh"
#ifdef PROD_PARITY_GRAPH_TEST
#include "models/qwen38_fn/qwen38_dspark.cuh"
#endif
#include "capabilities/drafter/drafter_suite.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>
#include <dlfcn.h>

#ifdef HDLAB_QWEN38_PROD_PARITY
namespace hdlab::qwen38 {
bool test_projection(Tensor,const float*,float*,unsigned,Workspace,bool,bool);
}
#endif

#if HDLAB_FAST_FMAD && !defined(PROD_PARITY_GRAPH_TEST)
namespace hdlab::qwen38 {
cudaError_t test_gdn_wy_prep(DeviceGdn,bool,bool);
cudaError_t test_gdn_recur64(DeviceGdn,bool,bool);
}
#endif

using namespace hdlab;
using namespace hdlab::qwen38;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr,"%s:%d: %s failed\n",__FILE__,__LINE__,#expr); \
    std::exit(1); } } while (false)

#ifdef HDLAB_QWEN38_PROD_PARITY
namespace hdlab::qwen38 {
#ifndef HDLAB_QWEN38_TEST_GDN32
bool test_tc64(Tensor,const float*,float*,unsigned);
bool test_count_experts(const Route*,unsigned,unsigned*,float*);
cudaError_t test_forward_route(const float*,Route*);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
bool test_score_r32(const BatchRow*,const float*,float*,float*,unsigned,unsigned,bool);
bool test_select_512(const BatchRow*,const float*,Selection*,Selection*,unsigned,unsigned,unsigned);
#endif
bool test_select(const BatchRow*,const float*,Selection*,unsigned);
bool test_up_decode(unsigned,Tensor,const float*,const float*,float*,bool);
bool test_split_batch(unsigned,Tensor,const float*,float*);
bool test_up_prefill(unsigned,Tensor,float*,float*,float*,float*,bool);
bool test_ple_prefill(unsigned,BatchRow*,float*,Tensor,float*,float*,bool,bool = false);
bool test_decode_resources();
bool test_group_routes(const Route*,unsigned,void*,const fitq10::ExpertDesc*,bool,
                       unsigned* = nullptr,cudaStream_t = nullptr);
bool test_rs_projection(const Route*,unsigned,void*,const fitq10::ExpertDesc*,fitq10::sm80::RhtRows,
                        float*,bool,bool,bool,bool);
bool test_store_kv_tiny(BatchRow*,const float*,const float*,bool);
bool test_hc_down_finish16(const float*,float*,float*,unsigned,unsigned);
#if HDLAB_FAST_FMAD
bool test_gdn_rht128(unsigned,float*,float*,const float*,Tensor,fitq10::Sm80Weight,fitq10::sm80::RhtRows,bool);
bool test_gdn_rht_pair(unsigned,const float*,const float*,Tensor,fitq10::Sm80Weight,
                       fitq10::sm80::RhtRows,fitq10::sm80::RhtRows,bool);
bool test_conv_bf16_pair(unsigned,BatchRow*,float*,Tensor,float*,float*);
bool test_gdn_compact_rht(unsigned,const float*,const float*,Tensor,fitq10::Sm80Weight,fitq10::sm80::RhtRows);
bool test_hyper_io(unsigned,BatchRow*,const uint8_t*,const uint16_t*,float*,float*,float*,
                   Tensor,float*,uint16_t*,bool);
#ifndef HDLAB_QWEN38_SCALED_TEST
bool test_router_redux(const float*,Route*,Route*,unsigned);
bool test_mid_projection(unsigned,float*,float*,const fitq10::ExpertDesc*,const Route*,Workspace,Workspace,bool);
bool test_rht_1warp(MatrixView,const fitq10::ExpertDesc*,const Route*,
                    fitq10::sm80::RhtRows,fitq10::sm80::RhtRows);
bool test_hc_down_n1(const uint16_t*,const uint16_t*,const float*,const uint16_t*,float*,float*,float*,bool);
bool test_hc_down_n32(cudaStream_t st,unsigned n,float* hyper,float* gates,float* block,
                      const uint16_t* moe,const Route* routes,Tensor gain,float* norm,
                      const uint16_t* weights,const uint16_t* up,const uint16_t* router,
                      float* part,float* low,float* inject,float* x,uint16_t* packed,unsigned splits);
bool test_hc_prefill_320(unsigned,uint16_t*,float*,float*,float*,const uint16_t*,const Route*,
                         Tensor,const uint16_t*,uint16_t*,bool,bool,bool);
#endif
bool test_combine_inject(unsigned,const uint16_t*,const Route*,float*,float*,float*,float*,float*,
                         Tensor,const uint8_t*,float*,bool,bool,cudaStream_t);
bool test_decode_bf16(cudaStream_t,const Layer&,unsigned,const float*,float*,float*,float*,float*);
bool test_hc_mix_pack(unsigned,const uint16_t*,const uint16_t*,const uint16_t*,float*,uint16_t*,
                      float*,const fitq10::ExpertDesc*,fitq10::sm80::RhtRows,bool);
#endif
bool test_hc_packed(unsigned,float*,float*,float*,float*,float*,Tensor,const uint8_t*,
                    float*,const uint16_t*,float*,bool);
bool test_hc_down_i8(unsigned,const int8_t*,const int8_t*,int*);
bool test_bf16_scratch(const ArenaConfigC&,const Descriptor&);
bool test_attn_mix(unsigned,const uint16_t*,const uint16_t*,float*,float*,uint16_t*);
bool test_attn_bf16(unsigned,Tensor,Tensor,const Tensor*,const float*,const uint16_t*,float*,float*,
                  float*,float*,float*,float*,float*,Workspace);
#if HDLAB_FAST_FMAD
bool test_mup_reference(unsigned,Tensor,const uint16_t*,float*,float*,float*);
bool test_mup(unsigned,Tensor,float*,float*,uint16_t*,const uint16_t*,float*,bool);
#endif
bool test_hc_bf16(unsigned,Tensor,Tensor,const float*,float*,float*,float*,float*);
bool test_hc_down(Tensor,const float*,float*,float*,unsigned,Workspace);
bool test_routed_decode32(float*,float*,const fitq10::ExpertDesc*,const Route*,Workspace,Workspace,bool);
#if HDLAB_FAST_FMAD
cudaError_t test_qreg4w(const BatchRow*,unsigned,const Selection*,const float*,float*,const float*,bool);
#if defined(HDLAB_QWEN38_PROD_PARITY) && !defined(HDLAB_QWEN38_SCALED_TEST)
cudaError_t test_qreg4w_occ4(const BatchRow*,unsigned,const Selection*,const float*,float*,const float*,bool,float*);
#endif
bool test_qsa_norm_rope(unsigned,BatchRow*,float*,float*,float*,float*,float*,Tensor,Tensor,Tensor,bool,bool);
#endif
bool test_gdn_rht(unsigned,const float*,const float*,Tensor,fitq10::Sm80Weight,fitq10::sm80::RhtRows,bool);
bool test_conv_norm(unsigned,BatchRow*,float*,float*,float*,Tensor,Tensor,Tensor,float*);
#if HDLAB_FAST_FMAD
bool test_conv_norm_bf16(unsigned,BatchRow*,float*,float*,float*,Tensor,Tensor,Tensor,float*);
#endif
bool test_post_moe(unsigned,const float*,const Route*,float*,float*,float*,float*,float*,float*,Tensor,bool,bool = false);
bool test_shared_gate_up_swiglu(Tensor,Tensor,Tensor,const float*,float*,float*,unsigned,Workspace);
#endif
cudaError_t test_q16(const BatchRow*,unsigned,const Selection*,const float*,float*,const float*,RhtKvPolicy);
}
#endif

namespace {
void gpu(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr,"CUDA failure: %s\n",cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* p{};
    size_t size;
    explicit Buffer(size_t n) : size(n) {
        gpu(cudaMallocManaged(&p,n*sizeof(T)));
        std::fill_n(p,n,T{});
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { gpu(cudaFree(p)); }
    T& operator[](size_t i) { return p[i]; }
};

float sample() {
    static std::mt19937 rng(0x3810);
    return std::uniform_real_distribution<float>(-1.f,1.f)(rng);
}

void randomize(float* dst,size_t n,float scale = 1.f) {
    for (size_t i = 0; i < n; ++i) dst[i] = scale*sample();
}

struct Error {
    double max_abs_err{}, max_rel_err{}, cosine_sim{};
    Error(const float* ref,const float* got,size_t n) {
        double rr = 0, gg = 0, rg = 0, peak = 0;
        for (size_t i = 0; i < n; ++i) {
            const double r = ref[i], g = got[i];
            CHECK(std::isfinite(r) && std::isfinite(g));
            peak = std::max(peak,std::abs(r));
            max_abs_err = std::max(max_abs_err,std::abs(r-g));
            rr += r*r;
            gg += g*g;
            rg += r*g;
        }
        CHECK(peak > 0 && gg > 0);
        // Relative infinity norm avoids singular ratios at zero crossings.
        max_rel_err = max_abs_err/peak;
        cosine_sim = rg/std::sqrt(rr*gg);
        std::printf(" max_abs_err=%.8g max_rel_err=%.8g cosine_sim=%.9f\n",
                    max_abs_err,max_rel_err,cosine_sim);
    }
};

#ifndef PROD_PARITY_GRAPH_TEST
static_assert(state_dim == 128 && key_heads == 16 && q_heads == 24 && kv_heads == 2);
static_assert(hidden == 2560 && experts == 512 && top_k == 10);

__global__ void gated_reference(float* y,const float* z,const float* gain,unsigned cols) {
    __shared__ float partial[4];
    const unsigned i = blockIdx.x*128+threadIdx.x;
    const float x = y[i];
    const float inv = 1.f/sqrtf(block_reduce(x*x,partial)/128+1.e-6f);
    y[i] = x*inv*gain[i%cols]*sigmoid(z[i]);
}

// Independent scalar recurrence over the packed, token-major Q/K/V fixture.
void cpu_gdn(const DeviceGdn& b, float* state, float* output) {
    using serving_test::product;
    for (unsigned t = 0; t < b.tokens; ++t)
        for (unsigned h = 0; h < gdn_heads; ++h) {
            const unsigned key = t*channels + h/(gdn_heads/key_heads)*state_dim;
            const unsigned gate = t*gdn_heads+h;
            for (unsigned c = 0; c < state_dim; ++c) {
                float* s = state + (h*state_dim+c)*state_dim;
                float prediction = 0, y = 0;
                for (unsigned j = 0; j < state_dim; ++j) {
                    s[j] *= b.decay[gate];
                    prediction += product(b.k[key+j],s[j]);
                }
                const float delta = product(b.beta[gate],b.v[t*channels+h*state_dim+c]-prediction);
                for (unsigned j = 0; j < state_dim; ++j) {
                    s[j] += product(delta,b.k[key+j]);
                    y += product(b.q[key+j],s[j]);
                }
                output[gate*state_dim+c] = y;
            }
        }
}

#if HDLAB_FAST_FMAD
void gdn_v64_parity(DeviceGdn,const float*);
#endif

void gdn_parity() {
    constexpr unsigned dim = state_dim, span = key_heads*dim;
    for (unsigned n : {1u,7u,32u,64u,79u,96u,512u}) {
        Buffer<float> qkv(n*channels), decay(n*gdn_heads), beta(n*gdn_heads);
        Buffer<float> state(recurrent_bytes/4), fast_state(state.size);
        Buffer<float> out(n*gdn_heads*dim), fast_out(out.size), replayed(out.size);
        Buffer<float> initial(state.size);
        Buffer<BatchRow> meta(1);
        Buffer<uint8_t> work(32*mib);
        randomize(state.p,state.size,.001f);
        // Give both WY storage formats and the scalar oracle the same input.
        const bool test_bf16 = serving_test::enabled() && n >= 64;
        if (test_bf16)
            for (size_t i = 0; i < state.size; ++i)
                state[i] = quant::from_bf16(quant::to_bf16(state[i]));
        std::copy_n(state.p,state.size,fast_state.p);
        std::copy_n(state.p,state.size,initial.p);
        for (unsigned t = 0; t < n; ++t) {
            float* row = qkv.p+t*channels;
            for (unsigned j = 0; j < 2*span; j += dim) {
                randomize(row+j,dim);
                float ss = 0;
                for (unsigned k = 0; k < dim; ++k) ss += row[j+k]*row[j+k];
                const float inv = 1.f/std::sqrt(ss);
                for (unsigned k = 0; k < dim; ++k) row[j+k] *= inv;
            }
            randomize(row+2*span,gdn_heads*dim,.1f);
        }
        for (unsigned i = 0; i < n*gdn_heads; ++i) {
            const float a = .15f+.08f*sample();
            decay[i] = expf(-a*log1pf(expf(sample())));
            beta[i] = .275f+.22f*sample();
        }
        meta[0].count = n;
        meta[0].state = reinterpret_cast<uint8_t*>(state.p);
        DeviceGdn b{nullptr,out.p,qkv.p,qkv.p+span,qkv.p+2*span,decay.p,beta.p,n};
        b.batch = meta.p;
        b.work = work.p;
        b.work_bytes = work.size;
        gpu(launch_gdn(b,nullptr));
        gpu(cudaDeviceSynchronize());
        CHECK(std::all_of(work.p,work.p+work.size,[](uint8_t x){ return !x; }));
        meta[0].state = reinterpret_cast<uint8_t*>(fast_state.p);
        b.out = fast_out.p;
        b.fast = true;
        gpu(launch_gdn(b,nullptr));
        gpu(cudaDeviceSynchronize());
        CHECK(std::any_of(work.p,work.p+work.size,[](uint8_t x){ return x; }) == (n >= 64));
#if HDLAB_FAST_FMAD
        if (n >= 64) gdn_v64_parity(b,initial.p);
#endif
        if (serving_test::enabled()) {
            std::copy_n(initial.p,state.size,state.p);
            cpu_gdn(b,state.p,replayed.p);
            std::printf("GDN heads=%u tokens=%u\n",gdn_heads,n);
            const bool output_ok = serving_test::compare("cpu_fp32 vs fast output",replayed.p,fast_out.p,out.size);
            const bool state_ok = serving_test::compare("cpu_fp32 vs fast state",state.p,fast_state.p,state.size);
            CHECK(output_ok && state_ok);
            if (test_bf16) {
                Buffer<uint16_t> compact(state.size);
                for (size_t i = 0; i < state.size; ++i) compact[i] = quant::to_bf16(initial[i]);
                meta[0].state = reinterpret_cast<uint8_t*>(compact.p);
                b.bf16_state = true;
                std::fill_n(work.p,work.size,0);
                std::fill_n(fast_out.p,out.size,NAN);
                gpu(launch_gdn(b,nullptr));
                gpu(cudaDeviceSynchronize());
                CHECK(std::any_of(work.p,work.p+work.size,[](uint8_t x){ return x; }));
                for (size_t i = 0; i < state.size; ++i) fast_state[i] = quant::from_bf16(compact[i]);
                CHECK(serving_test::compare("cpu_fp32 vs fast BF16 output",replayed.p,fast_out.p,out.size));
                CHECK(serving_test::compare("cpu_fp32 vs fast BF16 state",state.p,fast_state.p,state.size));
            }
            continue;
        }
        std::printf("GDN heads=%u tokens=%u output",gdn_heads,n);
        const Error y(out.p,fast_out.p,out.size);
        std::printf("GDN heads=%u tokens=%u state",gdn_heads,n);
        const Error s(state.p,fast_state.p,state.size);
        CHECK(y.cosine_sim > .9999 && y.max_rel_err < .02);
        CHECK(s.cosine_sim > .9999 && s.max_rel_err < .02);

        // Capture only the ungated scan (one node) or WY prep and recurrence (two).
        meta[0].state = reinterpret_cast<uint8_t*>(initial.p);
        b.out = replayed.p;
        if (n == 1 || n == 79) {
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            gpu(launch_gdn(b,stream));
            gpu(cudaStreamEndCapture(stream,&graph));
            size_t nodes = 0;
            gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
            CHECK(nodes == (n == 1 ? 1u : 2u));
            gpu(cudaGraphInstantiate(&exec,graph,0));
            gpu(cudaGraphLaunch(exec,stream));
            gpu(cudaStreamSynchronize(stream));
            gpu(cudaGraphExecDestroy(exec));
            gpu(cudaGraphDestroy(graph));
            gpu(cudaStreamDestroy(stream));
        } else gpu(launch_gdn(b,nullptr));
        gpu(cudaDeviceSynchronize());
        CHECK(!std::memcmp(fast_out.p,replayed.p,out.size*sizeof(float)));
        CHECK(!std::memcmp(initial.p,fast_state.p,state.size*sizeof(float)));
        if (n == 7) {
            // Verification reads the same initial state twice and writes only shadow.
            const unsigned cols = gdn_heads*dim;
            Buffer<float> z(out.size), gain(cols);
            randomize(z.p,z.size,4.f);
            randomize(gain.p,gain.size);
            b.verify_kind = VerifyKind::Chain;
            b.out = out.p;
            meta[0].shadow = reinterpret_cast<uint8_t*>(state.p);
            gpu(launch_gdn(b,nullptr));
            gated_reference<<<n*gdn_heads,128>>>(out.p,z.p,gain.p,cols);
            gpu(cudaDeviceSynchronize());
            meta[0].shadow = reinterpret_cast<uint8_t*>(fast_state.p);
            b.gate_z = z.p;
            b.gated_norm = {reinterpret_cast<uint8_t*>(gain.p),Dtype::F32,cols};
            b.out = replayed.p;
            gpu(launch_gdn(b,nullptr));
            gpu(cudaDeviceSynchronize());
            CHECK(Error(out.p,replayed.p,out.size).max_abs_err < 1.e-5);
            CHECK(!std::memcmp(state.p,fast_state.p,state.size*sizeof(float)));
        }
    }
}

#ifndef HDLAB_QWEN38_TEST_GDN32
Tensor vector_weight(Buffer<float>& weight) {
    randomize(weight.p,weight.size,.25f);
    return {{},reinterpret_cast<uint8_t*>(weight.p),Dtype::F32,1,unsigned(weight.size)};
}

void hc_down_i8_tc_parity() {
    constexpr unsigned M = 4096, N = 320, K = 10240;
    Buffer<int8_t> w(N*K), x(M*K);
    Buffer<int> out(M*(N+1)+1);
    std::mt19937 rng(0x3818);
    for (auto* b : {&w,&x})
        for (size_t i=0;i<b->size;++i) (*b)[i] = int(rng()&255)-128;
    std::fill_n(w.p,K,-128);
    std::fill_n(x.p,K,-128);

    // All cases use prefixes of the same matrix. Compute each CPU dot once.
    std::vector<int> ref(M*N);
    for (unsigned i=0;i<M;++i)
        for (unsigned j=0;j<N;++j) {
            int sum = 0;
            for (unsigned k=0;k<K;++k) sum += int(x[i*K+k])*int(w[j*K+k]);
            ref[i*N+j] = sum;
        }
    for (unsigned n : {64u,65u,128u,129u,256u,300u,1024u,3752u,M}) {
        std::printf("HC INT8 down n=%u\n",n);
        // Match the live router prefix, including its odd alignment.
        constexpr int guard = 0x55555555;
        std::fill_n(out.p,out.size,guard);
        CHECK(test_hc_down_i8(n,w.p,x.p,out.p+n));
        gpu(cudaDeviceSynchronize());
        CHECK(std::equal(ref.begin(),ref.begin()+n*N,out.p+n));
        for (unsigned i=0;i<n;++i) CHECK(out[i] == guard);
        for (size_t i=n*(N+1);i<out.size;++i) CHECK(out[i] == guard);
    }
}

void prefill_tile_parity() {
    constexpr unsigned n = 79, width = 4*hidden, rank = 320;
    Buffer<uint16_t> weights(width*rank);
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*sample());
    Tensor up{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,width,rank};
    Buffer<float> low(n*rank), norm(n*width), mix(norm.size), ref(norm.size), got(norm.size);
    randomize(low.p,low.size);
    randomize(norm.p,norm.size);
    if (serving_test::enabled()) {
        CHECK(test_up_prefill(n,up,low.p,norm.p,mix.p,got.p,true));
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < low.size; ++i)
            low[i] = quant::from_bf16(quant::to_bf16(low[i]));
        for (unsigned t = 0; t < n; ++t)
            for (unsigned c = 0; c < hidden; ++c) {
                float sum = 0;
                for (unsigned h = 0; h < 4; ++h) {
                    const unsigned row = h*hidden+c;
                    float dot = 0;
                    for (unsigned j = 0; j < rank; ++j)
                        dot += serving_test::product(low[t*rank+j],quant::from_bf16(weights[row*rank+j]));
                    sum += norm[t*width+row]/(1.f+std::exp(-dot));
                }
                ref[t*hidden+c] = .25f*sum;
            }
        CHECK(serving_test::compare("cpu_fp32 vs hc_up_mix_prefill",ref.p,got.p,n*hidden));

        // Reinterpret the same random weights as [rank,width] for down.
        Tensor down{{},up.raw,Dtype::Bf16,rank,width};
        Buffer<float> normalized(norm.size), expected(low.size);
        CHECK(test_hc_bf16(n,down,up,norm.p,low.p,got.p,normalized.p,mix.p));
        auto bf16 = [](float x) { return quant::from_bf16(quant::to_bf16(x)); };
        for (unsigned t = 0; t < n; ++t) {
            for (unsigned j = 0; j < rank; ++j) {
                float dot = 0;
                for (unsigned k = 0; k < width; ++k)
                    dot += serving_test::product(bf16(norm[t*width+k]),quant::from_bf16(weights[j*width+k]));
                expected[t*rank+j] = .25f*dot/(1.f+std::exp(-.25f*dot));
            }
            for (unsigned c = 0; c < hidden; ++c) {
                float sum = 0;
                for (unsigned h = 0; h < 4; ++h) {
                    const unsigned row = h*hidden+c;
                    float dot = 0;
                    for (unsigned j = 0; j < rank; ++j)
                        dot += serving_test::product(bf16(expected[t*rank+j]),quant::from_bf16(weights[row*rank+j]));
                    sum += bf16(norm[t*width+row])/(1.f+std::exp(-bf16(dot)));
                }
                ref[t*hidden+c] = .25f*sum;
            }
        }
        CHECK(serving_test::compare("cpu_fp32 vs hc_down_bf16_activate",expected.p,low.p,low.size));
        CHECK(serving_test::compare("cpu_fp32 vs hc_up_bf16_mix",ref.p,got.p,n*hidden));
        return;
    }
    for (unsigned count : {16u,17u,24u,31u,32u}) {
        CHECK(test_up_decode(count,up,low.p,norm.p,ref.p,true));
        CHECK(test_up_decode(count,up,low.p,norm.p,got.p,false));
        gpu(cudaDeviceSynchronize());
        CHECK(!std::memcmp(ref.p,got.p,count*hidden*sizeof(float)));
    }
    for (bool fused : {false,true})
        CHECK(test_up_prefill(n,up,low.p,norm.p,mix.p,fused ? got.p : ref.p,fused));
    gpu(cudaDeviceSynchronize());
    CHECK(!std::memcmp(ref.p,got.p,n*hidden*sizeof(float)));

    Buffer<BatchRow> meta(n);
    Buffer<float> history(9*width), tiled_history(history.size), conv(4*width);
    const Tensor w = vector_weight(conv);
    randomize(mix.p,mix.size);
    meta[0].count = n;
    for (unsigned pos : {0u,5u,4096u}) {
        randomize(history.p,history.size);
        randomize(ref.p,ref.size);
        std::copy_n(history.p,history.size,tiled_history.p);
        std::copy_n(ref.p,ref.size,got.p);
        for (unsigned r = 0; r < n; ++r) meta[r].pos = pos+r;
        for (bool tiled : {false,true}) {
            meta[0].state = reinterpret_cast<uint8_t*>(tiled ? tiled_history.p : history.p);
            CHECK(test_ple_prefill(n,meta.p,tiled ? got.p : ref.p,w,mix.p,norm.p,tiled));
            gpu(cudaDeviceSynchronize());
        }
        CHECK(!std::memcmp(ref.p,got.p,ref.size*sizeof(float)));
        CHECK(!std::memcmp(history.p,tiled_history.p,history.size*sizeof(float)));
    }
}

#if HDLAB_FAST_FMAD
void packed_projection_parity(const QsaPage*);
void sparse_pv_parity() {
    constexpr unsigned length = 16384, width = q_heads*head_dim, dense = index_top_k*pool_ratio, n = 129;
    Buffer<QsaPage> pages(length/page_tokens);
    Buffer<uint8_t*> map(pages.size);
    Buffer<BatchRow> rows(n);
    Buffer<Selection> selected(n*index_top_k);
    Buffer<float> q(n*width), gate(q.size), ref(q.size), got(q.size);
    std::mt19937 rng(61);
    auto draw = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    RawKeys ring{};
    for (unsigned i = 0; i < pages.size; ++i) map[i] = reinterpret_cast<uint8_t*>(pages.p+i);
    for (unsigned i = 0; i < length; ++i) {
        float k[kv_heads*head_dim], v[kv_heads*head_dim], index[index_dim]{};
        for (auto& f : k) f = draw();
        for (auto& f : v) f = draw();
        CHECK(append_qsa(pages[i/page_tokens],ring,i,k,v,index));
    }
    for (unsigned i = 0; i < q.size; ++i) gate[i] = draw();
#if defined(HDLAB_QWEN38_PROD_PARITY) && !defined(HDLAB_QWEN38_SCALED_TEST)
    packed_projection_parity(pages.p);
    constexpr unsigned counts[] = {1,3,63,64,65,127,255,1024,2048,2051,2052,4099};
    constexpr unsigned cases = sizeof(counts)/sizeof(counts[0]);
    Buffer<float> occ4(cases*width), optimized(cases*width);
    for (unsigned r = 0; r < cases; ++r) {
        const unsigned pools = counts[r]/pool_ratio;
        if (pools > index_top_k)
            for (unsigned j = 0; j < index_top_k; ++j)
                selected[r*index_top_k+j].group = (j+1)*pools/index_top_k-1;
    }
    for (unsigned i = 0; i < cases*width; ++i) q[i] = gate[cases*width+i];
    float sink[kv_heads];
    for (unsigned kv = 0; kv < kv_heads; ++kv) sink[kv] = pages[0].v[kv].scale[0];
    enum class Path { Direct, Shadow, Branch };
    for (Path path : {Path::Direct,Path::Shadow,Path::Branch}) {
        for (unsigned r = 0; r < cases; ++r) {
            auto& row = rows[r];
            row.pages = map.p;
            row.pos = counts[r]-1;
            if (path == Path::Shadow) row.shadow = map[1];
            if (path == Path::Branch) {
                row.branches = map[1];
                row.cut = row.pos > 2 ? row.pos-2 : 0;
                row.parents = 0x321; // Redirect the final tokens to distinct branch pools.
            }
        }
        for (bool stress : {false,true}) {
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                pages[0].v[kv].scale[0] = sink[kv]*(stress ? 20.f : 1.f);
            for (bool rot : {false,true}) for (bool gated : {false,true}) {
                RhtKvPolicy policy{};
                policy.v_rot_enabled = rot;
                const float* g = gated ? gate.p : nullptr;
                std::fill_n(got.p,cases*width,NAN);
                gpu(launch_attention(rows.p,cases,0,selected.p,q.p,ref.p,g,policy,nullptr,false));
                std::fill_n(occ4.p,occ4.size,NAN);
                gpu(test_qreg4w_occ4(rows.p,cases,selected.p,q.p,occ4.p,g,rot,optimized.p));
                gpu(test_qreg4w(rows.p,cases,selected.p,q.p,got.p,g,rot));
                gpu(cudaDeviceSynchronize());
                CHECK(std::memcmp(occ4.p,optimized.p,occ4.size*sizeof(float)) == 0);
                for (unsigned r = 0; r < cases; ++r) {
                    const unsigned offset = r*width;
                    for (unsigned i = 0; i < width; ++i) {
                        CHECK(std::isfinite(got[offset+i]));
                        CHECK(std::isfinite(occ4[offset+i]));
                    }
                    CHECK(Error(got.p+offset,occ4.p+offset,width).cosine_sim >= .99999);
                    CHECK(Error(ref.p+offset,got.p+offset,width).cosine_sim >= .9999);
                }
            }
        }
        std::fill_n(rows.p,cases,BatchRow{});
    }
    for (unsigned kv = 0; kv < kv_heads; ++kv) pages[0].v[kv].scale[0] = sink[kv];
#endif
    for (unsigned r = 0; r < n; ++r) {
        rows[r].pages = map.p;
        rows[r].pos = length-n+r;
        // Uneven page reuse, sorted selections and tails of zero to three tokens.
        for (unsigned i = 0; i < index_top_k; ++i)
            selected[r*index_top_k+i].group = 7*i+(r+i)%7;
    }
    for (unsigned scenario = 0; scenario < 3; ++scenario) {
        for (unsigned i = 0; i < q.size; ++i)
            q[i] = scenario == 0 ? 0.f : (scenario == 1 ? 14.f : 2.f)*draw();
        if (scenario == 2)
            for (unsigned i = 0; i < length; ++i)
                for (auto& v : pages[i/page_tokens].v)
                    v.scale[i%page_tokens] *= std::ldexp(1.f,int(i%13)-6);
        gpu(launch_attention(rows.p,n,0,selected.p,q.p,ref.p,gate.p,{},nullptr,false));
        gpu(launch_attention(rows.p,n,0,selected.p,q.p,got.p,gate.p,{},nullptr,
                             nullptr,0,true,false,index_top_k));
        gpu(cudaDeviceSynchronize());
        std::printf("QSA 16K single-plane PV case=%u\n",scenario);
        CHECK(Error(ref.p,got.p,q.size).cosine_sim >= .9999);
    }
    // Contiguous boundary, including partial pools before selection begins.
    for (unsigned r = 0; r < n; ++r) {
        rows[r].pos = dense+r;
        for (unsigned i = 0; i < index_top_k; ++i)
            selected[r*index_top_k+i].group = i+(rows[r].pos+1)/pool_ratio-index_top_k;
    }
    gpu(launch_attention(rows.p,n,0,selected.p,q.p,ref.p,gate.p,{},nullptr,false));
    gpu(launch_attention(rows.p,n,0,selected.p,q.p,got.p,gate.p,{},nullptr,
                         nullptr,0,true,false,index_top_k));
    gpu(cudaDeviceSynchronize());
    CHECK(Error(ref.p,got.p,q.size).cosine_sim >= .9999);
}

void hyper_io_parity() {
    constexpr unsigned n = 17, width = 4*hidden, count = n*width;
    Buffer<BatchRow> meta(n);
    Buffer<uint8_t> bytes(2*vocab+hidden);
    Buffer<uint16_t> images(n*hidden), mean(images.size), tap(images.size);
    Buffer<float> gates(4*n), block(images.size), gain(width), ref(count), got(count), nr(count), ng(count);
    const Tensor norm = vector_weight(gain);
    bytes[1] = 0x20; // FP16 scale 2^-7 for token zero.
    for (unsigned j = 0; j < hidden; ++j) bytes[2*vocab+j] = uint8_t(j);
    for (unsigned r = 0; r < n; ++r) {
        meta[r].count = 1;
        meta[r].image = r%2;
    }
    for (unsigned i = 0; i < images.size; ++i) images[i] = quant::to_bf16(sample());
    randomize(gates.p,gates.size);
    randomize(block.p,block.size);
    for (bool packed : {false,true})
        CHECK(test_hyper_io(n,meta.p,bytes.p,images.p,packed ? got.p : ref.p,gates.p,block.p,
                            norm,packed ? ng.p : nr.p,packed ? tap.p : mean.p,packed));
    gpu(cudaDeviceSynchronize());
    const auto* bits = reinterpret_cast<const uint16_t*>(got.p);
    for (unsigned i = 0; i < count; ++i) CHECK(bits[i] == quant::to_bf16(ref[i]));
    CHECK(Error(nr.p,ng.p,count).cosine_sim >= .9999);
    for (unsigned r = 0; r < n; ++r) for (unsigned j = 0; j < hidden; ++j) {
        auto x = [&](unsigned h) { return quant::from_bf16(bits[(4*r+h)*hidden+j]); };
        CHECK(tap[r*hidden+j] == quant::to_bf16(.25f*(x(0)+x(1)+x(2)+x(3))));
    }
    Buffer<float> history(9*width), conv(4*width), v(count), vn(count);
    const Tensor weight = vector_weight(conv);
    randomize(v.p,v.size);
    randomize(vn.p,vn.size);
    meta[0].count = n;
    meta[0].state = reinterpret_cast<uint8_t*>(history.p);
    for (unsigned r = 0; r < n; ++r) meta[r].pos = r;
    for (unsigned i = 0; i < count; ++i) ref[i] = quant::from_bf16(bits[i]);
    for (bool packed : {false,true}) {
        gpu(cudaMemset(history.p,0,history.size*sizeof(float)));
        CHECK(test_ple_prefill(n,meta.p,packed ? got.p : ref.p,weight,v.p,vn.p,true,packed));
    }
    gpu(cudaDeviceSynchronize());
    for (unsigned i = 0; i < count; ++i) CHECK(bits[i] == quant::to_bf16(ref[i]));
}

#ifndef HDLAB_QWEN38_SCALED_TEST
void hc_down_n32_parity() {
    constexpr unsigned rows = 32, width = 4*hidden, rank = 320;
    std::mt19937 rng(0x62d);
    auto draw = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    Buffer<uint16_t> weights((rank+4)*width), up(width*rank), router(hidden), moe(rows*top_k*hidden);
    Buffer<Route> routes(rows*top_k);
    Buffer<float> gain(width), gates(rows*4), block(rows*hidden);
    for (auto* w : {&weights,&up,&router})
        for (size_t i = 0; i < w->size; ++i) (*w)[i] = quant::to_bf16(.025f*draw());
    std::generate_n(gain.p,width,[&] { return .25f*draw(); });
    std::generate_n(gates.p,gates.size,draw);
    Tensor norm{{},reinterpret_cast<uint8_t*>(gain.p),Dtype::F32,1,width};
    std::vector<float> initial(rows*width), residual(initial.size()), normalized(initial.size());
    std::vector<float> low_ref(rows*rank), inj_ref(rows*4), ref(rows*hidden);
    auto logistic = [](float v) { return 1.f/(1.f+std::exp(-v)); };
    // All three writers see the same post-inject residual. Accumulate the
    // reference from FP32 activations, independent of GPU tiles and rounding.
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned k = 0; k < top_k; ++k) {
            const unsigned slot = r*top_k+k;
            routes[slot].weight = .125f;
            for (unsigned c = 0; c < hidden; ++c) {
                const auto v = quant::to_bf16(draw());
                moe[slot*hidden+c] = v;
                block[r*hidden+c] += .125f*quant::from_bf16(v);
            }
        }
        for (unsigned h = 0; h < 4; ++h) {
            const unsigned base = r*width+h*hidden;
            const float a = 2.f*logistic(.25f*gates[r*4+h]);
            float ss = 0;
            for (unsigned c = 0; c < hidden; ++c) {
                initial[base+c] = draw();
                const float v = initial[base+c]+a*block[r*hidden+c];
                residual[base+c] = v;
                ss += v*v;
            }
            const float inv = 1.f/std::sqrt(ss/hidden+1.e-6f);
            for (unsigned c = 0; c < hidden; ++c)
                normalized[base+c] = residual[base+c]*inv*(1.f+gain[h*hidden+c]);
        }
        for (unsigned j = 0; j < rank+4; ++j) {
            float dot = 0;
            for (unsigned k = 0; k < width; ++k)
                dot += normalized[r*width+k]*quant::from_bf16(weights[j*width+k]);
            if (j < rank) low_ref[r*rank+j] = .25f*dot*logistic(.25f*dot);
            else inj_ref[r*4+j-rank] = dot;
        }
        for (unsigned j = 0; j < width; ++j) {
            float dot = 0;
            for (unsigned k = 0; k < rank; ++k)
                dot += low_ref[r*rank+k]*quant::from_bf16(up[j*rank+k]);
            ref[r*hidden+j%hidden] += .25f*normalized[r*width+j]*logistic(dot);
        }
    }
    // Compare the single-token GEMVs with the split-K FP32-input path.
    // The two reductions sum BF16 products in different orders.
    {
        Buffer<float> norm1(width), part(16*(rank+4)), expected(rank+4+hidden), got(expected.size);
        Buffer<uint16_t> packed(width);
        for (unsigned i = 0; i < width; ++i)
            packed[i] = quant::to_bf16(normalized[i]);
        for (bool inject : {false,true}) {
            for (unsigned i = 0; i < width; ++i)
                norm1[i] = quant::from_bf16(packed[i]);
            std::fill_n(got.p,got.size,NAN);
            CHECK(test_hc_down_n1(weights.p,up.p,norm1.p,packed.p,part.p,expected.p,got.p,inject));
            gpu(cudaDeviceSynchronize());
            for (unsigned i = 0; i < rank+4*unsigned(inject)+hidden; ++i)
                CHECK(std::abs(expected[i]-got[i]) <= 2.e-5f*(1.f+std::abs(expected[i])));
            // Also verify raw FP32 normalized vs BF16 packed cosine >= 0.99999.
            std::copy_n(normalized.data(),width,norm1.p);
            std::fill_n(got.p,got.size,NAN);
            CHECK(test_hc_down_n1(weights.p,up.p,norm1.p,packed.p,part.p,expected.p,got.p,inject));
            gpu(cudaDeviceSynchronize());
            double dot = 0, na = 0, nb = 0;
            for (unsigned i = 0; i < rank+4*unsigned(inject)+hidden; ++i) {
                CHECK(std::isfinite(got[i]));
                dot += double(expected[i])*got[i];
                na += double(expected[i])*expected[i];
                nb += double(got[i])*got[i];
            }
            CHECK(dot/std::sqrt(na*nb) >= 0.99999);
        }
    }
    cudaStream_t st;
    gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    for (unsigned n : {17u,23u,31u,32u}) {
        Buffer<float> hyper(n*width), low(n*rank), inj(n*4), x(n*hidden);
        Buffer<uint16_t> out(n*width+16), packed(n*hidden+n*hidden/4);
        std::vector<float> unpacked(n*width), first(x.size);
        for (bool inject : {false,true}) for (bool pack : {false,true})
        for (unsigned splits : {16u,20u}) for (unsigned writer : {0u,1u,2u}) {
            const unsigned count = n*splits*(rank+4*inject);
            Buffer<float> part(count+32*rank);
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            CHECK(test_hc_down_n32(st,n,hyper.p,gates.p,writer == 2 ? nullptr : block.p,
                  writer == 1 ? moe.p : nullptr,routes.p,norm,reinterpret_cast<float*>(out.p),
                  weights.p,up.p,router.p,part.p,low.p,inject ? inj.p : nullptr,x.p,
                  pack ? packed.p : nullptr,splits));
            gpu(cudaStreamEndCapture(st,&graph));
            size_t nodes{};
            gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
            CHECK(nodes == 4);
            gpu(cudaGraphInstantiate(&exec,graph,0));
            for (unsigned pass = 0; pass < 2; ++pass) {
                std::copy_n((writer == 2 ? residual : initial).data(),hyper.size,hyper.p);
                for (auto* b : {&part,&low,&inj,&x}) std::fill_n(b->p,b->size,NAN);
                std::fill_n(out.p,out.size,0xffff);
                std::fill_n(packed.p,packed.size,0xffff);
                gpu(cudaGraphLaunch(exec,st));
                gpu(cudaStreamSynchronize(st));
                for (unsigned i = 0; i < count; ++i) CHECK(std::isfinite(part[i]));
                for (size_t i = count; i < part.size; ++i) CHECK(std::isnan(part[i]));
                for (size_t i = n*width; i < out.size; ++i) CHECK(out[i] == 0xffff);
                if (pass) {
                    CHECK(!std::memcmp(x.p,first.data(),x.size*sizeof(float)));
                    continue;
                }
                std::copy_n(x.p,x.size,first.data());
                for (unsigned i = 0; i < n*width; ++i) unpacked[i] = quant::from_bf16(out[i]);
                CHECK(Error(normalized.data(),unpacked.data(),unpacked.size()).cosine_sim >= .99999);
                CHECK(Error(low_ref.data(),low.p,low.size).cosine_sim >= .99999);
                if (inject) CHECK(Error(inj_ref.data(),inj.p,inj.size).cosine_sim >= .99999);
                CHECK(Error(ref.data(),x.p,x.size).cosine_sim >= .99999);
                if (pack) {
                    const auto* partial = reinterpret_cast<const float*>(packed.p+x.size);
                    for (size_t i = 0; i < x.size; i += 8) {
                        float dot = 0;
                        for (unsigned c = 0; c < 8; ++c) {
                            CHECK(packed[i+c] == quant::to_bf16(x[i+c]));
                            dot += x[i+c]*quant::from_bf16(router[(i+c)%hidden]);
                        }
                        CHECK(std::abs(partial[i/8]-dot) < 1.e-6f);
                    }
                }
            }
            gpu(cudaGraphExecDestroy(exec));
            gpu(cudaGraphDestroy(graph));
        }
    }
    gpu(cudaStreamDestroy(st));
}

void hc_prefill_320_parity() {
    constexpr unsigned width = 4*hidden;
    std::mt19937 rng(0x320);
    auto draw = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    auto fill = [&](Buffer<uint16_t>& b,float scale) {
        for (size_t i = 0; i < b.size; ++i) b[i] = quant::to_bf16(scale*draw());
    };
    Buffer<float> gain(width);
    Buffer<uint16_t> gain16(width), weights(4*width);
    std::generate_n(gain.p,width,[&] { return .25f*draw(); });
    fill(gain16,.25f);
    fill(weights,.03f);
    for (unsigned n : {33u,129u,257u}) {
        const unsigned count = n*width;
        Buffer<Route> routes(n*top_k);
        Buffer<uint16_t> down(n*top_k*hidden), initial(count), ref(count), got(count);
        Buffer<uint16_t> nr(count), ng(count);
        Buffer<float> shared(n*hidden), scale(n), gates(4*n), gr(4*n), gg(4*n);
        for (size_t i = 0; i < routes.size; ++i) routes[i].weight = .1f+.09f*draw();
        fill(down,1.f);
        fill(initial,1.f);
        std::generate_n(shared.p,shared.size,draw);
        std::generate_n(scale.p,n,draw);
        std::generate_n(gates.p,gates.size,draw);
        std::vector<float> a(count), b(count);
        auto compare = [&](const Buffer<uint16_t>& x,const Buffer<uint16_t>& y) {
            for (unsigned i = 0; i < count; ++i) {
                a[i] = quant::from_bf16(x.p[i]);
                b[i] = quant::from_bf16(y.p[i]);
            }
            CHECK(Error(a.data(),b.data(),count).cosine_sim >= .9999);
        };
        for (bool fuse : {false,true})
        for (bool moe : {false,true})
        for (bool sh : {false,true})
        for (bool bf : {false,true})
        for (unsigned cols : {unsigned(hidden),width}) {
            if (moe ? !fuse : sh) continue;
            std::printf("HC 320 n=%u fuse=%d moe=%d shared=%d bf16=%d cols=%u\n",
                        n,fuse,moe,sh,bf,cols);
            const auto* raw = bf ? reinterpret_cast<uint8_t*>(gain16.p) : reinterpret_cast<uint8_t*>(gain.p);
            const Tensor norm{{},raw,bf ? Dtype::Bf16 : Dtype::F32,1,cols};
            std::copy_n(initial.p,count,ref.p);
            std::copy_n(initial.p,count,got.p);
            std::copy_n(gates.p,4*n,gr.p);
            std::copy_n(gates.p,4*n,gg.p);
            fill(nr,1.f);
            fill(ng,1.f);
            for (bool candidate : {false,true})
                CHECK(test_hc_prefill_320(n,candidate ? got.p : ref.p,candidate ? gg.p : gr.p,
                    sh ? shared.p : nullptr,scale.p,down.p,routes.p,norm,weights.p,
                    candidate ? ng.p : nr.p,fuse,moe,candidate));
            gpu(cudaDeviceSynchronize());
            compare(nr,ng);
            if (moe) compare(ref,got);
            else CHECK(!std::memcmp(initial.p,got.p,count*sizeof(uint16_t)));
            if (fuse) CHECK(Error(gr.p,gg.p,4*n).cosine_sim >= .9999);
            else CHECK(!std::memcmp(gates.p,gg.p,4*n*sizeof(float)));
        }
    }
}
#endif

void combine_inject_parity() {
    constexpr unsigned width = 4*hidden;
    Buffer<float> gain(width);
    const Tensor norm = vector_weight(gain);
    Buffer<uint16_t> weights(4*width);
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.01f*sample());
    for (unsigned n : {2u,8u,16u,32u,64u,127u,256u}) {
        const unsigned count = n*width;
        Buffer<Route> routes(n*top_k);
        Buffer<uint16_t> down(n*top_k*hidden);
        Buffer<float> ref(count), got(count), block(n*hidden), shared(block.size), scale(n);
        Buffer<float> gr(n*4), gg(n*4), nr(count), ng(count);
        for (unsigned i = 0; i < routes.size; ++i) routes[i].weight = .2f*(sample()+1.f);
        for (unsigned i = 0; i < down.size; ++i) down[i] = quant::to_bf16(sample());
        randomize(shared.p,shared.size);
        randomize(scale.p,n);
        Buffer<float> initial(count), gates(gr.size);
        randomize(initial.p,count);
        randomize(gates.p,gates.size);
        // Give the FP32 oracle exactly representable input. Only the stored
        // residual rounds to BF16. RMS and next-layer gates use the FP32 sum.
        for (unsigned i = 0; i < count; ++i)
            ref[i] = quant::from_bf16(quant::to_bf16(initial[i]));
        std::copy_n(gates.p,gates.size,gr.p);
        const auto* w = reinterpret_cast<const uint8_t*>(weights.p);
        CHECK(test_combine_inject(n,down.p,routes.p,ref.p,gr.p,block.p,shared.p,scale.p,
                                  norm,w,nr.p,false,false,nullptr));
        gpu(cudaDeviceSynchronize());
        for (bool packed : {false,true}) {
            cudaStream_t st;
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
            gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
            CHECK(test_combine_inject(n,down.p,routes.p,got.p,gg.p,block.p,shared.p,scale.p,
                                      norm,w,ng.p,true,packed,st));
            gpu(cudaStreamEndCapture(st,&graph));
            size_t nodes = 0;
            gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
            CHECK(nodes == 1);
            gpu(cudaGraphInstantiate(&exec,graph,0));
            std::vector<float> first;
            for (unsigned pass = 0; pass < 2; ++pass) {
                auto* bits = reinterpret_cast<uint16_t*>(got.p);
                for (unsigned i = 0; i < count; ++i) {
                    const auto v = quant::to_bf16(initial[i]);
                    if (packed) bits[i] = v;
                    else got[i] = quant::from_bf16(v);
                }
                std::copy_n(gates.p,gates.size,gg.p);
                gpu(cudaMemsetAsync(block.p,255,block.size*sizeof(float),st));
                gpu(cudaMemsetAsync(ng.p,pass ? 255 : 0,count*sizeof(float),st));
                gpu(cudaGraphLaunch(exec,st));
                gpu(cudaStreamSynchronize(st));
                std::vector<float> output(2*count), expected(count);
                for (unsigned i = 0; i < count; ++i) {
                    output[i] = packed ? quant::from_bf16(bits[i]) : got[i];
                    expected[i] = n <= 32 ? nr[i] : quant::from_bf16(reinterpret_cast<uint16_t*>(nr.p)[i]);
                    output[count+i] = n <= 32 ? ng[i] : quant::from_bf16(reinterpret_cast<uint16_t*>(ng.p)[i]);
                }
                CHECK(Error(ref.p,output.data(),count).cosine_sim >= (packed ? .9999 : .999999));
                CHECK(Error(expected.data(),output.data()+count,count).cosine_sim >= .999999);
                CHECK(Error(gr.p,gg.p,gr.size).cosine_sim >= .999999);
                output.insert(output.end(),gg.p,gg.p+gg.size);
                if (!pass) first = output;
                else CHECK(!std::memcmp(first.data(),output.data(),output.size()*sizeof(float)));
            }
            gpu(cudaGraphExecDestroy(exec));
            gpu(cudaGraphDestroy(graph));
            gpu(cudaStreamDestroy(st));
        }
    }
}

#ifndef HDLAB_QWEN38_SCALED_TEST
void router_redux_parity() {
    Buffer<float> scores(4096*experts);
    Buffer<Route> ref(4096*top_k), out(ref.size);
    std::mt19937 rng(93);
    for (unsigned r = 0; r < 4096; ++r) {
        for (unsigned j = 0; j < experts; ++j) {
            // Force repeated rescans in lane zero, equal negatives, and mixed logits.
            scores[r*experts+j] = r%4 == 0 ? (j%128 < 4 ? -float(j)/128.f : -8.f)
                                : r%4 == 1 ? -2.f : float(int(rng()%2049)-1024)/128.f;
        }
    }
    for (unsigned n : {1u,32u,256u,300u,3752u,4096u}) {
        CHECK(test_router_redux(scores.p,ref.p,out.p,n));
        gpu(cudaDeviceSynchronize());
        std::vector<float> a(n*top_k), b(n*top_k);
        for (unsigned i = 0; i < n*top_k; ++i) {
            CHECK(ref[i].expert == out[i].expert && out[i].row == i/top_k && out[i].output_order == i);
            a[i] = ref[i].weight;
            b[i] = out[i].weight;
        }
        CHECK(Error(a.data(),b.data(),a.size()).cosine_sim >= .999999);
    }
}

void rht_1warp_parity() {
    constexpr unsigned k = expert_width, limit = 2051, sign_bytes = k/8;
    static_assert(k == 640 && experts == 512);
    std::mt19937 rng(62);
    Buffer<fitq10::ExpertDesc> table(experts);
    Buffer<Route> routes(limit);
    for (unsigned i = 0; i < limit; ++i) routes[i].expert = rng()%experts;
    // Only the sign planes are read. Overlap the unused weight prefixes.
    table[0].down.layout = {hidden,k,fitq10::Code::t4};
    const auto offset = table[0].down.in_offset();
    Buffer<uint8_t> weights(offset+experts*sign_bytes);
    for (size_t i = offset; i < weights.size; ++i) weights[i] = uint8_t(rng());
    for (unsigned e = 0; e < experts; ++e) {
        table[e].down.layout = table[0].down.layout;
        table[e].down.data = weights.p+e*sign_bytes;
    }
    Buffer<float> input(limit*k+1);
    for (size_t i = 0; i < input.size; ++i)
        input[i] = std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    std::fill_n(input.p+k, k+1, 0.f);
    for (unsigned skew : {0u,1u}) {
        const unsigned stride = k+skew*64u;
        Buffer<int8_t> q(limit*stride), actual(limit*stride);
        Buffer<float> maxima(limit), got(limit);
        Buffer<int> sums(limit), totals(limit);
        for (unsigned rot : {1u,16u,128u}) {
            for (unsigned e = 0; e < experts; ++e) table[e].down.rot_in = rot;
            for (unsigned n : {1u,7u,8u,9u,129u,1024u,2051u}) {
                MatrixView x{input.p+skew,4ULL*n*k,4ULL*k,n,k,4,Dtype::F32};
                const fitq10::sm80::RhtRows ref{q.p,maxima.p,sums.p,stride,n};
                const fitq10::sm80::RhtRows out{actual.p,got.p,totals.p,stride,n};
                auto poison = [](fitq10::sm80::RhtRows rows,int byte) {
                    gpu(cudaMemset(rows.xq,byte,rows.rows*rows.stride));
                    gpu(cudaMemset(rows.xamax,byte,rows.rows*sizeof(float)));
                    gpu(cudaMemset(rows.xsum,byte,rows.rows*sizeof(int)));
                };
                poison(ref,0xa5);
                poison(out,0xff);
                CHECK(test_rht_1warp(x,table.p,routes.p,ref,out));
                gpu(cudaDeviceSynchronize());
                CHECK(!std::memcmp(q.p,actual.p,n*stride));
                CHECK(!std::memcmp(maxima.p,got.p,n*sizeof(float)));
                CHECK(!std::memcmp(sums.p,totals.p,n*sizeof(int)));
                for (unsigned i = 0; i < n; ++i) {
                    CHECK(std::isfinite(got[i]));
                    for (unsigned j = k; j < stride; ++j) CHECK(actual[i*stride+j] == 0);
                }
                if (!skew && (n == 129 || n == limit)) {
                    Buffer<uint16_t> packed(n*k);
                    std::vector<float> a(n*k), b(n*k);
                    for (unsigned i = 0; i < n*k; ++i) {
                        packed[i] = quant::to_bf16(input[i]);
                        a[i] = q[i]*maxima[i/k];
                    }
                    MatrixView mid{packed.p,2ULL*n*k,2ULL*k,n,k,8,Dtype::Bf16};
                    poison(ref,0xa5);
                    poison(out,0xff);
                    CHECK(test_rht_1warp(mid,table.p,routes.p,ref,out));
                    gpu(cudaDeviceSynchronize());
                    CHECK(!std::memcmp(q.p,actual.p,n*k));
                    CHECK(!std::memcmp(maxima.p,got.p,n*sizeof(float)));
                    CHECK(!std::memcmp(sums.p,totals.p,n*sizeof(int)));
                    for (unsigned i = 0; i < n*k; ++i) b[i] = actual[i]*got[i/k];
                    CHECK(Error(a.data(),b.data(),a.size()).cosine_sim >= .9999);
                }
            }
        }
    }
}
#endif

void hc_mix_pack_parity() {
    constexpr unsigned n = 79, count = n*hidden;
    Buffer<uint16_t> up(4*count), norm(4*count), router(hidden), packed(count), got(count);
    Buffer<float> x(count), y(count), scale(n), actual(n), maxima(n), candidate(n);
    Buffer<int> sums(n), candidate_sums(n);
    Buffer<int8_t> q(count), result(count);
    Buffer<fitq10::ExpertDesc> table(1);
    auto& w = table[0].gate_up;
    w.layout = {2*expert_width,hidden,fitq10::Code::t4};
    w.rot_in = 512;
    Buffer<uint8_t> weight(w.bytes());
    w.data = weight.p;
    std::mt19937 rng(58);
    for (size_t i = w.in_offset(); i < weight.size; ++i) weight[i] = uint8_t(rng());
    auto random = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    for (unsigned j = 0; j < hidden; ++j) router[j] = quant::to_bf16(random());
    for (unsigned i = 0; i < up.size; ++i) {
        up[i] = quant::to_bf16(6.f*random());
        norm[i] = quant::to_bf16(random());
    }
    const fitq10::sm80::RhtRows ref{q.p,maxima.p,sums.p,hidden,n};
    const fitq10::sm80::RhtRows out{result.p,candidate.p,candidate_sums.p,hidden,n};
    CHECK(test_hc_mix_pack(n,up.p,norm.p,router.p,x.p,packed.p,scale.p,table.p,ref,false));
    gpu(cudaDeviceSynchronize());
    for (bool write : {true,false}) {
        std::fill_n(got.p,count,0);
        std::fill_n(actual.p,n,0.f);
        CHECK(test_hc_mix_pack(n,up.p,norm.p,router.p,write ? y.p : nullptr,got.p,actual.p,
                               table.p,out,true));
        gpu(cudaDeviceSynchronize());
        CHECK(Error(scale.p,actual.p,n).cosine_sim >= .99998);
        CHECK(!std::memcmp(got.p,packed.p,count*sizeof(uint16_t)));
        if (write) CHECK(Error(x.p,y.p,count).cosine_sim >= .99998);
        else {
            for (unsigned i = 0; i < count; ++i) y[i] = quant::from_bf16(got[i]);
            CHECK(Error(x.p,y.p,count).cosine_sim >= .99998);
            CHECK(Error(maxima.p,candidate.p,n).cosine_sim >= .99998);
            std::vector<float> baseline(count), dequantized(count);
            for (unsigned i = 0; i < count; ++i) {
                baseline[i] = q[i]*(maxima[i/hidden]/127.f);
                dequantized[i] = result[i]*(candidate[i/hidden]/127.f);
            }
            CHECK(Error(baseline.data(),dequantized.data(),count).cosine_sim >= .99998);
            // Isolate rounding at the BF16 boundary from INT8 bin crossings.
            CHECK(test_hc_mix_pack(n,nullptr,nullptr,nullptr,y.p,nullptr,nullptr,table.p,ref,false));
            gpu(cudaDeviceSynchronize());
        }
        CHECK(!std::memcmp(q.p,result.p,count));
        CHECK(!std::memcmp(sums.p,candidate_sums.p,n*sizeof(int)));
        CHECK(!std::memcmp(maxima.p,candidate.p,n*sizeof(float)));
    }
}
#endif

void hc_packed_parity() {
    constexpr unsigned n = 79, width = 4*hidden, count = n*width;
    Buffer<float> ref(count), got(count), nr(count/2), ng(count/2), gain(width);
    Buffer<float> block(n*hidden), shared(block.size), scale(n), xr(block.size), xg(block.size);
    Buffer<float> gr(4*n), gg(4*n);
    Buffer<uint16_t> weights(4*width), up(count);
    const Tensor norm = vector_weight(gain);
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*sample());
    for (size_t i = 0; i < up.size; ++i) up[i] = quant::to_bf16(8.f*sample());
    randomize(block.p,block.size);
    randomize(shared.p,shared.size);
    randomize(scale.p,n);
    for (unsigned mode = 0; mode < 4; ++mode) {
        // Normalize only, normalize + dot, then residual with and without shared.
        randomize(ref.p,count);
        std::copy_n(ref.p,count,got.p);
        randomize(gr.p,gr.size);
        std::copy_n(gr.p,gr.size,gg.p);
        for (bool fast : {false,true}) {
            CHECK(test_hc_packed(n,fast ? got.p : ref.p,mode >= 2 ? block.p : nullptr,
                mode == 3 ? shared.p : nullptr,scale.p,fast ? gg.p : gr.p,norm,
                mode ? reinterpret_cast<const uint8_t*>(weights.p) : nullptr,
                fast ? ng.p : nr.p,up.p,fast ? xg.p : xr.p,fast));
        }
        gpu(cudaDeviceSynchronize());
        CHECK(!std::memcmp(ref.p,got.p,count*sizeof(float)));
        auto unpack = [](const float* src,float* dst) {
            for (unsigned i = 0; i < count; ++i) {
                uint16_t bits;
                std::memcpy(&bits,reinterpret_cast<const uint8_t*>(src)+2*i,2);
                dst[i] = quant::from_bf16(bits);
            }
        };
        unpack(nr.p,ref.p);
        unpack(ng.p,got.p);
        std::printf("HC packed mode=%u normalized",mode);
        CHECK(Error(ref.p,got.p,count).cosine_sim >= .99999);
        if (mode) {
            std::printf("HC inject_out");
            CHECK(Error(gr.p,gg.p,gr.size).cosine_sim >= .99999);
        }
        std::printf("HC sigmoid mix");
        CHECK(Error(xr.p,xg.p,xr.size).cosine_sim >= .99999);
    }
}

void hc_fusion_parity() {
    for (unsigned n : {1u,7u,16u,32u,63u,64u}) {
        const unsigned size = n*hidden;
        Buffer<float> ref(4*size), got(ref.size), nr(ref.size), ng(ref.size), mix(ref.size);
        Buffer<float> xr(size), xg(size), inject(4*n), block(size), shared(size), scale(n);
        Buffer<float> hc(4*hidden), post(hidden);
        const auto w = vector_weight(hc), norm = vector_weight(post);
        randomize(mix.p,mix.size);
        randomize(inject.p,inject.size);
        randomize(block.p,size);
        randomize(shared.p,size);
        randomize(scale.p,n);
        for (bool mlp : {false,true}) {
            randomize(ref.p,ref.size);
            std::copy_n(ref.p,ref.size,got.p);
            for (bool fast : {false,true})
                CHECK(test_hc_fusion(n,fast ? got.p : ref.p,fast ? ng.p : nr.p,inject.p,block.p,
                    mlp ? shared.p : nullptr,mlp ? scale.p : nullptr,mix.p,fast ? xg.p : xr.p,w,norm,fast));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(ref.p,got.p,ref.size*sizeof(float)));
            CHECK(Error(nr.p,ng.p,nr.size).max_abs_err < 1.e-5);
            CHECK(Error(xr.p,xg.p,size).max_abs_err < 1.e-5);
        }
    }
}

void gdn_prep_parity() {
    for (unsigned n : {1u,7u,32u,79u}) {
        Buffer<float> q(n*channels), fq(q.size), a(n*gdn_heads), fa(a.size), b(a.size), fb(a.size);
        Buffer<float> hist(3*channels), fh(hist.size), conv(4*channels), decay(gdn_heads), bias(gdn_heads);
        const auto w = vector_weight(conv), d = vector_weight(decay), dt = vector_weight(bias);
        Buffer<BatchRow> meta(n);
        Buffer<float> result(q.size);
        for (unsigned r = 0; r < n; ++r) meta[r].pos = r+5;
        meta[0].count = n;
        for (auto pair : {std::pair{&q,&fq},std::pair{&a,&fa},std::pair{&b,&fb},std::pair{&hist,&fh}}) {
            randomize(pair.first->p,pair.first->size);
            std::copy_n(pair.first->p,pair.first->size,pair.second->p);
        }
        Buffer<float> normalized(q.size), ga(a.size), gb(b.size), ring(hist.size);
        if (n >= 64) {
            std::copy_n(a.p,a.size,ga.p);
            std::copy_n(b.p,b.size,gb.p);
            std::copy_n(hist.p,hist.size,ring.p);
            for (unsigned r = 0; r < n; ++r) meta[r].state = reinterpret_cast<uint8_t*>(ring.p);
            CHECK(test_conv_norm(n,meta.p,q.p,ga.p,gb.p,w,d,dt,normalized.p));
            gpu(cudaDeviceSynchronize());
        }
        for (bool fast : {false,true}) {
            for (unsigned r = 0; r < n; ++r)
                meta[r].state = reinterpret_cast<uint8_t*>(fast ? fh.p : hist.p);
            CHECK(test_gdn_prep(n,meta.p,fast ? fq.p : q.p,fast ? fa.p : a.p,
                                fast ? fb.p : b.p,w,d,dt,fast,n > 32 ? result.p : nullptr));
            gpu(cudaDeviceSynchronize());
        }
        if (n >= 64) {
            CHECK(!std::memcmp(normalized.p,fq.p,q.size*sizeof(float)));
            CHECK(!std::memcmp(ring.p,fh.p,hist.size*sizeof(float)));
            CHECK(!std::memcmp(ga.p,fa.p,a.size*sizeof(float)));
            CHECK(!std::memcmp(gb.p,fb.p,b.size*sizeof(float)));
        }
        CHECK(!std::memcmp(hist.p,fh.p,hist.size*sizeof(float)));
        CHECK(Error(q.p,fq.p,q.size).max_abs_err < 1.e-5);
        CHECK(Error(a.p,fa.p,a.size).max_abs_err < 1.e-5);
        CHECK(Error(b.p,fb.p,b.size).max_abs_err < 1.e-5);
        if (n > 32) {
            // Also exercise the fallback with convolution already published.
            CHECK(test_gdn_prep(n,nullptr,q.p,a.p,b.p,w,d,dt,false));
            CHECK(test_gdn_prep(n,nullptr,fq.p,fa.p,fb.p,w,d,dt,true));
            gpu(cudaDeviceSynchronize());
            CHECK(Error(q.p,fq.p,q.size).max_abs_err < 1.e-5);
            CHECK(Error(a.p,fa.p,a.size).max_abs_err < 1.e-5);
            CHECK(Error(b.p,fb.p,b.size).max_abs_err < 1.e-5);
        }
    }
}

void draft_ring_transfer_parity() {
    constexpr drafter::DraftLayout layout{2048,16};
    drafter::TapConfig tap{1,1,layout.bytes(),1,2560,248320,1,5,{0},0,layout,1};
    drafter::BlockTapDrafter draft;
    CHECK(draft.bind_activations(tap));
    CHECK(draft.init({tap.layer_ids,TapAttnKind::FullAttention,7},{}));
    auto* ring = draft.ring(0);
    CHECK(ring && ring->device_scratch());
    std::vector<std::byte> image(layout.bundle_bytes()), actual(image.size()), next(image.size());
    for (unsigned cut : {19u,2100u}) {
        while (ring->committed() < cut) {
            const auto pos = ring->committed();
            CHECK(draft.publish(0,pos,int32_t(pos)));
        }
        CHECK(ring->transfer(image,cut,false));
        CHECK(draft.publish(0,cut,cut));
        CHECK(ring->transfer(next,cut+1,false));

        gpu(cudaMemset(ring->mutable_codes(),0,layout.bytes()));
        ring->reset();
        CHECK(ring->transfer(image,cut,true));
        CHECK(ring->committed() == cut && ring->end() == cut);
        CHECK(ring->transfer(actual,cut,false) && actual == image);
        CHECK(draft.publish(0,cut,cut));
        CHECK(ring->transfer(actual,cut+1,false) && actual == next);
    }

    // Corrupt the first code and the last scale to catch partial writes on rejection.
    image.front() ^= std::byte{1};
    for (float invalid : {0.f,NAN}) {
        std::memcpy(image.data()+image.size()-4,&invalid,4);
        CHECK(!ring->transfer(image,2100,true));
        CHECK(ring->committed() == 2101 && ring->end() == 2101);
        CHECK(ring->transfer(actual,2101,false) && actual == next);
    }
    std::puts("DraftRing CUDA device_transfer PASSED");
}

// Host-only sizing with C1 DSpark row limits and the nominal weight ledger.
void scratch_budget() {
    auto c = abi::record<ArenaConfigC>();
    c.n_active = 32;
    c.n_pm = c.n_transit = c.n_verify_cap = 1;
    c.bucket_rows = c.logits_rows = c.n_active+c.n_pm;
    c.logprobs_k = 20;
    c.draft_mask = 8;
    c.max_k = 6;
    c.graph_count = 2;
    c.graph_rows[0] = 1;
    c.graph_rows[1] = 32;
    c.guard_bytes = 512*mib;
    c.pages = 4096;
    for (unsigned n : {2048u,4096u}) {
        Descriptor d;
        d.dspark = true;
        d.exec_mode = ExecMode::Fast;
        d.policy.draft_window_cap = 2048;
        c.chunk_tokens = n;
        Weights weights;
        CHECK(d.build(c,1,80*gib,weights));
        CHECK(test_bf16_scratch(c,d));
        weights.live_scratch = Live::scratch_bytes(c,d);
        CHECK(d.build(c,1,80*gib,weights));
        std::printf("Scratch(n=%u)=%llu bytes (%.3f MiB), nominal KV pages=%llu\n",n,
                    static_cast<unsigned long long>(weights.live_scratch),double(weights.live_scratch)/mib,
                    static_cast<unsigned long long>(d.plan.max_pages));
        CHECK(weights.live_scratch <= 1750*mib && d.plan.max_pages >= 4096);
    }
}

#if HDLAB_FAST_FMAD
__global__ void mup_fp32_reference(const uint16_t* up,const uint16_t* low,
                                   const uint16_t* norm,float* ref) {
    constexpr unsigned rank = 320;
    const unsigned t = blockIdx.y, c = blockIdx.x*blockDim.x + threadIdx.x;
    float sum = 0;
    for (unsigned h = 0; h < 4; ++h) {
        float dot = 0;
        for (unsigned k = 0; k < rank; ++k)
            dot += quant::from_bf16(up[(h*hidden+c)*rank+k])*quant::from_bf16(low[t*rank+k]);
        sum += quant::from_bf16(norm[(4*t+h)*hidden+c])/(1.f+expf(-dot));
    }
    ref[t*hidden+c] = .25f*sum;
}

void mup_parity() {
    constexpr unsigned rank = 320, width = 4*hidden;
    Buffer<uint16_t> weights(width*rank), router(hidden);
    Tensor up{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,width,rank};
    std::mt19937 rng(65);
    std::uniform_real_distribution<float> value(-1.f,1.f);
    for (size_t i = 0; i < weights.size; ++i)
        weights[i] = quant::to_bf16(value(rng) < 0 ? -.25f : .25f);
    for (unsigned i = 0; i < hidden; ++i) router[i] = quant::to_bf16(value(rng));
    for (unsigned n : {65u,128u,191u,256u}) {
        Buffer<float> normalized(n*width), mix(n*width), ref(n*hidden), x(ref.size);
        Buffer<uint16_t> low(n*rank), packed(ref.size+8);
        Buffer<float> scale(n+1), expected(n), unpacked(ref.size);
        auto* norm = reinterpret_cast<uint16_t*>(normalized.p);
        for (unsigned i = 0; i < n*width; ++i) norm[i] = quant::to_bf16(value(rng));
        // Signed dyadic products give broad logits exactly representable in
        // the BF16 intermediate. Also exercise non-exact dots at small scale.
        for (size_t i = 0; i < low.size; ++i) {
            const float v = value(rng);
            low[i] = quant::to_bf16(n == 65 || n == 256 ? .01f*v : (v < 0 ? -.5f : .5f));
        }
        CHECK(test_mup_reference(n,up,low.p,normalized.p,mix.p,ref.p));
        for (unsigned t = 0; t < n; ++t) {
            double dot = 0;
            for (unsigned c = 0; c < hidden; ++c)
                dot += double(ref[t*hidden+c])*quant::from_bf16(router[c]);
            expected[t] = float(dot);
        }
        struct Mode { bool x, pack, router; };
        for (auto mode : {Mode{true,false,false},Mode{true,true,false},Mode{false,true,true},
                          Mode{true,true,true},Mode{false,true,false}}) {
            std::printf("HC mup n=%u x=%d pack=%d router=%d\n",n,mode.x,mode.pack,mode.router);
            std::fill_n(x.p,x.size,NAN);
            std::fill_n(packed.p,packed.size,0xffff);
            std::fill_n(scale.p,scale.size,17.f);
            CHECK(test_mup(n,up,normalized.p,mode.x ? x.p : nullptr,mode.pack ? packed.p : nullptr,
                           mode.router ? router.p : nullptr,scale.p,true));
            CHECK(!std::memcmp(norm+n*width,low.p,low.size*sizeof(uint16_t)));
            if (mode.x) CHECK(Error(ref.p,x.p,x.size).cosine_sim >= .99999);
            if (mode.pack) {
                for (size_t i = 0; i < ref.size; ++i) unpacked[i] = quant::from_bf16(packed[i]);
                CHECK(Error(ref.p,unpacked.p,ref.size).cosine_sim >= .99999);
                CHECK(packed[ref.size] == 0xffff);
            }
            if (mode.router) CHECK(Error(expected.p,scale.p,n).max_rel_err <= 1e-4);
            CHECK(scale[n] == 17.f);
        }
    }

    // Force both tiles on identical inputs regardless of the cached production toggle.
    static_assert(hidden % 256 == 0);
    for (unsigned n : {128u,129u,256u,300u,3752u,4096u}) {
        const size_t count = size_t(n)*hidden;
        Buffer<float> normalized(n*width), ref(count), pack_ref(count), router_ref(n);
        auto* norm = reinterpret_cast<uint16_t*>(normalized.p);
        auto* low = norm + n*width;
        for (unsigned i = 0; i < n*width; ++i) norm[i] = quant::to_bf16(value(rng));
        for (unsigned i = 0; i < n*rank; ++i) low[i] = quant::to_bf16(value(rng));
        mup_fp32_reference<<<dim3(hidden/256,n),256>>>(weights.p,low,norm,ref.p);
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < count; ++i) {
            pack_ref[i] = quant::from_bf16(quant::to_bf16(ref[i]));
            router_ref[i/hidden] += ref[i]*quant::from_bf16(router[i%hidden]);
        }
        for (bool mlp : {false,true}) {
            std::printf("HC mup N64/N128 n=%u mode=%s\n",n,mlp ? "MLP" : "Attn");
            const size_t extra = mlp ? n : count;
            Buffer<float> baseline(count), candidate(count), a(extra+1), b(extra+1);
            Buffer<uint16_t> packed(count+8);
            auto run = [&](bool wide,float* out,float* aux) {
                std::fill_n(packed.p,packed.size,0xffff);
                std::fill_n(aux,extra,NAN);
                aux[extra] = 17.f;
                CHECK(test_mup(n,up,normalized.p,mlp ? nullptr : aux,packed.p,
                               mlp ? router.p : nullptr,mlp ? aux : nullptr,wide));
                CHECK(aux[extra] == 17.f && packed[count] == 0xffff);
                for (size_t i = 0; i < count; ++i) out[i] = quant::from_bf16(packed[i]);
            };
            run(false,baseline.p,a.p);
            run(true,candidate.p,b.p);
            // Error also rejects every nonfinite input.
            auto compare = [](const float* expected,const float* left,const float* right,size_t len) {
                CHECK(Error(left,right,len).cosine_sim >= .999999);
                CHECK(Error(expected,left,len).cosine_sim >= .999999);
                CHECK(Error(expected,right,len).cosine_sim >= .999999);
            };
            compare(pack_ref.p,baseline.p,candidate.p,count);
            compare(mlp ? router_ref.p : ref.p,a.p,b.p,extra);
        }
    }
}
#endif

void attn_pack_parity() {
#if HDLAB_FAST_FMAD
    constexpr unsigned rows = 48, cap = 256;
    static_assert(hidden == 2560);
    constexpr unsigned kv = kv_heads*head_dim, idx = 5*index_dim;
    Buffer<uint16_t> weights((2*rows+2*kv+idx)*hidden);
    Buffer<uint16_t> up(4*cap*hidden), norm(up.size), packed(cap*hidden);
    Buffer<float> baseline(cap*hidden), ref(cap*(2*kv+idx)), got(ref.size);
    Buffer<float> x(cap*hidden), ref_a(cap*rows), ref_b(cap*rows);
    Buffer<float> a(cap*rows), b(cap*rows), joined(cap*2*rows);
    Buffer<uint8_t> work(16*mib);
    std::mt19937 rng(0xaba);
    std::uniform_real_distribution<float> value(-1.f,1.f);
    for (size_t i = 0; i < up.size; ++i) {
        up[i] = quant::to_bf16(8.f*value(rng));
        norm[i] = quant::to_bf16(value(rng));
    }
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*value(rng));
    Tensor wa{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,rows,hidden};
    Tensor wb{{},reinterpret_cast<uint8_t*>(weights.p+rows*hidden),Dtype::Bf16,rows,hidden};
    Tensor qsa[3];
    for (unsigned i=0; i<3; ++i)
        qsa[i] = Tensor{{},reinterpret_cast<uint8_t*>(weights.p+(2*rows+i*kv)*hidden),
                        Dtype::Bf16,i == 2 ? idx : kv,hidden};
    for (unsigned n : {64u,232u,247u,cap}) {
        std::printf("HC dual output, GDN a/b and QSA k/v/index BF16 TC n=%u\n",n);
        std::fill_n(packed.p,packed.size,0xffff);
        CHECK(test_attn_mix(n,up.p,norm.p,baseline.p,x.p,packed.p));
        CHECK(!std::memcmp(baseline.p,x.p,n*hidden*sizeof(float)));
        for (size_t i=0; i<packed.size; ++i)
            CHECK(packed[i] == (i < n*hidden ? quant::to_bf16(x[i]) : 0xffff));
        CHECK(test_attn_bf16(n,wa,wb,qsa,x.p,packed.p,ref.p,got.p,ref_a.p,ref_b.p,a.p,b.p,joined.p,
                           {work.p,work.size,nullptr}));
        // Check boundary rows against independent FP32 dots as well as
        // comparing the packed and standalone GPU paths over the full batch.
        auto check_dots = [&](const Tensor& w,const float* y) {
            const auto* weight = reinterpret_cast<const uint16_t*>(w.raw);
            for (unsigned i : {0u,n-1})
                for (unsigned j=0;j<w.rows;++j) {
                    float dot = 0;
                    for (unsigned k=0;k<hidden;++k)
                        dot += quant::from_bf16(packed[i*hidden+k])*quant::from_bf16(weight[j*hidden+k]);
                    CHECK(std::abs(dot-y[i*w.rows+j]) <= .0001f*(1.f+std::abs(dot)));
                }
        };
        check_dots(wa,a.p);
        check_dots(wb,b.p);
        unsigned offset = 0;
        for (const auto& w : qsa) {
            check_dots(w,got.p+offset);
            CHECK(Error(ref.p+offset,got.p+offset,n*w.rows).cosine_sim >= .99999);
            offset += n*w.rows;
        }
        CHECK(Error(ref_a.p,a.p,n*rows).cosine_sim >= .99999);
        CHECK(Error(ref_b.p,b.p,n*rows).cosine_sim >= .99999);
        for (unsigned i = 0; i < n; ++i) {
            std::copy_n(joined.p+2*i*rows,rows,a.p+i*rows);
            std::copy_n(joined.p+(2*i+1)*rows,rows,b.p+i*rows);
        }
        CHECK(Error(ref_a.p,a.p,n*rows).cosine_sim >= .99999);
        CHECK(Error(ref_b.p,b.p,n*rows).cosine_sim >= .99999);
    }
#endif
}

void projections(unsigned rows,unsigned cols,bool invariance,bool precise = false) {
    const unsigned cap = invariance ? 64 : (precise ? 1024 : 512);
    Buffer<uint16_t> weights(rows*cols);
    Buffer<float> x(cap*cols), ref(cap*rows), got(cap*rows);
    Buffer<uint8_t> ws(mib);
    randomize(x.p,x.size);
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*sample());
    Tensor w{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,rows,cols};
    const Workspace work{ws.p,ws.size,nullptr};
    if (invariance) {
        CHECK(test_projection(w,x.p,ref.p,64,work,false));
        for (unsigned n : {1u,16u}) {
            CHECK(test_projection(w,x.p,got.p,n,work,false));
            gpu(cudaDeviceSynchronize());
            CHECK(std::memcmp(ref.p,got.p,n*rows*sizeof(float)) == 0);
        }
        CHECK(Error(ref.p,got.p,16*rows).max_abs_err == 0);
        return;
    }
    // At 1024 tokens the 512-row router also exercises the precise TC64
    // variant on A100. The smaller router grids use the narrow fallbacks.
    for (unsigned n : {1u,2u,4u,5u,7u,8u,9u,12u,16u,17u,32u,33u,64u,65u,128u,256u,512u,1024u}) {
        if (n > cap) continue;
        const bool direct_gemv = n <= 2 && rows >= 16 && rows <= 640 &&
                                 cols >= 1024 && cols <= 4096 && cols%64 == 0;
        const bool split = n <= 32 && rows <= 640 && cols%64 == 0 && !direct_gemv;
        if (split || direct_gemv) std::fill_n(ws.p,ws.size,0);
        CHECK(test_projection(w,x.p,ref.p,n,work,false));
        CHECK(test_projection(w,x.p,got.p,n,work,true,precise));
        gpu(cudaDeviceSynchronize());
        std::printf("Exact rows=%u cols=%u n=%u",rows,cols,n);
        const Error error(ref.p,got.p,n*rows);
        CHECK(error.max_rel_err < (precise ? 1e-4 : 0.01));
        CHECK(error.cosine_sim >= (precise ? 0.99999999 : 0.9999));
        // Force S=1 for an exact comparison with the original token tile.
        // Cover both halves, including a one-token tail and partial M/K tiles.
        if ((n == 17 || n == 32) && cols%64 == 0 && rows > 8) {
            Buffer<float> joined(n*rows), halves(32*rows);
            CHECK(test_projection(w,x.p,joined.p,n,{},true,precise));
            CHECK(test_projection(w,x.p,halves.p,16,{},true,precise));
            CHECK(test_projection(w,x.p+16*cols,halves.p+16*rows,16,{},true,precise));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(joined.p,halves.p,n*rows*sizeof(float)));
            if (rows == 256 && cols == 2560) {
                CHECK(test_split_batch(n,w,x.p,halves.p));
                gpu(cudaDeviceSynchronize());
                for (unsigned r = 0; r < n; ++r)
                    for (unsigned h = 0; h < 2; ++h)
                        CHECK(!std::memcmp(joined.p+r*rows+48*h,halves.p+48*(h*n+r),48*sizeof(float)));
            }
        }
        if (direct_gemv) CHECK(std::all_of(ws.p,ws.p+ws.size,[](uint8_t x){ return !x; }));
        if ((rows == 320 && n == 4) || (precise && (n == 8 || n == 16))) {
            // Empty scratch forces S=1 with null partials and counters for
            // <4,true> and the two-limb <8> router.
            std::fill_n(got.p,n*rows,0.f);
            CHECK(test_projection(w,x.p,got.p,n,{},true,precise));
            gpu(cudaDeviceSynchronize());
            const Error direct(ref.p,got.p,n*rows);
            CHECK(direct.max_rel_err < (precise ? 1e-4 : 0.01));
            CHECK(direct.cosine_sim >= (precise ? 0.99999999 : 0.9999));
            if (!precise) {
                // <8,true> must produce identical leading columns at S=1.
                Buffer<float> wide(8*rows);
                CHECK(test_projection(w,x.p,wide.p,8,{},true,false));
                gpu(cudaDeviceSynchronize());
                CHECK(!std::memcmp(got.p,wide.p,n*rows*sizeof(float)));
            }
        }
        if (split) {
            // The last CTA must retire every counter on the same stream.
            CHECK(std::all_of(ws.p,ws.p+4096,[](uint8_t x){ return !x; }));
            CHECK(std::any_of(ws.p+4096,ws.p+ws.size,[](uint8_t x){ return x; }));
            if (!precise && n == 7 && rows == 320) {
                // Counters fit but two full partial planes do not. No writes
                // beyond the counters are legal, including into the guard.
                std::fill_n(ws.p,ws.size,0xa5);
                const Workspace tiny{ws.p,4096+16,nullptr};
                CHECK(test_projection(w,x.p,got.p,n,tiny,true));
                gpu(cudaDeviceSynchronize());
                CHECK(std::all_of(ws.p+4096,ws.p+ws.size,[](uint8_t x){ return x == 0xa5; }));
                const Error fallback(ref.p,got.p,n*rows);
                CHECK(fallback.max_rel_err < 0.01 && fallback.cosine_sim >= 0.9999);
            }
        }
    }
}

// Compare the full-tile specialization with the guarded kernel. Dropping
// one token forces the latter without changing any other dot product.
void prefill_tile_parity(unsigned rows,unsigned cols,bool precise) {
    constexpr unsigned n = 4096;
    Buffer<uint16_t> weights(rows*cols);
    Buffer<float> x(n*cols), ref(n*rows), got(n*rows);
    Buffer<uint8_t> ws(mib);
    const Workspace work{ws.p,ws.size,nullptr};
    const Tensor w{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,rows,cols};
    randomize(x.p,x.size);
    for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*sample());
    CHECK(test_projection(w,x.p,ref.p,n-1,work,true,precise));
    CHECK(test_projection(w,x.p,got.p,n,work,true,precise));
    gpu(cudaDeviceSynchronize());
    CHECK(!std::memcmp(ref.p,got.p,(n-1)*rows*sizeof(float)));
}

void prefill_projection(unsigned rows,unsigned cols,bool swiglu = false) {
    const bool down = rows == 320 && cols == 10240;
    const unsigned cap = down || rows == 48 ? 4096 : 2048;
    Buffer<uint16_t> weights(rows*cols);
    Buffer<float> x(cap*cols), ref(cap*rows), got(cap*rows);
    Buffer<float> gate_ref(swiglu ? ref.size : 1), gate_got(gate_ref.size);
    Buffer<uint8_t> ws(down ? 16*mib : mib);
    const Workspace work{ws.p,ws.size,nullptr};
    Tensor w{{},reinterpret_cast<uint8_t*>(weights.p),Dtype::Bf16,rows,cols};
    randomize(x.p,x.size);
    for (unsigned n : {426u,512u,890u,2048u,4096u}) {
        if (n > cap || (!down && (n == 426 || n == 890))) continue;
        auto project = [&](float* expected,float* actual) {
            for (size_t i = 0; i < weights.size; ++i) weights[i] = quant::to_bf16(.03f*sample());
            CHECK(test_projection(w,x.p,expected,n,work,false));
            CHECK(test_projection(w,x.p,actual,n,work,true));
            gpu(cudaDeviceSynchronize());
            std::printf("Prefill BF16 rows=%u cols=%u n=%u",rows,cols,n);
            const Error error(expected,actual,n*rows);
            CHECK(error.max_rel_err < 0.01 && error.cosine_sim >= 0.9999);
        };
        project(ref.p,got.p);
        if (down) {
            // Compare against the same BF16 MMA with no partial workspace.
            CHECK(test_projection(w,x.p,ref.p,n,{},true));
            gpu(cudaDeviceSynchronize());
            const Error split_error(ref.p,got.p,n*rows);
            CHECK(split_error.max_rel_err <= 0.002 && split_error.cosine_sim >= 0.999998);
            std::fill_n(ws.p,ws.size,0xa5);
            CHECK(test_projection(w,x.p,ref.p,n,work,true));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(ref.p,got.p,n*rows*sizeof(float)));
            if (n == 426) CHECK(std::any_of(ws.p+4096,ws.p+ws.size,[](uint8_t b){ return b != 0xa5; }));
            for (auto lease : {Workspace{},work}) {
                CHECK(test_hc_down(w,x.p,ref.p,got.p,n,lease));
                gpu(cudaDeviceSynchronize());
                CHECK(!std::memcmp(ref.p,got.p,n*rows*sizeof(float)));
            }
        }
        if (swiglu) {
            project(gate_ref.p,gate_got.p);
            for (unsigned i = 0; i < n*rows; ++i) {
                ref[i] *= gate_ref[i]*sigmoid(gate_ref[i]);
                got[i] *= gate_got[i]*sigmoid(gate_got[i]);
            }
            std::printf("Prefill SwiGLU n=%u",n);
            const Error error(ref.p,got.p,n*rows);
            CHECK(error.max_rel_err < 0.02 && error.cosine_sim >= 0.9999);
        }
    }
}

void shared_expert_parity(unsigned rows,unsigned cols) {
    const unsigned cap = rows == 640 && cols == 2560 ? 1152 : 32;
    Buffer<uint16_t> wg(rows*cols), wu(rows*cols), wr(cols);
    Buffer<float> x(cap*cols), gate_ref(cap*rows), up_ref(cap*rows), out_ref(cap*rows), out_got(cap*rows);
    Buffer<float> scale_ref(cap), scale_got(cap);
    Buffer<uint8_t> ws(4*mib);
    randomize(x.p,x.size);
    for (size_t i = 0; i < wg.size; ++i) {
        wg[i] = quant::to_bf16(.03f*sample());
        wu[i] = quant::to_bf16(.03f*sample());
    }
    for (size_t i = 0; i < wr.size; ++i) wr[i] = quant::to_bf16(.03f*sample());
    Tensor tg{{},reinterpret_cast<uint8_t*>(wg.p),Dtype::Bf16,rows,cols};
    Tensor tu{{},reinterpret_cast<uint8_t*>(wu.p),Dtype::Bf16,rows,cols};
    Tensor tr{{},reinterpret_cast<uint8_t*>(wr.p),Dtype::Bf16,1,cols};
    const Workspace work{ws.p,ws.size,nullptr};
    for (unsigned n : {1u,2u,4u,5u,7u,8u,9u,12u,16u,17u,24u,32u,426u,890u,1025u,1152u}) {
        if (n > cap) continue;
        CHECK(test_projection(tg,x.p,gate_ref.p,n,{},false));
        CHECK(test_projection(tu,x.p,up_ref.p,n,{},false));
        CHECK(test_projection(tr,x.p,scale_ref.p,n,{},false));
        gpu(cudaDeviceSynchronize());
        std::fill_n(ws.p,ws.size,0);
        CHECK(test_shared_gate_up_swiglu(tg,tu,tr,x.p,out_got.p,scale_got.p,n,work));
        gpu(cudaDeviceSynchronize());
        for (unsigned i = 0; i < n*rows; ++i) {
            const float g = gate_ref[i];
            out_ref[i] = g*sigmoid(g)*up_ref[i];
        }
        std::printf("SharedGateUpTC rows=%u cols=%u n=%u",rows,cols,n);
        const Error eo(out_ref.p,out_got.p,n*rows);
        CHECK(eo.max_rel_err < 0.02 && eo.cosine_sim >= 0.9999);
        std::printf("SharedGateUpTC scale rows=%u cols=%u n=%u",rows,cols,n);
        const Error es(scale_ref.p,scale_got.p,n);
        CHECK((es.max_rel_err < 1e-4 || es.max_abs_err < 1e-5) && es.cosine_sim >= 0.999999);
        CHECK(std::all_of(ws.p,ws.p+4096,[](uint8_t b){ return !b; }));
        if (n <= 32 && rows == 640 && cols == 2560)
            CHECK(std::any_of(ws.p+4096,ws.p+ws.size,[](uint8_t b){ return b != 0; }));
        if (n == 4 || n == 7 || n == 16) {
            // Empty scratch forces S=1 direct path with zero workspace writes.
            std::fill_n(out_got.p,n*rows,0.f);
            std::fill_n(scale_got.p,n,0.f);
            CHECK(test_shared_gate_up_swiglu(tg,tu,tr,x.p,out_got.p,scale_got.p,n,{}));
            gpu(cudaDeviceSynchronize());
            std::printf("SharedGateUpTC(S=1) rows=%u cols=%u n=%u",rows,cols,n);
            const Error e1(out_ref.p,out_got.p,n*rows);
            CHECK(e1.max_rel_err < 0.02 && e1.cosine_sim >= 0.9999);
            std::printf("SharedGateUpTC(S=1) scale rows=%u cols=%u n=%u",rows,cols,n);
            const Error s1(scale_ref.p,scale_got.p,n);
            CHECK((s1.max_rel_err < 1e-4 || s1.max_abs_err < 1e-5) && s1.cosine_sim >= 0.999999);
            if (n == 4) {
                Buffer<float> wide(8*rows), wide_s(8);
                CHECK(test_shared_gate_up_swiglu(tg,tu,tr,x.p,wide.p,wide_s.p,8,{}));
                gpu(cudaDeviceSynchronize());
                CHECK(!std::memcmp(out_got.p,wide.p,n*rows*sizeof(float)));
                CHECK(!std::memcmp(scale_got.p,wide_s.p,n*sizeof(float)));
            }
        }
    }
}

template<class P> void attention_parity() {
    constexpr unsigned cap = 512, width = q_heads*head_dim;
    constexpr unsigned selected = index_top_k*pool_ratio, longest = 65536;
    constexpr unsigned page_offset = 3, max_length = 98304;
    // Sparse cases touch the first selected tokens and the final page.
    Buffer<P> pages(selected/page_tokens+1);
    Buffer<uint8_t*> map(page_offset+max_length/page_tokens);
    Buffer<BatchRow> meta(cap);
    Buffer<Selection> groups(cap*index_top_k);
    Buffer<float> q(cap*width), gate(q.size), ref(q.size), got(q.size);
    randomize(q.p,q.size);
    randomize(gate.p,gate.size);
    RawKeys ring{};
    RhtKvPolicy policy{};
    if constexpr (std::is_same_v<P,Bf16Page>) policy.kv_format = KvFormat::Bf16;
    else CHECK(rotate_v(policy));
    for (unsigned i = 0; i < pages.size; ++i)
        map[i] = reinterpret_cast<uint8_t*>(pages.p+i);
    for (unsigned i = 0; i < selected+page_tokens; ++i) {
        float k[kv_heads*head_dim], v[kv_heads*head_dim], index[index_dim];
        randomize(k,std::size(k));
        randomize(v,std::size(v));
        randomize(index,index_dim);
        CHECK(append_qsa(pages[i/page_tokens],ring,i,k,v,index));
    }
    for (unsigned i = 0; i < cap; ++i) meta[i].pages = map.p;
    for (unsigned len : {64u,512u}) for (unsigned n : {64u,512u}) {
        for (unsigned i = 0; i < n; ++i) {
            // Cross page tables mid-tile and include a sub-pool tail.
            const bool second = n == 64 && i%16 >= 7;
            meta[i].pages = map.p+unsigned(second);
            meta[i].pos = second ? i%16-7 : len-1;
        }
        gpu(launch_attention(meta.p,n,0,groups.p,q.p,ref.p,gate.p,policy,nullptr,false));
        gpu(launch_attention(meta.p,n,0,groups.p,q.p,got.p,gate.p,policy,nullptr,true));
        gpu(cudaDeviceSynchronize());
        std::printf("GQA %s n=%u kv_len=%u",rotate_v(policy) ? "RHT" : "BF16",n,len);
        CHECK(Error(ref.p,got.p,n*width).max_rel_err < .02);
    }
    for (unsigned i = 0; i < cap; ++i) meta[i].pages = map.p;
    for (unsigned len : {64u,512u,16384u,longest}) {
        const bool sparse = len > selected;
        if (sparse)
            map[len/page_tokens-1] = reinterpret_cast<uint8_t*>(pages.p+selected/page_tokens);
        for (unsigned r = 0; r < cap; ++r) {
            // Keep causal tails in the mapped page. Its first complete pool
            // is always visible, even to the shortest row.
            meta[r].pos = len-1-(sparse ? r%(page_tokens/2) : 0);
            if (!sparse) continue;
            for (unsigned i = 0; i < index_top_k; ++i) {
                // Break reuse at isolated tiles, including the first and last.
                const bool replace = (r%2) && i == (r%4 == 1 ? 4*(r/2) : index_top_k-1);
                groups[r*index_top_k+i].group = replace ? (len-page_tokens)/pool_ratio : i;
            }
        }
        // Exercise both CTA sizes and an unpaired final query.
        for (unsigned n : {16u,17u,64u,109u,cap}) {
            gpu(launch_attention(meta.p,n,0,groups.p,q.p,ref.p,gate.p,policy,nullptr,false));
            gpu(launch_attention(meta.p,n,0,groups.p,q.p,got.p,gate.p,policy,nullptr,true));
            gpu(cudaDeviceSynchronize());
            std::printf("%s GQA %s n=%u kv_len=%u",sparse ? "Sparse" : "Dense",
                        rotate_v(policy) ? "RHT" : "BF16",n,len);
            const Error error(ref.p,got.p,n*width);
            CHECK(error.max_rel_err < .01 && error.cosine_sim >= .99999);
            if (sparse) CHECK(error.max_abs_err < 1e-3);
        }
    }
    // Repeat the keys but zero V after the first period. The numerator is
    // unchanged and the denominator scales by the number of periods.
    Buffer<P> silent(selected/page_tokens);
    for (unsigned i = 0; i < silent.size; ++i) {
        silent[i] = pages[i];
        for (auto& plane : silent[i].v) std::memset(plane.data,0,sizeof(plane.data));
    }
    // Shift every chunk pointer independently of the absolute KV positions.
    constexpr unsigned batch = 65, start = 11;
    auto* rows = meta.p+start;
    auto* table = map.p+page_offset;
    auto* selections = groups.p+start*index_top_k;
    auto* query = q.p+start*width;
    auto* gates = gate.p+start*width;
    auto* expected = ref.p+start*width;
    auto* actual = got.p+start*width;
    for (unsigned r = 0; r < batch; ++r) rows[r].pages = table;
    rows[0].start = start;
    rows[0].count = batch;
    // Shift each sparse period by a page so dropping the window base
    // cannot silently fetch the same keys from an earlier window.
    auto map_sparse = [&](unsigned len) {
        constexpr unsigned period = selected/page_tokens;
        for (unsigned i = 0; i < len/page_tokens; ++i)
            table[i] = reinterpret_cast<uint8_t*>(pages.p+(i+i/period)%period);
    };
    for (unsigned len : {16384u,65536u}) {
        for (unsigned i = 0; i < len/page_tokens; ++i)
            table[i] = reinterpret_cast<uint8_t*>(pages.p+i%(selected/page_tokens));
        for (unsigned r = 0; r < batch; ++r) rows[r].pos = selected-1;
        gpu(launch_attention(rows,batch,0,selections,query,expected,gates,policy,nullptr,false));
        gpu(cudaDeviceSynchronize());
        for (unsigned i = selected/page_tokens; i < len/page_tokens; ++i)
            table[i] = reinterpret_cast<uint8_t*>(silent.p+i%silent.size);
        for (unsigned i = 0; i < batch*width; ++i) expected[i] *= float(selected)/len;
        for (unsigned r = 0; r < batch; ++r) rows[r].pos = len-1;
        gpu(test_q16(rows,batch,nullptr,query,actual,gates,policy));
        gpu(cudaDeviceSynchronize());
        std::printf("Full Q16 %s len=%u",rotate_v(policy) ? "RHT" : "BF16",len);
        CHECK(Error(expected,actual,batch*width).max_rel_err < .02);

        map_sparse(len);
        // Interleave unique selections across the entire context. Vary rank,
        // overlap and causal tails, including rows with empty early windows.
        for (unsigned r = 0; r < batch; ++r) {
            rows[r].pos = len-batch+r;
            const unsigned pools = (rows[r].pos+1)/pool_ratio;
            for (unsigned j = 0; j < index_top_k; ++j) {
                const unsigned i = (j*37+r)%index_top_k;
                selections[r*index_top_k+j].group = (r < 16 || r%5 == 0) ? pools-index_top_k+i :
                    (i*(pools/index_top_k)+r%3)%pools;
            }
        }
        gpu(launch_attention(rows,batch,0,selections,query,expected,gates,policy,nullptr,false));
        gpu(launch_attention(rows,batch,0,selections,query,actual,gates,policy,nullptr,
                             nullptr,0,true,true));
        gpu(cudaDeviceSynchronize());
        std::printf("Sparse Q16 %s len=%u",rotate_v(policy) ? "RHT" : "BF16",len);
        const Error error(expected,actual,batch*width);
        CHECK(error.max_abs_err < 1e-3 && error.cosine_sim > .99999);
    }
    // Cross the top-K cutoff and a window boundary within one CTA. At 96K
    // select only the first and last pools' neighborhoods, leaving holes.
    constexpr unsigned tail = 17;
    map_sparse(max_length);
    rows[0].count = tail;
    for (unsigned end : {selected+10,16384u+9,max_length}) {
        for (unsigned r = 0; r < tail; ++r) {
            rows[r].pos = end-tail+r;
            const unsigned pools = (rows[r].pos+1)/pool_ratio;
            for (unsigned j = 0; j < index_top_k; ++j)
                selections[r*index_top_k+j].group =
                    pools <= index_top_k || j < index_top_k/2 ? j : pools-index_top_k+j;
        }
        gpu(launch_attention(rows,tail,0,selections,query,expected,gates,policy,nullptr,false));
        gpu(test_q16(rows,tail,selections,query,actual,gates,policy));
        gpu(cudaDeviceSynchronize());
        std::printf("Offset Q16 %s end=%u",rotate_v(policy) ? "RHT" : "BF16",end);
        const Error error(expected,actual,tail*width);
        CHECK(error.max_abs_err < 1e-3 && error.cosine_sim > .99999);
    }
}

void count_and_selection_parity() {
    Buffer<Route> routes(4096*top_k);
    Buffer<unsigned> total(1);
    Buffer<float> masks(64*16);
    for (unsigned n : {1u,16u,32u,33u,64u,65u,129u,4095u,4096u}) {
        for (unsigned stride : {0u,1u,29u}) {
            bool seen[experts]{};
            for (unsigned j = 0; j < n*top_k; ++j) {
                const unsigned id = (511+stride*(j/top_k)+j%top_k)%experts;
                routes[j].expert = id;
                seen[id] = true;
            }
            CHECK(test_count_experts(routes.p,n,total.p,masks.p));
            gpu(cudaDeviceSynchronize());
            CHECK(total[0] == unsigned(std::count(seen,seen+experts,true)));
        }
    }
    Buffer<BatchRow> row(1);
    Buffer<float> scores(context/pool_ratio);
    Buffer<Selection> out(strict_index_top_k);
    for (unsigned k : {index_top_k,strict_index_top_k}) {
        for (unsigned n : {k+1,k+257,context/pool_ratio}) for (unsigned bins : {1u,7u,997u}) {
            row[0].pos = n*pool_ratio-1;
            std::vector<unsigned> ids(n);
            for (unsigned i = 0; i < n; ++i) {
                ids[i] = i;
                scores[i] = float((i*131u)%bins)/bins;
            }
            CHECK(test_select(row.p,scores.p,out.p,k));
            gpu(cudaDeviceSynchronize());
            std::stable_sort(ids.begin(),ids.end(),[&](unsigned a,unsigned b){ return scores[a] > scores[b]; });
            std::sort(ids.begin(),ids.begin()+k);
            for (unsigned i = 0; i < k; ++i)
                CHECK(out[i].group == ids[i] && out[i].score == scores[ids[i]]);
        }
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<class P> void score_r32_parity() {
    constexpr unsigned stride = context/pool_ratio;
    for (unsigned groups : {512u,517u,1024u,2048u,4096u}) {
        Buffer<P> pages((groups+15)/16);
        Buffer<uint8_t*> map(pages.size), other(pages.size);
        for (unsigned i = 0; i < pages.size; ++i) {
            map[i] = reinterpret_cast<uint8_t*>(pages.p+i);
            for (auto& key : pages[i].pooled) randomize(key,index_dim);
        }
        std::reverse_copy(map.p,map.p+map.size,other.p);
        for (unsigned n : {256u,289u,512u}) {
            Buffer<BatchRow> meta(n);
            Buffer<float> index(n*5*index_dim), ref(n*stride), got(n*stride);
            randomize(index.p,index.size);
            for (unsigned r = 0; r < n; ++r) {
                meta[r].pages = map.p;
                meta[r].pos = (r%13 == 7 ? index_top_k : groups-r%5)*pool_ratio-1;
            }
            // Exercise both fallback causes in adjacent 16-row tiles.
            meta[32].pages = other.p;
            meta[48].branches = map[0];
            meta[48].cut = meta[48].pos-3;
            CHECK(test_score_r32(meta.p,index.p,ref.p,got.p,groups,n,std::is_same_v<P,Bf16Page>));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(ref.p,got.p,ref.size*sizeof(float)));
            for (unsigned r = 0; r < n; ++r) {
                const unsigned end = (meta[r].pos+1)/pool_ratio;
                for (unsigned g = 0; g < groups; ++g) {
                    const float v = got[r*stride+g];
                    CHECK(std::isfinite(v));
                    if (end <= index_top_k || g >= end) CHECK(v == 0.f);
                }
            }
        }
    }
}

void select_512_parity() {
    constexpr unsigned stride = context/pool_ratio, n = 4;
    Buffer<BatchRow> meta(n);
    Buffer<float> scores(n*stride+1);
    for (unsigned groups : {8193u,10000u,12288u,16384u,27631u}) {
        for (unsigned r = 0; r < n; ++r) meta[r].pos = groups*pool_ratio-1;
        for (unsigned shift : {0u,1u}) {
            float* src = scores.p+shift;
            for (unsigned i = 0; i < groups; ++i) {
                src[i] = 1.f;
                src[stride+i] = float((131*i)%11);
                src[2*stride+i] = sample();
                src[3*stride+i] = i%37 ? -1.f : 2.f;
            }
            for (unsigned k : {index_top_k,strict_index_top_k}) {
                Buffer<Selection> ref(n*k), got(n*k);
                CHECK(test_select_512(meta.p,src,ref.p,got.p,n,k,groups));
                gpu(cudaDeviceSynchronize());
                for (unsigned i = 0; i < n*k; ++i) {
                    CHECK(ref[i].group == got[i].group && ref[i].score == got[i].score);
                    if (i%k) CHECK(got[i-1].group < got[i].group);
                    if (i < k) CHECK(got[i].group == i);
                }
            }
        }
    }
}

#endif
void index_parity(unsigned groups) {
    constexpr unsigned stride = context/pool_ratio;
    Buffer<QsaPage> pages((groups*pool_ratio+page_tokens-1)/page_tokens);
    Buffer<uint8_t*> map(pages.size);
    for (unsigned i = 0; i < pages.size; ++i) {
        map[i] = reinterpret_cast<uint8_t*>(pages.p+i);
        for (auto& key : pages[i].pooled) randomize(key,index_dim);
    }
    Buffer<uint8_t*> other(map.size);
    std::reverse_copy(map.p,map.p+map.size,other.p);
    for (unsigned n : {16u,19u,32u,64u,128u,256u}) {
        Buffer<BatchRow> meta(n);
        Buffer<float> index(n*5*index_dim), ref(n*stride), got(n*stride);
        randomize(index.p,index.size);
        for (unsigned r = 0; r < n; ++r) {
            meta[r].pages = map.p;
            meta[r].pos = groups*pool_ratio-1-r;
        }
        // Force scalar scoring in every 16-row tile, alternating the two causes.
        const bool fallback = n == 32 || n == 128;
        if (fallback) {
            for (unsigned r = 0; r < n; r += 32) {
                meta[r+3].pages = other.p;
                meta[r+17].branches = map[0];
                meta[r+17].cut = meta[r+17].pos-3;
            }
        }
        if (n == 19) meta[18].pos = index_top_k*pool_ratio-1;
        CHECK(test_scores(meta.p,index.p,ref.p,groups,n,false));
        CHECK(test_scores(meta.p,index.p,got.p,groups,n,true));
        gpu(cudaDeviceSynchronize());
        std::printf("Indexer groups=%u n=%u",groups,n);
        const Error error(ref.p,got.p,ref.size);
        CHECK(error.max_rel_err < .01 && error.cosine_sim >= .99999);
        if (fallback) CHECK(error.max_abs_err == 0);
        if (n == 128) {
            // Also exercise PageLog2=0 above the four-page dispatch threshold.
            Buffer<float> single(n*stride);
            CHECK(test_scores(meta.p,index.p,single.p,groups,n,true,true));
            gpu(cudaDeviceSynchronize());
            CHECK(std::equal(ref.p,ref.p+ref.size,single.p));
        }
        for (unsigned r = 0; r < n; ++r) {
            const unsigned end = (meta[r].pos+1)/pool_ratio;
            const unsigned active = end > index_top_k ? end : 0;
            CHECK(std::all_of(got.p+r*stride+active,got.p+(r+1)*stride,
                              [](float v){ return v == 0.f; }));
        }
    }
}

void index_parity() {
    // One through four active pages in the last four-page tile.
    for (unsigned tail : {19u,35u,51u,67u}) index_parity(index_top_k+tail);
}

struct Packed {
    fitq10::Sm80Weight w{};
    Buffer<uint8_t> data;
    Packed(unsigned rows,unsigned cols,unsigned rotation = 1,fitq10::Code code = fitq10::Code::t4,
           unsigned rot_out = 1)
        : data(fitq10::Sm80Chunk128x64{rows,cols,code}.bytes()+2*rows+
               (rotation > 1 ? 4*ceil_div(cols,32) : 0)+(rot_out > 1 ? 4*ceil_div(rows,32) : 0)) {
        w.layout = {rows,cols,code};
        w.rot_in = rotation;
        w.rot_out = rot_out;
        init(rows,cols,code);
    }
    Packed(unsigned rows,unsigned cols,fitq10::Code code)
        : Packed(rows,cols,1,code,128) {}
    void init(unsigned rows,unsigned cols,fitq10::Code code) {
        w.g = 1.f/32768;
        w.data = data.p;
        CHECK(data.size == w.bytes());
        std::mt19937 rng(rows+unsigned(code));
        for (size_t i = 0; i < w.layout.bytes(); ++i) data[i] = uint8_t(rng());
        for (size_t i = w.in_offset(); i < w.out_offset(); ++i) data[i] = uint8_t(rng());
        for (size_t i = w.out_offset(); i < data.size; ++i) data[i] = uint8_t(rng());
        (void)cols;
        for (unsigned r = 0; r < rows; ++r)
            quant::store16(data.p+w.layout.bytes()+2*r,0x3c00); // FP16 1
    }
};

__global__ void compare_routes(const Route* ref,const Route* got,unsigned count,unsigned* mismatch) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    const Route a = ref[i], b = got[i];
    if (a.row != b.row || a.expert != b.expert || a.output_order != b.output_order ||
        __float_as_uint(a.weight) != __float_as_uint(b.weight)) atomicMin(mismatch,i);
}

void router_parity() {
    constexpr unsigned rows = 4096;
    Buffer<float> logits(rows*experts);
    Buffer<Route> ref(rows*top_k), got(rows*top_k);
    Buffer<unsigned> mismatch(rows);
    std::fill_n(mismatch.p,rows,UINT32_MAX);
    // Preserve the original 33-row fixture and RNG sequence for later tests.
    randomize(logits.p,33*experts,20.f);
    std::mt19937 rng(0x35c);
    for (size_t i = 33*experts; i < logits.size; ++i)
        logits[i] = std::uniform_real_distribution<float>(-100.f,100.f)(rng);
    std::fill_n(logits.p,experts,0.f);
    for (unsigned i = 0; i < experts; ++i) logits[experts+i] = float(i%17);
    std::fill_n(logits.p+33*experts,experts,-INFINITY);
    logits[34*experts] = NAN;
    logits[35*experts] = INFINITY;

    // The legacy shuffle reference is row-local, independent of grid size.
    router_topk_kernel<experts,top_k,false><<<rows,128>>>(logits.p,ref.p);
    gpu(cudaGetLastError());
    for (unsigned n = 1; n <= rows; ++n) {
        gpu(cudaMemsetAsync(got.p,0xff,n*top_k*sizeof(Route)));
        gpu(launch_route(logits.p,got.p,n,nullptr));
        compare_routes<<<ceil_div(n*top_k,256),256>>>(ref.p,got.p,n*top_k,mismatch.p+n-1);
        gpu(cudaGetLastError());
    }
    gpu(cudaDeviceSynchronize());
    for (unsigned n = 1; n <= rows; ++n) {
        if (mismatch[n-1] != UINT32_MAX) {
            std::fprintf(stderr,"Router mismatch at n=%u, route=%u\n",n,mismatch[n-1]);
            std::exit(1);
        }
    }
    for (unsigned r : {0u,1u,2u,33u,34u,35u}) {
        gpu(test_forward_route(logits.p+r*experts,got.p));
        gpu(cudaDeviceSynchronize());
        for (unsigned i = 0; i < top_k; ++i) {
            Route expected = ref[r*top_k+i];
            expected.row = 0;
            expected.output_order = i;
            CHECK(!std::memcmp(&got[i],&expected,sizeof(Route)));
        }
    }
    std::puts("Router bit parity for rows 1..4096 PASSED");
}

void store_kv_tiny_parity() {
    Buffer<QsaPage> pages(2);
    Buffer<uint8_t*> map(2);
    Buffer<BatchRow> meta(2);
    constexpr unsigned row = page_tokens-1;
    for (unsigned i = 0; i < 2; ++i) {
        map[i] = reinterpret_cast<uint8_t*>(pages.p+i);
        meta[i].pages = map.p+i;
        meta[i].pos = row;
    }
    Buffer<float> k(kv_heads*head_dim), v(k.size);
    enum Case { Ordinary, Shift, Zero, NanKey, NanValue, Underflow };
    for (bool rot : {false,true}) {
        for (Case mode : {Ordinary,Shift,Zero,NanKey,NanValue,Underflow}) {
            // Keep the second head valid to check isolation on rejection.
            for (unsigned i = 0; i < k.size; ++i) {
                k[i] = float(int(i%37)-18)/17.f;
                v[i] = float(int(i%43)-21)/13.f;
            }
            if (mode == Shift) {
                k[head_dim-1] = 0x1p120f;
                v[0] = -0x1p119f;
            }
            if (mode == Zero) {
                std::fill_n(k.p,head_dim,0.f);
                std::fill_n(v.p,head_dim,0.f);
            }
            if (mode == NanKey) k[0] = NAN;
            if (mode == NanValue) v[head_dim-1] = NAN;
            if (mode == Underflow) {
                std::fill_n(v.p,head_dim,0.f);
                v[3] = 0x1p-144f; // nonzero even after rotation, scale rounds to zero
            }
            for (unsigned i = 0; i < 2; ++i) pages[i] = QsaPage{};
            for (unsigned i = 0; i < 2; ++i) pages[i].k[0].scale[row] = 2.f;
            CHECK(test_store_kv_tiny(meta.p,k.p,v.p,rot));
            gpu(cudaDeviceSynchronize());
            if (mode == NanKey || mode == NanValue || mode == Underflow) {
                // The reference may publish K codes before rejecting V.
                // Only the zero K scale is defined for an invalid pair.
                for (unsigned i = 0; i < 2; ++i)
                    CHECK(quant::bits(pages[i].k[0].scale[row]) == 0);
                CHECK(!std::memcmp(&pages[0].k[1],&pages[1].k[1],sizeof(QsaPlane)));
                CHECK(!std::memcmp(&pages[0].v[1],&pages[1].v[1],sizeof(QsaPlane)));
            } else {
                CHECK(pages[0].k[0].scale[row] > 0.f);
                if (mode == Zero)
                    CHECK(pages[0].k[0].scale[row] == 1.f && pages[0].v[0].scale[row] == 1.f);
                CHECK(!std::memcmp(pages.p,pages.p+1,sizeof(QsaPage)));
            }
        }
    }
}

void hc_down_finish16_parity() {
    constexpr unsigned rank = 320, splits = 16;
    for (unsigned n : {1u,3u}) {
        for (unsigned stride : {rank,rank+4}) {
            Buffer<float> part(splits*n*stride), low(2*n*rank), inject(2*n*4);
            for (unsigned i = 0; i < part.size; ++i)
                part[i] = float(int(i%101)-50)/31.f;
            std::fill_n(low.p+n*rank,n*rank,NAN);
            if (stride > rank) std::fill_n(inject.p+n*4,n*4,NAN);
            CHECK(test_hc_down_finish16(part.p,low.p,inject.p,n,stride));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(low.p,low.p+n*rank,n*rank*sizeof(float)));
            CHECK(!std::memcmp(inject.p,inject.p+n*4,n*4*sizeof(float)));
        }
    }
}

#if HDLAB_FAST_FMAD
void qsa_norm_rope_parity() {
    constexpr unsigned qcols = q_heads*head_dim, kcols = kv_heads*head_dim, stride = 5*index_dim;
    std::mt19937 rng(0x38c);
    auto fill = [&](auto& buf) {
        for (size_t i = 0; i < buf.size; ++i)
            buf[i] = std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    };
    for (bool direct : {false,true})
    for (bool bf : {false,true})
    for (unsigned n : {1u,7u,32u,64u,128u}) {
        const unsigned heads = direct && n == 7 ? q_heads : 1;
        Buffer<float> qw(heads*head_dim), kw(head_dim), iw(index_dim);
        Buffer<uint16_t> qb(qw.size), kb(kw.size), ib(iw.size);
        auto weight = [&](Buffer<float>& w,Buffer<uint16_t>& packed) -> Tensor {
            fill(w);
            for (size_t i = 0; i < w.size; ++i) packed[i] = quant::to_bf16(w[i]);
            const auto* raw = bf ? reinterpret_cast<uint8_t*>(packed.p) : reinterpret_cast<uint8_t*>(w.p);
            return {{},raw,bf ? Dtype::Bf16 : Dtype::F32,1,unsigned(w.size)};
        };
        const Tensor qn = weight(qw,qb), kn = weight(kw,kb), inorm = weight(iw,ib);
        Buffer<BatchRow> meta(n);
        Buffer<float> qg(2*n*qcols), q(n*qcols), gate(q.size), k(n*kcols), index(n*stride);
        Buffer<float> fq(q.size), fg(q.size), fk(k.size), fi(index.size);
        fill(qg);
        fill(k);
        fill(index);
        for (unsigned r = 0; r < n; ++r) {
            const int32_t axes[] = {int32_t(200000+r),int32_t(r+7),int32_t(3*r+11)};
            meta[r].rotation = Mrope(axes[0],r%2 ? nullptr : axes);
        }
        std::copy_n(k.p,k.size,fk.p);
        std::copy_n(index.p,index.size,fi.p);
        std::vector<float> original(index.p,index.p+index.size);
        CHECK(test_qsa_norm_rope(n,meta.p,qg.p,q.p,gate.p,k.p,index.p,qn,kn,inorm,false,direct));
        CHECK(test_qsa_norm_rope(n,meta.p,qg.p,fq.p,fg.p,fk.p,fi.p,qn,kn,inorm,true,direct));
        gpu(cudaDeviceSynchronize());
        std::printf("QSA norm/RoPE n=%u direct=%d bf16=%d (Q, gate, K, index)\n",n,direct,bf);
        CHECK(Error(q.p,fq.p,q.size).cosine_sim >= .999999);
        CHECK(Error(gate.p,fg.p,gate.size).cosine_sim >= .999999);
        CHECK(!std::memcmp(gate.p,fg.p,gate.size*sizeof(float)));
        CHECK(Error(k.p,fk.p,k.size).cosine_sim >= .999999);
        CHECK(Error(index.p,fi.p,index.size).cosine_sim >= .999999);
        for (unsigned r = 0; r < n; ++r) {
            const unsigned tail = r*stride+4*index_dim;
            CHECK(!std::memcmp(original.data()+tail,fi.p+tail,index_dim*sizeof(float)));
        }
    }
}

void decode_bf16_parity() {
    Buffer<uint16_t> gate(shared_width*hidden), up(gate.size), down(gate.size),
                     router(experts*hidden), scalar(hidden);
    auto weight = [](Buffer<uint16_t>& data,unsigned cols) -> Tensor {
        for (size_t i = 0; i < data.size; ++i) data[i] = quant::to_bf16(.04f*sample());
        return {{},reinterpret_cast<uint8_t*>(data.p),Dtype::Bf16,unsigned(data.size/cols),cols};
    };
    Layer l{};
    l.shared_gate = weight(gate,hidden);
    l.shared_up = weight(up,hidden);
    l.shared_down = weight(down,shared_width);
    l.router = weight(router,hidden);
    l.shared_router = weight(scalar,hidden);
    for (unsigned n : {1u,2u,3u,4u}) {
        Buffer<float> x(n*hidden), activated(n*shared_width), y(n*hidden), scores(n*experts), scale(n);
        randomize(x.p,x.size);
        std::vector<float> a(activated.size), d(y.size), r(scores.size), s(n);
        for (unsigned t = 0; t < n; ++t) {
            const auto* row = x.p+t*hidden;
            for (unsigned j = 0; j < shared_width; ++j) {
                const float g = l.shared_gate.dot(row,j), u = l.shared_up.dot(row,j);
                a[t*shared_width+j] = g*sigmoid(g)*u;
            }
            for (unsigned j = 0; j < experts; ++j) r[t*experts+j] = l.router.dot(row,j);
            for (unsigned j = 0; j < hidden; ++j)
                d[t*hidden+j] = l.shared_down.dot(a.data()+t*shared_width,j);
            s[t] = l.shared_router.dot(row,0);
        }
        cudaStream_t st;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        CHECK(test_decode_bf16(st,l,n,x.p,activated.p,scores.p,scale.p,y.p));
        gpu(cudaStreamEndCapture(st,&graph));
        size_t nodes = 0;
        gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
        CHECK(nodes == 2u);
        gpu(cudaGraphInstantiate(&exec,graph,0));
        std::vector<float> first;
        for (unsigned pass = 0; pass < 3; ++pass) {
            for (auto* b : {&activated,&scores,&scale,&y})
                gpu(cudaMemsetAsync(b->p,255,b->size*sizeof(float),st));
            gpu(cudaGraphLaunch(exec,st));
            gpu(cudaStreamSynchronize(st));
            std::vector<float> got(activated.p,activated.p+activated.size);
            if (!pass) {
                std::printf("decode BF16 rows=%u gate, router, down\n",n);
                CHECK(Error(a.data(),got.data(),a.size()).cosine_sim >= .9999);
                CHECK(Error(r.data(),scores.p,r.size()).cosine_sim >= .9999);
                CHECK(Error(d.data(),y.p,d.size()).cosine_sim >= .9999);
                CHECK(Error(s.data(),scale.p,n).cosine_sim >= .9999);
            }
            got.insert(got.end(),scores.p,scores.p+scores.size);
            got.insert(got.end(),y.p,y.p+y.size);
            got.insert(got.end(),scale.p,scale.p+n);
            if (!pass) first = got;
            else CHECK(!std::memcmp(got.data(),first.data(),first.size()*sizeof(float)));
        }
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
        gpu(cudaStreamDestroy(st));
    }
}

void decode_fast_parity() {
    constexpr unsigned rank = 320, k = 6144;
    Packed gdn_weight(hidden,k,2048,fitq10::Code::t5,128);
    Buffer<uint16_t> up(4*hidden*rank), router(hidden);
    for (auto* w : {&up,&router})
        for (size_t i = 0; i < w->size; ++i) (*w)[i] = quant::to_bf16(.03f*sample());
    for (unsigned n : {1u,2u,3u,4u,7u,8u,16u,17u,32u}) {
        const unsigned size = n*hidden, h4 = 4*size, ch = n*channels;
        const unsigned rot = n == 7 ? 1 : n == 8 ? 64 : n == 16 ? 128 : n == 17 ? 256 : 512;
        Packed gate(2*expert_width,hidden,rot);
        Buffer<fitq10::ExpertDesc> table(1);
        table[0].gate_up = gate.w;
        Buffer<float> norm(2*h4), low(n*rank);
        Buffer<float> taps(4*channels), gdn_gain(128), recur(n*k), z(n*k);
        for (auto* b : {&norm,&low,&recur,&z}) randomize(b->p,b->size);
        const unsigned gates = n*gdn_heads;
        Buffer<float> state(4*ch+2*gates), initial(state.size), x(size), scale(n);
        Buffer<float> decay(gdn_heads), bias(gdn_heads);
        randomize(initial.p,initial.size);
        Buffer<BatchRow> meta(n);
        for (unsigned i = 0; i < n; ++i) {
            meta[i].start = i;
            meta[i].pos = 16+i;
            meta[i].count = 1;
            meta[i].state = reinterpret_cast<uint8_t*>(state.p+ch+i*3*channels);
        }
        Buffer<int8_t> routed(n*(hidden+8)), gdn(n*(k+8));
        auto rows = [n](int8_t* p,unsigned width) {
            return fitq10::sm80::RhtRows{p,reinterpret_cast<float*>(p+n*width),
                reinterpret_cast<int*>(p+n*width+4*n),width,n};
        };
        auto* packed = reinterpret_cast<uint16_t*>(norm.p+h4);
        DecodeFixture fixture{n,norm.p,x.p,low.p,scale.p,state.p,recur.p,z.p,up.p,router.p,packed,
            meta.p,vector_weight(taps),vector_weight(gdn_gain),gdn_weight.w,table.p,
            rows(routed.p,hidden),rows(gdn.p,k),state.p+4*ch,state.p+4*ch+gates,
            vector_weight(decay),vector_weight(bias)};
        cudaStream_t st;
        gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        auto submit = [&](bool candidate,bool serial = false) {
            gpu(cudaMemcpyAsync(state.p,initial.p,state.size*sizeof(float),cudaMemcpyDeviceToDevice,st));
            CHECK(test_decode_fast(fixture,st,candidate,serial));
        };
        auto packets = [&] {
            std::vector<uint8_t> bytes;
            auto append = [&](const void* p,size_t count) {
                const auto* b = static_cast<const uint8_t*>(p);
                bytes.insert(bytes.end(),b,b+count);
            };
            append(packed,size*sizeof(uint16_t));
            append(routed.p,routed.size);
            append(gdn.p,gdn.size);
            return bytes;
        };
        auto floats = [&] {
            std::vector<float> values;
            for (auto* b : {&state,&scale,&x})
                values.insert(values.end(),b->p,b->p+b->size);
            return values;
        };
        submit(false);
        gpu(cudaStreamSynchronize(st));
        const auto reference = floats();
        const auto expected = packets();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        submit(true);
        gpu(cudaStreamEndCapture(st,&graph));
        gpu(cudaGraphInstantiate(&exec,graph,0));
        std::vector<float> first;
        for (unsigned pass = 0; pass < 2; ++pass) {
            // Poison every output so a missing store cannot inherit the
            // reference or a previous replay. The graph resets ring state.
            const int fill = pass ? 0 : 255;
            for (auto* b : {&scale,&x})
                gpu(cudaMemsetAsync(b->p,fill,b->size*sizeof(float),st));
            gpu(cudaMemsetAsync(packed,fill,h4*sizeof(float),st));
            gpu(cudaMemsetAsync(routed.p,fill,routed.size,st));
            gpu(cudaMemsetAsync(gdn.p,fill,gdn.size,st));
            gpu(cudaGraphLaunch(exec,st));
            gpu(cudaStreamSynchronize(st));
            CHECK(packets() == expected);
            const auto got = floats();
            if (!pass) {
                size_t offset = 0;
                for (size_t count : {size_t(ch),size_t(3*ch),size_t(gates),size_t(gates),size_t(n),size_t(size)}) {
                    CHECK(Error(reference.data()+offset,got.data()+offset,count).cosine_sim >= .99999);
                    offset += count;
                }
                first = got;
            } else CHECK(!std::memcmp(first.data(),got.data(),got.size()*sizeof(float)));
        }
        gpu(cudaMemsetAsync(scale.p,0xff,n*sizeof(float),st));
        submit(true,true);
        gpu(cudaStreamSynchronize(st));
        CHECK(packets() == expected);
        CHECK(!std::memcmp(first.data(),floats().data(),first.size()*sizeof(float)));
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
        gpu(cudaStreamDestroy(st));
    }
}
#endif

#if HDLAB_FAST_FMAD
void gdn_rht128_parity() {
    constexpr unsigned k = 48*128, m = 128;
    Packed weight(m,k,128,fitq10::Code::plain8,128);
    for (unsigned n : {1u,33u,65u}) {
        const bool compact = n == 65;
        Buffer<float> gain(n == 33 ? k : 128), ref(n*k), recur(n*k), gate(n*k), y(n*m);
        const auto norm = vector_weight(gain);
        randomize(ref.p,ref.size);
        randomize(gate.p,gate.size);
        if (n > 1) std::fill_n(ref.p,k,0.f);
        if (compact) {
            auto* packed = reinterpret_cast<uint16_t*>(recur.p);
            for (size_t i = 0; i < ref.size; ++i) {
                packed[i] = quant::to_bf16(ref[i]);
                ref[i] = quant::from_bf16(packed[i]);
            }
        } else std::copy_n(ref.p,ref.size,recur.p);
        Buffer<int8_t> codes(n*(k+8));
        fitq10::sm80::RhtRows out{codes.p,reinterpret_cast<float*>(codes.p+n*k),
                                  reinterpret_cast<int*>(codes.p+n*k+4*n),k,n};
        auto view = [n](float* p,unsigned cols) -> MatrixView {
            return {p,n*cols*sizeof(float),cols*sizeof(float),n,cols,4,Dtype::F32};
        };
        fitq10::SegTab table;
        CHECK(table.append(weight.w.group(uintptr_t(ref.p),0,0),{weight.w,view(y.p,m)}) == DispatchStatus::Ok);
        Buffer<uint8_t> work(fitq10::workspace_bytes(table));
        CHECK(test_gdn_rht128(n,ref.p,recur.p,gate.p,norm,weight.w,out,compact));
        CHECK(fitq10::integer_mma(view(ref.p,k),table,{work.p,work.size,nullptr}) == DispatchStatus::Ok);
        gpu(cudaDeviceSynchronize());
        CHECK(!std::memcmp(codes.p,work.p,codes.size));
        if (!compact) CHECK(!std::memcmp(ref.p,recur.p,ref.size*sizeof(float)));
    }
}

void gdn_fast_parity() {
    gdn_rht128_parity();
    constexpr unsigned k = 48*128;
    Packed weight(2560,k,2048,fitq10::Code::t5,128);
    Buffer<float> gain(128);
    const auto norm = vector_weight(gain);
    for (unsigned n : {1u,32u,65u}) {
        const bool decode = n <= 32;
        Buffer<float> x(n*k), gate(n*k), ref(n*k), got(n*k), maxima(2*n);
        Buffer<int> sums(2*n);
        Buffer<int8_t> codes(2*n*k);
        randomize(x.p,x.size);
        randomize(gate.p,gate.size);
        if (n > 1) std::fill_n(x.p,k,0.f);
        Buffer<uint16_t> compact(x.size);
        if (!decode)
            for (size_t i = 0; i < x.size; ++i) compact[i] = quant::to_bf16(x[i]);
        const auto* recur = decode ? x.p : reinterpret_cast<const float*>(compact.p);
        fitq10::sm80::RhtRows a{codes.p,maxima.p,sums.p,k,n};
        fitq10::sm80::RhtRows b{codes.p+n*k,maxima.p+n,sums.p+n,k,n};
        CHECK(test_gdn_rht_pair(n,recur,gate.p,norm,weight.w,a,b,decode));
        gpu(cudaDeviceSynchronize());
        for (unsigned r = 0; r < n; ++r) {
            CHECK(std::abs(a.xamax[r]-b.xamax[r]) <= 1.e-5f*a.xamax[r]);
            for (auto out : {a,b}) {
                CHECK(std::isfinite(out.xamax[r]) && out.xamax[r] >= 0.f);
                int sum = 0;
                for (unsigned i = r*k; i < (r+1)*k; ++i) {
                    sum += out.xq[i];
                    (out.xq == a.xq ? ref : got)[i] = out.xq[i]*out.xamax[r]/127.f;
                }
                CHECK(sum == out.xsum[r]);
            }
        }
        std::printf("GDN fast RHT n=%u",n);
        CHECK(Error(ref.p,got.p,ref.size).cosine_sim >= .99999);
        std::puts("nan_inf=0");
    }
    if constexpr (channels % 1024 == 0) {
        constexpr unsigned n = 65;
        Buffer<float> qkv(n*channels), halo(3*channels), taps(4*channels);
        Buffer<float> ref(qkv.size), got(qkv.size);
        Buffer<uint16_t> baseline(qkv.size), fast(qkv.size);
        Buffer<BatchRow> meta(n);
        randomize(qkv.p,qkv.size);
        randomize(halo.p,halo.size);
        meta[0].state = reinterpret_cast<uint8_t*>(halo.p);
        meta[0].pos = 5;
        CHECK(test_conv_bf16_pair(n,meta.p,qkv.p,vector_weight(taps),
                                  reinterpret_cast<float*>(baseline.p),reinterpret_cast<float*>(fast.p)));
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < qkv.size; ++i) {
            ref[i] = quant::from_bf16(baseline[i]);
            got[i] = quant::from_bf16(fast[i]);
        }
        std::printf("GDN fast BF16 conv n=%u",n);
        CHECK(Error(ref.p,got.p,ref.size).cosine_sim >= .99999);
        std::puts("nan_inf=0");
    }
}
#endif

void concurrent_decode_parity(unsigned n) {
    constexpr unsigned k = 6144;
    Packed weight(2560,k,2048,fitq10::Code::t5,128);
    Buffer<float> x(n*k), gate(n*k);
    randomize(x.p,x.size);
    randomize(gate.p,gate.size);
    std::fill_n(x.p,k,0.f);
    Buffer<int8_t> a(n*(k+8)), b(a.size);
    for (unsigned width : {128u,k}) {
        Buffer<float> gain(width);
        const auto norm = vector_weight(gain);
        for (auto* buf : {a.p,b.p}) {
            fitq10::sm80::RhtRows out{buf,reinterpret_cast<float*>(buf+n*k),
                reinterpret_cast<int*>(buf+n*k+4*n),k,n};
            CHECK(test_gdn_rht(n,x.p,gate.p,norm,weight.w,out,buf == b.p));
        }
        gpu(cudaDeviceSynchronize());
        CHECK(!std::memcmp(a.p,b.p,a.size));
    }
}

void dense_rht_parity(unsigned k,unsigned rotation,fitq10::Code code = fitq10::Code::t4,
                      unsigned rot_out = 1,unsigned width = 0) {
    const unsigned m = width ? width : (rotation == 2048 || k == 3072 ? 2560 : 128);
    Packed packed(m,k,rotation,code,rot_out);
    const auto& w = packed.w;
    // Cover both full and single-row tail CTAs of rht_reg512_pair_kernel.
    for (unsigned n : {1u,4u,7u,8u,9u,16u,17u,32u,64u,65u,128u}) {
        if (n == 65 && (k != 2560 || rotation != 512)) continue;
        // Check the streaming RHT against Strict through the final quantized
        // bytes, row maxima, sums and projection, including a full prefill tile.
        if (n == 128 && rotation != 2048) continue;
        if (width && n != 1 && n != 7 && n != 32) continue;
        if (n == 17 && m != 2560) continue;
        if (n > 8 && n < 17 && code != fitq10::Code::t5) continue;
        Buffer<float> x(n*k), ref(n*m), got(n*m);
        randomize(x.p,x.size);
        if (n > 1) std::fill_n(x.p,k,0.f);
        x[x.size-1] = 128.f; // force the global maximum into the last tile
        auto view = [n](float* p,unsigned cols) -> MatrixView {
            return {p,n*cols*sizeof(float),cols*sizeof(float),n,cols,4,Dtype::F32};
        };
        fitq10::SegTab table;
        const auto status = table.append(w.group(uintptr_t(x.p),0,0),{w,view(ref.p,m)});
        if (k%rotation) {
            CHECK(status == DispatchStatus::Invalid);
            continue;
        }
        CHECK(status == DispatchStatus::Ok);
        const auto base = fitq10::workspace_bytes(table);
        const unsigned stride = ceil_div(k,64)*64;
        const auto full = base+n*(stride+ceil_div(k,fitq10::sm80::rht_width(rotation)))*sizeof(float);
        Buffer<uint8_t> strict(base);
        CHECK(fitq10::integer_mma(view(x.p,k),table,{strict.p,base,nullptr}) == DispatchStatus::Ok);
        gpu(cudaDeviceSynchronize());
        table.segments[0].output = view(got.p,m);
        auto compare = [&](unsigned splits,uint64_t bytes) {
            Buffer<uint8_t> work(bytes+16);
            std::fill_n(work.p,work.size,0xa5);
            std::fill_n(got.p,got.size,-1.f);
            CHECK(fitq10::integer_mma(view(x.p,k),table,{work.p,bytes,nullptr},
                  {fitq10::Mode::Fast,splits}) == DispatchStatus::Ok);
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(strict.p,work.p,base)); // padded q, row maxima and sums
            CHECK(!std::memcmp(ref.p,got.p,got.size*sizeof(float)));
            if (splits > 1) {
                const unsigned chunks = ceil_div(m,fitq10::sm80::M_CTA);
                const unsigned tiles = splits == 8 ? 1 : ceil_div(n,fitq10::sm80::dense_tile(n,chunks));
                const auto counters = uint64_t(chunks)*tiles*sizeof(uint32_t);
                CHECK(std::all_of(work.p+bytes-counters,work.p+bytes,[](uint8_t v){ return !v; }));
            } else if (n <= 16 || n > 32) {
                const bool two_pass = n <= 16 && ceil_div(k,fitq10::sm80::rht_width(rotation)) > 1;
                const bool used = std::any_of(work.p+base,work.p+bytes,[](uint8_t v){ return v != 0xa5; });
                CHECK(used == (two_pass && bytes == full));
            }
            for (size_t i = bytes; i < work.size; ++i) CHECK(work[i] == 0xa5);
        };
        if (width) {
            const unsigned splits = fitq10::sm80::decode_splits(table,108,UINT64_MAX);
            const auto bytes = fitq10::workspace_bytes(table,{fitq10::Mode::Fast,splits});
            compare(splits,bytes);
            continue;
        }
        compare(1,base);
        compare(1,full-1);
        compare(1,full);
        if (code == fitq10::Code::t5 && m == 128)
            compare(16,fitq10::workspace_bytes(table,{fitq10::Mode::Fast,16}));
        if (m == 2560 && n >= 17 && n <= 32 && code != fitq10::Code::t4) {
            const auto bytes = fitq10::workspace_bytes(table,{fitq10::Mode::Fast,8});
            compare(1,bytes);
            compare(8,bytes);
        }
        if (m == 2560) compare(6,fitq10::workspace_bytes(table,{fitq10::Mode::Fast,6}));
#if HDLAB_FAST_FMAD
        if (k == 6144 && rotation == 2048 && n == 32 && code == fitq10::Code::t4) {
            // A NaN in one transform must not mask the finite peak of another.
            Buffer<uint8_t> work(base);
            auto peak = [&] {
                CHECK(fitq10::integer_mma(view(x.p,k),table,{work.p,base,nullptr},
                      {fitq10::Mode::Fast,1}) == DispatchStatus::Ok);
                gpu(cudaDeviceSynchronize());
                return reinterpret_cast<const float*>(work.p+n*stride)[0];
            };
            x[2048] = 1.f;
            const float expected = peak();
            CHECK(std::isfinite(expected) && expected > 0.f);
            x[0] = NAN;
            CHECK(peak() == expected);
        }
#endif
    }
}

// Lay out consecutive uses of each expert down columns of the token x
// top-k matrix. An expert never appears twice in one token.
void route_fixture(Route* routes,unsigned n,const std::vector<unsigned>& counts) {
    unsigned pos = 0;
    for (unsigned e = 0; e < counts.size(); ++e) {
        CHECK(counts[e] <= n);
        for (unsigned j = 0; j < counts[e]; ++j,++pos) {
            const unsigned token = pos%n, rank = pos/n;
            CHECK(rank < top_k);
            routes[token*top_k+rank] = {token,e,1.f/top_k,rank};
        }
    }
    CHECK(pos == n*top_k);
}

void group_routes_parity(bool narrow) {
    using fitq10::Code;
    using fitq10::prefill::Job;
    // At span 128 even UINT16_MAX slots give <= 1019 jobs. Force
    // span 64 on a large legal queue to reach the fallback.
    const unsigned n = narrow ? 6144 : 2048, slots = n*top_k, span = narrow ? 64 : 128;
    constexpr unsigned pattern[] = {1,8,9,16,17,40,70,101,128,1,8,9,16,17,40,159};
    constexpr Code codes[] = {Code::t4,Code::t5,Code::t6};
    std::vector<unsigned> counts(experts);
    Buffer<fitq10::ExpertDesc> table(experts);
    for (unsigned e = 0; e < experts; ++e) {
        counts[e] = pattern[e%16] + (narrow ? 80 : 0);
        table[e].gate_up.layout.code = codes[e%3];
        table[e].down.layout.code = codes[(e+1)%3];
    }
    Buffer<Route> routes(slots);
    route_fixture(routes.p,n,counts);
    std::vector<std::vector<unsigned>> indices(experts);
    for (unsigned i = 0; i < slots; ++i) indices[routes[i].expert].push_back(i);
    std::vector<Job> jobs;
    std::vector<uint16_t> lists[12];
    unsigned base = 0;
    for (unsigned e = 0; e < experts; ++e) {
        for (unsigned j = 0; j < counts[e]; j += span) {
            const unsigned len = std::min(span,counts[e]-j);
            const auto id = uint16_t(jobs.size());
            jobs.push_back({e,base+j,len});
            if (len <= 16) lists[0].push_back(id);
            else {
                lists[6+e%3].push_back(id);
                lists[9+(e+1)%3].push_back(id);
            }
        }
        base += counts[e];
    }
    CHECK((jobs.size() > 1024) == narrow);
    // Independent stable ordering by fragment count, with full tiles first.
    for (unsigned b = 0; b < 12; ++b) {
        auto priority = [&](unsigned id) {
            const auto len = jobs[id].count;
            if (!b) return (len+7)/8;
            return len == span ? 5u : (len+31)/32;
        };
        std::stable_sort(lists[b].begin(),lists[b].end(),[&](auto a,auto b) {
            return priority(a) > priority(b);
        });
    }
    Buffer<uint8_t> queue(fitq10::routed_bytes(n,top_k,hidden,expert_width).queues);
    gpu(cudaMemset(queue.p,0xff,queue.size));
    CHECK(test_group_routes(routes.p,slots,queue.p,table.p,narrow));
    gpu(cudaDeviceSynchronize());
    // Read the packed queue in wire order, skipping unused task/list capacity.
    const auto* sizes = reinterpret_cast<const uint16_t*>(queue.p);
    const auto* size = reinterpret_cast<const unsigned*>(sizes+12);
    CHECK(*size == jobs.size());
    const auto* order = size+1;
    for (const auto& ids : indices) {
        CHECK(!std::memcmp(order,ids.data(),ids.size()*sizeof(unsigned)));
        order += ids.size();
    }
    const auto* tasks = reinterpret_cast<const Job*>(order);
    CHECK(!std::memcmp(tasks,jobs.data(),jobs.size()*sizeof(Job)));
    const auto* ids = reinterpret_cast<const uint16_t*>(tasks+slots);
    for (unsigned b = 0; b < 12; ++b) {
        CHECK(sizes[b] == lists[b].size());
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (span == 128 && fitq10::prefill::moe_sched_v2()) {
            // V2 promotes multi-panel experts. Each job must still occur exactly as often.
            std::vector<uint16_t> actual(ids+b*slots,ids+b*slots+sizes[b]);
            auto expected = lists[b];
            std::sort(actual.begin(),actual.end());
            std::sort(expected.begin(),expected.end());
            CHECK(actual == expected);
            continue;
        }
#else
// Preserve the certified strict and scaled CHECK diagnostics (__LINE__).
#line 2534
#endif
        if (sizes[b]) CHECK(!std::memcmp(ids+b*slots,lists[b].data(),sizes[b]*sizeof(uint16_t)));
    }
    std::printf("Stable route queue span=%u jobs=%zu PASSED\n",span,jobs.size());
}

#if HDLAB_FAST_FMAD
// Replay the same deterministic fixtures in fresh processes so the cached
// switch changes without mutating any state after initialization. Set
// HDLAB_SWIGLU_REFERENCE to the same path for record, rollback and fast runs.
static std::FILE* swiglu_reference;
static bool record_swiglu;

static void check_swiglu(const float* got, size_t count) {
    if (!swiglu_reference) return;
    if (record_swiglu) {
        CHECK(std::fwrite(got,sizeof(float),count,swiglu_reference) == count);
        return;
    }
    std::vector<float> ref(count);
    CHECK(std::fread(ref.data(),sizeof(float),count,swiglu_reference) == count);
    CHECK(Error(ref.data(),got,count).cosine_sim >= .999999);
    if (!fast_swiglu()) CHECK(!std::memcmp(ref.data(),got,count*sizeof(float)));
}
#endif

void rs_projection_parity(const fitq10::ExpertDesc* table,bool all_t4,bool unsplit = false) {
    constexpr unsigned n = 32, slots = n*top_k;
    Buffer<Route> routes(slots);
    std::vector<unsigned> counts;
    if (unsplit) {
        // More jobs than a resident GU wave even on a fully populated SM80.
        counts = {1,2,7,8,9,16};
        counts.insert(counts.end(),slots-(1+2+7+8+9+16),1);
    } else {
        for (unsigned i = 0; i < 8; ++i)
            counts.insert(counts.end(),{1,6,8,9,16});
    }
    route_fixture(routes.p,n,counts);
    Buffer<uint8_t> queue(fitq10::routed_bytes(n,top_k,hidden,expert_width).queues);
    // Adaptive decode places partials immediately before the GU output.
    Buffer<float> storage(slots*(hidden+expert_width)), ref(slots*hidden);
    for (bool gu : {true,false}) {
        const unsigned k = gu ? hidden : expert_width, rows = gu ? n : slots;
        const unsigned width = gu ? expert_width : hidden;
        Buffer<int8_t> x(rows*k);
        Buffer<float> scale(rows);
        Buffer<int> sum(rows);
        std::mt19937 rng(3816);
        for (unsigned i = 0; i < rows; ++i) {
            scale[i] = unsplit ? 0.005f + (rng()%1000)*0.00001f : 0.01f;
            for (unsigned j = 0; j < k; ++j) {
                if (unsplit) {
                    const int v = int(rng()%254)-127;
                    x[i*k+j] = v < 0 ? v : v+1;
                } else x[i*k+j] = int(rng()%255)-127;
                sum[i] += x[i*k+j];
            }
        }
        fitq10::sm80::RhtRows input{x.p,scale.p,sum.p,k,rows};
        float* out = storage.p + (gu ? slots*hidden : 0);
        for (bool decode : {false,true}) {
            for (bool compact : {false,true}) {
                gpu(cudaMemset(storage.p,0xff,storage.size*sizeof(float)));
                CHECK(test_rs_projection(routes.p,slots,queue.p,table,input,out,decode,gu,compact,all_t4));
                gpu(cudaDeviceSynchronize());
#if HDLAB_FAST_FMAD
                if (compact && gu) check_swiglu(out,slots*width);
#endif
                if (!compact) std::copy_n(out,slots*width,ref.p);
            }
            if (!gu) CHECK(!std::memcmp(ref.p,out,slots*width*sizeof(float)));
            auto compare_rows = [&](auto matches,double threshold) {
                std::vector<float> a,b;
                for (unsigned i = 0; i < slots; ++i) {
                    if (!matches(counts[routes[i].expert])) continue;
                    a.insert(a.end(),ref.p+i*width,ref.p+(i+1)*width);
                    b.insert(b.end(),out+i*width,out+(i+1)*width);
                }
                CHECK(Error(a.data(),b.data(),a.size()).cosine_sim >= threshold);
            };
            if (unsplit) {
                for (unsigned count : {1u,2u,7u,8u,9u,16u})
                    compare_rows([=](unsigned rows) { return rows == count; },0.9999);
            } else {
                for (bool small : {false,true})
                    compare_rows([=](unsigned rows) { return (rows <= 8) == small; },0.99998);
            }
        }
#if HDLAB_FAST_FMAD
        if (!gu && !unsplit) {
            // 320 slots across 256 experts leave 64 idle CTA rows on the direct grid.
            static_assert(slots == 320 && experts >= 256);
            std::vector<unsigned> diverse(256,1);
            std::fill_n(diverse.begin(),64,2);
            route_fixture(routes.p,n,diverse);
            for (bool enable_rs : {false,true}) {
                float* dst = enable_rs ? out : ref.p;
                gpu(cudaMemset(dst,enable_rs ? 0xff : 0,slots*hidden*sizeof(float)));
                CHECK(test_rs_projection(routes.p,slots,queue.p,table,input,dst,true,false,enable_rs,all_t4));
                gpu(cudaDeviceSynchronize());
            }
            CHECK(!std::memcmp(ref.p,out,slots*hidden*sizeof(float)));
        }
        if (!gu && !all_t4 && !unsplit) {
            // T=32 mixed Down. Cover populations 1..16 and leave empty CTAs
            // above the last expert in the direct grid.
            std::vector<unsigned> tail;
            for (unsigned i = 1; i <= 16; ++i) tail.push_back(i);
            tail.insert(tail.end(),slots-136,1);
            CHECK(tail.size() < std::min(slots,experts));
            route_fixture(routes.p,n,tail);
            for (bool fast_rs : {false,true}) {
                float* dst = fast_rs ? out : ref.p;
                gpu(cudaMemset(dst,fast_rs ? 0xff : 0,slots*width*sizeof(float)));
                CHECK(test_rs_projection(routes.p,slots,queue.p,table,input,dst,false,false,fast_rs,false));
                gpu(cudaDeviceSynchronize());
            }
            CHECK(!std::memcmp(ref.p,out,slots*width*sizeof(float)));
        }
#endif
    }
}

#if HDLAB_FAST_FMAD
void active_count_parity(const fitq10::ExpertDesc* table) {
    for (unsigned n : {9u,16u,17u,31u,32u}) {
        Buffer<Route> routes(n*top_k);
        Buffer<uint8_t> queue(fitq10::routed_bytes(n,top_k,hidden,expert_width).queues);
        Buffer<unsigned> active(1);
        cudaStream_t st;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        gpu(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        gpu(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        CHECK(test_group_routes(routes.p,n*top_k,queue.p,table,false,active.p,st));
        gpu(cudaStreamEndCapture(st,&graph));
        size_t nodes = 0;
        gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
        CHECK(nodes == 1);
        gpu(cudaGraphInstantiate(&exec,graph,0));
        // One job per expert up to 16 rows, then two for the hot experts.
        for (unsigned stride : {0u,top_k,0u}) {
            for (unsigned r = 0; r < n; ++r)
                for (unsigned j = 0; j < top_k; ++j)
                    routes[r*top_k+j] = {r,experts-1-r*stride-j,1.f/top_k,j};
            active[0] = ~0u;
            gpu(cudaGraphLaunch(exec,st));
            gpu(cudaStreamSynchronize(st));
            CHECK(active[0] == (stride ? n*top_k : top_k));
        }
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
        gpu(cudaStreamDestroy(st));
    }
}
#endif

#if HDLAB_FAST_FMAD
// The ordinary MoE fixture is below the 2048-token wide-bucket threshold.
// Compare the same wide launch with and without interleaving, including
// the compact gate's BF16 rounding between Gate and Up.
void wide_fwht_parity() {
    namespace pf = fitq10::prefill;
    constexpr unsigned n = 128, k = 192, m = 128;
    Buffer<int8_t> q(n*k);
    Buffer<int32_t> sum(n);
    Buffer<float> scale(n), serial(n*m), interleaved(n*m);
    Buffer<unsigned> slots(n);
    std::mt19937 rng(0x62a);
    for (unsigned r = 0; r < n; ++r) {
        slots[r] = n-1-r;
        scale[r] = (1.f+r)/16384;
        for (unsigned i = 0; i < k; ++i) {
            q[r*k+i] = int(rng()%255)-127;
            sum[r] += q[r*k+i];
        }
    }
    fitq10::sm80::RhtRows rows{q.p,scale.p,sum.p,k,n};
    Buffer<fitq10::ExpertDesc> table(1);
    Buffer<uint16_t> queue(2);
    queue[0] = 1;
    Buffer<pf::Job> job(1);
    for (auto code : {fitq10::Code::t4,fitq10::Code::t5}) {
        Packed gu(2*m,k,code), down(m,k,code);
        table[0] = {gu.w,down.w};
        for (bool gate : {false,true}) for (unsigned count : {65u,127u,n}) {
            job[0] = {0,0,count};
            auto run = [&](Buffer<float>& dst,bool fast) {
                std::fill_n(dst.p,dst.size,-123.f);
                MatrixView out{dst.p,dst.size*sizeof(float),m*sizeof(float),n,m,4,Dtype::F32};
                pf::Bucket bucket{queue.p,queue.p+1,job.p,slots.p,1,fast};
                pf::routed(table.p,bucket,1,rows,out,gate,code,true,nullptr);
                gpu(cudaGetLastError());
                gpu(cudaDeviceSynchronize());
                for (unsigned i = 0; i < (n-count)*m; ++i) CHECK(dst[i] == -123.f);
                CHECK(dst[n*m-1] != -123.f);
            };
            run(serial,false);
            run(interleaved,true);
            if (gate) check_swiglu(interleaved.p+(n-count)*m,count*m);
            const char* h2 = std::getenv("HDLAB_H128_HALF2");
            const bool use_h2 = !h2 || h2[0] != '0' || h2[1] != 0;
            if (use_h2 && !(gate && code == fitq10::Code::t5)) {
                CHECK(Error(serial.p,interleaved.p,serial.size).cosine_sim >= .99999);
            } else {
                CHECK(!std::memcmp(serial.p,interleaved.p,serial.size*sizeof(float)));
            }
        }
    }
}
#endif

void moe_parity(unsigned n) {
    using fitq10::Code;
    Packed gate[] = {{2*expert_width,hidden,Code::t4}, {2*expert_width,hidden,Code::t5},
                     {2*expert_width,hidden,Code::t3}, {2*expert_width,hidden,Code::t6}};
    Packed down[] = {{hidden,expert_width,Code::t5}, {hidden,expert_width,Code::t3},
                     {hidden,expert_width,Code::t6}, {hidden,expert_width,Code::t4}};
    Buffer<fitq10::ExpertDesc> table(experts);
    Buffer<Route> routes(n*top_k);
    Buffer<float> x(n*hidden), ref(x.size), got(x.size);
    randomize(x.p,x.size);
    for (unsigned e = 0; e < experts; ++e) {
        table[e] = {gate[e%4].w,down[e%4].w};
        table[e].down.g *= 1.f+float(e%23)/23;
    }
    for (unsigned r = 0; r < n; ++r) for (unsigned j = 0; j < top_k; ++j) {
        // Exercise each code with full tiles, pairs and singletons.
        // At 32 tokens mix a 16+1 split with three full 16+16 splits,
        // pairs and singletons. The latter also force grid-stride reuse.
        const unsigned tail_base = n > 128 ? 4 + (n + 1)/2 : 68;
        const unsigned e = n == 32 && j == 3 && r >= 17 ? 32+r :
                           j < 4 ? j : j == 4 ? 4+r/2 : tail_base+(5*r+j-5)%(experts-tail_base);
        routes[r*top_k+j] = {r,e,1.f/top_k,j};
    }
    const auto sizes = fitq10::routed_bytes(n,top_k,hidden,expert_width);
    Buffer<uint8_t> queue(sizes.queues), scratch(sizes.scratch);
    const Workspace queues{queue.p,queue.size,nullptr}, work{scratch.p,scratch.size,nullptr};
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (n == 32 || n == 128 || n == 300) {
        if (const char* flag = std::getenv("HDLAB_MOE_MID_BF16"); !flag || std::strcmp(flag,"0")) {
            CHECK(test_mid_projection(n,x.p,ref.p,table.p,routes.p,queues,work,false));
            gpu(cudaMemset(scratch.p,0xff,scratch.size));
            CHECK(test_mid_projection(n,x.p,got.p,table.p,routes.p,queues,work,true));
            gpu(cudaDeviceSynchronize());
            CHECK(Error(ref.p,got.p,x.size).cosine_sim >= .9999);
        }
        if (n == 300) return;
    }
#endif
    if (n >= 2) {
        Buffer<float> dbuf(n*top_k*hidden), shared(x.size), scale(n), inject(4*n), gain(4*hidden);
        Buffer<float> a(4*x.size), b(a.size), na(a.size), nb(a.size);
        const auto w = vector_weight(gain);
        for (auto* data : {&dbuf,&shared,&scale,&inject}) randomize(data->p,data->size);
        for (bool norm : {false,true}) {
            randomize(a.p,a.size);
            std::copy_n(a.p,a.size,b.p);
#if HDLAB_FAST_FMAD
            const std::vector<float> initial(a.p,a.p+a.size);
#endif
            for (bool fused : {false,true})
                CHECK(test_post_moe(n,dbuf.p,routes.p,fused ? b.p : a.p,inject.p,got.p,
                                    shared.p,scale.p,norm ? (fused ? nb.p : na.p) : nullptr,w,fused));
            gpu(cudaDeviceSynchronize());
            CHECK(!std::memcmp(a.p,b.p,a.size*sizeof(float)));
            if (norm) CHECK(!std::memcmp(na.p,nb.p,na.size*sizeof(float)));
#if HDLAB_FAST_FMAD
            auto* bits = reinterpret_cast<uint16_t*>(b.p);
            for (size_t i = 0; i < a.size; ++i) bits[i] = quant::to_bf16(initial[i]);
            CHECK(test_post_moe(n,dbuf.p,routes.p,b.p,inject.p,got.p,shared.p,scale.p,
                                norm ? nb.p : nullptr,w,true,true));
            gpu(cudaDeviceSynchronize());
            std::vector<float> unpacked(a.size);
            for (size_t i = 0; i < a.size; ++i) unpacked[i] = quant::from_bf16(bits[i]);
            CHECK(Error(a.p,unpacked.data(),a.size).cosine_sim >= .9999);
            if (norm) CHECK(Error(na.p,nb.p,na.size).cosine_sim >= .9999);
#endif
        }
    }
    const char* flag = std::getenv("HDLAB_MOE_BF16_DBUF");
    const bool compact = !flag || std::strcmp(flag,"0") != 0;
    auto compare = [&](bool fast) {
#if HDLAB_FAST_FMAD
        if (fast && n <= 8) {
            if (n == 1) {
                // gu_swiglu retains its rotated FP32 row after quantization.
                const auto* dbuf = reinterpret_cast<const float*>(scratch.p+hidden+top_k*expert_width);
                check_swiglu(dbuf+top_k*hidden,top_k*expert_width);
            }
            if (n == 7) check_swiglu(got.p,x.size);
            if (!compact && fast_swiglu()) {
                CHECK(Error(ref.p,got.p,x.size).cosine_sim >= .99999);
                return;
            }
        }
#endif
        if (!fast || !compact) {
            CHECK(std::memcmp(ref.p,got.p,x.size*sizeof(float)) == 0);
            return;
        }
        CHECK(Error(ref.p,got.p,x.size).cosine_sim >= 0.99998);
        // Independently replay the FP32 weighted sum from the packed scratch.
        // This also catches a silent fallback to FP32 in both kernels.
        const auto* down = scratch.p+n*hidden+n*top_k*expert_width;
        for (unsigned r = 0; r < n; ++r) for (unsigned j = 0; j < hidden; ++j) {
            float sum = 0;
            for (unsigned k = 0; k < top_k; ++k) {
                const unsigned slot = r*top_k+k;
                const float v = quant::from_bf16(quant::load16(down+2*(slot*hidden+j)));
                sum = quant::add(sum,quant::mul(routes[slot].weight,v));
            }
            CHECK(sum == got[r*hidden+j]);
        }
    };
    auto check = [&](bool all_t4) {
        using fitq10::Mode;
        for (unsigned r = 0; r < n; ++r)
            CHECK(test_routed(1,x.p+r*hidden,ref.p+r*hidden,table.p,routes.p+r*top_k,
                              queues,work,false,Mode::Strict));
        for (auto mode : {Mode::Strict,Mode::Fast}) {
            gpu(cudaMemset(got.p,0xff,x.size*sizeof(float)));
            CHECK(test_routed(n,x.p,got.p,table.p,routes.p,queues,work,all_t4,mode));
            gpu(cudaDeviceSynchronize());
            compare(mode == Mode::Fast);
        }
        if (n == 1 || n == 7 || (n >= 9 && n <= 32)) {
            // The scaled graph fixture bypasses aligned decode. Capture the real
            // production geometry here and poison the counter storage twice.
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            const Workspace q{queue.p,queue.size,stream}, w{scratch.p,scratch.size,stream};
            if (n == 32) {
                // The regular Fast entry uses prefill here. Capture live decode instead.
                CHECK(test_routed_decode32(x.p,got.p,table.p,routes.p,q,w,all_t4));
            } else {
                CHECK(test_routed(n,x.p,got.p,table.p,routes.p,q,w,all_t4,Mode::Fast));
            }
            gpu(cudaStreamEndCapture(stream,&graph));
            size_t nodes = 0;
            gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
            CHECK(nodes == (n == 1 ? 4u : 6u)); // Batched GU adds grouping and finish.
            gpu(cudaGraphInstantiate(&exec,graph,0));
            for (int pattern : {0xa5,0xff}) {
                if (n >= 9) gpu(cudaMemsetAsync(queue.p,pattern,queue.size,stream));
                gpu(cudaMemsetAsync(scratch.p,pattern,scratch.size,stream));
                gpu(cudaMemsetAsync(got.p,pattern,got.size*sizeof(float),stream));
                gpu(cudaGraphLaunch(exec,stream));
                gpu(cudaStreamSynchronize(stream));
                compare(true);
            }
            gpu(cudaGraphExecDestroy(exec));
            gpu(cudaGraphDestroy(graph));
            gpu(cudaStreamDestroy(stream));
        }
        if (n == 32) {
            gpu(cudaMemset(got.p,0xff,x.size*sizeof(float)));
            CHECK(test_routed_decode32(x.p,got.p,table.p,routes.p,queues,work,all_t4));
            gpu(cudaDeviceSynchronize());
            compare(true);
        }
        std::printf("%s MoE n=%u Strict/Fast DP4A parity PASSED\n",all_t4 ? "T4" : "Mixed",n);
    };
#if HDLAB_FAST_FMAD
    if (n == 32) active_count_parity(table.p);
#endif
    if (n == 32) rs_projection_parity(table.p,false);
    check(false);
#if HDLAB_FAST_FMAD
    if (n == 32) {
        for (Code code : {Code::t3,Code::t3p5,Code::t4,Code::t5,Code::t6,Code::plain8}) {
            Packed gu(2*expert_width,hidden,code), dn(hidden,expert_width,code);
            for (unsigned e = 0; e < experts; ++e) table[e] = {gu.w,dn.w};
            rs_projection_parity(table.p,false,true);
        }
        // Exercise T5 on both projections at 1, 6, 8 rows and across the 8/9 boundary.
        for (unsigned e = 0; e < experts; ++e) table[e] = {gate[1].w,down[0].w};
        rs_projection_parity(table.p,false);
    }
#endif
    for (unsigned e = 0; e < experts; ++e) table[e] = {gate[0].w,down[3].w};
    if (n == 32) rs_projection_parity(table.p,true);
    check(true);
    if (n <= 8 || n == 17 || n == 32 || n == 128) {
        Packed gu(2*expert_width,hidden,n <= 8 ? 128 : 512,Code::t4,128);
        Packed dn(hidden,expert_width,128,Code::t4,128);
        for (unsigned e = 0; e < experts; ++e) table[e] = {gu.w,dn.w};
        check(true);
    }
#if HDLAB_FAST_FMAD
    if (n == 68) {
        // Four groups of 17 tokens per route. Each pair of routes covers
        // populations 1..16 exactly once, all in the mixed prefill tail.
        Packed gu35(2*expert_width,hidden,Code::t3p5), dn35(hidden,expert_width,Code::t3p5);
        const fitq10::ExpertDesc codecs[] = {{gate[0].w,down[3].w}, {gate[1].w,down[0].w},
                                             {gu35.w,dn35.w}, {gate[3].w,down[2].w}};
        for (unsigned j = 0; j < top_k; ++j) {
            for (unsigned i = 0; i < 8; ++i) table[8*j+i] = codecs[(j/2)%4];
            for (unsigned r = 0; r < n; ++r) {
                const unsigned group = r/17;
                const unsigned first = 1 + group + 4*(j%2);
                const unsigned e = 8*j + 2*group + (r%17 >= first);
                routes[r*top_k+j] = {r,e,float(j+1)/55.f,j};
            }
        }
        check(false);
        CHECK(Error(ref.p,got.p,x.size).cosine_sim >= 0.99999);
    }
#endif
    if (n == 1 || n == 4 || n == 7 || n == 8) {
        Packed other[] = {{2*expert_width,hidden,Code::t2}, {2*expert_width,hidden,Code::t2p5},
                          {2*expert_width,hidden,Code::t3p5}, {2*expert_width,hidden,Code::plain8}};
        Packed dn[] = {{hidden,expert_width,Code::plain8}, {hidden,expert_width,Code::t3p5},
                       {hidden,expert_width,Code::t2p5}, {hidden,expert_width,Code::t2}};
        // Eight shared experts cover every code in both projections. At
        // seven/eight rows each produces a second three/four-token group.
        for (unsigned e = 0; e < experts; ++e) {
            table[e] = {e < 4 ? gate[e].w : other[e%4].w,e < 4 ? down[e].w : dn[e%4].w};
            table[e].down.g *= 1.f+float(e%23)/23;
        }
        for (unsigned r = 0; r < n; ++r) for (unsigned j = 0; j < top_k; ++j) {
            const unsigned e = j < 8 ? (j+r)%8 : 2*r+j;
            routes[r*top_k+j] = {r,e,float(j+1)/55.f,j};
        }
        check(false);
    }
}
#endif
} // namespace

#if HDLAB_FAST_FMAD
#include "test_gdn32_gpu.cu"
#endif

int main() {
#ifndef HDLAB_QWEN38_TEST_GDN32
    scratch_budget();
    hc_down_i8_tc_parity();
#endif
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_TEST_GDN32)
    CHECK(setenv("HDLAB_PREFILL_TAIL_DOWN_DIRECT","1",0) == 0);
#endif
    gpu(configure_kernels());
#ifdef HDLAB_QWEN38_TEST_GDN32
    static_assert(gdn_heads == 32);
    gdn_parity();
#if HDLAB_FAST_FMAD
    gdn_bf16_conv_parity();
#endif
#else
    static_assert(gdn_heads == 48);
    CHECK(setenv("HDLAB_FWHT_INTERLEAVE","1",0) == 0);
    CHECK(fitq10::init_sm80() == DispatchStatus::Ok);
#if HDLAB_FAST_FMAD
    if (const char* path = std::getenv("HDLAB_SWIGLU_REFERENCE")) {
        record_swiglu = std::getenv("HDLAB_RECORD_SWIGLU") != nullptr;
        CHECK(!record_swiglu || !fast_swiglu());
        swiglu_reference = std::fopen(path,record_swiglu ? "wb" : "rb");
        CHECK(swiglu_reference);
    }
    wide_fwht_parity();
    qsa_norm_rope_parity();
#endif
    store_kv_tiny_parity();
    hc_down_finish16_parity();
#if HDLAB_FAST_FMAD
    sparse_pv_parity();
    hyper_io_parity();
    combine_inject_parity();
#ifndef HDLAB_QWEN38_SCALED_TEST
    hc_down_n32_parity();
    hc_prefill_320_parity();
    router_redux_parity();
    rht_1warp_parity();
#endif
    hc_mix_pack_parity();
    mup_parity();
#endif
    attn_pack_parity();
    dense_rht_parity(2560,512);
    if (serving_test::enabled()) {
        gdn_parity();
        prefill_tile_parity();
        hc_packed_parity();
#if HDLAB_FAST_FMAD
        gdn_prefill_parity();
        gdn_fast_parity();
#endif
        return 0;
    }
    for (unsigned k : {2560u,6144u})
        for (unsigned rotation : {512u,2048u})
            if (k != 2560 || rotation != 512) dense_rht_parity(k,rotation);
    for (unsigned rot_out : {1u,128u}) {
        dense_rht_parity(6144,2048,fitq10::Code::t5,rot_out);
        for (unsigned tail : {16u,32u,48u})
            dense_rht_parity(4096+tail,16,fitq10::Code::t5,rot_out);
    }
    for (auto code : {fitq10::Code::t5,fitq10::Code::t6})
        dense_rht_parity(2560,512,code,128,16384);
    router_parity();
#if HDLAB_FAST_FMAD
    decode_bf16_parity();
    decode_fast_parity();
#endif
    concurrent_decode_parity(32);
    concurrent_decode_parity(33);
    for (auto code : {fitq10::Code::t5,fitq10::Code::t6,fitq10::Code::plain8})
        dense_rht_parity(3072,1024,code,128);
    dense_rht_parity(2688,128);
    dense_rht_parity(6144,128,fitq10::Code::plain8,128,2560);
    dense_rht_parity(8192,128,fitq10::Code::t4,128,128);
    dense_rht_parity(2560,256);
    dense_rht_parity(6144,1024);
    dense_rht_parity(4096,4096);
    dense_rht_parity(12800,512); // wide register-resident RHT (DSpark fc)
    dense_rht_parity(2576,16); // partial window and I8 padding
    std::puts("Fast dense RHT and Split-K bit parity PASSED");
    draft_ring_transfer_parity();
    projections(hidden,hidden,true);
    std::puts("Strict Batch Invariance PASSED");
    projections(256,2560,false);
    projections(320,10240,false);
    projections(10240,320,false);
    projections(640,2560,false);
    projections(2560,640,false);
    projections(645,192,false); // Wide-M TC m8/m16 with rows%8!=0 and cols%128==64
    projections(experts,hidden,false,true);
    projections(2560,5120,false);
    projections(257,2560,false);
    projections(257,2576,false); // TC64 partial K, M and token tiles
    prefill_projection(48,2560);
    prefill_projection(320,10240);
    prefill_projection(10240,320);
    prefill_projection(640,2560,true);
    prefill_projection(2560,640);
    prefill_tile_parity(512,2560,true);
    prefill_tile_parity(512,2560,false);
    prefill_tile_parity(640,2560,false);
    prefill_tile_parity(2560,640,false);
    shared_expert_parity(640,2560);
    shared_expert_parity(320,2560);
    shared_expert_parity(2048,4096);
    shared_expert_parity(2304,5120);
    shared_expert_parity(256,320);
    shared_expert_parity(259,320); // rows%8!=0 and cols%128==64
    std::puts("Fast Exact TC16/TC64 and SharedGateUpTC PASSED");
    gdn_parity();
    gdn_prep_parity();
    hc_fusion_parity();
    std::puts("Fast GDN prep, gated scan, WY 128D and HC fusion PASSED");
    attention_parity<QsaPage>();
    attention_parity<Bf16Page>();
    std::puts("Fast GQA-12 PASSED");
    CHECK(test_decode_resources());
    group_routes_parity(false);
    group_routes_parity(true);
    for (unsigned n = 1; n <= 128; ++n) moe_parity(n);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    moe_parity(300);
#endif
#if HDLAB_FAST_FMAD
    if (swiglu_reference) {
        if (!record_swiglu) CHECK(std::fgetc(swiglu_reference) == EOF && std::feof(swiglu_reference));
        CHECK(std::fclose(swiglu_reference) == 0);
    }
#endif
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    score_r32_parity<QsaPage>();
    score_r32_parity<Bf16Page>();
    select_512_parity();
#endif
    count_and_selection_parity();
    index_parity();
    std::puts("MoE T=8/16/32 & score_groups_tiled PASSED");
    prefill_tile_parity();
    std::puts("HC up-mix and tiled PLE bitwise parity PASSED");
#endif
#if HDLAB_FAST_FMAD
    gdn_prefill_parity();
#ifndef HDLAB_QWEN38_TEST_GDN32
    gdn_fast_parity();
#endif
#endif
}
#else
// Share immutable production-width draft matrices between the two scaled
// targets. Repeated layers keep the fixture small while exercising real MMA.
struct DraftFixture {
    dspark::Weights weights{};
    std::vector<std::unique_ptr<Buffer<uint8_t>>> storage;
    drafter::DraftRing rings[4];
    uint8_t* key_gain{};

    uint8_t* bytes(size_t n) {
        storage.push_back(std::make_unique<Buffer<uint8_t>>(n));
        return storage.back()->p;
    }
    dspark::Weight matrix(unsigned rows,unsigned cols,unsigned rotation = 1) {
        dspark::Weight w{};
        w.layout = {rows,cols,fitq10::Code::t5};
        w.rot_in = rotation;
        w.rot_out = 1;
        w.g = 1.f/524288;
        auto data = bytes(w.bytes());
        w.data = data;
        if (rows != dspark::V) {
            std::mt19937 rng(rows+cols);
            for (size_t i = 0; i < w.layout.bytes(); ++i) data[i] = uint8_t(rng());
            for (unsigned i = 0; i < rows; ++i)
                quant::store16(data+w.layout.bytes()+2*i,0x3c00);
        }
        return w;
    }
    DraftFixture() {
        using namespace dspark;
        auto& w = weights;
        auto emb = bytes(V*(H+2));
        for (unsigned id : {0u,1u,2u,mask_id}) {
            quant::store16(emb+2*id,0x3c00);
            std::fill_n(emb+2*V+id*H,H,id == 1 ? 127 : 129);
        }
        w.embedding = emb;
        auto gain = bytes(2*H);
        for (unsigned i = 0; i < H; ++i) quant::store16(gain+2*i,quant::to_bf16(1.f));
        w.hidden_norm = w.norm = {gain};
        w.fc = matrix(H,packed);
        w.lm_head = matrix(V,H);
        const auto q = matrix(Q,H), kv = matrix(K,H), o = matrix(H,Q,Q);
        const auto gate = matrix(128,H), down = matrix(H,128);
        for (auto& l : w.layer)
            l = {q,kv,kv,o,gate,gate,down,w.norm,w.norm,w.norm,w.norm};
        key_gain = bytes(2*D);
        std::memcpy(key_gain,gain,2*D);
        w.layer[0].k_norm = {key_gain};
        auto first = bytes(2*V*M), second = bytes(2*V*M);
        for (unsigned i = 0; i < 3; ++i) {
            quant::store16(first+2*(i*M+i),quant::to_bf16(1.f));
            quant::store16(second+2*(((i+1)%3)*M+i),quant::to_bf16(2.f));
        }
        w.markov_w1 = {first};
        w.markov_w2 = {second};
        auto confidence = bytes(2*(H+M));
        quant::store16(confidence,quant::to_bf16(.5f));
        w.confidence_weight = {confidence};
        w.confidence_bias = {confidence+2};
        drafter::DraftLayout layout{};
        for (auto& ring : rings) {
            CHECK(ring.bind(layout,{reinterpret_cast<std::byte*>(bytes(layout.bytes())),layout.bytes()}));
            ring.device_workspace(reinterpret_cast<float*>(bytes(sizeof(float))));
        }
    }
};

void proposal_parity(const DraftFixture& draft,cudaStream_t stream) {
    using namespace dspark;
    constexpr unsigned n = B-1, layer = 3, input = n*(Q+2*K);
    const DraftLayout layout{2048,16};
    constexpr unsigned cuts[] = {0,50,2500};
    Buffer<std::byte> backing(3*layout.bytes());
    DraftRing rings[3];
    for (unsigned r = 0; r < 3; ++r) {
        auto& ring = rings[r];
        CHECK(ring.bind(layout,{backing.p+r*layout.bytes(),layout.bytes()}));
        CHECK(ring.advance_committed(cuts[r]));
        const unsigned first = layer*16*layout.physical();
        for (unsigned i = first; i < first+16*layout.physical(); ++i) {
            ring.mutable_scales()[i] = (.006f+.002f*r)*(1.f+.2f*sample());
            for (unsigned j = 0; j < D; ++j) ring.mutable_codes()[i*D+j] = int8_t(127*sample());
        }
    }

    Buffer<uint8_t> storage(2*dspark_scratch_bytes());
    DSparkScratch ref, fast;
    const auto bytes = dspark_scratch_bytes();
    CHECK(ref.bind({storage.p,bytes,stream}));
    CHECK(fast.bind({storage.p+bytes,bytes,stream}));
    Buffer<float> src(input), qkv(2*input), result(2*n*Q), partial(n*32*kv_parts*part_width+8);
    Buffer<float> initial(n*H), update(n*H), residual(2*n*H), norm(2*n*H), head(2*n*H);
    Buffer<uint16_t> scale(H+2*D);
    for (unsigned i = 0; i < scale.size; ++i) scale[i] = quant::to_bf16(1.f+.4f*sample());
    const Scalars gain{reinterpret_cast<uint8_t*>(scale.p)};
    const Scalars q_gain{reinterpret_cast<uint8_t*>(scale.p+H)};
    const Scalars k_gain{reinterpret_cast<uint8_t*>(scale.p+H+D)};
    randomize(src.p,input);
    randomize(ref.head_hidden,B*H);
    std::copy_n(ref.head_hidden,B*H,fast.head_hidden);
    auto weights = draft.weights;
    Buffer<uint16_t> gains(H+M+1);
    for (unsigned i = 0; i < H+M+1; ++i) gains[i] = quant::to_bf16(.05f*sample());
    weights.confidence_weight = {reinterpret_cast<uint8_t*>(gains.p)};
    weights.confidence_bias = {reinterpret_cast<uint8_t*>(gains.p+H+M)};

    auto run_layers = [&](DSparkScratch& s,const DraftRing& ring,float* q,float* out,bool split) {
        gpu(cudaMemcpyAsync(q,src.p,input*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        if (!split) {
            CHECK(rms(s.mma,q,q,n*32,D,q_gain));
            CHECK(rms(s.mma,q+n*Q,q+n*Q,n*8,D,k_gain));
        }
        CHECK(attention(s.mma,ring,layout,layer,q,q+n*Q,q+n*(Q+K),out,n,
                        split ? s.params : nullptr,split ? partial.p : nullptr,q_gain,k_gain));

        const unsigned offset = split ? 0 : n*H;
        float* x = residual.p+offset;
        float* y = norm.p+offset;
        float* z = head.p+offset;
        gpu(cudaMemcpyAsync(x,initial.p,n*H*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        if (split) CHECK(residual_rms(s.mma,x,update.p,y,n,gain));
        else {
            CHECK(map(s.mma,n,H,Residual{x,update.p}));
            CHECK(rms(s.mma,x,y,n,H,gain));
        }
        gpu(cudaMemcpyAsync(z,x,n*H*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        if (split) CHECK(residual_rms(s.mma,z,update.p,z,n,gain));
        else {
            CHECK(map(s.mma,n,H,Residual{z,update.p}));
            CHECK(rms(s.mma,z,z,n,H,gain));
        }
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    run_layers(fast,rings[0],qkv.p,result.p,true);
    CHECK(sample_block(weights,fast,0,V,1,fast.params,fitq10::Mode::Fast));
    gpu(cudaStreamEndCapture(stream,&graph));
    size_t nodes = 0;
    gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
    // Three copies, prepare + attention, two residual norms, two top-k + six multi-CTA Markov kernels.
    CHECK(nodes == 3+2+2+2+(B-1));
    gpu(cudaGraphInstantiate(&exec,graph,0));

    for (unsigned r = 0; r < 3; ++r) {
        auto& ring = rings[r];
        const unsigned root = r;
        randomize(initial.p,n*H);
        randomize(update.p,n*H);
        std::fill_n(partial.p+partial.size-8,8,1.f);
        *fast.params = {ring.mutable_codes(),ring.mutable_scales(),ring.committed(),root,0};
        for (unsigned step = 0; step < n; ++step) {
            float* logits = ref.base_logits+step*V;
            randomize(logits,V,4.f);
            if (step%2) for (unsigned i = 0; i < V; ++i) logits[i] -= 6.f;
            // Exercise all-equal shards, signed zeros and a tie at ranks
            // 510..513 with every higher score in the final shard.
            if (r == 0) {
                for (unsigned i = 0; i < V; ++i) logits[i] = i%2 ? -0.f : 0.f;
                continue;
            }
            const float peak = 12.f+.25f*step;
            for (unsigned i = 0; i < 4; ++i) logits[i] = peak;
            for (unsigned i = 0; i < (r == 2 ? shortlist-3 : 4u); ++i)
                logits[V-1-i] = peak+1.5f-.002f*i;
        }
        std::copy_n(ref.base_logits,logits_count,fast.base_logits);
        run_layers(ref,ring,qkv.p+input,result.p+n*Q,false);
        CHECK(sample_block(weights,ref,root,V,1));
        gpu(cudaGraphLaunch(exec,stream));
        gpu(cudaStreamSynchronize(stream));
        for (unsigned i = 0; i < 8; ++i) CHECK(partial[partial.size-8+i] == 0.f);
        auto compare = [](const float* data,unsigned size) {
            const Error diff(data+size,data,size);
            CHECK(diff.cosine_sim >= .999999 && diff.max_rel_err < 1.e-5);
        };
        compare(qkv.p,input);
        compare(residual.p,n*H);
        compare(norm.p,n*H);
        compare(head.p,n*H);
        const Error error(result.p+n*Q,result.p,n*Q);
        CHECK(error.cosine_sim >= .99999 && error.max_rel_err < 1.e-4);
        const auto* rows = static_cast<const TopKRow*>(fast.mma.data);
        std::vector<Best> expected(V);
        for (unsigned step = 0; step < n; ++step) {
            // Validate the entire unsorted shortlist, including cutoff ties.
            for (unsigned i = 0; i < V; ++i) expected[i] = {ref.base_logits[step*V+i],i};
            auto higher = [](Best a,Best b) {
                return a.score > b.score || (a.score == b.score && a.id < b.id);
            };
            std::partial_sort(expected.begin(),expected.begin()+shortlist,expected.end(),higher);
            CHECK(rows[step].written == shortlist);
            auto first = rows[step].candidates;
            std::vector<Best> got(first,first+shortlist);
            std::sort(got.begin(),got.end(),higher);
            for (unsigned i = 0; i < shortlist; ++i) {
                CHECK(got[i].id == expected[i].id && got[i].score == expected[i].score);
            }
            CHECK(ref.candidates[step] == int32_t((root+step+1)%3));
            CHECK(fast.candidates[step] == ref.candidates[step]);
            CHECK(std::abs(fast.confidence[step]-ref.confidence[step]) < 1.e-6f);
        }
    }
    gpu(cudaGraphExecDestroy(exec));
    gpu(cudaGraphDestroy(graph));
}

struct Decode {
    Descriptor desc;
    std::unique_ptr<Live> live = std::make_unique<Live>();
    std::vector<std::byte> state, page;
    float logits[vocab]{};
    static constexpr unsigned rows = dspark::B;
    float verified[rows*vocab]{};
    float journal[rows*gdn_layers*(channels+2*gdn_heads)]{};
    uint16_t taps[rows*dspark::L*hidden]{};

    Decode(const std::string& root,cudaStream_t stream,bool capture,DraftFixture& draft) {
        DriverOptions options;
        options.checkpoint_dir = root+"/full";
        options.ple_table_path = root+"/tables";
        options.exec_mode = ExecMode::Fast;
        live->open(options);
        auto c = abi::record<ArenaConfigC>();
        c.n_active = c.bucket_rows = c.logits_rows = 32;
        c.chunk_tokens = 64;
        c.n_transit = 1;
        c.pages = 32;
        c.draft_mask = 8;
        c.max_k = rows-1;
        c.n_verify_cap = 2;
        desc.dspark = true;
        live->test_draft = &draft.weights;
        // Exercise the production deferred check against scaled synchronous ingestion.
        live->test_async_ingest = capture;
        desc.policy = options.policy();
        c.graph_count = 1;
        c.graph_rows[0] = 1;
        CHECK(!desc.build(c,1,4*gib,options.weights));
        desc.exec_mode = options.exec_mode;
        c.graph_count = capture ? 2 : 0;
        c.graph_rows[0] = capture ? 1 : 0;
        c.graph_rows[1] = capture ? 32 : 0;
        CHECK(desc.build(c,1,4*gib,options.weights));
        options.weights.live_scratch = Live::scratch_bytes(c,desc);
        CHECK(desc.build(c,1,4*gib,options.weights));
        live->bind(desc,c,stream);
        CHECK(live->warmup_dspark(draft.rings[0]));
        state.resize(desc.plan.S_slot);
        page.resize(desc.plan.page_bytes);
    }

    void verify(unsigned slot,unsigned tx,unsigned pos,unsigned n,unsigned accepted,float* ple) {
        const PageRef ref{slot+10,1};
        live->reset_batch();
        CHECK(live->begin(slot,tx,pos,VerifyKind::Chain,{&ref,1},{},{}));
        TokenInput input{};
        input.tap_layers = DSparkWeights::target_layer_ids;
        uint32_t path[rows]{};
        CHECK(accepted && accepted <= n && n <= rows);
        for (unsigned r = 0; r < n; ++r) {
            path[r] = r;
            CHECK(live->add(tx,r,pos+r+1,pos+r,r ? r-1 : HDLAB_NONE,true,input));
        }
        CHECK(live->forward(ple,[](void*){ return true; },nullptr));
        CHECK(live->finish());
        gpu(cudaMemcpy(verified,live->scores(0),n*vocab*sizeof(float),cudaMemcpyDeviceToHost));
        CHECK(live->read_verify({journal,n*gdn_layers*(channels+2*gdn_heads)},
                                {taps,n*dspark::L*hidden}));
        CHECK(live->accept(tx,{path,accepted}) && live->finish());
        live->commit(slot,tx);
        for (const auto& part : desc.model.state)
            CHECK(live->exchange_state(slot,part,state.data()+part.offset,false));
        CHECK(live->exchange_page(ref.id,pos+accepted,page.data(),false));
    }

    void step(unsigned slot,unsigned pos,float* ple) {
        // Move the live prefix to a fresh physical page halfway through.
        const PageRef original{slot+3,1}, moved{slot+16,1};
        const PageCopy copy{slot,0,pos,original,moved};
        const auto& resident = pos <= 3 ? original : moved;
        live->reset_batch();
        CHECK(live->begin(slot,0,pos,VerifyKind::None,{&resident,1},{},{&copy,pos == 3 ? 1u : 0u}));
        CHECK(live->add(0,0,1+pos+slot,pos,HDLAB_NONE,true));
        CHECK(live->forward(ple,[](void*){ return true; },nullptr));
        CHECK(live->finish());
        live->commit(slot,0);
        gpu(cudaMemcpy(logits,live->scores(0),sizeof(logits),cudaMemcpyDeviceToHost));
        for (float x : logits) CHECK(std::isfinite(x));
        for (const auto& part : desc.model.state)
            CHECK(live->exchange_state(slot,part,state.data()+part.offset,false));
        CHECK(live->exchange_page(pos < 3 ? original.id : moved.id,pos+1,page.data(),false));
    }
};

unsigned measured_steps{};
void observe_total(const char* name,uint64_t,uint64_t,uint64_t,uint32_t,const char* detail) {
    if (!std::strcmp(name,"drv_step_total")) {
        CHECK(!std::strcmp(detail,",unique_experts=480,unique_experts_per_layer=10.000000"));
        ++measured_steps;
    }
}

void replay(const char* root,cudaStream_t stream) {
    const auto* env = std::getenv("HDLAB_TIMETABLE");
    const bool measure = env && !std::strcmp(env,"1");
    if (measure) timetable::sink = observe_total;
    DraftFixture draft;
    proposal_parity(draft,stream);
    Decode eager(root,stream,false,draft), graph(root,stream,true,draft);
    CHECK(eager.live->graph_bytes() == 0);
    CHECK(graph.live->graph_bytes() == 32*mib);
    CHECK(graph.desc.rank.F == eager.desc.rank.F+32*mib);
    CHECK(graph.desc.rank.F <= 96*mib);
    CHECK(graph.live->allocated_bytes() == eager.live->allocated_bytes()+32*mib);
    Buffer<float> ple(dspark::B*hidden);
    auto guard_arm = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "hdlab_alloc_guard_arm"));
    auto guard_disarm = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "hdlab_alloc_guard_disarm"));
    auto guard_calls = reinterpret_cast<unsigned long long (*)()>(dlsym(RTLD_DEFAULT, "hdlab_alloc_guard_calls"));
    auto guard_violations = reinterpret_cast<unsigned long long (*)()>(dlsym(RTLD_DEFAULT, "hdlab_alloc_guard_violations"));
    CHECK(guard_arm && guard_disarm && guard_calls && guard_violations);
    guard_arm();
    const auto before = guard_calls();
    CHECK(before > 0);
    // Alternate two independent histories, including a completed pooling group.
    unsigned steps = 0;
    for (unsigned pos = 0; pos < 6; ++pos) for (unsigned slot : {0u,7u}) {
        randomize(ple.p,hidden,.1f);
        for (auto* model : {&eager,&graph}) {
            if (measure) timetable::current = {steps+1,1};
            timetable::Span total("drv_step_total");
            model->step(slot,pos,ple.p);
            timetable::Span commit("drv_post_commit");
            timetable::current = {};
        }
        if (measure) CHECK(measured_steps == 2*(steps+1));
        ++steps;
        CHECK(eager.live->graph_replays == 0 && graph.live->graph_replays == steps);
        CHECK(std::memcmp(eager.logits,graph.logits,sizeof(eager.logits)) == 0);
        CHECK(std::memcmp(eager.state.data(),graph.state.data(),eager.state.size()) == 0);
        CHECK(std::memcmp(eager.page.data(),graph.page.data(),eager.page.size()) == 0);
    }
    // Alternate independent histories so the captured slot and shadow cannot be reused.
    unsigned positions[2]{}, runs = 0;
    for (unsigned n : {3u,5u,7u,2u,4u,6u,7u}) {
        const unsigned accepted = runs%2 ? 1u : runs == 2 ? 3u : n;
        const unsigned tx = runs%2, slot = 2+tx;
        auto& pos = positions[tx];
        randomize(ple.p,ple.size,.1f);
        eager.verify(slot,tx,pos,n,accepted,ple.p);
        // Exercise the driver's dense verify destination without a replay copy.
        auto* dense = graph.live->dense_ple();
        gpu(cudaMemcpyAsync(dense,ple.p,n*hidden*sizeof(float),cudaMemcpyDeviceToDevice,stream));
        graph.verify(slot,tx,pos,n,accepted,dense);
        ++runs;
        CHECK(!eager.live->verify_graph_replays && graph.live->verify_graph_replays == runs);
        CHECK(eager.live->verify_graph_misses == runs && !graph.live->verify_graph_misses);
        CHECK(!std::memcmp(eager.verified,graph.verified,sizeof(graph.verified)));
        CHECK(!std::memcmp(eager.journal,graph.journal,sizeof(graph.journal)));
        CHECK(!std::memcmp(eager.taps,graph.taps,sizeof(graph.taps)));
        CHECK(eager.state == graph.state && eager.page == graph.page);
        auto& reference = draft.rings[tx];
        auto& ring = draft.rings[tx+2];
        CHECK(!graph.live->ingest_dspark(ring,pos+1,tx,accepted));
        CHECK(ring.committed() == pos);
        const unsigned root_id = 1+runs%2;
        int32_t ids[2][6]{};
        float confidence[2][6]{};
        CHECK(eager.live->ingest_dspark(reference,pos,tx,accepted));
        CHECK(eager.live->propose_dspark(reference,root_id,ids[0],confidence[0]));
        CHECK(graph.live->ingest_dspark(ring,pos,tx,accepted));
        // Verify -> ingest -> queued proposal -> compact download, with the
        // first fence at consumption. Compare every bit to eager below.
        CHECK(graph.live->queue_dspark(ring,root_id));
        CHECK(graph.live->collect_dspark(ids[1],confidence[1]));
        CHECK(!eager.live->propose_graph_launches && graph.live->propose_graph_launches == runs+1);
        CHECK(eager.live->propose_graph_misses == runs+1 && !graph.live->propose_graph_misses);
        pos += accepted;
        CHECK(ring.committed() == pos && ring.end() == pos);
        CHECK(reference.committed() == pos && reference.end() == pos);
        for (unsigned plane = 0; plane < drafter::DraftLayout::planes; ++plane) {
            CHECK(!std::memcmp(reference.codes(plane,0),ring.codes(plane,0),pos*dspark::D));
            for (unsigned i = 0; i < pos; ++i)
                CHECK(reference.scale(plane,i) == ring.scale(plane,i) && ring.scale(plane,i) > 0);
        }
        CHECK(ids[0][0] == int((root_id+1)%3));
        CHECK(!std::memcmp(ids[0],ids[1],sizeof(ids[0])));
        CHECK(!std::memcmp(confidence[0],confidence[1],sizeof(confidence[0])));
        for (float x : confidence[0]) CHECK(std::isfinite(x));
    }
    // A discarded result must release the shared graph and pinned slot
    // before a different root or a multi-sequence request can reuse them.
    for (unsigned tx : {0u,1u}) {
        auto& ring = draft.rings[tx+2];
        int32_t ids[2][6]{};
        float scores[2][6]{};
        CHECK(graph.live->queue_dspark(ring,1));
        CHECK(graph.live->finish());
        CHECK(graph.live->propose_dspark(ring,2,ids[0],scores[0]));
        CHECK(graph.live->queue_dspark(ring,2));
        CHECK(graph.live->collect_dspark(ids[1],scores[1]));
        CHECK(!std::memcmp(ids[0],ids[1],sizeof(ids[0])));
        CHECK(!std::memcmp(scores[0],scores[1],sizeof(scores[0])));
    }
    // A NaN key gain fails append_plane even with valid host cursors.
    // Reuse the final chain's taps. The synchronous path rolls back immediately,
    // while Fast must fail at the first fence and remain failed thereafter.
    quant::store16(draft.key_gain,0x7fc0);
    const unsigned last = (runs-1)%2;
    const auto cut = positions[last];
    CHECK(!eager.live->ingest_dspark(draft.rings[last],cut,last,1));
    CHECK(draft.rings[last].committed() == cut && draft.rings[last].end() == cut);
    CHECK(graph.live->ingest_dspark(draft.rings[last+2],cut,last,1));
    CHECK(graph.live->queue_dspark(draft.rings[last+2],1));
    int32_t rejected[1]{-1};
    float score[1]{-1};
    CHECK(!graph.live->collect_dspark(rejected,score));
    CHECK(rejected[0] == -1 && score[0] == -1);
    CHECK(!graph.live->finish());
    CHECK(!graph.live->ingest_ok());
    guard_disarm();
    CHECK(guard_calls() == before && guard_violations() == 0);
    std::printf("B=1 replays=%u verify=%u propose=%u pre_seal_calls=%llu post_seal_calls=0\n",steps,runs,runs,before);
}
} // namespace

int main(int argc,char** argv) {
    CHECK(argc == 2);
    gpu(configure_kernels());
    cudaStream_t stream{};
    gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    replay(argv[1],stream);
    gpu(cudaStreamDestroy(stream));
    std::puts("CUDA Graph decode, VerifyChain and DSpark proposal replay 0-diff PASSED");
}
#endif

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_PROD_PARITY) && !defined(HDLAB_QWEN38_SCALED_TEST)
namespace hdlab::qwen38 {
cudaError_t test_qg4(const BatchRow*,unsigned,unsigned,const float*,float*,const float*,bool);
bool test_packed_block(unsigned,uint16_t*,float*,float*,Tensor,const uint16_t*,uint16_t*,bool);
bool test_c1_parts(float*,float*,const fitq10::ExpertDesc*,const Route*,Workspace,bool,bool);
bool test_packed_conv(unsigned,BatchRow*,float*,Tensor,float*);
bool test_packed_gdn(unsigned,const float*,const float*,Tensor,fitq10::Sm80Weight,fitq10::sm80::RhtRows);
bool test_packed_qsa(unsigned,BatchRow*,float*,float*,float*,float*,float*,Tensor,Tensor,Tensor);
}

namespace {
void packed_block_parity() {
    constexpr unsigned width = 4*hidden;
    std::mt19937 rng(0x320);
    auto draw = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    auto fill = [&](Buffer<uint16_t>& b,float scale) {
        for (size_t i = 0; i < b.size; ++i) b[i] = quant::to_bf16(scale*draw());
    };
    Buffer<float> gain(width);
    Buffer<uint16_t> weights(4*width);
    std::generate_n(gain.p,width,[&] { return .25f*draw(); });
    fill(weights,.03f);
    for (unsigned n : {33u,129u,257u}) {
        const unsigned count = n*width;
        Buffer<uint16_t> initial(count), ref(count), got(count);
        Buffer<uint16_t> nr(count), ng(count);
        Buffer<float> shared(n*hidden), gates(4*n), gr(4*n), gg(4*n);
        fill(initial,1.f);
        std::generate_n(shared.p,shared.size,draw);
        std::generate_n(gates.p,gates.size,draw);
        std::vector<float> a(count), b(count);
        auto compare = [&](const Buffer<uint16_t>& x,const Buffer<uint16_t>& y) {
            for (unsigned i = 0; i < count; ++i) {
                a[i] = quant::from_bf16(x.p[i]);
                b[i] = quant::from_bf16(y.p[i]);
            }
            CHECK(Error(a.data(),b.data(),count).cosine_sim >= .9999);
        };
        Buffer<uint16_t> block(shared.size);
        for (size_t i = 0; i < block.size; ++i) block[i] = quant::to_bf16(shared[i]);
        for (bool packed : {false,true}) {
            auto& hyper = packed ? got : ref;
            auto& g = packed ? gg : gr;
            std::copy_n(initial.p,count,hyper.p);
            std::copy_n(gates.p,4*n,g.p);
            const Tensor norm{{},reinterpret_cast<uint8_t*>(gain.p),Dtype::F32,1,width};
            CHECK(test_packed_block(n,hyper.p,g.p,packed ? reinterpret_cast<float*>(block.p) : shared.p,
                                    norm,weights.p,packed ? ng.p : nr.p,packed));
            gpu(cudaDeviceSynchronize());
        }
        compare(ref,got);
        compare(nr,ng);
    }
}

void packed_qsa_parity() {
    constexpr unsigned qcols = q_heads*head_dim, kcols = kv_heads*head_dim, stride = 5*index_dim;
    std::mt19937 rng(0x38c);
    auto fill = [&](auto& buf) {
        for (size_t i = 0; i < buf.size; ++i)
            buf[i] = std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    };
    for (bool direct : {false,true})
    for (bool bf : {false,true})
    for (unsigned n : {1u,7u,32u,64u,128u}) {
        const unsigned heads = direct && n == 7 ? q_heads : 1;
        Buffer<float> qw(heads*head_dim), kw(head_dim), iw(index_dim);
        Buffer<uint16_t> qb(qw.size), kb(kw.size), ib(iw.size);
        auto weight = [&](Buffer<float>& w,Buffer<uint16_t>& packed) -> Tensor {
            fill(w);
            for (size_t i = 0; i < w.size; ++i) packed[i] = quant::to_bf16(w[i]);
            const auto* raw = bf ? reinterpret_cast<uint8_t*>(packed.p) : reinterpret_cast<uint8_t*>(w.p);
            return {{},raw,bf ? Dtype::Bf16 : Dtype::F32,1,unsigned(w.size)};
        };
        const Tensor qn = weight(qw,qb), kn = weight(kw,kb), inorm = weight(iw,ib);
        Buffer<BatchRow> meta(n);
        Buffer<float> qg(2*n*qcols), q(n*qcols), gate(q.size), k(n*kcols), index(n*stride);
        Buffer<float> fq(q.size), fg(q.size), fk(k.size), fi(index.size);
        fill(qg);
        fill(k);
        fill(index);
        for (unsigned r = 0; r < n; ++r) {
            const int32_t axes[] = {int32_t(200000+r),int32_t(r+7),int32_t(3*r+11)};
            meta[r].rotation = Mrope(axes[0],r%2 ? nullptr : axes);
        }
        Buffer<uint16_t> packed(qg.size);
        for (size_t i = 0; i < qg.size; ++i) {
            packed[i] = quant::to_bf16(qg[i]);
            qg[i] = quant::from_bf16(packed[i]);
        }
        std::copy_n(k.p,k.size,fk.p);
        std::copy_n(index.p,index.size,fi.p);
        CHECK(test_qsa_norm_rope(n,meta.p,qg.p,q.p,gate.p,k.p,index.p,qn,kn,inorm,true,direct));
        CHECK(test_packed_qsa(n,meta.p,reinterpret_cast<float*>(packed.p),fq.p,fg.p,fk.p,fi.p,qn,kn,inorm));
        gpu(cudaDeviceSynchronize());
        CHECK(Error(q.p,fq.p,q.size).cosine_sim >= .99999);
        CHECK(Error(k.p,fk.p,k.size).cosine_sim >= .99999);
        CHECK(Error(gate.p,fg.p,gate.size).cosine_sim >= .99999);
        CHECK(Error(index.p,fi.p,index.size).cosine_sim >= .99999);
    }
}

void packed_gdn_parity() {
    constexpr unsigned k = 48*128;
    Packed weight(2560,k,2048,fitq10::Code::t5,128);
    Buffer<float> gain(128);
    const auto norm = vector_weight(gain);
    for (unsigned n : {128u,193u}) {
        Buffer<float> x(n*k), gate(n*k), ref(n*k), got(n*k), maxima(2*n);
        Buffer<int> sums(2*n);
        Buffer<int8_t> codes(2*n*k);
        randomize(x.p,x.size);
        randomize(gate.p,gate.size);
        std::fill_n(x.p,k,0.f);
        Buffer<uint16_t> compact(x.size);
        for (size_t i = 0; i < x.size; ++i) compact[i] = quant::to_bf16(x[i]);
        const auto* recur = reinterpret_cast<const float*>(compact.p);
        fitq10::sm80::RhtRows a{codes.p,maxima.p,sums.p,k,n};
        fitq10::sm80::RhtRows b{codes.p+n*k,maxima.p+n,sums.p+n,k,n};
        CHECK(test_gdn_rht_pair(n,recur,gate.p,norm,weight.w,a,b,false));
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < ref.size; ++i) ref[i] = a.xq[i]*a.xamax[i/k]/127.f;
        Buffer<uint16_t> z(gate.size);
        for (size_t i = 0; i < z.size; ++i) z[i] = quant::to_bf16(gate[i]);
        CHECK(test_packed_gdn(n,recur,reinterpret_cast<float*>(z.p),norm,weight.w,b));
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < got.size; ++i) got[i] = b.xq[i]*b.xamax[i/k]/127.f;
        CHECK(Error(ref.p,got.p,ref.size).cosine_sim >= .9999);
    }
    if constexpr (channels % 1024 == 0) {
        constexpr unsigned n = 65;
        Buffer<float> qkv(n*channels), halo(3*channels), taps(4*channels);
        Buffer<float> ref(qkv.size), got(qkv.size);
        Buffer<uint16_t> baseline(qkv.size), fast(qkv.size);
        Buffer<BatchRow> meta(n);
        randomize(qkv.p,qkv.size);
        randomize(halo.p,halo.size);
        meta[0].state = reinterpret_cast<uint8_t*>(halo.p);
        meta[0].pos = 5;
        const auto conv = vector_weight(taps);
        CHECK(test_conv_bf16_pair(n,meta.p,qkv.p,conv,
                                  reinterpret_cast<float*>(baseline.p),reinterpret_cast<float*>(fast.p)));
        gpu(cudaDeviceSynchronize());
        for (size_t i = 0; i < qkv.size; ++i) {
            ref[i] = quant::from_bf16(baseline[i]);
            got[i] = quant::from_bf16(fast[i]);
        }
        std::printf("GDN fast BF16 conv n=%u",n);
        CHECK(Error(ref.p,got.p,ref.size).cosine_sim >= .99999);
        Buffer<uint16_t> packed(qkv.size);
        for (size_t i = 0; i < qkv.size; ++i) {
            packed[i] = quant::to_bf16(qkv[i]);
            qkv[i] = quant::from_bf16(packed[i]);
        }
        CHECK(test_conv_bf16_pair(n,meta.p,qkv.p,conv,
                                  reinterpret_cast<float*>(fast.p),reinterpret_cast<float*>(baseline.p)));
        CHECK(test_packed_conv(n,meta.p,reinterpret_cast<float*>(packed.p),conv,reinterpret_cast<float*>(fast.p)));
        gpu(cudaDeviceSynchronize());
        CHECK(std::equal(baseline.p,baseline.p+baseline.size,fast.p));
    }
}

void c1_graph_parity() {
    using fitq10::Code;
    Packed gate(2*expert_width,hidden,Code::t4), down(hidden,expert_width,Code::t5);
    Buffer<fitq10::ExpertDesc> table(top_k);
    Buffer<Route> routes(top_k);
    for (unsigned i = 0; i < top_k; ++i) {
        table[i] = {gate.w,down.w};
        table[i].down.g *= 1.f+float(i)/top_k;
        routes[i] = {0,i,1.f/top_k,i};
    }
    Buffer<float> x(hidden), baseline(hidden), got(hidden);
    randomize(x.p,hidden);
    const auto base = fitq10::routed_bytes(1,top_k,hidden,expert_width).scratch;
    Buffer<uint8_t> scratch(base+15+5*top_k*2*expert_width*sizeof(int));
    cudaStream_t stream;
    gpu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    const Workspace work{scratch.p,scratch.size,stream};
    CHECK(test_c1_parts(x.p,baseline.p,table.p,routes.p,work,false,false));
    gpu(cudaStreamSynchronize(stream));
    for (bool p5 : {false,true}) for (bool fused : {false,true}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        gpu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        CHECK(test_c1_parts(x.p,got.p,table.p,routes.p,work,p5,fused));
        gpu(cudaStreamEndCapture(stream,&graph));
        size_t nodes{};
        gpu(cudaGraphGetNodes(graph,nullptr,&nodes));
        CHECK(nodes == (fused ? 3u : 4u));
        gpu(cudaGraphInstantiate(&exec,graph,0));
        for (int pattern : {0xff,0xa5}) {
            gpu(cudaMemsetAsync(scratch.p,pattern,scratch.size,stream));
            gpu(cudaMemsetAsync(got.p,pattern,hidden*sizeof(float),stream));
            gpu(cudaGraphLaunch(exec,stream));
            gpu(cudaStreamSynchronize(stream));
            CHECK(Error(baseline.p,got.p,hidden).cosine_sim >= .99999);
        }
        gpu(cudaGraphExecDestroy(exec));
        gpu(cudaGraphDestroy(graph));
    }
    gpu(cudaStreamDestroy(stream));
}

void packed_projection_parity(const QsaPage* pages) {
    packed_block_parity();
    packed_qsa_parity();
    packed_gdn_parity();
    c1_graph_parity();
    constexpr unsigned width = q_heads*head_dim, dense = index_top_k*pool_ratio;
    std::mt19937 rng(61);
    auto draw = [&] { return std::uniform_real_distribution<float>(-1.f,1.f)(rng); };
    for (unsigned layer : {0u,3u}) for (unsigned count : {64u,131u,512u}) {
        const unsigned first = count == 131 ? dense-count : 0;
        const unsigned np = (first+count+page_tokens-1)/page_tokens;
        Buffer<QsaPage> storage(np*(layer+1));
        Buffer<uint8_t*> pointers(np);
        for (unsigned j = 0; j < np; ++j) {
            pointers[j] = reinterpret_cast<uint8_t*>(storage.p+j*(layer+1));
            storage[j*(layer+1)+layer] = pages[j];
        }
        Buffer<BatchRow> tokens(count);
        Buffer<float> query(count*width), result(query.size), expected(query.size);
        for (unsigned j = 0; j < count; ++j) {
            tokens[j].pages = pointers.p;
            tokens[j].pos = first+j;
        }
        std::generate_n(query.p,query.size,draw);
        std::fill_n(result.p,result.size,NAN);
        gpu(test_qg4(tokens.p,count,layer,query.p,expected.p,query.p,false));
        gpu(test_qg4(tokens.p,count,layer,query.p,result.p,query.p,true));
        gpu(cudaDeviceSynchronize());
        CHECK(Error(expected.p,result.p,query.size).cosine_sim >= .99999);
    }
}
} // namespace
#endif
