#include "../core/check.hpp"
#include "core/sampling_parallel.hpp"
#include "models/qwen38_fn/qwen38_dspark.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace hdlab;
using namespace hdlab::qwen38::dspark;
using hdlab::qwen38::ProposeParams;

namespace {
template<class T> struct Array {
    T* p{};
    explicit Array(size_t n) {
        CHECK(cudaMallocManaged(&p,n*sizeof(T)) == cudaSuccess);
        std::fill_n(p,n,T{});
    }
    ~Array() { CHECK(cudaFree(p) == cudaSuccess); }
    T& operator[](size_t i) { return p[i]; }
};
constexpr uint64_t seed = 0xfdee1728a1ULL, start = (1ULL<<40)+7;

void walk(cudaStream_t stream) {
    Array<TopKRow> rows(B-1);
    Array<MarkovScratch> scratch(1);
    Array<ProposeParams> params(1);
    Array<DraftProposal> proposals(B-1);
    Array<int32_t> ids(B-1);
    Array<float> confidence(B-1), hidden(B*H);
    Array<uint16_t> w1(shortlist*M), w2(shortlist*M), weight(H+M), bias(1);
    for (unsigned i = 0; i < shortlist; ++i) {
        // Each preceding choice promotes a different token on the next step.
        w1[i*M+i%M] = quant::to_bf16(1.f);
        w2[((i+1)%shortlist)*M+i%M] = quant::to_bf16(1.f);
        for (unsigned r = 0; r < B-1; ++r)
            rows[r].candidates[i] = {i == 0 ? 100.f : i < 24 ? 0.f : -100.f,i};
    }
    for (unsigned r = 0; r < B-1; ++r) rows[r].candidates[500] = {0.f,2};
    auto scalar = [](uint16_t* p) { return Scalars{reinterpret_cast<uint8_t*>(p)}; };
    Sample s{scalar(w1.p),scalar(w2.p),scalar(weight.p),scalar(bias.p),hidden.p,nullptr,
             ids.p,confidence.p,1,0,0,params.p,proposals.p};
    auto& p = params[0];
    p.root = 1;
    p.draft_temp = .7f;
    p.draft_seed = seed;
    p.draft_rng_offset = start;
    p.stop_count = 1;
    p.stops[0] = 0;
    FastOptions opt{nullptr,shortlist,1.f,true};
    markov_topk_fused_kernel<<<1,sample_threads,0,stream>>>(s,rows.p,shortlist,opt);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<DraftProposal> ref(proposals.p,proposals.p+B-1);
    for (unsigned r = 0; r < B-1; ++r) {
        const auto& q = ref[r];
        CHECK(q.count == 16 && q.chosen_id == ids[r]);
        CHECK(q.ids[0] == (r ? ids[r-1] : 1)+1);
        double sum = 0;
        const double u = uniform_word(philox_word(seed ^ draft_seed_tag,start+r));
        int chosen = -1;
        for (unsigned i = 0; i < q.count; ++i) {
            CHECK(q.ids[i] > 0 && q.probs[i] > 0);
            if (i > 1) CHECK(q.ids[i] > q.ids[i-1]);
            for (unsigned j = 0; j < i; ++j) CHECK(q.ids[i] != q.ids[j]);
            sum += q.probs[i];
            if (chosen < 0 && u < sum) chosen = q.ids[i];
        }
        CHECK(std::abs(sum-1) < 1e-6 && chosen == q.chosen_id);
        CHECK(std::abs(confidence[r]-std::log(q.chosen_prob)) < 1e-6);
    }
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    CHECK(cudaMemsetAsync(scratch.p,0,sizeof(MarkovScratch),stream) == cudaSuccess);
    for (unsigned r = 0; r < B-1; ++r)
        markov_step_kernel<<<markov_ctas,markov_step_threads,0,stream>>>(s,rows.p,scratch.p,r,shortlist,opt);
    CHECK(cudaStreamEndCapture(stream,&graph) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,graph,0) == cudaSuccess);
    for (int replay = 0; replay < 2; ++replay) {
        std::fill_n(proposals.p,B-1,DraftProposal{});
        CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(!scratch[0].stopped && !std::memcmp(proposals.p,ref.data(),ref.size()*sizeof(DraftProposal)));
        for (unsigned r = 0; r < B-1; ++r) CHECK(ids[r] == ref[r].chosen_id);
    }
    // The same captured walk must honor new parameters on each replay.
    p.draft_temp = 0;
    CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess && ids[0] == 0);
    p.draft_temp = 1.f;
    for (unsigned r = 0; r < B-1; ++r)
        for (auto& item : rows[r].candidates) item.score = -INFINITY;
    CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(proposals[0].count == 1 && proposals[0].chosen_prob == 1 && ids[0] == 0);
    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
    CHECK(cudaGraphDestroy(graph) == cudaSuccess);
}

__global__ void propose_rows(const ProposeParams* params,const TopKRow* row,const float* scores,
                             DraftProposal* q,int32_t* ids,float* confidence) {
    Sample s{};
    s.params = params+blockIdx.x;
    s.proposals = q+blockIdx.x;
    s.ids = ids+blockIdx.x;
    s.confidence = confidence+blockIdx.x;
    sample_dspark_top16(s,*row,scores,0,shortlist,{});
}

void statistics(cudaStream_t stream) {
    constexpr unsigned n = 4096, rounds = 48, words = 8, stride = 1536;
    Array<TopKRow> row(1);
    Array<float> scores(shortlist), logits(words), confidence(n);
    Array<int32_t> ids(n);
    Array<ProposeParams> params(n);
    Array<DraftProposal> q(n);
    Array<SampleInput> in(n);
    Array<SampleBuffers> buf(n);
    Array<SampleOutput> out(n);
    Array<SampleStatus> status(n);
    Array<Candidate> work(n*stride);
    for (unsigned i = 0; i < shortlist; ++i) {
        row[0].candidates[i].id = i;
        scores[i] = i < words ? (i == 0 ? 100.f : .25f*i) : -INFINITY;
    }
    for (unsigned i = 0; i < words; ++i) logits[i] = -.31f*i;
    for (float temp : {.7f,1.f}) {
        SamplingParams p{};
        p.temperature = temp;
        p.top_p = .93f;
        p.top_k = 7;
        p.min_p = .12f;
        p.rng_seed = seed;
        // EOS is excluded only from q. Target sampling must recover its mass.
        double prob[words]{}, mass = 0;
        for (unsigned i = 0; i < p.top_k; ++i) {
            double w = std::exp(double(logits[i])/temp);
            if (w >= p.min_p) mass += prob[i] = w;
        }
        const double threshold = mass*p.top_p;
        mass = 0;
        for (double& w : prob) {
            if (mass >= threshold) w = 0;
            mass += w;
        }
        unsigned hist[words]{}, accepted = 0;
        for (unsigned pass = 0; pass < rounds; ++pass) {
            for (unsigned i = 0; i < n; ++i) {
                p.rng_offset = start+pass*n+i;
                params[i] = {nullptr,nullptr,0,0,0,temp,1,seed,p.rng_offset,{0}};
                in[i] = {logits.p,words,nullptr,{},{},p,0,q.p+i};
                buf[i] = {work.p+i*stride,stride};
            }
            propose_rows<<<n,32,0,stream>>>(params.p,row.p,scores.p,q.p,ids.p,confidence.p);
            CHECK(launch_sample_parallel(in.p,buf.p,out.p,status.p,n,stream) == cudaSuccess);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
            for (unsigned i = 0; i < n; ++i) {
                CHECK(status[i] == SampleStatus::Ok && out[i].next_rng_offset == start+pass*n+i+1);
                CHECK(ids[i] > 0 && ids[i] < int(words) && q[i].count == words-1);
                CHECK(out[i].chosen.token < words);
                const double u = uniform_word(philox_word(seed,start+pass*n+i));
                const bool accept = u*q[i].chosen_prob < prob[ids[i]]/mass;
                CHECK(accept == (out[i].chosen.token == unsigned(ids[i])));
                ++hist[out[i].chosen.token];
                accepted += out[i].chosen.token == unsigned(ids[i]);
            }
        }
        double tvd = 0, chi = 0;
        for (unsigned i = 0; i < words; ++i) {
            const double expected = prob[i]/mass*n*rounds, diff = hist[i]-expected;
            if (expected) chi += diff*diff/expected;
            else CHECK(!hist[i]);
            tvd += std::abs(diff)/(2*n*rounds);
        }
        CHECK(accepted && accepted < n*rounds && tvd < .007 && chi < 30.);
    }
}

void projection(cudaStream_t stream) {
    constexpr unsigned in = H, out = K;
    Array<uint16_t> data(in*out);
    Array<float> x(32*in), y(32*out), fused(32*out);
    Array<unsigned> skip(1);
    Weight w{};
    w.layout = {out,in};
    w.bf16_data = data.p;
    Workspace ws{skip.p,sizeof(unsigned),stream};
    for (unsigned i = 0; i < in*out; ++i) data[i] = quant::to_bf16(float(int(i%29)-14)/128);
    for (unsigned i = 0; i < 32*in; ++i) x[i] = float(int(i%37)-18)/73;
    for (unsigned n : {1,6,7,32}) {
        CHECK(Project{}(ws,w,x.p,y.p,n,in,out));
        CHECK(ProjectFused{0,skip.p}(ws,fitq10::Mode::Fast,x.p,n,in,{{&w,fused.p}}));
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        for (unsigned i = 0; i < n*out; ++i) {
            float ref = 0;
            for (unsigned k = 0; k < in; ++k)
                ref = std::fma(x[i/out*in+k],quant::from_bf16(data[i%out*in+k]),ref);
            CHECK(std::abs(ref-y[i]) < 2e-5f && y[i] == fused[i]);
        }
    }
    skip[0] = 1;
    fused[0] = 123.f;
    CHECK(ProjectFused{0,skip.p}(ws,fitq10::Mode::Fast,x.p,1,in,{{&w,fused.p}}));
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess && fused[0] == 123.f);
}
} // namespace

int main() {
    int devices{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaStream_t stream{};
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking) == cudaSuccess);
    walk(stream);
    statistics(stream);
    projection(stream);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
