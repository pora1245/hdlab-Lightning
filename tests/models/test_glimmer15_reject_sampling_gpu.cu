// Run with --host-only for the statistical oracle without initializing CUDA.
#include "core/sampling_ops.hpp"
#include "../core/check.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include "core/sampling_parallel.hpp"
#include "models/muse_glimmer15/glimmer15_dflash2.cuh"
#endif

using namespace hdlab;
constexpr unsigned samples = 200000, batch = 4096, vocab = 8, stride = 1536;
constexpr uint64_t seed = 0x7c91d203abcdeULL, start = (1ULL << 40) + 17;

template<class T> struct Array {
    T* data;
    bool gpu;
    Array(size_t n, bool device) : gpu(device) {
#ifdef __CUDACC__
        if (gpu) {
            CHECK(cudaMallocManaged(&data, n * sizeof(T)) == cudaSuccess);
            return;
        }
#endif
        data = new T[n];
    }
    ~Array() {
#ifdef __CUDACC__
        if (gpu) {
            CHECK(cudaFree(data) == cudaSuccess);
            return;
        }
#endif
        delete[] data;
    }
    T& operator[](unsigned i) { return data[i]; }
};

static DraftProposal proposal(unsigned draw, bool masked) {
    DraftProposal q{{0,1,2,3,4,5}, {.375f,.25f,.1875f,.09375f,.0625f,.03125f}, 0, 0, 6};
    if (masked) q = {{0}, {1.f}, 0, 0, 1};
    double u = uniform_word(philox_word(seed ^ draft_seed_tag,start + draw));
    unsigned i = 0;
    while (i + 1 < q.count && u >= q.probs[i]) u -= q.probs[i++];
    q.chosen_id = q.ids[i];
    q.chosen_prob = q.probs[i];
    return q;
}

static void statistics(bool gpu) {
    Array<float> scores(vocab,gpu);
    Array<unsigned> mask(1,gpu), history(vocab+2,gpu);
    Array<DraftProposal> drafts(batch,gpu);
    Array<SampleInput> inputs(batch,gpu);
    Array<SampleBuffers> buffers(batch,gpu);
    Array<SampleOutput> outputs(batch,gpu);
    Array<SampleStatus> codes(batch,gpu);
    Array<Candidate> scratch(gpu ? batch*stride : vocab,gpu);
    std::vector<SampleOutput> expected(batch);
    mask[0] = 0xfe;
    std::fill_n(history.data,vocab+2,0);
    history[0] = 1;
    history[vocab] = 1;
    history[vocab+1] = 1;
    const float logits[]{2.2f,1.86f,1.55f,1.25f,.88f,.4f,-.55f,-1.4f};
    for (unsigned test=0; test<10; ++test) {
        SamplingParams p{};
        p.temperature = test == 0 ? .5f : test == 1 ? .7f : test == 9 ? 0.f : 1.f;
        if (test == 3) p.top_k = 5;
        if (test == 4) p.top_p = .8f;
        if (test == 5) p.min_p = .05f;
        if (test == 7) p.frequency_penalty = .125f;
        p.rng_seed = seed;
        p.logprobs_requested = true;
        const bool masked = test == 6;
        // Independent reference. The penalized scores are still descending.
        double prob[vocab]{}, mass = 0;
        for (unsigned i=0; i<vocab; ++i) {
            scores[i] = test == 8 ? 0.f : logits[i];
            if ((masked && !i) || (p.top_k && i >= p.top_k)) continue;
            const double score = scores[i] - p.frequency_penalty * (i==0 ? 1 : i==1 ? 2 : 0);
            const double peak = masked ? logits[1] : scores[0] - p.frequency_penalty;
            const double w = p.temperature ? std::exp((score-peak)/p.temperature) : double(i==0);
            if (w >= p.min_p) mass += prob[i] = w;
        }
        if (p.top_p < 1) {
            const double threshold = p.top_p * mass;
            mass = 0;
            for (double& w : prob) {
                if (mass >= threshold) w = 0;
                mass += w;
            }
        }
        for (double& w : prob) w /= mass;
        unsigned hist[vocab]{}, accepted = 0, naive = 0;
        for (unsigned base=0; base<samples; base+=batch) {
            const unsigned n = std::min(batch,samples-base);
            for (unsigned r=0; r<n; ++r) {
                p.rng_offset = start + base + r;
                auto& q = drafts[r] = proposal(base+r,masked);
                auto& in = inputs[r];
                in = {scores.data,vocab,history.data,masked ? TokenMask{mask.data,1} : TokenMask{}, {},p,2,&q};
                buffers[r] = {scratch.data+(gpu ? r*stride : 0),gpu ? stride : vocab};
                auto& out = expected[r];
                Candidate work[vocab];
                CHECK(sample_token(in,{work,vocab},out) == SampleStatus::Ok);
                const unsigned x = q.chosen_id, y = out.chosen.token;
                CHECK(y < vocab && prob[y] > 0);
                CHECK(out.next_rng_offset == p.rng_offset + bool(p.temperature));
                if (p.temperature) {
                    const double u = uniform_word(philox_word(seed,p.rng_offset));
                    const bool accept = u*q.chosen_prob < prob[x];
                    CHECK((y == x) == accept);
                    CHECK(!masked || y != 0);
                    CHECK(std::abs(out.chosen.logprob - std::log(prob[y])) < 1e-6);
                    accepted += accept;
                }
                if (!p.temperature || test == 1) {
                    auto plain = in;
                    plain.proposal = nullptr;
                    SampleOutput ref;
                    CHECK(sample_token(plain,{work,vocab},ref) == SampleStatus::Ok);
                    if (!p.temperature) CHECK(y == ref.chosen.token && out.chosen.logprob == ref.chosen.logprob);
                    naive += ref.chosen.token == x;
                }
                ++hist[y];
            }
#ifdef __CUDACC__
            if (gpu) for (bool parallel : {false,true}) {
                if (parallel)
                    CHECK(launch_sample_parallel(inputs.data,buffers.data,outputs.data,codes.data,n,nullptr) == cudaSuccess);
                else
                    sample_rows<<<(n+127)/128,128>>>(inputs.data,buffers.data,outputs.data,codes.data,n);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                for (unsigned i=0; i<n; ++i) {
                    CHECK(codes[i] == SampleStatus::Ok);
                    CHECK(outputs[i].chosen.token == expected[i].chosen.token);
                    CHECK(outputs[i].next_rng_offset == expected[i].next_rng_offset);
                    CHECK(outputs[i].chosen.logprob == expected[i].chosen.logprob);
                }
            }
#endif
        }
        double tv = 0, worst = 0;
        for (unsigned i=0; i<vocab; ++i) {
            const double err = std::abs(double(hist[i])/samples-prob[i]);
            tv += .5*err;
            worst = std::max(worst,err);
        }
        std::printf("case %u TV %.6f max %.6f accepted %u naive %u\n",test,tv,worst,accepted,naive);
        CHECK(tv <= .003 && worst < .004);
        if (test == 1) CHECK(accepted > naive + samples/3);
    }
}

#ifdef __CUDACC__
// Force rank refinement beyond the compact 1024-entry window, with ties
// across both filter boundaries. Exercise the small-scratch path as well.
static void wide_residual() {
    constexpr unsigned width = 4096, rows = 16;
    Array<float> scores(width,true);
    std::fill_n(scores.data,width,0.f);
    Array<DraftProposal> q(rows,true);
    Array<SampleInput> in(rows,true);
    Array<SampleBuffers> buf(rows,true);
    constexpr unsigned large = 8192;
    Array<Candidate> work(rows*large,true);
    Array<Logprob> tops(rows*3,true);
    Array<SampleOutput> out(rows,true);
    Array<SampleStatus> status(rows,true);
    SampleOutput expected[rows];
    std::vector<Candidate> scratch(width);
    for (unsigned i=0; i<rows; ++i) {
        SamplingParams p{};
        p.top_k = 3072;
        p.top_p = .75f;
        p.logprobs_requested = true;
        p.logprobs_k = 3;
        p.rng_seed = seed;
        p.rng_offset = start+i;
        const int x = i%2 ? 2304 : 0;
        q[i] = {{x},{1.f},x,1.f,1};
        in[i] = {scores.data,width,nullptr,{},{},p,0,q.data+i};
        buf[i] = {work.data+i*large,i%4 < 2 ? 1u : large,tops.data+3*i,3};
        Logprob ref[3];
        CHECK(sample_token(in[i],{scratch.data(),width,ref,3},expected[i]) == SampleStatus::Ok);
    }
    CHECK(launch_sample_parallel(in.data,buf.data,out.data,status.data,rows,nullptr) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    for (unsigned i=0; i<rows; ++i) {
        CHECK(status[i] == SampleStatus::Ok && out[i].chosen.token == expected[i].chosen.token);
        CHECK(out[i].chosen.logprob == expected[i].chosen.logprob && out[i].chosen.token < 2304);
        CHECK(out[i].top_count == 3 && out[i].next_rng_offset == start+i+1);
        for (unsigned j=0; j<3; ++j)
            CHECK(tops[i*3+j].token == j && tops[i*3+j].logprob == expected[i].chosen.logprob);
    }
}

// Compare full-width vectorized rows to the FP64 penalty path with an
// all-zero history. Include near-boundary nuclei, masked rejections and
// broad rows that cannot fit in the compact list.
static void full_width() {
    constexpr unsigned width = 202048, rows = 16, capacity = 8192;
    Array<float> scores(width,true);
    Array<unsigned> history(width,true), mask(width/32,true);
    Array<SampleInput> inputs(rows,true);
    Array<SampleBuffers> work(rows,true);
    Array<Candidate> scratch(rows*capacity,true);
    Array<DraftProposal> q(rows,true);
    Array<SampleOutput> result(rows,true);
    Array<SampleStatus> code(rows,true);
    std::fill_n(history.data,width,0u);
    std::fill_n(mask.data,width/32,0xfefefefeu);
    SampleOutput ref[rows];
    for (unsigned b=0;b<16;++b) {
        for (unsigned i=0;i<width;++i) {
            float d = ((i*7919u+b*13u)%32749)/32749.f;
            scores[i] = i<32 ? -.125f*i : -10.f-d*(b+1);
            if (b==0) scores[i] = -d;
            if (b==1) scores[i] = i<3 ? 0.f : -1000.f;
        }
        for (unsigned i=0;i<rows;++i) {
            SamplingParams p{};
            p.temperature = .6f;
            p.top_p = i<8 ? .95f : .5f+(int(i)-12)*1.e-7f;
            p.rng_seed = seed;
            p.rng_offset = start+b*rows+i;
            q[i] = proposal(b*rows+i,i%3==0);
            inputs[i] = {scores.data,width,history.data,{mask.data,width/32},{},p,0,i%4 ? q.data+i : nullptr};
            work[i] = {scratch.data+i*capacity,capacity};
        }
        for (bool fast : {false,true}) {
            CHECK(launch_sample_parallel(inputs.data,work.data,result.data,code.data,rows,nullptr)==cudaSuccess);
            CHECK(cudaDeviceSynchronize()==cudaSuccess);
            for (unsigned i=0;i<rows;++i) {
                CHECK(code[i]==SampleStatus::Ok && result[i].chosen.token%8);
                CHECK(result[i].next_rng_offset==start+b*rows+i+1);
                if (fast) {
                    CHECK(result[i].chosen.token==ref[i].chosen.token);
                    CHECK(result[i].chosen.logprob==ref[i].chosen.logprob);
                } else {
                    ref[i] = result[i];
                    inputs[i].counts = nullptr;
                }
            }
        }
    }
}

// Exercise the production layout from the LM head output through the
// four selector walks. Use distinct winning IDs to detect cross-slot writes.
static void four_slot_proposals() {
    using namespace hdlab::glimmer15;
    using namespace hdlab::glimmer15::dflash2;
    constexpr unsigned slots=4, steps=15, rows=slots*steps, width=202048, h=6656;
    DFlash2Engine e;
    auto& cfg = e.cfg;
    cfg.hidden_size = h;
    cfg.vocab_size = width;
    e.layout(cfg,slots,64,0,slots);
    Array<uint8_t> arena(e.bytes,true);
    e.layout(cfg,slots,64,0,slots,arena.data);
    std::memset(arena.data,0,e.bytes);
    Array<float> logits(rows*width,true);
    Array<DraftBlock> blocks(slots,true);
    Array<__nv_bfloat16> code(rows*cfg.selector_rank,true);
    std::memset(code.data,0,rows*cfg.selector_rank*sizeof(*code.data));
    for (unsigned s=0;s<slots;++s)
        blocks[s] = {slots-1-s,0,s*16,16,0,1,.6,0,seed+s,start,{},0,s*steps,steps};
    std::fill_n(logits.data,rows*width,-100.f);
    for (unsigned i=0;i<rows;++i) logits[i*width+i] = 0.f;
    auto* tiles = reinterpret_cast<DraftWinner*>(e.d_h);
    CHECK(tile_count*16*sizeof(DraftWinner) <= h*sizeof(*e.d_h));
    std::memset(e.d_norm,0x55,64*h*sizeof(*e.d_norm));
    std::memset(e.d_conv_in,0x55,64*h*sizeof(*e.d_conv_in));
    dflash2_topk_tiles<false><<<dim3(tile_count,rows),512>>>(logits.data,tiles,nullptr,nullptr);
    dflash2_topk_tiles<true><<<dim3(1,rows),128>>>(nullptr,tiles,e.d_cand_ids,e.d_cand_vals);
    dflash2_selector_walk_kernel<SelectorRowsBF16,true><<<slots,256>>>(
        e.d_cand_ids,e.d_cand_vals,e.d_sel_h,{code.data},{code.data},0,16,cfg.selector_rank,
        e.d_picks,false,{blocks.data,nullptr},{},e.d_proposals,steps);
    CHECK(cudaGetLastError()==cudaSuccess && cudaDeviceSynchronize()==cudaSuccess);
    for (unsigned i=0;i<rows;++i) {
        const auto& q = e.d_proposals[(slots-1-i/steps)*steps+i%steps];
        CHECK(q.chosen_id==int(i) && q.chosen_prob==1. && e.d_picks[i].id==int(i));
    }
    for (auto* ptr : {e.d_norm,e.d_conv_in})
        for (size_t i=0;i<64*h*sizeof(*ptr);++i)
            CHECK(reinterpret_cast<unsigned char*>(ptr)[i]==0x55);
}

static void selector_graph() {
    using namespace hdlab::glimmer15;
    using namespace hdlab::glimmer15::dflash2;
    constexpr unsigned steps = 15, k = 16, rank = 256;
    Array<int32_t> ids(steps*k,true);
    Array<float> logits(steps*k,true);
    Array<__nv_bfloat16> hidden(steps*rank,true), code(k*rank,true);
    Array<DraftBlock> blocks(1,true);
    Array<DraftPick> picks(steps,true);
    Array<DraftProposal> dist(2*steps,true);
    for (unsigned i=0; i<steps*k; ++i) {
        ids[i] = i % k / 2; // duplicate each ID
        logits[i] = -.08f * (i % k);
    }
    std::fill_n(hidden.data,steps*rank,__float2bfloat16(.5f));
    for (unsigned i=0; i<k*rank; ++i) code[i] = __float2bfloat16((i/rank)*.01f);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking) == cudaSuccess);
    auto walk = [&] {
        dflash2_selector_walk_kernel<SelectorRowsBF16,true><<<1,256,0,stream>>>(
            ids.data,logits.data,hidden.data,{code.data},{code.data},0,k,rank,
            picks.data,false,{blocks.data,nullptr},{},dist.data,steps);
        CHECK(cudaGetLastError() == cudaSuccess);
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeRelaxed) == cudaSuccess);
    walk();
    CHECK(cudaStreamEndCapture(stream,&graph) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,graph,0) == cudaSuccess);
    for (float temp : {0.f,.7f,1.f,0.f}) {
        blocks[0] = {1,0,0,steps+1,2,1,temp,1,seed,start,{3},0,0,steps};
        walk();
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        std::vector<DraftPick> ref(picks.data,picks.data+steps);
        std::vector<DraftProposal> q(dist.data+steps,dist.data+2*steps);
        std::memset(picks.data,0xff,steps*sizeof(DraftPick));
        std::memset(dist.data,0,2*steps*sizeof(DraftProposal));
        CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(!std::memcmp(ref.data(),picks.data,steps*sizeof(DraftPick)));
        if (!temp) continue;
        CHECK(!std::memcmp(q.data(),dist.data+steps,steps*sizeof(DraftProposal)));
        for (unsigned i=0; i<steps; ++i) {
            CHECK(q[i].count == 7 && q[i].chosen_id == ref[i].id);
            double sum = 0;
            for (unsigned m=0; m<q[i].count; ++m) {
                CHECK(q[i].ids[m] != 3);
                for (unsigned j=0; j<m; ++j) CHECK(q[i].ids[m] != q[i].ids[j]);
                sum += q[i].probs[m];
            }
            CHECK(std::abs(sum-1) < 1e-6);
        }
    }
    // A corrupt unary score must reach the sampler as an invalid
    // proposal, without an illegal shared read or a poisoned context.
    blocks[0] = {1,0,0,steps+1,2,1,.6,0,seed,start,{},0,0,steps};
    Array<SampleInput> input(1,true);
    Array<SampleBuffers> buffers(1,true);
    Array<SampleOutput> output(1,true);
    Array<SampleStatus> status(1,true);
    Array<float> target(8,true);
    Array<Candidate> scratch(8,true);
    std::fill_n(target.data,8,0.f);
    buffers[0] = {scratch.data,8};
    for (float bad : {NAN, INFINITY, 0.f}) {
        logits[0] = bad;
        CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(dist[steps].chosen_id >= 0 && dist[steps].chosen_id < 8);
        input[0] = {target.data,8,nullptr,{},{},{},0,&dist[steps]};
        const auto expected = std::isfinite(bad) ? SampleStatus::Ok : SampleStatus::Invalid;
        CHECK(sample_token(input[0],buffers[0],output[0]) == expected);
        CHECK(launch_sample_parallel(input.data,buffers.data,output.data,status.data,1,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(status[0] == expected);
    }
    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
    CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
#endif

int main(int argc, char** argv) {
    const bool gpu = !(argc == 2 && !std::strcmp(argv[1],"--host-only"));
    statistics(gpu);
#ifdef __CUDACC__
    if (gpu) {
        wide_residual();
        full_width();
        selector_graph();
        four_slot_proposals();
    }
#endif
}
