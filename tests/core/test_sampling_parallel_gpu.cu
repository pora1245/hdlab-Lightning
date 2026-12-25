#include "core/sampling_parallel.hpp"
#include "check.hpp"
#include "sampling_extremes.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace hdlab;

static void check(cudaError_t code) {
    if (code == cudaSuccess) return;
    std::fprintf(stderr,"%s\n",cudaGetErrorString(code));
    std::exit(1);
}

template<class T> struct Managed {
    T* data{};
    explicit Managed(size_t n) { check(cudaMallocManaged(&data,n*sizeof(T))); }
    ~Managed() { check(cudaFree(data)); }
    T& operator[](size_t i) { return data[i]; }
};

enum class Case { Filtered, Uniform, Nan, Inf, Empty, Ties, Boundary };
constexpr unsigned max_rows = 32, width = 2048, wide = 32768, k = 5;

int main() {
    for (unsigned sms : {24u,28u,46u,76u,82u,84u,108u,128u,132u,170u}) {
        for (unsigned rows = 1; rows <= 256; ++rows) {
            unsigned n = sampling_parts(rows,sms);
            CHECK(n && n <= sampling_parts(rows) && rows*n <= 256);
        }
    }
    Managed<float> logits(wide);
    Managed<unsigned> counts(wide), guard(wide/32), masks(max_rows*wide/32);
    Managed<SampleInput> inputs(max_rows);
    Managed<SampleBuffers> buffers(max_rows);
    Managed<Candidate> scratch(max_rows*wide);
    Managed<Logprob> top(max_rows*k);
    Managed<SampleOutput> results(max_rows);
    Managed<SampleStatus> codes(max_rows);
    std::vector<Candidate> work(wide);
    unsigned tests = 0;
    auto run = [&](unsigned rows, unsigned vocab, Case mode, SamplingParams p) {
        for (unsigned i=0; i<vocab; ++i) {
            logits[i] = mode == Case::Uniform || mode == Case::Ties ? 0.f :
                float(int((i*7919u)%32749)-16374)/2048.f;
            counts[i] = i%7 ? 0 : 1+i%4;
        }
        if (mode == Case::Boundary) {
            logits[0] = 0;
            logits[1] = -.1f;
        }
        if (mode == Case::Nan) logits[1] = NAN;
        if (mode == Case::Inf) logits[2] = INFINITY;
        const unsigned words = vocab/32;
        for (unsigned i=0; i<words; ++i) guard[i] = mode == Case::Empty ? 0 : 0xeeeeeeeeu;
        SampleOutput expected[max_rows]{};
        SampleStatus status[max_rows]{};
        Logprob reference[max_rows][k]{};
        for (unsigned r=0; r<rows; ++r) {
            auto* mask = masks.data+r*words;
            for (unsigned i=0; i<words; ++i) mask[i] = ~(1u<<((i+r+1)%32));
            p.rng_seed = 0x123456789abcdefULL+r;
            p.rng_offset = (1ULL<<40)+r+tests;
            SampleInput in{logits.data,vocab};
            if (mode != Case::Uniform && mode != Case::Boundary) {
                in.grammar = {mask,words};
                in.lang_guard = {guard.data,words};
                if (mode == Case::Filtered) in.counts = counts.data;
            }
            in.params = p;
            inputs[r] = in;
            const unsigned stride = vocab == wide ? wide : width/rows;
            buffers[r] = {scratch.data+r*stride,stride,top.data+r*k,k};
            status[r] = sample_token(in,{work.data(),vocab,reference[r],k},expected[r]);
            codes[r] = SampleStatus::Capacity;
            results[r] = {};
        }
        check(launch_sample_parallel(inputs.data,buffers.data,results.data,codes.data,rows,nullptr,true,tests % 2 ? 28 : 0));
        check(cudaDeviceSynchronize());
        auto equal = [](Logprob a, Logprob b) {
            return a.token == b.token && std::abs(a.logprob-b.logprob) < 1e-4f;
        };
        for (unsigned r=0; r<rows; ++r) {
            const auto& a = expected[r];
            const auto& b = results[r];
            bool ok = codes[r] == status[r];
            if (ok && status[r] == SampleStatus::Ok) {
                ok = equal(a.chosen,b.chosen) && a.next_rng_offset == b.next_rng_offset &&
                     a.top_count == b.top_count;
                for (unsigned j=0; j<a.top_count; ++j)
                    ok &= equal(reference[r][j],top[r*k+j]);
            }
            if (!ok) {
                std::fprintf(stderr,"case %u mode %u rows %u row %u T %g k %u p %g min %g "
                    "CPU %u/%u/%g GPU %u/%u/%g\n",tests,unsigned(mode),rows,r,p.temperature,
                    p.top_k,p.top_p,p.min_p,unsigned(status[r]),a.chosen.token,a.chosen.logprob,
                    unsigned(codes[r]),b.chosen.token,b.chosen.logprob);
                std::exit(1);
            }
        }
        ++tests;
    };
    for (const auto& test : sampling_extremes) {
        for (unsigned i=0; i<test.vocab; ++i) {
            logits[i] = test.logits[i];
            counts[i] = i < 2;
        }
        inputs[0] = {logits.data,test.vocab,counts.data};
        inputs[0].params = test.params();
        buffers[0] = {scratch.data,wide,top.data,k};
        SampleOutput expected{};
        Logprob reference[2]{};
        CHECK(sample_token(inputs[0],{work.data(),wide,reference,2},expected) == SampleStatus::Ok);
        codes[0] = SampleStatus::Capacity;
        check(launch_sample_parallel(inputs.data,buffers.data,results.data,codes.data,1,nullptr));
        check(cudaDeviceSynchronize());
        const auto& result = results[0];
        CHECK(codes[0] == SampleStatus::Ok);
        CHECK(result.top_count == (test.temperature ? 1u : 2u));
        CHECK(result.top_count == expected.top_count);
        CHECK(result.next_rng_offset == expected.next_rng_offset);
        auto exact = [](Logprob a, Logprob b) {
            return a.token == b.token && std::isfinite(a.logprob) && a.logprob == b.logprob;
        };
        CHECK(exact(result.chosen,expected.chosen));
        for (unsigned i=0; i<result.top_count; ++i) CHECK(exact(top[i],reference[i]));
        ++tests;
    }
    // Compare batched verify rows against independent CPU histograms,
    // including repeated IDs and a different RNG counter for every row.
    for (float temperature : {0.f, 0.75f}) {
        constexpr unsigned n = 16, v = 32;
        unsigned dense[v]{};
        SampleOutput expected[n]{};
        Logprob reference[n][k]{};
        for (unsigned i = 0; i < v; ++i) {
            logits[i] = 2.f - i * 0.25f;
            dense[i] = counts[i] = i % 5 == 0;
        }
        for (unsigned j = 0; j < n; ++j) {
            counts[v+j] = (j*j + j/3) % 9;
            ++dense[counts[v+j]];
            SamplingParams p{};
            p.temperature = temperature;
            p.presence_penalty = .25f;
            p.frequency_penalty = .5f;
            p.repetition_penalty = 1.25f;
            p.logprobs_requested = true;
            p.logprobs_k = k;
            p.rng_offset = j;
            inputs[j] = {logits.data,v,counts.data,{},{},p,j+1};
            buffers[j] = {scratch.data+j*wide,wide,top.data+j*k,k};
            CHECK(sample_token({logits.data,v,dense,{},{},p},
                               {work.data(),v,reference[j],k},expected[j]) == SampleStatus::Ok);
        }
        check(launch_sample_parallel(inputs.data,buffers.data,results.data,codes.data,n,nullptr));
        check(cudaDeviceSynchronize());
        for (unsigned j = 0; j < n; ++j) {
            auto exact = [](Logprob a, Logprob b) {
                return a.token == b.token && a.logprob == b.logprob;
            };
            CHECK(codes[j] == SampleStatus::Ok);
            CHECK(exact(results[j].chosen,expected[j].chosen));
            CHECK(results[j].next_rng_offset == expected[j].next_rng_offset);
            CHECK(results[j].top_count == expected[j].top_count);
            for (unsigned i = 0; i < expected[j].top_count; ++i)
                CHECK(exact(top[j*k+i],reference[j][i]));
        }
    }
    SamplingParams pair{};
    pair.temperature = 0;
    pair.logprobs_requested = true;
    run(1,2,Case::Uniform,pair);
    if (results[0].top_count || std::abs(results[0].chosen.logprob + std::log(2.f)) > 1e-6f) return 1;
    for (unsigned rows : {1u,2u,4u,8u,16u,32u}) {
        SamplingParams p{};
        p.min_p = 0.904837429523468f;
        p.logprobs_requested = true;
        p.logprobs_k = 2;
        run(rows,2,Case::Boundary,p);
        p = {};
        p.repetition_penalty = 1.2f;
        p.presence_penalty = .25f;
        p.frequency_penalty = .125f;
        for (float temp : {0.f,.2f,.7f,1.f}) {
            p.temperature = temp;
            p.logprobs_requested = false;
            p.logprobs_k = 0;
            run(rows,width,Case::Filtered,p);
            p.logprobs_requested = true;
            p.logprobs_k = k;
            for (auto mode : {Case::Nan,Case::Inf,Case::Empty,Case::Ties}) run(rows,width,mode,p);
            run(rows,wide,Case::Filtered,p);
            run(rows,wide,Case::Uniform,p);
            for (unsigned cap : {0u,1u,5u,50u,width+100})
                for (float nucleus : {.5f,.9f,1.f})
                    for (float minimum : {0.f,.05f}) {
                        p.top_k = cap;
                        p.top_p = nucleus;
                        p.min_p = minimum;
                        run(rows,width,Case::Filtered,p);
                        run(rows,width,Case::Uniform,p);
                    }
            p.top_k = 0;
            p.top_p = 0;
            run(rows,width,Case::Filtered,p);
            p.min_p = 1.1f;
            run(rows,width,Case::Uniform,p);
            p.min_p = 0;
            p.top_p = 1;
        }
    }
    std::printf("%u sampling differential cases passed\n",tests);
}
