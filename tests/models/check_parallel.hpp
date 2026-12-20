#pragma once
#include "../core/check.hpp"
#include "models/qwen38_fn/qwen38_live.hpp"
#include "core/sampling_ops.hpp"
#include <cstring>
#include <memory>
#include <vector>

namespace hdlab::qwen38::parity {
template<class T> struct Buffer {
    T* p;
    explicit Buffer(unsigned n = 1) {
#ifdef HDLAB_HAS_CUDA
        CHECK(cudaMallocManaged(&p,n*sizeof(T)) == cudaSuccess);
        std::uninitialized_value_construct_n(p,n);
#else
        p = new T[n]();
#endif
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
#ifdef HDLAB_HAS_CUDA
        CHECK(cudaFree(p) == cudaSuccess);
#else
        delete[] p;
#endif
    }
    T& operator[](unsigned i) { return p[i]; }
};

inline void finish() {
#ifdef HDLAB_HAS_CUDA
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
#endif
}

inline void exact() {
    constexpr unsigned max_k = 264;
    Buffer<uint8_t> raw(256*max_k*4+16);
    Buffer<float> x(65*max_k+1), y(65*256), single(256);
    for (unsigned i = 0; i <= 65*max_k; ++i) x[i] = float(int(i*13%37)-18)/97;
    for (auto type : {Dtype::Bf16,Dtype::F16,Dtype::F32}) {
        for (unsigned shift : {0u,1u}) {
            auto* bytes = raw.p+shift;
            for (unsigned i = 0; i < 256*max_k; ++i) {
                const float a = float(int(i*17%53)-26)/151;
                if (type == Dtype::F32) std::memcpy(bytes+4*i,&a,4);
                else quant::store16(bytes+2*i,type == Dtype::Bf16 ? quant::to_bf16(a) :
                    uint16_t((i%2 ? 0x8000 : 0) | (0x2800+i%2048)));
            }
            for (unsigned rows : {1,4,48,256}) {
                for (unsigned count : {1,3,4,5,8,9,16,33,65}) {
                    const unsigned cols = shift && count%2 ? 259 : max_k;
                    Tensor w{{},bytes,type,rows,cols};
                    std::fill_n(y.p,count*rows,NAN);
                    CHECK(test_exact(w,x.p+shift,y.p,count));
                    finish();
                    for (unsigned r = 0; r < count; ++r)
                        for (unsigned j = 0; j < rows; ++j)
                            CHECK(std::abs(y[r*rows+j]-w.dot(x.p+shift+r*cols,j)) < 1e-5f);
                }
                const unsigned cols = shift ? 259 : max_k;
                Tensor w{{},bytes,type,rows,cols};
                for (unsigned count : {9,17}) {
                    std::fill_n(y.p,count*rows,NAN);
                    CHECK(test_exact(w,x.p+shift,y.p,count));
                    finish();
                    for (unsigned r = 0; r < count; ++r) {
                        CHECK(test_exact(w,x.p+shift+r*cols,single.p,1));
                        finish();
                        for (unsigned j = 0; j < rows; ++j)
                            CHECK(std::memcmp(&y[r*rows+j],&single[j],sizeof(float)) == 0);
                    }
                }
            }
        }
    }
}

inline Tensor weights(float* p,unsigned cols) {
    return {{},reinterpret_cast<uint8_t*>(p),Dtype::F32,1,cols};
}

inline void norms() {
    constexpr unsigned width = 259, heads = 3, rows = 2, n = width*heads*rows;
    Buffer<float> x(n), z(n), gain(width*heads);
    for (unsigned i = 0; i < width*heads; ++i) gain[i] = float(i%11)/32;
    for (unsigned mode : {0,1,2,3}) {
        const bool gated = mode >= 2;
        const float scale = mode ? 0.f : .125f;
        const Tensor w = mode == 0 || mode == 3 ? Tensor{} :
            weights(gain.p,gated ? width : width*heads);
        std::vector<float> expected(n);
        for (unsigned h = 0; h < rows*heads; ++h) {
            float sum = 0;
            for (unsigned i = h*width; i < (h+1)*width; ++i) {
                z[i] = float(int(i%13)-6)/8;
                x[i] = float(int(i%31)-15)/16;
                sum = std::fma(x[i],x[i],sum);
            }
            const float inv = scale ? scale/std::sqrt(sum+1e-6f) : 1/std::sqrt(sum/width+1e-6f);
            for (unsigned i = h*width; i < (h+1)*width; ++i) {
                const float g = w.raw ? gain[i%w.cols] : 0;
                expected[i] = x[i]*inv*(gated ? (w.raw ? g : 1.f)*sigmoid(z[i]) : 1+g);
            }
        }
        CHECK(test_norm(x.p,gated ? z.p : nullptr,w,rows,heads,width,scale));
        finish();
        for (unsigned i = 0; i < n; ++i) CHECK(std::abs(x[i]-expected[i]) < 1e-5f);
    }
}

inline void ple() {
    constexpr unsigned width = 4*hidden, rows = 17, split = 12;
    Buffer<BatchRow> meta(rows);
    Buffer<float> x(rows*width), k(rows*width), val(rows*hidden), taps(4*width), gain(width);
    Buffer<float> v(rows*width), vn(rows*width), history(18*width);
    std::vector<float> expected(rows*width), normalized(rows*width);
    meta[1].start = split;
    for (unsigned i = 0; i < width; ++i) gain[i] = float(i%9)/64;
    for (unsigned i = 0; i < 4*width; ++i) taps[i] = float(int(i%17)-8)/64;
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned seq = r >= split;
        meta[r].state = reinterpret_cast<uint8_t*>(history.p+seq*9*width);
        meta[r].count = seq ? rows-split : split;
        meta[r].pos = r-seq*split;
        for (unsigned i = 0; i < hidden; ++i) val[r*hidden+i] = float(int((r+i)%19)-9)/16;
        for (unsigned h = 0; h < 4; ++h) {
            const auto first = r*width+h*hidden;
            float sk = 0, sq = 0;
            for (unsigned i = first; i < first+hidden; ++i) {
                x[i] = float(int(i%23)-11)/16;
                k[i] = float(int(i%29)-14)/32;
                sk += k[i]*k[i];
                sq += x[i]*x[i];
            }
            double dot = 0, sv = 0;
            for (unsigned i = first; i < first+hidden; ++i) {
                const double g = 1+gain[i%width];
                dot += k[i]*x[i]*g*g;
            }
            dot /= std::sqrt((sk/hidden+1e-6)*(sq/hidden+1e-6)*hidden);
            const double sig = 1/(1+std::exp(-std::copysign(std::sqrt(std::max(std::abs(dot),1e-6)),dot)));
            for (unsigned i = first; i < first+hidden; ++i) {
                const double a = sig*val[r*hidden+i%hidden];
                sv += a*a;
            }
            for (unsigned i = first; i < first+hidden; ++i) {
                const double a = sig*val[r*hidden+i%hidden];
                normalized[i] = a/std::sqrt(sv/hidden+1e-6)*(1+gain[i%width]);
                double conv = 0;
                for (unsigned t = 0; t < 4 && 3*t <= meta[r].pos; ++t)
                    conv += normalized[i-3*t*width]*taps[4*(i%width)+3-t];
                expected[i] = x[i]+a+conv/(1+std::exp(-conv));
            }
        }
    }
    CHECK(test_ple(meta.p,rows,2,k.p,val.p,x.p,weights(gain.p,width),weights(taps.p,4*width),v.p,vn.p));
    finish();
    for (unsigned i = 0; i < rows*width; ++i) {
        CHECK(std::abs(x[i]-expected[i]) < 1e-5f);
        const unsigned r = i/width;
        if (r < split-9) continue;
        const unsigned slot = (r >= split)*9+meta[r].pos%9;
        CHECK(std::abs(history[slot*width+i%width]-normalized[i]) < 1e-5f);
    }
}

inline void routing() {
    Buffer<float> x(2*experts);
    for (unsigned i = 0; i < experts; ++i) x[experts+i] = float((i*71)%113)/7;
    Route ref[2*top_k];
    CHECK(route({x.p,2*experts},ref));
    for (unsigned i = 0; i < top_k; ++i) {
        CHECK(ref[i].expert == i && std::abs(ref[i].weight-1.f/top_k) < 1e-5f);
        const auto id = ref[top_k+i].expert;
        CHECK(id < experts);
        if (i) {
            const auto prev = ref[top_k+i-1].expert;
            CHECK(x[experts+prev] > x[experts+id] ||
                  (x[experts+prev] == x[experts+id] && prev < id));
        }
    }
#ifdef HDLAB_HAS_CUDA
    Buffer<Route> out(2*top_k);
    CHECK(launch_route(x.p,out.p,2,nullptr) == cudaSuccess);
    finish();
    for (unsigned i = 0; i < 2*top_k; ++i) {
        CHECK(out[i].row == ref[i].row && out[i].expert == ref[i].expert);
        CHECK(out[i].output_order == ref[i].output_order);
        CHECK(std::abs(out[i].weight-ref[i].weight) < 1e-5f);
    }
#endif
}

inline void sampling() {
    constexpr unsigned n = 521, words = (n+31)/32;
    Buffer<float> logits(n);
    Buffer<uint32_t> counts(n), grammar(words), guard(words);
    Buffer<SampleInput> inputs;
    Buffer<SampleBuffers> buffers;
    Buffer<Logprob> top(5);
    Buffer<SampleOutput> out;
    Buffer<SampleStatus> status;
    auto& in = inputs[0];
    in.logits = logits.p;
    in.vocab = n;
    auto& p = in.params;
    p.temperature = 0;
    p.rng_offset = UINT64_MAX;
    buffers[0] = {nullptr,0,top.p,5};
    auto check = [&](SampleStatus expected,unsigned token = 0) {
        SampleOutput ref{};
        Logprob cpu[5]{};
        CHECK(sample_token(in,{nullptr,0,cpu,buffers[0].top_capacity},ref) == expected);
        if (expected == SampleStatus::Ok) {
            CHECK(ref.chosen.token == token && ref.chosen.logprob <= 0);
            CHECK(ref.top_count == std::min(p.logprobs_k,in.grammar.words ? 1u : 3u) && ref.next_rng_offset == UINT64_MAX);
            if (ref.top_count) CHECK(cpu[0].token == token && cpu[0].logprob == ref.chosen.logprob);
        }
#ifdef HDLAB_HAS_CUDA
        status[0] = SampleStatus::RngExhausted;
        out[0] = {};
        top[0] = {};
        CHECK(launch_sample(inputs.p,buffers.p,out.p,status.p,nullptr,!p.logprobs_k) == cudaSuccess);
        finish();
        CHECK(status[0] == expected);
        if (expected == SampleStatus::Ok) {
            CHECK(out[0].chosen.token == token && std::abs(out[0].chosen.logprob-ref.chosen.logprob) < 1e-4f);
            CHECK(out[0].top_count == ref.top_count && out[0].next_rng_offset == p.rng_offset);
            for (unsigned j = 0; j < ref.top_count; ++j)
                CHECK(top[j].token == cpu[j].token && std::abs(top[j].logprob-cpu[j].logprob) < 1e-4f);
        }
#endif
    };
    std::fill_n(logits.p,n,-INFINITY);
    check(SampleStatus::Empty);
    logits[101] = logits[256] = logits[520] = 5;
    for (unsigned k : {0,1,5}) {
        p.logprobs_requested = k != 0;
        p.logprobs_k = k;
        check(SampleStatus::Ok,101);
    }
    in.counts = counts.p;
    counts[101] = 2;
    p.repetition_penalty = 1.5f;
    p.presence_penalty = .5f;
    p.frequency_penalty = .25f;
    check(SampleStatus::Ok,256);
    logits[101] = -1;
    logits[256] = logits[520] = -3;
    check(SampleStatus::Ok,101);
    // A sub-ULP penalty must break the tie before rounding to float.
    logits[101] = logits[256] = logits[520] = 5;
    p.repetition_penalty = 1;
    p.frequency_penalty = 0;
    p.presence_penalty = 1e-8f;
    check(SampleStatus::Ok,256);
    in.grammar = {grammar.p,words};
    in.lang_guard = {guard.p,words};
    check(SampleStatus::Empty);
    for (unsigned id : {101,256,520}) {
        if (id != 256) grammar[id/32] |= 1u<<(id%32);
        if (id != 101) guard[id/32] |= 1u<<(id%32);
    }
    check(SampleStatus::Ok,520);
    logits[7] = NAN;
    check(SampleStatus::Numerical);
    logits[7] = INFINITY;
    check(SampleStatus::Numerical);
    logits[7] = -INFINITY;
    grammar[words-1] |= 1u<<31;
    check(SampleStatus::Invalid);
    grammar[words-1] &= ~(1u<<31);
    buffers[0].top_capacity = 4;
    check(SampleStatus::Capacity);
    p.logprobs_requested = false;
    check(SampleStatus::Invalid);
}

inline void check_parallel() {
    exact();
    norms();
    ple();
    routing();
    sampling();
    std::puts("Exact, Norm, PLE, router and greedy parity passed");
}
} // namespace hdlab::qwen38::parity
