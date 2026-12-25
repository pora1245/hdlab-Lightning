#include "models/qwen38_fn/qwen38_dspark.cuh"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hdlab;
using namespace hdlab::qwen38;
using namespace hdlab::qwen38::dspark;

namespace {
void close_to(float x,double ref,double tolerance = 2.e-5) {
    if (std::abs(x-ref) > tolerance) std::fprintf(stderr,"actual %.9g expected %.9g\n",x,ref);
    assert(std::abs(x-ref) <= tolerance);
}
Scalars bf(const uint16_t* p) {
    return {reinterpret_cast<const uint8_t*>(p),Dtype::Bf16};
}
#ifdef HDLAB_DSPARK_TEST_FITQ
// Link FITQ decode, loader and the host build of fitq10_kernels.cu. A zero
// T5 bitstream decodes to -114.5 after centering. Constant input leaves
// only the DC component of the 4096-wide Hadamard transform.
void test_projection(DSparkScratch& s) {
    Weight w{};
    w.layout = {16,Q,fitq10::Code::t5};
    w.rot_in = Q;
    w.rot_out = 1;
    w.g = 1.f/Q;
    std::vector<uint8_t> data(w.bytes());
    w.data = data.data();
    for (unsigned i = 0; i < 16; ++i) data[w.layout.bytes()+2*i+1] = 0x3c;
    std::fill_n(s.base_logits,B*Q,1.f);
    assert(Project{}(s.mma,w,s.base_logits,s.head_hidden,B,Q,16));
    for (unsigned i = 0; i < B*16; ++i) close_to(s.head_hidden[i],-114.5*127);
    Weight other = w;
    other.rot_in = Q/2;
    auto y = s.head_hidden;
    ProjectFused fused;
    assert(fused(s.mma,fitq10::Mode::Fast,s.base_logits,B,Q,
                 {{&w,y+B*16},{&w,y+B*32},{&other,y+B*48}}));
    assert(std::equal(y,y+B*16,y+B*16) && std::equal(y,y+B*16,y+B*32));
    assert(Project{}(s.mma,other,s.base_logits,y,B,Q,16));
    assert(std::equal(y,y+B*16,y+B*48));
    assert(!fused(s.mma,fitq10::Mode::Strict,s.base_logits,B,H,{{&w,y}}));
}

// Independent RHT signs must survive grouping, including with an odd
// row count and with only enough scratch for the sequential fallback.
void test_independent_projection(DSparkScratch& s) {
    Weight w{};
    constexpr unsigned width = 128, size = B*width;
    w.layout = {width,H,fitq10::Code::t5};
    w.rot_in = 512;
    w.rot_out = 1;
    w.g = 1.f/H;
    std::vector<uint8_t> data(w.bytes());
    for (unsigned i = 0; i < width; ++i) data[w.layout.bytes()+2*i+1] = 0x3c;
    auto flipped = data;
    std::fill_n(flipped.data()+w.in_offset(),H/8,0xff);
    w.data = data.data();
    Weight other = w;
    other.data = flipped.data();
    other.sign_in_digest[0] = 1;
    auto x = s.base_logits, y = s.head_hidden;
    std::fill_n(x,B*H,1.f);
    assert(Project{}(s.mma,w,x,y,B,H,width));
    assert(Project{}(s.mma,other,x,y+size,B,H,width));
    assert(y[0] != 0 && y[0] == -y[size]);
    ProjectFused fused{108};
    for (auto bytes : {s.mma.bytes,uint64_t(B*(H+8))}) {
        std::fill_n(y+2*size,3*size,0.f);
        assert(fused({s.mma.data,bytes},fitq10::Mode::Fast,x,B,H,
                     {{&w,y+2*size},{&other,y+3*size},{&w,y+4*size}}));
        assert(std::equal(y,y+2*size,y+2*size) && std::equal(y,y+size,y+4*size));
    }
}

void test_fused_context(DSparkScratch& s,dspark::Weights w) {
    auto make_weight = [](Weight& weight,unsigned rows,unsigned in,std::vector<uint8_t>& data) {
        weight.layout = {rows,in,fitq10::Code::t5};
        weight.rot_in = weight.rot_out = 1;
        weight.g = 1.f/in;
        data.resize(weight.bytes());
        weight.data = data.data();
        for (unsigned i = 0; i < rows; ++i) data[weight.layout.bytes()+2*i+1] = 0x3c;
    };
    std::vector<uint8_t> fc, kv;
    make_weight(w.fc,H,packed,fc);
    // Planning only inspects the views. No projection is launched for these sizes.
    Workspace work{s.mma.data,512ULL*(packed+8)};
    const auto tile = [&](unsigned cap) {
        return context_tile(w.fc,work,s.base_logits,s.head_hidden,cap);
    };
    const auto pre = tile(2048*4*H/packed);
    assert(pre == 512 && 2048/pre == 4);
    assert(tile(128) == 128);
    --work.bytes;
    assert(tile(512) == 256);
    work.bytes = 32ULL*(packed+8);
    assert(tile(512) == 32);
    Weight key{};
    make_weight(key,K,H,kv);
    for (unsigned l = 0; l < L; ++l) {
        auto& a = w.layer[l];
        a.k = a.v = key;
        a.v.g *= l+2;
    }
    std::vector<uint16_t> planes(2*packed);
    for (unsigned l = 0; l < L; ++l)
        std::fill_n(planes.data()+(2*l+1)*H,H,quant::to_bf16(1.f));
    Project single;
    assert(project_context(w,s.mma,s,planes.data(),2,1,1,single));
    std::vector<float> x(packed), output(H+2*L*K);
    auto hid = output.data(), k = hid+H, v = k+L*K;
    auto run = [&](unsigned n) {
        return project_context_fused(w,s.mma,fitq10::Mode::Strict,planes.data(),2,1,n,x.data(),hid,k,v);
    };
    assert(!run(2));
    assert(run(1)); // Ten matching K/V segments require two tables.
    assert(std::equal(x.begin(),x.end(),s.base_logits));
    assert(std::memcmp(hid,s.base_logits+packed,output.size()*sizeof(float)) == 0);
    assert(k[0] != 0 && v[0] != v[(L-1)*K]);
    std::fill(output.begin(),output.end(),0.f);
    assert(project_context_fused(w,s.mma,fitq10::Mode::Fast,planes.data(),2,1,1,x.data(),hid,k,v,108));
    assert(std::memcmp(hid,s.base_logits+packed,output.size()*sizeof(float)) == 0);
    w.layer[0].k.layout.rows += 16;
    assert(!run(1));
}
#endif
void test_strided_taps(DSparkScratch& s) {
    constexpr unsigned stride = 6, offset = 2, n = 3;
    for (unsigned i = 0; i < stride*packed; ++i)
        s.taps[i] = quant::to_bf16(float(i%251));
    assert(map(s.mma,n,packed,PackTapsStrided{s.taps,s.base_logits,stride,offset}));
    for (unsigned r = 0; r < n; ++r)
        for (unsigned l = 0; l < L; ++l)
            for (unsigned j = 0; j < H; ++j)
                assert(s.base_logits[r*packed+l*H+j] ==
                       quant::from_bf16(s.taps[(l*stride+offset+r)*H+j]));
}
void test_context_batch(DSparkScratch& s,const dspark::Weights& w) {
    constexpr unsigned n = 32, stride = n+2;
    std::vector<uint16_t> planes(stride*packed,quant::to_bf16(1.f));
    auto hid = s.base_logits+n*packed, key = hid+n*H, value = key+L*n*K;
    unsigned calls = 0;
    auto project = [&](Workspace ws,const Weight& weight,float* x,float* y,unsigned rows,
                       unsigned in,unsigned out) {
        assert(ws.data == s.mma.data && rows == n);
        if (!calls) {
            assert(&weight == &w.fc && x == s.base_logits && y == hid && in == packed && out == H);
        } else {
            const unsigned layer = (calls-1)/2;
            assert(x == hid && in == H && out == K);
            assert(y == (calls%2 ? key : value)+layer*n*K);
        }
        std::fill_n(y,rows*out,float(++calls));
        return true;
    };
    auto run = [&](unsigned rows,auto& linear) {
        return project_context(w,s.mma,s,planes.data(),stride,1,rows,linear);
    };
    assert(!run(n+1,project) && !calls);
    assert(run(n,project) && calls == 1+2*L);
    close_to(key[L*n*K-1],1.f);
    assert(value[L*n*K-1] == float(calls));
    auto fail = [](Workspace,const Weight&,float*,float*,unsigned,unsigned,unsigned) { return false; };
    assert(!run(n,fail));
}
void test_norm_rope() {
    const auto freq = make_inv_freq(theta);
    const DraftRope phase(12345,theta);
    for (unsigned j = 0; j < 64; ++j) {
        const float t = 12345.f*freq.w[j];
        assert(phase.phase[j].c == std::cos(t) && phase.phase[j].s == std::sin(t));
    }
    float x[] = {3,4,0,-2};
    uint16_t gains[] = {quant::to_bf16(1),0,quant::to_bf16(2),quant::to_bf16(-1)};
    assert(rms({},x,x,1,4,bf(gains)));
    close_to(x[0],3/std::sqrt(7.25+1.e-6));
    assert(x[1] == 0);
    close_to(x[3],2/std::sqrt(7.25+1.e-6));
    float head[D]{};
    head[32] = 2;
    head[96] = -3;
    DraftRope(12345,theta).apply(head);
    double angle = 12345/std::sqrt(1.e7);
    close_to(head[32],2*std::cos(angle)+3*std::sin(angle));
    close_to(head[96],2*std::sin(angle)-3*std::cos(angle));
}
void capture(DSparkScratch& s,unsigned n) {
    std::vector<float> hyper(n*4*H);
    for (unsigned l = 0; l < L; ++l) {
        for (unsigned r = 0; r < n; ++r)
            for (unsigned i = 0; i < 4*H; ++i)
                hyper[r*4*H+i] = float(10*l+r+i/H+i%2);
        assert(map({},n,H,TapHc4Mean{hyper.data(),s.taps+l*n*H}));
    }
}
void test_ingest(DSparkScratch& s,dspark::Weights& w,DraftRing& ring) {
    constexpr unsigned n = 3;
    capture(s,n);
    unsigned calls = 0;
    auto project = [&](Workspace,const Weight& a,float* x,float* y,unsigned rows,
                       unsigned in,unsigned out) {
        ++calls;
        assert(rows == n);
        for (unsigned r = 0; r < n; ++r) {
            if (&a == &w.fc) {
                assert(in == packed && out == H);
                for (unsigned j = 0; j < packed; ++j)
                    assert(x[r*in+j] == 10*(j/H)+r+1.5f+j%2);
                std::fill_n(y+r*H,H,2.f);
            } else {
                assert(in == H && out == K);
                close_to(x[r*H],1);
                unsigned l = (calls-2)/2;
                bool key = &a == &w.layer[l].k;
                assert(key || &a == &w.layer[l].v);
                std::fill_n(y+r*K,K,key ? 3.f : float(l+r+1));
            }
        }
        return true;
    };
    assert(!ingest_context_tile(w,s,ring,0,B+1,project));
    assert(!ingest_context_tile(w,s,ring,1,n,project));
    assert(ingest_context_tile(w,s,ring,0,n,project));
    assert(calls == 11 && ring.committed() == n && ring.end() == n);
    calls = 0;
    auto invalid = [&](Workspace ws,const Weight& a,float* x,float* y,unsigned rows,
                       unsigned in,unsigned out) {
        if (!project(ws,a,x,y,rows,in,out)) return false;
        if (&a == &w.layer[L-1].v) y[(rows-1)*out] = INFINITY;
        return true;
    };
    assert(!ingest_context_tile(w,s,ring,n,n,invalid));
    assert(ring.committed() == n && ring.end() == n);
    for (unsigned i = 0; i < 2*L*8; ++i) {
        float expected[D];
        std::fill_n(expected,D,i%2 ? 3.f+i/16 : 3.f/std::sqrt(9.f+1.e-6f));
        if (!(i%2)) DraftRope(2,1.e7f).apply(expected);
        quant::rht_kv::rotate<D>(expected);
        int8_t codes[D];
        float scale;
        assert(quant::rht_kv::quantize<D>(expected,codes,scale));
        close_to(ring.scale(i,2),scale);
        assert(std::equal(codes,codes+D,ring.codes(i,2)));
    }
}

// Independent dense softmax in the original basis. Include all seven block
// rows even for query zero, with distinct values for each KV group.
void test_attention(DraftRing& ring,DraftLayout layout) {
    std::vector<float> q(B*Q), k(B*K), v(B*K), y(B*Q);
    for (unsigned r = 0; r < B; ++r) {
        for (unsigned h = 0; h < 32; ++h) q[r*Q+h*D] = 2;
        for (unsigned h = 0; h < 8; ++h) {
            k[r*K+h*D] = r+1;
            v[r*K+h*D] = h+(r == 6 ? 20 : 0);
        }
    }
    assert(attention({},ring,layout,4,q.data(),k.data(),v.data(),y.data()));
    for (unsigned r = 0; r < B; ++r)
        for (unsigned g = 0; g < 8; ++g) {
            double mass = 0, sum = 0;
            const double angle = double(ring.committed()+r);
            for (unsigned i = 0; i < ring.size()+B; ++i) {
                double score, value;
                if (i < ring.size()) {
                    float key[D], val[D];
                    const unsigned p = 2*(32+g);
                    for (unsigned j = 0; j < D; ++j) {
                        key[j] = ring.codes(p,i)[j]*ring.scale(p,i);
                        val[j] = ring.codes(p+1,i)[j]*ring.scale(p+1,i);
                    }
                    quant::rht_kv::inverse<D>(key);
                    quant::rht_kv::inverse<D>(val);
                    score = std::cos(angle)*key[0]+std::sin(angle)*key[64];
                    value = val[0];
                } else {
                    unsigned t = i-ring.size();
                    score = (t+1)*std::cos(double(r)-t);
                    value = g+(t == 6 ? 20 : 0);
                }
                double prob = std::exp(2*score/std::sqrt(128.));
                mass += prob;
                sum += prob*value;
            }
            for (unsigned h = 0; h < 4; ++h) close_to(y[r*Q+(4*g+h)*D],sum/mass);
        }
}
void test_proposal(DSparkScratch& s,dspark::Weights& w,DraftRing& ring,DraftLayout layout,
                   unsigned n_query,unsigned sample_off) {
    // Sparse fixtures touch only the root, mask and three Markov rows.
    auto emb = static_cast<uint8_t*>(std::calloc(V,H+2));
    auto w1 = static_cast<uint16_t*>(std::calloc(V,M*2));
    auto w2 = static_cast<uint16_t*>(std::calloc(V,M*2));
    assert(emb && w1 && w2);
    for (unsigned id : {2u,mask_id}) {
        emb[2*id+1] = 0x3c; // FP16 one
        std::fill_n(emb+2*V+id*H,H,id == 2 ? 127 : 129);
    }
    w.embedding = emb;
    w.markov_w1 = bf(w1);
    w.markov_w2 = bf(w2);
    for (unsigned i = 0; i < 3; ++i) {
        w1[i*M+i] = quant::to_bf16(float(i+1));
        w2[((i+1)%3)*M+i] = quant::to_bf16(2);
    }
    w2[M+2] = w2[2]; // prev=2 ties 0 and 1
    uint16_t weight[H+M]{}, bias = quant::to_bf16(-1);
    weight[0] = quant::to_bf16(0.5f);
    for (unsigned i = 0; i < 3; ++i) weight[H+i] = quant::to_bf16(1);
    w.confidence_weight = bf(weight);
    w.confidence_bias = bf(&bias);
    unsigned calls = 0;
    auto project = [&](Workspace,const Weight& a,float* x,float* y,unsigned n,
                       unsigned in,unsigned out) {
        std::fill_n(y,n*out,0.f);
        if (&a == &w.lm_head) {
            assert(n == 6 && in == H && out == V && x == s.head_hidden+sample_off*H);
            for (unsigned i = 0; i < n; ++i) close_to(x[i*H],i || sample_off ? 1.f : -1.f);
            y[5*V+7] = 12; // base logit can override Markov
        } else {
            auto& l = w.layer[calls/7];
            assert(n == n_query);
            if (&a == &l.q) {
                close_to(x[0],-1);
                close_to(x[H],1);
            }
            if (&a == &l.gate || &a == &l.up) std::fill_n(y,n*out,2.f);
            if (&a == &l.down) {
                close_to(x[n*in-1],4/(1+std::exp(-2.)));
                std::fill_n(y,n*out,0.1f);
            }
        }
        ++calls;
        return true;
    };
    std::vector<std::byte> before(layout.bundle_bytes()), after(before.size());
    assert(ring.transfer(before,3,false));
    assert(propose_block(w,s,ring,layout,2,n_query,sample_off,project));
    assert(calls == 36 && ring.end() == 3 && ring.transfer(after,3,false) && before == after);
    for (unsigned i = 0; i < B-1; ++i) {
        assert(s.candidates[i] == (i == 5 ? 7 : int(i%3)));
        double z = (!i && !sample_off ? -0.5 : 0.5)+((i+2)%3);
        close_to(s.confidence[i],1/(1+std::exp(-z)));
    }
    // A full-space root may exceed the number of compact rows.
    const uint32_t ids[] = {0,7};
    w.fc.fast = {ids,2,0.f,false};
    std::fill_n(s.base_logits,2*(B-1),0.f);
    s.base_logits[1] = 10;
    assert(sample_block(w,s,2,2,0,nullptr,fitq10::Mode::Fast));
    assert(s.candidates[0] == 7);
    // Two candidates guarantee a winning mass of at least 0.5. Check
    // every step against the unset cut for both proposal alignments.
    std::array<int32_t,B-1> expected_ids;
    std::array<float,B-1> expected_conf;
    std::copy_n(s.candidates,B-1,expected_ids.begin());
    std::copy_n(s.confidence,B-1,expected_conf.begin());
    w.fc.fast.cut = .4f;
    assert(sample_block(w,s,2,2,0,nullptr,fitq10::Mode::Fast));
    assert(std::equal(expected_ids.begin(),expected_ids.end(),s.candidates));
    for (unsigned i = 0; i < B-1; ++i)
        assert(quant::bits(expected_conf[i]) == quant::bits(s.confidence[i]));
    w.fc.fast.cut = .8f;
    assert(sample_block(w,s,2,2,0,nullptr,fitq10::Mode::Fast));
    assert(s.confidence[0] >= 0 && s.confidence[1] == -1 && s.confidence[B-2] == -1);
    // Three equal scores intentionally stop at 0.4, unlike an unset cut.
    const uint32_t tied[] = {3,4,5};
    w.fc.fast = {tied,3,0.f,false};
    std::fill_n(s.base_logits,3*(B-1),0.f);
    assert(sample_block(w,s,2,3,0,nullptr,fitq10::Mode::Fast));
    assert(s.candidates[0] == 3 && s.confidence[B-2] >= 0);
    w.fc.fast.cut = .4f;
    assert(sample_block(w,s,2,3,0,nullptr,fitq10::Mode::Fast));
    for (unsigned i = 0; i < B-1; ++i)
        assert(s.candidates[i] == 0 && s.confidence[i] == -1.f);
    w.fc.fast.cut = 1.f;
    w.fc.fast.recycle = true;
    *s.params = {nullptr,nullptr,0,2,0,.7f,1,42,100,{4}};
    assert(sample_block(w,s,2,3,0,s.params,fitq10::Mode::Fast));
    for (unsigned i = 0; i < B-1; ++i) {
        const auto& q = s.proposals[i];
        assert(q.count == 2 && q.ids[0] == 3 && q.ids[1] == 5 && q.chosen_prob == .5f);
        const double u = uniform_word(philox_word(42 ^ draft_seed_tag,100+i));
        assert(s.candidates[i] == q.chosen_id && q.chosen_id == (u < .5 ? 3 : 5));
        close_to(s.confidence[i],std::log(.5));
    }
    w.fc.fast = {};
    std::free(emb);
    std::free(w1);
    std::free(w2);
}
} // namespace

int main() {
    TokenRing<8> cache{};
    assert(cache.predict() == -1);
    for (int id : {1,2,3,2,4,1,2}) cache.push(id);
    assert(cache.predict() == 3);
    assert(cache.choose(9,.39f,.4f,true) == -1 && cache.size == 7);
    assert(cache.choose(9,.4f,.4f,true) == 3);
    assert(cache.choose(9,.9f,.4f,true) == 9 && cache.size == 8);
    for (int i = 0; i < 8; ++i) cache.push(20+i);
    assert(cache.predict() == -1 && cache.back(7) == 20);
    cache.reset();
    assert(cache.size == 0 && cache.predict() == -1);
    static_assert(dspark_scratch_bytes() == 6301248);
    static_assert(dspark_scratch_bytes(65536) == 0);
    std::vector<std::byte> arena(dspark_scratch_bytes());
    DSparkScratch s;
    assert(!s.bind({arena.data(),arena.size()-1}));
    assert(!s.bind({arena.data()+1,arena.size()}));
    assert(s.bind({arena.data(),arena.size()}));
    assert(reinterpret_cast<void*>(s.params+1) == s.taps);
    assert(!(uintptr_t(s.proposals)%16) && !(uintptr_t(s.mma.data)%16));
    assert(reinterpret_cast<uint8_t*>(s.proposals+B-1) <= s.mma.data);
    assert(static_cast<std::byte*>(s.mma.data)+s.mma.bytes == arena.data()+arena.size());
    DraftLayout layout{2048,4};
    std::vector<std::byte> storage(layout.bytes());
    DraftRing ring;
    assert(!ring.advance_committed(1));
    assert(ring.bind(layout,storage));
    assert(valid_proposal_ring(ring,layout));
    assert(!valid_proposal_ring(ring,{layout.window,0}));
    assert(!valid_proposal_ring(ring,{layout.window+1,layout.sink}));
    assert(ring.advance_committed(32) && ring.end() == 32 && ring.committed() == 32);
    ring.restore_committed(UINT64_MAX-1);
    assert(!valid_proposal_ring(ring,layout));
    assert(!ring.advance_committed(2) && ring.advance_committed(1));
    ring.restore_committed(0);
    std::vector<float> zeros(L*K);
    assert(ring.append(zeros,zeros) && !ring.advance_committed(1));
    ring.restore_committed(0);
    assert(!ring.committed() && !ring.end());
    test_strided_taps(s);
    std::vector<uint16_t> ones(H,quant::to_bf16(1));
    dspark::Weights w{};
    w.hidden_norm = w.norm = bf(ones.data());
    for (auto& l : w.layer) {
        l.k_norm = l.q_norm = l.input_layernorm = l.post_attention_layernorm = w.norm;
        l.o.rot_in = Q;
        l.gate.layout.rows = 144; // exercise the partial final SwiGLU tile
    }
    test_context_batch(s,w);
    test_norm_rope();
#ifdef HDLAB_DSPARK_TEST_FITQ
    test_projection(s);
    test_independent_projection(s);
    test_fused_context(s,w);
#endif
    test_attention(ring,layout);
    test_ingest(s,w,ring);
    test_attention(ring,layout);
    test_proposal(s,w,ring,layout,7,1);
    test_proposal(s,w,ring,layout,6,0);
    std::puts("DSpark CPU reference tests passed");
}
