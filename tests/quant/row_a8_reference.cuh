// SPDX-License-Identifier: Apache-2.0
#pragma once
// Test-only host oracle. Decode the canonical packets before GPU repacking.
// Reuse distinct reference rows across long batches to keep CPU cost bounded.
namespace row_reference {
using Values = std::vector<float>;
static float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static void rotate(Values& x) {
    for (unsigned b=0; b<x.size(); b+=128) {
        for (unsigned step=1; step<128; step*=2)
            for (unsigned i=b; i<b+128; i+=step*2)
                for (unsigned j=i; j<i+step; ++j) {
                    float a=x[j], v=x[j+step];
                    x[j]=a+v;
                    x[j+step]=a-v;
                }
    }
    for (auto& v:x) v *= 1.f/std::sqrt(128.f);
}

struct Weight {
    Code code;
    unsigned n,k;
    std::vector<unsigned> raw, signs;
    std::vector<uint8_t> q;
    Values scales;
    Weight(Code c, unsigned rows, unsigned cols, unsigned& seed)
        : code(c), n(rows), k(cols), raw(n/16*(k/16)*geometry(c).W), signs(n/32), q(n*k), scales(n) {
        auto next = [&]{return seed=seed*1664525u+1013904223u;};
        for (auto& v:raw) v=next();
        for (auto& v:signs) v=next();
        for (auto& v:scales) v=.01f+(next()%20)*.001f;
        CHECK(decode_packed_u8(c,raw.data(),n,k,q.data()));
    }
    Fitq20Weight upload(Arena& mem, const unsigned* basis) const {
        auto* packed=mem.alloc<unsigned>(raw.size());
        CHECK(repack_to_sm80(mem.upload(raw),packed,code,n,k,nullptr)==DispatchStatus::Ok);
        return {packed,mem.upload(scales),basis,mem.upload(signs),n,k,code,.13f,128,128,128,1};
    }
    Values project(Values x, bool row_a8) const {
        CHECK(x.size()==k);
        rotate(x);
        std::vector<int8_t> a(k);
        int sum{};
        float scale{};
        if (row_a8) quantize_a8_host(x.data(),1,k,k,a.data(),&scale,&sum);
        const float centre=geometry(code).centre;
        Values y(n);
        for (unsigned i=0; i<n; ++i) {
            float z=0;
            if (row_a8) {
                int dot=0;
                for (unsigned j=0; j<k; ++j) dot+=int(a[j])*q[i*k+j];
                z=float(dot)*scale-centre*(scale*float(sum));
            } else {
                for (unsigned j=0; j<k; ++j) z+=x[j]*(float(q[i*k+j])-centre);
            }
            y[i]=(z*.13f)*scales[i];
        }
        rotate(y);
        for (unsigned i=0; i<n; ++i) y[i]=bf((signs[i/32]>>(i%32))&1 ? -y[i] : y[i]);
        return y;
    }
};

static void check(Code code, bool mixed, bool cpu_only) {
    constexpr unsigned h=512, d=384;
    // Full independent batches offline. The GPU gate repeats a bounded
    // bank across shuffled jobs so neither rank waits on a long CPU GEMM.
    const unsigned samples=cpu_only ? 8192u : 39u;
    unsigned seed=819;
    std::vector<Weight> w;
    std::vector<unsigned> signs(h/32,0x5a6995a5);
    for (unsigned e=0; e<3; ++e) {
        const auto width=e==1 ? 256u : d;
        const Code c=mixed ? Code(unsigned(Code::fq2)+e) : code;
        w.emplace_back(c,width,h,seed);
        w.emplace_back(c,width,h,seed);
        w.emplace_back(mixed ? Code(unsigned(Code::fq2)+(e+1)%3) : code,h,width,seed);
    }
    Values input(samples*h), exact, oracle;
    for (auto& v:input) {
        seed=seed*1664525u+1013904223u;
        v=bf(float(int(seed>>20)-2048)/2048);
    }
    for (unsigned i=0; i<samples; ++i) {
        const unsigned e=i%3;
        Values x(input.begin()+i*h,input.begin()+(i+1)*h);
        for (unsigned j=0; j<h; ++j) if ((signs[j/32]>>(j%32))&1) x[j]=-x[j];
        for (bool row:{false,true}) {
            auto g=w[3*e].project(x,row), u=w[3*e+1].project(x,row);
            for (unsigned j=0; j<g.size(); ++j) {
                if ((signs[j/32]>>(j%32))&1) u[j]=-u[j];
                g[j]=e==1 && (j<16 || j>=g.size()-16) ? 0.f : bf(clamped_swiglu_ref(g[j],u[j],1.5f));
            }
            const auto y=w[3*e+2].project(g,row);
            auto& dest=row ? oracle : exact;
            dest.insert(dest.end(),y.begin(),y.end());
        }
    }
    if (cpu_only) {
        for (unsigned rows:{8192u,4096u,2048u}) {
            exact.resize(rows*h);
            oracle.resize(rows*h);
            compare_outputs(mixed?"cpu_row_mixed":"cpu_row",code,rows,h,exact,oracle,Comparison::ActivationA8);
        }
        return;
    }
    Arena mem;
    const auto* basis=mem.upload(signs);
    std::vector<Fitq20ExpertSlot> table;
    for (unsigned e=0; e<3; ++e)
        table.push_back({w[3*e].upload(mem,basis),w[3*e+1].upload(mem,basis),w[3*e+2].upload(mem,basis),
                         e==1 ? 16u : 0u,e==1 ? 224u : 0u});
    auto* device=mem.upload(table);
    int gpu{}, sms{};
    CU(cudaGetDevice(&gpu));
    CU(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,gpu));
    for (unsigned m:{2048u,4096u,8192u}) {
        Arena batch;
        const size_t n=size_t(m)*h;
        std::vector<__nv_bfloat16> x(n);
        Values ref(n), target(n), got(n);
        std::vector<int> routes(m);
        for (unsigned r=0; r<m; ++r) {
            unsigned i=(17*r+r/64)%samples;
            routes[r]=i%3;
            for (unsigned j=0; j<h; ++j) {
                x[r*h+j]=__float2bfloat16(input[i*h+j]);
                ref[r*h+j]=oracle[i*h+j];
                target[r*h+j]=exact[i*h+j];
            }
        }
        const auto bytes=prefill_bytes(m,h,d,1,table.size());
        auto* workspace=batch.alloc<uint8_t>(bytes+256);
        CU(cudaMemset(workspace,0xa5,bytes+256));
        MatrixView in{batch.upload(x),2*n,2*h,m,h,16,Dtype::Bf16};
        MatrixView out{batch.alloc<float>(n),4*n,4*h,m,h,16,Dtype::F32};
        MatrixView partial{batch.alloc<__nv_bfloat16>(n),2*n,2*h,m,h,16,Dtype::Bf16};
        RoutedPath path{};
        CHECK(moe_prefill(in,out,batch.upload(routes),batch.upload(std::vector<int>{0,1,2}),
            batch.upload(Values(m,1.f)),table,device,1,1.5f,partial,{workspace,bytes,nullptr},sms,3,&path)
            ==DispatchStatus::Ok);
        CHECK(path==RoutedPath::RowA8);
        CU(cudaMemcpy(got.data(),out.data,4*n,cudaMemcpyDeviceToHost));
        unsigned char pad[256];
        CU(cudaMemcpy(pad,workspace+bytes,256,cudaMemcpyDeviceToHost));
        for (auto v:pad) CHECK(v==0xa5);
        compare_outputs(mixed?"row_mixed":"row_a8",code,m,h,ref,got,Comparison::Bf16);
        compare_outputs(mixed?"fp32_mixed":"fp32_bf16",code,m,h,target,got,Comparison::ActivationA8);
    }
}
static void suite(bool cpu_only) {
    for (auto c:{Code::fq2,Code::fq2p5,Code::fq3}) check(c,false,cpu_only);
    check(Code::fq2,true,cpu_only);
}
} // namespace row_reference
