// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_prefill.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq20;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CU(x) do { auto status_ = (x); if (status_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d %s\n", __LINE__, cudaGetErrorString(status_)); std::exit(1); } } while (0)
// A parity miss is reported at the end so the following formats still run.
// CUDA errors and invalid dispatches remain fatal.
enum class Comparison { Bf16, Linear, ActivationA8, RowMoe };
static unsigned failures = 0, comparisons = 0;

static void compare_outputs(const char* path, Code code, unsigned m, unsigned width,
                            const std::vector<float>& ref, const std::vector<float>& got,
                            Comparison mode) {
    CHECK(ref.size() == got.size());
    double diff = 0, power = 0;
    float peak = 0, err = 0;
    size_t worst = 0;
    bool finite = true;
    for (size_t i=0; i<ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            finite = false;
            worst = i;
            break;
        }
        const double d = double(ref[i]) - got[i];
        diff += d*d;
        power += double(ref[i])*ref[i];
        peak = std::max(peak,std::abs(ref[i]));
        if (std::abs(d) > err) {
            err = float(std::abs(d));
            worst = i;
        }
    }
    const double rel = finite && power > 0 ? std::sqrt(diff/power) : INFINITY;
    // Each routed slot rounds to BF16 before FP32 weighting. K64 and
    // K128 FP32 partial sums can land on opposite sides of a midpoint.
    // Measure one BF16 step at the reference peak (including subnormals).
    float bound = peak > 0 ? std::ldexp(1.f,std::max(-133,std::ilogb(peak)-7)) : 0.f;
    double rel_bound = 1e-3;
    if (mode == Comparison::Linear) bound = .0001f*peak + 1.e-5f;
    if (mode == Comparison::ActivationA8) {
        // Unlike a change in reduction order, this changes activation precision.
        bound = .04f*peak;
        rel_bound = .02;
    }
    // Wave 4 cross-precision envelope for two A8 projections and SwiGLU.
    // A matching FP32/BF16 row-A8 oracle separately uses the strict BF16 gate.
    if (mode == Comparison::RowMoe) {
        bound = .08f*peak;
        rel_bound = .04;
    }
    const bool pass = finite && power > 0 && err <= bound && rel <= rel_bound;
    ++comparisons;
    if (!pass) ++failures;
    std::printf("path=%s code=%u rows=%u max_abs=%.9g rel_l2=%.9g peak=%.9g "
                "abs_limit=%.9g rel_limit=%g row=%zu col=%zu ref=%g got=%g status=%s\n",
                path,unsigned(code),m,finite ? err : INFINITY,rel,peak,bound,rel_bound,
                worst/width,worst%width,ref[worst],got[worst],pass ? "PASS" : "FAIL");
}

static std::vector<float> read_bf16(const void* data, size_t count) {
    std::vector<__nv_bfloat16> bits(count);
    CU(cudaMemcpy(bits.data(),data,2*count,cudaMemcpyDeviceToHost));
    std::vector<float> out(count);
    for (size_t i=0; i<count; ++i) out[i] = __bfloat162float(bits[i]);
    return out;
}

#ifdef HDLAB_TEST_PLAN2
static void* lt{};
template<class Fn>
static float measure(const char* name, Code code, unsigned m, Fn fn, const char* detail = "") {
    if (m != 2048 && !*detail) return 0.f;
    const unsigned repeat = m <= 32 ? 50 : 5;
    cudaEvent_t begin{}, end{};
    CU(cudaEventCreate(&begin));
    CU(cudaEventCreate(&end));
    CU(cudaEventRecord(begin));
    for (unsigned i = 0; i < repeat; ++i) CHECK(fn() == DispatchStatus::Ok);
    CU(cudaEventRecord(end));
    CU(cudaEventSynchronize(end));
    float ms{};
    CU(cudaEventElapsedTime(&ms,begin,end));
    CHECK(ms > 0);
    std::printf("microbench=%s code=%u m=%u ms=%.4f rows_per_second=%.1f %s\n",
                name,unsigned(code),m,ms/repeat,1000.f*repeat*m/ms,detail);
    CU(cudaEventDestroy(begin));
    CU(cudaEventDestroy(end));
    return ms/repeat;
}
#endif
struct Arena {
    std::vector<void*> buffers;
    ~Arena() { for (auto p : buffers) CU(cudaFree(p)); }
    template<class T> T* alloc(size_t count) {
        T* p{};
        CU(cudaMalloc(&p, count*sizeof(T)));
        buffers.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        CU(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};
#ifndef HDLAB_TEST_PLAN2
#include "row_a8_reference.cuh"
#endif
#ifdef HDLAB_TEST_PLAN2
// Check the batched shared projection against two independent BF16
// projections, host SwiGLU and one down projection in the same basis.
static void shared_lt(Arena& mem, MatrixView x, const Fitq20ExpertSlot& e, bool on_aux=false) {
    const unsigned m = x.rows, h = x.columns, d = e.gate.rows;
    const size_t md = size_t(m)*d, mh = size_t(m)*h;
    auto* gu = mem.alloc<__nv_bfloat16>(2*md);
    MatrixView gate{gu,2*md,2*d,m,d,16,Dtype::Bf16};
    MatrixView up{gu+md,2*md,2*d,m,d,16,Dtype::Bf16};
    MatrixView y{mem.alloc<__nv_bfloat16>(mh),2*mh,2*h,m,h,16,Dtype::Bf16};
    const size_t bytes = 8*(std::max(md,mh)+2ull*d*h);
    Workspace ws{mem.alloc<uint8_t>(bytes),bytes,nullptr};
    auto project = [&](DenseGroup g) {
        CHECK(plan2_dense(lt,{&g,1},ws,false,true) == DispatchStatus::Ok);
    };
    project({x,gate,e.gate});
    project({x,up,e.up});
    const auto values = read_bf16(gu,2*md);
    std::vector<__nv_bfloat16> activation(md);
    for (size_t i=0; i<md; ++i) {
        const float g = std::min(values[i],1.5f);
        const float u = std::clamp(values[md+i],-1.5f,1.5f);
        activation[i] = __float2bfloat16((g/(1.f+std::exp(-g)))*u);
    }
    CU(cudaMemcpy(gu,activation.data(),2*md,cudaMemcpyHostToDevice));
    project({gate,y,e.down});
    const auto ref = read_bf16(y.data,mh);
    CU(cudaMemset(y.data,255,2*mh));
    cudaStream_t aux{};
    if (on_aux) {
        CU(cudaStreamCreateWithFlags(&aux,cudaStreamNonBlocking));
        CU(cudaStreamSynchronize(nullptr));
        ws.stream = aux;
    }
    bool integer = false;
    auto launch = [&] { return plan2_shared(lt,x,y,e,1.5f,ws,gate,up,&integer); };
    CHECK(launch() == DispatchStatus::Ok);
    if (on_aux) {
        CU(cudaStreamSynchronize(aux));
        CU(cudaStreamDestroy(aux));
        CHECK(integer);
    } else measure("shared_lt",e.gate.code,m,launch);
    compare_outputs(on_aux ? "shared_aux_i8" : "shared_lt",e.gate.code,m,h,ref,read_bf16(y.data,mh),Comparison::Bf16);
}
#endif
static void run(unsigned m, Code code, bool shared, unsigned h = 384) {
    constexpr unsigned d = 256;
    const unsigned k = shared ? 1 : 2;
    Arena mem;
    unsigned seed = 115;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto signs = [&](unsigned n) {
        std::vector<unsigned> v(n/32);
        for (auto& a : v) a = next();
        return mem.upload(v);
    };
    const auto* basis = signs(h);
    auto weight = [&](unsigned n, unsigned c, Code quant, const unsigned* sign) {
        std::vector<unsigned> raw(size_t(n/16)*(c/16)*geometry(quant).W);
        for (auto& a : raw) a = next();
        auto* packed = mem.alloc<unsigned>(raw.size());
        CHECK(repack_to_sm80(mem.upload(raw), packed, quant,n,c,nullptr) == DispatchStatus::Ok);
        std::vector<float> scales(n);
        for (auto& a : scales) a = .01f + (next()%20)*.001f;
        return Fitq20Weight{packed,mem.upload(scales),sign,signs(n),n,c,quant,.13f,128,128,128,1};
    };
    std::vector<Fitq20ExpertSlot> table;
    unsigned experts = shared ? 1 : 3;
#ifdef HDLAB_TEST_PLAN2
    if (m == 2048 && !shared) experts = m*k/32;
#endif
    for (unsigned i = 0; i < experts; ++i) {
        const unsigned width = i == 1 ? d/2 : d;
        const auto gu = i == 1 ? Code::fq1p25 : code;
        auto down = i == 2 ? Code::fq3 : Code::fq2p5;
#ifdef HDLAB_TEST_PLAN2
        down = code;
#endif
        table.push_back({weight(width,h,gu,basis), weight(width,h,gu,basis),
                         weight(h,width,down,signs(width)),
                         i == 1 ? 16u : 0u, i == 1 ? width-32 : 0u});
    }
    auto* device = mem.upload(table);
    std::vector<int> ids(m*k);
    std::vector<float> weights(m*k);
    for (unsigned r = 0; r < m; ++r) {
        ids[r*k] = shared ? 0 : m>1 && r%11 == 0 ? -1 : int(r%2);
        weights[r*k] = shared ? 1.f : .75f;
        if (k == 2) { ids[r*k+1] = r%5 ? 2 : 3; weights[r*k+1] = .25f; }
    }
    std::vector<int> mapping{0,1,2,-1};
    if (experts > 3) {
        mapping.resize(experts);
        for (unsigned i=0; i<experts; ++i) mapping[i] = i;
        for (unsigned r=0; r<m; ++r) {
            const auto first = (next() >> 8)%experts;
            ids[r*k] = first;
            ids[r*k+1] = (first+1+(next()>>8)%(experts-1))%experts;
        }
    }
    auto* map = mem.upload(mapping);
    auto* routes = mem.upload(ids);
    auto* probs = mem.upload(weights);
    std::vector<__nv_bfloat16> x(m*h);
    for (auto& a : x) a = __float2bfloat16(float(int(next()%2001)-1000)/1024);
    const uint64_t n = size_t(m)*h;
    MatrixView input{mem.upload(x),2*n,2*h,m,h,16,Dtype::Bf16};
#ifdef HDLAB_TEST_PLAN2
    if (shared) {
        shared_lt(mem,input,table.front());
        if (geometry(code).W > 32) return; // outside grouped A8 gate support
    }
#endif
    MatrixView ref{mem.alloc<float>(n),4*n,4*h,m,h,16,Dtype::F32};
    MatrixView out{mem.alloc<float>(n),4*n,4*h,m,h,16,Dtype::F32};
    MatrixView partial{mem.alloc<__nv_bfloat16>(n*k),2*n*k,2*h,m*k,h,16,Dtype::Bf16};
    const auto b = moe_device_workspace_bytes(m,h,d,k);
    const auto cap = prefill_bytes(m,h,d,k,shared ? 0 : table.size());
    const uint64_t split = !shared && m<=16 ? hdlab::fitq20::prefill::split_bytes(m*k,h,d) : 0;
    auto* scratch = mem.alloc<uint8_t>(std::max(b,cap+split)+256);
    // The reference combines BF16 partials even for the unit-weight shared case.
    if (shared) out = {out.data,2*n,2*h,m,h,16,Dtype::Bf16};
    CU(cudaMemset(out.data,255,4*n));
    CHECK(moe_routed_forward_device(input,ref,routes,map,probs,device,m,k,h,d,table.size(),1.5f,
          basis,128,nullptr,128,128,{scratch,b,nullptr},nullptr) == DispatchStatus::Ok);
    CU(cudaDeviceSynchronize());
    CU(cudaMemset(scratch,0xa5,cap+256));
    int gpu{}, sms{};
    CU(cudaGetDevice(&gpu));
    CU(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,gpu));
    auto fast = [&](size_t size) {
        return moe_prefill(input,out,routes,map,probs,table,shared ? nullptr : device,k,1.5f,partial,
                           {scratch,size,nullptr},sms);
    };
    if (m <= 16 && (shared || geometry(code).W > 24)) {
        CHECK(fast(cap) == DispatchStatus::Unsupported);
        return;
    }
    CHECK(fast(cap-1) == DispatchStatus::Capacity);
    CHECK(fast(cap) == DispatchStatus::Ok);
#ifdef HDLAB_TEST_PLAN2
    measure(shared ? "shared_a8" : "routed",code,m,[&] { return fast(cap); });
#endif
    CU(cudaDeviceSynchronize());
    unsigned char pad[256];
    CU(cudaMemcpy(pad,scratch+cap,256,cudaMemcpyDeviceToHost));
    for (auto v : pad) CHECK(v == 0xa5);
    std::vector<float> a(n), y(n);
    CU(cudaMemcpy(a.data(),ref.data,4*n,cudaMemcpyDeviceToHost));
    if (shared) y = read_bf16(out.data,n);
    else CU(cudaMemcpy(y.data(),out.data,4*n,cudaMemcpyDeviceToHost));
    compare_outputs(shared ? "shared_a8" : "routed",code,m,h,a,y,Comparison::Bf16);
    if (!shared && m == 32 && geometry(code).W <= 24) {
        // The same executable must read a different device routing map on
        // each replay, including nonlocal slots and a masked column shard.
        cudaStream_t st{};
        CU(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CU(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
        RoutedPath path{};
        CHECK(moe_prefill(input,out,routes,map,probs,table,device,k,1.5f,partial,
                          {scratch,cap,st},sms,experts,&path) == DispatchStatus::Ok);
        CHECK(path == RoutedPath::Stream);
        CU(cudaStreamEndCapture(st,&graph));
        CU(cudaGraphInstantiate(&exec,graph,0));
        for (unsigned i=0;i<3;++i) {
            std::rotate(mapping.begin(), mapping.begin()+1, mapping.end());
            CU(cudaMemcpy(map,mapping.data(),mapping.size()*sizeof(int),cudaMemcpyHostToDevice));
            CHECK(moe_routed_forward_device(input,ref,routes,map,probs,device,m,k,h,d,table.size(),1.5f,
                  basis,128,nullptr,128,128,{scratch,b,nullptr},nullptr) == DispatchStatus::Ok);
            CU(cudaMemcpy(a.data(),ref.data,4*n,cudaMemcpyDeviceToHost));
            CU(cudaMemsetAsync(out.data,255,4*n,st));
            CU(cudaGraphLaunch(exec,st));
            CU(cudaStreamSynchronize(st));
            CU(cudaMemcpy(y.data(),out.data,4*n,cudaMemcpyDeviceToHost));
            compare_outputs("graph_m8",code,m,h,a,y,Comparison::Bf16);
        }
        CU(cudaGraphExecDestroy(exec));
        CU(cudaGraphDestroy(graph));
        CU(cudaStreamDestroy(st));
    }
    if (split) {
        CU(cudaMemset(scratch,0xa5,cap+split+256));
        CU(cudaMemset(out.data,255,4*n));
        CHECK(fast(cap+split)==DispatchStatus::Ok);
        CU(cudaMemcpy(y.data(),out.data,4*n,cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(pad,scratch+cap+split,256,cudaMemcpyDeviceToHost));
        for (auto v : pad) CHECK(v==0xa5);
        compare_outputs("routed_split",code,m,h,a,y,Comparison::Bf16);
    }
}
// Compare strided batches and single projections against the compact
// M32 path, using different data and RHT signs in every group.
static void dense(Code code, unsigned m, unsigned k, unsigned n) {
    constexpr unsigned groups = 4;
    Arena mem;
    unsigned seed = 391;
    auto next = [&] { return seed = seed*1664525u + 1013904223u; };
    std::vector<__nv_bfloat16> input(m*k*groups);
    for (auto& v : input) v = __float2bfloat16(float(int(next()%2049)-1024)/1024);
    auto* x = mem.upload(input);
    const size_t len = size_t(m)*n*groups;
    auto *out = mem.alloc<float>(len), *ref = mem.alloc<float>(len);
    const size_t stride = rht_workspace_bytes(m,k);
    auto* scratch = mem.alloc<uint8_t>(stride*groups);
    DenseGroup batch[groups]{};
    for (unsigned j=0; j<groups; ++j) {
        std::vector<unsigned> packet(size_t(n/16)*(k/16)*geometry(code).W), signs(k/32);
        for (auto& v : packet) v = next();
        for (auto& v : signs) v = next();
        auto* data = mem.alloc<unsigned>(packet.size());
        CHECK(repack_to_sm80(mem.upload(packet),data,code,n,k,nullptr) == DispatchStatus::Ok);
        auto& g = batch[j];
        g.weight = {data,mem.upload(std::vector<float>(n,.01f)),mem.upload(signs),nullptr,
                    n,k,code,1.f,128,128,128,1};
        g.input = {x+j*k,(input.size()-j*k)*2,2*k*groups,m,k,16,Dtype::Bf16};
        g.output = {out+j*n,(len-j*n)*4,4*n*groups,m,n,16,Dtype::F32};
        MatrixView baseline = g.output;
        baseline.data = ref+j*n;
        RhtA8Rows a{};
        CHECK(prequant_rht_a8(g.input,g.weight.sign_in,128,128,{scratch,stride,nullptr},a) == DispatchStatus::Ok);
        CHECK(linear_prequant(a,g.weight,baseline,nullptr,0) == DispatchStatus::Ok);
        CHECK(linear_prequant(a,g.weight,g.output,nullptr,1) == DispatchStatus::Ok);
    }
    std::vector<float> a(len), b(len);
    CU(cudaMemcpy(a.data(),ref,len*4,cudaMemcpyDeviceToHost));
    auto compare = [&](const char* path) {
        CU(cudaMemcpy(b.data(),out,len*4,cudaMemcpyDeviceToHost));
        compare_outputs(path,code,m,n*groups,a,b,Comparison::Linear);
    };
    compare("dense_single");
    CU(cudaMemset(out,255,len*4));
    CHECK(dense_prefill(batch,{scratch,stride*groups-1,nullptr},1) == DispatchStatus::Capacity);
    CHECK(dense_prefill(batch,{scratch,stride*groups,nullptr},1) == DispatchStatus::Ok);
    compare("dense_batch");
#ifdef HDLAB_TEST_PLAN2
    // Compare the single-scale fused projection to the original
    // block-A8 projection over every interleaved group, including tails.
    const size_t bytes = groups*(rht_workspace_bytes(m,k,k)+size_t(k)*n);
    auto* tmp = mem.alloc<uint8_t>(bytes);
    auto* result = mem.alloc<__nv_bfloat16>(len);
    CU(cudaMemset(result,255,len*2));
    for (unsigned j=0;j<groups;++j)
        batch[j].output = {result+j*n,(len-j*n)*2,2*n*groups,m,n,16,Dtype::Bf16};
    // Both sides of shared_lt use the same BF16 conversion. Check the
    // single-group LT path against A8 as well, so a common conversion
    // failure is distinguishable from a strided-batch layout error.
    for (const auto& g : batch)
        CHECK(plan2_dense(lt,{&g,1},{tmp,bytes/groups,nullptr}) == DispatchStatus::Ok);
    compare_outputs("dense_lt_single",code,m,n*groups,a,read_bf16(result,len),Comparison::ActivationA8);
    CU(cudaMemset(result,255,len*2));
    CHECK(plan2_dense(lt,batch,{tmp,bytes-1,nullptr}) == DispatchStatus::Capacity);
    auto launch = [&] { return plan2_dense(lt,batch,{tmp,bytes,nullptr}); };
    CHECK(launch() == DispatchStatus::Ok);
    measure("dense",code,m,launch);
    compare_outputs("dense_lt",code,m,n*groups,a,read_bf16(result,len),Comparison::ActivationA8);
    CU(cudaMemset(result,255,len*2));
    bool integer = false;
    auto i8 = [&] { return plan2_dense(lt,batch,{tmp,bytes,nullptr},false,true,&integer); };
    CHECK(i8() == DispatchStatus::Ok);
    measure("dense_i8",code,m,i8,integer ? "projection=wo_a groups=4 precision=int8" :
                                         "projection=wo_a groups=4 precision=bf16");
    if (!integer) { std::puts("FAIL expected INT8 LT dispatch"); ++failures; }
    compare_outputs("wo_a",code,m,n*groups,a,read_bf16(result,len),Comparison::ActivationA8);
#endif
}
#ifdef HDLAB_TEST_PLAN2
// Real projection sizes use a bounded workspace. The large output
// borrows the inactive routed arena for the input and packed weights.
static void dense_real(const char* name, unsigned k, unsigned n, Code code) {
    constexpr unsigned m = 2048;
    constexpr size_t bytes = 128ull<<20;
    Arena mem;
    unsigned seed = 391;
    auto next = [&] { return seed=seed*1664525u+1013904223u; };
    std::vector<__nv_bfloat16> input(size_t(m)*k);
    for (auto& v : input) v = __float2bfloat16(float(int(next()%2049)-1024)/1024);
    std::vector<unsigned> raw(size_t(n/16)*(k/16)*geometry(code).W), signs(k/32), output(n/32);
    for (auto& v : raw) v=next();
    for (auto& v : signs) v=next();
    for (auto& v : output) v=next();
    auto* data=mem.alloc<unsigned>(raw.size());
    CHECK(repack_to_sm80(mem.upload(raw),data,code,n,k,nullptr) == DispatchStatus::Ok);
    const size_t len = size_t(m)*n;
    auto* y = mem.alloc<__nv_bfloat16>(len);
    DenseGroup g{{mem.upload(input),2ull*m*k,2*k,m,k,16,Dtype::Bf16},
                 {y,len*2,2*n,m,n,16,Dtype::Bf16},
                 {data,mem.upload(std::vector<float>(n,.01f)),mem.upload(signs),mem.upload(output),
                  n,k,code,1.f,128,128,128,1}};
    auto* tmp=mem.alloc<uint8_t>(bytes+256);
    CU(cudaMemset(tmp+bytes,0xa5,256));
    MatrixView ref{mem.alloc<float>(len),4*len,4*n,m,n,16,Dtype::F32};
    Workspace ws{tmp,bytes,nullptr};
    RhtA8Rows a{};
    CHECK(prequant_rht_a8(g.input,g.weight.sign_in,128,128,ws,a) == DispatchStatus::Ok);
    CHECK(linear_prequant(a,g.weight,ref,nullptr,1) == DispatchStatus::Ok);
    bool integer = false;
    Workspace extra{};
    if (len*4 == bytes) {
        extra = ws;
        constexpr size_t idle = size_t(m)*6*5120*2;
        ws = {mem.alloc<uint8_t>(idle),idle,nullptr};
    }
    auto launch = [&] { return plan2_dense(lt,{&g,1},ws,false,true,&integer,extra); };
    CHECK(launch() == DispatchStatus::Ok);
    char detail[128];
    std::snprintf(detail,sizeof(detail),"projection=%s k=%u n=%u precision=%s",name,k,n,integer?"int8":"bf16");
    measure("dense_lt",code,m,launch,detail);
    if (!integer) { std::puts("FAIL expected INT8 LT dispatch"); ++failures; }
    if (integer) {
        CU(cudaMemset(y,255,len*2));
        CHECK(plan2_dense(lt,{&g,1},ws,true,true,&integer,extra)==DispatchStatus::Ok);
        if (!integer) { std::puts("FAIL expected INT8 LT dispatch"); ++failures; }
    }
    std::vector<float> host(len);
    CU(cudaMemcpy(host.data(),ref.data,len*4,cudaMemcpyDeviceToHost));
    compare_outputs(name,code,m,n,host,read_bf16(y,len),Comparison::ActivationA8);
    if (std::string(name) == "wo_b") {
        const auto full = read_bf16(y,len);
        for (unsigned parts : {1u,2u,4u,8u}) {
            CU(cudaMemset(y,255,len*2));
            unsigned next_col = 0;
            epilogue::OutputColumns columns{&next_col, [](void* ctx,unsigned first,unsigned end) {
                auto& next = *static_cast<unsigned*>(ctx);
                if (first != next || end <= first) return false;
                next = end;
                return true;
            },parts};
            CHECK(columns.count()==parts);
            CHECK(plan2_dense_columns(lt,g,ws,extra,columns,integer)==DispatchStatus::Ok);
            CHECK(integer && next_col == n);
            CHECK(full == read_bf16(y,len));
            std::printf("PASS wo_b slices=%u bit_diff=0\n",parts);
        }
    }
    unsigned char pad[256];
    CU(cudaMemcpy(pad,tmp+bytes,256,cudaMemcpyDeviceToHost));
    for (auto v : pad) CHECK(v==0xa5);
}

static void routed_real(unsigned m, bool all_local=false, bool micro=false) {
    constexpr unsigned h=5120, d=2304, k=6;
    const bool decode=m<=32;
    const unsigned experts=decode ? 152 : 192;
    constexpr Code code=Code::fq2p5;
    Arena mem;
    unsigned seed=732;
    auto next=[&]{return seed=seed*1664525u+1013904223u;};
    auto signs = [&](unsigned n) {
        std::vector<unsigned> s(n/32);
        for (auto& v:s) v=next();
        return mem.upload(s);
    };
    const auto* basis=signs(h);
    const size_t words=size_t(h/16)*(d/16)*geometry(code).W;
    std::vector<unsigned> raw(words);
    for (auto& v:raw) v=next();
    // Repeated packet contents, distinct physical addresses for every
    // matrix. Broadcast handles would turn this into an L2 benchmark.
    const auto* packets=mem.upload(raw);
    auto* slab=mem.alloc<unsigned>(3*experts*words);
    auto weight = [&](unsigned index,unsigned n,unsigned c,const unsigned* sign) {
        auto* ptr=slab+index*words;
        CU(cudaMemcpyAsync(ptr,packets,4*words,cudaMemcpyDeviceToDevice));
        return Fitq20Weight{ptr,mem.upload(std::vector<float>(n,.01f)),sign,signs(n),
                            n,c,code,.13f,128,128,128,1};
    };
    std::vector<Fitq20ExpertSlot> table;
    std::vector<int> map(2*experts,-1), ids(m*k);
    for (unsigned e=0;e<experts;++e) {
        map[e]=e;
        table.push_back({weight(3*e,d,h,basis),weight(3*e+1,d,h,basis),weight(3*e+2,h,d,signs(d))});
    }
    auto* device=mem.upload(table);
    auto* mapping=mem.upload(map);
    auto* probs=mem.upload(std::vector<float>(m*k,1.f/k));
    std::vector<__nv_bfloat16> x(m*h);
    for(auto& v:x) v=__float2bfloat16(float(int(next()%2049)-1024)/1024);
    MatrixView input{mem.upload(x),2ull*m*h,2*h,m,h,16,Dtype::Bf16};
    MatrixView out{mem.alloc<float>(m*h),4ull*m*h,4*h,m,h,16,Dtype::F32};
    MatrixView partial{mem.alloc<__nv_bfloat16>(m*k*h),2ull*m*k*h,2*h,m*k,h,16,Dtype::Bf16};
    if (!micro && m >= 4096) {
        Arena scratch;
        lt = create_dense_plan();
        CHECK(lt);
        shared_lt(scratch,input,table.front(),true);
        destroy_dense_plan(lt);
        lt = nullptr;
    }
    const auto need=prefill_bytes(m,h,d,k,experts);
    CHECK(need && (m>4096 || need <= (128ull<<20)));
    const auto bytes=std::max<uint64_t>(need,128ull<<20);
    auto* tmp=mem.alloc<uint8_t>(bytes+256);
    Workspace ws{tmp,bytes,nullptr};
    int gpu{}, sms{};
    CU(cudaGetDevice(&gpu));
    CU(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,gpu));
    const char* flag=std::getenv("HDLAB_FITQ20_PLAN2");
    const std::string original=flag?flag:"";
    const bool had_flag=flag!=nullptr;
    const char* toggle=std::getenv("HDLAB_FITQ_MOE_STREAM");
    const std::string saved=toggle?toggle:"";
    const bool had_toggle=toggle!=nullptr;
    for (bool skew : {false,true}) {
        if (skew && m!=2048) continue;
        for (unsigned r=0; r<m; ++r) {
            const unsigned first=skew ? 0 : (next()>>8)%experts;
            for (unsigned j=0;j<k;++j) {
                // C32 EP visits 76 local + 76 remote experts. The all-local
                // stress case exercises the full 152-expert union on one rank.
                const unsigned id=(r*k+j)%experts;
                ids[r*k+j]=decode ? (all_local || !(id&1) ? id : experts+id) :
                    (first+j)%experts+(j>=k/2 ? experts : 0);
            }
        }
        auto* routes=mem.upload(ids);
        unsigned published = 0;
        epilogue::OutputColumns columns{&published, [](void* ctx,unsigned first,unsigned end) {
            auto& n = *static_cast<unsigned*>(ctx);
            if (first != n || end <= first) return false;
            n = end;
            return true;
        }};
        if (micro) columns.parts = epilogue::OutputColumns::parse_parts(std::getenv("HDLAB_PREFILL_DOWN_COL_SLICES"));
        const auto* reuse = std::getenv("HDLAB_FITQ20_MOE_SMEM_REUSE");
        const auto expected = !reuse || *reuse != '0' ? RoutedPath::SmemReuse : RoutedPath::RowA8;
        RoutedPath path{};
        auto launch=[&] {
            published = 0;
            return moe_prefill(input,out,routes,mapping,probs,table,device,k,1.5f,partial,ws,sms,
                               all_local ? experts : 2*experts,&path,columns);
        };
        auto legacy=[&] {
            if (m>16) return launch();
            return moe_routed_forward_device(input,out,routes,mapping,probs,device,m,k,h,d,experts,1.5f,
                                            basis,128,nullptr,128,128,ws,nullptr);
        };
        std::vector<float> ref(m*h),y(m*h);
        const char* name=decode ? "routed_decode" : "routed_real";
        float times[2]{};
        constexpr unsigned order[]{0,1,1,0};
        const unsigned passes = micro ? 4 : 2;
        for (unsigned pass=0; pass<passes; ++pass) {
            const unsigned candidate = order[pass];
            // Decode still compares the original stream and fallback paths.
            CHECK(setenv("HDLAB_FITQ20_PLAN2","1",1)==0);
            CHECK(setenv("HDLAB_FITQ_MOE_STREAM",!decode || candidate ? "1" : "0",1)==0);
            const bool row = !decode && candidate;
            CHECK(setenv("HDLAB_FITQ20_MOE_ROW_A8",row ? "1" : "0",1)==0);
            auto execute=[&] { return candidate ? launch() : legacy(); };
            CU(cudaMemset(tmp+bytes,0xa5,256));
            CU(cudaMemset(out.data,255,4ull*m*h));
            CU(cudaMemset(partial.data,255,2ull*m*k*h));
            CHECK(execute()==DispatchStatus::Ok);
            char info[192];
            std::snprintf(info,sizeof(info),"experts=%u slots=%u h=%u d=%u skew=%d all_local=%d down_parts=%u row_a8=%u candidate=%u",
                          experts,m*k/(all_local?1:2),h,d,skew,all_local,decode ? 0u : columns.count(),
                          unsigned(row),candidate);
            if (!decode) {
                CHECK(published == h);
                CHECK(path == (row ? expected : RoutedPath::Grouped));
            }
            times[candidate] += measure(name,code,m,execute,info) / (passes/2);
            CU(cudaMemcpy((candidate?y:ref).data(),out.data,4ull*m*h,cudaMemcpyDeviceToHost));
            unsigned char guard[256];
            CU(cudaMemcpy(guard,tmp+bytes,256,cudaMemcpyDeviceToHost));
            for (auto v:guard) CHECK(v==0xa5);
        }
        compare_outputs(skew ? "routed_skew" : name,code,m,h,ref,y,
                        decode ? Comparison::Bf16 : Comparison::RowMoe);
        if (!decode) {
            auto replay = [&] {
                CU(cudaMemset(out.data,255,4ull*m*h));
                CU(cudaMemset(partial.data,255,2ull*m*k*h));
                CHECK(launch() == DispatchStatus::Ok);
                CHECK(published == h && path == expected);
                CU(cudaMemcpy(ref.data(),out.data,4ull*m*h,cudaMemcpyDeviceToHost));
                unsigned char bytes_out[256];
                CU(cudaMemcpy(bytes_out,tmp+bytes,256,cudaMemcpyDeviceToHost));
                for (auto v:bytes_out) CHECK(v==0xa5);
            };
            if (!micro && !skew) {
                columns.parts = 8;
                replay();
                CHECK(std::memcmp(ref.data(),y.data(),4ull*m*h)==0);
                std::printf("PASS down slices=8 rows=%u bit_diff=0\n",m);
            }
        }
        std::printf("ab=%s device=%d rows=%u skew=%d all_local=%d ref_ms_layer=%.6f ms_layer=%.6f speedup=%.3f\n",
                    name,gpu,m,skew,all_local,times[0],times[1],times[0]/times[1]);
    }
    CHECK((had_flag ? setenv("HDLAB_FITQ20_PLAN2",original.c_str(),1) : unsetenv("HDLAB_FITQ20_PLAN2"))==0);
    CHECK((had_toggle ? setenv("HDLAB_FITQ_MOE_STREAM",saved.c_str(),1) : unsetenv("HDLAB_FITQ_MOE_STREAM"))==0);
}
#endif
int main(int argc, char** argv) {
#ifdef HDLAB_TEST_PLAN2
    const bool micro=argc==2 && std::string(argv[1])=="--moe-only";
    CHECK(argc==1 || micro);
#else
    if (argc==2 && std::string(argv[1])=="--cpu-row-only") {
        row_reference::suite(true);
        return failures ? 1 : 0;
    }
    CHECK(argc==1);
#endif
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    int count{};
    CU(cudaGetDeviceCount(&count));
    CHECK(count > 0);
    for (int i=0;i<count;++i) {
        CU(cudaSetDevice(i));
        std::printf("device=%d\n",i);
        CHECK(init_gpu() == DispatchStatus::Ok);
        // Existing device reference uses block A8. Keep its tight gates.
        CHECK(setenv("HDLAB_FITQ20_MOE_ROW_A8","0",1)==0);
#ifdef HDLAB_TEST_PLAN2
        if (!micro) {
            lt = create_dense_plan();
            CHECK(lt);
            for (unsigned code=0; code<=unsigned(Code::fq3); ++code) {
                for (unsigned m : {1u,8u,16u,17u,31u,32u,64u,127u,128u,129u,161u,339u,2048u}) run(m,Code(code),false);
                // Exercise mixed short and long expert jobs.
                for (unsigned m : {82u,129u,339u}) run(m,Code(code),false,512);
            }
            // Wider gate packets take the grouped compatibility path.
            for (Code code : {Code::fq3p5, Code::fq4}) run(2048,code,false);
            for (unsigned code=0; code<=unsigned(Code::plain8); ++code)
                run(2048,Code(code),true);
            for (unsigned code=unsigned(Code::fq4); code<=unsigned(Code::plain8); ++code) {
                dense(Code(code),65,512,256);
                dense(Code(code),2048,4096,1024);
            }
            dense_real("wq_a",5120,1280,Code::plain8);
            dense_real("wkv",5120,512,Code::plain8);
            dense_real("wq_b",1280,16384,Code::fq4);
            dense_real("wo_b",4096,5120,Code::fq6);
            destroy_dense_plan(lt);
        } else {
            run(1,Code::fq2p5,false);
            run(8,Code::fq2p5,false);
            run(32,Code::fq2p5,false);
        }
        for (unsigned rows : {1u,32u,2048u,4096u,8192u}) routed_real(rows,false,micro);
        routed_real(32,true,micro);
#else
        for (auto m : {1u,16u,17u,32u,65u,129u,2048u}) run(m,Code::fq2,false);
        for (unsigned code=0;code<=unsigned(Code::fq4);++code) {
            run(49,Code(code),false);
            run(133,Code(code),false);
        }
        run(257,Code::fq4,true);
        CHECK(unsetenv("HDLAB_FITQ20_MOE_ROW_A8")==0);
        row_reference::suite(false);
        for (Code code : {Code::fq4, Code::fq5, Code::fq6, Code::plain8}) {
            dense(code,65,2560,640);
            dense(code,129,6144,2048);
            dense(code,257,4096,1024);
        }
#endif
    }
    std::printf("comparisons=%u failures=%u\n",comparisons,failures);
    if (failures) return 1;
    std::puts("PASS grouped FITQ prefill");
}
