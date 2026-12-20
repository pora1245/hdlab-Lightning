#include "check.hpp"
#include "quant/common/dispatch.hpp"
#include "quant/fitq10/fitq10_loader.hpp"
#include "quant/fitq10/fitq10_sm80.cuh"
#include <array>
#include <filesystem>
#include <fstream>
#include <random>

using namespace hdlab;
using F = QuantFormatId;
using S = DispatchStatus;

struct Unknown {};
static_assert(EpilogueTraits<F::Bf16, IdentityEpilogue>::built);
static_assert(EpilogueTraits<F::Exact, SwiGLUEpilogue>::built);
static_assert(EpilogueTraits<F::FitqPacked, ClampedSwiGLUEpilogue>::built);
static_assert(!EpilogueTraits<F::Signs, IdentityEpilogue>::built);
static_assert(!EpilogueTraits<F::Exact, Unknown>::built);

static MatrixView mat(float* p, uint32_t rows, uint32_t cols, uint64_t stride = 0) {
    if (!stride) stride = cols*4;
    return {p, rows*stride, stride, rows, cols, 4, Dtype::F32};
}

static WeightView exact(float* p, uint32_t rows, uint32_t cols) {
    WeightView w;
    w.format = F::Exact;
    w.rows = rows;
    w.columns = cols;
    w.data = {p, uint64_t(rows)*cols*4, uint64_t(cols)*4, 4, Dtype::F32};
    return w;
}

static void gates() {
    float a[]{1,2,44,3,4,45}, b[]{2,0,0,-2,0,4,-1,0}, y[6]{};
    auto input = mat(a,2,2,12), out = mat(y,2,2,12);
    auto w = exact(b,4,2);
    auto silu = [](float x){ return x/(1+std::exp(-x)); };
    CHECK(Linear<F::Exact>(input,w,out,{},SwiGLUEpilogue{}) == S::Ok);
    CHECK(y[0] == silu(2)*8 && y[1] == -silu(-4) && y[3] == silu(6)*16 && y[4] == -3*silu(-8));
    CHECK(y[2] == 0 && y[5] == 0);
    CHECK(Linear<F::Exact>(input,w,out,{},ClampedSwiGLUEpilogue{3}) == S::Ok);
    CHECK(y[0] == silu(2)*3 && y[1] == -silu(-4) && y[3] == silu(3)*3);
    CHECK(Linear<F::Exact>(input,w,out,{},ClampedSwiGLUEpilogue{}) == S::Invalid);
    w.rows = 2;
    CHECK(Linear<F::Exact>(input,w,out,{},SwiGLUEpilogue{input}) == S::Ok);
    CHECK(y[0] == silu(2) && y[1] == 2*silu(-4));
    CHECK(Linear<F::Bf16>(input,w,out,{}) == S::Invalid);
    CHECK(Linear<F::Exact>(input,w,out,{},Unknown{}) == S::Unsupported);
    w.data.bytes = 15;
    CHECK(Linear<F::Exact>(input,w,out,{}) == S::Invalid);
    w.data.bytes = 16;
    w.rank = w.rank_count;
    CHECK(Linear<F::Exact>(input,w,out,{}) == S::Invalid);
    w.rank = 0;
    w.data.stride_bytes = UINT64_MAX;
    CHECK(Linear<F::Exact>(input,w,out,{}) == S::Invalid);
}

static void routes() {
    float a[]{1,2,3,4}, b[]{1,0,0,1}, c[]{2,0,0,2}, y[]{0,0,0,0,42,43};
    auto input = mat(a,2,2), out = mat(y,3,2);
    std::array weights{exact(b,2,2),exact(c,2,2)};
    std::array<Route,4> routes{{{1,1,0.5f,1},{0,1,1e20f,0},{0,0,-2e20f,0},{0,1,0.5f,0}}};
    const uint64_t need = quant::moe_workspace_bytes(routes.size(),3,2);
    std::vector<uint64_t> storage((need+7)/8);
    Workspace ws{storage.data(),need};
    CHECK(MoE<F::Exact>(input,routes,weights,out,ws) == S::Ok);
    // Order-sensitive cancellation across experts and buckets.
    CHECK(y[0] == 1 && y[1] == 2 && y[2] == 3 && y[3] == 4 && y[4] == 42 && y[5] == 43);
    uint16_t bf[]{0x4000,0,0,0x4000};
    weights[1].format = F::Bf16;
    weights[1].data = {bf,8,4,2,Dtype::Bf16};
    CHECK(MoE<F::Exact>(input,routes,weights,out,ws) == S::Invalid);
    CHECK(quant::bucketed_moe(input,routes,weights,out,ws) == S::Ok);
    CHECK(y[0] == 1 && y[1] == 2 && y[2] == 3 && y[3] == 4);
    --ws.bytes;
    CHECK(quant::bucketed_moe(input,routes,weights,out,ws) == S::Capacity);
    ++ws.bytes;
    routes[3].expert = 2;
    CHECK(quant::bucketed_moe(input,routes,weights,out,ws) == S::Invalid);
    CHECK(y[0] == 1 && y[5] == 43);
    for (uint32_t n : {409,410,4096}) {
        std::vector<Route> many;
        for (uint32_t i = 0; i < n; ++i) many.push_back({0,i%2,1.f,0});
        ws.bytes = quant::moe_workspace_bytes(n,3,2);
        storage.resize((ws.bytes+7)/8);
        ws.data = storage.data();
        CHECK(quant::bucketed_moe(input,many,weights,out,ws) == S::Ok);
        CHECK(y[0] == float(n+n/2) && y[1] == 2*y[0]);
    }
}

static void codecs() {
    std::array<float,64> x;
    x.fill(1);
    float y;
    std::array<uint8_t,64> q;
    q.fill(0x38);
    uint8_t s[]{128};
    WeightView w;
    w.rows = 1;
    w.columns = 64;
    w.format = F::Fp8E4M3;
    w.data = {q.data(),64,64,1,Dtype::Fp8E4M3};
    w.scales = {s,1,1,1,Dtype::E8M0};
    CHECK(Linear<F::Fp8E4M3>(mat(x.data(),1,64),w,mat(&y,1,1),{}) == S::Ok && y == 128);
    w.format = F::GgufCompat;
    w.code = uint32_t(gguf::Type::Q8_0);
    w.columns = 32;
    q.fill(2);
    q[0] = 0; q[1] = 0x3c;
    w.data = {q.data(),34,34,1,Dtype::U8};
    CHECK(Linear<F::GgufCompat>(mat(x.data(),1,32),w,mat(&y,1,1),{}) == S::Ok && y == 64);
}

static void trellis(const std::filesystem::path& dir) {
    std::string hash;
    std::ifstream(dir / "digest") >> hash;
    auto file = fitq10::Container::open(dir / "good.fitq",{hash});
    float a[32]{}, y[16]{};
    auto w = *file.tensors.at("b").weight;
    std::array<float,256> m;
    CHECK(fitq10::decode_matrix(w,m));
    a[2] = 1;
    CHECK(Linear<F::Plain8>(mat(a,1,16),w,mat(y,1,16),{}) == S::Ok);
    for (int i = 0; i < 16; ++i) CHECK(std::abs(y[i]-m[16*i+2]) < 0.00002f);
    w = *file.tensors.at("c").weight;
    CHECK(fitq10::gemv(mat(a,1,32),w,mat(y,1,16),{}) == S::Ok && y[1] == 7.125f);
    w.data.bytes--;
    CHECK(fitq10::gemv(mat(a,1,32),w,mat(y,1,16),{}) == S::Invalid);
    std::array<WeightView,7> weights;
    std::array<std::array<uint32_t,96>,7> streams;
    std::array<uint16_t,16> scales;
    scales.fill(0x3c00);
    std::mt19937 random(77);
    float outputs[7*16]{}, expected[7*16]{};
    std::array<Route,7> jobs;
    for (size_t j = 0; j < 7; ++j) {
        w.code = j;
        for (auto& word : streams[j]) word = random();
        const uint64_t n = fitq10::geometry(fitq10::Code(j)).words*8;
        w.data = {streams[j].data(), n, n, 4, Dtype::U32};
        w.scales = {scales.data(),32,2,2,Dtype::F16};
        std::array<float,512> unpack;
        CHECK(fitq10::decode_matrix(w,unpack));
        for (int i = 0; i < 16; ++i) expected[(6-j)*16+i] = unpack[i*32+2];
        weights[j] = w;
        jobs[j] = {0,uint32_t(j),1.f,uint32_t(6-j)};
    }
    const auto need = quant::moe_workspace_bytes(7,7,16);
    std::vector<uint64_t> scratch((need+7)/8);
    CHECK(MoE<F::FitqPacked>(mat(a,1,32),jobs,weights,mat(outputs,7,16),{scratch.data(),need}) == S::Ok);
    for (int i = 0; i < 7*16; ++i) CHECK(outputs[i] == expected[i]);
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    gates();
    routes();
    codecs();
    trellis(argv[1]);
    std::cout << "Linear, epilogues, mixed formats and stable MoE buckets passed\n";
}
