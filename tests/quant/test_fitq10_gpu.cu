#include "check.hpp"
#include "quant/fitq10/fitq10_linear.cuh"
#include <cstring>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq10;
using BF = __nv_bfloat16;

struct Fixture {
    std::vector<void*> allocations;
    cudaStream_t stream{};
    Fixture() { CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess); }
    template<class T> T* array(size_t count) {
        T* ptr{};
        CHECK(cudaMallocManaged(&ptr, count * sizeof(T)) == cudaSuccess);
        allocations.push_back(ptr);
        return ptr;
    }
    ~Fixture() {
        for (auto ptr : allocations) CHECK(cudaFree(ptr) == cudaSuccess);
        CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    }
};

static void parity(Code code, bool mixed) {
    Fixture f;
    constexpr unsigned K = 6656, max_rows = 32;
    const unsigned count = mixed ? 4 : 1;
    const unsigned widths[]{mixed ? 4096u : 6656u, 256, 256, 4096};
    const unsigned total = mixed ? 8704 : 6656;
    std::mt19937 rng(173);
    auto x = f.array<float>(max_rows * K);
    for (unsigned i = 0; i < max_rows * K; ++i) x[i] = (int(rng() % 257) - 128) * 0x1p-7f;
    Sm80Weight weights[4]{};
    for (unsigned i = 0; i < count; ++i) {
        auto& w = weights[i];
        w.layout = {widths[i], K, i == 1 || i == 2 ? Code::t4 : code};
        w.rot_in = 512;
        w.rot_out = i < 2 ? 128 : 1;
        w.g = (i + 1) * 0x1p-14f;
        auto data = f.array<uint8_t>(w.bytes());
        w.data = data;
        for (size_t j = 0; j < w.bytes(); ++j) data[j] = uint8_t(rng());
        for (unsigned r = 0; r < widths[i]; ++r)
            quant::store16(data + w.layout.bytes() + 2 * r, 0x3800 + r % 128);
        std::memset(data + w.in_offset(), 0x59, K / 8);
    }
    auto ref = f.array<float>(max_rows * total);
    auto result = f.array<float>(max_rows * total);
    constexpr size_t capacity = 8 << 20;
    auto scratch = f.array<uint8_t>(capacity);
    for (unsigned rows = 1; rows <= max_rows; ++rows) {
        const unsigned chunks = total / sm80::M_CTA;
        const unsigned tile = sm80::dense_tile(rows, chunks);
        const unsigned tiles = ceil_div(rows, tile);
        const MatrixView in{x, rows * K * 4ull, K * 4ull, rows, K, 16, Dtype::F32};
        auto table = [&](void* dest, Dtype dtype) {
            SegTab tab;
            auto ptr = static_cast<uint8_t*>(dest);
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t stride = widths[i] * quant::item_bytes(dtype);
                MatrixView out{ptr, rows * stride, stride, rows, widths[i], 16, dtype};
                CHECK(tab.append(weights[i].group(1, 0, 0), {weights[i], out}) == DispatchStatus::Ok);
                ptr += rows * stride;
            }
            return tab;
        };
        CHECK(integer_mma(in, table(ref, Dtype::F32), {scratch, capacity, f.stream},
                          {Mode::Strict, 1}) == DispatchStatus::Ok);
        CHECK(cudaStreamSynchronize(f.stream) == cudaSuccess);
        for (auto dtype : {Dtype::Bf16, Dtype::F32}) {
            auto tab = table(result, dtype);
            for (unsigned splits : {1u, 4u}) {
                const LaunchOptions opt{Mode::Fast, splits};
                const auto bytes = workspace_bytes(tab, opt);
                CHECK(bytes + 16 <= capacity);
                const Workspace ws{scratch, bytes, f.stream};
                auto plan = sm80::prequant_plan(tab, ws, opt);
                CHECK(plan.ok && plan.splits == splits);
                CHECK(plan.num_cnt == (splits == 1 ? 0 : chunks * tiles));
                auto launch = [&] { CHECK(integer_mma(in, tab, ws, opt) == DispatchStatus::Ok); };
                auto poison = [&] {
                    std::memset(result, 0xff, rows * total * sizeof(float));
                    std::memset(scratch, 0xa5, bytes + 16);
                };
                auto check = [&] {
                    CHECK(cudaStreamSynchronize(f.stream) == cudaSuccess);
                    for (unsigned i = 0; i < 16; ++i) CHECK(scratch[bytes + i] == 0xa5);
                    for (unsigned i = 0; i < plan.num_cnt; ++i) CHECK(plan.split_cnt[i] == 0);
                    if (dtype == Dtype::F32) CHECK(!std::memcmp(ref, result, rows * total * sizeof(float)));
                    else for (unsigned i = 0; i < rows * total; ++i)
                        CHECK(quant::load16(reinterpret_cast<uint8_t*>(result) + 2 * i) == quant::to_bf16(ref[i]));
                };
                poison();
                launch();
                check();
                cudaGraph_t graph{};
                cudaGraphExec_t exec{};
                CHECK(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                launch();
                CHECK(cudaStreamEndCapture(f.stream, &graph) == cudaSuccess);
                // The final kernel must use the planned grid and WK, even on
                // partial second tiles and exact-size split workspaces.
                size_t count_nodes{};
                CHECK(cudaGraphGetNodes(graph, nullptr, &count_nodes) == cudaSuccess);
                std::vector<cudaGraphNode_t> nodes(count_nodes);
                CHECK(cudaGraphGetNodes(graph, nodes.data(), &count_nodes) == cudaSuccess);
                unsigned products = 0;
                for (auto node : nodes) {
                    cudaKernelNodeParams params{};
                    CHECK(cudaGraphKernelNodeGetParams(node, &params) == cudaSuccess);
                    if (params.gridDim.x != chunks) continue;
                    ++products;
                    CHECK(params.gridDim.y == tiles && params.gridDim.z == splits);
                    const auto wk = mixed ? 1 : sm80::stream_wk(sm80::decode_sms(), chunks * tiles * splits,
                                                               K / 64 / splits, tile, code);
                    CHECK(params.blockDim.x == 256 * wk);
                }
                CHECK(products == 1);
                CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
                for (unsigned replay = 0; replay < 2; ++replay) {
                    poison();
                    CHECK(cudaGraphLaunch(exec, f.stream) == cudaSuccess);
                    check();
                }
                CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
                CHECK(cudaGraphDestroy(graph) == cudaSuccess);
            }
        }
    }
}

// Exercise the FP32 staging path for valid layouts outside direct mixed
// dispatch. Incompatible transforms must be submitted in separate groups.
static void fallbacks() {
    Fixture f;
    constexpr unsigned K = 512, rows = 33;
    auto x = f.array<float>(rows * K);
    auto tmp = f.array<float>(rows * K);
    auto ws = f.array<uint8_t>(1 << 20);
    for (unsigned i = 0; i < rows * K; ++i) x[i] = (int(i % 37) - 17) * 0x1p-5f;
    fitq10_lin::WeightView views[2]{};
    BF* out[]{f.array<BF>(rows * 256), f.array<BF>(rows * 256)};
    auto init = [&](unsigned i, unsigned n) {
        auto& w = views[i].w;
        w = {{n, K, i ? Code::t4 : Code::t2}, 512, 1, 0x1p-12f};
        auto data = f.array<uint8_t>(w.bytes());
        w.data = data;
        std::memset(data, 0x59, w.bytes());
        for (unsigned j = 0; j < n; ++j) quant::store16(data + w.layout.bytes() + 2 * j, 0x3c00);
    };
    init(0, 256);
    init(1, 256);
    auto run = [&](Mode mode, unsigned m, unsigned start, unsigned count) {
        CHECK(fitq10_lin::launch_group(f.stream, mode, 28, views + start, out + start, count,
              nullptr, m, 1 + start, x, rows * K, tmp, rows * K, ws, 1 << 20));
        CHECK(cudaStreamSynchronize(f.stream) == cudaSuccess);
    };
    auto direct = [&](Mode mode, unsigned m) { return fitq10_lin::can_direct_bf16(mode, views, out, 2, m); };
    CHECK(!direct(Mode::Strict, 8) && !direct(Mode::Fast, rows));
    run(Mode::Strict, 8, 0, 2);
    run(Mode::Fast, rows, 0, 2);
    CHECK(direct(Mode::Fast, 8));
    ++out[1];
    CHECK(!direct(Mode::Fast, 8));
    --out[1];
    auto& v = views[1].w;
    v.rot_out = 256;
    CHECK(!direct(Mode::Fast, 8) && !valid_sm80(v.layout, v.rot_in, v.rot_out));
    v.rot_out = 1;
    for (unsigned i : {0u, 1u}) {
        v.sign_in_digest[0] = i;
        v.rot_in = i ? 512 : 256;
        sm80::PrequantPlan plan{};
        CHECK(!fitq10_lin::launch_group(f.stream, Mode::Fast, 28, views, out, 2, nullptr,
              8, 1, x, rows * K, tmp, rows * K, ws, 1 << 20, nullptr, 0, &plan));
        run(Mode::Fast, 8, 0, 1);
        run(Mode::Fast, 8, 1, 1);
    }
    init(1, 192);
    CHECK(!direct(Mode::Fast, 8));
    run(Mode::Fast, 8, 0, 2);
}

static void wide_swiglu_parity() {
    Fixture f;
    constexpr unsigned k = 19968, max_rows = 16;
    Sm80Weight w{{128,k,Code::t3},512,1,1.f,false,{},nullptr};
    auto data = f.array<uint8_t>(w.bytes());
    w.data = data;
    std::mt19937 rng(507);
    for (size_t i = 0; i < w.bytes(); ++i) data[i] = uint8_t(rng());
    auto gate = f.array<BF>(max_rows * k), up = f.array<BF>(max_rows * k);
    for (unsigned i = 0; i < max_rows * k; ++i) {
        gate[i] = float(int(rng() % 4097) - 2048) / 256.f;
        up[i] = float(int(rng() % 4097) - 2048) / 256.f;
    }
    for (unsigned rows : {1u, 4u, 8u, 12u, 16u}) {
        auto make = [&] {
            sm80::PrequantPlan p{};
            p.ok = true;
            p.x = {f.array<int8_t>(k * rows), f.array<float>(rows), f.array<int>(rows), k, rows};
            p.split_cnt = f.array<unsigned>(52);
            p.num_cnt = 52;
            std::memset(p.split_cnt, 0xff, 52 * sizeof(unsigned));
            return p;
        };
        auto ref = make(), tiled = make();
        tiled.wide_temp = f.array<float>(rows * (k + k / 512));
        CHECK(sm80::rht_hq_swiglu(f.stream, gate, up, w, ref));
        CHECK(sm80::rht_hq_swiglu(f.stream, gate, up, w, tiled));
        CHECK(cudaStreamSynchronize(f.stream) == cudaSuccess);
        CHECK(!std::memcmp(ref.x.xq, tiled.x.xq, rows * k));
        CHECK(!std::memcmp(ref.x.xamax, tiled.x.xamax, rows * sizeof(float)));
        CHECK(!std::memcmp(ref.x.xsum, tiled.x.xsum, rows * sizeof(int)));
        for (unsigned i = 0; i < 52; ++i) CHECK(!tiled.split_cnt[i]);
    }
    std::cout << "SwiGLU 512-wide tiled vs register path bit parity passed\n";
}

int main() {
    CHECK(init_sm80() == DispatchStatus::Ok);
    wide_swiglu_parity();
    fallbacks();
    parity(Code::t2, false);
    parity(Code::t2, true);
    parity(Code::t3, true);
}
