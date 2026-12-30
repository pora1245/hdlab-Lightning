#include "dsv41_stage5a_fixture.hpp"
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include "models/deepseek_v41_flash/dsv41_weights.hpp"
#include "models/deepseek_v41_flash/dsv41_kernels.cuh"
#include "models/deepseek_v41_flash/dsv41_mxfp4_int8.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
using namespace hdlab::dsv41;

namespace {
constexpr int H = 5120, I = 2304, top = 6;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
template <class T> std::vector<T> readback(const T *p, size_t n) {
    std::vector<T> result(n);
    check(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
}
template <class T> double relative(const std::vector<T> &ref, const std::vector<T> &y, int parity = -1) {
    require(ref.size() == y.size(), "output length");
    double norm = 0, diff = 0;
    for (size_t i = 0; i < y.size(); i++) {
        if (parity >= 0 && int(i / (top * H) % 2) != parity)
            continue;
        double v = float(ref[i]), d = v - float(y[i]);
        diff += d * d;
        norm += v * v;
    }
    require(norm > 0 && std::isfinite(diff), "empty or nonfinite output");
    return std::sqrt(diff / norm);
}
float time_gpu(auto run) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    run();
    check(cudaEventRecord(a));
    for (int i = 0; i < 10; i++)
        run();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms / 10;
}
void edges(int bm) {
    Memory mem;
    // One partial tile. 32 * 2 * 2^-127 * 1 is normal even though the scale is subnormal.
    int live = bm;
    std::vector<int> slots(bm, -1);
    slots[0] = 0;
    slots[1] = 1;
    int expert = 0;
    auto ids = mem.get<int>(1, &expert);
    auto count = mem.get<int>(1, &live);
    AlignedRoutes r{mem.get<int>(bm, slots.data()), ids, count, 1, bm, 1, 1, 1};
    std::vector<float> scales{1};
    Q8 mid{mem.get<int8_t>(32), mem.get<float>(1, scales.data())};
    check(cudaMemset(mid.q, 1, 32));
    auto w = mem.get<uint8_t>(64 * 16), s = mem.get<uint8_t>(64);
    check(cudaMemset(w, 0x22, 64 * 16));
    check(cudaMemset(s, 0, 64));
    auto y = mem.get<BFloat>(128);
    check(cudaMemset(y, 0, 256));
    auto run = [&] {
        require(!dsv41_mxfp4_int8_w2_gemm(mid, w, s, y, r, 64, 32, nullptr, 0, nullptr), "edge w2");
        return readback(y, 128);
    };
    auto first = run();
    for (int i = 0; i < 128; i++)
        require(float(first[i]) == (i < 64 ? 0x1p-121f : 0.f), "e=0 or padding");
    check(cudaMemset(s, 255, 64));
    check(cudaMemset(count, 0, 4));
    require(float(run()[0]) == 0x1p-121f, "zero routes");
    check(cudaMemcpy(count, &live, 4, cudaMemcpyHostToDevice));
    for (int remote : {-1, 1}) {
        check(cudaMemcpy(ids, &remote, 4, cudaMemcpyHostToDevice));
        require(float(run()[0]) == 0x1p-121f, "remote expert");
    }
    check(cudaMemset(ids, 0, 4));
    require(std::isnan(float(run()[0])), "e=255");
    std::vector<BFloat> x(64, BFloat(1.f));
    x[3] = NAN;
    x[63] = INFINITY;
    Q8 input{mem.get<int8_t>(64), mem.get<float>(2)};
    require(!dsv41_quantize_bf16_to_q8_32(mem.get<BFloat>(64, x.data()), input, 1, 64, nullptr),
            "input edge");
    for (float v : readback(input.s, 2))
        require(std::isnan(v), "nonfinite input scale");
}
void kernel(const char *root) {
    Config c(root);
    Memory mem;
    auto allocate = [&](int n, int k) {
        return MX{mem.get<uint8_t>(top * n * k / 2), mem.get<uint8_t>(top * n * k / 32)};
    };
    auto w13 = allocate(2 * I, H), w2 = allocate(H, I);
    for (int e = 0; e < top; e++) {
        test::Expert fixture(c, e);
        auto upload = [&](MX w, const Marlin &p) {
            check(cudaMemcpy(w.w + e * p.weights.size(), p.weights.data(), p.weights.size(),
                             cudaMemcpyHostToDevice));
            check(cudaMemcpy(w.s + e * p.scales.size(), p.scales.data(), p.scales.size(),
                             cudaMemcpyHostToDevice));
        };
        Projection gu[]{fixture.gate, fixture.up};
        upload(w13, repack(gu));
        upload(w2, repack({&fixture.down, 1}));
    }
    bool passed = true;
    for (int bm : {16, 32}) {
        edges(bm);
        for (int m : {32, 64, 128, 224, 256, 512}) {
            Memory tmp;
            int pairs = m * top, blocks = pairs / bm;
            std::vector<int> order(pairs), experts(blocks);
            std::vector<float> scores(pairs);
            for (int i = 0; i < pairs; i++) {
                order[i] = i % m * top + i / m;
                experts[i / bm] = i / m;
                scores[i] = (i % top + 1) / 16.f;
            }
            auto padded = tmp.get<int>(1, &pairs);
            AlignedRoutes r{tmp.get<int>(pairs, order.data()),
                            tmp.get<int>(blocks, experts.data()),
                            padded,
                            blocks,
                            bm,
                            pairs,
                            top,
                            top};
            auto weights = tmp.get<float>(pairs, scores.data());
            std::mt19937 rng(42);
            std::vector<BFloat> input(m * H);
            // Include both dense and clamp-stressing activations, as in the CPU oracle.
            for (int j = 0; j < m * H; j++) {
                float v = float(int(rng() % 255) - 127) / 16;
                input[j] = (j / H) % 2 ? (j % 32 ? v * 4 : 127.f / 4) : v;
            }
            auto x = tmp.get<BFloat>(m * H, input.data()), mid = tmp.get<BFloat>(pairs * I);
            auto y = tmp.get<BFloat>(pairs * H);
            Q8Workspace buf(mid, m, top, H, I);
            auto bf16 = [&] {
                require(!sm80_mxfp4_moe_w13_swiglu(x, w13.w, w13.s, mid, r.sorted, r.experts, r.padded,
                                                   weights, m, 2 * I, H, blocks, bm, top, 0, 10, nullptr),
                        "bf16 w13");
                require(!sm80_mxfp4_moe_gemm(mid, w2.w, w2.s, y, r.sorted, r.experts, r.padded, weights,
                                             pairs, H, I, blocks, bm, 1, 1, nullptr),
                        "bf16 w2");
            };
            auto int8 = [&] {
                require(!dsv41_quantize_bf16_to_q8_32(x, buf.input, m, H, nullptr), "quantize");
                require(
                    !dsv41_mxfp4_int8_w13_swiglu_quant(buf.input, w13.w, w13.s, buf.mid, r, H, I, nullptr),
                    "int8 w13");
                require(!dsv41_mxfp4_int8_w2_gemm(buf.mid, w2.w, w2.s, y, r, H, I, weights, 1, nullptr),
                        "int8 w2");
            };
            float baseline = time_gpu(bf16);
            auto ref = readback(y, pairs * H);
            check(cudaMemset(y, 0, pairs * H * 2));
            float elapsed = time_gpu(int8);
            auto actual = readback(y, pairs * H);
            double err = relative(ref, actual);
            double uniform = relative(ref, actual, 0), clamp = relative(ref, actual, 1);
            printf("uniform=%.7g clamp=%.7g ", uniform, clamp);
            require(uniform < 0.010 && clamp < 0.005, "INT8 accuracy by input distribution");
            printf("BM=%d M=%d rel_l2=%.7g W4A16=%.4fms INT8=%.4fms speedup=%.3fx\n", bm, m, err, baseline,
                   elapsed, baseline / elapsed);
            passed &= err < 5e-3;
            if (m == 32) {
                BFloat bad(NAN);
                check(cudaMemcpy(x, &bad, 2, cudaMemcpyHostToDevice));
                int8();
                require(std::isnan(float(readback(y, 1)[0])), "NaN propagation through both projections");
                check(cudaMemset(padded, 0, 4));
                check(cudaMemset(y, 0, pairs * H * 2));
                check(cudaMemset(mid, 0, pairs * I * 2));
                int8();
                for (auto v : readback(y, pairs * H))
                    require(float(v) == 0, "zero-route output");
                for (auto v : readback(buf.mid.s, pairs * I / 32))
                    require(v == 0, "zero-route mid");
            }
        }
    }
    require(passed, "kernel rel_l2 >= 0.005");
}
std::array<long long, 3> usage() {
    std::array<long long, 3> bytes{};
    for (int r = 0; r < 3; r++) {
        size_t free, total;
        check(cudaSetDevice(r));
        check(cudaMemGetInfo(&free, &total));
        bytes[r] = total - free;
    }
    return bytes;
}
void tp3(const char *root, const char *tables) {
    // Isolate the original partitioning and quantization deltas.
    for (auto key : {"HDLAB_DSV41_HOST_EMBED", "HDLAB_DSV41_CUDA_GRAPH",
                     "HDLAB_DSV41_FUSED_PATH"})
        require(!setenv(key, "0", 1), "disable stage 5B");
    Options options{root, tables, hdlab::TableMode::NvmeCache};
    options.device_ids = {0, 1, 2};
    options.enable_dspark = true;
    options.debug_check_rank_determinism = true;
    options.rows = 512;
    std::vector<int> prompt(512);
    std::iota(prompt.begin(), prompt.end(), 100);
    std::array<long long, 3> baseline{};
    std::vector<float> ref;
    int top1 = -1;
    for (auto asym : {"0", "1"})
        for (auto quant : {"0", "1"}) {
            require(!setenv("HDLAB_DSV41_ASYM_TP3", asym, 1) && !setenv("HDLAB_DSV41_MXFP4_INT8", quant, 1),
                    "setenv");
            auto before = usage();
            Engine engine(options);
            auto used = usage();
            for (int i = 0; i < 3; i++)
                used[i] -= before[i];
            if (ref.empty())
                baseline = used;
            auto root_out = engine.forward_raw(prompt, true, true);
            require(root_out.logits.size() == 129280, "incomplete logits");
            if (ref.empty()) {
                ref = root_out.logits;
                top1 = root_out.token;
            }
            const double logits_rel_l2 = relative(ref, root_out.logits);
            using Clock = std::chrono::steady_clock;
            auto start = Clock::now();
            int token = engine.forward_raw(prompt, true).token;
            auto end = Clock::now();
            for (int j = 0; j < 16; j++)
                token = engine.forward_raw({&token, 1}, false).token;
            auto decode = Clock::now();
            // Engine::step compares all 120 digests and token IDs across ranks or throws.
            printf("ASYM=%s INT8=%s rank bit_diff=0 logits_rel_l2=%.17g top1=%d prefill_ms=%.3f "
                   "decode_ms=%.3f VRAM_delta_bytes=%lld,%lld,%lld\n",
                   asym, quant, logits_rel_l2, root_out.token,
                   std::chrono::duration<double, std::milli>(end - start).count(),
                   std::chrono::duration<double, std::milli>(decode - end).count() / 16,
                   used[0] - baseline[0], used[1] - baseline[1], used[2] - baseline[2]);
            fflush(stdout);
            require(logits_rel_l2 < (std::string_view(quant) == "1" ? 0.06 : 0.01), "TP3 logits drift");
            require(root_out.token == top1, "TP3 top-1 mismatch");
            for (int r = 0; r < 3; ++r)
                require(std::abs(used[r] - baseline[r]) < (256LL << 20), "TP3 VRAM drift");
        }
}
} // namespace
int main(int argc, char **argv) try {
    require(argc >= 2 && argc <= 4, "usage: test_dsv41_stage5a --host|--kernel|--tp3 [checkpoint [tables]]");
    std::string_view mode = argv[1];
    if (mode == "--host") {
        test::check_attention_options();
        return 0;
    }
    require(mode == "--kernel" || mode == "--tp3", "unknown mode");
    auto visible = std::getenv("CUDA_VISIBLE_DEVICES");
    require(visible && *visible, "explicit CUDA_VISIBLE_DEVICES required");
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    require(devices == (mode == "--kernel" ? 1 : 3), "wrong visible device count");
    auto root = argc > 2 ? argv[2] : test::model;
    if (mode == "--kernel")
        kernel(root);
    else
        tp3(root, argc > 3 ? argv[3] : "/srv/work/models/DeepSeek-V4.1-Flash-1214-engram");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
