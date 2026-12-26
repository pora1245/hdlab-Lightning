#include "models/muse_glimmer15/glimmer15_vision.cuh"
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include "quant/fitq20/fitq20_decode.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hdlab;
using namespace hdlab::glimmer15::vision;

static std::vector<float> read_floats(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    std::vector<float> v(n);
    if (!f.read(reinterpret_cast<char*>(v.data()), n * 4) || f.peek() != EOF)
        throw std::runtime_error("failed to read " + path);
    return v;
}

// Verify K=8960 layer-0 mlp.fc2 rebasing (data + s_row + sign_in + out_signs) against CPU decode reference.
static void check_down_v2(cudaStream_t st, qlinear::Context ctx, const fitq20::Container& c,
                          const Layout& layout, uint8_t* arena) {
    const auto& g = layout.groups[1];
    const auto& p = g.params.at(14);
    if (!p.packed20) {
        std::printf("check_down_v2: layer0 mlp.fc2 is exact BF16 (skipping packed K=8960 check)\n");
        return;
    }
    constexpr unsigned k = 8960u;
    if (p.n != D || p.k != k)
        throw std::runtime_error("unexpected layer0 mlp.fc2 geometry");

    qlinear::Weight w{};
    w.kind = qlinear::QuantKind::Fitq20;
    w.fitq20.w = p.plan20;
    const uint8_t* pbase = arena + g.start + p.offset;
    w.fitq20.w.data = pbase + p.v2_data_off;
    w.fitq20.w.s_row = reinterpret_cast<const float*>(pbase + p.v2_srow_off);
    if (w.fitq20.w.rot_out > 1u)
        w.fitq20.w.out_signs = reinterpret_cast<const uint32_t*>(pbase + p.v2_osign_off);
    if (w.fitq20.w.rot_in > 1u)
        w.fitq20.w.sign_in = reinterpret_cast<const uint32_t*>(pbase + p.v2_isign_off);

    const auto& t = c.tensor(p.name);
    std::vector<float> w_hat(size_t(D) * k, 0.0f);
    const float* s_row = reinterpret_cast<const float*>(t.part("s_row").ptr);
    const uint32_t* sign_in = (t.rot_in > 1u) ? reinterpret_cast<const uint32_t*>(c.tensor(t.sign_in).part("bits").ptr) : nullptr;
    const uint32_t* sign_out = (t.rot_out > 1u)
        ? reinterpret_cast<const uint32_t*>(t.part("out_signs").ptr) : nullptr;
    if (t.kind == fitq20::Kind::Packed) {
        std::vector<uint8_t> q_u8(size_t(D) * k);
        if (!fitq20::decode_packed_u8(t.code, reinterpret_cast<const uint32_t*>(t.part("streams").ptr),
                                      D, k, q_u8.data()))
            throw std::runtime_error("decode_packed_u8 failed");
        fitq20::dequant_and_unrotate_packed(t.code, q_u8.data(), D, k, t.unit, s_row,
                                            t.rot_in, sign_in, t.rot_out, sign_out, nullptr, w_hat.data());
    } else {
        fitq20::dequant_and_unrotate_plain8(t.part("u8").ptr, D, k, s_row,
                                            t.rot_in, sign_in, t.rot_out, sign_out, nullptr, w_hat.data());
    }

    B *src = nullptr, *dst = nullptr;
    check(cudaMalloc(&src, size_t(tile) * k * sizeof(B)));
    check(cudaMalloc(&dst, size_t(tile) * D * sizeof(B)));
    std::vector<B> input(size_t(tile) * k);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = B(float(int((i * 73u + 5u) % 251u) - 125) * 0.01f);
    check(cudaMemcpyAsync(src, input.data(), input.size() * 2, cudaMemcpyHostToDevice, st));

    for (unsigned m : {8u, unsigned(tile)}) {
        if (!ctx.linear(st, w, src, m, dst))
            throw std::runtime_error("K=8960 FITQ20 dispatch failed");
        std::vector<B> y_gpu(D);
        check(cudaMemcpyAsync(y_gpu.data(), dst + size_t(m - 1u) * D, D * 2, cudaMemcpyDeviceToHost, st));
        check(cudaStreamSynchronize(st));

        std::vector<float> x_row(k);
        for (unsigned j = 0; j < k; ++j) x_row[j] = float(input[size_t(m - 1u) * k + j]);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (unsigned r = 0; r < D; ++r) {
            double acc = 0.0;
            const float* wr = w_hat.data() + size_t(r) * k;
            for (unsigned j = 0; j < k; ++j) acc += double(wr[j]) * double(x_row[j]);
            const double g_val = double(float(y_gpu[r]));
            dot += g_val * acc;
            na += g_val * g_val;
            nb += acc * acc;
        }
        const double cos = dot / std::sqrt(na * nb);
        std::printf("check_down_v2 K=8960 m=%u rot_in=%u cos=%.8f\n", m, w.fitq20.w.rot_in, cos);
        if (!(cos >= 0.999))
            throw std::runtime_error("K=8960 FITQ20 projection mismatch");
    }
    check(cudaFree(src));
    check(cudaFree(dst));
}

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <vision_fitq20_dir> <oracle_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::string root = argv[2];
    auto c = Layout::open_v2(dir, false);
    if (!qlinear::configure_linear_output<__nv_bfloat16>() ||
        !qlinear::configure_linear_output<float>())
        throw std::runtime_error("FITQ20 kernel configure failed");

    cudaStream_t st{};
    check(cudaStreamCreate(&st));
    qlinear::Context ctx{};
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    ctx.sms = unsigned(sms);
    ctx.fitq_in_elems = size_t(tile) * 8960u;
    ctx.fitq_out_elems = size_t(tile) * 8960u;
    ctx.fitq_ws_bytes = 64ull << 20;
    check(cudaMalloc(&ctx.fitq_in, ctx.fitq_in_elems * sizeof(float)));
    check(cudaMalloc(&ctx.fitq_out, ctx.fitq_out_elems * sizeof(float)));
    check(cudaMalloc(&ctx.fitq_ws, ctx.fitq_ws_bytes));

    std::vector<B> reference[2];
    for (bool stream : {false, true}) {
        GlimmerVisionTower tower(c);
        tower.streaming = stream;
        uint8_t* w = nullptr;
        uint8_t* work = nullptr;
        if (stream && (tower.weight_bytes() || tower.scratch_bytes() >= (130ull << 20)))
            throw std::runtime_error("streaming arena budget exceeded");
        if (!stream) check(cudaMalloc(&w, tower.weight_bytes()));
        check(cudaMalloc(&work, tower.scratch_bytes()));
        tower.init(c, w, work, 1024, 0);
        if (!stream) check_down_v2(st, ctx, c, Layout(c), w);
        std::printf("FITQ20 vision mode=%s weight=%llu scratch=%llu\n",
                    stream ? "streaming" : "resident",
                    (unsigned long long)tower.weight_bytes(),
                    (unsigned long long)tower.scratch_bytes());
        for (int i = 0; i < 2; ++i) {
            Grid grid = i ? Grid{24, 32} : Grid{16, 16};
            auto name = root + (i ? "/rect448x336" : "/sq224");
            int n = grid.h * grid.w, rows = n / 4;
            auto pv = read_floats(name + "_pv.f32", size_t(n) * 1176u);
            auto oracle = read_floats(name + "_proj.f32", size_t(rows) * out_dim);
            std::vector<B> input(pv.begin(), pv.end()), got(oracle.size());
            B *output = nullptr, *hidden = nullptr, *text = nullptr;
            size_t bytes = got.size() * 2u, all = bytes + 4u * out_dim;
            check(cudaMalloc(&output, bytes));
            check(cudaMalloc(&hidden, all));
            check(cudaMalloc(&text, all));
            tower.encode(st, ctx, input.data(), grid, output);
            check(cudaMemcpyAsync(got.data(), output, bytes, cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));

            for (int r = 0; r < rows; ++r) {
                double ref_sq = 0.0, got_sq = 0.0;
                for (int j = r * out_dim; j < (r + 1) * out_dim; ++j) {
                    double x = oracle[j], y = float(got[j]);
                    ref_sq += x * x;
                    got_sq += y * y;
                }
                double rms = std::sqrt(got_sq / out_dim);
                if (!(rms >= 0.995 && rms <= 1.005))
                    throw std::runtime_error(name + " invalid RMS at row " + std::to_string(r));
                double scale = 1.0 / std::sqrt(ref_sq / out_dim + 1e-5);
                for (int j = r * out_dim; j < (r + 1) * out_dim; ++j) oracle[j] *= float(scale);
            }
            double a = 0.0, b = 0.0, d = 0.0;
            for (size_t j = 0; j < got.size(); ++j) {
                double x = float(got[j]), y = oracle[j];
                a += x * x; b += y * y; d += x * y;
            }
            double cos = d / std::sqrt(a * b);
            std::printf("%s streaming=%d cosine=%.9f\n", name.c_str(), int(stream), cos);
            if (!(cos >= 0.99))
                throw std::runtime_error("FITQ20 pooler_output parity failed");
            if (stream && std::memcmp(reference[i].data(), got.data(), bytes) != 0)
                throw std::runtime_error("FITQ20 resident vs streaming mismatch");
            reference[i] = got;

            // Verify scatter embedding injection preserves surrounding text rows verbatim.
            std::vector<B> before(all / 2u, B(0.25f)), after(all / 2u);
            check(cudaMemcpyAsync(text, before.data(), all, cudaMemcpyHostToDevice, st));
            glimmer15::rmsnorm_weightless_kernel<<<rows + 2, 256, 0, st>>>(hidden, text, rows + 2, out_dim, 1e-5f);
            check(cudaMemcpyAsync(before.data(), hidden, all, cudaMemcpyDeviceToHost, st));
            scatter(st, hidden, 1, output, 0, rows);
            check(cudaMemcpyAsync(after.data(), hidden, all, cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
            std::memcpy(before.data() + out_dim, got.data(), bytes);
            if (std::memcmp(before.data(), after.data(), all) != 0)
                throw std::runtime_error("FITQ20 embedding injection mismatch");
            cudaFree(output);
            cudaFree(text);
            cudaFree(hidden);
        }
        cudaFree(w);
        cudaFree(work);
    }
    cudaFree(ctx.fitq_in);
    cudaFree(ctx.fitq_out);
    cudaFree(ctx.fitq_ws);
    cudaStreamDestroy(st);
    std::printf("PASS FITQ20 Glimmer Vision GPU parity (resident + streaming bit-exact)\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
