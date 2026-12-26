// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_linear.cuh"
#include "quant/fitq20/fitq20_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq20;

#define CU_CHECK(expr) do { \
    cudaError_t err__ = (expr); \
    if (err__ != cudaSuccess) { \
        std::cerr << "CUDA FAIL [" << __LINE__ << "]: " << cudaGetErrorString(err__) << "\n"; \
        return 1; \
    } \
} while (0)

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n"; \
        return 1; \
    } \
} while (0)

static bool check_close(const float* got, const float* ref, uint32_t M, uint32_t N,
                        double rel_tol, double abs_tol, double& max_err_out, double& max_ref_out) {
    max_err_out = 0.0;
    max_ref_out = 0.0;
    for (uint32_t m = 0; m < M; ++m) {
        double rmax = 0.0, emax = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            const double rv = ref[static_cast<size_t>(m) * N + n];
            const double gv = got[static_cast<size_t>(m) * N + n];
            if (!std::isfinite(gv) || !std::isfinite(rv)) { max_err_out = 1e30; return false; }
            rmax = std::max(rmax, std::fabs(rv));
            emax = std::max(emax, std::fabs(gv - rv));
        }
        max_err_out = std::max(max_err_out, emax);
        max_ref_out = std::max(max_ref_out, rmax);
        if (emax > abs_tol + rel_tol * rmax) return false;
    }
    return true;
}

static uint32_t test_hash32(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

static void host_forward_a8(const Container& cont, const Tensor& t, const float* X,
                            uint32_t M, uint32_t b_a8, bool force_onesided,
                            std::vector<float>& y_out) {
    const uint32_t N = static_cast<uint32_t>(t.shape[0]);
    const uint32_t K = static_cast<uint32_t>(t.shape[1]);
    const uint32_t rot_in = t.rot_in;
    const uint32_t rot_out = force_onesided ? 1u : t.rot_out;
    const uint32_t* sin_w = cont.sign_words(t.sign_in);
    const uint32_t* sout_w = (rot_out > 1u) ? reinterpret_cast<const uint32_t*>(t.part("out_signs").ptr) : nullptr;
    const float* s_row = reinterpret_cast<const float*>(t.part("s_row").ptr);

    std::vector<uint8_t> q_u8(static_cast<size_t>(N) * K);
    if (t.kind == Kind::Packed) {
        decode_packed_u8(t.code, reinterpret_cast<const uint32_t*>(t.part("streams").ptr), N, K, q_u8.data());
    } else {
        std::memcpy(q_u8.data(), t.part("u8").ptr, q_u8.size());
    }

    y_out.assign(static_cast<size_t>(M) * N, 0.0f);
    if (rot_in <= 1u) {
        // Exact A16 reference for unrotated tensors.
        const float centre = geometry(t.code).centre;
        const float unit = (t.kind == Kind::Packed) ? t.unit : 1.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const double wv = (static_cast<double>(q_u8[r * K + k]) - centre) * unit * s_row[r];
                    s += static_cast<double>(X[m * K + k]) * wv;
                }
                y_out[m * N + r] = static_cast<float>(s);
            }
        }
        return;
    }

    std::vector<double> x_rot_d(static_cast<size_t>(M) * K);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            const double sgn = (sin_w && ((sin_w[k >> 5] >> (k & 31u)) & 1u)) ? -1.0 : 1.0;
            x_rot_d[m * K + k] = static_cast<double>(X[m * K + k]) * sgn;
        }
    }
    fwht_f64(x_rot_d.data(), M, K, rot_in);
    std::vector<float> x_rot(x_rot_d.size());
    for (size_t i = 0; i < x_rot.size(); ++i) x_rot[i] = static_cast<float>(x_rot_d[i]);

    const uint32_t nb = K / b_a8;
    std::vector<int8_t> x_q(x_rot.size());
    std::vector<float> x_sc(static_cast<size_t>(M) * nb);
    std::vector<int32_t> x_bsum(static_cast<size_t>(M) * nb);
    quantize_a8_host(x_rot.data(), M, K, b_a8, x_q.data(), x_sc.data(), x_bsum.data());

    const float centre = geometry(t.code).centre;
    const float unit = (t.kind == Kind::Packed) ? t.unit : 1.0f;
    std::vector<double> y_d(static_cast<size_t>(M) * N);
    for (uint32_t m = 0; m < M; ++m) {
        double wsum = 0.0;
        for (uint32_t b = 0; b < nb; ++b)
            wsum += static_cast<double>(x_bsum[m * nb + b]) * static_cast<double>(x_sc[m * nb + b]);
        for (uint32_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (uint32_t b = 0; b < nb; ++b) {
                int32_t dot = 0;
                for (uint32_t j = 0; j < b_a8; ++j) {
                    const uint32_t k = b * b_a8 + j;
                    dot += static_cast<int32_t>(q_u8[r * K + k]) * static_cast<int32_t>(x_q[m * K + k]);
                }
                acc += static_cast<double>(dot) * static_cast<double>(x_sc[m * nb + b]);
            }
            y_d[m * N + r] = static_cast<double>(s_row[r]) * unit * (acc - centre * wsum);
        }
    }
    if (rot_out > 1u) {
        fwht_f64(y_d.data(), M, N, rot_out);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < N; ++r) {
                if (sout_w && ((sout_w[r >> 5] >> (r & 31u)) & 1u)) y_d[m * N + r] = -y_d[m * N + r];
            }
        }
    }
    for (size_t i = 0; i < y_d.size(); ++i) y_out[i] = static_cast<float>(y_d[i]);
}

static int run_e2e_parity(const std::string& e2e_dir) {
    Container cont = Container::open(e2e_dir, ReadOptions{});
    const uint32_t N = 256u, K = 512u, B_A8 = 128u;
    const uint32_t batch_sizes[] = {1u, 4u, 16u, 48u};
    const uint32_t max_M = 48u;

    std::vector<float> h_X(static_cast<size_t>(max_M) * K);
    for (size_t i = 0; i < h_X.size(); ++i) {
        h_X[i] = std::sin(static_cast<float>(i) * 0.173f) * 1.3f + std::cos(static_cast<float>(i) * 0.041f) * 0.4f;
    }

    float* d_X = nullptr;
    float* d_Y = nullptr;
    void* d_ws = nullptr;
    uint32_t* d_sin = nullptr;
    const size_t ws_bytes = rht_workspace_bytes(max_M, K, B_A8) + 4096u;
    CU_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(max_M) * N * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_ws, ws_bytes));
    const Tensor& sin_t = cont.tensor("L0.in.x");
    CU_CHECK(cudaMalloc(&d_sin, sin_t.part("bits").nbytes));
    CU_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemcpy(d_sin, sin_t.part("bits").ptr, sin_t.part("bits").nbytes, cudaMemcpyHostToDevice));

    // Also test plain8 (both rotated and unrotated A16) and wide rot_in=512 / rot_out=256!
    CHECK(init_gpu() == DispatchStatus::Ok, "fitq20::init_gpu failed");
    cudaDeviceProp prop{};
    CU_CHECK(cudaGetDeviceProperties(&prop, 0));
    const unsigned sms = static_cast<unsigned>(prop.multiProcessorCount);

    double worst_rel = 0.0;
    for (uint32_t ci = 0; ci < kNumTrellisCodes; ++ci) {
        const Code c = static_cast<Code>(ci);
        const std::string tname = "model.language_model.layers.0.proj_" + std::string(code_name(c)) + ".weight";
        const Tensor& t = cont.tensor(tname);
        const StagePlan sp = plan_weight_stage(t);
        uint8_t* d_wbuf = nullptr;
        CU_CHECK(cudaMalloc(&d_wbuf, sp.total_bytes));
        CU_CHECK(cudaMemcpy(d_wbuf + sp.data_off, t.part("streams").ptr, sp.data_bytes, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_wbuf + sp.s_row_off, t.part("s_row").ptr, sp.s_row_bytes, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_wbuf + sp.out_signs_off, t.part("out_signs").ptr, sp.out_signs_bytes, cudaMemcpyHostToDevice));

        for (int onesided = 0; onesided <= 1; ++onesided) {
            Fitq20Weight w{};
            w.data = d_wbuf + sp.data_off;
            w.s_row = reinterpret_cast<const float*>(d_wbuf + sp.s_row_off);
            w.sign_in = d_sin;
            w.out_signs = onesided ? nullptr : reinterpret_cast<const uint32_t*>(d_wbuf + sp.out_signs_off);
            w.rows = N;
            w.cols = K;
            w.code = c;
            w.unit = t.unit;
            w.rot_in = t.rot_in;
            w.rot_out = onesided ? 1u : t.rot_out;
            w.a8_block_size = B_A8;

            for (uint32_t M : batch_sizes) {
                // Test both sms=sms (WK=4/2) and sms=1 (WK=1) to cover every kernel variant!
                for (unsigned test_sms : {sms, 1u}) {
                    if (M > 8u && test_sms == 1u) continue;
                    MatrixView in_v{d_X, uint64_t(M) * K * 4ull, uint64_t(K) * 4ull, M, K, 16u, Dtype::F32};
                    MatrixView out_v{d_Y, uint64_t(M) * N * 4ull, uint64_t(N) * 4ull, M, N, 16u, Dtype::F32};
                    Workspace ws{d_ws, ws_bytes, nullptr};
                    CHECK(linear(in_v, w, out_v, ws, test_sms) == DispatchStatus::Ok,
                          "GPU linear launch failed for " + std::string(code_name(c)));
                    CU_CHECK(cudaDeviceSynchronize());

                    std::vector<float> h_Y(static_cast<size_t>(M) * N);
                    CU_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    std::vector<float> ref_Y;
                    host_forward_a8(cont, t, h_X.data(), M, B_A8, onesided != 0, ref_Y);

                    double me = 0.0, mr = 0.0;
                    const bool ok = check_close(h_Y.data(), ref_Y.data(), M, N, 5e-4, 2e-4, me, mr);
                    if (!ok) {
                        std::cerr << "MISMATCH code=" << code_name(c) << " M=" << M
                                  << " onesided=" << onesided << " sms=" << test_sms
                                  << " max_err=" << me << " max_ref=" << mr << "\n";
                        return 1;
                    }
                    if (mr > 0.0) worst_rel = std::max(worst_rel, me / mr);
                }
            }
        }
        // Test unrotated A16 path too!
        {
            Fitq20Weight w{};
            w.data = d_wbuf + sp.data_off;
            w.s_row = reinterpret_cast<const float*>(d_wbuf + sp.s_row_off);
            w.rows = N; w.cols = K; w.code = c; w.unit = t.unit;
            w.rot_in = 1u; w.rot_out = 1u; w.a8_block_size = 0u;
            Tensor t_unrot = t;
            t_unrot.rot_in = 1u; t_unrot.rot_out = 1u; t_unrot.sign_in.clear();
            MatrixView in_v{d_X, uint64_t(4) * K * 4ull, uint64_t(K) * 4ull, 4u, K, 16u, Dtype::F32};
            MatrixView out_v{d_Y, uint64_t(4) * N * 4ull, uint64_t(N) * 4ull, 4u, N, 16u, Dtype::F32};
            Workspace ws{d_ws, ws_bytes, nullptr};
            CHECK(linear(in_v, w, out_v, ws, sms) == DispatchStatus::Ok, "A16 linear failed");
            CU_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_Y(4u * N), ref_Y;
            CU_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            host_forward_a8(cont, t_unrot, h_X.data(), 4u, B_A8, true, ref_Y);
            double me = 0.0, mr = 0.0;
            CHECK(check_close(h_Y.data(), ref_Y.data(), 4u, N, 1e-4, 1e-4, me, mr),
                  "A16 mismatch for " + std::string(code_name(c)));
        }
        CU_CHECK(cudaFree(d_wbuf));
    }

    // Test fused SwiGLU + RHT + Block-128 A8 kernel vs unfused FP32 reference!
    {
        const uint32_t M = 4u;
        std::vector<__nv_bfloat16> h_g(M * K), h_u(M * K);
        std::vector<float> h_sw(M * K);
        for (size_t i = 0; i < h_g.size(); ++i) {
            const float gf = std::sin(static_cast<float>(i) * 0.11f) * 2.0f;
            const float uf = std::cos(static_cast<float>(i) * 0.07f) * 1.5f;
            h_g[i] = __float2bfloat16_rn(gf);
            h_u[i] = __float2bfloat16_rn(uf);
            const float gb = __bfloat162float(h_g[i]);
            const float ub = __bfloat162float(h_u[i]);
            h_sw[i] = (gb / (1.0f + std::exp(-gb))) * ub;
        }
        __nv_bfloat16 *d_g = nullptr, *d_u = nullptr;
        CU_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(__nv_bfloat16)));
        CU_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(__nv_bfloat16)));
        CU_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        RhtA8Rows x_fused{}, x_ref{};
        Workspace ws1{d_ws, ws_bytes, nullptr};
        CHECK(prequant_swiglu_rht_a8(d_g, d_u, M, K, d_sin, 128u, 128u, ws1, x_fused) == DispatchStatus::Ok,
              "prequant_swiglu_rht_a8 failed");
        CU_CHECK(cudaDeviceSynchronize());
        std::vector<int8_t> q_fused(M * K);
        std::vector<float> sc_fused(M * (K / 128u)), ws_fused(M);
        CU_CHECK(cudaMemcpy(q_fused.data(), x_fused.xq, q_fused.size(), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(sc_fused.data(), x_fused.scales, sc_fused.size() * 4, cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(ws_fused.data(), x_fused.weighted_sum, ws_fused.size() * 4, cudaMemcpyDeviceToHost));

        CU_CHECK(cudaMemcpy(d_X, h_sw.data(), h_sw.size() * sizeof(float), cudaMemcpyHostToDevice));
        MatrixView in_sw{d_X, M * K * 4ull, K * 4ull, M, K, 16u, Dtype::F32};
        CHECK(prequant_rht_a8(in_sw, d_sin, 128u, 128u, ws1, x_ref) == DispatchStatus::Ok,
              "prequant_rht_a8 ref failed");
        CU_CHECK(cudaDeviceSynchronize());
        std::vector<int8_t> q_ref(M * K);
        CU_CHECK(cudaMemcpy(q_ref.data(), x_ref.xq, q_ref.size(), cudaMemcpyDeviceToHost));
        int max_qdiff = 0;
        for (size_t i = 0; i < q_ref.size(); ++i)
            max_qdiff = std::max(max_qdiff, std::abs(int(q_fused[i]) - int(q_ref[i])));
        CHECK(max_qdiff <= 1, "fused SwiGLU RHT+A8 diverged from reference");
        CU_CHECK(cudaFree(d_g));
        CU_CHECK(cudaFree(d_u));
    }


    // Audit regression tests:
    // (1) Partial-warp FWHT (K=64, rot_in=64, b_a8=64 and K=128, rot_in=64, b_a8=64)
    // (2) Wide-block A8 SMEM race determinism (K=512, rot_in=128, b_a8=512 repeated 16x)
    // (3) Whole-token A8 on non-power-of-2 K (K=384, rot_in=128, a8_block_size=0) for M=1 and M=16
    // (4) Wide output rotation (N=256, K=256, rot_out=256) BF16 with FP32 staging vs FP32 reference
    {
        auto check_rht_case = [&](uint32_t M_c, uint32_t K_c, uint32_t rot_in_c, uint32_t b_a8_req, int reps, const char* label) {
            const uint32_t b_a8 = resolve_a8_block_size(K_c, b_a8_req);
            const uint32_t nb = K_c / b_a8;
            std::vector<float> h_x(M_c * K_c);
            for (size_t i = 0; i < h_x.size(); ++i)
                h_x[i] = std::sin(0.037f * float(i + 1)) * 1.5f + std::cos(0.113f * float(i)) * 0.4f;
            std::vector<uint32_t> h_sin((K_c + 31u) / 32u, 0xA55A3C69u);

            // Host reference RHT + A8
            std::vector<double> xd(M_c * K_c);
            for (uint32_t r = 0; r < M_c; ++r) {
                for (uint32_t c = 0; c < K_c; ++c) {
                    const bool neg = ((h_sin[c >> 5] >> (c & 31u)) & 1u) != 0u;
                    xd[r * K_c + c] = neg ? -double(h_x[r * K_c + c]) : double(h_x[r * K_c + c]);
                }
            }
            fwht_f64(xd.data(), M_c, K_c, rot_in_c);
            std::vector<float> x_rot(M_c * K_c);
            for (size_t i = 0; i < xd.size(); ++i) x_rot[i] = static_cast<float>(xd[i]);
            std::vector<int8_t> ref_q(M_c * K_c);
            std::vector<float> ref_sc(M_c * nb);
            std::vector<int32_t> ref_bsum(M_c * nb);
            quantize_a8_host(x_rot.data(), M_c, K_c, b_a8, ref_q.data(), ref_sc.data(), ref_bsum.data());

            float* d_in = nullptr;
            uint32_t* d_s = nullptr;
            void* d_w = nullptr;
            const size_t w_sz = rht_workspace_bytes(M_c, K_c, b_a8) + 4096u;
            CU_CHECK(cudaMalloc(&d_in, h_x.size() * sizeof(float)));
            CU_CHECK(cudaMalloc(&d_s, h_sin.size() * sizeof(uint32_t)));
            CU_CHECK(cudaMalloc(&d_w, w_sz));
            CU_CHECK(cudaMemcpy(d_in, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(d_s, h_sin.data(), h_sin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            MatrixView iv{d_in, h_x.size() * 4ull, K_c * 4ull, M_c, K_c, 16u, Dtype::F32};
            Workspace ws{d_w, w_sz, nullptr};
            std::vector<int8_t> got_q(M_c * K_c);
            std::vector<float> got_sc(M_c * nb);
            std::vector<float> got_wsum(M_c);
            for (int rep = 0; rep < reps; ++rep) {
                RhtA8Rows out{};
                CHECK(prequant_rht_a8(iv, d_s, rot_in_c, b_a8_req, ws, out) == DispatchStatus::Ok, label);
                CHECK(out.b_a8 == b_a8 && out.num_blocks == nb, label);
                CU_CHECK(cudaDeviceSynchronize());
                CU_CHECK(cudaMemcpy(got_q.data(), out.xq, got_q.size(), cudaMemcpyDeviceToHost));
                CU_CHECK(cudaMemcpy(got_sc.data(), out.scales, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CU_CHECK(cudaMemcpy(got_wsum.data(), out.weighted_sum, got_wsum.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got_q.size(); ++i)
                    CHECK(std::abs(int(got_q[i]) - int(ref_q[i])) <= 1, label);
                for (size_t i = 0; i < got_sc.size(); ++i)
                    CHECK(std::fabs(got_sc[i] - ref_sc[i]) <= 1e-5f * std::max(1.0f, ref_sc[i]), label);
                for (uint32_t r = 0; r < M_c; ++r) {
                    float ref_ws = 0.0f;
                    for (uint32_t b = 0; b < nb; ++b) ref_ws += ref_sc[r * nb + b] * float(ref_bsum[r * nb + b]);
                    CHECK(std::fabs(got_wsum[r] - ref_ws) <= 2e-3f * std::max(1.0f, std::fabs(ref_ws)), label);
                }
            }
            CU_CHECK(cudaFree(d_in));
            CU_CHECK(cudaFree(d_s));
            CU_CHECK(cudaFree(d_w));
            return 0;
        };

        if (check_rht_case(4u, 64u, 64u, 64u, 4, "partial-warp K=64 rot=64 b=64") != 0) return 1;
        if (check_rht_case(4u, 128u, 64u, 64u, 4, "partial-warp K=128 rot=64 b=64") != 0) return 1;
        if (check_rht_case(8u, 512u, 128u, 512u, 16, "wide-block b_a8=512 SMEM race check") != 0) return 1;
        if (check_rht_case(1u, 384u, 128u, 0u, 4, "whole-token A8 non-pow2 K=384 M=1") != 0) return 1;
        if (check_rht_case(16u, 384u, 128u, 0u, 4, "whole-token A8 non-pow2 K=384 M=16") != 0) return 1;
        if (check_rht_case(4u, 384u, 128u, 384u, 4, "whole-token A8 explicit K=384") != 0) return 1;
        if (check_rht_case(1u, 2048u, 512u, 128u, 4, "multi-CTA wide RHT K=2048 rot=512 M=1") != 0) return 1;
        if (check_rht_case(4u, 2048u, 512u, 128u, 4, "multi-CTA wide RHT K=2048 rot=512 M=4") != 0) return 1;
        if (check_rht_case(4u, 2048u, 1024u, 128u, 4, "multi-CTA wide RHT K=2048 rot=1024 M=4") != 0) return 1;

        // Multi-CTA fused wide SwiGLU + RHT (rot_in=512 and 1024) parity vs FP32 reference!
        for (uint32_t sw_rot : {512u, 1024u}) {
            const uint32_t SW_M = 4u, SW_K = 2048u;
            std::vector<__nv_bfloat16> hg(SW_M * SW_K), hu(SW_M * SW_K);
            std::vector<float> hsw(SW_M * SW_K);
            for (size_t i = 0; i < hg.size(); ++i) {
                hg[i] = __float2bfloat16_rn(std::sin(0.09f * float(i)) * 1.8f);
                hu[i] = __float2bfloat16_rn(std::cos(0.05f * float(i)) * 1.3f);
                const float gb = __bfloat162float(hg[i]), ub = __bfloat162float(hu[i]);
                hsw[i] = (gb / (1.0f + std::exp(-gb))) * ub;
            }
            std::vector<uint32_t> hsin(SW_K / 32u, 0x5A3C96F1u);
            __nv_bfloat16 *dg = nullptr, *du = nullptr;
            float* dx = nullptr; uint32_t* dsi = nullptr; void* dsw = nullptr;
            const size_t sw_ws = rht_workspace_bytes(SW_M, SW_K, 128u) + 8192u;
            CU_CHECK(cudaMalloc(&dg, hg.size() * 2)); CU_CHECK(cudaMalloc(&du, hu.size() * 2));
            CU_CHECK(cudaMalloc(&dx, hsw.size() * 4)); CU_CHECK(cudaMalloc(&dsi, hsin.size() * 4));
            CU_CHECK(cudaMalloc(&dsw, sw_ws));
            CU_CHECK(cudaMemcpy(dg, hg.data(), hg.size() * 2, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(du, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(dx, hsw.data(), hsw.size() * 4, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(dsi, hsin.data(), hsin.size() * 4, cudaMemcpyHostToDevice));
            RhtA8Rows xf{}, xr{};
            Workspace ws_sw{dsw, sw_ws, nullptr};
            CHECK(prequant_swiglu_rht_a8(dg, du, SW_M, SW_K, dsi, sw_rot, 128u, ws_sw, xf) == DispatchStatus::Ok,
                  "wide fused SwiGLU-RHT failed");
            CU_CHECK(cudaDeviceSynchronize());
            std::vector<int8_t> qf(SW_M * SW_K), qr(SW_M * SW_K);
            std::vector<float> wsf(SW_M), wsr(SW_M);
            CU_CHECK(cudaMemcpy(qf.data(), xf.xq, qf.size(), cudaMemcpyDeviceToHost));
            CU_CHECK(cudaMemcpy(wsf.data(), xf.weighted_sum, wsf.size() * 4, cudaMemcpyDeviceToHost));
            MatrixView inv{dx, hsw.size() * 4ull, SW_K * 4ull, SW_M, SW_K, 16u, Dtype::F32};
            CHECK(prequant_rht_a8(inv, dsi, sw_rot, 128u, ws_sw, xr) == DispatchStatus::Ok, "wide RHT ref failed");
            CU_CHECK(cudaDeviceSynchronize());
            CU_CHECK(cudaMemcpy(qr.data(), xr.xq, qr.size(), cudaMemcpyDeviceToHost));
            CU_CHECK(cudaMemcpy(wsr.data(), xr.weighted_sum, wsr.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < qf.size(); ++i)
                CHECK(std::abs(int(qf[i]) - int(qr[i])) <= 1, "wide fused SwiGLU-RHT q mismatch");
            for (uint32_t r = 0; r < SW_M; ++r)
                CHECK(std::fabs(wsf[r] - wsr[r]) <= 2e-3f * std::max(1.0f, std::fabs(wsr[r])),
                      "wide fused SwiGLU-RHT wsum mismatch");
            CU_CHECK(cudaFree(dg)); CU_CHECK(cudaFree(du)); CU_CHECK(cudaFree(dx));
            CU_CHECK(cudaFree(dsi)); CU_CHECK(cudaFree(dsw));
        }

        // Fused multi-target linear_group_prequant parity with DISTINCT uneven-width weights (80, 144, 272) + bounds/validation guards!
        {
            const Code gc = Code::fq1p5;
            const uint32_t gW = tile_words(gc);
            const uint32_t seg_ns[3] = {80u, 144u, 272u};
            uint32_t* d_seg_w[3]{};
            float* d_seg_sr[3]{};
            uint32_t* d_seg_so[3]{};
            float *d_seg_y[3]{}, *d_seg_ref[3]{};
            Fitq20Weight gws_desc[3]{};
            for (int si = 0; si < 3; ++si) {
                const uint32_t sn = seg_ns[si];
                const size_t n_u32 = size_t(K / 16u) * (sn / 16u) * gW;
                std::vector<uint32_t> hw(n_u32);
                std::vector<float> hsr(sn);
                std::vector<uint32_t> hso((sn + 31u) / 32u);
                for (size_t i = 0; i < n_u32; ++i)
                    hw[i] = uint32_t((i * 2654435761u) ^ (uint32_t(si + 1) * 0x9E3779B9u));
                for (uint32_t r = 0; r < sn; ++r)
                    hsr[r] = 0.05f + 0.01f * float((r + si * 7) % 13);
                for (size_t i = 0; i < hso.size(); ++i)
                    hso[i] = 0xA5A55A5Au ^ (uint32_t(si + 1) * 0x13579BDFu + uint32_t(i));
                CU_CHECK(cudaMalloc(&d_seg_w[si], n_u32 * 4ull));
                CU_CHECK(cudaMalloc(&d_seg_sr[si], size_t(sn) * 4ull));
                CU_CHECK(cudaMalloc(&d_seg_so[si], hso.size() * 4ull));
                CU_CHECK(cudaMalloc(&d_seg_y[si], size_t(max_M) * sn * 4ull));
                CU_CHECK(cudaMalloc(&d_seg_ref[si], size_t(max_M) * sn * 4ull));
                CU_CHECK(cudaMemcpy(d_seg_w[si], hw.data(), n_u32 * 4ull, cudaMemcpyHostToDevice));
                CU_CHECK(cudaMemcpy(d_seg_sr[si], hsr.data(), size_t(sn) * 4ull, cudaMemcpyHostToDevice));
                CU_CHECK(cudaMemcpy(d_seg_so[si], hso.data(), hso.size() * 4ull, cudaMemcpyHostToDevice));
                gws_desc[si].data = d_seg_w[si];
                gws_desc[si].s_row = d_seg_sr[si];
                gws_desc[si].sign_in = d_sin;
                gws_desc[si].out_signs = d_seg_so[si];
                gws_desc[si].rows = sn; gws_desc[si].cols = K;
                gws_desc[si].code = gc; gws_desc[si].unit = 0.12f + 0.03f * float(si);
                gws_desc[si].rot_in = 128u; gws_desc[si].rot_out = 16u; gws_desc[si].a8_block_size = B_A8;
            }
            for (uint32_t GM : {1u, 4u, 16u, 48u}) {
                RhtA8Rows gx{};
                MatrixView giv{d_X, uint64_t(GM) * K * 4ull, uint64_t(K) * 4ull, GM, K, 16u, Dtype::F32};
                Workspace gws{d_ws, ws_bytes, nullptr};
                CHECK(prequant_rht_a8(giv, d_sin, 128u, B_A8, gws, gx) == DispatchStatus::Ok, "grp prequant");
                SegTab tab{};
                for (int si = 0; si < 3; ++si) {
                    const uint32_t sn = seg_ns[si];
                    MatrixView ov{d_seg_y[si], uint64_t(GM)*sn*4ull, uint64_t(sn)*4ull, GM, sn, 16u, Dtype::F32};
                    CHECK(tab.append(gws_desc[si], ov), "SegTab append");
                }
                CHECK(linear_group_prequant(gx, tab, nullptr, sms) == DispatchStatus::Ok, "linear_group_prequant");
                for (int si = 0; si < 3; ++si) {
                    const uint32_t sn = seg_ns[si];
                    MatrixView ovr{d_seg_ref[si], uint64_t(GM)*sn*4ull, uint64_t(sn)*4ull, GM, sn, 16u, Dtype::F32};
                    CHECK(linear_prequant(gx, gws_desc[si], ovr, nullptr, sms) == DispatchStatus::Ok, "linear_prequant ref");
                }
                CU_CHECK(cudaDeviceSynchronize());
                for (int si = 0; si < 3; ++si) {
                    const uint32_t sn = seg_ns[si];
                    std::vector<float> hg(GM * sn), hr(GM * sn);
                    CU_CHECK(cudaMemcpy(hg.data(), d_seg_y[si], hg.size() * 4ull, cudaMemcpyDeviceToHost));
                    CU_CHECK(cudaMemcpy(hr.data(), d_seg_ref[si], hr.size() * 4ull, cudaMemcpyDeviceToHost));
                    double me = 0, mr = 0;
                    CHECK(check_close(hg.data(), hr.data(), GM, sn, 1e-5, 1e-5, me, mr), "group uneven seg mismatch");
                }
                // Audit guard checks: tab.count > 8 and inconsistent RhtA8Rows must be rejected.
                SegTab bad_tab = tab;
                bad_tab.count = 9u;
                CHECK(linear_group_prequant(gx, bad_tab, nullptr, sms) == DispatchStatus::Invalid, "reject tab.count>8");
                RhtA8Rows bad_x = gx;
                bad_x.num_blocks = gx.num_blocks + 1u;
                CHECK(linear_prequant(bad_x, gws_desc[0], tab.segments[0].output, nullptr, sms) == DispatchStatus::Invalid, "reject bad num_blocks");
            }
            for (int si = 0; si < 3; ++si) {
                CU_CHECK(cudaFree(d_seg_w[si])); CU_CHECK(cudaFree(d_seg_sr[si]));
                CU_CHECK(cudaFree(d_seg_so[si])); CU_CHECK(cudaFree(d_seg_y[si])); CU_CHECK(cudaFree(d_seg_ref[si]));
            }
        }

        // Whole-token non-pow2 K=384 end-to-end linear (M=1 and M=16) + wide rot_out=256 BF16 with FP32 staging
        const uint32_t RN = 256u, RK = 384u;
        const uint32_t RM = 16u;
        const Code rc = Code::plain8;
        std::vector<uint8_t> h_u8(RN * RK);
        std::vector<float> h_sr(RN), h_xr(RM * RK);
        std::vector<uint32_t> h_sin(RK / 32u, 0x13579BDFu), h_sout(RN / 32u, 0x2468ACE0u);
        for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = static_cast<uint8_t>(64u + ((i * 73u + 19u) % 128u));
        for (uint32_t r = 0; r < RN; ++r) h_sr[r] = 0.02f + 0.0001f * float(r);
        for (size_t i = 0; i < h_xr.size(); ++i) h_xr[i] = std::sin(0.05f * float(i + 1)) * 2.0f;

        uint8_t* d_u8 = nullptr;
        float *d_sr = nullptr, *d_xr = nullptr, *d_yf32 = nullptr, *d_stage = nullptr;
        __nv_bfloat16* d_ybf16 = nullptr;
        uint32_t *d_si = nullptr, *d_so = nullptr;
        void* d_rw = nullptr;
        const size_t rws_sz = rht_workspace_bytes(RM, RK, RK) + 4096u;
        CU_CHECK(cudaMalloc(&d_u8, h_u8.size()));
        CU_CHECK(cudaMalloc(&d_sr, h_sr.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_xr, h_xr.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_yf32, size_t(RM) * RN * 4ull));
        CU_CHECK(cudaMalloc(&d_stage, size_t(RM) * RN * 4ull));
        CU_CHECK(cudaMalloc(&d_ybf16, size_t(RM) * RN * 2ull));
        CU_CHECK(cudaMalloc(&d_si, h_sin.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_so, h_sout.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_rw, rws_sz));
        CU_CHECK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_sr, h_sr.data(), h_sr.size() * 4ull, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_xr, h_xr.data(), h_xr.size() * 4ull, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_si, h_sin.data(), h_sin.size() * 4ull, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_so, h_sout.data(), h_sout.size() * 4ull, cudaMemcpyHostToDevice));

        Fitq20Weight fw{};
        fw.data = d_u8; fw.s_row = d_sr; fw.sign_in = d_si; fw.out_signs = d_so;
        fw.rows = RN; fw.cols = RK; fw.code = rc; fw.unit = 1.0f;
        fw.rot_in = 128u; fw.rot_out = 256u; fw.a8_block_size = 0u; // whole-token K=384 + wide rot_out=256!

        MatrixView iv{d_xr, h_xr.size() * 4ull, RK * 4ull, RM, RK, 16u, Dtype::F32};
        MatrixView ov_f32{d_yf32, size_t(RM) * RN * 4ull, RN * 4ull, RM, RN, 16u, Dtype::F32};
        MatrixView ov_bf16{d_ybf16, size_t(RM) * RN * 2ull, RN * 2ull, RM, RN, 16u, Dtype::Bf16};
        Workspace rw{d_rw, rws_sz, nullptr};
        CHECK(linear(iv, fw, ov_f32, rw, sms) == DispatchStatus::Ok, "whole-token+wide-rot_out f32");
        CHECK(linear(iv, fw, ov_bf16, rw, sms, d_stage, size_t(RM) * RN * 4ull) == DispatchStatus::Ok, "whole-token+wide-rot_out bf16 staged");
        CU_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_f32(RM * RN);
        std::vector<__nv_bfloat16> got_bf16(RM * RN);
        CU_CHECK(cudaMemcpy(got_f32.data(), d_yf32, got_f32.size() * 4ull, cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(got_bf16.data(), d_ybf16, got_bf16.size() * 2ull, cudaMemcpyDeviceToHost));
        // Every BF16 staged output MUST be bit-exact __float2bfloat16_rn(got_f32[i])!
        for (size_t i = 0; i < got_f32.size(); ++i) {
            const float bf_val = __bfloat162float(got_bf16[i]);
            const float ref_bf = __bfloat162float(__float2bfloat16_rn(got_f32[i]));
            CHECK(bf_val == ref_bf, "wide rot_out=256 BF16 staged output must match single final BF16 rounding");
        }
        CU_CHECK(cudaFree(d_u8)); CU_CHECK(cudaFree(d_sr)); CU_CHECK(cudaFree(d_xr));
        CU_CHECK(cudaFree(d_yf32)); CU_CHECK(cudaFree(d_stage)); CU_CHECK(cudaFree(d_ybf16));
        CU_CHECK(cudaFree(d_si)); CU_CHECK(cudaFree(d_so)); CU_CHECK(cudaFree(d_rw));
        std::printf("PASS Audit regression checks (partial-warp FWHT, wide-block b_a8=512, whole-token K=384, staged rot_out=256 BF16)\n");
    }

    // Quick Glimmer-shape decode microbenchmark on GPU 0 (N=4096, K=16384, fq1p5 & fq3)!
    {
        const uint32_t BN = 4096u, BK = 16384u;
        const Code bench_codes[] = {Code::fq1p5, Code::fq2, Code::fq3, Code::fq4};
        float *d_bx = nullptr, *d_by = nullptr, *d_bsr = nullptr;
        uint32_t* d_bsin = nullptr;
        void* d_bws = nullptr;
        const size_t bws_sz = rht_workspace_bytes(1u, BK, 128u) + 4096u;
        CU_CHECK(cudaMalloc(&d_bx, BK * sizeof(float)));
        CU_CHECK(cudaMalloc(&d_by, BN * sizeof(float)));
        CU_CHECK(cudaMalloc(&d_bsr, BN * sizeof(float)));
        CU_CHECK(cudaMalloc(&d_bsin, (BK / 32u) * sizeof(uint32_t)));
        CU_CHECK(cudaMalloc(&d_bws, bws_sz));
        CU_CHECK(cudaMemset(d_bx, 0, BK * sizeof(float)));
        CU_CHECK(cudaMemset(d_bsr, 0, BN * sizeof(float)));
        CU_CHECK(cudaMemset(d_bsin, 0, (BK / 32u) * sizeof(uint32_t)));
        RhtA8Rows bx_a8{};
        MatrixView b_in{d_bx, BK * 4ull, BK * 4ull, 1u, BK, 16u, Dtype::F32};
        MatrixView b_out{d_by, BN * 4ull, BN * 4ull, 1u, BN, 16u, Dtype::F32};
        Workspace b_ws{d_bws, bws_sz, nullptr};
        CHECK(prequant_rht_a8(b_in, d_bsin, 128u, 128u, b_ws, bx_a8) == DispatchStatus::Ok, "bench prequant");

        for (Code bc : bench_codes) {
            const size_t bytes = size_t(BK / 16u) * (BN / 16u) * tile_words(bc) * 4ull;
            void* d_bw = nullptr;
            CU_CHECK(cudaMalloc(&d_bw, bytes));
            CU_CHECK(cudaMemset(d_bw, 0, bytes));
            Fitq20Weight bw{};
            bw.data = d_bw; bw.s_row = d_bsr; bw.sign_in = d_bsin;
            bw.rows = BN; bw.cols = BK; bw.code = bc; bw.unit = 0.15f;
            bw.rot_in = 128u; bw.rot_out = 1u; bw.a8_block_size = 128u;
            for (int i = 0; i < 10; ++i)
                CHECK(linear_prequant(bx_a8, bw, b_out, nullptr, sms) == DispatchStatus::Ok, "bench warmup");
            cudaEvent_t ev0, ev1;
            CU_CHECK(cudaEventCreate(&ev0));
            CU_CHECK(cudaEventCreate(&ev1));
            CU_CHECK(cudaEventRecord(ev0));
            constexpr int iters = 100;
            for (int i = 0; i < iters; ++i)
                CHECK(linear_prequant(bx_a8, bw, b_out, nullptr, sms) == DispatchStatus::Ok, "bench run");
            CU_CHECK(cudaEventRecord(ev1));
            CU_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CU_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double avg_us = (ms * 1000.0) / iters;
            const double gbps = (double(bytes + BN * 4ull) / 1e9) / (avg_us / 1e6);
            std::printf("BENCH RTX3060 M=1 %ux%u %-6s : %6.1f us  (%5.1f GB/s effective weight BW)\n",
                        BN, BK, std::string(code_name(bc)).c_str(), avg_us, gbps);
            CU_CHECK(cudaEventDestroy(ev0));
            CU_CHECK(cudaEventDestroy(ev1));
            CU_CHECK(cudaFree(d_bw));
        }
        CU_CHECK(cudaFree(d_bx)); CU_CHECK(cudaFree(d_by));
        CU_CHECK(cudaFree(d_bsr)); CU_CHECK(cudaFree(d_bsin)); CU_CHECK(cudaFree(d_bws));
    }

    CU_CHECK(cudaFree(d_X));
    CU_CHECK(cudaFree(d_Y));
    CU_CHECK(cudaFree(d_ws));
    CU_CHECK(cudaFree(d_sin));

    // =========================================================================
    // Sm80Chunk128x64 GPU Repack + Zero-Shuffle Stream/Prefill Parity (ALL 16 CODES!)
    // Covers: full 128-row (N=256) & compact 64-row tail (N=192 = 128+64),
    //         M in {1, 4, 16, 48, 80, 160} (WK=1/2/4 + T=32/64/128), rot_out in {64, 128},
    //         fused multi-target GroupLaunch (decode + T=128 prefill, F32 & BF16),
    //         and fast register rht_a8_512 / rht_a8_4096 / swiglu_rht_512 (single & multicta).
    // =========================================================================
    {
        double sm80_worst_abs = 0.0;
        const uint32_t SM_K = 512u;
        const uint32_t SM_MAX_M = 160u;
        std::vector<float> hx(size_t(SM_MAX_M) * SM_K);
        std::vector<uint32_t> hsin(SM_K / 32u, 0x5A5AA5A5u);
        for (size_t i = 0; i < hx.size(); ++i)
            hx[i] = float(int((i * 19u + 7u) % 23u) - 11) * 0.08f;
        float* d_smx = nullptr;
        uint32_t* d_smsin = nullptr;
        void* d_smws = nullptr;
        const size_t sm_ws_b = rht_workspace_bytes(SM_MAX_M, SM_K, 128u) + 65536ull;
        CU_CHECK(cudaMalloc(&d_smx, hx.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_smsin, hsin.size() * 4ull));
        CU_CHECK(cudaMalloc(&d_smws, sm_ws_b));
        CU_CHECK(cudaMemcpy(d_smx, hx.data(), hx.size() * 4ull, cudaMemcpyHostToDevice));
        CU_CHECK(cudaMemcpy(d_smsin, hsin.data(), hsin.size() * 4ull, cudaMemcpyHostToDevice));

        for (uint32_t ci = 0u; ci <= static_cast<uint32_t>(Code::plain8); ++ci) {
            const Code sc = static_cast<Code>(ci);
            const uint32_t W = tile_words(sc);
            for (uint32_t SN : {384u, 256u, 192u}) { // 384=3 chunks (WK=1 at sms=1), 256=2 full chunks, 192=1 full + 64-row compact tail
                const uint32_t rot_out = (SN == 256u) ? 128u : 64u;
                const size_t w_bytes = (sc == Code::plain8)
                    ? (size_t(SN) * SM_K)
                    : (size_t(SM_K / 16u) * (SN / 16u) * W * 4ull);
                std::vector<uint8_t> hw(w_bytes);
                for (size_t i = 0; i < w_bytes; ++i)
                    hw[i] = static_cast<uint8_t>(test_hash32(uint32_t(i) ^ (ci * 0x9E3779B1u) ^ (SN << 16)) & 0xFFu);
                std::vector<float> hsr(SN);
                for (uint32_t r = 0; r < SN; ++r) hsr[r] = 0.04f + 0.005f * float((r + ci) % 19u);
                std::vector<uint32_t> hso((SN + 31u) / 32u, 0x3C3CC3C3u ^ (ci * 0x11111111u));

                uint8_t *d_can = nullptr, *d_sm80 = nullptr;
                float *d_sr = nullptr, *d_yref = nullptr, *d_ysm = nullptr;
                uint32_t* d_so = nullptr;
                CU_CHECK(cudaMalloc(&d_can, w_bytes));
                CU_CHECK(cudaMalloc(&d_sm80, w_bytes));
                CU_CHECK(cudaMalloc(&d_sr, size_t(SN) * 4ull));
                CU_CHECK(cudaMalloc(&d_so, hso.size() * 4ull));
                CU_CHECK(cudaMalloc(&d_yref, size_t(SM_MAX_M) * SN * 4ull));
                CU_CHECK(cudaMalloc(&d_ysm, size_t(SM_MAX_M) * SN * 4ull));
                CU_CHECK(cudaMemcpy(d_can, hw.data(), w_bytes, cudaMemcpyHostToDevice));
                CU_CHECK(cudaMemcpy(d_sr, hsr.data(), size_t(SN) * 4ull, cudaMemcpyHostToDevice));
                CU_CHECK(cudaMemcpy(d_so, hso.data(), hso.size() * 4ull, cudaMemcpyHostToDevice));
                CHECK(repack_to_sm80(d_can, d_sm80, sc, SN, SM_K, nullptr) == DispatchStatus::Ok, "repack_to_sm80");

                Fitq20Weight w_can{}, w_sm{};
                w_can.data = d_can; w_can.s_row = d_sr; w_can.sign_in = d_smsin; w_can.out_signs = d_so;
                w_can.rows = SN; w_can.cols = SM_K; w_can.code = sc;
                w_can.unit = (sc == Code::plain8) ? 1.0f : 0.13f;
                w_can.rot_in = 128u; w_can.rot_out = rot_out; w_can.a8_block_size = 128u; w_can.layout = 0u;
                w_sm = w_can; w_sm.data = d_sm80; w_sm.layout = 1u;

                for (uint32_t GM : {1u, 4u, 9u, 11u, 13u, 15u, 16u, 17u, 48u, 80u, 160u}) {
                    RhtA8Rows rx{};
                    MatrixView iv{d_smx, uint64_t(GM)*SM_K*4ull, uint64_t(SM_K)*4ull, GM, SM_K, 16u, Dtype::F32};
                    CHECK(prequant_rht_a8(iv, d_smsin, 128u, 128u, {d_smws, sm_ws_b, nullptr}, rx) == DispatchStatus::Ok, "sm80 pq");
                    MatrixView oref{d_yref, uint64_t(GM)*SN*4ull, uint64_t(SN)*4ull, GM, SN, 16u, Dtype::F32};
                    MatrixView osm{d_ysm, uint64_t(GM)*SN*4ull, uint64_t(SN)*4ull, GM, SN, 16u, Dtype::F32};
                    const std::vector<unsigned> sms_list = (GM >= 9u && GM <= 16u)
                        ? std::vector<unsigned>{1u, 2u, 64u}
                        : ((GM == 160u) ? std::vector<unsigned>{1u} : std::vector<unsigned>{sms});
                    const std::vector<uint32_t> rot_list = (GM == 15u && SN == 256u)
                        ? std::vector<uint32_t>{1u, rot_out, 256u}
                        : std::vector<uint32_t>{rot_out};
                    for (uint32_t ro : rot_list) {
                        Fitq20Weight wc_r = w_can, ws_r = w_sm;
                        wc_r.rot_out = ro; ws_r.rot_out = ro;
                        if (ro <= 1u) { wc_r.out_signs = nullptr; ws_r.out_signs = nullptr; }
                        CHECK(linear_prequant(rx, wc_r, oref, nullptr, sms) == DispatchStatus::Ok, "sm80 ref");
                        CU_CHECK(cudaDeviceSynchronize());
                        std::vector<float> href(size_t(GM) * SN), hsm(size_t(GM) * SN);
                        CU_CHECK(cudaMemcpy(href.data(), d_yref, href.size() * 4ull, cudaMemcpyDeviceToHost));
                        for (unsigned sms_arg : sms_list) {
                            CU_CHECK(cudaMemset(d_ysm, 0xFF, size_t(GM) * SN * 4ull));
                            CHECK(linear_prequant(rx, ws_r, osm, nullptr, sms_arg) == DispatchStatus::Ok, "sm80 run");
                            CU_CHECK(cudaDeviceSynchronize());
                            CU_CHECK(cudaMemcpy(hsm.data(), d_ysm, hsm.size() * 4ull, cudaMemcpyDeviceToHost));
                            double me = 0, mr = 0;
                            CHECK(check_close(hsm.data(), href.data(), GM, SN, 1e-4, 1e-4, me, mr), "Sm80Chunk128x64 parity mismatch");
                            if (me > sm80_worst_abs) sm80_worst_abs = me;
                        }
                    }
                }
                CU_CHECK(cudaFree(d_can)); CU_CHECK(cudaFree(d_sm80)); CU_CHECK(cudaFree(d_sr));
                CU_CHECK(cudaFree(d_so)); CU_CHECK(cudaFree(d_yref)); CU_CHECK(cudaFree(d_ysm));
            }
        }

        // Fused GroupLaunch Sm80Chunk128x64 parity: decode (uneven 128/192/256 with compact tail) + prefill T=128 (256/128/256), F32 & BF16!
        for (Code gc : {Code::fq1p5, Code::fq1p75, Code::fq2, Code::fq2p5, Code::fq3, Code::fq3p5}) {
            const uint32_t W = tile_words(gc);
            for (int mode = 0; mode < 2; ++mode) { // 0=decode(128,192,256), 1=prefill_T128(256,128,256)
                const uint32_t ns[3] = { mode == 0 ? 128u : 256u, mode == 0 ? 192u : 128u, 256u };
                const uint32_t ms_list[5] = { mode == 0 ? 1u : 160u, mode == 0 ? 4u : 160u, 9u, 15u, 16u };
                const uint32_t n_m = mode == 0 ? 5u : 1u;
                uint8_t *d_c[3]{}, *d_s[3]{};
                float *d_sr[3]{}, *d_yr[3]{}, *d_yg[3]{};
                uint32_t *d_so[3]{};
                __nv_bfloat16 *d_yr_bf[3]{}, *d_yg_bf[3]{};
                Fitq20Weight wc[3]{}, ws[3]{};
                for (int k = 0; k < 3; ++k) {
                    const uint32_t SN = ns[k];
                    const size_t wb = size_t(SM_K / 16u) * (SN / 16u) * W * 4ull;
                    std::vector<uint8_t> hw(wb);
                    for (size_t i = 0; i < wb; ++i) hw[i] = static_cast<uint8_t>((i * 73u + k * 41u + uint32_t(gc)) & 0xFFu);
                    std::vector<float> hsr(SN, 0.05f + 0.01f * float(k));
                    std::vector<uint32_t> hso((SN + 31u) / 32u, 0xA5A55A5Au ^ (k * 0x13579BDFu));
                    CU_CHECK(cudaMalloc(&d_c[k], wb)); CU_CHECK(cudaMalloc(&d_s[k], wb));
                    CU_CHECK(cudaMalloc(&d_sr[k], size_t(SN) * 4ull)); CU_CHECK(cudaMalloc(&d_so[k], hso.size() * 4ull));
                    CU_CHECK(cudaMalloc(&d_yr[k], size_t(SM_MAX_M) * SN * 4ull));
                    CU_CHECK(cudaMalloc(&d_yg[k], size_t(SM_MAX_M) * SN * 4ull));
                    CU_CHECK(cudaMalloc(&d_yr_bf[k], size_t(SM_MAX_M) * SN * 2ull));
                    CU_CHECK(cudaMalloc(&d_yg_bf[k], size_t(SM_MAX_M) * SN * 2ull));
                    CU_CHECK(cudaMemcpy(d_c[k], hw.data(), wb, cudaMemcpyHostToDevice));
                    CU_CHECK(cudaMemcpy(d_sr[k], hsr.data(), size_t(SN) * 4ull, cudaMemcpyHostToDevice));
                    CU_CHECK(cudaMemcpy(d_so[k], hso.data(), hso.size() * 4ull, cudaMemcpyHostToDevice));
                    CHECK(repack_to_sm80(d_c[k], d_s[k], gc, SN, SM_K, nullptr) == DispatchStatus::Ok, "grp repack");
                    wc[k].data = d_c[k]; wc[k].s_row = d_sr[k]; wc[k].sign_in = d_smsin; wc[k].out_signs = d_so[k];
                    wc[k].rows = SN; wc[k].cols = SM_K; wc[k].code = gc; wc[k].unit = 0.12f;
                    wc[k].rot_in = 128u; wc[k].rot_out = (SN == 192u) ? 64u : 128u; wc[k].a8_block_size = 128u; wc[k].layout = 0u;
                    ws[k] = wc[k]; ws[k].data = d_s[k]; ws[k].layout = 1u;
                }
                for (uint32_t mi = 0; mi < n_m; ++mi) {
                    const uint32_t GM = ms_list[mi];
                    RhtA8Rows rx{};
                    MatrixView iv{d_smx, uint64_t(GM)*SM_K*4ull, uint64_t(SM_K)*4ull, GM, SM_K, 16u, Dtype::F32};
                    CHECK(prequant_rht_a8(iv, d_smsin, 128u, 128u, {d_smws, sm_ws_b, nullptr}, rx) == DispatchStatus::Ok, "grp pq");
                    // F32 & BF16 grouped checks
                    for (int dt = 0; dt < 2; ++dt) {
                        SegTab tab{}; tab.count = 3u;
                        for (int k = 0; k < 3; ++k) {
                            const uint32_t SN = ns[k];
                            MatrixView oref = (dt == 0)
                                ? MatrixView{d_yr[k], uint64_t(GM)*SN*4ull, uint64_t(SN)*4ull, GM, SN, 16u, Dtype::F32}
                                : MatrixView{d_yr_bf[k], uint64_t(GM)*SN*2ull, uint64_t(SN)*2ull, GM, SN, 16u, Dtype::Bf16};
                            MatrixView ogrp = (dt == 0)
                                ? MatrixView{d_yg[k], uint64_t(GM)*SN*4ull, uint64_t(SN)*4ull, GM, SN, 16u, Dtype::F32}
                                : MatrixView{d_yg_bf[k], uint64_t(GM)*SN*2ull, uint64_t(SN)*2ull, GM, SN, 16u, Dtype::Bf16};
                            CHECK(linear_prequant(rx, wc[k], oref, nullptr, sms) == DispatchStatus::Ok, "grp ref");
                            tab.segments[k] = {ws[k], ogrp};
                        }
                        const std::vector<unsigned> sms_cases = (mode == 0)
                            ? std::vector<unsigned>{1u, 3u, 5u}
                            : ((dt == 0) ? std::vector<unsigned>{1u, 108u} : std::vector<unsigned>{1u});
                        for (unsigned gsms : sms_cases) {
                            CHECK(linear_group_prequant(rx, tab, nullptr, gsms) == DispatchStatus::Ok, "grp sm80 run");
                            CU_CHECK(cudaDeviceSynchronize());
                            for (int k = 0; k < 3; ++k) {
                                const uint32_t SN = ns[k];
                                std::vector<float> hr(size_t(GM) * SN), hg(size_t(GM) * SN);
                                if (dt == 0) {
                                    CU_CHECK(cudaMemcpy(hr.data(), d_yr[k], hr.size() * 4ull, cudaMemcpyDeviceToHost));
                                    CU_CHECK(cudaMemcpy(hg.data(), d_yg[k], hg.size() * 4ull, cudaMemcpyDeviceToHost));
                                } else {
                                    std::vector<__nv_bfloat16> br(hr.size()), bg(hg.size());
                                    CU_CHECK(cudaMemcpy(br.data(), d_yr_bf[k], br.size() * 2ull, cudaMemcpyDeviceToHost));
                                    CU_CHECK(cudaMemcpy(bg.data(), d_yg_bf[k], bg.size() * 2ull, cudaMemcpyDeviceToHost));
                                    for (size_t i = 0; i < hr.size(); ++i) {
                                        hr[i] = __bfloat162float(br[i]);
                                        hg[i] = __bfloat162float(bg[i]);
                                    }
                                }
                                double me = 0, mr = 0;
                                const double tol = (dt == 0) ? 1e-4 : 2e-2;
                                CHECK(check_close(hg.data(), hr.data(), GM, SN, tol, tol, me, mr), "Sm80 GroupLaunch parity mismatch");
                                if (dt == 0 && me > sm80_worst_abs) sm80_worst_abs = me;
                            }
                        }
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    CU_CHECK(cudaFree(d_c[k])); CU_CHECK(cudaFree(d_s[k])); CU_CHECK(cudaFree(d_sr[k]));
                    CU_CHECK(cudaFree(d_so[k])); CU_CHECK(cudaFree(d_yr[k])); CU_CHECK(cudaFree(d_yg[k]));
                    CU_CHECK(cudaFree(d_yr_bf[k])); CU_CHECK(cudaFree(d_yg_bf[k]));
                }
            }
        }

        // Fast register RHT-512 (single & multicta), RHT-4096 (exch[4][256]), and SwiGLU+RHT-512 (single & multicta) parity!
        {
            auto cpu_fwht = [](std::vector<float>& v, uint32_t rot) {
                const float inv = 1.0f / std::sqrt(float(rot));
                for (size_t base = 0; base < v.size(); base += rot) {
                    for (uint32_t h = 1u; h < rot; h <<= 1) {
                        for (uint32_t i = 0u; i < rot; i += h << 1) {
                            for (uint32_t j = 0u; j < h; ++j) {
                                const float a = v[base + i + j], b = v[base + i + j + h];
                                v[base + i + j] = a + b;
                                v[base + i + j + h] = a - b;
                            }
                        }
                    }
                    for (uint32_t i = 0u; i < rot; ++i) v[base + i] *= inv;
                }
            };
            const uint32_t RK = 4096u, RM_MAX = 32u;
            std::vector<float> hin(size_t(RM_MAX) * RK);
            std::vector<__nv_bfloat16> hgate(hin.size()), hup(hin.size());
            std::vector<uint32_t> hsn(RK / 32u, 0x9669A55Au);
            for (size_t i = 0; i < hin.size(); ++i) {
                hin[i] = float(int((i * 37u + 13u) % 29u) - 14) * 0.07f;
                hgate[i] = __float2bfloat16(float(int((i * 17u + 3u) % 19u) - 9) * 0.11f);
                hup[i]   = __float2bfloat16(float(int((i * 23u + 5u) % 17u) - 8) * 0.09f);
            }
            float* d_ri = nullptr; __nv_bfloat16 *d_rg = nullptr, *d_ru = nullptr;
            uint32_t* d_rsn = nullptr; void* d_rws = nullptr;
            const size_t rws_b = rht_workspace_bytes(RM_MAX, RK, 128u) + 65536ull;
            CU_CHECK(cudaMalloc(&d_ri, hin.size() * 4ull));
            CU_CHECK(cudaMalloc(&d_rg, hgate.size() * 2ull));
            CU_CHECK(cudaMalloc(&d_ru, hup.size() * 2ull));
            CU_CHECK(cudaMalloc(&d_rsn, hsn.size() * 4ull));
            CU_CHECK(cudaMalloc(&d_rws, rws_b));
            CU_CHECK(cudaMemcpy(d_ri, hin.data(), hin.size() * 4ull, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(d_rg, hgate.data(), hgate.size() * 2ull, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(d_ru, hup.data(), hup.size() * 2ull, cudaMemcpyHostToDevice));
            CU_CHECK(cudaMemcpy(d_rsn, hsn.data(), hsn.size() * 4ull, cudaMemcpyHostToDevice));

            for (uint32_t RM : {1u, 4u, 32u}) {
                // 1) rot_in = 512 & 4096 via prequant_rht_a8
                for (uint32_t rot : {512u, 4096u}) {
                    RhtA8Rows ro{};
                    MatrixView iv{d_ri, uint64_t(RM)*RK*4ull, uint64_t(RK)*4ull, RM, RK, 16u, Dtype::F32};
                    CHECK(prequant_rht_a8(iv, d_rsn, rot, 128u, {d_rws, rws_b, nullptr}, ro) == DispatchStatus::Ok, "rht512/4096");
                    CU_CHECK(cudaDeviceSynchronize());
                    std::vector<int8_t> hq(size_t(RM) * RK);
                    std::vector<float> hsc(size_t(RM) * (RK / 128u)), hws(RM);
                    CU_CHECK(cudaMemcpy(hq.data(), ro.xq, hq.size(), cudaMemcpyDeviceToHost));
                    CU_CHECK(cudaMemcpy(hsc.data(), ro.scales, hsc.size() * 4ull, cudaMemcpyDeviceToHost));
                    CU_CHECK(cudaMemcpy(hws.data(), ro.weighted_sum, hws.size() * 4ull, cudaMemcpyDeviceToHost));
                    for (uint32_t r = 0; r < RM; ++r) {
                        std::vector<float> ref(RK);
                        for (uint32_t c = 0; c < RK; ++c) {
                            const float sg = ((hsn[c >> 5] >> (c & 31u)) & 1u) ? -1.0f : 1.0f;
                            ref[c] = hin[size_t(r) * RK + c] * sg;
                        }
                        cpu_fwht(ref, rot);
                        double ref_ws = 0.0;
                        for (uint32_t b = 0; b < RK / 128u; ++b) {
                            float amax = 1e-8f;
                            for (uint32_t j = 0; j < 128u; ++j) amax = std::max(amax, std::fabs(ref[b * 128u + j]));
                            const float sc = amax / 127.0f;
                            CHECK(std::fabs(hsc[size_t(r) * (RK / 128u) + b] - sc) <= 1e-5f * (1.0f + sc), "rht512/4096 scale");
                            int32_t sa = 0;
                            for (uint32_t j = 0; j < 128u; ++j) {
                                const int qref = std::max(-127, std::min(127, int(std::nearbyint(ref[b * 128u + j] * (127.0f / amax)))));
                                const int qgot = int(hq[size_t(r) * RK + b * 128u + j]);
                                CHECK(std::abs(qgot - qref) <= 1, "rht512/4096 xq");
                                sa += qgot;
                            }
                            ref_ws += double(hsc[size_t(r) * (RK / 128u) + b]) * double(sa);
                        }
                        CHECK(std::fabs(double(hws[r]) - ref_ws) <= 1e-3 * (1.0 + std::fabs(ref_ws)), "rht512/4096 wsum");
                    }
                }
                // 2) SwiGLU + rot_in = 512 via prequant_swiglu_rht_a8
                {
                    RhtA8Rows ro{};
                    CHECK(prequant_swiglu_rht_a8(d_rg, d_ru, RM, RK, d_rsn, 512u, 128u, {d_rws, rws_b, nullptr}, ro) == DispatchStatus::Ok, "swiglu512");
                    CU_CHECK(cudaDeviceSynchronize());
                    std::vector<int8_t> hq(size_t(RM) * RK);
                    std::vector<float> hsc(size_t(RM) * (RK / 128u)), hws(RM);
                    CU_CHECK(cudaMemcpy(hq.data(), ro.xq, hq.size(), cudaMemcpyDeviceToHost));
                    CU_CHECK(cudaMemcpy(hsc.data(), ro.scales, hsc.size() * 4ull, cudaMemcpyDeviceToHost));
                    CU_CHECK(cudaMemcpy(hws.data(), ro.weighted_sum, hws.size() * 4ull, cudaMemcpyDeviceToHost));
                    for (uint32_t r = 0; r < RM; ++r) {
                        std::vector<float> ref(RK);
                        for (uint32_t c = 0; c < RK; ++c) {
                            const float g = __bfloat162float(hgate[size_t(r) * RK + c]);
                            const float u = __bfloat162float(hup[size_t(r) * RK + c]);
                            const float sg = ((hsn[c >> 5] >> (c & 31u)) & 1u) ? -1.0f : 1.0f;
                            ref[c] = (g / (1.0f + std::exp(-g))) * u * sg;
                        }
                        cpu_fwht(ref, 512u);
                        double ref_ws = 0.0;
                        for (uint32_t b = 0; b < RK / 128u; ++b) {
                            float amax = 1e-8f;
                            for (uint32_t j = 0; j < 128u; ++j) amax = std::max(amax, std::fabs(ref[b * 128u + j]));
                            const float sc = amax / 127.0f;
                            CHECK(std::fabs(hsc[size_t(r) * (RK / 128u) + b] - sc) <= 1e-4f * (1.0f + sc), "swiglu512 scale");
                            int32_t sa = 0;
                            for (uint32_t j = 0; j < 128u; ++j) {
                                const int qref = std::max(-127, std::min(127, int(std::nearbyint(ref[b * 128u + j] * (127.0f / amax)))));
                                const int qgot = int(hq[size_t(r) * RK + b * 128u + j]);
                                CHECK(std::abs(qgot - qref) <= 1, "swiglu512 xq");
                                sa += qgot;
                            }
                            ref_ws += double(hsc[size_t(r) * (RK / 128u) + b]) * double(sa);
                        }
                        CHECK(std::fabs(double(hws[r]) - ref_ws) <= 1e-3 * (1.0 + std::fabs(ref_ws)), "swiglu512 wsum");
                    }
                }
            }
            CU_CHECK(cudaFree(d_ri)); CU_CHECK(cudaFree(d_rg)); CU_CHECK(cudaFree(d_ru));
            CU_CHECK(cudaFree(d_rsn)); CU_CHECK(cudaFree(d_rws));
        }

        // Hardened BF16 Tensor Core A16 plain8 parity vs exact FP32 CPU reference:
        // row+col varying weights (no 256-period repetition), partial N tails (16/48/80/208),
        // varied K (64/192/512), odd M (1..24), padded stride, misaligned fallback, rot_in>1 rejection
        {
            double a16_worst = 0.0;
            const uint32_t AMAX_M = 24u;
            for (uint32_t AK : {64u, 192u, 512u}) {
                for (uint32_t AN : {16u, 48u, 80u, 208u, 256u}) {
                    if (AK != 512u && AN != 208u) continue;
                    std::vector<uint8_t> hu8(size_t(AN) * AK);
                    for (uint32_t r = 0; r < AN; ++r) {
                        for (uint32_t c = 0; c < AK; ++c) {
                            hu8[size_t(r) * AK + c] = static_cast<uint8_t>(test_hash32(r * 4099u + c * 131u + AN) & 0xFFu);
                        }
                    }
                    std::vector<float> hsr(AN);
                    for (uint32_t r = 0; r < AN; ++r) hsr[r] = 0.03f + 0.002f * float(r % 17u);

                    uint8_t* d_u8 = nullptr;
                    float *d_asr = nullptr, *d_yf = nullptr;
                    __nv_bfloat16 *d_xb = nullptr, *d_yb = nullptr;
                    const uint32_t max_pad = AK + 8u;
                    CU_CHECK(cudaMalloc(&d_u8, hu8.size()));
                    CU_CHECK(cudaMalloc(&d_asr, size_t(AN) * 4ull));
                    CU_CHECK(cudaMalloc(&d_xb, (size_t(AMAX_M) * max_pad + 8ull) * 2ull));
                    CU_CHECK(cudaMalloc(&d_yf, size_t(AMAX_M) * AN * 4ull));
                    CU_CHECK(cudaMalloc(&d_yb, size_t(AMAX_M) * AN * 2ull));
                    CU_CHECK(cudaMemcpy(d_u8, hu8.data(), hu8.size(), cudaMemcpyHostToDevice));
                    CU_CHECK(cudaMemcpy(d_asr, hsr.data(), size_t(AN) * 4ull, cudaMemcpyHostToDevice));

                    Fitq20Weight aw{};
                    aw.data = d_u8; aw.s_row = d_asr;
                    aw.rows = AN; aw.cols = AK; aw.code = Code::plain8; aw.unit = 1.0f;
                    aw.rot_in = 1u; aw.rot_out = 1u; aw.a8_block_size = 0u; aw.layout = 0u;

                    for (uint32_t AM : {1u, 7u, 8u, 9u, 11u, 13u, 15u, 16u, 24u}) {
                        const uint32_t pad_cols = (AN == 208u && AM == 15u) ? (AK + 8u) : AK;
                        std::vector<__nv_bfloat16> hxb(size_t(AM) * pad_cols, __float2bfloat16_rn(0.0f));
                        for (uint32_t m = 0; m < AM; ++m) {
                            for (uint32_t k = 0; k < AK; ++k) {
                                hxb[size_t(m) * pad_cols + k] = __float2bfloat16_rn(float(int(((m * 131u + k) * 29u + 5u) % 31u) - 15) * 0.09f);
                            }
                        }
                        CU_CHECK(cudaMemcpy(d_xb, hxb.data(), hxb.size() * 2ull, cudaMemcpyHostToDevice));
                        std::vector<float> href(size_t(AM) * AN, 0.0f);
                        for (uint32_t m = 0; m < AM; ++m) {
                            for (uint32_t n = 0; n < AN; ++n) {
                                double acc = 0.0;
                                for (uint32_t k = 0; k < AK; ++k) {
                                    const int8_t q = static_cast<int8_t>(hu8[size_t(n) * AK + k] ^ 0x80u);
                                    acc += double(q) * double(__bfloat162float(hxb[size_t(m) * pad_cols + k]));
                                }
                                href[size_t(m) * AN + n] = float(acc * double(hsr[n]));
                            }
                        }
                        MatrixView iv{d_xb, uint64_t(AM) * pad_cols * 2ull, uint64_t(pad_cols) * 2ull, AM, AK, 16u, Dtype::Bf16};
                        MatrixView ovf{d_yf, uint64_t(AM) * AN * 4ull, uint64_t(AN) * 4ull, AM, AN, 16u, Dtype::F32};
                        MatrixView ovb{d_yb, uint64_t(AM) * AN * 2ull, uint64_t(AN) * 2ull, AM, AN, 16u, Dtype::Bf16};
                        for (unsigned test_sms : {1u, 2u, 64u}) {
                            CU_CHECK(cudaMemset(d_yf, 0xFF, href.size() * 4ull));
                            CU_CHECK(cudaMemset(d_yb, 0xFF, href.size() * 2ull));
                            CHECK(linear_a16(iv, aw, ovf, nullptr, test_sms) == DispatchStatus::Ok, "plain8 A16 TC f32");
                            CHECK(linear_a16(iv, aw, ovb, nullptr, test_sms) == DispatchStatus::Ok, "plain8 A16 TC bf16");
                            CU_CHECK(cudaDeviceSynchronize());
                            std::vector<float> hgf(href.size());
                            std::vector<__nv_bfloat16> hgb(href.size());
                            CU_CHECK(cudaMemcpy(hgf.data(), d_yf, hgf.size() * 4ull, cudaMemcpyDeviceToHost));
                            CU_CHECK(cudaMemcpy(hgb.data(), d_yb, hgb.size() * 2ull, cudaMemcpyDeviceToHost));
                            double me = 0, mr = 0;
                            CHECK(check_close(hgf.data(), href.data(), AM, AN, 1e-3, 1e-4, me, mr), "plain8 A16 TC f32 mismatch");
                            if (me > a16_worst) a16_worst = me;
                            std::vector<float> hgb_f(href.size());
                            for (size_t i = 0; i < href.size(); ++i) hgb_f[i] = __bfloat162float(hgb[i]);
                            CHECK(check_close(hgb_f.data(), href.data(), AM, AN, 2e-2, 2e-2, me, mr), "plain8 A16 TC bf16 mismatch");
                        }
                        if (AN == 208u && AK == 512u && AM == 9u) {
                            CU_CHECK(cudaMemcpy(d_xb + 4, hxb.data(), size_t(AM) * AK * 2ull, cudaMemcpyHostToDevice));
                            MatrixView iv_mis{d_xb + 4, uint64_t(AM) * AK * 2ull, uint64_t(AK) * 2ull, AM, AK, 8u, Dtype::Bf16};
                            CHECK(linear_a16(iv_mis, aw, ovf, nullptr, 64u) == DispatchStatus::Ok, "plain8 A16 misaligned fallback");
                            CU_CHECK(cudaDeviceSynchronize());
                            std::vector<float> hgf(href.size());
                            CU_CHECK(cudaMemcpy(hgf.data(), d_yf, hgf.size() * 4ull, cudaMemcpyDeviceToHost));
                            double me = 0, mr = 0;
                            CHECK(check_close(hgf.data(), href.data(), AM, AN, 1e-3, 1e-4, me, mr), "plain8 A16 fallback mismatch");
                            Fitq20Weight aw_rot = aw; aw_rot.rot_in = 128u;
                            CHECK(linear_a16(iv, aw_rot, ovf, nullptr, 64u) == DispatchStatus::Unsupported, "linear_a16 must reject rot_in>1");
                        }
                    }
                    CU_CHECK(cudaFree(d_u8)); CU_CHECK(cudaFree(d_asr));
                    CU_CHECK(cudaFree(d_xb)); CU_CHECK(cudaFree(d_yf)); CU_CHECK(cudaFree(d_yb));
                }
            }
            std::printf("PASS plain8 A16 BF16 TensorCore (AN=16..256, AK=64..512, M=1..24, WK=1/2/4, pad+fallback) max_abs=%.2e\n", a16_worst);
        }

        // Astra P1/P2 negative API guards: misaligned dst, in-place/overlapping repack, misaligned src
        {
            uint8_t* d_buf = nullptr;
            CU_CHECK(cudaMalloc(&d_buf, 128ull * 128ull * 2ull));
            CHECK(repack_to_sm80(d_buf, d_buf, Code::plain8, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject overlapping plain8 repack");
            CHECK(repack_to_sm80(d_buf, d_buf, Code::fq2, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject overlapping packed repack");
            CHECK(repack_to_sm80(d_buf, d_buf + 4, Code::fq2, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject misaligned dst packed repack");
            CHECK(repack_to_sm80(d_buf + 4, d_buf + 16384, Code::plain8, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject misaligned src plain8 repack");
            CHECK(repack_to_sm80(d_buf + 4, d_buf + 16384, Code::fq2, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject 4B-only aligned src v4 packed repack");
            CHECK(repack_to_sm80(d_buf + 8, d_buf + 16384, Code::fq2, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject 8B-only aligned src v4 packed repack");
            CHECK(repack_to_sm80(d_buf + 4, d_buf + 16384, Code::fq1p75, 128u, 128u, nullptr) == DispatchStatus::Invalid,
                  "reject 4B-only aligned src v2 packed repack");
            // Invalid input/output view capacity & stride must be rejected upfront (never fall back to generic!)
            Fitq20Weight bad_w{};
            bad_w.data = d_buf; bad_w.s_row = reinterpret_cast<const float*>(d_buf + 16384);
            bad_w.rows = 64u; bad_w.cols = 64u; bad_w.code = Code::plain8; bad_w.unit = 1.0f; bad_w.rot_in = 1u; bad_w.rot_out = 1u;
            MatrixView bad_in{d_buf, 128ull, 128ull, 2u, 64u, 16u, Dtype::Bf16};
            MatrixView ok_out{d_buf + 16384, 512ull, 256ull, 2u, 64u, 16u, Dtype::F32};
            CHECK(linear_a16(bad_in, bad_w, ok_out, nullptr, 64u) == DispatchStatus::Invalid,
                  "reject short input.bytes in linear_a16");
            MatrixView ok_in{d_buf, 256ull, 128ull, 2u, 64u, 16u, Dtype::Bf16};
            MatrixView bad_out{d_buf + 16384, 256ull, 256ull, 2u, 64u, 16u, Dtype::F32};
            CHECK(linear_a16(ok_in, bad_w, bad_out, nullptr, 64u) == DispatchStatus::Invalid,
                  "reject short output.bytes in linear_a16");
            CU_CHECK(cudaFree(d_buf));
        }

        CU_CHECK(cudaFree(d_smx)); CU_CHECK(cudaFree(d_smsin)); CU_CHECK(cudaFree(d_smws));
        std::printf("PASS Sm80Chunk128x64 GPU repack + GroupLaunch + RHT-512/4096 + SwiGLU-512 ALL 16 codes (M=1/4/16/48/80/160) max_abs=%.2e\n",
                    sm80_worst_abs);
    }

    std::printf("PASS GPU parity ALL 15 FITQ 2.0 codes (M=1/4/16/48, WK=1/2/4, onesided+twosided+A16+SwiGLU) max_rel=%.2e\n",
                worst_rel);
    return 0;
}

int main(int argc, char** argv) {
    const char* dir = (argc >= 2) ? argv[1] : "/srv/work/workspaces/fitq-v2/vectors_v2/e2e_256x512";
    return run_e2e_parity(dir);
}
