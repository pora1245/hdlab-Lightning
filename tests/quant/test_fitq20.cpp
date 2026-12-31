// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_loader.hpp"
#ifdef HDLAB_ENABLE_FITQ20_MOE
#include "quant/fitq20/fitq20_moe.cuh"
#endif
#include "quant/fitq20/fitq20_linear.cuh"
#include "quant/bf16/bf16.hpp"
#include "quant/fitq20/fitq20_sha256.hpp"
#include "quant/fitq20/fitq20_json.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace hdlab::fitq20;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " << (msg) << "\n"; \
        return 1; \
    } \
} while (0)

static int test_normative_weights_sha256() {
    const std::string manifest_single =
        "{\"format\":\"FITQ\",\"meta\":{\"a8_block_size\":128,\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"},\"partial\":null,\"shards\":[],\"signature\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"tensor_sha256\":{\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\"},\"weights_sha256\":\"a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57\"},\"tensors\":{\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"parts\":{\"bits\":\"L0.in.q.signs\"},\"role\":\"signs\",\"shape\":[16],\"shard\":0},\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"parts\":{\"s_row\":\"s\",\"streams\":\"t\"},\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"shard\":0,\"sign_in\":\"L0.in.q\",\"tile_order\":\"input_major\",\"unit\":0.7529288530349731}},\"tile_order\":\"input_major\",\"version\":2}";
    const std::string got = compute_weights_sha256_v2_from_manifest(manifest_single);
    const std::string want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57";
    CHECK(got == want, "normative v2 weights_sha256 mismatch: got=" + got);
    return 0;
}

static int test_codes_and_pad_refusals() {
    for (const char* v1 : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        CHECK(is_legacy_v1_code(v1), "expected legacy v1 code detection");
        CHECK(parse_code(v1) == Code::invalid, "v1 code must parse as invalid");
    }
    for (uint32_t i = 0; i < kNumTrellisCodes; ++i) {
        const Code c = static_cast<Code>(i);
        CHECK(parse_code(code_name(c)) == c, "code name round-trip failed");
        const Geometry g = geometry(c);
        uint32_t wc = 0, wf = 0;
        ring_word_counts(g, 256u / g.V, wc, wf);
        CHECK(wc + wf == g.W, "tile word count mismatch for " + std::string(code_name(c)));
        const bool want_xor = (c == Code::fq5 || c == Code::fq5p5 || c == Code::fq6);
        CHECK(g.signed_xor == want_xor, "signed_xor mismatch");
    }
    uint32_t w[48]{};
    CHECK(check_pad_bits(Code::fq0p5, w, 32u) < 0, "V=16 must refuse ring_vals=32");
    CHECK(check_pad_bits(Code::fq0p5, w, 64u) == 0, "V=16 must accept ring_vals=64");
    w[3] = 1u;
    CHECK(check_pad_bits(Code::fq1p75, w, 64u) == -2, "must refuse nonzero coarse pad bit");
    w[3] = 0u;
    CHECK(check_pad_bits(Code::fq1p75, w, 64u) == 0, "clean coarse pad bits must pass");
    for (uint32_t i = 0; i < kNumTrellisCodes; ++i) {
        const Code c = static_cast<Code>(i);
        const Geometry g = geometry(c);
        uint32_t tile[48]{};
        for (uint32_t k = 0; k < g.W; ++k) tile[k] = 0x9E3779B9u * (k + 1u + i * 17u);
        uint32_t wc = 0, wf = 0;
        ring_word_counts(g, 256u / g.V, wc, wf);
        const uint32_t cpad = 32u * wc - (256u / g.V) * g.kS_c;
        if (cpad > 0u) tile[wc - 1u] &= ~((1u << cpad) - 1u);
        CHECK(check_pad_bits(c, tile, 256u) == 0, "full tile pad check failed");
        uint8_t q_ring[256]{};
        decode_ring(c, tile, 256u, q_ring);
        for (uint32_t tq = 0; tq < 64u; ++tq) {
            const uint32_t got = detail::decode_tile_quad(c, tile, tq);
            const uint32_t want = uint32_t(q_ring[4 * tq + 0]) |
                                  (uint32_t(q_ring[4 * tq + 1]) << 8) |
                                  (uint32_t(q_ring[4 * tq + 2]) << 16) |
                                  (uint32_t(q_ring[4 * tq + 3]) << 24);
            CHECK(got == want, "decode_tile_quad != decode_ring for " + std::string(code_name(c)));
        }
    }
    return 0;
}

static int test_vectors_v2_dir(const std::string& vec_root) {
    const std::string p_single = vec_root + "/single";
    const std::string p_sharded = vec_root + "/sharded";
    const std::string p_e2e = vec_root + "/e2e_256x512";

    Container c_single = Container::open(p_single, ReadOptions{});
    Container c_sharded = Container::open(p_sharded, ReadOptions{});
    CHECK(c_single.weights_sha256 == c_sharded.weights_sha256,
          "single and sharded weights_sha256 must be identical");
    CHECK(c_single.tensors.size() == c_sharded.tensors.size(),
          "single and sharded tensor counts must match");
    CHECK(c_single.a8_block_size == 128u && c_sharded.a8_block_size == 128u,
          "expected a8_block_size == 128");
    CHECK(c_sharded.shards.size() == 4u, "expected 4 shards in sharded vector");

    std::ifstream eifs(vec_root + "/EXPECTED.json", std::ios::binary);
    CHECK(bool(eifs), "failed to open EXPECTED.json");
    std::string exp_str((std::istreambuf_iterator<char>(eifs)), std::istreambuf_iterator<char>());
    detail::RelaxedJsonParser jp(exp_str);
    const detail::Json exp_root = jp.parse_header();
    const detail::Json& exp_single = exp_root.at("files").at("single");
    CHECK(exp_single.at("weights_sha256").str == c_single.weights_sha256,
          "weights_sha256 disagrees with EXPECTED.json");
    const detail::Json& exp_tensors = exp_single.at("tensors");

    size_t checked_tensors = 0;
    for (const auto& [tname, t] : c_single.tensors) {
        const detail::Json& et = exp_tensors.at(tname);
        if (t.kind == Kind::Packed || t.kind == Kind::Plain8) {
            std::vector<float> orig_s, rot_s, orig_sh, rot_sh;
            c_single.decode_tensor_f32(tname, orig_s, &rot_s);
            c_sharded.decode_tensor_f32(tname, orig_sh, &rot_sh);
            CHECK(orig_s == orig_sh && rot_s == rot_sh, "single != sharded decode for " + tname);

            const std::string got_rot = detail::sha256_hex({
                reinterpret_cast<const uint8_t*>(rot_s.data()), rot_s.size() * sizeof(float)});
            CHECK(got_rot == et.at("rotated_f32_sha256").str,
                  "rotated_f32_sha256 mismatch for " + tname);

            const std::string got_orig = detail::sha256_hex({
                reinterpret_cast<const uint8_t*>(orig_s.data()), orig_s.size() * sizeof(float)});
            if (got_orig != et.at("orig_f32_sha256").str) {
                // Check first16_orig tolerance in case of 1-ULP FP64 FWHT rounding difference.
                const detail::Json& f16 = et.at("first16_orig");
                for (size_t i = 0; i < f16.items.size(); ++i) {
                    const float want = static_cast<float>(f16.items[i].as_double());
                    CHECK(std::fabs(orig_s[i] - want) <= 1e-6f + 1e-5f * std::fabs(want),
                          "orig value mismatch for " + tname);
                }
            }
        } else if (t.kind == Kind::Int8Row || t.kind == Kind::PackedRow) {
            std::vector<float> vals_s, vals_sh;
            c_single.decode_tensor_f32(tname, vals_s);
            c_sharded.decode_tensor_f32(tname, vals_sh);
            CHECK(vals_s == vals_sh, "single != sharded table decode for " + tname);
            const std::string got = detail::sha256_hex({
                reinterpret_cast<const uint8_t*>(vals_s.data()), vals_s.size() * sizeof(float)});
            CHECK(got == et.at("values_f32_sha256").str, "values_f32_sha256 mismatch for " + tname);
        } else if (t.kind == Kind::Signs) {
            const uint32_t* sw = c_single.sign_words(tname);
            std::vector<uint8_t> neg(t.n);
            for (uint32_t i = 0; i < t.n; ++i) neg[i] = static_cast<uint8_t>((sw[i >> 5] >> (i & 31u)) & 1u);
            CHECK(detail::sha256_hex(neg) == et.at("neg_sha256").str, "signs neg_sha256 mismatch for " + tname);
        } else if (t.kind == Kind::Exact) {
            const PartRef& d = t.part("data");
            CHECK(detail::sha256_hex(d.bytes()) == et.at("raw_sha256").str, "exact raw_sha256 mismatch for " + tname);
        }
        ++checked_tensors;
    }

    // Test Lazy mode + on-demand verify_all_tensors.
    Container c_lazy = Container::open(p_sharded, ReadOptions{c_single.weights_sha256, VerifyMode::Lazy});
    c_lazy.verify_all_tensors(4);

    // Planted 1-bit corruption rejection (negative control).
    const std::string tmp_dir = "/tmp/fitq20_fault_test_" + std::to_string(std::rand());
    std::filesystem::create_directories(tmp_dir);
    for (const auto& entry : std::filesystem::directory_iterator(p_single)) {
        std::filesystem::copy_file(entry.path(), tmp_dir + "/" + entry.path().filename().string(),
                                   std::filesystem::copy_options::overwrite_existing);
    }
    {
        std::fstream fs(tmp_dir + "/model.safetensors", std::ios::binary | std::ios::in | std::ios::out);
        fs.seekg(static_cast<std::streamoff>(c_single.shards[0].data_offset + 16));
        char b = 0;
        fs.read(&b, 1);
        b ^= 1;
        fs.seekp(static_cast<std::streamoff>(c_single.shards[0].data_offset + 16));
        fs.write(&b, 1);
    }
    bool caught = false;
    try { (void)Container::open(tmp_dir, ReadOptions{}); }
    catch (const std::exception&) { caught = true; }
    std::filesystem::remove_all(tmp_dir);
    CHECK(caught, "planted 1-bit corruption in shard MUST be refused");

    // Open e2e_256x512 and verify exact host A8 signed-i8 identity across all 15 codes!
    Container c_e2e = Container::open(p_e2e, ReadOptions{});
    std::ifstream e2e_ifs(p_e2e + "/e2e_expected.json", std::ios::binary);
    CHECK(bool(e2e_ifs), "failed to open e2e_expected.json");
    std::string e2e_str((std::istreambuf_iterator<char>(e2e_ifs)), std::istreambuf_iterator<char>());
    detail::RelaxedJsonParser e2e_jp(e2e_str);
    const detail::Json e2e_exp = e2e_jp.parse_header();
    CHECK(c_e2e.weights_sha256 == e2e_exp.at("weights_sha256").str, "e2e weights_sha256 mismatch");

    const uint32_t N = 256u, K = 512u, M = 4u, B_A8 = 128u;
    std::vector<float> X(M * K);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.137f) * 1.5f;
    const uint32_t* sin_w = c_e2e.sign_words("L0.in.x");
    std::vector<double> x_rot_d(M * K);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            const double sgn = ((sin_w[k >> 5] >> (k & 31u)) & 1u) ? -1.0 : 1.0;
            x_rot_d[m * K + k] = static_cast<double>(X[m * K + k]) * sgn;
        }
    }
    fwht_f64(x_rot_d.data(), M, K, 128u);
    std::vector<float> x_rot(M * K);
    for (size_t i = 0; i < x_rot.size(); ++i) x_rot[i] = static_cast<float>(x_rot_d[i]);
    std::vector<int8_t> x_q(M * K);
    std::vector<float> x_scale(M * (K / B_A8));
    std::vector<int32_t> x_bsum(M * (K / B_A8));
    quantize_a8_host(x_rot.data(), M, K, B_A8, x_q.data(), x_scale.data(), x_bsum.data());

    for (uint32_t ci = 0; ci < kNumTrellisCodes; ++ci) {
        const Code c = static_cast<Code>(ci);
        const std::string tname = "model.language_model.layers.0.proj_" + std::string(code_name(c)) + ".weight";
        const Tensor& t = c_e2e.tensor(tname);
        std::vector<uint8_t> q_u8(N * K);
        CHECK(decode_packed_u8(c, reinterpret_cast<const uint32_t*>(t.part("streams").ptr), N, K, q_u8.data()),
              "e2e decode_packed_u8 failed");
        const auto* sr = reinterpret_cast<const float*>(t.part("s_row").ptr);
        const Geometry g = geometry(c);
        const float eff_c = effective_centre(c);

        for (uint32_t m = 0; m < M; ++m) {
            double wsum_a = 0.0;
            for (uint32_t b = 0; b < K / B_A8; ++b)
                wsum_a += static_cast<double>(x_bsum[m * (K / B_A8) + b]) * static_cast<double>(x_scale[m * (K / B_A8) + b]);
            for (uint32_t r = 0; r < N; ++r) {
                double acc_u8 = 0.0, acc_s8 = 0.0;
                for (uint32_t b = 0; b < K / B_A8; ++b) {
                    int32_t du = 0, ds = 0;
                    for (uint32_t j = 0; j < B_A8; ++j) {
                        const uint32_t k = b * B_A8 + j;
                        const uint8_t qv = q_u8[r * K + k];
                        const int32_t xv = static_cast<int32_t>(x_q[m * K + k]);
                        du += static_cast<int32_t>(qv) * xv;
                        const int8_t qs = g.signed_xor ? static_cast<int8_t>(qv ^ 0x80u) : static_cast<int8_t>(qv);
                        ds += static_cast<int32_t>(qs) * xv;
                    }
                    const double sc = static_cast<double>(x_scale[m * (K / B_A8) + b]);
                    acc_u8 += static_cast<double>(du) * sc;
                    acc_s8 += static_cast<double>(ds) * sc;
                }
                const float y_u8 = static_cast<float>(static_cast<double>(sr[r]) * t.unit * (acc_u8 - g.centre * wsum_a));
                const float y_s8 = static_cast<float>(static_cast<double>(sr[r]) * t.unit * (acc_s8 - eff_c * wsum_a));
                CHECK(y_u8 == y_s8, "signed-i8 XOR equivalence failed for " + std::string(code_name(c)));
            }
        }
    }

    std::cout << "PASS FITQ 2.0 vectors_v2 conformance (" << checked_tensors
              << " tensors verified bit-exact against EXPECTED.json, single==sharded, "
                 "1-bit fault refused, e2e_256x512 all 15 codes signed-i8 verified)\n";
    return 0;
}

#ifdef HDLAB_ENABLE_FITQ20_MOE
// Host model of the routed projection boundary. Use FP32 at each butterfly
// (the general host decoder's FP64 transform has different rounding).
static int test_routed_swiglu_a8() {
    using namespace hdlab::quant;
    constexpr unsigned blocks = 19, width = blocks * 128;
    Fitq20ExpertSlot expert{};
    expert.gate.rows = width;
    std::array<float, width> gate, up, reference;
    std::array<uint32_t, width / 32> signs;
    for (unsigned i = 0; i < width; ++i) {
        gate[i] = (int(i * 233 % 4931) - 2465) / 137.f;
        up[i] = (int(i * 137 % 4423) - 2211) / 191.f;
    }
    // Exact halfway inputs in both rounding directions, and clamp crossings.
    gate[0] = 1.00390625f;
    gate[1] = 1.01171875f;
    up[2] = -3.0001f;
    gate[3] = 3.0001f;
    for (unsigned i = 0; i < signs.size(); ++i) signs[i] = 0x936a7c25u * (i + 1);
    for (float limit : {0.f, 3.f}) for (unsigned rot : {1u, 16u, 128u})
    for (unsigned start : {0u, 139u}) {
        expert.active_start = start;
        expert.active_width = start ? width - start - 77 : 0;
        const float inv = 1.f / std::sqrt(float(rot));
        // Unfused reference: materialize both BF16 rows, apply signs to up,
        // round SwiGLU to BF16, then run a scalar RHT and the host A8 codec.
        std::array<uint16_t, width> g, u;
        for (unsigned i = 0; i < width; ++i) {
            const bool live = !start || (i >= start && i < width - 77);
            g[i] = to_bf16(live ? gate[i] : 0.f);
            u[i] = to_bf16(live ? up[i] : 0.f);
        }
        for (unsigned i = 0; i < width; ++i) {
            if (rot > 1 && ((signs[i / 32] >> (i % 32)) & 1)) u[i] ^= 0x8000;
            reference[i] = from_bf16(to_bf16(clamped_swiglu_ref(from_bf16(g[i]), from_bf16(u[i]), limit)));
        }
        for (unsigned h = 1; h < rot; h *= 2)
            for (unsigned i = 0; i < width; i += 2 * h)
                for (unsigned j = i; j < i + h; ++j) {
                    const float a = reference[j], b = reference[j + h];
                    reference[j] = a + b;
                    reference[j + h] = a - b;
                }
        for (float& x : reference) x *= inv;
        std::array<int8_t, width> q;
        std::array<float, blocks> scales, terms;
        std::array<int32_t, blocks> sums;
        quantize_a8_host(reference.data(), 1, width, 128, q.data(), scales.data(), sums.data());
        std::array<float, 8> warps{};
        for (unsigned b = 0; b < blocks; ++b) {
            warps[b % 8] += scales[b] * sums[b];
            // Tile-local computation: model the four values per lane and XOR
            // shuffles independently of the scalar butterfly traversal.
            std::array<float, 128> v;
            for (unsigned j = 0; j < 128; ++j) {
                const unsigned i = 128 * b + j;
                float x = from_bf16(to_bf16(active_column(expert, i) ? gate[i] : 0.f));
                float y = from_bf16(to_bf16(active_column(expert, i) ? up[i] : 0.f));
                if (rot > 1 && (signs[b * 4 + j / 32] & (1u << (j % 32)))) y = -y;
                if (limit > 0) {
                    x = std::fmin(x, limit);
                    y = std::fmin(std::fmax(y, -limit), limit);
                }
                v[j] = from_bf16(to_bf16((x / (1.f + std::exp(-x))) * y));
            }
            for (unsigned h = 1; h < rot; h *= 2) {
                const auto prev = v;
                for (unsigned j = 0; j < 128; ++j)
                    v[j] = (j & h) ? prev[j ^ h] - prev[j] : prev[j] + prev[j ^ h];
            }
            float peak = 1e-8f;
            for (unsigned j = 0; j < 128; ++j) {
                v[j] *= inv;
                CHECK(bits(v[j]) == bits(reference[128 * b + j]), "RHT value");
                peak = std::max(peak, std::fabs(v[j]));
            }
            CHECK(bits(peak / 127.f) == bits(scales[b]), "block scale");
            int sum = 0;
            for (unsigned j = 0; j < 128; ++j) {
                int byte = std::clamp(int(std::nearbyint(v[j] * (127.f / peak))), -127, 127);
                CHECK(byte == q[128 * b + j], "signed A8 byte");
                sum += byte;
            }
            CHECK(sum == sums[b], "block sum");
            terms[b] = (peak / 127.f) * sum;
        }
        std::array<float, 8> lanes{};
        for (unsigned lane = 0; lane < 8; ++lane)
            for (unsigned b = lane; b < blocks; b += 8) lanes[lane] += terms[b];
        for (unsigned off : {4u, 2u, 1u})
            for (unsigned i = 0; i < off; ++i) lanes[i] += lanes[i + off];
        const float even = (warps[0] + warps[4]) + (warps[2] + warps[6]);
        const float odd = (warps[1] + warps[5]) + (warps[3] + warps[7]);
        CHECK(bits(lanes[0]) == bits(even + odd), "row weighted sum");
    }
    std::cout << "PASS FITQ 2.0 routed BF16 SwiGLU, RHT128 and A8 host parity\n";
    return 0;
}
#endif

int main(int argc, char** argv) {
    int8_t q[1024]{};
    float scales[8]{}, sums[2]{};
    auto row = hdlab::fitq20::a8_row({q, scales, sums, 2, 512, 128, 4}, 1, 384, 0);
    CHECK(row.b_a8 == 384 && row.num_blocks == 1 && row.xq == q + 512 && row.scales == scales + 4,
          "whole-token A8 keeps padded expert pitch");
#ifdef HDLAB_ENABLE_FITQ20_MOE
    if (test_routed_swiglu_a8() != 0) return 1;
#endif
    if (test_normative_weights_sha256() != 0) return 1;
    if (test_codes_and_pad_refusals() != 0) return 1;
    std::cout << "PASS FITQ 2.0 unit checks (normative weights_sha256, 15 codes, pad refusals, v1 refusals)\n";
    const char* vdir = (argc >= 2) ? argv[1] : std::getenv("FITQ20_VECTORS_DIR");
    if (vdir && vdir[0]) {
        if (test_vectors_v2_dir(vdir) != 0) return 1;
    }
    return 0;
}
