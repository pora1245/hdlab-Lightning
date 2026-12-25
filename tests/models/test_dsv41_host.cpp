#include "models/deepseek_v41_flash/dsv41_config.hpp"
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include "models/deepseek_v41_flash/dsv41_engram.hpp"
#include "models/deepseek_v41_flash/dsv41_fitq_loader.hpp"
#include "models/deepseek_v41_flash/dsv41_index.hpp"
#include "models/deepseek_v41_flash/dsv41_marlin_repack.hpp"
#include "models/deepseek_v41_flash/dsv41_mxfp4_int8.hpp"
#include "models/deepseek_v41_flash/dsv41_plan.hpp"
#include "dsv41_stage5a_fixture.hpp"
#include <numeric>
#include <random>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::dsv41;

namespace {
void check_positions() {
    struct Segment {
        int start, length;
    };
    auto check = [](std::initializer_list<Segment> segments, bool uniform, std::vector<int> expected) {
        std::vector<int> input(expected.size());
        bool batch = uniform_positions(std::span(segments), input);
        assert(batch == uniform);
        std::vector<int> actual;
        if (batch) {
            for (int r = 0; r < int(input.size()); ++r)
                actual.push_back(row_position(segments.begin()->start, r, batch));
        } else {
            for (auto seg : segments)
                for (int r = 0; r < seg.length; ++r)
                    actual.push_back(row_position(seg.start, r, batch));
        }
        assert(actual == expected);
    };
    // Verify emits every row, including the anchor.
    check({{100, 6}}, false, {100, 101, 102, 103, 104, 105});
    check({{100, 3}, {100, 3}}, false, {100, 101, 102, 100, 101, 102});
    check({{100, 3}, {17, 3}}, false, {100, 101, 102, 17, 18, 19});
    check({{9, 1}, {9, 2}}, false, {9, 9, 10});
    // Target decode.
    check({{100, 1}}, true, {100});
    check({{100, 1}, {100, 1}}, true, {100, 100});
    check({{100, 1}, {17, 1}}, false, {100, 17});
    // Prefill.
    std::vector<int> positions(128);
    std::iota(positions.begin(), positions.end(), 100);
    check({{100, 128}}, false, positions);
}

void check_config_rejection(const std::string& dir) {
    std::string config;
    assert(safetensors::detail::read_file_bytes(dir + "/config.json", config));
    char scratch[] = "dsv41-config-XXXXXX";
    assert(mkdtemp(scratch));
    const std::filesystem::path root(scratch);
    std::ofstream(root / "model.safetensors.index.json") << R"({"weight_map":{"head.weight":"a.safetensors"}})";
    std::ofstream(root / "config.json") << config;
    Config valid(root.string());
    for (std::string key : {"rope_theta", "compress_rope_theta", "factor", "beta_fast", "beta_slow",
                            "original_max_position_embeddings", "swiglu_limit", "rms_norm_eps",
                            "candidate_source_layer_id", "candidate_topk_blocks", "candidate_block_size",
                            "compress_ratios", "routed_scaling_factor", "index_topk", "sliding_window",
                            "hc_eps", "hc_sinkhorn_iters", "dspark_block_size", "dspark_noise_token_id",
                            "dspark_target_layer_ids", "dspark_markov_rank", "dspark_n_routed_experts",
                            "dspark_num_experts_per_tok", "num_nextn_predict_layers"}) {
        auto data = config;
        auto field = data.find('"' + key + '"');
        assert(field != std::string::npos);
        auto pos = data.find_first_of("0123456789", data.find(':', field));
        data[pos] = '9';
        std::ofstream(root / "config.json") << data;
        try {
            Config invalid(root.string());
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(std::string(error.what()).find(key) != std::string::npos);
        }
    }
    std::filesystem::remove_all(root);
    puts("24 mismatched checkpoint fields rejected");
}
void check_embedding(const Config& cfg) {
    auto table = load_embedding(cfg);
    assert(table.size() == 129280 * 5120);
    safetensors::MappedShard shard;
    std::unordered_map<std::string, safetensors::TensorView> tensors;
    std::string error;
    assert(shard.open(cfg.root + "/" + cfg.files.at("embed.weight"), tensors, {}, &error));
    auto raw = tensors.at("embed.weight").data;
    std::array ids{129279, 0, 43135, 43136, 64640, 86272, 128799, 0};
    std::vector<uint16_t> stage(ids.size() * 5120);
    gather_embedding(table, ids, stage.data());
    for (size_t i = 0; i < ids.size(); ++i)
        assert(!std::memcmp(stage.data() + i * 5120, raw + ids[i] * 10240, 10240));
}
void check_hashes(const std::string& dir) {
    std::string json;
    assert(safetensors::detail::read_file_bytes(dir + "/engram_hash_golden.json", json));
    checkpoint::Cursor cursor(json);
    std::vector<int> tokens(32);
    std::vector<uint8_t> mask(32, 1);
    std::vector<HashRow> golden[2];
    auto read = [&](auto&& self, auto& values) -> void {
        assert(cursor.eat('['));
        bool first = true;
        for (auto& value : values) {
            assert(first || cursor.eat(','));
            first = false;
            if constexpr (requires { value.begin(); })
                self(self, value);
            else {
                uint64_t n;
                assert(cursor.parse_uint64(n) && n <= UINT32_MAX);
                value = n;
            }
        }
        assert(cursor.eat(']'));
    };
    checkpoint::object(cursor, [&](const std::string& key) {
        if (key == "token_ids")
            read(read, tokens);
        else if (key == "mask_false_range") {
            std::array<unsigned, 2> bounds;
            read(read, bounds);
            assert(bounds[0] <= bounds[1] && bounds[1] <= mask.size());
            std::fill(mask.begin() + bounds[0], mask.begin() + bounds[1], 0);
        } else if (key == "hashes_plain" || key == "hashes_masked") {
            auto& rows = golden[key == "hashes_masked"];
            rows.resize(tokens.size());
            read(read, rows);
        } else
            assert(cursor.skip_value());
    });
    HashTables hashes(dir);
    for (int i = 0; i < 2; ++i)
        for (size_t start = 0; start <= tokens.size(); ++start) {
            auto actual =
                hashes.suffix(tokens, start, i ? std::span<const uint8_t>(mask) : std::span<const uint8_t>{});
            assert(golden[i].size() == tokens.size());
            assert(std::equal(actual.begin(), actual.end(), golden[i].begin() + start, golden[i].end()));
        }
    puts("Engram SHA-256, 3072/3072 exact hashes and all suffixes passed");
}

void partitions() {
    std::array sym{108, 108, 108};
    for (auto mode : {"auto", "", "0"})
        assert(!PartitionPlan::select(sym, mode).is_asymmetric);
    assert(!PartitionPlan::select({128, 110, 108}, "0").is_asymmetric);
    assert(!PartitionPlan::select({115, 110, 108}, nullptr).is_asymmetric);
    assert(PartitionPlan::select({116, 110, 108}, nullptr).is_asymmetric);
    auto forced = PartitionPlan::select(sym, "1");
    assert(forced.is_asymmetric && forced.head[0].rows == 47744 && forced.head[1].rows == 41088);
    auto rejects = [](auto f) {
        try {
            f();
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    };
    rejects([&] { PartitionPlan::select(sym, "yes"); });
    constexpr std::array buckets{ProfEmbed, ProfMhc, ProfQkv, ProfCompIndex, ProfMla, ProfWo, ProfAttnSp,
                                 ProfRouter, ProfFitq, ProfMxfp4, ProfShared, ProfAllReduce, ProfEngram,
                                 ProfHead, ProfIngest, ProfHostGap};
    static_assert(buckets.size() == std::tuple_size_v<decltype(Output::profile_ms)>);
    static_assert(std::tuple_size_v<decltype(Output::milliseconds)> == 7);
    Output empty;
    assert(empty.wall_ms == 0);
    for (int i = 0; i < 16; ++i)
        assert(buckets[i] == i && empty.profile_ms[i] == 0);
    for (auto plan : {PartitionPlan::uniform(), forced})
        for (auto sh : plan.shared)
            for (int m = 1; m <= 3072; ++m) {
                assert(sh.rows <= max_shared_rows && m * sh.rows <= m * shared_x_offset);
                assert(m * shared_x_offset + m * 5120 <= m * slice_width);
            }
    auto defaults = Int8Options::parse(nullptr, nullptr);
    assert(!defaults.enabled && defaults.min_m == 225);
    assert(Int8Options::parse("1", nullptr).enabled);
    assert(!Int8Options::parse("0", "512").enabled && Int8Options::parse("1", "16").min_m == 16);
    for (auto value : {"2", "on", "01"})
        rejects([&] { Int8Options::parse(value, nullptr); });
    for (auto value : {"15", "513", "225x", " 16", "-20", "999999999999"})
        rejects([&] { Int8Options::parse(nullptr, value); });
    assert(!Int8Options::parse("", "").enabled && Int8Options::parse("", "").min_m == 225);
    for (const char* value : std::array<const char*, 3>{nullptr, "", "1"}) {
        auto opts = ExecutionOptions::parse(value, value, value, value, "", value);
        assert(opts.overlap_shared);
        assert(opts.host_embed && opts.fused_path && opts.cuda_graph && opts.attn_sp && opts.attn_sp_min_m == 128);
    }
    auto off = ExecutionOptions::parse("0", "0", "0", "0", "32", "0");
    assert(!off.overlap_shared);
    assert(!off.host_embed && !off.fused_path && !off.cuda_graph && !off.attn_sp && off.attn_sp_min_m == 32);
    auto automatic = ExecutionOptions::parse("", "", "", "auto", "2048");
    assert(automatic.attn_sp && automatic.attn_sp_min_m == 2048);
    for (auto bad : {"on", "01", "2"}) {
        rejects([&] { ExecutionOptions::parse("", "", "", "", "", bad); });
        rejects([&] { ExecutionOptions::parse("", "", "", "", "", "", "", "", bad, ""); });
        rejects([&] { ExecutionOptions::parse("", "", "", "", "", "", "", "", "", bad); });
        rejects([&] { ExecutionOptions::parse(bad, "", "", "", ""); });
        rejects([&] { ExecutionOptions::parse("", bad, "", "", ""); });
        rejects([&] { ExecutionOptions::parse("", "", bad, "", ""); });
        rejects([&] { ExecutionOptions::parse("", "", "", bad, ""); });
    }
    for (auto bad : {"31", "2049", "32x", " 32", "999999999999"})
        rejects([&] { ExecutionOptions::parse("", "", "", "", bad); });
    test::check_attention_options();
    auto even = AttnSplitPlan::compute(512, sym);
    assert(even[0].rows == 171 && even[1].rows == 171 && even[2].rows == 170);
    for (auto sms : {std::array{128, 110, 108}, std::array{110, 128, 108}, std::array{108, 110, 128}}) {
        for (int m = 1; m <= 3072; ++m) {
            auto split = AttnSplitPlan::compute(m, sms);
            int end = 0;
            for (int r = 0; r < 3; ++r) {
                auto [offset, rows] = split[r];
                assert(offset == end && std::abs(rows - double(m) * sms[r] / 346) <= 1);
                if (m == 512)
                    assert(rows == (sms[r] == 128 ? 190 : sms[r] == 110 ? 163 : 159));
                end += rows;
            }
            assert(end == m);
        }
        auto plan = PartitionPlan::select(sms, "auto");
        assert(plan.is_asymmetric);
        auto check = [&](auto parts, int alignment, int sum, std::array<int, 3> counts) {
            int off = 0;
            for (int i = 0; i < 3; ++i) {
                auto part = parts[i];
                assert(part.offset == off && !(part.rows % alignment));
                assert(part.rows == counts[sms[i] == 128 ? 0 : sms[i] == 110 ? 1 : 2]);
                off += part.rows;
            }
            assert(off == sum);
        };
        check(plan.embed, 128, 129280, {0, 64640, 64640});
        check(plan.head, 128, 129280, {47744, 41088, 40448});
        check(plan.shared, 64, 2304, {896, 704, 704});
        check(plan.dspark_ep, 1, 128, {47, 41, 40});
    }
    using Type = safetensors::Dtype;
    std::mt19937 rng(31);
    for (int matrix : {1, 3, 2}) {
        bool columns = matrix == 2;
        int n = columns ? 5120 : 2304, k = columns ? 2304 : 5120;
        std::vector<uint8_t> w(n * k), s(n * k / 1024);
        for (auto* v : {&w, &s})
            for (auto& x : *v)
                x = rng();
        for (auto part : forced.shared) {
            Projection p{{"w", Type::E4M3, {n, k}, w.data(), w.size()},
                         {"s", Type::E8M0, {n / 32, k / 32}, s.data(), s.size()}};
            std::array<std::vector<uint8_t>, 2> buf;
            slice_mxfp8(p, {part, columns}, buf);
            auto check = [&](const auto& tensor, const auto& src, int d) {
                int rows = (columns ? n : part.rows) / d, width = (columns ? part.rows : k) / d;
                assert(tensor.shape[0] == rows && tensor.shape[1] == width &&
                       tensor.nbytes == size_t(rows * width));
                for (int r = 0; r < rows; r++) {
                    auto index =
                        (r + (columns ? 0 : part.offset / d)) * (k / d) + (columns ? part.offset / d : 0);
                    assert(!std::memcmp(src.data() + index, tensor.data + r * width, width));
                }
            };
            check(p.weight, w, 1);
            check(p.scale, s, 32);
        }
    }
}

float decode_e2m1(int q) {
    int exponent = (q >> 1) & 3;
    float value = exponent ? std::ldexp(1.f + .5f * (q & 1), exponent - 1) : .5f * (q & 1);
    return q & 8 ? -value : value;
}
unsigned perm(unsigned a, unsigned b, unsigned sel) {
    uint64_t bits = a | (uint64_t(b) << 32);
    unsigned result = 0;
    for (int i = 0; i < 4; ++i)
        result |= unsigned((bits >> (8 * ((sel >> (4 * i)) & 7))) & 255) << (8 * i);
    return result;
}
unsigned unpack(unsigned sel) {
    unsigned mask = perm(0xff00, 0, (sel >> 3) & 0x1111);
    return (mask & perm(q8::lut_neg_lo, q8::lut_neg_hi, sel)) |
           (~mask & perm(q8::lut_pos_lo, q8::lut_pos_hi, sel));
}
// Emulate both shuffle sources, including the second 16-column Marlin tile.
unsigned packed_word(const Marlin& p, int n, int k) {
    int t = k % 16 / 4, h = n % 64 / 8;
    auto pairs = [&](int src) {
        size_t offset = (k / 16 * p.n * 8 + n / 64 * 512) + (n % 8 * 4 + src) * 16 + h / 2 * 4;
        unsigned word;
        std::memcpy(&word, p.weights.data() + offset, 4);
        return perm(unpack(word), unpack(word >> 16), q8::pair_selector(h % 2));
    };
    auto a = q8::source(t);
    return perm(pairs(a), pairs(a + 1), q8::selector(t));
}
uint8_t packed_scale(const Marlin& p, int n, int b) {
    return p.scales[b * p.n + n / 64 * 64 + (n % 8 / 2) * 16 + (n % 2) * 8 + q8::scale_index(n / 8 % 8)];
}
float quantize32(const float* x, int8_t* q) {
    float peak = 0;
    for (int j = 0; j < 32; ++j) {
        if (!std::isfinite(x[j]))
            return NAN;
        peak = std::max(peak, std::abs(x[j]));
    }
    for (int j = 0; j < 32; ++j)
        q[j] = peak ? std::nearbyint(x[j] / peak * 127) : 0;
    return peak / 254;
}
float swiglu(float g, float u) {
    g = std::min(g, 10.f);
    return g / (1 + std::exp(-g)) * std::clamp(u, -10.f, 10.f);
}
using Vec = std::vector<float>;
enum class Mode { Exact, Int8, Fp8 };
Vec gemv(const Projection& p, Vec x, Mode mode) {
    int n = p.weight.shape[0], k = x.size();
    assert(p.weight.shape[1] == k / 2);
    Vec y(n), scales(k / 32);
    std::vector<int8_t> q(k);
    Marlin pack;
    if (mode == Mode::Int8)
        pack = repack({&p, 1});
    for (int b = 0; b < k / 32; ++b) {
        auto start = x.data() + 32 * b;
        scales[b] = quantize32(start, q.data() + 32 * b);
        if (mode == Mode::Fp8 && scales[b] > 0) {
            float scale = std::exp2(std::ceil(std::log2(scales[b] * 254 / 448)));
            for (int j = 0; j < 32; j++) {
                float v = start[j] / scale;
                float step = std::ldexp(1.f, std::max(-6, std::ilogb(std::abs(v))) - 3);
                start[j] = std::nearbyint(v / step) * step * scale;
            }
        }
    }
    for (int i = 0; i < n; i++)
        for (int b = 0; b < k / 32; b++) {
            if (mode == Mode::Int8) {
                int dot = 0;
                for (int j = b * 32; j < b * 32 + 32; j += 4) {
                    auto word = packed_word(pack, i, j);
                    for (int t = 0; t < 4; t++)
                        dot += q[j + t] * int8_t(word >> (8 * t));
                }
                y[i] = std::fma(dot * q8::scale(packed_scale(pack, i, b)), scales[b], y[i]);
            } else {
                float scale = std::ldexp(1.f, int(p.scale.data[i * (k / 32) + b]) - 127);
                for (int j = b * 32; j < b * 32 + 32; j++) {
                    int raw = p.weight.data[i * k / 2 + j / 2];
                    y[i] += x[j] * decode_e2m1((raw >> (4 * (j % 2))) & 15) * scale;
                }
            }
        }
    return y;
}
void oracle(const Projection& gate, const Projection& up, const Projection& down, const char* name) {
    std::mt19937 rng(42);
    Vec x(gate.weight.shape[1] * 2);
    for (auto& v : x)
        v = float(int(rng() % 255) - 127) / 16;
    // Exercise free-running quantization and a block with known Q8 range
    // that drives the SwiGLU clamp. Measure each and the concatenated output.
    auto dense = x;
    auto run = [&](Mode mode) {
        auto g = gemv(gate, x, mode), u = gemv(up, x, mode);
        for (size_t i = 0; i < g.size(); i++)
            g[i] = swiglu(g[i], u[i]);
        return gemv(down, g, mode);
    };
    double sum_error = 0, sum_norm = 0;
    for (bool clamped : {false, true}) {
        if (clamped) {
            for (size_t j = 0; j < x.size(); ++j)
                x[j] = j % 32 ? dense[j] * 4 : 127.f / 4;
        }
        auto reference = run(Mode::Exact);
        auto error = [&](Mode mode) {
            auto y = run(mode);
            double diff = 0, norm = 0;
            for (size_t i = 0; i < y.size(); ++i) {
                double d = y[i] - reference[i];
                diff += d * d;
                norm += reference[i] * reference[i];
            }
            if (mode == Mode::Int8) {
                sum_error += diff;
                sum_norm += norm;
            }
            return std::sqrt(diff / norm);
        };
        double q = error(Mode::Int8), fp = error(Mode::Fp8);
        printf("%s %s rel_l2 INT8 %.8g E4M3 %.8g\n", name, clamped ? "clamp" : "dense", q, fp);
        assert(q < fp);
        assert(q < (clamped ? 0.005 : 0.010));
    }
    double total = std::sqrt(sum_error / sum_norm);
    printf("%s combined rel_l2 %.8g\n", name, total);
    assert(total < 5e-3);
}
void int8_test(const char* root) {
    static_assert(dsv41_mxfp4_int8_workspace_bytes(512, 6, 5120, 2304) <= 105 * 1024 * 1024 / 10);
    for (int q = 0; q < 16; ++q) {
        assert(q8::fp4x2(q) == 2 * decode_e2m1(q));
        assert(int8_t(unpack(q)) == q8::fp4x2(q));
    }
    for (int e : {0, 1, 254})
        assert(q8::scale(e) == std::ldexp(1.f, e - 127));
    assert(std::isnan(q8::scale(255)));
    float x[32]{};
    int8_t q[32]{};
    assert(quantize32(x, q) == 0);
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        x[31] = bad;
        assert(std::isnan(quantize32(x, q)));
    }
    assert(swiglu(11, 11) == swiglu(10, 10) && swiglu(-11, -12) == swiglu(-11, -10));
    assert(std::isnan(swiglu(NAN, 1)) && std::isnan(swiglu(1, NAN)));
    for (int bm : {16, 32})
        for (int pairs : {0, 1, 17, 31, 33}) {
            int live = 0;
            int padded = ((pairs + bm - 1) / bm) * bm;
            for (int block = 0; block < 4; ++block)
                if (q8::live_block(block, bm, padded))
                    for (int i = 0; i < bm; ++i)
                        live += q8::valid(block * bm + i, pairs);
            assert(live == pairs && !q8::valid(-1, 1));
        }
    using Type = safetensors::Dtype;
    std::mt19937 rng(12);
    std::vector<uint8_t> weights(64 * 32), scales(128);
    Projection a{{"w", Type::I8, {64, 64 / 2}, weights.data(), weights.size()},
                 {"s", Type::E8M0, {64, 2}, scales.data(), scales.size()}};
    // Give each coordinate a unique four-digit base-15 signature. Avoid
    // the negative-zero alias, then exercise all 16 codes in random tiles.
    std::vector<int> tags(64 * 64);
    std::iota(tags.begin(), tags.end(), 0);
    std::mt19937 shuffle(25);
    std::shuffle(tags.begin(), tags.end(), shuffle);
    for (int pass = 0; pass < 7; pass++) {
        if (pass < 4) {
            std::fill(weights.begin(), weights.end(), 0);
            for (size_t j = 0; j < tags.size(); ++j) {
                int digit = tags[j] % 15;
                tags[j] /= 15;
                weights[j / 2] |= (digit + (digit >= 8)) << (4 * (j % 2));
            }
        } else {
            for (auto& v : weights)
                v = rng();
        }
        std::iota(scales.begin(), scales.end(), pass * 32);
        auto pack = repack({&a, 1});
        for (int n = 0; n < 64; n++)
            for (int k = 0; k < 64; k++) {
                int raw = weights[n * 32 + k / 2] >> (4 * (k % 2));
                assert(int8_t(packed_word(pack, n, k) >> (8 * (k % 4))) == 2 * decode_e2m1(raw & 15));
                assert(packed_scale(pack, n, k / 32) == scales[n * 2 + k / 32]);
            }
    }
    for (auto& v : scales)
        v = 122 + rng() % 3;
    auto other = weights;
    for (auto& v : other)
        v = rng();
    auto b = a;
    b.weight.data = other.data();
    oracle(a, b, a, "synthetic");
    test::Expert real{Config(root)};
    oracle(real.gate, real.up, real.down, "layer 9 expert 0");
}

void corrupt_marlin() {
    using Type = safetensors::Dtype;
    std::array<uint8_t, 2048> data{};
    Projection valid{{"w", Type::E4M3, {64, 32}, data.data(), 2048},
                     {"s", Type::E8M0, {2, 1}, data.data(), 2}};
    assert(repack({&valid, 1}).weights.size() == 2048);
    auto reject = [&](auto change) {
        auto p = valid;
        change(p);
        try {
            repack({&p, 1});
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    };
    reject([](auto& p) { --p.weight.nbytes; });
    reject([](auto& p) { p.weight.data = nullptr; });
    reject([](auto& p) { p.weight.shape[0] = -64; });
    reject([](auto& p) { p.weight.shape[1] = INT64_MAX; });
    reject([](auto& p) { p.scale.shape.clear(); });
    reject([](auto& p) { p.scale.dtype = Type::I8; });
    reject([](auto& p) { p.scale.nbytes = 1; });
}

void corrupt_fitq() {
    char path[] = "bad-fitq-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    for (int test = 0; test < 8; ++test) {
        std::string json = "{";
        std::vector<uint8_t> payload;
        auto add = [&](std::string key, std::string type, std::string dims, size_t bytes, uint16_t bits) {
            size_t offset = payload.size();
            if (offset) json += ",";
            json += "\"layers.0.ffn.experts.0." + key + "\":{\"dtype\":\"" + type + "\",\"shape\":[" + dims +
                    "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) +
                    "]}";
            payload.resize(offset + bytes);
            if (bits)
                for (size_t i = offset; i < payload.size(); i += 2)
                    std::memcpy(payload.data() + i, &bits, 2);
        };
        if (test != 0) add("w1.trellis", "I16", "320,144,40", 320 * 144 * 80, 0);
        add("w1.a4nx", "I32", "", 4, 0);
        uint32_t magic = test == 1 ? 0 : 0x46495451;
        std::memcpy(payload.data() + payload.size() - 4, &magic, 4);
        add("w1.suh", "F16", "5120", 10240, test == 2 ? 0 : 0x3c00);
        add("w1.svh", "F16", "2304", 4608, test == 3 ? 0 : test == 4 ? 0x7e00 : 0x3c00);
        add("w3.a4nx", "I32", "", 4, 0);
        std::memcpy(payload.data() + payload.size() - 4, &magic, 4);
        add("w3.suh", "F16", "5120", 10240, test == 5 ? 0xbc00 : 0x3c00);
        add("w3.svh", "F16", "2304", 4608, 0x3c00);
        add("w3.trellis", "I16", "320,144,48", 320 * 144 * 96, 0);
        json += "}";
        while (json.size() % 8)
            json += " ";
        uint64_t size = json.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<char*>(&size), 8)
            .write(json.data(), size)
            .write(reinterpret_cast<char*>(payload.data()), payload.size() - (test == 7));
        f.close();
        const char* errors[]{"missing tensor layers.0.ffn.experts.0.w1.trellis",
                             "bad FITQ magic",
                             "non-unit suh",
                             "invalid svh",
                             "invalid svh",
                             "gate/up signs differ",
                             "bad tensor layers.0.ffn.experts.0.w3.trellis",
                             ""};
        try {
            load_fitq(".", 0, 0, [](unsigned, const auto&) { std::abort(); }, 10, path);
            assert(false);
        } catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find(errors[test]) != std::string::npos);
        }
    }
    assert(!unlink(path));
}
} // namespace
int main(int argc, char** argv) {
    check_positions();
    partitions();
    auto root = argc > 2 ? argv[2] : test::model;
    if (argc > 2 || std::filesystem::exists(std::filesystem::path(root) / "config.json")) {
        check_config_rejection(root);
        check_embedding(Config(root));
        int8_test(root);
    }
    corrupt_marlin();
    corrupt_fitq();
    puts("8 corrupt FITQ shards and 7 invalid Marlin projections rejected");
    if (argc > 1) check_hashes(argv[1]);
    if (argc > 2) {
        Config cfg(argv[2]);
        assert(cfg.engram[1] && cfg.engram[14] && shard(2).offset + shard(2).rows == 129280);
        puts("40-layer checkpoint configuration and index passed");
    }
}
