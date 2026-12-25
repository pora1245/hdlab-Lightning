#include "models/qwen38_fn/qwen38_lora.cuh"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>

namespace fs = std::filesystem;
using namespace hdlab::qwen38::lora;
using hdlab::quant::from_bf16;
using hdlab::quant::to_bf16;
void gpu(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T *p{};
    explicit Buffer(size_t n) { gpu(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};
unsigned layer(unsigned m) { return m <= Output ? 3 : 0; }
struct Fixture {
    unsigned rank;
    std::vector<uint16_t> data[Count][2];
    Fixture(fs::path dir, unsigned r, unsigned q_out = 6144) : rank(r) {
        check(fs::create_directory(dir));
        std::ofstream(dir / "adapter_config.json") << "{\"r\":" << r << ",\"lora_alpha\":24.0}";
        std::mt19937 rng(r);
        std::string header = "{";
        size_t offset = 0;
        for (unsigned m = q_out ? Query : Key; m < Count; ++m)
            for (unsigned part = 0; part < 2; ++part) {
                auto shape = shapes[m];
                if (m == Query)
                    shape.out = q_out;
                unsigned rows = part ? shape.out : r, cols = part ? r : shape.in;
                auto &w = data[m][part];
                w.resize(rows * cols);
                for (auto &v : w)
                    v = to_bf16(m <= Value ? (int(rng() % 15) - 7) / 128.f
                                           : (int(rng() % 201) - 100) * 0.0005f);
                size_t end = offset + w.size() * 2;
                if (offset)
                    header += ",";
                header += "\"base_model.model.model.language_model.layers." + std::to_string(layer(m)) + "." +
                          shape.name + ".lora_" + (part ? "B" : "A") + (r == 16 ? ".default" : "") +
                          ".weight\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(rows) + "," +
                          std::to_string(cols) + "],\"data_offsets\":[" + std::to_string(offset) + "," +
                          std::to_string(end) + "]}";
                offset = end;
            }
        header += "}";
        while (header.size() % 8)
            header += " ";
        uint64_t len = header.size();
        std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
        f.write(reinterpret_cast<char *>(&len), 8);
        f << header;
        for (auto &pair : data)
            for (auto &w : pair)
                f.write(reinterpret_cast<char *>(w.data()), w.size() * 2);
        check(f.good());
    }
};
constexpr unsigned max_rows = 17, large_rows = 1637;
constexpr uint16_t mixed_slots[max_rows] = {0, 1, 2, 5, 0, 1, 2, 4, 0, 1, 2, 1, 0, 2, 2, 1, 3};
constexpr float mixed_scales[max_rows] = {1, .7f, 1.2f, 1, 0, 1, 0, .5f, 0, 1, 1, 1, 0, 1, 1, 1, .8f};

enum class Batch { Original, Uniform, Sparse, Mixed, Inactive, Base };

void parity(unsigned n, Module m, const Fixture *fixtures, Rows rows, cudaStream_t st,
            bool full_qg_grid = true, Batch batch = Batch::Original, unsigned adapter = 1) {
    auto shape = shapes[m];
    unsigned width = shape.out * (m == Query ? 2 : 1);
    std::vector<float> x(n * shape.in), base(n * width);
    std::mt19937 rng(42);
    for (auto *v : {&x, &base})
        for (auto &f : *v)
            f = (int(rng() % 201) - 100) * .01f;
    // Non-BF16 dyadic inputs expose both rounding stages. With the Key weights
    // even the sum of absolute products fits in 24 significant bits for A.
    if (batch != Batch::Original && m == Key)
        for (auto &v : x)
            v = (int(rng() % 1023) - 511) / 512.f;
    // Small dyadic Q/K/V weights and inputs keep both reductions exact in FP32.
    if (m == Query) {
        for (unsigned row = 0; row < n; ++row)
            std::fill_n(x.data() + row * shape.in, shape.in, (row % 2 ? -1.f : 1.f) / 8);
        base.resize(base.size() + n * (shapes[Key].out + shapes[Value].out));
        std::fill(base.begin(), base.end(), 1.f);
    }
    Buffer<float> dx(x.size()), dy(base.size());
    gpu(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    std::vector<uint16_t> slots(n);
    std::vector<float> scales(n);
    for (unsigned row = 0; row < n; ++row) {
        slots[row] = mixed_slots[row % max_rows];
        scales[row] = mixed_scales[row % max_rows];
        if (batch != Batch::Original) {
            slots[row] = adapter;
            scales[row] = row % 2 ? -.5f : .75f;
            if (batch == Batch::Sparse || batch == Batch::Mixed) {
                if (row % 5 == 1)
                    slots[row] = 0;
                if (row % 7 == 3)
                    scales[row] = 0;
                if (batch == Batch::Mixed && row % 3 == 2)
                    slots[row] = 2;
            } else if (batch == Batch::Base) {
                slots[row] = 0;
                scales[row] = 0.f;
            } else if (batch == Batch::Inactive) {
                slots[row] = row % 2;
                scales[row] = row % 2 ? 0.f : 1.f;
            }
        }
        if (!full_qg_grid && slots[row] == 1)
            slots[row] = 5; // Only legacy or absent Q weights in the narrow grid.
    }
    if (m == Query)
        for (auto &scale : scales)
            scale = scale ? 1.f : 0.f;
    auto launch = [&] {
        if (m == Query) {
            auto k = dy.p + n * width;
            check(apply_group(st, rows, n, layer(m), ~0u, dx.p,
                              {{Query, dy.p}, {Key, k}, {Value, k + n * shapes[Key].out}}, full_qg_grid));
        } else
            check(apply(st, rows, n, layer(m), m, dx.p, dy.p));
    };
    auto run = [&](cudaGraphExec_t exec) {
        gpu(cudaMemcpyAsync(rows.slots, slots.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
        gpu(cudaMemcpyAsync(rows.scales, scales.data(), n * sizeof(float), cudaMemcpyHostToDevice, st));
        gpu(cudaMemcpyAsync(dy.p, base.data(), base.size() * 4, cudaMemcpyHostToDevice, st));
        if (exec)
            gpu(cudaGraphLaunch(exec, st));
        else
            launch();
        auto result = base;
        gpu(cudaMemcpyAsync(result.data(), dy.p, result.size() * 4, cudaMemcpyDeviceToHost, st));
        gpu(cudaStreamSynchronize(st));
        return result;
    };
    auto verify = [&](const std::vector<float> &y, Module proj, unsigned offset) {
        unsigned pitch = proj == Query ? width : shapes[proj].out;
        std::vector<float> actual_tmp;
        if (batch != Batch::Original && m == Key) {
            actual_tmp.resize(n * rows.pitch);
            gpu(cudaMemcpy(actual_tmp.data(), rows.tmp, actual_tmp.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        float max_error = 0, max_delta = 0;
        for (unsigned row = 0; row < n; ++row) {
            unsigned start = offset + row * pitch;
            auto slot = slots[row];
            if (!slot || !scales[row] || fixtures[slot - 1].data[proj][1].empty()) {
                check(!memcmp(&y[start], &base[start], pitch * 4));
                continue;
            }
            auto &f = fixtures[slot - 1];
            auto &w = f.data[proj];
            unsigned out = w[1].size() / f.rank;
            bool tc = n >= 16;
            unsigned first = row / 16 * 16;
            for (unsigned t = first; t < first + 16 && t < n; ++t)
                if (slots[t] && scales[t] && slots[t] != slot)
                    tc = false;
            std::vector<float> tmp(f.rank), fp32(f.rank);
            for (unsigned r = 0; r < f.rank; ++r) {
                bool tc_a = tc && n >= 64 && r < f.rank / 8 * 8;
                for (unsigned j = 0; j < shape.in; ++j) {
                    float weight = from_bf16(w[0][r * shape.in + j]);
                    float v = x[row * shape.in + j];
                    fp32[r] += weight * v;
                    tmp[r] += weight * (tc_a ? from_bf16(to_bf16(v)) : v);
                }
                if (!actual_tmp.empty())
                    check(actual_tmp[row * rows.pitch + r] == tmp[r], "LoRA A mismatch");
                if (tc)
                    tmp[r] = from_bf16(to_bf16(tmp[r]));
            }
            double xx = 0, xy = 0, yy = 0;
            for (unsigned j = 0; j < out; ++j) {
                unsigned k = start + (out == pitch ? j : (j / 256) * 512 + j % 256);
                float sum = 0, raw = 0;
                for (unsigned r = 0; r < f.rank; ++r) {
                    float weight = from_bf16(w[1][j * f.rank + r]);
                    sum += weight * tmp[r];
                    raw += weight * fp32[r];
                }
                float delta = scales[row] * (24.f / f.rank) * raw;
                max_delta = std::max(max_delta, std::abs(delta));
                max_error = std::max(max_error, std::abs(y[k] - (base[k] + delta)));
                float ref = base[k] + scales[row] * (24.f / f.rank) * sum;
                if (m == Query || (batch == Batch::Mixed && !tc))
                    check(!memcmp(&ref, &y[k], 4), "exact Q/K/V mismatch");
                else if (batch != Batch::Original)
                    check(std::abs(ref - y[k]) <= 2e-6f * (1.f + std::abs(ref)), "LoRA B mismatch");
                else
                    check(std::abs(ref - y[k]) < 1e-2);
                xx += ref * ref;
                xy += ref * y[k];
                yy += y[k] * y[k];
                if (out != pitch)
                    check(!memcmp(&base[k + 256], &y[k + 256], 4));
            }
            check(xy / std::sqrt(xx * yy) > .9999);
        }
        if (batch != Batch::Original)
            check(max_error <= .02f * max_delta + 2e-6f, "LoRA FP32 reference mismatch");
    };
    auto verify_group = [&](const std::vector<float> &y) {
        verify(y, m, 0);
        if (m == Query) {
            verify(y, Key, n * width);
            verify(y, Value, n * (width + shapes[Key].out));
        }
    };
    verify_group(run(nullptr));
    if (n > max_rows || batch != Batch::Original)
        return;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    gpu(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch();
    gpu(cudaStreamEndCapture(st, &graph));
    gpu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    scales[0] = 1;
    for (auto id : {0, full_qg_grid ? 1 : 5, 2, 0, 3, 5, 0}) {
        slots[0] = id;
        auto eager = run(nullptr);
        auto replay = run(exec);
        if (m == Query)
            verify_group(replay);
        check(!memcmp(eager.data(), replay.data(), base.size() * 4));
        check((memcmp(base.data(), replay.data(), width * 4) == 0) == (id == 0));
    }
    gpu(cudaGraphExecDestroy(exec));
    gpu(cudaGraphDestroy(graph));
}
template <class F> void rejects(const char *message, F fn) {
    try {
        fn();
    } catch (const std::runtime_error &e) {
        check(std::string_view(e.what()).find(message) != std::string_view::npos, e.what());
        return;
    }
    throw std::runtime_error(std::string("expected rejection: ") + message);
}

// A single rank-four pair makes it easy to vary the wire dtype and payload.
template <class T>
void write_pair(fs::path dir, std::string dtype, T value, bool paired = true, unsigned index = 0) {
    const auto prefix = "\"layers." + std::to_string(index) + ".linear_attn.in_proj_a.lora_";
    const auto field = ".weight\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
    size_t count = 4 * shapes[A].in;
    auto split = std::to_string(count * sizeof(T));
    auto header = "{" + prefix + "A" + field + "4,2560],\"data_offsets\":[0," + split + "]}";
    if (paired) {
        count += shapes[A].out * 4;
        header += "," + prefix + "B" + field + "48,4],\"data_offsets\":[" + split + "," +
                  std::to_string(count * sizeof(T)) + "]}";
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    uint64_t len = header.size();
    std::vector<T> data(count, value);
    std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<char *>(&len), 8);
    f << header;
    f.write(reinterpret_cast<char *>(data.data()), count * sizeof(T));
    check(f.good());
}
void metadata_tests(const fs::path &dir) {
    check(fs::create_directory(dir));
    for (unsigned out : {4096u, 8192u}) {
        auto bad = dir / std::to_string(out);
        Fixture(bad, 4, out);
        rejects("shape or rank mismatch", [&] { inspect("bad=" + bad.string()); });
    }
    auto path = (dir / "adapter_config.json").string();
    auto spec = "test=" + dir.string();
    auto invalid = [&](const char *field, const char *message) {
        std::ofstream(path) << R"({"r":4,"lora_alpha":12,)" << field << "}";
        rejects(message, [&] { config(path); });
    };
    invalid(R"("use_dora":true)", "use_dora=true is unsupported");
    invalid(R"("alpha_pattern":{"q":1})", "alpha_pattern must be empty");
    invalid(R"("rank_pattern":{"q":2})", "rank_pattern must be empty");
    invalid(R"("use_rslora":1)", "must be booleans");
    invalid(R"("use_rslora":true,"use_rslora":false)", "duplicate LoRA config key");
    std::ofstream(path) << R"({"r":4,"lora_alpha":12,"use_rslora":null,"use_dora":null,
                              "alpha_pattern":null,"rank_pattern":null})";
    check(config(path).second == 3.f);
    std::ofstream(path) << R"({"r":8,"lora_alpha":12})";
    write_pair(dir, "F32", 1.f);
    rejects("rank mismatch", [&] { inspect(spec); });
    std::ofstream(path) << R"({"r":4,"lora_alpha":12,"use_rslora":true,"use_dora":false,
                              "alpha_pattern":{ },"rank_pattern":{},"other":[{"x":true}]})";
    check(config(path).second == 6.f);
    write_pair(dir, "F32", 1.f, false);
    rejects("A/B pair", [&] { inspect(spec); });
    write_pair(dir, "F32", 1.f, true, 48);
    rejects("layer index", [&] { inspect(spec); });
}
void loader_tests(const fs::path &dir) {
    auto test = [&](const char *dtype, auto value, bool valid) {
        write_pair(dir, dtype, value);
        auto plan = inspect("test=" + dir.string());
        check(!plan.has_full_qg && !(plan.mask[3] & (1u << Query)));
        Buffer<uint8_t> weights(plan.bytes);
        if (!valid) {
            rejects("NaN, Inf", [&] { load(plan, weights.p); });
            return;
        }
        Pair pair;
        gpu(cudaMemcpy(&pair, load(plan, weights.p) + A, sizeof(pair), cudaMemcpyDeviceToHost));
        check(pair.scaling == 6.f && pair.rank == 4);
        for (auto ptr : {pair.a, pair.b}) {
            unsigned size = 4 * (ptr == pair.a ? shapes[A].in : shapes[A].out);
            std::vector<uint16_t> actual(size);
            gpu(cudaMemcpy(actual.data(), ptr, size * 2, cudaMemcpyDeviceToHost));
            check(actual == std::vector<uint16_t>(size, to_bf16(-1.5f)));
        }
    };
    test("BF16", to_bf16(-1.5f), true);
    test("F16", uint16_t(0xbe00), true);
    test("F32", -1.5f, true);
    test("BF16", uint16_t(0x7fc0), false);
    test("F16", uint16_t(0xfc00), false);
    test("F32", std::numeric_limits<float>::infinity(), false);
    test("F32", std::numeric_limits<float>::quiet_NaN(), false);
    test("F32", std::numeric_limits<float>::max(), false);
}
void grouped_parity(Rows rows, cudaStream_t st) {
    for (unsigned n : {1u, 4u, 8u, max_rows}) {
        unsigned start = n == 1 ? 1 : 0;
        gpu(cudaMemcpy(rows.slots, mixed_slots + start, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(rows.scales, mixed_scales + start, n * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> x(n * shapes[QKV].in, .125f);
        Buffer<float> input(x.size());
        gpu(cudaMemcpy(input.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        const unsigned width = n * 2 * shapes[Query].out;
        Buffer<float> output(4 * width);
        auto compare = [&](unsigned l, std::initializer_list<std::pair<Module, float *>> targets,
                           unsigned mask = ~0u) {
            auto run = [&](bool grouped) {
                std::vector<float> result(4 * width);
                gpu(cudaMemsetAsync(output.p, 0, result.size() * 4, st));
                if (grouped)
                    check(apply_group(st, rows, n, l, mask, input.p, targets, true));
                else
                    for (auto [m, y] : targets)
                        if (mask & (1u << m))
                            check(apply(st, rows, n, l, m, input.p, y, true));
                gpu(cudaMemcpyAsync(result.data(), output.p, result.size() * 4, cudaMemcpyDeviceToHost, st));
                gpu(cudaStreamSynchronize(st));
                return result;
            };
            auto single = run(false), grouped = run(true);
            check(!memcmp(single.data(), grouped.data(), single.size() * 4));
        };
        for (unsigned mask : {~0u, (1u << Z) | (1u << B)})
            compare(0, {{QKV, output.p}, {Z, output.p + width}, {A, output.p + 2 * width},
                        {B, output.p + 3 * width}}, mask);
        compare(layer(Query), {{Query, output.p}, {Key, output.p + width}, {Value, output.p + 2 * width}});
        compare(layer(Gate), {{Gate, output.p}, {Up, output.p + width}});
    }
}
int main() try {
    auto root = fs::current_path() / ("lora-test-" + std::to_string(std::random_device{}()));
    check(fs::create_directory(root));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { fs::remove_all(path); }
    } cleanup{root};
    metadata_tests(root / "mini");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    loader_tests(root / "mini");
    Fixture fixtures[] = {{root / "one", 16, 12288}, {root / "two", 32}, {root / "three", 8},
                          {root / "noq", 8, 0}, {root / "six", 6}, {root / "twelve", 12},
                          {root / "twentyfour", 24}, {root / "odd", 17}};
    auto plan = inspect("one=" + (root / "one").string() + ",two=" + (root / "two").string() +
                        ",three=" + (root / "three").string() + ",noq=" + (root / "noq").string() +
                        ",six=" + (root / "six").string() + ",twelve=" + (root / "twelve").string() +
                        ",twentyfour=" + (root / "twentyfour").string() + ",odd=" + (root / "odd").string());
    check(!inspect("two=" + (root / "two").string()).has_full_qg);
    check(plan.has_full_qg && plan.slots == 8 && plan.max_rank == 32 && plan.has_qsa_lora && plan.has_gdn_in_lora &&
          plan.has_gdn_out_lora && plan.has_shared_lora);
    Buffer<uint8_t> weights(plan.bytes);
    Buffer<uint16_t> slots(large_rows);
    Buffer<float> scales(large_rows), tmp(Group::capacity * large_rows * 32);
    Rows rows{load(plan, weights.p), slots.p, scales.p, tmp.p, 32};
    cudaStream_t st;
    gpu(cudaStreamCreate(&st));
    for (unsigned n : {1u, 8u})
        parity(n, Query, fixtures, rows, st);
    for (unsigned m = 0; m < Count; ++m)
        for (unsigned n : {4u, max_rows})
            parity(n, Module(m), fixtures, rows, st);
    parity(large_rows, Query, fixtures, rows, st);
    for (unsigned n : {4u, max_rows})
        parity(n, Query, fixtures, rows, st, false);
    grouped_parity(rows, st);
    for (unsigned n : {16u, 17u, 32u, 64u, 65u, 128u, 1024u, 1037u}) {
        for (unsigned slot : {1u, 2u, 3u, 6u, 7u, 8u}) {
            Rows compact = rows;
            compact.pitch = fixtures[slot - 1].rank;
            parity(n, Key, fixtures, compact, st, true, Batch::Uniform, slot);
        }
        for (auto batch : {Batch::Sparse, Batch::Mixed, Batch::Inactive, Batch::Base})
            parity(n, Key, fixtures, rows, st, true, batch);
    }
    for (unsigned n : {16u, 65u, 128u}) {
        parity(n, Query, fixtures, rows, st, true, Batch::Uniform);
        parity(n, Query, fixtures, rows, st, false, Batch::Uniform, 2);
        parity(n, Query, fixtures, rows, st, true, Batch::Sparse, 2);
        parity(n, Query, fixtures, rows, st, true, Batch::Mixed);
        parity(n, Query, fixtures, rows, st, true, Batch::Inactive);
    }
    gpu(cudaStreamDestroy(st));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
