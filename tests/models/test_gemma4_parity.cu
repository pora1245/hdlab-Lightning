#include "models/gemma4/gemma4_driver.hpp"
#include <bit>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <numeric>
#include <stdexcept>

using namespace hdlab;
using Json = gemma4::ModelConfig::Val;

static void flatten(const Json& value, std::vector<double>& out) {
    if (value.kind == Json::Num)
        out.push_back(value.d);
    else if (value.kind == Json::Arr)
        for (auto& item : value.a)
            flatten(item, out);
    else if (auto data = value.get("data"))
        flatten(*data, out);
    else
        throw std::runtime_error("expected numeric oracle tensor");
}
static std::vector<double> read_tensor(const Json& root, std::initializer_list<const char*> names) {
    for (auto container : {&root, root.get("tensors"), root.get("trace"), root.get("traces"),
                           root.get("hidden_states"), root.get("activations")}) {
        if (!container) continue;
        for (auto name : names)
            if (auto val = container->get(name)) {
                std::vector<double> data;
                flatten(*val, data);
                return data;
            }
    }
    throw std::runtime_error(std::string("missing oracle field: ") + *names.begin());
}
static double compare(const char* tag, const std::vector<double>& ref, const std::vector<float>& got,
                      size_t rows, size_t width) {
    if (got.size() != rows * width || (ref.size() != width && ref.size() != rows * width))
        throw std::runtime_error(std::string("trace shape mismatch: ") + tag);
    // Oracles may store only the last prompt row.
    size_t start = got.size() - ref.size();
    double xy = 0, xx = 0, yy = 0, err = 0, max_abs = 0;
    for (size_t j = 0; j < ref.size(); j++) {
        double x = ref[j], y = got[start + j];
        xy += x * y;
        xx += x * x;
        yy += y * y;
        err += (x - y) * (x - y);
        max_abs = std::max(max_abs, std::abs(x - y));
    }
    std::printf("%-12s cosine %.9f max_abs %.7g rel_l2 %.7g\n", tag, xy / std::sqrt(xx * yy), max_abs,
                std::sqrt(err / xx));
    return xy / std::sqrt(xx * yy);
}
static void check(StatusC status) {
    if (status.code) throw std::runtime_error(status.message);
}
int main(int argc, char** argv) try {
    bool tracing = false;
    int args = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--trace")
            tracing = true;
        else
            argv[args++] = argv[i];
    }
    std::string bytes;
    Json root;
    if (!safetensors::detail::read_file_bytes(
            args > 1 ? argv[1] : "/dev/shm/hdlab-sportscar-ram/oracle_gemma4.json", bytes) ||
        !gemma4::ModelConfig::parse_config(bytes, root))
        throw std::runtime_error("cannot read oracle JSON");
    auto ids = read_tensor(root, {"prompt_ids", "input_ids", "prompt_token_ids"});
    auto expected =
        read_tensor(root, {"greedy16_ids", "greedy_ids", "greedy16", "greedy_token_ids", "greedy_16_ids",
                           "greedy_16", "greedy_decode_ids", "greedy", "generated_ids"});
    if (ids.empty() || ids.size() > 65535 || expected.size() < 16)
        throw std::runtime_error("expected prompt and 16 greedy IDs");
    for (auto id : ids)
        if (!(id >= 0 && id < 262144 && id == std::floor(id))) throw std::runtime_error("invalid prompt token");
    std::vector<int32_t> prompt(ids.begin(), ids.end());
    std::vector<uint32_t> positions(ids.size()), slots(ids.size());
    std::iota(positions.begin(), positions.end(), 0);
    constexpr size_t H = 5376;
    gemma4::TraceHooks trace;
    trace.on_tensor = [&](const char* tag, const void* ptr, uint64_t count, bool) {
        auto ref = read_tensor(root, {tag});
        std::vector<uint16_t> raw(count);
        if (cudaMemcpy(raw.data(), ptr, count * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("trace download failed");
        std::vector<float> got;
        for (auto x : raw)
            got.push_back(std::bit_cast<float>(uint32_t(x) << 16));
        compare(tag, ref, got, ids.size(), H);
    };
    gemma4::DriverOptions opts;
    opts.checkpoint_dir = args > 2 ? argv[2] : "/srv/hot/models/Gemma-4-31B-IT-Abliterated";
    auto open = abi::record<OpenC>();
    open.bundle_fd = -1;
    open.generation = 1;
    int32_t device = 0;
    open.device_ids = &device;
    open.device_count = 1;
    auto group = abi::record<GroupC>();
    auto ac = abi::record<ArenaConfigC>();
    ac.n_active = 1;
    ac.chunk_tokens = std::max(512u, unsigned(ids.size()));
    const unsigned wrap = 1023 + ac.chunk_tokens;
    ac.pages = (wrap + 1 + 63) / 64;
    auto caps = abi::record<ModelCapsC>();
    auto init = [&](gemma4::Driver& driver) {
        auto probe = abi::record<ProbeC>();
        check(driver.probe(open, group, probe));
        check(driver.query(group, ac, caps));
        auto layout = abi::record<ArenaLayoutC>();
        check(driver.init(group, ac, caps.layout_id, layout));
        check(driver.seal(group));
    };
    std::string err;
    int32_t token;
    if (tracing) {
        opts.trace = &trace;
        gemma4::Driver traced(opts);
        init(traced);
        if (!traced.forward_raw(prompt.data(), positions.data(), slots.data(), ids.size(), false, &token,
                                nullptr, &err))
            throw std::runtime_error("trace failed " + err);
        check(traced.shutdown(group));
    }
    opts.trace = nullptr;
    gemma4::Driver driver(opts);
    init(driver);
    if (!driver.has_decode_graph()) throw std::runtime_error("single-row decode graph unavailable");
    std::vector<float> logits(caps.vocab);
    if (!driver.forward_raw(prompt.data(), positions.data(), slots.data(), ids.size(), false, &token,
                            logits.data(), &err))
        throw std::runtime_error("prefill failed " + err);
    std::vector<unsigned> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 20, order.end(),
                      [&](auto a, auto b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; });
    std::vector<double> top, values;
    if (auto ranked = root.get("top20"); ranked && ranked->kind == Json::Obj) {
        top = read_tensor(*ranked, {"ids", "indices", "token_ids"});
        values = read_tensor(*ranked, {"values", "logits", "scores"});
    } else if (ranked && ranked->kind == Json::Arr) {
        for (const auto& pair : root.get("top20")->a) {
            if (pair.kind == Json::Obj) {
                top.push_back(read_tensor(pair, {"id", "token_id"}).at(0));
                values.push_back(read_tensor(pair, {"logit", "value", "score"}).at(0));
                continue;
            }
            if (pair.a.size() != 2) throw std::runtime_error("expected [id, logit] pairs");
            top.push_back(pair.a[0].d);
            values.push_back(pair.a[1].d);
        }
    } else {
        top = read_tensor(
            root, {"top20_ids", "top_ids", "topk_ids", "top20_indices", "logits_top20_ids", "top20_token_ids"});
        values = read_tensor(root, {"top20_logits", "top20_values", "top_logits", "topk_logits", "topk_values",
                                    "top20_vals", "logits_top20_values", "logits_top20_vals", "top20_scores"});
    }
    if (top.size() < 20 || values.size() < 20) throw std::runtime_error("expected 20 oracle logits");
    bool ok = order.front() == top.front();
    std::vector<float> ranked;
    for (unsigned i = 0; i < 20; i++) {
        if (!(top[i] >= 0 && top[i] < logits.size() && top[i] == std::floor(top[i])))
            throw std::runtime_error("invalid oracle token");
        std::printf("%2u GPU %6u %10.6f HF %6.0f %10.6f\n", i + 1, order[i], logits[order[i]], top[i], values[i]);
        ranked.push_back(logits.at(size_t(top[i])));
    }
    values.resize(20);
    ok &= compare("top20_logits", values, ranked, 1, 20) >= 0.999;
    for (unsigned i = 0; i < 16; i++) {
        if (i) {
            uint32_t pos = ids.size() + i - 1;
            int32_t previous = token;
            if (!driver.forward_raw(&previous, &pos, slots.data(), 1, false, &token, nullptr, &err))
                throw std::runtime_error("decode failed " + err);
        }
        std::printf("greedy[%u] GPU %d HF %.0f\n", i, token, expected[i]);
        ok &= token == expected[i];
    }
    // Continue from the last cached greedy input. At the first ring overwrite,
    // compare graph decode with a replay of the same suffix via tiled prefill.
    const unsigned start = ids.size() + 15;
    std::vector<int32_t> tail(wrap + 1 - start);
    for (unsigned i = 0; i < tail.size(); ++i)
        tail[i] = prompt[i % prompt.size()];
    positions.resize(tail.size());
    slots.resize(tail.size());
    std::iota(positions.begin(), positions.end(), start);
    auto run = [&](unsigned offset, unsigned rows, float* dst) {
        if (!driver.forward_raw(tail.data() + offset, positions.data() + offset, slots.data(), rows,
                                false, &token, dst, &err))
            throw std::runtime_error("wrap forward failed " + err);
    };
    const unsigned last = tail.size() - 1;
    for (unsigned i = 0; i < last; i += ac.chunk_tokens)
        run(i, std::min(ac.chunk_tokens, last - i), nullptr);
    run(last, 1, logits.data());
    std::vector<double> decoded(logits.begin(), logits.end());
    run(last - 16, 17, logits.data());
    ok &= compare("wrap_logits", decoded, logits, 1, caps.vocab) >= 0.999;
    if (driver.post_seal_alloc_calls() != 0) throw std::runtime_error("allocation after seal");
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
