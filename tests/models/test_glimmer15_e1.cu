#include "core/platform_os.hpp"
#include "models/muse_glimmer15/glimmer15_driver.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <vector>

using namespace hdlab;

static bool env_flag(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

static bool env_u32(const char* name, uint32_t& value) {
    const char* str = std::getenv(name);
    if (!str) return true;
    const char* end = str + std::strlen(str);
    const auto result = std::from_chars(str, end, value);
    if (result.ec == std::errc{} && result.ptr == end) return true;
    std::fprintf(stderr, "Expected a uint32 for %s, got '%s'\n", name, str);
    return false;
}

static bool env_list(const char* name, std::vector<uint32_t>& values) {
    const char* str = std::getenv(name);
    if (!str) return true;
    const char* end = str + std::strlen(str);
    const char* p = str;
    for (;;) {
        uint32_t value;
        const auto result = std::from_chars(p, end, value);
        if (result.ec != std::errc{} || (result.ptr != end && *result.ptr != ',')) {
            std::fprintf(stderr, "Expected a comma-separated uint32 list for %s, got '%s'\n", name, str);
            return false;
        }
        values.push_back(value);
        if (result.ptr == end) return true;
        p = result.ptr + 1;
    }
}

struct OracleTensor {
    bool is_i32{};
    std::vector<int64_t> shape;
    std::vector<float> f32;
    std::vector<int32_t> i32;
};

static std::map<std::string, OracleTensor> load_oracle(const std::string& path) {
    std::map<std::string, OracleTensor> out;
    std::ifstream f(path, std::ios::binary);
    if (!f) return out;
    char magic[8];
    f.read(magic, 8);
    if (!f) return {};
    if (std::memcmp(magic, "GLOR0001", 8) != 0) {
        // Raw DFlash-2 uses element counts. The final three counts precede
        // all three payloads. Bound each allocation by the remaining file.
        f.seekg(0, std::ios::end);
        const std::streamoff end = f.tellg();
        f.seekg(0);
        auto read_count = [&](uint32_t& n) {
            return bool(f.read(reinterpret_cast<char*>(&n), sizeof(n)));
        };
        auto read_tensor = [&](const char* name, uint32_t n, bool ids = false) {
            const std::streamoff pos = f.tellg();
            const std::streamoff bytes = std::streamoff(n) * 4;
            if (pos < 0 || bytes > end - pos || bytes > (1LL << 31)) return false;
            auto& t = out[name];
            t.shape = {n};
            t.is_i32 = ids;
            if (ids) {
                t.i32.resize(n);
                return bool(f.read(reinterpret_cast<char*>(t.i32.data()), bytes));
            }
            t.f32.resize(n);
            return bool(f.read(reinterpret_cast<char*>(t.f32.data()), bytes));
        };
        for (const char* name : {"tap_concat", "ctx_proj_norm", "d_l0_out", "d_final_norm"}) {
            uint32_t n;
            if (!read_count(n) || !n || !read_tensor(name, n)) return {};
        }
        uint32_t ids, unary, edges;
        if (!read_count(ids) || !read_count(unary) || !read_count(edges) ||
            !read_tensor("cand_ids", ids, true) || !read_tensor("unary_logits", unary) ||
            !read_tensor("edge_scores", edges) || f.tellg() != end) return {};
        return out;
    }
    uint32_t count = 0;
    f.read(reinterpret_cast<char*>(&count), 4);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t nlen = 0;
        f.read(reinterpret_cast<char*>(&nlen), 4);
        if (!f || !nlen || nlen > 4096) return {};
        std::string name(nlen, '\0');
        f.read(name.data(), nlen);
        uint32_t ndim = 0;
        f.read(reinterpret_cast<char*>(&ndim), 4);
        if (!f || ndim > 32) return {};
        OracleTensor t;
        t.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) f.read(reinterpret_cast<char*>(&t.shape[d]), 8);
        uint32_t code = 0;
        uint64_t nbytes = 0;
        f.read(reinterpret_cast<char*>(&code), 4);
        f.read(reinterpret_cast<char*>(&nbytes), 8);
        if (!f || nbytes % 4 || nbytes > (1ull << 31)) return {};
        if (code == 40) {
            t.is_i32 = true;
            t.i32.resize(nbytes / 4);
            f.read(reinterpret_cast<char*>(t.i32.data()), nbytes);
        } else {
            t.f32.resize(nbytes / 4);
            f.read(reinterpret_cast<char*>(t.f32.data()), nbytes);
        }
        if (!f || !out.emplace(std::move(name), std::move(t)).second) return {};
    }
    return out;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        m = std::max(m, double(std::fabs(a[i] - b[i])));
    return m;
}

#ifndef _MSC_VER
extern "C" void hdlab_alloc_guard_arm() __attribute__((weak));
extern "C" void hdlab_alloc_guard_disarm() __attribute__((weak));
extern "C" unsigned long long hdlab_alloc_guard_calls() __attribute__((weak));

struct AllocationCheck {
    bool active{};
    uint64_t initial{};
    void arm() {
        if (hdlab_alloc_guard_arm && hdlab_alloc_guard_disarm && hdlab_alloc_guard_calls) {
            initial = hdlab_alloc_guard_calls();
            hdlab_alloc_guard_arm();
            active = true;
        }
    }
    uint64_t finish() {
        if (!active) return 0;
        hdlab_alloc_guard_disarm();
        active = false;
        return hdlab_alloc_guard_calls() - initial;
    }
    ~AllocationCheck() { finish(); }
};
#else
struct AllocationCheck {
    void arm() {}
    uint64_t finish() { return 0; }
};
#endif

static bool log_memory(const char* stage, [[maybe_unused]] uint64_t guard, size_t& free_bytes) {
    size_t total{};
    const auto result = cudaMemGetInfo(&free_bytes, &total);
    if (result != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo stage=%s failed: %s\n", stage, cudaGetErrorString(result));
        return false;
    }
    std::printf("cudaMemGetInfo stage=%s free_bytes=%zu total_bytes=%zu\n", stage, free_bytes, total);
#ifdef _WIN32
    int device{};
    cudaDeviceProp props{};
    uint64_t budget{}, usage{};
    const bool have_device = cudaGetDevice(&device) == cudaSuccess &&
                             cudaGetDeviceProperties(&props, device) == cudaSuccess;
    const auto* luid = reinterpret_cast<const uint8_t*>(props.luid);
    if (have_device && platform::query_dxgi_local_vram(luid, budget, usage)) {
        std::printf("DXGI Local stage=%s Budget=%llu CurrentUsage=%llu guard_bytes=%llu within_guard=%d\n",
                    stage, static_cast<unsigned long long>(budget), static_cast<unsigned long long>(usage),
                    static_cast<unsigned long long>(guard), usage <= budget && guard <= budget - usage);
    } else {
        std::printf("DXGI Local stage=%s unavailable\n", stage);
    }
    if (have_device && platform::query_dxgi_nonlocal_vram(luid, budget, usage)) {
        std::printf("DXGI NonLocal stage=%s Budget=%llu CurrentUsage=%llu\n",
                    stage, static_cast<unsigned long long>(budget), static_cast<unsigned long long>(usage));
    } else {
        std::printf("DXGI NonLocal stage=%s unavailable\n", stage);
    }
#endif
    std::fflush(stdout);
    return true;
}

static bool prefill(glimmer15::Driver& driver, const std::vector<int32_t>& prompt, uint32_t chunk,
                    int32_t* greedy, float* logits, std::string& err) {
    std::vector<uint32_t> pos(prompt.size()), slots(prompt.size());
    for (uint32_t j = 0; j < prompt.size(); ++j) pos[j] = j;
    for (size_t offset = 0; offset < prompt.size(); offset += chunk) {
        const auto n = uint32_t(std::min<size_t>(chunk, prompt.size() - offset));
        if (!driver.forward_raw(prompt.data() + offset, pos.data() + offset, slots.data(), n, false,
                                greedy, offset + n == prompt.size() ? logits : nullptr, &err)) return false;
    }
    return !prompt.empty();
}

static bool test_chain(glimmer15::Driver& driver, const GroupC& group, uint64_t layout_id,
                       const std::vector<int32_t>& prompt, glimmer15::TraceHooks& trace,
                       const std::map<std::string, OracleTensor>& ref, uint32_t chunk) {
    constexpr uint32_t length = 64, depth = 15;
    const uint32_t count = uint32_t(prompt.size());
    if (!count || count > 1024) return false;
    const uint32_t slot = 0;
    std::array<int32_t, length> baseline{};
    std::string err;
    if (!prefill(driver, prompt, chunk, baseline.data(), nullptr, err)) return false;
    for (uint32_t j = 1; j < length; ++j) {
        const uint32_t at = count + j - 1;
        if (!driver.forward_raw(&baseline[j - 1], &at, &slot, 1, false, &baseline[j], nullptr, &err))
            return false;
    }

    // Replay from position zero on another slot with a disjoint page map.
    std::vector<RowC> rows(std::max(count, depth + 1));
    std::vector<PageRefC> pages((count + length + depth + 63) / 64);
    for (size_t j = 0; j < pages.size(); ++j) {
        pages[j] = abi::record<PageRefC>();
        pages[j].id = pages.size() + j;
        pages[j].generation = 1;
    }
    auto d = abi::record<SlotStepDescC>();
    d.slot_id = d.state_slot_id = 1;
    d.seq_id = d.slot_generation = d.cache_salt = 1;
    d.sampler = abi::record<SamplerC>();
    d.sampler.rng_offset = 19;
    d.sampler.repetition_penalty = d.sampler.top_p = 1;
    auto plan = abi::record<StepPlanC>();
    plan.generation = group.generation;
    plan.group_epoch = 1;
    plan.layout_id = layout_id;
    plan.slots = &d;
    plan.num_slots = 1;
    plan.rows = rows.data();
    std::array<uint32_t, depth + 1> words{};
    std::array<TokenResultC, depth + 1> tokens{};
    auto result = abi::record<SlotResultC>();
    auto out = abi::record<StepResultC>();
    out.results = &result;
    out.capacity = 1;
    out.tokens = tokens.data();
    out.token_capacity = uint32_t(tokens.size());
    uint32_t requested = depth;
    auto run = [&](uint32_t kind, const int32_t* ids, uint32_t n) {
        ++plan.step_epoch;
        plan.step_kind = kind;
        plan.draft_strategy = kind >= 3 ? 8u : 0u;
        d.row_count = d.token_count = plan.num_rows = plan.active_rows = plan.bucket_rows = plan.input_tokens_len = n;
        d.verify_kind = kind == 4;
        d.draft_k = kind == 3 ? requested : (kind == 4 ? n - 1 : 0);
        plan.input_token_ids = ids;
        const uint32_t base = uint32_t((d.committed_pos + 63) / 64);
        d.page_count = plan.flat_page_ids_len = kind == 3 ? 0 : uint32_t((d.committed_pos + n + 63) / 64) - base;
        plan.flat_page_ids = d.page_count ? pages.data() + base : nullptr;
        plan.verify_words_len = kind == 4 ? n : 0;
        plan.verify_words = kind == 4 ? words.data() : nullptr;
        for (uint32_t i = 0; i < n; ++i) {
            auto& r = rows[i];
            r = abi::record<RowC>();
            r.position = d.committed_pos + i;
            r.token_index = i;
            r.slot_generation = d.slot_generation;
            r.cache_salt = d.cache_salt;
            r.write_mask = 1;
            r.sample = kind == 4 || kind == 2 || (kind == 1 && i + 1 == n);
            r.grammar_index = HDLAB_NONE;
            r.parent_row = kind == 4 && i ? i - 1 : HDLAB_NONE;
            if (kind == 4) {
                r.verify_word_start = i;
                r.verify_word_count = 1;
                words[i] = (1u << (i + 1)) - 1u;
            }
        }
        auto status = driver.step(group, plan, out);
        if (status.code) std::fprintf(stderr, "step kind=%u failed: %s\n", kind, status.message);
        plan.collective_seq = out.next_collective_seq;
        return !status.code && out.num_results == 1 && result.token_count == out.num_tokens &&
               !result.slot_error && result.next_rng_offset == d.sampler.rng_offset;
    };

    uint32_t comparisons = 0;
    bool parity = true;
    if (!ref.empty()) {
        trace.on_ids = [&](const char* name, const int32_t* ptr, uint64_t size) {
            const auto it = ref.find(name);
            if (it == ref.end()) return;
            if (!it->second.is_i32 || it->second.i32.size() != size) { parity = false; return; }
            std::vector<int32_t> ids(size);
            if (cudaMemcpy(ids.data(), ptr, size * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
                parity = false;
            size_t equal = 0;
            for (size_t j = 0; j < size; ++j) equal += ids[j] == it->second.i32[j];
            std::printf("  [DFlash-2] %s ordered match=%zu/%zu\n", name, equal, ids.size());
        };
        trace.on_tensor = [&](const char* name, const void* ptr, uint64_t size, bool fp32) {
            const auto it = ref.find(name);
            if (it == ref.end() || it->second.is_i32) return;
            std::vector<float> values(size);
            if (fp32) {
                if (cudaMemcpy(values.data(), ptr, size * 4, cudaMemcpyDeviceToHost) != cudaSuccess) parity = false;
            } else {
                std::vector<uint16_t> tmp(size);
                if (cudaMemcpy(tmp.data(), ptr, size * 2, cudaMemcpyDeviceToHost) != cudaSuccess) parity = false;
                for (size_t j = 0; j < size; ++j) values[j] = std::bit_cast<float>(uint32_t(tmp[j]) << 16);
            }
            const auto& expected = it->second.f32;
            if (expected.size() < size || expected.size() % size) { parity = false; return; }
            const std::vector<float> last(expected.end() - size, expected.end());
            const double cos = cosine_sim(values, last);
            std::printf("  [DFlash-2] %s cos=%.8f max_abs=%.6f\n", name, cos, max_abs_diff(values, last));
            if (std::strcmp(name, "d_final_norm") == 0 || std::strcmp(name, "unary_logits") == 0)
                ++comparisons;
            parity &= cos >= 0.99;
        };
    }
    auto replay_prompt = [&] {
        d.committed_pos = 0;
        while (d.committed_pos < count) {
            const uint32_t n = std::min(chunk, count - uint32_t(d.committed_pos));
            if (!run(1, prompt.data() + d.committed_pos, n) || out.num_tokens != 1 ||
                result.new_committed_pos != d.committed_pos + n) return false;
            d.committed_pos += n;
        }
        return tokens[0].token_id == baseline[0];
    };
    if (!replay_prompt()) return false;
    std::array<int32_t, depth + 1> chain{};
    chain[0] = tokens[0].token_id;
    if (!ref.empty()) {
        if (!run(3, chain.data(), 1) || out.num_tokens != depth) return false;
        trace.on_tensor = nullptr;
        trace.on_ids = nullptr;
        for (const auto& [key, tensor] : ref) {
            if (!tensor.is_i32 || tensor.i32.size() != depth ||
                (key.find("draft") == std::string::npos && key.find("propos") == std::string::npos)) continue;
            uint32_t equal = 0;
            for (uint32_t i = 0; i < depth; ++i) equal += tokens[i].token_id == tensor.i32[i];
            std::printf("  [DFlash-2] %s match=%u/%u\n", key.c_str(), equal, depth);
            parity &= equal == depth;
            ++comparisons;
        }
        if (!comparisons || !parity) {
            std::fprintf(stderr, "DFlash-2 oracle mismatch or missing trace tensors (%u compared)\n", comparisons);
            return false;
        }
    }

    // Force a rejection on a partial tile, then overwrite the discarded
    // suffix on ordinary decode. Neither call may consume a greedy RNG draw.
    chain[1] = (baseline[1] + 1) % int32_t(driver.config().vocab_size);
    chain[2] = baseline[2];
    if (!run(4, chain.data(), 3) || out.num_tokens != 1 || result.accepted_count ||
        tokens[0].token_id != baseline[1] || result.new_committed_pos != count + 1) return false;
    d.committed_pos = result.new_committed_pos;
    if (!run(2, &baseline[1], 1) || out.num_tokens != 1 || tokens[0].token_id != baseline[2]) return false;
    if (!replay_prompt()) return false;

    uint32_t generated = 1, accepted = 0, steps = 0, proposed = 0;
    const auto start = std::chrono::steady_clock::now();
    while (generated < length) {
        d.sampler.remaining_tokens = length - generated;
        requested = std::min(depth, length - generated - 1);
        if (!requested) {
            if (!run(2, chain.data(), 1) || out.num_tokens != 1 || tokens[0].token_id != baseline[generated])
                return false;
            ++generated;
            ++steps;
            break;
        }
        proposed += requested;
        if (!run(3, chain.data(), 1) || out.num_tokens != requested || result.pending_index != HDLAB_NONE ||
            result.new_committed_pos != d.committed_pos) return false;
        for (uint32_t j = 0; j < requested; ++j) {
            if (tokens[j].flags != 4 || tokens[j].source_row != 0) return false;
            chain[j + 1] = tokens[j].token_id;
        }
        if (!run(4, chain.data(), requested + 1) || out.num_tokens != result.accepted_count + 1 ||
            result.pending_index != result.accepted_count ||
            result.new_committed_pos != d.committed_pos + out.num_tokens) return false;
        for (uint32_t i = 0; i < out.num_tokens; ++i) {
            const bool match = i < requested && tokens[i].token_id == chain[i + 1];
            if (tokens[i].source_row != i || tokens[i].rng_offset != d.sampler.rng_offset ||
                match != (i < result.accepted_count) || tokens[i].flags != (match ? 1u : 2u)) return false;
            if (tokens[i].token_id != baseline[generated]) {
                std::fprintf(stderr, "greedy mismatch at %u: expected %d got %d\n",
                             generated, baseline[generated], tokens[i].token_id);
                return false;
            }
            ++generated;
        }
        ++steps;
        accepted += result.accepted_count;
        d.committed_pos = result.new_committed_pos;
        chain[0] = tokens[result.pending_index].token_id;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("[DFlash-2] greedy=64/64 steps=%u mean_accepted=%.3f mean_proposed=%.3f tokens/step=%.3f effective=%.2f tok/s\n",
                steps, double(accepted) / steps, double(proposed) / steps, double(length - 1) / steps, (length - 1) / seconds);
    return true;
}

// Cycle through natural prefixes. Slots have independent KV rings.
static std::vector<int32_t> concurrent_prefix(const std::vector<int32_t>& prompt, uint32_t s) {
    const size_t cycle = std::min<size_t>(12, prompt.size() > 4 ? prompt.size() - 4 : 1);
    return std::vector<int32_t>(prompt.begin(), prompt.end() - (s % cycle));
}

static bool test_chain_concurrent(glimmer15::Driver& driver, const GroupC& group, uint64_t layout_id,
                                  const std::vector<int32_t>& prompt, uint32_t C, uint32_t page_stride,
                                  uint32_t max_slots, uint32_t max_chunk, uint32_t max_logits,
                                  uint32_t n_verify_cap) {
    constexpr uint32_t length = 64, depth = 15;
    if (prompt.empty()) return false;
    uint32_t max_k = depth, budget = 0, ema_flag = 0, ema_margin = 2;
    float conf_min = 0.f, conf_cum = 0.f;
    auto env_conf = [](const char* name, float& value) {
        const char* str = std::getenv(name);
        if (!str) return true;
        const char* end = str + std::strlen(str);
        const auto result = std::from_chars(str, end, value);
        if (result.ec == std::errc{} && result.ptr == end && value >= 0.f && value < 1.f) return true;
        std::fprintf(stderr, "Expected a probability in [0, 1) for %s, got '%s'\n", name, str);
        return false;
    };
    if (!env_u32("HDLAB_DRAFT_MAX_K", max_k) ||
        !env_u32("HDLAB_DRAFT_ADAPTIVE_BUDGET", budget) ||
        !env_conf("HDLAB_DRAFT_CONF_MIN", conf_min) ||
        !env_conf("HDLAB_DRAFT_CONF_CUM", conf_cum) ||
        !env_u32("HDLAB_DRAFT_EMA", ema_flag) ||
        !env_u32("HDLAB_DRAFT_EMA_MARGIN", ema_margin)) return false;
    if (max_k > depth || ema_flag > 1) {
        std::fprintf(stderr, "HDLAB_DRAFT_MAX_K must be 0..15 and HDLAB_DRAFT_EMA must be 0 or 1\n");
        return false;
    }
    const bool use_ema = ema_flag != 0;
    ema_margin = std::min(ema_margin, depth); // Larger margins saturate the cap. Avoid uint32 overflow.
    const bool trim_confidence = conf_min > 0.f || conf_cum > 0.f;
    const bool adaptive_active = (max_k != depth) || budget > 0 || conf_min > 0.f || conf_cum > 0.f || use_ema;
    auto draft_cap = [&](uint32_t count) {
        if (!budget || !count) return max_k;
        const uint32_t rows = budget / count;
        return std::min(max_k, rows ? rows - 1 : 0u);
    };
    const uint32_t effective_max_k = draft_cap(C);
    const uint64_t verify_rows = uint64_t(C) * (effective_max_k + 1);
    if (!C || C > max_slots || C > n_verify_cap || verify_rows > max_chunk ||
        verify_rows > max_logits ||
        uint64_t(page_stride) * 64 < prompt.size() + length) {
        std::printf("[SKIP] DFlash-2 C=%u (slots=%u verify_cap=%u chunk=%u logits_rows=%u "
                    "prompt=%zu pages/slot=%u)\n",
                    C, max_slots, n_verify_cap, max_chunk, max_logits, prompt.size(), page_stride);
        return true;
    }
    struct User {
        uint32_t slot{}, pos{}, generated{};
        uint32_t proposed_k{}, verify_k{};
        float ema{};
        std::vector<int32_t> prefix;
        std::array<int32_t, length> reference{};
        std::array<int32_t, depth + 1> chain{};
        std::array<int32_t, depth> isolated{};
        std::array<uint32_t, depth> isolated_confidence{};
    };
    std::vector<User> users(C);
    const uint32_t zero = 0;
    std::string err;
    for (uint32_t s = 0; s < C; ++s) {
        auto& u = users[s];
        // Reverse slot order so neither slot_index nor row_start identifies the KV ring.
        u.slot = max_slots - 1 - s;
        u.prefix = concurrent_prefix(prompt, s);
        if (u.prefix.empty() || uint64_t(page_stride) * 64 < u.prefix.size() + length) return false;
        // The number of removed tokens is s % cycle. Reuse the first such user's greedy output.
        const size_t first = prompt.size() - u.prefix.size();
        if (first != s) {
            u.reference = users[first].reference;
            continue;
        }
        const uint32_t n = uint32_t(u.prefix.size());
        if (!prefill(driver, u.prefix, max_chunk, u.reference.data(), nullptr, err)) return false;
        for (uint32_t j = 1; j < length; ++j) {
            const uint32_t at = n + j - 1;
            if (!driver.forward_raw(&u.reference[j - 1], &at, &zero, 1, false,
                                    &u.reference[j], nullptr, &err)) return false;
        }
    }

    const uint32_t capacity = max_chunk;
    std::vector<SlotStepDescC> slots(C);
    std::vector<SlotResultC> results(C);
    std::vector<RowC> rows(capacity);
    std::vector<int32_t> ids(capacity);
    std::vector<uint32_t> words(capacity);
    std::vector<PageRefC> pages(capacity);
    std::vector<TokenResultC> tokens(capacity);
    std::vector<uint32_t> indices;
    indices.reserve(C);
    std::span<const uint32_t> active;
    auto plan = abi::record<StepPlanC>();
    plan.generation = group.generation;
    plan.group_epoch = 1;
    plan.layout_id = layout_id;
    plan.slots = slots.data();
    plan.rows = rows.data();
    plan.input_token_ids = ids.data();
    plan.flat_page_ids = pages.data();
    auto out = abi::record<StepResultC>();
    out.results = results.data();
    out.capacity = C;
    out.tokens = tokens.data();
    out.token_capacity = capacity;
    const char* draft_profile = std::getenv("HDLAB_DRAFT_PROFILE");
    const bool profile = draft_profile && std::strcmp(draft_profile, "0") != 0;
    uint64_t accepted = 0, steps = 0;
    uint64_t total_prop_k = 0, total_ver_k = 0, total_ver_rows = 0;
    uint64_t prop_slot_steps = 0, verify_slot_steps = 0;
    unsigned bypass_steps = 0;
    uint32_t cap_k = effective_max_k;
    auto run = [&](uint32_t kind, bool isolated = false) {
        const bool propose = kind == 3, verify = kind == 4;
        ++plan.step_epoch;
        plan.step_kind = kind;
        plan.draft_strategy = propose || verify ? 8u : 0u;
        plan.num_slots = uint32_t(active.size());
        plan.num_rows = plan.flat_page_ids_len = 0;
        for (uint32_t s = 0; s < plan.num_slots; ++s) {
            auto& u = users[active[s]];
            auto& d = slots[s];
            d = abi::record<SlotStepDescC>();
            d.slot_id = d.state_slot_id = u.slot;
            d.slot_generation = d.seq_id = d.cache_salt = u.slot + 1;
            d.sampler = abi::record<SamplerC>();
            d.sampler.repetition_penalty = d.sampler.top_p = 1;
            d.sampler.rng_offset = 19 + u.slot;
            d.sampler.logprobs_requested = propose && u.generated == 1 && active[s] % 2 == 0;
            if (propose && trim_confidence) d.sampler.logprobs_requested = 1;
            d.sampler.remaining_tokens = length - u.generated;
            d.committed_pos = u.pos;
            d.row_start = d.token_offset = plan.num_rows;
            d.verify_kind = verify;
            if (propose) {
                if (!u.generated || u.chain[0] != u.reference[u.generated - 1]) return false;
                uint32_t propose_k = cap_k;
                if (use_ema) {
                    if (!u.proposed_k) u.ema = std::min(8.f, float(cap_k));
                    propose_k = std::clamp<uint32_t>(uint32_t(std::ceil(u.ema)) + ema_margin, 1u, cap_k);
                }
                d.draft_k = std::min(propose_k, length - u.generated - 1);
                u.proposed_k = u.verify_k = d.draft_k;
            } else if (verify) {
                if (!u.verify_k || u.verify_k > u.proposed_k) return false;
                d.draft_k = u.verify_k;
            } else {
                d.draft_k = 0;
            }
            d.row_count = d.token_count = kind == 1
                ? std::min(max_chunk, uint32_t(u.prefix.size()) - u.pos) : 1 + (verify ? d.draft_k : 0);
            d.page_start = plan.flat_page_ids_len;
            for (uint32_t j = 0; j < d.row_count; ++j) {
                const uint32_t index = plan.num_rows++;
                auto& r = rows[index];
                r = abi::record<RowC>();
                r.slot_index = s;
                r.token_index = index;
                r.position = u.pos + j;
                r.slot_generation = d.slot_generation;
                r.cache_salt = d.cache_salt;
                r.write_mask = 1;
                r.sample = verify || (!propose && j + 1 == d.row_count);
                r.grammar_index = HDLAB_NONE;
                r.parent_row = verify && j ? index - 1 : HDLAB_NONE;
                ids[index] = kind == 1 ? u.prefix[u.pos + j] : u.chain[j];
                if (verify) {
                    r.verify_word_start = index;
                    r.verify_word_count = 1;
                    words[index] = (1u << (j + 1)) - 1;
                }
                if (!propose && r.position % 64 == 0) {
                    auto& page = pages[plan.flat_page_ids_len++];
                    page = abi::record<PageRefC>();
                    page.id = u.slot * page_stride + uint32_t(r.position / 64);
                    page.generation = d.slot_generation;
                    ++d.page_count;
                }
            }
        }
        plan.input_tokens_len = plan.active_rows = plan.bucket_rows = plan.num_rows;
        plan.verify_words = verify ? words.data() : nullptr;
        plan.verify_words_len = verify ? plan.num_rows : 0;
        const auto status = driver.step(group, plan, out);
        if (status.code) std::fprintf(stderr, "C=%u kind=%u failed: %s\n", C, kind, status.message);
        if (status.code || out.num_results != plan.num_slots || out.num_tokens > capacity) return false;
        plan.collective_seq = out.next_collective_seq;
        uint32_t cursor = 0;
        for (uint32_t s = 0; s < plan.num_slots; ++s) {
            auto& u = users[active[s]];
            const auto& d = slots[s];
            const auto& sr = results[s];
            if (sr.slot_id != u.slot || sr.slot_error || sr.next_rng_offset != d.sampler.rng_offset ||
                sr.token_start != cursor || sr.token_count > out.num_tokens - cursor ||
                sr.accepted_count > (verify ? d.draft_k : 0u) ||
                sr.token_count != (propose ? d.draft_k : sr.accepted_count + 1)) return false;
            cursor += sr.token_count;
            const uint32_t advance = propose ? 0 : (verify ? sr.token_count : d.row_count);
            if (sr.new_committed_pos != u.pos + advance ||
                sr.pending_index != (propose ? HDLAB_NONE : cursor - 1)) return false;
            if (kind == 1 && u.pos + advance < u.prefix.size()) {
                u.pos += advance;
                continue;
            }
            float log_cum = 0.f;
            for (uint32_t j = 0; j < sr.token_count; ++j) {
                const auto& t = tokens[sr.token_start + j];
                const uint32_t source = d.row_start + (kind == 1 ? d.row_count - 1 : (verify ? j : 0));
                if (t.source_row != source || t.rng_offset != d.sampler.rng_offset) return false;
                if (propose) {
                    if (t.flags != 4) return false;
                    const auto confidence = std::bit_cast<uint32_t>(t.logprob);
                    if (!d.sampler.logprobs_requested && confidence) return false;
                    if (isolated) {
                        u.isolated[j] = t.token_id;
                        u.isolated_confidence[j] = confidence;
                    } else if (!adaptive_active && u.generated == 1 &&
                               (t.token_id != u.isolated[j] || confidence != u.isolated_confidence[j])) {
                        std::fprintf(stderr, "C=%u slot=%u draft mismatch at %u\n", C, u.slot, j);
                        return false;
                    }
                    u.chain[j + 1] = t.token_id;
                    if (trim_confidence && j < u.verify_k) {
                        if (!(t.logprob <= 0.f)) return false;
                        log_cum += t.logprob;
                        if (j >= 1 && (std::exp(t.logprob) < conf_min || std::exp(log_cum) < conf_cum))
                            u.verify_k = j;
                    }
                    continue;
                }
                if (kind != 2) {
                    const bool match = verify && j < d.draft_k && t.token_id == u.chain[j + 1];
                    if (match != (j < sr.accepted_count) || t.flags != (match ? 1u : 2u)) return false;
                }
                if (t.token_id != u.reference[u.generated]) {
                    std::fprintf(stderr, "C=%u slot=%u greedy mismatch at %u: expected %d got %d\n",
                                 C, u.slot, u.generated, u.reference[u.generated], t.token_id);
                    return false;
                }
                ++u.generated;
            }
            if (verify && use_ema) u.ema = 0.5f * u.ema + 0.5f * float(sr.accepted_count);
            if (adaptive_active && profile) {
                if (propose) {
                    total_prop_k += d.draft_k;
                    ++prop_slot_steps;
                } else if (verify) {
                    total_ver_k += d.draft_k;
                    total_ver_rows += d.row_count;
                    ++verify_slot_steps;
                } else if (kind == 2) {
                    ++bypass_steps;
                }
            }
            if (!propose) {
                u.pos += advance;
                u.chain[0] = tokens[sr.pending_index].token_id;
                if (kind != 1) {
                    accepted += sr.accepted_count;
                    ++steps;
                }
            }
        }
        return cursor == out.num_tokens;
    };

    // All slot-0 references are complete. Prefill each slot from position zero,
    // including slot 0 when C == max_slots.
    // Compare proposals made immediately after each prefill with those made
    // after all other rings are populated. Target correction can hide bad drafts.
    for (uint32_t s = 0; s < C; ++s) {
        active = {&s, 1};
        while (users[s].pos < users[s].prefix.size())
            if (!run(1)) return false;
        if (!adaptive_active && !run(3, true)) return false;
    }
    double propose_ms = 0, verify_ms = 0;
    unsigned propose_steps = 0, verify_steps = 0;
    auto timed_run = [&](unsigned kind, double& ms, unsigned& count) {
        if (!profile) return run(kind);
        const auto begin = std::chrono::steady_clock::now();
        const bool ok = run(kind);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        ++count;
        return ok;
    };
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        indices.clear();
        for (uint32_t s = 0; s < C; ++s)
            if (users[s].generated + 1 < length) indices.push_back(s);
        active = indices;
        if (active.empty()) break;
        cap_k = draft_cap(uint32_t(active.size()));
        if (!cap_k) {
            if (!run(2)) return false;
            continue;
        }
        // Rounding can leave more budget usable as slots finish. Split oversized batches
        // without recalculating the draft depth for the smaller groups.
        const uint32_t batch_slots = std::min(max_chunk, max_logits) / (cap_k + 1);
        if (!batch_slots) return false;
        auto remaining = active;
        while (!remaining.empty()) {
            active = remaining.first(std::min<size_t>(batch_slots, remaining.size()));
            if (!timed_run(3, propose_ms, propose_steps) || !timed_run(4, verify_ms, verify_steps)) return false;
            remaining = remaining.subspan(active.size());
        }
    }
    // With one token left there is no room for both a draft and a bonus.
    for (uint32_t s = 0; s < C; ++s)
        if (users[s].generated < length) indices.push_back(s);
    active = indices;
    if (!active.empty() && !run(2)) return false;
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (const auto& u : users) if (u.generated != length) return false;
    const auto total = 1ull * C * length;
    const uint64_t timed = uint64_t(C) * (length - 1);
    std::printf("[DFlash-2 C=%u] greedy=%llu/%llu total=%.2f tok/s per_user=%.2f tok/s "
                "mean_accepted=%.3f tokens/step=%.3f wall=%.3f s\n",
                C, total, total, timed / seconds, timed / seconds / C,
                steps ? double(accepted) / steps : 0.0, steps ? double(timed) / steps : 1.0, seconds);
    if (profile) {
        const double ms = propose_ms + verify_ms;
        const double pct = ms > 0 ? 100.0 / ms : 0.0;
        // Decode bypasses both timed calls, so only draft pairs contribute here.
        if (propose_steps != verify_steps) return false;
        std::printf("  [DFlash-2 PROF C=%u] propose=%.2fms (%.1f%%) verify=%.2fms (%.1f%%) steps=%u\n",
                    C, propose_ms, propose_ms * pct, verify_ms, verify_ms * pct, propose_steps);
        if (adaptive_active) {
            const double ver_eff = total_ver_rows
                ? 100.0 * double(accepted + verify_slot_steps) / double(total_ver_rows) : 100.0;
            std::printf("  [DFlash-2 ADAPT C=%u] avg_prop_k=%.2f avg_ver_k=%.2f ver_eff=%.1f%% bypass_steps=%u\n",
                        C, prop_slot_steps ? double(total_prop_k) / prop_slot_steps : 0.0,
                        verify_slot_steps ? double(total_ver_k) / verify_slot_steps : 0.0, ver_eff, bypass_steps);
        }
    }
    return driver.post_seal_alloc_calls() == 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <checkpoint_dir> <oracle_bin> [w4a8|bf16|fitq10|fitq20] [bench_iters] [draft_dir_or_fitq] [--draft-oracle] [dflash2_oracle_bin]\n", argv[0]);
        return 2;
    }
    const std::string ckpt = argv[1];
    const std::string oracle_path = argv[2];
    const std::string mode_str = argc >= 4 ? argv[3] : "w4a8";
    const bool bf16 = mode_str == "bf16" || mode_str == "BF16";
    const bool fitq10_mode = mode_str == "fitq10" || mode_str == "FITQ10";
    const bool fitq20_mode = mode_str == "fitq20" || mode_str == "FITQ20";
    const bool fitq_mode = fitq10_mode || fitq20_mode;
    if (!bf16 && !fitq_mode && mode_str != "w4a8" && mode_str != "W4A8") {
        std::fprintf(stderr, "Unsupported mode: %s (expected w4a8, bf16, fitq10 or fitq20)\n", mode_str.c_str());
        return 2;
    }
    const int bench_iters = argc >= 5 ? std::atoi(argv[4]) : 50;

    const bool skip_parity = env_flag("HDLAB_TEST_SKIP_PARITY");
    const bool skip_prefill = env_flag("HDLAB_TEST_SKIP_PREFILL");
    glimmer15::TraceHooks hooks, draft_hooks;
    glimmer15::DriverOptions opts;
    opts.checkpoint_dir = ckpt;
    opts.exec_mode = ExecMode::Fast;
    opts.int4_mode = qlinear::Int4Mode::W4A8;
    opts.prefer_env_int4_mode = false;
    opts.trace = skip_parity ? nullptr : &hooks;
    if (argc >= 6) {
        opts.draft_dir = argv[5];
        opts.draft_enabled = true;
        if (argc >= 7) opts.draft_trace = &draft_hooks;
    }

    std::vector<uint32_t> batches, draft_conc;
    if (!env_list("HDLAB_TEST_BATCHES", batches) ||
        (opts.draft_enabled && !env_list("HDLAB_TEST_DRAFT_CONC", draft_conc))) return 2;
    const bool run_draft = opts.draft_enabled;

    const bool need_prompt = !skip_parity || run_draft;
    std::map<std::string, OracleTensor> oracle;
    if (run_draft && skip_parity && oracle_path == "-") {
        // Self-consistency needs only a reproducible prefix.
        oracle["prompt_ids"].i32 = {200000, 123, 456, 789, 1011, 1213, 1415, 1617};
    } else if (need_prompt) oracle = load_oracle(oracle_path);
    if ((need_prompt && (!oracle.count("prompt_ids") || oracle.at("prompt_ids").i32.empty())) ||
        (!skip_parity && (!oracle.count("greedy8_ids") || oracle.at("greedy8_ids").i32.size() != 8 ||
                          !oracle.count("top32_ids") || oracle.at("top32_ids").i32.empty() ||
                          !oracle.count("final_logits") || oracle.at("final_logits").f32.empty()))) {
        std::fprintf(stderr, "Failed to load oracle: %s\n", oracle_path.c_str());
        return 2;
    }

    std::map<std::string, OracleTensor> draft_ref;
    if (run_draft && argc >= 7) {
        const int index = std::string_view(argv[6]) == "--draft-oracle" ? 7 : 6;
        if (argc <= index) return 2;
        draft_ref = load_oracle(argv[index]);
        if (draft_ref.empty()) {
            std::fprintf(stderr, "Failed to load DFlash-2 oracle: %s\n", argv[index]);
            return 2;
        }
    }
    hooks.on_tensor = [&](const char* tag, const void* dev_ptr, uint64_t count, bool is_fp32) {
        auto it = oracle.find(tag);
        if (it == oracle.end()) return;
        std::vector<float> got(count);
        if (is_fp32) {
            cudaMemcpy(got.data(), dev_ptr, count * 4, cudaMemcpyDeviceToHost);
        } else {
            std::vector<uint16_t> tmp(count);
            cudaMemcpy(tmp.data(), dev_ptr, count * 2, cudaMemcpyDeviceToHost);
            for (uint64_t i = 0; i < count; ++i) got[i] = std::bit_cast<float>(uint32_t(tmp[i]) << 16);
        }
        double c = cosine_sim(got, it->second.f32);
        double md = max_abs_diff(got, it->second.f32);
        std::printf("  [TRACE] %-14s cos=%.8f max_abs=%.6f (n=%llu)\n",
                    tag, c, md, static_cast<unsigned long long>(count));
        std::fflush(stdout);
    };

#ifdef _WIN32
    opts.on_arena_ready = [](const char* stage, uint64_t guard) {
        size_t available{};
        log_memory(stage, guard, available);
    };
    const char* loading = std::getenv("CUDA_MODULE_LOADING");
    std::printf("CUDA_MODULE_LOADING=%s (verify Prefer No Sysmem Fallback in driver settings)\n",
                loading ? loading : "default");
#endif
    glimmer15::Driver drv(opts);
    auto open = abi::record<OpenC>();
    open.generation = 1;
    open.device_count = 1;
    int32_t dev_id = 0;
    open.device_ids = &dev_id;
    DeviceC dev_info = abi::record<DeviceC>();
    ProbeC probe = abi::record<ProbeC>();
    probe.device_capacity = 1;
    probe.devices = &dev_info;
    auto g = abi::record<GroupC>();

    size_t available{}, sealed_free{}, bench_free{};
    if (cudaSetDevice(dev_id) != cudaSuccess || !log_memory("before_probe", 0, available)) return 1;
    auto st = drv.probe(open, g, probe);
    if (st.code) { std::fprintf(stderr, "probe failed: %s\n", st.message); return 1; }
    if (!log_memory("after_probe", 0, available)) return 1;
    if (bf16 && drv.config().quant_kind != qlinear::QuantKind::Bf16) {
        std::fprintf(stderr, "bf16 requires a BF16 checkpoint\n");
        return 1;
    }
    const bool fitq = drv.config().quant_kind == qlinear::QuantKind::Fitq10 ||
                      drv.config().quant_kind == qlinear::QuantKind::Fitq20;
    if ((fitq10_mode && drv.config().quant_kind != qlinear::QuantKind::Fitq10) ||
        (fitq20_mode && drv.config().quant_kind != qlinear::QuantKind::Fitq20)) {
        std::fprintf(stderr, "%s requires a matching FITQ checkpoint\n", mode_str.c_str());
        return 1;
    }
    const char* qname = drv.config().quant_kind == qlinear::QuantKind::Bf16 ? "BF16" :
                        (drv.config().quant_kind == qlinear::QuantKind::Fitq10 ? "fitq10" :
                         (drv.config().quant_kind == qlinear::QuantKind::Fitq20 ? "fitq20" : "fractional_q4"));
    std::printf("Probe OK: sm=%u total=%.2f GiB avail=%.2f GiB quant=%s host_embed=%d mode=%s\n",
                dev_info.sm_count, dev_info.total_bytes / 1073741824.0, dev_info.available_bytes / 1073741824.0,
                qname, drv.host_embed() ? 1 : 0, mode_str.c_str());

    const bool small_vram = dev_info.total_bytes <= (20ull << 30);
    auto ac = abi::record<ArenaConfigC>();
    ac.n_active = small_vram ? 4 : 16;
    if (opts.draft_enabled) {
        ac.draft_mask = 8;
        ac.max_k = 15;
        ac.n_verify_cap = 8;
    }
    ac.n_pm = 1;
    ac.n_transit = 1;
    ac.chunk_tokens = small_vram ? 512 : 1024;
    ac.logits_rows = opts.draft_enabled ? 128 : small_vram ? 8 : fitq ? 16 : 64;
    uint32_t guard_mib = 512;
    if (fitq && run_draft && small_vram) {
        const bool compact = dev_info.total_bytes <= (12ull << 30);
        ac.n_active = compact ? 2 : 4;
        ac.n_verify_cap = ac.n_active;
        ac.logits_rows = ac.n_active * 16;
        ac.chunk_tokens = compact ? 128 : 256;
        if (compact) guard_mib = 256;
    }
    if (!env_u32("HDLAB_TEST_N_ACTIVE", ac.n_active) ||
        !env_u32("HDLAB_TEST_N_PM", ac.n_pm) ||
        !env_u32("HDLAB_TEST_N_TRANSIT", ac.n_transit) ||
        !env_u32("HDLAB_TEST_GUARD_MIB", guard_mib) ||
        !env_u32("HDLAB_TEST_CHUNK", ac.chunk_tokens) ||
        !env_u32("HDLAB_TEST_LOGITS_ROWS", ac.logits_rows) ||
        (opts.draft_enabled && !env_u32("HDLAB_TEST_N_VERIFY_CAP", ac.n_verify_cap))) return 2;
    ac.guard_bytes = uint64_t(guard_mib) << 20;
    if (uint64_t(ac.n_active) + ac.n_pm + ac.n_transit > UINT32_MAX) {
        std::fprintf(stderr, "Resident slot count overflows uint32\n");
        return 2;
    }
    const uint32_t max_slots = ac.n_active + ac.n_pm + ac.n_transit;

    RankCapsC rc = abi::record<RankCapsC>();
    ArenaLayoutC layout = abi::record<ArenaLayoutC>();
    layout.rank_capacity = 1;
    layout.ranks = &rc;

    auto caps = abi::record<ModelCapsC>();
    auto quoted = abi::record<RankCapsC>();
    caps.rank_capacity = 1;
    caps.ranks = &quoted;
    st = drv.query(g, ac, caps);
    if (st.code) { std::fprintf(stderr, "query failed: %s\n", st.message); return 1; }
    auto t_load0 = std::chrono::steady_clock::now();
    st = drv.init(g, ac, caps.layout_id, layout);
    if (st.code) { std::fprintf(stderr, "init failed: %s\n", st.message); return 1; }
    const auto& cfg = drv.config();
    if (fitq && quoted.W != rc.W) {
        std::fprintf(stderr, "FITQ10 weight capacity mismatch between probe and init\n");
        return 1;
    }
    // Match the driver's minimum allocation and its default for a zero request.
    const uint32_t chunk_rows = std::max(32u, ac.chunk_tokens ? ac.chunk_tokens : 1024u);
    const bool bf16_kv = drv.kv_format() == KvFormat::Bf16;
    const uint64_t tokens = uint64_t(cfg.sliding_window) + chunk_rows - 1u;
    const uint64_t capacity = bf16_kv ? tokens : ((tokens + 63) / 64) * 64;
    const uint64_t vector_bytes = bf16_kv ? cfg.head_dim * 2 : cfg.head_dim + sizeof(float);
    const uint64_t pair_bytes = 2 * cfg.num_key_value_heads * vector_bytes;
    const uint64_t ring = cfg.num_sliding_layers * capacity * pair_bytes;
    const uint64_t page = cfg.num_global_layers * 64 * pair_bytes;
    const uint64_t slot = (ring + 255) & ~255ull;
    const uint64_t assistant = drv.draft_layer_count() * 2ull * 8 * 2064 * vector_bytes;
    if (bf16_kv != env_flag("HDLAB_GLIMMER_KV_BF16") || layout.layout_id != caps.layout_id ||
        quoted.page_bytes != page || rc.page_bytes != page || caps.bundle_page_bytes[0] != page ||
        quoted.kv_bytes_per_token * 64 != page || rc.kv_bytes_per_token * 64 != page ||
        rc.P != rc.page_count * page || quoted.S_slot != ring || rc.S_slot != ring || quoted.S != rc.S ||
        caps.bundle_state_bytes[0] != 256 + slot + assistant || rc.S != slot * max_slots) {
        std::fprintf(stderr, "KV format, page or resident slot accounting mismatch\n");
        return 1;
    }
    st = drv.seal(g);
    if (st.code) { std::fprintf(stderr, "seal failed: %s\n", st.message); return 1; }
    if (!log_memory("after_init_seal", ac.guard_bytes, sealed_free)) return 1;
    AllocationCheck guard;
    guard.arm();
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("Init+Seal OK in %.2fs: W=%.2f MiB F=%.2f MiB C=%.2f MiB S_slot=%.2f MiB kv_pages=%llu (%llu tok)\n",
                load_s, rc.W / 1048576.0, rc.F / 1048576.0, rc.C / 1048576.0,
                rc.S_slot / 1048576.0, (unsigned long long)rc.page_count, (unsigned long long)(rc.page_count * 64u));

    const auto& pids = oracle["prompt_ids"].i32;
    std::string err;
    int matches = 0;
    double lcos = 0.0;
    if (!skip_parity) {
        // 1) Prefill prompt parity check
        const auto& expected_g8 = oracle.at("greedy8_ids").i32;
        const auto& expected_top = oracle.at("top32_ids").i32;
        const uint32_t P = uint32_t(pids.size());
        int32_t next_id = -1;
        std::vector<float> logits(drv.config().vocab_size);
        std::printf("Running prefill parity (P=%u)...\n", P);
        if (!prefill(drv, pids, chunk_rows, &next_id, logits.data(), err)) {
            std::fprintf(stderr, "forward_raw prefill failed: %s\n", err.c_str());
            return 1;
        }
        lcos = cosine_sim(logits, oracle.at("final_logits").f32);
        // Print top-5
        std::vector<int32_t> idx(logits.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = int32_t(i);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int32_t a, int32_t b){ return logits[a] > logits[b]; });
        std::printf("Logits cosine=%.8f  got_top5=[(%d,%.4f),(%d,%.4f),(%d,%.4f),(%d,%.4f),(%d,%.4f)]  ref_top1=%d\n",
                    lcos, idx[0], logits[idx[0]], idx[1], logits[idx[1]], idx[2], logits[idx[2]],
                    idx[3], logits[idx[3]], idx[4], logits[idx[4]], expected_top[0]);

        // 2) Greedy 8-token decode parity (disable trace during decode loop)
        hooks.on_tensor = nullptr;
        std::vector<int32_t> gen;
        gen.push_back(next_id);
        uint32_t cur_pos = P;
        int32_t cur_tok = next_id;
        for (int step = 1; step < 8; ++step) {
            uint32_t s0 = 0;
            if (!drv.forward_raw(&cur_tok, &cur_pos, &s0, 1, false, &next_id, nullptr, &err)) {
                std::fprintf(stderr, "decode step %d failed: %s\n", step, err.c_str());
                return 1;
            }
            gen.push_back(next_id);
            cur_tok = next_id;
            ++cur_pos;
        }
        std::printf("Greedy8 got: [");
        for (size_t i = 0; i < gen.size(); ++i) {
            std::printf("%s%d", i ? "," : "", gen[i]);
            if (i < expected_g8.size() && gen[i] == expected_g8[i]) ++matches;
        }
        std::printf("]\nGreedy8 ref: [");
        for (size_t i = 0; i < expected_g8.size(); ++i) std::printf("%s%d", i ? "," : "", expected_g8[i]);
        std::printf("] (%d/8 match)\n", matches);
    }

    if (run_draft) {
        auto it = draft_ref.find("prompt_ids");
        const auto& prompt = it == draft_ref.end() ? pids : it->second.i32;
        if (!test_chain(drv, g, caps.layout_id, prompt, draft_hooks, draft_ref, chunk_rows)) {
            std::fprintf(stderr, "DFlash-2 verification failed\n");
            return 1;
        }
        const uint32_t stride = uint32_t(rc.page_count / max_slots);
        const uint32_t verify_slots = ac.n_verify_cap ? std::min(max_slots, ac.n_verify_cap) : max_slots;
        const uint32_t logits = std::max(ac.logits_rows ? ac.logits_rows : 32u,
                                         uint32_t(std::min<uint64_t>(chunk_rows, uint64_t(verify_slots) * 16)));
        if (draft_conc.empty()) draft_conc = {1, 2, 4, 8};
        for (uint32_t C : draft_conc) {
            if (!test_chain_concurrent(drv, g, caps.layout_id, prompt, C, stride, max_slots, chunk_rows,
                                       logits, verify_slots)) {
                std::fprintf(stderr, "DFlash-2 C=%u verification failed\n", C);
                return 1;
            }
        }
    }

    const bool do_prof = env_flag("HDLAB_GLIMMER_PROFILE");
    auto print_prof = [&](const char* label) {
        if (!do_prof) return;
        const auto pf = drv.profile();
        if (!pf.steps) return;
        const double inv = 1.0 / double(pf.steps);
        const double e = pf.embed_h2d_ms * inv, na = pf.norms_act_ms * inv, cv = pf.conv_bf16_f32_ms * inv;
        const double qk = pf.qkvg_ms * inv, at = pf.qk_rope_attn_ms * inv, op = pf.o_proj_ms * inv;
        const double gu = pf.mlp_gu_ms * inv, dn = pf.mlp_down_ms * inv, lh = pf.lm_head_ms * inv;
        const double sum_gpu = e + na + cv + qk + at + op + gu + dn + lh;
        const double wall = pf.wall_ms * inv;
        const double gap = wall - sum_gpu;
        auto pr = [&](const char* n, double v) {
            std::printf("    %-16s %7.3f ms (%5.1f%%)\n", n, v, wall > 0 ? 100.0 * v / wall : 0.0);
        };
        std::printf("  [PROFILE %s, steps=%llu, wall=%.3f ms, gpu_sum=%.3f ms]\n",
                    label, (unsigned long long)pf.steps, wall, sum_gpu);
        pr("embed_h2d", e); pr("norms_act", na); pr("conv_bf16_f32", cv);
        pr("qkvg", qk); pr("qk_rope_attn", at); pr("o_proj", op);
        pr("mlp_gu", gu); pr("mlp_down", dn); pr("lm_head", lh); pr("host_launch_gap", gap);
        std::fflush(stdout);
    };
    // Keep failed launches out of the timing results.
    bool bench_ok = true;
    const bool distinct_slots = fitq || !batches.empty();
    auto bench_batch = [&](uint32_t B, int warmup, int iters, const char* label) {
        if (!B || (distinct_slots && B > max_slots) || B > ac.logits_rows || B > chunk_rows) {
            std::printf("[SKIP] B=%u (min=1 max_slots=%u logits_rows=%u)\n",
                        B, max_slots, ac.logits_rows);
            return true;
        }
        std::vector<int32_t> bt(B, 100);
        std::vector<uint32_t> bp(B, 128), bs(B);
        std::vector<int32_t> bo(B);
        // Only the default sweep models 16 consecutive verify rows per user.
        const uint32_t span = !distinct_slots && B > ac.n_active ? 16u : 1u;
        for (uint32_t i = 0; i < B; ++i) bs[i] = i / span;
        for (int i = 0; i < warmup; ++i) {
            for (uint32_t j = 0; j < B; ++j) bp[j] = 128 + i + j % span;
            if (!drv.forward_raw(bt.data(), bp.data(), bs.data(), B, true, bo.data(), nullptr, &err)) {
                std::fprintf(stderr, "bench %s failed: %s\n", label, err.c_str());
                return false;
            }
        }
        drv.reset_profile();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            for (uint32_t j = 0; j < B; ++j) bp[j] = 200 + i + j % span;
            if (!drv.forward_raw(bt.data(), bp.data(), bs.data(), B, true, bo.data(), nullptr, &err)) return false;
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double ms = (s * 1000.0) / iters;
        if (distinct_slots) {
            std::printf("  [BENCH] %-12s B=%-4u  %.3f ms/step  total=%.2f tok/s  per_user=%.2f tok/s\n",
                        label, B, ms, double(B) * iters / s, double(iters) / s);
        } else {
            std::printf("  [BENCH] %-12s B=%-4u  %.3f ms/step  %.2f tok/s\n", label, B, ms, (B * iters) / s);
        }
        char lbl[32]; std::snprintf(lbl, sizeof(lbl), "B=%u", B); print_prof(lbl);
        return true;
    };
    auto bench_prefill = [&](uint32_t plen, int warmup, int iters) {
        std::vector<int32_t> pt(plen, 100);
        std::vector<uint32_t> pp(plen), ps(plen, 0);
        int32_t bo = 0;
        for (uint32_t i = 0; i < plen; ++i) pp[i] = i;
        for (int i = 0; i < warmup; ++i)
            if (!drv.forward_raw(pt.data(), pp.data(), ps.data(), plen, false, &bo, nullptr, &err)) return false;
        drv.reset_profile();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            if (!drv.forward_raw(pt.data(), pp.data(), ps.data(), plen, false, &bo, nullptr, &err)) return false;
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  [BENCH] %-12s P=%-4u  %.2f ms TTFT  %.1f tok/s\n", "prefill", plen, (s * 1000.0) / iters, (plen * iters) / s);
        char lbl[32]; std::snprintf(lbl, sizeof(lbl), "P=%u", plen); print_prof(lbl);
        return true;
    };
    if (bench_iters > 0) {
        if (batches.empty() && fitq) {
            batches = {1};
            const uint32_t limit = std::min(max_slots, ac.logits_rows);
            if (limit >= 4) batches.push_back(limit >= 8 ? 8 : 4);
            if (limit >= 16) batches.push_back(16);
        } else if (batches.empty()) batches = {1, 8, 16, 32, 64};
        for (uint32_t B : batches) {
            const int iters = B == 1 ? bench_iters : std::max(5, bench_iters / 2);
            bench_ok = bench_batch(B, B == 1 ? 5 : 3, iters, "decode");
            if (!bench_ok) break;
        }
        if (bench_ok && !skip_prefill) {
            bench_ok = bench_prefill(std::min(chunk_rows, 512u), 2, 5);
            if (bench_ok && chunk_rows >= 1024) bench_ok = bench_prefill(1024, 2, 5);
        }
        if (!bench_ok) std::fprintf(stderr, "benchmark forward failed: %s\n", err.c_str());
    }
    const auto calls = std::max(guard.finish(), drv.post_seal_alloc_calls());
    if (!log_memory("after_bench", ac.guard_bytes, bench_free)) return 1;
    std::printf("post_seal delta_bytes=%lld (positive means less free memory)\n",
                static_cast<long long>(sealed_free) - static_cast<long long>(bench_free));
    std::printf("post_seal_alloc_calls=%llu\n", static_cast<unsigned long long>(calls));
    drv.shutdown(g);
    return !calls && bench_ok && (skip_parity || (matches == 8 && lcos >= 0.997)) ? 0 : 1;
}
