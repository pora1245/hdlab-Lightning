#include "dsv41_stage5a_fixture.hpp"
#include "comm/collective.hpp"
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include "models/deepseek_v41_flash/dsv41_weights.hpp"
#include "models/deepseek_v41_flash/dsv41_kernels.cuh"
#include <random>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

using namespace hdlab::dsv41;
namespace {
void require(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(what);
}
enum Mode { Host, Fused, Graph, Split, Overlap, FastMla, AsyncEngram, BatchIndex, FusedMhc, Combined };
constexpr const char *keys[]{"HOST_EMBED", "FUSED_PATH", "CUDA_GRAPH", "ATTN_MODE", "OVERLAP_SHARED",
                             "FAST_MLA", "ASYNC_ENGRAM_L1", "BATCH_INDEX", "FUSED_MHC", "ALL"};
struct Measurement {
    std::string label;
    Output output;
    double ms;
    int logit_rows = -1; // By default, one per returned target token.
};
struct Run {
    std::array<long long, 3> bytes{};
    std::vector<Measurement> samples;
};
std::array<long long, 3> usage() {
    std::array<long long, 3> bytes{};
    for (int i = 0; i < 3; ++i) {
        size_t free, total;
        check(cudaSetDevice(i));
        check(cudaMemGetInfo(&free, &total));
        bytes[i] = total - free;
    }
    return bytes;
}
bool exact(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}
double rel_l2(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), "logit size mismatch");
    double err = 0, norm = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        double v = a[j], d = v - b[j];
        err += d * d;
        norm += v * v;
    }
    return err == 0 ? 0 : std::sqrt(err / norm);
}
double cos_sim(std::span<const float> a, std::span<const float> b) {
    require(a.size() == b.size(), "logit size mismatch");
    double dot = 0, aa = 0, bb = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        double x = a[j], y = b[j];
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    return dot / std::sqrt(aa * bb);
}
void check_cross_m(const char *label, std::span<const float> reference, const Output &output) {
    double rel = rel_l2(reference, output.logits);
    double cosine = cos_sim(reference, output.logits);
    printf("%s rel_l2=%.17g cos_sim=%.17g\n", label, rel, cosine);
    if (rel > 0) {
        constexpr size_t vocab = 129280;
        double max_rel = 0;
        size_t max_row = 0;
        for (size_t row = 0; row < reference.size() / vocab; ++row) {
            double row_rel = rel_l2(reference.subspan(row * vocab, vocab),
                                    std::span(output.logits).subspan(row * vocab, vocab));
            if (row_rel > max_rel) {
                max_rel = row_rel;
                max_row = row;
            }
        }
        printf("%s max row rel_l2=%.17g row=%zu\n", label, max_rel, max_row);
    }
    fflush(stdout);
    require(rel < 0.01 || cosine > 0.999, "cross-M logit drift");
}
void verify_replay(Engine &engine, std::span<const int> prefix, int expected, Run &run) {
    auto step = [&](Phase phase, int slot, std::span<const int> ids) {
        Request request{slot, ids, {}, phase == Phase::Prefill};
        return engine.step(phase, {&request, 1}, phase != Phase::Prefill).front();
    };
    // Generate five greedy drafts so Verify must return all six predictions.
    int anchor = step(Phase::Prefill, 0, prefix).token;
    std::vector<int> chain{anchor}, tokens;
    std::vector<float> logits;
    for (int i = 0; i < 6; ++i) {
        auto out = step(Phase::Target, 0, {&chain.back(), 1});
        require(out.graph_launches == (i ? expected : 0), "single-slot graph warmup/replay");
        require(out.logits.size() == 129280, "missing sequential logits");
        tokens.push_back(out.token);
        logits.insert(logits.end(), out.logits.begin(), out.logits.end());
        if (i < 5)
            chain.push_back(out.token);
    }
    auto next = step(Phase::Target, 0, {&tokens.back(), 1});
    step(Phase::Prefill, 0, prefix);
    step(Phase::Prefill, 1, prefix);
    auto verified = step(Phase::Verify, 0, chain);
    require(!verified.graph_launches && verified.matched == 5 && verified.tokens == tokens,
            "Verify vs sequential tokens");
    check_cross_m("Verify M=6 vs sequential M=1", logits, verified);
    if (expected == 3) {
        for (int slot : {1, 0}) {
            step(Phase::Prefill, slot, prefix);
            auto repeat = step(Phase::Verify, slot, chain);
            require(repeat.graph_launches == 3 && repeat.matched == 5 && repeat.tokens == tokens,
                    "fixed-width Verify graph capture/replay");
            check_cross_m("Verify graph vs eager", verified.logits, repeat);
        }
        step(Phase::Prefill, 1, prefix);
    }
    run.samples.push_back({"Verify M=6", std::move(verified), 0});

    auto after = step(Phase::Target, 0, {&tokens.back(), 1});
    require(after.graph_launches == expected && after.token == next.token,
            "decode after Verify");
    check_cross_m("decode after Verify", next.logits, after);
    // Reuse the same graph on a different slot still at the original prefix.
    auto other = step(Phase::Target, 1, {&anchor, 1});
    require(other.graph_launches == expected && other.token == tokens.front() &&
                other.logits.size() == 129280 &&
                !std::memcmp(other.logits.data(), logits.data(), 129280 * sizeof(float)),
            "decode replay on slot 1");

    // Slot 1 has already consumed the anchor. Check different starts and lengths
    // in one batch, including the second slot's offset into the packed logits.
    step(Phase::Prefill, 0, prefix);
    Request pair[]{{0, chain}, {1, std::span(chain).subspan(1, 2)}};
    auto batch = engine.step(Phase::Verify, pair, true);
    require(batch.size() == 2 && batch[0].matched == 5 && batch[0].tokens == tokens &&
                batch[1].matched == 1 && batch[1].tokens == std::vector<int>{tokens[1], tokens[2]},
            "two-slot Verify tokens");
    check_cross_m("two-slot Verify slot 0", logits, batch[0]);
    check_cross_m("two-slot Verify slot 1", std::span(logits).subspan(129280, 2 * 129280), batch[1]);
    for (int i = 0; i < 2; ++i)
        run.samples.push_back({"two-slot Verify slot " + std::to_string(i), std::move(batch[i]), 0});
}
// Compare raw ring bytes, positions and selected IDs before MLA can mask differences.
void batch_index_kernel() {
    constexpr int m = 4, page = 64, pages = 257, width = 16385, kv_pages = pages + 1;
    constexpr int ring_bytes = m * Window::slots * Window::bytes, bytes = 1 << 20;
    int slots[m]{2, 0, 3, 1}, starts[m]{0, 1, 1026, 2 * width - 1};
    std::mt19937 rng(73);
    std::vector<uint8_t> packed(m * Window::bytes), keys(m * pages * page * 68, 127);
    for (auto &v : packed)
        v = uint8_t(rng());
    for (int p = 0; p < m * pages; ++p)
        for (int j = 0; j < page * 64; ++j)
            keys[p * page * 68 + j] = uint8_t(rng());
    std::vector<BFloat> query(m * 4096);
    for (auto &v : query)
        v = BFloat((int(rng() % 257) - 128) / 128.f);
    std::vector<float> weights(m * 32, 1.f);
    std::vector<int> map(pages);
    std::iota(map.begin(), map.end(), 0);
    for (int rank = 0; rank < 3; ++rank) {
        check(cudaSetDevice(rank));
        Memory mem;
        auto same = [](const void *ref, const void *got, size_t size, const char *what) {
            std::vector<uint8_t> a(size), b(size);
            check(cudaMemcpy(a.data(), ref, size, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(), got, size, cudaMemcpyDeviceToHost));
            require(a == b, what);
        };
        auto ds = mem.get<int>(m, slots), dp = mem.get<int>(m, starts);
        auto src = mem.get<uint8_t>(packed.size(), packed.data());
        auto ring = mem.get<uint8_t>(ring_bytes), ref_ring = mem.get<uint8_t>(ring_bytes);
        auto ids = mem.get<int>(m * 128), ref_ids = mem.get<int>(m * 128);
        check(cudaMemset(ring, 0, ring_bytes));
        check(cudaMemset(ref_ring, 0, ring_bytes));
        require(!batched_prepare_window(src, ring, ids, ds, dp, m, nullptr), "batch window");
        for (int r = 0; r < m; ++r) {
            int offset = slots[r] * Window::slots;
            Window window{ref_ring + offset * Window::bytes, starts[r]};
            uint8_t *view{};
            require(!window.prepare(src + r * Window::bytes, 1, nullptr, view, ref_ids + r * 128,
                                    nullptr, offset), "reference window");
        }
        same(ref_ring, ring, ring_bytes, "ring bit mismatch");
        same(ref_ids, ids, m * 128 * sizeof(int), "window ID mismatch");

        auto q = mem.get<BFloat>(query.size(), query.data());
        auto w = mem.get<float>(weights.size(), weights.data());
        auto data = mem.get<uint8_t>(keys.size(), keys.data()), ws = mem.get<uint8_t>(bytes);
        auto pt = mem.get<int>(pages, map.data()), table = mem.get<int>(m * pages);
        auto visible = mem.get<int>(m), offsets = mem.get<int>(m);
        auto top = mem.get<int>(m * 512), ref_top = mem.get<int>(m * 512);
        auto blocks = mem.get<int>(m * 2048), ref_blocks = mem.get<int>(m * 2048);
        for (int limit : {0, width}) {
            int lens[m]{};
            for (int r = 0; r < m; ++r)
                lens[r] = std::min(limit, (starts[r] + 1) / 2);
            auto ref_visible = mem.get<int>(m, lens);
            for (bool masked : {false, true}) {
                for (int r = 0; r < m; ++r) {
                    Pages cache{data + slots[r] * pages * page * 68, pt, page, pages};
                    auto row = ref_blocks + r * 2048;
                    Selection selection{ref_top + r * 512, masked ? nullptr : row, masked ? row : nullptr,
                                        slots[r] * kv_pages * page};
                    require(!index_select(q + r * 4096, w + r * 32, cache, ref_visible + r, 1, lens[r],
                                          selection, ws, bytes, nullptr), "reference index");
                }
                require(!index_select_batched(q, w, data, m * pages, page, pages, kv_pages, ds,
                                              BatchLengths{dp, 2, visible}, m, limit, top,
                                              masked ? nullptr : blocks, masked ? blocks : nullptr,
                                              table, offsets, ws, bytes, nullptr), "batch index");
                same(ref_top, top, m * 512 * sizeof(int), "top ID mismatch");
                same(ref_blocks, blocks, m * 2048 * sizeof(int), "candidate mismatch");
            }
        }
        printf("batch_index_kernel rank=%d bit_diff=0\n", rank);
    }
}
// Synthetic paged cache, with independent slots and wrapped window IDs. No model files required.
void fast_mla_kernel() {
    constexpr int slots = 16, win = Window::slots, width = 128, rows = slots * win;
    constexpr int workspace_bytes = 8 << 20;
    std::mt19937 rng(41);
    auto sample = [&] { return BFloat((int(rng() % 257) - 128) / 128.f); };
    std::vector<BFloat> query(slots * 32768);
    std::generate(query.begin(), query.end(), sample);
    std::vector<uint8_t> ring(rows * 584), pages(slots * width * 384);
    for (int r = 0; r < rows; ++r) {
        auto token = ring.data() + r * 584;
        for (int j = 0; j < 512; ++j)
            token[j] = (rng() & 128) | (rng() % 66);
        for (int j = 0; j < 16; ++j)
            token[512 + j] = 125 + rng() % 4;
    }
    for (int r = 0; r < slots * width; ++r) {
        auto page = pages.data() + (r / 64) * 64 * 384;
        auto token = page + (r % 64) * 352;
        for (int j = 0; j < 224; ++j)
            token[j] = uint8_t(rng());
        for (int j = 0; j < 64; ++j) {
            auto v = sample();
            std::memcpy(token + 224 + 2 * j, &v, 2);
        }
        for (int j = 0; j < 28; ++j)
            page[64 * 352 + (r % 64) * 32 + j] = 32 + rng() % 12;
    }
    std::vector<int> main_ids(slots * 128), main_ptr(slots + 1), extra_ptr(slots + 1), positions(slots);
    std::array<float, 64> sink{};
    for (int h = 0; h < 64; ++h)
        sink[h] = h * 0.1f;
    for (int r = 0; r <= slots; ++r) {
        main_ptr[r] = r * 128;
        extra_ptr[r] = r * 512;
    }
    std::vector<std::vector<BFloat>> golden;
    for (int rank = 0; rank < 3; ++rank) {
        check(cudaSetDevice(rank));
        Memory mem;
        auto upload = [&]<class T>(const std::vector<T> &v) { return mem.get<T>(v.size(), v.data()); };
        auto q = upload(query), ref = mem.get<BFloat>(query.size()), out = mem.get<BFloat>(query.size());
        auto main = upload(ring), extra = upload(pages), ws = mem.get<uint8_t>(workspace_bytes);
        auto mp = upload(main_ptr), ep = upload(extra_ptr);
        auto bias = mem.get<float>(64, sink.data()), table = mem.get<float>(512 * 64);
        require(!rope_tables(mem.get<float>(512 * 64), table, 512, nullptr), "rope tables");
        int map[]{0, 1};
        auto pt = mem.get<int>(2, map);
        MlaScratch scratch{mem.get<BFloat>((rows + width) * 512), mem.get<int>(640), mem.get<int>(2)};
        size_t test = 0;
        for (int start : {200, 0, 1, 10, 64}) {
            for (int r = 0; r < slots; ++r) {
                int pos = positions[r] = start == 200 ? start + r * 13 : start;
                for (int j = 0; j < 128; ++j) {
                    int id = std::max(0, pos - 127) + j;
                    main_ids[r * 128 + j] = id > pos ? -1 : r * win + id % win;
                }
            }
            auto ids = upload(main_ids), pos = upload(positions);
            for (int m : {1, 4, 6, 16})
                for (int pattern : {0, 1, 2}) {
                    if (m == 1 && pattern == 2) continue;
                    std::vector<int> top(m * 512, -1), dense_top(m * 512, -1), lengths(m);
                    for (int r = 0; r < m; ++r) {
                        lengths[r] = pattern == 1 || (pattern == 2 && r % 2) ? width - r : 0;
                        for (int j = 0; j < lengths[r]; ++j) {
                            top[r * 512 + j] = r * width + j;
                            dense_top[r * 512 + j] = rows + j;
                        }
                    }
                    auto indices = upload(top), dense_ids = upload(dense_top), lens = upload(lengths);
                    for (auto sink_ptr : {static_cast<float *>(nullptr), bias}) {
                        for (int r = 0; r < m; ++r) {
                            Pages cache{extra + r * width * 384, pt, 64, 2};
                            require(!sparse_attention(q + r * 32768, main, rows, ids + r * 128, cache, lens + r,
                                                      lengths[r], dense_ids + r * 512, sink_ptr, scratch,
                                                      ref + r * 32768, 1, nullptr), "reference MLA");
                        }
                        require(!rotate(ref, m, 64, 512, pos, table, true, nullptr), "inverse RoPE");
                        auto launch = [&](int bytes) {
                            return dsv41_mla64_decode_fast(reinterpret_cast<uint16_t *>(q), main, ids, mp,
                                                           extra, indices, ep, sink_ptr,
                                                           reinterpret_cast<uint16_t *>(out), m, rows,
                                                           slots * width, pattern != 0, pos, table, ws, bytes, nullptr);
                        };
                        require(launch(0) == -1 && !launch(workspace_bytes), "fast MLA workspace or launch");
                        std::vector<BFloat> expected(m * 32768), actual(m * 32768);
                        size_t bytes = actual.size() * sizeof(BFloat);
                        check(cudaMemcpy(expected.data(), ref, bytes, cudaMemcpyDeviceToHost));
                        check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
                        double err = 0, norm = 0;
                        for (size_t j = 0; j < actual.size(); ++j) {
                            double x = float(expected[j]), d = x - float(actual[j]);
                            err += d * d;
                            norm += x * x;
                        }
                        double rel = std::sqrt(err / norm);
                        printf("fast_mla_kernel rank=%d M=%d pos=%d extra=%d mixed=%d sink=%d rel_l2=%.9g\n",
                               rank, m, positions[0], pattern != 0, pattern == 2, sink_ptr != nullptr, rel);
                        require(norm > 0 && rel < 3e-3, "fast MLA drift");
                        if (!rank)
                            golden.push_back(std::move(actual));
                        else
                            require(!std::memcmp(golden.at(test).data(), actual.data(), bytes), "rank mismatch");
                        ++test;
                    }
                }
        }
    }
}
void profile_steps(Engine &engine, std::span<const int> prompt, Run &run) {
    auto record = [&](std::string name, Output out, int rows) {
        double wall = out.wall_ms;
        require(wall > 0 && out.profile_ms[ProfMla] > 0 && !out.graph_launches, "missing profile");
        auto &ms = out.profile_ms;
        double gpu = std::accumulate(ms.begin(), ms.begin() + ProfHostGap, 0.0);
        require(ms[ProfHostGap] == std::max(0.0, wall - gpu), "profile host gap");
        run.samples.push_back({name, std::move(out), wall, rows});
    };
    // Allocate lazy timing events before collecting samples.
    Request warm{0, prompt, {}, true};
    engine.step(Phase::Prefill, {&warm, 1}, false, true);
    for (int context : {128, 4096}) {
        auto label = " context=" + std::to_string(context);
        auto seed = [&](int slot) {
            Output out;
            for (int j = 0; j < context; j += 512) {
                Request req{slot, prompt.first(std::min(context - j, 512)), {}, j == 0};
                out = engine.step(Phase::Prefill, {&req, 1}).front();
            }
            return out.token;
        };
        for (int m : {1, 4, 6, 16}) {
            std::vector<int> ids(m);
            std::vector<Request> batch;
            for (int i = 0; i < m; ++i) {
                ids[i] = seed(i);
                batch.push_back({i, {&ids[i], 1}});
            }
            auto results = engine.step(Phase::Target, batch, true, true);
            auto &out = results.front();
            for (int i = 1; i < m; ++i) {
                out.tokens.push_back(results[i].token);
                out.logits.insert(out.logits.end(), results[i].logits.begin(), results[i].logits.end());
            }
            record("decode M=" + std::to_string(m) + label, std::move(out), m);
        }
        int anchor = seed(0);
        Request req{0, {&anchor, 1}};
        auto proposal = engine.step(Phase::Propose, {&req, 1}, false, true).front();
        require(proposal.tokens.size() == 5, "profile draft length");
        std::vector<int> chain{anchor};
        chain.insert(chain.end(), proposal.tokens.begin(), proposal.tokens.end());
        Request verify{0, chain};
        auto verified = engine.step(Phase::Verify, {&verify, 1}, true, true).front();
        record("DSpark Propose" + label, std::move(proposal), 0);
        record("DSpark Verify" + label, std::move(verified), 6);
        seed(0);
        Request prefill{0, prompt};
        record("prefill M=512" + label, engine.step(Phase::Prefill, {&prefill, 1}, false, true).front(), 0);
    }
}
Run run(Options opt, Mode mode, bool enabled, bool profile) {
    const bool optimized = mode == FastMla || mode == AsyncEngram || mode == BatchIndex || mode == FusedMhc;
    for (int i = 0; i < Combined; ++i) {
        if (i == Split) continue;
        auto key = std::string("HDLAB_DSV41_") + keys[i];
        bool on = false;
        // Keep the prefill math and embedding path fixed across timed runs.
        if (profile)
            on = (i == Overlap || i == FastMla || i == AsyncEngram || i == BatchIndex || i == FusedMhc) ? enabled : true;
        else if (mode == Combined || mode == i)
            on = enabled;
        else if (mode == Graph)
            on = i == Host || i == Fused || i == Overlap || i == FastMla || i == BatchIndex;
        else if (mode == Overlap)
            on = i == Host || i == Fused || i == Graph || i == FastMla || i == BatchIndex;
        else if (optimized)
            on = true;
        require(!setenv(key.c_str(), on ? "1" : "0", 1), "toggle");
    }
    if (mode == Split) opt.attn_mode = enabled ? AttnModePolicy::Auto : AttnModePolicy::Tp;
    bool replay = mode == Graph || mode == Overlap || optimized;
    opt.enable_dspark = profile || mode == Host || replay;
    if (opt.enable_dspark)
        opt.slots = 2;
    opt.debug_check_rank_determinism = mode == Split || mode == PrefillPipe;
    if (mode == Graph)
        opt.draft_max_active = 7;
    opt.rows = opt.debug_check_rank_determinism ? 2048 : 512;
    opt.context = profile ? 16 * (4096 + 512) : 8192;
    if (profile)
        opt.slots = 16;
    Run result;
    auto before = usage();
    Engine engine(opt);
    result.bytes = usage();
    for (int i = 0; i < 3; ++i)
        result.bytes[i] -= before[i];
    std::vector<int> prompt(opt.rows);
    std::iota(prompt.begin(), prompt.end(), 100);
    if (profile) {
        profile_steps(engine, prompt, result);
        return result;
    }
    const auto exec = ExecutionOptions::environment();
    const bool graphs = replay && exec.cuda_graph;
    const bool three = opt.three_graph && opt.batch_comp && exec.fast_mla && exec.batch_index;
    hdlab::comm::Config comm{hdlab::Topology::Tp3BlockInt8, hdlab::Tp2Mode::Unset, unsigned(opt.rows), 5120};
    comm.allow_bf16_override = true;
    auto decode_launches = [&](int m) {
        using hdlab::CollectivePrecision;
        auto precision = m <= 3 ? CollectivePrecision::Bf16 : CollectivePrecision::BlockInt8;
        (void)hdlab::comm::transfer_path_for(comm, {1, 0, 1, unsigned(m), 5120, m > 8, precision});
        return graphs ? (three ? 3 : 44) : 0;
    };
    if (opt.enable_dspark)
        verify_replay(engine, std::span(prompt).first(100), decode_launches(1), result);
    auto measure = [&](std::string label, auto forward, int reps = 1, int launches = 0) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        Output output;
        for (int i = 0; i < reps; ++i)
            output = forward(false);
        auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / reps;
        // Compare a separate full-logit step so D2H does not dominate decode timing.
        output = forward(true);
        if (replay)
            require(output.graph_launches == (graphs ? launches : 0),
                    "unexpected graph count");
        result.samples.push_back({label, std::move(output), elapsed});
    };
    // A single-slot TP prefill always reduces attention and FFN per layer.
    // Both slice lanes advance together. Only an explicit FFN pipeline
    // consumes two primary tickets per layer. Argmax takes one exchange.
    auto prefill_tickets = [&](int rows) {
        return 1u + !exec.host_embed + 40u * (2 + opt.use_prefill_pipe(rows, false, false, false));
    };
    if (mode == Split) {
        for (int context : {0, 4096}) {
            for (int m : {128, 256, 512, 2048}) {
                for (int j = 0; j < context; j += 512)
                    engine.forward_raw(std::span(prompt).first(512), j == 0);
                auto input = std::span(prompt).first(m);
                auto start = engine.sequence();
                measure("prefill M=" + std::to_string(m) + " context=" + std::to_string(context),
                        [&](bool full) { return engine.forward_raw(input, !context, full); });
                require(engine.sequence() - start == 2 * prefill_tickets(m), "single-slot TP tickets");
                const auto &out = result.samples.back().output;
                // Engine::step rejects any cross-rank h or router ID mismatch.
                for (int i = 0; i < 40; ++i)
                    require(out.hashes[3 * i] && out.hashes[3 * i + 2], "missing rank digests");
            }
        }
    } else if (replay) {
        for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
            if (m == 16 && !optimized)
                continue;
            std::vector<int> ids(m, 101);
            auto decode = [&](bool full) {
                ++ids[0];
                return engine.forward_raw(ids, false, full, false, {}, true);
            };
            auto warm = engine.forward_raw(ids, true, false, false, {}, true);
            const int expected = decode_launches(m);
            // Only legacy graphs reuse verify_replay's M=1 entry across partitions 2 -> 1.
            require(warm.graph_launches == (!three && m == 1 ? expected : 0), "decode warmup");
            require(decode(false).graph_launches == expected, "decode capture");
            measure("decode M=" + std::to_string(m), decode, 8, expected);
        }
        if (mode == BatchIndex) {
            // Reverse the slot order and mix a wrapped prefix with a reset row.
            // The reset row has no visible keys on ratio-two layers.
            int token = 101;
            Request prefix{1, std::span(prompt).first(257), {}, true};
            engine.step(Phase::Prefill, {&prefix, 1}, false);
            Request pair[]{{1, {&token, 1}}, {0, {&token, 1}, {}, true}};
            // Keep resetting slot 0 while slot 1 advances through warmup, capture and replay.
            for (int rep = 0; rep < 3; ++rep) {
                auto outputs = engine.step(Phase::Target, pair, true);
                require(outputs.front().graph_launches == (three && rep ? decode_launches(2) : 0),
                        "mixed-position replay");
                for (int r = 0; r < 2; ++r)
                    result.samples.push_back({"mixed row " + std::to_string(r) + " step " + std::to_string(rep),
                                              std::move(outputs.at(r)), 0});
            }
        }
        if (mode == Graph) {
            // An eight-way reset disables draft ingest until reset. Replay each
            // shape without taps after filling the tapped graph entries.
            std::array<int, 8> ids{};
            std::vector<Request> requests;
            for (int m = 1; m <= 7; ++m) {
                ids[m - 1] = 101 + m;
                engine.forward_raw(ids, true, false, false, {}, true);
                requests.push_back({m - 1, {&ids[m - 1], 1}});
                for (int rep = 0; rep < 3; ++rep) {
                    auto batch = engine.step(Phase::Target, requests, rep == 2);
                    require(batch.front().graph_launches == (rep ? decode_launches(m) : 0), "untapped replay");
                    if (rep == 2)
                        for (auto &out : batch)
                            result.samples.push_back({"untapped M=" + std::to_string(m), std::move(out), 0});
                }
            }
        }
        int anchor = 37;
        Request request{0, {&anchor, 1}};
        auto propose = [&](bool) {
            ++anchor;
            auto out = engine.step(Phase::Propose, {&request, 1}).front();
            require(out.tokens.size() == 5 && out.confidence.size() == 5, "incomplete draft");
            return out;
        };
        engine.forward_raw(std::span(prompt).first(120), true);
        require(!propose(false).graph_launches, "proposal warmup");
        propose(false);
        measure("propose short", propose, 8, 1);
        engine.forward_raw(prompt, false);
        measure("propose wrapped", propose, 8, 1);
        if (mode == Overlap) {
            for (int m : {24, 128, 512}) {
                auto out = engine.forward_raw(std::span(prompt).first(m), true, true, true);
                require(out.wall_ms > 0 && out.profile_ms[ProfShared] > 0, "timed shared experts");
                double ms = out.wall_ms;
                result.samples.push_back({"timed M=" + std::to_string(m), std::move(out), ms});
            }
        }
    } else {
        auto prefill = [&](bool full) {
            return engine.forward_raw(prompt, true, full, full && mode == Combined);
        };
        auto start = engine.sequence();
        prefill(false);
        require(engine.sequence() - start == prefill_tickets(opt.rows), "prefill ticket count");
        measure("prefill", prefill, 2);
        int t = 135;
        auto decode = [&](bool full) {
            return engine.forward_raw({&t, 1}, false, full, full && mode == Combined);
        };
        decode(false);
        decode(false);
        measure("decode", decode, 8);
    }
    return result;
}
void compare(Options opt, Mode mode, bool profile = false) {
    if (mode == BatchIndex)
        batch_index_kernel();
    auto off = run(opt, mode, false, profile);
    auto on = run(opt, mode, true, profile);
    if (mode == Host) {
        long long saved = 0;
        for (int i = 0; i < 3; ++i)
            saved += off.bytes[i] - on.bytes[i];
        printf("HOST_EMBED VRAM saved across ranks %lld bytes\n", saved);
        require(std::abs(saved - 129280LL * 10240) < (128LL << 20), "embedding VRAM delta");
    }
    const bool bit_exact = !profile && (mode == Host || mode == Graph || mode == Overlap ||
                                        mode == AsyncEngram || mode == BatchIndex);
    bool similarity_ok = true;
    require(off.samples.size() == on.samples.size(), "sample count");
    for (size_t i = 0; i < off.samples.size(); ++i) {
        auto &a = off.samples[i], &b = on.samples[i];
        auto &x = a.output, &y = b.output;
        require(a.label == b.label, "sample label mismatch");
        require(!x.tokens.empty() && !y.tokens.empty(), "missing tokens");
        size_t rows = a.logit_rows >= 0 ? size_t(a.logit_rows) : (x.confidence.empty() ? x.tokens.size() : 0);
        require(x.logits.size() == rows * 129280 && y.logits.size() == x.logits.size(), "logit count");
        if (bit_exact) {
            require(x.tokens == y.tokens, "top-1 mismatch");
            require(exact(x.confidence, y.confidence), "confidence bit mismatch");
            require(x.matched == y.matched, "matched count mismatch");
            require(exact(x.logits, y.logits), "logit bit mismatch");
        }
        double rel = rel_l2(x.logits, y.logits);
        printf("%s %s logits_rel_l2=%.17g", keys[mode], a.label.c_str(), rel);
        if (!bit_exact && !x.logits.empty()) {
            double cosine = cos_sim(x.logits, y.logits);
            printf(" cos_sim=%.17g", cosine);
            similarity_ok &= cosine > 0.98;
        } else if (!bit_exact) {
            printf(" cos_sim=n/a");
        }
        if (b.ms > 0)
            printf(" off=%.3fms on=%.3fms speedup=%.3fx", a.ms, b.ms, a.ms / b.ms);
        else if (!bit_exact)
            printf(" off=%.3fms on=%.3fms speedup=n/a", a.ms, b.ms);
        puts("");
        if (profile) {
            constexpr const char *names[]{"Embed", "mHC", "QKV", "Compress/index", "MLA", "Wo", "Attn SP",
                                          "Router", "FITQ", "MXFP4", "Shared", "AllReduce", "Engram", "Head",
                                          "Ingest", "Host gap"};
            auto table = [&](const Output &prev_off, const Output &prev_on) {
                printf("%-16s %12s %12s\n", "Bucket (ms)", "off", "on");
                for (int j = 0; j <= ProfHostGap; ++j)
                    printf("%-16s %12.4f %12.4f\n", names[j], x.profile_ms[j] + prev_off.profile_ms[j],
                           y.profile_ms[j] + prev_on.profile_ms[j]);
                printf("%-16s %12.4f %12.4f\n\n", "Wall", x.wall_ms + prev_off.wall_ms,
                       y.wall_ms + prev_on.wall_ms);
            };
            table({}, {});
            if (a.label.starts_with("DSpark Verify")) {
                printf("DSpark Propose+Verify%s\n", a.label.substr(a.label.find(" context=")).c_str());
                table(off.samples.at(i - 1).output, on.samples.at(i - 1).output);
            }
        }
        if (mode == Combined) {
            for (auto out : {&x, &y}) {
                printf("%s attention FITQ MXFP4 shared engram comm head (ms)", out == &x ? "off" : "on");
                for (double ms : out->milliseconds)
                    printf(" %.3f", ms);
                puts("");
            }
        }
    }
    require(similarity_ok, "logits cosine similarity must exceed 0.98");
}
} // namespace
int main(int argc, char **argv) try {
    constexpr std::string_view names[]{"host", "fused", "graph", "split", "prefill_pipe", "overlap",
                                       "fast_mla", "async_engram", "batch_index", "fused_mhc", "combined"};
    static_assert(std::size(names) == Combined + 1);
    bool profile = argc > 1 && std::string_view(argv[1]) == "--profile";
    int selected = -1;
    if (profile) {
        ++argv;
        --argc;
    } else if (argc > 1 && std::string_view(argv[1]) == "--mode") {
        require(argc >= 3, "missing mode name");
        std::string_view name = argv[2];
        if (name == "fast_mla_kernel") {
            require(argc == 3, "fast_mla_kernel takes no checkpoint");
            fast_mla_kernel();
            return 0;
        }
        for (int i = 0; i <= Combined; ++i)
            if (name == names[i])
                selected = i;
        require(selected >= 0, "unknown mode");
        argv += 2;
        argc -= 2;
    }
    require(argc <= 3 && (argc == 1 || !std::string_view(argv[1]).starts_with("--")),
            "usage: test_dsv41_stage5b [--profile | --mode NAME] [checkpoint [tables]]");
    const char *tables = argc > 2 ? argv[2] : std::getenv("HDLAB_DSV41_ENGRAM_DIR");
    if (!tables || !*tables) {
        puts("SKIP Set HDLAB_DSV41_ENGRAM_DIR or pass the Engram directory as the second argument");
        return 0;
    }
    Options opt{argc > 1 ? argv[1] : test::model, tables,
                hdlab::TableMode::NvmeCache};
    opt.device_ids = {0, 1, 2};
    if (profile) {
        puts("Profiling OVERLAP_SHARED, FAST_MLA, ASYNC_ENGRAM_L1, BATCH_INDEX and FUSED_MHC together");
        compare(opt, Combined, true);
    } else if (selected >= 0)
        compare(opt, static_cast<Mode>(selected));
    else
        for (auto mode : {Host, Fused, Graph, Split, PrefillPipe, Overlap, FastMla, AsyncEngram, BatchIndex, FusedMhc, Combined})
            compare(opt, mode);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
