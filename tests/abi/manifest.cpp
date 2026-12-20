#include "manifest.hpp"
#include "mock_driver.hpp"
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <latch>
#include <thread>

namespace hdlab::abi {
extern ManifestSpec parsed;
extern unsigned factories, live;
extern std::latch entered, resume;
}
using namespace hdlab::abi;

static GroupC probe(uint64_t generation, const std::string& text, uint32_t expected = 0,
                    uint64_t bytes = 0) {
    auto o = record<OpenC>();
    auto g = record<GroupC>();
    auto p = record<ProbeC>();
    FILE* f = std::tmpfile();
    assert(f);
    o.manifest_fd = fileno(f);
    o.manifest_bytes = bytes ? bytes : text.size();
    o.generation = generation;
    // Neither the suffix nor the current offset belongs to the manifest.
    auto file = text + "garbage";
    assert(write(o.manifest_fd, file.data(), file.size()) == ssize_t(file.size()));
    auto s = hdlab_backend_probe(&o, &g, &p);
    if (s.code != expected)
        std::fprintf(stderr, "expected %u, got %u (%s) for %s\n", expected, s.code, s.message, text.c_str());
    assert(s.code == expected && s.generation == generation);
    if (expected == 1 || expected == 2)
        assert(s.status_class == HDLAB_RECOVERABLE_REJECTED && s.message[0]);
    assert(lseek(o.manifest_fd, 0, SEEK_CUR) == off_t(file.size()));
    assert(fclose(f) == 0);
    if (!expected) assert(parsed.raw_manifest == text && g.generation == generation);
    return g;
}

static void exercise(const GroupC& g) {
    auto a = record<ArenaConfigC>();
    auto c = record<ModelCapsC>();
    auto l = record<ArenaLayoutC>();
    auto p = record<StepPlanC>();
    auto r = record<StepResultC>();
    auto o = record<OffloadC>();
    auto id = record<TransferIdC>();
    auto done = record<CompletionC>();
    done.id = record<TransferIdC>();
    done.result = record<StatusC>();
    p.step_epoch = 123;
    assert(!hdlab_query_model_caps(&g, &a, &c).code && c.layout_id == g.generation);
    assert(!hdlab_arena_init(&g, &a, 91, &l).code && l.layout_id == 91);
    assert(!hdlab_arena_seal(&g).code);
    assert(!hdlab_arena_stats(&g, &l).code && l.generation == g.generation);
    auto s = hdlab_run_step(&g, &p, &r);
    assert(!s.code && s.step_epoch == 123 && s.generation == g.generation);
    assert(r.generation == g.generation);
    assert(!hdlab_offload_enqueue(&g, &o, &id).code && id.op_id == g.generation);
    s = hdlab_offload_poll(&g, &id, &done);
    assert(!s.code && s.op_id == id.op_id && done.id.op_id == id.op_id);
    s = hdlab_offload_cancel(&g, &id);
    assert(!s.code && s.op_id == id.op_id);
}

static void errors() {
    const auto before = factories;
    auto o = record<OpenC>();
    auto group = record<GroupC>();
    auto p = record<ProbeC>();
    o.generation = 6;
    o.manifest_bytes = 10;
    o.manifest_fd = -1;
    assert(hdlab_backend_probe(&o, &group, &p).code == 1);
    int fds[2];
    assert(pipe(fds) == 0);
    o.manifest_fd = fds[0];
    auto s = hdlab_backend_probe(&o, &group, &p);
    assert(s.code == 7 && s.native_code == ESPIPE);
    assert(close(fds[0]) == 0 && close(fds[1]) == 0);
    for (auto text : {"", " ", "bad", "model=x\nmodel=y", "{}", "{\"model\":[]}",
                      "{\"model\":\"bad\\u0000\"}", "{\"model\":\"bad\\q\"}",
                      "{\"model\":\"x\",}", "{\"model\":\"x\"}suffix", "{\"unknown\":[1,]}",
                      "synthetic_fallback=maybe", "draft_window_cap=-1", "cp_kv_degree=3",
                      "draft_sink_tokens=4x", "sign_mask_version=4294967296",
                      "available_bytes=18446744073709551616",
                      "sign_mask_version=1\nrht_sign_mask_version=2"}) probe(6, text, 1);
    for (auto text : {R"({"model":"x","fast_maths":false})", "model=x unknown=1",
                      R"({"model":"x","extra":[{"model":"nested"}]})",
                      R"({"model":"x","metadata":{"hw_fp8":true}})",
                      R"({"vision":false,"vis\u0069on":true})",
                      R"({"hw_fp8":"false"})", R"({"fast_math":0})",
                      R"({"vision":1})", R"({"mock":"true"})",
                      R"({"linear_state_dtype":32})", R"({"router_precision":null})",
                      R"({"ple_table":{}})", R"({"drafter":false})",
                      R"({"cp_kv_degree":"1"})", R"({"available_bytes":01})"})
        probe(6, text, 1);
    // Well-typed settings must parse, then fail the sm_80 policy before dispatch.
    for (auto text : {R"({"hw_fp8":true})", R"({"linear_state_dtype":"fp16"})",
                      R"({"router_precision":"bf16"})", "hw_fp8=1",
                      "linear_state_dtype=fp16", "router_precision=bf16"}) {
        ManifestSpec spec;
        spec.raw_manifest = text;
        assert(detail::ManifestReader(spec).parse());
        assert(spec.validate_sm80().code == 2);
        probe(6, text, 2);
    }
    probe(6, "model=x", 7, 100);
    probe(6, std::string("model=x\0y", 9), 1);
    probe(6, "model=x", 1, (1u << 20) + 1);
    assert(factories == before);
    probe(6, "model=unsupported", 2);
    probe(6, "model=factory-throw", 13);
    probe(6, "model=reject", 3);
    probe(6, "model=throw", 13);
    probe(6, "model=mismatch", 5);
    assert(live == 0);
    auto g = probe(6, "model=shutdown-throw");
    assert(hdlab_backend_shutdown(&g).code == 13 && live == 0);
    assert(hdlab_arena_seal(&g).code == 2);
}

static void rust_launch() {
    // Launch::Mock(Execution::default()) uses the Rust FP32 spelling and
    // identifies the PLE table format without supplying a file path.
    auto g = probe(6, R"({
        "exec_mode":"strict", "linear_state_dtype":"fp32", "kv_format":"rht_int8_kv",
        "hw_fp8":false, "v_rot_enabled":true, "rht_sign_mask_version":1,
        "draft_kv_format":"rht_int8_kv", "draft_window_cap":4096, "draft_sink_tokens":16,
        "draft_kv_offload":false, "fast_math":false, "router_precision":"fp32",
        "cp_kv_degree":1, "attn_kv_shard_mode":"tp_sharded", "model":"mock",
        "checkpoint_dir":"", "ple_table":"int8row", "vision":false, "drafter":"off",
        "available_bytes":85899345920, "mock":true
    })");
    assert(parsed.router_precision == "fp32_fma");
    assert(parsed.ple_table == "int8row" && parsed.ple_table_path.empty());
    assert(parsed.mock && !parsed.synthetic_fallback);
    assert(!hdlab_backend_shutdown(&g).code && live == 0);
}

int main() {
    errors();
    rust_launch();
    auto a = probe(7, R"({
        "model":"first", "checkpoint_dir":"/dir/with spaces", "ple_table_path":"a\/b",
        "drafter_path":"c\\d", "vision_path":"v\u0023", "exec_mode":"fast",
        "linear_state_dtype":"fp32", "hw_fp8":false, "fast_math":true,
        "router_precision":"fp32_fma", "ple_table":"int8row",
        "vision":true, "drafter":"suffix", "mock":true,
        "kv_format":"RHT_INT8_K", "v_rot_enabled":false, "rht_sign_mask_version":3,
        "draft_kv_format":"BF16", "draft_window_cap":2048, "draft_sink_tokens":0,
        "draft_kv_offload":true, "cp_kv_degree":2, "attn_kv_shard_mode":"CP_KV_SPLIT",
        "available_bytes":8589934592, "synthetic_fallback":true
    })");
    assert(parsed.model == "first" && parsed.checkpoint_dir == "/dir/with spaces");
    assert(parsed.ple_table_path == "a/b" && parsed.drafter_path == "c\\d");
    assert(parsed.vision_path == "v#" && parsed.exec_mode == "fast");
    assert(parsed.linear_state_dtype == "fp32" && !parsed.hw_fp8 && parsed.fast_math);
    assert(parsed.router_precision == "fp32_fma" && parsed.ple_table == "int8row");
    assert(parsed.vision_enabled && parsed.drafter_mode == "suffix" && parsed.mock);
    assert(parsed.kv_format == "RHT_INT8_K" && !parsed.v_rot_enabled);
    assert(parsed.sign_mask_version == 3 && parsed.draft_kv_format == "BF16");
    assert(parsed.draft_window_cap == 2048 && parsed.draft_sink_tokens == 0);
    assert(parsed.draft_kv_offload && parsed.cp_kv_degree == 2);
    assert(parsed.attn_kv_shard_mode == "CP_KV_SPLIT" && parsed.synthetic_fallback);
    assert(parsed.available_bytes == 8589934592ULL);

    auto b = probe(8, "# options\r\nmodel = 'wait'\ncheckpoint_dir=\"a=b #1\" # end\n");
    assert(parsed.model == "wait" && parsed.checkpoint_dir == "a=b #1");
    assert(parsed.kv_format == "rht_int8_kv" && parsed.v_rot_enabled);
    assert(parsed.sign_mask_version == 1 && parsed.draft_kv_format == parsed.kv_format);
    assert(parsed.draft_window_cap == 4096 && parsed.draft_sink_tokens == 16);
    assert(parsed.exec_mode == "strict" && parsed.attn_kv_shard_mode == "tp_sharded");
    assert(parsed.linear_state_dtype == "fp32" && !parsed.hw_fp8 && !parsed.fast_math);
    assert(parsed.router_precision == "fp32_fma" && parsed.ple_table.empty());
    assert(!parsed.vision_enabled && parsed.drafter_mode == "off" && !parsed.mock);
    assert(!parsed.draft_kv_offload && !parsed.synthetic_fallback && parsed.cp_kv_degree == 1);
    probe(7, "model=duplicate", 5);
    auto stale = a;
    ++stale.id;
    assert(hdlab_backend_shutdown(&stale).code == 5 && live == 2);

    // A TLS override can neither consume nor retire an owned generation.
    MockDriver override_driver;
    install_driver(&override_driver);
    assert(hdlab_backend_shutdown(&a).code == 5 && live == 2);
    std::thread worker([&] { assert(!hdlab_arena_seal(&b).code); });
    entered.wait();
    install_driver(nullptr);
    assert(hdlab_backend_shutdown(&b).code == 4);
    exercise(a);
    assert(!hdlab_backend_shutdown(&a).code && live == 1);
    resume.count_down();
    worker.join();
    exercise(b);
    assert(!hdlab_backend_shutdown(&b).code && live == 0);
    assert(hdlab_backend_shutdown(&b).code == 2);
    auto c = probe(9, "model=last; sign_mask_version=5 draft_kv_offload=1\n"
                      "v_rot_enabled=0\navailable_bytes=18446744073709551615");
    assert(parsed.sign_mask_version == 5 && parsed.draft_kv_offload && !parsed.v_rot_enabled);
    assert(parsed.available_bytes == UINT64_MAX);
    assert(!hdlab_backend_shutdown(&c).code && !live);
    std::string maximum = "model=full";
    maximum.resize(1u << 20, ' ');
    auto full = probe(10, maximum);
    assert(!hdlab_backend_shutdown(&full).code && !live);
    std::puts("Manifest I/O, generation dispatch and TLS precedence passed");
}
