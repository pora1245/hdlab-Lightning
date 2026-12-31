#pragma once

#include "abi/abi_shim.hpp"
#include "models/muse_glimmer15/glimmer15_config.hpp"
#include "quant/linear_backend.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace hdlab::glimmer15 {

struct TraceHooks {
    // Called on GPU sync with (tag, device_fp32_or_bf16_ptr, count, is_fp32)
    std::function<void(const char* tag, const void* dev_ptr, uint64_t count, bool is_fp32)> on_tensor;
    std::function<void(const char* tag, const int32_t* dev_ptr, uint64_t count)> on_ids;
};

struct DriverOptions {
    std::string checkpoint_dir{};
    uint64_t available_bytes{};
    ExecMode exec_mode{ExecMode::Fast};
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    qlinear::Int4Mode int4_mode{qlinear::Int4Mode::W4A8};
    bool prefer_env_int4_mode{true};
#endif
    bool from_manifest{};
    TraceHooks* trace{};
    std::string draft_dir{};
    bool draft_enabled{};
#ifdef HDLAB_ENABLE_VISION
    std::string vision_path{};
#endif
    TraceHooks* draft_trace{};
#ifdef _WIN32
    // Optional host telemetry for the standalone WDDM benchmark.
    void (*on_arena_ready)(const char*, uint64_t guard_bytes){};
#endif
    KvFormat kv_format{KvFormat::RhtInt8Kv};
    KvFormat draft_kv_format{KvFormat::RhtInt8Kv};
};

bool model_name(std::string_view name);
bool configure(const abi::ManifestSpec& spec, DriverOptions& out);

class Driver final : public abi::IBackendDriver {
public:
    explicit Driver(DriverOptions options = {});
    ~Driver() override;

    StatusC probe(const OpenC&, GroupC&, ProbeC&) override;
    StatusC query(const GroupC&, const ArenaConfigC&, ModelCapsC&) override;
    StatusC init(const GroupC&, const ArenaConfigC&, uint64_t, ArenaLayoutC&) override;
    StatusC seal(const GroupC&) override;
    StatusC stats(const GroupC&, ArenaLayoutC&) override;
    StatusC step(const GroupC&, const StepPlanC&, StepResultC&) override;
    StatusC enqueue(const GroupC&, const OffloadC&, TransferIdC&) override;
    StatusC poll(const GroupC&, const TransferIdC&, CompletionC&) override;
    StatusC cancel(const GroupC&, const TransferIdC&) override;
    StatusC shutdown(const GroupC&) override;

    KvFormat kv_format() const;
    const ModelConfig& config() const;
    uint64_t post_seal_alloc_calls() const;
    bool host_embed() const;
    uint32_t draft_layer_count() const;
    struct StageProfile {
        double embed_h2d_ms{};
        double norms_act_ms{};
        double conv_bf16_f32_ms{};
        double qkvg_ms{};
        double qk_rope_attn_ms{};
        double o_proj_ms{};
        double mlp_gu_ms{};
        double mlp_down_ms{};
        double lm_head_ms{};
        double wall_ms{};
        uint64_t steps{};
    };
    void reset_profile();
    StageProfile profile() const;

    // Direct standalone forward helper for E1 parity / benchmarking
    bool forward_raw(const int32_t* host_token_ids,
                     const uint32_t* host_positions,
                     const uint32_t* host_slot_ids,
                     uint32_t num_rows,
                     bool compute_logits_all,
                     int32_t* out_greedy_ids,
                     float* host_last_logits_out,
                     std::string* err = nullptr);

private:
    friend struct DriverFixture;
    struct Impl;
    DriverOptions options_;
    std::unique_ptr<Impl> impl_;
};

} // namespace hdlab::glimmer15
