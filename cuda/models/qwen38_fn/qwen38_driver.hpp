#pragma once
#include "abi/abi_shim.hpp"
#include "qwen38_descriptor.hpp"
#include "qwen38_trace.hpp"
#include <memory>
#include <vector>

namespace hdlab::qwen38 {
struct DriverOptions {
    std::string checkpoint_dir{}, ple_table_path{}, drafter_path{}, vision_path{};
    bool synthetic_fallback{true}, from_manifest{};
    uint64_t available_bytes{};
    bool manifest_vision{};
    uint32_t manifest_draft{};
    KvFormat kv_format{KvFormat::RhtInt8Kv};
    bool v_rot_enabled{true};
    uint32_t sign_mask_version{1};
    KvFormat draft_kv_format{KvFormat::RhtInt8Kv};
    uint32_t draft_window_cap{4096}, draft_sink_tokens{16};
    bool draft_kv_offload{};
    bool dspark_skip_multi_ingest{false};
    RhtKvPolicy policy() const {
        return {kv_format,v_rot_enabled,sign_mask_version,draft_kv_format,
                draft_window_cap,draft_sink_tokens,draft_kv_offload};
    }
    Weights weights{};
    uint64_t available{80*gib};
    // Optional pre-bound adapters, owned by the submitting worker. A null
    // adapter in an asset-free run selects deterministic synthetic weights.
    DrafterAdapterIface* drafter{};
    VisionAdapterIface* encoder{};
    HostTableDescriptor* table{};
    uint64_t tap_id{1};
    std::vector<uint32_t> tap_layers{default_taps.begin(),default_taps.end()};
    TapAttnKind tap_attn{TapAttnKind::FullAttention};
    uint32_t block_size{7};
    bool shared_lm_head{true}, token_recycling{true};
    float confidence_threshold{};
    ExecMode exec_mode{ExecMode::Strict};
    bool bf16_state{};
    std::span<const int32_t> draft_ids{};
#ifdef HDLAB_QWEN38_HOST_TEST
    bool synthetic_dspark{};
#endif
};
bool model_name(std::string_view);
bool configure(const abi::ManifestSpec&, DriverOptions&);
struct Counters {
    uint64_t dspark_proposals{}, dspark_proposed_tokens{}, dspark_accepted_tokens{};
    uint64_t dspark_stale_slots{}, dspark_ringless_restores{};
    uint64_t replay_rows{}, shadow_commits{}, tree_rows{}, ple_gathers{};
    uint64_t device_walks{}, streamed_prefixes{}, ple_uva_hits{}, ple_ahead_hits{};
    uint64_t rows{}, prefill_queries{}, decode_queries{}, vision{}, taps{}, proposals{};
};
class Driver final : public abi::IBackendDriver {
public:
    explicit Driver(DriverOptions = {});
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
    const Descriptor* descriptor() const;
    Counters counters() const;
#ifdef HDLAB_QWEN38_SCALED_TEST
    void trace(std::span<TraceRow>);
#endif
private:
    struct Impl;
    DriverOptions options_;
    uint64_t last_generation_{};
    std::unique_ptr<Impl> impl_;
};
} // namespace hdlab::qwen38
