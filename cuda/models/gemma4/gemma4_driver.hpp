#pragma once

#include "abi/abi_shim.hpp"
#include "core/sm80_common.hpp"
#include "hdlab/model_descriptor.hpp"
#include "models/gemma4/gemma4_config.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace hdlab::gemma4 {

struct TraceHooks {
    // Called on GPU sync with (tag, device_fp32_or_bf16_ptr, count, is_fp32)
    std::function<void(const char* tag, const void* dev_ptr, uint64_t count, bool is_fp32)> on_tensor;
};

struct DriverOptions {
    std::string checkpoint_dir{};
    uint64_t available_bytes{};
    ExecMode exec_mode{ExecMode::Fast};
    bool from_manifest{};
    TraceHooks* trace{};
    KvFormat kv_format{KvFormat::Bf16};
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
    bool has_decode_graph() const;
    uint64_t post_seal_alloc_calls() const;

    // Direct standalone forward helper for parity tests
    bool forward_raw(const int32_t* host_token_ids, const uint32_t* host_positions, const uint32_t* host_slot_ids,
                     uint32_t num_rows, bool compute_logits_all, int32_t* out_greedy_ids,
                     float* host_last_logits_out, std::string* err = nullptr);

  private:
    struct Impl;
    DriverOptions options_;
    std::unique_ptr<Impl> impl_;
};

} // namespace hdlab::gemma4
