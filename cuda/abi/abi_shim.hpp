#pragma once
#include "hdlab_backend_abi.h"
#include <memory>
#include <string>

namespace hdlab::abi {
// The registry interprets format names and validates model-specific options.
// All strings are owned, including the exact manifest bytes used for identity.
struct ManifestSpec {
    std::string raw_manifest, model, checkpoint_dir, ple_table_path, drafter_path, vision_path;
    std::string ple_table; // Rust's table format (e.g. int8row), separate from the asset path.
    std::string exec_mode{"strict"};
    std::string linear_state_dtype{"fp32"};
    bool hw_fp8{false};
    bool fast_math{false};
    std::string router_precision{"fp32_fma"};
    std::string kv_format{"rht_int8_kv"};
    bool v_rot_enabled{true};
    uint32_t sign_mask_version{1};
    std::string draft_kv_format{"rht_int8_kv"};
    uint32_t draft_window_cap{4096};
    uint32_t draft_sink_tokens{16};
    bool draft_kv_offload{false};
    uint32_t cp_kv_degree{1};
    std::string attn_kv_shard_mode{"tp_sharded"};
    uint64_t available_bytes{};
    bool vision_enabled{false};
    std::string drafter_mode{"off"};
    bool mock{false};
    bool synthetic_fallback{false};

    StatusC validate_sm80() const noexcept;
};

class IBackendDriver {
public:
    virtual ~IBackendDriver() = default;
    virtual StatusC probe(const OpenC&, GroupC&, ProbeC&) = 0;
    virtual StatusC query(const GroupC&, const ArenaConfigC&, ModelCapsC&) = 0;
    virtual StatusC init(const GroupC&, const ArenaConfigC&, uint64_t, ArenaLayoutC&) = 0;
    virtual StatusC seal(const GroupC&) = 0;
    virtual StatusC stats(const GroupC&, ArenaLayoutC&) = 0;
    virtual StatusC step(const GroupC&, const StepPlanC&, StepResultC&) = 0;
    virtual StatusC enqueue(const GroupC&, const OffloadC&, TransferIdC&) = 0;
    virtual StatusC poll(const GroupC&, const TransferIdC&, CompletionC&) = 0;
    virtual StatusC cancel(const GroupC&, const TransferIdC&) = 0;
    virtual StatusC shutdown(const GroupC&) = 0;
};
std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec&);

// Optional submitting-thread override. The caller owns the driver through
// the last shutdown. This path bypasses both manifest I/O and shared dispatch.
void install_driver(IBackendDriver*) noexcept;
StatusC status(uint32_t code = 0, const char* message = "") noexcept;

template<class T> T record() noexcept {
    T value{};
    value.abi_version = HDLAB_ABI_VERSION;
    value.struct_size = sizeof(T);
    return value;
}
template<class T> bool header(const T* value) noexcept {
    return value && reinterpret_cast<uintptr_t>(value) % alignof(T) == 0 &&
           reinterpret_cast<uintptr_t>(value) <= UINTPTR_MAX - sizeof(T) &&
           value->abi_version == HDLAB_ABI_VERSION && value->struct_size == sizeof(T);
}
} // namespace hdlab::abi
