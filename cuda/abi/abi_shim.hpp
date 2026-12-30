#pragma once
#include "hdlab_backend_abi.h"
#include <memory>
#include <string>

namespace hdlab::abi {
inline constexpr uint64_t HDLAB_FEATURE_VRAM_PREFIX_CACHE = 1ULL << 11;
inline constexpr uint64_t HDLAB_FEATURE_VRAM_STATE_RAM = 1ULL << 12;
inline constexpr uint64_t HDLAB_FEATURE_GREEN_CTX_ACTIVE = 1ULL << 13;
inline constexpr uint64_t HDLAB_FEATURE_CED_V1 = 1ULL << 14;

// VRAM transfers repurpose shm_offset as the number of leading slot pages when
// state pages live in VRAM (page_count == state_start + state_count). When
// page_count == state_start (0 VRAM state pages), shm_offset addresses the
// mapped host SHM state slot for 2-tier VRAM-global + RAM-state prefix cache.
struct VramLayout {
    uint64_t full, k, state_start, state_count;
    bool tail;

    VramLayout(const OffloadC& o,uint64_t page_bytes)
        : full(o.anchor_pos/64), k(full + (o.anchor_pos%64 != 0)),
          state_start((o.direction == 3 ? full : 0) + 2*(k != full)),
          state_count(page_bytes && o.shm_bytes ? 1+(o.shm_bytes-1)/page_bytes : 0),
          tail(k != full) {}

    bool valid(const OffloadC& o,uint64_t packed) const {
        return o.anchor_pos >= 64 && o.shm_bytes == packed && state_count &&
               o.shm_offset == (o.direction == 3 ? k : uint64_t(tail)) &&
               o.page_count == state_start + state_count;
    }

    bool valid_ram_state(const OffloadC& o,uint64_t packed,uint64_t align,uint64_t shm_extent) const {
        return o.anchor_pos >= 64 && o.shm_bytes == packed && packed &&
               o.page_count == state_start && align && (o.shm_offset % align == 0) &&
               o.shm_offset <= shm_extent && o.shm_bytes <= shm_extent - o.shm_offset;
    }

    template<class PageId>
    uint64_t kv_digest(const OffloadC& o,PageId resident) const {
        uint64_t hash = 0xcbf29ce484222325ULL;
        for (uint64_t i = 0; i < k; ++i) {
            uint64_t id = i == full ? o.pages[state_start-1].id :
                          o.direction == 3 ? o.pages[i].id : uint64_t(resident(i));
            for (unsigned byte = 0; byte < 8; ++byte, id >>= 8)
                hash = (hash ^ (id & 255))*0x100000001b3ULL;
        }
        return hash;
    }
};

// The registry interprets format names and validates model-specific options.
// All strings are owned, including the exact manifest bytes used for identity.
struct ManifestSpec {
    std::string raw_manifest, model, checkpoint_dir, ple_table_path, drafter_path, vision_path;
    std::string ple_table; // Rust's table format (e.g. int8row), separate from the asset path.
    std::string quant, table_mode, draft;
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
    bool dspark_skip_multi_ingest{false};
    bool target_verify{}, prompt_lookup{}, suffix_draft{}, token_recycle{};
    bool copy_verify{}, varlen_verify_budget{}, relax_thinking_only{true};
    bool relax_auto_backoff{true}, draft_typical{}, moe_renorm{}, green_ctx{}, dbo{};
    uint32_t draft_verify_row_budget{}, draft_proposal_max_k{}, relax_topk{};
    uint32_t prefill_version{}, prefill_ced_mode{};
    uint32_t moe_min_experts{1}, yoco_replay_tokens{}, priority_sm_count{};
    uint32_t dbo_min_rows{32};
    float relax_logit_delta{}, draft_typical_eps{0.09f}, draft_typical_alpha{0.3f};
    float draft_fuzzy_js{}, moe_mass_threshold{}, moe_relative_drop{};
    float sere_threshold{}, dead_row_tau{}, priority_sm_pct{28.f};
    std::string drafter_ko{}, drafter_batch{};
    uint32_t draft_max_active{1}, draft_max_k{5};
    std::string attn_mode{"auto"}, moe_balance{"auto"}, comm_mode{"auto"};
    bool engram_prefetch{true}, ram_kv_offload{false}, tp_fused_ar{true};
    uint64_t ram_kv_budget_bytes{0};
    float confidence_threshold{}, draft_cum_conf{};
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
