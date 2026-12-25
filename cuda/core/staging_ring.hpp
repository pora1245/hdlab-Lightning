#pragma once

#include "verify_rollback.hpp"
#include <array>

namespace hdlab {

struct PageRef {
    uint64_t id{}, generation{};
    bool operator==(const PageRef&) const = default;
};
struct PageLease {
    uint64_t generation{};
    bool live{}, reserved{}, immutable{};
    uint32_t refs{};
    bool writable{};
};
struct PageCopy {
    uint32_t slot_index{}, page_index{}, valid_tokens{};
    PageRef src{}, dst{};
};
struct ResidentMap {
    LeaseIdentity owner{};
    uint64_t committed_pos{};
    std::span<const PageRef> pages{};
};
struct PageDelta {
    uint32_t slot_index{}, append_tokens{}, private_pages{};
    uint64_t committed_pos{};
    LeaseIdentity owner{};
    std::span<const PageRef> additions{};
    std::span<const PageCopy> copies{};
};
bool validate_delta(const PageDelta&, const ResidentMap&, std::span<const PageLease>);

struct SlotRecord {
    LeaseIdentity owner{};
    uint64_t committed_pos{}, last_eos{}, rollback_token_cursor{}, state_restore_cursor{};
    uint32_t row_start{}, row_count{}, tail_start{}, tail_count{};
    uint32_t page_start{}, page_count{}, copy_start{}, copy_count{};
    uint32_t valid_tail_tokens{}, conv_slot{}, history_ring{}, index_ring{};
    uint64_t rng_seed{}, rng_offset{}, grammar_state{}, guard_state{};
    float temperature{}, top_p{1}, min_p{}, repetition_penalty{1}, presence{}, frequency{};
    uint32_t top_k{}, logprobs_k{};
};
struct RowRecord {
    uint64_t position{}, slot_generation{}, cache_salt{};
    uint32_t slot_index{}, write_mask{}, sample{}, token_index{};
};

enum class StageKind : uint32_t { Bind, Prefill, Decode };
struct StageInput {
    uint64_t step_epoch{};
    StageKind kind{};
    uint32_t bucket_rows{};
    std::span<const SlotRecord> slots{};
    std::span<const RowRecord> rows{};
    std::span<const int32_t> tokens{}, tails{};
    std::span<const PageRef> pages{};
    std::span<const PageCopy> copies{};
};
struct StageLimits {
    uint32_t slots{}, rows{}, max_tail{}, vocab{};
};
struct StageRange { uint64_t offset{}, count{}; };
struct StageHeader {
    uint64_t step_epoch{}, used{};
    StageKind kind{};
    uint32_t active_rows{}, bucket_rows{}, reserved{};
    StageRange slots{}, rows{}, tokens{}, tails{}, pages{}, copies{};
};
struct StageBuffer {
    std::byte* h_in{};
    void* d_in{};
    uint64_t capacity{};
};
struct StageTicket {
    uint64_t step_epoch{}, used{};
    unsigned bank{};
};
using Upload = bool (*)(void* dst, const void* src, uint64_t bytes, void* stream);

// One submission thread. Caller prebinds both pinned/device pairs at init.
// Retire only behind the last consumer's completion event.
class StagingRing {
public:
    StagingRing() = default;
    StagingRing(const StagingRing&) = delete;
    StagingRing& operator=(const StagingRing&) = delete;
    bool bind(const std::array<StageBuffer, 2>&, StageLimits);
    bool stage(const StageInput&, std::span<const ResidentMap> maps,
               std::span<const PageLease> leases, StageTicket&);
    bool upload(const StageTicket&, Upload, void* stream);
    bool retire(const StageTicket&);
private:
    struct Bank {
        StageBuffer buffer{};
        uint64_t epoch{}, used{};
        bool submitted{};
    };
    Bank banks_[2]{};
    StageLimits limits_{};
    uint64_t last_epoch_{};
    Bank* find(const StageTicket&);
};

#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
bool upload_h2d(void* dst, const void* src, uint64_t bytes, void* stream);
#endif

} // namespace hdlab
