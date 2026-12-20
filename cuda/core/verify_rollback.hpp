#pragma once

#include "sm80_common.hpp"
#include <cstddef>
#include <span>

namespace hdlab {

struct LeaseIdentity {
    uint32_t slot_id{}, state_slot_id{};
    uint64_t seq_id{}, slot_generation{}, state_generation{}, cache_salt{}, namespace_epoch{};
};
HDLAB_HD constexpr bool same_owner(const LeaseIdentity& a, const LeaseIdentity& b) {
    return a.slot_id == b.slot_id && a.state_slot_id == b.state_slot_id &&
           a.seq_id == b.seq_id && a.slot_generation == b.slot_generation &&
           a.state_generation == b.state_generation && a.cache_salt == b.cache_salt &&
           a.namespace_epoch == b.namespace_epoch;
}
enum class WriteAccess { Invalid, ReadOnly, Private, Persistent };
struct WriteGuard {
    LeaseIdentity owner{};
    uint32_t write_mask{};
    bool verifying{};
};
HDLAB_HD constexpr WriteGuard make_write_guard(LeaseIdentity owner, uint64_t slot_generation,
                                                uint64_t cache_salt, uint32_t write_mask,
                                                bool verifying) {
    owner.slot_generation = slot_generation;
    owner.cache_salt = cache_salt;
    return {owner, write_mask, verifying};
}

// 'live' may be null on bucket padding. Check before reading any slot data.
HDLAB_HD constexpr WriteAccess write_access(uint32_t row, uint32_t active_rows,
                                            const WriteGuard* guard,
                                            const LeaseIdentity* live, bool pages_live) {
    if (row >= active_rows) return WriteAccess::ReadOnly;
    if (!guard || !live || !pages_live || guard->write_mask > 1 ||
        !same_owner(guard->owner, *live)) return WriteAccess::Invalid;
    if (!guard->write_mask) return WriteAccess::ReadOnly;
    return guard->verifying ? WriteAccess::Private : WriteAccess::Persistent;
}

inline constexpr uint32_t no_row = UINT32_MAX;
enum class VerifyKind : uint32_t { None, Chain, Tree };
struct VerifyNode {
    uint32_t parent_row{no_row}, token{};
    uint64_t position{};
    bool stop_after{};
};
struct VerifyBatch {
    VerifyKind kind{};
    uint32_t row_start{}, max_depth{};
    uint64_t committed_pos{};
    std::span<const VerifyNode> nodes{};
    std::span<const uint32_t> words{}; // contiguous local visibility rows
};
bool validate_verify(const VerifyBatch&);
HDLAB_HD constexpr bool visible(const uint32_t* words, uint32_t local_row) {
    return (words[local_row / 32] & (1u << (local_row % 32))) != 0;
}

struct TargetDraw {
    uint32_t token{};
    bool stochastic{}, stop{};
};
struct VerifyResult {
    uint32_t accepted_count{}, pending{no_row};
    uint64_t cut{}, next_rng_offset{};
};
// Draws indexed by scoring row. Only matching ancestors can consume RNG.
// Store absolute row indices of accepted inputs, excluding the root.
bool verify_path(const VerifyBatch&, std::span<const TargetDraw>, uint32_t remaining,
                 uint64_t rng_offset, std::span<uint32_t> path, VerifyResult&);

struct StateCursor {
    LeaseIdentity owner{};
    uint64_t rollback_token_cursor{}, state_restore_cursor{};
};

// Caller holds the commit lock for publication. Private state includes
// every companion. The frozen copy stays intact across branch replays.
class VerifyShadow {
public:
    explicit VerifyShadow(std::span<std::byte> storage) : storage_(storage) {}
    VerifyShadow(const VerifyShadow&) = delete;
    VerifyShadow& operator=(const VerifyShadow&) = delete;
    bool save(const StateCursor&, std::span<const std::byte> state);
    bool restore(const LeaseIdentity&, std::span<std::byte> state, StateCursor&) const;
    bool commit(const StateCursor& replay, uint32_t accepted_count, StateCursor& published);
    bool rollback(const LeaseIdentity&, std::span<std::byte> state, StateCursor& published);
    bool frozen() const { return frozen_; }
private:
    std::span<std::byte> storage_;
    StateCursor base_{};
    bool frozen_{};
};

} // namespace hdlab
