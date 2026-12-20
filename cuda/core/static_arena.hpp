#pragma once

#include "hdlab/model_descriptor.hpp"
#include "sm80_common.hpp"

namespace hdlab {

// All sizes in bytes. W, F and C include plugin slices and internal padding.
// F excludes the staging, penalty counters and per-page metadata below.
struct ArenaRequest {
    uint64_t generation{}, layout_fingerprint{}, ceiling{}, available{};
    uint32_t n_active{}, n_pm{}, n_transit{}, n_verify_cap{};
    Topology topology{Topology::Tp1Local};
    DraftStrategy draft{};
    uint64_t arena_align{256}, state_align{256}, page_align{256};
    uint64_t W{}, F{}, C{}, G{}, S_slot{};
    uint64_t page_count{}, kv_bytes_per_token{}, page_bytes{}, metadata_per_page{};
    uint64_t separate_draft_kv{}, input_bytes{}, output_bytes{};
    uint32_t penalty_vocab{}; // zero on non-sampling ranks
    uint64_t prefill{}, decode{}, encode{}, propose{}, verify{}, concurrent_io{};
    // Repack runs with W,F,C,G before S,P,T. Warmup runs with the full plan.
    uint64_t repack{}, warmup_extra{};
    bool operator==(const ArenaRequest&) const = default;
};

struct Partition {
    uint64_t offset{}, bytes{};
    bool operator==(const Partition&) const = default;
};
struct ArenaPlan {
    Partition W{}, F{}, C{}, S{}, P{}, T{}, G{};
    uint64_t base_alignment{};
    uint64_t S_slot{}, page_bytes{}, leases{}, shadows{}, pinned_bytes{};
    uint64_t usable_bytes{}, init_peak{}, serve_peak{}, residual{}, max_pages{};
    bool operator==(const ArenaPlan&) const = default;
};

bool validate_descriptor(const ModelDescriptor& model);
bool plan_arena(const ArenaRequest& request, ArenaPlan& out);
bool group_page_limit(std::span<const ArenaPlan> ranks, uint64_t& pages);

class StaticArena {
public:
    enum class State { Empty, Planned, Initialized, Sealed, Failed };
    State state() const { return state_; }
    const ArenaPlan& layout() const { return plan_; }
    bool query(const ArenaRequest&);
    bool initialize(const ArenaRequest& selected);
    bool seal(uint64_t measured_init, uint64_t measured_serve);
    bool allocation_allowed() const { return state_ == State::Initialized; }
private:
    State state_{State::Empty};
    ArenaRequest request_{};
    ArenaPlan plan_{};
};

struct HostBudget {
    uint64_t available{}, shm_free{}, cgroup_headroom{};
    uint64_t pinned_tables{}, cache_tables{}, os_margin{}, unaccounted_pinned{};
    uint64_t pending_ram{}, pending_shm{}, pending_cgroup{};
};
struct HostPlan {
    uint64_t resident_table_bytes{}, host_headroom{}, bundle_budget{};
};
bool plan_host(const HostBudget&, HostPlan&);

struct BundleExtent {
    uint64_t rank_offsets[4]{}, rank_bytes[4]{}, alignment{}, shm_bytes{};
};
bool bundle_extent(const BundleLayout&, uint32_t ranks, uint64_t anchor_pos,
                   uint64_t page_count, BundleExtent&);
bool validate_bundle_extent(const BundleLayout&, uint32_t ranks, uint64_t anchor_pos,
                            uint64_t page_count, uint64_t shm_offset,
                            uint64_t shm_bytes, uint64_t fd_bytes);

} // namespace hdlab
