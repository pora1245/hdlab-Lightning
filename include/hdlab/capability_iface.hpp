#pragma once

#include "hdlab/quant_ops.hpp"

namespace hdlab {

enum class DraftStrategy : uint32_t {
    Off = 0, Suffix = 1, NativeMtp = 2, ExternalMtp = 4, BlockTapDrafter = 8
};
enum class TapAttnKind : uint32_t { FullAttention, SlidingAttention };
struct DrafterConfig {
    std::span<const uint32_t> tap_layers{}; // In TapBuffer::layer_ids order.
    TapAttnKind tap_attn{TapAttnKind::FullAttention};
    uint32_t block_size{};
    bool shared_lm_head{}, token_recycling{true};
    float confidence_threshold{};
};
struct CapabilityCost {
    uint64_t weights{}, slot_bytes{}, kv_bytes{}, scratch_bytes{}, host_bytes{}, launches{};
};
struct VisionSpan {
    uint32_t first_row{}, token_count{}, hidden{};
    int64_t rope_delta{}; // Cumulative, committed once after the span.
    std::span<const uint16_t> embeddings{};
    std::span<const int32_t> positions{}; // [token_count, 3]
};
struct TapBuffer {
    uint64_t tap_id{}, generation{}, offset_bytes{}, capacity_bytes{};
    uint32_t rank{}, first_row{}, row_count{}, hidden{}, element_bytes{};
    std::span<const uint32_t> layer_ids{};
    void* data{};
};
class VisionAdapterIface {
public:
    virtual ~VisionAdapterIface() = default;
    virtual CapabilityCost cost() const noexcept = 0;
    virtual bool project(MatrixView tiles, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                         Workspace workspace, VisionSpan& output) = 0;
};
class DrafterAdapterIface {
public:
    virtual ~DrafterAdapterIface() = default;
    virtual DraftStrategy strategy() const noexcept = 0;
    virtual CapabilityCost cost() const noexcept = 0;
    virtual bool init(const DrafterConfig& cfg, Workspace ws) = 0;
    virtual bool tap_hidden(const TapBuffer& tap, StorageView hidden, Workspace ws) = 0;
    virtual bool propose(StorageView history, StorageView committed_hidden, const TapBuffer* tap,
                         Workspace workspace, std::span<int32_t> candidates) = 0;
    // After verification, only the accepted prefix advances drafter state.
    virtual bool update(std::span<const int32_t> accepted_tokens, float mean_confidence,
                        Workspace ws) = 0;
};

// A disabled adapter has no lease. The text specialization never calls it.
template<bool Enabled, class Adapter>
CapabilityCost capability_cost(const Adapter* adapter) {
    if constexpr (Enabled) return adapter->cost();
    else return {};
}

} // namespace hdlab
