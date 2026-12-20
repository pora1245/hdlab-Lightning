#pragma once

#include "hdlab/capability_iface.hpp"
#include "hdlab/comm_iface.hpp"
#include "hdlab/table_store_iface.hpp"

namespace hdlab {

enum class LayerKind : uint32_t { RecurrentLinear, SparseFullAttn };
enum class RouterKind : uint32_t { None, Softmax, SigmoidBias, SqrtSoftplus };
enum class KvFormat : uint32_t {
    QsaFp8, MlaFp8Split, RhtInt8K, RhtInt8Kv, RhtInt8Latent, Bf16
};

struct RhtKvPolicy {
    KvFormat kv_format{KvFormat::RhtInt8Kv};
    bool v_rot_enabled{true};
    uint32_t sign_mask_version{1};
    KvFormat draft_kv_format{KvFormat::RhtInt8Kv};
    uint32_t draft_window_cap{4096};
    uint32_t draft_sink_tokens{16};
    bool draft_kv_offload{false};
};

struct MlaFp8Split {
    uint32_t nope_dim{}, rope_dim{};
    constexpr bool valid() const { return nope_dim <= 512 && rope_dim == 512 - nope_dim; }
    constexpr uint32_t vector_bytes() const {
        return valid() ? nope_dim + ((nope_dim + 511) / 512) * 8 + 2 * rope_dim : 0;
    }
};
enum class StateKind : uint32_t {
    Recurrent, Convolution, History, TokenTail, IndexRing, Window, RopeDelta, MtpHidden
};
struct StateSection {
    StateKind kind{};
    uint32_t layer{};
    uint64_t offset{}, bytes{}, alignment{};
};
struct LayerSpec {
    uint32_t heads{}, kv_heads{}, head_dim{}, pool_ratio{}, index_dim{};
    uint32_t kv_source{}, index_source{}, scale_group{}, fp8_variant{};
    uint64_t alignment{}, page_offset{}, page_bytes{};
    Dtype index_dtype{};
    Shard placement{};
    std::span<const WeightView> weights{};
    DispatchStatus (*run)(const LayerSpec&, MatrixView, Workspace){};
};

struct BundleLayout {
    uint64_t bundle_state_bytes[4]{}, bundle_page_bytes[4]{}, bundle_align[4]{};
};
struct ModelDescriptor : BundleLayout {
    uint32_t n_layers{}, hidden_dim{}, vocab_size{}, context_tokens{};
    std::span<const LayerKind> layer_kinds{};
    std::span<const LayerSpec> layers{};
    uint32_t moe_expert_count{}, moe_topk{};
    RouterKind router_kind{};
    KvFormat kv_format{};
    MlaFp8Split split{};
    uint64_t S_slot{}, state_align{}, kv_bytes_per_token{}, page_bytes{}, page_align{};
    std::span<const StateSection> state{};
    std::span<const TableDescriptor> tables{};
    std::span<const Collective> collectives{};
    Topology topology{Topology::Tp1Local};
    VisionAdapterIface* vision{};
    DrafterAdapterIface* drafter{};
    uint64_t layout_fingerprint{};
    RhtKvPolicy rht_kv{};
};

} // namespace hdlab
