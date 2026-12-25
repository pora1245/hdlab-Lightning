#pragma once
#include "core/static_arena.hpp"
#include "hdlab_backend_abi.h"
#include "quant/rht_kv/rht_kv.hpp"
#include <array>
#include "qwen38_lora.hpp"
#include <string_view>
// Fixed 2560-wide HC, 512-expert MoE and GQA12 specializations.
#if !defined(HDLAB_MODEL_QWEN4_35B) && !defined(HDLAB_QWEN38_SCALED_TEST)
#define HDLAB_QWEN38_FIXED_TILES 1
#endif

namespace hdlab::qwen38 {
#ifdef HDLAB_MODEL_QWEN4_35B
inline constexpr uint32_t layers = 40, gdn_layers = 30, qsa_layers = 10;
inline constexpr std::array<unsigned,5> default_taps{1,10,19,28,37};
#else
inline constexpr uint32_t layers = 48, gdn_layers = 36, qsa_layers = 12;
inline constexpr std::array<unsigned,5> default_taps{1,12,23,34,45};
#endif
inline constexpr uint32_t context = 262144;
#ifdef HDLAB_MODEL_QWEN4_35B
inline constexpr uint32_t hidden = 2048, vocab = 248320;
inline constexpr uint32_t q_heads = 16, ple_rows = 160003584, eos_id = 248044, image_id = 248056;
inline constexpr uint32_t experts = 256, top_k = 8, expert_width = 512;
inline constexpr uint32_t shared_experts = 1, shared_width = 512;
inline constexpr uint32_t gdn_heads = 32, key_heads = 16, state_dim = 128;
#elif defined(HDLAB_QWEN38_SCALED_TEST)
// Same execution graph, with smaller matrices for the host checkpoint test.
inline constexpr uint32_t hidden = 64, vocab = 64, experts = 512, top_k = 10;
inline constexpr uint32_t expert_width = 16, shared_width = 16, shared_experts = 1;
inline constexpr uint32_t gdn_heads = 2, key_heads = 1, state_dim = 16, q_heads = 2;
inline constexpr uint32_t ple_rows = 1024, eos_id = 62, image_id = 63;
#else
inline constexpr uint32_t hidden = 2560, vocab = 248320;
inline constexpr uint32_t q_heads = 24, ple_rows = 320001536, eos_id = 248044, image_id = 248056;
inline constexpr uint32_t experts = 512, top_k = 10, expert_width = 640;
inline constexpr uint32_t shared_experts = 1, shared_width = 640;
#ifdef HDLAB_QWEN38_TEST_GDN32
inline constexpr uint32_t gdn_heads = 32;
#else
inline constexpr uint32_t gdn_heads = 48;
#endif
inline constexpr uint32_t key_heads = 16, state_dim = 128;
#endif
inline constexpr uint32_t channels = (2 * key_heads + gdn_heads) * state_dim;
inline constexpr uint32_t kv_heads = 2, head_dim = 256;
inline constexpr uint32_t index_dim = 128, pool_ratio = 4, index_top_k = 512; // indexer_budget (2048 tokens) / pool_ratio (4)
// Strict retains the original selection budget in pooled groups.
inline constexpr uint32_t strict_index_top_k = 2048;
inline constexpr uint32_t ple_layer = 1, ple_width = hidden/16;
inline constexpr uint64_t ple_bytes = uint64_t(ple_rows) * (ple_width + 2);
inline constexpr uint64_t recurrent_bytes = 4ULL * gdn_heads * state_dim * state_dim;
HDLAB_HD constexpr uint64_t stored_recurrent_bytes(bool bf16) {
    return bf16 ? recurrent_bytes/2 : recurrent_bytes;
}
inline constexpr uint32_t verify_rows = 8;
// FP32 post-convolution Q, K, V and the two scalar gates per value head.
inline constexpr uint64_t verify_journal_bytes =
    4ULL * verify_rows * gdn_layers * (channels + 2*gdn_heads);
inline constexpr uint64_t tree_scratch_bytes = verify_rows * recurrent_bytes;

inline constexpr uint64_t conv_bytes = 4ULL * 3 * channels;
inline constexpr uint64_t ring_bytes = 4ULL * pool_ratio * index_dim;
inline constexpr uint64_t base_state = gdn_layers * (recurrent_bytes + conv_bytes) +
                                      4ULL * 9 * 4 * hidden + qsa_layers * ring_bytes;
inline constexpr uint32_t source_stride =
    2 * kv_heads * (head_dim + sizeof(float)) + index_dim * sizeof(float) / pool_ratio;
inline constexpr uint64_t mib = 1ULL << 20;
// Each ABI entry reserves a shared pool for its graph executables.
inline constexpr uint64_t graph_pool_bytes = 16ULL * mib;
inline constexpr uint64_t gib = 1ULL << 30;
inline constexpr uint32_t bf16_stride = 4*kv_heads*head_dim + index_dim*sizeof(float)/pool_ratio;
static_assert(source_stride == 1168);
#ifdef HDLAB_MODEL_QWEN4_35B
static_assert(tree_scratch_bytes == (16ULL<<20));
static_assert(base_state == 66179072 && ple_bytes == 20800465920ULL);
#elif !defined(HDLAB_QWEN38_SCALED_TEST) && !defined(HDLAB_QWEN38_TEST_GDN32)
static_assert(tree_scratch_bytes == (24ULL<<20));
static_assert(base_state == 118063104 && source_stride <= 1184 && ple_bytes == 51840248832ULL);

#endif

inline constexpr bool valid_policy(RhtKvPolicy p) {
    return (p.kv_format == KvFormat::RhtInt8K || p.kv_format == KvFormat::RhtInt8Kv ||
            p.kv_format == KvFormat::Bf16) && p.sign_mask_version == quant::rht_kv::sign_mask_version &&
        p.draft_kv_format == KvFormat::RhtInt8Kv &&
        p.draft_window_cap >= 2048 && p.draft_window_cap <= 4096 &&
        (p.draft_sink_tokens == 0 || p.draft_sink_tokens == 4 || p.draft_sink_tokens == 16);
}
using PolicyKey = std::array<uint32_t,7>;
inline constexpr PolicyKey policy_key(RhtKvPolicy p) {
    return {uint32_t(p.kv_format),p.v_rot_enabled,p.sign_mask_version,uint32_t(p.draft_kv_format),
            p.draft_window_cap,p.draft_sink_tokens,p.draft_kv_offload};
}
struct Role {
    std::string_view name{};
    QuantFormatId format{};
    uint32_t layer{HDLAB_NONE}, rotation_group{};
    bool host{}, sidecar{};
    explicit operator bool() const { return !name.empty(); }
};
// Resolve after Tier 3 has verified the container and expanded meta.names.
Role resolve_role(std::string_view tensor);
bool accepts_format(const Role&, QuantFormatId);
bool accepts(const Role&, const WeightView&);

// The active FITQ conversion uses unrotated int8row lookup tables, a
// rotated plain8 head, and signed Hadamard INT8 serving KV.
enum class Destination { Reject, Device, HostTable, Vision, ExternalMtp };
struct LoaderPlan {
    bool vision{}, mtp{};
    KvFormat cache{KvFormat::RhtInt8Kv};
    Destination place(std::string_view name, const WeightView&) const;
    bool compatible_group(const Role&, const WeightView&, const Role&, const WeightView&) const;
};

struct Weights {
    // Nominal ledger values for the asset-free simulator. Real binding supplies
    // measured aligned tensor extents, the digest and the table fd lease.
#ifdef HDLAB_MODEL_QWEN4_35B
    bool bf16_table{};
    uint64_t trunk{19 * gib}, vision{897862112}, mtp{1889257472};
#else
    uint64_t trunk{65 * gib + gib / 2}, vision{897862112}, mtp{1889257472};
#endif
    uint64_t block_drafter{5*hidden*2}, table_fd{}, data_offset{}, scales_offset{uint64_t(ple_rows)*ple_width};
    std::array<uint8_t,32> digest{}, sidecar_digest{}, vision_digest{}, tokenizer_digest{};
    uint64_t recipe_version{1}, draft_policy{}, live_scratch{};
};

// Bundle directory precedes the aligned state. Each page has its own validity
// and checksum record, even for private partial tails.
struct alignas(64) BundleHeader {
    uint64_t magic{}, layout{}, generation{}, bundle{}, version{}, salt{}, epoch{}, cut{};
    uint64_t prefix{}, last_eos{}, owner{}, state_owner{}, checksum{}, page_count{};
    uint32_t tail[2]{}, tail_count{}, sections{};
    ExecMode exec_mode{};
    uint32_t math_flags{};
    PolicyKey kv_policy{};
    uint64_t draft_checksum{};
    std::array<uint8_t,32> weights{}, drafter{}, vision{}, tokenizer{};
};
struct alignas(64) PageHeader {
    uint64_t index{}, valid{}, checksum{};
    int32_t tokens[page_tokens]{};
    uint64_t reserved[5]{};
};
struct SectionEntry {
    uint64_t offset{}, length{}, checksum{};
    uint32_t kind{}, layer{};
};

struct Descriptor {
    lora::Plan adapters;
    Descriptor() = default;
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    ModelDescriptor model{};
    LoaderPlan loader{};
    RhtKvPolicy policy{};
    bool dspark{};
    uint64_t draft_bundle_bytes{};
    bool valid_layout() const;
    std::array<LayerKind,layers> kinds{};
    std::array<LayerSpec,layers> specs{};
    std::array<StateSection,gdn_layers*2 + qsa_layers + 4> sections{};
    TablePart parts[2]{};
    TableDescriptor table{};
    TablePrefetchHint ple_prefetch{};
    ExecMode exec_mode{ExecMode::Strict};
    bool bf16_state{};
    // bit 0 denotes the decision-critical FP32 FMA router.
    uint32_t math_flags{1};
    uint64_t dbuf_bytes{}, journal_bytes{}, tree_bytes{}, l2_window_bytes{};
    ArenaRequest request{};
    ArenaPlan plan{};
    RankCapsC rank{};
    uint64_t layout_id{}, state_offset{}, pinned_tables{}, cache_tables{}, host_fixed{};
    bool build(const ArenaConfigC&, uint64_t generation, uint64_t available,
               const Weights& = {}, CapabilityCost encoder = {}, CapabilityCost drafter = {});
    bool caps(ModelCapsC&, uint64_t features) const;
};
} // namespace hdlab::qwen38
