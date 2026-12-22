#pragma once
#include "qwen38_descriptor.hpp"
#include "core/verify_rollback.hpp"

namespace hdlab::qwen38 {
// Down has already applied the routing probability. Each input row has
// ten independent contiguous H-wide contributions in original route order.
bool moe_combine(std::span<const float> dbuf, std::span<float> output, uint32_t width = hidden);
bool route(std::span<const float> logits, std::span<Route> output);
// Stream-major activations. The two projections supply mix and inject logits.
bool hc_mix(std::span<const float> streams, std::span<const float> mix,
            std::span<float> hidden_out);
bool hc_inject(std::span<float> streams, std::span<const float,4> gates,
               std::span<const float> block);

struct PleConstants {
#ifdef HDLAB_MODEL_QWEN4_35B
    // Live binding must supply all three table_const tensors before use.
    uint64_t head_offsets[16]{}, head_vocab_sizes[16]{}, layer_multipliers[3]{};
#else
    // Defaults for the asset-free Qwen 3.8 simulator only.
    uint64_t head_offsets[16] = {0,20000003,40000026,60000059,80000106,100000165,
        120000228,140000297,160000374,180000455,200000548,220000655,240000802,
        260000955,280001114,300001275};
    uint64_t head_vocab_sizes[16] = {20000003,20000023,20000033,20000047,20000059,
        20000063,20000069,20000077,20000081,20000093,20000107,20000147,20000153,
        20000159,20000161,20000171};
    uint64_t layer_multipliers[3] = {23703573157769ULL,20109073645365ULL,8052911324071ULL};
#endif
};
struct Tail {
    uint64_t last_eos{HDLAB_NO_POS};
    uint32_t ids[2]{}, count{};
};
using PleRows = std::array<uint64_t,16>;
bool ple_ids(const PleConstants&, const Tail&, uint32_t token, PleRows&);
// Immutable after bind. Validate checkpoint constants once for dense UVA
// gathers. The reference ple_ids path remains available for other plans.
class PleIndex {
    PleConstants c{};
    uint64_t reciprocal[16]{};
public:
    bool bind(const PleConstants& constants) {
        PleRows probe;
        if (!ple_ids(constants,{},0,probe)) return false;
        c = constants;
        for (unsigned i = 0; i < 16; ++i)
            reciprocal[i] = UINT64_MAX/c.head_vocab_sizes[i];
        return true;
    }
    bool ids(const Tail& tail,uint32_t token,PleRows& out) const {
        if (token >= vocab || tail.count > 2) return false;
        const auto prev = tail.count ? tail.ids[tail.count-1] : eos_id;
        const auto older = tail.count == 2 ? tail.ids[0] : eos_id;
        if (prev >= vocab || older >= vocab) return false;
        uint64_t h = token*c.layer_multipliers[0] ^ prev*c.layer_multipliers[1];
        for (unsigned i = 0; i < 16; ++i) {
            if (i == 8) h ^= older*c.layer_multipliers[2];
            // Negative signed hash = -1 - ~h. The high product estimates
            // floor(x/n) exactly or one low, so one subtraction suffices.
            const auto n = c.head_vocab_sizes[i];
            const auto x = h >> 63 ? ~h : h;
            const uint64_t q = (__uint128_t(x)*reciprocal[i]) >> 64;
            auto r = x-q*n;
            if (r >= n) r -= n;
            out[i] = c.head_offsets[i]+(h >> 63 ? n-1-r : r);
        }
        return true;
    }
};
void advance(Tail&, uint32_t token, uint64_t position);
DispatchStatus decode_ple(const TableDescriptor&, std::span<const StorageView>, MatrixView, Workspace);

// Q and K are L2 normalized, Q includes the attention scale. Inputs are
// token-major, then head. GDN state is [head, value, key].
struct GdnBatch {
    uint32_t heads{gdn_heads}, keys{key_heads}, dim{state_dim};
    uint64_t first{}, end{};
    std::span<const float> q{}, k{}, v{}, decay{}, beta{};
    std::span<float> output{};
};
bool gdn_scan(const GdnBatch&, std::span<float> state, uint64_t& cut);
bool causal_conv(std::span<float> history, std::span<const float> weights,
                 std::span<const float> input, std::span<float> output, uint64_t position);

struct PleMix {
    std::span<const float> key, value, norm_key, norm_query, norm_conv, conv;
    std::span<float> hyper;
};
// Emit a prospective ring write. The caller publishes only accepted rows.
bool ple_mix(PleMix, std::span<const float> history, uint64_t pos, std::span<float> next);

using QsaPlane = quant::rht_kv::Page<head_dim>;
struct alignas(16) Bf16Plane { uint16_t data[page_tokens][head_dim]{}; };
template<class Plane>
struct Page {
    Plane k[kv_heads]{}, v[kv_heads]{};
    float pooled[page_tokens/pool_ratio][index_dim]{};
};
using QsaPage = Page<QsaPlane>;
using Bf16Page = Page<Bf16Plane>;
static_assert(sizeof(Bf16Page) == page_tokens*bf16_stride);
static_assert(sizeof(QsaPage) == page_tokens*source_stride && alignof(QsaPage) == 16);
HDLAB_HD constexpr bool rotate_v(RhtKvPolicy p) {
    return p.kv_format == KvFormat::RhtInt8Kv && p.v_rot_enabled;
}
struct RawKeys { float key[pool_ratio][index_dim]{}; };
struct Selection { float score; uint32_t group; };
enum class AttentionPath { Prefill, Decode };
constexpr AttentionPath attention_path(uint32_t step_kind) {
    return step_kind == 1 ? AttentionPath::Prefill : AttentionPath::Decode;
}
// Append and decode receive normalized, position-encoded K and Q.
bool prepare_qk(std::span<float> x, std::span<const float> norm,
                std::span<const int32_t,3> positions);
bool append_qsa(QsaPage&, RawKeys&, uint64_t position, std::span<const float> k,
                std::span<const float> v, std::span<const float> index_key,
                RhtKvPolicy policy = {});
bool append_qsa(Bf16Page&, RawKeys&, uint64_t position, std::span<const float> k,
                std::span<const float> v, std::span<const float> index_key);
bool copy_prefix(const QsaPage& src, uint32_t valid, QsaPage& dst);
bool select_groups(std::span<const QsaPage* const> pages, uint32_t length,
                   std::span<const float> index_q, std::span<Selection> scratch,
                   uint32_t& selected);
// Optional lse_out points to one [q_heads] row of natural-log normalizers.
// With LSE requested, zero groups or zero length means an empty local set.
bool qsa_decode(std::span<const QsaPage* const> pages, uint32_t length,
                std::span<const Selection> groups, std::span<const float> q,
                std::span<float> output, float* lse_out = nullptr,
                RhtKvPolicy policy = {}, std::span<const float> gate = {});
bool qsa_decode(std::span<const Bf16Page* const> pages, uint32_t length,
                std::span<const Selection> groups, std::span<const float> q,
                std::span<float> output, float* lse_out = nullptr, std::span<const float> gate = {});
bool select_groups(std::span<const Bf16Page* const> pages, uint32_t length,
                   std::span<const float> index_q, std::span<Selection> scratch,
                   uint32_t& selected);
bool apply_mrope(std::span<float> head, std::span<const int32_t,3> positions);
} // namespace hdlab::qwen38
