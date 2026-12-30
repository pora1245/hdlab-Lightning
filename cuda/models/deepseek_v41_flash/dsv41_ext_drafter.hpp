// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_linear.cuh"
#include "core/sampling_ops.hpp"
#include "quant/bf16/bf16.hpp"
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hdlab::dsv41 {

enum class DrafterKind { NoLearn, NativeDSpark, DFlash2, Eagle3 };

struct ExtDrafterConfig {
    DrafterKind kind{};
    unsigned num_layers{}, hidden_size{}, draft_hidden_size{}, intermediate_size{};
    unsigned num_attention_heads{}, vocab_size{}, max_block_k{}, markov_rank{};
    bool has_confidence_head{}, shares_target_lm_head{};
    float rms_norm_eps = 1.e-6f;
    std::vector<unsigned> target_layer_ids;
    bool sparse_mla{};
    unsigned tap_width() const { return hidden_size * target_layer_ids.size(); }
};

// All matrices are [output,input]. Host ranks retain mapped checkpoint storage.
// The caller owns the CUDA weight arena and any shared target head.
struct ExtMatrix {
    const uint16_t *bf16{};
    unsigned rows{}, cols{};
    fitq20::Fitq20Weight fq{};
    static ExtMatrix quantized(const fitq20::Fitq20Weight &w) { return {nullptr, w.rows, w.cols, w}; }
};
struct Weights;
struct Vocab;
struct ExtTargetHead {
    ExtMatrix weight;
    unsigned offset{}; // First global token. TP shards are valid only without Markov decoding.
    static ExtTargetHead bind(const Weights &, Vocab shard, unsigned target_hidden_size);
};
struct ExtDrafterLayer {
    ExtMatrix input_norm, q, k, v, o, post_norm, gate, up, down;
};
struct ExtDrafterRank {
    ExtDrafterConfig config;
    ExtMatrix fc, norm, output_proj, confidence, markov_embed, markov_head;
    ExtTargetHead head;
    std::vector<ExtDrafterLayer> layers;
    uint64_t workspace_bytes(unsigned batch, unsigned k) const;
private:
    friend class ExtDrafterCheckpoint;
    std::shared_ptr<const void> host_mapping_;
};

// config.json uses hidden_size for the target width, draft_hidden_size
// for the decoder width and intermediate_size for SwiGLU. Each layer uses
// input_layernorm, self_attn.{q,k,v,o}_proj, post_attention_layernorm and
// mlp.{gate,up,down}_proj. Top-level tensors are fc, norm, optional
// confidence_head, markov_head.{embed,head}, and either lm_head or a shared
// target projection (with output_proj when widths differ). All use .weight.
class ExtDrafterCheckpoint {
    struct Impl;
    std::shared_ptr<const Impl> impl_;
    explicit ExtDrafterCheckpoint(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
public:
    static ExtDrafterCheckpoint open(const std::string &directory);
    const ExtDrafterConfig &config() const;
    // Exact resident allocation, including alignment and shared signs once.
    // Add rank.workspace_bytes(batch,k) for each concurrent execution stream.
    uint64_t plan_vram_bytes() const;
    // Resident weights plus one proposal workspace. Caller-owned input,
    // output and target head are excluded from both plans.
    uint64_t plan_vram_bytes(unsigned batch, unsigned k, ExtTargetHead target = {}) const;
    uint64_t planned_workspace(unsigned batch, unsigned k, unsigned shard_rows, unsigned head_a8) const;
    ExtDrafterRank host_rank(ExtTargetHead target = {}) const;
    using Copy = void (*)(void *dst, const void *src, size_t bytes);
    ExtDrafterRank stage_rank(void *arena, uint64_t bytes, Copy copy, ExtTargetHead target = {}) const;
    ExtDrafterRank load_rank(void *device_arena, uint64_t bytes, ExtTargetHead target = {}) const;
};

// Inverse GPT-2 byte alphabet. A piece need not end on a UTF-8 boundary.
std::string decode_byte_level_bpe(std::string_view piece);

// One history per request. Feed only newly committed bytes, including split UTF-8.
// Multiple switchers can share the same resident ranks.
class DomainDrafterSwitcher {
    std::shared_ptr<const ExtDrafterRank> general_, korean_;
    std::vector<uint8_t> history_;
    size_t next_{}, used_{}, hangul_{}, warmup_remaining_{};
    // Accumulate up to three incomplete UTF-8 bytes across token boundaries.
    unsigned pending_{}, codepoint_{}, minimum_{};
    float enter_, leave_;
    bool ko_{};
    void push(unsigned cp);
public:
    DomainDrafterSwitcher(std::shared_ptr<const ExtDrafterRank> general,
                          std::shared_ptr<const ExtDrafterRank> korean,
                          size_t window = 256, float enter = .25f, float leave = .15f,
                          size_t min_warmup_samples = 8);
    const ExtDrafterRank *update(std::string_view utf8);
    const ExtDrafterRank *current() const;
    float ko_ratio() const { return used_ ? float(hangul_) / used_ : 0.f; }
};

struct DrafterRoute {
    DrafterKind kind;
    unsigned k;
    const ExtDrafterRank *rank{};
};
struct DualDrafterRouter {
    static DrafterRoute route(unsigned concurrency, bool is_priority, bool dp_attention_active,
                              bool has_dflash2, bool has_eagle3, bool has_native_dspark);
    static DrafterRoute route(unsigned concurrency, bool is_priority, bool dp_attention_active,
                              const DomainDrafterSwitcher &, const ExtDrafterRank *eagle,
                              bool has_native_dspark);
};

// BF16 taps in config order [tap,batch,k,hidden_size]. With broadcast_taps,
// [tap,batch,hidden_size] is reused across the block. BF16 seeds
// [batch,k,draft_hidden_size] add token/noise/position features after fc.
// Supply position-specific seeds for EAGLE-3 and all multi-row broadcast blocks.
// DFly2 adds the three target index planes to block-local attention.
// The target owns the FP4 pages and committed selection. IDs are physical
// rows, so proposal never walks a mutable logical page table.
struct ExtMlaContext {
    const uint8_t *pages{};
    const int *top{}; // [3,512] for target indexers 28,32,36
    unsigned start{}, capacity{}, page_size{};
    HDLAB_HD int selected(unsigned plane, unsigned j) const {
        if (!pages || !top || plane >= 3 || j >= 512 || !page_size) return -1;
        int id = top[plane*512+j];
        return unsigned(id) < capacity ? id : -1;
    }
    HDLAB_HD float value(unsigned id, unsigned d) const {
        auto block = pages + size_t(id/page_size) * page_size * 384;
        unsigned row = id % page_size;
        auto data = block + row * 352;
        if (d >= 448) return quant::from_bf16(quant::load16(data + 224 + 2*(d-448)));
        unsigned mag = block[352 * page_size + row * 32 + d/16] & 127;
        float scale = mag < 8 ? mag * 0x1p-9f : mag == 127 ? 0.f : quant::as_float((mag+960u)<<20);
        unsigned code = (data[d/2] >> (4*(d&1))) & 15;
        float a = ((0xc8643210u >> (4*(code&7))) & 15) * (.5f * scale);
        return code & 8 ? -a : a;
    }
};

struct ExtDraftInput {
    unsigned batch{}, k{};
    const uint16_t *taps{}, *seeds{};
    const int *anchors{}; // [batch] previous global token, required for Markov
    float confidence_cutoff{};
    bool broadcast_taps{};
};
struct ExtDraftStep {
    int tokens[16]; // best first, smaller token wins ties, -1 pads short heads
    float logits[16];
    float confidence;
};
// Merge disjoint vocabulary shards and normalize the global Top-16.
DraftProposal external_distribution(std::span<const ExtDraftStep> steps, unsigned stride, unsigned vocab);

struct ExtDraftOutput {
    ExtDraftStep *steps{}; // [batch,k]
    unsigned *lengths{};  // [batch] prefix before first low confidence
};
struct ExtHostProposals {
    std::vector<ExtDraftStep> steps;
    std::vector<unsigned> lengths;
};
// Optional context is [batch], device-resident during CUDA graph replay.
ExtHostProposals propose_host_ref(const ExtDrafterRank &, const ExtDraftInput &, const ExtMlaContext * = nullptr);
DispatchStatus eagle3_propose_rank(const ExtDrafterRank &, const ExtDraftInput &, ExtDraftOutput,
                                   Workspace, unsigned sms = 0, const ExtMlaContext * = nullptr);
DispatchStatus dflash2_propose_rank(const ExtDrafterRank &, const ExtDraftInput &, ExtDraftOutput,
                                    Workspace, unsigned sms = 0, const ExtMlaContext * = nullptr);

namespace ext_detail {
// Single source of truth for the allocation plan and CUDA views.
struct Scratch {
    uint16_t *features{}, *hidden{}, *norm{}, *q{}, *key{}, *v{}, *gate{}, *up{}, *predecessor{};
    float *logits{}, *bias{}, *confidence{};
    ExtDraftStep *partials{};
    unsigned tiles{};
    Workspace linear;
    uint64_t bytes{};
    Scratch(const ExtDrafterRank &, unsigned batch, unsigned k, Workspace = {});
};
bool valid_input(const ExtDrafterRank &, const ExtDraftInput &, const ExtMlaContext * = nullptr);
std::vector<float> attention_ref(const ExtDrafterConfig &, const ExtDraftInput &, unsigned plane,
                                 std::vector<float> q, std::vector<float> keys, const std::vector<float> &v,
                                 const ExtMlaContext *);
} // namespace ext_detail
} // namespace hdlab::dsv41
