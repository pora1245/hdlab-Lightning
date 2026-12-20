#pragma once
#include "core/tap_vision_hooks.hpp"
#include "draft_ring.hpp"
#include "core/verify_rollback.hpp"
#include "capabilities/weights.hpp"
#include <array>
#include <string_view>
#include <vector>

namespace hdlab::drafter {
using Digest = std::array<uint8_t,32>;
bool parse_sha256(std::string_view text, Digest& out);
inline constexpr uint64_t vxd_fingerprint = 0x0b3d4d3268c340a4ULL;
inline constexpr uint64_t vxd_token_tag = 0x70fc704111d8aec3ULL;
struct Target {
    Digest weights_sha256{}, tokenizer{};
    uint32_t hidden{}, vocab{}, layers{};
};
enum class Container { Fitq, Vxd };
struct LegacyMapping {
    uint64_t fingerprint{}, token_tag{};
    Digest weights_sha256{}, tokenizer{}, file_sha256{};
};
struct Sidecar {
    Container format{};
    Digest weights_sha256{}, tokenizer{}, file_sha256{};
    uint64_t fingerprint{}, token_tag{}, weights{}, scratch{};
    uint32_t hidden{}, vocab{}, layers{};
    // Published by the integrity-checked Tier 3 reader after exact role,
    // shape, offset, digest and sign validation. No file bytes are trusted here.
    bool verified{};
    std::span<const WeightView> views{};
    // IQ4_NL, Q4_K, Q8_0, BF16, F32 counts from the verified VXD directory.
    std::array<uint32_t,5> inventory{};
};
using Predict = bool (*)(std::span<const WeightView>, StorageView, StorageView,
                        const TapBuffer*, Workspace, std::span<const int32_t>,
                        std::span<int32_t>);
// Non-tap strategies have no tap lease. The policy is also used by the
// block adapter, which overrides the capture hook.
class DraftPolicy : public DrafterAdapterIface {
public:
    bool init(const DrafterConfig&, Workspace) override;
    bool tap_hidden(const TapBuffer&, StorageView, Workspace) override { return false; }
    bool update(std::span<const int32_t>, float, Workspace) override;
    uint32_t depth(uint32_t requested) const;
    uint64_t accepted() const { return accepted_; }
protected:
    uint32_t limit_{}, vocabulary_{};
    float threshold_{}, confidence_{1};
    uint64_t accepted_{};
    bool recycle_{true};
};
class SuffixDrafter final : public DraftPolicy {
public:
    DraftStrategy strategy() const noexcept override { return DraftStrategy::Suffix; }
    CapabilityCost cost() const noexcept override { return {}; }
    bool init(const DrafterConfig&, Workspace) override;
    bool update(std::span<const int32_t>, float, Workspace) override;
    bool propose(StorageView, StorageView, const TapBuffer*, Workspace,
                 std::span<int32_t>) override;
    // The direct-mapped CPU cache belongs to one sequence. Only verified
    // transitions and target draws may populate it.
    void remember(int32_t from, int32_t to);
    size_t candidates(std::span<const int32_t>, std::span<int32_t>) const;
    static size_t match(std::span<const int32_t> history, std::span<int32_t> out);
private:
    struct Transition { int32_t from{-1}, to{}; };
    std::array<Transition,256> cache_{};
};
class NativeMtpStub final : public DraftPolicy {
public:
    DraftStrategy strategy() const noexcept override { return DraftStrategy::NativeMtp; }
    CapabilityCost cost() const noexcept override { return {}; }
    bool propose(StorageView, StorageView, const TapBuffer*, Workspace,
                 std::span<int32_t>) override { return false; }
};
class ExternalMtpDrafter final : public DraftPolicy {
public:
    DraftStrategy strategy() const noexcept override { return DraftStrategy::ExternalMtp; }
    CapabilityCost cost() const noexcept override { return cost_; }
    bool init(const DrafterConfig&, Workspace) override;
    bool bind(const Target&, const Sidecar&, Predict, const LegacyMapping* = nullptr);
    bool bind_synthetic(uint32_t hidden, uint32_t vocab, uint64_t weight_bytes);
    bool vocab64k(std::span<const int32_t> ids);
    std::span<const int32_t> draft_ids() const noexcept { return ids_; }
    bool propose(StorageView, StorageView, const TapBuffer*, Workspace, std::span<int32_t>) override;
private:
    CapabilityCost cost_{};
    uint32_t hidden_{}, vocab_{};
    std::vector<int32_t> ids_;
    std::vector<WeightView> views_;
    Predict predict_{};
    bool synthetic_{};
};
struct TapConfig {
    uint64_t generation{}, tap_id{}, kv_bytes{}, weights{};
    uint32_t hidden{}, vocab{}, rows{}, layers{};
    std::vector<uint32_t> layer_ids{};
    uint64_t scratch{};
    DraftLayout layout{};
    uint32_t slots{1};
};
using BlockPredict = bool (*)(std::span<const WeightView>, const WeightView* head,
    TapAttnKind, StorageView history, StorageView hidden, const TapBuffer&, Workspace,
    std::span<int32_t>, std::span<float> confidence);
// A bound executor supplies unrotated head vectors. The ring owns RoPE,
// quantization and the inverse transform used by the output projection.
using BlockProject = bool (*)(std::span<const WeightView>, int32_t token, uint64_t pos,
    std::span<float> keys, std::span<float> values);
using RingPredict = bool (*)(std::span<const WeightView>, const WeightView* head,
    TapAttnKind, StorageView history, StorageView hidden, const TapBuffer&, Workspace,
    const DraftRing&, std::span<int32_t>, std::span<float> confidence);
struct BlockWeights {
    std::span<const std::string_view> tensors{};
    const WeightView* lm_head{};
    bool shared_lm_head{};
    BlockProject project{};
    RingPredict predict{};
};
class BlockTapDrafter final : public DraftPolicy {
public:
    DraftStrategy strategy() const noexcept override { return DraftStrategy::BlockTapDrafter; }
    CapabilityCost cost() const noexcept override { return cost_; }
    bool init(const DrafterConfig&, Workspace) override;
    ~BlockTapDrafter() override;
    DraftRing* ring(unsigned slot) { return slot < rings_.size() ? &rings_[slot] : nullptr; }
    bool select(unsigned slot, int32_t root = -1);
    bool bound_ring() const { return project_ && ring_predict_; }
    bool matches(DraftLayout l,unsigned slots) const {
        return config_.layout.window == l.window && config_.layout.sink == l.sink &&
               config_.slots == slots;
    }
    bool publish(unsigned slot, uint64_t pos, int32_t token);
    uint32_t candidate_count() const { return produced_; }
    float mean_confidence() const { return mean_; }
    uint64_t allocated_device_bytes() const;
    uint64_t tap_bytes() const { return storage_.size()*sizeof(uint16_t); }
    TapAttnKind attention() const { return attention_; }
    // One BF16 activation plane per call, in config.tap_layers order.
    bool tap_hidden(const TapBuffer&, StorageView, Workspace) override;
    bool update(std::span<const int32_t>, float, Workspace) override;
    bool bind(TapConfig, const fitq10::Container&, BlockWeights, BlockPredict);
    bool bind(TapConfig, Predict, std::span<const WeightView>);
    bool bind_synthetic(TapConfig);
    // Live owns projection and sampling. This adapter owns the per-slot rings.
    bool bind_activations(TapConfig);
    bool lease(uint64_t id, uint64_t generation, uint32_t first, uint32_t count,
               std::span<const uint32_t> layers, uint64_t offset, uint64_t capacity,
               TapBuffer& out);
    bool capture(const TapBuffer&, const TapSource&);
    bool propose(StorageView, StorageView, const TapBuffer*, Workspace, std::span<int32_t>) override;
private:
    TapConfig config_{};
    std::byte* allocation_{};
    float* device_scratch_{};
    BlockProject project_{};
    RingPredict ring_predict_{};
    std::vector<DraftRing> rings_;
    DraftRing* current_{};
    int32_t root_{-1};
    bool has_root_{};
    std::array<int32_t,DraftLayout::slack> pending_{};
    bool append_token(DraftRing&,int32_t);
    BlockPredict predict_block_{};
    WeightView head_{};
    bool shared_{};
    TapAttnKind attention_{};
    std::vector<float> scores_;
    std::vector<uint8_t> seen_;
    CapabilityCost cost_{};
    TapBuffer live_{};
    std::vector<uint16_t> storage_;
    std::vector<WeightView> views_;
    Predict predict_{};
    size_t recorded_{};
    uint32_t produced_{};
    float mean_{-1};
    bool valid(const TapBuffer&) const;
    bool configure(TapConfig,bool activations = false);
};

using DFlash2TapClient = BlockTapDrafter;

// Parent indices refer to the local list including the pending root at 0.
bool candidate_tree(VerifyKind, uint32_t start, uint64_t cut, uint32_t depth,
                    std::span<const int32_t> tokens, std::span<const uint32_t> parents,
                    std::span<VerifyNode> nodes, std::span<uint32_t> visibility);
struct Pressure {
    uint32_t requested{}, active{}, max_active{}, verifying{}, cap{};
    uint64_t deadline_slack{}, cost_per_token{}, decode_cost{};
    bool scratch{}, queued{};
};
uint32_t admitted_depth(Pressure);
} // namespace hdlab::drafter
