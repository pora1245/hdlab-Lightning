#include "core/tap_vision_hooks.hpp"
#include "check.hpp"
#include <algorithm>
#include <array>

using namespace hdlab;
static unsigned copies;
static bool count_copy(void* dst, const void* src, uint64_t size, void* stream) {
    ++copies;
    return host_hook_copy(dst, src, size, stream);
}
static void disabled() {
    uint64_t bytes = UINT64_MAX;
    CHECK(tap_bytes(false, nullptr, bytes) && !bytes);
    CHECK(vision_bytes(false, {}, bytes) && !bytes);
    CHECK(splice_vision<false>(nullptr, nullptr, count_copy));
    CHECK(record_tap<false>(nullptr, nullptr, count_copy));
    auto cost = capability_cost<false, VisionAdapterIface>(nullptr);
    CHECK(!cost.launches && !cost.scratch_bytes && !cost.weights && !cost.host_bytes);
    cost = capability_cost<false, DrafterAdapterIface>(nullptr);
    CHECK(!cost.launches && !cost.slot_bytes && !cost.kv_bytes);
    CHECK(!copies);
}

static void drafter_lifecycle() {
    struct Adapter final : DrafterAdapterIface {
        DrafterConfig config{};
        DraftStrategy strategy() const noexcept override { return DraftStrategy::BlockTapDrafter; }
        CapabilityCost cost() const noexcept override { return {}; }
        bool init(const DrafterConfig& cfg, Workspace) override {
            config = cfg;
            return true;
        }
        bool tap_hidden(const TapBuffer& tap, StorageView hidden, Workspace) override {
            return std::ranges::equal(config.tap_layers, tap.layer_ids) && hidden.data == tap.data;
        }
        bool propose(StorageView, StorageView, const TapBuffer* tap, Workspace,
                     std::span<int32_t> candidates) override {
            if (!tap || candidates.size() != config.block_size) return false;
            std::ranges::fill(candidates, 42);
            return true;
        }
        bool update(std::span<const int32_t> accepted, float confidence, Workspace) override {
            return accepted.size() == 1 && accepted.front() == 42 &&
                   confidence >= config.confidence_threshold;
        }
    } adapter;
    DrafterAdapterIface& drafter = adapter;
    constexpr uint32_t layers[]{1, 4, 6, 7, 10, 12, 15};
    DrafterConfig cfg{{layers, 5}, TapAttnKind::FullAttention, 7, true, true, 0.75f};
    CHECK(drafter.init(cfg, {}));
    CHECK(adapter.config.tap_attn == TapAttnKind::FullAttention && adapter.config.shared_lm_head);
    CHECK(adapter.config.token_recycling && adapter.config.tap_layers.size() == 5);
    uint16_t hidden[5]{};
    TapBuffer tap{};
    tap.layer_ids = cfg.tap_layers;
    tap.data = hidden;
    CHECK(drafter.tap_hidden(tap, {hidden, sizeof(hidden)}, {}));
    int32_t candidates[7]{};
    CHECK(drafter.propose({}, {}, &tap, {}, candidates));
    CHECK(drafter.update({candidates, 1}, 0.75f, {}));

    CHECK(drafter.init({layers, TapAttnKind::SlidingAttention, 8, false, false, 0.5f}, {}));
    CHECK(adapter.config.tap_attn == TapAttnKind::SlidingAttention && adapter.config.block_size == 8);
    CHECK(!adapter.config.shared_lm_head && !adapter.config.token_recycling);
    CHECK(!drafter.tap_hidden(tap, {hidden, sizeof(hidden)}, {}));
}

static void vision() {
    uint16_t embedding[12]{};
    int32_t positions[18]{};
    uint16_t image[]{1, 2, 3, 4};
    int32_t axes[]{9, 9, 9, 9, 9, 9};
    int32_t next_axes[]{11, 11, 11, 11, 12, 11};
    VisionSpan spans[]{{1, 2, 2, -3, image, axes}, {4, 2, 2, -3, image, next_axes}};
    VisionBatch batch{10, -2, 6, 2, spans, embedding, positions};
    uint64_t size = 0;
    CHECK(!vision_bytes(false, spans, size));
    CHECK(vision_bytes(true, spans, size) && size == 64);
    int64_t candidate = 0;
    spans[1].first_row = 2;
    CHECK(!splice_vision<true>(&batch, &candidate, count_copy) && !copies);
    spans[1].first_row = 4;
    spans[1].rope_delta = -4;
    CHECK(!splice_vision<true>(&batch, &candidate, count_copy) && !copies);
    spans[1].rope_delta = -3;
    CHECK(splice_vision<true>(&batch, &candidate, count_copy) && copies == 4);
    CHECK(candidate == -3 && batch.rope_delta == -2);
    CHECK(embedding[0] == 0 && embedding[2] == 1 && embedding[5] == 4 && embedding[6] == 0);
    CHECK(embedding[8] == 1 && embedding[11] == 4 && positions[16] == 12);
    int64_t p = 0;
    CHECK(text_position(16, candidate, p) && p == 13);
    CHECK(!text_position(INT64_MAX, 1, p));
    batch.spans = {};
    CHECK(splice_vision<true>(&batch, &candidate, count_copy) && copies == 4);
    CHECK(candidate == -2);
}

static void tap() {
    copies = 0;
    std::array<std::byte, 48> dest{};
    std::array<std::byte, 16> src{};
    for (unsigned i = 0; i < src.size(); ++i) src[i] = std::byte(i);
    uint32_t ids[]{1, 4, 6, 7, 10};
    TapBuffer buffer{42, 5, 8, dest.size(), 1, 1, 2, 2, 2, ids, dest.data()};
    TapSource source{42, 5, 1, 0, 4, 2, 2, src};
    uint64_t size = 0;
    CHECK(tap_bytes(true, &buffer, size) && size == 40);
    CHECK(record_tap<true>(&buffer, &source, count_copy) && !copies);
    for (auto layer : ids) {
        source.layer = layer;
        CHECK(record_tap<true>(&buffer, &source, count_copy));
    }
    CHECK(copies == 5);
    for (size_t i = 0; i < 8; ++i) CHECK(dest[i] == std::byte{});
    for (size_t i = 8; i < dest.size(); ++i) CHECK(dest[i] == src[4 + i % 8]);
    ++source.generation;
    CHECK(!record_tap<true>(&buffer, &source, count_copy));
    --source.generation;
    --buffer.capacity_bytes;
    CHECK(!record_tap<true>(&buffer, &source, count_copy));
    ++buffer.capacity_bytes;
    buffer.offset_bytes = UINT64_MAX;
    CHECK(!record_tap<true>(&buffer, &source, count_copy));
    buffer.offset_bytes = 8;
    ids[1] = ids[0];
    CHECK(!record_tap<true>(&buffer, &source, count_copy));
    buffer.row_count = buffer.hidden = UINT32_MAX;
    CHECK(!tap_bytes(true, &buffer, size));
    CHECK(copies == 5);
}
int main() {
    disabled();
    drafter_lifecycle();
    vision();
    tap();
    std::puts("tap_vision_hooks passed");
}
