#pragma once
#include "core/sm80_common.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace hdlab::dsv41 {

constexpr int mla_window_rows(int length, int start) {
    return length <= 65 ? 192 : length + std::min(127, start);
}

HDLAB_HD constexpr int rebase_dense_id(int id, int delta) {
    return id < 0 ? id : id + delta;
}

constexpr int64_t exact_replay_floor(int decoder_layers, int sliding_window, int max_draft_k) {
    return int64_t(decoder_layers) * sliding_window + max_draft_k + 1;
}

enum class CedMode : unsigned { Off, Exact, Fast };
struct CedGeometry {
    int layers = 40, cut = 20, window = 128, block = 128;
    bool supported = true;
};
struct CedPlan {
    enum Span { EncoderOnly, Crossing, Full };
    int end{}, split{}, tail{}, cut{};
    static constexpr CedPlan make(int p, CedGeometry g, CedMode mode, bool draft) {
        if (p < 0) throw std::invalid_argument("negative prefill end");
        if (!g.supported || mode == CedMode::Off || g.cut < 0 || g.cut >= g.layers ||
            g.window <= 0 || g.block <= 0) return {p};
        const int64_t warm = int64_t(g.layers-g.cut-1)*(g.window-1);
        const int64_t need = (mode == CedMode::Exact ? warm : 0) + g.window + (draft ? g.block : 0);
        const int64_t tail = (need+g.block-1)/g.block*g.block;
        if (tail > INT32_MAX) return {p};
        return {p, std::max(0, p/g.block*g.block-int(tail)), int(tail), g.cut};
    }
    constexpr Span classify(int start, int length) const {
        if (start < 0 || start > end || length < 0 || length > end-start)
            throw std::invalid_argument("CED span outside prompt");
        return start >= split ? Full : start + length <= split ? EncoderOnly : Crossing;
    }
    constexpr int crossing_prefix(int start,int length) const {
        return classify(start,length)==Crossing ? split-start : 0;
    }
    constexpr bool publishable(int pos) const { return !split || pos >= split + tail; }
};

// A direct 192-slot ring can receive at most 65 new rows without
// overwriting any of the 127 preceding causal keys. An encoder gap is
// private until at least these 127 full rows have actually been produced.
constexpr bool direct_window_span(int start, int rows, int floor, bool kv_only) {
    return !kv_only && rows > 0 && rows <= 65 && floor >= 0 && start >= floor &&
           (!floor || start-floor >= 127);
}

template<class Windows>
bool direct_windows_ready(const Windows &windows, int start) {
    return std::all_of(windows.begin(),windows.end(),[=](const auto &w) {
        return !w.pending && w.len == start;
    });
}

// Owned by the execution slot. Only advance after every rank joined.
struct CedProgress {
    int endpoint{}, floor{}, valid_after{};
    void check(int start, CedPlan plan) const {
        if (floor && (start < floor || endpoint != plan.end || floor > plan.split))
            throw std::invalid_argument("stale CED continuation");
    }
    void commit(CedPlan plan, int start, int rows) {
        check(start, plan);
        if (plan.classify(start,rows) == CedPlan::EncoderOnly)
            *this = {plan.end, start+rows, plan.split+plan.tail};
        if (plan.classify(start,rows)==CedPlan::Crossing)
            *this = {plan.end, plan.split, plan.split+plan.tail};
        if (start+rows >= valid_after) *this = {};
    }
};

struct YocoConfig {
    int replay_tokens{0};
    int encoder_layers{21}; // includes the shared KV and index producer at L20
    int total_layers{40};
    int sliding_window{128};
    int max_draft_k{15};
    // With replay enabled, bounded (approximate) replay retains at least one
    // window plus rollback. Exact replay covers a window per decoder layer.
    bool exact{false};
};

struct YocoPrefillPlan {
    bool active{};
    int full_tokens{};
    int replay_start{};
    int replay_count{};
    int encoder_end_layer{}; // exclusive

    static constexpr YocoPrefillPlan plan(int prompt_tokens, bool is_prefill, const YocoConfig& cfg) {
        if (prompt_tokens < 0 || cfg.replay_tokens < 0 || cfg.encoder_layers < 1 ||
            cfg.encoder_layers > cfg.total_layers || cfg.sliding_window < 0 || cfg.max_draft_k < 0)
            throw std::invalid_argument("invalid YoCo prefill shape");

        int count = prompt_tokens;
        if (is_prefill && cfg.replay_tokens && cfg.encoder_layers < cfg.total_layers) {
            const int windows = cfg.exact ? cfg.total_layers - cfg.encoder_layers : 1;
            const int64_t floor = exact_replay_floor(windows, cfg.sliding_window, cfg.max_draft_k);
            count = int(std::min<int64_t>(prompt_tokens, std::max<int64_t>(cfg.replay_tokens, floor)));
        }
        return {count < prompt_tokens, prompt_tokens, prompt_tokens - count, count, cfg.encoder_layers};
    }

    constexpr bool layer_uses_replay(int layer) const {
        return active && layer >= encoder_end_layer;
    }
    constexpr double estimated_decoder_compute_ratio() const {
        return full_tokens ? double(replay_count) / full_tokens : 1.0;
    }

    struct RowSlice {
        int row_offset, row_count;
        // L21-23 reuse the encoder's Top-512 entries. Keep the allocation
        // base intact for the next chunk and move only the current view.
        constexpr int *top_rows(int *base) const { return base + std::size_t(row_offset) * 512; }
    };

    // chunk_start is prompt-relative. The returned offset is chunk-relative.
    constexpr RowSlice slice_rows_for_layer(int layer, int chunk_start, int chunk_len) const {
        if (chunk_start < 0 || chunk_start > full_tokens || chunk_len < 0 ||
            chunk_len > full_tokens - chunk_start)
            throw std::invalid_argument("YoCo chunk outside prompt");
        if (!layer_uses_replay(layer)) return {0, chunk_len};
        const int offset = std::max(0, replay_start - chunk_start);
        if (offset >= chunk_len) return {0, 0};
        return {offset, chunk_len - offset};
    }
};

} // namespace hdlab::dsv41
