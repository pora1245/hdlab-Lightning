#pragma once

#include "hdlab/capability_iface.hpp"
#include "sm80_common.hpp"
#include <cstddef>

namespace hdlab {

// One slot's prefill. The adapter supplies projected BF16 rows, a checked
// placeholder range and signed triplets. Text positions use the prior cut.
struct VisionBatch {
    uint64_t committed_pos{};
    int64_t rope_delta{};
    uint32_t rows{}, hidden{};
    std::span<const VisionSpan> spans{};
    std::span<uint16_t> embeddings{};
    std::span<int32_t> positions{};
};
struct TapSource {
    uint64_t tap_id{}, generation{};
    uint32_t rank{}, layer{}, active_rows{}, hidden{}, element_bytes{};
    std::span<const std::byte> activations{};
};

using HookCopy = bool (*)(void*, const void*, uint64_t, void*);
bool host_hook_copy(void*, const void*, uint64_t, void*);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
bool device_hook_copy(void*, const void*, uint64_t, void*);
#endif

bool vision_bytes(bool enabled, std::span<const VisionSpan>, uint64_t& bytes);
bool tap_bytes(bool enabled, const TapBuffer*, uint64_t& bytes);
bool inject_projected(const VisionBatch&, int64_t& candidate_delta, HookCopy, void* stream);
bool record_layer(const TapBuffer&, const TapSource&, HookCopy, void* stream);

// Select once at dispatch. No hook pointer loads in the disabled variant.
// Admission rejects image payloads for a disabled adapter via vision_bytes.
template<bool Enabled>
bool splice_vision(const VisionBatch* batch, int64_t* candidate_delta,
                   HookCopy copy = host_hook_copy, void* stream = nullptr) {
    if constexpr (!Enabled) return true;
    else return batch && candidate_delta && inject_projected(*batch, *candidate_delta, copy, stream);
}
template<bool Enabled>
bool record_tap(const TapBuffer* tap, const TapSource* src,
                HookCopy copy = host_hook_copy, void* stream = nullptr) {
    if constexpr (!Enabled) return true;
    else return tap && src && record_layer(*tap, *src, copy, stream);
}

// Absolute text position after applying the latest committed offset.
HDLAB_HD constexpr bool text_position(uint64_t pos, int64_t delta, int64_t& out) {
    if (pos > INT64_MAX || (delta > 0 && pos > uint64_t(INT64_MAX - delta))) return false;
    out = int64_t(pos) + delta;
    return true;
}

} // namespace hdlab
