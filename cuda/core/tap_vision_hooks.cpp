#include "tap_vision_hooks.hpp"

#include <cstring>

namespace hdlab {

bool host_hook_copy(void* dst, const void* src, uint64_t size, void*) {
    std::memmove(dst, src, size);
    return true;
}
#ifdef __CUDACC__
bool device_hook_copy(void* dst, const void* src, uint64_t size, void* stream) {
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyDefault,
                           static_cast<cudaStream_t>(stream)) == cudaSuccess;
}
#endif

bool vision_bytes(bool enabled, std::span<const VisionSpan> spans, uint64_t& bytes) {
    uint64_t total = 0;
    if (!enabled && !spans.empty()) return false;
    for (const auto& s : spans) {
        uint64_t elements = uint64_t(s.token_count) * s.hidden;
        if (!elements || elements != s.embeddings.size() ||
            uint64_t(s.token_count) * 3 != s.positions.size() ||
            !checked_mul(elements, sizeof(uint16_t), elements) ||
            !checked_add(total, elements, total) ||
            !checked_add(total, s.positions.size_bytes(), total)) return false;
    }
    bytes = total;
    return true;
}

bool inject_projected(const VisionBatch& b, int64_t& candidate_delta, HookCopy copy, void* stream) {
    uint64_t bytes = 0;
    if (!vision_bytes(true, b.spans, bytes)) return false;
    if (!bytes) {
        candidate_delta = b.rope_delta;
        return true;
    }
    if (!copy || uint64_t(b.rows) * b.hidden != b.embeddings.size() ||
        uint64_t(b.rows) * 3 != b.positions.size() ||
        !fits(b.committed_pos, b.rows, INT64_MAX)) return false;
    uint64_t end = 0;
    int64_t delta = b.rope_delta;
    for (const auto& s : b.spans) {
        if (s.hidden != b.hidden || s.first_row < end ||
            !fits(s.first_row, s.token_count, b.rows)) return false;
        end = uint64_t(s.first_row) + s.token_count;
        // Projected position triplets are host-readable at prepare. The
        // next text position is one past the largest image coordinate.
        int32_t low = INT32_MAX, high = INT32_MIN;
        for (auto axis : s.positions) {
            if (axis < low) low = axis;
            if (axis > high) high = axis;
        }
        int64_t start = 0, next = 0;
        if (!text_position(b.committed_pos + s.first_row, delta, start) || low != start ||
            !text_position(b.committed_pos + end, s.rope_delta, next) ||
            int64_t(high) + 1 != next) return false;
        delta = s.rope_delta;
    }
    for (const auto& s : b.spans) {
        if (!copy(b.embeddings.data() + uint64_t(s.first_row) * b.hidden,
                  s.embeddings.data(), s.embeddings.size_bytes(), stream) ||
            !copy(b.positions.data() + uint64_t(s.first_row) * 3,
                  s.positions.data(), s.positions.size_bytes(), stream)) return false;
    }
    candidate_delta = delta;
    return true;
}

bool tap_bytes(bool enabled, const TapBuffer* tap, uint64_t& bytes) {
    if (!enabled) {
        bytes = 0;
        return tap == nullptr;
    }
    if (!tap || tap->layer_ids.empty() || !tap->row_count || !tap->hidden ||
        !power_of_two(tap->element_bytes)) return false;
    const uint64_t elements = uint64_t(tap->row_count) * tap->hidden;
    uint64_t per_layer = 0;
    return checked_mul(elements, tap->element_bytes, per_layer) &&
           checked_mul(per_layer, tap->layer_ids.size(), bytes);
}

bool record_layer(const TapBuffer& tap, const TapSource& src, HookCopy copy, void* stream) {
    uint64_t bytes = 0;
    if (!tap_bytes(true, &tap, bytes) || !copy || !tap.data ||
        tap.tap_id != src.tap_id || tap.generation != src.generation || tap.rank != src.rank ||
        tap.hidden != src.hidden || tap.element_bytes != src.element_bytes ||
        reinterpret_cast<uintptr_t>(tap.data) % tap.element_bytes ||
        tap.offset_bytes % tap.element_bytes ||
        !fits(tap.first_row, tap.row_count, src.active_rows) ||
        !fits(tap.offset_bytes, bytes, tap.capacity_bytes) ||
        !fits(reinterpret_cast<uintptr_t>(tap.data), tap.capacity_bytes, UINTPTR_MAX))
        return false;
    const uint64_t stride = uint64_t(tap.hidden) * tap.element_bytes;
    uint64_t start = 0;
    const uint64_t per_layer = bytes / tap.layer_ids.size();
    if (!checked_mul(tap.first_row, stride, start) ||
        !fits(start, per_layer, src.activations.size())) return false;
    size_t index = tap.layer_ids.size();
    for (size_t i = 0; i < tap.layer_ids.size(); ++i) {
        for (size_t j = 0; j < i; ++j)
            if (tap.layer_ids[i] == tap.layer_ids[j]) return false;
        if (tap.layer_ids[i] == src.layer) index = i;
    }
    if (index == tap.layer_ids.size()) return true;
    auto* dst = static_cast<std::byte*>(tap.data) + tap.offset_bytes + index * per_layer;
    return copy(dst, src.activations.data() + start, per_layer, stream);
}

} // namespace hdlab
