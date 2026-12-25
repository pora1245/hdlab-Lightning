#pragma once

#include "hdlab/model_descriptor.hpp"
#include "quant/rht_kv/rht_kv.hpp"

namespace hdlab::glimmer15 {

using TargetPage = quant::rht_kv::Page<128>;
using DraftPage = quant::rht_kv::Planes<128, 16>; // One DFlash block of slack.
static_assert(sizeof(TargetPage) == 8448 && sizeof(DraftPage) == 2112);

constexpr uint64_t kv_row_bytes(KvFormat format) {
    return format == KvFormat::Bf16 ? 128 * sizeof(uint16_t) : sizeof(TargetPage) / page_tokens;
}

template<class Page>
constexpr uint32_t kv_capacity(KvFormat format, uint32_t tokens) {
    return format == KvFormat::Bf16 ? tokens : (tokens + Page::slots - 1) / Page::slots * Page::slots;
}

// Before wrap the visible positions are a prefix. After wrap every
// physical row is live. RHT page scales and codes must travel together.
template<class Page>
constexpr uint32_t active_ring_tokens(KvFormat format, uint64_t anchor, uint32_t capacity) {
    return anchor >= capacity ? capacity : kv_capacity<Page>(format, uint32_t(anchor));
}

// Strides and offsets are in 16-bit arena units for both formats. Each
// compressed slab is [local page][head], with independent K and V slabs.
struct KvAddress {
    uint64_t offset;
    uint32_t row;
};

template<class Page>
HDLAB_HD KvAddress linear_address(uint32_t slot, uint32_t t,
                               uint32_t head, uint32_t heads, uint64_t slot_stride) {
    const uint64_t page = uint64_t(t / Page::slots) * heads + head;
    return {slot * slot_stride + page * (sizeof(Page) / 2), t % Page::slots};
}

template<class Page>
HDLAB_HD KvAddress ring_address(uint32_t slot, uint32_t pos, uint32_t capacity,
                               uint32_t head, uint32_t heads, uint64_t slot_stride) {
    return linear_address<Page>(slot, pos % capacity, head, heads, slot_stride);
}

// The visible window fits in one ring. Keep logical token order (including
// the split/stream phase) across the two physical spans. Pages use identity.
struct KvSpans {
    uint32_t origin, capacity;

    HDLAB_HD KvSpans(uint32_t start, uint32_t cap, const int32_t* tables)
        : origin(tables ? 0 : start - start % cap), capacity(tables ? UINT32_MAX : cap) {}

    HDLAB_HD uint32_t physical(uint32_t pos) const {
        const auto t = pos - origin;
        return t < capacity ? t : t - capacity;
    }
};

HDLAB_HD KvAddress target_linear_address(uint32_t slot, uint32_t pos, uint32_t head, uint32_t heads,
                                   uint32_t capacity, uint64_t stride, const int32_t* tables) {
    if (!tables) return linear_address<TargetPage>(slot, pos, head, heads, stride);
    const uint32_t phys = tables[uint64_t(slot) * capacity + pos / page_tokens];
    return {phys * stride + head * (sizeof(TargetPage) / 2), pos % page_tokens};
}

HDLAB_HD KvAddress target_address(uint32_t slot, uint32_t pos, uint32_t head, uint32_t heads,
                                   uint32_t capacity, uint64_t stride, const int32_t* tables) {
    return target_linear_address(slot, tables ? pos : pos % capacity, head, heads, capacity, stride, tables);
}

} // namespace hdlab::glimmer15
