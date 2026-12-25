#pragma once
#include "dsv41_ops.hpp"
#include <algorithm>
#include <cstdint>

namespace hdlab::dsv41 {
// Each rank owns a full replica. Serialize the live suffix in chronological
// order, independent of the physical slot or the ring's wrap point.
constexpr int resident_slots = 17; // 16 active plus one PM
constexpr size_t snapshot_header = 256;
constexpr size_t snapshot_page = 64 * 1130;
constexpr size_t snapshot_state(bool draft) {
    return snapshot_header + (draft ? 43 : 40) * 128 * Window::bytes + 3 * 4096;
}
template <class RankState, class Copy>
void transfer_prefix(RankState &rank, int slot, int partitions, int length, bool draft, bool restore,
                     uint8_t *image, Copy copy) {
    auto *cursor = image + snapshot_header;
    auto transfer = [&](void *device, size_t bytes) {
        if (bytes)
            copy(cursor, device, bytes);
        cursor += bytes;
    };
    auto window = [&](Window &w) {
        int count = std::min(length, 128), start = (length - count) % Window::slots;
        int first = std::min(count, Window::slots - start);
        transfer(w.ring + start * Window::bytes, first * Window::bytes);
        transfer(w.ring, (count - first) * Window::bytes);
        cursor += (128 - count) * Window::bytes;
        if (restore) {
            w.len = length;
            w.pending = 0;
        }
    };
    for (auto &w : rank.windows[slot])
        window(w);
    if (draft)
        for (auto &w : rank.mtp[slot])
            window(w);
    for (auto &c : rank.compressors[slot]) {
        if (restore) {
            c.len = length;
            c.pending = 0;
        }
        if (c.has_carry()) {
            transfer(c.carry_kv, 512 * sizeof(float));
            transfer(c.carry_score, 512 * sizeof(float));
        }
    }
    cursor = image + snapshot_state(draft);
    // Rank::run partitions each source's identity page table by slot.
    for (int i = 0; i < 4; i++) {
        int rows = length / rank.compressors[slot][i].ratio;
        auto plane = [&](Pages p, int stride) {
            transfer(p.data + size_t(slot) * (p.count / partitions) * p.size * stride, size_t(rows) * stride);
        };
        plane(rank.keys[i], 384);
        plane(rank.indices[i], 68);
    }
}
} // namespace hdlab::dsv41
