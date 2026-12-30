#pragma once
#include "dsv41_ops.hpp"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <cstring>

namespace hdlab::dsv41 {
// Each rank owns a full replica. Serialize the live suffix in chronological
// order, independent of the physical slot or the ring's wrap point.
constexpr size_t snapshot_header = 256;
// NK-03: only the 448 NoPE channels use FP4. Preserve all 64 RoPE channels.
constexpr size_t nope_bytes = 448 / 2, rope_bytes = 64 * sizeof(BFloat);
constexpr size_t key_payload = nope_bytes + rope_bytes;
constexpr size_t key_stride = key_payload + 28 + 4; // scales and padding
constexpr size_t index_payload = 128 / 2, index_stride = index_payload + 128 / 32;
static_assert(nope_bytes == 224 && rope_bytes == 128 && key_stride == 384);
static_assert(index_stride == 68);
constexpr size_t snapshot_page = (3 * 32 + 64) * (key_stride + index_stride);
static_assert(snapshot_page == 64 * 1130);
constexpr size_t snapshot_state(bool draft) {
    return snapshot_header + (draft ? 43 : 40) * 128 * size_t(Window::bytes) + 3 * 4096;
}
// The final header word covers the serialized SWA windows and compressor carry.
// Page identity is checked independently by the lease and warehouse protocols.
inline uint64_t snapshot_payload(const uint8_t* image, size_t bytes) {
    uint64_t value = 0xcbf29ce484222325ull;
    for (size_t i = snapshot_header; i < bytes; i += sizeof(uint64_t)) {
        uint64_t word{};
        std::memcpy(&word,image+i,std::min(sizeof(word),bytes-i));
        value = (value ^ word)*0x100000001b3ull;
    }
    return value;
}
inline void seal_snapshot_payload(uint8_t* image, size_t bytes) {
    auto check = snapshot_payload(image,bytes);
    std::memcpy(image+snapshot_header-sizeof(check),&check,sizeof(check));
}
inline bool valid_snapshot_payload(const uint8_t* image, size_t bytes) {
    uint64_t saved{};
    std::memcpy(&saved,image+snapshot_header-sizeof(saved),sizeof(saved));
    return saved == snapshot_payload(image,bytes);
}

template <class RankState, class Copy>
void transfer_prefix_impl(RankState &rank, int slot, int partitions, int length, bool draft, bool restore,
                     uint8_t *image, Copy &copy, std::span<const int> pages, bool state_only = false) {
    auto *cursor = image + snapshot_header;
    auto transfer = [&](void *device, size_t bytes) {
        if (bytes)
            copy(cursor, device, bytes);
        cursor += bytes;
    };
    auto window = [&](Window &w) {
        int count = std::min(length, 128), start = (length - count) % Window::slots;
        int first = std::min(count, Window::slots - start);
        if (first) transfer(w.ring + start * size_t(Window::bytes), first * size_t(Window::bytes));
        transfer(w.ring, (count - first) * size_t(Window::bytes));
        cursor += (128 - count) * size_t(Window::bytes);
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
        if (partitions ? c.has_carry() : c.ratio == 2 && (length & 1)) {
            transfer(c.carry_kv, 512 * sizeof(float));
            transfer(c.carry_score, 512 * sizeof(float));
        }
    }
    if (state_only) return;
    cursor = image + snapshot_state(draft);
    for (int i = 0; i < 4; i++) {
        int rows = length / rank.compressors[slot][i].ratio;
        auto plane = [&](Pages p, int stride, size_t payload) {
            int first = partitions ? int(int64_t(slot) * (p.count / partitions)) : 0;
            // Legacy partitioned snapshots copy a contiguous byte prefix, even
            // for partial 64-row blocks. Paged tails pack live payloads and
            // scales separately, so only complete blocks are wire-compatible.
            if (partitions && p.size == 64) {
                transfer(p.data + page_byte_offset(first, p.size, stride), size_t(rows) * stride);
                return;
            }
            // The original image groups 64 FP4 payloads followed by their scales.
            // Interleave the two 32-row pages into that same wire format.
            auto page = [&](int j) {
                int id = partitions ? first + j : pages[j];
                return p.data + page_byte_offset(id, p.size, stride);
            };
            for (int start = 0; start < rows; start += 64) {
                int count = std::min(64, rows - start);
                int j = start / p.size;
                if (count == p.size) {
                    transfer(page(j), size_t(count) * stride);
                    continue;
                }
                int a = std::min(count, p.size), b = count - a;
                transfer(page(j), a * payload);
                if (b) transfer(page(j + 1), b * payload);
                // Scales start after the full payload region even for a short tail.
                transfer(page(j) + p.size * payload, a * (stride - payload));
                if (b) transfer(page(j + 1) + p.size * payload, b * (stride - payload));
            }
        };
        plane(rank.keys[i], key_stride, key_payload);
        plane(rank.indices[i], index_stride, index_payload);
    }
}
template <class RankState, class Copy>
void transfer_prefix(RankState &rank, int slot, int partitions, int length, bool draft, bool restore,
                     uint8_t *image, Copy copy) {
    transfer_prefix_impl(rank, slot, partitions, length, draft, restore, image, copy, {});
}

// Validate the entire lease list before mutating state or enqueueing copies.
template <class RankState, class Copy>
bool transfer_prefix(RankState &rank, int slot, std::span<const int> pages, int length, bool draft,
                     bool restore, uint8_t *image, Copy copy) {
    if (!image || slot < 0 || slot >= max_resident_slots || size_t(slot) >= std::size(rank.windows) ||
        size_t(slot) >= std::size(rank.compressors) || (draft && size_t(slot) >= std::size(rank.mtp)) ||
        length < 0 || length > max_position)
        return false;
    const size_t needed = (length + tokens_per_page - 1) / tokens_per_page;
    if (pages.size() < needed) return false;
    if (length > 0) {
        for (const auto& w : rank.windows[slot])
            if (!w.ring) return false;
        if (draft)
            for (const auto& w : rank.mtp[slot])
                if (!w.ring) return false;
    }
    int capacity = max_physical_pages;
    for (int i = 0; i < 4; ++i) {
        const auto& c = rank.compressors[slot][i];
        if (c.ratio == 2 && (length & 1) && (!c.carry_kv || !c.carry_score)) return false;
        if (needed && (!rank.keys[i].data || !rank.indices[i].data)) return false;
        int rows = rows_per_page(c.ratio);
        if (!rows || rank.keys[i].size != rows || rank.indices[i].size != rows) return false;
        capacity = std::min({capacity, rank.keys[i].count, rank.indices[i].count});
    }
    static_assert(max_physical_pages % 64 == 0);
    uint64_t seen[max_physical_pages / 64];
    if (needed && capacity <= 0) return false;
    if (needed) std::fill_n(seen, (capacity + 63) / 64, uint64_t{});
    for (int id : pages.first(needed)) {
        if (id < 0 || id >= capacity) return false;
        const uint64_t bit = uint64_t{1} << (id % 64);
        if (seen[id / 64] & bit) return false;
        seen[id / 64] |= bit;
    }
    transfer_prefix_impl(rank, slot, 0, length, draft, restore, image, copy, pages);
    return true;
}
} // namespace hdlab::dsv41
