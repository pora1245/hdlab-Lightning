#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hdlab::dsv41 {
constexpr int max_resident_slots = 128;
constexpr int tokens_per_page = 64;
constexpr int max_logical_pages_1m = (1 << 20) / tokens_per_page;
constexpr int max_logical_pages = max_logical_pages_1m;
constexpr int max_physical_pages = 262144; // 16M pooled tokens, row IDs remain int32

#ifdef __CUDACC__
#define DSV41_PAGE_HD __host__ __device__
#else
#define DSV41_PAGE_HD
#endif

DSV41_PAGE_HD constexpr int rows_per_page(int ratio) {
    return ratio == 2 ? 32 : ratio == 1 ? 64 : 0;
}

// The caller supplies the slot's live mapping. Preserve top-k padding in place.
template <int Rows>
DSV41_PAGE_HD inline int physical_row(const int* pages, int row) {
    static_assert(Rows == 32 || Rows == 64);
    if (row < 0) return row;
    int page = pages[row / Rows];
    return page < 0 ? -1 : page * Rows + (row & (Rows - 1));
}
DSV41_PAGE_HD inline int physical_row(const int* pages, int row, int ratio) {
    return ratio == 2 ? physical_row<32>(pages, row) : ratio == 1 ? physical_row<64>(pages, row) : -1;
}

// Widen before the first multiply, including for the scale plane of a short page.
DSV41_PAGE_HD constexpr int64_t page_byte_offset(int page, int rows, int stride) {
    return int64_t(page) * rows * stride;
}

struct DevicePageTable {
    int* data{};
    int logical_stride = max_logical_pages;
    DSV41_PAGE_HD int* operator[](int slot) const { return data + int64_t(slot) * logical_stride; }
};
#undef DSV41_PAGE_HD

// Allocate entries() ints after configuring the arena and drain pending
// uploads before reconfiguration.
struct MasterPageTable {
    struct PageDelta {
        int first;
        std::span<const int> ids;
    };
    DevicePageTable device{};
    struct HostRows {
        std::vector<int> data;
        int stride{};
        int* operator[](int slot) { return data.data() + size_t(slot) * stride; }
        const int* operator[](int slot) const { return data.data() + size_t(slot) * stride; }
    } page_table;
    std::vector<int> count, uploaded, device_high_water;
    int physical_capacity{};

    bool configure(int slots, int logical_pages, int physical_pages) {
        if (slots < 1 || slots > max_resident_slots || logical_pages < 1 ||
            logical_pages > max_logical_pages || physical_pages < 1 || physical_pages > max_physical_pages)
            return false;
        page_table.data.assign(size_t(slots) * logical_pages, -1);
        page_table.stride = logical_pages;
        count.assign(slots, 0);
        uploaded.assign(slots, 0);
        device_high_water.assign(slots, 0);
        physical_capacity = physical_pages;
        device = {nullptr, logical_pages};
        return true;
    }

    size_t entries() const { return page_table.data.size(); }
    bool valid_slot(int slot) const { return size_t(slot) < count.size(); }

    // A fresh device needs every live host mapping uploaded again.
    template <class Memset>
    bool initialize_device(int* data, Memset clear) {
        device.data = nullptr;
        if (!entries() || !data || !clear(data, 0xff, entries() * sizeof(int))) return false;
        std::fill(uploaded.begin(), uploaded.end(), 0);
        std::fill(device_high_water.begin(), device_high_water.end(), 0);
        device.data = data;
        return true;
    }

    std::span<const int> pages(int slot) const {
        if (!valid_slot(slot)) return {};
        return {page_table[slot], size_t(count[slot])};
    }
    // Replace a suffix, including append, rollback and copy-on-write.
    // Restore with first=0 even when the new IDs match the previous ones.
    bool replace(int slot, int first, std::span<const int> ids, int capacity = max_physical_pages) {
        if (!valid_slot(slot) || first < 0 || first > count[slot] ||
            ids.size() > size_t(page_table.stride - first) || capacity < 1 || capacity > max_physical_pages)
            return false;
        for (int id : ids)
            if (id < 0 || id >= std::min(capacity, physical_capacity)) return false;
        if (uploaded[slot] > first) uploaded[slot] = first;
        for (int id : ids) page_table[slot][first++] = id;
        if (first < count[slot])
            std::fill(page_table[slot] + first, page_table[slot] + count[slot], -1);
        count[slot] = first;
        return true;
    }
    PageDelta delta(int slot) const {
        if (!valid_slot(slot)) return {0, {}};
        int first = uploaded[slot];
        int end = std::max(count[slot], device_high_water[slot]);
        return {first, {page_table[slot] + first, size_t(end - first)}};
    }
    // Keep the source range stable until the queued transfer completes.
    template <class Copy>
    bool upload(int slot, Copy copy) {
        if (!valid_slot(slot) || !device.data) return false;
        auto d = delta(slot);
        if (!d.ids.empty() && !copy(device[slot] + d.first, d.ids.data(), d.ids.size_bytes())) return false;
        device_high_water[slot] = uploaded[slot] = count[slot];
        return true;
    }
};
} // namespace hdlab::dsv41
