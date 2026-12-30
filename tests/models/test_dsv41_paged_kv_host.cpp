#include "dsv41_snapshot.hpp"
#include <cassert>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>
using namespace hdlab::dsv41;
using Bytes = std::vector<uint8_t>;

struct Rank {
    Window windows[32][40]{}, mtp[32][3]{};
    Compressor compressors[32][4]{};
    Pages keys[4], indices[4];
    float carry[4][1024]{};
    Bytes ring, pool;
    Rank(int n, uint8_t* storage = nullptr, int slot = 0)
        : ring(43 * Window::slots * Window::bytes), pool(storage ? 0 : n * snapshot_page) {
        for (int i = 0; i < 43; ++i)
            (i < 40 ? windows[slot][i] : mtp[slot][i - 40]).ring = ring.data() + i * Window::slots * Window::bytes;
        auto base = storage ? storage : pool.data();
        auto ptr = base;
        for (int i = 0; i < 4; ++i) {
            int ratio = i == 3 ? 1 : 2, size = 64 / ratio;
            compressors[slot][i] = {ratio, 0, carry[i], carry[i] + 512};
            keys[i] = {ptr, nullptr, size, n};
            ptr += size_t(n) * size * 384;
            indices[i] = {ptr, nullptr, size, n};
            ptr += size_t(n) * size * 68;
        }
        assert(ptr == base + n * snapshot_page);
    }
};
void test(int length) {
    int n = (length + 63) / 64;
    Rank flat(std::max(1, n)), fragmented(2 * n + 1);
    std::mt19937 rng(47);
    for (auto& b : flat.pool)
        b = uint8_t(rng());
    for (auto& b : flat.ring)
        b = uint8_t(rng());
    std::copy(flat.ring.begin(), flat.ring.end(), fragmented.ring.begin());
    std::vector<int> ids(n);
    for (int j = 0; j < n; ++j)
        ids[j] = 2 * j + 1;
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int i = 0; i < 4; ++i) {
        flat.compressors[0][i].len = fragmented.compressors[0][i].len = length;
        flat.carry[i][1023] = fragmented.carry[i][1023] = float(i + 1);
        for (int j = 0; j < n; ++j) {
            auto scatter = [&](Pages a, Pages b, int stride) {
                size_t bytes = size_t(a.size) * stride;
                memcpy(b.data + ids[j] * bytes, a.data + j * bytes, bytes);
            };
            scatter(flat.keys[i], fragmented.keys[i], 384);
            scatter(flat.indices[i], fragmented.indices[i], 68);
        }
    }
    for (int ratio : {1, 2}) {
        int size = 64 / ratio;
        assert(physical_row(ids.data(), -1, ratio) == -1);
        for (int row = 0; row < length / ratio; ++row) {
            int phys = physical_row(ids.data(), row, ratio);
            assert(phys == ids[row / size] * size + row % size);
            int i = ratio == 1 ? 3 : 0;
            for (int stride : {384, 68}) {
                auto a = stride == 384 ? flat.keys[i] : flat.indices[i];
                auto b = stride == 384 ? fragmented.keys[i] : fragmented.indices[i];
                int scale = stride == 384 ? 32 : 4;
                auto data = [&](Pages p, int r) { return p.data + size_t(r / size) * size * stride; };
                assert(!memcmp(data(a, row) + row % size * (stride - scale),
                               data(b, phys) + phys % size * (stride - scale), stride - scale));
                assert(!memcmp(data(a, row) + size * (stride - scale) + row % size * scale,
                               data(b, phys) + size * (stride - scale) + phys % size * scale, scale));
            }
        }
    }
    Bytes a(snapshot_state(true) + snapshot_page * n), b(a.size());
    auto save = [](void* h, void* d, size_t s) { memcpy(h, d, s); };
    auto load = [](void* h, void* d, size_t s) { memcpy(d, h, s); };
    transfer_prefix(flat, 0, 1, length, true, false, a.data(), save);
    assert(transfer_prefix(fragmented, 0, ids, length, true, false, b.data(), save));
    if (length % 64 == 0)
        assert(a == b);
    // Independently repack into the original contiguous 64-row layout.
    Rank legacy(n + 1);
    std::copy(flat.ring.begin(), flat.ring.end(), legacy.ring.begin());
    memcpy(legacy.carry, flat.carry, sizeof(flat.carry));
    auto dst = a.data() + snapshot_state(true);
    for (int i = 0; i < 4; ++i) {
        legacy.compressors[0][i].len = length;
        int rows = length / flat.compressors[0][i].ratio;
        for (int stride : {384, 68}) {
            Pages p = stride == 384 ? flat.keys[i] : flat.indices[i];
            Pages& q = stride == 384 ? legacy.keys[i] : legacy.indices[i];
            int scale = stride == 384 ? 32 : 4, data = stride - scale;
            q.count = q.count * q.size / 64;
            q.size = 64;
            for (int r = 0; r < rows; ++r) {
                auto from = p.data + size_t(r / p.size) * p.size * stride;
                auto to = q.data + size_t(r / 64) * 64 * stride;
                memcpy(to + r % 64 * data, from + r % p.size * data, data);
                memcpy(to + 64 * data + r % 64 * scale, from + p.size * data + r % p.size * scale, scale);
            }
            for (int r = 0; r < rows; r += 64) {
                int k = std::min(rows - r, 64);
                memcpy(dst, q.data + size_t(r) * stride, k * data);
                dst += k * data;
                memcpy(dst, q.data + size_t(r) * stride + 64 * data, k * scale);
                dst += k * scale;
            }
        }
    }
    assert(a == b);
    if (length % 128 == 0) {
        std::fill(a.begin(), a.end(), 0);
        transfer_prefix(legacy, 0, 1, length, true, false, a.data(), save);
        assert(a == b);
    }
    std::fill(fragmented.pool.begin(), fragmented.pool.end(), 0);
    std::fill(fragmented.ring.begin(), fragmented.ring.end(), 0);
    memset(fragmented.carry, 0, sizeof(fragmented.carry));
    for (auto& c : fragmented.compressors[0])
        c.len = 0;
    for (int& id : ids)
        --id;
    if (n)
        assert(
            !transfer_prefix(fragmented, 0, std::span(ids).first(n - 1), length, true, true, b.data(), load));
    assert(transfer_prefix(fragmented, 0, ids, length, true, true, b.data(), load));
    std::fill(b.begin(), b.end(), 0);
    assert(transfer_prefix(fragmented, 0, ids, length, true, false, b.data(), save));
    assert(a == b);
    printf("%d tokens: both ratios, snapshot save and remapped restore passed\n", length);
}

// Leave unused pages untouched so the highest ID costs only virtual address space.
void test_high_page() {
    auto storage = std::make_unique_for_overwrite<uint8_t[]>(max_physical_pages * snapshot_page);
    Rank rank(max_physical_pages, storage.get());
    int ids[] = {max_physical_pages - 1};
    Bytes image(snapshot_state(false) + snapshot_page), saved(image.size());
    auto start = image.begin() + snapshot_state(false);
    std::mt19937 rng(72);
    std::generate(start, image.end(), [&] { return uint8_t(rng()); });
    auto load = [](void* h, void* d, size_t s) { memcpy(d, h, s); };
    auto save = [](void* h, void* d, size_t s) { memcpy(h, d, s); };
    assert(transfer_prefix(rank, 0, ids, 64, false, true, image.data(), load));
    for (int i = 0; i < 4; ++i) {
        for (int stride : {384, 68}) {
            Pages p = stride == 384 ? rank.keys[i] : rank.indices[i];
            size_t bytes = size_t(p.size) * stride;
            assert(!memcmp(p.data + size_t(ids[0]) * bytes, &*start, bytes));
            start += bytes;
        }
    }
    assert(start == image.end());
    assert(transfer_prefix(rank, 0, ids, 64, false, false, saved.data(), save));
    assert(image == saved);
}

void test_validation() {
    Rank rank(2);
    Bytes image(snapshot_state(true) + 2 * snapshot_page);
    int ids[] = {0, 1};
    int calls = 0;
    auto copy = [&](void*, void*, size_t) { ++calls; };
    auto rejected = [&](int slot, uint8_t* buffer) {
        for (bool restore : {false, true}) {
            assert(!transfer_prefix(rank, slot, ids, 65, true, restore, buffer, copy));
            assert(calls == 0);
            for (auto& w : rank.windows[0])
                assert(w.len == 0);
            for (auto& w : rank.mtp[0])
                assert(w.len == 0);
            for (auto& c : rank.compressors[0])
                assert(c.len == 0);
        }
    };
    rejected(-1, image.data());
    rejected(32, image.data());
    rejected(max_resident_slots, image.data());
    rejected(0, nullptr);
    for (int id : {-1, 0, 2, max_physical_pages}) {
        ids[1] = id;
        rejected(0, image.data());
    }
    ids[1] = 1;
    auto invalid = [&](auto& field, auto value) {
        auto original = field;
        field = value;
        rejected(0, image.data());
        field = original;
    };
    invalid(rank.windows[0][39].ring, nullptr);
    invalid(rank.mtp[0][2].ring, nullptr);
    invalid(rank.compressors[0][2].carry_kv, nullptr);
    invalid(rank.compressors[0][2].carry_score, nullptr);
    invalid(rank.keys[3].data, nullptr);
    invalid(rank.indices[3].data, nullptr);
    invalid(rank.keys[3].size, 32);
    invalid(rank.indices[2].size, 64);
    rank.windows[0][0].ring = nullptr;
    rank.keys[0].data = rank.indices[0].data = nullptr;
    rank.compressors[0][0].len = 1;
    rank.compressors[0][0].carry_score = nullptr;
    for (bool restore : {false, true})
        assert(transfer_prefix(rank, 0, std::span<const int>{}, 0, true, restore, image.data(), copy));
    assert(!calls);
}

void test_dynamic() {
    static_assert(max_position == 1048576 && max_logical_pages == 16384);
    MasterPageTable t;
    assert(t.entries() == 0);
    assert(t.configure(128, 7, 19));
    std::vector<int> mirror(t.entries());
    assert(mirror.size() == 128 * 7);
    auto clear = [](int* dst, int value, size_t n) { return memset(dst, value, n) == dst; };
    auto copy = [](int* dst, const int* src, size_t n) { return memcpy(dst, src, n) == dst; };
    assert(t.initialize_device(mirror.data(), clear));
    int ids[] = {18, 7, 5, 1, 0, 2, 4};
    assert(t.replace(127, 0, ids) && t.upload(127, copy));
    assert(t.device[127][6] == mirror.back() && mirror.back() == 4 && t.device[126][6] == -1);
    assert(!t.replace(127, 1, ids) && !t.replace(128, 0, ids));
    ids[0] = 19;
    assert(!t.replace(127, 0, ids));
    assert(!t.configure(129, 1, 1) && !t.configure(32, 16385, 1) && !t.configure(32, 1, 0));
    assert(t.device[127][0] == 18);
    assert(t.configure(32, max_logical_pages, max_physical_pages));
    assert(!t.device.data && t.pages(31).empty() && t.entries() == 32 * 16384);
    mirror.resize(t.entries());
    assert(t.initialize_device(mirror.data(), clear));
    // Concurrent disjoint leases exceed 8M tokens, with a full 1M final slot.
    std::vector<int> shorter(4096);
    for (int slot = 0; slot < 31; ++slot) {
        std::iota(shorter.begin(), shorter.end(), slot * 4096);
        assert(t.replace(slot, 0, shorter) && t.upload(slot, copy));
    }
    std::vector<int> pages(max_logical_pages);
    std::iota(pages.begin(), pages.end(), max_physical_pages - max_logical_pages);
    assert(t.replace(31, 0, pages) && t.upload(31, copy));
    for (int slot = 0; slot < 31; ++slot) {
        assert(t.device[slot][4095] == (slot + 1) * 4096 - 1);
        assert(t.device[slot][4096] == -1);
    }
    assert(physical_row(t.device[31], max_position - 1, 1) == max_physical_pages * 64 - 1);
    assert(physical_row(t.device[31], max_position / 2 - 1, 2) == max_physical_pages * 32 - 1);

    // Walk every transfer, faulting in only the last key page and image bytes.
    auto storage = std::make_unique_for_overwrite<uint8_t[]>(max_physical_pages * snapshot_page);
    Rank rank(max_physical_pages, storage.get(), 31);
    size_t bytes = snapshot_state(false) + pages.size() * snapshot_page;
    auto image = std::make_unique_for_overwrite<uint8_t[]>(bytes);
    auto last = rank.keys[3].data + int64_t(pages.back()) * 64 * 384;
    auto key_end = image.get() + bytes - size_t(max_position) * 68;
    last[64 * 384 - 1] = 0x51;
    for (bool restore : {false, true}) {
        auto cursor = image.get() + snapshot_state(false);
        bool found = false;
        auto check = [&](void* h, void* d, size_t n) {
            if (h < image.get() + snapshot_state(false)) return;
            assert(h == cursor && n <= size_t(image.get() + bytes - cursor));
            cursor += n;
            if (d == last) {
                assert(cursor == key_end && n == 64 * 384);
                if (restore) memcpy(d, h, n);
                else memcpy(h, d, n);
                found = true;
            }
        };
        assert(transfer_prefix(rank, 31, t.pages(31), max_position, false, restore, image.get(), check));
        assert(found && cursor == image.get() + bytes && key_end[-1] == 0x51);
        assert(last[64 * 384 - 1] == 0x51);
        last[64 * 384 - 1] = 0;
    }
    assert(rank.compressors[31][0].len == max_position);
    int calls = 0;
    auto reject = [&](void*, void*, size_t) { ++calls; };
    assert(!transfer_prefix(rank, 31, pages, max_position + 1, false, true, image.get(), reject));
    pages.back() = pages.front();
    assert(!transfer_prefix(rank, 31, pages, max_position, false, true, image.get(), reject));
    assert(!calls);
    puts("1048576 tokens: 16384 pages, snapshot layout, 32 and 128 slots passed");
}

int main() {
    test_dynamic();
    MasterPageTable t;
    // Preserve coverage of the original 17 x 2048 layout and capacity checks.
    constexpr int resident_slots = 17, legacy_pages = 2048;
    assert(t.configure(resident_slots, legacy_pages, 32768));
    std::vector<int> mirror(t.entries(), 0);
    auto clear = [](int* dst, int value, size_t bytes) {
        memset(dst, value, bytes);
        return true;
    };
    assert(t.initialize_device(mirror.data(), clear));
    for (int slot = 0; slot < resident_slots; ++slot) {
        for (int i = 0; i < legacy_pages; ++i)
            assert(t.page_table[slot][i] == -1 && t.device[slot][i] == -1);
        assert(t.device_high_water[slot] == 0 && t.delta(slot).ids.empty());
    }
    for (int slot : {-1, resident_slots}) {
        assert(t.pages(slot).empty());
        assert(t.delta(slot).first == 0 && t.delta(slot).ids.empty());
    }
    std::vector<int> ids(legacy_pages);
    size_t sent = 0;
    auto copy = [&](int* dst, const int* src, size_t bytes) {
        sent += bytes;
        memcpy(dst, src, bytes);
        return true;
    };
    for (int slot = 0; slot < 16; ++slot) {
        std::iota(ids.begin(), ids.end(), slot * legacy_pages);
        for (int i = 0; i < legacy_pages; ++i) {
            assert(t.replace(slot, i, std::span(ids).subspan(i, 1)));
            assert(t.upload(slot, copy) && t.upload(slot, copy));
            assert(t.device[slot][i] == ids[i]);
        }
    }
    assert(sent == 32768 * sizeof(int));
    assert(physical_row(t.device[15], 131071, 1) == 2097151);
    assert(physical_row(t.device[15], 65535, 2) == 1048575);
    assert(t.replace(16, 0, ids));
    assert(!t.upload(16, [](int*, const int*, size_t) { return false; }));
    assert(t.delta(16).ids.size() == 2048 && t.upload(16, copy));
    assert(t.replace(16, 0, ids) && t.delta(16).ids.size() == 2048);
    assert(t.upload(16, copy));
    auto verify_shrink = [&](int live, int first, int old) {
        auto d = t.delta(16);
        assert(d.first == first && d.ids.size() == size_t(old - first));
        assert(t.count[16] == live && t.device_high_water[16] == old);
        for (int i = live; i < old; ++i)
            assert(t.page_table[16][i] == -1 && t.device[16][i] >= 0);
        assert(!t.upload(16, [](int*, const int*, size_t) { return false; }));
        assert(t.device_high_water[16] == old && t.upload(16, copy));
        assert(t.device_high_water[16] == live && t.uploaded[16] == live && t.delta(16).ids.empty());
        for (int i = 0; i < old; ++i)
            assert(t.device[16][i] == (i < live ? t.page_table[16][i] : -1));
    };
    assert(t.replace(16, 8, {}));
    verify_shrink(8, 8, legacy_pages);
    assert(t.replace(16, 0, {}));
    verify_shrink(0, 0, 8);
    assert(t.replace(16, 0, ids) && t.upload(16, copy));
    assert(t.replace(16, 0, {}) && t.replace(16, 0, std::span(ids).last(9)));
    verify_shrink(9, 0, legacy_pages);
    ids[0] = 32768;
    assert(!t.replace(16, 0, ids) && t.count[16] == 9);
    test_validation();
    test_high_page();
    for (int n : {0, 1, 2, 130, 193, 1024, 16384, 16385, 65536, 131071, 131072})
        test(n);
}
