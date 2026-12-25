#include "table_store/tiered_table_store.hpp"
#include "core/static_arena.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace hdlab;
using Status = DispatchStatus;

namespace {
constexpr uint64_t first = 101, count = 80, scales = 64, data = 4096 + 64;
constexpr unsigned width = 7;
constexpr size_t file_bytes = data + count * 13;
constexpr std::array<uint16_t, 3> half{0x3c00, 0x4000, 0x4200};
std::atomic<unsigned> decodes{};

struct File {
    int fd;
    std::array<unsigned char, file_bytes> bytes{};
    explicit File(bool tmpfs = false) {
        if (tmpfs) fd = memfd_create("table", MFD_CLOEXEC);
        else fd = open("/tmp", O_TMPFILE | O_RDWR, 0600);
        assert(fd >= 0);
        bytes.fill(0xdd);
        for (size_t i = 0; i < count; ++i) {
            for (size_t k = 0; k < width; ++k) bytes[data + i * 13 + k] = (i * 59 + k * 7) % 256;
            for (size_t g = 0; g < 2; ++g)
                std::memcpy(&bytes[scales + i * 6 + g * 2], &half[(i + g) % 3], 2);
        }
        write_all();
    }
    void write_all() {
        assert(pwrite(fd, bytes.data(), bytes.size(), 0) == ssize_t(bytes.size()));
        assert(fsync(fd) == 0);
    }
    ~File() { close(fd); }
};

Status decode(const TableDescriptor& d, std::span<const StorageView> views, MatrixView out,
              Workspace workspace) {
    assert(d.parts.size() == views.size() && d.format == QuantFormatId::Int8Row);
    assert(d.width == width && d.scale_group == 4 && workspace.bytes == 23);
    ++decodes;
    for (size_t j = 0; j < views.size(); ++j) {
        auto v = views[j];
        assert(v.dtype == d.parts[j].dtype && v.stride_bytes >= d.parts[j].row_bytes);
        assert(uintptr_t(v.data) % v.alignment == 0);
        assert(v.bytes == (out.rows - 1) * v.stride_bytes + d.parts[j].row_bytes);
    }
    for (size_t i = 0; i < out.rows; ++i) {
        auto* u = static_cast<const uint8_t*>(views[0].data) + i * views[0].stride_bytes;
        auto* s = static_cast<const uint8_t*>(views[1].data) + i * views[1].stride_bytes;
        auto* dst = static_cast<float*>(out.data) + i * out.stride_bytes / 4;
        for (size_t k = 0; k < width; ++k) {
            uint16_t bits;
            std::memcpy(&bits, s + (k / 4) * 2, 2);
            auto it = std::find(half.begin(), half.end(), bits);
            assert(it != half.end());
            dst[k] = float(int(u[k]) - 128) * float(it - half.begin() + 1);
        }
    }
    return Status::Ok;
}

struct Fixture {
    std::array<TablePart, 2> parts{{
        {data, 13 * count, 13, width, 1, Dtype::U8, PinKind::PinnedMlock},
        {scales, 6 * count, 6, 4, 2, Dtype::F16, PinKind::PinnedMlock}
    }};
    TableDescriptor desc{};
    Fixture(int fd, TableMode mode) {
        if (mode == TableMode::Hybrid) parts[0].backing = PinKind::EvictableCache;
        desc.fd_lease = fd;
        desc.first_row = first;
        desc.row_count = count;
        desc.width = width;
        desc.scale_group = 4;
        desc.format = QuantFormatId::Int8Row;
        desc.mode = mode;
        desc.cache_bytes = 3 * (mode == TableMode::Hybrid ? 7 : 11);
        desc.parts = parts;
        desc.decode = decode;
    }
};

struct Output {
    std::array<float, (width + 1) * 16> values;
    MatrixView view(size_t n) {
        values.fill(-9999);
        return {values.data(), values.size() * 4, (width + 1) * 4,
                static_cast<uint32_t>(n), width, 4, Dtype::F32};
    }
};

void check(HostTableDescriptor& table, std::span<const uint64_t> ids, uint64_t generation) {
    Output out;
    assert(table.lookup(ids, generation, out.view(ids.size()), {nullptr, 23}) == Status::Ok);
    for (size_t i = 0; i < ids.size(); ++i) {
        auto r = ids[i] - first;
        for (size_t k = 0; k < width; ++k) {
            const int code = int((r * 59 + k * 7) % 256) - 128;
            int scale = 1 + (r + k / 4) % 3;
            assert(out.values[i * (width + 1) + k] == code * scale);
        }
        assert(out.values[i * (width + 1) + width] == -9999);
    }
}

void reject(const TableDescriptor& d) {
    bool rejected = false;
    try { TieredTableStore table(d); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

void mode_test(TableMode mode) {
    File f;
    Fixture fix(f.fd, mode);
    TieredTableStore store(fix.desc, {.max_rows = 16});
    const bool direct = mode == TableMode::Hybrid || mode == TableMode::NvmeCache;
    const auto charge = store.residency();
    const auto ranges = store.backings();
    fix.parts[0].row_bytes = 1;
    assert(store.descriptor().parts[0].row_bytes == width);
    assert(charge.row_cache_bytes == (direct ? 4096 : 0));
    assert((charge.index_bytes > 0) == direct);
    assert(charge.pinned_tables == (mode == TableMode::PageCache ? 0 :
                                     mode == TableMode::NvmeCache ? 4096 : 8192));
    assert(charge.cache_tables == (mode == TableMode::PageCache ? 8192 : 0));
    assert(ranges.size() == (direct ? (mode == TableMode::Hybrid ? 1 : 0) : 2));
    for (const auto& r : ranges) {
        assert(r.kind == (mode == TableMode::PageCache ? PinKind::EvictableCache : PinKind::PinnedMlock));
        assert(r.length == 4096 && r.offset % 4096 == 0);
    }
    HostPlan plan;
    assert(plan_host({10000, 6000, 7000, charge.pinned_tables, charge.cache_tables,
                      1000, 500, 300, 100, 2000}, plan));
    assert(plan.resident_table_bytes == charge.resident_table_bytes());
    assert(plan.bundle_budget == (mode == TableMode::PageCache ? 8 : 5000));
    constexpr uint64_t ids[] = {105, 103, 105, 102};
    check(store, ids, 7);
    auto cold = store.stats();
    assert(cold.duplicates == 1);
    assert(cold.io.reads == (direct ? 1 : 0) && cold.misses == (direct ? 3 : 0));
    check(store, ids, 7);
    auto warm = store.stats();
    assert(warm.io.reads == cold.io.reads && warm.hits == (direct ? 3 : 0));

    constexpr uint64_t future[] = {142, 148, 142};
    constexpr uint64_t next[] = {149};
    assert(store.prefetch(future, 7) == Status::Ok);
    assert(store.prefetch(future, 7) == Status::Ok);
    assert(store.prefetch(next, 7) == Status::Ok);
    store.drain();
    auto before = store.stats();
    check(store, future, 7);
    check(store, next, 7);
    assert(store.stats().io.reads == before.io.reads);
    if (direct) {
        assert(store.stats().prefetch_hits == 3 && before.evictions == 3);
        assert(before.misses == 6);
    }

    // The demand exceeds the cache capacity, including a repeated final ID.
    constexpr uint64_t block[] = {180, 110, 112, 179, 111, 111, 154, 180};
    check(store, block, 8);
    assert(store.prefetch(future, 7) == Status::Invalid);
    Output out;
    auto invalid = [&](std::span<const uint64_t> rows, uint64_t gen) {
        const auto calls = decodes.load();
        assert(store.lookup(rows, gen, out.view(rows.size()), {nullptr, 23}) == Status::Invalid);
        assert(calls == decodes && out.values[0] == -9999);
    };
    invalid(ids, 7);
    constexpr uint64_t over[] = {first + count}, under[] = {first - 1};
    invalid(over, 8);
    invalid(under, 8);
    auto small = out.view(4);
    small.bytes = 4;
    assert(store.lookup(ids, 8, small, {}) == Status::Invalid);
    std::array<uint64_t, 17> excess{};
    assert(store.prefetch(excess, 8) == Status::Capacity);

    auto again = [&] { for (int i = 0; i < 16; ++i) check(store, ids, 9); };
    std::thread a(again), b(again);
    a.join();
    b.join();
    assert(store.stats().major_faults == 0 && store.stats().residency_misses == 0);
    if (!direct) assert(store.stats().io.reads == 0);
    if (mode != TableMode::Ram) {
        assert(ftruncate(f.fd, 4096) == 0);
        invalid(future, 9);
        if (direct) assert(store.stats().io.failures == 1);
        f.write_all();
        check(store, future, 9);
    }
    std::printf("mode %u: pinned=%lu cache=%lu reads=%lu, lookup and residency passed\n",
                unsigned(mode), charge.pinned_tables, charge.cache_tables, store.stats().io.reads);
}

void residency_and_bounds() {
    File f(true);
    Fixture fix(f.fd, TableMode::Ram);
    for (auto& part : fix.parts) part.backing = PinKind::PinnedTmpfs;
    // Two non-overlapping file slices in the same physical page.
    fix.parts[0].offset = 640;
    fix.desc.fd_lease = UINT64_MAX;
    TieredTableStore store(fix.desc, {.fd = f.fd});
    assert(store.backings().size() == 1 && store.backings()[0].kind == PinKind::PinnedTmpfs);
    assert(store.residency().pinned_tables == 4096);
    fix.desc.fd_lease = f.fd;
    fix.parts[0].backing = PinKind::PinnedHuge;
    reject(fix.desc);
    fix.parts[0].backing = PinKind::PinnedMlock;
    fix.parts[0].offset = UINT64_MAX;
    reject(fix.desc);
    fix.parts[0].offset = 64;
    reject(fix.desc);
    fix.parts[0].offset = data;
    fix.desc.row_count = UINT64_MAX;
    reject(fix.desc);
    fix.desc.row_count = count;
    fix.desc.mode = TableMode::NvmeCache;
    fix.desc.cache_bytes = 10;
    reject(fix.desc);
    fix.desc.cache_bytes = 4096;
    fix.desc.scale_group = 2;
    reject(fix.desc);
    fix.desc.scale_group = 4;
    assert(ftruncate(f.fd, file_bytes - 1) == 0);
    for (auto mode : {TableMode::Ram, TableMode::Hybrid, TableMode::PageCache, TableMode::NvmeCache}) {
        fix.desc.mode = mode;
        reject(fix.desc);
    }
}

Status raw_decode(const TableDescriptor& d, std::span<const StorageView> views, MatrixView out,
                  Workspace) {
    const auto* data_ptr = static_cast<const uint8_t*>(views[0].data);
    for (size_t i = 0; i < out.rows; ++i) {
        const auto* row = data_ptr + i * views[0].stride_bytes;
        auto* dst = static_cast<uint8_t*>(out.data) + i * out.stride_bytes;
        for (unsigned k = 0; k < out.columns; ++k) {
            if (d.format == QuantFormatId::GgufCompat) dst[k] = (row[k / 2] >> (4 * (k % 2))) & 15;
            else if (d.format == QuantFormatId::Fp8E4M3) {
                const auto* s = static_cast<const uint8_t*>(views[1].data);
                dst[k] = row[k] ^ s[i * views[1].stride_bytes + k / d.scale_group];
            } else dst[k] = row[k];
        }
    }
    return Status::Ok;
}

void codecs() {
    File f;
    for (auto format : {QuantFormatId::Exact, QuantFormatId::GgufCompat, QuantFormatId::Fp8E4M3}) {
        Fixture fix(f.fd, TableMode::NvmeCache);
        auto& d = fix.desc;
        d.format = format;
        d.decode = raw_decode;
        if (format == QuantFormatId::Fp8E4M3) {
            fix.parts[0].dtype = Dtype::Fp8E4M3;
            fix.parts[1].dtype = Dtype::E8M0;
            fix.parts[1].row_bytes = 2;
        } else {
            d.parts = d.parts.first(1);
            d.scale_group = 0;
            if (format == QuantFormatId::GgufCompat) fix.parts[0].row_bytes = 4;
        }
        TieredTableStore table(d);
        constexpr uint64_t ids[] = {180, 101, 180};
        uint8_t bytes[3][width]{};
        MatrixView output{bytes, sizeof(bytes), width, 3, width, 1, Dtype::U8};
        assert(table.lookup(ids, 2, output, {}) == Status::Ok);
        for (size_t i = 0; i < 3; ++i) {
            auto r = ids[i] - first;
            const auto* src = &f.bytes[data + r * 13];
            for (size_t k = 0; k < width; ++k) {
                uint8_t expected = src[k];
                if (format == QuantFormatId::GgufCompat)
                    expected = k % 2 ? src[k / 2] / 16 : src[k / 2] % 16;
                if (format == QuantFormatId::Fp8E4M3)
                    expected ^= f.bytes[scales + 6 * r + k / 4];
                assert(bytes[i][k] == expected);
            }
        }
    }
}

// Optional read-only benchmark fixture. Exercise multiple ring wraps and
// verify scatter order independently of the sorted submission order.
void batch_test(const char* path) {
    File fixture;
    int fd = fixture.fd;
    constexpr size_t rows = 1376;
    using Row = std::array<std::byte, 264>;
    if (path) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        assert(fd >= 0);
    } else {
        Row row{};
        for (size_t i = 0; i < rows; ++i) {
            std::memcpy(row.data(), &i, sizeof(i));
            assert(pwrite(fd, row.data(), row.size(), i * 8192 + 37) == ssize_t(row.size()));
        }
        assert(!fsync(fd));
    }
    IoUringReader reader(fd, 4096, 4096);
    std::vector<Row> serial(rows), batch(rows);
    std::vector<ReadExtent> requests(rows);
    using Clock = std::chrono::steady_clock;
    auto run = [&](bool single) {
        for (size_t i = 0; i < rows; ++i) {
            auto index = (i * 173) % rows;
            requests[i] = {index * (path ? 65536 : 8192) + 37, (single ? serial : batch)[i]};
        }
        // Both paths issue identical, sorted offsets to the device.
        if (single) std::sort(requests.begin(), requests.end(),
                              [](auto a, auto b) { return a.offset < b.offset; });
        auto begin = Clock::now();
        if (single) {
            for (auto& e : requests) assert(reader.read({&e, 1}));
        } else assert(reader.read(requests));
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    std::array<double, 5> a{}, b{};
    for (unsigned i = 0; i < (path ? a.size() : 1); ++i) {
        if (i % 2) b[i] = run(false);
        a[i] = run(true);
        if (!(i % 2)) b[i] = run(false);
        assert(serial == batch && reader.stats().reads == 2 * rows * (i + 1));
        for (auto& row : batch) row.fill(std::byte{0});
    }
    std::vector<std::byte> span(70 * 4096);
    Row nested{}, boundary{};
    ReadExtent overlap[] = {{64*4096-33, boundary}, {1234, nested}, {0, span}};
    assert(reader.read(overlap));
    assert(!std::memcmp(nested.data(), span.data()+1234, nested.size()));
    assert(!std::memcmp(boundary.data(), span.data()+64*4096-33, boundary.size()));
    if (path) {
        assert(reader.stats().using_ring);
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::printf("O_DIRECT io_uring %zu rows median of 5 QD1 %.3f ms QD64 %.3f ms %.2fx\n",
                    rows, a[2], b[2], a[2]/b[2]);
        close(fd);
    }
}
void reader_test() {
    File f;
    IoUringReader reader(f.fd, 4096, 8192);
    assert((fcntl(f.fd, F_GETFL) & O_DIRECT) == 0);
    std::array<std::byte, 19> a{}, b{}, c{};
    ReadExtent extents[] = {{file_bytes - 19, a}, {64, b}, {4090, c}};
    assert(reader.read(extents));
    assert(!std::memcmp(a.data(), &f.bytes[file_bytes - 19], 19));
    assert(!std::memcmp(b.data(), &f.bytes[64], 19));
    assert(!std::memcmp(c.data(), &f.bytes[4090], 19));
    auto stats = reader.stats();
    assert(stats.reads == 1 && stats.bytes == file_bytes);
    assert(stats.using_ring || stats.setup_errno == EPERM || stats.setup_errno == ENOSYS ||
           stats.setup_errno == EACCES);
    std::printf("O_DIRECT with %s, setup errno=%d\n", stats.using_ring ? "io_uring" : "pread",
                stats.setup_errno);
    ReadExtent overflow{UINT64_MAX - 1, a};
    assert(!reader.read({&overflow, 1}) && reader.stats().reads == 1);
    IoUringReader split(f.fd, 4096, 4096);
    std::array<std::byte, file_bytes> all{};
    ReadExtent both{0, all};
    assert(split.read({&both, 1}) && split.stats().reads == 2);
    assert(!std::memcmp(all.data(), f.bytes.data(), all.size()));
}
} // namespace

int main(int argc, char** argv) {
    batch_test(argc > 1 ? argv[1] : nullptr);
    reader_test();
    {
        File file;
        Fixture fix(file.fd, TableMode::NvmeCache);
        TieredTableStore store(fix.desc, {.lock_row_cache = false});
        assert(!store.residency().pinned_tables && store.residency().cache_tables == 4096);
        constexpr uint64_t ids[] = {105, 108};
        check(store, ids, 1);
    }
    for (auto mode : {TableMode::Ram, TableMode::PageCache, TableMode::Hybrid, TableMode::NvmeCache})
        mode_test(mode);
    residency_and_bounds();
    codecs();
    std::puts("Bounds, multi-part publication, CLOCK, prefetch, two readers and numeric formats passed");
}
