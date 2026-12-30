#include "tiered_table_store.hpp"
#include "lookup_pool.hpp"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <linux/magic.h>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace hdlab {
namespace {
using Status = DispatchStatus;
constexpr uint32_t none = UINT32_MAX;

void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid table layout or placement");
}
void check_os(int result) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), "table residency");
}
uint64_t add(uint64_t a, uint64_t b) {
    uint64_t n{};
    require(checked_add(a, b, n) && n <= INT64_MAX);
    return n;
}
uint64_t multiply(uint64_t a, uint64_t b) {
    uint64_t n{};
    require(checked_mul(a, b, n) && n <= INT64_MAX);
    return n;
}
uint64_t aligned(uint64_t size, uint64_t alignment) {
    uint64_t n{};
    require(align_up(size, alignment, n) && n <= INT64_MAX);
    return n;
}
unsigned item_size(Dtype type) {
    switch (type) {
    case Dtype::U8: case Dtype::I8: case Dtype::Fp8E4M3: case Dtype::E8M0: return 1;
    case Dtype::F16: case Dtype::Bf16: return 2;
    case Dtype::F32: case Dtype::U32: return 4;
    }
    return 0;
}

void validate_codec(const TableDescriptor& d) {
    require(d.width && d.row_count && d.row_count - 1 <= UINT64_MAX - d.first_row &&
            !d.parts.empty() && d.decode && d.mode <= TableMode::PageCache);
    const auto& data = d.parts.front();
    const uint64_t groups = d.scale_group ? ceil_div(d.width, d.scale_group) : 1;
    switch (d.format) {
    case QuantFormatId::Int8Row:
        require(d.parts.size() == 2 && data.dtype == Dtype::U8 && data.row_bytes == d.width &&
                d.parts[1].dtype == Dtype::F16 && d.parts[1].row_bytes == 2 * groups);
        break;
    case QuantFormatId::Fp8E4M3:
        require(data.dtype == Dtype::Fp8E4M3 && data.row_bytes == d.width &&
                d.parts.size() == (d.scale_group ? 2 : 1));
        if (d.scale_group) {
            const auto& scales = d.parts[1];
            require((scales.dtype == Dtype::E8M0 || scales.dtype == Dtype::F16 ||
                     scales.dtype == Dtype::F32) && scales.row_bytes == groups * item_size(scales.dtype));
        }
        break;
    case QuantFormatId::Exact:
        require(d.parts.size() == 1 && data.row_bytes == uint64_t(d.width) * item_size(data.dtype));
        break;
    case QuantFormatId::GgufCompat:
    case QuantFormatId::PackedRow:
        // The plugin supplies the physical row size, including block headers.
        break;
    default: require(false);
    }
}

struct Mapping {
    std::byte* data{};
    uint64_t bytes{};
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { if (data) munmap(data, bytes); }

    void map(int fd, uint64_t offset, uint64_t length, PinKind pin) {
        const bool file = fd >= 0;
        void* p = mmap(nullptr, length, file ? PROT_READ : PROT_READ | PROT_WRITE,
                       file ? MAP_SHARED : MAP_PRIVATE | MAP_ANONYMOUS, fd, offset);
        if (p == MAP_FAILED) check_os(-1);
        data = static_cast<std::byte*>(p);
        bytes = length;
        if (pin == PinKind::PinnedMlock || pin == PinKind::PinnedTmpfs)
            check_os(mlock(data, bytes));
        else if (file && pin == PinKind::EvictableCache)
            check_os(madvise(data, bytes, MADV_WILLNEED));
    }

    void verify(uint64_t page, bool evictable = false) const {
        std::array<unsigned char, 4096> bits;
        for (uint64_t offset = 0; offset < bytes; offset += bits.size() * page) {
            const auto pages = std::min<uint64_t>(bits.size(), (bytes - offset) / page);
            check_os(mincore(data + offset, pages * page, bits.data()));
            // Under pressure, the kernel can reclaim the start of an unlocked
            // mapping while the initial sequential pass is still in progress.
            // Refault only missing pages and verify each 16 MiB range again.
            if (evictable) {
                bool retry = false;
                const volatile std::byte* range = data + offset;
                for (size_t i = 0; i < pages; ++i) {
                    if (bits[i] & 1) continue;
                    (void)range[i * page];
                    retry = true;
                }
                if (retry) check_os(mincore(data + offset, pages * page, bits.data()));
            }
            for (size_t i = 0; i < pages; ++i)
                if (!(bits[i] & 1)) throw std::runtime_error("table page missing after warmup");
        }
    }
};

struct Gather {
#ifdef __CUDACC__
    cudaEvent_t done{};
    ~Gather() {
        if (done) cudaEventDestroy(done);
        if (data) cudaFreeHost(data);
    }
#else
    Mapping locked;
#endif
    std::byte* data{};
    void init(uint64_t bytes) {
#ifdef __CUDACC__
        if (cudaHostAlloc(reinterpret_cast<void**>(&data), bytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("table gather initialization");
#else
        locked.map(-1, 0, bytes, PinKind::PinnedMlock);
        data = locked.data;
#endif
    }
    void fence(void* stream) {
#ifdef __CUDACC__
        if (!stream) return; // Synchronous host decoder, no default-stream dependency.
        auto s = static_cast<cudaStream_t>(stream);
        if (cudaEventRecord(done, s) != cudaSuccess || cudaEventSynchronize(done) != cudaSuccess) {
            cudaStreamSynchronize(s);
            throw std::runtime_error("table gather event failed");
        }
#else
        (void)stream;
#endif
    }
};

struct Part {
    const std::byte* file{};
    uint64_t in_cache{}, in_gather{}, stride{};
};

// Fixed hash chains avoid node allocation on fills and evictions. Only the
// I/O thread mutates the clock, including pins for the current gather.
class RowCache {
    struct Entry {
        uint64_t row{};
        uint32_t next{none};
        bool valid{}, pinned{}, filling{}, reference{}, prefetched{};
    };
    std::vector<Entry> entries;
    std::vector<uint32_t> heads;
    uint64_t stride{};
    size_t hand{};
    Mapping storage;

    void remove(uint32_t index) {
        auto& e = entries[index];
        auto* link = &heads[e.row % heads.size()];
        while (*link != index) link = &entries[*link].next;
        *link = e.next;
        e = {};
    }

public:
    void init(uint64_t budget, uint64_t bytes, uint64_t page, TableResidency& charge, bool lock) {
        stride = bytes;
        require(budget >= stride && budget <= INT64_MAX && budget / stride < none);
        size_t n = budget / stride;
        charge.row_cache_bytes = aligned(budget, page);
        auto& total = lock ? charge.pinned_tables : charge.cache_tables;
        total = add(total, charge.row_cache_bytes);
        charge.index_bytes = multiply(n, sizeof(Entry) + sizeof(uint32_t));
        storage.map(-1, 0, charge.row_cache_bytes, lock ? PinKind::PinnedMlock : PinKind::EvictableCache);
        // Fault writable pages in now, including the last partial cache row.
        volatile auto* data = storage.data;
        for (uint64_t i = 0; i < storage.bytes; i += page) data[i] = std::byte{};
        storage.verify(page);
        entries.resize(n);
        heads.assign(n, none);
    }
    size_t capacity() const { return entries.size(); }
    std::byte* data(uint32_t index) { return storage.data + index * stride; }

    uint32_t pin(uint64_t row, bool lookup, bool& hit, bool& eviction, bool& useful) {
        auto& head = heads[row % heads.size()];
        for (auto i = head; i != none; i = entries[i].next) {
            auto& e = entries[i];
            if (e.row == row && e.valid) {
                e.pinned = e.reference = true;
                hit = true;
                useful = lookup && e.prefetched;
                if (lookup) e.prefetched = false;
                return i;
            }
        }
        // A window has at most capacity() distinct rows, so at least one
        // unpinned entry exists. Give each reference one second chance.
        for (size_t sweep = 0; sweep < 2 * entries.size(); ++sweep) {
            const auto index = static_cast<uint32_t>(hand);
            hand = (hand + 1) % entries.size();
            auto& e = entries[index];
            if (e.pinned || e.filling) continue;
            if (e.reference) {
                e.reference = false;
                continue;
            }
            if (e.valid) {
                eviction = true;
                remove(index);
            }
            e = {row, head, false, true, true, true, !lookup};
            head = index;
            return index;
        }
        return none;
    }

    void release(uint32_t index, bool success) {
        auto& e = entries[index];
        if (e.filling && !success) remove(index);
        else {
            e.valid = true;
            e.pinned = e.filling = false;
        }
    }
};

struct Request {
    uint64_t row;
    size_t output;
};
struct Group {
    size_t begin{}, end{};
    uint32_t slot{none};
};

struct FileLease {
    int fd{-1};
    ~FileLease() { if (fd >= 0) close(fd); }
};
} // namespace

struct TieredTableStore::Impl {
    TableDescriptor desc;
    TableStoreOptions options;
    std::vector<TablePart> parts;
    std::vector<Part> layout;
    std::vector<TableBacking> ranges;
    std::unique_ptr<Mapping[]> mappings;
    TableResidency charge{};
    FileLease lease;
    uint64_t file_size{}, page{};
    Gather gather;
    std::vector<StorageView> views;
    RowCache cache;
    std::vector<std::unique_ptr<IoUringReader>> readers;
    ReaderStats io_stats() const noexcept {
        ReaderStats total{};
        total.using_ring = !readers.empty();
        for (const auto& reader : readers) {
            const auto stats = reader->stats();
            total.reads += stats.reads;
            total.bytes += stats.bytes;
            total.failures += stats.failures;
            total.using_ring &= stats.using_ring;
            if (stats.setup_errno) total.setup_errno = stats.setup_errno;
            if (stats.last_errno) total.last_errno = stats.last_errno;
        }
        return total;
    }
    std::vector<ReadExtent> extents;
    std::vector<Request> sorted;
    std::vector<Group> groups;
    std::vector<unsigned char> residency;

    std::atomic<uint64_t> hits{}, misses{}, duplicates{}, evictions{}, prefetch_hits{};
    std::atomic<uint64_t> stale{}, residency_misses{}, major_faults{};
    std::mutex gather_mutex, mutex;
    std::condition_variable wake;
    std::thread worker;
    bool started{}, stop{}, awaiting{}, busy{};
    Status result{};
    uint64_t generation{}, demand_generation{}, active_generation{};
    std::vector<uint64_t> demand, future, active;

    Impl(const TableDescriptor& descriptor, TableStoreOptions opts)
        : desc(descriptor), options(opts), parts(desc.parts.begin(), desc.parts.end()) {
        desc.parts = parts;
        validate_codec(desc);
        require(options.max_rows && (opts.fd >= 0 || desc.fd_lease <= INT32_MAX));
        lease.fd = fcntl(opts.fd >= 0 ? opts.fd : static_cast<int>(desc.fd_lease), F_DUPFD_CLOEXEC, 0);
        check_os(lease.fd);
        struct stat st{};
        struct statfs fs{};
        check_os(fstat(lease.fd, &st));
        check_os(fstatfs(lease.fd, &fs));
        require(S_ISREG(st.st_mode) && st.st_size > 0);
        file_size = st.st_size;
        page = sysconf(_SC_PAGESIZE);
        require(power_of_two(page));
        bind_parts(st, fs);
        sorted.reserve(opts.max_rows);
        groups.reserve(opts.max_rows);
        demand.reserve(opts.max_rows);
        active.reserve(opts.max_rows);
        future.reserve(size_t(opts.max_rows) * 2);
        if (desc.mode != TableMode::Ram) {
            worker = std::thread(&Impl::loop, this);
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return started; });
            if (stop) {
                lock.unlock();
                worker.join();
                throw std::runtime_error("table thread affinity failed");
            }
        }
    }

    ~Impl() {
        if (worker.joinable()) {
            {
                std::lock_guard lock(mutex);
                future.clear();
                stop = true;
                wake.notify_all();
            }
            worker.join();
        }
    }

    void bind_parts(const struct stat& st, const struct statfs& fs) {
        const bool huge = fs.f_type == HUGETLBFS_MAGIC;
        const uint64_t unit = huge ? uint64_t(fs.f_bsize) : page;
        uint64_t hot_stride = 0, gather_size = 0, largest = 0;
        size_t cold_parts = 0;
        layout.resize(parts.size());
        views.resize(parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            auto& p = parts[i];
            require(item_size(p.dtype) && p.row_bytes && p.row_stride >= p.row_bytes &&
                    p.row_bytes % item_size(p.dtype) == 0 && power_of_two(p.alignment) &&
                    p.alignment <= page && p.offset % p.alignment == 0 &&
                    p.backing <= PinKind::EvictableCache && fits(p.offset, p.length, file_size) &&
                    add(multiply(desc.row_count - 1, p.row_stride), p.row_bytes) <= p.length);
            for (size_t j = 0; j < i; ++j)
                require(parts[j].offset + parts[j].length <= p.offset ||
                        p.offset + p.length <= parts[j].offset);
            auto& info = layout[i];
            info.in_gather = aligned(gather_size, p.alignment);
            info.stride = aligned(p.row_bytes, p.alignment);
            gather_size = add(info.in_gather, multiply(info.stride, options.max_rows));
            largest = std::max(largest, p.row_bytes);
            if (desc.mode == TableMode::NvmeCache ||
                (desc.mode == TableMode::Hybrid && p.backing == PinKind::EvictableCache)) {
                info.in_cache = hot_stride;
                hot_stride = add(hot_stride, p.row_bytes);
                ++cold_parts;
                continue;
            }
            if (desc.mode == TableMode::PageCache) p.backing = PinKind::EvictableCache;
            else {
                require(p.backing != PinKind::EvictableCache &&
                        (p.backing != PinKind::PinnedTmpfs || fs.f_type == TMPFS_MAGIC) &&
                        (p.backing != PinKind::PinnedHuge || huge));
            }
            const uint64_t offset = p.offset & ~(unit - 1);
            const uint64_t end = aligned(p.offset + p.length, unit);
            ranges.push_back({st.st_dev, st.st_ino, offset, end - offset, p.backing});
        }
        map_ranges(unit);
        for (size_t i = 0; i < ranges.size(); ++i)
            mappings[i].verify(page, ranges[i].kind == PinKind::EvictableCache);
        if (cold_parts) {
            cache.init(desc.cache_bytes, hot_stride, page, charge, options.lock_row_cache);
            // Separate rings own disjoint buffers. The synchronous fallback
            // already has a pread pool, so never multiply that pool per lane.
            auto add_reader = [&] {
                readers.push_back(std::make_unique<IoUringReader>(
                    lease.fd, options.io_alignment, options.io_window));
            };
            add_reader();
            if (options.lookup_pool && readers.front()->stats().using_ring) {
                while (readers.size() < options.lookup_pool->lanes()) {
                    add_reader();
                    if (!readers.back()->stats().using_ring) {
                        readers.resize(1);
                        break;
                    }
                }
            }
            extents.reserve(multiply(options.max_rows, cold_parts));
        }
        if (desc.mode == TableMode::PageCache) residency.resize(ceil_div(largest, page) + 1);
        charge.gather_bytes = aligned(gather_size, page);
        gather.init(charge.gather_bytes);
        for (size_t i = 0; i < parts.size(); ++i) {
            auto& info = layout[i];
            views[i] = {gather.data + info.in_gather, 0, info.stride,
                        static_cast<uint32_t>(parts[i].alignment), parts[i].dtype};
        }
    }

    void map_ranges(uint64_t unit) {
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
            return a.offset < b.offset;
        });
        size_t count = 0;
        for (const auto& r : ranges) {
            if (count && ranges[count - 1].offset + ranges[count - 1].length > r.offset) {
                auto& prev = ranges[count - 1];
                require(prev.kind == r.kind);
                prev.length = std::max(prev.length, r.offset + r.length - prev.offset);
            } else ranges[count++] = r;
        }
        ranges.resize(count);
        mappings = std::make_unique<Mapping[]>(count);
        for (size_t i = 0; i < count; ++i) {
            auto& r = ranges[i];
            auto& n = r.kind == PinKind::EvictableCache ? charge.cache_tables : charge.pinned_tables;
            n = add(n, r.length);
            auto& mapping = mappings[i];
            mapping.map(lease.fd, r.offset, r.length, r.kind);
            const volatile std::byte* data = mapping.data;
            for (uint64_t j = 0; j < r.length; j += unit) (void)data[j];
            // Direct parts may share a file page with a resident slice.
            for (size_t k = 0; k < parts.size(); ++k) {
                const auto& p = parts[k];
                if (desc.mode == TableMode::Hybrid && p.backing == PinKind::EvictableCache) continue;
                if (p.offset >= r.offset && fits(p.offset - r.offset, p.length, r.length))
                    layout[k].file = mapping.data + (p.offset - r.offset);
            }
        }
    }

    Status validate(std::span<const uint64_t> ids) const {
        if (ids.size() > options.max_rows) return Status::Capacity;
        for (auto row : ids)
            if (row < desc.first_row || row - desc.first_row >= desc.row_count) return Status::Invalid;
        return Status::Ok;
    }

    // Under mutex, an empty prefetch is also a generation fence.
    bool advance(uint64_t next) {
        if (next < generation) {
            ++stale;
            return false;
        }
        if (next > generation) {
            generation = next;
            stale += future.size();
            future.clear();
        }
        return true;
    }

    Status prefetch(std::span<const uint64_t> ids, uint64_t gen) {
        auto status = validate(ids);
        if (status != Status::Ok) return status;
        std::lock_guard lock(mutex);
        if (!advance(gen)) return Status::Invalid;
        if (desc.mode == TableMode::Ram) return Status::Ok;
        auto initial = future.size();
        for (auto id : ids) {
            auto contains = [id](const auto& queue) {
                return std::find(queue.begin(), queue.end(), id) != queue.end();
            };
            if (contains(future) || (active_generation == gen && contains(active)) ||
                (awaiting && demand_generation == gen && contains(demand))) {
                ++duplicates;
                continue;
            }
            if (future.size() == 2 * size_t(options.max_rows)) {
                future.resize(initial);
                return Status::Capacity;
            }
            future.push_back(id);
        }
        wake.notify_all();
        return Status::Ok;
    }

    // One gather buffer and one callback at a time, independently of the
    // prefetch queue. No I/O lock is held during disk reads or decoding.
    Status lookup(std::span<const uint64_t> ids, uint64_t gen, MatrixView out, Workspace scratch) {
        auto status = validate(ids);
        if (status != Status::Ok) return status;
        uint64_t width = uint64_t(desc.width) * item_size(out.dtype);
        if (!out.stride_bytes) out.stride_bytes = width;
        uint64_t last;
        if (ids.empty() || !width || !out.data || out.columns != desc.width || out.rows != ids.size() ||
            out.stride_bytes < width || !checked_mul(ids.size() - 1, out.stride_bytes, last) ||
            !fits(last, width, out.bytes) || last + width > UINTPTR_MAX - uintptr_t(out.data) ||
            (out.alignment && (!power_of_two(out.alignment) || uintptr_t(out.data) % out.alignment)))
            return Status::Invalid;
        std::lock_guard owner(gather_mutex);
        {
            std::unique_lock lock(mutex);
            if (!advance(gen)) return Status::Invalid;
            if (desc.mode == TableMode::Ram) {
                lock.unlock();
                status = process(ids, gen, true);
                lock.lock();
            } else {
                demand.assign(ids.begin(), ids.end());
                demand_generation = gen;
                awaiting = true;
                // Promote queued IDs to the demand rather than read them twice.
                for (uint64_t row : ids) {
                    auto pos = std::find(future.begin(), future.end(), row);
                    if (pos != future.end()) {
                        future.erase(pos);
                        ++duplicates;
                    }
                }
                wake.notify_all();
                wake.wait(lock, [&] { return !awaiting; });
                status = result;
            }
            if (status != Status::Ok || generation != gen) return Status::Invalid;
        }
        for (size_t i = 0; i < views.size(); ++i)
            views[i].bytes = (ids.size() - 1) * views[i].stride_bytes + parts[i].row_bytes;
        try {
            status = desc.decode(desc, views, out, scratch);
        } catch (...) {
            gather.fence(scratch.stream);
            throw;
        }
        gather.fence(scratch.stream);
        std::lock_guard lock(mutex);
        return generation == gen ? status : Status::Invalid;
    }

    void loop() {
        const bool ok = !options.bind_io_thread || options.bind_io_thread(options.context);
        std::unique_lock lock(mutex);
        started = true;
        stop = !ok;
        wake.notify_all();
        while (!stop) {
            wake.wait(lock, [&] { return stop || awaiting || !future.empty(); });
            if (stop) break;
            const bool lookup = awaiting;
            busy = true;
            active_generation = lookup ? demand_generation : generation;
            if (lookup) active.assign(demand.begin(), demand.end());
            else {
                auto n = std::min<size_t>(options.max_rows, future.size());
                active.assign(future.begin(), future.begin() + n);
                future.erase(future.begin(), future.begin() + n);
            }
            lock.unlock();
            auto status = process(active, active_generation, lookup);
            lock.lock();
            if (lookup) {
                result = status;
                awaiting = false;
            }
            active.clear();
            busy = false;
            wake.notify_all();
        }
    }

    bool fill(Group& group, bool lookup) {
        const auto row = sorted[group.begin].row;
        bool hit = false, eviction = false, useful = false;
        group.slot = cache.pin(row, lookup, hit, eviction, useful);
        if (group.slot == none) return false;
        if (hit) {
            ++hits;
            if (useful) ++prefetch_hits;
            return true;
        }
        if (eviction) ++evictions;
        ++misses;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& info = layout[i];
            if (info.file) continue;
            const auto& p = parts[i];
            auto* dst = cache.data(group.slot) + info.in_cache;
            extents.push_back({p.offset + row * p.row_stride, {dst, p.row_bytes}});
        }
        return true;
    }

    bool copy_group(const Group& group, bool lookup) {
        const auto row = sorted[group.begin].row;
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& info = layout[i];
            const auto& p = parts[i];
            const auto* source = info.file ? info.file + row * p.row_stride
                                           : cache.data(group.slot) + info.in_cache;
            if (desc.mode == TableMode::PageCache) {
                const auto base = uintptr_t(source) & ~(page - 1);
                const auto length = uintptr_t(source) - base + p.row_bytes;
                if (mincore(reinterpret_cast<void*>(base), length, residency.data())) return false;
                for (size_t j = 0; j < ceil_div(length, page); ++j) {
                    if (!(residency[j] & 1)) ++residency_misses;
                    if (!lookup) {
                        const volatile auto* touch = reinterpret_cast<const volatile std::byte*>(base + j * page);
                        (void)*touch;
                    }
                }
            }
            if (!lookup) continue;
            auto* target = gather.data + info.in_gather;
            auto* first = target + sorted[group.begin].output * info.stride;
            std::memcpy(first, source, p.row_bytes);
            for (size_t k = group.begin + 1; k < group.end; ++k)
                std::memcpy(target + sorted[k].output * info.stride, first, p.row_bytes);
        }
        return true;
    }

    Status process(std::span<const uint64_t> ids, uint64_t gen, bool lookup) {
        const bool file_cache = desc.mode == TableMode::PageCache;
        struct rusage before{};
        if (file_cache) {
            struct stat st{};
            if (fstat(lease.fd, &st) || uint64_t(st.st_size) != file_size ||
                getrusage(RUSAGE_THREAD, &before)) return Status::Invalid;
        }
        sorted.clear();
        for (size_t i = 0; i < ids.size(); ++i) sorted.push_back({ids[i] - desc.first_row, i});
        std::sort(sorted.begin(), sorted.end(), [](auto a, auto b) { return a.row < b.row; });
        size_t next = 0;
        while (next < sorted.size()) {
            groups.clear();
            extents.clear();
            bool ok = true;
            while (next < sorted.size() && (readers.empty() || groups.size() < cache.capacity())) {
                size_t begin = next++;
                while (next < sorted.size() && sorted[next].row == sorted[begin].row) ++next;
                duplicates += next - begin - 1;
                groups.push_back({begin, next});
                if (!readers.empty() && !fill(groups.back(), lookup)) {
                    ok = false;
                    break;
                }
            }
            // Cache pinning and publication stay single-owner. Until join,
            // each extent writes one unique (pinned slot, table part).
            auto* pool = lookup ? options.lookup_pool : nullptr;
            if (ok && !extents.empty()) {
                if (pool && readers.size() > 1 && groups.size() >= LookupPool::threshold) {
                    std::atomic<bool> failed{};
                    pool->ranges(extents.size(), [&](unsigned lane, size_t begin, size_t end) noexcept {
                        if (!readers[lane]->read(std::span(extents).subspan(begin, end - begin)))
                            failed.store(true, std::memory_order_relaxed);
                    });
                    ok = !failed.load(std::memory_order_relaxed);
                } else {
                    ok = readers.front()->read(extents);
                }
            }
            {
                std::lock_guard lock(mutex);
                if (generation != gen) {
                    stale += groups.size();
                    ok = false;
                }
            }
            // No entry becomes visible until all parts have arrived. The
            // pinned gather holds a separate copy through the decoder event.
            // Only PageCache probes use shared mincore scratch. Every
            // other group has immutable inputs and distinct output indices.
            const bool parallel = pool && !file_cache && groups.size() >= LookupPool::threshold;
            if (ok && parallel) {
                pool->ranges(groups.size(), [&](unsigned, size_t begin, size_t end) noexcept {
                    for (size_t i = begin; i < end; ++i) copy_group(groups[i], true);
                });
            }
            for (const auto& group : groups) {
                if (ok && !parallel && (lookup || file_cache)) ok = copy_group(group, lookup);
                if (group.slot != none) cache.release(group.slot, ok);
            }
            if (!ok) return Status::Invalid;
        }
        if (file_cache) {
            struct rusage after{};
            if (getrusage(RUSAGE_THREAD, &after)) return Status::Invalid;
            major_faults += after.ru_majflt - before.ru_majflt;
        }
        return Status::Ok;
    }
};

TieredTableStore::TieredTableStore(const TableDescriptor& d, TableStoreOptions options)
    : impl_(std::make_unique<Impl>(d, options)) {}
TieredTableStore::~TieredTableStore() = default;

const TableDescriptor& TieredTableStore::descriptor() const noexcept { return impl_->desc; }

DispatchStatus TieredTableStore::lookup(std::span<const uint64_t> ids, uint64_t generation,
                                       MatrixView out, Workspace scratch) {
    return impl_->lookup(ids, generation, out, scratch);
}
DispatchStatus TieredTableStore::prefetch(std::span<const uint64_t> ids, uint64_t generation) {
    return impl_->prefetch(ids, generation);
}
void TieredTableStore::drain() {
    std::unique_lock lock(impl_->mutex);
    impl_->wake.wait(lock, [&] { return !impl_->busy && !impl_->awaiting && impl_->future.empty(); });
}
TableResidency TieredTableStore::residency() const noexcept { return impl_->charge; }
std::span<const TableBacking> TieredTableStore::backings() const noexcept { return impl_->ranges; }
TableStats TieredTableStore::stats() const noexcept {
    auto& p = *impl_;
    return {p.io_stats(), p.hits.load(), p.misses.load(),
            p.duplicates.load(), p.evictions.load(), p.prefetch_hits.load(), p.stale.load(),
            p.residency_misses.load(), p.major_faults.load()};
}
} // namespace hdlab
