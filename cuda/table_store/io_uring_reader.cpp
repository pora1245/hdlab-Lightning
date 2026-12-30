#include "io_uring_reader.hpp"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace hdlab {
namespace {
[[noreturn]] void io_error(const char* what) {
    throw std::system_error(errno, std::generic_category(), what);
}

struct Mapping {
    std::byte* base{};
    size_t bytes{};

    void map(int fd, size_t size, off_t offset) {
        const auto flags = fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED;
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, offset);
        if (p == MAP_FAILED) io_error("ring mmap");
        base = static_cast<std::byte*>(p);
        bytes = size;
    }
    ~Mapping() { if (base) munmap(base, bytes); }
};

constexpr unsigned depth = 64;
struct Window {
    uint64_t offset;
    uint32_t bytes;
    std::byte* data;
    int result;
};

// A single worker owns both cursors and drains each batch before reusing
// any SQE or DMA storage. Completions can arrive in any order.
struct Ring {
    int fd{-1}, setup_errno{};
    Mapping sq, cq, entries;
    io_uring_params params{};
    uint64_t sequence{};
    int broken{};

    ~Ring() { if (fd >= 0) close(fd); }

    void init() {
        fd = static_cast<int>(syscall(SYS_io_uring_setup, depth, &params));
        if (fd < 0) {
            setup_errno = errno;
            if (errno == ENOSYS || errno == EPERM || errno == EACCES) {
                std::fprintf(stderr,
                             "hdlab-table-store: io_uring_setup unavailable (errno=%d); "
                             "using parallel O_DIRECT pread fallback\n",
                             setup_errno);
                return;
            }
            io_error("io_uring_setup");
        }
        size_t sq_bytes = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        size_t cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) sq_bytes = std::max(sq_bytes, cq_bytes);
        else cq.map(fd, cq_bytes, IORING_OFF_CQ_RING);
        sq.map(fd, sq_bytes, IORING_OFF_SQ_RING);
        entries.map(fd, params.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
    }

    bool read(int file, std::span<Window*> batch) {
        if (broken) { errno = broken; return false; }
        const auto& s = params.sq_off;
        auto* tail = reinterpret_cast<unsigned*>(sq.base + s.tail);
        auto* submitted = reinterpret_cast<unsigned*>(sq.base + s.head);
        unsigned t = __atomic_load_n(tail, __ATOMIC_RELAXED);
        const uint64_t first = sequence + 1;
        for (auto* w : batch) {
            const unsigned index = t++ & (params.sq_entries - 1);
            auto& item = reinterpret_cast<io_uring_sqe*>(entries.base)[index];
            item = {};
            item.opcode = IORING_OP_READ;
            item.fd = file;
            item.off = w->offset;
            item.addr = uintptr_t(w->data);
            item.len = w->bytes;
            item.user_data = ++sequence;
            reinterpret_cast<unsigned*>(sq.base + s.array)[index] = index;
        }
        __atomic_store_n(tail, t, __ATOMIC_RELEASE);

        const auto& c = params.cq_off;
        auto* base = cq.base ? cq.base : sq.base;
        auto* head = reinterpret_cast<unsigned*>(base + c.head);
        auto* ready = reinterpret_cast<unsigned*>(base + c.tail);
        const unsigned h = __atomic_load_n(head, __ATOMIC_RELAXED);
        unsigned retries = 0;
        // A partial submission must never wait for more than it issued.
        // Re-read the kernel head after EINTR to avoid double submission.
        while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) - h < batch.size()) {
            unsigned send = t - __atomic_load_n(submitted, __ATOMIC_ACQUIRE);
            long rc = syscall(SYS_io_uring_enter, fd, send, send ? 0U : unsigned(batch.size()),
                              send ? 0U : IORING_ENTER_GETEVENTS, nullptr, size_t(0));
            if (rc < 0 || (send && !rc)) {
                if ((!rc || errno == EINTR || errno == EAGAIN) && ++retries <= 4) continue;
                broken = errno = rc ? errno : EAGAIN;
                return false;
            }
        }
        std::array<bool, depth> seen{};
        for (unsigned i = 0; i < batch.size(); ++i) {
            const auto& result = reinterpret_cast<io_uring_cqe*>(base + c.cqes)[(h+i) & (params.cq_entries-1)];
            const auto slot = result.user_data - first;
            if (slot >= batch.size() || seen[slot]) {
                broken = errno = EIO;
                return false;
            }
            seen[slot] = true;
            batch[slot]->result = result.res;
        }
        __atomic_store_n(head, h + unsigned(batch.size()), __ATOMIC_RELEASE);
        return true;
    }
};
} // namespace

struct IoUringReader::Impl {
    int fd{-1};
    uint32_t alignment{}, window{};
    uint64_t file_size{};
    // Keep the DMA window off the heap. Tear down all ring mappings before
    // unmapping the window, even after an uncertain submission failure.
    Mapping window_map;
    std::byte* buffer{};
    // Never reuse an uncertain submission's buffers for synchronous reads.
    Mapping fallback;
    std::atomic<bool> synchronous{};
    std::atomic<int> last_error{};
    Ring ring;
    std::atomic<uint64_t> reads{}, bytes{}, failures{};
    // Pre-spawned parallel O_DIRECT pread pool when io_uring is blocked (e.g., default container seccomp).
    static constexpr unsigned pread_threads = 8;
    std::mutex load_mu;
    std::mutex pool_mu;
    std::condition_variable pool_cv, pool_done_cv;
    std::vector<std::thread> pool;
    Window** pool_batch{};
    unsigned pool_count{}, pool_remaining{};
    uint64_t pool_gen{};
    std::atomic<unsigned> pool_next{};
    bool pool_stop{};

    void start_pread_pool() {
        pool.reserve(pread_threads);
        for (unsigned t = 0; t < pread_threads; ++t) {
            pool.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    Window** batch = nullptr;
                    unsigned count = 0;
                    {
                        std::unique_lock lk(pool_mu);
                        pool_cv.wait(lk, [&] { return pool_stop || pool_gen != seen; });
                        if (pool_stop) return;
                        seen = pool_gen;
                        batch = pool_batch;
                        count = pool_count;
                    }
                    for (;;) {
                        unsigned idx = pool_next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= count) break;
                        auto& w = *batch[idx];
                        ssize_t rc = pread(fd, w.data, w.bytes, w.offset);
                        w.result = rc < 0 ? -errno : static_cast<int>(rc);
                    }
                    {
                        std::lock_guard lk(pool_mu);
                        if (--pool_remaining == 0) pool_done_cv.notify_one();
                    }
                }
            });
        }
    }

    void parallel_pread(Window** batch, unsigned count) {
        if (pool.empty() || count <= 1) {
            for (unsigned i = 0; i < count; ++i) {
                auto& w = *batch[i];
                ssize_t rc = pread(fd, w.data, w.bytes, w.offset);
                w.result = rc < 0 ? -errno : static_cast<int>(rc);
            }
            return;
        }
        std::lock_guard submit_lk(load_mu);
        {
            std::lock_guard lk(pool_mu);
            pool_batch = batch;
            pool_count = count;
            pool_next.store(0, std::memory_order_relaxed);
            pool_remaining = static_cast<unsigned>(pool.size());
            ++pool_gen;
        }
        pool_cv.notify_all();
        std::unique_lock lk(pool_mu);
        pool_done_cv.wait(lk, [&] { return pool_remaining == 0; });
    }

    ~Impl() {
        if (!pool.empty()) {
            {
                std::lock_guard lk(pool_mu);
                pool_stop = true;
            }
            pool_cv.notify_all();
            for (auto& th : pool)
                if (th.joinable()) th.join();
        }
        if (fd >= 0) close(fd);
    }

    void init(int input, uint32_t align, uint32_t size) {
        if (!power_of_two(align) || align < 512 || !size || size % align || size > INT32_MAX)
            throw std::invalid_argument("direct I/O sizing");
        alignment = align;
        window = size;
        struct stat original{}, actual{};
        if (fstat(input, &original) < 0) io_error("table fd");
        if (!S_ISREG(original.st_mode)) throw std::invalid_argument("table file");
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", input);
        fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd < 0 || fstat(fd, &actual)) io_error("direct open");
        if (actual.st_dev != original.st_dev || actual.st_ino != original.st_ino ||
            actual.st_size != original.st_size) throw std::runtime_error("table lease changed");
        file_size = actual.st_size;
        const size_t padding = align > sysconf(_SC_PAGESIZE) ? align - 1 : 0;
        window_map.map(-1, size_t(depth) * size + padding, 0);
        const auto base = reinterpret_cast<uintptr_t>(window_map.base);
        buffer = window_map.base + ((-base) & (align - 1));
        ring.init();
        synchronous = ring.fd < 0;
        if (synchronous) start_pread_pool();
        else fallback.map(-1, window_map.bytes, 0);
    }

    bool load(std::span<Window> windows) {
        std::array<Window*, depth> pending;
        unsigned n = 0;
        for (auto& w : windows) pending[n++] = &w;
        for (int retry = 0; retry < 8 && n; ++retry) {
            reads += n;
            if (!synchronous && retry == 4) synchronous = true;
            if (!synchronous && !ring.read(fd, {pending.data(), n})) {
                if (errno != EINTR && errno != EAGAIN) return false;
                // Part of this batch may still be in flight on the old mapping.
                auto base = reinterpret_cast<uintptr_t>(fallback.base);
                buffer = fallback.base + ((-base) & (alignment - 1));
                for (unsigned i = 0; i < n; ++i)
                    pending[i]->data = buffer + size_t(i) * window;
                synchronous = true;
            }
            if (synchronous) {
                parallel_pread(pending.data(), n);
            }
            unsigned again = 0;
            for (unsigned i = 0; i < n; ++i) {
                auto& w = *pending[i];
                if (w.result == -EAGAIN || w.result == -EINTR) {
                    errno = -w.result;
                    pending[again++] = &w;
                    continue;
                }
                if (w.result < 0) { errno = -w.result; return false; }
                bytes += w.result;
                if (uint64_t(w.result) != std::min<uint64_t>(w.bytes, file_size - w.offset)) {
                    errno = EIO;
                    return false;
                }
            }
            n = again;
        }
        return n == 0;
    }

    bool read(std::span<ReadExtent> extents) {
        for (const auto& e : extents)
            if (e.destination.empty() || !fits(e.offset, e.destination.size(), file_size)) {
                errno = EINVAL;
                return false;
            }
        std::sort(extents.begin(), extents.end(),
                  [](const auto& a, const auto& b) { return a.offset < b.offset; });
        std::array<Window, depth> windows;
        unsigned n = 0;
        size_t first = 0;
        auto flush = [&] {
            if (!load({windows.data(), n})) return false;
            // A long request may cover later, nested requests. Scatter to
            // every intersecting destination before retiring each window.
            for (unsigned k = 0; k < n; ++k) {
                const auto& w = windows[k];
                const auto limit = w.offset + w.bytes;
                for (size_t j = first; j < extents.size(); ++j) {
                    auto [pos, out] = extents[j];
                    if (pos >= limit) break;
                    auto lo = std::max(pos, w.offset);
                    auto hi = std::min(pos + out.size(), limit);
                    if (lo < hi) std::memcpy(out.data() + (lo - pos), w.data + (lo - w.offset), hi - lo);
                    if (j == first && pos + out.size() <= limit) ++first;
                }
            }
            n = 0;
            return true;
        };

        uint64_t covered = 0;
        for (const auto& e : extents) {
            uint64_t end;
            if (!align_up(e.offset + e.destination.size(), alignment, end)) {
                errno = EOVERFLOW;
                return false;
            }
            auto pos = std::max(covered, e.offset & ~uint64_t(alignment - 1));
            if (pos >= end) continue;
            // Extend the last aligned run before taking another queue slot.
            if (n && pos == covered) {
                auto& prev = windows[n - 1];
                prev.bytes = std::min<uint64_t>(window, end - prev.offset);
                pos = prev.offset + prev.bytes;
            }
            while (pos < end) {
                if (n == depth && !flush()) return false;
                auto len = uint32_t(std::min<uint64_t>(window, end - pos));
                windows[n] = {pos, len, buffer + size_t(n) * window, 0};
                ++n;
                pos += len;
            }
            covered = end;
        }
        return !n || flush();
    }
};

IoUringReader::IoUringReader(int fd, uint32_t alignment, uint32_t window)
    : impl_(std::make_unique<Impl>()) {
    impl_->init(fd, alignment, window);
}
IoUringReader::~IoUringReader() = default;

bool IoUringReader::read(std::span<ReadExtent> extents) {
    if (impl_->read(extents)) {
        impl_->last_error = 0;
        return true;
    }
    impl_->last_error = errno;
    ++impl_->failures;
    return false;
}

ReaderStats IoUringReader::stats() const noexcept {
    return {impl_->reads.load(), impl_->bytes.load(), impl_->failures.load(),
            impl_->ring.setup_errno, !impl_->synchronous.load(), impl_->last_error.load()};
}
} // namespace hdlab
