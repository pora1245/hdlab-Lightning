#include "io_uring_reader.hpp"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <atomic>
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

// One outstanding SQE per aligned window. The table worker owns both ring
// cursors, the file and the buffer until the matching CQE has been consumed.
struct Ring {
    int fd{-1}, setup_errno{};
    Mapping sq, cq, entries;
    io_uring_params params{};
    uint64_t sequence{};
    bool broken{};

    ~Ring() { if (fd >= 0) close(fd); }

    void init() {
        fd = static_cast<int>(syscall(SYS_io_uring_setup, 2U, &params));
        if (fd < 0) {
            setup_errno = errno;
            if (errno == ENOSYS || errno == EPERM || errno == EACCES) return;
            io_error("io_uring_setup");
        }
        size_t sq_bytes = params.sq_off.array + params.sq_entries * sizeof(unsigned);
        size_t cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) sq_bytes = std::max(sq_bytes, cq_bytes);
        else cq.map(fd, cq_bytes, IORING_OFF_CQ_RING);
        sq.map(fd, sq_bytes, IORING_OFF_SQ_RING);
        entries.map(fd, params.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
    }

    int read(int file, void* buffer, uint64_t offset, uint32_t bytes) {
        if (broken) return -EIO;
        const auto& s = params.sq_off;
        auto* tail = reinterpret_cast<unsigned*>(sq.base + s.tail);
        const unsigned t = __atomic_load_n(tail, __ATOMIC_RELAXED);
        const unsigned index = t & (params.sq_entries - 1);
        auto& item = reinterpret_cast<io_uring_sqe*>(entries.base)[index];
        item = {};
        item.opcode = IORING_OP_READ;
        item.fd = file;
        item.off = offset;
        item.addr = uintptr_t(buffer);
        item.len = bytes;
        item.user_data = ++sequence;
        reinterpret_cast<unsigned*>(sq.base + s.array)[index] = index;
        __atomic_store_n(tail, t + 1, __ATOMIC_RELEASE);

        const auto& c = params.cq_off;
        auto* base = cq.base ? cq.base : sq.base;
        auto* head = reinterpret_cast<unsigned*>(base + c.head);
        const unsigned h = __atomic_load_n(head, __ATOMIC_RELAXED);
        auto* ready = reinterpret_cast<unsigned*>(base + c.tail);
        auto* submitted = reinterpret_cast<unsigned*>(sq.base + s.head);
        unsigned retries = 0;
        while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) == h) {
            // Never submit twice if a signal interrupts the wait after issue.
            const unsigned send = __atomic_load_n(submitted, __ATOMIC_ACQUIRE) == t ? 1 : 0;
            long rc = syscall(SYS_io_uring_enter, fd, send, 1U, IORING_ENTER_GETEVENTS,
                              nullptr, size_t(0));
            if (rc < 0) {
                if ((errno == EINTR || errno == EAGAIN) && ++retries <= 4) continue;
                broken = true; // Quarantine this buffer and ring until teardown.
                return -EIO;
            }
        }
        const auto& result = reinterpret_cast<io_uring_cqe*>(base + c.cqes)[h & (params.cq_entries - 1)];
        const int value = result.res;
        broken = result.user_data != sequence;
        __atomic_store_n(head, h + 1, __ATOMIC_RELEASE);
        return broken ? -EIO : value;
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
    Ring ring;
    std::atomic<uint64_t> reads{}, bytes{}, failures{};

    ~Impl() { if (fd >= 0) close(fd); }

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
        window_map.map(-1, size + padding, 0);
        const auto base = reinterpret_cast<uintptr_t>(window_map.base);
        buffer = window_map.base + ((-base) & (align - 1));
        std::memset(buffer, 0, window);
        ring.init();
    }

    bool load(uint64_t offset, uint32_t count) {
        for (int retry = 0; retry < 4; ++retry) {
            ++reads;
            int n;
            if (ring.fd >= 0) n = ring.read(fd, buffer, offset, count);
            else {
                n = static_cast<int>(pread(fd, buffer, count, static_cast<off_t>(offset)));
                if (n < 0) n = -errno;
            }
            if (n == -EAGAIN || n == -EINTR) continue;
            if (n < 0) return false;
            bytes += n;
            // The only legal short read is the originally verified EOF.
            return uint64_t(n) == std::min<uint64_t>(count, file_size - offset);
        }
        return false;
    }

    bool read(std::span<ReadExtent> extents) {
        for (const auto& e : extents)
            if (e.destination.empty() || !fits(e.offset, e.destination.size(), file_size))
                return false;
        std::sort(extents.begin(), extents.end(),
                  [](const auto& a, const auto& b) { return a.offset < b.offset; });
        uint64_t base = 0, end = 0;
        for (size_t i = 0; i < extents.size(); ++i) {
            auto [pos, out] = extents[i];
            while (!out.empty()) {
                if (pos < base || pos >= end) {
                    base = pos & ~uint64_t(alignment - 1);
                    end = base;
                    // Include all adjacent or overlapping aligned blocks that fit.
                    for (size_t j = i; j < extents.size(); ++j) {
                        const auto& part = extents[j];
                        if ((part.offset & ~uint64_t(alignment - 1)) > end) break;
                        uint64_t limit;
                        if (!align_up(part.offset + part.destination.size(), alignment, limit))
                            return false;
                        end = std::min(base + window, std::max(end, limit));
                        if (end == base + window) break;
                    }
                    if (!load(base, static_cast<uint32_t>(end - base))) return false;
                }
                const size_t n = std::min<uint64_t>(end - pos, out.size());
                std::memcpy(out.data(), buffer + (pos - base), n);
                pos += n;
                out = out.subspan(n);
            }
        }
        return true;
    }
};

IoUringReader::IoUringReader(int fd, uint32_t alignment, uint32_t window)
    : impl_(std::make_unique<Impl>()) {
    impl_->init(fd, alignment, window);
}
IoUringReader::~IoUringReader() = default;

bool IoUringReader::read(std::span<ReadExtent> extents) {
    if (impl_->read(extents)) return true;
    ++impl_->failures;
    return false;
}

ReaderStats IoUringReader::stats() const noexcept {
    return {impl_->reads.load(), impl_->bytes.load(), impl_->failures.load(),
            impl_->ring.setup_errno, impl_->ring.fd >= 0};
}
} // namespace hdlab
