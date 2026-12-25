#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace hdlab {

struct ReadExtent {
    uint64_t offset{};
    std::span<std::byte> destination{};
};

struct ReaderStats {
    uint64_t reads{}, bytes{}, failures{};
    int setup_errno{};
    bool using_ring{};
    int last_errno{};
};

// Single I/O-thread owner. The input fd is borrowed only during construction.
// All requests, including the fallback, use an independent O_DIRECT handle.
class IoUringReader {
public:
    explicit IoUringReader(int fd, uint32_t alignment = 4096, uint32_t window = 1 << 20);
    ~IoUringReader();
    IoUringReader(const IoUringReader&) = delete;
    IoUringReader& operator=(const IoUringReader&) = delete;

    // Reorders extents by file offset. On error none of the destinations
    // may be published, even if some reads in the batch were successful.
    bool read(std::span<ReadExtent> extents);
    ReaderStats stats() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hdlab
