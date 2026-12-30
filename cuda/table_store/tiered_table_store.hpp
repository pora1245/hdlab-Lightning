#pragma once

#include "hdlab/table_store_iface.hpp"
#include "io_uring_reader.hpp"

namespace hdlab {

class LookupPool;
struct TableStoreOptions {
    // Pass the resolved descriptor for an opaque fd_lease. By default
    // fd_lease itself is a borrowed Linux descriptor.
    int fd{-1};
    uint32_t max_rows{256}, io_alignment{4096}, io_window{1 << 20};
    bool (*bind_io_thread)(void*) noexcept{};
    void* context{};
    bool lock_row_cache{true};
    // Borrowed for the store lifetime. Only synchronous demand uses this
    // pool. Its owner must serialize demand across stores sharing it.
    LookupPool* lookup_pool{};
};

struct TableBacking {
    uint64_t device{}, inode{}, offset{}, length{};
    PinKind kind{};
};

struct TableResidency {
    uint64_t pinned_tables{}, cache_tables{};
    uint64_t row_cache_bytes{}, index_bytes{}, gather_bytes{};
    uint64_t resident_table_bytes() const { return pinned_tables + cache_tables; }
};

struct TableStats {
    ReaderStats io{};
    uint64_t hits{}, misses{}, duplicates{}, evictions{}, prefetch_hits{};
    uint64_t stale{}, residency_misses{}, major_faults{};
};

// Bind one verified immutable file and one descriptor before seal. Each
// instance has a private row index, so digest, codec and shard are implicit
// in every key. The caller keeps the file immutable for the store lifetime.
class TieredTableStore final : public HostTableDescriptor {
public:
    explicit TieredTableStore(const TableDescriptor&, TableStoreOptions = {});
    ~TieredTableStore() override;
    TieredTableStore(const TieredTableStore&) = delete;
    TieredTableStore& operator=(const TieredTableStore&) = delete;

    const TableDescriptor& descriptor() const noexcept override;
    // The callback receives one packed host StorageView per part in request
    // order. It must finish host reads on return or use scratch.stream.
    DispatchStatus lookup(std::span<const uint64_t> rows, uint64_t generation,
                          MatrixView output, Workspace scratch) override;
    // Submit next-step and cross-chunk IDs without waiting for I/O. A newer
    // generation invalidates queued work and suppresses stale delivery.
    DispatchStatus prefetch(std::span<const uint64_t> rows, uint64_t generation);
    void drain();
    TableResidency residency() const noexcept;
    // File ranges for cross-store admission. RowCache is private and locked by default.
    std::span<const TableBacking> backings() const noexcept;
    TableStats stats() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace hdlab
