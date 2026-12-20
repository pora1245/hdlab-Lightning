#pragma once

#include "hdlab/quant_ops.hpp"

namespace hdlab {

enum class TableMode : uint32_t { Ram, Hybrid, NvmeCache, PageCache };
enum class PinKind : uint32_t { PinnedTmpfs, PinnedMlock, PinnedHuge, EvictableCache };

struct TablePrefetchHint {
    uint32_t stage_id{}, overlap_start_layer{};
    uint32_t ready_step_op_index{}; // Wait for this stage before executing this op.
    bool prefer_hugepage{}, mlock_resident{};
};
struct TablePart {
    uint64_t offset{}, length{}, row_stride{}, row_bytes{}, alignment{};
    Dtype dtype{};
    PinKind backing{};
};
struct TableDescriptor {
    uint8_t digest[32]{};
    uint64_t table_id{}, fd_lease{}, first_row{}, row_count{}, cache_bytes{}, deadline_ns{};
    uint32_t layer{}, use_order{}, shard{}, width{}, scale_group{};
    QuantFormatId format{};
    TableMode mode{};
    std::span<const TablePart> parts{};
    DispatchStatus (*decode)(const TableDescriptor&, std::span<const StorageView>,
                             MatrixView, Workspace){};
    std::span<const TablePrefetchHint> prefetch_hints{};
};

class HostTableDescriptor {
public:
    virtual ~HostTableDescriptor() = default;
    virtual const TableDescriptor& descriptor() const noexcept = 0;
    virtual DispatchStatus lookup(std::span<const uint64_t> rows, uint64_t generation,
                                  MatrixView output, Workspace scratch) = 0;
};

} // namespace hdlab
