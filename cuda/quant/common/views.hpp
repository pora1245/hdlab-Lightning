#pragma once
#include "hdlab/quant_ops.hpp"
#include "core/sm80_common.hpp"

namespace hdlab::quant {

inline bool valid_storage(StorageView s, uint64_t rows, uint64_t width) {
    uint64_t end;
    return rows && width && s.data && s.bytes && s.bytes - 1 <= UINTPTR_MAX - uintptr_t(s.data) &&
           s.stride_bytes >= width &&
           (!s.alignment || (power_of_two(s.alignment) &&
                             uintptr_t(s.data) % s.alignment == 0)) &&
           checked_mul(rows - 1, s.stride_bytes, end) && fits(end, width, s.bytes);
}
inline bool valid_rank(const WeightView& w) {
    return w.rows && w.columns && w.rank < w.rank_count &&
           w.shard <= Shard::Column && (w.shard != Shard::Local || w.rank_count == 1);
}

} // namespace hdlab::quant
