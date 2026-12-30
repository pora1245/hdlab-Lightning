// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>

namespace hdlab::comm::rows {
// The same tile-major wire format is used by sliced and single launches.
// Each 128-column tile contains all rows, then its block scales. The
// traditional single panel remains valid for widths with a 64-col tail.
struct CeIndex { size_t data, scale; };
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr CeIndex ce_index(unsigned rows, unsigned width, unsigned row, unsigned d) {
    const unsigned tile = width % 128 ? width : 128;
    const unsigned first = width % 128 ? 0 : d & ~127u;
    const size_t offset = size_t(first) * rows;
    const size_t base = offset/4 + offset/64;
    const size_t local = size_t(row)*tile + d-first;
    return {base + local/4, base + size_t(rows)*tile/4 + local/64};
}

} // namespace hdlab::comm::rows
