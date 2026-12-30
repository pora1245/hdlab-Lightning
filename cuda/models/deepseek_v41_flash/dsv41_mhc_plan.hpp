// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>

namespace hdlab::dsv41 {
// The mix GEMM's K partition depends on the height of its launch. Preserve
// the two logical panel origins until CED narrows to decoder-only rows.
constexpr int mhc_panel_rows(int base, int rows, int chunk_rows, int crossing) {
    const int end = rows == chunk_rows && base < crossing ? crossing : rows;
    return std::min(512, end - base);
}

constexpr int mhc_tc_splits(int rows, int k, int sms, int limit) {
    const int tiles = (rows + 15) / 16;
    return std::min(limit, std::min(1 + (k - 1) / 128, (4 * sms + tiles - 1) / tiles));
}
} // namespace hdlab::dsv41
