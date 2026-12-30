// SPDX-License-Identifier: Apache-2.0
#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <span>
#include <vector>

// Model the 512-lane register / shared-memory sort used for both stages.
static void sort_indices(std::vector<int>& indices, int k) {
    std::array<int, 512> lanes;
    lanes.fill(INT_MAX);
    std::copy(indices.begin(), indices.end(), lanes.begin());
    for (int size = 2; size <= 512; size *= 2) {
        for (int stride = size / 2; stride; stride /= 2) {
            const auto prev = lanes;
            for (int t = 0; t < 512; ++t) {
                const bool take_min = ((t & size) == 0) == ((t & stride) == 0);
                const int a = prev[t], b = prev[t ^ stride];
                lanes[t] = take_min ? std::min(a, b) : std::max(a, b);
            }
        }
    }
    indices.assign(lanes.begin(), lanes.begin() + k);
    std::replace(indices.begin(), indices.end(), INT_MAX, -1);
}

static std::vector<int> select(std::span<const float> row, int k) {
    std::vector<int> indices;
    for (int i = 0; i < int(row.size()); ++i)
        if (std::isfinite(row[i])) indices.push_back(i);
    if (int(indices.size()) > k) {
        std::nth_element(indices.begin(), indices.begin() + k, indices.end(), [&](int i, int j) {
            return row[i] == row[j] ? i < j : row[i] > row[j];
        });
        indices.resize(k);
    }
    sort_indices(indices, k);
    return indices;
}

static void check_split(std::span<const float> logits, int ks, int ke, int k) {
    const int splits = std::min(16, 1 + (int(logits.size()) - 1) / 8192);
    const auto row = logits.subspan(ks, ke - ks);
    const int span = (ke - ks) / splits, extra = (ke - ks) % splits;
    std::vector<int> indices;
    std::vector<float> scores;
    for (int s = 0; s < splits; ++s) {
        const int begin = s * span + std::min(s, extra);
        const auto slice = row.subspan(begin, span + (s < extra));
        for (int i : select(slice, k)) {
            scores.push_back(i < 0 ? -INFINITY : slice[i]);
            indices.push_back(i < 0 ? -1 : begin + i);
        }
    }
    auto merged = select(scores, k);
    for (int& i : merged) if (i >= 0) i = indices[i];

    std::vector<int> expected;
    for (int i = 0; i < int(row.size()); ++i)
        if (std::isfinite(row[i])) expected.push_back(i);
    std::stable_sort(expected.begin(), expected.end(), [&](int i, int j) { return row[i] > row[j]; });
    if (int(expected.size()) > k) expected.resize(k);
    std::sort(expected.begin(), expected.end());
    expected.resize(k, -1);
    CHECK(merged == expected);
}

int main() {
    for (int n : {32768, 32769, 131075}) {
        std::vector<float> row(n);
        for (int i = 0; i < n; ++i) row[i] = i % 2 ? -0.f : 0.f;
        check_split(row, 7, n, 512);
        for (int i = 0; i < n; ++i)
            row[i] = i % 31 == 0 ? NAN : i % 19 == 0 ? INFINITY : float(i % 73 - 36);
        for (int k : {1, 127, 512}) check_split(row, 3, n - 2, k);
        std::fill(row.begin(), row.end(), -INFINITY);
        row[5] = 4.f;
        row[n - 3] = 7.f;
        check_split(row, 4, n, 512);
        check_split(row, 4, 8, 127);
        check_split(row, 4, 4, 1);
    }
    std::cout << "PASS DSV41 split Top-K host parity\n";
}
