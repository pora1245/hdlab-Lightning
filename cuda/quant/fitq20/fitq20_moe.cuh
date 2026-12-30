// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_linear.cuh"
#include <algorithm>
#include <cmath>
#include <span>

namespace hdlab::fitq20 {

// FP32 reference before the BF16 activation boundary. The negative gate
// tail remains intact. A zero limit leaves both inputs unclipped.
inline float clamped_swiglu_ref(float gate, float up, float limit) {
    if (limit > 0.f) {
        gate = std::min(gate, limit);
        up = std::clamp(up, -limit, limit);
    }
    return (gate / (1.f + std::exp(-gate))) * up;
}

struct Fitq20ExpertSlot {
    Fitq20Weight gate, up, down;
    // Optional logical subrange inside the physical RHT blocks. Zero
    // width selects the entire intermediate dimension.
    uint32_t active_start{}, active_width{};
};

HDLAB_HD constexpr int local_route(int global, const int* map, uint32_t count) {
    const int local = global < 0 ? -1 : map[global];
    return uint32_t(local) < count ? local : -1;
}

HDLAB_HD constexpr bool active_column(const Fitq20ExpertSlot& e, uint32_t col) {
    return col < e.gate.rows && (!e.active_width || col - e.active_start < e.active_width);
}

// Gate/up share an input basis. Down bases and enclosing rotation blocks
// can differ across experts. FP32 projections share storage across phases.
inline uint64_t moe_device_workspace_bytes(uint32_t m, uint32_t h, uint32_t d, uint32_t k) {
    const uint64_t slots = uint64_t(m) * k;
    if (!slots || slots > 65535 || !h || !d || h % 16 || d % 16 ||
        slots * std::max(h, d) > UINT32_MAX) return 0;
    auto align = [](uint64_t n) { return (n + 255) & ~255ull; };
    return align(4 * slots * std::max<uint64_t>(2ull * d, h)) + align(4 * slots * d)
         + std::max(rht_workspace_bytes(m, h, 16), rht_workspace_bytes(slots, d, 16));
}

// A layer is eligible only when every possible device-selected route
// satisfies the packed layout and rotation contract. Resolve before sealing.
inline bool supports_stream_decode(std::span<const Fitq20ExpertSlot> experts) {
    auto local = [](const Fitq20Weight& w) {
        return w.valid() && w.layout == 1 && w.rows % 128 == 0 && w.cols % 128 == 0 &&
               w.rot_out <= 128 && w.a8_block_size == 128;
    };
    return !experts.empty() && std::all_of(experts.begin(), experts.end(), [&](const auto& e) {
        return local(e.gate) && local(e.up) && local(e.down) && e.down.rot_in <= 128 &&
               e.gate.code == e.up.code && e.gate.rows == e.up.rows && e.gate.cols == e.up.cols &&
               e.down.cols == e.gate.rows && e.down.rows == e.gate.cols;
    });
}

// Classify every selectable local slot before sealing. Gate and Down can
// use different families on the same layer. Unknown callers stay generic.
struct RouteFamily {
    bool gate{}, down{};
};
inline RouteFamily route_family(std::span<const Fitq20ExpertSlot> experts) {
    RouteFamily low{!experts.empty(), !experts.empty()};
    for (const auto& e : experts) {
        low.gate &= e.gate.code < Code::fq4 && e.up.code < Code::fq4;
        low.down &= e.down.code < Code::fq4;
    }
    return low;
}

#ifdef __CUDACC__
DispatchStatus moe_routed_forward_device(MatrixView x, MatrixView y, const int* topk_ids,
    const int* expert_map, const float* topk_weights, const Fitq20ExpertSlot* d_experts,
    uint32_t m, uint32_t top_k, uint32_t hidden, uint32_t max_inter_width, uint32_t local_experts,
    float clamp_limit, const uint32_t* sign_in_gu, uint32_t rot_in_gu,
    const uint32_t* sign_in_down, uint32_t rot_in_down, uint32_t b_a8,
    Workspace scratch, cudaStream_t stream, unsigned decode_sms = 0, RouteFamily low = {},
    // On success, a non-null result borrows scratch until the next stream consumer.
    const void** bf16_slots = nullptr);
#endif

// The scratch arena is reused between expert groups. Each group has at
// most one route per token. Only the final weighted partials span groups.
inline uint64_t moe_routed_workspace_bytes(uint32_t rows, uint32_t hidden, uint32_t inter_width,
                                           uint32_t top_k) {
    if (!rows || !hidden || !inter_width || !top_k || uint64_t(rows) * top_k > UINT32_MAX ||
        uint64_t(rows) * std::max(hidden, inter_width) > UINT32_MAX ||
        uint64_t(rows) * top_k * hidden > UINT32_MAX) return 0;
    const auto align = [](uint64_t n) { return (n + 255) & ~uint64_t(255); };
    const auto wide = std::max(hidden, inter_width);
    return align(4ull * rows * top_k * hidden) + align(2ull * rows * hidden)
         + 2 * align(2ull * rows * inter_width) + align(4ull * rows * wide)
         + rht_workspace_bytes(rows, wide, 16);
}

// Host descriptors and token-major host routes (UINT32_MAX = nonlocal).
// All matrix storage and weight payloads are on device. inter_width is
// the maximum local width, allowing unequal column shards in one call.
DispatchStatus moe_routed_forward(MatrixView x, MatrixView y, std::span<const Fitq20ExpertSlot> local_experts,
                                  std::span<const Route> routes, uint32_t top_k, uint32_t inter_width,
                                  float clamp_limit, Workspace scratch, unsigned sms = 0, bool shared_decode = false);
} // namespace hdlab::fitq20
