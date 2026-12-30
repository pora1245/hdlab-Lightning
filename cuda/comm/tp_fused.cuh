// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include "comm/collective_sm80.cuh"
#include "comm/fused_rows.cuh"
#include "comm/q8_transport.cuh"
#include "epilogue/q8_moe.cuh"
#include "epilogue/output_columns.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace hdlab::comm {
enum class TpFusedMode { ArHcPostOnly, ArHcPostPreNormA8 };

// plan() sizes a two-bank decode ring and fixed-address CE slots for every
// row including odd tails. Initialize q8 once per rank before capture.
// The reference and BF16 paths retain four banks of [tp_size,capacity]
// ready words and [tp_size,capacity,width] FP32 payloads. Zero all ready words
// and the rank-local abort words before first use. All ranks enqueue
// the same sequence of consecutive epochs (starting at zero) on one ordered
// stream per rank. A rank cannot finish epoch e until every peer has started e,
// so even the fastest producer cannot lap a consumer by four epochs.
struct TpFusedRing {
    unsigned tp_size{}, capacity{}, width{};
    float* inbox[Q8Transport::max_peers]{};
    uint64_t* ready[Q8Transport::max_peers]{};
    uint32_t* abort{}; // host reference and rank-zero status
    uint32_t* local_abort[Q8Transport::max_peers]{};
    static constexpr unsigned stripes = 32;
    float* moments[Q8Transport::max_peers]{};
    unsigned* completed[Q8Transport::max_peers]{};

    Q8Transport q8{};

    static TpFusedRing plan(unsigned peers, unsigned rows, unsigned hidden) {
        TpFusedRing ring{peers, std::min(rows, Q8Transport::ce_rows), hidden};
        ring.q8.capacity = rows;
        return ring;
    }
    bool valid() const {
        if (tp_size < 2 || tp_size > Q8Transport::max_peers || !capacity || capacity > INT32_MAX ||
            !width || width > INT32_MAX / 4 || !abort) return false;
        for (unsigned r = 0; r < tp_size; ++r)
            if (!inbox[r] || !ready[r]) return false;
        return true;
    }
    constexpr size_t flags_per_rank() const { return 4ull * tp_size * capacity * stripes; }
    constexpr size_t floats_per_rank() const { return flags_per_rank() / stripes * width; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr size_t index(uint64_t epoch, unsigned src, unsigned row) const {
        return (comm::fused::ring_slot(epoch) * tp_size + src) * capacity + row;
    }
};

// Row-major FP32. comb is [M,output stream,input stream]. h_in and h_out
// are [M,4,D] and may alias. post and next_pre are [M,4]. next_norm is [D].
// The full mode writes normalized x[M,D]. Supply both optional A8 buffers
// or neither. Scales are [M,ceil(D/128)], peak/127 (one for all-zero blocks).
struct TpFusedArgs {
    TpFusedMode mode{};
    unsigned rows{};
    const float *h_in{}, *comb{}, *post{};
    float* h_out{};
    const float *next_pre{}, *next_norm{};
    float* x{};
    int8_t* xq{};
    float* scales{};
    const uint32_t* signs{};
    unsigned rotation{};
    // Optional second contiguous signed basis in the same preallocated slab.
    const uint32_t* second_signs{};
    unsigned second_rotation{};
    float* weighted_sum{};
    float* moments{};
    unsigned* completed{};

    // Native mHC buffers use BF16, input-major comb, and a second inverse
    // RMS for the next layer's mix. Supply these together instead of FP32 IO.
    void *residual{}, *activation{};
    const void *norm{};
    float *inv_rms{};
    const uint64_t *d_epoch_base{nullptr};
    uint64_t epoch_offset{0};
    comm::RowWire wire{comm::RowWire::Float};
    epilogue::MoeSlots slots{};
    unsigned owned_begin{}, owned_end{};
    bool gather{}; // only [owned_begin, owned_end) is valid on this peer
    bool ce_prepacked{}; // caller must pass the last copy event to tp_fused_launch
    bool ce_row_a8{}; // RHT up to 128, one signed INT8 scale per row
    const void* addend{}; // BF16 attention output or shared expert
    // Optional integer A8 sums, one per block per basis. The Q8 transport
    // has block-aligned stripes. Other transports retain exact BF16 packing.
    int* block_sums{};
    const float* slot_weights{}; // decode BF16 Down slots before weighting
    bool raw_decode{};

#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t epoch(uint64_t eager) const {
        return d_epoch_base ? *d_epoch_base + epoch_offset : eager;
    }

    bool valid(const TpFusedRing& ring, unsigned rank, uint64_t epoch) const {
        if (!ring.valid() || rank >= ring.tp_size || epoch == UINT64_MAX ||
            !rows || rows > (wire == RowWire::Q8 && ring.q8.capacity ? ring.q8.capacity : ring.capacity) || !comb || !post) return false;
        if (ce_row_a8 && (wire != RowWire::Q8 || rows < Q8Transport::ce_rows ||
            !ring.q8.capacity || !weighted_sum || second_rotation || block_sums)) return false;
        if (second_rotation && (!weighted_sum || second_rotation > 128 ||
            (second_rotation & (second_rotation-1)))) return false;
        if (weighted_sum && (!xq || !scales || !rotation || rotation > 128 ||
            (rotation & (rotation-1)) || ring.width % 128 || !activation)) return false;
        if (residual && mode == TpFusedMode::ArHcPostOnly)
            return wire == RowWire::Q8 && ring.q8.capacity && !activation && !xq;
        if (residual || activation || norm || inv_rms)
            return mode == TpFusedMode::ArHcPostPreNormA8 && residual && activation && norm &&
                   inv_rms && next_pre && bool(xq) == bool(scales);
        if (!h_in || !h_out) return false;
        return mode == TpFusedMode::ArHcPostOnly ||
               (mode == TpFusedMode::ArHcPostPreNormA8 && next_pre && next_norm && x &&
                bool(xq) == bool(scales));
    }
};

// One generation per output panel. Re-recording the event is safe after
// each stream wait has captured the preceding record. The last submission
// records done. The consumer joins it immediately before publishing ready.
struct Q8Columns {
    const TpFusedRing& ring;
    unsigned rank;
    cudaStream_t compute, copy;
    cudaEvent_t packed, done;
    const float* partial;
    TpFusedArgs args;
    cudaEvent_t addend_ready{};
    unsigned next{}, submitted{};
    const float* slot_weights{};
    bool encoded{};
    unsigned* wire_data() const {
        const auto& q=ring.q8;
        const auto pitch=Q8Transport::bytes(size_t(q.capacity)*ring.width)/sizeof(unsigned);
        return q.scratch[rank]+2*q.ring_words(ring.width,ring.tp_size)+rank*pitch;
    }
    cudaError_t submit(unsigned first, unsigned end);
    epilogue::OutputColumns output(unsigned parts = epilogue::OutputColumns::slices) {
        return {this, [](void* ctx, unsigned first, unsigned end) {
            return static_cast<Q8Columns*>(ctx)->submit(first,end) == cudaSuccess;
        }, epilogue::OutputColumns::fit(ring.width, parts)};
    }
};

// Submission only. Check abort after draining all peers before committing
// any outputs. Timeout, overwritten epochs and nonfinite arithmetic fence
// the entire group until reinitialization.
cudaError_t tp_fused_launch(TpFusedRing, unsigned rank, uint64_t epoch, const float* partial,
                            TpFusedArgs, cudaStream_t, unsigned polls = 1u << 22,
                            cudaEvent_t ready = nullptr, cudaEvent_t join = nullptr, bool vector_ring = true,
                            cudaEvent_t ce_done = nullptr);

inline bool tp_fused_abort(TpFusedRing ring) {
    comm::fused::release(*ring.abort, 1u);
    return false;
}

// Split publication and consumption so host tests can also simulate a missing
// peer. Each source publishes one row to every destination, including itself.
inline bool tp_fused_host_push(TpFusedRing ring, unsigned rank, uint64_t epoch,
                               std::span<const float> partial, unsigned rows) {
    if (!ring.valid() || rank >= ring.tp_size || epoch == UINT64_MAX ||
        partial.size() < size_t(rows) * ring.width ||
        !rows || rows > ring.capacity || std::atomic_ref(*ring.abort).load(std::memory_order_acquire))
        return false;
    for (unsigned r = 0; r < rows; ++r) {
        const size_t i = ring.index(epoch, rank, r);
        const float* src = partial.data() + size_t(r) * ring.width;
        for (unsigned d = 0; d < ring.width; ++d)
            if (!std::isfinite(src[d])) return tp_fused_abort(ring);
        for (unsigned peer = 0; peer < ring.tp_size; ++peer) {
            std::atomic_ref flag(ring.ready[peer][i]);
            if (flag.load(std::memory_order_relaxed) >= epoch + 1) return tp_fused_abort(ring);
            std::copy_n(src, ring.width, ring.inbox[peer] + i * ring.width);
            flag.store(epoch + 1, std::memory_order_release);
        }
    }
    return true;
}

inline bool tp_fused_host_ref(TpFusedRing ring, unsigned rank, uint64_t epoch,
                              const TpFusedArgs& a, unsigned polls = 1) {
    epoch = a.epoch(epoch);
    if (a.residual || !a.valid(ring, rank, epoch)) return false;
    const unsigned width = ring.width;
    const bool norm = a.mode == TpFusedMode::ArHcPostPreNormA8;
    std::atomic_ref abort(*ring.abort);
    std::vector<float> output(4 * width), mix(width);
    for (unsigned r = 0; r < a.rows; ++r) {
        const float* sources[Q8Transport::max_peers]{};
        for (unsigned p = 0; p < ring.tp_size; ++p) {
            const size_t i = ring.index(epoch, p, r);
            std::atomic_ref flag(ring.ready[rank][i]);
            unsigned left = polls;
            for (;;) {
                if (abort.load(std::memory_order_acquire)) return false;
                if (!left) return tp_fused_abort(ring);
                --left;
                auto seen = flag.load(std::memory_order_acquire);
                if (seen == epoch + 1) break;
                if (seen > epoch + 1) return tp_fused_abort(ring);
            }
            sources[p] = ring.inbox[rank] + i * width;
        }
        const size_t base = size_t(r) * width;
        std::array<float, 256> sums{};
        for (unsigned d = 0; d < width; ++d) {
            float ar = 0, x = 0;
            for (unsigned p = 0; p < ring.tp_size; ++p) ar += sources[p][d];
            for (unsigned s = 0; s < 4; ++s) {
                float z = 0;
                for (unsigned k = 0; k < 4; ++k)
                    z = std::fma(a.comb[16ull*r + 4*s + k], a.h_in[4*base + k*width + d], z);
                z = std::fma(a.post[4ull*r + s], ar, z);
                if (!std::isfinite(z)) return tp_fused_abort(ring);
                output[s*width + d] = z;
                if (norm) x = std::fma(a.next_pre[4ull*r + s], z, x);
            }
            mix[d] = x;
            sums[d % 256] = std::fma(x, x, sums[d % 256]);
        }
        if (norm) {
            // Mirror the CTA reduction tree, including the per-thread FMA order.
            for (unsigned n = 128; n; n >>= 1)
                for (unsigned j = 0; j < n; ++j) sums[j] += sums[j+n];
            if (!std::isfinite(sums[0])) return tp_fused_abort(ring);
            const float inv = 1.f / std::sqrt(sums[0] / width + 1e-20f);
            for (unsigned d = 0; d < width; ++d) {
                mix[d] = mix[d] * inv * a.next_norm[d];
                if (!std::isfinite(mix[d])) return tp_fused_abort(ring);
            }
            std::copy(mix.begin(), mix.end(), a.x + base);
            if (a.xq) {
                for (unsigned j = 0; j < width; j += 128) {
                    unsigned end = std::min(width, j + 128);
                    float peak = 0;
                    for (unsigned d = j; d < end; ++d) peak = std::max(peak, std::abs(mix[d]));
                    a.scales[size_t(r) * ((width+127)/128) + j/128] = peak ? peak / 127.f : 1.f;
                    for (unsigned d = j; d < end; ++d)
                        a.xq[base+d] = peak ? int8_t(std::nearbyint((mix[d]/peak)*127.f)) : 0;
                }
            }
        }
        std::copy(output.begin(), output.end(), a.h_out + 4*base);
    }
    return true;
}
} // namespace hdlab::comm
