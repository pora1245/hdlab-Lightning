// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace hdlab::comm {
// A packet contains sixteen four-element INT8 vectors and one FP32 scale.
// Keep CE addresses fixed across graph replays. The ordered stream owns the
// local source slot. Peers acknowledge reads before another DMA can start.
struct Q8Transport {
    static constexpr unsigned block = 64, tile = 16 * block;
    static constexpr unsigned ce_rows = 64;
    static constexpr unsigned max_peers = 8;
    struct alignas(128) Control {
        uint64_t generation, ready[max_peers], retired[max_peers];
        unsigned arrived, next_tile;
    };
    unsigned capacity{};
    Control* control[max_peers]{};
    uint32_t* scratch[max_peers]{};
    static constexpr size_t bytes(size_t elements) { return elements + elements / block * sizeof(float); }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr unsigned tiles(unsigned width) { return (width + tile - 1) / tile; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr unsigned stage_blocks(unsigned peers) {
        return peers == 2 ? tile / block : (tile / block + peers - 1) / peers;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr size_t tile_words(unsigned peers) {
        // Single-neighbour exchange degenerates to one full duplex hop.
        return stage_blocks(peers) * (peers == 2 ? 1 : 2 * (peers - 1)) * (block / 2);
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr size_t ring_words(unsigned width, unsigned peers) const {
        return size_t(capacity < ce_rows ? capacity : ce_rows - 1) * tiles(width) * tile_words(peers);
    }
    constexpr size_t words(unsigned width, unsigned peers) const {
        const auto pitch = bytes(size_t(capacity) * width) / sizeof(uint32_t);
        return 2 * ring_words(width, peers) + (capacity >= ce_rows ? peers * pitch : 0);
    }
    constexpr size_t storage_bytes(unsigned width, unsigned peers) const {
        return capacity ? sizeof(Control) + words(width, peers) * sizeof(uint32_t) : 0;
    }
    template<class Memory>
    cudaError_t initialize(unsigned rank, unsigned width, unsigned peers, Memory& mem, cudaStream_t st) {
        if (!capacity) return cudaSuccess;
        if (peers < 2 || peers > max_peers || rank >= peers || !width || width % block) return cudaErrorInvalidValue;
        control[rank] = mem.template get<Control>(1);
        scratch[rank] = mem.template get<uint32_t>(words(width, peers));
        auto rc = cudaMemsetAsync(control[rank], 0, sizeof(Control), st);
        if (rc != cudaSuccess) return rc;
        return cudaMemsetAsync(scratch[rank], 0, 2 * ring_words(width, peers) * sizeof(uint32_t), st);
    }
};
} // namespace hdlab::comm
