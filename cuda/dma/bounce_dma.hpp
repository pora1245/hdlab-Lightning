#pragma once

#include "hdlab_backend_abi.h"
#include <cstddef>
#include <memory>
#include <span>

namespace hdlab {

enum class DmaDirection : uint32_t { D2H, H2D };
enum class DmaPriority : uint32_t { Decode, Bulk };
enum class DmaStatus : uint32_t {
    Ok, Invalid, Unsupported, Capacity, Busy, Stale, Canceled, Integrity, Device = 10
};

struct DmaSegment {
    const void* src{};
    void* dst{};
    uint64_t bytes{};
    uint32_t crc32{};
    bool verify{};
};

struct DmaBatch {
    uint64_t generation{}, slot_generation{}, namespace_epoch{};
    uint64_t bundle_id{}, bundle_generation{};
    DmaDirection direction{};
    DmaPriority priority{DmaPriority::Bulk};
    std::span<const DmaSegment> segments{};
    bool staged{}; // Use the caller's arena slice for scatter/gather.
    void* last_write{};    // Optional CUDA event, already recorded by compute.
    void* restore_ready{}; // Optional CUDA event, owned by the caller.
};

struct DmaConfig {
    int device_id{};
    uint32_t rank{}, queue_depth{}, max_segments{};
    uint64_t generation{}, staging_bytes{};
    std::span<std::byte> device_stage{}; // Optional, at least staging_bytes.
    void* context{};
    bool (*bind_thread)(int device_id, void* context) noexcept{};
    // Optional telemetry on the I/O thread, after issue and before retirement.
    void (*submitted)(void* context, TransferIdC, unsigned bank) noexcept{};
};

struct DmaStats {
    uint64_t segments{}, runs{}, payload_copies{}, bytes{}, slices{};
};

uint32_t dma_crc32(std::span<const std::byte> data) noexcept;

class BounceDma {
public:
    // Construct before seal. Initialization fails if pinning or binding fails.
    explicit BounceDma(DmaConfig);
    ~BounceDma();
    BounceDma(const BounceDma&) = delete;
    BounceDma& operator=(const BounceDma&) = delete;

    // Descriptors are copied. The immutable sources, exclusive destinations
    // and event leases last until a matching terminal poll, even on cancel.
    DmaStatus enqueue(const DmaBatch&, TransferIdC&);
    DmaStatus cancel(const TransferIdC&);
    // State 0 is pending. States 1/2/3 consume success/cancel/failure once.
    // Optional CRC output is in original segment order on success.
    DmaStatus poll(const TransferIdC&, CompletionC&, std::span<uint32_t> crc = {},
                   DmaStats* stats = nullptr);
    void shutdown(); // Stop admission and drain. Final results remain pollable.
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hdlab
