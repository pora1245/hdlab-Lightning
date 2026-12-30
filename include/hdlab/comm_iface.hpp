#pragma once

#include <cstdint>
#include <span>
#ifdef __CUDACC__
#include <cuda/atomic>
#endif

namespace hdlab {

enum class Topology : uint32_t { Tp1Local = 1, Tp2Selector = 2, Tp3BlockInt8 = 3, Tp4BlockInt8 = 4 };
enum class CommMode : uint32_t {
    Auto = 0, Direct = 1, Staged = 2, Push = 3, CeRing = 4, HostMailbox = 5
};
CommMode parse_comm_mode(const char*);

enum class Tp2Mode : uint32_t {
    Unset, Bf16DirectP2P, LosslessReduceScatterAllGather, CompressedInt8
};
enum class CollectivePrecision : uint8_t { Default, Bf16, BlockInt8, FullFloat };
struct Collective {
    uint64_t group_epoch{}, collective_seq{}, op_id{};
    uint32_t rows{}, columns{};
    bool prefill{};
    CollectivePrecision precision{CollectivePrecision::Default};
};
struct Tp1Local {
    static constexpr uint64_t workspace_bytes = 0;
    static constexpr bool run(const Collective&) { return true; }
};
struct Tp2Selector {
    Tp2Mode mode{Tp2Mode::Unset};
    constexpr bool supports(const Collective& op) const {
        switch (mode) {
        case Tp2Mode::Bf16DirectP2P:
        case Tp2Mode::CompressedInt8: return true;
        case Tp2Mode::LosslessReduceScatterAllGather: return op.prefill && op.rows >= 64;
        default: return false;
        }
    }
};
// Both ranks share the same map. Each intact expert has one logical rank bit set.
struct Ep2DispatchPlan {
    uint32_t rank{}, total_experts{}, local_experts{};
    std::span<const uint8_t> expert_owner_mask{};

    constexpr bool owns(uint32_t expert) const {
        return rank < 2 && expert < total_experts && expert < expert_owner_mask.size() &&
               expert_owner_mask[expert] == (1u << rank);
    }
    constexpr bool valid() const {
        if (rank >= 2 || !local_experts || local_experts >= total_experts ||
            expert_owner_mask.size() != total_experts) return false;
        uint32_t count = 0;
        for (auto mask : expert_owner_mask) {
            if (mask != 1 && mask != 2) return false;
            if (mask == (1u << rank)) ++count;
        }
        return count == local_experts;
    }
};
// Sum the rank-local weighted expert outputs in the original row order.
struct Ep2CombineOp {
    Ep2DispatchPlan dispatch{};
    Collective collective{};
};
struct Tp3BlockInt8 {
    static constexpr unsigned rank_count = 3;
    static constexpr unsigned block_elements = 64;
};
struct Tp4BlockInt8 {
    static constexpr unsigned block_elements = 64;
    static constexpr unsigned rank_count = 4;
};
struct DeviceSequence {
    uint64_t group_epoch{}, collective_seq{};
    // Ready and done use seq + 1, leaving zero for an unused bank.
    uint64_t ready[2]{}, done[2]{};
    uint32_t error{};

#ifdef __CUDACC__
    using Flag = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;
    // One leader per rank. Compare matching shape and order on all peers
    // before taking a ticket. A mismatch or timeout fences the whole group.
    __device__ bool acquire(const Collective& op, uint32_t& bank) {
        uint64_t seq = op.collective_seq;
        if (op.group_epoch != group_epoch || seq == UINT64_MAX ||
            !cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(collective_seq)
                 .compare_exchange_strong(seq, seq + 1)) {
            error = 1;
            return false;
        }
        bank = seq & 1;
        return true;
    }
    __device__ bool wait(uint64_t& flag, uint64_t value, uint32_t polls) {
        while (polls-- > 0) {
            const auto seen = Flag(flag).load(cuda::memory_order_acquire);
            if (seen == value) return true;
            if (seen > value) break;
        }
        error = 1;
        return false;
    }
    __device__ static void publish(uint64_t& flag, uint64_t seq) {
        __threadfence_system();
        Flag(flag).store(seq + 1, cuda::memory_order_release);
    }
#endif
};

class CommIface {
public:
    virtual ~CommIface() = default;
    virtual Topology topology() const noexcept = 0;
    virtual uint64_t workspace_bytes() const noexcept = 0;
    // Wait for every reader's done[bank] for seq-2 before writing the bank.
    // Publish ready, read all ranks in order (including self), then publish done.
    virtual bool enqueue(const Collective&, void* values, DeviceSequence* device,
                         void* stream) = 0;
    bool enqueue_sliced(const Collective& op, float* values, uint32_t slices,
                        DeviceSequence* device, void* primary_stream, void* aux_stream = nullptr) {
        return enqueue_slices(op, values, slices, device, primary_stream, aux_stream);
    }
protected:
    virtual bool enqueue_slices(const Collective& op, float* values, uint32_t slices,
                                DeviceSequence* device, void* primary, void*) {
        return slices == 1 && enqueue(op, values, device, primary);
    }
};

} // namespace hdlab
