#pragma once
#include "dsv41_config.hpp"
#include "quant/fitq20/fitq20_moe.cuh"
#include <map>

namespace hdlab::dsv41 {
// Keep the mappings alive for lazy verification and host-resident tables.
struct Fitq20Checkpoint {
    Config config;
    fitq20::Container container;
    bool has_mtp{};
    std::vector<bool> stacked;
};

struct Fitq20RankBytes {
    // expert_bytes is included in device_bytes. repack_bytes is transient.
    // host_bytes counts mapped table payloads, before any BF16 conversion.
    uint64_t device_bytes{}, expert_bytes{}, host_bytes{}, repack_bytes{};
    size_t local_experts{}, matrices{};
    unsigned inter_width{};
};

Fitq20Checkpoint inspect_fitq20_checkpoint(const std::string& dir, bool dspark = false);
bool fitq20_attention_slice_supported(const Fitq20Checkpoint&, Vocab heads);
Fitq20RankBytes plan_fitq20_rank_bytes(const Fitq20Checkpoint&, const ExpertPartitionPlan&, int rank,
                                     bool host_embed = false, bool dspark = false,
                                     const PartitionPlan* partitions = nullptr);
std::vector<uint16_t> load_fitq20_embedding(const Config&);
std::vector<uint16_t> decode_fitq20_bf16(const fitq20::Container&, const std::string& name);

struct Fitq20RankWeights {
    Fitq20RankBytes bytes;
    std::map<std::string, fitq20::Fitq20Weight, std::less<>> linear;
    // Exact tensors and decoded compressor weights use the tensor name. Int8Row uses .u8 and .scale.
    std::map<std::string, void*, std::less<>> raw;
    std::vector<std::vector<fitq20::Fitq20ExpertSlot>> experts;
    std::vector<fitq20::Fitq20ExpertSlot> shared;
    std::vector<Vocab> shared_ranges;
    std::vector<uint8_t> stream_decode;
    std::vector<fitq20::RouteFamily> families;
    fitq20::M1Residency m1{};
    Vocab head{}, embed{};
};
struct Memory;
Fitq20RankWeights stage_fitq20_rank(Memory&, const Fitq20Checkpoint&, const ExpertPartitionPlan&, int rank,
                                    bool host_embed = false, bool dspark = false,
                                     const PartitionPlan* partitions = nullptr);
} // namespace hdlab::dsv41
