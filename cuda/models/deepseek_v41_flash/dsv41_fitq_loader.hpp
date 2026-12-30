#pragma once
#include "quant/fitq10/fitq10_sm80.cuh"
#include "dsv41_expert_plan.hpp"
#include <functional>
#include <string>

namespace hdlab::dsv41 {
// The sink must copy both packed buffers before returning. This bounds host
// staging to one expert even for a full rank.
using ExpertSink = std::function<void(unsigned, const fitq10::ExpertDesc&)>;
void load_fitq(const std::string& directory, unsigned layer, std::span<const ExpertSlice> local,
               unsigned hidden, unsigned inter, const ExpertSink& sink, float clamp_limit = 10.0f,
               const std::string& shard_name = {});
void load_fitq(const std::string& directory, unsigned layer, unsigned rank,
               const ExpertSink& sink, float clamp_limit, const std::string& shard_name, unsigned tp);
// Keep the down projection fixed when comparing gate codecs.
enum class FitqPath { Gemv, StreamDown, StreamBoth };
uint64_t fitq_bytes(unsigned m);
bool fitq_moe(float* x, float* y, unsigned m, const fitq10::ExpertDesc* table, const Route* routes,
              fitq10::Code gate_code, Workspace ws, FitqPath path,
              unsigned local_experts, unsigned inter);
}
