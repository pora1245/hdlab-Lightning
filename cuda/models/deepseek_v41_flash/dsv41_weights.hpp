#pragma once
#include "dsv41_config.hpp"
#include "hdlab/quant_ops.hpp"
#if HDLAB_ENABLE_QUANT_FITQ10
#include "dsv41_fitq_loader.hpp"
#endif
#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20.hpp"
#endif
#include <memory>
#include "dsv41_ops.hpp"
#include "dsv41_engram.hpp"
#include <stdexcept>
namespace hdlab::dsv41 {
inline void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Memory {
    std::vector<void *> allocations;
    size_t allocated{}, limit{};
    Memory() = default;
    Memory(const Memory &) = delete;
    ~Memory() {
        for (auto p : allocations)
            cudaFree(p);
    }
    template <class T> T *get(size_t n, const void *src = nullptr) {
        T *ptr{};
        if (limit && n > (limit - allocated) / sizeof(T))
            throw std::runtime_error("DSV41 rank allocation exceeds admitted arena");
        check(cudaMalloc(&ptr, n * sizeof(T)));
        allocated += n * sizeof(T);
        allocations.push_back(ptr);
        if (src)
            check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
};
struct MX {
    uint8_t *w{}, *s{};
    const fitq20::Fitq20Weight *fq{};
};
struct Mix {
    float *fn, *scale, *base;
    BFloat *norm;
    BFloat *fn_bf16{};
};
struct Layer {
    Mix attn, ffn;
    MX oa_groups[8]{};
    MX qa, qb, kv, oa, ob, gate, up, down, w13, w2;
    BFloat *qn, *kvn, *router;
    float *bias, *vl, *sink;
    CompressionWeights compressor{};
    QueryWeights indexer{};
    EngramWeights engram{};
#if HDLAB_ENABLE_QUANT_FITQ10
    fitq10::ExpertDesc *experts{};
    fitq10::Code code{};
#endif
};
struct Weights {
    CheckpointFormat format{};
    ExpertPartitionPlan expert_plan;
    int local_experts{}, inter_width{};
    int *routed_map{};
#if HDLAB_DSV41_QUANT_FITQ20
    std::shared_ptr<Fitq20Checkpoint> fitq20_checkpoint;
    Fitq20RankWeights fitq20_rank;
    fitq20::Fitq20Weight head_view{};
    const fitq20::Fitq20Weight *fq_head{}, *local_head{};
    // A borrowed view. Storage belongs to fitq20_rank for the whole engine lifetime.
    const fitq20::Fitq20Weight *target_lm_head() const noexcept { return local_head; }
#endif
    const uint8_t *embed_codes{};
    const uint16_t *embed_scale{};
    float clamp_limit{};
    BFloat *embed{}, *head{}, *norm{};
    std::vector<Layer> layers;
    Layer mtp[3]{};
    MX main_proj{};
    BFloat *main_norm{}, *draft_norm{}, *markov_embed{}, *markov_head{};
    float *confidence{};
    int *expert_map{};
    void load(Memory &, const Config &, int, const PartitionPlan &, const float *, bool host_embed);
    void load(Memory &, const Config &, int, const PartitionPlan &, const ExpertPartitionPlan &,
              const float *, bool host_embed);
};
} // namespace hdlab::dsv41

extern "C" size_t sm80_mxfp4_moe_small_m_ep_n_workspace_bytes(int m, int local_experts, int inter);
extern "C" int sm80_mxfp4_moe_small_m_ep_n(const void* x, const void* w13, const void* s13, const void* w2,
    const void* s2, const int32_t* topk_ids, const int32_t* expert_map, const float* topk_weights,
    const void* shared_out, void* out, void* workspace, size_t workspace_bytes,
    int m, int local_experts, int inter, cudaStream_t stream);
