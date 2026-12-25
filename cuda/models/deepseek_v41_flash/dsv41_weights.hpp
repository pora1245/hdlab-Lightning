#pragma once
#include "dsv41_config.hpp"
#include "dsv41_fitq_loader.hpp"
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
    Memory() = default;
    Memory(const Memory &) = delete;
    ~Memory() {
        for (auto p : allocations)
            cudaFree(p);
    }
    template <class T> T *get(size_t n, const void *src = nullptr) {
        T *ptr{};
        check(cudaMalloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        if (src)
            check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
};
struct MX {
    uint8_t *w{}, *s{};
};
struct Mix {
    float *fn, *scale, *base;
    BFloat *norm;
};
struct Layer {
    Mix attn, ffn;
    MX qa, qb, kv, oa, ob, gate, up, down, w13, w2;
    BFloat *qn, *kvn, *router;
    float *bias, *vl, *sink;
    CompressionWeights compressor{};
    QueryWeights indexer{};
    EngramWeights engram{};
    fitq10::ExpertDesc *experts{};
    fitq10::Code code{};
};
struct Weights {
    BFloat *embed, *head, *norm;
    Layer layers[40]{};
    Layer mtp[3]{};
    MX main_proj{};
    BFloat *main_norm{}, *draft_norm{}, *markov_embed{}, *markov_head{};
    float *confidence{};
    int *expert_map{};
    void load(Memory &, const Config &, int, const PartitionPlan &, const float *, bool host_embed);
};
} // namespace hdlab::dsv41
