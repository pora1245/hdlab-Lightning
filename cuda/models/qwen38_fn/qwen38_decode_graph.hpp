#pragma once
#include "qwen38_sm80.cuh"
#include "core/decode_graph_policy.hpp"
#include <array>
#include <cstdlib>
#include <cstring>

namespace hdlab::qwen38 {
inline constexpr unsigned decode_buckets[] = {1,2,4,8,16,24,32};
inline bool long_ctx_multi_graph() {
    const char* value = std::getenv("HDLAB_LONG_CTX_MULTI_GRAPH");
    return !value || std::strcmp(value,"0") != 0;
}

// The 16-stripe selector covers 256 groups per stripe. Limit replay to
// contiguous, entirely sparse runs so eager and graph attention agree.
inline constexpr unsigned prefill_graph_groups = 16*256;
inline bool sparse_prefill_rows(const BatchRow* rows,unsigned n,unsigned longest) {
    if (!n || longest > prefill_graph_groups*pool_ratio ||
        longest < n+index_top_k*pool_ratio || rows[0].count != n) return false;
    for (unsigned i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.shadow || r.branches || r.pages != rows[0].pages || r.pos != longest-n+i)
            return false;
    }
    return true;
}

inline bool decode_graph_pad() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_DECODE_GRAPH_PAD");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

template<class Graph, size_t N>
const Graph* decode_graph(const std::array<Graph,N>& graphs,unsigned n,bool long_context,
                          size_t capacity,size_t logits,size_t rows,size_t pages,size_t staging,
                          bool need_taps = false) {
    if (pages > staging/sizeof(uint8_t*)) return nullptr;
    const size_t available = (staging-pages*sizeof(uint8_t*))/sizeof(BatchRow);
    return pick_bucket(graphs.data(),N,n,long_context,decode_graph_pad() ? 32 : 0,
        [&](const Graph& g) {
            const unsigned b = g.rows;
            return (!need_taps || g.has_taps) && b <= capacity && b <= logits && b <= rows && b <= available;
        });
}

inline void stage_decode_rows(uint8_t* dst,const BatchRow* rows,unsigned n,unsigned uploaded) {
    std::memcpy(dst,rows,n*sizeof(BatchRow));
    for (unsigned r = n; r < uploaded; ++r) {
        BatchRow pad{};
        pad.first = pad.start = pad.input = pad.logit = r;
        std::memcpy(dst+r*sizeof(BatchRow),&pad,sizeof(pad));
    }
}
} // namespace hdlab::qwen38
