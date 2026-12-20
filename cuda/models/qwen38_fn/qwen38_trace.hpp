#pragma once
#include "qwen38_descriptor.hpp"

#ifdef HDLAB_QWEN38_SCALED_TEST
namespace hdlab::qwen38 {
// Test-only readback, absent from production kernels and deployment ABI.
struct TraceLayer {
    float input[hidden], attention[hidden], after_attention[4*hidden], mlp[hidden];
    float routed[hidden], shared[hidden], output[4*hidden];
    float route[top_k], weight[top_k];
    float qkv[channels], decay[gdn_heads], beta[gdn_heads], recurrent[gdn_heads*state_dim];
    float q[q_heads*head_dim], k[kv_heads*head_dim], index[5*index_dim], pool[index_dim];
    float gated[q_heads*head_dim];
};
struct TraceRow {
    float embedding[4*hidden], ple[4*hidden];
    TraceLayer layer[layers];
    float final_hidden[hidden], logits[vocab];
};
} // namespace hdlab::qwen38
#endif
