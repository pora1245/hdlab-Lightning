#pragma once
#include "qwen38_ops.hpp"
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#include "core/sampling_ops.hpp"
#include "quant/common/epilogues.hpp"
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <cfloat>

namespace hdlab::qwen38 {
#ifdef __CUDACC__
template<bool Maximum = false, unsigned Width = 32>
__device__ __forceinline__ float warp_reduce(float x) {
#pragma unroll
    for (unsigned off = Width/2; off; off /= 2) {
        const float y = __shfl_xor_sync(0xffffffffu,x,off,Width);
        x = Maximum ? ::fmaxf(x,y) : x+y;
    }
    return x;
}

// Each warp reads the same partials, broadcasting the result without
// an extra shared store. The caller supplies one entry per warp.
template<bool Maximum = false, unsigned Warps>
__device__ __forceinline__ float block_reduce(float x,float (&partial)[Warps]) {
    const unsigned tid = threadIdx.x;
    x = warp_reduce<Maximum>(x);
    if (!(tid%32)) partial[tid/32] = x;
    __syncthreads();
    x = partial[tid%Warps];
    __syncthreads(); // allow reuse for the next reduction
    return warp_reduce<Maximum,Warps>(x);
}
#endif

HDLAB_HD float half_value(uint16_t bits) { return quant::from_fp16(bits); }
HDLAB_HD float load(const QsaPlane& p, unsigned row, unsigned j) {
    return quant::rht_kv::detail::clamp_overflow(p.scale[row]*float(p.data[row][j]));
}
HDLAB_HD float load(const Bf16Plane& p, unsigned row, unsigned j) {
    return quant::from_bf16(p.data[row][j]);
}
HDLAB_HD unsigned mrope_axis(unsigned j) {
    // Interleave the (11,11,10) temporal, height and width frequencies.
    return j%3;
}
// Host range reduction keeps the full absolute position and avoids the CUDA
// sinf/cosf slow path's local storage. All heads at this token share the phases.
struct Mrope {
    static constexpr unsigned pairs = 32;
    struct Phase { float c, s; };
    Phase phase[pairs];
    Mrope() = default;
    explicit Mrope(int32_t text,const int32_t* image = nullptr) {
        for (unsigned j = 0; j < pairs; ++j) {
            const auto pos = image ? image[mrope_axis(j)] : text;
            const float t = float(pos)*std::pow(1e7f,-float(j)/pairs);
            phase[j] = {std::cos(t),std::sin(t)};
        }
    }
    HDLAB_HD void rotate(float* head,unsigned j) const {
        const float c = phase[j].c, s = phase[j].s, x = head[j], y = head[j+pairs];
        head[j] = x*c-y*s;
        head[j+pairs] = x*s+y*c;
    }
};
// Only ordinary decode can attend to an unpooled tail with no selected groups.
HDLAB_HD unsigned qsa_key_count(unsigned length, unsigned groups, bool split) {
    if (!length || (split && !groups)) return 0;
    return groups*pool_ratio + length%pool_ratio;
}
HDLAB_HD float sigmoid(float x) { return 1.f/(1.f+::expf(-x)); }
HDLAB_HD float router_dot(const float* x, const float* weights, unsigned n) {
    float score = 0;
    for (unsigned i = 0; i < n; ++i) score = ::fmaf(x[i],weights[i],score);
    return score;
}
HDLAB_HD float combine_column(const float* dbuf, uint64_t width) {
    float sum = 0;
    for (unsigned k = 0; k < top_k; ++k) sum += dbuf[k*width];
    return sum;
}
// Each stream has its own key, RMS weights, history and convolution.
// The sparse checkpoint omits identically zero channels from reductions.
HDLAB_HD void ple_mix_stream(unsigned width, unsigned active, const float* key, const float* value,
                             const float* nk, const float* nq, const float* nc, const float* conv,
                             const float* lag9, const float* lag6, const float* lag3,
                             float* hyper, float* next) {
    float sk = 0, sq = 0;
    for (unsigned i = 0; i < active; ++i) {
        sk = ::fmaf(key[i],key[i],sk);
        sq = ::fmaf(hyper[i],hyper[i],sq);
    }
    const float rk = 1.f/::sqrtf(sk/width+1e-6f), rq = 1.f/::sqrtf(sq/width+1e-6f);
    float dot = 0;
    for (unsigned i = 0; i < active; ++i)
        dot = ::fmaf(key[i]*rk*(nk ? 1.f+nk[i] : 1.f),hyper[i]*rq*(nq ? 1.f+nq[i] : 1.f),dot);
    const float g = dot/::sqrtf(float(width));
    const float sig = sigmoid((g > 0 ? 1.f : g < 0 ? -1.f : 0.f) *
                              ::sqrtf(::fmaxf(::fabsf(g),1e-6f)));
    float sv = 0;
    for (unsigned i = 0; i < active; ++i) {
        const float gv = sig*value[i];
        sv = ::fmaf(gv,gv,sv);
    }
    const float rv = 1.f/::sqrtf(sv/width+1e-6f);
    for (unsigned i = 0; i < active; ++i) {
        const float gv = sig*value[i], gvn = gv*rv*(nc ? 1.f+nc[i] : 1.f);
        const auto w = conv+4*i;
        float acc = w[3]*gvn;
        if (lag9) acc += w[0]*lag9[i];
        if (lag6) acc += w[1]*lag6[i];
        if (lag3) acc += w[2]*lag3[i];
        hyper[i] += gv+acc*sigmoid(acc);
        next[i] = gvn;
    }
}
struct PleProjection {
    float key[4], value;
};
HDLAB_HD PleProjection project_sparse_ple(const float* emb) {
    PleProjection p{};
    for (unsigned j = 0; j < hidden; ++j) {
        const float x = emb[j]/hidden;
        p.key[j%4] += 4*x;
        p.value += x;
    }
    return p;
}
struct GdnInput {
    float q, k, v, decay, beta;
};
HDLAB_HD float update_column(float* s, unsigned dim, const float* q, const float* k,
                             float v, float decay, float beta) {
    float prediction = 0;
    for (unsigned j = 0; j < dim; ++j) {
        s[j] *= decay;
        prediction += k[j]*s[j];
    }
    float delta = beta*(v-prediction), y = 0;
    for (unsigned j = 0; j < dim; ++j) {
        s[j] += delta*k[j];
        y += q[j]*s[j];
    }
    return y;
}
HDLAB_HD uint64_t ngram_id(const PleConstants& c, uint32_t i,
                           uint32_t token, uint32_t prev, uint32_t older) {
    uint64_t h = token*c.layer_multipliers[0] ^ prev*c.layer_multipliers[1];
    if (i >= 8) h ^= older*c.layer_multipliers[2];
    // HF's signed int64 XOR followed by Python modulo (including overflow).
    const auto n = c.head_vocab_sizes[i];
    return c.head_offsets[i] + (h >> 63 ? (n - (0-h)%n)%n : h%n);
}

struct Cell {
    // Sparse simulation keeps only the first nonzero coordinate after decoding.
    float k{}, v{};
    float pooled{};
};
HDLAB_HD void accumulate_cell(const Cell& cell, float key, float& sum, float& mass) {
    float score = key*cell.k/16;
    float weight = ::expf(score);
    sum += weight*cell.v;
    mass += weight;
}

// A row addresses its sequence directly. A tree packs its <=8 local
// ancestor indices into nibbles, indexed by distance from the committed cut.
struct BatchRow {
    uint8_t *state{}, *shadow{}, **pages{}, *branches{};
    unsigned pos{}, cut{}, first{}, count{}, token{}, input{}, parents{}, start{};
    unsigned sample{}, logit{};
    bool image{};
    Mrope rotation{}, pool{};
    HDLAB_HD unsigned ancestor(unsigned position) const {
        return first+((parents >> (4*(position-cut)))&15);
    }
    template<class P> HDLAB_HD P* page(unsigned layer,unsigned token_pos,unsigned& offset) const {
        if (branches && token_pos >= cut) {
            offset = (ancestor(token_pos)-first)*pool_ratio+token_pos%pool_ratio;
            return reinterpret_cast<P*>(branches)+layer;
        }
        offset = token_pos%page_tokens;
        return reinterpret_cast<P*>(pages[token_pos/page_tokens])+layer;
    }
};
HDLAB_HD constexpr uint64_t rec_offset(unsigned g,bool bf16 = false) {
    return g*(stored_recurrent_bytes(bf16)+conv_bytes)+(g/3)*ring_bytes;
}
HDLAB_HD constexpr uint64_t raw_offset(unsigned a,bool bf16 = false) {
    return (a+1)*3*(stored_recurrent_bytes(bf16)+conv_bytes)+a*ring_bytes;
}
namespace ds { struct DeviceAcceptOut; }
struct Accepted {
    unsigned first{}, count{}, path{};
    HDLAB_HD unsigned row(unsigned i) const { return first+((path>>(4*i))&15); }
};
#if defined(HDLAB_QWEN38_SCALED_TEST) && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
bool test_indexer(const BatchRow*,const float*,float*,Selection*,unsigned groups);
#endif
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
// All pointers in these launch records refer to caller-owned device storage.
// Tensor lives in qwen38_live.hpp, which includes this header. Only the
// direct gain vector (no projection descriptor) is needed by the scan.
struct GdnGain {
    const uint8_t* raw{};
    Dtype type{};
    uint32_t cols{state_dim};
    HDLAB_HD float value(unsigned i) const {
        return raw ? quant::read_float(raw+i*quant::item_bytes(type),type) : 1.f;
    }
};
inline constexpr unsigned wy_chunk_bytes = 34832;
struct DeviceGdn {
    float *state, *out;
    const float *q, *k, *v, *decay, *beta;
    uint32_t tokens;
    uint32_t heads{gdn_heads}, keys{key_heads}, dim{state_dim};
    // During verification q/k/v/decay/beta are the retained journal.
    // Local row indices, root first. A selected path requests state-only replay.
    VerifyKind verify_kind{};
    float* shadow{};
    float* tree{};
    const uint32_t *parents{}, *path{};
    uint32_t journal_rows{};
    const BatchRow* batch{};
    uint32_t sequences{1}, layer{}, sequence_base{};
    Accepted replay{};
    const ds::DeviceAcceptOut* device_replay{};
    void* work{};
    uint64_t work_bytes{};
    bool fast{};
    const float* gate_z{};
    GdnGain gated_norm{};
    bool bf16_state{};
};
#ifdef HDLAB_QWEN38_PROD_PARITY
struct Tensor;
bool test_hc_fusion(unsigned,float*,float*,float*,float*,float*,float*,float*,float*,Tensor,Tensor,bool);
bool test_gdn_prep(unsigned,BatchRow*,float*,float*,float*,Tensor,Tensor,Tensor,bool,float* = nullptr);
#endif
cudaError_t configure_kernels();
cudaError_t launch_sample(const SampleInput*,const SampleBuffers*,SampleOutput*,SampleStatus*,cudaStream_t,bool greedy = false);
cudaError_t launch_ple(const float*, PleProjection*, uint32_t, cudaStream_t);
cudaError_t launch_combine(const float*, float*, uint32_t, uint32_t, cudaStream_t);
// Pass compact_out only when the consumer accepts BF16. Fallback scans report FP32.
cudaError_t launch_gdn(DeviceGdn, cudaStream_t, bool fast = false, bool* compact_out = nullptr
#if HDLAB_FAST_FMAD
                       , bool bf16_qkv = false
#endif
                       );
cudaError_t launch_route(const float*, Route*, uint32_t rows, cudaStream_t);
cudaError_t launch_qsa(const QsaPage* const*, uint32_t length, const Selection*, uint32_t,
                       const float*, float*, cudaStream_t, float* lse_out = nullptr,
                       bool rotate_value = true, const float* gate = nullptr);
cudaError_t launch_qsa(const Bf16Page* const*, uint32_t, const Selection*, uint32_t,
                       const float*, float*, cudaStream_t, const float* gate, float* lse_out = nullptr);
cudaError_t launch_attention(const BatchRow*,unsigned,unsigned,const Selection*,const float*,
                             float*,const float*,RhtKvPolicy,cudaStream_t,void* work = nullptr,
                             uint64_t work_bytes = 0,bool fast = false,bool allow_q16 = false,
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                             unsigned group_limit = index_top_k,const BatchRow* host_rows = nullptr);
#else
                             unsigned group_limit = index_top_k);
#endif
// Existing forward and parity callers supply just the fast flag.
inline cudaError_t launch_attention(const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,
                                    const float* q,float* out,const float* gate,RhtKvPolicy policy,
                                    cudaStream_t stream,bool fast) {
    return launch_attention(rows,n,layer,groups,q,out,gate,policy,stream,nullptr,0,fast);
}
cudaError_t launch_sparse_query(const Cell*, uint32_t, float, float*, cudaStream_t);
cudaError_t launch_head(float*, uint32_t center, cudaStream_t);
#endif
HDLAB_HD float synthetic_logit(uint32_t id, uint32_t center) {
    return -float(id < center ? center-id : id-center);
}
} // namespace hdlab::qwen38
