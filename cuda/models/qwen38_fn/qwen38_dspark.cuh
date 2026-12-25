#pragma once
#include "qwen38_dspark_vocab64k.hpp"
#include "qwen38_token_recycling.hpp"
#include <array>
#include <initializer_list>
#include <utility>
#include <type_traits>
#include "qwen38_sm80.cuh"
#include "core/sampling_ops.hpp"
#include "capabilities/drafter/draft_ring.hpp"
#include "quant/rht_kv/rht_kv.cuh"
#include "quant/fitq10/fitq10_sm80.cuh"

namespace hdlab::qwen38 {
struct alignas(16) ProposeParams {
    const int8_t* codes;
    const float* scales;
    uint64_t cut;
    uint32_t root, skip;
    float draft_temp{};
    uint32_t stop_count{};
    uint64_t draft_seed{}, draft_rng_offset{};
    int32_t stops[16]{};
};
static_assert(sizeof(ProposeParams) == 128);

namespace dspark {
constexpr unsigned H = 2560, V = 248320, B = 7, L = 5, D = 128, K = 8*D, Q = 32*D;
constexpr unsigned M = 256, mask_id = 248070, packed = L*H;
constexpr float theta = 1.e7f;

using drafter::DraftRing;
using drafter::DraftLayout;
using drafter::DraftRope;

// Dense scalar tensors retain the checkpoint dtype. Norms are direct gains.
struct Scalars {
    const uint8_t* data{};
    Dtype type{Dtype::Bf16};
    HDLAB_HD float operator[](unsigned i) const {
        return quant::read_float(data+i*quant::item_bytes(type),type);
    }
    explicit operator bool() const {
        return data && (type == Dtype::Bf16 || type == Dtype::F16 || type == Dtype::F32);
    }
};
struct Layer {
    Weight q, k, v, o, gate, up, down;
    Scalars input_layernorm, q_norm, k_norm, post_attention_layernorm;
};
struct Weights {
    BoundFC fc;
    Weight lm_head;
    const uint8_t* embedding{}; // target int8row, FP16 scales followed by biased bytes
    Layer layer[L];
    Scalars hidden_norm, norm, markov_w1, markov_w2, confidence_weight, confidence_bias;
};
constexpr uint64_t mma_bytes(unsigned ff) {
    return B*(uint64_t((std::max(ff,packed)+63)/64)*64+8);
}
constexpr unsigned logits_count = (B-1)*V;
static_assert(32u*(packed+H+2u*L*K) <= logits_count);
static_assert(DraftLayout::planes == 80 && L*16 == 80 && M == 256);
constexpr unsigned result_bytes = 2*(B-1)*4;
constexpr unsigned proposal_bytes = ((B-1)*sizeof(DraftProposal)+15)&~15u;
constexpr uint64_t fixed_bytes = sizeof(ProposeParams) + B*packed*2 + (B*H+logits_count)*4 + result_bytes + proposal_bytes;
static_assert(fixed_bytes%16 == 0 && B*(2*H+2*Q+2*K+2*65535) <= logits_count);
} // namespace dspark

inline constexpr uint64_t dspark_scratch_bytes(unsigned ff = dspark::packed) {
    return ff > 65535 ? 0 : dspark::fixed_bytes + ((dspark::mma_bytes(ff)+15)&~15ULL);
}

struct DSparkScratch {
    ProposeParams* params{};
    uint16_t* taps{};
    float *head_hidden{}, *base_logits{}, *confidence{};
    int32_t* candidates{};
    DraftProposal* proposals{};
    Workspace mma{};
    unsigned sms{};
    bool bind(Workspace w,unsigned ff = dspark::packed) {
        using namespace dspark;
        const auto need = dspark_scratch_bytes(ff);
        if (!need || !w.data || uintptr_t(w.data)%16 || w.bytes < need) return false;
        params = static_cast<ProposeParams*>(w.data);
        taps = reinterpret_cast<uint16_t*>(params+1);
        head_hidden = reinterpret_cast<float*>(taps+B*packed);
        base_logits = head_hidden+B*H;
        candidates = reinterpret_cast<int32_t*>(base_logits+logits_count);
        confidence = reinterpret_cast<float*>(candidates+B-1);
        proposals = reinterpret_cast<DraftProposal*>(confidence+B-1);
        mma = {reinterpret_cast<uint8_t*>(proposals)+proposal_bytes,need-fixed_bytes,w.stream};
        return true;
    }
};

struct TapHc4Mean {
#ifdef HDLAB_QWEN38_FIXED_TILES
    // Scaled parity uses a 64-wide target with the full-size draft fixture.
    static_assert(dspark::H == hidden);
    static_assert(dspark::packed == dspark::L * hidden);
#endif
    const float* hyper;
    uint16_t* out;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    bool bf16{};
#endif
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        constexpr unsigned h = hidden;
#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (bf16) {
            const auto* x = reinterpret_cast<const uint16_t*>(hyper)+r*4*h+j;
            out[r*h+j] = quant::to_bf16(.25f*(quant::from_bf16(x[0])+quant::from_bf16(x[h])+
                quant::from_bf16(x[2*h])+quant::from_bf16(x[3*h])));
            return;
        }
#endif
        const float* x = hyper+r*4*h+j;
        out[r*h+j] = quant::to_bf16(0.25f*(x[0]+x[h]+x[2*h]+x[3*h]));
    }
};
struct PackTaps {
    const uint16_t* planes;
    float* out;
    unsigned rows;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        constexpr unsigned h = dspark::H;
        out[r*dspark::packed+j] = quant::from_bf16(planes[(j/h*rows+r)*h+j%h]);
    }
};

struct PackTapsStrided {
    const uint16_t* planes;
    float* out;
    unsigned plane_stride_rows, row_offset;
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        constexpr unsigned h = dspark::H;
        const unsigned layer = j/h, col = j%h;
        out[r*dspark::packed+j] = quant::from_bf16(
            planes[(uint64_t(layer)*plane_stride_rows+row_offset+r)*h+col]);
    }
};

namespace dspark {
struct InvFreq { float w[64]; };
inline InvFreq make_inv_freq(float base) {
    InvFreq freq{};
    for (unsigned j = 0; j < 64; ++j) freq.w[j] = std::pow(base,-float(j)/64.f);
    return freq;
}

#ifdef __CUDACC__
inline const InvFreq inv_freq = make_inv_freq(theta);
template<class Op> __global__ void map_kernel(Op op) {
    op(blockIdx.y,blockIdx.x*128+threadIdx.x);
}
#endif
// All elementwise widths are multiples of 128.
template<class Op> inline bool map(Workspace ws,unsigned rows,unsigned width,Op op) {
    if (width%128) return false;
#ifdef __CUDACC__
    map_kernel<<<dim3(width/128,rows),128,0,static_cast<cudaStream_t>(ws.stream)>>>(op);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)ws;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < width; ++j) op(r,j);
    return true;
#endif
}
struct EmbedBlock {
    const uint8_t* bytes;
    float* x;
    unsigned root;
    const ProposeParams* params{};
    HDLAB_HD float value(unsigned r,unsigned j) const {
        const unsigned id = r ? mask_id : (params ? params->root : root);
        return quant::from_fp16(quant::load16(bytes+2*id))*(int(bytes[2*V+id*H+j])-128);
    }
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        x[r*H+j] = value(r,j);
    }
};
struct Residual {
    float* x;
    const float* update;
    HDLAB_HD void operator()(unsigned r,unsigned j) const { x[r*H+j] += update[r*H+j]; }
};
struct SwiGLU {
    float* gate;
    const float* up;
    unsigned width;
    const ProposeParams* params{};
    HDLAB_HD void operator()(unsigned r,unsigned j) const {
        if (params && params->skip) return;
        const unsigned i = r*width+j;
        if (j < width) gate[i] *= sigmoid(gate[i])*up[i];
    }
};

#ifdef __CUDACC__
static __global__ void rms_kernel(const float* x,float* y,unsigned width,Scalars gain) {
    __shared__ float partial[4];
    const unsigned start = blockIdx.x*width;
    float sum = 0;
    for (unsigned j = threadIdx.x; j < width; j += 128)
        sum = fmaf(x[start+j],x[start+j],sum);
    const float inv = 1.f/sqrtf(block_reduce(sum,partial)/width+1.e-6f);
    for (unsigned j = threadIdx.x; j < width; j += 128)
        y[start+j] = x[start+j]*inv*gain[j];
}

// Fast proposal only. Keep H/norm_threads values per thread through the reduction.
// The first norm also materializes the embedding for the residual path.
// On the last layer y aliases x and only the normalized result survives.
constexpr unsigned norm_warps = 4, norm_threads = 32*norm_warps;
static_assert(H%norm_threads == 0);
template<bool Embed>
__device__ __forceinline__ void proposal_rms(float* x,const float* update,float* y,Scalars gain,
                                           EmbedBlock embedding) {
    __shared__ float partial[norm_warps];
    const unsigned start = blockIdx.x*H+threadIdx.x;
    float values[H/norm_threads], sum = 0;
#pragma unroll
    for (unsigned i = 0; i < H/norm_threads; ++i) {
        const unsigned j = start+norm_threads*i;
        float a;
        if constexpr (Embed) a = embedding.value(blockIdx.x,threadIdx.x+norm_threads*i);
        else a = x[j]+update[j];
        values[i] = a;
        if (x != y) x[j] = a;
        sum = fmaf(a,a,sum);
    }
    const float inv = 1.f/sqrtf(block_reduce<false,norm_warps>(sum,partial)/H+1.e-6f);
#pragma unroll
    for (unsigned i = 0; i < H/norm_threads; ++i)
        y[start+norm_threads*i] = values[i]*inv*gain[threadIdx.x+norm_threads*i];
}
template<bool Embed>
static __global__ void proposal_rms_kernel(float* x,const float* update,float* y,Scalars gain,
                                           EmbedBlock embedding) {
    if (embedding.params && embedding.params->skip) return;
    proposal_rms<Embed>(x,update,y,gain,embedding);
}
inline bool residual_rms(Workspace ws,float* x,const float* update,float* y,unsigned rows,Scalars gain,
                         const ProposeParams* params = nullptr) {
    if (!gain) return false;
    proposal_rms_kernel<false><<<rows,norm_threads,0,static_cast<cudaStream_t>(ws.stream)>>>(
        x,update,y,gain,EmbedBlock{nullptr,nullptr,0,params});
    return cudaGetLastError() == cudaSuccess;
}
#endif
inline bool rms(Workspace ws,const float* x,float* y,unsigned rows,unsigned width,Scalars gain) {
    if (!gain) return false;
#ifdef __CUDACC__
    rms_kernel<<<rows,128,0,static_cast<cudaStream_t>(ws.stream)>>>(x,y,width,gain);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)ws;
    for (unsigned r = 0; r < rows; ++r,x += width,y += width) {
        float sum = 0;
        for (unsigned j = 0; j < width; ++j) sum = std::fma(x[j],x[j],sum);
        const float inv = 1.f/std::sqrt(sum/width+1.e-6f);
        for (unsigned j = 0; j < width; ++j) y[j] = x[j]*inv*gain[j];
    }
    return true;
#endif
}

inline bool supported(const Weight& w) {
    using fitq10::Code;
    const auto c = w.layout.code;
    return w.is_exact() || w.layout.rows == V || c == Code::t4 || c == Code::t5 ||
           c == Code::t6 || c == Code::plain8;
}

#ifdef __CUDACC__
// One warp per output channel. Reuse each BF16 load across a small tile
// of tokens without rounding the input activations to tensor-core precision.
template<unsigned Rows>
static __global__ void exact_project_kernel(const uint16_t* weights,const float* x,float* y,
        unsigned n,unsigned in,unsigned out,const uint32_t* skip) {
    const unsigned channel = blockIdx.x*4+threadIdx.x/32, first = blockIdx.y*Rows;
    if (channel >= out || (skip && *skip)) return;
    float sum[Rows]{};
    for (unsigned k = threadIdx.x%32; k < in; k += 32) {
        const float w = quant::from_bf16(weights[channel*in+k]);
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            if (first+r < n) sum[r] = fmaf(x[(first+r)*in+k],w,sum[r]);
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        const float v = warp_reduce(sum[r]);
        if (first+r < n && !(threadIdx.x%32)) y[(first+r)*out+channel] = v;
    }
}
#endif
inline bool exact_project(Workspace ws,const Weight& w,const float* x,float* y,unsigned n,
                          const uint32_t* skip = nullptr) {
    const unsigned in = w.layout.columns, out = w.layout.rows;
    if (!x || !y || !n || n > 512 || !in || !out) return false;
#ifdef __CUDACC__
    auto stream = static_cast<cudaStream_t>(ws.stream);
    if (n == 1)
        exact_project_kernel<1><<<(out+3)/4,128,0,stream>>>(w.bf16_data,x,y,n,in,out,skip);
    else
        exact_project_kernel<8><<<dim3((out+3)/4,(n+7)/8),128,0,stream>>>(w.bf16_data,x,y,n,in,out,skip);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)ws;
    if (skip && *skip) return true;
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < out; ++j) {
            float sum = 0;
            for (unsigned k = 0; k < in; ++k)
                sum = std::fma(x[i*in+k],quant::from_bf16(w.bf16_data[j*in+k]),sum);
            y[i*out+j] = sum;
        }
    return true;
#endif
}

struct Project {
    bool operator()(Workspace ws,const Weight& w,float* x,float* y,unsigned n,
                    unsigned in,unsigned out) const {
        if (w.layout.columns != in || w.layout.rows != out || !supported(w)) return false;
        if (w.is_exact()) return exact_project(ws,w,x,y,n);
        auto view = [n](float* p,unsigned width) -> MatrixView {
            return {p,4ULL*n*width,4ULL*width,n,width,4,Dtype::F32};
        };
        fitq10::SegTab table{};
        return table.append(w.group(uintptr_t(x),0,0),{w,view(y,out)}) == DispatchStatus::Ok &&
               fitq10::integer_mma(view(x,in),table,ws) == DispatchStatus::Ok;
    }
};

struct ProjectFused {
    unsigned sms{};
    const uint32_t* skip{};
    using Output = std::pair<const Weight*,float*>;
    bool operator()(Workspace ws,fitq10::Mode mode,const float* x,unsigned n,unsigned in,
                    std::initializer_list<Output> outs) const {
        return batch(ws,mode,x,n,in,outs);
    }
    bool batch(Workspace ws,fitq10::Mode mode,const float* x,unsigned n,unsigned in,
               std::span<const Output> outs) const {
        if (!ws.data || !x || !n || !in || outs.empty()) return false;
        // Share launches, not sign vectors. QKV and gate/up each fit in
        // one batch. Small ingest tiles use two batches of five K/V maps.
        if (mode == fitq10::Mode::Fast && n <= 8 && in == H && outs.size() > 1 &&
            outs.size() <= 2*L && std::all_of(outs.begin(),outs.end(),[](const Output& o) {
                return o.first && !o.first->is_exact() && o.first->layout.code == fitq10::Code::t5;
            })) {
            fitq10::Segment segments[2*L]{};
            unsigned count = 0;
            for (auto [w,y] : outs) {
                if (!w || !y || w->layout.columns != H) return false;
                const unsigned width = w->layout.rows;
                segments[count++] = {*w,{y,4ULL*n*width,4ULL*width,n,width,4,Dtype::F32}};
            }
            const MatrixView input{const_cast<float*>(x),4ULL*n*H,4ULL*H,n,H,4,Dtype::F32};
            const unsigned first = count > 8 ? L : count;
            const auto status = fitq10::independent_t5(input,{segments,first},ws,sms,skip);
            if (status == DispatchStatus::Ok)
                return first == count || fitq10::independent_t5(input,{segments+first,count-first},ws,sms,skip)
                                         == DispatchStatus::Ok;
            if (status != DispatchStatus::Capacity && status != DispatchStatus::Unsupported) return false;
        }
        fitq10::SegTab table{};
        auto flush = [&] {
            fitq10::LaunchOptions opt{mode,1,skip};
#ifdef __CUDACC__
            // integer_mma owns the counter reset and reuses the RHT scratch.
            if (mode == fitq10::Mode::Fast && n <= 16)
                opt.splits = fitq10::sm80::decode_splits(table,sms,ws.bytes);
#endif
            MatrixView input{const_cast<float*>(x),4ULL*n*in,4ULL*in,n,in,4,Dtype::F32};
            const auto status = fitq10::integer_mma(input,table,ws,opt);
            table.count = 0;
            return status == DispatchStatus::Ok;
        };
        for (auto [w,y] : outs) {
            if (!w || !y || w->layout.columns != in) return false;
            const auto out = w->layout.rows;
            if (!out || !supported(*w)) return false;
            if (w->is_exact()) {
                if (!exact_project(ws,*w,x,y,n,skip)) return false;
                continue;
            }
            const auto group = w->group(uintptr_t(x),0,0);
            if (table.count && (table.count == 8 || group != table.group) && !flush()) return false;
            MatrixView view{y,4ULL*n*out,4ULL*out,n,out,4,Dtype::F32};
            if (table.append(group,{*w,view}) != DispatchStatus::Ok) return false;
        }
        return !table.count || flush();
    }
};

struct KeyNorms { Scalars gain[L]; };
inline KeyNorms key_norms(const Weights& w,fitq10::Mode mode) {
    KeyNorms norms{};
    if (mode == fitq10::Mode::Fast)
        for (unsigned i = 0; i < L; ++i) norms.gain[i] = w.layer[i].k_norm;
    return norms;
}
inline bool project_context_fused(const Weights& w,Workspace ws,fitq10::Mode mode,
        const uint16_t* planes,unsigned stride,unsigned offset,unsigned n,
        float* x,float* hid,float* k,float* v,unsigned sms = 0,bool defer_norm = false) {
    if (!ws.data || !planes || !x || !hid || !k || !v || !n || n > 512 ||
        offset > stride || n > stride-offset || w.fc.layout.rows != H ||
        uintptr_t(planes)%alignof(uint16_t) ||
        (uintptr_t(ws.data)|uintptr_t(x)|uintptr_t(hid)|uintptr_t(k)|uintptr_t(v))%16) return false;
    std::array<ProjectFused::Output,2*L> outs;
    for (unsigned l = 0; l < L; ++l) {
        const auto& a = w.layer[l];
        if (a.k.layout.rows != K || a.v.layout.rows != K) return false;
        outs[2*l] = {&a.k,k+l*n*K};
        outs[2*l+1] = {&a.v,v+l*n*K};
    }
    ProjectFused project{sms};
    if (!map(ws,n,packed,PackTapsStrided{planes,x,stride,offset}) ||
        !project(ws,mode,x,n,packed,{{&w.fc,hid}}) || !rms(ws,hid,hid,n,H,w.hidden_norm) ||
        !project.batch(ws,mode,hid,n,H,outs)) return false;
    for (unsigned l = 0; l < L; ++l) {
        if (defer_norm) {
            if (!w.layer[l].k_norm) return false;
            continue;
        }
        auto key = k+l*n*K;
        if (!rms(ws,key,key,n*8,D,w.layer[l].k_norm)) return false;
    }
    return true;
}

// The proposal logits lease holds all four aligned matrices until append completes.
template<class Linear>
inline bool project_context(const Weights& w,Workspace ws,DSparkScratch& s,const uint16_t* planes,
                            unsigned stride,unsigned offset,unsigned n,Linear& linear) {
    if (!ws.data || !s.base_logits || !planes || !n || n > 32 || offset > stride || n > stride-offset)
        return false;
    auto x = s.base_logits, hid = x+n*packed, k = hid+n*H, v = k+L*n*K;
    if (!map(ws,n,packed,PackTapsStrided{planes,x,stride,offset}) ||
        !linear(ws,w.fc,x,hid,n,packed,H) || !rms(ws,hid,hid,n,H,w.hidden_norm)) return false;
    for (unsigned l = 0; l < L; ++l) {
        const auto& a = w.layer[l];
        auto key = k+l*n*K;
        if (!linear(ws,a.k,hid,key,n,H,K) || !linear(ws,a.v,hid,v+l*n*K,n,H,K) ||
            !rms(ws,key,key,n*8,D,a.k_norm)) return false;
    }
    return true;
}

template<class Linear = Project>
inline bool ingest_context_tile(const Weights& w,DSparkScratch& s,DraftRing& ring,
                                uint64_t first_pos,unsigned n,Linear linear = {}) {
    if (!s.mma.data || !n || n > B || first_pos != ring.committed() ||
        ring.end() != first_pos || first_pos > UINT64_MAX-n) return false;
    if (!project_context(w,s.mma,s,s.taps,n,0,n,linear)) return false;
    auto k = s.base_logits+n*(packed+H);
    for (unsigned r = 0; r < n; ++r) {
        // DraftRing::device_append takes host spans and applies absolute RoPE.
        float token[2*L*K];
#ifdef __CUDACC__
        auto stream = static_cast<cudaStream_t>(s.mma.stream);
        if (cudaMemcpy2DAsync(token,K*4,k+r*K,n*K*4,K*4,2*L,cudaMemcpyDeviceToHost,stream)
                != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            ring.rewind();
            return false;
        }
#else
        for (unsigned i = 0; i < 2*L; ++i)
            std::copy_n(k+(i*n+r)*K,K,token+i*K);
#endif
        if (!ring.append({token,L*K},{token+L*K,L*K},theta)) {
            ring.rewind();
            return false;
        }
    }
    return ring.commit(n);
}

// Both prefill buffers hold n*packed floats. Small tiles use the logits lease.
static_assert(packed == H+2*L*K);
inline unsigned context_tile(const Weight& fc,Workspace ws,float* x,float* hid,unsigned cap) {
    if (!x || !hid) return 0;
    for (unsigned n : {512u,256u,128u,64u,32u,16u,8u,B,4u,1u}) {
        if (n > cap) continue;
        if (fc.is_exact()) return n;
        MatrixView out{hid,4ULL*n*H,4ULL*H,n,H,4,Dtype::F32};
        fitq10::SegTab table{};
        if (table.append(fc.group(uintptr_t(x),0,0),{fc,out}) == DispatchStatus::Ok &&
            fitq10::workspace_bytes(table) <= ws.bytes) return n;
    }
    return 0;
}

#ifdef __CUDACC__
// During verify the draft tap lease is idle. Keep the absolute RoPE
// position separate from the dense staging row, including graph replays.
struct alignas(16) VerifyStage {
    static constexpr unsigned rows = 8;
    int8_t codes[rows*DraftLayout::planes*D];
    float scales[rows*DraftLayout::planes];
    uint32_t bad;
};
static_assert(sizeof(VerifyStage) <= B*packed*sizeof(uint16_t));

struct MultiSlotTarget { int8_t* codes; float* scales; uint64_t pos; };
struct MultiSlotArgs { MultiSlotTarget items[32]; };
using Vector = quant::rht_kv::Warp<D>;

__device__ __forceinline__ void rotate_vector(Vector& vec,const float* src,bool rope,
                                              uint64_t pos,const InvFreq& freq,unsigned mask,Scalars gain = {}) {
    float inv = 1.f;
    if (gain.data) {
        float sum = 0;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const float a = src[Vector::lane()*16+i];
            sum = fmaf(a,a,sum);
        }
#pragma unroll
        for (unsigned d = 4; d; d /= 2) sum += __shfl_xor_sync(mask,sum,d,8);
        inv = rsqrtf(sum/D+1.e-6f);
    }
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned j = Vector::lane()*16+i;
        float a = src[j];
        if (gain.data) a = a*inv*gain[j];
        if (rope) {
            const double t = double(float(pos)*freq.w[j%64]);
            const double k = rint(t*0.15915494309189533577);
            float sn, cs;
            __sincosf(float(t-k*6.2831853071795864769),&sn,&cs);
            const float b = __shfl_xor_sync(mask,a,4,8);
            a = a*cs+(j < 64 ? -b : b)*sn;
        }
        vec.values[i] = a;
    }
    vec.rotate();
}

__device__ __forceinline__ void append_plane(DraftLayout l,MultiSlotTarget dst,
        const float* k,const float* v,unsigned n_rows,unsigned stride,
        const InvFreq& freq,uint32_t* invalid_flag,const KeyNorms& norms,bool stage = false) {
    const unsigned sub = threadIdx.x/8, lane = Vector::lane(), mask = 0xffu<<(sub*8);
    const unsigned plane = blockIdx.x*4+sub, layer = plane/16, head = plane/2%8;
    const bool is_k = !(plane%2);
    const float* src = (is_k ? k : v)+(layer*n_rows+blockIdx.y)*stride+head*D;
    Vector vec;
    rotate_vector(vec,src,is_k,dst.pos,freq,mask,is_k ? norms.gain[layer] : Scalars{});
    uint32_t peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) peak = max(peak,quant::bits(vec.values[i])&0x7fffffffu);
    const float largest = quant::as_float(__reduce_max_sync(mask,peak));
    const float scale = quant::rht_kv::detail::vector_scale(largest);
    if (!quant::finite(largest) || !(scale > 0.f)) {
        if (!lane) atomicOr(invalid_flag,stage ? 1u<<blockIdx.y : 1u);
        return;
    }
    const unsigned row = stage ? plane*VerifyStage::rows+blockIdx.y : plane*l.physical()+l.slot(dst.pos);
    if (!lane) dst.scales[row] = scale;
    uint32_t words[4]{};
#pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const auto q = quant::rht_kv::detail::quantize_one(vec.values[w*4+i],scale);
            words[w] |= uint32_t(uint8_t(q))<<(8*i);
        }
    }
    reinterpret_cast<uint4*>(dst.codes+D*row)[lane] = make_uint4(words[0],words[1],words[2],words[3]);
}

static __global__ void append_context_batch(DraftLayout l,int8_t* codes,float* scales,
        uint64_t first_pos,const float* k,const float* v,unsigned n_rows,unsigned K_stride,
        const __grid_constant__ InvFreq freq,uint32_t* invalid_flag,const __grid_constant__ KeyNorms norms,
        const BatchRow* meta) {
    if (meta) first_pos = meta->pos;
    append_plane(l,{codes,scales,first_pos+blockIdx.y},k,v,n_rows,K_stride,freq,invalid_flag,norms,meta != nullptr);
}
static __global__ void append_context_multi_slot(DraftLayout l,const float* k,const float* v,
        unsigned n_rows,const __grid_constant__ InvFreq freq,
        const __grid_constant__ MultiSlotArgs targets,uint32_t* invalid_flag,const __grid_constant__ KeyNorms norms) {
    append_plane(l,targets.items[blockIdx.y],k,v,n_rows,K,freq,invalid_flag,norms);
}

inline bool ingest_context_device_buf(const Weights& w,Workspace ws,fitq10::Mode mode,
        const uint16_t* planes,unsigned stride,unsigned offset,float* x,float* hid,float* k,float* v,
        int8_t* codes,float* scales,DraftLayout layout,uint64_t pos,unsigned n,uint32_t* invalid,unsigned sms = 0,
        const BatchRow* meta = nullptr) {
    if (!codes || !scales || !invalid || uintptr_t(codes)%16 || uintptr_t(scales)%alignof(float) ||
        uintptr_t(invalid)%alignof(uint32_t) || !layout.valid() || pos > UINT64_MAX-n ||
        !project_context_fused(w,ws,mode,planes,stride,offset,n,x,hid,k,v,sms,mode == fitq10::Mode::Fast)) return false;
    append_context_batch<<<dim3(20,n),32,0,static_cast<cudaStream_t>(ws.stream)>>>(
        layout,codes,scales,pos,k,v,n,K,inv_freq,invalid,key_norms(w,mode),meta);
    return cudaGetLastError() == cudaSuccess;
}

inline bool ingest_context_device(const Weights& w,Workspace ws,DSparkScratch& s,
        const uint16_t* planes,unsigned stride,unsigned offset,int8_t* codes,float* scales,
        DraftLayout layout,uint64_t pos,unsigned n,uint32_t* invalid,
        fitq10::Mode mode = fitq10::Mode::Strict,const BatchRow* meta = nullptr) {
    if (!s.base_logits || n > 32) return false;
    if (!meta) ws.stream = s.mma.stream;
    auto x = s.base_logits, hid = x+n*packed, k = hid+n*H;
    return ingest_context_device_buf(w,ws,mode,planes,stride,offset,x,hid,k,k+L*n*K,
                                     codes,scales,layout,pos,n,invalid,s.sms,meta);
}

inline bool ingest_context_multi_device(const Weights& w,Workspace ws,DSparkScratch& s,
        const uint16_t* planes,unsigned stride,unsigned offset,DraftLayout layout,
        const MultiSlotArgs& targets,unsigned n,uint32_t* invalid,
        fitq10::Mode mode = fitq10::Mode::Strict) {
    if (!invalid || !layout.valid() || !s.base_logits || n > 32) return false;
    ws.stream = s.mma.stream;
    auto x = s.base_logits, hid = x+n*packed, k = hid+n*H;
    if (!project_context_fused(w,ws,mode,planes,stride,offset,n,x,hid,k,k+L*n*K,s.sms,mode == fitq10::Mode::Fast)) return false;
    append_context_multi_slot<<<dim3(20,n),32,0,static_cast<cudaStream_t>(ws.stream)>>>(
        layout,k,k+L*n*K,n,inv_freq,targets,invalid,key_norms(w,mode));
    return cudaGetLastError() == cudaSuccess;
}

// Ephemeral heads stay FP32 in the ring's orthogonal basis.
static __global__ void prepare_block_batched(float* q,float* k,float* v,uint64_t cut,
                                             const __grid_constant__ InvFreq freq,const ProposeParams* params) {
    if (params && params->skip) return;
    if (params) cut = params->cut;
    const unsigned r = blockIdx.y, sub = threadIdx.x/8, h = blockIdx.x*4+sub;
    float* p = h < 32 ? q+r*Q+h*D : h < 40 ? k+r*K+(h-32)*D : v+r*K+(h-40)*D;
    Vector vec;
    rotate_vector(vec,p,h < 40,cut+r,freq,0xffu<<(sub*8));
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) p[Vector::lane()*16+i] = vec.values[i];
}

// One group of eight lanes owns a complete head in either epilogue.
__device__ __forceinline__ void prepare_head(const float* p,float* dst,unsigned h,unsigned r,
        uint64_t cut,const InvFreq& freq,const ProposeParams* params,Scalars q_gain,Scalars k_gain) {
    const unsigned offset = Vector::lane()*16;
    Vector vec;
    float sum = 0;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const float a = p[offset+i];
        vec.values[i] = a;
        if (h < 40) sum = fmaf(a,a,sum);
    }
    if (h < 40) {
        const float inv = rsqrtf(warp_reduce<false,8>(sum)/D+1.e-6f);
        const Scalars gain = h < 32 ? q_gain : k_gain;
        const uint64_t pos = (params ? params->cut : cut)+r;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned j = offset+i;
            const float a = vec.values[i]*inv*gain[j];
            const float b = __shfl_xor_sync(0xffffffff,a,4,8);
            const double angle = double(float(pos)*freq.w[j%64]);
            float sn, cs;
            __sincosf(float(angle-rint(angle*0.15915494309189533577)*6.2831853071795864769),&sn,&cs);
            vec.values[i] = a*cs+(j < 64 ? -b : b)*sn;
        }
    }
    vec.rotate();
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) if (dst) dst[offset+i] = vec.values[i];
}

static __global__ void prepare_block_fast(float* q,float* k,float* v,uint64_t cut,
        const __grid_constant__ InvFreq freq,const ProposeParams* params,
        Scalars q_gain,Scalars k_gain,uint32_t* retired) {
    if (params && params->skip) return;
    if (!blockIdx.y && !blockIdx.x && threadIdx.x < 8) retired[threadIdx.x] = 0;
    const unsigned h = blockIdx.x*4+threadIdx.x/8, r = blockIdx.y;
    float* p = h < 32 ? q+r*Q+h*D : h < 40 ? k+r*K+(h-32)*D : v+r*K+(h-40)*D;
    prepare_head(p,p,h,r,cut,freq,params,q_gain,k_gain);
}

__device__ __forceinline__ float decode_lane(uint4 bytes,unsigned j,float scale) {
    const unsigned word = j < 4 ? bytes.x : j < 8 ? bytes.y : j < 12 ? bytes.z : bytes.w;
    return float(int8_t(word>>(8*(j%4))))*scale;
}

constexpr unsigned kv_parts = 16, part_width = D+2;
template<bool Split = false,class Storage = Vector>
__device__ __forceinline__ void attend_heads(DraftLayout layout,const int8_t* codes,const float* scales,
                                     uint64_t cut,unsigned layer,unsigned n_query,const float* q,const float* k,
                                     const float* v,float* out,const ProposeParams* params,unsigned block,
                                     unsigned part = 0,Storage query = {},Storage acc = {}) {
    if (params) {
        codes = params->codes;
        scales = params->scales;
        cut = params->cut;
    }
    const unsigned sub = threadIdx.x%32/8, lane = Vector::lane(), mask = 0xffu<<(sub*8);
    const unsigned group = block%8, h = block/8*32+group*4+sub;
    const unsigned count = cut < layout.window ? unsigned(cut) : layout.window;
    const unsigned stride = layout.physical(), plane = 2*(layer*8+group);
    float maximum = -INFINITY, mass = 0;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        query.values[j] = q[h*D+16*lane+j];
        acc.values[j] = 0.f;
    }
    const unsigned begin = Split ? count*part/kv_parts : 0;
    const unsigned end = Split && part+1 < kv_parts ? count*(part+1)/kv_parts : count+n_query;
    for (unsigned i = begin; i < end; ++i) {
        const bool cached = i < count;
        const unsigned row = cached ? plane*stride+layout.slot(i < layout.sink ? i : cut-count+i) : 0;
        const unsigned offset = cached ? 0 : (i-count)*K+group*D+16*lane;
        // Coalesce each cached head into two aligned 128-byte reads.
        const auto* vectors = reinterpret_cast<const uint4*>(codes);
        const uint4 key_bytes = cached ? vectors[row*8+lane] : uint4{};
        const uint4 value_bytes = cached ? vectors[(row+stride)*8+lane] : uint4{};
        const float ks = cached ? scales[row] : 1.f, vs = cached ? scales[row+stride] : 1.f;
        float dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            float key = cached ? decode_lane(key_bytes,j,ks) : k[offset+j];
            dot = fmaf(query.values[j],key,dot);
        }
#pragma unroll
        for (unsigned d = 4; d; d /= 2) dot += __shfl_xor_sync(mask,dot,d,8);
        dot /= sqrtf(float(D));
        float next = fmaxf(maximum,dot), a = expf(maximum-next), b = expf(dot-next);
        mass = mass*a+b;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            float value = cached ? decode_lane(value_bytes,j,vs) : v[offset+j];
            acc.values[j] = a*acc.values[j]+b*value;
        }
        maximum = next;
    }
    if constexpr (Split) {
        auto dst = out+(h*kv_parts+part)*part_width;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) dst[16*lane+j] = acc.values[j];
        if (!lane) { dst[D] = maximum; dst[D+1] = mass; }
    } else {
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) acc.values[j] /= mass;
        acc.inverse();
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) out[h*D+16*lane+j] = acc.values[j];
    }
}

static __global__ void attend_kernel(DraftLayout layout,const int8_t* codes,const float* scales,
                                     uint64_t cut,unsigned layer,unsigned n_query,const float* q,const float* k,
                                     const float* v,float* out,const ProposeParams* params) {
    if (params && params->skip) return;
    attend_heads(layout,codes,scales,cut,layer,n_query,q,k,v,out,params,blockIdx.x);
}

// The logits lease is idle beyond the attention output until the next projection.

static_assert(B*(2*H+2*Q+2*K+32*kv_parts*part_width)+8 <= logits_count);

__device__ __forceinline__ void merge_parts(const float* partial,float* out,unsigned h) {
    const unsigned lane = Vector::lane();
    static_assert(kv_parts == 16);
    const float* head = partial+h*kv_parts*part_width;
    const float* lo = head+lane*part_width+D;
    const float* hi = lo+8*part_width;
    const float peak = warp_reduce<true,8>(fmaxf(lo[0],hi[0]));
    const float a = expf(lo[0]-peak), b = expf(hi[0]-peak);
    const float total = warp_reduce<false,8>(a*lo[1]+b*hi[1]);
    Vector result{};
#pragma unroll
    for (unsigned i = 0; i < kv_parts; ++i) {
        const float weight = __shfl_sync(0xffffffff,i < 8 ? a : b,i%8,8);
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            result.values[j] = fmaf(weight,head[i*part_width+16*lane+j],result.values[j]);
    }
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) result.values[j] /= total;
    result.inverse();
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) out[h*D+16*lane+j] = result.values[j];
}

static __global__ void attend_gqa_split_kernel(DraftLayout layout,const int8_t* codes,
        const float* scales,uint64_t cut,unsigned layer,unsigned n,const float* q,
        const float* k,const float* v,float* partial,const ProposeParams* params,float* out,uint32_t* retired) {
    if (params && params->skip) return;
    if (params) {
        codes = params->codes;
        scales = params->scales;
        cut = params->cut;
    }
    // One warp per query, four heads per warp. Decode each KV vector
    // once for all queries. Padding shifts successive slots by eight
    // banks, so four adjacent eight-lane groups can store concurrently.
    constexpr unsigned batch = 16;
    __shared__ float keys[batch][17][8], values[batch][17][8];
    const unsigned t = threadIdx.x, lane = Vector::lane(), group = blockIdx.x;
    const unsigned h = t/32*32+group*4+t%32/8;
    const unsigned count = cut < layout.window ? unsigned(cut) : layout.window;
    const unsigned stride = layout.physical(), plane = 2*(layer*8+group);
    const unsigned begin = count*blockIdx.y/kv_parts, end = count*(blockIdx.y+1)/kv_parts;
    Vector query, acc{};
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) query.values[j] = q[h*D+16*lane+j];
    float maximum = -INFINITY, mass = 0;
    // Only the last partition includes the unquantized block (bidirectional).
    const unsigned length = end-begin+(blockIdx.y+1 == kv_parts ? n : 0);
    for (unsigned base = 0; base < length; base += batch) {
        __syncthreads();
        const unsigned live = min(batch,length-base);
        const unsigned slot = t/8;
        if (slot < live) {
            const unsigned i = begin+base+slot;
            if (i < end) {
                const unsigned row = plane*stride+layout.slot(i < layout.sink ? i : cut-count+i);
                const auto* bytes = reinterpret_cast<const uint4*>(codes);
                const uint4 key = bytes[row*8+lane], value = bytes[(row+stride)*8+lane];
                const float ks = scales[row], vs = scales[row+stride];
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) {
                    keys[slot][j][lane] = decode_lane(key,j,ks);
                    values[slot][j][lane] = decode_lane(value,j,vs);
                }
            } else {
                const unsigned off = (i-end)*K+group*D+16*lane;
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) {
                    keys[slot][j][lane] = k[off+j];
                    values[slot][j][lane] = v[off+j];
                }
            }
        }
        __syncthreads();
#pragma unroll 1
        for (unsigned i = 0; i < live; ++i) {
            float dot = 0;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                dot = fmaf(query.values[j],keys[i][j][lane],dot);
            dot = warp_reduce<false,8>(dot)/sqrtf(float(D));
            const float next = fmaxf(maximum,dot), a = expf(maximum-next), b = expf(dot-next);
            mass = mass*a+b;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                const float x = values[i][j][lane];
                acc.values[j] = a*acc.values[j]+b*x;
            }
            maximum = next;
        }
    }
    float* dst = partial+(h*kv_parts+blockIdx.y)*part_width;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) dst[16*lane+j] = acc.values[j];
    if (!lane) { dst[D] = maximum; dst[D+1] = mass; }

    // Empty partitions also publish (-inf,0). The last CTA retains the
    // query/head mapping and combines partitions in a fixed order.
    __shared__ uint32_t last;
    if (!fitq10::sm80::arrive(retired+group,kv_parts,last)) return;
    merge_parts(partial,out,h);
    fitq10::sm80::reset_counter(retired+group);
}
#endif

// Eager attention and graph replay must agree on plane stride and sink mapping.
inline bool valid_proposal_ring(const DraftRing& ring,DraftLayout layout) {
    const auto cut = ring.committed();
    return layout.valid() && ring.layout().window == layout.window && ring.layout().sink == layout.sink &&
           ring.end() == cut && cut <= UINT64_MAX-B && ring.codes(0,0) &&
           ring.codes(1,0) == ring.codes(0,0)+layout.physical()*D &&
           ring.position(layout.sink,layout.window+1) == layout.sink+1 &&
           (!layout.sink || ring.position(layout.sink-1,layout.window+1) == layout.sink-1);
}

inline bool attention(Workspace ws,const DraftRing& ring,DraftLayout layout,unsigned layer,
                      float* q,float* k,float* v,float* out,unsigned n_query = B,
                      [[maybe_unused]] const ProposeParams* params = nullptr,
                      [[maybe_unused]] float* split_partial = nullptr,
                      [[maybe_unused]] Scalars q_gain = {},[[maybe_unused]] Scalars k_gain = {},
                      [[maybe_unused]] bool prepared = false) {
    if (layer >= L || !n_query || n_query > B || !valid_proposal_ring(ring,layout)) return false;
    const auto cut = ring.committed();
#ifdef __CUDACC__
    auto stream = static_cast<cudaStream_t>(ws.stream);
    const auto codes = ring.codes(0,0);
    const auto scales = reinterpret_cast<const float*>(codes+layout.planes*layout.physical()*D);
    if (split_partial) {
        if (!q_gain || !k_gain) return false;
        auto retired = reinterpret_cast<uint32_t*>(split_partial+n_query*32*kv_parts*part_width);
        if (!prepared) {
            prepare_block_fast<<<dim3(12,n_query),32,0,stream>>>(q,k,v,cut,inv_freq,params,q_gain,k_gain,retired);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
        attend_gqa_split_kernel<<<dim3(8,kv_parts),32*n_query,0,stream>>>(
            layout,codes,scales,cut,layer,n_query,q,k,v,split_partial,params,out,retired);
        return cudaGetLastError() == cudaSuccess;
    }
    prepare_block_batched<<<dim3(12,n_query),32,0,stream>>>(q,k,v,cut,inv_freq,params);
    if (cudaGetLastError() != cudaSuccess) return false;
    attend_kernel<<<n_query*8,32,0,stream>>>(layout,codes,scales,cut,layer,n_query,q,k,v,out,params);
    return cudaGetLastError() == cudaSuccess;
#else
    (void)ws;
    for (unsigned r = 0; r < n_query; ++r) {
        DraftRope phase(cut+r,theta);
        for (unsigned h = 0; h < 48; ++h) {
            float* p = h < 32 ? q+r*Q+h*D : h < 40 ? k+r*K+(h-32)*D : v+r*K+(h-40)*D;
            if (h < 40) phase.apply(p);
            quant::rht_kv::rotate<D>(p);
        }
    }
    for (unsigned h = 0; h < n_query*32; ++h) {
        unsigned group = h%32/4, plane = 2*(layer*8+group);
        float maximum = -INFINITY, mass = 0;
        auto y = out+h*D;
        std::fill_n(y,D,0.f);
        for (unsigned i = 0; i < ring.size()+n_query; ++i) {
            bool cached = i < ring.size();
            auto pos = cached ? ring.position(i,cut) : 0;
            unsigned off = cached ? 0 : (i-ring.size())*K+group*D;
            float dot = 0;
            for (unsigned j = 0; j < D; ++j) {
                float key = cached ? ring.codes(plane,pos)[j]*ring.scale(plane,pos) : k[off+j];
                dot += q[h*D+j]*key;
            }
            dot /= std::sqrt(float(D));
            float next = std::max(maximum,dot), a = std::exp(maximum-next), b = std::exp(dot-next);
            mass = mass*a+b;
            for (unsigned j = 0; j < D; ++j) {
                float value = cached ? ring.codes(plane+1,pos)[j]*ring.scale(plane+1,pos) : v[off+j];
                y[j] = a*y[j]+b*value;
            }
            maximum = next;
        }
        for (unsigned j = 0; j < D; ++j) y[j] /= mass;
        quant::rht_kv::inverse<D>(y);
    }
    return true;
#endif
}

struct Best {
    float score;
    unsigned id;
    HDLAB_HD void take(float x,unsigned i) {
        if (x > score || (x == score && i < id)) { score = x; id = i; }
    }
};
struct Sample {
    Scalars w1, w2, weight, bias;
    const float *hidden, *base;
    int32_t* ids;
    float* confidence;
    unsigned root, step, sample_off;
    const ProposeParams* params{};
    DraftProposal* proposals{};
    HDLAB_HD unsigned previous() const {
        return step ? unsigned(ids[step-1]) : (params ? params->root : root);
    }
    HDLAB_HD float feature(unsigned j,unsigned prev) const {
        return j < H ? hidden[(step+sample_off)*H+j] : w1[prev*M+j-H];
    }
};
HDLAB_HD void finish_proposal(Sample s,unsigned step,const Best* top,unsigned size,double* mass) {
    const auto& p = *s.params;
    auto& q = s.proposals[step];
    q = {};
    double total = 0;
    for (unsigned i = 0; i < size; ++i) {
        const double weight = ::exp((double(top[i].score)-top[0].score)/p.draft_temp);
        if (!weight) continue;
        mass[q.count] = weight;
        q.ids[q.count++] = int32_t(top[i].id);
        total += weight;
    }
    const double u = uniform_word(philox_word(p.draft_seed ^ draft_seed_tag,p.draft_rng_offset+step));
    double cumulative = 0;
    unsigned chosen = q.count-1;
    for (unsigned i = 0; i < q.count; ++i) {
        cumulative += mass[i];
        if (u*total < cumulative && i < chosen) chosen = i;
        q.probs[i] = float(mass[i]/total);
    }
    q.chosen_id = q.ids[chosen];
    q.chosen_prob = q.probs[chosen];
    s.ids[step] = q.chosen_id;
    s.confidence[step] = logf(fmaxf(q.chosen_prob,1e-30f));
}
#ifdef __CUDACC__
__device__ __forceinline__ Best best_warp(Best x) {
#pragma unroll
    for (unsigned d = 16; d; d /= 2)
        x.take(__shfl_xor_sync(0xffffffff,x.score,d),__shfl_xor_sync(0xffffffff,x.id,d));
    return x;
}
// Four warps score 128 words. Reuse the idle MMA lease for partial winners.
static __global__ void markov_kernel(Sample s,Best* winners,unsigned words) {
    __shared__ float embed[M];
    __shared__ Best local[4];
    unsigned t = threadIdx.x, lane = t%32, warp = t/32, prev = s.previous();
    embed[t] = s.w1[prev*M+t];
    embed[t+128] = s.w1[prev*M+t+128];
    __syncthreads();
    Best best{-INFINITY,0};
    const unsigned first = blockIdx.x*128+warp, end = min((blockIdx.x+1)*128,words);
    if (s.w2.type == Dtype::Bf16 && (uintptr_t(s.w2.data)&15) == 0) {
        float e[8];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) e[k] = embed[lane*8+k];
        for (unsigned i = first; i < end; i += 4) {
            const uint4 wv = reinterpret_cast<const uint4*>(s.w2.data)[i*32+lane];
            const uint32_t pairs[4] = {wv.x,wv.y,wv.z,wv.w};
            float dot = 0;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                dot = fmaf(e[2*k],quant::from_bf16(uint16_t(pairs[k])),dot);
                dot = fmaf(e[2*k+1],quant::from_bf16(uint16_t(pairs[k]>>16)),dot);
            }
            dot = warp_reduce(dot);
            if (!lane) best.take(s.base[s.step*words+i]+dot,i);
        }
    } else {
        for (unsigned i = first; i < end; i += 4) {
            float dot = 0;
#pragma unroll
            for (unsigned j = lane; j < M; j += 32) dot = fmaf(embed[j],s.w2[i*M+j],dot);
            best.take(s.base[s.step*words+i]+warp_reduce(dot),i);
        }
    }
    if (!lane) local[warp] = best;
    __syncthreads();
    if (!warp) {
        best = best_warp(local[lane%4]);
        if (!lane) winners[blockIdx.x] = best;
    }
}
static __global__ void select_kernel(Sample s,const Best* winners,unsigned count) {
    __shared__ Best local[4];
    __shared__ float partial[4];
    unsigned t = threadIdx.x, prev = s.previous();
    float sum = 0;
    for (unsigned j = t; j < H+M; j += 128) sum = fmaf(s.feature(j,prev),s.weight[j],sum);
    float score = block_reduce(sum,partial);
    Best best{-INFINITY,0};
    for (unsigned i = t; i < count; i += 128) best.take(winners[i].score,winners[i].id);
    best = best_warp(best);
    if (!(t%32)) local[t/32] = best;
    __syncthreads();
    if (t < 32) {
        best = best_warp(local[t%4]);
        if (!t) {
            s.ids[s.step] = int32_t(best.id);
            s.confidence[s.step] = sigmoid(score+s.bias[0]);
        }
    }
}

// Select the exact top 512 base logits. Fast approximates the corrected
// argmax: a sufficiently large Markov residual can promote an excluded row.
constexpr unsigned shortlist = 512, shards = 32;
struct TopKRow {
    Best candidates[shortlist];
    unsigned written;
};
static_assert(V/shards+shards-1 <= 256*32 && shards*shortlist == 512*32 && (B-1)*sizeof(TopKRow) <= mma_bytes(0));

__device__ __forceinline__ unsigned logit_key(float x) {
    const unsigned u = x == 0.f ? 0u : quant::bits(x);
    return u ^ (u >> 31 ? ~0u : 0x80000000u);
}

__device__ __forceinline__ unsigned inclusive_scan(unsigned x) {
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned y = __shfl_up_sync(0xffffffff,x,d);
        if (threadIdx.x%32 >= d) x += y;
    }
    return x;
}

// Each warp owns a contiguous run of IDs. Keep the logits in
// registers through all four radix digits, then compact in ID order.
// The merge thus sees ties in exactly the same order as the original row.
template<bool Merge,unsigned Items>
__device__ __forceinline__ void select_shard(float* logits,unsigned words,unsigned parts,
                                           TopKRow* rows,unsigned count) {
    __shared__ unsigned hist[8][256], sums[16], cutoff, remaining;
    const unsigned t = threadIdx.x, warp = t/32, lane = t%32;
    // Equal strides keep the merge address arithmetic simple. The last
    // shard takes the remainder (at most 31 additional logits).
    const unsigned stride = words/parts;
    const unsigned begin = Merge ? 0 : stride*blockIdx.x;
    const unsigned size = Merge ? parts*shortlist :
                          blockIdx.x+1 == parts ? words-begin : stride;
    float* base = logits+blockIdx.y*words;
    float* chunk = base+begin;
    float scores[Items];
    unsigned keys[Items];
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        const unsigned i = warp*Items*32+j*32+lane;
        float x = 0;
        if (i < size) {
            if constexpr (Merge) x = base[stride*(i/shortlist)+i%shortlist];
            else x = chunk[i];
        }
        scores[j] = x;
        keys[j] = i < size ? logit_key(x) : 0;
    }

    unsigned prefix = 0, rank = count;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (unsigned i = t; i < 8*256; i += blockDim.x) hist[i/256][i%256] = 0;
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < Items; ++j) {
            const unsigned key = keys[j];
            if ((key & (0xffffff00u << shift)) == prefix)
                atomicAdd(&hist[warp%8][(key>>shift)&255],1u);
        }
        __syncthreads();
        unsigned freq = 0, total = 0;
        if (t < 256) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) freq += hist[i][255-t];
            total = inclusive_scan(freq);
            if (lane == 31) sums[warp] = total;
        }
        __syncthreads();
        if (t < 256) {
            const unsigned end = inclusive_scan(sums[lane%8]);
            const unsigned before = __shfl_sync(0xffffffff,end,warp)-sums[warp]+total-freq;
            if (before < rank && rank <= before+freq) {
                cutoff = prefix | ((255-t)<<shift);
                remaining = rank-before;
            }
        }
        __syncthreads();
        prefix = cutoff;
        rank = remaining;
    }

    // Pack counts above the cutoff and equal to it in separate 16-bit
    // fields. Even an all-equal merge has at most 16384 entries.
    unsigned counts = 0;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j)
        counts += unsigned(keys[j] > prefix) + (unsigned(keys[j] == prefix)<<16);
    counts = __reduce_add_sync(0xffffffff,counts);
    if (!lane) sums[warp] = counts;
    __syncthreads();
    const unsigned end = inclusive_scan(sums[lane%(blockDim.x/32)]);
    unsigned before = __shfl_sync(0xffffffff,end,warp)-counts;
    TopKRow& row = rows[blockIdx.y];
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        const unsigned greater = __ballot_sync(0xffffffff,keys[j] > prefix);
        const unsigned ties = __ballot_sync(0xffffffff,keys[j] == prefix);
        const unsigned lower = (1u<<lane)-1;
        const unsigned tied = (before>>16)+__popc(ties&lower);
        const unsigned slot = (before&65535)+__popc(greater&lower)+min(rank,tied);
        if (keys[j] > prefix || (keys[j] == prefix && tied < rank)) {
            const unsigned i = warp*Items*32+j*32+lane;
            if constexpr (Merge) {
                const unsigned src = stride*(i/shortlist)+i%shortlist;
                row.candidates[slot] = {scores[j],quant::bits(base[src+shortlist])};
            } else if (parts == 1) {
                row.candidates[slot] = {scores[j],i};
            } else {
                // All input loads precede the histogram barriers. Reuse the
                // consumed logit chunk for 512 scores followed by their IDs.
                chunk[slot] = scores[j];
                chunk[slot+shortlist] = quant::as_float(begin+i);
            }
        }
        before += __popc(greater)+(__popc(ties)<<16);
    }
    if (!t && (Merge || parts == 1)) row.written = count;
}

constexpr unsigned markov_ctas = 64;
constexpr unsigned markov_step_warps = 4;
constexpr unsigned markov_step_threads = markov_step_warps*32;
static_assert(shortlist == markov_ctas*markov_step_warps*2 && H%128 == 0 && M%128 == 0);

// Placed inside the idle tail of s.mma (past TopKRow and shard_counts).
// Zero extra fixed VRAM; arrival counters and early-stop flag are cleared by
// Stage 1 (compact_topk / topk_batched_kernel<false>) before step 0 launches.
struct MarkovScratch {
    unsigned done[B-1];
    unsigned stopped;
    unsigned pad;
    Best partial[B-1][markov_ctas];
    float corrected[shortlist];
    TokenRing<8> history;
};
constexpr unsigned markov_scratch_offset = 32832;

// Cleared by head_quantize, outside both the input rotation and TopKRow.
static_assert((B-1)*(H+8) <= 32768u && (B-1)*sizeof(TopKRow) <= 32768u &&
              32768u+4*(B-1) <= markov_scratch_offset &&
              markov_scratch_offset%64 == 0 &&
              markov_scratch_offset+sizeof(MarkovScratch) <= mma_bytes(0));
__device__ __forceinline__ unsigned* shard_counts(void* scratch) {
    constexpr unsigned offset = 32768;
    return reinterpret_cast<unsigned*>(static_cast<char*>(scratch)+offset);
}

template<bool Merge>
static __global__ void topk_batched_kernel(float* logits,unsigned words,unsigned parts,
                                           TopKRow* rows,unsigned count,const ProposeParams* params,
                                           MarkovScratch* ms = nullptr) {
    if (params && params->skip) return;
    if constexpr (!Merge) {
        if (ms && !blockIdx.x && !blockIdx.y) {
            if (threadIdx.x < B-1) ms->done[threadIdx.x] = 0;
            else if (threadIdx.x == B-1) ms->stopped = 0;
        }
    }
    select_shard<Merge,32>(logits,words,parts,rows,count);
}

static __global__ __launch_bounds__(512)
void compact_topk(float* logits,TopKRow* rows,const ProposeParams* params,MarkovScratch* ms) {
    if (params && params->skip) return;
    if (ms && !blockIdx.x && !blockIdx.y) {
        if (threadIdx.x < B-1) ms->done[threadIdx.x] = 0;
        else if (threadIdx.x == B-1) ms->stopped = 0;
    }
    // Sixteen disjoint shards per token, eight logits per thread.
    // The last CTA merges in shard order, preserving global ID ties.
    __shared__ unsigned last;
    select_shard<false,8>(logits,65536,16,rows,shortlist);
    if (fitq10::sm80::arrive(shard_counts(rows)+blockIdx.y,16,last))
        select_shard<true,16>(logits,65536,16,rows,shortlist);
}

// Warp zero owns selection. Cache full vocabulary IDs and masked scores
// once, then remove every copy of the selected ID after each reduction.
__device__ __forceinline__ void sample_dspark_top16(Sample s,const TopKRow& row,
        const float* corrected,unsigned step,unsigned count,FastOptions opt) {
    if (threadIdx.x >= 32) return;
    __shared__ Best candidates[shortlist], top[16];
    const auto& p = *s.params;
    const unsigned lane = threadIdx.x;
    for (unsigned i = lane; i < count; i += 32) {
        const unsigned id = opt.full(row.candidates[i].id);
        float score = corrected[i];
        for (unsigned j = 0; j < p.stop_count; ++j)
            if (id == unsigned(p.stops[j])) score = -INFINITY;
        candidates[i] = {isfinite(score) ? score : -INFINITY,id};
    }
    unsigned size = 0;
#pragma unroll 1
    for (; size < 16; ++size) {
        Best best{-INFINITY,UINT32_MAX};
        for (unsigned i = lane; i < count; i += 32)
            best.take(candidates[i].score,candidates[i].id);
        best = best_warp(best);
        if (best.score == -INFINITY) break;
        if (!lane) top[size] = best;
        for (unsigned i = lane; i < count; i += 32)
            if (candidates[i].id == best.id) candidates[i].score = -INFINITY;
    }
    if (lane) return;
    // As in DFlash, an all-terminal shortlist ends the worker's chain.
    if (!size) top[size++] = {0,opt.full(row.candidates[0].id)};
    __shared__ double mass[16];
    finish_proposal(s,step,top,size,mass);
}

constexpr unsigned markov_warps = 16;
constexpr unsigned sample_threads = (markov_warps+4)*32;
static_assert(H%128 == 0 && M%128 == 0 && sample_threads >= M);
template<unsigned Warps>
__device__ __forceinline__ void rerank(Sample s,const TopKRow* rows,unsigned count,FastOptions opt) {
    __shared__ TokenRing<8> history;
    __shared__ float corrected[shortlist], masses[sample_threads/32];
    __shared__ int next;

    __shared__ float embed[M], partial[4];
    __shared__ Best local[Warps];
    const unsigned t = threadIdx.x, lane = t%32, warp = t/32;
    const bool stochastic = s.params && s.params->draft_temp > 0.f;
    unsigned prev = s.previous();
    if (!stochastic && !t && opt.recycle) {
        history.reset();
        history.push(int32_t(prev));
    }
#pragma unroll 1
    for (unsigned step = 0; step < B-1; ++step) {
        for (unsigned i = t; i < M; i += blockDim.x) embed[i] = s.w1[prev*M+i];
        __syncthreads();
        // Four dedicated warps preserve select_kernel's summation order
        // while the other warps score the shortlist for the same token.
        if (Warps == 4 || warp >= Warps) {
            float sum = 0;
            const unsigned offset = t%128;
#pragma unroll 4
            for (unsigned j = offset; j < H; j += 128)
                sum = fmaf(s.hidden[(step+s.sample_off)*H+j],s.weight[j],sum);
#pragma unroll
            for (unsigned j = offset; j < M; j += 128)
                sum = fmaf(embed[j],s.weight[H+j],sum);
            sum = warp_reduce(sum);
            if (!lane) partial[warp%4] = sum;
        }
        if (warp < Warps) {
            Best best{-INFINITY,0};
            const bool packed_rows = s.w2.type == Dtype::Bf16 && !(uintptr_t(s.w2.data)&15);
#pragma unroll 2
            for (unsigned i = warp; i < count; i += Warps) {
                Best cand = rows[step].candidates[i];
                cand.id = opt.full(cand.id);
                float dot = 0;
                if (packed_rows) {
                    const uint4 w = reinterpret_cast<const uint4*>(s.w2.data)[cand.id*32+lane];
                    const unsigned pairs[] = {w.x,w.y,w.z,w.w};
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j)
                        dot = fmaf(embed[lane*8+j],quant::from_bf16(uint16_t(pairs[j/2]>>(16*(j%2)))),dot);
                } else {
#pragma unroll
                    for (unsigned j = lane; j < M; j += 32) dot = fmaf(embed[j],s.w2[cand.id*M+j],dot);
                }
                const float score = cand.score+warp_reduce(dot);
                if (!lane && (stochastic || opt.cut || opt.recycle)) corrected[i] = score;
                best.take(score,cand.id);
            }
            if (!lane) local[warp] = best;
        }
        __syncthreads();
        if (stochastic) {
            sample_dspark_top16(s,rows[step],corrected,step,count,opt);
            __syncthreads();
            prev = unsigned(s.ids[step]);
            continue;
        }
        if (!warp) {
            const float score = warp_reduce<false,4>(partial[lane%4]);
            if (!lane) s.confidence[step] = sigmoid(score+s.bias[0]);
        }
        const Best winner = best_warp(local[lane%Warps]);
        prev = winner.id;
        if (opt.cut || opt.recycle) {
            // Normalise over the same Markov-corrected shortlist used for sampling.
            float mass = 0;
            for (unsigned i = t; i < count; i += blockDim.x)
                mass += __expf(corrected[i]-winner.score);
            mass = warp_reduce(mass);
            if (!lane) masses[warp] = mass;
            __syncthreads();
            if (!t) {
                float total = 0;
                for (unsigned i = 0; i < blockDim.x; i += 32) total += masses[i/32];
                const float probability = 1.f/total;
                next = history.choose(int(prev),probability,opt.cut,opt.recycle);
                if (next < 0) {
                    // The driver accepts confidence >= threshold, including zero.
                    for (unsigned i = step; i < B-1; ++i) {
                        s.ids[i] = 0;
                        s.confidence[i] = -1.f;
                    }
                }
            }
            __syncthreads();
            if (next < 0) return;
            prev = unsigned(next);
        }
        if (!t) s.ids[step] = int32_t(prev);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
static __global__ __launch_bounds__(sample_threads, 1)
#else
static __global__ __launch_bounds__(sample_threads)
#endif
void markov_topk_fused_kernel(Sample s,const TopKRow* rows,unsigned count,FastOptions opt) {
    if (s.params && s.params->skip) return;
    rerank<markov_warps>(s,rows,count,opt);
}

// Parallel per-step Markov rerank across 64 CTAs (256 warps, 2 shortlist rows per warp).
// The last arriving CTA reduces the 64 partial winners, evaluates confidence in the exact
// 4-warp summation order of rerank<16>, and applies optional confidence cut / recycling
// using the exact 16-warp softmax mass order. Zero grid.sync(), CUDA Graph replay-safe.
static __global__ __launch_bounds__(markov_step_threads)
void markov_step_kernel(Sample s,const TopKRow* rows,MarkovScratch* ms,
                        unsigned step,unsigned count,FastOptions opt) {
    if (s.params && s.params->skip) return;
    const bool stochastic = s.params && s.params->draft_temp > 0.f;
    if (!stochastic && step && ms->stopped) return;
    __shared__ Best local[markov_step_warps];
    __shared__ float embed[M];
    __shared__ float partial[4];
    __shared__ float masses[16];
    __shared__ unsigned last;
    const unsigned t = threadIdx.x, lane = t&31u, warp = t>>5;
    const unsigned prev = step ? unsigned(s.ids[step-1]) : (s.params ? s.params->root : s.root);

    const bool packed_w1 = s.w1.type == Dtype::Bf16 && !(uintptr_t(s.w1.data)&15u);
    const bool packed_w2 = s.w2.type == Dtype::Bf16 && !(uintptr_t(s.w2.data)&15u);
    float e[8];
    if (packed_w1 && packed_w2) {
        const uint4 ev = reinterpret_cast<const uint4*>(s.w1.data)[uint64_t(prev)*32+lane];
        const unsigned ep[4] = {ev.x,ev.y,ev.z,ev.w};
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            e[2*j] = quant::as_float(ep[j]<<16);
            e[2*j+1] = quant::as_float(ep[j]&0xffff0000u);
        }
    } else {
        for (unsigned i = t; i < M; i += markov_step_threads)
            embed[i] = s.w1[uint64_t(prev)*M+i];
        __syncthreads();
        if (packed_w2) {
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) e[j] = embed[lane*8+j];
        }
    }

    const unsigned base = blockIdx.x*(markov_step_warps*2)+warp;
    const unsigned i0 = base, i1 = base+markov_step_warps;
    Best best{-INFINITY,0};
    if (packed_w2) {
        Best c0{}, c1{};
        uint4 w0{}, w1{};
        const auto* w2_u4 = reinterpret_cast<const uint4*>(s.w2.data);
        if (i0 < count) {
            c0 = rows[step].candidates[i0];
            c0.id = opt.full(c0.id);
            w0 = w2_u4[uint64_t(c0.id)*32+lane];
        }
        if (i1 < count) {
            c1 = rows[step].candidates[i1];
            c1.id = opt.full(c1.id);
            w1 = w2_u4[uint64_t(c1.id)*32+lane];
        }
        if (i0 < count) {
            const unsigned p0[4] = {w0.x,w0.y,w0.z,w0.w};
            float dot = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                dot = fmaf(e[2*j],quant::as_float(p0[j]<<16),dot);
                dot = fmaf(e[2*j+1],quant::as_float(p0[j]&0xffff0000u),dot);
            }
            const float score = c0.score+warp_reduce(dot);
            if (!lane && (stochastic || opt.cut || opt.recycle)) ms->corrected[i0] = score;
            best.take(score,c0.id);
        }
        if (i1 < count) {
            const unsigned p1[4] = {w1.x,w1.y,w1.z,w1.w};
            float dot = 0;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                dot = fmaf(e[2*j],quant::as_float(p1[j]<<16),dot);
                dot = fmaf(e[2*j+1],quant::as_float(p1[j]&0xffff0000u),dot);
            }
            const float score = c1.score+warp_reduce(dot);
            if (!lane && (stochastic || opt.cut || opt.recycle)) ms->corrected[i1] = score;
            best.take(score,c1.id);
        }
    } else {
        for (unsigned k = 0; k < 2; ++k) {
            const unsigned i = k ? i1 : i0;
            if (i >= count) continue;
            Best cand = rows[step].candidates[i];
            cand.id = opt.full(cand.id);
            float dot = 0;
#pragma unroll
            for (unsigned j = lane; j < M; j += 32)
                dot = fmaf(embed[j],s.w2[uint64_t(cand.id)*M+j],dot);
            const float score = cand.score+warp_reduce(dot);
            if (!lane && (stochastic || opt.cut || opt.recycle)) ms->corrected[i] = score;
            best.take(score,cand.id);
        }
    }

    if (!lane) local[warp] = best;
    __syncthreads();
    if (!warp) {
        best = best_warp(local[lane%markov_step_warps]);
        if (!lane) ms->partial[step][blockIdx.x] = best;
    }

    if (!fitq10::sm80::arrive(&ms->done[step],markov_ctas,last)) return;
    if (stochastic) {
        sample_dspark_top16(s,rows[step],ms->corrected,step,count,opt);
        return;
    }

    if (packed_w1 && packed_w2) {
        if (!warp) {
            const uint4 ev = reinterpret_cast<const uint4*>(s.w1.data)[uint64_t(prev)*32+lane];
            const unsigned ep[4] = {ev.x,ev.y,ev.z,ev.w};
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                embed[lane*8+2*j] = quant::as_float(ep[j]<<16);
                embed[lane*8+2*j+1] = quant::as_float(ep[j]&0xffff0000u);
            }
        }
        __syncthreads();
    }
    {
        float sum = 0;
#pragma unroll 4
        for (unsigned j = t; j < H; j += 128)
            sum = fmaf(s.hidden[(step+s.sample_off)*H+j],s.weight[j],sum);
#pragma unroll
        for (unsigned j = t; j < M; j += 128)
            sum = fmaf(embed[j],s.weight[H+j],sum);
        sum = warp_reduce(sum);
        if (!lane) partial[warp] = sum;
    }
    static_assert(markov_ctas == 64);
    if (warp < 2) {
        const Best b = best_warp(ms->partial[step][t]);
        if (!lane) local[warp] = b;
    }
    __syncthreads();
    const Best winner = best_warp(local[lane&1u]);
    float conf = 0.f;
    if (!warp) {
        const float score = warp_reduce<false,4>(partial[lane%4]);
        conf = sigmoid(score+s.bias[0]);
    }
    if (opt.cut || opt.recycle) {
#pragma unroll
        for (unsigned w = warp; w < 16; w += markov_step_warps) {
            const unsigned idx = w*32+lane;
            const float m = warp_reduce(idx < count ? __expf(ms->corrected[idx]-winner.score) : 0.f);
            if (!lane) masses[w] = m;
        }
        __syncthreads();
        if (!t) {
            if (!step) {
                ms->history.reset();
                if (opt.recycle) ms->history.push(int32_t(prev));
            }
            float total = 0;
#pragma unroll
            for (unsigned w = 0; w < 16; ++w) total += masses[w];
            const float probability = 1.f/total;
            const int next = ms->history.choose(int(winner.id),probability,opt.cut,opt.recycle);
            if (next < 0) {
                ms->stopped = 1;
                for (unsigned i = step; i < B-1; ++i) {
                    s.ids[i] = 0;
                    s.confidence[i] = -1.f;
                }
            } else {
                s.ids[step] = int32_t(next);
                s.confidence[step] = conf;
            }
        }
    } else if (!t) {
        s.ids[step] = int32_t(winner.id);
        s.confidence[step] = conf;
    }
}

#include "qwen38_dspark_mega.cuh"
#endif

inline bool sample_block(const Weights& w,DSparkScratch& s,unsigned root,unsigned words = V,
                         unsigned sample_off = 0,const ProposeParams* params = nullptr,
                         [[maybe_unused]] fitq10::Mode mode = fitq10::Mode::Strict,
                         [[maybe_unused]] bool compact = false) {
    if (root >= (mode == fitq10::Mode::Fast && w.fc.fast.ids ? V : words) || words > V || sample_off > 1 || !w.markov_w1 || !w.markov_w2 ||
        !w.confidence_weight || !w.confidence_bias) return false;
    Sample a{w.markov_w1,w.markov_w2,w.confidence_weight,w.confidence_bias,
             s.head_hidden,s.base_logits,s.candidates,s.confidence,root,0,sample_off,params,s.proposals};
#ifdef __CUDACC__
    if (mode == fitq10::Mode::Fast || params) {
        if (!s.mma.data || s.mma.bytes < (B-1)*sizeof(TopKRow)) return false;
        auto rows = static_cast<TopKRow*>(s.mma.data);
        auto stream = static_cast<cudaStream_t>(s.mma.stream);
        const unsigned count = std::min(words,shortlist);
        // Shards need room for both scores and IDs in the consumed
        // logits. Small vocabularies write the final row directly.
        const unsigned parts = std::clamp(words/(2*shortlist),1u,shards);
        const bool parallel_markov = !(uintptr_t(s.mma.data)&7u) && s.mma.bytes >= markov_scratch_offset+sizeof(MarkovScratch);
        MarkovScratch* ms = parallel_markov ? reinterpret_cast<MarkovScratch*>(
            static_cast<char*>(s.mma.data)+markov_scratch_offset) : nullptr;
        if (compact && words == 65536) {
            compact_topk<<<dim3(16,B-1),512,0,stream>>>(s.base_logits,rows,params,ms);
            if (cudaGetLastError() != cudaSuccess) return false;
        } else {
            topk_batched_kernel<false><<<dim3(parts,B-1),256,0,stream>>>(s.base_logits,words,parts,rows,count,params,ms);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (parts > 1) {
                topk_batched_kernel<true><<<dim3(1,B-1),512,0,stream>>>(s.base_logits,words,parts,rows,count,params);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
        }
        if (parallel_markov) {
            for (unsigned step = 0; step < B-1; ++step) {
                markov_step_kernel<<<markov_ctas,markov_step_threads,0,stream>>>(
                    a,rows,ms,step,count,w.fc.fast);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            return true;
        }
        markov_topk_fused_kernel<<<1,sample_threads,0,stream>>>(a,rows,count,w.fc.fast);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
#ifndef __CUDACC__
    const auto opt = mode == fitq10::Mode::Fast ? w.fc.fast : FastOptions{};
    TokenRing<8> history{};
    history.push(int32_t(a.previous()));
#endif
    for (; a.step < B-1; ++a.step) {
#ifdef __CUDACC__
        const unsigned chunks = (words+127)/128;
        auto winners = static_cast<Best*>(s.mma.data);
        static_assert(((V+127)/128)*sizeof(Best) <= mma_bytes(0));
        auto stream = static_cast<cudaStream_t>(s.mma.stream);
        markov_kernel<<<chunks,128,0,stream>>>(a,winners,words);
        if (cudaGetLastError() != cudaSuccess) return false;
        select_kernel<<<1,128,0,stream>>>(a,winners,chunks);
        if (cudaGetLastError() != cudaSuccess) return false;
#else
        unsigned prev = a.previous();
        if (params && params->draft_temp > 0) {
            // Host reference uses the full vocabulary and the same proposal law.
            Best top[16]{};
            unsigned size = 0;
            for (unsigned i = 0; i < words; ++i) {
                const auto id = opt.full(i);
                if (std::find(params->stops,params->stops+params->stop_count,int32_t(id)) !=
                    params->stops+params->stop_count) continue;
                float dot = 0;
                for (unsigned j = 0; j < M; ++j) dot = std::fma(a.w1[prev*M+j],a.w2[id*M+j],dot);
                Best item{a.base[a.step*words+i]+dot,id};
                if (!std::isfinite(item.score)) continue;
                for (unsigned j = 0; j < size; ++j)
                    if (item.score > top[j].score || (item.score == top[j].score && item.id < top[j].id))
                        std::swap(item,top[j]);
                if (size < 16) top[size++] = item;
            }
            if (!size) top[size++] = {0,opt.full(0)};
            double mass[16];
            finish_proposal(a,a.step,top,size,mass);
            continue;
        }
        Best best{-INFINITY,0};
        float mass = 0;
        for (unsigned i = 0; i < words; ++i) {
            const unsigned id = opt.full(i);
            float dot = 0;
            for (unsigned j = 0; j < M; ++j) dot = std::fma(a.w1[prev*M+j],a.w2[id*M+j],dot);
            const float score = a.base[a.step*words+i]+dot;
            if (opt.cut || opt.recycle) {
                const float peak = std::max(best.score,score);
                mass = mass*std::exp(best.score-peak)+std::exp(score-peak);
            }
            best.take(score,id);
        }
        if (opt.cut || opt.recycle) {
            const int id = history.choose(int(best.id),1.f/mass,opt.cut,opt.recycle);
            if (id < 0) {
                std::fill_n(a.ids+a.step,B-1-a.step,0);
                std::fill_n(a.confidence+a.step,B-1-a.step,-1.f);
                break;
            }
            best.id = unsigned(id);
        }
        float sum = 0;
        for (unsigned j = 0; j < H+M; ++j) sum = std::fma(a.feature(j,prev),a.weight[j],sum);
        a.ids[a.step] = int32_t(best.id);
        a.confidence[a.step] = sigmoid(sum+a.bias[0]);
#endif
    }
    return true;
}

// Results remain in the caller's lease, ordered on its stream. The ring is
// read-only and must be bound with the supplied layout before submission.
template<class Linear = Project>
inline bool propose_block(const Weights& w,DSparkScratch& s,const DraftRing& ring,
                          DraftLayout layout,unsigned root,unsigned n_query = B-1,
                          unsigned sample_off = 0,Linear linear = {},Workspace mma_ws = {},
                          fitq10::Mode mode = fitq10::Mode::Strict,const ProposeParams* params = nullptr) {
    if (!s.mma.data || !w.embedding || root >= V || ring.end() != ring.committed() ||
        sample_off > 1 || n_query < (B-1)+sample_off || n_query > B) return false;
    const auto ws = s.mma;
    if (!mma_ws.data) mma_ws = ws;
    mma_ws.stream = ws.stream;
    struct Output { const Weight& weight; float* dst; unsigned width; };
    auto project = [&](float* input,unsigned n,unsigned in,std::initializer_list<Output> outputs) {
        if constexpr (std::is_same_v<Linear,ProjectFused>) {
            std::array<ProjectFused::Output,3> batch;
            if (outputs.size() > batch.size()) return false;
            unsigned i = 0;
            for (auto [weight,dst,width] : outputs) {
                if (weight.layout.rows != width) return false;
                batch[i++] = {&weight,dst};
            }
            return linear.batch(mma_ws,mode,input,n,in,{batch.data(),i});
        } else {
            for (auto [weight,dst,width] : outputs)
                if (!linear(ws,weight,input,dst,n,in,width)) return false;
            return true;
        }
    };
    auto x = s.head_hidden, norm = s.base_logits, update = norm+n_query*H;
    auto q = update+n_query*H, k = q+n_query*Q, v = k+n_query*K, attn = v+n_query*K;
    const EmbedBlock embedding{w.embedding,x,root,params};
#ifdef __CUDACC__
    // Keep both fused norm launches inside Fast. Strict uses separate residual and RMS passes.
    if (mode == fitq10::Mode::Fast) {
        const auto opt = w.fc.fast;
        const auto gain = w.layer[0].input_layernorm;
        if (!gain) return false;
        proposal_rms_kernel<true><<<n_query,norm_threads,0,static_cast<cudaStream_t>(ws.stream)>>>(
            x,nullptr,norm,gain,embedding);
        if (cudaGetLastError() != cudaSuccess) return false;
        for (unsigned l = 0; l < L; ++l) {
            const auto& a = w.layer[l];
            const unsigned ff = a.gate.layout.rows;
            if (!ff || ff > 65535 || mma_bytes(ff) > mma_ws.bytes) return false;
            auto gate = q, up = gate+n_query*ff;
            constexpr bool use_mega = false;
            if (use_mega && mega::matches(a)) {
                auto partial = attn+n_query*Q;
                auto retired = reinterpret_cast<unsigned*>(partial+n_query*32*kv_parts*part_width);
                if (!mega::project<H,3,8>(s,n_query,norm,{{a.q,a.k,a.v},{q,k,v},a.q_norm,a.k_norm,
                                                          params,ring.committed(),retired}) ||
                    !attention(ws,ring,layout,l,q,k,v,attn,n_query,params,partial,a.q_norm,a.k_norm,true) ||
                    !mega::project<Q,1,16>(s,n_query,attn,{{a.o},{update},{},{},params}) ||
                    !residual_rms(ws,x,update,norm,n_query,a.post_attention_layernorm,params) ||
                    !mega::project<H,2,4>(s,n_query,norm,{{a.gate,a.up},{gate,up},{},{},params}) ||
                    !mega::project<mega::FF,1,19>(s,n_query,gate,{{a.down},{update},{},{},params})) return false;
            } else if (!project(norm,n_query,H,{{a.q,q,Q},{a.k,k,K},{a.v,v,K}}) ||
                !attention(ws,ring,layout,l,q,k,v,attn,n_query,params,attn+n_query*Q,a.q_norm,a.k_norm) ||
                !project(attn,n_query,Q,{{a.o,update,H}}) ||
                !residual_rms(ws,x,update,norm,n_query,a.post_attention_layernorm,params) ||
                !project(norm,n_query,H,{{a.gate,gate,ff},{a.up,up,ff}}) ||
                !map(ws,n_query,(ff+127)/128*128,SwiGLU{gate,up,ff,params}) ||
                !project(gate,n_query,ff,{{a.down,update,H}})) return false;
            if (l+1 == L && opt.ids) break; // compact_head consumes the final update
            if (!residual_rms(ws,x,update,l+1 == L ? x : norm,n_query,
                              l+1 == L ? w.norm : w.layer[l+1].input_layernorm,params)) return false;
        }
        const bool head_ok = opt.ids ? compact_head(w.lm_head,opt,s,sample_off,n_query,update,w.norm,params) :
            project(x+sample_off*H,B-1,H,{{w.lm_head,s.base_logits,V}});
        return head_ok && sample_block(w,s,root,opt.words,sample_off,params,mode,opt.ids != nullptr);
    }
#endif
    if (!map(ws,n_query,H,embedding)) return false;
    for (unsigned l = 0; l < L; ++l) {
        const auto& a = w.layer[l];
        unsigned ff = a.gate.layout.rows;
        if (!ff || ff > 65535 || mma_bytes(ff) > mma_ws.bytes) return false;
        if (!rms(ws,x,norm,n_query,H,a.input_layernorm) ||
            !project(norm,n_query,H,{{a.q,q,Q},{a.k,k,K},{a.v,v,K}}) || !rms(ws,q,q,n_query*32,D,a.q_norm) ||
            !rms(ws,k,k,n_query*8,D,a.k_norm) || !attention(ws,ring,layout,l,q,k,v,attn,n_query,params,
                mode == fitq10::Mode::Fast ? attn+n_query*Q : nullptr) ||
            !project(attn,n_query,Q,{{a.o,update,H}}) || !map(ws,n_query,H,Residual{x,update}) ||
            !rms(ws,x,norm,n_query,H,a.post_attention_layernorm)) return false;
        auto gate = q, up = gate+n_query*ff;
        if (!project(norm,n_query,H,{{a.gate,gate,ff},{a.up,up,ff}}) ||
            !map(ws,n_query,(ff+127)/128*128,SwiGLU{gate,up,ff,params}) ||
            !project(gate,n_query,ff,{{a.down,update,H}}) || !map(ws,n_query,H,Residual{x,update})) return false;
    }
    return rms(ws,x,x,n_query,H,w.norm) &&
           project(x+sample_off*H,B-1,H,{{w.lm_head,s.base_logits,V}}) &&
           sample_block(w,s,root,V,sample_off,params,mode);
}

inline bool propose_block_fast(const Weights& w,Workspace mma_ws,fitq10::Mode mode,
        DSparkScratch& s,const DraftRing& ring,DraftLayout layout,unsigned root,
        unsigned n_query = B-1,unsigned sample_off = 0) {
    if (mode == fitq10::Mode::Strict)
        return propose_block(w,s,ring,layout,root,n_query,sample_off);
    return propose_block(w,s,ring,layout,root,n_query,sample_off,ProjectFused{s.sms},mma_ws,mode);
}
} // namespace dspark
using dspark::ingest_context_tile;
using dspark::propose_block;
} // namespace hdlab::qwen38
