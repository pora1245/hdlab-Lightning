#ifdef __CUDACC__
#include "core/sampling_parallel.hpp"
#endif
#include "qwen38_sm80.cuh"
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
#include "qwen38_qsa_epilogue.cuh"
#include <algorithm>
#endif
#include "core/router_topk.cuh"
#include "qwen38_dsampler.cuh"
#include "quant/rht_kv/rht_kv.cuh"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>
namespace hdlab::qwen38 {
namespace {
__device__ __forceinline__ void stage_gdn(float tile[][128], const float* src,
                                           unsigned stride, unsigned rows) {
    const unsigned tid = threadIdx.x;
    if (!(reinterpret_cast<uintptr_t>(src) & 15)) {
        const unsigned w = tid/32, col = (tid%32)*4;
        if (w < rows) {
            const float4 v = *reinterpret_cast<const float4*>(src+w*stride+col);
            tile[w][col] = v.x;
            tile[w][col+1] = v.y;
            tile[w][col+2] = v.z;
            tile[w][col+3] = v.w;
        }
    } else {
        for (unsigned w = 0; w < rows; ++w) tile[w][tid] = src[w*stride+tid];
    }
}

// Match Norm::store including the checkpoint's direct gain and sigmoid gate.
// One 128-thread group consumes one complete head in register order.
__device__ __forceinline__ void store_gated(const DeviceGdn& b,unsigned h,unsigned base,
                                            float y,float* partial,bool active = true) {
    const unsigned j = threadIdx.x%128;
    const float ss = warp_reduce(y*y);
    if (active && !(j%32)) partial[j/32] = ss;
    __syncthreads();
    const float sum = warp_reduce<false,4>(active ? partial[j%4] : 0.f);
    const float inv = 1.f/::sqrtf(sum/128+1.e-6f);
    const unsigned idx = b.gated_norm.cols > state_dim ? h*state_dim+j : j;
    if (active) b.out[base+j] = y*inv*b.gated_norm.value(idx)*sigmoid(b.gate_z[base+j]);
    __syncthreads();
}

// Four lanes own one value column. Keep the chain in registers, with
// exactly one state load and one final store. Tree rows share one layer.
// Persistent state alone is reduced precision. Registers, tree scratch and
// the verification journal retain the original FP32 update order.
using StateBF16 = __nv_bfloat16;
template<class State>
constexpr bool compact_state = std::is_same_v<State,StateBF16>;

template<class State>
__device__ __forceinline__ State* layer_state(uint8_t* base,unsigned layer) {
    return reinterpret_cast<State*>(base+rec_offset(layer,compact_state<State>));
}

struct alignas(8) StateQuad { StateBF16 x,y,z,w; };

__device__ __forceinline__ float read_state(float x) { return x; }
__device__ __forceinline__ float read_state(StateBF16 x) { return __bfloat162float(x); }
__device__ __forceinline__ void write_state(float& dst,float x) { dst = x; }
__device__ __forceinline__ void write_state(StateBF16& dst,float x) { dst = __float2bfloat16_rn(x); }

__device__ __forceinline__ float4 read_quad(const StateBF16* p) {
    const auto v = *reinterpret_cast<const StateQuad*>(p);
    return make_float4(read_state(v.x),read_state(v.y),read_state(v.z),read_state(v.w));
}
__device__ __forceinline__ void write_quad(StateBF16* p,float4 v) {
    *reinterpret_cast<StateQuad*>(p) = {__float2bfloat16_rn(v.x),__float2bfloat16_rn(v.y),
                                        __float2bfloat16_rn(v.z),__float2bfloat16_rn(v.w)};
}

template<bool Gated,class State = float>
__global__ void scan_kernel(const __grid_constant__ DeviceGdn b) {
    const unsigned column = (blockIdx.x*blockDim.x+threadIdx.x)/4;
    const unsigned lane = threadIdx.x%4, h = column/b.dim;
    if (h >= b.heads) return;
    const unsigned offset = column*b.dim+lane;
    const unsigned plane = b.heads*b.dim*b.dim;
    auto path = b.replay;
    if (const auto* a = b.device_replay) {
        if (!a->valid || !a->writes || a->writes == a->seq_count) return;
        path = {a->first,a->writes,a->path_bits};
    }
    const bool replay = path.count != 0;
    const unsigned first = b.batch ? (replay ? path.first :
        b.batch[b.sequence_base+blockIdx.y].start) : 0;
    const auto* row = b.batch ? b.batch+first : nullptr;
    if (row && (!row->count || !row->state)) {
        if (!blockIdx.x)
            for (unsigned j = threadIdx.x; j < b.heads*b.dim; j += blockDim.x)
                b.out[first*b.heads*b.dim+j] = 0;
        return;
    }
    const unsigned g = replay ? blockIdx.y : b.layer;
    auto* state = row ? layer_state<State>(row->state,g) : reinterpret_cast<State*>(b.state);
    auto* shadow = row && row->shadow ? layer_state<State>(row->shadow,g) : reinterpret_cast<State*>(b.shadow);
    const bool fork = b.verify_kind == VerifyKind::Tree && !b.path && !replay;
    const unsigned tokens = replay ? path.count : row ? row->count : b.tokens;
    __shared__ union {
        float state[32][129];
        struct { float q[4][128], k[4][128]; } qk;
    } smem;
    // A full CTA owns 32 columns of one head. The scaled test has only 16.
    const bool full = !Gated && state_dim == 128 && b.dim == state_dim && !fork;
    const bool tiled = full && !b.path && !replay && tokens >= 4;
    const unsigned local = threadIdx.x/4, col = (threadIdx.x%32)*4;
    const unsigned base = blockIdx.x*32*state_dim;
    float s[32];
    if (full && !(reinterpret_cast<uintptr_t>(state) & 15)) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = i*4+threadIdx.x/32;
            const auto* ptr = state+base+r*128+col;
            float4 v;
            if constexpr (compact_state<State>) v = read_quad(ptr);
            else v = *reinterpret_cast<const float4*>(ptr);
            smem.state[r][col] = v.x;
            smem.state[r][col+1] = v.y;
            smem.state[r][col+2] = v.z;
            smem.state[r][col+3] = v.w;
        }
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) s[i] = smem.state[local][4*i+lane];
    } else {
#pragma unroll
        for (unsigned i = 0; i < 32; ++i)
            s[i] = 4*i+lane < b.dim ? read_state(state[offset+4*i]) : 0;
    }
    const unsigned stride = row ? channels : b.keys*b.dim;
    const unsigned key_head = h/(b.heads/b.keys)*b.dim;
    for (unsigned step = 0; step < tokens; ++step) {
        const unsigned r = replay ? path.row(step) : b.path ? b.path[step] : first+step;
        const unsigned t = replay ? r+g*b.journal_rows : r;
        const unsigned parent = fork && step ? (row ? b.batch[r].ancestor(b.batch[r].pos-1)-first :
                                                  b.parents[t]) : 0;
        const auto key = t*stride+key_head;
        const auto gate = t*b.heads+h, value = gate*b.dim+column%b.dim;
        const auto vindex = row ? t*channels+h*b.dim+column%b.dim : value;
        // Branch once per step, keeping all 32 unrolled reads in shared memory.
        if (tiled) {
            const unsigned w = step%4;
            if (!w) {
                __syncthreads();
                const unsigned rows = min(4u,tokens-step);
                stage_gdn(smem.qk.k,b.k+key,stride,rows);
                stage_gdn(smem.qk.q,b.q+key,stride,rows);
                __syncthreads();
            }
            float prediction = 0;
#pragma unroll
            for (unsigned i = 0; i < 32; ++i) {
                s[i] *= b.decay[gate];
                prediction += smem.qk.k[w][4*i+lane]*s[i];
            }
            prediction += __shfl_xor_sync(0xffffffffu,prediction,2,4);
            prediction += __shfl_xor_sync(0xffffffffu,prediction,1,4);
            const float delta = b.beta[gate]*(b.v[vindex]-prediction);
            float y = 0;
#pragma unroll
            for (unsigned i = 0; i < 32; ++i) {
                s[i] += delta*smem.qk.k[w][4*i+lane];
                y += smem.qk.q[w][4*i+lane]*s[i];
            }
            y += __shfl_xor_sync(0xffffffffu,y,2,4);
            y += __shfl_xor_sync(0xffffffffu,y,1,4);
            if (!lane) b.out[value] = y;
            continue;
        }
        float prediction = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            const auto j = 4*i+lane;
            if (j < b.dim) {
                if (fork && step) s[i] = b.tree[parent*plane+offset+4*i];
                s[i] *= b.decay[gate];
                prediction += b.k[key+j]*s[i];
            }
        }
        const unsigned mask = __activemask();
        prediction += __shfl_xor_sync(mask,prediction,2,4);
        prediction += __shfl_xor_sync(mask,prediction,1,4);
        const float delta = b.beta[gate]*(b.v[vindex]-prediction);
        float y = 0;
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            const auto j = 4*i+lane;
            if (j < b.dim) {
                s[i] += delta*b.k[key+j];
                if (!b.path && !replay) y += b.q[key+j]*s[i];
                if (fork) b.tree[step*plane+offset+4*i] = s[i];
            }
        }
        if (!b.path && !replay) {
            y += __shfl_xor_sync(mask,y,2,4);
            y += __shfl_xor_sync(mask,y,1,4);
            if constexpr (Gated) {
                if (!lane) smem.qk.q[0][local] = y;
                __syncthreads();
                const bool active = threadIdx.x < 128;
                store_gated(b,h,gate*128,active ? smem.qk.q[0][threadIdx.x] : 0.f,
                            smem.qk.k[0],active);
            } else if (!lane) b.out[value] = y;
        }
    }
    if (fork) return;
    auto* dest = b.verify_kind == VerifyKind::None ? state : shadow;
    if (full && !(reinterpret_cast<uintptr_t>(dest) & 15)) {
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 32; ++i) smem.state[local][4*i+lane] = s[i];
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = i*4+threadIdx.x/32;
            const auto* x = smem.state[r]+col;
            auto* ptr = dest+base+r*128+col;
            const auto v = make_float4(x[0],x[1],x[2],x[3]);
            if constexpr (compact_state<State>) write_quad(ptr,v);
            else *reinterpret_cast<float4*>(ptr) = v;
        }
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < 32; ++i)
        if (4*i+lane < b.dim) write_state(dest[offset+4*i],s[i]);
}

// Keep each contiguous state column live across the chain.
// The packed batch has a different Q/K/V stride from the standalone API.
__device__ __forceinline__ float4 load_four(const float* p) {
    if (!(reinterpret_cast<uintptr_t>(p)&15)) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0],p[1],p[2],p[3]);
}

// A gated CTA owns all 128 columns. Fold the first three warp
// butterfly stages into each lane so the fast dot order stays unchanged.
__device__ __forceinline__ float dot_four(float4 x,float4 y) {
    return (x.x*y.x+x.y*y.y)+(x.z*y.z+x.w*y.w);
}

template<unsigned N>
__device__ __forceinline__ float column_sum(float (&sum)[N]) {
#pragma unroll
    for (unsigned step = N/2; step; step /= 2)
#pragma unroll
        for (unsigned i = 0; i < step; ++i) sum[i] += sum[i+step];
    return warp_reduce<false,32/N>(sum[0]);
}

// A non-gated warp streams adjacent columns of one head. Each lane
// holds the same four rows in every column, sharing K and Q across them.
constexpr unsigned scan_cols = 4, scan_threads = 128;
constexpr unsigned scan_ctas = 128/(scan_cols*(scan_threads/32));
static_assert(128 % (scan_cols*(scan_threads/32)) == 0);

// Packed ordinary decode has one token per sequence, without padding.
// Its directory is the identity, so state, gates and QKV can load in parallel.
std::atomic<int> gdn_l2_bytes{0};
template<bool Stream,class State = float>
__global__ __launch_bounds__(scan_threads,8)
void scan_decode_kernel(const __grid_constant__ DeviceGdn b) {
    static_assert(scan_cols == 4 && scan_cols*sizeof(float) % alignof(float4) == 0 &&
                  128*sizeof(float) % alignof(float4) == 0);
    const unsigned t = blockIdx.y, h = blockIdx.x/scan_ctas, lane = threadIdx.x%32;
    const unsigned col = (blockIdx.x*(scan_threads/32)+threadIdx.x/32)*scan_cols;
    const unsigned key = t*channels+h/(gdn_heads/key_heads)*128+lane*4;
    const unsigned gate = t*gdn_heads+h;
    if (!b.batch[t].count || !b.batch[t].state) {
        if (!lane) *reinterpret_cast<float4*>(b.out+t*gdn_heads*128+col) = {};
        return;
    }
    auto* state = layer_state<State>(b.batch[t].state,b.layer)+col*128+lane*4;
    const float4 k = *reinterpret_cast<const float4*>(b.k+key);
    const float4 q = *reinterpret_cast<const float4*>(b.q+key);
    const float4 v = *reinterpret_cast<const float4*>(b.v+t*channels+col);
    const float decay = b.decay[gate], beta = b.beta[gate];
    const bool aligned = !(uintptr_t(state)&15);
    float4 s[4];
    if constexpr (compact_state<State>) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
#if HDLAB_FAST_FMAD
            if constexpr (Stream) {
                const uint2 u = __ldcg(reinterpret_cast<const uint2*>(state+i*128));
                const auto v = __builtin_bit_cast(StateQuad,u);
                s[i] = make_float4(read_state(v.x),read_state(v.y),read_state(v.z),read_state(v.w));
            } else
#endif
            s[i] = read_quad(state+i*128);
    } else if (aligned) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            // Bypass L1 for oversized state so neighboring warps can reuse
            // Q/K and gates. Retain normal L2 priority until writeback.
            const auto* p = reinterpret_cast<const float4*>(state+i*128);
            if constexpr (Stream) s[i] = __ldcg(p);
            else s[i] = __ldcs(p);
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const float* p = state+i*128;
            s[i] = make_float4(p[0],p[1],p[2],p[3]);
        }
    }
    const float values[] = {v.x,v.y,v.z,v.w};
    float y[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        auto& a = s[i];
        a = make_float4(a.x*decay,a.y*decay,a.z*decay,a.w*decay);
        const float delta = beta*(values[i]-warp_reduce(dot_four(k,a)));
        a = make_float4(a.x+delta*k.x,a.y+delta*k.y,a.z+delta*k.z,a.w+delta*k.w);
        y[i] = warp_reduce(dot_four(q,a));
    }
    if (!lane)
        *reinterpret_cast<float4*>(b.out+t*gdn_heads*128+col) = make_float4(y[0],y[1],y[2],y[3]);
    // Keep the read line available through the update. Demote dirty lines
    // on writeback only when a single layer exceeds the device L2.
    if constexpr (compact_state<State>) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
#if HDLAB_FAST_FMAD
            if constexpr (Stream) {
                const float4 v = s[i];
                const StateQuad packed{__float2bfloat16_rn(v.x),__float2bfloat16_rn(v.y),
                                       __float2bfloat16_rn(v.z),__float2bfloat16_rn(v.w)};
                const auto u = __builtin_bit_cast(uint2,packed);
                uint64_t policy;
                asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
                asm volatile("st.global.cs.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                             :: "l"(state+i*128), "r"(u.x), "r"(u.y), "l"(policy) : "memory");
            } else
#endif
            write_quad(state+i*128,s[i]);
    } else if (aligned) {
        uint64_t policy;
        if constexpr (Stream)
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            float* p = state+i*128;
            const auto a = s[i];
            if constexpr (Stream) {
                asm volatile("st.global.cs.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                    :: "l"(p), "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "l"(policy) : "memory");
            } else __stcs(reinterpret_cast<float4*>(p),a);
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            float* p = state+i*128;
            const auto a = s[i];
            p[0] = a.x; p[1] = a.y; p[2] = a.z; p[3] = a.w;
        }
    }
}

template<bool Gated,class State = float>
__global__ __launch_bounds__(Gated ? 512 : scan_threads, Gated ? 1 : 8)
void scan_fast_kernel(const __grid_constant__ DeviceGdn b) {
    constexpr unsigned N = Gated ? 8 : 1, lanes = 32/N;
    constexpr unsigned cols = Gated ? 1 : scan_cols;
    const unsigned lane = threadIdx.x%lanes, j = lane*4;
    const unsigned column = (blockIdx.x*blockDim.x+threadIdx.x)/lanes*cols, h = column/128;
    const unsigned first = b.batch ? b.batch[b.sequence_base+blockIdx.y].start : 0;
    const auto* row = b.batch ? b.batch+first : nullptr;
    if (row && (!row->count || !row->state)) {
        if (!blockIdx.x)
            for (unsigned j = threadIdx.x; j < b.heads*b.dim; j += blockDim.x)
                b.out[first*b.heads*b.dim+j] = 0;
        return;
    }
    const unsigned tokens = row ? row->count : b.tokens;
    auto* state_base = row ? layer_state<State>(row->state,b.layer) : reinterpret_cast<State*>(b.state);
    State* dest_base = state_base;
    bool store = true;
    if (b.verify_kind != VerifyKind::None) {
        State* sh = row ? (row->shadow ? layer_state<State>(row->shadow,b.layer) : nullptr)
                        : reinterpret_cast<State*>(b.shadow);
        store = sh != nullptr;
        dest_base = sh;
    }
    auto* state = state_base+column*128+j;
    auto* dest = store ? dest_base+column*128+j : nullptr;
    const bool aligned_src = !(reinterpret_cast<uintptr_t>(state)&15);
    const bool aligned_dst = store && !(reinterpret_cast<uintptr_t>(dest)&15);
    float4 s[N*cols];
    // The stride is a multiple of 16 bytes, so one alignment check
    // covers every vector and keeps the streaming loads together.
    if constexpr (compact_state<State>) {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i)
            s[i] = read_quad(state+i*lanes*4);
    } else if (aligned_src) {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i)
            s[i] = __ldcs(reinterpret_cast<const float4*>(state+i*lanes*4));
    } else {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i) {
            const float* src = state+i*lanes*4;
            s[i] = make_float4(src[0],src[1],src[2],src[3]);
        }
    }
    const unsigned key = h/(b.heads/b.keys)*128+j;
    for (unsigned t = first; t < first+tokens; ++t) {
        const unsigned idx = t*(row ? channels : b.keys*128)+key;
        const unsigned gate = t*b.heads+h, value = gate*128+column%128;
        const float decay = b.decay[gate], beta = b.beta[gate];
        const float* v = b.v+(row ? t*channels+column : value);
        if constexpr (!Gated) {
            const float4 k = load_four(b.k+idx);
            const float4 q = load_four(b.q+idx);
#pragma unroll
            for (unsigned c = 0; c < cols; ++c) {
                auto& a = s[c];
                a = make_float4(a.x*decay,a.y*decay,a.z*decay,a.w*decay);
                float sum[1] = {dot_four(k,a)};
                const float delta = beta*(v[c]-column_sum(sum));
                a = make_float4(a.x+delta*k.x,a.y+delta*k.y,
                                a.z+delta*k.z,a.w+delta*k.w);
                sum[0] = dot_four(q,a);
                const float y = column_sum(sum);
                if (!lane) b.out[value+c] = y;
            }
        } else {
            float4 k[N];
            float sum[N];
#pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                k[i] = load_four(b.k+idx+i*lanes*4);
                auto& a = s[i];
                a = make_float4(a.x*decay,a.y*decay,a.z*decay,a.w*decay);
                sum[i] = dot_four(k[i],a);
            }
            const float delta = beta*(*v-column_sum(sum));
#pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                auto& a = s[i];
                a = make_float4(a.x+delta*k[i].x,a.y+delta*k[i].y,
                                a.z+delta*k[i].z,a.w+delta*k[i].w);
                sum[i] = dot_four(load_four(b.q+idx+i*lanes*4),a);
            }
            const float y = column_sum(sum);
            __shared__ float head[128], partial[4];
            if (!lane) head[column%128] = y;
            __syncthreads();
            const bool active = threadIdx.x < 128;
            store_gated(b,h,gate*128,active ? head[threadIdx.x] : 0.f,partial,active);
        }
    }
    if constexpr (compact_state<State>) {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i)
            if (store) write_quad(dest+i*lanes*4,s[i]);
    } else if (aligned_dst) {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i)
            __stcs(reinterpret_cast<float4*>(dest+i*lanes*4),s[i]);
    } else if (store) {
#pragma unroll
        for (unsigned i = 0; i < N*cols; ++i) {
            float* dst = dest+i*lanes*4;
            dst[0] = s[i].x; dst[1] = s[i].y; dst[2] = s[i].z; dst[3] = s[i].w;
        }
    }
}

// Streaming warp-per-column state replay for VerifyKind::Chain (Fast mode).
// Matches scan_fast_kernel<false> FP reduction order bit-for-bit without
// shared memory or unused Q/output traffic.
template<class State>
__global__ __launch_bounds__(128) void scan_fast_replay_kernel(const __grid_constant__ DeviceGdn b) {
    auto path = b.replay;
    if (const auto* a = b.device_replay) {
        if (!a->valid || !a->writes || a->writes == a->seq_count) return;
        path = {a->first,a->writes,a->path_bits};
    }
    if (!path.count) return;
    const unsigned lane = threadIdx.x&31u, j = lane*4u;
    const unsigned column = (blockIdx.x*blockDim.x+threadIdx.x)>>5, h = column>>7;
    if (h >= b.heads) return;
    const unsigned g = blockIdx.y;
    const auto* row = b.batch+path.first;
    auto* state_base = layer_state<State>(row->state,g);
    auto* dest_base = row->shadow ? layer_state<State>(row->shadow,g) : nullptr;
    if (!dest_base) return;
    const State* state = state_base+column*128u+j;
    State* dest = dest_base+column*128u+j;
    const bool aligned_src = !(reinterpret_cast<uintptr_t>(state)&15u);
    const bool aligned_dst = !(reinterpret_cast<uintptr_t>(dest)&15u);
    float4 s;
    if constexpr (compact_state<State>) s = read_quad(state);
    else s = aligned_src ? __ldcs(reinterpret_cast<const float4*>(state)) : load_four(state);
    const unsigned key = (h/(b.heads/b.keys))*128u+j;
    for (unsigned step = 0; step < path.count; ++step) {
        const unsigned r = path.row(step);
        const unsigned t = r+g*b.journal_rows;
        const unsigned idx = t*channels+key;
        const unsigned gate = t*b.heads+h;
        const float decay = b.decay[gate], beta = b.beta[gate];
        const float v = b.v[t*channels+column];
        const float4 k = load_four(b.k+idx);
        s = make_float4(s.x*decay,s.y*decay,s.z*decay,s.w*decay);
        float sum[1] = {dot_four(k,s)};
        const float delta = beta*(v-column_sum(sum));
        s = make_float4(s.x+delta*k.x,s.y+delta*k.y,s.z+delta*k.z,s.w+delta*k.w);
    }
    if constexpr (compact_state<State>) write_quad(dest,s);
    else if (aligned_dst) __stcs(reinterpret_cast<float4*>(dest),s);
    else {
        dest[0] = s.x; dest[1] = s.y; dest[2] = s.z; dest[3] = s.w;
    }
}

__global__ void ple_kernel(const float* input, PleProjection* out, uint32_t rows) {
    const auto row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row < rows) out[row] = project_sparse_ple(input+uint64_t(row)*hidden);
}
__global__ void moe_combine_kernel(const float* dbuf, float* out, uint32_t width) {
    const auto j = blockIdx.x*blockDim.x+threadIdx.x;
    const uint64_t row = blockIdx.y;
    if (j < width) out[row*width+j] = combine_column(dbuf+row*top_k*width+j,width);
}
template<class T> struct Winner {
    T score;
    unsigned id;
};

template<class T>
__device__ __forceinline__ Winner<T> better_of(Winner<T> a,Winner<T> b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id) ? a : b;
}

template<unsigned Width,class T>
__device__ __forceinline__ Winner<T> warp_best(Winner<T> a) {
#pragma unroll
    for (unsigned off = Width/2; off; off /= 2) {
        Winner<T> b{__shfl_xor_sync(0xffffffffu,a.score,off,Width),
                    __shfl_xor_sync(0xffffffffu,a.id,off,Width)};
        a = better_of(a,b);
    }
    return a;
}

// Only lane zero of the first warp consumes the block result.
template<class T,unsigned Warps>
__device__ __forceinline__ Winner<T> block_best(Winner<T> a,Winner<T> (&partial)[Warps]) {
    const unsigned tid = threadIdx.x;
    a = warp_best<32>(a);
    if (!(tid%32)) partial[tid/32] = a;
    __syncthreads();
    if (tid < 32) a = warp_best<Warps>(partial[tid%Warps]);
    return a;
}



constexpr unsigned greedy_blocks = 128;

__device__ __forceinline__ bool greedy_parallel_ok(const SampleInput& in,const SampleBuffers* buffers) {
    return buffers && buffers->scratch && buffers->capacity >= greedy_blocks && in.vocab >= 4096;
}

__global__ __launch_bounds__(256)
void sample_greedy_kernel(const SampleInput* inputs,const SampleBuffers* buffers,
                          SampleOutput* outputs,SampleStatus* status) {
    __shared__ Winner<double> winners[8];
    __shared__ int nonfinite;
    const unsigned tid = threadIdx.x, bid = blockIdx.x;
    const auto& in = inputs[0];
    const auto& p = in.params;
    const bool parallel = greedy_parallel_ok(in,buffers);
    if (p.temperature != 0 || !sampling_detail::valid(in)) {
        if (!bid && !tid) status[0] = SampleStatus::Invalid;
        return;
    }
    if (p.logprobs_k && (!buffers || !buffers->top || buffers->top_capacity < p.logprobs_k)) {
        if (!bid && !tid) status[0] = SampleStatus::Capacity;
        return;
    }
    if (!parallel && bid) return;
    if (!tid) nonfinite = 0;
    __syncthreads();
    Winner<double> best{-INFINITY,UINT32_MAX};
    const uint64_t step = parallel ? uint64_t(greedy_blocks)*256u : 256u;
    for (uint64_t i = uint64_t(bid)*256u + tid; i < in.vocab; i += step) {
        const auto id = uint32_t(i);
        const float logit = in.logits[id];
        if (logit == -INFINITY) continue;
        if (!sampling_detail::finite_float(logit)) {
            atomicExch(&nonfinite,1);
            continue;
        }
        const double score = sampling_detail::penalized(in,id,logit);
        if (sampling_detail::allows(in.grammar,id) && sampling_detail::allows(in.lang_guard,id))
            best = better_of(best,Winner<double>{score,id});
    }
    best = block_best(best,winners);
    if (tid) return;
    if (parallel) {
        // NaN score unambiguously signals nonfinite logit without colliding with any token id.
        buffers->scratch[bid] = {nonfinite ? __longlong_as_double(0x7ff8000000000000LL) : best.score,
                                 nonfinite ? UINT32_MAX : best.id};
        return;
    }
    if (nonfinite) status[0] = SampleStatus::Numerical;
    else if (best.id == UINT32_MAX) status[0] = SampleStatus::Empty;
    else {
        outputs[0] = {{best.id,0},uint32_t(p.logprobs_k != 0),p.rng_offset};
        if (outputs[0].top_count) buffers->top[0] = outputs[0].chosen;
        status[0] = SampleStatus::Ok;
    }
}

__global__ __launch_bounds__(128)
void sample_greedy_reduce_kernel(const SampleInput* inputs,const SampleBuffers* buffers,
                                 SampleOutput* outputs,SampleStatus* status) {
    __shared__ Winner<double> winners[4];
    const unsigned tid = threadIdx.x;
    const auto& in = inputs[0];
    const auto& p = in.params;
    if (!greedy_parallel_ok(in,buffers) || p.temperature != 0 || !sampling_detail::valid(in) ||
        (p.logprobs_k && (!buffers->top || buffers->top_capacity < p.logprobs_k)))
        return;
    const Candidate c = buffers->scratch[tid];
    const bool bad = isnan(c.score);
    const int any_bad = __syncthreads_or(bad);
    Winner<double> best = bad ? Winner<double>{-INFINITY,UINT32_MAX} : Winner<double>{c.score,c.token};
    best = block_best(best,winners);
    if (tid) return;
    if (any_bad) status[0] = SampleStatus::Numerical;
    else if (best.id == UINT32_MAX) status[0] = SampleStatus::Empty;
    else {
        outputs[0] = {{best.id,0},uint32_t(p.logprobs_k != 0),p.rng_offset};
        if (outputs[0].top_count) buffers->top[0] = outputs[0].chosen;
        status[0] = SampleStatus::Ok;
    }
}
// Each half warp owns a strided subset of keys and an online softmax.
// Merge partials in a fixed order in the rotated basis, then gate once.
constexpr unsigned splits = 16;
template<class P>
__global__ void attention_kernel(const P* const* pages, unsigned length,
                                 const Selection* groups, unsigned count, const float* q,
                                 float* out, float* lse, bool rot, const float* gate,
                                 const BatchRow* batch,unsigned layer) {
    using Vec = quant::rht_kv::Warp<head_dim>;
    constexpr bool compressed = std::is_same_v<P,QsaPage>;
    __shared__ float partial[splits][head_dim+4], maxima[splits], masses[splits];
    const unsigned h = blockIdx.x, lane = threadIdx.x%16, split = threadIdx.x/16;
    const unsigned kv = h/(q_heads/kv_heads);
    const auto* meta = batch ? batch+blockIdx.y : nullptr;
    if (meta && !meta->pages) {
        if (!split) for (unsigned j = 0; j < 16; ++j)
            out[(blockIdx.y*q_heads+h)*head_dim+lane*16+j] = 0;
        return;
    }
    if (meta) {
        length = meta->pos+1;
        groups += blockIdx.y*count;
        count = min(length/pool_ratio,count);
    }
    const unsigned start = (blockIdx.y*q_heads+h)*head_dim+lane*16;
    const unsigned keys = qsa_key_count(length,count,lse != nullptr);
    if (!keys) {
        if (!split) for (unsigned j = 0; j < 16; ++j) out[start+j] = 0;
        if (!threadIdx.x && lse) lse[h] = -INFINITY;
        return;
    }
    Vec query, acc{};
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) query.values[j] = q[start+j];
    if constexpr (compressed) query.rotate();
    float maximum = -INFINITY, sum = 0;
    for (unsigned i = split; i < keys; i += splits) {
        const unsigned g = i/pool_ratio < count ?
            (meta && length/pool_ratio == count ? i/pool_ratio : groups[i/pool_ratio].group)
            : length/pool_ratio;
        const unsigned token = g*pool_ratio+i%pool_ratio;
        unsigned row = token%page_tokens;
        const auto* page = meta ? meta->page<P>(layer,token,row) : pages[token/page_tokens];
        Vec key, value;
        if constexpr (compressed) {
            if (!key.load_rotated(page->k[kv],row) || !value.load_rotated(page->v[kv],row)) {
                sum = NAN;
                break;
            }
        } else {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                key.values[j] = load(page->k[kv],row,lane*16+j);
                value.values[j] = load(page->v[kv],row,lane*16+j);
            }
        }
        float score = 0;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) score += query.values[j]*key.values[j];
#pragma unroll
        for (unsigned step = 8; step; step /= 2)
            score += __shfl_xor_sync(0xffffu << ((threadIdx.x/16%2)*16),score,step,16);
        score *= 1.f/16;
        const float next = fmaxf(maximum,score), a = expf(maximum-next), b = expf(score-next);
        sum = sum*a+b;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            acc.values[j] = acc.values[j]*a+b*value.values[j];
        maximum = next;
    }
    if (!lane) {
        maxima[split] = maximum;
        masses[split] = sum;
    }
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) partial[split][lane*16+j] = acc.values[j];
    __syncthreads();
    if (split) return;
    maximum = -INFINITY;
    sum = 0;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) acc.values[j] = 0;
#pragma unroll 1
    for (unsigned t = 0; t < min(keys,splits); ++t) {
        const float next = fmaxf(maximum,maxima[t]);
        const float a = expf(maximum-next), b = expf(maxima[t]-next);
        sum = sum*a+masses[t]*b;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            acc.values[j] = acc.values[j]*a+b*partial[t][lane*16+j];
        maximum = next;
    }
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) acc.values[j] /= sum;
    if constexpr (compressed) if (rot) acc.inverse();
#pragma unroll
    for (unsigned j = 0; j < 16; ++j)
        out[start+j] = acc.values[j]*(gate ? sigmoid(gate[start+j]) : 1.f);
    if (!lane && lse) lse[h] = maximum + logf(sum);
}
__device__ __forceinline__ uint16_t attention_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ unsigned bf16_pair(uint16_t lo,uint16_t hi) {
    return unsigned(lo) | (unsigned(hi) << 16);
}

// Match Warp::load_rotated, including invalid scales and overflow handling.
// Convert just eight signed bytes per aligned shared store.
template<bool NormalScale = false>
__device__ __forceinline__ void unpack_attention(uint16_t* dst,uint4 code,float scale,unsigned swizzle = 0) {
    const bool valid = NormalScale || (quant::finite(scale) && scale > 0.f);
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned lo = j ? code.z : code.x, hi = j ? code.w : code.y;
        unsigned words[4];
#pragma unroll
        for (unsigned w = 0; w < 4; ++w) {
            const unsigned bytes = (w < 2 ? lo : hi) >> (16*(w%2));
            float a = quant::mul(float(int8_t(bytes)),scale);
            float b = quant::mul(float(int8_t(bytes >> 8)),scale);
            if (!NormalScale && scale >= 0x1p121f) {
                a = quant::rht_kv::detail::clamp_overflow(a);
                b = quant::rht_kv::detail::clamp_overflow(b);
            }
            const float x = valid ? a : NAN, y = valid ? b : NAN;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(words[w]) : "f"(x), "f"(y));
        }
        reinterpret_cast<uint4*>(dst)[(2*(threadIdx.x%16)+j)^swizzle] =
            make_uint4(words[0],words[1],words[2],words[3]);
    }
}

__device__ __forceinline__ void copy_attention_async(uint16_t* dst,const uint16_t* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}

template<bool Prefill,class Plane>
__device__ __forceinline__ void stage_attention(uint16_t* tile,const Plane& plane,unsigned row) {
    const unsigned lane = threadIdx.x%16;
    if constexpr (Prefill && std::is_same_v<Plane,QsaPlane>) {
        // Keep independent vector loads visible to the scheduler for both slots.
        const uint4 code = __ldg(reinterpret_cast<const uint4*>(plane.data[row])+lane);
        unpack_attention(tile,code,__ldg(plane.scale+row));
    } else if constexpr (std::is_same_v<Plane,QsaPlane>) {
        quant::rht_kv::Warp<head_dim> vec;
        const bool valid = vec.load_rotated(plane,row);
        // Pack eight BF16 values per shared store to avoid strided
        // halfword writes from lanes owning consecutive 16-byte codes.
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            unsigned words[4];
#pragma unroll
            for (unsigned w = 0; w < 4; ++w) {
                const unsigned i = 8*j+2*w;
                words[w] = attention_bf16(valid ? vec.values[i] : NAN) |
                           (unsigned(attention_bf16(valid ? vec.values[i+1] : NAN)) << 16);
            }
            reinterpret_cast<uint4*>(tile)[2*lane+j] = make_uint4(words[0],words[1],words[2],words[3]);
        }
    } else {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned i = j*16+lane;
            if constexpr (Prefill) copy_attention_async(tile+8*i,plane.data[row]+8*i);
            else reinterpret_cast<uint4*>(tile)[i] = reinterpret_cast<const uint4*>(plane.data[row])[i];
        }
    }
}

// Each four-lane group supplies two A rows and one B column. The low
// and high halves of K each contribute one BF16 pair per lane and row.
template<unsigned Stride>
__device__ __forceinline__ uint4 attention_a(const uint16_t (&a)[16][Stride],unsigned m,unsigned k) {
    return make_uint4(bf16_pair(a[m][k],a[m][k+1]),bf16_pair(a[m+8][k],a[m+8][k+1]),
                      bf16_pair(a[m][k+8],a[m][k+9]),bf16_pair(a[m+8][k+8],a[m+8][k+9]));
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(float (&d)[4],uint4 a,unsigned b0,unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// XOR 16-byte segments within a row. Matrix order is (00,10,01,11)
// for A and transposed B. Swap the middle quadrants for transposed A.
template<bool Transpose = false,bool Swap = false,unsigned Rows,unsigned Cols>
__device__ __forceinline__ uint4 load_matrix(const uint16_t (&tile)[Rows][Cols],
                                             unsigned row,unsigned col) {
    const unsigned lane = threadIdx.x%32;
    row += lane%8+8*(Swap ? lane/16 : lane/8%2);
    col += 8*(Swap ? lane/8%2 : lane/16);
    const auto* src = tile[row]+(col^((row%8*8)%Cols));
    const unsigned addr = unsigned(__cvta_generic_to_shared(src));
    uint4 v;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

// Records are padded so every chunk starts on a cp.async boundary.
struct alignas(16) WyChunk {
    uint16_t w[32][128], k_end[32][128], q_scaled[32][128];
    // Warp-ready 16x16 fragments indexed by column tile, row tile and lane.
    // P uses MMA A order (00,10,01,11). U uses the same order as Y.
    uint4 u[8][2][32], p[2][2][32];
    float decay_end;
};
static_assert(sizeof(WyChunk) == wy_chunk_bytes);

// One extra slot per sequence boundary covers a partially filled chunk.
// The directory at batch[seq].start points at the actual first token.
__device__ __forceinline__ unsigned wy_slot(const DeviceGdn& b,unsigned seq) {
    const auto* directory = b.batch+b.sequence_base;
    return seq+(directory[seq].start-directory[0].start)/32;
}

struct alignas(16) WyPrep {
    uint16_t k[32][128], v[32][128], t[32][32];
    // The barrier after the Gram products retires Q before the solve
    // writes its scaled coefficients. Four CTAs now fit in 132 KiB.
    union {
        uint16_t q[32][128];
        uint16_t ts[32][32];
    };
    float2 a[32][16];
    float g[32], scale[32], tail[32], beta[32];
};
static_assert(sizeof(WyPrep) == 31232);

__device__ __forceinline__ float4 wy_load4(const float* p) {
    if (!(uintptr_t(p)&15u)) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0],p[1],p[2],p[3]);
}

__device__ __forceinline__ uint2 wy_pack4(float4 x) {
    return make_uint2(bf16_pair(attention_bf16(x.x),attention_bf16(x.y)),
                      bf16_pair(attention_bf16(x.z),attention_bf16(x.w)));
}

__device__ __forceinline__ float4 wy_scale4(float4 x,float a) {
    return make_float4(a*x.x,a*x.y,a*x.z,a*x.w);
}

#ifndef HDLAB_GDN_PREP_FAST
#define HDLAB_GDN_PREP_FAST 1
#endif
#if HDLAB_FAST_FMAD
template<bool Full,bool Bf16In = false,bool CoalW = false>
#else
template<bool Full>
#endif
__global__ __launch_bounds__(256,4) void gdn_wy_prep_kernel(const __grid_constant__ DeviceGdn b) {
    const unsigned h = blockIdx.x, slot = blockIdx.y;
    unsigned seq = 0, end_seq = b.sequences;
    while (!Full && seq+1 < end_seq) {
        const unsigned mid = (seq+end_seq)/2;
        if (wy_slot(b,mid) <= slot) seq = mid;
        else end_seq = mid;
    }
    const unsigned begin = b.batch[b.sequence_base+seq].start;
    // Full requires one unpadded sequence at base zero with exactly b.tokens / 32 complete tiles.
    const unsigned start = (Full ? slot : slot-wy_slot(b,seq))*32;
    const unsigned count = b.batch[begin].count;
    if (!Full && start >= count) return;
    const unsigned first = begin+start, len = Full ? 32 : min(32u,count-start);
    const unsigned key = h/(gdn_heads/key_heads)*128;
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    auto& tile = static_cast<WyChunk*>(b.work)[h*gridDim.y+slot];
    __shared__ WyPrep sm;
#if !HDLAB_FAST_FMAD
    constexpr bool CoalW = false;
#endif
    // Keep the entire prefix and all differences in the same log base.
    auto decay_log = [](float x) {
        if constexpr (!CoalW) return logf(x);
        float y;
        asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };
    auto decay_exp = [](float x) {
        if constexpr (!CoalW) return expf(x);
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };
    auto pack = [](float x,float y) {
        if constexpr (!CoalW) return bf16_pair(attention_bf16(x),attention_bf16(y));
        unsigned word;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(word) : "f"(x), "f"(y));
        return word;
    };
#if HDLAB_FAST_FMAD && HDLAB_GDN_PREP_FAST
    constexpr bool fast = true;
#else
    constexpr bool fast = false;
#endif
    if (!warp) {
        const unsigned gate = (first+lane)*gdn_heads+h;
        if constexpr (fast) sm.beta[lane] = lane < len ? b.beta[gate] : 0.f;
        float sum = lane < len ? decay_log(fmaxf(b.decay[gate],1e-30f)) : 0.f;
#pragma unroll
        for (unsigned off = 1; off < 32; off *= 2) {
            const float prev = __shfl_up_sync(0xffffffffu,sum,off);
            if (lane >= off) sum += prev;
        }
        const float end = __shfl_sync(0xffffffffu,sum,len-1);
        if (!lane) tile.decay_end = decay_exp(end);
        sm.g[lane] = sum;
        sm.scale[lane] = decay_exp(sum);
        sm.tail[lane] = decay_exp(end-sum);
        if constexpr (!fast) sm.beta[lane] = lane < len ? b.beta[gate] : 0.f;
    }
    if constexpr (!fast) __syncthreads();
    // One warp per row, four adjacent channels per lane. The XOR swizzle
    // permutes whole groups of eight, so the packed stores remain aligned.
#pragma unroll 2
    for (unsigned i = warp; i < 32; i += 8) {
        const unsigned d = lane*4, idx = (first+i)*channels+key+d, x = d^(i%8*8);
#if HDLAB_FAST_FMAD
        if constexpr (Bf16In) {
            auto load = [&](const float* base,unsigned offset) {
                if (!Full && i >= len) return uint2{};
                return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(base)+offset);
            };
            auto unpack = [](uint2 p) {
                const float2 a = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(p.x),uint16_t(p.x>>16)});
                const float2 b = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(p.y),uint16_t(p.y>>16)});
                return make_float4(a.x,a.y,b.x,b.y);
            };
            const uint2 kb = load(b.k,idx), qb = load(b.q,idx);
            const uint2 vb = load(b.v,(first+i)*channels+h*128+d);
            *reinterpret_cast<uint2*>(sm.k[i]+x) = kb;
            *reinterpret_cast<uint2*>(sm.q[i]+x) = qb;
            *reinterpret_cast<uint2*>(sm.v[i]+x) = vb;
            if constexpr (fast) {
                if (i < 8) __syncthreads();
            }
            __stcs(reinterpret_cast<uint2*>(tile.k_end[i]+d),wy_pack4(wy_scale4(unpack(kb),sm.tail[i])));
            __stcs(reinterpret_cast<uint2*>(tile.q_scaled[i]+d),wy_pack4(wy_scale4(unpack(qb),sm.scale[i])));
            continue;
        }
#endif
        auto input = [&](const float* p) {
            if constexpr (Full) return *reinterpret_cast<const float4*>(p);
            return i < len ? wy_load4(p) : float4{};
        };
        const float4 ki = input(b.k+idx), qi = input(b.q+idx);
        const float4 vi = input(b.v+(first+i)*channels+h*128+d);
        *reinterpret_cast<uint2*>(sm.k[i]+x) = wy_pack4(ki);
        *reinterpret_cast<uint2*>(sm.q[i]+x) = wy_pack4(qi);
        *reinterpret_cast<uint2*>(sm.v[i]+x) = wy_pack4(vi);
        // Overlap the first QKV loads with warp zero's prefix scan.
        if constexpr (fast) {
            if (i < 8) __syncthreads();
            __stcs(reinterpret_cast<uint2*>(tile.k_end[i]+d),wy_pack4(wy_scale4(ki,sm.tail[i])));
            __stcs(reinterpret_cast<uint2*>(tile.q_scaled[i]+d),wy_pack4(wy_scale4(qi,sm.scale[i])));
        } else {
            *reinterpret_cast<uint2*>(tile.k_end[i]+d) = wy_pack4(wy_scale4(ki,sm.tail[i]));
            *reinterpret_cast<uint2*>(tile.q_scaled[i]+d) = wy_pack4(wy_scale4(qi,sm.scale[i]));
        }
    }
    __syncthreads();

    // Four quadrants each for KK and QK. The strictly upper quadrant
    // still writes zeros for the solve and recurrence, but needs no MMA.
    const unsigned row = warp%2*16, col0 = warp/2%2*16, m = lane/4, pair = lane%4*2;
    float gram[2][4]{};
    if (col0 <= row) {
#pragma unroll
        for (unsigned k = 0; k < 128; k += 16) {
            const uint4 a = load_matrix(warp < 4 ? sm.k : sm.q,row,k);
            const uint4 rhs = load_matrix<false,true>(sm.k,col0,k);
            mma_m16n8k16_f32_bf16(gram[0],a,rhs.x,rhs.y);
            mma_m16n8k16_f32_bf16(gram[1],a,rhs.z,rhs.w);
        }
    }
    unsigned p_frag[4]{};
#pragma unroll
    for (unsigned n = 0; n < 2; ++n)
#pragma unroll
        for (unsigned r = 0; r < 4; r += 2) {
            const unsigned i = row+m+8*(r/2), j = col0+n*8+pair;
            const float x = j <= i && i < len ? decay_exp(sm.g[i]-sm.g[j])*gram[n][r] : 0.f;
            const float y = j+1 <= i && i < len ? decay_exp(sm.g[i]-sm.g[j+1])*gram[n][r+1] : 0.f;
            if (warp < 4) {
                // Each half warp writes four rows of four pairs. XOR the row
                // into the pair index so each 128-byte transaction uses all banks.
                sm.a[i][(j/2)^((i%4)*4)] = make_float2(j < i ? sm.beta[i]*x : 0.f,
                                                       j+1 < i ? sm.beta[i]*y : 0.f);
            } else {
                p_frag[2*n+r/2] = pack(x,y);
            }
        }
    if (warp >= 4) {
        const uint4 p = make_uint4(p_frag[0],p_frag[1],p_frag[2],p_frag[3]);
        if constexpr (CoalW) __stcs(&tile.p[col0/16][row/16][lane],p);
        else tile.p[col0/16][row/16][lane] = p;
    }
    __syncthreads();

    // Solve T(I+A)=I in FP32, then fold beta and prefix decay into T.
    float t[4];
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned i = warp+8*r;
        // Solve for T-I starting at -A. The diagonal stays zero, so
        // skip the highest pivot of each eight-row group without a predicate.
        if constexpr (fast)
            t[r] = 0.f-reinterpret_cast<const float*>(sm.a[i])[lane^((i%4)*8)];
        else
            t[r] = float(lane == i);
    }
    // Row warp+8*r has no coefficients above its diagonal. Unroll
    // by column so the compiler can discard whole groups of zero terms
    // without introducing lane predicates or changing subtraction order.
#pragma unroll
    for (int j = fast ? 30 : 31; j > 0; --j) {
        const float coeff = reinterpret_cast<const float*>(sm.a[j])[lane^((j%4)*8)];
#pragma unroll
        for (int r = (j+int(fast))/8; r < 4; ++r)
            t[r] -= __shfl_sync(0xffffffffu,t[r],j)*coeff;
    }
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned i = warp+8*r, x = lane^(i%4*8);
        const float v = (fast && lane == i ? 1.f : t[r])*sm.beta[lane];
        if constexpr (fast) {
            // Convert both projections together even though they go to separate tiles.
            unsigned pair;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(v*sm.scale[lane]), "f"(v));
            sm.t[i][x] = uint16_t(pair);
            sm.ts[i][x] = uint16_t(pair >> 16);
        } else {
            sm.t[i][x] = attention_bf16(v);
            sm.ts[i][x] = attention_bf16(v*sm.scale[lane]);
        }
    }
    __syncthreads();

    // Eight 16x32 warp tiles per projection. Keep a single projection live.
#pragma unroll 1
    for (unsigned pass = 0; pass < 2; ++pass) {
        float acc[4][4]{};
        const unsigned col = warp/2*32;
#pragma unroll
        for (unsigned k = 0; k < 32; k += 16) {
            const uint4 a = load_matrix(pass ? sm.t : sm.ts,row,k);
#pragma unroll
            for (unsigned n = 0; n < 2; ++n) {
                const uint4 rhs = load_matrix<true>(pass ? sm.v : sm.k,k,col+16*n);
                mma_m16n8k16_f32_bf16(acc[2*n],a,rhs.x,rhs.y);
                mma_m16n8k16_f32_bf16(acc[2*n+1],a,rhs.z,rhs.w);
            }
        }
        // Retire all warp reads of K before staging W in row-major order.
        if constexpr (CoalW) {
            if (!pass) __syncthreads();
        }
#pragma unroll
        for (unsigned n = 0; n < 2; ++n) {
            unsigned frag[4];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const auto& f = acc[2*n+j/2];
                frag[j] = pack(f[2*(j%2)],f[2*(j%2)+1]);
                if (!pass) {
                    const unsigned r = row+m+8*(j%2), c = col+16*n+8*(j/2)+pair;
                    if constexpr (CoalW) *reinterpret_cast<uint32_t*>(&sm.k[r][c]) = frag[j];
                    else *reinterpret_cast<uint32_t*>(&tile.w[r][c]) = frag[j];
                }
            }
            if (pass) {
                const uint4 u = make_uint4(frag[0],frag[1],frag[2],frag[3]);
                if constexpr (CoalW) __stcs(&tile.u[col/16+n][row/16][lane],u);
                else tile.u[col/16+n][row/16][lane] = u;
            }
        }
        if constexpr (CoalW) {
            if (!pass) {
                __syncthreads();
                const unsigned wr = tid >> 4, wc = (tid & 15u)*8u;
#pragma unroll
                for (unsigned r = wr; r < 32; r += 16)
                    __stcs(reinterpret_cast<uint4*>(&tile.w[r][wc]),
                           *reinterpret_cast<const uint4*>(&sm.k[r][wc]));
            }
        }
    }
}

// A 64-token scan step uses two existing WY records. Keep the intermediate
// 32-token rounding point, but never materialize state or Delta in SMEM.
// One warp owns all 128 keys for eight values. Transposing each packed
// accumulator quadrant converts MMA C order directly to MMA B order.
__device__ __forceinline__ unsigned wy_transpose(float x,float y) {
    unsigned word = bf16_pair(attention_bf16(x),attention_bf16(y));
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(word) : "r"(word));
    return word;
}

#if HDLAB_FAST_FMAD
template<class State,bool Compact = false>
#else
template<class State>
#endif
__global__ __launch_bounds__(128,3) void gdn_wy_recur64_kernel(
        const __grid_constant__ DeviceGdn b,unsigned slots) {
#if !HDLAB_FAST_FMAD
    constexpr bool Compact = false;
#endif
    struct alignas(16) Panel { uint16_t w[32][128], q[32][128], k[32][128]; };
    __shared__ Panel panels[2];
    static_assert(sizeof(panels) == 48*1024);
    const unsigned h = blockIdx.x, seq = blockIdx.z, tid = threadIdx.x, lane = tid%32;
    const unsigned first = b.batch[b.sequence_base+seq].start, count = b.batch[first].count;
    const unsigned v = blockIdx.y*32+tid/32*8, pair = lane%4*2, m = lane/4;
    auto* state = layer_state<State>(b.batch[first].state,b.layer)+(h*128+v+pair)*128+m;
    const auto* tiles = static_cast<const WyChunk*>(b.work)+h*slots+wy_slot(b,seq);
    auto stage = [&](Panel& dst,const WyChunk& src) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned t = tid/16+8*i, d = tid%16*8, x = d^(t%8*8);
            copy_attention_async(dst.w[t]+x,src.w[t]+d);
            copy_attention_async(dst.q[t]+x,src.q_scaled[t]+d);
            copy_attention_async(dst.k[t]+x,src.k_end[t]+d);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (count) stage(panels[0],tiles[0]);
    float s[8][4];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            s[i][r] = read_state(state[16*i+8*(r/2)+128*(r%2)]);
    for (unsigned base = 0; base < count; base += 64) {
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned start = base+32*half;
            if (start >= count) break;
            const auto& tile = tiles[start/32];
            const auto& sm = panels[half];
            const float decay = tile.decay_end;
            uint2 u[2];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                u[j] = reinterpret_cast<const uint2*>(&tile.u[v/16][j][lane])[v/8%2];
            // This barrier also retires the previous panel before reuse.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (start+32 < count) stage(panels[1-half],tiles[start/32+1]);
            float pred[2][4]{}, y[2][4]{};
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned a = wy_transpose(s[i][0],s[i][1]);
                const unsigned d = wy_transpose(s[i][2],s[i][3]);
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    mma_m16n8k16_f32_bf16(pred[j],load_matrix(sm.w,16*j,16*i),a,d);
                    mma_m16n8k16_f32_bf16(y[j],load_matrix(sm.q,16*j,16*i),a,d);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) s[i][r] *= decay;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                auto delta = [&](unsigned word,unsigned r) {
                    const float2 p = __bfloat1622float2(__nv_bfloat162_raw{
                        uint16_t(word),uint16_t(word>>16)});
                    return wy_transpose(p.x-pred[j][r],p.y-pred[j][r+1]);
                };
                const unsigned a = delta(u[j].x,0), d = delta(u[j].y,2);
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
                    mma_m16n8k16_f32_bf16(y[i],tile.p[j][i][lane],a,d);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    mma_m16n8k16_f32_bf16(s[i],load_matrix<true,true>(sm.k,16*j,16*i),a,d);
            }
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
#pragma unroll
                for (unsigned r = 0; r < 4; r += 2) {
                    const unsigned t = start+16*j+m+8*(r/2);
                    if constexpr (Compact) {
                        // Adjacent MMA lanes own two columns each. All lanes
                        // shuffle before masking the tail and electing writers.
                        const unsigned lo = bf16_pair(attention_bf16(y[j][r]),attention_bf16(y[j][r+1]));
                        const unsigned hi = __shfl_xor_sync(0xffffffffu,lo,1);
                        const unsigned idx = ((first+t)*gdn_heads+h)*128+v+pair;
                        if (t < count && !(lane&1))
                            __stcs(reinterpret_cast<uint2*>(b.out)+idx/4,make_uint2(lo,hi));
                    } else if (t < count)
                        *reinterpret_cast<float2*>(b.out+((first+t)*gdn_heads+h)*128+v+pair) =
                            make_float2(y[j][r],y[j][r+1]);
                }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            write_state(state[16*i+8*(r/2)+128*(r%2)],s[i][r]);
}

#if HDLAB_FAST_FMAD
// Eight warps share each W/Q/K panel across 64 value columns. Only the
// panel copy and warp origins change relative to the four-warp recurrence.
template<class State,bool Compact = false>
__global__ __launch_bounds__(256,hdlab::sm90_relax_blocks(2)) void gdn_wy_recur64_v64_kernel(
        const __grid_constant__ DeviceGdn b,unsigned slots) {
    struct alignas(16) Panel { uint16_t w[32][128], q[32][128], k[32][128]; };
    __shared__ Panel panels[2];
    static_assert(sizeof(panels) == 48*1024);
    const unsigned h = blockIdx.x, seq = blockIdx.z, tid = threadIdx.x, lane = tid%32;
    const unsigned first = b.batch[b.sequence_base+seq].start, count = b.batch[first].count;
    const unsigned v = blockIdx.y*64+tid/32*8, pair = lane%4*2, m = lane/4;
    auto* state = layer_state<State>(b.batch[first].state,b.layer)+(h*128+v+pair)*128+m;
    const auto* tiles = static_cast<const WyChunk*>(b.work)+h*slots+wy_slot(b,seq);
    auto stage = [&](Panel& dst,const WyChunk& src) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned t = tid/16+16*i, d = tid%16*8, x = d^(t%8*8);
            copy_attention_async(dst.w[t]+x,src.w[t]+d);
            copy_attention_async(dst.q[t]+x,src.q_scaled[t]+d);
            copy_attention_async(dst.k[t]+x,src.k_end[t]+d);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (count) stage(panels[0],tiles[0]);
    float s[8][4];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            s[i][r] = read_state(state[16*i+8*(r/2)+128*(r%2)]);
    for (unsigned base = 0; base < count; base += 64) {
        // Keep one MMA body live to avoid spills at two 256-thread CTAs per SM.
#pragma unroll 1
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned start = base+32*half;
            if (start >= count) break;
            const auto& tile = tiles[start/32];
            const auto& sm = panels[half];
            const float decay = tile.decay_end;
            uint2 u[2];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
                u[j] = reinterpret_cast<const uint2*>(&tile.u[v/16][j][lane])[v/8%2];
            // This barrier also retires the previous panel before reuse.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (start+32 < count) stage(panels[1-half],tiles[start/32+1]);
            float pred[2][4]{}, y[2][4]{};
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned a = wy_transpose(s[i][0],s[i][1]);
                const unsigned d = wy_transpose(s[i][2],s[i][3]);
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    mma_m16n8k16_f32_bf16(pred[j],load_matrix(sm.w,16*j,16*i),a,d);
                    mma_m16n8k16_f32_bf16(y[j],load_matrix(sm.q,16*j,16*i),a,d);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
#pragma unroll
                for (unsigned r = 0; r < 4; ++r) s[i][r] *= decay;
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                auto delta = [&](unsigned word,unsigned r) {
                    const float2 p = __bfloat1622float2(__nv_bfloat162_raw{
                        uint16_t(word),uint16_t(word>>16)});
                    return wy_transpose(p.x-pred[j][r],p.y-pred[j][r+1]);
                };
                const unsigned a = delta(u[j].x,0), d = delta(u[j].y,2);
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
                    mma_m16n8k16_f32_bf16(y[i],tile.p[j][i][lane],a,d);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    mma_m16n8k16_f32_bf16(s[i],load_matrix<true,true>(sm.k,16*j,16*i),a,d);
            }
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
#pragma unroll
                for (unsigned r = 0; r < 4; r += 2) {
                    const unsigned t = start+16*j+m+8*(r/2);
                    if constexpr (Compact) {
                        // Adjacent MMA lanes own two columns each. All lanes
                        // shuffle before masking the tail and electing writers.
                        const unsigned lo = bf16_pair(attention_bf16(y[j][r]),attention_bf16(y[j][r+1]));
                        const unsigned hi = __shfl_xor_sync(0xffffffffu,lo,1);
                        const unsigned idx = ((first+t)*gdn_heads+h)*128+v+pair;
                        if (t < count && !(lane&1))
                            __stcs(reinterpret_cast<uint2*>(b.out)+idx/4,make_uint2(lo,hi));
                    } else if (t < count)
                        *reinterpret_cast<float2*>(b.out+((first+t)*gdn_heads+h)*128+v+pair) =
                            make_float2(y[j][r],y[j][r+1]);
                }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            write_state(state[16*i+8*(r/2)+128*(r%2)],s[i][r]);
}
#endif

struct alignas(16) WyScan {
    uint16_t k[32][128], q[32][128], w[32][128], state[128][16], delta[32][16];
};
static_assert(sizeof(WyScan) == 29696);

// One CTA per 16 value columns. The state lives in FP32 MMA accumulator
// order for the entire sequence. Only the boundary I/O uses [value][key].
template<class State,bool Balanced = false>
__global__ __launch_bounds__(128,4) void gdn_wy_recur_kernel(const __grid_constant__ DeviceGdn b,
                                                              unsigned slots) {
    const unsigned h = blockIdx.x, seq = blockIdx.z, v0 = blockIdx.y*16;
    const unsigned first = b.batch[b.sequence_base+seq].start, count = b.batch[first].count;
    auto* state = layer_state<State>(b.batch[first].state,b.layer)
                  +(h*128+v0)*128;
    const auto* tiles = static_cast<const WyChunk*>(b.work)+h*slots+wy_slot(b,seq);
    const unsigned tid = threadIdx.x, warp = tid/32, m = tid%32/4, pair = tid%4*2;
    const unsigned row = warp%2*16, col = Balanced ? warp/2*8 : 0;
    __shared__ WyScan sm;
    float s[4][4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            s[i][r] = read_state(state[(8*(i%2)+pair+r%2)*128+16*(warp+4*(i/2))+m+8*(r/2)]);

    // W and Q are dead once Delta is published. Stage their successors
    // during the output and state MMAs, reusing the same shared storage.
    auto stage_inputs = [&](const WyChunk& src) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned t = tid/16+8*i, d = tid%16*8, x = d^(t%8*8);
            copy_attention_async(sm.q[t]+x,src.q_scaled[t]+d);
            copy_attention_async(sm.w[t]+x,src.w[t]+d);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Ping-pong K across chunks. P and U bypass shared memory entirely.
    __shared__ __align__(16) uint16_t alternate_k[32][128];
    auto stage_k = [&](auto& dst, const WyChunk& src) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned t = tid/16+8*i, d = tid%16*8;
            copy_attention_async(dst[t]+(d^(t%8*8)),src.k_end[t]+d);
        }
    };
    if (count) {
        stage_k(sm.k,tiles[0]);
        stage_inputs(tiles[0]);
    }
    for (unsigned ch = 0; ch*32 < count; ++ch) {
        const auto& tile = tiles[ch];
        const float decay = tile.decay_end;
        // Start U and P fragment loads before waiting on W/Q.
        const unsigned lane = tid%32;
        const uint4 pu = !Balanced && warp < 2 ? tile.u[v0/16][row/16][lane] : tile.p[0][row/16][lane];
        const uint4 p1 = Balanced || warp >= 2 ? tile.p[1][row/16][lane] : uint4{};
        const uint2 u_pair = Balanced ?
            reinterpret_cast<const uint2*>(&tile.u[v0/16][row/16][lane])[warp/2] : uint2{};
        const bool more = (ch+1)*32 < count;
        auto& keys = ch%2 ? alternate_k : sm.k;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
#pragma unroll
            for (unsigned r = 0; r < 4; r += 2) {
                const unsigned k = 16*(warp+4*(i/2))+m+8*(r/2), v = 8*(i%2)+pair;
                *reinterpret_cast<uint32_t*>(&sm.state[k][v^(k%2*8)]) =
                    bf16_pair(attention_bf16(s[i][r]),attention_bf16(s[i][r+1]));
            }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (more) stage_k(ch%2 ? sm.k : alternate_k,tiles[ch+1]);

        // Each balanced warp owns a 16x8 quadrant of both products. Reuse
        // the same K16 x N8 fragment for W S and Q S, then keep Q S live
        // across the Delta barrier for P Delta. No cross-warp Y exchange.
        auto rhs8 = [&](const auto& mat,unsigned k) {
            const unsigned t = k+lane%16;
            const unsigned addr = unsigned(__cvta_generic_to_shared(&mat[t][col^(t%2*8)]));
            uint2 v;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
            return v;
        };
        float y[2][4]{};
#pragma unroll
        for (unsigned k = 0; k < 128; k += 16) {
            if constexpr (Balanced) {
                const uint2 rhs = rhs8(sm.state,k);
                const uint4 w = load_matrix(sm.w,row,k), q = load_matrix(sm.q,row,k);
                mma_m16n8k16_f32_bf16(y[0],w,rhs.x,rhs.y);
                mma_m16n8k16_f32_bf16(y[1],q,rhs.x,rhs.y);
                continue;
            }
            const uint4 a = load_matrix(warp < 2 ? sm.w : sm.q,row,k);
            const uint4 rhs = load_matrix<true>(sm.state,k,col);
            mma_m16n8k16_f32_bf16(y[0],a,rhs.x,rhs.y);
            mma_m16n8k16_f32_bf16(y[1],a,rhs.z,rhs.w);
        }
        constexpr unsigned columns = Balanced ? 1 : 2;
        if (Balanced || warp < 2) {
#pragma unroll
            for (unsigned i = 0; i < columns; ++i)
#pragma unroll
                for (unsigned r = 0; r < 4; r += 2) {
                    const unsigned t = row+m+8*(r/2), x = (col+8*i+pair)^(t%2*8);
                    const uint32_t packed = Balanced ? (r ? u_pair.y : u_pair.x) :
                                            i ? (r ? pu.w : pu.z) : (r ? pu.y : pu.x);
                    const float2 u = __bfloat1622float2(__nv_bfloat162_raw{
                        uint16_t(packed),uint16_t(packed>>16)});
                    *reinterpret_cast<uint32_t*>(&sm.delta[t][x]) =
                        bf16_pair(attention_bf16(u.x-y[i][r]),attention_bf16(u.y-y[i][r+1]));
                }
        }
        // Publish Delta and retire W/Q. Next K joins the next W/Q group.
        __syncthreads();
        if (more) stage_inputs(tiles[ch+1]);
        if (Balanced || warp >= 2) {
#pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                const uint4 a = k ? p1 : pu;
                if constexpr (Balanced) {
                    const uint2 rhs = rhs8(sm.delta,k);
                    mma_m16n8k16_f32_bf16(y[1],a,rhs.x,rhs.y);
                    continue;
                }
                const uint4 rhs = load_matrix<true>(sm.delta,k,col);
                mma_m16n8k16_f32_bf16(y[0],a,rhs.x,rhs.y);
                mma_m16n8k16_f32_bf16(y[1],a,rhs.z,rhs.w);
            }
#pragma unroll
            for (unsigned i = 0; i < columns; ++i)
#pragma unroll
                for (unsigned r = 0; r < 4; r += 2) {
                    const unsigned t = ch*32+row+m+8*(r/2);
                    if (t < count)
                        *reinterpret_cast<float2*>(b.out+((first+t)*gdn_heads+h)*128+v0+col+8*i+pair) =
                            make_float2(y[i+Balanced][r],y[i+Balanced][r+1]);
                }
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) s[i][r] *= decay;
#pragma unroll
        for (unsigned k = 0; k < 32; k += 16) {
            const uint4 rhs = load_matrix<true>(sm.delta,k,0);
#pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const uint4 kt = load_matrix<true,true>(keys,k,16*(warp+4*i));
                mma_m16n8k16_f32_bf16(s[2*i],kt,rhs.x,rhs.y);
                mma_m16n8k16_f32_bf16(s[2*i+1],kt,rhs.z,rhs.w);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
            write_state(state[(8*(i%2)+pair+r%2)*128+16*(warp+4*(i/2))+m+8*(r/2)],s[i][r]);
}

#ifndef HDLAB_MODEL_QWEN4_35B
// One record per (row, KV head, split). Keep the unnormalized numerator
// in the rotated basis until all splits have a common softmax denominator.
struct AttentionPartial {
    float value[q_heads/kv_heads][head_dim], maximum[q_heads/kv_heads], mass[q_heads/kv_heads];
};
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
constexpr unsigned max_splits = 64;

bool qsa_split64() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_SPLIT64");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}
#else
constexpr unsigned max_splits = 32;
#endif
static_assert(sizeof(AttentionPartial) == (q_heads/kv_heads)*(head_dim+2)*sizeof(float));

struct AttentionTile {
    struct alignas(16) KV { uint16_t k[16][264], v[16][264]; };
    union {
        uint16_t q[16][264];
        KV kv;
        float out[12][256];
        // 20 floats per 16-feature lane, plus 8 per head. A float4
        // read spans distinct banks across each group of eight lanes.
        float prefill_out[12][328];
    };
    uint16_t p[16][16];
    // A stride of 24 floats maps four heads of eight softmax lanes to
    // distinct banks. MMA producers write four adjacent pairs per head.
    alignas(8) float scores[4][12][24];
    float alpha[12], inv_sum[12];
};

static_assert(sizeof(AttentionTile)+sizeof(AttentionTile::KV)+sizeof(unsigned)*(index_top_k/32) <= 40*1024);
static_assert(2*sizeof(AttentionTile)+sizeof(unsigned)*(index_top_k/32) <= 48*1024);

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
bool qsa_c1_direct() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_C1_DIRECT");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

bool qsa_tile_split_short() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_TILE_SPLIT_SHORT");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

bool qsa_epi_sparse_v1() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_EPI_SPARSE_V1");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

// Both graph nodes must choose the same path from the live device position.
// Only the original single-partition range preserves the online softmax order.
__device__ __forceinline__ bool direct_row(const BatchRow& row) {
    return row.pos < 256u;
}
#endif
// Each group of 128 threads handles one query. Paired queries may read
// the same KV tile, but always have independent scores and causal masks.
template<class P, unsigned Rows, bool Split>
__device__ __forceinline__ void attention_gqa12(
        const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot,AttentionPartial* work
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        ,bool tile_split = false
#endif
        ) {
    using Vec = quant::rht_kv::Warp<head_dim>;
    constexpr bool compressed = std::is_same_v<P,QsaPage>;
    constexpr unsigned Tile = 16;
    static_assert(head_dim == 256);
    static_assert(Rows == 1 || (Rows == 2 && !Split));
    constexpr bool pipeline = Rows == 1 && !Split;
    __shared__ AttentionTile tiles[Rows];
    AttentionTile::KV* alternate = nullptr;
    if constexpr (pipeline) {
        __shared__ AttentionTile::KV second;
        alternate = &second;
    }
    auto tile_kv = [&](unsigned index) -> AttentionTile::KV& {
        if constexpr (pipeline) return index ? *alternate : tiles[0].kv;
        else return tiles[index].kv;
    };
    constexpr unsigned groups_per_tile = Tile/pool_ratio;
    static_assert(groups_per_tile == 4 && index_top_k%32 == 0);
    __shared__ unsigned matches[index_top_k/32];
    bool sparse_pair = false;
    const unsigned local = threadIdx.x/128, tid = threadIdx.x%128;
    const unsigned warp = tid/32, lane = tid%16, m = tid%32/4, pair = 2*(tid%4), dim = warp*64;
    const unsigned kv = blockIdx.x, r = blockIdx.y*Rows+local;
    const unsigned start = (r*q_heads+kv*12)*head_dim;
    auto& sm = tiles[local];
    const auto& meta = rows[min(r,n-1)];
    // A paired CTA must keep both halves at every barrier, even for padding.
    const unsigned length = r < n && meta.pages ? meta.pos+1 : 0, complete = length/pool_ratio;
    const unsigned count = min(complete,index_top_k);
    const unsigned keys = qsa_key_count(length,count,false);
    unsigned begin = 0, end = keys, shared_keys = 0;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
    const bool direct = Split && out && direct_row(meta);
#endif
    AttentionPartial* partial_out = nullptr;
    if constexpr (Split) {
        // Partition whole tiles. Lengths live on device, so each row can
        // use fewer splits without a host readback or graph dependency.
        const unsigned nt = (keys+Tile-1)/Tile;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const unsigned active = tile_split || keys > 256 ? min(nt,gridDim.z) : 1u;
#else
        const unsigned active = keys <= 256 ? 1u : min(nt,gridDim.z);
#endif
        partial_out = work+(r*kv_heads+kv)*gridDim.z+blockIdx.z;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // Reuse the split dimension for query heads. No sentinel is consumed.
        if (direct) {
            if (blockIdx.z >= 12) return;
        } else {
#endif
        if (!meta.pages) {
            // Give both the fused and standalone reducers a finite zero vector.
            if (tid < 12) {
                partial_out->maximum[tid] = 0;
                partial_out->mass[tid] = 1;
            }
            for (unsigned i = tid; i < 12*head_dim; i += 128)
                partial_out->value[i/head_dim][i%head_dim] = 0;
            return;
        }
        if (blockIdx.z >= active || !keys) {
            if (tid < 12) {
                partial_out->maximum[tid] = -INFINITY;
                partial_out->mass[tid] = 0;
            }
            return;
        }
        begin = (nt*blockIdx.z/active)*Tile;
        end = min(keys,(nt*(blockIdx.z+1)/active)*Tile);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        }
#endif
    } else if constexpr (Rows == 2) {
        const auto& other = rows[min(r^1u,n-1)];
        const unsigned len = (r^1u) < n && other.pages ? other.pos+1 : 0;
        const unsigned pools = len/pool_ratio;
        const unsigned other_keys = qsa_key_count(len,min(pools,index_top_k),false);
        end = max(keys,other_keys); // identical barrier count for both rows
        const bool same = meta.pages == other.pages && !meta.branches && !other.branches;
        sparse_pair = complete > index_top_k && pools > index_top_k;
        if (same && (sparse_pair || (complete <= index_top_k && pools <= index_top_k)))
            shared_keys = min(count,min(pools,index_top_k))*pool_ratio;
        if (same && sparse_pair) {
            // One bit per ordered pool ID. Each warp compares eight tiles,
            // published by the Q staging barrier below.
            const unsigned first = blockIdx.y*2*index_top_k;
            for (unsigned i = threadIdx.x; i < index_top_k; i += blockDim.x) {
                const bool equal = groups[first+i].group == groups[first+index_top_k+i].group;
                const unsigned mask = __ballot_sync(0xffffffffu,equal);
                if (!(i%32)) matches[i/32] = mask;
            }
        }
    }

    // Eight half-warps stage two rows each, including four dummy MMA rows.
#pragma unroll
    for (unsigned h = tid/16; h < 16; h += 8) {
        Vec query{};
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (direct ? h == blockIdx.z : (h < 12 && r < n)) {
#else
        if (h < 12 && r < n) {
#endif
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                query.values[j] = q[start+h*head_dim+lane*16+j];
            if constexpr (compressed) query.rotate();
        } else {
            sm.p[h][lane] = 0;
        }
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            sm.q[h][lane*16+j] = attention_bf16(query.values[j]);
    }

    __syncthreads();
    uint4 query_frag[4];
#pragma unroll
    for (unsigned step = 0; step < 4; ++step)
        query_frag[step] = attention_a(sm.q,m,dim+16*step+pair);
    __syncthreads(); // KV storage now replaces Q.

    // Only full tiles of complete pools can be shared. Test each tile once,
    // including isolated matches between two private sparse tiles.
    auto shared = [&](unsigned base) {
        if (base+Tile > shared_keys) return false;
        if (!sparse_pair) return true;
        const unsigned pool = base/pool_ratio;
        constexpr unsigned mask = (1u << groups_per_tile)-1;
        return ((matches[pool/32] >> (pool%32)) & mask) == mask;
    };
    const unsigned shared_slot = threadIdx.x/16;
    auto shared_page = [&](unsigned base,unsigned& row) {
        const unsigned i = base+shared_slot, pool = i/pool_ratio;
        const unsigned group = sparse_pair ? groups[r*index_top_k+pool].group : pool;
        const unsigned token = group*pool_ratio+i%pool_ratio;
        row = token%page_tokens;
        return reinterpret_cast<const P*>(meta.pages[token/page_tokens])+layer;
    };
    auto private_page = [&](unsigned i,unsigned& row) {
        const unsigned pool = i/pool_ratio;
        const unsigned group = pool >= count ? complete : complete <= index_top_k ?
            pool : groups[r*index_top_k+pool].group;
        return meta.page<P>(layer,group*pool_ratio+i%pool_ratio,row);
    };
    bool reuse = Rows == 2 && shared(begin);
    // Prime QSA before the V accumulators become live.
    if constexpr (Rows == 2 && compressed) {
        if (reuse) {
            unsigned row;
            const auto* page = shared_page(begin,row);
            stage_attention<!Split>(tiles[0].kv.k[shared_slot],page->k[kv],row);
            stage_attention<!Split>(tiles[0].kv.v[shared_slot],page->v[kv],row);
        }
    }
    bool ready = false;
    unsigned buffer = 0;
    float acc[8][4]{};
    float maximum = -INFINITY, sum = 0;
    for (unsigned base = begin; base < end; base += Tile) {
        const unsigned n_tok = base < keys ? min(Tile,keys-base) : 0;
        auto& cache = tile_kv((pipeline || reuse) ? buffer : local);
        // Single-query prefill only stages the first tile synchronously.
        if (pipeline ? base == begin : !reuse) {
#pragma unroll
            for (unsigned slot = tid/16; slot < Tile; slot += 8) {
                if (slot < n_tok) {
                    unsigned row;
                    const auto* page = private_page(base+slot,row);
                    stage_attention<!Split>(cache.k[slot],page->k[kv],row);
                    stage_attention<!Split>(cache.v[slot],page->v[kv],row);
                } else {
#pragma unroll
                    for (unsigned j = 0; j < 16; ++j) {
                        cache.k[slot][j*16+lane] = 0;
                        cache.v[slot][j*16+lane] = 0;
                    }
                }
            }
        } else if (Rows == 2 && !compressed && !ready) {
            // First shared tile, or BF16 restarting after both buffers were busy.
            unsigned row;
            const auto* page = shared_page(base,row);
            stage_attention<!Split>(cache.k[shared_slot],page->k[kv],row);
            stage_attention<!Split>(cache.v[shared_slot],page->v[kv],row);
        }
        if constexpr (!Split && !compressed) {
            if (pipeline ? base == begin : !ready)
                asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        // Each half-warp fetches two slots before Q @ K. Carry compressed
        // payloads through P @ V, or copy BF16 directly to the idle buffer.
        struct Payload { uint4 k, v; float ks, vs; };
        Payload pending[2];
        const bool more = base+Tile < end;
        if constexpr (pipeline) {
            if (more) {
#pragma unroll
                for (unsigned pass = 0; pass < 2; ++pass) {
                    const unsigned slot = tid/16+8*pass, i = base+Tile+slot;
                    if (i < keys) {
                        unsigned row;
                        const auto* page = private_page(i,row);
                        const auto& k = page->k[kv];
                        const auto& v = page->v[kv];
                        if constexpr (compressed) {
                            pending[pass].k = __ldg(reinterpret_cast<const uint4*>(k.data[row])+lane);
                            pending[pass].v = __ldg(reinterpret_cast<const uint4*>(v.data[row])+lane);
                            pending[pass].ks = __ldg(k.scale+row);
                            pending[pass].vs = __ldg(v.scale+row);
                        } else {
                            auto& dst = tile_kv(1-buffer);
                            stage_attention<true>(dst.k[slot],k,row);
                            stage_attention<true>(dst.v[slot],v,row);
                        }
                    } else if constexpr (compressed) {
                        pending[pass] = {{},{},1.f,1.f};
                    } else {
                        auto& dst = tile_kv(1-buffer);
#pragma unroll
                        for (unsigned j = 0; j < 2; ++j) {
                            reinterpret_cast<uint4*>(dst.k[slot])[lane+16*j] = {};
                            reinterpret_cast<uint4*>(dst.v[slot])[lane+16*j] = {};
                        }
                    }
                }
                if constexpr (!compressed) asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        // Split the dot product across warps, with two eight-token fragments.
        float partial[2][4]{};
#pragma unroll
        for (unsigned step = 0; step < 4; ++step) {
            const unsigned k = dim+16*step+pair;
            const uint4 a = query_frag[step];
            if constexpr (!Split) {
                // Four 8x8 matrices, ordered by token half then K half.
                const auto* src = cache.k[lane]+dim+16*step+8*((tid/16)%2);
                uint4 b;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                    : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
                mma_m16n8k16_f32_bf16(partial[0],a,b.x,b.z);
                mma_m16n8k16_f32_bf16(partial[1],a,b.y,b.w);
            } else {
#pragma unroll
                for (unsigned half = 0; half < 2; ++half) {
                    const auto* b = cache.k[half*8+m]+k;
                    mma_m16n8k16_f32_bf16(partial[half],a,bf16_pair(b[0],b[1]),bf16_pair(b[8],b[9]));
                }
            }
        }
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned t = half*8+pair;
            *reinterpret_cast<float2*>(&sm.scores[warp][m][t]) =
                make_float2(partial[half][0],partial[half][1]);
            if (m < 4)
                *reinterpret_cast<float2*>(&sm.scores[warp][m+8][t]) =
                    make_float2(partial[half][2],partial[half][3]);
        }
        __syncthreads();

        // Eight lanes per head reduce two logits each. All participating
        // warps are full, including on a partial final tile.
        if (tid < 96) {
            const unsigned h = tid/8, t = tid%8;
            float score[2];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned x = t+8*j;
                const float s = sm.scores[0][h][x]+sm.scores[1][h][x]+
                                sm.scores[2][h][x]+sm.scores[3][h][x];
                score[j] = x < n_tok ? s*(1.f/16) : -INFINITY;
            }
            const float peak = warp_reduce<true,8>(fmaxf(score[0],score[1]));
            const float next = n_tok ? fmaxf(maximum,peak) : maximum;
            const float alpha = n_tok ? expf(maximum-next) : 1.f;
            maximum = next;
            const float p0 = t < n_tok ? expf(score[0]-next) : 0.f;
            const float p1 = t+8 < n_tok ? expf(score[1]-next) : 0.f;
            sum = sum*alpha+warp_reduce<false,8>(p0+p1);
            if (!t) sm.alpha[h] = alpha;
            sm.p[h][t] = attention_bf16(p0);
            sm.p[h][t+8] = attention_bf16(p1);
        }
        __syncthreads();

        // Issue loads before the eight independent V MMAs. QSA needs just
        // ten registers of payload. BF16 needs a free destination buffer.
        const bool next_shared = Rows == 2 && shared(base+Tile);
        ready = next_shared && (compressed || reuse);
        uint4 k_code, v_code;
        float k_scale, v_scale;
        if (ready) {
            unsigned row;
            const auto* page = shared_page(base+Tile,row);
            const auto& k = page->k[kv];
            const auto& v = page->v[kv];
            if constexpr (compressed) {
                k_code = __ldg(reinterpret_cast<const uint4*>(k.data[row])+lane);
                v_code = __ldg(reinterpret_cast<const uint4*>(v.data[row])+lane);
                k_scale = __ldg(k.scale+row);
                v_scale = __ldg(v.scale+row);
            } else {
                auto& dst = tiles[1-buffer].kv;
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const unsigned d = 8*(16*j+lane);
                    copy_attention_async(dst.k[shared_slot]+d,k.data[row]+d);
                    copy_attention_async(dst.v[shared_slot]+d,v.data[row]+d);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }

        // For P @ V each warp owns 64 output features. Pack V down columns.
        const uint4 p = attention_a(sm.p,m,pair);
        const float alpha0 = sm.alpha[m], alpha1 = m < 4 ? sm.alpha[m+8] : 0.f;
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= alpha0;
            acc[nt][1] *= alpha0;
            acc[nt][2] *= alpha1;
            acc[nt][3] *= alpha1;
            unsigned b0, b1;
            if constexpr (!Split) {
                // Transpose while loading so each lane gets adjacent tokens.
                const auto* src = cache.v[lane]+dim+nt*8;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b0), "=r"(b1) : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
            } else {
                const unsigned d = dim+nt*8+m;
                b0 = bf16_pair(cache.v[pair][d],cache.v[pair+1][d]);
                b1 = bf16_pair(cache.v[pair+8][d],cache.v[pair+9][d]);
            }
            mma_m16n8k16_f32_bf16(acc[nt],p,b0,b1);
        }
        // The next staging barrier publishes the alternate buffer and
        // retires this one. Paired private tiles occupy both buffers.
        if constexpr (pipeline) {
            if (more) {
                buffer = 1-buffer;
                if constexpr (compressed) {
                    auto& dst = tile_kv(buffer);
#pragma unroll
                    for (unsigned pass = 0; pass < 2; ++pass) {
                        const unsigned slot = tid/16+8*pass;
                        const auto& data = pending[pass];
                        unpack_attention(dst.k[slot],data.k,data.ks);
                        unpack_attention(dst.v[slot],data.v,data.vs);
                    }
                } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        } else if (!reuse || !next_shared) __syncthreads();
        if constexpr (Rows == 2) {
            if (ready) {
                buffer = 1-buffer;
                if constexpr (compressed) {
                    auto& dst = tiles[buffer].kv;
                    unpack_attention(dst.k[shared_slot],k_code,k_scale);
                    unpack_attention(dst.v[shared_slot],v_code,v_scale);
                } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
        }
        reuse = next_shared; // The staging barrier publishes K/V before Q @ K.
    }

    if (tid < 96 && !(tid%8)) {
        const unsigned h = tid/8;
        if constexpr (Split) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (direct) sm.inv_sum[h] = 1.f/sum;
            else {
#endif
                partial_out->maximum[h] = maximum;
                partial_out->mass[h] = sum;
                sm.inv_sum[h] = 1.f;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            }
#endif
        } else sm.inv_sum[h] = keys ? 1.f/sum : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        const unsigned d = dim+nt*8+pair;
        auto store_pair = [&](unsigned h,float x,float y) {
            const float inv = sm.inv_sum[h];
            if constexpr (!Split) {
                auto* dst = sm.prefill_out[h]+d+4*(d/16);
                *reinterpret_cast<float2*>(dst) = make_float2(x*inv,y*inv);
            } else {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                if (!direct || h == blockIdx.z) {
                    sm.out[h][d] = x*inv;
                    sm.out[h][d+1] = y*inv;
                }
#else
                sm.out[h][d] = x*inv;
                sm.out[h][d+1] = y*inv;
#endif
            }
        };
        store_pair(m,acc[nt][0],acc[nt][1]);
        if (m < 4) store_pair(m+8,acc[nt][2],acc[nt][3]);
    }
    __syncthreads();
    if constexpr (Split) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        if (direct) {
            if (tid >= 16) return;
            Vec vec;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                vec.values[j] = sm.out[blockIdx.z][lane*16+j];
            if constexpr (compressed) if (rot) vec.inverse();
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                const unsigned idx = start+blockIdx.z*head_dim+lane*16+j;
                out[idx] = vec.values[j]*(gate ? sigmoid(gate[idx]) : 1.f);
            }
            return;
        }
#endif
        for (unsigned i = tid; i < 12*head_dim; i += 128)
            partial_out->value[i/head_dim][i%head_dim] = sm.out[i/head_dim][i%head_dim];
        return;
    }
    if (r >= n) return;
    if (!meta.pages) {
        for (unsigned j = tid; j < 12*head_dim; j += 128) out[start+j] = 0;
        return;
    }
    for (unsigned h = tid/16; h < 12; h += 8) {
        Vec vec;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const float4 v = reinterpret_cast<const float4*>(sm.prefill_out[h])[lane*5+j];
            vec.values[4*j] = v.x;
            vec.values[4*j+1] = v.y;
            vec.values[4*j+2] = v.z;
            vec.values[4*j+3] = v.w;
        }
        if constexpr (compressed) if (rot) vec.inverse();
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned idx = start+h*head_dim+lane*16+j;
            out[idx] = vec.values[j]*(gate ? sigmoid(gate[idx]) : 1.f);
        }
    }
}

template<class P>
__global__ __launch_bounds__(128,3) void attention_gqa12_split_kernel(
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const BatchRow* rows,unsigned layer,const Selection* groups,const float* q,AttentionPartial* work,
        float* out = nullptr,const float* gate = nullptr,bool rot = false,bool tile_split = false) {
    attention_gqa12<P,1,true>(rows,gridDim.y,layer,groups,q,out,gate,rot,work,tile_split);
#else
        const BatchRow* rows,unsigned layer,const Selection* groups,const float* q,AttentionPartial* work) {
    attention_gqa12<P,1,true>(rows,gridDim.y,layer,groups,q,nullptr,nullptr,false,work);
#endif
}

template<class P, unsigned Rows>
__global__ __launch_bounds__(128*Rows,4/Rows) void attention_gqa12_prefill_kernel(
        const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot) {
    attention_gqa12<P,Rows,false>(rows,n,layer,groups,q,out,gate,rot,nullptr);
}

template<class Head>
__device__ __forceinline__ void attention_softmax_pv(Head& sm,const uint16_t (&values)[16][264],
        const float (&score)[2],float& maximum,float& sum,float (&acc)[8][4]) {
    const unsigned tid = threadIdx.x%128, r = tid/8, t = tid%8;
    const unsigned lane = tid%16, m = tid%32/4, pair = 2*(tid%4), dim = tid/32*64;
    const float peak = warp_reduce<true,8>(fmaxf(score[0],score[1]));
    const float next = fmaxf(maximum,peak);
    const float alpha = peak == -INFINITY ? 1.f : expf(maximum-next);
    maximum = next;
    const float a = score[0] == -INFINITY ? 0.f : expf(score[0]-next);
    const float b = score[1] == -INFINITY ? 0.f : expf(score[1]-next);
    sum = sum*alpha+warp_reduce<false,8>(a+b);
    if (!t) sm.alpha[r] = alpha;
    sm.p[r][t] = attention_bf16(a);
    sm.p[r][t+8] = attention_bf16(b);
    __syncthreads();
    const uint4 p = attention_a(sm.p,m,pair);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) acc[i][j] *= sm.alpha[m+8*(j/2)];
        unsigned b0,b1;
        const auto* src = values[lane]+dim+i*8;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
            : "=r"(b0), "=r"(b1) : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
        mma_m16n8k16_f32_bf16(acc[i],p,b0,b1);
    }
}

// Branchless SM80 fast-pipe signed-int8 -> bf16x2 conversion (0 I2F, 0 F2FP, 0 FMUL).
// Inputs v0_xor, v1_xor have already been XORed with 0x80808080u. Every integer in
// [-128, 127] is exact in BF16 with zero low 16 bits in FP32, so prmt packs directly.
__device__ __forceinline__ unsigned s8_pair_to_bf16x2(uint32_t v0_xor,uint32_t sel0,
                                                      uint32_t v1_xor,uint32_t sel1) {
    const uint32_t b0 = __byte_perm(v0_xor,0x4B000000u,0x7650u | sel0);
    const uint32_t b1 = __byte_perm(v1_xor,0x4B000000u,0x7650u | sel1);
    const float f0 = __uint_as_float(b0)-8388736.f;
    const float f1 = __uint_as_float(b1)-8388736.f;
    return __byte_perm(__float_as_uint(f0),__float_as_uint(f1),0x7632u);
}

// Two signed digits give Q about 15 bits of precision. P uses an unsigned
// leading digit and a signed residual. Combine before converting to float:
// even 256 * (254*127 + 127) * 128 fits in signed int32.
template<bool Unsigned = false>
__device__ __forceinline__ void sparse_mma(int (&d)[4],uint4 a,unsigned x,unsigned y) {
    if constexpr (Unsigned)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x), "r"(y));
}

__device__ __forceinline__ uint4 sparse_a(const uint8_t* panel,unsigned offset) {
    const unsigned addr = unsigned(__cvta_generic_to_shared(panel))+offset;
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}

struct SparseDigits {
    uint8_t q[2][16][256], p[2][16][64];
    float scale[16];
    // Reload from shared memory each tile to avoid keeping the row flags live.
    unsigned direct;
};

// A CTA owns all twelve heads for one query. Compressed int8 K and V stay packed
// in XOR-swizzled SMEM. Long prefill shares the first 32 V rows with K.
// Direct tiles gather both halves during QK, reusing K after 128 channels.
template<unsigned Bc,bool Cache = false>
struct SparseTile {
    static_assert((Bc == 32 || Bc == 64) && head_dim == 256 && pool_ratio == 4);
    static_assert(!Cache || Bc == 64);
    template<unsigned Rows> struct alignas(16) Packed {
        uint4 code[Rows][16];
        float scale[Bc];
    };
    struct Live {
        Packed<Bc> k;
        Packed<Cache ? 32 : Bc> v;
        struct Bf16 { uint16_t q[16][256], p[16][Bc]; };
        std::conditional_t<Cache,SparseDigits,Bf16> a;
        union { float reduction[Bc/8][16]; float2 peaks[Bc/8*8]; };
        // Include a final tile for the incomplete pool after top-k.
        static constexpr unsigned slots = Cache ? index_top_k*4/Bc+1 : 2;
        static_assert(page_tokens <= 256 && index_top_k*4%Bc == 0);
        // Cached entries address the first K vector directly. V has a
        // constant displacement, and only scale loaders need the position.
        std::conditional_t<Cache,uintptr_t,const QsaPage*> page[slots][Bc/4];
        std::conditional_t<Cache,uint8_t,unsigned> pos[slots][Bc/4];
    };
    union {
        Live live;
        float out[16][264];
    };
};
static_assert(sizeof(SparseTile<64,true>) == 40672);
static_assert(sizeof(SparseTile<64>) == 44416 && sizeof(SparseTile<32>) == 26304);
static_assert(page_tokens % pool_ratio == 0 && alignof(QsaPage) % 16 == 0 &&
              offsetof(QsaPlane, scale) % 16 == 0 && sizeof(QsaPlane::data) % 16 == 0);

template<unsigned Bc,bool Cache = false>
__device__ __forceinline__ void sparse_resolve_pools(typename SparseTile<Bc,Cache>::Live& s,
        unsigned mslot,const BatchRow& row,unsigned layer,const Selection* groups,
        unsigned row_idx,unsigned base,unsigned count,unsigned pools) {
    // Resolve the entire selection cooperatively for long prefill. This
    // removes a dependent selection -> page table load from each tile.
    const unsigned size = Cache ? (count+Bc-1)/Bc*(Bc/4) : Bc/4;
    for (unsigned i = threadIdx.x; i < size; i += 4*Bc) {
        const unsigned slot = Cache ? i/(Bc/4) : mslot, lane = i%(Bc/4);
        const unsigned j = base/4u+i;
        const QsaPage* page = nullptr;
        unsigned pos = 0;
        if (j*4u < count) {
            const unsigned id = pools <= index_top_k ? j : j == index_top_k ? pools :
                                groups[row_idx*index_top_k+j].group;
            page = row.page<QsaPage>(layer,id*4u,pos);
        }
        if constexpr (Cache)
            s.page[slot][lane] = page ? uintptr_t(page->k[blockIdx.y].data[pos]) : 0;
        else s.page[slot][lane] = page;
        s.pos[slot][lane] = pos;
    }
}

// A false source predicate zero-fills the packed vector in the same
// async group. Avoid a divergent shared store on partial or absent pools.
__device__ __forceinline__ void sparse_copy16(uint4* dst,uintptr_t src,bool valid) {
    asm volatile("{ .reg .pred skip; setp.eq.u32 skip, %2, 0; "
                 "cp.async.ca.shared.global.L2::128B [%0], [%1], 16, skip; }"
        :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(unsigned(valid)) : "memory");
}

// The same pool lookup addresses both scale vectors. Fetch them with K so
// softmax can run while both V code groups are still in flight.
template<class Live>
__device__ __forceinline__ void sparse_fetch_scales(Live& s,unsigned slot) {
    const unsigned i = threadIdx.x;
    if (i >= 16) return;
    const auto page = s.page[slot][i];
    const unsigned pos = s.pos[slot][i];
    // The scale follows the code plane. Form one 32-bit displacement
    // before adding it to the cached 64-bit K address.
    static_assert(offsetof(QsaPlane,scale) >= offsetof(QsaPlane,data)+page_tokens*head_dim);
    const unsigned delta = unsigned(offsetof(QsaPlane,scale)-offsetof(QsaPlane,data))
                           -pos*(head_dim-sizeof(float));
    const uintptr_t src = page+delta;
    sparse_copy16(reinterpret_cast<uint4*>(s.k.scale+4*i),src,page != 0);
    sparse_copy16(reinterpret_cast<uint4*>(s.v.scale+4*i),src+offsetof(QsaPage,v),page != 0);
}

template<unsigned Bc,bool Value,bool Cache,bool Late = false,class Buffer>
__device__ __forceinline__ void sparse_fetch(typename SparseTile<Bc,Cache>::Live& s,
        Buffer& dst,unsigned mslot,
        const BatchRow& row,unsigned layer,unsigned kv,const Selection* groups,
        unsigned row_idx,unsigned base,unsigned count,unsigned pools,bool direct,unsigned v_offset = 0) {
    // Late writes only V codes, after all warps have finished reading K.
    static_assert(!Late || (Cache && Value));
    constexpr unsigned start = Cache && Value && !Late ? 32 : 0;
    constexpr unsigned end = Cache && Value ? start+32 : Bc;
    const unsigned lane = threadIdx.x&15u;
    auto column = [=](unsigned slot) {
        if constexpr (!Value) return lane^(slot&7u);
        // Match the row order supplied to ldmatrix.trans in the PV loop.
        if constexpr (Cache) return lane^(((slot>>1)&6u)|(slot&1u));
        return lane^(slot&6u);
    };
    auto code = [&](unsigned slot,unsigned swz) -> uint4& {
        // V[0:32] occupies the low 128 bytes of each of the 64 K rows.
        if constexpr (Late) return dst.code[2*slot+swz/8][swz%8];
        else return dst.code[slot-start][swz];
    };
    if (direct) {
        if constexpr (Cache) {
            if constexpr (Value) {
                // One warp per four-token pool. Tokens two apart have the
                // same XOR column and share one cached page pointer.
                const unsigned warp = threadIdx.x>>5, l = threadIdx.x&31;
                const unsigned slot = 32+4*warp+(l>>4);
                const auto page = s.page[mslot][8+warp];
                const uintptr_t src = page+offsetof(QsaPage,v)+16*l;
                auto* ptr = reinterpret_cast<uint8_t*>(dst.code)+v_offset;
                sparse_copy16(reinterpret_cast<uint4*>(ptr),src,base+slot < count && page);
                sparse_copy16(reinterpret_cast<uint4*>(ptr+2*head_dim),src+2*head_dim,base+slot+2 < count && page);
            } else {
#pragma unroll
                for (unsigned slot = threadIdx.x>>4; slot < Bc; slot += Bc/4) {
                    const auto page = s.page[mslot][slot>>2];
                    const uintptr_t src = page+(slot&3u)*head_dim+16u*lane;
                    sparse_copy16(&code(slot,column(slot)),src,base+slot < count && page);
                }
                sparse_fetch_scales(s,mslot);
            }
        } else {
#pragma unroll
            for (unsigned slot = threadIdx.x>>4; slot < Bc; slot += Bc/4) {
                const unsigned t = base+slot;
                const unsigned swz = column(slot);
                const QsaPage* page = s.page[mslot][slot>>2];
                if (t < count && page != nullptr) {
                    const unsigned pos = s.pos[mslot][slot>>2]+(slot&3u);
                    const auto& plane = Value ? page->v[kv] : page->k[kv];
                    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                        :: "r"(unsigned(__cvta_generic_to_shared(&code(slot,swz)))),
                           "l"(plane.data[pos]+16u*lane) : "memory");
                } else {
                    code(slot,swz) = {};
                }
            }
            if (threadIdx.x < Bc/4) {
                const QsaPage* page = s.page[mslot][threadIdx.x];
                if (page != nullptr) {
                    const auto& plane = Value ? page->v[kv] : page->k[kv];
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                        :: "r"(unsigned(__cvta_generic_to_shared(dst.scale+4u*threadIdx.x))),
                           "l"(plane.scale+s.pos[mslot][threadIdx.x]) : "memory");
                } else {
                    *reinterpret_cast<float4*>(dst.scale+4u*threadIdx.x) = make_float4(1.f,1.f,1.f,1.f);
                }
            }
        }
    } else {
#pragma unroll 1
        for (unsigned slot = start+(threadIdx.x>>4); slot < end; slot += Bc/4) {
            const unsigned t = base+slot;
            const unsigned swz = column(slot);
            if (t < count) {
                const unsigned j = t/4u;
                const unsigned id = pools <= index_top_k ? j : j == index_top_k ? pools :
                                    groups[row_idx*index_top_k+j].group;
                unsigned pos;
                const auto* page = row.page<QsaPage>(layer,id*4u+t%4u,pos);
                const auto& plane = Value ? page->v[kv] : page->k[kv];
                asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                    :: "r"(unsigned(__cvta_generic_to_shared(&code(slot,swz)))),
                       "l"(plane.data[pos]+16u*lane) : "memory");
                if (!Late && !lane && !(Cache && Value)) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(unsigned(__cvta_generic_to_shared(dst.scale+slot))),
                           "l"(plane.scale+pos) : "memory");
                    if constexpr (Cache)
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(unsigned(__cvta_generic_to_shared(s.v.scale+slot))),
                               "l"(page->v[kv].scale+pos) : "memory");
                }
            } else {
                code(slot,swz) = {};
                if (!Late && !lane && !(Cache && Value)) {
                    dst.scale[slot] = Cache ? 0.f : 1.f;
                    if constexpr (Cache) s.v.scale[slot] = 0.f;
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Cached QSA assigns two complete heads to a warp. Use one fixed
// participation mask for both butterflies, keeping the overflow decision
// independent per head. This avoids MATCH on every half-warp shuffle.
template<bool Inverse>
__device__ __forceinline__ void sparse_rotate(quant::rht_kv::Warp<head_dim>& v) {
    static_assert(head_dim == 256 && quant::rht_kv::sign_mask_version == 1);
    namespace rht = quant::rht_kv::detail;
    const unsigned lane = threadIdx.x&15u;
    auto& x = v.values;
    bool large = false;
#pragma unroll
    for (float f : x) large |= rht::needs_shift(f);
    const unsigned votes = __ballot_sync(0xffffffffu,large);
    const bool shift = (votes & (0xffffu << (threadIdx.x&16u))) != 0;
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        if constexpr (!Inverse) x[j] = rht::signed_value(x[j],lane,j);
        if (shift) x[j] *= 0x1p-9f;
    }
#pragma unroll
    for (unsigned step = 1; step < 16; step *= 2) {
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            if (j & step) continue;
            const float a = x[j], b = x[j+step];
            x[j] = a+b;
            x[j+step] = a-b;
        }
    }
#pragma unroll
    for (unsigned step = 1; step < 16; step *= 2) {
#pragma unroll
        for (float& f : x) {
            const float peer = __shfl_xor_sync(0xffffffffu,f,step,16);
            f = (lane & step) ? peer-f : f+peer;
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        x[j] *= rht::normalization<head_dim>()*(shift ? 512.f : 1.f);
        if constexpr (Inverse) {
            if (shift) x[j] = rht::clamp_overflow(x[j]);
            x[j] = rht::signed_value(x[j],lane,j);
        }
    }
}

template<unsigned Bc,bool Cache = false
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
         ,bool Single = false
#endif
         >
__global__ __launch_bounds__(4*Bc, hdlab::sm90_relax_blocks(Bc == 64 && !Cache ? 3 : 4, 2)) void attention_gqa12_sparse_kernel(
        const BatchRow* rows,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot) {
#if !HDLAB_FAST_FMAD || !defined(HDLAB_QWEN38_FIXED_TILES)
    constexpr bool Single = false;
#endif
    static_assert(!Single || Cache);
    extern __shared__ __align__(16) unsigned char sparse_storage[];
    auto& tile = *reinterpret_cast<SparseTile<Bc,Cache>*>(sparse_storage);
    auto& s = tile.live;
    using Vec = quant::rht_kv::Warp<head_dim>;
    constexpr unsigned warps = Bc/8u, width = 256u/warps, stripes = width/32u;
    const unsigned tid = threadIdx.x, lane = tid&31u, warp = tid>>5;
    const unsigned m = lane>>2, t4 = lane&3u, pair = t4*2u, col = warp*8u+pair;
    // Grid is (n, kv_heads) so consecutive tokens share the same KV head in L2.
    const unsigned row_idx = blockIdx.x, kv = blockIdx.y;
    const auto& row = rows[row_idx];
    if (!row.pages) {
        const unsigned start = (row_idx*q_heads+kv*12)*head_dim;
        for (unsigned j = threadIdx.x; j < 12*head_dim; j += blockDim.x) out[start+j] = 0;
        return;
    }
    const unsigned length = row.pos+1u, pools = length/4u;
    const unsigned count = min(pools,index_top_k)*4u+length%4u;
    const unsigned offset = (row_idx*q_heads+kv*12u)*256u+(tid&15u)*16u;
    const bool direct_pools = !row.branches && !row.shadow;
    if constexpr (Cache) {
        if (!tid) s.a.direct = direct_pools;
    }
    if (direct_pools) {
        sparse_resolve_pools<Bc,Cache>(s,0u,row,layer,groups,row_idx,0u,count,pools);
        __syncthreads();
    }
    sparse_fetch<Bc,false,Cache>(s,s.k,0u,row,layer,kv,groups,row_idx,0u,count,pools,direct_pools);
#pragma unroll 1
    for (unsigned h = tid>>4; h < 16u; h += Bc/4u) {
        Vec v{};
        if (h < 12u) {
            if constexpr (Cache) {
#pragma unroll
                for (unsigned j = 0; j < 16u; j += 4) {
                    const float4 f = *reinterpret_cast<const float4*>(q+offset+256u*h+j);
                    v.values[j] = f.x;
                    v.values[j+1] = f.y;
                    v.values[j+2] = f.z;
                    v.values[j+3] = f.w;
                }
                sparse_rotate<false>(v);
            } else {
#pragma unroll
                for (unsigned j = 0; j < 16u; ++j) v.values[j] = q[offset+256u*h+j];
                v.rotate();
            }
        }
        if constexpr (Cache) {
            float peak = 0;
#pragma unroll
            for (float f : v.values) peak = fmaxf(peak,fabsf(f));
            peak = __uint_as_float(__reduce_max_sync(0xffffu << (tid&16),__float_as_uint(peak)));
            const float scale = fmaxf(peak/127.f,FLT_MIN);
            const float inv = __frcp_rn(scale);
            if (!(tid&15u)) s.a.scale[h] = scale*(1.44269504f/254.f); // log2(e) for EX2
            uint4 high{}, low{};
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const float z = v.values[j]*inv;
                const int hi = __float2int_rn(z);
                reinterpret_cast<uint8_t*>(&high)[j] = uint8_t(hi);
                reinterpret_cast<uint8_t*>(&low)[j] = uint8_t(__float2int_rn((z-hi)*254.f));
            }
            *reinterpret_cast<uint4*>(&s.a.q[0][tid&15u][16*h]) = high;
            *reinterpret_cast<uint4*>(&s.a.q[1][tid&15u][16*h]) = low;
        } else {
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j)
                s.a.q[h][((tid&15u)*16u+j)^((h&7u)*8u)] = attention_bf16(v.values[j]);
        }
    }

    const auto* k_u16 = reinterpret_cast<const uint16_t*>(s.k.code[warp*8u+m]);
    const auto* v_u32 = reinterpret_cast<const uint32_t*>(s.v.code);

    // Each warp scores eight tokens and accumulates a disjoint stripe of O
    // (four N=8 tiles, ordered to match the V fragment loads).
    float acc[width/8u][4]{}, maximum[2] = {-INFINITY,-INFINITY}, mass[2]{};
    // Keep tile-invariant byte offsets live across tiles. Otherwise ptxas
    // rematerializes the swizzle for each half of each K gather.
    unsigned k_dst = 0, k_src = 0, v_dst = 0, v_hi = 0, k_read = 0, v_read = 0, p_read = 0;
    if constexpr (Cache) {
        const unsigned slot = 2*(tid/8);
        const unsigned swz = (tid&7)^(slot&7);
        const unsigned vslot = warp*8+2*(lane>>4)+(lane&15)/8;
        const unsigned vcol = (lane&7)^((tid>>4)&7);
        auto offset_reg = [](unsigned bytes) {
            asm volatile("mov.u32 %0, %1;" : "=r"(bytes) : "r"(bytes));
            return bytes;
        };
        k_dst = offset_reg(slot*256+16*swz);
        k_src = offset_reg((tid&8)*64+16*(tid&7));
        v_dst = offset_reg(vslot*256+16*vcol);
        v_hi = offset_reg((4*warp+(lane>>4))*256+16*(vcol+(lane&8)));
        k_read = offset_reg((warp*8+(lane&7))*256+16*((lane>>3)^(lane&7)));
        const unsigned row32 = (lane&1u)+((lane&6u)<<1)+((lane&8u)>>2)+(lane&16u);
        p_read = offset_reg(64*(lane&15)+16*((lane>>4)^(lane&3)));
        v_read = offset_reg(row32*256+16*((warp*2)^(lane&7)));
    }
    unsigned mslot = 0u;
    for (unsigned base = 0; base < count; base += Bc) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        bool direct = direct_pools;
        if constexpr (Cache) direct = s.a.direct != 0;
        sparse_fetch<Bc,true,Cache>(s,s.v,mslot,row,layer,kv,groups,row_idx,base,count,pools,direct,v_hi);
        const bool overlap_v = Cache && direct;
        float dot[4]{};
        if constexpr (Cache) {
            int hi[4]{}, lo[4]{};
            // Panel-major Q: each x4 reads 32 consecutive vectors.
            const unsigned q_offset = 16*lane;
            // Unroll both halves so the V gather separates two straight-line IMMA chains.
#pragma unroll
            for (unsigned k = 0; k < 16; k += 4) {
                if (k == 8 && overlap_v) {
                    // This warp alone reads these eight K rows. Their low
                    // halves are dead, enough space for one complete V pool.
                    const auto page = s.page[mslot][warp];
                    // Tokens two apart have identical XOR columns. The
                    // high column bit selects the second K row of a pair.
                    auto* dst = reinterpret_cast<uint8_t*>(s.k.code)+v_dst;
                    const uintptr_t src = page+offsetof(QsaPage,v)+lane*16;
                    __syncwarp();
                    sparse_copy16(reinterpret_cast<uint4*>(dst),src,page && base+4*warp+(lane>>4) < count);
                    sparse_copy16(reinterpret_cast<uint4*>(dst+4*head_dim),src+2*head_dim,
                                  page && base+4*warp+(lane>>4)+2 < count);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                // Four octets of lanes address consecutive K16 panels.
                // Each pair of returned registers feeds one K32 product.
                const unsigned addr = unsigned(__cvta_generic_to_shared(s.k.code))+(k_read^(16*k));
                uint4 b;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
                sparse_mma(hi,sparse_a(s.a.q[0][k],q_offset),b.x,b.y);
                sparse_mma(lo,sparse_a(s.a.q[1][k],q_offset),b.x,b.y);
                sparse_mma(hi,sparse_a(s.a.q[0][k+2],q_offset),b.z,b.w);
                sparse_mma(lo,sparse_a(s.a.q[1][k+2],q_offset),b.z,b.w);
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                dot[j] = float(hi[j]*254+lo[j])*s.a.scale[m+8*(j/2)];
        } else {
#pragma unroll 4
            for (unsigned k = 0; k < 256u; k += 16u) {
                const uint4 a = load_matrix(s.a.q,0u,k);
                const unsigned swz = (k>>4)^m;
                const uint32_t kv4 = (uint32_t(k_u16[8u*swz+t4]) |
                                      (uint32_t(k_u16[8u*swz+4u+t4]) << 16)) ^ 0x80808080u;
                const unsigned b0 = s8_pair_to_bf16x2(kv4,0u,kv4,1u);
                const unsigned b1 = s8_pair_to_bf16x2(kv4,2u,kv4,3u);
                mma_m16n8k16_f32_bf16(dot,a,b0,b1);
            }
        }
        // Pair heads m and m+8 so the two reductions share both loads.
        auto peak_slot = [&](unsigned w) -> float2& {
            // Separate the bank pairs written by lanes 16 apart.
            return s.peaks[32*(w/4)+4*m+((w%4)^(m/4))];
        };
        float peaks[2];
        // Positive finite FP32 bit patterns sort as unsigned integers.
        // Negative scales, infinities and NaNs all sort at or above +inf.
        auto scale_bits = [](float value) {
            const unsigned u = __float_as_uint(value);
            return u < 0x7f800000u ? u : 0u;
        };
        const float fk0 = __uint_as_float(scale_bits(s.k.scale[col]))*(1.f/16.f);
        const float fk1 = __uint_as_float(scale_bits(s.k.scale[col+1]))*(1.f/16.f);
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            dot[2*r]   = base+col    < count ? dot[2*r]*fk0   : -INFINITY;
            dot[2*r+1] = base+col+1u < count ? dot[2*r+1]*fk1 : -INFINITY;
            const float peak = warp_reduce<true,4>(fmaxf(dot[2*r],dot[2*r+1]));
            if (!pair) {
                if constexpr (Cache) peaks[r] = peak;
                else s.reduction[warp][m+8u*r] = peak;
            }
        }
        if constexpr (Cache) {
            if (!pair) peak_slot(warp) = make_float2(peaks[0],peaks[1]);
        }
        if (!Cache && base+Bc < count && direct_pools)
            sparse_resolve_pools<Bc,Cache>(s,mslot^1u,row,layer,groups,row_idx,base+Bc,count,pools);
        const unsigned next_slot = Cache ? mslot+1u : mslot^1u;
        // Read all scales before the CTA barrier releases them to the next K.
        if constexpr (!Cache) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        auto valid_scale = [&](unsigned i) {
            return base+i < count ? scale_bits(s.v.scale[i]) : 0u;
        };
        float fv0, fv1;
        // Each warp sees the entire V scale tile after the existing wait.
        // exp(score-next) <= 1, so this bound needs no cross-warp reduction.
        float ps = 1.f, pv_scale[2];
        if constexpr (Single) {
            fv0 = __uint_as_float(valid_scale(col));
            fv1 = __uint_as_float(valid_scale(col+1));
        } else if constexpr (Cache) {
            // Reuse each adjacent pair from the peak reduction for packing P.
            const float2 scales = reinterpret_cast<const float2*>(s.v.scale)[lane];
            const unsigned a = base+2*lane < count ? scale_bits(scales.x) : 0u;
            const unsigned b = base+2*lane+1 < count ? scale_bits(scales.y) : 0u;
            fv0 = __uint_as_float(__shfl_sync(0xffffffffu,a,col/2));
            fv1 = __uint_as_float(__shfl_sync(0xffffffffu,b,col/2));
            const float peak = __uint_as_float(__reduce_max_sync(0xffffffffu,max(a,b)));
            ps = fmaxf(peak*(1.f/255.f),FLT_MIN);
        } else {
            fv0 = __uint_as_float(valid_scale(col));
            fv1 = __uint_as_float(valid_scale(col+1));
        }
        if constexpr (Cache) {
            __syncthreads();
            if (!overlap_v)
                sparse_fetch<Bc,true,Cache,true>(s,s.k,mslot,row,layer,kv,groups,row_idx,base,count,pools,false);
        } else if (base+Bc < count)
            sparse_fetch<Bc,false,Cache>(s,s.k,next_slot,row,layer,kv,groups,row_idx,base+Bc,count,pools,direct_pools);
        // Late V occupies K[:,0:128]. Fill K[:,128:256] and its scales
        // during softmax, leaving just two copies per lane after the PV
        // barrier. Only branched or shadow rows need the general gather.
        const bool pipeline = overlap_v && base+Bc < count;
        auto gather_half = [&](unsigned first) {
            // A half warp copies two pairs from one pool. Reuse the page
            // lookup and source address for adjacent even/odd tokens.
            const unsigned slot = 2*(tid/8);
            const auto page = s.page[next_slot][tid/16];
            const uintptr_t src = uintptr_t(page)+k_src+16*first;
            auto* dst = reinterpret_cast<uint8_t*>(s.k.code);
            sparse_copy16(reinterpret_cast<uint4*>(dst+k_dst)+first,src,page && base+Bc+slot < count);
            sparse_copy16(reinterpret_cast<uint4*>(dst+(k_dst^16))+16+first,src+head_dim,
                          page && base+Bc+slot+1 < count);
        };
        if constexpr (Cache) {
            if (pipeline) {
                gather_half(8);
                sparse_fetch_scales(s,next_slot);
            }
            // Commit even an empty group. The next wait_group 0 drains all pending copies.
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        if constexpr (Cache) {
            static_assert(warps == 8);
            const float2 a = peak_slot(t4), b = peak_slot(t4+4);
            peaks[0] = warp_reduce<true,4>(fmaxf(a.x,b.x));
            peaks[1] = warp_reduce<true,4>(fmaxf(a.y,b.y));
        }
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            const unsigned h = m+8u*r;
            float next = maximum[r];
            if constexpr (Cache) {
                next = fmaxf(next,peaks[r]);
            } else {
#pragma unroll
                for (unsigned w = 0; w < warps; ++w) next = fmaxf(next,s.reduction[w][h]);
            }
            auto weight = [](float delta) {
                if constexpr (Cache) {
                    float result;
                    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(delta));
                    return result;
                } else return expf(delta);
            };
            const float alpha = weight(maximum[r]-next);
            maximum[r] = next;
            const float x = weight(dot[2*r]-next), y = weight(dot[2*r+1]-next);
            mass[r] = mass[r]*alpha+warp_reduce<false,4>(x+y);
            if constexpr (Single) {
                dot[2*r] = x*fv0;
                dot[2*r+1] = y*fv1;
                peaks[r] = warp_reduce<true,4>(fmaxf(dot[2*r],dot[2*r+1]));
            } else if constexpr (Cache) {
                const unsigned pc = col^((h%4)*16);
                const float inv = __frcp_rn(ps);
                const float u = (x*fv0)*inv, v = (y*fv1)*inv;
                const int a = __float2int_rn(u), b = __float2int_rn(v);
                const int da = __float2int_rn((u-a)*254.f), db = __float2int_rn((v-b)*254.f);
                *reinterpret_cast<uint16_t*>(&s.a.p[0][h][pc]) = __byte_perm(a,b,0x40);
                *reinterpret_cast<uint16_t*>(&s.a.p[1][h][pc]) = __byte_perm(da,db,0x40);
            } else {
                const unsigned p_col = col^((h%8u*8u)%Bc);
                *reinterpret_cast<uint32_t*>(&s.a.p[h][p_col]) =
                    bf16_pair(attention_bf16(x*fv0),attention_bf16(y*fv1));
            }
#pragma unroll
            for (unsigned i = 0; i < width/8u; ++i) {
                acc[i][2*r] *= alpha;
                acc[i][2*r+1] *= alpha;
            }
        }
        if constexpr (Single) {
            // Reuse the absent residual plane for eight partial maxima per
            // head. Scaling after folding V avoids losing small probabilities
            // when the token with the largest V scale has negligible mass.
            auto* partial = reinterpret_cast<float2*>(s.a.p[1]);
            if (!pair) partial[m*8+warp] = make_float2(peaks[0],peaks[1]);
            __syncthreads();
            const float2 a = partial[m*8+t4], b = partial[m*8+t4+4];
            pv_scale[0] = warp_reduce<true,4>(fmaxf(a.x,b.x));
            pv_scale[1] = warp_reduce<true,4>(fmaxf(a.y,b.y));
#pragma unroll
            for (unsigned r = 0; r < 2; ++r) {
                pv_scale[r] = fmaxf(pv_scale[r]*(1.f/255.f),FLT_MIN);
                const float inv = __frcp_rn(pv_scale[r]);
                const int x = __float2int_rn(dot[2*r]*inv);
                const int y = __float2int_rn(dot[2*r+1]*inv);
                *reinterpret_cast<uint16_t*>(&s.a.p[0][m+8*r][col^((m%4)*16)]) = __byte_perm(x,y,0x40);
            }
        }
        if constexpr (Cache) asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if constexpr (Cache) {
            // Each transposed 16-bit element holds two V channels. Matrices
            // 0/1 supply tokens (0,1)/(2,3) of each quartet, 2/3 the same
            // pairs 16 tokens later. Two PRMTs separate the channel bytes.
            // In K storage each 128-byte half row occupies a full 256-byte stride.
            const unsigned low = (v_read&127)+2*(v_read&~127u);
            // Specialize the two different V buffers and the K prefetch.
#pragma unroll
            for (unsigned k = 0; k < 64; k += 32) {
                const auto* data = k ? v_u32 : reinterpret_cast<const uint32_t*>(s.k.code);
                uint4 v[2];
#pragma unroll
                for (unsigned c = 0; c < 2; ++c) {
                    const unsigned offset = (k ? v_read : low)^(16*c);
                    const unsigned addr = unsigned(__cvta_generic_to_shared(data))+offset;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(v[c].x), "=r"(v[c].y), "=r"(v[c].z), "=r"(v[c].w)
                        : "r"(addr) : "memory");
                }
                if (!k && base+Bc < count) {
                    // All warps have consumed V[0:32]. Overlap K with both PV products.
                    __syncthreads();
                    if (pipeline) {
                        gather_half(0);
                        asm volatile("cp.async.commit_group;" ::: "memory");
                    } else sparse_fetch<Bc,false,Cache>(s,s.k,next_slot,row,layer,kv,groups,row_idx,base+Bc,count,pools,false);
                }
                // The second K32 toggles just bit 5 of the swizzled P address.
                const uint4 a = sparse_a(s.a.p[0][0],p_read^k);
                uint4 b;
                if constexpr (!Single) b = sparse_a(s.a.p[1][0],p_read^k);
#pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    const uint4 z = v[c/2];
                    const unsigned sel = c%2 ? 0x7531 : 0x6420;
                    const unsigned u = __byte_perm(z.x,z.y,sel), w = __byte_perm(z.z,z.w,sel);
                    int d[4]{};
                    sparse_mma<true>(d,a,u,w);
                    if constexpr (!Single) {
#pragma unroll
                        for (int& f : d) f *= 254;
                        sparse_mma(d,b,u,w);
                    }
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        acc[c][j] += float(d[j])*(Single ? pv_scale[j/2] : ps*(1.f/254.f));
                }
            }
        } else {
#pragma unroll
            for (unsigned k = 0; k < Bc; k += 16u) {
                const uint4 p = load_matrix(s.a.p,0u,k);
                const unsigned r0 = k+pair, r1 = r0+1u, r2 = r0+8u, r3 = r2+1u;
#pragma unroll
                for (unsigned st = 0; st < stripes; ++st) {
                    const unsigned u32_col = (warp*(width/4u)+st*8u+m)^(t4*8u);
                    const uint32_t v0 = v_u32[r0*64u+u32_col] ^ 0x80808080u;
                    const uint32_t v1 = v_u32[r1*64u+u32_col] ^ 0x80808080u;
                    const uint32_t v2 = v_u32[r2*64u+u32_col] ^ 0x80808080u;
                    const uint32_t v3 = v_u32[r3*64u+u32_col] ^ 0x80808080u;
#pragma unroll
                    for (unsigned c = 0; c < 4u; ++c) {
                        const unsigned b0 = s8_pair_to_bf16x2(v0,c,v1,c);
                        const unsigned b1 = s8_pair_to_bf16x2(v2,c,v3,c);
                        mma_m16n8k16_f32_bf16(acc[st*4u+c],p,b0,b1);
                    }
                }
            }
        }
        mslot = next_slot;
    }
    if (!pair) {
        s.reduction[warp][m] = mass[0];
        s.reduction[warp][m+8u] = mass[1];
    }
    __syncthreads();
    float inv[2]{};
#pragma unroll
    for (unsigned r = 0; r < 2u; ++r) {
#pragma unroll
        for (unsigned w = 0; w < warps; ++w) inv[r] += s.reduction[w][m+8u*r];
        inv[r] = 1.f/inv[r];
    }
    __syncthreads();
#pragma unroll
    for (unsigned st = 0; st < stripes; ++st) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned h = m+8u*(j/2u);
            const float iv = inv[j/2u];
            if constexpr (Cache) {
                const unsigned d_col = warp*width+4*t4+16*(j&1u);
                const unsigned c = 2*(j&1u), r = j&2u;
                *reinterpret_cast<float4*>(&tile.out[h][d_col]) =
                    make_float4(acc[c][r]*iv,acc[c+1][r]*iv,acc[c][r+1]*iv,acc[c+1][r+1]*iv);
            } else {
                const unsigned d_col = warp*width+st*32u+4u*(pair+(j&1u));
                *reinterpret_cast<float4*>(&tile.out[h][d_col]) =
                    make_float4(acc[st*4u+0u][j]*iv,acc[st*4u+1u][j]*iv,
                                acc[st*4u+2u][j]*iv,acc[st*4u+3u][j]*iv);
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned h = tid>>4; h < 12u; h += Bc/4u) {
        Vec v;
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) v.values[j] = tile.out[h][(tid&15u)*16u+j];
        if (rot) {
            if constexpr (Cache) sparse_rotate<true>(v);
            else v.inverse();
        }
        if constexpr (Cache) {
            // Q, gate and output are head-aligned arena rows. Keep the
            // original scalar sigmoid and multiply for each component.
#pragma unroll
            for (unsigned j = 0; j < 16u; j += 4) {
                const unsigned idx = offset+256u*h+j;
                float4 f = make_float4(v.values[j],v.values[j+1],v.values[j+2],v.values[j+3]);
                if (gate) {
                    const float4 g = *reinterpret_cast<const float4*>(gate+idx);
                    f.x *= sigmoid(g.x);
                    f.y *= sigmoid(g.y);
                    f.z *= sigmoid(g.z);
                    f.w *= sigmoid(g.w);
                }
                *reinterpret_cast<float4*>(out+idx) = f;
            }
        } else {
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned idx = offset+256u*h+j;
                out[idx] = v.values[j]*(gate ? sigmoid(gate[idx]) : 1.f);
            }
        }
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
bool qsa_single_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_INT8_PV");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

bool qsa_qreg4w_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_QREG4W");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

bool qsa_qreg4w_batch_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_QREG4W_BATCH");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

bool qsa_qreg4w_n16_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_QREG4W_N16");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

union SparseTile4W {
    struct Live {
        union {
            uint8_t q_init[2][16][256];
            uint4 v_code[64][16];
        };
        uint4 k_code[64][16];
        uint8_t q_lo[16][256], p[16][64];
        float q_scale[16], k_scale[64], v_scale[64];
        float4 peaks[32];
        uintptr_t page[33][16];
        uint8_t pos[33][16];
        unsigned direct;
    } live;
    float out[16][264];
};
static_assert(sizeof(SparseTile4W) <= 44544 && index_top_k == 512);

__device__ __forceinline__ uint4 ldmat_x4_trans(const void* p) {
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
    return v;
}

__device__ __forceinline__ float fast_ex2(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float fast_lg2(float x) {
    float r;
    asm("lg2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template<bool Value>
__device__ __forceinline__ void sparse_fetch4w(SparseTile4W::Live& s,unsigned sl,
        const BatchRow& row,unsigned layer,const Selection* groups,unsigned count,unsigned pools) {
    const unsigned tid = threadIdx.x, lane = tid&15u, base = sl*64u;
    auto copy = [&](unsigned slot,uintptr_t page,bool valid) {
        const unsigned swz = Value ? ((slot>>1)&6u)|(slot&1u) : slot&7u;
        auto* dst = &(Value ? s.v_code : s.k_code)[slot][lane^swz];
        const uintptr_t src = page+16u*lane+(Value ? offsetof(QsaPage,v) : 0);
        asm volatile("{ .reg .pred skip; setp.eq.u32 skip, %2, 0; "
                     "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, skip; }"
            :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(unsigned(valid)) : "memory");
    };
    if (s.direct) {
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
            const unsigned grp = (tid>>4)+8*g;
            const uintptr_t page = s.page[sl][grp];
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const unsigned slot = 4*grp+t;
                copy(slot,page+t*head_dim,page && base+slot < count);
            }
        }
        if (!Value && tid < 16) {
            const uintptr_t page = s.page[sl][tid];
            const unsigned pos = s.pos[sl][tid];
            const unsigned delta = unsigned(offsetof(QsaPlane,scale)-offsetof(QsaPlane,data))
                                   -pos*(head_dim-sizeof(float));
            // src-size zero fills the unused suffix of a partial final pool.
            const unsigned first = base+4*tid;
            const unsigned bytes = page && first < count ? 4*min(4u,count-first) : 0;
            auto scales = [&](float* dst,uintptr_t src) {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(unsigned(__cvta_generic_to_shared(dst+4*tid))), "l"(src), "r"(bytes) : "memory");
            };
            scales(s.k_scale,page+delta);
            scales(s.v_scale,page+delta+offsetof(QsaPage,v));
        }
    } else {
        // A branch can redirect individual tokens within one pool.
#pragma unroll 1
        for (unsigned slot = tid>>4; slot < 64; slot += 8) {
            const unsigned t = base+slot, j = t/4;
            unsigned pos = 0;
            const QsaPage* page = nullptr;
            if (t < count) {
                const unsigned id = pools <= index_top_k ? j : j == index_top_k ? pools :
                                    groups[blockIdx.x*index_top_k+j].group;
                page = row.page<QsaPage>(layer,id*4+t%4,pos);
            }
            copy(slot,page ? uintptr_t(page->k[blockIdx.y].data[pos]) : 0,page != nullptr);
            if (!Value && !lane) {
                if (page) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(unsigned(__cvta_generic_to_shared(s.k_scale+slot))),
                           "l"(page->k[blockIdx.y].scale+pos) : "memory");
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(unsigned(__cvta_generic_to_shared(s.v_scale+slot))),
                           "l"(page->v[blockIdx.y].scale+pos) : "memory");
                } else {
                    s.k_scale[slot] = s.v_scale[slot] = 0.f;
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ __launch_bounds__(128,hdlab::sm90_relax_blocks(3)) void attention_gqa12_sparse_qreg4w_kernel(
        const BatchRow* rows,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot) {
    extern __shared__ __align__(16) unsigned char sparse_storage[];
    auto& tile = *reinterpret_cast<SparseTile4W*>(sparse_storage);
    auto& s = tile.live;
    using Vec = quant::rht_kv::Warp<head_dim>;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned m = lane >> 2, t4 = lane & 3u, pair = t4 * 2u;
    // Grid is (n, kv_heads) so consecutive tokens share the same KV head in L2.
    const unsigned row_idx = blockIdx.x, kv = blockIdx.y;
    const auto& row = rows[row_idx];
    if (!row.pages) {
        const unsigned start = (row_idx*q_heads+kv*12)*head_dim;
        for (unsigned j = threadIdx.x; j < 12*head_dim; j += blockDim.x) out[start+j] = 0;
        return;
    }
    const unsigned length = row.pos+1u, pools = length/4u;
    const unsigned count = min(pools,index_top_k)*4u+length%4u;
    const unsigned offset = (row_idx*q_heads+kv*12u)*256u+(tid&15u)*16u;
    const bool direct_pools = !row.branches && !row.shadow;

    if (!tid) s.direct = direct_pools;
    if (direct_pools) {
        for (unsigned j = tid; j < (count+63)/64*16; j += 128) {
            unsigned pos = 0;
            const QsaPage* page = nullptr;
            if (4*j < count) {
                const unsigned id = pools <= index_top_k ? j : j == index_top_k ? pools :
                                    groups[row_idx*index_top_k+j].group;
                page = row.page<QsaPage>(layer,id*4,pos);
            }
            s.page[j/16][j%16] = page ? uintptr_t(page->k[kv].data[pos]) : 0;
            s.pos[j/16][j%16] = pos;
        }
    }
#pragma unroll 1
    for (unsigned h = tid>>4; h < 16u; h += 8u) {
        Vec v{};
        if (h < 12u) {
#pragma unroll
            for (unsigned j = 0; j < 16u; j += 4) {
                const float4 f = *reinterpret_cast<const float4*>(q+offset+256u*h+j);
                v.values[j] = f.x;
                v.values[j+1] = f.y;
                v.values[j+2] = f.z;
                v.values[j+3] = f.w;
            }
            sparse_rotate<false>(v);
        }
        float peak = 0;
#pragma unroll
        for (float f : v.values) peak = fmaxf(peak,fabsf(f));
        peak = __uint_as_float(__reduce_max_sync(0xffffu << (tid&16),__float_as_uint(peak)));
        const float scale = fmaxf(peak/127.f,FLT_MIN);
        const float inv = __frcp_rn(scale);
        if (!(tid&15u)) s.q_scale[h] = scale*(1.44269504f/254.f); // log2(e) for EX2
        uint4 high{}, low{};
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) {
            const float z = v.values[j]*inv;
            const int hi = __float2int_rn(z);
            reinterpret_cast<uint8_t*>(&high)[j] = uint8_t(hi);
            reinterpret_cast<uint8_t*>(&low)[j] = uint8_t(__float2int_rn((z-hi)*254.f));
        }
        *reinterpret_cast<uint4*>(&s.q_init[0][tid&15u][16*h]) = high;
        *reinterpret_cast<uint4*>(&s.q_lo[tid&15u][16*h]) = low;
    }
    __syncthreads();
    uint4 q_hi[8];
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) q_hi[k] = sparse_a(s.q_init[0][k*2],16*lane);
    sparse_fetch4w<false>(s,0,row,layer,groups,count,pools);
    float acc[8][4]{}, maximum[2] = {-INFINITY,-INFINITY}, mass[2]{};
    for (unsigned mslot = 0, base = 0; base < count; ++mslot, base += 64) {
        // K and scales ready. All warps have released q_init or the previous V.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        sparse_fetch4w<true>(s,mslot,row,layer,groups,count,pools);

        const unsigned col0 = warp * 16u + pair;
        const unsigned col1 = col0 + 8u;
        const unsigned k_read0 = (warp * 16u + (lane & 7u)) * 256u + 16u * ((lane >> 3) ^ (lane & 7u));
        float d0[4], d1[4];

        // Score two adjacent N8 tiles with each pair of Q fragments.
        auto get_qlo = [&](unsigned k) { return sparse_a(s.q_lo[2*k],16*lane); };
        auto scale = [](float value) {
            return __float_as_uint(value) < 0x7f800000u ? value : 0.f;
        };
        {
            int hi0[4]{}, hi1[4]{}, lo0[4]{}, lo1[4]{};
#pragma unroll
            for (unsigned k = 0; k < 8u; k += 2u) {
                const uint4 b0 = sparse_a(reinterpret_cast<const uint8_t*>(s.k_code),(k_read0 ^ (32u * k)));
                const uint4 b1 = sparse_a(reinterpret_cast<const uint8_t*>(s.k_code),((k_read0 + 8u * 256u) ^ (32u * k)));
                const uint4 ql0 = get_qlo(k), ql1 = get_qlo(k + 1);
                sparse_mma(hi0, q_hi[k],     b0.x, b0.y); sparse_mma(hi1, q_hi[k],     b1.x, b1.y);
                sparse_mma(lo0, ql0,         b0.x, b0.y); sparse_mma(lo1, ql0,         b1.x, b1.y);
                sparse_mma(hi0, q_hi[k + 1], b0.z, b0.w); sparse_mma(hi1, q_hi[k + 1], b1.z, b1.w);
                sparse_mma(lo0, ql1,         b0.z, b0.w); sparse_mma(lo1, ql1,         b1.z, b1.w);
            }
            const float fk00 = scale(s.k_scale[col0]) * (1.f / 16.f), fk01 = scale(s.k_scale[col0 + 1u]) * (1.f / 16.f);
            const float fk10 = scale(s.k_scale[col1]) * (1.f / 16.f), fk11 = scale(s.k_scale[col1 + 1u]) * (1.f / 16.f);
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                const float qs = s.q_scale[m + 8u * r];
                d0[2*r]   = base+col0 < count ? float(hi0[2*r] * 254 + lo0[2*r])     * qs * fk00 : -INFINITY;
                d0[2*r+1] = base+col0+1 < count ? float(hi0[2*r+1] * 254 + lo0[2*r+1]) * qs * fk01 : -INFINITY;
                d1[2*r]   = base+col1 < count ? float(hi1[2*r] * 254 + lo1[2*r])     * qs * fk10 : -INFINITY;
                d1[2*r+1] = base+col1+1 < count ? float(hi1[2*r+1] * 254 + lo1[2*r+1]) * qs * fk11 : -INFINITY;
            }
        }

        // A second maximum in log space gives the peak weighted V scale
        // before normalization, sharing the score reduction barrier.
        const float fv00 = scale(s.v_scale[col0]), fv01 = scale(s.v_scale[col0 + 1u]);
        const float fv10 = scale(s.v_scale[col1]), fv11 = scale(s.v_scale[col1 + 1u]);
        {
            const float lv00 = fv00 > 0.f ? fast_lg2(fv00) : -INFINITY;
            const float lv01 = fv01 > 0.f ? fast_lg2(fv01) : -INFINITY;
            const float lv10 = fv10 > 0.f ? fast_lg2(fv10) : -INFINITY;
            const float lv11 = fv11 > 0.f ? fast_lg2(fv11) : -INFINITY;
            float pks[2], lpv[2];
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                pks[r] = warp_reduce<true, 4>(fmaxf(fmaxf(d0[2*r], d0[2*r+1]), fmaxf(d1[2*r], d1[2*r+1])));
                lpv[r] = warp_reduce<true, 4>(fmaxf(fmaxf(d0[2*r] + lv00, d0[2*r+1] + lv01),
                                                 fmaxf(d1[2*r] + lv10, d1[2*r+1] + lv11)));
            }
            if (!pair) s.peaks[m * 4u + warp] = make_float4(pks[0], pks[1], lpv[0], lpv[1]);
        }

        // All K and scale reads complete. Keep two groups even on the last tile.
        __syncthreads();
        if (base+64 < count) sparse_fetch4w<false>(s,mslot+1,row,layer,groups,count,pools);
        else asm volatile("cp.async.commit_group;" ::: "memory");

        const float4 pk4 = s.peaks[m * 4u + t4];
        const float pks[2] = {warp_reduce<true, 4>(pk4.x), warp_reduce<true, 4>(pk4.y)};
        const float lpv[2] = {warp_reduce<true, 4>(pk4.z), warp_reduce<true, 4>(pk4.w)};

        float pv_scale[2];
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            const float next = fmaxf(maximum[r], pks[r]);
            const float shift = next == -INFINITY ? 0.f : next;
            const float alpha = next == -INFINITY ? 1.f : fast_ex2(maximum[r] - shift);
            maximum[r] = next;
            const float x0 = fast_ex2(d0[2*r] - shift), y0 = fast_ex2(d0[2*r+1] - shift);
            const float x1 = fast_ex2(d1[2*r] - shift), y1 = fast_ex2(d1[2*r+1] - shift);
            mass[r] = mass[r] * alpha + warp_reduce<false, 4>((x0 + y0) + (x1 + y1));
            const float ps = fmaxf(fast_ex2(lpv[r] - shift) * (1.002f / 255.f), FLT_MIN);
            pv_scale[r] = ps;
            const float inv = __frcp_rn(ps);
            const unsigned h = m + 8u * r;
            const int qa0 = min(255,max(0,__float2int_rn(x0 * fv00 * inv)));
            const int qb0 = min(255,max(0,__float2int_rn(y0 * fv01 * inv)));
            const int qa1 = min(255,max(0,__float2int_rn(x1 * fv10 * inv)));
            const int qb1 = min(255,max(0,__float2int_rn(y1 * fv11 * inv)));
            *reinterpret_cast<uint16_t*>(&s.p[h][col0 ^ ((m % 4u) * 16u)]) = __byte_perm(qa0, qb0, 0x40);
            *reinterpret_cast<uint16_t*>(&s.p[h][col1 ^ ((m % 4u) * 16u)]) = __byte_perm(qa1, qb1, 0x40);
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) { acc[i][2*r] *= alpha; acc[i][2*r+1] *= alpha; }
        }

        // Only V and packed P are needed now. Next K can remain in flight.
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        const unsigned row32 = (lane & 1u) + ((lane & 6u) << 1) + ((lane & 8u) >> 2) + (lane & 16u);
        const unsigned p_read = 64u * (lane & 15u) + 16u * ((lane >> 4) ^ (lane & 3u));
#pragma unroll
        for (unsigned k = 0; k < 64u; k += 32u) {
            const uint8_t* vbase = reinterpret_cast<const uint8_t*>(s.v_code[k]);
            const uint4 a = sparse_a(s.p[0],(p_read ^ (k ? 32u : 0u)));
#pragma unroll
            for (unsigned st = 0; st < 2u; ++st) {
                const unsigned vr = row32 * 256u + 16u * ((warp * 4u + 2u * st) ^ (lane & 7u));
                uint4 v[2];
                v[0] = ldmat_x4_trans(vbase + vr);
                v[1] = ldmat_x4_trans(vbase + (vr ^ 16u));
#pragma unroll
                for (unsigned c = 0; c < 4u; ++c) {
                    const uint4 z = v[c / 2u];
                    const unsigned sel = (c & 1u) ? 0x7531u : 0x6420u;
                    const unsigned u = __byte_perm(z.x, z.y, sel), w = __byte_perm(z.z, z.w, sel);
                    int d[4]{};
                    sparse_mma<true>(d, a, u, w);
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) acc[st * 4u + c][j] += float(d[j]) * pv_scale[j / 2u];
                }
            }
        }
    }

    // Peaks lie beyond the output overlay. Reuse them for the four partial masses.
    if (!pair) s.peaks[m*4+warp] = make_float4(mass[0],mass[1],0.f,0.f);
    __syncthreads();
    const float4 partial = s.peaks[m*4+t4];
    float inv[2] = {warp_reduce<false,4>(partial.x),warp_reduce<false,4>(partial.y)};
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) inv[r] = inv[r] > 0.f ? 1.f/inv[r] : 0.f;
#pragma unroll
    for (unsigned st = 0; st < 2u; ++st) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned h = m + 8u * (j / 2u);
            if (h < 12u) {
                const unsigned d_col = warp * 64u + st * 32u + 4u * t4 + 16u * (j & 1u);
                const unsigned c = st * 4u + 2u * (j & 1u), r = j & 2u;
                const float iv = inv[j / 2u];
                float4 o = make_float4(acc[c][r]*iv, acc[c+1][r]*iv, acc[c][r+1]*iv, acc[c+1][r+1]*iv);
                *reinterpret_cast<float4*>(&tile.out[h][d_col]) = o;
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned h = tid>>4; h < 12u; h += 8u) {
        Vec v;
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) v.values[j] = tile.out[h][(tid&15u)*16u+j];
        if (rot) sparse_rotate<true>(v);
#pragma unroll
        for (unsigned j = 0; j < 16u; j += 4) {
            const unsigned idx = offset+256u*h+j;
            float4 f = make_float4(v.values[j],v.values[j+1],v.values[j+2],v.values[j+3]);
            if (gate) {
                const float4 g = *reinterpret_cast<const float4*>(gate+idx);
                f.x *= sigmoid(g.x);
                f.y *= sigmoid(g.y);
                f.z *= sigmoid(g.z);
                f.w *= sigmoid(g.w);
            }
            *reinterpret_cast<float4*>(out+idx) = f;
        }
    }
}

bool qsa_prefill_opt() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_PREFILL_OPT");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

bool qsa_occ4_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_OCC4");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

#ifndef HDLAB_QSA_4W_V2
#define HDLAB_QSA_4W_V2 1
#endif

union SparseTile4W_Occ4 {
    struct Live {
        union {
            uint8_t q_init[2][16][256];
            uint4 v_code[64][16];
        };
        uint4 k_code[64][16];
        uint8_t q_lo[16][256], p[16][64];
        float q_scale[16], k_scale[64], v_scale[64];
        float4 peaks[32];
        static constexpr unsigned slots = HDLAB_QSA_4W_V2 ? 8 : 2;
        uintptr_t page[slots][16];
        uint8_t pos[slots][16];
        unsigned direct;
    } live;
    float out[16][264];
};
static_assert(sizeof(SparseTile4W_Occ4) <= 40960);

// Three groups of four warps cover the 48 heads of four consecutive queries.
// Both Q fragments stay in shared memory. All groups share the same KV tile.
union DenseQG4 {
    struct Group {
        uint8_t q_init[1][16][256], q_lo[16][256], p[16][64];
        float q_scale[16];
        float4 peaks[32];
    };
    struct Live {
        uint4 v_code[64][16], k_code[64][16];
        float k_scale[64], v_scale[64];
        uintptr_t page[2][16];
        uint8_t pos[2][16];
        Group group[3];
        static constexpr bool direct = true;
    } live;
    float out[48][264];
};

template<bool Value,class Live>
__device__ __forceinline__ void sparse_fetch4w_occ4(Live& s,unsigned sl,
        const BatchRow& row,unsigned layer,const Selection* groups,unsigned count,unsigned pools) {
    const unsigned tid = threadIdx.x, lane = tid&15u, base = sl*64u;
    auto copy = [&](unsigned slot,uintptr_t page,bool valid) {
        const unsigned swz = Value ? ((slot>>1)&6u)|(slot&1u) : slot&7u;
        auto* dst = &(Value ? s.v_code : s.k_code)[slot][lane^swz];
        const uintptr_t src = page+16u*lane+(Value ? offsetof(QsaPage,v) : 0);
        asm volatile("{ .reg .pred skip; setp.eq.u32 skip, %2, 0; "
                     "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, skip; }"
            :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(unsigned(valid)) : "memory");
    };
    if (s.direct) {
        const unsigned bank = sl % (sizeof(s.page)/sizeof(s.page[0]));
#pragma unroll
        for (unsigned g = 0; g < 2; ++g) {
            const unsigned grp = (tid>>4)+8*g;
            const uintptr_t page = s.page[bank][grp];
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const unsigned slot = 4*grp+t;
                copy(slot,page+t*head_dim,page && base+slot < count);
            }
        }
        if (!Value && tid < 16) {
            const uintptr_t page = s.page[bank][tid];
            const unsigned pos = s.pos[bank][tid];
            const unsigned delta = unsigned(offsetof(QsaPlane,scale)-offsetof(QsaPlane,data))
                                   -pos*(head_dim-sizeof(float));
            // src-size zero fills the unused suffix of a partial final pool.
            const unsigned first = base+4*tid;
            const unsigned bytes = page && first < count ? 4*min(4u,count-first) : 0;
            auto scales = [&](float* dst,uintptr_t src) {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(unsigned(__cvta_generic_to_shared(dst+4*tid))), "l"(src), "r"(bytes) : "memory");
            };
            scales(s.k_scale,page+delta);
            scales(s.v_scale,page+delta+offsetof(QsaPage,v));
        }
    } else {
        // A branch can redirect individual tokens within one pool.
#pragma unroll 1
        for (unsigned slot = tid>>4; slot < 64; slot += 8) {
            const unsigned t = base+slot, j = t/4;
            unsigned pos = 0;
            const QsaPage* page = nullptr;
            if (t < count) {
                const unsigned id = pools <= index_top_k ? j : j == index_top_k ? pools :
                                    groups[blockIdx.x*index_top_k+j].group;
                page = row.page<QsaPage>(layer,id*4+t%4,pos);
            }
            copy(slot,page ? uintptr_t(page->k[blockIdx.y].data[pos]) : 0,page != nullptr);
            if (!Value && !lane) {
                if (page) {
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(unsigned(__cvta_generic_to_shared(s.k_scale+slot))),
                           "l"(page->k[blockIdx.y].scale+pos) : "memory");
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(unsigned(__cvta_generic_to_shared(s.v_scale+slot))),
                           "l"(page->v[blockIdx.y].scale+pos) : "memory");
                } else {
                    s.k_scale[slot] = s.v_scale[slot] = 0.f;
                }
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool Dense,bool PackSat = false,class Tile>
__device__ __forceinline__ void attention_4w(Tile& tile,const BatchRow* rows,unsigned layer,
        const Selection* groups,const float* q,float* out,const float* gate,bool rot) {
    constexpr unsigned heads = Dense ? 16 : 12;
    const unsigned wg = Dense ? threadIdx.x/128u : 0u;
    auto& s = tile.live;
    auto& local = [&]() -> auto& {
        if constexpr (Dense) return s.group[wg];
        else return s;
    }();
    using Vec = quant::rht_kv::Warp<head_dim>;
    const unsigned tid = Dense ? threadIdx.x%128u : threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned m = lane >> 2, t4 = lane & 3u, pair = t4 * 2u;
    // Grid is (n, kv_heads) so consecutive tokens share the same KV head in L2.
    const unsigned row_idx = Dense ? blockIdx.x*4 : blockIdx.x, kv = blockIdx.y;
    const auto& row = rows[row_idx+(Dense ? 3 : 0)];
    // Dense groups require a contiguous host-validated prefix. Captured
    // decode has no host_rows and can only reach the single-row path.
    if constexpr (!Dense) if (!row.pages) {
        const unsigned start = (row_idx*q_heads+kv*12)*head_dim;
        for (unsigned j = threadIdx.x; j < 12*head_dim; j += blockDim.x) out[start+j] = 0;
        return;
    }
    const unsigned length = row.pos+1u, pools = length/4u;
    const unsigned count = min(pools,index_top_k)*4u+length%4u;
    auto offset = [&](unsigned h) {
        if constexpr (Dense) {
            const unsigned id = wg*16+h;
            return ((row_idx+id/12)*q_heads+kv*12u+id%12)*256u+(tid&15u)*16u;
        } else {
            return (row_idx*q_heads+kv*12u+h)*256u+(tid&15u)*16u;
        }
    };
    const bool direct_pools = Dense || (!row.branches && !row.shadow);

    if constexpr (!Dense) if (!tid) s.direct = direct_pools;
    // Two banks of four tiles. Resolve 64 pools per CTA while the
    // other bank feeds K and V. Dense groups retain single-tile staging.
    constexpr bool batched = !Dense && HDLAB_QSA_4W_V2;
    constexpr unsigned slots = batched ? 8 : 2;
    auto stage_pages = [&](unsigned slot) {
        const unsigned j = slot*16u+tid;
        unsigned pos = 0;
        const QsaPage* page = nullptr;
        if (4*j < count) {
            const unsigned id = Dense || pools <= index_top_k ? j : j == index_top_k ? pools :
                                groups[row_idx*index_top_k+j].group;
            page = row.page<QsaPage>(layer,id*4,pos);
        }
        s.page[(j/16) % slots][j%16] = page ? uintptr_t(page->k[kv].data[pos]) : 0;
        s.pos[(j/16) % slots][j%16] = pos;
    };
    if (direct_pools && threadIdx.x < (batched ? 64u : 16u)) stage_pages(0);
#pragma unroll 1
    for (unsigned h = tid>>4; h < 16u; h += 8u) {
        Vec v{};
        if (h < heads) {
#pragma unroll
            for (unsigned j = 0; j < 16u; j += 4) {
                const float4 f = *reinterpret_cast<const float4*>(q+offset(h)+j);
                v.values[j] = f.x;
                v.values[j+1] = f.y;
                v.values[j+2] = f.z;
                v.values[j+3] = f.w;
            }
            sparse_rotate<false>(v);
        }
        float peak = 0;
#pragma unroll
        for (float f : v.values) peak = fmaxf(peak,fabsf(f));
        peak = __uint_as_float(__reduce_max_sync(0xffffu << (tid&16),__float_as_uint(peak)));
        const float scale = fmaxf(peak/127.f,FLT_MIN);
        float inv;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(scale));
        if (!(tid&15u)) local.q_scale[h] = scale*(1.44269504f/254.f); // log2(e) for EX2
        uint4 high{}, low{};
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) {
            const float z = v.values[j]*inv;
            const int hi = __float2int_rn(z);
            reinterpret_cast<uint8_t*>(&high)[j] = uint8_t(hi);
            reinterpret_cast<uint8_t*>(&low)[j] = uint8_t(__float2int_rn((z-hi)*254.f));
        }
        *reinterpret_cast<uint4*>(&local.q_init[0][tid&15u][16*h]) = high;
        *reinterpret_cast<uint4*>(&local.q_lo[tid&15u][16*h]) = low;
    }
    __syncthreads();
    uint4 q_hi[8];
#pragma unroll
    for (unsigned k = 0; k < 8; ++k)
        if constexpr (!Dense) q_hi[k] = sparse_a(local.q_init[0][k*2],16*lane);
    auto high = [&](unsigned k) {
        if constexpr (Dense) return sparse_a(local.q_init[0][k*2],16*lane);
        else return q_hi[k];
    };
    if constexpr (Dense) {
        if (!wg) sparse_fetch4w_occ4<false>(s,0,row,layer,groups,count,pools);
    } else {
        sparse_fetch4w_occ4<false>(s,0,row,layer,groups,count,pools);
    }
    float acc[8][4]{}, maximum[2] = {-INFINITY,-INFINITY}, mass[2]{};
    for (unsigned mslot = 0, base = 0; base < count; ++mslot, base += 64) {
        // K and scales ready. All warps have released q_init or the previous V.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if constexpr (Dense) {
            if (!wg) sparse_fetch4w_occ4<true>(s,mslot,row,layer,groups,count,pools);
        } else {
            sparse_fetch4w_occ4<true>(s,mslot,row,layer,groups,count,pools);
        }

        if constexpr (batched) {
            // The wait/barrier above retires all readers of the old bank.
            if (direct_pools && tid < 64 && !(mslot & 3u) && base+256u < count) stage_pages(mslot+4u);
        }
        const unsigned col0 = warp * 16u + pair;
        const unsigned col1 = col0 + 8u;
        const unsigned k_read0 = (warp * 16u + (lane & 7u)) * 256u + 16u * ((lane >> 3) ^ (lane & 7u));
        float d0[4], d1[4];

        // Score two adjacent N8 tiles with each pair of Q fragments.
        auto get_qlo = [&](unsigned k) { return sparse_a(local.q_lo[2*k],16*lane); };
        auto scale = [](float value) {
            return __float_as_uint(value) < 0x7f800000u ? value : 0.f;
        };
        {
            int hi0[4]{}, hi1[4]{}, lo0[4]{}, lo1[4]{};
#pragma unroll
            for (unsigned k = 0; k < 8u; k += 2u) {
                const uint4 b0 = sparse_a(reinterpret_cast<const uint8_t*>(s.k_code),(k_read0 ^ (32u * k)));
                const uint4 b1 = sparse_a(reinterpret_cast<const uint8_t*>(s.k_code),((k_read0 + 8u * 256u) ^ (32u * k)));
                const uint4 ql0 = get_qlo(k);
                uint4 ql1;
                if constexpr (!batched) ql1 = get_qlo(k + 1);
                sparse_mma(hi0, high(k),     b0.x, b0.y); sparse_mma(hi1, high(k),     b1.x, b1.y);
                if constexpr (batched) ql1 = get_qlo(k + 1);
                sparse_mma(lo0, ql0,         b0.x, b0.y); sparse_mma(lo1, ql0,         b1.x, b1.y);
                sparse_mma(hi0, high(k + 1), b0.z, b0.w); sparse_mma(hi1, high(k + 1), b1.z, b1.w);
                sparse_mma(lo0, ql1,         b0.z, b0.w); sparse_mma(lo1, ql1,         b1.z, b1.w);
            }
            const float fk00 = scale(s.k_scale[col0]) * (1.f / 16.f), fk01 = scale(s.k_scale[col0 + 1u]) * (1.f / 16.f);
            const float fk10 = scale(s.k_scale[col1]) * (1.f / 16.f), fk11 = scale(s.k_scale[col1 + 1u]) * (1.f / 16.f);
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                const unsigned limit = Dense ? count-3+(wg*16+m+8*r)/12 : count;
                const float qs = local.q_scale[m + 8u * r];
                d0[2*r]   = base+col0 < limit ? float(hi0[2*r] * 254 + lo0[2*r])     * qs * fk00 : -INFINITY;
                d0[2*r+1] = base+col0+1 < limit ? float(hi0[2*r+1] * 254 + lo0[2*r+1]) * qs * fk01 : -INFINITY;
                d1[2*r]   = base+col1 < limit ? float(hi1[2*r] * 254 + lo1[2*r])     * qs * fk10 : -INFINITY;
                d1[2*r+1] = base+col1+1 < limit ? float(hi1[2*r+1] * 254 + lo1[2*r+1]) * qs * fk11 : -INFINITY;
            }
        }

        // A second maximum in log space gives the peak weighted V scale
        // before normalization, sharing the score reduction barrier.
        const float fv00 = scale(s.v_scale[col0]), fv01 = scale(s.v_scale[col0 + 1u]);
        const float fv10 = scale(s.v_scale[col1]), fv11 = scale(s.v_scale[col1 + 1u]);
        {
            const float lv00 = fv00 > 0.f ? fast_lg2(fv00) : -INFINITY;
            const float lv01 = fv01 > 0.f ? fast_lg2(fv01) : -INFINITY;
            const float lv10 = fv10 > 0.f ? fast_lg2(fv10) : -INFINITY;
            const float lv11 = fv11 > 0.f ? fast_lg2(fv11) : -INFINITY;
            float pks[2], lpv[2];
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
                pks[r] = warp_reduce<true, 4>(fmaxf(fmaxf(d0[2*r], d0[2*r+1]), fmaxf(d1[2*r], d1[2*r+1])));
                lpv[r] = warp_reduce<true, 4>(fmaxf(fmaxf(d0[2*r] + lv00, d0[2*r+1] + lv01),
                                                 fmaxf(d1[2*r] + lv10, d1[2*r+1] + lv11)));
            }
            if (!pair) local.peaks[m * 4u + warp] = make_float4(pks[0], pks[1], lpv[0], lpv[1]);
        }

        if constexpr (!batched) {
            if (direct_pools && threadIdx.x < 16 && base+64u < count) stage_pages(mslot+1u);
        }
        // All K and scale reads complete. Keep two groups even on the last tile.
        __syncthreads();
        if (!wg && base+64 < count) sparse_fetch4w_occ4<false>(s,mslot+1,row,layer,groups,count,pools);
        else asm volatile("cp.async.commit_group;" ::: "memory");

        const float4 pk4 = local.peaks[m * 4u + t4];
        const float pks[2] = {warp_reduce<true, 4>(pk4.x), warp_reduce<true, 4>(pk4.y)};
        const float lpv[2] = {warp_reduce<true, 4>(pk4.z), warp_reduce<true, 4>(pk4.w)};

        auto exp2_score = [](float x) {
            if constexpr (!batched) return fast_ex2(x);
            float y;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
            return y;
        };
        float pv_scale[2];
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            const float next = fmaxf(maximum[r], pks[r]);
            const float shift = next == -INFINITY ? 0.f : next;
            const bool changed = next != maximum[r] && maximum[r] != -INFINITY;
            const float alpha = changed ? exp2_score(maximum[r] - shift) : 1.f;
            maximum[r] = next;
            const float x0 = exp2_score(d0[2*r] - shift), y0 = exp2_score(d0[2*r+1] - shift);
            const float x1 = exp2_score(d1[2*r] - shift), y1 = exp2_score(d1[2*r+1] - shift);
            mass[r] = mass[r] * alpha + warp_reduce<false, 4>((x0 + y0) + (x1 + y1));
            const float ps = fmaxf(exp2_score(lpv[r] - shift) * (1.002f / 255.f), FLT_MIN);
            pv_scale[r] = ps;
            float inv;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(ps));
            const unsigned h = m + 8u * r;
            auto pack = [](int a,int b) -> uint16_t {
                if constexpr (PackSat) {
                    // PTX places the second operand in the low byte.
                    unsigned bytes;
                    asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(bytes) : "r"(b), "r"(a));
                    return uint16_t(bytes);
                }
                return __byte_perm(min(255,max(0,a)),min(255,max(0,b)),0x40);
            };
            *reinterpret_cast<uint16_t*>(&local.p[h][col0 ^ ((m % 4u) * 16u)]) =
                pack(__float2int_rn(x0 * fv00 * inv),__float2int_rn(y0 * fv01 * inv));
            *reinterpret_cast<uint16_t*>(&local.p[h][col1 ^ ((m % 4u) * 16u)]) =
                pack(__float2int_rn(x1 * fv10 * inv),__float2int_rn(y1 * fv11 * inv));
            if (changed) {
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) { acc[i][2*r] *= alpha; acc[i][2*r+1] *= alpha; }
            }
        }

        // Only V and packed P are needed now. Next K can remain in flight.
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        int d_acc[8][4]{};
        const unsigned row32 = (lane & 1u) + ((lane & 6u) << 1) + ((lane & 8u) >> 2) + (lane & 16u);
        const unsigned p_read = 64u * (lane & 15u) + 16u * ((lane >> 4) ^ (lane & 3u));
#pragma unroll
        for (unsigned k = 0; k < 64u; k += 32u) {
            const uint8_t* vbase = reinterpret_cast<const uint8_t*>(s.v_code[k]);
            const uint4 a = sparse_a(local.p[0],(p_read ^ (k ? 32u : 0u)));
#pragma unroll
            for (unsigned st = 0; st < 2u; ++st) {
                const unsigned vr = row32 * 256u + 16u * ((warp * 4u + 2u * st) ^ (lane & 7u));
                uint4 v[2];
                v[0] = ldmat_x4_trans(vbase + vr);
                v[1] = ldmat_x4_trans(vbase + (vr ^ 16u));
#pragma unroll
                for (unsigned c = 0; c < 4u; ++c) {
                    const uint4 z = v[c / 2u];
                    const unsigned sel = (c & 1u) ? 0x7531u : 0x6420u;
                    const unsigned u = __byte_perm(z.x, z.y, sel), w = __byte_perm(z.z, z.w, sel);
                    sparse_mma<true>(d_acc[st * 4u + c], a, u, w);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                acc[i][j] += float(d_acc[i][j]) * pv_scale[j / 2u];
        }
    }

    // Peaks lie beyond the output overlay. Reuse them for the four partial masses.
    if (!pair) local.peaks[m*4+warp] = make_float4(mass[0],mass[1],0.f,0.f);
    __syncthreads();
    const float4 partial = local.peaks[m*4+t4];
    if constexpr (Dense) __syncthreads(); // output overlay can overwrite another group's peaks
    float inv[2] = {warp_reduce<false,4>(partial.x),warp_reduce<false,4>(partial.y)};
#pragma unroll
    for (unsigned r = 0; r < 2; ++r) inv[r] = inv[r] > 0.f ? 1.f/inv[r] : 0.f;
#pragma unroll
    for (unsigned st = 0; st < 2u; ++st) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned h = m + 8u * (j / 2u);
            if (h < heads) {
                const unsigned d_col = warp * 64u + st * 32u + 4u * t4 + 16u * (j & 1u);
                const unsigned c = st * 4u + 2u * (j & 1u), r = j & 2u;
                const float iv = inv[j / 2u];
                float4 o = make_float4(acc[c][r]*iv, acc[c+1][r]*iv, acc[c][r+1]*iv, acc[c+1][r+1]*iv);
                *reinterpret_cast<float4*>(&tile.out[wg*16+h][d_col]) = o;
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned h = tid>>4; h < heads; h += 8u) {
        Vec v;
#pragma unroll
        for (unsigned j = 0; j < 16u; ++j) v.values[j] = tile.out[wg*16+h][(tid&15u)*16u+j];
        if (rot) sparse_rotate<true>(v);
#pragma unroll
        for (unsigned j = 0; j < 16u; j += 4) {
            const unsigned idx = offset(h)+j;
            float4 f = make_float4(v.values[j],v.values[j+1],v.values[j+2],v.values[j+3]);
            if (gate) {
                const float4 g = *reinterpret_cast<const float4*>(gate+idx);
                f.x *= sigmoid(g.x);
                f.y *= sigmoid(g.y);
                f.z *= sigmoid(g.z);
                f.w *= sigmoid(g.w);
            }
            if constexpr (batched) __stcs(reinterpret_cast<float4*>(out+idx), f);
            else *reinterpret_cast<float4*>(out+idx) = f;
        }
    }
}
template<bool PackSat>
__global__ __launch_bounds__(128, hdlab::sm90_relax_blocks(4)) void attention_gqa12_sparse_qreg4w_occ4_kernel(
        const BatchRow* rows,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot) {
    extern __shared__ __align__(16) unsigned char sparse_storage[];
    attention_4w<false,PackSat>(*reinterpret_cast<SparseTile4W_Occ4*>(sparse_storage),rows,layer,groups,q,out,gate,rot);
}

__global__ __launch_bounds__(384,hdlab::sm90_relax_blocks(2)) void attention_gqa12_dense_qg4_occ2_kernel(
        const BatchRow* rows,unsigned layer,const float* q,float* out,const float* gate,bool rot) {
    extern __shared__ __align__(16) unsigned char sparse_storage[];
    attention_4w<true>(*reinterpret_cast<DenseQG4*>(sparse_storage),rows,layer,nullptr,q,out,gate,rot);
}

bool qsa_qg4_occ2_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_QSA_QG4_OCC2");
        return !v || *v != '0';
    }();
    return enabled;
}

std::atomic<bool> qg4_ready{false};

cudaError_t launch_prefix(const BatchRow* rows,unsigned n,unsigned prefix,unsigned layer,const Selection* groups,
                          const float* q,float* out,const float* gate,bool rot,cudaStream_t stream) {
    if (prefix) {
        attention_gqa12_dense_qg4_occ2_kernel<<<dim3(prefix/4,kv_heads),384,sizeof(DenseQG4),stream>>>(
            rows,layer,q,out,gate,rot);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess) return error;
    }
    if (prefix == n) return cudaSuccess;
    const auto off = size_t(prefix)*q_heads*head_dim;
    const auto* selected = groups ? groups+size_t(prefix)*index_top_k : nullptr;
    const dim3 grid(n-prefix,kv_heads);
    if (n >= 128 && qsa_prefill_opt())
        attention_gqa12_sparse_qreg4w_occ4_kernel<true><<<grid,128,sizeof(SparseTile4W_Occ4),stream>>>(
            rows+prefix,layer,selected,q+off,out+off,gate ? gate+off : nullptr,rot);
    else
        attention_gqa12_sparse_qreg4w_occ4_kernel<false><<<grid,128,sizeof(SparseTile4W_Occ4),stream>>>(
            rows+prefix,layer,selected,q+off,out+off,gate ? gate+off : nullptr,rot);
    return cudaGetLastError();
}
#endif

// Four heads per CTA. Pack 16 MMA rows as 16 tokens x 1 head
// or 4 x 4. Fewer distinct tokens bound the sparse union at long contexts.
// Each quartet of warps splits the feature dimension into 64-wide stripes.
struct Prefill16 {
    // Absolute pool IDs stay 32-bit. Only window-local offsets enter list.
    static constexpr unsigned window = 4096;
    static_assert(pool_ratio == 4 && window <= 65536 && window%512 == 0);
    struct Head {
        float scores[4][16][20], alpha[16];
        uint16_t p[16][16];
    };
    union {
        uint16_t q[4][16][264];
        struct {
            union {
                AttentionTile::KV bf16[3];
                struct {
                    AttentionTile::KV decoded;
                    uint4 code[3][512];
                    float scale[3][32];
                } packed;
            };
            Head head[4];
            unsigned mask[window], prefix[16], size;
            uint16_t list[window];
        } live;
        float out[4][16][264];
    };
    unsigned length[16], limit, stop;
};

// Compact in token order, independently of selection rank or warp scheduling.
// One bit per query, including partial pools (masked again at token granularity).
__device__ __forceinline__ void prefill_union(Prefill16& tile,const Selection* groups,
        unsigned first,unsigned begin,unsigned start,unsigned end) {
    auto& s = tile.live;
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const unsigned wlen = end-start, span = (wlen+blockDim.x-1)/blockDim.x;
    for (unsigned i = tid; i < wlen; i += blockDim.x) s.mask[i] = 0;
    __syncthreads();
    const unsigned r = tid/32;
    if (r >= begin && r < tile.stop) {
        const unsigned length = tile.length[r], pools = length/pool_ratio;
        bool sparse = pools > index_top_k;
#ifdef HDLAB_QWEN38_PROD_PARITY
        // Only the dense parity fixture bypasses the production top-K cap.
        sparse = sparse && groups;
#endif
        const unsigned stop = min(pools,end);
        for (unsigned j = (sparse ? 0u : start)+lane; j < (sparse ? index_top_k : stop); j += 32) {
            const unsigned id = sparse ? groups[(first+r)*index_top_k+j].group : j;
            if (id >= start && id < stop) atomicOr(s.mask+(id-start),1u<<r);
        }
        if (!lane && length%pool_ratio && pools >= start && pools < end)
            atomicOr(s.mask+(pools-start),1u<<r);
    }
    __syncthreads();
    unsigned bits = 0;
    const unsigned first_id = tid*span, stop_id = min(first_id+span,wlen);
    for (unsigned id = first_id; id < stop_id; ++id)
        if (s.mask[id]) bits |= 1u<<(id-first_id);
    unsigned sum = __popc(bits);
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned a = __shfl_up_sync(0xffffffffu,sum,d);
        if (lane >= d) sum += a;
    }
    if (lane == 31) s.prefix[warp] = sum;
    if (!__syncthreads_or(bits != 0)) {
        if (!tid) s.size = 0;
        __syncthreads();
        return;
    }
    if (!warp) {
        unsigned v = lane < blockDim.x/32 ? s.prefix[lane] : 0;
#pragma unroll
        for (unsigned d = 1; d < 16; d *= 2) {
            const unsigned a = __shfl_up_sync(0xffffffffu,v,d);
            if (lane >= d) v += a;
        }
        if (lane < 16) s.prefix[lane] = v;
        if (lane == 15) s.size = v;
    }
    __syncthreads();
    unsigned off = (warp ? s.prefix[warp-1] : 0)+sum-__popc(bits);
    while (bits) {
        s.list[off++] = first_id+__ffs(bits)-1;
        bits &= bits-1;
    }
    __syncthreads();
}

template<class P,unsigned Rows = 16>
__global__ __launch_bounds__(32*Rows,1) void attention_gqa12_q16_kernel(
        const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,const float* q,
        float* out,const float* gate,bool rot) {
    extern __shared__ Prefill16 storage[];
    auto& tile = storage[0];
    auto& s = tile.live;
    using Vec = quant::rht_kv::Warp<head_dim>;
    constexpr bool compressed = std::is_same_v<P,QsaPage>;
    const unsigned tid = threadIdx.x, lane = tid%16, m = tid%32/4, pair = 2*(tid%4);
    const unsigned h = tid/128, warp = tid/32%4, dim = warp*64;
    static_assert(Rows == 4 || Rows == 16);
    constexpr unsigned per_group = 16/Rows;
    const unsigned first = blockIdx.y*Rows, count = min(Rows,n-first), kv = blockIdx.x/3;
    const unsigned row = tid/16%Rows, head = tid/(16*Rows);
    auto group = [](unsigned i) { return i/per_group; };
    auto packed_row = [&](unsigned i) { return row+(i%per_group)*Rows; };
    const unsigned offset = ((first+row)*q_heads+blockIdx.x*4+head)*head_dim+lane*16;
    if (tid < 16) tile.length[tid] = tid < count && rows[first+tid].pages != nullptr ? rows[first+tid].pos+1 : 0;
#pragma unroll
    for (unsigned i = 0; i < 4; i += 2) {
        Vec v{};
        if (row < count) {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) v.values[j] = q[offset+i*head_dim+j];
            if constexpr (compressed) v.rotate();
        }
#pragma unroll
        for (unsigned j = 0; j < 16; ++j)
            tile.q[group(head+i)][packed_row(head+i)][lane*16+j] = attention_bf16(v.values[j]);
    }
    __syncthreads();
    uint4 query[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) query[i] = attention_a(tile.q[h],m,dim+16*i+pair);
    __syncthreads();
    float acc[8][4]{}, maximum = -INFINITY, sum = 0;
    auto& sm = s.head[h];
    const unsigned r = tid%128/8, t = tid%8;
    const unsigned length = tile.length[r%Rows];
    // Never coalesce different sequences or branch-local page mappings.
    for (unsigned begin = 0; begin < count;) {
        const auto& meta = rows[first+begin];
        if (!tid) {
            unsigned stop = begin+1, limit = tile.length[begin];
            while (stop < count && !meta.branches && !rows[first+stop].branches &&
                   rows[first+stop].pages == meta.pages) {
                limit = max(limit,tile.length[stop]);
                ++stop;
            }
            tile.stop = stop;
            tile.limit = limit;
        }
        __syncthreads();
        const unsigned next_begin = tile.stop, limit = tile.limit;
        // Query and selection pointers are chunk-relative. KV positions are absolute.
        const unsigned pools = limit/pool_ratio+unsigned(limit%pool_ratio != 0);
        for (unsigned start = 0; start < pools; start += Prefill16::window) {
            prefill_union(tile,groups,first,begin,start,min(pools,start+Prefill16::window));
            if (!s.size) continue;
            // A group per 16 tokens. Keep two groups outstanding while
            // consuming the oldest. Empty commits drain the final two tiles.
            auto fetch = [&](unsigned base) {
#pragma unroll
                for (unsigned loader = tid; loader < 512; loader += 32*Rows) {
                    const unsigned slot = loader/16%16;
                    const unsigned bank = base/4%3, j = base+slot/4;
                    if (base < s.size) {
                        const unsigned token = j < s.size ? (start+s.list[j])*4+slot%4 : limit;
                        if constexpr (compressed) {
                            auto* dst = &s.packed.code[bank][loader];
                            auto* scale = &s.packed.scale[bank][loader/16];
                            if (token < limit) {
                                unsigned pos;
                                const auto* page = meta.page<P>(layer,token,pos);
                                const auto& plane = loader < 256 ? page->k[kv] : page->v[kv];
                                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                    :: "r"(unsigned(__cvta_generic_to_shared(dst))),
                                       "l"(plane.data[pos]+16*lane) : "memory");
                                if (!lane)
                                    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                                        :: "r"(unsigned(__cvta_generic_to_shared(scale))),
                                           "l"(plane.scale+pos) : "memory");
                            } else {
                                *dst = {};
                                if (!lane) *scale = 1.f;
                            }
                        } else {
                            auto& buf = s.bf16[bank];
                            auto* dst = loader < 256 ? buf.k[slot] : buf.v[slot];
                            if (token < limit) {
                                unsigned pos;
                                const auto* page = meta.page<P>(layer,token,pos);
                                stage_attention<true>(dst,loader < 256 ? page->k[kv] : page->v[kv],pos);
                            } else {
                                reinterpret_cast<uint4*>(dst)[lane] = {};
                                reinterpret_cast<uint4*>(dst)[lane+16] = {};
                            }
                        }
                    }
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };
            fetch(0);
            fetch(4);
            fetch(8);
            for (unsigned base = 0; base < s.size; base += 4) {
                const unsigned bank = base/4%3;
                asm volatile("cp.async.wait_group 2;" ::: "memory");
                __syncthreads();
                auto& cache = compressed ? s.packed.decoded : s.bf16[bank];
                if constexpr (compressed) {
#pragma unroll 1
                    for (unsigned loader = tid; loader < 512; loader += 32*Rows) {
                        const unsigned slot = loader/16%16;
                        unpack_attention(loader < 256 ? cache.k[slot] : cache.v[slot],
                                         s.packed.code[bank][loader],s.packed.scale[bank][loader/16]);
                    }
                    __syncthreads();
                    fetch(base+12);
                }
                float dot[2][4]{};
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const auto* src = cache.k[lane]+dim+16*i+8*(tid/16%2);
                    uint4 b;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                        : "r"(uint32_t(__cvta_generic_to_shared(src))) : "memory");
                    mma_m16n8k16_f32_bf16(dot[0],query[i],b.x,b.z);
                    mma_m16n8k16_f32_bf16(dot[1],query[i],b.y,b.w);
                }
#pragma unroll
                for (unsigned i = 0; i < 2; ++i)
#pragma unroll
                    for (unsigned j = 0; j < 4; ++j)
                        sm.scores[warp][m+8*(j/2)][8*i+pair+j%2] = dot[i][j];
                __syncthreads();
                float score[2];
#pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    const unsigned x = t+8*i, j = base+x/4;
                    const unsigned id = j < s.size ? s.list[j] : 0;
                    const bool valid = j < s.size && (s.mask[id] & (1u<<(r%Rows))) &&
                                       (start+id)*4+x%4 < length;
                    const float a = sm.scores[0][r][x]+sm.scores[1][r][x]+
                                    sm.scores[2][r][x]+sm.scores[3][r][x];
                    score[i] = valid ? a*(1.f/16) : -INFINITY;
                }
                attention_softmax_pv(sm,cache.v,score,maximum,sum,acc);
                if constexpr (!compressed) {
                    __syncthreads();
                    fetch(base+12);
                }
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        begin = next_begin;
    }
    if (!t) sm.alpha[r] = sum ? 1.f/sum : 0.f;
    __syncthreads();
    const float inv0 = sm.alpha[m], inv1 = sm.alpha[m+8];
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            tile.out[h][m+8*(j/2)][dim+i*8+pair+j%2] = acc[i][j]*(j < 2 ? inv0 : inv1);
    __syncthreads();
    if (row >= count) return;
#pragma unroll
    for (unsigned i = 0; i < 4; i += 2) {
        Vec v;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) v.values[j] = tile.out[group(head+i)][packed_row(head+i)][lane*16+j];
        if constexpr (compressed) if (rot) v.inverse();
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned idx = offset+i*head_dim+j;
            out[idx] = v.values[j]*(gate ? sigmoid(gate[idx]) : 1.f);
        }
    }
}

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
namespace kv_rht = quant::rht_kv::detail;

// Transpose the codec's sign words once, so adjacent coordinates can
// index the same word without a dynamically indexed register array.
constexpr unsigned inverse_mask(unsigned base) {
    unsigned bits = 0;
    for (unsigned j = 0; j < 32; ++j)
        bits |= ((kv_rht::sign_word(j%16) >> ((base+j)/16)) & 1u) << j;
    return bits;
}
__device__ __constant__ unsigned inverse_masks[8] = {
    inverse_mask(0),inverse_mask(32),inverse_mask(64),inverse_mask(96),
    inverse_mask(128),inverse_mask(160),inverse_mask(192),inverse_mask(224)
};

__device__ __forceinline__ float inverse_finish(float x,bool shift,unsigned sign) {
    x *= shift ? 32.f : 0x1p-4f;
    if (shift) x = kv_rht::clamp_overflow(x);
    return __uint_as_float(__float_as_uint(x) ^ (sign << 31));
}

__device__ __forceinline__ float warp_step(float x,unsigned d) {
    const float peer = __shfl_xor_sync(0xffffffffu,x,d);
    return threadIdx.x & d ? peer-x : x+peer;
}

__device__ __forceinline__ void butterfly(float& a,float& b) {
    const float t = a+b;
    b = a-b;
    a = t;
}

__device__ __forceinline__ void fwht256(float4& a,float4& b) {
    auto half = [](float4& v) {
        butterfly(v.x,v.y); butterfly(v.z,v.w);
        butterfly(v.x,v.z); butterfly(v.y,v.w);
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2)
            v = {warp_step(v.x,d),warp_step(v.y,d),warp_step(v.z,d),warp_step(v.w,d)};
    };
    half(a); half(b);
    butterfly(a.x,b.x); butterfly(a.y,b.y); butterfly(a.z,b.z); butterfly(a.w,b.w);
}

__device__ __forceinline__ float2 split_weight(const AttentionPartial* src,unsigned parts,
                                              unsigned h,unsigned lane) {
    const float mass = lane < parts ? src[lane].mass[h] : 0.f;
    const float peak = lane < parts ? src[lane].maximum[h] : -INFINITY;
    if (parts > 32) {
        const unsigned i = lane+32;
        const float mass1 = i < parts ? src[i].mass[h] : 0.f;
        const float peak1 = i < parts ? src[i].maximum[h] : -INFINITY;
        const float maximum = warp_reduce<true>(fmaxf(peak,peak1));
        const float s0 = mass == 0.f ? 0.f : expf(peak-maximum);
        const float s1 = mass1 == 0.f ? 0.f : expf(peak1-maximum);
        const float sum = warp_reduce(mass*s0+mass1*s1);
        return {mass == 0.f ? 0.f : s0/sum,mass1 == 0.f ? 0.f : s1/sum};
    }
    const float maximum = warp_reduce<true>(peak);
    const float scale = mass == 0.f ? 0.f : expf(peak-maximum);
    const float sum = warp_reduce(mass*scale);
    return {mass == 0.f ? 0.f : scale/sum,0.f};
}

// One warp per query head. The three groups of eight warps share one
// scale and integer sum, but each performs an independent H2048.
__global__ __launch_bounds__(768)
void attention_gqa12_epi_kernel(const AttentionPartial* work,unsigned parts,const float* gate,
                               bool rot,bool sparse,
                               const uint8_t* signs,fitq10::sm80::PrequantPlan pq) {
    static_assert(q_heads == 24 && head_dim == 256);
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32, row = blockIdx.x;
    const unsigned q = warp*64+lane, start = row*1536+q;
    if (!row)
        for (uint64_t i = tid; i < pq.num_cnt; i += 768) pq.split_cnt[i] = 0;
    float4 a{}, b{};
    const auto* src = work+(row*kv_heads+warp/12)*parts;
    const unsigned h = warp%12;
    const float2 weight = split_weight(src,parts,h,lane);
    auto accumulate = [&](unsigned i,float w) {
        const auto* p = reinterpret_cast<const float4*>(src[i].value[h]);
        const float4 l = p[lane], r = p[lane+32];
        a.x += w*l.x; a.y += w*l.y; a.z += w*l.z; a.w += w*l.w;
        b.x += w*r.x; b.y += w*r.y; b.z += w*r.z; b.w += w*r.w;
    };
    if (sparse) {
        // Warp-wide ballots visit nonzero splits in ascending order.
        auto visit = [&](float w,unsigned base) {
            uint32_t mask = __ballot_sync(0xffffffffu,w != 0.f);
            while (mask) {
                const unsigned i = __ffs(mask)-1u;
                mask &= mask-1u;
                accumulate(base+i,__shfl_sync(0xffffffffu,w,i));
            }
        };
        visit(weight.x,0);
        if (parts > 32) visit(weight.y,32);
    } else {
        for (unsigned i = 0; i < parts; ++i) {
            const float w = __shfl_sync(0xffffffffu,i < 32 ? weight.x : weight.y,i%32);
            if (w) accumulate(i,w);
        }
    }
    if (rot) {
        auto large = [](float4 v) {
            return kv_rht::needs_shift(v.x) || kv_rht::needs_shift(v.y) ||
                   kv_rht::needs_shift(v.z) || kv_rht::needs_shift(v.w);
        };
        const bool shift = __any_sync(0xffffffffu,large(a) || large(b));
        if (shift) {
            auto down = [](float4 v) -> float4 {
                return {v.x*0x1p-9f,v.y*0x1p-9f,v.z*0x1p-9f,v.w*0x1p-9f};
            };
            a = down(a); b = down(b);
        }
        fwht256(a,b);
        auto finish = [&](float4 v,unsigned j) -> float4 {
            const unsigned mask = inverse_masks[j/8] >> (4*(j%8));
            return {inverse_finish(v.x,shift,mask),inverse_finish(v.y,shift,mask>>1),
                    inverse_finish(v.z,shift,mask>>2),inverse_finish(v.w,shift,mask>>3)};
        };
        a = finish(a,lane); b = finish(b,lane+32);
    }
    auto gated = [&](float4 v,unsigned j) -> float4 {
        const float4 g = reinterpret_cast<const float4*>(gate)[j];
        return {v.x*sigmoid(g.x),v.y*sigmoid(g.y),v.z*sigmoid(g.z),v.w*sigmoid(g.w)};
    };
    a = gated(a,start); b = gated(b,start+32);
    using namespace fitq10::sm80;
    auto sign = [&](float4 v,unsigned j) -> float4 {
        return {fneg_if(v.x,signs,j),fneg_if(v.y,signs,j+1),
                fneg_if(v.z,signs,j+2),fneg_if(v.w,signs,j+3)};
    };
    a = sign(a,q*4); b = sign(b,q*4+128);
    fwht256(a,b);
    __shared__ float4 exchange[3][768];
    rht_exchange<1>(a,b,exchange[0]);
    rht_exchange<2>(a,b,exchange[1]);
    rht_exchange<4>(a,b,exchange[2]);
    __shared__ float maxima[24];
    __shared__ int sums[24];
    auto peak = [](float4 v) { return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))); };
    const float m = rht_decode_max(fmaxf(peak(a),peak(b)),maxima,24);
    auto pack = [&](float4 v) {
        return make_char4(quantize_rne(v.x,m),quantize_rne(v.y,m),quantize_rne(v.z,m),quantize_rne(v.w,m));
    };
    auto* dst = reinterpret_cast<char4*>(pq.x.xq+row*pq.x.stride);
    const unsigned base = (warp/8)*512+(tid%256);
    const char4 l = pack(a), r = pack(b);
    dst[base] = l; dst[base+256] = r;
    int sum = __reduce_add_sync(0xffffffffu,l.x+l.y+l.z+l.w+r.x+r.y+r.z+r.w);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = __reduce_add_sync(0xffffffffu,lane < 24 ? sums[lane] : 0);
        if (!lane) {
            pq.x.xsum[row] = sum;
            pq.x.xamax[row] = m;
        }
    }
}
#endif

__global__ void attention_gqa12_combine_kernel(const AttentionPartial* work,unsigned parts,
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                                               float* out,const float* gate,bool rot,const BatchRow* rows = nullptr) {
    if (rows && direct_row(rows[0])) return;
#else
                                               float* out,const float* gate,bool rot) {
#endif
    const unsigned tid = threadIdx.x, h = blockIdx.x%12;
    const unsigned start = (blockIdx.y*q_heads+blockIdx.x)*head_dim;
    const auto* src = work+(blockIdx.y*kv_heads+blockIdx.x/12)*parts;
    __shared__ float weight[max_splits], result[head_dim];
    if (tid < 32) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const float2 w = split_weight(src,parts,h,tid);
        weight[tid] = w.x;
        if (parts > 32) weight[tid+32] = w.y;
#else
        const float mass = tid < parts ? src[tid].mass[h] : 0.f;
        const float peak = tid < parts ? src[tid].maximum[h] : -INFINITY;
        const float maximum = warp_reduce<true>(peak);
        const float scale = mass == 0.f ? 0.f : expf(peak-maximum);
        const float sum = warp_reduce(mass*scale);
        weight[tid] = mass == 0.f ? 0.f : scale/sum;
#endif
    }
    __syncthreads();
    float y = 0.f;
    for (unsigned i = 0; i < parts; ++i)
        if (weight[i] != 0.f) y += weight[i]*src[i].value[h][tid];
    if (rot) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const bool shift = __syncthreads_or(kv_rht::needs_shift(y));
        if (shift) y *= 0x1p-9f;
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) y = warp_step(y,d);
        // Each warp exchanges contiguous lanes with its partner warp.
#pragma unroll
        for (unsigned d = 32; d < head_dim; d *= 2) {
            result[tid] = y;
            __syncthreads();
            const float peer = result[tid^d];
            y = tid & d ? peer-y : y+peer;
            if (d < 128) __syncthreads();
        }
        y = inverse_finish(y,shift,inverse_masks[tid/32] >> (tid%32));
    }
    out[start+tid] = y*(gate ? sigmoid(gate[start+tid]) : 1.f);
#else
        result[tid] = y;
        __syncthreads();
        if (tid >= 16) return;
        quant::rht_kv::Warp<head_dim> vec;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) vec.values[j] = result[tid*16+j];
        vec.inverse();
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned idx = start+tid*16+j;
            out[idx] = vec.values[j]*(gate ? sigmoid(gate[idx]) : 1.f);
        }
    } else out[start+tid] = y*(gate ? sigmoid(gate[start+tid]) : 1.f);
#endif
}
#endif

// Sparse simulation uses the same ordered reductions as host.
__global__ void sparse_query_kernel(const Cell* cells, unsigned n, float key, float* out) {
    float sum = 0, mass = 0;
    for (unsigned j = 0; j < n; ++j) accumulate_cell(cells[j],key,sum,mass);
    *out = sum/mass;
}
__global__ void head_kernel(float* logits, uint32_t center) {
    const auto i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < vocab) logits[i] = synthetic_logit(i,center);
}
#ifndef HDLAB_MODEL_QWEN4_35B
std::atomic<bool> q16_ready{false}, sparse64_ready{false};

template<unsigned Rows = 16>
cudaError_t launch_q16(const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,
                       const float* q,float* out,const float* gate,RhtKvPolicy policy,cudaStream_t stream) {
    const dim3 grid(kv_heads*3,(n+Rows-1)/Rows);
    if (policy.kv_format == KvFormat::Bf16)
        attention_gqa12_q16_kernel<Bf16Page,Rows><<<grid,32*Rows,sizeof(Prefill16),stream>>>(
            rows,n,layer,groups,q,out,gate,false);
    else
        attention_gqa12_q16_kernel<QsaPage,Rows><<<grid,32*Rows,sizeof(Prefill16),stream>>>(
            rows,n,layer,groups,q,out,gate,rotate_v(policy));
    return cudaGetLastError();
}
#endif
#if HDLAB_FAST_FMAD
template<bool CoalW>
void launch_wy_prep(DeviceGdn b,unsigned slots,bool packed,cudaStream_t stream) {
    const dim3 grid(gdn_heads,slots);
    const bool full = b.sequences == 1 && !b.sequence_base && !(b.tokens%32);
    if (packed) {
        if (full) gdn_wy_prep_kernel<true,true,CoalW><<<grid,256,0,stream>>>(b);
        else gdn_wy_prep_kernel<false,true,CoalW><<<grid,256,0,stream>>>(b);
    } else if (full && !((uintptr_t(b.k)|uintptr_t(b.q)|uintptr_t(b.v))&15))
        gdn_wy_prep_kernel<true,false,CoalW><<<grid,256,0,stream>>>(b);
    else
        gdn_wy_prep_kernel<false,false,CoalW><<<grid,256,0,stream>>>(b);
}
#endif
} // namespace
#if HDLAB_FAST_FMAD && (defined(HDLAB_QWEN38_PROD_PARITY) || defined(HDLAB_QWEN38_TEST_GDN32))
cudaError_t test_gdn_wy_prep(DeviceGdn b,bool packed,bool coalw) {
    const unsigned slots = (b.tokens+31)/32+b.sequences-1;
    if (coalw) launch_wy_prep<true>(b,slots,packed,nullptr);
    else launch_wy_prep<false>(b,slots,packed,nullptr);
    return cudaGetLastError();
}

// Reuse the same prepared tiles for both geometries without changing the cached toggle.
cudaError_t test_gdn_recur64(DeviceGdn b,bool compact,bool wide) {
    const unsigned slots = (b.tokens+31)/32+b.sequences-1;
    auto run = [&]<class State,bool Compact = false>() {
        if (wide)
            gdn_wy_recur64_v64_kernel<State,Compact><<<dim3(gdn_heads,2,b.sequences),256>>>(b,slots);
        else
            gdn_wy_recur64_kernel<State,Compact><<<dim3(gdn_heads,4,b.sequences),128>>>(b,slots);
    };
    if (!b.bf16_state) run.operator()<float>();
    else if (compact) run.operator()<StateBF16,true>();
    else run.operator()<StateBF16>();
    return cudaGetLastError();
}
#endif
#ifdef HDLAB_QWEN38_PROD_PARITY
bool test_gdn_resources(bool (*check)(const char*,const void*,unsigned,int)) {
    // Three 31,232-byte static tiles fit even with a 100 KiB SM partition.
#if HDLAB_FAST_FMAD
    if (!check("GDN compact",reinterpret_cast<const void*>(gdn_wy_recur64_kernel<StateBF16,true>),128,2))
        return false;
#endif
    return check("GDN WY prep full",reinterpret_cast<const void*>(gdn_wy_prep_kernel<true>),256,3) &&
#if HDLAB_FAST_FMAD
           check("GDN WY V64 FP32",reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<float>),256,2) &&
           check("GDN WY V64 BF16",reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<StateBF16>),256,2) &&
           check("GDN WY V64 compact",reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<StateBF16,true>),256,2) &&
           check("GDN WY prep CoalW full BF16",reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,true,true>),256,4) &&
           check("GDN WY prep CoalW BF16",reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,true,true>),256,4) &&
           check("GDN WY prep CoalW full FP32",reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,false,true>),256,4) &&
           check("GDN WY prep CoalW FP32",reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,false,true>),256,4) &&
           check("GDN WY prep full BF16",reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,true>),256,3) &&
           check("GDN WY prep BF16",reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,true>),256,3) &&
#endif
           check("GDN WY prep",reinterpret_cast<const void*>(gdn_wy_prep_kernel<false>),256,3) &&
           check("GDN WY recur64 FP32",reinterpret_cast<const void*>(gdn_wy_recur64_kernel<float>),128,2) &&
           check("GDN WY recur64 BF16",reinterpret_cast<const void*>(gdn_wy_recur64_kernel<StateBF16>),128,2) &&
           check("GDN WY recur",reinterpret_cast<const void*>(gdn_wy_recur_kernel<float>),128,1) &&
           check("GDN scan stream",reinterpret_cast<const void*>(scan_decode_kernel<true>),scan_threads,1) &&
           check("GDN scan",reinterpret_cast<const void*>(scan_decode_kernel<false>),scan_threads,1);
}
cudaError_t test_q16(const BatchRow* rows,unsigned n,const Selection* groups,const float* q,
                     float* out,const float* gate,RhtKvPolicy policy) {
    return launch_q16(rows,n,0,groups,q,out,gate,policy,nullptr);
}
#endif
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_PROD_PARITY) && defined(HDLAB_QWEN38_FIXED_TILES)
cudaError_t test_qreg4w(const BatchRow* rows,unsigned n,const Selection* groups,const float* q,
                        float* out,const float* gate,bool rot) {
    attention_gqa12_sparse_qreg4w_kernel<<<dim3(n,kv_heads),128,sizeof(SparseTile4W)>>>(
        rows,0,groups,q,out,gate,rot);
    return cudaGetLastError();
}
cudaError_t test_qg4(const BatchRow* rows,unsigned n,unsigned layer,const float* q,float* out,
                     const float* gate,bool dense) {
    return launch_prefix(rows,n,dense ? n&~3u : 0,layer,nullptr,q,out,gate,true,nullptr);
}
cudaError_t test_qreg4w_occ4(const BatchRow* rows,unsigned n,const Selection* groups,const float* q,
                        float* out,const float* gate,bool rot,float* optimized) {
    attention_gqa12_sparse_qreg4w_occ4_kernel<false><<<dim3(n,kv_heads),128,sizeof(SparseTile4W_Occ4)>>>(
        rows,0,groups,q,out,gate,rot);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    attention_gqa12_sparse_qreg4w_occ4_kernel<true><<<dim3(n,kv_heads),128,sizeof(SparseTile4W_Occ4)>>>(
        rows,0,groups,q,optimized,gate,rot);
    return cudaGetLastError();
}
#endif
#if HDLAB_FAST_FMAD
struct GdnOptions {
    static bool enabled(const char* name) {
        const char* v = std::getenv(name);
        return !v || std::strcmp(v,"0") != 0;
    }
    bool balanced = enabled("HDLAB_GDN_FAST");
    bool chunk64 = enabled("HDLAB_GDN_CHUNK64");
    bool prefill = enabled("HDLAB_GDN_PREFILL_FAST");
};

static const GdnOptions& gdn_options() {
    static const GdnOptions options;
    return options;
}

inline bool gdn_prep_coalw_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_GDN_PREP_COALW");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

static bool gdn_v64_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_GDN_V64");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}
#endif

#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
void configure_qsa_splits() {
    (void)qsa_split64();
    (void)qsa_tile_split_short();
    (void)qsa_epi_sparse_v1();
}

const void* qsa_epilogue_kernel_ptr() {
    return reinterpret_cast<const void*>(attention_gqa12_epi_kernel);
}
#endif

cudaError_t configure_kernels() {
#if HDLAB_FAST_FMAD
    (void)gdn_options();
    (void)gdn_v64_fast();
    (void)gdn_prep_coalw_fast();
#endif
    int device, capacity;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    status = cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
    if (status != cudaSuccess) return status;
#ifndef HDLAB_MODEL_QWEN4_35B
    if (capacity >= int(sizeof(Prefill16))) {
        for (const void* fn : {reinterpret_cast<const void*>(attention_gqa12_q16_kernel<QsaPage,4>),
                               reinterpret_cast<const void*>(attention_gqa12_q16_kernel<Bf16Page,4>),
                               reinterpret_cast<const void*>(attention_gqa12_q16_kernel<QsaPage>),
                               reinterpret_cast<const void*>(attention_gqa12_q16_kernel<Bf16Page>)}) {
            status = configure_sm80_kernel_attrs(fn,sizeof(Prefill16));
            if (status != cudaSuccess) return status;
        }
    }
    const bool wide = capacity >= int(sizeof(SparseTile<64>));
    if (wide) {
        status = configure_sm80_kernel_attrs(
            reinterpret_cast<const void*>(attention_gqa12_sparse_kernel<64>),sizeof(SparseTile<64>));
        if (status != cudaSuccess) return status;
        status = configure_sm80_kernel_attrs(
            reinterpret_cast<const void*>(attention_gqa12_sparse_kernel<64,true>),sizeof(SparseTile<64,true>));
        if (status != cudaSuccess) return status;
        status = cudaFuncSetAttribute(attention_gqa12_sparse_kernel<64,true>,
                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
        if (status != cudaSuccess) return status;
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        (void)qsa_c1_direct();
        (void)qsa_single_fast();
        (void)qsa_qreg4w_fast();
        (void)qsa_qreg4w_batch_fast();
        (void)qsa_qreg4w_n16_fast();
        (void)qsa_occ4_fast();
        (void)qsa_prefill_opt();
        (void)qsa_qg4_occ2_fast();
        if (capacity >= int(sizeof(DenseQG4))) {
            status = cudaFuncSetAttribute(attention_gqa12_dense_qg4_occ2_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(DenseQG4));
            if (status != cudaSuccess) return status;
            status = cudaFuncSetAttribute(attention_gqa12_dense_qg4_occ2_kernel,
                                          cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared);
            if (status != cudaSuccess) return status;
            int occ = 0;
            qg4_ready = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &occ,attention_gqa12_dense_qg4_occ2_kernel,384,sizeof(DenseQG4)) == cudaSuccess && occ >= 2;
        }
        if (capacity >= int(sizeof(SparseTile4W_Occ4))) {
            for (auto fn : {attention_gqa12_sparse_qreg4w_occ4_kernel<false>,
                            attention_gqa12_sparse_qreg4w_occ4_kernel<true>}) {
                status = cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(SparseTile4W_Occ4));
                if (status != cudaSuccess) return status;
                status = cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared);
                if (status != cudaSuccess) return status;
            }
        }
        status = cudaFuncSetAttribute(attention_gqa12_sparse_qreg4w_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(SparseTile4W));
        if (status != cudaSuccess) return status;
        status = cudaFuncSetAttribute(attention_gqa12_sparse_qreg4w_kernel,
                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
        if (status != cudaSuccess) return status;
        status = configure_sm80_kernel_attrs(
            reinterpret_cast<const void*>(attention_gqa12_sparse_kernel<64,true,true>),sizeof(SparseTile<64,true>));
        if (status != cudaSuccess) return status;
        status = cudaFuncSetAttribute(attention_gqa12_sparse_kernel<64,true,true>,
                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
        if (status != cudaSuccess) return status;
#endif
        status = cudaFuncSetAttribute(attention_gqa12_sparse_kernel<64>,
                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
        if (status != cudaSuccess) return status;
    }
    status = configure_sm80_kernel_attrs(
        reinterpret_cast<const void*>(attention_gqa12_sparse_kernel<32>),sizeof(SparseTile<32>));
    if (status != cudaSuccess) return status;
    sparse64_ready = wide;
    q16_ready = capacity >= int(sizeof(Prefill16));
#endif
    int l2_bytes;
    status = cudaDeviceGetAttribute(&l2_bytes,cudaDevAttrL2CacheSize,device);
    if (status != cudaSuccess) return status;
    gdn_l2_bytes = l2_bytes;
    // Four 37 KiB recurrence CTAs need more than the default 132 KiB
    // carveout on SM80. SM86 can still hold two at its maximum.
    status = cudaFuncSetAttribute(gdn_wy_recur_kernel<float>,cudaFuncAttributePreferredSharedMemoryCarveout,
                                  cudaSharedmemCarveoutMaxShared);
    if (status != cudaSuccess) return status;
    status = cudaFuncSetAttribute(gdn_wy_recur_kernel<StateBF16>,cudaFuncAttributePreferredSharedMemoryCarveout,
                                  cudaSharedmemCarveoutMaxShared);
    if (status != cudaSuccess) return status;
    for (auto fn : {
#if HDLAB_FAST_FMAD
                    reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<float>),
                    reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<StateBF16>),
                    reinterpret_cast<const void*>(gdn_wy_recur64_v64_kernel<StateBF16,true>),
                    reinterpret_cast<const void*>(gdn_wy_recur64_kernel<StateBF16,true>),
#endif
                    reinterpret_cast<const void*>(gdn_wy_recur64_kernel<float>),
                    reinterpret_cast<const void*>(gdn_wy_recur64_kernel<StateBF16>),
                    reinterpret_cast<const void*>(gdn_wy_recur_kernel<float,true>),
                    reinterpret_cast<const void*>(gdn_wy_recur_kernel<StateBF16,true>)}) {
        status = cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared);
        if (status != cudaSuccess) return status;
    }
    const void* kernels[] = {
        reinterpret_cast<const void*>(sample_rows),reinterpret_cast<const void*>(sample_greedy_kernel),
        reinterpret_cast<const void*>(sample_greedy_reduce_kernel),
#if HDLAB_FAST_FMAD
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,true,true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,true,true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,false,true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,false,true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<true,true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<false,true>),
#endif
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<true>),
        reinterpret_cast<const void*>(gdn_wy_prep_kernel<false>),
        reinterpret_cast<const void*>(scan_decode_kernel<true,StateBF16>),
        reinterpret_cast<const void*>(scan_decode_kernel<false,StateBF16>),
        reinterpret_cast<const void*>(scan_fast_kernel<false,StateBF16>),
        reinterpret_cast<const void*>(scan_fast_kernel<true,StateBF16>),
        reinterpret_cast<const void*>(scan_fast_replay_kernel<StateBF16>),
        reinterpret_cast<const void*>(scan_kernel<false,StateBF16>),
        reinterpret_cast<const void*>(scan_kernel<true,StateBF16>),
        reinterpret_cast<const void*>(scan_decode_kernel<true>),
        reinterpret_cast<const void*>(scan_decode_kernel<false>),
        reinterpret_cast<const void*>(scan_fast_kernel<false>),
        reinterpret_cast<const void*>(scan_fast_kernel<true>),
        reinterpret_cast<const void*>(scan_fast_replay_kernel<float>),
        reinterpret_cast<const void*>(scan_kernel<false>),
        reinterpret_cast<const void*>(scan_kernel<true>), reinterpret_cast<const void*>(router_topk_kernel<experts,top_k>),
        reinterpret_cast<const void*>(router_topk_kernel<experts,top_k,true>),
#ifndef HDLAB_MODEL_QWEN4_35B
        reinterpret_cast<const void*>(attention_gqa12_prefill_kernel<QsaPage,2>),
        reinterpret_cast<const void*>(attention_gqa12_prefill_kernel<Bf16Page,2>),
        reinterpret_cast<const void*>(attention_gqa12_split_kernel<QsaPage>),
        reinterpret_cast<const void*>(attention_gqa12_split_kernel<Bf16Page>),
        reinterpret_cast<const void*>(attention_gqa12_combine_kernel),
#endif
        reinterpret_cast<const void*>(attention_kernel<QsaPage>),
        reinterpret_cast<const void*>(attention_kernel<Bf16Page>), reinterpret_cast<const void*>(head_kernel),
        reinterpret_cast<const void*>(sparse_query_kernel), reinterpret_cast<const void*>(ple_kernel),
        reinterpret_cast<const void*>(moe_combine_kernel)
    };
    for (auto fn : kernels) {
        const auto status = configure_sm80_kernel_attrs(fn,0);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
cudaError_t launch_sample(const SampleInput* input,const SampleBuffers* buffers,
                          SampleOutput* result,SampleStatus* code,cudaStream_t stream,bool greedy) {
    if (greedy) {
        sample_greedy_kernel<<<greedy_blocks,256,0,stream>>>(input,buffers,result,code);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        sample_greedy_reduce_kernel<<<1,greedy_blocks,0,stream>>>(input,buffers,result,code);
    }
    else if (parallel_sampler_enabled()) return launch_sample_parallel(input,buffers,result,code,1,stream);
    else sample_rows<<<1,1,0,stream>>>(input,buffers,result,code,1);
    return cudaGetLastError();
}
cudaError_t launch_ple(const float* x, PleProjection* out, uint32_t rows, cudaStream_t stream) {
    if (!x || !out || !rows) return cudaErrorInvalidValue;
    ple_kernel<<<(rows+127)/128,128,0,stream>>>(x,out,rows);
    return cudaGetLastError();
}
cudaError_t launch_combine(const float* dbuf, float* out, uint32_t rows, uint32_t width,
                           cudaStream_t stream) {
    if (!dbuf || !out || !width || !rows || rows > 65535) return cudaErrorInvalidValue;
    moe_combine_kernel<<<dim3((width+127)/128,rows),128,0,stream>>>(dbuf,out,width);
    return cudaGetLastError();
}
template<class State>
static cudaError_t launch_gdn_typed(DeviceGdn b, cudaStream_t stream, bool fast,
                                    [[maybe_unused]] bool* compact_out = nullptr
#if HDLAB_FAST_FMAD
                                    , bool bf16_qkv = false
#endif
                                    ) {
    const bool gated = (fast || b.fast) && b.gate_z && b.dim == 128 &&
                       !b.replay.count && !b.device_replay && !b.path;
    const bool fast_ok = (fast || b.fast) && state_dim == 128 && b.dim == 128 &&
                         !b.replay.count && !b.device_replay && !b.path;
    const bool ordinary_wy = fast_ok && b.verify_kind == VerifyKind::None;
    const bool ordinary = fast_ok &&
                          (b.verify_kind == VerifyKind::None || b.verify_kind == VerifyKind::Chain);
    const bool replay_fast = (fast || b.fast) && state_dim == 128 && b.dim == 128 &&
                             !b.gate_z && !b.path && b.batch &&
                             (b.replay.count || b.device_replay) &&
                             b.verify_kind == VerifyKind::Chain &&
                             b.heads == gdn_heads && b.keys == key_heads;
#if HDLAB_FAST_FMAD
    if (bf16_qkv && (!b.batch || !ordinary_wy || gated || b.sequences != 1 ||
                     ((uintptr_t(b.q)|uintptr_t(b.k)|uintptr_t(b.v))&15u)))
        return cudaErrorInvalidValue;
#endif
    if (b.batch) {
        const unsigned n = (b.replay.count || b.device_replay) ? gdn_layers : b.sequences;
        if (!n || !b.k || !b.v || !b.decay || !b.beta ||
            (!b.replay.count && !b.device_replay && (!b.q || !b.out))) return cudaErrorInvalidValue;
        if (replay_fast) {
            scan_fast_replay_kernel<State><<<dim3(gdn_heads*32,n),128,0,stream>>>(b);
            return cudaGetLastError();
        }
        if (ordinary_wy && !gated && b.heads == gdn_heads && b.keys == key_heads &&
            b.work && !(reinterpret_cast<uintptr_t>(b.work)%alignof(WyChunk)) &&
            b.tokens >= 64 && b.tokens <= context && b.tokens > b.sequences &&
            (b.tokens+31)/32+b.sequences-1 <= 65535) {
            const unsigned slots = (b.tokens+31)/32+b.sequences-1;
            const uint64_t need = uint64_t(gdn_heads)*slots*sizeof(WyChunk);
            if (need <= b.work_bytes) {
#if HDLAB_FAST_FMAD
                if (gdn_prep_coalw_fast()) launch_wy_prep<true>(b,slots,bf16_qkv,stream);
                else launch_wy_prep<false>(b,slots,bf16_qkv,stream);
#else
                if (b.sequences == 1 && !b.sequence_base && !(b.tokens%32) &&
                    !((uintptr_t(b.k)|uintptr_t(b.q)|uintptr_t(b.v))&15))
                    gdn_wy_prep_kernel<true><<<dim3(gdn_heads,slots),256,0,stream>>>(b);
                else
                    gdn_wy_prep_kernel<false><<<dim3(gdn_heads,slots),256,0,stream>>>(b);
#endif
                const auto status = cudaGetLastError();
                if (status != cudaSuccess) return status;
#if HDLAB_FAST_FMAD
                const auto& options = gdn_options();
                const bool balanced = options.balanced, chunk64 = options.chunk64;
#else
                static const bool balanced = [] {
                    const char* value = std::getenv("HDLAB_GDN_FAST");
                    return !value || value[0] != '0' || value[1] != '\0';
                }();
                const dim3 grid(gdn_heads,8,b.sequences);
                static const bool chunk64 = [] {
                    const char* value = std::getenv("HDLAB_GDN_CHUNK64");
                    return !value || value[0] != '0' || value[1] != '\0';
                }();
#endif
                if (balanced && chunk64) {
#if HDLAB_FAST_FMAD
                    if constexpr (compact_state<State>) {
                        if (compact_out && options.prefill && !(uintptr_t(b.out)&7)) {
                            *compact_out = true;
                            if (gdn_v64_fast())
                                gdn_wy_recur64_v64_kernel<State,true><<<dim3(gdn_heads,2,b.sequences),256,0,stream>>>(b,slots);
                            else
                                gdn_wy_recur64_kernel<State,true><<<dim3(gdn_heads,4,b.sequences),128,0,stream>>>(b,slots);
                            return cudaGetLastError();
                        }
                    }
                    if (gdn_v64_fast()) {
                        gdn_wy_recur64_v64_kernel<State><<<dim3(gdn_heads,2,b.sequences),256,0,stream>>>(b,slots);
                        return cudaGetLastError();
                    }
#endif
                    gdn_wy_recur64_kernel<State><<<dim3(gdn_heads,4,b.sequences),128,0,stream>>>(b,slots);
#if HDLAB_FAST_FMAD
                } else if (balanced)
                    gdn_wy_recur_kernel<State,true><<<dim3(gdn_heads,8,b.sequences),128,0,stream>>>(b,slots);
                else
                    gdn_wy_recur_kernel<State><<<dim3(gdn_heads,8,b.sequences),128,0,stream>>>(b,slots);
#else
                } else if (balanced)
                    gdn_wy_recur_kernel<State,true><<<grid,128,0,stream>>>(b,slots);
                else
                    gdn_wy_recur_kernel<State><<<grid,128,0,stream>>>(b,slots);
#endif
                return cudaGetLastError();
            }
        }
#if HDLAB_FAST_FMAD
        if (bf16_qkv) return cudaErrorInvalidValue;
#endif
        if (ordinary_wy && !gated && b.heads == gdn_heads && b.keys == key_heads &&
            !b.sequence_base && n == b.tokens &&
            !((uintptr_t(b.k)|uintptr_t(b.q)|uintptr_t(b.v)|uintptr_t(b.out))&15)) {
            const dim3 grid(gdn_heads*scan_ctas,n);
            const unsigned l2 = gdn_l2_bytes.load(std::memory_order_relaxed);
#if HDLAB_FAST_FMAD
            if ((!compact_state<State> || GdnOptions::enabled("HDLAB_GDN_SCAN_STREAM")) &&
                l2 && uint64_t(n)*stored_recurrent_bytes(compact_state<State>) > l2)
#else
            if (l2 && uint64_t(n)*stored_recurrent_bytes(compact_state<State>) > l2)
#endif
                scan_decode_kernel<true,State><<<grid,scan_threads,0,stream>>>(b);
            else
                scan_decode_kernel<false,State><<<grid,scan_threads,0,stream>>>(b);
            return cudaGetLastError();
        }
        if (gated && ordinary)
            scan_fast_kernel<true,State><<<dim3(b.heads,n),512,0,stream>>>(b);
        else if (gated)
            scan_kernel<true,State><<<dim3(b.heads,n),512,0,stream>>>(b);
        else if (ordinary && b.heads == gdn_heads && b.keys == key_heads)
            scan_fast_kernel<false,State><<<dim3(gdn_heads*scan_ctas,n),scan_threads,0,stream>>>(b);
        else scan_kernel<false,State><<<dim3((gdn_heads*state_dim+31)/32,n),128,0,stream>>>(b);
        return cudaGetLastError();
    }
    if (!b.tokens) return cudaSuccess;
    if (!b.keys || !b.heads || b.heads%b.keys || b.heads > gdn_heads ||
        !b.dim || b.dim > state_dim || b.tokens > context) return cudaErrorInvalidValue;
    if (!b.state || !b.k || !b.v || !b.decay || !b.beta || (!b.path && (!b.q || !b.out)) ||
        b.verify_kind > VerifyKind::Tree ||
        (b.path && (b.verify_kind == VerifyKind::None || b.journal_rows < b.tokens ||
                    b.journal_rows > verify_rows)) ||
        (b.verify_kind != VerifyKind::None && (b.tokens > verify_rows || !b.shadow ||
                                             b.shadow == b.state)) ||
        (b.verify_kind == VerifyKind::Tree && !b.path && (!b.parents || !b.tree || b.tree == b.state)))
        return cudaErrorInvalidValue;
    if (gated && ordinary) scan_fast_kernel<true,State><<<b.heads,512,0,stream>>>(b);
    else if (gated) scan_kernel<true,State><<<b.heads,512,0,stream>>>(b);
    else if (ordinary) scan_fast_kernel<false,State><<<b.heads*scan_ctas,scan_threads,0,stream>>>(b);
    else scan_kernel<false,State><<<(b.heads*b.dim+31)/32,128,0,stream>>>(b);
    return cudaGetLastError();
}
cudaError_t launch_gdn(DeviceGdn b,cudaStream_t stream,bool fast,bool* compact_out
#if HDLAB_FAST_FMAD
                       ,bool bf16_qkv
#endif
                       ) {
    if (compact_out) *compact_out = false;
    // Standalone callers pass FP32 buffers. Live batches use the arena layout.
    if (b.bf16_state && !b.batch) return cudaErrorInvalidValue;
#if HDLAB_FAST_FMAD
    if (bf16_qkv)
        return b.bf16_state ? launch_gdn_typed<StateBF16>(b,stream,fast,compact_out,true)
                            : launch_gdn_typed<float>(b,stream,fast,nullptr,true);
#endif
    return b.bf16_state ? launch_gdn_typed<StateBF16>(b,stream,fast,compact_out)
                        : launch_gdn_typed<float>(b,stream,fast);
}
cudaError_t launch_route(const float* x, Route* out, uint32_t rows, cudaStream_t stream) {
    if (!rows) return cudaSuccess;
    // The reduction is local to a row. Keep the small-decode dispatch unchanged.
    if (rows >= 16)
        router_topk_kernel<experts,top_k,true><<<rows,128,0,stream>>>(x,out);
    else router_topk_kernel<experts,top_k><<<rows,128,0,stream>>>(x,out);
    return cudaGetLastError();
}
cudaError_t launch_qsa(const QsaPage* const* pages, uint32_t length,
                       const Selection* groups, uint32_t n,
                       const float* q, float* out, cudaStream_t stream, float* lse_out,
                       bool rot, const float* gate) {
    if ((!length && !lse_out) || length > context || n > strict_index_top_k ||
        (length && n > length/pool_ratio))
        return cudaErrorInvalidValue;
    attention_kernel<<<q_heads,16*splits,0,stream>>>(pages,length,groups,n,q,out,lse_out,rot,gate,nullptr,0);
    return cudaGetLastError();
}
cudaError_t launch_qsa(const Bf16Page* const* pages, uint32_t length, const Selection* groups,
                       uint32_t n, const float* q, float* out, cudaStream_t stream,
                       const float* gate, float* lse_out) {
    if ((!length && !lse_out) || length > context || n > strict_index_top_k ||
        (length && n > length/pool_ratio)) return cudaErrorInvalidValue;
    attention_kernel<<<q_heads,16*splits,0,stream>>>(pages,length,groups,n,q,out,lse_out,false,gate,nullptr,0);
    return cudaGetLastError();
}
cudaError_t launch_attention(const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,
                             const float* q,float* out,const float* gate,RhtKvPolicy policy,cudaStream_t stream,
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                             void* work,uint64_t work_bytes,bool fast,bool allow_q16,unsigned group_limit,
                             const BatchRow* host_rows) {
    QsaEpilogue epi{};
    return launch_attention_epi(rows,n,layer,groups,q,out,gate,policy,stream,work,work_bytes,
                                fast,allow_q16,group_limit,host_rows,epi);
}

cudaError_t launch_attention_epi(const BatchRow* rows,unsigned n,unsigned layer,const Selection* groups,
                             const float* q,float* out,const float* gate,RhtKvPolicy policy,cudaStream_t stream,
                             void* work,uint64_t work_bytes,bool fast,bool allow_q16,unsigned group_limit,
                             const BatchRow* host_rows,QsaEpilogue& epi) {
    epi.produced = false;
    // This kernel writes ordinary attention output. Leave prequantization to o_proj.
    if (fast && q_heads == 12*kv_heads && n == 16 && policy.kv_format == KvFormat::RhtInt8Kv &&
        sparse64_ready && qsa_qreg4w_n16_fast() && qsa_qreg4w_batch_fast() &&
        qsa_single_fast() && qsa_qreg4w_fast() && qsa_occ4_fast()) {
        attention_gqa12_sparse_qreg4w_occ4_kernel<false><<<dim3(n,kv_heads),128,sizeof(SparseTile4W_Occ4),stream>>>(
            rows,layer,groups,q,out,gate,rotate_v(policy));
        return cudaGetLastError();
    }
#else
                             void* work,uint64_t work_bytes,bool fast,bool allow_q16,unsigned group_limit) {
#endif
#ifndef HDLAB_MODEL_QWEN4_35B
    if (fast && q_heads == 12*kv_heads && n && n <= 16 && work &&
        !(reinterpret_cast<uintptr_t>(work)%alignof(AttentionPartial))) {
        const uint64_t capacity = work_bytes/(n*kv_heads*sizeof(AttentionPartial));
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        const bool bf16 = policy.kv_format == KvFormat::Bf16;
        const bool short_tiles = epi.short_decode && !bf16 && qsa_tile_split_short();
        const bool sparse = qsa_epi_sparse_v1();
        // The short graph is identified even when capture lacks host positions.
        const bool wide = !(sparse && short_tiles) && n <= 2 && qsa_split64() &&
            (!host_rows || host_rows[0].pos >= 256 || (n == 2 && host_rows[1].pos >= 256));
        const unsigned target = short_tiles && sparse ? 8u :
                                wide ? max_splits : n <= 4 ? 32 : n <= 8 ? 16 : 8;
#else
        const unsigned target = n <= 4 ? max_splits : n <= 8 ? 16 : 8;
#endif
        const unsigned parts = capacity < target ? unsigned(capacity) : target;
        if (parts >= 2) {
            const dim3 grid(kv_heads,n,parts);
            auto* partial = static_cast<AttentionPartial*>(work);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            const bool rot = !bf16 && rotate_v(policy);
            // Keep all partials disjoint from FITQ outputs and counters,
            // even across token CTAs. Never reduce the chosen split count.
            bool fuse = false;
            // Launch parts are fixed at capture. Live active splits vary by row.
            // Keep 24 CTAs per row for small batches with many partitions.
            if ((short_tiles || n >= 4 || parts <= 8) && epi.signs && gate && !(uintptr_t(work)&15u)) {
                const auto& pq = epi.plan;
                uintptr_t end_addr = std::max({uintptr_t(pq.x.xq+uint64_t(n)*pq.x.stride),
                                               uintptr_t(pq.x.xamax+n),uintptr_t(pq.x.xsum+n)});
                if (pq.num_cnt) end_addr = std::max(end_addr,uintptr_t(pq.split_cnt+pq.num_cnt));
                if (end_addr >= uintptr_t(work)) {
                    const uint64_t offset = (end_addr-uintptr_t(work)+15u) & ~uint64_t(15);
                    if (offset <= work_bytes && (work_bytes-offset)/sizeof(AttentionPartial) >= n*kv_heads*parts) {
                        partial = reinterpret_cast<AttentionPartial*>(static_cast<char*>(work)+offset);
                        fuse = true;
                    }
                }
            }
            const bool tile_split = fuse && short_tiles;
            const bool direct = !fuse && !tile_split && n == 1 && parts >= 12 && !bf16 && qsa_c1_direct();
            if (bf16)
                attention_gqa12_split_kernel<Bf16Page><<<grid,128,0,stream>>>(rows,layer,groups,q,partial);
            else
                attention_gqa12_split_kernel<QsaPage><<<grid,128,0,stream>>>(
                    rows,layer,groups,q,partial,direct ? out : nullptr,gate,rot,tile_split);
            const auto status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            if (fuse) {
                attention_gqa12_epi_kernel<<<n,768,0,stream>>>(
                    partial,parts,gate,rot,sparse,epi.signs,epi.plan);
                epi.produced = true;
            } else {
                attention_gqa12_combine_kernel<<<dim3(q_heads,n),head_dim,0,stream>>>(
                    partial,parts,out,gate,rot,direct ? rows : nullptr);
            }
#else
            const bool bf16 = policy.kv_format == KvFormat::Bf16;
            if (bf16)
                attention_gqa12_split_kernel<Bf16Page><<<grid,128,0,stream>>>(rows,layer,groups,q,partial);
            else
                attention_gqa12_split_kernel<QsaPage><<<grid,128,0,stream>>>(rows,layer,groups,q,partial);
            const auto status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            attention_gqa12_combine_kernel<<<dim3(q_heads,n),head_dim,0,stream>>>(
                partial,parts,out,gate,!bf16 && rotate_v(policy));
#endif
            return cudaGetLastError();
        }
    }
    if (fast && q_heads == 12*kv_heads && n > 8) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
        // A captured graph can replay against different positions. Only use
        // host metadata when it describes this exact submission.
        if (policy.kv_format == KvFormat::RhtInt8Kv && n <= 65535 && host_rows &&
            sparse64_ready && qg4_ready && qsa_qg4_occ2_fast() &&
            qsa_single_fast() && qsa_qreg4w_fast() && qsa_occ4_fast()) {
            unsigned prefix = 0;
            while (prefix < n) {
                const auto& r = host_rows[prefix];
                if (r.branches || r.shadow || r.pos >= index_top_k*pool_ratio ||
                    r.pages != host_rows[0].pages || r.pos != host_rows[0].pos+prefix) break;
                ++prefix;
            }
            if (prefix >= 4)
                return launch_prefix(rows,n,prefix&~3u,layer,groups,q,out,gate,rotate_v(policy),stream);
        }
#endif
        if (allow_q16 && q16_ready) {
            if (n < 64) return launch_q16<4>(rows,n,layer,groups,q,out,gate,policy,stream);
            return launch_q16(rows,n,layer,groups,q,out,gate,policy,stream);
        }
        if (policy.kv_format == KvFormat::RhtInt8Kv && n <= 65535) {
            const dim3 grid(n,kv_heads);
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
            if (sparse64_ready && (n >= 128 || (n > 16 && qsa_qreg4w_batch_fast())) &&
                qsa_single_fast() && qsa_qreg4w_fast() && qsa_occ4_fast()) {
                return launch_prefix(rows,n,0,layer,groups,q,out,gate,rotate_v(policy),stream);
            } else
#endif
            if (sparse64_ready && n >= 128) {
#if HDLAB_FAST_FMAD && defined(HDLAB_QWEN38_FIXED_TILES)
                const bool single = qsa_single_fast();
                if (single && qsa_qreg4w_fast())
                    attention_gqa12_sparse_qreg4w_kernel<<<grid,128,sizeof(SparseTile4W),stream>>>(
                        rows,layer,groups,q,out,gate,rotate_v(policy));
                else if (single)
                    attention_gqa12_sparse_kernel<64,true,true><<<grid,256,sizeof(SparseTile<64,true>),stream>>>(
                        rows,layer,groups,q,out,gate,rotate_v(policy));
                else
#endif
                    attention_gqa12_sparse_kernel<64,true><<<grid,256,sizeof(SparseTile<64,true>),stream>>>(
                    rows,layer,groups,q,out,gate,rotate_v(policy));
            } else if (sparse64_ready)
                attention_gqa12_sparse_kernel<64><<<grid,256,sizeof(SparseTile<64>),stream>>>(
                    rows,layer,groups,q,out,gate,rotate_v(policy));
            else
                attention_gqa12_sparse_kernel<32><<<grid,128,sizeof(SparseTile<32>),stream>>>(
                    rows,layer,groups,q,out,gate,rotate_v(policy));
            return cudaGetLastError();
        }
        // BF16 sparse prefill and batches exceeding the one-row grid limit.
        const dim3 grid(kv_heads,(n+1)/2);
        if (policy.kv_format == KvFormat::Bf16)
            attention_gqa12_prefill_kernel<Bf16Page,2><<<grid,256,0,stream>>>(
                rows,n,layer,groups,q,out,gate,false);
        else
            attention_gqa12_prefill_kernel<QsaPage,2><<<grid,256,0,stream>>>(
                rows,n,layer,groups,q,out,gate,rotate_v(policy));
        return cudaGetLastError();
    }
#endif
    const dim3 grid(q_heads,n);
    if (policy.kv_format == KvFormat::Bf16)
        attention_kernel<Bf16Page><<<grid,16*splits,0,stream>>>(nullptr,0,groups,group_limit,q,out,nullptr,false,gate,rows,layer);
    else
        attention_kernel<QsaPage><<<grid,16*splits,0,stream>>>(nullptr,0,groups,group_limit,q,out,nullptr,rotate_v(policy),gate,rows,layer);
    return cudaGetLastError();
}
cudaError_t launch_sparse_query(const Cell* cells, uint32_t n, float key, float* out,
                                cudaStream_t stream) {
    if (!n || n > (strict_index_top_k+1)*pool_ratio) return cudaErrorInvalidValue;
    sparse_query_kernel<<<1,1,0,stream>>>(cells,n,key,out);
    return cudaGetLastError();
}
cudaError_t launch_head(float* logits, uint32_t center, cudaStream_t stream) {
    head_kernel<<<(vocab+255)/256,256,0,stream>>>(logits,center);
    return cudaGetLastError();
}
} // namespace hdlab::qwen38
#endif
