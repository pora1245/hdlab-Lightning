#include "qwen38_prefill_qsa.cuh"

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <algorithm>
namespace hdlab::qwen38 {
namespace {
constexpr unsigned stride = context/pool_ratio;
static_assert(index_dim == 128 && pool_ratio == 4 && page_tokens == 64);

__device__ __forceinline__ unsigned pack(float2 x) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x.x,x.y);
    return unsigned(h.x) | (unsigned(h.y)<<16);
}

struct Radix {
    unsigned hist[8][256], totals[8], prefix, remaining;
    unsigned ties[8], taken[8];
};

// Find the threshold in nonnegative IEEE order. Compact in group order,
// breaking equal scores by group ID, including ties spanning multiple tiles.
__device__ __forceinline__ void select_top(Radix& s,const float* scores,unsigned n,Selection* out) {
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    if (!tid) { s.prefix = 0; s.remaining = index_top_k; }
    unsigned mask = 0;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) s.hist[w][tid] = 0;
        __syncthreads();
        const unsigned prefix = s.prefix;
        for (unsigned i = tid; i < n; i += 256) {
            const unsigned bits = __float_as_uint(scores[i]);
            if ((bits&mask) == prefix) {
                const unsigned bin = (bits>>shift)&255;
                const unsigned same = __match_any_sync(__activemask(),bin);
                if (lane == unsigned(__ffs(same)-1)) atomicAdd(&s.hist[warp][bin],unsigned(__popc(same)));
            }
        }
        __syncthreads();
        unsigned count = 0;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) count += s.hist[w][tid];
        unsigned suffix = count;
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
            const unsigned v = __shfl_down_sync(0xffffffffu,suffix,d);
            if (lane+d < 32) suffix += v;
        }
        if (!lane) s.totals[warp] = suffix;
        __syncthreads();
        const unsigned above = suffix-count+__reduce_add_sync(0xffffffffu,
            lane > warp && lane < 8 ? s.totals[lane] : 0u);
        const unsigned k = s.remaining;
        __syncthreads();
        if (above < k && k <= above+count) {
            s.prefix = prefix|(tid<<shift);
            s.remaining = k-above;
        }
        mask |= 255u<<shift;
    }
    __syncthreads();
    const float threshold = __uint_as_float(s.prefix);
    const unsigned quota = s.remaining;
    unsigned seen = 0, written = 0;
    for (unsigned base = 0; base < n; base += 256) {
        const unsigned i = base+tid;
        const float v = i < n ? scores[i] : -1.f;
        const unsigned eq = __ballot_sync(0xffffffffu,v == threshold);
        const unsigned gt = __ballot_sync(0xffffffffu,v > threshold);
        if (!lane) {
            s.ties[warp] = __popc(eq);
            s.taken[warp] = __popc(gt);
        }
        __syncthreads();
        unsigned before = seen, rank = written;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
            if (w < warp) { before += s.ties[w]; rank += s.taken[w]; }
            seen += s.ties[w];
            written += s.taken[w];
        }
        const unsigned lower = (1u<<lane)-1;
        before += __popc(eq&lower);
        rank += __popc(gt&lower)+min(before,quota);
        if (v > threshold || (v == threshold && before < quota)) out[rank] = {v,i};
        __syncthreads();
    }
}

template<class P>
__global__ __launch_bounds__(256) void fused_index(const BatchRow* rows,unsigned n,unsigned layer,
        const float* index,float* scratch,Selection* groups) {
    __shared__ Radix radix;
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32, g = lane/4;
    float* scores = scratch+2*blockIdx.x*stride;
    for (unsigned r = 2*blockIdx.x; r < n; r += 2*gridDim.x) {
        // Multi-sequence batches can straddle a page table boundary.
        const bool pair = r+1 < n && rows[r].pages == rows[r+1].pages &&
                          !rows[r].branches && !rows[r+1].branches;
        for (unsigned first = r; first < min(r+2,n); first += pair ? 2 : 1) {
            const unsigned a = (rows[first].pos+1)/4, b = pair ? (rows[first+1].pos+1)/4 : 0;
            const unsigned end = max(a,b);
            if (end <= index_top_k) continue;
            const unsigned h = (first+(pair ? g/4 : 0))*5+g%4;
            const auto* q = reinterpret_cast<const float2*>(index+h*index_dim);
            uint2 query[8];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const unsigned k = j*8+lane%4;
                query[j] = make_uint2(pack(q[k]),pack(q[k+4]));
            }
            for (unsigned base = warp*16; base < end; base += 128) {
                // For branch-local pages resolve each key independently.
                auto key = [&](unsigned id) {
                    unsigned off;
                    const auto* p = rows[first].page<P>(layer,4*min(id,end-1)+3,off);
                    return reinterpret_cast<const float2*>(p->pooled[off/4]);
                };
                const auto* lo = key(base+g);
                const auto* hi = key(base+g+8);
                float x = 0, y = 0, z = 0, w = 0;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned k = j*8+lane%4;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(x), "+f"(y), "+f"(z), "+f"(w)
                        : "r"(pack(lo[k])), "r"(pack(hi[k])), "r"(pack(lo[k+4])), "r"(pack(hi[k+4])),
                          "r"(query[j].x), "r"(query[j].y));
                }
                float l = fmaxf(x,0.f)+fmaxf(y,0.f), u = fmaxf(z,0.f)+fmaxf(w,0.f);
                l += __shfl_xor_sync(0xffffffffu,l,1);
                u += __shfl_xor_sync(0xffffffffu,u,1);
                const unsigned row = lane%4/2, id = base+g+8*(lane%2);
                if (id < (row ? b : a))
                    scores[row*stride+id] = (lane%2 ? u : l)*(1.f/sqrtf(float(index_dim)));
            }
            __syncthreads();
            if (a > index_top_k) select_top(radix,scores,a,groups+first*index_top_k);
            if (b > index_top_k) select_top(radix,scores+stride,b,groups+(first+1)*index_top_k);
            __syncthreads();
        }
    }
}
} // namespace

cudaError_t prefill_index(const BatchRow* rows,unsigned n,unsigned layer,const float* index,
                          float* scores,unsigned capacity,Selection* groups,bool bf16,cudaStream_t stream) {
    const unsigned pairs = (n+1)/2;
    const unsigned grid = std::min(108u,std::min(pairs,capacity/2));
    if (!grid) return cudaErrorInvalidValue;
    if (bf16) fused_index<Bf16Page><<<grid,256,0,stream>>>(rows,n,layer,index,scores,groups);
    else fused_index<QsaPage><<<grid,256,0,stream>>>(rows,n,layer,index,scores,groups);
    return cudaGetLastError();
}
} // namespace hdlab::qwen38
#endif
