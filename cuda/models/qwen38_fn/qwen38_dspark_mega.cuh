#pragma once
// Included inside hdlab::qwen38::dspark after the common device primitives.
namespace mega {
namespace sm = fitq10::sm80;
using fitq10::Code;
using Stage = sm::Stage<8>;

// The pinned sidecar uses full 128-row T5 tiles without output rotations.
// Reserve the tail of the idle logits for contiguous MMA fragments. Keep
// it disjoint from attention partials, including their retirement counts.
constexpr unsigned FF = 9728, scratch_start = 640*1024;
static_assert(B*(2*H+2*Q+2*K+32*kv_parts*part_width)+8 <= scratch_start);
static_assert(B*(2*H+2*FF) <= scratch_start);

struct Projection {
    Weight w[3];
    float* out[3];
    Scalars q_gain{}, k_gain{};
    const ProposeParams* params{};
    uint64_t cut{};
    unsigned* retired{};
};

inline bool matches(const Layer& a) {
    auto valid = [](const Weight& w,unsigned rows,unsigned cols) {
        return w.data && w.layout.code == Code::t5 && w.layout.rows == rows &&
               w.layout.columns == cols && w.rot_out == 1 && w.rot_in == (cols == Q ? Q : 512);
    };
    return a.q_norm && a.k_norm && valid(a.q,Q,H) && valid(a.k,K,H) && valid(a.v,K,H) &&
           valid(a.o,H,Q) && valid(a.gate,FF,H) && valid(a.up,FF,H) && valid(a.down,H,FF);
}

__device__ __forceinline__ sm::RhtRows rows_for(sm::RhtRows x,unsigned i) {
    x.xq += i*x.rows*x.stride;
    x.xamax += i*x.rows;
    x.xsum += i*x.rows;
    return x;
}

// Each warp owns one 512-wide butterfly. The low five steps exchange
// lanes, the high four exchange registers, in the original RHT order.
template<unsigned Width>
static __global__ void rotate_rows(const __grid_constant__ Projection p,const float* src,
                                   sm::RhtRows rows,unsigned* counters,unsigned chunks) {
    if (p.params && p.params->skip) return;
    const unsigned t = threadIdx.x, r = blockIdx.x, i = blockIdx.y;
    if (!r && !i)
        for (unsigned j = t; j < chunks; j += blockDim.x) counters[j] = 0;
    if (p.retired && !r && !i && t < 8) p.retired[t] = 0;
    const auto x = rows_for(rows,i);
    const auto& w = p.w[i];
    if constexpr (Width == Q) {
        __shared__ sm::RhtTile tile;
        MatrixView input{const_cast<float*>(src),4ull*x.rows*Q,4ull*Q,x.rows,Q,4,Dtype::F32};
        sm::rht_whole_row_i8(tile,input,r,w,x);
    } else {
        constexpr unsigned warps = Width/512;
        __shared__ float maxima[warps];
        __shared__ int sums[warps];
        const unsigned warp = t/32, lane = t%32, start = warp*512+lane;
        float v[16];
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const unsigned col = start+32*j, index = r*Width+col;
            float a = src[index];
            if constexpr (Width == FF) a *= sigmoid(a)*src[index+x.rows*FF];
            v[j] = sm::fneg_if(a,w.data+w.in_offset(),col);
        }
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) {
                const float b = __shfl_xor_sync(0xffffffff,v[j],d);
                v[j] = lane&d ? __fsub_rn(b,v[j]) : __fadd_rn(v[j],b);
            }
        }
#pragma unroll
        for (unsigned d = 1; d < 16; d *= 2) {
#pragma unroll
            for (unsigned j = 0; j < 16; ++j) if (!(j&d)) {
                const float a = v[j], b = v[j+d];
                v[j] = __fadd_rn(a,b);
                v[j+d] = __fsub_rn(a,b);
            }
        }
        float m = 0;
#pragma unroll
        for (float a : v) m = fmaxf(m,fabsf(a));
        m = warp_reduce<true>(m);
        if (!lane) maxima[warp] = m;
        __syncthreads();
        m = warp_reduce<true>(lane < warps ? maxima[lane] : 0.f);
        int sum = 0;
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) {
            const int value = sm::quantize_rne(v[j],m);
            x.xq[r*Width+start+32*j] = int8_t(value);
            sum += value;
        }
        sum = __reduce_add_sync(0xffffffff,sum);
        if (!lane) sums[warp] = sum;
        __syncthreads();
        if (!warp) {
            sum = __reduce_add_sync(0xffffffff,lane < warps ? sums[lane] : 0);
            if (!lane) { x.xamax[r] = m; x.xsum[r] = sum; }
        }
    }
}

// Each bank contains only T5 packets. stream16 uses 16-byte cp.async.cg
// with the evict-first hint. All four warps reuse the same activation row.
union alignas(16) Banks {
    unsigned weights[2][32*44];
    float z[8][D];
};
static_assert(fitq10::tile_words(Code::t5) == 40 && sizeof(Banks) == 11264);

template<unsigned Width,unsigned Maps,unsigned Splits>
static __global__ __launch_bounds__(128, 4)
void project_tiles(const __grid_constant__ Projection p,sm::RhtRows rows,sm::Acc* partial,
                   unsigned* counters,const __grid_constant__ InvFreq freq) {
    if (p.params && p.params->skip) return;
    __shared__ Banks s;
    __shared__ unsigned last;
    const unsigned t = threadIdx.x, lane = t%32, tile = blockIdx.x;
    constexpr unsigned tiles = Width/64, steps = tiles/Splits;
    static_assert(tiles%Splits == 0);
    const unsigned map = Maps == 3 ? (tile < 32 ? 0 : tile < 40 ? 1 : 2) :
                         Maps == 2 ? tile/(FF/D) : 0;
    const unsigned block = tile-(Maps == 3 ? (map == 0 ? 0 : map == 1 ? 32 : 40) : map*(FF/D));
    const auto& w = p.w[map];
    const auto x = rows_for(rows,map);
    const unsigned begin = blockIdx.y*steps;
    const auto* base = w.data+w.layout.offset(block,begin);
    auto load = [&](unsigned k) {
#pragma unroll
        for (unsigned i = t; i < 320; i += 128)
            sm::stream16(s.weights[k%2]+lane*44+i/32*4,base+(k*320+i)*16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const auto* act = reinterpret_cast<const uint4*>(x.xq+(lane/4%x.rows)*Width+begin*64)+lane%4;
    sm::Acc d[2]{};
    load(0);
#pragma unroll 1
    for (unsigned k = 0; k < steps; ++k) {
        const uint4 z = act[k*4];
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads(); // publish k and retire k-1 before reusing its bank
        if (k+1 < steps) load(k+1);
#pragma unroll
        for (unsigned a = 0; a < 2; ++a) {
            const auto pair = sm::trellis_pair<Code::t5>(s.weights[k%2],lane,2*(t/32)+a);
            sm::mma_u8s8(d[a],pair.fragment(0),z.x,z.y);
            sm::mma_u8s8(d[a],pair.fragment(1),z.z,z.w);
        }
    }
    // Store complete fragments in lane order for coalesced 16-byte
    // writes and reads. Only the last CTA rounds the integer dot product.
    auto* dst = partial+tile*Splits*256+t;
#pragma unroll
    for (unsigned a = 0; a < 2; ++a) dst[blockIdx.y*256+a*128] = d[a];
    if (!sm::arrive(counters+tile,Splits,last)) return;
#pragma unroll
    for (unsigned a = 0; a < 2; ++a) {
        sm::Acc sum{};
#pragma unroll 4
        for (unsigned k = 0; k < Splits; ++k) {
            const auto v = dst[k*256+a*128];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
#pragma unroll
        for (unsigned b = 0; b < 2; ++b) {
            const unsigned col = sm::mrow(2*(t/32)+a,lane/4,b);
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const unsigned r = sm::out_col(lane,j);
                const int acc = b ? (j ? sum.w : sum.z) : (j ? sum.y : sum.x);
                s.z[r][col] = r < x.rows ?
                    sm::epi_fitq_rne(acc,x.xsum[r],x.xamax[r],w,block*D+col) : 0.f;
            }
        }
    }
    __syncthreads();
    auto* out = p.out[map]+block*D;
    if constexpr (Maps == 3) {
        // Two warps cover eight tokens. Padded groups still participate
        // in full-mask shuffles but never publish a token.
        if (t < 64) {
            const unsigned r = t/8;
            prepare_head(s.z[r],r < x.rows ? out+r*w.layout.rows : nullptr,tile,r,
                         p.cut,freq,p.params,p.q_gain,p.k_gain);
        }
    } else {
        for (unsigned r = 0; r < x.rows; ++r) out[r*w.layout.rows+t] = s.z[r][t];
    }
}

template<unsigned Width,unsigned Maps,unsigned Splits>
inline bool project(DSparkScratch& s,unsigned n,const float* input,const Projection& p) {
    constexpr unsigned chunks = Maps == 3 ? 48 : Maps == 2 ? 2*FF/D : H/D;
    constexpr unsigned threads = Width == Q ? 128 : Width/512*32;
    static_assert(B*Maps*(Width+8)+chunks*4 <= mma_bytes(0));
    static_assert(scratch_start+chunks*Splits*1024 <= logits_count);
    auto q = static_cast<int8_t*>(s.mma.data);
    auto scale = reinterpret_cast<float*>(q+n*Maps*Width);
    sm::RhtRows rows{q,scale,reinterpret_cast<int*>(scale+n*Maps),Width,n};
    auto counters = reinterpret_cast<unsigned*>(rows.xsum+n*Maps);
    auto partial = reinterpret_cast<sm::Acc*>(s.base_logits+scratch_start);
    auto stream = static_cast<cudaStream_t>(s.mma.stream);
    rotate_rows<Width><<<dim3(n,Maps),threads,0,stream>>>(p,input,rows,counters,chunks);
    if (cudaGetLastError() != cudaSuccess) return false;
    project_tiles<Width,Maps,Splits><<<dim3(chunks,Splits),128,0,stream>>>(p,rows,partial,counters,inv_freq);
    return cudaGetLastError() == cudaSuccess;
}



__device__ __forceinline__ sm::RhtRows head_rows(void* scratch) {
    auto q = static_cast<int8_t*>(scratch);
    auto scale = reinterpret_cast<float*>(q+(B-1)*H);
    return {q,scale,reinterpret_cast<int*>(scale+B-1),H,B-1};
}

// One CTA owns both the residual reduction and the input rotation for a
// token. Keep normalized hidden states for the confidence projection.
static __global__ void head_quantize(const __grid_constant__ Weight w,float* x,
        const float* update,Scalars gain,unsigned off,void* scratch,const ProposeParams* params) {
    if (params && params->skip) return;
    __shared__ sm::RhtTile tile;
    if (!threadIdx.x && blockIdx.x < B-1) shard_counts(scratch)[blockIdx.x] = 0;
    proposal_rms<false>(x,update,x,gain,EmbedBlock{});
    __syncthreads();
    const unsigned r = blockIdx.x-off;
    if (r >= B-1) return;
    MatrixView input{x+off*H,4ull*(B-1)*H,4ull*H,B-1,H,4,Dtype::F32};
    sm::rht_whole_row_i8(tile,input,r,w,head_rows(scratch));
}

// Each plain8 packet holds one row's 16 consecutive K bytes. Gather just
// the selected packets directly into A fragments, reusing them for all six
// tokens. No second copy of the target head or post-seal packing pass.
static __global__ __launch_bounds__(128, 6)
void gather_head(const __grid_constant__ Weight w,FastOptions opt,void* scratch,float* dst,const ProposeParams* params) {
    if (params && params->skip) return;
    static_assert(B == 7 && V%128 == 0 && H%64 == 0);
    const auto x = head_rows(scratch);
    const unsigned lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const unsigned base = (blockIdx.x*4+threadIdx.x/32)*16;
    const unsigned a = opt.full(base+g), b = opt.full(base+8+g);
    auto pa = reinterpret_cast<const uint4*>(w.data+w.layout.offset(a/128,0,a%16,4*(a/16%8)+t));
    auto pb = reinterpret_cast<const uint4*>(w.data+w.layout.offset(b/128,0,b%16,4*(b/16%8)+t));
    auto px = reinterpret_cast<const uint4*>(x.xq+(g%(B-1))*H)+t;
    sm::Acc d{};
#pragma unroll 4
    for (unsigned k = 0; k < H/64; ++k) {
        // Four adjacent lanes stream a 64-byte row segment. Only the
        // borrowed weights use .cs, leaving activation packets cacheable.
        const uint4 u = __ldcs(pa+512*k), v = __ldcs(pb+512*k), z = px[4*k];
        sm::mma_u8s8(d,{u.x,v.x,u.y,v.y},z.x,z.y);
        sm::mma_u8s8(d,{u.z,v.z,u.w,v.w},z.z,z.w);
    }
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned r = 2*t+j;
        if (r < B-1) {
            dst[r*opt.words+base+g] = sm::epi_fitq_rne(j ? d.y : d.x,x.xsum[r],x.xamax[r],w,a);
            dst[r*opt.words+base+8+g] = sm::epi_fitq_rne(j ? d.w : d.z,x.xsum[r],x.xamax[r],w,b);
        }
    }
}

__device__ __forceinline__ unsigned lower(FastOptions opt,unsigned row) {
    if (!opt.ids) return row;
    unsigned lo = 0, hi = opt.words;
    while (lo < hi) {
        const unsigned mid = (lo+hi)/2;
        if (opt.ids[mid] < row) lo = mid+1;
        else hi = mid;
    }
    return lo;
}

// Trellis rows share a state and output rotations can cross rows. Only
// omit complete inactive blocks, and gather after the output butterfly.
template<Code C>
__device__ __forceinline__ void dense(Stage& s,const Weight& w,sm::RhtRows x,
        float* dst,FastOptions opt,unsigned first_block,unsigned stride) {
    for (unsigned block = first_block; block < w.layout.n_tiles(); block += stride) {
        const unsigned base = block*128;
        const unsigned first = lower(opt,base);
        const unsigned end = lower(opt,base+128);
        if (first == end) continue;
        sm::Acc d[1][2]{};
        sm::accumulate<C,false>(s,w,block,x,0,0,w.layout.k_tiles(),d);
        const unsigned lane = threadIdx.x%32;
#pragma unroll
        for (unsigned a = 0; a < 2; ++a) {
            const auto v = d[0][a];
#pragma unroll
            for (unsigned b = 0; b < 2; ++b) {
                const unsigned local = sm::mrow(2*(threadIdx.x/32)+a,lane/4,b);
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const unsigned r = sm::out_col(lane,j);
                    const int acc = b ? (j ? v.w : v.z) : (j ? v.y : v.x);
                    if (r < x.rows)
                        s.z[r][local] = sm::epi_fitq_rne(acc,x.xsum[r],x.xamax[r],w,base+local);
                    else s.z[r][local] = 0;
                }
            }
        }
        sm::smem_h_out(s.z,w.rot_out);
        const unsigned i = first+threadIdx.x;
        if (i < end) {
            const unsigned id = opt.full(i);
            for (unsigned r = 0; r < x.rows; ++r) {
                float y = s.z[r][id-base];
                if (w.rot_out > 1) y = sm::fneg_if(y,w.data+w.out_offset(),id);
                dst[r*opt.words+i] = y;
            }
        }
        __syncthreads();
    }
}

static __global__ __launch_bounds__(128, 4) void head_project(const __grid_constant__ Weight w,FastOptions opt,
                                    void* scratch,float* dst,const ProposeParams* params) {
    if (params && params->skip) return;
    __shared__ Stage stage;
    const auto x = head_rows(scratch);
    switch (w.layout.code) {
#define HDLAB_DRAFT_CASE(c) case Code::c: return dense<Code::c>(stage,w,x,dst,opt,blockIdx.x,gridDim.x)
        HDLAB_DRAFT_CASE(plain8);
        HDLAB_DRAFT_CASE(t2);
        HDLAB_DRAFT_CASE(t2p5);
        HDLAB_DRAFT_CASE(t3);
        HDLAB_DRAFT_CASE(t3p5);
        HDLAB_DRAFT_CASE(t4);
        HDLAB_DRAFT_CASE(t5);
        HDLAB_DRAFT_CASE(t6);
#undef HDLAB_DRAFT_CASE
        default: return;
    }
}

inline bool valid_head(const Weight& w,FastOptions opt) {
    return w.data && w.layout.rows == V && w.layout.columns == H &&
           fitq10::valid_sm80(w.layout,w.rot_in,w.rot_out) &&
           (opt.ids ? opt.words >= 65536 && opt.words <= 131072 && !(opt.words%256) : opt.words == V);
}
} // namespace mega

inline bool compact_head(const Weight& w,FastOptions opt,DSparkScratch& s,unsigned off,
                         unsigned n,const float* update,Scalars gain,const ProposeParams* params) {
    if (!gain || !opt.ids || !mega::valid_head(w,opt) || s.mma.bytes < (B-1)*(H+8)) return false;
    auto stream = static_cast<cudaStream_t>(s.mma.stream);
    mega::head_quantize<<<n,norm_threads,0,stream>>>(w,s.head_hidden,update,gain,off,s.mma.data,params);
    if (cudaGetLastError() != cudaSuccess) return false;
    // 1024 independent CTAs at 64K, with no dense fallback shared memory.
    if (w.layout.code == fitq10::Code::plain8 && w.rot_out == 1)
        mega::gather_head<<<opt.words/64,128,0,stream>>>(w,opt,s.mma.data,s.base_logits,params);
    else
        mega::head_project<<<V/128,128,0,stream>>>(w,opt,s.mma.data,s.base_logits,params);
    return cudaGetLastError() == cudaSuccess;
}
