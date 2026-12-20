#pragma once
// Included inside qwen38::routed for full-size Fast decode only.
static_assert(hidden == 2560 && expert_width == 640 && M_CTA == 128);

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
struct DecodeInputs {
    const float* scores;
    Route* routes;
    const uint4* weights;
    const float* gate;
    float* shared;
};

constexpr unsigned decode_threads = 512;
struct InputScratch {
    float4 y[hidden/4];
    float maxima[hidden/128];
    int sums[hidden/128];
};
struct RouterScratch {
    float maxima[16], sums[16];
    hdlab::detail::RouterWinner candidates[16*top_k];
};
union DecodeScratch {
    InputScratch input;
    RouterScratch router;
};
static_assert(sizeof(DecodeScratch) <= 12*1024);

template<unsigned Threads>
__device__ __forceinline__
void prepare_small_input(MatrixView input,const ExpertDesc* table,RhtRows x,int8_t* hq,float* zero_out,
                         unsigned* active,InputScratch& sm) {
    // A single row selects top_k distinct experts.
    if (active && !threadIdx.x) *active = top_k;
    if (zero_out) {
        if (!(uintptr_t(zero_out) & 15u)) {
            for (unsigned i = threadIdx.x; i < hidden/4; i += Threads)
                reinterpret_cast<float4*>(zero_out)[i] = {};
        } else for (unsigned i = threadIdx.x; i < hidden; i += blockDim.x) zero_out[i] = 0.f;
    }
#else
__global__ __launch_bounds__(hidden/4,2)
void small_input(MatrixView input,const ExpertDesc* table,RhtRows x,int8_t* hq) {
#endif
    const unsigned tid = threadIdx.x;
    constexpr unsigned K4 = hidden/4;
    static_assert(K4 == 640);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    auto& y4 = sm.y;
    auto& maxima = sm.maxima;
    auto& sums = sm.sums;
#else
    constexpr unsigned Threads = K4;
    __shared__ float4 y4[K4];
    __shared__ float maxima[K4/32];
    __shared__ int sums[K4/32];
#endif
    const unsigned token = blockIdx.x, lane = tid & 31u;
    // Six counters per slot borrow the destination until the row joins.
    if (hq && tid < top_k*6)
        reinterpret_cast<unsigned*>(hq+(token*top_k+tid/6)*expert_width)[tid%6] = 0;
    const auto& w = table[0].gate_up;
    // The fused CTA assigns a second vector to its first four warps.
    const auto* src4 = input.dtype == Dtype::F32 && input.stride_bytes == hidden * sizeof(float)
        && !(uintptr_t(input.data)&15u)
        ? static_cast<const float4*>(input.data) + token*K4 : nullptr;
    const uint8_t* signs = w.rot_in > 1 ? w.data+w.in_offset() : nullptr;
    float4 v = rht_load_signed4(input,src4,token,tid,signs);
    v = rht_warp128(v,lane,w.rot_in);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    static_assert(Threads >= K4/2 && Threads <= K4 && Threads%32 == 0);
    const unsigned tail = tid+Threads;
    float4 extra{};
    if (tail < K4) extra = rht_warp128(rht_load_signed4(input,src4,token,tail,signs),lane,w.rot_in);
#endif
    if (w.rot_in > 128u) {
        y4[tid] = v;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (tail < K4) y4[tail] = extra;
#endif
        __syncthreads();
        for (unsigned step4 = 32u; step4 < (w.rot_in >> 2); step4 *= 2u) {
            if (tid < K4/2u) {
                const unsigned i = 2u*tid - (tid & (step4 - 1u));
                const float4 a = y4[i], b = y4[i+step4];
                y4[i] = {__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w)};
                y4[i+step4] = {__fsub_rn(a.x,b.x),__fsub_rn(a.y,b.y),__fsub_rn(a.z,b.z),__fsub_rn(a.w,b.w)};
            }
            __syncthreads();
        }
        v = y4[tid];
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (tail < K4) extra = y4[tail];
#endif
    }
    float m = fmaxf(0.f,rht_amax4(v));
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (tail < K4) m = fmaxf(m,rht_amax4(extra));
#endif
    m = rht_warp_amax(m);
    if (!lane) maxima[tid >> 5] = m;
    __syncthreads();
    m = rht_warp_amax(lane < Threads/32 ? maxima[lane] : 0.f);
    int sum = 0;
    auto* dst4 = reinterpret_cast<uint32_t*>(x.xq + uint64_t(token)*x.stride);
    dst4[tid] = rht_pack4(v,m,sum);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (tail < K4) dst4[tail] = rht_pack4(extra,m,sum);
#endif
    sum = __reduce_add_sync(0xffffffffu,sum);
    if (!lane) sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = __reduce_add_sync(0xffffffffu,lane < Threads/32 ? sums[lane] : 0);
        if (!tid) { x.xsum[token] = sum; x.xamax[token] = m; }
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
__global__ __launch_bounds__(hidden/4,2)
void small_input(MatrixView input,const ExpertDesc* table,RhtRows x,int8_t* hq,float* zero_out,
                 unsigned* active) {
    __shared__ InputScratch sm;
    prepare_small_input<hidden/4>(input,table,x,hq,zero_out,active,sm);
}

// Same 32-lane and 16-group XOR trees as router_topk_row. Compare rounded
// probabilities, including underflow ties, before normalizing the winners.
__device__ __forceinline__ void decode_route(DecodeInputs d,RouterScratch& sm) {
    static_assert(experts == decode_threads && top_k == 10);
    const unsigned t = threadIdx.x, lane = t%32, warp = t/32;
    const float x = __ldg(d.scores+t);
    const float mx = warp_reduce<true>(fmaxf(x,-INFINITY));
    if (!lane) sm.maxima[warp] = mx;
    __syncthreads();
    const float p = ::expf(x-warp_reduce<true,16>(sm.maxima[lane%16]));
    const float subtotal = warp_reduce(p);
    if (!lane) sm.sums[warp] = subtotal;
    __syncthreads();
    const float prob = p/warp_reduce<false,16>(sm.sums[lane%16]);
    hdlab::detail::router_select_warps<experts,top_k>(prob,sm.candidates,d.routes);
}

__global__ __launch_bounds__(512,2)
void route_shared_small_n1_kernel(MatrixView input,const ExpertDesc* table,RhtRows x,int8_t* hq,
                                  float* zero_out,unsigned* active,DecodeInputs d) {
    __shared__ DecodeScratch sm;
    if (!blockIdx.x) {
        prepare_small_input<decode_threads>(input,table,x,hq,zero_out,active,sm.input);
    } else if (blockIdx.x == 1) {
        decode_route(d,sm.router);
    } else {
        // Four native 128-thread tiles per block, one independent row per warp.
        static_assert(hidden % (decode_threads/32) == 0);
        shared_down_row(d.weights,d.gate,d.shared,(blockIdx.x-2)*(decode_threads/32)+threadIdx.x/32);
    }
}
#endif
__device__ __forceinline__ int small_dot(int acc,unsigned w,unsigned x) {
    asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(acc) : "r"(w),"r"(x));
    return acc;
}

// Each warp owns a row pair in all eight groups. Four consecutive lanes
// stripe K16 within K64. A second set of eight warps stripes whole K64s.
template<unsigned N>
struct RowDots { int lo[N], hi[N]; };

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
inline bool small_moe_v3() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_SMALL_MOE_V3");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

inline bool expdown_v2() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_RHT2048_EXPDOWN_V2");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

// Expert weights are immutable throughout the launch. These loads can be
// scheduled freely without relaxing ordering for other routed-stream users.
__device__ __forceinline__ uint32_t small_ld_nc_u32(const void* p) {
    uint32_t v;
    asm("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint2 small_ld_nc_v2(const void* p) {
    uint2 v;
    asm("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint32_t small_fine_u32(const void* p) {
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint2 small_fine_v2(const void* p) {
    uint2 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}
__device__ __forceinline__ uint4 small_fine_v4(const void* p) {
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(l2_evict_first_policy()));
    return v;
}

// Each packet holds four words per lane. Coarse pairs share sectors across
// warps, while each fine word is consumed only once.
template<Code C>
__device__ __forceinline__ StreamRowPair<C> down_packet(const uint32_t* p,unsigned j) {
    auto word = [&](unsigned i) { return p + (i/4)*128 + i%4; };
    const unsigned prev = small_ld_nc_u32(word((2*j+15)%16));
    const uint2 ab = small_ld_nc_v2(word(2*j));
    if constexpr (C == Code::t4) {
        const uint2 f = small_fine_v2(word(16+2*j));
        return {prev,ab.x,ab.y,0,f.x,f.y,0,0};
    } else if constexpr (C == Code::t5) {
        // The aligned pair comes last on odd warps, even across packets.
        const unsigned i = 16+3*j, odd = j&1;
        const uint2 f = small_fine_v2(word(i+odd));
        const unsigned tail = small_fine_u32(word(i+(odd ? 0 : 2)));
        return {prev,ab.x,ab.y,0,odd ? tail : f.x,odd ? f.x : f.y,odd ? f.y : tail,0};
    } else {
        static_assert(C == Code::t6);
        const uint4 f = small_fine_v4(word(16+4*j));
        return {prev,ab.x,ab.y,0,f.x,f.y,f.z,f.w};
    }
}

template<Code C,unsigned N,unsigned K,unsigned Parts,unsigned Groups,bool StreamDown = false>
#else
template<Code C,unsigned N,unsigned K,unsigned Parts,unsigned Groups>
#endif
__device__ __forceinline__ RowDots<N> small_stream(const uint8_t* data,const int8_t* x,
                                                   uint4 offsets,unsigned count) {
    constexpr unsigned step = 32*fitq10::tile_words(C);
    constexpr unsigned trips = K/64/Parts/Groups;
    static_assert(K % (64*Parts*Groups) == 0);
    const unsigned lane = threadIdx.x%32, j = threadIdx.x/32%8;
    const unsigned chunk = blockIdx.x;
    const unsigned first = blockIdx.z*(K/64/Parts) + threadIdx.x/256;
    const auto* p = reinterpret_cast<const uint32_t*>(data) +
                    (chunk*(K/64)+first)*step + 4*lane;
    const auto* act = reinterpret_cast<const uint4*>(x) + first*4 + lane%4;
    using Pair = StreamRowPair<C>;
    RowDots<N> sums{};
    auto consume = [&](const Pair& v,unsigned k) {
        const uint4 lo{v.template decode<0>(j),v.template decode<1>(j),
                       v.template decode<2>(j),v.template decode<3>(j)};
        const uint4 hi{v.template decode<4>(j),v.template decode<5>(j),
                       v.template decode<6>(j),v.template decode<7>(j)};
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if (t && t >= count) break;
            const unsigned off = t == 0 ? offsets.x : t == 1 ? offsets.y : t == 2 ? offsets.z : offsets.w;
            const uint4 b = __ldg(act + off + k*Groups*4);
            auto dot = [&](int sum,uint4 a) {
                sum = small_dot(sum,a.x,b.x);
                sum = small_dot(sum,a.y,b.y);
                sum = small_dot(sum,a.z,b.z);
                return small_dot(sum,a.w,b.w);
            };
            sums.lo[t] = dot(sums.lo[t],lo);
            sums.hi[t] = dot(sums.hi[t],hi);
        }
    };
    // Issue the next packet reads before decoding the current pair.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    auto load = [&](const uint32_t* stripe) {
        if constexpr (StreamDown && (C == Code::t4 || C == Code::t5 || C == Code::t6))
            return down_packet<C>(stripe,j);
        return Pair::load(stripe,j);
    };
    Pair cur = load(p);
#else
    Pair cur = Pair::load(p,j);
#endif
#pragma unroll 1
    for (unsigned k = 0; k < trips; ++k) {
        Pair next{};
        if (k+1 < trips) {
            p += Groups*step;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            next = load(p);
#else
            next = Pair::load(p,j);
#endif
        }
        consume(cur,k);
        cur = next;
    }
    return sums;
}

// All 128-row chunks start on rotation boundaries. The 640-wide epilogue
// also uses this butterfly, with five independent 128-row chunks.
__device__ __forceinline__ float small_rotate(float z,unsigned rotation,float* buf,unsigned width = expert_width) {
    const unsigned tid = threadIdx.x;
    for (unsigned d = 1; d < rotation; d *= 2) {
        float peer;
        if (d < 32) peer = __shfl_xor_sync(0xffffffffu,z,d);
        else {
            if (tid < width) buf[tid] = z;
            __syncthreads();
            peer = tid < width ? buf[tid^d] : 0.f;
            __syncthreads();
        }
        z = tid & d ? __fsub_rn(peer,z) : __fadd_rn(z,peer);
    }
    return z;
}

static_assert(hidden == 4*expert_width && expert_width == 5*M_CTA);

// The five independent 128-wide transforms share one quantization scale.
// Publish the rotated values in the existing mid row. Only the final CTA
// reads that row and replaces the now-dead counters with packed int8.
__device__ __forceinline__ void small_quant_row(const float* mid,RhtRows h,unsigned slot) {
    __shared__ float maxima[5];
    __shared__ int sums[5];
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    float4 v{};
    if (warp < 5) {
        v = reinterpret_cast<const float4*>(mid)[tid];
        float m = fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
        for (unsigned d = 16; d; d /= 2) m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
        if (!lane) maxima[warp] = m;
    }
    __syncthreads();
    float m = lane < 5 ? maxima[lane] : 0.f;
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    if (warp < 5) {
        int sum = 0;
        reinterpret_cast<uint32_t*>(h.xq+slot*expert_width)[tid] = rht_pack4(v,m,sum);
        sum = __reduce_add_sync(0xffffffffu,sum);
        if (!lane) sums[warp] = sum;
    }
    __syncthreads();
    if (!warp) {
        const int total = __reduce_add_sync(0xffffffffu,lane < 5 ? sums[lane] : 0);
        if (!tid) { h.xsum[slot] = total; h.xamax[slot] = m; }
    }
}

#if HDLAB_FAST_FMAD
template<unsigned Parts, bool FastSwiglu = false>
#else
template<unsigned Parts>
#endif
__device__ __forceinline__ void small_gu_chunk(const ExpertDesc& expert,unsigned slot,
#if HDLAB_FAST_FMAD
        RhtRows x,RhtRows h,float* dbuf,int gate,int up,int* p5_accum) {
#else
        RhtRows x,RhtRows h,float* dbuf,int gate,int up) {
#endif
    __shared__ unsigned last;
    __shared__ float buf[M_CTA];
    const unsigned tid = threadIdx.x, chunk = blockIdx.x%5, col = chunk*M_CTA+tid;
    auto* counters = reinterpret_cast<unsigned*>(h.xq+slot*expert_width);
#if HDLAB_FAST_FMAD
    if constexpr (Parts == 5) {
        constexpr unsigned stride = 2*expert_width;
        auto* p = p5_accum+slot*Parts*stride;
        if (tid < M_CTA) p[blockIdx.z*stride+blockIdx.x*M_CTA+tid] = gate;
        if (!arrive(counters+chunk,2*Parts,last)) return;
        if (tid < M_CTA) {
            auto sum = [](const int* v) {
                return v[0]+v[stride]+v[2*stride]+v[3*stride]+v[4*stride];
            };
            gate = sum(p+col);
            up = sum(p+col+expert_width);
        }
    }
#endif
    if constexpr (Parts == 2) {
        // All four producers (gate/up x K0/K1) have disjoint destinations.
        auto* p = reinterpret_cast<int*>(dbuf)+slot*hidden;
        if (tid < M_CTA) p[blockIdx.z*2*expert_width+blockIdx.x*M_CTA+tid] = gate;
        if (!arrive(counters+chunk,4,last)) return;
        if (tid < M_CTA) {
            gate = p[col]+p[col+2*expert_width];
            up = p[col+expert_width]+p[col+3*expert_width];
        }
    }
    const auto& w = expert.gate_up;
    auto project = [&](int dot,unsigned r) {
        float z = 0.f;
        if (tid < M_CTA) z = epi_fitq_rne(dot,x.xsum[slot/top_k],x.xamax[slot/top_k],w,r);
        z = small_rotate(z,w.rot_out,buf,M_CTA);
        return tid < M_CTA && w.rot_out > 1 ? fneg_if(z,w.data+w.out_offset(),r) : z;
    };
    const float g = project(gate,col);
#if HDLAB_FAST_FMAD
    float y = FastSwiglu ? SwiGLUEpilogue{}.combine_fast(g,project(up,col+expert_width))
                         : SwiGLUEpilogue{}.combine(g,project(up,col+expert_width));
#else
    float y = SwiGLUEpilogue{}.combine(g,project(up,col+expert_width));
#endif
    const auto& down = expert.down;
    if (tid < M_CTA && down.rot_in > 1) y = fneg_if(y,down.data+down.in_offset(),col);
    y = small_rotate(y,down.rot_in,buf,M_CTA);
    auto* mid = dbuf+h.rows*hidden+slot*expert_width;
    if (tid < M_CTA) mid[col] = y;
    if (arrive(counters+5,5,last)) small_quant_row(mid,h,slot);
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<bool Gu,unsigned N,unsigned Parts,unsigned Threads, bool FastSwiglu = false, bool Fused = false,
         bool StreamDown = false>
#elif HDLAB_FAST_FMAD
template<bool Gu,unsigned N,unsigned Parts,unsigned Threads, bool FastSwiglu = false, bool Fused = false>
#else
template<bool Gu,unsigned N,unsigned Parts,unsigned Threads>
#endif
__device__ __forceinline__ void small_projection(const ExpertDesc* table,const Route* routes,
#if HDLAB_FAST_FMAD
        Queue* queue,unsigned slots,RhtRows rows,float* dbuf,RhtRows h = {},bool bf16 = false,int* p5_accum = nullptr) {
#else
        Queue* queue,unsigned slots,RhtRows rows,float* dbuf,RhtRows h = {},bool bf16 = false) {
#endif
    constexpr unsigned K = Gu ? hidden : expert_width, groups = Threads/256;
    static_assert(groups == 1 || (groups == 2 && N == 1));
    const unsigned job = blockIdx.y, tid = threadIdx.x, lane = tid%32;
    if (N != 1 && job >= queue->size) return;
    const Task task = N == 1 ? Task{routes[job].expert,job,1} : queue->tasks(slots)[job];
    auto target = [&](unsigned t) { return N == 1 ? job : queue->indices()[task.first+t]; };
    auto source = [&](unsigned slot) { return Gu ? slot/top_k : slot; };
    auto offset = [&](unsigned t) { return t < task.count ? source(target(t))*(K/16) : 0u; };
    const uint4 offsets{offset(0),offset(1),offset(2),offset(3)};
    const auto& w = Gu ? table[task.expert].gate_up : table[task.expert].down;
    RowDots<N> dots{};
    dispatch_code(w.layout.code,[&]<Code C>() {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if constexpr (StreamDown)
            dots = small_stream<C,N,K,Parts,groups,true>(w.data,rows.xq,offsets,task.count);
        else
#endif
            dots = small_stream<C,N,K,Parts,groups>(w.data,rows.xq,offsets,task.count);
    });

    __shared__ int partial[groups][M_CTA];
    __shared__ float exchange[Gu ? 1 : M_CTA];
#pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        if (t && t >= task.count) break;
        const int a = dots.lo[t], b = dots.hi[t];
        const int pair = (lane&1 ? b : a) + __shfl_xor_sync(0xffffffffu,lane&1 ? a : b,1);
        const int sum = pair + __shfl_xor_sync(0xffffffffu,pair,2);
        const unsigned r = mrow(tid/32%8,lane/4,lane%2);
        if (!(lane&2)) partial[tid/256][r] = sum;
        __syncthreads();
        const unsigned slot = target(t), col = blockIdx.x*M_CTA+tid;
        int dot = 0;
        if (tid < M_CTA) {
            dot = partial[0][tid];
            if constexpr (groups == 2) dot += partial[1][tid];
        }
        if constexpr (Gu && N == 1) {
#if HDLAB_FAST_FMAD
            small_gu_chunk<Parts,FastSwiglu>(table[task.expert],slot,rows,h,dbuf,dot,0,p5_accum);
#else
            small_gu_chunk<Parts>(table[task.expert],slot,rows,h,dbuf,dot,0);
#endif
        } else if constexpr (Gu) {
            if (tid < M_CTA)
                reinterpret_cast<int*>(dbuf)[slot*hidden+blockIdx.z*2*expert_width+col] = dot;
        } else {
            float z = 0.f;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            // The centre correction belongs to the full row. Apply it once
            // before rotating and accumulating the two independently rounded halves.
            if constexpr (Fused && Parts == 2) {
                if (tid < M_CTA)
                    z = epi_fitq_rne(dot,blockIdx.z ? 0 : rows.xsum[slot],rows.xamax[slot],w,col);
            } else
#endif
                if (tid < M_CTA) z = epi_fitq_rne(dot,rows.xsum[slot],rows.xamax[slot],w,col);
            z = small_rotate(z,w.rot_out,exchange,M_CTA);
            if (tid < M_CTA) {
                const float v = w.rot_out > 1 ? fneg_if(z,w.data+w.out_offset(),col) : z;
#if HDLAB_FAST_FMAD
                if constexpr (Fused) atomicAdd(dbuf+col,routes[slot].weight*v);
                else
#endif
                if (bf16) reinterpret_cast<__nv_bfloat16*>(dbuf)[slot*hidden+col] = __float2bfloat16_rn(v);
                else dbuf[slot*hidden+col] = v;
            }
        }
        if constexpr (N > 1) __syncthreads();
    }
}

// The existing down buffer fits two disjoint integer partials per GU row.
// A stream boundary publishes them without counters or atomics. One CTA
// owns the entire SwiGLU row so only its quantized form leaves this kernel.
static_assert(hidden == 4*expert_width);
#if HDLAB_FAST_FMAD
template<unsigned Parts, bool FastSwiglu = false>
#else
template<unsigned Parts>
#endif
__global__ __launch_bounds__(expert_width)
void small_gu_finish(const ExpertDesc* table,const Route* routes,RhtRows x,const int* dbuf,RhtRows h) {
    __shared__ float buf[expert_width], maxima[32];
    __shared__ int sums[32];
    const unsigned slot = blockIdx.x, tid = threadIdx.x, lane = tid%32, warp = tid/32;
    if (routes[slot].expert == UINT32_MAX) return;
    const auto& expert = table[routes[slot].expert];
    const auto& w = expert.gate_up;
    auto project = [&](unsigned r) {
        const auto* p = dbuf+slot*hidden+r;
        int dot = p[0];
        if constexpr (Parts == 2) dot += p[2*expert_width];
        float z = epi_fitq_rne(dot,x.xsum[slot/top_k],x.xamax[slot/top_k],w,r);
        z = small_rotate(z,w.rot_out,buf);
        return w.rot_out > 1 ? fneg_if(z,w.data+w.out_offset(),r) : z;
    };
    const float gate = project(tid);
#if HDLAB_FAST_FMAD
    float y = FastSwiglu ? SwiGLUEpilogue{}.combine_fast(gate,project(tid+expert_width))
                         : SwiGLUEpilogue{}.combine(gate,project(tid+expert_width));
#else
    float y = SwiGLUEpilogue{}.combine(gate,project(tid+expert_width));
#endif
    const auto& down = expert.down;
    if (down.rot_in > 1) y = fneg_if(y,down.data+down.in_offset(),tid);
    y = small_rotate(y,down.rot_in,buf);
    float m = fabsf(y);
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    if (!lane) maxima[warp] = m;
    __syncthreads();
    m = lane < expert_width/32 ? maxima[lane] : 0.f;
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    const int q = quantize_rne(y,m);
    h.xq[slot*expert_width+tid] = int8_t(q);
    const int sum = __reduce_add_sync(0xffffffffu,q);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        const int total = __reduce_add_sync(0xffffffffu,lane < expert_width/32 ? sums[lane] : 0);
        if (!tid) { h.xsum[slot] = total; h.xamax[slot] = m; }
    }
}

// Only single-token GU joins two K partitions in the fused epilogue.
template<unsigned N,unsigned Variant>
constexpr unsigned gu_parts_v = N == 1 ? 2 : 1;

template<unsigned N,unsigned Splits = (N == 1 ? 5 : 2)>
constexpr unsigned gu_threads_v = N == 1 ? 512u : 256u;

template<unsigned N>
constexpr unsigned dn_threads_v = (N == 1) ? 512u : 256u;

#if HDLAB_FAST_FMAD
template<unsigned N,unsigned Splits = (N == 1 ? 5 : 2), bool FastSwiglu = false>
#else
template<unsigned N,unsigned Splits = (N == 1 ? 5 : 2)>
#endif
__global__ __launch_bounds__(gu_threads_v<N,Splits>,1024u / gu_threads_v<N,Splits>)
void gu_swiglu(const ExpertDesc* table,const Route* routes,Queue* queue,unsigned slots,
               RhtRows x,float* dbuf,RhtRows h) {
#if HDLAB_FAST_FMAD
    small_projection<true,N,gu_parts_v<N,Splits>,gu_threads_v<N,Splits>,FastSwiglu>(table,routes,queue,slots,x,dbuf,h);
#else
    small_projection<true,N,gu_parts_v<N,Splits>,gu_threads_v<N,Splits>>(table,routes,queue,slots,x,dbuf,h);
#endif
}

template<unsigned N,unsigned Splits = 1>
__global__ __launch_bounds__(dn_threads_v<N>,1024u / dn_threads_v<N>)
void exp_down(const ExpertDesc* table,const Route* routes,Queue* queue,unsigned slots,
              RhtRows h,float* dbuf,bool bf16) {
    small_projection<false,N,Splits,dn_threads_v<N>>(table,routes,queue,slots,h,dbuf,{},bf16);
}

#if HDLAB_FAST_FMAD
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
template<bool FastSwiglu,bool StreamDown = false>
#else
template<bool FastSwiglu>
#endif
__global__ __launch_bounds__(256,4)
void gu_swiglu_p5(const ExpertDesc* table,const Route* routes,RhtRows x,float* dbuf,RhtRows h,
                  int* p5_accum,float* zero_out) {
    if (zero_out && !blockIdx.y && !blockIdx.z) {
        const unsigned col = blockIdx.x*blockDim.x+threadIdx.x;
        if (col < hidden) zero_out[col] = 0.f;
    }
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    small_projection<true,1,5,256,FastSwiglu,false,StreamDown>(table,routes,nullptr,top_k,x,dbuf,h,false,p5_accum);
#else
    small_projection<true,1,5,256,FastSwiglu>(table,routes,nullptr,top_k,x,dbuf,h,false,p5_accum);
#endif
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
__global__ __launch_bounds__(256,4)
void exp_down_fused_v3(const ExpertDesc* table,const Route* routes,RhtRows h,float* out) {
    small_projection<false,1,2,256,false,true,true>(table,routes,nullptr,top_k,h,out);
}

__global__ __launch_bounds__(512,2)
void exp_down_fused_v2(const ExpertDesc* table,const Route* routes,RhtRows h,float* out) {
    small_projection<false,1,1,512,false,true,true>(table,routes,nullptr,top_k,h,out);
}
#endif

__global__ __launch_bounds__(512,2)
void exp_down_fused(const ExpertDesc* table,const Route* routes,RhtRows h,float* out) {
    small_projection<false,1,1,512,false,true>(table,routes,nullptr,top_k,h,out);
}

inline bool c1_gu_parts5_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_C1_GU_PARTS5_256T");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

inline bool c1_expdown_fused_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_C1_EXPDOWN_FUSED");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

inline bool small_tiny_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_TINY_DECODE_FAST");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

inline bool& small_decode_p5_fits_wave_cache() {
    static bool fits = false;
    return fits;
}

inline bool& small_decode_gu5_fits_wave_cache() {
    static bool fits = false;
    return fits;
}
#endif

inline unsigned& small_decode_sms_cache() {
    static unsigned sms = 0;
    return sms;
}

// Configure every launch variant before capture or sealing and cache device SM
// count once pre-seal (0 post-seal CUDA runtime calls, CUDA Graph capture safe).
#if HDLAB_FAST_FMAD
inline unsigned& gate_wave_rows() {
    static unsigned rows = 0;
    return rows;
}
#endif

inline bool configure_small_decode() {
    int dev = 0, mp = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&mp,cudaDevAttrMultiProcessorCount,dev) == cudaSuccess && mp > 0)
        small_decode_sms_cache() = static_cast<unsigned>(mp);
    auto configure = [](auto fn) {
        return cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,
                                    25) == cudaSuccess;
    };
#if HDLAB_FAST_FMAD
    small_tiny_fast();
    c1_gu_parts5_fast();
    c1_expdown_fused_fast();
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    small_moe_v3();
    expdown_v2();
    if (!configure(gu_swiglu_p5<true,true>) || !configure(gu_swiglu_p5<false,true>) ||
        !configure(exp_down_fused_v3) || !configure(exp_down_fused_v2)) return false;
#endif
    if (!configure(gu_swiglu_p5<true>) || !configure(gu_swiglu_p5<false>) ||
        !configure(exp_down_fused)) return false;
    if (!configure(small_gu_finish<1,true>) || !configure(gu_swiglu<1,5,true>) ||
        !configure(gu_swiglu<1,8,true>)) return false;
    constexpr unsigned blocks = (2u*expert_width/M_CTA)*top_k;
    const unsigned sms = small_decode_sms_cache();
    // All adaptive GU variants launch the same tile. Use the minimum
    // residency so mixed expert queues also fit the estimated wave.
    unsigned residency = UINT_MAX;
    auto measure = [&]<Code C,bool Compact,bool Swiglu>() {
        int occ = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,
                routed_stream_kernel<Shape,16,C,true,true,Compact,Swiglu>,256,
                sizeof(RoutedStreamSmem<16,true,Compact>)) != cudaSuccess || occ <= 0) return false;
        residency = std::min(residency,unsigned(occ));
        return true;
    };
    auto measure_code = [&]<Code C>() {
        return measure.template operator()<C,true,false>() &&
               measure.template operator()<C,true,true>();
    };
    if (!measure_code.template operator()<Code::t4>() || !measure_code.template operator()<Code::invalid>())
        return false;
    constexpr unsigned chunks = expert_width/M_CTA;
    gate_wave_rows() = (sms*residency+chunks-1)/chunks;
    int p5_occ = 0, gu5_occ = 0;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    auto p5_kernel = small_moe_v3() ? gu_swiglu_p5<true,true> : gu_swiglu_p5<true>;
#else
    auto p5_kernel = gu_swiglu_p5<true>;
#endif
    small_decode_p5_fits_wave_cache() =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&p5_occ,p5_kernel,256,0) == cudaSuccess &&
        sms*p5_occ >= blocks*5u;
    small_decode_gu5_fits_wave_cache() =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&gu5_occ,gu_swiglu<1,5,true>,512,0) == cudaSuccess &&
        sms*gu5_occ >= blocks*gu_parts_v<1,5>;
#endif
    return configure(small_gu_finish<1>) &&
           configure(gu_swiglu<1,5>) && configure(gu_swiglu<1,8>) &&
           configure(gu_swiglu<4,4>) && configure(gu_swiglu<4,2>) &&
           configure(exp_down<1,1>) && configure(exp_down<4,1>);
}

template<class Join>
inline bool small_moe(unsigned n,float* input,float* out,const ExpertDesc* table,const Route* routes,
                      Workspace queues,Workspace work,float** down,cudaStream_t route_stream,
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                      cudaStream_t prep,Join join,unsigned* active = nullptr,bool parts5 = c1_gu_parts5_fast(),
                      bool fuse_down = c1_expdown_fused_fast(),
                      bool fits_wave = small_decode_p5_fits_wave_cache(),
                      DecodeInputs decode = {}) {
#else
                      cudaStream_t prep,Join join) {
#endif
    const unsigned slots = top_k*n;
    const auto st = static_cast<cudaStream_t>(work.stream);
    auto* queue = n == 1 ? nullptr : static_cast<Queue*>(queues.data);
    const auto need = fitq10::routed_bytes(n,top_k,hidden,expert_width);
    if (!need.scratch || !work.data || work.bytes < need.scratch || uintptr_t(work.data)%16 ||
        (n > 1 && (!queue || queues.bytes < need.queues || uintptr_t(queue)%alignof(Queue)))) {
        join();
        return false;
    }
    if (queue) group_routes<experts,top_k,4><<<1,experts,0,route_stream>>>(routes,slots,queue,table);
    auto* xq = static_cast<int8_t*>(work.data);
    auto* hq = xq+n*hidden;
    auto* dbuf = reinterpret_cast<float*>(hq+slots*expert_width);
    auto* mid = dbuf+slots*hidden;
    auto* stats = mid+slots*expert_width;
    RhtRows x{xq,stats,reinterpret_cast<int*>(stats+n),hidden,n};
    stats += 2*n;
    RhtRows h{hq,stats,reinterpret_cast<int*>(stats+slots),expert_width,slots};
    // group_routes<experts,top_k,4> emits at most slots jobs (<= 80 for n <= 8).
    // Give every possible job its own grid.y lane to avoid 2nd-wave tails.
    const unsigned groups = slots;
    auto launch = [&]<unsigned N,unsigned GuSplits,unsigned DnSplits>() {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        const size_t offset = (uintptr_t(stats+2*slots)-uintptr_t(work.data)+15u) & ~size_t(15);
        const bool p5 = N == 1 && parts5 && fits_wave &&
                        work.bytes >= offset+5ull*slots*2*expert_width*sizeof(int);
        const bool fused = N == 1 && !down && fuse_down;
        if (N == 1 && decode.scores)
            route_shared_small_n1_kernel<<<2+hidden/(decode_threads/32),decode_threads,0,st>>>(
                matrix(input,n,hidden),table,x,hq,!p5 && fused ? out : nullptr,active,decode);
        else small_input<<<n,hidden/4,0,prep>>>(matrix(input,n,hidden),table,x,N == 1 ? hq : nullptr,
            !p5 && fused ? out : nullptr,N == 1 ? active : nullptr);
#else
        small_input<<<n,hidden/4,0,prep>>>(matrix(input,n,hidden),table,x,N == 1 ? hq : nullptr);
#endif
        if (!join() || cudaGetLastError() != cudaSuccess) return false;
        constexpr unsigned parts = gu_parts_v<N,GuSplits>;
        const dim3 gu(2*expert_width/M_CTA,groups,parts);
        const dim3 dn(hidden/M_CTA,groups,DnSplits);
        static_assert(DnSplits == 1);
#if HDLAB_FAST_FMAD
        auto gate = [&]<bool Fast>() {
            if (p5) {
                auto* accum = reinterpret_cast<int*>(xq+offset);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                if (small_moe_v3())
                    gu_swiglu_p5<Fast,true><<<dim3(gu.x,slots,5),256,0,st>>>(table,routes,x,dbuf,h,accum,fused ? out : nullptr);
                else
#endif
                    gu_swiglu_p5<Fast><<<dim3(gu.x,slots,5),256,0,st>>>(table,routes,x,dbuf,h,accum,fused ? out : nullptr);
                return;
            }
            gu_swiglu<N,GuSplits,Fast && N == 1><<<gu,gu_threads_v<N,GuSplits>,0,st>>>(table,routes,queue,slots,x,dbuf,h);
            if constexpr (N > 1)
                small_gu_finish<parts,Fast><<<slots,expert_width,0,st>>>(table,routes,x,reinterpret_cast<int*>(dbuf),h);
        };
        if (fast_swiglu()) gate.template operator()<true>();
        else gate.template operator()<false>();
#else
        gu_swiglu<N,GuSplits><<<gu,gu_threads_v<N,GuSplits>,0,st>>>(table,routes,queue,slots,x,dbuf,h);
        if constexpr (N > 1)
            small_gu_finish<parts><<<slots,expert_width,0,st>>>(table,routes,x,reinterpret_cast<int*>(dbuf),h);
#endif
#if HDLAB_FAST_FMAD
        if (fused) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            if (small_moe_v3())
                exp_down_fused_v3<<<dim3(dn.x,dn.y,2),256,0,st>>>(table,routes,h,out);
            else if (expdown_v2()) exp_down_fused_v2<<<dn,512,0,st>>>(table,routes,h,out);
            else
#endif
                exp_down_fused<<<dn,512,0,st>>>(table,routes,h,out);
            return true;
        }
#endif
        const auto dst = down_view(dbuf,slots,true,down != nullptr);
        exp_down<N,1><<<dn,dn_threads_v<N>,0,st>>>(table,routes,queue,slots,h,dbuf,dst.dtype == Dtype::Bf16);
        if (!retain_down(down,dst)) {
#if HDLAB_FAST_FMAD
            const bool tiny = small_tiny_fast();
#else
            static const bool tiny = [] {
                const char* value = std::getenv("HDLAB_TINY_DECODE_FAST");
                return !value || value[0] != '0' || value[1] != '\0';
            }();
#endif
            const unsigned threads = n == 1 && tiny ? 32 : 128;
            combine_down(dst,routes,out,st,threads);
        }
        return true;
    };
#if HDLAB_FAST_FMAD
    const bool ok = n == 1 ? (small_decode_gu5_fits_wave_cache() ? launch.template operator()<1,5,1>()
                                                               : launch.template operator()<1,8,1>()) :
#else
    const bool ok = n == 1 ? (small_decode_sms_cache() >= 125u ? launch.template operator()<1,5,1>()
                                                                : launch.template operator()<1,8,1>()) :
#endif
                    n <= 4 ? launch.template operator()<4,4,1>() : launch.template operator()<4,2,1>();
    if (!ok) return false;
    return cudaGetLastError() == cudaSuccess;
}
