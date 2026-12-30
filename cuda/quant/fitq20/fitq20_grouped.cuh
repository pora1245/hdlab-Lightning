// SPDX-License-Identifier: Apache-2.0
#pragma once
// Adapter for the shared FITQ block pipeline. Included after the SM80
// packet decoder and the original SwiGLU/RHT helpers.
namespace hdlab::fitq20 {
namespace gpu {


namespace sm80 {
struct DenseBatch {
    DenseGroup group[8];
    RhtA8Rows a[8];
};
static_assert(sizeof(DenseBatch) <= 4096);

__global__ __launch_bounds__(256, 4)
void batch_rht_kernel(const __grid_constant__ DenseBatch batch) {
    const auto& g = batch.group[blockIdx.y];
    rht_a8_fast128_row<false>(blockIdx.x, g.input, g.weight.sign_in, g.weight.rot_in,
                             batch.a[blockIdx.y], nullptr, 0.f);
}

template<Code C, uint32_t T>
__global__ __launch_bounds__(256, (T == 128u ? 1 : 2))
void batch_imma_kernel(const __grid_constant__ DenseBatch batch) {
    const auto& g = batch.group[blockIdx.z];
    prefill_imma_sm80_tile<C,T>(g.weight, batch.a[blockIdx.z], g.output);
}

} // namespace sm80

template<Code C>
struct BlockCodec {
    static constexpr unsigned block_bytes = 256 * geometry(C).W;
    static constexpr float centre = effective_centre(C);
    const Fitq20Weight *first, *second;
    sm80::SlicePlan<C> plan;
    unsigned tile;

    __device__ BlockCodec(const Fitq20Weight* w, const Fitq20Weight* u, unsigned first_tile = 0)
        : first(w), second(u), tile(first_tile + blockIdx.x) {
        plan.init((threadIdx.x / 32)%8, 32 * sm80::packet_bytes<C>());
    }
    __device__ const uint8_t* data(unsigned p) const {
        const auto* w = p ? second : first;
        return static_cast<const uint8_t*>(w->data) + size_t(tile)*(w->cols/128)*block_bytes;
    }
    __device__ void decode(const uint8_t* src, unsigned (&lo)[4], unsigned (&hi)[4]) const {
        const auto frag = sm80::load_slice_fast<C,true>(src + (threadIdx.x%32)*sm80::packet_bytes<C>(), plan);
        sm80::decode_slice_mma<C>(frag, (threadIdx.x/32)%8, plan.sh, lo, hi);
    }
    __device__ float scale(unsigned p, unsigned col, float v) const {
        const auto* w = p ? second : first;
        return (v*w->unit) * w->s_row[tile*128 + col];
    }
};

template<bool Row = false>
struct FusedA8 {
    const Fitq20ExpertSlot* e;
    RhtA8Rows down;
    float* terms;
    float limit;
    MatrixView hidden{};
    __device__ void operator()(unsigned slot, float* gate, float* up) const {
        // Materialize the lane only at the epilogue. Otherwise the compiler
        // hoists the sign-word offset and five FWHT masks over every K tile.
        unsigned lane;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
        const unsigned b = blockIdx.x;
        auto inverse = [&](float* row, const Fitq20Weight& w) {
            if (w.rot_out == 1) return;
            MatrixView v{row, 512, 512, 1, 128, 16, Dtype::F32};
            auto local = w;
            local.rows = 128;
            if (local.out_signs) local.out_signs += 4*b;
            sm80::warp_fwht_store_row(row, lane, 0, 0, local, v);
        };
        inverse(gate, e->gate);
        inverse(up, e->up);
        const RoutedInput gu{gate, up, e, b*128};
        const float4 value = load_epilogue4<true>(gu, 0, lane, e->down.sign_in, nullptr, limit);
        if constexpr (Row) {
            // Down cannot quantize until all output tiles have contributed
            // to the same row maximum. Reuse the idle BF16 partial arena.
            auto* dst = reinterpret_cast<__nv_bfloat162*>(static_cast<uint8_t*>(hidden.data)
                + size_t(slot)*hidden.stride_bytes) + 64*b + 2*lane;
            dst[0] = __floats2bfloat162_rn(value.x,value.y);
            dst[1] = __floats2bfloat162_rn(value.z,value.w);
            return;
        }
        const size_t j = size_t(slot)*down.num_blocks + b;
        const float term = quantize_rht128(value, lane, e->down.rot_in,
            reinterpret_cast<unsigned*>(down.xq) + j*32 + lane, down.scales + j);
        if (!lane) terms[j] = term;
    }
};

__global__ __launch_bounds__(256,2)
void hidden_row_a8(PrefillRoutes routes, MatrixView v, RhtA8Rows down) {
    const unsigned s = blockIdx.x;
    const int local = routes.local(s);
    if (local < 0) return;
    const auto& w = routes.device[local].down;
    v.data = static_cast<uint8_t*>(v.data) + size_t(s)*v.stride_bytes;
    v.rows = 1;
    v.columns = w.cols;
    // The fused SwiGLU already applied this expert's input signs.
    auto dst = a8_row(down,s,w.cols,w.cols);
    rht_a8_whole_token_row<false>(0,v,nullptr,w.rot_in,dst,nullptr,0.f);
}

struct StorePartial {
    const Fitq20Weight* w;
    MatrixView out;
    unsigned first_tile{};
    __device__ void operator()(unsigned slot, float* row, float*) const {
        sm80::warp_fwht_store_row(row, threadIdx.x%32, slot, (first_tile+blockIdx.x)*128, *w, out);
    }
};

// A trellis step uses all 32 bits, including carries in the two
// phase products. Only the post-product nibble fold is byte-separable.
template<Code C>
struct ExpertCodec : BlockCodec<C> {
    using Base = BlockCodec<C>;
    using Base::Base;

    template<unsigned I>
    __device__ __forceinline__ unsigned quad(const sm80::LaneSlice<C>& s) const {
        constexpr auto g = geometry(C);
        constexpr unsigned phase = I % 4, base = g.kS_c == 8 ? 8 : 0;
        const unsigned state = sm80::extract_static<base+I*g.kS_c,32>(s);
        const unsigned a = state * K0(phase);
        unsigned v = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu);
        if constexpr (g.mode_id == ModeId::Q3)
            v += (state*K1(phase)) & 0x0f0f0f0fu;
        if constexpr (g.f_bits == 1) v += ((s.f0 >> I) & 0x01010101u) << 3;
        return v;
    }
    template<bool Shared>
    __device__ __forceinline__ void unpack(const uint8_t* src, unsigned (&lo)[4], unsigned (&hi)[4]) const {
        if constexpr (geometry(C).V == 4) {
            auto s = sm80::load_slice_fast<C,Shared>(src + (threadIdx.x%32)*sm80::packet_bytes<C>(),this->plan);
            if constexpr (geometry(C).kS_c != 8) {
                const unsigned sh = this->plan.sh;
                s.c0 = __funnelshift_l(s.c1,s.c0,sh);
                s.c1 = __funnelshift_l(s.c2,s.c1,sh);
                s.c2 = __funnelshift_l(s.c3,s.c2,sh);
                s.c3 <<= sh;
            }
            lo[0]=quad<0>(s); lo[1]=quad<4>(s); lo[2]=quad<1>(s); lo[3]=quad<5>(s);
            hi[0]=quad<2>(s); hi[1]=quad<6>(s); hi[2]=quad<3>(s); hi[3]=quad<7>(s);
        } else {
            const auto s = sm80::load_slice_fast<C,Shared>(src + (threadIdx.x%32)*sm80::packet_bytes<C>(),this->plan);
            sm80::decode_slice_mma<C>(s,(threadIdx.x/32)%8,this->plan.sh,lo,hi);
        }
    }
    __device__ void decode(const uint8_t* src, unsigned (&lo)[4], unsigned (&hi)[4]) const {
        unpack<true>(src,lo,hi);
    }
    __device__ void decode_global(const uint8_t* src, unsigned (&lo)[4], unsigned (&hi)[4]) const {
        unpack<false>(src,lo,hi);
    }
};

struct StreamOp {
    PrefillRoutes routes;
    RhtA8Rows a, down;
    float* terms;
    float limit;
    MatrixView out;

    bool row_a8;

    template<bool Pair>
    void launch(pf::Schedule, pf::DeviceQueue, unsigned, unsigned, unsigned, cudaStream_t) const;

    template<bool Pair, pf::Phase Pass>
    __device__ void run(pf::Job job, const unsigned* slots, float* storage, int* dots) const {
        const auto* e = routes.device + job.expert;
        const auto* w = Pair ? &e->gate : &e->down;
        if (blockIdx.x*128 >= w->rows) return;
        const GatherA8 x{Pair ? a : down,job,slots,Pair ? routes.k : 1u,w->cols};
        dispatch_device(w->code, [&]<Code C>() {
            if constexpr (geometry(C).W <= 24) {
                const ExpertCodec<C> codec(w,&e->up);
                auto run = [&](auto finish) {
                    constexpr unsigned P = Pair ? 2 : 1;
                    if constexpr (Pass == pf::Phase::Join)
                        pf::join_rows<P>(codec,x,finish,storage,dots,gridDim.x);
                    else
                        pf::stream_rows<P,Pass==pf::Phase::Split>(codec,x,finish,storage,dots,gridDim.x);
                };
                if constexpr (Pair) run(FusedA8<>{e,down,terms,limit});
                else run(StorePartial{w,out});
            }
            return DispatchStatus::Ok;
        });
    }
};

template<Code C, bool Pair, bool Row>
struct ExpertOp {
    static constexpr unsigned code = unsigned(C), codes = unsigned(Code::fq3)+1;
    PrefillRoutes routes;
    RhtA8Rows a, down;
    float* terms;
    float limit;
    MatrixView out;
    unsigned first_tile;
    __device__ bool accept(unsigned e) const {
        const auto& w = Pair ? routes.device[e].gate : routes.device[e].down;
        return w.code == C && (first_tile+blockIdx.x)*128 < w.rows;
    }
    template<unsigned T>
    __device__ void run(pf::Job job, const unsigned* slots, unsigned char* storage) const {
        const auto* e = routes.device + job.expert;
        const auto* w = Pair ? &e->gate : &e->down;
        const GatherA8 x{a,job,slots,Pair ? routes.k : 1u,w->cols};
        const ExpertCodec<C> codec(w,&e->up,first_tile);
        if constexpr (Pair)
            pf::grouped_block<T,2,Row>(storage,codec,x,FusedA8<Row>{e,down,terms,limit,out});
        else
            pf::grouped_block<T,1,Row>(storage,codec,x,StorePartial{w,out,first_tile});
    }
};

template<bool Pair>
void StreamOp::launch(pf::Schedule plan, pf::DeviceQueue q, unsigned c, unsigned population,
                      unsigned n, cudaStream_t st) const {
    dispatch_code(Code(c), [&]<Code C>() {
        if constexpr (geometry(C).W <= 24) {
            constexpr bool wide = PrefillRoutes::wide<Pair>(unsigned(C));
            auto submit = [&]<bool Row>() {
                ExpertOp<C,Pair,Row> op{routes,Pair ? a : down,down,terms,limit,out,Pair ? 0u : plan.first_tile};
                pf::launch_tiles<Pair,wide,geometry(C).W>(plan,q,op,population,n,st);
            };
            if (row_a8) submit.template operator()<true>();
            else submit.template operator()<false>();
        }
        return DispatchStatus::Ok;
    });
}

template<unsigned T, bool Pair>
__global__ __launch_bounds__(256,2)
void grouped_tile(const __grid_constant__ PrefillRoutes routes, const __grid_constant__ pf::DeviceQueue q,
                  const __grid_constant__ Fitq20ExpertSlot shared, const __grid_constant__ RhtA8Rows a,
                  const __grid_constant__ RhtA8Rows down, float* terms, float limit, const __grid_constant__ MatrixView out) {
    const unsigned j = blockIdx.y;
    pf::Job job;
    if (routes.device) {
        if (j >= *q.size) return;
        job = q.jobs[j];
    } else job = {0, j*T, min(T, a.rows - j*T)};
    const auto* e = routes.device ? routes.device + job.expert : &shared;
    const auto* w = Pair ? &e->gate : &e->down;
    if (blockIdx.x*128 >= w->rows) return;
    const GatherA8 input{a, job, q.slots, Pair ? routes.k : 1u, w->cols};
    constexpr unsigned max_words = Pair ? (T == 64 ? 28 : 32) : (T == 64 ? 48 : 64);
    extern __shared__ __align__(16) unsigned char storage[];
    dispatch_device(w->code, [&]<Code C>() {
        if constexpr (geometry(C).W <= max_words) {
            const BlockCodec<C> codec(w, &e->up);
            if constexpr (Pair)
                pf::grouped_block<T,2>(storage, codec, input, FusedA8<>{e, down, terms, limit});
            else
                pf::grouped_block<T,1>(storage, codec, input, StorePartial{w, out});
        }
        return DispatchStatus::Ok;
    });
}

__global__ void finish_sums(PrefillRoutes routes, RhtA8Rows down, const float* terms) {
    const unsigned s = blockIdx.x, lane = threadIdx.x;
    unsigned blocks = down.num_blocks;
    if (routes.device) {
        const int local = routes.local(s);
        if (local < 0) return;
        blocks = routes.device[local].down.cols / 128;
    }
    float acc = 0.f;
    if (lane < 8)
        for (unsigned b = lane; b < blocks; b += 8)
            acc += terms[size_t(s)*down.num_blocks + b];
    #pragma unroll
    for (int d = 4; d; d /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, d);
    if (!lane) down.weighted_sum[s] = acc;
}

__global__ void combine_prefill(PrefillRoutes routes, const float* weights, MatrixView partial, MatrixView y,
                                unsigned first, unsigned end) {
    const unsigned col = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= end) return;
    float sum = 0.f;
    for (unsigned i = 0; i < routes.k; ++i) {
        const unsigned s = blockIdx.y*routes.k + i;
        if (routes.local(s) < 0) continue;
        const auto* ptr = static_cast<const uint8_t*>(partial.data) + size_t(s)*partial.stride_bytes;
        sum += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[col]) * weights[s];
    }
    write_matrix_elem(y, blockIdx.y, col, sum);
}
void combine_reuse(PrefillRoutes routes,const float* weights,MatrixView partial,MatrixView y,
                   unsigned first,unsigned end,cudaStream_t st) {
    combine_prefill<<<dim3((end-first+255)/256,y.rows),256,0,st>>>(routes,weights,partial,y,first,end);
}
DispatchStatus smem_reuse(ReuseArgs,pf::DeviceQueue,pf::Schedule,std::span<const Fitq20ExpertSlot>,
                         MatrixView,const float*,unsigned*,cudaStream_t,epilogue::OutputColumns,RoutedPath*);
DispatchStatus twostage(StreamOp,pf::DeviceQueue,pf::Schedule,std::span<const Fitq20ExpertSlot>,
                         MatrixView,const float*,Workspace,cudaStream_t,epilogue::OutputColumns,RoutedPath*,bool);
} // namespace gpu

DispatchStatus dense_prefill(std::span<const DenseGroup> groups, Workspace ws, unsigned sms) {
    using S = DispatchStatus;
    gpu::sm80::DenseBatch batch{};
    if (groups.size() < 2 || groups.size() > std::size(batch.group)) return S::Unsupported;
    const auto& w = groups.front().weight;
    const unsigned m = groups.front().input.rows, n = w.rows/128, count = groups.size();
    if (m < 64 || m > 65535u*64u || !sms || geometry(w.code).W < 32 ||
        uint64_t(n)*count*((m+63)/64) < sms) return S::Unsupported;
    const auto stride = rht_workspace_bytes(m,w.cols);
    if (!ws.data || (uintptr_t(ws.data)&255) || stride > ws.bytes/count) return S::Capacity;
    for (unsigned j = 0; j < count; ++j) {
        const auto& g = groups[j];
        const auto& v = g.weight;
        if (!v.valid() || v.rows != w.rows || v.cols != w.cols || v.code != w.code ||
            v.rows%128 || v.cols%128 || v.a8_block_size != 128 || v.layout != 1 ||
            (uintptr_t(v.data)&15) || v.rot_in <= 1 || v.rot_in > 128 || 128%v.rot_in ||
            !v.rot_out || v.rot_out > 128 || 128%v.rot_out ||
            !gpu::valid_matrix_view(g.input,m,w.cols) || !gpu::valid_matrix_view(g.output,m,w.rows))
            return S::Unsupported;
        batch.group[j] = g;
        if (!bind_rht_workspace({static_cast<uint8_t*>(ws.data) + j*stride,stride,ws.stream},
                                m,w.cols,128,batch.a[j])) return S::Capacity;
    }
    const auto st = static_cast<cudaStream_t>(ws.stream);
    return gpu::dispatch_code(w.code, [&]<Code C>() {
        if constexpr (geometry(C).W >= 32) {
            gpu::sm80::batch_rht_kernel<<<dim3(m,count),256,0,st>>>(batch);
            if (cudaGetLastError() != cudaSuccess) return S::Invalid;
            auto launch = [&]<unsigned T>() {
                gpu::sm80::batch_imma_kernel<C,T><<<dim3(n,(m+T-1)/T,count),256,0,st>>>(batch);
                return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
            };
            return launch.template operator()<64>();
        }
        return S::Unsupported;
    });
}

DispatchStatus moe_prefill(MatrixView x, MatrixView y, const int* ids, const int* map,
    const float* weights, std::span<const Fitq20ExpertSlot> table, const Fitq20ExpertSlot* device,
    unsigned k, float limit, MatrixView partial, Workspace ws, unsigned sms, unsigned global_experts, RoutedPath* path,
    epilogue::OutputColumns columns, Workspace extra, const RhtA8Rows* basis) {
    namespace pf = fitq20::prefill;
    using S = DispatchStatus;
    const unsigned m = x.rows, h = x.columns, slots = m*k;
    if (path) *path = RoutedPath::Grouped;
    const char* toggle = std::getenv("HDLAB_FITQ_MOE_STREAM");
    const char* setting = std::getenv("HDLAB_FITQ20_PLAN2");
    const bool stream = device && (!toggle || *toggle!='0') && (!setting || *setting!='0');
    const auto plan = prefill_plan(table,h,m,k,sms,global_experts,stream);
    const bool packed = plan.gate_words <= 24 && plan.down_words <= 24;
    const bool short_rows = stream && packed && m <= 32;
    if (m <= 16 && !short_rows) return S::Unsupported;
    if (!plan.tile) return S::Unsupported;
    const unsigned experts = device ? table.size() : 0;
    if (!gpu::valid_matrix_view(x,m,h) || x.dtype != Dtype::Bf16 || !gpu::valid_matrix_view(y,m,h) ||
        !std::isfinite(limit) || (device ? (!ids || !map || !weights || partial.dtype != Dtype::Bf16 ||
        !gpu::valid_matrix_view(partial,slots,h)) : (table.size()!=1 || k!=1))) return S::Invalid;
    const auto need = prefill_bytes(m,h,plan.width,k,experts);
    if (!need || !ws.data || (uintptr_t(ws.data)&255) || ws.bytes < need) return S::Capacity;
    auto st = static_cast<cudaStream_t>(ws.stream);
    const auto& e = table.front();
    RhtA8Rows input{}, down{};
    const auto input_bytes = rht_workspace_bytes(m,h);
    const bool large = device && m >= 1024 && (!setting || *setting!='0');
    const bool tiled = device && (!setting || *setting != '0') && (packed || large);
    const char* use_row = std::getenv("HDLAB_FITQ20_MOE_ROW_A8");
    // One signed INT8 dot must fit in INT32 even at both extrema.
    const bool row = tiled && m > 32 && (!use_row || *use_row != '0') &&
                     plan.width <= h && h <= 131072 && !((uintptr_t(partial.data) | partial.stride_bytes) & 7);
    if (row && path) *path = RoutedPath::RowA8;
    if (!row && plan.gate_words>32) return S::Unsupported;
    if (basis && row && basis->cols==h && basis->rows==m && basis->b_a8==h) input=*basis;
    else {
        auto rc = prequant_rht_a8(x, e.gate.sign_in, e.gate.rot_in, row ? h : 128, {ws.data,input_bytes,st}, input);
        if (rc != S::Ok) return rc;
    }
    auto* base = static_cast<uint8_t*>(ws.data) + input_bytes;
    if (!bind_rht_workspace({base,ws.bytes-input_bytes,st},slots,plan.width,row ? plan.width : 128,down)) return S::Capacity;
    auto* terms = reinterpret_cast<float*>(base + rht_workspace_bytes(slots,plan.width));
    auto* mem = reinterpret_cast<unsigned*>(terms + ((size_t(slots)*down.num_blocks + 63) & ~size_t(63)));
    const gpu::PrefillRoutes routes{ids,map,device,experts,k};
    if (row) {
        const char* reuse=std::getenv("HDLAB_FITQ20_MOE_SMEM_REUSE");
        if (!reuse || *reuse!='0') {
            // Block maxima occupy the reserved terms slab. Keep both
            // compact projection lists in the sealed trailing job arena.
            auto* arena=reinterpret_cast<unsigned*>(terms+((size_t(slots)*(plan.width/128)+63)&~size_t(63)));
            const auto rc=gpu::smem_reuse({routes,input,down,limit,partial},
                {arena,arena+experts,arena+2*experts,arena+2*experts+slots,
                 reinterpret_cast<pf::Job*>(arena+2*experts+slots+7)},
                {slots,plan.width,h,sms,global_experts,false},table,y,weights,
                reinterpret_cast<unsigned*>(terms),st,columns,path);
            if (rc!=S::Unsupported) return rc;
        }
    }
    if (large && row) {
        const char* flag=std::getenv("HDLAB_FITQ20_MOE_TWOSTAGE");
        const bool enable=flag && *flag=='1';
        if (enable && (extra.data || !packed)) {
            // Row A8 uses no block terms. Place the extended code prefixes
            // there so the original sealed queue and decode layout stay fixed.
            auto* ptr=reinterpret_cast<unsigned*>(terms);
            pf::DeviceQueue full{ptr,ptr+experts,ptr+2*experts,ptr+2*experts+slots,
                reinterpret_cast<pf::Job*>(ptr+2*experts+slots+2*unsigned(Code::invalid)+1)};
            if (!epilogue::OutputColumns::supported(h)) columns={};
            const auto rc=gpu::twostage({routes,input,down,nullptr,limit,partial,true},full,
                {slots,plan.width,h,sms,global_experts,false},table,y,weights,extra,st,columns,path,enable);
            if (rc!=S::Unsupported || !packed) return rc;
        }
    }
    if (large && row && !packed) return S::Unsupported;
    if (tiled && packed) {
        constexpr unsigned codes = unsigned(Code::fq3)+1;
        pf::DeviceQueue q{mem,mem+experts,mem+2*experts,mem+2*experts+slots,
            reinterpret_cast<pf::Job*>(mem+2*experts+slots+2*codes+1)};
        const pf::Schedule schedule{slots,plan.width,h,sms,global_experts,short_rows};
        const bool split = short_rows && schedule.partitions(experts,true) &&
                           pf::split_bytes(slots,h,plan.width) <= ws.bytes-need;
        if (path && short_rows) *path = split ? RoutedPath::Split : RoutedPath::Stream;
        auto* dots = split ? reinterpret_cast<int*>(static_cast<uint8_t*>(ws.data)+need) : nullptr;
        if (!split && pf::prepare_queue(routes,q,slots,short_rows,st) != cudaSuccess) return S::Invalid;
        const gpu::StreamOp op{routes,input,down,terms,limit,partial,row};
        if (short_rows || !epilogue::OutputColumns::supported(h)) columns = {};
        if (!pf::project<true,codes>(schedule,q,op,table,dots,st,{},[&](unsigned,unsigned) {
                if (row) gpu::hidden_row_a8<<<slots,256,0,st>>>(routes,partial,down);
                else gpu::finish_sums<<<slots,32,0,st>>>(routes,down,terms);
                return cudaGetLastError() == cudaSuccess;
            })) return S::Invalid;
        const bool ok = pf::project<false,codes>(schedule,q,op,table,dots,st,columns,
            [&](unsigned first, unsigned end) {
                gpu::combine_prefill<<<dim3((end-first+255)/256,m),256,0,st>>>(routes,weights,partial,y,first,end);
                return cudaGetLastError() == cudaSuccess;
            });
        return ok ? S::Ok : S::Invalid;
    }
    auto launch = [&]<unsigned T>() {
        pf::DeviceQueue q{};
        unsigned jobs = (m+T-1)/T;
        pf::DeviceQueue tail{};
        if (device) {
            jobs = pf::job_capacity(slots,experts,T);
            q = {mem, mem+experts, mem+2*experts, mem+2*experts+slots,
                 reinterpret_cast<pf::Job*>(mem+2*experts+slots+2)};
            if (cudaMemsetAsync(q.counts,0,4ull*experts,st) != cudaSuccess) return S::Invalid;
            pf::bucket_slots<gpu::PrefillRoutes,false><<<(slots+255)/256,256,0,st>>>(routes,slots,q);
            pf::bucket_jobs<T><<<1,256,0,st>>>(experts,q);
            pf::bucket_slots<gpu::PrefillRoutes,true><<<(slots+255)/256,256,0,st>>>(routes,slots,q);
            if constexpr (T == 64) {
                tail = q;
                ++tail.size;
                q.jobs += experts;
            }
        }
        const MatrixView out = device ? partial : y;
        auto project = [&]<bool Pair>() {
            const unsigned n = (Pair ? plan.width : h)/128;
            auto smem = [&](unsigned rows) {
                return pf::panel_bytes(rows,Pair ? plan.gate_words : plan.down_words);
            };
            gpu::grouped_tile<T,Pair><<<dim3(n,jobs),256,smem(T),st>>>(routes,q,e,Pair ? input : down,down,terms,limit,out);
            if constexpr (T == 64) {
                if (device)
                    gpu::grouped_tile<32,Pair><<<dim3(n,experts),256,smem(32),st>>>(
                        routes,tail,e,Pair ? input : down,down,terms,limit,out);
            }
        };
        project.template operator()<true>();
        gpu::finish_sums<<<slots,32,0,st>>>(routes,down,terms);
        project.template operator()<false>();
        if (device)
            gpu::combine_prefill<<<dim3((h+255)/256,m),256,0,st>>>(routes,weights,partial,y,0,h);
        return cudaGetLastError() == cudaSuccess ? S::Ok : S::Invalid;
    };
    return plan.tile == 64 ? launch.template operator()<64>() : launch.template operator()<32>();
}
} // namespace hdlab::fitq20
