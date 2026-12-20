#pragma once

// Included inside qwen38_forward's private namespace, after Exact and MMA helpers.
// Each CTA owns its output rows. Only the long-K case needs a block barrier.
template<unsigned N,unsigned Warps>
__device__ __forceinline__ void exact_store(float (&sum)[N],float* y,unsigned rows,
                                            unsigned row,unsigned count,float scale) {
    const unsigned tid = threadIdx.x;
#pragma unroll
    for (unsigned t = 0; t < N; ++t) sum[t] = warp_reduce(sum[t]);
    if constexpr (Warps == 1) {
        if (!(tid%32)) {
#pragma unroll
            for (unsigned t = 0; t < N; ++t)
                if (t < count) y[t*rows+row] = sum[t]*scale;
        }
    } else {
        __shared__ float part[N][8];
        if (!(tid%32)) {
#pragma unroll
            for (unsigned t = 0; t < N; ++t) part[t][tid/32] = sum[t];
        }
        __syncthreads();
        const unsigned t = tid/32;
        if (t < count) {
            const float v = warp_reduce<false,8>(part[t][tid%8]);
            if (!(tid%32)) y[t*rows+row] = v*scale;
        }
    }
}

__device__ __forceinline__ float4 exact_unpack(unsigned lo,unsigned hi) {
    const float2 a = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(lo),uint16_t(lo>>16)});
    const float2 b = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(hi),uint16_t(hi>>16)});
    return {a.x,a.y,b.x,b.y};
}

__device__ __forceinline__ float exact_fma4(float a,float4 w,float4 x) {
    a = __fmaf_rn(w.x,x.x,a);
    a = __fmaf_rn(w.y,x.y,a);
    a = __fmaf_rn(w.z,x.z,a);
    return __fmaf_rn(w.w,x.w,a);
}

template<unsigned N,unsigned Warps>
__device__ __forceinline__ void exact_bf16_dot(float (&sum)[N],const uint4* w,const float* input,
                                               unsigned cols,unsigned count) {
    for (unsigned k = threadIdx.x%(32*Warps); k < cols/8; k += 32*Warps) {
        const uint4 bits = __ldcs(w+k);
        const float4 a = exact_unpack(bits.x,bits.y), b = exact_unpack(bits.z,bits.w);
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if (t < count) {
                const auto* x = reinterpret_cast<const float4*>(input+t*cols)+2*k;
                sum[t] = exact_fma4(exact_fma4(sum[t],a,x[0]),b,x[1]);
            }
        }
    }
}

template<unsigned N,unsigned Warps>
__global__ __launch_bounds__(256) void exact_bf16_gemv_kernel(const __grid_constant__ Exact op,unsigned count) {
    const unsigned row = blockIdx.x*(8/Warps)+threadIdx.x/(32*Warps);
    if (row >= op.w.rows) return;
    const unsigned cols = op.w.cols, first = blockIdx.y*N;
    const unsigned tokens = min(count-first,N);
    const auto* w = reinterpret_cast<const uint4*>(op.w.raw)+uint64_t(row)*(cols/8);
    float sum[N]{};
    exact_bf16_dot<N,Warps>(sum,w,op.x+first*cols,cols,tokens);
    exact_store<N,Warps>(sum,op.y+first*op.w.rows,op.w.rows,row,tokens,1.f);
}

__device__ __forceinline__ void exact_ldmatrix_x2(uint32_t& b0,uint32_t& b1,const void* addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(unsigned(__cvta_generic_to_shared(addr))) : "memory");
}

// Wide-M BF16 Tensor Core decode/small-batch projection (rows > 640, n <= 32).
// Activations live on MMA M (8 or 16 tokens), eight output rows on MMA N,
// streamed via a 3-stage K128 cp.async.cg pipeline (L1-bypassing weights keep
// small activations resident in L1). Zero Split-K, zero atomics, zero workspace.
template<unsigned N_CAP>
__global__ __launch_bounds__(128,8) void exact_bf16_tc_m8_kernel(
    const __grid_constant__ Exact op,unsigned count) {
    static_assert(N_CAP == 8 || N_CAP == 16);
    __shared__ union {
        __align__(16) uint32_t w[3][8][64];
        float red[4][N_CAP][9];
    } sm;
    const unsigned tid = threadIdx.x, warp = tid>>5, lane = tid&31;
    const unsigned g_id = lane>>2, t4 = lane&3;
    const unsigned rows = op.w.rows, cols = op.w.cols;
    const unsigned row_base = blockIdx.x*8;
    const unsigned tok_base = blockIdx.y*N_CAP;
    const unsigned tokens = min(count-tok_base,N_CAP);

    const unsigned r_cp = tid>>4, c_cp = tid&15;
    const unsigned c_cp_swz = c_cp^r_cp;
    const unsigned cp_row = min(row_base+r_cp,rows-1);
    const uint8_t* w_row = op.w.raw+uint64_t(cp_row)*cols*2;

    const unsigned r_ld = lane&7, half_ld = (lane>>3)&1;
    const unsigned c_ld0 = (warp*4+half_ld)^r_ld;
    const unsigned c_ld1 = (warp*4+2+half_ld)^r_ld;

    const float* x0 = g_id < tokens ? op.x+uint64_t(tok_base+g_id)*cols : nullptr;
    [[maybe_unused]] const float* x1 = (N_CAP == 16 && g_id+8 < tokens)
        ? op.x+uint64_t(tok_base+g_id+8)*cols : nullptr;

    auto stage = [&](unsigned slot,unsigned k) {
        const unsigned col = k+c_cp*8;
        const bool valid = col < cols;
        exact_copy16(&sm.w[slot][r_cp][4*c_cp_swz],
                     valid ? w_row+uint64_t(col)*2 : w_row,
                     valid ? 16u : 0u);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned steps = (cols+127)>>7;
    stage(0,0);
    if (steps > 1) stage(1,128);

    float d[4]{};
    unsigned cur = 0;
#pragma unroll 1
    for (unsigned step = 0; step < steps; ++step) {
        if (step+1 < steps)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const unsigned k = step<<7;
        if (step+2 < steps) stage(cur ? cur-1 : 2,k+256);

        // The zero-filled K128 stage covers both K16 weight fragments.
        uint4 b;
        exact_ldmatrix_x4(b.x,b.y,b.z,b.w,&sm.w[cur][r_ld][4*(lane < 16 ? c_ld0 : c_ld1)]);

#pragma unroll
        for (unsigned sub = 0; sub < 2; ++sub) {
            const unsigned k_sub = k+warp*32+sub*16;
            if (k_sub < cols) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (x0) {
                    const auto* p0 = reinterpret_cast<const float2*>(x0+k_sub);
                    a0 = exact_pair(p0[t4]);
                    a2 = exact_pair(p0[t4+4]);
                }
                if constexpr (N_CAP == 16) {
                    if (x1) {
                        const auto* p1 = reinterpret_cast<const float2*>(x1+k_sub);
                        a1 = exact_pair(p1[t4]);
                        a3 = exact_pair(p1[t4+4]);
                    }
                }
                const unsigned b0 = sub ? b.z : b.x, b1 = sub ? b.w : b.y;
                mma_m16n8k16_f32_bf16(d[0],d[1],d[2],d[3],a0,a1,a2,a3,b0,b1);
            }
        }
        cur = cur == 2 ? 0 : cur+1;
    }

    __syncthreads();
    sm.red[warp][g_id][2*t4] = d[0];
    sm.red[warp][g_id][2*t4+1] = d[1];
    if constexpr (N_CAP == 16) {
        sm.red[warp][g_id+8][2*t4] = d[2];
        sm.red[warp][g_id+8][2*t4+1] = d[3];
    }
    __syncthreads();

    if (tid < tokens*8) {
        const unsigned t = tid>>3, m = tid&7;
        const unsigned row = row_base+m;
        if (row < rows) {
            const float v = sm.red[0][t][m]+sm.red[1][t][m]+sm.red[2][t][m]+sm.red[3][t][m];
            op.y[uint64_t(tok_base+t)*rows+row] = v;
        }
    }
}

// Fused BF16 Tensor Core shared expert: gate + up + SwiGLU + exact FP32 router.
// Activations on MMA M (8 or 16 tokens), eight output rows on MMA N, 3-stage
// K128 cp.async.cg pipeline, adaptive Split-K (S=1 when M is wide or ws is null).
// Tile 0 reuses already-loaded FP32 activations to compute shared_router in FP32.
template<unsigned N_CAP>
__global__ __launch_bounds__(N_CAP == 32 ? 256 : 128, N_CAP == 32 ? 4 : 8) void shared_gate_up_swiglu_tc_kernel(
    const uint8_t* gate,const uint8_t* up,const uint8_t* router,const float* x,
    float* out,float* scale,unsigned rows,unsigned cols,unsigned count,
    float* ws,unsigned* cnt,float stream_fraction = 1.f) {
    static_assert(N_CAP == 32 || N_CAP == 8 || N_CAP == 16);
    // Two four-warp groups consume the same staged weights at T=32.
    // Keep activation and reduction indices local to each 16-token slice.
    constexpr unsigned groups = N_CAP == 32 ? 2 : 1;
    constexpr unsigned slice = N_CAP/groups;
    const unsigned group = groups == 2 ? threadIdx.x/128 : 0;
    __shared__ union {
        __align__(16) uint32_t w[3][2][8][64];
        struct {
            float g[4][slice][9];
            float u[4][slice][9];
            float r[4][slice];
        } red[groups];
    } sm;
    __shared__ unsigned s_last;

    const unsigned tid = threadIdx.x%128, warp = tid>>5, lane = tid&31;
    const unsigned g_id = lane>>2, t4 = lane&3;
    const unsigned tile_m = blockIdx.x, split_id = blockIdx.y, S = gridDim.y;
    const unsigned row_base = tile_m*8;
    // Fused launches always contain exactly one token plane.
    const unsigned token_plane = groups == 2 ? 0 : blockIdx.z;
    const unsigned tok_base = token_plane*N_CAP+group*slice;
    const unsigned tokens = min(count-tok_base,slice);
    const bool route_tile = tile_m == 0 && router != nullptr;

    // The fused launch is restricted to full K128 tiles at hidden width.
    if constexpr (groups == 2) cols = 2560;
    const unsigned total_k128 = (cols+127)>>7;
    // The common two-way split has ten full K128 steps on each side.
    // Keep the same K boundaries and accumulation order as the general case.
    const bool halves = groups == 2 && S == 2;
    const unsigned k128_beg = halves ? 10*split_id : (total_k128*split_id)/S;
    const unsigned k128_end = halves ? k128_beg+10 : (total_k128*(split_id+1))/S;
    const unsigned steps = k128_end-k128_beg;
    const unsigned k_beg = k128_beg<<7;
    const unsigned k_end = min(k128_end<<7,cols);

    const unsigned r_cp = tid>>4, c_cp = tid&15;
    const unsigned c_cp_swz = c_cp^r_cp;
    const unsigned cp_row = min(row_base+r_cp,rows-1);
    const uint8_t* gate_row = gate+uint64_t(cp_row)*cols*2;
    const uint8_t* up_row = up+uint64_t(cp_row)*cols*2;

    const unsigned r_ld = lane&7, half_ld = (lane>>3)&1;
    const unsigned c_ld0 = (warp*4+half_ld)^r_ld;
    const unsigned c_ld1 = (warp*4+2+half_ld)^r_ld;

    const float* x0 = g_id < tokens ? x+uint64_t(tok_base+g_id)*cols : nullptr;
    [[maybe_unused]] const float* x1 = (slice == 16 && g_id+8 < tokens)
        ? x+uint64_t(tok_base+g_id+8)*cols : nullptr;
    const auto* r_u32 = reinterpret_cast<const uint32_t*>(router);

    const uint8_t* group_row = group ? up_row : gate_row;
    uint64_t policy = 0;
    if constexpr (groups == 2)
        asm("createpolicy.fractional.L2::evict_first.b64 %0, %1;" : "=l"(policy) : "f"(stream_fraction));
    auto stage = [&](unsigned slot,unsigned k) {
        const unsigned col = k+c_cp*8;
        const bool valid = col < k_end;
        const unsigned bytes = valid ? 16u : 0u;
        const uint64_t off = valid ? uint64_t(col)*2 : 0;
        if constexpr (groups == 2) {
            const auto dst = __cvta_generic_to_shared(&sm.w[slot][group][r_cp][4*c_cp_swz]);
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                         :: "r"(unsigned(dst)), "l"(group_row+2u*col), "l"(policy) : "memory");
        } else {
            exact_copy16(&sm.w[slot][0][r_cp][4*c_cp_swz],gate_row+off,bytes);
            exact_copy16(&sm.w[slot][1][r_cp][4*c_cp_swz],up_row+off,bytes);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage(0,k_beg);
    if (steps > 1) stage(1,k_beg+128);

    float dg[4]{}, du[4]{};
    float r_sum0 = 0.f;
    [[maybe_unused]] float r_sum1 = 0.f;
    unsigned cur = 0;

#pragma unroll 1
    for (unsigned step = 0; step < steps; ++step) {
        if (step+1 < steps)
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        else
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const unsigned k = k_beg+(step<<7);
        if (step+2 < steps) stage(cur ? cur-1 : 2,k+256);

#pragma unroll
        for (unsigned sub = 0; sub < 2; ++sub) {
            const unsigned k_sub = k+warp*32+sub*16;
            if (groups == 2 || k_sub < k_end) {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                if (x0) {
                    const auto* p0 = reinterpret_cast<const float2*>(x0+k_sub);
                    const float2 v0 = p0[t4], v1 = p0[t4+4];
                    a0 = exact_pair(v0);
                    a2 = exact_pair(v1);
                    if (route_tile) {
                        const uint32_t lo = r_u32[(k_sub>>1)+t4];
                        const uint32_t hi = r_u32[(k_sub>>1)+t4+4];
                        const float2 rw0 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(lo),uint16_t(lo>>16)});
                        const float2 rw1 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(hi),uint16_t(hi>>16)});
                        r_sum0 = __fmaf_rn(rw0.x,v0.x,r_sum0);
                        r_sum0 = __fmaf_rn(rw0.y,v0.y,r_sum0);
                        r_sum0 = __fmaf_rn(rw1.x,v1.x,r_sum0);
                        r_sum0 = __fmaf_rn(rw1.y,v1.y,r_sum0);
                    }
                }
                if constexpr (slice == 16) {
                    if (x1) {
                        const auto* p1 = reinterpret_cast<const float2*>(x1+k_sub);
                        const float2 v2 = p1[t4], v3 = p1[t4+4];
                        a1 = exact_pair(v2);
                        a3 = exact_pair(v3);
                        if (route_tile) {
                            const uint32_t lo = r_u32[(k_sub>>1)+t4];
                            const uint32_t hi = r_u32[(k_sub>>1)+t4+4];
                            const float2 rw0 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(lo),uint16_t(lo>>16)});
                            const float2 rw1 = __bfloat1622float2(__nv_bfloat162_raw{uint16_t(hi),uint16_t(hi>>16)});
                            r_sum1 = __fmaf_rn(rw0.x,v2.x,r_sum1);
                            r_sum1 = __fmaf_rn(rw0.y,v2.y,r_sum1);
                            r_sum1 = __fmaf_rn(rw1.x,v3.x,r_sum1);
                            r_sum1 = __fmaf_rn(rw1.y,v3.y,r_sum1);
                        }
                    }
                }
                uint32_t bg0, bg1, bu0, bu1;
                const unsigned c_ld = sub == 0 ? c_ld0 : c_ld1;
                if constexpr (groups == 2) {
                    // The upper address half supplies the matching up fragment.
                    exact_ldmatrix_x4(bg0,bg1,bu0,bu1,&sm.w[cur][lane/16][r_ld][4*c_ld]);
                } else {
                    exact_ldmatrix_x2(bg0,bg1,&sm.w[cur][0][r_ld][4*c_ld]);
                    exact_ldmatrix_x2(bu0,bu1,&sm.w[cur][1][r_ld][4*c_ld]);
                }
                mma_m16n8k16_f32_bf16(dg[0],dg[1],dg[2],dg[3],a0,a1,a2,a3,bg0,bg1);
                mma_m16n8k16_f32_bf16(du[0],du[1],du[2],du[3],a0,a1,a2,a3,bu0,bu1);
            }
        }
        cur = cur == 2 ? 0 : cur+1;
    }

    __syncthreads();
    auto& red = sm.red[group];
    red.g[warp][g_id][2*t4] = dg[0];
    red.g[warp][g_id][2*t4+1] = dg[1];
    red.u[warp][g_id][2*t4] = du[0];
    red.u[warp][g_id][2*t4+1] = du[1];
    if constexpr (slice == 16) {
        red.g[warp][g_id+8][2*t4] = dg[2];
        red.g[warp][g_id+8][2*t4+1] = dg[3];
        red.u[warp][g_id+8][2*t4] = du[2];
        red.u[warp][g_id+8][2*t4+1] = du[3];
    }
    if (route_tile) {
        r_sum0 += __shfl_xor_sync(0xffffffffu,r_sum0,1);
        r_sum0 += __shfl_xor_sync(0xffffffffu,r_sum0,2);
        if (t4 == 0) red.r[warp][g_id] = r_sum0;
        if constexpr (slice == 16) {
            r_sum1 += __shfl_xor_sync(0xffffffffu,r_sum1,1);
            r_sum1 += __shfl_xor_sync(0xffffffffu,r_sum1,2);
            if (t4 == 0) red.r[warp][g_id+8] = r_sum1;
        }
    }
    __syncthreads();

    const unsigned t_stride = groups == 2 || gridDim.z == 1 ? count : N_CAP;
    const unsigned tile_elems = 8*t_stride;
    const unsigned tile_id = token_plane*gridDim.x+tile_m;
    const uint64_t base = uint64_t(tile_id)*S*2*tile_elems;
    const uint64_t router_base = uint64_t(groups == 2 ? 1 : gridDim.z)*gridDim.x*S*2*tile_elems;

    if (tid < tokens*8) {
        const unsigned t = tid>>3, m = tid&7;
        const float gv = red.g[0][t][m]+red.g[1][t][m]+red.g[2][t][m]+red.g[3][t][m];
        const float uv = red.u[0][t][m]+red.u[1][t][m]+red.u[2][t][m]+red.u[3][t][m];
        if (S > 1) {
            const uint64_t off = base+uint64_t(split_id)*2*tile_elems+threadIdx.x;
            ws[off] = gv;
            ws[off+tile_elems] = uv;
        } else {
            const unsigned row = row_base+m;
            if (row < rows)
                out[uint64_t(tok_base+t)*rows+row] = gv*sigmoid(gv)*uv;
        }
    }
    if (route_tile && tid < tokens) {
        const float rv = red.r[0][tid]+red.r[1][tid]+red.r[2][tid]+red.r[3][tid];
        if (S > 1) ws[router_base+(uint64_t(token_plane)*S+split_id)*t_stride+group*slice+tid] = rv;
        else scale[tok_base+tid] = rv;
    }
    if (S == 1) return;

    // Release all partials with one GPU-scope atomic per block. The
    // acquiring block reads them in the original split order.
    if (!fitq10::sm80::arrive(cnt+tile_id,S,s_last)) return;

    if (tid < tokens*8) {
        const unsigned t = tid>>3, m = tid&7;
        const unsigned row = row_base+m;
        if (row < rows) {
            float gv = 0.f, uv = 0.f;
#pragma unroll 2
            for (unsigned sp = 0; sp < S; ++sp) {
                const uint64_t off = base+uint64_t(sp)*2*tile_elems+threadIdx.x;
                gv += __ldcg(ws+off);
                uv += __ldcg(ws+off+tile_elems);
            }
            out[uint64_t(tok_base+t)*rows+row] = gv*sigmoid(gv)*uv;
        }
    }
    if (route_tile && tid < tokens) {
        float rv = 0.f;
#pragma unroll 2
        for (unsigned sp = 0; sp < S; ++sp)
            rv += __ldcg(ws+router_base+(uint64_t(token_plane)*S+sp)*t_stride+group*slice+tid);
        scale[tok_base+tid] = rv;
    }
    fitq10::sm80::reset_counter(cnt+tile_id);
}

// Scalar n<=2 shared gate+up+router+SwiGLU GEMV (0 Split-K, 32 regs @ N=1).
template<unsigned N>
__global__ __launch_bounds__(256) void shared_gate_up_swiglu_bf16_kernel(
    const uint4* gate,const uint4* up,const uint4* router,const float* x,
    float* out,float* scale,unsigned count) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const bool route = row == shared_width;
    const unsigned base = row*(hidden/8);
    float g[N]{}, u[N]{};
    for (unsigned k = tid; k < hidden/8; k += 256) {
        const uint4 a = __ldcs(route ? router+k : gate+base+k);
        const uint4 b = route ? uint4{} : __ldcs(up+base+k);
        const float4 g0 = exact_unpack(a.x,a.y), g1 = exact_unpack(a.z,a.w);
        const float4 u0 = exact_unpack(b.x,b.y), u1 = exact_unpack(b.z,b.w);
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if (t < count) {
                const auto* v = reinterpret_cast<const float4*>(x+t*hidden)+2*k;
                g[t] = exact_fma4(exact_fma4(g[t],g0,v[0]),g1,v[1]);
                u[t] = exact_fma4(exact_fma4(u[t],u0,v[0]),u1,v[1]);
            }
        }
    }
    __shared__ float2 part[N][8];
#pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        const float2 v{warp_reduce(g[t]),warp_reduce(u[t])};
        if (!(tid%32)) part[t][tid/32] = v;
    }
    __syncthreads();
    const unsigned t = tid/32;
    if (t < count) {
        const float2 v = part[t][tid%8];
        const float a = warp_reduce<false,8>(v.x), b = warp_reduce<false,8>(v.y);
        if (!(tid%32)) {
            if (route) scale[t] = a;
            else out[t*shared_width+row] = a*sigmoid(a)*b;
        }
    }
}

template<class Launch>
bool exact_decode(unsigned count,Launch launch) {
    if (count == 1) launch.template operator()<1>();
    else if (count <= 4) launch.template operator()<4>();
    else launch.template operator()<8>();
    return cudaGetLastError() == cudaSuccess;
}

inline bool can_run_shared_gate_up_swiglu(const Tensor& gate,const Tensor& up,const Tensor& router,
                                          const float* x,const float* out,const float* scale) {
    const unsigned rows = gate.rows, cols = gate.cols;
    return gate.raw && up.raw && x && out && rows && cols && !(cols&15) &&
           gate.type == Dtype::Bf16 && up.type == Dtype::Bf16 &&
           !(uintptr_t(gate.raw)&15) && !(uintptr_t(up.raw)&15) && !(uintptr_t(x)&7) &&
           up.rows == rows && up.cols == cols &&
           (!router.raw || (router.type == Dtype::Bf16 && !(uintptr_t(router.raw)&15) &&
                            router.cols == cols && scale != nullptr));
}

unsigned shared_gate_splits(unsigned count,unsigned rows,unsigned cols,bool router,
                            Workspace work,ExactSplit split) {
    const unsigned cap = count <= 8 ? 8 : 16;
    const unsigned tiles = ceil_div(rows,8);
    const unsigned planes = ceil_div(count,cap);
    const uint64_t total = uint64_t(tiles)*planes;
    const unsigned total_k128 = ceil_div(cols,128);
    auto* ws = static_cast<float*>(work.data);
    unsigned S = 1;
    if (total && total <= exact_counters && total_k128 >= 2 && ws &&
        !(uintptr_t(ws)&15) && split.counters && split.sms) {
        const unsigned t_stride = planes == 1 ? count : cap;
        const uint64_t per_split = (total*16+(router ? planes : 0))*t_stride*sizeof(float);
        const uint64_t max_s = std::min<uint64_t>({16u,total_k128,work.bytes/per_split});
        if (max_s >= 2 && total < 3ull*split.sms) {
            uint64_t target = (3ull*split.sms)/total;
            if (target <= 1 && max_s >= 2 && total_k128 >= 16) {
                const uint64_t w1 = ceil_div(total,uint64_t(split.sms))*split.sms;
                const uint64_t w2 = ceil_div(total*2,uint64_t(split.sms))*split.sms;
                if (total*2*w1 > total*w2 && (total*2*100)/w2 > (total*100)/w1+10) target = 2;
            }
            S = unsigned(std::max<uint64_t>(1,std::min<uint64_t>(max_s,target)));
        }
    }
    return S;
}

bool run_shared_gate_up_swiglu(void* stream,unsigned count,const Tensor& gate,const Tensor& up,
                               const Tensor& router,const float* x,float* out,float* scale,
                               Workspace work,ExactSplit split) {
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = gate.rows, cols = gate.cols;
    if (!count || !rows || !cols) return true;
    if (!can_run_shared_gate_up_swiglu(gate,up,router,x,out,scale)) return false;
    const unsigned cap = count <= 8 ? 8 : 16;
    const unsigned tiles = ceil_div(rows,8), planes = ceil_div(count,cap);
    const unsigned S = shared_gate_splits(count,rows,cols,router.raw != nullptr,work,split);
    auto* ws = static_cast<float*>(work.data);
    // Keep the original split plan. Both groups share one counter and
    // concatenate their partials within each split (count <= 2*cap).
    const bool fuse = count > 16 && count <= 32 && cols == 2560;
    const dim3 grid(tiles,S,fuse ? 1 : planes);
    auto* part = S > 1 ? ws : nullptr;
    auto* cnt = S > 1 ? split.counters : nullptr;
    if (cap == 8)
        shared_gate_up_swiglu_tc_kernel<8><<<grid,128,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale,rows,cols,count,part,cnt);
    else if (fuse) {
        // Both groups share one copy of each weight. Bias eviction most
        // strongly when the two one-use matrices fill the device L2.
        static thread_local int cached_device = -1, l2_bytes = 0;
        int device;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        if (device != cached_device) {
            int bytes;
            if (cudaDeviceGetAttribute(&bytes,cudaDevAttrL2CacheSize,device) != cudaSuccess) return false;
            l2_bytes = bytes;
            cached_device = device;
        }
        const float fraction = l2_bytes > 0 ? std::min(1.f,4.f*rows*cols/l2_bytes) : 1.f;
        shared_gate_up_swiglu_tc_kernel<32><<<grid,256,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale,rows,cols,count,part,cnt,fraction);
    } else
        shared_gate_up_swiglu_tc_kernel<16><<<grid,128,0,st>>>(
            gate.raw,up.raw,router.raw,x,out,scale,rows,cols,count,part,cnt);
    return cudaGetLastError() == cudaSuccess;
}

// Full K=2560 prefill tiles. GDN shares one conversion of X across all three
// 16-row groups. The shared expert amortizes both weight streams over 128
// tokens. Two warps per row group each own half the tokens.
// Paired GDN uses one warp per 16 rows of A or B. All six warps
// consume the same 32 converted tokens, preserving a full token grid.
template<unsigned Rows,unsigned Tokens,bool Paired = false,unsigned Stages = 3>
__global__ __launch_bounds__(Rows*4,2) void exact_prefill_full_kernel(
        const uint8_t* gate,const uint8_t* up,const uint8_t* router,const float* x,
        float* out,float* scale) {
    constexpr bool fused = Rows == 64;
    static_assert((fused && Tokens == 128) || (Rows == 48 && Tokens == 32));
    static_assert((!Paired || !fused) && (Stages == 2 || Stages == 3));
    constexpr unsigned cols = 2560, stride = fused ? 640 : Rows;
    constexpr unsigned projections = fused ? 2 : 1, chunks = fused ? 4 : 2;
    constexpr unsigned threads_x = Tokens*8/chunks;
    struct Pipe {
        uint32_t w[Stages][Paired ? 2 : projections][Rows][16];
        uint32_t x[2][Tokens][16];
    };
    __shared__ alignas(16) union {
        Pipe pipe;
        float y[Rows/8][Paired ? Tokens : Tokens/2][20];
    } sm;
    static_assert(sizeof(sm) <= 48*1024);
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned m = blockIdx.x*Rows, n = blockIdx.y*Tokens;
    constexpr unsigned width = Paired ? Tokens : Tokens/2;
    const unsigned wm = (Paired ? warp%3 : warp/2)*16, wn = Paired ? 0 : (warp%2)*width;
    const unsigned wr = tid/4, wc = tid%4;
    const unsigned dst = 4*exact_chunk_swz(wr,wc);
    auto stage = [&](unsigned slot,unsigned step) {
        const unsigned off = 2*((m+wr)*cols+8*wc+32*step);
        exact_copy16(&sm.pipe.w[slot][0][wr][dst],gate+off);
        if constexpr (fused || Paired) exact_copy16(&sm.pipe.w[slot][1][wr][dst],up+off);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const unsigned j = tid%8;
    float4 input[chunks];
    float sum[chunks]{};
    const bool route = fused && blockIdx.x == 0 && router;
    auto load = [&](unsigned step) {
        if (tid < threads_x) {
#pragma unroll
            for (unsigned i = 0; i < chunks; ++i) {
                const unsigned tok = n+tid/8+i*(threads_x/8);
                input[i] = *reinterpret_cast<const float4*>(x+tok*cols+step*32+4*j);
            }
        }
    };
    auto pack = [&](unsigned step) {
        if (tid < threads_x) {
#pragma unroll
            for (unsigned i = 0; i < chunks; ++i) {
                const unsigned r = tid/8+i*(threads_x/8);
                const unsigned c = 4*exact_chunk_swz(r,j/2)+2*(j%2);
                const auto v = input[i];
                *reinterpret_cast<uint2*>(&sm.pipe.x[step%2][r][c]) =
                    make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w}));
            }
            if (route) {
                const uint2 bits = *reinterpret_cast<const uint2*>(router+2*(step*32+4*j));
                const auto w = exact_unpack(bits.x,bits.y);
#pragma unroll
                for (unsigned i = 0; i < chunks; ++i) sum[i] = exact_fma4(sum[i],w,input[i]);
            }
        }
    };
    auto fragment = [&](const uint32_t (*data)[16],unsigned row,unsigned half,bool activation) {
        // Swap the middle two address octets for B so each K16 pair
        // lands in consecutive registers. A retains native LDSM order.
        const unsigned l = activation ? (lane&7)+((lane&8)<<1)+((lane&16)>>1) : lane;
        const unsigned r = row+l%16, c = 4*exact_chunk_swz(r,2*half+l/16);
        uint4 u;
        exact_ldmatrix_x4(u.x,u.y,u.z,u.w,&data[r][c]);
        return u;
    };

    float acc[projections][width/8][4]{};
    stage(0,0);
    load(0);
    if constexpr (Stages == 3) stage(1,1);
    pack(0);
    asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
    __syncthreads();
    constexpr unsigned steps = cols/32;
    unsigned cur = 0;
#pragma unroll 2
    for (unsigned step = 0; step < steps; ++step) {
        if (step+Stages-1 < steps) stage(cur ? cur-1 : Stages-1,step+Stages-1);
        if (step+1 < steps) load(step+1);
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            uint4 a[projections];
#pragma unroll
            for (unsigned p = 0; p < projections; ++p)
                a[p] = fragment(sm.pipe.w[cur][Paired ? warp/3 : p],wm,half,false);
#pragma unroll
            for (unsigned i = 0; i < width/16; ++i) {
                const auto b = fragment(sm.pipe.x[step%2],wn+16*i,half,true);
#pragma unroll
                for (unsigned p = 0; p < projections; ++p) {
                    auto& d = acc[p][2*i];
                    auto& e = acc[p][2*i+1];
                    const auto u = a[p];
                    mma_m16n8k16_f32_bf16(d[0],d[1],d[2],d[3],u.x,u.y,u.z,u.w,b.x,b.y);
                    mma_m16n8k16_f32_bf16(e[0],e[1],e[2],e[3],u.x,u.y,u.z,u.w,b.z,b.w);
                }
            }
        }
        if (step+1 < steps) {
            pack(step+1);
            if (step+Stages-1 < steps) asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        cur = cur == Stages-1 ? 0 : cur+1;
    }
    if (route) {
#pragma unroll
        for (unsigned i = 0; i < chunks; ++i) {
#pragma unroll
            for (int off = 4; off; off >>= 1) sum[i] += __shfl_down_sync(0xffffffffu,sum[i],off,8);
            if (!j) scale[n+tid/8+i*(threads_x/8)] = sum[i];
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < width/8; ++i) {
#pragma unroll
        for (unsigned z = 0; z < 4; ++z) {
            float v = acc[0][i][z];
            if constexpr (fused) v = v*sigmoid(v)*acc[1][i][z];
            sm.y[warp][8*i+2*(lane%4)+z%2][lane/4+8*(z/2)] = v;
        }
    }
    __syncwarp();
    float* dst_y = Paired && warp >= 3 ? scale : out;
#pragma unroll
    for (unsigned i = 0; i < width/8; ++i) {
        const unsigned tok = wn+8*i+lane/4, row = wm+4*(lane%4);
        *reinterpret_cast<float4*>(dst_y+(n+tok)*stride+m+row) =
            *reinterpret_cast<const float4*>(&sm.y[warp][8*i+lane/4][4*(lane%4)]);
    }
}

// Layouts and algorithms are immutable after Live::bind. A shape owns a
// descriptor for each decode size and each multiple of eight thereafter.
// Odd prefills use an aligned prefix and an 8..15 row tail, without padding.
struct LtProjections {
    size_t pack_offset() const { return (budget+255)&~size_t(255); }
    bool run_ab(cudaStream_t,unsigned,const Tensor&,const Tensor&,const float*,float*,float*,void*,const void*) const;
    struct Plan {
        cublasLtMatrixLayout_t input{}, output{};
        cublasLtMatmulAlgo_t algo{};
        ~Plan() {
            if (output) cublasLtMatrixLayoutDestroy(output);
            if (input) cublasLtMatrixLayoutDestroy(input);
        }
    };
    struct Shape {
        cublasLtMatrixLayout_t weight{};
        std::map<unsigned,Plan> plans;
        ~Shape() { if (weight) cublasLtMatrixLayoutDestroy(weight); }
    };
    using Key = std::tuple<unsigned,unsigned,bool>;
    std::map<Key,Shape> shapes;
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatmulPreference_t pref{};
    size_t budget{};
    bool hc_up_lt{};

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    Shape hc_i8;
    cublasLtMatmulDesc_t op_i8{};

    cublasStatus_t down_i8(const Plan& plan,const Tensor& w,Scratch& s,unsigned n,cudaStream_t stream) const {
        const int alpha=1, beta=0;
        const void* x=s.normalized+uint64_t(n)*H4/2;
        // Keep the first n floats free for router sums. All plans have n%4==0.
        static_assert(hc_rank+1<=hidden);
        auto* raw=s.low+n;
        return cublasLtMatmul(handle,op_i8,&alpha,w.raw,hc_i8.weight,x,plan.input,&beta,
                              raw,plan.output,raw,plan.output,&plan.algo,s.work.data,budget,stream);
    }
    void add_i8(const Tensor& w,Scratch& s,cudaStream_t stream) {
        if (op_i8 || s.capacity<64 || !w.raw || w.rows!=hc_rank || w.cols!=H4) return;
        check(cublasLtMatmulDescCreate(&op_i8,CUBLAS_COMPUTE_32I,CUDA_R_32I));
        const cublasOperation_t t=CUBLAS_OP_T, normal=CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(op_i8,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        check(cublasLtMatmulDescSetAttribute(op_i8,CUBLASLT_MATMUL_DESC_TRANSB,&normal,sizeof(normal)));
        check(cublasLtMatrixLayoutCreate(&hc_i8.weight,CUDA_R_8I,H4,hc_rank,H4));
        Timer::check_event(cudaMemsetAsync(s.normalized,0,3ull*s.capacity*H4,stream));
        // Only publish plans exercised on the actual scratch addresses before seal.
        for (unsigned n=64; n<=s.capacity; n+=4) {
            auto& plan=hc_i8.plans[n];
            check(cublasLtMatrixLayoutCreate(&plan.input,CUDA_R_8I,H4,n,H4));
            check(cublasLtMatrixLayoutCreate(&plan.output,CUDA_R_32I,hc_rank,n,hc_rank));
            cublasLtMatmulHeuristicResult_t candidates[8]{};
            int count=0;
            auto status=cublasLtMatmulAlgoGetHeuristic(handle,op_i8,hc_i8.weight,plan.input,
                plan.output,plan.output,pref,8,candidates,&count);
            if (status!=CUBLAS_STATUS_NOT_SUPPORTED) check(status);
            bool ready=false;
            for (int i=0; i<count; ++i) {
                const auto& h=candidates[i];
                if (h.state!=CUBLAS_STATUS_SUCCESS || h.workspaceSize>budget) continue;
                plan.algo=h.algo;
                status=down_i8(plan,w,s,n,stream);
                if (status==CUBLAS_STATUS_NOT_SUPPORTED) continue;
                check(status);
                ready=true;
                break;
            }
            if (!ready) hc_i8.plans.erase(n);
        }
    }
#endif
    ~LtProjections() {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (op_i8) cublasLtMatmulDescDestroy(op_i8);
#endif
        shapes.clear();
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
    static void check(cublasStatus_t status) {
        if (status != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLASLt initialization failed: "+std::to_string(int(status)));
    }
    static bool eligible(const Tensor& w) {
        return w.raw && packed_bf16(w) && w.rows >= (lt_fast_enabled() ? 32u : 64u) && !(w.rows&7) && w.cols && !(w.cols&7);
    }
    static bool adjacent(const Layer& l) {
        return l.shared_up.raw == l.shared_gate.raw+2ull*l.shared_gate.rows*l.shared_gate.cols;
    }
    void init(Scratch& s,cudaStream_t stream) {
        if (s.capacity < 8) return;
        check(cublasLtCreate(&handle));
        check(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        // Row-major X W^T is column-major W X^T with transposed stored W.
        const cublasOperation_t trans = CUBLAS_OP_T;
        check(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(cublasLtMatmulPreferenceCreate(&pref));
        budget = std::min<size_t>(s.lt_lane_bytes,s.work.bytes/2);
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &budget,sizeof(budget)));
        const uint32_t alignment = 16;
        for (auto attr : {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                          CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES})
            check(cublasLtMatmulPreferenceSetAttribute(pref,attr,&alignment,sizeof(alignment)));
        if (cudaMemsetAsync(s.work.data,0,s.work.bytes,stream) != cudaSuccess)
            throw std::runtime_error("BF16 warmup scratch");
    }
    static bool hc_eligible(const Mixer& m) {
        const unsigned rank = m.down.rows;
        return eligible(m.down) && eligible(m.up) && rank <= hc_rank && !(rank%32) &&
               m.down.cols == H4 && m.up.rows == H4 && m.up.cols == rank;
    }
    // BF16 normalized occupies the first half of its FP32 allocation.
    // The second half fits packed low. The up result owns the separate mix
    // plane. Use routed work for Lt since lt_space can overlap mix or low.
    static uint2* hc_packed_low(const Scratch& s) {
        static_assert(H4%8 == 0);
        return reinterpret_cast<uint2*>(s.normalized)+uint64_t(s.capacity)*(H4/4);
    }
    struct Timer {
        cudaEvent_t begin{}, end{};
        ~Timer() {
            if (end) cudaEventDestroy(end);
            if (begin) cudaEventDestroy(begin);
        }
        static void check_event(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error("BF16 cuBLASLt timing failed");
        }
    };
    bool has(const Tensor& w,bool bf16 = false,unsigned copies = 1) const {
        return eligible(w) && shapes.contains({w.rows*copies,w.cols,bf16});
    }
    void add(const Tensor& w,Scratch& s,cudaStream_t stream,bool bf16 = false,unsigned copies = 1,
             bool hc = false) {
        if (!handle || !eligible(w)) return;
        const unsigned n = w.rows*copies, k = w.cols;
        const unsigned last = s.capacity <= 32 ? s.capacity : s.capacity/8*8;
        // Every registered plan must fit a real eager launch, including D.
        if (!hc && last*(2ull*k+(bf16 ? 2ull : 4ull)*n) > s.work.bytes) return;
        auto [it,inserted] = shapes.try_emplace(Key{n,k,bf16});
        if (!inserted) return;
        auto& shape = it->second;
        check(cublasLtMatrixLayoutCreate(&shape.weight,CUDA_R_16BF,k,n,k));
        // HC uses its live buffers. The Lt lanes may alias low or mix.
        auto* scratch = static_cast<uint8_t*>(s.work.data);
        void* x = hc ? (bf16 ? static_cast<void*>(hc_packed_low(s)) : s.normalized) : s.work.data;
        void* workspace = hc ? s.work.data : s.lt_space;
        if (hc) Timer::check_event(cudaMemsetAsync(x,0,2ull*last*k,stream));
        Timer timer;
        Timer::check_event(cudaEventCreate(&timer.begin));
        Timer::check_event(cudaEventCreate(&timer.end));
        auto prepare = [&](unsigned m,const Plan* anchor) -> const Plan* {
            auto& p = shape.plans[m];
            check(cublasLtMatrixLayoutCreate(&p.input,CUDA_R_16BF,k,m,k));
            check(cublasLtMatrixLayoutCreate(&p.output,bf16 ? CUDA_R_16BF : CUDA_R_32F,n,m,n));
            void* y = hc ? static_cast<void*>(bf16 ? s.mix : s.low) : scratch+2ull*m*k;
            auto warm = [&] {
                auto status = launch(shape,p,w.raw,x,y,workspace,stream);
                if (status == CUBLAS_STATUS_NOT_SUPPORTED) return false;
                check(status);
                return true;
            };
            if (anchor) {
                cublasLtMatmulHeuristicResult_t h{};
                p.algo = anchor->algo;
                if (cublasLtMatmulAlgoCheck(handle,op,shape.weight,p.input,p.output,p.output,&p.algo,&h)
                        == CUBLAS_STATUS_SUCCESS && h.state == CUBLAS_STATUS_SUCCESS &&
                    h.workspaceSize <= budget && warm()) return &p;
            }
            cublasLtMatmulHeuristicResult_t candidates[32]{};
            int count = 0;
            check(cublasLtMatmulAlgoGetHeuristic(handle,op,shape.weight,p.input,p.output,p.output,
                                                 pref,lt_fast_enabled() ? 32 : 16,candidates,&count));
            int best = -1;
            float fastest = 0.f;
            for (int i = 0; i < count; ++i) {
                const auto& h = candidates[i];
                if (h.state != CUBLAS_STATUS_SUCCESS || h.workspaceSize > budget) continue;
                p.algo = h.algo;
                if (!warm()) continue;
                if (anchor || count == 1) return &p; // first usable fallback
                Timer::check_event(cudaEventRecord(timer.begin,stream));
                const unsigned repeats = hc && bf16 ? 5 : 2;
                for (unsigned j = 0; j < repeats; ++j)
                    check(launch(shape,p,w.raw,x,y,workspace,stream));
                Timer::check_event(cudaEventRecord(timer.end,stream));
                Timer::check_event(cudaEventSynchronize(timer.end));
                float ms;
                Timer::check_event(cudaEventElapsedTime(&ms,timer.begin,timer.end));
                if (best < 0 || ms < fastest) {
                    fastest = ms;
                    best = i;
                }
            }
            if (best < 0) throw std::runtime_error("no cuBLASLt BF16 algorithm for projection");
            p.algo = candidates[best].algo;
            return &p;
        };

        // Include a high, odd multiple of eight for partially filled tiles.
        std::map<unsigned,const Plan*> anchors;
        const unsigned tail = last > 32 ? ((last-last/16-8)/16)*16+8 : last;
        for (unsigned m : {16u,32u,256u,1024u,2048u,4096u,tail,last})
            if (m <= last && !anchors.contains(m)) anchors[m] = prepare(m,nullptr);
        for (unsigned m = 8; m <= last; m += m < 32 ? 1 : 8) {
            auto nearest = anchors.lower_bound(m); // last is always present
            if (nearest->first == m) continue;
            if (nearest != anchors.begin() && m-std::prev(nearest)->first < nearest->first-m) --nearest;
            prepare(m,nearest->second);
        }
    }
    cublasStatus_t launch(const Shape& shape,const Plan& p,const void* w,const void* x,void* y,
                          void* workspace,cudaStream_t stream) const {
        const float alpha = 1.f, beta = 0.f;
        return cublasLtMatmul(handle,op,&alpha,w,shape.weight,x,p.input,&beta,y,p.output,y,p.output,
                              &p.algo,workspace,budget,stream);
    }
    bool run(cudaStream_t stream,unsigned m,const Tensor& w,const void* x,void* y,void* workspace,
             bool bf16 = false,unsigned copies = 1) const {
        const unsigned n = w.rows*copies;
        auto it = shapes.find(Key{n,w.cols,bf16});
        if (it == shapes.end()) return false;
        const auto& shape = it->second;
        const unsigned tail = m > 32 && m%8 ? 8+m%8 : 0;
        auto part = [&](unsigned start,unsigned rows) {
            const auto plan = shape.plans.find(rows);
            return plan != shape.plans.end() &&
                launch(shape,plan->second,w.raw,static_cast<const uint8_t*>(x)+2ull*start*w.cols,
                       static_cast<uint8_t*>(y)+(bf16 ? 2ull : 4ull)*start*n,workspace,stream) == CUBLAS_STATUS_SUCCESS;
        };
        return part(0,m-tail) && (!tail || part(m-tail,tail));
    }
};

__device__ __forceinline__ uint2 lt_pack4(float4 v) {
    const __nv_bfloat162_raw a = __floats2bfloat162_rn(v.x,v.y);
    const __nv_bfloat162_raw b = __floats2bfloat162_rn(v.z,v.w);
    return {unsigned(a.x)|(unsigned(a.y)<<16),unsigned(b.x)|(unsigned(b.y)<<16)};
}

__global__ void lt_pack_kernel(const float4* x,uint2* out,unsigned vectors) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < vectors) out[i] = lt_pack4(x[i]);
}

#if HDLAB_FAST_FMAD
__global__ void lt_pack8_kernel(const float4* x,uint4* out,unsigned vectors) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= vectors) return;
    const uint2 a = lt_pack4(x[2*i]), b = lt_pack4(x[2*i+1]);
    __stcs(out+i,make_uint4(a.x,a.y,b.x,b.y));
}
#endif

// All Lt inputs have a multiple of eight columns and 16-byte alignment.
void lt_pack(cudaStream_t st,const float* x,void* out,unsigned elements) {
    auto* src = reinterpret_cast<const float4*>(x);
#if HDLAB_FAST_FMAD
    if (lt_fast_enabled()) {
        lt_pack8_kernel<<<ceil_div(elements/8,256u),256,0,st>>>(src,static_cast<uint4*>(out),elements/8);
        return;
    }
#endif
    lt_pack_kernel<<<ceil_div(elements/4,256u),256,0,st>>>(src,static_cast<uint2*>(out),elements/4);
}

bool LtProjections::run_ab(cudaStream_t st,unsigned n,const Tensor& a,const Tensor& b,
                           const float* x,float* ya,float* yb,void* work,const void* packed) const {
    if (!packed) {
        auto* dst = static_cast<uint8_t*>(work)+pack_offset();
        lt_pack(st,x,dst,n*a.cols);
        if (cudaGetLastError() != cudaSuccess) return false;
        packed = dst;
    }
    return run(st,n,a,packed,ya,work) &&
           run(st,n,b,packed,yb,work);
}

// One warp per token packs X once for both streams and computes the shared
// expert's scalar gate with the original FP32 activations.
__global__ void exact_pack_mlp_kernel(const float4* x,const uint2* router,uint2* out,float* scale,
                                   unsigned rows,unsigned width) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    if (row >= rows) return;
    float sum = 0.f;
    for (unsigned j = lane; j < width; j += 32) {
        const unsigned i = row*width+j;
        const float4 v = x[i];
        const uint2 w = router[j];
        out[i] = lt_pack4(v);
        sum = exact_fma4(sum,exact_unpack(w.x,w.y),v);
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu,sum,off);
    if (!lane) scale[row] = sum;
}

__global__ void lt_swiglu_kernel(const uint4* gu,uint4* out,unsigned width,unsigned rows,bool joined) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= rows*width) return;
    const unsigned j = joined ? i+i/width*width : i;
    const uint4 g = gu[j], u = gu[j+(joined ? width : rows*width)];
    auto swiglu = [](float4 a,float4 b) {
        auto activate = [](float gate,float up) { return gate*up/(1.f+__expf(-gate)); };
        return lt_pack4({activate(a.x,b.x),activate(a.y,b.y),activate(a.z,b.z),activate(a.w,b.w)});
    };
    const uint2 lo = swiglu(exact_unpack(g.x,g.y),exact_unpack(u.x,u.y));
    const uint2 hi = swiglu(exact_unpack(g.z,g.w),exact_unpack(u.z,u.w));
    out[i] = {lo.x,lo.y,hi.x,hi.y};
}

// Four warps, each owning 64 weight rows and 32 or 64 activation
// columns (two independent 32-column planes for the precise router).
// Gate and up occupy matching halves of the weight tile.
template<unsigned K,bool Router = false,bool Direct = false,unsigned Stages = 3>
__global__ __launch_bounds__(128,2) void exact_prefill_tile_kernel(
        const __grid_constant__ Exact op,unsigned count,const uint8_t* up = nullptr) {
    static_assert(Stages == 2 || Stages == 3);
    static_assert(K == 640 || K == 2560 || (Direct && !K));
    static_assert(!Direct || (!Router && (K == 2560 || !K)));
    constexpr bool fused = !Router && !Direct && K == 2560;
    constexpr unsigned tokens = Router || (Direct && K) ? 64 : 128;
    constexpr unsigned limbs = Router ? 2 : 1, groups = tokens/32;
    // Keep the trip count opaque to ptxas. With a constant limit it can
    // expand all 80 steps even with the CUDA loop unroll pragma.
    const unsigned steps = op.w.cols/32, cols = K ? K : op.w.cols;
    constexpr unsigned vectors = tokens/16;
    struct Pipe {
        uint32_t a[Stages][128][16];
        uint32_t b[Direct ? 2 : Stages][limbs][tokens][16];
    };
    __shared__ alignas(16) union {
        Pipe pipe;
        float y[4][16*40];
    } sm;
    static_assert(sizeof(sm) <= 48*1024);
    const unsigned tid = threadIdx.x, lane = tid%32, warp = tid/32;
    const auto tile = prefill_layout::grouped_tile(blockIdx.x,blockIdx.y,gridDim.x,gridDim.y);
    const unsigned m = tile.col*(fused ? 64 : 128), n = tile.row*tokens;
    const unsigned wm = warp/2*(fused ? 32 : 64), wn = warp%2*(tokens/2);
    const unsigned r = tid/4, c = tid%4, dst = 4*exact_chunk_swz(r,c);
    auto stage = [&](unsigned slot,unsigned step) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const auto* w = fused && i >= 2 ? up : op.w.raw;
            const unsigned row = m+r+32*(fused ? i%2 : i);
            exact_copy16(&sm.pipe.a[slot][r+32*i][dst],w+2*(uint64_t(row)*cols+32*step+8*c));
        }
        if constexpr (!Direct) {
#pragma unroll
            for (unsigned l = 0; l < limbs; ++l) {
#pragma unroll
                for (unsigned i = 0; i < groups; ++i) {
                    const auto* x = reinterpret_cast<const uint16_t*>(op.x);
                    exact_copy16(&sm.pipe.b[slot][l][r+32*i][dst],
                                 x+((l*count+n+r+32*i)*K+32*step+8*c));
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    // Convert a vector at a time before loading the second set of
    // fragments. Keeping eight float4s live across both sets spills.
    auto pack = [&](unsigned step) {
#pragma unroll
        for (unsigned i = 0; i < vectors; ++i) {
            const unsigned row = tid/8+16*i, j = 4*exact_chunk_swz(row,(tid%8)/2)+2*(tid%2);
            const auto v = *reinterpret_cast<const float4*>(op.x+uint64_t(n+row)*cols+32*step+4*(tid%8));
            *reinterpret_cast<uint2*>(&sm.pipe.b[step%2][0][row][j]) =
                make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w}));
        }
    };
    uint4 a[2][4], b[2][limbs][groups];
    float acc[limbs][4][2*groups][4]{};
    const unsigned aw = Direct ? 0u : exact_matrix_offset(wm+lane%16,lane/16);
    const unsigned bx = Direct ? 0u : exact_matrix_offset(wn+lane%8+8*(lane/16),(lane/8)%2);
    auto fragments = [&](unsigned h,unsigned slot,unsigned xs) {
        if constexpr (Direct) {
            const unsigned ar = wm+lane%16, ac = 4*exact_chunk_swz(ar,h*2+lane/16);
            const unsigned br = wn+lane%8+8*(lane/16), bc = 4*exact_chunk_swz(br,h*2+(lane/8)%2);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                auto& v = a[h][i];
                const unsigned row = ar+(fused ? 16*(i%2)+64*(i/2) : i*16);
                exact_ldmatrix_x4(v.x,v.y,v.z,v.w,&sm.pipe.a[slot][row][ac]);
            }
#pragma unroll
            for (unsigned l = 0; l < limbs; ++l) {
#pragma unroll
                for (unsigned j = 0; j < groups; ++j) {
                    auto& v = b[h][l][j];
                    exact_ldmatrix_x4(v.x,v.y,v.z,v.w,&sm.pipe.b[xs][l][br+16*j][bc]);
                }
            }
        } else {
            const unsigned ac = aw^(8*h), bc = bx^(8*h);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                auto& v = a[h][i];
                const unsigned row = fused ? 16*(i%2)+64*(i/2) : i*16;
                exact_ldmatrix_x4(v.x,v.y,v.z,v.w,reinterpret_cast<const uint32_t*>(&sm.pipe.a[slot])+ac+16*row);
            }
#pragma unroll
            for (unsigned l = 0; l < limbs; ++l) {
#pragma unroll
                for (unsigned j = 0; j < groups; ++j) {
                    auto& v = b[h][l][j];
                    exact_ldmatrix_x4(v.x,v.y,v.z,v.w,reinterpret_cast<const uint32_t*>(&sm.pipe.b[xs][l])+bc+256*j);
                }
            }
        }
    };
    auto compute = [&](unsigned h) {
#pragma unroll
        for (unsigned l = 0; l < limbs; ++l) {
#pragma unroll
            for (unsigned j = 0; j < groups; ++j) {
                const auto v = b[h][l][j];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const auto u = a[h][i];
                    auto& d = acc[l][i][2*j];
                    auto& e = acc[l][i][2*j+1];
                    mma_m16n8k16_f32_bf16(d[0],d[1],d[2],d[3],u.x,u.y,u.z,u.w,v.x,v.y);
                    mma_m16n8k16_f32_bf16(e[0],e[1],e[2],e[3],u.x,u.y,u.z,u.w,v.z,v.w);
                }
            }
        }
    };
#pragma unroll
    for (unsigned i = 0; i < Stages-1; ++i) if (i < steps) stage(i,i); else asm volatile("cp.async.commit_group;" ::: "memory");
    if constexpr (Direct) pack(0);
    asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
    __syncthreads();
    fragments(0,0,0);
    unsigned cur = 0;
#pragma unroll 1
    for (unsigned step = 0; step < steps; ++step) {
        if (step+Stages-1 < steps) stage(cur ? cur-1 : Stages-1,step+Stages-1);
        else if constexpr (!Direct) asm volatile("cp.async.commit_group;" ::: "memory");
        if constexpr (Direct) if (step+1 < steps) pack(step+1);
        fragments(1,cur,Direct ? step%2 : cur);
        compute(0);
        cur = cur+1 == Stages ? 0 : cur+1;
        if (step+1 < steps) {
            if (Direct && step+Stages-1 >= steps)
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            else
                asm volatile("cp.async.wait_group %0;" :: "n"(Stages-2) : "memory");
            __syncthreads();
            fragments(0,cur,Direct ? (step+1)%2 : cur);
        }
        compute(1);
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < (fused ? 2u : 4u); ++i) {
#pragma unroll
        for (unsigned j = 0; j < groups/2; ++j) {
#pragma unroll
            for (unsigned p = 0; p < 4; ++p) {
                const unsigned pair = prefill_layout::pair_offset(8*p+2*(lane%4));
#pragma unroll
                for (unsigned z = 0; z < 4; ++z) {
                    float v = acc[0][i][4*j+p][z];
                    if constexpr (Router) v += acc[1][i][4*j+p][z];
                    if constexpr (fused) v = v*sigmoid(v)*acc[0][i+2][4*j+p][z];
                    sm.y[warp][pair+lane/4+8*(z/2)+16*(z%2)] = v;
                }
            }
            __syncwarp();
#pragma unroll
            for (unsigned t = 0; t < 32; t += 8) {
                const unsigned tok = t+lane/4, off = prefill_layout::pair_offset(tok)+4*(lane%4);
                const unsigned row = m+wm+16*i+4*(lane%4);
                const auto idx = uint64_t(n+wn+32*j+tok)*op.w.rows+row;
                const auto v = *reinterpret_cast<const float4*>(&sm.y[warp][off]);
                if constexpr (fused)
                    reinterpret_cast<uint2*>(op.y)[idx/4] =
                        make_uint2(exact_pair({v.x,v.y}),exact_pair({v.z,v.w}));
                else __stcs(reinterpret_cast<float4*>(op.y+idx),v);
            }
            __syncwarp();
        }
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
static bool decode_bf16_fuse() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_DECODE_BF16_FUSE");
        return !value || std::strcmp(value,"0") != 0;
    }();
    return enabled;
}

// One extra row computes the scalar shared-expert gate. Use FP32 FMA on
// unpacked BF16 pairs to preserve the original FP32 decode input.
template<unsigned N>
__global__ __launch_bounds__(128,8) void decode_gate_router(
        const uint4* gate,const uint4* up,const uint4* router,const uint4* scalar,
        const float* x,float* out,float* scores,float* scale,unsigned n) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const bool shared = row < shared_width;
    const bool single = row == shared_width+experts;
    const auto* w = single ? scalar : shared ? gate+row*(hidden/8) :
                                           router+(row-shared_width)*(hidden/8);
    float g[N]{}, u[N]{};
    for (unsigned k = tid; k < hidden/8; k += 128) {
        const uint4 a = __ldcs(w+k), b = shared ? __ldcs(up+row*(hidden/8)+k) : uint4{};
#pragma unroll
        for (unsigned t = 0; t < N; ++t) {
            if (t >= n) continue;
            const auto* v = reinterpret_cast<const float4*>(x+t*hidden)+2*k;
            g[t] = exact_fma4(exact_fma4(g[t],exact_unpack(a.x,a.y),v[0]),exact_unpack(a.z,a.w),v[1]);
            if (shared)
                u[t] = exact_fma4(exact_fma4(u[t],exact_unpack(b.x,b.y),v[0]),exact_unpack(b.z,b.w),v[1]);
        }
    }
    __shared__ float2 partial[N][4];
#pragma unroll
    for (unsigned t = 0; t < N; ++t) {
        const float2 v{warp_reduce(g[t]),warp_reduce(u[t])};
        if (!(tid%32)) partial[t][tid/32] = v;
    }
    __syncthreads();
    const unsigned t = tid/32;
    if (t < n) {
        const float2 v = partial[t][tid%4];
        const float a = warp_reduce<false,4>(v.x), b = warp_reduce<false,4>(v.y);
        if (!(tid%32)) {
            if (shared) out[t*shared_width+row] = a*sigmoid(a)*b;
            else if (single) scale[t] = a;
            else scores[t*experts+row-shared_width] = a;
        }
    }
}

__device__ __forceinline__ void shared_down_row(const uint4* weights,const float* x,float* out,unsigned row) {
    float sum[1]{};
    exact_bf16_dot<1,1>(sum,weights+row*(shared_width/8),x,shared_width,1);
    exact_store<1,1>(sum,out,hidden,row,1,1.f);
}

template<unsigned N>
__global__ __launch_bounds__(128,8) void decode_shared_down(
        const uint4* weights,const float* x,float* out,unsigned n) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32;
    if (row >= hidden) return;
    float sum[N]{};
    exact_bf16_dot<N,1>(sum,weights+row*(shared_width/8),x,shared_width,n);
    exact_store<N,1>(sum,out,hidden,row,n,1.f);
}

template<class Launch>
bool tiny_dispatch(unsigned n,Launch launch) {
    if (n == 1) launch.template operator()<1>();
    else launch.template operator()<4>();
    return cudaGetLastError() == cudaSuccess;
}

bool tiny_gate_router(cudaStream_t st,unsigned n,const Layer& l,const float* x,
                      float* gate,float* scores,float* scale) {
    auto vec = [](Tensor w) { return reinterpret_cast<const uint4*>(w.raw); };
    return tiny_dispatch(n,[&]<unsigned N>() {
        decode_gate_router<N><<<shared_width+experts+1,128,0,st>>>(vec(l.shared_gate),vec(l.shared_up),
            vec(l.router),vec(l.shared_router),x,gate,scores,scale,n);
    });
}

bool tiny_shared_down(cudaStream_t st,unsigned n,Tensor w,const float* x,float* dst) {
    return tiny_dispatch(n,[&]<unsigned N>() {
        decode_shared_down<N><<<ceil_div(hidden,4u),128,0,st>>>(reinterpret_cast<const uint4*>(w.raw),x,dst,n);
    });
}
#endif
