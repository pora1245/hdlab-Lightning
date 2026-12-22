#pragma once
// Included in qwen38::routed. Stacks are contiguous [expert,output,input].
// Each gate row is paired with the up row expert_width rows later.
__device__ __forceinline__ float bf16_dot8(uint4 w,const float* x,float acc) {
    const float4 a = reinterpret_cast<const float4*>(x)[0];
    const float4 b = reinterpret_cast<const float4*>(x)[1];
    auto pair = [](unsigned p,float x0,float x1,float s) {
        return fmaf(__uint_as_float(p&0xffff0000u),x1,fmaf(__uint_as_float(p<<16),x0,s));
    };
    acc = pair(w.x,a.x,a.y,acc);
    acc = pair(w.y,a.z,a.w,acc);
    acc = pair(w.z,b.x,b.y,acc);
    return pair(w.w,b.z,b.w,acc);
}

template<bool Gate>
__global__ void bf16_decode(const uint16_t* stack,const float* x,const Route* routes,float* out) {
    constexpr unsigned K = Gate ? hidden : expert_width, N = Gate ? expert_width : hidden;
    const unsigned slot = blockIdx.y, lane = threadIdx.x%32, j = blockIdx.x*4+threadIdx.x/32;
    if (routes[slot].expert >= experts) return; // Inactive CUDA graph row.
    const auto* w = stack+(size_t(routes[slot].expert)*(Gate ? 2*N : N)+j)*K;
    x += (Gate ? slot/top_k : slot)*K;
    float a=0,b=0;
#pragma unroll
    for (unsigned k=lane*8;k<K;k+=256) {
        a = bf16_dot8(*reinterpret_cast<const uint4*>(w+k),x+k,a);
        if constexpr (Gate) b = bf16_dot8(*reinterpret_cast<const uint4*>(w+N*K+k),x+k,b);
    }
    a = warp_reduce(a);
    if constexpr (Gate) {
        b = warp_reduce(b);
        a = a/(1.f+expf(-a))*b;
    }
    if (!lane) out[slot*N+j] = a;
}

__device__ __forceinline__ unsigned pack_pair(const float* x) {
    float2 p = *reinterpret_cast<const float2*>(x);
    __nv_bfloat162_raw bits = __floats2bfloat162_rn(p.x,p.y);
    return bits.x | (unsigned(bits.y)<<16);
}

// Each warp computes 16 tokens by 8 outputs. All lanes participate in MMA,
// duplicating the first token for inactive rows of the final tile.
template<bool Gate>
__global__ void bf16_prefill(const uint16_t* stack,const float* x,Queue* queue,unsigned slots,float* out) {
    if (blockIdx.y >= queue->size) return;
    const Task task = queue->tasks(slots)[blockIdx.y];
    constexpr unsigned K = Gate ? hidden : expert_width, N = Gate ? expert_width : hidden;
    const unsigned lane = threadIdx.x%32, group = lane/4, pair = 2*(lane%4);
    const unsigned col = blockIdx.x*32+8*(threadIdx.x/32);
    const auto* ids = queue->indices()+task.first;
    const unsigned r0 = ids[group<task.count ? group : 0];
    const unsigned r1 = ids[group+8<task.count ? group+8 : 0];
    const float* x0 = x+(Gate ? r0/top_k : r0)*K+pair;
    const float* x1 = x+(Gate ? r1/top_k : r1)*K+pair;
    const auto* w = stack+(size_t(task.expert)*(Gate ? 2*N : N)+col+group)*K+pair;
    float a[4]{},b[4]{};
#pragma unroll 4
    for (unsigned k=0;k<K;k+=16) {
        unsigned p=pack_pair(x0+k),q=pack_pair(x1+k),r=pack_pair(x0+k+8),s=pack_pair(x1+k+8);
        auto mma = [&](const uint16_t* row,float* d) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                : "r"(p),"r"(q),"r"(r),"r"(s),"r"(*reinterpret_cast<const unsigned*>(row)),
                  "r"(*reinterpret_cast<const unsigned*>(row+8)));
        };
        mma(w+k,a);
        if constexpr (Gate) mma(w+N*K+k,b);
    }
#pragma unroll
    for (unsigned j=0;j<4;++j) {
        if constexpr (Gate) a[j] = a[j]/(1.f+expf(-a[j]))*b[j];
        if (group+8*(j/2)<task.count) out[(j<2 ? r0 : r1)*N+col+pair+j%2] = a[j];
    }
}

inline bool launch_bf16(unsigned n,const float* x,float* out,const uint8_t* gu,const uint8_t* down,
                        const Route* routes,Workspace queues,Workspace work,cudaStream_t stream) {
    const unsigned slots = n*top_k;
    if (!slots || work.bytes < 4ull*slots*(hidden+expert_width)) return false;
    auto* mid = static_cast<float*>(work.data);
    auto* dst = mid+slots*expert_width;
    auto* g = reinterpret_cast<const uint16_t*>(gu);
    auto* d = reinterpret_cast<const uint16_t*>(down);
    if (n<=32) {
        bf16_decode<true><<<dim3(expert_width/4,slots),128,0,stream>>>(g,x,routes,mid);
        bf16_decode<false><<<dim3(hidden/4,slots),128,0,stream>>>(d,mid,routes,dst);
    } else {
        auto* queue = static_cast<Queue*>(queues.data);
        build_queue<16>(routes,slots,queue,nullptr,stream);
        const unsigned jobs = experts+slots/16;
        bf16_prefill<true><<<dim3(expert_width/32,jobs),128,0,stream>>>(g,x,queue,slots,mid);
        bf16_prefill<false><<<dim3(hidden/32,jobs),128,0,stream>>>(d,mid,queue,slots,dst);
    }
    combine_down(matrix(dst,slots,hidden),routes,out,stream);
    return cudaGetLastError()==cudaSuccess;
}
