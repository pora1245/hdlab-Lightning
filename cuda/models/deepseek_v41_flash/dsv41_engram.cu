#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20_ops.cuh"
#endif
#include "dsv41_engram.hpp"
#if HDLAB_DSV41_QUANT_FITQ20
#include "quant/fitq20/fitq20_prefill.cuh"
#endif
#include <algorithm>
#include "dsv41_kernels.cuh"
#include <cuda_fp8.h>
#include <cuda/atomic>
namespace hdlab::dsv41 {
namespace {
using BF = __nv_bfloat16;
template<class T> using SystemWord = cuda::atomic_ref<T, cuda::thread_scope_system>;

__global__ void release_generation(EngramGate gate, uint64_t ticket) {
    SystemWord<uint32_t> abort(gate.words->abort);
    if (abort.load(cuda::memory_order_acquire)) return;
    SystemWord<uint64_t> word(gate.words->generation[gate.second][gate.rank]);
    if (word.load(cuda::memory_order_relaxed) >= ticket)
        abort.store(1, cuda::memory_order_release);
    else
        word.store(ticket, cuda::memory_order_release);
}

__global__ void acquire_generation(EngramGate gate, uint64_t ticket, unsigned polls, uint32_t* local, const uint64_t* step = nullptr) {
    if (step) ticket = *step + 1;
    SystemWord<uint32_t> abort(gate.words->abort);
    SystemWord<uint64_t> word(gate.words->generation[gate.second][gate.rank]);
    // Publish failure unless the exact ticket was acquired. Unpack and
    // apply both observe this snapshot through stream/event ordering.
    // Late aborts remain sticky and are checked by the host before commit.
    if (local) *local = 1;
    while (polls--) {
        if (abort.load(cuda::memory_order_acquire)) return;
        auto seen = word.load(cuda::memory_order_acquire);
        if (seen == ticket) {
            if (local) *local = 0;
            return;
        }
        if (seen > ticket) break;
        __nanosleep(128);
    }
    abort.store(1, cuda::memory_order_release);
}

__device__ bool failed(EngramGateWords* words, const uint32_t* local) {
    if (local) return __ldg(local) != 0;
    if (!words) return false;
    __shared__ uint32_t error;
    if (!threadIdx.x) error = SystemWord<uint32_t>(words->abort).load(cuda::memory_order_acquire);
    __syncthreads();
    return error != 0;
}
__global__ void unpack_rows(const uint8_t* rows, BF* out, EngramGateWords* words, const uint32_t* local) {
    if (failed(words, local)) {
        out[blockIdx.x * 256 + threadIdx.x] = 0.f;
        return;
    }
    auto row = rows + size_t(blockIdx.x) * 264;
    int i = threadIdx.x;
    __nv_fp8_e4m3 x;
    x.__x = row[i];
    float value = float(BF(ldexpf(float(x), int(row[256 + i / 32]) - 127)));
    // Apply the activation scale floor even for unusually small embeddings.
    float peak = fmaxf(fabsf(value), 1e-4f);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float step = exp2f(ceilf(log2f(peak * (1.f / 448))));
    out[blockIdx.x * 256 + i] = float(__nv_fp8_e4m3(value / step)) * step;
}
__global__ void apply_gate(BF* h, const BF* kv, const BF* q, const BF* k, const uint8_t* mask,
                           EngramGateWords* words, const uint32_t* local) {
    if (failed(words, local)) return;
    int row = blockIdx.x / 4, copy = blockIdx.x % 4, t = threadIdx.x;
    if (mask && !mask[row]) return;
    h += blockIdx.x * 5120;
    auto key = kv + row * 25600 + copy * 5120;
    auto value = kv + row * 25600 + 20480;
    __shared__ float sums[3][256];
    float a = 0, b = 0, c = 0;
    for (int i = t; i < 5120; i += 256) {
        int j = copy * 5120 + i;
        float x = float(h[i]), y = float(key[i]);
        a += x * x;
        b += y * y;
        c += x * (float(q[j]) * float(k[j])) * y;
    }
    sums[0][t] = a;
    sums[1][t] = b;
    sums[2][t] = c;
    for (int d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d)
            for (int j = 0; j < 3; ++j) sums[j][t] += sums[j][t + d];
    }
    __syncthreads();
    float rstd = rsqrtf(sums[0][0] / 5120 + 1e-20f) * rsqrtf(sums[1][0] / 5120 + 1e-20f);
    float dot = sums[2][0] * rstd * rsqrtf(5120.f);
    float gate = 1 / (1 + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot)));
    for (int i = t; i < 5120; i += 256) h[i] = float(h[i]) + gate * float(value[i]);
}
int project(const uint8_t* rows, EngramWeights w, BF* e, BF* kv, int m, cudaStream_t stream,
            EngramGateWords* words) {
#if HDLAB_DSV41_QUANT_FITQ20
    if (w.lt && w.fq && m >= 64 && w.fq->layout == 1 && w.fq->rot_out <= 128 &&
        w.fq->cols == 6144 && w.fq->rows == 25600) {
        const unsigned k = w.fq->cols, n = w.fq->rows;
        const auto ax = fitq20::rht_workspace_bytes(m,k,k);
        // The fused dense INT8 backend stores BF16 directly. Only the signed
        // weight panel follows the row basis, no M x tile FP32 temporary.
        const unsigned tile = ax < w.bytes ? (std::min<size_t>(n,(w.bytes-ax)/k)/128)*128 : 0;
        if (tile) {
            unpack_rows<<<m*24,256,0,stream>>>(rows,e,words,words ? w.local_abort : nullptr);
            if (cudaGetLastError() != cudaSuccess) return -2;
            bool complete = true, integer = false;
            for (unsigned j=0; j<n; j+=tile) {
                auto v = *w.fq;
                v.rows = std::min(n-j,tile);
                v.data = static_cast<const uint8_t*>(v.data) + size_t(j)*k/64*fitq20::geometry(v.code).W;
                v.s_row += j;
                if (v.out_signs) v.out_signs += j/32;
                fitq20::DenseGroup g{matrix_view(e,m,k),matrix_view(kv+j,m,v.rows,n),v};
                auto rc = fitq20::plan2_dense(w.lt,{&g,1},{w.scratch,w.bytes,stream},j>0,!j || integer,&integer);
                if (rc == DispatchStatus::Ok) continue;
                if (rc != DispatchStatus::Unsupported && rc != DispatchStatus::Capacity) return -2;
                complete = false;
                break;
            }
            if (complete) return 0;
        }
    }
#endif
    // Bound each projection to the workspace-free replicated decode plan.
    for (int i = 0; i < m; i += 128) {
        int n = std::min(m - i, 128);
        unpack_rows<<<n * 24, 256, 0, stream>>>(rows + size_t(i) * 6336, e, words, words && m > 1 ? w.local_abort : nullptr);
        if (cudaGetLastError() != cudaSuccess) return -2;
        int rc =
#if HDLAB_DSV41_QUANT_FITQ20
#if HDLAB_DSV41_QUANT_MXFP
            w.fq ?
#endif
            project_fitq20(matrix_view(e, n, 6144), *w.fq, matrix_view(kv, n, 25600),
                                         {w.scratch, w.bytes, stream}, runtime_group_min_sm())
#endif
#if HDLAB_DSV41_QUANT_MXFP
#if HDLAB_DSV41_QUANT_FITQ20
            :
#endif
            dsv41_linear(e, w.marlin, w.scales, kv, n, 25600, 6144, 0, 25600, nullptr, 0, stream)
#endif
            ;
        if (rc) return rc;
        e += n * 6144;
        kv += n * 25600;
    }
    return 0;
}
} // namespace

cudaError_t engram_gate_release(EngramGate gate, uint64_t gen, cudaStream_t stream) {
    if (!gate.valid() || gen == UINT64_MAX) return cudaErrorInvalidValue;
    release_generation<<<1, 1, 0, stream>>>(gate, gen + 1);
    return cudaGetLastError();
}
cudaError_t engram_gate_acquire(EngramGate gate, uint64_t gen, cudaStream_t stream, unsigned polls, uint32_t* local) {
    if (!gate.valid() || gen == UINT64_MAX) return cudaErrorInvalidValue;
    acquire_generation<<<1, 1, 0, stream>>>(gate, gen + 1, polls, local);
    return cudaGetLastError();
}
int engram_prefetch_wkv(EngramGate gate, uint64_t gen, const uint8_t* rows, EngramWeights w, BF* e,
                        BF* kv, int m, cudaStream_t stream, unsigned polls, const uint64_t* step) {
    if (!rows || !e || !kv || (!w.fq && (!w.marlin || !w.scales)) || m < 1 || m > 262144) return -1;
    if (!gate.valid() || gen == UINT64_MAX) return -2;
    acquire_generation<<<1, 1, 0, stream>>>(gate, gen + 1, polls, m > 1 ? w.local_abort : nullptr, step);
    if (cudaGetLastError() != cudaSuccess) return -2;
    return project(rows, w, e, kv, m, stream, gate.words);
}
int engram_apply_prefetched(const uint8_t* mask, EngramWeights w, BF* h, const BF* kv, int m,
                            cudaStream_t stream, EngramGate gate) {
    if (!h || !kv || !w.q || !w.k || m < 1 || m > 262144) return -1;
    for (int i = 0; i < m; i += 128) {
        int n = std::min(m - i, 128);
        apply_gate<<<n * 4, 256, 0, stream>>>(h + size_t(i) * 20480, kv + size_t(i) * 25600,
                                              w.q, w.k, mask ? mask + i : nullptr, gate.words,
                                              gate.words && m > 1 ? w.local_abort : nullptr);
        if (cudaGetLastError() != cudaSuccess) return -2;
    }
    return 0;
}
int engram(const uint8_t* rows, const uint8_t* mask, EngramWeights w, BF* h, BF* e, BF* kv, int m,
           cudaStream_t stream) {
    if (!rows || !h || !e || !kv || !w.q || !w.k || (!w.fq && (!w.marlin || !w.scales)) || m < 1 || m > 262144) return -1;
    int rc = project(rows, w, e, kv, m, stream, nullptr);
    return rc ? rc : engram_apply_prefetched(mask, w, h, kv, m, stream);
}
} // namespace hdlab::dsv41
