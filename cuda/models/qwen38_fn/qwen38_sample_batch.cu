#include "core/sampling_parallel.hpp"
#include "qwen38_sm80.cuh"

namespace hdlab::qwen38 {
namespace {
struct alignas(8) Best {
    float score;
    unsigned id;
};
static_assert(sizeof(Best) == 8 && alignof(Best) == 8);

constexpr unsigned greedy_batch_threads = 256;
constexpr unsigned greedy_batch_max_blocks = 128;
constexpr unsigned greedy_batch_target_ctas = 512;

__device__ __forceinline__ Best better(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

__device__ __forceinline__ Best warp_best(Best a) {
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
        Best b{__shfl_down_sync(0xffffffffu,a.score,delta),
               __shfl_down_sync(0xffffffffu,a.id,delta)};
        a = better(a,b);
    }
    return a;
}

__device__ __forceinline__ void scan_row_chunk(const float* __restrict__ scores,
                                               const uint32_t* __restrict__ shared_mask,
                                               uint32_t mask_words,
                                               unsigned bid, unsigned nblocks, unsigned tid,
                                               Best& best, bool& invalid) {
    if constexpr (vocab % 4 == 0) {
        if (!(uintptr_t(scores) & 15u)) {
            const auto* vecs = reinterpret_cast<const float4*>(scores);
            constexpr unsigned nvec = vocab / 4;
            const unsigned stride = nblocks * greedy_batch_threads;
            for (unsigned vi = bid * greedy_batch_threads + tid; vi < nvec; vi += stride) {
                const float4 v = vecs[vi];
                const unsigned base = vi * 4;
                const unsigned word_idx = vi >> 3;
                const uint32_t nibble = shared_mask
                    ? (word_idx < mask_words ? ((shared_mask[word_idx] >> ((vi & 7u) << 2)) & 0xfu) : 0u)
                    : 0xfu;
                const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const float x = xs[j];
                    if (x == -INFINITY) continue;
                    if (!sampling_detail::finite_float(x)) { invalid = true; continue; }
                    if (!(nibble & (1u << j))) continue;
                    best = better(best,{x,base+j});
                }
            }
            return;
        }
    }
    const unsigned stride = nblocks * greedy_batch_threads;
    for (unsigned id = bid * greedy_batch_threads + tid; id < vocab; id += stride) {
        const float x = scores[id];
        if (x == -INFINITY) continue;
        if (!sampling_detail::finite_float(x)) { invalid = true; continue; }
        if (shared_mask) {
            const unsigned word_idx = id >> 5;
            if (word_idx >= mask_words || !((shared_mask[word_idx] >> (id & 31u)) & 1u)) continue;
        }
        best = better(best,{x,id});
    }
}

__global__ __launch_bounds__(greedy_batch_threads)
void sample_greedy_batch_kernel(const float* const* __restrict__ logits,
                                const uint32_t* __restrict__ shared_mask,
                                uint32_t mask_words,
                                SampleOutput* __restrict__ out,
                                SampleStatus* __restrict__ code) {
    __shared__ Best partial[8];
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const Best empty{-INFINITY,UINT32_MAX};
    Best best = empty;
    bool invalid = false;
    scan_row_chunk(logits[row],shared_mask,mask_words,0,1,tid,best,invalid);
    best = warp_best(best);
    if (!(tid&31u)) partial[tid>>5] = best;
    const int numerical = __syncthreads_or(invalid);
    if (tid < 32) {
        best = warp_best(tid < 8 ? partial[tid] : empty);
        if (!tid) {
            code[row] = numerical ? SampleStatus::Numerical :
                        best.id == UINT32_MAX ? SampleStatus::Empty : SampleStatus::Ok;
            // Greedy draws preserve the slot's host-side RNG offset.
            out[row] = {{numerical ? UINT32_MAX : best.id,0.f},0,0};
        }
    }
}

__global__ __launch_bounds__(greedy_batch_threads)
void sample_greedy_batch_partial_kernel(const float* const* __restrict__ logits,
                                        const uint32_t* __restrict__ shared_mask,
                                        uint32_t mask_words,
                                        Best* __restrict__ partials) {
    __shared__ Best partial[8];
    const unsigned row = blockIdx.y, bid = blockIdx.x, nblocks = gridDim.x, tid = threadIdx.x;
    const Best empty{-INFINITY,UINT32_MAX};
    Best best = empty;
    bool invalid = false;
    scan_row_chunk(logits[row],shared_mask,mask_words,bid,nblocks,tid,best,invalid);
    best = warp_best(best);
    if (!(tid&31u)) partial[tid>>5] = best;
    const int numerical = __syncthreads_or(invalid);
    if (tid < 32) {
        best = warp_best(tid < 8 ? partial[tid] : empty);
        if (!tid) {
            // Canonical quiet NaN unambiguously signals a nonfinite logit
            // without colliding with any valid finite score or -INFINITY.
            partials[uint64_t(row)*nblocks+bid] =
                numerical ? Best{__int_as_float(0x7fc00000),UINT32_MAX} : best;
        }
    }
}

__global__ __launch_bounds__(greedy_batch_max_blocks)
void sample_greedy_batch_reduce_kernel(const Best* __restrict__ partials,
                                       unsigned blocks_per_seq,
                                       SampleOutput* __restrict__ out,
                                       SampleStatus* __restrict__ code) {
    __shared__ Best warp_partials[greedy_batch_max_blocks/32];
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const Best empty{-INFINITY,UINT32_MAX};
    Best best = empty;
    bool bad = false;
    if (tid < blocks_per_seq) {
        const Best c = partials[uint64_t(row)*blocks_per_seq+tid];
        bad = isnan(c.score);
        if (!bad) best = c;
    }
    best = warp_best(best);
    if (blockDim.x > 32) {
        if (!(tid&31u)) warp_partials[tid>>5] = best;
        const int numerical = __syncthreads_or(bad);
        if (tid < 32) {
            best = warp_best(tid < (blockDim.x>>5) ? warp_partials[tid] : empty);
            if (!tid) {
                code[row] = numerical ? SampleStatus::Numerical :
                            best.id == UINT32_MAX ? SampleStatus::Empty : SampleStatus::Ok;
                // Greedy draws preserve the slot's host-side RNG offset.
                out[row] = {{numerical ? UINT32_MAX : best.id,0.f},0,0};
            }
        }
    } else {
        const int numerical = __any_sync(0xffffffffu,bad);
        if (!tid) {
            code[row] = numerical ? SampleStatus::Numerical :
                        best.id == UINT32_MAX ? SampleStatus::Empty : SampleStatus::Ok;
            // Greedy draws preserve the slot's host-side RNG offset.
            out[row] = {{numerical ? UINT32_MAX : best.id,0.f},0,0};
        }
    }
}
} // namespace

cudaError_t launch_greedy_batch(const float* const* logits, SampleOutput* out,
                                SampleStatus* code, unsigned count,
                                void* scratch, size_t scratch_bytes,
                                const uint32_t* shared_mask, uint32_t mask_words,
                                cudaStream_t stream) {
    if (!count) return cudaSuccess;
    unsigned blocks_per_seq = 1;
    if (vocab >= 4096 && count <= 65535u && scratch &&
        (uintptr_t(scratch) % alignof(Best)) == 0) {
        unsigned b = greedy_batch_max_blocks;
        while (b > 1 && uint64_t(b/2)*count >= greedy_batch_target_ctas) b /= 2;
        while (b > 1 && uint64_t(count)*b*sizeof(Best) > scratch_bytes) b /= 2;
        blocks_per_seq = b;
    }
    if (blocks_per_seq > 1) {
        auto* partials = static_cast<Best*>(scratch);
        sample_greedy_batch_partial_kernel<<<dim3(blocks_per_seq,count),greedy_batch_threads,0,stream>>>(
            logits,shared_mask,mask_words,partials);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        const unsigned reduce_threads = blocks_per_seq < 32u ? 32u : blocks_per_seq;
        sample_greedy_batch_reduce_kernel<<<count,reduce_threads,0,stream>>>(
            partials,blocks_per_seq,out,code);
        return cudaGetLastError();
    }
    sample_greedy_batch_kernel<<<count,greedy_batch_threads,0,stream>>>(
        logits,shared_mask,mask_words,out,code);
    return cudaGetLastError();
}
} // namespace hdlab::qwen38

#define HDLAB_QWEN38_DEFINE_BATCH 1
#include "qwen38_dsampler.cuh"
#include "qwen38_ple_async.cuh"
#include <cuda_fp16.h>

namespace hdlab::qwen38::ds {
namespace {
__device__ __forceinline__ Best reduce_best(Best a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float score = __shfl_down_sync(0xffffffffu,a.score,d);
        const unsigned id = __shfl_down_sync(0xffffffffu,a.id,d);
        if (score > a.score || (score == a.score && id < a.id)) a = {score,id};
    }
    return a;
}

static_assert(max_k == 64 && partitions * max_k >= 128);

__device__ __forceinline__ unsigned apply_relax(const Job& j,unsigned row,unsigned token,double peak) {
    if (j.relax && row + 1 < j.rows) {
        const unsigned child = j.input[row + 1];
        if (child < eos_id && token < eos_id && sampling_detail::allows(j.mask,child) &&
            double(j.logits[row][child]) - peak >= -0.10536051565782628)
            return child; // p >= .90 p_max
    }
    return token;
}

__device__ __forceinline__ void publish_walk(const Job& j) {
    prefix(j,j.result);
    if (j.worker) prefix(j,j.worker);
    __threadfence_system();
    if (j.worker)
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&j.worker->ticket), "l"(j.worker_ticket) : "memory");
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&j.result->ticket), "l"(j.ticket) : "memory");
}

// Fast vectorized greedy scan across up to 128 CTAs per row to saturate sm_80 SMs.
__global__ __launch_bounds__(256)
void build_greedy(const __grid_constant__ Job j,unsigned nparts) {
    __shared__ Best partial[8];
    const unsigned row = blockIdx.y, part = blockIdx.x, tid = threadIdx.x;
    const auto* logits = j.logits[row];
    const uint32_t* mask_words = j.mask.words;
    const Best empty{-INFINITY,UINT32_MAX};
    Best best = empty;
    bool invalid = false;
    const unsigned stride = nparts * 256u;
    if constexpr (vocab % 4 == 0) {
        if (!(uintptr_t(logits) & 15u)) {
            const auto* vecs = reinterpret_cast<const float4*>(logits);
            constexpr unsigned nvec = vocab / 4;
            for (unsigned vi = part * 256u + tid; vi < nvec; vi += stride) {
                const float4 v = vecs[vi];
                const unsigned base = vi * 4u;
                const uint32_t nibble = mask_words
                    ? ((mask_words[vi >> 3] >> ((vi & 7u) << 2)) & 0xfu)
                    : 0xfu;
                const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    const float score = xs[c];
                    if (score == -INFINITY) continue;
                    if (!sampling_detail::finite_float(score)) { invalid = true; continue; }
                    if (!(nibble & (1u << c))) continue;
                    if (score > best.score) best = {score, base + c};
                }
            }
            goto reduce_stage;
        }
    }
    for (unsigned id = part * 256u + tid; id < vocab; id += stride) {
        const float score = logits[id];
        if (score == -INFINITY) continue;
        if (!sampling_detail::finite_float(score)) { invalid = true; continue; }
        if (!sampling_detail::allows(j.mask,id)) continue;
        if (score > best.score) best = {score,id};
    }
reduce_stage:
    Best b = reduce_best(best);
    if (!(tid&31u)) partial[tid>>5] = b;
    const int bad = __syncthreads_or(invalid);
    if (tid < 32) {
        b = reduce_best(tid < 8 ? partial[tid] : empty);
        if (!tid) {
            if (bad) b = {INFINITY,UINT32_MAX};
            j.scratch->lists[row][part / max_k][part % max_k] = b;
        }
    }
}

// Fused greedy reduction + prefix walk + system-scope ticket release (2 kernels total).
__global__ __launch_bounds__(128)
void finish_greedy(const __grid_constant__ Job j,unsigned nparts) {
    __shared__ Best warp_partials[4];
    const unsigned tid = threadIdx.x;
    const Best empty{-INFINITY,UINT32_MAX};
    for (unsigned row = 0; row < j.rows; ++row) {
        Best v = tid < nparts ? j.scratch->lists[row][tid / max_k][tid % max_k] : empty;
        v = reduce_best(v);
        if (!(tid&31u)) warp_partials[tid>>5] = v;
        __syncthreads();
        if (tid < 32) {
            v = reduce_best(tid < 4 ? warp_partials[tid] : empty);
            if (!tid) {
                auto* s = j.scratch;
                if (v.id == UINT32_MAX) {
                    s->status[row] = (v.score == INFINITY) ? SampleStatus::Numerical : SampleStatus::Empty;
                } else {
                    s->status[row] = SampleStatus::Ok;
                    const unsigned token = apply_relax(j,row,v.id,double(v.score));
                    s->draws[row] = {{token,0.f},0,j.params.rng_offset};
                }
            }
        }
        __syncthreads();
    }
    if (!tid) publish_walk(j);
}

// Each CTA emits a sorted list. Only the thread owning the previous
// winner needs to scan its stripe again. Ties always favor lower IDs.
__global__ __launch_bounds__(256)
void build(const __grid_constant__ Job j,unsigned k) {
    __shared__ Best partial[8], winner;
    const unsigned row = blockIdx.y, part = blockIdx.x, tid = threadIdx.x;
    const auto* logits = j.logits[row];
    const uint32_t* mask_words = j.mask.words;
    const bool aligned = (vocab % 4 == 0) && !(uintptr_t(logits) & 15u);
    const Best empty{-INFINITY,UINT32_MAX};
    Best best = empty;
    bool invalid = false;
    for (unsigned rank = 0; rank < k; ++rank) {
        if (!rank || best.id == winner.id) {
            best = empty;
            if (aligned) {
                const auto* vecs = reinterpret_cast<const float4*>(logits);
                constexpr unsigned nvec = vocab / 4;
                for (unsigned vi = part*256u+tid; vi < nvec; vi += partitions*256u) {
                    const float4 v = vecs[vi];
                    const unsigned base = vi * 4u;
                    const uint32_t nibble = mask_words
                        ? ((mask_words[vi >> 3] >> ((vi & 7u) << 2)) & 0xfu)
                        : 0xfu;
                    const float xs[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        const float score = xs[c];
                        if (score == -INFINITY) continue;
                        if (!sampling_detail::finite_float(score)) { invalid = true; continue; }
                        if (!(nibble & (1u << c))) continue;
                        const unsigned id = base + c;
                        if (rank && (score > winner.score || (score == winner.score && id <= winner.id))) continue;
                        if (score > best.score) best = {score,id};
                    }
                }
            } else {
                for (unsigned id = part*256u+tid; id < vocab; id += partitions*256u) {
                    const float score = logits[id];
                    if (score == -INFINITY) continue;
                    if (!sampling_detail::finite_float(score)) { invalid = true; continue; }
                    if (!sampling_detail::allows(j.mask,id)) continue;
                    if (rank && (score > winner.score || (score == winner.score && id <= winner.id))) continue;
                    if (score > best.score) best = {score,id};
                }
            }
        }
        Best b = reduce_best(best);
        if (!(tid&31u)) partial[tid>>5] = b;
        const int bad = __syncthreads_or(invalid);
        if (tid < 32) {
            b = reduce_best(tid < 8 ? partial[tid] : empty);
            if (!tid) {
                if (bad) b = {INFINITY,UINT32_MAX};
                winner = b;
                j.scratch->lists[row][part][rank] = b;
            }
        }
        __syncthreads();
        if (winner.id == UINT32_MAX) break;
    }
}

// One warp merges 32 lists. The ordered double accumulation and Philox
// counter match sampling_ops.cpp, including min-p before nucleus truncation.
__global__ __launch_bounds__(32)
void draw(const __grid_constant__ Job j,unsigned k) {
    __shared__ double weights[max_k], scores[max_k];
    __shared__ unsigned ids[max_k];
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const auto* list = j.scratch->lists[row][lane];
    unsigned cursor = 0, n = 0;
    Best head = list[0];
    double mass = 0, peak = 0;
    for (; n < k; ++n) {
        const Best best = reduce_best(head);
        const unsigned id = __shfl_sync(0xffffffffu,best.id,0);
        if (id == UINT32_MAX) break;
        if (!lane) {
            if (!n) peak = best.score;
            ids[n] = id;
            scores[n] = j.params.temperature ? (double(best.score)-peak)/j.params.temperature : 0.;
            weights[n] = exp(scores[n]);
        }
        __syncwarp();
        if (!sampling_detail::kept_weight(j.params, weights[n])) break;
        if (!lane) mass += weights[n];
        if (id == head.id && ++cursor < k) head = list[cursor];
    }
    if (lane) return;
    auto* s = j.scratch;
    s->status[row] = n ? SampleStatus::Ok : SampleStatus::Empty;
    if (!n) return;
    unsigned chosen = 0;
    float lp = 0;
    uint64_t next = j.params.rng_offset;
    if (j.params.temperature > 0) {
        if (j.params.top_p < 1) {
            const double target = mass*j.params.top_p;
            mass = 0;
            for (unsigned i = 0; i < n; ++i) {
                mass += weights[i];
                if (mass >= target) { n = i+1; break; }
            }
        }
        const double u = (double(philox_word(j.params.rng_seed,next+row))+0.5)*0x1p-32;
        double sum = 0;
        for (unsigned i = 0; i < n; ++i) {
            sum += weights[i];
            if (u*mass < sum) { chosen = i; break; }
        }
        if (j.params.logprobs_requested) lp = sampling_detail::finite_logprob(scores[chosen]-log(mass));
        next += row+1;
    }
    const unsigned token = apply_relax(j,row,ids[chosen],peak);
    s->draws[row] = {{token,lp},0,next};
}

// Bind disjoint spans of the existing candidate arena for capture-safe draws.
__global__ void prepare_rows(const __grid_constant__ Job j) {
    unsigned r = threadIdx.x;
    if (r >= j.rows) return;
    auto params = j.params;
    if (params.temperature) params.rng_offset += min(uint64_t(r), UINT64_MAX - params.rng_offset);
    unsigned stride = vocab/j.rows;
    j.scratch->inputs[r] = {j.logits[r],vocab,nullptr,j.mask,{},params};
    j.scratch->buffers[r] = {j.candidates+r*stride,stride,nullptr,0};
}

// Dense draws reuse the canonical sampler and one stream-ordered workspace.
__global__ void prepare_dense(const __grid_constant__ Job j,unsigned row) {
    auto params = j.params;
    if (params.temperature) params.rng_offset += min(uint64_t(row), UINT64_MAX - params.rng_offset);
    *j.dense_input = {j.logits[row],vocab,nullptr,j.mask,{},params};
    *j.dense_buffers = {j.candidates,vocab,nullptr,0};
}

__global__ void walk(const __grid_constant__ Job j) {
    publish_walk(j);
}
} // namespace

cudaError_t launch(const Job& j,cudaStream_t stream) {
    const bool logs = j.params.logprobs_requested || j.params.logprobs_k;
    if (j.params.temperature == 0.f && !logs) {
        const unsigned nparts = j.rows == 1 ? 128u : (j.rows == 2 ? 64u : 32u);
        build_greedy<<<dim3(nparts,j.rows),256,0,stream>>>(j,nparts);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        finish_greedy<<<1,128,0,stream>>>(j,nparts);
        return cudaGetLastError();
    }
    const unsigned k = j.params.top_k;
    if (!logs && k && k <= max_k) {
        build<<<dim3(partitions,j.rows),256,0,stream>>>(j,k);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        draw<<<j.rows,32,0,stream>>>(j,k);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    } else if (parallel_sampler_enabled()) {
        prepare_rows<<<1,verify_rows,0,stream>>>(j);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        auto* s = j.scratch;
        if (auto e = launch_sample_parallel(s->inputs,s->buffers,s->draws,s->status,j.rows,stream);
            e != cudaSuccess) return e;
    } else {
        for (unsigned r = 0; r < j.rows; ++r) {
            prepare_dense<<<1,1,0,stream>>>(j,r);
            if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
            auto e = launch_sample(j.dense_input,j.dense_buffers,j.scratch->draws+r,
                                   j.scratch->status+r,stream);
            if (e != cudaSuccess) return e;
        }
    }
    walk<<<1,1,0,stream>>>(j);
    return cudaGetLastError();
}
} // namespace hdlab::qwen38::ds

namespace hdlab::qwen38::ple_async {
namespace {
__global__ __launch_bounds__(128)
void gather(const __grid_constant__ Lookup lookup,float* dst,unsigned* bad) {
    const unsigned index = blockIdx.x;
    const Part src = lookup.part[index];
    const float scale = __half2float(__ushort_as_half(*src.scale));
    if (!scale || !sampling_detail::finite_float(scale)) {
        if (!threadIdx.x) atomicExch(bad,1u);
        return;
    }
    for (unsigned i = threadIdx.x; i < ple_width; i += blockDim.x)
        dst[index*ple_width+i] = scale*(int(src.bytes[i])-128);
}
__global__ __launch_bounds__(160)
void gather_ptr(const Part* __restrict__ parts,float* __restrict__ dst,unsigned* __restrict__ bad) {
#ifndef HDLAB_QWEN38_SCALED_TEST
    static_assert(ple_width == 160);
#endif
    const unsigned index = blockIdx.x;
    const Part src = parts[index];
    const float scale = __half2float(__ushort_as_half(*src.scale));
    if (!scale || !sampling_detail::finite_float(scale)) {
        if (!threadIdx.x) atomicExch(bad,1u);
        return;
    }
    if constexpr (ple_width == 160u) {
        const unsigned tid = threadIdx.x;
        dst[index*ple_width+tid] = scale*(int(src.bytes[tid])-128);
    } else {
        for (unsigned i = threadIdx.x; i < ple_width; i += blockDim.x)
            dst[index*ple_width+i] = scale*(int(src.bytes[i])-128);
    }
}
} // namespace
cudaError_t launch(const Lookup& lookup,unsigned rows,float* dst,unsigned* bad,cudaStream_t stream) {
    gather<<<rows*16,128,0,stream>>>(lookup,dst,bad);
    return cudaGetLastError();
}
cudaError_t launch_ptr(const Part* parts,unsigned rows,float* dst,unsigned* bad,cudaStream_t stream) {
    gather_ptr<<<rows*16,160,0,stream>>>(parts,dst,bad);
    return cudaGetLastError();
}
} // namespace hdlab::qwen38::ple_async
