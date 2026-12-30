#pragma once
#include "quant/fitq10/fitq10_prefill_imma64.cuh"

#ifdef __CUDACC__
namespace hdlab::fitq10::routed {
using namespace sm80;

// Tier 3's public routed_moe builds queues from a host span. Keep the same
// slot numbering and stage layout but generate the tile descriptors on SM80.
using Task = fitq10::prefill::Job;
// Short tails share list zero across codecs and projections. Large jobs
// retain the six projection/codec lists starting at Population::large.
enum class Population : unsigned { small = 0, large = 6 };
constexpr unsigned lists = 12;
__host__ __device__ constexpr unsigned bucket(Code c,bool gu,Population population) {
    return unsigned(population) + (gu ? 0 : 3) + (c == Code::t4 ? 0 : c == Code::t5 ? 1 : 2);
}
struct Queue {
    // Each list has at most slots entries, with zero-based job IDs below slots.
    uint16_t count[lists];
    unsigned size;
    __device__ unsigned* indices() { return reinterpret_cast<unsigned*>(this+1); }
    __device__ Task* tasks(unsigned slots) { return reinterpret_cast<Task*>(indices()+slots); }
    __device__ uint16_t* list(unsigned slots,unsigned b) {
        return reinterpret_cast<uint16_t*>(tasks(slots)+slots)+b*slots;
    }
};
// Use the same width for queue construction, grid bounds and projection.
template<unsigned top_k>
__host__ __device__ constexpr unsigned prefill_span(unsigned slots) {
    return slots >= 2048u * top_k ? 128u : 64u;
}
// Four 32-token masks per expert give both the population and a stable
// rank in a chunk. For slots > 1024 and T >= 16 at least 5.25 bytes/slot
// remain at the end of tasks. Ranks use one byte/slot and histograms
// use at most three, including padding in the final chunk.
static_assert(sizeof(Task) == 12);
// A single token bypasses the queue. Two tokens cover the header at TopK >= 4.
static_assert(sizeof(Queue) + 8*(sizeof(Task)+4+lists*2) <= 8*routed_queue_bytes_per_slot);
template<unsigned top_k>
constexpr unsigned route_chunk = 4*32*top_k;
template<unsigned top_k>
__host__ __device__ constexpr unsigned route_chunks(unsigned slots) {
    return (slots+route_chunk<top_k>-1)/route_chunk<top_k>;
}
template<unsigned experts,unsigned top_k>
__device__ __forceinline__ uint16_t* route_hist(Queue* queue,unsigned slots) {
    return reinterpret_cast<uint16_t*>(queue->tasks(slots)+slots)
           - route_chunks<top_k>(slots)*experts;
}
template<unsigned experts,unsigned top_k>
__device__ __forceinline__ uint8_t* route_ranks(Queue* queue,unsigned slots) {
    return reinterpret_cast<uint8_t*>(route_hist<experts,top_k>(queue,slots))-slots;
}

template<unsigned experts,unsigned top_k>
__global__ void route_counts(const Route* routes,unsigned slots,Queue* queue) {
    static_assert(top_k >= 4 && experts <= 512 && experts%32 == 0);
    // Histogram passes are strided by expert, unlike the one-thread-per-route decode pass.
    if (threadIdx.x >= experts) return;
    __shared__ unsigned masks[4][experts];
    const unsigned t = threadIdx.x, first = blockIdx.x*route_chunk<top_k>;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) masks[j][t] = 0;
    __syncthreads();
    // As in decode, each token selects an expert at most once.
    constexpr unsigned rounds = (route_chunk<top_k>+experts-1)/experts;
    unsigned ids[rounds]{};
#pragma unroll
    for (unsigned j = 0; j < rounds; ++j) {
        const unsigned i = t+j*experts, token = i/top_k;
        if (i < route_chunk<top_k> && first+i < slots) {
            ids[j] = routes[first+i].expert;
            if (ids[j] < experts) atomicOr(&masks[token/32][ids[j]],1u << (token%32));
        }
    }
    __syncthreads();
    unsigned n = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) n += __popc(masks[j][t]);
    route_hist<experts,top_k>(queue,slots)[blockIdx.x*experts+t] = uint16_t(n);
#pragma unroll
    for (unsigned j = 0; j < rounds; ++j) {
        const unsigned i = t+j*experts, token = i/top_k;
        if (i < route_chunk<top_k> && first+i < slots && ids[j] < experts) {
            unsigned rank = 0;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                const unsigned earlier = k < token/32 ? ~0u :
                    k == token/32 ? (1u << (token%32))-1 : 0u;
                rank += __popc(masks[k][ids[j]] & earlier);
            }
            route_ranks<experts,top_k>(queue,slots)[first+i] = uint8_t(rank);
        }
    }
}

template<unsigned experts,unsigned top_k>
__global__ void route_scatter(const Route* routes,unsigned slots,Queue* queue) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= slots || routes[i].expert >= experts) return;
    const unsigned base = route_hist<experts,top_k>(queue,slots)[(i/route_chunk<top_k>)*experts+routes[i].expert];
    queue->indices()[base+route_ranks<experts,top_k>(queue,slots)[i]] = i;
}

template<unsigned experts,unsigned top_k,unsigned T,bool Parallel = false,unsigned Span = 0>
__global__ void group_routes(const Route* routes,unsigned slots,Queue* queue,
                             const ExpertDesc* table
#if HDLAB_FAST_FMAD
                             ,unsigned* active = nullptr, bool sched_v2 = false
#endif
                             ) {
    if (threadIdx.x >= experts) return;
    __shared__ unsigned counts[experts], starts[experts];
    // At most one partial job per expert plus floor(UINT16_MAX/64) full jobs.
    __shared__ uchar2 tags[experts + 1024];
    __shared__ unsigned offsets[32][33];
    const unsigned id = threadIdx.x;
    // Keep the first 4096 tokens' chunk counts live through the scan.
    unsigned local[32];
    unsigned n = 0;
    if constexpr (Parallel) {
        static_assert(T == 16 || T == 32);
        auto* hist = route_hist<experts,top_k>(queue,slots);
        const unsigned chunks = route_chunks<top_k>(slots);
#pragma unroll
        for (unsigned j = 0; j < 32; ++j) {
            local[j] = j < chunks ? hist[j*experts+id] : 0;
            n += local[j];
        }
        for (unsigned j = 32; j < chunks; ++j) n += hist[j*experts+id];
    } else {
        counts[id] = 0;
        __syncthreads();
        for (unsigned i = id; i < slots; i += experts)
            if (routes[i].expert < experts) atomicAdd(counts+routes[i].expert,1u);
        __syncthreads();
        n = counts[id];
    }
    // Scan slot and task counts together. Tasks never outnumber slots,
    // and routed_bytes limits slots to UINT16_MAX, so the fields cannot carry into each other.
    static_assert(top_k >= 4 && experts <= 512 && experts%32 == 0);
    __shared__ unsigned totals[experts/32];
    const unsigned lane = id%32, warp = id/32;
    // Only Fast prefill supplies a bucket table. The T=32 unbucketed
    // (Strict) queue retains its original grouping and launch geometry.
    // Parity can force the narrow span to exercise the >1024-job fallback.
    static_assert(!Span || (T == 32 && Span == 64));
    const unsigned span = Span ? Span : T == 32 && table ? prefill_span<top_k>(slots) : T;
    const unsigned own = n | (((n+span-1)/span) << 16);
    unsigned prefix = own;
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned v = __shfl_up_sync(0xffffffff,prefix,d);
        if (lane >= d) prefix += v;
    }
#if HDLAB_FAST_FMAD
    __shared__ unsigned live[experts/32];
    if constexpr (Parallel && T == 32) {
        if (active) {
            const unsigned mask = __ballot_sync(0xffffffffu,n != 0);
            if (!lane) live[warp] = __popc(mask);
        }
    }
#endif
    if (lane == 31) totals[warp] = prefix;
    __syncthreads();
#if HDLAB_FAST_FMAD
    if constexpr (Parallel && T == 32) {
        if (active && !warp) {
            const unsigned count = __reduce_add_sync(0xffffffffu,lane < experts/32 ? live[lane] : 0u);
            if (!lane) *active = count;
        }
    }
#endif
    prefix -= own;
    prefix += __reduce_add_sync(0xffffffffu,lane < warp ? totals[lane & 15u] : 0u);
    const unsigned base = prefix & 65535u;
    unsigned job = prefix >> 16;
    unsigned total_jobs = job + ((n+span-1)/span);
    if constexpr (Parallel) {
        auto* hist = route_hist<experts,top_k>(queue,slots);
        unsigned pos = base;
        const unsigned chunks = route_chunks<top_k>(slots);
#pragma unroll
        for (unsigned j = 0; j < 32; ++j) {
            if (j < chunks) hist[j*experts+id] = uint16_t(pos);
            pos += local[j];
        }
        for (unsigned j = 32; j < chunks; ++j) {
            auto& entry = hist[j*experts+id];
            const unsigned count = entry;
            entry = uint16_t(pos);
            pos += count;
        }
    } else starts[id] = base;
    if constexpr (T == 4 || T == 8 || T == 16) {
        if (table) {
            // LPT + homogeneous-codec 4-bucket ordering: launch heavy (t5/t6/plain8)
            // and higher-population experts first so Wave 1 absorbs heavy work, SMs
            // co-schedule identical codecs (I-cache locality), and light t4 tails drain fast.
            __shared__ uint64_t btotals[experts/32];
            const unsigned num_jobs = (n + span - 1u) / span;
            unsigned b = 3u;
            if (n) {
                const Code c = table[id].gate_up.layout.code;
                const bool heavy = (c == Code::t5 || c == Code::t6 || c == Code::plain8);
                const unsigned pop_thresh = (T == 4u) ? 1u : (T / 4u);
                b = (heavy ? 0u : 2u) + (n > pop_thresh ? 0u : 1u);
            }
            const uint64_t own_b = num_jobs ? (uint64_t(num_jobs) << (16u * b)) : 0ull;
            uint64_t bprefix = own_b;
#pragma unroll
            for (unsigned d = 1; d < 32; d *= 2) {
                const uint64_t v = __shfl_up_sync(0xffffffffu, bprefix, d);
                if (lane >= d) bprefix += v;
            }
            if (lane == 31) btotals[warp] = bprefix;
            __syncthreads();
            bprefix -= own_b;
            for (unsigned i = 0; i < warp; ++i) bprefix += btotals[i];
            uint64_t all_b = 0ull;
            for (unsigned i = 0; i < experts/32; ++i) all_b += btotals[i];
            const unsigned c0 = unsigned(all_b & 0xffffu);
            const unsigned c1 = unsigned((all_b >> 16) & 0xffffu);
            const unsigned c2 = unsigned((all_b >> 32) & 0xffffu);
            const unsigned c3 = unsigned((all_b >> 48) & 0xffffu);
            const unsigned bbase = (b == 0u) ? 0u : (b == 1u) ? c0 : (b == 2u) ? (c0 + c1) : (c0 + c1 + c2);
            job = bbase + unsigned((bprefix >> (16u * b)) & 0xffffu);
            total_jobs = c0 + c1 + c2 + c3;
        }
    }
    for (unsigned i = 0; i < n; i += span, ++job) {
        queue->tasks(slots)[job] = {id,base+i,min(span,n-i)};
        if constexpr (T == 32) {
            if (!table) continue;
            const unsigned rows = min(span,n-i);
            // Keys 0,1 drain the shared short list in fragment order.
            // Each projection/codec list then has five consecutive keys:
            // full tiles first, followed by decreasing 32-row slice counts.
            if (rows <= 16) {
                tags[job] = make_uchar2(rows <= 8, 32);
            } else {
#if HDLAB_FAST_FMAD
                unsigned bin = rows == span ? 0 : 1 + (span-rows)/32;
                // Stable scatter keeps a hot expert's last large panel next
                // to its full panels. Standalone partials retain slice order.
                if (sched_v2 && span == 128 && n > span) bin = 0;
#else
                const unsigned bin = rows == span ? 0 : 1 + (span-rows)/32;
#endif
                auto key = [&](Code c, bool gu) {
                    return 2 + 5*(bucket(c,gu,Population::large)-unsigned(Population::large)) + bin;
                };
                tags[job] = make_uchar2(key(table[id].gate_up.layout.code,true),
                                        key(table[id].down.layout.code,false));
            }
        }
    }
    __shared__ unsigned jobs;
    if (id+1 == experts) {
        queue->size = total_jobs;
        if constexpr (T == 32) jobs = total_jobs;
    }
    if constexpr (T == 32) {
        if (table) {
            for (unsigned key = warp; key < 32; key += experts/32) offsets[key][lane] = 0;
        }
    }
    __syncthreads();
    if constexpr (T == 32) {
        if (table) {
            constexpr unsigned large = unsigned(Population::large);
            // A CTA may have fewer warps than lists. Stride both scans by the warp count.
            // The scan has one lane per 32-job chunk, independent of tag capacity.
            if (jobs <= 2 * experts) {
                // Each warp owns two 32-job chunks. Keep the keys and ranks
                // live until scatter so tags are read only once.
                unsigned keys[2][2], ranks[2][2];
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
                    const unsigned i = id + j*experts;
                    const uchar2 tag = i < jobs ? tags[i] : make_uchar2(32,32);
#pragma unroll
                    for (unsigned p = 0; p < 2; ++p) {
                        const unsigned key = p ? tag.y : tag.x;
                        const unsigned peers = __match_any_sync(0xffffffffu,key);
                        const unsigned rank = __popc(peers & ((1u<<lane)-1));
                        keys[j][p] = key;
                        ranks[j][p] = rank;
                        if (key < 32 && !rank) offsets[key][i/32] = __popc(peers);
                    }
                }
                __syncthreads();
                // Scan all chunks in parallel within a list. Carry only the
                // preceding bin totals across scans to preserve stable order.
                for (unsigned list_id = warp; list_id < lists; list_id += experts/32) {
                    const unsigned bins = !list_id ? 2 : list_id >= large ? 5 : 0;
                    const unsigned first = list_id >= large ? 2 + 5*(list_id-large) : 0;
                    unsigned size = 0;
                    for (unsigned bin = 0; bin < bins; ++bin) {
                        const unsigned key = first + bin;
                        const unsigned count = offsets[key][lane];
                        unsigned sum = count;
#pragma unroll
                        for (unsigned d = 1; d < 32; d *= 2) {
                            const unsigned prev = __shfl_up_sync(0xffffffffu,sum,d);
                            if (lane >= d) sum += prev;
                        }
                        offsets[key][lane] = size + sum - count;
                        size += __shfl_sync(0xffffffffu,sum,31);
                    }
                    if (!lane) queue->count[list_id] = uint16_t(size);
                }
                __syncthreads();
#pragma unroll
                for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
                    for (unsigned p = 0; p < 2; ++p) {
                        const unsigned key = keys[j][p], i = id + j*experts;
                        if (key < 32) {
                            const unsigned list = key < 2 ? 0 : large + (key-2)/5;
                            queue->list(slots,list)[offsets[key][i/32]+ranks[j][p]] = uint16_t(i);
                        }
                    }
                }
            } else {
                for (unsigned list_id = warp; list_id < lists; list_id += experts/32) {
                    const unsigned bins = !list_id ? 2 : list_id >= large ? 5 : 0;
                    const unsigned first = list_id >= large ? 2 + 5*(list_id-large) : 0;
                    // One warp per list. Visit the same keys in descending workload
                    // order and compact matching job IDs stably within each bin.
                    unsigned size = 0;
                    for (unsigned bin = 0; bin < bins; ++bin) {
                        const unsigned key = first + bin;
                        for (unsigned j = 0; j < jobs; j += 32) {
                            const unsigned i = j + lane;
                            const bool take = i < jobs && (tags[i].x == key || tags[i].y == key);
                            const unsigned mask = __ballot_sync(0xffffffffu,take);
                            if (take) {
                                const unsigned rank = __popc(mask & ((1u<<lane)-1));
                                queue->list(slots,list_id)[size+rank] = uint16_t(i);
                            }
                            size += __popc(mask);
                        }
                    }
                    if (!lane) queue->count[list_id] = uint16_t(size);
                }
            }
        }
    }
    if constexpr (!Parallel) {
        for (unsigned i = id; i < slots; i += experts)
            if (routes[i].expert < experts) queue->indices()[atomicAdd(starts+routes[i].expert,1u)] = i;
    }
}

// Fast aligned decode has no prefill lists. Reuse their space for one
// arrival counter per (job, 128-column chunk), reset on every queue build.
__device__ __forceinline__ unsigned* rs_counters(Queue* queue,unsigned slots) {
    return reinterpret_cast<unsigned*>(queue->tasks(slots)+slots);
}

// The router emits distinct experts per token, in row-major order. With
// at most 32 tokens, one word per expert encodes both count and slot rank.
template<unsigned experts, unsigned top_k>
inline constexpr unsigned decode_threads = experts > 32*top_k ? experts : 32*top_k;

template<unsigned experts,unsigned top_k,unsigned T,unsigned gu_chunks = 0,
         unsigned counter_bytes = lists*sizeof(uint16_t)>
__global__ void group_decode_routes(const Route* routes,unsigned slots,Queue* queue,
                                    const ExpertDesc* table
#if HDLAB_FAST_FMAD
                                    ,unsigned* active
#endif
                                    ) {
    static_assert(T == 8 || T == 16);
    static_assert(top_k >= 4 && experts <= 512 && experts%32 == 0);
    // By default counters share list storage. Wider queues supply their reserved bytes per slot.
    constexpr unsigned counters = gu_chunks*sizeof(unsigned) <= counter_bytes ? gu_chunks : 0;
    constexpr unsigned threads = decode_threads<experts,top_k>;
    __shared__ unsigned masks[experts], starts[experts];
    __shared__ unsigned totals[threads/32], bins[32];
    const unsigned id = threadIdx.x, lane = id%32, warp = id/32;
    const unsigned expert = id < slots ? routes[id].expert : 0;
    const unsigned bit = 1u << ((id/top_k) & 31u);
    if (id < experts) masks[id] = 0;
    if (id < 32) bins[id] = 0;
    __syncthreads();
    if (id < slots && expert < experts) atomicOr(masks+expert,bit);
    __syncthreads();

    const unsigned n = id < experts ? __popc(masks[id]) : 0;
#if HDLAB_FAST_FMAD
    // An expert with more than 16 routes contributes two jobs but one vote.
    __shared__ unsigned votes[threads/32];
    if (active) {
        const unsigned count = __popc(__ballot_sync(0xffffffffu,n != 0));
        if (!lane) votes[warp] = count;
    }
#endif
    // Rank slices, not parents. One bin per row count, heavy codec first
    // on ties. Atomic tickets only break ties within equal-cost bins.
    unsigned key[2]{}, ticket[2]{};
    if (n) {
        const Code c = table[id].gate_up.layout.code;
        const bool heavy = c == Code::t5 || c == Code::t6 || c == Code::plain8;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            if (n > 16*i) {
                key[i] = 2*(16-min(n-16*i,16u)) + !heavy;
                ticket[i] = atomicAdd(bins+key[i],1u);
            }
        }
    }
    unsigned p = n;
#pragma unroll
    for (unsigned d = 1; d < 32; d *= 2) {
        const unsigned x = __shfl_up_sync(0xffffffffu,p,d);
        if (lane >= d) p += x;
    }
    if (lane == 31) totals[warp] = p;
    __syncthreads();
    const unsigned base = p-n + __reduce_add_sync(0xffffffffu,lane < warp ? totals[lane & 15u] : 0u);
    if (id < experts) starts[id] = base;
    if (warp == 0) {
#if HDLAB_FAST_FMAD
        if (active) {
            const unsigned count = __reduce_add_sync(0xffffffffu,lane < experts/32 ? votes[lane] : 0u);
            if (!lane) *active = count;
        }
#endif
        const unsigned own = bins[lane];
        unsigned sum = own;
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
            const unsigned x = __shfl_up_sync(0xffffffffu,sum,d);
            if (lane >= d) sum += x;
        }
        bins[lane] = sum-own;
        if (lane == 31) queue->size = sum;
        if (lane < lists) queue->count[lane] = 0;
    }
    __syncthreads();
    if (id < slots && expert < experts)
        queue->indices()[starts[expert]+__popc(masks[expert] & (bit-1))] = id;
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        if (n > 16*i) {
            const unsigned job = bins[key[i]]+ticket[i];
            queue->tasks(slots)[job] = {id,base+16*i,min(n-16*i,16u)};
            for (unsigned j = 0; j != counters; ++j)
                rs_counters(queue,slots)[job*counters+j] = 0;
        }
    }
}
} // namespace hdlab::fitq10::routed
#endif
