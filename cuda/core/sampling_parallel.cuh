// Included by sampling_ops.cpp when compiled by nvcc.
#include "sampling_parallel.hpp"

namespace hdlab {
namespace parallel_sampling {
using namespace sampling_detail;
using U64 = unsigned long long;
constexpr unsigned bins = 256, limit = 1024;

// Split the integer and fractional limbs so shared atomic order cannot
// change a replay. Each limb fits even for UINT32_MAX unit weights.
struct Bin {
    U64 hi, lo;
    unsigned count;
    __device__ double mass() const { return double(hi)*0x1p-31 + double(lo)*0x1p-63; }
    __device__ void add(double w) {
        U64 x = __double2ull_rn(w*0x1p63);
        atomicAdd(&hi,x>>32);
        atomicAdd(&lo,x&0xffffffffULL);
        atomicAdd(&count,1u);
    }
};
struct Part {
    double peak;
    unsigned id, bad, uniform;
    Bin hist[bins];
};
struct Item { double score; unsigned id; };
struct Workspace {
    unsigned used;
    Item head[limit];
};
__device__ Part* parts(SampleBuffers b, unsigned n) {
    return b.scratch && size_t(b.capacity)*sizeof(Candidate) >= n*sizeof(Part)
        ? reinterpret_cast<Part*>(b.scratch) : nullptr;
}
__device__ Workspace* compact(SampleBuffers b, unsigned n) {
    return size_t(b.capacity)*sizeof(Candidate) >= n*sizeof(Part)+sizeof(Workspace)
        ? reinterpret_cast<Workspace*>(parts(b,n)+n) : nullptr;
}
__device__ SampleStatus check(const SampleInput& in, SampleBuffers b) {
    const auto& p = in.params;
    if (!valid(in)) return SampleStatus::Invalid;
    if ((p.temperature && (!b.scratch || !b.capacity)) ||
        (p.logprobs_k && (!b.top || b.top_capacity < p.logprobs_k))) return SampleStatus::Capacity;
    if (p.temperature && p.rng_offset == UINT64_MAX) return SampleStatus::RngExhausted;
    return SampleStatus::Ok;
}
__device__ Item winner(Item a, Item b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}
__device__ Item reduce(Item x, Item* tmp) {
    unsigned t = threadIdx.x;
    tmp[t] = x;
    __syncthreads();
    for (unsigned s=128; s; s/=2) {
        if (t<s) tmp[t] = winner(tmp[t],tmp[t+s]);
        __syncthreads();
    }
    x = tmp[0];
    __syncthreads();
    return x;
}
__device__ double score(const SampleInput& in, unsigned id) {
    return allows(in.grammar,id) && allows(in.lang_guard,id)
        ? penalized(in,id,in.logits[id]) : -INFINITY;
}
__device__ Item maximum(const SampleInput& in, unsigned part, unsigned n, Item* tmp, unsigned* bad) {
    Item best{-INFINITY,UINT32_MAX};
    if (!threadIdx.x) *bad = 0;
    __syncthreads();
    for (size_t i=part*256+threadIdx.x; i<in.vocab; i+=n*256) {
        float f = in.logits[i];
        if (f == -INFINITY) continue;
        if (!finite_float(f)) atomicExch(bad,1u);
        else best = winner(best,{score(in,i),unsigned(i)});
    }
    return reduce(best,tmp);
}
__global__ void maxima(const SampleInput* inputs, const SampleBuffers* buffers) {
    unsigned r = blockIdx.y, n = gridDim.x;
    auto* a = parts(buffers[r],n);
    if (!a || check(inputs[r],buffers[r]) != SampleStatus::Ok) return;
    __shared__ Item tmp[256];
    __shared__ unsigned bad;
    Item best = maximum(inputs[r],blockIdx.x,n,tmp,&bad);
    if (!threadIdx.x) {
        auto& v = a[blockIdx.x];
        v.peak = best.score;
        v.id = best.id;
        v.bad = bad;
        if (!blockIdx.x) {
            if (auto* w = compact(buffers[r],n)) w->used = 0;
        }
    }
}
// Greedy reporting uses unfiltered unit-temperature mass. Keep double
// exponentials: rounding weights before fixed-point conversion can change
// min-p inclusion, nucleus boundaries and the token at a Philox draw.
__device__ double temperature(const SampleInput& in) {
    return in.params.temperature ? in.params.temperature : 1.;
}
__device__ double minimum(const SampleInput& in) {
    return in.params.temperature ? in.params.min_p : 0.;
}
__device__ unsigned bucket(double scaled) {
    return unsigned(fmin(255.,-scaled*16.));
}
__device__ bool histogram(const SampleInput& in, double peak, unsigned part, unsigned n, Bin* h) {
    bool same = true;
    // Sharp distributions put most of the vocabulary in the overflow
    // bin. Combine those contributions locally before touching shared memory.
    Bin tail{};
    h[threadIdx.x] = {};
    __syncthreads();
    for (size_t i=part*256+threadIdx.x; i<in.vocab; i+=n*256) {
        double s = score(in,i);
        same &= s == peak;
        if (s == -INFINITY) continue;
        double d = (s-peak)/temperature(in);
        double w = exp(d);
        if (!kept_weight(in.params, w)) continue;
        unsigned bin = bucket(d);
        if (bin == bins-1) {
            U64 x = __double2ull_rn(w*0x1p63);
            tail.hi += x>>32;
            tail.lo += x&0xffffffffULL;
            ++tail.count;
        } else h[bin].add(w);
    }
    if (tail.count) {
        atomicAdd(&h[bins-1].hi,tail.hi);
        atomicAdd(&h[bins-1].lo,tail.lo);
        atomicAdd(&h[bins-1].count,tail.count);
    }
    return __syncthreads_and(same);
}
__device__ Item combine(const Part* a, unsigned n, unsigned& bad) {
    Item best{-INFINITY,UINT32_MAX};
    bad = 0;
    for (unsigned i=0; i<n; ++i) {
        best = winner(best,{a[i].peak,a[i].id});
        bad |= a[i].bad;
    }
    return best;
}
__global__ void masses(const SampleInput* inputs, const SampleBuffers* buffers) {
    unsigned r = blockIdx.y, n = gridDim.x, bad;
    const auto& in = inputs[r];
    auto* a = parts(buffers[r],n);
    if (!a || (!in.params.temperature && !in.params.logprobs_requested && !in.params.logprobs_k) || check(in,buffers[r]) != SampleStatus::Ok) return;
    Item best = combine(a,n,bad);
    if (bad || best.score == -INFINITY) return;
    __shared__ Bin h[bins];
    bool same = histogram(in,best.score,blockIdx.x,n,h);
    if (!threadIdx.x) a[blockIdx.x].uniform = same;
    a[blockIdx.x].hist[threadIdx.x] = h[threadIdx.x];
}
__device__ Bin merge(const Part* a, unsigned n, unsigned t) {
    Bin b{};
    for (unsigned i=0; i<n; ++i) {
        auto v = a[i].hist[t];
        b.hi += v.hi;
        b.lo += v.lo;
        b.count += v.count;
    }
    return b;
}
// Collect complete leading bins only. Never truncate an equal-score run.
__global__ void collect(const SampleInput* inputs, const SampleBuffers* buffers) {
    unsigned r = blockIdx.y, n = gridDim.x, t = threadIdx.x, bad;
    const auto& in = inputs[r];
    auto* a = parts(buffers[r],n);
    if (!a || (!in.params.temperature && !in.params.logprobs_k) || check(in,buffers[r]) != SampleStatus::Ok) return;
    auto* w = compact(buffers[r],n);
    if (!w) return;
    Item best = combine(a,n,bad);
    if (bad || best.score == -INFINITY) return;
    __shared__ unsigned end;
    __shared__ Bin hist[bins];
    hist[t] = merge(a,n,t);
    __syncthreads();
    if (!t) {
        const auto& p = in.params;
        unsigned total = 0;
        double target = 0, prefix = 0;
        if (p.temperature && !p.top_k) {
            for (unsigned i=0; i<bins; ++i) target += hist[i].mass();
            target *= p.top_p<1 ? double(p.top_p)
                : (double(philox_word(p.rng_seed,p.rng_offset))+0.5)*0x1p-32;
        }
        end = 0;
        for (unsigned i=0; i<bins && hist[i].count<=limit-total; ++i) {
            total += hist[i].count;
            prefix += hist[i].mass();
            if (hist[i].count) end = i+1;
            if (!p.temperature ? total>=p.logprobs_k :
                p.top_k ? total>=p.top_k : prefix>target && total>=p.logprobs_k) break;
        }
    }
    __syncthreads();
    if (!end) return;
    for (size_t i=blockIdx.x*256+t; i<in.vocab; i+=n*256) {
        double s = score(in,i);
        double d = (s-best.score)/temperature(in);
        if (s != -INFINITY && bucket(d)<end && kept_weight(in.params, exp(d)))
            w->head[atomicAdd(&w->used,1u)] = {s,unsigned(i)};
    }
}

// Descending IEEE score (canonicalize signed zero), then ascending token.
// A large bin needs at most twelve byte refinements, even for uniform rows.
__device__ U64 key(double s) {
    U64 u = s == 0 ? 0 : __double_as_longlong(s);
    return u>>63 ? u : ~(u ^ (1ULL<<63));
}
struct State {
    Bin coarse[bins], fine[bins];
    Item list[limit];
    double weights[limit];
    unsigned used, before, group, size, index;
    double prefix, sum;
};
__device__ void order(State& st, unsigned count, double peak, double temp) {
    unsigned t = threadIdx.x, n = 1;
    while (n<count) n *= 2;
    for (unsigned i=count+t; i<n; i+=256) st.list[i] = {-INFINITY,UINT32_MAX};
    __syncthreads();
    for (unsigned width=2; width<=n; width*=2) {
        for (unsigned step=width/2; step; step/=2) {
            for (unsigned j=t; j<n/2; j+=256) {
                unsigned i = 2*j-(j&(step-1));
                Item a = st.list[i], b = st.list[i+step];
                if ((winner(a,b).id == b.id) != bool(i&width)) {
                    st.list[i] = b;
                    st.list[i+step] = a;
                }
            }
            __syncthreads();
        }
    }
    for (unsigned i=t; i<count; i+=256) st.weights[i] = exp((st.list[i].score-peak)/temp);
    __syncthreads();
}
// rank is one-based. Nucleus includes the first cumulative >= target,
// whereas a Philox draw needs the first cumulative strictly above it.
__device__ bool reached(unsigned rank, double target, bool draw, unsigned n, double sum) {
    return rank ? n>=rank : draw ? sum>target : sum>=target;
}
__device__ void locate(State& st, const Bin* h, unsigned rank, double target, bool draw) {
    if (!threadIdx.x) {
        unsigned n = st.before;
        double mass = st.prefix;
        for (unsigned i=0; i<bins; ++i) {
            if (!h[i].count) continue;
            st.group = i;
            st.size = h[i].count;
            st.before = n;
            st.prefix = mass;
            n += h[i].count;
            mass += h[i].mass();
            if (reached(rank,target,draw,n,mass)) break;
        }
    }
    __syncthreads();
}
__device__ void select(State& st, const SampleInput& in, double peak,
                       unsigned rank, double target, bool draw) {
    unsigned t = threadIdx.x;
    __syncthreads(); // All warps have finished consulting the previous window.
    if (!t) {
        st.before = 0;
        st.prefix = 0;
    }
    __syncthreads();
    locate(st,st.coarse,rank,target,draw);
    unsigned group = st.group;
    U64 bits = 0, mask = 0;
    unsigned ids = 0, idmask = 0;
    for (int digit=7; ; --digit) {
        bool small = st.size <= limit;
        st.fine[t] = {};
        if (!t) st.used = 0;
        __syncthreads();
        for (size_t i=t; i<in.vocab; i+=256) {
            if ((i&idmask)!=ids) continue;
            double s = score(in,i);
            if (s == -INFINITY || (key(s)&mask)!=bits) continue;
            double d = (s-peak)/temperature(in);
            if (bucket(d)!=group) continue;
            double w = exp(d);
            if (!kept_weight(in.params, w)) continue;
            if (small) st.list[atomicAdd(&st.used,1u)] = {s,unsigned(i)};
            else {
                unsigned b = digit>=0 ? key(s)>>(8*digit) : i>>(8*(digit+4));
                st.fine[b&255].add(w);
            }
        }
        __syncthreads();
        if (small) break;
        locate(st,st.fine,rank,target,draw);
        if (digit>=0) {
            bits |= U64(st.group)<<(8*digit);
            mask |= 255ULL<<(8*digit);
        } else {
            ids |= st.group<<(8*(digit+4));
            idmask |= 255u<<(8*(digit+4));
        }
        __syncthreads();
    }
    order(st,st.size,peak,temperature(in));
}
__device__ void query(State& st, const SampleInput& in, double peak,
                      unsigned rank, double target, bool draw) {
    if (!threadIdx.x) {
        st.sum = st.prefix;
        st.index = limit;
        for (unsigned i=0; i<st.size; ++i) {
            st.sum += st.weights[i];
            if (reached(rank,target,draw,st.before+i+1,st.sum)) {
                st.index = i;
                break;
            }
        }
    }
    __syncthreads();
    if (st.index != limit && (rank ? rank>st.before : target>st.prefix)) return;
    select(st,in,peak,rank,target,draw);
    if (!threadIdx.x) {
        st.sum = st.prefix;
        for (unsigned i=0; i<st.size; ++i) {
            st.sum += st.weights[i];
            st.index = i;
            if (reached(rank,target,draw,st.before+i+1,st.sum)) break;
        }
    }
    __syncthreads();
}
__global__ void finish(const SampleInput* inputs, const SampleBuffers* buffers,
                       SampleOutput* out, SampleStatus* status, unsigned n) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    const auto& in = inputs[r];
    auto b = buffers[r];
    const auto& p = in.params;
    auto code = check(in,b);
    if (code != SampleStatus::Ok) {
        if (!t) status[r] = code;
        return;
    }
    __shared__ State st;
    __shared__ unsigned error;
    auto* a = parts(b,n);
    unsigned bad;
    Item best;
    if (a) best = combine(a,n,bad);
    else {
        best = maximum(in,0,1,st.list,&error);
        bad = error;
    }
    if (bad || best.score == -INFINITY || (!p.temperature && !p.logprobs_requested && !p.logprobs_k)) {
        if (!t) {
            status[r] = bad ? SampleStatus::Numerical :
                best.score == -INFINITY ? SampleStatus::Empty : SampleStatus::Ok;
            if (!bad && best.score != -INFINITY) {
                out[r] = {{best.id,0},0,p.rng_offset};
            }
        }
        return;
    }
    bool same = true;
    if (a) {
        for (unsigned i=0; i<n; ++i) same &= a[i].uniform != 0;
        st.coarse[t] = merge(a,n,t);
    } else same = histogram(in,best.score,0,1,st.coarse);
    if (minimum(in) > 1) {
        if (!t) status[r] = SampleStatus::Empty;
        return;
    }
    if (same) {
        unsigned kept = p.temperature ? unsigned(ceil(double(p.top_p)*uniform_candidates(in))) : in.vocab;
        kept = max(1u,min(kept,in.vocab));
        unsigned k = min(kept,p.logprobs_k);
        float lp = p.logprobs_requested ? finite_logprob(-log(double(kept))) : 0.f;
        for (unsigned i=t; i<k; i+=256) b.top[i] = {i,lp};
        if (!t) {
            double u = (double(philox_word(p.rng_seed,p.rng_offset))+0.5)*0x1p-32;
            out[r] = {{p.temperature ? unsigned(u*kept) : best.id,lp},k,p.rng_offset+bool(p.temperature)};
            status[r] = SampleStatus::Ok;
        }
        return;
    }
    Workspace* w = a && (p.temperature || p.logprobs_k) ? compact(b,n) : nullptr;
    unsigned head = w ? w->used : 0;
    for (unsigned i=t; i<head; i+=256) st.list[i] = w->head[i];
    if (!t) {
        st.size = head;
        st.before = 0;
        st.prefix = 0;
    }
    order(st,head,best.score,temperature(in));
    unsigned count = 0;
    double mass = 0;
    for (unsigned i=0; i<bins; ++i) {
        count += st.coarse[i].count;
        mass += st.coarse[i].mass();
    }
    if (!count) {
        if (!t) status[r] = SampleStatus::Empty;
        return;
    }
    if (p.temperature && ((p.top_k && p.top_k<count) || count==head)) {
        if (p.top_k) count = min(count,p.top_k);
        query(st,in,best.score,count,0,false);
        mass = st.sum;
        __syncthreads();
    }
    if (p.temperature && p.top_p<1) {
        query(st,in,best.score,0,p.top_p*mass,false);
        count = st.before+st.index+1;
        mass = st.sum;
        __syncthreads();
    }
    unsigned k = min(count,p.logprobs_k);
    double log_mass = p.logprobs_requested ? log(mass) : 0;
    for (unsigned first=0; first<k;) {
        if (first<st.before || first>=st.before+st.size)
            select(st,in,best.score,first+1,0,false);
        unsigned end = min(k,st.before+st.size);
        for (unsigned i=first+t; i<end; i+=256) {
            Item v = st.list[i-st.before];
            b.top[i] = {v.id,finite_logprob((v.score-best.score)/temperature(in)-log_mass)};
        }
        first = end;
        __syncthreads();
    }
    double u = (double(philox_word(p.rng_seed,p.rng_offset))+0.5)*0x1p-32;
    if (!p.temperature) {
        if (!t) {
            out[r] = {{best.id,finite_logprob(-log_mass)},k,p.rng_offset};
            status[r] = SampleStatus::Ok;
        }
        return;
    }
    query(st,in,best.score,0,u*mass,true);
    if (!t) {
        Item v = st.list[st.index];
        float lp = p.logprobs_requested ? finite_logprob((v.score-best.score)/temperature(in)-log_mass) : 0.f;
        out[r] = {{v.id,lp},k,p.rng_offset+1};
        status[r] = SampleStatus::Ok;
    }
}
} // namespace parallel_sampling

cudaError_t launch_sample_parallel(const SampleInput* in, const SampleBuffers* b, SampleOutput* out,
                                   SampleStatus* status, unsigned rows, cudaStream_t stream) {
    using namespace parallel_sampling;
    if (!rows || rows>65535 || !in || !b || !out || !status) return cudaErrorInvalidValue;
    dim3 grid(sampling_parts(rows),rows);
    maxima<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    masses<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    collect<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    finish<<<rows,256,0,stream>>>(in,b,out,status,grid.x);
    return cudaGetLastError();
}
} // namespace hdlab
