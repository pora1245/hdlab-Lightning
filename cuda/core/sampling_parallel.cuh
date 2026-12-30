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
static_assert(sizeof(Part) <= 6400);
static_assert(sizeof(Workspace) <= 16640);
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
// Vectorize aligned rows without reading beyond short or sliced inputs.
// A null counts pointer identifies the no-penalty path in the driver.
template<class F>
__device__ inline void visit_scores(const SampleInput& in, unsigned part, unsigned n, F f, bool* bad = nullptr) {
    if (!in.counts && !(reinterpret_cast<uintptr_t>(in.logits)&15) && !(in.vocab&3)) {
        for (size_t j=part*256+threadIdx.x; j<in.vocab/4; j+=n*256) {
            float4 a = reinterpret_cast<const float4*>(in.logits)[j];
            float x[4] = {a.x,a.y,a.z,a.w};
            unsigned i = unsigned(j*4);
            unsigned mask = (in.grammar.words ? in.grammar.words[i/32] : ~0u) &
                            (in.lang_guard.words ? in.lang_guard.words[i/32] : ~0u);
            mask >>= i%32;
            #pragma unroll
            for (unsigned k=0;k<4;++k) {
                // Validate the original logit even if a mask excludes it.
                // Ordered <= accepts -Inf and rejects NaN and +Inf.
                if (bad) *bad |= !(x[k] <= FLT_MAX);
                f(i+k,(mask&(1u<<k)) ? x[k] : -INFINITY);
            }
        }
    } else {
        for (size_t i=part*256+threadIdx.x;i<in.vocab;i+=n*256) {
            if (bad && in.logits[i] != -INFINITY && !finite_float(in.logits[i])) *bad = true;
            else f(unsigned(i),score(in,i));
        }
    }
}
__device__ Item maximum(const SampleInput& in, unsigned part, unsigned n, Item* tmp, unsigned* bad) {
    Item best{-INFINITY,UINT32_MAX};
    // The vector path visits raw FP32 logits in increasing ID order.
    // Keep the first equal score, including its original sign bit. Only
    // penalized/scalar rows need double comparisons inside the loop.
    float peak = -INFINITY;
    bool invalid = false;
    visit_scores(in,part,n,[&](unsigned i, auto value) {
        if constexpr (sizeof(value) == sizeof(float)) {
            if (value > peak) {
                peak = value;
                best.id = i;
            }
        } else if (value != -INFINITY) {
            best = winner(best,{value,i});
        }
    },&invalid);
    if (peak != -INFINITY) best.score = peak;
    const int any_invalid = __syncthreads_or(invalid);
    if (!threadIdx.x) *bad = any_invalid;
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
// Keep the exact double comparison around the inclusive min-p boundary.
__device__ double min_log_weight(const SampleInput& in) {
    const double p = minimum(in);
    return p > 0 ? log(p) - 1e-6 : -INFINITY;
}
__device__ unsigned bucket(double scaled) {
    return unsigned(fmin(255.,-scaled*16.));
}
// Only the top-p cutoff depends on the discarded tail. A bounded
// estimate can certify that cutoff without changing any retained weight.
__device__ bool bounded_tail(const SampleInput& in) {
    auto& p = in.params;
    return in.vocab==202048 && !in.counts && !p.top_k && !p.min_p &&
           !p.logprobs_requested && p.temperature>=0.25f && p.temperature<=2.f &&
           p.top_p>=0.1f && p.top_p<=0.99f;
}
constexpr double tail_margin = 0.000002;
__device__ bool histogram(const SampleInput& in, double peak, unsigned part, unsigned n, Bin* h, bool bounded=false) {
    bool same = true;
    // Sharp distributions put most of the vocabulary in the overflow
    // bin. Combine those contributions locally before touching shared memory.
    Bin tail{};
    h[threadIdx.x] = {};
    __syncthreads();
    const double temp = temperature(in);
    const double cutoff = min_log_weight(in);
    visit_scores(in,part,n,[&](unsigned, double s) {
        same &= s == peak;
        if (s == -INFINITY) return;
        if (bounded && peak-s >= 16*temp) {
            // Only the overflow bucket is approximate. For d <= -16
            // its total mass is <= 202048 exp(-16) < .023. Float
            // subtraction, division and expf over [-64,-16] introduce
            // < 2e-5 relative error. Below -64 the entire row contributes
            // < 4e-23. Rounding each term to 2^-54 adds < 6e-12.
            float d = (float(s)-float(peak))/float(temp);
            U64 x = U64(__float2uint_rn(expf(d)*0x1p54f)) << 9;
            tail.hi += x>>32;
            tail.lo += x&0xffffffffULL;
            ++tail.count;
            return;
        }
        double d = (s-peak)/temp;
        if (d < cutoff) return;
        double w = exp(d);
        if (!kept_weight(in.params, w)) return;
        unsigned bin = bucket(d);
        if (bin == bins-1) {
            U64 x = __double2ull_rn(w*0x1p63);
            tail.hi += x>>32;
            tail.lo += x&0xffffffffULL;
            ++tail.count;
        } else h[bin].add(w);
    });
    // Reduce the overflow bin exactly in integer limbs, one atomic per warp.
    for (int d=16;d;d/=2) {
        tail.hi += __shfl_down_sync(~0u,tail.hi,d);
        tail.lo += __shfl_down_sync(~0u,tail.lo,d);
        tail.count += __shfl_down_sync(~0u,tail.count,d);
    }
    if (!(threadIdx.x&31) && tail.count) {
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
    bool same = histogram(in,best.score,blockIdx.x,n,h,compact(buffers[r],n) && bounded_tail(in));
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
            unsigned all = 0;
            for (unsigned i=0; i<bins; ++i) {
                target += hist[i].mass();
                all += hist[i].count;
            }
            // Keep complete small distributions for finish's exact mass
            // recomputation. A larger nucleus only needs its boundary bin.
            target *= (in.proposal && (all<=limit || p.top_p==1)) ? 1. : p.top_p<1 ? double(p.top_p)
                : (double(philox_word(p.rng_seed,p.rng_offset))+0.5)*0x1p-32;
        }
        if (bounded_tail(in)) target += tail_margin;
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
    // Never collect approximate weights, even on small masked rows.
    if (!t && bounded_tail(in) && end==bins) end = bins-1;
    __syncthreads();
    if (!end) return;
    const double temp = temperature(in);
    // end * temperature / 16 is exact for a float temperature and an
    // eight-bit bin index. Keep the division for rounding at the boundary.
    const double cutoff = min_log_weight(in);
    const double gap = end < bins ? double(end)*temp*0.0625 : INFINITY;
    visit_scores(in,blockIdx.x,n,[&](unsigned i, double s) {
        if (best.score-s >= gap) return;
        double d = (s-best.score)/temp;
        if (d < cutoff || bucket(d)>=end || !kept_weight(in.params,exp(d))) return;
        unsigned active = __activemask();
        unsigned lane = threadIdx.x&31;
        unsigned start = 0;
        if (int(lane)==__ffs(active)-1) start = atomicAdd(&w->used,unsigned(__popc(active)));
        start = __shfl_sync(active,start,__ffs(active)-1);
        w->head[start+__popc(active&((1u<<lane)-1))] = {s,i};
    });
}

// Descending IEEE score (canonicalize signed zero), then ascending token.
// A large bin needs at most twelve byte refinements, even for uniform rows.
__device__ U64 key(double s) {
    U64 u = s == 0 ? 0 : __double_as_longlong(s);
    return u>>63 ? u : ~(u ^ (1ULL<<63));
}
// The last kept item encodes top-k/nucleus membership including tie breaks.
struct Residual {
    const DraftProposal* q;
    Item last;
    double mass;
    __device__ double weight(Item v, double w) const {
        return winner(v,last).id == v.id ? q->residual(v.id,w/mass) : 0.;
    }
};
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
                       unsigned rank, double target, bool draw, const Residual* residual = nullptr) {
    unsigned t = threadIdx.x;
    __syncthreads(); // All warps have finished consulting the previous window.
    if (!t) {
        st.before = 0;
        st.prefix = 0;
    }
    __syncthreads();
    locate(st,st.coarse,rank,target,draw);
    unsigned group = st.group;
    const double cutoff = min_log_weight(in);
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
            if (d < cutoff || bucket(d)!=group) continue;
            double w = exp(d);
            if (!kept_weight(in.params, w)) continue;
            if (residual) {
                w = residual->weight({s,unsigned(i)},w);
                if (!w) continue;
            }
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
    if (residual) {
        for (unsigned i=t; i<st.size; i+=256)
            st.weights[i] = residual->weight(st.list[i],st.weights[i]);
        __syncthreads();
    }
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
    if (same && !(p.temperature && in.proposal)) {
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
    if (w && bounded_tail(in) && st.coarse[bins-1].count) {
        // Require both ends of the error interval to select the same
        // exact prefix. Otherwise recompute v4's full FP64 histogram.
        // The margin also covers fixed-point rounding and summation.
        if (!t) {
            double prefix = 0;
            st.used = 0;
            double threshold = p.top_p*mass;
            for (unsigned i=0;i<head;++i) {
                double next = prefix+st.weights[i];
                if (next>=threshold-tail_margin) {
                    st.used = next>=threshold+tail_margin;
                    break;
                }
                prefix = next;
            }
        }
        __syncthreads();
        if (!st.used) {
            histogram(in,best.score,0,1,st.coarse);
            count = 0;
            mass = 0;
            for (unsigned i=0;i<bins;++i) {
                count += st.coarse[i].count;
                mass += st.coarse[i].mass();
            }
        }
    }
    const unsigned unfiltered = count;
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
    double log_mass = (p.logprobs_requested || (p.temperature && in.proposal)) ? log(mass) : 0;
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
    if (!p.temperature) {
        if (!t) {
            out[r] = {{best.id,finite_logprob(-log_mass)},k,p.rng_offset};
            status[r] = SampleStatus::Ok;
        }
        return;
    }
    const auto rng = philox_pair(p.rng_seed,p.rng_offset);
    if (const auto* q = in.proposal) {
        Item last{-INFINITY,UINT32_MAX};
        if (count < unfiltered) {
            query(st,in,best.score,count,0,false);
            last = st.list[st.index];
            __syncthreads();
        }
        const unsigned x = unsigned(q->chosen_id);
        const Item proposed{score(in,x),x};
        const double scaled = (proposed.score-best.score)/temperature(in);
        const double wx = exp(scaled);
        if (winner(proposed,last).id == x && kept_weight(p,wx) &&
            q->accepts(wx/mass,uniform_word(rng.x))) {
            if (!t) {
                out[r] = {{x,finite_logprob(scaled-log_mass)},k,p.rng_offset+1};
                status[r] = SampleStatus::Ok;
            }
            return;
        }

        // A complete sorted nucleus needs no further vocabulary reads.
        // Preserve v4's fixed-point bin sums and within-bin CDF order.
        if (!st.before && count <= st.size) {
            st.coarse[t] = {};
            __syncthreads();
            for (unsigned i=t;i<count;i+=256) {
                auto item = st.list[i];
                double v = q->residual(item.id,st.weights[i]/mass);
                st.weights[i] = v;
                if (v) st.coarse[bucket((item.score-best.score)/temperature(in))].add(v);
            }
            __syncthreads();
            double z = 0;
            for (unsigned i=0;i<bins;++i) z += st.coarse[i].mass();
            if (z > 1e-15) {
                double target = uniform_word(rng.y)*z;
                if (!t) {
                    st.before = 0;
                    st.prefix = 0;
                }
                __syncthreads();
                locate(st,st.coarse,0,target,true);
                if (!t) {
                    double sum = st.prefix;
                    for (unsigned i=0;i<count;++i) {
                        auto v = st.list[i];
                        if (!st.weights[i] || bucket((v.score-best.score)/temperature(in))!=st.group) continue;
                        st.index = i;
                        sum += st.weights[i];
                        if (sum>target) break;
                    }
                    auto v = st.list[st.index];
                    out[r] = {{v.id,finite_logprob((v.score-best.score)/temperature(in)-log_mass)},k,p.rng_offset+1};
                    status[r] = SampleStatus::Ok;
                }
                return;
            }
        }
        // Wide rejected rows hand off to all CTAs. At this point the
        // collected head and the original Part histograms are dead.
        if (w) {
            if (!t) {
                w->head[0] = last;
                w->head[1] = {mass,count};
                w->head[2] = {best.score,best.id};
                w->head[3] = {log_mass,k};
                w->used = UINT32_MAX;
            }
            return;
        }
        const Residual residual{q,last,mass};
        const double cutoff = min_log_weight(in);
        __syncthreads(); // All lanes must finish reading the original bins.
        st.coarse[t] = {};
        __syncthreads();
        for (size_t i=t; i<in.vocab; i+=256) {
            const double s = score(in,i);
            const double d = (s-best.score)/temperature(in);
            if (d < cutoff) continue;
            const double w = exp(d);
            if (!kept_weight(p,w)) continue;
            const double v = residual.weight({s,unsigned(i)},w);
            if (v) st.coarse[bucket(d)].add(v);
        }
        __syncthreads();
        double z = 0;
        for (unsigned i=0; i<bins; ++i) z += st.coarse[i].mass();
        __syncthreads();
        if (z <= 1e-15) {
            Item fallback{-INFINITY,UINT32_MAX};
            for (size_t i=t; i<in.vocab; i+=256)
                if (i != x) fallback = winner(fallback,{score(in,i),unsigned(i)});
            fallback = reduce(fallback,st.list);
            if (!t) {
                st.index = 0;
                st.list[0] = count == 1 ? best : fallback;
            }
            __syncthreads();
        } else {
            const double target = uniform_word(rng.y)*z;
            select(st,in,best.score,0,target,true,&residual);
            if (!t) {
                double sum = st.prefix;
                for (unsigned i=0; i<st.size; ++i) {
                    sum += st.weights[i];
                    st.index = i;
                    if (sum > target) break;
                }
            }
            __syncthreads();
        }
    } else query(st,in,best.score,0,uniform_word(rng.x)*mass,true);
    if (!t) {
        Item v = st.list[st.index];
        float lp = (in.proposal || p.logprobs_requested) ? finite_logprob((v.score-best.score)/temperature(in)-log_mass) : 0.f;
        out[r] = {{v.id,lp},k,p.rng_offset+1};
        status[r] = SampleStatus::Ok;
    }
}
// The sentinel is written only after finish has validated the proposal.
// Invalid rows never initialize their workspace, so recheck before use.
template<bool Merge>
__global__ void residual_parts(const SampleInput* inputs, const SampleBuffers* buffers,
                               SampleOutput* out, SampleStatus* status, unsigned n) {
    unsigned r = blockIdx.y, t = threadIdx.x;
    const auto& in = inputs[r];
    if (!in.params.temperature || !in.proposal || check(in,buffers[r])!=SampleStatus::Ok) return;
    auto* w = compact(buffers[r],n);
    if (!w || w->used!=UINT32_MAX) return;
    auto* a = parts(buffers[r],n);
    const Residual residual{in.proposal,w->head[0],w->head[1].score};
    const Item best = w->head[2];
    const auto& p = in.params;
    if constexpr (!Merge) {
        __shared__ Bin hist[bins];
        hist[t] = {};
        __syncthreads();
        const double cutoff = min_log_weight(in);
        visit_scores(in,blockIdx.x,n,[&](unsigned i,double s) {
            if (s == -INFINITY || winner({s,i},residual.last).id!=i) return;
            double d = (s-best.score)/temperature(in);
            if (d < cutoff) return;
            double weight = exp(d);
            if (!kept_weight(p,weight)) return;
            double v = residual.q->residual(i,weight/residual.mass);
            if (v) hist[bucket(d)].add(v);
        });
        __syncthreads();
        a[blockIdx.x].hist[t] = hist[t];
    } else {
        __shared__ State st;
        st.coarse[t] = merge(a,n,t);
        __syncthreads();
        double z = 0;
        for (unsigned i=0;i<bins;++i) z += st.coarse[i].mass();
        Item v{-INFINITY,UINT32_MAX};
        if (z<=1e-15) {
            for (size_t i=t;i<in.vocab;i+=256)
                if (i!=unsigned(residual.q->chosen_id)) v = winner(v,{score(in,i),unsigned(i)});
            v = reduce(v,st.list);
            if (w->head[1].id==1) v = best;
        } else {
            double target = uniform_word(philox_pair(p.rng_seed,p.rng_offset).y)*z;
            select(st,in,best.score,0,target,true,&residual);
            if (!t) {
                double sum = st.prefix;
                for (unsigned i=0;i<st.size;++i) {
                    v = st.list[i];
                    sum += st.weights[i];
                    if (sum>target) break;
                }
            }
        }
        if (!t) {
            float lp = finite_logprob((v.score-best.score)/temperature(in)-w->head[3].score);
            out[r] = {{v.id,lp},w->head[3].id,p.rng_offset+1};
            status[r] = SampleStatus::Ok;
        }
    }
}
} // namespace parallel_sampling

cudaError_t launch_sample_parallel(const SampleInput* in, const SampleBuffers* b, SampleOutput* out,
                                   SampleStatus* status, unsigned rows, cudaStream_t stream, bool has_proposal,
                                   unsigned sms) {
    using namespace parallel_sampling;
    if (!rows || rows>65535 || !in || !b || !out || !status) return cudaErrorInvalidValue;
    dim3 grid(sampling_parts(rows,sms),rows);
    maxima<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    masses<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    collect<<<grid,256,0,stream>>>(in,b);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    finish<<<rows,256,0,stream>>>(in,b,out,status,grid.x);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    if (!has_proposal) return cudaSuccess;
    residual_parts<false><<<grid,256,0,stream>>>(in,b,out,status,grid.x);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    residual_parts<true><<<dim3(1,rows),256,0,stream>>>(in,b,out,status,grid.x);
    return cudaGetLastError();
}
} // namespace hdlab
