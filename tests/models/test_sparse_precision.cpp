// Standalone CPU pre-mortem for attention_parity<QsaPage>.
// g++ -std=c++20 -O3 -march=native -ffp-contract=off -fopenmp -Iinclude -Icuda tests/models/test_sparse_precision.cpp
#include "models/qwen38_fn/qwen38_descriptor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::qwen38;
constexpr int D = head_dim, N = index_top_k*pool_ratio, H = q_heads;
using Plane = quant::rht_kv::Planes<D,N+64>;
static Plane keys[2], values[2];
using Vec = std::array<float,D>;

static Vec reference(const Vec& q,const Plane& k,const Plane& v,const int* tokens,int count) {
    Vec acc[16]{}, out{};
    float peak[16], mass[16]{};
    std::fill_n(peak,16,-INFINITY);
    for (int t = 0; t < count; ++t) {
        const int i = tokens[t], s = t%16;
        float part[16]{};
        for (int j = 0; j < 16; ++j)
            for (int l = 0; l < 16; ++l)
                part[l] += q[l*16+j]*(k.data[i][l*16+j]*k.scale[i]);
        for (int step = 8; step; step /= 2)
            for (int l = 0; l < step; ++l) part[l] += part[l+step];
        const float score = part[0]/16, next = std::max(peak[s],score);
        const float a = expf(peak[s]-next), b = expf(score-next);
        for (int j = 0; j < D; ++j) acc[s][j] = acc[s][j]*a+b*(v.data[i][j]*v.scale[i]);
        peak[s] = next;
        mass[s] = mass[s]*a+b;
    }
    float maximum = -INFINITY, sum = 0;
    for (int s = 0; s < 16; ++s) {
        const float next = std::max(maximum,peak[s]), a = expf(maximum-next), b = expf(peak[s]-next);
        for (int j = 0; j < D; ++j) out[j] = out[j]*a+b*acc[s][j];
        sum = sum*a+b*mass[s];
        maximum = next;
    }
    for (auto& x : out) x /= sum;
    return out;
}

enum Mode { Ref, Q8, P8, Both, Residual, Modes };
static Vec simulate(Mode mode,const Vec& q,const Plane& k,const Plane& v,const int* tokens,int count) {
    Vec out{};
    float maximum = -INFINITY, mass[8]{}, qs;
    float peak = 0;
    for (float x : q) peak = std::max(peak,std::abs(x));
    qs = peak ? peak/127 : 1.f;
    int high[D], low[D];
    for (int j = 0; j < D; ++j) {
        const float z = mode == Residual ? q[j]*(1.f/qs) : q[j]*127/(peak ? peak : 1.f);
        high[j] = int(rintf(z));
        low[j] = int(rintf((z-high[j])*254));
    }
    for (int base = 0; base < count; base += 64) {
        const int n = std::min(count-base,64);
        float p[64]{}, next = maximum, vmax = 0, pmax = 0;
        for (int t = 0; t < n; ++t) {
            const int i = tokens[base+t];
            int hi = 0, lo = 0;
            float dot = 0;
            for (int j = 0; j < D; ++j) {
                hi += high[j]*k.data[i][j];
                lo += low[j]*k.data[i][j];
                if (mode == P8) dot += q[j]*(k.data[i][j]*k.scale[i]);
            }
            p[t] = mode == P8 ? dot/16 : (mode == Residual ? (hi*254+lo)*(qs*(1.f/254)) : hi*qs)*(k.scale[i]/16);
            next = std::max(next,p[t]);
            vmax = std::max(vmax,v.scale[i]);
        }
        const float alpha = expf(maximum-next);
        maximum = next;
        for (int t = 0; t < n; ++t) p[t] = expf(p[t]-next);
        for (int w = 0; w < 8; ++w) {
            auto* x = p+8*w;
            mass[w] = mass[w]*alpha+(((x[0]+x[1])+(x[4]+x[5]))+((x[2]+x[3])+(x[6]+x[7])));
        }
        for (int t = 0; t < n; ++t) {
            p[t] *= v.scale[tokens[base+t]];
            pmax = std::max(pmax,p[t]);
        }
        for (auto& x : out) x *= alpha;
        const float ps = mode == Residual ? vmax*(1.f/255) : pmax/255;
        for (int half = 0; half < n; half += 32) {
            int hi[D]{}, lo[D]{};
            for (int t = half; t < std::min(n,half+32); ++t) {
                const auto* y = v.data[tokens[base+t]];
                const float z = mode == Residual ? p[t]*(1.f/ps) : pmax ? p[t]*255/pmax : 0.f;
                const int a = int(rintf(z)), b = int(rintf((z-a)*254));
                for (int j = 0; j < D; ++j) {
                    if (mode == Q8) out[j] += p[t]*y[j];
                    else {
                        hi[j] += a*y[j];
                        lo[j] += b*y[j];
                    }
                }
            }
            if (mode != Q8)
                for (int j = 0; j < D; ++j)
                    out[j] += mode == Residual ? (hi[j]*254+lo[j])*(ps*(1.f/254)) : hi[j]*ps;
        }
    }
    float sum = 0;
    for (float x : mass) sum += x;
    for (auto& x : out) x *= 1.f/sum;
    return out;
}

int main() {
    std::mt19937 rng(0x3810);
    // Number of sample() calls preceding attention_parity in the production
    // test at fa9c8f2. The other mt19937 in Packed has independent state.
    rng.discard(179364723);
    auto sample = [&] { return std::uniform_real_distribution<float>(-1,1)(rng); };
    std::vector<Vec> q(512*H), gate(q.size());
    for (auto* buf : {&q,&gate}) for (auto& row : *buf) std::generate(row.begin(),row.end(),sample);
    for (int t = 0; t < N+64; ++t) {
        for (auto* planes : {keys,values}) for (int h = 0; h < 2; ++h) {
            Vec row;
            std::generate(row.begin(),row.end(),sample);
            if (!planes[h].store(t,row.data())) return 1;
        }
        rng.discard(index_dim);
    }
    bool pass = true;
    // Q16 uses a different GPU kernel. Replay its window and offset inputs
    // here as additional stress cases for the proposed sparse arithmetic.
    enum Layout { Regular, Window, Offset, Stress };
    struct Case { int len, rows; Layout layout; };
    for (auto [len,rows,layout] : {
            Case{64,512,Regular}, Case{512,512,Regular}, Case{16384,512,Regular},
            Case{65536,512,Regular}, Case{16384,65,Window}, Case{65536,65,Window},
            Case{N+10,17,Offset}, Case{16393,17,Offset}, Case{98304,17,Offset},
            Case{16384,16,Stress}}) {
        // Last run uses 32x Q and V amplitudes from 1/4096 to 1.
        const bool stress = layout == Stress;
        const bool shifted = layout == Window || layout == Offset;
        if (stress) for (auto& v : values)
            for (int t = 0; t < N+64; ++t) v.scale[t] *= std::ldexp(1.f,t%13-12);
        const int heads = rows*H;
        std::vector<std::array<Vec,Modes>> result(heads);
#pragma omp parallel for
        for (int h = 0; h < heads; ++h) {
            const int r = h/H, kv = h%H/12, idx = h+(shifted ? 11*H : 0);
            const int end = shifted ? len-rows+r+1 : len-(len>N ? r%32 : 0);
            const int pools = end/4, count = std::min(end,N+end%4);
            int tokens[N+4];
            for (int t = 0; t < count; ++t) {
                const int j = t/4;
                if (shifted) {
                    int g = j;
                    if (j == N/4) g = pools;
                    else if (layout == Window) {
                        const int i = (j*37+r)%(N/4);
                        g = r < 16 || r%5 == 0 ? pools-N/4+i : (i*(pools/(N/4))+r%3)%pools;
                    } else if (pools > N/4 && j >= N/8) g = pools-N/4+j;
                    const int token = g*4+t%4;
                    tokens[t] = (token+64*(token/N))%N;
                } else {
                    const bool replace = end>N && r%2 && j == (r%4 == 1 ? 4*(r/2) : N/4-1);
                    tokens[t] = t>=N ? end%64-end%4+t : replace ? N+t%4 : t;
                }
            }
            auto query = q[idx];
            if (stress) for (auto& x : query) x *= 32;
            quant::rht_kv::rotate<D>(query.data());
            for (int m = 0; m < Modes; ++m) {
                auto& y = result[h][m];
                y = m == Ref ? reference(query,keys[kv],values[kv],tokens,count) :
                    simulate(Mode(m),query,keys[kv],values[kv],tokens,count);
                quant::rht_kv::inverse<D>(y.data());
                for (int j = 0; j < D; ++j) y[j] *= 1.f/(1.f+expf(-gate[idx][j]));
            }
        }
        for (int m = 1; m < Modes; ++m) {
            double rr = 0, gg = 0, rg = 0, peak = 0, err = 0;
            for (auto& row : result) for (int j = 0; j < D; ++j) {
                const double x = row[Ref][j], y = row[m][j];
                rr += x*x;
                gg += y*y;
                rg += x*y;
                peak = std::max(peak,std::abs(x));
                err = std::max(err,std::abs(x-y));
            }
            const double cos = rg/std::sqrt(rr*gg);
            constexpr const char* names[] = {"FP32","Q8","P8","Both","Residual"};
            constexpr const char* layouts[] = {"Regular","Window","Offset","Stress"};
            std::printf("%s %d %s abs=%.9g rel=%.9g cos=%.12f\n",
                        layouts[layout],len,names[m],err,err/peak,cos);
            if (m == Residual) pass &= err < .0005 && err/peak <= .002 && cos >= .999998;
        }
    }
    return !pass;
}
