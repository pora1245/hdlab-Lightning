#include "models/qwen38_fn/qwen38_prefill_layout.hpp"
#include "quant/bf16/bf16.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace hdlab::qwen38::prefill_layout;

// Finite inputs including BF16 half-way cases. Scalar FP32 is a stand-in
// for the common MMA operation, not an emulator of tensor-core rounding.
float bf16(float v) {
    auto u = std::bit_cast<uint32_t>(v);
    unsigned high = u>>16, low = u&65535;
    if (low > 32768 || (low == 32768 && (high&1))) ++high;
    return std::bit_cast<float>(high<<16);
}

// Model the address lanes of ldmatrix.x2/x4 and the scalar operand
// coordinates used before tiling. Both score and HC K16 use this mapping.
void check_mma_fragments() {
    // W8A16 decodes a quartet of words per K16. Simulate the two
    // shuffles and byte_perm before conversion to the BF16 MMA operand.
    for (unsigned chunks : {2u,4u}) {
        unsigned sm[16][64]{};
        for (unsigned r=0;r<16;++r)
            for (unsigned k=0;k<16*chunks;++k)
                sm[r][k^((r/(8/chunks)%chunks)*16)]=64*r+k;
        for (unsigned p=0;p<chunks;++p) {
            unsigned banks=0;
            for (unsigned lane=0;lane<32;++lane) {
                const unsigned g=lane/4,l=lane%4;
                const unsigned base=16*(p^(g/(8/chunks)));
                banks|=1u<<((g*chunks*4+base/4+l)%32);
                for (unsigned half=0;half<2;++half) {
                    const unsigned provider=2*half+l/2;
                    const unsigned selector=l%2 ? 0x7632 : 0x5410;
                    for (unsigned i=0;i<2;++i) {
                        unsigned byte=(selector>>(4*(2*half+i)))&3;
                        assert(sm[g][base+4*provider+byte]==64*g+16*p+8*half+2*l+i);
                    }
                }
            }
            assert(banks==0xffffffffu);
        }
        if (chunks!=4) continue;
        // K32 uses x4 for A and x2 for B. Every lane receives four
        // contiguous bytes in each register, with K halves 16 bytes apart.
        for (unsigned matrices : {2u,4u})
            for (unsigned m=0;m<matrices;++m)
                for (unsigned lane=0;lane<32;++lane) {
                    unsigned provider=m*8+lane/4;
                    unsigned r=provider%(4*matrices);
                    unsigned chunk=(provider/(4*matrices))%2;
                    unsigned off=16*(chunk^((provider/2)%4))+4*(lane%4);
                    assert(sm[r][off]==64*(lane/4+8*(m%(matrices/2)))+
                           16*(m/(matrices/2))+4*(lane%4));
                }
    }

    // HC B fragments arrive as two consecutive K halves per token group.
    for (unsigned matrix = 0; matrix < 4; ++matrix)
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned provider = matrix*8+lane/4;
            assert(provider%8+8*(provider/16) == lane/4+8*(matrix/2));
            assert((provider/8)%2 == matrix%2);
        }
    for (unsigned stride : {68u,164u}) {
        unsigned banks = 0;
        for (unsigned lane = 0; lane < 32; ++lane)
            banks |= 1u<<((token(lane,0,0)*stride+column(lane,0))%32);
        assert(banks == 0xffffffffu);
    }
    for (unsigned width : {32u,64u}) {
        unsigned sm[16][64]{};
        for (unsigned r = 0; r < 16; ++r)
            for (unsigned j = 0; j < width; ++j)
                sm[r][j^((r&7)*4)] = r*width+j;
        for (unsigned k = 0; k < width; k += 8) {
            for (unsigned matrices : {2u,4u}) {
                for (unsigned m = 0; m < matrices; ++m) {
                    unsigned banks = 0;
                    for (unsigned lane = 0; lane < 32; ++lane) {
                        const unsigned provider = 8*m+lane/4;
                        const unsigned r = provider%(matrices*4);
                        const unsigned j = (k+4*(provider/(matrices*4)))^((provider&7)*4);
                        const unsigned row = lane/4+(matrices == 4 ? 8*(m%2) : 0);
                        const unsigned col = k+4*(m/(matrices/2))+lane%4;
                        assert(sm[r][j+lane%4] == row*width+col);
                        banks |= 1u<<((j+lane%4)%32);
                    }
                    assert(banks == 0xffffffffu);
                }
            }
        }
    }
}

// Check packed tile prefixes against a stable full sort. Include the
// 65,536-group boundary where keeping cumulative counts in 16 bits fails.
void check_selection(unsigned n,unsigned limit,unsigned bins) {
    std::vector<unsigned> score(n), ref(n), got(limit,n);
    std::iota(ref.begin(),ref.end(),0);
    std::mt19937 rng(n+bins);
    for (auto& v : score) v = rng()%bins;
    std::stable_sort(ref.begin(),ref.end(),[&](auto i,auto j) { return score[i] > score[j]; });
    ref.resize(limit);
    const unsigned threshold = score[ref.back()];
    const unsigned quota = std::count_if(ref.begin(),ref.end(),[&](auto i) { return score[i] == threshold; });
    std::sort(ref.begin(),ref.end());
    unsigned ties = 0, greater = 0;
    for (unsigned base = 0; base < n; base += 256) {
        unsigned tile = 0;
        for (unsigned i = base; i < std::min(n,base+256); ++i) {
            const unsigned rank = ties+(tile&65535);
            const unsigned offset = greater+(tile>>16)+std::min(rank,quota);
            if (score[i] > threshold || (score[i] == threshold && rank < quota)) {
                assert(offset < limit && got[offset] == n);
                got[offset] = i;
            }
            tile += (score[i] == threshold)+((score[i] > threshold)<<16);
        }
        ties += tile&65535;
        greater += tile>>16;
        if (greater+std::min(ties,quota) == limit) break;
    }
    assert(got == ref);
}

void check_prefill_reductions() {
    // Two 2560-float streams per pass. A thread must still accumulate
    // exactly its five consecutive inject iterations in the original order.
    for (unsigned tid = 0; tid < 256; ++tid) {
        unsigned iteration = 0;
        for (unsigned base : {0u,2u}) {
            for (unsigned i = 0; i < 3; ++i) {
                const unsigned c = (base+i)*2048+8*tid;
                const unsigned local = c-base*2560;
                if (local < 5120) {
                    assert(local+8 <= 5120 && c == iteration*2048+8*tid);
                    ++iteration;
                }
            }
        }
        assert(iteration == 5);
    }

    // Each four-lane GQA group gathers eight distinct warp maxima.
    unsigned visits[128]{};
    for (unsigned half = 0; half < 2; ++half)
        for (unsigned r = 0; r < 2; ++r) {
            unsigned banks = 0;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned h = lane/4+8*r, w = lane%4+4*half;
                const unsigned i = 64*(w/4)+4*h+w%4;
                assert(i < 128 && ++visits[i] == 1);
                banks |= 1u<<(i%32);
            }
            assert(banks == 0xffffffffu);
        }
}

void check_transpose() {
    unsigned scratch[16*40]{};
    for (unsigned p = 0; p < 4; ++p)
        for (unsigned i = 0; i < 4; ++i) {
            unsigned banks = 0;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned r = token(lane,p,i), c = column(lane,i);
                const unsigned dst = pair_offset(r&~1u)+16*(i%2)+c;
                assert(dst < 16*40 && !scratch[dst]);
                scratch[dst] = r*16+c+1;
                banks |= 1u << (dst%32);
            }
            assert(banks == 0xffffffffu);
        }
    for (unsigned r = 0; r < 32; r += 2) {
        unsigned banks = 0;
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned src = pair_offset(r+j/16)+j%16;
            assert(scratch[src] == r*16+j+1);
            banks |= 1u << (src%32);
        }
        assert(banks == 0xffffffffu);
    }
}

// Scatter four features per lane into the first half of the GU workspace,
// then compare packet loads and weighted FP32 accumulation to scalar RNE.
void check_down_buffer() {
    using namespace hdlab::quant;
    constexpr unsigned width = 256, fanout = 10, rows = 33, count = rows*fanout*width;
    std::mt19937 rng(55);
    std::vector<float> values(count);
    for (auto& x : values) x = float(int(rng()%65537)-32768)/32768;
    std::vector<uint32_t> words(count,0xdeadbeef);
    for (unsigned slot = rows*fanout; slot-- > 0;)
        for (unsigned chunk = 0; chunk < width/128; ++chunk)
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned packet = (slot*width+chunk*128)/4+lane;
                for (unsigned i = 0; i < 2; ++i) {
                    const float* v = values.data()+4*packet+2*i;
                    words.at(2*packet+i) = to_bf16(v[0]) | (uint32_t(to_bf16(v[1]))<<16);
                }
            }
    assert(std::all_of(words.begin()+count/2,words.end(),[](auto w) { return w == 0xdeadbeef; }));
    double xx = 0, yy = 0, xy = 0;
    for (unsigned r = 0; r < rows; ++r) for (unsigned j = 0; j < width; ++j) {
        float x = 0, y = 0, expected = 0;
        for (unsigned k = 0; k < fanout; ++k) {
            const unsigned idx = (r*fanout+k)*width+j;
            const float weight = float(k+1)/55;
            const auto bits = words[idx/2];
            x += weight*values[idx];
            expected += weight*bf16(values[idx]);
            y += weight*as_float(j%2 ? bits & 0xffff0000u : bits<<16);
        }
        assert(std::isfinite(y) && y == expected);
        xx += x*x;
        yy += y*y;
        xy += x*y;
    }
    const double cosine = xy/std::sqrt(xx*yy);
    assert(cosine >= 0.99998);
    std::printf("BF16 Down scatter and FP32 combine cosine %.9f\n",cosine);
}

void check_grouped_tiles() {
    for (unsigned nx : {2u,4u,5u,20u,40u,81u})
        for (unsigned ny = 1; ny <= 129; ++ny) {
            std::vector<unsigned> visits(nx*ny);
            for (unsigned y = 0; y < ny; ++y)
                for (unsigned x = 0; x < nx; ++x) {
                    const auto tile = grouped_tile(x,y,nx,ny);
                    assert(tile.col < nx && tile.row < ny && tile.row/8 == y/8);
                    assert(++visits[tile.row*nx+tile.col] == 1);
                    if (y/8 < ny/8) assert(tile.row%8 == (y*nx+x)%8);
                    else assert(tile.row == y && tile.col == x);
                }
        }
}

// Check the full-tile loaders, both warp halves and the padded SwiGLU
// epilogue. Use distinct coordinate tags so a permutation cannot pass.
void check_full_prefill(unsigned rows,unsigned tokens) {
    const unsigned chunks = rows == 64 ? 4 : 2, threads = tokens*8/chunks;
    assert(threads <= rows*4);
    std::vector<unsigned> packed(tokens*32), seen(tokens*rows);
    for (unsigned tid = 0; tid < threads; ++tid)
        for (unsigned i = 0; i < chunks; ++i) {
            const unsigned r = tid/8+i*(threads/8), j = tid%8;
            const unsigned dst = 8*chunk(r,j/2)+4*(j%2);
            for (unsigned z = 0; z < 4; ++z)
                packed.at(32*r+dst+z) = 1+32*r+4*j+z;
        }
    for (unsigned warp = 0; warp < rows/8; ++warp) {
        const unsigned wn = warp%2*(tokens/2), wm = warp/2*16;
        std::vector<unsigned> y(tokens/2*20);
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned p = 0; p < tokens/16; ++p)
                for (unsigned z = 0; z < 4; ++z) {
                    const unsigned t = token(lane,p,z), c = column(lane,z);
                    const unsigned r = wn+t;
                    for (unsigned k = 0; k < 32; ++k)
                        assert(packed.at(32*r+8*chunk(r%16,k/8)+k%8) == 1+32*r+k);
                    y.at(t*20+c) = 1+r*rows+wm+c;
                }
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned p = 0; p < tokens/16; ++p)
                for (unsigned z = 0; z < 4; ++z) {
                    const unsigned t = 8*p+lane/4, c = 4*(lane%4)+z;
                    const unsigned idx = (wn+t)*rows+wm+c;
                    assert(y.at(t*20+c) == 1+idx);
                    ++seen.at(idx);
                }
    }
    for (auto hits : seen) assert(hits == 1);
}

void check_tile(bool up) {
    const unsigned width = up ? 256 : 160, k = up ? 320 : 10240;
    std::mt19937 rng(k);
    std::vector<float> x(64*k), w(width*k), ref(width*64), got(width*64);
    for (auto& v : x) v = float(int(rng()%65537)-32768)/32768;
    auto rounded = x;
    for (auto& v : rounded) v = hdlab::quant::from_bf16(hdlab::quant::to_bf16(v));
    for (auto& v : w) v = bf16(float(int(rng()%65537)-32768)/32768);
    // Reference dot for each result of the old 64x64 projection.
    for (unsigned c = 0; c < width; ++c)
        for (unsigned r = 0; r < 64; ++r)
            for (unsigned j = 0; j < k; ++j)
                ref[r*width+c] += w[c*k+j]*rounded[r*k+j];

    std::vector<float> sm((width+64)*32);
    for (unsigned base = 0; base < k; base += 32) {
        for (unsigned r = 0; r < width+64; ++r)
            for (unsigned j = 0; j < 32; ++j)
                sm[r*32+8*chunk(r,j/8)+j%8] = r < width ?
                    w[r*k+base+j] : bf16(x[(r-width)*k+base+j]);
        for (unsigned tid = 0; tid < width*2; ++tid)
            for (unsigned p = 0; p < 8; ++p)
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned c = column(tid,i), r = token(tid,p,i);
                    assert(r < 64 && c < width);
                    for (unsigned s = 0; s < 2; ++s)
                        for (unsigned j = 0; j < 16; ++j) {
                            const unsigned q = 2*s+j/8;
                            const float a = sm[c*32+8*chunk(c%16,q)+j%8];
                            const float b = sm[(width+r)*32+8*chunk(r%16,q)+j%8];
                            got[r*width+c] += a*b;
                        }
                }
    }
    auto bits = [](float f) { return std::bit_cast<unsigned>(f); };
    for (unsigned i = 0; i < ref.size(); ++i) assert(bits(ref[i]) == bits(got[i]));
    if (!up) {
        // Compare ascending plane reduction with the unsplit scalar BF16 dot.
        for (unsigned splits : {2u,4u,8u,16u}) {
            const unsigned span = k/splits;
            double rr = 0, gg = 0, rg = 0, peak = 0, error = 0;
            for (unsigned i = 0; i < ref.size(); ++i) {
                float sum = 0;
                for (unsigned sp = 0; sp < splits; ++sp) {
                    float partial = 0;
                    for (unsigned j = sp*span; j < (sp+1)*span; ++j)
                        partial += w[(i%width)*k+j]*rounded[(i/width)*k+j];
                    sum += partial;
                }
                const double r = ref[i], g = sum;
                peak = std::max(peak,std::abs(r));
                error = std::max(error,std::abs(r-g));
                rr += r*r;
                gg += g*g;
                rg += r*g;
            }
            assert(error <= 0.002*peak && rg/std::sqrt(rr*gg) >= 0.999998);
        }
        return;
    }
    std::vector<float> gates(4*32*68);
    auto sigmoid = [](float f) { return 1.f/(1.f+std::exp(-f)); };
    for (unsigned half = 0; half < 2; ++half) {
        for (unsigned t = 0; t < 512; ++t)
            for (unsigned p = 0; p < 4; ++p)
                for (unsigned i = 0; i < 4; ++i)
                    gates[(t/128*32+token(t,p,i))*68+column(t%128,i)] =
                        sigmoid(got[token(t,4*half+p,i)*width+column(t,i)]);
        for (unsigned r = 0; r < 32; ++r)
            for (unsigned c = 0; c < 64; ++c) {
                float a = 0, b = 0;
                for (unsigned h = 0; h < 4; ++h) {
                    const unsigned j = (32*half+r)*width+64*h+c;
                    a += x[j]*sigmoid(ref[j]);
                    b += x[j]*gates[(32*h+r)*68+c];
                }
                assert(bits(.25f*a) == bits(.25f*b));
            }
    }
}

// Compare the four-warp WY solve with dense reverse elimination for
// every possible final chunk length. Each lane owns a column of T.
void check_wy_solve() {
    std::mt19937 rng(38);
    std::uniform_real_distribution<float> sample(-.5f,.5f);
    for (unsigned len = 1; len <= 32; ++len) {
        float a[32][32]{}, dense[32][32]{}, tiled[32][32]{};
        for (unsigned i = 0; i < 32; ++i) {
            dense[i][i] = tiled[i][i] = 1.f;
            for (unsigned j = 0; j < i && i < len; ++j) a[i][j] = sample(rng);
        }
        for (unsigned j = 31; j; --j) {
            for (auto& row : dense) {
                const float v = row[j];
                for (unsigned c = 0; c < 32; ++c) row[c] -= v*a[j][c];
            }
            for (unsigned warp = 0; warp < 4; ++warp)
                for (unsigned r = j/4; r < 8; ++r) {
                    auto& row = tiled[warp+4*r];
                    const float v = row[j];
                    for (unsigned c = 0; c < 32; ++c) row[c] -= v*a[j][c];
                }
        }
        for (unsigned i = 0; i < 32; ++i)
            for (unsigned c = 0; c < 32; ++c)
                assert(std::bit_cast<unsigned>(dense[i][c]) == std::bit_cast<unsigned>(tiled[i][c]));
    }
}

void check_routes(unsigned slots,unsigned active) {
    constexpr unsigned experts = 512;
    std::mt19937 rng(slots);
    std::vector<unsigned> ids(slots), expected(slots), got(slots);
    for (auto& e : ids) e = rng()%active;
    std::iota(expected.begin(),expected.end(),0);
    std::stable_sort(expected.begin(),expected.end(),[&](auto a,auto b){return ids[a]<ids[b];});
    std::vector<uint16_t> hist(route_entries(slots,experts));
    for (unsigned i = 0; i < slots; ++i) ++hist[i/experts*experts+ids[i]];
    unsigned pos = 0, jobs = 0;
    for (unsigned e = 0; e < experts; ++e) {
        const unsigned start = pos;
        for (unsigned j = e; j < hist.size(); j += experts) {
            const unsigned count = hist[j];
            hist[j] = uint16_t(pos);
            pos += count;
        }
        jobs += (pos-start+15)/16;
    }
    assert(pos == slots && 12*jobs+2*hist.size() <= 12*slots);
    // Process chunks in reverse to verify independence of CTA scheduling.
    for (unsigned end = hist.size(); end; end -= experts) {
        const unsigned first = end-experts;
        auto* cursor = hist.data()+first;
        for (unsigned j = first; j < std::min(slots,end); j += 32) {
            for (unsigned i = j; i < std::min(j+32,slots); ++i) {
                const unsigned earlier = std::count(ids.begin()+j,ids.begin()+i,ids[i]);
                got[cursor[ids[i]]+earlier] = i;
            }
            for (unsigned i = j; i < std::min(j+32,slots); ++i) ++cursor[ids[i]];
        }
    }
    assert(got == expected);
}
} // namespace

int main() {
    constexpr uint64_t budget = 32ull<<20;
    static_assert(down_splits(426,128,budget) == 16);
    static_assert(down_splits(890,128,budget) == 8);
    static_assert(down_splits(4096,128,budget) == 2);
    static_assert(down_splits(8192,128,budget) == 1);
    for (unsigned n = 64; n <= 4096; ++n) {
        const uint64_t plane = uint64_t(n)*320*sizeof(float);
        assert(down_splits(n,128,2*plane-1) == 1);
        for (unsigned splits = 2; splits <= down_splits(n,128,budget); splits *= 2) {
            assert(down_splits(n,128,plane*splits) == splits);
            assert(down_splits(n,128,plane*splits-1) == splits/2);
            assert(320%splits == 0 && 320/splits >= 20);
        }
    }
    check_wy_solve();
    check_mma_fragments();
    for (unsigned k : {512u,2048u})
        for (unsigned n : {k+1,k+257,4096u,65536u})
            for (unsigned bins : {1u,7u,65537u}) check_selection(n,k,bins);
    check_prefill_reductions();
    check_transpose();
    check_down_buffer();
    check_grouped_tiles();
    check_full_prefill(48,32);
    check_full_prefill(64,128);
    check_tile(false);
    check_tile(true);
    for (unsigned slots : {1030,1270,1280,20470,20480,40960,65530})
        for (unsigned active : {1,10,512}) check_routes(slots,active);
    std::puts("HC and QSA tile math, stable selection and route scatter passed");
}
