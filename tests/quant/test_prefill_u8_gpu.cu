#include "../serving_tolerance.hpp"
#if HDLAB_FAST_FMAD
#include "quant/common/epilogues.hpp"
#endif
#include "check.hpp"
#include "quant/fitq10/fitq10_prefill_imma64.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq10;

#ifndef __CUDACC__
// Standalone CPU oracle. Compile as C++20 with -ffp-contract=off and
// link fitq10_decode.cpp. Replay the packet and warp layouts against
// host_dot, which walks the original compressed matrix independently.
using namespace hdlab::fitq10::sm80;

static uint64_t words_checked, outputs_checked;

template<Code C>
static std::vector<uint32_t> unpack(const Sm80Weight& w) {
    constexpr unsigned W = tile_words(C);
    const unsigned kt = w.layout.k_tiles();
    std::vector<uint32_t> planes(kt * 2048);
    for (unsigned y = 0; y < (kt + 1) / 2; ++y) {
        const unsigned k = 2 * y;
        uint8_t banks[2][32 * 52 * 4]{};
        const unsigned count = std::min(2u, kt - k);
        auto offset = [](unsigned l, unsigned p) {
            if constexpr (C == Code::t4) return 128 * l + 16 * (p ^ (l % 8));
            return 4 * stride_u32(W) * l + 16 * p;
        };
        if constexpr (C != Code::plain8) {
            for (unsigned st = 0; st < count; ++st)
                for (unsigned i = 0; i < 8 * W; ++i)
                    std::memcpy(banks[st] + offset(i % 32, i / 32),
                                w.data + (k + st) * 128 * W + 16 * i, 16);
        }
        for (unsigned st = 0; st < count; ++st) {
            for (unsigned l = 0; l < 32; ++l) {
                uint8_t tile[256]{}, ref[256]{};
                for (unsigned p = 0; p < W / 4; ++p) {
                    if constexpr (C == Code::plain8)
                        std::memcpy(tile + p * 16, w.data + ((k + st) * 512 + p * 32 + l) * 16, 16);
                    else std::memcpy(tile + p * 16, banks[st] + offset(l, p), 16);
                }
                CHECK(unswizzle_tile(w.layout, {w.data, w.layout.bytes()}, l / 4,
                                      (k + st) * 4 + l % 4, {ref, 4 * W}));
                for (unsigned j = 0; j < 8; ++j) {
                    for (unsigned h = 0; h < 2; ++h) {
                        const auto f = u8_fragment<C, true>(tile, j, h);
                        const uint32_t v[]{f.x, f.y, f.z, f.w};
                        for (unsigned p = 0; p < 4; ++p) {
                            CHECK(v[p] == decode_step<C>(ref, 8 * j + 2 * h + 4 * (p % 2) + p / 2));
                            planes[(k + st) * 2048 + h * 1024 + j * 128 + p * 32 + l] = v[p];
                            ++words_checked;
                        }
                    }
                }
            }
        }
    }
    return planes;
}

static void transform(float* v, unsigned rot, const uint8_t* signs) {
    for (unsigned d = 1; d < rot; d *= 2)
        for (unsigned j = 0; j < 128; ++j)
            if (!(j & d)) {
                const float a = v[j], b = v[j + d];
                v[j] = a + b;
                v[j + d] = a - b;
            }
    if (rot > 1)
        for (unsigned j = 0; j < 128; ++j)
            if ((signs[j / 8] >> (j % 8)) & 1) v[j] = -v[j];
}

// Replay the float4 register butterflies and XOR shuffles separately
// from the scalar reference. Preserve the sign of zero in both paths.
static void warp_transform(float* v, unsigned rot, const uint8_t* signs) {
    if (rot == 1) return;
    for (unsigned l = 0; l < 32; ++l) {
        float* a = v + 4 * l;
        const float x = a[0] + a[1], y = a[0] - a[1], z = a[2] + a[3], w = a[2] - a[3];
        a[0] = x + z;
        a[1] = y + w;
        a[2] = x - z;
        a[3] = y - w;
    }
    for (unsigned d = 1; 4 * d < rot; d *= 2) {
        float prev[128];
        std::copy_n(v, 128, prev);
        for (unsigned l = 0; l < 32; ++l)
            for (unsigned j = 0; j < 4; ++j) {
                const float peer = prev[4 * (l ^ d) + j], a = prev[4 * l + j];
                v[4 * l + j] = l & d ? peer - a : a + peer;
            }
    }
    for (unsigned l = 0; l < 32; ++l) {
        const unsigned bits = signs[l / 2] >> (4 * (l % 2));
        for (unsigned j = 0; j < 4; ++j)
            if (bits & (1u << j)) v[4 * l + j] = -v[4 * l + j];
    }
}

template<Code C>
static void oracle(unsigned kt, unsigned limit) {
    Sm80Weight w{{128, kt * 64, C}, 1, 128, 0.00003123f};
    std::mt19937 rng(kt + unsigned(C));
    std::vector<uint8_t> data(w.bytes());
    for (auto& v : data) v = uint8_t(rng());
    for (unsigned r = 0; r < 128; ++r)
        quant::store16(data.data() + w.layout.bytes() + 2 * r, 0x3400 + rng() % 2048);
    w.data = data.data();
    const auto planes = unpack<C>(w);
    const auto* signs = w.data + w.out_offset();
    const float centre = C == Code::plain8 ? 128.f : geometry(C).centre;
    std::vector<int8_t> input(kt * 64);
    // Each lane loads the K16 packet selected by its low two bits.
    auto packet = [](unsigned i) { return i ^ ((i >> 3) & 3u); };
    std::vector<int8_t> staged(kt * 128 * 64);
    std::vector<float> expected(limit * 128), actual(limit * 128);
    for (unsigned t = 0; t < limit; ++t) {
        int sum = 0;
        for (auto& x : input) sum += (x = t ? int(rng() % 255) - 127 : 0);
        for (unsigned k = 0; k < kt; ++k)
            for (unsigned l = 0; l < 4; ++l)
                std::copy_n(&input[k * 64 + l * 16], 16,
                            &staged[(k * 512 + packet(t % 128 * 4 + l)) * 16]);
        const float peak = float(rng() % 10000) / 7919.f;
        const float bias = centre * float(sum), gx = peak * w.g;
        for (unsigned r = 0; r < 128; ++r) {
            const int ref = host_dot(w, input.data(), r, limit, Mode::Strict);
            expected[t * 128 + r] = (float(ref) - centre * float(sum)) * ((peak * w.g) * w.s_row(r));
            int dot = 0;
            for (unsigned k = 0; k < kt; ++k)
                for (unsigned h = 0; h < 2; ++h)
                    for (unsigned l = 0; l < 4; ++l)
                        for (unsigned q = 0; q < 2; ++q) {
                            const unsigned plane = 2 * q + r % 2;
                            const uint32_t a = planes[k * 2048 + h * 1024 + (r / 2 % 8) * 128 +
                                                      plane * 32 + r / 16 * 4 + l];
                            const unsigned x = k * 512 + t % 128 / 8 * 32 + packet(t % 8 * 4 + l);
                            for (unsigned e = 0; e < 4; ++e)
                                dot += int(uint8_t(a >> (8 * e))) * staged[x * 16 + h * 8 + q * 4 + e];
                        }
            CHECK(dot == ref);
            actual[t * 128 + r] = (float(dot) - bias) * (gx * w.s_row(r));
        }
    }
    auto check = [&](unsigned start, unsigned rows) {
        for (unsigned b = 0; b < 8; b += 2) {
            float z[32][132]{};
            for (unsigned tid = 0; tid < 256; ++tid) {
                const unsigned warp = tid / 32, lane = tid % 32;
                const unsigned r = mrow(2 * (warp % 4), lane / 4, 0);
                for (unsigned i = 0; i < 2; ++i)
                    for (unsigned c = 0; c < 2; ++c) {
                        const unsigned col = out_col(lane, c);
                        const unsigned t = (warp / 4 * 8 + b + i) * 8 + col;
                        if (t >= rows) continue;
                        std::copy_n(&actual[(start + t) * 128 + r], 4,
                                    &z[warp / 4 * 16 + i * 8 + col][4 * z_group(r / 4)]);
                    }
            }
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned warp = 0; warp < 8; ++warp) {
                    const unsigned t = (b + i % 2 + i / 2 * 8) * 8 + warp;
                    if (t >= rows) continue;
                    for (unsigned rot : {1u, 32u, 64u, 128u}) {
                        float ref[128], out[128];
                        std::copy_n(&expected[(start + t) * 128], 128, ref);
                        for (unsigned l = 0; l < 32; ++l)
                            std::copy_n(&z[i * 8 + warp][4 * z_group(l)], 4, out + 4 * l);
                        transform(ref, rot, signs);
                        warp_transform(out, rot, signs);
                        CHECK(!std::memcmp(ref, out, sizeof(ref)));
                        outputs_checked += 128;
                    }
                }
        }
    };
    for (unsigned rows = 1; rows <= 128; ++rows) check(0, rows);
    if (limit == 4096)
        for (unsigned n : {513u, 3752u, 4096u})
            for (unsigned t = 0; t < n; t += 128) check(t, std::min(128u, n - t));
}

int main() {
    for (unsigned k : {1u, 2u, 3u, 5u, 40u}) {
        const unsigned n = k == 5 ? 4096 : 128;
        oracle<Code::t2>(k, n);
        oracle<Code::t2p5>(k, n);
        oracle<Code::t3>(k, n);
        oracle<Code::t3p5>(k, n);
        oracle<Code::t4>(k, n);
        oracle<Code::t5>(k, n);
        oracle<Code::t6>(k, n);
        oracle<Code::plain8>(k, n);
    }
    std::cout << words_checked << " unpack words and " << outputs_checked << " output floats passed\n";
}
#else

template<class T>
struct Buffer {
    T* data{};
    explicit Buffer(size_t n) { CHECK(cudaMallocManaged(&data, n * sizeof(T)) == cudaSuccess); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CHECK(cudaFree(data) == cudaSuccess); }
};

#if HDLAB_FAST_FMAD && defined(HDLAB_TEST_DENSE_128T)
namespace hdlab::fitq10::prefill {
void test_grouped_down(const ExpertDesc*, Bucket, sm80::RhtRows, MatrixView, MatrixView, Code);
}
namespace hdlab::fitq10::sm80 {
cudaError_t test_dense_128t(SegTab, RhtRows, uint4*, float*, uint16_t*);
}
static void dense_128t_parity(unsigned n, unsigned rot, Code code) {
    constexpr unsigned m = 3*128, k = 320;
    Sm80Weight w{{m, k, code}, 1, rot, 1.f / 32768};
    Buffer<uint8_t> data(w.bytes());
    Buffer<uint4> weights(m * k / 16);
    Buffer<int8_t> q(n * k);
    Buffer<float> peak(n), old(n * m), got(n * m);
    Buffer<int32_t> sum(n);
    Buffer<uint16_t> packed(2*n*m);
    std::mt19937 rng(n);
    w.data = data.data;
    for (size_t i = 0; i < w.bytes(); ++i) data.data[i] = uint8_t(rng());
    for (unsigned r = 0; r < m; ++r)
        quant::store16(data.data + w.layout.bytes() + 2 * r, 0x3400 + rng() % 2048);
    for (unsigned t = 0; t < n; ++t) {
        peak.data[t] = float(1 + rng() % 10000) / 8192;
        sum.data[t] = 0;
        for (unsigned j = 0; j < k; ++j)
            sum.data[t] += (q.data[t*k+j] = int(rng() % 255) - 127);
    }
    SegTab table;
    MatrixView out{old.data, n*m*sizeof(float), m*sizeof(float), n, m, 4, Dtype::F32};
    CHECK(table.append(w.group(uintptr_t(q.data), 0, 0), {w, out}) == DispatchStatus::Ok);
    sm80::RhtRows x{q.data, peak.data, sum.data, k, n};
    CHECK(sm80::test_dense_128t(table, x, weights.data, got.data, packed.data) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(!std::memcmp(old.data, got.data, n*m*sizeof(float)));
    for (unsigned i = 0; i < 2*n*m; ++i) CHECK(packed.data[i] == quant::to_bf16(old.data[i%(n*m)]));
    for (unsigned t = 0; t < n; ++t) {
        float y[m];
        for (unsigned r = 0; r < m; ++r)
            y[r] = sm80::epi_fitq_rne(host_dot(w, q.data+t*k, r, n, Mode::Strict),
                                     sum.data[t], peak.data[t], w, r);
        if (rot == 128) {
            auto half_rn = [](float v) { return __half2float(__float2half_rn(v)); };
            for (unsigned d : {1u, 2u, 32u, 64u, 4u, 8u, 16u}) {
                for (unsigned i = 0; i < m; ++i) {
                    if (i & d) continue;
                    const float a = y[i], b = y[i+d];
                    y[i] = a + b;
                    y[i+d] = a - b;
                }
                if (d != 1)
                    for (float& v : y) v = half_rn(d == 2 ? v * .25f : v);
            }
            for (unsigned i = 0; i < m; ++i) y[i] = sm80::fneg_if(y[i] * 4.f, w.data+w.out_offset(), i);
        }
        CHECK(!std::memcmp(y, got.data+t*m, sizeof(y)));
    }
}
#endif

struct Part {
    Code code;
    unsigned columns;
};

// Replay complete rows at the zero input, first nonzero input, tile boundary
// and tail. A scalar replay of every large projection would dominate runtime.
static void cpu_rows(const SegTab& table, const float* input, unsigned n, unsigned k) {
    auto hadamard = [](std::vector<float>& x, unsigned rotation) {
        for (unsigned d = 1; d < rotation; d *= 2)
            for (size_t i = 0; i < x.size(); ++i)
                if (!(i & d)) {
                    const float a = x[i], b = x[i+d];
                    x[i] = a+b;
                    x[i+d] = a-b;
                }
    };
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        const auto& w = seg.weight;
        const unsigned m = seg.output.columns;
        std::vector<float> ref, got, x(k), y(m);
        std::vector<int8_t> q(w.layout.k_tiles()*64);
        for (unsigned t : {0u, 1u, 128u, n-1}) {
            for (unsigned j = 0; j < k; ++j) {
                const float v = input[t*k+j];
                x[j] = w.rot_in == 1 ? v : sm80::fneg_if(v,w.data+w.in_offset(),j);
            }
            hadamard(x,w.rot_in);
            float peak = 0;
            for (float v : x) peak = std::max(peak,std::abs(v));
            int sum = 0;
            for (unsigned j = 0; j < k; ++j) sum += (q[j] = sm80::quantize_rne(x[j],peak));
            for (unsigned r = 0; r < m; ++r)
                y[r] = sm80::epi_fitq_rne(host_dot(w,q.data(),r,n,Mode::Strict),sum,peak,w,r);
            hadamard(y,w.rot_out);
            for (unsigned r = 0; r < m; ++r)
                ref.push_back(w.rot_out == 1 ? y[r] : sm80::fneg_if(y[r],w.data+w.out_offset(),r));
            const auto* row = static_cast<const float*>(seg.output.data)+t*m;
            got.insert(got.end(),row,row+m);
        }
        std::printf("prefill_u8 code=%u n=%u k=%u m=%u ",unsigned(w.layout.code),n,k,m);
        CHECK(serving_test::compare("cpu_fp32 vs fast sampled",ref.data(),got.data(),ref.size()));
    }
}

// The toggle is latched at init_sm80. The runner records the FP32 process
// first, then replays identical inputs in a fresh half2 process.
static std::FILE* h128_file;
static bool record_h128;

static void compare_h128(const float* got, unsigned rows, unsigned cols, bool expect_half2 = true) {
    const size_t count = size_t(rows) * cols;
    if (record_h128) {
        CHECK(std::fwrite(got, sizeof(float), count, h128_file) == count);
        return;
    }
    std::vector<float> ref(count);
    CHECK(std::fread(ref.data(), sizeof(float), count, h128_file) == count);
    CHECK((std::memcmp(ref.data(), got, count * sizeof(float)) != 0) == expect_half2);
    double rr = 0, gg = 0, rg = 0;
    for (size_t i = 0; i < count; ++i) {
        const double r = ref[i], g = got[i];
        rr += r * r;
        gg += g * g;
        rg += r * g;
    }
    const double cosine = rg / std::sqrt(rr * gg);
    std::printf("H128 rows=%u cols=%u cosine=%.10f\n", rows, cols, cosine);
    CHECK(cosine >= .99999);

    // Recover the permutation independently of cosine. Each column's vector
    // across 16 rows must match its own Walsh index better than any other.
    CHECK(rows >= 16);
    for (unsigned c = 0; c < cols; ++c) {
        auto distance = [&](unsigned candidate) {
            double d = 0;
            for (unsigned r = 0; r < 16; ++r) {
                const double delta = got[r * cols + c] - ref[r * cols + candidate];
                d += delta * delta;
            }
            return d;
        };
        const double own = distance(c);
        for (unsigned j = c / 128 * 128; j < c / 128 * 128 + 128; ++j)
            if (j != c) CHECK(own < distance(j));
    }
}

static void check_output(const float* ref, const float* got, size_t n) {
    if (serving_test::enabled()) {
        CHECK(serving_test::compare("gpu strict vs fast",ref,got,n));
    } else {
        CHECK(!std::memcmp(ref,got,n*sizeof(float)));
    }
}

// Exercise the public segmented dispatch with split scratch and a single
// activation row. The candidate must reproduce every Strict output bit.
static void plain8_decode_graph(MatrixView input,SegTab table,const float* ref,float* got,unsigned m) {
    const LaunchOptions opts{Mode::Fast,2};
    const size_t bytes = workspace_bytes(table,opts);
    CHECK(bytes > 0);
    Buffer<uint8_t> scratch(bytes);
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    CHECK(integer_mma(input,table,{scratch.data,bytes,stream},opts) == DispatchStatus::Ok);
    CHECK(cudaStreamEndCapture(stream,&graph) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,graph,0) == cudaSuccess);
    for (int pattern : {0xff,0xa5}) {
        CHECK(cudaMemsetAsync(scratch.data,pattern,bytes,stream) == cudaSuccess);
        CHECK(cudaMemsetAsync(got,pattern,m*sizeof(float),stream) == cudaSuccess);
        CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        for (unsigned i = 0; i < m; ++i)
            CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]));
        CHECK(!std::memcmp(ref,got,m*sizeof(float)));
    }
    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
    CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}

#if HDLAB_FAST_FMAD
static void plain8_atomic_graph(MatrixView input, const SegTab& table, const float* ref, float* got) {
    constexpr unsigned m = 2560;
    const LaunchOptions opts{Mode::Fast, 6};
    const size_t bytes = workspace_bytes(table, {Mode::Fast, 12});
    CHECK(bytes == 6144 + 8 + (12 * m + 20) * sizeof(uint32_t));
    Buffer<uint8_t> scratch(bytes);
    const auto plan = sm80::prequant_plan(table, {scratch.data, bytes}, opts);
    const char* flag = std::getenv("HDLAB_C1_ATOMIC_SK");
    if (flag && !std::strcmp(flag, "0")) {
        CHECK(plan.ok && plan.splits == 6);
        return plain8_decode_graph(input, table, ref, got, m);
    }
    const char* evict = std::getenv("HDLAB_PLAIN8_ATOMIC_EVICT");
    CHECK(plan.ok && plan.splits == 12 && plan.num_cnt == 20 + (!evict || *evict != '0' ? m : 0));
    CHECK(plan.split_cnt == reinterpret_cast<uint32_t*>(scratch.data + bytes) - plan.num_cnt);
    CHECK(sm80::prequant_plan(table, {scratch.data, bytes - 1}, opts).splits == 6);
    CHECK(!sm80::prequant_plan(table, {scratch.data, bytes}, {Mode::Fast, 1}).split_cnt);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    // First exercise RHT initialization from dirty scratch. Then reuse its
    // activation without RHT so every replay relies on the last CTA's reset.
    Buffer<uint32_t> skip(1);
    *skip.data = 0;
    for (bool prequantized : {false, true}) {
        auto launch = opts;
        launch.skip = skip.data;
        if (prequantized) {
            launch.splits = plan.splits;
            launch.prequantized = true;
        }
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        CHECK(integer_mma(input, table, {scratch.data, bytes, stream}, launch) == DispatchStatus::Ok);
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        size_t count = 0;
        CHECK(cudaGraphGetNodes(graph, nullptr, &count) == cudaSuccess);
        std::vector<cudaGraphNode_t> nodes(count);
        CHECK(cudaGraphGetNodes(graph, nodes.data(), &count) == cudaSuccess);
        if (prequantized) CHECK(count == 1);
        unsigned matches = 0;
        for (auto node : nodes) {
            cudaKernelNodeParams params{};
            CHECK(cudaGraphKernelNodeGetParams(node, &params) == cudaSuccess);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            const char* threads = std::getenv("HDLAB_PLAIN8_128T");
            const unsigned expected_threads = !threads || *threads != '0' ? 128 : 256;
#endif
            if (params.gridDim.x == 20 && params.gridDim.y == 12 && params.gridDim.z == 1 &&
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
                params.blockDim.x == expected_threads) ++matches;
#else
                params.blockDim.x == 256) ++matches;
        // Preserve CHECK diagnostics in strict and scaled preprocessing.
#line 451
#endif
        }
        CHECK(matches == 1);
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        for (int replay = 0; replay < 10; ++replay) {
            if (!prequantized)
                CHECK(cudaMemsetAsync(scratch.data, 0xa5, bytes, stream) == cudaSuccess);
            CHECK(cudaMemsetAsync(got, 0xff, m * sizeof(float), stream) == cudaSuccess);
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
            CHECK(!std::memcmp(ref, got, m * sizeof(float)));
            for (unsigned i = 0; i < plan.num_cnt; ++i) CHECK(plan.split_cnt[i] == 0);
        }
        *skip.data = 1;
        CHECK(cudaMemsetAsync(got, 0, m * sizeof(float), stream) == cudaSuccess);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        for (unsigned i = 0; i < m; ++i) CHECK(got[i] == 0.f);
        for (unsigned i = 0; i < plan.num_cnt; ++i) CHECK(plan.split_cnt[i] == 0);
        *skip.data = 0;
        CHECK(cudaGraphExecDestroy(exec) == cudaSuccess);
        CHECK(cudaGraphDestroy(graph) == cudaSuccess);
    }
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
}
#endif
#if !HDLAB_FAST_FMAD || defined(HDLAB_QWEN38_SCALED_TEST)
#line 476
#endif

static void parity(std::initializer_list<Part> parts, unsigned n, unsigned k, unsigned rotation, unsigned out) {
    unsigned m = 0;
    size_t bytes_needed = 0;
    for (auto part : parts) {
        Sm80Weight w{{part.columns, k, part.code}, rotation, out};
        bytes_needed += (w.bytes() + 15) & ~15ull;
        m += part.columns;
    }
    const auto chunks = m / 128;
    if (n != 1) CHECK(chunks * (n / 128) >= (chunks == 20 ? 480 : 512));
    Buffer<uint8_t> packed(bytes_needed);
    std::mt19937 rng(n + unsigned(parts.begin()->code));
    Buffer<float> input(n * k), ref(n * m), fast(n * m);
    for (unsigned i = 0; i < n * k; ++i) input.data[i] = float(int(rng() % 4097) - 2048) / 2048;
    if (n > 1) std::fill_n(input.data, k, 0.f);
    auto view = [n](float* p, unsigned cols) -> MatrixView {
        return {p, n * cols * sizeof(float), cols * sizeof(float), n, cols, 4, Dtype::F32};
    };
    SegTab table;
    auto* data = packed.data;
    auto* dst = ref.data;
    for (auto part : parts) {
        Sm80Weight w{{part.columns, k, part.code}, rotation, out};
        w.g = 1.f / (32768 * (1 + table.count));
        w.data = data;
        for (size_t i = 0; i < w.bytes(); ++i) data[i] = uint8_t(rng());
        if (table.count) {
            const auto& first = table.segments[0].weight;
            std::memcpy(data + w.in_offset(), first.data + first.in_offset(), w.out_offset() - w.in_offset());
        }
        for (unsigned r = 0; r < part.columns; ++r)
            quant::store16(data + w.layout.bytes() + 2 * r, 0x3400 + rng() % 2048);
        const auto group = w.group(uintptr_t(input.data), 0, 0);
        CHECK(table.append(group, {w, view(dst, part.columns)}) == DispatchStatus::Ok);
        data += (w.bytes() + 15) & ~15ull;
        dst += n * part.columns;
    }
    const auto base = workspace_bytes(table);
    const auto offset = ((base + 16 + 127) & ~127ull) - 16;
    const auto full = offset + uint64_t(m) * table.segments[0].weight.layout.k_tiles() * 64;
    Buffer<uint8_t> storage(full + 32);
    auto* work = storage.data + 16; // deliberately only 16-byte aligned
    if (n == 1) {
        std::memset(work,0xa5,base);
        std::memset(ref.data,0xff,m*sizeof(float));
    }
    CHECK(integer_mma(view(input.data, k), table, {work, base}, {Mode::Strict}) == DispatchStatus::Ok);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    dst = fast.data;
    for (unsigned i = 0; i < table.count; ++i) {
        auto& output = table.segments[i].output;
        output.data = dst;
        dst += n * output.columns;
    }
#if HDLAB_FAST_FMAD
    if (n == 1 && m == 2560 && k == 6144)
        return plain8_atomic_graph(view(input.data,k), table, ref.data, fast.data);
#endif
    if (n == 1) return plain8_decode_graph(view(input.data,k),table,ref.data,fast.data,m);
    // One byte short exercises dense_fast<128> for uniform plain8/t5/t6
    // and the generic MMA fallback for mixed tables and the other codes.
    for (auto bytes : {full - 1, full}) {
        std::memset(work, 0xa5, full + 16);
        std::memset(fast.data, 0xff, n * m * sizeof(float));
        CHECK(integer_mma(view(input.data, k), table, {work, bytes}, {Mode::Fast}) == DispatchStatus::Ok);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        check_output(ref.data, fast.data, n * m);
        if (bytes == full && h128_file) {
            for (unsigned i = 0; i < table.count; ++i) {
                const auto& output = table.segments[i].output;
                compare_h128(static_cast<const float*>(output.data), n, output.columns);
            }
        }
        if (bytes == full && serving_test::enabled()) cpu_rows(table,input.data,n,k);
        auto clean = [](uint8_t v) { return v == 0xa5; };
        CHECK(std::all_of(work + base, work + offset, clean));
        CHECK(std::all_of(work + bytes, work + full + 16, clean));
        CHECK(std::all_of(work + offset, work + full, clean) == (bytes < full));
    }
    if (chunks == 20 && n == 4096) {
        // GDN can supply RhtRows directly. Leave the previous Fast rows
        // intact and require the entire projection to be recomputed.
        std::memset(work + base, 0xa5, full + 16 - base);
        std::memset(fast.data, 0xff, n * m * sizeof(float));
        CHECK(integer_mma(view(input.data, k), table, {work, full},
                          {Mode::Fast, 1, nullptr, true}) == DispatchStatus::Ok);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        check_output(ref.data, fast.data, n * m);
    }
}

// Reuse Strict's quantized rows and reverse the scatter order. A partial
// job must leave the unselected prefix untouched, including on both passes.
static void grouped_parity(Code code, bool gate, [[maybe_unused]] bool compare_down = false) {
    constexpr unsigned n = 128, m = 128;
    const unsigned k = gate ? 2560 : 640;
    Sm80Weight w{{gate ? 2 * m : m, k, code}, 128, 128, 1.f / 32768};
    Buffer<uint8_t> packed(w.bytes());
    w.data = packed.data;
    std::mt19937 rng(k + unsigned(code));
    for (size_t i = 0; i < w.bytes(); ++i) packed.data[i] = uint8_t(rng());
    for (unsigned r = 0; r < w.layout.rows; ++r)
        quant::store16(packed.data + w.layout.bytes() + 2 * r, 0x3400 + rng() % 2048);
    Buffer<float> input(n * k), ref(n * m), fast(n * m);
    for (unsigned i = 0; i < n * k; ++i) input.data[i] = float(int(rng() % 4097) - 2048) / 2048;
    auto view = [](float* p, unsigned cols) -> MatrixView {
        return {p, n * cols * sizeof(float), cols * sizeof(float), n, cols, 4, Dtype::F32};
    };
    SegTab table;
    CHECK(table.append(w.group(uintptr_t(input.data), 0, 0), {w, view(ref.data, m), gate}) == DispatchStatus::Ok);
    Buffer<uint8_t> storage(workspace_bytes(table));
    Workspace work{storage.data, workspace_bytes(table)};
    const auto plan = sm80::prequant_plan(table, work, {Mode::Strict});
    CHECK(plan.ok);
    CHECK(integer_mma(view(input.data, k), table, work, {Mode::Strict}) == DispatchStatus::Ok);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    Buffer<ExpertDesc> experts(1);
    experts.data[0] = {w, w};
    Buffer<uint16_t> queue(2);
    queue.data[0] = 1;
    queue.data[1] = 0;
    Buffer<uint16_t> compact(n*m+8);
    Buffer<prefill::Job> jobs(1);
    Buffer<unsigned> slots(n);
    for (unsigned i = 0; i < n; ++i) slots.data[i] = n - 1 - i;
    const prefill::Bucket bucket{queue.data, queue.data + 1, jobs.data, slots.data, 1};
#if HDLAB_FAST_FMAD && defined(HDLAB_TEST_DENSE_128T)
    if (compare_down) {
        for (unsigned rows : {1u, 7u, 33u, 88u, 127u, 128u}) {
            jobs.data[0] = {0, 0, rows};
            for (bool bf16 : {false, true}) {
                auto dst = [&](float* data) {
                    return bf16 ? MatrixView{data, 2*n*m, 2*m, n, m, 8, Dtype::Bf16} : view(data, m);
                };
                std::memset(ref.data, 0xa5, n*m*sizeof(float));
                std::memset(fast.data, 0xa5, n*m*sizeof(float));
                prefill::test_grouped_down(experts.data, bucket, plan.x, dst(ref.data), dst(fast.data), code);
                CHECK(cudaGetLastError() == cudaSuccess);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(!std::memcmp(ref.data, fast.data, n*m*sizeof(float)));
            }
        }
        return;
    }
#endif
    for (unsigned rows : {17u, 32u, 33u, 63u, 64u, 65u, 96u, 97u, 127u, n}) {
        jobs.data[0] = {0, 0, rows};
        std::fill_n(fast.data, n * m, -123.f);
        prefill::routed(experts.data, bucket, 1, plan.x, view(fast.data, m), gate, code, true, nullptr);
        CHECK(cudaGetLastError() == cudaSuccess);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        const unsigned first = (n - rows) * m;
        CHECK(std::all_of(fast.data, fast.data + first, [](float v) { return v == -123.f; }));
#if HDLAB_FAST_FMAD
        if (gate && fast_swiglu() && !serving_test::enabled()) {
            double rr = 0, gg = 0, rg = 0;
            for (unsigned i = first; i < n*m; ++i) {
                const double r = ref.data[i], g = fast.data[i];
                CHECK(std::isfinite(r) && std::isfinite(g));
                rr += r*r;
                gg += g*g;
                rg += r*g;
            }
            CHECK(rg / std::sqrt(rr*gg) >= .999999);
        } else
#endif
        check_output(ref.data + first, fast.data + first, rows * m);
        if (h128_file) {
            // The compact t5 gate keeps FP32 butterflies in both runs.
            const char* flag = std::getenv("HDLAB_GATE128_FAST");
            const bool compact_gate = gate && (!flag || std::strcmp(flag, "0") != 0);
            compare_h128(fast.data + first, rows, m, !(compact_gate && code == Code::t5));
        }
#if HDLAB_FAST_FMAD
        if (gate && (code == Code::t4 || code == Code::t5)) {
            std::fill_n(compact.data,n*m+8,0xdead);
            MatrixView dst{compact.data+4,2*n*m,2*m,n,m,8,Dtype::Bf16};
            prefill::routed(experts.data,bucket,1,plan.x,dst,true,code,true,nullptr);
            CHECK(cudaGetLastError() == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            double rr = 0, gg = 0, rg = 0;
            for (unsigned i = 0; i < n*m+8; ++i) {
                if (i < first+4 || i >= n*m+4) {
                    CHECK(compact.data[i] == 0xdead);
                    continue;
                }
                const double r = fast.data[i-4], g = quant::from_bf16(compact.data[i]);
                CHECK(std::isfinite(r) && std::isfinite(g));
                rr += r*r;
                gg += g*g;
                rg += r*g;
            }
            CHECK(rg/std::sqrt(rr*gg) >= .99995);
        }
#endif
        if (!gate) {
            // Exercise an 8-byte aligned base with guards around the scatter.
            std::fill_n(compact.data,n*m+8,0xdead);
            MatrixView dst{compact.data+4,2*n*m,2*m,n,m,8,Dtype::Bf16};
            prefill::routed(experts.data,bucket,1,plan.x,dst,false,code,true,nullptr);
            CHECK(cudaGetLastError() == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            for (unsigned i = 0; i < n*m+8; ++i)
                CHECK(compact.data[i] == (i < first+4 || i >= n*m+4 ? 0xdead : quant::to_bf16(fast.data[i-4])));
        }
    }
}

// Compare the quantized row itself, even when output tolerances are enabled.
// The minimal lease selects the original single-CTA implementation. The
// larger lease permits staging complete rotations before row quantization.
static void tiny_rht(unsigned n, unsigned k, unsigned rotation) {
    constexpr unsigned m = 256;
    Sm80Weight w{{m, k, Code::plain8}, rotation, 1};
    Buffer<uint8_t> packed(w.bytes());
    Buffer<float> input(n*k), output(n*m);
    std::mt19937 rng(n+k);
    for (size_t i = 0; i < w.bytes(); ++i) packed.data[i] = uint8_t(rng());
    for (unsigned r = 0; r < m; ++r) quant::store16(packed.data+w.layout.bytes()+2*r,0x3800);
    w.data = packed.data;
    w.g = 1.f/32768;
    for (unsigned i = 0; i < n*k; ++i)
        input.data[i] = float(int(rng()%4097)-2048)/2048;
    if (n > 1) std::fill_n(input.data,k,0.f);
    input.data[n*k-1] = 128.f;
    auto view = [n](float* p,unsigned cols) -> MatrixView {
        return {p,n*cols*sizeof(float),cols*sizeof(float),n,cols,4,Dtype::F32};
    };
    SegTab table;
    CHECK(table.append(w.group(uintptr_t(input.data),0,0),{w,view(output.data,m)}) == DispatchStatus::Ok);
    const auto base = workspace_bytes(table);
    const auto full = base + (base & 8u) + n*(k+k/rotation)*sizeof(float) + 16;
    Buffer<uint8_t> ref(base), tiled(full+16);
    std::memset(tiled.data,0xa5,full+16);
    CHECK(integer_mma(view(input.data,k),table,{ref.data,base},{Mode::Fast}) == DispatchStatus::Ok);
    CHECK(integer_mma(view(input.data,k),table,{tiled.data,full},{Mode::Fast}) == DispatchStatus::Ok);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(!std::memcmp(ref.data,tiled.data,base));
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const char* fuse = std::getenv("HDLAB_RHT_N1_FUSED");
    const char* flag = std::getenv("HDLAB_RHT2048_EXPDOWN_V2");
    const bool v2 = !flag || std::strcmp(flag, "0") != 0;
    const bool fused = n == 1 && (!fuse || std::strcmp(fuse, "0") != 0) &&
                       (v2 ? (rotation == 512 || rotation == 2048) && k <= 6144
                           : rotation == 512 && k <= 4096);
    if (fused) {
        CHECK(std::all_of(tiled.data+base,tiled.data+full,[](uint8_t x){ return x == 0xa5; }));
    } else
#else
#line 717
#endif
        CHECK(std::any_of(tiled.data+base,tiled.data+full,[](uint8_t x){ return x != 0xa5; }));
    CHECK(std::all_of(tiled.data+full,tiled.data+full+16,[](uint8_t x){ return x == 0xa5; }));
}

int main(int argc, char** argv) {
    CHECK(setenv("HDLAB_FWHT_INTERLEAVE", "1", 0) == 0);
#if HDLAB_FAST_FMAD
    // Isolate the epilogue from half2 rounding in the exact FP32 fixture.
    if (!serving_test::enabled()) CHECK(setenv("HDLAB_H128_HALF2", "0", 1) == 0);
#endif
    CHECK(init_sm80() == DispatchStatus::Ok);
#if HDLAB_FAST_FMAD && defined(HDLAB_TEST_DENSE_128T)
    for (auto code : {Code::t4, Code::t5, Code::t6, Code::t3p5})
        grouped_parity(code, false, true);
    for (unsigned n : {128u, 129u, 255u, 512u, 640u, 2049u})
        for (unsigned rot : {1u, 128u})
            for (auto code : {Code::t3, Code::t4, Code::t5}) dense_128t_parity(n, rot, code);
#endif
    if (argc == 2) {
        CHECK(serving_test::enabled());
        const auto* flag = std::getenv("HDLAB_H128_HALF2");
        CHECK(flag);
        record_h128 = std::strcmp(flag, "0") == 0;
        h128_file = std::fopen(argv[1], record_h128 ? "wb" : "rb");
        CHECK(h128_file);
        parity({{Code::t4, 8192}, {Code::t5, 8192}}, 513, 256, 128, 128);
        for (auto code : {Code::t4, Code::t5}) {
            grouped_parity(code, true);
            grouped_parity(code, false);
        }
        if (!record_h128) CHECK(std::fgetc(h128_file) == EOF && std::feof(h128_file));
        CHECK(std::fclose(h128_file) == 0);
        return 0;
    }
    for (unsigned rot : {1u,128u}) {
#if HDLAB_FAST_FMAD
        parity({{Code::plain8,2560}},1,6144,2048,rot);
#endif
        parity({{Code::plain8,10240},{Code::plain8,6144}},1,2560,512,rot);
        parity({{Code::plain8,12288}},1,2560,512,rot);
    }
    for (unsigned n : {1u, 2u, 5u, 6u}) {
        tiny_rht(n,2560,512);
        tiny_rht(n,6144,2048);
    }
    for (auto code : {Code::t5, Code::t6, Code::plain8, Code::t4, Code::t3}) {
        parity({{code, 10240}, {code, 6144}}, 512, 2560, 512, 128);
        parity({{code, 2560}}, 4096, 6144, 2048, 128);
        parity({{code, 16384}}, 513, 144, 16, 1);
        // Three K64 tiles, a final single-token CTA and all seven FWHT stages.
        parity({{code, 16384}}, 513, 144, 16, 128);
    }
    parity({{Code::t6, 4096}, {Code::t5, 6144}, {Code::plain8, 2048}, {Code::t4, 4096}},
           1024, 2560, 512, 128);
    parity({{Code::t6, 12288}, {Code::t5, 512}, {Code::plain8, 512}, {Code::t4, 640}},
           4096, 2560, 512, 128);
    parity({{Code::t2, 4096}, {Code::t2p5, 4096}, {Code::t3, 4096}, {Code::t3p5, 4096}},
           513, 48, 16, 128);
    // Cross both 64-token cohorts, with and without a final unpaired K64.
    parity({{Code::t5, 16384}}, 575, 256, 128, 32);
    parity({{Code::t6, 16384}}, 577, 320, 64, 64);
    parity({{Code::plain8, 2560}}, 3072, 6144, 2048, 128); // exactly 480 CTAs
    // Exact comparisons require the FP32 gate. Tolerance runs exercise the
    // default BF16 grouped_gate128 for both codecs unless explicitly disabled.
    if (!serving_test::enabled()) CHECK(setenv("HDLAB_GATE128_FAST", "0", 1) == 0);
    for (auto code : {Code::t4, Code::t5}) {
        grouped_parity(code, true);
        grouped_parity(code, false);
    }
    if (serving_test::enabled()) return 0;
    std::puts("Strict, Fast fallback and unpacked U8 prefill bit parity passed");
}
#endif
