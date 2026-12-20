// Standalone P0-G. Host builds exercise exactly the same transfer plans.
#include "../../include/hdlab_backend_abi.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <thread>
#endif

namespace {
using Byte = unsigned char;
constexpr size_t MiB = 1ULL << 20;
constexpr size_t pages = 512;
constexpr size_t layers = 12;
// K, K scales, V, V scales, four-token pooled FP32 index.
constexpr std::array<size_t, 5> planes{32768, 1024, 32768, 1024, 8192};
constexpr size_t page_bytes = layers * std::accumulate(planes.begin(), planes.end(), size_t{});
constexpr size_t kv = pages * page_bytes;
constexpr size_t state = 4 * (36*48*128*128 + 36*3*10240 + 9*10240 + 12*4*128);
constexpr size_t total = kv + state;
constexpr size_t control = 320 * MiB;
constexpr size_t segment_count = pages * layers * planes.size();
static_assert(HDLAB_ABI_VERSION == 1 && sizeof(StepPlanC) == 256);
static_assert(kv == 444 * MiB && state == 118063104 && segment_count == 30720);

struct Span { size_t host, device, bytes; };
using Plan = std::vector<Span>;
enum class Mode { Continuous, Scattered, Coalesced, Staged };
constexpr std::array<const char*, 4> labels{"control320", "scattered", "coalesced", "staged"};

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

Plan plan(Mode mode) {
    if (mode == Mode::Continuous) return {{0, 0, control}};
    if (mode == Mode::Staged) return {{0, 0, total}};
    Plan spans;
    for (size_t page = 0; page < pages; ++page) {
        const size_t physical = (page * 137) % pages;
        size_t offset = 0;
        for (size_t l = 0; l < layers; ++l) {
            for (auto bytes : planes) {
                Span s{page * page_bytes + offset, physical * page_bytes + offset, bytes};
                if (mode == Mode::Coalesced && !spans.empty() &&
                    spans.back().device + spans.back().bytes == s.device) {
                    spans.back().bytes += bytes;
                } else {
                    spans.push_back(s);
                }
                offset += bytes;
            }
        }
    }
    spans.push_back({kv, kv, state});
    return spans;
}

void validate() {
    for (auto mode : {Mode::Continuous, Mode::Scattered, Mode::Coalesced, Mode::Staged}) {
        auto spans = plan(mode);
        check(spans.size() == (mode == Mode::Scattered ? segment_count+1 :
                               mode == Mode::Coalesced ? pages+1 : 1), "span count");
        size_t pos = 0;
        for (auto s : spans) {
            check(s.host == pos && s.bytes, "host gap");
            pos += s.bytes;
        }
        check(pos == (mode == Mode::Continuous ? control : total), "byte count");
        std::sort(spans.begin(), spans.end(), [](Span a, Span b) { return a.device < b.device; });
        pos = 0;
        for (auto s : spans) {
            check(s.device == pos, "device overlap or gap");
            pos += s.bytes;
        }
    }
}

#ifdef __CUDACC__
void gpu(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b-a).count();
}

// Bounded, independent HBM traffic proxy. No sampling, model or serving claims.
extern "C" __global__ void decode_probe(float* values, unsigned count) {
    for (unsigned i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += blockDim.x*gridDim.x)
        values[i] = values[i]*0.999f + 0.001f;
}

extern "C" __global__ void scatter_probe(uint4* physical, uint4* linear, bool restore) {
    const unsigned page = blockIdx.y;
    const unsigned target = page < 512 ? (page*137u) % 512u : page;
    constexpr unsigned stride = static_cast<unsigned>(page_bytes / sizeof(uint4));
    const unsigned count = page == 512 ? static_cast<unsigned>(state / sizeof(uint4)) : stride;
    for (unsigned i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += gridDim.x*blockDim.x) {
        if (restore) physical[target*stride+i] = linear[page*stride+i];
        else linear[page*stride+i] = physical[target*stride+i];
    }
}

class Decode {
    static constexpr unsigned count = 32u * 1024u * 1024u;
    float* values{};
    cudaStream_t stream{};
    std::atomic<bool> running{false};
    std::atomic<unsigned> completed{0};
    std::thread thread;
    std::vector<double> times;
public:
    Decode() {
        gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        gpu(cudaMalloc(&values, sizeof(float)*count));
        gpu(cudaMemsetAsync(values, 0, sizeof(float)*count, stream));
        gpu(cudaStreamSynchronize(stream));
        times.reserve(500000);
    }
    void start() {
        completed = 0;
        times.clear();
        running = true;
        thread = std::thread([this] {
            gpu(cudaSetDevice(0));
            while (running) {
                const auto begin = Clock::now();
                decode_probe<<<1024, 256, 0, stream>>>(values, count);
                gpu(cudaGetLastError());
                gpu(cudaStreamSynchronize(stream));
                times.push_back(ms(begin, Clock::now()));
                ++completed;
            }
        });
        while (completed < 16) std::this_thread::yield();
    }
    unsigned size() const { return completed.load(); }
    void stop() {
        running = false;
        thread.join();
    }
    void emit(unsigned first, unsigned last) const {
        std::printf("[");
        for (unsigned i = first; i < last; ++i)
            std::printf("%s%.6f", i == first ? "" : ",", times.at(i));
        std::printf("]");
    }
    ~Decode() {
        if (thread.joinable()) stop();
        gpu(cudaFree(values));
        gpu(cudaStreamDestroy(stream));
    }
};

class Bounce {
    Byte *host{}, *device{}, *stage{};
    cudaStream_t stream{};
    cudaEvent_t start{}, finish{};
    std::vector<Byte> reference;
    Plan restore = plan(Mode::Coalesced);
public:
    Bounce() : reference(total) {
        gpu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        gpu(cudaEventCreate(&start));
        gpu(cudaEventCreate(&finish));
        gpu(cudaMallocHost(&host, total));
        gpu(cudaMalloc(&device, total));
        gpu(cudaMalloc(&stage, total));
        uint32_t x = 7331;
        for (auto& v : reference) {
            x = x*1664525u + 1013904223u;
            v = static_cast<Byte>(x >> 24);
        }
    }
    void copy(const Plan& spans, Byte* base, bool h2d) {
        for (auto s : spans) {
            if (h2d) gpu(cudaMemcpyAsync(base+s.device, host+s.host, s.bytes, cudaMemcpyHostToDevice, stream));
            else gpu(cudaMemcpyAsync(host+s.host, base+s.device, s.bytes, cudaMemcpyDeviceToHost, stream));
        }
    }
    void scatter(bool h2d) {
        scatter_probe<<<dim3(128, 513), 256, 0, stream>>>(
            reinterpret_cast<uint4*>(device), reinterpret_cast<uint4*>(stage), h2d);
        gpu(cudaGetLastError());
    }
    void measure(Mode mode, bool h2d, Decode* decode) {
        const bool staged = mode == Mode::Staged;
        const size_t bytes = mode == Mode::Continuous ? control : total;
        auto spans = plan(mode);
        const auto& oracle = mode == Mode::Continuous ? spans : restore;
        gpu(cudaMemsetAsync(device, 0, bytes, stream));
        if (staged) gpu(cudaMemsetAsync(stage, 0, bytes, stream));
        gpu(cudaStreamSynchronize(stream));
        const auto prep = Clock::now();
        std::copy_n(reference.data(), bytes, host);
        const double cpu = ms(prep, Clock::now());
        if (!h2d) {
            copy(oracle, device, true);
            gpu(cudaStreamSynchronize(stream));
            std::fill_n(host, bytes, Byte{});
        }
        if (decode) decode->start();
        const auto begin = Clock::now();
        const unsigned first = decode ? decode->size() : 0;
        if (staged && !h2d) scatter(false);
        gpu(cudaEventRecord(start, stream));
        copy(spans, staged ? stage : device, h2d);
        gpu(cudaEventRecord(finish, stream));
        if (staged && h2d) scatter(true);
        const auto submitted = Clock::now();
        gpu(cudaStreamSynchronize(stream));
        const unsigned last = decode ? decode->size() : 0;
        const auto ready = Clock::now();
        if (decode) decode->stop();
        float envelope = 0;
        gpu(cudaEventElapsedTime(&envelope, start, finish));
        if (h2d) {
            std::fill_n(host, bytes, Byte{});
            copy(oracle, device, false);
            gpu(cudaStreamSynchronize(stream));
        }
        check(std::equal(host, host+bytes, reference.begin()), "transfer byte mismatch");
        std::printf(R"({"event":"copy","mode":"%s","direction":"%s","load":"%s","bytes":%zu,"copies":%zu,)"
                    R"("cpu_stage_ms":%.6f,"submit_ms":%.6f,"dma_envelope_ms":%.6f,"ready_ms":%.6f,"diff":0,"decode_ms":)",
                    labels[static_cast<unsigned>(mode)], h2d ? "H2D" : "D2H", decode ? "decode" : "idle",
                    bytes, spans.size(), cpu, ms(begin, submitted), static_cast<double>(envelope), ms(begin, ready));
        if (decode) decode->emit(first, last);
        else std::printf("[]");
        std::puts("}");
    }
    ~Bounce() {
        gpu(cudaFreeHost(host));
        gpu(cudaFree(device));
        gpu(cudaFree(stage));
        gpu(cudaEventDestroy(start));
        gpu(cudaEventDestroy(finish));
        gpu(cudaStreamDestroy(stream));
    }
};

void probe(int trials, size_t before) {
    gpu(cudaSetDevice(0));
    cudaDeviceProp props{};
    gpu(cudaGetDeviceProperties(&props, 0));
    check(props.major == 8 && props.minor == 0, "sm_80 required");
    size_t ctx{}, available{}, capacity{};
    gpu(cudaMemGetInfo(&ctx, &capacity));
    cublasLtHandle_t handle{};
    check(cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cuBLASLt initialization");
    constexpr size_t workspace = 32*MiB;
    void* work = nullptr;
    gpu(cudaMalloc(&work, workspace));
    gpu(cudaMemset(work, 0, workspace));
    gpu(cudaDeviceSynchronize());
    gpu(cudaMemGetInfo(&available, &capacity));
    check(before >= ctx && ctx >= available, "invalid pre-context memory baseline");
    std::printf(R"({"event":"fixed","baseline_free":%zu,"context_free":%zu,"free":%zu,"workspace":%zu,"F":%zu})",
                before, ctx, available, workspace, before-available);
    std::puts("");
    {
        Bounce bounce;
        Decode decode;
        decode.start();
        while (decode.size() < 1016) std::this_thread::yield();
        decode.stop();
        std::printf(R"({"event":"baseline","decode_ms":)");
        decode.emit(16, decode.size());
        std::puts("}");
        for (bool h2d : {true, false}) {
            for (auto mode : {Mode::Continuous, Mode::Scattered, Mode::Coalesced, Mode::Staged}) {
                for (int i = 0; i <= trials; ++i) {
                    // Warmup is labeled so it cannot enter the distribution.
                    if (i == 0) std::puts(R"({"event":"warmup"})");
                    bounce.measure(mode, h2d, nullptr);
                    if (i) bounce.measure(mode, h2d, &decode);
                }
            }
        }
    }
    gpu(cudaFree(work));
    check(cublasLtDestroy(handle) == CUBLAS_STATUS_SUCCESS, "cuBLASLt destroy");
}
#endif
} // namespace

int main(int argc, char** argv) try {
    validate();
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        std::printf(R"({"mode":"host","kv_segments":%zu,"coalesced_kv":%zu,"bytes":%zu,"control_bytes":%zu})",
                    segment_count, pages, total, control);
        std::puts("");
        return 0;
    }
#ifdef __CUDACC__
    if (argc == 4 && std::string(argv[1]) == "--run") {
        probe(std::stoi(argv[2]), std::stoull(argv[3]));
        return 0;
    }
#endif
    std::fputs("Use --self-test or launch via p0g_run.py\n", stderr);
    return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
