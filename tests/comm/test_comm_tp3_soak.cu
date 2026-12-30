#include "comm/collective.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace hdlab;
using namespace hdlab::comm;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define CUDA(x) do { auto rc = (x); if (rc != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(rc)); CHECK(false); } } while (0)

constexpr unsigned ranks = 3, width = 5120, rows = 3072;
constexpr uint64_t epoch = 17;
using Precision = CollectivePrecision;

ProbeTable probe() {
    const auto* order = std::getenv("CUDA_DEVICE_ORDER");
    const auto* mask = std::getenv("CUDA_VISIBLE_DEVICES");
    CHECK(order && !std::strcmp(order, "PCI_BUS_ID") && mask && !std::strcmp(mask, "1,2,3"));
    int count;
    CUDA(cudaGetDeviceCount(&count));
    CHECK(count == ranks);
    constexpr int sms[]{128, 110, 108};
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        CUDA(cudaGetDeviceProperties(&p, i));
        char bus[32];
        CUDA(cudaDeviceGetPCIBusId(bus, sizeof(bus), i));
        std::printf("GPU %d ordinal %d %s %s SMs=%d GPU-", i + 1, i, p.name, bus, p.multiProcessorCount);
        for (int j = 0; j < 16; ++j) {
            if (j == 4 || j == 6 || j == 8 || j == 10) std::putchar('-');
            std::printf("%02x", static_cast<unsigned char>(p.uuid.bytes[j]));
        }
        std::puts("");
        CHECK(p.major == 8 && p.minor == 0 && p.multiProcessorCount == sms[i]);
    }
    const int32_t ids[]{0, 1, 2};
    ProbeTable t{};
    CHECK(probe_cuda(ids, t) == ProbeStatus::Ok);
    CHECK(enable_cuda_peers(t) == ProbeStatus::Ok);
    for (unsigned i = 0; i < ranks; ++i) {
        CHECK(t.devices[i].atomic_mask == 0 && t.mapped[i] == (7u ^ (1u << i)));
    }
    std::puts("probe_cuda + enable_cuda_peers Ok, UVA=7 peer=6/5/3 atomic=0/0/0");
    return t;
}

struct Group {
    ProbeTable table = probe();
    Config config{Topology::Tp3BlockInt8, {}, rows, width};
    RankBuffers buffers[ranks]{};
    std::barrier<> gate{ranks};
    std::vector<float> result[ranks];

    void run(unsigned r, Layout layout) {
        CUDA(cudaSetDevice(r));
        cudaStream_t compute, copy;
        cudaEvent_t pack, ready, start, stop;
        CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        CUDA(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&pack, cudaEventDisableTiming));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
        auto& buf = buffers[r];
        buf = {nullptr, layout.bytes, copy, pack, ready};
        CUDA(cudaMalloc(&buf.data, layout.bytes));
        CHECK(initialize_rank(config, buf, epoch));
        CUDA(cudaStreamSynchronize(nullptr));
        float* values;
        std::byte *send, *recv;
        CUDA(cudaMalloc(&values, rows * width * sizeof(float)));
        CUDA(cudaMalloc(&send, 2048));
        CUDA(cudaMalloc(&recv, ranks * 2048));
        gate.arrive_and_wait();
        Transport transport;
        CHECK(transport.bind(config, table, r, buffers));
        uint64_t seq = 0;
        auto check = [&](bool error = false) {
            CUDA(cudaStreamSynchronize(compute));
            DeviceSequence s{};
            CUDA(cudaMemcpy(&s, buf.data, sizeof(s), cudaMemcpyDeviceToHost));
            CHECK(s.error == unsigned(error));
            if (!error) {
                CHECK(s.collective_seq == seq && s.ready[(seq - 1) & 1] == seq);
                CHECK(s.done[(seq - 1) & 1] == seq);
            }
        };
        auto reduce = [&](Precision precision, unsigned m, bool disjoint, int repeats = 1) {
            const size_t n = size_t(m) * width;
            auto& out = result[r];
            out.resize(n);
            const auto salt = seq % 13;
            auto value = [=](unsigned rank, size_t i) {
                if (disjoint && (i / width + 2) % ranks != rank) return 0.f;
                return float(64 * (rank + 1) + (i + salt) % 61) / 64.f;
            };
            // The offset is below half a BF16 ULP over [1, 4). It must
            // disappear on the wire. Disjoint rows are already exact BF16.
            const float offset = precision == Precision::Bf16 && !disjoint ? 1.f / 1024 : 0;
            std::vector<float> input(n);
            for (size_t i = 0; i < n; ++i) input[i] = value(r, i) + offset;
            std::vector<float> times;
            for (int k = 0; k < repeats; ++k) {
                CUDA(cudaMemcpyAsync(values, input.data(), n * sizeof(float),
                                     cudaMemcpyHostToDevice, compute));
                CUDA(cudaStreamSynchronize(compute));
                gate.arrive_and_wait();
                Collective op{epoch, seq, 11, m, width, m > 8, precision};
                CUDA(cudaEventRecord(start, compute));
                CHECK(transport.enqueue(op, values, buf.sequence(), compute));
                CUDA(cudaEventRecord(stop, compute));
                ++seq;
                check();
                float ms;
                CUDA(cudaEventElapsedTime(&ms, start, stop));
                if (k) times.push_back(ms * 1000);
            }
            CUDA(cudaMemcpy(out.data(), values, n * sizeof(float), cudaMemcpyDeviceToHost));
            gate.arrive_and_wait();
            if (!r) {
                for (unsigned j = 1; j < ranks; ++j)
                    CHECK(!std::memcmp(out.data(), result[j].data(), n * sizeof(float)));
                const bool bf = precision == Precision::Bf16;
                for (size_t i = 0; i < n; ++i) {
                    float sum = 0;
                    for (unsigned j = 0; j < ranks; ++j) sum += value(j, i);
                    // Each positive Block64 contributes at most half a scale step.
                    CHECK(bf ? out[i] == sum : std::abs(out[i] - sum) <= 9.f / 254 + 1.e-6f);
                }
                if (!times.empty()) {
                    std::sort(times.begin(), times.end());
                    const auto path = transfer_path_for(config, {epoch, 0, 11, m, width, m > 8, precision});
                    const char* name = path == Path::Bf16Staged ? "Bf16Staged" :
                                       path == Path::BlockInt8Push ? "BlockInt8Push" :
                                       path == Path::Bf16Push ? "Bf16Push" :
                                       bf ? "Bf16Read" : "BlockInt8";
                    std::printf("%s M=%u%s bit_diff=0 median(%zu)=%.2f us\n",
                                name, m, disjoint ? " disjoint" : "",
                                times.size(), times[times.size() / 2]);
                }
            }
            gate.arrive_and_wait();
        };
        auto gather = [&](unsigned m, unsigned bytes) {
            const size_t n = m * bytes;
            std::vector<ScoredPair> packets(n * ranks / sizeof(ScoredPair));
            for (unsigned i = 0; i < packets.size(); ++i)
                packets[i] = {float(i + seq), unsigned(10000 * seq + i)};
            auto* payload = reinterpret_cast<const std::byte*>(packets.data());
            CUDA(cudaMemcpyAsync(send, payload + r * n, n, cudaMemcpyHostToDevice, compute));
            CHECK(transport.hdlab_comm_allgather_bytes({epoch, seq, 12, m, bytes}, {send, n},
                                                       {recv, ranks * n}, buf.sequence(), compute));
            ++seq;
            check();
            std::vector<std::byte> host(ranks * n);
            CUDA(cudaMemcpy(host.data(), recv, host.size(), cudaMemcpyDeviceToHost));
            CHECK(!std::memcmp(host.data(), payload, host.size()));
        };
        // Capture a relative ticket once and replay through both banks.
        // Reuse the idle AllGather send allocation for the sequence scalar.
        auto replay = [&](Precision precision, unsigned m) {
            auto* base = reinterpret_cast<uint64_t*>(send);
            transport.set_graph_seq_base(base);
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CUDA(cudaStreamBeginCapture(compute, cudaStreamCaptureModeThreadLocal));
            CHECK(transport.enqueue({epoch, 0, 15, m, width, false, precision},
                                    values, buf.sequence(), compute));
            CUDA(cudaStreamEndCapture(compute, &graph));
            CUDA(cudaGraphInstantiate(&exec, graph, 0));
            std::vector<float> host(size_t(m) * width);
            for (unsigned k = 0; k < 3; ++k) {
                std::fill(host.begin(), host.end(), float(r + k + 1));
                CUDA(cudaMemcpyAsync(values, host.data(), host.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, compute));
                CUDA(cudaMemcpyAsync(base, &seq, sizeof(seq), cudaMemcpyHostToDevice, compute));
                CUDA(cudaStreamSynchronize(compute));
                gate.arrive_and_wait();
                CUDA(cudaGraphLaunch(exec, compute));
                ++seq;
                check();
                CUDA(cudaMemcpy(host.data(), values, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (float value : host) CHECK(std::abs(value - float(6 + 3 * k)) < 1.e-5f);
            }
            CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphDestroy(graph));
            transport.set_graph_seq_base(nullptr);
        };
        for (unsigned m : {4, 6, 8}) {
            if (!uses_staging(ranks, transfer_path_for(config, {epoch, 0, 15, m, width, false, Precision::Bf16})))
                replay(Precision::Bf16, m);
            if (!uses_staging(ranks, transfer_path_for(config, {epoch, 0, 15, m, width, false, Precision::BlockInt8})))
                replay(Precision::BlockInt8, m);
        }
        // A partial last group per row exercises the compact scale plane.
        {
            constexpr unsigned m = 32, cols = 31, n = m * cols;
            std::vector<uint16_t> input(n * ranks), output(n * ranks);
            for (unsigned i = 0; i < input.size(); ++i) input[i] = uint16_t(0x3f00 + i % 257);
            CUDA(cudaMemcpyAsync(send, input.data() + r * n, n * 2, cudaMemcpyHostToDevice, compute));
            CHECK(transport.hdlab_comm_allgather_bf16_int8({epoch, seq, 16, m, cols},
                {reinterpret_cast<const uint16_t*>(send), n},
                {reinterpret_cast<uint16_t*>(recv), ranks * n}, buf.sequence(), compute));
            ++seq;
            check();
            CUDA(cudaMemcpy(output.data(), recv, output.size() * 2, cudaMemcpyDeviceToHost));
            double error = 0, norm = 0;
            for (unsigned i = 0; i < input.size(); ++i) {
                const double ref = detail::widen(input[i]);
                const double diff = detail::widen(output[i]) - ref;
                error += diff * diff;
                norm += ref * ref;
            }
            CHECK(std::sqrt(error / norm) < 1.e-2);
        }
        for (unsigned m : {1, 4, 6, 8, 24, 25, 64, 512, 3072}) reduce(Precision::BlockInt8, m, false, 12);
        for (unsigned m : {1, 4, 6, 8, 9, 16, 32, 64, 512, 3072}) {
            reduce(Precision::Bf16, m, false, m >= 8 && m <= 64 ? 52 : 12);
            reduce(Precision::Bf16, m, true, 2);
        }
        for (unsigned m : {1, 6, 64}) gather(m, 16);
        gather(32, 64);
        if (!r) std::puts("AllGather 16 B x 1/6/64 and ScoredPair 64 B x 32 bit_diff=0");
        for (int step = 0; step < 200; ++step) {
            if (step % 3 == 2) gather(6, 16);
            else reduce(step % 3 ? Precision::BlockInt8 : Precision::Bf16, step % 2 ? 6 : 64, false);
        }
        if (!r) std::printf("200 mixed steps passed, next sequence=%llu\n", (unsigned long long)seq);
        float bad = r == 2 ? NAN : 1.f;
        CUDA(cudaMemcpyAsync(values, &bad, sizeof(bad), cudaMemcpyHostToDevice, compute));
        CHECK(transport.enqueue({epoch, seq, 13, 1, 1}, values, buf.sequence(), compute));
        check(true);
        gate.arrive_and_wait();
        // Start a fresh epoch. Only rank zero arrives, so its ticket must time out.
        Config timeout = config;
        timeout.polls = 1024;
        Transport stalled;
        CHECK(initialize_rank(timeout, buf, epoch + 1));
        CUDA(cudaStreamSynchronize(nullptr));
        CHECK(stalled.bind(timeout, table, r, buffers));
        gate.arrive_and_wait();
        if (!r) {
            CHECK(stalled.enqueue({epoch + 1, 0, 14, 1, 1}, values, buf.sequence(), compute));
            CUDA(cudaStreamSynchronize(compute));
        }
        gate.arrive_and_wait();
        check(true);
        gate.arrive_and_wait();
        if (!r) std::puts("NaN and timeout both set error on all 3 ranks");
        CUDA(cudaFree(values));
        CUDA(cudaFree(send));
        CUDA(cudaFree(recv));
        CUDA(cudaFree(buf.data));
        for (auto event : {pack, ready, start, stop}) CUDA(cudaEventDestroy(event));
        CUDA(cudaStreamDestroy(copy));
        CUDA(cudaStreamDestroy(compute));
    }
};
} // namespace

int main() {
    std::setbuf(stdout, nullptr);
    Group g;
    g.config.allow_bf16_override = true;
    g.config.allgather_bytes_per_row = 64;
    Layout layout;
    CHECK(plan_collective(g.config, layout) && layout.stride == rows * width * 2);
    std::thread workers[ranks];
    for (unsigned r = 0; r < ranks; ++r) workers[r] = std::thread([&, r] { g.run(r, layout); });
    for (auto& worker : workers) worker.join();
}
