#include "bounce_dma.hpp"
#include "core/sm80_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#ifndef __CUDACC__
#include <sys/mman.h>
#endif

namespace hdlab {
namespace {
// Slicing by eight keeps the CRC dependency chain short for page transfers.
constexpr auto crc_table = [] {
    std::array<std::array<uint32_t, 256>, 8> table{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t v = i;
        for (auto& slice : table) {
            for (int n = 0; n < 8; ++n) v = (v >> 1) ^ ((v & 1) ? 0xedb88320U : 0);
            slice[i] = v;
        }
    }
    return table;
}();

uint32_t extend_crc(uint32_t crc, const std::byte* data, uint64_t bytes) {
    crc = ~crc;
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (bytes >= 8) {
        uint64_t x;
        std::memcpy(&x, data, sizeof(x));
        x ^= crc;
        crc = crc_table[7][x & 255] ^ crc_table[6][(x >> 8) & 255] ^
              crc_table[5][(x >> 16) & 255] ^ crc_table[4][(x >> 24) & 255] ^
              crc_table[3][(x >> 32) & 255] ^ crc_table[2][(x >> 40) & 255] ^
              crc_table[1][(x >> 48) & 255] ^ crc_table[0][x >> 56];
        data += 8;
        bytes -= 8;
    }
#endif
    for (uint64_t i = 0; i < bytes; ++i)
        crc = crc_table[0][(crc ^ std::to_integer<unsigned>(data[i])) & 255] ^ (crc >> 8);
    return ~crc;
}

struct Range {
    uintptr_t begin, end;
    bool write;
};

// Sorted by start. A read may overlap other reads in either list.
bool conflict(std::span<const Range> a, std::span<const Range> b) {
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].end > b[j].begin && b[j].end > a[i].begin &&
            (a[i].write || b[j].write)) return true;
        if (a[i].end <= b[j].end) ++i;
        else ++j;
    }
    return false;
}

bool adjacent(const DmaSegment& a, const DmaSegment& b) {
    return uintptr_t(a.src) + a.bytes == uintptr_t(b.src) &&
           uintptr_t(a.dst) + a.bytes == uintptr_t(b.dst);
}

struct Run {
    std::byte* device;
    uint64_t offset, bytes;
};

#ifdef __CUDACC__
template<bool scatter>
__global__ void move_runs(unsigned char* buffer, const Run* runs, unsigned count) {
    for (uint64_t i = blockIdx.x; i < count; i += gridDim.x) {
        auto* device = reinterpret_cast<unsigned char*>(runs[i].device);
        auto* packed = buffer + runs[i].offset;
        auto* dst = scatter ? device : packed;
        const auto* src = scatter ? packed : device;
        const uint64_t bytes = runs[i].bytes;
        uint64_t copied = 0;
        if (((uintptr_t(device) | uintptr_t(packed)) & 15) == 0) {
            auto* dst4 = reinterpret_cast<uint4*>(dst);
            const auto* src4 = reinterpret_cast<const uint4*>(src);
            for (uint64_t j = threadIdx.x; j < bytes/16; j += blockDim.x)
                __stcs(dst4+j, __ldcs(src4+j));
            copied = bytes - bytes%16;
        }
        for (uint64_t j = threadIdx.x; j < bytes-copied; j += blockDim.x)
            __stcs(dst+copied+j, __ldcs(src+copied+j));
    }
}
#endif

struct Cursor {
    size_t index{};
    uint64_t offset{};
};
struct Bank {
    std::byte* data{};
    Cursor start{};
    uint64_t bytes{}, payload{};
    size_t count{};
    std::vector<Run> runs;
#ifdef __CUDACC__
    cudaEvent_t done{};
#endif
};

struct Job {
    TransferIdC id{};
    DmaBatch batch{};
    std::vector<DmaSegment> segments;
    std::vector<Range> ranges;
    std::vector<uint32_t> crc;
    Cursor next{};
    DmaStats stats{};
    std::atomic<uint64_t> done{};
    std::atomic<bool> cancel{};
    uint32_t state{};
    DmaStatus result{};
    int native_error{};

    DmaStatus prepare(const DmaBatch& request, const DmaConfig& cfg) {
        if (request.generation != cfg.generation) return DmaStatus::Stale;
        if (request.segments.empty() || request.direction > DmaDirection::H2D ||
            request.priority > DmaPriority::Bulk) return DmaStatus::Invalid;
        if (request.segments.size() > cfg.max_segments) return DmaStatus::Capacity;
        if (request.staged && cfg.device_stage.empty()) return DmaStatus::Unsupported;
#ifndef __CUDACC__
        if (request.last_write || request.restore_ready) return DmaStatus::Unsupported;
#endif
        batch = request;
        segments.assign(request.segments.begin(), request.segments.end());
        batch.segments = segments;
        crc.assign(segments.size(), 0);
        ranges.clear();
        next = {};
        done = 0;
        cancel = false;
        state = 0;
        native_error = 0;
        result = DmaStatus::Ok;
        stats = {segments.size()};
        for (size_t i = 0; i < segments.size(); ++i) {
            const auto& s = segments[i];
            if (!s.bytes || !s.src || !s.dst || s.bytes > UINTPTR_MAX - uintptr_t(s.src) ||
                s.bytes > UINTPTR_MAX - uintptr_t(s.dst) ||
                !checked_add(stats.bytes, s.bytes, stats.bytes)) return DmaStatus::Invalid;
            ranges.push_back({uintptr_t(s.src), uintptr_t(s.src) + s.bytes, false});
            ranges.push_back({uintptr_t(s.dst), uintptr_t(s.dst) + s.bytes, true});
            if (!i || !adjacent(segments[i - 1], s)) ++stats.runs;
        }
        std::sort(ranges.begin(), ranges.end(),
                  [](Range a, Range b) { return a.begin < b.begin; });
        uintptr_t end = 0, write_end = 0;
        for (const auto& range : ranges) {
            if (range.begin < (range.write ? end : write_end)) return DmaStatus::Invalid;
            end = std::max(end, range.end);
            if (range.write) write_end = end;
        }
        if (!cfg.device_stage.empty()) {
            const auto base = uintptr_t(cfg.device_stage.data());
            const Range scratch{base, base + cfg.staging_bytes, true};
            if (conflict(ranges, {&scratch, 1})) return DmaStatus::Invalid;
        }
        return DmaStatus::Ok;
    }

    // Keep descriptors at the tail of the same pinned bank as the payload.
    // Coalescing never erases a logical checksum boundary.
    void plan(Bank& bank, uint64_t capacity) {
        bank.start = next;
        bank.bytes = bank.payload = bank.count = 0;
        while (next.index < segments.size()) {
            const auto& s = segments[next.index];
            bool merge = bank.count && adjacent(segments[next.index - 1], s);
            const size_t runs = bank.count + !merge;
            const uint64_t metadata = batch.staged && runs > 1 ? runs * sizeof(Run) : 0;
            // Only new staged runs need padding. Never leave a trailing
            // gap when the descriptor and its first byte no longer fit.
            const uint64_t pos = batch.staged && !merge ? (bank.bytes + 15) & ~uint64_t{15}
                                                        : bank.bytes;
            if (pos + metadata >= capacity) break;
            const uint64_t n = std::min(capacity - metadata - pos, s.bytes - next.offset);
            if (merge) bank.runs[bank.count - 1].bytes += n;
            else {
                auto address = batch.direction == DmaDirection::H2D ? uintptr_t(s.dst) : uintptr_t(s.src);
                bank.runs[bank.count++] = {reinterpret_cast<std::byte*>(address + next.offset),
                                           pos, n};
            }
            bank.bytes = pos + n;
            bank.payload += n;
            next.offset += n;
            if (next.offset < s.bytes) break;
            ++next.index;
            next.offset = 0;
        }
    }

    bool host_copy(Bank& bank) {
        if (!bank.count) return true;
        auto [i, offset] = bank.start;
        // Follow planned offsets so gaps never enter CRCs or user buffers.
        size_t run = 0;
        uint64_t pos = bank.runs[0].offset;
        bool valid = true;
        while (pos < bank.bytes) {
            const auto& s = segments[i];
            auto n = std::min(s.bytes - offset, bank.bytes - pos);
            if (batch.direction == DmaDirection::H2D)
                std::memcpy(bank.data + pos, static_cast<const std::byte*>(s.src) + offset, n);
            else
                std::memcpy(static_cast<std::byte*>(s.dst) + offset, bank.data + pos, n);
            crc[i] = extend_crc(crc[i], bank.data + pos, n);
            if (offset + n == s.bytes && s.verify && crc[i] != s.crc32) valid = false;
            pos += n;
            if (pos == bank.runs[run].offset + bank.runs[run].bytes && ++run < bank.count)
                pos = bank.runs[run].offset;
            offset = 0;
            ++i;
        }
        return valid;
    }
};
} // namespace

uint32_t dma_crc32(std::span<const std::byte> data) noexcept {
    return extend_crc(0, data.data(), data.size());
}

struct BounceDma::Impl {
    DmaConfig cfg;
    std::mutex mutex;
    std::condition_variable wake;
    bool started{}, stopping{};
    int fatal{};
    uint64_t sequence{};
    std::unique_ptr<Job[]> jobs;
    Bank banks[2];
#ifdef __CUDACC__
    cudaStream_t stream{};
#endif
    std::thread worker;

    explicit Impl(DmaConfig config) : cfg(config) {
        if (cfg.device_id < 0 || cfg.rank >= 32 || !cfg.generation || !cfg.queue_depth ||
            !cfg.max_segments || !cfg.staging_bytes || cfg.staging_bytes > SIZE_MAX / 2 ||
            (!cfg.device_stage.empty() &&
             (cfg.device_stage.size() < cfg.staging_bytes || cfg.staging_bytes <= sizeof(Run) ||
              cfg.staging_bytes > UINTPTR_MAX - uintptr_t(cfg.device_stage.data()) ||
              cfg.staging_bytes % alignof(Run) || uintptr_t(cfg.device_stage.data()) % alignof(Run))))
            throw std::invalid_argument("DMA configuration");
        jobs = std::make_unique<Job[]>(cfg.queue_depth);
        for (size_t i = 0; i < cfg.queue_depth; ++i) {
            jobs[i].segments.reserve(cfg.max_segments);
            jobs[i].ranges.reserve(size_t(cfg.max_segments) * 2);
            jobs[i].crc.reserve(cfg.max_segments);
        }
        for (auto& b : banks) b.runs.resize(cfg.max_segments);
        worker = std::thread(&Impl::loop, this);
        std::unique_lock lock(mutex);
        wake.wait(lock, [&] { return started; });
        if (fatal) {
            lock.unlock();
            worker.join();
            throw std::runtime_error("DMA thread initialization failed");
        }
    }

    bool initialize() {
        if (cfg.bind_thread && !cfg.bind_thread(cfg.device_id, cfg.context)) return false;
#ifdef __CUDACC__
        int low_prio = 0, high_prio = 0;
        if (cudaSetDevice(cfg.device_id) != cudaSuccess ||
            cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) != cudaSuccess ||
            cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, low_prio) != cudaSuccess)
            return false;
        for (auto& b : banks) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&b.data), cfg.staging_bytes,
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess) return false;
        }
        // Exercise the worker's pinned copy and event paths before admission.
        // Direct-only configurations have no device scratch to borrow.
        auto& bank = banks[0];
        auto* probe = cfg.device_stage.data();
        if (cfg.device_stage.empty() && cudaMalloc(&probe, 1) != cudaSuccess) return false;
        bank.data[0] = std::byte{};
        bool ok = cudaMemcpyAsync(probe, bank.data, 1, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
                  cudaMemcpyAsync(bank.data, probe, 1, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        if (!cfg.device_stage.empty() && ok) {
            // A zero run count loads both kernels without dereferencing descriptors.
            move_runs<true><<<1, 128, 0, stream>>>(nullptr, nullptr, 0);
            move_runs<false><<<1, 128, 0, stream>>>(nullptr, nullptr, 0);
            ok = cudaGetLastError() == cudaSuccess;
        }
        ok = ok && cudaEventRecord(bank.done, stream) == cudaSuccess &&
             cudaStreamWaitEvent(stream, bank.done, 0) == cudaSuccess &&
             cudaEventSynchronize(bank.done) == cudaSuccess;
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        if (cfg.device_stage.empty() && cudaFree(probe) != cudaSuccess) ok = false;
        if (!ok) return false;
#else
        for (auto& b : banks) {
            void* p = mmap(nullptr, cfg.staging_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) return false;
            b.data = static_cast<std::byte*>(p);
            if (mlock(p, cfg.staging_bytes)) return false;
        }
#endif
        return true;
    }

    void release() {
        for (auto& b : banks) {
#ifdef __CUDACC__
            if (b.done) cudaEventDestroy(b.done);
            if (b.data) cudaFreeHost(b.data);
#else
            if (b.data) munmap(b.data, cfg.staging_bytes);
#endif
        }
#ifdef __CUDACC__
        if (stream) cudaStreamDestroy(stream);
#endif
    }

    int issue(Job& job, Bank& bank) {
        const bool upload = job.batch.direction == DmaDirection::H2D;
        auto* stage = cfg.device_stage.data();
        const bool gather = job.batch.staged && bank.count > 1;
        job.stats.payload_copies += gather ? 1 : bank.count;
        ++job.stats.slices;
#ifdef __CUDACC__
        cudaError_t error = cudaSuccess;
        if (gather) {
            const size_t bytes = bank.count * sizeof(Run);
            const size_t base = cfg.staging_bytes - bytes;
            std::memcpy(bank.data + base, bank.runs.data(), bytes);
            auto* runs = reinterpret_cast<Run*>(stage + base);
            auto* buffer = reinterpret_cast<unsigned char*>(stage);
            const auto blocks = static_cast<unsigned>(std::min<size_t>(8, bank.count));
            error = cudaMemcpyAsync(runs, bank.data + base, bytes, cudaMemcpyHostToDevice, stream);
            if (error != cudaSuccess) return error;
            if (upload) {
                error = cudaMemcpyAsync(stage, bank.data, bank.bytes, cudaMemcpyHostToDevice, stream);
                if (error != cudaSuccess) return error;
                move_runs<true><<<blocks, 128, 0, stream>>>(buffer, runs, bank.count);
                error = cudaGetLastError();
            } else {
                move_runs<false><<<blocks, 128, 0, stream>>>(buffer, runs, bank.count);
                error = cudaGetLastError();
                if (error == cudaSuccess)
                    error = cudaMemcpyAsync(bank.data, stage, bank.bytes, cudaMemcpyDeviceToHost, stream);
            }
        } else {
            for (size_t i = 0; i < bank.count && error == cudaSuccess; ++i) {
                auto [device, pos, size] = bank.runs[i];
                error = upload ? cudaMemcpyAsync(device, bank.data + pos, size, cudaMemcpyHostToDevice, stream)
                               : cudaMemcpyAsync(bank.data + pos, device, size, cudaMemcpyDeviceToHost, stream);
            }
        }
        return error == cudaSuccess ? cudaEventRecord(bank.done, stream) : error;
#else
        auto* packed = gather ? stage : bank.data;
        if (gather && upload) std::memcpy(stage, bank.data, bank.bytes);
        for (size_t i = 0; i < bank.count; ++i) {
            auto [device, pos, size] = bank.runs[i];
            if (upload) std::memcpy(device, packed + pos, size);
            else std::memcpy(packed + pos, device, size);
        }
        if (gather && !upload) std::memcpy(bank.data, stage, bank.bytes);
        return 0;
#endif
    }

    // Slice bulk work every two banks. Pack bank 1 during bank 0 upload,
    // or unpack bank 0 during bank 1 download. Drain both before switching.
    int transfer(Job& job) {
        const bool upload = job.batch.direction == DmaDirection::H2D;
#ifdef __CUDACC__
        if (!job.stats.slices && job.batch.last_write) {
            auto error = cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(job.batch.last_write), 0);
            if (error != cudaSuccess) return error;
        }
#endif
        unsigned count = 0;
        int error = 0;
        while (count < 2 && job.next.index < job.segments.size() && !job.cancel) {
            auto& bank = banks[count];
            job.plan(bank, cfg.staging_bytes);
            if (upload && !job.host_copy(bank)) {
                job.result = DmaStatus::Integrity;
                break;
            }
            if (job.cancel) break;
            error = issue(job, bank);
            if (error) break;
            if (cfg.submitted) cfg.submitted(cfg.context, job.id, count);
            ++count;
        }
        for (unsigned i = 0; i < count; ++i) {
            auto& bank = banks[i];
#ifdef __CUDACC__
            auto status = cudaEventSynchronize(bank.done);
            if (status != cudaSuccess) {
                error = status;
                break;
            }
#endif
            if (!upload && !job.host_copy(bank)) job.result = DmaStatus::Integrity;
            job.done += bank.payload;
        }
#ifdef __CUDACC__
        if (!error && job.next.index == job.segments.size() && job.batch.restore_ready &&
            !job.cancel && job.result == DmaStatus::Ok) {
            auto ready = static_cast<cudaEvent_t>(job.batch.restore_ready);
            error = cudaEventRecord(ready, stream);
            if (!error) error = cudaEventSynchronize(ready);
        }
        if (error || !count) {
            auto status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess) error = status;
        }
#endif
        return error;
    }

    Job* pick() {
        Job* best = nullptr;
        for (size_t i = 0; i < cfg.queue_depth; ++i) {
            auto& j = jobs[i];
            if (!j.id.op_id || j.state) continue;
            if (!best || j.batch.priority < best->batch.priority ||
                (j.batch.priority == best->batch.priority && j.id.op_id < best->id.op_id))
                best = &j;
        }
        return best;
    }

    void loop() {
        const bool ok = initialize();
        std::unique_lock lock(mutex);
        started = true;
        if (!ok) fatal = -1;
        wake.notify_all();
        while (ok) {
            wake.wait(lock, [&] { return stopping || pick(); });
            auto* job = pick();
            if (!job) break;
            if (!fatal && !job->cancel) {
                lock.unlock();
                int error = transfer(*job);
                lock.lock();
                fatal = error;
            }
            if (fatal) {
                job->native_error = fatal;
                job->result = DmaStatus::Device;
            }
            if (job->result != DmaStatus::Ok) job->state = 3;
            else if (job->cancel) {
                job->result = DmaStatus::Canceled;
                job->state = 2;
            } else if (job->next.index == job->segments.size()) job->state = 1;
        }
        lock.unlock();
        release();
    }

    Job* find(const TransferIdC& id) {
        if (!id.op_id || id.generation != cfg.generation ||
            id.abi_version != HDLAB_ABI_VERSION || id.struct_size != sizeof(id)) return nullptr;
        for (size_t i = 0; i < cfg.queue_depth; ++i) {
            const auto& key = jobs[i].id;
            if (key.op_id == id.op_id && key.slot_generation == id.slot_generation &&
                key.namespace_epoch == id.namespace_epoch) return &jobs[i];
        }
        return nullptr;
    }
};

BounceDma::BounceDma(DmaConfig config) : impl_(std::make_unique<Impl>(config)) {}
BounceDma::~BounceDma() { shutdown(); }

DmaStatus BounceDma::enqueue(const DmaBatch& request, TransferIdC& id) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    if (p.fatal) return DmaStatus::Device;
    if (p.stopping || p.sequence == UINT64_MAX) return DmaStatus::Stale;
    Job* free = nullptr;
    for (size_t i = 0; i < p.cfg.queue_depth; ++i)
        if (!p.jobs[i].id.op_id) { free = &p.jobs[i]; break; }
    if (!free) return DmaStatus::Busy;
    auto status = free->prepare(request, p.cfg);
    if (status != DmaStatus::Ok) return status;
    for (size_t i = 0; i < p.cfg.queue_depth; ++i)
        if (p.jobs[i].id.op_id && conflict(free->ranges, p.jobs[i].ranges)) return DmaStatus::Busy;
    id = free->id = {HDLAB_ABI_VERSION, sizeof(id), p.cfg.generation, ++p.sequence,
                     request.slot_generation, request.namespace_epoch};
    p.wake.notify_one();
    return DmaStatus::Ok;
}

DmaStatus BounceDma::cancel(const TransferIdC& id) {
    std::lock_guard lock(impl_->mutex);
    auto* job = impl_->find(id);
    if (!job || job->state) return DmaStatus::Stale;
    job->cancel = true;
    return DmaStatus::Ok;
}

DmaStatus BounceDma::poll(const TransferIdC& id, CompletionC& out, std::span<uint32_t> crc,
                          DmaStats* stats) {
    std::lock_guard lock(impl_->mutex);
    auto* job = impl_->find(id);
    if (!job) return DmaStatus::Stale;
    if (job->state == 1 && !crc.empty() && crc.size() < job->crc.size()) return DmaStatus::Capacity;
    out = {};
    out.abi_version = HDLAB_ABI_VERSION;
    out.struct_size = sizeof(out);
    out.id = job->id;
    out.bundle_id = job->batch.bundle_id;
    out.bundle_generation = job->batch.bundle_generation;
    out.state = job->state;
    out.bytes_done = job->done.load();
    auto& result = out.result;
    result.abi_version = HDLAB_ABI_VERSION;
    result.struct_size = sizeof(result);
    result.rank = impl_->cfg.rank;
    result.slot_id = HDLAB_NONE;
    result.generation = out.id.generation;
    result.op_id = out.id.op_id;
    if (!out.state) return DmaStatus::Ok;
    result.code = static_cast<uint32_t>(job->result);
    result.native_code = job->native_error;
    if (out.state == 1) {
        out.completed_rank_mask = 1u << result.rank;
        if (!crc.empty()) std::copy(job->crc.begin(), job->crc.end(), crc.begin());
    } else {
        result.status_class = job->result == DmaStatus::Device ?
                              HDLAB_FATAL_STICKY_CUDA : HDLAB_RECOVERABLE_REJECTED;
    }
    if (stats) *stats = job->stats;
    job->id = {};
    return DmaStatus::Ok;
}

void BounceDma::shutdown() {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->stopping = true;
        impl_->wake.notify_one();
    }
    if (impl_->worker.joinable()) impl_->worker.join();
}

} // namespace hdlab
