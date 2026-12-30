#include "dsv41_engram.hpp"
#include "dsv41_index.hpp"
#include "core/timetable.hpp"
#include <cerrno>
#include <cstring>
#include <system_error>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <cstdio>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/mman.h>
#include <atomic>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <unistd.h>
#include <fcntl.h>

namespace hdlab::dsv41 {
namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void gpu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
constexpr uint64_t sizes[]{384006168, 384016682};
struct DeviceGuard {
    int prior;
    DeviceGuard() { gpu(cudaGetDevice(&prior)); }
    ~DeviceGuard() { cudaSetDevice(prior); }
};
struct NodePolicy {
    unsigned long previous{}, node = 2;
    int mode{};
    bool bound{};
    NodePolicy() {
        if (syscall(SYS_get_mempolicy, &mode, &previous, 64, nullptr, 0) == 0)
            bound = syscall(SYS_set_mempolicy, MPOL_BIND, &node, 64) == 0;
    }
    ~NodePolicy() {
        if (bound) syscall(SYS_set_mempolicy, mode, previous ? &previous : nullptr, 64);
    }
};
uint64_t memory_bytes(const char* path, const char* key, uint64_t unit = 1024) {
    std::ifstream file(path);
    std::string name;
    while (file >> name) {
        if (name == "Node") file >> name >> name;
        if (name == key) {
            uint64_t value{};
            file >> value;
            return value * unit;
        }
        std::getline(file, name);
    }
    return 0;
}
bool can_lock(uint64_t bytes) {
    rlimit limit{};
    uint64_t used = memory_bytes("/proc/self/status", "VmLck:");
    return !getrlimit(RLIMIT_MEMLOCK, &limit) && limit.rlim_cur >= used && limit.rlim_cur - used >= bytes;
}
uint64_t available_bytes(bool bound) {
    uint64_t available = memory_bytes("/proc/meminfo", "MemAvailable:");
    if (bound) {
        constexpr auto node = "/sys/devices/system/node/node1/meminfo";
        // Clean active and inactive file pages can be reclaimed by the warmup pass.
        auto free = memory_bytes(node, "MemFree:");
        auto files = memory_bytes(node, "Inactive(file):") + memory_bytes(node, "Active(file):");
        auto dirty = memory_bytes(node, "Dirty:") + memory_bytes(node, "Writeback:");
        available = std::min(available, free + files - std::min(files, dirty));
    }
    uint64_t maximum, current;
    // A parent slice can impose a finite limit on an unlimited scope.
    std::string entry;
    std::ifstream groups("/proc/self/cgroup");
    while (std::getline(groups, entry))
        if (entry.starts_with("0::/")) {
            const std::filesystem::path root("/sys/fs/cgroup");
            auto group = root / entry.substr(4);
            while (group != group.root_path()) {
                if (std::ifstream(group / "memory.max") >> maximum &&
                    std::ifstream(group / "memory.current") >> current) {
                    auto stat = (group / "memory.stat").string();
                    // memory.stat reports bytes, unlike /proc/meminfo.
                    auto field = [&](const char* name) { return memory_bytes(stat.c_str(), name, 1); };
                    auto file = field("active_file") + field("inactive_file");
                    auto dirty = field("file_dirty") + field("file_writeback");
                    current -= std::min(current, file - std::min(file, dirty));
                    available = std::min(available, maximum - std::min(maximum, current));
                }
                if (group == root) break;
                group = group.parent_path();
            }
        }
    return available;
}
} // namespace
// TieredTableStore serializes on a single mutable gather. Keep the original
// read-only shard instead for resident L1, without a second mapping or gather.
struct EngramTables::Resident {
    safetensors::MappedShard shard;
    platform::OsFile file;
    uint64_t bytes{};
    bool locked{};
    const uint8_t *weight, *scale;

    Resident(safetensors::MappedShard&& mapping, const std::string& path, const TablePart (&parts)[2],
             bool lock, bool required)
        : shard(std::move(mapping)),
          weight(shard.base() + parts[0].offset), scale(shard.base() + parts[1].offset) {
        require(file.open(path) && file.size(bytes), "cannot stat resident table");
        require(parts[0].offset + parts[0].length <= parts[1].offset ||
                parts[1].offset + parts[1].length <= parts[0].offset, "overlapping table parts");
        if (lock) {
            for (const auto& part : parts) {
                if (!mlock(shard.base() + part.offset, part.length)) continue;
                if (required || (errno != ENOMEM && errno != EPERM && errno != EAGAIN))
                    throw std::system_error(errno, std::generic_category(), "lock resident table");
                for (const auto& range : parts)
                    munlock(shard.base() + range.offset, range.length);
                lock = false;
                break;
            }
        }
        locked = lock;
        if (locked) return;
        // Warm and verify once at admission. Per-row mincore probes serialize
        // on the VM and cannot prevent eviction between a probe and memcpy.
        const size_t page = platform::page_size();
        for (const auto& part : parts) {
            auto offset = part.offset / page * page;
            auto end = (part.offset + part.length + page - 1) / page * page;
            auto* base = const_cast<uint8_t*>(shard.base()) + offset;
            (void)madvise(base, end - offset, MADV_WILLNEED);
            const volatile uint8_t* touch = base;
            for (size_t j = 0; j < end - offset; j += page) (void)touch[j];
            std::array<unsigned char, 4096> bits;
            for (size_t j = 0; j < end - offset; j += bits.size() * page) {
                size_t n = std::min(bits.size(), (end - offset - j) / page);
                for (int attempt = 0; attempt < 2; ++attempt) {
                    if (mincore(base + j, n * page, bits.data()))
                        throw std::system_error(errno, std::generic_category(), "verify resident table");
                    bool missing = false;
                    for (size_t k = 0; k < n; ++k) {
                        if (bits[k] & 1) continue;
                        require(!attempt, "table page missing after warmup");
                        (void)touch[j + k * page];
                        missing = true;
                    }
                    if (!missing) break;
                }
            }
        }
    }

    void lookup(ResidentGather& reader, std::span<const HashRow> rows, std::span<uint8_t> dst) {
        uint64_t current{};
        require(file.size(current) && current == bytes, "resident table size changed");
        require(reader.gather(rows, dst), "bad resident table request");
    }
};

TableStats EngramTables::stats(bool second) const {
    if (stores[second]) return stores[second]->stats();
    TableStats result{};
    result.major_faults = gather[second]->major_faults();
    return result;
}

EngramTables::EngramTables(const std::string& dir, uint32_t max_tokens, std::span<const int> devices,
                           TableMode mode, uint64_t cache, bool require_mlock, const EngramTables* primary)
    : capacity(max_tokens), device_ids_(engram_devices(devices)), tp_size_(int(devices.size())) {
    require(capacity && capacity <= 262144 && cache <= 1ull << 39 && mode <= TableMode::NvmeCache,
            "bad table options");
    int hot = mode == TableMode::Ram ? 2 : mode == TableMode::Hybrid ? 1 : 0;
    const uint64_t stage = size_t(capacity) * 24 * 264;
    NodePolicy policy;
    const auto available = available_bytes(policy.bound);
    const auto headroom = std::max<uint64_t>(8ull << 30, available / 10);
    const auto budget = available - std::min(available, headroom);
    const char* setting = std::getenv("HDLAB_ENGRAM_MLOCK");
    const bool unlocked = setting && std::strcmp(setting, "0") == 0;
    // Prefix checkpoint retention does not select table placement. Even
    // one raw table exceeds 64 GiB. Admit both only against actual bytes.
    const uint64_t both = (sizes[0] + sizes[1]) * 264 + 5 * stage + 65536;
    if (primary) {
        hot = int(bool(primary->resident_table[0])) + int(bool(primary->resident_table[1]));
        cache = std::min<uint64_t>(cache, 64ull << 20);
    } else if (mode == TableMode::Hybrid && !unlocked && both <= budget && can_lock(both)) {
        mode = TableMode::Ram;
        hot = 2;
    }
    bool pin_l14_scale = mode == TableMode::Hybrid && hot == 1 && !primary;
    uint64_t resident = primary ? 0 : (hot ? sizes[0] * 264 : 0) +
        (hot == 2 ? sizes[1] * 264 : (pin_l14_scale ? sizes[1] * 8 : 0));
    if (pin_l14_scale && !require_mlock && resident + cache + 5 * stage > budget) {
        hot = 0;
        resident = 0;
        pin_l14_scale = false;
    }
    const uint64_t caches = (2 - hot) * cache;
    const bool lock = (require_mlock || !unlocked) && can_lock(resident + caches + 4 * stage + 65536);
    require(lock || !require_mlock, "table admission exceeds locked memory limit");
    require(resident + caches + (hot ? 5 : 4) * stage <= budget, "insufficient table headroom");
    ids.resize(size_t(capacity) * 24);
    unique.reserve(capacity);
    for (auto& keys : staged_keys) keys.reserve(capacity);
    if (hot) compact_rows.resize(stage);
    const auto files = checkpoint::read_index(dir, [](const std::string& key) {
        return key.starts_with("layers.1.engram.embed.") || key.starts_with("layers.14.engram.embed.");
    });
    for (int i = 0; i < 2; ++i) {
        int layer = i ? 14 : 1;
        auto prefix = "layers." + std::to_string(layer) + ".engram.embed.";
        const std::string weight_key = prefix + "weight";
        const auto& name = checkpoint::file_for(files, weight_key);
        require(name == checkpoint::file_for(files, prefix + "scale"), "embedding parts must share a file");
        auto path = dir + "/" + name;
        safetensors::MappedShard shard;
        std::unordered_map<std::string, safetensors::TensorView> tensors;
        errno = 0;
        if (!shard.open(path, tensors, {}))
            throw std::system_error(errno ? errno : EINVAL, std::generic_category(), path);
        TablePart parts[2];
        for (int j = 0; j < 2; ++j) {
            auto& t = tensors.at(prefix + (j ? "scale" : "weight"));
            uint64_t width = j ? 8 : 256;
            require(t.dtype == (j ? safetensors::Dtype::E8M0 : safetensors::Dtype::E4M3) &&
                        t.shape == std::vector<int64_t>{int64_t(sizes[i]), int64_t(width)},
                    "bad embedding shape");
            parts[j] = {uint64_t(t.data - shard.base()),
                        t.nbytes,
                        width,
                        width,
                        1,
                        j ? Dtype::E8M0 : Dtype::Fp8E4M3,
                        (i < hot || (pin_l14_scale && i == 1 && j == 1 && lock))
                            ? PinKind::PinnedMlock
                            : PinKind::EvictableCache};
        }
        if (i < hot) {
            auto& table = resident_table[i];
            table = primary ? primary->resident_table[i] :
                std::make_shared<Resident>(std::move(shard), path, parts, lock, require_mlock);
            gather[i] = std::make_unique<ResidentGather>(table->weight, table->scale, sizes[i], pool, i);
            std::fprintf(stderr, "engram_table layer=%d mode=%s shared=%d bytes=%llu\n", layer,
                         table->locked ? "ram" : "page_cache", int(primary != nullptr),
                         static_cast<unsigned long long>(sizes[i] * 264));
            continue;
        }
        TableDescriptor desc{};
        desc.layer = layer;
        desc.table_id = layer;
        desc.width = 256;
        desc.row_count = sizes[i];
        desc.scale_group = 32;
        desc.parts = parts;
        desc.format = QuantFormatId::Fp8E4M3;
        desc.decode = pack_engram;
        desc.mode = i < hot ? (lock ? TableMode::Ram : TableMode::PageCache)
                            : (pin_l14_scale && lock ? TableMode::Hybrid : TableMode::NvmeCache);
        desc.cache_bytes = cache;
        TableStoreOptions opts{};
        opts.lookup_pool = &pool;
        opts.max_rows = capacity * 24;
        opts.lock_row_cache = lock || (!unlocked && can_lock(caches + 4 * stage + 65536));
        struct File {
            int fd;
            ~File() { if (fd >= 0) close(fd); }
        } file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        if (file.fd < 0) throw std::system_error(errno, std::generic_category(), path);
        opts.fd = file.fd;
        try {
            stores[i] = std::make_unique<TieredTableStore>(desc, opts);
        } catch (const std::system_error& e) {
            // The effective lock budget can change after admission.
            if (require_mlock || (i < hot ? !lock : !opts.lock_row_cache) ||
                (e.code().value() != ENOMEM && e.code().value() != EPERM && e.code().value() != EAGAIN))
                throw;
            if (i < hot) desc.mode = TableMode::PageCache;
            else if (desc.mode == TableMode::Hybrid) {
                desc.mode = TableMode::NvmeCache;
                parts[1].backing = PinKind::EvictableCache;
                desc.parts = parts;
            }
            opts.lock_row_cache = false;
            stores[i] = std::make_unique<TieredTableStore>(desc, opts);
        }
    }
    DeviceGuard guard;
    try {
        for (auto& buffer : staging) gpu(cudaHostAlloc(&buffer, stage, cudaHostAllocPortable));
        gpu(cudaHostAlloc(&host_words_, sizeof(*host_words_), cudaHostAllocPortable | cudaHostAllocMapped));
        std::construct_at(host_words_);
        for (int rank = 0; rank < tp_size_; ++rank) {
            gpu(cudaSetDevice(device_ids_[rank]));
            gpu(cudaHostGetDevicePointer(&mapped_[rank], host_words_, 0));
            for (auto& events : done)
                gpu(cudaEventCreateWithFlags(&events[rank], cudaEventDisableTiming));
        }
    } catch (...) {
        release();
        throw;
    }
}
EngramGate EngramTables::gate(bool second, int rank) const {
    require(rank >= 0 && rank < tp_size_, "invalid Engram rank");
    return {mapped_[rank], rank, second};
}
bool EngramTables::aborted() const {
    return std::atomic_ref(host_words_->abort).load(std::memory_order_acquire) != 0;
}
void EngramTables::wait(bool second, int rank, cudaStream_t consumer) const {
    auto view = gate(second, rank);
    require(consumer && recorded[second][rank], "missing table generation");
    gpu(engram_gate_acquire(view, submitted_[second] - 1, consumer));
    // Legacy engram() has no abort argument. Even after a timeout it must
    // never read an in-flight DMA. This stream dependency does not block
    // the host. Early consumers use gate() directly, before event recording.
    gpu(cudaStreamWaitEvent(consumer, done[second][rank], 0));
}
EngramTables::~EngramTables() { release(); }
void EngramTables::release() noexcept {
    for (int i = 0; i < 2; ++i) {
        for (auto event : done[i])
            if (event) {
                cudaEventSynchronize(event);
                cudaEventDestroy(event);
            }
        if (staging[i]) cudaFreeHost(staging[i]);
    }
    if (host_words_) cudaFreeHost(host_words_);
}
void EngramTables::stage_next(int i,std::span<const HashRow> rows,uint64_t gen) {
    require(unsigned(i)<2 && !rows.empty() && rows.size()<=capacity,"invalid Engram lookahead");
    staged_keys[i].clear();
    gather_rows(i,rows,gen);
    staged_keys[i].assign(rows.begin(),rows.end());
}

void EngramTables::gather_rows(int i,std::span<const HashRow> rows,uint64_t gen) {
    timetable::Span reuse(i ? "drv_l14_reuse" : "drv_l1_reuse");
    const size_t count = rows.size() * 24;
    const size_t bytes = count * 264;
    const char* early = std::getenv("HDLAB_ENGRAM_EARLY");
    const bool dedup = rows.size() >= 8 && (!early || *early != '0');
    const auto needed = dedup ? unique.compact(pool,rows,i,ids) : count;
    if (stores[i] && !dedup) {
        auto next = ids.begin();
        for (const auto& row : rows)
            next = std::copy(row[i].begin(), row[i].end(), next);
    }
    // The previous DMA owns staging until every rank has finished reading.
    for (int r = 0; r < tp_size_; ++r)
        if (recorded[i][r]) gpu(cudaEventSynchronize(done[i][r]));
    reuse.end();
    timetable::Span lookup(i ? "drv_l14_lookup" : "drv_l1_lookup",
                           stores[i] ? "tiered" : (resident_table[i]->locked ? "locked" : "page_cache"));
    // The single broadcast producer owns this scratch through lookup and
    // expansion. Never expand in-place concurrently with a compact read.
    const bool parallel = needed != count && !compact_rows.empty() && count >= LookupPool::threshold;
    auto* target = parallel ? compact_rows.data() : staging[i];
    if (!stores[i]) {
        resident_table[i]->lookup(*gather[i], dedup ? unique.resident(needed) : rows, {target, bytes});
    } else {
        MatrixView out{target, bytes, 264, uint32_t(needed), 256, 1, Dtype::U8};
        if (stores[i]->lookup({ids.data(), needed}, gen, out, {&pool, sizeof(pool)}) != DispatchStatus::Ok) {
            int error = stores[i]->stats().io.last_errno;
            throw std::system_error(error ? error : EIO, std::generic_category(), "table lookup");
        }
    }
    if (parallel) {
        pool.ranges(count, [&](unsigned, size_t first, size_t end) noexcept {
            unique.expand_range(target, staging[i], first, end);
        });
    }
    else if (needed != count) unique.expand(staging[i],count);
    lookup.end();
}

void EngramTables::broadcast(int layer, std::span<const HashRow> rows, uint64_t gen,
                             std::span<const Destination> dst) {
    require((layer == 1 || layer == 14) && rows.size() <= capacity && !rows.empty(), "bad table request");
    const int i = layer == 14;
    require(!aborted(), "Engram gate aborted");
    require(dst.size() == size_t(tp_size_), "invalid destination count");
    require(gen != UINT64_MAX && gen + 1 > submitted_[i], "stale Engram generation");
    for (int r = 0; r < tp_size_; ++r) {
        require(dst[r].stream && dst[r].rows, "missing DMA stream or buffer");
        require(dst[r].device == device_ids_[r], "changed rank device");
    }
    auto &keys=staged_keys[i];
    const bool hit=keys.size()==rows.size() && std::equal(rows.begin(),rows.end(),keys.begin(),
        [i](const HashRow& x,const HashRow& y){return x[i]==y[i];});
    keys.clear();
    if (!hit) gather_rows(i,rows,gen);
    const size_t bytes=rows.size()*24*264;
    timetable::Span submit(i ? "drv_l14_submit" : "drv_l1_submit");
    DeviceGuard guard;
    for (int r = 0; r < tp_size_; ++r) {
        auto [dev, ptr, stream, gate_stream] = dst[r];
        if (r || dev != guard.prior) gpu(cudaSetDevice(dev));
        gpu(cudaMemcpyAsync(ptr, staging[i], bytes, cudaMemcpyHostToDevice, stream));
        auto status = gate_stream ? cudaSuccess : engram_gate_release(gate(i, r), gen, stream);
        // Retain the event for host staging reuse and legacy consumers.
        if (status == cudaSuccess) status = cudaEventRecord(done[i][r], stream);
        if (status != cudaSuccess) {
            cudaStreamSynchronize(stream);
            gpu(status);
        }
        recorded[i][r] = true;
        if (gate_stream) {
            gpu(cudaStreamWaitEvent(gate_stream, done[i][r], 0));
            gpu(engram_gate_release(gate(i, r), gen, gate_stream));
        }
    }
    submitted_[i] = gen + 1;
}
} // namespace hdlab::dsv41
