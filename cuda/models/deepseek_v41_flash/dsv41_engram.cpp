#include "dsv41_engram.hpp"
#include "dsv41_index.hpp"
#include <cerrno>
#include <cstring>
#include <system_error>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <cstdio>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <unistd.h>
#include <fcntl.h>

namespace hdlab::dsv41 {
namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void gpu(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
constexpr uint64_t sizes[]{384006168, 384016682};
DispatchStatus pack(const TableDescriptor&, std::span<const StorageView> parts, MatrixView out, Workspace) {
    for (unsigned r = 0; r < out.rows; ++r)
        for (int j = 0; j < 2; ++j)
            memcpy(static_cast<uint8_t*>(out.data) + 264 * r + (j ? 256 : 0),
                   static_cast<const uint8_t*>(parts[j].data) + r * parts[j].stride_bytes, j ? 8 : 256);
    return DispatchStatus::Ok;
}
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
void admit(uint64_t bytes, bool bound) {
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
    require(available > bytes + (8ull << 30), "insufficient table headroom");
}
} // namespace
EngramTables::EngramTables(const std::string& dir, uint32_t max_tokens, TableMode mode, uint64_t cache,
                           bool require_mlock)
    : capacity(max_tokens) {
    require(capacity && capacity <= 262144 && cache <= 1ull << 39 && mode <= TableMode::NvmeCache,
            "bad table options");
    gpu(cudaGetDevice(&owner));
    int hot = mode == TableMode::Ram ? 2 : mode == TableMode::Hybrid ? 1 : 0;
    const uint64_t stage = size_t(capacity) * 24 * 264;
    const uint64_t resident = (hot ? sizes[0] * 264 : 0) + (hot == 2 ? sizes[1] * 264 : 0);
    const uint64_t caches = (2 - hot) * cache;
    const char* setting = std::getenv("HDLAB_ENGRAM_MLOCK");
    const bool unlocked = setting && std::strcmp(setting, "0") == 0;
    const bool lock = (require_mlock || !unlocked) && can_lock(resident + caches + 4 * stage + 65536);
    require(lock || !require_mlock, "table admission exceeds locked memory limit");
    NodePolicy policy;
    admit(resident + caches + 4 * stage, policy.bound);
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
                        i < hot ? PinKind::PinnedMlock : PinKind::EvictableCache};
        }
        TableDescriptor desc{};
        desc.layer = layer;
        desc.table_id = layer;
        desc.width = 256;
        desc.row_count = sizes[i];
        desc.scale_group = 32;
        desc.parts = parts;
        desc.format = QuantFormatId::Fp8E4M3;
        desc.decode = pack;
        desc.mode = i < hot ? (lock ? TableMode::Ram : TableMode::PageCache) : TableMode::NvmeCache;
        desc.cache_bytes = cache;
        TableStoreOptions opts{};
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
            opts.lock_row_cache = false;
            stores[i] = std::make_unique<TieredTableStore>(desc, opts);
        }
    }
    gpu(cudaHostAlloc(&staging[0], stage, cudaHostAllocPortable));
    auto rc = cudaHostAlloc(&staging[1], stage, cudaHostAllocPortable);
    if (rc != cudaSuccess) {
        cudaFreeHost(staging[0]);
        gpu(rc);
    }
}
void EngramTables::wait(bool second, int rank, cudaStream_t consumer) const {
    require(rank >= 0 && rank < 3 && consumer && done[second][rank], "missing table event");
    gpu(cudaStreamWaitEvent(consumer, done[second][rank], 0));
}
EngramTables::~EngramTables() {
    for (int i = 0; i < 2; ++i) {
        for (auto event : done[i])
            if (event) {
                cudaEventSynchronize(event);
                cudaEventDestroy(event);
            }
        cudaFreeHost(staging[i]);
    }
}
void EngramTables::broadcast(int layer, std::span<const HashRow> rows, uint64_t gen,
                             std::span<const Destination, 3> dst) {
    require((layer == 1 || layer == 14) && rows.size() <= capacity && !rows.empty(), "bad table request");
    DeviceGuard guard;

    gpu(cudaSetDevice(owner));
    int i = layer == 14;
    for (auto event : done[i])
        if (event) gpu(cudaEventSynchronize(event));
    std::vector<uint64_t> ids;
    ids.reserve(rows.size() * 24);
    for (auto& row : rows)
        ids.insert(ids.end(), row[i].begin(), row[i].end());
    MatrixView out{staging[i], ids.size() * 264, 264, uint32_t(ids.size()), 256, 1, Dtype::U8};
    if (stores[i]->lookup(ids, gen, out, {}) != DispatchStatus::Ok) {
        int error = stores[i]->stats().io.last_errno;
        throw std::system_error(error ? error : EIO, std::generic_category(), "table lookup");
    }
    for (int r = 0; r < 3; ++r) {
        auto [dev, ptr, stream] = dst[r];
        require(stream && ptr, "missing DMA stream or buffer");
        gpu(cudaSetDevice(dev));
        if (!done[0][r] && !done[1][r]) devices[r] = dev;
        if (!done[i][r]) {
            gpu(cudaEventCreateWithFlags(&done[i][r], cudaEventDisableTiming));
        }
        require(devices[r] == dev, "changed rank device");
        gpu(cudaMemcpyAsync(ptr, staging[i], out.bytes, cudaMemcpyHostToDevice, stream));
        auto status = cudaEventRecord(done[i][r], stream);
        if (status != cudaSuccess) {
            cudaStreamSynchronize(stream);
            gpu(status);
        }
    }
}
} // namespace hdlab::dsv41
