#include "topology_probe.hpp"
#include "core/platform_os.hpp"

#include <climits>
#ifdef __CUDACC__
#include <cuda.h>
#include <cuda_runtime.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#endif

namespace hdlab::comm {
namespace {
bool valid_count(size_t n) { return n >= 1 && n <= max_ranks; }
} // namespace

uint32_t min_sm_count(const ProbeTable& t) {
    if (!valid_count(t.count)) return 0;
    uint32_t result = t.devices[0].sm_count;
    for (uint32_t i = 1; i < t.count; ++i)
        if (t.devices[i].sm_count < result) result = t.devices[i].sm_count;
    return result;
}

bool all_p2p_connected(const ProbeTable& t) {
    if (!valid_count(t.count)) return false;
    const uint32_t all = (1u << t.count) - 1;
    if (t.count > 1 && t.uva_mask != all) return false;
    for (uint32_t i = 0; i < t.count; ++i)
        if (t.devices[i].peer_mask != (all ^ (1u << i))) return false;
    return true;
}

bool needs_host_mailbox(const ProbeTable& t) {
    return valid_count(t.count) && t.count > 1 && !all_p2p_connected(t);
}

ProbeStatus validate_topology(const ProbeTable& t) {
    return validate_topology_with_fallback(t, false);
}

ProbeStatus validate_topology_with_fallback(const ProbeTable& t, bool allow_host_fallback) {
    if (!valid_count(t.count)) return ProbeStatus::Invalid;
    const uint32_t all = (1u << t.count) - 1;
    if (t.count > 1 && t.uva_mask != all) return ProbeStatus::Unsupported;
    // Mapped host memory still requires UVA, but no peer links or peer atomics.
    const bool host = allow_host_fallback && needs_host_mailbox(t);
    for (uint32_t i = 0; i < t.count; ++i) {
        const auto& d = t.devices[i];
        const uint32_t others = all ^ (1u << i);
        if (d.abi_version != HDLAB_ABI_VERSION || d.struct_size != sizeof(DeviceC) ||
            d.rank != i || d.device_id > INT_MAX || !d.sm_count || !d.pcie_gen ||
            !d.pcie_width || !d.total_bytes || d.available_bytes > d.total_bytes ||
            ((d.peer_mask | d.atomic_mask | t.mapped[i]) & ~others))
            return ProbeStatus::Invalid;
        for (uint32_t j = 0; j < i; ++j) {
            const auto& p = t.devices[j];
            if (p.device_id == d.device_id) return ProbeStatus::Invalid;
            if (host) continue;
            if (((p.peer_mask >> i) & 1) != ((d.peer_mask >> j) & 1) ||
                ((p.atomic_mask >> i) & 1) != ((d.atomic_mask >> j) & 1))
                return ProbeStatus::Asymmetric;
        }
    }
    return host || all_p2p_connected(t) ? ProbeStatus::Ok : ProbeStatus::Unsupported;
}

bool export_probe(const ProbeTable& t, ProbeC& out) {
    if (validate_topology_with_fallback(t, t.host_mailbox_fallback) != ProbeStatus::Ok ||
        out.abi_version != HDLAB_ABI_VERSION ||
        out.struct_size != sizeof(ProbeC) || !out.devices || out.device_capacity < t.count ||
        reinterpret_cast<uintptr_t>(out.devices) % alignof(DeviceC))
        return false;
    for (uint32_t i = 0; i < t.count; ++i) out.devices[i] = t.devices[i];
    out.device_count = t.count;
    return true;
}

ProbeStatus enable_peers(ProbeTable& t, PeerAccess& access) {
    for (auto& mask : t.mapped) mask = 0;
    const auto status = validate_topology_with_fallback(t, t.host_mailbox_fallback);
    if (t.host_mailbox_fallback || status != ProbeStatus::Ok) return status;
    uint32_t added[max_ranks]{};
    for (uint32_t i = 0; i < t.count; ++i) {
        for (uint32_t j = 0; j < t.count; ++j) {
            if (i == j) continue;
            const auto result = access.enable(t.devices[i].device_id, t.devices[j].device_id);
            if (result == Mapping::Added) added[i] |= 1u << j;
            if (result != Mapping::Failed) continue;
            bool clean = true;
            for (uint32_t a = 0; a < t.count; ++a) {
                for (uint32_t b = 0; b < t.count; ++b) {
                    if (added[a] & (1u << b))
                        clean &= access.disable(t.devices[a].device_id, t.devices[b].device_id);
                }
            }
            return clean ? ProbeStatus::EnableFailed : ProbeStatus::CleanupFailed;
        }
    }
    for (uint32_t i = 0; i < t.count; ++i) t.mapped[i] = t.devices[i].peer_mask;
    return ProbeStatus::Ok;
}

#ifdef __CUDACC__
namespace {
#ifdef _WIN32
bool read_link(int id, DeviceC& d) {
    char bus[32]{};
    return cudaDeviceGetPCIBusId(bus, sizeof(bus), id) == cudaSuccess &&
           platform::query_nvml_pcie_link(bus, d.pcie_gen, d.pcie_width);
}
#else
// Linux exposes the negotiated link on the PCI function. The common ancestor
// above the downstream ports identifies ranks sharing an upstream switch.
bool read_link(int id, DeviceC& d, char (&upstream)[PATH_MAX]) {
    char bus[32]{};
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), id) != cudaSuccess) return false;
    for (char& c : bus) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    char path[128]{};
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s", bus);
    if (!::realpath(path, upstream)) return false;
    for (int level = 0; level < 2; ++level) {
        char* slash = std::strrchr(upstream, '/');
        if (!slash) return false;
        *slash = '\0';
    }
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/current_link_width", bus);
    auto* file = std::fopen(path, "r");
    if (!file) return false;
    const int fields = std::fscanf(file, "%u", &d.pcie_width);
    std::fclose(file);
    if (fields != 1) return false;
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/current_link_speed", bus);
    file = std::fopen(path, "r");
    if (!file) return false;
    double speed = 0;
    const int speeds = std::fscanf(file, "%lf", &speed);
    std::fclose(file);
    if (speeds != 1) return false;
    constexpr double gt_per_s[] = {2.5, 5, 8, 16, 32, 64, 128};
    for (double gt : gt_per_s) {
        ++d.pcie_gen;
        if (gt == speed) return true;
    }
    return false;
}

#endif

ProbeStatus enumerate(std::span<const int32_t> ids, ProbeTable& t) {
    int visible = 0;
    if (cudaGetDeviceCount(&visible) != cudaSuccess) return ProbeStatus::Unavailable;
#ifndef _WIN32
    char upstream[max_ranks][PATH_MAX]{};
#endif
    t.count = static_cast<uint32_t>(ids.size());
    for (uint32_t i = 0; i < t.count; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= visible) return ProbeStatus::Invalid;
        for (uint32_t j = 0; j < i; ++j)
            if (id == ids[j]) return ProbeStatus::Invalid;
        auto& d = t.devices[i];
        d.abi_version = HDLAB_ABI_VERSION;
        d.struct_size = sizeof(DeviceC);
        d.rank = i;
        d.device_id = id;
        cudaDeviceProp prop{};
        size_t available = 0, total = 0;
        if (cudaSetDevice(id) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, id) != cudaSuccess ||
            cudaMemGetInfo(&available, &total) != cudaSuccess ||
#ifdef _WIN32
            !read_link(id, d))
#else
            !read_link(id, d, upstream[i]))
#endif
            return ProbeStatus::Unavailable;
        if (prop.major < 8) return ProbeStatus::Unsupported;
        d.sm_count = prop.multiProcessorCount;
        t.l2_bytes[i] = prop.l2CacheSize;
        d.available_bytes = available;
        d.total_bytes = total;
        if (prop.unifiedAddressing) t.uva_mask |= 1u << i;
    }
    for (uint32_t i = 0; i < t.count; ++i) {
        for (uint32_t j = 0; j < t.count; ++j) {
            if (i == j) continue;
#ifndef _WIN32
            // A bare PCI root (pciDDDD:BB) is not a switch function.
            const auto* bridge = std::strrchr(upstream[i], '/');
            if (bridge && std::strchr(bridge, '.') && std::strcmp(upstream[i], upstream[j]) == 0)
                t.shared_switch[i] |= 1u << j;
#endif
            int direct = 0, native = 0;
            if (cudaDeviceCanAccessPeer(&direct, ids[i], ids[j]) != cudaSuccess ||
                (direct && cudaDeviceGetP2PAttribute(&native, cudaDevP2PAttrNativeAtomicSupported,
                                                     ids[i], ids[j]) != cudaSuccess))
                return ProbeStatus::Unavailable;
            if (direct) t.devices[i].peer_mask |= 1u << j;
            if (native) t.devices[i].atomic_mask |= 1u << j;
        }
    }
    t.host_mailbox_fallback = needs_host_mailbox(t);
    return validate_topology_with_fallback(t, t.host_mailbox_fallback);
}

class RuntimePeers final : public PeerAccess {
    Mapping enable(int source, int peer) override {
        if (cudaSetDevice(source) != cudaSuccess) return Mapping::Failed;
        const auto result = cudaDeviceEnablePeerAccess(peer, 0);
        if (result == cudaSuccess) return Mapping::Added;
        if (result != cudaErrorPeerAccessAlreadyEnabled) return Mapping::Failed;
        (void)cudaGetLastError();
        return Mapping::Existing;
    }
    bool disable(int source, int peer) override {
        CUcontext target{};
        return cudaSetDevice(peer) == cudaSuccess && cuCtxGetCurrent(&target) == CUDA_SUCCESS &&
               cudaSetDevice(source) == cudaSuccess && cuCtxDisablePeerAccess(target) == CUDA_SUCCESS;
    }
};
} // namespace

ProbeStatus probe_cuda(std::span<const int32_t> ids, ProbeTable& out) {
    if (!valid_count(ids.size())) return ProbeStatus::Invalid;
    int saved = 0;
    if (cudaGetDevice(&saved) != cudaSuccess) return ProbeStatus::Unavailable;
    ProbeTable candidate{};
    const auto result = enumerate(ids, candidate);
    if (cudaSetDevice(saved) != cudaSuccess) return ProbeStatus::CleanupFailed;
    if (result == ProbeStatus::Ok) out = candidate;
    return result;
}

ProbeStatus enable_cuda_peers(ProbeTable& t) {
    int saved = 0;
    if (cudaGetDevice(&saved) != cudaSuccess) return ProbeStatus::Unavailable;
    RuntimePeers access;
    const auto status = enable_peers(t, access);
    if (cudaSetDevice(saved) == cudaSuccess) return status;
    for (auto& mask : t.mapped) mask = 0;
    return ProbeStatus::CleanupFailed;
}
#else
ProbeStatus probe_cuda(std::span<const int32_t>, ProbeTable&) { return ProbeStatus::Unavailable; }
ProbeStatus enable_cuda_peers(ProbeTable&) { return ProbeStatus::Unavailable; }
#endif

} // namespace hdlab::comm
