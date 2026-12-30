#pragma once

#include "hdlab_backend_abi.h"
#include <span>

namespace hdlab::comm {

inline constexpr uint32_t max_ranks = 4;

// All masks use logical ranks. Device IDs are CUDA ordinals, in requested order.
// A host fixture can supply this table directly, including asymmetric links.
struct ProbeTable {
    uint32_t count{};
    DeviceC devices[max_ranks]{};
    uint32_t uva_mask{};
    uint32_t shared_switch[max_ranks]{};
    uint32_t mapped[max_ranks]{};
    uint32_t l2_bytes[max_ranks]{};
    bool host_mailbox_fallback{};
};

enum class ProbeStatus {
    Ok, Invalid, Unavailable, Asymmetric, Unsupported, EnableFailed, CleanupFailed
};

uint32_t min_sm_count(const ProbeTable&);
bool all_p2p_connected(const ProbeTable&);
bool needs_host_mailbox(const ProbeTable&);
ProbeStatus validate_topology_with_fallback(const ProbeTable&, bool allow_host_fallback);
ProbeStatus validate_topology(const ProbeTable&);
bool export_probe(const ProbeTable&, ProbeC&);

enum class Mapping { Added, Existing, Failed };
class PeerAccess {
public:
    virtual ~PeerAccess() = default;
    virtual Mapping enable(int source, int peer) = 0;
    virtual bool disable(int source, int peer) = 0;
};

// Probe before placement, then map only the group admitted for initialization.
ProbeStatus enable_peers(ProbeTable&, PeerAccess&);
ProbeStatus probe_cuda(std::span<const int32_t> ids, ProbeTable&);
ProbeStatus enable_cuda_peers(ProbeTable&);

} // namespace hdlab::comm
