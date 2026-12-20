#ifndef HDLAB_MOCK_DRIVER
#include "models/registry.hpp"

namespace hdlab::abi {
// Older registries select only by name and execution mode. Link this archive
// last so a registry with a manifest factory never pulls in this adapter.
// Probe still receives the original manifest and can reject unsupported
// deployments. Never strip the fd to force a synthetic launch.
std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec& spec) {
    if (spec.exec_mode == "strict" || spec.exec_mode == "Strict")
        return models::make_driver(spec.model, ExecMode::Strict);
    if (spec.exec_mode == "fast" || spec.exec_mode == "Fast")
        return models::make_driver(spec.model, ExecMode::Fast);
    return {};
}
} // namespace hdlab::abi
#endif
