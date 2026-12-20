#pragma once
#include "abi/abi_shim.hpp"
#include "core/sm80_common.hpp"
#include <memory>
#include <string_view>

namespace hdlab::models {
// Ownership stays with the worker. Install on its submitting thread.
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view model);
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view model, ExecMode mode);
}

namespace hdlab::abi {
std::unique_ptr<IBackendDriver> create_driver_from_manifest(const ManifestSpec&);
}
