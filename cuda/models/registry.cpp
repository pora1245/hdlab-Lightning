#include "registry.hpp"

#if HDLAB_ENABLE_MODEL_QWEN38
#include "qwen38_fn/qwen38_driver.hpp"
#endif

namespace hdlab::models {
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view model) {
    return make_driver(model,ExecMode::Strict);
}
std::unique_ptr<abi::IBackendDriver> make_driver([[maybe_unused]] std::string_view model,
                                                 ExecMode mode) {
    if (mode > ExecMode::Fast) return {};
#if HDLAB_ENABLE_MODEL_QWEN38
    if (qwen38::model_name(model))
        return std::make_unique<qwen38::Driver>(qwen38::DriverOptions{.exec_mode=mode});
#endif
    return {};
}
}

namespace hdlab::abi {
std::unique_ptr<IBackendDriver> create_driver_from_manifest([[maybe_unused]] const ManifestSpec& spec) {
#if HDLAB_ENABLE_MODEL_QWEN38
    qwen38::DriverOptions options;
    if (qwen38::configure(spec,options))
        return std::make_unique<qwen38::Driver>(std::move(options));
#endif
    return {};
}
}
