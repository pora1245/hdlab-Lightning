#include "registry.hpp"
#if HDLAB_ENABLE_MODEL_DEEPSEEK_V41 && HDLAB_ENABLE_QUANT_FITQ10 && defined(__linux__) && defined(HDLAB_HAS_CUDA)
#define HDLAB_TP3_DRIVER 1
namespace hdlab::dsv41 {
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view, const abi::ManifestSpec*);
}
#endif

#if HDLAB_ENABLE_MODEL_QWEN38
#include "qwen38_fn/qwen38_driver.hpp"
#endif
#if HDLAB_ENABLE_MODEL_MUSE_GLIMMER15
#include "muse_glimmer15/glimmer15_driver.hpp"
#endif
#if HDLAB_ENABLE_MODEL_GEMMA4
#include "gemma4/gemma4_driver.hpp"
#endif

#if HDLAB_ENABLE_MODEL_QWEN4_35B
namespace hdlab::qwen4_35b {
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view, ExecMode);
std::unique_ptr<abi::IBackendDriver> make_driver(const abi::ManifestSpec&);
}
#endif

namespace hdlab::models {
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view model) {
    return make_driver(model,ExecMode::Strict);
}
std::unique_ptr<abi::IBackendDriver> make_driver([[maybe_unused]] std::string_view model,
                                                 ExecMode mode) {
    if (mode > ExecMode::Fast) return {};
#if HDLAB_TP3_DRIVER
    if (auto driver = dsv41::make_driver(model,nullptr)) return driver;
#endif
#if HDLAB_ENABLE_MODEL_QWEN4_35B
    if (auto driver = qwen4_35b::make_driver(model,mode)) return driver;
#endif
#if HDLAB_ENABLE_MODEL_QWEN38
    if (qwen38::model_name(model))
        return std::make_unique<qwen38::Driver>(qwen38::DriverOptions{.exec_mode=mode});
#endif
#if HDLAB_ENABLE_MODEL_MUSE_GLIMMER15
    if (glimmer15::model_name(model))
        return std::make_unique<glimmer15::Driver>(glimmer15::DriverOptions{.exec_mode=mode});
#endif
#if HDLAB_ENABLE_MODEL_GEMMA4
    if (gemma4::model_name(model))
        return std::make_unique<gemma4::Driver>(gemma4::DriverOptions{.exec_mode=mode});
#endif
    return {};
}
}

namespace hdlab::abi {
std::unique_ptr<IBackendDriver> create_driver_from_manifest([[maybe_unused]] const ManifestSpec& spec) {
#if HDLAB_TP3_DRIVER
    if (auto driver = dsv41::make_driver(spec.model,&spec)) return driver;
#endif
#if HDLAB_ENABLE_MODEL_QWEN4_35B
    if (auto driver = qwen4_35b::make_driver(spec)) return driver;
#endif
#if HDLAB_ENABLE_MODEL_QWEN38
    qwen38::DriverOptions options;
    if (qwen38::configure(spec,options))
        return std::make_unique<qwen38::Driver>(std::move(options));
#endif
#if HDLAB_ENABLE_MODEL_MUSE_GLIMMER15
    glimmer15::DriverOptions gopts;
    if (glimmer15::configure(spec,gopts))
        return std::make_unique<glimmer15::Driver>(std::move(gopts));
#endif
#if HDLAB_ENABLE_MODEL_GEMMA4
    gemma4::DriverOptions gemma_opts;
    if (gemma4::configure(spec,gemma_opts))
        return std::make_unique<gemma4::Driver>(std::move(gemma_opts));
#endif
    return {};
}
}
