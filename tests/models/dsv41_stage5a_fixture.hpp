#pragma once
#include "models/deepseek_v41_flash/dsv41_config.hpp"
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include "models/deepseek_v41_flash/dsv41_marlin_repack.hpp"
namespace hdlab::dsv41::test {
inline constexpr char model[] = "/srv/work/models/DeepSeek-V4.1-Flash-1214-Uncensored-FITQ-hybrid-3.0bpw";
inline void check_attention_options() {
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("attention options or panel geometry");
    };
    for (const char *value : std::array<const char *, 3>{nullptr, "", "1"}) {
        auto opts = ExecutionOptions::parse(nullptr, nullptr, nullptr, nullptr, value, value, value, value);
        check(opts.fast_mla && opts.async_engram_l1 && opts.batch_index && opts.fused_mhc);
    }
    auto fast = ExecutionOptions::parse("", "", "", "", "1", "0", "0", "1");
    auto async = ExecutionOptions::parse("", "", "", "", "0", "1", "1", "0");
    check(fast.fast_mla && !fast.async_engram_l1 && !async.fast_mla && async.async_engram_l1);
    check(!fast.batch_index && fast.fused_mhc && async.batch_index && !async.fused_mhc);
    for (auto bad : {"on", "01", "2"})
        for (bool first : {false, true}) {
            try {
                ExecutionOptions::parse("", "", "", "", first ? bad : "", first ? "" : bad);
                check(false);
            } catch (const std::invalid_argument &) {
            }
        }
}
struct Expert {
    safetensors::MappedShard shard;
    Projection gate, up, down;
    explicit Expert(const Config &c, int id = 0) {
        auto prefix = "layers.9.ffn.experts." + std::to_string(id) + ".";
        std::unordered_map<std::string, safetensors::TensorView> tensors;
        std::string error;
        if (!shard.open(c.root + "/" + c.files.at(prefix + "w1.weight"), tensors, {}, &error))
            throw std::runtime_error(error);
        auto read = [&](std::string key) {
            return Projection{tensors.at(prefix + key + ".weight"), tensors.at(prefix + key + ".scale")};
        };
        gate = read("w1");
        up = read("w3");
        down = read("w2");
    }
};
} // namespace hdlab::dsv41::test
