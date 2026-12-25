#pragma once
#include "models/deepseek_v41_flash/dsv41_config.hpp"
#include "models/deepseek_v41_flash/dsv41_marlin_repack.hpp"
namespace hdlab::dsv41::test {
inline constexpr char model[] = "./deepseek-v41-flash-fitq";
inline void check_attention_options() {
    auto check = [](bool ok) {
        if (!ok) throw std::runtime_error("attention options or panel geometry");
    };
    for (const char *value : std::array<const char *, 3>{nullptr, "", "1"}) {
        auto opts = ExecutionOptions::parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, value, value, value, value);
        check(opts.fast_mla && opts.async_engram_l1 && opts.batch_index && opts.fused_mhc);
    }
    auto fast = ExecutionOptions::parse("", "", "", "", "", "", "1", "0", "0", "1");
    auto async = ExecutionOptions::parse("", "", "", "", "", "", "0", "1", "1", "0");
    check(fast.fast_mla && !fast.async_engram_l1 && !async.fast_mla && async.async_engram_l1);
    check(!fast.batch_index && fast.fused_mhc && async.batch_index && !async.fused_mhc);
    for (auto bad : {"on", "01", "2"})
        for (bool first : {false, true}) {
            try {
                ExecutionOptions::parse("", "", "", "", "", "", first ? bad : "", first ? "" : bad);
                check(false);
            } catch (const std::invalid_argument &) {
            }
        }
    for (auto sms : {std::array{108, 108, 108}, std::array{128, 110, 108},
                     std::array{110, 128, 108}, std::array{108, 110, 128}})
        for (int m = 1; m <= 3072; ++m) {
            auto plan = AttnSplitPlan::partition(m, sms);
            int end = 0, bound = 0;
            std::array<int, 3> totals{};
            check(plan.count == (m + 511) / 512);
            for (int p = 0; p < plan.count; ++p) {
                int largest = 0;
                for (int r = 0; r < 3; ++r) {
                    auto [offset, rows] = plan.panels[p][r];
                    check(offset == end && rows >= 0 && rows <= 192);
                    end += rows;
                    totals[r] += rows;
                    largest = std::max(largest, rows);
                }
                check(end == std::min(m, (p + 1) * 512));
                bound += largest;
            }
            check(end == m && totals == plan.totals && plan.longest <= bound);
            check(plan.longest == *std::max_element(totals.begin(), totals.end()));
            check(3 * plan.longest * 5120 * 2 <= m * 32768 * 2);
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
