#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace hdlab::dsv41;
namespace {
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 3, "usage: test_dsv41_stage3 checkpoint engram < prompt_ids");
    auto env = [](const char *key, std::string_view expected) {
        require(std::getenv(key) && std::getenv(key) == expected, "unsafe GPU environment");
    };
    env("CUDA_VISIBLE_DEVICES", "1,2,3");
    env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    env("CUDA_MODULE_LOADING", "EAGER");
    std::vector<int> prompt;
    for (int token; std::cin >> token;)
        prompt.push_back(token);
    require(!prompt.empty() && prompt.size() <= 2048, "expected 1..2048 input IDs");
    Options opt{argv[1], argv[2], hdlab::TableMode::NvmeCache};
    opt.device_ids = {0, 1, 2};
    opt.enable_dspark = true;
    opt.debug_check_rank_determinism = true;
    Engine engine(opt);
    auto step = [&](Phase phase, std::span<const int> ids, Sampling s = {}) {
        Request req{0, ids, s};
        return engine.step(phase, {&req, 1}).front();
    };
    auto root = engine.forward_raw(prompt, true).token;
    auto draft = step(Phase::Propose, {&root, 1});
    auto repeat = step(Phase::Propose, {&root, 1});
    require(draft.tokens.size() == 5 && draft.tokens == repeat.tokens &&
                draft.confidence == repeat.confidence,
            "proposal mutated committed state");
    std::vector<int> chain{root};
    chain.insert(chain.end(), draft.tokens.begin(), draft.tokens.end());
    auto result = step(Phase::Verify, chain);
    require(result.tokens.size() == unsigned(result.matched + 1), "verification length");
    int next = result.token;
    auto after = step(Phase::Propose, {&next, 1});
    engine.forward_raw(prompt, true);
    for (int i = 0; i <= result.matched; i++) {
        auto reference = engine.forward_raw({&chain[i], 1}, false);
        require(reference.token == result.tokens[i], "greedy replay mismatch");
    }
    require(after.tokens == step(Phase::Propose, {&next, 1}).tokens, "committed MTP replay mismatch");
    for (auto s : {Sampling{.8f, .95f, 32, 17}, Sampling{1.2f, .95f, 0, 123}}) {
        engine.forward_raw(prompt, true);
        auto sampled = step(Phase::Verify, chain, s);
        engine.forward_raw(prompt, true);
        auto replay = step(Phase::Verify, chain, s);
        require(sampled.tokens == replay.tokens, "seeded sample-and-match");
    }
    int batch[]{root, next};
    engine.forward_raw(batch, true, false, false, {}, true);
    auto seq = engine.sequence();
    require(step(Phase::Propose, {&root, 1}).tokens.empty() && engine.sequence() == seq,
            "stale ring after skip");
    std::cout << "TP3 draft and verification passed, accepted " << result.matched << "/5\n";
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
