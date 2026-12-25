#pragma once
#include "quant/fitq10/fitq10_decode.hpp"
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace hdlab::qwen38::dspark {
constexpr unsigned target_words = 248320;
struct FastOptions {
    const uint32_t* ids{};
    unsigned words = target_words;
    float cut{};
    bool recycle{};
    HDLAB_HD unsigned full(unsigned i) const { return ids ? ids[i] : i; }
};

// The FC is the first sidecar binding. Carry the sidecar's immutable launch
// options with it, independent of the target's borrowed LM head.
struct Weight : fitq10::Sm80Weight {
    const uint16_t* bf16_data{};
    Weight() = default;
    Weight(const fitq10::Sm80Weight& w) : fitq10::Sm80Weight(w) {}
    bool is_exact() const { return bf16_data != nullptr; }
};
struct BoundFC : Weight {
    FastOptions fast{};
    BoundFC& operator=(const Weight& w) {
        static_cast<Weight&>(*this) = w;
        fast = {};
        return *this;
    }
};

inline std::vector<uint32_t> parse_draft_vocab(std::istream& file) {
    std::vector<uint32_t> ids;
    ids.reserve(65536);
    std::string word;
    while (file >> word) {
        uint32_t id{};
        const auto end = word.data()+word.size();
        auto [p,ec] = std::from_chars(word.data(),end,id);
        if (ec != std::errc{} || p != end || id >= target_words)
            throw std::runtime_error("DSpark: invalid vocabulary ID");
        if (!ids.empty() && id <= ids.back())
            throw std::runtime_error("DSpark: vocabulary must be strictly increasing");
        if (ids.size() == 131072) throw std::runtime_error("DSpark: vocabulary too large");
        ids.push_back(id);
    }
    if (file.bad() || !file.eof() || ids.size() < 65536 || ids.size()%256)
        throw std::runtime_error("DSpark: expected 65536..131072 IDs in multiples of 256");
    return ids;
}

inline std::vector<uint32_t> load_draft_vocab(FastOptions& opt) {
    auto env = [](const char* name) -> std::string_view {
        const char* value = std::getenv(name);
        return value ? value : "";
    };
    opt.recycle = env("HDLAB_TOKEN_RECYCLE") == "1";
    const auto cut = env("HDLAB_DSPARK_CONF_CUT");
    if (!cut.empty() && cut != "off") {
        auto end = cut.data()+cut.size();
        auto [p,ec] = std::from_chars(cut.data(),end,opt.cut);
        if (ec != std::errc{} || p != end || !(opt.cut >= 0 && opt.cut <= 1))
            throw std::runtime_error("DSpark: confidence cut outside [0,1]");
    }
    const auto path = env("HDLAB_DRAFT_VOCAB");
    if (path == "off") return {};
    if (!path.empty() && path != "auto") {
        std::ifstream file(path.data());
        if (!file) throw std::runtime_error("DSpark: cannot read HDLAB_DRAFT_VOCAB");
        return parse_draft_vocab(file);
    }
    for (auto name : {"/ram/tmp/qwen38fn_vocab64k_ids.txt","/model/qwen38fn_vocab64k_ids.txt"}) {
        std::ifstream file(name);
        if (file) return parse_draft_vocab(file);
    }
    return {};
}
} // namespace hdlab::qwen38::dspark
