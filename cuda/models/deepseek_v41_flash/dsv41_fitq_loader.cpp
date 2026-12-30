#ifdef __linux__
#include <sys/mman.h>
#endif
#include <filesystem>
#include "dsv41_fitq_loader.hpp"
#include "dsv41_index.hpp"
#include <bit>
#include <cmath>
#include <stdexcept>

namespace hdlab::dsv41 {
namespace {
using namespace fitq10;
using Type = safetensors::Dtype;
using Tensors = std::unordered_map<std::string, safetensors::TensorView>;

const safetensors::TensorView& require(const Tensors& tensors, const std::string& name) {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

Sm80Weight pack(const Tensors& tensors, const std::string& prefix, bool gate, std::vector<uint8_t>& bytes,
                float clamp_limit, unsigned hidden, unsigned inter, ExpertSlice slice, unsigned padded) {
    const unsigned full_n = gate ? inter : hidden, full_k = gate ? hidden : inter;
    const unsigned n = gate ? padded : hidden, k = gate ? hidden : padded;
    const unsigned n0 = gate ? slice.offset : 0, k0 = gate ? 0 : slice.offset;
    const unsigned valid_n = gate ? slice.width : hidden, valid_k = gate ? hidden : slice.width;
    const auto& shape = require(tensors, prefix + (gate ? "w1.trellis" : "w2.trellis")).shape;
    if (shape.size() != 3 || (shape[2] != 48 && !(gate && shape[2] == 40)))
        throw std::runtime_error("unsupported trellis " + prefix);
    const Code code = shape[2] == 48 ? Code::t3 : Code::t2p5;
    Sm80Weight w{{gate ? 2 * n : n, k, code}, 128, 128};
    w.g = std::bit_cast<float>(geometry(code).unit_bits) / (127.f * std::sqrt(128.f) * std::sqrt(128.f));
    w.clamp_limit = gate ? clamp_limit : 0.f;
    bytes.assign(w.bytes(), 0);
    w.data = bytes.data();
    const uint8_t* first = nullptr;
    for (unsigned part = 0; part < (gate ? 2u : 1u); ++part) {
        const auto key = prefix + (gate ? (part ? "w3." : "w1.") : "w2.");
        auto get = [&](const char* suffix, Type dtype, std::vector<int64_t> dims) {
            const std::string name = key + suffix;
            const auto& t = require(tensors, name);
            if (t.dtype != dtype || t.shape != dims) throw std::runtime_error("bad tensor " + name);
            return t.data;
        };
        if (quant::load32(get("a4nx", Type::I32, {})) != 0x46495451)
            throw std::runtime_error("bad FITQ magic " + key);
        const auto* su = get("suh", Type::F16, {full_k}) + 2 * k0;
        const auto* sv = get("svh", Type::F16, {full_n}) + 2 * n0;
        if (first && std::memcmp(first, su, 2 * valid_k)) throw std::runtime_error("gate/up signs differ " + key);
        first = su;
        for (unsigned i = 0; i < valid_k; ++i) {
            const auto h = quant::load16(su + 2 * i);
            if ((h & 32767) != 0x3c00) throw std::runtime_error("non-unit suh " + key);
            bytes[w.in_offset() + i / 8] |= (h >> 15) << (i % 8);
        }
        for (unsigned i = 0; i < valid_n; ++i) {
            const unsigned row = part * n + i;
            const auto h = quant::load16(sv + 2 * i);
            const uint16_t mag = h & 32767;
            if (mag < 1024 || mag >= 0x7c00) throw std::runtime_error("invalid svh " + key);
            bytes[w.out_offset() + row / 8] |= (h >> 15) << (row % 8);
            std::memcpy(bytes.data() + w.layout.bytes() + 2 * row, &mag, 2);
        }
        const auto* src = get("trellis", Type::I16, {full_k / 16, full_n / 16, shape[2]});
        const unsigned tile = 4 * tile_words(code);
        for (unsigned tc = 0; tc < valid_k / 16; ++tc)
            for (unsigned tr = 0; tr < valid_n / 16; ++tr) {
                const unsigned r = part * (n / 16) + tr;
                for (unsigned p = 0; p < tile / 16; ++p)
                    std::memcpy(bytes.data() + w.layout.offset(r / 8, tc / 4, p, 4 * (r % 8) + tc % 4),
                                src + (size_t(tc + k0 / 16) * (full_n / 16) + tr + n0 / 16) * tile + 16 * p, 16);
            }
    }
    w.sign_in_digest = sign_digest({w.data + w.in_offset(), k / 8});
    return w;
}
} // namespace

void load_fitq(const std::string& directory, unsigned layer, unsigned rank, const ExpertSink& sink,
               float clamp_limit, const std::string& shard_name, unsigned tp) {
    if (!tp || tp > max_tp || rank >= tp) throw std::invalid_argument("invalid rank");
    std::array<int, max_tp> sms{1, 1, 1, 1};
    auto plan = ExpertPartitionPlan::build(384, 2304, std::span(sms).first(tp), MoeBalanceMode::UniformEp);
    load_fitq(directory, layer, plan.ranks[rank], 5120, 2304, sink, clamp_limit, shard_name);
}

void load_fitq(const std::string& directory, unsigned layer, std::span<const ExpertSlice> local,
               unsigned hidden, unsigned inter, const ExpertSink& sink, float clamp_limit,
               const std::string& shard_name) {
    if (local.empty()) return;
    unsigned padded = 0;
    for (auto slice : local) {
        if (slice.global_expert < 0 || slice.offset < 0 || slice.width <= 0 ||
            (hidden | inter | slice.offset | slice.width) % 128 ||
            unsigned(slice.offset) + unsigned(slice.width) > inter)
            throw std::invalid_argument("invalid FITQ expert slice");
        padded = std::max(padded, unsigned(slice.width));
    }
    safetensors::MappedShard shard;
    Tensors tensors;
    std::string error;
    const auto id = std::to_string(layer);
    auto name = shard_name;
    if (name.empty()) {
        auto key = "layers." + id + ".ffn.experts.0.w1.trellis";
        auto index = checkpoint::read_index(directory, [&](const std::string& k) { return k == key; });
        name = checkpoint::file_for(index, key);
    }
    const auto path = directory + "/" + name;
    if (!shard.open(path, tensors, {}, &error)) throw std::runtime_error(error);
    std::vector<uint8_t> gu, down;
    fitq10::SignDigest shared{};
    for (unsigned i = 0; i < local.size(); ++i) {
        const auto key = "layers." + id + ".ffn.experts." + std::to_string(local[i].global_expert) + ".";
        const auto gate = pack(tensors, key, true, gu, clamp_limit, hidden, inter, local[i], padded);
        if (i && shared != gate.sign_in_digest) throw std::runtime_error("inconsistent input RHT " + key);
        shared = gate.sign_in_digest;
        sink(i, {gate, pack(tensors, key, false, down, 0, hidden, inter, local[i], padded)});
    }
#ifdef __linux__
    madvise(const_cast<uint8_t*>(shard.base()), std::filesystem::file_size(path), MADV_DONTNEED);
#endif
}
} // namespace hdlab::dsv41
