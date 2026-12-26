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
                float clamp_limit) {
    const unsigned n = gate ? 2304 : 5120, k = gate ? 5120 : 2304;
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
        const auto* su = get("suh", Type::F16, {k});
        const auto* sv = get("svh", Type::F16, {n});
        if (first && std::memcmp(first, su, 2 * k)) throw std::runtime_error("gate/up signs differ " + key);
        first = su;
        for (unsigned i = 0; i < k; ++i) {
            const auto h = quant::load16(su + 2 * i);
            if ((h & 32767) != 0x3c00) throw std::runtime_error("non-unit suh " + key);
            bytes[w.in_offset() + i / 8] |= (h >> 15) << (i % 8);
        }
        for (unsigned i = 0; i < n; ++i) {
            const unsigned row = part * n + i;
            const auto h = quant::load16(sv + 2 * i);
            const uint16_t mag = h & 32767;
            if (mag < 1024 || mag >= 0x7c00) throw std::runtime_error("invalid svh " + key);
            bytes[w.out_offset() + row / 8] |= (h >> 15) << (row % 8);
            std::memcpy(bytes.data() + w.layout.bytes() + 2 * row, &mag, 2);
        }
        const auto* src = get("trellis", Type::I16, {k / 16, n / 16, shape[2]});
        const unsigned tile = 4 * tile_words(code);
        for (unsigned tc = 0; tc < k / 16; ++tc)
            for (unsigned tr = 0; tr < n / 16; ++tr) {
                const unsigned r = part * (n / 16) + tr;
                for (unsigned p = 0; p < tile / 16; ++p)
                    std::memcpy(bytes.data() + w.layout.offset(r / 8, tc / 4, p, 4 * (r % 8) + tc % 4),
                                src + (tc * (n / 16) + tr) * tile + 16 * p, 16);
            }
    }
    w.sign_in_digest = sign_digest({w.data + w.in_offset(), k / 8});
    return w;
}
} // namespace

void load_fitq(const std::string& directory, unsigned layer, unsigned rank, const ExpertSink& sink,
               float clamp_limit, const std::string& shard_name) {
    if (rank >= 3) throw std::invalid_argument("invalid rank");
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
    for (unsigned i = 0; i < 128; ++i) {
        const auto key = "layers." + id + ".ffn.experts." + std::to_string(rank * 128 + i) + ".";
        const auto gate = pack(tensors, key, true, gu, clamp_limit);
        if (i && shared != gate.sign_in_digest) throw std::runtime_error("inconsistent input RHT " + key);
        shared = gate.sign_in_digest;
        sink(i, {gate, pack(tensors, key, false, down, 0)});
    }
#ifdef __linux__
    madvise(const_cast<uint8_t*>(shard.base()), std::filesystem::file_size(path), MADV_DONTNEED);
#endif
}
} // namespace hdlab::dsv41
