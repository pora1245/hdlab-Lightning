#include "dsv41_dspark.hpp"
#include "dsv41_index.hpp"
#if HDLAB_DSV41_QUANT_FITQ20
#include "dsv41_fitq20.hpp"
#endif
#include <memory>
#include <cmath>
namespace hdlab::dsv41 {
std::array<float, 5376> validate_mtp(const Config &c) {
    using namespace checkpoint;
    using Type = safetensors::Dtype;
#if HDLAB_DSV41_QUANT_FITQ20
    if (c.format == CheckpointFormat::Fitq20) {
        auto cp = inspect_fitq20_checkpoint(c.root, true);
        auto &t = cp.container.tensor("mtp.2.confidence_head.proj.weight");
        cp.container.verify_tensor(t.name);
        std::array<float, 5376> out{};
        expect(t.kind == fitq20::Kind::Exact && t.dtype == "BF16" &&
               t.part("data").nbytes == out.size()*2, t.name);
        auto *data = t.part("data").ptr;
        for (size_t i=0; i<out.size(); ++i) {
            out[i] = std::bit_cast<float>(uint32_t(data[i*2]) << 16 | uint32_t(data[i*2+1]) << 24);
            expect(std::isfinite(out[i]), t.name);
        }
        return out;
    }
#endif
    struct Shard {
        safetensors::MappedShard map;
        std::unordered_map<string, safetensors::TensorView> tensors;
    };
    std::unordered_map<string, std::unique_ptr<Shard>> files;
    auto entries = std::count_if(c.files.begin(), c.files.end(),
                                 [](auto &item) { return item.first.starts_with("mtp."); });
    expect(entries == 2401, "MTP tensor count");
    auto read = [&](string name, Type dtype, std::vector<int64_t> shape) {
        auto &f = file_for(c.files, name);
        auto &part = files[f];
        if (!part) {
            part = std::make_unique<Shard>();
            string error;
            expect(part->map.open(c.root + "/" + f, part->tensors, {}, &error), f);
        }
        auto it = part->tensors.find(name);
        expect(it != part->tensors.end() && it->second.dtype == dtype && it->second.shape == shape, name);
        --entries;
        return it->second.data;
    };
    auto proj = [&](string name, int n, int k, bool fp4 = false) {
        read(name + ".weight", fp4 ? Type::I8 : Type::E4M3, {n, fp4 ? k / 2 : k});
        read(name + ".scale", Type::E8M0, {fp4 ? n : n / 32, k / 32});
    };
    proj("mtp.0.main_proj", 5120, 15360);
    read("mtp.0.main_norm.weight", Type::BF16, {5120});
    for (int i = 0; i < 3; i++) {
        auto p = "mtp." + std::to_string(i) + ".", a = p + "attn.", f = p + "ffn.";
        for (auto k : {"attn", "ffn"}) {
            auto h = p + "hc_" + k + "_";
            read(h + "base", Type::F32, {24});
            read(h + "fn", Type::F32, {24, 20480});
            read(h + "scale", Type::F32, {3});
            read(p + k + "_norm.weight", Type::BF16, {5120});
        }
        proj(a + "wq_a", 1280, 5120);
        proj(a + "wq_b", 32768, 1280);
        proj(a + "wkv", 512, 5120);
        proj(a + "wo_a", 8192, 4096);
        proj(a + "wo_b", 5120, 8192);
        read(a + "q_norm.weight", Type::BF16, {1280});
        read(a + "kv_norm.weight", Type::BF16, {512});
        read(a + "attn_sink", Type::F32, {64});
        read(f + "gate.weight", Type::BF16, {128, 5120});
        read(f + "gate.bias", Type::F32, {128});
        read(f + "gate.bias_vl", Type::F32, {128});
        for (int e = 0; e <= 128; e++) {
            auto b = f + (e == 128 ? "shared_experts." : "experts." + std::to_string(e) + ".");
            proj(b + "w1", 2304, 5120, e != 128);
            proj(b + "w3", 2304, 5120, e != 128);
            proj(b + "w2", 5120, 2304, e != 128);
        }
    }
    read("mtp.2.norm.weight", Type::BF16, {5120});
    read("mtp.2.markov_head.embed.weight", Type::BF16, {129280, 256});
    read("mtp.2.markov_head.head.weight", Type::BF16, {129280, 256});
    auto bytes = read("mtp.2.confidence_head.proj.weight", Type::BF16, {1, 5376});
    std::array<float, 5376> out;
    for (unsigned i = 0; i < out.size(); i++) {
        out[i] = std::bit_cast<float>((uint32_t(bytes[i * 2]) << 16) | (uint32_t(bytes[i * 2 + 1]) << 24));
        expect(std::isfinite(out[i]), "confidence projection");
    }
    expect(!entries, "MTP schema");
    return out;
}
} // namespace hdlab::dsv41
