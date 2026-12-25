#include "dsv41_dspark.hpp"
#include "dsv41_index.hpp"
#include <memory>
#include <random>
namespace hdlab::dsv41 {
std::array<float, 5376> validate_mtp(const Config &c) {
    using namespace checkpoint;
    using Type = safetensors::Dtype;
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
double exponentiate(std::span<float> values, float maximum, float temperature) {
    double sum = 0;
    for (auto &x : values) {
        x = std::exp((x - maximum) / temperature);
        sum += x;
    }
    return sum;
}
std::vector<Pair> candidates_for(std::span<const float> v, double sum, int offset, unsigned k) {
    std::vector<Pair> pairs(v.size());
    for (unsigned i = 0; i < v.size(); i++)
        pairs[i] = {float(v[i] / sum), offset + i};
    k = std::min(k, unsigned(v.size()));
    std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(), comm::scored_pair_before);
    pairs.resize(k);
    return pairs;
}
namespace {
double uniform(uint64_t seed) {
    return (std::mt19937_64(seed)() >> 11) * 0x1p-53;
}
constexpr Pair pad{-INFINITY, UINT32_MAX};
struct Prefix {
    uint64_t count{};
    double mass{};
};
} // namespace
int distributed_draw(std::span<const float> values, int rank, Sampling s, const Gather &gather) {
    return distributed_draw(values, rank, s, PartitionPlan::uniform(), gather);
}
int distributed_draw(std::span<const float> values, int rank, Sampling s, const PartitionPlan &plan,
                     const Gather &gather) {
    auto v = plan.head[rank];
    if (values.size() != unsigned(v.rows))
        throw std::invalid_argument("wrong sampling shard");
    double peak = *std::max_element(values.begin(), values.end()), all[3];
    gather(&peak, all, 8);
    std::vector<float> local(values.begin(), values.end());
    double sum = exponentiate(local, std::max({all[0], all[1], all[2]}), s.temperature);
    gather(&sum, all, 8);
    auto k = s.count();
    auto pairs = candidates_for(local, all[0] + all[1] + all[2], v.offset, k);
    auto before = comm::scored_pair_before;
    if (k <= 512) {
        std::vector<Pair> merged(3 * k);
        gather(pairs.data(), merged.data(), k * sizeof(Pair));
        std::partial_sort(merged.begin(), merged.begin() + k, merged.end(), before);
        double total = 0, mass = 0;
        for (unsigned i = 0; i < k; i++)
            total += merged[i].score;
        for (unsigned i = 0; i < k; i++) {
            mass += merged[i].score;
            if (mass >= total * s.top_p)
                break;
        }
        double u = uniform(s.seed) * mass, cdf = 0;
        for (unsigned i = 0; i < k; i++) {
            cdf += merged[i].score;
            if (cdf > u)
                return merged[i].global_id;
        }
        throw std::runtime_error("invalid sampling mass");
    }
    // Every 256th local pair bounds an interval of at most 256 candidates
    // per rank. Exchange prefix statistics at the union of these pivots,
    // then fetch only the intervals containing K, the nucleus cut and draw.
    // The global ID is part of the ordering even for equal probabilities.
    constexpr unsigned block = 256;
    unsigned max_rows = std::max({plan.head[0].rows, plan.head[1].rows, plan.head[2].rows});
    unsigned n = std::min(k, max_rows) / block;
    std::vector<Pair> sample(n, pad), pivots(3 * n);
    for (unsigned i = 0; i < pairs.size() / block; i++)
        sample[i] = pairs[(i + 1) * block - 1];
    gather(sample.data(), pivots.data(), n * sizeof(Pair));
    std::sort(pivots.begin(), pivots.end(), before);
    pivots.push_back(pad);
    size_t length = pivots.size();
    std::vector<Prefix> prefix(length), stats(3 * length), global(length + 1);
    Prefix p;
    for (size_t i = 0; i < length; i++) {
        while (p.count < pairs.size() && !before(pivots[i], pairs[p.count])) {
            p.mass += pairs[p.count].score;
            ++p.count;
        }
        prefix[i] = p;
    }
    gather(prefix.data(), stats.data(), length * sizeof(Prefix));
    for (size_t i = 0; i < length; i++)
        for (int r = 0; r < 3; r++) {
            auto part = stats[r * length + i];
            global[i + 1].count += part.count;
            global[i + 1].mass += part.mass;
        }
    auto locate = [&](auto reached) {
        size_t i = 0;
        while (i < length && !reached(global[i + 1]))
            ++i;
        if (i == length)
            throw std::runtime_error("sampling cut outside vocabulary");
        size_t start = i ? prefix[i - 1].count : 0, count = prefix[i].count - start;
        if (count > block)
            throw std::runtime_error("invalid sampling interval");
        std::array<Pair, block> send;
        send.fill(pad);
        std::copy_n(pairs.begin() + start, count, send.begin());
        std::array<Pair, 3 * block> merged;
        gather(send.data(), merged.data(), sizeof(send));
        std::sort(merged.begin(), merged.end(), before);
        Prefix cursor = global[i];
        Pair chosen = pad;
        for (auto candidate : merged) {
            if (candidate.global_id == UINT32_MAX)
                break;
            chosen = candidate;
            cursor.mass += candidate.score;
            ++cursor.count;
            if (reached(cursor))
                break;
        }
        if (chosen.global_id == UINT32_MAX)
            throw std::runtime_error("empty sampling interval");
        return std::pair{cursor.mass, chosen.global_id};
    };
    double mass = k == 129280 ? global.back().mass : locate([&](Prefix x) { return x.count >= k; }).first;
    if (s.top_p < 1)
        mass = locate([&](Prefix x) { return x.mass >= s.top_p * mass; }).first;
    double u = uniform(s.seed) * mass;
    return locate([&](Prefix x) { return x.mass > u; }).second;
}
} // namespace hdlab::dsv41
