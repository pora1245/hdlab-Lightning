#include "dsv41_dspark.hpp"
#include <cmath>
#include "dsv41_weights.hpp"
#include "dsv41_index.hpp"
#include "dsv41_marlin_repack.hpp"
#include <filesystem>
#include <sys/mman.h>
namespace hdlab::dsv41 {
namespace {
using namespace std;
using T = safetensors::TensorView;
using Type = safetensors::Dtype;
using namespace checkpoint;
struct File {
    safetensors::MappedShard map;
    unordered_map<string, T> tensors;
    size_t bytes;
    explicit File(const string &path) : bytes(filesystem::file_size(path)) {
        string err;
        if (!map.open(path, tensors, {}, &err))
            throw runtime_error(path + ": " + err);
    }
    ~File() { madvise(const_cast<uint8_t *>(map.base()), bytes, MADV_DONTNEED); }
};
struct Reader {
    Memory &mem;
    const Config &conf;
    unordered_map<string, unique_ptr<File>> files;
    T read(const string &key, Type type, vector<int64_t> shape) {
        if (!conf.files.contains(key))
            throw runtime_error("missing " + key);
        auto name = conf.files.at(key);
        auto &file = files[name];
        if (!file)
            file = make_unique<File>(conf.root + "/" + name);
        auto it = file->tensors.find(key);
        expect(it != file->tensors.end() && it->second.dtype == type && it->second.shape == shape, key);
        return it->second;
    }
    BFloat *bf(const string &k, vector<int64_t> shape) {
        auto t = read(k, Type::BF16, shape);
        return mem.get<BFloat>(t.numel(), t.data);
    }
    float *fp(const string &k, vector<int64_t> shape) {
        auto t = read(k, Type::F32, shape);
        return mem.get<float>(t.numel(), t.data);
    }
    Projection proj(const string &k, int n, int d, bool four = false) {
        return {read(k + ".weight", four ? Type::I8 : Type::E4M3, {n, four ? d / 2 : d}),
                read(k + ".scale", Type::E8M0, {four ? n : n / 32, d / 32})};
    }
    MX upload(const Marlin &p, MX prev = {}, int idx = 0, int count = 1) {
        auto copy = [&](uint8_t *dest, const vector<uint8_t> &data) {
            if (!idx)
                dest = mem.get<uint8_t>(data.size() * count);
            check(cudaMemcpy(dest + idx * data.size(), data.data(), data.size(), cudaMemcpyHostToDevice));
            return dest;
        };
        return {copy(prev.w, p.weights), copy(prev.s, p.scales)};
    }
    MX linear(const string &k, int n, int d, Slice slice = {}, bool raw = false) {
        auto p = proj(k, n, d);
        if (raw) {
            vector<float> scales(p.scale.nbytes);
            for (size_t i = 0; i < scales.size(); i++)
                scales[i] = ldexpf(1.f, int(p.scale.data[i]) - 127);
            return {mem.get<uint8_t>(p.weight.nbytes, p.weight.data),
                    reinterpret_cast<uint8_t *>(mem.get<float>(scales.size(), scales.data()))};
        }
        array<vector<uint8_t>, 2> buffers;
        if (slice.range.rows)
            slice_mxfp8(p, slice, buffers);
        return upload(repack({&p, 1}));
    }
};
} // namespace
void Weights::load(Memory &mem, const Config &c, int rank, const PartitionPlan &plan, const float *conf, bool host_embed) {
    Reader r{mem, c, {}};
    auto vocab = [&](string k, Vocab v, int dim = 5120) {
        auto t = r.read(k, Type::BF16, {129280, dim});
        if (!v.rows)
            return static_cast<BFloat *>(nullptr);
        return mem.get<BFloat>(size_t(v.rows) * dim, t.data + size_t(v.offset) * dim * 2);
    };
    embed = host_embed ? nullptr : vocab("embed.weight", plan.embed[rank]);
    head = vocab("head.weight", plan.head[rank]);
    norm = r.bf("norm.weight", {5120});
    r.files.clear();
    if (conf) {
        main_proj = r.linear("mtp.0.main_proj", 5120, 15360);
        main_norm = r.bf("mtp.0.main_norm.weight", {5120});
        draft_norm = r.bf("mtp.2.norm.weight", {5120});
        markov_embed = r.bf("mtp.2.markov_head.embed.weight", {129280, 256});
        markov_head = vocab("mtp.2.markov_head.head.weight", plan.head[rank], 256);
        confidence = mem.get<float>(5376, conf);
        int mapping[128];
        for (int e = 0; e < 128; e++)
            mapping[e] = expert_local(plan.dspark_ep[rank], e);
        expert_map = mem.get<int>(128, mapping);
        r.files.clear();
    }
    for (int i = 0; i < (conf ? 43 : 40); i++) {
        bool draft = i >= 40;
        auto &l = draft ? mtp[i - 40] : layers[i];
        int experts = draft ? 128 : 384;
        string p = (draft ? "mtp." : "layers.") + to_string(i % 40) + ".", a = p + "attn.", f = p + "ffn.",
               s = f + "shared_experts.";
        auto mix = [&](string k) {
            auto h = p + "hc_" + k + "_";
            return Mix{r.fp(h + "fn", {24, 20480}), r.fp(h + "scale", {3}), r.fp(h + "base", {24}),
                       r.bf(p + k + "_norm.weight", {5120})};
        };
        l.attn = mix("attn");
        l.ffn = mix("ffn");
        l.qa = r.linear(a + "wq_a", 1280, 5120);
        l.qb = r.linear(a + "wq_b", 32768, 1280);
        l.kv = r.linear(a + "wkv", 512, 5120);
        l.oa = r.linear(a + "wo_a", 8192, 4096, {}, true);
        l.ob = r.linear(a + "wo_b", 5120, 8192);
        l.qn = r.bf(a + "q_norm.weight", {1280});
        l.kvn = r.bf(a + "kv_norm.weight", {512});
        l.sink = r.fp(a + "attn_sink", {64});
        l.router = r.bf(f + "gate.weight", {experts, 5120});
        l.bias = r.fp(f + "gate.bias", {experts});
        if (!draft)
            l.vl = r.fp(f + "gate.bias_vl", {384});
        l.gate = r.linear(s + "w1", 2304, 5120, {plan.shared[rank]});
        l.up = r.linear(s + "w3", 2304, 5120, {plan.shared[rank]});
        l.down = r.linear(s + "w2", 5120, 2304, {plan.shared[rank], true});
        string b = a + "compressor.", j = a + "indexer.", e = p + "engram.";
        if (!draft && c.kv[i])
            l.compressor = {r.bf(b + "wkv.weight", {512, 5120}),
                            i == 20 ? nullptr : r.bf(b + "wgate.weight", {512, 5120}),
                            r.bf(b + "norm.weight", {512}), r.bf(j + "wk.weight", {128, 512}),
                            r.bf(j + "k_norm.weight", {128})};
        if (!draft && c.index[i]) {
            auto q = r.linear(j + "wq_b", 4096, 1280);
            l.indexer = {q.w, q.s, r.bf(j + "weights_proj.weight", {32, 5120})};
        }
        if (!draft && c.engram[i]) {
            auto w = r.linear(e + "wkv", 25600, 6144);
            l.engram = {w.w, w.s, r.bf(e + "q_weight", {4, 5120}), r.bf(e + "k_weight", {4, 5120})};
        }
        auto base = f + "experts.";
        if (draft || c.mx[i]) {
            auto ep = draft ? plan.dspark_ep[rank] : Vocab{rank * 128, 128};
            for (int t = 0; t < ep.rows; t++) {
                auto k = base + to_string(ep.offset + t) + ".";
                Projection gu[]{r.proj(k + "w1", 2304, 5120, true), r.proj(k + "w3", 2304, 5120, true)};
                auto down = r.proj(k + "w2", 5120, 2304, true);
                l.w13 = r.upload(repack(gu), l.w13, t, ep.rows);
                l.w2 = r.upload(repack({&down, 1}), l.w2, t, ep.rows);
            }
        } else {
            fitq10::ExpertDesc table[128];
            uint8_t *buffer = nullptr;
            load_fitq(
                c.root, i, rank,
                [&](unsigned t, auto desc) {
                    auto bytes = desc.gate_up.bytes() + desc.down.bytes();
                    if (!t) {
                        buffer = mem.get<uint8_t>(128 * bytes);
                        l.code = desc.gate_up.layout.code;
                    }
                    expect(l.code == desc.gate_up.layout.code, base);
                    for (auto w : {&desc.gate_up, &desc.down}) {
                        check(cudaMemcpy(buffer, w->data, w->bytes(), cudaMemcpyHostToDevice));
                        w->data = buffer;
                        buffer += w->bytes();
                    }
                    table[t] = desc;
                },
                10, checkpoint::file_for(c.files, base + "0.w1.trellis"));
            l.experts = mem.get<fitq10::ExpertDesc>(128, table);
        }
        r.files.clear();
    }
}
} // namespace hdlab::dsv41
