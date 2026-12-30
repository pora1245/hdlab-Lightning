#include "dsv41_sampling.hpp"
#include <cmath>
#include "dsv41_weights.hpp"
#include "dsv41_index.hpp"
#if HDLAB_DSV41_QUANT_MXFP
#include "dsv41_marlin_repack.hpp"
#endif
#include <filesystem>
#include <sys/mman.h>
namespace hdlab::dsv41 {
namespace {
using namespace std;
using namespace checkpoint;
#if HDLAB_DSV41_QUANT_MXFP
using T = safetensors::TensorView;
using Type = safetensors::Dtype;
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
        array<vector<uint8_t>, 2> buffers;
        if (slice.range.rows) slice_mxfp8(p, slice, buffers);
        if (raw) {
            vector<float> scales(p.scale.nbytes);
            for (size_t i = 0; i < scales.size(); i++)
                scales[i] = ldexpf(1.f, int(p.scale.data[i]) - 127);
            return {mem.get<uint8_t>(p.weight.nbytes, p.weight.data),
                    reinterpret_cast<uint8_t *>(mem.get<float>(scales.size(), scales.data()))};
        }
        return upload(repack({&p, 1}));
    }
};
// FP4 rows are byte-packed in K pairs, with one scale per K32.
// Zero-fill the narrower rotated shards to the local kernel stride.
void slice_fp4(Projection& p, ExpertSlice slice, int stride, bool down, array<vector<uint8_t>, 2>& storage) {
    auto cut = [&](T& t, int divisor, vector<uint8_t>& buf) {
        int rows = down ? int(t.shape[0]) : stride;
        int cols = down ? stride / divisor : int(t.shape[1]);
        int offset = down ? slice.offset / divisor : slice.offset;
        int count = down ? slice.width / divisor : slice.width;
        if (offset == 0 && count == t.shape[down] && slice.width == stride) return;
        expect(offset >= 0 && count > 0 && offset + count <= t.shape[down], t.name);
        buf.resize(size_t(rows) * cols);
        if (!down) memcpy(buf.data(), t.data + size_t(offset) * cols, size_t(count) * cols);
        else for (int i = 0; i < rows; ++i)
            memcpy(buf.data() + size_t(i) * cols, t.data + i * t.shape[1] + offset, count);
        t.data = buf.data();
        t.nbytes = buf.size();
        t.shape = {rows, cols};
    };
    cut(p.weight, 2, storage[0]);
    cut(p.scale, 32, storage[1]);
}
#endif
} // namespace
void Weights::load(Memory &mem, const Config &c, int rank, const PartitionPlan &plan, const float *conf, bool host_embed) {
    // The legacy forward entry point constructs its own uniform map.
    // Explicit plans below let newer callers use the same map for loading and routing.
    expect(plan.tp > 0 && plan.tp <= max_tp, "TP size");
    auto ep = ExpertPartitionPlan::build(c.num_routed_experts, c.moe_intermediate_size,
                                        std::span(plan.sms).first(plan.tp), MoeBalanceMode::UniformEp);
    load(mem, c, rank, plan, ep, conf, host_embed);
}
void Weights::load(Memory &mem, const Config &c, int rank, const PartitionPlan &plan,
                   const ExpertPartitionPlan& ep, const float *conf, bool host_embed) {
    expect(plan.tp > 0 && plan.tp <= max_tp && rank >= 0 && rank < plan.tp && plan.tp == ep.tp &&
           c.num_routed_experts == ep.num_experts && c.moe_intermediate_size == ep.full_inter_dim, "rank plan");
#if HDLAB_DSV41_DRAFTER
    if (conf) expect(c.hidden_size == 5120, "DSpark confidence dimensions");
#endif
    format = c.format;
    clamp_limit = c.clamp_limit;
    expert_plan = ep;
    const auto& local = ep.ranks[rank];
    local_experts = int(local.size());
    inter_width = 0;
    for (auto slice : local) inter_width = max(inter_width, slice.width);
    routed_map = mem.get<int>(ep.num_experts, ep.local_ids[rank].data());
    layers.resize(c.num_layers);
    if (format == CheckpointFormat::Fitq20) {
#if HDLAB_DSV41_QUANT_FITQ20
        fitq20_checkpoint = make_shared<Fitq20Checkpoint>(inspect_fitq20_checkpoint(c.root, conf != nullptr));
        fitq20_rank = stage_fitq20_rank(mem, *fitq20_checkpoint, ep, rank, host_embed, conf != nullptr, &plan);
        for (const auto& layer : fitq20_rank.experts)
            for (const auto& slot : layer) inter_width = max(inter_width, int(slot.gate.rows));
        auto &raw = fitq20_rank.raw;
        auto bf = [&](const string &key) { return static_cast<BFloat *>(raw.at(key)); };
        auto fp = [&](const string &key) { return static_cast<float *>(raw.at(key)); };
        auto linear = [&](const string &key) { return MX{nullptr, nullptr, &fitq20_rank.linear.at(key + ".weight")}; };
        if (!host_embed) {
            if (raw.contains("embed.weight")) embed = bf("embed.weight");
            else {
                embed_codes = static_cast<uint8_t *>(raw.at("embed.weight.u8"));
                embed_scale = static_cast<uint16_t *>(raw.at("embed.weight.scale"));
            }
        }
        if (raw.contains("head.weight")) head = bf("head.weight");
        else {
            fq_head = linear("head").fq;
            if (plan.tp == 1 || plan.replicate_lm_head) local_head = fq_head;
            if (plan.replicate_lm_head) {
                auto shard = plan.head[rank];
                expect(fitq20::row_window(*local_head, shard.offset, shard.rows, head_view), "lm_head row view");
                fq_head = &head_view;
            }
        }
        norm = bf("norm.weight");
        if (conf) {
            main_proj = linear("mtp.0.main_proj");
            main_norm = bf("mtp.0.main_norm.weight");
            draft_norm = bf("mtp.2.norm.weight");
            markov_embed = bf("mtp.2.markov_head.embed.weight");
            markov_head = bf("mtp.2.markov_head.head.weight");
            confidence = mem.get<float>(c.hidden_size + 256, conf);
            vector<int> mapping(128);
            for (int e = 0; e < int(mapping.size()); ++e) mapping[e] = expert_local(plan.dspark_ep[rank], e);
            expert_map = mem.get<int>(mapping.size(), mapping.data());
        }
        for (int i = 0; i < c.num_layers + (conf ? 3 : 0); ++i) {
            bool draft = i >= c.num_layers;
            const auto p = (draft ? "mtp." + to_string(i-c.num_layers) : "layers." + to_string(i)) + ".";
            auto &l = draft ? mtp[i-c.num_layers] : layers[i];
            auto mix = [&](const string& name) {
                auto h = p + "hc_" + name + "_";
                auto* packed = raw.contains(h+"fn.bf16") ? bf(h+"fn.bf16") : nullptr;
                return Mix{packed ? nullptr : fp(h+"fn"), fp(h+"scale"), fp(h+"base"), bf(p+name+"_norm.weight"), packed};
            };
            l.attn = mix("attn");
            l.ffn = mix("ffn");
            auto a = p + "attn.", b = a + "compressor.", j = a + "indexer.", e = p + "engram.";
            l.qa = linear(a+"wq_a");
            l.qb = linear(a+"wq_b");
            l.kv = linear(a+"wkv");
            int start = draft ? 0 : plan.attn.offset / 8;
            int groups = draft || !plan.attn.rows ? 8 : plan.attn.rows / 8;
            for (int g = 0; g < groups; ++g)
                l.oa_groups[g].fq = &fitq20_rank.linear.at(a+"wo_a.weight."+to_string(start+g));
            l.ob = linear(a+"wo_b");
            l.qn = bf(a+"q_norm.weight");
            l.kvn = bf(a+"kv_norm.weight");
            l.sink = fp(a+"attn_sink");
            l.router = bf(p+"ffn.gate.weight");
            l.bias = fp(p+"ffn.gate.bias");
            if (!draft && c.kv[i])
                l.compressor = {bf(b+"wkv.weight"), i == 20 ? nullptr : bf(b+"wgate.weight"),
                                bf(b+"norm.weight"), bf(j+"wk.weight"), bf(j+"k_norm.weight")};
            if (!draft && c.index[i])
                l.indexer = {nullptr, nullptr, bf(j+"weights_proj.weight"), linear(j+"wq_b").fq};
            if (!draft && c.engram[i])
                l.engram = {nullptr, nullptr, bf(e+"q_weight"), bf(e+"k_weight"), linear(e+"wkv").fq};
            if (!fitq20_rank.shared[i].gate.valid()) throw runtime_error("missing shared expert " + p);
        }
        return;
#else
        throw runtime_error("FITQ 2.0 support is disabled");
#endif
    }
#if HDLAB_DSV41_QUANT_MXFP
    const int hidden = c.hidden_size, inter = c.moe_intermediate_size;
    Reader r{mem, c, {}};
    auto vocab = [&](string k, Vocab v, int dim = 0) {
        if (!dim) dim = hidden;
        auto t = r.read(k, Type::BF16, {c.vocab_size, dim});
        if (!v.rows)
            return static_cast<BFloat *>(nullptr);
        return mem.get<BFloat>(size_t(v.rows) * dim, t.data + size_t(v.offset) * dim * 2);
    };
    embed = host_embed ? nullptr : vocab("embed.weight", plan.embed[rank]);
    head = vocab("head.weight", plan.head[rank]);
    norm = r.bf("norm.weight", {hidden});
    r.files.clear();
    if (conf) {
        main_proj = r.linear("mtp.0.main_proj", hidden, 3 * hidden);
        main_norm = r.bf("mtp.0.main_norm.weight", {hidden});
        draft_norm = r.bf("mtp.2.norm.weight", {hidden});
        markov_embed = r.bf("mtp.2.markov_head.embed.weight", {c.vocab_size, 256});
        markov_head = vocab("mtp.2.markov_head.head.weight", plan.head[rank], 256);
        confidence = mem.get<float>(hidden + 256, conf);
        int mapping[128];
        for (int e = 0; e < 128; e++)
            mapping[e] = expert_local(plan.dspark_ep[rank], e);
        expert_map = mem.get<int>(128, mapping);
        r.files.clear();
    }
    for (int i = 0; i < c.num_layers + (conf ? int(std::size(mtp)) : 0); i++) {
        bool draft = i >= c.num_layers;
        auto &l = draft ? mtp[i - c.num_layers] : layers[i];
        int experts = draft ? 128 : c.num_routed_experts;
        string p = (draft ? "mtp." : "layers.") + to_string(draft ? i - c.num_layers : i) + ".", a = p + "attn.", f = p + "ffn.",
               s = f + "shared_experts.";
        auto mix = [&](string k) {
            auto h = p + "hc_" + k + "_";
            return Mix{r.fp(h + "fn", {24, 4 * hidden}), r.fp(h + "scale", {3}), r.fp(h + "base", {24}),
                       r.bf(p + k + "_norm.weight", {hidden})};
        };
        l.attn = mix("attn");
        l.ffn = mix("ffn");
        l.qa = r.linear(a + "wq_a", 1280, hidden);
        auto heads = draft ? Vocab{} : plan.attn;
        Vocab groups{heads.offset * 128, heads.rows * 128};
        l.qb = r.linear(a + "wq_b", c.num_heads * 512, 1280, {{heads.offset * 512, heads.rows * 512}});
        l.kv = r.linear(a + "wkv", 512, hidden);
        l.oa = r.linear(a + "wo_a", 8192, 4096, {groups}, true);
        l.ob = r.linear(a + "wo_b", hidden, 8192, {groups, true});
        l.qn = r.bf(a + "q_norm.weight", {1280});
        l.kvn = r.bf(a + "kv_norm.weight", {512});
        l.sink = r.fp(a + "attn_sink", {c.num_heads});
        l.router = r.bf(f + "gate.weight", {experts, hidden});
        l.bias = r.fp(f + "gate.bias", {experts});
        if (!draft)
            l.vl = r.fp(f + "gate.bias_vl", {experts});
        l.gate = r.linear(s + "w1", inter, hidden, {plan.shared[rank]});
        l.up = r.linear(s + "w3", inter, hidden, {plan.shared[rank]});
        l.down = r.linear(s + "w2", hidden, inter, {plan.shared[rank], true});
        string b = a + "compressor.", j = a + "indexer.", e = p + "engram.";
        if (!draft && c.kv[i])
            l.compressor = {r.bf(b + "wkv.weight", {512, hidden}),
                            i == 20 ? nullptr : r.bf(b + "wgate.weight", {512, hidden}),
                            r.bf(b + "norm.weight", {512}), r.bf(j + "wk.weight", {128, 512}),
                            r.bf(j + "k_norm.weight", {128})};
        if (!draft && c.index[i]) {
            auto q = r.linear(j + "wq_b", 4096, 1280);
            l.indexer = {q.w, q.s, r.bf(j + "weights_proj.weight", {32, hidden})};
        }
        if (!draft && c.engram[i]) {
            auto w = r.linear(e + "wkv", 25600, 6144);
            l.engram = {w.w, w.s, r.bf(e + "q_weight", {4, hidden}), r.bf(e + "k_weight", {4, hidden})};
        }
        auto base = f + "experts.";
        if (draft || c.mx[i]) {
            const auto draft_range = plan.dspark_ep[rank];
            const int count = draft ? draft_range.rows : local_experts;
            for (int t = 0; t < count; t++) {
                auto slice = draft ? ExpertSlice{draft_range.offset + t, 0, inter} : local[t];
                auto k = base + to_string(slice.global_expert) + ".";
                Projection gu[]{r.proj(k + "w1", inter, hidden, true), r.proj(k + "w3", inter, hidden, true)};
                auto down = r.proj(k + "w2", hidden, inter, true);
                array<vector<uint8_t>, 2> storage[3];
                if (!draft) {
                    slice_fp4(gu[0], slice, inter_width, false, storage[0]);
                    slice_fp4(gu[1], slice, inter_width, false, storage[1]);
                    slice_fp4(down, slice, inter_width, true, storage[2]);
                }
                l.w13 = r.upload(repack(gu), l.w13, t, count);
                l.w2 = r.upload(repack({&down, 1}), l.w2, t, count);
            }
        }
#if HDLAB_ENABLE_QUANT_FITQ10
        else if (local_experts) {
            vector<fitq10::ExpertDesc> table(local_experts);
            uint8_t *buffer = nullptr;
            load_fitq(
                c.root, i, local, hidden, inter,
                [&](unsigned t, auto desc) {
                    auto bytes = desc.gate_up.bytes() + desc.down.bytes();
                    if (!t) {
                        buffer = mem.get<uint8_t>(local_experts * bytes);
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
                c.clamp_limit, checkpoint::file_for(c.files, base + "0.w1.trellis"));
            l.experts = mem.get<fitq10::ExpertDesc>(local_experts, table.data());
        }
#endif
        r.files.clear();
    }
#endif
}
} // namespace hdlab::dsv41
