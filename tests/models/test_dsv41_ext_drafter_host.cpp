// SPDX-License-Identifier: Apache-2.0
#include "models/deepseek_v41_flash/dsv41_ext_drafter.hpp"
#include <cstring>
#include "dsv41_fitq_fixture.hpp"
#include <cmath>
#include <iostream>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::dsv41;
using namespace std;
namespace fs = std::filesystem;

namespace {
using fitq20::Code;
using test::json;
using test::quote;
using test::Object;
using quant::to_bf16;

template<class F> void rejects(F f, string_view reason = {}) {
    try { f(); } catch (const exception &e) {
        assert(string_view(e.what()).find(reason) != string_view::npos);
        return;
    }
    assert(false);
}

struct Temp {
    fs::path root;
    Temp() {
        char name[] = "/tmp/ext-drafter-XXXXXX";
        auto *dir = mkdtemp(name);
        assert(dir);
        root = dir;
    }
    ~Temp() { fs::remove_all(root); }
};

void config(const fs::path &dir, bool eagle, unsigned d, bool shared, unsigned k, const Object &extra = {}) {
    Object cfg{{"hidden_size", to_string(d)}, {"draft_hidden_size", to_string(d)},
               {"vocab_size", to_string(d == 2 ? 20 : d)}, {"num_layers", eagle ? "1" : "3"},
               {"drafter_type", quote(eagle ? "EAGLE-3" : "DFlash-2")},
               {"max_block_k", to_string(k)}, {"has_confidence_head", "true"},
               {"shares_target_lm_head", shared ? "true" : "false"},
               {"markov_rank", eagle ? "0" : to_string(d)}};
    if (eagle) cfg["target_layer_ids"] = R"({"low":2,"mid":16,"high":41})";
    else if (d > 2) cfg["target_layer_ids"] = "[1,5,19]";
    cfg.insert(extra.begin(), extra.end());
    ofstream(dir / "config.json") << json(cfg);
}

// Extend the existing checksummed fixture with mixed-code packed projections.
struct Mixed : test::Fixture {
    uint64_t planned{};
    void matrix(string name, unsigned n, unsigned k, Code code) {
        name += ".weight";
        auto dim = [](unsigned x) { return to_string(x); };
        auto append = [&](string id, string type, string shape, const string &value) {
            bytes.resize((bytes.size() + 255) / 256 * 256);
            auto start = bytes.size();
            bytes += value;
            planned += (value.size() + 255) / 256 * 256;
            header[name + "." + id] = json({{"dtype", quote(type)}, {"shape", shape},
                {"data_offsets", "[" + to_string(start) + "," + to_string(bytes.size()) + "]"}});
        };
        string scales(n * 4, 0);
        float scale = .0001f;
        for (unsigned j = 0; j < n; ++j) memcpy(scales.data() + j * 4, &scale, 4);
        auto words = fitq20::tile_words(code);
        string streams(n / 16 * (k / 16) * words * 4, 0);
        append("s_row", "F32", "[" + dim(n) + "]", scales);
        append("streams", "U32", "[" + dim(k / 16) + "," + dim(n / 16) + "," + dim(words) + "]", streams);
        bool rotated = k == 256;
        tensors[name] = json({{"kind", quote("packed")}, {"code", quote(string(fitq20::code_name(code)))},
            {"unit", "1"}, {"role", quote("test")}, {"layer", "0"}, {"shard", "0"},
            {"effort", quote("1x")}, {"tile_order", quote("input_major")},
            {"shape", "[" + dim(n) + "," + dim(k) + "]"}, {"rot_in", rotated ? "256" : "1"},
            {"rot_out", "1"}, {"sign_in", rotated ? quote("shared.signs") : "null"},
            {"parts", json({{"s_row", quote(name + ".s_row")}, {"streams", quote(name + ".streams")}})}});
        hashes[name] = quote(fitq20::detail::sha256_hex(scales + streams));
    }

    void exact(string name, unsigned n, unsigned k) {
        add(name + ".weight", "exact", n, k);
        if (name.ends_with("norm")) {
            auto start = bytes.size() - n * k * 2;
            uint16_t one = to_bf16(1.f);
            for (size_t j = start; j < bytes.size(); j += 2) memcpy(bytes.data() + j, &one, 2);
            hashes[name + ".weight"] = quote(fitq20::detail::sha256_hex(bytes.substr(start)));
        }
        planned += (n * k * 2 + 255) / 256 * 256;
    }
};

void fitq_fixture(bool eagle) {
    Temp dir;
    constexpr unsigned d = 256;
    config(dir.root, eagle, d, eagle, eagle ? 3 : 63);
    Mixed f;
    f.add("shared.signs", "signs", d, 1);
    f.planned += 256;
    f.matrix("fc", d, 3 * d, Code::fq4);
    for (unsigned i = 0; i < (eagle ? 1 : 3); ++i) {
        string p = "layers." + to_string(i) + ".";
        f.exact(p + "input_layernorm", 1, d);
        f.exact(p + "post_attention_layernorm", 1, d);
        for (auto q : {"q", "k", "v", "o"}) f.matrix(p + "self_attn." + q + "_proj", d, d, Code::fq4);
        f.matrix(p + "mlp.gate_proj", d, d, Code::fq3);
        f.matrix(p + "mlp.up_proj", d, d, Code::fq2);
        f.matrix(p + "mlp.down_proj", d, d, i == 1 ? Code::fq2 : Code::fq6);
    }
    f.exact("norm", 1, d);
    f.exact("confidence_head", 1, d);
    if (!eagle) {
        f.matrix("lm_head", d, d, Code::fq4);
        f.exact("markov_head.embed", d, d);
        f.matrix("markov_head.head", d, d, Code::fq6);
    }
    f.save(dir.root);
    auto cp = ExtDrafterCheckpoint::open(dir.root);
    assert(cp.config().shares_target_lm_head == eagle);
    assert(cp.config().target_layer_ids == (eagle ? vector<unsigned>{2,16,41} : vector<unsigned>{1,5,19}));
    assert(cp.plan_vram_bytes() == f.planned);
    vector<uint16_t> head(d * d, to_bf16(1.f));
    ExtTargetHead shared{};
    if (eagle) {
        rejects([&] { cp.host_rank(); });
        shared = {{head.data(), d, d}, 0};
    }
    auto bytes = cp.plan_vram_bytes();
    unique_ptr<void, decltype(&free)> arena(aligned_alloc(256, bytes), free);
    auto copy = [](void *dst, const void *src, size_t n) { memcpy(dst, src, n); };
    rejects([&] { cp.stage_rank(arena.get(), bytes - 1, copy, shared); });
    auto rank = cp.stage_rank(arena.get(), bytes, copy, shared);
    assert(rank.fc.fq.data == arena.get() && rank.fc.fq.code == Code::fq4);
    assert(rank.layers[0].gate.fq.code == Code::fq3 && rank.layers[0].up.fq.code == Code::fq2);
    assert(rank.layers[0].q.fq.sign_in && rank.layers[0].q.fq.sign_in == rank.layers.back().down.fq.sign_in);
    if (eagle) assert(rank.head.weight.bf16 == head.data());
    else assert(rank.markov_head.fq.code == Code::fq6 && rank.layers[1].down.fq.code == Code::fq2);
    assert(rank.workspace_bytes(32, 3) > rank.workspace_bytes(1, 3));
    const auto scratch_bytes = rank.workspace_bytes(32, 3);
    assert(cp.plan_vram_bytes(32, 3, shared) == f.planned + scratch_bytes);
    unique_ptr<void, decltype(&free)> scratch(aligned_alloc(256, scratch_bytes), free);
    assert(scratch);
    ext_detail::Scratch view(rank, 32, 3, {scratch.get(), scratch_bytes});
    assert(view.bytes == scratch_bytes && view.linear.data);
    rejects([&] { ext_detail::Scratch short_view(rank, 32, 3, {scratch.get(), scratch_bytes - 1}); });
    rejects([&] { rank.workspace_bytes(1, rank.config.max_block_k + 1); });
    vector<uint16_t> taps(d * 3, to_bf16(1.f));
    int anchor = 7;
    vector<uint16_t> seeds(d, to_bf16(1.f));
    ExtDraftInput input{1, 1, taps.data(), eagle ? seeds.data() : nullptr, &anchor, .5f};
    auto p = propose_host_ref(rank, input);
    assert(p.lengths[0] == 1 && p.steps[0].tokens[0] == 0 && p.steps[0].confidence == .5f);
    assert(isfinite(p.steps[0].logits[0]));
    if (eagle) assert(p.steps[0].logits[0] != 0);
    auto mapped = cp.host_rank(shared);
    auto ref = propose_host_ref(mapped, input);
    for (int j = 0; j < 16; ++j) {
        assert(p.steps[0].logits[j] == ref.steps[0].logits[j]);
        assert(p.steps[0].tokens[j] == ref.steps[0].tokens[j]);
    }
    config(dir.root, eagle, d, eagle, 64);
    rejects([&] { ExtDrafterCheckpoint::open(dir.root); });
    cout << (eagle ? "EAGLE-3" : "DFlash-2") << " FITQ plan and stage: " << bytes << " bytes\n";
}

// A tiny BF16 model with independently calculable dot products.
void bf_fixture(const fs::path &dir, bool eagle, bool extra_norm = false) {
    config(dir, eagle, 2, true, eagle ? 3 : 63);
    Object header;
    string bytes;
    auto add = [&](string key, unsigned rows, unsigned cols, vector<float> values = {}) {
        auto start = bytes.size();
        values.resize(rows * cols);
        for (float x : values) {
            auto raw = to_bf16(x);
            bytes.append(reinterpret_cast<const char *>(&raw), 2);
        }
        string shape = "[" + (rows == 1 ? "" : to_string(rows) + ",") + to_string(cols) + "]";
        header[key + ".weight"] = json({{"dtype", quote("BF16")}, {"shape", shape},
            {"data_offsets", "[" + to_string(start) + "," + to_string(bytes.size()) + "]"}});
    };
    add("fc", 2, 6, {1,0,0,0,1,0, 0,0,0,1,0,1});
    for (unsigned i = 0; i < (eagle ? 1 : 3); ++i) {
        string p = "layers." + to_string(i) + ".";
        add(p + "input_layernorm", 1, 2, {1,1});
        add(p + "post_attention_layernorm", 1, 2, {1,1});
        add(p + "self_attn.q_proj", 2, 2);
        add(p + "self_attn.k_proj", 2, 2);
        vector<float> identity{1,0,0,1}, zero;
        add(p + "self_attn.v_proj", 2, 2, eagle ? identity : zero);
        add(p + "self_attn.o_proj", 2, 2, eagle ? identity : zero);
        for (auto name : {"gate", "up", "down"})
            add(p + "mlp." + name + "_proj", 2, 2, eagle ? identity : zero);
    }
    if (!eagle) {
        add("markov_head.embed", 20, 2, {1,0,0,1});
        add("markov_head.head", 20, 2, {0,3,3,0});
    }
    add("norm", 1, 2, {1,1});
    add("confidence_head", 1, 2, {1,1});
    if (extra_norm) add("layers.0.self_attn.q_norm", 1, 2, {1,1});
    string data = json(header);
    data.resize((data.size() + 7) / 8 * 8, ' ');
    uint64_t len = data.size();
    ofstream(dir / "model.safetensors", ios::binary).write(reinterpret_cast<char *>(&len), 8) << data << bytes;
}

void unsupported_architectures() {
    Temp dir;
    bf_fixture(dir.root, false);
    for (const auto &[key, value] : Object{{"rope_theta", "10000"}, {"rope_parameters", "{}"},
                                         {"num_key_value_heads", "2"}, {"qk_norm", "true"}}) {
        config(dir.root, false, 2, true, 63, {{key, value}});
        rejects([&] { ExtDrafterCheckpoint::open(dir.root); }, key);
    }
    config(dir.root, false, 2, true, 63, {{"num_attention_heads", "2"}, {"num_key_value_heads", "2"}});
    assert(ExtDrafterCheckpoint::open(dir.root).config().num_attention_heads == 2);
    bf_fixture(dir.root, false, true);
    rejects([&] { ExtDrafterCheckpoint::open(dir.root); }, "layers.0.self_attn.q_norm.weight");
}

void reference() {
    Temp dir;
    bf_fixture(dir.root, false);
    auto cp = ExtDrafterCheckpoint::open(dir.root);
    assert(cp.config().target_layer_ids == vector<unsigned>({37,38,39}));
    assert(cp.plan_vram_bytes() == 32 * 256);
    vector<uint16_t> head(40);
    head[0] = to_bf16(.5f);
    head[3] = to_bf16(.25f);
    rejects([&] { cp.host_rank({{head.data(), 10, 2}, 0}); }, "Markov");
    auto rank = cp.host_rank({{head.data(), 20, 2}});
    int anchors[] = {0, 1};
    // Independently check all three tap offsets. fc produces [3,4] and
    // the final BF16 RMSNorm gives [0.84765625,1.1328125].
    uint16_t fusion[] = {to_bf16(1),0,0,to_bf16(2),to_bf16(2),to_bf16(2)};
    assert(!ext_detail::valid_input(rank, {1, 2, fusion, nullptr, anchors, 0, true}));
    assert(ext_detail::valid_input(rank, {1, 1, fusion, nullptr, anchors, 0, true}));
    auto single = propose_host_ref(rank, {1, 1, fusion, nullptr, anchors});
    assert(single.steps[0].logits[0] == 3.f + .25f * 1.1328125f);
    assert(single.steps[0].logits[1] == .5f * .84765625f);
    for (unsigned k : {1, 3, 7, 15, 31, 63}) {
        vector<uint16_t> taps(2 * k * 6);
        for (unsigned i = 0; i < 2 * k; ++i) {
            auto sign = to_bf16(i == k - 1 ? -1.f : 1.f);
            taps[2 * i] = sign;
            taps[4 * k + 2 * i + 1] = sign;
            taps[8 * k + 2 * i] = taps[8 * k + 2 * i + 1] = sign;
        }
        auto out = propose_host_ref(rank, {2, k, taps.data(), nullptr, anchors, .5f});
        assert(out.lengths == vector<unsigned>({k - 1, k}));
        for (unsigned i = 0; i < 2 * k; ++i) {
            const auto &s = out.steps[i];
            unsigned winner = 1 ^ (i / k) ^ ((i % k) & 1);
            float sign = i == k - 1 ? -1.f : 1.f;
            assert(s.tokens[0] == int(winner));
            assert(s.logits[0] == 3.f + sign * (winner ? .25f : .5f));
            assert(fabsf(s.confidence - 1.f / (1.f + expf(-2.f * sign))) < 1.e-6f);
            if (sign > 0) for (int j = 2; j < 16; ++j) assert(s.tokens[j] == j);
        }
    }
    Temp batch;
    bf_fixture(batch.root, true);
    auto eagle = ExtDrafterCheckpoint::open(batch.root);
    assert(eagle.plan_vram_bytes() == 12 * 256);
    vector<uint16_t> local{to_bf16(1),0,0,to_bf16(1)};
    auto e = eagle.host_rank({{local.data(), 2, 2}, 7});
    rejects([&] { eagle.host_rank({{local.data(), 2, 2}, 19}); });
    vector<uint16_t> taps(6), seeds{to_bf16(1),0,0,to_bf16(1)};
    assert(!ext_detail::valid_input(e, {1, 1, taps.data(), nullptr}));
    assert(ext_detail::valid_input(rank, {1, 2, fusion, seeds.data(), anchors, 0, true}));
    auto out = propose_host_ref(e, {1, 2, taps.data(), seeds.data(), nullptr, 0, true});
    assert(out.steps[0].tokens[0] == 7 && out.steps[1].tokens[0] == 8);
    assert(out.steps[0].tokens[2] == -1 && out.steps[0].logits[1] == 0);
    // Row 1 attends to both rows with equal weight before the identity SwiGLU.
    assert(out.steps[1].logits[0] == 1.359375f);
    assert(out.steps[1].logits[1] == .400390625f);
    config(batch.root, true, 2, false, 3);
    rejects([&] { ExtDrafterCheckpoint::open(batch.root); });
}

void distributions() {
    ExtDraftStep steps[4]{};
    for (int r = 0; r < 2; ++r)
        for (int j = 0; j < 16; ++j) {
            steps[2 * r].tokens[j] = 2 * j + r;
            steps[2 * r].logits[j] = 10000.f - j;
        }
    auto q = external_distribution(steps, 2, 32);
    assert(q.count == 16 && q.chosen_id == 0 && q.chosen_prob == q.probs[0]);
    double mass = 0;
    for (int j = 0; j < 16; ++j) {
        assert(q.ids[j] == j && q.probs[j] > 0);
        assert(abs(q.probs[j] / q.probs[0] - exp(-double(j / 2))) < 1e-12);
        mass += q.probs[j];
    }
    assert(abs(mass - 1) < 1e-12);
    auto solo = external_distribution(span(steps).first(1), 1, 32);
    assert(solo.count == 16 && solo.ids[15] == 30 && solo.chosen_prob < 1);
}

void routes() {
    using K = DrafterKind;
    using R = DualDrafterRouter;
    auto general = make_shared<ExtDrafterRank>(), ko = make_shared<ExtDrafterRank>();
    general->config.kind = ko->config.kind = K::DFlash2;
    general->config.max_block_k = 31;
    ko->config.max_block_k = 7;
    assert(decode_byte_level_bpe("ìĿ´") == "이");
    assert(decode_byte_level_bpe("ĠìķĪëħķ") == " 안녕");
    assert(decode_byte_level_bpe("ìĿ") + decode_byte_level_bpe("´") == "이");
    DomainDrafterSwitcher split(general, ko);
    for (int i = 0; i < 7; ++i) split.update(decode_byte_level_bpe("ìĿ´"));
    assert(split.update(decode_byte_level_bpe("ìĿ")) == general.get());
    assert(split.update(decode_byte_level_bpe("´")) == ko.get() && split.ko_ratio() == 1.f);
    DomainDrafterSwitcher mixed(general, ko);
    for (char byte : string("가 Hello world..."))
        assert(mixed.update(string_view(&byte, 1)) == general.get());
    DomainDrafterSwitcher warmup(general, ko);
    assert(warmup.update("가 나 다 라 마 바 사") == general.get());
    assert(warmup.update("아") == ko.get());
    DomainDrafterSwitcher s(general, ko, 20);
    assert(s.update("Tell me about arrays.") == general.get());
    assert(s.update("def add(a, b): return a + b") == general.get());
    assert(s.update("오늘 날씨가 정말 좋네요. 안녕하세요") == ko.get());
    assert(s.update("가나다라마바아자차카타파하가나다라마바사") == ko.get());
    assert(s.update("0123456789abcdef") == ko.get() && s.ko_ratio() == .2f);
    assert(R::route(1, false, true, s, nullptr, false).rank == ko.get());
    assert(R::route(1, false, true, s, nullptr, false).k == 7);
    assert(R::route(32, false, true, s, nullptr, false).k == 7);
    assert(s.update("xy") == general.get());
    assert(R::route(32, false, true, s, nullptr, false).k == 31);
    assert(s.update("abcdef0123456789abcdef") == general.get());
    string text = "안녕하세요";
    for (char x : text) s.update(string_view(&x, 1));
    assert(s.current() == ko.get() && s.ko_ratio() == .25f);
    assert(DomainDrafterSwitcher(nullptr, ko).update("English") == ko.get());
    assert(DomainDrafterSwitcher(general, nullptr).update("한국어") == general.get());
    assert(!DomainDrafterSwitcher(nullptr, nullptr).current());
    rejects([&] { DomainDrafterSwitcher(general, ko, 0); });
    auto solo = R::route(1, false, true, true, true, true);
    auto priority = R::route(32, true, true, true, true, true);
    auto dp = R::route(32, false, true, true, true, true);
    assert(solo.kind == K::DFlash2 && solo.k == 15);
    assert(priority.kind == K::DFlash2 && priority.k == 15);
    assert(R::route(4, false, false, true, true, true).kind == K::Eagle3);
    assert(dp.kind == K::Eagle3 && dp.k == 2);
    assert(R::route(4, false, true, true, true, true).k == 3);
    assert(R::route(32, false, true, true, false, false).kind == K::DFlash2);
    assert(R::route(32, false, true, false, false, true).kind == K::NoLearn);
    assert(R::route(1, false, false, false, true, true).kind == K::Eagle3);
    assert(R::route(1, false, false, false, false, true).kind == K::NativeDSpark);
    assert(R::route(1, false, false, false, false, false).kind == K::NoLearn);
}
} // namespace

int main() {
    fitq_fixture(false);
    fitq_fixture(true);
    unsupported_architectures();
    reference();
    distributions();
    routes();
    cout << "External drafter host tests passed\n";
}
