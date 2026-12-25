#include "../core/check.hpp"
#include "models/qwen38_fn/qwen38_dspark_weights.hpp"
#include "models/qwen38_fn/qwen38_sha256.hpp"
#include <cstring>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::qwen38;
using std::string;
using std::to_string;

static constexpr std::string_view config =
    R"({"block_size":7,"confidence_head_with_markov":true,"head_dim":128,"hidden_size":2560,)"
    R"("intermediate_size":9728,"markov_rank":256,"mask_token_id":248070,"num_attention_heads":32,)"
    R"("num_hidden_layers":5,"num_key_value_heads":8,"rms_norm_eps":1e-06,"rope_theta":10000000,)"
    R"("target_layer_ids":[1,12,23,34,45],"vocab_size":248320})";

static string sha(std::string_view data) {
    Sha256 h;
    h.update(data.data(), data.size());
    string hex;
    for (auto byte : h.finish()) {
        hex += "0123456789abcdef"[byte >> 4];
        hex += "0123456789abcdef"[byte & 15];
    }
    return hex;
}

// Full dimensions with sparse zero streams and BF16 data. Only signs and
// nonzero FP16 scales need physical storage in the anonymous file.
static string fixture(int fd, unsigned bits = 5) {
    struct Entry {
        string before, after, prefix;
        size_t zero_bytes;
    };
    std::map<string, Entry> entries;
    auto exact = [&](string name, string shape, size_t elements) {
        entries[name] = {R"("dtype":"BF16","kind":"exact","layer":-1,)",
                         R"(,"role":"bf16","shape":[)" + shape + "]", "", 2 * elements};
    };
    auto packed = [&](string stem, unsigned n, unsigned k, unsigned rot = 512) {
        const auto shape = to_string(n) + "," + to_string(k);
        if (!bits) return exact(stem + ".weight", shape, size_t(n)*k);
        if (bits == 8) {
            entries[stem + ".weight"] = {
                R"("kind":"plain8","layer":-1,)",
                R"(,"role":"matrix","rot_in":1,"rot_out":1,"shape":[)" + shape + R"(],"sign_in":null)",
                string(2*n, '\x3c'), size_t(n)*k};
            return;
        }
        const string sign = "DRAFT.in." + stem;
        const auto r = to_string(rot), cols = to_string(k);
        entries[sign] = {R"("block":)" + r + R"(,"kind":"signs","layer":-1,"n":)" + cols + ",",
                         R"(,"role":"signs","shape":[)" + cols + "]",
                         string(k / 8, char(entries.size() + 1)), 0};
        entries[stem + ".weight"] = {
            R"("L":32,"V":4,"centre":)" + string(bits == 4 ? "28.5" : bits == 5 ? "114.5" : "112.5") +
            R"(,"code":"t)" + to_string(bits) + R"(","effort":"1x","kS":)" + to_string(4*bits) +
            R"(,"kind":"packed","layer":-1,)",
            R"(,"role":"matrix","rot_in":)" + r + R"(,"rot_out":1,"shape":[)" + to_string(n) +
            "," + cols + R"(],"sign_in":")" + sign + R"(","unit":0.125)",
            string(2 * n, '\x3c'), size_t(n) * k * bits / 8};
    };
    packed("fc", 2560, 12800);
    exact("hidden_norm.weight", "2560", 2560);
    exact("norm.weight", "2560", 2560);
    for (unsigned i = 0; i < 5; ++i) {
        const string l = "layers." + to_string(i) + ".", a = l + "self_attn.", m = l + "mlp.";
        for (auto s : {"q_norm", "k_norm"}) exact(a + s + ".weight", "128", 128);
        for (auto s : {"input_layernorm", "post_attention_layernorm"})
            exact(l + s + ".weight", "2560", 2560);
        packed(a + "q_proj", 4096, 2560);
        packed(a + "k_proj", 1024, 2560);
        packed(a + "v_proj", 1024, 2560);
        packed(a + "o_proj", 2560, 4096, 4096);
        packed(m + "gate_proj", 9728, 2560);
        packed(m + "up_proj", 9728, 2560);
        packed(m + "down_proj", 2560, 9728);
    }
    for (auto s : {"markov_w1", "markov_w2"})
        exact(string("markov_head.") + s + ".weight", "248320,256", 248320 * 256);
    exact("confidence_head.proj.weight", "1,2816", 2816);
    exact("confidence_head.proj.bias", "1", 1);

    string hashes = "{", tensors = "{";
    size_t cursor = 0;
    std::map<size_t, string> writes;
    std::map<std::pair<string, size_t>, string> cache;
    for (const auto& [name, e] : entries) {
        auto part = [&](string key, size_t bytes) {
            cursor = (cursor + 63) & ~size_t(63);
            const size_t offset = cursor;
            cursor += bytes;
            return "\"" + key + "\":[" + to_string(offset) + "," + to_string(bytes) + "]";
        };
        string parts;
        if (!e.prefix.empty()) {
            parts = part(e.zero_bytes ? "s_row" : "bits", e.prefix.size());
            writes[cursor - e.prefix.size()] = e.prefix;
        }
        if (e.zero_bytes) {
            if (parts.empty()) parts = part("data", e.zero_bytes);
            else parts += "," + part(bits == 8 ? "u8" : "streams", e.zero_bytes);
        }
        auto& digest = cache[{e.prefix, e.zero_bytes}];
        if (digest.empty()) {
            string bytes = e.prefix;
            bytes.resize(bytes.size() + e.zero_bytes);
            digest = sha(bytes);
        }
        const string key = "\"" + name + "\":";
        hashes += key + "\"" + digest + "\",";
        tensors += key + "{" + e.before + "\"parts\":{" + parts + "}" + e.after + "},";
    }
    hashes.back() = tensors.back() = '}';
    const auto digest = sha("{\"tensor_sha256\":" + hashes + ",\"tensors\":" + tensors + "}");
    string header = R"({"format":"FITQ","meta":{"config":)" + string(config) +
                    R"(,"partial":null,"signature":")" + string(64, '0') +
                    R"(","tensor_sha256":)" + hashes + R"(,"weights_sha256":")" + digest +
                    R"("},"tensors":)" + tensors + R"(,"version":1})";
    header.replace(header.find(string(64, '0')), 64, sha(header));
    header.append((0 - 16 - header.size()) % 64, ' ');
    uint64_t length = header.size();
    CHECK(ftruncate(fd, 16 + length + cursor) == 0);
    CHECK(pwrite(fd, "FITQ\1\0\0\0", 8, 0) == 8);
    CHECK(pwrite(fd, &length, 8, 8) == 8);
    CHECK(pwrite(fd, header.data(), length, 16) == ssize_t(length));
    for (const auto& [offset, data] : writes)
        CHECK(pwrite(fd, data.data(), data.size(), 16 + length + offset) == ssize_t(data.size()));
    return digest;
}

static void rejects(std::string_view reason, auto test) {
    try { test(); }
    catch (const std::runtime_error& e) {
        CHECK(std::string_view(e.what()).find(reason) != std::string_view::npos);
        return;
    }
    CHECK(false);
}

static void verify(DSparkSidecar& file) {
    const auto& w = file.weights();
    CHECK(file.tensor_count() == 98 && w.bytes == 590552064 && w.bytes % 256 == 0);
    static_assert(DSparkWeights::borrow_embed_tokens && DSparkWeights::borrow_lm_head);
    CHECK(w.fc.plan.rot_in == 512 && w.fc.offset == 0);
    for (const auto& l : w.layers) {
        CHECK(l.out.plan.rot_in == 4096 && l.out.plan.layout.rows == 2560);
        CHECK(l.k.offset != l.v.offset && l.gate.offset != l.up.offset);
    }
    std::vector<uint8_t> strip(fitq10::min_strip_bytes);
    rejects("copy failed", [&] { file.stage(strip, [](uint64_t, fitq10::Bytes) { return false; }); });
    uint64_t end = 0;
    unsigned signs = 0;
    auto check_signs = [&](const DSparkMatrix& matrix, fitq10::Bytes bytes) {
        const auto& p = matrix.plan;
        const auto start = matrix.offset + p.in_offset();
        if (start < end || start >= end + bytes.size()) return;
        CHECK(start + p.layout.columns / 8 <= end + bytes.size());
        Sha256 hash;
        hash.update(bytes.data() + (start - end), p.layout.columns / 8);
        CHECK(hash.finish() == p.sign_in_digest);
        ++signs;
    };
    file.stage(strip, [&](uint64_t offset, fitq10::Bytes bytes) {
        CHECK(offset == end && offset % 16 == 0 && bytes.size() <= strip.size());
        check_signs(w.fc, bytes);
        for (const auto& l : w.layers)
            for (auto matrix : {&l.q, &l.k, &l.v, &l.out, &l.gate, &l.up, &l.down})
                check_signs(*matrix, bytes);
        end += bytes.size();
        return true;
    });
    CHECK(signs == 36);
    CHECK(end == w.confidence_bias.offset + 2 && end == 590551874);
    std::printf("98 tensors, %llu staged bytes, %llu aligned bytes\n",
                (unsigned long long)end, (unsigned long long)w.bytes);
}

static void test_vocab() {
    auto parse = [](const string& data) {
        std::istringstream input(data);
        return dspark::parse_draft_vocab(input);
    };
    string data;
    for (unsigned i = 0; i < 65536; ++i) data += to_string(2*i)+"\t";
    const auto ids = parse(data);
    dspark::FastOptions opt{ids.data(),unsigned(ids.size())};
    CHECK(opt.words == 65536 && opt.full(55) == 110 && opt.full(65535) == 131070);
    CHECK(dspark::FastOptions{}.full(248319) == 248319);
    rejects("strictly increasing",[&] { parse(data+"131070"); });
    rejects("strictly increasing",[&] { parse(data+"0"); });
    rejects("expected 65536",[&] { parse(data+"131071"); });
    rejects("expected 65536",[&] { parse("1 2"); });
    for (auto bad : {"-1","248320","1.5","12x","4294967296"})
        rejects("invalid vocabulary",[&] { parse(bad); });
    for (unsigned i = 131071; i < 196607; ++i) data += to_string(i)+"\r\n";
    CHECK(parse(data).size() == 131072);
    rejects("too large",[&] { parse(data+"248319"); });
}

static void test_fast_plan(const string& path,const string& digest) {
    const int fd = memfd_create("draft-vocabulary",MFD_CLOEXEC);
    CHECK(fd >= 0);
    const auto vocab = "/proc/self/fd/"+to_string(fd);
    string data;
    for (unsigned i = 0; i < 65536; ++i) data += to_string(i*3)+"\n";
    CHECK(write(fd,data.data(),data.size()) == ssize_t(data.size()));
    CHECK(!setenv("HDLAB_DRAFT_VOCAB",vocab.c_str(),1));
    CHECK(!unsetenv("HDLAB_TOKEN_RECYCLE"));
    CHECK(!unsetenv("HDLAB_DSPARK_CONF_CUT"));
    dspark::FastOptions defaults{};
    CHECK(dspark::load_draft_vocab(defaults).size() == 65536 && !defaults.recycle && !defaults.cut);
    CHECK(!setenv("HDLAB_TOKEN_RECYCLE","1",1));
    CHECK(!setenv("HDLAB_DSPARK_CONF_CUT","0.4",1));
    auto file = DSparkSidecar::open_pinned(path,digest,{fitq10::Mode::Fast});
    CHECK(close(fd) == 0);
    const auto& plan = file.weights();
    uint64_t next = plan.layers.front().k.offset;
    for (const auto& l : plan.layers) {
        for (auto m : {&l.k,&l.v}) {
            CHECK(m->offset == next);
            next += (m->plan.bytes()+15)&~uint64_t(15);
        }
    }
    CHECK(next == plan.layers.front().input_norm.offset);
    CHECK(next-plan.layers.front().k.offset <= (32u<<20));
    CHECK(plan.fc.ids_offset == 590552064 && plan.bytes == plan.fc.ids_offset+65536*4);
    auto base = static_cast<uint8_t*>(mmap(nullptr,plan.bytes,PROT_READ|PROT_WRITE,
                                           MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    CHECK(base != MAP_FAILED);
    std::vector<uint8_t> strip(fitq10::min_strip_bytes);
    file.stage(strip,[&](uint64_t offset,fitq10::Bytes bytes) {
        if (offset == plan.fc.ids_offset) {
            CHECK(bytes.size() == 65536*4);
            std::memcpy(base+offset,bytes.data(),bytes.size());
        }
        return true;
    });
    const auto opt = plan.fc.bind(base).fast;
    CHECK(opt.recycle && opt.cut == .4f && opt.words == 65536);
    CHECK(opt.full(17) == 51 && opt.full(65535) == 196605);
    CHECK(!munmap(base,plan.bytes));
    CHECK(!setenv("HDLAB_DRAFT_VOCAB","off",1));
    CHECK(!setenv("HDLAB_TOKEN_RECYCLE","0",1));
    dspark::FastOptions disabled{};
    CHECK(dspark::load_draft_vocab(disabled).empty() && !disabled.recycle);
    CHECK(!setenv("HDLAB_DSPARK_CONF_CUT","nan",1));
    rejects("confidence cut",[&] { dspark::load_draft_vocab(disabled); });
    // Leave invalid Fast settings in place while the Strict fixture opens.
    CHECK(!setenv("HDLAB_DRAFT_VOCAB","/nonexistent/vocabulary",1));
}

int main(int argc, char** argv) {
    test_vocab();
    CHECK(argc <= 2);
    const int fd = memfd_create("synthetic-dspark", MFD_CLOEXEC);
    CHECK(fd >= 0);
    const auto path = "/proc/self/fd/" + to_string(fd);
    const auto digest = fixture(fd);
    test_fast_plan(path,digest);
    rejects("digest mismatch", [&] { DSparkSidecar::open_pinned(path, string(64, '0')); });
    rejects("cannot open DSpark FITQ", [&] { DSparkSidecar::open("/nonexistent/drafter.fitq"); });
    CHECK(DSparkSidecar::open(path).weights_sha256() == digest);
    auto sidecar = DSparkSidecar::open_pinned(path, digest);
    CHECK(sidecar.weights_sha256() == digest);
    CHECK(sidecar.weights().layers[0].k.plan.sign_in_digest !=
          sidecar.weights().layers[0].v.plan.sign_in_digest);
    verify(sidecar);
    auto file = fitq10::Container::open(path, {digest});
    CHECK(close(fd) == 0);
    auto plan = [&] {
        std::vector<dspark_detail::Record> records;
        dspark_detail::plan(file, {}, records);
    };
    auto node = file.tensors.extract("norm.weight");
    rejects("missing norm.weight", plan);
    node.key() = "lm_head.weight";
    file.tensors.insert(std::move(node));
    rejects("missing norm.weight", plan);
    node = file.tensors.extract("lm_head.weight");
    node.key() = "norm.weight";
    file.tensors.insert(std::move(node));
    file.tensors.emplace("extra", fitq10::Tensor{});
    rejects("unexpected tensor count", plan);
    file.tensors.erase("extra");
    file.tensors.at("fc.weight").shape = {12800, 2560};
    rejects("shape or rotation for fc.weight", plan);
    file.tensors.at("fc.weight").shape = {2560, 12800};
    file.tensors.at("layers.0.self_attn.k_proj.weight").sign_in = "DRAFT.in.layers.0.self_attn.v_proj";
    rejects("signs for layers.0.self_attn.k_proj", plan);
    string bad(config);
    bad.replace(bad.find("248070"), 6, "248071");
    rejects("mask_token_id", [&] { dspark_detail::validate_meta(bad); });
    // Duplicate directory keys must fail before integrity checks or map insertion.
    const string duplicate = R"({"tensors":{"fc.weight":{},"fc.weight":{}}})";
    std::array<uint8_t, 64> malformed{};
    std::memcpy(malformed.data(), "FITQ\1\0\0\0", 8);
    malformed[8] = 48;
    CHECK(duplicate.size() <= 48);
    std::memcpy(malformed.data() + 16, duplicate.data(), duplicate.size());
    rejects("duplicate", [&] { fitq10::Container::parse(malformed); });
    if (argc == 2) {
        auto external = DSparkSidecar::open(argv[1]);
        verify(external);
    }
    for (unsigned bits : {4,6,8,0}) {
        const int tmp = memfd_create("dspark-codec", MFD_CLOEXEC);
        CHECK(tmp >= 0);
        const auto name = "/proc/self/fd/" + to_string(tmp);
        const auto pin = fixture(tmp,bits);
        auto draft = DSparkSidecar::open_pinned(name,pin);
        auto streamed = DSparkSidecar::open_pinned(name,pin,{},fitq10::VerifyMode::Streamed);
        CHECK(close(tmp) == 0);
        CHECK(draft.tensor_count() == (bits && bits < 8 ? 98 : 62));
        const auto& fc = draft.weights().fc;
        uint16_t base{};
        auto bound = fc.bind(reinterpret_cast<const uint8_t*>(&base));
        CHECK(bound.is_exact() == !bits);
        if (!bits) CHECK(bound.bf16_data == &base);
        else CHECK(bound.layout.code == (bits == 4 ? fitq10::Code::t4 :
                                        bits == 6 ? fitq10::Code::t6 : fitq10::Code::plain8));
        std::vector<uint8_t> strip(fitq10::min_strip_bytes);
        uint64_t end = 0;
        draft.stage(strip,[&](uint64_t offset,fitq10::Bytes bytes) {
            CHECK(offset >= end && offset < end+16);
            end = offset+bytes.size();
            return true;
        });
        CHECK(end == draft.weights().confidence_bias.offset+2);
        CHECK(streamed.weights().bytes == draft.weights().bytes);
        uint64_t total = 0;
        streamed.stage(strip,[&](uint64_t offset,fitq10::Bytes bytes) {
            CHECK(offset+bytes.size() <= end);
            total += bytes.size();
            return true;
        });
        CHECK(total == end);
    }
    std::puts("Synthetic DSpark checks passed");
}
