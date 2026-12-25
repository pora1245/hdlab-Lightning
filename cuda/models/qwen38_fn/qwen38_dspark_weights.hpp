#pragma once
#include "qwen38_descriptor.hpp"
#include "qwen38_dspark_vocab64k.hpp"

#include "quant/fitq10/canonical_json.hpp"
#include "quant/fitq10/fitq10_loader.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <utility>

namespace hdlab::qwen38 {

// Offsets are relative to the drafter's W allocation. No pointers into the
// host mapping survive in the plan, so it can outlive the sidecar.
struct DSparkMatrix {
    uint64_t offset{};
    fitq10::Sm80Weight plan{};
    bool exact{};
    dspark::Weight bind(const uint8_t* base) const {
        dspark::Weight w{plan};
        if (exact) w.bf16_data = reinterpret_cast<const uint16_t*>(base + offset);
        else w.data = base + offset;
        return w;
    }
};

struct DSparkBf16 {
    uint64_t offset{};
    uint32_t rows{}, cols{};
    const uint16_t* bind(const uint8_t* base) const {
        return reinterpret_cast<const uint16_t*>(base + offset);
    }
};

struct DSparkLayerWeights {
    DSparkMatrix q, k, v, out, gate, up, down;
    DSparkBf16 input_norm, post_norm, q_norm, k_norm;
};

struct DSparkFC : DSparkMatrix {
    dspark::FastOptions options{};
    uint64_t ids_offset{};
    dspark::BoundFC bind(const uint8_t* base) const {
        dspark::BoundFC fc{DSparkMatrix::bind(base),options};
        if (ids_offset) fc.fast.ids = reinterpret_cast<const uint32_t*>(base+ids_offset);
        return fc;
    }
};

struct DSparkWeights {
    static constexpr bool borrow_embed_tokens = true, borrow_lm_head = true;
    static constexpr auto target_layer_ids = default_taps;
    DSparkFC fc;
    std::array<DSparkLayerWeights, 5> layers;
    DSparkBf16 hidden_norm, norm, markov_w1, markov_w2, confidence_weight, confidence_bias;
    uint64_t bytes{};
};

namespace dspark_detail {
inline void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("DSpark: " + what);
}

inline void validate_meta(std::string_view meta) {
    using fitq10::detail::Json;
    const auto root = fitq10::detail::Parser(meta).header();
    // Geometry may be split between model and drafter config objects.
    // Require one unambiguous value per field, including nested fields.
    auto field = [&](std::string_view key) -> const Json& {
        const Json* value = nullptr;
        auto visit = [&](auto& self, const Json& obj) -> void {
            for (const auto& [name, child] : obj.object) {
                if (name == key) {
                    if (value) check(value->raw == child.raw, "ambiguous " + name);
                    else value = &child;
                } else if (name != "tensor_sha256" && !child.object.empty()) {
                    self(self, child);
                }
            }
        };
        visit(visit, root);
        check(value, "missing " + std::string(key));
        return *value;
    };
    auto integer = [&](const std::string& key, unsigned expected) {
        check(field(key).number<unsigned>() == expected, key);
    };
    integer("hidden_size", 2560);
    integer("intermediate_size", 9728);
    integer("num_hidden_layers", 5);
    integer("num_attention_heads", 32);
    integer("num_key_value_heads", 8);
    integer("head_dim", 128);
    integer("vocab_size", 248320);
    integer("block_size", 7);
    integer("mask_token_id", 248070);
    integer("markov_rank", 256);
    check(field("confidence_head_with_markov").raw == "true", "confidence_head_with_markov");
    check(field("rms_norm_eps").number<double>() == 1e-6, "rms_norm_eps");
    check(field("rope_theta").number<double>() == 10000000, "rope_theta");
    const auto& ids = field("target_layer_ids").items;
    check(ids.size() == DSparkWeights::target_layer_ids.size(), "target_layer_ids");
    for (size_t i = 0; i < ids.size(); ++i)
        check(ids[i].number<unsigned>() == DSparkWeights::target_layer_ids[i], "target_layer_ids");
}

struct Record {
    std::string name;
    uint64_t offset;
};

inline DSparkWeights plan(const fitq10::Container& file, fitq10::RepackOptions options,
                          std::vector<Record>& records) {
    validate_meta(file.meta);
    size_t sign_count = 0;
    DSparkWeights w;
    auto take = [&](const std::string& name, QuantFormatId format,
                    std::vector<uint64_t> shape) -> const fitq10::Tensor& {
        const auto it = file.tensors.find(name);
        check(it != file.tensors.end(), "missing " + name);
        const auto& t = it->second;
        check(t.format == format && t.shape == shape, "wrong format or shape for " + name);
        return t;
    };
    auto reserve = [&](const std::string& name, uint64_t bytes) {
        const auto offset = w.bytes;
        records.push_back({name, offset});
        check(checked_add(offset, bytes, w.bytes) && align_up(w.bytes, 16, w.bytes), "W overflow");
        return offset;
    };
    auto exact = [&](const std::string& name, unsigned cols, unsigned rows = 0) {
        std::vector<uint64_t> shape;
        if (rows) shape.push_back(rows);
        shape.push_back(cols);
        const auto& t = take(name, QuantFormatId::Exact, std::move(shape));
        check(t.dtype == "BF16", "expected BF16 for " + name);
        const auto& part = t.parts.at("data");
        if (!file.is_streamed() && !fitq10::valid_finite_exact(part.bytes, Dtype::Bf16))
            throw std::runtime_error("nonfinite BF16 in " + name);
        return DSparkBf16{reserve(name, part.byte_size()), rows ? rows : 1, cols};
    };
    auto matrix = [&](const std::string& stem, unsigned rows, unsigned cols, unsigned rot = 512) {
        using fitq10::Code;
        const auto name = stem + ".weight";
        const auto it = file.tensors.find(name);
        check(it != file.tensors.end(), "missing " + name);
        const auto& t = it->second;
        if (t.format == QuantFormatId::Exact) {
            DSparkMatrix m{exact(name, cols, rows).offset, {}, true};
            m.plan.layout.rows = rows;
            m.plan.layout.columns = cols;
            return m;
        }
        const bool packed = t.format == QuantFormatId::FitqPacked &&
            (t.code == Code::t4 || t.code == Code::t5 || t.code == Code::t6) && t.input_rotation == rot;
        check((packed || t.format == QuantFormatId::Plain8) && t.output_rotation == 1 &&
              t.input_rotation >= 1 && t.shape == std::vector<uint64_t>{rows, cols},
              "wrong format, shape or rotation for " + name);
        if (t.input_rotation > 1) {
            const auto signs = "DRAFT.in." + stem;
            check(t.sign_in == signs && take(signs, QuantFormatId::Signs, {cols}).block == t.input_rotation,
                  "wrong signs for " + name);
            ++sign_count;
        }
        const auto p = file.sm80_plan(name, options);
        return DSparkMatrix{reserve(name, p.bytes()), p};
    };
    static_cast<DSparkMatrix&>(w.fc) = matrix("fc", 2560, 12800);
    w.hidden_norm = exact("hidden_norm.weight", 2560);
    // The five layers exceed L2. Put their twice-used K/V projections
    // together for Fast so one access window covers ingest and proposal.
    if (options.mode == fitq10::Mode::Fast) {
        for (size_t i = 0; i < w.layers.size(); ++i) {
            const auto a = "layers." + std::to_string(i) + ".self_attn.";
            w.layers[i].k = matrix(a + "k_proj", 1024, 2560);
            w.layers[i].v = matrix(a + "v_proj", 1024, 2560);
        }
    }
    for (size_t i = 0; i < w.layers.size(); ++i) {
        auto& l = w.layers[i];
        const auto prefix = "layers." + std::to_string(i) + ".";
        const auto a = prefix + "self_attn.", m = prefix + "mlp.";
        l.input_norm = exact(prefix + "input_layernorm.weight", 2560);
        l.post_norm = exact(prefix + "post_attention_layernorm.weight", 2560);
        l.q_norm = exact(a + "q_norm.weight", 128);
        l.k_norm = exact(a + "k_norm.weight", 128);
        l.q = matrix(a + "q_proj", 4096, 2560);
        if (options.mode != fitq10::Mode::Fast) {
            l.k = matrix(a + "k_proj", 1024, 2560);
            l.v = matrix(a + "v_proj", 1024, 2560);
        }
        l.out = matrix(a + "o_proj", 2560, 4096, 4096);
        l.gate = matrix(m + "gate_proj", 9728, 2560);
        l.up = matrix(m + "up_proj", 9728, 2560);
        l.down = matrix(m + "down_proj", 2560, 9728);
    }
    w.norm = exact("norm.weight", 2560);
    w.markov_w1 = exact("markov_head.markov_w1.weight", 256, 248320);
    w.markov_w2 = exact("markov_head.markov_w2.weight", 256, 248320);
    w.confidence_weight = exact("confidence_head.proj.weight", 2816, 1);
    w.confidence_bias = exact("confidence_head.proj.bias", 1);
    check(file.tensors.size() == 62 + sign_count, "unexpected tensor count");
    check(align_up(w.bytes, 256, w.bytes), "W extent overflow");
    return w;
}
} // namespace dspark_detail

class DSparkSidecar {
    fitq10::Container file_;
    fitq10::RepackOptions options_;
    std::vector<dspark_detail::Record> records_;
    DSparkWeights weights_;
    std::vector<uint32_t> ids_;

    DSparkSidecar(fitq10::Container file, fitq10::RepackOptions options)
        : file_(std::move(file)), options_(options),
          weights_(dspark_detail::plan(file_, options_, records_)) {
        if (options.mode != fitq10::Mode::Fast) return;
        auto& fc = weights_.fc;
        ids_ = dspark::load_draft_vocab(fc.options);
        if (ids_.empty()) return;
        fc.options.words = unsigned(ids_.size());
        fc.ids_offset = weights_.bytes;
        weights_.bytes += ids_.size()*sizeof(uint32_t);
    }

public:
    static std::string resolve_expected_digest(const std::string& path) {
        std::ifstream pin(path + ".weights_sha256");
        if (pin) {
            std::string digest, extra;
            dspark_detail::check((pin >> digest) && digest.size() == 64 && !(pin >> extra) && pin.eof(),
                                 "missing or invalid .weights_sha256");
            return digest;
        }
        std::ifstream f(path, std::ios::binary);
        dspark_detail::check(bool(f), "cannot open DSpark FITQ " + path);
        f.seekg(0, std::ios::end);
        const uint64_t fsize = static_cast<uint64_t>(f.tellg());
        dspark_detail::check(fsize >= 16, "short FITQ header");
        uint64_t n = 0;
        f.seekg(8);
        f.read(reinterpret_cast<char*>(&n), 8);
        dspark_detail::check(bool(f) && n <= fsize - 16, "short FITQ header");
        constexpr std::string_view marker = "\"weights_sha256\":\"";
        std::string buf;
        while (n) {
            const size_t prev = buf.size(), take = std::min<uint64_t>(65536, n);
            buf.resize(prev + take);
            dspark_detail::check(bool(f.read(buf.data() + prev, take)), "truncated FITQ header");
            auto pos = buf.find(marker);
            if (pos != buf.npos && buf.size() - pos >= marker.size() + 64)
                return buf.substr(pos + marker.size(), 64);
            if (buf.size() > 128) buf.erase(0, buf.size() - 128);
            n -= take;
        }
        dspark_detail::check(false, "missing FITQ weights_sha256");
        return {};
    }

    static DSparkSidecar open(const std::string& path, fitq10::RepackOptions options = {}) {
        return open_pinned(path, resolve_expected_digest(path), options);
    }

    static DSparkSidecar open_pinned(const std::string& path, std::string_view digest,
                                     fitq10::RepackOptions options = {},
                                     fitq10::VerifyMode verify = fitq10::VerifyMode::Immediate) {
        return DSparkSidecar(fitq10::Container::open(path, {digest, {}, verify}), options);
    }

    const DSparkWeights& weights() const { return weights_; }
    const std::string& weights_sha256() const { return file_.weights_sha256; }
    size_t tensor_count() const { return file_.tensors.size(); }
    bool is_streamed() const noexcept { return file_.is_streamed(); }
    fitq10::Container& container() noexcept { return file_; }
    const fitq10::Container& container() const noexcept { return file_; }
    const std::vector<dspark_detail::Record>& records() const noexcept { return records_; }
    const std::vector<uint32_t>& vocab_ids() const noexcept { return ids_; }
    const fitq10::RepackOptions& options() const noexcept { return options_; }

    // Consume each span synchronously. Offsets include the matrix's W base.
    // On failure discard the partially staged allocation.
    void stage(std::span<uint8_t> strip, const fitq10::StripWriter& write) {
        dspark_detail::check(bool(write), "missing staging callback");
        if (file_.is_streamed()) {
            std::map<std::string_view, const dspark_detail::Record*> by_name;
            for (const auto& rec : records_) by_name.emplace(rec.name, &rec);
            auto session = file_.prepare_stream([&](std::string_view name, const fitq10::Tensor& t) {
                fitq10::Container::StreamPlan sp{};
                auto it = by_name.find(name);
                if (it == by_name.end()) return sp;
                sp.user = const_cast<dspark_detail::Record*>(it->second);
                if (t.format != QuantFormatId::Exact) {
                    sp.action = fitq10::Container::StreamAction::RepackSm80;
                    sp.repack_options = options_;
                } else {
                    sp.action = fitq10::Container::StreamAction::StreamRaw;
                    sp.check_exact_finite = true;
                }
                return sp;
            });
            fitq10::Container::StreamScratch scratch;
            scratch.strip.resize(std::max(strip.size(), fitq10::min_strip_bytes));
            file_.run_stream_worker(*session, scratch,
                [&](void* user, uint64_t rel, fitq10::Bytes data) {
                    const auto* rec = static_cast<const dspark_detail::Record*>(user);
                    return write(rec->offset + rel, data);
                }, nullptr);
            file_.finalize_stream();
        } else {
            for (const auto& [name, offset] : records_) {
                const auto& t = file_.tensors.at(name);
                if (t.format != QuantFormatId::Exact) {
                    file_.repack_sm80(name, strip, [&](uint64_t relative, fitq10::Bytes data) {
                        return write(offset + relative, data);
                    }, options_);
                } else {
                    auto data = t.parts.at("data").bytes;
                    for (uint64_t pos = 0; pos < data.size(); ) {
                        const auto n = std::min(options_.init_peak_bytes, data.size() - pos);
                        dspark_detail::check(write(offset + pos, data.subspan(pos, n)), "BF16 copy failed");
                        pos += n;
                    }
                }
            }
        }
        if (!ids_.empty())
            dspark_detail::check(write(weights_.fc.ids_offset,
                {reinterpret_cast<const uint8_t*>(ids_.data()),ids_.size()*sizeof(uint32_t)}),
                "vocabulary copy failed");
    }
};

} // namespace hdlab::qwen38
