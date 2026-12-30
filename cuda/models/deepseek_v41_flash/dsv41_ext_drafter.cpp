#include "dsv41_yarn.hpp"
// SPDX-License-Identifier: Apache-2.0
#include "dsv41_ext_drafter.hpp"
#include "quant/fitq20/fitq20_json.hpp"
#include "quant/safetensors/safetensors.hpp"
#if HDLAB_HAS_CUDA
#include "dsv41_weights.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace hdlab::dsv41 {
namespace {
using namespace std;
using fitq20::detail::Json;
void require(bool ok, const string &key) {
    if (!ok) throw runtime_error("invalid external drafter " + key);
}
uint64_t align256(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

ExtDrafterConfig read_config(const string &dir) {
    string data;
    require(safetensors::detail::read_file_bytes(dir + "/config.json", data), "config.json");
    auto root = fitq20::detail::RelaxedJsonParser(data).parse_header();
    auto check_keys = [](const Json &obj, initializer_list<string_view> keys) {
        require(obj.is_object(), "config object");
        for (const auto &[key, value] : obj.object)
            if (find(keys.begin(), keys.end(), key) == keys.end())
                throw runtime_error("unsupported external drafter config key: " + key);
    };
    check_keys(root, {"num_layers", "num_hidden_layers", "drafter_type", "hidden_size",
                      "draft_hidden_size", "intermediate_size", "num_attention_heads",
                      "num_key_value_heads", "vocab_size", "markov_rank", "max_block_k",
                      "has_confidence_head", "shares_target_lm_head", "rms_norm_eps",
                      "target_layer_ids", "target_hidden_layer_ids", "target_hidden_tap_layer_ids",
                      "tap_layers", "dflash_config", "target_num_hidden_layers"});
    if (auto *nested = root.find("dflash_config")) check_keys(*nested, {"target_layer_ids"});
    auto number = [&](const char *key, unsigned fallback = 0) {
        auto *j = root.find(key);
        auto n = j ? j->as_u64() : fallback;
        require(n <= UINT32_MAX, key);
        return unsigned(n);
    };
    auto flag = [&](const char *key, bool fallback) {
        auto *j = root.find(key);
        require(!j || j->is_bool(), key);
        return j ? j->boolean : fallback;
    };
    ExtDrafterConfig c;
    c.num_layers = number("num_layers", number("num_hidden_layers"));
    const bool eagle = c.num_layers == 1;
    c.kind = eagle ? DrafterKind::Eagle3 : DrafterKind::DFlash2;
    require((eagle || (c.num_layers >= 3 && c.num_layers <= 8)) &&
            number("num_hidden_layers", c.num_layers) == c.num_layers, "num_layers");
    if (auto *type = root.find("drafter_type")) {
        string s = type->str;
        erase_if(s, [](char x) { return x == '-' || x == '_'; });
        for (char &x : s) if (x >= 'A' && x <= 'Z') x += 'a' - 'A';
        c.sparse_mla = s == "dfly2";
        require((c.sparse_mla && c.num_layers == 3) || s == (eagle ? "eagle3" : "dflash2"), "drafter_type/num_layers");
    }
    c.hidden_size = number("hidden_size");
    c.draft_hidden_size = number("draft_hidden_size", c.hidden_size);
    c.intermediate_size = number("intermediate_size", c.draft_hidden_size);
    c.num_attention_heads = number("num_attention_heads", 1);
    require(number("num_key_value_heads", c.num_attention_heads) == c.num_attention_heads,
            "num_key_value_heads must equal num_attention_heads");
    c.vocab_size = number("vocab_size");
    c.markov_rank = number("markov_rank");
    c.max_block_k = number("max_block_k", eagle ? 3 : 15);
    c.has_confidence_head = flag("has_confidence_head", false);
    c.shares_target_lm_head = flag("shares_target_lm_head", eagle || c.sparse_mla);
    if (auto *eps = root.find("rms_norm_eps")) c.rms_norm_eps = eps->as_double();
    require(isfinite(c.rms_norm_eps) && c.rms_norm_eps > 0, "rms_norm_eps");
    require(c.hidden_size && c.draft_hidden_size && c.intermediate_size && c.vocab_size &&
            c.vocab_size <= INT32_MAX && c.num_attention_heads &&
            c.draft_hidden_size % c.num_attention_heads == 0, "dimensions");
    require(c.max_block_k && c.max_block_k <= 63, "max_block_k");
    require(!eagle || (c.shares_target_lm_head && !c.markov_rank), "EAGLE-3 head");
    const Json *ids = root.find("target_layer_ids");
    if (!ids) ids = root.find("target_hidden_layer_ids");
    if (!ids) ids = root.find("target_hidden_tap_layer_ids");
    if (!ids) ids = root.find("tap_layers");
    if (!ids && root.find("dflash_config")) ids = root.at("dflash_config").find("target_layer_ids");
    auto add = [&](const Json &item) {
        uint64_t id = item.as_u64();
        require(id <= UINT32_MAX &&
                find(c.target_layer_ids.begin(), c.target_layer_ids.end(), id) == c.target_layer_ids.end(),
                "target_layer_ids");
        c.target_layer_ids.push_back(id);
    };
    if (!ids && c.sparse_mla) c.target_layer_ids = {28,32,36};
    else if (!ids) c.target_layer_ids = {37, 38, 39};
    else if (ids->is_object()) {
        check_keys(*ids, {"low", "mid", "high"});
        for (auto key : {"low", "mid", "high"}) add(ids->at(key));
    } else {
        require(ids->is_array(), "target_layer_ids");
        for (auto &id : ids->items) add(id);
    }
    require(!c.target_layer_ids.empty() && (!eagle || c.target_layer_ids.size() == 3) &&
            c.target_layer_ids.size() <= UINT32_MAX / c.hidden_size &&
            *max_element(c.target_layer_ids.begin(), c.target_layer_ids.end()) <
                number("target_num_hidden_layers", UINT32_MAX), "tap dimensions");
    if (c.sparse_mla)
        require(c.draft_hidden_size / c.num_attention_heads == 512 &&
                c.target_layer_ids == vector<unsigned>{28,32,36}, "DFly2 MLA geometry");
    return c;
}

void check_target(const ExtDrafterConfig &c, const ExtTargetHead &head) {
    auto &w = head.weight;
    if (!c.shares_target_lm_head) {
        require(!w.bf16 && !w.fq.data, "unexpected shared head");
        return;
    }
    require(w.rows && w.cols == c.hidden_size && w.rows <= c.vocab_size &&
            head.offset <= c.vocab_size - w.rows &&
            ((w.bf16 && !w.fq.data) || (!w.bf16 && w.fq.valid() && w.rows == w.fq.rows &&
              w.cols == w.fq.cols && w.fq.a8_block_size && w.cols % w.fq.a8_block_size == 0)),
            "shared target head");
    // Each Markov step consumes the previous global winner before any TP merge.
    require(!c.markov_rank || w.rows == c.vocab_size, "Markov decoding requires a full-vocabulary head");
}
} // namespace

struct ExtDrafterCheckpoint::Impl {
    ExtDrafterConfig config;
    fitq20::Container fit;
    safetensors::Checkpoint safe;
    bool packed{};
    uint64_t bytes{};

    // Plan and stage by the same traversal. The target head is never copied.
    ExtDrafterRank visit(uint64_t &used, uint8_t *arena = nullptr, Copy copy = nullptr) const {
        const auto &c = config;
        ExtDrafterRank rank;
        rank.config = c;
        map<string, const uint32_t *> signs;
        set<string> consumed;
        auto place = [&](const void *src, uint64_t size) -> const void * {
            require(size && size <= UINT64_MAX - 255 - used, "weight size");
            auto offset = used;
            used += align256(size);
            if (!arena) return src;
            require(used <= bytes, "arena");
            copy(arena + offset, src, size);
            return arena + offset;
        };
        auto get = [&](string name, unsigned rows, unsigned cols, bool vector_weight = false,
                       bool exact = false) -> ExtMatrix {
            name += ".weight";
            auto exists = [&](const string &key) {
                return packed ? fit.find_tensor(key) != nullptr : safe.find(key) != nullptr;
            };
            if (!exists(name) && name == "lm_head.weight" && exists("head.weight")) name = "head.weight";
            if (!exists(name) && name == "fc.weight" && exists("input_proj.weight")) name = "input_proj.weight";
            if (!exists(name)) name = "model." + name;
            consumed.insert(name);
            auto check_shape = [&](const auto &shape) {
                require((shape.size() == 2 && uint64_t(shape[0]) == rows && uint64_t(shape[1]) == cols) ||
                        (vector_weight && shape.size() == 1 && uint64_t(shape[0]) == cols), name);
            };
            auto bf = [&](const void *data, uint64_t size) -> ExtMatrix {
                require(uint64_t(rows) * cols <= UINT64_MAX / 2 && size == 2ull * rows * cols, name);
                return {static_cast<const uint16_t *>(place(data, size)), rows, cols};
            };
            if (!packed) {
                auto *t = safe.find(name);
                require(t && t->dtype == safetensors::Dtype::BF16, name);
                check_shape(t->shape);
                return bf(t->data, t->nbytes);
            }
            auto &t = fit.tensor(name);
            check_shape(t.shape);
            if (t.kind == fitq20::Kind::Exact) {
                require(t.dtype == "BF16", name);
                return bf(t.part("data").ptr, t.part("data").nbytes);
            }
            require(!vector_weight && !exact && (t.kind == fitq20::Kind::Packed ||
                    t.kind == fitq20::Kind::Plain8) && t.rot_in <= 8192 && t.rot_out <= 8192, name);
            auto part = [&](const char *key) {
                auto &p = t.part(key);
                return place(p.ptr, p.nbytes);
            };
            fitq20::Fitq20Weight w{};
            w.rows = rows;
            w.cols = cols;
            w.data = part(t.kind == fitq20::Kind::Packed ? "streams" : "u8");
            w.s_row = static_cast<const float *>(part("s_row"));
            w.code = t.code;
            w.unit = t.unit;
            w.rot_in = t.rot_in;
            w.rot_out = t.rot_out;
            w.a8_block_size = fitq20::resolve_a8_block_size(cols, fit.a8_block_size);
            require(w.valid() && w.a8_block_size >= 16 && w.a8_block_size <= 131072 &&
                    (w.a8_block_size == cols || w.a8_block_size <= 8192), name);
            if (t.rot_out > 1) w.out_signs = static_cast<const uint32_t *>(part("out_signs"));
            if (t.rot_in > 1) {
                consumed.insert(t.sign_in);
                auto &ptr = signs[t.sign_in];
                if (!ptr) ptr = static_cast<const uint32_t *>(place(fit.sign_words(t.sign_in),
                                                                    4ull * ((cols + 31ull) / 32)));
                w.sign_in = ptr;
            }
            return ExtMatrix::quantized(w);
        };
        const auto d = c.draft_hidden_size, f = c.intermediate_size;
        rank.fc = get("fc", d, c.tap_width());
        for (unsigned i = 0; i < c.num_layers; ++i) {
            auto p = "layers." + to_string(i) + ".";
            auto &l = rank.layers.emplace_back();
            l.input_norm = get(p + "input_layernorm", 1, d, true);
            l.q = get(p + "self_attn.q_proj", d, d);
            l.k = get(p + "self_attn.k_proj", d, d);
            l.v = get(p + "self_attn.v_proj", d, d);
            l.o = get(p + "self_attn.o_proj", d, d);
            l.post_norm = get(p + "post_attention_layernorm", 1, d, true);
            l.gate = get(p + "mlp.gate_proj", f, d);
            l.up = get(p + "mlp.up_proj", f, d);
            l.down = get(p + "mlp.down_proj", d, f);
        }
        rank.norm = get("norm", 1, d, true);
        if (c.has_confidence_head) rank.confidence = get("confidence_head", 1, d, true);
        if (c.shares_target_lm_head) {
            if (d != c.hidden_size) rank.output_proj = get("output_proj", c.hidden_size, d);
        } else rank.head.weight = get("lm_head", c.vocab_size, d);
        if (c.markov_rank) {
            rank.markov_embed = get("markov_head.embed", c.vocab_size, c.markov_rank, false, true);
            rank.markov_head = get("markov_head.head", c.vocab_size, c.markov_rank);
        }
        auto check_consumed = [&](const auto &tensors) {
            for (const auto &[name, tensor] : tensors)
                if (!consumed.contains(name))
                    throw runtime_error("unexpected external drafter tensor: " + name);
        };
        if (packed) check_consumed(fit.tensors);
        else check_consumed(safe.tensors());
        return rank;
    }
};

ExtDrafterCheckpoint ExtDrafterCheckpoint::open(const string &dir) {
    auto impl = make_shared<Impl>();
    impl->config = read_config(dir);
    impl->packed = filesystem::exists(dir + "/fitq_manifest.json");
    if (impl->packed) impl->fit = fitq20::Container::open(dir, {.verify_threads = 2});
    else {
        string error;
        if (!impl->safe.open_dir(dir, {}, &error)) throw runtime_error("external drafter: " + error);
    }
    impl->visit(impl->bytes);
    return ExtDrafterCheckpoint(impl);
}

const ExtDrafterConfig &ExtDrafterCheckpoint::config() const { return impl_->config; }
uint64_t ExtDrafterCheckpoint::plan_vram_bytes() const { return impl_->bytes; }

uint64_t ExtDrafterCheckpoint::plan_vram_bytes(unsigned batch, unsigned k, ExtTargetHead target) const {
    const auto workspace = host_rank(target).workspace_bytes(batch, k);
    require(workspace <= UINT64_MAX - impl_->bytes, "rank footprint");
    return impl_->bytes + workspace;
}

#if HDLAB_HAS_CUDA
ExtTargetHead ExtTargetHead::bind(const Weights &target, Vocab shard, unsigned hidden) {
    require(shard.offset >= 0 && shard.rows > 0 && hidden, "target dimensions");
    if (auto *head = target.target_lm_head()) {
        require(head->valid() && head->cols == hidden, "local head");
        return {ExtMatrix::quantized(*head), 0};
    }
    ExtMatrix w = target.fq_head ? ExtMatrix::quantized(*target.fq_head) :
                  ExtMatrix{reinterpret_cast<const uint16_t *>(target.head), unsigned(shard.rows), hidden};
    require((w.bf16 || w.fq.valid()) && w.rows == unsigned(shard.rows) && w.cols == hidden, "target weights");
    return {w, unsigned(shard.offset)};
}
#endif

uint64_t ExtDrafterCheckpoint::planned_workspace(unsigned batch, unsigned k, unsigned rows, unsigned a8) const {
    uint64_t used = 0;
    auto r = impl_->visit(used);
    if (r.config.shares_target_lm_head) {
        require(rows && rows <= r.config.vocab_size && (!r.config.markov_rank || rows == r.config.vocab_size),
                "shared head shard");
        r.head.weight.rows = rows;
        r.head.weight.cols = r.config.hidden_size;
    }
    auto bytes = r.workspace_bytes(batch, k);
    if (r.config.shares_target_lm_head && a8) {
        auto current = ext_detail::Scratch(r, batch, k).linear.bytes;
        auto needed = fitq20::rht_workspace_bytes(batch * k, r.config.hidden_size, a8);
        bytes += std::max<uint64_t>(current, needed) - current;
    }
    return bytes;
}

ExtDrafterRank ExtDrafterCheckpoint::host_rank(ExtTargetHead target) const {
    check_target(config(), target);
    uint64_t used = 0;
    auto rank = impl_->visit(used);
    rank.host_mapping_ = impl_;
    if (config().shares_target_lm_head) rank.head = target;
    return rank;
}

ExtDrafterRank ExtDrafterCheckpoint::stage_rank(void *arena, uint64_t bytes, Copy copy, ExtTargetHead target) const {
    check_target(config(), target);
    require(arena && !(uintptr_t(arena) % 256) && bytes >= plan_vram_bytes() && copy, "weight arena");
    uint64_t used = 0;
    auto rank = impl_->visit(used, static_cast<uint8_t *>(arena), copy);
    require(used == plan_vram_bytes(), "staging plan");
    if (config().shares_target_lm_head) rank.head = target;
    return rank;
}

string decode_byte_level_bpe(string_view piece) {
    string bytes;
    bytes.reserve(piece.size());
    for (size_t i = 0; i < piece.size(); ++i) {
        unsigned cp = static_cast<unsigned char>(piece[i]);
        // All remapped characters are in U+0100..U+0143. Preserve literal
        // UTF-8 outside the alphabet (some vocabularies include added tokens).
        if (cp >= 0xc2 && cp <= 0xc5 && i + 1 < piece.size() && (piece[i + 1] & 0xc0) == 0x80) {
            unsigned c = ((cp & 31) << 6) | (piece[i + 1] & 63);
            if ((c >= 161 && c <= 172) || (c >= 174 && c <= 323)) {
                cp = c < 256 ? c : c <= 288 ? c - 256 : c <= 322 ? c - 289 + 127 : 173;
                ++i;
            }
        }
        bytes.push_back(static_cast<char>(cp));
    }
    return bytes;
}

DomainDrafterSwitcher::DomainDrafterSwitcher(shared_ptr<const ExtDrafterRank> general,
                                           shared_ptr<const ExtDrafterRank> korean,
                                           size_t window, float enter, float leave, size_t min_warmup_samples)
    : general_(std::move(general)), korean_(std::move(korean)), history_(window),
      warmup_remaining_(min_warmup_samples), enter_(enter), leave_(leave) {
    require(window && leave >= 0 && leave < enter && enter <= 1, "domain thresholds");
    for (auto *rank : {general_.get(), korean_.get()})
        require(!rank || rank->config.kind == DrafterKind::DFlash2, "domain rank");
}

void DomainDrafterSwitcher::push(unsigned cp) {
    // Skip ASCII spacing. Punctuation and code count towards the denominator.
    if (cp <= 32) return;
    bool ko = (cp >= 0xac00 && cp <= 0xd7a3) || (cp >= 0x1100 && cp <= 0x11ff) ||
              (cp >= 0x3130 && cp <= 0x318f) || (cp >= 0xa960 && cp <= 0xa97f) ||
              (cp >= 0xd7b0 && cp <= 0xd7ff) || (cp >= 0xffa0 && cp <= 0xffdc);
    hangul_ -= history_[next_];
    history_[next_] = ko;
    hangul_ += ko;
    next_ = (next_ + 1) % history_.size();
    used_ = min(used_ + 1, history_.size());
    if (warmup_remaining_ && --warmup_remaining_) return;
    ko_ = ko_ ? hangul_ && ko_ratio() >= leave_ : ko_ratio() >= enter_;
}

const ExtDrafterRank *DomainDrafterSwitcher::update(string_view bytes) {
    for (unsigned char b : bytes) {
        if (pending_ && (b & 0xc0) == 0x80) {
            codepoint_ = (codepoint_ << 6) | (b & 63);
            if (!--pending_ && codepoint_ >= minimum_ && codepoint_ <= 0x10ffff &&
                !(codepoint_ >= 0xd800 && codepoint_ <= 0xdfff)) push(codepoint_);
            continue;
        }
        pending_ = 0;
        if (b < 128) push(b);
        else if (b >= 0xc2 && b <= 0xf4) {
            pending_ = b < 0xe0 ? 1 : b < 0xf0 ? 2 : 3;
            minimum_ = pending_ == 1 ? 128 : pending_ == 2 ? 2048 : 65536;
            codepoint_ = b & (63 >> pending_);
        }
    }
    return current();
}

const ExtDrafterRank *DomainDrafterSwitcher::current() const {
    return (!general_ || (ko_ && korean_)) ? korean_.get() : general_.get();
}

DraftProposal external_distribution(span<const ExtDraftStep> steps, unsigned stride, unsigned vocab) {
    DraftProposal q{};
    if (!stride || steps.empty()) return q;
    // Each rank already sorted its head. Merge at most sixteen winners
    // across the ranks, preserving the smaller-token tie break.
    const size_t ranks = (steps.size() - 1) / stride + 1;
    unsigned cursor[4]{};
    if (ranks > std::size(cursor)) throw invalid_argument("invalid drafter shard count");
    double peak = 0, mass = 0;
    while (q.count < 16) {
        size_t winner = ranks;
        float best = -INFINITY;
        int token = -1;
        for (size_t r = 0; r < ranks; ++r) {
            unsigned j = cursor[r];
            if (j == 16) continue;
            const auto &step = steps[r * stride];
            const auto value = step.logits[j];
            int id = step.tokens[j];
            if (unsigned(id) < vocab && isfinite(value) && (value > best || (value == best && id < token))) {
                winner = r;
                best = value;
                token = id;
            }
        }
        if (winner == ranks) break;
        ++cursor[winner];
        if (!q.count) peak = best;
        double weight = exp(double(best) - peak);
        if (!weight) break;
        q.ids[q.count] = token;
        q.probs[q.count++] = weight;
        mass += weight;
    }
    for (unsigned i = 0; i < q.count; ++i) q.probs[i] /= mass;
    q.chosen_id = q.count ? q.ids[0] : -1;
    q.chosen_prob = q.probs[0];
    return q;
}

DrafterRoute DualDrafterRouter::route(unsigned c, bool priority, bool dp, bool flash, bool eagle, bool native) {
    if (!c) return {DrafterKind::NoLearn, 0};
    const bool batch = c > 1 && !priority;
    if (batch && eagle) return {DrafterKind::Eagle3, c >= 16 ? 2u : 3u};
    // Bidirectional attention uses the same trained block size at every concurrency.
    if (flash) return {DrafterKind::DFlash2, 15};
    if (eagle) return {DrafterKind::Eagle3, 3};
    if (!(batch && dp) && native) return {DrafterKind::NativeDSpark, 1};
    return {DrafterKind::NoLearn, 0};
}

DrafterRoute DualDrafterRouter::route(unsigned c, bool priority, bool dp, const DomainDrafterSwitcher &domains,
                                     const ExtDrafterRank *eagle, bool native) {
    require(!eagle || eagle->config.kind == DrafterKind::Eagle3, "batch rank");
    auto r = route(c, priority, dp, domains.current() != nullptr, eagle != nullptr, native);
    if (r.kind == DrafterKind::DFlash2) r.rank = domains.current();
    if (r.kind == DrafterKind::Eagle3) r.rank = eagle;
    if (r.rank) r.k = r.kind == DrafterKind::DFlash2 ? r.rank->config.max_block_k
                                                    : min(r.k, r.rank->config.max_block_k);
    return r;
}

namespace ext_detail {
bool valid_input(const ExtDrafterRank &r, const ExtDraftInput &in, const ExtMlaContext *context) {
    if (!in.seeds && (r.config.kind == DrafterKind::Eagle3 || (in.broadcast_taps && in.k > 1)))
        return false;
    return (!r.config.sparse_mla || context) && in.taps && in.batch && in.k && in.k <= r.config.max_block_k && in.k <= 63 &&
           in.batch <= 65535 / in.k && (!r.config.markov_rank || in.anchors) &&
           in.confidence_cutoff >= 0 && in.confidence_cutoff <= 1 &&
           r.layers.size() == r.config.num_layers && r.head.weight.rows;
}

Scratch::Scratch(const ExtDrafterRank &r, unsigned batch, unsigned k, Workspace ws) {
    const auto &c = r.config;
    require(batch && k && k <= c.max_block_k && k <= 63 && batch <= 65535 / k, "block size");
    const uint64_t m = batch * k, d = c.draft_hidden_size, f = c.intermediate_size;
    auto take = [&](uint64_t n) -> void * {
        auto off = bytes;
        bytes += align256(n);
        if (!ws.data) return nullptr;
        require(bytes <= ws.bytes, "workspace");
        return static_cast<uint8_t *>(ws.data) + off;
    };
    auto bf = [&](uint64_t n) { return static_cast<uint16_t *>(take(2 * n)); };
    features = bf(m * c.tap_width()); // reused for the optional output projection
    hidden = bf(m * d);
    norm = bf(m * d);
    q = bf(m * d);
    key = bf(m * d);
    v = bf(m * d);
    gate = bf(m * f);
    up = bf(m * f);
    logits = static_cast<float *>(take(4 * m * r.head.weight.rows));
    if (c.has_confidence_head) confidence = static_cast<float *>(take(4 * m));
    if (c.markov_rank) {
        predecessor = bf(uint64_t(batch) * c.markov_rank);
        bias = static_cast<float *>(take(4ull * batch * c.vocab_size));
    }
    tiles = min(256u, (r.head.weight.rows + 2047u) / 2048u);
    partials = static_cast<ExtDraftStep *>(take(sizeof(ExtDraftStep) * tiles * (c.markov_rank ? batch : m)));
    uint64_t peak = 0;
    auto account = [&](const ExtMatrix &w, unsigned rows, bool output_f32 = false) {
        if (!w.fq.data) return;
        auto n = fitq20::rht_workspace_bytes(rows, w.cols, w.fq.a8_block_size);
        if (!output_f32 && w.fq.rot_out > 128) n += align256(4ull * rows * w.rows);
        peak = max(peak, n);
    };
    account(r.fc, m);
    for (auto &l : r.layers)
        for (auto *w : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down}) account(*w, m);
    account(r.output_proj, m);
    account(r.head.weight, m, true);
    account(r.markov_head, batch, true);
    linear = {take(peak), peak, ws.stream};
}
} // namespace ext_detail

uint64_t ExtDrafterRank::workspace_bytes(unsigned batch, unsigned k) const {
    return ext_detail::Scratch(*this, batch, k).bytes;
}

namespace {
using Row = vector<float>;
float round_bf(float v) { return quant::from_bf16(quant::to_bf16(v)); }
float bf_at(const uint16_t *p, size_t i) {
    return quant::from_bf16(quant::load16(reinterpret_cast<const uint8_t *>(p) + 2 * i));
}

// Decode a single matrix at a time. Keep weights in the rotated basis so
// activation A8 rounding occurs in the same basis as in linear_prequant.
Row project(const ExtMatrix &w, const Row &x, bool logits = false) {
    const auto n = w.rows, d = w.cols;
    require(d && x.size() % d == 0, "projection shape");
    const unsigned rows = x.size() / d;
    Row out(size_t(rows) * n);
    if (w.bf16) {
        for (unsigned i = 0; i < rows; ++i)
            for (unsigned j = 0; j < n; ++j) {
                float acc = 0;
                for (unsigned a = 0; a < d; ++a)
                    acc += x[size_t(i) * d + a] * bf_at(w.bf16, size_t(j) * d + a);
                out[size_t(i) * n + j] = logits ? acc : round_bf(acc);
            }
        return out;
    }
    auto &q = w.fq;
    require(q.valid() && q.layout == 0 && q.a8_block_size, "reference FITQ layout");
    Row weights(size_t(n) * d);
    if (q.code == fitq20::Code::plain8) {
        fitq20::dequant_and_unrotate_plain8(static_cast<const uint8_t *>(q.data), n, d, q.s_row,
                                            1, nullptr, 1, nullptr, weights.data(), nullptr);
    } else {
        vector<uint8_t> codes(weights.size());
        require(fitq20::decode_packed_u8(q.code, static_cast<const uint32_t *>(q.data), n, d, codes.data()),
                "packed stream");
        fitq20::dequant_and_unrotate_packed(q.code, codes.data(), n, d, q.unit, q.s_row,
                                            1, nullptr, 1, nullptr, weights.data(), nullptr);
    }
    auto sign = [](const uint32_t *bits, unsigned i) {
        return bits && ((bits[i / 32] >> (i % 32)) & 1) ? -1.f : 1.f;
    };
    const auto b = q.a8_block_size;
    vector<double> rotated(d), result(n);
    vector<int8_t> a8(d);
    Row input(d), scales(d / b);
    for (unsigned i = 0; i < rows; ++i) {
        for (unsigned a = 0; a < d; ++a) rotated[a] = sign(q.sign_in, a) * x[size_t(i) * d + a];
        fitq20::fwht_f64(rotated.data(), 1, d, q.rot_in);
        copy(rotated.begin(), rotated.end(), input.begin());
        fitq20::quantize_a8_host(input.data(), 1, d, b, a8.data(), scales.data(), nullptr);
        for (unsigned a = 0; a < d; ++a) input[a] = a8[a] * scales[a / b];
        for (unsigned j = 0; j < n; ++j)
            result[j] = inner_product(input.begin(), input.end(), weights.data() + size_t(j) * d, 0.f);
        fitq20::fwht_f64(result.data(), 1, n, q.rot_out);
        for (unsigned j = 0; j < n; ++j) {
            float value = result[j] * sign(q.out_signs, j);
            out[size_t(i) * n + j] = logits ? value : round_bf(value);
        }
    }
    return out;
}

Row rms(const Row &x, const ExtMatrix &scale, float eps) {
    Row y(x.size());
    for (size_t i = 0; i < x.size(); i += scale.cols) {
        float sum = 0;
        for (unsigned j = 0; j < scale.cols; ++j) sum += x[i + j] * x[i + j];
        float inv = 1.f / sqrtf(sum / scale.cols + eps);
        for (unsigned j = 0; j < scale.cols; ++j)
            y[i + j] = round_bf(x[i + j] * inv * bf_at(scale.bf16, j));
    }
    return y;
}

} // namespace

Row ext_detail::attention_ref(const ExtDrafterConfig &c, const ExtDraftInput &in, unsigned plane,
              Row q, Row keys, const Row &v, const ExtMlaContext *context) {
    const unsigned k = in.k, d = c.draft_hidden_size, width = d / c.num_attention_heads;
    const unsigned extra = c.sparse_mla ? 512 : 0;
    Row out(q.size()), scores(k + extra);
    if (extra) {
        auto freq = yarn_frequencies();
        for (size_t i = 0; i < q.size(); i += width) {
            size_t row = i / d;
            const auto &ctx = context[row/k];
            require(ctx.pages && ctx.top && ctx.page_size && ctx.capacity, "missing target context");
            for (auto a : {q.data()+i, keys.data()+i}) {
                float inv = 1.f / sqrtf(inner_product(a,a+width,a,0.f)/width+c.rms_norm_eps);
                for (unsigned j = 0; j < width; j += 2) {
                    float x = a[j]*inv, y = a[j+1]*inv, co = 1, sn = 0;
                    if (j >= 448) yarn_pair(freq.f[1][(j-448)/2],ctx.start+row%k,co,sn);
                    a[j] = round_bf(x*co-y*sn);
                    a[j+1] = round_bf(x*sn+y*co);
                }
            }
        }
    }
    for (size_t row = 0; row < q.size() / d; ++row) {
        const size_t base = row - row % k;
        const unsigned count = c.kind == DrafterKind::Eagle3 ? row % k + 1 : k;
        for (unsigned h = 0; h < d; h += width) {
            auto *query = q.data() + row * d + h;
            for (unsigned t = 0; t < count; ++t)
                scores[t] = inner_product(query, query + width, keys.data() + (base + t) * d + h, 0.f) /
                            sqrtf(float(width));
            for (unsigned t = 0; t < extra; ++t) {
                auto &ctx = context[row/k];
                int id = ctx.selected(plane,t);
                float dot = 0;
                if (id >= 0) for (unsigned j = 0; j < width; ++j) dot += query[j]*ctx.value(id,j);
                scores[count+t] = id < 0 ? -INFINITY : dot/sqrtf(float(width));
            }
            float peak = *max_element(scores.begin(), scores.begin()+count+extra), sum = 0;
            for (unsigned t = 0; t < count+extra; ++t) sum += (scores[t] = expf(scores[t] - peak));
            for (unsigned j = 0; j < width; ++j) {
                float acc = 0;
                for (unsigned t = 0; t < count; ++t) acc += scores[t] * v[(base+t)*d+h+j];
                for (unsigned t = 0; t < extra; ++t) {
                    auto &ctx = context[row/k];
                    int id = ctx.selected(plane,t);
                    if (id >= 0) acc += scores[count+t]*ctx.value(id,j);
                }
                out[row * d + h + j] = round_bf(acc / sum);
            }
        }
    }
    return out;
}

ExtHostProposals propose_host_ref(const ExtDrafterRank &r, const ExtDraftInput &in, const ExtMlaContext *context) {
    require(ext_detail::valid_input(r, in, context), "input");
    const auto &c = r.config;
    const auto m = in.batch * in.k, h = c.hidden_size, v = r.head.weight.rows;
    Row features(size_t(m) * c.tap_width());
    for (unsigned i = 0; i < m; ++i)
        for (size_t t = 0; t < c.target_layer_ids.size(); ++t) {
            auto src = in.broadcast_taps ? t * in.batch + i / in.k : t * m + i;
            for (unsigned j = 0; j < h; ++j)
                features[size_t(i) * c.tap_width() + t * h + j] = bf_at(in.taps, src * h + j);
        }
    Row x = project(r.fc, features);
    auto add = [&](const Row &y) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = round_bf(x[i] + y[i]);
    };
    if (in.seeds)
        for (size_t i = 0; i < x.size(); ++i) x[i] = round_bf(x[i] + bf_at(in.seeds, i));
    for (auto &l : r.layers) {
        Row y = rms(x, l.input_norm, c.rms_norm_eps);
        add(project(l.o, ext_detail::attention_ref(c, in, unsigned(&l - r.layers.data()), project(l.q, y), project(l.k, y), project(l.v, y), context)));
        y = rms(x, l.post_norm, c.rms_norm_eps);
        Row gate = project(l.gate, y), up = project(l.up, y);
        const bool fused = l.down.fq.data && l.down.fq.a8_block_size == 128;
        for (size_t i = 0; i < gate.size(); ++i) {
            float value = gate[i] / (1.f + expf(-gate[i])) * up[i];
            gate[i] = fused ? value : round_bf(value);
        }
        add(project(l.down, gate));
    }
    x = rms(x, r.norm, c.rms_norm_eps);
    Row conf;
    if (c.has_confidence_head) conf = project(r.confidence, x, true);
    if (r.output_proj.rows) x = project(r.output_proj, x);
    auto logits = project(r.head.weight, x, true);
    ExtHostProposals out;
    out.steps.resize(m);
    out.lengths.assign(in.batch, in.k);
    vector<unsigned> ids(v);
    iota(ids.begin(), ids.end(), 0);
    for (unsigned b = 0; b < in.batch; ++b) {
        int prev = c.markov_rank ? in.anchors[b] : 0;
        for (unsigned t = 0; t < in.k; ++t) {
            const unsigned i = b * in.k + t;
            auto &step = out.steps[i];
            step.confidence = conf.empty() ? 1.f : 1.f / (1.f + expf(-conf[i]));
            if (!(step.confidence >= in.confidence_cutoff)) out.lengths[b] = min(out.lengths[b], t);
            auto *scores = logits.data() + size_t(i) * v;
            if (c.markov_rank && unsigned(prev) < c.vocab_size) {
                Row embed(c.markov_rank);
                for (unsigned j = 0; j < c.markov_rank; ++j)
                    embed[j] = bf_at(r.markov_embed.bf16, size_t(prev) * c.markov_rank + j);
                auto bias = project(r.markov_head, embed, true);
                for (unsigned j = 0; j < v; ++j) scores[j] += bias[r.head.offset + j];
            }
            for (unsigned j = 0; j < v; ++j) if (isnan(scores[j])) scores[j] = -INFINITY;
            partial_sort(ids.begin(), ids.begin() + min(v, 16u), ids.end(), [&](unsigned a, unsigned b) {
                return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
            });
            for (unsigned j = 0; j < 16; ++j) {
                step.tokens[j] = j < v ? int(r.head.offset + ids[j]) : -1;
                step.logits[j] = j < v ? scores[ids[j]] : -INFINITY;
            }
            prev = step.tokens[0];
        }
    }
    return out;
}
} // namespace hdlab::dsv41
