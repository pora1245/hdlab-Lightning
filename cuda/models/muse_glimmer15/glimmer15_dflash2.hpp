#pragma once

#include "models/muse_glimmer15/glimmer15_config.hpp"
#include "quant/linear_backend.hpp"
#include "quant/fitq10/plain8_rows.hpp"
#include "quant/safetensors/safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

namespace hdlab::glimmer15 {

// stage_rows8 stores the signed rows followed by one FP32 scale per token.
struct SelectorRows8 {
    const int8_t* values{};
    const float* scales{};

    HDLAB_HD float at(uint32_t token, uint32_t rank, uint32_t col) const {
        return float(values[size_t(token) * rank + col]) * scales[token];
    }
};

struct DFlash2Config;

// Keep the same verified header and SM80 layout from capacity planning through upload.
struct DFlash2Fitq {
    using Container = fitq10::Container;
    struct Slot {
        const fitq10::Tensor* tensor{};
        uint64_t offset{}, bytes{}, written{};
        fitq10::Sm80Weight matrix{};
        bool codebook{};
    };
    Container file;
    fitq10::RepackOptions options;
    std::map<std::string, Slot, std::less<>> slots;
    uint64_t bytes{};
    uint64_t host_bytes{};
    bool host_codebooks{};
    bool needs_f32_out{};

    static bool env_host_codebooks(bool host_embed) {
        if (const char* v = std::getenv("HDLAB_DFLASH2_HOST_CODEBOOK"))
            return std::string(v) != "0";
        return host_embed;
    }

    DFlash2Fitq(const std::string& path, fitq10::Mode mode, bool host_embed = false)
        : options{mode}, host_codebooks{env_host_codebooks(host_embed)} {
        fitq10::ReadOptions ro{};
        ro.verify = fitq10::VerifyMode::Streamed;
        ro.allow_unpinned = true;
        file = Container::open(path, ro);
    }

    void plan(const DFlash2Config& cfg);

    template<class Write, class WriteHost>
    void upload(Write write, WriteHost write_host) {
        for (auto& entry : slots) entry.second.written = 0;
        auto session = file.prepare_stream([&](std::string_view name, const fitq10::Tensor& t) {
            Container::StreamPlan sp{};
            auto it = slots.find(name);
            if (it == slots.end()) return sp; // signs are part of the repacked matrix
            sp.user = &it->second;
            sp.repack_options = options;
            sp.check_exact_finite = t.format == QuantFormatId::Exact;
            sp.action = sp.check_exact_finite || it->second.codebook
                ? Container::StreamAction::StreamRaw : Container::StreamAction::RepackSm80;
            return sp;
        });
#ifdef __CUDACC__
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess)
            throw std::runtime_error("FITQ drafter load failed: cudaGetDevice error");
#endif
        std::mutex copy_mu, err_mu;
        std::atomic<bool> failed{false};
        std::exception_ptr worker_err;
        unsigned num_workers = std::clamp(std::thread::hardware_concurrency(), 2u, 4u);
        if (const char* env_t = std::getenv("HDLAB_LOAD_THREADS")) {
            const long parsed = std::strtol(env_t, nullptr, 10);
            if (parsed >= 1 && parsed <= 16) num_workers = std::min<unsigned>(4u, static_cast<unsigned>(parsed));
        }
        auto run_one = [&]() {
#ifdef __CUDACC__
            if (cudaSetDevice(dev) != cudaSuccess) {
                failed.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(err_mu);
                if (!worker_err)
                    worker_err = std::make_exception_ptr(
                        std::runtime_error("FITQ drafter load failed: cudaSetDevice error"));
                return;
            }
#endif
            try {
                Container::StreamScratch scratch;
                file.run_stream_worker(*session, scratch, [&](void* user, uint64_t offset, fitq10::Bytes src) {
                    auto& slot = *static_cast<Slot*>(user);
                    auto copy = [&](uint64_t rel, fitq10::Bytes b) {
                        const bool to_host = slot.codebook && host_codebooks;
                        if (rel > slot.bytes || b.size() > slot.bytes - rel)
                            throw std::runtime_error("FITQ drafter upload failed");
                        std::lock_guard<std::mutex> lk(copy_mu);
                        if (!(to_host ? write_host(slot.offset + rel, b) : write(slot.offset + rel, b)))
                            throw std::runtime_error("FITQ drafter upload failed");
                        slot.written += b.size();
                    };
                    if (slot.codebook) fitq10::stage_rows8(*slot.tensor, offset, src, copy);
                    else copy(offset, src);
                    return true;
                }, {}, &failed);
            } catch (...) {
                failed.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(err_mu);
                if (!worker_err) worker_err = std::current_exception();
            }
        };
        if (num_workers <= 1u) {
            run_one();
        } else {
            std::vector<std::jthread> threads;
            threads.reserve(num_workers);
            try {
                for (unsigned i = 0; i < num_workers; ++i) threads.emplace_back(run_one);
            } catch (...) {
                failed.store(true, std::memory_order_release);
                throw;
            }
            threads.clear();
        }
        if (worker_err) std::rethrow_exception(worker_err);
        if (failed.load(std::memory_order_acquire))
            throw std::runtime_error("FITQ drafter worker failed");
        file.finalize_stream(num_workers);
        for (const auto& [name, slot] : slots)
            if (slot.written != slot.bytes) throw std::runtime_error("incomplete FITQ upload " + name);
    }
};

struct DFlash2Config {
    std::shared_ptr<DFlash2Fitq> fitq;
    uint32_t hidden_size{};
    uint32_t intermediate_size{};
    uint32_t num_hidden_layers{};
    uint32_t num_attention_heads{};
    uint32_t num_key_value_heads{};
    uint32_t head_dim{};
    uint32_t vocab_size{};
    uint32_t sliding_window{2048};
    uint32_t block_size{16};
    uint32_t mask_token_id{201818};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    float rms_norm_eps{1e-5f};
    float rope_theta{500000.0f};
    std::vector<uint32_t> target_layer_ids;      // 0-indexed layer ids from config ([1,13,25,37,49])
    std::vector<uint32_t> capture_layer_zero;    // 0-indexed post-layer outputs ([1,13,25,37,49])
    qlinear::QuantKind quant_kind{qlinear::QuantKind::Bf16};
    uint32_t quant_group_size{256};

    uint32_t num_taps() const { return uint32_t(capture_layer_zero.size()); }
    uint32_t num_conv_groups() const { return hidden_size / conv_group_size; }
    uint32_t conv_proj_dim() const { return 2u * conv_kernel_size * num_conv_groups(); }
    uint32_t max_draft_k() const { return block_size > 1u ? (block_size - 1u) : 0u; }

    KvFormat kv_format{KvFormat::RhtInt8Kv};

    uint32_t ring_capacity(uint32_t win_cap) const {
        return kv_capacity<DraftPage>(kv_format, (win_cap ? win_cap : sliding_window) + 16u);
    }

    uint64_t kv_ring_bytes_per_slot(uint32_t cap_tokens) const {
        return uint64_t(num_hidden_layers) * 2ull * uint64_t(cap_tokens) *
               uint64_t(num_key_value_heads) * kv_row_bytes(kv_format);
    }

    bool valid_fitq_geometry() const {
        return target_layer_ids == std::vector<uint32_t>{1, 13, 25, 37, 49} &&
               hidden_size == 6656 && intermediate_size > 0 && intermediate_size % 128u == 0 &&
               num_hidden_layers > 0 && num_hidden_layers <= 5 &&
               num_attention_heads == 32 && num_key_value_heads == 8 && head_dim == 128 &&
               vocab_size == 202048 && selector_rank == 256 && selector_top_k == 16 &&
               block_size == 16 && mask_token_id == 201818 && conv_group_size == 16 &&
               conv_kernel_size == 2 && sliding_window == 2048;
    }

    static bool load(const std::string& dir, DFlash2Config& out, std::string* err = nullptr,
                     fitq10::Mode mode = fitq10::Mode::Fast, bool host_embed = false) try {
        out = {};
        std::string txt;
        auto fail = [&](const char* msg) { if (err) *err = msg; return false; };
        using Val = ModelConfig::Val;
        Val root;
        const bool direct = dir.ends_with(".fitq");
        const auto path = direct ? dir : dir + "/drafter.fitq";
        if (direct || std::filesystem::exists(path)) {
            out.fitq = std::make_shared<DFlash2Fitq>(path, mode, host_embed);
            Val meta;
            if (!ModelConfig::parse_config(out.fitq->file.meta, meta)) return fail("invalid FITQ metadata");
            const Val* scope = meta.get("drafter");
            const Val* source = scope ? scope->get("source") : nullptr;
            if (!source) source = meta.get("source");
            const Val* config = source ? source->get("config") : nullptr;
            if (!config || config->kind != Val::Obj) return fail("missing FITQ drafter source.config");
            root = *config;
        } else if (!safetensors::detail::read_file_bytes(dir + "/config.json", txt) ||
            !ModelConfig::parse_config(txt, root)) return fail("invalid drafter config.json");

        auto req_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            const Val* x = obj->get(k);
            if (!x || x->kind != Val::Num || !(x->d >= 0 && x->d <= UINT32_MAX) ||
                x->d != std::floor(x->d)) return false;
            dst = uint32_t(std::llround(x->d));
            return true;
        };
        auto opt_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            if (!req_u32(obj, k, dst) && out.fitq) throw std::runtime_error(std::string("invalid drafter ") + k);
        };
        auto opt_f32 = [&](const Val* obj, const char* k, float& dst) {
            if (const Val* x = obj->get(k); x && x->kind == Val::Num) dst = float(x->d);
        };

        if (!req_u32(&root, "hidden_size", out.hidden_size) ||
            !req_u32(&root, "intermediate_size", out.intermediate_size) ||
            !req_u32(&root, "num_hidden_layers", out.num_hidden_layers) ||
            !req_u32(&root, "num_attention_heads", out.num_attention_heads) ||
            !req_u32(&root, "num_key_value_heads", out.num_key_value_heads) ||
            !req_u32(&root, "vocab_size", out.vocab_size))
            return fail("missing required drafter dimensions");
        if (!out.hidden_size || !out.intermediate_size || !out.num_hidden_layers ||
            !out.num_attention_heads || !out.num_key_value_heads || out.num_attention_heads % out.num_key_value_heads)
            return fail("invalid drafter dimensions");
        if (!req_u32(&root, "head_dim", out.head_dim)) {
            if (out.fitq) return fail("invalid FITQ head_dim");
            out.head_dim = out.hidden_size / out.num_attention_heads;
        }
        opt_u32(&root, "sliding_window", out.sliding_window);
        opt_f32(&root, "rms_norm_eps", out.rms_norm_eps);
        if (const Val* rp = root.get("rope_parameters"); rp && rp->kind == Val::Obj)
            opt_f32(rp, "rope_theta", out.rope_theta);

        const Val* dc = root.get("dflash_config");
        if (!dc || dc->kind != Val::Obj) return fail("missing drafter dflash_config");
        opt_u32(dc, "block_size", out.block_size);
        opt_u32(dc, "mask_token_id", out.mask_token_id);
        opt_u32(dc, "conv_kernel_size", out.conv_kernel_size);
        opt_u32(dc, "conv_group_size", out.conv_group_size);
        opt_u32(dc, "selector_rank", out.selector_rank);
        opt_u32(dc, "selector_top_k", out.selector_top_k);
        const Val* tl = dc->get("target_layer_ids");
        if (!tl || tl->kind != Val::Arr || tl->a.empty()) return fail("missing dflash_config.target_layer_ids");
        for (const auto& item : tl->a) {
            if (item.kind != Val::Num || !(item.d >= 1 && item.d <= UINT32_MAX) ||
                item.d != std::floor(item.d)) return fail("invalid target_layer_ids entry");
            const uint32_t id1 = uint32_t(std::llround(item.d));
            out.target_layer_ids.push_back(id1);
            out.capture_layer_zero.push_back(id1);
        }

        if (out.fitq) {
            if (!out.valid_fitq_geometry())
                return fail("unsupported Glimmer15 FITQ drafter geometry");
            out.quant_kind = qlinear::QuantKind::Fitq10;
            out.fitq->plan(out);
            return true;
        }
        out.quant_kind = qlinear::QuantKind::Bf16;
        if (const Val* qc = root.get("quantization_config"); qc && qc->kind == Val::Obj) {
            const Val* qm = qc->get("quant_method");
            if (qm && qm->kind == Val::Str && qm->s == "fractional_q4") {
                out.quant_kind = qlinear::QuantKind::FractionalQ4;
                opt_u32(qc, "group_size", out.quant_group_size);
            } else {
                return fail("unsupported drafter quantization_config.quant_method");
            }
        }
        // Some packed exports put quantization metadata only in the sidecar.
        if (out.quant_kind == qlinear::QuantKind::Bf16 &&
            safetensors::detail::read_file_bytes(dir + "/packed_quant_config.json", txt)) {
            Val packed;
            if (!ModelConfig::parse_config(txt, packed)) return fail("invalid packed_quant_config.json");
            opt_u32(&packed, "group_size", out.quant_group_size);
            out.quant_kind = qlinear::QuantKind::FractionalQ4;
        }
        if (out.quant_kind == qlinear::QuantKind::FractionalQ4 &&
            (out.quant_group_size != fq4::GROUP_SIZE || out.hidden_size % fq4::GROUP_SIZE ||
             out.intermediate_size % fq4::GROUP_SIZE || (out.num_attention_heads * out.head_dim) % fq4::GROUP_SIZE))
            return fail("invalid drafter fractional_q4 group geometry");
        if (!out.conv_group_size || !out.selector_rank || !out.sliding_window || out.hidden_size % 8u ||
            out.mask_token_id >= out.vocab_size || out.selector_top_k > out.vocab_size ||
            out.conv_kernel_size != 2u || out.block_size < 2u || out.block_size > 16u ||
            out.selector_top_k == 0u || out.selector_top_k > 32u ||
            out.hidden_size % out.conv_group_size != 0u || out.head_dim != 128u)
            return fail("unsupported DFlash-2 geometry");
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
};

inline void DFlash2Fitq::plan(const DFlash2Config& cfg) {
    const auto h = cfg.hidden_size, i = cfg.intermediate_size, dim = cfg.head_dim;
    const auto q = cfg.num_attention_heads * dim, kv = cfg.num_key_value_heads * dim;
    const auto v = cfg.vocab_size, rank = cfg.selector_rank, cp = cfg.conv_proj_dim();
    using F = QuantFormatId;
    std::set<std::string> signs;
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, F format, bool book = false) {
        const auto it = file.tensors.find(name);
        if (it == file.tensors.end() || it->second.shape != shape || it->second.format != format)
            throw std::runtime_error("missing or incompatible drafter tensor " + name);
        const auto& t = it->second;
        auto& slot = slots[name];
        slot.tensor = &t;
        if (format == F::Exact) {
            if (t.dtype != "BF16") throw std::runtime_error("expected BF16 " + name);
            slot.bytes = t.parts.at("data").byte_size();
        } else {
            if (format == F::FitqPacked) {
                // The container validates each sign reference and its block geometry.
                const bool ok_code = t.code == fitq10::Code::t2 || t.code == fitq10::Code::t2p5 ||
                                     t.code == fitq10::Code::t3 || t.code == fitq10::Code::t4;
                if (!ok_code || t.sign_in.empty() || t.output_rotation != 1)
                    throw std::runtime_error("invalid FITQ drafter projection " + name);
                if (t.code == fitq10::Code::t2p5)
                    needs_f32_out = true;
                signs.insert(t.sign_in);
            } else if (t.input_rotation != 1 || t.output_rotation != 1 ||
                       !t.weight || t.weight->data.dtype != Dtype::U8 || t.weight->scales.dtype != Dtype::F16) {
                throw std::runtime_error("expected unrotated U8/F16 " + name);
            }
            slot.codebook = book;
            if (book) slot.bytes = fitq10::row8_size(v, rank);
            else {
                slot.matrix = file.sm80_plan(name, options);
                slot.bytes = slot.matrix.bytes();
            }
        }
        if (book && host_codebooks) {
            slot.offset = (host_bytes + 255) & ~255ull;
            host_bytes = slot.offset + slot.bytes;
        } else {
            slot.offset = (bytes + 255) & ~255ull;
            bytes = slot.offset + slot.bytes;
        }
    };
    add("fc.weight", {h, h * cfg.num_taps()}, F::FitqPacked);
    add("hidden_norm.weight", {h}, F::Exact);
    add("norm.weight", {h}, F::Exact);
    add("candidate_selector.hidden_projection.weight", {rank, h}, F::Plain8);
    add("candidate_selector.predecessor_codebook", {v, rank}, F::Plain8, true);
    add("candidate_selector.successor_codebook", {v, rank}, F::Plain8, true);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto p = "layers." + std::to_string(l) + ".";
        for (const auto* prefix : {"attention_conv.", "mlp_conv."}) {
            add(p + prefix + "base_kernel", {2, 2, h}, F::Exact);
            add(p + prefix + "kernel_projection.weight", {cp, h}, F::Plain8);
        }
        add(p + "input_layernorm.weight", {h}, F::Exact);
        add(p + "post_attention_layernorm.weight", {h}, F::Exact);
        add(p + "self_attn.q_norm.weight", {dim}, F::Exact);
        add(p + "self_attn.k_norm.weight", {dim}, F::Exact);
        add(p + "self_attn.q_proj.weight", {q, h}, F::FitqPacked);
        add(p + "self_attn.k_proj.weight", {kv, h}, F::FitqPacked);
        add(p + "self_attn.v_proj.weight", {kv, h}, F::FitqPacked);
        add(p + "self_attn.o_proj.weight", {h, q}, F::FitqPacked);
        add(p + "mlp.gate_proj.weight", {i, h}, F::FitqPacked);
        add(p + "mlp.up_proj.weight", {i, h}, F::FitqPacked);
        add(p + "mlp.down_proj.weight", {h, i}, F::FitqPacked);
    }
    if (slots.size() + signs.size() != file.tensors.size()) throw std::runtime_error("unexpected drafter tensors");
    bytes = (bytes + 4095) & ~4095ull;
}

} // namespace hdlab::glimmer15
