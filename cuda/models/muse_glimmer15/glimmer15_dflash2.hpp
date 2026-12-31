#pragma once

#include "models/muse_glimmer15/glimmer15_config.hpp"
#include "quant/linear_backend.hpp"
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/plain8_rows.hpp"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_loader.hpp"
#include "quant/fitq20/fitq20_linear.cuh"
#endif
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
#ifdef HDLAB_ENABLE_QUANT_FITQ10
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

#else
struct DFlash2Fitq {
    uint64_t bytes{};
    uint64_t host_bytes{};
    bool host_codebooks{};
    bool needs_f32_out{};
};
#endif


#ifdef HDLAB_ENABLE_QUANT_FITQ20
struct DFlash2Fitq20 {
    struct Slot {
        const fitq20::Tensor* tensor{};
        uint64_t offset{}, bytes{};
        fitq20::StagePlan stage{};
        bool codebook{};
        bool is_matrix{};
        bool is_bf16{};
        bool is_rows8{};
    };
    fitq20::Container file;
    std::map<std::string, Slot, std::less<>> slots;
    std::map<std::string, uint64_t, std::less<>> sign_offs;
    uint64_t bytes{};
    uint64_t host_bytes{};
    bool host_codebooks{};
    bool codebooks_u8{};
    bool needs_f32_out{};
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256;

    static bool env_host_codebooks(bool host_embed) {
        if (const char* v = std::getenv("HDLAB_DFLASH2_HOST_CODEBOOK"))
            return std::string(v) != "0";
        return host_embed;
    }

    static float f16_to_f32_host(uint16_t h) {
        const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                bits = sign;
            } else {
                uint32_t m = mant;
                int e = -14;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
            }
        } else if (exp == 31u) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

    DFlash2Fitq20(const std::string& dir, bool host_embed = false)
        : host_codebooks{env_host_codebooks(host_embed)} {
        fitq20::ReadOptions ro{};
        ro.verify = fitq20::VerifyMode::Lazy;
        ro.verify_threads = 8;
        file = fitq20::Container::open(dir, ro);
    }

    void plan(const DFlash2Config& cfg);

    template<class Write, class WriteHost, class RepackMatrix>
    void upload(Write write, WriteHost write_host, RepackMatrix repack_matrix) {
        // Full cryptographic verification of every shard, padding, and tensor payload at init time.
        file.verify_full(8);

        for (const auto& [sname, off] : sign_offs) {
            const auto& bp = file.tensor(sname).part("bits");
            if (!write(off, bp.bytes()))
                throw std::runtime_error("FITQ20 drafter sign upload failed: " + sname);
        }

        for (const auto& [name, slot] : slots) {
            const auto& t = *slot.tensor;
            const bool to_host = slot.codebook && host_codebooks;
            auto emit = [&](uint64_t rel, fitq20::Bytes b) {
                if (rel > slot.bytes || b.size() > slot.bytes - rel ||
                    !(to_host ? write_host(slot.offset + rel, b) : write(slot.offset + rel, b)))
                    throw std::runtime_error("FITQ20 drafter upload failed: " + name);
            };
            if (slot.codebook && slot.is_rows8) {
                const uint64_t rows = t.shape[0], cols = t.shape[1];
                const uint64_t count = rows * cols;
                const auto& u8p = t.part("u8");
                // Convert u8 -> int8 (q = u - 128) in bounded row chunks, then emit FP32 scales.
                std::vector<uint8_t> i8_buf(std::min<uint64_t>(count, 4ull << 20));
                for (uint64_t done = 0; done < count; done += i8_buf.size()) {
                    const uint64_t n = std::min<uint64_t>(i8_buf.size(), count - done);
                    for (uint64_t j = 0; j < n; ++j) {
                        i8_buf[j] = static_cast<uint8_t>(u8p.ptr[done + j] ^ 0x80u);
                    }
                    emit(done, {i8_buf.data(), static_cast<size_t>(n)});
                }
                const uint64_t scale_off = (count + 3ull) & ~3ull;
                if (t.kind == fitq20::Kind::Plain8) {
                    const auto& sr = t.part("s_row");
                    emit(scale_off, sr.bytes());
                } else {
                    const auto& sc = t.part("scale");
                    const auto* h16 = reinterpret_cast<const uint16_t*>(sc.ptr);
                    std::vector<float> s32(rows);
                    for (uint64_t r = 0; r < rows; ++r) s32[r] = f16_to_f32_host(h16[r]);
                    emit(scale_off, {reinterpret_cast<const uint8_t*>(s32.data()), rows * sizeof(float)});
                }
            } else if (slot.is_bf16) {
                emit(0, t.part("data").bytes());
            } else {
                const auto& dp = (t.kind == fitq20::Kind::Packed) ? t.part("streams") : t.part("u8");
                const auto& sr = t.part("s_row");
                if (!repack_matrix(name, t, slot, dp.bytes())) {
                    emit(slot.stage.data_off, dp.bytes());
                }
                emit(slot.stage.s_row_off, sr.bytes());
                if (t.rot_out > 1u) {
                    emit(slot.stage.out_signs_off, t.part("out_signs").bytes());
                }
            }
        }
    }

    template<class Write, class WriteHost>
    void upload(Write write, WriteHost write_host) {
        upload(write, write_host,
               [](const std::string&, const fitq20::Tensor&, const Slot&, fitq20::Bytes) { return false; });
    }
};
#else
struct DFlash2Fitq20 {
    uint64_t bytes{};
    uint64_t host_bytes{};
    bool host_codebooks{};
    bool codebooks_u8{};
    bool needs_f32_out{};
    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256;
};
#endif

struct DFlash2Config {
    std::shared_ptr<DFlash2Fitq> fitq;
    std::shared_ptr<DFlash2Fitq20> fitq20;

    bool is_fitq() const { return bool(fitq) || bool(fitq20); }
    bool fitq_needs_f32_out() const {
        return (fitq && fitq->needs_f32_out) || (fitq20 && fitq20->needs_f32_out);
    }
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
#ifdef HDLAB_ENABLE_QUANT_FITQ10
                     fitq10::Mode mode = fitq10::Mode::Fast,
#else
                     int mode = 0,
#endif
                     bool host_embed = false) try {
        out = {};
        std::string txt;
        auto fail = [&](const char* msg) { if (err) *err = msg; return false; };
        using Val = ModelConfig::Val;
        Val root;
        bool loaded_cfg = false;
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        {
            std::error_code ec;
            std::filesystem::path raw_p(dir);
            const bool is_man = raw_p.filename() == "fitq_manifest.json";
            std::filesystem::path v2_path = is_man ? raw_p.parent_path() : raw_p;
            if (v2_path.empty()) v2_path = ".";
            const std::filesystem::path man_path = is_man ? raw_p : (v2_path / "fitq_manifest.json");
            if (std::filesystem::exists(man_path, ec) && !ec) {
                out.fitq20 = std::make_shared<DFlash2Fitq20>(v2_path.string(), host_embed);
                Val meta;
                if (!ModelConfig::parse_config(out.fitq20->file.meta_json, meta) || meta.kind != Val::Obj)
                    return fail("invalid FITQ20 drafter metadata");
                const Val* scope = meta.get("drafter");
                if (scope && scope->kind != Val::Obj)
                    return fail("invalid FITQ20 drafter metadata scope");
                if (scope) {
                    const Val* tgt = scope->get("target");
                    if (tgt && tgt->kind != Val::Obj)
                        return fail("invalid FITQ20 drafter.target metadata");
                    if (tgt) {
                        auto parse_opt_str = [&](const char* key, std::string& dst) -> bool {
                            const Val* f = tgt->get(key);
                            if (!f || f->kind == Val::Null) return true;
                            if (f->kind != Val::Str || f->s.empty()) return false;
                            dst = f->s;
                            return true;
                        };
                        if (!parse_opt_str("model_type", out.fitq20->target_model_type) ||
                            !parse_opt_str("config_sha256", out.fitq20->target_config_sha256) ||
                            !parse_opt_str("weights_sha256", out.fitq20->target_weights_sha256))
                            return fail("invalid FITQ20 drafter.target identity field");
                    }
                }
                const Val* source = scope ? scope->get("source") : nullptr;
                if (!source) source = meta.get("source");
                const Val* config = (source && source->kind == Val::Obj) ? source->get("config") : nullptr;
                if (config && config->kind == Val::Obj) {
                    root = *config;
                    loaded_cfg = true;
                } else if (safetensors::detail::read_file_bytes((v2_path / "config.json").string(), txt) &&
                           ModelConfig::parse_config(txt, root)) {
                    loaded_cfg = true;
                } else {
                    return fail("missing FITQ20 drafter source.config or config.json");
                }
            }
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (!loaded_cfg) {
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
                loaded_cfg = true;
            }
        }
#else
        (void)mode;
#ifndef HDLAB_ENABLE_QUANT_FITQ20
        (void)host_embed;
#endif
#endif
        if (!loaded_cfg && (!safetensors::detail::read_file_bytes(dir + "/config.json", txt) ||
                            !ModelConfig::parse_config(txt, root)))
            return fail("invalid drafter config.json");

        auto req_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            const Val* x = obj->get(k);
            if (!x || x->kind != Val::Num || !(x->d >= 0 && x->d <= UINT32_MAX) ||
                x->d != std::floor(x->d)) return false;
            dst = uint32_t(std::llround(x->d));
            return true;
        };
        auto opt_u32 = [&](const Val* obj, const char* k, uint32_t& dst) {
            const Val* x = obj->get(k);
            if (!x || x->kind == Val::Null) {
                if (out.is_fitq()) throw std::runtime_error(std::string("missing drafter ") + k);
                return;
            }
            if (!req_u32(obj, k, dst)) throw std::runtime_error(std::string("invalid drafter ") + k);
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
            if (out.is_fitq()) return fail("invalid FITQ head_dim");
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

#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (out.fitq) {
            if (!out.valid_fitq_geometry())
                return fail("unsupported Glimmer15 FITQ drafter geometry");
            out.quant_kind = qlinear::QuantKind::Fitq10;
            out.fitq->plan(out);
            return true;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (out.fitq20) {
            if (!out.conv_group_size || !out.selector_rank || !out.sliding_window ||
                (out.hidden_size % 16u) != 0u || (out.intermediate_size % 16u) != 0u ||
                out.mask_token_id >= out.vocab_size || out.selector_top_k > out.vocab_size ||
                out.conv_kernel_size != 2u || out.block_size < 2u || out.block_size > 16u ||
                out.selector_top_k == 0u || out.selector_top_k > 32u ||
                (out.hidden_size % out.conv_group_size) != 0u || out.head_dim != 128u)
                return fail("unsupported Glimmer15 FITQ20 drafter geometry");
            out.quant_kind = qlinear::QuantKind::Fitq20;
            out.fitq20->plan(out);
            return true;
        }
#endif
        out.quant_kind = qlinear::QuantKind::Bf16;
        if (const Val* qc = root.get("quantization_config"); qc && qc->kind == Val::Obj) {
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            const Val* qm = qc->get("quant_method");
            if (qm && qm->kind == Val::Str && qm->s == "fractional_q4") {
                out.quant_kind = qlinear::QuantKind::FractionalQ4;
                opt_u32(qc, "group_size", out.quant_group_size);
            } else {
                return fail("unsupported drafter quantization_config.quant_method");
            }
#else
            return fail("unsupported drafter quantization_config.quant_method");
#endif
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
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
#endif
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

#ifdef HDLAB_ENABLE_QUANT_FITQ10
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

#endif

#ifdef HDLAB_ENABLE_QUANT_FITQ20
inline void DFlash2Fitq20::plan(const DFlash2Config& cfg) {
    const auto h = cfg.hidden_size, i = cfg.intermediate_size, dim = cfg.head_dim;
    const auto q = cfg.num_attention_heads * dim, kv = cfg.num_key_value_heads * dim;
    const auto v = cfg.vocab_size, rank = cfg.selector_rank, cp = cfg.conv_proj_dim();
    bytes = 0;
    host_bytes = 0;
    slots.clear();
    sign_offs.clear();
    codebooks_u8 = false;
    needs_f32_out = false;

    auto reserve_sign = [&](const std::string& sname) {
        if (sname.empty() || sign_offs.count(sname)) return;
        const auto& st = file.tensor(sname);
        if (st.kind != fitq20::Kind::Signs)
            throw std::runtime_error("FITQ20 drafter sign_in is not Signs: " + sname);
        bytes = (bytes + 255ull) & ~255ull;
        sign_offs.emplace(sname, bytes);
        bytes += st.part("bits").nbytes;
    };

    auto add_exact = [&](const std::string& name, std::vector<uint64_t> shape) {
        const auto* tp = file.find_tensor(name);
        if (!tp || tp->shape != shape || tp->kind != fitq20::Kind::Exact || tp->dtype != "BF16")
            throw std::runtime_error("missing or invalid FITQ20 drafter BF16 tensor " + name);
        auto& sl = slots[name];
        sl.tensor = tp;
        sl.is_bf16 = true;
        sl.bytes = tp->part("data").nbytes;
        sl.offset = (bytes + 255ull) & ~255ull;
        bytes = sl.offset + sl.bytes;
    };

    auto add_mat = [&](const std::string& name, uint64_t n, uint64_t k) {
        const auto* tp = file.find_tensor(name);
        if (!tp || tp->shape != std::vector<uint64_t>{n, k})
            throw std::runtime_error("missing or incompatible FITQ20 drafter matrix " + name);
        auto& sl = slots[name];
        sl.tensor = tp;
        sl.is_matrix = true;
        if (tp->kind == fitq20::Kind::Exact && tp->dtype == "BF16") {
            sl.is_bf16 = true;
            sl.bytes = tp->part("data").nbytes;
        } else if (tp->kind == fitq20::Kind::Packed || tp->kind == fitq20::Kind::Plain8) {
            if (tp->rot_in > 8192u || tp->rot_out > 8192u)
                throw std::runtime_error("FITQ20 drafter rot > 8192 unsupported: " + name);
            if (tp->rot_in > 1u) {
                const uint32_t b_a8 = fitq20::resolve_a8_block_size(static_cast<uint32_t>(k), file.a8_block_size);
                const bool whole = (b_a8 == k);
                if (b_a8 < 16u || (k % b_a8) != 0u || (!whole && (((b_a8 & (b_a8 - 1u)) != 0u) || b_a8 > 8192u)))
                    throw std::runtime_error("FITQ20 drafter unsupported a8_block_size: " + name);
                reserve_sign(tp->sign_in);
            }
            if (tp->rot_out > 128u) needs_f32_out = true;
            sl.stage = fitq20::plan_weight_stage(*tp);
            sl.bytes = sl.stage.total_bytes;
        } else {
            throw std::runtime_error("unsupported FITQ20 drafter matrix kind: " + name);
        }
        sl.offset = (bytes + 255ull) & ~255ull;
        bytes = sl.offset + sl.bytes;
    };

    int cb_mode = -1; // 0 = BF16, 1 = Rows8
    auto add_book = [&](const std::string& name) {
        const auto* tp = file.find_tensor(name);
        if (!tp || tp->shape != std::vector<uint64_t>{v, rank})
            throw std::runtime_error("missing or incompatible FITQ20 drafter codebook " + name);
        auto& sl = slots[name];
        sl.tensor = tp;
        sl.codebook = true;
        if (tp->kind == fitq20::Kind::Exact && tp->dtype == "BF16") {
            if (cb_mode == 1) throw std::runtime_error("mixed FITQ20 codebook dtypes");
            cb_mode = 0;
            sl.is_bf16 = true;
            sl.bytes = tp->part("data").nbytes;
        } else if ((tp->kind == fitq20::Kind::Plain8 && tp->rot_in == 1u && tp->rot_out == 1u) ||
                   tp->kind == fitq20::Kind::Int8Row) {
            if (cb_mode == 0) throw std::runtime_error("mixed FITQ20 codebook dtypes");
            cb_mode = 1;
            sl.is_rows8 = true;
            const uint64_t scale_off = (uint64_t(v) * rank + 3ull) & ~3ull;
            sl.bytes = scale_off + uint64_t(v) * sizeof(float);
        } else {
            throw std::runtime_error("unsupported FITQ20 drafter codebook kind: " + name);
        }
        if (host_codebooks) {
            sl.offset = (host_bytes + 255ull) & ~255ull;
            host_bytes = sl.offset + sl.bytes;
        } else {
            sl.offset = (bytes + 255ull) & ~255ull;
            bytes = sl.offset + sl.bytes;
        }
    };

    add_mat("fc.weight", h, h * cfg.num_taps());
    add_exact("hidden_norm.weight", {h});
    add_exact("norm.weight", {h});
    add_mat("candidate_selector.hidden_projection.weight", rank, h);
    add_book("candidate_selector.predecessor_codebook");
    add_book("candidate_selector.successor_codebook");
    codebooks_u8 = (cb_mode == 1);

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto p = "layers." + std::to_string(l) + ".";
        for (const auto* prefix : {"attention_conv.", "mlp_conv."}) {
            add_exact(p + prefix + "base_kernel", {2, 2, h});
            add_mat(p + prefix + "kernel_projection.weight", cp, h);
        }
        add_exact(p + "input_layernorm.weight", {h});
        add_exact(p + "post_attention_layernorm.weight", {h});
        add_exact(p + "self_attn.q_norm.weight", {dim});
        add_exact(p + "self_attn.k_norm.weight", {dim});
        add_mat(p + "self_attn.q_proj.weight", q, h);
        add_mat(p + "self_attn.k_proj.weight", kv, h);
        add_mat(p + "self_attn.v_proj.weight", kv, h);
        add_mat(p + "self_attn.o_proj.weight", h, q);
        add_mat(p + "mlp.gate_proj.weight", i, h);
        add_mat(p + "mlp.up_proj.weight", i, h);
        add_mat(p + "mlp.down_proj.weight", h, i);
    }

    size_t expected = slots.size() + sign_offs.size();
    if (file.find_tensor("hot_vocab")) ++expected;
    if (expected != file.tensors.size())
        throw std::runtime_error("unexpected FITQ20 drafter tensors");
    bytes = (bytes + 4095ull) & ~4095ull;
}
#endif

} // namespace hdlab::glimmer15
