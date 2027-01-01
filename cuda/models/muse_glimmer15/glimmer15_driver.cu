#include <bit>
#include "core/platform_os.hpp"
#ifdef _WIN32
#include <malloc.h>
#endif
#include "abi/platform_handle.hpp"
#include "core/static_arena.hpp"
#include "models/muse_glimmer15/glimmer15_driver.hpp"
#if HDLAB_ENABLE_DRAFTER
#include "models/muse_glimmer15/glimmer15_dflash2.cuh"
#else
#include "models/muse_glimmer15/glimmer15_kernels.cuh"
#include "quant/linear_backend.hpp"
#include "core/sampling_ops.hpp"
#include "glimmer15_pinned.cuh"
#endif
#include "core/sampling_parallel.hpp"
#include "quant/safetensors/safetensors.hpp"
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_loader.hpp"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_loader.hpp"
#endif
#ifdef HDLAB_ENABLE_VISION
#include "models/muse_glimmer15/glimmer15_vision.cuh"
#endif
#include <atomic>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sstream>
#include <type_traits>
#include <vector>

namespace hdlab::glimmer15 {

namespace {
constexpr uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) & ~(a - 1); }

constexpr uint64_t features = (8ull << 1) | abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE | abi::HDLAB_FEATURE_VRAM_STATE_RAM;

struct alignas(256) GlimmerVramStateHeader {
    uint64_t magic, version, layout_id, anchor_pos, bundle_id, bundle_generation, cache_salt, namespace_epoch;
    uint64_t active_swa, active_draft, swa_bytes, draft_bytes, packed, state_count, kv_pages_digest;
    uint64_t reserved[16], header_checksum;
};
static_assert(sizeof(GlimmerVramStateHeader) == 256);

struct alignas(256) GlimmerBundleHeader {
    uint64_t magic, version, layout_id, anchor_pos, page_count;
    uint64_t s_slot_bytes, draft_slot_bytes, page_bytes;
    uint64_t bundle_id, bundle_generation, cache_salt, namespace_epoch;
    uint64_t state_checksum, pages_checksum, active_swa_tokens, active_draft_tokens, reserved[15], header_checksum;
};
static_assert(sizeof(GlimmerBundleHeader) == 256);

uint64_t checksum(const uint8_t* data, uint64_t size) {
    constexpr uint64_t m = 1099511628211ull;
    uint64_t h[4] = {14695981039346656037ull, 0x9e3779b97f4a7c15ull,
                     0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull};
    uint64_t i = 0;
    for (; i + 32 <= size; i += 32) {
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            std::memcpy(&w, data + i + 8 * k, 8);
            h[k] = (h[k] ^ w) * m;
            h[k] ^= h[k] >> 32;
        }
    }
    uint64_t r = size;
    for (uint64_t v : h) {
        r = (r ^ v) * m;
        r ^= r >> 32;
    }
    for (; i < size; ++i) r = (r ^ data[i]) * m;
    return r;
}

struct PenaltyPair { uint32_t id, count; };

__global__ void scatter_counts(uint32_t* counts, const PenaltyPair* pairs, uint32_t size) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) counts[pairs[i].id] = pairs[i].count;
}

constexpr uint32_t decode_rows = 16u;

// Cover the SMs without exceeding the reserved partial buffer.
constexpr uint32_t attention_splits(unsigned sms, uint32_t heads, uint32_t rows, uint32_t cap = 4u) {
    const uint64_t blocks = uint64_t(heads) * rows;
    if (!blocks || !sms) return 0;
    return std::min(cap, 1u + unsigned((sms - 1u) / blocks));
}

bool available_memory(int device, size_t& available, size_t& total) {
    if (cudaMemGetInfo(&available, &total) != cudaSuccess) return false;
#ifdef _WIN32
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
    uint64_t budget{}, used{};
    if (!prop.tccDriver && platform::query_dxgi_local_vram(
            reinterpret_cast<const uint8_t*>(prop.luid), budget, used))
        available = std::min<uint64_t>(available, budget > used ? budget - used : 0);
#else
    (void)device;
#endif
    return true;
}

constexpr uint32_t sampler_top = 20;

uint64_t sampler_row_bytes(uint32_t rows) {
    // Match sampling_parallel.cuh, including padding to double alignment.
    constexpr uint64_t part_bytes = 24 + 256 * 24;  // header + Bin histogram
    constexpr uint64_t work_bytes = 8 + 1024 * 16;  // used + Item array
    return align_up(sampling_parts(rows) * part_bytes + work_bytes, sizeof(Candidate));
}

bool has_penalties(const SamplerC& a) {
    return (a.repetition_penalty && a.repetition_penalty != 1.f) || a.presence_penalty || a.frequency_penalty;
}

SamplingParams sampling_params(const SamplerC& a, uint64_t offset) {
    return {a.temperature, a.top_p, a.min_p, a.repetition_penalty ? a.repetition_penalty : 1.f,
            a.presence_penalty, a.frequency_penalty, a.top_k, a.logprobs_k,
            bool(a.logprobs_requested), a.rng_seed, offset};
}

struct ComputeScratch {
    uint64_t o_hid, o_nrm, o_q, o_k, o_v, o_gate, o_aout, o_pout;
    uint64_t o_mg, o_mu, o_ma, o_lgt, o_tid, o_pos;
    uint64_t o_sid, o_verify, o_go, o_gv, o_lr, bytes;

    uint64_t o_s_in, o_s_buf, o_s_out, o_s_stat, o_s_top, o_s_mask, o_s_scratch;
    uint64_t scratch_bytes{};

    // On the target stream both F and the activation prefix of C die at
    // the logit boundary. Penalty staging uses the larger span. Put the
    // sampler in the smaller one without touching logits or draft taps.
    uint64_t sampler_reuse(uint64_t f) const {
        return std::min(f,o_lgt) >= scratch_bytes ? bytes-align_up(o_s_scratch,4096) : 0;
    }

    ComputeScratch(const ModelConfig& cfg, uint32_t max_chunk_rows, uint32_t max_logit_rows,
                   uint32_t max_slots, bool verify) {
        const bool is_fitq = cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
                             cfg.quant_kind == qlinear::QuantKind::Fitq20;
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t Q = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t V = cfg.vocab_size;
        uint64_t co = 0;
        auto reserve_c = [&](uint64_t bytes) -> uint64_t {
            uint64_t off = align_up(co, 256);
            co = off + bytes;
            return off;
        };
        o_hid  = reserve_c(uint64_t(max_chunk_rows) * H * 2);
        o_nrm  = reserve_c(uint64_t(max_chunk_rows) * H * 2);
        o_q    = reserve_c(uint64_t(max_chunk_rows) * Q * 2);
        o_k    = reserve_c(uint64_t(max_chunk_rows) * KV * 2);
        o_v    = reserve_c(uint64_t(max_chunk_rows) * KV * 2);
        o_gate = reserve_c(uint64_t(max_chunk_rows) * Q * 2);
        o_aout = is_fitq ? 0 : reserve_c(uint64_t(max_chunk_rows) * Q * 2);
        // In FITQ the embedding is consumed before the first projection.
        // Q/K/V/gate and MLP gate/up have disjoint lifetimes on the same stream.
        o_pout = is_fitq ? o_nrm : reserve_c(uint64_t(max_chunk_rows) * H * 2);
        const uint64_t attention_end = co;
        if (is_fitq) co = o_q;
        o_mg   = reserve_c(uint64_t(max_chunk_rows) * I * 2);
        o_mu   = reserve_c(uint64_t(max_chunk_rows) * I * 2);
        o_ma   = is_fitq ? 0 : reserve_c(uint64_t(max_chunk_rows) * I * 2);
        co = std::max(co, attention_end);
        o_lgt  = reserve_c(uint64_t(max_logit_rows) * V * sizeof(float));
        o_tid  = reserve_c(uint64_t(max_chunk_rows) * sizeof(int32_t));
        o_pos  = reserve_c(uint64_t(max_chunk_rows) * sizeof(uint32_t));
        o_sid  = reserve_c(uint64_t(max_chunk_rows) * sizeof(uint32_t));
        o_verify = reserve_c((verify ? uint64_t(max_chunk_rows) : 0) * sizeof(VerifyRow));
        o_go   = reserve_c(uint64_t(max_logit_rows) * sizeof(int32_t));
        o_gv   = reserve_c(uint64_t(max_logit_rows) * sizeof(float));
        o_lr   = reserve_c(uint64_t(max_logit_rows) * sizeof(uint32_t));
        o_s_in = reserve_c(uint64_t(max_logit_rows) * sizeof(SampleInput));
        o_s_buf = reserve_c(uint64_t(max_logit_rows) * sizeof(SampleBuffers));
        o_s_out = reserve_c(uint64_t(max_logit_rows) * sizeof(SampleOutput));
        o_s_stat = reserve_c(uint64_t(max_logit_rows) * sizeof(SampleStatus));
        o_s_top = reserve_c(uint64_t(max_logit_rows) * sampler_top * sizeof(Logprob));
        o_s_mask = reserve_c(uint64_t(max_slots) * ((V + 31u) / 32u) * sizeof(uint32_t));
        // Above 256 rows sampling_parts stays at one, so only the endpoint can win.
        scratch_bytes = max_logit_rows * sampler_row_bytes(max_logit_rows);
        for (uint32_t r = 1; r <= std::min(256u, max_logit_rows); ++r)
            scratch_bytes = std::max(scratch_bytes, r * sampler_row_bytes(r));
        o_s_scratch = reserve_c(scratch_bytes);
        bytes = align_up(co, 4096);
    }
};

uint32_t max_context_pages(const ModelConfig& cfg) {
    const auto context = cfg.max_position_embeddings ? cfg.max_position_embeddings : 131072u;
    // Allow full native RoPE range up to 1,048,576 tokens (16,384 × 64-token pages),
    // always bounded at runtime by actual allocated KV pages and optional --max-model-len.
    return std::min(uint32_t(context / 64u), 16384u);
}

uint32_t table_width(const ModelConfig& cfg, uint32_t pages) {
    return std::min(pages, max_context_pages(cfg));
}

// One layout for both the capacity query and the actual F allocation.
struct LinearScratch {
    uint64_t act_q_bytes{}, act_s_bytes{}, act_g_bytes{};
    uint32_t max_k{}, decode_split_limit{}, verify_tc_split_limit{};
    uint64_t split_bytes{}, fitq_in_bytes{}, fitq_out_bytes{}, fitq_ws_bytes{};

    LinearScratch(const ModelConfig& cfg, uint32_t rows, qlinear::QuantKind kind,
                  unsigned sms = 0, uint32_t verify_rows = 0, ExecMode mode = ExecMode::Fast,
                  uint32_t draft_input = 0, uint32_t draft_hidden = 0u, bool draft_f32_out = false,
                  uint32_t f32_out_width = 0u) {
        (void)f32_out_width;
        if (kind == qlinear::QuantKind::Bf16) return;
        if (kind == qlinear::QuantKind::Fitq10) {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            max_k = std::max({cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, cfg.intermediate_size});
            // The five concatenated taps widen only the input of draft fc.
            const auto input_k = std::max(max_k, draft_input);
            fitq_in_bytes = align_up(uint64_t(rows) * input_k * sizeof(float), 256);
            fitq_ws_bytes = 152ull << 20;
#if HDLAB_FAST_FMAD
            if (mode == ExecMode::Fast && fitq10::wide_prefill_direct(fitq10::Code::t4) && !draft_f32_out) {
                fitq_ws_bytes = (rows <= 256u) ? (24ull << 20) : (64ull << 20);
                // Fused QKV needs three independently aligned workspace leases.
                const auto width = std::max(cfg.hidden_size, draft_hidden);
                const auto lease = align_up(uint64_t(rows) * (align_up(width, 64) + 8), 256);
                fitq_ws_bytes = std::max<uint64_t>(fitq_ws_bytes, 3ull * lease);
            }
            if (mode == ExecMode::Strict)
                fitq_out_bytes = align_up(uint64_t(rows) * max_k * 2 * sizeof(float), 256);
            else if (draft_f32_out)
                fitq_out_bytes = align_up(uint64_t(rows) * max_k * sizeof(float), 256);
#else
            (void)draft_f32_out;
            fitq_out_bytes = align_up(uint64_t(rows) * max_k * 2 * sizeof(float), 256);
#endif
            fitq_ws_bytes = std::max(fitq_ws_bytes, align_up(uint64_t(rows) * (align_up(input_k, 64) + 8), 256));
            if (mode == ExecMode::Strict) return;
#else
            (void)draft_input; (void)draft_hidden; (void)draft_f32_out;
            return;
#endif
        } else if (kind == qlinear::QuantKind::Fitq20) {
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            max_k = std::max({cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, cfg.intermediate_size});
            const auto input_k = std::max(max_k, draft_input);
            const auto out_w = std::max(input_k, f32_out_width);
            // FITQ 2.0 speculative tap projection reads BF16 taps directly into fitq_ws (rht_workspace_bytes),
            // so fitq_in and bf16_stage only serve target projections bounded by max_k.
            fitq_in_bytes = align_up(uint64_t(rows) * max_k * sizeof(float), 256);
            fitq_out_bytes = draft_f32_out ? align_up(uint64_t(rows) * out_w * sizeof(float), 256) : 0ull;
            const uint64_t bf16_stage = align_up(uint64_t(rows) * max_k * sizeof(__nv_bfloat16), 256);
            fitq_ws_bytes = std::max<uint64_t>({fitq20::rht_workspace_bytes(rows, input_k, 16u), bf16_stage, 16384ull});
            (void)draft_hidden;
            if (mode == ExecMode::Strict) return;
#else
            (void)draft_input; (void)draft_hidden; (void)draft_f32_out;
            return;
#endif
        } else {
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            max_k = std::max({cfg.hidden_size * 5u, cfg.num_attention_heads * cfg.head_dim, cfg.intermediate_size});
            act_q_bytes = align_up(uint64_t(rows) * max_k, 256);
            act_s_bytes = align_up(uint64_t(rows) * sizeof(float), 256);
            act_g_bytes = align_up(uint64_t(rows) * (max_k / fq4::GROUP_SIZE) * sizeof(int32_t), 256);
#endif
        }
        // Tensor Core verify shares each KV tile across 16 heads and up to four rows.
        // Reserve more splits to keep small verify batches parallel even on low-SM devices.
        if (sms && cfg.head_dim == decode_head_dim) {
            decode_split_limit = attention_splits(sms, cfg.num_attention_heads, 1);
            verify_tc_split_limit = decode_split_limit;
            if (verify_rows && cfg.kv_format == KvFormat::RhtInt8Kv && cfg.num_key_value_heads &&
                (cfg.num_attention_heads / cfg.num_key_value_heads) % 16u == 0)
                verify_tc_split_limit = std::max(decode_split_limit, std::min(16u, verify_rows <= 64u ? 16u : 8u));
            if (mode == ExecMode::Fast && (kind == qlinear::QuantKind::Fitq10 || kind == qlinear::QuantKind::Fitq20))
                decode_split_limit = attention_splits(sms, cfg.num_attention_heads, 1, verify_tc_split_limit);
            split_bytes = uint64_t(std::max(decode_rows, verify_rows)) * cfg.num_attention_heads *
                          std::max(decode_split_limit, verify_tc_split_limit) * sizeof(AttentionPartial);
        }
    }

    uint64_t split_offset() const {
        return act_q_bytes + act_s_bytes + act_g_bytes + fitq_in_bytes + fitq_out_bytes + fitq_ws_bytes;
    }

    uint64_t bytes() const {
        return align_up(split_offset() + split_bytes + 4096, 4096);
    }

    void bind_activations(qlinear::Context& ctx, uint8_t* base) const {
        ctx.max_k = max_k;
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        ctx.act_q = act_q_bytes ? reinterpret_cast<int8_t*>(base) : nullptr;
        ctx.act_scale = act_s_bytes ? reinterpret_cast<float*>(base + act_q_bytes) : nullptr;
        ctx.act_gsum = act_g_bytes ? reinterpret_cast<int32_t*>(base + act_q_bytes + act_s_bytes) : nullptr;
#else
        (void)base;
#endif
    }
};

bool cuda_ok(cudaError_t e) { return e == cudaSuccess; }

bool env_use_graph(const char* name = "HDLAB_GLIMMER_GRAPH") {
    if (const char* v = std::getenv(name)) {
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) return false;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) return true;
    }
    return true;
}

[[maybe_unused]] bool env_host_embed(uint64_t available) {
    if (const char* v = std::getenv("HDLAB_GLIMMER_HOST_EMBED")) {
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) return true;
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) return false;
    }
    return available <= (20ull << 30);
}

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
bool valid_int4_mode() {
    const char* s = std::getenv("HDLAB_GLIMMER_INT4_MODE");
    return !s || !*s || std::strcmp(s, "w4a8") == 0 || std::strcmp(s, "W4A8") == 0;
}
#endif

struct LayerWeights {
    qlinear::Weight q_proj, k_proj, v_proj, gate_attn, o_proj;
    qlinear::Weight mlp_gate, mlp_up, mlp_down;
    const __nv_bfloat16* input_norm{};
    const __nv_bfloat16* post_attn_norm{};
    const __nv_bfloat16* pre_ffn_norm{};
    const __nv_bfloat16* post_ffn_norm{};
};

#ifdef HDLAB_ENABLE_QUANT_FITQ10
bool qkvg_fused_ok(const LayerWeights& lw, uint32_t rows, bool fast_decode) {
    const auto& q = lw.q_proj.fitq.w;
    const auto code = q.layout.code;
    if (lw.k_proj.fitq.w.layout.code == code && lw.v_proj.fitq.w.layout.code == code &&
        lw.gate_attn.fitq.w.layout.code == code) return true;
    if (!fast_decode || rows > 32) return false;

    const auto group = q.group(0, 0, 0);
    unsigned chunks = 0;
    for (const auto* proj : {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.gate_attn}) {
        const auto& w = proj->fitq.w;
        if (!fitq10::sm80::mixed_stream_weight(w) || w.group(0, 0, 0) != group) return false;
        chunks += w.layout.rows / fitq10::sm80::M_CTA;
    }
    return fitq10::sm80::dense_tile(rows, chunks) <= 16;
}

bool qkvg_shared_ok(const LayerWeights& lw, __nv_bfloat16* const qkvg_out[4],
                    uint32_t rows, bool fast_decode, bool fast_mode) {
    if (qkvg_fused_ok(lw, rows, fast_decode)) return true;
    if (!fast_mode) return false;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    const fitq10_lin::WeightView views[4]{lw.q_proj.fitq, lw.k_proj.fitq, lw.v_proj.fitq, lw.gate_attn.fitq};
    const auto group = views[0].w.group(0u, 0u, 0u);
    for (unsigned i = 1u; i < 4u; ++i)
        if (views[i].w.group(0u, 0u, 0u) != group) return false;
    return fitq10_lin::can_direct_bf16(fitq10::Mode::Fast, views, qkvg_out, 4u, rows) ||
           fitq10_lin::can_direct_bf16_subgroups(fitq10::Mode::Fast, views, qkvg_out, 4u, rows, 0u);
#else
    (void)qkvg_out;
    return false;
#endif
}
#endif

} // namespace

bool model_name(std::string_view name) {
    return name == "muse-glimmer-1.5" || name == "muse_glimmer15" ||
           name == "muse-glimmer-1.5-30b" || name == "Muse-Glimmer-1.5-30B" ||
           name == "Muse-Glimmer-1.5-30B-INT4" || name == "muse_glimmer";
}

bool configure(const abi::ManifestSpec& s, DriverOptions& out) {
    if (s.mock || !model_name(s.model) || s.checkpoint_dir.empty()) return false;
    out.checkpoint_dir = s.checkpoint_dir;
    out.available_bytes = s.available_bytes;
    out.exec_mode = (s.exec_mode == "strict" || s.exec_mode == "Strict") ? ExecMode::Strict : ExecMode::Fast;
    if (s.drafter_mode != "off" && s.drafter_mode != "block-tap") return false;
    out.draft_enabled = s.drafter_mode == "block-tap";
    if (out.draft_enabled) out.draft_dir = s.drafter_path;
#ifdef HDLAB_ENABLE_VISION
    if (!s.vision_enabled && !s.vision_path.empty()) return false;
    out.vision_path = s.vision_path;
#else
    if (s.vision_enabled || !s.vision_path.empty()) return false;
#endif
    auto parse_format = [](std::string name, KvFormat& format, bool draft) {
        for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (name == "bf16") format = KvFormat::Bf16;
        else if (name == "rht_int8_kv" || name == "rhtint8kv" || name == "rht_int8" ||
                 (draft && name == "draft_rht_int8_128_kv")) format = KvFormat::RhtInt8Kv;
        else return false;
        return true;
    };
    if (!parse_format(s.kv_format, out.kv_format, false) ||
        (out.draft_enabled && !parse_format(s.draft_kv_format, out.draft_kv_format, true))) return false;
    if ((out.kv_format == KvFormat::RhtInt8Kv ||
         (out.draft_enabled && out.draft_kv_format == KvFormat::RhtInt8Kv)) &&
        (!s.v_rot_enabled || s.sign_mask_version != quant::rht_kv::sign_mask_version)) return false;
    out.from_manifest = true;
    return true;
}

struct Driver::Impl {
    DriverOptions opts;
    ModelConfig cfg;
    int device{0};
    unsigned sms{1};
    bool rht_gqa{};
    bool use_verify_tc{true};
    bool verify_tc_16_ready{false};
    uint64_t total_vram{};
    uint64_t avail_vram{};
    uint64_t group_id{1};
    uint64_t generation{0};
    uint64_t layout_id{0};
    bool initialized{false};
    bool sealed{false};
    uint8_t* shm{};
    uint64_t shm_extent{}, next_op{};
    CompletionC completion{};
    struct DraftDistMeta {
        uint64_t committed_pos{};
        uint64_t slot_generation{};
        uint32_t proposed_k{};
        bool valid{};
        int32_t proposed_ids[16]{};
        int32_t anchor{};
        uint32_t roots{};
        uint8_t proposed_parent[16]{};
        uint8_t proposed_q_slot[16]{};
        int32_t proposed_chosen[16]{};
    };
    struct Lease {
        DraftDistMeta proposal{};
        SlotStepDescC owner{};
        uint64_t committed{}, seeded{};
        uint32_t counted{}, unique{};
    };
    std::vector<Lease> leases;
#ifdef HDLAB_ENABLE_VISION
    bool vision_requested(const ArenaConfigC& c) const {
        const char* path = std::getenv("HDLAB_GLIMMER_VISION_DIR");
        return c.vision != 0 || (path && *path != 0) || !opts.vision_path.empty();
    }
#else
    static bool vision_requested(const ArenaConfigC& c) {
        const char* path = std::getenv("HDLAB_GLIMMER_VISION_DIR");
        return c.vision != 0 || (path && *path != 0);
    }
#endif
#ifdef HDLAB_ENABLE_VISION
    std::unique_ptr<vision::GlimmerVisionTower> tower;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    std::unique_ptr<fitq10::Container> sidecar;
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    std::unique_ptr<fitq20::Container> sidecar20;
#endif
    uint8_t* vision_work{};
    uint64_t vision_w{}, vision_f{}, tail_bytes{}, image_stride{};
    uint32_t image_limit{};
    struct CachedImage {
        uint64_t generation{}, id{}, start{};
        uint32_t height{}, width{}, page{};
    };
    std::vector<CachedImage> cached_images;
    PinnedArray<uint8_t> spilled_images;
    std::vector<uint8_t> tail_bundle;
    // CUDA 13 cudafe fails to instantiate vector for this anonymous ABI typedef.
    std::unique_ptr<PageRefC[]> tail_refs;
    size_t tail_count{};

    void plan_vision(const ArenaConfigC& c, unsigned slots) {
        const char* env_path = std::getenv("HDLAB_GLIMMER_VISION_DIR");
        const char* path = (env_path && *env_path)
            ? env_path
            : (!opts.vision_path.empty() ? opts.vision_path.c_str() : nullptr);
        if (!c.vision && !(path && *path)) {
            if (!initialized) {
                tower.reset();
#ifdef HDLAB_ENABLE_QUANT_FITQ10
                sidecar.reset();
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
                sidecar20.reset();
#endif
                vision_w=vision_f=tail_bytes=image_stride=0;
            }
            return;
        }
        const bool vision_ok_quant =
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            cfg.quant_kind == qlinear::QuantKind::Fitq20 ||
#endif
            false;
        if (!vision_ok_quant || cfg.hidden_size != vision::out_dim)
            throw std::runtime_error("Glimmer vision requires FITQ10 or FITQ20");
        if (initialized) return;
        if (!tower) {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            if (cfg.quant_kind == qlinear::QuantKind::Fitq10) {
                std::string file = path && *path ? path : opts.checkpoint_dir + "/../vision_t4";
                if (!file.ends_with(".fitq")) file += "/vision_t4.fitq";
                sidecar.reset(new fitq10::Container(vision::Layout::open(file, false)));
                tower = std::make_unique<vision::GlimmerVisionTower>(*sidecar,
                    opts.exec_mode == ExecMode::Fast ? fitq10::Mode::Fast : fitq10::Mode::Strict);
            }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            if (cfg.quant_kind == qlinear::QuantKind::Fitq20) {
                std::string dir;
                if (path && *path) {
                    dir = path;
                } else {
                    auto has_v2 = [](const std::string& d) {
                        std::error_code ec;
                        return std::filesystem::exists(std::filesystem::path(d) / "fitq_manifest.json", ec);
                    };
                    if (has_v2(opts.checkpoint_dir)) {
                        auto probe_c = vision::Layout::open_v2(opts.checkpoint_dir, true);
                        if (probe_c.find_tensor("model.vision_projection.weight")) {
                            sidecar20 = std::make_unique<fitq20::Container>(std::move(probe_c));
                        }
                    }
                    if (!sidecar20) {
                        for (const char* rel : {"/../vision_fq4", "/../vision", "/../vision_t4"}) {
                            std::string cand = opts.checkpoint_dir + rel;
                            if (has_v2(cand)) { dir = std::move(cand); break; }
                        }
                        if (dir.empty()) dir = opts.checkpoint_dir + "/../vision";
                    }
                }
                if (!sidecar20) {
                    sidecar20 = std::make_unique<fitq20::Container>(vision::Layout::open_v2(dir, true));
                }
                tower = std::make_unique<vision::GlimmerVisionTower>(*sidecar20);
            }
#endif
        }
        const char* env = std::getenv("HDLAB_GLIMMER_VISION_MODE");
        std::string_view mode = env ? env : "auto";
        if (mode != "streaming" && mode != "resident" && mode != "auto")
            throw std::runtime_error("invalid HDLAB_GLIMMER_VISION_MODE");
        // The worker retries its minimum-context search with vision=2.
        tower->streaming = mode == "streaming" || (mode == "auto" && c.vision == 2);
        image_limit = c.max_image_tiles ? std::min(4096u, c.max_image_tiles) : 4096u;
        image_stride = uint64_t(image_limit) * vision::out_dim * 2;
        vision_w = tower->weight_bytes();
        vision_f = tower->streaming ? 0 : tower->scratch_bytes() + slots * image_stride;
        auto page = cfg.global_page_bytes(64);
        tail_bytes = tower->streaming ? (tower->scratch_bytes()+page-1)/page*page : 0;
        if (tail_bytes >= (130ull<<20) || (c.pages && tail_bytes > c.pages * page))
            throw std::runtime_error("insufficient vision tail pages");
    }

    uint64_t vision_c_bytes() const {
        // Only nrm..logits is dead after embed_norm. Keep d_hidden and the
        // uploaded token/position arrays live across every image in a batch.
        return reinterpret_cast<const uint8_t*>(d_token_ids) - reinterpret_cast<const uint8_t*>(d_norm);
    }
    void init_vision(uint64_t page) {
        if (!tower) return;
        cached_images.resize(max_slots);
        if (tower->streaming) {
            if (tail_bytes > page*max_pages) throw std::runtime_error("short vision tail");
            vision_work = p_buf + page*max_pages - tail_bytes;
            tail_bundle.resize(tail_bytes);
            tail_count = tail_bytes / page;
            tail_refs.reset(new PageRefC[tail_count]);
            for (size_t i=0; i<tail_count; ++i) {
                tail_refs[i] = abi::record<PageRefC>();
                tail_refs[i].id = max_pages-tail_count+i;
            }
            if (!spilled_images.allocate(max_slots*image_stride))
                throw std::runtime_error("vision continuation staging");
        } else {
            vision::check(allocate(&vision_work, vision_f));
        }
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (sidecar) {
            tower->init(*sidecar, w_buf+w_bytes-vision_w, vision_work, image_limit, vision_c_bytes());
            sidecar.reset();
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (sidecar20) {
            sidecar20->verify_full(8);
            tower->init(*sidecar20, w_buf+w_bytes-vision_w, vision_work, image_limit, vision_c_bytes());
            sidecar20.reset();
        }
#endif
        std::fprintf(stderr,"Glimmer vision %s W=%llu scratch=%llu tail_pages=%zu\n",
            tower->streaming?"streaming":"resident",(unsigned long long)vision_w,
            (unsigned long long)tower->scratch_bytes(),tail_count);
    }

    // Raw Glimmer patches use rope_delta for the row within this image.
    // A tagged lease from the worker proves whether the tail was free.
    // Standalone ABI callers have no allocator snapshot, so always preserve it.
    static uint32_t image_lease(const VisionSpanC& v) {
        return v.data.lease >> 32 == 0x474c4d52u ? uint32_t(v.data.lease) : 0x80000000u;
    }
    bool valid_images(const StepPlanC& p) const {
        if (!tower || p.step_kind!=1 || !p.vision_spans || p.num_vision_spans>p.num_rows) return false;
        uint32_t end=0;
        for (unsigned j=0; j<p.num_vision_spans; ++j) {
            const auto& v=p.vision_spans[j];
            if (!abi::header(&v) || v.slot_index>=p.num_slots || !abi::header(&v.data) ||
                !v.data.ptr || v.data.space || v.encoding!=1 || v.hidden!=vision::out_dim ||
                !v.token_count || v.grid_t!=1 || !v.grid_h || !v.grid_w || ((v.grid_h|v.grid_w)&1) ||
                v.first_row<end || v.rope_delta<0) return false;
            auto n=uint64_t(v.grid_h)*v.grid_w;
            const auto& d=p.slots[v.slot_index];
            if (n>4ull*image_limit || v.data.bytes!=n*1176*2 ||
                uint64_t(v.rope_delta)+v.token_count>n/4 || v.first_row<d.row_start ||
                uint64_t(v.first_row)+v.token_count>uint64_t(d.row_start)+d.row_count ||
                uint64_t(v.rope_delta)>d.committed_pos+v.first_row-d.row_start) return false;
            const auto page=image_lease(v)&0x7fffffffu;
            if (tower->streaming && page &&
                (page>max_pages || (page-1)*cfg.global_page_bytes(64)+n/4*vision::out_dim*2 >
                 uint64_t(max_pages)*cfg.global_page_bytes(64)-tail_bytes)) return false;
            end=v.first_row+v.token_count;
            for (auto i=v.first_row; i<end; ++i) if (toks.ptr[i]!=200092) return false;
        }
        return true;
    }

    // A single virtual slot represents exactly the overlapping P pages,
    // including pinned cache and shared prefixes. S and draft state stay put.
    // Use the same OffloadC page transport as RAM checkpoints. No remapping.
    void swap_tail(bool restore) {
        auto o=abi::record<OffloadC>();
        o.direction=restore ? 1 : 0;
        o.slot_id=max_slots;
        o.pages=tail_refs.get();
        o.page_count=uint32_t(tail_count);
        o.shm_bytes=tail_bytes;
        if (!transfer_ram(o,tail_bundle.data(),nullptr,nullptr,0,0,0,0,0,0))
            throw std::runtime_error("vision tail transfer failed");
    }

    void inject(const StepPlanC& p) {
        bool saved=false;
        try {
            for (unsigned j=0; j<p.num_vision_spans; ++j) {
                const auto& v=p.vision_spans[j];
                const auto& d=p.slots[v.slot_index];
                auto& cache=cached_images[d.slot_id];
                const uint64_t start=d.committed_pos+v.first_row-d.row_start-v.rope_delta;
                const auto id=v.image_id;
                const unsigned count=v.grid_h*v.grid_w/4;
                auto* base=tower->streaming ? spilled_images.data() : vision_work+tower->scratch_bytes();
                auto* stored=reinterpret_cast<vision::B*>(base+image_stride*d.slot_id);
                // The worker holds a separate low-page lease through the
                // last prefill chunk, independent of the high scratch band.
                const auto page=image_lease(v)&0x7fffffffu;
                if (tower->streaming && page)
                    stored=reinterpret_cast<vision::B*>(p_buf+(page-1)*cfg.global_page_bytes(64));
                auto* rows=stored;
                if (!v.rope_delta || cache.generation!=d.slot_generation || cache.id!=id ||
                    cache.start!=start || cache.height!=v.grid_h || cache.width!=v.grid_w || cache.page!=page) {
                    if (tower->streaming && (image_lease(v)>>31) && !saved) {
                        swap_tail(false);
                        saved=true;
                    }
                    rows=tower->encode(stream,lctx,static_cast<const vision::B*>(v.data.ptr),
                        {int(v.grid_h),int(v.grid_w)},tower->streaming && !page && count<=1024 ? nullptr : stored,d_norm,vision_c_bytes());
                    // Streaming returns its entire device lease before the
                    // decoder runs. Spill only a split image across that gap.
                    if (rows!=stored && v.rope_delta+v.token_count<count)
                        vision::check(cudaMemcpyAsync(stored,rows,uint64_t(count)*vision::out_dim*2,
                                                       cudaMemcpyDefault,stream));
                    cache={d.slot_generation,id,start,v.grid_h,v.grid_w,page};
                }
                vision::scatter(stream,d_hidden,v.first_row,rows,int(v.rope_delta),v.token_count);
                if (v.rope_delta+v.token_count==count) cache={};
            }
        } catch (...) {
            if (tower) tower->sync_copy();
            if (saved) swap_tail(true);
            throw;
        }
        if (saved) swap_tail(true);
    }
#endif

    bool transfer_ram(const OffloadC& o, uint8_t* pages, uint8_t* state, int32_t* table,
                      uint64_t swa, uint64_t target_bytes, uint64_t target_stride,
                      uint64_t target_planes, uint64_t planes, uint64_t draft_bytes) {
        auto& b=*this;
        const bool restore=(o.direction==1 || o.direction==3);
        const uint64_t page_bytes=cfg.global_page_bytes(64);
        const size_t base=size_t(o.slot_id)*max_pages_per_slot;
        // Alternate two pinned slabs so CPU first-touch/copy can overlap DMA.
        // A slab cannot be consumed (SAVE) or overwritten (RESTORE) until its event.
        struct Pending { uint8_t* host{}; size_t size{}; };
        Pending pending[2]{};
        bool ok = true;
        unsigned next = 0;
        auto retire = [&](unsigned i) {
            auto& p = pending[i];
            if (!p.size || !ok) return;
            ok = cuda_ok(cudaEventSynchronize(b.slab_done[i]));
            if (ok && !restore) std::memcpy(p.host, b.bounce.data() + i * b.slab_bytes, p.size);
            p = {};
        };
        auto copy = [&](void* host, void* device, size_t bytes) {
            auto* h = static_cast<uint8_t*>(host);
            auto* d = static_cast<uint8_t*>(device);
            while (ok && bytes) {
                const unsigned i = next;
                next ^= 1;
                retire(i);
                if (!ok) break;
                const size_t n = std::min(bytes, b.slab_bytes);
                auto* slab = b.bounce.data() + i * b.slab_bytes;
                if (restore) std::memcpy(slab, h, n);
                ok = cuda_ok(restore ? cudaMemcpyAsync(d, slab, n, cudaMemcpyHostToDevice, b.stream)
                                     : cudaMemcpyAsync(slab, d, n, cudaMemcpyDeviceToHost, b.stream)) &&
                     cuda_ok(cudaEventRecord(b.slab_done[i], b.stream));
                pending[i] = {h, n};
                h += n;
                d += n;
                bytes -= n;
            }
        };
        // Target is [slot][layer][K/V]. Assistant is [layer][K/V][slot].
        if (state) {
            auto* target = b.s_buf + o.slot_id * swa;
            if (target_bytes == target_stride) copy(state, target, target_planes * target_stride);
            else for (uint32_t i = 0; i < target_planes; ++i)
                copy(state + i * target_bytes, target + i * target_stride, target_bytes);
#if HDLAB_ENABLE_DRAFTER
            auto* assistant = state + target_planes * target_bytes;
            for (uint32_t i = 0; i < planes; ++i)
                copy(assistant + i * draft_bytes, b.draft.kv_ring_base + i * b.draft.kv_layer_stride_elems +
                     o.slot_id * b.draft.kv_slot_stride_elems, draft_bytes);
#endif
        }
        if (pages) {
            for (uint32_t j = 0; j < o.page_count; ++j) {
                copy(pages + j * page_bytes, b.p_buf + o.pages[j].id * page_bytes, page_bytes);
                if (restore && table) table[j] = int32_t(o.pages[j].id);
            }
            if (restore && table) copy(table, b.d_page_tables + base, o.page_count * sizeof(int32_t));
        }
        retire(0);
        retire(1);
        return cuda_ok(cudaStreamSynchronize(stream)) && ok;
    }

    bool owns(const GroupC& g) const {
        return abi::header(&g) && sealed && g.id == group_id && g.generation == generation;
    }
    bool pending(const GroupC& g, const TransferIdC& id) const {
        return owns(g) && id.op_id && !std::memcmp(&completion.id, &id, sizeof(id));
    }

    BundleLayout bundle_layout(uint32_t rows) const {
        BundleLayout layout{};
#if HDLAB_ENABLE_DRAFTER
        // Query runs before draft.init, which uses win_cap = 0.
        const auto cap = draft.loaded ? draft.ring_cap : draft.cfg.ring_capacity(0);
        const auto assistant = draft_limit ? align_up(draft.cfg.kv_ring_bytes_per_slot(cap), 256) : 0;
#else
        const uint64_t assistant = 0;
#endif
        layout.bundle_align[0] = 256;
        layout.bundle_state_bytes[0] = sizeof(GlimmerBundleHeader) + align_up(ring_slot_bytes(rows), 256) + assistant;
        layout.bundle_page_bytes[0] = cfg.global_page_bytes(64);
        return layout;
    }
    uint64_t post_seal_allocs{0};

    cudaStream_t stream{};
    qlinear::Context lctx{}, draft_ctx{};
#if HDLAB_ENABLE_DRAFTER
    dflash2::DFlash2Engine draft;
#endif
    uint32_t draft_limit{}, verify_slot_limit{};
    uint32_t swa_capacity{};
    uint32_t max_logit_rows{};
    uint64_t guard_bytes{};
    AttentionPartial* partials{};
    uint32_t decode_split_limit{}, verify_tc_split_limit{};
    PinnedArray<int32_t> toks, picked;
    PinnedArray<uint32_t> pos, sids, sample_rows;
    PinnedArray<VerifyRow> verify_rows;
    std::vector<uint8_t> seen_slots, page_access;
    std::vector<int32_t> row_gpu_idx;
    std::vector<const DraftProposal*> row_proposals;
    std::vector<const void*> mask_sources;
    static constexpr size_t slab_bytes = 4u << 20;
    PinnedArray<uint8_t> bounce;
    cudaEvent_t slab_done[2]{};
    uint64_t forward_bytes{};
    __nv_bfloat16* compact_taps{};
    uint8_t* sampler_stage{};
    uint8_t* row_stage{};
    size_t pos_offset{}, slot_offset{}, verify_offset{}, last_offset{};
    SampleInput *h_s_in{}, *d_s_in{};
    SampleBuffers *h_s_buf{}, *d_s_buf{};
    SampleOutput *h_s_out{}, *d_s_out{};
    SampleStatus *h_s_stat{}, *d_s_stat{};
    Logprob *h_s_top{}, *d_s_top{};
    uint32_t *h_s_mask{}, *d_s_mask{};
    Candidate* d_s_scratch{};
    uint64_t d_s_scratch_bytes{};
    std::vector<float> host_logits;
    std::vector<Candidate> candidates;
    std::vector<uint32_t> token_counts, token_history, pair_indices;
    PinnedArray<PenaltyPair> penalty_pairs;
    std::string step_error;

    std::string target_model_type;
    std::string target_config_sha256;
    std::string target_weights_sha256;
    std::string target_signature;
    // Optional host-RAM BF16 embedding table (reduces GPU W by ~2.5 GiB on 16 GiB cards)
    bool use_host_embed{false};
    bool prof_enabled{false};
    static constexpr uint32_t kMaxProfRec = 512u;
    struct ProfRec { cudaEvent_t a{}, b{}; double* dst{}; };
    std::vector<ProfRec> prof_recs;
    uint32_t prof_idx{0};
    Driver::StageProfile prof_acc{};
    uint8_t* h_tok_embeddings{};
    void free_host_embeddings() {
#ifdef _WIN32
        _aligned_free(h_tok_embeddings);
#else
        std::free(h_tok_embeddings);
#endif
        h_tok_embeddings = nullptr;
    }
    __nv_bfloat16* h_embed_stage{};
    uint64_t h_embed_stage_bytes{};

    bool prepare_draft(const ArenaConfigC& ac, std::string& err) {
#if HDLAB_ENABLE_DRAFTER
        if (initialized || sealed) {
            if (bool(ac.draft_mask) != bool(draft_limit)) {
                err = "cannot change draft mode after initialization";
                return false;
            }
            if (draft_limit && ac.max_k && ac.max_k > draft_limit) {
                err = "cannot increase draft depth after initialization";
                return false;
            }
            return true;
        }
        if ((ac.draft_mask && ac.draft_mask != 8) ||
            (opts.from_manifest && opts.draft_enabled != bool(ac.draft_mask))) {
            err = "Glimmer requires matching block-tap draft strategy";
            return false;
        }
        if (!ac.draft_mask && !opts.draft_enabled && opts.draft_dir.empty()) return true;
        if (opts.draft_dir.empty()) {
            if (const char* dir = std::getenv("HDLAB_GLIMMER_DRAFT_DIR"); dir && *dir) {
                opts.draft_dir = dir;
            } else {
                opts.draft_dir = opts.checkpoint_dir;
                while (opts.draft_dir.size() > 1 && opts.draft_dir.back() == '/') opts.draft_dir.pop_back();
                opts.draft_dir += "-assistant";
            }
        }
        auto& dc = draft.cfg;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        const auto mode = opts.exec_mode == ExecMode::Fast ? fitq10::Mode::Fast : fitq10::Mode::Strict;
#else
        const int mode = 0;
#endif
        if (!dc.hidden_size && !DFlash2Config::load(opts.draft_dir, dc, &err, mode, use_host_embed)) {
            dc = {};
            return false;
        }
        if (bool(dc.fitq) != (cfg.quant_kind == qlinear::QuantKind::Fitq10) ||
            bool(dc.fitq20) != (cfg.quant_kind == qlinear::QuantKind::Fitq20)) {
            err = "FITQ targets and drafters must match container version";
            return false;
        }
        if (dc.fitq20) {
            if (!dc.fitq20->target_model_type.empty() &&
                dc.fitq20->target_model_type != target_model_type) {
                err = "FITQ20 drafter target model_type mismatch";
                return false;
            }
            if (!dc.fitq20->target_config_sha256.empty() &&
                dc.fitq20->target_config_sha256 != target_config_sha256) {
                err = "FITQ20 drafter target config_sha256 mismatch";
                return false;
            }
            if (!dc.fitq20->target_weights_sha256.empty() &&
                dc.fitq20->target_weights_sha256 != target_weights_sha256) {
                err = "FITQ20 drafter target weights_sha256 mismatch";
                return false;
            }
        }
        draft.place_codebooks();
        dc.kv_format = opts.draft_kv_format;
        constexpr std::array<uint32_t, 5> tap_layers{1, 13, 25, 37, 49};
        if (dc.hidden_size != cfg.hidden_size || dc.vocab_size != cfg.vocab_size ||
            !std::equal(tap_layers.begin(), tap_layers.end(), dc.capture_layer_zero.begin(), dc.capture_layer_zero.end()) ||
            dc.capture_layer_zero.back() >= cfg.num_hidden_layers || ac.max_k > dc.max_draft_k() ||
            dc.intermediate_size > 5ull * cfg.hidden_size || dc.num_attention_heads * dc.head_dim > 5ull * cfg.hidden_size) {
            err = "incompatible DFlash-2 dimensions, taps or draft depth";
            return false;
        }
        draft_limit = ac.max_k ? ac.max_k : dc.max_draft_k();
        return true;
#else
        return !ac.draft_mask && !opts.draft_enabled && opts.draft_dir.empty();
#endif
    }

    uint32_t draft_input_width() const {
#if HDLAB_ENABLE_DRAFTER
        return draft_limit && draft.cfg.is_fitq() ? draft.cfg.hidden_size * draft.cfg.num_taps() : 0u;
#else
        return 0u;
#endif
    }
    uint32_t max_f32_out_width() const {
        uint32_t w = std::max({cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, cfg.intermediate_size});
#if HDLAB_ENABLE_DRAFTER
        if (draft_limit && draft.cfg.is_fitq()) {
            w = std::max({w, draft.cfg.hidden_size * draft.cfg.num_taps(), draft.cfg.intermediate_size,
                          draft.cfg.num_attention_heads * draft.cfg.head_dim, draft.cfg.conv_proj_dim(),
                          draft.cfg.selector_rank});
        }
#endif
#ifdef HDLAB_ENABLE_VISION
        if (tower && tower->needs_f32_out()) w = std::max(w, 8960u);
#endif
        return w;
    }
    bool main_needs_f32_out{false};
    bool draft_needs_f32_out() const {
#if HDLAB_ENABLE_DRAFTER
        return main_needs_f32_out || (draft_limit && draft.cfg.fitq_needs_f32_out())
#else
        return main_needs_f32_out
#endif
#ifdef HDLAB_ENABLE_VISION
            || (tower && tower->needs_f32_out())
#endif
            ;
    }

    static uint32_t verify_slots(const ArenaConfigC& ac) {
        const uint32_t slots = std::max(1u, ac.n_active + ac.n_pm + ac.n_transit);
        return ac.n_verify_cap ? std::min(slots, ac.n_verify_cap) : slots;
    }

    uint32_t verify_capacity(const ArenaConfigC& ac, uint32_t rows) const {
        if (!draft_limit) return 0;
        return uint32_t(std::min<uint64_t>(rows, uint64_t(verify_slots(ac)) * (draft_limit + 1u)));
    }

    uint64_t ring_slot_bytes(uint32_t rows) const {
        return cfg.swa_ring_bytes_per_slot(rows);
    }

    uint64_t kv_layout_id(uint32_t rows) const {
        const bool rotated = cfg.kv_format == KvFormat::RhtInt8Kv;
#if HDLAB_ENABLE_DRAFTER
        const bool draft_rotated = draft_limit && draft.cfg.kv_format == KvFormat::RhtInt8Kv;
#else
        const bool draft_rotated = false;
#endif
        const uint64_t version = (rotated || draft_rotated) ? quant::rht_kv::sign_mask_version : 0;
        return (uint64_t(cfg.ring_capacity(rows)) << 32) | (version << 4) |
               (uint64_t(bool(draft_limit)) << 3) | (uint64_t(draft_rotated) << 2) |
               (uint64_t(rotated) << 1) | 1ull;
    }

#if HDLAB_ENABLE_DRAFTER
    bool ingest(uint32_t slot, uint32_t first, uint32_t count, std::string* err) {
        if (!draft.loaded || !count) return true;
        // Only the newest ringful can be visible at the next proposal.
        const uint32_t skip = count > draft.ring_cap ? count - draft.ring_cap : 0;
        first += skip;
        return draft.ingest_context(stream, slot, d_positions + first,
                                    count - skip, first, err, opts.draft_trace);
    }
#endif

    // Arena allocations (single static allocations at init() time; ZERO post-seal allocations)
    uint8_t* w_buf{};
    uint64_t w_bytes{}, target_w_bytes{};
    uint8_t* s_buf{};
    uint64_t s_bytes{};
    uint8_t* p_buf{};
    uint64_t p_bytes{};
    uint8_t* c_buf{};
    uint64_t c_bytes{};
    uint8_t* f_buf{};
    uint64_t f_bytes{};

    uint32_t max_slots{1};
    uint32_t max_pages{0};
    uint32_t max_pages_per_slot{0};
    uint32_t max_chunk_rows{1024};

    // Weight descriptors pointing inside w_buf
    qlinear::Weight embed_w;
    qlinear::Weight lm_head_w;
    const __nv_bfloat16* final_norm{};
    std::vector<LayerWeights> layers;

    // KV cache pointers inside s_buf (sliding) and p_buf (global)
    // BF16 layouts below. RHT replaces each token/head slab with pages (glimmer15_kv.hpp).
    // Sliding layout: [slot][sliding_layer][2(K/V)][sliding_window][kv_heads][head_dim]
    // Global layout:  [page][global_layer][2(K/V)][64][kv_heads][head_dim]
    __nv_bfloat16* swa_kv_base{};
    __nv_bfloat16* global_kv_base{};
    uint64_t swa_slot_stride_elems{};
    uint64_t swa_layer_stride_elems{};
    uint64_t global_page_stride_elems{};
    uint64_t global_layer_stride_elems{};
    int32_t* d_page_tables{}; // [max_slots * max_pages_per_slot]
    std::vector<int32_t> h_page_tables;

    bool page_bound(uint32_t slot, uint32_t page) const {
        const int32_t phys = h_page_tables[size_t(slot) * max_pages_per_slot + page];
        return phys >= 0 && uint32_t(phys) < max_pages;
    }

    // Decode and verify CUDA Graph caches (killswitch: HDLAB_GLIMMER_GRAPH=0)
    bool opt_decode{true};
    std::array<cudaGraphExec_t, decode_rows + 1> decode_graphs{};
    std::vector<cudaGraphExec_t> verify_graphs;  // Indexed by padded row count, null between buckets.
    uint64_t decode_graph_hits{0};
    uint64_t verify_graph_hits{0};
    uint64_t eager_steps{0};
    void destroy_verify_graphs() {
        for (auto exec : verify_graphs)
            if (exec) cudaGraphExecDestroy(exec);
        verify_graphs.clear();
    }
    void destroy_decode_graphs() {
        for (auto& exec : decode_graphs) {
            if (exec) cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    void destroy_graphs() {
        if (initialized) {
            const char* tt = std::getenv("HDLAB_TIMETABLE");
            const char* gp = std::getenv("HDLAB_GLIMMER_PROFILE");
            if ((tt && tt[0] == '1') || (gp && gp[0] == '1')) {
                std::fprintf(stderr,
                             "glimmer15: runtime_summary decode_graph_hits=%llu verify_graph_hits=%llu eager_steps=%llu post_seal_allocs=%llu\n",
                             static_cast<unsigned long long>(decode_graph_hits),
                             static_cast<unsigned long long>(verify_graph_hits),
                             static_cast<unsigned long long>(eager_steps),
                             static_cast<unsigned long long>(post_seal_allocs));
            }
        }
        decode_graph_hits = 0;
        verify_graph_hits = 0;
        eager_steps = 0;
        destroy_verify_graphs();
        destroy_decode_graphs();
    }

    // Optional HDLAB_GLIMMER_PROFILE=1 per-stage CUDA-event profiler
    // (allocated only at init() time when enabled; zero overhead & zero post-seal allocs otherwise)
    enum ProfStage : int {
        PS_EMBED = 0,
        PS_PREQUANT_ATTN,
        PS_QKVG,
        PS_QK_ROPE,
        PS_ATTN,
        PS_OPROJ,
        PS_NORMS_ATTN,
        PS_PREQUANT_MLP,
        PS_MLP_GU,
        PS_MLP_DOWN,
        PS_NORMS_FFN,
        PS_FINAL_NORM,
        PS_LM_HEAD,
        PS_SOFTCAP_ARGMAX,
        PS_COUNT
    };
    bool profile_enabled{false};
    std::vector<cudaEvent_t> prof_events;
    uint32_t prof_cur_rows{0};
    uint32_t prof_cur_lrows{0};
    uint32_t prof_calls{0};
    uint32_t prof_counted{0};
    std::array<double, PS_COUNT> prof_sum_ms{};
    double prof_gpu_total_ms{0.0};
    double prof_wall_total_ms{0.0};
    bool prof_pending{false};
    void prof_mark(uint32_t idx) {
        if (profile_enabled && idx < prof_events.size()) cudaEventRecord(prof_events[idx], stream);
    }
    void prof_flush_bucket() {
        if (!profile_enabled || prof_counted == 0) return;
        const double inv = 1.0 / double(prof_counted);
        const char* names[PS_COUNT] = {
            "embed_norm", "prequant_attn", "qkvg", "qk_rope", "attn", "oproj",
            "norms_attn", "prequant_mlp", "mlp_gu", "mlp_down", "norms_ffn",
            "final_norm", "lm_head", "softcap_argmax"
        };
        const double gpu = prof_gpu_total_ms * inv;
        const double wall = prof_wall_total_ms * inv;
        const double host_sync = wall - gpu;
        std::printf("\n[PROF] rows=%u logit_rows=%u (n=%u)  wall=%.3f ms  gpu=%.3f ms  host/sync=%.3f ms (%.1f%%)\n",
                    prof_cur_rows, prof_cur_lrows, prof_counted, wall, gpu, host_sync,
                    wall > 0 ? 100.0 * host_sync / wall : 0.0);
        for (int i = 0; i < PS_COUNT; ++i) {
            const double v = prof_sum_ms[i] * inv;
            std::printf("  %-15s %8.3f ms  (%5.1f%%)\n", names[i], v, gpu > 0 ? 100.0 * v / gpu : 0.0);
        }
        std::fflush(stdout);
        prof_sum_ms.fill(0.0);
        prof_gpu_total_ms = 0.0;
        prof_wall_total_ms = 0.0;
        prof_counted = 0;
        prof_calls = 0;
    }
    void prof_collect(double wall_ms) {
        if (!profile_enabled || !prof_pending) return;
        prof_pending = false;
        ++prof_calls;
        if (prof_calls == 1) return; // skip first warmup call per bucket
        auto dt = [&](uint32_t a, uint32_t b) -> double {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, prof_events[a], prof_events[b]);
            return double(ms);
        };
        const uint32_t L = cfg.num_hidden_layers;
        const uint32_t S = 11u;
        prof_sum_ms[PS_EMBED] += dt(0, 1);
        for (uint32_t l = 0; l < L; ++l) {
            const uint32_t b = 1u + l * S;
            prof_sum_ms[PS_NORMS_ATTN]    += dt(b + 0, b + 1);
            prof_sum_ms[PS_PREQUANT_ATTN] += dt(b + 1, b + 2);
            prof_sum_ms[PS_QKVG]          += dt(b + 2, b + 3);
            prof_sum_ms[PS_QK_ROPE]       += dt(b + 3, b + 4);
            prof_sum_ms[PS_ATTN]          += dt(b + 4, b + 5);
            prof_sum_ms[PS_OPROJ]         += dt(b + 5, b + 6);
            prof_sum_ms[PS_NORMS_ATTN]    += dt(b + 6, b + 7);
            prof_sum_ms[PS_PREQUANT_MLP]  += dt(b + 7, b + 8);
            prof_sum_ms[PS_MLP_GU]        += dt(b + 8, b + 9);
            prof_sum_ms[PS_MLP_DOWN]      += dt(b + 9, b + 10);
            prof_sum_ms[PS_NORMS_FFN]     += dt(b + 10, b + 11);
        }
        const uint32_t tail = 1u + L * S;
        prof_sum_ms[PS_FINAL_NORM]     += dt(tail + 0, tail + 1);
        prof_sum_ms[PS_LM_HEAD]        += dt(tail + 1, tail + 2);
        prof_sum_ms[PS_SOFTCAP_ARGMAX] += dt(tail + 2, tail + 3);
        prof_gpu_total_ms += dt(0, tail + 3);
        prof_wall_total_ms += wall_ms;
        ++prof_counted;
    }

    // Activations inside c_buf
    __nv_bfloat16* d_hidden{};
    __nv_bfloat16* d_norm{};
    __nv_bfloat16* d_q{};
    __nv_bfloat16* d_k{};
    __nv_bfloat16* d_v{};
    __nv_bfloat16* d_gate{};
    __nv_bfloat16* d_attn_out{};
    __nv_bfloat16* d_proj_out{};
    __nv_bfloat16* d_mlp_gate{};
    __nv_bfloat16* d_mlp_up{};
    __nv_bfloat16* d_mlp_act{};
    float* d_logits{};
    int32_t* d_token_ids{};
    uint32_t* d_positions{};
    uint32_t* d_slot_ids{};
    VerifyRow* d_verify_rows{};
    int32_t* d_greedy_out{};
    float* d_greedy_val{};
    // Preallocated sampler buffers
    uint32_t* d_last_rows{};

    uint64_t compute_w_bytes(const safetensors::Checkpoint& ckpt) const {
        uint64_t total = 0;
        for (const auto& [name, tv] : ckpt.tensors()) {
            (void)name;
            total = align_up(total, 256);
            total += tv.nbytes;
        }
        return align_up(total, 4096);
    }

    uint64_t estimate_w_bytes() const {
#if HDLAB_ENABLE_DRAFTER
        const uint64_t assistant = draft_limit ? draft.estimate_w_bytes() : 0;
#else
        const uint64_t assistant = 0;
#endif
        if (cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
            cfg.quant_kind == qlinear::QuantKind::Fitq20) return target_w_bytes + assistant;
        const uint64_t H = cfg.hidden_size;
        const uint64_t Q = uint64_t(cfg.num_attention_heads) * cfg.head_dim;
        const uint64_t KV = uint64_t(cfg.num_key_value_heads) * cfg.head_dim;
        const uint64_t V = cfg.vocab_size;
        auto mat_bytes = [&](uint64_t n, uint64_t k) {
            if (cfg.quant_kind == qlinear::QuantKind::Bf16) return align_up(n * k * 2, 256);
            uint64_t pk = align_up(n * (k / 2), 256);
            uint64_t md = align_up(n * (k / cfg.quant_group_size) * 2, 256);
            return pk + 2 * md;
        };
        uint64_t total = 0;
        total += mat_bytes(V, H); // embed
        total += mat_bytes(V, H); // lm_head
        total += align_up(H * 2, 256); // final norm
        const uint64_t attn_layer =
            mat_bytes(Q, H) + mat_bytes(KV, H) + mat_bytes(KV, H) + mat_bytes(Q, H) + mat_bytes(H, Q) +
            4 * align_up(H * 2, 256);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const uint64_t I_l = cfg.layer_intermediate(l);
            total += attn_layer + mat_bytes(I_l, H) + mat_bytes(I_l, H) + mat_bytes(H, I_l);
        }
        return align_up(total + (16ull << 20), 1ull << 20) + assistant;
    }

    void note_allocation() {
        if (sealed) ++post_seal_allocs;
    }

    cudaError_t allocate(uint8_t** ptr, uint64_t bytes) {
        note_allocation();
        return cudaMalloc(ptr, bytes);
    }

    bool load_weights_to_gpu(std::string* err) {
        auto keep = [](std::string_view name) {
            return name == "lm_head.weight" || name.starts_with("lm_head.") ||
                   name.starts_with("model.language_model.");
        };
        safetensors::Checkpoint ckpt;
        if (!ckpt.open_dir(opts.checkpoint_dir, keep, err)) return false;

        w_bytes = compute_w_bytes(ckpt);
        if (!cuda_ok(allocate(&w_buf, w_bytes))) {
            if (err) *err = "cudaMalloc W arena failed";
            return false;
        }
        uint64_t cur = 0;
        auto upload = [&](const std::string& name, const uint8_t** out_dev_ptr, uint64_t* out_bytes = nullptr) -> bool {
            const auto* tv = ckpt.find(name);
            if (!tv) {
                if (err) *err = "missing tensor: " + name;
                return false;
            }
            cur = align_up(cur, 256);
            uint8_t* dst = w_buf + cur;
            if (!cuda_ok(cudaMemcpy(dst, tv->data, tv->nbytes, cudaMemcpyHostToDevice))) {
                if (err) *err = "cudaMemcpy failed for: " + name;
                return false;
            }
            if (out_dev_ptr) *out_dev_ptr = dst;
            if (out_bytes) *out_bytes = tv->nbytes;
            cur += tv->nbytes;
            return true;
        };

        auto check_tensor = [&](const std::string& name, safetensors::Dtype exp_dt,
                                uint64_t exp_nbytes, uint64_t d0, uint64_t d1 = 0u) -> bool {
            const auto* tv = ckpt.find(name);
            if (!tv) {
                if (err) *err = "missing tensor: " + name;
                return false;
            }
            if (tv->dtype != exp_dt || tv->nbytes != exp_nbytes) {
                if (err) *err = "unexpected dtype/size for tensor: " + name;
                return false;
            }
            if (d1 == 0u) {
                if (tv->shape.size() != 1u || uint64_t(tv->shape[0]) != d0) {
                    if (err) *err = "unexpected 1D shape for tensor: " + name;
                    return false;
                }
            } else {
                if (tv->shape.size() != 2u || uint64_t(tv->shape[0]) != d0 || uint64_t(tv->shape[1]) != d1) {
                    if (err) *err = "unexpected 2D shape for tensor: " + name;
                    return false;
                }
            }
            return true;
        };

        auto load_linear = [&](const std::string& prefix, uint32_t N, uint32_t K, qlinear::Weight& w) -> bool {
            if (cfg.quant_kind == qlinear::QuantKind::Bf16) {
                const uint64_t need = uint64_t(N) * K * 2ull;
                if (!check_tensor(prefix + ".weight", safetensors::Dtype::BF16, need, N, K)) return false;
                const uint8_t* p = nullptr;
                if (!upload(prefix + ".weight", &p)) return false;
                w.kind = qlinear::QuantKind::Bf16;
                w.bf16 = {reinterpret_cast<const uint16_t*>(p), N, K};
                return true;
            } else {
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
                const uint32_t G = cfg.quant_group_size;
                if (G == 0u || (K % 2u) != 0u || (K % G) != 0u) {
                    if (err) *err = "invalid FQ4 group geometry for: " + prefix;
                    return false;
                }
                const uint32_t ng = K / G;
                if (!check_tensor(prefix + ".weight_packed", safetensors::Dtype::U8, uint64_t(N) * (K / 2u), N, K / 2u)) return false;
                if (!check_tensor(prefix + ".weight_scale", safetensors::Dtype::BF16, uint64_t(N) * ng * 2ull, N, ng)) return false;
                if (!check_tensor(prefix + ".weight_offset", safetensors::Dtype::BF16, uint64_t(N) * ng * 2ull, N, ng)) return false;
                const uint8_t *pp = nullptr, *ps = nullptr, *po = nullptr;
                if (!upload(prefix + ".weight_packed", &pp)) return false;
                if (!upload(prefix + ".weight_scale", &ps)) return false;
                if (!upload(prefix + ".weight_offset", &po)) return false;
                w.kind = qlinear::QuantKind::FractionalQ4;
                w.fq4 = {pp, reinterpret_cast<const uint16_t*>(ps), reinterpret_cast<const uint16_t*>(po),
                         N, K, G};
                return true;
#else
                if (err) *err = "unsupported checkpoint format: " + prefix;
                return false;
#endif
            }
        };

        const uint32_t H = cfg.hidden_size;
        auto load_norm = [&](const std::string& name, const __nv_bfloat16*& dst) -> bool {
            if (!check_tensor(name, safetensors::Dtype::BF16, uint64_t(H) * 2ull, H)) return false;
            const uint8_t* p = nullptr;
            if (!upload(name, &p)) return false;
            dst = reinterpret_cast<const __nv_bfloat16*>(p);
            return true;
        };
        const uint32_t Q = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t V = cfg.vocab_size;

        if (!load_linear("model.language_model.embed_tokens", V, H, embed_w)) return false;
        if (!load_linear("lm_head", V, H, lm_head_w)) return false;
        if (!load_norm("model.language_model.norm.weight", final_norm)) return false;

        layers.resize(cfg.num_hidden_layers);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l);
            auto& lw = layers[l];
            if (!load_norm(p + ".input_layernorm.weight", lw.input_norm)) return false;
            if (!load_norm(p + ".post_attention_layernorm.weight", lw.post_attn_norm)) return false;
            if (!load_norm(p + ".pre_feedforward_layernorm.weight", lw.pre_ffn_norm)) return false;
            if (!load_norm(p + ".post_feedforward_layernorm.weight", lw.post_ffn_norm)) return false;
            if (!load_linear(p + ".self_attn.q_proj", Q, H, lw.q_proj)) return false;
            if (!load_linear(p + ".self_attn.k_proj", KV, H, lw.k_proj)) return false;
            if (!load_linear(p + ".self_attn.v_proj", KV, H, lw.v_proj)) return false;
            if (!load_linear(p + ".self_attn.gate_proj", Q, H, lw.gate_attn)) return false;
            if (!load_linear(p + ".self_attn.o_proj", H, Q, lw.o_proj)) return false;
            const uint32_t I_l = cfg.layer_intermediate(l);
            if (!load_linear(p + ".mlp.gate_proj", I_l, H, lw.mlp_gate)) return false;
            if (!load_linear(p + ".mlp.up_proj", I_l, H, lw.mlp_up)) return false;
            if (!load_linear(p + ".mlp.down_proj", H, I_l, lw.mlp_down)) return false;
        }
        return true;
    }

#ifdef HDLAB_ENABLE_QUANT_FITQ10
    bool plan_fitq10(std::string* err, bool load) {
        if (load && fitq10::init_sm80() != DispatchStatus::Ok) {
            if (err) *err = "fitq10::init_sm80 failed";
            return false;
        }
        const fitq10::Mode fmode = (opts.exec_mode == ExecMode::Strict)
            ? fitq10::Mode::Strict : fitq10::Mode::Fast;
        fitq10::ReadOptions ropt{};
        ropt.verify = fitq10::VerifyMode::Streamed;
        ropt.allow_unpinned = true;

        fitq10::Container cont;
        try {
            cont = fitq10::Container::open(opts.checkpoint_dir + "/model.fitq", ropt);
        } catch (const std::exception& e) {
            if (err) *err = std::string("FITQ10 open failed: ") + e.what();
            return false;
        }

        const fitq10::RepackOptions repack_opt{fmode, 1u, fitq10::min_strip_bytes};
        struct Slot {
            std::string name;
            enum Kind { Matrix, Norm, Embed } kind;
            qlinear::Weight* w_dst{};
            const __nv_bfloat16** norm_dst{};
            uint32_t exp_n{};
            uint32_t exp_k{};
            uint8_t var_axis{}; // 0=fixed, 1=row (gate/up), 2=col (down)
            uint64_t bytes{};
            uint8_t* dst_dev{};
            uint8_t* dst_host{};
            bool ok{false};
        };
        std::vector<Slot> slots;
        layers.assign(cfg.num_hidden_layers, LayerWeights{});
        slots.reserve(4 + size_t(cfg.num_hidden_layers) * 12);

        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t Q = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t V = cfg.vocab_size;

        auto add_mat = [&](const std::string& name, qlinear::Weight& dst, uint32_t n, uint32_t k, uint8_t var_axis = 0u) {
            slots.push_back({name, Slot::Matrix, &dst, nullptr, n, k, var_axis, 0, nullptr, nullptr, false});
        };
        auto add_norm = [&](const std::string& name, const __nv_bfloat16*& dst) {
            slots.push_back({name, Slot::Norm, nullptr, &dst, H, 1u, 0u, 0, nullptr, nullptr, false});
        };
        slots.push_back({"model.language_model.embed_tokens.weight", Slot::Embed, &embed_w, nullptr, V, H, 0u, 0, nullptr, nullptr, false});
        add_mat("lm_head.weight", lm_head_w, V, H);
        add_norm("model.language_model.norm.weight", final_norm);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l);
            auto& lw = layers[l];
            add_norm(p + ".input_layernorm.weight", lw.input_norm);
            add_norm(p + ".post_attention_layernorm.weight", lw.post_attn_norm);
            add_norm(p + ".pre_feedforward_layernorm.weight", lw.pre_ffn_norm);
            add_norm(p + ".post_feedforward_layernorm.weight", lw.post_ffn_norm);
            add_mat(p + ".self_attn.q_proj.weight", lw.q_proj, Q, H);
            add_mat(p + ".self_attn.k_proj.weight", lw.k_proj, KV, H);
            add_mat(p + ".self_attn.v_proj.weight", lw.v_proj, KV, H);
            add_mat(p + ".self_attn.gate_proj.weight", lw.gate_attn, Q, H);
            add_mat(p + ".self_attn.o_proj.weight", lw.o_proj, H, Q);
            const uint32_t I_l = cfg.layer_intermediate(l);
            const bool var_i = cfg.layer_intermediate_sizes.empty();
            add_mat(p + ".mlp.gate_proj.weight", lw.mlp_gate, I_l, H, var_i ? 1u : 0u);
            add_mat(p + ".mlp.up_proj.weight", lw.mlp_up, I_l, H, var_i ? 1u : 0u);
            add_mat(p + ".mlp.down_proj.weight", lw.mlp_down, H, I_l, var_i ? 2u : 0u);
        }

        // Plan exact GPU W size (and host RAM embed size if use_host_embed)
        std::unordered_map<std::string, Slot*> by_name;
        by_name.reserve(slots.size() * 2);
        uint64_t gpu_cur = 0;
        uint64_t host_embed_bytes = 0;
        try {
            for (auto& sl : slots) {
                auto it = cont.tensors.find(sl.name);
                if (it == cont.tensors.end()) {
                    if (err) *err = "FITQ10 missing tensor: " + sl.name;
                    return false;
                }
                const auto& t = it->second;
                if (sl.kind == Slot::Matrix) {
                    if (t.shape.size() != 2u) {
                        if (err) *err = "FITQ10 matrix is not 2D: " + sl.name;
                        return false;
                    }
                    const uint64_t rows = t.shape[0], cols = t.shape[1];
                    if (sl.var_axis == 1u) {
                        if (!(cols == H && rows > 0 && rows <= I && (rows % 16u) == 0u)) {
                            if (err) *err = "FITQ10 unexpected MLP gate/up shape: " + sl.name;
                            return false;
                        }
                    } else if (sl.var_axis == 2u) {
                        if (!(rows == H && cols > 0 && cols <= I && (cols % 16u) == 0u)) {
                            if (err) *err = "FITQ10 unexpected MLP down shape: " + sl.name;
                            return false;
                        }
                    } else if (rows != sl.exp_n || cols != sl.exp_k) {
                        if (err) *err = "FITQ10 unexpected matrix shape: " + sl.name;
                        return false;
                    }
                    if (sl.name != "lm_head.weight" && !fitq10::sm80::stream_code(t.code)) {
                        main_needs_f32_out = true;
                    }
                    const auto plan = cont.sm80_plan(sl.name, repack_opt);
                    sl.bytes = plan.bytes();
                    gpu_cur = align_up(gpu_cur, 256);
                    sl.dst_dev = reinterpret_cast<uint8_t*>(gpu_cur); // offset temporarily
                    gpu_cur += sl.bytes;
                } else if (sl.kind == Slot::Norm) {
                    if (t.format != QuantFormatId::Exact || t.dtype != "BF16") {
                        if (err) *err = "FITQ10 norm is not exact BF16: " + sl.name;
                        return false;
                    }
                    sl.bytes = t.parts.at("data").byte_size();
                    if (t.shape.size() != 1u || t.shape[0] != H || sl.bytes != uint64_t(H) * 2ull) {
                        if (err) *err = "FITQ10 unexpected norm shape/size: " + sl.name;
                        return false;
                    }
                    gpu_cur = align_up(gpu_cur, 256);
                    sl.dst_dev = reinterpret_cast<uint8_t*>(gpu_cur);
                    gpu_cur += sl.bytes;
                } else {
                    if (t.format != QuantFormatId::Exact || t.dtype != "BF16") {
                        if (err) *err = "FITQ10 embed_tokens is not exact BF16";
                        return false;
                    }
                    sl.bytes = t.parts.at("data").byte_size();
                    if (t.shape.size() != 2u || t.shape[0] != V || t.shape[1] != H ||
                        sl.bytes != uint64_t(V) * H * 2ull) {
                        if (err) *err = "FITQ10 unexpected embed_tokens shape/size";
                        return false;
                    }
                    host_embed_bytes = sl.bytes;
                    if (!use_host_embed) {
                        gpu_cur = align_up(gpu_cur, 256);
                        sl.dst_dev = reinterpret_cast<uint8_t*>(gpu_cur);
                        gpu_cur += sl.bytes;
                    }
                }
                by_name.emplace(sl.name, &sl);
            }
        } catch (const std::exception& e) {
            if (err) *err = std::string("FITQ10 plan failed: ") + e.what();
            return false;
        }

        const uint64_t planned = align_up(gpu_cur, 4096);
        if (load && target_w_bytes && target_w_bytes != planned) {
            if (err) *err = "FITQ10 weight size changed after probe";
            return false;
        }
        target_w_bytes = planned;
        w_bytes = planned;
#ifdef HDLAB_ENABLE_VISION
        if (load) w_bytes += vision_w;
#endif
        // Probe uses exactly the same signed, aligned SM80 layout as init.
        if (!load) return true;
        if (!cuda_ok(allocate(&w_buf, w_bytes))) {
            if (err) *err = "cudaMalloc W arena failed for FITQ10";
            return false;
        }
        if (const char* pv = std::getenv("HDLAB_GLIMMER_PROFILE")) {
            prof_enabled = (std::strcmp(pv, "1") == 0);
        }
        if (prof_enabled) {
            prof_recs.resize(kMaxProfRec);
            for (auto& r : prof_recs) {
                cudaEventCreate(&r.a);
                cudaEventCreate(&r.b);
                r.dst = nullptr;
            }
        }

        // Only h_embed_stage needs to be pinned for DMA.
        free_host_embeddings();
        if (use_host_embed) {
#ifdef _WIN32
            h_tok_embeddings = static_cast<uint8_t*>(_aligned_malloc(host_embed_bytes, 64));
#else
            h_tok_embeddings = static_cast<uint8_t*>(std::aligned_alloc(64, align_up(host_embed_bytes, 64)));
#endif
            if (!h_tok_embeddings) {
                if (err) *err = "host embedding allocation failed";
                return false;
            }
        }
        for (auto& sl : slots) {
            if (sl.kind == Slot::Embed && use_host_embed) {
                sl.dst_host = h_tok_embeddings;
            } else {
                sl.dst_dev = w_buf + reinterpret_cast<uintptr_t>(sl.dst_dev);
            }
        }

        auto session = cont.prepare_stream([&](std::string_view name, const fitq10::Tensor&) {
            fitq10::Container::StreamPlan sp{};
            auto it = by_name.find(std::string(name));
            if (it == by_name.end()) {
                sp.action = fitq10::Container::StreamAction::VerifyOnly;
                return sp;
            }
            Slot* sl = it->second;
            sp.user = sl;
            if (sl->kind == Slot::Matrix) {
                sp.action = fitq10::Container::StreamAction::RepackSm80;
                sp.repack_options = repack_opt;
            } else {
                sp.action = fitq10::Container::StreamAction::StreamRaw;
                sp.check_exact_finite = true;
            }
            return sp;
        }, 8);

        std::mutex copy_mu, err_mu;
        std::atomic<bool> failed{false};
        std::exception_ptr worker_err;
        // Best-effort temporary pinned staging slab (RLIMIT_MEMLOCK-safe fallback to pageable H2D).
        constexpr size_t kStageBytes = 16u << 20;
        uint8_t* h_stage = nullptr;
        if (cudaHostAlloc(&h_stage, kStageBytes, cudaHostAllocDefault) != cudaSuccess) {
            h_stage = nullptr;
            (void)cudaGetLastError();
        }
        struct StageGuard {
            uint8_t*& p;
            ~StageGuard() { if (p) { cudaFreeHost(p); p = nullptr; } }
        } stage_guard{h_stage};

        unsigned num_workers = std::clamp(std::thread::hardware_concurrency(), 2u, 8u);
        if (const char* env_t = std::getenv("HDLAB_LOAD_THREADS")) {
            const long parsed = std::strtol(env_t, nullptr, 10);
            if (parsed >= 1 && parsed <= 16) num_workers = static_cast<unsigned>(parsed);
        }

        auto run_one = [&]() {
            if (!cuda_ok(cudaSetDevice(device))) {
                failed.store(true, std::memory_order_release);
                return;
            }
            try {
                fitq10::Container::StreamScratch scratch;
                cont.run_stream_worker(
                    *session, scratch,
                    [&](void* user, uint64_t rel_off, fitq10::Bytes b) -> bool {
                        auto* sl = static_cast<Slot*>(user);
                        if (rel_off + b.size() > sl->bytes) return false;
                        if (sl->dst_host) {
                            std::memcpy(sl->dst_host + rel_off, b.data(), b.size());
                            sl->ok = true;
                            return true;
                        }
                        std::lock_guard<std::mutex> lk(copy_mu);
                        if (h_stage) {
                            size_t off = 0;
                            while (off < b.size()) {
                                const size_t n = std::min(kStageBytes, b.size() - off);
                                std::memcpy(h_stage, b.data() + off, n);
                                if (!cuda_ok(cudaMemcpyAsync(sl->dst_dev + rel_off + off, h_stage, n,
                                                             cudaMemcpyHostToDevice, stream)) ||
                                    !cuda_ok(cudaStreamSynchronize(stream))) {
                                    return false;
                                }
                                off += n;
                            }
                        } else {
                            if (!cuda_ok(cudaMemcpyAsync(sl->dst_dev + rel_off, b.data(), b.size(),
                                                         cudaMemcpyHostToDevice, stream)) ||
                                !cuda_ok(cudaStreamSynchronize(stream))) {
                                return false;
                            }
                        }
                        sl->ok = true;
                        return true;
                    },
                    [&](void* user, const fitq10::Sm80Weight& plan) {
                        auto* sl = static_cast<Slot*>(user);
                        sl->w_dst->kind = qlinear::QuantKind::Fitq10;
                        sl->w_dst->fitq.w = plan;
                        sl->w_dst->fitq.w.data = sl->dst_dev;
                        sl->ok = true;
                    },
                    &failed);
            } catch (...) {
                failed.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> lk(err_mu);
                if (!worker_err) worker_err = std::current_exception();
            }
        };

        try {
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
                throw std::runtime_error("FITQ10 worker copy failed");
            cont.finalize_stream(num_workers);
        } catch (const std::exception& e) {
            if (err) *err = std::string("FITQ10 stream load failed: ") + e.what();
            return false;
        }

        for (const auto& sl : slots) {
            if (!sl.ok) {
                if (err) *err = "FITQ10 tensor not loaded: " + sl.name;
                return false;
            }
            if (sl.kind == Slot::Norm) {
                *sl.norm_dst = reinterpret_cast<const __nv_bfloat16*>(sl.dst_dev);
            } else if (sl.kind == Slot::Embed) {
                embed_w.kind = qlinear::QuantKind::Bf16;
                embed_w.bf16 = {sl.dst_host ? nullptr : reinterpret_cast<const uint16_t*>(sl.dst_dev),
                                cfg.vocab_size, cfg.hidden_size};
            }
        }
        return true;
    }
#endif // HDLAB_ENABLE_QUANT_FITQ10

#ifdef HDLAB_ENABLE_QUANT_FITQ20
    bool plan_fitq20(std::string* err, bool load) {
        if (load && fitq20::init_gpu() != DispatchStatus::Ok) {
            if (err) *err = "fitq20::init_gpu failed";
            return false;
        }
        fitq20::ReadOptions ropt{};
        ropt.verify = load ? fitq20::VerifyMode::Immediate : fitq20::VerifyMode::Lazy;
        ropt.verify_threads = 8;
        if (load && !target_weights_sha256.empty()) ropt.trusted_weights_sha256 = target_weights_sha256;

        fitq20::Container cont;
        try {
            cont = fitq20::Container::open(opts.checkpoint_dir, ropt);
        } catch (const std::exception& e) {
            if (err) *err = std::string("FITQ20 open failed: ") + e.what();
            return false;
        }
        if (load && !target_signature.empty() && cont.signature != target_signature) {
            if (err) *err = "FITQ20 checkpoint manifest changed between probe and init";
            return false;
        }
        std::string cur_model_type, cur_config_sha256;
        ModelConfig::Val meta_v;
        if (!ModelConfig::parse_config(cont.meta_json, meta_v) || meta_v.kind != ModelConfig::Val::Obj) {
            if (err) *err = "invalid FITQ20 target metadata JSON";
            return false;
        }
        if (const auto* mv = meta_v.get("model")) {
            if (mv->kind != ModelConfig::Val::Obj) {
                if (err) *err = "invalid FITQ20 target meta.model";
                return false;
            }
            if (const auto* mt = mv->get("model_type"); mt && mt->kind != ModelConfig::Val::Null) {
                if (mt->kind != ModelConfig::Val::Str || mt->s.empty()) {
                    if (err) *err = "invalid FITQ20 target meta.model.model_type";
                    return false;
                }
                cur_model_type = mt->s;
            }
            if (const auto* cs = mv->get("config_sha256"); cs && cs->kind != ModelConfig::Val::Null) {
                if (cs->kind != ModelConfig::Val::Str || cs->s.empty()) {
                    if (err) *err = "invalid FITQ20 target meta.model.config_sha256";
                    return false;
                }
                cur_config_sha256 = cs->s;
            }
        }
        target_weights_sha256 = cont.weights_sha256;
        target_signature = cont.signature;
        target_model_type = std::move(cur_model_type);
        target_config_sha256 = std::move(cur_config_sha256);

        const std::string pfx = cont.find_tensor("model.language_model.embed_tokens.weight")
            ? "model.language_model." : "model.";

        struct Slot {
            std::string name;
            enum Kind { Matrix, Norm, Embed } kind;
            qlinear::Weight* w_dst{};
            const __nv_bfloat16** norm_dst{};
            uint32_t exp_n{};
            uint32_t exp_k{};
            uint8_t var_axis{}; // 0=fixed, 1=row (gate/up), 2=col (down)
            uint64_t bytes{};
            uint64_t off_dev{};
            fitq20::StagePlan stage{};
        };
        std::vector<Slot> slots;
        layers.assign(cfg.num_hidden_layers, LayerWeights{});
        slots.reserve(4 + size_t(cfg.num_hidden_layers) * 12);

        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t Q = cfg.num_attention_heads * cfg.head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t V = cfg.vocab_size;

        auto add_mat = [&](const std::string& name, qlinear::Weight& dst, uint32_t n, uint32_t k, uint8_t var_axis = 0u) {
            slots.push_back({name, Slot::Matrix, &dst, nullptr, n, k, var_axis, 0, 0, {}});
        };
        auto add_norm = [&](const std::string& name, const __nv_bfloat16*& dst) {
            slots.push_back({name, Slot::Norm, nullptr, &dst, H, 1u, 0u, 0, 0, {}});
        };
        slots.push_back({pfx + "embed_tokens.weight", Slot::Embed, &embed_w, nullptr, V, H, 0u, 0, 0, {}});
        add_mat("lm_head.weight", lm_head_w, V, H);
        add_norm(pfx + "norm.weight", final_norm);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = pfx + "layers." + std::to_string(l);
            auto& lw = layers[l];
            add_norm(p + ".input_layernorm.weight", lw.input_norm);
            add_norm(p + ".post_attention_layernorm.weight", lw.post_attn_norm);
            add_norm(p + ".pre_feedforward_layernorm.weight", lw.pre_ffn_norm);
            add_norm(p + ".post_feedforward_layernorm.weight", lw.post_ffn_norm);
            add_mat(p + ".self_attn.q_proj.weight", lw.q_proj, Q, H);
            add_mat(p + ".self_attn.k_proj.weight", lw.k_proj, KV, H);
            add_mat(p + ".self_attn.v_proj.weight", lw.v_proj, KV, H);
            add_mat(p + ".self_attn.gate_proj.weight", lw.gate_attn, Q, H);
            add_mat(p + ".self_attn.o_proj.weight", lw.o_proj, H, Q);
            const uint32_t I_l = cfg.layer_intermediate(l);
            const bool var_i = cfg.layer_intermediate_sizes.empty();
            add_mat(p + ".mlp.gate_proj.weight", lw.mlp_gate, I_l, H, var_i ? 1u : 0u);
            add_mat(p + ".mlp.up_proj.weight", lw.mlp_up, I_l, H, var_i ? 1u : 0u);
            add_mat(p + ".mlp.down_proj.weight", lw.mlp_down, H, I_l, var_i ? 2u : 0u);
        }

        // Plan unique sign bitmasks + weight layout deterministically (identical on probe & init).
        std::map<std::string, uint64_t> sign_offs;
        uint64_t gpu_cur = 0;
        uint64_t host_embed_bytes = 0;
        try {
            for (auto& sl : slots) {
                const auto* tp = cont.find_tensor(sl.name);
                if (!tp) {
                    if (err) *err = "FITQ20 missing tensor: " + sl.name;
                    return false;
                }
                const auto& t = *tp;
                if (sl.kind == Slot::Matrix) {
                    if (t.shape.size() != 2u) {
                        if (err) *err = "FITQ20 matrix is not 2D: " + sl.name;
                        return false;
                    }
                    const uint64_t rows = t.shape[0], cols = t.shape[1];
                    if (sl.var_axis != 0u) {
                        const bool ok_shape = (sl.var_axis == 2u)
                            ? (rows == H && cols > 0 && cols <= I && (cols % 16u) == 0u)
                            : (cols == H && rows > 0 && rows <= I && (rows % 16u) == 0u);
                        if (!ok_shape) {
                            if (err) *err = "FITQ20 unexpected MLP shape: " + sl.name;
                            return false;
                        }
                    } else if (rows != sl.exp_n || cols != sl.exp_k) {
                        if (err) *err = "FITQ20 unexpected matrix shape: " + sl.name;
                        return false;
                    }
                    if (t.kind == fitq20::Kind::Packed || t.kind == fitq20::Kind::Plain8) {
                        if (t.rot_in > 8192u || t.rot_out > 8192u) {
                            if (err) *err = "FITQ20 rot_in/rot_out > 8192 unsupported: " + sl.name;
                            return false;
                        }
                        if (t.rot_in > 1u) {
                            const uint32_t b_a8 = fitq20::resolve_a8_block_size(static_cast<uint32_t>(cols), cont.a8_block_size);
                            const bool whole = (b_a8 == cols);
                            if (b_a8 < 16u || (b_a8 % 16u) != 0u || b_a8 > 131072u || (cols % b_a8) != 0u ||
                                (!whole && (((b_a8 & (b_a8 - 1u)) != 0u) || b_a8 > 8192u))) {
                                if (err) *err = "FITQ20 unsupported a8_block_size for: " + sl.name;
                                return false;
                            }
                        }
                        if (sl.name != "lm_head.weight" && t.rot_out > 128u) {
                            main_needs_f32_out = true;
                        }
                        if (t.rot_in > 1u && !sign_offs.count(t.sign_in)) {
                            const auto& st = cont.tensor(t.sign_in);
                            if (st.kind != fitq20::Kind::Signs) {
                                if (err) *err = "FITQ20 sign_in is not Signs: " + t.sign_in;
                                return false;
                            }
                            gpu_cur = align_up(gpu_cur, 256);
                            sign_offs.emplace(t.sign_in, gpu_cur);
                            gpu_cur += st.part("bits").nbytes;
                        }
                        sl.stage = fitq20::plan_weight_stage(t);
                        sl.bytes = sl.stage.total_bytes;
                        gpu_cur = align_up(gpu_cur, 256);
                        sl.off_dev = gpu_cur;
                        gpu_cur += sl.bytes;
                    } else if (t.kind == fitq20::Kind::Exact && t.dtype == "BF16") {
                        sl.bytes = t.part("data").nbytes;
                        gpu_cur = align_up(gpu_cur, 256);
                        sl.off_dev = gpu_cur;
                        gpu_cur += sl.bytes;
                    } else {
                        if (err) *err = "FITQ20 unsupported matrix storage kind: " + sl.name;
                        return false;
                    }
                } else if (sl.kind == Slot::Norm) {
                    if (t.kind != fitq20::Kind::Exact || t.dtype != "BF16" ||
                        t.shape.size() != 1u || t.shape[0] != H) {
                        if (err) *err = "FITQ20 norm is not exact BF16[H]: " + sl.name;
                        return false;
                    }
                    sl.bytes = t.part("data").nbytes;
                    gpu_cur = align_up(gpu_cur, 256);
                    sl.off_dev = gpu_cur;
                    gpu_cur += sl.bytes;
                } else {
                    if (t.shape.size() != 2u || t.shape[0] != V || t.shape[1] != H) {
                        if (err) *err = "FITQ20 embed_tokens shape mismatch";
                        return false;
                    }
                    if (t.kind != fitq20::Kind::Exact && t.kind != fitq20::Kind::Int8Row &&
                        t.kind != fitq20::Kind::PackedRow) {
                        if (err) *err = "FITQ20 unsupported embed_tokens storage kind";
                        return false;
                    }
                    if (t.kind == fitq20::Kind::Exact && t.dtype != "BF16") {
                        if (err) *err = "FITQ20 exact embed_tokens must be BF16";
                        return false;
                    }
                    sl.bytes = uint64_t(V) * H * sizeof(uint16_t);
                    host_embed_bytes = sl.bytes;
                    if (!use_host_embed) {
                        gpu_cur = align_up(gpu_cur, 256);
                        sl.off_dev = gpu_cur;
                        gpu_cur += sl.bytes;
                    }
                }
            }
        } catch (const std::exception& e) {
            if (err) *err = std::string("FITQ20 plan failed: ") + e.what();
            return false;
        }

        const uint64_t planned = align_up(gpu_cur, 4096);
        if (load && target_w_bytes && target_w_bytes != planned) {
            if (err) *err = "FITQ20 weight size changed after probe";
            return false;
        }
        target_w_bytes = planned;
        w_bytes = planned;
        if (!load) return true;
#ifdef HDLAB_ENABLE_VISION
        w_bytes += vision_w;
#endif

        if (!cuda_ok(allocate(&w_buf, w_bytes))) {
            if (err) *err = "cudaMalloc W arena failed for FITQ20";
            return false;
        }
        if (const char* pv = std::getenv("HDLAB_GLIMMER_PROFILE")) {
            prof_enabled = (std::strcmp(pv, "1") == 0);
        }
        if (prof_enabled) {
            prof_recs.resize(kMaxProfRec);
            for (auto& r : prof_recs) {
                cudaEventCreate(&r.a);
                cudaEventCreate(&r.b);
                r.dst = nullptr;
            }
        }

        free_host_embeddings();
        if (use_host_embed) {
#ifdef _WIN32
            h_tok_embeddings = static_cast<uint8_t*>(_aligned_malloc(host_embed_bytes, 64));
#else
            h_tok_embeddings = static_cast<uint8_t*>(std::aligned_alloc(64, align_up(host_embed_bytes, 64)));
#endif
            if (!h_tok_embeddings) {
                if (err) *err = "host embedding allocation failed";
                return false;
            }
        }

        auto h2d = [&](uint8_t* dst, const void* src, size_t nbytes) -> bool {
            return nbytes == 0u || cuda_ok(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
        };

        std::unordered_map<std::string, const uint32_t*> sign_ptrs;
        sign_ptrs.reserve(sign_offs.size() * 2 + 1);
        for (const auto& [sname, off] : sign_offs) {
            const auto& bits = cont.tensor(sname).part("bits");
            if (!h2d(w_buf + off, bits.ptr, bits.nbytes)) {
                if (err) *err = "FITQ20 sign upload failed: " + sname;
                return false;
            }
            sign_ptrs.emplace(sname, reinterpret_cast<const uint32_t*>(w_buf + off));
        }

        auto f32_to_bf16_host = [](float x) -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &x, sizeof(bits));
            if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
            const uint32_t lsb = (bits >> 16) & 1u;
            return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
        };

        const char* no_repack_env = std::getenv("HDLAB_FITQ20_NO_REPACK");
        const bool enable_sm80_repack = !(no_repack_env && no_repack_env[0] == '1');
        // Bounded 32 MiB transient GPU staging buffer for K-strip / N-strip SM80 repacking
        // (allocated during init before KV pool & seal, freed immediately on scope exit -> 0 extra steady-state VRAM!).
        struct TransientStage {
            uint8_t* ptr{};
            uint64_t bytes{};
            cudaStream_t st{};
            ~TransientStage() {
                if (ptr) {
                    if (st) cudaStreamSynchronize(st);
                    cudaFree(ptr);
                }
            }
        } repack_stage{nullptr, 0ull, stream};
        if (enable_sm80_repack) {
            constexpr uint64_t kStageBytes = 32ull << 20;
            if (cuda_ok(cudaMalloc(reinterpret_cast<void**>(&repack_stage.ptr), kStageBytes))) {
                repack_stage.bytes = kStageBytes;
            }
        }

        for (const auto& sl : slots) {
            const auto& t = cont.tensor(sl.name);
            uint8_t* dst = w_buf + sl.off_dev;
            if (sl.kind == Slot::Matrix) {
                if (t.kind == fitq20::Kind::Packed || t.kind == fitq20::Kind::Plain8) {
                    const auto& data_part = (t.kind == fitq20::Kind::Packed) ? t.part("streams") : t.part("u8");
                    const auto& srow_part = t.part("s_row");
                    fitq20::Fitq20Weight fw{};
                    fw.data = dst + sl.stage.data_off;
                    fw.s_row = reinterpret_cast<const float*>(dst + sl.stage.s_row_off);
                    fw.sign_in = (t.rot_in > 1u) ? sign_ptrs.at(t.sign_in) : nullptr;
                    fw.rows = static_cast<uint32_t>(t.shape[0]);
                    fw.cols = static_cast<uint32_t>(t.shape[1]);
                    fw.code = (t.kind == fitq20::Kind::Plain8) ? fitq20::Code::plain8 : t.code;
                    fw.unit = (t.kind == fitq20::Kind::Plain8) ? 1.0f : t.unit;
                    fw.rot_in = t.rot_in;
                    fw.rot_out = t.rot_out;
                    fw.a8_block_size = (t.rot_in == 1u)
                        ? 0u
                        : fitq20::resolve_a8_block_size(fw.cols, cont.a8_block_size);

                    const bool do_repack = enable_sm80_repack && repack_stage.ptr != nullptr &&
                                           fw.rot_in > 1u && fw.a8_block_size == 128u &&
                                           fitq20::can_repack_sm80(fw.code, fw.rows, fw.cols);
                    if (do_repack) {
                        if (t.kind == fitq20::Kind::Packed) {
                            const uint32_t k_chunks = fw.cols >> 6;
                            const uint64_t bytes_per_kc = 4ull * (fw.rows >> 4) * fitq20::tile_words(fw.code) * 4ull;
                            const uint32_t max_kc = static_cast<uint32_t>(repack_stage.bytes / bytes_per_kc);
                            if (max_kc > 0u) {
                                for (uint32_t kc = 0u; kc < k_chunks; kc += max_kc) {
                                    const uint32_t cnt = std::min(max_kc, k_chunks - kc);
                                    const uint64_t sb = uint64_t(cnt) * bytes_per_kc;
                                    if (!h2d(repack_stage.ptr, data_part.ptr + uint64_t(kc) * bytes_per_kc, sb) ||
                                        fitq20::repack_packed_kstrip_sm80(repack_stage.ptr, dst + sl.stage.data_off,
                                                                          fw.code, fw.rows, fw.cols, kc, cnt, stream) != DispatchStatus::Ok) {
                                        if (err) *err = "FITQ20 SM80 K-strip repack failed: " + sl.name;
                                        return false;
                                    }
                                }
                                fw.layout = 1u;
                            }
                        } else {
                            const uint32_t n_chunks = (fw.rows + 127u) >> 7;
                            const uint64_t bytes_per_nc = 128ull * fw.cols;
                            const uint32_t max_nc = static_cast<uint32_t>(repack_stage.bytes / bytes_per_nc);
                            if (max_nc > 0u) {
                                for (uint32_t nc = 0u; nc < n_chunks; nc += max_nc) {
                                    const uint32_t cnt = std::min(max_nc, n_chunks - nc);
                                    const uint32_t rows_strip = std::min(fw.rows - nc * 128u, cnt * 128u);
                                    const uint64_t sb = uint64_t(rows_strip) * fw.cols;
                                    if (!h2d(repack_stage.ptr, data_part.ptr + uint64_t(nc) * bytes_per_nc, sb) ||
                                        fitq20::repack_plain8_nstrip_sm80(repack_stage.ptr, dst + sl.stage.data_off,
                                                                          fw.rows, fw.cols, nc, cnt, stream) != DispatchStatus::Ok) {
                                        if (err) *err = "FITQ20 SM80 plain8 repack failed: " + sl.name;
                                        return false;
                                    }
                                }
                                fw.layout = 1u;
                            }
                        }
                    }
                    if (fw.layout == 0u) {
                        if (!h2d(dst + sl.stage.data_off, data_part.ptr, sl.stage.data_bytes)) {
                            if (err) *err = "FITQ20 matrix upload failed: " + sl.name;
                            return false;
                        }
                    }
                    if (!h2d(dst + sl.stage.s_row_off, srow_part.ptr, sl.stage.s_row_bytes)) {
                        if (err) *err = "FITQ20 s_row upload failed: " + sl.name;
                        return false;
                    }
                    const uint32_t* out_s_ptr = nullptr;
                    if (t.rot_out > 1u) {
                        const auto& os_part = t.part("out_signs");
                        if (!h2d(dst + sl.stage.out_signs_off, os_part.ptr, sl.stage.out_signs_bytes)) {
                            if (err) *err = "FITQ20 out_signs upload failed: " + sl.name;
                            return false;
                        }
                        out_s_ptr = reinterpret_cast<const uint32_t*>(dst + sl.stage.out_signs_off);
                    }
                    fw.out_signs = out_s_ptr;
                    if (!fw.valid()) {
                        if (err) *err = "FITQ20 invalid weight descriptor: " + sl.name;
                        return false;
                    }
                    sl.w_dst->kind = qlinear::QuantKind::Fitq20;
                    sl.w_dst->fitq20.w = fw;
                } else {
                    const auto& dp = t.part("data");
                    if (!h2d(dst, dp.ptr, dp.nbytes)) {
                        if (err) *err = "FITQ20 BF16 matrix upload failed: " + sl.name;
                        return false;
                    }
                    sl.w_dst->kind = qlinear::QuantKind::Bf16;
                    sl.w_dst->bf16 = {reinterpret_cast<const uint16_t*>(dst),
                                      static_cast<uint32_t>(t.shape[0]), static_cast<uint32_t>(t.shape[1])};
                }
            } else if (sl.kind == Slot::Norm) {
                const auto& dp = t.part("data");
                if (!h2d(dst, dp.ptr, dp.nbytes)) {
                    if (err) *err = "FITQ20 norm upload failed: " + sl.name;
                    return false;
                }
                *sl.norm_dst = reinterpret_cast<const __nv_bfloat16*>(dst);
            } else {
                if (t.kind == fitq20::Kind::Exact) {
                    const auto& dp = t.part("data");
                    if (use_host_embed) {
                        std::memcpy(h_tok_embeddings, dp.ptr, dp.nbytes);
                    } else if (!h2d(dst, dp.ptr, dp.nbytes)) {
                        if (err) *err = "FITQ20 embed upload failed";
                        return false;
                    }
                } else {
                    std::vector<float> dec_f32;
                    try {
                        cont.decode_tensor_f32(sl.name, dec_f32);
                    } catch (const std::exception& e) {
                        if (err) *err = std::string("FITQ20 embed decode failed: ") + e.what();
                        return false;
                    }
                    if (use_host_embed) {
                        auto* out_h = reinterpret_cast<uint16_t*>(h_tok_embeddings);
                        for (size_t i = 0; i < dec_f32.size(); ++i) out_h[i] = f32_to_bf16_host(dec_f32[i]);
                    } else {
                        std::vector<uint16_t> tmp(dec_f32.size());
                        for (size_t i = 0; i < dec_f32.size(); ++i) tmp[i] = f32_to_bf16_host(dec_f32[i]);
                        if (!cuda_ok(cudaMemcpy(dst, tmp.data(), tmp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice))) {
                            if (err) *err = "FITQ20 decoded embed upload failed";
                            return false;
                        }
                    }
                }
                embed_w.kind = qlinear::QuantKind::Bf16;
                embed_w.bf16 = {use_host_embed ? nullptr : reinterpret_cast<const uint16_t*>(dst), V, H};
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(stream))) {
            if (err) *err = "FITQ20 weight upload sync failed";
            return false;
        }
        return true;
    }
#endif // HDLAB_ENABLE_QUANT_FITQ20

    bool allocate_arenas(const ArenaConfigC& ac, std::string* err) {
        const bool is_fitq10 = cfg.quant_kind == qlinear::QuantKind::Fitq10;
        const bool is_fitq20 = cfg.quant_kind == qlinear::QuantKind::Fitq20;
        const bool is_fitq = is_fitq10 || is_fitq20;
        if (is_fitq && !qlinear::configure_kernels(
                bf16_lin::bf16_embed_lookup_kernel,
                rht_attention_kernel<true, true, float>, rht_attention_kernel<false, true, float>,
                fitq_kernels::rmsnorm_centered_kernel<false, float>,
                fitq_kernels::rmsnorm_centered_kernel<true, __nv_bfloat16>,
                fitq_kernels::rmsnorm_post_res_pre_kernel<float>, fitq_kernels::rmsnorm_standard_kernel<float>,
                fitq_kernels::decode_res_prenorm_kernel<false>,
                fitq_kernels::split_attention_kernel,
                fitq_kernels::merge_attention_kernel, fitq_kernels::gqa_attn_gated_kernel<float>,
                fitq_kernels::gqa_attn_gated_tc16_kernel<float>, fitq_kernels::swiglu_kernel<float>,
                rht_attention_kernel<true, false, float>, rht_attention_kernel<false, false, float>,
                rht_grouped_kernel<true, true, float>, rht_grouped_kernel<false, true, float>,
                rht_grouped_kernel<true, false, float>, rht_grouped_kernel<false, false, float>,
                merge_rht_single_kernel<float>, merge_rht_kernel<float>, gqa_attn_prefill_tc_kernel<true, float>)) {
            if (err) *err = "failed to configure FITQ kernels";
            return false;
        }
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (is_fitq10 && !qlinear::configure_kernels(
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
#if HDLAB_ENABLE_DRAFTER
                dflash2::dflash2_qkv_kernel,
#endif
#endif
                fitq10_lin::bf16_to_f32_vec_kernel, fitq10_lin::f32_to_bf16_vec_kernel,
                fitq_kernels::decode_res_prenorm_kernel<true>)) {
            if (err) *err = "failed to configure FITQ10 kernels";
            return false;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (is_fitq20 && !qlinear::configure_kernels(
                fitq_kernels::decode_res_prenorm_fitq20_kernel)) {
            if (err) *err = "failed to configure FITQ20 kernels";
            return false;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (is_fitq20 && (!qlinear::configure_kernels(fitq_kernels::decode_res_prenorm_fitq20_kernel,
                                                      fitq_kernels::f32_to_bf16_vec_kernel) ||
                          !qlinear::configure_linear_output<float>() ||
                          !qlinear::configure_linear_output<__nv_bfloat16>())) {
            if (err) *err = "failed to configure FITQ20 kernels";
            return false;
        }
#endif
        if ((!is_fitq && !qlinear::configure_linear_kernels()) || !qlinear::configure_kernels(
                rmsnorm_weightless_kernel, rmsnorm_centered_kernel<true>, rmsnorm_centered_kernel<false>,
                rmsnorm_centered_res_prenorm_kernel,
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
                rmsnorm_centered_prequant_kernel, rmsnorm_centered_res_prenorm_prequant_kernel,
                decode_res_prenorm_kernel<true>,
#endif
                rmsnorm_standard_indexed_kernel, decode_res_prenorm_kernel<false>,
                qk_norm_rope_store_kv_kernel<true>, qk_norm_rope_store_kv_kernel<false>,
                gqa_attn_gated_kernel<true, false>, gqa_attn_gated_kernel<false, false>,
                gqa_attn_gated_kernel<true, true>, gqa_attn_gated_kernel<false, true>, merge_attention_kernel,
                qk_norm_rope_store_kv_kernel<true, true>, qk_norm_rope_store_kv_kernel<false, true>,
                rht_attention_kernel<true, false, __nv_bfloat16>, rht_attention_kernel<false, false, __nv_bfloat16>,
                rht_attention_kernel<true, true, __nv_bfloat16>, rht_attention_kernel<false, true, __nv_bfloat16>,
                rht_grouped_kernel<true, true, __nv_bfloat16>, rht_grouped_kernel<false, true, __nv_bfloat16>,
                rht_grouped_kernel<true, false, __nv_bfloat16>, rht_grouped_kernel<false, false, __nv_bfloat16>,
                rht_verify4_kernel, rht_verify_tc_kernel<4u>, rht_verify_tc_kernel<8u>,
                rht_attention_kernel<true, true, float, false, false, true>,
                rht_attention_kernel<true, true, __nv_bfloat16, false, false, true>,
                rht_single_kernel, merge_rht_single_kernel<__nv_bfloat16>,
                merge_rht_kernel<__nv_bfloat16>, gqa_attn_prefill_tc_kernel<true>,
                gqa_attn_prefill_tc_kernel<false>, swiglu_kernel, logit_softcap_kernel, argmax_f32_batched_kernel,
#if HDLAB_ENABLE_DRAFTER
                dflash2::dflash2_res_add_kernel, dflash2::dflash2_grouped_conv_kernel<false>,
                dflash2::dflash2_grouped_conv_kernel<true>,
                scatter_counts, dflash2::gather_context, dflash2::compact_taps_inplace,
                compact_tree_kv_kernel<true>, compact_tree_kv_kernel<false>,
                dflash2::dflash2_ctx_store_kv_batched_kernel<true, false>,
                dflash2::dflash2_ctx_store_kv_batched_kernel<false, false>,
                dflash2::dflash2_ctx_store_kv_batched_kernel<true, true>,
                dflash2::dflash2_ctx_store_kv_batched_kernel<false, true>,
#else
                scatter_counts,
#endif
                rht_attention_kernel<false, false, __nv_bfloat16, true>,
#if HDLAB_ENABLE_DRAFTER
                rht_attention_kernel<false, false, __nv_bfloat16, true, true>,
                dflash2::dflash2_qk_norm_rope_kernel<false>, dflash2::dflash2_qk_norm_rope_kernel<true>,
                dflash2::dflash2_attn_kernel<false>, dflash2::dflash2_attn_kernel<true>, dflash2::dflash2_capture_tap_kernel,
                dflash2::dflash2_topk_kernel, dflash2::dflash2_topk_tiles<false>, dflash2::dflash2_topk_tiles<true>,
                dflash2::dflash2_selector_walk_kernel<SelectorRows8, false>,
                dflash2::dflash2_selector_walk_kernel<SelectorRows8, true>,
                dflash2::dflash2_selector_walk_kernel<dflash2::SelectorRowsBF16, false>,
                dflash2::dflash2_selector_walk_kernel<dflash2::SelectorRowsBF16, true>)) {
#else
                rht_attention_kernel<false, false, __nv_bfloat16, true, true>)) {
#endif
            if (err) *err = "failed to configure shared memory carveout";
            return false;
        }
        {
            const void* verify16 = reinterpret_cast<const void*>(rht_verify_tc_kernel<16u>);
            const auto smem16 = verify_tc_dynamic_smem_bytes<16u>();
            if (cudaFuncSetAttribute(verify16, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) != cudaSuccess ||
                cudaFuncSetAttribute(verify16, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(smem16)) != cudaSuccess) {
                if (err) *err = "failed to configure 16-row verify TC shared memory";
                return false;
            }
            verify_tc_16_ready = true;
        }
        const uint32_t H = cfg.hidden_size;
        const uint32_t V = cfg.vocab_size;

        max_slots = std::max(1u, ac.n_active + ac.n_pm + ac.n_transit);
        max_chunk_rows = std::max(32u, ac.chunk_tokens ? ac.chunk_tokens : 1024u);

        guard_bytes = ac.guard_bytes ? ac.guard_bytes : (512ull << 20);
        swa_capacity = cfg.ring_capacity(max_chunk_rows);
        seen_slots.resize(max_slots);
        verify_slot_limit = verify_slots(ac);
        const uint32_t max_verify = verify_capacity(ac, max_chunk_rows);
        if (!toks.allocate(max_chunk_rows) || !pos.allocate(max_chunk_rows) ||
            !sids.allocate(max_chunk_rows) || !sample_rows.allocate(max_chunk_rows) ||
            !verify_rows.allocate(max_verify ? max_chunk_rows : 0) || !bounce.allocate(2 * slab_bytes)) {
            if (err) *err = "pinned host buffer allocation failed";
            return false;
        }
        for (auto& event : slab_done) {
            if (!event && !cuda_ok(cudaEventCreateWithFlags(&event, cudaEventDisableTiming))) {
                if (err) *err = "checkpoint slab event creation failed";
                return false;
            }
        }
        step_error.reserve(192);
        host_logits.resize(V);
        candidates.resize(V);
        token_counts.resize(V);

        // 1) Weights W
        if (is_fitq10) {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            if (!plan_fitq10(err, true)) return false;
#else
            if (err) *err = "FITQ10 disabled at build time";
            return false;
#endif
        } else if (is_fitq20) {
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            if (!plan_fitq20(err, true)) return false;
#else
            if (err) *err = "FITQ20 disabled at build time";
            return false;
#endif
        } else if (!load_weights_to_gpu(err)) return false;
#ifdef _WIN32
        if (opts.on_arena_ready) opts.on_arena_ready("W", ac.guard_bytes);
#endif
#if HDLAB_ENABLE_DRAFTER
        if (draft_limit && !draft.init(opts.draft_dir, max_slots, max_chunk_rows, 0, verify_slot_limit, stream, err,
                [this](uint8_t** ptr, uint64_t bytes) { return allocate(ptr, bytes); })) return false;

#ifdef _WIN32
        if (draft_limit && opts.on_arena_ready) opts.on_arena_ready("W_draft", ac.guard_bytes);
#endif
#endif
        if (use_host_embed) {
#if HDLAB_ENABLE_DRAFTER
            const uint64_t rows = std::max(max_chunk_rows, draft.input_rows);
            h_embed_stage_bytes = align_up(draft.header_bytes + rows * H * sizeof(__nv_bfloat16), 4096);
#else
            h_embed_stage_bytes = align_up(uint64_t(max_chunk_rows) * H * sizeof(__nv_bfloat16), 4096);
#endif
            if (sealed) ++post_seal_allocs;
            if (!cuda_ok(cudaHostAlloc(&h_embed_stage, h_embed_stage_bytes, cudaHostAllocDefault))) {
                if (err) *err = "cudaHostAlloc embed stage failed";
                return false;
            }
        }

        // 2) Fixed scratch F
        const LinearScratch scratch(cfg, max_chunk_rows, cfg.quant_kind, sms, max_verify, opts.exec_mode,
#if HDLAB_ENABLE_DRAFTER
                                    draft_input_width(), draft_limit ? draft.cfg.hidden_size : 0u,
#else
                                    0u, 0u,
#endif
                                    draft_needs_f32_out(), max_f32_out_width());
        f_bytes = scratch.bytes();
        if (!cuda_ok(allocate(&f_buf, f_bytes))) {
            if (err) *err = "cudaMalloc F arena failed";
            return false;
        }
#ifdef _WIN32
        if (opts.on_arena_ready) opts.on_arena_ready("F", ac.guard_bytes);
#endif
        lctx.sms = sms;
        lctx.max_rows = max_chunk_rows;
        scratch.bind_activations(lctx, f_buf);
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (is_fitq10) {
            const auto mode = opts.exec_mode == ExecMode::Fast ? fitq10::Mode::Fast : fitq10::Mode::Strict;
            auto* input = reinterpret_cast<float*>(f_buf);
            auto* output = reinterpret_cast<float*>(f_buf + scratch.fitq_in_bytes);
            auto* workspace = f_buf + scratch.fitq_in_bytes + scratch.fitq_out_bytes;
            const auto in_elems = scratch.fitq_in_bytes / sizeof(float);
            const auto out_elems = scratch.fitq_out_bytes / sizeof(float);
#if HDLAB_ENABLE_DRAFTER
            if (draft.loaded)
                draft.lctx = {nullptr, mode, sms, input, in_elems, output, out_elems, workspace, scratch.fitq_ws_bytes};
#endif
            lctx.fitq_mode = mode;
            lctx.fitq_in = input;
            lctx.fitq_in_elems = in_elems;
            lctx.fitq_out = output;
            lctx.fitq_out_elems = out_elems;
            lctx.fitq_ws = workspace;
            lctx.fitq_ws_bytes = scratch.fitq_ws_bytes;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (is_fitq20) {
            auto* input = reinterpret_cast<float*>(f_buf);
            auto* output = scratch.fitq_out_bytes ? reinterpret_cast<float*>(f_buf + scratch.fitq_in_bytes) : nullptr;
            auto* workspace = f_buf + scratch.fitq_in_bytes + scratch.fitq_out_bytes;
            const auto in_elems = scratch.fitq_in_bytes / sizeof(float);
            const auto out_elems = scratch.fitq_out_bytes / sizeof(float);
#if HDLAB_ENABLE_DRAFTER
            if (draft.loaded) {
                draft.lctx = {};
                draft.lctx.sms = sms;
                draft.lctx.input = input;
                draft.lctx.input_elems = in_elems;
                draft.lctx.output = output;
                draft.lctx.output_elems = out_elems;
                draft.lctx.workspace = workspace;
                draft.lctx.workspace_bytes = scratch.fitq_ws_bytes;
            }
#endif
            lctx.fitq_in = input;
            lctx.fitq_in_elems = in_elems;
            lctx.fitq_out = output;
            lctx.fitq_out_elems = out_elems;
            lctx.fitq_ws = workspace;
            lctx.fitq_ws_bytes = scratch.fitq_ws_bytes;
        }
#endif
        decode_split_limit = scratch.decode_split_limit;
        verify_tc_split_limit = scratch.verify_tc_split_limit;
        partials = scratch.split_bytes ? reinterpret_cast<AttentionPartial*>(f_buf + scratch.split_offset()) : nullptr;

        // 3) Compute buffers C
        max_logit_rows = std::max(max_verify, ac.logits_rows ? ac.logits_rows : 32u);
        if (!picked.allocate(max_logit_rows)) return false;
        const ComputeScratch compute(cfg, max_chunk_rows, max_logit_rows, max_slots, max_verify != 0);
#if HDLAB_ENABLE_DRAFTER
        const uint64_t reused = is_fitq && draft.loaded ? compute.sampler_reuse(f_bytes) : 0;
#else
        const uint64_t reused = 0;
#endif
        c_bytes = compute.bytes - reused;
        // Leave released space free for lazy CUDA code and graph metadata.
        // Increasing the KV pool here would consume that headroom.
        guard_bytes += reused;
        if (!cuda_ok(allocate(&c_buf, c_bytes))) {
            if (err) *err = "cudaMalloc C arena failed";
            return false;
        }
#ifdef _WIN32
        if (opts.on_arena_ready) opts.on_arena_ready("C", ac.guard_bytes);
#endif
        forward_bytes = compute.o_lgt;
        d_hidden   = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_hid);
        d_norm     = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_nrm);
        d_q        = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_q);
        d_k        = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_k);
        d_v        = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_v);
        d_gate     = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_gate);
        d_attn_out = is_fitq ? nullptr : reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_aout);
        d_proj_out = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_pout);
        d_mlp_gate = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_mg);
        d_mlp_up   = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_mu);
        d_mlp_act  = is_fitq ? nullptr : reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_ma);
        d_logits   = reinterpret_cast<float*>(c_buf + compute.o_lgt);
        d_token_ids = reinterpret_cast<int32_t*>(c_buf + compute.o_tid);
        d_positions = reinterpret_cast<uint32_t*>(c_buf + compute.o_pos);
        d_slot_ids  = reinterpret_cast<uint32_t*>(c_buf + compute.o_sid);
        d_verify_rows = reinterpret_cast<VerifyRow*>(c_buf + compute.o_verify);
        d_greedy_out = reinterpret_cast<int32_t*>(c_buf + compute.o_go);
        d_greedy_val = reinterpret_cast<float*>(c_buf + compute.o_gv);
        d_last_rows  = reinterpret_cast<uint32_t*>(c_buf + compute.o_lr);

        row_gpu_idx.resize(max_logit_rows);
        row_proposals.resize(max_chunk_rows);
        mask_sources.resize(max_slots);
        // Mirror the fixed graph offsets in pinned RAM. The row upload ends
        // before sampler inputs, so descriptor packing can overlap its DMA.
        const size_t sampler_bytes = compute.o_s_scratch - compute.o_s_in;
        const size_t row_bytes = compute.o_s_in - compute.o_tid;
        if (!cuda_ok(cudaHostAlloc(&sampler_stage, sampler_bytes + row_bytes, cudaHostAllocDefault))) {
            if (err) *err = "cudaHostAlloc sampler stage failed";
            return false;
        }
        row_stage = sampler_stage + sampler_bytes;
        std::memset(row_stage, 0, row_bytes);
        pos_offset = compute.o_pos - compute.o_tid;
        slot_offset = compute.o_sid - compute.o_tid;
        verify_offset = compute.o_verify - compute.o_tid;
        last_offset = compute.o_lr - compute.o_tid;
        d_s_in = reinterpret_cast<SampleInput*>(c_buf + compute.o_s_in);
        d_s_buf = reinterpret_cast<SampleBuffers*>(c_buf + compute.o_s_buf);
        d_s_out = reinterpret_cast<SampleOutput*>(c_buf + compute.o_s_out);
        d_s_stat = reinterpret_cast<SampleStatus*>(c_buf + compute.o_s_stat);
        d_s_top = reinterpret_cast<Logprob*>(c_buf + compute.o_s_top);
        d_s_mask = reinterpret_cast<uint32_t*>(c_buf + compute.o_s_mask);
        h_s_in = reinterpret_cast<SampleInput*>(sampler_stage);
        h_s_buf = reinterpret_cast<SampleBuffers*>(sampler_stage + (compute.o_s_buf - compute.o_s_in));
        h_s_out = reinterpret_cast<SampleOutput*>(sampler_stage + (compute.o_s_out - compute.o_s_in));
        h_s_stat = reinterpret_cast<SampleStatus*>(sampler_stage + (compute.o_s_stat - compute.o_s_in));
        h_s_top = reinterpret_cast<Logprob*>(sampler_stage + (compute.o_s_top - compute.o_s_in));
        h_s_mask = reinterpret_cast<uint32_t*>(sampler_stage + (compute.o_s_mask - compute.o_s_in));
        auto* sampler_base = reused ? (f_bytes > forward_bytes ? c_buf : f_buf)
                                    : c_buf + compute.o_s_scratch;
        d_s_scratch = reinterpret_cast<Candidate*>(sampler_base);
        d_s_scratch_bytes = compute.scratch_bytes;

#if HDLAB_ENABLE_DRAFTER
        if (draft.loaded && !is_fitq) {
            draft_ctx = lctx;
            draft.lctx.legacy = &draft_ctx;
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        if (draft.loaded && cfg.quant_kind == qlinear::QuantKind::Bf16 &&
            draft.cfg.quant_kind == qlinear::QuantKind::FractionalQ4) {
            // A quantized assistant paired with a BF16 target can borrow C.
            // The target's token IDs, positions and logits remain live.
            const LinearScratch assistant(cfg, max_chunk_rows, draft.cfg.quant_kind);
            if (assistant.bytes() > compute.o_lgt) {
                if (err) *err = "insufficient compute scratch for quantized drafter";
                return false;
            }
            assistant.bind_activations(draft_ctx, c_buf);
        }
#endif

        // After sampling the target activations are dead. Borrow their tail
        // for gathered taps, outside the optional assistant activation prefix.
        if (draft.loaded) {
            const uint64_t bytes = uint64_t(max_chunk_rows) * draft.cfg.hidden_size * draft.cfg.num_taps() * 2;
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            const uint64_t prefix = draft_ctx.act_q == reinterpret_cast<int8_t*>(c_buf)
                ? LinearScratch(cfg, max_chunk_rows, draft.cfg.quant_kind).bytes() : 0;
#else
            const uint64_t prefix = 0;
#endif
            if (bytes + prefix <= forward_bytes)
                compact_taps = reinterpret_cast<__nv_bfloat16*>(c_buf + forward_bytes - bytes);
        }
#endif

        // 4) SWA rings S (39 sliding layers per slot)
        swa_layer_stride_elems = uint64_t(swa_capacity) * cfg.num_key_value_heads * kv_row_bytes(cfg.kv_format) / 2;
        const uint64_t s_per_slot = align_up(ring_slot_bytes(max_chunk_rows), 256);
        swa_slot_stride_elems = s_per_slot / sizeof(uint16_t);
        s_bytes = s_per_slot * max_slots;
        if (!cuda_ok(allocate(&s_buf, s_bytes))) {
            if (err) *err = "cudaMalloc S arena failed";
            return false;
        }
#ifdef _WIN32
        if (opts.on_arena_ready) opts.on_arena_ready("S", ac.guard_bytes);
#endif
        cudaMemset(s_buf, 0, s_bytes);
        swa_kv_base = reinterpret_cast<__nv_bfloat16*>(s_buf);

        // 5) Paged global KV pool P (13 NoPE layers, 64 tok/page)
        const uint64_t page_bytes = cfg.global_page_bytes(64);
        global_layer_stride_elems = 64ull * cfg.num_key_value_heads * kv_row_bytes(cfg.kv_format) / 2;
        global_page_stride_elems  = uint64_t(cfg.num_global_layers) * 2ull * global_layer_stride_elems;
        uint64_t req_pages = ac.pages ? ac.pages : 0u;
        if (req_pages == 0) {
            size_t free_b = 0, tot_b = 0;
            if (!available_memory(device, free_b, tot_b)) {
                if (err) *err = "cudaMemGetInfo failed during KV sizing";
                return false;
            }
            const uint64_t guard = ac.guard_bytes ? ac.guard_bytes : (512ull << 20);
            const uint64_t pending_vision_f =
#ifdef HDLAB_ENABLE_VISION
                vision_f;
#else
                0ull;
#endif
#if HDLAB_ENABLE_DRAFTER
            if (draft.cfg.is_fitq()) {
                // W, fixed scratch and both rings are already resident. Keep the
                // requested guard, pending resident vision scratch, and page tables free.
                const uint64_t reserve = guard + reused + pending_vision_f +
                    align_up(uint64_t(max_slots) * max_context_pages(cfg) * sizeof(int32_t), 4096);
                const uint64_t fixed = w_bytes + draft.w_bytes + f_bytes + c_bytes + s_bytes + draft.s_bytes;
                const uint64_t budget = std::min<uint64_t>(free_b, avail_vram > fixed ? avail_vram - fixed : 0);
                // Explicit page counts are planned by the worker with its
                // min_context constraint. Direct callers can also auto-size.
                const uint64_t headroom = opts.exec_mode == ExecMode::Fast && env_use_graph()
                    ? std::max<uint64_t>(guard, 320ull << 20) - guard : 0;
                const uint64_t reserved = budget > reserve + headroom + max_slots * page_bytes
                    ? reserve + headroom : reserve;
                req_pages = budget > reserved ? (budget - reserved) / page_bytes : 0;
                if (req_pages < max_slots) {
                    if (err) *err = "insufficient memory for FITQ draft KV pages and guard";
                    return false;
                }
            } else if (cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
#else
            if (cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
#endif
                       cfg.quant_kind == qlinear::QuantKind::Fitq20) {
                const uint64_t reserve = guard + pending_vision_f +
                    align_up(uint64_t(max_slots) * max_context_pages(cfg) * sizeof(int32_t), 4096);
                const uint64_t fixed = w_bytes + f_bytes + c_bytes + s_bytes;
                const uint64_t budget = std::min<uint64_t>(free_b, avail_vram > fixed ? avail_vram - fixed : 0);
                req_pages = budget > reserve ? (budget - reserve) / page_bytes : 0;
                if (req_pages < max_slots) {
                    if (err) *err = "insufficient memory for FITQ KV pages and guard";
                    return false;
                }
            } else {
#if HDLAB_ENABLE_DRAFTER
                const uint64_t fixed = w_bytes + draft.w_bytes + f_bytes + c_bytes + s_bytes + draft.s_bytes;
#else
                const uint64_t fixed = w_bytes + f_bytes + c_bytes + s_bytes;
#endif
                const uint64_t cap_rem = avail_vram > fixed ? avail_vram - fixed : 0;
                const uint64_t eff_free = std::min<uint64_t>(free_b, cap_rem);
                const uint64_t budget = eff_free > guard ? eff_free - guard : 0;
                const uint64_t reserve = (1ull << 30) + pending_vision_f +
                    align_up(uint64_t(max_slots) * max_context_pages(cfg) * sizeof(int32_t), 4096);
                req_pages = budget > reserve ? (budget - reserve) / page_bytes : 0;
                if (req_pages < max_slots) {
                    if (err) *err = "insufficient memory for KV pages and guard";
                    return false;
                }
            }
        }
        max_pages = uint32_t(req_pages);
        page_access.resize(max_pages);
        leases.resize(max_slots);
        max_pages_per_slot = table_width(cfg, max_pages);
        const uint64_t pt_bytes = align_up(uint64_t(max_slots) * max_pages_per_slot * sizeof(int32_t), 4096);
        p_bytes = align_up(uint64_t(max_pages) * page_bytes + pt_bytes, 4096);
        if (!cuda_ok(allocate(&p_buf, p_bytes))) {
            size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
            if (err) {
                char buf[160];
                std::snprintf(buf, sizeof(buf), "cudaMalloc P failed: req=%lluMiB free=%lluMiB W=%lluMiB F=%lluMiB C=%lluMiB S=%lluMiB",
                    (unsigned long long)(p_bytes>>20), (unsigned long long)(fb>>20),
                    (unsigned long long)(w_bytes>>20), (unsigned long long)(f_bytes>>20),
                    (unsigned long long)(c_bytes>>20), (unsigned long long)(s_bytes>>20));
                *err = buf;
            }
            return false;
        }
#ifdef _WIN32
        if (opts.on_arena_ready) opts.on_arena_ready("P", ac.guard_bytes);
#endif
        global_kv_base = reinterpret_cast<__nv_bfloat16*>(p_buf);
        d_page_tables = reinterpret_cast<int32_t*>(p_buf + uint64_t(max_pages) * page_bytes);
#ifdef HDLAB_ENABLE_VISION
        try { init_vision(page_bytes); }
        catch (const std::exception& e) { if(err)*err=e.what(); return false; }
#endif
        h_page_tables.assign(size_t(max_slots) * max_pages_per_slot, -1);
        // Assign identity default pages for standalone mode
        uint32_t next_p = 0;
        for (uint32_t s = 0; !opts.from_manifest && s < max_slots && next_p < max_pages; ++s) {
            const uint32_t per = std::min(max_pages_per_slot, (max_pages - next_p) / (max_slots - s));
            for (uint32_t j = 0; j < per; ++j) h_page_tables[size_t(s) * max_pages_per_slot + j] = int32_t(next_p++);
        }
        cudaMemcpy(d_page_tables, h_page_tables.data(), h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        token_history.resize(size_t(max_slots) * max_pages_per_slot * 64u);
        pair_indices.resize(size_t(max_slots) * V);
        if (!penalty_pairs.allocate(size_t(max_slots) * std::min(V, max_pages_per_slot * 64u))) return false;
        const char* opt = std::getenv("HDLAB_GLIMMER_OPT_DECODE");
        opt_decode = !opt || opt[0] != '0';
        if (const char* pe = std::getenv("HDLAB_GLIMMER_PROFILE"); !is_fitq && pe && pe[0] == '1') {
            profile_enabled = true;
            const uint32_t nev = 1u + cfg.num_hidden_layers * 11u + 4u;
            prof_events.resize(nev, nullptr);
            for (uint32_t i = 0; i < nev; ++i) cudaEventCreate(&prof_events[i]);
        }
        if (opts.exec_mode == ExecMode::Fast && !profile_enabled && !prof_enabled && env_use_graph()) {
#ifdef _WIN32
            constexpr uint64_t kGraphMinHeadroom = 128ull << 20;
            const bool skip_low_guard = ac.guard_bytes > 0 && ac.guard_bytes < kGraphMinHeadroom;
            if (skip_low_guard) {
                std::fprintf(stderr,
                             "glimmer15: guard_bytes (%llu MiB) < 128 MiB on Windows; skipping CUDA graphs to avoid WDDM paging\n",
                             static_cast<unsigned long long>(ac.guard_bytes >> 20));
            }
#else
            constexpr uint64_t kGraphMinHeadroom = 64ull << 20;
            constexpr bool skip_low_guard = false;
#endif
            if (!skip_low_guard) {
                // Capture records decode and verify operations without
                // running them, so it must neither invoke trace hooks nor read inputs.
                auto* trace = opts.trace;
                opts.trace = nullptr;
                const bool ready = prepare_decode_graphs(err, kGraphMinHeadroom);
                opts.trace = trace;
                if (!ready) return false;
#if HDLAB_ENABLE_DRAFTER
                if (draft.loaded && draft.cfg.is_fitq() && !trace && !opts.draft_trace &&
                    env_use_graph("HDLAB_GLIMMER_DRAFT_GRAPH") &&
                    !draft.prepare_graphs(
                        stream, lm_head_w, d_logits, max_logit_rows, draft_limit, reused,
                        [this] { note_allocation(); }, err,
                        [this](size_t& fb, size_t& tb) { return available_memory(device, fb, tb); },
                        kGraphMinHeadroom)) return false;
#endif
            }
#ifdef _WIN32
            if (opts.on_arena_ready) opts.on_arena_ready("graphs", ac.guard_bytes);
#endif
        }
        initialized = true;
        return true;
    }

    bool emit_trace(const char* tag, const void* ptr, uint64_t elems, bool is_fp32) {
        if (!opts.trace || !opts.trace->on_tensor) return true;
        cudaStreamSynchronize(stream);
        opts.trace->on_tensor(tag, ptr, elems, is_fp32);
        return true;
    }

    bool stage_host_embed(uint32_t rows, const int32_t* host_token_ids, std::string* err,
                          void* dest = nullptr, size_t header_bytes = 0) {
        if (!use_host_embed) return true;
        if (!host_token_ids || !h_embed_stage) {
            if (err) *err = "host_embed missing token IDs or staging buffer";
            return false;
        }
        const uint32_t H = cfg.hidden_size;
        const uint32_t V = cfg.vocab_size;
        const size_t row_bytes = size_t(H) * sizeof(__nv_bfloat16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(h_embed_stage);
        if (header_bytes) {
            std::memcpy(dst, host_token_ids, header_bytes);
            dst += header_bytes;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t tid = host_token_ids[r];
            const uint32_t utid = (tid >= 0 && uint32_t(tid) < V) ? uint32_t(tid) : 0u;
            std::memcpy(dst + size_t(r) * row_bytes, h_tok_embeddings + size_t(utid) * row_bytes, row_bytes);
        }
        if (!cuda_ok(cudaMemcpyAsync(dest ? dest : d_norm, h_embed_stage, header_bytes + uint64_t(rows) * row_bytes,
                                     cudaMemcpyHostToDevice, stream))) {
            if (err) *err = "host_embed H2D failed";
            return false;
        }
        return true;
    }

    bool headless(uint32_t layer, uint32_t logits) const {
        return layer + 1 == cfg.num_hidden_layers && !logits && !(opts.trace && opts.trace->on_tensor) &&
               !profile_enabled && !prof_enabled;
    }

    void launch_qk_rope(uint32_t l, uint32_t rows, bool sliding, __nv_bfloat16* layer_kv,
                        bool decode, bool verify, bool kv_only) {
        const uint32_t heads = kv_only ? 0u : cfg.num_attention_heads;
        const uint64_t warps = uint64_t(rows) * (heads + cfg.num_key_value_heads);
        auto launch_qk = [&](auto fast, auto rotated) {
            constexpr bool per_head = decltype(fast)::value;
            const uint32_t total = heads + cfg.num_key_value_heads;
            const dim3 grid = per_head ? dim3(total, rows) : dim3(unsigned((warps + 7u) / 8u));
            qk_norm_rope_store_kv_kernel<per_head, decltype(rotated)::value><<<grid, per_head ? 32 : 256, 0, stream>>>(
                d_q, d_k, d_v, d_positions, d_slot_ids,
                sliding ? nullptr : d_page_tables, layer_kv,
                rows, heads, cfg.num_key_value_heads, cfg.head_dim,
                cfg.rms_norm_eps, cfg.qk_scale_factor, cfg.layer_rope[l],
                sliding ? 1u : 0u,
                sliding ? swa_capacity : max_pages_per_slot,
                sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                sliding ? swa_slot_stride_elems : global_page_stride_elems,
                verify ? d_verify_rows : nullptr);
        };
        // Use one CTA per head while eight-warp blocks underfill a wave. Preserve E1 verify grids.
        auto dispatch = [&](auto rotated) {
            if (decode && (verify || warps <= 8ull * sms)) launch_qk(std::true_type{}, rotated);
            else launch_qk(std::false_type{}, rotated);
        };
        if (cfg.kv_format == KvFormat::RhtInt8Kv) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    }

    void compact_tree_kv(uint32_t slot, uint32_t base_pos, uint64_t src_nibbles,
                         uint64_t dst_nibbles, uint32_t move_count) {
        if (!move_count) return;
        auto run_pool = [&](__nv_bfloat16* base, uint32_t nlayers, bool sliding,
                            uint32_t cap, uint64_t l_stride, uint64_t s_stride) {
            if (!nlayers) return;
            const uint32_t total_threads = nlayers * cfg.num_key_value_heads * 8u;
            const uint32_t blocks = (total_threads + 255u) / 256u;
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                compact_tree_kv_kernel<true><<<blocks, 256, 0, stream>>>(
                    base, sliding ? nullptr : d_page_tables, slot, base_pos,
                    src_nibbles, dst_nibbles, move_count,
                    nlayers, cfg.num_key_value_heads, cfg.head_dim, sliding ? 1u : 0u,
                    cap, l_stride, s_stride);
            } else {
                compact_tree_kv_kernel<false><<<blocks, 256, 0, stream>>>(
                    base, sliding ? nullptr : d_page_tables, slot, base_pos,
                    src_nibbles, dst_nibbles, move_count,
                    nlayers, cfg.num_key_value_heads, cfg.head_dim, sliding ? 1u : 0u,
                    cap, l_stride, s_stride);
            }
        };
        run_pool(swa_kv_base, cfg.num_sliding_layers, true, swa_capacity,
                 swa_layer_stride_elems, swa_slot_stride_elems);
        run_pool(global_kv_base, cfg.num_global_layers, false, max_pages_per_slot,
                 global_layer_stride_elems, global_page_stride_elems);
    }

    template<class Out>
    void launch_rht_attention(uint32_t rows, bool sliding, const __nv_bfloat16* layer_kv, Out* out,
                              float scale, bool uniform_slot, uint32_t splits, const VerifyRow* verify) {
        const uint32_t heads = cfg.num_attention_heads;
        const RhtAttention a{d_q, d_gate, layer_kv, d_positions, d_slot_ids, sliding ? nullptr : d_page_tables,
                             heads, cfg.num_key_value_heads, sliding ? swa_capacity : max_pages_per_slot,
                             sliding ? cfg.sliding_window : 0u,
                             sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                             sliding ? swa_slot_stride_elems : global_page_stride_elems, scale, verify};
        if (!verify && uniform_slot && rows > decode_rows && (heads / a.kv_heads) % 16u == 0) {
            gqa_attn_prefill_tc_kernel<true, Out><<<dim3(heads / 16, (rows + 3) / 4), 128, 0, stream>>>(
                a.q, a.gate, a.pool, a.positions, a.slots, a.tables, out, rows, heads, a.kv_heads,
                sliding, a.capacity, a.window, a.v_stride, a.stride, scale);
            return;
        }
        if (!opt_decode || opts.exec_mode == ExecMode::Strict) splits = 0;
        const bool grouped = rht_gqa && heads == 16 * a.kv_heads;
        if (grouped && rows == 1 && !verify && partials) {
            static_assert(decode_rows >= 16);
            // Fill one wave even when only the first context split is live.
            const unsigned group = 2ull * heads >= sms ? 8 : 4ull * heads >= sms ? 4 : 2;
            const unsigned limit = std::max(1u, splits);
            const dim3 grid(heads / group, 16, limit);
            rht_single_kernel<<<grid, group * 8, 0, stream>>>(a, partials);
            merge_rht_single_kernel<Out><<<heads, 128, 0, stream>>>(partials, a, out, limit);
            return;
        }
        const uint32_t verify_tc_splits = verify && splits && use_verify_tc && verify_rows.data() && !grouped &&
                                          heads % 16u == 0 && (heads / a.kv_heads) % 16u == 0
                                              ? verify_tc_split_limit : 0u;
        const dim3 grid(grouped ? heads / 8 : heads, rows, splits ? splits : 1u);
        auto launch = [&]<bool Split>(std::bool_constant<Split>) {
            auto dispatch = [&]<bool Masked>(std::bool_constant<Masked>) {
                if (grouped)
                    rht_grouped_kernel<Split, Masked, Out><<<grid, 512, 0, stream>>>(a, out, partials);
                else
                    rht_attention_kernel<Split, Masked, Out><<<grid, 128, 0, stream>>>(a, out, partials);
            };
            if (verify) dispatch(std::true_type{});
            else dispatch(std::false_type{});
        };
        if (splits) {
            if (verify_tc_splits) {
                auto launch_verify_tc = [&]<unsigned TileRows>() {
                    rht_verify_tc_kernel<TileRows>
                        <<<dim3(heads / 16u, rows, verify_tc_splits), TileRows * 32u,
                           verify_tc_dynamic_smem_bytes<TileRows>(), stream>>>(a, partials);
                };
                const uint32_t tile_rows = verify_tc_tile_rows(rows, verify_tc_16_ready);
                if (tile_rows == 16u) launch_verify_tc.template operator()<16u>();
                else if (tile_rows == 8u) launch_verify_tc.template operator()<8u>();
                else launch_verify_tc.template operator()<4u>();
            } else if (verify && rows >= 2 && !grouped) {
                const dim3 verify_grid(heads, rows, splits);
                rht_verify4_kernel<<<verify_grid, 512, 0, stream>>>(a, partials);
                rht_attention_kernel<true, true, Out, false, false, true>
                    <<<verify_grid, 128, 0, stream>>>(a, out, partials);
            } else {
                launch(std::true_type{});
            }
            merge_rht_kernel<Out><<<dim3((heads + 15) / 16, rows), 128, 0, stream>>>(
                partials, a, out, verify_tc_splits ? verify_tc_splits : splits);
        } else {
            launch(std::false_type{});
        }
    }

    void maybe_win32_tdr_yield(uint32_t layer, uint32_t rows, const VerifyRow* verify) {
#ifdef _WIN32
        // Split 52-layer long-context prefill submissions into 4x13-layer WDDM batches
        // so display-attached Windows GPUs cannot trip the 2-second TDR watchdog.
        if (!verify && rows > decode_rows && (layer == 12u || layer == 25u || layer == 38u)) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                cudaStreamSynchronize(stream);
            }
        }
#else
        (void)layer;
        (void)rows;
        (void)verify;
#endif
    }

#if HDLAB_ENABLE_DRAFTER
    void capture_tap(uint32_t layer, uint32_t rows) {
        if (!draft.loaded) return;
        const int32_t tap = draft.tap_slot_for_layer(layer);
        if (tap < 0) return;
        const uint32_t h = cfg.hidden_size;
        dflash2::dflash2_capture_tap_kernel<<<dim3((h + 255u) / 256u, rows), 256, 0, stream>>>(
            d_hidden, draft.d_tap_buf, rows, h, draft.cfg.num_taps(), uint32_t(tap));
    }
#endif

#ifdef HDLAB_ENABLE_QUANT_FITQ10
    bool run_fitq(const int32_t* host_ids, uint32_t rows, const uint32_t* logit_rows, uint32_t num_logit_rows,
                  bool uniform_slot, std::string* err, const VerifyRow* verify, const StepPlanC* media=nullptr) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t V = cfg.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        const bool fast_mode = opts.exec_mode != ExecMode::Strict;
        const bool fast_decode = (rows <= decode_rows || verify) && fast_mode;
        const bool fuse_input = fitq10_lin::fuse_opt() && !(opts.trace && opts.trace->on_tensor) && lctx.fitq_mode == fitq10::Mode::Fast;
        auto plan_fused_input = [&](const qlinear::Weight* ws, __nv_bfloat16* const* outs,
                                    unsigned count, uint32_t k_dim, uint64_t src_id) -> fitq10::sm80::PrequantPlan {
            if (!ws || !count || count > 8u) return {};
            fitq10_lin::WeightView views[8]{};
            for (unsigned i = 0u; i < count; ++i) {
                if (ws[i].kind != qlinear::QuantKind::Fitq10 || ws[i].K() != k_dim) return {};
                views[i] = ws[i].fitq;
            }
            const auto first = views[0].w.layout.code;
            bool mixed = false;
            for (unsigned i = 1u; i < count; ++i) mixed |= views[i].w.layout.code != first;
            const bool direct_ok = fitq10_lin::can_direct_bf16(lctx.fitq_mode, views, outs, count, rows);
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            const bool subgroup_ok = mixed && !direct_ok &&
                fitq10_lin::can_direct_bf16_subgroups(lctx.fitq_mode, views, outs, count, rows, src_id);
#else
            constexpr bool subgroup_ok = false;
#endif
            if (mixed ? !(direct_ok || subgroup_ok)
                      : !(direct_ok || first == fitq10::Code::t4))
                return {};
            fitq10::sm80::PrequantPlan plan{};
            if (!fitq10_lin::launch_group<__nv_bfloat16>(
                    stream, lctx.fitq_mode, lctx.sms, views, outs, count, nullptr, rows, src_id,
                    lctx.fitq_in, lctx.fitq_in_elems, lctx.fitq_out, lctx.fitq_out_elems,
                    lctx.fitq_ws, lctx.fitq_ws_bytes, nullptr, 0u, &plan))
                return {};
            return plan;
        };
        auto residual_norm = [&](const __nv_bfloat16* post, const __nv_bfloat16* pre,
                                 const qlinear::Weight* ws, __nv_bfloat16* const* outs,
                                 unsigned count, uint64_t src_id, bool allow_fuse = true) -> unsigned {
            if (allow_fuse && fuse_input && fast_mode && H <= norm_threads * 8u && H % 128u == 0) {
                const auto plan = plan_fused_input(ws, outs, count, H, src_id);
                if (plan.ok && plan.x.stride == H) {
                    const auto& w = ws[0].fitq.w;
                    fitq_kernels::decode_res_prenorm_kernel<true><<<rows, norm_threads, H * sizeof(float), stream>>>(
                        nullptr, d_hidden, d_proj_out, post, pre, H, cfg.post_norm_eps, cfg.rms_norm_eps,
                        plan, w.rot_in, w.rot_in > 1 ? w.data + w.in_offset() : nullptr);
                    return plan.splits;
                }
            }
            if (fast_mode && H <= norm_threads * 8u && H % 8u == 0) {
                fitq_kernels::decode_res_prenorm_kernel<false><<<rows, norm_threads, 0, stream>>>(
                    lctx.fitq_in, d_hidden, d_proj_out, post, pre, H, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else {
                fitq_kernels::rmsnorm_post_res_pre_kernel<float><<<rows, 256, 0, stream>>>(
                    lctx.fitq_in, d_hidden, d_proj_out, post, pre, rows, H, cfg.post_norm_eps, cfg.rms_norm_eps);
            }
            return 0;
        };
        prof_idx = 0;
        lctx.fitq_prof = nullptr;
        auto t_begin = [&]() {
            if (prof_enabled && prof_idx < kMaxProfRec) cudaEventRecord(prof_recs[prof_idx].a, stream);
        };
        auto t_end = [&](double& dst) {
            if (!prof_enabled || prof_idx >= kMaxProfRec) return;
            cudaEventRecord(prof_recs[prof_idx].b, stream);
            prof_recs[prof_idx].dst = &dst;
            ++prof_idx;
        };
        const auto wall0 = prof_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // 1) Embedding lookup (GPU or host-RAM gather) + weight-less RMSNorm
        t_begin();
        if (use_host_embed) {
            // Graph capture has no token IDs. Replay stages the selected rows before launch.
            if (host_ids && !stage_host_embed(rows, host_ids, err)) return false;
        } else {
            lctx.embed_lookup(stream, embed_w, d_token_ids, rows, d_norm);
        }
        t_end(prof_acc.embed_h2d_ms);
        t_begin();
        rmsnorm_weightless_kernel<<<rows, 256, 0, stream>>>(d_hidden, d_norm, rows, H, cfg.rms_norm_eps);
#ifdef HDLAB_ENABLE_VISION
        if (media) {
            try { inject(*media); }
            catch (const std::exception& e) { if(err)*err=e.what(); return false; }
        }
#else
        (void)media;
#endif
        t_end(prof_acc.norms_act_ms);
        if (opts.trace) emit_trace("embed_out", d_hidden + size_t(rows - 1) * H, H, false);

        // Taps only read the rounded d_hidden, leaving prequantized scratch live.
        unsigned qkvg_splits = 0;
        __nv_bfloat16* const qkvg_out[4]{d_q, d_k, d_v, d_gate};
        // 2) 52 Decoder Layers
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            const bool sliding = cfg.is_sliding[l] != 0;
            const int32_t lidx = sliding ? cfg.sliding_idx[l] : cfg.global_idx[l];

            // Pre-attention CenteredRMSNorm (eps = rms_norm_eps = 1e-5; fused into previous layer post-FFN norm for l>0)
            if (l == 0) {
                t_begin();
                fitq_kernels::rmsnorm_centered_kernel<false, float><<<rows, 256, 0, stream>>>(
                    lctx.fitq_in, nullptr, d_hidden, lw.input_norm, rows, H, cfg.rms_norm_eps);
                t_end(prof_acc.norms_act_ms);
            }

            // Q, K, V, Gate projections
            t_begin();
            const bool kv_only = headless(l, num_logit_rows);
            const bool fuse_qkvg = qkvg_shared_ok(lw, qkvg_out, rows, fast_decode, fast_mode);
            if (!kv_only && fuse_qkvg) {
                const qlinear::Weight qkvg_w[4]{lw.q_proj, lw.k_proj, lw.v_proj, lw.gate_attn};
                if (!lctx.linear_fitq_group<__nv_bfloat16>(stream, qkvg_w, qkvg_out, 4u, nullptr, rows,
                                                           uint64_t(l) * 16ull + 1ull, qkvg_splits)) {
                    if (err) *err = "FITQ10 attention QKV/gate projection failed";
                    return false;
                }
            } else {
                const qlinear::Weight qg_w[2]{lw.q_proj, lw.gate_attn};
                __nv_bfloat16* const qg_out[2]{d_q, d_gate};
                const qlinear::Weight kv_w[2]{lw.k_proj, lw.v_proj};
                __nv_bfloat16* const kv_out[2]{d_k, d_v};
                if ((!kv_only && !lctx.linear_fitq_group<__nv_bfloat16>(stream, qg_w, qg_out, 2u, nullptr, rows,
                                                           uint64_t(l) * 16ull + 1ull, 0u)) ||
                    !lctx.linear_fitq_group<__nv_bfloat16>(stream, kv_w, kv_out, 2u, nullptr, rows,
                                                           uint64_t(l) * 16ull + (kv_only ? 1ull : 5ull),
                                                           qkvg_splits)) {
                    if (err) *err = "FITQ10 split attention QG/KV projection failed";
                    return false;
                }
            }
            t_end(prof_acc.qkvg_ms);

            // Fused QK-Norm + optional half-split RoPE + KV cache store
            __nv_bfloat16* layer_kv = sliding
                ? (swa_kv_base + size_t(lidx) * 2ull * swa_layer_stride_elems)
                : (global_kv_base + size_t(lidx) * 2ull * global_layer_stride_elems);
            t_begin();
            launch_qk_rope(l, rows, sliding, layer_kv, fast_decode, verify != nullptr, kv_only);
            if (kv_only) break;

            // GQA Attention + fused sigmoid(gate) (Tensor Core GQA=16 fast path for prefill)
            const bool use_tc16 = (!verify && rows >= 16u && cfg.head_dim == 128u &&
                                   cfg.num_key_value_heads > 0u &&
                                   cfg.num_attention_heads == cfg.num_key_value_heads * 16u);
            const uint32_t heads = cfg.num_attention_heads;
            const uint32_t splits = verify ? decode_split_limit : attention_splits(sms, heads, rows, decode_split_limit);
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                launch_rht_attention(rows, sliding, layer_kv, lctx.fitq_in, attn_scale, uniform_slot,
                                     fast_decode ? decode_split_limit : 0u, verify);
            } else if (fast_decode && splits > 1 && !use_tc16) {
                fitq_kernels::split_attention_kernel<<<dim3(heads, rows, splits), 512, 0, stream>>>(
                    d_q, layer_kv, d_positions, d_slot_ids, sliding ? nullptr : d_page_tables,
                    rows, heads, cfg.num_key_value_heads, sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot, cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems, attn_scale, partials, verify);
                fitq_kernels::merge_attention_kernel<<<dim3((heads + 3u) / 4u, rows), 128, 0, stream>>>(
                    partials, d_gate, d_positions, heads, sliding ? cfg.sliding_window : 0u, splits, lctx.fitq_in);
            } else if (use_tc16) {
                const dim3 tc_grid(cfg.num_key_value_heads, rows);
                fitq_kernels::gqa_attn_gated_tc16_kernel<float><<<tc_grid, 128, 0, stream>>>(
                    d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                    sliding ? nullptr : d_page_tables, lctx.fitq_in,
                    rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                    sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot,
                    cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems,
                    attn_scale);
            } else {
                const dim3 attn_grid(cfg.num_attention_heads, rows);
                fitq_kernels::gqa_attn_gated_kernel<float><<<attn_grid, 128, 0, stream>>>(
                    d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                    sliding ? nullptr : d_page_tables, lctx.fitq_in,
                    rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                    sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot,
                    cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems,
                    attn_scale, verify);
            }
            t_end(prof_acc.qk_rope_attn_ms);

            // O projection
            t_begin();
            const bool o_ok = lctx.linear_fitq_group<__nv_bfloat16>(stream, &lw.o_proj, &d_proj_out, 1u, nullptr, rows,
                                                        uint64_t(l) * 16ull + 3ull);
            if (!o_ok) {
                if (err) *err = "o_proj failed";
                return false;
            }
            t_end(prof_acc.o_proj_ms);
            if (opts.trace && l == 0) emit_trace("l0_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);

            // Fused post-attention CenteredRMSNorm + residual add + pre-FFN CenteredRMSNorm
            const uint32_t I_l = lw.mlp_gate.N();
            if (I_l == 0u || I_l > I || lw.mlp_up.N() != I_l || lw.mlp_down.K() != I_l) {
                if (err) *err = "FITQ10 invalid per-layer MLP intermediate_size";
                return false;
            }
            const qlinear::Weight gu_w[2]{lw.mlp_gate, lw.mlp_up};
            __nv_bfloat16* const gu_out[2]{d_mlp_gate, d_mlp_up};
            t_begin();
            const uint64_t gu_id = uint64_t(l) * 16ull + 2ull;
            const unsigned gu_splits = residual_norm(lw.post_attn_norm, lw.pre_ffn_norm, gu_w, gu_out, 2, gu_id);
            t_end(prof_acc.norms_act_ms);

            t_begin();
            if (!lctx.linear_fitq_group<__nv_bfloat16>(stream, gu_w, gu_out, 2u, nullptr, rows,
                                                       gu_id, gu_splits)) {
                if (err) *err = "FITQ10 mlp gate/up failed";
                return false;
            }
            t_end(prof_acc.mlp_gu_ms);
            const uint64_t total_i = uint64_t(rows) * I_l;
            t_begin();
            const uint64_t down_id = uint64_t(l) * 16ull + 4ull;
            unsigned down_splits = 0;
            if (fuse_input) {
                const auto plan = plan_fused_input(&lw.mlp_down, &d_proj_out, 1u, I_l, down_id);
                if (fitq10::sm80::rht_hq_swiglu(stream, d_mlp_gate, d_mlp_up, lw.mlp_down.fitq.w, plan))
                    down_splits = plan.splits;
            }
            if (!down_splits) {
                const uint32_t sw_blocks = uint32_t((((total_i + 3ull) / 4ull) + 255ull) / 256ull);
                fitq_kernels::swiglu_kernel<float><<<sw_blocks, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, lctx.fitq_in, total_i);
            }
            t_end(prof_acc.norms_act_ms);

            t_begin();
            const bool dn_ok = lctx.linear_fitq_group<__nv_bfloat16>(stream, &lw.mlp_down, &d_proj_out, 1u, nullptr, rows,
                                                        down_id, down_splits);
            if (!dn_ok) {
                if (err) *err = "mlp down failed";
                return false;
            }
            t_end(prof_acc.mlp_down_ms);

            // Post-FFN CenteredRMSNorm + res_add (fused with next layer input_norm for l+1 < num_layers)
            t_begin();
            if (l + 1u < cfg.num_hidden_layers) {
                const auto& nw = layers[l + 1u];
                const qlinear::Weight next[4]{nw.q_proj, nw.k_proj, nw.v_proj, nw.gate_attn};
                // Plan the actual consumer so the prequant buffer and split counters agree.
                const bool kv_next = headless(l + 1, num_logit_rows);
                const bool allow_fuse = kv_next ? true
                                                : qkvg_shared_ok(nw, qkvg_out, rows, fast_decode, fast_mode);
                qkvg_splits = residual_norm(lw.post_ffn_norm, nw.input_norm, next + kv_next,
                                           qkvg_out + kv_next, kv_next ? 2 : 4,
                                           uint64_t(l + 1) * 16ull + 1ull, allow_fuse);
            } else {
                fitq_kernels::rmsnorm_centered_kernel<true, __nv_bfloat16><<<rows, 256, 0, stream>>>(
                    nullptr, d_hidden, d_proj_out, lw.post_ffn_norm, rows, H, cfg.post_norm_eps);
            }
            t_end(prof_acc.norms_act_ms);

#if HDLAB_ENABLE_DRAFTER
            capture_tap(l, rows);
#endif
            maybe_win32_tdr_yield(l, rows, verify);
            if (opts.trace && l == 0) emit_trace("l0_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == cfg.num_hidden_layers - 1) emit_trace("l51_out", d_hidden + size_t(rows - 1) * H, H, false);
        }

        // 3) Final STANDARD RMSNorm (w, NOT 1.0 + w!)
        if (num_logit_rows > 0) {
            t_begin();
            fitq_kernels::rmsnorm_standard_kernel<float><<<num_logit_rows, 256, 0, stream>>>(
                lctx.fitq_in, d_hidden, final_norm, logit_rows, num_logit_rows, H, cfg.rms_norm_eps);
            t_end(prof_acc.norms_act_ms);
            if (opts.trace) {
                emit_trace("final_hidden", lctx.fitq_in + size_t(num_logit_rows - 1) * H, H, true);
            }

            // 4) lm_head -> FP32 logits -> output_multiplier + softcap tanh
            t_begin();
            const bool lh_ok = lctx.linear_fitq_group<float>(stream, &lm_head_w, &d_logits, 1u, nullptr, num_logit_rows,
                                                uint64_t(cfg.num_hidden_layers) * 16ull + 1ull);
            if (!lh_ok) {
                if (err) *err = "lm_head failed";
                return false;
            }
            t_end(prof_acc.lm_head_ms);
            t_begin();
            const uint64_t total_l = uint64_t(num_logit_rows) * V;
            logit_softcap_kernel<<<uint32_t((total_l + 255ull) / 256ull), 256, 0, stream>>>(
                d_logits, total_l, cfg.output_multiplier, cfg.final_logit_softcapping);
            t_end(prof_acc.norms_act_ms);
            if (opts.trace) emit_trace("final_logits", d_logits + size_t(num_logit_rows - 1) * V, V, true);


        }
        if (prof_enabled) {
            cudaStreamSynchronize(stream);
            for (uint32_t i = 0; i < prof_idx; ++i) {
                float ms = 0.f;
                cudaEventElapsedTime(&ms, prof_recs[i].a, prof_recs[i].b);
                if (prof_recs[i].dst) *prof_recs[i].dst += double(ms);
            }
            prof_acc.wall_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall0).count();
            prof_acc.steps += 1;
        }
        return cudaGetLastError() == cudaSuccess;
    }
#endif // HDLAB_ENABLE_QUANT_FITQ10

#ifdef HDLAB_ENABLE_QUANT_FITQ20
    bool run_fitq20(const int32_t* host_ids, uint32_t rows, const uint32_t* logit_rows, uint32_t num_logit_rows,
                    bool uniform_slot, std::string* err, const VerifyRow* verify, const StepPlanC* media = nullptr) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t V = cfg.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        const bool fast_decode = (rows <= decode_rows || verify) && opts.exec_mode != ExecMode::Strict;
        const bool allow_fuse_rht = !(opts.trace && opts.trace->on_tensor) && opts.exec_mode != ExecMode::Strict;

        auto residual_norm = [&](const __nv_bfloat16* post, const __nv_bfloat16* pre,
                                 const qlinear::Weight* ws, unsigned count,
                                 fitq20::RhtA8Rows& preq_out) -> bool {
            if (allow_fuse_rht && H <= norm_threads * 8u && (H % 128u) == 0u &&
                ws && count > 0u && ws[0].kind == qlinear::QuantKind::Fitq20) {
                const auto& w0 = ws[0].fitq20.w;
                bool same = (w0.rot_in > 1u && w0.rot_in <= H && w0.a8_block_size == 128u && w0.cols == H);
                for (unsigned i = 1u; same && i < count; ++i) {
                    same = (ws[i].kind == qlinear::QuantKind::Fitq20 &&
                            ws[i].fitq20.w.rot_in == w0.rot_in &&
                            ws[i].fitq20.w.a8_block_size == w0.a8_block_size &&
                            ws[i].fitq20.w.sign_in == w0.sign_in &&
                            ws[i].fitq20.w.cols == H);
                }
                if (same && fitq20::bind_rht_workspace({lctx.fitq_ws, lctx.fitq_ws_bytes, stream},
                                                       rows, H, 128u, preq_out)) {
                    fitq_kernels::decode_res_prenorm_fitq20_kernel<<<rows, norm_threads, H * sizeof(float), stream>>>(
                        d_hidden, d_proj_out, post, pre, H, cfg.post_norm_eps, cfg.rms_norm_eps,
                        w0.rot_in, w0.sign_in, preq_out);
                    return true;
                }
            }
            if (fast_decode && H <= norm_threads * 8u && H % 8u == 0) {
                fitq_kernels::decode_res_prenorm_kernel<false><<<rows, norm_threads, 0, stream>>>(
                    lctx.fitq_in, d_hidden, d_proj_out, post, pre, H, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else {
                fitq_kernels::rmsnorm_post_res_pre_kernel<float><<<rows, 256, 0, stream>>>(
                    lctx.fitq_in, d_hidden, d_proj_out, post, pre, rows, H, cfg.post_norm_eps, cfg.rms_norm_eps);
            }
            return false;
        };

        auto run_proj_group = [&](const qlinear::Weight* ws, __nv_bfloat16* const* outs, uint32_t count,
                                  const fitq20::RhtA8Rows* preq) -> bool {
            bool all_fitq20 = true;
            for (uint32_t i = 0u; i < count; ++i) {
                if (ws[i].kind != qlinear::QuantKind::Fitq20) { all_fitq20 = false; break; }
            }
            if (all_fitq20) {
                return lctx.linear_fitq20_group<__nv_bfloat16>(stream, ws, outs, count, lctx.fitq_in, rows, preq);
            }
            // Mixed FITQ20 + Exact BF16 decoder projections: run FITQ20 subset first (uses fitq_ws),
            // then stage FP32 lctx.fitq_in -> BF16 into fitq_ws (zero aliasing with d_proj_out/d_norm).
            qlinear::Weight fq_w[8]{};
            __nv_bfloat16* fq_o[8]{};
            uint32_t fq_n = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                if (ws[i].kind == qlinear::QuantKind::Fitq20) {
                    fq_w[fq_n] = ws[i];
                    fq_o[fq_n] = outs[i];
                    ++fq_n;
                }
            }
            if (fq_n > 0u && !lctx.linear_fitq20_group<__nv_bfloat16>(stream, fq_w, fq_o, fq_n, lctx.fitq_in, rows, nullptr)) {
                return false;
            }
            const uint32_t k_dim = ws[0].K();
            const uint64_t elems = uint64_t(rows) * k_dim;
            if (elems * sizeof(__nv_bfloat16) > lctx.fitq_ws_bytes) return false;
            auto* bf16_in = reinterpret_cast<__nv_bfloat16*>(lctx.fitq_ws);
            const uint32_t blocks = uint32_t((((elems + 3ull) / 4ull) + 255ull) / 256ull);
            fitq_kernels::f32_to_bf16_vec_kernel<<<blocks, 256, 0, stream>>>(lctx.fitq_in, bf16_in, elems);
            for (uint32_t i = 0u; i < count; ++i) {
                if (ws[i].kind != qlinear::QuantKind::Fitq20) {
                    if (!lctx.linear<__nv_bfloat16>(stream, ws[i], bf16_in, rows, outs[i])) return false;
                }
            }
            return true;
        };

        prof_idx = 0;
        auto t_begin = [&]() {
            if (prof_enabled && prof_idx < kMaxProfRec) cudaEventRecord(prof_recs[prof_idx].a, stream);
        };
        auto t_end = [&](double& dst) {
            if (!prof_enabled || prof_idx >= kMaxProfRec) return;
            cudaEventRecord(prof_recs[prof_idx].b, stream);
            prof_recs[prof_idx].dst = &dst;
            ++prof_idx;
        };
        const auto wall0 = prof_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // 1) Embedding lookup + weightless RMSNorm
        t_begin();
        if (use_host_embed) {
            if (host_ids && !stage_host_embed(rows, host_ids, err)) return false;
        } else {
            lctx.embed_lookup(stream, embed_w, d_token_ids, rows, d_norm);
        }
        t_end(prof_acc.embed_h2d_ms);
        t_begin();
        rmsnorm_weightless_kernel<<<rows, 256, 0, stream>>>(d_hidden, d_norm, rows, H, cfg.rms_norm_eps);
#ifdef HDLAB_ENABLE_VISION
        if (media) {
            try { inject(*media); }
            catch (const std::exception& e) { if (err) *err = e.what(); return false; }
        }
#else
        (void)media;
#endif
        t_end(prof_acc.norms_act_ms);
        if (opts.trace) emit_trace("embed_out", d_hidden + size_t(rows - 1) * H, H, false);

        fitq20::RhtA8Rows qkvg_preq{};
        bool has_qkvg_preq = false;
        __nv_bfloat16* const qkvg_out[4]{d_q, d_k, d_v, d_gate};

        // 2) Decoder Layers
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            const bool sliding = cfg.is_sliding[l] != 0;
            const int32_t lidx = sliding ? cfg.sliding_idx[l] : cfg.global_idx[l];

            if (l == 0) {
                t_begin();
                fitq_kernels::rmsnorm_centered_kernel<false, float><<<rows, 256, 0, stream>>>(
                    lctx.fitq_in, nullptr, d_hidden, lw.input_norm, rows, H, cfg.rms_norm_eps);
                t_end(prof_acc.norms_act_ms);
                has_qkvg_preq = false;
            }

            // Q, K, V, Gate projections (shares single RHT+A8 across mixed FITQ 2.0 codes)
            t_begin();
            const bool kv_only = headless(l, num_logit_rows);
            if (!kv_only) {
                const qlinear::Weight qkvg_w[4]{lw.q_proj, lw.k_proj, lw.v_proj, lw.gate_attn};
                if (!run_proj_group(qkvg_w, qkvg_out, 4u, has_qkvg_preq ? &qkvg_preq : nullptr)) {
                    if (err) *err = "FITQ20 attention QKV/gate projection failed";
                    return false;
                }
            } else {
                const qlinear::Weight kv_w[2]{lw.k_proj, lw.v_proj};
                __nv_bfloat16* const kv_out[2]{d_k, d_v};
                if (!run_proj_group(kv_w, kv_out, 2u, has_qkvg_preq ? &qkvg_preq : nullptr)) {
                    if (err) *err = "FITQ20 KV-only projection failed";
                    return false;
                }
            }
            t_end(prof_acc.qkvg_ms);

            __nv_bfloat16* layer_kv = sliding
                ? (swa_kv_base + size_t(lidx) * 2ull * swa_layer_stride_elems)
                : (global_kv_base + size_t(lidx) * 2ull * global_layer_stride_elems);
            t_begin();
            launch_qk_rope(l, rows, sliding, layer_kv, fast_decode, verify != nullptr, kv_only);
            if (kv_only) break;

            const bool use_tc16 = (!verify && rows >= 16u && cfg.head_dim == 128u &&
                                   cfg.num_key_value_heads > 0u &&
                                   cfg.num_attention_heads == cfg.num_key_value_heads * 16u);
            const uint32_t heads = cfg.num_attention_heads;
            const uint32_t splits = verify ? decode_split_limit : attention_splits(sms, heads, rows, decode_split_limit);
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                launch_rht_attention(rows, sliding, layer_kv, lctx.fitq_in, attn_scale, uniform_slot,
                                     fast_decode ? decode_split_limit : 0u, verify);
            } else if (fast_decode && splits > 1 && !use_tc16) {
                fitq_kernels::split_attention_kernel<<<dim3(heads, rows, splits), 512, 0, stream>>>(
                    d_q, layer_kv, d_positions, d_slot_ids, sliding ? nullptr : d_page_tables,
                    rows, heads, cfg.num_key_value_heads, sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot, cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems, attn_scale, partials, verify);
                fitq_kernels::merge_attention_kernel<<<dim3((heads + 3u) / 4u, rows), 128, 0, stream>>>(
                    partials, d_gate, d_positions, heads, sliding ? cfg.sliding_window : 0u, splits, lctx.fitq_in);
            } else if (use_tc16) {
                const dim3 tc_grid(cfg.num_key_value_heads, rows);
                fitq_kernels::gqa_attn_gated_tc16_kernel<float><<<tc_grid, 128, 0, stream>>>(
                    d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                    sliding ? nullptr : d_page_tables, lctx.fitq_in,
                    rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                    sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot,
                    cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems,
                    attn_scale);
            } else {
                const dim3 attn_grid(cfg.num_attention_heads, rows);
                fitq_kernels::gqa_attn_gated_kernel<float><<<attn_grid, 128, 0, stream>>>(
                    d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                    sliding ? nullptr : d_page_tables, lctx.fitq_in,
                    rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                    sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot,
                    cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems,
                    attn_scale, verify);
            }
            t_end(prof_acc.qk_rope_attn_ms);

            // O projection
            t_begin();
            if (!run_proj_group(&lw.o_proj, &d_proj_out, 1u, nullptr)) {
                if (err) *err = "FITQ20 o_proj failed";
                return false;
            }
            t_end(prof_acc.o_proj_ms);
            if (opts.trace && l == 0) emit_trace("l0_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);

            // Fused post-attn norm + residual + pre-FFN norm (+ FITQ 2.0 RHT+A8)
            const uint32_t I_l = lw.mlp_gate.N();
            if (I_l == 0u || I_l > I || lw.mlp_up.N() != I_l || lw.mlp_down.K() != I_l) {
                if (err) *err = "FITQ20 invalid per-layer MLP intermediate_size";
                return false;
            }
            const qlinear::Weight gu_w[2]{lw.mlp_gate, lw.mlp_up};
            __nv_bfloat16* const gu_out[2]{d_mlp_gate, d_mlp_up};
            fitq20::RhtA8Rows gu_preq{};
            t_begin();
            const bool has_gu_preq = residual_norm(lw.post_attn_norm, lw.pre_ffn_norm, gu_w, 2u, gu_preq);
            t_end(prof_acc.norms_act_ms);

            t_begin();
            if (!run_proj_group(gu_w, gu_out, 2u, has_gu_preq ? &gu_preq : nullptr)) {
                if (err) *err = "FITQ20 mlp gate/up failed";
                return false;
            }
            t_end(prof_acc.mlp_gu_ms);

            // Fused SwiGLU + RHT + Block-128 A8 -> MLP down
            t_begin();
            fitq20::RhtA8Rows down_preq{};
            bool has_down_preq = false;
            if (allow_fuse_rht && lw.mlp_down.kind == qlinear::QuantKind::Fitq20) {
                const auto& dw = lw.mlp_down.fitq20.w;
                if (dw.rot_in > 1u && dw.rot_in <= 8192u && dw.a8_block_size == 128u &&
                    (I_l % 128u) == 0u && (I_l % dw.rot_in) == 0u) {
                    if (fitq20::prequant_swiglu_rht_a8(d_mlp_gate, d_mlp_up, rows, I_l,
                                                       dw.sign_in, dw.rot_in, 128u,
                                                       {lctx.fitq_ws, lctx.fitq_ws_bytes, stream},
                                                       down_preq) == DispatchStatus::Ok) {
                        has_down_preq = true;
                    }
                }
            }
            if (!has_down_preq) {
                const uint64_t total_i = uint64_t(rows) * I_l;
                const uint32_t sw_blocks = uint32_t((((total_i + 3ull) / 4ull) + 255ull) / 256ull);
                fitq_kernels::swiglu_kernel<float><<<sw_blocks, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, lctx.fitq_in, total_i);
            }
            t_end(prof_acc.norms_act_ms);

            t_begin();
            if (!run_proj_group(&lw.mlp_down, &d_proj_out, 1u, has_down_preq ? &down_preq : nullptr)) {
                if (err) *err = "FITQ20 mlp down failed";
                return false;
            }
            t_end(prof_acc.mlp_down_ms);

            // Post-FFN norm + residual (+ fused next-layer input_norm + RHT+A8)
            t_begin();
            if (l + 1u < cfg.num_hidden_layers) {
                const auto& nw = layers[l + 1u];
                const qlinear::Weight next[4]{nw.q_proj, nw.k_proj, nw.v_proj, nw.gate_attn};
                const bool kv_next = headless(l + 1u, num_logit_rows);
                has_qkvg_preq = residual_norm(lw.post_ffn_norm, nw.input_norm,
                                              next + (kv_next ? 1u : 0u), kv_next ? 2u : 4u, qkvg_preq);
            } else {
                fitq_kernels::rmsnorm_centered_kernel<true, __nv_bfloat16><<<rows, 256, 0, stream>>>(
                    nullptr, d_hidden, d_proj_out, lw.post_ffn_norm, rows, H, cfg.post_norm_eps);
            }
            t_end(prof_acc.norms_act_ms);

#if HDLAB_ENABLE_DRAFTER
            capture_tap(l, rows);
#endif
            maybe_win32_tdr_yield(l, rows, verify);
            if (opts.trace && l == 0) emit_trace("l0_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == cfg.num_hidden_layers - 1) emit_trace("l51_out", d_hidden + size_t(rows - 1) * H, H, false);
        }

        // 3) Final STANDARD RMSNorm + lm_head + softcap
        if (num_logit_rows > 0) {
            if (lm_head_w.kind == qlinear::QuantKind::Fitq20) {
                t_begin();
                fitq_kernels::rmsnorm_standard_kernel<float><<<num_logit_rows, 256, 0, stream>>>(
                    lctx.fitq_in, d_hidden, final_norm, logit_rows, num_logit_rows, H, cfg.rms_norm_eps);
                t_end(prof_acc.norms_act_ms);
                if (opts.trace) {
                    emit_trace("final_hidden", lctx.fitq_in + size_t(num_logit_rows - 1) * H, H, true);
                }
                t_begin();
                if (!lctx.linear_fitq20_group<float>(stream, &lm_head_w, &d_logits, 1u, lctx.fitq_in, num_logit_rows)) {
                    if (err) *err = "FITQ20 lm_head failed";
                    return false;
                }
                t_end(prof_acc.lm_head_ms);
            } else {
                t_begin();
                rmsnorm_standard_indexed_kernel<<<num_logit_rows, 256, 0, stream>>>(
                    d_norm, d_hidden, final_norm, logit_rows, num_logit_rows, H, cfg.rms_norm_eps);
                t_end(prof_acc.norms_act_ms);
                if (opts.trace) {
                    emit_trace("final_hidden", d_norm + size_t(num_logit_rows - 1) * H, H, false);
                }
                t_begin();
                if (!lctx.linear<float>(stream, lm_head_w, d_norm, num_logit_rows, d_logits)) {
                    if (err) *err = "BF16 lm_head failed";
                    return false;
                }
                t_end(prof_acc.lm_head_ms);
            }
            t_begin();
            const uint64_t total_l = uint64_t(num_logit_rows) * V;
            logit_softcap_kernel<<<uint32_t((total_l + 255ull) / 256ull), 256, 0, stream>>>(
                d_logits, total_l, cfg.output_multiplier, cfg.final_logit_softcapping);
            t_end(prof_acc.norms_act_ms);
            if (opts.trace) emit_trace("final_logits", d_logits + size_t(num_logit_rows - 1) * V, V, true);
        }

        if (prof_enabled) {
            cudaStreamSynchronize(stream);
            for (uint32_t i = 0; i < prof_idx; ++i) {
                float ms = 0.f;
                cudaEventElapsedTime(&ms, prof_recs[i].a, prof_recs[i].b);
                if (prof_recs[i].dst) *prof_recs[i].dst += double(ms);
            }
            prof_acc.wall_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall0).count();
            prof_acc.steps += 1;
        }
        return cudaGetLastError() == cudaSuccess;
    }
#endif // HDLAB_ENABLE_QUANT_FITQ20

    bool prepare_decode_graphs(std::string* err, uint64_t min_free_bytes = (64ull << 20)) {
        auto capture = [&](uint32_t rows, cudaGraphExec_t& exec, const VerifyRow* verify) {
            size_t free_b = 0, tot_b = 0;
            if (!available_memory(device, free_b, tot_b)) {
                if (err) *err = std::string(verify ? "verify" : "decode") + " graph memory query failed";
                return false;
            }
            if (free_b < min_free_bytes) {
                std::fprintf(stderr,
                             "glimmer15: low local VRAM headroom (%.1f MiB), remaining %s shapes use eager\n",
                             double(free_b) / 1048576.0, verify ? "verify" : "decode");
                return true;
            }
            // Inputs are device pointers only. Replay uploads metadata and stages
            // host embeddings before launch, so capture needs no sample batch.
            cudaError_t status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
            if (status == cudaSuccess) {
                const bool ok = run_forward_eager(rows, nullptr, rows, false, err, verify, nullptr);
                cudaGraph_t graph = nullptr;
                status = cudaStreamEndCapture(stream, &graph);
                if (ok && status == cudaSuccess) {
                    note_allocation();
                    status = cudaGraphInstantiate(&exec, graph, 0);
                }
                if (graph) cudaGraphDestroy(graph);
                // EndCapture can itself fail to allocate graph storage.
                if (!ok && status != cudaErrorMemoryAllocation) return false;
                if (status == cudaSuccess) status = cudaGraphUpload(exec, stream);
                if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
            }
            if (status != cudaSuccess) {
                if (exec) {
                    cudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
                if (status == cudaErrorMemoryAllocation) {
                    cudaGetLastError();
                    std::fprintf(stderr,
                                 "glimmer15: %s graph OOM on rows=%u; keeping captured graphs, remaining shapes use eager\n",
                                 verify ? "verify" : "decode", rows);
                    if (err) err->clear();
                    return true;
                }
                if (err) *err = std::string(verify ? "verify" : "decode") + " graph setup failed: " +
                                cudaGetErrorString(status);
                return false;
            }
            return true;
        };
        const auto cap = std::min({decode_rows, max_logit_rows, max_slots});
        if (cap >= 1u) {
            if (!capture(1u, decode_graphs[1], nullptr)) return false;
            if (!decode_graphs[1]) return true; // Low-headroom or OOM fallback; preserve remaining headroom.
        }

#if HDLAB_ENABLE_DRAFTER
        if (draft.loaded && d_verify_rows) {
            const uint32_t max_verify_rows = uint32_t(std::min<uint64_t>({
                max_chunk_rows, max_logit_rows, uint64_t(verify_slot_limit) * (draft_limit + 1u)}));
            if (max_verify_rows > 0) {
                verify_graphs.resize(max_verify_rows + 1);
                // Priority capture for tight VRAM headroom: capture effective single-slot
                // adaptive depths (draft_limit+1, 16, 8, 4, 2) first, then remaining buckets
                // in ascending order (strictly preserving 47 before 48 and before max>=48).
                std::vector<uint32_t> order;
                auto push_bucket = [&](uint32_t b) {
                    if (b < 2u || b > max_verify_rows) return;
                    for (uint32_t x : order) if (x == b) return;
                    order.push_back(b);
                };
                push_bucket(draft_limit + 1u);
                push_bucket(16u);
                push_bucket(8u);
                push_bucket(4u);
                push_bucket(2u);
                if (max_verify_rows <= 47u) {
                    push_bucket(max_verify_rows);
                }
                // Include 47 before 48 so W4A8 rows 41-47 do not cross the imma_swiglu threshold.
                constexpr uint32_t buckets[] = {2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 47, 48, 64, 80, 96, 128, 144, 160, 192, 224};
                for (uint32_t b : buckets) {
                    if (b >= max_verify_rows) break;
                    push_bucket(b);
                }
                push_bucket(max_verify_rows);
                for (uint32_t b : order) {
                    if (!capture(b, verify_graphs[b], d_verify_rows)) return false;
                    if (!verify_graphs[b]) break;
                }
            }
        }
#endif
        for (uint32_t rows = 2u; rows <= cap; ++rows) {
            if (!capture(rows, decode_graphs[rows], nullptr)) return false;
            if (!decode_graphs[rows]) break;
        }
        return true;
    }

    bool run_forward(const int32_t* host_ids, uint32_t rows, const uint32_t* d_logit_rows_ptr, uint32_t num_logit_rows, bool uniform_slot,
                     std::string* err, const VerifyRow* verify = nullptr) {
        if (!verify && rows <= decode_rows && num_logit_rows == rows && !d_logit_rows_ptr &&
            decode_graphs[rows] && !(opts.trace && opts.trace->on_tensor)) {
            if (!stage_host_embed(rows, host_ids, err)) return false;
            const bool launched = cuda_ok(cudaGraphLaunch(decode_graphs[rows], stream));
            if (launched) ++decode_graph_hits;
            return launched;
        }
        if (rows <= decode_rows || verify) ++eager_steps;
        return run_forward_eager(rows, d_logit_rows_ptr, num_logit_rows, uniform_slot, err, verify, host_ids);
    }

    bool run_forward_eager(uint32_t rows, const uint32_t* d_logit_rows_ptr, uint32_t num_logit_rows,
                           bool uniform_slot, std::string* err, const VerifyRow* verify = nullptr,
                           const int32_t* host_ids = nullptr) {
        (void)host_ids;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (cfg.quant_kind == qlinear::QuantKind::Fitq10)
            return run_fitq(host_ids, rows, d_logit_rows_ptr, num_logit_rows, uniform_slot, err, verify);
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (cfg.quant_kind == qlinear::QuantKind::Fitq20)
            return run_fitq20(host_ids, rows, d_logit_rows_ptr, num_logit_rows, uniform_slot, err, verify);
#endif
        const uint32_t H = cfg.hidden_size;
        const uint32_t V = cfg.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        const uint32_t heads = cfg.num_attention_heads;
        const bool decode = opt_decode && opts.exec_mode == ExecMode::Fast && (rows <= decode_rows || verify);
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        const bool is_w4a8 = (cfg.quant_kind == qlinear::QuantKind::FractionalQ4 &&
                              lctx.int4_mode == qlinear::Int4Mode::W4A8);
        const bool fast_q8 = decode && is_w4a8;
        const bool fuse_norm = decode && (is_w4a8 || cfg.quant_kind == qlinear::QuantKind::Bf16) &&
                               H <= norm_threads * 8u && H % (is_w4a8 ? fq4::GROUP_SIZE : 8u) == 0u;
        // Device positions select live splits under the same limit for every batch.
        const bool split_kv = fast_q8 && decode_split_limit;
        const auto hidden_act = is_w4a8
            ? fq4::ActQ8View{lctx.act_q, lctx.act_scale, lctx.act_gsum, rows, H}
            : fq4::ActQ8View{nullptr, nullptr, nullptr, rows, H};
        auto norm_pair = [&](const __nv_bfloat16* post, const __nv_bfloat16* pre) {
            if (is_w4a8) {
                decode_res_prenorm_kernel<true><<<rows, norm_threads, size_t(H) * sizeof(__nv_bfloat16), stream>>>(
                    nullptr, d_hidden, d_proj_out, post, pre, hidden_act, cfg.post_norm_eps, cfg.rms_norm_eps);
            } else {
                decode_res_prenorm_kernel<false><<<rows, norm_threads, 0, stream>>>(
                    d_norm, d_hidden, d_proj_out, post, pre, hidden_act, cfg.post_norm_eps, cfg.rms_norm_eps);
            }
        };
#else
        constexpr bool fast_q8 = false;
        const bool fuse_norm = decode && cfg.quant_kind == qlinear::QuantKind::Bf16 &&
                               H <= norm_threads * 8u && H % 8u == 0u;
        constexpr bool split_kv = false;
        auto norm_pair = [&](const __nv_bfloat16* post, const __nv_bfloat16* pre) {
            decode_res_prenorm_kernel<false><<<rows, norm_threads, 0, stream>>>(
                d_norm, d_hidden, d_proj_out, post, pre, H, cfg.post_norm_eps, cfg.rms_norm_eps);
        };
#endif

        if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) {
            if (prof_cur_rows != rows || prof_cur_lrows != num_logit_rows) {
                prof_flush_bucket();
                prof_cur_rows = rows;
                prof_cur_lrows = num_logit_rows;
            }
            prof_pending = true;
            prof_mark(0);
        }
        // 1) Embedding lookup + weight-less RMSNorm
        lctx.embed_lookup(stream, embed_w, d_token_ids, rows, d_norm);
        rmsnorm_weightless_kernel<<<rows, 256, 0, stream>>>(d_hidden, d_norm, rows, H, cfg.rms_norm_eps);
        if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(1);
        if (opts.trace) emit_trace("embed_out", d_hidden + size_t(rows - 1) * H, H, false);

        // 2) 52 Decoder Layers
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];
            const uint32_t pb = 1u + l * 11u;
            const bool sliding = cfg.is_sliding[l] != 0;
            const int32_t lidx = sliding ? cfg.sliding_idx[l] : cfg.global_idx[l];

            const bool kv_only = headless(l, num_logit_rows);
            const qlinear::MultiTarget qkvg_t[4] = {
                {&lw.q_proj, d_q}, {&lw.k_proj, d_k}, {&lw.v_proj, d_v}, {&lw.gate_attn, d_gate}
            };
            #ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            if (is_w4a8) {
                auto act = hidden_act;
                if (fuse_norm && l != 0u) {
                    // The previous FFN already produced this layer's activation.
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 1); prof_mark(pb + 2); }
                } else if (H <= 16384u && (H % fq4::GROUP_SIZE) == 0u) {
                    rmsnorm_centered_prequant_kernel<<<rows, 256, size_t(H) * sizeof(__nv_bfloat16), stream>>>(
                        nullptr, act.q, act.scale, act.gsum, d_hidden, lw.input_norm, rows, H, cfg.rms_norm_eps);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 1); prof_mark(pb + 2); }
                } else {
                    rmsnorm_centered_kernel<false><<<rows, 256, 0, stream>>>(
                        d_norm, nullptr, d_hidden, lw.input_norm, rows, H, cfg.rms_norm_eps);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 1);
                    act = lctx.prequant(stream, d_norm, rows, H);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 2);
                }
                if (!lctx.try_fused_multi(stream, qkvg_t + kv_only, kv_only ? 2u : 4u, d_norm, rows, &act)) {
                    if ((!kv_only && !lctx.linear_prequant(stream, lw.q_proj, act, d_norm, d_q)) ||
                        !lctx.linear_prequant(stream, lw.k_proj, act, d_norm, d_k) ||
                        !lctx.linear_prequant(stream, lw.v_proj, act, d_norm, d_v) ||
                        (!kv_only && !lctx.linear_prequant(stream, lw.gate_attn, act, d_norm, d_gate))) {
                        if (err) *err = "attention QKV/gate projection failed";
                        return false;
                    }
                }
            } else {
#else
            {
#endif
                if (!fuse_norm || l == 0u) {
                    rmsnorm_centered_kernel<false><<<rows, 256, 0, stream>>>(
                        d_norm, nullptr, d_hidden, lw.input_norm, rows, H, cfg.rms_norm_eps);
                }
                if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 1); prof_mark(pb + 2); }
                if (!lctx.try_fused_multi(stream, qkvg_t + kv_only, kv_only ? 2u : 4u, d_norm, rows, nullptr)) {
                    if ((!kv_only && !lctx.linear(stream, lw.q_proj, d_norm, rows, d_q)) ||
                        !lctx.linear(stream, lw.k_proj, d_norm, rows, d_k) ||
                        !lctx.linear(stream, lw.v_proj, d_norm, rows, d_v) ||
                        (!kv_only && !lctx.linear(stream, lw.gate_attn, d_norm, rows, d_gate))) {
                        if (err) *err = "attention QKV/gate projection failed";
                        return false;
                    }
                }
            }

            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 3);
            // Fused QK-Norm + optional half-split RoPE + KV cache store
            __nv_bfloat16* layer_kv = sliding
                ? (swa_kv_base + size_t(lidx) * 2ull * swa_layer_stride_elems)
                : (global_kv_base + size_t(lidx) * 2ull * global_layer_stride_elems);
            launch_qk_rope(l, rows, sliding, layer_kv, fast_q8, verify != nullptr, kv_only);
            if (kv_only) break;

            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 4);
            // GQA Attention + fused sigmoid(gate)
            const uint32_t q_per_kv = cfg.num_attention_heads / cfg.num_key_value_heads;
            if (cfg.kv_format == KvFormat::RhtInt8Kv) {
                launch_rht_attention(rows, sliding, layer_kv, d_attn_out, attn_scale, uniform_slot,
                                     split_kv ? decode_split_limit : 0u, verify);
            } else if (!verify && rows > decode_rows && uniform_slot && cfg.head_dim == decode_head_dim && (q_per_kv % 16u) == 0u) {
                const dim3 attn_grid(cfg.num_attention_heads / 16u, (rows + 3u) / 4u);
                gqa_attn_prefill_tc_kernel<false><<<attn_grid, 128, 0, stream>>>(
                    d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                    sliding ? nullptr : d_page_tables, d_attn_out,
                    rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                    sliding ? 1u : 0u,
                    sliding ? swa_capacity : max_pages_per_slot,
                    cfg.sliding_window,
                    sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                    sliding ? swa_slot_stride_elems : global_page_stride_elems,
                    attn_scale);
            } else {
                auto launch_attn = [&](auto fast, auto masked) {
                    constexpr bool split = decltype(fast)::value;
                    const dim3 grid(heads, rows, split ? decode_split_limit : 1u);
                    gqa_attn_gated_kernel<split, decltype(masked)::value><<<grid, 512, 0, stream>>>(
                        d_q, d_gate, layer_kv, d_positions, d_slot_ids,
                        sliding ? nullptr : d_page_tables, d_attn_out,
                        rows, cfg.num_attention_heads, cfg.num_key_value_heads,
                        sliding ? 1u : 0u,
                        sliding ? swa_capacity : max_pages_per_slot,
                        cfg.sliding_window,
                        sliding ? swa_layer_stride_elems : global_layer_stride_elems,
                        sliding ? swa_slot_stride_elems : global_page_stride_elems,
                        attn_scale, split ? partials : nullptr, verify);
                };
                auto dispatch_attn = [&](auto split) {
                    if (verify) launch_attn(split, std::true_type{});
                    else launch_attn(split, std::false_type{});
                };
                if (split_kv) {
                    dispatch_attn(std::true_type{});
                    merge_attention_kernel<<<dim3((heads + 3u) / 4u, rows), 128, 0, stream>>>(
                        partials, d_gate, d_positions, heads, sliding ? cfg.sliding_window : 0u, decode_split_limit, d_attn_out);
                } else {
                    dispatch_attn(std::false_type{});
                }
            }

            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 5);
            // O projection
            if (!lctx.linear(stream, lw.o_proj, d_attn_out, rows, d_proj_out)) {
                if (err) *err = "o_proj failed";
                return false;
            }
            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 6);
            if (opts.trace && l == 0) emit_trace("l0_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_attn_out", d_proj_out + size_t(rows - 1) * H, H, false);

            #ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
            if (is_w4a8) {
                auto act = hidden_act;
                if (fuse_norm) {
                    norm_pair(lw.post_attn_norm, lw.pre_ffn_norm);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 7); prof_mark(pb + 8); }
                } else if (H <= 16384u && (H % fq4::GROUP_SIZE) == 0u) {
                    rmsnorm_centered_res_prenorm_prequant_kernel<<<rows, 256, size_t(H) * sizeof(__nv_bfloat16), stream>>>(
                        nullptr, act.q, act.scale, act.gsum, d_hidden, d_proj_out,
                        lw.post_attn_norm, lw.pre_ffn_norm, rows, H, cfg.post_norm_eps, cfg.rms_norm_eps);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 7); prof_mark(pb + 8); }
                } else {
                    rmsnorm_centered_res_prenorm_kernel<<<rows, 256, 0, stream>>>(
                        d_norm, d_hidden, d_proj_out, lw.post_attn_norm, lw.pre_ffn_norm,
                        rows, H, cfg.post_norm_eps, cfg.rms_norm_eps);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 7);
                    act = lctx.prequant(stream, d_norm, rows, H);
                    if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 8);
                }
                if (!lctx.try_fused_gate_up_swiglu(stream, lw.mlp_gate, lw.mlp_up, d_norm, rows, d_mlp_act, &act)) {
                    if (!lctx.linear_prequant(stream, lw.mlp_gate, act, d_norm, d_mlp_gate) ||
                        !lctx.linear_prequant(stream, lw.mlp_up, act, d_norm, d_mlp_up)) {
                        if (err) *err = "mlp gate/up failed";
                        return false;
                    }
                    const uint32_t I_l = lw.mlp_gate.N();
                    const uint64_t total_i = uint64_t(rows) * I_l;
                    swiglu_kernel<<<uint32_t((total_i + 255ull) / 256ull), 256, 0, stream>>>(
                        d_mlp_gate, d_mlp_up, d_mlp_act, total_i);
                }
            } else {
#else
            {
#endif
                if (fuse_norm) {
                    norm_pair(lw.post_attn_norm, lw.pre_ffn_norm);
                } else {
                    rmsnorm_centered_res_prenorm_kernel<<<rows, 256, 0, stream>>>(
                        d_norm, d_hidden, d_proj_out, lw.post_attn_norm, lw.pre_ffn_norm,
                        rows, H, cfg.post_norm_eps, cfg.rms_norm_eps);
                }
                if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) { prof_mark(pb + 7); prof_mark(pb + 8); }
                if (!lctx.try_fused_gate_up_swiglu(stream, lw.mlp_gate, lw.mlp_up, d_norm, rows, d_mlp_act)) {
                    if (!lctx.linear(stream, lw.mlp_gate, d_norm, rows, d_mlp_gate) ||
                        !lctx.linear(stream, lw.mlp_up, d_norm, rows, d_mlp_up)) {
                        if (err) *err = "mlp gate/up failed";
                        return false;
                    }
                    const uint32_t I_l = lw.mlp_gate.N();
                    const uint64_t total_i = uint64_t(rows) * I_l;
                    swiglu_kernel<<<uint32_t((total_i + 255ull) / 256ull), 256, 0, stream>>>(
                        d_mlp_gate, d_mlp_up, d_mlp_act, total_i);
                }
            }
            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 9);

            if (!lctx.linear(stream, lw.mlp_down, d_mlp_act, rows, d_proj_out)) {
                if (err) *err = "mlp down failed";
                return false;
            }

            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 10);
            // Post-FFN CenteredRMSNorm (eps = post_norm_eps = 1e-8) + fused residual add
            if (fuse_norm && l + 1u < cfg.num_hidden_layers) {
                norm_pair(lw.post_ffn_norm, layers[l + 1u].input_norm);
            } else {
                rmsnorm_centered_kernel<true><<<rows, 256, 0, stream>>>(
                    nullptr, d_hidden, d_proj_out, lw.post_ffn_norm, rows, H, cfg.post_norm_eps);
            }

            // Both paths leave the rounded post-add residual in d_hidden. Only
            // d_norm or hidden_act receives the next layer's normalized input.
#if HDLAB_ENABLE_DRAFTER
            capture_tap(l, rows);
#endif
            maybe_win32_tdr_yield(l, rows, verify);
            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(pb + 11);
            if (opts.trace && l == 0) emit_trace("l0_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == 3) emit_trace("l3_out", d_hidden + size_t(rows - 1) * H, H, false);
            if (opts.trace && l == cfg.num_hidden_layers - 1) emit_trace("l51_out", d_hidden + size_t(rows - 1) * H, H, false);
        }

        const uint32_t ptail = 1u + cfg.num_hidden_layers * 11u;
        // 3) Final STANDARD RMSNorm (w, NOT 1.0 + w!)
        if (num_logit_rows > 0) {
            rmsnorm_standard_indexed_kernel<<<num_logit_rows, 256, 0, stream>>>(
                d_norm, d_hidden, final_norm, d_logit_rows_ptr, num_logit_rows, H, cfg.rms_norm_eps);
            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(ptail + 1);
            if (opts.trace) emit_trace("final_hidden", d_norm + size_t(num_logit_rows - 1) * H, H, false);

            // 4) lm_head -> FP32 logits -> output_multiplier + softcap tanh
            if (!lctx.linear<float>(stream, lm_head_w, d_norm, num_logit_rows, d_logits)) {
                if (err) *err = "lm_head failed";
                return false;
            }
            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(ptail + 2);
            const uint64_t total_l = uint64_t(num_logit_rows) * V;
            logit_softcap_kernel<<<uint32_t((total_l + 255ull) / 256ull), 256, 0, stream>>>(
                d_logits, total_l, cfg.output_multiplier, cfg.final_logit_softcapping);
            if (opts.trace) emit_trace("final_logits", d_logits + size_t(num_logit_rows - 1) * V, V, true);


            if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) prof_mark(ptail + 3);
        } else if (profile_enabled && !(opts.trace && opts.trace->on_tensor)) {
            prof_mark(ptail + 1);
            prof_mark(ptail + 2);
            prof_mark(ptail + 3);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    void cleanup() {
        if (stream) cudaStreamSynchronize(stream);
        toks.reset();
        pos.reset();
        sids.reset();
        sample_rows.reset();
        verify_rows.reset();
        picked.reset();
        penalty_pairs.reset();
        bounce.reset();
        for (auto& event : slab_done) {
            if (event) cudaEventDestroy(event);
            event = nullptr;
        }
        compact_taps = nullptr;
        if (shm) abi::handles::unmap(shm, shm_extent);
        shm = nullptr;
        shm_extent = 0;
        completion = {};
        destroy_graphs();
        for (auto& r : prof_recs) {
            if (r.a) cudaEventDestroy(r.a);
            if (r.b) cudaEventDestroy(r.b);
        }
        prof_recs.clear();
        if (sampler_stage) { cudaFreeHost(sampler_stage); sampler_stage = nullptr; }
        if (h_embed_stage) { cudaFreeHost(h_embed_stage); h_embed_stage = nullptr; h_embed_stage_bytes = 0; }
        free_host_embeddings();
#if HDLAB_ENABLE_DRAFTER
        draft.cleanup();
#endif
        prof_flush_bucket();
        for (auto ev : prof_events) if (ev) cudaEventDestroy(ev);
        prof_events.clear();
#ifdef HDLAB_ENABLE_VISION
        if (vision_work && vision_f) cudaFree(vision_work);
        spilled_images.reset();
        vision_work=nullptr;
        tower.reset();
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        sidecar.reset();
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        sidecar20.reset();
#endif
#endif
        if (w_buf) { cudaFree(w_buf); w_buf = nullptr; }
        if (s_buf) { cudaFree(s_buf); s_buf = nullptr; }
        if (p_buf) { cudaFree(p_buf); p_buf = nullptr; }
        if (c_buf) { cudaFree(c_buf); c_buf = nullptr; }
        if (f_buf) { cudaFree(f_buf); f_buf = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        target_w_bytes = 0;
        target_model_type.clear();
        target_config_sha256.clear();
        target_weights_sha256.clear();
        target_signature.clear();
        initialized = false;
        sealed = false;
    }
    ~Impl() { cleanup(); }
};

Driver::Driver(DriverOptions options) : options_(std::move(options)), impl_(std::make_unique<Impl>()) {
    if (const char* v = std::getenv("HDLAB_GLIMMER_KV_BF16"); v && !std::strcmp(v, "1"))
        options_.kv_format = options_.draft_kv_format = KvFormat::Bf16;
    impl_->opts = options_;
}
Driver::~Driver() = default;

KvFormat Driver::kv_format() const { return options_.kv_format; }
const ModelConfig& Driver::config() const { return impl_->cfg; }
uint64_t Driver::post_seal_alloc_calls() const { return impl_->post_seal_allocs; }
#if HDLAB_ENABLE_DRAFTER
uint32_t Driver::draft_layer_count() const { return impl_->draft.loaded ? impl_->draft.cfg.num_hidden_layers : 0u; }
#else
uint32_t Driver::draft_layer_count() const { return 0u; }
#endif
bool Driver::host_embed() const { return impl_->use_host_embed; }
void Driver::reset_profile() { impl_->prof_acc = {}; }
Driver::StageProfile Driver::profile() const { return impl_->prof_acc; }

StatusC Driver::probe(const OpenC& o, GroupC& g, ProbeC& out) {
    if (!abi::header(&o) || !abi::header(&g) || !abi::header(&out) || o.device_count != 1 || !o.device_ids)
        return abi::status(1, "invalid probe request");
    if (o.required_features & ~features) return abi::status(2, "unsupported Glimmer feature");
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    if (options_.int4_mode != qlinear::Int4Mode::W4A8 || (options_.prefer_env_int4_mode && !valid_int4_mode()))
        return abi::status(1, "only w4a8 is supported for INT4");
#endif
    auto supported = [](KvFormat f) { return f == KvFormat::Bf16 || f == KvFormat::RhtInt8Kv; };
    if (!supported(options_.kv_format) || !supported(options_.draft_kv_format))
        return abi::status(1, "unsupported Glimmer KV format");
    if (impl_->shm) return abi::status(1, "checkpoint already mapped");
    if (o.bundle_bytes && abi::handles::valid(o.bundle_fd)) {
        const auto fd = abi::handles::duplicate(o.bundle_fd, o.bundle_bytes);
        if (!abi::handles::valid(fd)) return abi::status(1, "invalid checkpoint file");
        auto* view = abi::handles::map_shared(fd, o.bundle_bytes);
        abi::handles::close_file(fd);
        if (!view) return abi::status(2, "checkpoint mapping failed");
        impl_->shm = static_cast<uint8_t*>(view);
        impl_->shm_extent = o.bundle_bytes;
    }
    impl_->device = o.device_ids[0];
    if (!cuda_ok(cudaSetDevice(impl_->device))) return abi::status(2, "cudaSetDevice failed");
    cudaDeviceProp prop{};
    if (!cuda_ok(cudaGetDeviceProperties(&prop, impl_->device))) return abi::status(2, "cudaGetDeviceProperties failed");
    const auto sm = std::to_string(prop.major) + "." + std::to_string(prop.minor);
    if (prop.major < 8)
        return abi::status(2, ("muse_glimmer15 requires NVIDIA Ampere (SM 8.0) or newer (detected SM " + sm + ")").c_str());
    impl_->sms = unsigned(prop.multiProcessorCount);
    const char* gqa = std::getenv("HDLAB_RHT_GQA_ATTN");
    impl_->rht_gqa = gqa && std::strcmp(gqa, "1") == 0;
    const char* verify_tc = std::getenv("HDLAB_RHT_VERIFY_TC");
    impl_->use_verify_tc = !verify_tc || std::strcmp(verify_tc, "0") != 0;
    if (!cuda_ok(cudaStreamCreate(&impl_->stream))) return abi::status(2, "cudaStreamCreate failed");
    std::string err;
    if (!ModelConfig::load(options_.checkpoint_dir, impl_->cfg, &err))
        return abi::status(2, err.c_str());

    impl_->cfg.kv_format = options_.kv_format;
    // Preserve the pre-module arena baseline. The attribute probe can load
    // the same module otherwise loaded during kernel configuration.
    size_t free_b = 0, tot_b = 0;
    if (!available_memory(impl_->device, free_b, tot_b)) return abi::status(2, "cudaMemGetInfo failed");
    cudaFuncAttributes attrs{};
    if (cudaFuncGetAttributes(&attrs, rht_single_kernel) != cudaSuccess) {
        cudaGetLastError();
        return abi::status(2, ("muse_glimmer15 binary lacks a compatible CUDA kernel image for SM " + sm).c_str());
    }
    impl_->total_vram = tot_b;
    if (impl_->cfg.quant_kind == qlinear::QuantKind::Fitq10) {
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        impl_->use_host_embed = env_host_embed(options_.available_bytes ? std::min<uint64_t>(options_.available_bytes, free_b) : free_b);
        if (!impl_->plan_fitq10(&err, false)) return abi::status(2, err.c_str());
#else
        return abi::status(2, "FITQ10 checkpoint detected, but binary was built without quant_fitq10");
#endif
    } else if (impl_->cfg.quant_kind == qlinear::QuantKind::Fitq20) {
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        impl_->use_host_embed = env_host_embed(options_.available_bytes ? std::min<uint64_t>(options_.available_bytes, free_b) : free_b);
        if (!impl_->plan_fitq20(&err, false)) return abi::status(2, err.c_str());
#else
        return abi::status(2, "FITQ20 checkpoint detected, but binary was built without quant_fitq20");
#endif
    }
    if (options_.draft_enabled || !options_.draft_dir.empty()) {
        auto ac = abi::record<ArenaConfigC>();
        ac.draft_mask = 8;
        if (!impl_->prepare_draft(ac, err)) return abi::status(1, err.c_str());
    }
    // FITQ accounts for W, F, C, S, P explicitly and reserves G in the layout.
    const bool exact_fitq = impl_->cfg.quant_kind == qlinear::QuantKind::Fitq10 ||
                            impl_->cfg.quant_kind == qlinear::QuantKind::Fitq20 ||
#if HDLAB_ENABLE_DRAFTER
                            impl_->draft.cfg.is_fitq();
#else
                            false;
#endif
    const uint64_t safe_free = !exact_fitq && free_b > (1ull << 30) ? free_b - (1ull << 30) : free_b;
    impl_->avail_vram = options_.available_bytes ? std::min<uint64_t>(options_.available_bytes, safe_free) : safe_free;
    impl_->generation = o.generation;
    g.id = impl_->group_id;
    g.generation = o.generation;
    out.feature_bits = features;
    out.device_count = 1;
    if (out.devices && out.device_capacity >= 1) {
        auto& d = out.devices[0];
        d = abi::record<DeviceC>();
        d.rank = 0;
        d.sm_count = impl_->sms;
        d.device_id = uint64_t(impl_->device);
        d.total_bytes = tot_b;
        d.available_bytes = impl_->avail_vram;
    }
    return abi::status(0, "ok");
}

StatusC Driver::query(const GroupC& g, const ArenaConfigC& c, ModelCapsC& out) {
    if (!abi::header(&g) || !abi::header(&c) || !abi::header(&out)) return abi::status(1, "invalid query");
    std::string err;
    if (!impl_->prepare_draft(c, err)) return abi::status(1, err.c_str());
    const auto& cfg = impl_->cfg;
    const uint64_t kv_tok = cfg.kv_bytes_per_global_token();
    const uint64_t page_b = cfg.global_page_bytes(64);
    const uint64_t est_w = impl_->estimate_w_bytes();
    if (!est_w) return abi::status(1, "probe must plan weights before query");
    const uint32_t max_r = std::max(32u, c.chunk_tokens ? c.chunk_tokens : 1024u);
    const uint32_t max_verify = impl_->verify_capacity(c, max_r);
    const auto logits = std::max(max_verify, c.logits_rows ? c.logits_rows : 32u);
    const uint32_t resident = std::max(1u, c.n_active + c.n_pm + c.n_transit);
#ifdef HDLAB_ENABLE_VISION
    try { impl_->plan_vision(c,resident); }
    catch (const std::exception& e) {return abi::status(1,e.what());}
    out.host_transit_bytes=impl_->tail_bytes;
#else
    if (Driver::Impl::vision_requested(c)) return abi::status(1,"vision disabled");
#endif
    const uint64_t est_f = LinearScratch(cfg, max_r, cfg.quant_kind, impl_->sms, max_verify, options_.exec_mode,
                                         impl_->draft_input_width(),
#if HDLAB_ENABLE_DRAFTER
                                         impl_->draft_limit ? impl_->draft.cfg.hidden_size : 0u,
#else
                                         0u,
#endif
                                         impl_->draft_needs_f32_out(), impl_->max_f32_out_width()).bytes();
    const ComputeScratch compute(cfg, max_r, logits, resident, max_verify != 0);
#if HDLAB_ENABLE_DRAFTER
    uint64_t host_fixed = impl_->draft.h_cb_bytes + 2ull * Driver::Impl::slab_bytes +
#else
    uint64_t host_fixed = 2ull * Driver::Impl::slab_bytes +
#endif
                          (compute.o_s_scratch - compute.o_tid) +
                          uint64_t(max_r) * (sizeof(int32_t) + 3ull * sizeof(uint32_t) + (max_verify ? sizeof(uint32_t) : 0ull));
    if (impl_->use_host_embed) {
        host_fixed += uint64_t(cfg.vocab_size) * cfg.hidden_size * 2ull;
#if HDLAB_ENABLE_DRAFTER
        const uint64_t stage_rows = std::max<uint64_t>(max_r, impl_->draft.input_rows);
        host_fixed += align_up(impl_->draft.header_bytes + stage_rows * cfg.hidden_size * sizeof(__nv_bfloat16), 4096);
#else
        host_fixed += align_up(uint64_t(max_r) * cfg.hidden_size * sizeof(__nv_bfloat16), 4096);
#endif
    }
#ifdef HDLAB_ENABLE_VISION
    if (impl_->tower) {
        if (impl_->tower->streaming)
            host_fixed += impl_->tower->pinned_weights() + impl_->image_stride * resident;
        const uint64_t large_b = uint64_t(impl_->image_limit) * 4ull * vision::D * 8ull;
        const uint64_t vision_c_est = compute.o_tid - compute.o_nrm;
        if (impl_->image_limit > 1024u && large_b / 4ull * 3ull > vision_c_est)
            host_fixed += large_b;
    }
#endif
    out.host_fixed_bytes = host_fixed;
    const uint64_t reused = impl_->draft_limit &&
        (cfg.quant_kind == qlinear::QuantKind::Fitq10 || cfg.quant_kind == qlinear::QuantKind::Fitq20)
        ? compute.sampler_reuse(est_f) : 0;
    const uint64_t est_c = compute.bytes - reused;
    const uint64_t s_slot = impl_->ring_slot_bytes(max_r);
    out.feature_bits = features;
    out.generation = impl_->generation;
    out.layout_id = impl_->kv_layout_id(max_r);
    const uint32_t max_slot_pages = max_context_pages(cfg);
    out.context_tokens = (c.pages ? table_width(cfg, c.pages) : max_slot_pages) * 64u;
    out.vocab = cfg.vocab_size;
    out.rank_count = 1;
    const auto bundle = impl_->bundle_layout(max_r);
    out.bundle_align[0] = bundle.bundle_align[0];
    out.bundle_state_bytes[0] = bundle.bundle_state_bytes[0];
    out.bundle_page_bytes[0] = page_b;
    if (out.ranks && out.rank_capacity >= 1) {
        auto& r = out.ranks[0];
        r = abi::record<RankCapsC>();
        r.rank = 0;
        r.W = est_w;
#if HDLAB_ENABLE_DRAFTER
        const uint64_t assistant = impl_->draft_limit
            ? impl_->draft.scratch_bytes(resident, max_r, 0, impl_->verify_slots(c)) : 0;
#else
        const uint64_t assistant = 0;
#endif
        // Auto-sized page pools need an upper bound until free memory is known.
        const auto width = table_width(cfg, c.pages ? c.pages : max_slot_pages);
        const auto tables = align_up(uint64_t(resident) * width * sizeof(int32_t), 4096);
        const uint64_t pool = uint64_t(c.pages) * page_b;
        r.F = est_f + est_c + assistant + tables + (align_up(pool, 4096) - pool);
#ifdef HDLAB_ENABLE_VISION
        r.W += impl_->vision_w;
        r.F += impl_->vision_f;
#endif
        r.C = 0;
        r.S_slot = s_slot;
        r.S = resident * align_up(s_slot, 256);
        r.P = uint64_t(c.pages) * page_b;
        r.arena_align = 4096;
        r.state_align = 256;
        r.io_align = 4096;
        r.T = 0;
        r.G = (c.guard_bytes ? c.guard_bytes : (512ull << 20)) + reused;
        r.page_tokens = 64;
        r.page_count = c.pages;
        r.kv_bytes_per_token = kv_tok;
        r.page_bytes = page_b;
        r.page_align = 256;
        r.usable_bytes = impl_->avail_vram;
        r.init_peak_bytes = r.W + r.F + r.S + r.P;
        r.serve_peak_bytes = r.init_peak_bytes;
    }
    return abi::status(0, "ok");
}

StatusC Driver::init(const GroupC& g, const ArenaConfigC& c, uint64_t layout_id, ArenaLayoutC& l) {
    if (!abi::header(&g) || !abi::header(&c) || !abi::header(&l)) return abi::status(1, "invalid init");
    std::string err;
    if (impl_->initialized || impl_->sealed) return abi::status(1, "arena already initialized");
    if (!impl_->prepare_draft(c, err)) return abi::status(1, err.c_str());
    if (layout_id != impl_->kv_layout_id(std::max(32u, c.chunk_tokens ? c.chunk_tokens : 1024u)))
        return abi::status(1, "Glimmer KV layout mismatch");
#ifdef HDLAB_ENABLE_VISION
    try { impl_->plan_vision(c,std::max(1u,c.n_active+c.n_pm+c.n_transit)); }
    catch (const std::exception& e) {return abi::status(1,e.what());}
#else
    if (Driver::Impl::vision_requested(c)) return abi::status(1,"vision disabled");
#endif
    if (!impl_->allocate_arenas(c, &err)) return abi::status(2, err.c_str());
    impl_->layout_id = layout_id;
    return stats(g, l);
}

StatusC Driver::seal(const GroupC& g) {
    if (!abi::header(&g) || !impl_->initialized) return abi::status(2, "not initialized");
    if (impl_->sealed) return abi::status(0, "ok");
#if defined(HDLAB_ENABLE_QUANT_FITQ10) && !HDLAB_FAST_FMAD
    if (impl_->cfg.quant_kind == qlinear::QuantKind::Fitq10) {
        std::fprintf(stderr,
                     "glimmer15: WARNING: built with HDLAB_FAST_FMAD=OFF (slow legacy fallback; rebuild with fast_fmad=ON for full speed)\n");
    }
#endif
    impl_->post_seal_allocs = 0;
    impl_->sealed = true;
    return abi::status(0, "ok");
}

StatusC Driver::stats(const GroupC& g, ArenaLayoutC& l) {
    if (!abi::header(&g) || !abi::header(&l)) return abi::status(1, "invalid stats");
    l.generation = impl_->generation;
    l.layout_id = impl_->layout_id;
    l.sealed = impl_->sealed ? 1u : 0u;
    l.rank_count = 1;
    if (l.ranks && l.rank_capacity >= 1) {
        auto& r = l.ranks[0];
        r = abi::record<RankCapsC>();
        r.rank = 0;
        const uint64_t exact_p = uint64_t(impl_->max_pages) * impl_->cfg.global_page_bytes(64);
        const uint64_t pt_extra = impl_->p_bytes > exact_p ? (impl_->p_bytes - exact_p) : 0ull;
#if HDLAB_ENABLE_DRAFTER
        r.W = impl_->w_bytes + impl_->draft.w_bytes;
        r.F = impl_->f_bytes + impl_->c_bytes + pt_extra + impl_->draft.s_bytes;
#else
        r.W = impl_->w_bytes;
        r.F = impl_->f_bytes + impl_->c_bytes + pt_extra;
#endif
#ifdef HDLAB_ENABLE_VISION
        r.F += impl_->vision_f;
#endif
        r.C = 0;
        r.S_slot = impl_->ring_slot_bytes(impl_->max_chunk_rows);
        r.S = impl_->s_bytes;
        r.P = exact_p;
        r.arena_align = 4096;
        r.state_align = 256;
        r.io_align = 4096;
        r.T = 0;
        r.G = impl_->guard_bytes;
        r.page_tokens = 64;
        r.page_count = impl_->max_pages;
        r.kv_bytes_per_token = impl_->cfg.kv_bytes_per_global_token();
        r.page_bytes = impl_->cfg.global_page_bytes(64);
        r.page_align = 256;
        r.usable_bytes = impl_->avail_vram;
        r.init_peak_bytes = r.W + r.F + r.S + r.P;
        r.serve_peak_bytes = r.init_peak_bytes;
    }
    return abi::status(0, "ok");
}

bool Driver::forward_raw(const int32_t* host_token_ids,
                         const uint32_t* host_positions,
                         const uint32_t* host_slot_ids,
                         uint32_t num_rows,
                         bool compute_logits_all,
                         int32_t* out_greedy_ids,
                         float* host_last_logits_out,
                         std::string* err) {
    if (!impl_->initialized || !host_token_ids || !host_positions || !host_slot_ids || !out_greedy_ids || num_rows == 0 || num_rows > impl_->max_chunk_rows ||
        (compute_logits_all && num_rows > impl_->max_logit_rows)) {
        if (err) *err = "invalid forward_raw rows";
        return false;
    }
    for (uint32_t i = 0; i < num_rows; ++i) {
        if (host_slot_ids[i] >= impl_->max_slots || host_positions[i] / 64u >= impl_->max_pages_per_slot ||
            !impl_->page_bound(host_slot_ids[i], host_positions[i] / 64u)) {
            if (err) *err = "invalid forward_raw slot or position";
            return false;
        }
    }
    const auto wall_t0 = impl_->profile_enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    cudaMemcpyAsync(impl_->d_token_ids, host_token_ids, num_rows * sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_positions, host_positions, num_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(impl_->d_slot_ids, host_slot_ids, num_rows * sizeof(uint32_t), cudaMemcpyHostToDevice, impl_->stream);
    bool uniform_slot = true;
    for (uint32_t i = 1; i < num_rows; ++i) {
        if (host_slot_ids[i] != host_slot_ids[0]) { uniform_slot = false; break; }
    }
    uint32_t num_lg = compute_logits_all ? num_rows : 1u;
    const uint32_t* d_lr_ptr = nullptr;
    if (!compute_logits_all && num_rows > 1u) {
        uint32_t last_idx = num_rows - 1;
        cudaMemcpyAsync(impl_->d_last_rows, &last_idx, sizeof(uint32_t), cudaMemcpyHostToDevice, impl_->stream);
        d_lr_ptr = impl_->d_last_rows;
    }
    if (!impl_->run_forward(host_token_ids, num_rows, d_lr_ptr, num_lg, uniform_slot, err)) return false;
    argmax_f32_batched_kernel<<<num_lg,256,0,impl_->stream>>>(
        impl_->d_logits, impl_->cfg.vocab_size, num_lg, impl_->d_greedy_out, impl_->d_greedy_val);
    if (!cuda_ok(cudaGetLastError())) {
        if (err) *err = "argmax launch failed";
        return false;
    }
    cudaMemcpyAsync(out_greedy_ids, impl_->d_greedy_out, num_lg * sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream);
    if (host_last_logits_out) {
        cudaMemcpyAsync(host_last_logits_out, impl_->d_logits + size_t(num_lg - 1) * impl_->cfg.vocab_size,
                        impl_->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream);
    }
    const bool ok = cuda_ok(cudaStreamSynchronize(impl_->stream));
    if (ok && impl_->profile_enabled) {
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
        impl_->prof_collect(wall_ms);
    }
    return ok;
}

StatusC Driver::step(const GroupC& g, const StepPlanC& p, StepResultC& out) {
    auto& b = *impl_;
    if (!b.owns(g) || !abi::header(&p) || !abi::header(&out))
        return abi::status(2, "step rejected (not sealed)");
    if (b.completion.id.op_id) return abi::status(4);
    if (p.layout_id != b.layout_id) return abi::status(1, "Glimmer KV layout mismatch");
    const bool propose = p.step_kind == 3;
    const bool verify = p.step_kind == 4;
    const char* exact_env = std::getenv("HDLAB_VERIFY_EXACT");
    const bool exact = exact_env && !std::strcmp(exact_env, "1");
    if (p.step_kind > 4 || p.num_rows > b.max_chunk_rows || p.num_slots > out.capacity ||
        (p.num_slots && (!p.slots || !out.results)) || (p.num_rows && (!p.rows || !p.input_token_ids)) ||
        (p.flat_page_ids_len && !p.flat_page_ids) || (p.num_grammar_masks && !p.grammar_masks) ||
        (p.num_rows && !p.step_kind))
        return abi::status(1, "invalid step buffers");
    if (p.num_vision_spans) {
#ifdef HDLAB_ENABLE_VISION
        if (!b.tower || p.step_kind != 1) return abi::status(1,"vision requires loaded tower and prefill");
#else
        return abi::status(1,"vision disabled");
#endif
    }
    if (propose || verify) {
#if HDLAB_ENABLE_DRAFTER
        if (!b.draft.loaded || p.draft_strategy != 8 || !p.num_slots || p.num_slots > b.max_slots ||
            (verify && (p.num_slots > b.verify_slot_limit || !p.verify_words || p.verify_words_len != p.num_rows)))
#endif
            return abi::status(1, "invalid block-tap batch");
    }

    out.generation = p.generation;
    out.group_epoch = p.group_epoch;
    out.step_epoch = p.step_epoch;
    out.next_collective_seq = p.collective_seq + 1;
    out.num_results = p.num_slots;
    out.num_tokens = out.num_topk = 0;
    b.step_error.clear();
    uint32_t samples = 0;
    if (p.num_rows || propose || verify) std::fill(b.seen_slots.begin(), b.seen_slots.end(), 0);
    uint32_t rows = 0;
    uint64_t proposals = 0;
    const uint32_t vocab = b.cfg.vocab_size;
    const uint32_t context = b.max_pages_per_slot * 64u;
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        if (d.slot_id >= b.max_slots || d.row_start != rows || d.row_count > p.num_rows - rows ||
            d.committed_pos > context || d.row_count > context - d.committed_pos ||
            d.page_start > p.flat_page_ids_len || d.page_count > p.flat_page_ids_len - d.page_start ||
            d.page_count > b.max_pages_per_slot - (d.committed_pos + 63) / 64)
            return abi::status(1, "invalid slot range");
        auto& meta = b.leases[d.slot_id].proposal;
        bool use_q = verify && !exact && d.sampler.temperature > 0 && meta.valid &&
                     meta.committed_pos == d.committed_pos && meta.slot_generation == d.slot_generation;
        meta.valid = false; // One-shot, including failed verifies and lease operations.
        if (propose && d.sampler.stop_count && (!p.stop_ids || d.sampler.stop_start > p.stop_ids_len ||
            d.sampler.stop_count > p.stop_ids_len - d.sampler.stop_start))
            return abi::status(1, "invalid proposal stop list");
        if (d.row_count && (d.op == 3 || b.leases[d.slot_id].seeded != b.leases[d.slot_id].committed))
            return abi::status(1, "incomplete checkpoint history");
        if (b.opts.from_manifest && p.num_rows &&
            (!d.row_count || d.slot_generation != b.leases[d.slot_id].owner.slot_generation ||
             d.committed_pos != b.leases[d.slot_id].committed))
            return abi::status(5, "stale step lease");
        if (p.num_rows) {
            if (b.seen_slots[d.slot_id])
                return abi::status(1, "duplicate slot in step");
            b.seen_slots[d.slot_id] = 1;
            // Discard tentative prefill counts after a failed step or rewind.
            auto& lease = b.leases[d.slot_id];
            if (lease.counted > d.committed_pos) lease.counted = lease.unique = 0;
        }
#if HDLAB_ENABLE_DRAFTER
        if (propose || verify) {
            if ((propose && !d.draft_k) || d.draft_k > b.draft_limit ||
                d.row_count != (propose ? 1u : d.draft_k + 1u) ||
                (verify && d.verify_kind != 1 && d.verify_kind != 2) ||
                (verify && d.verify_kind == 2 && d.draft_k > 15))
                return abi::status(1, "invalid block-tap chain");
            if (propose && d.verify_kind == dflash2::kDdtreeMode) {
                if (d.draft_k < 2 || d.draft_k > 15)
                    return abi::status(1, "invalid ddtree draft depth");
            } else if (propose && d.verify_kind &&
                (!(d.verify_kind & 1u) || d.draft_k > 15 || (d.verify_kind >> d.draft_k) ||
                 std::popcount(d.verify_kind) > 4))
                return abi::status(1, "invalid draft branch starts");
            if (propose) proposals += d.draft_k;
        }
#endif
        const bool is_tree = verify && d.verify_kind == 2;
        for (uint32_t j = 0; j < d.row_count; ++j, ++rows) {
            const auto& r = p.rows[rows];
            bool bad_pos = is_tree
                ? (j == 0 ? (r.position != d.committed_pos)
                          : (r.parent_row < d.row_start || r.parent_row >= rows ||
                             r.position != p.rows[r.parent_row].position + 1u))
                : (r.position != d.committed_pos + j);
            bool bad_verify = false;
            if (verify) {
                if (!r.sample || !r.write_mask || r.verify_word_start != rows || r.verify_word_count != 1)
                    bad_verify = true;
                else if (is_tree && bad_pos)
                    bad_verify = true;
                else if (is_tree) {
                    const uint32_t expected_word = j == 0 ? 1u : (p.verify_words[r.parent_row] | (1u << j));
                    if ((j == 0 && r.parent_row != HDLAB_NONE) || p.verify_words[rows] != expected_word)
                        bad_verify = true;
                } else {
                    if (r.parent_row != (j ? rows - 1 : HDLAB_NONE) ||
                        p.verify_words[rows] != (1u << (j + 1)) - 1u)
                        bad_verify = true;
                }
            }
            if (r.slot_index != s || bad_pos || r.token_index >= p.input_tokens_len ||
                uint32_t(p.input_token_ids[r.token_index]) >= vocab ||
                ((propose || verify) && r.token_index != rows) || bad_verify)
                return abi::status(1, "invalid target row or verify mask");
            b.toks[rows] = p.input_token_ids[r.token_index];
            b.pos[rows] = uint32_t(r.position);
            b.sids[rows] = d.slot_id;
            if (verify) b.verify_rows[rows] = {d.row_start, p.verify_words[rows], uint32_t(d.committed_pos + j)};
            if (!propose && r.sample) {
                if (r.grammar_index != HDLAB_NONE &&
                    (r.grammar_index >= p.num_grammar_masks || !p.grammar_masks[r.grammar_index].ptr ||
                     p.grammar_masks[r.grammar_index].bytes != ((vocab + 31u) / 32u) * sizeof(uint32_t)))
                    return abi::status(1, "invalid vocabulary mask");
                b.sample_rows[samples++] = rows;
            }
        }
#if HDLAB_ENABLE_DRAFTER
        if (verify) {
            use_q &= meta.anchor == b.toks[d.row_start];
            if (meta.roots == dflash2::kDdtreeMode) {
                for (uint32_t j = 0; j < d.row_count; ++j) b.row_proposals[d.row_start + j] = nullptr;
                if (use_q && d.row_count <= 16u) {
                    uint8_t orig_local[16]{};
                    bool mapped[16]{};
                    orig_local[0] = 0u;
                    mapped[0] = true;
                    for (uint32_t j = 1u; j < d.row_count; ++j) {
                        const uint32_t vp = p.rows[d.row_start + j].parent_row - d.row_start;
                        if (vp >= j || !mapped[vp]) continue;
                        const uint8_t orig_p = orig_local[vp];
                        for (uint32_t m = 0; m < meta.proposed_k; ++m) {
                            if (meta.proposed_parent[m] == orig_p &&
                                meta.proposed_ids[m] == b.toks[d.row_start + j]) {
                                orig_local[j] = uint8_t(m + 1u);
                                mapped[j] = true;
                                break;
                            }
                        }
                    }
                    for (uint32_t u = 0; u < d.row_count; ++u) {
                        if (!mapped[u]) continue;
                        const uint8_t ou = orig_local[u];
                        const uint8_t q_slot = meta.proposed_q_slot[ou];
                        if (q_slot == 0xffu) continue;
                        bool has_primary = false;
                        for (uint32_t c = u + 1u; c < d.row_count; ++c) {
                            if (p.rows[d.row_start + c].parent_row == d.row_start + u &&
                                b.toks[d.row_start + c] == meta.proposed_chosen[ou]) {
                                has_primary = true;
                                break;
                            }
                        }
                        if (has_primary) {
                            b.row_proposals[d.row_start + u] = b.draft.d_proposals +
                                size_t(d.slot_id) * b.draft.cfg.max_draft_k() + q_slot;
                        }
                    }
                }
            } else {
                // Attach q to the parent predicting its sampled child. Sibling
                // roots are deterministic caches, never proposals. EOS/pruning
                // can remove rows, so recover the original flat proposal index.
                uint32_t qidx = 0;
                for (uint32_t j = 0; j < d.row_count; ++j) {
                    const auto row = d.row_start + j;
                    b.row_proposals[row] = nullptr;
                    if (!use_q || j == d.draft_k) continue;
                    if (j && p.rows[row + 1].parent_row == d.row_start) {
                        while (qidx < meta.proposed_k && (!(meta.roots & (1u << qidx)) ||
                               meta.proposed_ids[qidx] != b.toks[row + 1])) ++qidx;
                        ++qidx;
                        continue;
                    }
                    if (qidx >= meta.proposed_k || (qidx && (meta.roots & (1u << qidx))) ||
                        meta.proposed_ids[qidx] != b.toks[row + 1]) {
                        use_q = false;
                        continue;
                    }
                    b.row_proposals[row] = b.draft.d_proposals +
                        size_t(d.slot_id) * b.draft.cfg.max_draft_k() + qidx++;
                }
            }
        }
#endif
        auto& sr = out.results[s];
        sr = abi::record<SlotResultC>();
        sr.slot_id = d.slot_id;
        sr.seq_id = d.seq_id;
        sr.slot_generation = d.slot_generation;
        sr.cache_salt = d.cache_salt;
        sr.new_committed_pos = sr.rollback_token_cursor = sr.state_restore_cursor = d.committed_pos;
        sr.pending_index = HDLAB_NONE;
        sr.next_rng_offset = d.sampler.rng_offset;
    }
    const uint64_t needed = propose ? proposals : samples;
    if (rows != p.num_rows || samples > b.max_logit_rows ||
        needed > out.token_capacity || (needed && !out.tokens))
        return abi::status(1, "invalid row or output capacity");
    if (!rows) {
        for (uint32_t s = 0; s < p.num_slots; ++s) {
            const auto& d = p.slots[s];
            auto& lease = b.leases[d.slot_id];
            if (d.op == 1 || d.op == 2) {
                lease = {};
                if (d.op == 1) lease.owner = d;
                // Only bound pages are reachable. New deltas or RESTORE
                // upload each valid entry before attention can read it.
                if (b.opts.from_manifest)
                    std::fill_n(b.h_page_tables.data() + size_t(d.slot_id) * b.max_pages_per_slot,
                                b.max_pages_per_slot, -1);
            } else if (d.op == 3) {
                // SEED is chunked sampler history, with no forward rows.
                const auto& a = d.sampler;
                if (p.step_kind || !p.history || !a.history_count || a.history_start > p.history_len ||
                    a.history_count > p.history_len - a.history_start ||
                    d.slot_generation != lease.owner.slot_generation || d.committed_pos != lease.committed ||
                    lease.seeded + a.history_count > lease.committed)
                    return abi::status(1, "invalid checkpoint history");
                auto* dst = b.token_history.data() + size_t(d.slot_id) * context + lease.seeded;
                for (uint32_t j = 0; j < a.history_count; ++j) {
                    const auto token = uint32_t(p.history[a.history_start + j]);
                    if (token >= vocab) return abi::status(1, "invalid checkpoint token");
                    dst[j] = token;
                }
                lease.seeded += a.history_count;
            }
        }
        return abi::status();
    }

#ifdef HDLAB_ENABLE_VISION
    if (p.num_vision_spans && !b.valid_images(p)) return abi::status(1,"invalid vision spans");
#endif
    // On early CUDA errors a partially submitted DMA can still reference
    // pinned step storage. Normal paths already wait for the sampled outputs.
    struct UploadGuard {
        cudaStream_t stream;
        ~UploadGuard() { if (stream) cudaStreamSynchronize(stream); }
    } uploads{b.stream};
#if HDLAB_ENABLE_DRAFTER
    if (propose) {
        auto embed = [&](const int32_t* ids, int32_t* device_ids, uint32_t n, __nv_bfloat16* dst,
                         size_t header_bytes) {
            if (b.use_host_embed) {
                void* start = header_bytes ? static_cast<void*>(device_ids) : static_cast<void*>(dst);
                return b.stage_host_embed(n, ids, &b.step_error, start, header_bytes);
            }
            const size_t bytes = header_bytes ? header_bytes : n * sizeof(int32_t);
            if (!cuda_ok(cudaMemcpyAsync(device_ids, ids, bytes, cudaMemcpyHostToDevice, b.stream))) return false;
            if (b.draft.cfg.is_fitq()) bf16_lin::launch_embed_lookup(b.stream, b.embed_w.bf16, device_ids, n, dst);
            else b.draft_ctx.embed_lookup(b.stream, b.embed_w, device_ids, n, dst);
            return true;
        };
        const bool batched = (p.num_slots > 1 || !b.draft.graphs.empty()) && !b.opts.draft_trace;
        if (batched && !b.draft.propose_blocks(b.stream, embed, b.lm_head_w, b.d_logits, b.max_logit_rows,
                                               p.slots, b.toks.data(), p.num_slots, p.stop_ids, exact, &b.step_error))
            return abi::status(2, b.step_error.empty() ? "DFlash-2 proposal failed" : b.step_error.c_str());
        for (uint32_t s = 0; s < p.num_slots; ++s) {
            const auto& d = p.slots[s];
            auto& sr = out.results[s];
            sr.token_start = out.num_tokens;
            const auto block = b.draft.proposal_block(d, b.toks[d.row_start], 0, p.stop_ids, exact);
            if (!batched && !b.draft.propose_block(b.stream, embed, b.lm_head_w, b.d_logits, b.max_logit_rows,
                                                   block, &b.step_error, b.opts.draft_trace))
                return abi::status(2, b.step_error.empty() ? "DFlash-2 proposal failed" : b.step_error.c_str());
            const auto* picks = b.draft.h_picks.data() + (batched ? sr.token_start : 0);
            const bool is_ddtree = d.verify_kind == dflash2::kDdtreeMode;
            for (uint32_t j = 0; j < d.draft_k; ++j) {
                auto& t = out.tokens[out.num_tokens++];
                t = abi::record<TokenResultC>();
                t.token_id = picks[j].id;
                t.flags = 4;
                t.logprob = d.sampler.logprobs_requested ? picks[j].log_confidence : 0.f;
                t.source_row = d.row_start;
                // DDTree packs local parent index (0..j) into proposal-only TokenResultC.rng_offset
                // without modifying the frozen ABI (SlotResultC.next_rng_offset stays intact).
                t.rng_offset = is_ddtree ? uint64_t(picks[j].parent & dflash2::kDdtreeParentMask)
                                         : d.sampler.rng_offset;
            }
            sr.token_count = d.draft_k;
            auto& meta = b.leases[d.slot_id].proposal;
            if (block.draft_temp > 0 && d.draft_k <= 16) {
                meta = {};
                meta.committed_pos = d.committed_pos;
                meta.slot_generation = d.slot_generation;
                meta.proposed_k = d.draft_k;
                meta.anchor = block.anchor;
                meta.roots = block.roots;
                std::fill_n(meta.proposed_q_slot, 16, uint8_t(0xffu));
                for (unsigned j = 0; j < d.draft_k; ++j) {
                    meta.proposed_ids[j] = picks[j].id;
                    if (is_ddtree) {
                        const uint8_t p_local = uint8_t(picks[j].parent & dflash2::kDdtreeParentMask);
                        meta.proposed_parent[j] = p_local;
                        if ((picks[j].parent & dflash2::kDdtreePrimaryBit) && p_local < 16u) {
                            meta.proposed_q_slot[p_local] = p_local;
                            meta.proposed_chosen[p_local] = picks[j].id;
                        }
                    }
                }
            } else meta = {};
        }
        // Publish only after every block succeeded.
        for (uint32_t s = 0; s < p.num_slots; ++s) {
            auto& meta = b.leases[p.slots[s].slot_id].proposal;
            meta.valid = meta.proposed_k != 0;
        }
        uploads.stream = nullptr;
        return abi::status();
    }
#endif

    // Proposals above use only the assistant ring. Validate target bindings
    // including pending deltas before changing either copy of any page table.
    std::fill(b.page_access.begin(), b.page_access.end(), 0);
    // Include idle slots so a fresh delta cannot overwrite another slot's KV.
    for (size_t slot = 0; slot < b.leases.size(); ++slot) {
        if (b.seen_slots[slot]) continue;
        const auto cut = b.leases[slot].committed;
        for (size_t j = 0; j < (cut + 63) / 64; ++j) {
            auto id = b.h_page_tables[slot * b.max_pages_per_slot + j];
            if (id >= 0) b.page_access[id] = j < cut / 64 ? 1 : 2;
        }
    }
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        const uint32_t first_new = uint32_t((d.committed_pos + 63) / 64);
        for (uint32_t j = 0; j < d.page_count; ++j) {
            const auto phys = p.flat_page_ids[d.page_start + j].id;
            if (phys >= b.max_pages || phys > INT32_MAX) return abi::status(1, "invalid physical page");
        }
        if (!d.row_count) continue;
        const uint32_t end = uint32_t((d.committed_pos + d.row_count + 63) / 64);
        // Global attention also reads the prefix before the first written row.
        for (uint32_t pg = 0; pg < end; ++pg) {
            const bool delta = pg >= first_new && pg - first_new < d.page_count;
            if (!delta && !b.page_bound(d.slot_id, pg)) return abi::status(1, "unbound target page");
            {
                // Only immutable prefix pages may be shared. Include a partially
                // filled last page among the writes, even without a page delta.
                const uint32_t phys = delta ? p.flat_page_ids[d.page_start + (pg - first_new)].id
                    : uint32_t(b.h_page_tables[size_t(d.slot_id) * b.max_pages_per_slot + pg]);
                const bool writes = pg >= d.committed_pos / 64;
                auto& access = b.page_access[phys];
                if (access && (writes || access == 2))
                    return abi::status(1, "aliased writable page");
                access = writes ? 2 : 1;
            }
        }
    }

    // Worker page lists are deltas. A rejected lookahead page is invisible
    // below the cut and will be rebound when another step crosses it.
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        const size_t base = size_t(d.slot_id) * b.max_pages_per_slot + (d.committed_pos + 63) / 64;
        for (uint32_t j = 0; j < d.page_count; ++j) {
            const auto phys = p.flat_page_ids[d.page_start + j].id;
            b.h_page_tables[base + j] = int32_t(phys);
        }
        if (d.page_count && !cuda_ok(cudaMemcpyAsync(b.d_page_tables + base, b.h_page_tables.data() + base,
                d.page_count * sizeof(int32_t), cudaMemcpyHostToDevice, b.stream)))
            return abi::status(2, "page upload failed");
    }
    const uint32_t* indices = samples && samples != rows ? b.d_last_rows : nullptr;
    // Verify validation requires every row to sample. Only uploads and the
    // forward pass see padding. Sampling and tap ingestion retain real counts.
    uint32_t bucket = rows;
    cudaGraphExec_t graph = nullptr;
    if (verify && !indices && samples == rows && !(b.opts.trace && b.opts.trace->on_tensor)) {
        // Bound padding to <= 2x real rows and never cross the 47/48 W4A8 imma_swiglu
        // threshold so sparse partial-capture caches fall back to eager safely.
        const uint32_t max_pad = rows <= (UINT32_MAX / 2u) ? (rows * 2u) : UINT32_MAX;
        const uint32_t pad_limit = (rows <= 47u) ? std::min<uint32_t>(max_pad, 47u) : max_pad;
        for (uint32_t n = rows; n < b.verify_graphs.size() && n <= pad_limit; ++n) {
            if (!b.verify_graphs[n]) continue;
            graph = b.verify_graphs[n];
            bucket = n;
            break;
        }
        for (uint32_t r = rows; r < bucket; ++r) {
            b.toks[r] = 0;
            b.pos[r] = UINT32_MAX;
            b.sids[r] = 0;
            b.verify_rows[r] = {0, 0, 0};
        }
    }
    auto upload = [&](void* dst, const void* src, size_t bytes) {
        return cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, b.stream));
    };
    // A step with sparse samples can span the greedy output region.
    // Those outputs are dead until this step launches argmax. Avoid copying
    // large unused gaps for unusually large chunk capacities.
    const size_t words = bucket * sizeof(uint32_t);
    const size_t row_end = indices ? b.last_offset + samples * sizeof(uint32_t)
                         : verify ? b.verify_offset + bucket * sizeof(VerifyRow)
                                  : b.slot_offset + words;
    if (row_end <= 65536) {
        std::memcpy(b.row_stage, b.toks.data(), words);
        std::memcpy(b.row_stage + b.pos_offset, b.pos.data(), words);
        std::memcpy(b.row_stage + b.slot_offset, b.sids.data(), words);
        if (verify) std::memcpy(b.row_stage + b.verify_offset, b.verify_rows.data(), bucket * sizeof(VerifyRow));
        if (indices) std::memcpy(b.row_stage + b.last_offset, b.sample_rows.data(), samples * sizeof(uint32_t));
        if (!upload(b.d_token_ids, b.row_stage, row_end)) return abi::status(2, "step upload failed");
    } else if (!upload(b.d_token_ids, b.toks.data(), words) ||
               !upload(b.d_positions, b.pos.data(), words) ||
               !upload(b.d_slot_ids, b.sids.data(), words) ||
               (verify && !upload(b.d_verify_rows, b.verify_rows.data(), bucket * sizeof(VerifyRow))) ||
               (indices && !upload(b.d_last_rows, b.sample_rows.data(), samples * sizeof(uint32_t))))
        return abi::status(2, "step upload failed");
    const bool ok =
#ifdef HDLAB_ENABLE_VISION
        p.num_vision_spans
        ? (
#ifdef HDLAB_ENABLE_QUANT_FITQ20
            b.cfg.quant_kind == qlinear::QuantKind::Fitq20
            ? b.run_fitq20(b.toks.data(), rows, indices, samples, p.num_slots == 1, &b.step_error, nullptr, &p) :
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
            b.cfg.quant_kind == qlinear::QuantKind::Fitq10
            ? b.run_fitq(b.toks.data(), rows, indices, samples, p.num_slots == 1, &b.step_error, nullptr, &p) :
#endif
            false)
        :
#endif
        graph
        ? (b.stage_host_embed(bucket, b.toks.data(), &b.step_error) && cuda_ok(cudaGraphLaunch(graph, b.stream)))
        : b.run_forward(b.toks.data(), rows, indices, samples, p.num_slots == 1, &b.step_error,
                        verify ? b.d_verify_rows : nullptr);
    if (!ok)
        return abi::status(2, b.step_error.empty() ? "target forward failed" : b.step_error.c_str());
    if (graph
#ifdef HDLAB_ENABLE_VISION
        && !p.num_vision_spans
#endif
    )
        ++b.verify_graph_hits;

    const uint32_t mask_words = (vocab + 31u) / 32u;
    uint32_t gpu_n = 0, num_masks = 0;
    bool need_tops = false, has_proposal = false;
    std::fill_n(b.row_gpu_idx.begin(), samples, -1);
    if (samples && parallel_sampler_enabled()) {
        uint32_t sample_index = 0;
        size_t count_bytes = 0;
        auto* scratch = b.f_bytes > b.forward_bytes ? b.f_buf : b.c_buf;
        const auto capacity = std::max(b.f_bytes, b.forward_bytes);
        for (uint32_t s = 0; s < p.num_slots; ++s) {
            const auto& d = p.slots[s];
            const auto& a = d.sampler;
            const bool penalties = has_penalties(a);
            uint32_t* counts = nullptr;
            uint32_t prefix = 0;
            uint64_t draws = 0;
            for (uint32_t j = 0; j < d.row_count; ++j) {
                const uint32_t row = d.row_start + j;
                const auto& r = p.rows[row];
                if (!r.sample) continue;
                const uint32_t k = verify ? row : sample_index++;
                const bool tree = verify && d.verify_kind == 2;
                const uint64_t draw = tree ? r.position - d.committed_pos : draws++;
                // A flattened histogram would include other branches. The
                // CPU sampler below counts only the selected path.
                if (tree && penalties) continue;
                if (!penalties && !(a.temperature > 0.f || a.logprobs_requested || r.grammar_index != HDLAB_NONE))
                    continue;

                TokenMask mask{};
                if (r.grammar_index != HDLAB_NONE) {
                    const void* src = p.grammar_masks[r.grammar_index].ptr;
                    uint32_t m = 0;
                    while (m < num_masks && b.mask_sources[m] != src) ++m;
                    if (m == num_masks) {
                        if (m == b.max_slots) continue;
                        b.mask_sources[num_masks++] = src;
                        std::memcpy(b.h_s_mask + size_t(m) * mask_words, src, mask_words * sizeof(uint32_t));
                    }
                    mask = {b.d_s_mask + size_t(m) * mask_words, mask_words};
                }
                if (penalties && !counts) {
                    // Ordinary prefill folds all inputs through the first sampled
                    // row into the histogram. Verify shares only committed history.
                    prefix = verify ? 0u : j + 1u;
                    const auto suffix = d.row_count - prefix;
                    const size_t bytes = align_up((size_t(vocab) + suffix) * sizeof(uint32_t), 8);
                    // Reuse dead forward activations. The upload scratch after
                    // this table is reusable by the next slot on the same stream.
                    const auto max_pairs = std::min<uint64_t>(vocab, d.committed_pos + prefix);
                    if (count_bytes + bytes + max_pairs * sizeof(PenaltyPair) > capacity)
                        continue; // Small custom chunks retain the CPU fallback.
                    counts = reinterpret_cast<uint32_t*>(scratch + count_bytes);
                    count_bytes += bytes;
                    auto* tmp = reinterpret_cast<PenaltyPair*>(scratch + count_bytes);
                    // Each slot owns a pinned list. Validate the reverse index
                    // against the live prefix so lease resets are constant time.
                    const size_t slot = d.slot_id;
                    auto& lease = b.leases[slot];
                    auto* pairs = b.penalty_pairs.data() + slot * std::min(vocab, context);
                    auto* index = b.pair_indices.data() + slot * vocab;
                    auto add = [&](uint32_t id) {
                        auto& i = index[id];
                        if (i >= lease.unique || pairs[i].id != id) {
                            i = lease.unique++;
                            pairs[i] = {id, 0};
                        }
                        ++pairs[i].count;
                    };
                    auto* history = b.token_history.data() + slot * context;
                    for (uint32_t t = lease.counted; t < d.committed_pos; ++t) add(history[t]);
                    for (uint32_t t = 0; t < prefix; ++t) add(uint32_t(b.toks[d.row_start + t]));
                    lease.counted = uint32_t(d.committed_pos) + prefix;
                    const auto n = lease.unique;
                    // Forward overwrites this memory every step, so clear only
                    // active tables. No persistent per-slot VRAM is reserved.
                    if (!cuda_ok(cudaMemsetAsync(counts, 0, vocab * sizeof(uint32_t), b.stream)) ||
                        (n && !upload(tmp, pairs, n * sizeof(PenaltyPair))) ||
                        (suffix && !cuda_ok(cudaMemcpyAsync(counts + vocab, b.d_token_ids + d.row_start + prefix,
                            suffix * sizeof(uint32_t), cudaMemcpyDeviceToDevice, b.stream))))
                        return abi::status(2, "penalty upload failed");
                    if (n) scatter_counts<<<(n + 255) / 256, 256, 0, b.stream>>>(counts, tmp, n);
                }
                const uint64_t offset = a.temperature
                    ? (a.rng_offset <= UINT64_MAX - draw ? a.rng_offset + draw : UINT64_MAX)
                    : a.rng_offset;
                b.row_gpu_idx[k] = int32_t(gpu_n);
                b.h_s_in[gpu_n++] = {b.d_logits + size_t(k) * vocab, vocab, counts, mask, {},
                                     sampling_params(a, offset), counts ? j + 1u - prefix : 0u,
                                     verify ? b.row_proposals[row] : nullptr};
                has_proposal |= verify && b.row_proposals[row];
                need_tops |= a.logprobs_k != 0;
            }
        }
    }

    auto download = [&](void* dst, const void* src, size_t bytes) {
        return cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, b.stream));
    };
    // Keep argmax outside graph capture. Only fallback consumers need it.
    if (gpu_n < samples) {
        argmax_f32_batched_kernel<<<samples,256,0,b.stream>>>(
            b.d_logits,vocab,samples,b.d_greedy_out,b.d_greedy_val);
        if (!cuda_ok(cudaGetLastError())) return abi::status(2,"argmax failed");
    }
    if (gpu_n) {
        const uint64_t stride = b.d_s_scratch_bytes / gpu_n / sizeof(Candidate);
        if (stride > UINT32_MAX || stride * sizeof(Candidate) < sampler_row_bytes(gpu_n))
            return abi::status(1, "insufficient parallel sampler scratch");
        for (uint32_t i = 0; i < gpu_n; ++i)
            b.h_s_buf[i] = {b.d_s_scratch + size_t(i) * stride, uint32_t(stride),
                            b.d_s_top + size_t(i) * sampler_top, sampler_top};
        if ((num_masks && !upload(b.d_s_mask, b.h_s_mask, size_t(num_masks) * mask_words * sizeof(uint32_t))) ||
            !upload(b.d_s_in, b.h_s_in, gpu_n * sizeof(SampleInput)) ||
            !upload(b.d_s_buf, b.h_s_buf, gpu_n * sizeof(SampleBuffers)) ||
            !cuda_ok(launch_sample_parallel(b.d_s_in, b.d_s_buf, b.d_s_out, b.d_s_stat, gpu_n, b.stream, has_proposal,
                                              b.opts.exec_mode == ExecMode::Fast ? b.sms : 0u)) ||
            !download(b.h_s_out, b.d_s_out, gpu_n * sizeof(SampleOutput)) ||
            !download(b.h_s_stat, b.d_s_stat, gpu_n * sizeof(SampleStatus)) ||
            (need_tops && !download(b.h_s_top, b.d_s_top, size_t(gpu_n) * sampler_top * sizeof(Logprob))))
            return abi::status(2, "parallel target sampling failed");
    }
    if ((gpu_n < samples && !download(b.picked.data(), b.d_greedy_out, samples * sizeof(int32_t))) ||
        !cuda_ok(cudaStreamSynchronize(b.stream)))
        return abi::status(2, "target synchronization failed");

    uploads.stream = nullptr;
#if HDLAB_ENABLE_DRAFTER
    const bool batch_ingest = b.draft.loaded && p.num_slots > 1 && b.compact_taps && !b.opts.draft_trace &&
        (b.draft.cfg.quant_kind != qlinear::QuantKind::FractionalQ4 || p.num_rows <= 128);
    using ProjectionRows = dflash2::DFlash2Engine::ProjectionRows;
    uint32_t group_rows[3]{};
#endif
    uint32_t sample_index = 0;
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        const auto& a = d.sampler;
        auto& sr = out.results[s];
        sr.token_start = out.num_tokens;
        auto* history = b.token_history.data() + size_t(d.slot_id) * context;
        const bool penalties = has_penalties(a);
        const bool is_tree = verify && d.verify_kind == 2;
        uint32_t cpu_counted = 0;
        uint8_t accepted_locals[16]{};
        accepted_locals[0] = 0u;
        uint32_t cur_local = 0u;
        for (uint32_t step_i = 0; step_i < d.row_count; ++step_i) {
            const uint32_t j = is_tree ? cur_local : step_i;
            const uint32_t row = d.row_start + j;
            const auto& r = p.rows[row];
            history[r.position] = uint32_t(b.toks[row]);
            if (!r.sample) continue;
            auto& t = out.tokens[out.num_tokens++];
            t = abi::record<TokenResultC>();
            t.source_row = is_tree ? (d.row_start + step_i) : row;
            t.topk_offset = out.num_topk;
            const uint32_t k = verify ? row : sample_index++;
            const int32_t idx = b.row_gpu_idx[k];
            TokenMask mask{};
            if (idx < 0) {
                t.token_id = b.picked[k];
                if (r.grammar_index != HDLAB_NONE)
                    mask = {static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr), mask_words};
            }
            if (idx >= 0 || a.temperature || penalties || a.logprobs_requested ||
                !sampling_detail::allows(mask, uint32_t(t.token_id))) {
                Logprob cpu_top[sampler_top];
                Logprob* top = cpu_top;
                SampleOutput draw{};
                SampleStatus st;
                if (idx >= 0) {
                    st = b.h_s_stat[idx];
                    if (st == SampleStatus::Ok) draw = b.h_s_out[idx];
                    top = b.h_s_top + size_t(idx) * sampler_top;
                } else {
                    if (!cuda_ok(cudaMemcpy(b.host_logits.data(), b.d_logits + size_t(k) * vocab,
                                            vocab * sizeof(float), cudaMemcpyDeviceToHost)))
                        return abi::status(2, "logit download failed");
                    if (penalties) {
                        if (!cpu_counted) std::fill(b.token_counts.begin(), b.token_counts.end(), 0u);
                        while (cpu_counted <= r.position) ++b.token_counts[history[cpu_counted++]];
                    }
                    SampleInput input{b.host_logits.data(), vocab, penalties ? b.token_counts.data() : nullptr,
                                      mask, {}, sampling_params(a, sr.next_rng_offset)};
                    DraftProposal proposal;
                    if (verify && b.row_proposals[row]) {
                        if (!cuda_ok(cudaMemcpy(&proposal, b.row_proposals[row], sizeof(proposal),
                                                cudaMemcpyDeviceToHost)))
                            return abi::status(2, "proposal download failed");
                        input.proposal = &proposal;
                    }
                    st = sample_token(input, {b.candidates.data(), vocab, top, sampler_top}, draw);
                }
                if (st != SampleStatus::Ok ||
                    draw.top_count > out.topk_capacity - out.num_topk || (draw.top_count && !out.topk))
                    return abi::status(1, "invalid target sampler or output capacity");
                t.token_id = int32_t(draw.chosen.token);
                t.logprob = draw.chosen.logprob;
                t.topk_count = draw.top_count;
                sr.next_rng_offset = draw.next_rng_offset;
                for (uint32_t n = 0; n < draw.top_count; ++n) {
                    auto& score = out.topk[out.num_topk++];
                    score = abi::record<LogprobC>();
                    score.token_id = int32_t(top[n].token);
                    score.logprob = top[n].logprob;
                }
            }
            ++sr.token_count;
            t.rng_offset = sr.next_rng_offset;
            bool match = false;
            uint32_t next_local = 0u;
            if (is_tree) {
                for (uint32_t c = cur_local + 1u; c < d.row_count; ++c) {
                    if (p.rows[d.row_start + c].parent_row == row && b.toks[d.row_start + c] == t.token_id) {
                        match = true;
                        next_local = c;
                        break;
                    }
                }
            } else {
                match = verify && j < d.draft_k && t.token_id == b.toks[row + 1];
                next_local = j + 1u;
            }
            t.flags = match ? 1u : 2u;
            if (match) {
                ++sr.accepted_count;
                cur_local = next_local;
                if (is_tree) accepted_locals[sr.accepted_count] = uint8_t(next_local);
            } else {
                sr.pending_index = out.num_tokens - 1;
                if (verify) break;
            }
        }
        const uint32_t advance = verify ? sr.accepted_count + 1u : d.row_count;
        sr.new_committed_pos = sr.rollback_token_cursor = sr.state_restore_cursor = d.committed_pos + advance;
        bool needs_compact = false;
        if (is_tree && advance > 1u) {
            for (uint32_t i = 1u; i < advance; ++i) {
                if (accepted_locals[i] != i) {
                    needs_compact = true;
                    break;
                }
            }
        }
        if (needs_compact) {
            uint64_t src_nibbles = 0, dst_nibbles = 0, local_nibbles = 0;
            uint32_t move_count = 0;
            for (uint32_t i = 0; i < advance; ++i) {
                local_nibbles |= uint64_t(accepted_locals[i]) << (i * 4u);
                if (accepted_locals[i] != i) {
                    src_nibbles |= uint64_t(accepted_locals[i]) << (move_count * 4u);
                    dst_nibbles |= uint64_t(i) << (move_count * 4u);
                    ++move_count;
                }
            }
            b.compact_tree_kv(d.slot_id, uint32_t(d.committed_pos), src_nibbles, dst_nibbles, move_count);
#if HDLAB_ENABLE_DRAFTER
            if (b.draft.loaded) {
                const uint32_t width = b.draft.cfg.hidden_size * b.draft.cfg.num_taps();
                const uint32_t cols = (width & 7u) == 0u ? (width >> 3) : width;
                dflash2::compact_taps_inplace<<<(cols + 255u) / 256u, 256, 0, b.stream>>>(
                    b.draft.d_tap_buf + size_t(d.row_start) * width,
                    b.d_positions + d.row_start, width, uint32_t(d.committed_pos),
                    advance, local_nibbles);
            }
#endif
        }
#if HDLAB_ENABLE_DRAFTER
        if (batch_ingest) {
            const auto count = std::min(advance, b.draft.ring_cap);
            group_rows[ProjectionRows::group(count)] += count;
        } else if (!b.ingest(d.slot_id, d.row_start, advance, &b.step_error))
            return abi::status(2, b.step_error.empty() ? "draft context failed" : b.step_error.c_str());
#endif
    }
#if HDLAB_ENABLE_DRAFTER
    if (batch_ingest) {
        const uint32_t width = b.draft.cfg.hidden_size * b.draft.cfg.num_taps();
        uint32_t cursor[]{0, group_rows[0], group_rows[0] + group_rows[1]};
        for (uint32_t s = 0; s < p.num_slots; ++s) {
            const auto& d = p.slots[s];
            const auto advance = uint32_t(out.results[s].new_committed_pos - d.committed_pos);
            const uint32_t count = std::min(advance, b.draft.ring_cap);
            if (!count) continue;
            const uint32_t first = d.row_start + advance - count;
            auto& dst = cursor[ProjectionRows::group(count)];
            // Target positions and slot IDs are dead after sampling.
            dflash2::gather_context<<<count, 256, 0, b.stream>>>(
                b.draft.d_tap_buf + size_t(first) * width, b.compact_taps + size_t(dst) * width,
                b.d_positions + dst, b.d_slot_ids + dst, width,
                uint32_t(d.committed_pos + advance - count), d.slot_id);
            dst += count;
        }
        const auto total = group_rows[0] + group_rows[1] + group_rows[2];
        if (total && !b.draft.ingest_context_batched(b.stream, b.compact_taps, b.d_positions,
                b.d_slot_ids, total, &b.step_error, {group_rows[0], group_rows[1]}))
            return abi::status(2, b.step_error.empty() ? "batched draft context failed" : b.step_error.c_str());
    }
    // The next forward, proposal and checkpoint DMA all use this stream.
    // No host buffer is read by the pending ingest kernels.
    if (b.draft.loaded && !cuda_ok(cudaGetLastError()))
        return abi::status(2, "draft context launch failed");
#endif
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        auto& lease = b.leases[d.slot_id];
        lease.committed = lease.seeded = out.results[s].new_committed_pos;
    }
    return abi::status();
}

StatusC Driver::enqueue(const GroupC& g, const OffloadC& o, TransferIdC& id) {
    auto& b = *impl_;
    if (!b.owns(g) || !abi::header(&o) || o.layout_id != b.layout_id) return abi::status(5);
    if (b.completion.id.op_id) return abi::status(4);
    const auto layout = b.bundle_layout(b.max_chunk_rows);
    const bool is_vram = (o.direction == 2 || o.direction == 3);
    const bool restore = (o.direction == 1 || o.direction == 3);
    const abi::VramLayout v(o, layout.bundle_page_bytes[0]);
    const bool is_vram_ram = is_vram && o.page_count == v.state_start;
    if (o.direction > 3 || !o.bundle_id || !o.bundle_generation || !o.slot_generation ||
        o.slot_id >= b.max_slots || !o.anchor_pos || o.anchor_pos > uint64_t(b.max_pages_per_slot) * 64 ||
        (o.page_count ? !o.pages : bool(o.pages)) ||
        (is_vram ? (is_vram_ram ? (!b.shm || !v.valid_ram_state(o, layout.bundle_state_bytes[0],
                                                               layout.bundle_align[0], b.shm_extent))
                                : !v.valid(o, layout.bundle_state_bytes[0]))
                 : (!b.shm || !validate_bundle_extent(layout, 1, o.anchor_pos, o.page_count, o.shm_offset,
                                                      o.shm_bytes, b.shm_extent))))
        return abi::status(1, "invalid Glimmer checkpoint extent");

    auto& lease = b.leases[o.slot_id];
    if (restore) lease.proposal.valid = false;
    const auto& owner = lease.owner;
    if (owner.slot_generation != o.slot_generation || owner.state_slot_id != o.state_slot_id ||
        owner.state_generation != o.state_generation || owner.cache_salt != o.cache_salt ||
        owner.namespace_epoch != o.namespace_epoch || lease.committed != (restore ? 0 : o.anchor_pos) ||
        lease.seeded != lease.committed)
        return abi::status(5, "stale Glimmer checkpoint lease");

    const size_t base = size_t(o.slot_id) * b.max_pages_per_slot;
    auto* table = b.h_page_tables.data() + base;
    if (restore || is_vram) {
        std::fill(b.page_access.begin(), b.page_access.end(), 0);
        // A restore writes whole pages. Reject aliases with committed
        // prefixes in other slots as well as repeated destinations.
        for (size_t slot = 0; slot < b.leases.size(); ++slot) {
            const auto count = (b.leases[slot].committed + 63) / 64;
            for (size_t j = 0; j < count; ++j) {
                const auto phys = b.h_page_tables[slot * b.max_pages_per_slot + j];
                if (phys >= 0) b.page_access[phys] |= j < b.leases[slot].committed / 64 ? 1 : 2;
            }
        }
    }
    for (uint32_t j = 0; j < o.page_count; ++j) {
        const auto& page = o.pages[j];
        if (!abi::header(&page) || page.id >= b.max_pages || page.id > INT32_MAX)
            return abi::status(1, "invalid Glimmer checkpoint page");
        auto& access = b.page_access[page.id];
        if (is_vram) {
            const bool source = !restore && v.tail && j == 0;
            const bool shared = restore && j < v.full;
            if (source ? table[v.full] != int32_t(page.id) : shared ? (access & 6) : access)
                return abi::status(1, "invalid VRAM page alias");
            access |= 4;
        } else if (restore ? access != 0 : table[j] != int32_t(page.id)) {
            return abi::status(1, "invalid Glimmer checkpoint page");
        } else if (restore) access = 1;
    }

    const auto swa = b.swa_slot_stride_elems * sizeof(uint16_t);
#if HDLAB_ENABLE_DRAFTER
    const auto plane = b.draft.kv_slot_stride_elems * sizeof(uint16_t);
    const auto planes = b.draft.loaded ? 2u * b.draft.cfg.num_hidden_layers : 0u;
#else
    constexpr uint64_t plane = 0;
    constexpr uint32_t planes = 0;
#endif
    const auto page_bytes = layout.bundle_page_bytes[0];
    const auto state_bytes = layout.bundle_state_bytes[0] - sizeof(GlimmerBundleHeader);
    if (swa + planes * plane != state_bytes) return abi::status(1, "inconsistent Glimmer ring sizes");
    const auto active_swa = active_ring_tokens<TargetPage>(b.cfg.kv_format, o.anchor_pos, b.swa_capacity);
#if HDLAB_ENABLE_DRAFTER
    const auto active_draft = planes ? active_ring_tokens<DraftPage>(
        b.draft.cfg.kv_format, o.anchor_pos, b.draft.ring_cap) : 0u;
#else
    constexpr uint32_t active_draft = 0;
#endif
    const auto target_planes = 2u * b.cfg.num_sliding_layers;
    const auto target_stride = b.swa_layer_stride_elems * sizeof(uint16_t);
    const auto target_bytes = active_swa * kv_row_bytes(b.cfg.kv_format) * b.cfg.num_key_value_heads;
#if HDLAB_ENABLE_DRAFTER
    const auto draft_bytes = active_draft * kv_row_bytes(b.draft.cfg.kv_format) * b.draft.cfg.num_key_value_heads;
#else
    constexpr uint64_t draft_bytes = 0;
#endif
    const auto packed_bytes = target_planes * target_bytes + planes * draft_bytes;
    auto complete = [&] {
        if (restore) {
            lease.counted = lease.unique = 0;
            lease.committed = o.anchor_pos;
            lease.seeded = 0;
        }
        id = {HDLAB_ABI_VERSION, sizeof(id), g.generation, ++b.next_op, o.slot_generation, o.namespace_epoch};
        auto& c = b.completion;
        c = abi::record<CompletionC>();
        c.id = id;
        c.bundle_id = o.bundle_id;
        c.bundle_generation = o.bundle_generation;
        c.completed_rank_mask = 1;
        c.bytes_done = o.shm_bytes;
        c.state = 1;
        c.result = abi::status();
        return abi::status();
    };
    if (is_vram && is_vram_ram) {
        if (packed_bytes > state_bytes) return abi::status(1, "invalid packed ring size");
        auto* image = b.shm + o.shm_offset;
        auto* state = image + sizeof(GlimmerVramStateHeader);
        GlimmerVramStateHeader h{0x48444c4731565231ULL, 2, o.layout_id, o.anchor_pos,
            o.bundle_id, o.bundle_generation, o.cache_salt, o.namespace_epoch, active_swa,
            active_draft, swa, planes * plane, o.shm_bytes, 0,
            v.kv_digest(o, [&](size_t i) { return table[i]; }), {}, 0};
        auto sign_vram_ram = [&] {
            h.reserved[0] = checksum(state, packed_bytes);
            h.header_checksum = 0xcbf29ce484222325ULL;
            for (size_t i = 0; i < offsetof(GlimmerVramStateHeader, header_checksum); ++i)
                h.header_checksum = (h.header_checksum ^ reinterpret_cast<const uint8_t*>(&h)[i]) * 0x100000001b3ULL;
        };
        if (restore) {
            // Verify header + payload checksum before touching any device state.
            sign_vram_ram();
            if (std::memcmp(image, &h, sizeof(h)))
                return abi::status(1, "invalid Glimmer VRAM RAM-state header");
        } else {
            std::memset(image, 0, sizeof(h));
        }
        auto page = [&](PageRefC ref) { return b.p_buf + ref.id * page_bytes; };
        bool ok = true;
        if (v.tail) {
            const auto* pair = o.pages + v.state_start - 2;
            ok = cuda_ok(cudaMemcpyAsync(page(pair[!restore]), page(pair[restore]), page_bytes,
                                         cudaMemcpyDeviceToDevice, b.stream));
        }
        if (ok && restore) {
            for (size_t i = 0; i < v.k; ++i) table[i] = int32_t(o.pages[i].id);
            ok = cuda_ok(cudaMemcpyAsync(b.d_page_tables + base, table, v.k * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, b.stream));
        }
        if (ok) {
            ok = b.transfer_ram(o, nullptr, state, nullptr, swa, target_bytes, target_stride,
                                target_planes, planes, draft_bytes);
        } else {
            cudaStreamSynchronize(b.stream);
        }
        if (!ok) {
            if (restore) std::fill_n(table, v.k, -1);
            return abi::status(2, "Glimmer VRAM RAM-state copy failed");
        }
        if (!restore) {
            sign_vram_ram();
            std::memcpy(image, &h, sizeof(h));
        }
        return complete();
    }
    if (is_vram) {
        const auto* states = o.pages + v.state_start;
        GlimmerVramStateHeader h{0x48444c4731565231ULL, 1, o.layout_id, o.anchor_pos,
            o.bundle_id, o.bundle_generation, o.cache_salt, o.namespace_epoch, active_swa,
            active_draft, swa, planes * plane, o.shm_bytes, v.state_count,
            v.kv_digest(o, [&](size_t i) { return table[i]; }), {}, 0};
        h.header_checksum = 0xcbf29ce484222325ULL;
        for (size_t i = 0; i < offsetof(GlimmerVramStateHeader, header_checksum); ++i)
            h.header_checksum = (h.header_checksum ^ reinterpret_cast<const uint8_t*>(&h)[i]) * 0x100000001b3ULL;
        if (packed_bytes > state_bytes) return abi::status(1, "invalid packed ring size");
        auto page = [&](PageRefC ref) { return b.p_buf + ref.id * page_bytes; };
        bool ok = true;
        if (restore) {
            GlimmerVramStateHeader saved{};
            if (!cuda_ok(cudaMemcpyAsync(&saved, page(states[0]), sizeof(saved), cudaMemcpyDeviceToHost, b.stream)) ||
                !cuda_ok(cudaStreamSynchronize(b.stream))) return abi::status(2, "VRAM header read failed");
            if (std::memcmp(&saved, &h, sizeof(h))) return abi::status(1, "invalid Glimmer VRAM header");
        } else {
            ok = cuda_ok(cudaMemcpyAsync(page(states[0]), &h, sizeof(h), cudaMemcpyHostToDevice, b.stream));
        }
        if (ok && v.tail) {
            const auto* pair = states - 2;
            ok = cuda_ok(cudaMemcpyAsync(page(pair[!restore]), page(pair[restore]), page_bytes,
                                         cudaMemcpyDeviceToDevice, b.stream));
        }
        if (ok && restore) {
            for (size_t i = 0; i < v.k; ++i) table[i] = int32_t(o.pages[i].id);
            ok = cuda_ok(cudaMemcpyAsync(b.d_page_tables + base, table, v.k * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, b.stream));
        }
        // Scatter and gather the same compact plane prefixes as the RAM image.
        uint64_t cursor = sizeof(h);
        auto exchange = [&](void* data, uint64_t bytes) {
            auto* ptr = static_cast<uint8_t*>(data);
            while (ok && bytes) {
                auto* chunk = page(states[cursor / page_bytes]) + cursor % page_bytes;
                auto n = std::min<uint64_t>(bytes, page_bytes - cursor % page_bytes);
                ok = cuda_ok(cudaMemcpyAsync(restore ? ptr : chunk, restore ? chunk : ptr,
                                             n, cudaMemcpyDeviceToDevice, b.stream));
                cursor += n;
                ptr += n;
                bytes -= n;
            }
        };
        auto* target = b.s_buf + o.slot_id * swa;
        if (target_bytes == target_stride) exchange(target, target_planes * target_stride);
        else for (uint32_t i = 0; i < target_planes; ++i)
            exchange(target + i * target_stride, target_bytes);
#if HDLAB_ENABLE_DRAFTER
        for (uint32_t i = 0; i < planes; ++i)
            exchange(b.draft.kv_ring_base + i * b.draft.kv_layer_stride_elems +
                     o.slot_id * b.draft.kv_slot_stride_elems, draft_bytes);
#endif
        if (!cuda_ok(cudaStreamSynchronize(b.stream)) || !ok) {
            if (restore) std::fill_n(table, v.k, -1);
            return abi::status(2, "Glimmer VRAM copy failed");
        }
        return complete();
    }
    auto* image = b.shm + o.shm_offset;
    auto* state = image + sizeof(GlimmerBundleHeader);
    auto* pages = state + state_bytes;
    // V3 packs plane prefixes together. Global pages retain their fixed offset.
    GlimmerBundleHeader header{0x48444C4731354231ULL, 3, o.layout_id, o.anchor_pos, o.page_count,
                               swa, planes * plane, page_bytes, o.bundle_id, o.bundle_generation,
                               o.cache_salt, o.namespace_epoch, 0, 0, active_swa, active_draft, {}, 0};
    auto sign = [&] {
        header.state_checksum = checksum(state, packed_bytes);
        header.pages_checksum = checksum(pages, o.page_count * page_bytes);
        header.header_checksum = checksum(reinterpret_cast<const uint8_t*>(&header),
                                          offsetof(GlimmerBundleHeader, header_checksum));
    };
    if (restore) {
        // Rebuild the entire expected header before touching any device state.
        sign();
        if (std::memcmp(image, &header, sizeof(header))) return abi::status(1, "invalid Glimmer checkpoint");
    } else {
        std::memset(image, 0, sizeof(header));
    }

    if (!b.transfer_ram(o,pages,state,table,swa,target_bytes,target_stride,target_planes,planes,draft_bytes)) {
        if (restore) std::fill_n(table, b.max_pages_per_slot, -1);
        return abi::status(2, "Glimmer checkpoint copy failed");
    }
    if (!restore) {
        sign();
        std::memcpy(image, &header, sizeof(header));
    }
    return complete();
}

StatusC Driver::poll(const GroupC& g, const TransferIdC& id, CompletionC& c) {
    if (!impl_->pending(g, id)) return abi::status(5);
    c = impl_->completion;
    impl_->completion = {};
    return abi::status();
}

StatusC Driver::cancel(const GroupC& g, const TransferIdC& id) {
    if (!impl_->pending(g, id)) return abi::status(5);
    // Transfer completes synchronously in enqueue(); leave its true completion state for poll().
    return abi::status();
}

StatusC Driver::shutdown(const GroupC&) { impl_->cleanup(); return abi::status(0, "ok"); }

} // namespace hdlab::glimmer15
