#include "abi/platform_handle.hpp"
#include "core/sampling_parallel.hpp"
#include "core/static_arena.hpp"
#include "gemma4_kernels.cuh"
#include "models/gemma4/gemma4_driver.hpp"
#include "quant/bf16/bf16_linear.cuh"
#include "quant/safetensors/safetensors.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace hdlab::gemma4 {

namespace {
constexpr uint64_t align_up(uint64_t n, uint64_t a) {
    return (n + a - 1) & ~(a - 1);
}

constexpr uint64_t features = abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE;

struct alignas(256) Gemma4VramStateHeader {
    uint64_t magic, version, layout_id, anchor_pos, bundle_id, bundle_generation, cache_salt, namespace_epoch;
    uint64_t active_swa_tokens, reserved0, swa_bytes, reserved1, packed, state_count, kv_pages_digest;
    uint64_t reserved[16], header_checksum;
};
static_assert(sizeof(Gemma4VramStateHeader) == 256);

struct alignas(256) Gemma4BundleHeader {
    uint64_t magic, version, layout_id, anchor_pos, page_count;
    uint64_t s_slot_bytes, reserved_slot_bytes, page_bytes;
    uint64_t bundle_id, bundle_generation, cache_salt, namespace_epoch;
    uint64_t state_checksum, pages_checksum, active_swa_tokens, reserved_tokens, reserved[15], header_checksum;
};
static_assert(sizeof(Gemma4BundleHeader) == 256);

uint64_t checksum(const uint8_t* data, uint64_t size) {
    constexpr uint64_t m = 1099511628211ull;
    uint64_t h[4] = {14695981039346656037ull, 0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull};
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
    for (; i < size; ++i)
        r = (r ^ data[i]) * m;
    return r;
}

struct PenaltyPair {
    uint32_t id, count;
};

__global__ void scatter_counts(uint32_t* counts, const PenaltyPair* pairs, uint32_t size) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) counts[pairs[i].id] = pairs[i].count;
}

constexpr uint32_t decode_rows = 16u;

constexpr unsigned split_limit = 32;
constexpr uint32_t sampler_top = 20;

uint64_t sampler_row_bytes(uint32_t rows) {
    // Match sampling_parallel.cuh, including padding to double alignment.
    constexpr uint64_t part_bytes = 24 + 256 * 24; // header + Bin histogram
    constexpr uint64_t work_bytes = 8 + 1024 * 16; // used + Item array
    return align_up(sampling_parts(rows) * part_bytes + work_bytes, sizeof(Candidate));
}

bool has_penalties(const SamplerC& a) {
    return (a.repetition_penalty && a.repetition_penalty != 1.f) || a.presence_penalty || a.frequency_penalty;
}

SamplingParams sampling_params(const SamplerC& a, uint64_t offset) {
    return {a.temperature,
            a.top_p,
            a.min_p,
            a.repetition_penalty ? a.repetition_penalty : 1.f,
            a.presence_penalty,
            a.frequency_penalty,
            a.top_k,
            a.logprobs_k,
            bool(a.logprobs_requested),
            a.rng_seed,
            offset};
}

struct ComputeScratch {
    uint64_t o_hid, o_nrm, o_q, o_k, o_v, o_aout, o_pout;
    uint64_t o_mg, o_mu, o_lgt, o_tid, o_pos;
    uint64_t o_sid, o_go, o_lr, bytes;

    uint64_t o_s_in, o_s_buf, o_s_out, o_s_stat, o_s_top, o_s_mask, o_s_scratch;
    uint64_t scratch_bytes{};

    ComputeScratch(const ModelConfig& cfg, uint32_t max_chunk_rows, uint32_t max_logit_rows, uint32_t max_slots) {
        const uint32_t H = cfg.hidden_size;
        const uint32_t I = cfg.intermediate_size;
        const uint32_t Q = cfg.num_attention_heads * cfg.global_head_dim;
        const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
        const uint32_t V = cfg.vocab_size;
        uint64_t co = 0;
        auto reserve_c = [&](uint64_t bytes) -> uint64_t {
            uint64_t off = align_up(co, 256);
            co = off + bytes;
            return off;
        };
        o_hid = reserve_c(uint64_t(max_chunk_rows) * H * 2);
        o_nrm = reserve_c(uint64_t(max_chunk_rows) * H * 2);
        o_q = reserve_c(uint64_t(max_chunk_rows) * Q * 2);
        o_k = reserve_c(uint64_t(max_chunk_rows) * KV * 2);
        o_v = reserve_c(uint64_t(max_chunk_rows) * KV * 2);
        o_aout = reserve_c(uint64_t(max_chunk_rows) * Q * 2);
        o_pout = reserve_c(uint64_t(max_chunk_rows) * H * 2);
        o_mg = reserve_c(uint64_t(max_chunk_rows) * I * 2);
        o_mu = reserve_c(uint64_t(max_chunk_rows) * I * 2);
        o_lgt = reserve_c(uint64_t(max_logit_rows) * V * sizeof(float));
        o_tid = reserve_c(uint64_t(max_chunk_rows) * sizeof(int32_t));
        o_pos = reserve_c(uint64_t(max_chunk_rows) * sizeof(uint32_t));
        o_sid = reserve_c(uint64_t(max_chunk_rows) * sizeof(uint32_t));
        o_go = reserve_c(uint64_t(max_logit_rows) * sizeof(int32_t));
        o_lr = reserve_c(uint64_t(max_logit_rows) * sizeof(uint32_t));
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

bool cuda_ok(cudaError_t e) {
    return e == cudaSuccess;
}

bool env_use_graph() {
    if (const char* v = std::getenv("HDLAB_GEMMA4_GRAPH")) {
        if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) return false;
        if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0) return true;
    }
    return true;
}

template <class T> struct PinnedArray {
    T* ptr{};
    PinnedArray() = default;
    PinnedArray(const PinnedArray&) = delete;
    ~PinnedArray() { reset(); }
    void reset() {
        if (ptr) cudaFreeHost(ptr);
        ptr = nullptr;
    }
    bool allocate(size_t n) {
        reset();
        return !n || cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault) == cudaSuccess;
    }
    T* data() { return ptr; }
    T& operator[](size_t i) { return ptr[i]; }
};

constexpr uint64_t split_bytes = decode_rows * 32 * split_limit * sizeof(AttentionPartial);
struct LayerWeights {
    const B *input{}, *post{}, *pre{}, *output{}, *scalar{}, *qn{}, *kn{}, *q{}, *k{}, *v{}, *o{}, *gate{}, *up{},
        *down{};
};
} // namespace
bool model_name(std::string_view name) {
    return name == "gemma-4-31b" || name == "gemma4-31b" || name == "gemma4" || name == "gemma-4-31b-it" ||
           name == "gemma-4-31b-bf16";
}
bool configure(const abi::ManifestSpec& s, DriverOptions& out) {
    if (s.cp_kv_degree != 1 || s.mock || !model_name(s.model) || s.checkpoint_dir.empty()) return false;
    out.checkpoint_dir = s.checkpoint_dir;
    out.available_bytes = s.available_bytes;
    out.exec_mode = (s.exec_mode == "strict" || s.exec_mode == "Strict") ? ExecMode::Strict : ExecMode::Fast;

    if (s.quant != "bf16" || s.drafter_mode != "off" || s.vision_enabled ||
        (s.kv_format != "bf16" && s.kv_format != "Bf16"))
        return false;
    out.from_manifest = true;
    return true;
}
struct Driver::Impl {
    DriverOptions opts;
    ModelConfig cfg;
    int device{0};
    unsigned sms{1};
    uint64_t avail_vram{};
    uint64_t group_id{1};
    uint64_t generation{0};
    uint64_t layout_id{0};
    bool initialized{false};
    bool sealed{false};
    uint8_t* shm{};
    uint64_t shm_extent{}, next_op{};
    CompletionC completion{};
    struct Lease {
        SlotStepDescC owner{};
        uint64_t committed{}, seeded{};
        uint32_t counted{}, unique{};
    };
    std::vector<Lease> leases;

    bool owns(const GroupC& g) const {
        return abi::header(&g) && sealed && g.id == group_id && g.generation == generation;
    }
    bool pending(const GroupC& g, const TransferIdC& id) const {
        return owns(g) && id.op_id && !std::memcmp(&completion.id, &id, sizeof(id));
    }

    BundleLayout bundle_layout(uint32_t rows) const {
        BundleLayout layout{};
        layout.bundle_align[0] = 256;
        layout.bundle_state_bytes[0] = sizeof(Gemma4BundleHeader) + align_up(ring_slot_bytes(rows), 256);
        layout.bundle_page_bytes[0] = cfg.global_page_bytes(64);
        return layout;
    }
    uint64_t post_seal_allocs{0};

    cudaStream_t stream{};
    uint32_t swa_capacity{};
    uint32_t max_logit_rows{};
    uint64_t guard_bytes{};
    AttentionPartial* partials{};
    PinnedArray<int32_t> toks, picked;
    PinnedArray<uint32_t> pos, sids, sample_rows;
    std::vector<uint8_t> seen_slots, page_access;
    std::vector<int32_t> row_gpu_idx;
    std::vector<const void*> mask_sources;
    static constexpr size_t slab_bytes = 4u << 20;
    PinnedArray<uint8_t> bounce;
    cudaEvent_t slab_done[2]{};
    uint64_t forward_bytes{};
    uint8_t* sampler_stage{};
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

    uint64_t ring_slot_bytes(uint32_t rows) const { return cfg.swa_ring_bytes_per_slot(rows); }

    uint64_t kv_layout_id(uint32_t rows) const {
        return (uint64_t(cfg.ring_capacity(rows)) << 32) | 0x47345631ull;
    }
    const B *embed_w{}, *lm_head_w{};
    // Arena allocations (single static allocations at init() time; ZERO post-seal allocations)
    uint8_t* w_buf{};
    uint64_t w_bytes{};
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

    const __nv_bfloat16* final_norm{};
    std::vector<LayerWeights> layers;

    // KV cache pointers inside s_buf (sliding) and p_buf (global)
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

    std::array<cudaGraphExec_t, decode_rows + 1> decode_graphs{};
    // Activations inside c_buf
    __nv_bfloat16* d_hidden{};
    __nv_bfloat16* d_norm{};
    __nv_bfloat16* d_q{};
    __nv_bfloat16* d_k{};
    __nv_bfloat16* d_v{};
    __nv_bfloat16* d_attn_out{};
    __nv_bfloat16* d_proj_out{};
    __nv_bfloat16* d_mlp_gate{};
    __nv_bfloat16* d_mlp_up{};
    float* d_logits{};
    int32_t* d_token_ids{};
    uint32_t* d_positions{};
    uint32_t* d_slot_ids{};
    int32_t* d_greedy_out{};
    // Preallocated sampler buffers
    uint32_t* d_last_rows{};

    void note_allocation() {
        if (sealed) ++post_seal_allocs;
    }

    cudaError_t allocate(uint8_t** ptr, uint64_t bytes) {
        note_allocation();
        return cudaMalloc(ptr, bytes);
    }

    // Walk one schema for both the VRAM estimate and the actual upload.
    uint64_t weights(const safetensors::Checkpoint* ckpt = nullptr, std::string* err = nullptr) {
        uint64_t offset = 0;
        layers.resize(cfg.num_hidden_layers);
        auto tensor = [&](const B*& dst, const std::string& name, unsigned n, unsigned k = 0) {
            uint64_t size = 2ull * n * (k ? k : 1);
            if (ckpt) {
                auto t = ckpt->find("model.language_model." + name);
                if (!t || t->dtype != safetensors::Dtype::BF16 || t->nbytes != size ||
                    t->shape.size() != (k ? 2 : 1) || t->shape[0] != n || (k && t->shape[1] != k) ||
                    !cuda_ok(cudaMemcpy(w_buf + offset, t->data, size, cudaMemcpyHostToDevice))) {
                    if (err) *err = "invalid or failed BF16 upload: " + name;
                    return false;
                }
                dst = reinterpret_cast<B*>(w_buf + offset);
            }
            offset += align_up(size, 256);
            return true;
        };
        if (!tensor(embed_w, "embed_tokens.weight", V, H) || !tensor(final_norm, "norm.weight", H)) return 0;
        lm_head_w = embed_w;
        for (unsigned l = 0; l < layers.size(); l++) {
            auto& w = layers[l];
            bool sliding = cfg.is_sliding[l];
            unsigned d = sliding ? 256 : 512, q = 32 * d, kv = sliding ? 4096 : 2048;
            auto prefix = "layers." + std::to_string(l) + ".";
            auto att = prefix + "self_attn.", mlp = prefix + "mlp.";
            if (!tensor(w.input, prefix + "input_layernorm.weight", H) ||
                !tensor(w.post, prefix + "post_attention_layernorm.weight", H) ||
                !tensor(w.pre, prefix + "pre_feedforward_layernorm.weight", H) ||
                !tensor(w.output, prefix + "post_feedforward_layernorm.weight", H) ||
                !tensor(w.scalar, prefix + "layer_scalar", 1) || !tensor(w.qn, att + "q_norm.weight", d) ||
                !tensor(w.kn, att + "k_norm.weight", d) || !tensor(w.q, att + "q_proj.weight", q, H) ||
                !tensor(w.k, att + "k_proj.weight", kv, H) ||
                (sliding && !tensor(w.v, att + "v_proj.weight", kv, H)) ||
                !tensor(w.o, att + "o_proj.weight", H, q) || !tensor(w.gate, mlp + "gate_proj.weight", I, H) ||
                !tensor(w.up, mlp + "up_proj.weight", I, H) || !tensor(w.down, mlp + "down_proj.weight", H, I))
                return 0;
        }
        return align_up(offset, 4096);
    }
    bool upload_weights(std::string* err) {
        safetensors::Checkpoint ckpt;
        if (!ckpt.open_dir(
                opts.checkpoint_dir, [](std::string_view key) { return key.starts_with("model.language_model."); },
                err))
            return false;
        w_bytes = weights();
        if (!cuda_ok(allocate(&w_buf, w_bytes))) {
            if (err) *err = "cudaMalloc W failed";
            return false;
        }
        return weights(&ckpt, err) == w_bytes;
    }
    bool allocate_arenas(const ArenaConfigC& ac, std::string* err) {
        max_slots = std::max(1u, ac.n_active + ac.n_pm + ac.n_transit);
        max_chunk_rows = std::max(32u, ac.chunk_tokens ? ac.chunk_tokens : 1024u);

        guard_bytes = ac.guard_bytes ? ac.guard_bytes : (512ull << 20);
        swa_capacity = cfg.ring_capacity(max_chunk_rows);
        seen_slots.resize(max_slots);
        if (!toks.allocate(max_chunk_rows) || !pos.allocate(max_chunk_rows) || !sids.allocate(max_chunk_rows) ||
            !sample_rows.allocate(max_chunk_rows) || !bounce.allocate(2 * slab_bytes)) {
            if (err) *err = "pinned host buffer allocation failed";
            return false;
        }
        for (auto& event : slab_done) {
            if (!event && !cuda_ok(cudaEventCreateWithFlags(&event, cudaEventDisableTiming))) {
                if (err) *err = "checkpoint slab event creation failed";
                return false;
            }
        }

        host_logits.resize(V);
        candidates.resize(V);
        token_counts.resize(V);

        if (!upload_weights(err)) return false;
        f_bytes = split_bytes;
        if (!cuda_ok(allocate(&f_buf, f_bytes))) {
            if (err) *err = "cudaMalloc F arena failed";
            return false;
        }
        partials = reinterpret_cast<AttentionPartial*>(f_buf);
        max_logit_rows = ac.logits_rows ? ac.logits_rows : std::max(max_slots, 16u);
        if (!picked.allocate(max_logit_rows)) return false;
        const ComputeScratch compute(cfg, max_chunk_rows, max_logit_rows, max_slots);
        c_bytes = compute.bytes;
        if (!cuda_ok(allocate(&c_buf, c_bytes))) {
            if (err) *err = "cudaMalloc C arena failed";
            return false;
        }
        forward_bytes = compute.o_lgt;
        d_hidden = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_hid);
        d_norm = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_nrm);
        d_q = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_q);
        d_k = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_k);
        d_v = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_v);
        d_attn_out = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_aout);
        d_proj_out = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_pout);
        d_mlp_gate = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_mg);
        d_mlp_up = reinterpret_cast<__nv_bfloat16*>(c_buf + compute.o_mu);
        d_logits = reinterpret_cast<float*>(c_buf + compute.o_lgt);
        d_token_ids = reinterpret_cast<int32_t*>(c_buf + compute.o_tid);
        d_positions = reinterpret_cast<uint32_t*>(c_buf + compute.o_pos);
        d_slot_ids = reinterpret_cast<uint32_t*>(c_buf + compute.o_sid);
        d_greedy_out = reinterpret_cast<int32_t*>(c_buf + compute.o_go);
        d_last_rows = reinterpret_cast<uint32_t*>(c_buf + compute.o_lr);

        row_gpu_idx.resize(max_logit_rows);
        mask_sources.resize(max_slots);
        // Mirror only the transfer region of C in pinned memory.
        if (!cuda_ok(cudaHostAlloc(&sampler_stage, compute.o_s_scratch - compute.o_s_in, cudaHostAllocDefault))) {
            if (err) *err = "cudaHostAlloc sampler stage failed";
            return false;
        }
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
        d_s_scratch = reinterpret_cast<Candidate*>(c_buf + compute.o_s_scratch);
        d_s_scratch_bytes = compute.scratch_bytes;

        swa_layer_stride_elems = uint64_t(swa_capacity) * 4096;
        const uint64_t s_per_slot = align_up(ring_slot_bytes(max_chunk_rows), 256);
        swa_slot_stride_elems = s_per_slot / sizeof(uint16_t);
        s_bytes = s_per_slot * max_slots;
        if (!cuda_ok(allocate(&s_buf, s_bytes))) {
            if (err) *err = "cudaMalloc S arena failed";
            return false;
        }
        if (!cuda_ok(cudaMemset(s_buf, 0, s_bytes))) return false;
        swa_kv_base = reinterpret_cast<__nv_bfloat16*>(s_buf);

        const uint64_t page_bytes = cfg.global_page_bytes(64);
        global_layer_stride_elems = 64ull * 2048;
        global_page_stride_elems = uint64_t(cfg.num_global_layers) * 2ull * global_layer_stride_elems;
        uint64_t req_pages = ac.pages ? ac.pages : 0u;
        if (req_pages == 0) {
            size_t free_b = 0, tot_b = 0;
            cudaMemGetInfo(&free_b, &tot_b);
            const uint64_t guard = ac.guard_bytes ? ac.guard_bytes : (512ull << 20);
            const uint64_t reserve = guard + align_up(uint64_t(max_slots) * max_context_pages(cfg) * sizeof(int32_t), 4096);
            const uint64_t fixed = w_bytes + f_bytes + c_bytes + s_bytes;
            const uint64_t budget = std::min<uint64_t>(free_b, avail_vram > fixed ? avail_vram - fixed : 0);
            req_pages = budget > reserve ? (budget - reserve) / page_bytes : 0;
            if (req_pages < max_slots) {
                if (err) *err = "insufficient memory for KV pages and guard";
                return false;
            }
        }
        max_pages = uint32_t(req_pages);
        page_access.resize(max_pages);
        leases.resize(max_slots);
        max_pages_per_slot = table_width(cfg, max_pages);
        const uint64_t pt_bytes = align_up(uint64_t(max_slots) * max_pages_per_slot * sizeof(int32_t), 4096);
        p_bytes = align_up(uint64_t(max_pages) * page_bytes + pt_bytes, 4096);
        if (!cuda_ok(allocate(&p_buf, p_bytes))) {
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            if (err) {
                char buf[160];
                std::snprintf(
                    buf, sizeof(buf),
                    "cudaMalloc P failed: req=%lluMiB free=%lluMiB W=%lluMiB F=%lluMiB C=%lluMiB S=%lluMiB",
                    (unsigned long long)(p_bytes >> 20), (unsigned long long)(fb >> 20),
                    (unsigned long long)(w_bytes >> 20), (unsigned long long)(f_bytes >> 20),
                    (unsigned long long)(c_bytes >> 20), (unsigned long long)(s_bytes >> 20));
                *err = buf;
            }
            return false;
        }
        global_kv_base = reinterpret_cast<__nv_bfloat16*>(p_buf);
        d_page_tables = reinterpret_cast<int32_t*>(p_buf + uint64_t(max_pages) * page_bytes);
        h_page_tables.assign(size_t(max_slots) * max_pages_per_slot, -1);
        // Assign identity default pages for standalone mode
        uint32_t next_p = 0;
        for (uint32_t s = 0; !opts.from_manifest && s < max_slots && next_p < max_pages; ++s) {
            const uint32_t per = std::min(max_pages_per_slot, (max_pages - next_p) / (max_slots - s));
            for (uint32_t j = 0; j < per; ++j)
                h_page_tables[size_t(s) * max_pages_per_slot + j] = int32_t(next_p++);
        }
        if (!cuda_ok(cudaMemcpy(d_page_tables, h_page_tables.data(), h_page_tables.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice)))
            return false;

        token_history.resize(size_t(max_slots) * max_pages_per_slot * 64u);
        pair_indices.resize(size_t(max_slots) * V);
        if (!penalty_pairs.allocate(size_t(max_slots) * std::min(V, max_pages_per_slot * 64u))) return false;

        if (env_use_graph() && !opts.trace) prepare_decode_graphs();
        initialized = true;
        return true;
    }
    template <unsigned D> void attend(unsigned l, unsigned rows, const LayerWeights& w) {
        constexpr bool global = D == 512;
        Cache c{global ? global_kv_base + 2 * cfg.global_idx[l] * global_layer_stride_elems
                       : swa_kv_base + 2 * cfg.sliding_idx[l] * swa_layer_stride_elems,
                d_page_tables,
                d_slot_ids,
                d_positions,
                global ? global_page_stride_elems : swa_slot_stride_elems,
                global ? global_layer_stride_elems : swa_layer_stride_elems,
                max_pages_per_slot,
                swa_capacity};
        gemma4_qk_norm_rope_store_kv_kernel<D, global, global>
            <<<dim3(global ? 36 : 48, rows), D / 2, 0, stream>>>(d_q, d_k, d_v, w.qn, w.kn, c);
        constexpr unsigned heads = 32 / group_size<D>, threads = 32 * group_size<D>;
        if (rows <= decode_rows) {
            constexpr unsigned limit = global ? split_limit : 4;
            gemma4_attn_decode_split_kernel<D><<<dim3(heads, rows, limit), threads, 0, stream>>>(d_q, c, partials);
            gemma4_attn_merge_kernel<D><<<rows * 32, D / 2, 0, stream>>>(partials, d_positions, limit, d_attn_out);
        } else {
            constexpr unsigned R = tile_rows<D>;
            gemma4_attn_prefill_kernel<D><<<dim3(heads, (rows + R - 1) / R), threads * R, 0, stream>>>(
                d_q, c, d_attn_out, rows);
        }
    }
    template <class T> bool linear(const B* w, unsigned n, unsigned k, const B* x, unsigned rows, T* out) {
        return bf16_lin::launch_linear(stream, sms, {reinterpret_cast<const uint16_t*>(w), n, k}, x, rows, out);
    }
    // QKV and gate/up share the same normalized input. Larger prefills use
    // the independent tensor-core dispatch because MultiBatch stops at 16 rows.
    struct Projection {
        const B* w;
        unsigned n;
        B* out;
    };
    bool project(unsigned rows, std::initializer_list<Projection> projections) {
        bf16_lin::MultiBatch batch{};
        batch.K = H;
        for (auto [w, n, out] : projections) {
            if (!w) continue; // no V projection in global attention
            if (rows > 16) {
                if (!linear(w, n, H, d_norm, rows, out)) return false;
            } else {
                batch.segs[batch.count++] = {reinterpret_cast<const uint16_t*>(w), n, out};
                batch.total_rows += n;
            }
        }
        return rows > 16 || bf16_lin::launch_multi_bf16(stream, sms, batch, d_norm, rows);
    }
    bool forward(unsigned rows, const unsigned* indices, unsigned samples) {
        auto trace = [&](const char* tag, B* data, unsigned count) {
            if (opts.trace && opts.trace->on_tensor) {
                cudaStreamSynchronize(stream);
                opts.trace->on_tensor(tag, data, size_t(count) * H, false);
            }
        };
        gemma4_embed_scale_kernel<<<dim3(H / 256, rows), 256, 0, stream>>>(embed_w, d_token_ids, d_hidden);
        trace("embed_out", d_hidden, rows);
        gemma4_rmsnorm_kernel<<<rows, 256, 0, stream>>>(d_hidden, layers.front().input, d_norm, nullptr);
        for (unsigned l = 0; l < layers.size(); l++) {
            const auto& w = layers[l];
            bool sliding = cfg.is_sliding[l];
            unsigned q = sliding ? 8192 : 16384, kv = sliding ? 4096 : 2048;
            if (!project(rows, {{w.q, q, d_q}, {w.k, kv, d_k}, {w.v, kv, d_v}})) return false;
            if (sliding)
                attend<256>(l, rows, w);
            else
                attend<512>(l, rows, w);
            if (!linear(w.o, H, q, d_attn_out, rows, d_proj_out)) return false;
            gemma4_postnorm_res_prenorm_kernel<<<rows, 256, 0, stream>>>(d_hidden, d_proj_out, w.post, w.pre,
                                                                         d_norm);
            if (!project(rows, {{w.gate, I, d_mlp_gate}, {w.up, I, d_mlp_up}})) return false;
            gemma4_geglu_tanh_kernel<<<rows*(I / 256), 256, 0, stream>>>(d_mlp_gate, d_mlp_up);
            if (!linear(w.down, H, I, d_mlp_gate, rows, d_proj_out)) return false;
            gemma4_postffn_res_scalar_prenorm_kernel<<<rows, 256, 0, stream>>>(
                d_hidden, d_proj_out, w.output, w.scalar, l + 1 < layers.size() ? layers[l + 1].input : nullptr,
                d_norm);
            if (l == 0 || l == 5 || l == 59)
                trace(l == 0 ? "l0_out" : l == 5 ? "l5_out" : "l59_out", d_hidden, rows);
        }
        if (samples) {
            if (indices && opts.trace && opts.trace->on_tensor) {
                // Trace all prompt rows independently of the sampling gather.
                gemma4_rmsnorm_kernel<<<rows, 256, 0, stream>>>(d_hidden, final_norm, d_norm, nullptr);
                trace("final_norm", d_norm, rows);
            }
            gemma4_rmsnorm_kernel<<<samples, 256, 0, stream>>>(d_hidden, final_norm, d_norm, indices);
            if (!indices) trace("final_norm", d_norm, samples);
            if (!linear(lm_head_w, V, H, d_norm, samples, d_logits)) return false;
            gemma4_logit_softcap_kernel<<<samples*(V / 256), 256, 0, stream>>>(d_logits);
            gemma4_argmax_kernel<<<samples, 256, 0, stream>>>(d_logits, d_greedy_out);
        }
        return cuda_ok(cudaGetLastError());
    }
    void prepare_decode_graphs() {
        for (unsigned r = 1; r <= std::min({decode_rows, max_slots, max_logit_rows}); r++) {
            if (!cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal))) {
                cudaGetLastError();
                break;
            }
            bool ok = forward(r, nullptr, r);
            cudaGraph_t graph{};
            auto status = cudaStreamEndCapture(stream, &graph);
            cudaGraphExec_t exec{};
            if (ok && cuda_ok(status) && graph && cuda_ok(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0)))
                decode_graphs[r] = exec;
            if (graph) cudaGraphDestroy(graph);
            if (!decode_graphs[r]) {
                cudaGetLastError();
                break;
            }
        }
    }
    bool run_forward(unsigned rows, const unsigned* indices, unsigned samples) {
        if (rows <= decode_rows && rows == samples && !indices && decode_graphs[rows])
            return cuda_ok(cudaGraphLaunch(decode_graphs[rows], stream));
        return forward(rows, indices, samples);
    }
    void cleanup() {
        if (stream) cudaStreamSynchronize(stream);
        toks.reset();
        pos.reset();
        sids.reset();
        sample_rows.reset();
        picked.reset();
        penalty_pairs.reset();
        bounce.reset();
        for (auto& event : slab_done) {
            if (event) cudaEventDestroy(event);
            event = nullptr;
        }
        if (shm) abi::handles::unmap(shm, shm_extent);
        shm = nullptr;
        shm_extent = 0;
        completion = {};
        for (auto& graph : decode_graphs) {
            if (graph) cudaGraphExecDestroy(graph);
            graph = nullptr;
        }
        if (sampler_stage) {
            cudaFreeHost(sampler_stage);
            sampler_stage = nullptr;
        }
        if (w_buf) {
            cudaFree(w_buf);
            w_buf = nullptr;
        }
        if (s_buf) {
            cudaFree(s_buf);
            s_buf = nullptr;
        }
        if (p_buf) {
            cudaFree(p_buf);
            p_buf = nullptr;
        }
        if (c_buf) {
            cudaFree(c_buf);
            c_buf = nullptr;
        }
        if (f_buf) {
            cudaFree(f_buf);
            f_buf = nullptr;
        }
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        initialized = false;
        sealed = false;
    }
    ~Impl() { cleanup(); }
};

Driver::Driver(DriverOptions options) : options_(std::move(options)), impl_(std::make_unique<Impl>()) {
    impl_->opts = options_;
}
Driver::~Driver() = default;

KvFormat Driver::kv_format() const {
    return options_.kv_format;
}
const ModelConfig& Driver::config() const {
    return impl_->cfg;
}
bool Driver::has_decode_graph() const {
    return impl_->decode_graphs[1] != nullptr;
}
uint64_t Driver::post_seal_alloc_calls() const {
    return impl_->post_seal_allocs;
}

StatusC Driver::probe(const OpenC& o, GroupC& g, ProbeC& out) {
    if (!abi::header(&o) || !abi::header(&g) || !abi::header(&out) || o.device_count != 1 || !o.device_ids)
        return abi::status(1, "invalid probe request");
    if (o.required_features & ~features) return abi::status(2, "unsupported Gemma4 feature");
    if (options_.kv_format != KvFormat::Bf16) return abi::status(1, "requires BF16 KV");
    if (impl_->stream || impl_->shm) return abi::status(1, "checkpoint already mapped");
    if (o.bundle_bytes) {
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
    if (!cuda_ok(cudaGetDeviceProperties(&prop, impl_->device)))
        return abi::status(2, "cudaGetDeviceProperties failed");
    if (prop.major < 8) {
        const auto sm = std::to_string(prop.major) + "." + std::to_string(prop.minor);
        return abi::status(2, ("gemma4 requires NVIDIA Ampere (SM 8.0) or newer (detected SM " + sm + ")").c_str());
    }
    impl_->sms = unsigned(prop.multiProcessorCount);
    if (!cuda_ok(cudaStreamCreate(&impl_->stream))) return abi::status(2, "cudaStreamCreate failed");
    std::string err;
    if (!ModelConfig::load(options_.checkpoint_dir, impl_->cfg, &err)) return abi::status(2, err.c_str());

    size_t free_b = 0, tot_b = 0;
    if (!cuda_ok(cudaMemGetInfo(&free_b, &tot_b))) return abi::status(2, "cudaMemGetInfo failed");
    impl_->avail_vram = options_.available_bytes ? std::min<uint64_t>(options_.available_bytes, free_b) : free_b;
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
    if (!impl_->stream || c.draft_mask || c.vision || c.chunk_tokens > 65535 || c.pages > INT32_MAX)
        return abi::status(1, "invalid Gemma arena");
    const auto& cfg = impl_->cfg;
    const uint64_t kv_tok = cfg.kv_bytes_per_global_token();
    const uint64_t page_b = cfg.global_page_bytes(64);
    const uint64_t est_w = impl_->weights();
    if (!est_w) return abi::status(1, "probe must plan weights before query");
    const uint32_t max_r = std::max(32u, c.chunk_tokens ? c.chunk_tokens : 1024u);
    const uint32_t resident = std::max(1u, c.n_active + c.n_pm + c.n_transit);
    const auto logits = c.logits_rows ? c.logits_rows : std::max(resident, 16u);
    const auto est_c = ComputeScratch(cfg, max_r, logits, resident).bytes;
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
        // Auto-sized page pools need an upper bound until free memory is known.
        const auto width = table_width(cfg, c.pages ? c.pages : max_slot_pages);
        const auto tables = align_up(uint64_t(resident) * width * sizeof(int32_t), 4096);
        const uint64_t pool = uint64_t(c.pages) * page_b;
        // TP1 reserves C for communication. Include the compute arena in fixed scratch.
        r.F = split_bytes + est_c + tables + (align_up(pool, 4096) - pool);
        r.C = 0;
        r.S_slot = s_slot;
        r.S = resident * align_up(s_slot, 256);
        r.P = uint64_t(c.pages) * page_b;
        r.arena_align = 4096;
        r.state_align = 256;
        r.io_align = 4096;
        r.T = 0;
        r.G = c.guard_bytes ? c.guard_bytes : (512ull << 20);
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
    if (!impl_->stream || c.draft_mask || c.vision || c.chunk_tokens > 65535 || c.pages > INT32_MAX)
        return abi::status(1, "invalid Gemma arena");
    if (impl_->initialized || impl_->sealed) return abi::status(1, "arena already initialized");
    if (layout_id != impl_->kv_layout_id(std::max(32u, c.chunk_tokens ? c.chunk_tokens : 1024u)))
        return abi::status(1, "Gemma4 KV layout mismatch");
    if (!impl_->allocate_arenas(c, &err)) return abi::status(2, err.c_str());
    impl_->layout_id = layout_id;
    return stats(g, l);
}

StatusC Driver::seal(const GroupC& g) {
    if (!abi::header(&g) || !impl_->initialized) return abi::status(2, "not initialized");
    if (impl_->sealed) return abi::status(0, "ok");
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
        r.W = impl_->w_bytes;
        r.F = impl_->f_bytes + impl_->c_bytes + pt_extra;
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

bool Driver::forward_raw(const int32_t* host_token_ids, const uint32_t* host_positions,
                         const uint32_t* host_slot_ids, uint32_t num_rows, bool compute_logits_all,
                         int32_t* out_greedy_ids, float* host_last_logits_out, std::string* err) {
    if (!impl_->initialized || !host_token_ids || !host_positions || !host_slot_ids || !out_greedy_ids ||
        num_rows == 0 || num_rows > impl_->max_chunk_rows ||
        (compute_logits_all && num_rows > impl_->max_logit_rows)) {
        if (err) *err = "invalid forward_raw rows";
        return false;
    }
    for (uint32_t i = 0; i < num_rows; ++i) {
        if (uint32_t(host_token_ids[i]) >= V || host_slot_ids[i] >= impl_->max_slots ||
            host_positions[i] / 64u >= impl_->max_pages_per_slot ||
            !impl_->page_bound(host_slot_ids[i], host_positions[i] / 64u)) {
            if (err) *err = "invalid forward_raw slot or position";
            return false;
        }
    }
    auto copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind direction) {
        return cuda_ok(cudaMemcpyAsync(dst, src, bytes, direction, impl_->stream));
    };
    const uint32_t samples = compute_logits_all ? num_rows : 1;
    const uint32_t last = num_rows - 1;
    const bool gather = samples != num_rows;
    const bool submitted =
        copy(impl_->d_token_ids, host_token_ids, num_rows * sizeof(int32_t), cudaMemcpyHostToDevice) &&
        copy(impl_->d_positions, host_positions, num_rows * sizeof(uint32_t), cudaMemcpyHostToDevice) &&
        copy(impl_->d_slot_ids, host_slot_ids, num_rows * sizeof(uint32_t), cudaMemcpyHostToDevice) &&
        (!gather || copy(impl_->d_last_rows, &last, sizeof(last), cudaMemcpyHostToDevice)) &&
        impl_->run_forward(num_rows, gather ? impl_->d_last_rows : nullptr, samples) &&
        copy(out_greedy_ids, impl_->d_greedy_out, samples * sizeof(int32_t), cudaMemcpyDeviceToHost) &&
        (!host_last_logits_out || copy(host_last_logits_out, impl_->d_logits + size_t(samples - 1) * V,
                                       V * sizeof(float), cudaMemcpyDeviceToHost));
    auto status = cudaStreamSynchronize(impl_->stream);
    if (err && (!submitted || !cuda_ok(status)))
        *err = cuda_ok(status) ? "forward submission failed" : cudaGetErrorString(status);
    return submitted && cuda_ok(status);
}

StatusC Driver::step(const GroupC& g, const StepPlanC& p, StepResultC& out) {
    auto& b = *impl_;
    if (!b.owns(g) || !abi::header(&p) || !abi::header(&out)) return abi::status(2, "step rejected (not sealed)");
    if (b.completion.id.op_id) return abi::status(4);
    if (p.layout_id != b.layout_id) return abi::status(1, "Gemma4 KV layout mismatch");
    if (p.num_vision_spans || p.num_copies) return abi::status(1, "vision and copies unsupported");
    if (p.step_kind > 2 || p.num_rows > b.max_chunk_rows || p.num_slots > out.capacity ||
        (p.num_slots && (!p.slots || !out.results)) || (p.num_rows && (!p.rows || !p.input_token_ids)) ||
        (p.flat_page_ids_len && !p.flat_page_ids) || (p.num_grammar_masks && !p.grammar_masks) ||
        (p.num_rows && !p.step_kind))
        return abi::status(1, "invalid step buffers");

    out.generation = p.generation;
    out.group_epoch = p.group_epoch;
    out.step_epoch = p.step_epoch;
    out.next_collective_seq = p.collective_seq + 1;
    out.num_results = p.num_slots;
    out.num_tokens = out.num_topk = 0;

    uint32_t samples = 0;
    if (p.num_rows) std::fill(b.seen_slots.begin(), b.seen_slots.end(), 0);
    uint32_t rows = 0;
    const uint32_t vocab = b.cfg.vocab_size;
    const uint32_t context = b.max_pages_per_slot * 64u;
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        if (d.slot_id >= b.max_slots || d.row_start != rows || d.row_count > p.num_rows - rows ||
            d.committed_pos > context || d.row_count > context - d.committed_pos ||
            d.page_start > p.flat_page_ids_len || d.page_count > p.flat_page_ids_len - d.page_start ||
            d.page_count > b.max_pages_per_slot - (d.committed_pos + 63) / 64)
            return abi::status(1, "invalid slot range");
        if (d.row_count && (d.op == 3 || b.leases[d.slot_id].seeded != b.leases[d.slot_id].committed))
            return abi::status(1, "incomplete checkpoint history");
        if (b.opts.from_manifest && p.num_rows &&
            (!d.row_count || d.slot_generation != b.leases[d.slot_id].owner.slot_generation ||
             d.committed_pos != b.leases[d.slot_id].committed))
            return abi::status(5, "stale step lease");
        if (p.num_rows) {
            if (b.seen_slots[d.slot_id]) return abi::status(1, "duplicate slot in step");
            b.seen_slots[d.slot_id] = 1;
            // Discard tentative prefill counts after a failed step or rewind.
            auto& lease = b.leases[d.slot_id];
            if (lease.counted > d.committed_pos) lease.counted = lease.unique = 0;
        }
        for (uint32_t j = 0; j < d.row_count; ++j, ++rows) {
            const auto& r = p.rows[rows];
            if (r.slot_index != s || r.position != d.committed_pos + j || r.token_index >= p.input_tokens_len ||
                uint32_t(p.input_token_ids[r.token_index]) >= vocab)
                return abi::status(1, "invalid target row");
            b.toks[rows] = p.input_token_ids[r.token_index];
            b.pos[rows] = uint32_t(r.position);
            b.sids[rows] = d.slot_id;
            if (r.sample) {
                if (r.grammar_index != HDLAB_NONE &&
                    (r.grammar_index >= p.num_grammar_masks || !p.grammar_masks[r.grammar_index].ptr ||
                     p.grammar_masks[r.grammar_index].bytes != ((vocab + 31u) / 32u) * sizeof(uint32_t)))
                    return abi::status(1, "invalid vocabulary mask");
                b.sample_rows[samples++] = rows;
            }
        }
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
    const uint64_t needed = samples;
    if (rows != p.num_rows || samples > b.max_logit_rows || needed > out.token_capacity || (needed && !out.tokens))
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

    // On early CUDA errors a partially submitted DMA can still reference
    // pinned step storage. Normal paths already wait for the sampled outputs.
    struct UploadGuard {
        cudaStream_t stream;
        ~UploadGuard() {
            if (stream) cudaStreamSynchronize(stream);
        }
    } uploads{b.stream};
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
                const uint32_t phys =
                    delta ? p.flat_page_ids[d.page_start + (pg - first_new)].id
                          : uint32_t(b.h_page_tables[size_t(d.slot_id) * b.max_pages_per_slot + pg]);
                const bool writes = pg >= d.committed_pos / 64;
                auto& access = b.page_access[phys];
                if (access && (writes || access == 2)) return abi::status(1, "aliased writable page");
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
        if (d.page_count &&
            !cuda_ok(cudaMemcpyAsync(b.d_page_tables + base, b.h_page_tables.data() + base,
                                     d.page_count * sizeof(int32_t), cudaMemcpyHostToDevice, b.stream)))
            return abi::status(2, "page upload failed");
    }
    const uint32_t* indices = samples && samples != rows ? b.d_last_rows : nullptr;
    auto upload = [&](void* dst, const void* src, size_t bytes) {
        return cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, b.stream));
    };
    if (!upload(b.d_token_ids, b.toks.data(), rows * sizeof(int32_t)) ||
        !upload(b.d_positions, b.pos.data(), rows * sizeof(uint32_t)) ||
        !upload(b.d_slot_ids, b.sids.data(), rows * sizeof(uint32_t)) ||
        (indices && !upload(b.d_last_rows, b.sample_rows.data(), samples * sizeof(uint32_t))))
        return abi::status(2, "step upload failed");
    const bool ok = b.run_forward(rows, indices, samples);
    if (!ok) return abi::status(2, "target forward failed");

    const uint32_t mask_words = (vocab + 31u) / 32u;
    uint32_t gpu_n = 0, num_masks = 0;
    bool need_tops = false;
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
                const uint32_t k = sample_index++;
                const uint64_t draw = draws++; // Includes rows that fall back to the CPU.
                if (!penalties && !(a.temperature > 0.f || a.logprobs_requested || r.grammar_index != HDLAB_NONE))
                    continue;

                TokenMask mask{};
                if (r.grammar_index != HDLAB_NONE) {
                    const void* src = p.grammar_masks[r.grammar_index].ptr;
                    uint32_t m = 0;
                    while (m < num_masks && b.mask_sources[m] != src)
                        ++m;
                    if (m == num_masks) {
                        if (m == b.max_slots) continue;
                        b.mask_sources[num_masks++] = src;
                        std::memcpy(b.h_s_mask + size_t(m) * mask_words, src, mask_words * sizeof(uint32_t));
                    }
                    mask = {b.d_s_mask + size_t(m) * mask_words, mask_words};
                }
                if (penalties && !counts) {
                    // Ordinary prefill folds all inputs through the first sampled
                    // row into the histogram.
                    prefix = j + 1u;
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
                    for (uint32_t t = lease.counted; t < d.committed_pos; ++t)
                        add(history[t]);
                    for (uint32_t t = 0; t < prefix; ++t)
                        add(uint32_t(b.toks[d.row_start + t]));
                    lease.counted = uint32_t(d.committed_pos) + prefix;
                    const auto n = lease.unique;
                    // Forward overwrites this memory every step, so clear only
                    // active tables. No persistent per-slot VRAM is reserved.
                    if (!cuda_ok(cudaMemsetAsync(counts, 0, vocab * sizeof(uint32_t), b.stream)) ||
                        (n && !upload(tmp, pairs, n * sizeof(PenaltyPair))) ||
                        (suffix &&
                         !cuda_ok(cudaMemcpyAsync(counts + vocab, b.d_token_ids + d.row_start + prefix,
                                                  suffix * sizeof(uint32_t), cudaMemcpyDeviceToDevice, b.stream))))
                        return abi::status(2, "penalty upload failed");
                    if (n) scatter_counts<<<(n + 255) / 256, 256, 0, b.stream>>>(counts, tmp, n);
                }
                const uint64_t offset =
                    a.temperature ? (a.rng_offset <= UINT64_MAX - draw ? a.rng_offset + draw : UINT64_MAX)
                                  : a.rng_offset;
                b.row_gpu_idx[k] = int32_t(gpu_n);
                b.h_s_in[gpu_n++] = {
                    b.d_logits + size_t(k) * vocab, vocab, counts, mask, {}, sampling_params(a, offset),
                    counts ? j + 1u - prefix : 0u};
                need_tops |= a.logprobs_k != 0;
            }
        }
    }

    auto download = [&](void* dst, const void* src, size_t bytes) {
        return cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, b.stream));
    };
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
            !cuda_ok(launch_sample_parallel(b.d_s_in, b.d_s_buf, b.d_s_out, b.d_s_stat, gpu_n, b.stream)) ||
            !download(b.h_s_out, b.d_s_out, gpu_n * sizeof(SampleOutput)) ||
            !download(b.h_s_stat, b.d_s_stat, gpu_n * sizeof(SampleStatus)) ||
            (need_tops && !download(b.h_s_top, b.d_s_top, size_t(gpu_n) * sampler_top * sizeof(Logprob))))
            return abi::status(2, "parallel target sampling failed");
    }
    if ((gpu_n < samples && !download(b.picked.data(), b.d_greedy_out, samples * sizeof(int32_t))) ||
        !cuda_ok(cudaStreamSynchronize(b.stream)))
        return abi::status(2, "target synchronization failed");

    uploads.stream = nullptr;
    uint32_t sample_index = 0;
    for (uint32_t s = 0; s < p.num_slots; ++s) {
        const auto& d = p.slots[s];
        const auto& a = d.sampler;
        auto& sr = out.results[s];
        sr.token_start = out.num_tokens;
        auto* history = b.token_history.data() + size_t(d.slot_id) * context;
        const bool penalties = has_penalties(a);
        uint32_t cpu_counted = 0;
        for (uint32_t j = 0; j < d.row_count; ++j) {
            const uint32_t row = d.row_start + j;
            const auto& r = p.rows[row];
            history[r.position] = uint32_t(b.toks[row]);
            if (!r.sample) continue;
            auto& t = out.tokens[out.num_tokens++];
            t = abi::record<TokenResultC>();
            t.source_row = row;
            t.topk_offset = out.num_topk;
            const uint32_t k = sample_index++;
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
                        while (cpu_counted <= r.position)
                            ++b.token_counts[history[cpu_counted++]];
                    }
                    SampleInput input{b.host_logits.data(),
                                      vocab,
                                      penalties ? b.token_counts.data() : nullptr,
                                      mask,
                                      {},
                                      sampling_params(a, sr.next_rng_offset)};
                    st = sample_token(input, {b.candidates.data(), vocab, top, sampler_top}, draw);
                }
                if (st != SampleStatus::Ok || draw.top_count > out.topk_capacity - out.num_topk ||
                    (draw.top_count && !out.topk))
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
            t.flags = 2u;
            sr.pending_index = out.num_tokens - 1;
        }
        sr.new_committed_pos = sr.rollback_token_cursor = sr.state_restore_cursor = d.committed_pos + d.row_count;
    }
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
    if (o.direction > 3 || !o.bundle_id || !o.bundle_generation || !o.slot_generation ||
        o.slot_id >= b.max_slots || !o.anchor_pos || o.anchor_pos > uint64_t(b.max_pages_per_slot) * 64 ||
        !o.pages ||
        (is_vram ? !v.valid(o, layout.bundle_state_bytes[0])
                 : !b.shm || !validate_bundle_extent(layout, 1, o.anchor_pos, o.page_count, o.shm_offset,
                                                     o.shm_bytes, b.shm_extent)))
        return abi::status(1, "invalid Gemma4 checkpoint extent");

    auto& lease = b.leases[o.slot_id];
    const auto& owner = lease.owner;
    if (owner.slot_generation != o.slot_generation || owner.state_slot_id != o.state_slot_id ||
        owner.state_generation != o.state_generation || owner.cache_salt != o.cache_salt ||
        owner.namespace_epoch != o.namespace_epoch || lease.committed != (restore ? 0 : o.anchor_pos) ||
        lease.seeded != lease.committed)
        return abi::status(5, "stale Gemma4 checkpoint lease");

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
            return abi::status(1, "invalid Gemma4 checkpoint page");
        auto& access = b.page_access[page.id];
        if (is_vram) {
            const bool source = !restore && v.tail && j == 0;
            const bool shared = restore && j < v.full;
            if (source ? table[v.full] != int32_t(page.id) : shared ? (access & 6) : access)
                return abi::status(1, "invalid VRAM page alias");
            access |= 4;
        } else if (restore ? access != 0 : table[j] != int32_t(page.id)) {
            return abi::status(1, "invalid Gemma4 checkpoint page");
        } else if (restore)
            access = 1;
    }

    const auto swa = b.swa_slot_stride_elems * sizeof(uint16_t);
    const auto page_bytes = layout.bundle_page_bytes[0];
    const auto state_bytes = layout.bundle_state_bytes[0] - sizeof(Gemma4BundleHeader);
    if (swa != state_bytes) return abi::status(1, "inconsistent Gemma4 ring sizes");
    const auto active_swa = std::min<uint64_t>(o.anchor_pos, b.swa_capacity);
    const auto target_planes = 2u * b.cfg.num_sliding_layers;
    const auto target_stride = b.swa_layer_stride_elems * sizeof(uint16_t);
    const auto target_bytes = active_swa * (2 * b.cfg.head_dim) * b.cfg.num_key_value_heads;
    const auto packed_bytes = target_planes * target_bytes;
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
    if (is_vram) {
        const auto* states = o.pages + v.state_start;
        Gemma4VramStateHeader h{0x48444c4734565231ULL,
                                1,
                                o.layout_id,
                                o.anchor_pos,
                                o.bundle_id,
                                o.bundle_generation,
                                o.cache_salt,
                                o.namespace_epoch,
                                active_swa,
                                0,
                                swa,
                                0,
                                o.shm_bytes,
                                v.state_count,
                                v.kv_digest(o, [&](size_t i) { return table[i]; }),
                                {},
                                0};
        h.header_checksum = 0xcbf29ce484222325ULL;
        for (size_t i = 0; i < offsetof(Gemma4VramStateHeader, header_checksum); ++i)
            h.header_checksum = (h.header_checksum ^ reinterpret_cast<const uint8_t*>(&h)[i]) * 0x100000001b3ULL;
        if (packed_bytes > state_bytes) return abi::status(1, "invalid packed ring size");
        auto page = [&](PageRefC ref) { return b.p_buf + ref.id * page_bytes; };
        bool ok = true;
        if (restore) {
            Gemma4VramStateHeader saved{};
            if (!cuda_ok(
                    cudaMemcpyAsync(&saved, page(states[0]), sizeof(saved), cudaMemcpyDeviceToHost, b.stream)) ||
                !cuda_ok(cudaStreamSynchronize(b.stream)))
                return abi::status(2, "VRAM header read failed");
            if (std::memcmp(&saved, &h, sizeof(h))) return abi::status(1, "invalid Gemma4 VRAM header");
        } else {
            ok = cuda_ok(cudaMemcpyAsync(page(states[0]), &h, sizeof(h), cudaMemcpyHostToDevice, b.stream));
        }
        if (ok && v.tail) {
            const auto* pair = states - 2;
            ok = cuda_ok(cudaMemcpyAsync(page(pair[!restore]), page(pair[restore]), page_bytes,
                                         cudaMemcpyDeviceToDevice, b.stream));
        }
        if (ok && restore) {
            for (size_t i = 0; i < v.k; ++i)
                table[i] = int32_t(o.pages[i].id);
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
                ok = cuda_ok(cudaMemcpyAsync(restore ? ptr : chunk, restore ? chunk : ptr, n,
                                             cudaMemcpyDeviceToDevice, b.stream));
                cursor += n;
                ptr += n;
                bytes -= n;
            }
        };
        auto* target = b.s_buf + o.slot_id * swa;
        if (target_bytes == target_stride)
            exchange(target, target_planes * target_stride);
        else
            for (uint32_t i = 0; i < target_planes; ++i)
                exchange(target + i * target_stride, target_bytes);
        if (!cuda_ok(cudaStreamSynchronize(b.stream)) || !ok) {
            if (restore) std::fill_n(table, v.k, -1);
            return abi::status(2, "Gemma4 VRAM copy failed");
        }
        return complete();
    }
    auto* image = b.shm + o.shm_offset;
    auto* state = image + sizeof(Gemma4BundleHeader);
    auto* pages = state + state_bytes;
    // V3 packs plane prefixes together. Global pages retain their fixed offset.
    Gemma4BundleHeader header{0x48444C4734344231ULL,
                              3,
                              o.layout_id,
                              o.anchor_pos,
                              o.page_count,
                              swa,
                              0,
                              page_bytes,
                              o.bundle_id,
                              o.bundle_generation,
                              o.cache_salt,
                              o.namespace_epoch,
                              0,
                              0,
                              active_swa,
                              0,
                              {},
                              0};
    auto sign = [&] {
        header.state_checksum = checksum(state, packed_bytes);
        header.pages_checksum = checksum(pages, o.page_count * page_bytes);
        header.header_checksum =
            checksum(reinterpret_cast<const uint8_t*>(&header), offsetof(Gemma4BundleHeader, header_checksum));
    };
    if (restore) {
        // Rebuild the entire expected header before touching any device state.
        sign();
        if (std::memcmp(image, &header, sizeof(header))) return abi::status(1, "invalid Gemma4 checkpoint");
    } else {
        std::memset(image, 0, sizeof(header));
    }

    // Alternate two pinned slabs so CPU first-touch/copy can overlap DMA.
    // A slab cannot be consumed (SAVE) or overwritten (RESTORE) until its event.
    struct Pending {
        uint8_t* host{};
        size_t size{};
    };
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
    auto* target = b.s_buf + o.slot_id * swa;
    if (target_bytes == target_stride)
        copy(state, target, target_planes * target_stride);
    else
        for (uint32_t i = 0; i < target_planes; ++i)
            copy(state + i * target_bytes, target + i * target_stride, target_bytes);
    for (uint32_t j = 0; j < o.page_count; ++j) {
        copy(pages + j * page_bytes, b.p_buf + o.pages[j].id * page_bytes, page_bytes);
        if (restore) table[j] = int32_t(o.pages[j].id);
    }
    if (restore) copy(table, b.d_page_tables + base, o.page_count * sizeof(int32_t));
    retire(0);
    retire(1);
    if (!cuda_ok(cudaStreamSynchronize(b.stream)) || !ok) {
        if (restore) std::fill_n(table, b.max_pages_per_slot, -1);
        return abi::status(2, "Gemma4 checkpoint copy failed");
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

StatusC Driver::shutdown(const GroupC&) {
    impl_->cleanup();
    return abi::status(0, "ok");
}

} // namespace hdlab::gemma4
