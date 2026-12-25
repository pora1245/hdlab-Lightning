#include "qwen38_descriptor.hpp"
#include "qwen38_ops.hpp"
#include "abi/abi_shim.hpp"
#include "capabilities/weights.hpp"
#include "capabilities/drafter/draft_ring.hpp"
#include "core/sampling_ops.hpp"
#include "core/staging_ring.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <regex>

namespace hdlab::qwen38 {
namespace {
using Format = QuantFormatId;
enum class Scope { Layer, Prefix, Global };
struct Rule {
    Scope scope;
    const char* name;
    Format format;
    std::regex pattern;
};
constexpr std::string_view prefix = "model.language_model.";
uint32_t rotation_group(std::string_view path) {
    static constexpr std::string_view groups[][4] = {
        {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.indexer.index_qk_proj"},
        {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z"},
        {"mlp.gate_proj", "mlp.up_proj"},
        {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"},
        {"ple.key_proj", "ple.value_proj"}
    };
    if (!path.ends_with(".weight")) return 0;
    path.remove_suffix(7);
    for (uint32_t i = 0; i < std::size(groups); ++i)
        for (auto p : groups[i]) if (!p.empty() && p == path) return i + 1;
    return 0;
}
uint64_t hash_bytes(uint64_t hash, const void* data, size_t n) {
    auto p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
    return hash;
}
bool add_slice(uint64_t& sum, uint64_t count, uint64_t width) {
    uint64_t n;
    return checked_mul(count,width,n) && align_up(n,256,n) && checked_add(sum,n,sum);
}
} // namespace

Role resolve_role(std::string_view tensor) {
    // Ordered qwen4_exp-tf517 roles, with the active --table int8row override.
    static const Rule rules[] = {
        {Scope::Layer,"attn",Format::FitqPacked,std::regex(R"(self_attn\.(q|k|v|o)_proj\.weight$)")},
        {Scope::Layer,"indexer",Format::FitqPacked,std::regex(R"(self_attn\.indexer\.index_qk_proj\.weight$)")},
        {Scope::Layer,"linear_attn",Format::FitqPacked,std::regex(R"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$)")},
        {Scope::Layer,"linear_gate",Format::Exact,std::regex(R"(linear_attn\.(in_proj_a|in_proj_b)\.weight$)")},
        {Scope::Layer,"mlp",Format::FitqPacked,std::regex(R"(mlp\.(gate|up|down)_proj\.weight$)")},
        {Scope::Layer,"shared",Format::FitqPacked,std::regex(R"(mlp\.shared_expert\.(gate|up|down)_proj\.weight$)")},
        {Scope::Layer,"experts",Format::FitqPacked,std::regex(R"(mlp\.experts\.\d+\.(gate_up|down)$)")},
        {Scope::Layer,"experts",Format::FitqPacked,std::regex(R"(mlp\.experts\.(gate_up_proj|down_proj)$)")},
        {Scope::Layer,"router",Format::Exact,std::regex(R"(mlp\.(gate|shared_expert_gate)\.weight$)")},
        {Scope::Layer,"mixer",Format::FitqPacked,std::regex(R"((attn|mlp)_hyper_connection\.input_mix_weight_(down|up)\.weight$)")},
        {Scope::Layer,"mixer_inject",Format::Exact,std::regex(R"((attn|mlp)_hyper_connection\.block_inject_weight\.weight$)")},
        {Scope::Layer,"ple_proj",Format::FitqPacked,std::regex(R"(ple\.(key|value)_proj\.weight$)")},
        {Scope::Layer,"table",Format::Int8Row,std::regex(R"(ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$)")},
        {Scope::Layer,"table_const",Format::Exact,std::regex(R"(ple\.ple_embedding\.(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$)")},
        {Scope::Layer,"norms",Format::Exact,std::regex(R"((input_layernorm|post_attention_layernorm)\.weight$)")},
        {Scope::Layer,"norms",Format::Exact,std::regex(R"((self_attn\.(q|k)_norm|linear_attn\.norm|self_attn\.indexer\.(q|k)_layernorm|(attn|mlp)_hyper_connection\.hc_norm|ple\.norm_(conv|key|query))\.weight$)")},
        {Scope::Layer,"exact_misc",Format::Exact,std::regex(R"(linear_attn\.(conv1d\.weight|A_log|dt_bias)$)")},
        {Scope::Layer,"exact_misc",Format::Exact,std::regex(R"(ple\.conv1d\.weight$)")},
        {Scope::Prefix,"norms",Format::Exact,std::regex(R"(norm\.weight$)")},
        {Scope::Prefix,"mixer_final",Format::Exact,std::regex(R"(hyper_connection_mixer\.(hc_norm|input_mix_weight_down|input_mix_weight_up)\.weight$)")},
        {Scope::Prefix,"embedding",Format::Int8Row,std::regex(R"(embed_tokens\.weight$)")},
        {Scope::Global,"head",Format::Plain8,std::regex(R"(^lm_head\.weight$)")},
        {Scope::Global,"vision",Format::Exact,std::regex(R"(^model\.visual\..+)")},
        {Scope::Global,"mtp_experts",Format::FitqPacked,std::regex(R"(^mtp\.layers\.0\.mlp\.experts\.\d+\.(gate_up|down)$)")},
        {Scope::Global,"mtp_experts",Format::FitqPacked,std::regex(R"(^mtp\.layers\.0\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$)")},
        {Scope::Global,"mtp_experts",Format::FitqPacked,std::regex(R"(^mtp\.layers\.0\.mlp\.experts\.(gate_up_proj|down_proj)$)")},
        {Scope::Global,"mtp",Format::FitqPacked,std::regex(R"(^mtp\.(fc|fc_embedding|fc_hidden)\.weight$)")},
        {Scope::Global,"mtp",Format::FitqPacked,std::regex(R"(^mtp\.layers\.0\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj|mlp\.shared_expert\.(gate|up|down)_proj|self_attn\.indexer\.index_qk_proj|(attn|mlp)_hyper_connection\.input_mix_weight_(down|up))\.weight$)")},
        {Scope::Global,"mtp",Format::FitqPacked,std::regex(R"(^mtp\.hyper_connection_mixer\.input_mix_weight_(down|up)\.weight$)")},
        {Scope::Global,"mtp",Format::Exact,std::regex(R"(^mtp\.layers\.0\.mlp\.(gate|shared_expert_gate)\.weight$)")},
        {Scope::Global,"mtp",Format::Exact,std::regex(R"(^mtp\.layers\.0\.(attn|mlp)_hyper_connection\.block_inject_weight\.weight$)")},
        {Scope::Global,"mtp",Format::Exact,std::regex(R"(^mtp\.(layers\.0\.(input_layernorm|post_attention_layernorm|self_attn\.(q|k)_norm|self_attn\.indexer\.(q|k)_layernorm|(attn|mlp)_hyper_connection\.hc_norm)|norm|hyper_connection_mixer\.hc_norm|pre_fc_norm_embedding|pre_fc_norm_hidden)\.weight$)")},
    };
    if (tensor.empty() || tensor.size() > 512) return {};
    if (tensor.starts_with("DRAFT.in.model.visual.") || tensor.starts_with("HEAD.in.") || tensor.starts_with("MTP."))
        return {"signs",Format::Signs,HDLAB_NONE,0,false,tensor.starts_with("MTP.")};
    if (tensor.front() == 'L') {
        uint32_t index;
        auto end = tensor.data()+tensor.size();
        auto [p,ec] = std::from_chars(tensor.data()+1,end,index);
        if (ec == std::errc{} && index < layers && std::string_view(p,end).starts_with(".in."))
            return {"signs",Format::Signs,index};
        return {};
    }
    Scope scope = Scope::Global;
    auto path = tensor;
    uint32_t layer = HDLAB_NONE;
    if (path.starts_with(prefix)) {
        path.remove_prefix(prefix.size());
        scope = Scope::Prefix;
        if (path.starts_with("layers.")) {
            path.remove_prefix(7);
            const auto end = path.data() + path.size();
            const auto [p, ec] = std::from_chars(path.data(),end,layer);
            if (ec != std::errc{} || p == end || *p != '.' || layer >= layers) return {};
            path.remove_prefix(p - path.data() + 1);
            scope = Scope::Layer;
            if ((path.starts_with("ple.") && layer != ple_layer) ||
                (path.starts_with("linear_attn.") && layer % 4 == 3) ||
                (path.starts_with("self_attn.") && layer % 4 != 3)) return {};
        }
    }
    for (const auto& r : rules) {
        if (r.scope != scope || !std::regex_match(path.begin(),path.end(),r.pattern)) continue;
        const std::string_view name = r.name;
        if (name == "table") {
            const auto digits = path.substr(path.find("shard_")+6);
            uint32_t shard;
            if (std::from_chars(digits.data(), digits.data()+digits.size(),shard).ec !=
                std::errc{} || shard >= 128) return {};
        }
        return {name, r.format, layer, rotation_group(path), name == "table",
                name == "vision" || name.starts_with("mtp")};
    }
    return {};
}

bool accepts_format(const Role& role, Format format) {
    if (!role) return false;
    if (role.name == "vision" || role.format == format) return true;
    if (role.name == "mixer_final" && format == Format::Plain8) return true;
    if (role.name == "head" && format == Format::FitqPacked) return true;
    if (role.format != Format::FitqPacked) return false;
    return format == Format::Plain8 ||
           (format == Format::Exact && role.name != "experts" && role.name != "mtp_experts");
}

bool accepts(const Role& role, const WeightView& w) {
    if (role.name == "vision") return capabilities::valid_weight(w);
    if (!accepts_format(role,w.format) || !w.rows || !w.columns || !w.data.data ||
        !w.data.bytes || w.rank || w.rank_count != 1 || w.shard != Shard::Local) return false;
    if (role.host && (w.columns != ple_width || (w.rows != ple_rows && w.rows != ple_rows/128)))
        return false;
    if ((role.name == "embedding" || role.name == "head") &&
        (w.rows != vocab || w.columns != hidden)) return false;
    auto valid_part = [](StorageView v) {
        return v.data && v.bytes && fits(uintptr_t(v.data),v.bytes,UINTPTR_MAX) &&
               (!v.alignment || (power_of_two(v.alignment) && !(uintptr_t(v.data)%v.alignment)));
    };
    if (!valid_part(w.data)) return false;
    if ((w.format == Format::FitqPacked && w.data.dtype == Dtype::U32) ||
        (w.format == Format::Plain8 && role.format == Format::FitqPacked && w.data.stride_bytes))
        return capabilities::valid_weight(w);
    if (w.format == Format::Exact) {
        if ((role.format == Format::FitqPacked || role.name == "router" || role.name == "mtp") &&
            w.data.dtype != Dtype::F32 && w.data.dtype != Dtype::Bf16 && w.data.dtype != Dtype::F16)
            return false;
        uint64_t count = uint64_t(w.rows)*w.columns;
        unsigned size = 0;
        switch (w.data.dtype) {
        case Dtype::U8: case Dtype::I8: case Dtype::E8M0: size = 1; break;
        case Dtype::F16: case Dtype::Bf16: size = 2; break;
        case Dtype::U32: case Dtype::F32: size = 4; break;
        default: return false;
        }
        return count <= w.data.bytes/size && w.input_rotation == 1 && w.output_rotation == 1 &&
               !w.input_signs.data && !w.output_signs.data;
    }
    if (!valid_part(w.scales) ||
        (w.input_signs.data && (!valid_part(w.input_signs) ||
                                w.input_signs.bytes < 4*ceil_div(w.columns,32))) ||
        (w.output_signs.data && (!valid_part(w.output_signs) ||
                                 w.output_signs.bytes < 4*ceil_div(w.rows,32)))) return false;
    if (!w.scales.data || w.scales.dtype != Dtype::F16 || w.scales.bytes < 2ULL*w.rows ||
        !power_of_two(w.input_rotation) || !power_of_two(w.output_rotation) ||
        w.columns % w.input_rotation || w.rows % w.output_rotation ||
        bool(w.input_signs.data) != (w.input_rotation > 1) ||
        bool(w.output_signs.data) != (w.output_rotation > 1)) return false;
    if (w.format == Format::FitqPacked)
        return !(w.columns % 16 || w.rows % 16) && w.blocks == uint64_t(w.rows)*w.columns/256 &&
               w.data.bytes >= uint64_t(w.blocks)*64;
    return (w.format != Format::Int8Row || (w.input_rotation == 1 && w.output_rotation == 1)) &&
           w.data.dtype == Dtype::U8 && w.data.bytes >= uint64_t(w.rows)*w.columns;
}

Destination LoaderPlan::place(std::string_view name, const WeightView& weight) const {
    auto role = resolve_role(name);
    if (!valid_policy({.kv_format=cache}) || !accepts(role,weight)) return Destination::Reject;
    if (role.host) return Destination::HostTable;
    if (role.name == "vision") return vision ? Destination::Vision : Destination::Reject;
    if (role.sidecar) return mtp ? Destination::ExternalMtp : Destination::Reject;
    return Destination::Device;
}

bool LoaderPlan::compatible_group(const Role& a, const WeightView& x,
                                  const Role& b, const WeightView& y) const {
    return x.format != Format::Exact && y.format != Format::Exact &&
           a.rotation_group && a.rotation_group == b.rotation_group && a.layer == b.layer &&
           a.sidecar == b.sidecar && accepts(a,x) && accepts(b,y) && x.columns == y.columns &&
           x.input_rotation == y.input_rotation && x.input_signs.data == y.input_signs.data &&
           x.input_signs.bytes == y.input_signs.bytes;
}

bool Descriptor::build(const ArenaConfigC& c, uint64_t generation, uint64_t available,
                       const Weights& weights, CapabilityCost enc, CapabilityCost draft) {
    layout_id = 0;
    plan = {};
    const uint64_t slots = uint64_t(c.n_active) + c.n_pm + c.n_transit;
    const auto rows = std::max(c.bucket_rows,c.chunk_tokens);
    const bool mtp = c.draft_mask == uint32_t(DraftStrategy::ExternalMtp);
    const bool tap = c.draft_mask == uint32_t(DraftStrategy::BlockTapDrafter);
    const drafter::DraftLayout ring{policy.draft_window_cap,policy.draft_sink_tokens};
    const uint64_t draft_bytes = tap ? ring.allocation(slots) : 0;
    const auto stride = policy.kv_format == KvFormat::Bf16 ? bf16_stride : source_stride;
    const bool graphs_valid = c.graph_count == 0
        ? !c.graph_rows[0] && !c.graph_rows[1]
        : c.graph_count <= 2 && exec_mode == ExecMode::Fast && !mtp && (!tap || dspark) &&
          c.graph_rows[0] && c.graph_rows[0] <= c.bucket_rows &&
          (c.graph_count == 1 ? !c.graph_rows[1] :
           c.graph_rows[1] && c.graph_rows[1] <= c.bucket_rows && c.graph_rows[0] != c.graph_rows[1]);
    if (!valid_policy(policy) || exec_mode > ExecMode::Fast || (c.n_verify_cap && c.max_k >= verify_rows) ||
        !abi::header(&c) || !generation || !weights.trunk || c.reserved0 ||
        !c.n_active || !c.n_transit || slots > UINT32_MAX || !c.chunk_tokens ||
        !c.bucket_rows || rows > context || c.logits_rows > rows || c.logprobs_k > vocab ||
        c.max_k > rows || c.table_mode > 3 || !graphs_valid ||
        c.vision > 1 || bool(c.vision) != bool(c.max_vision_pixels) ||
        bool(c.vision) != bool(c.max_image_tiles) ||
        (c.draft_mask && c.draft_mask != 1 && !mtp && !tap) ||
        (!c.draft_mask && c.n_verify_cap) || (!tap && c.draft_kv_bytes) ||
        (tap && (!draft_bytes || c.draft_kv_bytes > 4*gib ||
                 (c.draft_kv_bytes && c.draft_kv_bytes < draft_bytes))) ||
        c.row_cache_bytes > ple_bytes || ((c.table_mode == 1 || c.table_mode == 2) &&
        !c.row_cache_bytes)) return false;

    loader = {bool(c.vision),mtp,policy.kv_format};
    auto& m = model;
    m = {};
    m.n_layers = layers;
    m.hidden_dim = hidden;
    m.vocab_size = vocab;
    m.context_tokens = context;
    m.moe_expert_count = experts;
    m.moe_topk = top_k;
    m.router_kind = RouterKind::Softmax;
    m.kv_format = policy.kv_format;
    m.rht_kv = policy;
    m.state_align = m.page_align = 256;
    m.layer_kinds = kinds;
    m.layers = specs;
    uint32_t count = 0;
    auto section = [&](StateKind kind, uint32_t layer, uint64_t bytes, uint64_t alignment = 256) {
        align_up(m.S_slot,alignment,m.S_slot);
        sections[count++] = {kind,layer,m.S_slot,bytes,alignment};
        m.S_slot += bytes;
    };
    for (uint32_t i = 0; i < layers; ++i) {
        auto& l = specs[i];
        l = {};
        l.alignment = 256;
        if (i % 4 == 3) {
            kinds[i] = LayerKind::SparseFullAttn;
            l.heads = q_heads;
            l.kv_heads = kv_heads;
            l.head_dim = head_dim;
            l.index_dim = index_dim;
            l.pool_ratio = pool_ratio;
            l.kv_source = l.index_source = i;
            l.scale_group = m.kv_format == KvFormat::Bf16 ? 0 : head_dim;
            l.index_dtype = Dtype::F32;
            l.page_offset = m.page_bytes;
            l.page_bytes = page_tokens * stride;
            m.page_bytes += l.page_bytes;
            section(StateKind::IndexRing,i,ring_bytes);
        } else {
            kinds[i] = LayerKind::RecurrentLinear;
            l.heads = gdn_heads;
            l.kv_heads = key_heads;
            l.head_dim = state_dim;
            section(StateKind::Recurrent,i,stored_recurrent_bytes(bf16_state));
            section(StateKind::Convolution,i,conv_bytes);
        }
    }
    section(StateKind::History,ple_layer,4ULL*9*4*hidden);
    // Token tail, last EOS and cursors are in the fixed slot record and bundle header.
    if (mtp) {
        section(StateKind::IndexRing,layers,ring_bytes);
        section(StateKind::MtpHidden,layers,2*hidden + 2*sizeof(uint64_t));
        m.page_bytes += page_tokens * stride;
    }
    if (c.vision) section(StateKind::RopeDelta,HDLAB_NONE,8+3*sizeof(int32_t),8);
    align_up(m.S_slot,256,m.S_slot);
    m.state = {sections.data(),count};
    m.kv_bytes_per_token = m.page_bytes / page_tokens;
    m.bundle_align[0] = 64;
    align_up(sizeof(BundleHeader) + count*sizeof(SectionEntry),64,state_offset);
    // Activation-derived rings cannot be reconstructed from token IDs.
    draft_bundle_bytes = tap && (dspark || policy.draft_kv_offload) ? ring.bundle_bytes() : 0;
    m.bundle_state_bytes[0] = state_offset + m.S_slot + draft_bundle_bytes;
    m.bundle_page_bytes[0] = sizeof(PageHeader) + m.page_bytes;

    table = {};
    std::memcpy(table.digest,weights.digest.data(),32);
    table.table_id = 1;
    table.fd_lease = weights.table_fd;
    table.layer = ple_layer; // ple_layer_ids=[2], layer_id_offset=-1
    const bool ram = TableMode(c.table_mode) == TableMode::Ram;
    ple_prefetch = {0,0,ple_layer,ram,ram};
    table.prefetch_hints = {&ple_prefetch,1};
    table.row_count = ple_rows;
    table.width = table.scale_group = ple_width;
    table.format = Format::Int8Row;
    table.mode = TableMode(c.table_mode);
    table.cache_bytes = c.row_cache_bytes;
    const auto pin = c.table_mode == 3 ? PinKind::EvictableCache : PinKind::PinnedMlock;
    parts[0] = {weights.data_offset,uint64_t(ple_rows)*ple_width,ple_width,ple_width,64,Dtype::U8,pin};
    parts[1] = {weights.scales_offset,uint64_t(ple_rows)*2,2,2,64,Dtype::F16,pin};
    for (auto& p : parts)
        if (p.offset % 64 || !fits(p.offset,p.length,UINT64_MAX)) return false;
    if (parts[0].offset < parts[1].offset + parts[1].length &&
        parts[1].offset < parts[0].offset + parts[0].length) return false;
    table.parts = parts;
    table.decode = decode_ple;
    m.tables = {&table,1};
    pinned_tables = c.table_mode == 0 ? ple_bytes : (c.table_mode == 3 ? 0 : c.row_cache_bytes);
    cache_tables = c.table_mode == 3 ? ple_bytes : 0;
#ifdef HDLAB_MODEL_QWEN4_35B
    if (weights.bf16_table) {
        if (!ram) return false;
        ple_prefetch.mlock_resident = false;
        table.format = Format::Exact;
        pinned_tables = 0;
        cache_tables = uint64_t(ple_rows)*ple_width*2;
        parts[0] = {0,cache_tables,2*ple_width,2*ple_width,2,Dtype::Bf16,PinKind::EvictableCache};
        table.parts = {parts,1};
    }
#endif

    auto& r = request;
    r = {};
    r.generation = generation;
    r.ceiling = 80 * gib;
    r.available = available;
    r.n_active = c.n_active;
    r.n_pm = c.n_pm;
    r.n_transit = c.n_transit;
    r.n_verify_cap = c.n_verify_cap;
    r.draft = DraftStrategy(c.draft_mask);
    r.G = c.guard_bytes;
    r.repack = 16ULL<<20;
    r.S_slot = m.S_slot;
    r.page_count = c.pages;
    r.page_bytes = m.page_bytes;
    r.kv_bytes_per_token = m.kv_bytes_per_token;
    r.separate_draft_kv = draft_bytes;
    r.metadata_per_page = sizeof(PageLease) + sizeof(PageRef);
    r.penalty_vocab = vocab;
    if (!add_slice(r.W,1,weights.trunk) || !add_slice(r.W,1,adapters.bytes) ||
        (c.vision && !add_slice(r.W,1,enc.weights ? enc.weights : weights.vision)) ||
        (mtp && !add_slice(r.W,1,draft.weights ? draft.weights : weights.mtp)) ||
        (tap && !add_slice(r.W,1,draft.weights ? draft.weights : weights.block_drafter))) return false;
    const uint64_t logits = c.logits_rows ? c.logits_rows : rows;
    const uint64_t mask_bytes = 4*ceil_div(vocab,32);
    const uint64_t image_rows = c.vision ? std::min(rows,c.max_image_tiles) : 0;
    const uint64_t proposals = c.draft_mask ? c.max_k : 0;
    if (!add_slice(r.F,slots,sizeof(SlotRecord)+sizeof(ResidentMap)+16) ||
        !add_slice(r.F,1,sizeof(Descriptor)) ||
        !add_slice(r.input_bytes,1,sizeof(StageHeader)) ||
        !add_slice(r.input_bytes,slots,sizeof(SlotRecord)+8) ||
        !add_slice(r.input_bytes,rows,sizeof(RowRecord)+sizeof(PageRef)+sizeof(PageCopy)+4) ||
        !add_slice(r.input_bytes,logits,mask_bytes) ||
        !add_slice(r.input_bytes,image_rows,6144+sizeof(VisionSpanC)+12) ||
        !add_slice(r.input_bytes,proposals ? rows : 0,4*ceil_div(proposals+1,32)) ||
        !add_slice(r.output_bytes,slots,sizeof(SlotResultC)) ||
        !add_slice(r.output_bytes,std::max<uint64_t>(rows,slots*proposals),
                   sizeof(TokenResultC)+uint64_t(c.logprobs_k)*sizeof(LogprobC))) return false;

    // Serial sampling reuses a single candidate array across scoring rows.
    const uint64_t sampler = vocab*sizeof(Candidate) + logits*(4ULL*vocab + mask_bytes);
    // The persisting prefix is [xq, hq, dbuf, router]. Each Down writes
    // exactly one FP32 [row, k_slot, H] slice, regardless of task order.
    constexpr uint64_t down = 4ULL*top_k*hidden;
    constexpr uint64_t hot = hidden + top_k*expert_width + down +
                             4*experts + top_k*sizeof(Route);
    dbuf_bytes = down*rows;
    l2_window_bytes = hot*rows;
    constexpr uint64_t queues = 2*top_k*sizeof(Route);
    constexpr uint64_t ple = 4ULL*(hidden+5*hidden+channels);
    constexpr uint64_t row_work = hot + queues + ple +
        2*(top_k*3*expert_width+shared_width*3+8*hidden+channels);
    r.prefill = row_work*c.chunk_tokens + sampler;
    r.decode = row_work*c.bucket_rows + sampler;
    journal_bytes = tree_bytes = 0;
    if (c.vision) {
        r.encode = enc.scratch_bytes;
        if (!add_slice(r.encode,rows,2*hidden+12)) return false;
    }
    if (c.draft_mask) {
        r.propose = draft.scratch_bytes;
        if (c.n_verify_cap) {
            const uint64_t verifying = std::min(c.n_verify_cap,c.n_active);
            // The ABI selects tree vs chain at step time. Reserve one
            // reusable layer for the worst case, never one per slot/layer.
            tree_bytes = tree_scratch_bytes;
            if (!checked_mul(verifying,verify_journal_bytes,journal_bytes)) return false;
            r.verify = r.decode;
            // Keep pre-conv inputs and companion ring writes separate from
            // the compact GDN journal. None can overwrite committed state.
            const uint64_t companions = 4ULL*(gdn_layers*channels+channels+
                index_dim*(qsa_layers+mtp)) + (mtp ? 2*hidden : 0);
            if (!add_slice(r.verify,1,journal_bytes) || !add_slice(r.verify,1,tree_bytes) ||
                !add_slice(r.verify,std::min<uint64_t>(c.bucket_rows,verify_rows*verifying),
                    companions+sizeof(VerifyNode)+sizeof(TargetDraw)+sizeof(uint32_t)+
                    stride*(qsa_layers+mtp))) return false;
        }
        if (dspark) {
            // The ring append helper persists alongside Live's tiled scratch.
            if (!add_slice(r.F,1,draft.scratch_bytes) || !add_slice(r.F,slots,6*sizeof(DraftProposal))) return false;
        } else if (tap && (!add_slice(r.F,1,draft.scratch_bytes) ||
                    !add_slice(r.decode,1,draft.scratch_bytes) ||
                    !add_slice(r.prefill,1,draft.scratch_bytes))) return false;
    }
    // Live leases persist concurrently with staging and the sampler. The
    // layout includes journal, tree scratch, router and logits exactly once.
    if (weights.live_scratch) {
        r.prefill = r.decode = weights.live_scratch;
        if (dspark) r.propose = weights.live_scratch;
        if (r.verify) r.verify = weights.live_scratch;
        if (!add_slice(r.F,c.bucket_rows,4*hidden) || !add_slice(r.F,1,r.encode)) return false;
    }
    if (c.graph_count && !add_slice(r.F,c.graph_count,graph_pool_bytes)) return false;
    // Persistent device sampler, including penalties, top-k and sparse fallback.
    if (!add_slice(r.F,vocab,sizeof(Candidate)+sizeof(Logprob)+8) ||
        !add_slice(r.F,1,mask_bytes+4*hidden+256*1024)) return false;
    uint64_t fingerprint = hash_bytes(0xcbf29ce484222325ULL,&c,sizeof(c));
    fingerprint = hash_bytes(fingerprint,weights.digest.data(),32);
    fingerprint = hash_bytes(fingerprint,weights.tokenizer_digest.data(),32);
    if (c.vision) {
        fingerprint = hash_bytes(fingerprint,weights.vision_digest.data(),32);
        fingerprint = hash_bytes(fingerprint,&weights.recipe_version,sizeof(weights.recipe_version));
    }
    if (c.draft_mask) fingerprint = hash_bytes(fingerprint,&weights.draft_policy,sizeof(weights.draft_policy));
    if (mtp || tap) fingerprint = hash_bytes(fingerprint,weights.sidecar_digest.data(),32);
    fingerprint = hash_bytes(fingerprint,&exec_mode,sizeof(exec_mode));
    fingerprint = hash_bytes(fingerprint,&math_flags,sizeof(math_flags));
    const auto key = policy_key(policy);
    fingerprint = hash_bytes(fingerprint,key.data(),sizeof(key));
    const uint64_t shape[] = {7,r.prefill,r.decode,r.verify,hidden,vocab,stride,64,pool_ratio,1,m.S_slot,
        m.bundle_state_bytes[0],m.bundle_page_bytes[0],r.W,r.F,r.encode,r.propose};
    m.layout_fingerprint = hash_bytes(fingerprint,shape,sizeof(shape));
    r.layout_fingerprint = m.layout_fingerprint;
    layout_id = hash_bytes(m.layout_fingerprint,&generation,sizeof(generation));
    if (!layout_id || !valid_layout() || !plan_arena(r,plan)) return false;
    const uint64_t shadows = std::min(c.n_active,c.n_verify_cap);
    uint64_t charge;
    if (!checked_mul(slots+shadows,plan.S_slot,charge) || plan.S.bytes != charge) return false;
    host_fixed = plan.pinned_bytes;
    if (!add_slice(host_fixed,rows,4*hidden+sizeof(PleRows))) return false;
    if ((c.vision && !checked_add(host_fixed,enc.host_bytes,host_fixed)) ||
        (c.draft_mask && !checked_add(host_fixed,draft.host_bytes,host_fixed))) return false;
    rank = abi::record<RankCapsC>();
    rank.page_tokens = page_tokens;
    rank.W = plan.W.bytes;
    rank.F = plan.F.bytes;
    rank.C = plan.C.bytes;
    rank.S_slot = plan.S_slot;
    rank.S = plan.S.bytes;
    rank.P = plan.P.bytes;
    rank.T = plan.T.bytes;
    rank.G = plan.G.bytes;
    rank.kv_bytes_per_token = m.kv_bytes_per_token;
    rank.page_bytes = plan.page_bytes;
    rank.page_count = c.pages;
    rank.arena_align = rank.state_align = rank.page_align = plan.base_alignment;
    rank.io_align = 64;
    rank.input_bytes = r.input_bytes;
    rank.output_bytes = r.output_bytes;
    rank.pinned_bytes = plan.pinned_bytes;
    if (!add_slice(rank.pinned_bytes,rows,4*hidden)) return false;
    rank.init_peak_bytes = plan.init_peak - rank.G;
    rank.serve_peak_bytes = plan.serve_peak - rank.G;
    rank.usable_bytes = plan.usable_bytes;
    return true;
}

// The shared validator currently recognizes only the two legacy formats.
// Check the v6 layout directly, including the exact extent of each QSA source.
bool Descriptor::valid_layout() const {
    const auto& m = model;
    if (!valid_policy(m.rht_kv) || m.kv_format != m.rht_kv.kv_format || !m.layout_fingerprint ||
        m.n_layers != layers || m.layers.size() != layers || m.layer_kinds.size() != layers ||
        m.hidden_dim != hidden || m.vocab_size != vocab || m.moe_topk > m.moe_expert_count ||
        m.topology != Topology::Tp1Local || m.state_align != 256 || m.page_align != 256 ||
        m.S_slot%256 || m.page_bytes%256 || m.kv_bytes_per_token*page_tokens != m.page_bytes)
        return false;
    const uint64_t bytes = m.kv_format == KvFormat::Bf16 ? sizeof(Bf16Page) : sizeof(QsaPage);
    uint64_t end = 0;
    for (unsigned i = 0; i < layers; ++i) {
        const auto& l = m.layers[i];
        if (l.alignment != 256 || l.page_offset%256) return false;
        if (i%4 == 3) {
            if (m.layer_kinds[i] != LayerKind::SparseFullAttn || l.page_offset != end ||
                l.page_bytes != bytes || l.head_dim != head_dim || l.kv_heads != kv_heads) return false;
            end += bytes;
        } else if (m.layer_kinds[i] != LayerKind::RecurrentLinear || l.page_bytes) return false;
    }
    if (end + loader.mtp*bytes != m.page_bytes) return false;
    end = 0;
    for (const auto& s : m.state) {
        if (!power_of_two(s.alignment) || s.alignment > m.state_align || s.offset%s.alignment ||
            s.offset < end || !s.bytes || !fits(s.offset,s.bytes,m.S_slot)) return false;
        end = s.offset+s.bytes;
    }
    return true;
}

bool Descriptor::caps(ModelCapsC& out, uint64_t features) const {
    if (!out.rank_capacity || out.rank_capacity > 4 || !abi::header(out.ranks) ||
        !layout_id || !plan.usable_bytes) return false;
    out.generation = request.generation;
    out.layout_id = layout_id;
    out.feature_bits = features;
    out.vocab = vocab;
    out.context_tokens = context;
    out.rank_count = 1;
    out.ranks[0] = rank;
    out.pinned_tables = pinned_tables;
    out.cache_tables = cache_tables;
    out.resident_table_bytes = pinned_tables + cache_tables;
    out.host_fixed_bytes = host_fixed;
    out.host_transit_bytes = 0;
    for (unsigned i = 0; i < 4; ++i) {
        out.bundle_state_bytes[i] = model.bundle_state_bytes[i];
        out.bundle_page_bytes[i] = model.bundle_page_bytes[i];
        out.bundle_align[i] = model.bundle_align[i];
    }
    return true;
}
} // namespace hdlab::qwen38
