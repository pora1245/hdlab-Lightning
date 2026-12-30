#include "dsv41_fitq20.hpp"
#include "quant/bf16/bf16.hpp"
#include <cstring>
#include <cstdlib>
#include <set>
#if HDLAB_HAS_CUDA
#include "dsv41_weights.hpp"
#endif

namespace hdlab::dsv41 {
namespace {
using namespace std;
using namespace fitq20;
void require(bool valid, const string& key) {
    if (!valid) throw runtime_error("invalid DeepSeek FITQ 2.0 " + key);
}
bool linear(const Tensor& t) { return t.kind == Kind::Packed || t.kind == Kind::Plain8; }
const Tensor* find_projection(const Container& ws, const string& name) {
    if (auto* t = ws.find_tensor(name + ".weight")) return t;
    return ws.find_tensor(name);
}
string prefix(int layer, const Config &c) {
    return (layer < c.num_layers ? "layers." + to_string(layer) :
                                  "mtp." + to_string(layer - c.num_layers)) + ".ffn.";
}

struct Triple {
    const Tensor *gate, *up, *down;
    uint32_t gate_row{}, up_row{}, down_row{};
};
Triple projections(const Fitq20Checkpoint& cp, int layer, int expert) {
    const auto& c = cp.config;
    const auto& ws = cp.container;
    const auto f = prefix(layer,c);
    const bool shared = expert < 0;
    const bool stacked = !shared && cp.stacked[layer];
    const auto root = f + (shared ? "shared_experts." : "experts.");
    const uint64_t h = c.hidden_size, d = c.moe_intermediate_size;
    auto get = [&](const string& name, uint64_t n, uint64_t k) {
        auto* t = find_projection(ws, name);
        require(t && linear(*t) && t->shape == vector<uint64_t>{n, k} && n <= UINT32_MAX, name);
        return t;
    };
    if (stacked) {
        // FITQ packed streams are rank two. Flatten [E, 2I, H] and [E, H, I]
        // on the output axis, never across the K-major tile dimension.
        auto* gu = get(root + "gate_up_proj", 2 * d * (layer < c.num_layers ? c.num_routed_experts : 128), h);
        auto* down = get(root + "down_proj", h * (layer < c.num_layers ? c.num_routed_experts : 128), d);
        require(d % gu->rot_out == 0 && h % down->rot_out == 0, root + "rotation");
        return {gu, gu, down, uint32_t(2 * d * expert), uint32_t((2 * expert + 1) * d), uint32_t(h * expert)};
    }
    const auto path = shared ? root : root + to_string(expert) + ".";
    if (!shared && find_projection(ws, path + "gate_up")) {
        auto* gu = get(path + "gate_up", 2 * d, h);
        auto* down = get(path + "down", h, d);
        require(d % gu->rot_out == 0, path + "gate_up rotation");
        return {gu, gu, down, 0, uint32_t(d), 0};
    }
    return {get(path + "w1", d, h), get(path + "w3", d, h), get(path + "w2", h, d)};
}

struct Slice2D {
    uint32_t row{}, col{}, rows{}, cols{};
};
struct Stage {
    const Tensor& t;
    Slice2D slice;
    uint64_t data{}, scales{}, signs{}, out_signs{};
    uint64_t pitch{}, width{}, height{}, source{};
    uint32_t block{};
    bool repack{}, decode_bf16{}, pack_mix{};
    int layer{-1}, local{-1}, projection{-1};
    uint32_t active_start{}, active_width{};
};
uint64_t aligned(uint64_t n) { return (n + 255) & ~uint64_t(255); }

// Planning and upload walk the same slices and align each part identically.
template<class Emit>
Fitq20RankBytes visit(const Fitq20Checkpoint& cp, const ExpertPartitionPlan& ep, int rank,
                      bool host_embed, bool dspark, const PartitionPlan* parts, Emit emit) {
    const auto& c = cp.config;
    const auto& ws = cp.container;
    require(ep.tp > 0 && ep.tp <= max_tp && rank >= 0 && rank < ep.tp &&
            ep.num_experts == c.num_routed_experts && ep.full_inter_dim == c.moe_intermediate_size, "partition");
    require(!dspark || cp.has_mtp, "missing MTP weights");
    if (parts) require(parts->tp == ep.tp, "TP mismatch");
    auto select = [&](const vector<Vocab> PartitionPlan::*field, int size, int align) {
        align = gcd(size, align);
        const auto v = parts ? (parts->*field).at(rank) : uniform_shard(rank, ep.tp, size / align, align);
        require(v.offset >= 0 && v.rows >= 0 && v.offset <= size - v.rows, "projection range");
        return v;
    };
    Fitq20RankBytes result;
    result.local_experts = ep.ranks[rank].size();
    auto reserve = [&](uint64_t bytes) {
        const auto offset = result.device_bytes;
        require(bytes <= UINT64_MAX - 255 - offset, "rank size");
        result.device_bytes += aligned(bytes);
        return offset;
    };
    map<tuple<string,uint32_t,uint32_t>,uint64_t> input_signs;
    auto matrix = [&](Stage s) {
        auto& t = s.t;
        auto [r, k, n, d] = s.slice;
        require(n && d && (r | k | n | d) % 16 == 0 && r % t.rot_out == 0 && n % t.rot_out == 0 &&
                k % t.rot_in == 0 && d % t.rot_in == 0 && uint64_t(k) + d <= t.shape[1] &&
                uint64_t(r) + n <= t.shape[0] && t.rot_in <= 8192 && t.rot_out <= 8192, t.name);
        if (t.kind == Kind::Packed) {
            const auto tile = 4ull * tile_words(t.code);
            s.pitch = t.shape[0] / 16 * tile;
            s.source = (k / 16) * s.pitch + (r / 16) * tile;
            s.width = (n / 16) * tile;
            s.height = d / 16;
        } else {
            s.pitch = t.shape[1];
            s.source = r * s.pitch + k;
            s.width = d;
            s.height = n;
        }
        s.data = reserve(s.width * s.height);
        s.scales = reserve(4ull * n);
        if (t.rot_out > 1) {
            require(r % 32 == 0, t.name + " output signs");
            s.out_signs = reserve(4ull * ((n + 31ull) / 32));
        }
        if (t.rot_in > 1) {
            require(k % 32 == 0, t.name + " input signs");
            auto [it, fresh] = input_signs.try_emplace(make_tuple(t.sign_in, k, d));
            if (fresh) it->second = reserve(4ull * ((d + 31ull) / 32));
            s.signs = it->second;
        }
        s.block = resolve_a8_block_size(d, ws.a8_block_size);
        s.repack = (t.rot_in > 1 || s.projection >= 0) && s.block == 128 && can_repack_sm80(t.code, n, d);
        if (s.repack) {
            // A strip contains four K tiles (packed) or 128 rows (plain8).
            uint64_t unit = s.width * (t.kind == Kind::Packed ? 4 : 128);
            result.repack_bytes = max(result.repack_bytes, min(s.width * s.height, max(unit, uint64_t(8) << 20)));
        }
        ++result.matrices;
        emit(s);
    };
    for (const auto& [key,t] : ws.tensors) {
        if (t.kind == Kind::Signs || (!dspark && key.starts_with("mtp.")) ||
            key.starts_with("vision.") || key.starts_with("aligner.") || key.starts_with("image_")) continue;
        if ((key.starts_with("layers.") || key.starts_with("mtp.")) && (key.find(".ffn.experts.") != string::npos ||
                                           key.find(".ffn.shared_experts.") != string::npos)) continue;
        if ((host_embed && key == "embed.weight") || key.ends_with(".engram.embed.weight")) {
            for (auto& [part,ref] : t.parts) result.host_bytes += ref.nbytes;
            continue;
        }
        require(t.shape[0] <= UINT32_MAX && (t.shape.size() < 2 || t.shape[1] <= UINT32_MAX), key);
        Stage s{t, {0, 0, uint32_t(t.shape[0]), t.shape.size() > 1 ? uint32_t(t.shape[1]) : 1u}};
        if (key == "embed.weight" || key == "head.weight") {
            auto v = select(key == "embed.weight" ? &PartitionPlan::embed : &PartitionPlan::head,
                            c.vocab_size, max(128, int(t.rot_out)));
            if (parts && parts->replicate_lm_head && key == "head.weight") v = {0, c.vocab_size};
            if (!v.rows) continue;
            s.slice.row = v.offset;
            s.slice.rows = v.rows;
        }
        if (key == "mtp.2.markov_head.head.weight") {
            auto v = select(&PartitionPlan::head, c.vocab_size, 128);
            s.slice.row = v.offset;
            s.slice.rows = v.rows;
        }
        if (parts && parts->attn.rows && key.starts_with("layers.")) {
            auto [start, count] = parts->attn;
            if (key.ends_with(".attn.wq_b.weight")) {
                s.slice.row = start * 512;
                s.slice.rows = count * 512;
            } else if (key.ends_with(".attn.wo_a.weight")) {
                s.slice.row = start * 128;
                s.slice.rows = count * 128;
            } else if (key.ends_with(".attn.wo_b.weight")) {
                s.slice.col = start * 128;
                s.slice.cols = count * 128;
            }
        }
        if (linear(t) && (key.ends_with(".attn.indexer.wk.weight") ||
                          key.ends_with(".attn.compressor.wkv.weight") ||
                          key.ends_with(".attn.compressor.wgate.weight"))) {
            // compress_batch reads these unsharded matrices directly as BF16.
            const bool indexer = key.ends_with(".attn.indexer.wk.weight");
            require(s.slice.rows == (indexer ? 128u : 512u) &&
                    s.slice.cols == (indexer ? 512u : uint32_t(c.hidden_size)), key);
            s.decode_bf16 = true;
            s.data = reserve(2ull * s.slice.rows * s.slice.cols);
            emit(s);
        } else if (linear(t) && key.ends_with(".attn.wo_a.weight")) {
            // Each group has its own 4096-wide input. Split before repacking
            // so both Plain8 and packed tensors retain their native layout.
            require(s.slice.rows % 1024 == 0, key);
            for (unsigned i = 0; i < s.slice.rows; i += 1024) {
                auto group = s;
                group.slice.row += i;
                group.slice.rows = 1024;
                matrix(group);
            }
        } else if (linear(t)) matrix(s);
        else {
            require(t.kind == Kind::Exact || t.kind == Kind::Int8Row, key);
            const auto& data = t.part(t.kind == Kind::Exact ? "data" : "u8");
            s.pitch = s.width = data.nbytes / t.shape[0];
            s.source = s.slice.row * s.pitch;
            s.height = s.slice.rows;
            // The fast mix MMA rounds FP32 coefficients to BF16 on every
            // invocation. Do that once at upload, preserving the reference path.
            auto enabled = [](const char* name) {
                const char* setting = std::getenv(name);
                return !setting || std::strcmp(setting, "0") != 0;
            };
            s.pack_mix = t.kind == Kind::Exact && t.dtype == "F32" &&
                         (key.ends_with(".hc_attn_fn") || key.ends_with(".hc_ffn_fn")) &&
                         enabled("HDLAB_MHC_FN_BF16_CACHE") && enabled("HDLAB_DSV41_FAST_MHC") &&
                         enabled("HDLAB_DSV41_OVERLAP_MHC") && s.width % 64 == 0;
            s.data = reserve(s.width * s.height / (s.pack_mix ? 2 : 1));
            if (t.kind == Kind::Int8Row) s.scales = reserve(2ull * s.height);
            emit(s);
        }
    }
    for (int layer = 0; layer < c.num_layers + (dspark ? 3 : 0); ++layer) {
        auto triple = [&](int local, ExpertSlice slice) {
            auto p = projections(cp, layer, slice.global_expert);
            const uint32_t h = c.hidden_size, d = c.moe_intermediate_size;
            // A rotation may straddle a logical 128-column cut. Stage the
            // enclosing blocks and suppress the halo before the down RHT.
            const auto block = max({16u, p.gate->rot_out, p.up->rot_out, p.down->rot_in});
            const uint32_t begin = slice.offset / block * block;
            const uint32_t end = (slice.offset + slice.width + block - 1) / block * block;
            require(end <= d && begin < end, "expert width");
            if (local >= 0 && layer < c.num_layers)
                result.inter_width = max(result.inter_width, end - begin);
            auto add = [&](const Tensor& t, Slice2D view, int projection) {
                Stage s{t, view};
                s.layer = layer;
                s.local = local;
                s.projection = projection;
                s.active_start = slice.offset - begin;
                s.active_width = slice.width;
                matrix(s);
            };
            add(*p.gate, {p.gate_row + begin, 0, end - begin, h}, 0);
            add(*p.up, {p.up_row + begin, 0, end - begin, h}, 1);
            add(*p.down, {p.down_row, begin, h, end - begin}, 2);
        };
        if (find_projection(ws, prefix(layer,c) + "shared_experts.w1")) {
            auto v = select(&PartitionPlan::shared, c.moe_intermediate_size, 128);
            if (v.rows) triple(-1, {-1, v.offset, v.rows});
        }
        const auto before = result.device_bytes;
        if (layer < c.num_layers) {
            for (size_t i = 0; i < result.local_experts; ++i) triple(i, ep.ranks[rank][i]);
        } else {
            auto v = select(&PartitionPlan::dspark_ep, 128, 1);
            for (int i = 0; i < v.rows; ++i) triple(i, {v.offset + i, 0, c.moe_intermediate_size});
        }
        result.expert_bytes += result.device_bytes - before;
    }
    return result;
}
} // namespace

Fitq20Checkpoint inspect_fitq20_checkpoint(const std::string& dir, bool dspark) {
    Fitq20Checkpoint cp{Config(dir, dspark, CheckpointFormat::Fitq20),
                        fitq20::Container::open(dir, {.verify = fitq20::VerifyMode::Streamed}), false, {}};
    const auto& c = cp.config;
    const auto& ws = cp.container;
    auto vocab = [&](const string& key, bool embedding) {
        const auto& t = ws.tensor(key);
        const bool quantized = embedding ? t.kind == Kind::Int8Row : linear(t);
        require((quantized || (t.kind == Kind::Exact && t.dtype == "BF16")) &&
                t.shape == vector<uint64_t>{uint64_t(c.vocab_size), uint64_t(c.hidden_size)}, key);
    };
    vocab("embed.weight", true);
    vocab("head.weight", false);
    for (const auto& [name,t] : ws.tensors) {
        if (name.starts_with("mtp.")) cp.has_mtp = true;
        if (name.ends_with(".engram.wkv.weight")) require(linear(t), name);
    }
    require(!dspark || cp.has_mtp, "missing MTP weights");
    for (int i = 0; i < c.num_layers + (dspark ? 3 : 0); ++i) {
        const auto root = prefix(i,c) + "experts.";
        cp.stacked.push_back(find_projection(ws, root + "gate_up_proj") != nullptr);
        for (int e = 0; e < (cp.stacked.back() ? 1 : i < c.num_layers ? c.num_routed_experts : 128); ++e) projections(cp, i, e);
    }
    return cp;
}

bool fitq20_attention_slice_supported(const Fitq20Checkpoint& cp, Vocab heads) {
    for (const auto& [name, t] : cp.container.tensors) {
        if (!name.starts_with("layers.") || !linear(t)) continue;
        auto aligned = [&](unsigned per_head, unsigned rotation) {
            return heads.offset * per_head % rotation == 0 && heads.rows * per_head % rotation == 0;
        };
        if (name.ends_with(".attn.wo_b.weight") && !aligned(128, t.rot_in)) return false;
        if (name.ends_with(".attn.wq_b.weight") && !aligned(512, t.rot_out)) return false;
    }
    return true;
}

Fitq20RankBytes plan_fitq20_rank_bytes(const Fitq20Checkpoint& cp, const ExpertPartitionPlan& ep,
                                      int rank, bool host_embed, bool dspark, const PartitionPlan* parts) {
    return visit(cp, ep, rank, host_embed, dspark, parts, [](const Stage&) {});
}

std::vector<uint16_t> decode_fitq20_bf16(const Container& ws, const string& name) {
    const auto& t = ws.tensor(name);
    require(linear(t), name);
    ws.verify_tensor(name);
    if (t.rot_in > 1) ws.verify_tensor(t.sign_in);
    vector<float> decoded;
    ws.decode_tensor_f32(name, decoded);
    vector<uint16_t> out(decoded.size());
    for (size_t i = 0; i < decoded.size(); ++i) out[i] = quant::to_bf16(decoded[i]);
    return out;
}

std::vector<uint16_t> load_fitq20_embedding(const Config& cfg) {
    auto ws = Container::open(cfg.root, {.verify = VerifyMode::Lazy});
    const auto& t = ws.tensor("embed.weight");
    ws.verify_tensor(t.name);
    require(t.shape == vector<uint64_t>{uint64_t(cfg.vocab_size), uint64_t(cfg.hidden_size)}, t.name);
    vector<uint16_t> out(size_t(cfg.vocab_size) * cfg.hidden_size);
    if (t.kind == Kind::Exact && t.dtype == "BF16") memcpy(out.data(), t.part("data").ptr, out.size() * 2);
    else {
        require(t.kind == Kind::Int8Row, t.name);
        const auto* scales = reinterpret_cast<const uint16_t*>(t.part("scale").ptr);
        const auto* data = t.part("u8").ptr;
        vector<float> row(cfg.hidden_size);
        for (int r = 0; r < cfg.vocab_size; ++r) {
            auto base = size_t(r) * cfg.hidden_size;
            dequant_int8row(data + base, scales + r, 1, cfg.hidden_size, row.data());
            for (int j = 0; j < cfg.hidden_size; ++j) out[base + j] = quant::to_bf16(row[j]);
        }
    }
    return out;
}

#if HDLAB_HAS_CUDA
Fitq20RankWeights stage_fitq20_rank(Memory& memory, const Fitq20Checkpoint& cp, const ExpertPartitionPlan& ep,
                                    int rank, bool host_embed, bool dspark, const PartitionPlan* parts) {
    Fitq20RankWeights out;
    const auto& ws = cp.container;
    // Stacked experts and split projections may visit the same mapping
    // repeatedly. Release only after the final synchronous host transfer.
    std::map<const Tensor*, size_t> uses;
    out.bytes = visit(cp, ep, rank, host_embed, dspark, parts, [&](const Stage& s) { ++uses[&s.t]; });
    const size_t layers = cp.config.num_layers + (dspark ? 3 : 0);
    out.experts.resize(layers, vector<Fitq20ExpertSlot>(out.bytes.local_experts));
    for (size_t i = cp.config.num_layers; i < layers; ++i)
        out.experts[i].resize(parts ? parts->dspark_ep[rank].rows : uniform_shard(rank, ep.tp, 128, 1).rows);
    out.shared.resize(layers);
    out.shared_ranges.resize(layers);
    auto* arena = memory.get<uint8_t>(out.bytes.device_bytes);
    Memory transient;
    auto* strip = out.bytes.repack_bytes ? transient.get<uint8_t>(out.bytes.repack_bytes) : nullptr;
    set<string> verified;
    set<uint64_t> uploaded_signs;
    auto verify = [&](const string& key) {
        if (verified.insert(key).second) ws.verify_tensor(key);
    };
    auto copy = [&](uint64_t off, const void* src, uint64_t n) {
        check(cudaMemcpy(arena + off, src, n, cudaMemcpyHostToDevice));
    };
    auto stage = [&](const Stage& s) {
        const auto& t = s.t;
        if (s.decode_bf16) {
            auto values = decode_fitq20_bf16(ws, t.name);
            copy(s.data, values.data(), values.size() * sizeof(uint16_t));
            out.raw[t.name] = arena + s.data;
            return;
        }
        verify(t.name);
        auto [row,col,n,d] = s.slice;
        if (t.name == "embed.weight") out.embed = {int(row), int(n)};
        if (t.name == "head.weight") out.head = {int(row), int(n)};
        auto* dst = arena + s.data;
        if (!linear(t)) {
            if (s.pack_mix) {
                const auto* src = t.part("data").ptr + s.source;
                vector<uint16_t> values(s.width * s.height / sizeof(float));
                for (size_t i = 0; i < values.size(); ++i) {
                    float v;
                    memcpy(&v, src + i * sizeof(float), sizeof(float));
                    values[i] = quant::to_bf16(v);
                }
                copy(s.data, values.data(), values.size() * sizeof(uint16_t));
                out.raw[t.name + ".bf16"] = dst;
            } else if (t.kind == Kind::Int8Row) {
                copy(s.data, t.part("u8").ptr + s.source, s.width * s.height);
                copy(s.scales, t.part("scale").ptr + 2ull * row, 2ull * n);
                out.raw[t.name + ".u8"] = dst;
                out.raw[t.name + ".scale"] = arena + s.scales;
            } else {
                copy(s.data, t.part("data").ptr + s.source, s.width * s.height);
                out.raw[t.name] = dst;
            }
            return;
        }
        const bool packed = t.kind == Kind::Packed;
        Fitq20Weight w{};
        w.data = dst;
        w.rows = n;
        w.cols = d;
        w.code = t.code;
        w.unit = packed ? t.unit : 1.f;
        w.rot_in = t.rot_in;
        w.rot_out = t.rot_out;
        w.a8_block_size = s.block;
        copy(s.scales, t.part("s_row").ptr + 4ull * row, 4ull * n);
        w.s_row = reinterpret_cast<float*>(arena + s.scales);
        if (t.rot_in > 1) {
            if (uploaded_signs.insert(s.signs).second) {
                verify(t.sign_in);
                copy(s.signs, ws.sign_words(t.sign_in) + col / 32, 4ull * ((d + 31ull) / 32));
            }
            w.sign_in = reinterpret_cast<uint32_t*>(arena + s.signs);
        }
        if (t.rot_out > 1) {
            copy(s.out_signs, t.part("out_signs").ptr + row / 8, 4ull * ((n + 31ull) / 32));
            w.out_signs = reinterpret_cast<uint32_t*>(arena + s.out_signs);
        }
        const auto* src = t.part(packed ? "streams" : "u8").ptr + s.source;
        if (!s.repack) {
            check(cudaMemcpy2D(dst, s.width, src, s.pitch, s.width, s.height, cudaMemcpyHostToDevice));
        } else {
            const uint64_t unit = packed ? 4 : 128;
            const uint64_t batch = max(uint64_t(1), out.bytes.repack_bytes / (s.width * unit));
            for (uint64_t i = 0; i < s.height; i += batch * unit) {
                const auto count = min(batch * unit, s.height - i);
                check(cudaMemcpy2D(strip, s.width, src + i * s.pitch, s.pitch, s.width, count, cudaMemcpyHostToDevice));
                auto status = packed ? repack_packed_kstrip_sm80(strip, dst, w.code, n, d, i / unit, count / unit, nullptr)
                                     : repack_plain8_nstrip_sm80(strip, dst, n, d, i / unit, (count + 127) / unit, nullptr);
                require(status == DispatchStatus::Ok, t.name + " repack");
            }
            w.layout = 1;
        }
        if (t.name.ends_with(".attn.wo_a.weight")) out.linear.emplace(t.name+"."+to_string(row/1024), w);
        else if (s.projection < 0) out.linear.emplace(t.name, w);
        else {
            auto& slot = s.local < 0 ? out.shared[s.layer] : out.experts[s.layer][s.local];
            slot.active_start = s.active_start;
            slot.active_width = s.active_width;
            if (s.projection == 0) {
                slot.gate = w;
                if (s.local < 0) out.shared_ranges[s.layer] = {int(row + s.active_start), int(s.active_width)};
            } else if (s.projection == 1) slot.up = w;
            else slot.down = w;
        }
    };
    visit(cp, ep, rank, host_embed, dspark, parts, [&](const Stage& s) {
        const auto& t = s.t;
        stage(s);
        if (!--uses.at(&t)) ws.discard_tensor(t);
    });
    check(cudaStreamSynchronize(nullptr));
    return out;
}
#endif
} // namespace hdlab::dsv41
