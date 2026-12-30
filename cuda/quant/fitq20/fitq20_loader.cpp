// SPDX-License-Identifier: Apache-2.0
#include "quant/fitq20/fitq20_loader.hpp"
#include "quant/fitq20/fitq20_json.hpp"
#include "quant/fitq20/fitq20_sha256.hpp"
#include "core/platform_os.hpp"

#include <algorithm>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace hdlab::fitq20 {

using detail::Json;
using detail::require;

namespace {

bool is_lower_hex64(std::string_view s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool is_pow2_u64(uint64_t x) {
    return x != 0ull && (x & (x - 1ull)) == 0ull;
}

bool is_plain_filename(std::string_view name) {
    if (name.empty() || name == "." || name == "..") return false;
    for (char c : name) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_valid_source_file_name(std::string_view name) {
    if (!is_plain_filename(name)) return false;
    if (name == "fitq_manifest.json") return false;
    if (name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json")) return false;
    if (name.ends_with(".fitq") || name.ends_with(".fitq.shard")) return false;
    return true;
}

uint64_t exact_dtype_itemsize(std::string_view dt) {
    if (dt == "BOOL" || dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 1ull;
    if (dt == "U16" || dt == "I16" || dt == "F16" || dt == "BF16") return 2ull;
    if (dt == "U32" || dt == "I32" || dt == "F32") return 4ull;
    if (dt == "U64" || dt == "I64" || dt == "F64") return 8ull;
    return 0ull;
}

bool valid_fp32_normal_scale(uint32_t bits) {
    const uint32_t exp = (bits >> 23) & 0xFFu;
    return exp >= 1u && exp <= 254u;
}

bool valid_fp16_finite_nonzero(uint16_t bits) {
    const uint16_t exp = static_cast<uint16_t>((bits >> 10) & 0x1Fu);
    const uint16_t mag = static_cast<uint16_t>(bits & 0x7FFFu);
    return exp != 0x1Fu && mag != 0u;
}

bool valid_sign_tail(const uint8_t* bytes, uint32_t n) {
    const uint32_t rem = n & 31u;
    if (rem == 0u) return true;
    const uint32_t words = (n + 31u) >> 5;
    const uint32_t last = detail::load_u32_le(bytes + static_cast<size_t>(words - 1u) * 4u);
    const uint32_t mask = ~((1u << rem) - 1u);
    return (last & mask) == 0u;
}

std::string read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    require(bool(ifs), "failed to open FITQ 2.0 file");
    const std::streamsize sz = ifs.tellg();
    require(sz >= 0, "failed to size FITQ 2.0 file");
    std::string out(static_cast<size_t>(sz), '\0');
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) require(bool(ifs.read(out.data(), sz)), "failed to read FITQ 2.0 file");
    return out;
}

std::string compute_weights_sha256_v2(const Json& root) {
    const Json& meta = root.at("meta");
    const Json& tsha = meta.at("tensor_sha256");
    const Json& tensors = root.at("tensors");
    require(tsha.is_object() && tensors.is_object(), "tensor_sha256 and tensors must be objects");

    std::string pre;
    pre.reserve(root.raw.size() + 64u);
    pre += "{\"tensor_sha256\":";
    detail::append_canonical_value(pre, tsha);
    pre += ",\"tensors\":{";
    for (size_t i = 0; i < tensors.object.size(); ++i) {
        if (i) pre.push_back(',');
        detail::append_canonical_string(pre, tensors.object[i].first);
        pre.push_back(':');
        const Json& rec = tensors.object[i].second;
        require(rec.is_object(), "tensor record must be an object");
        const Json& kind_j = rec.at("kind");
        require(kind_j.is_string(), "tensor kind must be string");
        const bool has_unit = (kind_j.str == "packed" || kind_j.str == "packedrow");

        pre.push_back('{');
        bool first_k = true;
        for (const auto& [k, v] : rec.object) {
            if (k == "parts" || k == "shard") continue;
            if (!first_k) pre.push_back(',');
            first_k = false;
            detail::append_canonical_string(pre, k);
            pre.push_back(':');
            if (has_unit && k == "unit") {
                const float u_f32 = static_cast<float>(v.as_double());
                require(std::isfinite(u_f32), "nonfinite tensor unit");
                uint32_t u_bits = 0u;
                std::memcpy(&u_bits, &u_f32, 4);
                char hex[12];
                std::snprintf(hex, sizeof(hex), "\"%08x\"", u_bits);
                pre += hex;
            } else {
                detail::append_canonical_value(pre, v);
            }
        }
        pre.push_back('}');
    }
    pre += "}}";
    return detail::sha256_hex(pre);
}

struct StEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin{};
    uint64_t end{};
};

void check_exact_keys(const Json& obj, const std::set<std::string_view>& required,
                      const std::set<std::string_view>& optional = {}) {
    require(obj.is_object(), "expected JSON object");
    size_t req_seen = 0;
    for (const auto& [k, _] : obj.object) {
        if (required.count(k)) {
            ++req_seen;
        } else if (!optional.count(k)) {
            throw std::runtime_error("FITQ 2.0 unexpected/forbidden tensor record key: " + k);
        }
    }
    require(req_seen == required.size(), "FITQ 2.0 missing required tensor record key");
}

} // namespace

struct Container::MappedShards {
    bool streamed{};
    struct ShardMap {
        platform::OsFile file;
        platform::OsMapping map;
        uint64_t bytes{};
        uint64_t data_offset{};
        std::map<std::string, StEntry, std::less<>> entries;
    };
    std::deque<ShardMap> shards;
};

Container::Container() = default;
Container::~Container() = default;
Container::Container(Container&&) noexcept = default;
Container& Container::operator=(Container&&) noexcept = default;

const PartRef& Tensor::part(std::string_view logical_name) const {
    const PartRef* p = find_part(logical_name);
    require(p != nullptr, "missing required tensor part");
    return *p;
}

const Tensor& Container::tensor(std::string_view name) const {
    const Tensor* t = find_tensor(name);
    require(t != nullptr, "tensor not found in FITQ 2.0 container");
    return *t;
}

const uint32_t* Container::sign_words(std::string_view sign_name) const {
    if (sign_name.empty()) return nullptr;
    const Tensor& st = tensor(sign_name);
    require(st.kind == Kind::Signs, "sign_in target is not a signs tensor");
    return reinterpret_cast<const uint32_t*>(st.part("bits").ptr);
}

std::string compute_weights_sha256_v2_from_manifest(std::string_view canonical_manifest_json) {
    detail::CanonicalJsonParser parser(canonical_manifest_json);
    Json root = parser.parse_exact();
    return compute_weights_sha256_v2(root);
}

void Container::discard_tensor(const Tensor& t) const {
#ifdef __linux__
    if (!shards_impl_->streamed) return;
    // Only whole read-only file pages owned by this tensor. Any later
    // consumer can refault the verified mapping without stale pointers.
    const auto page = platform::page_size();
    for (const auto& [_, ref] : t.parts) {
        auto addr = reinterpret_cast<uintptr_t>(ref.ptr);
        auto begin = (addr + page - 1) / page * page;
        auto end = (addr + ref.nbytes) / page * page;
        if (end > begin)
            require(!madvise(reinterpret_cast<void*>(begin), end - begin, MADV_DONTNEED),
                    "FITQ 2.0 discard mapped pages");
    }
#else
    (void)t;
#endif
}

void Container::verify_tensor(std::string_view name) const {
    const Tensor& t = tensor(name);
    detail::Sha256 h;
    for (const auto& [pname, pref] : t.parts) {
        (void)pname;
        h.update(pref.ptr, static_cast<size_t>(pref.nbytes));
    }
    require(h.hex() == t.expected_sha256, "FITQ 2.0 tensor SHA-256 mismatch");

    switch (t.kind) {
    case Kind::Packed: {
        const PartRef& sr = t.part("s_row");
        const uint32_t N = static_cast<uint32_t>(t.shape[0]);
        const uint32_t K = static_cast<uint32_t>(t.shape[1]);
        for (uint32_t r = 0u; r < N; ++r) {
            require(valid_fp32_normal_scale(detail::load_u32_le(sr.ptr + static_cast<size_t>(r) * 4u)),
                    "FITQ 2.0 packed s_row not finite normal FP32");
        }
        const PartRef& st = t.part("streams");
        const uint32_t W = tile_words(t.code);
        const uint64_t n_tiles = (uint64_t(N) / 16ull) * (uint64_t(K) / 16ull);
        const auto* words = reinterpret_cast<const uint32_t*>(st.ptr);
        for (uint64_t ti = 0; ti < n_tiles; ++ti) {
            require(check_pad_bits(t.code, words + ti * W, 256u) == 0,
                    "FITQ 2.0 packed tile nonzero pad bits");
        }
        if (t.rot_out > 1u) {
            require(valid_sign_tail(t.part("out_signs").ptr, N),
                    "FITQ 2.0 packed out_signs nonzero high bits");
        }
        break;
    }
    case Kind::Plain8: {
        const PartRef& sr = t.part("s_row");
        const uint32_t N = static_cast<uint32_t>(t.shape[0]);
        for (uint32_t r = 0u; r < N; ++r) {
            require(valid_fp32_normal_scale(detail::load_u32_le(sr.ptr + static_cast<size_t>(r) * 4u)),
                    "FITQ 2.0 plain8 s_row not finite normal FP32");
        }
        if (t.rot_out > 1u) {
            require(valid_sign_tail(t.part("out_signs").ptr, N),
                    "FITQ 2.0 plain8 out_signs nonzero high bits");
        }
        break;
    }
    case Kind::Int8Row: {
        const PartRef& sc = t.part("scale");
        const uint32_t R = static_cast<uint32_t>(t.shape[0]);
        for (uint32_t r = 0u; r < R; ++r) {
            require(valid_fp16_finite_nonzero(detail::load_u16_le(sc.ptr + static_cast<size_t>(r) * 2u)),
                    "FITQ 2.0 int8row scale invalid FP16");
        }
        break;
    }
    case Kind::PackedRow: {
        const PartRef& sc = t.part("scale");
        const PartRef& st = t.part("streams");
        const uint32_t R = static_cast<uint32_t>(t.shape[0]);
        const uint32_t d = static_cast<uint32_t>(t.shape[1]);
        const uint32_t rw = packedrow_words(t.code, d);
        const uint32_t W = tile_words(t.code);
        const uint32_t full = d / 256u;
        const uint32_t rem = d % 256u;
        const auto* words = reinterpret_cast<const uint32_t*>(st.ptr);
        for (uint32_t r = 0u; r < R; ++r) {
            require(valid_fp16_finite_nonzero(detail::load_u16_le(sc.ptr + static_cast<size_t>(r) * 2u)),
                    "FITQ 2.0 packedrow scale invalid FP16");
            const uint32_t* row_w = words + static_cast<size_t>(r) * rw;
            for (uint32_t p = 0u; p < full; ++p) {
                require(check_pad_bits(t.code, row_w + static_cast<size_t>(p) * W, 256u) == 0,
                        "FITQ 2.0 packedrow piece nonzero pad bits");
            }
            if (rem) {
                require(check_pad_bits(t.code, row_w + static_cast<size_t>(full) * W, rem) == 0,
                        "FITQ 2.0 packedrow tail nonzero pad bits");
            }
        }
        break;
    }
    case Kind::Signs: {
        require(valid_sign_tail(t.part("bits").ptr, t.n),
                "FITQ 2.0 signs nonzero unused high bits");
        break;
    }
    case Kind::Exact: {
        if (t.dtype == "BOOL") {
            const PartRef& d = t.part("data");
            for (uint64_t i = 0; i < d.nbytes; ++i) {
                require(d.ptr[i] <= 1u, "FITQ 2.0 BOOL tensor byte not 0 or 1");
            }
        }
        break;
    }
    }
}

void Container::verify_all_tensors(size_t num_threads) const {
    std::vector<std::string_view> names_list;
    names_list.reserve(tensors.size());
    for (const auto& [k, _] : tensors) names_list.push_back(k);

    verify_tensors(names_list, num_threads);
}

void Container::discard_pages() const {
#ifdef __linux__
    // Drop this mapping's PTEs before advising the kernel about clean file pages.
    for (const auto& shard : shards_impl_->shards) {
        require(::madvise(const_cast<uint8_t*>(shard.map.data()), shard.bytes, MADV_DONTNEED) == 0,
                "FITQ 2.0 failed to discard shard mapping");
        shard.file.discard(0, shard.bytes);
    }
#endif
}

void Container::verify_tensors(std::span<const std::string_view> names_list, size_t num_threads) const {
    if (num_threads <= 1u || names_list.size() < 8u) {
        for (std::string_view n : names_list) verify_tensor(n);
        return;
    }
    const size_t n_workers = std::min(num_threads, names_list.size());
    std::atomic<size_t> cursor{0};
    std::atomic<bool> failed{false};
    std::exception_ptr first_err;
    std::vector<std::jthread> threads;
    threads.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        threads.emplace_back([&]() {
            try {
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t idx = cursor.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= names_list.size()) break;
                    verify_tensor(names_list[idx]);
                }
            } catch (...) {
                if (!failed.exchange(true)) first_err = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

void Container::verify_full(size_t num_threads) const {
    require(shards_impl_ && shards_impl_->shards.size() == shards.size(),
            "FITQ 2.0 uninitialized shards");
    auto verify_one_shard = [&](size_t si) {
        const ShardInfo& info = shards[si];
        const auto& sm = shards_impl_->shards[si];
        const uint8_t* base = sm.map.data();
        require(base && sm.bytes == info.bytes, "FITQ 2.0 shard mapping invalid");
        require(detail::sha256_hex({base, static_cast<size_t>(info.bytes)}) == info.sha256,
                "FITQ 2.0 shard SHA-256 mismatch");
        for (const auto& [tname, ent] : sm.entries) {
            if (!tname.starts_with("__fitq_")) continue;
            const uint8_t* p = base + info.data_offset + ent.begin;
            const uint64_t len = ent.end - ent.begin;
            for (uint64_t i = 0; i < len; ++i) {
                require(p[i] == 0u, "FITQ 2.0 pad tensor contains nonzero byte");
            }
        }
    };
    if (num_threads <= 1u || shards.size() <= 1u) {
        for (size_t si = 0; si < shards.size(); ++si) verify_one_shard(si);
    } else {
        const size_t n_workers = std::min(num_threads, shards.size());
        std::atomic<size_t> cursor{0};
        std::atomic<bool> failed{false};
        std::exception_ptr first_err;
        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        struct JoinGuard {
            std::vector<std::thread>& ts;
            std::atomic<bool>& stop;
            ~JoinGuard() {
                stop.store(true, std::memory_order_relaxed);
                for (auto& th : ts) {
                    if (th.joinable()) th.join();
                }
            }
        } guard{threads, failed};
        for (size_t w = 0; w < n_workers; ++w) {
            threads.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        const size_t si = cursor.fetch_add(1u, std::memory_order_relaxed);
                        if (si >= shards.size()) break;
                        verify_one_shard(si);
                    }
                } catch (...) {
                    if (!failed.exchange(true)) first_err = std::current_exception();
                }
            });
        }
        for (auto& th : threads) th.join();
        if (first_err) std::rethrow_exception(first_err);
    }
    verify_all_tensors(num_threads);
}

Container Container::open(const std::string& checkpoint_dir, ReadOptions opts) {
    Container out;
    out.dir_ = checkpoint_dir;
    out.shards_impl_ = std::make_shared<MappedShards>();
    out.shards_impl_->streamed = opts.verify == VerifyMode::Streamed;

    const std::string manifest_path = checkpoint_dir + "/fitq_manifest.json";
    const std::string manifest_bytes = read_file_bytes(manifest_path);

    detail::CanonicalJsonParser parser(manifest_bytes);
    const Json root = parser.parse_exact();
    check_exact_keys(root, {"format", "meta", "tensors", "tile_order", "version"});
    require(root.at("format").is_string() && root.at("format").str == "FITQ",
            "FITQ 2.0 manifest format must be FITQ");
    require(root.at("version").is_int() && root.at("version").as_u64() == 2ull,
            "FITQ 2.0 container version must be 2");
    require(root.at("tile_order").is_string() && root.at("tile_order").str == "input_major",
            "FITQ 2.0 tile_order must be input_major");

    const Json& meta = root.at("meta");
    require(meta.is_object(), "FITQ 2.0 meta must be object");
    require(meta.find("sizes") == nullptr && meta.find("stats") == nullptr,
            "FITQ 2.0 forbidden meta.sizes or meta.stats");

    detail::append_canonical_value(out.meta_json, meta);
    const Json& sig_j = meta.at("signature");
    require(sig_j.is_string() && is_lower_hex64(sig_j.str), "FITQ 2.0 invalid meta.signature");
    require(sig_j.raw.size() == 66u && sig_j.raw.front() == '"' && sig_j.raw.back() == '"',
            "FITQ 2.0 noncanonical signature encoding");
    const size_t sig_off = static_cast<size_t>(sig_j.raw.data() - manifest_bytes.data()) + 1u;
    std::string masked = manifest_bytes;
    std::memset(masked.data() + sig_off, '0', 64u);
    require(detail::sha256_hex(masked) == sig_j.str, "FITQ 2.0 meta.signature verification failed");
    out.signature = sig_j.str;

    if (const Json* snap = meta.find("snapshot")) {
        require(snap->is_string() && (snap->str == "2.0" || snap->str == "2.0-dev"),
                "FITQ 2.0 invalid meta.snapshot");
        out.snapshot = snap->str;
    }

    const Json& names_j = meta.at("names");
    check_exact_keys(names_j, {"embedding", "experts", "head", "layers"});
    auto req_nonempty_str = [](const Json& j, const char* msg) -> std::string {
        require(j.is_string() && !j.str.empty(), msg);
        return j.str;
    };
    out.names.embedding = req_nonempty_str(names_j.at("embedding"), "empty meta.names.embedding");
    out.names.experts   = req_nonempty_str(names_j.at("experts"),   "empty meta.names.experts");
    out.names.head      = req_nonempty_str(names_j.at("head"),      "empty meta.names.head");
    out.names.layers    = req_nonempty_str(names_j.at("layers"),    "empty meta.names.layers");

    const Json& partial_j = meta.at("partial");
    if (!partial_j.is_null()) {
        check_exact_keys(partial_j, {"layers"}, {"ends"});
        const Json& layers_j = partial_j.at("layers");
        require(layers_j.is_array() && !layers_j.items.empty(), "invalid meta.partial.layers");
        uint64_t prev = 0;
        for (size_t i = 0; i < layers_j.items.size(); ++i) {
            const uint64_t l = layers_j.items[i].as_u64();
            if (i > 0) require(l > prev, "meta.partial.layers must be strictly increasing");
            prev = l;
        }
        if (const Json* ends_j = partial_j.find("ends")) {
            require(ends_j->is_bool(), "meta.partial.ends must be bool");
        }
        out.is_partial = true;
        require(opts.allow_partial, "FITQ 2.0 refusing partial checkpoint");
    }

    if (const Json* trim_j = meta.find("trim"); trim_j && !trim_j->is_null()) {
        require(trim_j->is_object(), "meta.trim must be object or null");
        out.is_trimmed = true;
        require(opts.allow_trim || opts.allow_partial, "FITQ 2.0 refusing trimmed checkpoint");
    }

    if (const Json* req_feat = meta.find("required_features")) {
        require(req_feat->is_array(), "meta.required_features must be array");
        std::string prev;
        for (const Json& f : req_feat->items) {
            require(f.is_string() && !f.str.empty(), "invalid meta.required_features entry");
            if (!prev.empty()) require(prev < f.str, "meta.required_features must be sorted distinct");
            prev = f.str;
            throw std::runtime_error("FITQ 2.0 unsupported required_feature: " + f.str);
        }
    }

    if (const Json* a8_j = meta.find("a8_block_size")) {
        if (a8_j->is_null()) {
            out.a8_block_size = 0u;
        } else {
            const uint64_t b = a8_j->as_u64();
            require(b >= 16ull && b <= (1ull << 30) && is_pow2_u64(b),
                    "FITQ 2.0 invalid meta.a8_block_size");
            out.a8_block_size = static_cast<uint32_t>(b);
        }
    } else {
        out.a8_block_size = 128u;
    }

    const Json& wsha_j = meta.at("weights_sha256");
    require(wsha_j.is_string() && is_lower_hex64(wsha_j.str), "FITQ 2.0 invalid meta.weights_sha256");
    const std::string computed_wsha = compute_weights_sha256_v2(root);
    require(computed_wsha == wsha_j.str, "FITQ 2.0 meta.weights_sha256 mismatch");
    if (!opts.trusted_weights_sha256.empty()) {
        require(wsha_j.str == opts.trusted_weights_sha256,
                "FITQ 2.0 weights_sha256 does not match trusted digest");
    }
    out.weights_sha256 = wsha_j.str;

    if (const Json* sf_j = meta.find("source_files")) {
        require(sf_j->is_object(), "meta.source_files must be object");
        for (const auto& [fname, desc] : sf_j->object) {
            require(is_valid_source_file_name(fname), "FITQ 2.0 invalid source_files filename");
            check_exact_keys(desc, {"bytes", "sha256"});
            const uint64_t want_bytes = desc.at("bytes").as_u64();
            const Json& want_sha = desc.at("sha256");
            require(want_sha.is_string() && is_lower_hex64(want_sha.str), "invalid source_file sha256");
            if (opts.verify_source_files) {
                const std::string bytes = read_file_bytes(checkpoint_dir + "/" + fname);
                require(bytes.size() == want_bytes, "FITQ 2.0 source_file size mismatch");
                require(detail::sha256_hex(bytes) == want_sha.str, "FITQ 2.0 source_file SHA-256 mismatch");
            }
        }
    }

    const Json& shards_j = meta.at("shards");
    require(shards_j.is_array() && !shards_j.items.empty(), "FITQ 2.0 meta.shards must be non-empty array");
    out.shards.reserve(shards_j.items.size());
    for (size_t i = 0; i < shards_j.items.size(); ++i) out.shards_impl_->shards.emplace_back();

    for (size_t si = 0; si < shards_j.items.size(); ++si) {
        const Json& sj = shards_j.items[si];
        check_exact_keys(sj, {"bytes", "data_offset", "file", "sha256"}, {"group"});
        ShardInfo info;
        info.file = sj.at("file").str;
        require(sj.at("file").is_string() && is_plain_filename(info.file) && info.file.ends_with(".safetensors"),
                "FITQ 2.0 invalid shard filename");
        info.bytes = sj.at("bytes").as_u64();
        info.data_offset = sj.at("data_offset").as_u64();
        info.sha256 = sj.at("sha256").str;
        require(sj.at("sha256").is_string() && is_lower_hex64(info.sha256), "FITQ 2.0 invalid shard sha256");
        if (const Json* grp = sj.find("group")) {
            require(grp->is_string() && !grp->str.empty(), "invalid shard group");
            info.group = grp->str;
        }
        require(info.bytes > 0ull && (info.bytes % 16384ull) == 0ull,
                "FITQ 2.0 shard bytes must be positive 16 KiB multiple");
        require(info.data_offset >= 8ull && info.data_offset <= info.bytes && (info.data_offset % 256ull) == 0ull,
                "FITQ 2.0 shard data_offset must be 256-byte aligned");

        auto& sm = out.shards_impl_->shards[si];
        const std::string spath = checkpoint_dir + "/" + info.file;
        require(sm.file.open(spath, false), "FITQ 2.0 failed to open shard file");
        uint64_t actual_sz = 0;
        require(sm.file.size(actual_sz) && actual_sz == info.bytes, "FITQ 2.0 shard file size mismatch");
        require(sm.map.open(sm.file, static_cast<size_t>(info.bytes), false), "FITQ 2.0 failed to mmap shard");
        sm.bytes = info.bytes;
        sm.data_offset = info.data_offset;

        const uint8_t* base = sm.map.data();
        if (opts.verify == VerifyMode::Immediate) {
            require(detail::sha256_hex({base, static_cast<size_t>(info.bytes)}) == info.sha256,
                    "FITQ 2.0 shard SHA-256 mismatch");
        }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        require(hdr_len > 0ull && 8ull + hdr_len == info.data_offset,
                "FITQ 2.0 shard safetensors header length mismatches data_offset");

        const std::string_view hdr_sv(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hdr_len));
        detail::RelaxedJsonParser st_parser(hdr_sv);
        const Json hdr = st_parser.parse_header();
        require(hdr.is_object(), "FITQ 2.0 safetensors header must be object");

        const uint64_t data_bytes = info.bytes - info.data_offset;
        for (const auto& [tname, tdesc] : hdr.object) {
            if (tname == "__metadata__") continue;
            require(tdesc.is_object(), "safetensors tensor entry must be object");
            StEntry ent;
            const Json& dt_j = tdesc.at("dtype");
            require(dt_j.is_string(), "safetensors tensor dtype must be string");
            ent.dtype = dt_j.str;
            const Json& sh_j = tdesc.at("shape");
            require(sh_j.is_array(), "safetensors tensor shape must be array");
            for (const Json& dim : sh_j.items) ent.shape.push_back(dim.as_u64());
            const Json& off_j = tdesc.at("data_offsets");
            require(off_j.is_array() && off_j.items.size() == 2u, "safetensors data_offsets must have 2 entries");
            ent.begin = off_j.items[0].as_u64();
            ent.end = off_j.items[1].as_u64();
            require(ent.begin <= ent.end && ent.end <= data_bytes, "safetensors data_offsets out of bounds");

            if (tname.starts_with("__fitq_")) {
                require(ent.dtype == "U8", "FITQ 2.0 pad tensor must be U8");
                if (opts.verify == VerifyMode::Immediate) {
                    const uint8_t* p = base + info.data_offset + ent.begin;
                    const uint64_t len = ent.end - ent.begin;
                    for (uint64_t i = 0; i < len; ++i) {
                        require(p[i] == 0u, "FITQ 2.0 pad tensor contains nonzero byte");
                    }
                }
            } else if ((ent.end - ent.begin) >= 256ull) {
                require(((info.data_offset + ent.begin) % 256ull) == 0ull,
                        "FITQ 2.0 tensor >= 256 B violates 256-byte alignment");
            }
            sm.entries.emplace(tname, std::move(ent));
        }
        out.shards.push_back(std::move(info));
    }

    const Json& tsha_j = meta.at("tensor_sha256");
    const Json& tensors_j = root.at("tensors");
    require(tsha_j.object.size() == tensors_j.object.size(),
            "FITQ 2.0 meta.tensor_sha256 keys do not match tensors");

    auto bind_part = [&](uint32_t shard_idx, const std::string& st_name,
                         std::string_view want_dtype, const std::vector<uint64_t>& want_shape,
                         uint64_t want_bytes, bool require_256b) -> PartRef {
        const auto& sm = out.shards_impl_->shards[shard_idx];
        auto it = sm.entries.find(st_name);
        require(it != sm.entries.end(), "FITQ 2.0 tensor part missing in safetensors shard");
        const StEntry& ent = it->second;
        require(ent.dtype == want_dtype, "FITQ 2.0 tensor part dtype mismatch");
        require(ent.shape == want_shape, "FITQ 2.0 tensor part shape mismatch");
        const uint64_t nbytes = ent.end - ent.begin;
        require(nbytes == want_bytes, "FITQ 2.0 tensor part byte size mismatch");
        const uint64_t file_off = sm.data_offset + ent.begin;
        if (require_256b) {
            require((file_off % 256ull) == 0ull, "FITQ 2.0 quantized part violates 256-byte alignment");
        }
        PartRef pref;
        pref.shard = shard_idx;
        pref.st_name = st_name;
        pref.st_dtype = ent.dtype;
        pref.st_shape = ent.shape;
        pref.file_offset = file_off;
        pref.nbytes = nbytes;
        pref.ptr = sm.map.data() + file_off;
        return pref;
    };

    for (const auto& [tname, rec] : tensors_j.object) {
        require(rec.is_object(), "FITQ 2.0 tensor record must be object");
        const Json* sha_entry = tsha_j.find(tname);
        require(sha_entry && sha_entry->is_string() && is_lower_hex64(sha_entry->str),
                "FITQ 2.0 missing or invalid meta.tensor_sha256 entry");

        require(rec.find("L") == nullptr && rec.find("kS") == nullptr &&
                rec.find("V") == nullptr && rec.find("centre") == nullptr &&
                rec.find("s_row_dtype") == nullptr,
                "FITQ 2.0 forbidden legacy v1 fields in tensor record");

        Tensor t;
        t.name = tname;
        t.expected_sha256 = sha_entry->str;
        const Json& kind_j = rec.at("kind");
        require(kind_j.is_string(), "tensor kind must be string");
        const std::string& kind_s = kind_j.str;

        const int64_t layer_i64 = rec.at("layer").as_i64();
        require(layer_i64 >= INT32_MIN && layer_i64 <= INT32_MAX, "layer out of int32 range");
        t.layer = static_cast<int32_t>(layer_i64);

        const Json& role_j = rec.at("role");
        require(role_j.is_string() && !role_j.str.empty(), "tensor role must be non-empty string");
        t.role = role_j.str;

        const Json& sh_j = rec.at("shape");
        require(sh_j.is_array() && !sh_j.items.empty(), "tensor shape must be non-empty array");
        for (const Json& d : sh_j.items) {
            const uint64_t dv = d.as_u64();
            require(dv > 0ull, "tensor shape dimension must be positive");
            t.shape.push_back(dv);
        }

        const uint64_t shard_u64 = rec.at("shard").as_u64();
        require(shard_u64 < out.shards.size(), "tensor shard index out of range");
        t.shard = static_cast<uint32_t>(shard_u64);

        const Json& parts_j = rec.at("parts");
        require(parts_j.is_object() && !parts_j.object.empty(), "tensor parts must be non-empty object");

        if (kind_s == "packed") {
            t.kind = Kind::Packed;
            check_exact_keys(rec, {"code", "effort", "kind", "layer", "parts", "role",
                                   "rot_in", "rot_out", "shape", "shard", "sign_in",
                                   "tile_order", "unit"});
            require(t.shape.size() == 2u, "packed shape must be rank 2");
            const uint64_t N = t.shape[0], K = t.shape[1];
            require((N % 16ull) == 0ull && (K % 16ull) == 0ull, "packed shape must be multiples of 16");

            const Json& code_j = rec.at("code");
            require(code_j.is_string(), "packed code must be string");
            require(!is_legacy_v1_code(code_j.str), "FITQ 2.0 refuses legacy FITQ 1.0 trellis codes");
            t.code = parse_code(code_j.str);
            require(is_trellis_code(t.code), "FITQ 2.0 unknown packed code");

            require(rec.at("tile_order").is_string() && rec.at("tile_order").str == "input_major",
                    "packed tile_order must be input_major");
            require(rec.at("effort").is_string() && !rec.at("effort").str.empty(), "invalid packed effort");
            t.effort = rec.at("effort").str;
            t.unit = static_cast<float>(rec.at("unit").as_double());
            require(std::isfinite(t.unit) && t.unit > 0.0f, "invalid packed unit");

            const uint64_t rin = rec.at("rot_in").as_u64();
            const uint64_t rout = rec.at("rot_out").as_u64();
            require(is_pow2_u64(rin) && (K % rin) == 0ull, "invalid packed rot_in");
            require(is_pow2_u64(rout) && (N % rout) == 0ull, "invalid packed rot_out");
            t.rot_in = static_cast<uint32_t>(rin);
            t.rot_out = static_cast<uint32_t>(rout);

            const Json& si_j = rec.at("sign_in");
            if (t.rot_in > 1u) {
                require(si_j.is_string() && !si_j.str.empty(), "packed rot_in > 1 requires sign_in");
                t.sign_in = si_j.str;
            } else {
                require(si_j.is_null(), "packed rot_in == 1 requires null sign_in");
            }

            const uint64_t W = tile_words(t.code);
            if (t.rot_out > 1u) check_exact_keys(parts_j, {"out_signs", "s_row", "streams"});
            else                check_exact_keys(parts_j, {"s_row", "streams"});

            t.parts.emplace("streams", bind_part(t.shard, parts_j.at("streams").str, "U32",
                {K / 16ull, N / 16ull, W}, (K / 16ull) * (N / 16ull) * W * 4ull, true));
            t.parts.emplace("s_row", bind_part(t.shard, parts_j.at("s_row").str, "F32",
                {N}, N * 4ull, true));
            if (t.rot_out > 1u) {
                const uint64_t nw = (N + 31ull) / 32ull;
                t.parts.emplace("out_signs", bind_part(t.shard, parts_j.at("out_signs").str, "U32",
                    {nw}, nw * 4ull, false));
            }
        } else if (kind_s == "plain8") {
            t.kind = Kind::Plain8;
            t.code = Code::plain8;
            t.unit = 1.0f;
            check_exact_keys(rec, {"kind", "layer", "parts", "role", "rot_in", "rot_out",
                                   "shape", "shard", "sign_in"});
            require(t.shape.size() == 2u, "plain8 shape must be rank 2");
            const uint64_t N = t.shape[0], K = t.shape[1];
            require((N % 16ull) == 0ull && (K % 16ull) == 0ull, "plain8 shape must be multiples of 16");
            const uint64_t rin = rec.at("rot_in").as_u64();
            const uint64_t rout = rec.at("rot_out").as_u64();
            require(is_pow2_u64(rin) && (K % rin) == 0ull, "invalid plain8 rot_in");
            require(is_pow2_u64(rout) && (N % rout) == 0ull, "invalid plain8 rot_out");
            t.rot_in = static_cast<uint32_t>(rin);
            t.rot_out = static_cast<uint32_t>(rout);
            const Json& si_j = rec.at("sign_in");
            if (t.rot_in > 1u) {
                require(si_j.is_string() && !si_j.str.empty(), "plain8 rot_in > 1 requires sign_in");
                t.sign_in = si_j.str;
            } else {
                require(si_j.is_null(), "plain8 rot_in == 1 requires null sign_in");
            }
            if (t.rot_out > 1u) check_exact_keys(parts_j, {"out_signs", "s_row", "u8"});
            else                check_exact_keys(parts_j, {"s_row", "u8"});
            t.parts.emplace("u8", bind_part(t.shard, parts_j.at("u8").str, "U8",
                {N, K}, N * K, true));
            t.parts.emplace("s_row", bind_part(t.shard, parts_j.at("s_row").str, "F32",
                {N}, N * 4ull, true));
            if (t.rot_out > 1u) {
                const uint64_t nw = (N + 31ull) / 32ull;
                t.parts.emplace("out_signs", bind_part(t.shard, parts_j.at("out_signs").str, "U32",
                    {nw}, nw * 4ull, false));
            }
        } else if (kind_s == "int8row") {
            t.kind = Kind::Int8Row;
            check_exact_keys(rec, {"kind", "layer", "parts", "role", "shape", "shard"});
            require(t.shape.size() == 2u, "int8row shape must be rank 2");
            const uint64_t R = t.shape[0], d = t.shape[1];
            check_exact_keys(parts_j, {"scale", "u8"});
            t.parts.emplace("scale", bind_part(t.shard, parts_j.at("scale").str, "F16",
                {R}, R * 2ull, true));
            t.parts.emplace("u8", bind_part(t.shard, parts_j.at("u8").str, "U8",
                {R, d}, R * d, true));
        } else if (kind_s == "packedrow") {
            t.kind = Kind::PackedRow;
            check_exact_keys(rec, {"code", "effort", "kind", "layer", "parts", "role",
                                   "shape", "shard", "unit"});
            require(t.shape.size() == 2u, "packedrow shape must be rank 2");
            const uint64_t R = t.shape[0], d = t.shape[1];
            const Json& code_j = rec.at("code");
            require(code_j.is_string(), "packedrow code must be string");
            require(!is_legacy_v1_code(code_j.str), "FITQ 2.0 refuses legacy FITQ 1.0 trellis codes");
            t.code = parse_code(code_j.str);
            const uint32_t rw = packedrow_words(t.code, static_cast<uint32_t>(d));
            require(rw > 0u, "invalid packedrow code or row width");
            t.effort = rec.at("effort").str;
            t.unit = static_cast<float>(rec.at("unit").as_double());
            require(std::isfinite(t.unit) && t.unit > 0.0f, "invalid packedrow unit");
            check_exact_keys(parts_j, {"scale", "streams"});
            t.parts.emplace("scale", bind_part(t.shard, parts_j.at("scale").str, "F16",
                {R}, R * 2ull, true));
            t.parts.emplace("streams", bind_part(t.shard, parts_j.at("streams").str, "U32",
                {R, uint64_t(rw)}, R * uint64_t(rw) * 4ull, true));
        } else if (kind_s == "exact") {
            t.kind = Kind::Exact;
            check_exact_keys(rec, {"dtype", "kind", "layer", "parts", "role", "shape", "shard"});
            const Json& dt_j = rec.at("dtype");
            require(dt_j.is_string(), "exact dtype must be string");
            const uint64_t itemsize = exact_dtype_itemsize(dt_j.str);
            require(itemsize > 0ull, "FITQ 2.0 unsupported exact dtype");
            t.dtype = dt_j.str;
            uint64_t numel = 1ull;
            for (uint64_t d : t.shape) numel *= d;
            check_exact_keys(parts_j, {"data"});
            t.parts.emplace("data", bind_part(t.shard, parts_j.at("data").str, t.dtype,
                t.shape, numel * itemsize, false));
        } else if (kind_s == "signs") {
            t.kind = Kind::Signs;
            check_exact_keys(rec, {"block", "kind", "layer", "n", "parts", "role", "shape", "shard"});
            const uint64_t n = rec.at("n").as_u64();
            const uint64_t blk = rec.at("block").as_u64();
            require(t.shape.size() == 1u && t.shape[0] == n && n > 0ull, "invalid signs shape/n");
            require(is_pow2_u64(blk) && (n % blk) == 0ull, "invalid signs block");
            t.n = static_cast<uint32_t>(n);
            t.block = static_cast<uint32_t>(blk);
            const uint64_t nw = (n + 31ull) / 32ull;
            check_exact_keys(parts_j, {"bits"});
            t.parts.emplace("bits", bind_part(t.shard, parts_j.at("bits").str, "U32",
                {nw}, nw * 4ull, false));
        } else {
            throw std::runtime_error("FITQ 2.0 unsupported/retired tensor kind: " + kind_s);
        }

        out.tensors.emplace(tname, std::move(t));
    }

    for (const auto& [_, t] : out.tensors) {
        if (!t.sign_in.empty()) {
            const Tensor* sig = out.find_tensor(t.sign_in);
            require(sig && sig->kind == Kind::Signs, "FITQ 2.0 sign_in target missing or wrong kind");
            require(sig->n == static_cast<uint32_t>(t.shape[1]), "FITQ 2.0 sign_in length mismatch");
        }
    }

    if (opts.verify == VerifyMode::Immediate) {
        out.verify_all_tensors(opts.verify_threads);
    }

    return out;
}

void Container::decode_tensor_f32(std::string_view name, std::vector<float>& out_orig,
                                  std::vector<float>* out_rot) const {
    const Tensor& t = tensor(name);
    if (t.kind == Kind::Packed) {
        const uint32_t N = static_cast<uint32_t>(t.shape[0]);
        const uint32_t K = static_cast<uint32_t>(t.shape[1]);
        std::vector<uint8_t> q(static_cast<size_t>(N) * K);
        require(decode_packed_u8(t.code, reinterpret_cast<const uint32_t*>(t.part("streams").ptr), N, K, q.data()),
                "decode_packed_u8 failed");
        out_orig.resize(static_cast<size_t>(N) * K);
        if (out_rot) out_rot->resize(static_cast<size_t>(N) * K);
        const auto* sr = reinterpret_cast<const float*>(t.part("s_row").ptr);
        const uint32_t* sin = sign_words(t.sign_in);
        const uint32_t* sout = (t.rot_out > 1u)
            ? reinterpret_cast<const uint32_t*>(t.part("out_signs").ptr) : nullptr;
        dequant_and_unrotate_packed(t.code, q.data(), N, K, t.unit, sr,
                                    t.rot_in, sin, t.rot_out, sout,
                                    out_rot ? out_rot->data() : nullptr, out_orig.data());
    } else if (t.kind == Kind::Plain8) {
        const uint32_t N = static_cast<uint32_t>(t.shape[0]);
        const uint32_t K = static_cast<uint32_t>(t.shape[1]);
        out_orig.resize(static_cast<size_t>(N) * K);
        if (out_rot) out_rot->resize(static_cast<size_t>(N) * K);
        const auto* sr = reinterpret_cast<const float*>(t.part("s_row").ptr);
        const uint32_t* sin = sign_words(t.sign_in);
        const uint32_t* sout = (t.rot_out > 1u)
            ? reinterpret_cast<const uint32_t*>(t.part("out_signs").ptr) : nullptr;
        dequant_and_unrotate_plain8(t.part("u8").ptr, N, K, sr,
                                    t.rot_in, sin, t.rot_out, sout,
                                    out_rot ? out_rot->data() : nullptr, out_orig.data());
    } else if (t.kind == Kind::Int8Row) {
        const uint32_t R = static_cast<uint32_t>(t.shape[0]);
        const uint32_t d = static_cast<uint32_t>(t.shape[1]);
        out_orig.resize(static_cast<size_t>(R) * d);
        dequant_int8row(t.part("u8").ptr, reinterpret_cast<const uint16_t*>(t.part("scale").ptr),
                        R, d, out_orig.data());
        if (out_rot) *out_rot = out_orig;
    } else if (t.kind == Kind::PackedRow) {
        const uint32_t R = static_cast<uint32_t>(t.shape[0]);
        const uint32_t d = static_cast<uint32_t>(t.shape[1]);
        std::vector<uint8_t> q(static_cast<size_t>(R) * d);
        require(decode_packedrow_u8(t.code, reinterpret_cast<const uint32_t*>(t.part("streams").ptr), R, d, q.data()),
                "decode_packedrow_u8 failed");
        out_orig.resize(static_cast<size_t>(R) * d);
        dequant_packedrow(t.code, q.data(), t.unit,
                          reinterpret_cast<const uint16_t*>(t.part("scale").ptr),
                          R, d, out_orig.data());
        if (out_rot) *out_rot = out_orig;
    } else {
        throw std::runtime_error("decode_tensor_f32: unsupported kind for float decode");
    }
}

} // namespace hdlab::fitq20
