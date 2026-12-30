// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "quant/fitq20/fitq20_decode.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hdlab::fitq20 {

using Bytes = std::span<const uint8_t>;

enum class VerifyMode : uint8_t {
    Immediate, // Verify all shard SHA-256s, pad tensors, source files, and every tensor SHA-256 + payload on open().
    Streamed,  // Verify on demand, then release completed tensor mappings with discard_tensor().
    Lazy,      // Verify manifest signature, weights_sha256, schema, shard headers/alignments on open(); verify tensors on demand.
};

enum class Kind : uint8_t {
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Exact,
    Signs,
};

struct Names {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

struct ShardInfo {
    std::string file;
    uint64_t bytes{};
    uint64_t data_offset{};
    std::string sha256;
    std::string group;
};

struct PartRef {
    uint32_t shard{};
    std::string st_name;
    std::string st_dtype;
    std::vector<uint64_t> st_shape;
    uint64_t file_offset{};
    uint64_t nbytes{};
    const uint8_t* ptr{};

    Bytes bytes() const noexcept { return {ptr, static_cast<size_t>(nbytes)}; }
};

struct Tensor {
    std::string name;
    Kind kind{Kind::Exact};
    int32_t layer{};
    std::string role;
    std::vector<uint64_t> shape;
    uint32_t shard{};
    Code code{Code::invalid};
    std::string effort;
    std::string dtype; // Exact tensors only
    float unit{};
    uint32_t rot_in{1};
    uint32_t rot_out{1};
    uint32_t block{1}; // Signs only
    uint32_t n{};      // Signs only
    std::string sign_in;
    std::string expected_sha256;
    std::map<std::string, PartRef, std::less<>> parts;

    const PartRef* find_part(std::string_view logical_name) const noexcept {
        auto it = parts.find(logical_name);
        return it != parts.end() ? &it->second : nullptr;
    }
    const PartRef& part(std::string_view logical_name) const;
};

struct ReadOptions {
    std::string_view trusted_weights_sha256{};
    VerifyMode verify{VerifyMode::Immediate};
    bool allow_partial{false};
    bool allow_trim{false};
    bool verify_source_files{true};
    size_t verify_threads{8};
};

class Container {
    struct MappedShards;
    std::shared_ptr<MappedShards> shards_impl_;
    std::string dir_;

public:
    Container();
    ~Container();
    Container(const Container&) = delete;
    Container& operator=(const Container&) = delete;
    Container(Container&&) noexcept;
    Container& operator=(Container&&) noexcept;

    std::string snapshot;
    std::string weights_sha256;
    std::string signature;
    std::string meta_json;
    Names names;
    uint32_t a8_block_size{128}; // 0 means whole-token A8 (manifest null)
    bool is_partial{false};
    bool is_trimmed{false};
    std::vector<ShardInfo> shards;
    std::map<std::string, Tensor, std::less<>> tensors;

    static Container open(const std::string& checkpoint_dir, ReadOptions opts = {});

    void discard_tensor(const Tensor&) const;
    void verify_tensor(std::string_view name) const;
    void verify_tensors(std::span<const std::string_view> names, size_t num_threads) const;
    void discard_pages() const;
    void verify_all_tensors(size_t num_threads = 8) const;
    void verify_full(size_t num_threads = 8) const;

    const Tensor* find_tensor(std::string_view name) const noexcept {
        auto it = tensors.find(name);
        return it != tensors.end() ? &it->second : nullptr;
    }
    const Tensor& tensor(std::string_view name) const;
    const uint32_t* sign_words(std::string_view sign_name) const;
    const std::string& directory() const noexcept { return dir_; }

    void decode_tensor_f32(std::string_view name, std::vector<float>& out_orig,
                           std::vector<float>* out_rot = nullptr) const;
};

std::string compute_weights_sha256_v2_from_manifest(std::string_view canonical_manifest_json);

} // namespace hdlab::fitq20
