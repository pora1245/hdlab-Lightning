#pragma once

#include "quant/fitq10/fitq10_decode.hpp"
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hdlab::fitq10 {
using Bytes = std::span<const uint8_t>;

// Exact IEEE-754 finiteness check matching quant::finite(quant::read_float(...)).
bool valid_finite_exact(Bytes data, Dtype dtype);

// Layout/geometry check matching valid_view(), while allowing deferred nullptr
// backing pointers produced by VerifyMode::Streamed (non-null views still check
// pointer alignment and address bounds).
bool valid_streamed_view(const WeightView& w);

enum class VerifyMode : uint8_t {
    Immediate, // Default: verifies 100% of payload & gaps synchronously in open()/parse().
    Streamed,  // Validates header, signature, weights_sha256, schema & eager metadata in open();
               // defers bulk tensor payload read/SHA-256/gap/scale verification to single-pass streaming.
};

struct Part {
    uint64_t offset{}; // Absolute file offset for direct staging.
    Bytes bytes;
    uint64_t size{};   // Byte length (populated in both Immediate and Streamed modes).
    uint64_t byte_size() const noexcept { return bytes.empty() ? size : bytes.size(); }
};

struct Tensor {
    std::string role, dtype, sign_in;
    int32_t layer{};
    QuantFormatId format{};
    Code code{Code::invalid};
    float unit{};
    uint32_t input_rotation{1}, output_rotation{1}, block{1};
    std::vector<uint64_t> shape;
    std::map<std::string, Part, std::less<>> parts;
    // Exact dtypes outside Dtype and higher-rank tensors retain raw parts.
    std::optional<WeightView> weight;
    std::vector<uint8_t> custom_scales;
};

struct ReadOptions {
    std::string_view trusted_weights_sha256{};
    // Every record is required unless explicitly listed. An unknown extension
    // is skippable only after its part layout and hashes have been checked.
    std::span<const std::string_view> optional{};
    VerifyMode verify{VerifyMode::Immediate};
    // Explicit opt-in for files without an independent pin. integrity() still
    // checks the signed header and recomputed directory hash against meta.
    bool allow_unpinned{false};
};

inline constexpr size_t min_strip_bytes = 16u << 20, max_strip_bytes = 32u << 20;
struct RepackOptions {
    Mode mode{Mode::Strict};
    uint32_t min_rows{1}; // smallest population the plan will execute
    size_t init_peak_bytes{min_strip_bytes};
};
// Consume/copy the strip synchronously. The offset is relative to this
// matrix's 16-byte aligned allocation in W. A failed copy aborts init.
using StripWriter = std::function<bool(uint64_t, Bytes)>;

class Container {
    struct StreamState;
    std::shared_ptr<const uint8_t> mapping;
    std::shared_ptr<StreamState> stream_;
    bool verified{};
    bool header_valid_{};
public:
    Container();
    ~Container();
    Container(const Container&) = delete;
    Container& operator=(const Container&) = delete;
    Container(Container&&) noexcept;
    Container& operator=(Container&&) noexcept;
    std::string weights_sha256, layers_prefix, experts_module;
    std::string_view meta;
    std::map<std::string, Tensor, std::less<>> tensors;

    enum class StreamAction : uint8_t {
        VerifyOnly,     // Read & verify gaps + FIPS 180-4 SHA-256 + scales/pads; discard bytes.
        VerifyExternal, // Verified externally via verify_streamed_tensor() (e.g. RamShard).
        RepackSm80,     // Single-pass verify + SM80 repack + verify_chunk + row_sums.
        StreamRaw,      // Single-pass verify (+ optional exact finite check) + stream canonical parts.
    };
    struct StreamPlan {
        StreamAction action{StreamAction::VerifyOnly};
        bool check_exact_finite{};
        RepackOptions repack_options{};
        void* user{};
    };
    struct StreamSession;
    struct StreamScratch {
        void* io_buf{};
        size_t io_cap{};
        std::vector<uint8_t> strip;
        StreamScratch() = default;
        StreamScratch(const StreamScratch&) = delete;
        StreamScratch& operator=(const StreamScratch&) = delete;
        ~StreamScratch();
        uint8_t* ensure_io(size_t bytes);
    };

    // parse borrows bytes for the lifetime of all views. open owns an mmap (Immediate)
    // or a lightweight O_DIRECT/pread file handle (Streamed).
    static Container parse(Bytes bytes, ReadOptions options = {});
    static Container open(const std::string& path, ReadOptions options);
    const Tensor& expert(uint32_t layer, uint32_t id, std::string_view projection) const;

    struct RawTensorMeta {
        uint32_t entry_idx{};
        std::string_view name;
        const Tensor* tensor{};
        SignDigest expected_digest{};
        bool expected_hex_valid{};
        uint64_t first_off{};
        uint64_t end_off{};
        uint8_t num_parts{};
        uint8_t num_gaps{};
        uint64_t part_file_off[3]{};
        uint64_t part_size[3]{};
        uint64_t gap_file_off[3]{};
        uint32_t gap_size[3]{};
        uint8_t data_part_idx{0xFF};
        uint8_t scale_part_idx{0xFF};
        uint8_t out_sign_part_idx{0xFF};
        bool gpu_eligible{};
    };

    bool is_streamed() const noexcept { return bool(stream_); }
    uint64_t streamed_file_size() const noexcept;
    bool region_warm(uint64_t offset, uint64_t bytes) const;
    std::vector<RawTensorMeta> unverified_raw_entries() const;
    // Direct O_DIRECT (cold) / buffered pread (warm) into a 4096-aligned buffer (e.g. pinned slab).
    // Returns byte offset within dst_aligned where req_off starts.
    size_t pread_raw_into(void* dst_aligned, size_t dst_cap, uint64_t req_off, uint64_t req_len,
                          bool warm) const;
    void mark_streamed_entry_verified(uint32_t entry_idx) const;

    // Verify a streamed tensor whose canonical part bytes are already mapped in memory
    // (e.g. RamShard MAP_SHARED). Checks all preceding alignment gaps == 0, exact FIPS 180-4
    // SHA-256 across all canonical parts, and format payload constraints. Thread-safe across tensors.
    void verify_streamed_tensor(std::string_view name,
                                std::span<const std::pair<std::string_view, Bytes>> mapped_parts) const;

    // Build contiguous ~16 MiB I/O batches over all not-yet-verified tensors in file order.
    using StreamPlanner = std::function<StreamPlan(std::string_view, const Tensor&)>;
    std::shared_ptr<StreamSession> prepare_stream(const StreamPlanner& planner,
                                                  size_t max_direct_io = 8) const;

    // Worker loop: pulls batches from session until exhausted or abort_flag is set.
    using StreamWriteFn = std::function<bool(void*, uint64_t, Bytes)>;
    using StreamSm80Fn = std::function<void(void*, const Sm80Weight&)>;
    void run_stream_worker(StreamSession& session, StreamScratch& scratch,
                           const StreamWriteFn& write_fn,
                           const StreamSm80Fn& on_sm80_fn,
                           const std::atomic<bool>* abort_flag = nullptr) const;

    // Verify any remaining unverified tensors/gaps and assert 100% of tensors & gaps passed
    // exact FIPS 180-4 SHA-256 verification before marking container verified.
    void finalize_stream(size_t max_workers = 16);

    // Plan before allocating W. Reuse one init strip across all matrices.
    Sm80Weight sm80_plan(std::string_view name, RepackOptions options = {}) const;
    Sm80Weight repack_sm80(std::string_view name, std::span<uint8_t> strip,
                           const StripWriter& write, RepackOptions options = {}) const;
    // Bind a host allocation in host builds or device W in CUDA builds.
    Sm80Weight stage_sm80(std::string_view name, std::span<uint8_t> strip,
                          Workspace weights, RepackOptions options = {}) const;
};

} // namespace hdlab::fitq10
