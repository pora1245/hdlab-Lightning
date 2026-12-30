#pragma once
#include "dsv41_page_table.hpp"
#include <array>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <tuple>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hdlab::dsv41 {

struct KvVariant {
    uint64_t namespace_epoch, cache_salt;
    std::array<uint8_t, 32> doc_digest;
    uint64_t bundle_id{}, bundle_generation{};
    int rank{}, tokens{};
    bool operator==(const KvVariant&) const = default;
};

struct RamKvStats {
    uint64_t d2h_bytes{}, h2d_bytes{}, hot_hits{}, hot_evictions{}, cold_evictions{};
    uint64_t punched_bytes{}, root_evictions{};
};

struct KvInterval { int begin, end; }; // half-open
class FlatPseudoIndex;

// Single-owner, immutable document. RAM holds the backing pages. HBM is a
// read-through cache. Both reserve [0, root_pages) against replacement.
// Run on the transfer worker. The caller owns the HBM and staging leases
// and must retire readers before reusing hot slots. Only staging may be pinned.
// Store/restore-only users pass an empty hot span and zero root pages.
class RamKvWarehouse {
public:
    static constexpr size_t max_staging_bytes = 64ull << 20;
    enum class Direction { D2H, H2D };
    // Copy queues one page into a distinct bounce slot. Without Sync it
    // must complete synchronously. The memfd never crosses this boundary.
    using Sync = bool (*)(void*);
    using Copy = bool (*)(void* context, Direction, void* dst, const void* src, size_t bytes);
    RamKvWarehouse(KvVariant variant, size_t budget_bytes, size_t page_bytes, int root_pages,
                   std::span<uint8_t> hot, std::span<uint8_t> staging, Copy copy, void* context = nullptr,
                   Sync sync = nullptr);
    ~RamKvWarehouse();
    RamKvWarehouse(const RamKvWarehouse&) = delete;
    RamKvWarehouse& operator=(const RamKvWarehouse&) = delete;

    bool park(const KvVariant&, std::span<void* const> sources);
    bool mount(const KvVariant&, std::span<const int> logical, std::span<void* const> destinations);
    std::vector<KvInterval> retrieve_halo_window(const KvVariant&, std::span<const float> query,
                                               int k, int budget = 262144);
    bool index_ready() const { return bool(index_); }
    int backing_fd() const { return fd_; }
    bool is_ram_backed() const;
    bool matches(const KvVariant& v) const { return v == variant_; }
    bool store(const KvVariant&, int page, const void* device_src);
    bool restore(const KvVariant&, int page, void* device_dst);
    int mount(const KvVariant&, int page); // hot frame, -1 on miss or transfer failure
    bool evict(const KvVariant&, int page);
    const RamKvStats& stats() const { return stats_; }
    size_t allocated_bytes() const; // actual memfd blocks, excluding holes

private:
    friend class RamKvCatalog;
    struct Location { int cold = -1, hot = -1; };
    bool valid(const KvVariant& key, int page) const;
    uint8_t* bounce();
    int next_victim(int& cursor, int capacity) const;
    void drop_hot(int page);

    KvVariant variant_;
    size_t bytes_, stride_, extent_, ring_offset_{};
    int roots_, cold_cursor_, hot_cursor_, fd_ = -1;
    uint8_t* pool_{};
    std::span<uint8_t> hot_, ring_;
    Copy copy_;
    void* context_;
    Sync sync_;
    std::unique_ptr<FlatPseudoIndex> index_;
    void build_index();
    bool drain() { return !sync_ || sync_(context_); }
    std::vector<Location> locations_;
    std::vector<int> cold_ids_, hot_ids_, free_cold_, free_hot_;
    RamKvStats stats_;
};

struct KvHit {
    int token;
    double score;
};
// One catalog per rank. Reusing an SHM range explicitly retires its old
// identity, including a protected root. Only unprotected bundles enter the LRU.
class RamKvCatalog {
    using Id = std::tuple<uint64_t, uint64_t, int>;
    struct Entry {
        uint64_t start, end;
        size_t charge;
        std::unique_ptr<RamKvWarehouse> pages;
        bool protected_root;
        std::list<Id>::iterator position;
        bool overlaps(uint64_t base, size_t size) const {
            return base < end && start < base + size;
        }
    };
    std::list<Id> lru_;
    std::map<Id, Entry> entries_;
    size_t budget_, used_{}, protected_bytes_{};
    unsigned root_pages_;
    RamKvStats stats_;
public:
    explicit RamKvCatalog(size_t budget, unsigned root_pages = 64) : budget_(budget), root_pages_(root_pages) {}
    static size_t bundle_bytes(size_t page_count);
    bool can_fit_or_evict(size_t needed_bytes) const { return needed_bytes <= budget_ - protected_bytes_; }
    bool can_park(const KvVariant&, uint64_t start, size_t extent) const;
    bool park(const KvVariant&, uint64_t start, size_t extent,
              std::span<void* const> sources, std::span<uint8_t> staging,
              RamKvWarehouse::Copy copy, void* context, RamKvWarehouse::Sync sync,
              bool protect_root = false);
    const RamKvStats& stats() const { return stats_; }
    RamKvWarehouse* find(const KvVariant&);
    // A logical archive can span multiple native-context bundles. Only
    // the last may have a partial page. Halo-32 crosses bundle boundaries.
    std::vector<KvInterval> retrieve_halo_window(std::span<const KvVariant> parts,
                                               std::span<const float> query, int k, int budget);
};

// One flat directory entry per block. The four INT8 representatives rank
// blocks only. Pruning uses the original keys' signed coordinate bounds.
// The row-major exact key view must remain immutable and live through queries.
class FlatPseudoIndex {
public:
    static constexpr int m = 4;
    static constexpr int max_window = 262144;
    FlatPseudoIndex(std::span<const float> keys, int dimensions, int block_tokens = tokens_per_page);
    using ReadBlock = std::function<bool(int block, float* out)>;
    FlatPseudoIndex(int tokens, int dimensions, ReadBlock);
    // Single-owner scratch. Return hits in descending score, then ascending token order.
    size_t top_k(std::span<const float> query, std::span<KvHit> output);
    size_t pruned_blocks() const { return pruned_; }
    // Keep complete halos in score order, then emit chronological disjoint intervals.
    std::span<const KvInterval> halo32(std::span<const KvHit> hits, int budget = max_window);

private:
    struct Candidate { double score; int block; };
    std::span<const float> keys_;
    ReadBlock read_;
    std::vector<float> block_;
    std::vector<uint8_t> present_;
    void build();
    const float* read_block(int block);
    int dims_, block_tokens_, tokens_;
    size_t pruned_{};
    std::vector<int8_t> pseudo_, query_;
    std::vector<double> scales_;
    std::vector<float> k_min_, k_max_;
    std::vector<Candidate> order_;
    std::vector<uint8_t> selected_;
    std::vector<KvInterval> intervals_;
};

} // namespace hdlab::dsv41
