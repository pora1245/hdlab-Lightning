#pragma once
namespace hdlab::fitq20 { struct Fitq20Weight; }
#include "table_store/tiered_table_store.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include "table_store/lookup_pool.hpp"
#include <charconv>
#include <cstdlib>
#include <string>
#include <span>
#include <stdexcept>
#include <sys/resource.h>
#include <thread>
#include <vector>

namespace hdlab::dsv41 {
using HashRow = std::array<std::array<uint32_t, 24>, 2>;
class HashTables {
    std::array<uint64_t, 8> multipliers;
    std::array<uint64_t, 48> primes, offsets, magic;
    std::vector<uint32_t> map;

  public:
    explicit HashTables(const std::string& directory);
    // floor(2^64 / p) underestimates the quotient by at most one.
    static uint64_t fastmod(uint64_t x, uint64_t p, uint64_t reciprocal) noexcept {
        const auto q = uint64_t((__uint128_t(x) * reciprocal) >> 64);
        const auto r = x - q * p;
        return r >= p ? r - p : r;
    }
    void layer_suffix(LookupPool&, std::span<HashRow>, unsigned layer,
                      std::span<const int> history, std::span<const int> tokens) const;
    void append_suffix(std::vector<HashRow>& out, std::span<const int> history,
                       std::span<const int> tokens) const;
    // tokens and optional mask include committed history. Only return suffix rows.
    std::vector<HashRow> suffix(std::span<const int> tokens, size_t committed,
                                std::span<const uint8_t> mask = {}) const;
};

// Stable first-occurrence order permits expansion in the same pinned
// buffer in reverse. The source of position i is always at or before i.
class EngramUnique {
    std::vector<uint32_t> slots, reverse;
    std::vector<HashRow> packed;
    std::vector<uint32_t> order;
public:
    void reserve(size_t tokens) {
        size_t size = 1;
        while (size < tokens*48) size *= 2;
        slots.resize(size);
        reverse.resize(tokens*24);
        packed.resize(tokens);
        order.resize(tokens*24);
    }
    size_t compact(std::span<const HashRow> rows, unsigned layer, std::span<uint64_t> keys) {
        const size_t count = rows.size()*24;
        if (layer > 1 || count > reverse.size() || count > keys.size())
            throw std::invalid_argument("Engram compact capacity");
        size_t size = 1;
        while (size < count*2) size *= 2;
        std::fill_n(slots.begin(),size,UINT32_MAX);
        size_t n = 0, i = 0;
        for (const auto& row : rows) {
            for (uint32_t id : row[layer]) {
                size_t h = (uint64_t(id)*0x9e3779b97f4a7c15ull >> 32) & (size-1);
                while (slots[h] != UINT32_MAX && keys[slots[h]] != id) h = (h+1)&(size-1);
                if (slots[h] == UINT32_MAX) {
                    slots[h] = uint32_t(n);
                    keys[n] = id;
                    packed[n/24][layer][n%24] = id;
                    ++n;
                }
                reverse[i++] = slots[h];
            }
        }
        if (n%24)
            std::fill(packed[n/24][layer].begin()+n%24,packed[n/24][layer].end(),0);
        return n;
    }
    size_t compact(LookupPool& pool, std::span<const HashRow> rows, unsigned layer,
                   std::span<uint64_t> keys) {
        const size_t count = rows.size()*24;
        if (pool.lanes() == 1 || count < 4096) return compact(rows, layer, keys);
        if (layer > 1 || count > reverse.size() || count > keys.size())
            throw std::invalid_argument("Engram compact capacity");
        size_t size = 1;
        while (size < count*2) size *= 2;
        // Every hash head in the checkpoint owns a disjoint interval.
        // Assign whole columns to each worker. This avoids atomics and
        // keeps probes in a private table. Check the invariant for callers
        // that supply arbitrary rows instead of HashTables output.
        const unsigned lanes = pool.lanes();
        const size_t stride = size / lanes;
        std::array<uint32_t,16> low{}, high{};
        pool.ranges(24, [&](unsigned lane, size_t begin, size_t end) noexcept {
            auto* table = slots.data()+lane*stride;
            std::fill_n(table,stride,UINT32_MAX);
            auto* dst = order.data()+begin*rows.size();
            uint32_t mn=UINT32_MAX, mx=0;
            for (size_t r=0; r<rows.size(); ++r) {
                for (size_t c=begin; c<end; ++c) {
                    const uint32_t id = rows[r][layer][c];
                    mn = std::min(mn,id);
                    mx = std::max(mx,id);
                    size_t h = (uint64_t(id)*0x9e3779b97f4a7c15ull >> 32)*stride >> 32;
                    while (table[h]!=UINT32_MAX && rows[table[h]/24][layer][table[h]%24]!=id)
                        if (++h==stride) h=0;
                    if (table[h]==UINT32_MAX) table[h]=uint32_t(r*24+c);
                    *dst++ = table[h];
                }
            }
            low[lane]=mn;
            high[lane]=mx;
        },1);
        for (unsigned j=1; j<lanes; ++j)
            if (high[j-1]>=low[j]) return compact(rows,layer,keys);
        std::array<size_t,17> prefix{};
        pool.ranges(rows.size(), [&](unsigned lane, size_t lo, size_t hi) noexcept {
            size_t n = 0;
            for (unsigned part=0; part<lanes; ++part) {
                const size_t begin=24*part/lanes, end=24*(part+1)/lanes;
                auto* src=order.data()+begin*rows.size()+lo*(end-begin);
                for (size_t r=lo; r<hi; ++r)
                    for (size_t c=begin; c<end; ++c) {
                        const size_t i=r*24+c;
                        reverse[i]=*src++;
                        n+=reverse[i]==i;
                    }
            }
            prefix[lane+1] = n;
        },1);
        for (unsigned j=1; j<=pool.lanes(); ++j) prefix[j] += prefix[j-1];
        pool.ranges(rows.size(), [&](unsigned lane, size_t lo, size_t hi) noexcept {
            lo *= 24;
            hi *= 24;
            size_t n = prefix[lane];
            for (size_t i=lo; i<hi; ++i) if (reverse[i] == i) {
                order[i] = n;
                keys[n] = rows[i/24][layer][i%24];
                packed[n/24][layer][n%24] = keys[n];
                ++n;
            }
        },1);
        pool.ranges(count, [&](unsigned, size_t lo, size_t hi) noexcept {
            for (size_t i=lo; i<hi; ++i) reverse[i] = order[reverse[i]];
        });
        const size_t n = prefix[pool.lanes()];
        if (n%24)
            std::fill(packed[n/24][layer].begin()+n%24,packed[n/24][layer].end(),0);
        return n;
    }
    std::span<const HashRow> resident(size_t n) const {
        return std::span(packed).first((n+23)/24);
    }
    void expand_range(const uint8_t* src, uint8_t* dst, size_t begin, size_t end) const {
        for (size_t i=begin; i<end; ++i)
            std::memcpy(dst+i*264,src+size_t(reverse[i])*264,264);
    }
    void expand(uint8_t* dst, size_t count) const {
        for (size_t i = count; i-- > 0;)
            if (reverse[i] != i) std::memcpy(dst+i*264,dst+size_t(reverse[i])*264,264);
    }
};

inline unsigned engram_lookup_threads() {
    const auto* env = std::getenv("HDLAB_DSV41_ENGRAM_LOOKUP_THREADS");
    if (!env) return 8;
    unsigned n{};
    const auto* end = env + std::strlen(env);
    auto result = std::from_chars(env, end, n);
    if (result.ec != std::errc{} || result.ptr != end || !n || n > 16)
        throw std::invalid_argument("HDLAB_DSV41_ENGRAM_LOOKUP_THREADS must be 1..16");
    return n;
}

inline DispatchStatus pack_engram(const TableDescriptor&, std::span<const StorageView> parts,
                                  MatrixView out, Workspace scratch) {
    auto& pool = *static_cast<LookupPool*>(scratch.data);
    pool.ranges(out.rows, [&](unsigned, size_t first, size_t end) noexcept {
        for (size_t r = first; r < end; ++r) {
            auto* dst = static_cast<uint8_t*>(out.data) + 264 * r;
            std::memcpy(dst, static_cast<const uint8_t*>(parts[0].data) + r * parts[0].stride_bytes, 256);
            std::memcpy(dst + 256, static_cast<const uint8_t*>(parts[1].data) + r * parts[1].stride_bytes, 8);
        }
    });
    return DispatchStatus::Ok;
}

class ResidentGather {
    const uint8_t *weight, *scale;
    size_t count;
    LookupPool& pool;
    unsigned layer;
    std::atomic<uint64_t> faults{};
    void copy(std::span<const HashRow> rows, uint8_t* dst) noexcept {
        // Account for actual disk faults on each participating thread.
        rusage before{}, after{};
        const bool measured = getrusage(RUSAGE_THREAD, &before) == 0;
        for (const auto& row : rows) {
            for (size_t id : row[layer]) {
                std::memcpy(dst, weight + id * 256, 256);
                std::memcpy(dst + 256, scale + id * 8, 8);
                dst += 264;
            }
        }
        if (measured && !getrusage(RUSAGE_THREAD, &after) && after.ru_majflt > before.ru_majflt)
            faults.fetch_add(after.ru_majflt - before.ru_majflt, std::memory_order_relaxed);
    }

  public:
    uint64_t major_faults() const { return faults.load(std::memory_order_relaxed); }
    ResidentGather(const uint8_t* weights, const uint8_t* scales, size_t n, LookupPool& workers, unsigned index = 0)
        : weight(weights), scale(scales), count(n), pool(workers), layer(index) {}
    bool gather(std::span<const HashRow> rows, std::span<uint8_t> dst) {
        if (rows.empty() || rows.size() > dst.size() / (24 * 264)) return false;
        std::atomic<bool> valid{true};
        pool.ranges(rows.size(), [&](unsigned, size_t first, size_t end) noexcept {
            for (const auto& row : rows.subspan(first, end-first))
                for (auto id : row[layer])
                    if (id >= count) { valid.store(false, std::memory_order_relaxed); return; }
            copy(rows.subspan(first, end - first), dst.data() + first * 24 * 264);
        }, (LookupPool::threshold + 23) / 24);
        return valid.load(std::memory_order_relaxed);
    }
};

struct Destination {
    int device;
    void* rows;
    cudaStream_t stream;
    cudaStream_t gate_stream{}; // Optional lane stream for the release kernel after DMA.
};
inline constexpr int max_engram_ranks = 4;
inline constexpr unsigned engram_polls = 1u << 22;
using EngramDevices = std::array<int, max_engram_ranks>;

inline EngramDevices engram_devices(std::span<const int> ids) {
    if (ids.empty() || ids.size() > max_engram_ranks)
        throw std::invalid_argument("invalid Engram rank count");
    EngramDevices devices{};
    for (size_t r = 0; r < ids.size(); ++r) {
        if (ids[r] < 0) throw std::invalid_argument("negative Engram device");
        for (size_t j = 0; j < r; ++j)
            if (ids[j] == ids[r]) throw std::invalid_argument("duplicate Engram device");
        devices[r] = ids[r];
    }
    return devices;
}

// Zero means unpublished. Store generation + 1, so generation zero is usable.
// Each word has one ordered producer. Abort is sticky across layers and ranks.
struct EngramGateWords {
    alignas(8) uint64_t generation[2][max_engram_ranks]{};
    uint32_t abort{};
};
struct EngramGate {
    EngramGateWords* words{};
    int rank{};
    bool second{}; // false = L1, true = L14
    bool valid() const { return words && rank >= 0 && rank < max_engram_ranks; }
};
cudaError_t engram_gate_release(EngramGate, uint64_t generation, cudaStream_t);
cudaError_t engram_gate_acquire(EngramGate, uint64_t generation, cudaStream_t,
                                unsigned polls = engram_polls, uint32_t* local_abort = nullptr);

// CPU mirror. Like a device view, each operation targets one logical rank.
class EngramGateState {
    EngramDevices devices_;
    int tp_size_;
    EngramGateWords words_{};
    void check(int rank, uint64_t gen) const {
        if (rank < 0 || rank >= tp_size_ || gen == UINT64_MAX)
            throw std::invalid_argument("invalid Engram gate");
    }
    bool fail() {
        std::atomic_ref(words_.abort).store(1, std::memory_order_release);
        return false;
    }

  public:
    explicit EngramGateState(std::span<const int> ids)
        : devices_(engram_devices(ids)), tp_size_(int(ids.size())) {}
    int tp_size() const { return tp_size_; }
    int device(int rank) const { check(rank, 0); return devices_[rank]; }
    bool aborted() const {
        return std::atomic_ref(words_.abort).load(std::memory_order_acquire) != 0;
    }
    bool release(bool second, int rank, uint64_t gen) {
        check(rank, gen);
        if (aborted()) return false;
        std::atomic_ref word(words_.generation[second][rank]);
        if (word.load(std::memory_order_relaxed) >= gen + 1) return fail();
        word.store(gen + 1, std::memory_order_release);
        return true;
    }
    bool acquire(bool second, int rank, uint64_t gen, unsigned polls = engram_polls) {
        check(rank, gen);
        std::atomic_ref word(words_.generation[second][rank]);
        while (polls--) {
            if (aborted()) return false;
            auto seen = word.load(std::memory_order_acquire);
            if (seen == gen + 1) return true;
            if (seen > gen + 1) break; // Buffer already replaced.
        }
        return fail();
    }
};

class EngramTables {
    LookupPool pool{engram_lookup_threads()};
    std::unique_ptr<TieredTableStore> stores[2];
    struct Resident;
    std::shared_ptr<Resident> resident_table[2];
    std::unique_ptr<ResidentGather> gather[2];
    std::vector<uint64_t> ids;
    EngramUnique unique;
    std::vector<uint8_t> compact_rows;
    uint32_t capacity;
    uint8_t* staging[2]{};
    std::vector<HashRow> staged_keys[2];
    void gather_rows(int, std::span<const HashRow>, uint64_t);
    EngramDevices device_ids_;
    int tp_size_;
    EngramGateWords* host_words_{};
    EngramGateWords* mapped_[max_engram_ranks]{};
    uint64_t submitted_[2]{};
    cudaEvent_t done[2][max_engram_ranks]{};
    bool recorded[2][max_engram_ranks]{};
    void release() noexcept;

  public:
    LookupPool& lookup_pool() { return pool; } // one producer per execution
    EngramTables(const std::string& directory, uint32_t max_tokens, std::span<const int> device_ids,
                 TableMode mode = TableMode::Hybrid, uint64_t cache_per_table = 2ull << 30,
                 bool require_mlock = false, const EngramTables* primary = nullptr);
    // Drain consumer streams before destruction or reusing destination buffers.
    ~EngramTables();
    int tp_size() const { return tp_size_; }
    EngramGate gate(bool second, int rank) const;
    bool aborted() const;
    void abort() { std::atomic_ref(host_words_->abort).store(1, std::memory_order_release); }
    // Single producer. Generations must strictly increase per layer.
    // Consumers may pre-submit a gate acquire with a known generation or
    // use wait() after broadcast returns for the legacy engram() path.
    void wait(bool second, int rank, cudaStream_t consumer) const;
    void stage_next(int, std::span<const HashRow>, uint64_t);
    void broadcast(int layer, std::span<const HashRow>, uint64_t generation, std::span<const Destination>);
    TableStats stats(bool second) const;
};
struct EngramWeights {
    const uint8_t *marlin, *scales;
    const __nv_bfloat16 *q, *k;
    const fitq20::Fitq20Weight *fq{};
    void *scratch{};
    size_t bytes{};
    void* lt{};
    uint32_t *local_abort{}; // private per rank and layer, ordered by engram_ready
};
// Issue on a prefetch stream, even before broadcast. Order the consumer after
// this stream (e.g. with a CUDA event). Discard the step if aborted() is set.
int engram_prefetch_wkv(EngramGate, uint64_t generation, const uint8_t* rows, EngramWeights,
                        __nv_bfloat16* e, __nv_bfloat16* kv, int m, cudaStream_t,
                        unsigned polls = engram_polls, const uint64_t* step = nullptr);
int engram_apply_prefetched(const uint8_t* mask, EngramWeights, __nv_bfloat16* h,
                            const __nv_bfloat16* kv, int m, cudaStream_t, EngramGate = {});
// Device scratch e[M,6144], kv[M,25600]. Residual h[M,4,5120] updated in place.
int engram(const uint8_t* rows, const uint8_t* mask, EngramWeights, __nv_bfloat16* h, __nv_bfloat16* e,
           __nv_bfloat16* kv, int m, cudaStream_t);
} // namespace hdlab::dsv41
