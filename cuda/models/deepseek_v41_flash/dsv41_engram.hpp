#pragma once
#include "table_store/tiered_table_store.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <array>
#include <string>
#include <vector>

namespace hdlab::dsv41 {
using HashRow = std::array<std::array<uint32_t, 24>, 2>;
class HashTables {
    std::array<uint64_t, 8> multipliers;
    std::array<uint64_t, 48> primes, offsets;
    std::vector<uint32_t> map;

  public:
    explicit HashTables(const std::string& directory);
    // tokens and optional mask include committed history. Only return suffix rows.
    std::vector<HashRow> suffix(std::span<const int> tokens, size_t committed,
                                std::span<const uint8_t> mask = {}) const;
};

struct Destination {
    int device;
    void* rows;
    cudaStream_t stream;
};
class EngramTables {
    std::unique_ptr<TieredTableStore> stores[2];
    uint32_t capacity;
    uint8_t* staging[2]{};
    cudaEvent_t done[2][3]{};
    int devices[3]{}, owner{};

  public:
    explicit EngramTables(const std::string& directory, uint32_t max_tokens,
                          TableMode mode = TableMode::Hybrid, uint64_t cache_per_table = 2ull << 30,
                          bool require_mlock = false);
    ~EngramTables();
    // Single producer. Consumers wait for their own rank and layer.
    void wait(bool second, int rank, cudaStream_t consumer) const;
    void broadcast(int layer, std::span<const HashRow>, uint64_t generation, std::span<const Destination, 3>);
    TableStats stats(bool second) const { return stores[second]->stats(); }
};
struct EngramWeights {
    const uint8_t *marlin, *scales;
    const __nv_bfloat16 *q, *k;
};
// Device scratch e[M,6144], kv[M,25600]. Residual h[M,4,5120] updated in place.
int engram(const uint8_t* rows, const uint8_t* mask, EngramWeights, __nv_bfloat16* h, __nv_bfloat16* e,
           __nv_bfloat16* kv, int m, cudaStream_t);
} // namespace hdlab::dsv41
