#pragma once
namespace hdlab::fitq20 { struct Fitq20Weight; }
#include "dsv41_page_table.hpp"
#include "dsv41_routing_policy.hpp"
#include "dsv41_sharded_sample.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <atomic>
#include <cstdlib>
#include <cstring>
namespace hdlab_mqa_tc_prefill {
int sm80_dsv41_paged_mqa_logits_tc_h32_d128(const void*, const uint8_t*, const float*, const int*,
    const int*, const int*, float*, int, int, int, int, cudaStream_t);
}


extern "C" int sm80_router_topk_panel(const void* x, const void* w, const void* bias,
    float* scores, int* ids, void* ws, size_t bytes, int rows, int cols, int experts,
    int topk, float scale, void* stream);

// Same inputs and workspace as sm80_fused_gate_topk_align. Policy pointers
// are device-resident. Supply all three alignment outputs or none (top-k only).
extern "C" int sm80_fused_gate_topk_align_policy(
    const void* x_bf16,
    const void* w_gate_bf16,
    const void* e_score_bias_fp32,
    const void* expert_map_i32,
    const void* bias_vl_fp32,
    const void* input_ids_i64,
    void* topk_weights_fp32,
    void* topk_ids_i32,
    void* sorted_token_ids_i32,
    void* expert_ids_i32,
    void* num_tokens_post_padded_i32,
    void* workspace_ptr,
    int M, int K, int num_experts, int num_local_experts, int topk, int block_size,
    int max_num_tokens_padded, int max_num_m_blocks,
    float routed_scaling_factor, int ignore_invalid_experts, int64_t image_sentinel_lo,
    hdlab::dsv41::RoutingPolicy policy, void* stream_ptr);

// Explicit FP4 page size in rows. The original C entry point uses 64.
int dsv41_mla64_decode_fast(const uint16_t* q, const uint8_t* main_cache, const int* main_ids,
                            const int* main_indptr, const uint8_t* extra_cache, const int* extra_ids,
                            const int* extra_indptr, const float* sink, uint16_t* out, int m,
                            int main_rows, int extra_rows, bool has_extra, const int* positions,
                            const float* cos_sin, void* workspace, int64_t bytes, cudaStream_t stream,
                            int extra_block_size, int heads = 64, int stride = 64 * 512);
int dsv41_mla_heads(const uint16_t*, const void*, const int*, const int*, const float*, uint16_t*,
                    int m, int rows, int heads, int stride, cudaStream_t,
                    const int* pos = nullptr, const float* table = nullptr);

namespace hdlab::dsv41 {
inline bool initialize_pages(MasterPageTable& table, int* data) {
    return table.initialize_device(data, [](int* dst, int value, size_t bytes) {
        return cudaMemset(dst, value, bytes) == cudaSuccess;
    });
}

inline bool upload_pages(MasterPageTable& table, int slot, cudaStream_t stream) {
    return table.upload(slot, [stream](int* dst, const int* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    });
}

inline bool fast_projection() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_DSV41_FAST_PROJ");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// Physical resources for local launch decisions, independent of rank planning.
inline int device_sms(int dev) {
    static std::atomic<int> counts[64]{};
    if (dev < 0) return 0;
    int sm = dev < 64 ? counts[dev].load(std::memory_order_relaxed) : 0;
    if (!sm) {
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        if (dev < 64) counts[dev].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

using BFloat = __nv_bfloat16;
constexpr int max_position = 1048576;
static_assert(max_position == max_logical_pages * tokens_per_page);
void activation(const BFloat*, BFloat*, int, cudaStream_t);
void activation(BFloat*,int,cudaStream_t);
int live_rope(float*, float*, float*, const int*, int*, int64_t*, int, cudaStream_t);
int rope_tables(float* base, float* compressed, int positions, cudaStream_t);
int rotate(BFloat* x, int rows, int heads, int dim, const int* positions, const float* table, bool inverse,
           cudaStream_t);

struct Pages {
    uint8_t* data;
    const int* table; // device logical page -> physical page
    int size, count;  // rows per page, physical pages
};
void gather_top_rows(Pages, const int*, int width, int win, int count, BFloat*, int*, cudaStream_t);
struct CompressionWeights {
    const BFloat *kv, *gate, *norm, *wk, *k_norm;
};
struct CompressionScratch {
    float *kv, *score;                // [M,512] each, retained through verification
    BFloat *latent, *key;             // [groups,512], [groups,128]
    int *visible, *positions, *slots; // [M] each
};
struct Compressor {
    int ratio, len{};
    float *carry_kv, *carry_score; // device [512] each
    bool has_carry() const { return ratio == 2 && (len & 1); }
    int pending{};
    // Provisional outputs remain in scratch until the accepted prefix is known.
    int prepare(const BFloat* x, int rows, CompressionWeights, CompressionScratch, const float* table1,
                cudaStream_t, bool compact = false);
    // Private views must map the writable tail to unpublished pages. If the
    // first page is partial, retain its committed prefix in the private copy.
    int preview(CompressionScratch, Pages private_kv, Pages private_index, const float* table1,
                cudaStream_t, bool compact = false) const;
    int commit_or_rollback(int new_len, CompressionScratch, Pages kv, Pages index, const float* table1,
                           cudaStream_t, bool compact = false);
};
struct QueryWeights {
    const uint8_t *marlin, *scales;
    const BFloat* weights_proj;
    const fitq20::Fitq20Weight *fq{};
    void *scratch{};
    size_t bytes{};
};
// qr[M,1280] is disposable and activation-quantized in place.
int index_queries(const BFloat* x, BFloat* qr, QueryWeights, const int* positions, const float* table1,
                  BFloat* q, float* weights, int rows, cudaStream_t);
constexpr size_t logits_cap = 128ull << 20;
constexpr size_t index_row_bytes(int width, int blocks) {
    return sizeof(float) * (width + blocks) + 2 * sizeof(int);
}
// Even at maximum width with layer-20 scores, the existing forward arena
// leaves room for 8 rows x 16 splits x 512 (score, index) pairs.
static_assert(8 * index_row_bytes(max_position, (max_position + 7) / 8) +
              8 * 16 * 512 * (sizeof(float) + sizeof(int32_t)) <= logits_cap);
constexpr int index_rows_per_chunk(int width) {
    // Include the layer-20 block scores and two row counters even for short rows.
    return std::max(1, int(logits_cap / index_row_bytes(width, (width + 7) / 8)));
}
constexpr int candidate_blocks = 2048; // layer-20 index top-k, independent of KV page count
constexpr int candidate_keys = 8 * candidate_blocks;
constexpr int candidate_queries = 16;
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int candidate_query(int tile,int warp,int pass) {
    return tile*candidate_queries+warp+pass*(candidate_queries/2);
}
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int candidate_fragment(int lane,int h,int d,int reg) {
    // One word packs two BF16 depths. Match ldmatrix.x4 A ownership.
    return (16*h+lane/4+8*(reg%2))*64+8*d+lane%4+4*(reg/2);
}
struct IndexRange { int first, count; };
constexpr IndexRange index_range(int rows, int rank, int peers) {
    const int chunk = (rows + peers - 1) / peers;
    const int first = std::min(rows, rank * chunk);
    return {first, std::min(rows-first, chunk)};
}
struct IndexPacket {
    int groups, rows_per_group;
    constexpr int count() const { return groups*rows_per_group; }
    constexpr int live(IndexRange part, int base) const {
        return std::clamp(part.count-base, 0, count());
    }
};
constexpr IndexPacket index_packet(int remaining, int capacity, int rows_per_slot) {
    const int group = std::min(rows_per_slot, remaining);
    return {std::min(capacity, remaining/group),group};
}
#ifdef __CUDACC__
__host__ __device__
#endif
inline int candidate_key(const int* blocks, int visible, int col) {
    if (visible <= candidate_keys) return col < visible ? col : -1;
    const int block = blocks[col/8];
    if (block < 0 || block > (visible-1)/8) return -1;
    const int key = block*8 + col%8;
    return key < visible ? key : -1;
}
struct DcpCandidate;
struct Selection {
    int* top;               // [M,512], ascending, -1 padded
    int* candidates;        // optional layer 20 output [M,2048]
    const int* restrict_to; // optional later layer input [M,2048]
    int offset;             // compressed row base in dense MLA or in the batched page pool
    DcpCandidate *local{};
    int degree{1}, owner{};
};
// Scratch includes block scores and row bounds. Smaller buffers force more chunks.
int index_select(const BFloat* q, const float* weights, Pages index, const int* visible, int rows, int width,
                 Selection, void* scratch, size_t bytes, cudaStream_t);

int batched_prepare_window(const uint8_t* packed_kv, uint8_t* layer_ring_base, int* win_ids,
                           const int* slots, const int* starts, int m, cudaStream_t st);
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         const int* visible, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st);
// Decode computes visibility alongside the page table and offsets.
struct BatchLengths {
    const int* starts;
    int ratio;
    int* output;
    const int* prepared{};
};
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         int page_size, int pages_per_slot, int kv_pages_per_slot, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch, int* kv_offsets_scratch,
                         void* scratch, size_t bytes, cudaStream_t st);

// Pass MasterPageTable::device and set lengths.ratio even for prepared lengths.
// Scratch holds m * ceil(max_width / rows_per_page(ratio)) physical IDs.
int index_select_batched(const BFloat* q, const float* w, const uint8_t* index_data, int total_pages,
                         DevicePageTable master, const int* slots,
                         BatchLengths lengths, int m, int max_width, int* top, int* candidates,
                         const int* restrict_to, int* page_table_scratch,
                         void* scratch, size_t bytes, cudaStream_t st);

// Ring row: 512 E4M3 values, 16 UE8M0 scales, 56 reserved bytes.
int pack_window(const BFloat*, const BFloat* norm, const int64_t* pos, const float* table, uint8_t* packed,
                int m, cudaStream_t);
// Mutable projection buffers from forward can use the vectorized path.
// Keep the const ABI in dsv41_kv.cu as the reference and unaligned fallback.
int pack_window(BFloat*, const BFloat* norm, const int64_t* pos, const float* table, uint8_t* packed,
                int m, cudaStream_t);
void unpack_rows(const uint8_t* packed, BFloat* dense, int rows, cudaStream_t);
// Unpack the ring/scratch view and paged compressed cache for dsv41_mla64.
// Use Selection::offset == window_rows. Compressed length is a device scalar.
struct MlaScratch {
    BFloat* dense; // [window_rows + width,512]
    int* indices;  // [M,640]
    int* offsets;  // [M+1]
};
int prepare_sparse_attention_kv(const uint8_t* window, int window_rows, Pages cache, const int* length,
                                int width, MlaScratch s, cudaStream_t st);
int sparse_attention_prepared(const BFloat* q, int window_rows, const int* window_ids, int width,
                              const int* top, const float* sink, MlaScratch s, BFloat* out, int m,
                              cudaStream_t st, int heads = 64, int stride = 64 * 512,
                              const int* pos = nullptr, const float* table = nullptr);
int sparse_attention(const BFloat* q, const uint8_t* window, int window_rows, const int* window_ids,
                     Pages cache, const int* length, int width, const int* top, const float* sink, MlaScratch,
                     BFloat* out, int rows, cudaStream_t);
struct Window {
    static constexpr int slots = 192, bytes = 584, layers = 43;
    uint8_t* ring; // one [192,584] ring per sequence and layer, one token per page
    int len{}, pending{}, pending_hist{};
    // Packed input uses the same single-token layout. Return attention view and
    // [M,128] causal indices. Scratch must hold M+min(len,127) slots for M>65.
    int prepare(const uint8_t* packed, int rows, uint8_t* scratch, uint8_t*& view, int* indices,
                cudaStream_t, int slot_offset = 0, int floor = 0);
    int commit(int accepted_rows, const uint8_t* view, cudaStream_t);
    int verify(int accepted_drafts, cudaStream_t);
};
} // namespace hdlab::dsv41
