#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hdlab::dsv41 {
using BFloat = __nv_bfloat16;
constexpr int max_position = 262144;
void activation(const BFloat*, BFloat*, int, cudaStream_t);
void activation(BFloat*,int,cudaStream_t);
int rope_tables(float* base, float* compressed, int positions, cudaStream_t);
int rotate(BFloat* x, int rows, int heads, int dim, const int* positions, const float* table, bool inverse,
           cudaStream_t);

struct Pages {
    uint8_t* data;
    const int* table; // device logical page -> physical page
    int size, count;  // rows per page, physical pages
};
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
                cudaStream_t);
    // Private views must map the writable tail to unpublished pages. If the
    // first page is partial, retain its committed prefix in the private copy.
    int preview(CompressionScratch, Pages private_kv, Pages private_index, const float* table1,
                cudaStream_t) const;
    int commit_or_rollback(int new_len, CompressionScratch, Pages kv, Pages index, const float* table1,
                           cudaStream_t);
};
struct QueryWeights {
    const uint8_t *marlin, *scales;
    const BFloat* weights_proj;
};
// qr[M,1280] is disposable and activation-quantized in place.
int index_queries(const BFloat* x, BFloat* qr, QueryWeights, const int* positions, const float* table1,
                  BFloat* q, float* weights, int rows, cudaStream_t);
constexpr size_t logits_cap = 128ull << 20;
struct Selection {
    int* top;               // [M,512], ascending, -1 padded
    int* candidates;        // optional layer 20 output [M,2048]
    const int* restrict_to; // optional later layer input [M,2048]
    int offset;             // compressed row base in dense MLA or in the batched page pool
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

// Ring row: 512 E4M3 values, 16 UE8M0 scales, 56 reserved bytes.
int pack_window(const BFloat*, const BFloat* norm, const int64_t* pos, const float* table, uint8_t* packed,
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
                              cudaStream_t st);
int sparse_attention(const BFloat* q, const uint8_t* window, int window_rows, const int* window_ids,
                     Pages cache, const int* length, int width, const int* top, const float* sink, MlaScratch,
                     BFloat* out, int rows, cudaStream_t);
struct Window {
    static constexpr int slots = 192, bytes = 584, layers = 43;
    uint8_t* ring; // one [192,584] ring per sequence and layer, one token per page
    int len{}, pending{};
    // Packed input uses the same single-token layout. Return attention view and
    // [M,128] causal indices. Scratch must hold M+min(len,127) slots for M>65.
    int prepare(const uint8_t* packed, int rows, uint8_t* scratch, uint8_t*& view, int* indices,
                cudaStream_t, int slot_offset = 0);
    int commit(int accepted_rows, const uint8_t* view, cudaStream_t);
    int verify(int accepted_drafts, cudaStream_t);
};
} // namespace hdlab::dsv41
