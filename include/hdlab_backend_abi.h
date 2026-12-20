#ifndef HDLAB_BACKEND_ABI_H
#define HDLAB_BACKEND_ABI_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define HDLAB_ABI_VERSION 1u
#define HDLAB_HEAD uint32_t abi_version, struct_size
#define HDLAB_OK 0u
#define HDLAB_RECOVERABLE_REJECTED 1u
#define HDLAB_FATAL_STICKY_CUDA 2u
#define HDLAB_NONE UINT32_MAX
#define HDLAB_NO_POS UINT64_MAX

typedef struct { HDLAB_HEAD; uint64_t id, generation; } GroupC;
typedef struct {
    HDLAB_HEAD;
    uint32_t status_class, code, rank, slot_id;
    uint64_t generation, step_epoch, op_id;
    int32_t native_code;
    char message[192];
    uint32_t reserved0;
} StatusC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, required_features;
    int32_t manifest_fd, bundle_fd;
    uint64_t manifest_bytes, bundle_bytes;
    uint32_t device_count, reserved0;
    const int32_t *device_ids;
} OpenC;
typedef struct {
    HDLAB_HEAD;
    uint32_t rank, sm_count, pcie_gen, pcie_width, peer_mask, atomic_mask;
    uint64_t device_id, total_bytes, available_bytes;
} DeviceC;
typedef struct {
    HDLAB_HEAD;
    uint64_t feature_bits;
    uint32_t device_capacity, device_count;
    DeviceC *devices;
} ProbeC;
typedef struct {
    HDLAB_HEAD;
    uint32_t n_active, n_pm, n_transit, bucket_rows;
    uint32_t chunk_tokens, max_k, logits_rows, logprobs_k;
    uint32_t vision, draft_mask, table_mode, graph_count;
    uint32_t graph_rows[2];
    uint64_t pages, row_cache_bytes, draft_kv_bytes, guard_bytes;
    uint32_t n_verify_cap, max_vision_pixels, max_image_tiles, reserved0;
} ArenaConfigC;
typedef struct {
    HDLAB_HEAD;
    uint32_t rank, page_tokens;
    uint64_t W, F, C, S_slot, S, P, T, G;
    uint64_t kv_bytes_per_token, page_bytes, page_count;
    uint64_t arena_align, state_align, page_align, io_align;
    uint64_t input_bytes, output_bytes, pinned_bytes;
    uint64_t init_peak_bytes, serve_peak_bytes, usable_bytes;
} RankCapsC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, feature_bits;
    uint64_t resident_table_bytes, host_fixed_bytes, host_transit_bytes;
    uint32_t vocab, context_tokens, rank_capacity, rank_count;
    RankCapsC *ranks;
    uint64_t pinned_tables, cache_tables;
    uint64_t bundle_state_bytes[4], bundle_page_bytes[4], bundle_align[4];
} ModelCapsC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, collective_seq;
    uint32_t sealed, rank_capacity, rank_count, reserved0;
    RankCapsC *ranks;
} ArenaLayoutC;
typedef struct {
    HDLAB_HEAD;
    uint32_t space, rank;
    uint64_t lease, bytes;
    const void *ptr;
} BufferC;
typedef struct {
    HDLAB_HEAD;
    float temperature, top_p, min_p, repetition_penalty;
    float presence_penalty, frequency_penalty;
    uint32_t top_k, logprobs_requested, logprobs_k, stop_flags;
    uint32_t stop_start, stop_count, history_start, history_count;
    uint32_t lang_guard_flags, remaining_tokens;
    uint64_t rng_seed, rng_offset, grammar_state, stop_state, lang_guard_state;
} SamplerC;
typedef struct {
    HDLAB_HEAD;
    uint64_t id, generation;
} PageRefC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, page_index, valid_tokens, reserved;
    PageRefC src, dst;
    uint64_t slot_generation, cache_salt;
} CopyBlockOp;
typedef struct {
    HDLAB_HEAD;
    uint32_t op, slot_id, role, state_slot_id;
    uint64_t seq_id, slot_generation, state_generation, cache_salt;
    uint64_t namespace_epoch, committed_pos, last_eos;
    uint32_t row_start, row_count, token_offset, token_count;
    uint32_t page_start, page_count, valid_tail_tokens, conv_state_slot;
    uint32_t ple_tail_start, ple_tail_count, ple_ring_pos, indexer_ring_pos;
    uint32_t draft_k, verify_kind;
    uint64_t rollback_token_cursor, state_restore_cursor;
    SamplerC sampler;
} SlotStepDescC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, token_index, write_mask, sample;
    uint32_t stop_after, reserved;
    uint64_t position, slot_generation, cache_salt;
    uint32_t parent_row, verify_word_start, verify_word_count, grammar_index;
} RowC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_index, first_row, token_count, hidden;
    uint32_t encoding, grid_t, grid_h, grid_w;
    uint64_t image_id;
    int64_t rope_delta;
    BufferC data, positions;
} VisionSpanC;
typedef struct {
    HDLAB_HEAD;
    uint32_t first_row, row_count, layer_count, rank;
    const uint32_t *layer_ids;
    uint64_t tap_id, offset_bytes, capacity_bytes;
} TapC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, layout_id, group_epoch, step_epoch, collective_seq;
    uint32_t step_kind, active_rows, bucket_rows, draft_strategy;
    uint32_t num_slots, reserved0;
    const SlotStepDescC *slots;
    uint32_t num_rows, reserved1;
    const RowC *rows;
    uint32_t input_tokens_len, reserved2;
    const int32_t *input_token_ids;
    uint32_t flat_page_ids_len, reserved3;
    const PageRefC *flat_page_ids;
    uint32_t num_copies, reserved4;
    const CopyBlockOp *copies;
    uint32_t tail_ids_len, reserved5;
    const int32_t *tail_ids;
    uint32_t history_len, reserved6;
    const int32_t *history;
    uint32_t stop_ids_len, reserved7;
    const int32_t *stop_ids;
    uint32_t num_grammar_masks, reserved8;
    const BufferC *grammar_masks;
    uint32_t verify_words_len, reserved9;
    const uint32_t *verify_words;
    uint32_t num_vision_spans, reserved10;
    const VisionSpanC *vision_spans;
    uint32_t tap_enabled, reserved11;
    const TapC *tap;
} StepPlanC;
typedef struct { HDLAB_HEAD; int32_t token_id; float logprob; } LogprobC;
typedef struct {
    HDLAB_HEAD;
    int32_t token_id;
    float logprob;
    uint32_t topk_offset, topk_count, source_row, flags;
    uint64_t rng_offset;
} TokenResultC;
typedef struct {
    HDLAB_HEAD;
    uint32_t slot_id, finish_reason, slot_error, accepted_count;
    uint64_t seq_id, slot_generation, cache_salt, new_committed_pos;
    uint64_t rollback_token_cursor, state_restore_cursor, next_rng_offset;
    uint32_t token_start, token_count, pending_index, reserved;
} SlotResultC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, group_epoch, step_epoch, next_collective_seq;
    uint32_t capacity, num_results;
    SlotResultC *results;
    uint32_t token_capacity, num_tokens;
    TokenResultC *tokens;
    uint32_t topk_capacity, num_topk;
    LogprobC *topk;
} StepResultC;
typedef struct {
    HDLAB_HEAD;
    uint64_t generation, op_id, slot_generation, namespace_epoch;
} TransferIdC;
typedef struct {
    HDLAB_HEAD;
    uint32_t direction, slot_id, state_slot_id, page_count;
    uint64_t slot_generation, state_generation, cache_salt, namespace_epoch;
    uint64_t layout_id, anchor_pos, bundle_id, bundle_generation;
    uint64_t shm_offset, shm_bytes;
    const PageRefC *pages;
} OffloadC;
typedef struct {
    HDLAB_HEAD;
    TransferIdC id;
    uint32_t state, completed_rank_mask;
    uint64_t bundle_id, bundle_generation, bytes_done;
    StatusC result;
} CompletionC;

uint32_t hdlab_abi_version(void);
StatusC hdlab_backend_probe(const OpenC *, GroupC *, ProbeC *);
StatusC hdlab_query_model_caps(const GroupC *, const ArenaConfigC *, ModelCapsC *);
StatusC hdlab_arena_init(const GroupC *, const ArenaConfigC *, uint64_t, ArenaLayoutC *);
StatusC hdlab_arena_seal(const GroupC *);
StatusC hdlab_arena_stats(const GroupC *, ArenaLayoutC *);
StatusC hdlab_run_step(const GroupC *, const StepPlanC *, StepResultC *);
StatusC hdlab_offload_enqueue(const GroupC *, const OffloadC *, TransferIdC *);
StatusC hdlab_offload_poll(const GroupC *, const TransferIdC *, CompletionC *);
StatusC hdlab_offload_cancel(const GroupC *, const TransferIdC *);
StatusC hdlab_backend_shutdown(const GroupC *);
#undef HDLAB_HEAD
#ifdef __cplusplus
}
#endif
#endif
