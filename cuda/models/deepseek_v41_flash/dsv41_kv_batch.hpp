#pragma once
#include "dsv41_ops.hpp"
#include <climits>
#include <cmath>

namespace hdlab::dsv41 {

enum class CompAction : uint8_t { Commit, Preview };

// Order non-overlapping slots by row_start. Gaps and length == 0 graph
// padding produce zero latent rows and no slot writes. Padding must not
// shadow active rows. valid() checks active descriptors only.
// Each slot owns its writable tail. Pass partitioned page bases
// for contiguous storage, or pool bases and a slot-local logical -> physical
// table for shared storage. Both planes use the same page numbering and size.
struct BatchCompSlot {
    int slot_id, row_start, length, pos_start;
    float *carry_ptr, *carry_score_ptr; // independent [512] buffers, unused at ratio 1
    uint8_t *key_pages_ptr, *index_pages_ptr;
    int* visible_out_ptr; // optional slot-local mirror of scratch.visible
    CompAction commit_or_preview_flag;
    const int* page_table_ptr;
    int page_table_len; // logical entries, supplied by the caller for device tables
    int page_size, page_count; // physical capacity in pages

    // Check before uploading. A supplied table must cover every logical page
    // through the preview end, with a writable mapping for each new group.
    bool valid(const Compressor& c, int ratio, int rows) const {
        if (slot_id < 0 || row_start < 0 || rows <= 0 || length <= 0 || row_start > rows - length ||
            c.pending || c.ratio != ratio || c.len != pos_start || pos_start < 0 ||
            length > max_position - pos_start || (ratio != 1 && ratio != 2) ||
            (ratio == 2 && (!carry_ptr || !carry_score_ptr)) ||
            !key_pages_ptr || (uintptr_t(key_pages_ptr) & 15u) || !index_pages_ptr ||
            page_size <= 0 || page_size > max_position ||
            page_count <= 0 || page_count > INT_MAX / page_size) return false;
        int end = (pos_start + length) / ratio;
        return page_table_ptr ? page_table_len >= (end + page_size - 1) / page_size
                              : end <= int64_t(page_size) * page_count;
    }
};

// Populate before uploading. Existing partition() supplies slot-relative bases.
// partition() preserves the device table. Supply its logical length even
// when inheriting it from keys. An explicit table overrides both planes.
inline BatchCompSlot make_comp_slot(int slot, int row, int length, const Compressor& c,
                                    Pages keys, Pages index, CompAction action,
                                    const int* table = nullptr, int* visible = nullptr,
                                    int page_table_len = 0) {
    bool compatible = keys.size == index.size && keys.count == index.count &&
                      (table || !index.table || keys.table == index.table);
    return {slot, row, length, c.len, c.carry_kv, c.carry_score, keys.data, index.data,
            visible, action, table ? table : keys.table, page_table_len, keys.size,
            compatible ? keys.count : 0};
}

inline void advance_comp_slot(Compressor& c, const BatchCompSlot& s) {
    if (s.commit_or_preview_flag == CompAction::Preview)
        c.pending = s.length;
    else {
        c.len = s.pos_start + s.length;
        c.pending = 0;
    }
}

// Call after finish_comp_batch succeeds with the same accepted prefix.
inline void finish_comp_slot(Compressor& c, const BatchCompSlot& s, int accepted) {
    if (s.length <= 0 || s.commit_or_preview_flag != CompAction::Preview ||
        unsigned(accepted) > unsigned(s.length)) return;
    c.len = s.pos_start + accepted;
    c.pending = 0;
}

// One source per call. All scratch planes have rows capacity (score optional
// for ratio 1). Retain preview scratch for Compressor::commit_or_rollback or
// finish_comp_batch. Caller checks pending == 0, position bounds and resources
// before staging descriptors, then calls advance_comp_slot on enqueue success.
int compress_batch(const BFloat* x, int rows, CompressionWeights w, CompressionScratch scratch,
                   const float* rope, int ratio, const BatchCompSlot* slots, int count, cudaStream_t st, bool compact = false);

// Same-page Verify resolution. accepted[i] is a device prefix length in
// [0, slots[i].length], including the target row if accepted. Preview already
// wrote the groups. Publish pos_start + accepted and clear pending on the host.
// For a different destination use the existing per-slot commit path instead.
int finish_comp_batch(CompressionScratch scratch, int ratio, const BatchCompSlot* slots,
                      int count, const int* accepted, cudaStream_t st);

// One entry per independent dense buffer, scoped to a single prefill pass.
// Change generation after any in-place page/table update or scratch overwrite,
// and whenever *visible changes in place at the same pointer.
// On a hit prepare_sparse_attention_kv(..., width=0, ...) still refreshes SWA.
struct DenseKvReuse {
    const BFloat* dense{};
    Pages pages{};
    int slot{}, source{}, window_rows{}, width{};
    uint64_t generation{};
    const int* visible{};

    int origin{}, floor{};
    bool matches(const DenseKvReuse& next) const {
        return dense && width > 0 && visible && visible == next.visible &&
               dense == next.dense && slot == next.slot &&
               source == next.source && generation == next.generation &&
               origin == next.origin && floor == next.floor &&
               window_rows == next.window_rows && width == next.width &&
               pages.data == next.pages.data && pages.table == next.pages.table &&
               pages.size == next.pages.size && pages.count == next.pages.count;
    }
};

inline int prepare_prefill_kv(DenseKvReuse& cached, int slot, int source, uint64_t generation,
                              const uint8_t* window, int window_rows, Pages pages, const int* visible,
                              int width, MlaScratch scratch, cudaStream_t st, int origin = 0, int floor = 0) {
    if (width && !visible) {
        cached = {};
        return -1;
    }
    DenseKvReuse next{scratch.dense, pages, slot, source, window_rows, width, generation, visible, origin, floor};
    int rc = prepare_sparse_attention_kv(window, window_rows, pages, visible,
                                         cached.matches(next) ? 0 : width, scratch, st);
    cached = (rc || !width) ? DenseKvReuse{} : next;
    return rc;
}

namespace comp_detail {
__host__ __device__ inline int visible(const BatchCompSlot& s, int ratio, int local_row) {
    return (s.pos_start + local_row + 1) / ratio;
}

__host__ __device__ inline float rotate_key(float a, float b, float c, float sn, bool odd, bool fused) {
#if HDLAB_FAST_FMAD
    if (fused) return odd ? fmaf(a, sn, b * c) : fmaf(a, c, -b * sn);
#else
    (void)fused;
#endif
    return odd ? a * sn + b * c : a * c - b * sn;
}

__host__ __device__ inline const BatchCompSlot& owner(const BatchCompSlot* slots, int count, int row) {
    int lo = 0;
    while (lo + 1 < count) {
        int mid = (lo + count) / 2;
        if (slots[mid].row_start <= row) lo = mid;
        else count = mid;
    }
    return slots[lo];
}

__host__ __device__ inline int physical(const BatchCompSlot& s, int group) {
    if (group < 0) return -1;
    int page = group / s.page_size;
    if (s.page_table_ptr) {
        if (page < 0 || page >= s.page_table_len) return -1;
        page = s.page_table_ptr[page];
    }
    if (unsigned(page) >= unsigned(s.page_count)) return -1;
    // valid() bounds the physical row ID. Byte addresses widen independently.
    return int(int64_t(page) * s.page_size + group % s.page_size);
}

__host__ __device__ inline int groups(const BatchCompSlot& s, int ratio) {
    return (s.pos_start + s.length) / ratio - s.pos_start / ratio;
}

__host__ __device__ inline float pooled(const BatchCompSlot& s, int ratio, int g, int d,
                                        const float* kv, const float* score) {
    int first = g * ratio - s.pos_start % ratio;
    int64_t i = (int64_t(s.row_start) + first) * 512 + d;
    if (ratio == 1) return kv[i];
    float a = first < 0 ? s.carry_score_ptr[d] : score[i], b = score[i + 512];
    float x = first < 0 ? s.carry_ptr[d] : kv[i], y = kv[i + 512];
    float peak = fmaxf(a, b);
    a = expf(a - peak);
    b = expf(b - peak);
    float inv = 1 / (a + b);
    return x * (a * inv) + y * (b * inv);
}

__host__ __device__ inline void update_carry(const BatchCompSlot& s, int ratio, int accepted,
                                             const float* kv, const float* score, int d) {
    if (ratio != 2 || !accepted || !((s.pos_start + accepted) & 1)) return;
    int64_t i = (int64_t(s.row_start) + accepted - 1) * 512 + d;
    s.carry_ptr[d] = kv[i];
    s.carry_score_ptr[d] = score[i];
}
} // namespace comp_detail
} // namespace hdlab::dsv41
