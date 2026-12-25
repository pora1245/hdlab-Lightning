#pragma once
#include "dsv41_driver.hpp"
#include "dsv41_weights.hpp"
#include "comm/collective.hpp"
#include <future>
namespace hdlab::dsv41 {
struct Segment {
    int slot, row, start, length;
    Sampling sampling;
    bool ingest;
};
struct GraphPart {
    cudaGraphExec_t exec{};
    uint64_t operations{};
    bool alternate_h{}, alternate_mix{};
};
struct GraphStep {
    // Init, forty layer tails, two extra Engram boundaries, final head.
    std::array<GraphPart, 44> parts{};
    int rows{};
    bool taps{};
};
struct Rank {
    ExecutionOptions options{};
    std::array<int, 3> sms{};
    std::span<const uint16_t> host_embed;
    uint16_t *host_embed_stage{};
    uint64_t *d_base_seq{};
    int *d_mtp_len{};
    static constexpr int decode_keys = 14;
    std::array<GraphStep, decode_keys + resident_slots> graphs{};
    int id{}, local_sm{};
    PartitionPlan plan;
    bool mxfp4_int8_enabled{};
    int mxfp4_int8_min_m{};
    Memory mem;
    Weights weights;
    comm::Transport comm;
    DeviceSequence *ticket{};
    uint64_t seq{};
    cudaStream_t st{}, copy{}, dma{}, aux{};
    cudaEvent_t packed{}, done{}, aux_fork{}, aux_join{};
    cudaEvent_t ev_step_start{}, ev_step_end{};
    uint64_t end_ns{};
    // Two marks per segment and per 512-row router panel, plus fixed layer transitions.
    static constexpr int timing_capacity = 40 * (2 * resident_slots + 2 * 6 + 16) + 16;
    cudaEvent_t events[timing_capacity]{};
    ProfileBucket bucket[timing_capacity]{};
    int component[timing_capacity]{}, ne{};
    Window mtp[resident_slots][3]{};
    CompressionScratch verify[4]{};
    BFloat *final_hidden{};
    float *bias_logits{}, *prob{};
    int *d_slots{}, *d_starts{}, *d_batch_visible{}, *d_kv_offsets{}, *d_batch_page_table{};
    BFloat *h_alt{};
    float *pre_alt{}, *post_alt{}, *comb_alt{};
    Window windows[resident_slots][40]{};
    uint8_t *window_layer_base[40]{};
    int *fast_main_indptr{}, *fast_extra_indptr{};
    Compressor compressors[resident_slots][4]{};
    Pages keys[4]{}, indices[4]{};
    float *rope[2]{};
    unsigned *vocab_mask{};
    int *map{}, *tokens{}, *pos{}, *top{}, *candidates{}, *win_ids{}, *ids{}, *sorted{}, *experts{},
        *padded{};
    int64_t *positions{}, *result{};
    uint8_t *rows[2]{}, *packed_kv{}, *window{}, *ws{};
    uint8_t *shared_ws{};
    size_t bytes{}, shared_ws_bytes{};
    BFloat *h{}, *x{}, *y{}, *qx{}, *qr{}, *q{}, *o{}, *slice{}, *kv{}, *idx{}, *mid{}, *partial{}, *taps{};
    float *pre{}, *post{}, *comb{}, *inv{}, *values{}, *routed{}, *scores{}, *iw{}, *logits{};
    uint64_t *hashes{};
    Route *routes{};
    CompressionScratch cs{};
    MlaScratch mla{};
    std::byte *send{}, *recv{};
    Output out;
    ~Rank();
    void init(int, const Options &, const Config &, const PartitionPlan &, int, comm::Config,
              comm::RankBuffers &, const float *);
    void run(std::span<const int>, std::span<const Segment>, Phase, int, const Options &,
             const EngramTables &, const std::array<std::shared_future<void>, 2> &, bool, bool);
    void emit_timeline(bool detail, bool draft) const;
    void ingest(const Segment &, int, int);
    void draft_head(int);
    void read_draft(int);
    void argmax(const float *, int);
    int sample(const float *, Sampling, int);
    void finish_verify(const Segment &, int, int);
    void draft_attention(const Segment &, int, const float *);
};
} // namespace hdlab::dsv41
