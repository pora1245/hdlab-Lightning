#pragma once
#include "core/decode_graph_policy.hpp"
#include "dsv41_scratch.hpp"
#include "dsv41_weights.hpp"
#include "comm/collective.hpp"
#include "dsv41_tp_fused.cuh"
#include <algorithm>
#include <future>
#include <atomic>
namespace hdlab::dsv41 {

struct Segment {
    int slot, row, start, length;
    Sampling sampling;
    bool ingest;
    std::span<const int> history;
    bool use_proposal{};
    int prompt_tokens{};
    uint64_t relax_rows{};
    unsigned active_rows{};
    bool external_proposal{}; // fuzzy support only, never a stochastic proposal
    int swa_floor{};
    bool kv_only{};
    int ced_prefix{};
    size_t verifiable() const { return verifiable_candidates(length, active_rows); }
};
// Host publication orders event recording before cross-device waits. An
// exception on any worker also wakes peers waiting for this batch.
struct SampleExchange {
    SampleWorkspace *device{};
    std::vector<cudaEvent_t> ready;
    float *host_logits{};
    std::atomic<unsigned> flags{};
    static constexpr unsigned complete = 8, failed = 16;
    void publish(unsigned bits) {
        flags.fetch_or(bits);
        flags.notify_all();
    }
    void wait(unsigned bits) {
        for (unsigned f = flags.load(); (f & bits) != bits; f = flags.load()) {
            if (f & failed)
                throw std::runtime_error("peer sampling failed");
            flags.wait(f);
        }
    }
    SampleStaging *host{};
    // Capture-only group barrier so cudaGraphInstantiate for P2P memcpy nodes never
    // runs concurrently with an active cross-GPU spin-wait kernel on a peer rank.
    std::atomic<uint64_t> graph_gen{};
    std::atomic<uint32_t> graph_arrived{};
    std::atomic<bool> graph_failed{};
    void graph_abort() {
        graph_failed.store(true, std::memory_order_release);
        graph_gen.fetch_add(1, std::memory_order_acq_rel);
        graph_gen.notify_all();
    }
    void graph_sync() {
        if (graph_failed.load(std::memory_order_acquire))
            throw std::runtime_error("peer graph capture failed");
        const uint64_t gen = graph_gen.load(std::memory_order_acquire);
        if (graph_arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == ready.size()) {
            graph_arrived.store(0, std::memory_order_relaxed);
            graph_gen.store(gen + 1, std::memory_order_release);
            graph_gen.notify_all();
            return;
        }
        for (uint64_t cur = graph_gen.load(std::memory_order_acquire); cur == gen;
             cur = graph_gen.load(std::memory_order_acquire)) {
            if (graph_failed.load(std::memory_order_acquire))
                throw std::runtime_error("peer graph capture failed");
            graph_gen.wait(cur);
        }
        if (graph_failed.load(std::memory_order_acquire))
            throw std::runtime_error("peer graph capture failed");
    }
};
struct GraphPart {
    cudaGraphExec_t exec{};
    uint64_t operations{}, fused_operations{};
    bool alternate_h{}, alternate_mix{};
};
struct GraphStep {
    // Init, forty layer tails, two extra Engram boundaries, greedy and parallel heads.
    std::array<GraphPart, 45> parts{};
    int rows{};
    bool taps{}, masked{}, priority{}, partitioned{};
};
struct DecodeGraphs {
    std::array<GraphPart, 3> parts{};
    int rows{}, width{}, partitions{};
    bool taps{}, parallel{}, masked{}, priority{}, partitioned{};
    uint64_t last_used{};
    int verify_width{};
    bool vocab_masked{};
};
inline DecodeGraphs& decode_victim(std::span<DecodeGraphs> entries) {
    // Empty entries have timestamp zero and precede every resident key.
    return *std::min_element(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.last_used < b.last_used;
    });
}
struct ExternalSlot {
    int slot, anchor, start;
    unsigned output_index;
};
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
struct ExternalRank {
    ExternalModel::Role role;
    std::shared_ptr<ExtDrafterRank> model;
    BFloat *capture{}, *committed{}, *seeds{};
    ExtMlaContext *context{};
    cudaGraphExec_t proposal_graph{};
    unsigned graph_batch{}, graph_k{};
    float graph_cutoff{};
    ExtDraftOutput output{};
    Workspace workspace{};
};
#endif
// Persistent tensors and slot metadata live on the primary rank. Panels may
// share this state only after validating that their slot sets are disjoint.
struct RankStorage {
    MasterPageTable page_tables;
#if HDLAB_DSV41_QUANT_FITQ20
    std::vector<const fitq20::Fitq20ExpertSlot *> d_experts;
#endif
    Weights weights;
    std::vector<std::array<Window, 3>> mtp;
    std::vector<std::array<Window, 40>> windows;
    std::vector<std::array<Compressor, 4>> compressors;
};

struct Rank : RankScratch {
    Rank *owner;
    std::unique_ptr<RankStorage> storage;
    MasterPageTable &page_tables;
#if HDLAB_DSV41_QUANT_FITQ20
    const std::vector<const fitq20::Fitq20ExpertSlot *> &d_experts;
#endif
    const Weights &weights;
    std::vector<std::array<Window, 3>> &mtp;
    std::vector<std::array<Window, 40>> &windows;
    std::vector<std::array<Compressor, 4>> &compressors;

    explicit Rank(Rank *primary = nullptr)
        : owner(primary), storage(primary ? nullptr : std::make_unique<RankStorage>()),
          page_tables(primary ? primary->page_tables : storage->page_tables),
#if HDLAB_DSV41_QUANT_FITQ20
          d_experts(primary ? primary->d_experts : storage->d_experts),
#endif
          weights(primary ? primary->weights : storage->weights),
          mtp(primary ? primary->mtp : storage->mtp),
          windows(primary ? primary->windows : storage->windows),
          compressors(primary ? primary->compressors : storage->compressors) {}

    // Only the small descriptors are copied. Their scratch pointers are lane-local.
    std::vector<Layer> layer_views;
    int32_t *router_barrier{};
    TapLayout tap_layout;
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    std::vector<ExternalRank> external;
#endif
    // Shared across priority/worker lanes through the primary rank.
    std::array<int, max_resident_slots> selection_owner{};
#if HDLAB_DSV41_DRAFTER && HDLAB_DSV41_QUANT_FITQ20
    void init_external(const Options &, std::span<const ExternalModel>);
    void propose_external(int model, std::span<const ExternalSlot> slots, unsigned k, float threshold,
                          std::span<ExtDraftStep> result);
#endif
    std::array<DecodeGraphs, std::size(core::DecodeGraphPolicy::rows)> decode_graphs{};
    // Four worker shapes or three priority shapes at three context widths.
    std::array<DecodeGraphs, 12> lane_graphs{};
    int warm_capacity{256};
    void clear_decode_graphs();
    uint64_t step_generation{};
    uint64_t graph_clock{};
    uint64_t graph_hits{}, graph_captures{}, graph_eager{};
    unsigned graph_reasons{};
    std::array<uint64_t, batch_rows + 1> row_replays{};
    comm::RowWire decode_wire = comm::RowWire::Float;
    bool decode_tiles{}, split_decode{}, group_decode{}, short_wide_split{};
    unsigned split_resident{1};
    unsigned *split_tickets{}, *expert_counts{};
    uint64_t reported_shapes{};
    std::array<int, 40> sources{};
    BatchCompSlot *d_comp_slots[4]{}, *h_comp_slots[4]{};
    int *d_verify_accepted{}, *h_verify_accepted{};
    Pages slot_pages(Pages, int slot, int partitions, int stride) const;
    void finish_verify_batch(std::span<const Segment>, std::span<const int>);
    ExecutionOptions options{};
    std::vector<int> sms, worker_sms;
    GreenContextLane *lane{}; // owned by Execution::opt
    cudaStream_t fallback{}, primary_aux{};
    int total_sm{}, worker_sm{};
    bool priority{}, partitioned{};
    void select_worker(bool mixed, bool high = false) {
        priority = high;
        partitioned = mixed;
        st = mixed ? static_cast<cudaStream_t>(lane->worker_stream()) : fallback;
        aux = mixed ? static_cast<cudaStream_t>(lane->worker_aux_stream()) : primary_aux;
        local_sm = mixed ? worker_sm : total_sm;
    }
    void drain() noexcept;
    int device = -1;
    bool replicate_full_attn{};
    void *host_mailbox{};
    TpFusedRing *fused_ring{};
    uint64_t fused_epoch{};
    uint64_t l14_generation{}; // published by the L14 DMA future
    cudaEvent_t engram_ready[2]{}, engram_begin[2]{};
    std::span<const uint16_t> host_embed;
    const uint8_t* embed_codes{};
    uint16_t *host_embed_stage{};
    int *host_embed_ids{};
    std::vector<int> embed_slots, embed_cpus;
    uint64_t *d_base_seq{};
    int *d_mtp_len{};
    static constexpr int decode_keys = 32;
    std::vector<GraphStep> graphs;
    int id{}, local_sm{};
    PartitionPlan plan;
#if HDLAB_DSV41_QUANT_MXFP
    bool mxfp4_int8_enabled{};
    int mxfp4_int8_min_m{};
#endif
    Memory mem;
    comm::Config comm_config{};
    comm::Transport comm, slice_comm;
    comm::RankBuffers slice_buffers{};
    cudaStream_t slice_copy{};
    cudaEvent_t slice_packed{}, slice_done{};
    bool prob_draft{};
    DraftProposal *slot_proposals{};
    DraftTopK *gathered{};
    DraftControls *draft_controls{};
    DraftControls controls{};
    DeviceSequence *ticket{};
    uint64_t seq{};
    cudaStream_t ce_copy{};
    cudaEvent_t ce_packed{}, ce_done{};
    cudaStream_t st{}, copy{}, dma{}, engram_stream{}, aux{};
    cudaEvent_t kv_fence{}, packed{}, done{}, aux_fork{}, aux_join{}, mhc_join{};
    cudaEvent_t ev_step_start{}, ev_step_end{};
    uint64_t end_ns{};
    // Two marks per segment and per 512-row router panel, plus fixed layer transitions.
    static constexpr int timing_capacity = 40 * (2 * max_resident_slots + 2 * (max_chunk_tokens / 512) + 16) + 16;
    cudaEvent_t events[timing_capacity]{};
    ProfileBucket bucket[timing_capacity]{};
    int component[timing_capacity]{}, ne{};
    CompressionScratch verify[4]{};
    BFloat *final_hidden{};
    float *bias_logits{}, *prob{};
    int *d_slots{}, *d_starts{}, *d_batch_visible{}, *d_kv_offsets{}, *d_batch_page_table{};
    uint8_t *window_layer_base[40]{};
    Pages keys[4]{}, indices[4]{};
    unsigned *vocab_mask{};
    uint8_t *active_row_mask{};
    int *neighbors{};
    float *similarity{};
    void *prefill_lt{}, *engram_lt{}, *shared_plan{};
    Workspace shared_prefill{};
    uint64_t *hashes{};
    int *map{};
    Output out;
    std::array<uint64_t, max_resident_slots> relaxed_masks{};
    ~Rank();
    void init(int, const Options &, const Config &, const PartitionPlan &, const ExpertPartitionPlan &, int, comm::Config,
              comm::RankBuffers &, const float *);
    void run(std::span<const int>, std::span<const Segment>, Phase, int, const Options &,
             const EngramTables &, const std::array<std::shared_future<void>, 2> &, bool, bool);
    void emit_timeline(bool detail, bool draft) const;
    void ingest(const Segment &, int, int);
    void ingest_batch(std::span<const Segment>, std::span<const int>, int);
    void draft_head(int);
    void read_draft(int);
    void argmax(const float *, int);
    // Per-lane indexer outputs, plus a persistent accepted selection per slot.
    int *sparse_top{}, *accepted_top{};
    SampleExchange *exchange{};
    SampleExchange local_sampler{};
    int sample_begin{}, sample_count{};
    unsigned *counts{}, *history_ids{}, *host_ids{};
    size_t history_cap{};
#if HDLAB_DSV41_EXPERIMENTAL
    void dcp_attention(int degree, int layer, const AttnStepPlan &, const BFloat *queries, BFloat *output,
                       int stride, int offset, const float *sink, const uint8_t *view, int win, const int *window_ids,
                       Pages cache, int width, const DcpCandidate *local, int count, int *canonical_top);
#endif
    void init_sampler(const Options &);
    void sample_target(std::span<const Segment>, std::span<const int>, bool, bool, const Options &,
                       std::span<int64_t>);
    void sample(std::span<const Segment>, std::span<const int>, bool, std::span<int64_t>, bool local = false);
    void finish_verify(const Segment &, int, int);
    void draft_attention(const Segment &, int, const float *);
    void draft_attention_batch(std::span<const Segment>, int, const float *);
};
} // namespace hdlab::dsv41
