#include "qwen38_driver.hpp"
#include "qwen38_timing.hpp"

#include "abi/manifest.hpp"
#if HDLAB_ENABLE_QUANT_FITQ10 || defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#include "qwen38_live.hpp"
#endif
#include "qwen38_sm80.cuh"
#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
#define HDLAB_DEVICE_CHAIN 1
#include "qwen38_dsampler.cuh"
#include "core/sampling_parallel.hpp"
#include "qwen38_ple_async.cuh"
#endif
#include "core/sampling_ops.hpp"
#include "core/staging_ring.hpp"
#include "core/tap_vision_hooks.hpp"
#if HDLAB_ENABLE_VISION
#include "capabilities/vision/vision_encoder.hpp"
#endif
#if HDLAB_ENABLE_DRAFTER
#include "capabilities/drafter/drafter_suite.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace hdlab::qwen38 {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
// Static archives need a strong reference. Older standalone GPU test
// builds link an explicit object list without the optional batch kernel.
#ifndef HDLAB_QWEN38_LINK_BATCH
__attribute__((weak))
#endif
cudaError_t launch_greedy_batch(const float* const*, SampleOutput*, SampleStatus*, unsigned, void*, size_t, const uint32_t*, uint32_t, cudaStream_t);
#endif
using abi::record;
using abi::status;
namespace {
constexpr uint64_t features = abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE
#if HDLAB_ENABLE_VISION
    | 1
#endif
#if HDLAB_ENABLE_DRAFTER
    | 2 | 8 | 16 | 32
#endif
    ;
constexpr uint64_t basis = 0xcbf29ce484222325ULL;
uint64_t digest(const void* data,size_t n,uint64_t h = basis) {
    auto p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) h = (h^p[i])*1099511628211ULL;
    return h;
}
uint64_t digest_bulk(const void* data,size_t n,uint64_t seed = basis) {
    constexpr uint64_t m = 1099511628211ULL;
    auto p = static_cast<const uint8_t*>(data);
    uint64_t h[4] = {seed, 0x9e3779b97f4a7c15ULL ^ seed,
                     0xbf58476d1ce4e5b9ULL ^ seed, 0x94d049bb133111ebULL ^ seed};
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 4; ++k) {
            uint64_t w;
            std::memcpy(&w, p + i + 8 * k, 8);
            h[k] = (h[k] ^ w) * m;
            h[k] ^= h[k] >> 32;
        }
    }
    uint64_t r = seed ^ n;
    for (uint64_t v : h) {
        r = (r ^ v) * m;
        r ^= r >> 32;
    }
    for (; i < n; ++i) r = (r ^ p[i]) * m;
    return r;
}
template<class T> bool array(const T* p, uint64_t count, uint64_t bound) {
    if (!count) return !p;
    return p && count <= bound && uintptr_t(p)%alignof(T) == 0 &&
           count <= (UINTPTR_MAX-uintptr_t(p))/sizeof(T);
}
template<class T> bool records(const T* p, uint64_t count, uint64_t bound) {
    if (!array(p,count,bound)) return false;
    for (uint64_t i = 0; i < count; ++i) if (!abi::header(p+i)) return false;
    return true;
}
LeaseIdentity identity(const SlotStepDescC& d) {
    return {d.slot_id,d.state_slot_id,d.seq_id,d.slot_generation,d.state_generation,
            d.cache_salt,d.namespace_epoch};
}
bool has_penalty(const SamplerC& s) {
    return s.repetition_penalty != 1.f || s.presence_penalty != 0.f || s.frequency_penalty != 0.f;
}
bool valid_sampler(const SamplerC& s, unsigned limit) {
    return s.temperature >= 0 && std::isfinite(s.temperature) && s.top_p > 0 && s.top_p <= 1 &&
        s.min_p >= 0 && s.min_p <= 1 && std::isfinite(s.presence_penalty) &&
        std::isfinite(s.frequency_penalty) && std::isfinite(s.repetition_penalty) &&
        s.repetition_penalty > 0 && s.top_k <= vocab && s.logprobs_requested <= 1 &&
        s.logprobs_k <= limit && (s.logprobs_requested || !s.logprobs_k) &&
        s.stop_flags < 8 && s.lang_guard_flags < 2;
}
// Bound sizes and positions to 32 bits to retain all four full model digests.
// UINT32_MAX encodes HDLAB_NO_POS in last_eos.
struct alignas(256) QwenVramStateHeader {
    std::array<uint8_t,32> weights_digest, tokenizer_digest, vision_digest, drafter_digest;
    uint64_t layout_id, generation, bundle_id, bundle_generation, cache_salt, namespace_epoch, prefix;
    int64_t rope_delta;
    uint64_t kv_pages_digest;
    uint32_t magic;
    uint16_t version, tail_count;
    uint32_t cut, last_eos, tail[2];
    int32_t pool_axes[3];
    uint32_t state_bytes, draft_ring_bytes, state_page_count;
    uint64_t header_checksum;
};
static_assert(sizeof(QwenVramStateHeader) == 256);

void release_page(PageLease& page) {
    if (page.refs) --page.refs;
    page.live = page.refs != 0;
}

// Synthetic projections have one nonzero channel. Store only that channel
// in simulation and expand it to the descriptor's physical planes on export.
struct State {
    uint64_t cut{}, prefix{basis};
    Tail tail{};
    int32_t pool_axes[3]{};
    float recurrent[gdn_layers]{}, conv[gdn_layers][3]{}, ple[9][4]{};
    float raw[qsa_layers][pool_ratio]{};
};
inline void copy_state(State& dst, const State& src, bool live) {
    if (live) {
        dst.cut = src.cut;
        dst.prefix = src.prefix;
        dst.tail = src.tail;
        std::copy_n(src.pool_axes, 3, dst.pool_axes);
    } else {
        dst = src;
    }
}
[[maybe_unused]] inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}
struct ProposalMeta {
    uint64_t committed_pos{}, slot_generation{};
    unsigned proposed_k{};
    bool valid{};
    int32_t anchor_id{}, proposed_ids[6]{};

    bool matches(const SlotStepDescC& d,const int32_t* ids) const {
        return valid && committed_pos == d.committed_pos && slot_generation == d.slot_generation &&
               anchor_id == ids[0] && d.draft_k <= proposed_k &&
               std::equal(proposed_ids,proposed_ids+d.draft_k,ids+1);
    }
};
struct Slot {
    ProposalMeta proposal{};
    LeaseIdentity owner{};
    uint64_t seed{};
    bool live{};
    uint32_t role{};
    State* state{}; // Points into Impl::states, exchanged with a shadow on commit.
    std::vector<PageRef> map;
    std::vector<uint32_t> counts;
};
struct Transaction {
    const DraftProposal* proposals{};
    State* state{};
    uint32_t writes{}, copy_start{}, copies{};
    bool prefilled{};
    float confidence{};
};
struct Activation {
    int64_t position{};
    float hyper[4]{}, last{}, mix{};
    GdnInput input{};
};
// Only nonzero channels of the sparse checkpoint are stored on the host.
struct JournalRow {
    GdnInput gdn[gdn_layers]{};
    float conv[gdn_layers]{}, ple[4]{}, index[qsa_layers+1]{};
};
struct MtpState {
    uint16_t hidden_vector[hidden]{};
    uint64_t cut{}, valid{};
    float raw[pool_ratio]{};
};
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
class FitqMtp final : public drafter::DraftPolicy {
    Live& engine_;
    std::span<const int32_t> allowed_;
    CapabilityCost cost_;
public:
    struct Input {
        unsigned slot, root;
        std::span<const PageRef> pages;
        int64_t delta;
        const int32_t* pool_axes;
    };
    FitqMtp(Live& engine,const DriverOptions& opt)
        : engine_(engine), allowed_(opt.draft_ids) {
        vocabulary_ = vocab;
        cost_.weights = opt.weights.mtp;
        cost_.host_bytes = 4*vocab;
        cost_.slot_bytes = ring_bytes+2*hidden+16;
    }
    DraftStrategy strategy() const noexcept override { return DraftStrategy::ExternalMtp; }
    CapabilityCost cost() const noexcept override { return cost_; }
    bool propose(StorageView h,StorageView x,const TapBuffer* tap,Workspace,
                 std::span<int32_t> out) override {
        if (tap || !x.data || x.bytes != sizeof(Input) || out.size() > depth(out.size())) return false;
        const auto& input = *static_cast<const Input*>(x.data);
        ++cost_.launches;
        return engine_.draft(input.slot,input.pages,h.bytes/4,input.root,allowed_,out,input.delta,
                             input.pool_axes);
    }
};
#endif
struct Range {
    uintptr_t lo{}, hi{};
    bool hits(Range b) const { return lo < b.hi && b.lo < hi; }
};
template<class T> Range range(const T* p, uint64_t n) {
    return {uintptr_t(p),uintptr_t(p)+n*sizeof(T)};
}
uint16_t bf16(float x) {
    const auto bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
}
// The simulator keeps only channel zero, but RHT operates on the whole head.
template<class Plane>
bool exchange_channel(Plane& plane, unsigned row, float& value, bool load, bool rotate) {
    std::array<float,head_dim> head{};
    if constexpr (std::is_same_v<Plane,Bf16Plane>) {
        if (load) value = quant::from_bf16(plane.data[row][0]);
        else plane.data[row][0] = bf16(value);
    } else {
        if (load) {
            if (!plane.load_rotated(row,head.data())) return false;
            if (rotate) quant::rht_kv::inverse<head_dim>(head.data());
            value = head.front();
        } else {
            head.front() = value;
            if (rotate) quant::rht_kv::rotate<head_dim>(head.data());
            if (!quant::rht_kv::quantize<head_dim>(head.data(),plane.data[row],plane.scale[row]))
                return false;
        }
    }
    return std::isfinite(value);
}
#if !defined(__CUDACC__) && !defined(HDLAB_HAS_CUDA)
bool host_upload(void* dst, const void* src, uint64_t bytes, void*) {
    std::memcpy(dst,src,bytes);
    return true;
}
#endif
} // namespace

struct Driver::Impl {
    explicit Impl(DriverOptions opt) : options(opt) {}
    DriverOptions options;
#if HDLAB_ENABLE_QUANT_FITQ10
    std::unique_ptr<Live> live_model;
#else
    static constexpr bool live_model = false;
#endif
    PleConstants constants{};
    GroupC group{};
    ArenaConfigC config{};
    StaticArena arena;
    std::unique_ptr<Descriptor> desc;
    uint64_t submitted{}, available{}, measured_init{}, measured_serve{};
    uint32_t rows{}, sources{}, verify_count{};
    Counters stats{};
    // These arrays have fixed extents after bind. Keep private types (in
    // particular Slot with its nested vectors) out of CUDA 13's C++20
    // vector relocation and std::destroy_at instantiations.
    std::unique_ptr<Slot[]> slot_storage;
    std::span<Slot> slots;
    std::unique_ptr<State[]> states;
    std::vector<uint64_t> state_generation;
    std::unique_ptr<Transaction[]> tx;
    std::vector<PageLease> pages, reserved;
    bool has_page_updates{};
    const std::vector<PageLease>& active_leases() const {
        return has_page_updates ? reserved : pages;
    }
    std::vector<int32_t> page_ids, journal_ids;
    std::vector<Cell> kv, journal;
    std::vector<SlotRecord> sr;
    std::vector<RowRecord> rr;
    std::vector<ResidentMap> maps;
    std::vector<PageRef> additions;
    std::vector<PageCopy> copies;
    StagingRing staging;
    std::array<std::vector<std::byte>,4> banks;
    std::vector<float> logits;
    std::vector<Candidate> candidates;
    std::vector<uint32_t> counts;
    std::vector<Logprob> top;
    std::vector<VerifyNode> nodes;
    std::vector<TargetDraw> draws;
    std::vector<uint32_t> path;
    std::unique_ptr<State*[]> shadows;
    std::unique_ptr<State[]> ordinary;
    std::unique_ptr<Activation[]> active;
    std::unique_ptr<JournalRow[]> verify_log;
    std::vector<float> tree_layer, dbuf;
    std::array<float,hidden> combined{};
    std::vector<PleRows> ple_ids_by_row;
    std::vector<PleProjection> projected;
    std::vector<uint64_t> unique_ids;
    std::vector<float> gathered, decoded;
    std::thread gather_thread;
    enum Gather : unsigned { Waiting, GatherRows, Available, Close };
    std::atomic<unsigned> gather_state{Waiting};
    const StepPlanC* gather_step{};
    bool gathered_ok{}, ready{};
    void run_gather();
    bool gather(const StepPlanC&);
    bool wait_ple();
    bool forward(const StepPlanC&, unsigned);
#if HDLAB_ENABLE_QUANT_FITQ10
    bool forward_live(const StepPlanC&);
    DeviceBuffer proposal_storage;
    DraftProposal* d_slot_proposals{};
    bool exact_verify{};
#endif
    void replay(const SlotStepDescC&, unsigned);
    std::unique_ptr<MtpState[]> mtp, tmp_mtp;
    std::vector<int64_t> delta, tmp_delta;
    std::vector<std::byte> enc_ws, draft_ws;
    std::vector<uint16_t> embeddings;
    std::vector<int32_t> positions, history, proposal;
    std::unique_ptr<VisionAdapterIface> encoder;
    std::unique_ptr<DrafterAdapterIface> drafter;
#if HDLAB_ENABLE_DRAFTER
    drafter::BlockTapDrafter* client{};
    std::unique_ptr<drafter::SuffixDrafter[]> floors;
    TapBuffer tap{};
    bool capture_tap{};
    std::array<float,6> confidence{};
    LeaseIdentity tap_owner{};
    uint64_t tap_cut{};
    std::vector<uint16_t> activations;
#if HDLAB_ENABLE_QUANT_FITQ10
    std::vector<DSparkIngestSlot> ingest_slots;
    DSparkProposalKey queued{};
    bool proposal_hit{}, proposal_failed{};
    bool device_chained{};
    bool drain_proposal(bool collect = false) {
        proposal_hit = false;
        const auto previous = queued.take();
        if (!previous.epoch) return !proposal_failed;
        static_assert(Live::proposal_capacity <= std::tuple_size_v<decltype(confidence)>);
        const auto n = std::min<size_t>(proposal.size(),Live::proposal_capacity);
        const bool ok = collect ? live_model->collect_dspark({proposal.data(),n},{confidence.data(),n})
                                : live_model->finish();
        if (!ok) proposal_failed = true;
        return !proposal_failed;
    }
#endif
#endif
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    struct DeviceSample {
        float gates[6], value, combined[hidden];
        Cell selected[(strict_index_top_k+1)*pool_ratio];
        SampleInput input;
        SampleBuffers buffers;
        SampleOutput result;
        SampleStatus code;
        alignas(8) float scores[vocab];
        uint32_t penalties[vocab], mask[vocab/32];
        Candidate scratch[vocab];
        Logprob top[vocab];
    };
    // Batched sparse projection of the same journal used by host replay.
    struct VerifyLayer {
        float base{}, shadow{}, tree[verify_rows]{}, out[verify_rows]{};
        float q[verify_rows]{}, k[verify_rows]{}, v[verify_rows]{};
        float decay[verify_rows]{}, beta[verify_rows]{};
        uint32_t parent[verify_rows]{};
    };
    VerifyLayer* device_layer{};
    DeviceSample* device{};
#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
    const float** d_logits_ptrs{};
    SampleOutput *d_batch_out{}, *h_batch_out{};
    SampleStatus* h_batch_code{};
    Logprob* h_batch_top{};
    // Mapped cold inputs avoid a vocab-sized device allocation per slot.
    struct History {
        uint32_t counts[vocab], mask[vocab/32];
    };
    size_t max_draws{};
    struct DrawLayout {
        size_t codes, tops, bytes;
        static size_t aligned(size_t n, size_t a) { return (n+a-1)&~(a-1); }
        DrawLayout(size_t n, size_t k)
            : codes(aligned(n*sizeof(SampleOutput),alignof(SampleStatus))),
              tops(aligned(codes+n*sizeof(SampleStatus),alignof(Logprob))),
              bytes(aligned(tops+n*k*sizeof(Logprob),alignof(History))) {}
    };
    History *host_history{}, *mapped_history{};
    bool parallel_batch(const StepPlanC&);
    std::vector<unsigned> batch_index;
    bool sample_batch(const StepPlanC&);
#ifdef HDLAB_DEVICE_CHAIN
    ds::Ring *local{}, *mapped{}, *shared{}, *shared_device{};
    unsigned *host_bad_ple{}, *device_bad_ple{};
    uint64_t issued{}, streamed{};
    ds::Entry* result{};
    ds::Scratch* scratch() const {
        return reinterpret_cast<ds::Scratch*>(device->scores);
    }
    bool relaxed{}, direct{}, ahead{}, use_chain{}, used_uva{};
    ple_async::Table table;
    struct Bank {
        cudaEvent_t done{};
        float* host{};
    } banks_ple[2];
    unsigned next_bank{};
    PleRows cached_ids[verify_rows]{};
    unsigned cached_rows{};
    void bind_chain();
    bool eligible(const StepPlanC&) const;
    bool sample_chain(const StepPlanC&);
    bool schedule_ple(const StepPlanC&);
    void prefetch(Tail,uint64_t,int32_t,std::span<const int32_t>);
#endif
#endif
    uint8_t* moe_storage{};
    float *device_dbuf{}, *device_router{};
    Route* device_routes{};
    void prefer_l2() {
        int limit = 0, window = 0;
        if (cudaDeviceGetAttribute(&limit,cudaDevAttrMaxPersistingL2CacheSize,device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&window,cudaDevAttrMaxAccessPolicyWindowSize,device_id) != cudaSuccess ||
            limit <= 0 || window <= 0) return;
        const auto size = std::min<uint64_t>(desc->l2_window_bytes,std::min(limit,window));
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = moe_storage;
        attr.accessPolicyWindow.num_bytes = size;
        attr.accessPolicyWindow.hitRatio = 1.f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        // This hint is optional on devices with no persisting L2 partition.
        if (cudaStreamSetAttribute(stream,cudaStreamAttributeAccessPolicyWindow,&attr) != cudaSuccess)
            cudaGetLastError();
    }
    Cell selected[(strict_index_top_k+1)*pool_ratio]{};
    void* managed_tiles{};
    void* managed_encoder{};
    cudaError_t fault{cudaSuccess};
    bool gpu(cudaError_t result) {
        if (result != cudaSuccess) fault = result;
        return result == cudaSuccess;
    }
    PinnedStage pinned_main;
    std::vector<uint32_t> cached_mask;
    bool cached_mask_valid{};
    bool upload_device_mask(const uint32_t* host_mask, size_t pinned_offset) {
        static_assert(vocab % 32 == 0 && sizeof(device->mask) == (vocab / 32) * sizeof(uint32_t));
        constexpr size_t bytes = sizeof(device->mask);
        if (cached_mask_valid && std::memcmp(cached_mask.data(), host_mask, bytes) == 0)
            return true;
        auto* dst_stage = static_cast<uint8_t*>(pinned_main.data) + pinned_offset;
        std::memcpy(dst_stage, host_mask, bytes);
        if (!gpu(cudaMemcpyAsync(device->mask, dst_stage, bytes, cudaMemcpyHostToDevice, stream))) {
            cached_mask_valid = false;
            return false;
        }
        std::memcpy(cached_mask.data(), host_mask, bytes);
        cached_mask_valid = true;
        return true;
    }
    bool upload(void* dst, const void* src, size_t bytes) {
        return gpu(pinned_main.transfer(dst,src,bytes,cudaMemcpyHostToDevice,stream));
    }
    bool read(void* dst, const void* src, size_t bytes) {
        return gpu(pinned_main.transfer(dst,src,bytes,cudaMemcpyDeviceToHost,stream));
    }
    bool upload_column(float* dst,const float* partial) {
        static_assert(top_k*sizeof(float) <= PinnedStage::capacity);
        std::memcpy(pinned_main.data,partial,top_k*sizeof(float));
        return gpu(cudaMemcpy2DAsync(dst,hidden*sizeof(float),pinned_main.data,sizeof(float),
                                     sizeof(float),top_k,cudaMemcpyHostToDevice,stream)) &&
               gpu(timetable::sync(stream));
    }
    unsigned ple_rows() const { return live_model ? config.bucket_rows : rows; }
    static bool is_dense_ple_plan(const StepPlanC& p) {
        // Validation orders slots and restricts writes to a prefix per slot.
        // Mirror forward_live and Live::add, including trailing masked rows.
        if (p.num_slots <= 1) return true;
        unsigned n = 0;
        for (unsigned i = 0; i < p.num_slots; ++i) {
            const auto& d = p.slots[i];
            for (unsigned r = d.row_start; r < d.row_start+d.row_count && p.rows[r].write_mask; ++r)
                if (r != n++) return false;
        }
        return true;
    }
    float* ple_destination(const StepPlanC& p) const {
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model && is_dense_ple_plan(p)) return live_model->dense_ple();
        // A masked prefill may exceed the decode bucket. Gather its active
        // rows from the mapped host lease, which lives through the step fence.
        if (live_model && p.num_rows > config.bucket_rows) return mapped_ple;
#else
        (void)p;
#endif
        return device_ple;
    }
    bool upload_ple(float* dst,size_t count) {
        constexpr size_t chunk = PinnedStage::capacity/sizeof(float);
        for (size_t i = 0; i < count; i += chunk) {
            const auto bytes = sizeof(float)*std::min(count-i,chunk);
            if (cudaMemcpyAsync(dst+i,pinned_ple+i,bytes,cudaMemcpyHostToDevice,
                                ple_stream) != cudaSuccess) return false;
        }
        return cudaEventRecord(ple_event,ple_stream) == cudaSuccess;
    }
    int device_id{};
    std::unique_ptr<timetable::Events> timing;
    cudaStream_t stream{}, ple_stream{};
    cudaEvent_t ple_event{};
    float *pinned_ple{}, *mapped_ple{}, *device_ple{};
    size_t pinned_ple_bytes{};
    PleProjection* device_projection{};
    void* staging_device[2]{};
#endif
    std::byte* shm{};
    uint64_t extent{}, next_op{};
    OffloadC transfer{};
    TransferIdC op{};
    std::vector<PageRefC> transfer_pages;
    enum Io : unsigned { Starting, Idle, Ready, Working, Done, Stop };
    std::atomic<unsigned> io{Starting};
    std::atomic<bool> canceled{};
    std::thread worker;
    bool io_ok{};
    State restored{};
    std::unique_ptr<MtpState> restored_mtp;
    std::unique_ptr<int64_t> restored_delta;

    bool owns(const GroupC& g) const { return g.id == group.id && g.generation == group.generation; }
    bool sealed() const { return arena.state() == StaticArena::State::Sealed; }
    bool pending(unsigned id) const { return op.op_id && transfer.slot_id == id; }
    bool bind();
    uint32_t prepare(const StepPlanC&, StepResultC&);
    bool stage(const StepPlanC&);
    bool prepare_images(const StepPlanC&);
    bool sample(const StepPlanC&, unsigned row, float last, uint64_t offset, SampleOutput&);
    bool execute(const StepPlanC&, unsigned i, StepResultC&);
    bool propose(const StepPlanC&, unsigned i, StepResultC&);
    void commit(const StepPlanC&, unsigned i);
    bool bundle();
    bool bundle_vram();
    std::vector<QwenVramStateHeader> synthetic_headers;
    std::vector<State> synthetic_states;
    std::vector<MtpState> synthetic_mtp;
    std::vector<std::byte> draft_image, synthetic_draft;
    void run_io();
    ~Impl() {
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
        drain_proposal();
#endif
        if (gather_thread.joinable()) {
            gather_state = Close;
            gather_state.notify_one();
            gather_thread.join();
        }
        if (worker.joinable()) {
            canceled = true;
            unsigned state = io.load();
            while (state == Working || state == Ready) {
                io.wait(state);
                state = io.load();
            }
            io = Stop;
            io.notify_one();
            worker.join();
        }
#ifdef HDLAB_DEVICE_CHAIN
        // A speculative upload may outlive the last collected proposal.
        if (ple_stream && (ahead || direct)) cudaStreamSynchronize(ple_stream);
        // Unregister borrowed RamShard mappings before live_model unmaps them.
        table.reset();
        if (shared_device) cudaHostUnregister(shared);
        if (shared) munmap(shared,sizeof(ds::Ring));
        if (local) cudaFreeHost(local);
        if (host_bad_ple) cudaFreeHost(host_bad_ple);
        for (auto& bank : banks_ple) {
            if (bank.done) cudaEventDestroy(bank.done);
            if (bank.host) cudaFreeHost(bank.host);
        }
#endif
        if (shm) munmap(shm,extent);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        for (auto p : staging_device) if (p) cudaFree(p);
        if (managed_tiles) cudaFree(managed_tiles);
        if (managed_encoder) cudaFree(managed_encoder);
        if (device_layer) cudaFree(device_layer);
        if (moe_storage) cudaFree(moe_storage);
#if HDLAB_ENABLE_QUANT_FITQ10
        if (d_logits_ptrs) cudaFree(d_logits_ptrs);
        if (d_batch_out) cudaFree(d_batch_out);
        if (h_batch_out) cudaFreeHost(h_batch_out);
#endif
        if (device) cudaFree(device);
        if (ple_stream) cudaStreamDestroy(ple_stream);
        if (ple_event) cudaEventDestroy(ple_event);
        if (pinned_ple) cudaFreeHost(pinned_ple);
        if (device_ple) cudaFree(device_ple);
        if (device_projection) cudaFree(device_projection);
        if (stream) cudaStreamDestroy(stream);
#endif
    }
};

bool model_name(std::string_view name) {
#ifdef HDLAB_MODEL_QWEN4_35B
    return name == "qwen4-35b-a3b" || name == "qwen4_35b" || name == "qwen4-35b";
#else
    return name == "qwen38-fn" || name == "qwen38_fn" || name == "Qwen3.8-FN" ||
           name == "Qwen3.8-Flash-Next" || name == "qwen38-fn-uncensored-4.50bpw" ||
           name == "qwen4_exp";
#endif
}

bool configure(const abi::ManifestSpec& s, DriverOptions& o) {
#ifdef HDLAB_MODEL_QWEN4_35B
    if (s.drafter_mode != "off") return false;
#endif
    if (s.validate_sm80().code || s.ple_table != "int8row" || s.mock ||
        (s.fast_math && s.exec_mode != "fast" && s.exec_mode != "Fast") ||
        (!s.vision_enabled && !s.vision_path.empty()) ||
        (s.vision_enabled && !(features&1))) return false;
    if (s.drafter_mode == "off") o.manifest_draft = 0;
    else if (s.drafter_mode == "suffix") o.manifest_draft = 1;
    else if (s.drafter_mode == "external-mtp") o.manifest_draft = 4;
    else if (s.drafter_mode == "block-tap" && (o.drafter || !s.drafter_path.empty() ||
             (s.checkpoint_dir.empty() && s.synthetic_fallback))) o.manifest_draft = 8;
    else return false;
    if ((o.manifest_draft && !(features&(uint64_t(o.manifest_draft)<<1))) ||
        (o.manifest_draft < 4 && !s.drafter_path.empty()) ||
        (s.checkpoint_dir.empty() && (!s.ple_table_path.empty() || !s.vision_path.empty() ||
            !s.drafter_path.empty() || (o.manifest_draft == 4 && !o.drafter) ||
            (s.vision_enabled && !o.encoder)))) return false;
    o.manifest_vision = s.vision_enabled;
    o.bf16_state = s.linear_state_dtype == "bf16";
    if (!model_name(s.model) || s.cp_kv_degree != 1 || s.attn_kv_shard_mode != "tp_sharded")
        return false;
    if (s.exec_mode == "strict" || s.exec_mode == "Strict") o.exec_mode = ExecMode::Strict;
    else if (s.exec_mode == "fast" || s.exec_mode == "Fast") o.exec_mode = ExecMode::Fast;
    else return false;
    auto format = [](std::string name, bool draft) {
        for (char& c : name) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
        if (!draft && (name == "rht_int8_k" || name == "rhtint8k" || name == "qsa_rht_int8_256_k"))
            return KvFormat::RhtInt8K;
        if (name == "rht_int8" || name == "rht_int8_kv" || name == "rhtint8kv" ||
            name == (draft ? "draft_rht_int8_128_kv" : "qsa_rht_int8_256_kv") ||
            (!draft && name == "qsa_rht_int8_256")) return KvFormat::RhtInt8Kv;
        if (name == "bf16") return KvFormat::Bf16;
        return KvFormat::RhtInt8Latent; // unsupported by this model
    };
    o.checkpoint_dir = s.checkpoint_dir;
    o.ple_table_path = s.ple_table_path;
    o.drafter_path = s.drafter_path;
    o.vision_path = s.vision_path;
    o.available_bytes = s.available_bytes;
    o.synthetic_fallback = s.synthetic_fallback;
    o.kv_format = format(s.kv_format,false);
    o.draft_kv_format = format(s.draft_kv_format,true);
    o.v_rot_enabled = s.v_rot_enabled;
    o.sign_mask_version = s.sign_mask_version;
    o.draft_window_cap = s.draft_window_cap;
    o.draft_sink_tokens = s.draft_sink_tokens;
    o.draft_kv_offload = s.draft_kv_offload;
    o.dspark_skip_multi_ingest = s.dspark_skip_multi_ingest;
    o.from_manifest = true;
    return valid_policy(o.policy());
}

Driver::Driver(DriverOptions options) : options_(options) {}
Driver::~Driver() = default;
const Descriptor* Driver::descriptor() const { return impl_ ? impl_->desc.get() : nullptr; }
Counters Driver::counters() const { return impl_ ? impl_->stats : Counters{}; }

#if defined(HDLAB_QWEN38_SCALED_TEST) && HDLAB_ENABLE_QUANT_FITQ10
void Driver::trace(std::span<TraceRow> out) { impl_->live_model->trace = out; }
#endif
StatusC Driver::probe(const OpenC& o, GroupC& g, ProbeC& out) {
    timetable::Span trace_span("cb_manifest_open","kind=probe");
    if (impl_ || o.generation <= last_generation_) return status(5);
    if (o.device_count != 1 || !array(o.device_ids,1,1) || *o.device_ids < 0 ||
        !out.device_capacity || !records(out.devices,out.device_capacity,4)) return status(1);
    if (o.required_features & ~features) return status(2);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    const char* loading = std::getenv("CUDA_MODULE_LOADING");
    if (!loading || std::strcmp(loading,"EAGER") != 0)
        return status(1,"Qwen requires CUDA_MODULE_LOADING=EAGER before CUDA initialization");
#endif
    auto p = std::make_unique<Impl>(options_);
    auto& opt = p->options;
    if (!opt.from_manifest && (o.manifest_fd != -1 || o.manifest_bytes)) {
        abi::ManifestSpec spec;
        auto result = abi::detail::read_manifest(o,spec);
        if (result.code) return result;
#ifdef HDLAB_MODEL_QWEN4_35B
        if (spec.model.empty()) spec.model = "qwen4-35b-a3b";
#else
        if (spec.model.empty()) spec.model = "qwen38-fn";
#endif
        if (!configure(spec,opt)) return status(2,"unsupported Qwen manifest (requires int8row PLE and compatible vision/drafter settings)");
    }
    if (!valid_policy(opt.policy())) return status(2,"unsupported Qwen KV policy");
    if (!opt.synthetic_fallback && opt.checkpoint_dir.empty())
        return status(1,"Qwen checkpoint_dir is required");
    if (!opt.checkpoint_dir.empty()) {
#if HDLAB_ENABLE_QUANT_FITQ10
        try {
            p->live_model = std::make_unique<Live>(opt.dspark_skip_multi_ingest);
            p->live_model->open(opt);
            opt.table = p->live_model.get();
            p->constants = p->live_model->constants;
        } catch (const std::exception& e) {
            return status(7,e.what());
        }
#else
        return status(2,"FITQ support unavailable");
#endif
    }
    auto device = record<DeviceC>();
    device.device_id = *o.device_ids;
    device.total_bytes = 80*gib;
    device.available_bytes = std::min(device.total_bytes,opt.available_bytes ? opt.available_bytes : opt.available);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    cudaDeviceProp prop{};
    size_t free_bytes, total;
    if (cudaSetDevice(*o.device_ids) != cudaSuccess ||
        cudaGetDeviceProperties(&prop,*o.device_ids) != cudaSuccess ||
        cudaMemGetInfo(&free_bytes,&total) != cudaSuccess) return status(10);
    if (prop.major < 8) return status(2,"qwen38_fn requires NVIDIA Ampere (SM 8.0) or newer");
    device.sm_count = prop.multiProcessorCount;
    device.total_bytes = total;
    const uint64_t budget = opt.available_bytes ? opt.available_bytes : uint64_t(total);
    device.available_bytes = std::min(budget,uint64_t(free_bytes));
#endif
    p->available = device.available_bytes;
    if (o.bundle_bytes) {
        struct stat st{};
        if (o.bundle_fd < 0 || fstat(o.bundle_fd,&st) || st.st_size < 0 ||
            o.bundle_bytes > uint64_t(st.st_size)) return status(7);
        auto base = mmap(nullptr,o.bundle_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,o.bundle_fd,0);
        if (base == MAP_FAILED) return status(7);
        p->shm = static_cast<std::byte*>(base);
        p->extent = o.bundle_bytes;
#ifdef HDLAB_DEVICE_CHAIN
        // Opt-in worker trailer. It cannot alias any validated offload extent.
        constexpr size_t bytes = sizeof(ds::Ring);
        const auto seals = fcntl(o.bundle_fd,F_GET_SEALS);
        if (opt.exec_mode == ExecMode::Fast && uint64_t(st.st_size)-o.bundle_bytes == bytes &&
            o.bundle_bytes%bytes == 0 && seals >= 0 && (seals&F_SEAL_SHRINK)) {
            void* trailer = mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,o.bundle_fd,o.bundle_bytes);
            if (trailer != MAP_FAILED) {
                auto* ring = static_cast<ds::Ring*>(trailer);
                if (ring->version == ds::magic && ring->generation == o.generation && !ring->consumed)
                    p->shared = ring;
                else munmap(trailer,bytes);
            }
        }
#endif
    } else if (o.bundle_fd != -1) return status(1);
    g.id = reinterpret_cast<uintptr_t>(p.get());
    g.generation = last_generation_ = o.generation;
    p->group = g;
    impl_ = std::move(p);
    out.feature_bits = features;
    out.device_count = 1;
    out.devices[0] = device;
    return status();
}

StatusC Driver::query(const GroupC& g, const ArenaConfigC& c, ModelCapsC& out) {
    timetable::Span trace_span("cb_arena_alloc","kind=query");
    if (!impl_ || !impl_->owns(g) || impl_->arena.state() > StaticArena::State::Planned)
        return status(5);
    if (!out.rank_capacity || !records(out.ranks,out.rank_capacity,4)) return status(1);
    if ((c.vision && !(features&1)) || (c.draft_mask & ~0x7Fu) ||
        (c.draft_mask && !(features&(uint64_t(c.draft_mask)<<1))))
        return status(2);
    auto& p = *impl_;
    const auto& opt = p.options;
    if (opt.from_manifest && (c.vision != opt.manifest_vision || c.draft_mask != opt.manifest_draft))
        return status(2,"arena vision/drafter differs from Qwen manifest");
    auto d = std::make_unique<Descriptor>();
    d->policy = opt.policy();
#if HDLAB_ENABLE_QUANT_FITQ10 && defined(HDLAB_QWEN38_FIXED_TILES)
    if (p.live_model) {
        if (const auto* spec = std::getenv("HDLAB_LORA_REGISTRY")) {
            try { d->adapters = lora::inspect(spec); }
            catch (const std::exception& e) { return status(1,e.what()); }
            catch (...) { return status(1,"invalid Qwen LoRA registry, config or weights"); }
        }
    }
#endif
    d->exec_mode = opt.exec_mode;
    d->bf16_state = opt.bf16_state;
#if defined(__FAST_MATH__) || (defined(__CUDA_FTZ) && __CUDA_FTZ) || (defined(HDLAB_FAST_FMAD) && HDLAB_FAST_FMAD)
    if (d->exec_mode == ExecMode::Strict) return status(2,"strict math unavailable");
    d->math_flags |= 2;
#endif
#ifdef HDLAB_QWEN38_HOST_TEST
    if (!p.live_model && c.draft_mask == 8) d->dspark = opt.synthetic_dspark;
#endif
    auto weights = opt.weights;
#if HDLAB_ENABLE_QUANT_FITQ10
    if (p.live_model && c.draft_mask == 8 && !opt.drafter) {
        const auto& ids = DSparkWeights::target_layer_ids;
        if (!p.live_model->has_dspark() || !opt.shared_lm_head || opt.block_size != 7 ||
            !std::equal(ids.begin(),ids.end(),opt.tap_layers.begin(),opt.tap_layers.end()) ||
            opt.tap_attn != TapAttnKind::FullAttention || !c.n_verify_cap ||
            !c.max_k || c.max_k > Live::proposal_capacity || c.bucket_rows < c.max_k+1 ||
            (c.logits_rows && c.logits_rows < c.max_k+1))
            return status(2,"missing or incompatible DSpark sidecar or verifier");
        d->dspark = true;
        const auto mode = p.live_model->tap_mode();
        weights.draft_policy = digest(&mode,sizeof(mode),weights.draft_policy);
    }
#endif
    if (c.draft_mask == 4 && !opt.draft_ids.empty())
        weights.draft_policy = digest(opt.draft_ids.data(),opt.draft_ids.size_bytes());
    if (c.draft_mask) {
        if (!(opt.confidence_threshold >= 0 && opt.confidence_threshold <= 1))
            return status(1);
        const uint32_t policy[] = {opt.token_recycling,
            std::bit_cast<uint32_t>(opt.confidence_threshold)};
        weights.draft_policy = digest(policy,sizeof(policy),weights.draft_policy);
    }
    if (c.draft_mask == 8) {
        const auto& taps = opt.tap_layers;
        if (taps.empty() || taps.size() > layers || !opt.block_size ||
            opt.tap_attn > TapAttnKind::SlidingAttention) return status(1);
        if (!opt.drafter && !opt.shared_lm_head &&
            !checked_add(weights.block_drafter,uint64_t(vocab)*(hidden+2),weights.block_drafter))
            return status(3);
        const uint32_t policy[] = {uint32_t(opt.tap_attn),opt.block_size,opt.shared_lm_head};
        weights.draft_policy = digest(policy,sizeof(policy),weights.draft_policy);
        weights.draft_policy = digest(taps.data(),taps.size()*sizeof(uint32_t),weights.draft_policy);
    }
    if (!d->build(c,g.generation,p.available,weights)) return status(3);
#if HDLAB_ENABLE_QUANT_FITQ10
    if (p.live_model) {
        if (c.draft_mask == 4 && (!p.live_model->has_mtp() || opt.drafter || c.max_k >= verify_rows))
            return status(2,"missing or incompatible Qwen MTP sidecar");
        if (std::max(c.chunk_tokens,c.bucket_rows) > 65535/top_k)
            return status(3,"FITQ routed queue capacity exceeded");
        weights.live_scratch = Live::scratch_bytes(c,*d);
        if (c.draft_mask == 4) weights.live_scratch += 2*d->plan.page_bytes;
    }
#endif
    std::unique_ptr<VisionAdapterIface> enc;
    std::unique_ptr<DrafterAdapterIface> draft;
    VisionAdapterIface* ve = nullptr;
    DrafterAdapterIface* da = nullptr;
#if HDLAB_ENABLE_VISION
    if (c.vision) {
        ve = opt.encoder;
        if (!ve) {
            enc = std::make_unique<vision::VisionEncoder>(vision::Recipe{
                c.max_vision_pixels,c.max_image_tiles,hidden,image_id});
            ve = enc.get();
        }
        if (!dynamic_cast<vision::VisionEncoder*>(ve) || !ve->cost().scratch_bytes) return status(2);
    }
#endif
#if HDLAB_ENABLE_DRAFTER
    if (c.draft_mask) {
        da = opt.drafter;
        if (!da) {
            if (c.draft_mask == 1) draft = std::make_unique<drafter::SuffixDrafter>();
#if HDLAB_ENABLE_QUANT_FITQ10
            if (c.draft_mask == 4 && p.live_model) {
                for (int32_t id : opt.draft_ids) if (uint32_t(id) >= vocab) return status(1);
                draft = std::make_unique<FitqMtp>(*p.live_model,opt);
            } else
#endif
            if (c.draft_mask == 4) {
                auto mt = std::make_unique<drafter::ExternalMtpDrafter>();
                if (!mt->bind_synthetic(hidden,vocab,opt.weights.mtp) ||
                    !mt->vocab64k(opt.draft_ids)) return status(2);
                draft = std::move(mt);
            }
            if (c.draft_mask == 8) {
                auto tap = std::make_unique<drafter::DFlash2TapClient>();
                drafter::TapConfig cfg{g.generation,opt.tap_id,d->request.separate_draft_kv,
                    weights.block_drafter,hidden,vocab,std::max(c.bucket_rows,c.chunk_tokens),
                    layers,opt.tap_layers,0,{opt.draft_window_cap,opt.draft_sink_tokens},
                    uint32_t(d->plan.leases)};
                if (!(d->dspark ? tap->bind_activations(std::move(cfg)) :
                                  tap->bind_synthetic(std::move(cfg)))) return status(2);
                draft = std::move(tap);
            }
            da = draft.get();
        }
        if (!da || uint32_t(da->strategy()) != c.draft_mask ||
            (c.draft_mask != 1 && !da->cost().weights) ||
            (c.draft_mask == 8 && (!dynamic_cast<drafter::DFlash2TapClient*>(da) ||
             da->cost().kv_bytes != d->request.separate_draft_kv ||
             !static_cast<drafter::DFlash2TapClient*>(da)->matches(
                {opt.draft_window_cap,opt.draft_sink_tokens},d->plan.leases)))) return status(2);
    }
#endif
    auto vision_cost = ve ? ve->cost() : CapabilityCost{};
    if (p.live_model && !opt.encoder) {
        vision_cost.weights = weights.vision;
        // The live tower is already included in Live::scratch_bytes.
        vision_cost.scratch_bytes = 0;
    }
    if (!d->build(c,g.generation,p.available,weights,vision_cost,
                  da ? da->cost() : CapabilityCost{}) || !p.arena.query(d->request) ||
        !d->caps(out,features)) return status(3);
    d->model.vision = ve;
    d->model.drafter = da;
    p.encoder = std::move(enc);
    p.drafter = std::move(draft);
    p.desc = std::move(d);
    p.config = c;
    return status();
}

bool Driver::Impl::bind() {
    rows = std::max(config.bucket_rows,config.chunk_tokens);
    const uint64_t n = desc->plan.leases;
    auto charge = [&](uint64_t bytes) {
        if (!checked_add(measured_serve,bytes,measured_serve) ||
            measured_serve > std::min(available,desc->plan.serve_peak-desc->rank.G))
            throw std::runtime_error("measured model allocations exceed device budget");
        measured_init = std::max(measured_init,measured_serve);
    };
    (void)charge;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    size_t free_bytes = 0, total = 0;
    if (!gpu(cudaMemGetInfo(&free_bytes,&total)) ||
        free_bytes < desc->plan.init_peak) return false;
#endif
    sources = qsa_layers+(config.draft_mask == 4);
    slot_storage = std::make_unique<Slot[]>(n);
    slots = {slot_storage.get(),n};
    states = std::make_unique<State[]>(n+desc->plan.shadows);
    tx = std::make_unique<Transaction[]>(n);
    ordinary = std::make_unique<State[]>(n);
    active = std::make_unique<Activation[]>(rows);
#if !defined(__CUDACC__) && !defined(HDLAB_HAS_CUDA)
    dbuf.resize(desc->dbuf_bytes/sizeof(float));
#endif
    ple_ids_by_row.resize(rows);
    projected.resize(rows);
#if !defined(__CUDACC__) && !defined(HDLAB_HAS_CUDA)
    gathered.resize(uint64_t(rows)*hidden);
#endif
    if (options.table) {
        unique_ids.resize(uint64_t(rows)*16);
        decoded.resize(uint64_t(rows)*hidden);
    }
    state_generation.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& s = slots[i];
        s.state = &states[i];
        s.map.reserve(std::min<uint64_t>(config.pages,context/page_tokens));
        s.counts.resize(vocab);
    }
    pages.resize(config.pages);
    reserved.resize(config.pages);
    page_ids.resize(config.pages*page_tokens);
    if (!live_model) {
        kv.resize(page_ids.size()*sources);
        journal.resize(uint64_t(rows)*sources);
    }
    journal_ids.resize(rows);
    sr.resize(n);
    rr.resize(rows);
    maps.resize(n);
    additions.resize(rows);
    copies.resize(rows);
    counts.resize(vocab);
    top.resize(config.logprobs_k);
    logits.resize(vocab);
    candidates.resize(vocab);
    if (config.draft_mask) {
        proposal.resize(config.max_k);
        if (!desc->dspark) history.resize(context);
        if (config.n_verify_cap) {
            nodes.resize(rows);
            path.resize(rows);
            draws.resize(rows);
            shadows = std::make_unique<State*[]>(desc->plan.shadows);
            for (size_t i = 0; i < desc->plan.shadows; ++i) shadows[i] = &states[n+i];
            const auto count = std::min<uint64_t>(config.bucket_rows,verify_rows*desc->plan.shadows);
            verify_log = std::make_unique<JournalRow[]>(count);
            tree_layer.resize(verify_rows);
        }
        if (config.draft_mask == 4 && !live_model) {
            mtp = std::make_unique<MtpState[]>(n);
            restored_mtp = std::make_unique<MtpState>();
            tmp_mtp = std::make_unique<MtpState[]>(n);
        }
#if HDLAB_ENABLE_DRAFTER
        if (config.draft_mask == 8) {
            client = dynamic_cast<drafter::DFlash2TapClient*>(desc->model.drafter);
            if (!live_model || !desc->dspark)
                activations.resize(uint64_t(rows)*hidden*options.tap_layers.size());
#if HDLAB_ENABLE_QUANT_FITQ10
            if (desc->dspark) ingest_slots.resize(n);
#endif
        }
        if (!desc->dspark) floors = std::make_unique<drafter::SuffixDrafter[]>(n);
        DrafterConfig cfg{};
        cfg.block_size = config.max_k;
        cfg.token_recycling = options.token_recycling;
        if (floors) for (size_t i = 0; i < n; ++i) if (!floors[i].init(cfg,{})) return false;
        if (client) {
            cfg.tap_layers = options.tap_layers;
            cfg.tap_attn = options.tap_attn;
            cfg.block_size = options.block_size;
            cfg.shared_lm_head = options.shared_lm_head;
        }
        cfg.confidence_threshold = options.confidence_threshold;
        const auto scratch = desc->model.drafter->cost().scratch_bytes;
        if (client && scratch < client->tap_bytes()) return false;
        if (!desc->dspark) draft_ws.resize(scratch-(client ? client->tap_bytes() : 0));
        if (!desc->model.drafter->init(cfg,{draft_ws.data(),draft_ws.size(),nullptr})) return false;
        if (client) charge(client->allocated_device_bytes());
#endif
    }
    if (config.vision) {
        delta.resize(n);
        restored_delta = std::make_unique<int64_t>();
        tmp_delta.resize(n);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (!live_model || options.encoder) {
            if (!gpu(cudaMallocManaged(&managed_tiles,6144ULL*std::min(rows,config.max_image_tiles))) ||
                !gpu(cudaMallocManaged(&managed_encoder,desc->model.vision->cost().scratch_bytes))) return false;
            charge(6144ULL*std::min(rows,config.max_image_tiles)+desc->model.vision->cost().scratch_bytes);
        }
#else
        enc_ws.resize(desc->model.vision->cost().scratch_bytes);
#endif
        embeddings.resize(uint64_t(rows)*hidden);
        positions.resize(uint64_t(rows)*3);
    }
    std::array<StageBuffer,2> buffers;
    const auto size = desc->rank.input_bytes;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    if (!gpu(cudaGetDevice(&device_id)) || !gpu(configure_kernels())) return false;
#if HDLAB_ENABLE_VISION
    if (config.vision && !static_cast<vision::VisionEncoder*>(desc->model.vision)->configure_kernels())
        return false;
#endif
    static_assert(vocab % 32 == 0 && sizeof(device->mask) == (vocab / 32) * sizeof(uint32_t));
    cached_mask.assign(sizeof(device->mask) / sizeof(uint32_t), 0u);
    cached_mask_valid = false;
    if (!gpu(cudaStreamCreateWithFlags(&ple_stream,cudaStreamNonBlocking)) ||
        !gpu(cudaEventCreateWithFlags(&ple_event,cudaEventDisableTiming)) ||
        !gpu(pinned_main.allocate()) ||
        (pinned_ple_bytes = std::max<size_t>(PinnedStage::capacity,4ULL*rows*hidden), false) ||
        !gpu(cudaHostAlloc(reinterpret_cast<void**>(&pinned_ple),pinned_ple_bytes,cudaHostAllocMapped)) ||
        !gpu(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_ple),pinned_ple,0)) ||
        !gpu(cudaMalloc(&device_ple,4ULL*ple_rows()*hidden)) ||
        [&] {
            int low_prio = 0, high_prio = 0;
            return !gpu(cudaDeviceGetStreamPriorityRange(&low_prio,&high_prio)) ||
                   !gpu(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,high_prio));
        }() ||
        !gpu(cudaMalloc(&device,sizeof(DeviceSample))) ||
        !gpu(pinned_main.warmup(device,sizeof(DeviceSample),stream))) return false;
    charge(4ULL*ple_rows()*hidden+sizeof(DeviceSample));
    if (!live_model) {
        if (!gpu(cudaMalloc(&device_projection,rows*sizeof(PleProjection))) ||
            !gpu(cudaMalloc(&moe_storage,desc->l2_window_bytes)) ||
            !gpu(cudaMemsetAsync(moe_storage,0,desc->l2_window_bytes,stream))) return false;
        charge(rows*sizeof(PleProjection)+desc->l2_window_bytes);
        if (config.n_verify_cap) {
            if (!gpu(cudaMalloc(&device_layer,sizeof(VerifyLayer)))) return false;
            charge(sizeof(VerifyLayer));
        }
        device_dbuf = reinterpret_cast<float*>(moe_storage+uint64_t(rows)*(hidden+top_k*expert_width));
        device_router = device_dbuf+desc->dbuf_bytes/sizeof(float);
        device_routes = reinterpret_cast<Route*>(device_router+uint64_t(rows)*experts);
        prefer_l2();
        float partial[top_k]{};
        if (!upload_column(device_dbuf,partial) ||
            !read(partial,device_dbuf,sizeof(float))) return false;
    }
#endif
    for (unsigned i = 0; i < 2; ++i) {
        banks[i].resize(size);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (cudaMalloc(&staging_device[i],size) != cudaSuccess) return false;
        charge(size);
        buffers[i] = {banks[i].data(),staging_device[i],size};
#else
        banks[i+2].resize(size);
        buffers[i] = {banks[i].data(),banks[i+2].data(),size};
#endif
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    if (live_model) {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        max_draws = std::min<size_t>(config.bucket_rows,
            size_t(config.n_active)*(config.max_k+1)+config.n_pm);
        const size_t ptr_bytes = max_draws*(sizeof(SampleInput)+sizeof(SampleBuffers));
        const size_t result_bytes = DrawLayout(max_draws,config.logprobs_k).bytes;
        if (ptr_bytes + sizeof(device->mask) > PinnedStage::capacity) return false;
        charge(ptr_bytes+result_bytes);
        batch_index.resize(rows);
        if (!gpu(cudaMalloc(&d_logits_ptrs,ptr_bytes)) ||
            !gpu(cudaMalloc(&d_batch_out,result_bytes)) ||
            !gpu(cudaHostAlloc(reinterpret_cast<void**>(&h_batch_out),
                               result_bytes+max_draws*sizeof(History),cudaHostAllocMapped))) return false;
        host_history = reinterpret_cast<History*>(reinterpret_cast<char*>(h_batch_out)+result_bytes);
        if (!gpu(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_history),
                                          h_batch_out,0))) return false;
        mapped_history = reinterpret_cast<History*>(reinterpret_cast<char*>(mapped_history)+result_bytes);
        if (timetable::use_events()) {
            timing = std::make_unique<timetable::Events>();
            if (!timing->init()) return false;
        }
        live_model->bind(*desc,config,stream);
#ifdef HDLAB_DEVICE_CHAIN
        if (desc->exec_mode == ExecMode::Fast) bind_chain();
#endif
#else
        live_model->bind(*desc,config,nullptr);
#endif
        charge(live_model->allocated_bytes());
        if (desc->dspark) {
            static_assert(Live::proposal_capacity == 6);
            const char* exact = std::getenv("HDLAB_VERIFY_EXACT");
            exact_verify = exact && !std::strcmp(exact,"1");
            proposal_storage.allocate(n*Live::proposal_capacity*sizeof(DraftProposal));
            charge(proposal_storage.size);
            d_slot_proposals = reinterpret_cast<DraftProposal*>(proposal_storage.data);
        }
#if HDLAB_ENABLE_DRAFTER
        if (desc->dspark && !live_model->warmup_dspark(*client->ring(0))) return false;
#endif
    }
#endif
    transfer_pages.resize(pages.size()+256);
    draft_image.resize(desc->draft_bundle_bytes);
    if (!live_model) {
        synthetic_headers.resize(pages.size());
        synthetic_states.resize(pages.size());
        if (mtp) synthetic_mtp.resize(pages.size());
        const auto count = ceil_div(desc->model.bundle_state_bytes[0],desc->model.page_bytes);
        if (count <= pages.size())
            synthetic_draft.resize(pages.size()*ceil_div(draft_image.size(),count));
    }
    worker = std::thread(&Impl::run_io,this);
    io.wait(Starting);
    if (io != Idle) return false;
    gather_thread = std::thread(&Impl::run_gather,this);
    gather_state.wait(Waiting);
    if (gather_state != Available) return false;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    if (!gpu(cudaStreamWaitEvent(stream,ple_event,0)) || !gpu(timetable::sync(stream))) return false;
#endif
    if (live_model) {
        // resize() value-initializes slot vectors. Fault in both staging
        // banks too, after the temporary FITQ mappings have been released.
        for (auto& bank : banks) std::fill(bank.begin(),bank.end(),std::byte{});
    }
    return staging.bind(buffers,{uint32_t(n),rows,2,vocab});
}
StatusC Driver::init(const GroupC& g, const ArenaConfigC& c, uint64_t id, ArenaLayoutC& l) {
    timetable::Span trace_span("cb_arena_alloc","kind=bind");
    if (!impl_ || !impl_->owns(g) || !impl_->desc || id != impl_->desc->layout_id ||
        std::memcmp(&impl_->config,&c,sizeof(c)) ||
        impl_->arena.state() != StaticArena::State::Planned) return status(5);
    if (!l.rank_capacity || !records(l.ranks,l.rank_capacity,4) || !c.pages) return status(1);
    try {
        if (!impl_->arena.initialize(impl_->desc->request) || !impl_->bind()) {
            impl_.reset();
            return status(9,"arena bind failed");
        }
    } catch (const std::exception& e) {
        impl_.reset();
        return status(9,e.what());
    }
    return stats(g,l);
}
StatusC Driver::stats(const GroupC& g, ArenaLayoutC& l) {
    if (!impl_ || !impl_->owns(g) || (!impl_->sealed() &&
        impl_->arena.state() != StaticArena::State::Initialized)) return status(5);
    if (!l.rank_capacity || !records(l.ranks,l.rank_capacity,4)) return status(1);
    l.generation = g.generation;
    l.layout_id = impl_->desc->layout_id;
    l.collective_seq = 0;
    l.sealed = impl_->sealed();
    l.rank_count = 1;
    *l.ranks = impl_->desc->rank;
    return status();
}
StatusC Driver::seal(const GroupC& g) {
    timetable::Span trace_span("cb_arena_seal","kind=seal");
    if (!impl_ || !impl_->owns(g) || !impl_->desc || impl_->sealed()) return status(5);
    return impl_->arena.seal(impl_->measured_init,impl_->measured_serve) ? status() : status(14);
}
StatusC Driver::shutdown(const GroupC& g) {
    if (!impl_ || !impl_->owns(g)) return status(5);
    if (impl_->desc && impl_->desc->dspark) {
        const auto& s = impl_->stats;
        std::fprintf(stderr,"dspark_proposals=%llu dspark_proposed_tokens=%llu dspark_accepted_tokens=%llu"
                            " dspark_stale_slots=%llu dspark_ringless_restores=%llu\n",
            static_cast<unsigned long long>(s.dspark_proposals),
            static_cast<unsigned long long>(s.dspark_proposed_tokens),
            static_cast<unsigned long long>(s.dspark_accepted_tokens),
            static_cast<unsigned long long>(s.dspark_stale_slots),
            static_cast<unsigned long long>(s.dspark_ringless_restores));
    }
#if HDLAB_ENABLE_QUANT_FITQ10
#if HDLAB_ENABLE_DRAFTER
    impl_->queued = {};
    impl_->proposal_hit = false;
#endif
    if (impl_->live_model && impl_->desc && impl_->desc->dspark && !impl_->live_model->finish()) {
        impl_.reset();
        return status(10,"DSpark ingest failed at shutdown");
    }
#endif
    impl_.reset();
    return status();
}

uint32_t Driver::Impl::prepare(const StepPlanC& p, StepResultC& out) {
    has_page_updates = false;
    const bool verify = p.step_kind == 4, draft = p.step_kind == 3, control = !p.step_kind;
    if (desc->dspark && p.tap_enabled) return 2;
    if (p.step_kind > 4 || ((verify || draft) && (!p.draft_strategy ||
        p.draft_strategy != config.draft_mask)) || (p.draft_strategy &&
        p.draft_strategy != config.draft_mask) || (p.num_vision_spans &&
        (!config.vision || p.step_kind != 1)) || (p.tap_enabled &&
        (config.draft_mask != 8 || (p.step_kind != 1 && p.step_kind != 2))) ||
        (verify && !desc->plan.shadows)) return 2;
    if (!p.num_slots || (!control && p.num_slots > config.n_active+config.n_pm) ||
        p.num_rows != p.active_rows || p.active_rows > p.bucket_rows ||
        p.bucket_rows > (p.step_kind == 1 ? config.chunk_tokens : config.bucket_rows) ||
        (control && p.bucket_rows) || (!control && !p.num_rows) ||
        !records(p.slots,p.num_slots,slots.size()) || !records(p.rows,p.num_rows,rows) ||
        p.input_tokens_len != p.num_rows || !array(p.input_token_ids,p.input_tokens_len,rows) ||
        !array(p.tail_ids,p.tail_ids_len,2ULL*p.num_slots) ||
        !array(p.history,p.history_len,control ? config.chunk_tokens : 0) ||
        !array(p.stop_ids,p.stop_ids_len,vocab) ||
        !records(p.flat_page_ids,p.flat_page_ids_len,p.num_rows) ||
        !records(p.copies,p.num_copies,p.num_rows) ||
        !records(p.grammar_masks,p.num_grammar_masks,p.num_rows) ||
        !array(p.verify_words,p.verify_words_len,verify ? p.num_rows*ceil_div(config.max_k+1,32) : 0) ||
        !records(p.vision_spans,p.num_vision_spans,p.num_rows) ||
        !records(p.tap,p.tap_enabled,1)) return 1;
    if (out.capacity < p.num_slots || !records(out.results,out.capacity,UINT32_MAX) ||
        !records(out.tokens,out.token_capacity,UINT32_MAX) ||
        !records(out.topk,out.topk_capacity,UINT32_MAX)) return 3;
    for (unsigned i = 0; i < out.capacity; ++i) if (out.results[i].reserved) return 1;
    const Range writes[] = {range(&out,1),range(out.results,out.capacity),
                            range(out.tokens,out.token_capacity),range(out.topk,out.topk_capacity)};
    auto separate = [&](Range input) {
        for (auto w : writes) if (w.hits(input)) return false;
        return true;
    };
    for (unsigned i = 0; i < 4; ++i)
        for (unsigned j = 0; j < i; ++j) if (writes[i].hits(writes[j])) return 1;
    for (auto r : {range(&p,1),range(p.slots,p.num_slots),range(p.rows,p.num_rows),
        range(p.input_token_ids,p.num_rows),range(p.flat_page_ids,p.flat_page_ids_len),
        range(p.copies,p.num_copies),range(p.vision_spans,p.num_vision_spans),
        range(p.grammar_masks,p.num_grammar_masks),range(p.tail_ids,p.tail_ids_len),
        range(p.history,p.history_len),range(p.stop_ids,p.stop_ids_len),
        range(p.verify_words,p.verify_words_len),range(p.tap,p.tap_enabled)})
        if (!separate(r)) return 1;
    for (unsigned i = 0; i < p.num_grammar_masks; ++i) {
        const auto& b = p.grammar_masks[i];
        auto words = static_cast<const uint32_t*>(b.ptr);
        if (b.space || b.rank != HDLAB_NONE || b.lease || b.bytes != vocab/8 ||
            !array(words,vocab/32,vocab/32) || !separate(range(words,vocab/32))) return 1;
    }
    for (unsigned i = 0; i < p.num_vision_spans; ++i) {
        const auto& v = p.vision_spans[i];
        if (!abi::header(&v.data) || !abi::header(&v.positions)) return 1;
        for (auto b : {v.data,v.positions})
            if (!separate(range(static_cast<const std::byte*>(b.ptr),b.bytes))) return 1;
    }
    for (unsigned i = 0; i < p.stop_ids_len; ++i) if (uint32_t(p.stop_ids[i]) >= vocab) return 1;
    for (unsigned i = 0; i < p.num_rows; ++i) if (uint32_t(p.input_token_ids[i]) >= vocab) return 1;
    has_page_updates = p.flat_page_ids_len || p.num_copies;
    if (has_page_updates) {
        reserved = pages;
        auto reserve = [&](PageRefC ref) {
            if (ref.id >= pages.size() || !ref.generation || reserved[ref.id].refs || reserved[ref.id].reserved ||
                ref.generation <= pages[ref.id].generation) return false;
            reserved[ref.id] = {ref.generation,true,true,false,1,true};
            return true;
        };
        for (unsigned i = 0; i < p.flat_page_ids_len; ++i) {
            auto ref = p.flat_page_ids[i];
            if (!reserve(ref)) return 5;
            additions[i] = {ref.id,ref.generation};
        }
        for (unsigned i = 0; i < p.num_copies; ++i) {
            auto& c = p.copies[i];
            if (!abi::header(&c.src) || !abi::header(&c.dst) || c.reserved ||
                c.slot_index >= p.num_slots || draft || !reserve(c.dst)) return 1;
        }
    }
    const auto& leases = active_leases();
    uint32_t row = 0, tail = 0, page = 0, copy = 0, words = 0, seeds = 0, sampled = 0;
    uint64_t tokens = 0, logs = 0;
    uint32_t pm = 0, active = 0;
    verify_count = 0;
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        auto& a = d.sampler;
        if (!abi::header(&a) || d.slot_id >= slots.size() || d.state_slot_id >= slots.size() ||
            d.conv_state_slot != d.state_slot_id || !d.slot_generation || !d.state_generation ||
            !d.namespace_epoch || !d.cache_salt || d.role > 1 || (d.role && (!config.n_pm || draft || verify)) ||
            d.op > 3 || bool(d.op) != control || (!control && !d.row_count) ||
            d.row_start != row || d.token_offset != row || d.token_count != d.row_count ||
            !fits(row,d.row_count,p.num_rows) || d.ple_tail_start != tail || d.ple_tail_count > 2 ||
            !fits(tail,d.ple_tail_count,p.tail_ids_len) || d.page_start != page ||
            !fits(page,d.page_count,p.flat_page_ids_len) || !fits(a.stop_start,a.stop_count,p.stop_ids_len) ||
            !fits(a.history_start,a.history_count,p.history_len) ||
            ((d.op == 3) != bool(a.history_count)) || d.committed_pos > context ||
            d.valid_tail_tokens != (d.committed_pos ? 1+(d.committed_pos-1)%page_tokens : 0) ||
            (verify != bool(d.verify_kind)) || d.verify_kind > 2 || d.draft_k > config.max_k ||
            (desc->dspark && ((verify && d.verify_kind != 1) || (draft && d.row_count != 1))) ||
            (verify && config.draft_mask == 8 && d.draft_k > options.block_size) ||
            (!draft && verify != bool(d.draft_k)) || (p.step_kind == 2 && d.row_count != 1)) return 1;
        if (!control && (d.role ? ++pm > config.n_pm : ++active > config.n_active)) return 3;
        if (pending(d.slot_id)) return 4;
        if (control && (d.ple_tail_count || d.page_count || a.stop_count)) return 1;
        for (unsigned j = 0; j < i; ++j)
            if (p.slots[j].slot_id == d.slot_id || p.slots[j].state_slot_id == d.state_slot_id) return 5;
        auto& s = slots[d.slot_id];
        if (d.op == 1) {
            if (d.committed_pos || s.live || s.owner.slot_generation >= d.slot_generation ||
                state_generation[d.state_slot_id] >= d.state_generation) return 5;
            for (const auto& other : slots)
                if (other.live && other.owner.state_slot_id == d.state_slot_id) return 5;
        } else {
            if (!s.live || s.role != d.role || !same_owner(s.owner,identity(d)) || d.committed_pos != s.state->cut) return 5;
            if (d.op == 3) {
                if (a.history_start != seeds || !fits(s.seed,a.history_count,s.state->cut)) return 1;
                for (unsigned j = 0; j < a.history_count; ++j) {
                    const auto pos = s.seed+j;
                    if (p.history[seeds+j] != page_ids[s.map[pos/64].id*64+pos%64]) return 5;
                }
                seeds += a.history_count;
            }
            if (!control && (s.seed != s.state->cut || d.last_eos != s.state->tail.last_eos ||
                d.ple_ring_pos != s.state->cut%9 || d.indexer_ring_pos != s.state->cut%pool_ratio ||
                d.ple_tail_count != s.state->tail.count ||
                d.rollback_token_cursor != s.state->cut || d.state_restore_cursor != s.state->cut)) return 5;
            for (unsigned j = 0; j < d.ple_tail_count; ++j)
                if (uint32_t(p.tail_ids[tail+j]) != s.state->tail.ids[j]) return 5;
        }
        auto& t = tx[i];
        t = {};
        t.state = &ordinary[i];
        if (verify) {
            if (!shadows || ++verify_count > desc->plan.shadows || d.row_count != d.draft_k+1 ||
                d.row_count > verify_rows) return 3;
            t.state = shadows[i];
#if HDLAB_ENABLE_QUANT_FITQ10
            if (desc->dspark && a.temperature > 0 && !exact_verify &&
                s.proposal.matches(d,p.input_token_ids+row))
                t.proposals = d_slot_proposals+size_t(d.slot_id)*Live::proposal_capacity;
            else s.proposal.valid = false;
#endif
        }
        copy_state(*t.state, *s.state, bool(live_model));
        t.copy_start = copy;
        if (mtp) tmp_mtp[i] = mtp[d.slot_id];
        if (!delta.empty()) tmp_delta[i] = delta[d.slot_id];
        for (unsigned j = 0; j < p.num_copies; ++j) {
            const auto& c = p.copies[j];
            if (c.slot_index != i) continue;
            if (c.slot_generation != d.slot_generation || c.cache_salt != d.cache_salt) return 5;
            copies[copy++] = {i,c.page_index,c.valid_tokens,{c.src.id,c.src.generation},
                              {c.dst.id,c.dst.generation}};
            ++t.copies;
        }
        if (d.op == 1 && (d.ple_tail_count || d.ple_ring_pos || d.indexer_ring_pos ||
            d.rollback_token_cursor || d.state_restore_cursor)) return 1;
        const unsigned word_start = words;
        uint32_t writes_count = 0;
        for (unsigned j = 0; j < d.row_count; ++j) {
            const auto& r = p.rows[row+j];
            const auto guard = make_write_guard(identity(d),r.slot_generation,r.cache_salt,r.write_mask,verify);
            const unsigned slot = r.reserved & 0xffffu, milli = r.reserved >> 16;
            if (r.slot_index != i || (r.reserved && (!slot || !milli)) ||
                slot > desc->adapters.slots || milli > 2000 || r.token_index != row+j ||
                write_access(row+j,p.num_rows,&guard,&s.owner,true) == WriteAccess::Invalid ||
                r.position >= context || r.sample > 1 || r.stop_after > 1 ||
                (r.grammar_index != HDLAB_NONE && r.grammar_index >= p.num_grammar_masks) ||
                (!verify && (r.position != d.committed_pos+j || r.verify_word_count || r.verify_word_start)) ||
                (verify && (!r.write_mask || !r.sample)) || (draft && r.sample)) return 1;
            if (verify) {
                if (r.verify_word_count != ceil_div(d.row_count,32) || r.verify_word_start != words ||
                    !fits(words,r.verify_word_count,p.verify_words_len)) return 1;
                words += r.verify_word_count;
                nodes[row+j] = {r.parent_row,uint32_t(p.input_token_ids[row+j]),r.position,bool(r.stop_after)};
                writes_count = std::max(writes_count,uint32_t(r.position-d.committed_pos+1));
            } else if (r.write_mask && !draft) {
                if (writes_count++ != j) return 1;
            }
            if (r.sample && r.write_mask) {
                if ((!verify && j+1 != d.row_count) || !valid_sampler(a,config.logprobs_k)) return 1;
                // Ordinary recurrence writes in place. Reject impossible draws
                // before any slot in the batch can update its state.
                if (live_model && !verify && !r.stop_after) {
                    if (a.temperature > 0 && a.rng_offset == UINT64_MAX) return 8;
                    if (r.grammar_index != HDLAB_NONE) {
                        const auto* mask = static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr);
                        if (std::none_of(mask,mask+vocab/32,[](uint32_t w) { return w != 0; })) return 8;
                    }
                }
                ++tokens;
                ++sampled;
                logs += a.logprobs_k;
            }
            if (!live_model) rr[row+j] = {r.position,r.slot_generation,r.cache_salt,i,r.write_mask,r.sample,r.token_index};
        }
        if (verify && !validate_verify({VerifyKind(d.verify_kind),row,d.draft_k,d.committed_pos,
                {nodes.data()+row,d.row_count},{p.verify_words+word_start,words-word_start}})) return 1;
        if (draft) tokens += d.draft_k;
        maps[i] = {s.owner,s.state->cut,s.map};
        if (!control) {
            if (writes_count && s.state->cut%page_tokens && !t.copies) {
                const auto& tail_page = leases[s.map.back().id];
                if (tail_page.refs != 1 || !tail_page.writable) return 5;
            }
            const auto needed = ceil_div(s.state->cut+writes_count,page_tokens)-s.map.size();
            if (d.page_count < needed || (!verify && d.page_count != needed) ||
                !validate_delta({i,writes_count,uint32_t(d.page_count-needed),s.state->cut,identity(d),
                    {additions.data()+page,d.page_count},{copies.data()+t.copy_start,t.copies}},
                    maps[i],leases)) return 5;
        }
        if (!live_model) {
            auto& rec = sr[i];
            rec = {};
            rec.owner = identity(d);
            rec.committed_pos = d.committed_pos;
            rec.last_eos = d.last_eos;
            rec.row_start = row;
            rec.row_count = d.row_count;
            rec.page_start = page;
            rec.page_count = d.page_count;
            rec.copy_start = t.copy_start;
            rec.copy_count = t.copies;
            rec.tail_start = tail;
            rec.tail_count = d.ple_tail_count;
            rec.valid_tail_tokens = d.valid_tail_tokens;
            rec.conv_slot = d.conv_state_slot;
            rec.history_ring = d.ple_ring_pos;
            rec.index_ring = d.indexer_ring_pos;
            rec.rollback_token_cursor = d.rollback_token_cursor;
            rec.state_restore_cursor = d.state_restore_cursor;
            rec.rng_seed = a.rng_seed;
            rec.rng_offset = a.rng_offset;
            rec.grammar_state = a.grammar_state;
            rec.guard_state = a.lang_guard_state;
            rec.temperature = a.temperature;
            rec.top_p = a.top_p;
            rec.min_p = a.min_p;
            rec.repetition_penalty = a.repetition_penalty;
            rec.presence = a.presence_penalty;
            rec.frequency = a.frequency_penalty;
            rec.top_k = a.top_k;
            rec.logprobs_k = a.logprobs_k;
        }
        row += d.row_count;
        tail += d.ple_tail_count;
        page += d.page_count;
    }
    if (row != p.num_rows || page != p.flat_page_ids_len || words != p.verify_words_len ||
        tail != p.tail_ids_len || seeds != p.history_len || copy != p.num_copies ||
        p.num_grammar_masks > sampled) return 1;
    if (tokens > out.token_capacity || logs > out.topk_capacity ||
        (config.logits_rows && sampled > config.logits_rows)) return 3;
#if HDLAB_ENABLE_DRAFTER
    capture_tap = desc->dspark && !draft && !control;
    if (capture_tap && options.dspark_skip_multi_ingest && p.step_kind == 2 &&
        (p.num_slots > 1 || (p.num_slots == 1 &&
         client->ring(p.slots[0].slot_id)->committed() != p.slots[0].committed_pos)))
        capture_tap = false;
    if (p.tap_enabled) {
        const auto& b = *p.tap;
        if (p.num_slots != 1 || b.rank || b.layer_count != options.tap_layers.size() ||
            !array(b.layer_ids,b.layer_count,layers) || !separate(range(b.layer_ids,b.layer_count)) ||
            !fits(b.first_row,b.row_count,p.num_rows) || !client ||
            !client->lease(b.tap_id,group.generation,b.first_row,b.row_count,{b.layer_ids,b.layer_count},
                b.offset_bytes,b.capacity_bytes,tap)) return 1;
        for (unsigned j = 0; j < b.row_count; ++j) if (!p.rows[b.first_row+j].write_mask) return 1;
        tap_owner = {};
        capture_tap = client->depth(config.max_k) && desc->plan.shadows && config.bucket_rows > 1;
    }
#endif
    return 0;
}

bool Driver::Impl::stage(const StepPlanC& p) {
    // prepare already validates row guards, contiguous ranges, page deltas,
    // exclusive destinations and slot ownership. Live consumes none of the
    // packed ring bytes. Its own BatchRow upload is fenced by forward.
    if (live_model) return true;
    // StagingRing admits dense contiguous inputs. Branches use the validated
    // private node journal, and controls other than fresh binds are host-only.
    if (p.step_kind >= 3) return true;
    if (!p.step_kind) {
        for (unsigned i = 0; i < p.num_slots; ++i) if (p.slots[i].op != 1) return true;
    }
    for (unsigned r = 0; r < p.num_rows; ++r) if (!p.rows[r].write_mask) return true;
    StageInput input{p.step_epoch,StageKind(p.step_kind),p.bucket_rows,{sr.data(),p.num_slots},
        {rr.data(),p.num_rows},{p.input_token_ids,p.num_rows},{p.tail_ids,p.tail_ids_len},
        {additions.data(),p.flat_page_ids_len},{copies.data(),p.num_copies}};
    StageTicket ticket;
    if (!staging.stage(input,{maps.data(),p.num_slots},active_leases(),ticket)) return false;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    bool ok = staging.upload(ticket,[](void* dst,const void* src,uint64_t bytes,void* owner) {
        return static_cast<Impl*>(owner)->upload(dst,src,bytes);
    },this);
    if (!ok && fault == cudaSuccess) fault = cudaErrorUnknown;
#else
    bool ok = staging.upload(ticket,host_upload,nullptr);
#endif
    return staging.retire(ticket) && ok;
}

bool Driver::Impl::prepare_images(const StepPlanC& p) {
    if (p.step_kind != 1) return true;
    uint64_t placeholders = 0;
    for (unsigned j = 0; j < p.num_rows; ++j)
        if (uint32_t(p.input_token_ids[j]) == image_id) ++placeholders;
    if (!p.num_vision_spans) return !placeholders;
#if HDLAB_ENABLE_VISION
    auto& ve = *static_cast<vision::VisionEncoder*>(desc->model.vision);
    uint64_t total = 0, end = 0;
    for (unsigned i = 0; i < p.num_vision_spans; ++i) {
        auto& v = p.vision_spans[i];
        uint32_t n;
#if defined(HDLAB_DEVICE_CHAIN) && defined(HDLAB_QWEN38_FIXED_TILES)
        if (live_model && live_model->has_vision() && v.encoding!=p.vision_spans[0].encoding)
            return false;
        if (live_model && v.encoding==1 && live_model->has_vision()) {
            const uint64_t patches=uint64_t(v.grid_h)*v.grid_w;
            const auto offset=v.data.lease;
            n=v.token_count;
            if (!abi::header(&v) || v.hidden!=hidden || v.grid_t!=1 || !patches ||
                ((v.grid_h|v.grid_w)&1) || patches>4ull*vit::max_tokens ||
                patches/4>config.max_image_tiles || patches*256>config.max_vision_pixels ||
                !n || !fits(offset,n,patches/4) || v.slot_index>=p.num_slots || v.first_row<end ||
                v.data.space || v.data.rank!=HDLAB_NONE || !v.data.ptr || uintptr_t(v.data.ptr)%2 ||
                v.data.bytes!=patches*vit::patch*2 || !fits(uintptr_t(v.data.ptr),v.data.bytes,UINTPTR_MAX) ||
                v.positions.ptr || v.positions.bytes ||
                v.positions.space || v.positions.rank!=HDLAB_NONE || v.positions.lease) return false;
            const auto& d=p.slots[v.slot_index];
            if (v.first_row<d.row_start || !fits(v.first_row-d.row_start,n,d.row_count) ||
                (offset && v.first_row!=d.row_start) ||
                (offset+n<patches/4 && v.first_row+n!=d.row_start+d.row_count)) return false;
            if (!vit::coordinates(p.rows[v.first_row].position,tmp_delta[v.slot_index],
                                  unsigned(offset),n,v.grid_h,v.grid_w,v.rope_delta,
                                  positions.data()+3*v.first_row)) return false;
            for (unsigned j=v.first_row;j<v.first_row+n;++j)
                if (!p.rows[j].write_mask || uint32_t(p.input_token_ids[j])!=image_id) return false;
            total+=n;
            end=v.first_row+n;
            continue;
        }
#endif
        if ((live_model && v.encoding && !ve.bound_tower()) ||
            v.slot_index >= p.num_slots || v.first_row < end ||
            !ve.dimensions(v.grid_t,v.grid_h,v.grid_w,n) || n != v.token_count ||
            !fits(total,n,config.max_image_tiles) ||
            !fits(total,n,config.max_vision_pixels/vision::tile_pixels)) return false;
        total += n;
        const auto& d = p.slots[v.slot_index];
        if (v.first_row < d.row_start || !fits(v.first_row-d.row_start,n,d.row_count)) return false;
        end = uint64_t(v.first_row)+n;
        for (uint64_t j = v.first_row; j < end; ++j) if (!p.rows[j].write_mask) return false;
    }
    if (total != placeholders) return false;
    for (unsigned i = 0; i < p.num_vision_spans; ++i) {
        const auto& v = p.vision_spans[i];
        const auto& d = p.slots[v.slot_index];
        auto& running = tmp_delta[v.slot_index];
#if defined(HDLAB_DEVICE_CHAIN) && defined(HDLAB_QWEN38_FIXED_TILES)
        if (live_model && v.encoding==1 && live_model->has_vision()) {
            if (!live_model->encode_image(v)) return false;
            ++stats.vision;
            continue;
        }
#endif
        VisionSpan span;
        auto image = v;
        Workspace workspace{enc_ws.data(),enc_ws.size(),nullptr};
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (image.encoding == 1) {
            if (image.data.space || !image.data.ptr || image.data.bytes != 6144ULL*v.token_count ||
                !fits(uintptr_t(image.data.ptr),image.data.bytes,UINTPTR_MAX)) return false;
            std::memcpy(managed_tiles,image.data.ptr,image.data.bytes);
            image.data.ptr = managed_tiles;
            workspace = {managed_encoder,ve.cost().scratch_bytes,stream};
        }
#endif
        if (!ve.prepare(image,{p.input_token_ids,p.num_rows},p.rows[v.first_row].position,
                        running,workspace,span)) return false;
        span.first_row -= d.row_start;
        VisionBatch batch{d.committed_pos,running,d.row_count,hidden,{&span,1},
            {embeddings.data()+uint64_t(d.row_start)*hidden,uint64_t(d.row_count)*hidden},
            {positions.data()+3*d.row_start,3ULL*d.row_count}};
        if (!splice_vision<true>(&batch,&running)) return false;
        ++stats.vision;
    }
    return true;
#else
    return false;
#endif
}

// One worker and one staging lease per driver, created before seal. The step
// owns the borrowed input until the gather finishes, including error paths.
void Driver::Impl::run_gather() {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    // Finish thread-local CUDA setup and the first pinned upload before seal.
    const size_t count = size_t(ple_rows())*hidden;
    std::fill_n(pinned_ple,count,0.f);
    if (cudaSetDevice(device_id) != cudaSuccess || !upload_ple(device_ple,count)) {
        gather_state = Close;
        gather_state.notify_one();
        return;
    }
#endif
    gather_state = Available;
    gather_state.notify_one();
    for (;;) {
        auto current = gather_state.load();
        if (current == Close) return;
        if (current != GatherRows) {
            gather_state.wait(current);
            continue;
        }
        try {
#ifdef HDLAB_DEVICE_CHAIN
            // Dense UVA prefill builds 16 mapped pointers per token. Overlap
            // that CPU work with Live::add on the submitting thread. wait_ple
            // joins this worker before consuming ple_event or used_uva.
            if (gather_step->step_kind == 1 && direct) {
                timetable::Span span("drv_ple_prep","kind=uva",{gather_step->step_epoch,gather_step->num_rows});
                gathered_ok = schedule_ple(*gather_step);
                if (!gathered_ok && fault == cudaSuccess) gathered_ok = gather(*gather_step);
            } else
#endif
                gathered_ok = gather(*gather_step);
            // Only the gather thread mutates these private journal fields.
            // forward_live updates the disjoint pool_axes. Join before execute.
            if (gathered_ok && live_model && gather_step->step_kind == 1) {
                const auto& p = *gather_step;
                for (unsigned i = 0; i < p.num_slots; ++i) {
                    const auto& d = p.slots[i];
                    const auto last = d.row_start+d.row_count-1;
                    if (!p.rows[last].write_mask || p.rows[last].sample) continue;
                    auto& t = tx[i];
                    auto& state = *t.state;
                    const auto* ids = p.input_token_ids+d.row_start;
                    state.prefix = digest(ids,d.row_count*sizeof(*ids),state.prefix);
                    for (unsigned j = 0; j < d.row_count; ++j)
                        advance(state.tail,ids[j],d.committed_pos+j);
                    state.cut += d.row_count;
                    t.writes = d.row_count;
                    t.prefilled = true;
                }
            }
        } catch (...) {
            gathered_ok = false;
        }
        gather_state = Available;
        gather_state.notify_one();
    }
}
bool Driver::Impl::gather(const StepPlanC& p) {
    timetable::Span gather_work("drv_ple_prep","kind=gather",{p.step_epoch,p.num_rows});
    size_t ids = 0;
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        Tail tail = slots[d.slot_id].state->tail;
        Tail branches[verify_rows];
        for (unsigned j = 0; j < d.row_count; ++j) {
            const auto row = d.row_start+j;
            if (!p.rows[row].write_mask) break;
            if (d.verify_kind == 2 && j)
                tail = branches[p.rows[row].parent_row-d.row_start];
            const auto token = uint32_t(p.input_token_ids[row]);
            if (!ple_ids(constants,tail,token,ple_ids_by_row[row])) return false;
            advance(tail,token,p.rows[row].position);
            if (d.verify_kind == 2) branches[j] = tail;
            if (options.table)
                for (auto id : ple_ids_by_row[row]) unique_ids[ids++] = id;
        }
    }
    if (ids) {
        auto first = unique_ids.begin(), end = first+ids;
        std::sort(first,end);
        ids = std::unique(first,end)-first;
        MatrixView view{decoded.data(),ids*ple_width*4,4*ple_width,uint32_t(ids),ple_width,4,Dtype::F32};
        if (options.table->lookup({unique_ids.data(),ids},group.generation,view,{}) != DispatchStatus::Ok)
            return false;
    }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    auto* dest = pinned_ple;
#else
    auto* dest = gathered.data();
#endif
    for (unsigned r = 0; r < p.num_rows; ++r) {
        if (!p.rows[r].write_mask) continue;
        for (unsigned j = 0; j < 16; ++j) {
            const auto id = ple_ids_by_row[r][j];
            auto* part = dest+uint64_t(r)*hidden+j*ple_width;
            if (options.table) {
                const auto first = unique_ids.begin();
                const auto index = std::lower_bound(first,first+ids,id)-first;
                std::copy_n(decoded.data()+index*ple_width,ple_width,part);
            } else std::fill_n(part,ple_width,(int(id%251)-125)/4096.f);
        }
    }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    auto* dst = ple_destination(p);
    if (dst == mapped_ple) return cudaEventRecord(ple_event,ple_stream) == cudaSuccess;
    if (!upload_ple(dst,size_t(p.num_rows)*hidden)) return false;
#endif
    return true;
}
bool Driver::Impl::wait_ple() {
    if (ready) return true;
    timetable::Span gather_wait("drv_ple_prep","kind=gather_wait");
    gather_state.wait(GatherRows);
    const auto count = gather_step->num_rows;
    gather_step = nullptr;
    if (!gathered_ok) return false;
    if (live_model) {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (!gpu(cudaStreamWaitEvent(stream,ple_event,0))) return false;
#endif
        ++stats.ple_gathers;
        return ready = true;
    }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    if (!gpu(cudaStreamWaitEvent(stream,ple_event,0)) ||
        !gpu(launch_ple(device_ple,device_projection,count,stream)) ||
        !read(projected.data(),device_projection,count*sizeof(PleProjection))) return false;
#else
    for (unsigned r = 0; r < count; ++r)
        projected[r] = project_sparse_ple(gathered.data()+uint64_t(r)*hidden);
#endif
    ++stats.ple_gathers;
    return ready = true;
}

// Traverse each layer in parent order. A tree keeps only this layer's
// recurrent outputs. Older conv, PLE and index inputs come from ancestors.
bool Driver::Impl::forward(const StepPlanC& p, unsigned i) {
    auto& t = tx[i];
    auto& s = *t.state;
    const auto& d = p.slots[i];
    const auto& live = slots[d.slot_id];
    const auto& base = *live.state;
    const bool verify = p.step_kind == 4 && d.verify_kind != 0;
    const bool tree = verify && d.verify_kind == 2;
    const auto first = d.row_start;
    const float gates[4] = {-.5f,-.25f,.25f,.5f};
    unsigned end = first;
    for (; end < first+d.row_count && p.rows[end].write_mask; ++end) {
        const auto row = end;
        const auto token = uint32_t(p.input_token_ids[row]);
        journal_ids[row] = int32_t(token);
        auto& a = active[row];
        float x = (float(token%997)-498)/997;
        a.position = int64_t(p.rows[row].position);
        if (!delta.empty()) {
            int64_t offset = delta[d.slot_id];
            for (unsigned j = 0; j < p.num_vision_spans; ++j) {
                const auto& v = p.vision_spans[j];
                if (v.slot_index != i || row < v.first_row) continue;
                if (row-v.first_row < v.token_count) {
                    const auto start = uint64_t(row)*hidden;
                    x = 0;
                    for (unsigned k = 0; k < hidden; ++k)
                        x += std::bit_cast<float>(uint32_t(embeddings[start+k])<<16)/hidden;
                    a.position = (int64_t(positions[row*3])+positions[row*3+1]+positions[row*3+2])/3;
                    offset = 0;
                    break;
                }
                offset = v.rope_delta;
            }
            a.position += offset;
        }
        std::fill_n(a.hyper,4,x);
    }
    if (first == end) return true;
    unsigned gdn = 0, source = 0;
    auto ancestor = [&](unsigned row, uint64_t target) {
        if (!tree) return first+uint32_t(target-base.cut);
        while (p.rows[row].position > target) row = p.rows[row].parent_row;
        return row;
    };
    for (unsigned l = 0; l < layers; ++l) {
        if (l == desc->ple_prefetch.ready_step_op_index && !wait_ple()) return false;
        const bool recurrent = desc->kinds[l] == LayerKind::RecurrentLinear;
        for (unsigned row = first; row < end; ++row) {
            auto& a = active[row];
            const auto pos = p.rows[row].position;
            auto* log = verify ? &verify_log[row] : nullptr;
            if (l == ple_layer) {
                const auto& proj = projected[row];
                constexpr float norm = 0.f, norm_conv = -.99f;
                constexpr float w[] = {.0625f,.125f,.25f,.5f};
                for (unsigned j = 0; j < 4; ++j) {
                    auto lag = [&](unsigned back) -> const float* {
                        if (pos < back) return nullptr;
                        const auto at = pos-back;
                        if (verify && at >= base.cut) return &verify_log[ancestor(row,at)].ple[j];
                        return &(verify ? base : s).ple[at%9][j];
                    };
                    float next;
                    ple_mix_stream(hidden,1,proj.key+j,&proj.value,&norm,&norm,&norm_conv,w,
                        lag(9),lag(6),lag(3),a.hyper+j,&next);
                    if (log) log->ple[j] = next;
                    if (!tree) s.ple[pos%9][j] = next;
                }
            }
            auto& mix = a.mix;
            if (!hc_mix(a.hyper,gates,{&mix,1})) return false;
            if (recurrent) {
                float parent_conv[3];
                auto history = s.conv[gdn];
                if (tree) {
                    for (unsigned j = 0; j < 3; ++j) {
                        const auto back = 3-j;
                        const auto index = (pos+j)%3;
                        parent_conv[index] = pos >= base.cut+back ?
                            verify_log[ancestor(row,pos-back)].conv[gdn] : base.conv[gdn][index];
                    }
                    history = parent_conv;
                }
                constexpr float weights[] = {.0625f,.125f,.25f,.5f};
                auto& input = a.input;
                input = {.5f,.75f,0,.875f,sigmoid(mix)};
                if (!causal_conv({history,3},weights,{&mix,1},{&input.v,1},pos)) return false;
                if (log) {
                    log->conv[gdn] = mix;
                    log->gdn[gdn] = input;
                }
            }
        }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        VerifyLayer batch;
        if (verify && recurrent) {
            batch.base = base.recurrent[gdn];
            for (unsigned j = 0; j < d.row_count; ++j) {
                const auto& x = verify_log[first+j].gdn[gdn];
                batch.q[j] = x.q;
                batch.k[j] = x.k;
                batch.v[j] = x.v;
                batch.decay[j] = x.decay;
                batch.beta[j] = x.beta;
                batch.parent[j] = j ? p.rows[first+j].parent_row-first : no_row;
            }
            auto* b = device_layer;
            DeviceGdn scan{&b->base,b->out,b->q,b->k,b->v,b->decay,b->beta,d.row_count,
                           1,1,1,VerifyKind(d.verify_kind),&b->shadow,b->tree,b->parent};
            if (!upload(b,&batch,sizeof(batch)) || !gpu(launch_gdn(scan,stream)) ||
                !read(&batch,b,sizeof(batch))) return false;
            if (!tree) s.recurrent[gdn] = batch.shadow;
        }
#endif
        for (unsigned row = first; row < end; ++row) {
            auto& a = active[row];
            const auto pos = p.rows[row].position;
            auto* log = verify ? &verify_log[row] : nullptr;
            float mix = a.mix, block;
            auto attention = [&](unsigned layer, float* raw, float value) {
                auto& cell = journal[uint64_t(row)*sources+layer];
                const float key = value*std::cos(float(a.position)*.03125f);
                // A rotated one-hot vector has 256 equal magnitudes. The
                // INT8 codes are exactly +/-127, with no quantization noise.
                auto sparse = [&](float x) {
                    return options.kv_format == KvFormat::Bf16 ? quant::from_bf16(bf16(x)) : x;
                };
                cell.k = sparse(key);
                cell.v = sparse(value);
                if (log) log->index[layer] = value;
                if (!tree) raw[pos%4] = value;
                cell.pooled = 0;
                if (pos%4 == 3) {
                    for (unsigned j = 0; j < 4; ++j) {
                        const auto at = pos-3+j;
                        cell.pooled += tree && at >= base.cut ?
                            verify_log[ancestor(row,at)].index[layer] : raw[j];
                    }
                    cell.pooled *= .25f;
                }
                auto get = [&](uint64_t at) -> const Cell& {
                    if (at >= base.cut) return journal[uint64_t(ancestor(row,at))*sources+layer];
                    const auto id = live.map[at/64].id;
                    return kv[(id*64+at%64)*sources+layer];
                };
                const auto length = uint32_t(pos+1);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
                unsigned selected_count = 0;
                auto attend = [&](uint32_t j) { selected[selected_count++] = get(j); };
#else
                float sum = 0, mass = 0;
                auto attend = [&](uint32_t j) { accumulate_cell(get(j),key,sum,mass); };
#endif
                const auto limit = desc->exec_mode == ExecMode::Fast ? index_top_k : strict_index_top_k;
                if (length/4 <= limit) {
                    for (unsigned j = 0; j < length; ++j) attend(j);
                } else {
                    auto better = [](Selection a, Selection b) {
                        return a.score > b.score || (a.score == b.score && a.group < b.group);
                    };
                    std::array<Selection,strict_index_top_k> storage;
                    std::span<Selection> best{storage.data(),limit};
                    for (unsigned j = 0; j < length/4; ++j) {
                        Selection entry{std::max(0.f,get(j*4+3).pooled*value),j};
                        if (j >= limit) {
                            if (!better(entry,best.front())) continue;
                            std::pop_heap(best.begin(),best.end(),better);
                        }
                        auto end = best.begin()+std::min(j+1,limit);
                        end[-1] = entry;
                        std::push_heap(best.begin(),end,better);
                    }
                    std::sort_heap(best.begin(),best.end(),better);
                    for (auto chosen : best) for (unsigned k = 0; k < 4; ++k) attend(4*chosen.group+k);
                    for (unsigned j = length/4*4; j < length; ++j) attend(j);
                }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
                float result = NAN;
                if (!upload(device->selected,selected,selected_count*sizeof(Cell)) ||
                    !gpu(launch_sparse_query(device->selected,selected_count,key,&device->value,stream)) ||
                    !read(&result,&device->value,sizeof(result))) return float(NAN);
                return result;
#else
                return sum/mass;
#endif
            };
            if (recurrent) {
                const auto& input = a.input;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
                if (verify) block = batch.out[row-first];
                else {
                    float values[] = {s.recurrent[gdn],input.q,input.k,input.v,input.decay,input.beta};
                    auto* v = device->gates;
                    DeviceGdn scan{v,&device->value,v+1,v+2,v+3,v+4,v+5,1,1,1,1};
                    if (!upload(v,values,sizeof(values)) || !gpu(launch_gdn(scan,stream)) ||
                        !read(&s.recurrent[gdn],v,sizeof(float)) ||
                        !read(&block,&device->value,sizeof(float))) return false;
                }
#else
                float state = tree ? (row == first ? base.recurrent[gdn] :
                    tree_layer[p.rows[row].parent_row-first]) : s.recurrent[gdn];
                block = update_column(&state,1,&input.q,&input.k,input.v,input.decay,input.beta);
                if (tree) tree_layer[row-first] = state;
                else s.recurrent[gdn] = state;
#endif
                block *= .125f;
            } else {
                block = attention(source,s.raw[source],std::tanh(mix))*.125f;
                if (attention_path(p.step_kind) == AttentionPath::Decode) ++stats.decode_queries;
                else ++stats.prefill_queries;
            }
            if (!hc_inject(a.hyper,gates,{&block,1}) || !hc_mix(a.hyper,gates,{&mix,1}))
                return false;
            float scores[experts];
            Route routes[top_k];
            for (unsigned e = 0; e < experts; ++e) {
                const float coefficient = (int((e*31+l*13)%509)-254)*.00390625f;
                scores[e] = router_dot(&mix,&coefficient,1);
            }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
            auto logits = device_router+uint64_t(row)*experts;
            auto routed = device_routes+uint64_t(row)*top_k;
            if (!upload(logits,scores,sizeof(scores)) ||
                !gpu(launch_route(logits,routed,1,stream)) ||
                !read(routes,routed,sizeof(routes))) return false;
#else
            if (!route(scores,routes)) return false;
#endif
            const float act = std::tanh(mix);
            // Synthetic Down has just one nonzero column. Keep the full
            // row/k_slot/H strides so the combine is identical for all plans.
            float partial[top_k];
            for (auto r : routes)
                partial[r.output_order] = r.weight*act*(int(r.expert%17)-8)*.002f;
            const uint64_t start = uint64_t(row)*top_k*hidden;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
            auto* down = device_dbuf+start;
            if (!upload_column(down,partial) ||
                !gpu(launch_combine(down,device->combined,1,hidden,stream)) ||
                !read(&block,device->combined,sizeof(float))) return false;
#else
            auto* down = dbuf.data()+start;
            for (unsigned k = 0; k < top_k; ++k) down[k*hidden] = partial[k];
            if (!moe_combine({down,top_k*hidden},combined)) return false;
            block = combined[0];
#endif
            block += sigmoid(mix)*act*.01f;
            if (!hc_inject(a.hyper,gates,{&block,1})) return false;
#if HDLAB_ENABLE_DRAFTER
            if (capture_tap) {
                for (size_t k = 0; k < tap.layer_ids.size(); ++k) if (l == tap.layer_ids[k]) {
                    auto dest = activations.data()+(k*rows+row)*hidden;
                    for (unsigned j = 0; j < hidden; ++j) dest[j] = bf16(a.hyper[j%4]);
                }
            }
#endif
            if (l+1 == layers) {
                if (!hc_mix(a.hyper,gates,{&a.last,1})) return false;
                if (mtp) {
                    auto& m = tmp_mtp[i];
                    if (!tree && row+1 == end) {
                        for (unsigned j = 0; j < hidden; ++j) m.hidden_vector[j] = bf16(a.hyper[j%4]);
                        m.cut = pos+1;
                        m.valid = 1;
                    }
                    if (!std::isfinite(attention(qsa_layers,m.raw,std::tanh(a.last)))) return false;
                }
                if (!tree) {
                    const auto token = uint32_t(journal_ids[row]);
                    advance(s.tail,token,pos);
                    s.prefix = digest(&token,sizeof(token),s.prefix);
                    ++s.cut;
                }
                ++stats.rows;
                if (tree) ++stats.tree_rows;
            }
        }
        if (recurrent) ++gdn;
        else ++source;
    }
    t.writes = end-first;
    return true;
}

// No projections, attention, routing or sampling. Restore only state that
// survives the sampler, including the root even on a first-token rejection.
void Driver::Impl::replay(const SlotStepDescC& d, unsigned i) {
    auto& t = tx[i];
    auto& s = *t.state;
    s = *slots[d.slot_id].state;
    if (mtp) tmp_mtp[i] = mtp[d.slot_id];
    for (unsigned j = 0; j < t.writes; ++j) {
        const auto row = path[d.row_start+j];
        const auto& log = verify_log[row];
        const auto pos = s.cut;
        for (unsigned l = 0; l < gdn_layers; ++l) {
            const auto& x = log.gdn[l];
            update_column(&s.recurrent[l],1,&x.q,&x.k,x.v,x.decay,x.beta);
            s.conv[l][pos%3] = log.conv[l];
        }
        for (unsigned l = 0; l < qsa_layers; ++l) s.raw[l][pos%pool_ratio] = log.index[l];
        std::copy_n(log.ple,4,s.ple[pos%9]);
        if (mtp) {
            auto& m = tmp_mtp[i];
            m.raw[pos%pool_ratio] = log.index[qsa_layers];
            if (j+1 == t.writes) {
                for (unsigned k = 0; k < hidden; ++k)
                    m.hidden_vector[k] = bf16(active[row].hyper[k%4]);
                m.cut = pos+1;
                m.valid = 1;
            }
        }
        const auto token = uint32_t(journal_ids[row]);
        advance(s.tail,token,pos);
        s.prefix = digest(&token,sizeof(token),s.prefix);
        ++s.cut;
        ++stats.replay_rows;
    }
}

bool Driver::Impl::sample(const StepPlanC& p, unsigned row, float last, uint64_t offset,
                           SampleOutput& result) {
    const auto& r = p.rows[row];
    const auto& s = p.slots[r.slot_index].sampler;
    const auto& d = p.slots[r.slot_index];
    const auto* proposals = tx[r.slot_index].proposals;
    const unsigned j = row-d.row_start;
    const auto center = (uint32_t(p.input_token_ids[row])+1+uint32_t((std::tanh(last)+1)*1024))%vocab;
    SampleInput input{logits.data(),vocab,has_penalty(s) ? counts.data() : nullptr,{},{},
        {s.temperature,s.top_p,s.min_p,s.repetition_penalty,s.presence_penalty,s.frequency_penalty,
         s.top_k,s.logprobs_k,bool(s.logprobs_requested),s.rng_seed,offset}};
    // CUDA scalar draws run on device too. CPU builds bind host storage.
    if (proposals && j < d.draft_k) input.proposal = proposals+j;
    if (r.grammar_index != HDLAB_NONE)
        input.grammar = {static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr),vocab/32};
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    timetable::Span sample_submit("drv_sample_submit","kind=single");
    // Stage all sample uploads and downloads into disjoint pinned offsets on one
    // async stream so the CPU performs a single cudaStreamSynchronize per token.
    constexpr size_t off_pen = 0;
    constexpr size_t off_mask = (sizeof(device->penalties) + 63u) & ~size_t(63u);
    constexpr size_t off_in = (off_mask + sizeof(device->mask) + 63u) & ~size_t(63u);
    constexpr size_t off_buf = (off_in + sizeof(SampleInput) + 63u) & ~size_t(63u);
    constexpr size_t off_code = (off_buf + sizeof(SampleBuffers) + 63u) & ~size_t(63u);
    constexpr size_t off_res = (off_code + sizeof(SampleStatus) + 63u) & ~size_t(63u);
    static_assert(off_res + sizeof(SampleOutput) <= PinnedStage::capacity);
    auto* stage = static_cast<uint8_t*>(pinned_main.data);
    if (input.counts) {
        std::memcpy(stage + off_pen, counts.data(), sizeof(device->penalties));
        if (!gpu(cudaMemcpyAsync(device->penalties, stage + off_pen, sizeof(device->penalties),
                                 cudaMemcpyHostToDevice, stream))) return false;
    }
    if (input.grammar.words) {
        if (!upload_device_mask(input.grammar.words, off_mask)) return false;
        input.grammar.words = device->mask;
    }
    input.logits = device->scores;
#if HDLAB_ENABLE_QUANT_FITQ10
    if (live_model) input.logits = live_model->scores(row);
#endif
    input.counts = input.counts ? device->penalties : nullptr;
    SampleBuffers buffers{device->scratch,vocab,device->top,config.logprobs_k};
    std::memcpy(stage + off_in, &input, sizeof(input));
    std::memcpy(stage + off_buf, &buffers, sizeof(buffers));
    if (!gpu(cudaMemcpyAsync(&device->input, stage + off_in, sizeof(input),
                             cudaMemcpyHostToDevice, stream)) ||
        !gpu(cudaMemcpyAsync(&device->buffers, stage + off_buf, sizeof(buffers),
                             cudaMemcpyHostToDevice, stream)) ||
        (!live_model && !gpu(launch_head(device->scores,center,stream)))) return false;
    timetable::begin(stream); // A mixed batch may have additional scalar draws.
    if (!gpu(launch_sample(&device->input,&device->buffers,&device->result,&device->code,stream,
                           s.temperature == 0.f && !s.logprobs_requested && !s.logprobs_k))) return false;
    timetable::mark(stream);
    if (!gpu(cudaMemcpyAsync(stage + off_code, &device->code, sizeof(SampleStatus),
                             cudaMemcpyDeviceToHost, stream)) ||
        !gpu(cudaMemcpyAsync(stage + off_res, &device->result, sizeof(SampleOutput),
                             cudaMemcpyDeviceToHost, stream))) return false;
    sample_submit.end();
    if (!gpu(timetable::sync(stream))) return false;
    SampleStatus code{};
    std::memcpy(&code, stage + off_code, sizeof(code));
    if (code != SampleStatus::Ok) return false;
    std::memcpy(&result, stage + off_res, sizeof(result));
    return !result.top_count || read(top.data(),device->top,sizeof(Logprob)*result.top_count);
#else
    if (!live_model) for (uint32_t j = 0; j < vocab; ++j) logits[j] = synthetic_logit(j,center);
#if HDLAB_ENABLE_QUANT_FITQ10
    if (live_model) input.logits = live_model->scores(row);
#endif
    return sample_token(input,{candidates.data(),vocab,top.data(),config.logprobs_k},result)
           == SampleStatus::Ok;
#endif
}
bool Driver::Impl::propose(const StepPlanC& p, unsigned i, StepResultC& out) {
    const auto& d = p.slots[i];
    auto& s = slots[d.slot_id];
    s.proposal.valid = false;
    const auto per_slot = config.bucket_rows/p.num_slots;
    if (!d.draft_k || i >= desc->plan.shadows || per_slot <= 1) return true;
    unsigned k = std::min(d.draft_k,per_slot-1); // reserve a pending root
    auto& res = out.results[i];
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    if (desc->dspark) {
        auto& ring = *client->ring(d.slot_id);
        if (ring.committed() != d.committed_pos) {
            ++stats.dspark_stale_slots;
            res.token_count = 0;
            return true;
        }
        const auto& a = d.sampler;
        const auto anchor = p.input_token_ids[d.row_start];
        DraftSampleParams draft{};
        DraftProposal* dst = nullptr;
        if (a.temperature > 0 && !exact_verify) {
            draft = {a.temperature,a.rng_seed,a.rng_offset,std::min(16u,a.stop_count)};
            // prepare() checked the entire stop range against the step array.
            if (draft.stop_count) std::copy_n(p.stop_ids+a.stop_start,draft.stop_count,draft.stops);
            dst = d_slot_proposals+size_t(d.slot_id)*Live::proposal_capacity;
        }
        if (k > Live::proposal_capacity || k > proposal.size()) return false;
#ifdef HDLAB_QWEN38_HOST_TEST
        if (!live_model) {
            std::fill_n(proposal.data(),k,anchor);
            std::fill_n(confidence.data(),k,1.f);
        } else
#endif
        if (!proposal_hit && !live_model->propose_dspark(ring,anchor,{proposal.data(),k},
                                                         {confidence.data(),k},draft,dst)) return false;
        ++stats.dspark_proposals;
        // The worker may prune the NEXT draw using this draw's log probability.
        unsigned count = dst ? k : 0;
        while (count < k && confidence[count] >= options.confidence_threshold) ++count;
        if (dst) {
            s.proposal = {d.committed_pos,d.slot_generation,k,true,anchor};
            std::copy_n(proposal.data(),k,s.proposal.proposed_ids);
        }
        stats.dspark_proposed_tokens += count;
#ifdef HDLAB_DEVICE_CHAIN
        if (ahead && p.num_slots == 1 && count && count < rows)
            prefetch(s.state->tail,d.committed_pos,p.input_token_ids[0],{proposal.data(),count});
#endif
        k = count;
    } else
#endif
    {
        for (unsigned j = 0; j < s.state->cut; ++j)
            history[j] = page_ids[s.map[j/64].id*64+j%64];
        StorageView h{history.data(),s.state->cut*4,4,4,Dtype::U32}, x{};
        const TapBuffer* lease = nullptr;
#if HDLAB_ENABLE_DRAFTER
        auto& floor = floors[d.slot_id];
        auto fallback = [&] {
            return uint32_t(floor.candidates({history.data(),s.state->cut},{proposal.data(),k}));
        };
        const auto cpu = fallback();
        auto* policy = dynamic_cast<drafter::DraftPolicy*>(desc->model.drafter);
        const auto learned = policy ? policy->depth(k) : k;
        if (desc->model.drafter->strategy() == DraftStrategy::Suffix || cpu >= learned) {
            k = cpu;
        } else {
            if (client) {
                if (!same_owner(tap_owner,s.owner) || tap_cut != s.state->cut) return false;
                if (!client->select(d.slot_id,p.input_token_ids[d.row_start])) return false;
                lease = &tap;
            }
            k = learned;
#if HDLAB_ENABLE_QUANT_FITQ10
            FitqMtp::Input input{d.slot_id,uint32_t(p.input_token_ids[d.row_start]),s.map,
                                 delta.empty() ? 0 : delta[d.slot_id],
                                 delta.empty() ? nullptr : s.state->pool_axes};
            if (live_model && config.draft_mask == 4) x = {&input,sizeof(input),0,alignof(FitqMtp::Input)};
#endif
#endif
            if (mtp) {
                auto& m = mtp[d.slot_id];
                if (!m.valid || m.cut != s.state->cut) return false;
                x = {m.hidden_vector,sizeof(m.hidden_vector),2,2,Dtype::Bf16};
            }
            if (!desc->model.drafter->propose(h,x,lease,{draft_ws.data(),draft_ws.size(),nullptr},
                                             {proposal.data(),k})) return false;
#if HDLAB_ENABLE_DRAFTER
            if (client) {
                k = client->candidate_count();
                if (k < cpu) {
                    k = cpu;
                    fallback();
                }
            }
        }
#endif
    }
    if (!k) return true;
    ++stats.proposals;
    for (unsigned j = 0; j < k; ++j) {
        if (uint32_t(proposal[j]) >= vocab) return false;
        auto& item = out.tokens[out.num_tokens++];
        item = record<TokenResultC>();
        item.flags = 4;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
        // Proposal rows carry the draft confidence in log space. Target
        // logprobs and sampler state are produced only during verification.
        if (desc->dspark && d.sampler.logprobs_requested) {
            if (s.proposal.valid) item.logprob = confidence[j];
            else if (options.exec_mode == ExecMode::Fast) item.logprob = std::log(confidence[j]);
        }
#endif
        item.token_id = proposal[j];
        item.source_row = d.row_start;
        ++res.token_count;
    }
    return true;
}
#if HDLAB_ENABLE_QUANT_FITQ10
bool Driver::Impl::forward_live(const StepPlanC& p) {
    timetable::Span trace_span("drv_meta_add");
    live_model->reset_batch();
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        const auto& t = tx[i];
        if (!live_model->begin(d.slot_id,i,d.committed_pos,VerifyKind(d.verify_kind),slots[d.slot_id].map,
                {additions.data()+d.page_start,d.page_count},{copies.data()+t.copy_start,t.copies}))
            return false;
        const bool text = delta.empty() || (!p.num_vision_spans && !delta[d.slot_id] && !d.verify_kind &&
            d.committed_pos%pool_ratio == 0);
        TokenInput input;
#if HDLAB_ENABLE_DRAFTER
        if (capture_tap) {
            input.tap_layers = desc->dspark ? std::span<const uint32_t>(options.tap_layers) : tap.layer_ids;
            input.activations = activations.data();
            input.tap_stride = uint64_t(rows)*hidden;
        }
#endif
        unsigned at = d.row_start;
        for (; at < d.row_start+d.row_count; ++at) {
            const auto& row = p.rows[at];
            if (!row.write_mask) break;
            if (d.verify_kind) journal_ids[at] = p.input_token_ids[at];
            if (!text) {
                input.image = nullptr;
                input.device_image = false;
                input.axes = input.pool_axes = nullptr;
                input.delta = delta[d.slot_id];
                for (unsigned j = 0; j < p.num_vision_spans; ++j) {
                    const auto& image = p.vision_spans[j];
                    if (image.slot_index != i || at < image.first_row) continue;
                    if (at-image.first_row < image.token_count) {
                        input.device_image = image.encoding==1 && !options.encoder;
                        if (!input.device_image) input.image = embeddings.data()+uint64_t(at)*hidden;
                        input.axes = positions.data()+3*at;
                        break;
                    }
                    input.delta = image.rope_delta;
                }
                // The pooled key rotates at the FIRST token's axes. Preserve
                // them across chunk boundaries and state offload/restore.
                if (!d.verify_kind && row.position%pool_ratio == 0) {
                    if (input.axes) std::copy_n(input.axes,3,t.state->pool_axes);
                    else std::fill_n(t.state->pool_axes,3,int32_t(row.position+input.delta));
                }
                // Verification is text-only. A branch starting a new group
                // uses its own text position until its path is accepted.
                if (!d.verify_kind || row.position/pool_ratio*pool_ratio < d.committed_pos)
                    input.pool_axes = t.state->pool_axes;
            }
            input.lora_pack = row.reserved;
            if (!live_model->add(i,at,p.input_token_ids[at],row.position,row.parent_row,row.sample,input))
                return false;
        }
        const unsigned count = at-d.row_start;
        if (text && count && !delta.empty())
            std::fill_n(t.state->pool_axes,3,int32_t((d.committed_pos+count-1)/pool_ratio*pool_ratio));
        stats.rows += count;
        if (d.verify_kind == 2) stats.tree_rows += count;
        (p.step_kind == 1 ? stats.prefill_queries : stats.decode_queries) += uint64_t(count)*qsa_layers;
    }
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    auto* ple = ple_destination(p);
#else
    auto* ple = gathered.data();
#endif
    trace_span.end();
    return live_model->forward(ple,[](void* self) { return static_cast<Impl*>(self)->wait_ple(); },this);
}

#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
#ifdef HDLAB_DEVICE_CHAIN
void Driver::Impl::bind_chain() {
#ifndef HDLAB_QWEN38_LINK_BATCH
    if (!ds::launch) return;
#endif
    if (sizeof(device->scores) < sizeof(ds::Scratch)) return;
    if (cudaHostAlloc(reinterpret_cast<void**>(&local),sizeof(ds::Ring),cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),local,0) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    std::memset(local,0,sizeof(*local));
    if (shared && desc->dspark) {
        if (cudaHostRegister(shared,sizeof(*shared),cudaHostRegisterMapped) == cudaSuccess) {
            if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&shared_device),shared,0) != cudaSuccess)
                cudaHostUnregister(shared);
        }
        if (!shared_device) cudaGetLastError();
    }
    const auto* relax = std::getenv("HDLAB_L3_RELAX");
    relaxed = relax && !std::strcmp(relax,"1");
    const auto* mode = std::getenv("HDLAB_PLE_MODE");
#ifndef HDLAB_QWEN38_LINK_BATCH
    const bool have_ple_async = ple_async::launch != nullptr;
#else
    constexpr bool have_ple_async = true;
#endif
    if (have_ple_async && desc->ple_prefetch.mlock_resident && (!mode || !std::strcmp(mode,"uva"))) {
        auto reuse = [](const void* ctx,size_t s,unsigned part,void*& b,size_t& n,const uint8_t*& d) -> bool {
            return ctx && static_cast<const Live*>(ctx)->ram_shard_mapping(s,part,b,n,d);
        };
        direct = table.index.bind(constants) && table.bind(desc->model.tables,reuse,live_model.get());
        if (direct) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&host_bad_ple),sizeof(unsigned),cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_bad_ple),host_bad_ple,0) != cudaSuccess) {
                cudaGetLastError();
                if (host_bad_ple) cudaFreeHost(host_bad_ple);
                host_bad_ple = device_bad_ple = nullptr;
            } else {
                *host_bad_ple = 0;
            }
        }
    }
    if (direct || !desc->dspark || !desc->ple_prefetch.mlock_resident ||
        (mode && std::strcmp(mode,"ahead") && std::strcmp(mode,"uva"))) return;
    for (auto& bank : banks_ple) {
        constexpr size_t bytes = verify_rows*hidden*sizeof(float);
        if (cudaHostAlloc(reinterpret_cast<void**>(&bank.host),bytes,cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&bank.done,cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        std::memset(bank.host,0,bytes);
    }
    ahead = true;
}

bool Driver::Impl::eligible(const StepPlanC& p) const {
    if (!mapped || p.num_slots != 1 || p.num_rows > verify_rows ||
        (p.step_kind != 2 && (p.step_kind != 4 || !desc->dspark))) return false;
    const auto& a = p.slots[0].sampler;
    if (has_penalty(a) || a.logprobs_requested || a.logprobs_k || (a.stop_flags&2) ||
        (p.step_kind == 4 && !a.remaining_tokens) ||
        (a.temperature && a.rng_offset > UINT64_MAX-p.num_rows)) return false;
    for (unsigned r = 0; r < p.num_rows; ++r)
        if (p.rows[r].stop_after || !p.rows[r].write_mask || !p.rows[r].sample ||
            p.rows[r].grammar_index != p.rows[0].grammar_index) return false;
    return true;
}

bool Driver::Impl::sample_chain(const StepPlanC& p) {
    timetable::Span trace_span("drv_sample_submit","kind=chain");
    const auto& d = p.slots[0];
    const auto& a = d.sampler;
    ds::Job j{};
    j.params = {a.temperature,a.top_p,a.min_p,1,0,0,a.top_k,0,bool(a.logprobs_requested),
                a.rng_seed,a.rng_offset};
    j.rows = p.num_rows;
    j.proposals = tx[0].proposals;
    j.proposal_count = j.proposals ? d.draft_k : 0;
    j.remaining = a.remaining_tokens;
    j.relax = relaxed && p.step_kind == 4 && !a.temperature && !a.logprobs_requested;
    j.stop_eos = a.stop_flags&1;
    j.uva = used_uva;
    j.epoch = p.step_epoch;
    j.generation = d.slot_generation;
    j.seq = d.seq_id;
    j.pos = d.committed_pos;
    j.scratch = scratch();
    j.dense_input = &device->input;
    j.dense_buffers = &device->buffers;
    j.candidates = device->scratch;
    for (unsigned i = 0; i < p.num_rows; ++i) {
        j.logits[i] = live_model->scores(i);
        j.input[i] = unsigned(p.input_token_ids[i]);
    }
    if (p.rows[0].grammar_index != HDLAB_NONE) {
        static_assert(sizeof(device->mask) <= PinnedStage::capacity);
        if (!upload_device_mask(static_cast<const uint32_t*>(p.grammar_masks[p.rows[0].grammar_index].ptr), 0))
            return false;
        j.mask = {device->mask,vocab/32};
    }
    const bool publish = shared_device && p.step_kind == 4 &&
        streamed-std::atomic_ref(shared->consumed).load(std::memory_order_acquire) < ds::capacity;
    // A worker can drain its entry independently. Never use the external
    // mapping as the source of a replay length or a page-map update.
    const unsigned index = issued%ds::capacity;
    j.ticket = ++issued;
    result = &local->entries[index];
    j.result = &mapped->entries[index];
    if (publish) {
        j.worker = &shared_device->entries[streamed%ds::capacity];
        j.worker_ticket = ++streamed;
    }
#if HDLAB_ENABLE_DRAFTER
    auto* ring = p.step_kind == 4 && !a.temperature && desc->dspark && capture_tap && !op.op_id &&
                 desc->exec_mode == ExecMode::Fast && p.num_rows <= 8 ? client->ring(d.slot_id) : nullptr;
    if (ring) {
        j.stage_bad = live_model->verify_stage_status(*ring,j.pos);
        j.ingest_error = live_model->device_ingest_error();
    }
#endif
    if (!gpu(ds::launch(j,stream))) return false;
    timetable::mark(stream);
#if HDLAB_ENABLE_DRAFTER
    if (j.stage_bad) {
        if (!live_model->accept_and_propose_device(0,*ring,j.pos,&j.scratch->accept)) {
            proposal_failed = true;
            return false;
        }
        device_chained = true;
    }
#endif
    ++stats.device_walks;
    if (publish) ++stats.streamed_prefixes;
    // run_step must return a complete result. Check the stream periodically
    // so an asynchronous CUDA fault cannot strand the host on a missing ticket.
    trace_span.end();
    timetable::Span ticket_wait("drv_sync_wait","kind=ticket");
    std::atomic_ref ticket(result->ticket);
    for (unsigned spin = 0; ticket.load(std::memory_order_acquire) != j.ticket; ++spin) {
        cpu_pause();
        if ((spin&32767u) != 32767u) continue;
        const auto e = cudaStreamQuery(stream);
        if (e != cudaErrorNotReady && !gpu(e)) return false;
        if (e == cudaSuccess && ticket.load(std::memory_order_acquire) != j.ticket) return false;
        std::this_thread::yield();
    }
    ticket_wait.end();
    if (timetable::sink && timetable::events && timetable::events->recorded) {
        timetable::Span event_wait("drv_sync_wait","kind=event");
        if (!gpu(cudaEventSynchronize(timetable::events->active->last))) return false;
        timetable::events->complete(event_wait.end());
    }
    return live_model->ingest_ok() && !result->error && result->epoch == j.epoch &&
        result->seq == j.seq && result->generation == j.generation && result->count &&
        result->count <= j.rows && result->accepted < j.rows &&
        result->accepted <= result->count && result->count <= result->accepted+1 &&
        result->pos == j.pos+result->accepted+1;
}

// The proposal and its eventual (possibly trimmed) verification need the
// same row IDs. Speculative DMA never writes the live graph's input buffer.
void Driver::Impl::prefetch(Tail tail,uint64_t pos,int32_t root,std::span<const int32_t> children) {
    timetable::Span trace_span("drv_ple_prep","kind=prefetch");
    if (children.size() >= verify_rows || children.size() >= ple_rows() ||
        pos+children.size() >= context) return;
    auto& bank = banks_ple[next_bank];
    const auto state = cudaEventQuery(bank.done);
    if (state == cudaErrorNotReady || !gpu(state)) return;
    const unsigned n = unsigned(children.size())+1;
    PleRows ids[verify_rows];
    for (unsigned r = 0; r < n; ++r) {
        const unsigned token = r ? children[r-1] : root;
        if (!ple_ids(constants,tail,token,ids[r])) return;
        advance(tail,token,pos+r);
    }
    const unsigned first = cached_rows && ids[0] == cached_ids[0] ? 1 : 0;
    if (first == n) return;
    const unsigned count = (n-first)*16;
    for (unsigned i = 0; i < count; ++i) unique_ids[i] = ids[first+i/16][i%16];
    auto* begin = unique_ids.data();
    std::sort(begin,begin+count);
    auto* end = std::unique(begin,begin+count);
    const unsigned size = unsigned(end-begin);
    MatrixView view{decoded.data(),size_t(size)*ple_width*4,4*ple_width,size,ple_width,4,Dtype::F32};
    if (options.table->lookup({begin,size},group.generation,view,{}) != DispatchStatus::Ok) return;
    for (unsigned i = 0; i < count; ++i) {
        const auto row = std::lower_bound(begin,end,ids[first+i/16][i%16])-begin;
        std::copy_n(decoded.data()+row*ple_width,ple_width,bank.host+i*ple_width);
    }
    cached_rows = 0;
    if (!gpu(cudaMemcpyAsync(device_ple+first*hidden,bank.host,(n-first)*hidden*sizeof(float),
                             cudaMemcpyHostToDevice,ple_stream)) ||
        !gpu(cudaEventRecord(bank.done,ple_stream)) || !gpu(cudaEventRecord(ple_event,ple_stream))) return;
    std::copy_n(ids,n,cached_ids);
    cached_rows = n;
    next_bank ^= 1;
}

bool Driver::Impl::schedule_ple(const StepPlanC& p) {
    used_uva = false;
    const unsigned cached = cached_rows;
    cached_rows = 0;
    if (use_chain) {
        if (!direct && cached < p.num_rows) return false;
        Tail tail = slots[p.slots[0].slot_id].state->tail;
        ple_async::Lookup lookup{};
        for (unsigned r = 0; r < p.num_rows; ++r) {
            PleRows ids;
            const auto token = unsigned(p.input_token_ids[r]);
            if (!ple_ids(constants,tail,token,ids)) return false;
            advance(tail,token,p.rows[r].position);
            if (!direct) {
                if (ids != cached_ids[r]) return false;
            } else {
                for (unsigned i = 0; i < 16; ++i)
                    if (!table.resolve(ids[i],lookup.part[16*r+i])) return false;
            }
        }
        if (direct) {
            auto* bad = &scratch()->bad_ple;
            used_uva = gpu(cudaMemsetAsync(bad,0,sizeof(unsigned),ple_stream)) &&
                gpu(ple_async::launch(lookup,p.num_rows,ple_destination(p),bad,ple_stream)) &&
                gpu(cudaEventRecord(ple_event,ple_stream));
            if (used_uva) ++stats.ple_uva_hits;
            return used_uva;
        }
        ++stats.ple_ahead_hits;
        auto* dst = ple_destination(p);
        if (dst == device_ple) return true;
        return gpu(cudaMemcpyAsync(dst,device_ple,p.num_rows*hidden*sizeof(float),
                                   cudaMemcpyDeviceToDevice,ple_stream)) &&
               gpu(cudaEventRecord(ple_event,ple_stream));
    }
    // Zero-copy GPU UVA PLE gather for multi-slot decode (c=16/c=32) and dense prefill.
    // Reuses pinned_ple/mapped_ple as the Part pointer table since dst is live_model->dense_ple().
#ifndef HDLAB_QWEN38_LINK_BATCH
    const bool have_ple_ptr = ple_async::launch_ptr != nullptr;
#else
    constexpr bool have_ple_ptr = true;
#endif
    if (!direct || !live_model || !host_bad_ple || !device_bad_ple || !pinned_ple || !mapped_ple ||
        !have_ple_ptr || !p.num_rows || p.num_rows > rows ||
        uint64_t(p.num_rows)*16ULL*sizeof(ple_async::Part) > pinned_ple_bytes ||
        !is_dense_ple_plan(p)) return false;
    auto* dst_parts = reinterpret_cast<ple_async::Part*>(pinned_ple);
    unsigned active_rows = 0;
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        if (d.verify_kind == 2 && d.row_count > verify_rows) return false;
        Tail tail = slots[d.slot_id].state->tail;
        Tail branches[verify_rows];
        for (unsigned j = 0; j < d.row_count; ++j) {
            const auto row = d.row_start+j;
            if (!p.rows[row].write_mask) break;
            if (row != active_rows) return false;
            if (d.verify_kind == 2 && j) {
                if (p.rows[row].parent_row < d.row_start || p.rows[row].parent_row >= row) return false;
                tail = branches[p.rows[row].parent_row-d.row_start];
            }
            PleRows ids;
            const auto token = uint32_t(p.input_token_ids[row]);
            if (!table.index.ids(tail,token,ids)) return false;
            advance(tail,token,p.rows[row].position);
            if (d.verify_kind == 2) branches[j] = tail;
            for (unsigned k = 0; k < 16; ++k)
                if (!table.resolve(ids[k],dst_parts[16u*active_rows+k])) return false;
            ++active_rows;
        }
    }
    if (!active_rows) return false;
    std::atomic_ref(*host_bad_ple).store(0u,std::memory_order_release);
    used_uva = gpu(ple_async::launch_ptr(reinterpret_cast<const ple_async::Part*>(mapped_ple),
                                         active_rows,ple_destination(p),device_bad_ple,ple_stream)) &&
               gpu(cudaEventRecord(ple_event,ple_stream));
    if (used_uva) ++stats.ple_uva_hits;
    return used_uva;
}
#endif

bool Driver::Impl::parallel_batch(const StepPlanC& p) {
    timetable::Span submit("drv_sample_submit","kind=batch");
    unsigned count = 0;
    for (unsigned i=0; i<p.num_rows; ++i) {
        const auto& r = p.rows[i];
        batch_index[i] = r.write_mask && r.sample && !r.stop_after ? count++ : HDLAB_NONE;
    }
    if (!count) { submit.end(); return live_model->finish(); }
    if (count > max_draws) return false;
    auto* inputs = static_cast<SampleInput*>(pinned_main.data);
    auto* buffers = reinterpret_cast<SampleBuffers*>(inputs+count);
    auto* device_inputs = reinterpret_cast<SampleInput*>(d_logits_ptrs);
    auto* device_buffers = reinterpret_cast<SampleBuffers*>(device_inputs+count);
    const DrawLayout layout(count,config.logprobs_k);
    auto* device_base = reinterpret_cast<char*>(d_batch_out);
    auto* host_base = reinterpret_cast<char*>(h_batch_out);
    auto* codes = reinterpret_cast<SampleStatus*>(device_base+layout.codes);
    h_batch_code = reinterpret_cast<SampleStatus*>(host_base+layout.codes);
    auto* tops = reinterpret_cast<Logprob*>(device_base+layout.tops);
    h_batch_top = reinterpret_cast<Logprob*>(host_base+layout.tops);
    const size_t upload_bytes = count*(sizeof(SampleInput)+sizeof(SampleBuffers));
    const uint32_t* shared_mask = nullptr;
    unsigned stride = vocab/count;
    if (!stride) return false;
    for (unsigned i=0; i<p.num_rows; ++i) {
        unsigned j = batch_index[i];
        if (j == HDLAB_NONE) continue;
        const auto& r = p.rows[i];
        const auto& d = p.slots[r.slot_index];
        const auto& a = d.sampler;
        // Verify siblings share a counter. Only ancestors advance it.
        const uint64_t depth = p.step_kind == 4 ? r.position-d.committed_pos : 0;
        uint64_t offset = a.rng_offset;
        if (a.temperature) offset += std::min(depth,UINT64_MAX-offset);
        inputs[j] = {live_model->scores(i),vocab,nullptr,{},{},
            {a.temperature,a.top_p,a.min_p,a.repetition_penalty,a.presence_penalty,
             a.frequency_penalty,a.top_k,a.logprobs_k,bool(a.logprobs_requested),a.rng_seed,offset}};
        if (const auto* q = tx[r.slot_index].proposals; q && i-d.row_start < d.draft_k)
            inputs[j].proposal = q+(i-d.row_start);
        if (has_penalty(a)) {
            auto* dst = host_history[j].counts;
            std::memcpy(dst,slots[d.slot_id].counts.data(),sizeof(History::counts));
            unsigned node = i;
            for (unsigned steps = 0; steps < d.row_count; ++steps) {
                if (node < d.row_start || node > i) return false;
                const uint32_t tok = uint32_t(p.input_token_ids[node]);
                if (tok < vocab) ++dst[tok];
                if (node == d.row_start) break;
                // Only verification supplies a tree. Prefill is contiguous.
                const unsigned parent = p.step_kind == 4 ? p.rows[node].parent_row : node-1;
                if (parent >= node) return false;
                node = parent;
            }
            inputs[j].counts = mapped_history[j].counts;
        }
        if (r.grammar_index != HDLAB_NONE) {
            const auto* mask = static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr);
            if (!shared_mask) shared_mask = mask;
            if (mask == shared_mask || !std::memcmp(mask,shared_mask,sizeof(History::mask))) {
                inputs[j].lang_guard = {device->mask,vocab/32};
            } else {
                std::memcpy(host_history[j].mask,mask,sizeof(History::mask));
                inputs[j].grammar = {mapped_history[j].mask,vocab/32};
            }
        }
        buffers[j] = {device->scratch+j*stride,stride,tops+size_t(j)*config.logprobs_k,config.logprobs_k};
    }
    if (shared_mask && !upload_device_mask(shared_mask,upload_bytes)) return false;
    if (!gpu(cudaMemcpyAsync(device_inputs,inputs,upload_bytes,cudaMemcpyHostToDevice,stream)) ||
        !gpu(launch_sample_parallel(device_inputs,device_buffers,d_batch_out,codes,count,stream))) return false;
    timetable::mark(stream);
    const size_t bytes = layout.bytes;
    if (!gpu(cudaMemcpyAsync(h_batch_out,d_batch_out,bytes,cudaMemcpyDeviceToHost,stream))) return false;
    submit.end();
    return gpu(timetable::sync(stream)) && live_model->ingest_ok();
}

bool Driver::Impl::sample_batch(const StepPlanC& p) {
#ifdef HDLAB_DEVICE_CHAIN
    if (use_chain) return sample_chain(p);
#endif
    if (parallel_sampler_enabled()) return parallel_batch(p);
    timetable::Span submit("drv_sample_submit","kind=batch");
    // Keep the results separate from pinned_main across intervening fallback draws.
    auto** ptrs = static_cast<const float**>(pinned_main.data);
    std::fill_n(batch_index.begin(),p.num_rows,HDLAB_NONE);
#ifndef HDLAB_QWEN38_LINK_BATCH
    if (!launch_greedy_batch) { submit.end(); return live_model->finish(); }
#endif
    unsigned count = 0;
    uint32_t shared_idx = HDLAB_NONE;
    const uint32_t* shared_host_mask = nullptr;
    bool has_group = false;
    for (unsigned row = 0; row < p.num_rows; ++row) {
        const auto& r = p.rows[row];
        if (!r.write_mask || !r.sample || r.stop_after) continue;
        const auto& a = p.slots[r.slot_index].sampler;
        if (a.temperature != 0.f || has_penalty(a) || a.logprobs_requested) continue;
        const uint32_t* row_mask = r.grammar_index == HDLAB_NONE
            ? nullptr
            : static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr);
        if (!has_group) {
            has_group = true;
            shared_idx = r.grammar_index;
            shared_host_mask = row_mask;
        } else if ((row_mask == nullptr) != (shared_host_mask == nullptr)) {
            continue;
        } else if (row_mask && r.grammar_index != shared_idx && row_mask != shared_host_mask &&
                   std::memcmp(row_mask, shared_host_mask, sizeof(device->mask)) != 0) {
            continue;
        }
        if (count >= max_draws) return false;
        batch_index[row] = count;
        ptrs[count++] = live_model->scores(row);
    }
    if (!count) { submit.end(); return live_model->finish(); }
    const uint32_t* d_mask = nullptr;
    uint32_t mask_words = 0;
    if (shared_host_mask) {
        const size_t mask_off = (count*sizeof(*ptrs) + 63u) & ~size_t(63u);
        if (!upload_device_mask(shared_host_mask, mask_off)) return false;
        d_mask = device->mask;
        mask_words = vocab/32;
    }
    static_assert(alignof(SampleOutput) >= alignof(SampleStatus) &&
                  sizeof(SampleOutput) % alignof(SampleStatus) == 0);
    // Pack statuses directly after the active outputs for a single download.
    auto* d_batch_code = reinterpret_cast<SampleStatus*>(d_batch_out+count);
    h_batch_code = reinterpret_cast<SampleStatus*>(h_batch_out+count);
    const size_t bytes = count*(sizeof(SampleOutput)+sizeof(SampleStatus));
    if (!gpu(cudaMemcpyAsync(d_logits_ptrs,ptrs,count*sizeof(*ptrs),cudaMemcpyHostToDevice,stream)) ||
        !gpu(launch_greedy_batch(d_logits_ptrs,d_batch_out,d_batch_code,count,
                                   device->scratch,sizeof(device->scratch),d_mask,mask_words,stream))) return false;
    timetable::mark(stream);
    if (!gpu(cudaMemcpyAsync(h_batch_out,d_batch_out,bytes,cudaMemcpyDeviceToHost,stream))) return false;
    submit.end();
    if (!gpu(timetable::sync(stream))) return false;
    return live_model->ingest_ok();
}
#endif
#endif

bool Driver::Impl::execute(const StepPlanC& p, unsigned i, StepResultC& out) {
    const auto& d = p.slots[i];
    auto& a = d.sampler;
    auto& res = out.results[i];
    res = record<SlotResultC>();
    res.slot_id = d.slot_id;
    res.seq_id = d.seq_id;
    res.slot_generation = d.slot_generation;
    res.cache_salt = d.cache_salt;
    res.next_rng_offset = a.rng_offset;
    res.token_start = out.num_tokens;
    res.pending_index = HDLAB_NONE;
    res.new_committed_pos = res.rollback_token_cursor = res.state_restore_cursor = d.committed_pos;
    if (p.step_kind == 0) return true;
    if (p.step_kind == 3) return propose(p,i,out);
    auto& s = slots[d.slot_id];
    auto& t = tx[i];
    const bool verify = p.step_kind == 4;
    if (!live_model && !forward(p,i)) return false;
    if (live_model && p.step_kind == 1) {
        if (!wait_ple()) return false;
        if (t.prefilled) {
            res.new_committed_pos = res.rollback_token_cursor = res.state_restore_cursor = t.state->cut;
            return true;
        }
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    auto advance_live = [&](unsigned at) {
        const auto& row = p.rows[at];
        if (verify && !delta.empty() && row.position%pool_ratio == 0)
            std::fill_n(t.state->pool_axes,3,int32_t(row.position+delta[d.slot_id]));
        auto token = uint32_t(p.input_token_ids[at]);
        advance(t.state->tail,token,row.position);
        t.state->prefix = digest(&token,sizeof(token),t.state->prefix);
        ++t.state->cut;
        ++t.writes;
        return true;
    };
#endif
#ifdef HDLAB_DEVICE_CHAIN
    if (live_model && (verify || p.step_kind == 2) && use_chain) {
        const auto& e = *result;
        res.accepted_count = e.accepted;
        res.finish_reason = e.finish;
        res.next_rng_offset = e.offset;
        res.token_count = e.count;
        for (unsigned r = 0; r <= e.accepted; ++r) {
            if (verify) path[r] = r;
            advance_live(r);
        }
        if (verify) t.confidence = float(e.accepted)/d.draft_k;
        for (unsigned r = 0; r < e.count; ++r) {
            auto& item = out.tokens[r];
            item = record<TokenResultC>();
            item.source_row = r;
            item.token_id = int32_t(e.ids[r]);
            item.logprob = e.logp[r];
            item.rng_offset = a.rng_offset+(a.temperature > 0 ? r+1 : 0);
            item.flags = r < e.accepted ? 1 : 2;
        }
        out.num_tokens = e.count;
        if (e.count > e.accepted) res.pending_index = e.accepted;
        res.new_committed_pos = res.rollback_token_cursor = res.state_restore_cursor = e.pos;
        return t.state->cut == e.pos;
    }
#endif
    const bool penalize = has_penalty(a);
    if (penalize) counts = s.counts;
    auto remaining = a.remaining_tokens;
    unsigned index = d.row_start;
    const auto end = d.row_start+d.row_count;
    // Scores are private. Only the selected path consumes RNG and affects penalties.
    while (index < end) {
        const auto& row = p.rows[index];
        if (!row.write_mask) break;
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model && !advance_live(index)) return false;
#endif
        const auto last = active[index].last;
        if (penalize) ++counts[uint32_t(p.input_token_ids[index])];
        if (!row.sample) { ++index; continue; }
        if (row.stop_after || (verify && !remaining)) {
            res.finish_reason = row.stop_after ? 2 : 3;
            break;
        }
        SampleOutput draw{};
#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
        if (live_model && (p.step_kind == 2 || p.step_kind == 4) && batch_index[index] != HDLAB_NONE) {
            if (h_batch_code[batch_index[index]] != SampleStatus::Ok) return false;
            draw = h_batch_out[batch_index[index]];
            if (!a.temperature) draw.next_rng_offset = res.next_rng_offset;
            if (draw.top_count)
                std::copy_n(h_batch_top+size_t(batch_index[index])*config.logprobs_k,
                            draw.top_count,top.data());
        } else
#endif
        if (!sample(p,index,last,res.next_rng_offset,draw)) return false;
        auto& item = out.tokens[out.num_tokens];
        item = record<TokenResultC>();
        item.source_row = index;
        item.token_id = int32_t(draw.chosen.token);
        item.logprob = draw.chosen.logprob;
        item.rng_offset = draw.next_rng_offset;
        res.next_rng_offset = draw.next_rng_offset;
        item.topk_offset = out.num_topk;
        item.topk_count = draw.top_count;
        for (unsigned k = 0; k < draw.top_count; ++k) {
            auto& lp = out.topk[out.num_topk++];
            lp = record<LogprobC>();
            lp.token_id = int32_t(top[k].token);
            lp.logprob = top[k].logprob;
        }
        if ((a.stop_flags&1) && draw.chosen.token == eos_id) res.finish_reason = 1;
        if (a.stop_flags&2)
            for (unsigned k = 0; k < a.stop_count; ++k)
                if (p.stop_ids[a.stop_start+k] == item.token_id) res.finish_reason = 2;
        unsigned child = end;
        if (verify) {
            draws[index] = {draw.chosen.token,a.temperature > 0,bool(res.finish_reason)};
            for (unsigned j = index+1; j < end; ++j)
                if (nodes[j].parent_row == index && nodes[j].token == draw.chosen.token) {
                    child = j;
                    break;
                }
        }
        item.flags = child == end ? 2 : 1;
        if (child == end) res.pending_index = out.num_tokens;
        ++out.num_tokens;
        ++res.token_count;
        if (remaining && !--remaining && !res.finish_reason) res.finish_reason = 3;
        if (child < end && res.finish_reason) {
#if HDLAB_ENABLE_QUANT_FITQ10
            if (live_model && !advance_live(child)) return false;
#endif
            break;
        }
        index = child;
    }
    if (verify) {
        auto first = d.row_start;
        VerifyBatch batch{VerifyKind(d.verify_kind),first,d.draft_k,d.committed_pos,
            {nodes.data()+first,d.row_count},{p.verify_words+p.rows[first].verify_word_start,
            d.row_count*ceil_div(d.row_count,32)}};
        VerifyResult verified;
        path[first] = first;
        if (!verify_path(batch,{draws.data()+first,d.row_count},a.remaining_tokens,a.rng_offset,
                         {path.data()+first+1,d.draft_k},verified) ||
            verified.next_rng_offset != res.next_rng_offset) return false;
        res.accepted_count = verified.accepted_count;
        t.writes = 1+verified.accepted_count;
        if (!live_model && (d.verify_kind != 1 || verified.accepted_count != d.draft_k)) replay(d,i);
        if (verified.cut != t.state->cut) return false;
        // Use the learned head's mean for its pending block. The asset-free
        // predictor and suffix floor use observed acceptance as feedback.
        t.confidence = float(verified.accepted_count)/d.draft_k;
#if HDLAB_ENABLE_DRAFTER
        if (client && same_owner(tap_owner,s.owner) && tap_cut == s.state->cut &&
            client->candidate_count() == d.draft_k && client->mean_confidence() >= 0)
            t.confidence = client->mean_confidence();
#endif
    }
    res.new_committed_pos = res.rollback_token_cursor = res.state_restore_cursor = t.state->cut;
    return true;
}

void Driver::Impl::commit(const StepPlanC& p, unsigned i) {
    const auto& d = p.slots[i];
    auto& s = slots[d.slot_id];
    auto& t = tx[i];
    if (p.step_kind != 3) s.proposal.valid = false;
    if (d.op == 1 || d.op == 2) {
        for (auto ref : s.map) release_page(pages[ref.id]);
        s.map.clear();
        s.owner = identity(d);
        s.live = d.op == 1;
        s.role = d.role;
        state_generation[d.state_slot_id] = d.state_generation;
        *s.state = {};
#if HDLAB_ENABLE_DRAFTER
        if (client) client->ring(d.slot_id)->reset();
        if (floors) {
            auto& floor = floors[d.slot_id];
            DrafterConfig cfg{};
            cfg.token_recycling = options.token_recycling;
            floor.init(cfg,{});
        }
#endif
        s.seed = 0;
        if (!delta.empty()) delta[d.slot_id] = 0;
        if (mtp) mtp[d.slot_id] = {};
        std::fill(s.counts.begin(),s.counts.end(),0);
        return;
    }
    if (d.op == 3) {
        for (unsigned j = 0; j < d.sampler.history_count; ++j)
            ++s.counts[p.history[d.sampler.history_start+j]];
        s.seed += d.sampler.history_count;
        return;
    }
    if (p.step_kind == 3 || !t.writes) return;
    for (unsigned j = 0; j < t.copies; ++j) {
        const auto& c = copies[t.copy_start+j];
        release_page(pages[c.src.id]);
        pages[c.dst.id] = {c.dst.generation,true,false,false,1,true};
        auto from = c.src.id*64, to = c.dst.id*64;
        std::copy_n(page_ids.data()+from,c.valid_tokens,page_ids.data()+to);
        std::fill(page_ids.data()+to+c.valid_tokens,page_ids.data()+to+64,0);
        if (!live_model) {
            std::copy_n(kv.data()+from*sources,c.valid_tokens*sources,kv.data()+to*sources);
            std::fill(kv.data()+(to+c.valid_tokens)*sources,kv.data()+(to+64)*sources,Cell{});
        }
        s.map[c.page_index] = c.dst;
    }
    for (unsigned j = 0; j < d.page_count; ++j) {
        auto ref = additions[d.page_start+j];
        const bool live = s.map.size() < ceil_div(t.state->cut,page_tokens);
        // Unused DSpark reservations retain their generation for the next
        // step. Only the committed prefix publishes a page lease.
        if (!live && desc->dspark) continue;
        pages[ref.id] = {ref.generation,live,false,false,uint32_t(live),live};
        if (live) s.map.push_back(ref);
    }
    // Ordinary live rows are a validated contiguous prefix. Publish one
    // page fragment at a time, preserving the per-token penalty histogram.
    const bool dense = live_model && !d.verify_kind
#if HDLAB_ENABLE_DRAFTER
        && (!client || desc->dspark) && !floors
#endif
        ;
    if (dense) {
        for (unsigned j = 0; j < t.writes;) {
            const auto pos = s.state->cut+j;
            const unsigned n = std::min(t.writes-j,unsigned(page_tokens-pos%page_tokens));
            const auto ix = s.map[pos/page_tokens].id*page_tokens+pos%page_tokens;
            const auto* ids = p.input_token_ids+d.row_start+j;
            std::copy_n(ids,n,page_ids.data()+ix);
            for (unsigned k = 0; k < n; ++k) ++s.counts[ids[k]];
            j += n;
        }
    } else for (unsigned j = 0; j < t.writes; ++j) {
        const auto pos = s.state->cut+j;
        const auto ix = s.map[pos/64].id*64+pos%64;
        const auto row = d.verify_kind ? path[d.row_start+j] : d.row_start+j;
        page_ids[ix] = live_model ? p.input_token_ids[row] : journal_ids[row];
#if HDLAB_ENABLE_DRAFTER
        if (client && !desc->dspark) client->publish(d.slot_id,pos,page_ids[ix]);
        if (floors && pos) {
            const auto prev = s.map[(pos-1)/64].id*64+(pos-1)%64;
            floors[d.slot_id].remember(page_ids[prev],page_ids[ix]);
        }
#endif
        ++s.counts[page_ids[ix]];
        if (!live_model) std::copy_n(journal.data()+uint64_t(row)*sources,sources,kv.data()+ix*sources);
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    if (live_model) live_model->commit(d.slot_id,i);
#endif
    if (d.verify_kind) {
        std::swap(s.state,shadows[i]);
        if (d.verify_kind == 1 && t.writes == d.row_count) ++stats.shadow_commits;
    } else copy_state(*s.state, *t.state, bool(live_model));
    s.seed = s.state->cut;
    if (!delta.empty()) delta[d.slot_id] = tmp_delta[i];
    if (mtp) mtp[d.slot_id] = tmp_mtp[i];
}

StatusC Driver::step(const GroupC& g, const StepPlanC& p, StepResultC& out) {
    const timetable::Context trace_context{p.step_epoch,p.num_rows};
    timetable::Span total("drv_step_total","",trace_context);
    struct Reset {
        ~Reset() {
            if (!timetable::sink) return;
            timetable::current = {};
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
            if (auto* events = timetable::events) {
                events->active = nullptr;
                events->recorded = false;
                timetable::events = nullptr;
            }
#endif
        }
    } reset;
    if (timetable::sink) {
        timetable::current = trace_context;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (impl_) timetable::events = impl_->timing.get();
#endif
    }
    timetable::Span prepare("drv_meta_add","kind=prepare");
    if (!impl_) return status(5);
    auto& b = *impl_;
    const auto active_epoch = b.submitted;
    const bool valid = b.owns(g) && b.sealed() && p.generation == g.generation &&
        p.layout_id == b.desc->layout_id && p.group_epoch == 1 &&
        p.step_epoch > active_epoch && !p.collective_seq;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    const bool fenced = b.fault != cudaSuccess;
#else
    constexpr bool fenced = false;
#endif
    // Prepare writes private host journals. The queued proposal uses the
    // draft ring, model scratch and pinned_main_. Drain even rejected calls
    // before staging uploads or starting the gather worker.
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    const bool can_prepare = valid && !fenced && !b.proposal_failed;
#else
    const bool can_prepare = valid && !fenced;
#endif
    const auto code = can_prepare ? b.prepare(p,out) : 0u;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    const bool hit = can_prepare && !code && p.step_kind == 3 && p.num_slots == 1 &&
                     !p.slots[0].sampler.temperature && b.queued.matches(p,active_epoch);
    if (!b.drain_proposal(hit))
        return status(10,"DSpark proposal completion failed");
    b.proposal_hit = hit;
#endif
    if (!valid) return status(5);
    if (fenced) return status(10,"device fenced after CUDA failure");
    b.submitted = p.step_epoch;
    if (code) return status(code,"step rejected before execution");

#ifdef HDLAB_DEVICE_CHAIN
    b.use_chain = b.eligible(p);
#if HDLAB_ENABLE_DRAFTER
    b.device_chained = false;
#endif
#endif
    if (!b.stage(p) || !b.prepare_images(p)) {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (b.fault != cudaSuccess) return status(10,"CUDA staging failed");
#endif
        return status(1,"invalid staging or vision payload");
    }
    prepare.end();
    if (p.step_kind == 1 || p.step_kind == 2 || p.step_kind == 4) {
        timetable::Span ple_prep("drv_ple_prep","kind=schedule");
        b.ready = false;
        b.gather_step = &p;
#ifdef HDLAB_DEVICE_CHAIN
        if (!(p.step_kind == 1 && b.direct) && b.schedule_ple(p)) {
            b.gathered_ok = true;
        } else
#endif
        {
            b.gather_state = Impl::GatherRows;
            b.gather_state.notify_one();
        }
    }
    out.num_results = out.num_tokens = out.num_topk = 0;
#if HDLAB_ENABLE_QUANT_FITQ10
    if (b.live_model && b.gather_step) {
        bool ok = b.forward_live(p);
        if (ok) {
            // The compact download also fences the preceding forward work.
#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
            if (p.step_kind == 2 || p.step_kind == 4) ok = b.sample_batch(p);
            else
#endif
            {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
                timetable::mark(b.stream);
#endif
                ok = b.live_model->finish();
            }
#ifdef HDLAB_DEVICE_CHAIN
            if (ok && b.used_uva && !b.use_chain && b.host_bad_ple &&
                std::atomic_ref(*b.host_bad_ple).load(std::memory_order_acquire) != 0)
                ok = false;
#endif
        }
        if (!ok) {
            if (b.gather_step) b.wait_ple();
#ifdef HDLAB_DEVICE_CHAIN
            if (b.used_uva) {
                timetable::Span wait("drv_sync_wait","kind=ple_event");
                cudaEventSynchronize(b.ple_event);
            }
#endif
            b.live_model->finish();
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
            if (b.fault != cudaSuccess) {
                auto error = status(10,"CUDA batch execution failed");
                error.native_code = int(b.fault);
                return error;
            }
#endif
            return status(8,"Qwen batch execution failed");
        }
    }
#endif
    timetable::Span commit_span("drv_post_commit");
    auto drain_chain = [&] {
#if HDLAB_ENABLE_QUANT_FITQ10 && HDLAB_ENABLE_DRAFTER
        if (b.device_chained) b.live_model->finish();
#endif
    };
    for (unsigned i = 0; i < p.num_slots; ++i) {
        if (!b.execute(p,i,out)) {
            drain_chain();
            if (b.gather_step) b.wait_ple();
            out.num_tokens = out.num_topk = 0;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
            if (b.fault != cudaSuccess) {
                auto error = status(10,"CUDA execution failed");
                error.native_code = int(b.fault);
                return error;
            }
#endif
            return status(8,"private step rejected");
        }
    }
    if (b.gather_step && !b.wait_ple()) {
        drain_chain();
        return status(8,"table gather failed");
    }
#if HDLAB_ENABLE_DRAFTER
    if (b.capture_tap && !b.desc->dspark) {
        for (size_t k = 0; k < b.tap.layer_ids.size(); ++k) {
            auto* ptr = b.activations.data()+uint64_t(k)*b.rows*hidden;
            StorageView plane{ptr,2ULL*p.num_rows*hidden,2*hidden,2,Dtype::Bf16};
            if (!b.desc->model.drafter->tap_hidden(b.tap,plane,{})) return status(9);
            ++b.stats.taps;
        }
        b.tap_owner = identity(p.slots[0]);
        b.tap_cut = p.slots[0].committed_pos+b.tap.first_row+b.tap.row_count;
    }
#endif
    if (p.step_kind == 4 && !b.desc->dspark) {
        // All samplers succeeded. Pass only accepted draft IDs, excluding
        // the pending root, unmatched siblings and the next target draw.
        for (unsigned i = 0; i < p.num_slots; ++i) {
            const auto first = p.slots[i].row_start;
            const auto n = out.results[i].accepted_count;
            for (unsigned j = 0; j < n; ++j)
                b.proposal[j] = b.journal_ids[b.path[first+j+1]];
#if HDLAB_ENABLE_DRAFTER
            if (b.client && !b.client->select(p.slots[i].slot_id,b.journal_ids[first]))
                return status(8);
#endif
            if (!b.desc->model.drafter->update({b.proposal.data(),n},b.tx[i].confidence,
                                               {b.draft_ws.data(),b.draft_ws.size(),nullptr})) {
                out.num_tokens = out.num_topk = 0;
                return status(8,"drafter rejected verified prefix");
            }
        }
    }
#if HDLAB_ENABLE_QUANT_FITQ10
#if HDLAB_ENABLE_DRAFTER
    const bool chained = b.device_chained;
#else
    constexpr bool chained = false;
#endif
    if (b.live_model && p.step_kind == 4) {
        for (unsigned i = 0; i < p.num_slots; ++i) {
            const auto& d = p.slots[i];
            const unsigned count = b.tx[i].writes;
            if (!chained && !b.live_model->accept(i,{b.path.data()+d.row_start,count}))
                return status(8,"Qwen state replay failed");
            if (d.verify_kind == 2 || count != d.row_count) b.stats.replay_rows += count;
        }
    }
    // Replay and ingestion share the main stream. Fast DSpark checks the
    // sticky error at the next proposal or sampler fence, before returning results.
    bool finish_verify = b.live_model && p.step_kind == 4;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    if (b.capture_tap && b.desc->dspark) {
        unsigned count = 0;
        for (unsigned i = 0; i < p.num_slots; ++i) {
            const auto& d = p.slots[i];
            if (b.tx[i].writes && b.client->ring(d.slot_id)->committed() == d.committed_pos)
                b.ingest_slots[count++] = {b.client->ring(d.slot_id),d.committed_pos,i,b.tx[i].writes};
        }
        if (chained) {
            if (count != 1 || !b.ingest_slots[0].ring->advance_committed(b.tx[0].writes)) {
                drain_chain();
                return status(10,"DSpark cursor commit failed");
            }
#ifdef HDLAB_QWEN38_HOST_TEST
        } else if (!b.live_model) {
            for (unsigned j = 0; j < count; ++j) {
                const auto& slot = b.ingest_slots[j];
                const auto& d = p.slots[slot.tx];
                for (unsigned r = 0; r < slot.count; ++r)
                    if (!b.client->publish(d.slot_id,slot.pos+r,p.input_token_ids[d.row_start+r]))
                        return status(10,"synthetic DSpark ingestion failed");
            }
#endif
        } else if (count && !b.live_model->ingest_dspark_slots({b.ingest_slots.data(),count}))
            return status(10,"DSpark context ingestion failed");
        // A skipped graph still owns the pinned result slot until its DMA ends.
        if (count) finish_verify = chained && (out.results[0].finish_reason ||
            out.results[0].new_committed_pos >= context || out.results[0].pending_index >= out.num_tokens);
        for (unsigned i = 0; i < p.num_slots; ++i)
            b.stats.dspark_accepted_tokens += out.results[i].accepted_count;
        b.stats.taps += b.options.tap_layers.size();
    }
#endif
    if (finish_verify && !b.live_model->finish())
        return status(10,"Qwen verify commit failed");
#endif
    for (unsigned i = 0; i < p.num_slots; ++i) b.commit(p,i);
    out.generation = g.generation;
    out.group_epoch = 1;
    out.step_epoch = p.step_epoch;
    out.next_collective_seq = 0;
    out.num_results = p.num_slots;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    // Do not overlap a transfer (including restore publication in poll).
    if (p.step_kind == 4 && p.num_slots == 1 && !p.slots[0].sampler.temperature && b.desc->dspark && b.capture_tap &&
        !b.op.op_id && b.desc->exec_mode == ExecMode::Fast && b.live_model->can_queue_dspark()) {
        const auto& r = out.results[0];
        if (!r.finish_reason && r.pending_index < out.num_tokens && r.new_committed_pos < context) {
            const auto root = out.tokens[r.pending_index].token_id;
            const auto& ring = *b.client->ring(r.slot_id);
            const auto& policy = b.desc->policy;
            if (ring.committed() != r.new_committed_pos ||
                !Live::eligible_dspark(ring,{policy.draft_window_cap,policy.draft_sink_tokens},root))
                return status();
            if (!chained && !b.live_model->queue_dspark(ring,root)) {
                // Commit is already visible. Never allow a retry on this session.
                b.proposal_failed = true;
                if (!b.live_model->finish())
                    return status(10,"DSpark proposal submission and stream fence failed");
                return status(10,"DSpark proposal submission failed");
            }
            b.queued = {identity(p.slots[0]),r.new_committed_pos,p.step_epoch,root};
#ifdef HDLAB_DEVICE_CHAIN
            if (b.ahead) b.prefetch(b.slots[r.slot_id].state->tail,r.new_committed_pos,root,{});
#endif
        }
    }
#endif
    return status();
}

void Driver::Impl::run_io() {
#if HDLAB_ENABLE_QUANT_FITQ10 && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
    // Synthetic bundles are host-only. Live owns the dedicated offload stream
    // and staging slot. Exercise them on this worker before announcing Idle.
    if (live_model && (cudaSetDevice(device_id) != cudaSuccess || !live_model->warmup_io())) {
        io = Stop;
        io.notify_one();
        return;
    }
#endif
    io = Idle;
    io.notify_one();
    for (;;) {
        unsigned state = io.load();
        if (state == Stop) return;
        if (state != Ready) {
            io.wait(state);
            continue;
        }
        io = Working;
        const bool is_vram = (transfer.direction == 2 || transfer.direction == 3);
        io_ok = !canceled && (is_vram ? bundle_vram() : bundle());
        io = Done;
        io.notify_all();
    }
}

bool Driver::Impl::bundle_vram() {
    const auto& o = transfer;
    const auto& model = desc->model;
    const bool load = o.direction == 3;
    const abi::VramLayout v(o,model.page_bytes);
    const auto* refs = o.pages+v.state_start;
    const auto first = refs[0].id;
    auto& slot = slots[o.slot_id];
    if (model.S_slot > UINT32_MAX || desc->draft_bundle_bytes > UINT32_MAX ||
        sizeof(QwenVramStateHeader)+model.S_slot+desc->draft_bundle_bytes > o.shm_bytes) return false;
    QwenVramStateHeader h{};
    h.magic = 0x31565148;
    h.version = 1;
    h.layout_id = o.layout_id;
    h.weights_digest = options.weights.digest;
    h.tokenizer_digest = options.weights.tokenizer_digest;
    h.vision_digest = options.weights.vision_digest;
    h.drafter_digest = options.weights.sidecar_digest;
    h.generation = group.generation;
    h.bundle_id = o.bundle_id;
    h.bundle_generation = o.bundle_generation;
    h.cache_salt = o.cache_salt;
    h.namespace_epoch = o.namespace_epoch;
    h.cut = uint32_t(o.anchor_pos);
    h.state_bytes = uint32_t(model.S_slot);
    h.draft_ring_bytes = uint32_t(desc->draft_bundle_bytes);
#if HDLAB_ENABLE_DRAFTER
    if (!load && h.draft_ring_bytes && client->ring(o.slot_id)->committed() != h.cut)
        h.draft_ring_bytes = 0;
#endif
    h.state_page_count = uint32_t(v.state_count);
    h.kv_pages_digest = v.kv_digest(o,[&](size_t j) { return slot.map[j].id; });
    if (load) {
        QwenVramStateHeader saved{};
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model) {
            if (!live_model->read_vram_header(first,&saved,sizeof(saved))) return false;
        } else
#endif
            saved = synthetic_headers[first];
        if (saved.tail_count > 2 || (saved.last_eos != UINT32_MAX && saved.last_eos >= h.cut)) return false;
        if (saved.draft_ring_bytes && saved.draft_ring_bytes != h.draft_ring_bytes) return false;
        h.draft_ring_bytes = saved.draft_ring_bytes;
        h.prefix = saved.prefix;
        h.last_eos = saved.last_eos;
        h.tail_count = saved.tail_count;
        std::copy_n(saved.tail,2,h.tail);
        std::copy_n(saved.pool_axes,3,h.pool_axes);
        h.rope_delta = saved.rope_delta;
        h.header_checksum = digest(&h,offsetof(QwenVramStateHeader,header_checksum));
        if (std::memcmp(&saved,&h,sizeof(h))) return false;
        restored = live_model ? State{} : synthetic_states[first];
        restored.cut = h.cut;
        restored.prefix = h.prefix;
        restored.tail = {h.last_eos == UINT32_MAX ? HDLAB_NO_POS : h.last_eos,
                         {h.tail[0],h.tail[1]},h.tail_count};
        std::copy_n(h.pool_axes,3,restored.pool_axes);
        if (!delta.empty()) *restored_delta = h.rope_delta;
        if (mtp) *restored_mtp = synthetic_mtp[first];
    } else {
        const auto& state = *slot.state;
        h.prefix = state.prefix;
        h.last_eos = uint32_t(state.tail.last_eos);
        h.tail_count = uint16_t(state.tail.count);
        std::copy_n(state.tail.ids,2,h.tail);
        std::copy_n(state.pool_axes,3,h.pool_axes);
        h.rope_delta = delta.empty() ? 0 : delta[o.slot_id];
        h.header_checksum = digest(&h,offsetof(QwenVramStateHeader,header_checksum));
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model) {
            if (!live_model->write_vram_header(first,&h,sizeof(h))) return false;
        } else
#endif
        {
            synthetic_headers[first] = h;
            synthetic_states[first] = state;
            if (mtp) synthetic_mtp[first] = mtp[o.slot_id];
        }
    }
    if (v.tail) {
        const auto* pair = refs-2;
        const auto src = pair[load].id, dst = pair[!load].id;
        const unsigned valid = h.cut%64;
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model) {
            if (!live_model->copy_page_d2d(dst,src,valid)) return false;
        } else
#endif
        {
            std::copy_n(kv.data()+src*64*sources,valid*sources,kv.data()+dst*64*sources);
            std::fill_n(kv.data()+(dst*64+valid)*sources,(64-valid)*sources,Cell{});
        }
        std::copy_n(page_ids.data()+src*64,valid,page_ids.data()+dst*64);
        std::fill_n(page_ids.data()+dst*64+valid,64-valid,0);
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    if (live_model) {
        if (load ? !live_model->copy_state_from_pages(o.slot_id,refs,h.state_page_count,sizeof(h),model.S_slot)
                 : !live_model->copy_state_to_pages(o.slot_id,refs,h.state_page_count,sizeof(h),model.S_slot))
            return false;
    }
#endif
#if HDLAB_ENABLE_DRAFTER
    if (h.draft_ring_bytes) {
        auto* ring = client->ring(o.slot_id);
        if (!load && !ring->transfer(draft_image,h.cut,false)) return false;
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model) {
            if (!live_model->exchange_vram(refs,h.state_page_count,sizeof(h)+model.S_slot,
                                           draft_image.data(),draft_image.size(),load,true)) return false;
        } else
#endif
        {
            // Spread the synthetic ring across the same snapshot page list.
            const size_t stride = ceil_div(draft_image.size(),v.state_count);
            for (size_t pos = 0; pos < draft_image.size(); pos += stride) {
                auto* data = synthetic_draft.data()+refs[pos/stride].id*stride;
                const size_t n = std::min(stride,draft_image.size()-pos);
                if (load) std::memcpy(draft_image.data()+pos,data,n);
                else std::memcpy(data,draft_image.data()+pos,n);
            }
        }
        if (load && !ring->transfer(draft_image,h.cut,true)) return false;
    } else if (load && desc->draft_bundle_bytes) {
        client->ring(o.slot_id)->reset();
        ++stats.dspark_ringless_restores;
    }
#endif
    return !canceled;
}

bool Driver::Impl::bundle() {
    const auto& o = transfer;
    auto& slot = slots[o.slot_id];
    const bool load = o.direction == 1;
    auto* base = shm+o.shm_offset;
    const auto& model = desc->model;
    BundleHeader h{};
    auto* entries = base+sizeof(h);
    const size_t directory_bytes = model.state.size()*sizeof(SectionEntry);
    if (load) {
        std::memcpy(&h,base,sizeof(h));
        const auto expected = h.checksum;
        h.checksum = 0;
        if (digest(entries,directory_bytes,digest(&h,sizeof(h))) != expected) return false;
        if (h.magic != 0x31544e42414c4448ULL || h.layout != desc->layout_id ||
            h.kv_policy != policy_key(model.rht_kv) ||
            h.exec_mode != desc->exec_mode || h.math_flags != desc->math_flags ||
            h.generation != group.generation || h.bundle != o.bundle_id ||
            h.version != o.bundle_generation || h.salt != o.cache_salt ||
            h.epoch != o.namespace_epoch || h.cut != o.anchor_pos ||
            h.tail_count > 2 || h.sections != model.state.size() || h.page_count != o.page_count ||
            h.weights != options.weights.digest || h.tokenizer != options.weights.tokenizer_digest ||
            (config.vision && h.vision != options.weights.vision_digest) ||
            (config.draft_mask && h.drafter != options.weights.sidecar_digest)) return false;
        restored = {};
        restored.cut = h.cut;
        restored.prefix = h.prefix;
        restored.tail = {h.last_eos,{h.tail[0],h.tail[1]},h.tail_count};
    } else {
        // Live sections overwrite their payload through pinned_io_. Only
        // clear the directory, padding and fields without a live producer.
        std::memset(base,0,live_model && o.anchor_pos ? desc->state_offset : model.bundle_state_bytes[0]);
        if (live_model && o.anchor_pos) {
            size_t end = 0;
            for (const auto& part : model.state) {
                if (part.offset > end) std::memset(base+desc->state_offset+end,0,part.offset-end);
                end = part.offset+part.bytes;
                if (part.kind == StateKind::RopeDelta)
                    std::memset(base+desc->state_offset+part.offset,0,part.bytes);
            }
            // The draft ring initializes its own complete image.
            std::memset(base+desc->state_offset+end,0,model.S_slot-end);
        }
        h.magic = 0x31544e42414c4448ULL;
        h.layout = desc->layout_id;
        h.kv_policy = policy_key(model.rht_kv);
        h.exec_mode = desc->exec_mode;
        h.math_flags = desc->math_flags;
        h.generation = group.generation;
        h.bundle = o.bundle_id;
        h.version = o.bundle_generation;
        h.salt = o.cache_salt;
        h.epoch = o.namespace_epoch;
        h.cut = o.anchor_pos;
        h.prefix = slot.state->prefix;
        h.last_eos = slot.state->tail.last_eos;
        h.owner = o.slot_generation;
        h.state_owner = o.state_generation;
        h.tail_count = slot.state->tail.count;
        std::copy_n(slot.state->tail.ids,2,h.tail);
        h.sections = uint32_t(model.state.size());
        h.page_count = o.page_count;
        h.weights = options.weights.digest;
        h.tokenizer = options.weights.tokenizer_digest;
        if (config.vision) h.vision = options.weights.vision_digest;
        if (config.draft_mask) h.drafter = options.weights.sidecar_digest;
    }
    auto& state = load ? restored : *slot.state;
    uint32_t rec = 0, conv = 0, raw = 0;
    for (size_t i = 0; i < model.state.size(); ++i) {
        if (canceled) return false;
        const auto& part = model.state[i];
        auto* bytes = base+desc->state_offset+part.offset;
        SectionEntry e{desc->state_offset+part.offset,part.bytes,0,uint32_t(part.kind),part.layer};
        if (load) {
            e.checksum = digest_bulk(bytes,e.length);
            if (std::memcmp(entries+i*sizeof(e),&e,sizeof(e))) return false;
        }
        auto field = [&](size_t offset, void* data, size_t size) {
            if (load) std::memcpy(data,bytes+offset,size);
            else std::memcpy(bytes+offset,data,size);
        };
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model && part.kind != StateKind::RopeDelta) {
            if (load || h.cut) {
                if (!live_model->exchange_state(o.slot_id,part,bytes,load)) return false;
            }
        } else
#endif
        switch (part.kind) {
        case StateKind::Recurrent: {
            auto& value = state.recurrent[rec++];
            if (desc->bf16_state) {
                uint16_t bits = load ? 0 : bf16(value);
                field(0,&bits,sizeof(bits));
                if (load) value = quant::from_bf16(bits);
            } else field(0,&value,sizeof(value));
            break;
        }
        case StateKind::Convolution:
            for (unsigned j = 0; j < 3; ++j) field(j*channels*4,&state.conv[conv][j],4);
            ++conv;
            break;
        case StateKind::History:
            for (unsigned j = 0; j < 9; ++j)
                for (unsigned a = 0; a < 4; ++a)
                    field((j*channels+a*hidden)*4,&state.ple[j][a],4);
            break;
        case StateKind::IndexRing: {
            float* keys = part.layer == layers ? (load ? *restored_mtp : mtp[o.slot_id]).raw :
                                                state.raw[raw++];
            for (unsigned j = 0; j < pool_ratio; ++j) field(j*index_dim*4,keys+j,4);
            break;
        }
        case StateKind::MtpHidden: {
            auto& m = load ? *restored_mtp : mtp[o.slot_id];
            field(0,m.hidden_vector,hidden*2);
            field(hidden*2,&m.cut,8);
            field(hidden*2+8,&m.valid,8);
            if (load && (m.cut != h.cut || m.valid != bool(h.cut))) return false;
            break;
        }
        case StateKind::RopeDelta:
            field(0,load ? restored_delta.get() : &delta[o.slot_id],8);
            field(8,state.pool_axes,sizeof(state.pool_axes));
            break;
        default: return false;
        }
        if (!load) {
            e.checksum = digest_bulk(bytes,e.length);
            std::memcpy(entries+i*sizeof(e),&e,sizeof(e));
        }
    }
#if HDLAB_ENABLE_DRAFTER
    if (desc->draft_bundle_bytes) {
        auto data = base+desc->state_offset+model.S_slot;
        auto* ring = client->ring(o.slot_id);
        if (desc->dspark && load && !h.draft_checksum) {
            ring->reset();
            ++stats.dspark_ringless_restores;
        } else if (desc->dspark && !load && ring->committed() != h.cut) {
            std::memset(data,0,desc->draft_bundle_bytes);
            h.draft_checksum = 0;
        } else {
            if ((load && h.draft_checksum != digest_bulk(data,desc->draft_bundle_bytes)) ||
                !ring->transfer({data,desc->draft_bundle_bytes},h.cut,load)) return false;
            if (!load) h.draft_checksum = digest_bulk(data,desc->draft_bundle_bytes);
        }
    }
#endif
    uint64_t prefix = basis;
    for (unsigned j = 0; j < o.page_count; ++j) {
        if (canceled) return false;
        auto* page = base+model.bundle_state_bytes[0]+j*model.bundle_page_bytes[0];
        auto* data = page+sizeof(PageHeader);
        const uint64_t id = o.pages[j].id;
        const auto valid = std::min<uint64_t>(64,o.anchor_pos-j*64);
        PageHeader ph{};
        if (load) {
            std::memcpy(&ph,page,sizeof(ph));
            uint64_t sum = ph.checksum;
            ph.checksum = 0;
            if (ph.index != j || ph.valid != valid ||
                sum != digest_bulk(data,model.page_bytes,digest(&ph,sizeof(ph)))) return false;
        } else {
            if (!live_model) std::memset(data,0,model.page_bytes);
            ph.index = j;
            ph.valid = valid;
        }
#if HDLAB_ENABLE_QUANT_FITQ10
        if (live_model && !live_model->exchange_page(id,valid,data,load)) return false;
#endif
        for (unsigned k = 0; k < valid; ++k) {
            const auto ix = id*64+k;
            if (load) {
                if (uint32_t(ph.tokens[k]) >= vocab) return false;
                page_ids[ix] = ph.tokens[k];
            } else ph.tokens[k] = page_ids[ix];
            prefix = digest(&ph.tokens[k],4,prefix);
            if (live_model) continue;
            for (unsigned l = 0; l < sources; ++l) {
                auto& cell = kv[ix*sources+l];
                auto exchange = [&](auto* pages) {
                    auto& q = pages[l];
                    float zero = 0;
                    if (!exchange_channel(q.k[0],k,cell.k,load,true) ||
                        !exchange_channel(q.v[0],k,cell.v,load,rotate_v(model.rht_kv)) ||
                        !exchange_channel(q.k[1],k,zero,load,true) ||
                        !exchange_channel(q.v[1],k,zero,load,false)) return false;
                    if (k%4 == 3) {
                        if (load) cell.pooled = q.pooled[k/4][0];
                        else q.pooled[k/4][0] = cell.pooled;
                    }
                    return true;
                };
                if (!(model.kv_format == KvFormat::Bf16 ? exchange(reinterpret_cast<Bf16Page*>(data)) :
                      exchange(reinterpret_cast<QsaPage*>(data)))) return false;
                if (k%4 != 3 && load) cell.pooled = 0;

            }
        }
        if (!load) {
            ph.checksum = digest_bulk(data,model.page_bytes,digest(&ph,sizeof(ph)));
            std::memcpy(page,&ph,sizeof(ph));
        }
    }
    if (prefix != h.prefix) return false;
    if (!load) {
        h.checksum = digest(entries,directory_bytes,digest(&h,sizeof(h)));
        std::memcpy(base,&h,sizeof(h));
    }
    return true;
}

StatusC Driver::enqueue(const GroupC& g, const OffloadC& o, TransferIdC& id) {
    if (!impl_ || !impl_->owns(g) || !impl_->sealed() || o.layout_id != impl_->desc->layout_id)
        return status(5);
    auto& b = *impl_;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    const bool drained = b.queued.epoch != 0;
    if (!b.drain_proposal()) return status(10,"DSpark proposal failed before transfer");
#endif
    if (b.op.op_id) return status(4);
    const bool is_vram = (o.direction == 2 || o.direction == 3);
    const bool is_save = (o.direction == 0 || o.direction == 2);
    const bool is_restore = (o.direction == 1 || o.direction == 3);
    const abi::VramLayout v(o,b.desc->model.page_bytes);
    if (o.direction > 3 || !o.bundle_id || !o.bundle_generation ||
        o.slot_id >= b.slots.size() || o.anchor_pos > context ||
        !records(o.pages,o.page_count,b.transfer_pages.size()) ||
        (is_vram ? !v.valid(o,b.desc->model.bundle_state_bytes[0]) :
         !b.shm || !validate_bundle_extent(b.desc->model,1,o.anchor_pos,o.page_count,o.shm_offset,
                                o.shm_bytes,b.extent))) return status(1);
    auto& s = b.slots[o.slot_id];
    if (!s.live || s.owner.slot_generation != o.slot_generation ||
        s.owner.state_slot_id != o.state_slot_id || s.owner.state_generation != o.state_generation ||
        s.owner.cache_salt != o.cache_salt || s.owner.namespace_epoch != o.namespace_epoch ||
        (is_restore ? s.state->cut != 0 : (s.state->cut != o.anchor_pos || s.seed != s.state->cut)))
        return status(5);
    b.reserved = b.pages;
    if (is_vram && is_save) {
        if (s.map.size() != v.k) return status(5);
        for (size_t j = 0; j < v.full; ++j) {
            auto& lease = b.reserved[s.map[j].id];
            if (!lease.refs || lease.generation != s.map[j].generation) return status(5);
            lease.writable = false;
            lease.immutable = true;
        }
    }
    for (unsigned j = 0; j < o.page_count; ++j) {
        auto ref = o.pages[j];
        if (ref.id >= b.pages.size() || !ref.generation) return status(5);
        auto& lease = b.reserved[ref.id];
        const auto& old = b.pages[ref.id];
        // Use reserved as a duplicate marker in this private validation pass.
        if (lease.reserved) return status(5);
        if (is_save && (!is_vram || (v.tail && j == 0))) {
            if (s.map[is_vram ? v.full : j] != PageRef{ref.id,ref.generation} ||
                !old.refs || old.generation != ref.generation) return status(5);
        } else if (is_save || !is_vram || (v.tail && j == v.full)) {
            if (lease.refs || ref.generation <= old.generation) return status(5);
            lease = {ref.generation,is_restore,false,false,uint32_t(is_restore),is_restore};
        } else {
            if (ref.generation != old.generation ||
                (old.refs && (old.writable || j >= v.state_start))) return status(5);
            if (j < v.full) {
                ++lease.refs;
                lease.live = lease.immutable = true;
                lease.writable = false;
            }
        }
        lease.reserved = true;
        b.transfer_pages[j] = ref;
    }
    // Keep otherwise unowned snapshot pages unavailable to concurrent steps.
    for (unsigned j = 0; j < o.page_count; ++j) {
        auto& lease = b.reserved[o.pages[j].id];
        lease.reserved = !lease.refs;
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    // The offload worker accesses both state and draft KV on a separate stream.
#if !HDLAB_ENABLE_DRAFTER
    constexpr bool drained = false;
#endif
    if (!drained && b.live_model && b.desc->dspark && !b.live_model->finish())
        return status(10,"DSpark ingest failed before transfer");
#endif
    if (is_restore || (is_vram && is_save)) b.pages = b.reserved;
    b.transfer = o;
    b.transfer.pages = o.page_count ? b.transfer_pages.data() : nullptr;
    b.op = id = {HDLAB_ABI_VERSION,sizeof(id),g.generation,++b.next_op,o.slot_generation,o.namespace_epoch};
    b.canceled = false;
    b.io = Impl::Ready;
    b.io.notify_one();
    return status();
}

StatusC Driver::poll(const GroupC& g, const TransferIdC& id, CompletionC& c) {
    if (!impl_ || !impl_->owns(g) || !id.op_id || std::memcmp(&id,&impl_->op,sizeof(id)))
        return status(5);
    auto& b = *impl_;
#if HDLAB_ENABLE_DRAFTER && HDLAB_ENABLE_QUANT_FITQ10
    if (!b.drain_proposal()) return status(10,"DSpark proposal failed before transfer publication");
#endif
    auto& o = b.transfer;
    c = record<CompletionC>();
    c.id = id;
    c.bundle_id = o.bundle_id;
    c.bundle_generation = o.bundle_generation;
    c.result = status();
    if (b.io != Impl::Done) return status();
    const bool is_restore = (o.direction == 1 || o.direction == 3);
    const bool is_vram = (o.direction == 2 || o.direction == 3);
    c.state = b.canceled ? 2 : b.io_ok ? 1 : 3;
#if HDLAB_ENABLE_DRAFTER
    if (is_restore && b.client) {
        auto* ring = b.client->ring(o.slot_id);
        if (c.state == 1 && !b.desc->draft_bundle_bytes) {
            // Keep the sink and the last W-S absolute positions. Skipping the
            // evicted middle bounds a 256K restore to at most W projections.
            ring->reset();
            const uint64_t rows = std::min<uint64_t>(o.anchor_pos,b.options.draft_window_cap);
            for (unsigned j = 0; j < rows; ++j) {
                const uint64_t pos = ring->position(j,o.anchor_pos);
                const auto id = b.page_ids[o.pages[pos/64].id*64+pos%64];
                if ((pos != ring->committed() && !ring->resume_suffix(o.anchor_pos)) ||
                    !b.client->publish(o.slot_id,pos,id)) {
                    c.state = 3;
                    break;
                }
            }
        }
        if (c.state != 1) ring->reset();
    }
#endif
    c.completed_rank_mask = 1;
    c.result = status(c.state == 2 ? 6 : c.state == 3 ? 7 : 0);
    c.result.generation = g.generation;
    c.result.op_id = id.op_id;
    if (c.state == 1) c.bytes_done = o.shm_bytes;
    if (is_vram) {
        for (unsigned j = 0; j < o.page_count; ++j)
            b.pages[o.pages[j].id].reserved = false;
    }
    if (is_restore) {
        auto& s = b.slots[o.slot_id];
        const auto k = is_vram ? ceil_div(o.anchor_pos,page_tokens) : o.page_count;
        for (unsigned j = 0; j < k; ++j) {
            auto ref = o.pages[j];
            if (c.state != 1) release_page(b.pages[ref.id]);
            if (c.state == 1) s.map.push_back({ref.id,ref.generation});
        }
        if (c.state == 1) {
            s.proposal.valid = false;
            *s.state = b.restored;
            s.seed = 0;
            if (!b.delta.empty()) b.delta[o.slot_id] = *b.restored_delta;
            if (b.mtp) b.mtp[o.slot_id] = *b.restored_mtp;
        }
    }
    b.op = {};
    b.io = Impl::Idle;
    return status();
}
StatusC Driver::cancel(const GroupC& g, const TransferIdC& id) {
    if (!impl_ || !impl_->owns(g) || !id.op_id || std::memcmp(&id,&impl_->op,sizeof(id)))
        return status(5);
    impl_->canceled = true;
    return status();
}
} // namespace hdlab::qwen38

#ifdef HDLAB_MODEL_QWEN4_35B
namespace hdlab::qwen4_35b {
std::unique_ptr<abi::IBackendDriver> make_driver(std::string_view model, ExecMode mode) {
    if (!model_name(model)) return {};
    return std::make_unique<Driver>(DriverOptions{.exec_mode=mode});
}
std::unique_ptr<abi::IBackendDriver> make_driver(const abi::ManifestSpec& spec) {
    DriverOptions options;
    if (!configure(spec,options)) return {};
    return std::make_unique<Driver>(std::move(options));
}
}
#endif
