#pragma once
#include "qwen38_driver.hpp"
#include "qwen38_vision.hpp"
#include "qwen38_timing.hpp"
#include "qwen38_dspark_weights.hpp"
#include "capabilities/drafter/draft_ring.hpp"
#include <algorithm>
#include <cstring>
#include <utility>
#include "qwen38_ops.hpp"
#include "core/staging_ring.hpp"
#include "core/sampling_ops.hpp"
#include "quant/fitq10/fitq10_loader.hpp"
#ifdef HDLAB_QWEN38_PROD_PARITY
#include "quant/fitq10/fitq10_sm80.cuh"
#endif
#include "qwen38_sm80.cuh"
#include "quant/common/epilogues.hpp"
#include "table_store/tiered_table_store.hpp"

namespace hdlab::safetensors { class Checkpoint; }
namespace hdlab::qwen38 {
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
// One owner per concurrent stream. Complete each DMA before touching its slot again.
struct PinnedStage {
    static constexpr size_t capacity = 2u << 20;
    void* data{};
    PinnedStage() = default;
    PinnedStage(const PinnedStage&) = delete;
    ~PinnedStage() { if (data) cudaFreeHost(data); }

    cudaError_t allocate(size_t mapped_tail = 0) {
        return cudaHostAlloc(&data,capacity+mapped_tail,mapped_tail ? cudaHostAllocMapped : cudaHostAllocDefault);
    }
    cudaError_t transfer(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind,cudaStream_t stream) {
        auto* out = static_cast<uint8_t*>(dst);
        auto* in = static_cast<const uint8_t*>(src);
        while (bytes) {
            const size_t n = std::min(bytes,capacity);
            const bool upload = kind == cudaMemcpyHostToDevice;
            if (upload) std::memcpy(data,in,n);
            auto err = cudaMemcpyAsync(upload ? out : data,upload ? data : in,n,kind,stream);
            if (err != cudaSuccess) return err;
            err = timetable::sync(stream);
            if (err != cudaSuccess) return err;
            if (!upload) std::memcpy(out,data,n);
            in += n;
            out += n;
            bytes -= n;
        }
        return cudaSuccess;
    }
    cudaError_t warmup(void* device,size_t available,cudaStream_t stream) {
        const size_t n = std::min(available,capacity);
        std::memset(data,0,n);
        auto err = cudaMemcpyAsync(device,data,n,cudaMemcpyHostToDevice,stream);
        if (err != cudaSuccess) return err;
        err = cudaMemcpyAsync(data,device,n,cudaMemcpyDeviceToHost,stream);
        const auto done = cudaStreamSynchronize(stream);
        return err == cudaSuccess ? done : err;
    }
};
#endif

struct Tensor {
    fitq10::Sm80Weight matrix{};
    const uint8_t* raw{};
    Dtype type{};
    unsigned rows{}, cols{};
    HDLAB_HD float gain(unsigned i) const { return raw ? 1.f+value(i) : 1.f; }
    HDLAB_HD float value(uint64_t i) const {
        return quant::read_float(raw+i*quant::item_bytes(type),type);
    }
    HDLAB_HD float projection_value(uint64_t i) const {
        if (type == Dtype::I8)
            return reinterpret_cast<const int8_t*>(raw)[i]*reinterpret_cast<const float*>(raw+uint64_t(rows)*cols)[i/cols];
        return value(i);
    }
    // Router scores use FP32 FMA even when the checkpoint stores BF16 or F16.
    HDLAB_HD float dot(const float* x,unsigned row) const {
        float sum = 0;
        const auto base = uint64_t(row)*cols;
        for (unsigned c = 0; c < cols; ++c) sum = ::fmaf(x[c],projection_value(base+c),sum);
        return sum;
    }
};
#ifdef HDLAB_QWEN38_PROD_PARITY
#if HDLAB_FAST_FMAD && defined(__CUDACC__)
struct DecodeFixture {
    unsigned rows;
    float *norm,*x,*low,*scale,*qkv,*recur,*z;
    uint16_t *up,*router,*packed;
    BatchRow* meta;
    Tensor conv,gdn_gain;
    fitq10::Sm80Weight weight;
    fitq10::ExpertDesc* table;
    fitq10::sm80::RhtRows routed,gdn;
    float *a,*b;
    Tensor decay,bias;
};
bool test_decode_fast(const DecodeFixture&,cudaStream_t,bool,bool serial = false);
#endif
bool test_projection(Tensor,const float*,float*,unsigned,Workspace,bool);
bool test_scores(const BatchRow*,const float*,float*,unsigned,unsigned,bool tiled,bool single_page = false);
bool test_routed(unsigned,float*,float*,const fitq10::ExpertDesc*,const Route*,Workspace,Workspace,bool,fitq10::Mode);
#endif
#ifdef HDLAB_QWEN38_SCALED_TEST
bool test_exact(Tensor w,const float* x,float* y,unsigned count);
bool test_norm(float* x,const float* z,Tensor w,unsigned rows,unsigned heads,unsigned width,float scale);
bool test_ple(BatchRow* meta,unsigned rows,unsigned seqs,float* key,float* val,float* hyper,
              Tensor gain,Tensor conv,float* v,float* vn);
#endif

struct Mixer {
    Tensor norm, down, up, inject;
};
struct Layer {
    Mixer attn, mlp;
    Tensor input_norm, post_norm, router, shared_gate, shared_up, shared_down, shared_router;
#ifdef HDLAB_MODEL_QWEN4_35B
    Tensor stacked_gu, stacked_down;
#endif
    struct Expert { Tensor gate_up, down; };
    std::array<Expert,experts> expert;
    Tensor qkv, z, a, b, conv, decay, bias, gdn_norm;
    Tensor q, k, v, q_norm, k_norm, index, iq_norm, ik_norm, out;
};
struct DeviceBuffer {
    uint8_t* data{};
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer();
    uint64_t size{};
    void allocate(uint64_t bytes);
};
struct TokenInput {
    const uint16_t* image{};
    bool device_image{};
    const int32_t* axes{};
    const int32_t* pool_axes{};
    int64_t delta{};
    std::span<const uint32_t> tap_layers{};
    uint16_t* activations{};
    uint64_t tap_stride{};
    uint32_t lora_pack{};
};
struct ShardFile {
    int fd{-1};
    ShardFile() = default;
    ShardFile(const ShardFile&) = delete;
    ~ShardFile();
};
struct HostShard {
    uint32_t id{}, rows{};
    uint64_t data{}, scales{};
    std::shared_ptr<ShardFile> file;
    const fitq10::Container* container{};
    std::string tensor_name;
};

struct DSparkScratch;
// A verify step owns exactly one proposal until the next driver call.
// The issuing step epoch distinguishes successive uses of the same lease.
struct DSparkProposalKey {
    LeaseIdentity owner{};
    uint64_t pos{}, epoch{};
    int32_t root{};
    DSparkProposalKey take() { return std::exchange(*this,DSparkProposalKey{}); }
    // Called only after plan validation.
    bool matches(const StepPlanC& plan,uint64_t active_epoch) const {
        if (!epoch || epoch != active_epoch || plan.step_kind != 3 ||
            plan.num_slots != 1 || plan.num_rows != 1) return false;
        const auto& d = plan.slots[0];
        return d.draft_k && d.committed_pos == pos && plan.input_token_ids[0] == root &&
            same_owner(owner,{d.slot_id,d.state_slot_id,d.seq_id,d.slot_generation,
                              d.state_generation,d.cache_salt,d.namespace_epoch});
    }
};
struct DSparkIngestSlot {
    drafter::DraftRing* ring{};
    uint64_t pos{};
    unsigned tx{}, count{};
};
struct LiveBatch;
namespace dspark { struct Weights; }
struct DraftSampleParams {
    float temp{};
    uint64_t seed{}, rng_offset{};
    uint32_t stop_count{};
    int32_t stops[16]{};
};
struct RamShard final : HostTableDescriptor {
    struct Mapping {
        void* base{};
        size_t bytes{};
        const uint8_t* data{};
        ~Mapping();
    } map[2];
    TableDescriptor desc;
    TablePart parts[2];
    RamShard(const TableDescriptor&,int fd,bool defer_populate = false);
    void finish_populate(bool already_faulted);
    const TableDescriptor& descriptor() const noexcept override { return desc; }
    DispatchStatus lookup(std::span<const uint64_t>,uint64_t,MatrixView,Workspace) override;
};

// Probe owns the verified mappings. No name resolution, allocation or tensor
// parsing remains on the submit path after the W upload.
class Live final : public HostTableDescriptor {
public:
    explicit Live(bool dspark_skip_multi_ingest = false);
    ~Live() override;
    void open(DriverOptions&);
    static uint64_t scratch_bytes(const ArenaConfigC&,const Descriptor&);
    uint64_t allocated_bytes() const;
    enum class TapMode { Mean, Attention, Final };
    bool has_dspark() const { return dspark_plan_.bytes != 0; }
    bool ram_shard_mapping(size_t shard, unsigned part, void*& base, size_t& bytes, const uint8_t*& data) const noexcept;
    TapMode tap_mode() const { return tap_mode_; }
    const DSparkWeights& dspark_weights() const { return dspark_plan_; }
    DSparkScratch& dspark_scratch();
    bool warmup_dspark(drafter::DraftRing&);
    bool ingest_dspark(drafter::DraftRing&,uint64_t,unsigned,unsigned);
    bool ingest_dspark_slots(std::span<const DSparkIngestSlot> slots);
    float* dense_ple() const;
    bool can_queue_dspark() const { return device_ingest_status_ && !prof_ && options_.mode == fitq10::Mode::Fast; }
    static constexpr unsigned proposal_capacity = 6;
    static bool eligible_dspark(const drafter::DraftRing&,drafter::DraftLayout,unsigned root);
#if HDLAB_ENABLE_DRAFTER && (defined(__CUDACC__) || defined(HDLAB_HAS_CUDA))
    const uint32_t* device_ingest_error() const { return device_ingest_status_; }
    const uint32_t* verify_stage_status(const drafter::DraftRing&,uint64_t) const;
    bool accept_and_propose_device(unsigned,drafter::DraftRing&,uint64_t,const ds::DeviceAcceptOut*);
#endif
    bool queue_dspark(const drafter::DraftRing&,unsigned);
    bool collect_dspark(std::span<int32_t>,std::span<float>);
    bool propose_dspark(const drafter::DraftRing&,unsigned,std::span<int32_t>,std::span<float>,
                        const DraftSampleParams& draft = {},DraftProposal* dst_proposals = nullptr);
    bool has_mtp() const { return mtp_bytes_ != 0; }
    bool draft(unsigned slot,std::span<const PageRef>,unsigned cut,unsigned root,
               std::span<const int32_t> allowed,std::span<int32_t> out,int64_t delta,
               const int32_t* pool_axes);
    void bind(Descriptor&, const ArenaConfigC&, void* stream);
    const TableDescriptor& descriptor() const noexcept override { return desc_->table; }
    DispatchStatus lookup(std::span<const uint64_t>, uint64_t, MatrixView, Workspace) override;
    PleConstants constants;
    void reset_batch();
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES)
    bool encode_image(const VisionSpanC&);
    bool has_vision() const { return bool(vision_); }
#endif
    bool begin(unsigned slot,unsigned transaction,uint64_t cut,VerifyKind,
               std::span<const PageRef>,std::span<const PageRef>,std::span<const PageCopy>);
    bool add(unsigned tx,unsigned row,unsigned token,unsigned pos,unsigned parent,bool sample,
             TokenInput = {});
    bool forward(float* ple,bool (*wait)(void*),void* owner);
    const float* scores(unsigned row) const;
    bool accept(unsigned tx,std::span<const uint32_t> path);
    bool finish();
    // Call only after a main-stream fence. A numerical ingest failure poisons this session.
    bool ingest_ok() const { return !ingest_status_ || !*ingest_status_; }
    void commit(unsigned slot,unsigned transaction);
#ifdef HDLAB_QWEN38_SCALED_TEST
    std::span<TraceRow> trace{};
    uint64_t graph_bytes() const { return graph_exec_bytes_; }
    unsigned graph_replays{};
#endif
    uint64_t verify_graph_replays{}, verify_graph_misses{};
    uint64_t propose_graph_launches{}, propose_graph_misses{};
#ifdef PROD_PARITY_GRAPH_TEST
    const dspark::Weights* test_draft{};
    bool test_async_ingest{};
    bool read_verify(std::span<float> journal,std::span<uint16_t> taps);
#endif
    bool warmup_io();
    bool exchange_state(unsigned slot,const StateSection&,std::byte*,bool load);
    bool copy_page_d2d(uint64_t,uint64_t,unsigned);
    bool copy_state_to_pages(unsigned,const PageRefC*,uint32_t,uint64_t,uint64_t);
    bool copy_state_from_pages(unsigned,const PageRefC*,uint32_t,uint64_t,uint64_t);
    bool write_vram_header(uint64_t,const void*,size_t);
    bool read_vram_header(uint64_t,void*,size_t);
    bool exchange_vram(const PageRefC*,uint32_t,uint64_t,void*,uint64_t,bool load,bool host);
    bool exchange_page(uint64_t page,unsigned valid,std::byte*,bool load);
private:
    bool submit_dspark(const drafter::DraftRing&,unsigned,const DraftSampleParams& draft = {});
    bool dspark_skip_multi_ingest_;
    struct DecodeGraph { unsigned rows{}; void* exec{}; bool long_context{}, has_taps{}; };
    DecodeGraph prefill_graph_{};
    std::array<DecodeGraph, 14> graphs_{};
    std::array<DecodeGraph, verify_rows> verify_graphs_{};
    uint32_t *ingest_status_{}, *device_ingest_status_{};
    // Host-only capture arguments. Dynamic ring pointers, cut and root live in ProposeParams.
    struct ProposeConfig {
        fitq10::Mode mode;
        unsigned query_rows, sample_off;
        const void* mma_data;
        size_t mma_bytes;
        bool operator==(const ProposeConfig&) const = default;
    } propose_config_{};
    void* propose_graph_{};
    bool capture_propose_{};
    uint64_t graph_exec_bytes_{};
    void reset_graphs();
    bool prof_{};
    void *prof_a_{}, *prof_b_{};
    bool prof_has_prev_{};
    uint64_t prof_last_return_ns_{};
    void reset_profiler();
    template<class Tick>
    bool forward_body(float* ple,bool (*wait)(void*),void* owner,bool in_graph,Tick tick,bool head_only = false);
    struct Record {
        const fitq10::Container* file;
        const fitq10::Tensor* tensor;
        uint64_t offset{}, bytes{};
        Tensor* target{};
        Destination destination{};
        bool row8{};
    };
#ifdef HDLAB_MODEL_QWEN4_35B
    std::shared_ptr<safetensors::Checkpoint> hf_;
    std::array<const uint8_t*,128> bf16_rows_{};
    std::map<std::string,fitq10::Tensor> exact_;
    void open_hf(DriverOptions&,bool,bool);
#endif
    std::vector<fitq10::Container> files_;
    std::map<std::string,Record,std::less<>> index_;
    std::vector<HostShard> shards_;
    std::vector<std::unique_ptr<HostTableDescriptor>> tables_;
    std::vector<const RamShard*> ram_shards_;
    std::vector<TableDescriptor> table_descriptors_;
    fitq10::RepackOptions options_;
    std::unique_ptr<DSparkSidecar> sidecar_;
    DSparkWeights dspark_plan_{};
    TapMode tap_mode_{TapMode::Final};
    uint32_t dspark_query_rows_{6}, dspark_sample_off_{0};
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES)
    std::unique_ptr<vit::Weights<Tensor>> vision_;
    std::array<uint8_t,32> cached_image_{};
    bool image_valid_{};
#endif
    Tensor embed_, head_, norm_, ple_key_, ple_value_, ple_nk_, ple_nq_, ple_nc_, ple_conv_;
    Mixer final_, mtp_final_;
    Tensor mtp_h_, mtp_e_, norm_h_, norm_e_, mtp_norm_;
    uint64_t mtp_bytes_{}, mtp_offset_{}, hidden_offset_{};
    std::array<Layer,layers+1> layers_;
    std::array<bool, layers + 1> all_t4_{};
    std::vector<float> draft_logits_;
    void resolve();
    const Descriptor* desc_{};
    DeviceBuffer weights_, states_, pages_, scratch_, draft_pages_;
    void* stream_{};
    enum class Copy { Upload, Download, Local };
    bool finish_vram(bool);
    bool vram_copy(void*,const void*,size_t,Copy);
    bool copy(void*,const void*,size_t,Copy,bool io = false);
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
    PinnedStage pinned_main_, pinned_io_;
    cudaStream_t io_stream_{};
#endif
    std::vector<uint8_t*> current_, next_;
    std::unique_ptr<LiveBatch> batch_;
    uint64_t state_offset_[layers+1]{}, conv_offset_[layers]{}, ple_offset_{};
};
} // namespace hdlab::qwen38
