#include "check_parallel.hpp"
#include "core/timetable.hpp"
#include "quant/fitq10/plain8_rows.hpp"
#include <atomic>
#include <cstdlib>
#include "../core/check.hpp"
#include "models/registry.hpp"
#include "models/qwen38_fn/qwen38_driver.hpp"
#include "models/qwen38_fn/qwen38_ops.hpp"
#ifdef HDLAB_HAS_CUDA
#include "models/qwen38_fn/qwen38_sm80.cuh"
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <thread>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::qwen38;
using abi::record;
extern "C" void allocation_guard(bool) __attribute__((weak));
extern "C" long live_allocations() __attribute__((weak));

#ifdef HDLAB_HAS_CUDA
extern "C" void hdlab_alloc_guard_arm() __attribute__((weak));
extern "C" void hdlab_alloc_guard_disarm() __attribute__((weak));
extern "C" unsigned long long hdlab_alloc_guard_calls() __attribute__((weak));
extern "C" unsigned long long hdlab_alloc_guard_violations() __attribute__((weak));
#endif

namespace {
#if defined(HDLAB_FAST_FMAD) && HDLAB_FAST_FMAD
constexpr bool fast_fmad = true;
#else
constexpr bool fast_fmad = false;
#endif
constexpr int32_t prompt[] = {1,2,3,4,2,6,7,8,9,10};
constexpr unsigned length = std::size(prompt);
static_assert(sizeof(TraceRow) == 627712);
unsigned top_one(const float* x) { return std::max_element(x,x+vocab)-x; }
double kl(const float* a,const float* b) {
    double p = 0, q = 0, sum = 0;
    for (unsigned j = 0; j < vocab; ++j) {
        p += std::exp(double(a[j]));
        q += std::exp(double(b[j]));
        sum += std::exp(double(a[j]))*(double(a[j])-b[j]);
    }
    return sum/p+std::log(q/p);
}
void check_trace(const TraceRow& y,const TraceRow& ref,const TraceRow& bf,unsigned pos) {
    auto compare = [&](auto& actual,auto& expected,unsigned l,const char* name,float tolerance) {
        for (unsigned j = 0; j < std::size(actual); ++j) {
            const auto error = std::abs(actual[j]-expected[j]);
            if (!(error <= tolerance*(1+std::abs(expected[j])))) {
                std::fprintf(stderr,"row %u layer %u %s[%u] %.9g vs %.9g, error %.9g\n",
                             pos,l,name,j,actual[j],expected[j],error);
                CHECK(false);
            }
        }
    };
    compare(y.embedding,ref.embedding,0,"embedding",0);
    compare(y.ple,ref.ple,1,"ple",.001f);
    for (unsigned l = 0; l < layers; ++l) {
#define COMPARE(name,tol) compare(y.layer[l].name,ref.layer[l].name,l,#name,tol)
#ifdef HDLAB_HAS_CUDA
        // CUDA libdevice expf, Split-KV, and parallel Norm/PLE/Exact reductions can
        // shift values by 1-2 ULP, flipping L7 RHT_INT8 / quantizer ties from L8+.
        if (l >= 8) {
            COMPARE(input,.040f);
            COMPARE(qkv,.018f);
            COMPARE(decay,.004f);
            COMPARE(beta,.004f);
            COMPARE(recurrent,.110f);
            COMPARE(q,.060f);
            COMPARE(k,.045f);
            COMPARE(index,.085f);
            COMPARE(pool,.040f);
            COMPARE(gated,.025f);
            COMPARE(attention,.010f);
            COMPARE(after_attention,.035f);
            COMPARE(mlp,.050f);
            for (float v : y.layer[l].route) {
                CHECK(std::isfinite(v));
                CHECK(std::floor(v) == v);
                CHECK(0 <= v && v < experts);
            }
            COMPARE(weight,.004f);
            COMPARE(routed,.020f);
            COMPARE(shared,.010f);
            COMPARE(output,.035f);
            continue;
        }
#endif
        COMPARE(input,.003f);
        COMPARE(qkv,.003f);
        COMPARE(decay,.003f);
        COMPARE(beta,.003f);
        COMPARE(recurrent,.008f);
        COMPARE(q,.01f);
        COMPARE(k,.01f);
        COMPARE(index,.01f);
        COMPARE(pool,.01f);
        COMPARE(gated,.008f);
        COMPARE(attention,.003f);
        COMPARE(after_attention,.003f);
        COMPARE(mlp,.003f);
        COMPARE(route,0.f);
        COMPARE(weight,.002f);
        COMPARE(routed,.003f);
        COMPARE(shared,.003f);
        COMPARE(output,.003f);
#undef COMPARE
    }
#ifdef HDLAB_HAS_CUDA
    compare(y.final_hidden,ref.final_hidden,layers,"final_hidden",.015f);
    compare(y.logits,ref.logits,layers,"logits",.018f);
#else
    compare(y.final_hidden,ref.final_hidden,layers,"final_hidden",.004f);
    compare(y.logits,ref.logits,layers,"logits",.009f);
#endif
    for (auto* expected : {ref.logits,bf.logits}) {
        CHECK(kl(expected,y.logits) < 1e-4);
        CHECK(top_one(expected) == top_one(y.logits));
    }
}
void ok(StatusC s) {
    if (s.code) std::fprintf(stderr,"status %u %s\n",s.code,s.message);
    CHECK(!s.code);
}
#ifdef HDLAB_HAS_CUDA
// One query distinguishes scores and the other forces ties across every
// histogram and compaction tile. Run before seal and release all fixtures.
void check_indexer() {
    constexpr unsigned groups = 4099, pages = (groups+15)/16;
    auto managed = []<class T>(T*& p,unsigned count) {
        CHECK(cudaMallocManaged(&p,sizeof(T)*count) == cudaSuccess);
        std::uninitialized_value_construct_n(p,count);
    };
    QsaPage* data;
    uint8_t** map;
    BatchRow* meta;
    float *queries,*scores;
    Selection* chosen;
    managed(data,pages);
    managed(map,pages);
    managed(meta,2);
    managed(queries,10*index_dim);
    managed(scores,2*context/pool_ratio);
    managed(chosen,2*index_top_k);
    std::vector<const QsaPage*> reference(pages);
    for (unsigned i = 0; i < pages; ++i) {
        reference[i] = data+i;
        map[i] = reinterpret_cast<uint8_t*>(data+i);
    }
    for (unsigned i = 0; i < groups; ++i) {
        auto* key = data[i/16].pooled[i%16];
        for (unsigned h = 0; h < 4; ++h) key[31*h] = float(int((i*(7+h))%53)-26);
    }
    for (unsigned h = 0; h < 4; ++h) queries[h*index_dim+31*h] = h+1;
    for (unsigned r = 0; r < 2; ++r) {
        meta[r].pages = map;
        meta[r].pos = groups*pool_ratio-1;
    }
    CHECK(test_indexer(meta,queries,scores,chosen,groups));
    for (unsigned r = 0; r < 2; ++r) {
        std::vector<Selection> expected(index_top_k);
        unsigned count = 0;
        CHECK(select_groups(reference,groups*pool_ratio,{queries+5*r*index_dim,4*index_dim},
                            expected,count) && count == index_top_k);
        std::sort(expected.begin(),expected.end(),[](auto a,auto b) { return a.group < b.group; });
        for (unsigned i = 0; i < count; ++i) {
            const auto& got = chosen[r*index_top_k+i];
            CHECK(got.group == expected[i].group && std::abs(got.score-expected[i].score) < 1.e-5f);
        }
    }
    for (void* p : std::array<void*,6>{data,map,meta,queries,scores,chosen})
        CHECK(cudaFree(p) == cudaSuccess);
}
#else
unsigned open_fds() {
    auto* dir = opendir("/proc/self/fd");
    CHECK(dir);
    unsigned count = 0;
    while (readdir(dir)) ++count;
    CHECK(!closedir(dir));
    return count;
}
#endif
struct Run {
    std::unique_ptr<abi::IBackendDriver> driver;
    GroupC g = record<GroupC>();
    ModelCapsC caps = record<ModelCapsC>();
    uint64_t epoch{}, gen{1}, cut{};
    Tail tail{};
    PageRefC ref = record<PageRefC>();
    FILE* file = std::tmpfile();
    TokenResultC token[8]{};
    LogprobC top[16]{};
    std::vector<TraceRow> batch = std::vector<TraceRow>(length);
    std::vector<TraceRow> strict = std::vector<TraceRow>(length);
    std::vector<uint8_t> snapshots;
    size_t snapshot_bytes{};
    std::string table;
    Driver& model() { return *static_cast<Driver*>(driver.get()); }
    bool mtp{};
    double max_kl{};
    KvFormat format{KvFormat::RhtInt8Kv};
    StatusC probe(std::string path,std::string sidecar = {},bool compact = false) {
        abi::ManifestSpec spec;
        spec.model = "qwen38-fn-uncensored-4.50bpw";
        if (fast_fmad) spec.exec_mode = "fast";
        spec.checkpoint_dir = path;
        spec.ple_table = "int8row";
        if (compact) spec.linear_state_dtype = "bf16";
        spec.ple_table_path = table;
        spec.drafter_mode = sidecar.empty() ? "suffix" : "external-mtp";
        if (format == KvFormat::Bf16) spec.kv_format = "bf16";
        if (format == KvFormat::RhtInt8K) spec.kv_format = "QSA_RHT_INT8_256_K";
        spec.drafter_path = sidecar;
        mtp = !sidecar.empty();
        spec.available_bytes = 1ULL<<30;
        driver = abi::create_driver_from_manifest(spec);
        CHECK(driver && file);
        auto o = record<OpenC>();
        int device = 0;
        o.device_ids = &device;
        o.device_count = o.generation = 1;
        o.manifest_fd = -1;
        o.bundle_fd = fileno(file);
        o.bundle_bytes = 8ULL<<20;
        CHECK(!ftruncate(o.bundle_fd,o.bundle_bytes));
        auto p = record<ProbeC>();
        auto dev = record<DeviceC>();
        p.device_capacity = 1;
        p.devices = &dev;
        return driver->probe(o,g,p);
    }
    void init(uint64_t weight_bytes) {
        auto c = record<ArenaConfigC>();
        c.n_active = 2;
        c.n_transit = 1;
        c.chunk_tokens = c.bucket_rows = length;
        c.pages = 2;
        c.draft_mask = mtp ? 4 : 1;
        c.max_k = 7;
        c.n_verify_cap = 1;
        c.logits_rows = 8;
        c.logprobs_k = 2;
        auto rank = record<RankCapsC>();
        caps.rank_capacity = 1;
        caps.ranks = &rank;
        ok(driver->query(g,c,caps));
        CHECK(rank.S == 4*rank.S_slot);
        CHECK(model().descriptor()->rank.F <= (96u<<20));
        std::printf("Scaled W=%llu F=%llu bytes\n",static_cast<unsigned long long>(rank.W),
                    static_cast<unsigned long long>(model().descriptor()->rank.F));
        CHECK(rank.W == weight_bytes && rank.usable_bytes == 1ULL<<30);
        CHECK(caps.pinned_tables == 1024*6 && rank.kv_bytes_per_token ==
              (12+unsigned(mtp))*(format == KvFormat::Bf16 ? 2176 : 1168));
        auto layout = record<ArenaLayoutC>();
        layout.rank_capacity = 1;
        layout.ranks = &rank;
        ok(driver->init(g,c,caps.layout_id,layout));
        snapshot_bytes = caps.bundle_state_bytes[0]+caps.bundle_page_bytes[0]-
                         model().descriptor()->state_offset;
        snapshots.resize(5*snapshot_bytes);
        const auto& model = static_cast<Driver*>(driver.get())->descriptor()->model;
        CHECK(model.tables.size() == 2);
        for (unsigned i = 0; i < 2; ++i) {
            const auto& part = model.tables[i];
            CHECK(part.shard == i && part.first_row == 512*i && part.row_count == 512);
            CHECK(part.parts[0].length == 2048 && part.parts[1].length == 1024);
        }
        ok(driver->seal(g));
#ifdef HDLAB_HAS_CUDA
        CHECK(allocation_guard && hdlab_alloc_guard_arm && hdlab_alloc_guard_disarm &&
              hdlab_alloc_guard_calls && hdlab_alloc_guard_calls() && hdlab_alloc_guard_violations);
        hdlab_alloc_guard_arm();
#endif
        if (allocation_guard) allocation_guard(true);
        step(0,1,{});
    }
    void step(unsigned kind,unsigned op,std::initializer_list<int32_t> ids,
              unsigned verify = 0,unsigned accept = 0,bool sample_last = true) {
        auto d = record<SlotStepDescC>();
        auto p = record<StepPlanC>();
        auto out = record<StepResultC>();
        auto result = record<SlotResultC>();
        RowC rows[length]{};
        uint32_t words[8]{}, masks[8][vocab/32]{};
        BufferC grammar[8]{};
        int tails[2]{};
        d.seq_id = d.cache_salt = d.namespace_epoch = 1;
        d.slot_generation = d.state_generation = gen;
        d.op = op;
        d.valid_tail_tokens = cut;
        d.committed_pos = d.rollback_token_cursor = d.state_restore_cursor = cut;
        d.last_eos = tail.last_eos;
        d.ple_ring_pos = cut%9;
        d.indexer_ring_pos = cut%4;
        if (kind && tail.count) {
            for (unsigned i = 0; i < tail.count; ++i) tails[i] = tail.ids[i];
            d.ple_tail_count = p.tail_ids_len = tail.count;
            p.tail_ids = tails;
        }
        d.sampler = record<SamplerC>();
        d.sampler.top_p = d.sampler.repetition_penalty = d.sampler.temperature = 1;
        d.sampler.logprobs_requested = 1;
        d.sampler.logprobs_k = 2;
        d.sampler.remaining_tokens = 10;
        p.layout_id = caps.layout_id;
        p.generation = p.group_epoch = 1;
        p.step_kind = kind;
        p.step_epoch = ++epoch;
        p.slots = &d;
        p.num_slots = 1;
        if (op == 3) {
            p.history = ids.begin();
            p.history_len = d.sampler.history_count = ids.size();
        } else if (kind) {
            d.row_count = d.token_count = p.num_rows = p.input_tokens_len = p.active_rows = ids.size();
            p.rows = rows;
            p.input_token_ids = ids.begin();
            p.bucket_rows = length;
            if (verify) {
                p.draft_strategy = mtp ? 4 : 1;
                d.verify_kind = verify;
                d.draft_k = ids.size()-1;
                p.verify_words = words;
                p.grammar_masks = grammar;
                p.verify_words_len = p.num_grammar_masks = ids.size();
            }
            if (kind == 3) {
                p.draft_strategy = 4;
                d.draft_k = 1;
            }
            if (!cut) {
                ref.generation = gen;
                d.page_count = p.flat_page_ids_len = 1;
                p.flat_page_ids = &ref;
            }
            for (unsigned j = 0; j < ids.size(); ++j) {
                auto& r = rows[j];
                r = record<RowC>();
                r.position = cut+j;
                r.token_index = j;
                r.write_mask = r.cache_salt = 1;
                r.slot_generation = gen;
                r.sample = sample_last && kind != 3 && j+1 == ids.size();
                r.parent_row = r.grammar_index = HDLAB_NONE;
                if (verify) {
                    r.sample = 1;
                    r.verify_word_count = 1;
                    r.verify_word_start = j;
                    r.grammar_index = j;
                    auto& mask = grammar[j] = record<BufferC>();
                    mask.ptr = masks[j];
                    mask.bytes = vocab/8;
                    mask.rank = HDLAB_NONE;
                    // The second sibling is the accepted child for a tree.
                    const unsigned wanted = j < accept ? prompt[cut+j+1] : 31;
                    masks[j][0] = 1u<<wanted;
                    if (j) {
                        r.parent_row = verify == 2 && j == 2 ? 0 : j-1;
                        r.position = rows[r.parent_row].position+1;
                        words[j] = words[r.parent_row];
                    }
                    words[j] |= 1u<<j;
                }
            }
        }
        out.capacity = 1;
        out.token_capacity = 8;
        out.topk_capacity = 16;
        for (auto& item : token) item = record<TokenResultC>();
        for (auto& item : top) item = record<LogprobC>();
        out.results = &result;
        out.tokens = token;
        out.topk = top;
        if (kind == 2 && cut == 5) {
            // An empty grammar must fail before mutating the live state.
            grammar[0] = record<BufferC>();
            grammar[0].ptr = masks[0];
            grammar[0].bytes = vocab/8;
            grammar[0].rank = HDLAB_NONE;
            rows[0].grammar_index = 0;
            p.num_grammar_masks = 1;
            p.grammar_masks = grammar;
            CHECK(driver->step(g,p,out).code == 8);
            p.step_epoch = ++epoch;
            rows[0].grammar_index = HDLAB_NONE;
            p.num_grammar_masks = 0;
            p.grammar_masks = nullptr;
        }
        ok(driver->step(g,p,out));
        if (kind == 3) {
            CHECK(out.num_tokens == 1 && token[0].flags == 4 && uint32_t(token[0].token_id) < vocab);
        } else if (verify) {
            CHECK(result.accepted_count == accept && result.new_committed_pos == cut+1+accept);
            for (unsigned j = 0; j <= accept; ++j) {
                advance(tail,prompt[cut],cut);
                ++cut;
            }
        } else if (kind) {
            CHECK(out.num_tokens == unsigned(sample_last) && out.num_topk == 2*unsigned(sample_last));
            for (int id : ids) advance(tail,id,cut++);
            CHECK(result.new_committed_pos == cut);
        }
    }
    void exchange(bool load) {
        auto o = record<OffloadC>();
        o.slot_generation = o.state_generation = gen;
        o.cache_salt = o.namespace_epoch = o.bundle_id = o.bundle_generation = 1;
        o.layout_id = caps.layout_id;
        o.anchor_pos = load ? 4 : cut;
        o.direction = load;
        o.shm_bytes = caps.bundle_state_bytes[0]+caps.bundle_page_bytes[0];
        o.pages = &ref;
        o.page_count = 1;
        auto id = record<TransferIdC>();
        ok(driver->enqueue(g,o,id));
        auto completion = record<CompletionC>();
        do {
            ok(driver->poll(g,id,completion));
            std::this_thread::yield();
        } while (!completion.state);
        CHECK(completion.state == 1);
    }
    void compare_state(bool save) {
        CHECK(cut >= 5 && cut <= 8);
        exchange(false);
        // Skip generation-specific metadata. Compare every state section,
        // the trimmed K/V page, indexer keys and committed token IDs.
        auto* expected = snapshots.data()+(cut-5)*snapshot_bytes;
        auto* dst = save ? expected : snapshots.data()+4*snapshot_bytes;
        CHECK(pread(fileno(file),dst,snapshot_bytes,model().descriptor()->state_offset) ==
              ssize_t(snapshot_bytes));
        if (!save) CHECK(!std::memcmp(dst,expected,snapshot_bytes));
    }
    void reset() {
        step(0,2,{});
        ++gen;
        cut = 0;
        tail = {};
        step(0,1,{});
    }
    void parity(unsigned pos,unsigned row = 0,bool logits = true) {
        CHECK(!std::memcmp(&batch[row],&strict[pos],offsetof(TraceRow,final_hidden)));
        if (logits) CHECK(!std::memcmp(&batch[row],&strict[pos],sizeof(TraceRow)));
    }
    // Slot 0 resumes at a nonzero cut while a fresh slot starts at zero.
    // Both rows must retain their own histories, page map and head output.
    void multi_slot() {
        SlotStepDescC slots[2];
        SlotResultC results[2];
        RowC rows[2];
        auto page = record<PageRefC>();
        page.id = 1-ref.id;
        page.generation = gen+1;
        for (unsigned step = 0; step < 3; ++step) {
            auto p = record<StepPlanC>();
            auto out = record<StepResultC>();
            p.layout_id = caps.layout_id;
            p.generation = p.group_epoch = 1;
            p.step_epoch = ++epoch;
            p.num_slots = step ? 2 : 1;
            p.slots = slots;
            int32_t ids[2]{}, tails[4]{};
            for (unsigned i = 0; i < p.num_slots; ++i) {
                auto& d = slots[i] = record<SlotStepDescC>();
                const unsigned id = step ? i : 1;
                d.slot_id = d.state_slot_id = d.conv_state_slot = id;
                d.seq_id = d.namespace_epoch = d.cache_salt = id+1;
                d.slot_generation = d.state_generation = gen;
                d.sampler = record<SamplerC>();
                d.last_eos = HDLAB_NO_POS;
                if (!step) { d.op = 1; continue; }
                const unsigned pos = (id ? 0 : cut)+step-1;
                d.committed_pos = d.rollback_token_cursor = d.state_restore_cursor = pos;
                d.valid_tail_tokens = pos;
                d.ple_tail_start = p.tail_ids_len;
                d.ple_tail_count = std::min(2u,pos);
                for (unsigned j = pos-d.ple_tail_count; j < pos; ++j) tails[p.tail_ids_len++] = prompt[j];
                d.ple_ring_pos = pos%9;
                d.indexer_ring_pos = pos%4;
                d.row_count = d.token_count = 1;
                d.row_start = d.token_offset = i;
                if (!pos) {
                    d.page_count = p.flat_page_ids_len = 1;
                    p.flat_page_ids = &page;
                }
                d.sampler.top_p = d.sampler.repetition_penalty = 1;
                d.sampler.remaining_tokens = 1;
                ids[i] = prompt[pos];
                auto& r = rows[i] = record<RowC>();
                r.slot_index = r.token_index = i;
                r.write_mask = r.sample = 1;
                r.position = pos;
                r.parent_row = r.grammar_index = HDLAB_NONE;
                r.slot_generation = gen;
                r.cache_salt = d.cache_salt;
            }
            if (step) {
                p.step_kind = 2;
                p.active_rows = p.bucket_rows = p.num_rows = p.input_tokens_len = 2;
                p.rows = rows;
                p.input_token_ids = ids;
                p.tail_ids = tails;
            }
            for (auto& r : results) r = record<SlotResultC>();
            out.results = results;
            out.capacity = 2;
            out.tokens = token;
            out.token_capacity = 2;
            for (auto& item : token) item = record<TokenResultC>();
            ok(driver->step(g,p,out));
            if (step) {
                CHECK(out.num_tokens == 2);
                parity(cut+step-1,0);
                parity(step-1,1);
            }
        }
    }
    void exercise(const std::vector<TraceRow>& ref_trace,const std::vector<TraceRow>& bf,
                  const std::array<uint8_t,32>& digest) {
        for (unsigned i = 0; i < length; ++i) {
            model().trace({strict.data()+i,1});
            step(2,0,{prompt[i]});
            if (cut >= 5 && cut <= 8) compare_state(true);
            check_trace(strict[i],ref_trace[i],bf[i],i);
            max_kl = std::max(max_kl,kl(bf[i].logits,strict[i].logits));
            CHECK(uint32_t(top[0].token_id) == top_one(ref_trace[i].logits));
        }
        model().trace(batch);
        reset();
        step(1,0,{1,2,3,4,2,6,7,8,9,10});
        for (unsigned r = 0; r < length; ++r) parity(r,r,r+1 == length);
        reset();
        // Serving prefill has no sampled row. Exercise its gather-side
        // prefix digest and tail through offload, restore and the next draw.
        step(1,0,{1,2,3,4},0,0,false);
        if (mtp) step(3,0,{2});
        exchange(false);
        BundleHeader header;
        CHECK(pread(fileno(file),&header,sizeof(header),0) == sizeof(header));
        CHECK(header.weights == digest && (!mtp || header.drafter == digest));
        step(2,0,{2});
        parity(4);
        reset();
        ref.id = 1;
        ref.generation = gen;
        exchange(true);
        for (int id : {1,2,3,4}) advance(tail,id,cut++);
        step(0,3,{1,2,3,4});
        if (mtp) step(3,0,{2});
        step(2,0,{2});
        parity(4);
        for (unsigned kind : {1u,2u}) for (unsigned accept : {0u,1u,2u}) {
            if (kind == 2 && accept == 2) continue;
            reset();
            step(1,0,{1,2,3,4});
            if (kind == 1) step(4,0,{2,6,7},kind,accept);
            else step(4,0,{2,23,6,24},kind,accept);
            compare_state(false);
            parity(4);
            parity(5,kind == 1 ? 1 : 2);
            const unsigned pos = cut;
            step(2,0,{prompt[pos]});
            parity(pos);
        }
        reset();
        step(4,0,{1,2,3,4,2,6,7,8},1,7);
        compare_state(false);
        for (unsigned j = 0; j < 8; ++j) parity(j,j);
        const auto stats = model().counters();
        CHECK(stats.replay_rows == 6 && stats.shadow_commits == 2 && stats.tree_rows == 8);
        multi_slot();
    }
    ~Run() { std::fclose(file); }
};
} // namespace
#ifndef HDLAB_HAS_CUDA
extern "C" void hdlab_timetable_install(timetable::Sink);
static std::atomic<unsigned> trace_mask{};
static void observe_span(const char* name,uint64_t start,uint64_t end,uint64_t step,uint32_t,const char*) {
    CHECK(start && start <= end && end <= timetable::now());
    constexpr const char* expected[]{"cb_manifest_open","cb_arena_alloc","cb_arena_seal",
        "drv_step_total","drv_ple_prep","drv_meta_add","drv_h2d_upload","drv_gpu_submit","drv_post_commit"};
    for (unsigned i = 0; i < std::size(expected); ++i) {
        if (!std::strcmp(name,expected[i])) {
            CHECK(bool(step) == (i >= 3));
            trace_mask.fetch_or(1u << i,std::memory_order_relaxed);
        }
    }
}
#endif
int main(int argc,char** argv) {
#ifndef HDLAB_HAS_CUDA
    const auto trace = std::getenv("HDLAB_TIMETABLE");
    if (trace && !std::strcmp(trace,"1")) hdlab_timetable_install(observe_span);
#endif
    CHECK(argc == 2);
    parity::check_parallel();
#ifndef HDLAB_HAS_CUDA
    auto initial_fds = open_fds();
    {
        using namespace fitq10;
        auto file=Container::open(std::string(argv[1])+"/rows8.fitq",{.allow_unpinned=true});
        auto stage=[&](const char* name) {
            const auto& t=file.tensors.at(name);
            std::vector<uint8_t> out(row8_size(16,256));
            uint64_t offset=0, written=0;
            for (const auto& [key,part] : t.parts) {
                written+=stage_rows8(t,offset,part.bytes,[&](uint64_t pos,Bytes data) {
                    CHECK(pos+data.size()<=out.size());
                    std::memcpy(out.data()+pos,data.data(),data.size());
                });
                offset+=part.bytes.size();
            }
            CHECK(written==out.size());
            return out;
        };
        const auto bf=stage("bf");
        CHECK(bf==stage("signed") && bf==stage("biased"));
        uint8_t src[20480], q[10240];
        for (unsigned j=0;j<10240;++j)
            quant::store16(src+2*j,uint16_t(quant::bits(float(std::sin(.31*j)))>>16));
        const float scale=quantize_row8(src,10240,q);
        double xy=0,xx=0,yy=0;
        for (unsigned j=0;j<10240;++j) {
            double a=quant::from_bf16(quant::load16(src+2*j)), b=int8_t(q[j])*scale;
            xy+=a*b; xx+=a*a; yy+=b*b;
        }
        const double cosine=xy/std::sqrt(xx*yy);
        CHECK(cosine>.999);
        const uint64_t saved=97*(4*10240*320-row8_size(320,10240)-row8_size(10240,320));
        CHECK(saved==97ull*(2*10240*320-4*(10240+320)));
        std::printf("HC Plain8 native parity, cosine %.8f, full W savings %.6f MiB\n",
                    cosine,double(saved)/(1<<20));
    }
#endif
    std::string root = argv[1];
    for (auto path : {"/missing","/corrupt","/nonexistent"}) {
        Run bad;
        auto s = bad.probe(root+path);
        CHECK(s.code && s.message[0]);
    }
    uint64_t trunk, sidecar;
    CHECK(std::ifstream(root+(fast_fmad ? "/ledger.fast" : "/ledger")) >> trunk >> sidecar);
    std::vector<TraceRow> bf(length), ref_trace(length);
    auto read = [&](unsigned i,auto& dest) {
        std::ifstream file(root+"/oracle"+std::to_string(i),std::ios::binary);
        CHECK(file.read(reinterpret_cast<char*>(dest.data()),sizeof(TraceRow)*length));
        CHECK(file.peek() == EOF);
    };
    read(0,bf);
#ifndef HDLAB_HAS_CUDA
    const long outstanding = live_allocations ? live_allocations() : 0;
#endif
    for (auto fmt : {KvFormat::Bf16,KvFormat::RhtInt8K,KvFormat::RhtInt8Kv}) {
        const unsigned mode = fmt == KvFormat::Bf16 ? 0 : fmt == KvFormat::RhtInt8K ? 1 : 2;
        read(mode,ref_trace);
        for (bool mtp : {false,true}) {
            if (mtp && fmt != KvFormat::RhtInt8Kv) continue;
            Run run;
            run.format = fmt;
            run.table = root+(mtp ? "/tables/ple.fitq" : "/tables");
            std::array<uint8_t,32> digest;
            CHECK(std::ifstream(root+(mtp ? "/mtp.digest" : "/trunk.digest"),std::ios::binary)
                      .read(reinterpret_cast<char*>(digest.data()),digest.size()));
            ok(run.probe(root+"/full",mtp ? root+"/mtp.fitq" : ""));
#ifdef HDLAB_HAS_CUDA
            if (!mode) check_indexer();
#endif
            run.init(trunk+(mtp ? sidecar : 0));
            run.exercise(ref_trace,bf,digest);
            if (allocation_guard) allocation_guard(false);
#ifdef HDLAB_HAS_CUDA
            hdlab_alloc_guard_disarm();
            CHECK(hdlab_alloc_guard_violations() == 0);
#endif
            ok(run.driver->shutdown(run.g));
            std::printf("48-layer FITQ mode %u MTP %u passed intermediates, %s and rollback, "
                        "max KL vs BF16 %.8g, top-1 %u/%u\n",mode,unsigned(mtp),
                        fast_fmad ? "fast" : "strict",run.max_kl,length,length);
        }
    }
#ifndef HDLAB_HAS_CUDA
    {
        Run run;
        run.table = root+"/tables";
        ok(run.probe(root+"/full",{},true));
        run.init(trunk);
        CHECK(run.model().descriptor()->bf16_state);
        // Match writeback boundaries across ordinary decode and replay.
        run.step(1,0,{1,2,3,4});
        run.exchange(false);
        run.model().trace({run.strict.data()+4,1});
        run.step(2,0,{2});
        run.reset();
        run.ref.id = 1;
        run.ref.generation = run.gen;
        run.exchange(true);
        for (int id : {1,2,3,4}) advance(run.tail,id,run.cut++);
        run.step(0,3,{1,2,3,4});
        run.model().trace(run.batch);
        run.step(2,0,{2});
        run.parity(4);
        run.compare_state(true);
        for (unsigned kind : {1u,2u}) {
            run.reset();
            run.step(1,0,{1,2,3,4});
            if (kind == 1) run.step(4,0,{2,6,7},kind,0);
            else run.step(4,0,{2,23,6,24},kind,0);
            run.compare_state(false);
        }
        if (allocation_guard) allocation_guard(false);
        ok(run.driver->shutdown(run.g));
        std::puts("BF16 recurrent state restore and partial chain/tree replay passed");
    }
    // CUDA retains process-wide driver resources even after backend shutdown.
    if (timetable::sink) {
        CHECK(trace_mask == 0x1ffu);
        std::puts("Verified scaled host timetable spans");
    }
    CHECK(open_fds() == initial_fds);
    if (live_allocations) {
        if (live_allocations() != outstanding)
            std::fprintf(stderr,"outstanding C++ allocation delta %ld\n",live_allocations()-outstanding);
        CHECK(live_allocations() == outstanding);
    }
#endif
    std::puts("Verified scaled 48-layer FITQ prefill, decode, float oracle and restore");
}
