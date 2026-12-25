#include "../core/check.hpp"
#include "models/qwen38_fn/qwen38_driver.hpp"
#include "models/qwen38_fn/qwen38_live.hpp"
#include "models/qwen38_fn/qwen38_ops.hpp"
#include "capabilities/drafter/drafter_suite.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <thread>
#include <unistd.h>
using namespace hdlab;
using namespace hdlab::qwen38;
using abi::record;

namespace {
struct Fixture {
    Driver driver;
    GroupC g = record<GroupC>();
    ModelCapsC caps = record<ModelCapsC>();
    RankCapsC rank = record<RankCapsC>();
    ArenaConfigC c = record<ArenaConfigC>();
    StepPlanC p{};
    StepResultC out{};
    SlotStepDescC d{};
    SlotResultC res{};
    RowC r[8]{};
    PageRefC page = record<PageRefC>();
    TokenResultC output[8]{};
    LogprobC top[16]{};
    int32_t ids[8]{}, tails[2]{};
    uint64_t epoch{}, cut{}, gen{1};
    Tail tail{};
    FILE* file{};
    static constexpr int32_t prune[] = {9,10,20};

    Fixture(uint32_t mask, bool vision = false, HostTableDescriptor* table = nullptr,
            float threshold = 0, RhtKvPolicy policy = {}, unsigned pages = 8,
            bool dspark = false, bool skip_multi_ingest = false)
        : driver(DriverOptions{.kv_format=policy.kv_format,.v_rot_enabled=policy.v_rot_enabled,
              .sign_mask_version=policy.sign_mask_version,.draft_kv_format=policy.draft_kv_format,
              .draft_window_cap=policy.draft_window_cap,.draft_sink_tokens=policy.draft_sink_tokens,
              .draft_kv_offload=policy.draft_kv_offload,.dspark_skip_multi_ingest=skip_multi_ingest,
              .table=table,
              .confidence_threshold=threshold,.draft_ids=prune,.synthetic_dspark=dspark}) {
        abi::install_driver(&driver);
        int32_t device = 0;
        auto o = record<OpenC>();
        o.device_count = o.generation = 1;
        o.device_ids = &device;
        o.manifest_fd = o.bundle_fd = -1;
        o.required_features = abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE;
        if (vision || mask == 8) {
            file = std::tmpfile();
            CHECK(file);
            o.bundle_fd = fileno(file);
            o.bundle_bytes = 192ULL<<20;
            CHECK(ftruncate(o.bundle_fd,o.bundle_bytes) == 0);
        }
        auto probe = record<ProbeC>();
        auto dev = record<DeviceC>();
        probe.devices = &dev;
        probe.device_capacity = 1;
        CHECK(!hdlab_backend_probe(&o,&g,&probe).code);
        CHECK(probe.feature_bits & abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE);
        c.n_active = 2;
        c.n_transit = 1;
        c.n_pm = 1;
        c.chunk_tokens = 64;
        c.bucket_rows = 8;
        c.logits_rows = 8;
        c.logprobs_k = 2;
        c.max_k = mask ? 7 : 0;
        c.n_verify_cap = mask ? 1 : 0;
        c.draft_mask = mask;
        c.draft_kv_bytes = 0;
        c.vision = vision;
        c.max_image_tiles = vision ? 8 : 0;
        c.max_vision_pixels = c.max_image_tiles*1024;
        caps.ranks = &rank;
        caps.rank_capacity = 1;
        CHECK(!hdlab_query_model_caps(&g,&c,&caps).code);
        CHECK(rank.page_count == 0 && caps.vocab == vocab && caps.rank_count == 1);
        auto previous = caps.layout_id;
        c.pages = pages;
        CHECK(!hdlab_query_model_caps(&g,&c,&caps).code && previous != caps.layout_id);
        auto layout = record<ArenaLayoutC>();
        layout.rank_capacity = 1;
        layout.ranks = &rank;
        CHECK(hdlab_arena_init(&g,&c,previous,&layout).code == 5);
        CHECK(!hdlab_arena_init(&g,&c,caps.layout_id,&layout).code);
        CHECK(!hdlab_arena_seal(&g).code);
        CHECK(!hdlab_arena_stats(&g,&layout).code && layout.sealed && layout.collective_seq == 0);
        bind();
    }
    ~Fixture() {
        CHECK(!hdlab_backend_shutdown(&g).code);
        CHECK(hdlab_backend_shutdown(&g).code == 5);
        abi::install_driver(nullptr);
        if (file) std::fclose(file);
    }
    void build(unsigned kind, std::initializer_list<int32_t> values) {
        const unsigned n = values.size();
        std::copy(values.begin(),values.end(),ids);
        p = record<StepPlanC>();
        d = record<SlotStepDescC>();
        d.state_slot_id = d.conv_state_slot = 1;
        d.seq_id = 17;
        d.cache_salt = 33;
        d.namespace_epoch = 4;
        d.state_generation = d.slot_generation = gen;
        d.row_count = d.token_count = n;
        d.committed_pos = d.rollback_token_cursor = d.state_restore_cursor = cut;
        d.valid_tail_tokens = cut ? 1+(cut-1)%64 : 0;
        d.last_eos = tail.last_eos;
        d.ple_ring_pos = cut%9;
        d.indexer_ring_pos = cut%4;
        if (kind && tail.count) {
            p.tail_ids = tails;
            d.ple_tail_count = p.tail_ids_len = tail.count;
            std::copy_n(tail.ids,tail.count,tails);
        }
        d.sampler = record<SamplerC>();
        d.sampler.top_p = d.sampler.repetition_penalty = 1;
        d.sampler.remaining_tokens = 16;
        p.layout_id = caps.layout_id;
        p.generation = p.group_epoch = 1;
        p.step_epoch = ++epoch;
        p.step_kind = kind;
        p.num_slots = 1;
        p.slots = &d;
        p.bucket_rows = n ? 8 : 0;
        p.num_rows = p.active_rows = p.input_tokens_len = n;
        p.input_token_ids = n ? ids : nullptr;
        p.rows = n ? r : nullptr;
        if (kind && kind != 3 && !cut) {
            d.page_count = p.flat_page_ids_len = 1;
            page.id = 0;
            page.generation = gen;
            p.flat_page_ids = &page;
        }
        for (unsigned j = 0; j < n; ++j) {
            r[j] = record<RowC>();
            r[j].token_index = j;
            r[j].position = cut+j;
            r[j].write_mask = 1;
            r[j].sample = kind == 4 || (kind == 2 && j+1 == n);
            r[j].slot_generation = gen;
            r[j].cache_salt = d.cache_salt;
            r[j].parent_row = r[j].grammar_index = HDLAB_NONE;
        }
        if (kind >= 3) p.draft_strategy = c.draft_mask;
        if (kind == 3) d.draft_k = 2;
        out = record<StepResultC>();
        res = record<SlotResultC>();
        out.results = &res;
        out.capacity = 1;
        out.token_capacity = 8;
        out.tokens = output;
        out.topk_capacity = 16;
        out.topk = top;
        for (auto& item : output) item = record<TokenResultC>();
        for (auto& item : top) item = record<LogprobC>();
    }
    void run(unsigned code = 0) {
        auto result = hdlab_run_step(&g,&p,&out);
        if (result.code != code)
            std::fprintf(stderr,"kind %u, epoch %lu expected %u got %u %s\n",
                         p.step_kind,epoch,code,result.code,result.message);
        CHECK(result.code == code);
        if (!code) CHECK(out.num_results == 1 && out.step_epoch == epoch);
    }
    void bind() {
        cut = 0;
        tail = {};
        build(0,{});
        d.op = 1;
        run();
    }
    void abort() {
        build(0,{});
        d.op = 2;
        run();
        ++gen;
        bind();
    }
    void consume(std::initializer_list<int32_t> list) {
        for (auto id : list) advance(tail,uint32_t(id),cut++);
        CHECK(res.new_committed_pos == cut && res.rollback_token_cursor == cut &&
              res.state_restore_cursor == cut);
    }
    int32_t decode(int32_t token) {
        build(2,{token});
        run();
        consume({token});
        CHECK(res.pending_index == 0 && output[0].flags == 2);
        return output[0].token_id;
    }
};
void ordinary() {
    Fixture f(0);
    f.build(2,{11});
    f.out.token_capacity = 0;
    f.out.tokens = nullptr;
    f.run(3);
    f.build(2,{11});
    f.r[0].slot_generation++;
    f.run(1);
    f.build(2,{11});
    f.p.tap_enabled = 1;
    f.run(2);
    f.build(2,{11});
    f.p.num_vision_spans = 1;
    f.run(2);
    f.build(2,{11});
    f.p.draft_strategy = 1;
    f.run(2);
    f.build(2,{11});
    f.r[0].write_mask = 0;
    f.p.flat_page_ids = nullptr;
    f.p.flat_page_ids_len = f.d.page_count = 0;
    f.run();
    CHECK(!f.out.num_tokens && !f.res.new_committed_pos);
    std::array<uint32_t,vocab/32> words{};
    auto mask = record<BufferC>();
    mask.rank = HDLAB_NONE;
    mask.bytes = sizeof(words);
    mask.ptr = words.data();
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        f.build(2,{11});
        f.r[0].grammar_index = 0;
        f.p.num_grammar_masks = 1;
        f.p.grammar_masks = &mask;
        f.d.sampler.temperature = .75f;
        f.d.sampler.logprobs_requested = 1;
        f.d.sampler.logprobs_k = 2;
        if (attempt) words.back() = 1u<<31;
        f.run(attempt ? 0 : 8);
    }
    CHECK(f.out.num_topk == 1 && f.output[0].token_id == int32_t(vocab-1) &&
          f.res.next_rng_offset == 1);
    f.consume({11});
    CHECK(hdlab_run_step(&f.g,&f.p,&f.out).code == 5);
    f.build(2,{12});
    auto copy = record<CopyBlockOp>();
    copy.src = f.page;
    copy.dst = f.page;
    copy.dst.id = 1;
    copy.valid_tokens = 1;
    copy.cache_salt = 33;
    copy.slot_generation = 1;
    f.p.num_copies = 1;
    f.p.copies = &copy;
    f.run();
    f.consume({12});
    auto stats = f.driver.counters();
    CHECK(stats.rows == 3 && !stats.vision && !stats.proposals && !stats.taps);
}
void speculative() {
    Fixture f(1);
    f.build(1,{1,2,3,4,1,2});
    f.run();
    f.consume({1,2,3,4,1,2});
    f.build(3,{9});
    f.run();
    CHECK(f.res.new_committed_pos == 6 && f.out.num_tokens == 2 && f.output[0].flags == 4 &&
          f.output[0].token_id == 3 && f.output[1].token_id == 4);
    f.abort();
    const auto a = f.decode(77), b = f.decode(a), next = f.decode(b), after = f.decode(next);
    f.abort();
    uint32_t parents[] = {no_row,0,0,2}, words[4]{};
    VerifyNode nodes[4];
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        f.build(4,{77,(a+1)%int(vocab),a,b});
        f.d.verify_kind = 2;
        f.d.draft_k = 3;
        CHECK(drafter::candidate_tree(VerifyKind::Tree,0,0,3,{f.ids,4},parents,nodes,words));
        f.p.verify_words = words;
        f.p.verify_words_len = 4;
        for (unsigned j = 0; j < 4; ++j) {
            f.r[j].verify_word_start = j;
            f.r[j].verify_word_count = 1;
            f.r[j].parent_row = parents[j];
            f.r[j].position = nodes[j].position;
        }
        if (!attempt) words[3] |= 2;
        f.run(attempt ? 0 : 1);
    }
    CHECK(f.res.accepted_count == 2 && f.res.pending_index == 2 && f.out.num_tokens == 3 &&
          f.output[2].token_id == next && f.output[2].source_row == 3);
    f.consume({77,a,b});
    CHECK(f.decode(next) == after);
    auto stats = f.driver.counters();
    CHECK(stats.prefill_queries == 6*12 && stats.decode_queries == 9*12 &&
          stats.replay_rows == 3 && stats.tree_rows == 4 && !stats.shadow_commits);
}
struct Table final : HostTableDescriptor {
    TableDescriptor desc{};
    unsigned calls{}, gathered{};
    std::thread::id main = std::this_thread::get_id();
    const TableDescriptor& descriptor() const noexcept override { return desc; }
    DispatchStatus lookup(std::span<const uint64_t> ids, uint64_t generation,
                          MatrixView output, Workspace) override {
        CHECK(main != std::this_thread::get_id());
        CHECK(generation == 1 && ids.size() == output.rows && output.columns == ple_width);
        CHECK(std::is_sorted(ids.begin(),ids.end()) && ids.back() < ple_rows);
        CHECK(std::adjacent_find(ids.begin(),ids.end()) == ids.end());
        ++calls;
        gathered += output.rows;
        std::fill_n(static_cast<float*>(output.data),ids.size()*ple_width,.025f);
        return DispatchStatus::Ok;
    }
};
void prefetch() {
    Table table;
    Fixture f(0,false,&table);
    f.build(1,{1,1,1,1,1,1,1,1});
    f.run();
    CHECK(table.calls == 1 && table.gathered < 8*16 && f.driver.counters().ple_gathers == 1);
}
// Compare the bytes of every serialized state section and the KV page,
// excluding lease generations, which necessarily differ across runs.
std::vector<uint64_t> state_checksums(Fixture& f) {
    auto o = record<OffloadC>();
    o.slot_generation = o.state_generation = f.gen;
    o.state_slot_id = 1;
    o.cache_salt = 33;
    o.namespace_epoch = 4;
    o.layout_id = f.caps.layout_id;
    o.anchor_pos = f.cut;
    o.bundle_id = o.bundle_generation = 1;
    o.shm_bytes = f.caps.bundle_state_bytes[0]+f.caps.bundle_page_bytes[0];
    o.pages = &f.page;
    o.page_count = 1;
    auto id = record<TransferIdC>();
    CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
    auto comp = record<CompletionC>();
    comp.id = record<TransferIdC>();
    comp.result = record<StatusC>();
    auto until = std::chrono::steady_clock::now()+std::chrono::seconds(10);
    do {
        CHECK(!hdlab_offload_poll(&f.g,&id,&comp).code);
        CHECK(std::chrono::steady_clock::now() < until);
        std::this_thread::yield();
    } while (!comp.state);
    CHECK(comp.state == 1);
    BundleHeader h{};
    const int fd = fileno(f.file);
    CHECK(pread(fd,&h,sizeof(h),0) == sizeof(h));
    CHECK(h.exec_mode == ExecMode::Strict && h.math_flags == 1 && h.cut == f.cut);
    std::vector<uint64_t> sums{h.cut,h.prefix,h.last_eos,h.tail[0],h.tail[1],h.tail_count};
    CHECK(h.sections == f.driver.descriptor()->model.state.size());
    for (unsigned i = 0; i < h.sections; ++i) {
        SectionEntry section{};
        CHECK(pread(fd,&section,sizeof(section),sizeof(h)+i*sizeof(section)) == sizeof(section));
        sums.push_back(section.checksum);
    }
    PageHeader page{};
    CHECK(pread(fd,&page,sizeof(page),f.caps.bundle_state_bytes[0]) == sizeof(page));
    sums.push_back(page.checksum);
    return sums;
}
void chains() {
    Fixture f(4,true);
    const auto seed = [&] {
        f.build(1,{4,5,6,7,8,9,10,11});
        f.run();
        f.consume({4,5,6,7,8,9,10,11});
        f.build(1,{12,13});
        f.run();
        f.consume({12,13});
    };
    seed();
    int32_t tokens[10] = {21};
    std::vector<uint64_t> partial, full;
    for (unsigned i = 1; i < 10; ++i) {
        tokens[i] = f.decode(tokens[i-1]);
        if (i == 4) partial = state_checksums(f);
        if (i == 8) full = state_checksums(f);
    }
    for (unsigned accept = 0; accept <= 7; ++accept) {
        f.abort();
        seed();
        f.build(4,{0,0,0,0,0,0,0,0});
        std::copy_n(tokens,8,f.ids);
        if (accept < 7) f.ids[accept+1] = (tokens[accept+1]+1)%vocab;
        f.d.verify_kind = 1;
        f.d.draft_k = 7;
        uint32_t words[8]{};
        VerifyNode nodes[8];
        CHECK(drafter::candidate_tree(VerifyKind::Chain,0,f.cut,7,f.ids,{},nodes,words));
        f.p.verify_words = words;
        f.p.verify_words_len = 8;
        for (unsigned j = 0; j < 8; ++j) {
            f.r[j].verify_word_start = j;
            f.r[j].verify_word_count = 1;
            f.r[j].parent_row = nodes[j].parent_row;
        }
        const auto before = f.driver.counters();
        f.run();
        CHECK(f.res.accepted_count == accept && f.res.new_committed_pos == f.cut+1+accept);
        CHECK(f.output[accept].token_id == tokens[accept+1]);
        const auto after = f.driver.counters();
        CHECK(after.rows-before.rows == 8);
        CHECK(after.shadow_commits-before.shadow_commits == (accept == 7));
        CHECK(after.replay_rows-before.replay_rows == (accept == 7 ? 0 : accept+1));
        for (unsigned j = 0; j <= accept; ++j) advance(f.tail,tokens[j],f.cut++);
        if (accept == 3) CHECK(state_checksums(f) == partial);
        if (accept == 7) CHECK(state_checksums(f) == full);
        CHECK(f.decode(tokens[accept+1]) == tokens[accept+2]);
    }
    const auto* draft = dynamic_cast<const drafter::ExternalMtpDrafter*>(f.driver.descriptor()->model.drafter);
    CHECK(draft && draft->accepted() == 28);
    f.abort();
    seed();
    f.build(4,{tokens[0],int32_t((tokens[1]+1)%vocab),tokens[1],tokens[2],tokens[3]});
    uint32_t parents[] = {no_row,0,0,2,3}, words[5]{};
    VerifyNode nodes[5];
    f.d.verify_kind = 2;
    f.d.draft_k = 4;
    CHECK(drafter::candidate_tree(VerifyKind::Tree,0,f.cut,4,{f.ids,5},parents,nodes,words));
    f.p.verify_words = words;
    f.p.verify_words_len = 5;
    for (unsigned j = 0; j < 5; ++j) {
        f.r[j].position = nodes[j].position;
        f.r[j].parent_row = nodes[j].parent_row;
        f.r[j].verify_word_start = j;
        f.r[j].verify_word_count = 1;
    }
    f.run();
    CHECK(f.res.accepted_count == 3 && f.output[3].token_id == tokens[4]);
    f.consume({tokens[0],tokens[1],tokens[2],tokens[3]});
    CHECK(state_checksums(f) == partial);
}
void floor_and_throttle() {
    Fixture f(4,false,nullptr,.5f);
    f.build(1,{1,2,3,4,1,2});
    f.run();
    f.consume({1,2,3,4,1,2});
    f.build(3,{9});
    f.run();
    CHECK(f.out.num_tokens == 2 && f.output[0].token_id == 3 && f.output[1].token_id == 4);
    auto* draft = f.driver.descriptor()->model.drafter;
    CHECK(!draft->cost().launches);
    f.decode(66);
    CHECK(draft->update({},.1f,{}));
    f.build(3,{66});
    f.run();
    CHECK(!f.out.num_tokens && !draft->cost().launches);
    CHECK(draft->update({},1.f,{}));
    f.build(3,{66});
    f.run();
    CHECK(f.out.num_tokens == 2 && draft->cost().launches == 1);
}
void block_draft() {
    Fixture f(8);
    f.build(2,{123});
    auto tap = record<TapC>();
    tap.tap_id = 1;
    tap.row_count = 1;
    tap.layer_count = 5;
    tap.capacity_bytes = hidden*2*5;
    DriverOptions options;
    tap.layer_ids = options.tap_layers.data();
    f.p.tap_enabled = 1;
    f.p.tap = &tap;
    f.run();
    f.consume({123});
    f.build(3,{123});
    f.run();
    CHECK(f.out.num_tokens == 2 && f.driver.counters().taps == 5);
    f.decode(8);
    CHECK(f.driver.counters().taps == 5);
    f.build(3,{8});
    f.run(8);
}
void dspark_batch(bool skip) {
    Fixture f(8,false,nullptr,0,{},8,true,skip);
    auto* client = static_cast<drafter::BlockTapDrafter*>(f.driver.descriptor()->model.drafter);
    auto other = [](SlotStepDescC& d) {
        d.slot_id = 1;
        d.state_slot_id = d.conv_state_slot = 0;
        d.seq_id = 18;
    };
    f.build(0,{});
    other(f.d);
    f.d.op = 1;
    f.run();

    f.build(2,{13,14});
    f.d.row_count = f.d.token_count = 1;
    SlotStepDescC slots[] = {f.d,f.d};
    other(slots[1]);
    slots[1].row_start = slots[1].token_offset = slots[1].page_start = 1;
    PageRefC pages[] = {f.page,f.page};
    pages[1].id = 1;
    f.r[0].sample = 1;
    f.r[1].position = 0;
    f.r[1].slot_index = 1;
    f.p.slots = slots;
    f.p.flat_page_ids = pages;
    f.p.flat_page_ids_len = f.p.num_slots = 2;
    SlotResultC results[] = {f.res,f.res};
    f.out.results = results;
    f.out.capacity = 2;
    CHECK(!hdlab_run_step(&f.g,&f.p,&f.out).code && f.out.num_tokens == 2);
    for (unsigned i = 0; i < 2; ++i)
        CHECK(client->ring(i)->committed() == unsigned(!skip));
    CHECK(f.driver.counters().taps == (skip ? 0 : 5));
    f.res = results[0];
    f.consume({13});
    f.build(3,{15});
    f.run();
    CHECK(!f.res.slot_error && f.res.token_count == (skip ? 0 : 2));
    CHECK(f.driver.counters().dspark_stale_slots == unsigned(skip));
    CHECK(f.driver.counters().dspark_proposals == unsigned(!skip));
    f.decode(15);
    CHECK(client->ring(0)->committed() == (skip ? 0 : 2));
    CHECK(f.driver.counters().taps == (skip ? 0 : 10));

    // A stale slot still captures prefill taps, but cannot append across a gap.
    client->ring(0)->reset();
    const auto taps = f.driver.counters().taps;
    f.build(1,{16,17});
    f.run();
    f.consume({16,17});
    CHECK(f.driver.counters().taps == taps+5 && !client->ring(0)->committed());
}

void ring_bundle(bool export_ring,bool ringless = false) {
    RhtKvPolicy policy{.draft_window_cap=2048,.draft_sink_tokens=4,.draft_kv_offload=export_ring};
    Fixture f(8,false,nullptr,0,policy,8,ringless,true);
    f.decode(13);
    const auto* desc = f.driver.descriptor();
    CHECK(desc->draft_bundle_bytes == (export_ring ? 2048*10560 : 0));
    auto* ring = static_cast<drafter::BlockTapDrafter*>(desc->model.drafter)->ring(0);
    CHECK(ring->committed() == 1);
    std::vector<std::byte> before(2048*10560), after(before.size());
    CHECK(ring->transfer(before,1,false));
    state_checksums(f);
    if (ringless) {
        // Overwrite a populated snapshot to catch leftover draft bytes.
        ring->reset();
        state_checksums(f);
        std::fill(after.begin(),after.end(),std::byte{1});
        CHECK(pread(fileno(f.file),after.data(),after.size(),desc->state_offset+desc->model.S_slot)
              == ssize_t(after.size()));
        CHECK(std::all_of(after.begin(),after.end(),[](auto x) { return x == std::byte{}; }));
    }
    BundleHeader original{};
    const int fd = fileno(f.file);
    CHECK(pread(fd,&original,sizeof(original),0) == sizeof(original));
    CHECK(original.kv_policy == policy_key(policy) && bool(original.draft_checksum) == (export_ring && !ringless));
    std::vector<uint8_t> directory(original.sections*sizeof(SectionEntry));
    CHECK(pread(fd,directory.data(),directory.size(),sizeof(original)) == ssize_t(directory.size()));
    f.abort();
    CHECK(ring->committed() == 0);
    auto o = record<OffloadC>();
    o.direction = o.state_slot_id = o.anchor_pos = o.bundle_id = o.bundle_generation = 1;
    o.slot_generation = o.state_generation = f.gen;
    o.cache_salt = 33;
    o.namespace_epoch = 4;
    o.layout_id = f.caps.layout_id;
    o.shm_bytes = f.caps.bundle_state_bytes[0]+f.caps.bundle_page_bytes[0];
    auto page = f.page;
    page.generation = f.gen;
    o.pages = &page;
    o.page_count = 1;
    auto restore = [&](unsigned expected) {
        ++page.id;
        auto id = record<TransferIdC>();
        CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
        auto comp = record<CompletionC>();
        comp.id = record<TransferIdC>();
        comp.result = record<StatusC>();
        auto until = std::chrono::steady_clock::now()+std::chrono::seconds(10);
        do {
            CHECK(!hdlab_offload_poll(&f.g,&id,&comp).code);
            CHECK(std::chrono::steady_clock::now() < until);
            std::this_thread::yield();
        } while (!comp.state);
        CHECK(comp.state == expected);
    };
    // Re-sign the directory so that only the explicit policy check can reject it.
    for (unsigned field = 0; field < original.kv_policy.size(); ++field) {
        BundleHeader h = original;
        h.kv_policy[field] ^= 1;
        h.checksum = 0;
        uint64_t sum = 0xcbf29ce484222325ULL;
        for (auto b : std::as_bytes(std::span{&h,1})) sum = (sum^unsigned(b))*1099511628211ULL;
        for (auto b : directory) sum = (sum^b)*1099511628211ULL;
        h.checksum = sum;
        CHECK(pwrite(fd,&h,sizeof(h),0) == sizeof(h));
        restore(3);
        CHECK(!ring->committed());
    }
    page.id = 0;
    ++page.generation;
    CHECK(pwrite(fd,&original,sizeof(original),0) == sizeof(original));
    if (ringless) ring->restore_committed(9);
    restore(1);
    if (ringless) {
        CHECK(!ring->committed() && f.driver.counters().dspark_ringless_restores == 1);
        return;
    }
    CHECK(ring->committed() == 1 && ring->transfer(after,1,false) && before == after);
}
void vram_bundle(bool tail,bool ringless = false) {
    Fixture f(ringless ? 8 : 0,false,nullptr,0,{},512,ringless,true);
    auto* client = static_cast<drafter::BlockTapDrafter*>(f.driver.descriptor()->model.drafter);
    CHECK(f.caps.feature_bits & abi::HDLAB_FEATURE_VRAM_PREFIX_CACHE);
    for (unsigned i = 0; i < 8; ++i) {
        f.build(1,{11,11,11,11,11,11,11,11});
        f.run();
        f.consume({11,11,11,11,11,11,11,11});
    }
    if (tail) {
        f.build(1,{11});
        f.page.id = 1;
        f.p.flat_page_ids = &f.page;
        f.d.page_count = f.p.flat_page_ids_len = 1;
        f.run();
        f.consume({11});
    }
    auto o = record<OffloadC>();
    o.layout_id = f.caps.layout_id;
    o.cache_salt = 33;
    o.namespace_epoch = 4;
    o.anchor_pos = f.cut;
    o.slot_generation = o.state_generation = o.state_slot_id = 1;
    o.bundle_id = o.bundle_generation = 1;
    o.shm_bytes = f.caps.bundle_state_bytes[0];
    auto ref = [](uint64_t id) {
        auto r = record<PageRefC>();
        r.id = id;
        r.generation = 1;
        return r;
    };
    std::vector<PageRefC> refs;
    if (tail) refs = {ref(1),ref(2)};
    for (unsigned i = 0; i < ceil_div(o.shm_bytes,f.rank.page_bytes); ++i)
        refs.push_back(ref(4+i));
    auto run = [&](unsigned expected) {
        o.pages = refs.data();
        o.page_count = refs.size();
        auto id = record<TransferIdC>();
        CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
        auto comp = record<CompletionC>();
        comp.id = record<TransferIdC>();
        comp.result = record<StatusC>();
        const auto deadline = std::chrono::steady_clock::now()+std::chrono::seconds(10);
        do {
            CHECK(!hdlab_offload_poll(&f.g,&id,&comp).code);
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::yield();
        } while (!comp.state);
        CHECK(comp.state == expected);
        if (expected == 1) CHECK(comp.bytes_done == o.shm_bytes);
    };
    auto reject = [&](unsigned code) {
        auto id = record<TransferIdC>();
        o.pages = refs.data();
        o.page_count = refs.size();
        CHECK(hdlab_offload_enqueue(&f.g,&o,&id).code == code);
    };
    if (ringless) {
        CHECK(client->ring(0)->committed() == f.cut);
        client->ring(0)->reset();
    }
    o.direction = 2;
    o.shm_offset = tail;
    --o.shm_bytes;
    reject(1);
    ++o.shm_bytes;
    const auto last = refs.back();
    refs.back() = ref(0);
    reject(5);
    refs.back() = last;
    run(1);
    const auto saved_tail = f.tail;
    f.cut = 0;
    f.tail = {};
    auto other = [&] {
        f.d.slot_id = 1;
        f.d.state_slot_id = f.d.conv_state_slot = 0;
        f.run();
    };
    f.build(0,{});
    f.d.op = 1;
    other();
    o.slot_id = 1;
    o.state_slot_id = 0;
    o.direction = 3;
    o.shm_offset = 1+tail;
    if (tail) refs[0] = ref(3);
    refs.insert(refs.begin(),ref(0));
    ++refs.back().generation;
    reject(5);
    --refs.back().generation;
    ++o.bundle_generation;
    run(3);
    --o.bundle_generation;
    if (tail) ++refs[1].generation;
    if (ringless) client->ring(1)->restore_committed(9);
    run(1);
    if (ringless) CHECK(!client->ring(1)->committed() && f.driver.counters().dspark_ringless_restores == 1);
    f.cut = o.anchor_pos;
    f.tail = saved_tail;
    f.build(0,{});
    f.d.op = 2;
    f.run(); // Drop the original slot before seeding the shared prefix.
    std::vector<int32_t> history(f.cut,11);
    for (size_t start = 0; start < history.size(); start += 64) {
        f.build(0,{});
        f.d.op = 3;
        f.p.history = history.data()+start;
        f.p.history_len = f.d.sampler.history_count = std::min<size_t>(64,history.size()-start);
        other();
    }
    f.build(2,{12});
    if (!tail) {
        f.page.id = 1;
        f.p.flat_page_ids = &f.page;
        f.d.page_count = f.p.flat_page_ids_len = 1;
    }
    other();
    f.consume({12});
}

void bundle() {
    Fixture f(4,true);
    f.build(1,{image_id,image_id,image_id,image_id,56,image_id,55});
    std::array<uint16_t,4*32*32*3> data{};
    auto image = record<VisionSpanC>();
    image.token_count = 4;
    image.hidden = hidden;
    image.grid_t = image.encoding = 1;
    image.grid_h = image.grid_w = 2;
    image.rope_delta = -2;
    image.data = image.positions = record<BufferC>();
    image.data.rank = image.positions.rank = HDLAB_NONE;
    image.data.ptr = data.data();
    image.data.bytes = sizeof(data);
    VisionSpanC images[] = {image,image};
    images[1].first_row = 5;
    images[1].token_count = images[1].grid_h = images[1].grid_w = 1;
    images[1].data.bytes = sizeof(data)/4;
    f.p.vision_spans = images;
    f.p.num_vision_spans = 2;
    f.run();
    f.consume({image_id,image_id,image_id,image_id,56,image_id,55});
    f.build(3,{8});
    f.run();
    CHECK(f.output[0].token_id == 9 || f.output[0].token_id == 10 || f.output[0].token_id == 20);
    const auto draft_token = f.output[0].token_id;
    CHECK(f.driver.counters().vision == 2 && f.driver.counters().proposals == 1);
    auto o = record<OffloadC>();
    o.slot_generation = o.state_generation = f.gen;
    o.state_slot_id = 1;
    o.cache_salt = 33;
    o.namespace_epoch = 4;
    o.layout_id = f.caps.layout_id;
    o.anchor_pos = 7;
    o.bundle_id = o.bundle_generation = 1;
    o.shm_bytes = f.caps.bundle_state_bytes[0]+f.caps.bundle_page_bytes[0];
    auto page = f.page;
    o.pages = &page;
    o.page_count = 1;
    auto id = record<TransferIdC>();
    --o.shm_bytes;
    CHECK(hdlab_offload_enqueue(&f.g,&o,&id).code == 1);
    ++o.shm_bytes;
    auto pump = [&](unsigned expected) {
        auto comp = record<CompletionC>();
        comp.id = record<TransferIdC>();
        comp.result = record<StatusC>();
        auto until = std::chrono::steady_clock::now()+std::chrono::seconds(10);
        do {
            CHECK(!hdlab_offload_poll(&f.g,&id,&comp).code);
            CHECK(std::chrono::steady_clock::now() < until);
            std::this_thread::yield();
        } while (!comp.state);
        CHECK(comp.state == expected);
        CHECK(hdlab_offload_poll(&f.g,&id,&comp).code == 5);
    };
    CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
    CHECK(!hdlab_offload_cancel(&f.g,&id).code);
    pump(2);
    CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
    page.id = 7; // Caller storage can be overwritten after enqueue.
    pump(1);
    const auto* descriptor = f.driver.descriptor();
    auto offset = descriptor->state_offset+descriptor->model.state.back().offset;
    int64_t delta{};
    CHECK(pread(fileno(f.file),&delta,8,offset) == 8 && delta == -2);
    const auto expected = f.decode(101);
    f.abort();
    o.direction = 1;
    o.slot_generation = o.state_generation = page.generation = f.gen;
    page.id = 1;
    CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
    pump(1);
    f.cut = 7;
    advance(f.tail,55,6);
    f.build(2,{101});
    f.run(5);
    const int32_t history[] = {image_id,image_id,image_id,image_id,56,image_id,55};
    f.build(0,{});
    f.d.op = 3;
    f.p.history = history;
    f.p.history_len = f.d.sampler.history_count = 7;
    f.run();
    f.build(3,{8});
    f.run();
    CHECK(f.output[0].token_id == draft_token);
    CHECK(f.decode(101) == expected);
    f.abort();
    o.slot_generation = o.state_generation = page.generation = f.gen;
    CHECK(pwrite(fileno(f.file),"X",1,offset) == 1);
    CHECK(!hdlab_offload_enqueue(&f.g,&o,&id).code);
    pump(3);
}
} // namespace
static void proposal_eligibility() {
    drafter::DraftLayout layout{2048,4};
    drafter::DraftRing ring;
    std::vector<std::byte> storage(layout.bytes());
    CHECK(ring.bind(layout,storage));
    CHECK(Live::eligible_dspark(ring,layout,248319));
    CHECK(!Live::eligible_dspark(ring,layout,248320));
    CHECK(!Live::eligible_dspark(ring,layout,unsigned(-1)));
    CHECK(!Live::eligible_dspark(ring,{2048,0},1));
    ring.restore_committed(UINT64_MAX-Live::proposal_capacity);
    CHECK(!Live::eligible_dspark(ring,layout,1));
    ring.reset();
    CHECK(Live::eligible_dspark(ring,layout,1));
}

static void proposal_key() {
    auto plan = record<StepPlanC>();
    auto slot = record<SlotStepDescC>();
    int32_t token = 17;
    slot.seq_id = 22;
    slot.committed_pos = 31;
    slot.draft_k = 3;
    slot.namespace_epoch = 5;
    plan.slots = &slot;
    plan.input_token_ids = &token;
    plan.num_slots = plan.num_rows = 1;
    plan.step_kind = 3;
    DSparkProposalKey key{{0,0,22,0,0,0,5},31,12,17};
    CHECK(key.matches(plan,12));
    CHECK(!key.matches(plan,13));
    auto pending = key;
    ++token;
    CHECK(!pending.take().matches(plan,12));
    --token;
    CHECK(!pending.matches(plan,12));
    pending = key;
    plan.num_slots = 2;
    CHECK(!pending.take().matches(plan,12));
    plan.num_slots = 1;
    CHECK(!pending.matches(plan,12));
    pending = key;
    CHECK(pending.take().matches(plan,12));
    CHECK(!pending.matches(plan,12));
    ++slot.committed_pos;
    CHECK(!key.matches(plan,12));
    --slot.committed_pos;
    ++slot.namespace_epoch;
    CHECK(!key.matches(plan,12));
    --slot.namespace_epoch;
    plan.step_kind = 4;
    CHECK(!key.matches(plan,12));
}

static void image_coordinates() {
    // Image one spans two chunks. A restored second chunk has only the
    // absolute cursor, prior delta, grid and merged-row offset.
    int32_t axes[18]{};
    int64_t delta=0;
    CHECK(vit::coordinates(10,delta,0,2,4,6,0,axes));
    CHECK(vit::coordinates(12,delta,2,4,4,6,-3,axes+6));
    for (int i=0;i<6;++i) {
        CHECK(axes[i*3]==10);
        CHECK(axes[i*3+1]==10+i/3);
        CHECK(axes[i*3+2]==10+i%3);
    }
    CHECK(delta==-3 && 16+delta==13);
    CHECK(!vit::coordinates(20,delta,0,6,6,4,-3,axes));
    CHECK(vit::coordinates(20,delta,0,6,6,4,-6,axes));
    CHECK(axes[15]==17 && axes[16]==19 && axes[17]==18 && 26+delta==20);
}

int main() {
    image_coordinates();
    proposal_eligibility();
    proposal_key();
    ordinary();
    prefetch();
    speculative();
    chains();
    floor_and_throttle();
    block_draft();
    bundle();
    vram_bundle(false);
    vram_bundle(true);
    ring_bundle(false);
    ring_bundle(true);
    dspark_batch(false);
    dspark_batch(true);
    ring_bundle(true,true);
    vram_bundle(true,true);
    std::puts("ABI, staging, COW, target-only parity, taps, MTP, vision and bundle checks passed");
}
