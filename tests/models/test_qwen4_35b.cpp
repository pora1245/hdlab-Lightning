#include "../core/check.hpp"
#include "models/registry.hpp"
#include "models/qwen38_fn/qwen38_ops.hpp"
#include <vector>

using namespace hdlab;
using namespace hdlab::qwen4_35b;

int main() {
    static_assert(hidden == 2048 && channels == 8192 && shared_width == 512 && expert_width == 512);
    static_assert(ple_width == 128 && ple_rows == 128*1250028);
    abi::ManifestSpec spec;
    spec.ple_table = "int8row";
    spec.exec_mode = "fast";
    spec.checkpoint_dir = "/weights";
    for (auto name : {"qwen4-35b-a3b","qwen4_35b","qwen4-35b"}) {
        spec.model = name;
        CHECK(models::make_driver(name) && abi::create_driver_from_manifest(spec));
    }
    spec.drafter_mode = "external-mtp";
    CHECK(!abi::create_driver_from_manifest(spec));
    CHECK(!models::make_driver("qwen38-fn")); // Only the new driver is linked here.

    auto c = abi::record<ArenaConfigC>();
    c.n_active = 32;
    c.n_transit = c.n_pm = 1;
    c.bucket_rows = c.logits_rows = 33;
    c.chunk_tokens = 4096;
    c.pages = 128;
    c.graph_count = 2;
    c.graph_rows[0] = 1;
    c.graph_rows[1] = 32;
    Descriptor d;
    d.exec_mode = ExecMode::Fast;
    CHECK(d.build(c,1,80*gib));
    CHECK(d.valid_layout() && d.model.S_slot == base_state);
    CHECK(d.model.n_layers == 40 && d.model.kv_bytes_per_token == 10*1168);
    CHECK(d.pinned_tables == 20800465920ULL);
    for (unsigned i = 0; i < 40; ++i) {
        const auto& l = d.model.layers[i];
        if (i%4 == 3) CHECK(l.heads == 16 && l.kv_heads == 2 && l.page_offset == i/4*sizeof(QsaPage));
        else CHECK(l.heads == 32 && l.kv_heads == 16);
    }

    Weights bf16;
    bf16.bf16_table = true;
    bf16.trunk = 66*gib;
    Descriptor direct;
    direct.exec_mode = ExecMode::Fast;
    CHECK(direct.build(c,1,80*gib,bf16));
    CHECK(direct.valid_layout() && direct.pinned_tables == 0);
    CHECK(direct.cache_tables == 40960917504ULL && !direct.ple_prefetch.mlock_resident);
    uint16_t data[2*ple_width]{};
    data[0] = 0x3f80;
    data[2*ple_width-1] = 0xc000;
    float decoded[2*ple_width]{};
    StorageView part{data,sizeof(data),2*ple_width,2,Dtype::Bf16};
    MatrixView ple_result{decoded,sizeof(decoded),4*ple_width,2,ple_width,4,Dtype::F32};
    CHECK(direct.table.decode(direct.table,{&part,1},ple_result,{}) == DispatchStatus::Ok);
    CHECK(decoded[0] == 1.f && decoded[2*ple_width-1] == -2.f);
    --part.bytes;
    CHECK(direct.table.decode(direct.table,{&part,1},ple_result,{}) == DispatchStatus::Capacity);

    float scores[256]{};
    scores[255] = 1;
    Route routes[8]{};
    CHECK(route(scores,routes) && routes[0].expert == 255 && routes[7].expert == 6);

    Bf16Page page{};
    RawKeys ring{};
    float k[512]{}, v[512]{}, index[index_dim]{};
    v[0] = 1;
    v[256] = 2;
    CHECK(append_qsa(page,ring,0,k,v,index));
    const Bf16Page* pages[]{&page};
    float query[4096]{}, out[4096]{};
    CHECK(qsa_decode(pages,1,{},query,out));
    for (unsigned h = 0; h < 16; ++h) CHECK(out[h*256] == (h < 8 ? 1 : 2));

    std::vector<float> state(32*128*128), q(16*128), key(q.size()), value(32*128,1);
    std::vector<float> gates(32,1), result(value.size());
    for (unsigned h = 0; h < 16; ++h) {
        q[128*h] = h+1;
        key[128*h] = 1;
    }
    uint64_t cut = 0;
    CHECK(gdn_scan({32,16,128,0,1,q,key,value,gates,gates,result},state,cut));
    for (unsigned h = 0; h < 32; ++h) CHECK(result[h*128] == h/2+1);

    PleConstants constants{};
    PleIndex lookup;
    CHECK(!lookup.bind(constants));
    for (unsigned i = 0; i < 16; ++i) {
        constants.head_offsets[i] = i*1000;
        constants.head_vocab_sizes[i] = 991-i;
    }
    for (auto& m : constants.layer_multipliers) m = UINT64_MAX-12;
    CHECK(lookup.bind(constants));
    Tail tail;
    advance(tail,123,0);
    advance(tail,234,1);
    PleRows slow, fast;
    CHECK(ple_ids(constants,tail,345,slow) && lookup.ids(tail,345,fast) && slow == fast);
    constants.head_offsets[15] = ple_rows-1;
    CHECK(!lookup.bind(constants));
}
