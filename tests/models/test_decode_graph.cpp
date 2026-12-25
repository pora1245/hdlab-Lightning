#include "models/qwen38_fn/qwen38_decode_graph.hpp"
#include <cstdio>
#include <vector>

using namespace hdlab::qwen38;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"Failed at %d\n",__LINE__); return 1; } } while (0)

int main(int argc,char**) {
    constexpr unsigned chunk = 4096;
    std::vector<BatchRow> rows(chunk);
    rows.front().count = chunk;
    auto eligible = [&](unsigned start) {
        for (unsigned i = 0; i < chunk; ++i) rows[i].pos = start+i;
        return sparse_prefill_rows(rows.data(),chunk,start+chunk);
    };
    CHECK(!eligible(0) && !eligible(index_top_k*pool_ratio-1));
    CHECK(eligible(index_top_k*pool_ratio));
    CHECK(eligible(chunk) && eligible(2*chunk) && eligible(3*chunk));
    CHECK(!eligible(3*chunk+1));
    uint8_t state{};
    rows.back().shadow = &state;
    CHECK(!eligible(chunk));
    rows.back().shadow = nullptr;
    rows[1].branches = &state;
    CHECK(!eligible(chunk));
    rows[1].branches = nullptr;
    rows[2].pos++;
    CHECK(!sparse_prefill_rows(rows.data(),chunk,2*chunk));
    struct Graph { unsigned rows; bool exec, long_context, has_taps{}; };
    constexpr unsigned buckets = std::size(decode_buckets);
    CHECK(unsetenv("HDLAB_LONG_CTX_MULTI_GRAPH") == 0 && long_ctx_multi_graph());
    CHECK(setenv("HDLAB_LONG_CTX_MULTI_GRAPH","0",1) == 0 && !long_ctx_multi_graph());
    std::array<Graph,buckets+1> graphs{};
    for (unsigned i = 0; i < graphs.size(); ++i)
        graphs[i] = {decode_buckets[i%buckets],true,i == buckets};
    std::swap(graphs[1],graphs[6]);
    const bool pad = argc == 1;
    CHECK(decode_graph_pad() == pad);
    auto lookup = [&](unsigned n,bool longer = false) {
        return decode_graph(graphs,n,longer,32,32,32,2,1<<20);
    };
    graphs[0].has_taps = true;
    CHECK(lookup(1) == &graphs[0]);
    CHECK(decode_graph(graphs,1,false,32,32,32,2,1<<20,true) == &graphs[0]);
    CHECK(!decode_graph(graphs,2,false,32,32,32,2,1<<20,true));
    graphs[2].has_taps = true;
    CHECK(lookup(2)->rows == 2);
    CHECK(decode_graph(graphs,2,false,32,32,32,2,1<<20,true) == (pad ? &graphs[2] : nullptr));
    CHECK(!lookup(0) && !lookup(33) && !lookup(2,true));
    CHECK(lookup(1,true) == &graphs[buckets]);
    for (unsigned n = 1; n <= 32; ++n) {
        const unsigned bucket = n <= 2 ? n : n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : n <= 24 ? 24 : 32;
        const auto* hit = lookup(n);
        if (!pad && n != bucket) { CHECK(!hit); continue; }
        CHECK(hit && hit->rows == bucket && !hit->long_context);
        BatchRow source[32]{}, staged[32]{};
        for (auto& m : source) { m.token = 99; m.count = 1; }
        stage_decode_rows(reinterpret_cast<uint8_t*>(staged),source,n,bucket);
        for (unsigned r = 0; r < bucket; ++r) {
            const auto& m = staged[r];
            CHECK(source[r].token == 99);
            if (r < n) { CHECK(m.token == 99 && m.count); continue; }
            CHECK(!m.count && !m.state && !m.pages && !m.shadow && !m.branches);
            CHECK(!m.pos && !m.cut && !m.sample && !m.token && !m.image);
            CHECK(m.first == r && m.start == r && m.input == r && m.logit == r);
        }
    }
    constexpr size_t fit = 4*sizeof(BatchRow)+2*sizeof(uint8_t*);
    CHECK(!decode_graph(graphs,3,false,3,32,32,2,fit));
    CHECK(!decode_graph(graphs,3,false,32,3,32,2,fit));
    CHECK(!decode_graph(graphs,3,false,32,32,3,2,fit));
    CHECK(!decode_graph(graphs,3,false,32,32,32,2,fit-1));
    CHECK(bool(decode_graph(graphs,3,false,32,32,32,2,fit)) == pad);
    CHECK(setenv("HDLAB_LONG_CTX_MULTI_GRAPH","1",1) == 0 && long_ctx_multi_graph());
    std::array<Graph,2*buckets> full{};
    for (unsigned i = 0; i < full.size(); ++i)
        full[i] = {decode_buckets[i%buckets],true,i >= buckets};
    for (unsigned n = 1; n <= 32; ++n) {
        auto* hit = decode_graph(full,n,true,32,32,32,32*4096,2u<<20);
        CHECK(bool(hit) == bool(lookup(n)));
        if (hit) CHECK(hit->rows == lookup(n)->rows && hit->long_context);
    }
    CHECK(!decode_graph(full,32,true,32,32,32,32*4096,1u<<20));
    graphs[2].exec = false;
    CHECK(pad ? lookup(4) && lookup(4)->rows == 8 : !lookup(4));
}
