// SPDX-License-Identifier: Apache-2.0
// Host only. No engine, driver or CUDA contexts.
#include "dsv41_forward.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <numeric>
#include <random>
#include <unistd.h>

using namespace hdlab;
using namespace hdlab::dsv41;

static void check_lru() {
    decltype(Rank::decode_graphs) keys{};
    static_assert(keys.size() == 7 && keys.front().parts.size() == 3);
    uint64_t clock = 0, evictions = 0;
    auto touch = [&](int m, int width, bool mask) {
        auto hit = std::find_if(keys.begin(), keys.end(), [&](const auto& key) {
            return key.rows == m && key.width == width && key.vocab_masked == mask;
        });
        if (hit != keys.end()) {
            hit->last_used = ++clock;
            return;
        }
        auto& key = decode_victim(keys);
        if (key.last_used) ++evictions;
        key.rows = m;
        key.width = width;
        key.vocab_masked = mask;
        key.last_used = ++clock;
    };
    for (int m : core::DecodeGraphPolicy::rows) touch(m, 256, false);
    assert(!evictions);
    touch(1, 256, false);
    assert(decode_victim(keys).rows == 2);
    for (int width : {256, 1024, 4096, 256})
        for (int m = 32; m; --m) {
            touch(m, width, m % 2);
            assert(std::count_if(keys.begin(), keys.end(), [](auto& k){ return k.rows != 0; }) == 7);
        }
    assert(evictions > 100);
}

static void check_lookup() {
    unsetenv("HDLAB_DSV41_ENGRAM_LOOKUP_THREADS");
    assert(engram_lookup_threads() == 8);
    setenv("HDLAB_DSV41_ENGRAM_LOOKUP_THREADS", "1", 1);
    assert(engram_lookup_threads() == 1);
    unsetenv("HDLAB_DSV41_ENGRAM_LOOKUP_THREADS");
    constexpr size_t n = 8192, tokens = 683;
    std::mt19937 rng(17);
    std::vector<uint8_t> data(n * 264);
    for (auto& b : data) b = rng();
    const int fd = open("/tmp", O_TMPFILE | O_RDWR, 0600);
    assert(fd >= 0 && pwrite(fd, data.data(), data.size(), 0) == ssize_t(data.size()));
    assert(fsync(fd) == 0);
    TablePart parts[]{
        {0, n * 256, 256, 256, 1, Dtype::Fp8E4M3, PinKind::EvictableCache},
        {n * 256, n * 8, 8, 8, 1, Dtype::E8M0, PinKind::PinnedMlock}};
    TableDescriptor desc{};
    desc.parts = parts;
    desc.width = 256;
    desc.row_count = n;
    desc.scale_group = 32;
    desc.format = QuantFormatId::Fp8E4M3;
    desc.mode = TableMode::Hybrid;
    desc.cache_bytes = 1024 * 256;
    desc.decode = pack_engram;
    std::vector<HashRow> rows(tokens);
    for (auto& row : rows)
        for (auto& layer : row)
            for (auto& id : layer) id = rng() % n;
    for (unsigned threads : {1, 8}) {
        LookupPool pool(threads);
        ResidentGather l1(data.data(), data.data() + n * 256, n, pool);
        TableStoreOptions opts{};
        opts.fd = fd;
        opts.max_rows = tokens * 24;
        opts.lock_row_cache = false;
        opts.lookup_pool = &pool;
        TieredTableStore l14(desc, opts);
        EngramUnique map;
        map.reserve(tokens);
        std::vector<uint64_t> ids(tokens * 24);
        std::vector<uint8_t> compact(ids.size() * 264), out(compact.size());
        uint64_t gen = 0;
        for (size_t length : {1, 21, 22, 64, 683, 683, 32, 1}) {
            for (unsigned layer : {0, 1}) {
                auto needed = map.compact(pool,std::span(rows).first(length), layer, ids);
                std::fill(out.begin(), out.end(), 0xff);
                if (!layer) {
                    assert(l1.gather(map.resident(needed), compact));
                } else {
                    MatrixView view{compact.data(), compact.size(), 264, uint32_t(needed), 256, 1, Dtype::U8};
                    assert(l14.lookup(std::span(ids).first(needed), ++gen, view,
                                      {&pool, sizeof(pool)}) == DispatchStatus::Ok);
                }
                pool.ranges(length * 24, [&](unsigned, size_t begin, size_t end) noexcept {
                    map.expand_range(compact.data(), out.data(), begin, end);
                });
                for (size_t i = 0; i < length * 24; ++i) {
                    const size_t id = rows[i / 24][layer][i % 24];
                    assert(!std::memcmp(out.data() + i * 264, data.data() + id * 256, 256));
                    assert(!std::memcmp(out.data() + i * 264 + 256, data.data() + n * 256 + id * 8, 8));
                }
            }
        }
        assert(l14.stats().hits && l14.stats().evictions && !l14.stats().io.failures);
    }
    close(fd);
}

static void check_wave18_hash() {
    LookupPool pool(8);
    std::mt19937_64 rng(18);
    for (uint64_t p : {3ull,7ull,16000057ull,16000889ull,4294967291ull}) {
        const auto magic = uint64_t((__uint128_t(1)<<64)/p);
        for (auto x : std::array<uint64_t,7>{0,1,p-1,p,p+1,UINT64_MAX-1,UINT64_MAX})
            assert(HashTables::fastmod(x,p,magic)==x%p);
        for (int j=0; j<100000; ++j) {
            const auto x = rng();
            assert(HashTables::fastmod(x,p,magic)==x%p);
        }
    }
    constexpr size_t m=16384;
    std::vector<HashRow> rows(m);
    EngramUnique ref, test;
    test.reserve(m);
    ref.reserve(m);
    std::vector<uint64_t> a(m*24),b(m*24);
    // Cross-worker duplicates must fall back safely. Also exercise every
    // uneven column split, padding and lane-local reverse mapping.
    for (unsigned lanes : {2,3,5,8,13,16}) {
        LookupPool workers(lanes);
        for (bool disjoint : {false,true}) {
            const size_t count=683;
            for (auto& row:std::span(rows).first(count))
                for (unsigned c=0;c<24;++c) row[0][c]=(disjoint ? 256*c : 0)+rng()%249;
            const auto span=std::span(rows).first(count);
            const auto n=ref.compact(span,0,a);
            assert(test.compact(workers,span,0,b)==n);
            assert(std::equal(a.begin(),a.begin()+n,b.begin()));
            std::vector<uint8_t> src(n*264),dst(count*24*264);
            for (size_t i=0;i<n;++i) std::memcpy(src.data()+i*264,&a[i],4);
            workers.ranges(count*24,[&](unsigned,size_t lo,size_t hi) noexcept {
                test.expand_range(src.data(),dst.data(),lo,hi);
            });
            for (size_t i=0;i<count*24;++i)
                assert(!std::memcmp(dst.data()+i*264,&rows[i/24][0][i%24],4));
        }
    }
    for (unsigned range : {1u,37u,380000000u}) {
        for (auto& row:rows) for (auto& layer:row) for (unsigned col=0;col<24;++col)
            layer[col] = col*16000000u + rng()%std::min(range,16000000u);
        for (unsigned layer : {0,1}) {
            const size_t n=ref.compact(rows,layer,a);
            auto start=std::chrono::steady_clock::now();
            assert(n==test.compact(pool,rows,layer,b));
            auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start);
            assert(std::equal(a.begin(),a.begin()+n,b.begin()));
            if (!layer) assert(std::equal(ref.resident(n).begin(),ref.resident(n).end(),test.resident(n).begin()));
            std::printf("CPU compact rows=%zu layer=%u unique=%zu ms=%.3f\n",m,layer,n,elapsed.count());
        }
    }
    const char* dir=std::getenv("HDLAB_TEST_ENGRAM_DIR");
    if (!dir) return; // real asset is external to the synthetic CTest fixture
    HashTables hashes(dir);
    std::vector<int> tokens(m);
    for (int& x:tokens) x=rng()%129280;
    for (size_t prefix : {0,1,2,3,8}) {
        const auto all=std::span(tokens);
        const auto expected=hashes.suffix(all,prefix);
        for (unsigned layer:{0,1}) {
            auto start=std::chrono::steady_clock::now();
            hashes.layer_suffix(pool,std::span(rows).first(m-prefix),layer,all.first(prefix),all.subspan(prefix));
            auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start);
            for (size_t i=0;i<m-prefix;++i) assert(rows[i][layer]==expected[i][layer]);
            if (!prefix) {
                const auto n=ref.compact(rows,layer,a);
                assert(test.compact(pool,rows,layer,b)==n);
                assert(std::equal(a.begin(),a.begin()+n,b.begin()));
            }
            std::printf("CPU hash rows=%zu layer=%u prefix=%zu ms=%.3f bit_diff=0\n",m-prefix,layer,prefix,elapsed.count());
        }
    }
}
static void check_wave18_index() {
    for (int peers : {2,3,4}) for (int m : {1,512,513,1281,2687,8191,16384}) {
        std::vector<int> top(m*512,-1);
        for (int rank=0;rank<peers;++rank) {
            auto part=index_range(m,rank,peers);
            assert(part.count<=index_range(m,0,peers).count);
            for (int i=part.first*512; i<(part.first+part.count)*512; ++i) {
                assert(top[i]==-1);
                top[i]=i;
            }
        }
        for (int i=0;i<m*512;++i) assert(top[i]==i);
        // Reassemble every peer's output including short final packets.
        const int chunk=index_range(m,0,peers).count;
        for (int receiver=0; receiver<peers; ++receiver) {
            std::vector<int> joined(m*512,-1);
            const auto self=index_range(m,receiver,peers);
            std::copy_n(top.data()+self.first*512,self.count*512,joined.data()+self.first*512);
            for (int base=0; base<chunk;) {
                const auto packet=index_packet(chunk-base,128,5);
                const int count=packet.count();
                assert(count>0 && count<=640 && base+count<=chunk);
                std::vector<int> gathered(peers*count*512,-1);
                for (int r=0;r<peers;++r) {
                    auto range=index_range(m,r,peers);
                    const int live=packet.live(range,base);
                    if (!live || r==receiver) continue;
                    auto* wire=gathered.data()+r*count*512;
                    int start=(range.first+base)*512;
                    std::copy_n(top.data()+start,live*512,wire);
                    std::copy_n(wire,live*512,joined.data()+start);
                }
                base+=count;
            }
            assert(joined==top);
        }
    }
    std::mt19937 rng(18);
    for (int visible : {0,1,511,512,513,16384,16385,32767,32768}) {
        std::vector<int> blocks(candidate_blocks);
        std::iota(blocks.begin(),blocks.end(),0);
        if (visible>candidate_keys) {
            blocks.resize((visible+7)/8);
            std::iota(blocks.begin(),blocks.end(),0);
            std::shuffle(blocks.begin(),blocks.end()-1,rng);
            blocks[candidate_blocks-1]=blocks.back();
            blocks.resize(candidate_blocks);
            std::sort(blocks.begin(),blocks.end());
        }
        std::vector<int> ref,compact;
        for (int i=0;i<visible;++i)
            if (std::binary_search(blocks.begin(),blocks.end(),i/8)) ref.push_back(i);
        for (int i=0;i<candidate_keys;++i) {
            int id=candidate_key(blocks.data(),visible,i);
            if (id>=0) compact.push_back(id);
        }
        assert(compact==ref);
        for (int ties : {1,17}) {
            auto select=[&](std::vector<int> ids) {
                std::stable_sort(ids.begin(),ids.end(),[=](int a,int b){return a%ties>b%ties;});
                ids.resize(512,-1);
                return ids;
            };
            assert(select(ref)==select(compact));
        }
    }
    std::puts("CPU index split TP2/3/4 and 32K candidate mapping PASS");
}

int main() {
    check_wave18_hash();
    check_wave18_index();
    check_lru();
    check_lookup();
}
