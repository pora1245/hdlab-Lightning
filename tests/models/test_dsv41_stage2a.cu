#include "models/deepseek_v41_flash/dsv41_ops.hpp"
#include <numeric>
#include <algorithm>
#include "models/deepseek_v41_flash/dsv41_engram.hpp"
#include "models/deepseek_v41_flash/dsv41_marlin_repack.hpp"
#include <fstream>
#include <sys/resource.h>
#include <cmath>
namespace {
using namespace hdlab;
using namespace hdlab::dsv41;
using BF = __nv_bfloat16;
using Byte = uint8_t;
using std::string;
using std::vector;
#define CHECK(c)                                                                                             \
    do {                                                                                                     \
        if (!(c)) throw std::runtime_error(string(#c) + " at line " + std::to_string(__LINE__));             \
    } while (0)
#define GPU(c)                                                                                               \
    do {                                                                                                     \
        auto err_ = (c);                                                                                     \
        if (err_) throw std::runtime_error(string(#c) + " " + cudaGetErrorString(err_));                     \
    } while (0)

template <class T> struct Buffer {
    T* p{};
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        GPU(cudaMalloc(&p, n * sizeof(T)));
        GPU(cudaMemset(p, 0, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const void* src, size_t count, size_t off = 0) {
        CHECK(count + off <= n);
        GPU(cudaMemcpy(p + off, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    vector<T> read(size_t count = 0) const {
        if (!count) count = n;
        CHECK(count <= n);
        vector<T> v(count);
        GPU(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Fixture {
    safetensors::MappedShard shard;
    std::unordered_map<string, safetensors::TensorView> tensors;
    explicit Fixture(string path) {
        string error;
        if (!shard.open(path, tensors, {}, &error)) throw std::runtime_error(path + " " + error);
    }
    Projection matrix(string key) const { return {tensors.at(key + ".weight"), tensors.at(key + ".scale")}; }
};
template <class T> vector<T> load(std::ifstream& f, size_t count) {
    vector<T> v(count);
    CHECK(f.read(reinterpret_cast<char*>(v.data()), count * sizeof(T)));
    return v;
}
void test_engram(string dir, string oracle) {
    constexpr int m = 32;
    std::ifstream file(oracle, std::ios::binary);
    auto ids = load<int>(file, m);
    auto mask = load<Byte>(file, m);
    auto plain = load<HashRow>(file, m), masked = load<HashRow>(file, m);
    HashTables hashes(dir);
    CHECK(hashes.suffix(ids, 0) == plain);
    CHECK(hashes.suffix(ids, 0, mask) == masked);
    for (int j = 0; j < m; j++) {
        auto tail = hashes.suffix(ids, j, mask);
        CHECK(std::equal(tail.begin(), tail.end(), masked.begin() + j));
    }
    puts("SHA-256 verified. hashes_plain and hashes_masked each 1536/1536, all suffixes passed");
    auto input = load<float>(file, m * 20480), expected = load<float>(file, m * 20480);
    vector<BF> x(input.begin(), input.end());
    Fixture shard(dir + "/model-00047-of-00048.safetensors");
    auto proj = shard.matrix("layers.1.engram.wkv");
    auto w = repack({&proj, 1});
    Destination targets[3]{};
    for (int r = 0; r < 3; ++r) {
        GPU(cudaSetDevice(r));
        targets[r].device = r;
        GPU(cudaStreamCreateWithFlags(&targets[r].stream, cudaStreamNonBlocking));
        GPU(cudaMalloc(&targets[r].rows, m * 6336));
    }
    rlimit limit{};
    CHECK(!getrlimit(RLIMIT_MEMLOCK, &limit));
    if (limit.rlim_cur < 384006168ull * 264) {
        for (auto mode : {TableMode::Hybrid, TableMode::Ram}) {
            bool rejected = false;
            try {
                EngramTables guard(dir, m, std::array{0, 1, 2}, mode, 2ull << 30, true);
            } catch (const std::runtime_error& e) {
                rejected = string(e.what()).find("locked memory limit") != string::npos;
            }
            CHECK(rejected);
        }
        printf("Strict mlock hybrid and RAM rejected before allocation at memlock=%llu B\n",
               (unsigned long long)limit.rlim_cur);
    }
    EngramTables tables(dir, m, std::array{0, 1, 2}, TableMode::NvmeCache);
    GPU(cudaSetDevice(0));
    for (int l : {14, 1}) {
        tables.broadcast(l, masked, 1, targets);
        auto stats = tables.stats(l == 14);
        printf("L%d direct reads=%lu bytes=%lu failures=%lu\n", l, stats.io.reads, stats.io.bytes,
               stats.io.failures);
        CHECK(stats.io.reads && !stats.io.failures);
        tables.broadcast(l, masked, 2, targets);
        CHECK(tables.stats(l == 14).io.reads == stats.io.reads);
        vector<Byte> ref;
        for (int r = 0; r < 3; ++r) {
            GPU(cudaSetDevice(r));
            vector<Byte> data(m * 6336);
            GPU(cudaStreamSynchronize(targets[r].stream));
            GPU(cudaMemcpy(data.data(), targets[r].rows, data.size(), cudaMemcpyDeviceToHost));
            if (!r)
                ref = data;
            else
                CHECK(data == ref);
        }
    }
    vector<BF> reference;
    for (int r = 0; r < 3; ++r) {
        GPU(cudaSetDevice(r));
        Buffer<Byte> a(w.weights.size()), b(w.scales.size()), valid(m);
        Buffer<BF> q(20480), k(20480), h(x.size()), e(m * 6144), kv(m * 25600);
        a.put(w.weights.data(), a.n);
        b.put(w.scales.data(), b.n);
        q.put(shard.tensors.at("layers.1.engram.q_weight").data, q.n);
        k.put(shard.tensors.at("layers.1.engram.k_weight").data, k.n);
        h.put(x.data(), x.size());
        valid.put(mask.data(), m);
        CHECK(!engram(static_cast<Byte*>(targets[r].rows), valid.p, {a.p, b.p, q.p, k.p}, h.p, e.p, kv.p, m,
                      nullptr));
        auto out = h.read();
        if (!r)
            reference = out;
        else
            CHECK(!memcmp(reference.data(), out.data(), out.size() * 2));
        double aa = 0, bb = 0, ab = 0, err = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            double u = float(out[i]), v = expected[i];
            aa += u * u;
            bb += v * v;
            ab += u * v;
            err += (u - v) * (u - v);
            if (!mask[i / 20480]) CHECK(u == input[i]);
        }
        printf("L1 GPU %d Engram rel_l2=%.9g cos=%.12g\n", r + 1, sqrt(err / bb), ab / sqrt(aa * bb));
        CHECK(sqrt(err / bb) < .002 && ab / sqrt(aa * bb) > .9999);
        GPU(cudaFree(targets[r].rows));
        GPU(cudaStreamDestroy(targets[r].stream));
    }
}
} // namespace
namespace {
constexpr int maximum = 70000;
struct Replica {
    vector<Byte> reference;
    size_t at{};
    int rank{};
    template <class T> void check(const vector<T>& v) {
        auto data = reinterpret_cast<const Byte*>(v.data());
        size_t bytes = v.size() * sizeof(T);
        if (!rank)
            reference.insert(reference.end(), data, data + bytes);
        else
            CHECK(at + bytes <= reference.size() && !memcmp(reference.data() + at, data, bytes));
        at += bytes;
    }
};
template <class T> double relative(const vector<T>& got, const vector<float>& expected) {
    double error = 0, power = 0;
    CHECK(got.size() == expected.size());
    for (size_t i = 0; i < got.size(); i++) {
        double x = float(got[i]), y = expected[i];
        error += (x - y) * (x - y);
        power += y * y;
    }
    return sqrt(error / power);
}
template <class T> void repeat(Buffer<T>& b, const vector<T>& seed) {
    b.put(seed.data(), seed.size());
    for (size_t i = seed.size(); i < b.n; i *= 2)
        GPU(cudaMemcpyAsync(b.p + i, b.p, std::min(i, b.n - i) * sizeof(T), cudaMemcpyDeviceToDevice));
}
void test_window(Replica& replica, const float* table, BF* x, int n, const vector<float>& expected) {
    Buffer<int64_t> pos(n + 6);
    vector<int64_t> sequence(n + 6);
    std::iota(sequence.begin(), sequence.end(), 0);
    pos.put(sequence.data(), sequence.size());
    Buffer<BF> norm(512);
    norm.put(vector<BF>(512, BF(1.f)).data(), 512);
    Buffer<Byte> data((n + 6) * 584), ring(192 * 584), scratch((n + 127) * 584);
    Buffer<int> ids(n * 128);
    CHECK(!pack_window(x, norm.p, pos.p, table, data.p, n + 6, nullptr));
    auto packed = data.read();
    replica.check(packed);
    Buffer<BF> query(64 * 512), output(query.n), dense(n * 512);
    Buffer<int> joined(640), ptr(2);
    vector<int> last(128);
    for (int i = 0; i < 128; i++) last[i] = i < std::min(128, n) ? std::max(n - 128, 0) + i : -1;
    ids.put(last.data(), last.size());
    CHECK(!sparse_attention(query.p, data.p, n, ids.p, {}, nullptr, 0, nullptr, nullptr,
                            {dense.p, joined.p, ptr.p}, output.p, 1, nullptr));
    auto values = dense.read();
    replica.check(output.read());
    auto err = relative(vector<BF>(values.end() - 512, values.end()), expected);
    printf("SWA n=%d final row oracle rel_l2=%.9g\n", n, err);
    CHECK(err < .002);
    for (int chunk : {n, 512}) {
        Window win{ring.p};
        uint8_t* view;
        for (int i = 0; i < n; i += chunk) {
            int m = std::min(chunk, n - i), hist = std::min(127, i);
            CHECK(!win.prepare(data.p + i * 584, m, scratch.p, view, ids.p, nullptr));
            auto indices = ids.read(m * 128);
            for (int j = 0; j < m; ++j)
                for (int k = 0; k < 128; k++) {
                    int p = i + j, r = std::max(0, p - 127) + k;
                    CHECK(indices[128 * j + k] == (r > p ? -1 : m <= 65 ? r % 192 : r - i + hist));
                }
            if (m > 65) {
                auto temp = scratch.read((m + hist) * 584);
                CHECK(!memcmp(temp.data(), packed.data() + (i - hist) * 584, temp.size()));
            }
            CHECK(!win.commit(m, view, nullptr));
        }
        auto check = [&]() {
            auto bytes = ring.read();
            for (int j = std::max(0, win.len - 192); j < win.len; j++)
                CHECK(!memcmp(bytes.data() + j % 192 * 584, packed.data() + j * 584, 584));
            replica.check(bytes);
        };
        check();
        auto saved = ring.read();
        for (int a : {0, 2, 5}) {
            ring.put(saved.data(), saved.size());
            win.len = n;
            CHECK(!win.prepare(data.p + n * 584, 6, nullptr, view, ids.p, nullptr));
            auto bytes = ring.read();
            for (int j = std::max(0, n - 128); j < n; ++j)
                CHECK(!memcmp(bytes.data() + j % 192 * 584, saved.data() + j % 192 * 584, 584));
            CHECK(!win.verify(a, nullptr) && win.len == n + a + 1);
            for (int j = std::max(0, win.len - 128); j < win.len; j++)
                CHECK(!memcmp(bytes.data() + j % 192 * 584, packed.data() + j * 584, 584));
            replica.check(bytes);
        }
    }
}
void test_rope(Replica& replica, float* base, float* yarn) {
    CHECK(!rope_tables(base, yarn, maximum + 6, nullptr));
    vector<int> ids{69999, 0, 65535, 65536, 18, 1534};
    Buffer<int> positions(ids.size());
    positions.put(ids.data(), ids.size());
    for (auto table : {base, yarn}) {
        vector<float> freq((maximum + 6) * 64);
        GPU(cudaMemcpy(freq.data(), table, freq.size() * 4, cudaMemcpyDeviceToHost));
        replica.check(freq);
        for (int p : ids)
            for (int i = 0; i < 32; i++) {
                float f = 1.f / powf(table == base ? 10000.f : 160000.f, i / 32.f);
                if (table == yarn) {
                    float smooth = 1 - std::clamp((i - 15.f) / 10.f, 0.f, 1.f);
                    f = f / 16 * (1 - smooth) + f * smooth;
                }
                CHECK(fabsf(freq[p * 64 + i] - cosf(p * f)) < 2e-6f);
                CHECK(fabsf(freq[p * 64 + 32 + i] - sinf(p * f)) < 2e-6f);
            }
        for (int heads : {1, 32, 64}) {
            int dim = heads == 32 ? 128 : 512;
            Buffer<BF> x(ids.size() * heads * dim);
            vector<BF> expected(x.n);
            for (size_t i = 0; i < x.n; i++) expected[i] = float(i % 37) / 32;
            x.put(expected.data(), x.n);
            for (bool inv : {false, true}) {
                CHECK(!rotate(x.p, ids.size(), heads, dim, positions.p, table, inv, nullptr));
                for (size_t i = 0; i < x.n; i += dim)
                    for (int j = 0; j < 32; j++) {
                        auto a = i + dim - 64 + j * 2;
                        float u = expected[a], v = expected[a + 1];
                        int k = ids[i / dim / heads] * 64 + j;
                        float c = freq[k], s = freq[k + 32] * (inv ? -1 : 1);
                        expected[a] = u * c - v * s;
                        expected[a + 1] = u * s + v * c;
                    }
                auto got = x.read();
                replica.check(got);
                CHECK(!memcmp(expected.data(), got.data(), x.n * 2));
            }
        }
    }
}
struct Cache {
    int pages;
    Buffer<Byte> kv, key;
    Buffer<int> map;
    Pages a, b;
    Cache(int rows)
        : pages((rows + 63) / 64), kv(pages * 64 * 384), key(pages * 64 * 68), map(pages),
          a{kv.p, map.p, 64, pages}, b{key.p, map.p, 64, pages} {
        vector<int> ids(pages);
        std::iota(ids.rbegin(), ids.rend(), 0);
        map.put(ids.data(), pages);
    }
    vector<float> unpack(int n) {
        auto raw = key.read();
        vector<float> out(n * 128);
        for (int i = 0; i < n; i++) {
            auto p = raw.data() + (pages - 1 - i / 64) * 64 * 68;
            for (int d = 0; d < 128; d++) {
                int c = (p[i % 64 * 64 + d / 2] >> (4 * (d % 2))) & 15;
                const float lut[]{0, .5, 1, 1.5, 2, 3, 4, 6};
                out[128 * i + d] = ldexpf((c & 8 ? -1 : 1) * lut[c & 7], p[4096 + i % 64 * 4 + d / 32] - 127);
            }
        }
        return out;
    }
};
void test_select(Replica& replica, Cache& cache, Buffer<BF>& q, Buffer<float>& w, int width,
                 const vector<float>& keys, int rows) {
    Buffer<int> lens(rows), blocks(2048 * rows), top(512 * rows);
    vector<int> visible(rows, width);
    visible.front() = 0;
    visible[1] = 17;
    visible[2] = width - 1;
    lens.put(visible.data(), rows);
    Buffer<Byte> scratch(logits_cap);
    // Force the very same input through one-row and automatic 128 MiB chunks.
    vector<int> previous;
    for (size_t bytes : {size_t(4 * (width + (width + 7) / 8 + 2)), logits_cap}) {
        CHECK(!index_select(q.p, w.p, cache.b, lens.p, rows, width, {top.p, blocks.p, nullptr, 128},
                            scratch.p, bytes, nullptr));
        auto candidates = blocks.read(), source = top.read();
        replica.check(candidates);
        replica.check(source);
        CHECK(!index_select(q.p, w.p, cache.b, lens.p, rows, width, {top.p, nullptr, blocks.p, 128},
                            scratch.p, bytes, nullptr));
        auto final = top.read();
        replica.check(final);
        if (!previous.empty()) {
            CHECK(previous == final);
            continue;
        }
        previous = final;
        auto hostq = q.read();
        auto weights = w.read();
        for (int row : {0, 1, 2, rows - 1}) {
            int n = visible[row];
            vector<float> score(n), peaks((n + 7) / 8, -INFINITY);
            for (int j = 0; j < n; ++j) {
                for (int h = 0; h < 32; ++h) {
                    float dot = 0;
                    for (int d = 0; d < 128; ++d)
                        dot += float(hostq[row * 4096 + h * 128 + d]) * keys[j * 128 + d];
                    score[j] += std::max(0.f, dot) * weights[row * 32 + h];
                }
                peaks[j / 8] = std::max(peaks[j / 8], score[j]);
            }
            if (n) peaks.back() = INFINITY;
            auto best = [](const vector<float>& v, int k) {
                vector<int> ids(v.size());
                std::iota(ids.begin(), ids.end(), 0);
                std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return v[a] > v[b]; });
                if (ids.size() > size_t(k)) ids.resize(k);
                std::sort(ids.begin(), ids.end());
                ids.resize(k, -1);
                return ids;
            };
            auto wanted = best(peaks, 2048);
            CHECK(std::equal(wanted.begin(), wanted.end(), candidates.begin() + row * 2048));
            auto check = [&](const vector<int>& output) {
                auto ref = best(score, 512);
                for (int j = 0; j < 512; j++)
                    CHECK(output[row * 512 + j] == (ref[j] < 0 ? -1 : ref[j] + 128));
            };
            check(source);
            if (n > 16384)
                for (int j = 0; j < n; ++j)
                    if (!std::binary_search(wanted.begin(), wanted.end(), j / 8)) score[j] = -INFINITY;
            check(final);
        }
    }
}
// Compare all output bits in place, including the short last chunk. Retain
// one token per chunk for the cross-device comparison as well.
__global__ void compare_output(const uint16_t* a, const uint16_t* b, int* diff) {
    size_t row = size_t(blockIdx.x) * 32768;
    unsigned delta = 0;
    for (int d = threadIdx.x; d < 32768; d += 256) delta |= a[row + d] ^ b[row + d];
    if (delta) atomicOr(diff, int(delta));
}
__global__ void rebase(int* ids, int shift) {
    int i = blockIdx.x * 512 + threadIdx.x;
    if (ids[i] >= 0) ids[i] += shift;
}
__global__ void fill_query(BF* q, const BF* seed) {
    for (int d = threadIdx.x; d < 32768; d += 256)
        q[size_t(blockIdx.x) * 32768 + d] = seed[blockIdx.x * 5120 + d % 5120];
}
void attention_chunks(Replica& replica, Cache& cache, const BF* x, const float* table, int ratio,
                      int n, const int* pos, const int* lens, const int* top) {
    Buffer<BF> norm(512), q(size_t(n) * 32768), full(q.n), piece(512 * 32768), dense((n + n/ratio) * 512);
    Buffer<int64_t> positions(n);
    vector<int64_t> seq(n);
    std::iota(seq.begin(), seq.end(), 0);
    positions.put(seq.data(), n);
    norm.put(vector<BF>(512, BF(1.f)).data(), 512);
    Buffer<Byte> packed(n * 584), ring(192 * 584), tmp(n * 584);
    Buffer<int> ids(n * 128), extra(n * 512), joined(n * 640), ptr(n + 1), diff(1);
    CHECK(!pack_window(x, norm.p, positions.p, table, packed.p, n, nullptr));
    fill_query<<<n, 256>>>(q.p, x);
    CHECK(!rotate(q.p, n, 64, 512, pos, table, false, nullptr));
    for (int chunk : {n, 512}) {
        Window window{ring.p};
        for (int i = 0; i < n; i += chunk) {
            int m = std::min(n - i, chunk), view_rows = m + std::min(i, 127);
            Byte* view;
            CHECK(!window.prepare(packed.p + i * 584, m, tmp.p, view, ids.p, nullptr));
            GPU(cudaMemcpyAsync(extra.p, top + i * 512, m * 2048, cudaMemcpyDeviceToDevice));
            rebase<<<m, 512>>>(extra.p, view_rows - 128);
            BF* output = chunk == n ? full.p : piece.p;
            CHECK(!sparse_attention(q.p + size_t(i) * 32768, view, view_rows, ids.p, cache.a,
                                    lens + i + m - 1, (i + m) / ratio, extra.p, nullptr,
                                    {dense.p, joined.p, ptr.p}, output, m, nullptr));
            CHECK(!rotate(output, m, 64, 512, pos + i, table, true, nullptr));
            CHECK(!window.commit(m, view, nullptr));
            if (chunk != n) {
                compare_output<<<m, 256>>>(reinterpret_cast<uint16_t*>(full.p + size_t(i) * 32768),
                                          reinterpret_cast<uint16_t*>(piece.p), diff.p);
                replica.check(piece.read(32768));
            }
        }
    }
    CHECK(diff.read()[0] == 0);
    printf("MLA + inverse RoPE n=%d ratio=%d chunk=512 all outputs rel_l2=0 bit_diff=0\n", n, ratio);
}
// Run all causal queries twice. The second pass hides all pages beyond
// each 512-row boundary, including a short final chunk beyond 65536.
void full_index(Replica& replica, Cache& cache, QueryWeights weights, const vector<float>& seed, const BF* x,
                const float* table, int ratio, int n) {
    int width = n / ratio;
    Buffer<int> pos(n), lens(n), top(n * 512), blocks(ratio == 1 ? n * 2048 : 1);
    Buffer<BF> qr(n * 1280), q(n * 4096);
    Buffer<float> w(n * 32);
    Buffer<Byte> scratch(logits_cap);
    vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    pos.put(ids.data(), n);
    for (int& v : ids) v = (v + 1) / ratio;
    lens.put(ids.data(), n);
    vector<int> expected, expected_blocks;
    for (int chunk : {n, 512}) {
        repeat(qr, vector<BF>(seed.begin(), seed.end()));
        for (int i = 0; i < n; i += chunk) {
            int m = std::min(chunk, n - i);
            CHECK(!index_queries(x + i * 5120, qr.p + i * 1280, weights, pos.p + i, table, q.p + i * 4096,
                                 w.p + i * 32, m, nullptr));
            Selection out{top.p + i * 512, ratio == 1 ? blocks.p + i * 2048 : nullptr, nullptr, 128};
            CHECK(!index_select(q.p + i * 4096, w.p + i * 32, cache.b, lens.p + i, m, (i + m) / ratio, out,
                                scratch.p, scratch.n, nullptr));
        }
        if (chunk == n) {
            expected = top.read();
            expected_blocks = blocks.read();
            replica.check(expected);
            replica.check(expected_blocks);
            replica.check(q.read());
            replica.check(w.read());
        } else {
            CHECK(expected == top.read());
            CHECK(expected_blocks == blocks.read());
        }
    }
    attention_chunks(replica, cache, x, table, ratio, n, pos.p, lens.p, top.p);
    printf("all %d index rows ratio=%d width=%d chunk=512 top IDs identical, scratch=%zu B\n", n, ratio,
           width, scratch.n);
}
void test_ops(Replica& replica, string oracle, string dir) {
    std::ifstream file(oracle, std::ios::binary);
    file.seekg(32 * (4 + 1 + 2 * sizeof(HashRow) + 20480 * 8));
    auto xseed = load<float>(file, 256 * 5120), qrseed = load<float>(file, 256 * 1280);
    Buffer<BF> x((maximum + 6) * 5120);
    repeat(x, vector<BF>(xseed.begin(), xseed.end()));
    Buffer<float> base((maximum + 6) * 64), yarn(base.n);
    test_rope(replica, base.p, yarn.p);
    for (int n : {64, 1536, 20480, 70000})
        test_window(replica, n == 64 ? base.p : yarn.p, x.p, n, load<float>(file, 512));
    puts("Dual RoPE and SWA 64/1536/20480/70000, chunk 512, verify 0/2/5 passed");
    for (int ratio : {2, 1}) {
        Fixture shard(dir + (ratio == 2 ? "/official-model-00005-of-00048.safetensors"
                                        : "/official-model-00023-of-00048.safetensors"));
        string prefix = ratio == 2 ? "layers.2.attn." : "layers.20.attn.";
        auto put = [&](Buffer<BF>& buf, string name) {
            auto t = shard.tensors.at(prefix + name + ".weight");
            CHECK(t.nbytes == buf.n * 2);
            buf.put(t.data, buf.n);
        };
        Buffer<BF> kv(512 * 5120), gate(kv.n), norm(512), wk(128 * 512), knorm(128), proj(32 * 5120);
        put(kv, "compressor.wkv");
        if (ratio == 2) put(gate, "compressor.wgate");
        put(norm, "compressor.norm");
        put(wk, "indexer.wk");
        put(knorm, "indexer.k_norm");
        put(proj, "indexer.weights_proj");
        auto projection = shard.matrix(prefix + "indexer.wq_b");
        auto packed = repack({&projection, 1});
        Buffer<Byte> marlin(packed.weights.size()), scale(packed.scales.size());
        marlin.put(packed.weights.data(), marlin.n);
        scale.put(packed.scales.data(), scale.n);
        CompressionWeights weights{kv.p, gate.p, norm.p, wk.p, knorm.p};
        Buffer<float> values(maximum * 512), scores(values.n), carry(1024);
        Buffer<BF> latent(values.n), key(maximum * 128);
        Buffer<int> visible(maximum), pos(maximum), slots(maximum);
        CompressionScratch s{values.p, scores.p, latent.p, key.p, visible.p, pos.p, slots.p};
        auto expected = load<float>(file, 256 / ratio * 512);
        auto weight = load<float>(file, 256 * 32);
        const float* table = yarn.p;
        auto advance = [&](Compressor& c, Cache& cache, int m, int accepted) {
            int start = c.len;
            CHECK(!c.prepare(x.p + start * 5120, m, weights, s, table, nullptr));
            if (m <= 6) {
                Cache preview(520);
                auto prior = cache.kv.read(), prior_key = cache.key.read();
                preview.kv.put(prior.data(), prior.size());
                preview.key.put(prior_key.data(), prior_key.size());
                CHECK(!c.preview(s, preview.a, preview.b, table, nullptr));
                CHECK(prior == cache.kv.read() && prior_key == cache.key.read());
                CHECK(prior != preview.kv.read() && prior_key != preview.key.read());
                auto v = visible.read(m);
                for (int j = 0; j < m; j++) CHECK(v[j] == (start + j + 1) / ratio);
            }
            CHECK(!c.commit_or_rollback(start + accepted, s, cache.a, cache.b, table, nullptr));
        };
        for (int start : {511, 512})
            for (int a : {0, 2, 5}) {
                Cache spec(520), plain(520);
                Compressor c{ratio, 0, carry.p, carry.p + 512};
                advance(c, spec, start, start);
                advance(c, spec, 6, a + 1);
                CHECK(c.len == start + a + 1 && c.has_carry() == (ratio == 2 && c.len % 2));
                int end = c.len;
                auto saved = carry.read();
                c.len = 0;
                advance(c, plain, end, end);
                CHECK(spec.kv.read() == plain.kv.read() && spec.key.read() == plain.key.read());
                if (c.has_carry()) CHECK(saved == carry.read());
            }
        for (int n : {1536, 20480, 70000}) {
            Cache cache(n), chunked(n);
            Compressor c{ratio, 0, carry.p, carry.p + 512};
            advance(c, cache, n, n);
            auto full = latent.read(n / ratio * 512);
            replica.check(full);
            auto sample = vector<BF>(full.begin(), full.begin() + expected.size());
            double err = relative(sample, expected);
            printf("ratio=%d n=%d latent oracle rel_l2=%.8g\n", ratio, n, err);
            CHECK(err < .002);
            c.len = 0;
            while (c.len < n) {
                int m = std::min(512, n - c.len), off = c.len / ratio;
                advance(c, chunked, m, m);
                auto got = latent.read(m / ratio * 512);
                CHECK(!memcmp(full.data() + off * 512, got.data(), got.size() * 2));
            }
            auto a = cache.kv.read(), b = cache.key.read();
            replica.check(a);
            replica.check(b);
            CHECK(a == chunked.kv.read() && b == chunked.key.read());
            full_index(replica, cache, {marlin.p, scale.p, proj.p}, qrseed, x.p, table, ratio, n);
            auto keys = cache.unpack(n / ratio);
            auto ref_kv = load<float>(file, 512), ref_key = load<float>(file, 128),
                 ref_q = load<float>(file, 4096);
            CHECK(keys.size() >= 128);
            vector<float> last(128);
            for (int j = 0; j < 128; j++) last[j] = keys.at(keys.size() - 128 + j);
            double key_err = relative(last, ref_key);
            constexpr int rows = 6;
            vector<int> positions(rows);
            std::iota(positions.begin(), positions.end(), n - rows);
            pos.put(positions.data(), rows);
            Buffer<BF> qr(rows * 1280), q(rows * 4096);
            vector<BF> input;
            for (int p : positions)
                input.insert(input.end(), qrseed.begin() + p % 256 * 1280,
                             qrseed.begin() + (p % 256 + 1) * 1280);
            qr.put(input.data(), input.size());
            Buffer<float> w(rows * 32);
            CHECK(!index_queries(x.p + (n - rows) * 5120, qr.p, {marlin.p, scale.p, proj.p}, pos.p, table,
                                 q.p, w.p, rows, nullptr));
            auto got = q.read();
            replica.check(got);
            replica.check(w.read());
            double qerr = relative(vector<BF>(got.end() - 4096, got.end()), ref_q);
            printf("chunked rel_l2=0 FP4 K rel_l2=%.9g Q rel_l2=%.9g\n", key_err, qerr);
            CHECK(key_err < .002 && qerr < .002);
            auto ww = w.read();
            for (int i = 0; i < rows * 32; i++)
                CHECK(ww[i] == weight[(n - rows + i / 32) % 256 * 32 + i % 32]);
            // Identical zero scores exercise ties beyond both cutoffs.
            GPU(cudaMemset(q.p + 2 * 4096, 0, 8192));
            test_select(replica, cache, q, w, n / ratio, keys, rows);
            // Exercise the MLA interface with an equal-weight attention oracle.
            int width = n / ratio;
            Buffer<int> length(1), top(512), joined(640), offset(2), window_ids(128);
            length.put(&width, 1);
            Buffer<float> scratch(width + 2);
            CHECK(!index_select(q.p + 5 * 4096, w.p + 5 * 32, cache.b, length.p, 1, width,
                                {top.p, nullptr, nullptr, 128}, scratch.p, scratch.n * 4, nullptr));
            Buffer<BF> dense((128 + width) * 512), attention_q(64 * 512), output(64 * 512);
            Buffer<Byte> window(128 * 584);
            vector<int> ids(128);
            std::iota(ids.begin(), ids.end(), 0);
            window_ids.put(ids.data(), 128);
            CHECK(!sparse_attention(attention_q.p, window.p, 128, window_ids.p, cache.a, length.p, width,
                                    top.p, nullptr, {dense.p, joined.p, offset.p}, output.p, 1, nullptr));
            auto d = dense.read(), y = output.read();
            replica.check(y);
            auto err_kv = relative(vector<BF>(d.end() - 512, d.end()), ref_kv);
            auto selected = top.read();
            vector<float> mean(512);
            for (int id : selected)
                for (int j = 0; j < 512; j++) mean[j] += float(d.at(id * 512 + j)) / 640;
            auto mla_error = relative(vector<BF>(y.begin(), y.begin() + 512), mean);
            printf("compressed oracle rel_l2=%.8g MLA uniform attention rel_l2=%.8g\n", err_kv, mla_error);
            CHECK(err_kv < .002 && mla_error < .005);
        }
    }
}
} // namespace
int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    CHECK(argc == 4 && getenv("CUDA_VISIBLE_DEVICES") && string(getenv("CUDA_VISIBLE_DEVICES")) == "1,2,3");
    CHECK(getenv("CUDA_MODULE_LOADING") && string(getenv("CUDA_MODULE_LOADING")) == "EAGER");
    CHECK(getenv("CUDA_DEVICE_ORDER") && string(getenv("CUDA_DEVICE_ORDER")) == "PCI_BUS_ID");
    int devices;
    GPU(cudaGetDeviceCount(&devices));
    CHECK(devices == 3);
    test_engram(argv[1], argv[2]);
    Replica replica;
    replica.reference.reserve(4ull << 30);
    for (int r = 0; r < 3; r++) {
        GPU(cudaSetDevice(r));
        cudaDeviceProp device{};
        GPU(cudaGetDeviceProperties(&device, r));
        constexpr int sms[]{128, 110, 108};
        CHECK(device.multiProcessorCount == sms[r]);
        printf("GPU %d SMs=%d\n", r + 1, device.multiProcessorCount);
        replica.rank = r;
        replica.at = 0;
        test_ops(replica, argv[2], argv[3]);
        CHECK(replica.at == replica.reference.size());
        printf("GPU %d %zu bytes checked\n", r + 1, replica.at);
    }
    puts("Stage 2A bit_diff=0");
}
