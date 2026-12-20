#include "core/timetable.hpp"
#include "quant/fitq10/fitq10_loader.hpp"
#include "quant/common/views.hpp"
#include "quant/fitq10/fitq10_gpu_loader.cuh"
#include "quant/fitq10/canonical_json.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__)
#define HDLAB_X86_LOADER_SIMD 1
#include <immintrin.h>
#else
#define HDLAB_X86_LOADER_SIMD 0
#endif

namespace hdlab::fitq10 {
namespace {
using namespace detail;
using F = QuantFormatId;

// Non-null empty target solely for 0-byte pread_span returns (never placed in StorageView/WeightView).
constexpr uint8_t kEmptySpanByte = 0;

alignas(16) constexpr uint32_t k_sha256[64]{
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#if HDLAB_X86_LOADER_SIMD
bool has_sha_ni() {
    static const bool supported = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("sha") &&
               __builtin_cpu_supports("sse4.1") &&
               __builtin_cpu_supports("ssse3");
    }();
    return supported;
}

__attribute__((target("sha,sse4.1,ssse3")))
void compress_blocks_shani(uint32_t state[8], const uint8_t* p, size_t blocks) {
    // Pack state[0..7] = {A, B, C, D, E, F, G, H} into:
    //   state0 = [A, B, E, F], state1 = [C, D, G, H] (MSB lane 3 down to LSB lane 0).
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);
    state1 = _mm_shuffle_epi32(state1, 0x1B);
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    const __m128i shuf_mask = _mm_set_epi64x(
        static_cast<long long>(0x0c0d0e0f08090a0bULL),
        static_cast<long long>(0x0405060700010203ULL));

#define HDLAB_SHA256_RNDS4(W, IDX) do { \
    __m128i msg_ = _mm_add_epi32((W), _mm_load_si128(reinterpret_cast<const __m128i*>(k_sha256 + (IDX)))); \
    state1 = _mm_sha256rnds2_epu32(state1, state0, msg_); \
    msg_ = _mm_shuffle_epi32(msg_, 0x0E); \
    state0 = _mm_sha256rnds2_epu32(state0, state1, msg_); \
} while (0)

#define HDLAB_SHA256_NEXT4(M0, M1, M2, M3) do { \
    __m128i t_ = _mm_sha256msg1_epu32((M0), (M1)); \
    t_ = _mm_add_epi32(t_, _mm_alignr_epi8((M3), (M2), 4)); \
    (M0) = _mm_sha256msg2_epu32(t_, (M3)); \
} while (0)

    for (size_t b = 0; b < blocks; ++b, p += 64) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), shuf_mask);

        HDLAB_SHA256_RNDS4(msg0, 0);
        HDLAB_SHA256_RNDS4(msg1, 4);
        HDLAB_SHA256_RNDS4(msg2, 8);
        HDLAB_SHA256_RNDS4(msg3, 12);

        HDLAB_SHA256_NEXT4(msg0, msg1, msg2, msg3); HDLAB_SHA256_RNDS4(msg0, 16);
        HDLAB_SHA256_NEXT4(msg1, msg2, msg3, msg0); HDLAB_SHA256_RNDS4(msg1, 20);
        HDLAB_SHA256_NEXT4(msg2, msg3, msg0, msg1); HDLAB_SHA256_RNDS4(msg2, 24);
        HDLAB_SHA256_NEXT4(msg3, msg0, msg1, msg2); HDLAB_SHA256_RNDS4(msg3, 28);

        HDLAB_SHA256_NEXT4(msg0, msg1, msg2, msg3); HDLAB_SHA256_RNDS4(msg0, 32);
        HDLAB_SHA256_NEXT4(msg1, msg2, msg3, msg0); HDLAB_SHA256_RNDS4(msg1, 36);
        HDLAB_SHA256_NEXT4(msg2, msg3, msg0, msg1); HDLAB_SHA256_RNDS4(msg2, 40);
        HDLAB_SHA256_NEXT4(msg3, msg0, msg1, msg2); HDLAB_SHA256_RNDS4(msg3, 44);

        HDLAB_SHA256_NEXT4(msg0, msg1, msg2, msg3); HDLAB_SHA256_RNDS4(msg0, 48);
        HDLAB_SHA256_NEXT4(msg1, msg2, msg3, msg0); HDLAB_SHA256_RNDS4(msg1, 52);
        HDLAB_SHA256_NEXT4(msg2, msg3, msg0, msg1); HDLAB_SHA256_RNDS4(msg2, 56);
        HDLAB_SHA256_NEXT4(msg3, msg0, msg1, msg2); HDLAB_SHA256_RNDS4(msg3, 60);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

#undef HDLAB_SHA256_NEXT4
#undef HDLAB_SHA256_RNDS4

    tmp = _mm_shuffle_epi32(state0, 0x1B);
    state1 = _mm_shuffle_epi32(state1, 0xB1);
    const __m128i abcd = _mm_blend_epi16(state1, tmp, 0x0F);
    const __m128i efgh = _mm_alignr_epi8(state1, tmp, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), abcd);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), efgh);
}
#endif

// FIPS 180-4, sections 5 and 6.2. Only partial blocks need a copy.
class Sha256 {
    uint32_t state[8]{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint64_t bytes{};
    uint8_t tail[64];

    void compress_scalar(const uint8_t* p) {
        using std::rotr;
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i, p += 4)
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
        for (unsigned i = 16; i < 64; ++i) {
            const uint32_t x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3))
                 + w[i - 7] + (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25))
                              + ((e & f) ^ (~e & g)) + k_sha256[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void compress_blocks(const uint8_t* p, size_t blocks) {
#if HDLAB_X86_LOADER_SIMD
        if (has_sha_ni()) {
            compress_blocks_shani(state, p, blocks);
            return;
        }
#endif
        for (size_t i = 0; i < blocks; ++i, p += 64) compress_scalar(p);
    }

public:
    void update(const void* data, size_t size) {
        if (!size) return;
        auto* p = static_cast<const uint8_t*>(data);
        const size_t used = bytes % 64;
        bytes += size;
        if (used) {
            const size_t n = std::min(size, 64 - used);
            std::memcpy(tail + used, p, n);
            p += n;
            size -= n;
            if (used + n == 64) compress_blocks(tail, 1);
        }
        const size_t blocks = size / 64;
        if (blocks) {
            compress_blocks(p, blocks);
            p += blocks * 64;
            size -= blocks * 64;
        }
        if (size) std::memcpy(tail, p, size);
    }
    SignDigest finish_bytes() {
        uint8_t padding[128]{0x80};
        const size_t used = bytes % 64, n = (used < 56 ? 64 : 128) - used;
        for (unsigned i = 0; i < 8; ++i) padding[n - 1 - i] = uint8_t((bytes * 8) >> (8 * i));
        update(padding, n);
        SignDigest digest;
        for (unsigned i = 0; i < digest.size(); ++i)
            digest[i] = uint8_t(state[i / 4] >> (24 - 8 * (i % 4)));
        return digest;
    }
    void finish_hex(char out[64]) {
        constexpr char hex[] = "0123456789abcdef";
        const auto digest = finish_bytes();
        for (size_t i = 0; i < digest.size(); ++i) {
            out[2 * i] = hex[digest[i] >> 4];
            out[2 * i + 1] = hex[digest[i] & 15];
        }
    }
    std::string finish() {
        char buf[64];
        finish_hex(buf);
        return std::string(buf, 64);
    }
};

bool parse_hex_digest(Text hex, SignDigest& out) {
    if (hex.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = uint8_t((hi << 4) | lo);
    }
    return true;
}

std::string hash(std::initializer_list<Text> fields) {
    Sha256 h;
    for (auto s : fields) h.update(s.data(), s.size());
    return h.finish();
}
uint64_t product(uint64_t x, uint64_t y) {
    uint64_t result{};
    require(checked_mul(x, y, result), "FITQ size overflow");
    return result;
}

void integrity(const Json& root, Container& file, Text trust) {
    require(root.object.size() == 4 && root.at("format").str() == "FITQ" &&
            root.at("version").raw == "1", "invalid FITQ header");
    const auto& meta = root.at("meta");
    const auto& records = root.at("tensors");
    const auto& hashes = meta.at("tensor_sha256");
    require(meta.at("partial").raw == "null" && !meta.has("sizes") && !meta.has("stats"),
            "partial or legacy FITQ");
    require(records.raw.starts_with('{') && hashes.raw.starts_with('{') &&
            hashes.object.size() == records.object.size(), "invalid tensor index");
    const Text sig = meta.at("signature").str();
    constexpr Text key = "\"signature\":\"";
    const size_t pos = root.raw.find(key);
    require(pos != Text::npos && pos == root.raw.rfind(key) && sig.size() == 64 &&
            meta.at("signature").raw.size() == 66, "ambiguous signature");
    const size_t offset = pos + key.size();
    require(hash({root.raw.substr(0, offset), std::string(64, '0'), root.raw.substr(offset + 64)}) == sig,
            "FITQ signature mismatch");
    file.meta = meta.raw;
    file.weights_sha256 = hash({"{\"tensor_sha256\":", hashes.raw, ",\"tensors\":", records.raw, "}"});
    require(file.weights_sha256 == meta.at("weights_sha256").str() &&
            (trust.empty() || trust == file.weights_sha256), "FITQ weights digest mismatch");
    if (meta.has("names")) {
        const auto& names = meta.at("names");
        if (names.has("layers")) file.layers_prefix = names.at("layers").str();
        if (names.has("experts")) file.experts_module = names.at("experts").str();
    }
}

struct GapSpan {
    uint64_t offset;
    uint32_t size;
};

void check_gap_bytes(const uint8_t* p, uint32_t n) {
    uint8_t acc = 0;
    for (uint32_t i = 0; i < n; ++i) acc |= p[i];
    require(!acc, "nonzero FITQ gap");
}

struct TensorCheck {
    const Tensor* tensor;
    Text expected;
    uint32_t gap_begin;
    uint32_t gap_end;
    uint64_t bytes;

    void verify(Bytes payload, const std::vector<GapSpan>& gaps) const {
        for (uint32_t g = gap_begin; g < gap_end; ++g)
            check_gap_bytes(payload.data() + gaps[g].offset, gaps[g].size);
        Sha256 digest;
        // Both maps use canonical key order. Alignment gaps are never hashed.
        for (const auto& [key, part] : tensor->parts)
            digest.update(part.bytes.data(), part.bytes.size());
        char hex[64];
        digest.finish_hex(hex);
        require(std::string_view(hex, 64) == expected, "FITQ tensor digest mismatch");
    }
};

struct VerifyBatch {
    uint32_t begin;
    uint32_t end;
};

void verify_all(Bytes payload, const std::vector<GapSpan>& gaps, const std::vector<TensorCheck>& checks,
                size_t max_workers) {
    if (checks.empty()) return;
    // Group contiguous sequential file-offset tensors into ~16 MiB batches so
    // workers fault pages sequentially with negligible atomic contention.
    constexpr uint64_t target_batch_bytes = 16u << 20;
    constexpr uint32_t max_batch_tensors = 256;
    std::vector<VerifyBatch> batches;
    batches.reserve(checks.size() / 16 + 1);
    uint32_t start = 0;
    uint64_t acc_bytes = 0;
    for (uint32_t i = 0; i < checks.size(); ++i) {
        if (i > start && (acc_bytes >= target_batch_bytes || (i - start) >= max_batch_tensors)) {
            batches.push_back({start, i});
            start = i;
            acc_bytes = 0;
        }
        acc_bytes += checks[i].bytes;
    }
    batches.push_back({start, static_cast<uint32_t>(checks.size())});

    if (batches.size() == 1) {
        for (uint32_t i = batches[0].begin; i < batches[0].end; ++i)
            checks[i].verify(payload, gaps);
        return;
    }

    const auto hw = std::max<size_t>(1, std::thread::hardware_concurrency());
    const auto limit = std::min(max_workers, hw);
    const auto count = std::min(limit, batches.size());
    std::vector<std::exception_ptr> errors(batches.size());
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto work = [&] {
        for (;;) {
            if (failed.load(std::memory_order_relaxed)) return;
            const auto b = next.fetch_add(1, std::memory_order_relaxed);
            if (b >= batches.size()) return;
            try {
                for (uint32_t i = batches[b].begin; i < batches[b].end; ++i)
                    checks[i].verify(payload, gaps);
            } catch (...) {
                errors[b] = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    };
    {
        // Include the caller in the limit. Join even if thread creation throws.
        std::vector<std::jthread> workers;
        workers.reserve(count - 1);
        for (size_t i = 1; i < count; ++i) workers.emplace_back(work);
        work();
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);
}

void layout(const Json& root, Bytes file, uint64_t start, Container& out, size_t max_workers) {
    uint64_t cursor = 0;
    const Bytes payload = file.subspan(start);
    const auto& records = root.at("tensors").object;
    const auto& hashes = root.at("meta").at("tensor_sha256").object;
    std::vector<GapSpan> gaps;
    gaps.reserve(records.size());
    std::vector<TensorCheck> checks;
    checks.reserve(records.size());
    auto hash_it = hashes.cbegin();
    for (const auto& [name, record] : records) {
        require(hash_it != hashes.cend() && hash_it->first == name, "missing FITQ tensor digest");
        auto it = out.tensors.emplace_hint(out.tensors.end(), name, Tensor{});
        auto& t = it->second;
        const auto& parts = record.at("parts");
        require(parts.raw.starts_with('{'), "invalid parts");
        const uint32_t gap_begin = static_cast<uint32_t>(gaps.size());
        uint64_t tensor_bytes = 0;
        for (const auto& [key, pair] : parts.object) {
            require(pair.items.size() == 2, "invalid part");
            uint64_t offset;
            const auto size = pair.items[1].number<uint64_t>();
            require(align_up(cursor, 64, offset) && offset == pair.items[0].number<uint64_t>() &&
                    fits(offset, size, payload.size()), "invalid FITQ offset or extent");
            if (cursor < offset)
                gaps.push_back({cursor, static_cast<uint32_t>(offset - cursor)});
            const auto bytes = payload.subspan(offset, size);
            t.parts.emplace_hint(t.parts.end(), key, Part{start + offset, bytes, size});
            tensor_bytes += size;
            cursor = offset + size;
        }
        const uint32_t gap_end = static_cast<uint32_t>(gaps.size());
        checks.push_back({&t, hash_it->second.str(), gap_begin, gap_end, tensor_bytes});
        ++hash_it;
    }
    require(cursor == payload.size(), "trailing FITQ bytes");
    verify_all(payload, gaps, checks, max_workers);
}

bool valid_f16_scales(const uint8_t* p, uint32_t n) {
    // Exact match to quant::finite(quant::from_fp16(h)) && quant::from_fp16(h) != 0:
    // valid iff 0x0001 <= (h & 0x7FFF) <= 0x7BFF.
    uint32_t i = 0;
#if HDLAB_X86_LOADER_SIMD
    const __m128i mask_7fff = _mm_set1_epi16(0x7FFF);
    const __m128i zero = _mm_setzero_si128();
    const __m128i max_finite = _mm_set1_epi16(0x7BFF);
    __m128i bad = zero;
    for (; i + 8 <= n; i += 8) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + size_t(i) * 2));
        const __m128i mag = _mm_and_si128(v, mask_7fff);
        bad = _mm_or_si128(bad, _mm_or_si128(_mm_cmpeq_epi16(mag, zero), _mm_cmpgt_epi16(mag, max_finite)));
    }
    if (_mm_movemask_epi8(bad) != 0) return false;
#endif
    for (; i < n; ++i) {
        const uint16_t mag = quant::load16(p + size_t(i) * 2) & 0x7FFFu;
        if (uint16_t(mag - 1u) >= 0x7BFFu) return false;
    }
    return true;
}

void check_sign_pad(const uint8_t* p, uint64_t bytes, uint32_t n) {
    if (n % 32)
        require(!(quant::load32(p + bytes - 4) >> (n % 32)), "nonzero sign pad");
}

struct Unknown {};
struct ExactType {
    uint32_t bytes;
    std::optional<Dtype> dtype;
};
ExactType exact_type(Text name) {
    if (name == "U8") return {1, Dtype::U8};
    if (name == "I8") return {1, Dtype::I8};
    if (name == "F8_E4M3") return {1, Dtype::Fp8E4M3};
    if (name == "F16") return {2, Dtype::F16};
    if (name == "BF16") return {2, Dtype::Bf16};
    if (name == "F32") return {4, Dtype::F32};
    if (name == "U32") return {4, Dtype::U32};
    if (name == "BOOL" || name == "F8_E5M2") return {1, {}};
    if (name == "I16" || name == "U16") return {2, {}};
    if (name == "I32") return {4, {}};
    if (name == "F64" || name == "U64" || name == "I64") return {8, {}};
    throw Unknown{};
}

StorageView storage(Bytes b, uint64_t stride, Dtype dtype) {
    uint32_t alignment = 64;
    while (uintptr_t(b.data()) % alignment) alignment /= 2;
    return {b.data(), b.size(), stride, alignment, dtype};
}
StorageView part_view(const Tensor& t, Text key, uint64_t rows, uint64_t stride, Dtype dtype, bool deferred) {
    const auto it = t.parts.find(key);
    const uint64_t expected = product(rows, stride);
    require(it != t.parts.end() && it->second.byte_size() == expected,
            "wrong FITQ part size or name");
    if (deferred && it->second.bytes.empty())
        return {nullptr, expected, stride, 64, dtype};
    return storage(it->second.bytes, stride, dtype);
}
StorageView signs_view(const Tensor& t, Text key, uint32_t n, bool deferred) {
    const auto s = part_view(t, key, ceil_div(n, 32), 4, Dtype::U32, deferred);
    if (!deferred && (n % 32))
        check_sign_pad(static_cast<const uint8_t*>(s.data), s.bytes, n);
    return s;
}
uint32_t rotation(const Json& j, uint32_t n) {
    const auto b = j.number<uint32_t>();
    require(power_of_two(b) && n % b == 0, "invalid rotation");
    return b;
}
void schema(const Json& j, const Tensor& t, size_t keys, size_t parts) {
    if (j.object.size() != keys || t.parts.size() != parts) throw Unknown{};
}

bool valid_row_scales(const uint8_t* p,uint32_t n,Dtype dtype) {
    if (dtype != Dtype::F32) return valid_f16_scales(p,n);
    for (uint32_t i=0;i<n;++i) {
        const float x=quant::as_float(quant::load32(p+4*i));
        if (!quant::finite(x) || x==0.f) return false;
    }
    return true;
}

void bind(const Json& j, Tensor& t, bool deferred = false) {
    const auto& kind = j.at("kind").str();
    require(kind != "plain6" && kind != "int6row", "retired FITQ kind");
    t.layer = j.at("layer").number<int32_t>();
    t.role = j.at("role").str();
    const auto& shape = j.at("shape");
    require(shape.raw.starts_with('['), "invalid shape");
    t.shape.reserve(shape.items.size());
    uint64_t count = 1;
    for (const auto& d : shape.items) {
        t.shape.push_back(d.number<uint64_t>());
        count = product(count, t.shape.back());
    }
    WeightView w;
    if (kind == "exact") {
        t.format = F::Exact;
        t.dtype = j.at("dtype").str();
        const auto type = exact_type(t.dtype);
        w.data = part_view(t, "data", count, type.bytes, type.dtype.value_or(Dtype::U8), deferred);
        schema(j, t, 6, 1);
        if (type.dtype && t.shape.size() == 2 && t.shape[0] <= UINT32_MAX && t.shape[1] <= UINT32_MAX) {
            w.rows = t.shape[0];
            w.columns = t.shape[1];
            w.data.stride_bytes = uint64_t(w.columns) * type.bytes;
            w.format = t.format;
            t.weight = w;
        }
        return;
    }
    if (kind == "signs") {
        t.format = F::Signs;
        const auto n = j.at("n").number<uint32_t>();
        require(n && t.shape.size() == 1 && t.shape.front() == n, "invalid signs shape");
        t.block = rotation(j.at("block"), n);
        signs_view(t, "bits", n, deferred);
        schema(j, t, 7, 1);
        return;
    }
    const bool matrix = kind == "packed" || kind == "plain8";
    const bool packed = kind == "packed" || kind == "packedrow";
    if (!matrix && !packed && kind != "int8row") throw Unknown{};
    require(t.shape.size() == 2 && count && t.shape[0] <= UINT32_MAX && t.shape[1] <= UINT32_MAX,
            "invalid matrix dimensions");
    const uint32_t n = w.rows = t.shape[0], k = w.columns = t.shape[1];
    if (matrix) {
        require(n % 16 == 0 && k % 16 == 0, "invalid tile dimensions");
        t.input_rotation = w.input_rotation = rotation(j.at("rot_in"), k);
        t.output_rotation = w.output_rotation = rotation(j.at("rot_out"), n);
        const auto& ref = j.at("sign_in");
        require((ref.raw == "null") == (w.input_rotation == 1), "invalid sign reference");
        if (w.input_rotation > 1) t.sign_in = ref.str();
        if (w.output_rotation > 1) w.output_signs = signs_view(t, "out_signs", n, deferred);
    } else if (packed) require(k % 32 == 0, "invalid packedrow width");
    // Unrotated row consumers can stage signed codes and full precision
    // scales directly. The tiled repacker still requires canonical U8/F16.
    const bool plain = kind=="plain8" && w.input_rotation==1 && w.output_rotation==1;
    const bool wide = plain && t.parts.contains("s_row") && t.parts.at("s_row").byte_size()==4ull*n;
    w.scales = part_view(t, matrix ? "s_row" : "scale", n, wide ? 4 : 2,
                         wide ? Dtype::F32 : Dtype::F16, deferred);
    if (!deferred)
        require(valid_row_scales(static_cast<const uint8_t*>(w.scales.data), n,w.scales.dtype), "invalid row scale");
    if (packed) {
        t.format = matrix ? F::FitqPacked : F::PackedRow;
        t.code = parse_code(j.at("code").str());
        if (t.code == Code::invalid) throw Unknown{};
        const auto g = geometry(t.code);
        w.code = uint32_t(t.code);
        j.at("effort").str();
        const double u = j.at("unit").number<double>();
        require(u > 0 && u <= std::numeric_limits<float>::max() && double(float(u)) == u,
                "invalid FITQ unit");
        t.unit = float(u);
        require(j.at("centre").number<double>() == g.centre && j.at("L").number<uint32_t>() == g.L &&
                j.at("kS").number<uint32_t>() == g.kS && j.at("V").number<uint32_t>() == g.V,
                "wrong trellis geometry");
        w.blocks = matrix ? k / 16 : ceil_div(k, 256);
        const auto stride = matrix ? product(w.blocks, g.words * 4) : row_words(t.code, k) * 4;
        w.data = part_view(t, "streams", matrix ? n / 16 : n, stride, Dtype::U32, deferred);
        if (!deferred && !matrix && k % 256)
            for (uint32_t r = 0; r < n; ++r)
                require(valid_tail(t.code, static_cast<const uint8_t*>(w.data.data) + r * stride, k),
                        "nonzero packedrow pad");
        if (quant::bits(t.unit) != g.unit_bits) {
            if (!deferred) {
                t.custom_scales.resize(4 + w.scales.bytes);
                auto* p = t.custom_scales.data();
                quant::store16(p, uint16_t(quant::bits(t.unit)));
                quant::store16(p + 2, uint16_t(quant::bits(t.unit) >> 16));
                std::copy_n(static_cast<const uint8_t*>(w.scales.data), w.scales.bytes, p + 4);
                w.scales = storage(t.custom_scales, 2, Dtype::U8);
            } else {
                w.scales = {nullptr, 4 + w.scales.bytes, 2, 64, Dtype::U8};
            }
        }
    } else {
        t.format = matrix ? F::Plain8 : F::Int8Row;
        if (plain && t.parts.contains("i8"))
            w.data = part_view(t, "i8", n, k, Dtype::I8, deferred);
        else w.data = part_view(t, "u8", n, k, Dtype::U8, deferred);
    }
    schema(j, t, 5 + 3 * matrix + 7 * packed, 2 + (w.output_rotation > 1));
    w.format = t.format;
    t.weight = w;
}

void parse_into(Container& out, Bytes bytes, ReadOptions options, size_t max_workers = 96) {
    using detail::require;
    require(bytes.size() >= 16 && std::string_view(reinterpret_cast<const char*>(bytes.data()), 4) == "FITQ"
            && quant::load32(bytes.data() + 4) == 1, "invalid FITQ prefix");
    const uint64_t h = quant::load32(bytes.data() + 8) | (uint64_t(quant::load32(bytes.data() + 12)) << 32);
    require(h <= bytes.size() - 16 && (16 + h) % 64 == 0, "invalid FITQ header size");
    const auto root = detail::Parser({reinterpret_cast<const char*>(bytes.data() + 16), h}).header();
    integrity(root, out, options.trusted_weights_sha256);
    layout(root, bytes, 16 + h, out, max_workers);
    auto tit = out.tensors.begin();
    for (const auto& [name, j] : root.at("tensors").object) {
        try {
            require(tit != out.tensors.end() && tit->first == name, "FITQ tensor order mismatch");
            bind(j, tit->second, false);
            ++tit;
        } catch (const Unknown&) {
            require(std::find(options.optional.begin(), options.optional.end(), name) != options.optional.end(),
                    "unknown required FITQ record");
            tit = out.tensors.erase(tit);
        }
    }
    for (auto& [name, t] : out.tensors) {
        if (t.input_rotation == 1) continue;
        auto it = out.tensors.find(t.sign_in);
        require(it != out.tensors.end() && it->second.format == QuantFormatId::Signs &&
                it->second.shape.front() == t.shape[1] && it->second.block == t.input_rotation,
                "incompatible input signs");
        t.weight->input_signs = signs_view(it->second, "bits", t.weight->columns, false);
    }
}

// The last owner releases the private view after staging. Keep the verified
// inode open and exclude every page shared with a PLE shard, even if pageable.
struct FileMapping {
    int fd{-1};
    void* addr{MAP_FAILED};
    size_t size{};
    std::vector<std::pair<size_t, size_t>> keep;
    bool verified{};

    ~FileMapping() {
        if (addr != MAP_FAILED) {
            munmap(addr, size);
            if (verified) {
                size_t cursor = 0;
                for (auto [begin, end] : keep) {
                    if (cursor < begin)
                        (void)posix_fadvise(fd, cursor, begin - cursor, POSIX_FADV_DONTNEED);
                    cursor = std::max(cursor, end);
                }
                if (cursor < size)
                    (void)posix_fadvise(fd, cursor, size - cursor, POSIX_FADV_DONTNEED);
            }
        }
        if (fd >= 0) close(fd);
    }
};

void pread_all(int fd, void* dst, size_t len, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (len) {
        const ssize_t got = ::pread(fd, p, len, static_cast<off_t>(off));
        if (got < 0) {
            if (errno == EINTR) continue;
            require(false, "FITQ read failed");
        }
        require(got > 0, "truncated FITQ read");
        p += static_cast<size_t>(got);
        off += static_cast<uint64_t>(got);
        len -= static_cast<size_t>(got);
    }
}

class IoSemaphore {
    std::mutex mu_;
    std::condition_variable cv_;
    size_t avail_;
public:
    explicit IoSemaphore(size_t count) : avail_(std::max<size_t>(1, count)) {}
    void acquire() {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return avail_ > 0; });
        --avail_;
    }
    void release() {
        {
            std::lock_guard lock(mu_);
            ++avail_;
        }
        cv_.notify_one();
    }
};

struct IoPermit {
    IoSemaphore* sem{};
    explicit IoPermit(IoSemaphore* s) : sem(s) {
        if (sem) sem->acquire();
    }
    ~IoPermit() {
        if (sem) sem->release();
    }
};

const uint8_t* pread_span(int buffered_fd, int direct_fd, uint64_t file_size,
                          bool use_direct, IoSemaphore* sem,
                          Container::StreamScratch& scratch,
                          uint64_t req_off, uint64_t req_len) {
    timetable::Span trace_span("cb_odirect_read","kind=span");
    if (!req_len) return &kEmptySpanByte;
    require(fits(req_off, req_len, file_size), "FITQ read out of range");
    constexpr uint64_t kAlign = 4096;
    const uint64_t req_end = req_off + req_len;
    if (use_direct && direct_fd >= 0) {
        const uint64_t aligned_lo = req_off & ~(kAlign - 1);
        const uint64_t aligned_hi = (req_end + kAlign - 1) & ~(kAlign - 1);
        const uint64_t direct_end = std::min(aligned_hi, file_size & ~(kAlign - 1));
        uint8_t* buf = scratch.ensure_io(aligned_hi - aligned_lo);
        bool ok = true;
        if (direct_end > aligned_lo) {
            IoPermit permit(sem);
            uint8_t* p = buf;
            uint64_t cur = aligned_lo;
            size_t rem = static_cast<size_t>(direct_end - aligned_lo);
            while (rem) {
                const ssize_t got = ::pread(direct_fd, p, rem, static_cast<off_t>(cur));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EINVAL) { ok = false; break; }
                    require(false, "FITQ direct read failed");
                }
                require(got > 0, "truncated FITQ direct read");
                p += static_cast<size_t>(got);
                cur += static_cast<uint64_t>(got);
                rem -= static_cast<size_t>(got);
            }
        }
        if (ok) {
            const uint64_t tail_start = std::max(aligned_lo, direct_end);
            if (req_end > tail_start) {
                pread_all(buffered_fd, buf + (tail_start - aligned_lo),
                          static_cast<size_t>(req_end - tail_start), tail_start);
            }
            return buf + (req_off - aligned_lo);
        }
    }
    uint8_t* buf = scratch.ensure_io(req_len);
    pread_all(buffered_fd, buf, static_cast<size_t>(req_len), req_off);
    return buf;
}

void swizzle_chunk(const WeightView& w, const Sm80Chunk128x64& l, uint32_t n, uint32_t k,
                   uint8_t* chunk) {
    const auto* src = static_cast<const uint8_t*>(w.data.data);
    const uint32_t words = tile_words(l.code);
    const uint32_t packets = words / 4;
    const uint32_t col_tiles = w.columns / 16;
    const size_t stride = w.data.stride_bytes;
    const size_t tile_bytes = size_t(words) * 4;
    const uint32_t lanes = l.lanes(n);
    const uint32_t row_tiles = lanes / 4;
    const uint32_t valid_tc = (4 * k < col_tiles) ? std::min<uint32_t>(4, col_tiles - 4 * k) : 0;
    if (valid_tc == 4 && l.code != Code::plain8) {
        const uint8_t* rbase[8];
        for (uint32_t tr = 0; tr < row_tiles; ++tr)
            rbase[tr] = src + size_t(8 * n + tr) * stride + size_t(4 * k) * tile_bytes;
        auto* dst = chunk;
        for (uint32_t p = 0; p < packets; ++p) {
            const size_t poff = size_t(p) * 16;
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                const uint8_t* sp = rbase[tr] + poff;
                std::memcpy(dst + 0,  sp,                  16);
                std::memcpy(dst + 16, sp + tile_bytes,     16);
                std::memcpy(dst + 32, sp + 2 * tile_bytes, 16);
                std::memcpy(dst + 48, sp + 3 * tile_bytes, 16);
                dst += 64;
            }
        }
    } else if (valid_tc == 4) {
        const size_t col_off = size_t(64) * k;
        auto* dst = chunk;
        for (uint32_t p = 0; p < packets; ++p) {
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                std::memcpy(dst, src + size_t(128 * n + 16 * tr + p) * stride + col_off, 64);
                dst += 64;
            }
        }
    } else {
        auto* dst = chunk;
        for (uint32_t p = 0; p < packets; ++p) {
            for (uint32_t tr = 0; tr < row_tiles; ++tr) {
                for (uint32_t tc = 0; tc < 4; ++tc) {
                    if (tc >= valid_tc) std::memset(dst, 0, 16);
                    else if (l.code == Code::plain8)
                        std::memcpy(dst, src + size_t(128 * n + 16 * tr + p) * stride +
                                         size_t(64 * k + 16 * tc), 16);
                    else
                        std::memcpy(dst, src + size_t(8 * n + tr) * stride +
                                         size_t(4 * k + tc) * tile_bytes + size_t(p) * 16, 16);
                    dst += 16;
                }
            }
        }
    }
}

void repack_sm80_from_view(const Sm80Weight& plan, const WeightView& w, Bytes s_row_bytes,
                           std::span<uint8_t> strip, size_t flush_cap, const StripWriter& write) {
    timetable::Span trace_span("cb_sm80_repack","kind=host");
    const auto l = plan.layout;
    const uint32_t words = tile_words(l.code);
    const size_t tile_bytes = size_t(words) * 4;
    const size_t cap = std::min(strip.size(), flush_cap);
    uint64_t offset = 0;
    size_t used = 0;
    auto flush = [&] {
        if (!used) return;
        require(write(offset, strip.first(used)), "FITQ strip copy failed");
        offset += used;
        used = 0;
    };
    for (uint32_t n = 0; n < l.n_tiles(); ++n) {
        const uint32_t lanes = l.lanes(n);
        const size_t bytes = size_t(lanes) * tile_bytes;
        for (uint32_t k = 0; k < l.k_tiles(); ++k) {
            if (used + bytes > cap) flush();
            auto* chunk = strip.data() + used;
            swizzle_chunk(w, l, n, k, chunk);
            require(offset + used == l.offset(n, k) && detail::verify_chunk(w, l, n, k, chunk),
                    "FITQ inverse swizzle mismatch");
            used += bytes;
        }
    }
    auto append = [&](Bytes b) {
        while (!b.empty()) {
            if (used >= cap) flush();
            const size_t count = std::min(cap - used, b.size());
            std::memcpy(strip.data() + used, b.data(), count);
            b = b.subspan(count);
            used += count;
        }
    };
    append(s_row_bytes);
    for (const auto& signs : {w.input_signs, w.output_signs})
        if (signs.data) append({static_cast<const uint8_t*>(signs.data), signs.bytes});
    if (plan.has_row_sum) {
        uint8_t buf[64];
        for (uint32_t tr = 0; tr < w.rows / 16; ++tr) {
            int32_t sums[16];
            detail::weight_row_sums_16(w, tr, sums);
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t s = static_cast<uint32_t>(sums[i]);
                quant::store16(buf + 4 * i, uint16_t(s));
                quant::store16(buf + 4 * i + 2, uint16_t(s >> 16));
            }
            append(buf);
        }
    }
    flush();
    require(offset == plan.bytes(), "FITQ staged size mismatch");
}

struct StreamPartInfo {
    std::string key;
    uint64_t file_offset{};
    uint64_t size{};
};

struct StreamEntry {
    std::string name;
    const Tensor* tensor{}; // null if optional skipped record erased from Container::tensors
    SignDigest expected_digest{};
    bool expected_hex_valid{};
    uint32_t gap_begin{};
    uint32_t gap_end{};
    uint64_t first_off{};
    uint64_t end_off{};
    uint64_t payload_bytes{};
    std::vector<StreamPartInfo> parts;
};

struct StreamBatchJob {
    uint32_t begin{}; // index into session.items
    uint32_t end{};
    bool large_single{};
    bool warm{};
    uint64_t io_lo{};
    uint64_t io_hi{};
};

struct StreamItem {
    uint32_t entry_idx{};
    Container::StreamPlan plan{};
};

} // namespace

gpu_loader::GpuVerifyErr gpu_loader::detail::verify_gaps_and_sha256_one(
        const GpuTensorDesc& d, std::span<const uint8_t> slab, uint64_t slot_off) {
    if (!d.expected_hex_valid || d.num_parts > 3 || d.num_gaps > 3)
        return GPU_ERR_DIGEST_MISMATCH;
    for (unsigned i = 0; i < d.num_gaps; ++i) {
        const uint64_t off = d.gap_off[i] - slot_off;
        if (!fits(off, d.gap_len[i], slab.size())) return GPU_ERR_NONZERO_GAP;
        for (auto byte : slab.subspan(off, d.gap_len[i]))
            if (byte) return GPU_ERR_NONZERO_GAP;
    }
    Sha256 sha;
    for (unsigned i = 0; i < d.num_parts; ++i) {
        const uint64_t off = d.part_off[i] - slot_off;
        if (!fits(off, d.part_len[i], slab.size())) return GPU_ERR_DIGEST_MISMATCH;
        sha.update(slab.data() + off, d.part_len[i]);
    }
    const auto digest = sha.finish_bytes();
    for (unsigned i = 0; i < digest.size(); ++i)
        if (digest[i] != uint8_t(d.expected[i / 4] >> (24 - 8 * (i % 4))))
            return GPU_ERR_DIGEST_MISMATCH;
    return GPU_ERR_OK;
}

struct Container::StreamState {
    int fd{-1};
    int direct_fd{-1};
    uint64_t file_size{};
    uint64_t payload_start{};
    std::vector<uint8_t> header_buf;
    std::deque<std::vector<uint8_t>> eager_buffers;
    std::vector<GapSpan> gaps;
    std::vector<StreamEntry> entries;
    std::map<std::string_view, uint32_t> name_to_entry;
    std::unique_ptr<std::atomic<uint8_t>[]> verified_flags;
    std::atomic<uint32_t> verified_count{0};
    std::array<uint8_t, 256> warm_samples{};
    bool warm_probed{};

    ~StreamState() {
        if (direct_fd >= 0) ::close(direct_fd);
        if (fd >= 0) ::close(fd);
    }

    void mark_verified(uint32_t idx) {
        if (verified_flags[idx].exchange(1, std::memory_order_acq_rel) == 0)
            verified_count.fetch_add(1, std::memory_order_acq_rel);
    }

    bool region_warm(uint64_t off, uint64_t bytes) const {
        if (!warm_probed || !file_size || !bytes) return false;
        const size_t lo = std::min<size_t>(255, static_cast<size_t>((off * 256ULL) / file_size));
        const uint64_t end = std::min(file_size, off + bytes);
        const size_t hi = std::min<size_t>(256, static_cast<size_t>(((end * 256ULL) + file_size - 1) / file_size));
        const size_t stop = std::max(lo + 1, hi);
        size_t res = 0, tot = 0;
        for (size_t i = lo; i < stop; ++i) {
            res += warm_samples[i];
            ++tot;
        }
        return res * 2 >= tot;
    }
};

struct Container::StreamSession {
    std::vector<StreamItem> items;
    std::vector<StreamBatchJob> batches;
    std::atomic<size_t> next_batch{0};
    IoSemaphore io_sem;

    explicit StreamSession(size_t max_direct_io) : io_sem(max_direct_io) {}
};

Container::StreamScratch::~StreamScratch() {
    std::free(io_buf);
}

uint8_t* Container::StreamScratch::ensure_io(size_t bytes) {
    if (bytes <= io_cap && io_buf) return static_cast<uint8_t*>(io_buf);
    constexpr size_t kAlign = 4096;
    const size_t alloc_bytes = (std::max<size_t>(bytes, kAlign) + kAlign - 1) & ~(kAlign - 1);
    void* p = nullptr;
    require(::posix_memalign(&p, kAlign, alloc_bytes) == 0 && p != nullptr,
            "FITQ aligned staging allocation failed");
    std::free(io_buf);
    io_buf = p;
    io_cap = alloc_bytes;
    return static_cast<uint8_t*>(io_buf);
}

namespace {
bool valid_deferred_storage(StorageView s, uint64_t rows, uint64_t width) {
    uint64_t end;
    if (!rows || !width || !s.bytes || s.stride_bytes < width) return false;
    if (s.alignment && !power_of_two(s.alignment)) return false;
    if (s.data) {
        if (s.bytes - 1 > UINTPTR_MAX - uintptr_t(s.data)) return false;
        if (s.alignment && (uintptr_t(s.data) % s.alignment) != 0) return false;
    }
    return checked_mul(rows - 1, s.stride_bytes, end) && fits(end, width, s.bytes);
}
bool valid_deferred_rotation(StorageView signs, uint32_t block, uint32_t n) {
    if (block == 1) return !signs.data && !signs.bytes;
    return power_of_two(block) && !(n % block) && signs.dtype == Dtype::U32 &&
           valid_deferred_storage(signs, ceil_div(n, 32), 4) && signs.stride_bytes == 4;
}
} // namespace

bool valid_streamed_view(const WeightView& w) {
    if (!quant::valid_rank(w)) return false;
    const bool packed = w.format == F::FitqPacked || w.format == F::PackedRow;
    const bool matrix = w.format == F::FitqPacked || w.format == F::Plain8;
    if (!packed && w.format != F::Plain8 && w.format != F::Int8Row) return false;
    if (matrix && (w.rows % 16 || w.columns % 16)) return false;
    if (!matrix && (w.input_rotation != 1 || w.output_rotation != 1)) return false;
    if (!valid_deferred_rotation(w.input_signs, w.input_rotation, w.columns) ||
        !valid_deferred_rotation(w.output_signs, w.output_rotation, w.rows)) return false;
    uint64_t width = w.columns, rows = w.rows;
    if (packed) {
        const auto code = Code(w.code);
        if (code >= Code::invalid || w.data.dtype != Dtype::U32) return false;
        if (matrix) {
            width = uint64_t(w.columns / 16) * geometry(code).words * 4;
            rows /= 16;
        } else {
            if (w.columns % 32) return false;
            width = row_words(code, w.columns) * 4;
        }
        if (w.blocks && w.blocks != (matrix ? w.columns / 16 : ceil_div(w.columns, 256))) return false;
    } else if (w.data.dtype != Dtype::U8) return false;
    const uint64_t prefix = packed && w.scales.dtype == Dtype::U8 ? 4 : 0;
    return (prefix || w.scales.dtype == Dtype::F16) &&
           w.scales.bytes >= prefix && valid_deferred_storage(w.data, rows, width) &&
           valid_deferred_storage(w.scales, w.rows, 2) &&
           w.scales.bytes - prefix >= (w.rows - 1) * w.scales.stride_bytes + 2;
}

bool valid_finite_exact(Bytes data, Dtype dtype) {
    const uint8_t* p = data.data();
    const size_t n = data.size();
    if (dtype == Dtype::F32) {
        if (n % 4) return false;
        size_t i = 0;
#if HDLAB_X86_LOADER_SIMD
        const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
        __m128i bad = _mm_setzero_si128();
        for (; i + 16 <= n; i += 16) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
            bad = _mm_or_si128(bad, _mm_cmpeq_epi32(_mm_and_si128(v, exp_mask), exp_mask));
        }
        if (_mm_movemask_epi8(bad) != 0) return false;
#endif
        for (; i < n; i += 4)
            if ((quant::load32(p + i) & 0x7F800000u) == 0x7F800000u) return false;
        return true;
    }
    if (dtype == Dtype::Bf16 || dtype == Dtype::F16) {
        if (n % 2) return false;
        const uint16_t mask16 = dtype == Dtype::Bf16 ? 0x7F80u : 0x7C00u;
        size_t i = 0;
#if HDLAB_X86_LOADER_SIMD
        const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(mask16));
        __m128i bad = _mm_setzero_si128();
        for (; i + 16 <= n; i += 16) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
            bad = _mm_or_si128(bad, _mm_cmpeq_epi16(_mm_and_si128(v, exp_mask), exp_mask));
        }
        if (_mm_movemask_epi8(bad) != 0) return false;
#endif
        for (; i < n; i += 2)
            if ((quant::load16(p + i) & mask16) == mask16) return false;
        return true;
    }
    return false;
}

Container::Container() = default;
Container::~Container() = default;
Container::Container(Container&&) noexcept = default;
Container& Container::operator=(Container&&) noexcept = default;

namespace {
void validate_tensor_payload_constraints(const Tensor& t,
                                         const std::function<Bytes(Text)>& get_part) {
    if (t.format == F::Signs) {
        const auto bits = get_part("bits");
        check_sign_pad(bits.data(), bits.size(), static_cast<uint32_t>(t.shape.front()));
        return;
    }
    if (!t.weight) return;
    const auto& w = *t.weight;
    const bool matrix = t.format == F::FitqPacked || t.format == F::Plain8;
    const bool quant_row = t.format == F::PackedRow || t.format == F::Int8Row;
    if (matrix || quant_row) {
        const auto sc = get_part(matrix ? "s_row" : "scale");
        require(valid_row_scales(sc.data(),w.rows,w.scales.dtype), "invalid row scale");
    }
    if (matrix && w.output_rotation > 1) {
        const auto os = get_part("out_signs");
        check_sign_pad(os.data(), os.size(), w.rows);
    }
    if (t.format == F::PackedRow && (w.columns % 256)) {
        const auto st = get_part("streams");
        const size_t stride = w.data.stride_bytes;
        for (uint32_t r = 0; r < w.rows; ++r)
            require(valid_tail(t.code, st.data() + size_t(r) * stride, w.columns),
                    "nonzero packedrow pad");
    }
}

Dtype exact_dtype_of(const Tensor& t) {
    if (t.dtype == "F32") return Dtype::F32;
    if (t.dtype == "F16") return Dtype::F16;
    if (t.dtype == "BF16") return Dtype::Bf16;
    require(false, "unsupported exact format");
    return Dtype::F32;
}
} // namespace

Container Container::parse(Bytes bytes, ReadOptions options) {
    Container out;
    parse_into(out, bytes, options);
    out.verified = true;
    out.header_valid_ = true;
    return out;
}

Sm80Weight Container::sm80_plan(Text name, RepackOptions options) const {
    require((verified || header_valid_) && options.init_peak_bytes >= min_strip_bytes &&
            options.init_peak_bytes <= max_strip_bytes && !(options.init_peak_bytes % 16) &&
            options.min_rows && (options.mode == Mode::Strict || options.mode == Mode::Fast),
            "invalid FITQ staging plan");
    const auto it = tensors.find(name);
    require(it != tensors.end() && it->second.weight &&
            (it->second.format == F::FitqPacked || it->second.format == F::Plain8),
            "expected FITQ matrix");
    const auto& t = it->second;
    const auto& w = *t.weight;
    const Code code = t.format == F::Plain8 ? Code::plain8 : t.code;
    Sm80Weight result;
    result.layout = {w.rows, w.columns, code};
    result.rot_in = w.input_rotation;
    result.rot_out = w.output_rotation;
    require((stream_ ? valid_streamed_view(w) : valid_view(w)) &&
            valid_sm80(result.layout, result.rot_in, result.rot_out),
            "unsupported FITQ SM80 geometry");
    const float factor = (127.f * std::sqrt(float(result.rot_in))) * std::sqrt(float(result.rot_out));
    result.g = (code == Code::plain8 ? 1.f : t.unit) / factor;
    result.has_row_sum = use_u4v(code, options.mode, options.min_rows);
    if (w.input_signs.data) {
        Sha256 sha;
        sha.update(w.input_signs.data, w.input_signs.bytes);
        result.sign_in_digest = sha.finish_bytes();
    }
    return result;
}

Sm80Weight Container::repack_sm80(Text name, std::span<uint8_t> strip,
                                 const StripWriter& write, RepackOptions options) const {
    require(verified && !stream_, "FITQ container requires streaming API");
    const auto plan = sm80_plan(name, options);
    require(write && strip.size() >= options.init_peak_bytes &&
            !(uintptr_t(strip.data()) % 16), "invalid FITQ staging strip");
    strip = strip.first(options.init_peak_bytes);
    const auto& t = tensors.find(name)->second;
    const auto& w = *t.weight;
    repack_sm80_from_view(plan, w, t.parts.at("s_row").bytes, strip, strip.size(), write);
    return plan;
}

uint64_t Container::streamed_file_size() const noexcept {
    return stream_ ? stream_->file_size : 0;
}

bool Container::region_warm(uint64_t offset, uint64_t bytes) const {
    return stream_ ? stream_->region_warm(offset, bytes) : true;
}

std::vector<Container::RawTensorMeta> Container::unverified_raw_entries() const {
    require(stream_ != nullptr, "FITQ container is not streamed");
    std::vector<RawTensorMeta> out;
    out.reserve(stream_->entries.size());
    for (uint32_t i = 0; i < stream_->entries.size(); ++i) {
        if (stream_->verified_flags[i].load(std::memory_order_acquire)) continue;
        const auto& e = stream_->entries[i];
        RawTensorMeta m{};
        m.entry_idx = i;
        m.name = e.name;
        m.tensor = e.tensor;
        m.expected_digest = e.expected_digest;
        m.expected_hex_valid = e.expected_hex_valid;
        m.first_off = e.first_off;
        m.end_off = e.end_off;
        const size_t np = e.parts.size();
        const size_t ng = e.gap_end - e.gap_begin;
        const bool is_packedrow = e.tensor && e.tensor->format == F::PackedRow;
        const bool row_only = e.tensor && e.tensor->format==F::Plain8 &&
            (e.tensor->weight->data.dtype==Dtype::I8 || e.tensor->weight->scales.dtype==Dtype::F32);
        m.gpu_eligible = (np <= 3 && ng <= 3 && !is_packedrow && !row_only);
        if (m.gpu_eligible) {
            m.num_parts = static_cast<uint8_t>(np);
            m.num_gaps = static_cast<uint8_t>(ng);
            for (size_t pi = 0; pi < np; ++pi) {
                m.part_file_off[pi] = e.parts[pi].file_offset;
                m.part_size[pi] = e.parts[pi].size;
                const auto& k = e.parts[pi].key;
                if (k == "streams" || k == "u8" || k == "data") m.data_part_idx = static_cast<uint8_t>(pi);
                else if (k == "s_row" || k == "scale") m.scale_part_idx = static_cast<uint8_t>(pi);
                else if (k == "out_signs") m.out_sign_part_idx = static_cast<uint8_t>(pi);
            }
            for (size_t gi = 0; gi < ng; ++gi) {
                const auto& gs = stream_->gaps[e.gap_begin + gi];
                m.gap_file_off[gi] = gs.offset;
                m.gap_size[gi] = gs.size;
            }
        }
        out.push_back(m);
    }
    return out;
}

size_t Container::pread_raw_into(void* dst_aligned, size_t dst_cap, uint64_t req_off,
                                 uint64_t req_len, bool warm) const {
    timetable::Span trace_span("cb_odirect_read","kind=raw");
    require(stream_ != nullptr, "FITQ container is not streamed");
    if (!req_len) return 0;
    require(fits(req_off, req_len, stream_->file_size), "FITQ read out of range");
    constexpr uint64_t kAlign = 4096;
    const uint64_t req_end = req_off + req_len;
    auto* buf = static_cast<uint8_t*>(dst_aligned);
    if (!warm && stream_->direct_fd >= 0 && ((uintptr_t(buf) & (kAlign - 1)) == 0)) {
        const uint64_t aligned_lo = req_off & ~(kAlign - 1);
        const uint64_t aligned_hi = (req_end + kAlign - 1) & ~(kAlign - 1);
        const uint64_t direct_end = std::min(aligned_hi, stream_->file_size & ~(kAlign - 1));
        if (aligned_hi - aligned_lo <= dst_cap) {
            bool ok = true;
            if (direct_end > aligned_lo) {
                uint8_t* p = buf;
                uint64_t cur = aligned_lo;
                size_t rem = static_cast<size_t>(direct_end - aligned_lo);
                while (rem) {
                    const ssize_t got = ::pread(stream_->direct_fd, p, rem, static_cast<off_t>(cur));
                    if (got < 0) {
                        if (errno == EINTR) continue;
                        if (errno == EINVAL) { ok = false; break; }
                        require(false, "FITQ direct read failed");
                    }
                    require(got > 0, "truncated FITQ direct read");
                    p += static_cast<size_t>(got);
                    cur += static_cast<uint64_t>(got);
                    rem -= static_cast<size_t>(got);
                }
            }
            if (ok) {
                const uint64_t tail_start = std::max(aligned_lo, direct_end);
                if (req_end > tail_start) {
                    pread_all(stream_->fd, buf + (tail_start - aligned_lo),
                              static_cast<size_t>(req_end - tail_start), tail_start);
                }
                return static_cast<size_t>(req_off - aligned_lo);
            }
        }
    }
    require(req_len <= dst_cap, "FITQ staging buffer too small");
    pread_all(stream_->fd, buf, static_cast<size_t>(req_len), req_off);
    return 0;
}

void Container::mark_streamed_entry_verified(uint32_t entry_idx) const {
    require(stream_ != nullptr && entry_idx < stream_->entries.size(), "invalid FITQ entry index");
    stream_->mark_verified(entry_idx);
}

void Container::verify_streamed_tensor(std::string_view name,
                                       std::span<const std::pair<std::string_view, Bytes>> mapped_parts) const {
    require(stream_ != nullptr, "FITQ container is not streamed");
    const auto it = stream_->name_to_entry.find(name);
    require(it != stream_->name_to_entry.end(), "unknown FITQ streamed tensor");
    const uint32_t idx = it->second;
    const auto& e = stream_->entries[idx];
    // 1. Verify all preceding alignment gaps == 0 (tiny <=63B reads from buffered fd).
    uint8_t gap_buf[64];
    for (uint32_t g = e.gap_begin; g < e.gap_end; ++g) {
        const auto& gs = stream_->gaps[g];
        require(gs.size <= sizeof(gap_buf), "invalid FITQ gap");
        pread_all(stream_->fd, gap_buf, gs.size, gs.offset);
        check_gap_bytes(gap_buf, gs.size);
    }
    // 2. Match mapped_parts to canonical key order and compute exact FIPS 180-4 SHA-256.
    require(mapped_parts.size() == e.parts.size(), "FITQ mapped parts count mismatch");
    Sha256 sha;
    for (size_t i = 0; i < e.parts.size(); ++i) {
        const auto& ep = e.parts[i];
        Bytes found{};
        bool matched = false;
        for (const auto& [k, b] : mapped_parts) {
            if (k == ep.key) { found = b; matched = true; break; }
        }
        require(matched && found.size() == ep.size, "FITQ mapped part mismatch");
        sha.update(found.data(), found.size());
    }
    const auto got = sha.finish_bytes();
    require(e.expected_hex_valid && got == e.expected_digest, "FITQ tensor digest mismatch");
    // 3. Verify format payload constraints (F16 scales, sign pads, packedrow tails).
    if (e.tensor) {
        validate_tensor_payload_constraints(*e.tensor, [&](Text key) -> Bytes {
            for (const auto& [k, b] : mapped_parts)
                if (k == key) return b;
            require(false, "missing mapped FITQ part");
            return {};
        });
    }
    stream_->mark_verified(idx);
}

std::shared_ptr<Container::StreamSession>
Container::prepare_stream(const StreamPlanner& planner, size_t max_direct_io) const {
    require(stream_ != nullptr, "FITQ container is not streamed");
    auto session = std::make_shared<StreamSession>(max_direct_io);
    const auto& entries = stream_->entries;
    session->items.reserve(entries.size());

    for (uint32_t i = 0; i < entries.size(); ++i) {
        if (stream_->verified_flags[i].load(std::memory_order_acquire)) continue;
        const auto& e = entries[i];
        StreamPlan sp{};
        if (e.tensor && planner) {
            sp = planner(e.name, *e.tensor);
        } else {
            sp.action = StreamAction::VerifyOnly;
        }
        if (sp.action == StreamAction::VerifyExternal) continue;
        session->items.push_back({i, sp});
    }

    constexpr uint64_t target_batch_bytes = 16u << 20;
    constexpr uint64_t max_single_in_batch = 16u << 20;
    constexpr uint64_t max_hole_bytes = 256u << 10; // Never bridge over huge skipped PLE ranges!
    constexpr uint32_t max_batch_items = 256;

    session->batches.reserve(session->items.size() / 16 + 1);
    uint32_t start = 0;
    uint64_t cur_lo = 0, cur_hi = 0;
    auto flush_batch = [&](uint32_t end_idx) {
        if (end_idx <= start) return;
        const bool warm = stream_->region_warm(cur_lo, cur_hi - cur_lo);
        session->batches.push_back({start, end_idx, false, warm, cur_lo, cur_hi});
        start = end_idx;
    };

    for (uint32_t idx = 0; idx < session->items.size(); ++idx) {
        const auto& e = entries[session->items[idx].entry_idx];
        const uint64_t span = e.end_off - e.first_off;
        if (span > max_single_in_batch) {
            flush_batch(idx);
            const bool warm = stream_->region_warm(e.first_off, span);
            session->batches.push_back({idx, idx + 1, true, warm, e.first_off, e.end_off});
            start = idx + 1;
            continue;
        }
        if (idx == start) {
            cur_lo = e.first_off;
            cur_hi = e.end_off;
        } else {
            const uint64_t hole = e.first_off >= cur_hi ? (e.first_off - cur_hi) : 0;
            const uint64_t next_hi = std::max(cur_hi, e.end_off);
            if (hole > max_hole_bytes ||
                (next_hi - cur_lo) > target_batch_bytes ||
                (idx - start) >= max_batch_items) {
                flush_batch(idx);
                cur_lo = e.first_off;
                cur_hi = e.end_off;
            } else {
                cur_hi = next_hi;
            }
        }
    }
    flush_batch(static_cast<uint32_t>(session->items.size()));
    return session;
}

void Container::run_stream_worker(StreamSession& session, StreamScratch& scratch,
                                  const StreamWriteFn& write_fn,
                                  const StreamSm80Fn& on_sm80_fn,
                                  const std::atomic<bool>* abort_flag) const {
    require(stream_ != nullptr, "FITQ container is not streamed");
    if (scratch.strip.size() < min_strip_bytes)
        scratch.strip.resize(min_strip_bytes);
    constexpr size_t kStreamFlushBytes = 2u << 20;

    auto process_large = [&](const StreamItem& item, bool warm) {
        const auto& e = stream_->entries[item.entry_idx];
        const auto& sp = item.plan;
        // 1. Verify all preceding alignment gaps == 0.
        uint8_t gap_buf[64];
        for (uint32_t g = e.gap_begin; g < e.gap_end; ++g) {
            const auto& gs = stream_->gaps[g];
            require(gs.size <= sizeof(gap_buf), "invalid FITQ gap");
            pread_all(stream_->fd, gap_buf, gs.size, gs.offset);
            check_gap_bytes(gap_buf, gs.size);
        }
        const bool use_direct = !warm;

        if (sp.action == StreamAction::RepackSm80) {
            require(e.tensor && e.tensor->weight, "invalid RepackSm80 target");
            const auto& t = *e.tensor;
            const auto plan = sm80_plan(e.name, sp.repack_options);
            const auto l = plan.layout;
            const auto& base_w = *t.weight;
            const uint32_t words = tile_words(l.code);
            const size_t tile_bytes = size_t(words) * 4;
            const size_t stride = base_w.data.stride_bytes;
            const uint64_t rows_per_ntile = (l.code == Code::plain8) ? 128 : 8;
            const uint64_t bytes_per_ntile = rows_per_ntile * stride;
            const uint32_t dn = std::max<uint32_t>(1, static_cast<uint32_t>((16u << 20) / std::max<uint64_t>(1, bytes_per_ntile)));

            Sha256 sha;
            std::vector<uint8_t> out_signs_buf;
            std::vector<uint8_t> s_row_buf;
            std::vector<int32_t> all_row_sums;
            if (plan.has_row_sum) all_row_sums.resize(base_w.rows);

            const size_t flush_cap = std::min(scratch.strip.size(), kStreamFlushBytes);
            uint64_t out_off = 0;
            size_t used = 0;
            auto flush_strip = [&] {
                if (!used) return;
                require(write_fn(sp.user, out_off, Bytes{scratch.strip.data(), used}),
                        "FITQ strip copy failed");
                out_off += used;
                used = 0;
            };

            // Canonical key order for FitqPacked/Plain8: "out_signs"? -> "s_row" -> "streams"/"u8".
            for (const auto& p : e.parts) {
                if (p.key == "out_signs") {
                    out_signs_buf.resize(p.size);
                    pread_all(stream_->fd, out_signs_buf.data(), p.size, p.file_offset);
                    sha.update(out_signs_buf.data(), out_signs_buf.size());
                    check_sign_pad(out_signs_buf.data(), out_signs_buf.size(), base_w.rows);
                } else if (p.key == "s_row") {
                    s_row_buf.resize(p.size);
                    pread_all(stream_->fd, s_row_buf.data(), p.size, p.file_offset);
                    sha.update(s_row_buf.data(), s_row_buf.size());
                    require(valid_f16_scales(s_row_buf.data(), base_w.rows), "invalid row scale");
                } else {
                    require(p.key == "streams" || p.key == "u8", "unexpected matrix part");
                    for (uint32_t n0 = 0; n0 < l.n_tiles(); n0 += dn) {
                        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return;
                        const uint32_t n1 = std::min(l.n_tiles(), n0 + dn);
                        const uint32_t strip_rows = std::min(base_w.rows - 128 * n0, 128 * (n1 - n0));
                        const uint64_t src_off = (l.code == Code::plain8)
                            ? uint64_t(128 * n0) * stride
                            : uint64_t(8 * n0) * stride;
                        const uint64_t src_bytes = (l.code == Code::plain8)
                            ? uint64_t(strip_rows) * stride
                            : uint64_t(strip_rows / 16) * stride;
                        const uint8_t* src_ptr = pread_span(
                            stream_->fd, stream_->direct_fd, stream_->file_size,
                            use_direct, &session.io_sem, scratch,
                            p.file_offset + src_off, src_bytes);
                        sha.update(src_ptr, src_bytes);

                        WeightView w_strip = base_w;
                        w_strip.rows = strip_rows;
                        w_strip.data.data = src_ptr;
                        w_strip.data.bytes = src_bytes;
                        const Sm80Chunk128x64 l_strip{strip_rows, base_w.columns, l.code};

                        for (uint32_t nl = 0; nl < (n1 - n0); ++nl) {
                            const uint32_t lanes = l_strip.lanes(nl);
                            const size_t cbytes = size_t(lanes) * tile_bytes;
                            for (uint32_t k = 0; k < l.k_tiles(); ++k) {
                                if (used + cbytes > flush_cap) flush_strip();
                                auto* chunk = scratch.strip.data() + used;
                                swizzle_chunk(w_strip, l_strip, nl, k, chunk);
                                require(out_off + used == l.offset(n0 + nl, k) &&
                                        detail::verify_chunk(w_strip, l_strip, nl, k, chunk),
                                        "FITQ inverse swizzle mismatch");
                                used += cbytes;
                            }
                        }
                        if (plan.has_row_sum) {
                            for (uint32_t trl = 0; trl < strip_rows / 16; ++trl)
                                detail::weight_row_sums_16(w_strip, trl, &all_row_sums[128 * n0 + 16 * trl]);
                        }
                    }
                }
            }
            const auto got = sha.finish_bytes();
            require(e.expected_hex_valid && got == e.expected_digest, "FITQ tensor digest mismatch");

            auto append = [&](Bytes b) {
                while (!b.empty()) {
                    if (used >= flush_cap) flush_strip();
                    const size_t count = std::min(flush_cap - used, b.size());
                    std::memcpy(scratch.strip.data() + used, b.data(), count);
                    b = b.subspan(count);
                    used += count;
                }
            };
            append(s_row_buf);
            if (base_w.input_signs.data)
                append({static_cast<const uint8_t*>(base_w.input_signs.data), base_w.input_signs.bytes});
            if (!out_signs_buf.empty()) append(out_signs_buf);
            if (plan.has_row_sum) {
                uint8_t rbuf[64];
                for (uint32_t tr = 0; tr < base_w.rows / 16; ++tr) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        const uint32_t s = static_cast<uint32_t>(all_row_sums[16 * tr + i]);
                        quant::store16(rbuf + 4 * i, uint16_t(s));
                        quant::store16(rbuf + 4 * i + 2, uint16_t(s >> 16));
                    }
                    append(rbuf);
                }
            }
            flush_strip();
            require(out_off == plan.bytes(), "FITQ staged size mismatch");
            if (on_sm80_fn) on_sm80_fn(sp.user, plan);
            stream_->mark_verified(item.entry_idx);
            return;
        }

        // Large StreamRaw or VerifyOnly: stream each canonical part in 16 MiB chunks.
        Sha256 sha;
        uint64_t raw_off = 0;
        const bool is_exact_finite = (sp.action == StreamAction::StreamRaw && sp.check_exact_finite &&
                                      e.tensor && e.tensor->format == F::Exact);
        const Dtype ex_dtype = is_exact_finite ? exact_dtype_of(*e.tensor) : Dtype::U8;
        constexpr uint64_t kChunk = 16u << 20;

        for (const auto& p : e.parts) {
            uint64_t pos = 0;
            const bool check_scale = e.tensor && e.tensor->weight &&
                ((p.key == "s_row" && (e.tensor->format == F::FitqPacked || e.tensor->format == F::Plain8)) ||
                 (p.key == "scale" && (e.tensor->format == F::PackedRow || e.tensor->format == F::Int8Row)));
            const bool check_out_sign = e.tensor && e.tensor->weight && p.key == "out_signs" &&
                e.tensor->output_rotation > 1;
            const bool check_packedrow_tail = e.tensor && e.tensor->weight &&
                e.tensor->format == F::PackedRow && p.key == "streams" && (e.tensor->weight->columns % 256);

            const uint64_t stride = check_packedrow_tail ? e.tensor->weight->data.stride_bytes : 1;
            const uint64_t chunk_step = check_packedrow_tail
                ? std::max<uint64_t>(stride, (kChunk / stride) * stride)
                : (is_exact_finite ? ((kChunk / 4) * 4) : kChunk);

            while (pos < p.size) {
                if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return;
                const uint64_t take = std::min(chunk_step, p.size - pos);
                const uint8_t* ptr = pread_span(
                    stream_->fd, stream_->direct_fd, stream_->file_size,
                    use_direct, &session.io_sem, scratch, p.file_offset + pos, take);
                sha.update(ptr, take);
                if (check_scale) {
                    const auto dtype=e.tensor->weight->scales.dtype;
                    const unsigned width=dtype==Dtype::F32 ? 4 : 2;
                    require(take%width==0 && valid_row_scales(ptr,static_cast<uint32_t>(take/width),dtype),
                            "invalid row scale");
                }
                if (check_out_sign && pos + take == p.size) {
                    check_sign_pad(ptr, take, e.tensor->weight->rows);
                }
                if (check_packedrow_tail) {
                    const uint32_t nrows = static_cast<uint32_t>(take / stride);
                    for (uint32_t r = 0; r < nrows; ++r)
                        require(valid_tail(e.tensor->code, ptr + size_t(r) * stride, e.tensor->weight->columns),
                                "nonzero packedrow pad");
                }
                if (is_exact_finite) {
                    require(valid_finite_exact({ptr, take}, ex_dtype), "nonfinite exact weight");
                }
                if (sp.action == StreamAction::StreamRaw) {
                    require(write_fn(sp.user, raw_off, {ptr, take}), "FITQ raw upload failed");
                    raw_off += take;
                }
                pos += take;
            }
        }
        const auto got = sha.finish_bytes();
        require(e.expected_hex_valid && got == e.expected_digest, "FITQ tensor digest mismatch");
        stream_->mark_verified(item.entry_idx);
    };

    for (;;) {
        if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return;
        const size_t bi = session.next_batch.fetch_add(1, std::memory_order_relaxed);
        if (bi >= session.batches.size()) return;
        const auto& batch = session.batches[bi];
        if (batch.large_single) {
            process_large(session.items[batch.begin], batch.warm);
            continue;
        }
        const uint8_t* base = pread_span(
            stream_->fd, stream_->direct_fd, stream_->file_size,
            !batch.warm, &session.io_sem, scratch,
            batch.io_lo, batch.io_hi - batch.io_lo);

        for (uint32_t k = batch.begin; k < batch.end; ++k) {
            if (abort_flag && abort_flag->load(std::memory_order_relaxed)) return;
            const auto& item = session.items[k];
            const auto& e = stream_->entries[item.entry_idx];
            const auto& sp = item.plan;

            // 1. Verify all preceding alignment gaps == 0 in L2-hot buffer.
            for (uint32_t g = e.gap_begin; g < e.gap_end; ++g) {
                const auto& gs = stream_->gaps[g];
                check_gap_bytes(base + (gs.offset - batch.io_lo), gs.size);
            }
            // 2. Exact FIPS 180-4 SHA-256 across all canonical parts.
            Sha256 sha;
            for (const auto& p : e.parts)
                sha.update(base + (p.file_offset - batch.io_lo), p.size);
            const auto got = sha.finish_bytes();
            require(e.expected_hex_valid && got == e.expected_digest, "FITQ tensor digest mismatch");

            // 3. Validate format payload constraints.
            auto part_bytes = [&](Text key) -> Bytes {
                for (const auto& p : e.parts)
                    if (p.key == key) return {base + (p.file_offset - batch.io_lo), p.size};
                require(false, "missing FITQ part");
                return {};
            };
            if (e.tensor)
                validate_tensor_payload_constraints(*e.tensor, part_bytes);

            // 4. Consume verified bytes directly from L2-hot buffer.
            if (sp.action == StreamAction::RepackSm80) {
                require(e.tensor && e.tensor->weight, "invalid RepackSm80 target");
                const auto& t = *e.tensor;
                const auto plan = sm80_plan(e.name, sp.repack_options);
                WeightView w = *t.weight;
                const Bytes data_b = part_bytes(t.format == F::Plain8 ? "u8" : "streams");
                const Bytes srow_b = part_bytes("s_row");
                w.data.data = data_b.data();
                w.scales.data = srow_b.data();
                if (w.output_rotation > 1) {
                    const Bytes os_b = part_bytes("out_signs");
                    w.output_signs.data = os_b.data();
                }
                const size_t flush_cap = std::min(scratch.strip.size(), kStreamFlushBytes);
                repack_sm80_from_view(plan, w, srow_b, scratch.strip, flush_cap,
                    [&](uint64_t rel, Bytes b) { return write_fn(sp.user, rel, b); });
                if (on_sm80_fn) on_sm80_fn(sp.user, plan);
            } else if (sp.action == StreamAction::StreamRaw) {
                const bool check_fin = sp.check_exact_finite && e.tensor && e.tensor->format == F::Exact;
                const Dtype ex_dtype = check_fin ? exact_dtype_of(*e.tensor) : Dtype::U8;
                uint64_t raw_off = 0;
                for (const auto& p : e.parts) {
                    const Bytes pb{base + (p.file_offset - batch.io_lo), p.size};
                    if (check_fin)
                        require(valid_finite_exact(pb, ex_dtype), "nonfinite exact weight");
                    require(write_fn(sp.user, raw_off, pb), "FITQ raw upload failed");
                    raw_off += pb.size();
                }
            }
            stream_->mark_verified(item.entry_idx);
        }
    }
}

void Container::finalize_stream(size_t max_workers) {
    if (!stream_) {
        require(verified, "FITQ container unverified");
        return;
    }
    if (stream_->verified_count.load(std::memory_order_acquire) < stream_->entries.size()) {
        auto session = prepare_stream(nullptr, 8);
        if (!session->batches.empty()) {
            const auto hw = std::max<size_t>(1, std::thread::hardware_concurrency());
            const auto count = std::min({max_workers, hw, session->batches.size()});
            std::vector<std::exception_ptr> errors(count);
            std::atomic<bool> failed{false};
            auto work = [&](size_t tid) {
                try {
                    StreamScratch scratch;
                    run_stream_worker(*session, scratch, nullptr, nullptr, &failed);
                } catch (...) {
                    errors[tid] = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            if (count <= 1) {
                work(0);
            } else {
                std::vector<std::jthread> workers;
                workers.reserve(count - 1);
                for (size_t i = 1; i < count; ++i) workers.emplace_back(work, i);
                work(0);
            }
            for (const auto& err : errors)
                if (err) std::rethrow_exception(err);
        }
    }
    require(stream_->verified_count.load(std::memory_order_acquire) == stream_->entries.size(),
            "incomplete FITQ stream verification");
    verified = true;
}

Container Container::open(const std::string& path, ReadOptions options) {
    timetable::Span trace_span("cb_manifest_open","kind=fitq");
    detail::require(options.allow_unpinned || !options.trusted_weights_sha256.empty(),
                    "missing trusted weights digest");

    if (options.verify == VerifyMode::Streamed) {
        auto st_state = std::make_shared<StreamState>();
        st_state->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        detail::require(st_state->fd >= 0, "cannot open FITQ");
        struct stat st{};
        detail::require(!fstat(st_state->fd, &st) && st.st_size >= 16, "cannot size FITQ");
        st_state->file_size = static_cast<uint64_t>(st.st_size);
        st_state->direct_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);

        uint8_t prefix[16];
        pread_all(st_state->fd, prefix, 16, 0);
        detail::require(std::string_view(reinterpret_cast<const char*>(prefix), 4) == "FITQ" &&
                        quant::load32(prefix + 4) == 1, "invalid FITQ prefix");
        const uint64_t h = quant::load32(prefix + 8) | (uint64_t(quant::load32(prefix + 12)) << 32);
        detail::require(h <= st_state->file_size - 16 && (16 + h) % 64 == 0, "invalid FITQ header size");
        st_state->payload_start = 16 + h;
        st_state->header_buf.resize(static_cast<size_t>(h));
        pread_all(st_state->fd, st_state->header_buf.data(), st_state->header_buf.size(), 16);

        // Probe OS page-cache residency across 256 sample pages without faulting any pages (<0.05 ms).
        const long probe_page = sysconf(_SC_PAGESIZE);
        if (probe_page > 0 && st_state->file_size >= static_cast<uint64_t>(probe_page) * 256) {
            void* probe_map = mmap(nullptr, st_state->file_size, PROT_READ, MAP_PRIVATE, st_state->fd, 0);
            if (probe_map != MAP_FAILED) {
                const uint64_t pages = st_state->file_size / static_cast<uint64_t>(probe_page);
                for (size_t s = 0; s < 256; ++s) {
                    const uint64_t pg = (s * pages) / 256;
                    unsigned char vec = 0;
                    st_state->warm_samples[s] =
                        (mincore(static_cast<uint8_t*>(probe_map) + pg * static_cast<uint64_t>(probe_page),
                                 static_cast<size_t>(probe_page), &vec) == 0 && (vec & 1u)) ? 1u : 0u;
                }
                munmap(probe_map, st_state->file_size);
                st_state->warm_probed = true;
            }
        }

        Container out;
        out.stream_ = st_state;
        const auto root = detail::Parser(
            {reinterpret_cast<const char*>(st_state->header_buf.data()), st_state->header_buf.size()}).header();
        integrity(root, out, options.trusted_weights_sha256);

        const uint64_t payload_size = st_state->file_size - st_state->payload_start;
        const auto& records = root.at("tensors").object;
        const auto& hashes = root.at("meta").at("tensor_sha256").object;
        st_state->gaps.reserve(records.size());
        st_state->entries.reserve(records.size());
        uint64_t cursor = 0;
        auto hash_it = hashes.cbegin();
        for (const auto& [name, record] : records) {
            detail::require(hash_it != hashes.cend() && hash_it->first == name, "missing FITQ tensor digest");
            auto it = out.tensors.emplace_hint(out.tensors.end(), name, Tensor{});
            auto& t = it->second;
            const auto& parts = record.at("parts");
            detail::require(parts.raw.starts_with('{'), "invalid parts");
            StreamEntry e;
            e.name = name;
            e.tensor = &t;
            e.expected_hex_valid = parse_hex_digest(hash_it->second.str(), e.expected_digest);
            e.gap_begin = static_cast<uint32_t>(st_state->gaps.size());
            e.first_off = UINT64_MAX;
            e.end_off = 0;
            e.parts.reserve(parts.object.size());
            for (const auto& [key, pair] : parts.object) {
                detail::require(pair.items.size() == 2, "invalid part");
                uint64_t offset{};
                const auto size = pair.items[1].number<uint64_t>();
                detail::require(align_up(cursor, 64, offset) && offset == pair.items[0].number<uint64_t>() &&
                                fits(offset, size, payload_size), "invalid FITQ offset or extent");
                if (cursor < offset) {
                    const uint64_t g_abs = st_state->payload_start + cursor;
                    st_state->gaps.push_back({g_abs, static_cast<uint32_t>(offset - cursor)});
                    e.first_off = std::min(e.first_off, g_abs);
                }
                const uint64_t p_abs = st_state->payload_start + offset;
                e.first_off = std::min(e.first_off, p_abs);
                e.end_off = std::max(e.end_off, p_abs + size);
                e.payload_bytes += size;
                e.parts.push_back({key, p_abs, size});
                t.parts.emplace_hint(t.parts.end(), key, Part{p_abs, {}, size});
                cursor = offset + size;
            }
            if (e.first_off == UINT64_MAX) e.first_off = st_state->payload_start + cursor;
            e.end_off = std::max(e.end_off, e.first_off);
            e.gap_end = static_cast<uint32_t>(st_state->gaps.size());
            st_state->entries.push_back(std::move(e));
            ++hash_it;
        }
        detail::require(hash_it == hashes.cend(), "extra FITQ tensor digest");
        detail::require(cursor == payload_size, "trailing FITQ bytes");

        st_state->verified_flags = std::make_unique<std::atomic<uint8_t>[]>(st_state->entries.size());
        for (size_t i = 0; i < st_state->entries.size(); ++i) {
            st_state->verified_flags[i].store(0, std::memory_order_relaxed);
            st_state->name_to_entry.emplace(st_state->entries[i].name, static_cast<uint32_t>(i));
        }

        // Bind metadata for every record; optional unknown records are removed from out.tensors
        // while staying in st_state->entries so their payload & gaps are STILL SHA-256 verified.
        auto tit = out.tensors.begin();
        size_t eidx = 0;
        for (const auto& [name, j] : records) {
            try {
                detail::require(tit != out.tensors.end() && tit->first == name, "FITQ tensor order mismatch");
                bind(j, tit->second, /*deferred=*/true);
                ++tit;
            } catch (const Unknown&) {
                detail::require(std::find(options.optional.begin(), options.optional.end(), name) !=
                                options.optional.end(), "unknown required FITQ record");
                st_state->entries[eidx].tensor = nullptr;
                tit = out.tensors.erase(tit);
            }
            ++eidx;
        }

        // Eagerly read, gap-check, and FIPS 180-4 SHA-256 verify small metadata tensors
        // (all `signs` and `table_const`) using coalesced contiguous preads (<2 ms total).
        std::vector<uint32_t> eager_indices;
        for (uint32_t i = 0; i < st_state->entries.size(); ++i) {
            const auto* t = st_state->entries[i].tensor;
            if (!t) continue;
            if (t->format == F::Signs || t->role == "table_const" || (t->format == F::Exact && (t->dtype == "I64" || t->dtype == "U64") && st_state->entries[i].payload_bytes <= 4096))
                eager_indices.push_back(i);
        }
        constexpr uint64_t kCoalesceGap = 64u << 10;
        constexpr uint64_t kCoalesceMax = 16u << 20;
        size_t pos = 0;
        while (pos < eager_indices.size()) {
            size_t end = pos + 1;
            const uint64_t lo = st_state->entries[eager_indices[pos]].first_off;
            uint64_t hi = st_state->entries[eager_indices[pos]].end_off;
            while (end < eager_indices.size()) {
                const auto& ne = st_state->entries[eager_indices[end]];
                const uint64_t hole = ne.first_off >= hi ? (ne.first_off - hi) : 0;
                const uint64_t nh = std::max(hi, ne.end_off);
                if (hole > kCoalesceGap || (nh - lo) > kCoalesceMax) break;
                hi = nh;
                ++end;
            }
            st_state->eager_buffers.emplace_back(static_cast<size_t>(hi - lo));
            auto& buf = st_state->eager_buffers.back();
            pread_all(st_state->fd, buf.data(), buf.size(), lo);

            for (size_t k = pos; k < end; ++k) {
                const uint32_t idx = eager_indices[k];
                const auto& e = st_state->entries[idx];
                for (uint32_t g = e.gap_begin; g < e.gap_end; ++g) {
                    const auto& gs = st_state->gaps[g];
                    check_gap_bytes(buf.data() + (gs.offset - lo), gs.size);
                }
                Sha256 sha;
                auto& mut_t = out.tensors.at(e.name);
                for (const auto& p : e.parts) {
                    const Bytes pb{buf.data() + (p.file_offset - lo), p.size};
                    sha.update(pb.data(), pb.size());
                    mut_t.parts.at(p.key).bytes = pb;
                }
                const auto got = sha.finish_bytes();
                detail::require(e.expected_hex_valid && got == e.expected_digest,
                                "FITQ tensor digest mismatch");
                if (mut_t.format == F::Signs) {
                    const auto bits = mut_t.parts.at("bits").bytes;
                    check_sign_pad(bits.data(), bits.size(), static_cast<uint32_t>(mut_t.shape.front()));
                }
                st_state->mark_verified(idx);
            }
            pos = end;
        }

        // Resolve verified input_signs links (all `signs` tensors are now SHA-256 verified in RAM).
        for (auto& [name, t] : out.tensors) {
            if (t.input_rotation == 1) continue;
            auto it = out.tensors.find(t.sign_in);
            detail::require(it != out.tensors.end() && it->second.format == QuantFormatId::Signs &&
                            it->second.shape.front() == t.shape[1] && it->second.block == t.input_rotation,
                            "incompatible input signs");
            t.weight->input_signs = signs_view(it->second, "bits", t.weight->columns, false);
        }

        out.header_valid_ = true;
        out.verified = (st_state->verified_count.load(std::memory_order_acquire) == st_state->entries.size());
        return out;
    }

    // VerifyMode::Immediate (default): mmap + full immediate SHA-256 verification.
    auto file = std::make_shared<FileMapping>();
    file->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    detail::require(file->fd >= 0, "cannot open FITQ");
    struct stat st{};
    detail::require(!fstat(file->fd, &st) && st.st_size >= 16, "cannot size FITQ");
    file->size = st.st_size;
    file->addr = mmap(nullptr, file->size, PROT_READ, MAP_PRIVATE, file->fd, 0);
    detail::require(file->addr != MAP_FAILED, "cannot map FITQ");
    (void)madvise(file->addr, file->size, MADV_SEQUENTIAL);
    // Probe page-cache residency on 64 evenly-spaced sample pages (<0.05 ms).
    // Warm RAM scales to 96 threads (>43 GB/s); cold storage caps at 24 threads
    // to avoid kernel mmap/page-cache lock contention on synchronous NVMe faults.
    size_t max_workers = 96;
    const long probe_page = sysconf(_SC_PAGESIZE);
    if (probe_page > 0 && file->size >= size_t(probe_page) * 256) {
        constexpr size_t samples = 64;
        const size_t pages = file->size / size_t(probe_page);
        size_t resident = 0;
        for (size_t s = 0; s < samples; ++s) {
            const size_t pg = (s * pages) / samples;
            unsigned char vec = 0;
            if (mincore(static_cast<uint8_t*>(file->addr) + pg * size_t(probe_page),
                        size_t(probe_page), &vec) == 0 && (vec & 1u))
                ++resident;
        }
        if (resident * 100 < samples * 85) max_workers = 24;
    }
    Container out;
    out.mapping = {file, static_cast<const uint8_t*>(file->addr)};
    parse_into(out, {out.mapping.get(), file->size}, options, max_workers);
    out.verified = true;
    out.header_valid_ = true;
    const long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
        for (const auto& [name, t] : out.tensors) {
            if (name.find("ngram_embedding.shard_") == name.npos) continue;
            for (const auto& [key, part] : t.parts) {
                const size_t end = part.offset + part.bytes.size();
                file->keep.emplace_back(part.offset / page * page, (end + page - 1) / page * page);
            }
        }
        std::sort(file->keep.begin(), file->keep.end());
        file->verified = true;
    }
    return out;
}

const Tensor& Container::expert(uint32_t layer, uint32_t id, std::string_view projection) const {
    detail::require(!layers_prefix.empty() && !experts_module.empty(), "missing expert names");
    return tensors.at(layers_prefix + std::to_string(layer) + "." + experts_module + "." +
                      std::to_string(id) + "." + std::string(projection));
}
} // namespace hdlab::fitq10
