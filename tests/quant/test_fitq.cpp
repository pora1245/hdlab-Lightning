#include "check.hpp"
#include "quant/fitq10/fitq10_loader.hpp"
#include "quant/fitq10/fitq10_gpu_loader.cuh"
#include "quant/fitq10/fitq10_sm80.cuh"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>

using namespace hdlab;
using namespace hdlab::fitq10;
using namespace std::string_view_literals;

// Independent scalar bit walk and per-component arithmetic.
static uint8_t oracle(int code, const std::vector<uint32_t>& words, int steps, int idx) {
    constexpr unsigned k0[] = {0xa4b0a0d3,0x56a38bfb,0x67bc822d,0xed744423};
    constexpr unsigned k1[] = {0xca260199,0xe0a3bae7,0x30541ca5,0x6764aa37};
    constexpr unsigned syav[] = {0x229c08b7,0x1721c301,0x1cbe79b1,0xef93fded};
    constexpr int widths[] = {8,10,12,6,8,8,8};
    const int t = idx / 4, b = idx % 4, width = widths[code], len = code == 3 ? 24 : 32;
    const int ring = steps * width, end = (t + 1) * width;
    uint32_t x = 0;
    for (int j = end - len; j < end; ++j) {
        const int bit = (ring + j) % ring;
        x = 2*x + ((words.at(bit / 32) >> (31 - bit % 32)) & 1);
    }
    if (code < 3) {
        const uint32_t a = x * syav[t%4];
        return (a + (a & 0x87878787u)*17) >> (8*b);
    }
    const uint8_t a = (x*k0[t%4]) >> (8*b);
    const uint8_t z = (x*k1[t%4]) >> (8*b);
    const int coarse = (a & 15) + (a >> 4) + (code == 3 ? 0 : z & 15);
    auto plane = [&](int i) { return int(uint8_t(words.at((ring+31)/32 + i) >> (8*b))); };
    if (code == 6) return coarse*4 + 3*((plane(t/2) >> (t%2*4)) & 15);
    if (code != 5) return coarse + 4*((plane(t/4) >> (t%4*2)) & 3);
    int high = 0;
    for (int i = 0; i < 3; ++i) high |= (plane(t/8*3+i) >> 6) << (i*2);
    const int fine = t%8 < 6 ? plane(t/8*3 + (t%8)/2) >> (t%2*3) : high >> (t%2*3);
    return coarse*4 + 7*(fine & 7);
}

static void canonical_fragments(Geometry g, Bytes packed, Bytes q) {
    sm80::CanonicalTile tile;
    for (unsigned tid = 0; tid < 128; ++tid)
        tile.decode(tid, g, tid % 4 == 3 ? nullptr : packed.data());
    for (unsigned tid = 0; tid < 128; ++tid) {
        for (unsigned a = 0; a < 2; ++a) {
            for (unsigned f = 0; f < 2; ++f) {
                const auto frag = tile.fragment(tid, a, f);
                const uint32_t regs[]{frag.x, frag.y, frag.z, frag.w};
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned row = 4 * (tid / 32) + 2 * a + i % 2;
                    const unsigned col = 8 * f + 4 * (i / 2);
                    const auto expected = quant::load32(q.data() + 16 * row + col);
                    CHECK(regs[i] == (tid % 4 == 3 ? 0 : expected));
                }
            }
        }
    }
}

static void codes() {
    std::mt19937 random(42);
    constexpr int ks[] = {8,10,12,14,16,20,24};
    for (int id = 0; id < 7; ++id) {
        const auto code = Code(id);
        const auto g = geometry(code);
        CHECK(g.kS == uint32_t(ks[id]) && g.words == 2*g.kS && g.V == 4);
        for (int n = 32; n <= 256; n += 32) {
            std::vector<uint32_t> words((n/4*ks[id]+31)/32);
            for (auto& w : words) w = random();
            const int ring = n/4*g.coarse_bits;
            if (ring % 32) words[ring/32] &= 0xffffffffu << (32-ring%32);
            Bytes bytes(reinterpret_cast<const uint8_t*>(words.data()), words.size()*4);
            std::vector<uint8_t> q(n);
            CHECK(decode_piece(code, bytes, q));
            for (int i = 0; i < n; ++i) {
                CHECK(q[i] == oracle(id, words, n/4, i));
                CHECK(q[i] <= g.q_max);
            }
            if (n == 256) canonical_fragments(g, bytes, q);
            CHECK(!decode_piece(code, bytes.first(bytes.size()-1), q));
            if (ring % 32) {
                words[ring/32] |= 1;
                CHECK(!decode_piece(code, bytes, q));
            }
        }
    }
}

static void fragments() {
    using namespace hdlab::fitq10::sm80;
    std::mt19937 rand(33);
    for (unsigned width : {4, 8}) {
        int a[16][64]{}, b[8][64]{};
        for (unsigned l = 0; l < 32; ++l) {
            for (unsigned i = 0; i < 4; ++i) {
                auto r = a_row(l, i), k = k_offset(l, i/2, width);
                for (unsigned j = 0; j < width; ++j) ++a[r][k+j];
            }
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned j = 0; j < width; ++j) ++b[l/4][k_offset(l, i, width)+j];
        }
        for (auto& row : a) for (unsigned k = 0; k < width*8; ++k) CHECK(row[k] == 1);
        for (auto& row : b) for (unsigned k = 0; k < width*8; ++k) CHECK(row[k] == 1);
    }
    for (int i = 0; i < 256; ++i) {
        uint32_t a = rand(), b = rand(), c = rand(), d = rand();
        auto lo = nibbles(a,b,0), hi = nibbles(a,b,4);
        auto xl = nibbles(c,d,0), xh = nibbles(c,d,4) ^ 0x88888888u;
        int dot = 0, ref = 0;
        for (unsigned j = 0; j < 8; ++j) {
            auto get = [j](uint32_t x) { return int((x >> (4*j)) & 15); };
            const auto q = get(lo) + 16*get(hi), x = get(xl) + 16*(get(xh)-8);
            dot += q*x;
            ref += int(uint8_t((j < 4 ? a : b) >> (j%4*8))) * int(int8_t((j < 4 ? c : d) >> (j%4*8)));
        }
        CHECK(dot == ref);
    }
}

static std::vector<uint8_t> read(const std::filesystem::path& path) {
    std::ifstream bytes(path, std::ios::binary);
    return {std::istreambuf_iterator<char>{bytes}, {}};
}

static void container(const std::filesystem::path& dir) {
    const auto padding = read(dir / "valid" / "padding.fitq");
    CHECK(Container::parse(padding).tensors.size() == 12);
    std::string hash;
    std::ifstream(dir / "digest") >> hash;
    auto file = Container::open(dir / "good.fitq", {hash});
    CHECK(file.tensors.size() == 8 && file.weights_sha256 == hash);
    CHECK(file.tensors.at("á").weight->data.dtype == Dtype::Bf16);
    CHECK(file.tensors.at("😀").parts.at("data").bytes.size() == 16);
    for (const auto& [_, t] : file.tensors)
        for (const auto& [name, part] : t.parts) CHECK(part.offset % 64 == 0);
    const auto& row = *file.expert(2,3,"down").weight;
    std::array<float,3> values;
    CHECK(decode_row(row,0,values) && values[0] == -256 && values[1] == 0 && values[2] == 254);
    CHECK(decode_row(row,1,values) && values[0] == 29 && values[1] == -1 && values[2] == -3);
    CHECK(!decode_row(row,2,values));
    const auto& plain = *file.tensors.at("b").weight;
    std::array<float,256> m;
    CHECK(decode_matrix(plain, m));
    for (unsigned r = 0; r < 16; ++r) {
        for (unsigned c = 0; c < 16; ++c) {
            double sum = 0;
            for (unsigned i = 0; i < 2; ++i)
                for (unsigned j = 0; j < 4; ++j) {
                    const int h = std::popcount((r%2)&i) + std::popcount((c%4)&j);
                    sum += (h%2 ? -0.5 : 0.5) * (int((r/2*2+i)*16+c/4*4+j)-128);
                }
            if (((6 >> r) ^ (9 >> c)) & 1) sum = -sum;
            CHECK(m[16*r+c] == float(sum / std::sqrt(8.0)));
        }
    }
    const auto& packed = *file.tensors.at("c").weight;
    std::array<float,32> v;
    CHECK(decode_row(packed, 0, v));
    CHECK(v[0] == 28.5f*0.25f && v[16] != v[0]);
    WeightView shard;
    CHECK(matrix_shard(packed, Shard::Column, 1, 2, shard) == DispatchStatus::Ok);
    std::array<float,16> half;
    CHECK(decode_row(shard, 0, half) && half[0] == v[16] && half[15] == v[31]);
    CHECK(shard.columns == 16 && shard.rank == 1 && shard.blocks == 1 && shard.data.bytes == 128);
    CHECK(matrix_shard(packed, Shard::Row, 0, 2, shard) == DispatchStatus::Invalid);
    CHECK(matrix_shard(packed, Shard::Column, 0, 3, shard) == DispatchStatus::Invalid);
    CHECK(matrix_shard(packed, Shard::Replicated, 2, 3, shard) == DispatchStatus::Ok);
    std::array<uint8_t,64*64> u8{};
    std::array<uint16_t,64> scales{};
    std::array<uint32_t,2> bits{0,1};
    auto full = plain;
    full.rows = full.columns = 64;
    full.data = {u8.data(),u8.size(),64,1,Dtype::U8};
    full.scales = {scales.data(),128,2,2,Dtype::F16};
    full.input_signs = full.output_signs = {bits.data(),8,4,4,Dtype::U32};
    full.output_rotation = 64;
    CHECK(matrix_shard(full, Shard::Row, 1, 2, shard) == DispatchStatus::Invalid);
    full.output_rotation = 32;
    CHECK(matrix_shard(full, Shard::Row, 1, 2, shard) == DispatchStatus::Ok);
    CHECK(shard.rows == 32 && shard.scales.data == scales.data()+32 && sign(shard.output_signs,0) == -1);
    CHECK(matrix_shard(full, Shard::Column, 1, 2, shard) == DispatchStatus::Ok);
    CHECK(shard.data.bytes == 64*63+32 && shard.data.stride_bytes == 64);
    CHECK(matrix_shard(full, Shard::Column, 0, 4, shard) == DispatchStatus::Unsupported);
    std::array<float,288> tail;
    CHECK(decode_row(*file.tensors.at("d").weight, 1, tail));
    CHECK(tail[0] == tail[287] && tail[0] == -126.35546875f*0.020539404824376106f*2);
    CHECK(decode_row(*file.tensors.at("e").weight, 0, v));
    CHECK(v[31] == (12-21)*0.25f);
    for (auto mode : {VerifyMode::Immediate, VerifyMode::Streamed}) {
        rejects([&]{ Container::open(dir / "good.fitq", {.verify = mode}); });
        rejects([&]{ Container::open(dir / "good.fitq", {"wrong", {}, mode, true}); });
        auto unpinned = Container::open(dir / "good.fitq", {.verify = mode, .allow_unpinned = true});
        CHECK(unpinned.weights_sha256 == hash);
        if (mode == VerifyMode::Streamed) unpinned.finalize_stream();
    }
    const std::array optional{"😀"sv};
    auto data = read(dir / "optional.fitq");
    CHECK(Container::parse(data, {{}, optional}).tensors.size() == 7);
    data.back() ^= 1;
    rejects([&]{ Container::parse(data, {{}, optional}); });
    int rejected = 0;
    for (const auto& path : std::filesystem::directory_iterator(dir)) {
        if (path.path().extension() != ".fitq" || path.path().stem() == "good") continue;
        auto bad = read(path.path());
        rejects([&]{ Container::open(path.path(), {.allow_unpinned = true}); });
        try { Container::parse(bad); }
        catch (const std::runtime_error&) { ++rejected; continue; }
        std::cerr << "accepted " << path << '\n';
        CHECK(false);
    }
    CHECK(rejected >= 35);
    auto extract_trust = [](const std::vector<uint8_t>& blob) {
        std::string trust(64, '0');
        std::string_view sv(reinterpret_cast<const char*>(blob.data()), blob.size());
        auto pos = sv.find("\"weights_sha256\":\"");
        if (pos != sv.npos && pos + 18 + 64 <= sv.size()) trust = std::string(sv.substr(pos + 18, 64));
        return trust;
    };
    auto fill_sha_desc = [](const Container::RawTensorMeta& m, uint64_t copy_lo) {
        gpu_loader::GpuTensorDesc d{};
        d.num_parts = m.num_parts;
        d.num_gaps = m.num_gaps;
        d.expected_hex_valid = m.expected_hex_valid ? 1u : 0u;
        for (unsigned w = 0; w < 8; ++w)
            d.expected[w] = (uint32_t(m.expected_digest[4 * w]) << 24) |
                            (uint32_t(m.expected_digest[4 * w + 1]) << 16) |
                            (uint32_t(m.expected_digest[4 * w + 2]) << 8) |
                             uint32_t(m.expected_digest[4 * w + 3]);
        for (uint8_t pi = 0; pi < m.num_parts; ++pi) {
            d.part_off[pi] = m.part_file_off[pi] - copy_lo;
            d.part_len[pi] = m.part_size[pi];
        }
        for (uint8_t gi = 0; gi < m.num_gaps; ++gi) {
            d.gap_off[gi] = m.gap_file_off[gi] - copy_lo;
            d.gap_len[gi] = m.gap_size[gi];
        }
        return d;
    };

    // 1. Verify VerifyMode::Streamed + host slab FIPS 180-4 SHA-256 on good.fitq,
    //    valid/padding.fitq (0,1,55,56,63,64,65,119,120,127,128,129B),
    //    optional.fitq (valid + tampered skipped optional bytes), and ALL 38 invalid files.
    {
        auto streamed = Container::open(dir / "good.fitq", {hash, {}, VerifyMode::Streamed});
        // Verify P1-F: deferred WeightView pointers are nullptr (no 64B sentinel) and rejected by valid_view().
        const auto& deferred_plain = *streamed.tensors.at("b").weight;
        CHECK(deferred_plain.data.data == nullptr && deferred_plain.scales.data == nullptr);
        CHECK(deferred_plain.output_signs.data == nullptr && deferred_plain.input_signs.data != nullptr);
        CHECK(!valid_view(deferred_plain) && valid_streamed_view(deferred_plain));
        for (const auto& m : streamed.unverified_raw_entries()) {
            if (!m.gpu_eligible) continue;
            const uint64_t copy_lo = m.first_off & ~63ULL;
            const uint64_t copy_hi = std::min<uint64_t>(streamed.streamed_file_size(), (m.end_off + 63ULL) & ~63ULL);
            std::vector<uint8_t> raw(copy_hi - copy_lo + 8192);
            const size_t delta = streamed.pread_raw_into(raw.data(), raw.size(), copy_lo, copy_hi - copy_lo, true);
            const auto d = fill_sha_desc(m, copy_lo);
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_OK);
            streamed.mark_streamed_entry_verified(m.entry_idx);
        }
        streamed.finalize_stream();

        // valid/padding.fitq: verify all 12 SHA-256 boundary lengths (0,1,55,56,63,64,65,119,120,127,128,129)
        // in single-part AND multi-part boundary-straddling splits against Python hashlib digests.
        const auto pad_trust = extract_trust(padding);
        auto pad_streamed = Container::open(dir / "valid" / "padding.fitq", {pad_trust, {}, VerifyMode::Streamed});
        int pad_checked = 0;
        for (const auto& m : pad_streamed.unverified_raw_entries()) {
            const uint64_t copy_lo = m.first_off & ~63ULL;
            const uint64_t copy_hi = std::min<uint64_t>(pad_streamed.streamed_file_size(), (m.end_off + 63ULL) & ~63ULL);
            std::vector<uint8_t> raw(copy_hi - copy_lo + 8192);
            const size_t delta = pad_streamed.pread_raw_into(raw.data(), raw.size(), copy_lo, copy_hi - copy_lo, true);
            auto d = fill_sha_desc(m, copy_lo);
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_OK);
            // Also split each padding vector across 2 & 3 boundary-straddling unaligned parts.
            const uint64_t len = d.part_len[0];
            const uint64_t base_off = d.part_off[0];
            for (uint64_t s1 : {uint64_t(0), uint64_t(1), uint64_t(55), uint64_t(56), uint64_t(63), uint64_t(64), len / 2}) {
                if (s1 > len) continue;
                auto d2 = d;
                d2.num_parts = 2;
                d2.part_off[0] = base_off;      d2.part_len[0] = s1;
                d2.part_off[1] = base_off + s1; d2.part_len[1] = len - s1;
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d2, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_OK);
                if (len >= 3) {
                    const uint64_t s2 = std::min<uint64_t>(len, s1 + 1);
                    auto d3 = d;
                    d3.num_parts = 3;
                    d3.part_off[0] = base_off;      d3.part_len[0] = s1;
                    d3.part_off[1] = base_off + s1; d3.part_len[1] = s2 - s1;
                    d3.part_off[2] = base_off + s2; d3.part_len[2] = len - s2;
                    CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d3, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_OK);
                }
            }
            if (len > 0) {
                raw[delta + base_off] ^= 1u;
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_DIGEST_MISMATCH);
                raw[delta + base_off] ^= 1u;
            }
            pad_streamed.mark_streamed_entry_verified(m.entry_idx);
            ++pad_checked;
        }
        CHECK(pad_checked == 12);
        pad_streamed.finalize_stream();

        // Explicit NIST FIPS 180-4 vectors ("", "abc" 3-part, 56B all 57 2-part splits, 112B 3-part, tamper & gap).
        auto check_nist = [](std::string_view msg, const std::array<uint32_t, 8>& exp) {
            std::vector<uint8_t> buf(64 + msg.size() + 64, 0);
            std::memcpy(buf.data() + 64, msg.data(), msg.size());
            gpu_loader::GpuTensorDesc d{};
            d.num_parts = 1;
            d.part_off[0] = 64;
            d.part_len[0] = msg.size();
            d.num_gaps = 1;
            d.gap_off[0] = 0;
            d.gap_len[0] = 63;
            d.expected_hex_valid = 1;
            for (unsigned i = 0; i < 8; ++i) d.expected[i] = exp[i];
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, buf) == gpu_loader::GPU_ERR_OK);
            // Non-first subread in a device slot, ending exactly at the slab boundary.
            auto shifted = d;
            constexpr uint64_t slot = 16u << 20;
            shifted.part_off[0] += slot;
            shifted.gap_off[0] += slot;
            auto slab = std::span(buf).subspan(0, 64 + msg.size());
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(shifted, slab, slot) == gpu_loader::GPU_ERR_OK);
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(shifted, slab, slot + 1) == gpu_loader::GPU_ERR_NONZERO_GAP);
            if (!msg.empty()) {
                slab.back() ^= 1;
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(shifted, slab, slot) == gpu_loader::GPU_ERR_DIGEST_MISMATCH);
                slab.back() ^= 1;
            }
            // Nonzero gap byte detection
            buf[31] = 1;
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, buf) == gpu_loader::GPU_ERR_NONZERO_GAP);
            buf[31] = 0;
            // Invalid hex flag detection
            d.expected_hex_valid = 0;
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, buf) == gpu_loader::GPU_ERR_DIGEST_MISMATCH);
            d.expected_hex_valid = 1;
            // Every 2-part split across message
            for (size_t k = 0; k <= msg.size(); ++k) {
                auto ds = d;
                ds.num_parts = 2;
                ds.part_off[0] = 64;     ds.part_len[0] = k;
                ds.part_off[1] = 64 + k; ds.part_len[1] = msg.size() - k;
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(ds, buf) == gpu_loader::GPU_ERR_OK);
            }
            // 3-part unaligned split
            if (msg.size() >= 3) {
                auto d3 = d;
                d3.num_parts = 3;
                d3.part_off[0] = 64;                 d3.part_len[0] = 1;
                d3.part_off[1] = 65;                 d3.part_len[1] = msg.size() / 2;
                d3.part_off[2] = 65 + msg.size() / 2; d3.part_len[2] = msg.size() - 1 - msg.size() / 2;
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d3, buf) == gpu_loader::GPU_ERR_OK);
            }
        };
        check_nist("", {0xe3b0c442u,0x98fc1c14u,0x9afbf4c8u,0x996fb924u,0x27ae41e4u,0x649b934cu,0xa495991bu,0x7852b855u});
        check_nist("abc", {0xba7816bfu,0x8f01cfeau,0x414140deu,0x5dae2223u,0xb00361a3u,0x96177a9cu,0xb410ff61u,0xf20015adu});
        check_nist("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                   {0x248d6a61u,0xd20638b8u,0xe5c02693u,0x0c3e6039u,0xa33ce459u,0x64ff2167u,0xf6ecedd4u,0x19db06c1u});
        check_nist("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                   {0xcf5b16a7u,0x78af8380u,0x036ce59eu,0x7b049237u,0x0b249b11u,0xe8f07a51u,0xafac4503u,0x7afee9d1u});

        // optional.fitq in Streamed mode: valid with optional={"😀"}, rejected if tampered even though skipped!
        const auto opt_bytes = read(dir / "optional.fitq");
        const auto opt_trust = extract_trust(opt_bytes);
        {
            auto opt_ok = Container::open(dir / "optional.fitq", {opt_trust, optional, VerifyMode::Streamed});
            CHECK(opt_ok.tensors.size() == 7);
            opt_ok.finalize_stream();
        }
        {
            auto tampered_path = dir / "optional_tampered_tmp.bin";
            auto tampered = opt_bytes;
            tampered.back() ^= 1u;
            {
                std::ofstream out(tampered_path, std::ios::binary);
                out.write(reinterpret_cast<const char*>(tampered.data()), static_cast<std::streamsize>(tampered.size()));
            }
            rejects([&] {
                auto opt_bad = Container::open(tampered_path.string(), {opt_trust, optional, VerifyMode::Streamed});
                opt_bad.finalize_stream();
            });
            // Also confirm host slab SHA-256 catches the corrupted skipped optional entry directly.
            auto opt_gpu = Container::open(tampered_path.string(), {opt_trust, optional, VerifyMode::Streamed});
            bool caught = false;
            for (const auto& m : opt_gpu.unverified_raw_entries()) {
                if (m.tensor != nullptr) continue; // skipped optional record
                const uint64_t copy_lo = m.first_off & ~63ULL;
                const uint64_t copy_hi = std::min<uint64_t>(opt_gpu.streamed_file_size(), (m.end_off + 63ULL) & ~63ULL);
                std::vector<uint8_t> raw(copy_hi - copy_lo + 8192);
                const size_t delta = opt_gpu.pread_raw_into(raw.data(), raw.size(), copy_lo, copy_hi - copy_lo, true);
                const auto d = fill_sha_desc(m, copy_lo);
                CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(d, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_DIGEST_MISMATCH);
                caught = true;
            }
            CHECK(caught);
            std::filesystem::remove(tampered_path);
        }

        // ALL invalid files (including optional.fitq without optional list!) must reject in VerifyMode::Streamed.
        int streamed_rejected = 0;
        for (const auto& path : std::filesystem::directory_iterator(dir)) {
            if (path.path().extension() != ".fitq" || path.path().stem() == "good") continue;
            const auto bad = read(path.path());
            const auto trust = extract_trust(bad);
            try {
                auto sc = Container::open(path.path().string(), {trust, {}, VerifyMode::Streamed});
                sc.finalize_stream();
            } catch (const std::runtime_error&) { ++streamed_rejected; continue; }
            std::cerr << "streamed accepted " << path << '\n';
            CHECK(false);
        }
        CHECK(streamed_rejected == rejected);
    }

    // 2. Exhaustive 65,536-value F16 scale parity (P1-C): GPU valid_f16_scale_bits == CPU valid_f16_scales.
    {
        for (uint32_t h = 0; h < 65536u; ++h) {
            const float f = quant::from_fp16(static_cast<uint16_t>(h));
            const bool cpu_ok = quant::finite(f) && f != 0.f;
            CHECK(gpu_loader::detail::valid_f16_scale_bits(static_cast<uint16_t>(h)) == cpu_ok);
        }
        // Reject +/-0, +/-Inf, qNaN, sNaN and accept +/-subnormal & negative finite in GPU slice validator.
        for (uint16_t bad_h : {uint16_t(0x0000), uint16_t(0x8000), uint16_t(0x7C00),
                               uint16_t(0xFC00), uint16_t(0x7E00), uint16_t(0x7C01)}) {
            alignas(16) uint8_t raw[16]{};
            quant::store16(raw, bad_h);
            gpu_loader::GpuTensorDesc d{};
            d.action = gpu_loader::GPU_ACTION_VERIFY_ONLY;
            d.num_parts = 1;
            d.scale_part_idx = 0;
            d.out_sign_part_idx = 0xFF;
            d.rows = 1;
            d.part_off[0] = 0;
            d.part_len[0] = 2;
            CHECK(gpu_loader::detail::repack_and_validate_slice(d, raw, nullptr, 0, 1) == gpu_loader::GPU_ERR_INVALID_SCALE);
        }
        for (uint16_t ok_h : {uint16_t(0x0001), uint16_t(0x8001), uint16_t(0x3C00),
                              uint16_t(0xBC00), uint16_t(0x7BFF), uint16_t(0xFBFF)}) {
            alignas(16) uint8_t raw[16]{};
            quant::store16(raw, ok_h);
            gpu_loader::GpuTensorDesc d{};
            d.action = gpu_loader::GPU_ACTION_VERIFY_ONLY;
            d.num_parts = 1;
            d.scale_part_idx = 0;
            d.out_sign_part_idx = 0xFF;
            d.rows = 1;
            d.part_off[0] = 0;
            d.part_len[0] = 2;
            CHECK(gpu_loader::detail::repack_and_validate_slice(d, raw, nullptr, 0, 1) == gpu_loader::GPU_ERR_OK);
        }
    }

    // 3. Bit-exact GPU SM80 repack + weight_row_sums parity (P0-1) across ALL 7 codes + plain8 + exact!
    {
        const auto mdir = dir / "sm80-fixtures";
        std::string mhash;
        std::ifstream(mdir / "digest") >> mhash;
        auto imm = Container::open(mdir / "matrices.fitq", {mhash, {}, VerifyMode::Immediate});
        auto st = Container::open(mdir / "matrices.fitq", {mhash, {}, VerifyMode::Streamed});
        std::vector<uint8_t> strip(min_strip_bytes);
        int matrices_verified = 0;
        for (const auto& m : st.unverified_raw_entries()) {
            if (!m.tensor || !m.tensor->weight) continue;
            if (m.name == "too_wide" || m.name == "too_tall") continue;
            const auto& t = *m.tensor;
            if (t.format != QuantFormatId::FitqPacked && t.format != QuantFormatId::Plain8) continue;
            const uint64_t copy_lo = m.first_off & ~63ULL;
            const uint64_t copy_hi = std::min<uint64_t>(st.streamed_file_size(), (m.end_off + 63ULL) & ~63ULL);
            std::vector<uint8_t> raw(copy_hi - copy_lo + 8192);
            const size_t delta = st.pread_raw_into(raw.data(), raw.size(), copy_lo, copy_hi - copy_lo, true);
            const auto base_desc = fill_sha_desc(m, copy_lo);
            CHECK(gpu_loader::detail::verify_gaps_and_sha256_one(base_desc, {raw.data() + delta, copy_hi - copy_lo}) == gpu_loader::GPU_ERR_OK);

            for (Mode mode : {Mode::Strict, Mode::Fast}) {
                RepackOptions opt{mode, 1, min_strip_bytes};
                const auto plan_cpu = imm.sm80_plan(m.name, opt);
                const auto plan_st = st.sm80_plan(m.name, opt);
                CHECK(plan_cpu.bytes() == plan_st.bytes() && plan_cpu.has_row_sum == plan_st.has_row_sum);
                std::vector<uint8_t> cpu_out(plan_cpu.bytes(), 0xA5);
                imm.repack_sm80(m.name, strip, [&](uint64_t pos, Bytes b) {
                    std::memcpy(cpu_out.data() + pos, b.data(), b.size());
                    return true;
                }, opt);

                std::vector<uint8_t> gpu_out(plan_st.bytes(), 0x5A);
                auto d = base_desc;
                d.action = gpu_loader::GPU_ACTION_REPACK_SM80;
                d.data_part_idx = m.data_part_idx;
                d.scale_part_idx = m.scale_part_idx;
                d.out_sign_part_idx = t.output_rotation > 1 ? m.out_sign_part_idx : 0xFF;
                d.dst_ptr = gpu_out.data();
                d.format = static_cast<uint8_t>(t.format);
                d.rows = t.weight->rows;
                d.cols = t.weight->columns;
                d.stride_bytes = static_cast<uint32_t>(t.weight->data.stride_bytes);
                d.code = static_cast<uint8_t>(t.format == QuantFormatId::Plain8 ? Code::plain8 : t.code);
                d.has_row_sum = plan_st.has_row_sum ? 1u : 0u;
                d.input_signs_bytes = static_cast<uint32_t>(t.weight->input_signs.bytes);
                d.input_signs_off = 0;
                d.output_signs_bytes = static_cast<uint32_t>(t.weight->output_signs.bytes);
                const uint8_t* all_signs = static_cast<const uint8_t*>(t.weight->input_signs.data);
                for (uint32_t tid = 0; tid < 256u; ++tid) {
                    CHECK(gpu_loader::detail::repack_and_validate_slice(
                              d, raw.data() + delta, all_signs, tid, 256u) == gpu_loader::GPU_ERR_OK);
                }
                CHECK(std::memcmp(gpu_out.data(), cpu_out.data(), cpu_out.size()) == 0);

                // P0-1: explicitly test compute_row_sum_one and forced has_row_sum on plain8 matrices!
                if (t.format == QuantFormatId::Plain8 && mode == Mode::Fast) {
                    const uint8_t* u8_src = raw.data() + delta + d.part_off[d.data_part_idx];
                    for (uint32_t r = 0; r < d.rows; ++r) {
                        int32_t ref = 0;
                        for (uint32_t c = 0; c < d.cols; ++c)
                            ref += int32_t(u8_src[size_t(r) * d.stride_bytes + c]);
                        CHECK(gpu_loader::detail::compute_row_sum_one(
                                  u8_src, d.stride_bytes, d.cols, Code::plain8, r) == ref);
                    }
                    if (m.name == "plain") {
                        std::vector<uint8_t> gpu_plain_sum(plan_st.bytes() + 4ULL * d.rows, 0xCC);
                        auto dp = d;
                        dp.dst_ptr = gpu_plain_sum.data();
                        dp.has_row_sum = 1u;
                        for (uint32_t tid = 0; tid < 256u; ++tid) {
                            CHECK(gpu_loader::detail::repack_and_validate_slice(
                                      dp, raw.data() + delta, all_signs, tid, 256u) == gpu_loader::GPU_ERR_OK);
                        }
                        CHECK(std::memcmp(gpu_plain_sum.data(), cpu_out.data(), cpu_out.size()) == 0);
                        for (uint32_t r = 0; r < d.rows; ++r) {
                            int32_t ref = 0;
                            for (uint32_t c = 0; c < d.cols; ++c)
                                ref += int32_t(u8_src[size_t(r) * d.stride_bytes + c]);
                            const int32_t got = static_cast<int32_t>(
                                quant::load32(gpu_plain_sum.data() + plan_st.sum_offset() + 4ULL * r));
                            CHECK(got == ref);
                        }
                    }
                }
            }
            ++matrices_verified;
        }
        CHECK(matrices_verified >= 13);
        st.finalize_stream();

        // Synthetic padded-stride plain8 compute_row_sum_one check (stride > cols).
        std::vector<uint8_t> padded(48u * 80u);
        for (size_t i = 0; i < padded.size(); ++i) padded[i] = static_cast<uint8_t>((i * 37u + 11u) & 255u);
        for (uint32_t r = 0; r < 48u; ++r) {
            int32_t ref = 0;
            for (uint32_t c = 0; c < 64u; ++c) ref += int32_t(padded[size_t(r) * 80u + c]);
            CHECK(gpu_loader::detail::compute_row_sum_one(padded.data(), 80u, 64u, Code::plain8, r) == ref);
        }

        // GPU_ACTION_COPY_RAW exact finiteness parity (F32, BF16, F16).
        for (Dtype dt : {Dtype::F32, Dtype::Bf16, Dtype::F16}) {
            alignas(16) uint8_t src[16]{}, dst[16]{};
            gpu_loader::GpuTensorDesc d{};
            d.action = gpu_loader::GPU_ACTION_COPY_RAW;
            d.num_parts = 1;
            d.part_off[0] = 0;
            d.part_len[0] = 16;
            d.scale_part_idx = 0xFF;
            d.out_sign_part_idx = 0xFF;
            d.check_exact_finite = 1;
            d.exact_dtype = static_cast<uint8_t>(dt);
            d.dst_ptr = dst;
            CHECK(gpu_loader::detail::repack_and_validate_slice(d, src, nullptr, 0, 1) == gpu_loader::GPU_ERR_OK);
            CHECK(std::memcmp(src, dst, 16) == 0);
            if (dt == Dtype::F32) { src[2] = 0x80; src[3] = 0x7F; }
            else if (dt == Dtype::Bf16) { src[0] = 0x80; src[1] = 0x7F; }
            else { src[0] = 0x00; src[1] = 0x7C; }
            CHECK(gpu_loader::detail::repack_and_validate_slice(d, src, nullptr, 0, 1) == gpu_loader::GPU_ERR_NONFINITE);
        }
    }
    std::cout << "FITQ passed all 7 codes, 6 kinds, MMA fragments, rotations, GPU SM80 repack/row-sum/F16 parity, and "
              << rejected << " invalid files (Immediate + Streamed + host slab SHA-256)\n";
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    codes();
    fragments();
    container(argv[1]);
}
