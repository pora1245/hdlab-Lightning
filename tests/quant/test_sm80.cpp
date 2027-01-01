#include "check.hpp"
#ifndef __CUDACC__
#include "quant/fractional_q4/fractional_q4.cuh"
#endif
#include "quant/fitq10/fitq10_loader.hpp"
#include "quant/fitq10/fitq10_sm80.cuh"
#include "quant/fitq10/fitq10_linear.cuh"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>

namespace hdlab::fitq10::sm80 {
void set_test_decode_device(unsigned sms, unsigned l2_bytes, unsigned sm_mhz = 0,
                            unsigned mem_gbps = 0, unsigned arch = 0);
}

using namespace hdlab;
using namespace hdlab::fitq10;
using S = DispatchStatus;

static MatrixView matrix(void* p, unsigned rows, unsigned cols, Dtype type = Dtype::F32) {
    const uint64_t stride = cols * quant::item_bytes(type);
    return {p, rows * stride, stride, rows, cols, 2, type};
}

struct Prepared {
    Sm80Weight w;
    std::vector<uint8_t> arena;
    size_t writes{};
    Prepared(const Container& file, std::string_view key, std::span<uint8_t> strip,
             RepackOptions options = {Mode::Fast}) {
        const auto plan = file.sm80_plan(key, options);
        arena.resize(plan.bytes());
        size_t next = 0;
        w = file.repack_sm80(key, strip, [&](uint64_t offset, Bytes bytes) {
            CHECK(offset == next && !bytes.empty() && bytes.size() <= options.init_peak_bytes);
            CHECK(bytes.data() == strip.data() && next + bytes.size() <= arena.size());
            std::memcpy(arena.data() + next, bytes.data(), bytes.size());
            next += bytes.size();
            ++writes;
            return true;
        }, options);
        CHECK(next == arena.size());
        w.data = arena.data();
    }
};

static void layout(const Container& file, const std::string& name, Prepared& prepared) {
    const auto& w = prepared.w;
    const auto& src = *file.tensors.at(name).weight;
    const auto l = w.layout;
    const bool plain = src.format == QuantFormatId::Plain8;
    const unsigned W = plain ? 64 : geometry(Code(src.code)).words;
    const unsigned kt = (src.columns + 63) / 64;
    CHECK(l.bytes() == uint64_t(src.rows / 16) * kt * 4 * W * 4);
    const uint64_t meta = 2ull * src.rows + src.input_signs.bytes + src.output_signs.bytes;
    CHECK(w.bytes() == l.bytes() + meta + (w.has_row_sum ? 4 * src.rows : 0));
    CHECK(w.has_row_sum == (name == "t4" || name == "t3p5" || name == "compact"));
    CHECK(!file.sm80_plan(name).has_row_sum);
    CHECK(!file.sm80_plan(name, {Mode::Fast, 5}).has_row_sum);
    auto packed = Bytes(w.data, l.bytes());
    CHECK(verify_sm80(src, packed));
    CHECK(!verify_sm80(src, packed.first(packed.size() - 1)));
    const auto* original = static_cast<const uint8_t*>(src.data.data);
    std::vector<uint8_t> tile(4 * W);
    for (unsigned tr = 0; tr < l.n_tiles() * 8; ++tr) {
        for (unsigned tc = 0; tc < kt * 4; ++tc) {
            CHECK(unswizzle_tile(l, packed, tr, tc, tile));
            if (tr >= src.rows / 16 || tc >= src.columns / 16) {
                CHECK(std::all_of(tile.begin(), tile.end(), [](uint8_t v) { return !v; }));
                continue;
            }
            const unsigned active = std::min(8u, src.rows / 16 - (tr / 8) * 8);
            for (unsigned p = 0; p < W / 4; ++p) {
                const auto* expected = plain ? original + (tr * 16 + p) * src.columns + tc * 16
                    : original + (tr * (src.columns / 16) + tc) * W * 4 + p * 16;
                // Independently walk the physical block, plane and active lanes.
                const size_t off = (tr / 8 * 32 * kt + tc / 4 * active * 4) * W * 4 +
                                   (p * active * 4 + tr % 8 * 4 + tc % 4) * 16;
                CHECK(!(off % 16) && std::memcmp(expected, packed.data() + off, 16) == 0);
                CHECK(std::memcmp(expected, tile.data() + p * 16, 16) == 0);
            }
        }
    }
    for (auto pos : {size_t(0), packed.size() - 1}) {
        prepared.arena[pos] ^= 1;
        CHECK(!verify_sm80(src, packed));
        prepared.arena[pos] ^= 1;
    }
    CHECK(!unswizzle_tile(l, packed, l.n_tiles() * 8, 0, tile));
    for (unsigned r = 0; r < src.rows; ++r) CHECK(w.s_row(r) == scale(src, r));
}

template<Code C>
static void dense_fragments() {
    std::mt19937 random(64);
    std::vector<uint8_t> tile(4 * tile_words(C));
    for (auto& byte : tile) byte = uint8_t(random());
    for (unsigned j = 0; j < 8; ++j) {
        for (unsigned f = 0; f < 2; ++f) {
            const auto expected = sm80::u8_fragment<C>(tile.data(), j, f);
            const auto dense = sm80::u8_fragment<C, true>(tile.data(), j, f);
            CHECK(dense.x == expected.x && dense.y == expected.y &&
                  dense.z == expected.z && dense.w == expected.w);
        }
    }
}

static void banks() {
    constexpr unsigned words[]{16,20,24,28,32,40,48,64}, strides[]{20,20,28,28,36,44,52,68};
    for (unsigned i = 0; i < 8; ++i) {
        const auto stride = sm80::stride_u32(words[i]);
        CHECK(stride == strides[i] && stride % 4 == 0);
        // Eight simultaneous 16-byte transfers span all 32 banks exactly once.
        unsigned banks[32]{};
        for (unsigned l = 0; l < 8; ++l)
            for (unsigned j = 0; j < 4; ++j) ++banks[(l * stride + j) % 32];
        for (auto count : banks) CHECK(count == 1);
    }
    unsigned owners[128]{};
    for (unsigned warp = 0; warp < 4; ++warp)
        for (unsigned j = 2 * warp; j < 2 * warp + 2; ++j)
            for (unsigned g = 0; g < 8; ++g)
                for (unsigned b = 0; b < 2; ++b) {
                    CHECK(sm80::mrow(j, g, b) == 16 * g + 2 * j + b);
                    ++owners[sm80::mrow(j, g, b)];
                }
    for (auto count : owners) CHECK(count == 1);
    // Each IMMA lane scatters two adjacent pairs. Recover the full 8x128
    // tile with the warp's float4 loads, including the four words of padding.
    unsigned z[8 * 132]{};
    for (unsigned warp = 0; warp < 8; ++warp)
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned row = sm80::out_col(lane, i);
                const unsigned local = sm80::mrow(warp, lane / 4, 0);
                const unsigned dst = row * 132 + 2 * sm80::z_pair(local);
                CHECK(dst + 1 < row * 132 + 128);
                z[dst] = 128 * row + local + 1;
                z[dst + 1] = 128 * row + local + 2;
            }
    for (unsigned row = 0; row < 8; ++row)
        for (unsigned lane = 0; lane < 32; ++lane) {
            CHECK(sm80::z_group(lane) < 32);
            for (unsigned i = 0; i < 4; ++i)
                CHECK(z[row * 132 + 4 * sm80::z_group(lane) + i] == 128 * row + 4 * lane + i + 1);
        }
    CHECK(sm80::activation_stride == 36);
}

// Recover integer q directly from the canonical file, without any layout offsets.
static std::vector<uint8_t> canonical(const WeightView& src) {
    std::vector<uint8_t> q(src.rows * src.columns);
    const auto* data = static_cast<const uint8_t*>(src.data.data);
    if (src.format == QuantFormatId::Plain8) {
        std::copy_n(data, q.size(), q.data());
        return q;
    }
    const unsigned bytes = geometry(Code(src.code)).words * 4;
    for (unsigned r = 0; r < src.rows; r += 16) {
        for (unsigned k = 0; k < src.columns; k += 16) {
            std::array<uint8_t, 256> tile;
            CHECK(decode_piece(Code(src.code), {data, bytes}, tile));
            data += bytes;
            for (unsigned j = 0; j < 16; ++j)
                std::copy_n(tile.data() + j * 16, 16, q.data() + (r + j) * src.columns + k);
        }
    }
    return q;
}

static void parity(const Sm80Weight& w, const std::vector<uint8_t>& q) {
    const auto l = w.layout;
    std::mt19937 rnd(37);
    std::vector<int8_t> x(l.k_tiles() * 64);
    for (unsigned rows : {1,2,3,4,5,8}) {
        CHECK(use_u4v(l.code, Mode::Fast, rows) == (w.has_row_sum && rows <= 4));
        CHECK(!use_u4v(l.code, Mode::Strict, rows));
        for (unsigned i = 0; i < l.columns; ++i) x[i] = int8_t(rnd());
        x[0] = -128; x[1] = -1; x[2] = 0; x[3] = 127;
        for (unsigned r = 0; r < l.rows; ++r) {
            const auto* row = q.data() + r * l.columns;
            const int ref = std::inner_product(row, row + l.columns, x.begin(), 0);
            if (w.has_row_sum) CHECK(w.row_sum(r) == std::accumulate(row, row + l.columns, 0));
            CHECK(host_dot(w, x.data(), r, rows, Mode::Strict) == ref);
            CHECK(host_dot(w, x.data(), r, rows, Mode::Fast) == ref);
            CHECK(host_dot(w, x.data(), r, rows, Mode::Fast, l.k_tiles()) == ref);
        }
    }
}

static void decode_devices(Code code) {
    alignas(16) uint8_t data[16]{};
    std::vector<float> out(32 * 16384);
    std::vector<uint8_t> scratch(9u << 20);
    for (unsigned sms : {82u, 108u, 126u, 128u}) {
        for (unsigned mib : {6u, 40u}) {
            sm80::set_test_decode_device(sms, mib << 20);
            for (unsigned n : {1u, 4u, 16u, 32u}) {
                if (code == Code::plain8 && n != 16) continue;
                for (unsigned chunks : {20u, 96u, 128u}) {
                    const bool narrow = chunks == 20;
                    const unsigned k = narrow ? 6144 : 2560;
                    SegTab table;
                    auto append = [&](unsigned m, unsigned offset) {
                        Sm80Weight w{{m, k, code}, 512, 128, 1.f, false, {}, data};
                        CHECK(table.append(w.group(1, 0, 0), {w, matrix(out.data()+offset, n, m)}) == S::Ok);
                    };
                    if (chunks == 128) {
                        append(10240, 0);
                        append(6144, n * 10240);
                    } else append(chunks * 128, 0);
                    const unsigned blocks = n == 32 && chunks == 96 ? 192 : chunks;
                    unsigned expected;
                    if (n <= 4) {
                        expected = narrow ? sms / 20 : std::min(5u, 4 * sms / chunks);
                    } else if (narrow) {
                        expected = n == 32 || mib == 40 ? 8u : std::min(12u, sms / 10);
                    } else if (chunks == 96) {
                        expected = 2;
                    } else if (n == 32) {
                        expected = std::clamp((4u * sms + chunks / 2) / chunks, 2u, 4u);
                    } else {
                        expected = mib == 40 ? 1u : sms / 32;
                    }
                    const auto bytes = workspace_bytes(table, {Mode::Fast, expected});
                    CHECK(bytes <= scratch.size());
                    if (n == 16 && narrow && mib == 40) {
                        for (unsigned short_k : {3072u, 4096u}) {
                            Sm80Weight w{{2560, short_k, code}, 512, 128, 1.f, false, {}, data};
                            SegTab short_o;
                            CHECK(short_o.append(w.group(1, 0, 0), {w, matrix(out.data(), n, 2560)}) == S::Ok);
                            CHECK(sm80::decode_splits(short_o, sms, scratch.size()) ==
                                  (short_k == 3072 ? 4u : 6u));
                        }
                    }
                    if (n == 32) {
                        const auto pq = sm80::prequant_plan(table, {scratch.data(), scratch.size()}, {Mode::Fast, 1});
                        CHECK(pq.ok && pq.splits == expected);
                        CHECK(pq.num_cnt == blocks && pq.split_cnt != nullptr);
                        if (narrow) {
                            // One byte short of the eight-split plane, use two token planes.
                            const auto fallback = sm80::prequant_plan(table, {scratch.data(), bytes - 1}, {Mode::Fast, 1});
                            CHECK(fallback.ok && fallback.splits == (sms + 39) / 40 && fallback.num_cnt == 40);
                        }
                    } else {
                        CHECK(sm80::decode_splits(table, sms, scratch.size()) == expected);
                        CHECK(sm80::decode_splits(table, sms, bytes) == expected);
                        if (n == 16 && expected > 1)
                            CHECK(sm80::decode_splits(table, sms, bytes - 1) ==
                                  sm80::small_batch_splits(table, sms, bytes - 1));
                        CHECK(sm80::decode_splits(table, sms, workspace_bytes(table, {Mode::Fast, 1})) == 1);
                    }
                }
            }
        }
    }
    sm80::set_test_decode_device(0, 0);
}

static void mixed_stream_weights() {
    Sm80Weight w{};
    w.rot_out = 128;
    for (auto code : {Code::plain8, Code::t2, Code::t3, Code::t4, Code::t5, Code::t6}) {
        w.layout = {128, 6656, code};
        CHECK(sm80::mixed_stream_weight(w));
    }
    w.layout.code = Code::t2p5;
    CHECK(!sm80::mixed_stream_weight(w));
    CHECK(sm80::stream_code(w.layout.code, true));
    w.layout = {192, 6656, Code::t2};
    CHECK(!sm80::mixed_stream_weight(w));
    w.layout.rows = 256;
    w.rot_out = 256;
    CHECK(!sm80::mixed_stream_weight(w));
}

static void packed_wave_splits() {
    alignas(16) uint8_t data[16]{};
    for (unsigned sms : {28u, 108u}) {
        for (auto dtype : {Dtype::F32, Dtype::Bf16}) {
            Sm80Weight w{{6656, 6656, Code::t2}, 512, 1, 1.f, false, {}, data};
            SegTab tab;
            CHECK(tab.append(w.group(1, 0, 0), {w, matrix(data, 1, 6656, dtype)}) == S::Ok);
            const unsigned splits = sms == 28 ? 1 : 3;
            CHECK(sm80::packed_stream_splits(tab, sms, UINT64_MAX) == splits);
            CHECK(fitq10_lin::choose_splits(tab, 1, UINT64_MAX, sms, Mode::Fast) == splits);
            CHECK(sm80::stream_wk(sms, 52 * splits, 104 / splits, 8, Code::t2) == 2);

            for (auto code : {Code::t2, Code::t3}) {
                for (unsigned rows = 1; rows <= 32; ++rows) {
                    SegTab mixed;
                    for (unsigned n : {4096u, 256u, 256u, 4096u}) {
                        w.layout = {n, 6656, n == 256 ? Code::t4 : code};
                        CHECK(mixed.append(w.group(1, 0, 0), {w, matrix(data, rows, n, dtype)}) == S::Ok);
                    }
                    const unsigned sk = sms == 28 ? 1 : rows <= 16 ? 4 : 2;
                    const unsigned blocks = rows <= 16 ? 68 : 136;
                    const unsigned tile = sm80::dense_tile(rows, 68);
                    CHECK(sm80::dense_code(mixed) == Code::invalid);
                    CHECK(sm80::packed_stream_splits(mixed, sms, UINT64_MAX) == 0);
                    CHECK(sm80::stream_wk(sms, blocks * sk, 104 / sk, tile, Code::invalid) == 1);
                    CHECK(fitq10_lin::choose_splits(mixed, rows, UINT64_MAX, sms, Mode::Fast) == sk);
                    const auto bytes = workspace_bytes(mixed, {Mode::Fast, sk});
                    if (sk > 1)
                        CHECK(fitq10_lin::choose_splits(mixed, rows, bytes - 1, sms, Mode::Fast) == sk - 1);
                    CHECK(fitq10_lin::choose_splits(mixed, rows, bytes, sms, Mode::Fast) == sk);
                    const auto plan = sm80::prequant_plan(mixed, {data, bytes}, {Mode::Fast, sk});
                    CHECK(plan.ok && plan.splits == sk);
                    CHECK(plan.num_cnt == (sk > 1 ? blocks : 0u));
                    CHECK(!sm80::prequant_plan(mixed, {data, bytes - 1}, {Mode::Fast, sk}).ok);
                }
            }
        }
    }
    // Two BF16 gate/up segments share one 312-CTA grid at 32 rows.
    // Splitting K would add waves even with the narrowest WK team.
    sm80::set_test_decode_device(128, 40u << 20);
    for (unsigned rows = 1; rows <= 32; ++rows) {
        Sm80Weight w{{19968, 6656, Code::t4}, 512, 128, 1.f, false, {}, data};
        SegTab tab;
        for (unsigned i = 0; i < 2; ++i)
            CHECK(tab.append(w.group(1, 0, 0), {w, matrix(data, rows, 19968, Dtype::Bf16)}) == S::Ok);
        CHECK(sm80::packed_stream_splits(tab, 0, 64ull << 20) == 1);
    }
    struct Device { const char* name; unsigned sms, l2, mhz, gbps, arch; };
    constexpr Device devices[] = {
        {"4060",24,24,2460,272,89}, {"3060",28,3,1777,360,86},
        {"4070",46,36,2475,504,89}, {"4080",76,64,2505,717,89},
        {"5080",84,64,2617,960,120}, {"A100",108,40,1410,1946,80},
        {"4090",128,72,2520,1008,89}, {"H100",132,50,1830,3350,90},
        {"5090",170,96,2407,1792,120}, {"3090",82,6,1695,936,86},
        {"Orin",16,4,1300,204,87}, {"L40S",142,96,2520,864,89},
        {"B200",148,96,1965,8000,100}, {"B300",160,96,2100,8000,103},
        {"GB10",48,24,2400,273,121}
    };
    for (auto d : devices) {
        const unsigned l2 = d.l2 << 20;
        sm80::set_test_decode_device(d.sms, l2, d.mhz, d.gbps, d.arch);
        CHECK(sm80::decode_large_l2() == (d.l2 >= 24u));
#if HDLAB_FAST_FMAD
        // Exhaustive policy truth table (shared identically by host and CUDA).
        for (int env_ok = 0; env_ok <= 1; ++env_ok)
            for (int fwht_ok = 0; fwht_ok <= 1; ++fwht_ok)
                for (int half2_ok = 0; half2_ok <= 1; ++half2_ok)
                    for (int d128_env : {-1, 0, 1})
                        CHECK(fitq10::t4_prefill_direct_policy(env_ok, fwht_ok, half2_ok, d128_env) ==
                              (env_ok && fwht_ok && half2_ok && d128_env != 0));
        const char* env_d128 = std::getenv("HDLAB_DENSE_128T");
        const char* env_t4 = std::getenv("HDLAB_T4_PREFILL_DIRECT");
        const char* env_fwht = std::getenv("HDLAB_FWHT_INTERLEAVE");
        const char* env_h2 = std::getenv("HDLAB_H128_HALF2");
        const int d128_ov = env_d128 ? (std::strcmp(env_d128, "0") != 0 ? 1 : 0) : -1;
        const bool expect_d128 = d128_ov >= 0 ? (d128_ov != 0) : (d.l2 >= 24u);
        const bool expect_t4 = (!env_t4 || std::strcmp(env_t4, "0") != 0) &&
                               (!env_fwht || env_fwht[0] != '0' || env_fwht[1] != 0) &&
                               (!env_h2 || env_h2[0] != '0' || env_h2[1] != 0) &&
                               d128_ov != 0;
        CHECK(fitq10::prefill::dense_128t_fast() == expect_d128);
        CHECK(fitq10::t4_prefill_direct() == expect_t4);
        for (auto l2_code : {Code::t2, Code::t3, Code::t4}) {
            const bool expect_wd = expect_d128 && (l2_code != Code::t4 || expect_t4);
            CHECK(fitq10::wide_prefill_direct(l2_code) == expect_wd);
            for (unsigned m_rows : {32u, 33u, 64u, 128u, 256u, 511u, 512u, 513u, 1024u}) {
                // Non-compact projection (6656x6656, chunks=52)
                Sm80Weight lw{{6656, 6656, l2_code}, 512, 128, 1.f, false, {}, data};
                SegTab lt;
                CHECK(lt.append(lw.group(1, 0, 0), {lw, matrix(data, m_rows, 6656, Dtype::Bf16)}) == S::Ok);
                LaunchOptions lo{Mode::Fast, 1};
                lo.linear_sms = d.sms;
                sm80::PlanInfo pi{};
                CHECK(sm80::inspect_plan(lt, lo, pi));
                const uint64_t expected_rht = uint64_t(m_rows) * (6656ull + 8ull);
                CHECK(workspace_bytes(lt, lo) == expected_rht && pi.total_bytes == expected_rht);
                if (m_rows >= 33u && m_rows <= 511u) {
                    // M=33..511 must follow packed_linear_tile (unchanged by L2 wide-kernel preference).
                    unsigned exp_tile = sm80::packed_linear_tile(m_rows, 52u, d.sms, 1u,
                                                                 (d.l2 >= 24u) || !d.mhz || !d.gbps || uint64_t(d.sms) * d.mhz * 128 >= 16000ull * d.gbps);
                    if (l2_code == Code::t4 && !expect_t4) exp_tile = 32u;
                    if (l2_code == Code::t2 && exp_tile == 64u) exp_tile = 128u;
                    CHECK(pi.tile == exp_tile);
                    CHECK(pi.packed_direct == (exp_tile == 64u || exp_tile == 128u));
                    CHECK(!pi.wide_grid && !pi.wide_direct);
                } else if (m_rows == 512u && uint64_t(52u) * 4u >= uint64_t(2u) * d.sms) {
                    if (!expect_wd) {
                        CHECK(pi.tile == 64u && !pi.packed_direct && pi.wide_grid && !pi.wide_direct);
                    }
                } else if (m_rows >= 513u && uint64_t(52u) * (m_rows / 128u) >= uint64_t(2u) * d.sms) {
                    CHECK(pi.tile == 64u && !pi.packed_direct && pi.wide_grid && pi.wide_direct == expect_wd);
                }
                // Compact projection (192x6656, rot_out=1): wide L2 gate never applies.
                Sm80Weight cw{{192, 6656, l2_code}, 512, 1, 1.f, false, {}, data};
                SegTab ct;
                CHECK(ct.append(cw.group(1, 0, 0), {cw, matrix(data, m_rows, 192, Dtype::Bf16)}) == S::Ok);
                sm80::PlanInfo cpi{};
                CHECK(sm80::inspect_plan(ct, lo, cpi));
                CHECK(workspace_bytes(ct, lo) == expected_rht && cpi.total_bytes == expected_rht);
                if (m_rows >= 33u && m_rows <= 512u) CHECK(!cpi.wide_grid);
            }
        }
#endif
        const auto tile = sm80::packed_linear_tile(256, 52, d.sms);
        CHECK(tile == (d.sms >= 139 ? 32u : 128u));
        const auto band = sm80::l2_band_tiles(l2, 128, 19968);
        CHECK(band && band <= 16 && !(band & (band - 1)));
        CHECK(band == 1 || 2ull * band * 128 * 19968 <= l2);
        CHECK(band == 16 || 4ull * band * 128 * 19968 > l2);
        for (auto code : {Code::t2, Code::t3, Code::t4}) {
            for (unsigned rows : {1u, 4u, 8u, 12u, 16u}) {
                auto splits = [&](unsigned k, std::initializer_list<unsigned> ns) {
                    SegTab tab;
                    for (auto n : ns) {
                        Sm80Weight w{{n, k, code}, 512, 1, 1.f, false, {}, data};
                        CHECK(tab.append(w.group(1, 0, 0), {w, matrix(data, rows, n, n == 202048 ? Dtype::F32 : Dtype::Bf16)}) == S::Ok);
                    }
                    auto n = fitq10_lin::choose_splits(tab, rows, UINT64_MAX, d.sms, Mode::Fast);
                    CHECK(n && n <= 8);
                    CHECK(n == fitq10_lin::choose_splits(tab, rows, workspace_bytes(tab, {Mode::Fast, n}), d.sms, Mode::Fast));
                    unsigned chunks = 0;
                    for (auto width : ns) chunks += ceil_div(width, 128);
                    const auto strict = rows > 8 ? 1u : fitq10_lin::packed_splits(d.sms, chunks, k / 64);
                    CHECK(fitq10_lin::choose_splits(tab, rows, UINT64_MAX, d.sms, Mode::Strict) == strict);
                    return n;
                };
                auto o = splits(4096, {6656}), q = splits(6656, {4096,256,256,4096});
                auto gu = splits(6656, {19968,19968}), down = splits(19968, {6656});
                auto fc = splits(33280, {6656}), head = splits(6656, {202048});
                auto wide = [&](unsigned k) {
                    return sm80::wide_rht(rows, k, d.sms, l2, 4ull * rows * (k + k / 512));
                };
                CHECK(wide(33280));
                CHECK(wide(19968) == (2 * rows < d.sms));
                std::cout << "SIM " << d.name << ' ' << (code == Code::t2 ? 2 : code == Code::t3 ? 3 : 4)
                          << ' ' << rows << ' ' << o << ' ' << q << ' ' << gu << ' ' << down << ' '
                          << fc << ' ' << head << ' ' << wide(19968) << ' ' << tile << ' ' << band << '\n';
                if (d.sms <= 84 && d.name != std::string_view("3090")) CHECK(o == 1);
                CHECK(gu == 1 && head == 1);
                if (d.sms >= 108 && d.gbps >= 1000) CHECK(down > 1 && fc > 1);
                // Device IDs alone must never affect scheduling.
                sm80::set_test_decode_device(d.sms, l2, d.mhz, d.gbps, 0);
                CHECK(splits(4096, {6656}) == o && splits(19968, {6656}) == down);
                sm80::set_test_decode_device(d.sms, l2, d.mhz, d.gbps, d.arch);
            }
        }
    }
    sm80::set_test_decode_device(0, 0);
    // DFlash selector and convolution: no new split contract for BF16 plain8.
    for (auto n : {256u, 1664u}) {
        for (unsigned rows = 1; rows <= 32; ++rows) {
            Sm80Weight w{{n,6656,Code::plain8},1,1,1.f,false,{},data};
            SegTab tab;
            CHECK(tab.append(w.group(1,0,0), {w, matrix(data,rows,n,Dtype::Bf16)}) == S::Ok);
            CHECK(sm80::packed_stream_splits(tab,128,UINT64_MAX) == 0);
            if (rows > 8) CHECK(fitq10_lin::choose_splits(tab,rows,UINT64_MAX,128,Mode::Fast) == 1);
        }
    }
    // Exercise exact tail fit, one byte short and the Strict exclusion.
    sm80::set_test_decode_device(108, 40u << 20, 1410, 1946, 80);
    for (unsigned n : {1u, 2u, 4u}) {
        constexpr unsigned k = 19968, rows = 16;
        Sm80Weight w{{6656,k,Code::t3},512,1,1.f,false,{},data};
        SegTab tab;
        CHECK(tab.append(w.group(1,0,0), {w, matrix(data,rows,6656)}) == S::Ok);
        const auto tail = (workspace_bytes(tab, {Mode::Fast,n}) + 15ull) & ~15ull;
        const auto size = tail + rows * (k + k / 512) * sizeof(float);
        std::vector<uint8_t> buf(size);
        auto plan = [&](Mode mode, uint64_t bytes) {
            return sm80::prequant_plan(tab, {buf.data(),bytes}, {mode,n});
        };
        CHECK(plan(Mode::Fast,size).wide_temp == reinterpret_cast<float*>(buf.data()+tail));
        CHECK(!plan(Mode::Fast,size-1).wide_temp);
        CHECK(!plan(Mode::Strict,size).wide_temp);
    }
    sm80::set_test_decode_device(0, 0);
    // Planning reads descriptors only. Vary CTA count independently of K.
    for (unsigned sms : {28u, 84u, 108u, 126u, 170u}) {
        sm80::set_test_decode_device(sms, 6u << 20, 1800, 360, 86);
        for (auto code : {Code::t2, Code::t3, Code::t4}) {
            for (unsigned rows : {7u, 16u, 17u, 32u}) {
                for (unsigned chunks : {8u, 52u, 68u, 312u}) {
                    const unsigned cols = chunks * 128;
                    Sm80Weight w{{cols, 6656, code}, 512, 128, 1.f, false, {}, data};
                    SegTab tab;
                    CHECK(tab.append(w.group(1, 0, 0), {w, matrix(data, rows, cols)}) == S::Ok);
                    const auto n = sm80::packed_stream_splits(tab, 0, UINT64_MAX);
                    CHECK(n >= 1 && n <= 8);
                    CHECK(n == sm80::packed_stream_splits(tab, sms, UINT64_MAX));
                    if (chunks == 8) CHECK(n > 1);
                    const auto bytes = workspace_bytes(tab, {Mode::Fast, n});
                    CHECK(sm80::packed_stream_splits(tab, sms, bytes) == n);
                    if (n > 1) CHECK(sm80::packed_stream_splits(tab, sms, bytes - 1) < n);
                    CHECK(sm80::packed_stream_splits(tab, sms, workspace_bytes(tab, {Mode::Fast, 1})) == 1);
                }
            }
        }
    }
    sm80::set_test_decode_device(0, 0);
}

static void small_batch_splits() {
    sm80::set_test_decode_device(128, 6u << 20);
    // Planning only reads descriptors.
    alignas(16) uint8_t data[16]{};
    std::vector<float> out(16 * 16384);
    for (unsigned n : {1u, 4u, 7u, 8u, 16u}) {
        auto projection = [&](unsigned k, unsigned m, Code code = Code::t4) {
            Sm80Weight w{{m, k, code}, 512, 1, 1.f, false, {}, data};
            SegTab table;
            CHECK(table.append(w.group(1, 0, 0), {w, matrix(out.data(), n, m)}) == S::Ok);
            return table;
        };
#if HDLAB_FAST_FMAD && !defined(__CUDACC__)
        const char* gemv = std::getenv("HDLAB_T4_PACKED_GEMV");
        if (n <= 4 && (!gemv || std::strcmp(gemv, "1") != 0)) {
            // Missing clock and bandwidth telemetry uses the conservative device floors.
            CHECK(sm80::packed_stream_splits(projection(6656, 6656), 128, UINT64_MAX) == 3);
        }
        if (n <= 4 && gemv && std::strcmp(gemv, "1") == 0 && !std::getenv("HDLAB_C1_FAST")) {
            for (unsigned sms : {28u, 84u, 108u, 126u, 170u}) {
                sm80::set_test_decode_device(sms, 40u << 20, 1410, 1946, 80);
                CHECK(sm80::decode_sms() == sms);
                for (unsigned chunks : {52u, 68u, 312u}) {
                    const auto tab = projection(6656, chunks * 128);
                    const unsigned target = ceil_div(sms, chunks);
                    const auto bytes = workspace_bytes(tab, {Mode::Fast, target});
                    CHECK(sm80::packed_stream_splits(tab, sms, UINT64_MAX) == target);
                    CHECK(sm80::packed_stream_splits(tab, 0, UINT64_MAX) == target);
                    CHECK(sm80::small_batch_splits(tab, sms, bytes) == target);
                    if (target > 1)
                        CHECK(sm80::packed_stream_splits(tab, sms, bytes - 1) == target - 1);
                }
            }
            sm80::set_test_decode_device(128, 6u << 20);
        }
#endif
        auto down = projection(6144, 2560);
        auto need = [&](unsigned splits) { return workspace_bytes(down, {Mode::Fast, splits}); };
        CHECK(sm80::small_batch_splits(down, 108, need(8)) == 6);
        CHECK(sm80::small_batch_splits(down, 108, need(6) - 1) == 5);
        CHECK(sm80::small_batch_splits(down, 108, need(4)) == 4);
        CHECK(sm80::small_batch_splits(down, 108, need(2) - 1) == 1);
        for (auto code : {Code::plain8, Code::t5, Code::t6}) {
            auto dense = projection(6144, 2560, code);
            // Dense scheduling caps splits at eight and budgets three CTAs
            // per SM when the projection starts below one wave.
            CHECK(sm80::small_batch_splits(dense, 108, UINT64_MAX) == 8);
            CHECK(sm80::small_batch_splits(dense, 108, need(5) - 1) == 4);
            CHECK(sm80::small_batch_splits(dense, 108, need(2) - 1) == 1);
            CHECK(sm80::small_batch_splits(projection(6144, 768, code), 108, UINT64_MAX) == 8);
            CHECK(sm80::small_batch_splits(projection(2560, 12288, code), 108, UINT64_MAX) == 3);
        }
        auto mixed = projection(6144, 1280, Code::t6);
        const auto plain = projection(6144, 1280, Code::plain8);
        CHECK(mixed.append(plain.group, plain.segments[0]) == S::Ok);
        CHECK(sm80::small_batch_splits(mixed, 108, UINT64_MAX) == 6);
        auto q = projection(2560, 12288);
        CHECK(sm80::small_batch_splits(q, 108, UINT64_MAX) == 2);
        auto gdn = projection(2560, 10240);
        auto z = projection(2560, 6144);
        CHECK(gdn.append(z.group, z.segments[0]) == S::Ok);
        CHECK(sm80::small_batch_splits(gdn, 108, UINT64_MAX) == 1);
        if (n == 16) {
            for (auto code : {Code::plain8, Code::t5, Code::t6}) {
                auto gf = projection(2560, 10240, code);
                auto gz = projection(2560, 6144, code);
                CHECK(gf.append(gz.group, gz.segments[0]) == S::Ok);
                const auto qsa = projection(2560, 12288, code);
                const auto narrow = projection(6144, 2560, code);
                for (const auto& table : {gf, qsa, narrow, projection(3072, 2560, code),
                                          projection(4096, 2560, code)}) {
                    const unsigned splits = table.group.K == 2560 ? (table.count == 2 ? 4 : 2) : table.group.K / 512;
                    const auto bytes = workspace_bytes(table, {Mode::Fast, splits});
                    CHECK(sm80::decode_splits(table, 128, bytes) == splits);
                    CHECK(sm80::decode_splits(table, 128, bytes - 1) ==
                          sm80::small_batch_splits(table, 128, bytes - 1));
                    CHECK(sm80::decode_splits(table, 108, bytes) ==
                          (table.group.K == 2560 ? (table.count == 2 ? 3u : 2u) : std::min(10u, splits)));
                }
            }
        }
        if (n > 4 && n <= 8) {
            for (auto code : {Code::t5, Code::t6}) {
                for (auto table : {projection(2560, 16384, code), projection(2560, 12288, code),
                                   projection(6144, 2560, code)})
                    CHECK(sm80::decode_splits(table, 108, UINT64_MAX) ==
                          sm80::small_batch_splits(table, 108, UINT64_MAX));
            }
        }
        if (n <= 4) {
            for (auto code : {Code::t5, Code::t6}) {
                // Wide packed projections use four 256-thread CTAs per SM.
                auto gf = projection(2560, 10240, code);
                auto gz = projection(2560, 6144, code);
                CHECK(gf.append(gz.group, gz.segments[0]) == S::Ok);
                CHECK(sm80::decode_splits(gf, 108, UINT64_MAX) == 3u);
                CHECK(sm80::decode_splits(gf, 128, UINT64_MAX) == 4u);
                const auto bytes = workspace_bytes(gf, {Mode::Fast, 3});
                CHECK(sm80::decode_splits(gf, 108, bytes - 1) == 2u);
                const auto qsa = projection(2560, 12288, code);
                CHECK(sm80::decode_splits(qsa, 108, UINT64_MAX) == 4u);
                CHECK(sm80::decode_splits(qsa, 128, UINT64_MAX) == 5u);
                const auto narrow = projection(6144, 2560, code);
                CHECK(sm80::decode_splits(narrow, 108, UINT64_MAX) == 5u);
                CHECK(sm80::decode_splits(narrow, 128, UINT64_MAX) == 6u);
                // Narrow DSpark/GLM projection (20 chunks, K=2560 -> kt=40, min_kt=8 -> cap 5).
                CHECK(sm80::decode_splits(projection(2560, 2560, code), 108, UINT64_MAX) == 5u);
            }
        }
        if (n <= 8) {
            // SM-balanced plain8_k4 splits: avoid 2-CTA wave tail on 128-SM & 108-SM GPUs.
            CHECK(sm80::decode_splits(projection(6144, 2560, Code::plain8), 128, UINT64_MAX) == 6u);
            CHECK(sm80::decode_splits(projection(6144, 2560, Code::plain8), 108, UINT64_MAX) == 5u);
            CHECK(sm80::decode_splits(projection(2560, 12288, Code::plain8), 128, UINT64_MAX) == 1u);
            CHECK(sm80::decode_splits(projection(2560, 6144, Code::plain8), 128, UINT64_MAX) == (n == 1 ? 5u : 2u));
        }
    }
    // Only full 32-row decode uses the wider grids. Check exact-fit scratch
    // and the two-plane QSA vs single-plane fused GDN counter layout.
    for (auto code : {Code::plain8, Code::t5, Code::t6}) {
        for (unsigned n : {17u, 23u, 24u, 32u, 33u, 128u}) {
            const auto budget = 9u << 20;
            std::vector<uint8_t> scratch(budget);
            std::vector<float> y(n * 16384);
            SegTab table;
            auto append = [&](unsigned m, unsigned offset) {
                Sm80Weight w{{m, 2560, code}, 512, 128, 1.f, false, {}, data};
                CHECK(table.append(w.group(1, 0, 0), {w, matrix(y.data()+offset, n, m)}) == S::Ok);
            };
            auto plan = [&](uint64_t bytes, Mode mode = Mode::Fast) {
                auto pq = sm80::prequant_plan(table, {scratch.data(), bytes}, {mode, 1});
                CHECK(pq.ok);
                return pq;
            };
            append(12288, 0);
            auto check = [&](unsigned splits, unsigned counters) {
                CHECK(plan(budget, Mode::Strict).splits == 1);
                const auto bytes = workspace_bytes(table, {Mode::Fast, splits});
                CHECK(bytes <= budget || n != 32);
                const auto pq = plan(n == 32 ? bytes : budget);
                CHECK(pq.splits == (n == 32 ? splits : 1u));
                CHECK(pq.num_cnt == (n == 32 ? counters : 0u));
                if (n == 32) CHECK(plan(bytes - 1).splits == 1);
            };
            check(2, 192);
            table.count = 0;
            append(10240, 0);
            append(6144, n * 10240);
            check(4, 128);
        }
    }
    // The GDN producer and the prequantized consumer must agree on the
    // counter layout, even when scratch misses the eight-split plan by a byte.
    for (auto code : {Code::t5, Code::t6}) {
        Sm80Weight w{{2560, 6144, code}, 2048, 128, 1.f, false, {}, data};
        SegTab table;
        CHECK(table.append(w.group(1, 0, 0), {w, matrix(out.data(), 32, 2560)}) == S::Ok);
        const auto bytes = workspace_bytes(table, {Mode::Fast, 8});
        CHECK(bytes == 32u * (6144 + 8) + 32u * 2560 * 8 * 4 + 20 * 4);
        for (unsigned splits : {1u, 8u}) {
            const auto pq = sm80::prequant_plan(table, {data, bytes}, {Mode::Fast, splits});
            CHECK(pq.ok && pq.splits == 8 && pq.num_cnt == 20);
        }
        const auto fallback = sm80::prequant_plan(table, {data, bytes - 1}, {Mode::Fast, 1});
        CHECK(fallback.ok && fallback.splits == 4 && fallback.num_cnt == 40);
    }
    // Verify prequant_plan preserves mid-batch (n=32) split-K and prefill (n=64) single-split.
    for (unsigned n : {16u, 32u, 64u}) {
        std::vector<float> big_out(n * 2560);
        Sm80Weight w{{2560, 6144, Code::plain8}, 2048, 1, 1.f, false, {}, data};
        SegTab table;
        CHECK(table.append(w.group(1, 0, 0), {w, matrix(big_out.data(), n, 2560)}) == S::Ok);
        const uint64_t ws_bytes = 16ULL << 20;
        const auto pq = sm80::prequant_plan(table, {data, ws_bytes}, {Mode::Fast, 1});
        CHECK(pq.ok && pq.x.stride == 6144u && pq.x.rows == n);
        if (n == 32u) {
            CHECK(pq.splits == 4u && pq.split_cnt != nullptr && pq.num_cnt == 40u);
        } else {
            CHECK(pq.splits == 1u && pq.split_cnt == nullptr && pq.num_cnt == 0u);
        }
    }
}

static void groups(const Sm80Weight& w, const Sm80Weight& sibling) {
    static_assert(sizeof(SegTab) < 4096);
    std::vector<float> out(w.layout.rows * 8);
    Segment first{w, matrix(out.data(), 1, w.layout.rows)};
    SegTab table;
    const auto base = w.group(123, 4, 5);
    CHECK(table.append(base, first) == S::Ok);
    for (unsigned i = 0; i < 6; ++i) {
        auto other = base;
        switch (i) {
        case 0: ++other.source_ptr_id; break;
        case 1: ++other.K; break;
        case 2: ++other.rot_in; break;
        case 3: other.sign_in_digest[31] ^= 1; break;
        case 4: ++other.quant_rounding_policy; break;
        case 5: ++other.tp_reduction_domain; break;
        }
        CHECK(other != base && table.append(other, first) == S::Unsupported);
        CHECK(table.count == 1);
    }
    CHECK(sibling.layout.code != w.layout.code && sibling.rot_out != w.rot_out);
    for (unsigned i = 1; i < 8; ++i) {
        first.output.data = out.data() + i * w.layout.rows;
        CHECK(table.append(base, {sibling, first.output}) == S::Ok);
    }
    CHECK(table.append(base, first) == S::Capacity && table.count == 8);
}

static void hadamard(std::vector<float>& y, unsigned block) {
    for (size_t start = 0; start < y.size(); start += block)
        for (unsigned step = 1; step < block; step *= 2)
            for (unsigned i = 0; i < block; i += 2 * step)
                for (unsigned j = 0; j < step; ++j) {
                    auto& a = y[start + i + j];
                    auto& b = y[start + i + j + step];
                    const float v = a;
                    a += b;
                    b = v - b;
                }
}

#ifndef __CUDACC__
// Replay the 8-warp output ownership, including masked pairs and padded stripes.
// Use a scalar unpacked dot as an independent reference for the packed K stages.
static void fq4_fusion() {
    struct SegmentShape { unsigned N; };
    struct Batch { unsigned count; SegmentShape segs[4]; };
    const Batch batch{4, {{131}, {7}, {35}, {67}}};
    constexpr unsigned K = 512;
    std::mt19937 rng(15);
    std::vector<int8_t> x(128 * K);
    std::vector<uint8_t> w(4 * 131 * K / 2);
    for (auto& v : x) v = int(rng() % 255) - 127;
    for (auto& v : w) v = uint8_t(rng());
    auto project = [&](unsigned r, unsigned seg, unsigned c, bool tiled) {
        CHECK(r < 128 && seg < 4 && c < 131);
        const auto* p = w.data() + (seg * 131 + c) * K / 2;
        float y = 0;
        for (unsigned g = 0; g < K / 256; ++g) {
            int dot = 0, sum = 0;
            const unsigned start = g * 256;
            if (tiled) {
                for (unsigned stage = 0; stage < 4; ++stage)
                    for (unsigned j = 0; j < 64; j += 2) {
                        const unsigned i = start + stage * 64 + j;
                        const int a = x[r * K + i], b = x[r * K + i + 1];
                        dot += a * (p[i / 2] & 15) + b * (p[i / 2] >> 4);
                        sum += a + b;
                    }
            } else {
                for (unsigned i = start; i < start + 256; ++i) {
                    const int a = x[r * K + i];
                    dot += a * ((p[i / 2] >> (4 * (i % 2))) & 15);
                    sum += a;
                }
            }
            y = std::fma((1 + c % 5 + g) * 0x1p-10f, std::fma(-7.25f, float(sum), float(dot)), y);
        }
        return quant::from_bf16(quant::to_bf16(y * (1 + r % 7) * 0x1p-6f));
    };
    auto swiglu = [](float g, float u) { return quant::to_bf16((g / (1.f + std::exp(-g))) * u); };
    unsigned stripes = 0;
    for (auto seg : batch.segs) stripes += (seg.N + 31) / 32;
    const unsigned tiles = (stripes + 3) / 4;
    for (unsigned m : {48u, 63u, 64u, 65u, 96u, 127u, 128u}) {
        for (unsigned sms : {108u, 128u}) {
            CHECK(!fq4::fills_imma_wave(m, 52, sms));
            CHECK(fq4::fills_imma_wave(m, 68, sms) == (m > 64));
            CHECK(fq4::fills_imma_wave(512, 52, sms));
        }
        for (bool gu : {false, true}) {
            std::vector<unsigned> seen(m * 4 * 131);
            const unsigned count = gu ? 3 : tiles;
            for (unsigned row = 0; row < m; row += 64)
                for (unsigned tile = 0; tile < count; ++tile)
                    for (unsigned tid = 0; tid < 256; ++tid) {
                        const auto stripe = gu ? fq4::Stripe{0, tile * 64}
                                               : fq4::projection_stripe(batch, tile, tiles, tid / 64);
                        if (stripe.segment == batch.count) continue;
                        const unsigned seg = stripe.segment;
                        for (unsigned i = 0; i < 4; ++i) {
                            const unsigned r = row + (tid / 32 % 2) * 32 + i * 8 + tid % 32 / 4;
                            if (r >= m) continue;
                            for (unsigned j = 0; j < (gu ? 16u : 32u); j += 8)
                                for (unsigned d = 0; d < 2; ++d) {
                                    const unsigned n = tid / 64 * 32 + j + (tid % 4) * 2 + d;
                                    const unsigned c = stripe.base + (gu ? fq4::tile_column<true,false>(n)
                                                                        : fq4::tile_column<false,true>(n));
                                    if (c >= batch.segs[seg].N) continue;
                                    CHECK(++seen[(r * 4 + seg) * 131 + c] == 1);
                                    const float y = project(r, seg, c, true);
                                    if (gu) {
                                        const unsigned u = stripe.base + fq4::tile_column<true,false>(n + 16);
                                        CHECK(swiglu(y, project(r, 1, u, true)) ==
                                              swiglu(project(r, 0, c, false), project(r, 1, c, false)));
                                    } else CHECK(y == project(r, seg, c, false));
                                }
                        }
                    }
            CHECK(std::accumulate(seen.begin(), seen.end(), 0u) == m * (gu ? 131u : 240u));
        }
    }
}

// Compare the fused load and packet butterflies to a materialized FP32
// input consumed by the production host integer_mma / rht_hq implementation.
static void check_fused_rht(std::vector<float> input, std::vector<float> fused, unsigned rot) {
    const unsigned k = input.size();
    Sm80Weight w{{16, k, Code::t4}, rot, 1, 1.f, false, {}, nullptr};
    std::vector<uint8_t> weights(w.bytes());
    w.data = weights.data();
    if (rot > 1)
        for (unsigned i = 0; i < k / 8; ++i) weights[w.in_offset() + i] = uint8_t(i * 17 + 59);
    std::vector<float> out(16);
    SegTab tab;
    CHECK(tab.append(w.group(7, 0, 0), {w, matrix(out.data(), 1, 16)}) == S::Ok);
    const LaunchOptions opt{Mode::Fast, 2};
    std::vector<uint8_t> scratch(workspace_bytes(tab, opt), 0x55);
    const Workspace ws{scratch.data(), scratch.size()};
    auto pq = sm80::prequant_plan(tab, ws, opt);
    CHECK(pq.ok && pq.splits == 2 && pq.num_cnt == 1);
    CHECK(integer_mma(matrix(input.data(), 1, k), tab, ws, opt) == S::Ok);
    CHECK(fused == input);
    if (rot > 1)
        for (unsigned i = 0; i < k; ++i)
            if (weights[w.in_offset() + i / 8] & (1u << (i % 8))) fused[i] = -fused[i];
    hadamard(fused, std::min(rot, 128u));
    for (unsigned step = 32; step < rot / 4; step *= 2)
        for (unsigned t = 0; t < k / 8; ++t)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned i = 4 * (2 * t - (t & (step - 1))) + j;
                const float a = fused[i], b = fused[i + 4 * step];
                fused[i] = a + b;
                fused[i + 4 * step] = a - b;
            }
    float peak = 0;
    for (float v : fused) peak = std::max(peak, std::abs(v));
    CHECK(peak == pq.x.xamax[0]);
    int sum = 0;
    for (unsigned i = 0; i < k; ++i) {
        const int q = peak ? int(std::nearbyint(127.f * fused[i] / peak)) : 0;
        CHECK(pq.x.xq[i] == q);
        sum += q;
    }
    CHECK(pq.x.xsum[0] == sum);
}

static void fitq_fusion() {
    auto bf = [](float x) { return quant::from_bf16(quant::to_bf16(x)); };
    std::mt19937 rng(52);
    auto sample = [&] { return bf((int(rng() % 2001) - 1000) / 201.f); };
    const unsigned k = 19968;
    std::vector<float> gate(k), up(k), input(k), fused(k);
    for (unsigned i = 0; i < k; ++i) {
        gate[i] = sample();
        up[i] = sample();
        input[i] = (gate[i] / (1.f + std::exp(-gate[i]))) * up[i];
    }
    for (unsigned warps : {16u, 24u}) {
        for (unsigned warp = 0; warp < warps; ++warp)
            for (unsigned b = warp; b < k / 512; b += warps)
                for (unsigned i = b * 512; i < (b + 1) * 512; ++i)
                    fused[i] = sm80::rht_swiglu_value(quant::to_bf16(gate[i]), quant::to_bf16(up[i]));
        for (unsigned rot : {1u, 128u, 512u}) check_fused_rht(input, fused, rot);
        std::fill(fused.begin(), fused.end(), 0.f);
    }
    // Match decode_sum_sq's four stripes and two warp reductions.
    auto inverse = [](const std::vector<float>& v, float eps) {
        float s[1024]{};
        for (unsigned i = 0; i < v.size(); ++i) s[i/8] = std::fma(v[i], v[i], s[i/8]);
        for (unsigned i = 0; i < 256; ++i) s[i] = ((s[i] + s[i+256]) + s[i+512]) + s[i+768];
        for (unsigned warp = 0; warp < 8; ++warp)
            for (unsigned d = 16; d; d /= 2)
                for (unsigned i = 0; i < d; ++i) s[warp * 32 + i] += s[warp * 32 + i + d];
        for (unsigned d = 4; d; d /= 2)
            for (unsigned i = 0; i < d; ++i) s[32 * i] += s[32 * (i + d)];
        return 1.f / std::sqrt(s[0] / float(v.size()) + eps);
    };
    for (unsigned h : {4096u, 6656u}) {
        std::vector<float> residual(h), y(h), stage(h);
        const float inv1 = inverse(std::vector<float>(gate.begin(), gate.begin() + h), 1.e-8f);
        for (unsigned i = 0; i < h; ++i) {
            const float post = bf(gate[i] * inv1 * (1.f + up[h + i]));
            residual[i] = bf(up[i] + post);
            stage[i] = bf(up[i] + bf(sm80::centered_value(gate[i], inv1, up[h + i])));
        }
        CHECK(stage == residual);
        const float inv2 = inverse(residual, 1.e-5f);
        for (unsigned i = 0; i < h; ++i) {
            y[i] = residual[i] * inv2 * (1.f + gate[h + i]);
            stage[i] = sm80::centered_value(stage[i], inv2, gate[h + i]);
        }
        for (unsigned rot : {1u, 64u, 128u, 256u, 512u}) check_fused_rht(y, stage, rot);
        if (h == 4096) check_fused_rht(y, stage, h);
    }
    std::cout << "FQ4 multi/SwiGLU tails and FITQ SwiGLU/residual RHT parity passed\n";
}
#endif

static void pipeline(const Tensor& tensor, const Sm80Weight& w, const std::vector<uint8_t>& q,
                     unsigned rows = 4) {
    const auto& src = *tensor.weight;
    const unsigned n = src.rows, k = src.columns;
    std::vector<float> x(k * rows), output(n / 2 * rows);
    std::vector<uint16_t> bf(output.size());
    for (unsigned i = k; i < x.size(); ++i) x[i] = (int(i * 47 % 97) - 48) * 0.0009765625f;
    for (unsigned t = 1; t < rows; ++t) x[(t + 1) * k - 1] = float(t);
    auto input = matrix(x.data(), rows, k);
    SegTab table;
    auto spec = w.group(uintptr_t(x.data()), 0, 1);
    CHECK(table.append(spec, {w, matrix(output.data(), rows, n / 2), true}) == S::Ok);
    CHECK(table.append(spec, {w, matrix(bf.data(), rows, n / 2, Dtype::Bf16), true}) == S::Ok);
    const unsigned stride = 64 * w.layout.k_tiles();
    const LaunchOptions opts{Mode::Fast, std::min(w.layout.k_tiles(), 3u)};
    const size_t need = workspace_bytes(table, opts);
    std::vector<uint8_t> scratch(need);
    CHECK(integer_mma(input, table, {scratch.data(), need - 1}, opts) == S::Capacity);
    CHECK(integer_mma(input, table, {scratch.data(), need}, opts) == S::Ok);
    const auto* maxima = reinterpret_cast<const float*>(scratch.data() + rows * stride);
    const auto* sums = reinterpret_cast<const int32_t*>(maxima + rows);
    const auto* xq = reinterpret_cast<const int8_t*>(scratch.data());
    const bool plain = src.format == QuantFormatId::Plain8;
    const float c = plain ? 128.f : geometry(Code(src.code)).centre;
    const float g = (plain ? 1.f : tensor.unit) /
                    (127.f * std::sqrt(float(src.input_rotation)) * std::sqrt(float(src.output_rotation)));
    CHECK(g == w.g);
    for (unsigned t = 0; t < rows; ++t) {
        std::vector<float> y(k), z(n);
        for (unsigned i = 0; i < k; ++i) y[i] = x[t * k + i] * sign(src.input_signs, i);
        hadamard(y, src.input_rotation);
        float m = 0;
        for (auto a : y) m = std::max(m, std::abs(a));
        CHECK(maxima[t] == m);
        int sum = 0;
        for (unsigned i = 0; i < stride; ++i) {
            int v = m && i < k ? int(std::nearbyint(127.f * y[i] / m)) : 0;
            CHECK(v == xq[t * stride + i]);
            sum += v;
        }
        CHECK(sum == sums[t]);
        for (unsigned r = 0; r < n; ++r) {
            int dot = 0;
            for (unsigned i = 0; i < k; ++i) dot += int(q[r * k + i]) * xq[t * stride + i];
            z[r] = (float(dot) - c * float(sum)) * ((m * g) * scale(src, r));
        }
        hadamard(z, src.output_rotation);
        for (unsigned r = 0; r < n; ++r) z[r] *= sign(src.output_signs, r);
        for (unsigned r = 0; r < n / 2; ++r) {
            const auto expected = z[r] / (1.f + std::exp(-z[r])) * z[r + n / 2];
            CHECK(quant::bits(output[t * n / 2 + r]) == quant::bits(expected));
            CHECK(bf[t * n / 2 + r] == quant::to_bf16(expected));
        }
    }
    const auto fast = output;
    CHECK(integer_mma(input, table, {scratch.data(), need}) == S::Ok);
    CHECK(std::memcmp(output.data(), fast.data(), output.size() * 4) == 0);
}

static void routed(const Container& file, std::span<uint8_t> strip) {
    Prepared a(file, "t4", strip), b(file, "t3p5", strip);
    Prepared da(file, "down_a", strip), db(file, "down_b", strip);
    constexpr unsigned rows = 12, hidden = 144, ff = 160, fanout = 2;
    std::array<ExpertDesc, 3> experts{{{a.w, da.w}, {b.w, db.w}, {a.w, db.w}}};
    std::vector<float> x(rows * hidden), actual(x.size()), ref(x.size());
    std::vector<Selection> selection;
    for (unsigned i = 0; i < x.size(); ++i) x[i] = float(int(i * 57 % 193) - 96) / 256;
    auto input = matrix(x.data(), rows, hidden), output = matrix(actual.data(), rows, hidden);
    ExpertTable table{experts, nullptr, a.w.group(uintptr_t(x.data()), 0, 0)};
    // Populations 12, 9, 3. Gate/up and down have different code order.
    for (unsigned i = 0; i < rows; ++i) {
        selection.push_back({0, 0.375f});
        selection.push_back({i < 9 ? 1u : 2u, 0.625f});
    }
    auto need = routed_bytes(rows, fanout, hidden, ff);
    CHECK(need.l2_prefix + rows * fanout * ff * 4 == need.scratch);
    std::vector<uint8_t> tasks(need.queues), scratch(need.scratch);
    Workspace queues{tasks.data(), tasks.size()}, ws{scratch.data(), scratch.size()};
    CHECK(routed_moe(input, table, selection, output, queues, ws, Mode::Fast) == S::Ok);

    // Compare against serial whole projections for each route independently.
    auto project = [&](const Sm80Weight& w, MatrixView in, MatrixView out, bool gate) {
        SegTab single;
        CHECK(single.append(w.group(uintptr_t(in.data), 0, 0), {w, out, gate}) == S::Ok);
        CHECK(integer_mma(in, single, ws) == S::Ok);
    };
    std::array<float, ff> h;
    std::array<float, hidden> y;
    for (unsigned i = 0; i < selection.size(); ++i) {
        const auto& e = experts[selection[i].expert];
        auto row = i / fanout * hidden;
        project(e.gate_up, matrix(x.data() + row, 1, hidden), matrix(h.data(), 1, ff), true);
        project(e.down, matrix(h.data(), 1, ff), matrix(y.data(), 1, hidden), false);
        for (unsigned c = 0; c < hidden; ++c) ref[row + c] += selection[i].weight * y[c];
    }
    CHECK(std::memcmp(actual.data(), ref.data(), actual.size() * 4) == 0);
    // Remote routes can appear before valid slots and must not read stale partials.
    auto mixed = selection;
    for (unsigned i = 0; i < mixed.size(); ++i)
        mixed[i].expert = i % 2 ? UINT32_MAX : unsigned(experts.size());
    mixed[1] = selection[1];
    CHECK(routed_moe(input, table, mixed, output, queues, ws) == S::Ok);
    const auto& e = experts[mixed[1].expert];
    project(e.gate_up, matrix(x.data(), 1, hidden), matrix(h.data(), 1, ff), true);
    project(e.down, matrix(h.data(), 1, ff), matrix(y.data(), 1, hidden), false);
    for (unsigned c = 0; c < actual.size(); ++c)
        CHECK(actual[c] == (c < hidden ? mixed[1].weight * y[c] : 0.f));
    mixed[1].expert = UINT32_MAX;
    CHECK(routed_moe(input, table, mixed, output, queues, ws) == S::Ok);
    for (auto value : actual) CHECK(value == 0.f);
    --queues.bytes;
    CHECK(routed_moe(input, table, selection, output, queues, ws) == S::Capacity);
    ++queues.bytes;
    experts[1].gate_up.sign_in_digest[5] ^= 1;
    CHECK(routed_moe(input, table, selection, output, queues, ws) == S::Unsupported);
    CHECK(sm80::token_tile(8) == 8 && sm80::token_tile(9) == 16 && sm80::token_tile(23) == 16);
    CHECK(sm80::token_tile(24) == 32 && sm80::token_tile(65) == 64);
}

// The normal C++ build exercises host replay. A CUDA build can run the
// same cases against the device kernels without the host-only file fixtures.
template<class T>
struct ParityBuffer {
#ifdef __CUDACC__
    T* ptr{};
    explicit ParityBuffer(size_t n) { CHECK(cudaMallocManaged(&ptr, n * sizeof(T)) == cudaSuccess); }
    ~ParityBuffer() { CHECK(cudaFree(ptr) == cudaSuccess); }
    T* data() { return ptr; }
#else
    std::vector<T> storage;
    explicit ParityBuffer(size_t n) : storage(n) {}
    T* data() { return storage.data(); }
#endif
};

static void packed_t4_layout() {
    constexpr unsigned words = tile_words(Code::t4), stride = sm80::stride_u32(words);
    static_assert(words == 32 && stride == 36);
    std::mt19937 rng(42);
    uint32_t packets[32 * words], bank[32][stride]{};
    for (auto& word : packets) word = rng();
    for (unsigned i = 0; i < 32 * words / 4; ++i)
        std::memcpy(bank[i % 32] + 4 * (i / 32), packets + 4 * i, 16);
    for (unsigned lane = 0; lane < 32; ++lane) {
        const auto* tile = bank[lane];
        const auto* bytes = reinterpret_cast<const uint8_t*>(tile);
        for (unsigned j = 0; j < 8; ++j) {
            // Same plane order as t4_fragments, including the lane wrap.
            const auto* c = packets + (j / 2 * 32 + lane) * 4 + (j % 2) * 2;
            const auto* f = c + 4 * 32 * 4;
            const unsigned prev = (2 * j + 15) % 16;
            const sm80::TrellisPair<Code::t4> pair{
                packets[(prev / 4 * 32 + lane) * 4 + prev % 4], c[0], c[1], f[0], f[1], 0};
            const auto a = sm80::packed_t4_weights(tile, 2 * j);
            const auto b = sm80::packed_t4_weights(tile, 2 * j + 1);
            const uint32_t dot[]{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            const auto lo = pair.fragment(0), hi = pair.fragment(1);
            const uint32_t mma[]{lo.x, lo.z, hi.x, hi.z, lo.y, lo.w, hi.y, hi.w};
            for (unsigned i = 0; i < 8; ++i) {
                CHECK(dot[i] == mma[i]);
                CHECK(dot[i] == sm80::decode_step<Code::t4>(bytes, 8 * j + i));
            }
        }
    }
}

static void packed_linear_layout() {
    for (unsigned sms : {28u, 84u, 108u, 126u, 128u, 170u}) {
        const unsigned chunks = ceil_div(sms, 3u);
        for (unsigned rows = 1; rows <= 64; ++rows) {
            CHECK(sm80::packed_linear_tile(rows, 312, sms) == (rows > 32 ? 64 : 32));
            CHECK(sm80::packed_linear_tile(rows, 52, sms) == (rows > 32 && 52 >= sms ? 64 : 32));
            CHECK(sm80::packed_linear_tile(rows, sms, sms) == (rows > 32 ? 64 : 32));
            CHECK(sm80::packed_linear_tile(rows, sms - 1, sms) == 32);
            CHECK(sm80::packed_linear_tile(rows, 312, sms, 1, false) == 32);
            CHECK(sm80::packed_linear_tile(rows, 52, sms, 0) == 32);
            CHECK(sm80::packed_linear_tile(rows, sms - 1, sms, 1, false) == 32);
        }
        for (unsigned rows = 65; rows <= 95; ++rows) {
            CHECK(sm80::packed_linear_tile(rows, chunks - 1, sms) == 64);
            CHECK(sm80::packed_linear_tile(rows, chunks, sms) == 64);
            CHECK(sm80::packed_linear_tile(rows, sms, sms) == 128);
            CHECK(sm80::packed_linear_tile(rows, chunks, sms, 0) == 32);
        }
        CHECK(sm80::packed_linear_tile(96, chunks - 1, sms) == 64);
        CHECK(sm80::packed_linear_tile(96, chunks - 1, sms, 1, false) == 32);
        CHECK(sm80::packed_linear_tile(96, chunks, sms) == 64);
    }
    for (unsigned tile : {32u, 64u, 128u}) {
        CHECK(sm80::packed_linear_tile(32, 52, 108, tile) == 32);
        CHECK(sm80::packed_linear_tile(48, 52, 108, tile) == tile);
        CHECK(sm80::packed_linear_tile(512, 52, 108, tile) == 128);
    }
    static_assert(sm80::packed_linear_tile(256, 48, 128) == 128);
    static_assert(sm80::packed_linear_tile(256, 47, 128) == 32);
    static_assert(sm80::packed_linear_tile(80, 68, 108) == 64);
    static_assert(sm80::packed_linear_tile(128, 21, 126) == 64);
    static_assert(sm80::packed_linear_tile(128, 52, 126) == 64);
    static_assert(sm80::packed_linear_tile(129, 21, 126) == 32);
    static_assert(sm80::packed_linear_tile(512, 52, 126) == 128);
    // Check the last full and half chunks against the canonical packet
    // offsets at vocabulary width without allocating an entire logits tensor.
    for (auto code : {Code::t3, Code::t4}) {
        const Sm80Chunk128x64 l{202048, 6656, code};
        CHECK(l.n_tiles() == 1579);
        const unsigned packets = 8 * tile_words(code);
        for (unsigned c : {1577u, 1578u}) {
            const unsigned lanes = l.lanes(c);
            for (unsigned k = 0; k < l.k_tiles(); ++k) {
                const uint64_t base = uint64_t(c) * l.k_tiles() * packets + k * (packets / 32) * lanes;
                for (unsigned i = 0; i < packets; ++i) {
                    const auto addr = 16 * (base + sm80::packed_packet_index(i, lanes));
                    CHECK(addr == l.offset(c, k, i / 32, i % lanes));
                    CHECK(addr + 16 <= l.bytes());
                }
            }
        }
    }
}

static void dense_parity(Code code, unsigned k, unsigned rot_out, unsigned m = 128) {
    const bool compact = m % sm80::M_CTA != 0;
    const bool packed_linear = code == Code::t3 || code == Code::t4;
    const unsigned max_rows = compact && !packed_linear ? 64 : 512;
    Sm80Weight w{{m, k, code}, 512, rot_out, 0x1p-12f, false, {}, nullptr};
    ParityBuffer<uint8_t> packed(w.bytes());
    std::mt19937 rng(13);
    for (size_t i = 0; i < w.bytes(); ++i) packed.data()[i] = uint8_t(rng());
    for (unsigned r = 0; r < m; ++r)
        quant::store16(packed.data() + w.layout.bytes() + 2 * r, 0x3800 + r);
    w.data = packed.data();
    ParityBuffer<float> x(max_rows * k), strict(max_rows * m), fast(max_rows * m);
    for (unsigned i = 0; i < max_rows * k; ++i)
        x.data()[i] = (int(rng() % 257) - 128) * 0x1p-7f;
    for (unsigned n : {1u, 2u, 3u, 4u, 7u, 8u, 16u, 32u, 33u, 48u, 64u, 72u, 80u, 128u, 192u, 256u, 384u, 511u, 512u}) {
        if (n >= 2 && n <= 4 && code != Code::t4) continue;
        if (!packed_linear && n > 32 && n != 64 && n != 128 && n != 512) continue;
#if defined(__CUDACC__) && (!HDLAB_FAST_FMAD || defined(HDLAB_QWEN38_SCALED_TEST))
        if (compact && n > 64) break;
#endif
        if (n > max_rows) break;
        const auto input = matrix(x.data(), n, k);
        SegTab table;
        CHECK(table.append(w.group(uintptr_t(x.data()), 0, 0),
                           {w, matrix(strict.data(), n, m)}) == S::Ok);
        // Exercise unsplit single-token tails and uneven K partitions.
        const unsigned splits = n == 1 && !compact ? 16 : n == 4 ? 3 : n == 7 ? 5 : n == 16 ? 7 : 1;
        LaunchOptions opt{Mode::Fast, splits};
        if (packed_linear && n > 32) opt.linear_sms = n < 96 ? 108 : 1; // Exercise both packed tile sizes.
        const auto need = workspace_bytes(table, opt);
        const auto bytes = packed_linear && n > 32 ? need : std::max(need, uint64_t(n) * (6 * k + 128));
        ParityBuffer<uint8_t> scratch(bytes);
        const Workspace ws{scratch.data(), bytes};
        if (packed_linear && n > 32) {
            CHECK(need == uint64_t(n) * (k + 8));
            CHECK(integer_mma(input, table, {scratch.data(), need - 1}, opt) == S::Capacity);
        }
        std::fill_n(strict.data(), n * m, -1.f);
        std::fill_n(fast.data(), n * m, 1.f);
        CHECK(integer_mma(input, table, ws, {Mode::Strict, 1}) == S::Ok);
        table.segments[0].output.data = fast.data();
        CHECK(integer_mma(input, table, ws, opt) == S::Ok);
#ifdef __CUDACC__
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
        if (splits > 1) {
            // Split cases use one token tile and one counter per chunk.
            for (unsigned c = 1; c <= w.layout.n_tiles(); ++c) {
                const auto offset = workspace_bytes(table, opt) - c * sizeof(uint32_t);
                CHECK(quant::load32(scratch.data() + offset) == 0);
            }
        }
#endif
        CHECK(std::memcmp(strict.data(), fast.data(), n * m * sizeof(float)) == 0);
        if (compact) {
            // Leave a sentinel after the last live half-chunk.
            ParityBuffer<uint16_t> out(n * m + 64);
            std::fill_n(out.data(), n * m + 64, 0xffffu);
            table.segments[0].output = matrix(out.data(), n, m, Dtype::Bf16);
            CHECK(integer_mma(input, table, ws, opt) == S::Ok);
#ifdef __CUDACC__
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
#endif
            for (unsigned i = 0; i < n * m; ++i) CHECK(out.data()[i] == quant::to_bf16(strict.data()[i]));
            for (unsigned i = 0; i < 64; ++i) CHECK(out.data()[n * m + i] == 0xffffu);
        }
    }
}

// Same activation transform, three distinct packet strides and centres.
// The CUDA build also covers a 128-token grid with a partial last CTA.
static void segment_parity(unsigned n, unsigned chunks, unsigned splits, bool mixed,
                           unsigned k = 512, Code first = Code::t5) {
    const unsigned m = chunks * sm80::M_CTA;
    const unsigned count = mixed ? 3u : 1u;
    const unsigned elements = n * m * count;
    ParityBuffer<float> x(n * k), strict(elements), fast(elements);
    std::mt19937 rng(29);
    for (unsigned i = 0; i < n * k; ++i)
        x.data()[i] = (int(rng() % 257) - 128) * 0x1p-7f;
    const auto input = matrix(x.data(), n, k);
    const Code codes[]{first, Code::plain8, Code::t6};
    const size_t stride = size_t(m) * (k + 4);
    ParityBuffer<uint8_t> packed(count * stride);
    SegTab table;
    for (unsigned i = 0; i < count; ++i) {
        auto* data = packed.data() + i * stride;
        Sm80Weight w{{m, k, codes[i]}, 1, 128, 0x1p-12f, false, {}, data};
        CHECK(w.bytes() <= stride);
        for (size_t j = 0; j < w.bytes(); ++j) data[j] = uint8_t(rng());
        for (unsigned r = 0; r < m; ++r)
            quant::store16(data + w.layout.bytes() + 2 * r, 0x3800 + r % 128);
        CHECK(table.append(w.group(uintptr_t(x.data()), 0, 0),
                           {w, matrix(strict.data() + i * n * m, n, m)}) == S::Ok);
    }
    const LaunchOptions opt{Mode::Fast, splits};
    const auto bytes = workspace_bytes(table, opt);
    ParityBuffer<uint8_t> scratch(bytes);
    const Workspace ws{scratch.data(), bytes};
    std::fill_n(strict.data(), elements, -1.f);
    std::fill_n(fast.data(), elements, 1.f);
    CHECK(integer_mma(input, table, ws, {Mode::Strict, 1}) == S::Ok);
    for (unsigned i = 0; i < count; ++i) table.segments[i].output.data = fast.data() + i * n * m;
    CHECK(integer_mma(input, table, ws, opt) == S::Ok);
#ifdef __CUDACC__
    CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
#endif
    CHECK(std::memcmp(strict.data(), fast.data(), elements * sizeof(float)) == 0);
}

[[maybe_unused]] static void host_fixtures(int argc, char** argv);

static void check_prefill_grid() {
    for (unsigned chunks : {1u, 19u, 20u, 96u, 128u}) {
        for (unsigned tiles = 1; tiles <= 39; ++tiles) {
            std::vector<unsigned> seen(chunks * tiles);
            for (unsigned i = 0; i < seen.size(); ++i) {
                const auto pos = sm80::dense_prefill_block(i % chunks, i / chunks, chunks, tiles);
                CHECK(pos.chunk < chunks && pos.tile < tiles);
                CHECK(++seen[pos.tile * chunks + pos.chunk] == 1);
                if (i < chunks * (tiles & ~7u)) {
                    CHECK(pos.chunk == (i / 8u) % chunks);
                    CHECK(pos.tile == (i / chunks & ~7u) + i % 8u);
                }
            }
        }
    }
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) {
#ifndef __CUDACC__
    packed_wave_splits();
#endif
    check_prefill_grid();
    packed_t4_layout();
    packed_linear_layout();
#ifdef __CUDACC__
    CHECK(init_sm80() == S::Ok);
#else
    CHECK(init_sm80() == S::Unsupported);
#endif
    for (auto code : {Code::plain8, Code::t2, Code::t3, Code::t4, Code::t5, Code::t6})
        dense_parity(code, 1024, 64, 192);
    for (auto code : {Code::t3, Code::t4})
        dense_parity(code, 1024, 64);
    segment_parity(7, 1, 1, true);
    segment_parity(15, 2, 3, true);
    static_assert(sm80::dense_tile(32, 3) == 16);  // Mixed streaming.
    segment_parity(32, 1, 2, true);
    for (auto code : {Code::t5, Code::t6})
        for (unsigned n : {25u, 32u}) segment_parity(n, 20, 8, false, 6144, code);
#ifdef __CUDACC__
    static_assert(sm80::dense_tile(31, 3 * 43) == 32);  // Mixed fallback.
    segment_parity(31, 43, 1, true);
    segment_parity(577, 128, 1, false);
    // Exercise a complete swizzled band and a partial row tile in the next band.
    segment_parity(1025, 64, 1, false);
    segment_parity(1921, 36, 1, false, 512, Code::t6);
#endif
    for (auto code : {Code::plain8, Code::t5, Code::t6})
        for (unsigned k : {2560u, 6144u})
            for (unsigned rot : {1u, 128u}) dense_parity(code, k, rot);
#ifndef __CUDACC__
    fq4_fusion();
    fitq_fusion();
    host_fixtures(argc, argv);
#endif
}

static void host_fixtures(int argc, char** argv) {
    CHECK(argc == 2);
    banks();
    mixed_stream_weights();
    small_batch_splits();
    decode_devices(Code::plain8);
    decode_devices(Code::t5);
    decode_devices(Code::t6);
    dense_fragments<Code::t2>();
    dense_fragments<Code::t2p5>();
    dense_fragments<Code::t3>();
    dense_fragments<Code::t3p5>();
    dense_fragments<Code::t4>();
    dense_fragments<Code::t5>();
    dense_fragments<Code::t6>();
    dense_fragments<Code::plain8>();
    auto dir = std::filesystem::path(argv[1]) / "sm80-fixtures";
    std::string hash;
    std::ifstream(dir / "digest") >> hash;
    auto file = Container::open((dir / "matrices.fitq").string(), {hash});
    std::vector<uint8_t> strip(min_strip_bytes);
    rejects([&] { file.sm80_plan("too_wide"); });
    rejects([&] { file.sm80_plan("too_tall"); });
    rejects([&] { file.sm80_plan("plain", {Mode::Strict, 1, max_strip_bytes + 16}); });
    auto fail = [](uint64_t, Bytes) { return false; };
    rejects([&] { file.repack_sm80("plain", strip, fail); });
    rejects([&] { file.repack_sm80("t2", std::span(strip).first(1024), fail); });
    CHECK(sm80::quantize_rne(0.5f, 127.f) == 0 && sm80::quantize_rne(-1.5f, 127.f) == -2);
    for (const auto* key : {"t2","t2p5","t3","t3p5","t4","t5","t6","plain","compact","full","wide","wide8192"}) {
        Prepared p(file, key, strip);
        layout(file, key, p);
        const auto& tensor = file.tensors.at(key);
        auto q = canonical(*tensor.weight);
        parity(p.w, q);
        if (tensor.shape.front() / 2 % tensor.output_rotation == 0) pipeline(tensor, p.w, q);
        // A full 64-row tile and a tail reaching the last four fragments.
        // The 160-column gate also forces the up projection across two chunks.
        if (p.w.layout.code == Code::t4 && p.w.layout.rows == 320)
            pipeline(tensor, p.w, q, 101);
    }
    Prepared fast(file, "t4", strip), other(file, "t2", strip);
    std::vector<uint8_t> arena(fast.w.bytes());
    Workspace allocation{arena.data(), arena.size()};
    const auto bound = file.stage_sm80("t4", strip, allocation, {Mode::Fast});
    CHECK(bound.data == arena.data() && arena == fast.arena);
    --allocation.bytes;
    rejects([&] { file.stage_sm80("t4", strip, allocation, {Mode::Fast}); });
    groups(fast.w, other.w);
    routed(file, strip);
    Prepared large(file, "strips", strip);
    CHECK(large.writes == 2 && large.w.layout.bytes() == 4112 * 4096);
    CHECK(verify_sm80(*file.tensors.at("strips").weight, {large.w.data, large.w.layout.bytes()}));
    std::cout << "SM80 strips, inverse tiles, banks, RHT groups, U4v parity, two-sided SwiGLU and MoE passed\n";
}
