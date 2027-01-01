#include "quant/fitq10/fitq10_sm80.cuh"
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
#include "fitq10_prequant.cuh"
#endif
#include "quant/common/c1_fast.hpp"

namespace hdlab::fitq10 {
// Relax the register cap by one CTA only for tiles that spill with CUDA 13.
HDLAB_HD constexpr unsigned sm120_min_blocks(unsigned blocks, [[maybe_unused]] bool relax = true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
    return relax && blocks > 1 ? blocks - 1 : blocks;
#else
    return blocks;
#endif
}
} // namespace hdlab::fitq10

// Standalone checkpoint builds compile only this FITQ translation unit.
#define HDLAB_FITQ10_IMMA64_IMPL
#include "fitq10_prefill_imma64.cu"
#undef HDLAB_FITQ10_IMMA64_IMPL
#include "quant/fitq10/fitq10_loader.hpp"
#include "quant/common/dispatch.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <iterator>
#if HDLAB_FAST_FMAD
#include <cstdlib>
#endif
#include <stdexcept>

namespace hdlab::fitq10 {
using Status = DispatchStatus;
using F = QuantFormatId;

#if HDLAB_FAST_FMAD
namespace prefill {
bool fwht_interleave() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_FWHT_INTERLEAVE");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

bool h128_half2() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_H128_HALF2");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}

static int dense_128t_env() {
    static const int override_en = [] {
        const char* v = std::getenv("HDLAB_DENSE_128T");
        return v ? (std::strcmp(v, "0") != 0 ? 1 : 0) : -1;
    }();
    return override_en;
}

bool dense_128t_fast() {
    // Strip-mined 4-panel 2x2 IMMA128 reloads weights 4x per 128-row CTA;
    // on GPUs with small L2 (< 24 MiB), prefer single-pass 256-thread IMMA128.
    const int env = dense_128t_env();
    return env >= 0 ? (env != 0) : sm80::decode_large_l2();
}
} // namespace prefill

bool t4_prefill_direct_policy(bool env_ok, bool fwht_ok, bool half2_ok, int dense128_env) {
    return env_ok && fwht_ok && half2_ok && dense128_env != 0;
}

bool t4_prefill_direct() {
    // Match the rollback and rounding policy of the existing 2x2 path,
    // independent of L2 wide-kernel preference so M = 33..511 stays unchanged.
    static const bool env_ok = [] {
        const char* v = std::getenv("HDLAB_T4_PREFILL_DIRECT");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return t4_prefill_direct_policy(env_ok, prefill::fwht_interleave(),
                                    prefill::h128_half2(), prefill::dense_128t_env());
}

bool wide_prefill_direct(Code code) {
    if (!prefill::dense_128t_fast()) return false;
    return code == Code::t2 || code == Code::t3 || (code == Code::t4 && t4_prefill_direct());
}

bool sm80::dense_out_bf16_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_DENSE_OUT_BF16");
        return !v || std::strcmp(v,"0") != 0;
    }();
    return enabled;
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
static bool plain8_128t_fast() {
    static const char* value = std::getenv("HDLAB_PLAIN8_128T");
    return !value || *value != '0';
}
#endif

static unsigned t4_imma64_policy() {
    static const unsigned policy = [] {
        const char* v = std::getenv("HDLAB_T4_IMMA64");
        if (v) {
            if (!std::strcmp(v, "0")) return 0u;
            if (!std::strcmp(v, "32")) return 32u;
            if (!std::strcmp(v, "64")) return 64u;
            if (!std::strcmp(v, "128")) return 128u;
        }
        return 1u;
    }();
    return policy;
}

static bool c1_atomic_sk_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_C1_ATOMIC_SK");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}
#endif

Sm80Weight Container::stage_sm80(std::string_view name, std::span<uint8_t> strip,
                                  Workspace weights, RepackOptions options) const {
    auto* dst = static_cast<uint8_t*>(weights.data);
    if (!dst || uintptr_t(dst) % 16 || weights.bytes < sm80_plan(name, options).bytes())
        throw std::runtime_error("invalid SM80 weight allocation");
    auto result = repack_sm80(name, strip, [&](uint64_t offset, Bytes bytes) {
#ifdef __CUDACC__
        const auto stream = static_cast<cudaStream_t>(weights.stream);
        return cudaMemcpyAsync(dst + offset, bytes.data(), bytes.size(), cudaMemcpyHostToDevice,
                               stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
#else
        std::memcpy(dst + offset, bytes.data(), bytes.size());
        return true;
#endif
    }, options);
    result.data = dst;
    return result;
}

DispatchStatus gemv(MatrixView input, const WeightView& w, MatrixView output, Workspace scratch) {
    if (w.format == F::Plain8) return Linear<F::Plain8>(input, w, output, scratch);
    return Linear<F::FitqPacked>(input, w, output, scratch);
}

static bool valid_weight(const Sm80Weight& w) {
    return valid_sm80(w.layout, w.rot_in, w.rot_out) && w.data && !(uintptr_t(w.data) % 16) &&
           quant::finite(w.g) && w.g > 0 && (!w.has_row_sum || use_u4v(w.layout.code, Mode::Fast, 1));
}

static bool valid_segment(const Segment& s, const SharedRhtGroupSpec& spec) {
    const auto& w = s.weight;
    return valid_weight(w) &&
           spec == w.group(spec.source_ptr_id, spec.quant_rounding_policy, spec.tp_reduction_domain) &&
           quant::detail::matrix(s.output, true) && s.output.columns % w.rot_out == 0 &&
           uint64_t(s.output.columns) * (s.swiglu ? 2 : 1) == w.layout.rows;
}

Status SegTab::append(const SharedRhtGroupSpec& spec, const Segment& next) {
    if (count >= 8) return Status::Capacity;
    if (count && group != spec) return Status::Unsupported;
    if (!valid_segment(next, spec) || (count && next.output.rows != segments[0].output.rows))
        return Status::Invalid;
    group = spec;
    segments[count++] = next;
    return Status::Ok;
}

namespace sm80 {
struct DecodeDevice {
    unsigned sms, l2_bytes, sm_mhz, mem_gbps, arch;

    bool large_l2() const { return l2_bytes >= (24u << 20); }
    bool prefer_reuse() const {
        // At four rows, two INT8 ops per nibble give 16 ops/byte.
        // Compare with a conservative DP4A ridge of 128 ops/SM-cycle.
        return large_l2() || !sm_mhz || !mem_gbps ||
               uint64_t(sms) * sm_mhz * 128 >= 16000ull * mem_gbps;
    }
};

#ifdef __CUDACC__
static DecodeDevice decode_device() {
    // Fixed storage keeps device switches allocation-free after seal.
    // A collision only evicts an entry, it never aliases two devices.
    struct Entry { int ordinal{-1}; DecodeDevice props{}; };
    static thread_local Entry cache[16];
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) return {};
    auto& entry = cache[unsigned(device) % std::size(cache)];
    if (entry.ordinal != device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return {};
        auto attr = [device](cudaDeviceAttr key) {
            int value = 0;
            return cudaDeviceGetAttribute(&value, key, device) == cudaSuccess && value > 0 ? unsigned(value) : 0u;
        };
        const auto bus_bytes = attr(cudaDevAttrGlobalMemoryBusWidth) / 8;
        const auto mem_khz = attr(cudaDevAttrMemoryClockRate);
        const auto gbps = unsigned(2ull * bus_bytes * mem_khz / 1000000);
        const unsigned sms = unsigned(prop.multiProcessorCount);
        const unsigned mhz = attr(cudaDevAttrClockRate) / 1000;
        entry.props = {sms, unsigned(prop.l2CacheSize), mhz ? mhz : 1600u,
                       gbps ? gbps : std::max(256u, sms * 11u), unsigned(prop.major * 10 + prop.minor)};
        entry.ordinal = device;
    }
    return entry.props;
}
#else
static thread_local DecodeDevice host_device{};
static DecodeDevice decode_device() { return host_device; }
void set_test_decode_device(unsigned sms, unsigned l2_bytes, unsigned sm_mhz, unsigned mem_gbps, unsigned arch) {
    host_device = {sms, l2_bytes, sm_mhz, mem_gbps, arch};
}
#endif

unsigned decode_sms() { return decode_device().sms; }
bool decode_large_l2() { return decode_device().large_l2(); }

#if HDLAB_FAST_FMAD
static bool t4_packed_gemv(unsigned sms, unsigned blocks, unsigned rows) {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_T4_PACKED_GEMV");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!sms || !c1_fast() || !enabled) return false;
    // One row cannot reuse weights across queries. For short grids with
    // several rows, prefer IMMA on bandwidth-rich, small-cache devices.
    return rows == 1 || blocks >= sms || decode_device().prefer_reuse();
}
#endif

struct Task {
    uint32_t expert, first, population, token;
    HDLAB_HD RhtRows gather(RhtRows x, const uint32_t* indices, uint32_t fanout) const {
        x.slots = indices + first;
        x.rows = population;
        x.fanout = fanout;
        return x;
    }
};

// Per-projection activation slices. Keep the i8, maximum and sum arrays
// separate so every i8 row stays aligned even for odd token counts.
HDLAB_HD RhtRows projection_rows(RhtRows x, unsigned i) {
    x.xq += i * x.rows * x.stride;
    x.xamax += i * x.rows;
    x.xsum += i * x.rows;
    return x;
}

struct Plan {
    uint64_t rht_bytes{}, partial_bytes{}, total{};
    uint32_t chunks{}, tiles{}, tile{};
    bool packed_direct{}; // Tile 64 also serves generic and unpacked projections.
};

#if HDLAB_FAST_FMAD
static bool wide_dense_grid(unsigned rows, unsigned chunks, Code code = Code::invalid) {
    if (rows < 512u) return false;
    if (code == Code::t2 || code == Code::t3 || code == Code::t4) {
        const unsigned sms = decode_device().sms;
        if (sms) return uint64_t(chunks) * (rows / 128u) >= uint64_t(2u) * sms;
    }
    return uint64_t(chunks) * (rows / 128u) >= (chunks == 20u ? 480u : 512u);
}
#endif

static unsigned linear_tile(const SegTab& table, unsigned chunks, LaunchOptions options) {
    const auto& dst = table.segments[0].output;
    const bool compact = dst.columns % M_CTA != 0;
    if ((!compact && dst.rows > 512) || dst.rows > 65535u * 32u) return 0;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (options.preunpacked_weights) return 0;
#endif
    const auto code = dense_code(table, true);
    if (code != Code::t2 && code != Code::t3 && code != Code::t4) return 0;
    const unsigned alignment = dst.dtype == Dtype::Bf16 ? 8u : 16u;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        if (seg.swiglu || seg.output.dtype != dst.dtype || seg.output.stride_bytes % alignment ||
            uintptr_t(seg.output.data) % alignment) return 0;
    }
    unsigned tile = 32;
#if HDLAB_FAST_FMAD
    tile = packed_linear_tile(dst.rows, chunks, options.linear_sms, t4_imma64_policy(),
                              decode_device().prefer_reuse());
    if (code == Code::t4 && !t4_prefill_direct()) tile = 32;
    if (code == Code::t2 && tile == 64u) tile = 128u;
    if (!compact && !wide_prefill_direct(code) && wide_dense_grid(dst.rows, chunks, code)) return 0;
#else
    (void)chunks;
    (void)options;
#endif
    // Keep the existing wide unpack path available at the prefill boundary.
    return tile == 32 && !compact && dst.rows == 512 ? 0 : tile;
}

static bool plan(const SegTab& table, LaunchOptions options, Plan& p) {
    if (!table.count || table.count > 8 || !options.splits ||
        (options.mode != Mode::Fast && options.mode != Mode::Strict)) return false;
    const auto rows = table.segments[0].output.rows;
    const auto kt = ceil_div(table.group.K, 64);
    if (options.splits > kt || !rows || rows > 65535 * 64) return false;
    p.rht_bytes = uint64_t(rows) * (kt * 64 + 8);
    uint64_t cols = 0;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& s = table.segments[i];
        if (!valid_segment(s, table.group) || s.output.rows != rows) return false;
        p.chunks += ceil_div(s.output.columns, M_CTA);
        cols += s.weight.layout.rows;
    }
    p.tile = dense_tile(rows, p.chunks);
    if (options.linear_sms && rows > 32 && options.mode == Mode::Fast && options.splits == 1) {
        if (const unsigned tile = linear_tile(table, p.chunks, options)) {
            p.tile = tile;
            p.packed_direct = tile == 64 || tile == 128;
        }
    }
    // A single 32-token plane needs eight K splits to retain the 160-CTA
    // grid of the two-plane output projection. Keep at least 8 K tiles/split.
    const auto& seg = table.segments[0];
    const auto code = seg.weight.layout.code;
    if (options.mode == Mode::Fast && rows >= 24 && rows <= 32 && table.count == 1 && p.chunks == 20 &&
        options.splits == 8 && kt >= 64 && (code == Code::t5 || code == Code::t6) &&
        !seg.swiglu && seg.weight.rot_out <= 128 && seg.output.columns == 20 * M_CTA &&
        seg.output.dtype == Dtype::F32 && !(seg.output.stride_bytes % 16) &&
        !(uintptr_t(seg.output.data) % 16))
        p.tile = 32;
    p.tiles = ceil_div(rows, p.tile);
    p.total = p.rht_bytes;
    if (options.splits > 1) {
        const uint64_t cnt_bytes = uint64_t(p.chunks) * p.tiles * 4;
        if (!checked_mul(cols * rows, options.splits * 4, p.partial_bytes) ||
            !checked_add(p.total, p.partial_bytes, p.total) ||
            !checked_add(p.total, cnt_bytes, p.total)) return false;
    }
    return true;
}

#if HDLAB_FAST_FMAD
static WideUnpackKind select_wide_unpack_kind() {
    const bool fast = prefill::fwht_interleave();
    if (fast && prefill::h128_half2() && prefill::dense_128t_fast()) return WideUnpackKind::Imma128_2x2;
    if (fast && prefill::h128_half2()) return WideUnpackKind::Imma128_256tFast;
    return WideUnpackKind::Imma128_256tBase;
}
#endif

bool inspect_plan(const SegTab& table, LaunchOptions options, PlanInfo& info) {
    Plan p{};
    if (!plan(table, options, p)) return false;
    info.tile = p.tile;
    info.packed_direct = p.packed_direct;
    info.total_bytes = p.total;
    const auto code = dense_code(table, true);
    const auto rows = table.segments[0].output.rows;
#if HDLAB_FAST_FMAD
    info.wide_grid = p.tile == 64u && options.splits == 1u && wide_dense_grid(rows, p.chunks, code);
#ifndef HDLAB_QWEN38_SCALED_TEST
    const bool preunpacked = options.preunpacked_weights != nullptr;
#else
    const bool preunpacked = false;
#endif
    info.wide_direct = info.wide_grid && !preunpacked && wide_prefill_direct(code);
    if (p.packed_direct || p.tile == 128u) {
        info.wide_unpack = WideUnpackKind::None;
        const bool use64 = p.packed_direct && p.tile == 64u && (code == Code::t3 || code == Code::t4);
        info.kernel_path = use64 ? "packed_imma64_2x2" : "packed_imma128_2x2";
    } else if (info.wide_direct) {
        info.wide_unpack = WideUnpackKind::None;
        info.kernel_path = "wide_direct_imma128_2x2";
    } else if (info.wide_grid) {
        info.wide_unpack = select_wide_unpack_kind();
        info.kernel_path = info.wide_unpack == WideUnpackKind::Imma128_2x2
            ? "wide_unpack_imma128_2x2"
            : (info.wide_unpack == WideUnpackKind::Imma128_256tFast
                ? "wide_unpack_imma128_256t_fast"
                : "wide_unpack_imma128_256t_base");
    } else {
        info.wide_unpack = WideUnpackKind::None;
        info.kernel_path = "dense_fallback";
    }
#else
    (void)code;
    (void)rows;
    info.wide_grid = false;
    info.wide_direct = false;
    info.wide_unpack = WideUnpackKind::None;
    info.kernel_path = "legacy_fmad_off";
#endif
    return true;
}

unsigned packed_stream_splits(const SegTab& table, unsigned sms, uint64_t bytes) {
    if (!sms) sms = decode_sms();
    if (!sms || !table.count || table.count > 8) return 0;
    const auto code = dense_code(table);
    const auto& first = table.segments[0];
    const auto rows = first.output.rows;
    if (!packed_stream_code(code) || rows > 32) return 0;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        if (seg.swiglu || seg.weight.rot_out > 128 || seg.output.dtype != first.output.dtype)
            return 0;
    }

    Plan p{};
    if (!plan(table, {Mode::Fast, 2}, p) || p.total > bytes) return 1;
    const uint64_t blocks = uint64_t(p.chunks) * p.tiles;
#if HDLAB_FAST_FMAD
    if (code == Code::t4 && rows <= 4 && t4_packed_gemv(sms, p.chunks, rows))
        return small_batch_splits(table, sms, bytes);
#endif
    const unsigned kt = first.weight.layout.k_tiles();
    // Masked split WK=1 uses three CTAs/SM at T>=16 (stream_min_blocks).
    const bool masked = p.tile >= 16 && (first.output.dtype == Dtype::Bf16 || rows % p.tile);
    const uint64_t resident = (masked ? 3ull : 4ull) * sms;
    // T2/T3/T4 keep the same tile and counter count for every split count.
    const uint64_t capacity = (bytes - (p.total - p.partial_bytes)) / (p.partial_bytes / 2);
    const unsigned limit = std::min<uint64_t>({8u, kt / 12u, resident / blocks, capacity});
    const auto dev = decode_device();
    const double mhz = dev.sm_mhz ? dev.sm_mhz : 1600u;
    const double bw = dev.mem_gbps ? dev.mem_gbps : std::max(256u, sms * 11u);
    const unsigned bits = code == Code::t2 ? 2 : code == Code::t3 ? 3 : 4;
    const uint64_t logical_rows = p.partial_bytes / (8ull * rows);
    const double weights = double(logical_rows) * kt * (8 * bits + 2);
    // Approximate 6.5 bytes per active SM-cycle up to peak DRAM bandwidth.
    // Additional row tiles can reuse a cache-resident weight matrix.
    const double s_sat = std::min<double>(sms, bw * 1000 / (6.5 * mhz));
    const double traffic = weights * (weights <= dev.l2_bytes / 2 ? 1 : p.tiles);
    auto eval_ns = [&](unsigned n) {
        const auto grid = blocks * n;
        const unsigned wk = stream_wk(sms, grid, kt / n, p.tile, code);
        const unsigned slots_per_sm = masked ? 3u : 4u;
        const unsigned ctas_per_sm = std::max(1u, slots_per_sm / wk);
        const auto waves_sm = ceil_div(grid, uint64_t(sms) * ctas_per_sm);
        // Latency of a 64-column unpack + IMMA step, in SM clocks.
        const double compute = waves_sm * ceil_div(kt, n * wk) * (240 + 48 * bits) * 1000.0 / mhz;
        const double dram = traffic / bw * std::max(1.0, s_sat / grid);
        const double partial = 2.0 * n * rows * logical_rows * sizeof(float);
        const double join = n == 1 ? 0 : partial / (partial <= dev.l2_bytes ? 2 * bw : bw)
                                           + (3200 + 256 * n) * 1000.0 / mhz;
        return std::max(compute, dram) + join;
    };
    unsigned best = 1;
    double cost = eval_ns(1) * 0.95;
    for (unsigned n = 2; n <= limit; ++n) {
        const double candidate = eval_ns(n);
        if (candidate < cost) {
            cost = candidate;
            best = n;
        }
    }
    return best > 2 && workspace_bytes(table, {Mode::Fast, best}) > bytes ? 1 : best;
}

unsigned small_batch_splits(const SegTab& table, unsigned sms, uint64_t bytes) {
    if (!sms) sms = decode_sms();
    if (!sms) return 1;
    // Two splits give the counter footprint and the cost per additional
    // split. The RHT temporary is dead by the time partials are written.
    Plan p;
    const unsigned kt = ceil_div(table.group.K, 64);
    if (kt < 8 || !plan(table, {Mode::Fast, 2}, p) || p.total > bytes ||
        table.segments[0].output.rows > 16) return 1;
    const unsigned blocks = p.chunks * p.tiles;
    const uint64_t capacity = (bytes - (p.total - p.partial_bytes)) / (p.partial_bytes / 2);
    const auto code = dense_code(table);
#if HDLAB_FAST_FMAD
    // DP4A has no intra-CTA WK groups. Fill one grid across the SMs
    // using only the partial planes that fit the existing lease.
    const auto gemv_rows = table.segments[0].output.rows;
    if (code == Code::t4 && gemv_rows <= 4 && t4_packed_gemv(sms, p.chunks, gemv_rows)) {
        bool gemv = true;
        for (unsigned i = 0; i < table.count; ++i)
            gemv &= !table.segments[i].swiglu && table.segments[i].weight.rot_out <= 128;
        if (gemv) return std::min<uint64_t>({8u, kt / 8u, ceil_div(sms, blocks), capacity});
    }
#endif
    if (code == Code::plain8 || code == Code::t5 || code == Code::t6) {
        // Price a wave at its longest K slice and avoid extra joins on ties.
        const unsigned rows = table.segments[0].output.rows;
        const unsigned min_kt = rows <= 8 ? 8u : 10u;
        const uint64_t resident = (blocks >= sms ? 2ull : 3ull) * sms;
        const unsigned limit = std::min<uint64_t>(
            {8, kt / min_kt, capacity, std::max<uint64_t>(1, resident / blocks)});
        unsigned best = 1;
        uint64_t cost = UINT64_MAX;
        for (unsigned n = 1; n <= limit; ++n) {
            const auto waves = ceil_div(uint64_t(blocks) * n, resident);
            const auto candidate = waves * ceil_div(kt, n);
            if (candidate < cost) {
                cost = candidate;
                best = n;
            }
        }
        return best;
    }
    // Fill a wave without reserving extra partials for already full grids.
    const auto target = ceil_div(sms, blocks);
    return std::min<uint64_t>({8, kt / 2, target, capacity});
}

unsigned decode_splits(const SegTab& table, unsigned sms, uint64_t bytes) {
    if (!sms) sms = decode_sms();
    Plan p;
    const unsigned kt = ceil_div(table.group.K, 64);
    if (!sms || kt < 8 || !plan(table, {Mode::Fast, 2}, p) || p.total > bytes ||
        !p.chunks || p.partial_bytes < 2 || table.segments[0].output.rows > 16)
        return small_batch_splits(table, sms, bytes);
    const auto code = dense_code(table);
    const unsigned rows = table.segments[0].output.rows;
    if (p.tiles == 1 && code != Code::invalid) {
        bool gemv_ok = true;
        for (unsigned i = 0; i < table.count; ++i)
            gemv_ok &= !table.segments[i].swiglu && table.segments[i].weight.rot_out <= 128u;
        const bool wide = kt == 40 && (p.chunks == 96 || p.chunks == 128);
        const bool narrow = p.chunks == 20 && (kt == 48 || kt == 64 || kt == 96);
        if (rows == 16 && gemv_ok && (wide || narrow)) {
            const auto device = decode_device();
            const uint64_t capacity = (bytes - (p.total - p.partial_bytes)) / (p.partial_bytes / 2);
            // WK=2 admits two narrow CTAs/SM. Limit joins on large L2.
            const unsigned narrow_limit = device.large_l2() ? std::min(8u, kt / 10) : kt / 8;
            const unsigned target = narrow ? std::min(narrow_limit, 2u * sms / p.chunks) :
                p.chunks == 96 ? 2u : device.large_l2() ? 1u : std::clamp(4u * sms / p.chunks, 2u, 4u);
            if (target && capacity >= target) return target;
        }
        // Keep the T=8 packed schedule independent of L2 capacity.
        if (rows <= 4 && gemv_ok && (code == Code::t5 || code == Code::t6) &&
            (wide || (narrow && kt >= 64))) {
            const uint64_t capacity = (bytes - (p.total - p.partial_bytes)) / (p.partial_bytes / 2);
            const uint64_t budget = p.chunks == 20 ? sms : 4ull * sms;
            return std::max<uint64_t>(1, std::min<uint64_t>({8, kt / 8, capacity, budget / p.chunks}));
        }
        const bool plain8_k4 = code == Code::plain8 && rows <= 8 && gemv_ok && p.chunks < 256u;
        const bool packed_small = (code == Code::t5 || code == Code::t6) && rows <= 4 && gemv_ok;
        if (plain8_k4 || packed_small) {
            const unsigned blocks = p.chunks;
            const uint64_t capacity = (bytes - (p.total - p.partial_bytes)) / (p.partial_bytes / 2);
            if (plain8_k4) {
                if (blocks >= sms) return 1;
                // 512t (4 K-groups = 16 warps/CTA) saturates HBM at 1 CTA/SM; minimize bottleneck-SM
                // K-group trips = ceil(blocks*n / sms) * ceil(ceil(kt, n), 4) to eliminate 2-CTA wave tails.
                const unsigned min_kt = rows == 1 ? 8u : 12u;
                const uint64_t max_slots = 2ull * sms;
                const unsigned limit = std::min<uint64_t>(
                    {8, kt / min_kt, capacity, std::max<uint64_t>(1, max_slots / blocks)});
                unsigned best = 1;
                uint64_t cost = UINT64_MAX;
                for (unsigned n = 1; n <= limit; ++n) {
                    const auto max_ctas = ceil_div(uint64_t(blocks) * n, sms);
                    const auto candidate = max_ctas * ceil_div(ceil_div(kt, n), 4u);
                    if (candidate < cost) {
                        Plan check{};
                        if (n > 1 && (!plan(table, {Mode::Fast, n}, check) ||
                                      check.tiles != 1 || check.total > bytes))
                            continue;
                        cost = candidate;
                        best = n;
                    }
                }
                return best;
            }
            const uint64_t resident = (rows == 1 ? 4ull : 2ull) * sms;
            const unsigned min_kt = 8u;
            const unsigned limit = std::min<uint64_t>(
                {8, kt / min_kt, capacity, std::max<uint64_t>(1, resident / blocks)});
            unsigned best = 1;
            uint64_t cost = UINT64_MAX;
            for (unsigned n = 1; n <= limit; ++n) {
                const auto waves = ceil_div(uint64_t(blocks) * n, resident);
                const auto candidate = waves * ceil_div(kt, n);
                if (candidate < cost) {
                    Plan check{};
                    if (n > 1 && (!plan(table, {Mode::Fast, n}, check) ||
                                  check.tiles != 1 || check.total > bytes))
                        continue;
                    cost = candidate;
                    best = n;
                }
            }
            return best;
        }
    }
    return small_batch_splits(table, sms, bytes);
}

#ifdef __CUDACC__
// Existing callers can still supply canonical tiles and a multiplier for
// each pre-quantized row. This path never creates a second weight layout.
__global__ __launch_bounds__(128, 4)
void canonical_i8(MatrixView x, StorageView scales, const __grid_constant__ WeightView w, MatrixView out) {
    __shared__ CanonicalTile tile;
    __shared__ float z[8][M_CTA];
    const unsigned lane = threadIdx.x % 32, group = lane / 4, j0 = threadIdx.x / 32 * 2;
    const unsigned base = blockIdx.x * M_CTA, token = blockIdx.y * 8;
    const auto g = geometry(Code(w.code));
    Acc even{}, odd{};
    int sum = 0;
    for (unsigned k = lane % 4 * 16; k < ((w.columns + 63) / 64) * 64; k += 64) {
        const uint8_t* p = nullptr;
        if (base + 16 * group < w.rows && k < w.columns)
            p = static_cast<const uint8_t*>(w.data.data) + (base / 16 + group) * w.data.stride_bytes
                + k / 16 * g.words * 4;
        tile.decode(threadIdx.x, g, p);
#pragma unroll
        for (unsigned f = 0; f < 2; ++f) {
            uint32_t b0 = 0, b1 = 0;
            if (token + group < x.rows && k < x.columns) {
                const auto* b = static_cast<const uint8_t*>(x.data) +
                                (token + group) * x.stride_bytes + k + 8 * f;
                b0 = quant::load32(b);
                b1 = quant::load32(b + 4);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) sum += int8_t(b[i]);
            }
            mma_u8s8(even, tile.fragment(threadIdx.x, 0, f), b0, b1);
            mma_u8s8(odd, tile.fragment(threadIdx.x, 1, f), b0, b1);
        }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
#pragma unroll
    for (unsigned a = 0; a < 2; ++a) {
        const Acc d = a ? odd : even;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned col = out_col(lane, i), local = mrow(j0 + a, group, i / 2);
            const unsigned t = token + col, r = base + local;
            const int sx = __shfl_sync(0xffffffff, sum, col * 4);
            float y = 0;
            if (r < w.rows && t < x.rows) {
                const int dot = i == 0 ? d.x : i == 1 ? d.y : i == 2 ? d.z : d.w;
                const auto* s = static_cast<const uint8_t*>(scales.data) + t * scales.stride_bytes;
                const float m = __fmul_rn(unit(w, g), quant::as_float(quant::load32(s)));
                y = __fmul_rn(__fsub_rn(__int2float_rn(dot), __fmul_rn(g.centre, float(sx))),
                              __fmul_rn(m, scale(w, r)));
            }
            z[col][local] = y;
        }
    }
    smem_h_out(z, w.output_rotation);
    const unsigned r = base + threadIdx.x;
    for (unsigned t = 0; t < 8 && token + t < x.rows && r < w.rows; ++t)
        quant::write_output(out, token + t, r, z[t][threadIdx.x] * sign(w.output_signs, r)
                            / sqrtf(float(w.output_rotation)));
}

// The following MMA launch on the same stream observes all counter stores.
__device__ __forceinline__ void clear_split_counters(uint32_t* split_cnt, uint64_t num_cnt) {
    if (!blockIdx.x && !blockIdx.y)
        for (uint64_t i = threadIdx.x; i < num_cnt; i += 128) split_cnt[i] = 0;
}

#include "fitq10_plain8_gemv.cuh"
#include "fitq10_packed_gemv.cuh"

// Small batches: one CTA per complete rotation. The second launch must
// still use a single scale across all rotations of the same row.
template<unsigned Width>
__global__ __launch_bounds__(Width / 8)
void rht_reg_tile_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                         RhtRows rows, float* rotated, float* partial, const uint32_t* skip) {
    static_assert(Width == 512 || Width == 2048);
    if (skip && *skip) return;
    constexpr unsigned threads = Width / 8;
    __shared__ float4 stage[Width == 512 ? 1 : 3][threads];
    __shared__ float maxima[threads / 32];
    const unsigned row = blockIdx.y, tid = threadIdx.x;
    const unsigned base = blockIdx.x * (Width / 4);
    const unsigned q = base + (tid >> 5) * 64 + (tid & 31);
    const auto* src = reinterpret_cast<const float4*>(static_cast<const uint8_t*>(input.data) +
                                                      size_t(row) * input.stride_bytes);
    const auto* signs = w.data + w.in_offset();
    const float4 a = warp_hadamard_128_full(apply_signs4(__ldg(src + q), signs, q));
    const float4 b = warp_hadamard_128_full(apply_signs4(__ldg(src + q + 32), signs, q + 32));
    float4 lo = add4(a, b), hi = sub4(a, b);
    rht_exchange<1>(lo, hi, stage[0]);
    if constexpr (Width == 2048) {
        rht_exchange<2>(lo, hi, stage[1]);
        rht_exchange<4>(lo, hi, stage[2]);
    }
    auto* dst = reinterpret_cast<float4*>(rotated + size_t(row) * rows.stride) + base;
    dst[tid] = lo;
    dst[tid + threads] = hi;
    const float m = rht_decode_max(fmaxf(amax4(lo), amax4(hi)), maxima, threads / 32);
    if (!tid) {
        partial[row * gridDim.x + blockIdx.x] = m;
        if (!blockIdx.x) rows.xsum[row] = 0;
    }
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
__device__ __forceinline__ void rht_finish_n1(RhtRows x, int sum, float m, int* sums) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned warps = blockDim.x >> 5;
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = __reduce_add_sync(0xffffffffu, lane < warps ? sums[lane] : 0);
        if (!lane) {
            x.xsum[0] = sum;
            x.xamax[0] = m;
        }
    }
}

// One warp per 128 columns, at most three independent rotations per warp.
// The loader includes 1/sqrt(rot_in) in the dequantization scale.
__global__ __launch_bounds__(768, 2)
void rht_reg128_n1_fused_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                                RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float maxima[24];
    __shared__ int sums[24];
    const unsigned tid = threadIdx.x;
    for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;

    const auto* src = static_cast<const float4*>(input.data);
    const auto* signs = w.data + w.in_offset();
    float4 v[3];
    float peak = 0.f;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const unsigned q = tid + j * blockDim.x;
        if (4 * q < input.columns) {
            v[j] = warp_hadamard_128_full(apply_signs4(__ldcs(src + q), signs, q));
            peak = fmaxf(peak, amax4(v[j]));
        }
    }
    const float m = rht_decode_max(peak, maxima, blockDim.x >> 5);
    int sum = 0;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        const unsigned q = tid + j * blockDim.x;
        if (4 * q < input.columns) reinterpret_cast<uint32_t*>(x.xq)[q] = pack_quant4(v[j], m, sum);
    }
    for (unsigned k = input.columns + tid; k < x.stride; k += blockDim.x) x.xq[k] = 0;
    rht_finish_n1(x, sum, m, sums);
}

// Eight warps per rotation. XOR partners stay within each 256-thread
// group, while maxima and integer sums span the entire row.
__global__ __launch_bounds__(768)
void rht_reg2048_n1_fused_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                                 RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float4 stage[3][768];
    __shared__ float maxima[24];
    __shared__ int sums[24];
    const unsigned tid = threadIdx.x;
    for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;

    const unsigned q = (tid >> 5) * 64 + (tid & 31);
    const auto* src = static_cast<const float4*>(input.data);
    const auto* signs = w.data + w.in_offset();
    const float4 a = warp_hadamard_128_full(apply_signs4(__ldcs(src + q), signs, q));
    const float4 b = warp_hadamard_128_full(apply_signs4(__ldcs(src + q + 32), signs, q + 32));
    float4 lo = add4(a, b), hi = sub4(a, b);
    rht_exchange<1>(lo, hi, stage[0]);
    rht_exchange<2>(lo, hi, stage[1]);
    rht_exchange<4>(lo, hi, stage[2]);
    const float m = rht_decode_max(fmaxf(amax4(lo), amax4(hi)), maxima, blockDim.x >> 5);
    int sum = 0;
    auto* dst = reinterpret_cast<uint32_t*>(x.xq) + (tid / 256) * 512 + tid % 256;
    dst[0] = pack_quant4(lo, m, sum);
    dst[256] = pack_quant4(hi, m, sum);
    for (unsigned k = input.columns + tid; k < x.stride; k += blockDim.x) x.xq[k] = 0;
    rht_finish_n1(x, sum, m, sums);
}

// One warp per rotation. Keep both halves of the final butterfly in registers
// until all rotations have contributed to the single row scale.
__global__ __launch_bounds__(512)
void rht_reg512_n1_fused_kernel(MatrixView input, const __grid_constant__ Sm80Weight w,
                                RhtRows x, uint32_t* counters, uint64_t count, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ float maxima[16];
    __shared__ int sums[16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned warps = blockDim.x >> 5, base4 = warp * 128u;
    for (uint64_t i = tid; i < count; i += blockDim.x) counters[i] = 0;

    float4 v0, v1, v2, v3;
    rht_warp512_load<true, true>(input, w, 0, base4, lane, v0, v1, v2, v3);
    const float peak = fmaxf(fmaxf(amax4(v0), amax4(v1)), fmaxf(amax4(v2), amax4(v3)));
    const float m = rht_decode_max(peak, maxima, warps);
    int sum = 0;
    auto* dst = reinterpret_cast<uint32_t*>(x.xq) + base4 + lane;
    dst[0] = pack_quant4(v0, m, sum);
    dst[32] = pack_quant4(v1, m, sum);
    dst[64] = pack_quant4(v2, m, sum);
    dst[96] = pack_quant4(v3, m, sum);
    for (unsigned k = input.columns + tid; k < x.stride; k += blockDim.x) x.xq[k] = 0;

    rht_finish_n1(x, sum, m, sums);
}
#endif

__global__ __launch_bounds__(128, 6)
void rht_hq(MatrixView input, const __grid_constant__ Sm80Weight w, RhtRows rows,
            const ExpertDesc* experts, const Selection* routes,
            uint32_t* split_cnt = nullptr, uint64_t num_cnt = 0, const uint32_t* skip = nullptr) {
    if (skip && *skip) return;
    clear_split_counters(split_cnt, num_cnt);
    __shared__ RhtTile tile;
    if (experts && routes[blockIdx.x].expert == UINT32_MAX) return;
    const auto& weight = experts ? experts[routes[blockIdx.x].expert].down : w;
    rht_whole_row_i8(tile, input, blockIdx.x, weight, rows);
}

// The kernel boundary publishes all tile maxima and the zeroed row sums.
// Cache the butterfly outputs so wide rows never repeat the rotation.
__global__ __launch_bounds__(128, 6)
void rht_rot_amax(MatrixView input, const __grid_constant__ Sm80Weight w, RhtRows rows,
                  unsigned width, float* rotated, float* partial, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ RhtTile tile;
    const unsigned row = blockIdx.y, start = blockIdx.x * width;
    const unsigned len = min(width, input.columns - start);
    rht_window(tile, input, row, w, start, len);
    float m = 0;
    for (unsigned i = threadIdx.x; i < len; i += 128) {
        const float y = tile.at(i);
        rotated[row * rows.stride + start + i] = y;
        m = fmaxf(m, fabsf(y));
    }
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!(threadIdx.x % 32)) tile.maxima[threadIdx.x / 32] = m;
    __syncthreads();
    if (!threadIdx.x) {
        partial[row * gridDim.x + blockIdx.x] =
            fmaxf(fmaxf(tile.maxima[0], tile.maxima[1]), fmaxf(tile.maxima[2], tile.maxima[3]));
        if (!blockIdx.x) rows.xsum[row] = 0;
    }
}

__global__ __launch_bounds__(128)
void rht_quantize(RhtRows rows, unsigned K, const float* rotated,
                  const float* partial, unsigned tiles,
                  uint32_t* split_cnt = nullptr, uint64_t num_cnt = 0, const uint32_t* skip = nullptr) {
    if (skip && *skip) return;
    clear_split_counters(split_cnt, num_cnt);
    const unsigned row = blockIdx.y, lane = threadIdx.x % 32;
    // Replicate the short max reduction per warp to avoid a third launch.
    float m = 0;
    for (unsigned i = lane; i < tiles; i += 32) m = fmaxf(m, partial[row * tiles + i]);
    for (unsigned d = 16; d; d /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
    if (!blockIdx.x && !threadIdx.x) rows.xamax[row] = m;
    int sum = 0;
    for (unsigned i = threadIdx.x; i < quant_window; i += 128) {
        const unsigned k = blockIdx.x * quant_window + i;
        const unsigned off = row * rows.stride + k;
        const int v = k < K ? quantize_rne(rotated[off], m) : 0;
        if (k < rows.stride) rows.xq[off] = int8_t(v);
        sum += v;
    }
    sum = __reduce_add_sync(0xffffffff, sum);
    if (!lane) atomicAdd(rows.xsum + row, sum);
}

// Reuse the register path's exact activation, signs and butterfly order.
__global__ __launch_bounds__(32)
void swiglu_tile_kernel(SwigluInput input, const __grid_constant__ Sm80Weight w,
                        RhtRows x, float* rotated, float* partial) {
    const unsigned row = blockIdx.y, lane = threadIdx.x, base = blockIdx.x * 128;
    float4 a, b, c, d;
    rht_warp512_load<false>(input, w, row, base, lane, a, b, c, d);
    auto* dst = reinterpret_cast<float4*>(rotated + size_t(row) * x.stride) + base + lane;
    dst[0] = a;
    dst[32] = b;
    dst[64] = c;
    dst[96] = d;
    float m = fmaxf(fmaxf(amax4(a), amax4(b)), fmaxf(amax4(c), amax4(d)));
    m = rht_block_max(m, 0, lane, 1, nullptr);
    if (!lane) {
        partial[row * gridDim.x + blockIdx.x] = m;
        if (!blockIdx.x) x.xsum[row] = 0;
    }
}

bool rht_hq_swiglu(cudaStream_t stream, const __nv_bfloat16* gate, const __nv_bfloat16* up,
                   const Sm80Weight& w, const PrequantPlan& plan, float clamp_limit) {
    const unsigned k = w.layout.columns;
    if (!plan.ok || !gate || !up || ((uintptr_t(gate) | uintptr_t(up)) & 7u) ||
        k != plan.x.stride || k <= 8192 || k > 24576 || (k & 511u) || w.rot_in > 512) return false;
    const SwigluInput input{gate, up, k, clamp_limit};
    const unsigned rows = plan.x.rows;
    if (plan.wide_temp && w.rot_in == 512) {
        auto* partial = plan.wide_temp + size_t(rows) * k;
        swiglu_tile_kernel<<<dim3(k / 512, rows), 32, 0, stream>>>(input, w, plan.x, plan.wide_temp, partial);
        rht_quantize<<<dim3(k / quant_window, rows), 128, 0, stream>>>(
            plan.x, k, plan.wide_temp, partial, k / 512, plan.split_cnt, plan.num_cnt);
        return true;
    }
    // Leave registers for the FP32 activation. Two rounds of 24 warps
    // cover the whole wide range without the 32-warp register cap.
    if (rows <= 8 && k >= 24 * 512)
        rht_reg512_wide_kernel<24, SwigluInput><<<rows, 768, 0, stream>>>(
            input, w, plan.x, plan.split_cnt, plan.num_cnt, nullptr);
    else
        rht_reg512_wide_kernel<16, SwigluInput><<<rows, 512, 0, stream>>>(
            input, w, plan.x, plan.split_cnt, plan.num_cnt, nullptr);
    return true;
}

template<bool Swizzled = false>
__device__ __forceinline__ float4 sm80_warp_h_out(const float* row_z, unsigned lane, unsigned rot_out) {
    float4 a = reinterpret_cast<const float4*>(row_z)[Swizzled ? z_group(lane) : lane];
    if (rot_out > 1u) {
        const float t0 = __fadd_rn(a.x, a.y), t1 = __fsub_rn(a.x, a.y);
        const float t2 = __fadd_rn(a.z, a.w), t3 = __fsub_rn(a.z, a.w);
        a = {t0, t1, t2, t3};
    }
    if (rot_out > 2u) {
        const float t0 = __fadd_rn(a.x, a.z), t2 = __fsub_rn(a.x, a.z);
        const float t1 = __fadd_rn(a.y, a.w), t3 = __fsub_rn(a.y, a.w);
        a = {t0, t1, t2, t3};
    }
    if (rot_out == 128u) {
#pragma unroll
        for (unsigned d = 1u; d < 32u; d *= 2u) {
            const bool hi = (lane & d) != 0;
            const float px = __shfl_xor_sync(0xffffffffu, a.x, d);
            const float py = __shfl_xor_sync(0xffffffffu, a.y, d);
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, d);
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, d);
            a.x = hi ? __fsub_rn(px, a.x) : __fadd_rn(a.x, px);
            a.y = hi ? __fsub_rn(py, a.y) : __fadd_rn(a.y, py);
            a.z = hi ? __fsub_rn(pz, a.z) : __fadd_rn(a.z, pz);
            a.w = hi ? __fsub_rn(pw, a.w) : __fadd_rn(a.w, pw);
        }
    } else if (rot_out > 4u) {
        for (unsigned d = 1u; 4u * d < rot_out; d *= 2u) {
            const bool hi = (lane & d) != 0;
            const float px = __shfl_xor_sync(0xffffffffu, a.x, d);
            const float py = __shfl_xor_sync(0xffffffffu, a.y, d);
            const float pz = __shfl_xor_sync(0xffffffffu, a.z, d);
            const float pw = __shfl_xor_sync(0xffffffffu, a.w, d);
            a.x = hi ? __fsub_rn(px, a.x) : __fadd_rn(a.x, px);
            a.y = hi ? __fsub_rn(py, a.y) : __fadd_rn(a.y, py);
            a.z = hi ? __fsub_rn(pz, a.z) : __fadd_rn(a.z, pz);
            a.w = hi ? __fsub_rn(pw, a.w) : __fadd_rn(a.w, pw);
        }
    }
    return a;
}

template<unsigned T>
__device__ __forceinline__ void finish_slice(Stage<T>& s, const Segment& seg,
        Slice part, unsigned pass, unsigned token, unsigned v, RhtRows x) {
    const auto& w = seg.weight;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    constexpr unsigned nwarps = Stage<T>::threads / 32u;
    const unsigned rot_out = w.rot_out;
    const uint8_t* out_signs = rot_out > 1u ? w.data + w.out_offset() : nullptr;
    const unsigned r0 = part.base + (lane << 2);
    const uint8_t sbyte = (out_signs && r0 < w.layout.rows) ? out_signs[(part.base >> 3) + (lane >> 1)] : 0u;
    const unsigned sbits = (sbyte >> ((lane & 1u) << 2)) & 0xfu;
    const bool full_vec = seg.output.dtype == Dtype::F32 && !seg.swiglu &&
                          part.count == M_CTA && part.first == part.base &&
                          !(seg.output.stride_bytes & 15u) && !(uintptr_t(seg.output.data) & 15u);
    __syncthreads();
#pragma unroll
    for (unsigned row = warp; row < 8u; row += nwarps) {
        const unsigned t = token + v * 8u + row;
        if (t < x.rows) {
            float4 val = sm80_warp_h_out(s.z[row], lane, rot_out);
            if (rot_out > 1u) {
                val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
            }
            if (full_vec) {
                const unsigned col = r0 - (pass ? seg.output.columns : 0u);
                auto* dst = static_cast<uint8_t*>(seg.output.data) +
                            uint64_t(x.target(t)) * seg.output.stride_bytes + uint64_t(col) * 4ull;
                *reinterpret_cast<float4*>(dst) = val;
            } else {
                const float ys[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
                for (unsigned q = 0; q < 4u; ++q) {
                    const unsigned r = r0 + q;
                    if (part.contains(r)) {
                        float y = ys[q];
                        if (seg.swiglu) {
                            auto& gate = s.h[v * 8u + row][r - part.first];
                            if (!pass) { gate = y; continue; }
                            y = OptionalSwiGLU{seg.weight.clamp_limit}.combine(gate, y);
                        }
                        quant::write_output(seg.output, x.target(t), r - (pass ? seg.output.columns : 0u), y);
                    }
                }
            }
        }
    }
    __syncthreads();
}

// Split partials are stored in natural row order. U4 partials still
// contain the unsigned bias, which is removed only at the final join.
template<unsigned T>
__device__ __forceinline__ void emit_fragment(Stage<T>& s, const Sm80Weight& w, Slice part,
        unsigned token, RhtRows x, SplitK split, bool u4, unsigned v, unsigned a, Acc val) {
    const unsigned lane = threadIdx.x % 32, g = lane / 4;
    const unsigned j = Stage<T>::groups * (threadIdx.x / 32) + a;
#pragma unroll
    for (unsigned b = 0; b < 2; ++b) {
        const auto local = mrow(j, g, b), r = part.base + local;
        const int lo = b ? val.z : val.x, hi = b ? val.w : val.y;
#pragma unroll
        for (unsigned p = 0; p < 2; ++p) {
            const unsigned col = u4 ? (lane % 4 + 4 * p) : out_col(lane, p);
            const unsigned t = token + 8 * v + col;
            const bool active = t < x.rows && part.contains(r);
            int acc = u4 ? lo + 16 * hi : (p ? hi : lo);
            if (split.splits > 1) {
                if (active)
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t) * w.layout.rows + r] = acc;
            } else {
                if (active && u4) acc = finish_u4v(lo, hi, w.row_sum(r));
                float z = 0;
                if (active) {
                    const unsigned src = x.source(t);
                    z = epi_fitq_rne(acc, x.xsum[src], x.xamax[src], w, r);
                }
                s.z[col][local] = z;
            }
        }
    }
}

// A t6 step advances the 32-bit tail-biting state by exactly one byte.
// Four successive steps share the same two coarse words and two fine words.
template<unsigned P>
__device__ __forceinline__ uint32_t t6_step(uint32_t prev, uint32_t cur, uint32_t fine) {
    constexpr auto g = geometry(Code::t6);
    static_assert(g.L == 32 && g.coarse_bits == 8 && g.fine_bits == 4 && g.nibbles == 3);
    constexpr uint32_t mask = 0x0f0f0f0f;
    const uint32_t state = __funnelshift_lc(cur, prev, 8 * (P + 1));
    const uint32_t a = state * K_FITQ10_0(P);
    const uint32_t coarse = (a & mask) + ((a >> 4) & mask) + ((state * K_FITQ10_1(P)) & mask);
    return coarse * g.sc + ((fine >> (4 * (P % 2))) & mask) * g.delta;
}

// The final wait and CTA barrier retire all copies and reads before z
// is written. Keep h live across SwiGLU passes by shifting Stage forward
// just enough for the three banks to end at or before h.
template<Code C>
struct alignas(16) DenseBanks {
    uint32_t weights[3][32 * stride_u32(tile_words(C))];
    uint32_t x[3][8][16];
};

template<Code C>
HDLAB_HD constexpr size_t dense_prefix() {
    constexpr size_t available = offsetof(Stage<8>, h);
    constexpr size_t need = sizeof(DenseBanks<C>);
    constexpr size_t prefix = need > available ? need - available : 0;
    static_assert(prefix % alignof(Stage<8>) == 0 && prefix + sizeof(Stage<8>) <= 32 * 1024);
    return prefix;
}

// Populated during setup only. Uninitialized callers retain two banks.
template<Code C>
static std::atomic<bool> three_stage_ready{false};

template<Code C, bool ThreeStage, unsigned T>
__device__ __forceinline__ void dense_accumulate(Stage<T>& s, const Sm80Weight& w,
        unsigned block, RhtRows x, unsigned token, unsigned begin, unsigned end,
        Acc (&d)[T / 8][Stage<T>::groups]) {
    constexpr unsigned W = tile_words(C), J = Stage<T>::groups;
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const auto* base = w.data + uint64_t(block) * w.layout.k_tiles() * 32 * W * 4;
    constexpr bool use_3stage = ThreeStage && T == 8 &&
        (C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4 || C == Code::t5 || C == Code::t6);
    static_assert(!ThreeStage || use_3stage);
    extern __shared__ __align__(16) unsigned char storage[];
    auto weights = [&](unsigned k) -> uint32_t* {
        if constexpr (use_3stage) return reinterpret_cast<DenseBanks<C>*>(storage)->weights[k % 3];
        else return s.weights[k % 2];
    };
    auto activation = [&](unsigned k, unsigned row) -> uint32_t* {
        if constexpr (use_3stage) return reinterpret_cast<DenseBanks<C>*>(storage)->x[k % 3][row];
        else return s.x[row] + (k % 2) * 16;
    };
    const uint64_t policy = l2_evict_first_policy();
    auto load = [&](unsigned k) {
        auto* dst = weights(k) + lane * stride_u32(W);
        const auto* src = base + k * (32 * W * 4);
#pragma unroll
        for (unsigned i = tid; i < 32 * W / 4; i += Stage<T>::threads)
            stream16_policy(dst + (i / 32) * 4, src + i * 16, policy);
        if (tid < 4 * T) {
            const unsigned row = token + tid / 4;
            auto* b = activation(k, tid / 4) + (tid % 4) * 4;
            if (row < x.rows) {
                const auto* p = x.xq + uint64_t(row) * x.stride + k * 64 + (tid % 4) * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(uint32_t(__cvta_generic_to_shared(b))), "l"(p) : "memory");
            } else *reinterpret_cast<uint4*>(b) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(begin);
    if constexpr (use_3stage) {
        if (begin + 1 < end) load(begin + 1);
    }
    for (unsigned k = begin; k < end; ++k) {
        if constexpr (use_3stage) {
            if (k + 2 < end) {
                load(k + 2);
                asm volatile("cp.async.wait_group 2;" ::: "memory");
            } else if (k + 1 < end) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        } else if constexpr (T >= 32) {
            // One barrier both publishes k and retires k-1. Issue the
            // next stage before the unrolled MMA work on this one.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 1 < end) load(k + 1);
        } else {
            if (k + 1 < end) {
                load(k + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        const auto* tile = weights(k) + lane * stride_u32(W);
#pragma unroll
        for (unsigned a = 0; a < J; ++a) {
            const unsigned j = J * (tid / 32) + a;
            Frag lo, hi;
            if constexpr (C == Code::plain8) {
                const auto* pair = reinterpret_cast<const uint4*>(tile) + 2 * j;
                const uint4 even = pair[0], odd = pair[1];
                lo = {even.x, odd.x, even.y, odd.y};
                hi = {even.z, odd.z, even.w, odd.w};
            } else if constexpr (C == Code::t2) {
                t2_pair(tile, j).fragments(lo, hi);
            } else if constexpr (C == Code::t3) {
                t3_pair(tile, j).fragments(lo, hi);
            } else if constexpr (C == Code::t4) {
                const auto* wt = weights(k) + lane * stride_u32(W);
                const unsigned packet = j >> 1;
                const auto c = shared_packet(wt + 4u * packet);
                const uint32_t prev = (j & 1u) ? c.y : shared_packet(wt + 4u * ((packet + 3u) & 3u)).w;
                const uint32_t lw = (j & 1u) ? c.z : c.x;
                const uint32_t hw = (j & 1u) ? c.w : c.y;
                const auto f = shared_packet(wt + 4u * (packet + 4u));
                const TrellisPair<Code::t4> pair{prev, lw, hw, (j & 1u) ? f.z : f.x, (j & 1u) ? f.w : f.y, 0u};
                lo = pair.fragment(0);
                hi = pair.fragment(1);
            } else if constexpr (C == Code::t5) {
                // Same tail-biting state and three fine words as routed T5.
                const auto pair = trellis_pair<C>(weights(k), lane, j);
                lo = pair.fragment(0);
                hi = pair.fragment(1);
            } else {
                static_assert(C == Code::t6);
                const auto prev = tile[(2 * j + 15) % 16];
                const auto even = tile[2 * j], odd = tile[2 * j + 1];
                const uint4 fine = reinterpret_cast<const uint4*>(tile + 16)[j];
                lo = {t6_step<0>(prev, even, fine.x), t6_step<0>(even, odd, fine.z),
                      t6_step<1>(prev, even, fine.x), t6_step<1>(even, odd, fine.z)};
                hi = {t6_step<2>(prev, even, fine.y), t6_step<2>(even, odd, fine.w),
                      t6_step<3>(prev, even, fine.y), t6_step<3>(even, odd, fine.w)};
            }
#pragma unroll
            for (unsigned v = 0; v < T / 8; ++v) {
                const uint4 b = reinterpret_cast<const uint4*>(activation(k, 8 * v + lane / 4))[lane % 4];
                mma_u8s8(d[v][a], lo, b.x, b.y);
                mma_u8s8(d[v][a], hi, b.z, b.w);
            }
        }
        if constexpr (T < 32) __syncthreads(); // retire k before reusing its bank
    }
    if constexpr (T >= 32) __syncthreads(); // pending[] aliases the final stage
}

template<unsigned T, bool Dense64 = false, bool Routed = false,
         Code DenseCode = Code::invalid, bool ThreeStage = false>
__device__ __forceinline__ void project_slice(Stage<T>& s, const Segment& seg,
        Slice part, unsigned pass, unsigned token, RhtRows x, SplitK split, Mode mode) {
    constexpr unsigned J = Stage<T>::groups;
    const auto& w = seg.weight;
    const unsigned begin = w.layout.k_tiles() * blockIdx.z / split.splits;
    const unsigned end = w.layout.k_tiles() * (blockIdx.z + 1) / split.splits;
    const bool u4 = DenseCode == Code::invalid && T == 8 && w.has_row_sum && use_u4v(w.layout.code, mode, x.rows);
    Acc d[T / 8][J]{};
    const auto block = part.base / M_CTA;
    if constexpr (DenseCode != Code::invalid) {
        dense_accumulate<DenseCode, ThreeStage>(s, w, block, x, token, begin, end, d);
    } else {
        auto run = [&]<Code C>() {
            if constexpr (T == 8 && (C == Code::t3p5 || C == Code::t4)) {
                if (u4) return accumulate<C, true>(s, w, block, x, token, begin, end, d);
            }
            accumulate<C, false, T, Dense64, Routed>(s, w, block, x, token, begin, end, d);
        };
        switch (w.layout.code) {
        case Code::t2: run.template operator()<Code::t2>(); break;
        case Code::t2p5: run.template operator()<Code::t2p5>(); break;
        case Code::t3: run.template operator()<Code::t3>(); break;
        case Code::t3p5: run.template operator()<Code::t3p5>(); break;
        case Code::t4: run.template operator()<Code::t4>(); break;
        case Code::t5: run.template operator()<Code::t5>(); break;
        case Code::t6: run.template operator()<Code::t6>(); break;
        case Code::plain8: run.template operator()<Code::plain8>(); break;
        default: return;
        }
    }

    // accumulate() has drained cp.async and synchronized the CTA. Retire
    // half the dense 64-row accumulators before computing output addresses.
    constexpr unsigned direct = Dense64 ? 4 : T / 8;
    if constexpr (Dense64) {
        static_assert(T == 64 && J == 1);
#pragma unroll
        for (unsigned v = 0; v < direct; ++v)
            s.pending[v][threadIdx.x] = d[direct + v][0];
    }

#pragma unroll
    for (unsigned v = 0; v < direct; ++v) {
#pragma unroll
        for (unsigned a = 0; a < J; ++a)
            emit_fragment(s, w, part, token, x, split, u4, v, a, d[v][a]);
        if (split.splits == 1) finish_slice(s, seg, part, pass, token, v, x);
    }
    if constexpr (Dense64) {
        // Each thread reads its own fragments. Keep the address math rolled.
#pragma unroll 1
        for (unsigned v = 0; v < direct; ++v) {
            emit_fragment(s, w, part, token, x, split, false, direct + v, 0, s.pending[v][threadIdx.x]);
            if (split.splits == 1) finish_slice(s, seg, part, pass, token, direct + v, x);
        }
    }
}

__global__ void independent_rht(MatrixView input, const __grid_constant__ SegTab table,
                                RhtRows x, uint32_t* counters, unsigned chunks, const uint32_t* skip) {
    if (skip && *skip) return;
    __shared__ RhtTile tile;
    clear_split_counters(counters, counters ? chunks : 0);
    const unsigned i = blockIdx.y;
    rht_whole_row_i8(tile, input, blockIdx.x, table.segments[i].weight, projection_rows(x, i));
}

HDLAB_HD constexpr unsigned mma_min_blocks(unsigned t, Code c, bool three_stage, bool independent) {
    const bool wide = t == 64 && (c == Code::t3 || c == Code::t4);
    const bool packed = (t == 32 || t == 64) && (c == Code::t5 || c == Code::t6);
    const bool sm90_wide = t == 64;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return sm120_min_blocks(t <= 16 ? 4 : 2, (!three_stage && !independent && (wide || packed)) || sm90_wide);
#else
    (void)sm90_wide;
    return sm120_min_blocks(t <= 16 ? 4 : 2, !three_stage && !independent && (wide || packed));
#endif
}

template<unsigned T, Code DenseCode = Code::invalid, bool ThreeStage = false, bool Independent = false>
__global__ __launch_bounds__(Stage<T>::threads, mma_min_blocks(T, DenseCode, ThreeStage, Independent))
void mma_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split, Mode mode, const uint32_t* skip) {
    if (skip && *skip) return;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* stage = storage;
    if constexpr (ThreeStage) stage += dense_prefix<DenseCode>();
    auto& s = *reinterpret_cast<Stage<T>*>(stage);
    // Dense rows are contiguous. Elide the routed index loads and division
    // from prefetch and both epilogues while the MMA accumulators are live.
    x.slots = nullptr;
    unsigned chunk = blockIdx.x, index = 0;
    while (chunk >= ceil_div(table.segments[index].output.columns, M_CTA)) {
        const auto& prior = table.segments[index++];
        chunk -= ceil_div(prior.output.columns, M_CTA);
        if (split.splits > 1)
            split.ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    if constexpr (Independent) x = projection_rows(x, index);
    const unsigned token = blockIdx.y * T;
    for (unsigned pass = 0; pass < passes(seg, chunk); ++pass) {
        // Wait for all reads of pending before the next prefetch reuses
        // weights. Unsplit passes already synchronize in finish_slice().
        if constexpr (T == 64) {
            if (pass && split.splits > 1) __syncthreads();
        }
        project_slice<T, T == 64, false, DenseCode, ThreeStage>(
            s, seg, slice(seg, chunk, pass), pass, token, x, split, mode);
    }
    if (split.splits == 1) return;

    auto* cnt = split.cnt + uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    if (!arrive(cnt, split.splits, s.last)) return;
    const auto& w = seg.weight;
    for (unsigned pass = 0; pass < passes(seg, chunk); ++pass) {
        const auto part = slice(seg, chunk, pass);
#pragma unroll 1
        for (unsigned v = 0; v < T / 8; ++v) {
            for (unsigned i = threadIdx.x; i < 8 * M_CTA; i += Stage<T>::threads) {
                const unsigned r = part.base + i % M_CTA, t = token + v * 8 + i / M_CTA;
                float z = 0;
                if (t < x.rows && part.contains(r)) {
                    int acc = 0;
                    for (unsigned k = 0; k < split.splits; ++k)
                        acc += split.ws[(uint64_t(k) * x.rows + t) * w.layout.rows + r];
                    if constexpr (T == 8 && DenseCode == Code::invalid) {
                        if (w.has_row_sum && use_u4v(w.layout.code, mode, x.rows))
                            acc -= 128 * w.row_sum(r);
                    }
                    z = epi_fitq_rne(acc, x.xsum[t], x.xamax[t], w, r);
                }
                s.z[i / M_CTA][i % M_CTA] = z;
            }
            finish_slice(s, seg, part, pass, token, v, x);
        }
    }
    reset_counter(cnt);
}

// Three-stage dense pipeline for non-SwiGLU F32 projections.
// The 128-token tile trades one resident CTA for twice the reuse per unpack.
template<unsigned T, Code C>
struct alignas(16) DenseFastStage {
    static constexpr unsigned Stages = 3u;
    static constexpr unsigned W = tile_words(C);
    static constexpr unsigned Stride = stride_u32(W);
    int32_t xsum[T];
    float xamax[T];
    uint32_t last;
    union {
        struct {
            uint32_t weights[Stages][32u * Stride];
            uint32_t x[Stages][T][16];
        } pipe;
        struct {
            Acc pending[T >= 64 ? T / 16 : 1][256];
            float z[2][8][132];
        } epi;
    };
};
static_assert(sizeof(DenseFastStage<64, Code::plain8>) <= 40u * 1024u);
static_assert(sizeof(DenseFastStage<64, Code::t6>) <= 34u * 1024u);
static_assert(sizeof(DenseFastStage<64, Code::t5>) <= 31u * 1024u);
static_assert(sizeof(DenseFastStage<32, Code::plain8>) <= 34u * 1024u);
static_assert(sizeof(DenseFastStage<16, Code::plain8>) <= 31u * 1024u);

template<unsigned T, Code C, bool Split>
__global__ __launch_bounds__(Stage<T>::threads,
    T == 128 ? 2 : T <= 16 ? 4 :
    (T == 64 && ((Split && C != Code::plain8) || C == Code::t2 || C == Code::t3 || C == Code::t4)) ? 2 :
    sm120_min_blocks(3, T == 64 && (C == Code::t5 || hdlab::sm90_relax_blocks(2) == 1)))
void dense_fast_kernel(const __grid_constant__ SegTab table, RhtRows x, SplitK split,
                       const uint32_t* skip) {
    if (skip && *skip) return;
    static_assert(T == 16u || T == 32u || T == 64u || (T == 128u && !Split));
    static_assert(C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4 || C == Code::t5 || C == Code::t6);
    static_assert((T == 128u || Stage<T>::threads >= 4u * T) && Stage<64>::groups == 1 && Stage<64>::threads == 256);
    constexpr unsigned Threads = Stage<T>::threads;
    constexpr unsigned J = Stage<T>::groups;
    constexpr unsigned W = tile_words(C), Stride = stride_u32(W);
    constexpr unsigned TotalPkts = 32u * W / 4u;
    constexpr float centre = C == Code::plain8 ? 128.f : geometry(C).centre;

    extern __shared__ __align__(16) unsigned char storage[];
    auto& s = *reinterpret_cast<DenseFastStage<T, C>*>(storage);

    unsigned chunk = blockIdx.x, index = 0u;
    unsigned tile_y = 0u;
    if constexpr (T == 128u) {
        const auto pos = dense_prefill_block(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y);
        chunk = pos.chunk;
        tile_y = pos.tile;
    }
    while (chunk >= table.segments[index].output.columns / M_CTA) {
        const auto& prior = table.segments[index++];
        chunk -= prior.output.columns / M_CTA;
        if constexpr (Split)
            split.ws += uint64_t(prior.weight.layout.rows) * x.rows * split.splits;
    }
    const auto& seg = table.segments[index];
    const auto& w = seg.weight;
    const unsigned token = (T == 128u ? tile_y : blockIdx.y) * T;
    if (token >= x.rows) return;
    const unsigned n_rows = min(T, x.rows - token);

    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3u;
    if (tid < n_rows) {
        s.xsum[tid] = x.xsum[token + tid];
        s.xamax[tid] = x.xamax[token + tid];
    }

    const unsigned k_tiles = w.layout.k_tiles();
    const unsigned begin = Split ? (k_tiles * blockIdx.z / split.splits) : 0u;
    const unsigned end = Split ? (k_tiles * (blockIdx.z + 1u) / split.splits) : k_tiles;
    const uint8_t* w_data = w.data;
    const uint8_t* w_base = w_data + uint64_t(chunk) * 32ull * k_tiles * W * 4ull;
    const unsigned x_row = tid >> 2, x_col4 = (tid & 3u) * 4u;
    const bool x_active = tid < 4u * T && x_row < n_rows;
    const int8_t* x_src = x_active
        ? x.xq + uint64_t(token + x_row) * x.stride + (tid & 3u) * 16u
        : nullptr;

    // Each thread stages a second 16-byte packet for the upper 64 tokens.
    const int8_t* x_upper = T == 128u && x_row + 64u < n_rows
        ? x_src + 64ull * x.stride : nullptr;
    if constexpr (T == 128u) {
        if (!x_upper) {
#pragma unroll
            for (unsigned st = 0; st < 3u; ++st)
                *reinterpret_cast<uint4*>(s.pipe.x[st][x_row + 64u] + x_col4) = make_uint4(0, 0, 0, 0);
        }
    }
    // Pre-zero out-of-bounds activation rows across all 3 stages once outside K-loop.
    if (tid < 4u * T && !x_active) {
#pragma unroll
        for (unsigned st = 0; st < 3u; ++st)
            *reinterpret_cast<uint4*>(s.pipe.x[st][x_row] + x_col4) = make_uint4(0, 0, 0, 0);
    }

    [[maybe_unused]] const uint64_t policy = (T < 64u) ? l2_evict_first_policy() : 0ull;
    // Adjacent wide CTAs reuse this chunk. Avoid stream16's L2 evict-first policy.
    auto load_stage = [&](unsigned st, unsigned k) {
        const auto* w_src = w_base + uint64_t(k) * (32u * W * 4u);
        auto* w_dst = s.pipe.weights[st] + lane * Stride;
        constexpr unsigned FullIters = TotalPkts / Threads;
        constexpr unsigned Rem = TotalPkts % Threads;
        if constexpr (FullIters > 0u) {
#pragma unroll
            for (unsigned it = 0; it < FullIters; ++it) {
                const unsigned idx = it * Threads + tid;
                const unsigned pkt = idx >> 5;
                if constexpr (T < 64u) stream16_policy(w_dst + pkt * 4u, w_src + idx * 16u, policy);
                else if constexpr (T == 128u) cp_async16(w_dst + pkt * 4u, w_src + idx * 16u);
                else stream16(w_dst + pkt * 4u, w_src + idx * 16u);
            }
        }
        if constexpr (Rem > 0u) {
            if (tid < Rem) {
                const unsigned idx = FullIters * Threads + tid;
                const unsigned pkt = idx >> 5;
                if constexpr (T < 64u) stream16_policy(w_dst + pkt * 4u, w_src + idx * 16u, policy);
                else if constexpr (T == 128u) cp_async16(w_dst + pkt * 4u, w_src + idx * 16u);
                else stream16(w_dst + pkt * 4u, w_src + idx * 16u);
            }
        }
        if (x_src) {
            auto* b = s.pipe.x[st][x_row] + x_col4;
            const auto* src = x_src + uint64_t(k) * 64u;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(uint32_t(__cvta_generic_to_shared(b))), "l"(src) : "memory");
        }
        if constexpr (T == 128u) {
            if (x_upper) {
                auto* b = s.pipe.x[st][x_row + 64u] + x_col4;
                const auto* src = x_upper + uint64_t(k) * 64u;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(uint32_t(__cvta_generic_to_shared(b))), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    Acc d[T / 8u][J]{};
    if (begin < end) {
        load_stage(0u, begin);
        if (begin + 1u < end) load_stage(1u, begin + 1u);
        unsigned cur_st = 0u, next_st = 2u;
        for (unsigned k = begin; k < end; ++k) {
            if (k + 1u < end) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 2u < end) load_stage(next_st, k + 2u);

            const auto* bank = s.pipe.weights[cur_st];
            const auto* tile = bank + lane * Stride;
            const auto* x_base = reinterpret_cast<const uint4*>(s.pipe.x[cur_st][g]) + t;
#pragma unroll
            for (unsigned a = 0; a < J; ++a) {
                const unsigned j = J * warp + a;
                // Keep the split fragment loop only for T64. At T128 a single
                // uint4 load feeds both ordered K32 products for each slice.
                if constexpr (T == 64u && C == Code::t6) {
                    const unsigned packet = j >> 1;
                    const auto c = shared_packet(tile + 4u * packet);
                    const uint32_t prev = (j & 1u) ? c.y : shared_packet(tile + 4u * ((packet + 3u) & 3u)).w;
                    const uint32_t even = (j & 1u) ? c.z : c.x;
                    const uint32_t odd = (j & 1u) ? c.w : c.y;
                    const auto fine = shared_packet(tile + 16u + 4u * j);
                    const auto* x2 = reinterpret_cast<const uint2*>(s.pipe.x[cur_st][g]) + 2u * t;
#pragma unroll 1
                    for (unsigned f = 0; f < 2u; ++f) {
                        const Frag wf = f
                            ? Frag{t6_step<2>(prev, even, fine.y), t6_step<2>(even, odd, fine.w),
                                   t6_step<3>(prev, even, fine.y), t6_step<3>(even, odd, fine.w)}
                            : Frag{t6_step<0>(prev, even, fine.x), t6_step<0>(even, odd, fine.z),
                                   t6_step<1>(prev, even, fine.x), t6_step<1>(even, odd, fine.z)};
#pragma unroll
                        for (unsigned v = 0; v < T / 8u; ++v) {
                            const uint2 b = x2[64u * v + f];
                            mma_u8s8(d[v][0], wf, b.x, b.y);
                        }
                    }
                    continue;
                }
                Frag lo, hi;
                if constexpr (C == Code::plain8) {
                    const auto* pair = reinterpret_cast<const uint4*>(tile) + 2u * j;
                    const uint4 even = pair[0], odd = pair[1];
                    lo = {even.x, odd.x, even.y, odd.y};
                    hi = {even.z, odd.z, even.w, odd.w};
                } else if constexpr (C == Code::t2) {
                    t2_pair(tile, j).fragments(lo, hi);
                } else if constexpr (C == Code::t3) {
                    t3_pair(tile, j).fragments(lo, hi);
                } else if constexpr (C == Code::t4) {
                    const unsigned packet = j >> 1;
                    const auto c = shared_packet(tile + 4u * packet);
                    const uint32_t prev = (j & 1u) ? c.y : shared_packet(tile + 4u * ((packet + 3u) & 3u)).w;
                    const uint32_t lw = (j & 1u) ? c.z : c.x;
                    const uint32_t hw = (j & 1u) ? c.w : c.y;
                    const auto f = shared_packet(tile + 4u * (packet + 4u));
                    const TrellisPair<Code::t4> pair{prev, lw, hw, (j & 1u) ? f.z : f.x, (j & 1u) ? f.w : f.y, 0u};
                    lo = pair.fragment(0);
                    hi = pair.fragment(1);
                } else if constexpr (C == Code::t5) {
                    const auto pair = trellis_pair<Code::t5>(bank, lane, j);
                    lo = pair.fragment(0);
                    hi = pair.fragment(1);
                } else {
                    static_assert(C == Code::t6);
                    const unsigned packet = j >> 1;
                    const auto c = shared_packet(tile + 4u * packet);
                    const uint32_t prev = (j & 1u) ? c.y : shared_packet(tile + 4u * ((packet + 3u) & 3u)).w;
                    const uint32_t even = (j & 1u) ? c.z : c.x;
                    const uint32_t odd = (j & 1u) ? c.w : c.y;
                    const auto fine = shared_packet(tile + 16u + 4u * j);
                    lo = {t6_step<0>(prev, even, fine.x), t6_step<0>(even, odd, fine.z),
                          t6_step<1>(prev, even, fine.x), t6_step<1>(even, odd, fine.z)};
                    hi = {t6_step<2>(prev, even, fine.y), t6_step<2>(even, odd, fine.w),
                          t6_step<3>(prev, even, fine.y), t6_step<3>(even, odd, fine.w)};
                }
                if constexpr (T >= 32u) {
#pragma unroll
                    for (unsigned p = 0; p < (T / 16u); ++p) {
                        // Bound the live activation set and skip complete 32-row tail groups.
                        if constexpr (T == 128u && C != Code::plain8) {
                            if (p && !(p & 1u) && 16u * p >= n_rows) break;
                        }
                        const uint4 b0 = x_base[64u * p];
                        const uint4 b1 = x_base[64u * p + 32u];
                        mma_u8s8(d[2u * p][a], lo, b0.x, b0.y);
                        mma_u8s8(d[2u * p + 1u][a], lo, b1.x, b1.y);
                        mma_u8s8(d[2u * p][a], hi, b0.z, b0.w);
                        mma_u8s8(d[2u * p + 1u][a], hi, b1.z, b1.w);
                    }
                } else {
                    const uint4 b0 = x_base[0];
                    const uint4 b1 = x_base[32u];
                    mma_u8s8(d[0][a], lo, b0.x, b0.y);
                    mma_u8s8(d[1][a], lo, b1.x, b1.y);
                    mma_u8s8(d[0][a], hi, b0.z, b0.w);
                    mma_u8s8(d[1][a], hi, b1.z, b1.w);
                }
            }
            cur_st = (cur_st == 2u) ? 0u : cur_st + 1u;
            next_st = (next_st == 2u) ? 0u : next_st + 1u;
        }
    }
    __syncthreads();


    const unsigned w_rows = w.layout.rows;
    const uint64_t scale_base = uint64_t(w_rows) * k_tiles * W;
    const uint64_t out_sign_off = w.out_offset();
    const unsigned rot_out = w.rot_out;
    const float w_g = w.g;
    const uint8_t out_sbyte = rot_out > 1u ? w_data[out_sign_off + ((chunk * M_CTA) >> 3) + (lane >> 1)] : 0u;
    const unsigned sbits = (out_sbyte >> ((lane & 1u) << 2)) & 0xfu;

    if constexpr (Split) {
        const unsigned col0 = out_col(lane, 0u), col1 = out_col(lane, 1u);
#pragma unroll
        for (unsigned v = 0; v < T / 8u; ++v) {
            const unsigned t0 = token + 8u * v + col0;
            const unsigned t1 = token + 8u * v + col1;
#pragma unroll
            for (unsigned a = 0; a < J; ++a) {
                const unsigned j = J * warp + a;
                const unsigned r0 = chunk * M_CTA + mrow(j, g, 0u);
                const unsigned r1 = chunk * M_CTA + mrow(j, g, 1u);
                if (t0 < x.rows) {
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t0) * w_rows + r0] = d[v][a].x;
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t0) * w_rows + r1] = d[v][a].z;
                }
                if (t1 < x.rows) {
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t1) * w_rows + r0] = d[v][a].y;
                    split.ws[(uint64_t(blockIdx.z) * x.rows + t1) * w_rows + r1] = d[v][a].w;
                }
            }
        }
        auto* cnt = split.cnt + uint64_t(blockIdx.y) * gridDim.x + blockIdx.x;
        if (!arrive(cnt, split.splits, s.last)) return;

        constexpr unsigned nwarps = Threads / 32u;
#pragma unroll 1
        for (unsigned v = 0; v < T / 8u; ++v) {
            const unsigned row_base = 8u * v;
            if (row_base >= n_rows) break;
            float* z_buf = &s.epi.z[v & 1u][0][0];
            for (unsigned i = tid; i < 8u * M_CTA; i += Threads) {
                const unsigned local = i & 127u, col = i >> 7;
                const unsigned r_idx = row_base + col;
                float z = 0.f;
                if (r_idx < n_rows) {
                    const unsigned r = chunk * M_CTA + local;
                    int acc_sum = 0;
                    for (unsigned sk = 0; sk < split.splits; ++sk)
                        acc_sum += split.ws[(uint64_t(sk) * x.rows + (token + r_idx)) * w_rows + r];
                    const float csum = __fmul_rn(centre, __int2float_rn(s.xsum[r_idx]));
                    const float gx = __fmul_rn(s.xamax[r_idx], w_g);
                    const float sr = quant::from_fp16(quant::load16(w_data + scale_base + 2ull * r));
                    z = __fmul_rn(__fsub_rn(__int2float_rn(acc_sum), csum), __fmul_rn(gx, sr));
                }
                z_buf[col * 132u + local] = z;
            }
            __syncthreads();
#pragma unroll
            for (unsigned row = warp; row < 8u; row += nwarps) {
                const unsigned r_idx = row_base + row;
                if (r_idx < n_rows) {
                    float4 val = sm80_warp_h_out(z_buf + row * 132u, lane, rot_out);
                    if (rot_out > 1u) {
                        val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                        val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                        val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                        val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                    }
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + r_idx) * seg.output.stride_bytes;
                    if (seg.output.dtype == Dtype::Bf16) {
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
                        uint2 packed{*reinterpret_cast<const uint32_t*>(&b0),
                                     *reinterpret_cast<const uint32_t*>(&b1)};
                        reinterpret_cast<uint2*>(dst)[chunk * 32u + lane] = packed;
                    } else {
                        reinterpret_cast<float4*>(dst)[chunk * 32u + lane] = val;
                    }
                }
            }
        }
        reset_counter(cnt);
        return;
    }

    // Unsplit epilogue: double-buffered z[2] + warp_h_out + STG.128.
    const unsigned col0 = out_col(lane, 0u), col1 = out_col(lane, 1u);
    if constexpr (T >= 64u) {
        const unsigned local0 = mrow(warp, g, 0u), local1 = mrow(warp, g, 1u);
        const float s0 = quant::from_fp16(quant::load16(w_data + scale_base + 2ull * (chunk * M_CTA + local0)));
        const float s1 = quant::from_fp16(quant::load16(w_data + scale_base + 2ull * (chunk * M_CTA + local1)));
#pragma unroll 1
        for (unsigned half = 0; half < 2u; ++half) {
            if (!half) {
#pragma unroll
                for (unsigned u = 0; u < T / 16u; ++u) s.epi.pending[u][tid] = d[u][0];
            } else {
                if (T / 2u >= n_rows) break;
#pragma unroll
                for (unsigned u = 0; u < T / 16u; ++u) s.epi.pending[u][tid] = d[u + T / 16u][0];
            }
#pragma unroll 1
            for (unsigned u = 0; u < T / 16u; ++u) {
                const unsigned v = half * (T / 16u) + u;
                const unsigned row_base = 8u * v;
                if (row_base >= n_rows) break;
                const Acc acc_v = s.epi.pending[u][tid];
                float* z_buf = &s.epi.z[v & 1u][0][0];
                const unsigned r0 = row_base + col0, r1 = row_base + col1;
                float z00 = 0.f, z01 = 0.f, z10 = 0.f, z11 = 0.f;
                if (r0 < n_rows) {
                    const float csum0 = __fmul_rn(centre, __int2float_rn(s.xsum[r0]));
                    const float gx0 = __fmul_rn(s.xamax[r0], w_g);
                    z00 = __fmul_rn(__fsub_rn(__int2float_rn(acc_v.x), csum0), __fmul_rn(gx0, s0));
                    z10 = __fmul_rn(__fsub_rn(__int2float_rn(acc_v.z), csum0), __fmul_rn(gx0, s1));
                }
                if (r1 < n_rows) {
                    const float csum1 = __fmul_rn(centre, __int2float_rn(s.xsum[r1]));
                    const float gx1 = __fmul_rn(s.xamax[r1], w_g);
                    z01 = __fmul_rn(__fsub_rn(__int2float_rn(acc_v.y), csum1), __fmul_rn(gx1, s0));
                    z11 = __fmul_rn(__fsub_rn(__int2float_rn(acc_v.w), csum1), __fmul_rn(gx1, s1));
                }
                if constexpr (T == 128u) {
                    // local1 == local0 + 1. Preserve both values in one aligned store.
                    auto* pairs = reinterpret_cast<float2*>(z_buf);
                    pairs[col0 * 66u + z_pair(local0)] = make_float2(z00, z10);
                    pairs[col1 * 66u + z_pair(local0)] = make_float2(z01, z11);
                } else {
                    z_buf[col0 * 132u + local0] = z00;
                    z_buf[col1 * 132u + local0] = z01;
                    z_buf[col0 * 132u + local1] = z10;
                    z_buf[col1 * 132u + local1] = z11;
                }
                __syncthreads();
                const unsigned r_idx = row_base + warp;
                if (r_idx < n_rows) {
                    float4 val = sm80_warp_h_out<T == 128u>(z_buf + warp * 132u, lane, rot_out);
                    if (rot_out > 1u) {
                        val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                        val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                        val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                        val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                    }
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + r_idx) * seg.output.stride_bytes;
                    if (seg.output.dtype == Dtype::Bf16) {
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
                        uint2 packed{*reinterpret_cast<const uint32_t*>(&b0),
                                     *reinterpret_cast<const uint32_t*>(&b1)};
                        reinterpret_cast<uint2*>(dst)[chunk * 32u + lane] = packed;
                    } else if constexpr (T == 128u) {
                        store_prefill(reinterpret_cast<float4*>(dst) + chunk * 32u + lane, val);
                    } else {
                        reinterpret_cast<float4*>(dst)[chunk * 32u + lane] = val;
                    }
                }
            }
        }
    } else {
        // T == 16 or T == 32
        constexpr unsigned nwarps = Threads / 32u;
        float s0[J], s1[J];
#pragma unroll
        for (unsigned a = 0; a < J; ++a) {
            const unsigned j = J * warp + a;
            s0[a] = quant::from_fp16(quant::load16(w_data + scale_base + 2ull * (chunk * M_CTA + mrow(j, g, 0u))));
            s1[a] = quant::from_fp16(quant::load16(w_data + scale_base + 2ull * (chunk * M_CTA + mrow(j, g, 1u))));
        }
#pragma unroll
        for (unsigned v = 0; v < T / 8u; ++v) {
            const unsigned row_base = 8u * v;
            if (row_base >= n_rows) break;
            float* z_buf = &s.epi.z[v & 1u][0][0];
            const unsigned r0 = row_base + col0, r1 = row_base + col1;
            const bool act0 = r0 < n_rows, act1 = r1 < n_rows;
            const float csum0 = act0 ? __fmul_rn(centre, __int2float_rn(s.xsum[r0])) : 0.f;
            const float gx0 = act0 ? __fmul_rn(s.xamax[r0], w_g) : 0.f;
            const float csum1 = act1 ? __fmul_rn(centre, __int2float_rn(s.xsum[r1])) : 0.f;
            const float gx1 = act1 ? __fmul_rn(s.xamax[r1], w_g) : 0.f;
#pragma unroll
            for (unsigned a = 0; a < J; ++a) {
                const unsigned j = J * warp + a;
                const unsigned local0 = mrow(j, g, 0u), local1 = mrow(j, g, 1u);
                const Acc acc_v = d[v][a];
                z_buf[col0 * 132u + local0] = act0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.x), csum0), __fmul_rn(gx0, s0[a])) : 0.f;
                z_buf[col1 * 132u + local0] = act1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.y), csum1), __fmul_rn(gx1, s0[a])) : 0.f;
                z_buf[col0 * 132u + local1] = act0 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.z), csum0), __fmul_rn(gx0, s1[a])) : 0.f;
                z_buf[col1 * 132u + local1] = act1 ? __fmul_rn(__fsub_rn(__int2float_rn(acc_v.w), csum1), __fmul_rn(gx1, s1[a])) : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (unsigned row = warp; row < 8u; row += nwarps) {
                const unsigned r_idx = row_base + row;
                if (r_idx < n_rows) {
                    float4 val = sm80_warp_h_out(z_buf + row * 132u, lane, rot_out);
                    if (rot_out > 1u) {
                        val.x = __uint_as_float(__float_as_uint(val.x) ^ ((sbits & 1u) << 31));
                        val.y = __uint_as_float(__float_as_uint(val.y) ^ (((sbits >> 1) & 1u) << 31));
                        val.z = __uint_as_float(__float_as_uint(val.z) ^ (((sbits >> 2) & 1u) << 31));
                        val.w = __uint_as_float(__float_as_uint(val.w) ^ (((sbits >> 3) & 1u) << 31));
                    }
                    auto* dst = static_cast<uint8_t*>(seg.output.data) +
                                uint64_t(token + r_idx) * seg.output.stride_bytes;
                    if (seg.output.dtype == Dtype::Bf16) {
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(val.x, val.y);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(val.z, val.w);
                        uint2 packed{*reinterpret_cast<const uint32_t*>(&b0),
                                     *reinterpret_cast<const uint32_t*>(&b1)};
                        reinterpret_cast<uint2*>(dst)[chunk * 32u + lane] = packed;
                    } else {
                        reinterpret_cast<float4*>(dst)[chunk * 32u + lane] = val;
                    }
                }
            }
        }
    }
}

#include "fitq10_prefill_u8_imma.cuh"
#include "fitq10_stream_imma.cuh"

template<unsigned T>
__global__ __launch_bounds__(Stage<T>::threads, T <= 16 ? 4 : 2)
void routed_kernel(const ExpertDesc* experts, const Task* tasks, const uint32_t* indices,
                   RhtRows rows, MatrixView out, uint32_t fanout, bool gu, Mode mode) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto& s = *reinterpret_cast<Stage<T>*>(storage);
    const auto task = tasks[blockIdx.y];
    const auto& expert = experts[task.expert];
    const Segment seg{gu ? expert.gate_up : expert.down, out, gu};
    const auto x = task.gather(rows, indices, gu ? fanout : 1);
    const auto chunk = blockIdx.x;
    for (unsigned pass = 0; pass < passes(seg, chunk); ++pass)
        project_slice<T, false, T == 32>(s, seg, slice(seg, chunk, pass), pass,
                                         task.token, x, {nullptr, nullptr, 1}, mode);
}
#else
// Allocation-free CPU replay of the stored basis, including both padded
// dimensions and the same signed correction at the Split-K join.
static void transform(float* y, unsigned n, unsigned rotation) {
    for (unsigned step = 1; step < rotation; step *= 2)
        for (unsigned i = 0; i < n; ++i)
            if (!(i & step)) {
                const auto a = y[i], b = y[i + step];
                y[i] = quant::add(a, b);
                y[i + step] = quant::add(a, -b);
            }
}

static void rht_hq(MatrixView input, const Sm80Weight& shared, RhtRows x,
                   const ExpertDesc* experts = nullptr, const Selection* routes = nullptr) {
    float y[8192];
    for (unsigned t = 0; t < x.rows; ++t) {
        if (experts && routes[t].expert == UINT32_MAX) continue;
        const auto& w = experts ? experts[routes[t].expert].down : shared;
        auto* q = x.xq + uint64_t(t) * x.stride;
        float m = 0;
        int sum = 0;
        const unsigned win = w.rot_in == 8192u ? 8192u : 4096u;
        for (unsigned pass = 0; pass < 2; ++pass)
            for (unsigned start = 0; start < input.columns; start += win) {
                const unsigned len = std::min(win, input.columns - start);
                for (unsigned i = 0; i < len; ++i) {
                    const auto a = quant::input_at(input, t, start + i);
                    y[i] = w.rot_in == 1 ? a : fneg_if(a, w.data + w.in_offset(), start + i);
                }
                transform(y, len, w.rot_in);
                for (unsigned i = 0; i < len; ++i) {
                    if (!pass) m = std::max(m, std::abs(y[i]));
                    else sum += (q[start + i] = int8_t(quantize_rne(y[i], m)));
                }
            }
        std::fill(q + input.columns, q + x.stride, 0);
        x.xamax[t] = m;
        x.xsum[t] = sum;
    }
}

static void replay(const Segment& seg, RhtRows x, LaunchOptions options,
                   unsigned begin = 0, unsigned end = UINT32_MAX) {
    const auto& w = seg.weight;
    float y[M_CTA], gate[M_CTA];
    for (unsigned t = begin; t < std::min(x.rows, end); ++t) {
        const unsigned src = x.source(t);
        const auto* q = x.xq + uint64_t(src) * x.stride;
        for (unsigned chunk = 0; chunk < ceil_div(seg.output.columns, M_CTA); ++chunk)
            for (unsigned pass = 0; pass < passes(seg, chunk); ++pass) {
                const auto part = slice(seg, chunk, pass);
                for (unsigned i = 0; i < M_CTA; ++i) {
                    const unsigned local = mrow(i / 16, (i / 2) % 8, i % 2), r = part.base + local;
                    y[local] = part.contains(r) ? epi_fitq_rne(
                        host_dot(w, q, r, x.rows, options.mode, options.splits),
                        x.xsum[src], x.xamax[src], w, r) : 0;
                }
                transform(y, M_CTA, w.rot_out);
                for (unsigned i = 0; i < M_CTA; ++i) {
                    const unsigned r = part.base + i;
                    if (!part.contains(r)) continue;
                    float z = w.rot_out == 1 ? y[i] : fneg_if(y[i], w.data + w.out_offset(), r);
                    if (seg.swiglu) {
                        if (!pass) { gate[r - part.first] = z; continue; }
                        z = OptionalSwiGLU{seg.weight.clamp_limit}.combine(gate[r - part.first], z);
                    }
                    quant::write_output(seg.output, x.target(t), r - (pass ? seg.output.columns : 0), z);
                }
            }
    }
}
#endif
} // namespace sm80

Status integer_mma(MatrixView x, StorageView scales, const WeightView& w,
                   MatrixView out, [[maybe_unused]] Workspace scratch, Mma mode) {
    if (w.format != F::FitqPacked || !valid_view(w) || x.columns != w.columns ||
        x.dtype != Dtype::I8 || !quant::valid_storage({x.data, x.bytes, x.stride_bytes, x.alignment,
            x.dtype}, x.rows, x.columns) || scales.dtype != Dtype::F32 ||
        !quant::valid_storage(scales, x.rows, 4) || !quant::detail::matrix(out, true) ||
        out.rows != x.rows || out.columns != w.rows || x.data == out.data ||
        (mode != Mma::U8S8 && mode != Mma::U4U4)) return Status::Invalid;
    if (w.columns > 65535 || w.output_rotation > 128 || x.rows > 65535 * 8) return Status::Unsupported;
#ifdef __CUDACC__
    const dim3 grid(ceil_div(w.rows, 128), ceil_div(x.rows, 8));
    sm80::canonical_i8<<<grid, 128, 0, static_cast<cudaStream_t>(scratch.stream)>>>(x, scales, w, out);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
#else
    return Status::Unsupported;
#endif
}

namespace sm80 {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
static unsigned plain8_128t_splits(unsigned chunks, unsigned tiles) {
    if (!chunks || chunks >= 128 || !plain8_128t_fast() || !c1_atomic_sk_fast()) return 0;
    if (chunks < 64) return tiles >= 48 ? std::min(12u, tiles / 4u) : 0;
    return tiles >= 24 && c1_fast() ? 3u : 0u;
}
#endif

// Keep prequantized and ordinary projections on the same scratch layout.
static void resolve_mid_batch_splits(const SegTab& table, LaunchOptions& options,
                                     uint64_t scratch_bytes, Plan& p) {
    const unsigned rows = table.segments[0].output.rows;
    // Compact streams use the requested split count and natural row pitch.
    if (table.count == 1 && table.segments[0].weight.layout.rows % M_CTA == M_CTA / 2) return;
    const auto code = options.mode == Mode::Fast ? dense_code(table) : Code::invalid;
#if HDLAB_FAST_FMAD
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (rows == 1 && code == Code::plain8) {
        const unsigned target = plain8_128t_splits(p.chunks, ceil_div(table.group.K,64));
        if (target && (p.chunks >= 64 || options.splits > 1) && options.splits < target) {
            for (unsigned i = 0; i < table.count; ++i) {
                const auto& seg = table.segments[i];
                if (seg.swiglu || seg.weight.rot_out > 128 || seg.output.columns % M_CTA ||
                    seg.output.dtype == Dtype::Bf16) return;
            }
            Plan candidate;
            if (plan(table, {Mode::Fast, target}, candidate) && candidate.total <= scratch_bytes) {
                options.splits = target;
                p = candidate;
            }
            return;
        }
    }
#endif
    // Partial storage scales with actual rows, not the padded MMA tile.
    // Resolve before RHT so fused and ordinary producers clear the same counters.
    if (rows == 1 && code == Code::plain8 && p.chunks && p.chunks < 64 &&
        options.splits > 1 && options.splits < 12 && ceil_div(table.group.K, 64) >= 48 &&
        c1_atomic_sk_fast()) {
        for (unsigned i = 0; i < table.count; ++i) {
            const auto& seg = table.segments[i];
            if (seg.swiglu || seg.weight.rot_out > 128 || seg.output.columns % M_CTA) return;
        }
        Plan candidate;
        if (plan(table, {Mode::Fast, 12}, candidate) && candidate.total <= scratch_bytes) {
            options.splits = 12;
            p = candidate;
        }
        return;
    }
#endif
    if (options.mode != Mode::Fast || options.splits != 1 || table.segments[0].output.dtype == Dtype::Bf16 ||
        rows < (code == Code::invalid ? 16u : 17u) || rows > 32) return;
    const auto device = decode_device();
    if (!device.sms) return;
    if (packed_stream_code(code)) {
        const unsigned n = packed_stream_splits(table, device.sms, scratch_bytes);
        if (n) {
            Plan candidate{};
            if (n > 1 && plan(table, {options.mode, n}, candidate)) {
                options.splits = n;
                p = candidate;
            }
            return;
        }
    }
    if (rows == 32 && code != Code::invalid &&
        table.group.K == 2560 && (p.chunks == 96 || p.chunks == 128)) {
        for (unsigned i = 0; i < table.count; ++i) {
            const auto& seg = table.segments[i];
            if (seg.swiglu || seg.weight.rot_out > 128 || seg.output.columns != seg.weight.layout.rows ||
                seg.output.dtype != Dtype::F32 || seg.output.stride_bytes % 16 || uintptr_t(seg.output.data) % 16)
                return;
        }
        // Round to the nearest wave to tolerate a short tail.
        const unsigned target = p.chunks == 128 ?
            std::clamp((4u * device.sms + p.chunks / 2) / p.chunks, 2u, 4u) : 2u;
        Plan candidate{};
        if (plan(table, {options.mode, target}, candidate) && candidate.total <= scratch_bytes) {
            options.splits = target;
            p = candidate;
        }
        return;
    }
    if (p.chunks * p.tiles < device.sms) {
        // Only borrow existing scratch. If eight splits don't fit, keep
        // the normal T=16 planner, including its exact-fit fallback.
        if (rows >= 24 && p.chunks == 20) {
            Plan wide{};
            if (plan(table, {options.mode, 8}, wide) && wide.tile == 32 && wide.total <= scratch_bytes) {
                options.splits = 8;
                p = wide;
                return;
            }
        }
        const auto& w = table.segments[0].weight;
        const unsigned blocks = p.chunks * p.tiles;
        const unsigned target = std::min({8u, w.layout.k_tiles() / 2, unsigned(ceil_div(device.sms, blocks))});
        for (unsigned splits = target; splits > 1; --splits) {
            Plan candidate{};
            if (!plan(table, {options.mode, splits}, candidate) || candidate.total > scratch_bytes)
                continue;
            options.splits = splits;
            p = candidate;
            break;
        }
    }
}

static PrequantPlan layout_workspace(const SegTab& table, const Plan& p, void* data, unsigned splits) {
    const auto& w = table.segments[0].weight;
    const unsigned rows = table.segments[0].output.rows;
    const unsigned stride = w.layout.k_tiles() * 64;
    auto* q = static_cast<int8_t*>(data);
    auto* maxima = reinterpret_cast<float*>(q + uint64_t(rows) * stride);
    RhtRows x{q, maxima, reinterpret_cast<int32_t*>(maxima + rows), stride, rows};
    auto* ws = q + p.rht_bytes;
    auto* split_cnt = splits > 1 ? reinterpret_cast<uint32_t*>(ws + p.partial_bytes) : nullptr;
    const uint64_t num_cnt = split_cnt ? uint64_t(p.chunks) * p.tiles : 0;
#if HDLAB_FAST_FMAD
    // The lease may be dirty on every replay. Extend the producer's counter
    // clear backwards into the final partial plane, including fused RHT.
    const uint64_t sums = uint64_t(p.chunks) * M_CTA;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    unsigned planes = p.chunks && p.chunks < 64 && stride / 64 >= 48 ? 12u : 0u;
    if (!planes) planes = plain8_128t_splits(p.chunks, stride / 64);
    if (split_cnt && rows == 1 && p.tiles == 1 && planes &&
        dense_code(table) == Code::plain8 && c1_atomic_sk_fast() &&
        p.partial_bytes >= planes * sums * sizeof(int)) {
#else
    if (split_cnt && rows == 1 && p.tiles == 1 && p.chunks && p.chunks < 64 &&
        stride / 64 >= 48 && dense_code(table) == Code::plain8 && c1_atomic_sk_fast() &&
        p.partial_bytes >= 12 * sums * sizeof(int)) {
#endif
#if defined(__CUDACC__) && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (prefill::plain8_atomic_evict())
            return {x, split_cnt - sums, num_cnt + sums, splits, true};
#else
        const char* v = std::getenv("HDLAB_PLAIN8_ATOMIC_EVICT");
        if (!v || *v != '0') return {x, split_cnt - sums, num_cnt + sums, splits, true};
#endif
    }
#endif
    return {x, split_cnt, num_cnt, splits, true};
}

PrequantPlan prequant_plan(const SegTab& table, Workspace scratch, LaunchOptions options) {
    Plan p;
    if (!plan(table, options, p) || !scratch.data || scratch.bytes < p.total ||
        uintptr_t(scratch.data) % 16) return {};
    resolve_mid_batch_splits(table, options, scratch.bytes, p);
    auto result = layout_workspace(table, p, scratch.data, options.splits);
    const auto k = result.x.stride;
    const auto rows = result.x.rows;
    const uint64_t tail = (p.total + 15ull) & ~15ull;
    const uint64_t temp = uint64_t(rows) * (k + k / 512) * sizeof(float);
    if (options.mode == Mode::Fast && table.segments[0].weight.rot_in == 512 &&
        k <= 24576 && tail <= scratch.bytes && temp <= scratch.bytes - tail) {
        const auto dev = decode_device();
        if (wide_rht(rows, k, dev.sms, dev.l2_bytes, temp))
            result.wide_temp = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch.data) + tail);
    }
    return result;
}
} // namespace sm80

uint64_t workspace_bytes(const SegTab& table, LaunchOptions options) {
    sm80::Plan p;
    return sm80::plan(table, options, p) ? p.total : UINT64_MAX;
}

#if HDLAB_FAST_FMAD
#ifdef __CUDACC__
static bool rht512_pair() {
    static const bool pair512 = [] {
        const char* v = std::getenv("HDLAB_RHT512_PAIR");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return pair512;
}

#endif
using sm80::wide_dense_grid;

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
uint64_t sm80::dense_unpack_bytes(const SegTab& table) {
    Plan p{};
    if (!plan(table,{Mode::Fast,1},p) || p.tile != 64 ||
        !wide_dense_grid(table.segments[0].output.rows,p.chunks,dense_code(table))) return 0;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        if (seg.swiglu || seg.output.columns % M_CTA || seg.output.columns != seg.weight.layout.rows)
            return 0;
    }
    return uint64_t(p.chunks)*M_CTA*ceil_div(table.group.K,64)*64;
}

Status sm80::unpack_dense_async(const SegTab& table, void* dst, uint64_t bytes, cudaStream_t stream) {
    const uint64_t need = dense_unpack_bytes(table);
    if (!need) return Status::Unsupported;
    if (!dst || (uintptr_t(dst)&127u)) return Status::Invalid;
    if (bytes < need) return Status::Capacity;
    const unsigned kt = ceil_div(table.group.K,64);
    const unsigned chunks = need / (uint64_t(M_CTA)*kt*64);
    unpack_dense_u8_kernel<<<dim3(chunks,ceil_div(kt,2u)),256,0,stream>>>(
        table,static_cast<uint4*>(dst),nullptr,kt);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
}
#endif

bool sm80::dense_bf16_fits(const SegTab& table, Workspace scratch) {
    Plan p{};
    if (!scratch.data || !plan(table,{Mode::Fast,1},p) || p.tile != 64 ||
        !wide_dense_grid(table.segments[0].output.rows,p.chunks,dense_code(table)) || scratch.bytes < p.total) return false;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto& seg = table.segments[i];
        const auto& dst = seg.output;
        if (seg.swiglu || dst.dtype != Dtype::Bf16 || dst.columns % M_CTA ||
            dst.stride_bytes < 2ull*dst.columns || (dst.stride_bytes & 7u) ||
            (uintptr_t(dst.data) & 7u)) return false;
    }
    const auto pad = (-(uintptr_t(scratch.data)+p.total)) & 127u;
    return scratch.bytes-p.total >= pad+uint64_t(p.chunks)*M_CTA*ceil_div(table.group.K,64)*64;
}
#endif

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
static Status integer_mma_impl(MatrixView input, const SegTab& table, Workspace scratch,
                               LaunchOptions options, sm80::PrequantPlan* producer) {
#else
Status integer_mma(MatrixView input, const SegTab& table, Workspace scratch, LaunchOptions options) {
#endif
    using namespace sm80;
    Plan p;
    if (!plan(table, options, p) || !quant::detail::matrix(input, false) ||
        input.rows != table.segments[0].output.rows || input.columns != table.group.K)
        return Status::Invalid;
    if (!scratch.data || scratch.bytes < p.total) return Status::Capacity;
    if (uintptr_t(scratch.data) % 16 || input.data == scratch.data) return Status::Invalid;
    for (unsigned i = 0; i < table.count; ++i) {
        const auto out = table.segments[i].output.data;
        if (out == input.data || out == scratch.data) return Status::Invalid;
    }
    const auto& w = table.segments[0].weight;
#ifdef __CUDACC__
    const unsigned stride = w.layout.k_tiles() * 64;
    const auto stream = static_cast<cudaStream_t>(scratch.stream);
    // The caller can lease exactly workspace_bytes(..., splits=1). Only
    // spend surplus scratch on split-K, and initialize its private counters
    // because other projections and MoE also use this lease.
    const auto code = options.mode == Mode::Fast ? dense_code(table) : Code::invalid;
    bool gemv_ok = true;
    for (unsigned i = 0; i < table.count; ++i)
        gemv_ok &= !table.segments[i].swiglu && table.segments[i].weight.rot_out <= 128u;
    if (!options.prequantized) resolve_mid_batch_splits(table, options, scratch.bytes, p);
    const auto ws_layout = layout_workspace(table, p, scratch.data, options.splits);
    const RhtRows x = ws_layout.x;
    // Use the launch predicate for direct BF16 validation too. SegTab
    // already checks the common input transform and output dimensions.
    bool mixed_stream = options.mode == Mode::Fast && !x.slots && gemv_ok &&
                        code == Code::invalid && table.count > 1 && p.tile <= 16;
    for (unsigned i = 0; mixed_stream && i < table.count; ++i)
        mixed_stream = mixed_stream_weight(table.segments[i].weight);
    const bool half_tail = options.mode == Mode::Fast && !x.slots && gemv_ok && table.count == 1 &&
                           p.tile <= 32 && w.layout.rows % M_CTA == M_CTA / 2 &&
                           w.layout.rows == table.segments[0].output.columns;
    const auto compact = half_tail ? dense_code(table, true) : Code::invalid;
    auto* ws = static_cast<int8_t*>(scratch.data) + p.rht_bytes;
    auto* split_cnt = ws_layout.split_cnt;
    const uint64_t num_cnt = ws_layout.num_cnt;
    const unsigned sms = decode_sms();
#if HDLAB_FAST_FMAD
    const bool all_bf16_aligned = [&] {
        if (options.mode != Mode::Fast || x.slots || (code == Code::invalid && !mixed_stream)) return false;
        for (unsigned i = 0; i < table.count; ++i) {
            const auto& seg = table.segments[i];
            const auto& dst = seg.output;
            if (seg.swiglu || dst.dtype != Dtype::Bf16 || dst.columns % M_CTA ||
                dst.columns != seg.weight.layout.rows ||
                dst.stride_bytes < 2ull * dst.columns || (dst.stride_bytes & 7u) ||
                (uintptr_t(dst.data) & 7u)) return false;
        }
        return true;
    }();
    const bool bf16_out = options.mode == Mode::Fast && options.splits == 1 && !x.slots &&
                          table.segments[0].output.dtype == Dtype::Bf16 &&
                          (p.packed_direct || dense_bf16_fits(table, scratch));
    const bool bf16_stream_or_fast = all_bf16_aligned &&
        (mixed_stream || (gemv_ok && input.rows <= 8u && p.tiles == 1u) || (p.tile >= 16u && options.splits == 1u) ||
         (packed_stream_code(code) && gemv_ok && input.rows <= 32u));
    for (unsigned i = 0; i < table.count; ++i)
        if (!bf16_out && !bf16_stream_or_fast && compact == Code::invalid &&
            table.segments[i].output.dtype == Dtype::Bf16) return Status::Invalid;
    const uint64_t sums = num_cnt - (split_cnt ? uint64_t(p.chunks)*p.tiles : 0);
    const uint64_t temp_bytes = split_cnt ? p.partial_bytes - sums*sizeof(int) : scratch.bytes - p.rht_bytes;
#else
    constexpr bool bf16_stream_or_fast = false;
    // Rotated values and maxima may borrow the future MMA partials, but
    // quantize reads them concurrently with CTA (0,0) clearing counters.
    const uint64_t temp_bytes = split_cnt ? p.partial_bytes : scratch.bytes - p.rht_bytes;
#endif
    const unsigned width = rht_width(w.rot_in);
#if HDLAB_FAST_FMAD
    const bool pair512 = rht512_pair();
#endif
    const unsigned tiles = ceil_div(input.columns, width);
    const uint64_t temp = uint64_t(input.rows) * (stride + tiles) * sizeof(float);
    if (!options.prequantized) {
        // Preserve the exact-fit scratch contract (splits == 1 && rows <= 16 && tiles > 1 &&
        // temp_bytes == temp) for two-pass RHT parity coverage; use register/SMEM single-pass
        // RHT everywhere else in Fast mode across all batch sizes (decode & prefill).
        const bool exact_two_pass = options.splits == 1 && input.rows <= 16 &&
                                    tiles > 1 && temp_bytes == temp;
        const bool fast_rht_ok = options.mode == Mode::Fast && input.columns > 0u && !exact_two_pass;
        const uint64_t tail = (p.total + 15ull) & ~15ull;
        const auto dev = decode_device();
        const bool wide_tiles = fast_rht_ok && w.rot_in == 512 &&
                                tail <= scratch.bytes && temp <= scratch.bytes - tail &&
                                wide_rht(input.rows, input.columns, dev.sms, dev.l2_bytes, temp);
        // Borrow only the following MMA's partials, never live split counters.
        // Leave larger batches and exact-size workspaces on their existing paths.
        const bool tiled = fast_rht_ok && tiles > 1 &&
                           stride == input.columns && input.columns % width == 0 &&
                           input.dtype == Dtype::F32 && !(uintptr_t(input.data) & 15u) &&
                           !(input.stride_bytes & 15u) &&
                           (wide_tiles || (input.rows <= 6 && temp + (p.rht_bytes & 8u) <= temp_bytes &&
                            ((w.rot_in == 512 && input.columns <= 8192) ||
                             (w.rot_in == 2048 && input.columns <= 6144))));
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        static const bool fuse_n1 = [] {
            const char* v = std::getenv("HDLAB_RHT_N1_FUSED");
            return !v || std::strcmp(v, "0") != 0;
        }();
        static const bool v2 = [] {
            const char* v = std::getenv("HDLAB_RHT2048_EXPDOWN_V2");
            return !v || std::strcmp(v, "0") != 0;
        }();
        const bool single = fuse_n1 && fast_rht_ok && input.rows == 1 &&
                            input.dtype == Dtype::F32 && !(uintptr_t(input.data) & 15u);
        if (single && v2 && w.rot_in == 2048 && input.columns <= 6144 && input.columns % 2048 == 0) {
            rht_reg2048_n1_fused_kernel<<<1, input.columns / 8, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (single && w.rot_in == 128 && input.columns <= 8192 && input.columns % 128 == 0) {
            rht_reg128_n1_fused_kernel<<<1, std::min(768u, (input.columns / 128u) * 32u), 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (single && w.rot_in == 512 && input.columns <= (v2 ? 8192u : 4096u) &&
                   input.columns % 512 == 0) {
            rht_reg512_n1_fused_kernel<<<1, (input.columns / 512) * 32, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else
#endif
        if (tiled) {
            auto* rotated = reinterpret_cast<float*>(wide_tiles
                ? static_cast<int8_t*>(scratch.data) + tail : ws + (p.rht_bytes & 8u));
            auto* partial = rotated + size_t(input.rows) * stride;
            const dim3 grid(tiles, input.rows);
            if (width == 512)
                rht_reg_tile_kernel<512><<<grid, 64, 0, stream>>>(input, w, x, rotated, partial, options.skip);
            else
                rht_reg_tile_kernel<2048><<<grid, 256, 0, stream>>>(input, w, x, rotated, partial, options.skip);
            if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
            rht_quantize<<<dim3(input.columns / quant_window, input.rows), 128, 0, stream>>>(
                x, input.columns, rotated, partial, tiles, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && input.rows >= 16 && input.rows <= 32 && input.columns == 2560 &&
            w.rot_in == 512 && input.dtype == Dtype::F32 && !(uintptr_t(input.data) & 15u) &&
            !(input.stride_bytes & 15u)) {
            rht_reg512_decode_kernel<<<input.rows, 320, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
#if HDLAB_FAST_FMAD
        } else if (fast_rht_ok && pair512 && input.rows >= 64 && input.columns == 2560 && stride == 2560 &&
                   w.rot_in == 512 && input.dtype == Dtype::F32 && !(uintptr_t(input.data) & 15u) &&
                   !(input.stride_bytes & 15u)) {
            rht_reg512_pair_kernel<<<(input.rows+1)/2,160,0,stream>>>(
                input,w.data+w.in_offset(),x,split_cnt,num_cnt,options.skip);
#endif
        } else if (fast_rht_ok && stride == input.columns && input.columns <= 8192u &&
            !(input.columns & 511u) && w.rot_in <= 512u) {
            rht_reg512_kernel<<<input.rows, (input.columns >> 9) * 32u, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && stride == input.columns && input.columns > 8192u &&
                   input.columns <= 24576u && !(input.columns & 511u) && w.rot_in <= 512u) {
            if (input.rows <= 8u && input.columns >= 32u * 512u && (code == Code::t3 || code == Code::t4))
                rht_reg512_wide_kernel<32><<<input.rows, 1024, 0, stream>>>(
                    input, w, x, split_cnt, num_cnt, options.skip);
            else
                rht_reg512_wide_kernel<16><<<input.rows, 512, 0, stream>>>(
                    input, w, x, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && stride == input.columns && input.columns == 4096u &&
                   w.rot_in == 4096u) {
            rht_reg4096_kernel<<<input.rows, 256u, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && stride == input.columns && input.columns <= 8192u &&
                   !(input.columns & 1023u) && w.rot_in == 1024u) {
            rht_reg1024_kernel<<<input.rows, (input.columns >> 9) * 32u, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && stride == input.columns && input.columns <= 6144u &&
                   !(input.columns & 2047u) && w.rot_in == 2048u) {
            const unsigned threads = (input.columns >> 9) * 32u;
#if HDLAB_FAST_FMAD
            if (input.dtype == Dtype::F32 && !(uintptr_t(input.data) & 15u) &&
                !(input.stride_bytes & 15u) && qsa_norm_rope_fuse()) {
                rht_reg2048_kernel<false, true><<<input.rows, threads, 0, stream>>>(
                    input, w, x, split_cnt, num_cnt, options.skip);
            } else
#endif
            {
                rht_reg2048_kernel<false><<<input.rows, threads, 0, stream>>>(
                    input, w, x, split_cnt, num_cnt, options.skip);
            }
        } else if (fast_rht_ok && stride == input.columns && input.columns == 4096u &&
                   w.rot_in == 4096u) {
            rht_reg2048_kernel<true><<<input.rows, 256u, 0, stream>>>(
                input, w, x, split_cnt, num_cnt, options.skip);
        } else if (fast_rht_ok && input.columns <= 6144u && stride <= 6144u) {
            rht_small_n_kernel<<<input.rows, 512, 0, stream>>>(input, w, x, split_cnt, num_cnt, options.skip);
        } else if (options.mode == Mode::Fast && input.rows <= 16 && tiles > 1 && temp <= temp_bytes) {
            auto* rotated = reinterpret_cast<float*>(ws);
            auto* partial = rotated + size_t(input.rows) * stride;
            rht_rot_amax<<<dim3(tiles, input.rows), 128, 0, stream>>>(input, w, x, width, rotated, partial, options.skip);
            if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
            const dim3 grid(ceil_div(input.columns, quant_window), input.rows);
            rht_quantize<<<grid, 128, 0, stream>>>(x, input.columns, rotated, partial, tiles, split_cnt, num_cnt, options.skip);
        } else {
            rht_hq<<<input.rows, 128, 0, stream>>>(input, w, x, nullptr, nullptr, split_cnt, num_cnt, options.skip);
        }
        if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
    }
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (producer) {
        *producer = ws_layout;
        return Status::Ok;
    }
#endif
#if HDLAB_FAST_FMAD
    const SplitK split{reinterpret_cast<int32_t*>(ws), sums ? split_cnt + sums : split_cnt, options.splits};
#else
    const SplitK split{reinterpret_cast<int32_t*>(ws), split_cnt, options.splits};
#endif
    const dim3 grid(p.chunks, p.tiles, options.splits);
    if (compact != Code::invalid) {
        // One WK group per chunk, with no padded workspace or extra tail launch.
        auto launch_compact = [&]<Code C>() {
            auto run = [&]<unsigned T>() {
                if (options.splits > 1)
                    dense_stream_kernel<T, C, 1, true, false, false, true><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
                else
                    dense_stream_kernel<T, C, 1, false, false, false, true><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
            };
            if (p.tile == 8) run.template operator()<8>();
            else if (p.tile == 16) run.template operator()<16>();
            else run.template operator()<32>();
        };
        switch (compact) {
        case Code::plain8: launch_compact.template operator()<Code::plain8>(); break;
        case Code::t2: launch_compact.template operator()<Code::t2>(); break;
        case Code::t3: launch_compact.template operator()<Code::t3>(); break;
        case Code::t4: launch_compact.template operator()<Code::t4>(); break;
        case Code::t5: launch_compact.template operator()<Code::t5>(); break;
        case Code::t6: launch_compact.template operator()<Code::t6>(); break;
        default: return Status::Invalid;
        }
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    }
    const uint64_t total_ctas = uint64_t(p.chunks) * p.tiles * options.splits;
    const unsigned k_per_cta = w.layout.k_tiles() / options.splits;
    const unsigned wk = stream_wk(sms, total_ctas, k_per_cta, p.tile, code);
    const bool use_wk1 = wk == 1;
    const bool use_wk4 = wk == 4;
    auto launch_stream = [&]<unsigned T, Code C>() {
        if (options.splits > 1) {
            if constexpr (T == 8u) {
                if (use_wk4) { dense_stream_kernel<8u, C, 4u, true, false><<<grid, 1024, 0, stream>>>(table, x, split, options.skip); return; }
            }
            if (use_wk1) dense_stream_kernel<T, C, 1u, true, false><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
            else dense_stream_kernel<T, C, 2u, true, false><<<grid, 512, 0, stream>>>(table, x, split, options.skip);
        } else {
            if constexpr (T == 8u) {
                if (use_wk4) { dense_stream_kernel<8u, C, 4u, false, false><<<grid, 1024, 0, stream>>>(table, x, split, options.skip); return; }
            }
            if (use_wk1) dense_stream_kernel<T, C, 1u, false, false><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
            else dense_stream_kernel<T, C, 2u, false, false><<<grid, 512, 0, stream>>>(table, x, split, options.skip);
        }
    };
    // SegTab already validates a common activation transform. Full chunks
    // allow each CTA to select a fixed packet stride independently.
    const unsigned tile = p.tile;
    if (mixed_stream) {
        auto mixed = [&]<unsigned T>() {
            if (options.splits > 1)
                dense_stream_kernel<T, Code::invalid, 1u, true><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
            else
                dense_stream_kernel<T, Code::invalid, 1u, false><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
        };
        if (tile == 8u) mixed.template operator()<8u>();
        else mixed.template operator()<16u>();
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    }
    if (options.mode == Mode::Fast && !x.slots && code != Code::invalid && gemv_ok &&
        input.rows <= 8u && p.tiles == 1u) {
#if HDLAB_FAST_FMAD
        if (tile == 8u && code == Code::t4 && input.rows <= 4u && t4_packed_gemv(sms, p.chunks, input.rows)) {
            auto launch = [&]<unsigned N>() {
                constexpr unsigned threads = N == 1 ? 256u : 128u;
                if (options.splits > 1)
                    packed_gemv_kernel<Code::t4, N, true><<<grid, threads, 0, stream>>>(table, x, split, options.skip);
                else
                    packed_gemv_kernel<Code::t4, N, false><<<grid, threads, 0, stream>>>(table, x, split, options.skip);
            };
            if (input.rows == 1) launch.template operator()<1>();
            else launch.template operator()<4>();
            return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
        }
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        if (code == Code::plain8 && x.rows == 1 && !(x.stride % 64) && split.cnt) {
            const unsigned splits = plain8_128t_splits(p.chunks, x.stride / 64);
            bool full = splits != 0;
            for (unsigned i = 0; full && i < table.count; ++i)
                full = table.segments[i].output.columns % M_CTA == 0;
            if (full && (sums || (split.ws && p.partial_bytes >=
                                  uint64_t(splits) * p.chunks * M_CTA * sizeof(int)))) {
                if (sums)
                    plain8_gemv_n1_128t_sk_atomic<true><<<dim3(p.chunks, splits), 128, 0, stream>>>(
                        table, x, reinterpret_cast<int*>(split_cnt), split.cnt, options.skip);
                else
                    plain8_gemv_n1_128t_sk_atomic<false><<<dim3(p.chunks, splits), 128, 0, stream>>>(
                        table, x, split.ws, split.cnt, options.skip);
                return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
            }
        }
#endif
        if (code == Code::plain8 && x.rows == 1 && x.stride >= 128 && !(x.stride % 64) &&
            p.chunks && p.chunks < 64 && x.stride / 64 >= 48 && c1_atomic_sk_fast()) {
            bool full = true;
            for (unsigned i = 0; i < table.count; ++i)
                full &= table.segments[i].output.columns % M_CTA == 0;
            const unsigned splits = std::min(12u, x.stride / 64u / 4u);
            if (full && split.ws && split.cnt && uint64_t(options.splits) * p.tile >= splits &&
                p.partial_bytes >= uint64_t(splits) * p.chunks * M_CTA * sizeof(int) &&
                num_cnt >= p.chunks) {
                if (sums)
                    plain8_gemv_n1_sk_atomic<true><<<dim3(p.chunks, splits), 256, 0, stream>>>(
                        table, x, reinterpret_cast<int*>(split_cnt), split.cnt, options.skip);
                else plain8_gemv_n1_sk_atomic<false><<<dim3(p.chunks, splits), 256, 0, stream>>>(
                    table, x, split.ws, split.cnt, options.skip);
                return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
            }
        }
        if (code == Code::plain8 && x.rows == 1 && x.stride >= 128 && !(x.stride%64) &&
            p.chunks >= 64 && p.chunks < 512 && c1_fast()) {
            bool full = true;
            for (unsigned i = 0; i < table.count; ++i)
                full &= table.segments[i].output.columns%M_CTA == 0;
            if (full) {
                plain8_gemv_n1_wk2<<<p.chunks, 512, 0, stream>>>(table, x, options.skip);
                return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
            }
        }
#endif
        if (code == Code::plain8 && input.rows == 1 && table.count == 1 && options.splits == 1 &&
            w.layout.rows >= 16384 && w.layout.rows == table.segments[0].output.columns)
            plain8_wide_gemv<<<grid, 256, 0, stream>>>(table, x, options.skip);
        else if (code == Code::plain8) launch_stream.template operator()<8u, Code::plain8>();
        else if (code == Code::t2) launch_stream.template operator()<8u, Code::t2>();
        else if (code == Code::t3) launch_stream.template operator()<8u, Code::t3>();
        else if (code == Code::t4) launch_stream.template operator()<8u, Code::t4>();
        else if (code == Code::t5) launch_stream.template operator()<8u, Code::t5>();
        else if (code == Code::t6) launch_stream.template operator()<8u, Code::t6>();
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    }
    // Multirow plain8 with SwiGLU or a wide output rotation uses the
    // generic T=8 MMA epilogue below. Its GEMV fallback spills on SM86.
    if (code == Code::plain8 && input.rows == 1) {
        plain8_gemv_kernel<1><<<grid, 128, 0, stream>>>(table, x, split, options.skip);
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    }
#if HDLAB_FAST_FMAD
    const bool wide = tile == 64u && options.splits == 1 && wide_dense_grid(input.rows,p.chunks,code);
#else
    const bool wide = tile == 64u && options.splits == 1 && input.rows >= 512u &&
                      uint64_t(p.chunks) * (input.rows / 128u) >= (p.chunks == 20u ? 480u : 512u);
#endif
    // Only the legacy kernels require a common codec. The unpack CTA
    // reads its own segment and writes a fixed-size tile for every code.
    bool dense_ok = options.mode == Mode::Fast && !x.slots && (wide || code != Code::invalid);
    for (unsigned i = 0; i < table.count && dense_ok; ++i) {
        const auto& seg = table.segments[i];
        dense_ok &= !seg.swiglu &&
                    (seg.output.dtype == Dtype::F32 || bf16_stream_or_fast) &&
                    seg.output.columns % M_CTA == 0u && seg.weight.layout.rows == seg.output.columns &&
                    (seg.output.dtype == Dtype::Bf16
                        ? (seg.output.stride_bytes % 8u == 0u && uintptr_t(seg.output.data) % 8u == 0u)
                        : (seg.output.stride_bytes % 16u == 0u && uintptr_t(seg.output.data) % 16u == 0u));
    }
#if HDLAB_FAST_FMAD
    // The linear planner already checked the homogeneous codec, output
    // alignment and direct-mode switches, including single compact tails.
    const bool wide_direct = wide && dense_ok &&
#ifndef HDLAB_QWEN38_SCALED_TEST
        !options.preunpacked_weights &&
#endif
        wide_prefill_direct(code);
    if (p.packed_direct || tile == 128u || wide_direct) {
        const bool use64 = p.packed_direct && tile == 64u && (w.layout.code == Code::t3 || w.layout.code == Code::t4);
        static const bool tail_stream_en = []() {
            const char* v = std::getenv("HDLAB_FITQ_TAIL_STREAM");
            return !v || std::strcmp(v, "0") != 0;
        }();
        const unsigned rem = (!use64 && input.rows > 128u) ? (input.rows & 127u) : 0u;
        const bool split_tail = tail_stream_en && rem > 0u && rem <= 32u && !x.slots && gemv_ok &&
                                options.splits == 1u &&
                                (w.layout.code == Code::t2 || w.layout.code == Code::t3 || w.layout.code == Code::t4);
        const unsigned full = split_tail ? (input.rows - rem) : input.rows;
        SegTab table_main = table;
        RhtRows x_main = x;
        if (split_tail) {
            x_main.rows = full;
            for (unsigned i = 0; i < table_main.count; ++i)
                table_main.segments[i].output.rows = full;
        }
        const dim3 direct_grid(p.chunks, ceil_div(full, use64 ? 64u : 128u));
        auto direct = [&]<Code C, bool Bf16>() {
            auto launch = [&]<bool Compact>() {
                if constexpr (C == Code::t3 || C == Code::t4) {
                    if (use64) {
                        dense_packed_imma64_2x2_kernel<C, Bf16, Compact>
                            <<<direct_grid, 128, sizeof(PrefillPacked64Stage), stream>>>(
                                table_main, x_main, options.skip, decode_device().l2_bytes);
                        return;
                    }
                }
                dense_packed_imma128_2x2_kernel<C, Bf16, Compact>
                    <<<direct_grid, 128, sizeof(PrefillPackedStage), stream>>>(
                        table_main, x_main, options.skip, decode_device().l2_bytes);
            };
            if (w.layout.rows % M_CTA) launch.template operator()<true>();
            else launch.template operator()<false>();
        };
        const bool bf16 = table.segments[0].output.dtype == Dtype::Bf16;
        if (w.layout.code == Code::t2) {
            if (bf16) direct.template operator()<Code::t2, true>();
            else direct.template operator()<Code::t2, false>();
        } else if (w.layout.code == Code::t3) {
            if (bf16) direct.template operator()<Code::t3, true>();
            else direct.template operator()<Code::t3, false>();
        } else {
            if (bf16) direct.template operator()<Code::t4, true>();
            else direct.template operator()<Code::t4, false>();
        }
        if (split_tail) {
            RhtRows x_tail{x.xq + uint64_t(full) * x.stride, x.xamax + full, x.xsum + full,
                           x.stride, rem, nullptr};
            SegTab table_tail = table;
            for (unsigned i = 0; i < table_tail.count; ++i) {
                auto& out = table_tail.segments[i].output;
                const uint64_t off = uint64_t(full) * out.stride_bytes;
                out.data = static_cast<uint8_t*>(out.data) + off;
                out.bytes -= off;
                out.rows = rem;
            }
            const dim3 grid_tail(p.chunks, 1u, 1u);
            const unsigned t_tail = rem <= 8u ? 8u : (rem <= 16u ? 16u : 32u);
            const bool is_compact = (w.layout.rows % M_CTA) != 0u;
            const unsigned wk_tail = is_compact ? 1u : stream_wk(sms, uint64_t(p.chunks), w.layout.k_tiles(), t_tail, w.layout.code);
            auto launch_tail = [&]<Code C>() {
                auto run_t = [&]<unsigned T>() {
                    if (is_compact) {
                        dense_stream_kernel<T, C, 1u, false, false, false, true><<<grid_tail, 256, 0, stream>>>(
                            table_tail, x_tail, SplitK{}, options.skip);
                    } else if constexpr (T == 8u) {
                        if (wk_tail == 4u)
                            dense_stream_kernel<8u, C, 4u, false, false><<<grid_tail, 1024, 0, stream>>>(
                                table_tail, x_tail, SplitK{}, options.skip);
                        else if (wk_tail == 1u)
                            dense_stream_kernel<8u, C, 1u, false, false><<<grid_tail, 256, 0, stream>>>(
                                table_tail, x_tail, SplitK{}, options.skip);
                        else
                            dense_stream_kernel<8u, C, 2u, false, false><<<grid_tail, 512, 0, stream>>>(
                                table_tail, x_tail, SplitK{}, options.skip);
                    } else {
                        if (wk_tail == 1u)
                            dense_stream_kernel<T, C, 1u, false, false><<<grid_tail, 256, 0, stream>>>(
                                table_tail, x_tail, SplitK{}, options.skip);
                        else
                            dense_stream_kernel<T, C, 2u, false, false><<<grid_tail, 512, 0, stream>>>(
                                table_tail, x_tail, SplitK{}, options.skip);
                    }
                };
                if (t_tail == 8u) run_t.template operator()<8u>();
                else if (t_tail == 16u) run_t.template operator()<16u>();
                else run_t.template operator()<32u>();
            };
            if (w.layout.code == Code::t2) launch_tail.template operator()<Code::t2>();
            else if (w.layout.code == Code::t3) launch_tail.template operator()<Code::t3>();
            else launch_tail.template operator()<Code::t4>();
        }
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    }
    if (wide && (dense_ok || bf16_out)) {
#else
    if (wide && dense_ok && code != Code::t3) {
#endif
        // RHT temporaries have retired on this stream. Preserve the live
        // quantized rows and align the absolute packet address.
        auto* tail = static_cast<uint8_t*>(scratch.data) + p.total;
        const uint64_t pad = (-uintptr_t(tail)) & 127u;
        const uint64_t spare = scratch.bytes - p.total;
        if (spare >= pad && uint64_t(p.chunks) * M_CTA * stride <= spare - pad) {
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
            const auto* unpacked = options.preunpacked_weights ?
                static_cast<const uint4*>(options.preunpacked_weights) : reinterpret_cast<uint4*>(tail + pad);
            if (!options.preunpacked_weights) {
#else
            auto* unpacked = reinterpret_cast<uint4*>(tail + pad);
#endif
#if HDLAB_FAST_FMAD
            const unsigned kt = stride / 64;
            unpack_dense_u8_kernel<<<dim3(p.chunks, ceil_div(kt, 2u)), 256, 0, stream>>>(
#ifndef HDLAB_QWEN38_SCALED_TEST
                table, reinterpret_cast<uint4*>(tail + pad), options.skip, kt);
            }
#else
                table, unpacked, options.skip, kt);
#endif
#else
            unpack_dense_u8_kernel<<<dim3(p.chunks, stride / 64), 256, 0, stream>>>(
                table, unpacked, options.skip);
#endif
            if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
            const dim3 grid128(p.chunks, ceil_div(input.rows, 128u));
#if HDLAB_FAST_FMAD
            const bool fast = prefill::fwht_interleave();
            const auto unpack_kind = sm80::select_wide_unpack_kind();
            auto launch_dense = [&]<bool Bf16>() {
                if (unpack_kind == sm80::WideUnpackKind::Imma128_2x2)
                    dense_u8s8_imma128_2x2_kernel<Bf16><<<grid128, 128, sizeof(PrefillU8Storage<3>), stream>>>(
                        table, x, unpacked, options.skip);
                else if (unpack_kind == sm80::WideUnpackKind::Imma128_256tFast)
                    dense_u8s8_imma128_kernel<true,Bf16><<<grid128, 256, sizeof(PrefillU8Stage), stream>>>(
                        table, x, unpacked, options.skip, fast);
                else
                    dense_u8s8_imma128_kernel<false,Bf16><<<grid128, 256, sizeof(PrefillU8Stage), stream>>>(
                        table, x, unpacked, options.skip, fast);
            };
            if (bf16_out) launch_dense.template operator()<true>();
            else launch_dense.template operator()<false>();
#else
            dense_u8s8_imma128_kernel<<<grid128, 256, sizeof(PrefillU8Stage), stream>>>(
                table, x, unpacked, options.skip);
#endif
            return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
        }
    }
    const bool dense_fast_ok = dense_ok && code != Code::invalid;
    auto launch = [&]<unsigned T>() {
        auto run = [&]<Code C>() {
            if constexpr ((T == 16u || T == 32u) && C != Code::invalid) {
                // Full always writes float4. Split BF16 needs the masked epilogue.
                if (dense_fast_ok && gemv_ok && options.splits > 1 &&
                    !bf16_stream_or_fast &&
                    (input.rows == 16 || input.rows == 32) && input.rows % T == 0) {
                    if (use_wk1)
                        dense_stream_kernel<T, C, 1u, true, false, true><<<grid, 256, 0, stream>>>(table, x, split, options.skip);
                    else
                        dense_stream_kernel<T, C, 2u, true, false, true><<<grid, 512, 0, stream>>>(table, x, split, options.skip);
                    return;
                }
            }
            if constexpr (T == 32u && (C == Code::t5 || C == Code::t6)) {
                // Retain the masked single-plane path for partial batches.
                if (p.chunks == 20 && p.tiles == 1 && options.splits == 8 && dense_fast_ok && gemv_ok) {
                    dense_stream_kernel<T, C, 2u, true><<<grid, 512, 0, stream>>>(table, x, split, options.skip);
                    return;
                }
            }
            if constexpr ((T == 16u && (C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4 || C == Code::t5 || C == Code::t6)) ||
                          (T == 32u && (C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4))) {
                if (dense_fast_ok && gemv_ok) {
                    launch_stream.template operator()<T, C>();
                    return;
                }
            }
            if constexpr (T >= 16u && (C == Code::plain8 || C == Code::t2 || C == Code::t3 || C == Code::t4 || C == Code::t5 || C == Code::t6)) {
                if (dense_fast_ok) {
                    if constexpr (T == 64u) {
                        if (wide) {
                            const dim3 grid128(p.chunks, ceil_div(input.rows, 128u));
                            dense_fast_kernel<128u, C, false><<<grid128, 256, sizeof(DenseFastStage<128, C>), stream>>>(
                                table, x, split, options.skip);
                            return;
                        }
                    }
                    if (options.splits > 1) {
                        dense_fast_kernel<T, C, true><<<grid, Stage<T>::threads, sizeof(DenseFastStage<T, C>), stream>>>(
                            table, x, split, options.skip);
                    } else {
                        dense_fast_kernel<T, C, false><<<grid, Stage<T>::threads, sizeof(DenseFastStage<T, C>), stream>>>(
                            table, x, split, options.skip);
                    }
                    return;
                }
            }
            if constexpr (T == 8 && C != Code::invalid) {
                if (three_stage_ready<C>.load(std::memory_order_relaxed)) {
                    constexpr size_t bytes = sizeof(Stage<T>) + dense_prefix<C>();
                    mma_kernel<T, C, true><<<grid, Stage<T>::threads, bytes, stream>>>(
                        table, x, split, options.mode, options.skip);
                    return;
                }
            }
            mma_kernel<T, C><<<grid, Stage<T>::threads, sizeof(Stage<T>), stream>>>(
                table, x, split, options.mode, options.skip);
        };
        if (code == Code::plain8) run.template operator()<Code::plain8>();
        else if (code == Code::t2) run.template operator()<Code::t2>();
        else if (code == Code::t3) run.template operator()<Code::t3>();
        else if (code == Code::t4) run.template operator()<Code::t4>();
        else if (code == Code::t5) run.template operator()<Code::t5>();
        else if (code == Code::t6) run.template operator()<Code::t6>();
        else run.template operator()<Code::invalid>();
        return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
    };
    switch (tile) {
    case 8: return launch.template operator()<8>();
    case 16: return launch.template operator()<16>();
    case 32: return launch.template operator()<32>();
    default: return launch.template operator()<64>();
    }
#else
    const RhtRows x = layout_workspace(table, p, scratch.data, options.splits).x;
    if (!options.prequantized) rht_hq(input, w, x);
    for (unsigned i = 0; i < table.count; ++i) replay(table.segments[i], x, options);
    return Status::Ok;
#endif
}

#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST) && defined(__CUDACC__)
Status integer_mma(MatrixView input, const SegTab& table, Workspace scratch, LaunchOptions options) {
    return integer_mma_impl(input, table, scratch, options, nullptr);
}

Status sm80::launch_prequant_rht(MatrixView input, const SegTab& table, Workspace scratch,
                                 LaunchOptions options, PrequantPlan& out) {
    out = {};
    if (options.prequantized) return Status::Invalid;
    const Status st = integer_mma_impl(input, table, scratch, options, &out);
    return st == Status::Ok && (!out.ok || !out.splits) ? Status::Invalid : st;
}
#endif

Status independent_t5(MatrixView input, std::span<const Segment> segments,
                      Workspace scratch, unsigned sms, [[maybe_unused]] const uint32_t* skip) {
    using namespace sm80;
    if (segments.size() < 2 || segments.size() > 8 || input.rows > 8 ||
        input.columns > 4096 || input.columns % 64) return Status::Unsupported;
    if (!quant::detail::matrix(input, false) || !scratch.data || uintptr_t(scratch.data) % 16 ||
        input.data == scratch.data) return Status::Invalid;
    SegTab table{};
    unsigned chunks = 0;
    for (const auto& seg : segments) {
        const auto& w = seg.weight;
        if (w.layout.code != Code::t5 || w.layout.rows % M_CTA || seg.swiglu)
            return Status::Unsupported;
        if (w.layout.columns != input.columns || seg.output.rows != input.rows ||
            seg.output.data == scratch.data || seg.output.data == input.data ||
            !valid_segment(seg, w.group(uintptr_t(input.data), 0, 0))) return Status::Invalid;
        table.segments[table.count++] = seg;
        chunks += w.layout.rows / M_CTA;
    }
    const unsigned n = input.rows, stride = input.columns;
    const unsigned total = n * table.count;
    const uint64_t bytes = total * (stride + 8);
    if (scratch.bytes < bytes) return Status::Capacity;
    auto q = static_cast<int8_t*>(scratch.data);
    auto maxima = reinterpret_cast<float*>(q + total * stride);
    RhtRows x{q, maxima, reinterpret_cast<int32_t*>(maxima + total), stride, n};
    // Use the existing lease for split-K. Each chunk owns one counter.
    const uint64_t partial = uint64_t(chunks) * M_CTA * n * sizeof(int32_t);
    const uint64_t counters = uint64_t(chunks) * sizeof(uint32_t);
    const uint64_t capacity = (scratch.bytes - bytes) / (partial + counters);
    const unsigned waves = (chunks >= sms ? 2u : 3u) * sms / chunks;
    const unsigned splits = std::max<uint64_t>(1, std::min<uint64_t>({8, stride / 512, waves, capacity}));
#ifdef __CUDACC__
    auto st = static_cast<cudaStream_t>(scratch.stream);
    auto cnt = splits > 1 ? reinterpret_cast<uint32_t*>(q + bytes + partial * splits) : nullptr;
    independent_rht<<<dim3(n, table.count), 128, 0, st>>>(input, table, x, cnt, chunks, skip);
    if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
    const SplitK split{reinterpret_cast<int32_t*>(q + bytes), cnt, splits};
    const dim3 grid(chunks, 1, splits);
    bool stream_ok = true;
    for (unsigned i = 0; i < table.count; ++i) stream_ok &= table.segments[i].weight.rot_out <= 128u;
    if (stream_ok) {
        const unsigned total_ctas = chunks * splits;
        const unsigned k_per_cta = (stride / 64u) / splits;
        const bool use_wk1 = total_ctas >= 384u || k_per_cta < 4u;
        const bool use_wk4 = total_ctas <= 160u && k_per_cta >= 8u;
        if (splits > 1) {
            if (use_wk4) dense_stream_kernel<8u, Code::t5, 4u, true, true><<<grid, 1024, 0, st>>>(table, x, split, skip);
            else if (use_wk1) dense_stream_kernel<8u, Code::t5, 1u, true, true><<<grid, 256, 0, st>>>(table, x, split, skip);
            else dense_stream_kernel<8u, Code::t5, 2u, true, true><<<grid, 512, 0, st>>>(table, x, split, skip);
        } else {
            if (use_wk4) dense_stream_kernel<8u, Code::t5, 4u, false, true><<<grid, 1024, 0, st>>>(table, x, split, skip);
            else if (use_wk1) dense_stream_kernel<8u, Code::t5, 1u, false, true><<<grid, 256, 0, st>>>(table, x, split, skip);
            else dense_stream_kernel<8u, Code::t5, 2u, false, true><<<grid, 512, 0, st>>>(table, x, split, skip);
        }
    } else if (three_stage_ready<Code::t5>.load(std::memory_order_relaxed)) {
        constexpr auto size = sizeof(Stage<8>) + dense_prefix<Code::t5>();
        mma_kernel<8, Code::t5, true, true><<<grid, 128, size, st>>>(table, x, split, Mode::Fast, skip);
    } else {
        mma_kernel<8, Code::t5, false, true><<<grid, 128, sizeof(Stage<8>), st>>>(table, x, split, Mode::Fast, skip);
    }
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
#else
    for (unsigned i = 0; i < table.count; ++i) {
        auto rows = projection_rows(x, i);
        rht_hq(input, table.segments[i].weight, rows);
        replay(table.segments[i], rows, {Mode::Fast, splits});
    }
    return Status::Ok;
#endif
}

namespace sm80 {
HDLAB_HD void combine_slot(MatrixView dbuf, const Selection* routes, unsigned fanout,
                           MatrixView output, unsigned row, unsigned col) {
    float sum = 0;
    for (unsigned k = 0; k < fanout; ++k) {
        const unsigned slot = row * fanout + k;
        if (routes[slot].expert == UINT32_MAX) continue;
        sum = quant::add(sum, quant::mul(routes[slot].weight, quant::input_at(dbuf, slot, col)));
    }
    quant::write_output(output, row, col, sum);
}

#ifdef __CUDACC__
__global__ void moe_combine(MatrixView dbuf, const Selection* routes, unsigned fanout,
                            MatrixView output) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < output.columns) combine_slot(dbuf, routes, fanout, output, blockIdx.y, col);
}
#endif

// Each task covers one token tile of one expert. Keep the entire population
// in the descriptor so the last tile never changes arithmetic on its own.
struct Queues {
    Selection* routes;
    uint32_t* indices;
    Task *gu_tasks, *dn_tasks;
    unsigned count{};

    void build(std::span<const Selection> selection, std::span<const ExpertDesc> experts) {
        for (unsigned i = 0; i < selection.size(); ++i)
            routes[i] = selection[i].expert < experts.size() ? selection[i] : Selection{UINT32_MAX, 0};
        for (unsigned i = 0; i < selection.size(); ++i) indices[i] = i;
        std::sort(indices, indices + selection.size(), [&](unsigned i, unsigned j) {
            return std::tie(routes[i].expert, i) < std::tie(routes[j].expert, j);
        });
        for (unsigned i = 0; i < selection.size();) {
            const unsigned id = routes[indices[i]].expert;
            if (id == UINT32_MAX) break;
            unsigned end = i + 1;
            while (end < selection.size() && routes[indices[end]].expert == id) ++end;
            for (unsigned t = 0; t < end - i; t += token_tile(end - i)) {
                gu_tasks[count] = dn_tasks[count] = {id, i, end - i, t};
                ++count;
            }
            i = end;
        }
        auto order = [&](Task* tasks, bool gu) {
            auto key = [&](Task task) {
                const auto& e = experts[task.expert];
                const auto code = (gu ? e.gate_up : e.down).layout.code;
                return std::tuple(token_tile(task.population), code, task.expert, task.token);
            };
            std::sort(tasks, tasks + count, [&](Task a, Task b) { return key(a) < key(b); });
        };
        order(gu_tasks, true);
        order(dn_tasks, false);
    }
};
} // namespace sm80

RoutedBytes routed_bytes(uint32_t rows, uint32_t fanout, uint32_t hidden, uint32_t ff) {
    const uint64_t slots = uint64_t(rows) * fanout;
    if (!slots || slots > 65535 || !hidden || hidden > 65535 || hidden % 16 ||
        !ff || ff > 65535 || ff % 16) return {};
    const auto prefix = (rows * ceil_div(hidden, 64) + slots * ceil_div(ff, 64)) * 64 +
                        slots * hidden * 4 + (rows + slots) * 8;
    static_assert(routed_queue_bytes_per_slot == sizeof(Selection) + sizeof(uint32_t) + 2 * sizeof(sm80::Task));
    return {slots * routed_queue_bytes_per_slot, prefix + slots * ff * 4, prefix};
}

Status routed_moe(MatrixView input, const ExpertTable& experts, std::span<const Selection> selection,
                  MatrixView output, Workspace queues, Workspace scratch, Mode mode) {
    using namespace sm80;
    if (experts.host.empty() || !quant::detail::matrix(input, false) ||
        !quant::detail::matrix(output, true) || input.rows != output.rows ||
        input.columns != output.columns || selection.empty() || selection.size() > 65535 ||
        selection.size() % input.rows || (mode != Mode::Strict && mode != Mode::Fast))
        return Status::Invalid;
    const unsigned rows = input.rows, hidden = input.columns, slots = selection.size();
    const unsigned ff = experts.host.front().down.layout.columns, fanout = slots / rows;
    const auto need = routed_bytes(rows, fanout, hidden, ff);
    if (!need.queues) return Status::Unsupported;
    if (!queues.data || !scratch.data || queues.bytes < need.queues || scratch.bytes < need.scratch)
        return Status::Capacity;
    if (uintptr_t(scratch.data) % 16 || uintptr_t(queues.data) % alignof(Task) ||
        scratch.data == queues.data || scratch.data == input.data || scratch.data == output.data)
        return Status::Invalid;
    const auto& spec = experts.input;
    for (auto route : selection) {
        if (route.expert >= experts.host.size()) continue;
        if (!quant::finite(route.weight)) return Status::Invalid;
        const auto& e = experts.host[route.expert];
        if (!valid_weight(e.gate_up) || !valid_weight(e.down) || e.gate_up.layout.columns != hidden ||
            e.gate_up.layout.rows != 2 * ff || ff % e.gate_up.rot_out ||
            e.down.layout.columns != ff || e.down.layout.rows != hidden) return Status::Invalid;
        if (e.gate_up.group(spec.source_ptr_id, spec.quant_rounding_policy, spec.tp_reduction_domain)
            != spec) return Status::Unsupported;
    }
    auto* routes = static_cast<Selection*>(queues.data);
    auto* indices = reinterpret_cast<unsigned*>(routes + slots);
    auto* tasks = reinterpret_cast<Task*>(indices + slots);
    Queues jobs{routes, indices, tasks, tasks + slots};
    jobs.build(selection, experts.host);

    // Contiguous T prefix for the stream's single persisting L2 window.
    const unsigned dx = ceil_div(hidden, 64) * 64, dh = ceil_div(ff, 64) * 64;
    auto* xq = static_cast<int8_t*>(scratch.data);
    auto* hq = xq + uint64_t(rows) * dx;
    auto* d = reinterpret_cast<float*>(hq + uint64_t(slots) * dh);
    auto* stats = d + uint64_t(slots) * hidden;
    RhtRows x{xq, stats, reinterpret_cast<int*>(stats + rows), dx, rows};
    stats += 2 * rows;
    RhtRows y{hq, stats, reinterpret_cast<int*>(stats + slots), dh, slots};
    auto make_buffer = [slots](float* p, unsigned n) {
        return MatrixView{p, uint64_t(slots) * n * 4, n * 4ull, slots, n, 4, Dtype::F32};
    };
    const auto dbuf = make_buffer(d, hidden), h = make_buffer(stats + 2 * slots, ff);
    const auto& first = experts.host[jobs.count ? jobs.gu_tasks[0].expert : 0].gate_up;
#ifdef __CUDACC__
    if (!experts.device) return Status::Invalid;
    const auto stream = static_cast<cudaStream_t>(scratch.stream);
    if (jobs.count) rht_hq<<<rows, 128, 0, stream>>>(input, first, x, nullptr, nullptr);
    if (cudaGetLastError() != cudaSuccess) return Status::Invalid;
    auto project = [&](bool gu, RhtRows a, MatrixView b) {
        const Task* list = gu ? jobs.gu_tasks : jobs.dn_tasks;
        for (unsigned i = 0; i < jobs.count;) {
            const unsigned tile = token_tile(list[i].population);
            unsigned end = i + 1;
            while (end < jobs.count && token_tile(list[end].population) == tile) ++end;
            auto launch = [&]<unsigned T>() {
                const dim3 grid(ceil_div(b.columns, M_CTA), end - i);
                routed_kernel<T><<<grid, Stage<T>::threads, sizeof(Stage<T>), stream>>>(
                    experts.device, list + i, indices, a, b, fanout, gu, mode);
            };
            switch (tile) {
            case 8: launch.template operator()<8>(); break;
            case 16: launch.template operator()<16>(); break;
            case 32: launch.template operator()<32>(); break;
            default: launch.template operator()<64>();
            }
            if (cudaGetLastError() != cudaSuccess) return false;
            i = end;
        }
        return true;
    };
    if (!project(true, x, h)) return Status::Invalid;
    rht_hq<<<slots, 128, 0, stream>>>(h, first, y, experts.device, routes);
    if (cudaGetLastError() != cudaSuccess || !project(false, y, dbuf)) return Status::Invalid;
    const dim3 grid(ceil_div(hidden, 128), rows);
    moe_combine<<<grid, 128, 0, stream>>>(dbuf, routes, fanout, output);
    return cudaGetLastError() == cudaSuccess ? Status::Ok : Status::Invalid;
#else
    if (jobs.count) rht_hq(input, first, x);
    auto project = [&](bool gu, RhtRows a, MatrixView b) {
        for (unsigned i = 0; i < jobs.count; ++i) {
            const auto task = (gu ? jobs.gu_tasks : jobs.dn_tasks)[i];
            const auto& e = experts.host[task.expert];
            replay({gu ? e.gate_up : e.down, b, gu}, task.gather(a, indices, gu ? fanout : 1),
                   {mode}, task.token, task.token + token_tile(task.population));
        }
    };
    project(true, x, h);
    rht_hq(h, first, y, experts.host.data(), routes);
    project(false, y, dbuf);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < hidden; ++c) combine_slot(dbuf, routes, fanout, output, r, c);
    return Status::Ok;
#endif
}

Status init_sm80() {
#ifdef __CUDACC__
#if HDLAB_FAST_FMAD
    (void)fast_swiglu();
    (void)rht512_pair();
    (void)t4_prefill_direct();
    (void)sm80::t4_packed_gemv(sm80::decode_sms(), 0, 1);
    (void)t4_imma64_policy();
    (void)qsa_norm_rope_fuse();
    (void)prefill::fwht_interleave(); // Cache the environment before sealing.
    (void)prefill::h128_half2();
    (void)prefill::dense_128t_fast();
    (void)sm80::dense_out_bf16_fast();
    (void)c1_fast();
    (void)c1_atomic_sk_fast();
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    (void)plain8_128t_fast();
#endif
#endif
    using namespace sm80;
    auto configure = [](auto kernel, int bytes = 0) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 75)
                   == cudaSuccess && (bytes <= 48 * 1024 ||
               cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
                   == cudaSuccess);
    };
    auto configure_dense = [&]<Code C>() {
        constexpr size_t bytes = sizeof(Stage<8>) + dense_prefix<C>();
        cudaFuncAttributes attr{};
        int blocks = 0;
        if (!configure(mma_kernel<8, C, true>, bytes) ||
            cudaFuncGetAttributes(&attr, mma_kernel<8, C, true>) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, mma_kernel<8, C, true>, 128, bytes) != cudaSuccess) return false;
        three_stage_ready<C>.store(blocks >= 3 && attr.localSizeBytes == 0,
                                   std::memory_order_relaxed);
        return true;
    };
    auto configure_tile = [&]<unsigned T>() {
        bool ok = configure(mma_kernel<T>, sizeof(Stage<T>)) &&
                  configure(mma_kernel<T, Code::plain8>, sizeof(Stage<T>)) &&
                  configure(mma_kernel<T, Code::t3>, sizeof(Stage<T>)) &&
                  configure(mma_kernel<T, Code::t4>, sizeof(Stage<T>)) &&
                  configure(mma_kernel<T, Code::t5>, sizeof(Stage<T>)) &&
                  configure(mma_kernel<T, Code::t6>, sizeof(Stage<T>)) &&
                  configure(routed_kernel<T>, sizeof(Stage<T>));
        if constexpr (T >= 16u) {
            ok = ok &&
                 configure(dense_fast_kernel<T, Code::plain8, false>, sizeof(DenseFastStage<T, Code::plain8>)) &&
                 configure(dense_fast_kernel<T, Code::plain8, true>, sizeof(DenseFastStage<T, Code::plain8>)) &&
                 configure(dense_fast_kernel<T, Code::t3, false>, sizeof(DenseFastStage<T, Code::t3>)) &&
                 configure(dense_fast_kernel<T, Code::t4, false>, sizeof(DenseFastStage<T, Code::t4>)) &&
                 configure(dense_fast_kernel<T, Code::t3, true>, sizeof(DenseFastStage<T, Code::t3>)) &&
                 configure(dense_fast_kernel<T, Code::t4, true>, sizeof(DenseFastStage<T, Code::t4>)) &&
                 configure(dense_fast_kernel<T, Code::t5, false>, sizeof(DenseFastStage<T, Code::t5>)) &&
                 configure(dense_fast_kernel<T, Code::t5, true>, sizeof(DenseFastStage<T, Code::t5>)) &&
                 configure(dense_fast_kernel<T, Code::t6, false>, sizeof(DenseFastStage<T, Code::t6>)) &&
                 configure(dense_fast_kernel<T, Code::t6, true>, sizeof(DenseFastStage<T, Code::t6>));
        }
        return ok;
    };
    if (!configure(dense_fast_kernel<128, Code::plain8, false>, sizeof(DenseFastStage<128, Code::plain8>)) ||
        !configure(dense_fast_kernel<128, Code::t2, false>, sizeof(DenseFastStage<128, Code::t2>)) ||
        !configure(dense_fast_kernel<128, Code::t3, false>, sizeof(DenseFastStage<128, Code::t3>)) ||
        !configure(dense_fast_kernel<128, Code::t4, false>, sizeof(DenseFastStage<128, Code::t4>)) ||
        !configure(dense_fast_kernel<128, Code::t5, false>, sizeof(DenseFastStage<128, Code::t5>)) ||
        !configure(dense_fast_kernel<128, Code::t6, false>, sizeof(DenseFastStage<128, Code::t6>)))
        return Status::Invalid;
    if (!prefill::configure()) return Status::Invalid;
#if HDLAB_FAST_FMAD
    auto configure_u8 = [](auto kernel, int bytes = sizeof(PrefillU8Stage)) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    bytes) == cudaSuccess &&
               cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    };
    auto configure_packed = [&]<Code C, bool Bf16, bool Compact>() {
        return configure_u8(dense_packed_imma64_2x2_kernel<C, Bf16, Compact>, sizeof(PrefillPacked64Stage)) &&
               configure(dense_packed_imma128_2x2_kernel<C, Bf16, Compact>, sizeof(PrefillPackedStage));
    };
    if (!configure_u8(dense_u8s8_imma128_kernel<false>) ||
        !configure_u8(dense_u8s8_imma128_kernel<true>) ||
        !configure_u8(dense_u8s8_imma128_kernel<true,true>) ||
        !configure_u8(dense_u8s8_imma128_kernel<false,true>) ||
        !configure(dense_packed_imma128_2x2_kernel<Code::t2, false, false>, sizeof(PrefillPackedStage)) ||
        !configure(dense_packed_imma128_2x2_kernel<Code::t2, false, true>, sizeof(PrefillPackedStage)) ||
        !configure(dense_packed_imma128_2x2_kernel<Code::t2, true, false>, sizeof(PrefillPackedStage)) ||
        !configure(dense_packed_imma128_2x2_kernel<Code::t2, true, true>, sizeof(PrefillPackedStage)) ||
        !configure_packed.template operator()<Code::t3, false, false>() ||
        !configure_packed.template operator()<Code::t3, false, true>() ||
        !configure_packed.template operator()<Code::t3, true, false>() ||
        !configure_packed.template operator()<Code::t3, true, true>() ||
        !configure_packed.template operator()<Code::t4, false, false>() ||
        !configure_packed.template operator()<Code::t4, false, true>() ||
        !configure_packed.template operator()<Code::t4, true, false>() ||
        !configure_packed.template operator()<Code::t4, true, true>() ||
        !configure_u8(dense_u8s8_imma128_2x2_kernel<true>, sizeof(PrefillU8Storage<3>)) ||
        !configure_u8(dense_u8s8_imma128_2x2_kernel<false>, sizeof(PrefillU8Storage<3>))) return Status::Invalid;
#else
    if (cudaFuncSetAttribute(dense_u8s8_imma128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sizeof(PrefillU8Stage)) != cudaSuccess ||
        cudaFuncSetAttribute(dense_u8s8_imma128_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) return Status::Invalid;
#endif
    auto configure_max_shared = [](auto kernel) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    };
    auto configure_stream = [](auto kernel, int carveout = 25) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) == cudaSuccess;
    };
    auto configure_stream_tile = [&]<unsigned T>() {
        auto one = [&]<Code C>() {
            bool ok = configure_stream(dense_stream_kernel<T, C, 1u, false, false>) &&
                      configure_stream(dense_stream_kernel<T, C, 1u, true, false>) &&
                      configure_stream(dense_stream_kernel<T, C, 2u, false, false>) &&
                      configure_stream(dense_stream_kernel<T, C, 2u, true, false>);
            if constexpr (T == 8u) {
                ok = ok &&
                     configure_stream(dense_stream_kernel<8u, C, 4u, false, false>) &&
                     configure_stream(dense_stream_kernel<8u, C, 4u, true, false>);
            }
            return ok;
        };
        return one.template operator()<Code::plain8>() &&
               one.template operator()<Code::t2>() &&
               one.template operator()<Code::t3>() &&
               one.template operator()<Code::t4>() &&
               one.template operator()<Code::t5>() &&
               one.template operator()<Code::t6>() &&
               configure_stream(dense_stream_kernel<T, Code::invalid, 1u, false>) &&
               configure_stream(dense_stream_kernel<T, Code::invalid, 1u, true>);
    };
    auto configure_stream_variants = [&]<Code C>() {
        auto compact = [&]<unsigned T>() {
            return configure_stream(dense_stream_kernel<T, C, 1, false, false, false, true>) &&
                   configure_stream(dense_stream_kernel<T, C, 1, true, false, false, true>);
        };
        // Two T=32 WK=2 blocks need more than SM86's 32 KiB partition.
        return compact.template operator()<8>() && compact.template operator()<16>() &&
               compact.template operator()<32>() &&
               configure_stream(dense_stream_kernel<16u, C, 1u, true, false, true>) &&
               configure_stream(dense_stream_kernel<16u, C, 2u, true, false, true>) &&
               configure_stream(dense_stream_kernel<32u, C, 1u, true, false, true>) &&
               configure_stream(dense_stream_kernel<32u, C, 2u, true, false, true>, 40);
    };
    if (!configure_stream_variants.template operator()<Code::t2>() ||
        !configure_stream_variants.template operator()<Code::t3>() ||
        !configure_stream_variants.template operator()<Code::t4>() ||
        !configure_stream_variants.template operator()<Code::t5>() ||
        !configure_stream_variants.template operator()<Code::t6>() ||
        !configure_stream_variants.template operator()<Code::plain8>() ||
        !configure_stream_tile.template operator()<8u>() ||
        !configure_stream_tile.template operator()<16u>() ||
        !configure_stream(dense_stream_kernel<32u, Code::t2, 1u, false, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t2, 1u, true, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t2, 2u, false, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t2, 2u, true, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t3, 1u, false, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t4, 1u, false, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t3, 1u, true, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t4, 1u, true, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::t3, 2u, false, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t4, 2u, false, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t3, 2u, true, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t4, 2u, true, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t5, 2u, true>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::t6, 2u, true>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::plain8, 1u, false, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::plain8, 1u, true, false>) ||
        !configure_stream(dense_stream_kernel<32u, Code::plain8, 2u, false, false>, 40) ||
        !configure_stream(dense_stream_kernel<32u, Code::plain8, 2u, true, false>, 40) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 1u, false, true>) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 1u, true, true>) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 2u, false, true>) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 2u, true, true>) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 4u, false, true>) ||
        !configure_stream(dense_stream_kernel<8u, Code::t5, 4u, true, true>)) return Status::Invalid;
#if HDLAB_FAST_FMAD
    if (!configure_max_shared(packed_gemv_kernel<Code::t4, 1, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t4, 4, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t4, 1, true>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t4, 4, true>)) return Status::Invalid;
#endif
    if (!configure_max_shared(packed_gemv_kernel<Code::t5, 1, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t5, 4, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t5, 1, true>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t5, 4, true>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t6, 1, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t6, 4, false>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t6, 1, true>) ||
        !configure_max_shared(packed_gemv_kernel<Code::t6, 4, true>)) return Status::Invalid;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if (!configure(rht_reg128_n1_fused_kernel) || !configure(rht_reg512_n1_fused_kernel) ||
        !configure(rht_reg2048_n1_fused_kernel)) return Status::Invalid;
#endif
    if (!configure(rht_reg_tile_kernel<512>) || !configure(rht_reg_tile_kernel<2048>) ||
#if HDLAB_FAST_FMAD
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
        !configure_stream(plain8_gemv_n1_128t_sk_atomic<true>) ||
        !configure_stream(plain8_gemv_n1_128t_sk_atomic<false>) ||
#endif
        !configure_stream(plain8_gemv_n1_wk2) ||
        !configure_stream(plain8_gemv_n1_sk_atomic<true>) ||
        !configure_stream(plain8_gemv_n1_sk_atomic<false>) ||
        !configure(rht_reg512_pair_kernel) ||
#endif
        !configure(rht_reg512_decode_kernel) || !configure(rht_reg512_kernel) || !configure(rht_reg512_wide_kernel<16>) ||
        !configure(rht_reg512_wide_kernel<32>) ||
        !configure(rht_reg512_wide_kernel<16, SwigluInput>) ||
        !configure(rht_reg512_wide_kernel<24, SwigluInput>) ||
        !configure(rht_reg4096_kernel) || !configure(rht_reg1024_kernel) ||
#if HDLAB_FAST_FMAD
        !configure(rht_reg2048_kernel<false, true>) ||
#endif
        !configure(rht_reg2048_kernel<false>) || !configure(rht_reg2048_kernel<true>) ||
        !configure_stream(plain8_wide_gemv) || !configure(rht_small_n_kernel) || !configure(plain8_gemv_kernel<1>) ||
        !configure(plain8_gemv_k4_kernel<1, false>) || !configure(plain8_gemv_k4_kernel<4, false>) ||
        !configure(plain8_gemv_k4_kernel<8, false>) || !configure(plain8_gemv_k4_kernel<1, true>) ||
        !configure(plain8_gemv_k4_kernel<4, true>) || !configure(plain8_gemv_k4_kernel<8, true>) ||
        !configure(canonical_i8) || !configure(rht_hq) || !configure(rht_rot_amax) ||
        !configure(swiglu_tile_kernel) || !configure(rht_quantize) || !configure(moe_combine) || !configure(independent_rht) ||
        !configure(mma_kernel<8, Code::t5, false, true>, sizeof(Stage<8>)) ||
        !configure(mma_kernel<8, Code::t5, true, true>, sizeof(Stage<8>) + dense_prefix<Code::t5>()) ||
        !configure_dense.template operator()<Code::plain8>() ||
        !configure_dense.template operator()<Code::t2>() ||
        !configure_dense.template operator()<Code::t3>() ||
        !configure_dense.template operator()<Code::t4>() ||
        !configure_dense.template operator()<Code::t5>() ||
        !configure_dense.template operator()<Code::t6>() ||
        !configure_tile.template operator()<8>() ||
        !configure_tile.template operator()<16>() || !configure_tile.template operator()<32>() ||
        !configure_tile.template operator()<64>()) return Status::Invalid;
    auto gemv_kernels = [&]<uint32_t... C>(std::integer_sequence<uint32_t, C...>) {
        return (configure(quant::detail::grouped<F::FitqPacked, C, IdentityEpilogue>) && ...);
    };
    return gemv_kernels(std::make_integer_sequence<uint32_t, 7>{}) &&
           configure(quant::detail::grouped<F::Plain8, 0, IdentityEpilogue>) &&
           configure(quant::detail::reduce_routes) ? Status::Ok : Status::Invalid;
#else
    return Status::Unsupported;
#endif
}

// Called at stream setup only. Lack of a persisting cache is a no-op.
Status bind_l2_window([[maybe_unused]] Workspace prefix) {
#ifdef __CUDACC__
    if (!prefix.data || !prefix.bytes) return Status::Invalid;
    int device, capacity, limit;
    if (cudaGetDevice(&device) != cudaSuccess) return Status::Invalid;
    if (cudaDeviceGetAttribute(&capacity, cudaDevAttrMaxPersistingL2CacheSize, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxAccessPolicyWindowSize, device) != cudaSuccess ||
        capacity <= 0 || limit <= 0) return Status::Ok;
    cudaStreamAttrValue attr{};
    auto& window = attr.accessPolicyWindow;
    window.base_ptr = prefix.data;
    window.num_bytes = std::min<uint64_t>({prefix.bytes, 8ULL << 20, uint64_t(limit), uint64_t(capacity)});
    window.hitRatio = 1.0f;
    window.hitProp = cudaAccessPropertyPersisting;
    window.missProp = cudaAccessPropertyNormal;
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, window.num_bytes) != cudaSuccess) return Status::Ok;
    const auto status = cudaStreamSetAttribute(static_cast<cudaStream_t>(prefix.stream),
                                              cudaStreamAttributeAccessPolicyWindow, &attr);
    return status == cudaSuccess || status == cudaErrorNotSupported ? Status::Ok : Status::Invalid;
#else
    return Status::Unsupported;
#endif
}
} // namespace hdlab::fitq10

#if defined(__CUDACC__) && HDLAB_FAST_FMAD && defined(HDLAB_TEST_DENSE_128T)
namespace hdlab::fitq10::sm80 {
// Bypass the production size threshold and cached toggles for partial-tile tests.
cudaError_t test_dense_128t(SegTab table, RhtRows x, uint4* weights, float* candidate, uint16_t* packed) {
    const unsigned kt = x.stride / 64;
    const unsigned chunks = table.segments[0].output.columns / M_CTA;
    unpack_dense_u8_kernel<<<dim3(chunks, ceil_div(kt, 2u)), 256>>>(table, weights, nullptr, kt);
    const dim3 grid(chunks, ceil_div(x.rows, 128u));
    const auto code = table.segments[0].weight.layout.code;
    if (code == Code::t3)
        dense_packed_imma128_2x2_kernel<Code::t3, false><<<grid, 128, sizeof(PrefillPackedStage)>>>(table, x, nullptr, false);
    else if (code == Code::t4)
        dense_packed_imma128_2x2_kernel<Code::t4, false><<<grid, 128, sizeof(PrefillPackedStage)>>>(table, x, nullptr, false);
    else
        dense_u8s8_imma128_kernel<true><<<grid, 256, sizeof(PrefillU8Stage)>>>(table, x, weights, nullptr, true);
    table.segments[0].output.data = candidate;
    dense_u8s8_imma128_2x2_kernel<<<grid, 128, sizeof(PrefillU8Storage<3>)>>>(table, x, weights, nullptr);
    auto& dst = table.segments[0].output;
    dst = {packed, dst.bytes/2, dst.stride_bytes/2, dst.rows, dst.columns, 8, Dtype::Bf16};
    dense_u8s8_imma128_2x2_kernel<true><<<grid, 128, sizeof(PrefillU8Storage<3>)>>>(table, x, weights, nullptr, true);
    dst.data = packed + size_t(dst.rows) * dst.columns;
    if (code == Code::t3)
        dense_packed_imma128_2x2_kernel<Code::t3, true><<<grid, 128, sizeof(PrefillPackedStage)>>>(table, x, nullptr, true);
    else if (code == Code::t4)
        dense_packed_imma128_2x2_kernel<Code::t4, true><<<grid, 128, sizeof(PrefillPackedStage)>>>(table, x, nullptr, true);
    else
        dense_u8s8_imma128_kernel<true,true><<<grid, 256, sizeof(PrefillU8Stage)>>>(table, x, weights, nullptr, true, false);
    return cudaGetLastError();
}
} // namespace hdlab::fitq10::sm80
#endif
