#pragma once

#include "quant/fitq10/fitq10_sm80.cuh"
#include "quant/fitq10/fitq10_prequant.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace hdlab::fitq10_lin {

struct WeightView {
    fitq10::Sm80Weight w{};

    uint32_t N() const noexcept { return w.layout.rows; }
    uint32_t K() const noexcept { return w.layout.columns; }
    bool valid() const noexcept {
        return w.data != nullptr && w.layout.rows != 0 && w.layout.columns != 0 &&
               w.layout.code != fitq10::Code::invalid;
    }
};

// Fallback for projections outside the dense stream.
constexpr unsigned packed_splits(unsigned sms, uint64_t blocks, unsigned kt) {
    if (!blocks || blocks >= sms) return 1u;
    return std::max(1u, std::min({8u, kt / 12u, 1u + unsigned((sms - 1u) / blocks)}));
}

inline uint32_t choose_splits(const fitq10::SegTab& tab, uint32_t M,
                              uint64_t ws_bytes, unsigned sms,
                              fitq10::Mode mode) {
    if (!tab.count) return 1u;
    auto code = tab.segments[0].weight.layout.code;
    for (unsigned i = 1; i < tab.count; ++i)
        if (tab.segments[i].weight.layout.code != code) code = fitq10::Code::invalid;
    if (M <= 32u && mode == fitq10::Mode::Fast && fitq10::sm80::packed_stream_code(code)) {
        if (const auto n = fitq10::sm80::packed_stream_splits(tab, sms, ws_bytes)) return n;
    }
    if (mode == fitq10::Mode::Fast && tab.count > 1 && M > 0 && M <= 32u && sms > 0 &&
        fitq10::sm80::dense_code(tab) == fitq10::Code::invalid) {
        unsigned chunks = 0;
        for (unsigned i = 0; i < tab.count; ++i) {
            const auto& seg = tab.segments[i];
            if (seg.swiglu || !fitq10::sm80::mixed_stream_weight(seg.weight)) return 1u;
            chunks += seg.weight.layout.n_tiles();
        }
        const unsigned tile = fitq10::sm80::dense_tile(M, chunks);
        if (tile > 16u) return 1u;
        // Mixed streams use WK=1. Count both row tiles before splitting K.
        const uint64_t blocks = chunks * ceil_div(uint64_t(M), uint64_t(tile));
        if (!blocks) return 1u;
        const auto k_tiles = tab.segments[0].weight.layout.k_tiles();
        const auto limit = std::min<uint64_t>({4ull, (3ull * sms) / blocks, k_tiles / 16ull});
        for (unsigned n = unsigned(limit); n > 1; --n)
            if (fitq10::workspace_bytes(tab, {mode, n}) <= ws_bytes) return n;
        return 1u;
    }
    if (M > 8u || sms == 0u) return 1u;
    uint64_t total_chunks = 0;
    for (uint32_t i = 0; i < tab.count; ++i)
        total_chunks += tab.segments[i].weight.layout.n_tiles();
    const uint64_t blocks = total_chunks * ceil_div(uint64_t(M), 8ull);
    if (blocks >= uint64_t(sms) * 2ull) return 1u;
    const uint32_t k_tiles = tab.segments[0].weight.layout.k_tiles();
    if (fitq10::sm80::packed_stream_code(code)) {
        for (unsigned n = packed_splits(sms, blocks, k_tiles); n > 1; --n)
            if (fitq10::workspace_bytes(tab, {mode, n}) <= ws_bytes) return n;
        return 1u;
    }
    constexpr uint32_t kCandidates[4] = {4u, 3u, 2u, 1u};
    for (uint32_t s : kCandidates) {
        if (s > 1u && blocks * s > uint64_t(sms) * 4ull) continue;
        if (s > 1u && k_tiles / s < 16u) continue;
        if (fitq10::workspace_bytes(tab, {mode, s}) <= ws_bytes) return s;
    }
    return 1u;
}

#ifdef __CUDACC__

static __global__ __launch_bounds__(256)
void bf16_to_f32_vec_kernel(const __nv_bfloat16* __restrict__ src,
                                   float* __restrict__ dst,
                                   uint64_t n) {
    const uint64_t idx4 = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (idx4 + 3ull < n) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + idx4);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f0 = __bfloat1622float2(lo);
        const float2 f1 = __bfloat1622float2(hi);
        *reinterpret_cast<float4*>(dst + idx4) = make_float4(f0.x, f0.y, f1.x, f1.y);
        return;
    }
    for (uint64_t i = idx4; i < n; ++i) dst[i] = __bfloat162float(src[i]);
}

static __global__ __launch_bounds__(256)
void f32_to_bf16_vec_kernel(const float* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst,
                                   uint64_t n) {
    const uint64_t idx4 = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4ull;
    if (idx4 + 3ull < n) {
        const float4 f = *reinterpret_cast<const float4*>(src + idx4);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(f.x, f.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(f.z, f.w);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&lo);
        raw.y = *reinterpret_cast<const uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(dst + idx4) = raw;
        return;
    }
    for (uint64_t i = idx4; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
}

inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

struct ProfEvents {
    void* ev_a{};
    void* ev_b{};
    void* ev_c{};
    void* ev_d{};
    double* conv_ms{};
    double* gemm_ms{};
};

inline bool can_direct_bf16(fitq10::Mode mode, const WeightView* ws,
                            __nv_bfloat16* const* outs, uint32_t count, uint32_t M) {
    if (mode != fitq10::Mode::Fast || count == 0u || M == 0u) return false;
    const auto c0 = ws[0].w.layout.code;
    if (!fitq10::sm80::stream_code(c0)) return false;
    bool mixed = false;
    for (unsigned i = 1; i < count; ++i) mixed |= ws[i].w.layout.code != c0;
    unsigned chunks = 0;
    // Compact packets are supported only for single-segment projections.
    bool compact = fitq10::sm80::token_tile(M) <= 32;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    compact |= c0 == fitq10::Code::t2 || c0 == fitq10::Code::t3 || c0 == fitq10::Code::t4;
#endif
    constexpr unsigned chunk = fitq10::sm80::M_CTA;
    const unsigned multiple = count == 1 && compact ? chunk / 2 : chunk;
    for (uint32_t i = 0; i < count; ++i) {
        if (mixed) {
            if (!fitq10::sm80::mixed_stream_weight(ws[i].w)) return false;
            chunks += ws[i].N() / chunk;
        }
        if (ws[i].N() % multiple) return false;
        if ((uintptr_t(outs[i]) & 7u) != 0u) return false;
    }
    return !mixed || fitq10::sm80::dense_tile(M, chunks) <= 16u;
}

struct HomogeneousSubgroups {
    uint32_t count{};
    uint32_t seg_counts[8]{};
    uint32_t indices[8][8]{};
};

// Partition a mixed-code group sharing one input RHT transform into homogeneous
// code subgroups eligible for direct BF16 output with splits == 1.
inline bool build_direct_bf16_subgroups(fitq10::Mode mode, const WeightView* ws,
                                        __nv_bfloat16* const* outs, uint32_t count,
                                        uint32_t M, uint64_t src_id,
                                        HomogeneousSubgroups& groups) {
    groups = {};
    if (mode != fitq10::Mode::Fast || count <= 1u || count > 8u || M == 0u) return false;
    if (!ws[0].valid()) return false;
    const uint32_t K = ws[0].K();
    const auto spec = ws[0].w.group(src_id, 0u, 0u);
    const auto c0 = ws[0].w.layout.code;
    bool mixed = false;
    for (uint32_t i = 0u; i < count; ++i) {
        if (!ws[i].valid() || ws[i].K() != K || ws[i].w.rot_out > 128u) return false;
        if (ws[i].w.group(src_id, 0u, 0u) != spec) return false;
        mixed |= (ws[i].w.layout.code != c0);
    }
    if (!mixed) return false;

    constexpr uint32_t chunk = fitq10::sm80::M_CTA;
    bool visited[8]{};
    for (uint32_t i = 0u; i < count; ++i) {
        if (visited[i]) continue;
        const auto code = ws[i].w.layout.code;
        const bool compact_i = (ws[i].N() % chunk) != 0u;
        const uint32_t g = groups.count++;
        WeightView sub_ws[8]{};
        __nv_bfloat16* sub_outs[8]{};
        uint32_t sub_n = 0u;
        for (uint32_t j = i; j < count; ++j) {
            if (visited[j] || ws[j].w.layout.code != code) continue;
            const bool compact_j = (ws[j].N() % chunk) != 0u;
            // Compact packets (N % M_CTA == M_CTA/2) are valid only as single-segment dispatches.
            if (compact_i != compact_j || (compact_i && sub_n > 0u)) continue;
            visited[j] = true;
            groups.indices[g][sub_n] = j;
            sub_ws[sub_n] = ws[j];
            sub_outs[sub_n] = outs[j];
            ++sub_n;
        }
        groups.seg_counts[g] = sub_n;
        if (!can_direct_bf16(mode, sub_ws, sub_outs, sub_n, M)) return false;
    }
    return groups.count > 1u;
}

inline bool can_direct_bf16_subgroups(fitq10::Mode mode, const WeightView* ws,
                                      __nv_bfloat16* const* outs, uint32_t count,
                                      uint32_t M, uint64_t src_id) {
    HomogeneousSubgroups groups{};
    return build_direct_bf16_subgroups(mode, ws, outs, count, M, src_id, groups);
}

inline bool fuse_opt() {
    static const bool enabled = [] {
        const char* value = std::getenv("HDLAB_FITQ_FUSE_OPT");
        return !value || value[0] != '0';
    }();
    return enabled;
}

// A plan-only call validates the same segment table and split selection as
// its consumer, without submitting any CUDA work or touching the workspace.
template<class OutT>
inline bool launch_group(cudaStream_t st,
                         fitq10::Mode mode,
                         unsigned sms,
                         const WeightView* ws,
                         OutT* const* outs,
                         uint32_t count,
                         const __nv_bfloat16* x_bf16,
                         uint32_t M,
                         uint64_t src_id,
                         float* f32_in,
                         uint64_t f32_in_elems,
                         float* f32_out,
                         uint64_t f32_out_elems,
                         void* fitq_ws,
                         uint64_t fitq_ws_bytes,
                         const ProfEvents* prof = nullptr,
                         unsigned prequantized_splits = 0,
                         fitq10::sm80::PrequantPlan* plan_only = nullptr) {
    static_assert(std::is_same_v<OutT, float> || std::is_same_v<OutT, __nv_bfloat16>);
    if (M == 0u || count == 0u) return true;
    if (count > 8u || !ws || !outs || !f32_in || !fitq_ws) return false;
    const uint32_t K = ws[0].K();
    const uint64_t in_elems = uint64_t(M) * K;
    if (in_elems > f32_in_elems) return false;
    if ((uintptr_t(f32_in) & 15u) != 0u) return false;
    const bool need_in_conv = (x_bf16 != nullptr);
    if (need_in_conv && (uintptr_t(x_bf16) & 7u) != 0u) return false;

    bool direct_bf16 = false;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
#if HDLAB_FAST_FMAD
        direct_bf16 = can_direct_bf16(mode, ws, outs, count, M);
#endif
    }

    if (plan_only || prequantized_splits) {
        if (need_in_conv || mode != fitq10::Mode::Fast) return false;
        if (plan_only && (prof || prequantized_splits)) return false;
    }
    if (prof && prof->ev_a) cudaEventRecord(static_cast<cudaEvent_t>(prof->ev_a), st);
    if (need_in_conv) {
        const uint64_t vec_threads = (in_elems + 3ull) / 4ull;
        bf16_to_f32_vec_kernel<<<uint32_t((vec_threads + 255ull) / 256ull), 256, 0, st>>>(
            x_bf16, f32_in, in_elems);
    }
    if (prof && prof->ev_b) cudaEventRecord(static_cast<cudaEvent_t>(prof->ev_b), st);

    const MatrixView in_v{f32_in, in_elems * sizeof(float), uint64_t(K) * sizeof(float),
                          M, K, 16u, Dtype::F32};
    const Workspace scratch{fitq_ws, fitq_ws_bytes, st};
    const auto spec = ws[0].w.group(src_id, 0u, 0u);

    bool did_split_prequant = false;
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    // Mixed-code groups outside single-kernel dense_tile<=16 (e.g. t4+t5 prefill):
    // share 1x RHT input prequantization (splits == 1) and dispatch homogeneous
    // direct-BF16 code subgroups with zero f32_out roundtrips and zero register spills.
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        HomogeneousSubgroups subgroups{};
        if (count > 1u && !direct_bf16 && mode == fitq10::Mode::Fast &&
            build_direct_bf16_subgroups(mode, ws, outs, count, M, src_id, subgroups)) {
            if (prequantized_splits > 1u) return false;
            if (!sms) sms = fitq10::sm80::decode_sms();
            auto fill_subtab = [&](uint32_t g, fitq10::SegTab& stab) -> bool {
                stab = fitq10::SegTab{};
                for (uint32_t s = 0u; s < subgroups.seg_counts[g]; ++s) {
                    const uint32_t idx = subgroups.indices[g][s];
                    const uint32_t N = ws[idx].N();
                    const uint64_t seg_elems = uint64_t(M) * N;
                    const MatrixView out_v{outs[idx], seg_elems * sizeof(uint16_t),
                                           uint64_t(N) * sizeof(uint16_t), M, N, 8u, Dtype::Bf16};
                    if (stab.append(spec, {ws[idx].w, out_v, false}) != DispatchStatus::Ok) return false;
                }
                return true;
            };
            fitq10::sm80::PrequantPlan shared_plan{};
            for (uint32_t g = 0u; g < subgroups.count; ++g) {
                fitq10::SegTab stab{};
                if (!fill_subtab(g, stab)) return false;
                fitq10::LaunchOptions lopt{};
                lopt.mode = mode;
                lopt.splits = 1u;
                if (M > 32u) lopt.linear_sms = sms;
                const auto p = fitq10::sm80::prequant_plan(stab, scratch, lopt);
                if (!p.ok || p.splits != 1u || p.num_cnt != 0u) return false;
                if (g == 0u) {
                    shared_plan = p;
                } else if (p.x.xq != shared_plan.x.xq || p.x.xamax != shared_plan.x.xamax ||
                           p.x.xsum != shared_plan.x.xsum || p.x.stride != shared_plan.x.stride ||
                           p.x.rows != shared_plan.x.rows) {
                    return false;
                }
            }
            if (plan_only) {
                *plan_only = shared_plan;
                return true;
            }
            did_split_prequant = true;
            fitq10::sm80::PrequantPlan pq{};
            for (uint32_t g = 0u; g < subgroups.count; ++g) {
                fitq10::SegTab stab{};
                if (!fill_subtab(g, stab)) return false;
                fitq10::LaunchOptions lopt{};
                lopt.mode = mode;
                lopt.splits = 1u;
                if (M > 32u) lopt.linear_sms = sms;
                if (g == 0u && !prequantized_splits) {
                    if (fitq10::sm80::launch_prequant_rht(in_v, stab, scratch, lopt, pq) != DispatchStatus::Ok)
                        return false;
                    if (!pq.ok || pq.splits != 1u) return false;
                }
                lopt.prequantized = true;
                lopt.splits = 1u;
                if (fitq10::integer_mma(in_v, stab, scratch, lopt) != DispatchStatus::Ok) return false;
            }
        }
    }
#endif

    // Fallback for mixed-code groups that cannot share a common RHT prequant plan
    // (e.g. mismatched input signs/rotations or non-stream codes).
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (!did_split_prequant && count > 1u && !direct_bf16 && !plan_only && !prequantized_splits &&
            mode == fitq10::Mode::Fast) {
            bool any_mixed = false;
            const auto c0 = ws[0].w.layout.code;
            for (uint32_t i = 1u; i < count; ++i) any_mixed |= (ws[i].w.layout.code != c0);
            if (any_mixed) {
                did_split_prequant = true;
                for (uint32_t i = 0u; i < count; ++i) {
                    if (!launch_group<OutT>(st, mode, sms, &ws[i], &outs[i], 1u, nullptr, M, src_id + i,
                                            f32_in, f32_in_elems, f32_out, f32_out_elems,
                                            fitq_ws, fitq_ws_bytes, nullptr, 0u, nullptr))
                        return false;
                }
            }
        }
    }

    // Bound the legacy unpack buffer to one segment. Direct T4 shares the entire grid.
#if HDLAB_FAST_FMAD && !defined(HDLAB_QWEN38_SCALED_TEST)
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        const auto c0 = ws[0].w.layout.code;
        if (!did_split_prequant && direct_bf16 && count > 1u && M >= 512u &&
            (c0 == fitq10::Code::t2 || c0 == fitq10::Code::t3 || c0 == fitq10::Code::t4) &&
            !fitq10::wide_prefill_direct(c0)) {
            uint64_t sum_chunks = 0;
            for (uint32_t i = 0; i < count; ++i) sum_chunks += ws[i].w.layout.n_tiles();
            const uint64_t kt = ceil_div(uint64_t(K), 64ull);
            const uint64_t est_rht = align256(uint64_t(M) * kt * 64ull + uint64_t(M) * 8ull);
            const uint64_t need_all = sum_chunks * 128ull * kt * 64ull;
            if (est_rht + need_all > fitq_ws_bytes) {
                if (plan_only || prequantized_splits) return false;
                did_split_prequant = true;
                fitq10::sm80::PrequantPlan pq{};
                for (uint32_t i = 0; i < count; ++i) {
                    const uint32_t N = ws[i].N();
                    const uint64_t seg_elems = uint64_t(M) * N;
                    fitq10::SegTab stab{};
                    const MatrixView out_v{outs[i], seg_elems * sizeof(uint16_t),
                                           uint64_t(N) * sizeof(uint16_t), M, N, 8u, Dtype::Bf16};
                    if (stab.append(spec, {ws[i].w, out_v, false}) != DispatchStatus::Ok) return false;
                    fitq10::LaunchOptions lopt{};
                    lopt.mode = mode;
                    lopt.splits = 1u;
                    if (i == 0u) {
                        if (fitq10::sm80::launch_prequant_rht(in_v, stab, scratch, lopt, pq) != DispatchStatus::Ok)
                            return false;
                    }
                    lopt.prequantized = true;
                    lopt.splits = pq.splits;
                    if (fitq10::integer_mma(in_v, stab, scratch, lopt) != DispatchStatus::Ok) return false;
                }
            }
        }
    }
#endif

    float* tmp_ptrs[8]{};
    if (!did_split_prequant) {
        fitq10::SegTab tab{};
        uint64_t f32_cur = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (!ws[i].valid() || ws[i].K() != K) return false;
            const uint32_t N = ws[i].N();
            const uint64_t seg_elems = uint64_t(M) * N;
            if constexpr (std::is_same_v<OutT, float>) {
                const MatrixView out_v{outs[i], seg_elems * sizeof(float),
                                       uint64_t(N) * sizeof(float), M, N, 16u, Dtype::F32};
                if (tab.append(spec, {ws[i].w, out_v, false}) != DispatchStatus::Ok) return false;
            } else if (direct_bf16) {
                const MatrixView out_v{outs[i], seg_elems * sizeof(uint16_t),
                                       uint64_t(N) * sizeof(uint16_t), M, N, 8u, Dtype::Bf16};
                if (tab.append(spec, {ws[i].w, out_v, false}) != DispatchStatus::Ok) return false;
            } else {
                if (!f32_out) return false;
                const uint64_t aligned_off = align256(f32_cur * sizeof(float)) / sizeof(float);
                if (aligned_off + seg_elems > f32_out_elems) return false;
                float* dst_f32 = f32_out + aligned_off;
                f32_cur = aligned_off + seg_elems;
                tmp_ptrs[i] = dst_f32;
                const MatrixView out_v{dst_f32, seg_elems * sizeof(float),
                                       uint64_t(N) * sizeof(float), M, N, 16u, Dtype::F32};
                if (tab.append(spec, {ws[i].w, out_v, false}) != DispatchStatus::Ok) return false;
            }
        }
        if (!sms) sms = fitq10::sm80::decode_sms();
        fitq10::LaunchOptions lopt{};
        lopt.mode = mode;
        lopt.prequantized = prequantized_splits != 0;
        lopt.splits = prequantized_splits ? prequantized_splits : choose_splits(tab, M, fitq_ws_bytes, sms, mode);
        if (M > 32u) lopt.linear_sms = sms;
        if (plan_only) {
            *plan_only = fitq10::sm80::prequant_plan(tab, scratch, lopt);
            return plan_only->ok;
        }
        if (fitq10::integer_mma(in_v, tab, scratch, lopt) != DispatchStatus::Ok) return false;
    }
    if (prof && prof->ev_c) cudaEventRecord(static_cast<cudaEvent_t>(prof->ev_c), st);

    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (!direct_bf16 && !did_split_prequant) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t seg_elems = uint64_t(M) * ws[i].N();
                const uint64_t out_vec = (seg_elems + 3ull) / 4ull;
                f32_to_bf16_vec_kernel<<<uint32_t((out_vec + 255ull) / 256ull), 256, 0, st>>>(
                    tmp_ptrs[i], outs[i], seg_elems);
            }
        }
    }
    if (prof && prof->ev_d) {
        cudaEventRecord(static_cast<cudaEvent_t>(prof->ev_d), st);
        cudaEventSynchronize(static_cast<cudaEvent_t>(prof->ev_d));
        float m0 = 0.f, m1 = 0.f, m2 = 0.f;
        cudaEventElapsedTime(&m0, static_cast<cudaEvent_t>(prof->ev_a), static_cast<cudaEvent_t>(prof->ev_b));
        cudaEventElapsedTime(&m1, static_cast<cudaEvent_t>(prof->ev_b), static_cast<cudaEvent_t>(prof->ev_c));
        cudaEventElapsedTime(&m2, static_cast<cudaEvent_t>(prof->ev_c), static_cast<cudaEvent_t>(prof->ev_d));
        if (prof->conv_ms) *prof->conv_ms += double(m0) + double(m2);
        if (prof->gemm_ms) *prof->gemm_ms += double(m1);
    }
    return cudaGetLastError() == cudaSuccess;
}

template<class OutT>
inline bool launch_linear(cudaStream_t st,
                          fitq10::Mode mode,
                          unsigned sms,
                          const WeightView& w,
                          const __nv_bfloat16* x_bf16,
                          uint32_t M,
                          uint64_t src_id,
                          OutT* out,
                          float* f32_in,
                          uint64_t f32_in_elems,
                          float* f32_out,
                          uint64_t f32_out_elems,
                          void* fitq_ws,
                          uint64_t fitq_ws_bytes,
                          const ProfEvents* prof = nullptr) {
    OutT* outs[1]{out};
    return launch_group<OutT>(st, mode, sms, &w, outs, 1u, x_bf16, M, src_id,
                              f32_in, f32_in_elems, f32_out, f32_out_elems,
                              fitq_ws, fitq_ws_bytes, prof);
}

#endif // __CUDACC__
} // namespace hdlab::fitq10_lin
