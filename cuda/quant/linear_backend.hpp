#pragma once

#include "quant/bf16/bf16_linear.cuh"
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
#include "quant/fractional_q4/fractional_q4.cuh"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_linear.cuh"
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
#include "quant/fitq20/fitq20_linear.cuh"
#endif
#include <algorithm>
#include <cstdint>

namespace hdlab::qlinear {

enum class QuantKind : uint8_t { Bf16, FractionalQ4, Fitq10, Fitq20 };
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
enum class Int4Mode : uint8_t { W4A8 };
#endif

struct Weight {
    QuantKind kind{QuantKind::Bf16};
    bf16_lin::WeightView bf16{};
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    fq4::WeightView fq4{};
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10_lin::WeightView fitq{};
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    fitq20_lin::WeightView fitq20{};
#endif

    uint32_t N() const {
        if (kind == QuantKind::Bf16) return bf16.N;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.N();
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (kind == QuantKind::Fitq20) return fitq20.N();
#endif
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        return fq4.N;
#else
        return 0;
#endif
    }
    uint32_t K() const {
        if (kind == QuantKind::Bf16) return bf16.K;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.K();
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (kind == QuantKind::Fitq20) return fitq20.K();
#endif
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        return fq4.K;
#else
        return 0;
#endif
    }
    bool valid() const {
        if (kind == QuantKind::Bf16) return bf16.valid();
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.valid();
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (kind == QuantKind::Fitq20) return fitq20.valid();
#endif
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        return fq4.valid();
#else
        return false;
#endif
    }
};

#ifdef __CUDACC__

// Configure all the concrete entry points used by this backend before seal.
// These tiles stay within the default per-block shared memory limit.
template<class... Kernels>
inline bool configure_kernels(Kernels... kernels) {
    return ((configure_sm80_kernel_attrs(reinterpret_cast<const void*>(kernels), 0) == cudaSuccess) && ...);
}

template<class OutT>
inline bool configure_linear_output() {
    return configure_kernels(
        bf16_lin::bf16_gemv_vec_kernel<1, 1, OutT>, bf16_lin::bf16_gemv_vec_kernel<1, 2, OutT>,
        bf16_lin::bf16_gemv_vec_kernel<2, 1, OutT>, bf16_lin::bf16_gemv_vec_kernel<2, 2, OutT>)
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        && configure_kernels(
            fq4::fq4_w4a8_gemv_kernel<1, 1, OutT>, fq4::fq4_w4a8_gemv_kernel<1, 2, OutT>,
            fq4::fq4_w4a8_imma_stream_kernel<false, OutT>, fq4::fq4_w4a8_imma_stream_kernel<true, OutT>,
            fq4::fq4_w4a8_imma_v2_kernel<16, 32, 1, 4, 1, 1, 8, OutT>,
            fq4::fq4_w4a8_imma_v2_kernel<64, 128, 2, 4, 2, 4, 2, OutT>,
            fq4::fq4_w4a8_imma_kernel<OutT>, fq4::fq4_w4a8_imma128_2x2_kernel<OutT, false, 3>)
#endif
        ;
}

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
template<unsigned WK>
inline bool configure_fq4_stream() {
    return configure_kernels(
        fq4::fq4_w4a8_stream_v2_kernel<8, WK, float, false>,
        fq4::fq4_w4a8_stream_v2_kernel<16, WK, float, false>,
        fq4::fq4_w4a8_stream_v2_kernel<8, WK, __nv_bfloat16, false>,
        fq4::fq4_w4a8_stream_v2_kernel<16, WK, __nv_bfloat16, false>,
        fq4::fq4_w4a8_stream_v2_kernel<8, WK, __nv_bfloat16, true>,
        fq4::fq4_w4a8_stream_v2_kernel<16, WK, __nv_bfloat16, true>);
}
#endif

inline bool configure_linear_kernels() {
    return configure_linear_output<__nv_bfloat16>() && configure_linear_output<float>() &&
        configure_kernels(
            bf16_lin::bf16_embed_lookup_kernel,
            bf16_lin::bf16_gemv_multi_kernel<1>, bf16_lin::bf16_gemv_multi_kernel<2>,
            bf16_lin::bf16_gemv_swiglu_kernel<1>, bf16_lin::bf16_gemv_swiglu_kernel<2>)
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        && configure_fq4_stream<1>() && configure_fq4_stream<2>() && configure_fq4_stream<4>() &&
        configure_kernels(
            fq4::prequant_act_i8_kernel, fq4::fq4_embed_lookup_kernel,
            fq4::fq4_w4a8_imma128_multi_kernel, fq4::fq4_w4a8_imma_kernel<__nv_bfloat16, true>,
            fq4::fq4_w4a8_imma128_2x2_kernel<__nv_bfloat16, true>,
            fq4::fq4_w4a8_stream32_kernel<32, float, false>,
            fq4::fq4_w4a8_stream32_kernel<64, float, false>,
            fq4::fq4_w4a8_stream32_kernel<32, __nv_bfloat16, false>,
            fq4::fq4_w4a8_stream32_kernel<64, __nv_bfloat16, false>,
            fq4::fq4_w4a8_stream32_kernel<32, __nv_bfloat16, true>,
            fq4::fq4_w4a8_stream32_kernel<64, __nv_bfloat16, true>,
            fq4::fq4_w4a8_gemv_multi_kernel<1>, fq4::fq4_w4a8_gemv_swiglu_kernel<1>,
            fq4::fq4_w4a8_imma_stream_multi_kernel<false>, fq4::fq4_w4a8_imma_stream_multi_kernel<true>,
            fq4::fq4_w4a8_imma_stream_swiglu_kernel<false>, fq4::fq4_w4a8_imma_stream_swiglu_kernel<true>)
#endif
        ;
}

struct MultiTarget {
    const Weight* w{};
    __nv_bfloat16* out{};
};

struct Context {
    unsigned sms{1};
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    Int4Mode int4_mode{Int4Mode::W4A8};
    // Preallocated activation quantization scratch (zero post-seal allocs)
    int8_t* act_q{};
    float* act_scale{};
    int32_t* act_gsum{};
#endif
    uint32_t max_rows{};
    uint32_t max_k{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10::Mode fitq_mode{fitq10::Mode::Fast};
    fitq10_lin::ProfEvents* fitq_prof{};
#endif
#if defined(HDLAB_ENABLE_QUANT_FITQ10) || defined(HDLAB_ENABLE_QUANT_FITQ20)
    float* fitq_in{};
    uint64_t fitq_in_elems{};
    float* fitq_out{};
    uint64_t fitq_out_elems{};
    void* fitq_ws{};
    uint64_t fitq_ws_bytes{};
#endif

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    fq4::ActQ8View prequant(cudaStream_t st, const __nv_bfloat16* x, uint32_t M, uint32_t K) const {
        fq4::ActQ8View v{act_q, act_scale, act_gsum, M, K};
        if (M > max_rows || K > max_k || !fq4::launch_prequant(st, x, v)) return {};
        return v;
    }
#endif

    void embed_lookup(cudaStream_t st, const Weight& w, const int32_t* token_ids,
                      uint32_t num_tokens, __nv_bfloat16* out) const {
        if (w.kind == QuantKind::Bf16) {
            bf16_lin::launch_embed_lookup(st, w.bf16, token_ids, num_tokens, out);
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        else {
            fq4::launch_embed_lookup(st, w.fq4, token_ids, num_tokens, out);
        }
#endif
    }

#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
    template<class OutT>
    bool linear_prequant(cudaStream_t st, const Weight& w, const fq4::ActQ8View& act,
                         const __nv_bfloat16* x_bf16, OutT* out) const {
        if (w.kind == QuantKind::Bf16) {
            return bf16_lin::launch_linear<OutT>(st, sms, w.bf16, x_bf16, act.M, out);
        }
        if (w.kind == QuantKind::FractionalQ4 && int4_mode == Int4Mode::W4A8) {
            return fq4::launch_w4a8<OutT>(st, w.fq4, act, out, sms);
        }
        return false;
    }
#endif

    template<class OutT>
    bool linear(cudaStream_t st, const Weight& w, const __nv_bfloat16* x, uint32_t M, OutT* out,
                bool prefer_stream32 = false) const {
        if (w.kind == QuantKind::Bf16) {
            return bf16_lin::launch_linear<OutT>(st, sms, w.bf16, x, M, out);
        }
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (w.kind == QuantKind::Fitq10) {
            return fitq10_lin::launch_linear<OutT>(
                st, fitq_mode, sms, w.fitq, x, M,
                uint64_t(reinterpret_cast<uintptr_t>(x)), out,
                fitq_in, fitq_in_elems, fitq_out, fitq_out_elems,
                fitq_ws, fitq_ws_bytes, fitq_prof);
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FITQ20
        if (w.kind == QuantKind::Fitq20) {
            const Dtype out_dt = std::is_same_v<OutT, float> ? Dtype::F32 : Dtype::Bf16;
            const uint32_t K = w.fitq20.K();
            const uint32_t N = w.fitq20.N();
            MatrixView in_v{const_cast<__nv_bfloat16*>(x), uint64_t(M) * K * 2ull, uint64_t(K) * 2ull,
                            M, K, 16u, Dtype::Bf16};
            MatrixView out_v{out, uint64_t(M) * N * sizeof(OutT), uint64_t(N) * sizeof(OutT),
                             M, N, 16u, out_dt};
            Workspace ws{fitq_ws, fitq_ws_bytes, st};
            return fitq20::linear(in_v, w.fitq20.w, out_v, ws, sms,
                                  fitq_out, fitq_out_elems * sizeof(float)) == DispatchStatus::Ok;
        }
#endif
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        if (w.kind == QuantKind::FractionalQ4 && int4_mode == Int4Mode::W4A8) {
            auto act = prequant(st, x, M, w.fq4.K);
            return fq4::launch_w4a8<OutT>(st, w.fq4, act, out, sms, prefer_stream32);
        }
#else
        (void)prefer_stream32;
#endif
        return false;
    }

    // Share one input across up to four projections.
    bool try_fused_multi(cudaStream_t st, const MultiTarget* targets, uint32_t count,
                         const __nv_bfloat16* x, uint32_t M
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
                         , const fq4::ActQ8View* act_preq = nullptr,
                         bool prefer_stream32 = false
#else
                         , const void* = nullptr, bool = false
#endif
                         ) const {
        if (!targets || count == 0 || !targets[0].w || count > 4u || M == 0) return false;
        const QuantKind kind = targets[0].w->kind;
        const uint32_t K = targets[0].w->K();
        for (uint32_t i = 0; i < count; ++i) {
            if (!targets[i].w || !targets[i].w->valid() || !targets[i].out || targets[i].w->kind != kind || targets[i].w->K() != K)
                return false;
        }
        if (kind == QuantKind::Bf16) {
            if (M > 16u) return false;
            bf16_lin::MultiBatch b{};
            b.K = K;
            b.count = count;
            for (uint32_t i = 0; i < count; ++i) {
                b.segs[i] = {targets[i].w->bf16.data, targets[i].w->bf16.N, targets[i].out};
                if (targets[i].w->bf16.N > UINT32_MAX - b.total_rows) return false;
                b.total_rows += targets[i].w->bf16.N;
            }
            return bf16_lin::launch_multi_bf16(st, sms, b, x, M);
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        if (kind == QuantKind::FractionalQ4 && int4_mode == Int4Mode::W4A8) {
            const fq4::ActQ8View act = act_preq ? *act_preq : prequant(st, x, M, K);
            if (act.M != M) return false;
            fq4::MultiBatch b{};
            b.K = K;
            b.count = count;
            for (uint32_t i = 0; i < count; ++i) {
                const auto& fw = targets[i].w->fq4;
                b.segs[i] = {fw.packed, fw.scale, fw.offset, fw.N, targets[i].out};
                if (fw.N > UINT32_MAX - b.total_rows) return false;
                b.total_rows += fw.N;
            }
            return fq4::launch_w4a8_multi(st, b, act, sms, prefer_stream32);
        }
#endif
        return false;
    }

#ifdef HDLAB_ENABLE_QUANT_FITQ10
    // SegTab::append checks every input sign digest, rotation and source ID
    // before the producer can modify the residual or initialize split counters.
    fitq10::sm80::PrequantPlan plan_fitq_input(cudaStream_t st, const Weight* ws,
            __nv_bfloat16* const* outs, unsigned count, unsigned rows, unsigned K, uint64_t src_id) const {
        if (!ws || !count || count > 8) return {};
        fitq10_lin::WeightView views[8]{};
        for (unsigned i = 0; i < count; ++i) {
            if (ws[i].kind != QuantKind::Fitq10 || ws[i].K() != K) return {};
            views[i] = ws[i].fitq;
        }
        // Keep the uniform T4 producer and admit mixed direct stream groups.
        const auto first = views[0].w.layout.code;
        bool mixed = false;
        for (unsigned i = 1; i < count; ++i) mixed |= views[i].w.layout.code != first;
        if (mixed ? !fitq10_lin::can_direct_bf16(fitq_mode, views, outs, count, rows)
                  : first != fitq10::Code::t4) return {};
        fitq10::sm80::PrequantPlan plan{};
        if (!fitq10_lin::launch_group(st, fitq_mode, sms, views, outs, count, nullptr, rows, src_id,
                fitq_in, fitq_in_elems, fitq_out, fitq_out_elems, fitq_ws, fitq_ws_bytes, nullptr, 0, &plan))
            return {};
        return plan;
    }

    template<class OutT>
    bool linear_fitq_group(cudaStream_t st, const Weight* ws, OutT* const* outs, uint32_t count,
                           const __nv_bfloat16* x, uint32_t M, uint64_t src_id,
                           unsigned prequantized_splits = 0) const {
        fitq10_lin::WeightView views[8]{};
        if (count == 0u || count > 8u) return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (ws[i].kind != QuantKind::Fitq10) return false;
            views[i] = ws[i].fitq;
        }
        return fitq10_lin::launch_group<OutT>(
            st, fitq_mode, sms, views, outs, count, x, M, src_id,
            fitq_in, fitq_in_elems, fitq_out, fitq_out_elems,
            fitq_ws, fitq_ws_bytes, fitq_prof, prequantized_splits);
    }
#endif

    bool try_fused_gate_up_swiglu(cudaStream_t st, const Weight& gate, const Weight& up,
                                  const __nv_bfloat16* x, uint32_t M, __nv_bfloat16* out
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
                                  , const fq4::ActQ8View* act_preq = nullptr,
                                  bool prefer_stream32 = false
#else
                                  , const void* = nullptr, bool = false
#endif
                                  ) const {
        if (gate.kind == QuantKind::Bf16 && up.kind == QuantKind::Bf16) {
            return bf16_lin::launch_gate_up_swiglu(st, sms,
                                                   gate.bf16, up.bf16, x, M, out);
        }
#ifdef HDLAB_ENABLE_QUANT_FRACTIONAL_Q4
        if (gate.kind == QuantKind::FractionalQ4 && up.kind == QuantKind::FractionalQ4 &&
            int4_mode == Int4Mode::W4A8 && (M <= 16u || fq4::use_stream32(M) || fq4::use_imma_swiglu(M))) {
            const fq4::ActQ8View act = act_preq ? *act_preq : prequant(st, x, M, gate.fq4.K);
            if (act.M != M) return false;
            return fq4::launch_w4a8_swiglu(st, gate.fq4, up.fq4, act, out, sms, prefer_stream32);
        }
#endif
        return false;
    }
#ifdef HDLAB_ENABLE_QUANT_FITQ20
    template<class OutT>
    bool linear_fitq20_group(cudaStream_t st, const Weight* ws, OutT* const* outs, uint32_t count,
                             const float* x_f32, uint32_t M,
                             const fitq20::RhtA8Rows* prequant_a8 = nullptr) const {
        if (!ws || !outs || count == 0u || count > 8u || M == 0u) return false;
        const Dtype out_dt = std::is_same_v<OutT, float> ? Dtype::F32 : Dtype::Bf16;
        const uint32_t K = ws[0].fitq20.K();
        const float* x_src = x_f32 ? x_f32 : fitq_in;
        if (!prequant_a8 && !x_src) return false;

        fitq20::SegTab tab{};
        bool all_same_rht = true;
        for (uint32_t i = 0u; i < count; ++i) {
            if (ws[i].kind != QuantKind::Fitq20 || !ws[i].fitq20.valid() || !outs[i]) return false;
            const uint32_t Ni = ws[i].fitq20.N();
            MatrixView ov{outs[i], uint64_t(M) * Ni * sizeof(OutT), uint64_t(Ni) * sizeof(OutT),
                          M, Ni, 16u, out_dt};
            if (!tab.append(ws[i].fitq20.w, ov)) {
                all_same_rht = false;
                break;
            }
        }
        if (all_same_rht) {
            if (prequant_a8) {
                return fitq20::linear_group_prequant(*prequant_a8, tab, st, sms,
                                                     fitq_out, fitq_out_elems * sizeof(float)) == DispatchStatus::Ok;
            }
            MatrixView iv{const_cast<float*>(x_src), uint64_t(M) * K * 4ull, uint64_t(K) * 4ull,
                          M, K, 16u, Dtype::F32};
            Workspace wspace{fitq_ws, fitq_ws_bytes, st};
            return fitq20::linear_group(iv, tab, wspace, sms,
                                        fitq_out, fitq_out_elems * sizeof(float)) == DispatchStatus::Ok;
        }
        // Fallback when segments have different sign_in / rot_in (rare).
        MatrixView iv{const_cast<float*>(x_src), uint64_t(M) * K * 4ull, uint64_t(K) * 4ull,
                      M, K, 16u, Dtype::F32};
        Workspace wspace{fitq_ws, fitq_ws_bytes, st};
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t Ni = ws[i].fitq20.N();
            MatrixView ov{outs[i], uint64_t(M) * Ni * sizeof(OutT), uint64_t(Ni) * sizeof(OutT),
                          M, Ni, 16u, out_dt};
            if (fitq20::linear(iv, ws[i].fitq20.w, ov, wspace, sms,
                               fitq_out, fitq_out_elems * sizeof(float)) != DispatchStatus::Ok)
                return false;
        }
        return true;
    }
#endif

};

#endif // __CUDACC__
} // namespace hdlab::qlinear
