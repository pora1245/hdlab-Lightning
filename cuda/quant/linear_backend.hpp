#pragma once

#include "quant/bf16/bf16_linear.cuh"
#include "quant/fractional_q4/fractional_q4.cuh"
#ifdef HDLAB_ENABLE_QUANT_FITQ10
#include "quant/fitq10/fitq10_linear.cuh"
#endif
#include <algorithm>
#include <cstdint>
#include <initializer_list>

namespace hdlab::qlinear {

enum class QuantKind : uint8_t { Bf16, FractionalQ4, Fitq10 };
enum class Int4Mode : uint8_t { W4A8 };

struct Weight {
    QuantKind kind{QuantKind::Bf16};
    bf16_lin::WeightView bf16{};
    fq4::WeightView fq4{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10_lin::WeightView fitq{};
#endif

    uint32_t N() const {
        if (kind == QuantKind::Bf16) return bf16.N;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.N();
#endif
        return fq4.N;
    }
    uint32_t K() const {
        if (kind == QuantKind::Bf16) return bf16.K;
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.K();
#endif
        return fq4.K;
    }
    bool valid() const {
        if (kind == QuantKind::Bf16) return bf16.valid();
#ifdef HDLAB_ENABLE_QUANT_FITQ10
        if (kind == QuantKind::Fitq10) return fitq.valid();
#endif
        return fq4.valid();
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
        bf16_lin::bf16_gemv_vec_kernel<2, 1, OutT>, bf16_lin::bf16_gemv_vec_kernel<2, 2, OutT>,
        fq4::fq4_w4a8_gemv_kernel<1, 1, OutT>, fq4::fq4_w4a8_gemv_kernel<1, 2, OutT>,
        fq4::fq4_w4a8_imma_stream_kernel<false, OutT>, fq4::fq4_w4a8_imma_stream_kernel<true, OutT>,
        fq4::fq4_w4a8_imma_v2_kernel<16, 32, 1, 4, 1, 1, 8, OutT>,
        fq4::fq4_w4a8_imma_v2_kernel<64, 128, 2, 4, 2, 4, 2, OutT>,
        fq4::fq4_w4a8_imma_kernel<OutT>, fq4::fq4_w4a8_imma128_2x2_kernel<OutT>);
}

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

inline bool configure_linear_kernels() {
    return configure_linear_output<__nv_bfloat16>() && configure_linear_output<float>() &&
        configure_fq4_stream<1>() && configure_fq4_stream<2>() && configure_fq4_stream<4>() &&
        configure_kernels(
            bf16_lin::bf16_embed_lookup_kernel, bf16_lin::bf16_scatter_kernel,
            bf16_lin::bf16_gemv_multi_kernel<1>, bf16_lin::bf16_gemv_multi_kernel<2>,
            bf16_lin::bf16_gemv_swiglu_kernel<1>, bf16_lin::bf16_gemv_swiglu_kernel<2>,
            fq4::prequant_act_i8_kernel, fq4::fq4_embed_lookup_kernel,
            fq4::fq4_w4a8_stream32_kernel<32, float, false>,
            fq4::fq4_w4a8_stream32_kernel<64, float, false>,
            fq4::fq4_w4a8_stream32_kernel<32, __nv_bfloat16, false>,
            fq4::fq4_w4a8_stream32_kernel<64, __nv_bfloat16, false>,
            fq4::fq4_w4a8_stream32_kernel<32, __nv_bfloat16, true>,
            fq4::fq4_w4a8_stream32_kernel<64, __nv_bfloat16, true>,
            fq4::fq4_w4a8_gemv_multi_kernel<1>, fq4::fq4_w4a8_gemv_swiglu_kernel<1>,
            fq4::fq4_w4a8_imma_stream_multi_kernel<false>, fq4::fq4_w4a8_imma_stream_multi_kernel<true>,
            fq4::fq4_w4a8_imma_stream_swiglu_kernel<false>, fq4::fq4_w4a8_imma_stream_swiglu_kernel<true>);
}

struct MultiTarget {
    const Weight* w{};
    __nv_bfloat16* out{};
};

struct Context {
    cublasLtHandle_t lt{};
    uint64_t* post_seal_allocs{};
    unsigned sms{1};
    Int4Mode int4_mode{Int4Mode::W4A8};
    void* lt_workspace{};
    size_t lt_workspace_bytes{};
    void* concat_scratch{};
    uint64_t concat_bytes{};
    // Preallocated activation quantization scratch (zero post-seal allocs)
    int8_t* act_q{};
    float* act_scale{};
    int32_t* act_gsum{};
    uint32_t max_rows{};
    uint32_t max_k{};
#ifdef HDLAB_ENABLE_QUANT_FITQ10
    fitq10::Mode fitq_mode{fitq10::Mode::Fast};
    float* fitq_in{};
    uint64_t fitq_in_elems{};
    float* fitq_out{};
    uint64_t fitq_out_elems{};
    void* fitq_ws{};
    uint64_t fitq_ws_bytes{};
    fitq10_lin::ProfEvents* fitq_prof{};
#endif

    // Populate the cuBLASLt descriptor cache before sealing. Aligned
    // single- and two-row projections use the vectorized path.
    bool prepare_bf16(int device, const Weight& w, uint32_t rows, bool fp32 = false) const {
        if (!lt || w.kind != QuantKind::Bf16) return true;
        const auto dt = fp32 ? CUDA_R_32F : CUDA_R_16BF;
        for (uint32_t m = w.K() % 8u || bf16_lin::use_m1_cublas() ? 1u : 3u; m <= rows; ++m) {
            const bf16_lin::detail::LtKey key{device, m, w.N(), w.K(), w.N(), uint32_t(dt), lt_workspace_bytes};
            bf16_lin::detail::LtPlan plan{};
            if (!bf16_lin::detail::get_or_create_lt_plan(lt, key, plan, post_seal_allocs)) return false;
        }
        return true;
    }

    bool prepare_concat(int device, std::initializer_list<const Weight*> weights, uint32_t rows) const {
        if (weights.size() < 2 || !*weights.begin()) return false;
        Weight joined = **weights.begin();
        if (joined.kind != QuantKind::Bf16) return true;
        joined.bf16.N = 0;
        for (const auto* w : weights) {
            if (!w || w->kind != QuantKind::Bf16 || w->K() != joined.K()) return false;
            if (w->N() > UINT32_MAX - joined.N()) return false;
            joined.bf16.N += w->N();
        }
        return prepare_bf16(device, joined, rows);
    }

    fq4::ActQ8View prequant(cudaStream_t st, const __nv_bfloat16* x, uint32_t M, uint32_t K) const {
        fq4::ActQ8View v{act_q, act_scale, act_gsum, M, K};
        if (M > max_rows || K > max_k || !fq4::launch_prequant(st, x, v)) return {};
        return v;
    }

    void embed_lookup(cudaStream_t st, const Weight& w, const int32_t* token_ids,
                      uint32_t num_tokens, __nv_bfloat16* out) const {
        if (w.kind == QuantKind::Bf16) {
            bf16_lin::launch_embed_lookup(st, w.bf16, token_ids, num_tokens, out);
        } else {
            fq4::launch_embed_lookup(st, w.fq4, token_ids, num_tokens, out);
        }
    }

    template<class OutT>
    bool linear_prequant(cudaStream_t st, const Weight& w, const fq4::ActQ8View& act,
                         const __nv_bfloat16* x_bf16, OutT* out) const {
        if (w.kind == QuantKind::Bf16) {
            return bf16_lin::launch_linear<OutT>(lt, st, sms, lt_workspace, lt_workspace_bytes,
                                                 w.bf16, x_bf16, act.M, out, post_seal_allocs);
        }
        if (w.kind == QuantKind::FractionalQ4 && int4_mode == Int4Mode::W4A8) {
            return fq4::launch_w4a8<OutT>(st, w.fq4, act, out, sms);
        }
        return false;
    }

    template<class OutT>
    bool linear(cudaStream_t st, const Weight& w, const __nv_bfloat16* x, uint32_t M, OutT* out) const {
        if (w.kind == QuantKind::Bf16) {
            return bf16_lin::launch_linear<OutT>(lt, st, sms, lt_workspace, lt_workspace_bytes,
                                                 w.bf16, x, M, out, post_seal_allocs);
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
        if (w.kind == QuantKind::FractionalQ4 && int4_mode == Int4Mode::W4A8) {
            auto act = prequant(st, x, M, w.fq4.K);
            return fq4::launch_w4a8<OutT>(st, w.fq4, act, out, sms);
        }
        return false;
    }

    // Share one input across up to four projections. Fuse small decode batches.
    bool try_fused_multi(cudaStream_t st, const MultiTarget* targets, uint32_t count,
                         const __nv_bfloat16* x, uint32_t M, const fq4::ActQ8View* act_preq = nullptr) const {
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
            if (M > 2u || (M == 1u && bf16_lin::use_m1_cublas())) {
                if (!lt) return false;
                return bf16_lin::launch_concat_bf16(lt, st, lt_workspace, lt_workspace_bytes,
                                                    b, x, M, concat_scratch, concat_bytes, post_seal_allocs);
            }
            return bf16_lin::launch_multi_bf16(st, b, x, M);
        }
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
            return fq4::launch_w4a8_multi(st, b, act, sms);
        }
        return false;
    }

#ifdef HDLAB_ENABLE_QUANT_FITQ10
    template<class OutT>
    bool linear_fitq_group(cudaStream_t st, const Weight* ws, OutT* const* outs, uint32_t count,
                           const __nv_bfloat16* x, uint32_t M, uint64_t src_id) const {
        fitq10_lin::WeightView views[8]{};
        if (count == 0u || count > 8u) return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (ws[i].kind != QuantKind::Fitq10) return false;
            views[i] = ws[i].fitq;
        }
        return fitq10_lin::launch_group<OutT>(
            st, fitq_mode, sms, views, outs, count, x, M, src_id,
            fitq_in, fitq_in_elems, fitq_out, fitq_out_elems,
            fitq_ws, fitq_ws_bytes, fitq_prof);
    }
#endif

    bool try_fused_gate_up_swiglu(cudaStream_t st, const Weight& gate, const Weight& up,
                                  const __nv_bfloat16* x, uint32_t M, __nv_bfloat16* out,
                                  const fq4::ActQ8View* act_preq = nullptr) const {
        if (gate.kind == QuantKind::Bf16 && up.kind == QuantKind::Bf16) {
            return bf16_lin::launch_gate_up_swiglu(lt, st, sms, lt_workspace, lt_workspace_bytes,
                                                   gate.bf16, up.bf16, x, M, out);
        }
        if (gate.kind == QuantKind::FractionalQ4 && up.kind == QuantKind::FractionalQ4 &&
            int4_mode == Int4Mode::W4A8 && (M <= 16u || fq4::use_stream32(M))) {
            const fq4::ActQ8View act = act_preq ? *act_preq : prequant(st, x, M, gate.fq4.K);
            if (act.M != M) return false;
            return fq4::launch_w4a8_swiglu(st, gate.fq4, up.fq4, act, out, sms);
        }
        return false;
    }
};

#endif // __CUDACC__
} // namespace hdlab::qlinear
