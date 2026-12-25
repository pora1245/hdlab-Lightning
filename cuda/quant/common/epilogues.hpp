#pragma once

#include "hdlab/quant_ops.hpp"
#include "quant/bf16/bf16.hpp"
#include <cmath>
#if HDLAB_FAST_FMAD
#include <cstdlib>
#endif

namespace hdlab::quant {
HDLAB_HD uint32_t item_bytes(Dtype t) {
    if (t == Dtype::F32 || t == Dtype::U32) return 4;
    return t == Dtype::Bf16 || t == Dtype::F16 ? 2 : 1;
}
HDLAB_HD float read_float(const uint8_t* p, Dtype dtype) {
    if (dtype == Dtype::F32) return as_float(load32(p));
    return dtype == Dtype::Bf16 ? from_bf16(load16(p)) : from_fp16(load16(p));
}
HDLAB_HD float input_at(MatrixView m, uint32_t r, uint32_t c) {
    return read_float(static_cast<const uint8_t*>(m.data) + r * m.stride_bytes +
                      uint64_t(c) * item_bytes(m.dtype), m.dtype);
}
HDLAB_HD void write_output(MatrixView m, uint32_t r, uint32_t c, float x) {
    auto* p = static_cast<uint8_t*>(m.data) + r * m.stride_bytes + uint64_t(c) * item_bytes(m.dtype);
    if (m.dtype == Dtype::Bf16) store16(p, to_bf16(x));
    else {
        store16(p, uint16_t(bits(x)));
        store16(p + 2, uint16_t(bits(x) >> 16));
    }
}
} // namespace hdlab::quant

namespace hdlab {
#ifdef __CUDACC__
#define HDLAB_EPILOGUE __device__ __forceinline__
#else
#define HDLAB_EPILOGUE inline
#endif

// With no external up projection, the weight rows are [gate; up].
#if HDLAB_FAST_FMAD
inline bool fast_swiglu() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_FAST_SWIGLU");
        return !v || v[0] != '0' || v[1] != 0;
    }();
    return enabled;
}
#endif

struct SwiGLUEpilogue {
    MatrixView up{};
    HDLAB_EPILOGUE float combine(float gate, float value) const {
        return quant::mul(gate / (1.f + ::expf(-gate)), value);
    }
#if HDLAB_FAST_FMAD
    HDLAB_EPILOGUE float combine_fast(float gate, float value) const {
#if defined(__CUDA_ARCH__)
        float ex, r;
        const float t = -gate * 1.4426950408889634f;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + ex));
        return (gate * r) * value;
#else
        return combine(gate, value);
#endif
    }
#endif
    HDLAB_EPILOGUE float operator()(float gate, uint32_t r, uint32_t c) const {
        return combine(gate, quant::input_at(up, r, c));
    }
};
struct ClampedSwiGLUEpilogue {
    float limit{};
    MatrixView up{};
    HDLAB_EPILOGUE float combine(float gate, float value) const {
        gate = gate > limit ? limit : gate;
        value = value > limit ? limit : (value < -limit ? -limit : value);
        return SwiGLUEpilogue{}.combine(gate, value);
    }
#if HDLAB_FAST_FMAD
    HDLAB_EPILOGUE float combine_fast(float gate, float value) const {
        gate = gate > limit ? limit : gate;
        value = value > limit ? limit : (value < -limit ? -limit : value);
        return SwiGLUEpilogue{}.combine_fast(gate, value);
    }
#endif
    HDLAB_EPILOGUE float operator()(float gate, uint32_t r, uint32_t c) const {
        return combine(gate, quant::input_at(up, r, c));
    }
};

struct OptionalSwiGLU {
    float clamp_limit = 0.0f;
    HDLAB_EPILOGUE float combine(float gate, float up) const {
        return clamp_limit > 0 ? ClampedSwiGLUEpilogue{clamp_limit}.combine(gate, up)
                               : SwiGLUEpilogue{}.combine(gate, up);
    }
#if HDLAB_FAST_FMAD
    HDLAB_EPILOGUE float combine_fast(float gate, float up) const {
        return clamp_limit > 0 ? ClampedSwiGLUEpilogue{clamp_limit}.combine_fast(gate, up)
                               : SwiGLUEpilogue{}.combine_fast(gate, up);
    }
#endif
};
#undef HDLAB_EPILOGUE
} // namespace hdlab
