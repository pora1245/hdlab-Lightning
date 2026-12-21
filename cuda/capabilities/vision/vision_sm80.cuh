#pragma once
#include "vision_encoder.hpp"
#include <bit>
#include <cmath>

namespace hdlab::vision {
HDLAB_HD float unpack_bf16(uint16_t v) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(uint32_t(v)<<16);
#else
    return std::bit_cast<float>(uint32_t(v)<<16);
#endif
}
HDLAB_HD uint16_t pack_bf16(float v) {
#ifdef __CUDA_ARCH__
    const uint32_t bits = __float_as_uint(v);
#else
    const uint32_t bits = std::bit_cast<uint32_t>(v);
#endif
    return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
}
HDLAB_HD unsigned projection_stride(Recipe r) {
    const unsigned input = r.width > r.intermediate ? r.width : r.intermediate;
    const unsigned output = 3*r.width > r.hidden ? 3*r.width : r.hidden;
    return (input > tile_width ? input : tile_width) +
           (output > r.intermediate ? output : r.intermediate);
}
HDLAB_HD void hadamard(float* x, unsigned n, unsigned block) {
    for (unsigned step = 1; step < block; step *= 2)
        for (unsigned base = 0; base < n; base += 2*step)
            for (unsigned j = base; j < base+step; ++j) {
                const float a = x[j], b = x[j+step];
                x[j] = a+b;
                x[j+step] = a-b;
            }
}
HDLAB_HD float element(const WeightView& w, unsigned row, unsigned col) {
    using F = QuantFormatId;
    if (w.format == F::FitqPacked)
        return fitq10::rotated<F::FitqPacked>(w,row,col,fitq10::geometry(fitq10::Code(w.code)));
    if (w.format == F::PackedRow)
        return fitq10::rotated<F::PackedRow>(w,row,col,fitq10::geometry(fitq10::Code(w.code)));
    if (w.format == F::Plain8 || w.format == F::Int8Row)
        return fitq10::rotated<F::Plain8>(w,row,col);
    const auto* p = static_cast<const uint8_t*>(w.data.data)+row*w.data.stride_bytes;
    if (w.data.dtype == Dtype::I8) return float(int8_t(p[col]));
    if (w.data.dtype == Dtype::U8) return float(p[col]);
    if (w.data.dtype == Dtype::U32) return float(quant::load32(p+4*col));
    return quant::read_float(p+col*quant::item_bytes(w.data.dtype),w.data.dtype);
}
// Reuse a single activation and output vector per tile. Never expand packed
// weights into a second resident matrix. Apply V^T before bias or activation.
HDLAB_HD void linear(const LinearView& m, unsigned in, unsigned out, const float* x,
                     float* work, float* dest, unsigned seed, bool residual = false) {
    const auto& w = m.descriptor;
    if (w.data.data) {
        for (unsigned i = 0; i < in; ++i) work[i] = x[i]*fitq10::sign(w.input_signs,i);
        hadamard(work,in,w.input_rotation);
        for (unsigned j = 0; j < out; ++j) {
            float sum = 0;
            for (unsigned i = 0; i < in; ++i) sum += work[i]*element(w,j,i);
            work[in+j] = sum;
        }
        hadamard(work+in,out,w.output_rotation);
    }
    for (unsigned j = 0; j < out; ++j) {
        float sum = m.bias ? m.bias[j] : 0;
        if (w.data.data)
            sum += work[in+j]*fitq10::sign(w.output_signs,j) /
                   ::sqrtf(float(w.input_rotation*w.output_rotation));
        else if (m.weight)
            for (unsigned i = 0; i < in; ++i) sum += x[i]*m.weight[uint64_t(j)*in+i];
        else sum = x[(j+seed)%in]*.5f+x[(j*3+seed+1)%in]*.125f;
        dest[j] = residual ? dest[j]+sum : sum;
    }
}
HDLAB_HD void normalize(NormView norm, const float* x, unsigned width, float* out) {
    float mean = 0, var = 0;
    for (unsigned i = 0; i < width; ++i) mean += x[i];
    mean /= width;
    for (unsigned i = 0; i < width; ++i) var += (x[i]-mean)*(x[i]-mean);
    const float inv = 1.f/::sqrtf(var/width+1e-6f);
    for (unsigned i = 0; i < width; ++i)
        out[i] = (x[i]-mean)*inv*(norm.weight ? norm.weight[i] : 1.f) +
                 (norm.bias ? norm.bias[i] : 0.f);
}
struct Buffers {
    float *x, *qkv, *tmp, *ff;
    uint16_t* output;
    float* projection;
    HDLAB_HD float* work(Recipe r, unsigned row) const {
        return projection ? projection+uint64_t(row)*projection_stride(r) : nullptr;
    }
};
HDLAB_HD void patch_row(Recipe r, LinearView m, const uint16_t* data, Buffers b, unsigned row) {
    auto src = data+uint64_t(row)*tile_width;
    if (m.descriptor.data.data) {
        auto tmp = b.work(r,row);
        for (unsigned i = 0; i < tile_width; ++i) tmp[i] = 2*unpack_bf16(src[i])-1;
        linear(m,tile_width,r.width,tmp,tmp,b.x+uint64_t(row)*r.width,0);
        return;
    }
    for (unsigned j = 0; j < r.width; ++j) {
        float sum = m.bias ? m.bias[j] : 0;
        for (unsigned i = 0; i < tile_width; ++i)
            sum += (2*unpack_bf16(src[i])-1)*(m.weight ? m.weight[uint64_t(j)*tile_width+i] :
                    (int((i*13+j*7)%19)-9)*(1.f/1024));
        b.x[uint64_t(row)*r.width+j] = sum;
    }
}
HDLAB_HD void project_qkv(Recipe r, const Block& m, Buffers b, unsigned row, unsigned l) {
    const uint64_t base = uint64_t(row)*r.width;
    normalize(m.norm1,b.x+base,r.width,b.tmp+base);
    linear(m.qkv,r.width,3*r.width,b.tmp+base,b.work(r,row),b.qkv+base*3,l);
}
// Online softmax, one frame at a time. No quadratic score storage.
HDLAB_HD void transform_row(Recipe r, const Block& m, Buffers b, unsigned row,
                            unsigned frame, unsigned l) {
    const unsigned width = r.width, dim = width/r.heads;
    const uint64_t base = uint64_t(row)*width;
    auto x = b.x+base, attn = b.tmp+base, ff = b.ff+uint64_t(row)*r.intermediate;
    for (unsigned j = 0; j < width; ++j) attn[j] = 0;
    for (unsigned h = 0; h < width; h += dim) {
        float peak = -INFINITY, mass = 0;
        for (unsigned k = 0; k < frame; ++k) {
            const auto key = b.qkv+uint64_t(row-row%frame+k)*3*width+width+h;
            float score = 0;
            for (unsigned j = 0; j < dim; ++j) score += b.qkv[base*3+h+j]*key[j];
            score /= ::sqrtf(float(dim));
            const float next = peak > score ? peak : score;
            const float a = ::expf(peak-next), v = ::expf(score-next);
            for (unsigned j = 0; j < dim; ++j)
                attn[h+j] = a*attn[h+j]+v*key[width+j];
            mass = a*mass+v;
            peak = next;
        }
        for (unsigned j = 0; j < dim; ++j) attn[h+j] /= mass;
    }
    linear(m.out,width,width,attn,b.work(r,row),x,l+1,true);
    normalize(m.norm2,x,width,attn);
    linear(m.up,width,r.intermediate,attn,b.work(r,row),ff,l+2);
    for (unsigned j = 0; j < r.intermediate; ++j) {
        const float v = ff[j];
        ff[j] = .5f*v*(1+::erff(v*.70710678118f));
    }
    linear(m.down,r.intermediate,width,ff,b.work(r,row),x,l+3,true);
}
HDLAB_HD void project_row(Recipe r, LinearView m, Buffers b, unsigned row) {
    const auto x = b.x+uint64_t(row)*r.width;
    auto work = b.work(r,row);
    if (work) linear(m,r.width,r.hidden,x,work,work+r.width,0);
    for (unsigned j = 0; j < r.hidden; ++j)
        b.output[uint64_t(row)*r.hidden+j] = pack_bf16(work ? work[r.width+j] :
            x[j%r.width]*.5f+x[(j*3+1)%r.width]*.125f);
}
#ifdef __CUDACC__
template<int Phase>
__global__ void encode_kernel(Recipe r, Block m, LinearView projection, Buffers b,
                              const uint16_t* data, unsigned n, unsigned frame, unsigned l) {
    const unsigned row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= n) return;
    if constexpr (Phase == 0) patch_row(r,projection,data,b,row);
    if constexpr (Phase == 1) project_qkv(r,m,b,row,l);
    if constexpr (Phase == 2) transform_row(r,m,b,row,frame,l);
    if constexpr (Phase == 3) project_row(r,projection,b,row);
}
#endif
} // namespace hdlab::vision
