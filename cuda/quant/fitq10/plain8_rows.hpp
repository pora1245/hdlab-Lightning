#pragma once
#include "fitq10_loader.hpp"
#include <cmath>
#include <cstring>

namespace hdlab::fitq10 {
inline bool shared_projection(std::string_view name) {
    for (std::string_view suffix : {"shared_expert.gate_proj.weight","shared_expert.up_proj.weight",
                                    "shared_expert.down_proj.weight"})
        if (name.ends_with(suffix) && (name.size()==suffix.size() || name[name.size()-suffix.size()-1]=='.'))
            return true;
    return false;
}

// Canonical resident representation: signed row-major bytes then aligned FP32 scales.
inline uint64_t row8_size(uint64_t rows,uint64_t cols) { return rows*(cols+4); }

inline float quantize_row8(const uint8_t* bf,unsigned cols,uint8_t* dst) {
    auto value = [&](unsigned i) { return quant::from_bf16(quant::load16(bf+2*i)); };
    float peak = 0;
    for (unsigned i=0;i<cols;++i) peak = std::max(peak,std::abs(value(i)));
    const float scale = peak/127.f;
    for (unsigned i=0;i<cols;++i)
        dst[i] = scale ? uint8_t(int(std::nearbyint(value(i)/scale))) : 0;
    return scale ? scale : 1.f;
}

// StreamRaw presents one verified part at a time. Keep the temporary storage
// private to the worker and bounded independently of matrix height.
template<class Write>
uint64_t stage_rows8(const Tensor& t,uint64_t off,Bytes src,Write write) {
    const unsigned rows=t.shape[0], cols=t.shape[1];
    const uint64_t count=uint64_t(rows)*cols;
    std::vector<uint8_t> buf;
    if (t.format == QuantFormatId::Exact) {
        if (off%(2*cols) || src.size()%(2*cols) || off+src.size()>2*count ||
            !valid_finite_exact(src,Dtype::Bf16)) throw std::runtime_error("invalid BF16 rows");
        const unsigned nr=src.size()/(2*cols);
        buf.resize(row8_size(nr,cols));
        auto* scales=buf.data()+nr*cols;
        for (unsigned r=0;r<nr;++r) {
            float s=quantize_row8(src.data()+2*r*cols,cols,buf.data()+r*cols);
            std::memcpy(scales+4*r,&s,4);
        }
        write(off/2,Bytes{buf.data(),nr*cols});
        write(count+4*(off/(2*cols)),Bytes{scales,4*nr});
    } else {
        const unsigned width=t.weight->scales.stride_bytes;
        // Canonical part order is i8,s_row for signed or s_row,u8 for biased.
        if (t.weight->data.dtype==Dtype::I8) {
            if (off<count) {
                if (off+src.size()>count) throw std::runtime_error("invalid signed Plain8 rows");
                write(off,src);
                return src.size();
            }
            off-=count;
        }
        if (off < rows*width) {
            if (off%width || src.size()%width || off+src.size()>rows*width)
                throw std::runtime_error("invalid Plain8 scales");
            buf.resize(src.size()/width*4);
            for (unsigned i=0;i<src.size()/width;++i) {
                const auto* p=src.data()+width*i;
                float s=width==4 ? quant::as_float(quant::load32(p)) : quant::from_fp16(quant::load16(p));
                std::memcpy(buf.data()+4*i,&s,4);
            }
            write(count+4*(off/width),Bytes{buf});
        } else {
            off-=rows*width;
            if (off+src.size()>count) throw std::runtime_error("invalid Plain8 rows");
            buf.resize(src.size());
            for (size_t i=0;i<src.size();++i) buf[i]=src[i]^128;
            write(off,Bytes{buf});
        }
    }
    return buf.size();
}
}
