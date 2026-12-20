#include "vision_sm80.cuh"
#include "abi/abi_shim.hpp"
#include <algorithm>

namespace hdlab::vision {
namespace {
bool host_buffer(const BufferC& b, uint64_t bytes, unsigned alignment) {
    return abi::header(&b) && b.rank == HDLAB_NONE && !b.space && !b.lease &&
           b.bytes == bytes && bool(b.ptr) == bool(bytes) && !(uintptr_t(b.ptr)%alignment) &&
           fits(uintptr_t(b.ptr),bytes,UINTPTR_MAX);
}
bool coordinates(uint64_t absolute, int64_t prior, unsigned t, unsigned h, unsigned w,
                 int64_t& delta, int32_t* write, const int32_t* check) {
    int64_t start;
    const auto extent = std::max({t,h,w});
    if (!text_position(absolute,prior,start) || start < 0 ||
        !fits(start,extent,INT32_MAX) || !fits(absolute,uint64_t(t)*h*w,INT64_MAX)) return false;
    delta = start + extent - int64_t(absolute+uint64_t(t)*h*w);
    for (uint64_t i = 0; i < uint64_t(t)*h*w; ++i) {
        const int32_t pos[3] = {int32_t(start+i/w/h),int32_t(start+i/w%h),int32_t(start+i%w)};
        for (unsigned d = 0; d < 3; ++d) {
            if (check && check[3*i+d] != pos[d]) return false;
            if (write) write[3*i+d] = pos[d];
        }
    }
    return true;
}
} // namespace
bool LinearView::bind(const fitq10::Container& source, std::string_view name) {
    auto w = capabilities::weight(source,name);
    if (!w || weight) return false;
    descriptor = *w;
    return true;
}
bool LinearView::valid(uint32_t rows, uint32_t cols) const {
    if (weight) return !descriptor.data.data;
    return descriptor.rows == rows && descriptor.columns == cols &&
           capabilities::valid_weight(descriptor);
}
bool VisionEncoder::configure_kernels() const {
#ifdef __CUDACC__
    if (!cost().scratch_bytes) return true;
    for (auto fn : {encode_kernel<0>,encode_kernel<1>,encode_kernel<2>,encode_kernel<3>})
        if (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(fn),0) != cudaSuccess)
            return false;
#endif
    return true;
}
bool VisionEncoder::dimensions(uint32_t t, uint32_t h, uint32_t w, uint32_t& count) const {
    uint64_t n;
    if (!t || !h || !w || !checked_mul(uint64_t(t)*h,w,n) ||
        n > recipe_.tiles || n > recipe_.pixels/tile_pixels) return false;
    count = uint32_t(n);
    return true;
}
uint64_t VisionEncoder::workspace_bytes(uint32_t tiles) const {
    const auto& r = recipe_;
    if (!r.width || r.width > 65536 || !r.heads || r.width%r.heads ||
        !r.intermediate || r.intermediate > 65536 || !r.hidden || r.hidden > 65536 ||
        !tiles || tiles > r.tiles || tiles > r.pixels/tile_pixels) return 0;
    uint64_t bytes = 0;
    const auto extra = tower_ ? projection_stride(r) : 0;
    align_up(uint64_t(tiles)*(4*(5*r.width+r.intermediate+extra)+2*r.hidden+12),64,bytes);
    return bytes;
}
CapabilityCost VisionEncoder::cost() const noexcept {
    const uint32_t n = std::min(recipe_.tiles,recipe_.pixels/tile_pixels);
    if (!workspace_bytes(n)) return {};
    return {tower_ ? tower_->resident_bytes : 897862112ULL,8,0,workspace_bytes(n),
            uint64_t(n)*tile_width*2+uint64_t(recipe_.pixels)*3,launches_};
}
bool VisionEncoder::project(MatrixView tiles, uint32_t t, uint32_t h, uint32_t w,
                            Workspace ws, VisionSpan& out) {
    return project_at(tiles,t,h,w,out.first_row,0,ws,out);
}
bool VisionEncoder::project_at(MatrixView tiles, uint32_t t, uint32_t h, uint32_t w,
                               uint64_t absolute, int64_t prior, Workspace ws, VisionSpan& out) {
    uint32_t n;
    if (!dimensions(t,h,w,n) || !workspace_bytes(n) || ws.bytes < workspace_bytes(n) ||
        !ws.data || uintptr_t(ws.data)%4 || !fits(uintptr_t(ws.data),ws.bytes,UINTPTR_MAX) ||
        !tiles.data || uintptr_t(tiles.data)%2 || tiles.rows != n || tiles.columns != tile_width ||
        tiles.dtype != Dtype::Bf16 || tiles.bytes != uint64_t(n)*tile_width*2 ||
        !fits(uintptr_t(tiles.data),tiles.bytes,UINTPTR_MAX) ||
        (tiles.stride_bytes && tiles.stride_bytes != tile_width*2)) return false;
    const auto r = recipe_;
    if (tower_) {
        if (!tower_->resident_bytes || !tower_->patch.valid(r.width,tile_width) ||
            !tower_->projector.valid(r.hidden,r.width)) return false;
        for (auto& m : tower_->block)
            if (!m.norm1.weight || !m.norm2.weight || !m.qkv.valid(3*r.width,r.width) ||
                !m.out.valid(r.width,r.width) || !m.up.valid(r.intermediate,r.width) ||
                !m.down.valid(r.width,r.intermediate)) return false;
    }
    const uint64_t count = uint64_t(n)*r.width;
    auto base = static_cast<float*>(ws.data);
    float* projection = tower_ ? base : nullptr;
    if (tower_) base += uint64_t(n)*projection_stride(r);
    Buffers b{base,base+count,base+4*count,base+5*count,
              reinterpret_cast<uint16_t*>(base+5*count+uint64_t(n)*r.intermediate+3*n),projection};
    auto pos = reinterpret_cast<int32_t*>(b.ff+uint64_t(n)*r.intermediate);
    int64_t delta;
    if (!coordinates(absolute,prior,t,h,w,delta,pos,nullptr)) return false;
    auto src = static_cast<const uint16_t*>(tiles.data);
    for (uint64_t i = 0; i < tiles.bytes/2; ++i)
        if (!std::isfinite(unpack_bf16(src[i]))) return false;
    const LinearView patch = tower_ ? tower_->patch : LinearView{};
    const LinearView merger = tower_ ? tower_->projector : LinearView{};
#ifdef __CUDACC__
    // Explicit stream selects CUDA. Tiles, workspace and weight views must
    // then be managed memory accessible to the host boundary checks.
    if (ws.stream) {
        auto stream = static_cast<cudaStream_t>(ws.stream);
        const auto grid = (n+63)/64;
        encode_kernel<0><<<grid,64,0,stream>>>(r,Block{},patch,b,src,n,h*w,0);
        for (unsigned l = 0; l < blocks; ++l) {
            auto m = tower_ ? tower_->block[l] : Block{};
            encode_kernel<1><<<grid,64,0,stream>>>(r,m,LinearView{},b,src,n,h*w,l);
            encode_kernel<2><<<grid,64,0,stream>>>(r,m,LinearView{},b,src,n,h*w,l);
        }
        encode_kernel<3><<<grid,64,0,stream>>>(r,Block{},merger,b,src,n,h*w,0);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
            return false;
    } else
#endif
    {
        for (unsigned i = 0; i < n; ++i) patch_row(r,patch,src,b,i);
        for (unsigned l = 0; l < blocks; ++l) {
            auto m = tower_ ? tower_->block[l] : Block{};
            for (unsigned i = 0; i < n; ++i) project_qkv(r,m,b,i,l);
            for (unsigned i = 0; i < n; ++i) transform_row(r,m,b,i,h*w,l);
        }
        for (unsigned i = 0; i < n; ++i) project_row(r,merger,b,i);
    }
    for (uint64_t i = 0; i < uint64_t(n)*r.hidden; ++i)
        if (!std::isfinite(unpack_bf16(b.output[i]))) return false;
    out = {out.first_row,n,r.hidden,delta,{b.output,uint64_t(n)*r.hidden},{pos,3ULL*n}};
    launches_ += 2*blocks+2;
    return true;
}
bool VisionEncoder::prepare(const VisionSpanC& s, std::span<const int32_t> tokens, uint64_t absolute,
                            int64_t prior, Workspace ws, VisionSpan& out) {
    uint32_t n;
    if (!abi::header(&s) || s.encoding > 1 || s.hidden != recipe_.hidden ||
        !dimensions(s.grid_t,s.grid_h,s.grid_w,n) || n != s.token_count ||
        !fits(s.first_row,n,tokens.size())) return false;
    for (auto id : tokens.subspan(s.first_row,n)) if (uint32_t(id) != recipe_.placeholder) return false;
    const uint64_t bytes = 2ULL*n*(s.encoding ? tile_width : s.hidden);
    if (!host_buffer(s.data,bytes,2) || !host_buffer(s.positions,s.encoding ? 0 : 12ULL*n,4))
        return false;
    int64_t delta;
    auto positions = static_cast<const int32_t*>(s.positions.ptr);
    if (!coordinates(absolute,prior,s.grid_t,s.grid_h,s.grid_w,delta,nullptr,positions) ||
        delta != s.rope_delta) return false;
    out.first_row = s.first_row;
    if (!s.encoding) {
        auto data = static_cast<const uint16_t*>(s.data.ptr);
        for (size_t i = 0; i < bytes/2; ++i) if (!std::isfinite(unpack_bf16(data[i]))) return false;
        out = {s.first_row,n,s.hidden,delta,{data,bytes/2},{positions,3ULL*n}};
        return true;
    }
    MatrixView input{const_cast<void*>(s.data.ptr),bytes,2*tile_width,n,tile_width,2,Dtype::Bf16};
    return project_at(input,s.grid_t,s.grid_h,s.grid_w,absolute,prior,ws,out);
}
} // namespace hdlab::vision
