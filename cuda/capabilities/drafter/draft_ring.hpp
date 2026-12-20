#pragma once
#include "quant/rht_kv/rht_kv.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>

namespace hdlab::drafter {
inline constexpr uint64_t kv_limit = 4ULL<<30;
struct DraftLayout {
    static constexpr unsigned dim = 128, heads = 8, layers = 5, slack = 16;
    static constexpr unsigned planes = layers*heads*2;
    static constexpr uint64_t token_bytes = planes*(dim+sizeof(float));
    uint32_t window{4096}, sink{16};
    constexpr bool valid() const {
        return window >= 2048 && window <= 4096 && (sink == 0 || sink == 4 || sink == 16);
    }
    HDLAB_HD constexpr unsigned physical() const { return window+slack; }
    HDLAB_HD constexpr unsigned slot(uint64_t pos) const {
        return pos < sink ? unsigned(pos) : sink+(pos-sink)%(physical()-sink);
    }
    constexpr uint64_t bytes() const { return token_bytes*physical(); }
    constexpr uint64_t bundle_bytes() const { return token_bytes*window; }
    constexpr uint64_t allocation(uint64_t slots) const {
        return valid() && slots <= kv_limit/bytes() ? bytes()*slots : 0;
    }
};
static_assert(DraftLayout::token_bytes == 10560);

// Form phases once per absolute position on the host. The device receives
// them as read-only launch parameters, so large angles need no local scratch.
struct DraftRope {
    struct Phase { float c, s; };
    Phase phase[64];
    DraftRope(uint64_t pos, float theta) {
        for (unsigned j = 0; j < 64; ++j) {
            const float t = float(pos)*std::pow(theta,-float(j)/64);
            phase[j] = {std::cos(t),std::sin(t)};
        }
    }
    HDLAB_HD float rotate(unsigned j,float a,float b) const {
        const auto p = phase[j%64];
        return a*p.c + (j < 64 ? -b : b)*p.s;
    }
    void apply(float* x) const {
        for (unsigned j = 0; j < 64; ++j) {
            const float a = x[j], b = x[j+64];
            x[j] = rotate(j,a,b);
            x[j+64] = rotate(j+64,b,a);
        }
    }
};

// One lease in separate_draft_KV. All code planes precede all scale planes,
// so even non-multiple-of-four windows preserve 16-byte row alignment.
class DraftRing {
public:
    using Vector = std::span<const float,128>;
    bool bind(DraftLayout layout, std::span<std::byte> storage) {
        if (!layout.valid() || storage.size() != layout.bytes() || !storage.data() ||
            uintptr_t(storage.data())%16) return false;
        layout_ = layout;
        data_ = reinterpret_cast<int8_t*>(storage.data());
        scales_ = reinterpret_cast<float*>(data_+layout.planes*layout.physical()*layout.dim);
        reset();
        return true;
    }
    // One preallocated workspace is shared by serial submissions on this worker.
    void device_workspace(float* ptr) { workspace_ = ptr; }
    int8_t* mutable_codes() { return data_; }
    float* mutable_scales() { return scales_; }
    const DraftLayout& layout() const { return layout_; }
    float* device_scratch() { return workspace_; }
    bool advance_committed(unsigned n) {
        if (!data_ || end_ != committed_ || committed_ > UINT64_MAX-n) return false;
        committed_ += n;
        end_ = committed_;
        return true;
    }
    void restore_committed(uint64_t saved) { committed_ = end_ = saved; }
    void reset() { committed_ = end_ = 0; }
    uint64_t committed() const { return committed_; }
    uint64_t end() const { return end_; }
    uint64_t position(unsigned i, uint64_t cut) const {
        if (i < layout_.sink || cut <= layout_.window) return i;
        return cut-layout_.window+i;
    }
    // Rewarm the retained suffix at its absolute positions, after the sink.
    bool resume_suffix(uint64_t cut) {
        if (end_ != committed_ || end_ != layout_.sink || cut <= layout_.window) return false;
        committed_ = end_ = position(layout_.sink,cut);
        return true;
    }
    unsigned size() const { return unsigned(std::min<uint64_t>(end_,layout_.window)); }
    const int8_t* codes(unsigned plane, uint64_t pos) const {
        return data_ + index(plane,pos)*128;
    }
    float scale(unsigned plane, uint64_t pos) const { return scales_[index(plane,pos)]; }
    static void rope(float* x, uint64_t pos, float theta) {
        DraftRope(pos,theta).apply(x);
    }
    // Append a complete token [layer,head,128]. No cursor changes on error.
    bool append(std::span<const float> k, std::span<const float> v, float theta = 1e7f) {
        if (!data_ || end_ == UINT64_MAX || end_-committed_ >= layout_.slack ||
            k.size() != 40*128 || v.size() != k.size() || !(theta > 0)) return false;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (workspace_) {
            if (!device_append(k.data(),v.data(),theta)) return false;
            ++end_;
            return true;
        }
#endif
        const DraftRope rotation(end_,theta);
        for (unsigned i = 0; i < 40; ++i) {
            if (!store(i*2,k.data()+128*i,&rotation) || !store(i*2+1,v.data()+128*i,nullptr)) return false;
        }
        ++end_;
        return true;
    }
    bool commit(unsigned accepted) {
        if (accepted > end_-committed_) return false;
        committed_ += accepted;
        end_ = committed_;
        return true;
    }
    void rewind() { end_ = committed_; }
    bool attend(unsigned layer, unsigned head, uint64_t pos, Vector q,
                std::span<float,128> out, float theta = 1e7f) const {
        if (!end_ || layer >= 5 || head >= 8 || pos+1 != end_ || !(theta > 0)) return false;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (workspace_) return device_attend(2*(layer*8+head),q.data(),out.data(),theta);
#endif
        float x[128];
        std::copy(q.begin(),q.end(),x);
        rope(x,pos,theta);
        quant::rht_kv::rotate<128>(x);
        const auto p = 2*(layer*8+head);
        std::fill(out.begin(),out.end(),0.f);
        float mass = 0, maximum = -INFINITY;
        for (unsigned i = 0; i < size(); ++i) {
            auto t = position(i,end_);
            float dot = 0;
            auto k = codes(p,t), v = codes(p+1,t);
            for (unsigned j = 0; j < 128; ++j) dot += x[j]*k[j];
            dot *= scale(p,t)/std::sqrt(128.f);
            float next = std::max(maximum,dot), a = std::exp(maximum-next), b = std::exp(dot-next);
            float factor = b*scale(p+1,t);
            for (unsigned j = 0; j < 128; ++j) out[j] = a*out[j]+factor*v[j];
            mass = a*mass+b;
            maximum = next;
        }
        for (float& y : out) y /= mass;
        quant::rht_kv::inverse<128>(out.data());
        return std::isfinite(mass);
    }
    // Canonical oldest-first image. Unused window rows are zero, slack and
    // uncommitted rows are never exported. The bundle header owns the cut.
    bool transfer(std::span<std::byte> image, uint64_t cut, bool load) {
        if (!data_ || image.size() != layout_.bundle_bytes() || (!load && cut != committed_))
            return false;
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
        if (workspace_) return device_transfer(image,cut,load);
#endif
        if (!load) std::memset(image.data(),0,image.size());
        for (unsigned p = 0; p < layout_.planes; ++p) {
            for (unsigned i = 0; i < std::min<uint64_t>(cut,layout_.window); ++i) {
                auto dst = index(p,position(i,cut)), src = p*layout_.window+i;
                auto row = image.data()+src*128;
                auto scale = image.data()+layout_.planes*layout_.window*128+src*4;
                if (load) {
                    std::memcpy(data_+dst*128,row,128);
                    std::memcpy(scales_+dst,scale,4);
                    if (!(scales_[dst] > 0 && std::isfinite(scales_[dst]))) return false;
                } else {
                    std::memcpy(row,data_+dst*128,128);
                    std::memcpy(scale,scales_+dst,4);
                }
            }
        }
        if (load) committed_ = end_ = cut;
        return true;
    }
private:
    unsigned index(unsigned plane,uint64_t pos) const {
        return plane*layout_.physical()+layout_.slot(pos);
    }
    bool store(unsigned p,const float* input,const DraftRope* rotation) {
        float x[128];
        std::copy_n(input,128,x);
        if (rotation) rotation->apply(x);
        quant::rht_kv::rotate<128>(x);
        const auto ix = index(p,end_);
        return quant::rht_kv::quantize<128>(x,data_+128*ix,scales_[ix]);
    }
    bool device_append(const float*,const float*,float);
    bool device_attend(unsigned,const float*,float*,float) const;
    bool device_transfer(std::span<std::byte>,uint64_t,bool);
    float* workspace_{};
    DraftLayout layout_{};
    int8_t* data_{};
    float* scales_{};
    uint64_t committed_{}, end_{};
};
} // namespace hdlab::drafter
