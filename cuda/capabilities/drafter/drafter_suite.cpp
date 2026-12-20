#include "drafter_suite.hpp"
#include "drafter_sm80.cuh"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <cmath>

namespace hdlab::drafter {
namespace {
bool legal(const WeightView& w) {
    return w.data.data && w.data.bytes && w.rows && w.columns && !w.rank && w.rank_count == 1 &&
           fits(uintptr_t(w.data.data),w.data.bytes,UINTPTR_MAX);
}
bool valid_history(StorageView h) {
    return h.dtype == Dtype::U32 && !(h.bytes%4) && (!h.bytes || h.data) &&
           !(uintptr_t(h.data)%4) && fits(uintptr_t(h.data),h.bytes,UINTPTR_MAX);
}
bool valid_ids(std::span<const int32_t> ids, uint32_t vocab) {
    for (auto id : ids) if (id < 0 || uint32_t(id) >= vocab) return false;
    return true;
}
} // namespace
bool parse_sha256(std::string_view s, Digest& out) {
    if (s.size() != 64) return false;
    Digest d;
    for (unsigned i = 0; i < d.size(); ++i) {
        const auto* p = s.data()+2*i;
        auto result = std::from_chars(p,p+2,d[i],16);
        if (result.ec != std::errc{} || result.ptr != p+2) return false;
    }
    out = d;
    return true;
}
bool DraftPolicy::init(const DrafterConfig& c, Workspace) {
    if (!(c.confidence_threshold >= 0 && c.confidence_threshold <= 1) ||
        c.tap_attn > TapAttnKind::SlidingAttention ||
        (strategy() != DraftStrategy::BlockTapDrafter && !c.tap_layers.empty())) return false;
    limit_ = c.block_size;
    threshold_ = c.confidence_threshold;
    confidence_ = 1;
    accepted_ = 0;
    recycle_ = c.token_recycling;
    return true;
}
bool DraftPolicy::update(std::span<const int32_t> tokens, float confidence, Workspace) {
    if (!(confidence >= 0 && confidence <= 1) || (limit_ && tokens.size() > limit_) ||
        !valid_ids(tokens,vocabulary_ ? vocabulary_ : UINT32_MAX) ||
        !fits(accepted_,tokens.size(),UINT64_MAX)) return false;
    accepted_ += tokens.size();
    confidence_ = confidence;
    return true;
}
uint32_t DraftPolicy::depth(uint32_t requested) const {
    if (limit_) requested = std::min(limit_,requested);
    if (!threshold_ || !requested) return requested;
    if (confidence_ < threshold_) return 0;
    // Apply feedback to the configured block ceiling once. A caller can
    // safely pass the admitted span back into propose without shrinking twice.
    const auto ceiling = limit_ ? limit_ : requested;
    return std::min(requested,uint32_t(std::ceil(double(ceiling)*confidence_)));
}
bool SuffixDrafter::init(const DrafterConfig& c, Workspace ws) {
    if (!DraftPolicy::init(c,ws)) return false;
    cache_.fill({});
    return true;
}
bool SuffixDrafter::update(std::span<const int32_t> ids, float confidence, Workspace ws) {
    if (!DraftPolicy::update(ids,confidence,ws)) return false;
    for (size_t i = 1; i < ids.size(); ++i) remember(ids[i-1],ids[i]);
    return true;
}
void SuffixDrafter::remember(int32_t from, int32_t to) {
    if (recycle_ && from >= 0 && to >= 0) cache_[from%cache_.size()] = {from,to};
}
size_t SuffixDrafter::candidates(std::span<const int32_t> h, std::span<int32_t> out) const {
    if (h.empty()) return 0;
    size_t n = match(h,out);
    while (recycle_ && n < out.size()) {
        auto from = n ? out[n-1] : h.back();
        const auto& edge = cache_[uint32_t(from)%cache_.size()];
        if (from < 0 || edge.from != from) break;
        out[n++] = edge.to;
    }
    return n;
}
size_t SuffixDrafter::match(std::span<const int32_t> h, std::span<int32_t> out) {
    if (h.size() < 2 || out.empty()) return 0;
    // Prefer a longer suffix, then the most recent occurrence with a continuation.
    size_t best = 0, at = 0;
    for (size_t end = h.size()-1; end; --end) {
        size_t n = 0;
        while (n < end && n < 256 && h[end-1-n] == h[h.size()-1-n]) ++n;
        if (n > best) {
            best = n;
            at = end;
            if (n == 256 || n == end) break;
        }
    }
    if (!best) return 0;
    const size_t n = std::min(out.size(),h.size()-at);
    std::copy_n(h.data()+at,n,out.data());
    return n;
}
bool SuffixDrafter::propose(StorageView h, StorageView, const TapBuffer* tap, Workspace,
                            std::span<int32_t> out) {
    return !tap && valid_history(h) && !out.empty() &&
        out.size() <= depth(uint32_t(out.size())) &&
        candidates({static_cast<const int32_t*>(h.data),h.bytes/4},out) == out.size();
}
bool ExternalMtpDrafter::init(const DrafterConfig& c, Workspace ws) {
    if (!hidden_ || ws.bytes < cost_.scratch_bytes || (cost_.scratch_bytes && !ws.data))
        return false;
#ifdef __CUDACC__
    if (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(gather_head),0) != cudaSuccess)
        return false;
#endif
    vocabulary_ = vocab_;
    return DraftPolicy::init(c,ws);
}
bool ExternalMtpDrafter::bind(const Target& t, const Sidecar& s, Predict fn, const LegacyMapping* map) {
    if (hidden_ || !fn || !s.verified || !s.weights || !t.hidden || !t.vocab || !t.layers ||
        t.weights_sha256 == Digest{} || t.tokenizer == Digest{} || s.file_sha256 == Digest{} ||
        t.tokenizer != s.tokenizer || s.hidden != t.hidden || s.vocab != t.vocab ||
        s.layers != 1 || s.views.empty() || !std::all_of(s.views.begin(),s.views.end(),legal))
        return false;
    if (s.format == Container::Fitq) {
        if (t.weights_sha256 != s.weights_sha256 || s.fingerprint || s.token_tag ||
            !std::all_of(s.views.begin(),s.views.end(),capabilities::valid_weight)) return false;
    } else if (s.format == Container::Vxd) {
        if (!map || map->weights_sha256 != t.weights_sha256 || map->tokenizer != t.tokenizer ||
            map->file_sha256 != s.file_sha256 || map->fingerprint != s.fingerprint ||
            map->token_tag != s.token_tag || s.fingerprint != vxd_fingerprint ||
            s.token_tag != vxd_token_tag || s.hidden != 2560 || s.vocab != 248320 ||
            s.views.size() != 34 || s.inventory != std::array<uint32_t,5>{3,1,11,10,9}) return false;
    } else return false;
    views_.assign(s.views.begin(),s.views.end());
    predict_ = fn;
    hidden_ = t.hidden;
    vocab_ = t.vocab;
    cost_ = {s.weights,2ULL*hidden_+2048+16,0,s.scratch,views_.size()*sizeof(WeightView),0};
    return true;
}
bool ExternalMtpDrafter::bind_synthetic(uint32_t h, uint32_t v, uint64_t bytes) {
    if (hidden_ || !h || !v || !bytes) return false;
    hidden_ = h;
    vocab_ = v;
    synthetic_ = true;
    cost_ = {bytes,2ULL*h+2048+16,0,2ULL*h,0,0};
    return true;
}
bool ExternalMtpDrafter::vocab64k(std::span<const int32_t> ids) {
    if (!vocab_ || ids.size() > 65536 || ids.size() > vocab_ || !valid_ids(ids,vocab_)) return false;
    std::vector<int32_t> copy(ids.begin(),ids.end());
    std::sort(copy.begin(),copy.end());
    if (std::adjacent_find(copy.begin(),copy.end()) != copy.end()) return false;
    const uint64_t base = cost_.weights-ids_.size()*4;
    if (!fits(base,ids.size_bytes(),UINT64_MAX)) return false;
    cost_.weights = base+ids.size_bytes();
    cost_.host_bytes = views_.size()*sizeof(WeightView)+ids.size_bytes();
    ids_.assign(ids.begin(),ids.end());
    return true;
}
bool ExternalMtpDrafter::propose(StorageView h, StorageView x, const TapBuffer* tap,
                                 Workspace ws, std::span<int32_t> out) {
    if (!hidden_ || out.size() > depth(uint32_t(out.size())) || tap || !x.data || x.bytes != 2ULL*hidden_ || x.dtype != Dtype::Bf16 ||
        uintptr_t(x.data)%2 || out.empty() || !valid_history(h) ||
        ws.bytes < cost_.scratch_bytes || (cost_.scratch_bytes && !ws.data)) return false;
    if (synthetic_) {
        auto v = static_cast<const uint16_t*>(x.data);
        uint32_t seed = h.bytes ? uint32_t(static_cast<const int32_t*>(h.data)[h.bytes/4-1]) : 0;
        for (unsigned j = 0; j < hidden_; ++j) seed = seed*16777619u ^ v[j];
        for (auto& token : out) {
            token = auxiliary_id(seed,vocab_,ids_.data(),uint32_t(ids_.size()));
            seed = seed*1664525u+1013904223u;
        }
    } else if (!predict_(views_,h,x,nullptr,ws,ids_,out)) return false;
    ++cost_.launches;
    return valid_ids(out,vocab_);
}
#ifdef __CUDACC__
bool DraftRing::device_append(const float* k,const float* v,float theta) {
    constexpr auto width = 40*128;
    if (cudaMemcpy(workspace_,k,width*4,cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(workspace_+width,v,width*4,cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(workspace_+2*width,0,4) != cudaSuccess) return false;
    append_vectors<<<80,8>>>(layout_,data_,scales_,end_,workspace_,DraftRope(end_,theta));
    float invalid = 0;
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpy(&invalid,workspace_+2*width,4,cudaMemcpyDeviceToHost) == cudaSuccess && !invalid;
}
bool DraftRing::device_attend(unsigned plane,const float* query,float* out,float theta) const {
    if (cudaMemcpy(workspace_,query,512,cudaMemcpyHostToDevice) != cudaSuccess) return false;
    ring_attention<<<1,8>>>(layout_,data_,scales_,plane,end_,workspace_,DraftRope(end_-1,theta));
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpy(out,workspace_,512,cudaMemcpyDeviceToHost) == cudaSuccess &&
           std::all_of(out,out+128,[](float x) { return std::isfinite(x); });
}
bool DraftRing::device_transfer(std::span<std::byte> image,uint64_t cut,bool load) {
    const uint64_t rows = std::min<uint64_t>(cut,layout_.window);
    const size_t scale_base = size_t(layout_.planes)*layout_.window*128;
    if (load) {
        for (unsigned p = 0; p < layout_.planes; ++p) {
            for (unsigned i = 0; i < rows; ++i) {
                float s = 0;
                std::memcpy(&s,image.data()+scale_base+(size_t(p)*layout_.window+i)*4,4);
                if (!(s > 0 && std::isfinite(s))) return false;
            }
        }
    } else {
        std::memset(image.data(),0,image.size());
    }
    auto copy_span = [&](unsigned plane,unsigned img_off,unsigned dev_slot,unsigned count) {
        if (!count) return true;
        const cudaMemcpyKind kind = load ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        const size_t dev = size_t(plane)*layout_.physical()+dev_slot;
        const size_t img = size_t(plane)*layout_.window+img_off;
        auto copy = [&](void* device,void* host,size_t bytes) {
            return cudaMemcpy(load ? device : host,load ? host : device,bytes,kind) == cudaSuccess;
        };
        return copy(data_+dev*128,image.data()+img*128,size_t(count)*128) &&
               copy(scales_+dev,image.data()+scale_base+img*4,size_t(count)*4);
    };
    for (unsigned plane = 0; plane < layout_.planes; ++plane) {
        if (cut <= layout_.window) {
            if (!copy_span(plane,0,0,unsigned(rows))) return false;
        } else {
            const unsigned sink = layout_.sink;
            const unsigned phys = layout_.physical();
            const unsigned suffix = layout_.window-sink;
            const unsigned start = layout_.slot(cut-layout_.window+sink);
            const unsigned first = std::min(suffix,phys-start);
            const unsigned rem = suffix-first;
            if (!copy_span(plane,0,0,sink)) return false;
            if (!copy_span(plane,sink,start,first)) return false;
            if (!copy_span(plane,sink+first,sink,rem)) return false;
        }
    }
    if (load) committed_ = end_ = cut;
    return true;
}
#endif
bool BlockTapDrafter::bind_activations(TapConfig c) {
    return configure(std::move(c),true);
}
bool BlockTapDrafter::configure(TapConfig c,bool activations) {
    uint64_t n;
    if (config_.generation || !c.generation || !c.tap_id || !c.hidden || !c.vocab ||
        !c.weights || !c.rows || !c.layout.allocation(c.slots) || c.kv_bytes > kv_limit ||
        (c.kv_bytes && c.kv_bytes < c.layout.allocation(c.slots)) ||
        c.layer_ids.empty() || c.layer_ids.size() > c.layers ||
        !checked_mul(uint64_t(c.rows)*c.hidden,2*c.layer_ids.size(),n) ||
        !fits(n,c.scratch,SIZE_MAX)) return false;
    for (size_t i = 0; i < c.layer_ids.size(); ++i) {
        if (c.layer_ids[i] >= c.layers) return false;
        for (size_t j = 0; j < i; ++j) if (c.layer_ids[i] == c.layer_ids[j]) return false;
    }
    if (!activations) storage_.resize(n/2);
    seen_.resize(c.layer_ids.size());
    vocabulary_ = c.vocab;
    cost_ = {c.weights,0,c.layout.allocation(c.slots),tap_bytes()+c.scratch,
             c.layer_ids.size()*(sizeof(uint32_t)+sizeof(uint8_t)),0};
#ifdef __CUDACC__
    if (!checked_add(cost_.scratch_bytes,4*draft_floats,cost_.scratch_bytes)) return false;
#endif
    if (activations) cost_.host_bytes += n;
    config_ = std::move(c);
    return true;
}
bool BlockTapDrafter::bind(TapConfig c, const fitq10::Container& source, BlockWeights b,
                           BlockPredict fn) {
    if ((bool(fn) == bool(b.predict)) || (bool(b.project) != bool(b.predict)) ||
        b.tensors.empty() || !b.lm_head || !capabilities::valid_weight(*b.lm_head) ||
        b.lm_head->rows != c.vocab || b.lm_head->columns != c.hidden) return false;
    std::vector<WeightView> views;
    c.weights = 0;
    for (auto name : b.tensors) {
        auto w = capabilities::weight(source,name);
        if (!w || w->data.data == b.lm_head->data.data ||
            !capabilities::charge_weight(*w,c.weights)) return false;
        views.push_back(*w);
    }
    if ((!b.shared_lm_head && !capabilities::charge_weight(*b.lm_head,c.weights)) ||
        !configure(std::move(c))) return false;
    views_ = std::move(views);
    cost_.host_bytes += views_.size()*sizeof(WeightView);
    project_ = b.project;
    ring_predict_ = b.predict;
    predict_block_ = fn;
    head_ = *b.lm_head;
    shared_ = b.shared_lm_head;
    return true;
}
bool BlockTapDrafter::bind(TapConfig c, Predict fn, std::span<const WeightView> views) {
    if (!fn || views.empty() || !std::all_of(views.begin(),views.end(),capabilities::valid_weight) ||
        !configure(std::move(c))) return false;
    predict_ = fn;
    views_.assign(views.begin(),views.end());
    cost_.host_bytes += views_.size()*sizeof(WeightView);
    return true;
}
bool BlockTapDrafter::bind_synthetic(TapConfig c) { return configure(std::move(c)); }
uint64_t BlockTapDrafter::allocated_device_bytes() const {
#ifdef __CUDACC__
    return (allocation_ ? cost_.kv_bytes : 0)+(device_scratch_ ? 4*draft_floats : 0);
#else
    return 0;
#endif
}
BlockTapDrafter::~BlockTapDrafter() {
#ifdef __CUDACC__
    if (device_scratch_) cudaFree(device_scratch_);
    if (allocation_) cudaFree(allocation_);
#else
    delete[] allocation_;
#endif
}
bool BlockTapDrafter::select(unsigned slot,int32_t root) {
    root_ = root;
    current_ = ring(slot);
    return current_ != nullptr;
}
// Asset-free projection. Each head reads a deterministic token embedding.
// The ring codec itself takes full, unprojected absolute positions.
bool BlockTapDrafter::append_token(DraftRing& ring, int32_t token) {
    float x[40*128];
    if (project_) {
        float value[40*128];
        return project_(views_,token,ring.end(),std::span{x},std::span{value}) && ring.append(x,value);
    }
    for (unsigned i = 0; i < 40*128; ++i)
        x[i] = (int((uint32_t(token)*997+i*31)%257)-128)/128.f;
    return ring.append(x,x);
}
bool BlockTapDrafter::publish(unsigned slot, uint64_t pos, int32_t token) {
    auto* r = ring(slot);
    if (!r || token < 0 || uint32_t(token) >= vocabulary_) return false;
    if (pos < r->committed()) return true; // published by update
    if (pos != r->committed()) return false;
    r->rewind();
    return append_token(*r,token) && r->commit(1);
}
bool BlockTapDrafter::init(const DrafterConfig& c, Workspace ws) {
    if (!config_.generation || !c.block_size || c.block_size >= DraftLayout::slack ||
        !std::equal(c.tap_layers.begin(),c.tap_layers.end(),config_.layer_ids.begin(),config_.layer_ids.end()) ||
        ((predict_ || predict_block_ || ring_predict_) && c.shared_lm_head != shared_) ||
        ws.bytes < config_.scratch || (config_.scratch && !ws.data) ||
        !DraftPolicy::init(c,ws)) return false;
#ifdef __CUDACC__
    if (configure_sm80_kernel_attrs(reinterpret_cast<const void*>(append_vectors),0) != cudaSuccess ||
        configure_sm80_kernel_attrs(reinterpret_cast<const void*>(ring_attention),0) != cudaSuccess ||
        (!device_scratch_ && cudaMalloc(&device_scratch_,4*draft_floats) != cudaSuccess)) return false;
#endif
    if (!allocation_) {
#ifdef __CUDACC__
        if (cudaMalloc(&allocation_,cost_.kv_bytes) != cudaSuccess ||
            cudaMemset(allocation_,0,cost_.kv_bytes) != cudaSuccess) return false;
#else
        allocation_ = new std::byte[cost_.kv_bytes];
#endif
    }
    auto layout = config_.layout;
    if (c.tap_attn == TapAttnKind::SlidingAttention) layout.sink = 0;
    rings_.resize(config_.slots);
    for (unsigned i = 0; i < config_.slots; ++i) {
        if (!rings_[i].bind(layout,{allocation_+layout.bytes()*i,layout.bytes()})) return false;
        rings_[i].device_workspace(device_scratch_);
    }
    select(0);
    attention_ = c.tap_attn;
    if (predict_block_ || ring_predict_) scores_.resize(limit_);
    live_ = {};
    has_root_ = false;
    recorded_ = produced_ = 0;
    mean_ = -1;
    return true;
}
bool BlockTapDrafter::lease(uint64_t id, uint64_t generation, uint32_t first, uint32_t count,
                             std::span<const uint32_t> layers, uint64_t offset, uint64_t capacity,
                             TapBuffer& out) {
    if (!id || id != config_.tap_id || generation != config_.generation || !count ||
        !fits(first,count,config_.rows) || offset%2 || capacity > tap_bytes() ||
        !fits(offset,uint64_t(count)*config_.hidden*2*config_.layer_ids.size(),capacity) ||
        !std::equal(layers.begin(),layers.end(),config_.layer_ids.begin(),config_.layer_ids.end()))
        return false;
    out = live_ = {id,generation,offset,capacity,0,first,count,config_.hidden,2,
                    config_.layer_ids,storage_.data()};
    recorded_ = produced_ = 0;
    mean_ = -1;
    std::fill(seen_.begin(),seen_.end(),0);
    return true;
}
bool BlockTapDrafter::valid(const TapBuffer& b) const {
    return b.tap_id && b.tap_id == live_.tap_id && b.generation == live_.generation &&
        b.offset_bytes == live_.offset_bytes && b.capacity_bytes == live_.capacity_bytes &&
        b.data == live_.data && b.layer_ids.data() == config_.layer_ids.data() &&
        b.layer_ids.size() == seen_.size() && b.first_row == live_.first_row &&
        b.row_count == live_.row_count && b.hidden == config_.hidden && b.element_bytes == 2 && !b.rank;
}
bool BlockTapDrafter::tap_hidden(const TapBuffer& tap, StorageView x, Workspace) {
    const uint64_t stride = 2ULL*config_.hidden;
    if (!valid(tap) || recorded_ >= seen_.size() || x.dtype != Dtype::Bf16 || !x.data ||
        uintptr_t(x.data)%2 || (x.stride_bytes && x.stride_bytes != 2 && x.stride_bytes != stride) ||
        x.bytes%stride || x.bytes/stride > config_.rows ||
        !fits(uintptr_t(x.data),x.bytes,UINTPTR_MAX)) return false;
    auto next = std::find(seen_.begin(),seen_.end(),0)-seen_.begin();
    return capture(tap,{tap.tap_id,tap.generation,tap.rank,tap.layer_ids[next],
        uint32_t(x.bytes/stride),tap.hidden,2,{static_cast<const std::byte*>(x.data),x.bytes}});
}
bool BlockTapDrafter::capture(const TapBuffer& tap, const TapSource& src) {
    if (!valid(tap)) return false;
    auto p = std::find(tap.layer_ids.begin(),tap.layer_ids.end(),src.layer);
    if (p == tap.layer_ids.end()) return true;
    auto& seen = seen_[p-tap.layer_ids.begin()];
    if (seen || !record_tap<true>(&tap,&src)) return false;
    seen = 1;
    ++recorded_;
    ++cost_.launches;
    return true;
}
bool BlockTapDrafter::propose(StorageView h, StorageView x, const TapBuffer* tap, Workspace ws,
                              std::span<int32_t> out) {
    produced_ = 0;
    mean_ = -1;
    if (!tap || !valid(*tap) || recorded_ != seen_.size() || out.empty() || !valid_history(h) ||
        ws.bytes < config_.scratch || (config_.scratch && !ws.data) || out.size() > UINT32_MAX)
        return false;
    out = out.first(depth(uint32_t(out.size())));
    if (out.empty() || !current_ || out.size() >= DraftLayout::slack) return false;
    current_->rewind();
    if (current_->committed() > h.bytes/4) return false;
    for (auto pos = current_->committed(); pos < h.bytes/4; ++pos)
        if (!append_token(*current_,static_cast<const int32_t*>(h.data)[pos]) ||
            !current_->commit(1)) return false;
    has_root_ = root_ >= 0;
    if (has_root_) {
        if (uint32_t(root_) >= vocabulary_ || !append_token(*current_,root_)) return false;
        pending_[0] = root_;
    }
    if (predict_block_ || ring_predict_) {
        if (scores_.size() < out.size()) return false;
        auto scores = std::span{scores_}.first(out.size());
        std::fill(scores.begin(),scores.end(),NAN);
        if (ring_predict_) {
            if (!ring_predict_(views_,&head_,attention_,h,x,*tap,ws,*current_,out,scores)) return false;
        } else if (!predict_block_(views_,&head_,attention_,h,x,*tap,ws,out,scores)) return false;
        double sum = 0;
        for (size_t j = 0; j < scores.size(); ++j) {
            if (!(scores[j] >= 0 && scores[j] <= 1)) return false;
            if (scores[j] < threshold_) { out = out.first(j); break; }
            sum += scores[j];
        }
        mean_ = out.empty() ? 0 : float(sum/out.size());
    } else if (predict_) {
        if (!predict_(views_,h,x,tap,ws,{},out)) return false;
    } else {
        uint32_t seed = 0;
        const uint64_t stride = uint64_t(tap->row_count)*tap->hidden;
        for (size_t l = 0; l < seen_.size(); ++l)
            for (unsigned j = 0; j < tap->hidden; ++j)
                seed = seed*16777619u ^ storage_[tap->offset_bytes/2+(l+1)*stride-tap->hidden+j];
        if (current_->end()) {
            float q[128], y[128];
            for (unsigned j = 0; j < 128; ++j)
                q[j] = quant::from_bf16(storage_[tap->offset_bytes/2+stride-tap->hidden+j%tap->hidden]);
            if (!current_->attend(4,0,current_->end()-1,q,y)) return false;
            for (float x : y) seed = seed*16777619u ^ quant::bits(x);
        }
        for (auto& id : out) id = int32_t(++seed%config_.vocab);
    }
    ++cost_.launches;
    if (!valid_ids(out,config_.vocab)) return false;
    for (unsigned j = 0; j < out.size(); ++j) {
        pending_[has_root_+j] = out[j];
        if (!append_token(*current_,out[j])) { current_->rewind(); return false; }
    }
    produced_ = uint32_t(out.size());
    return true;
}
bool BlockTapDrafter::update(std::span<const int32_t> tokens, float confidence, Workspace ws) {
    if (!DraftPolicy::update(tokens,confidence,ws)) return false;
    if (current_) {
        const auto count = tokens.size()+has_root_;
        if ((!has_root_ || root_ == pending_[0]) && tokens.size() <= produced_ &&
            std::equal(tokens.begin(),tokens.end(),pending_.begin()+has_root_) &&
            current_->end()-current_->committed() >= count)
            current_->commit(unsigned(count));
        else current_->rewind();
    }
    live_ = {};
    has_root_ = false;
    recorded_ = produced_ = 0;
    mean_ = -1;
    return true;
}
bool candidate_tree(VerifyKind kind, uint32_t start, uint64_t cut, uint32_t depth,
                    std::span<const int32_t> tokens, std::span<const uint32_t> parents,
                    std::span<VerifyNode> nodes, std::span<uint32_t> words) {
    const uint64_t n = tokens.size(), stride = ceil_div(n,32);
    if (!n || n > UINT32_MAX-start || nodes.size() != n || words.size() != n*stride ||
        (kind == VerifyKind::Tree && parents.size() != n) ||
        (kind == VerifyKind::Chain && !parents.empty()) ||
        (kind != VerifyKind::Tree && kind != VerifyKind::Chain)) return false;
    std::fill(words.begin(),words.end(),0);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t parent = kind == VerifyKind::Chain ? i-1 : parents[i];
        if ((i ? parent >= i : parent != no_row) || tokens[i] < 0) return false;
        nodes[i] = {i ? start+parent : no_row,uint32_t(tokens[i]),i ? nodes[parent].position+1 : cut,false};
        if (i) std::copy_n(words.data()+parent*stride,stride,words.data()+i*stride);
        words[i*stride+i/32] |= 1u<<(i%32);
    }
    return validate_verify({kind,start,depth,cut,nodes,words});
}
uint32_t admitted_depth(Pressure p) {
    if (!p.scratch || p.queued || !p.deadline_slack || p.verifying >= p.cap ||
        p.active >= p.max_active || (p.decode_cost && p.cost_per_token > p.decode_cost)) return 0;
    return std::min(p.requested,p.max_active-p.active);
}
} // namespace hdlab::drafter
