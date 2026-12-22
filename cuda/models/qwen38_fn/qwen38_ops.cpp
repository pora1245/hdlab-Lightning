#include "qwen38_sm80.cuh"
#include <algorithm>
#include <cstring>

namespace hdlab::qwen38 {
namespace {
bool finite(std::span<const float> x) {
    return std::all_of(x.begin(),x.end(),[](float v) { return std::isfinite(v); });
}
template<class P> bool valid_pages(std::span<const P* const> pages, uint32_t length) {
    return length && length <= context && pages.size() == ceil_div(length,page_tokens) &&
        std::all_of(pages.begin(),pages.end(),[](const auto* p) { return p != nullptr; });
}
} // namespace

bool moe_combine(std::span<const float> dbuf, std::span<float> output, uint32_t width) {
    if (!width || output.size()%width || dbuf.size()%top_k ||
        dbuf.size()/top_k != output.size()) return false;
    for (size_t i = 0; i < output.size(); ++i)
        output[i] = combine_column(dbuf.data()+(i/width)*top_k*width+i%width,width);
    return finite(output);
}
bool route(std::span<const float> logits, std::span<Route> output) {
    if (logits.size()%experts || logits.size()/experts > UINT32_MAX/top_k ||
        output.size() != logits.size()/experts*top_k || !finite(logits)) return false;
    for (uint32_t row = 0; row < logits.size()/experts; ++row) {
        auto scores = logits.subspan(uint64_t(row)*experts,experts);
        const float maximum = *std::max_element(scores.begin(),scores.end());
        float prob[experts], sum = 0;
        for (unsigned i = 0; i < experts; ++i) {
            prob[i] = std::exp(scores[i]-maximum);
            sum += prob[i];
        }
        for (float& p : prob) p /= sum;
        auto best = output.subspan(row*top_k,top_k);
        float mass = 0;
        for (unsigned i = 0; i < top_k; ++i) {
            const auto id = uint32_t(std::max_element(prob,prob+experts)-prob);
            best[i] = {row,id,prob[id],row*top_k+i};
            mass += prob[id];
            prob[id] = -1;
        }
        for (auto& r : best) r.weight /= mass;
    }
    return true;
}

bool hc_mix(std::span<const float> streams, std::span<const float> mix, std::span<float> out) {
    if (out.empty() || streams.size() != out.size()*4 || mix.size() != streams.size() ||
        !finite(mix)) return false;
    for (size_t j = 0; j < out.size(); ++j) {
        float v = 0;
        for (unsigned i = 0; i < 4; ++i) {
            const auto k = i*out.size()+j;
            v += streams[k]*sigmoid(mix[k]);
        }
        out[j] = v*.25f;
    }
    return finite(out);
}
bool hc_inject(std::span<float> streams, std::span<const float,4> gates,
               std::span<const float> block) {
    if (block.empty() || streams.size() != 4*block.size() || !finite(gates)) return false;
    for (unsigned i = 0; i < 4; ++i) {
        const float gate = 2.f*sigmoid(gates[i]*.25f);
        for (size_t j = 0; j < block.size(); ++j) streams[i*block.size()+j] += gate*block[j];
    }
    return finite(streams);
}

bool ple_ids(const PleConstants& c, const Tail& tail, uint32_t token, PleRows& rows) {
    if (token >= vocab || tail.count > 2) return false;
    for (unsigned i = 0; i < tail.count; ++i) if (tail.ids[i] >= vocab) return false;
    for (auto m : c.layer_multipliers) if (!m) return false;
    const auto prev = tail.count ? tail.ids[tail.count-1] : eos_id;
    const auto older = tail.count == 2 ? tail.ids[0] : eos_id;
    uint64_t end = 0;
    for (unsigned i = 0; i < rows.size(); ++i) {
        if (!c.head_vocab_sizes[i] || c.head_offsets[i] < end ||
            !fits(c.head_offsets[i],c.head_vocab_sizes[i],ple_rows)) return false;
        end = c.head_offsets[i]+c.head_vocab_sizes[i];
        rows[i] = ngram_id(c,i,token,prev,older);
    }
    return true;
}
void advance(Tail& tail, uint32_t token, uint64_t position) {
    if (token == eos_id || token == image_id) {
        if (token == eos_id) tail.last_eos = position;
        tail.count = tail.ids[0] = tail.ids[1] = 0;
    } else {
        if (tail.count == 2) tail.ids[0] = tail.ids[1];
        else ++tail.count;
        tail.ids[tail.count-1] = token;
    }
}
DispatchStatus decode_ple(const TableDescriptor& table, std::span<const StorageView> parts,
                          MatrixView out, Workspace) {
#ifdef HDLAB_MODEL_QWEN4_35B
    if (table.format == QuantFormatId::Exact) {
        if (table.width != ple_width || parts.size()!=1 || !parts[0].data ||
            parts[0].dtype!=Dtype::Bf16 || !out.data || out.dtype!=Dtype::F32 ||
            out.columns!=ple_width || !out.rows || out.rows>table.row_count ||
            uintptr_t(out.data)%4) return DispatchStatus::Invalid;
        const auto step = parts[0].stride_bytes ? parts[0].stride_bytes : 2*ple_width;
        const auto stride = out.stride_bytes ? out.stride_bytes : 4*ple_width;
        if (step<2*ple_width || stride<4*ple_width || stride%4 ||
            parts[0].bytes<2*ple_width || (parts[0].bytes-2*ple_width)/step<out.rows-1 ||
            out.bytes<4*ple_width || (out.bytes-4*ple_width)/stride<out.rows-1)
            return DispatchStatus::Capacity;
        for (unsigned r=0;r<out.rows;++r) {
            auto* src = static_cast<const uint8_t*>(parts[0].data)+r*step;
            auto* dst = reinterpret_cast<float*>(static_cast<uint8_t*>(out.data)+r*stride);
            for (unsigned j=0;j<ple_width;++j) dst[j] = quant::from_bf16(quant::load16(src+2*j));
        }
        return DispatchStatus::Ok;
    }
#endif
    if (table.format != QuantFormatId::Int8Row || table.width != ple_width ||
        parts.size() != 2 || !parts[0].data || !parts[1].data ||
        parts[0].dtype != Dtype::U8 || parts[1].dtype != Dtype::F16 ||
        !out.data || out.dtype != Dtype::F32 || out.columns != ple_width ||
        !out.rows || out.rows > table.row_count || uintptr_t(out.data)%4) return DispatchStatus::Invalid;
    const uint64_t data_stride = parts[0].stride_bytes ? parts[0].stride_bytes : ple_width;
    const uint64_t scale_stride = parts[1].stride_bytes ? parts[1].stride_bytes : 2;
    const uint64_t stride = out.stride_bytes ? out.stride_bytes : ple_width*4;
    auto covers = [&](uint64_t bytes,uint64_t step,uint64_t width) {
        return step >= width && bytes >= width && out.rows-1 <= (bytes-width)/step;
    };
    if (stride%4 || !covers(out.bytes,stride,ple_width*4) ||
        !covers(parts[0].bytes,data_stride,ple_width) ||
        !covers(parts[1].bytes,scale_stride,2)) return DispatchStatus::Capacity;
    for (uint64_t r = 0; r < out.rows; ++r) {
        uint16_t bits;
        std::memcpy(&bits,static_cast<const std::byte*>(parts[1].data)+r*scale_stride,2);
        const float scale = half_value(bits);
        if (!scale || !std::isfinite(scale)) return DispatchStatus::Invalid;
        for (unsigned i = 0; i < ple_width; ++i)
            static_cast<float*>(out.data)[r*(stride/4)+i] =
                scale*(int(static_cast<const uint8_t*>(parts[0].data)[r*data_stride+i])-128);
    }
    return DispatchStatus::Ok;
}

bool ple_mix(PleMix m, std::span<const float> hist, uint64_t pos, std::span<float> next) {
    const auto n = m.value.size(), stride = 4*n;
    auto valid = [stride](auto norm) { return norm.empty() || norm.size() == stride; };
    if (!n || n > hidden || pos >= context || m.key.size() != stride ||
        m.hyper.size() != stride || !valid(m.norm_key) || !valid(m.norm_query) ||
        !valid(m.norm_conv) || m.conv.size() != stride*4 || hist.size() != stride*9 ||
        next.size() != stride) return false;
    for (unsigned s = 0; s < 4; ++s) {
        const auto j = s*n;
        auto lag = [&](unsigned back) {
            return pos < back ? nullptr : hist.data()+((pos-back)%9)*stride+j;
        };
        auto norm = [j](auto x) { return x.empty() ? nullptr : x.data()+j; };
        ple_mix_stream(n,n,m.key.data()+j,m.value.data(),norm(m.norm_key),
            norm(m.norm_query),norm(m.norm_conv),m.conv.data()+4*j,
            lag(9),lag(6),lag(3),m.hyper.data()+j,next.data()+j);
    }
    return finite(m.hyper) && finite(next);
}

bool gdn_scan(const GdnBatch& b, std::span<float> state, uint64_t& cut) {
    if (cut != b.first || b.end < cut || b.end > context) return false;
    if (cut == b.end) return true;
    if (!b.heads || !b.keys || b.heads%b.keys || b.heads > gdn_heads ||
        !b.dim || b.dim > state_dim) return false;
    const uint64_t n = b.end-cut;
    if (state.size() != b.heads*b.dim*b.dim || b.q.size() != n*b.keys*b.dim ||
        b.k.size() != b.q.size() || b.v.size() != n*b.heads*b.dim ||
        b.output.size() != b.v.size() || b.decay.size() != n*b.heads ||
        b.beta.size() != b.decay.size() || !finite(b.q) || !finite(b.k) || !finite(b.v))
        return false;
    for (auto gates : {b.decay,b.beta})
        for (float g : gates) if (!(g >= 0 && g <= 1)) return false;
    // Anchor phase is absolute. Prefix, complete chunks and trailing edge
    // share exactly the same recurrence and reduction order.
    for (uint64_t t = cut; t < b.end;) {
        const auto next = std::min(b.end,(t/page_tokens+1)*page_tokens);
        for (; t < next; ++t) for (unsigned h = 0; h < b.heads; ++h) {
            const auto key = ((t-cut)*b.keys+h/(b.heads/b.keys))*b.dim;
            const auto gate = (t-cut)*b.heads+h;
            for (unsigned j = 0; j < b.dim; ++j) {
                const auto value = gate*b.dim+j;
                b.output[value] = update_column(state.data()+(h*b.dim+j)*b.dim,b.dim,
                    b.q.data()+key,b.k.data()+key,b.v[value],b.decay[gate],b.beta[gate]);
            }
        }
    }
    if (!finite(b.output)) return false;
    cut = b.end;
    return true;
}
bool causal_conv(std::span<float> history, std::span<const float> weights,
                 std::span<const float> x, std::span<float> out, uint64_t pos) {
    const auto n = x.size();
    if (!n || n > channels || history.size() != 3*n || weights.size() != 4*n ||
        out.size() != n || pos >= context) return false;
    for (size_t j = 0; j < n; ++j) {
        float y = 0;
        for (unsigned i = 0; i < 3; ++i) y += history[((pos+i)%3)*n+j]*weights[4*j+i];
        y += x[j]*weights[4*j+3];
        history[(pos%3)*n+j] = x[j];
        out[j] = y*sigmoid(y);
    }
    return finite(out);
}
bool prepare_qk(std::span<float> x, std::span<const float> norm,
                std::span<const int32_t,3> positions) {
    if ((!norm.empty() && norm.size() != head_dim) || x.size()%head_dim || x.empty()) return false;
    for (size_t h = 0; h < x.size(); h += head_dim) {
        auto a = x.subspan(h,head_dim);
        float sum = 0;
        for (float y : a) sum = std::fma(y,y,sum);
        const float rms = 1/std::sqrt(sum/head_dim+1e-6f);
        for (unsigned i = 0; i < head_dim; ++i) a[i] *= rms*(norm.empty() ? 1.f : 1.f+norm[i]);
        if (!apply_mrope(a,positions)) return false;
    }
    return true;
}
template<class P>
static bool append(P& page, RawKeys& ring, uint64_t pos, std::span<const float> k,
                   std::span<const float> v, std::span<const float> index, bool rot) {
    if (pos >= context || index.size() != index_dim || !finite(index) ||
        k.size() != kv_heads*head_dim || v.size() != k.size() || !finite(k) || !finite(v))
        return false;
    const unsigned row = pos%page_tokens, phase = pos%pool_ratio;
    for (unsigned h = 0; h < kv_heads; ++h) {
        auto key = k.data()+h*head_dim, val = v.data()+h*head_dim;
        if constexpr (std::is_same_v<P,QsaPage>) {
            auto& vp = page.v[h];
            if (!page.k[h].store(row,key) || !(rot ? vp.store(row,val) :
                quant::rht_kv::quantize<head_dim>(val,vp.data[row],vp.scale[row]))) return false;
        } else {
            for (unsigned j = 0; j < head_dim; ++j) {
                page.k[h].data[row][j] = quant::to_bf16(key[j]);
                page.v[h].data[row][j] = quant::to_bf16(val[j]);
            }
        }
    }
    std::copy(index.begin(),index.end(),ring.key[phase]);
    if (phase+1 == pool_ratio) {
        for (unsigned j = 0; j < index_dim; ++j) {
            float sum = 0;
            for (const auto& raw : ring.key) sum += raw[j]/pool_ratio;
            page.pooled[row/pool_ratio][j] = sum;
        }
    }
    return true;
}
bool append_qsa(QsaPage& p, RawKeys& raw, uint64_t pos, std::span<const float> k,
                std::span<const float> v, std::span<const float> index, RhtKvPolicy policy) {
    return valid_policy(policy) && policy.kv_format != KvFormat::Bf16 &&
           append(p,raw,pos,k,v,index,rotate_v(policy));
}
bool append_qsa(Bf16Page& p, RawKeys& raw, uint64_t pos, std::span<const float> k,
                std::span<const float> v, std::span<const float> index) {
    return append(p,raw,pos,k,v,index,false);
}
bool copy_prefix(const QsaPage& src, uint32_t valid, QsaPage& dst) {
    if (&src == &dst || !valid || valid > page_tokens) return false;
    dst = {};
    auto copy = [valid](const QsaPlane& x,QsaPlane& y) {
        std::memcpy(y.data,x.data,valid*head_dim);
        std::copy_n(x.scale,valid,y.scale);
    };
    for (unsigned h = 0; h < kv_heads; ++h) {
        copy(src.k[h],dst.k[h]);
        copy(src.v[h],dst.v[h]);
    }
    std::memcpy(dst.pooled,src.pooled,(valid/pool_ratio)*sizeof(src.pooled[0]));
    return true;
}
template<class P> static bool select(std::span<const P* const> pages, uint32_t length,
                   std::span<const float> q, std::span<Selection> scratch, uint32_t& selected) {
    if (!valid_pages(pages,length) || q.size() != 4*index_dim || !finite(q) ||
        scratch.empty() || scratch.size() > strict_index_top_k) return false;
    auto better = [](Selection a, Selection b) {
        return a.score > b.score || (a.score == b.score && a.group < b.group);
    };
    selected = 0;
    for (uint32_t group = 0; group < length/pool_ratio; ++group) {
        const auto* key = pages[group/16]->pooled[group%16];
        float score = 0;
        for (unsigned h = 0; h < 4; ++h) {
            float dot = 0;
            for (unsigned j = 0; j < index_dim; ++j) dot += q[h*index_dim+j]*key[j];
            if (!std::isfinite(dot)) return false;
            score += std::max(0.f,dot);
        }
        Selection item{score/std::sqrt(float(index_dim)),group};
        if (selected == scratch.size()) {
            if (!better(item,scratch.front())) continue;
            std::pop_heap(scratch.begin(),scratch.begin()+selected,better);
            --selected;
        }
        scratch[selected++] = item;
        std::push_heap(scratch.begin(),scratch.begin()+selected,better);
    }
    std::sort_heap(scratch.begin(),scratch.begin()+selected,better);
    return true;
}

bool select_groups(std::span<const QsaPage* const> p,uint32_t n,std::span<const float> q,
                   std::span<Selection> tmp,uint32_t& count) { return select(p,n,q,tmp,count); }
bool select_groups(std::span<const Bf16Page* const> p,uint32_t n,std::span<const float> q,
                   std::span<Selection> tmp,uint32_t& count) { return select(p,n,q,tmp,count); }

template<class P> static bool decode(std::span<const P* const> pages, uint32_t length,
                std::span<const Selection> groups, std::span<const float> q,
                std::span<float> out, float* lse_out, bool rot, std::span<const float> gate) {
    if (!gate.empty() && gate.size() != out.size()) return false;
    if (out.size() != q_heads*head_dim || length > context || groups.size() > strict_index_top_k)
        return false;
    const auto keys = qsa_key_count(length,groups.size(),lse_out != nullptr);
    if (!keys) {
        if (!lse_out) return false;
        std::fill(out.begin(),out.end(),0.f);
        std::fill_n(lse_out,q_heads,-INFINITY);
        return true;
    }
    if (!valid_pages(pages,length) || q.size() != out.size() || !finite(q) ||
        (length >= pool_ratio && groups.empty())) return false;
    std::array<uint64_t,context/(pool_ratio*64)> seen{};
    for (auto [score,g] : groups) {
        if (g >= length/pool_ratio || !std::isfinite(score)) return false;
        auto bit = 1ULL<<(g%64);
        if (seen[g/64] & bit) return false;
        seen[g/64] |= bit;
    }
    for (unsigned h = 0; h < q_heads; ++h) {
        const auto base = h/(q_heads/kv_heads);
        float query[head_dim];
        std::copy_n(q.data()+h*head_dim,head_dim,query);
        if constexpr (std::is_same_v<P,QsaPage>) quant::rht_kv::rotate<head_dim>(query);
        auto y = out.subspan(h*head_dim,head_dim);
        std::fill(y.begin(),y.end(),0.f);
        float maximum = -INFINITY, sum = 0;
        for (unsigned i = 0; i < keys; ++i) {
            const auto g = i/pool_ratio < groups.size() ? groups[i/pool_ratio].group : length/pool_ratio;
            const auto token = g*pool_ratio + i%pool_ratio;
            const auto& page = *pages[token/page_tokens];
            auto row = token%page_tokens;
            float score = 0;
            for (unsigned j = 0; j < head_dim; ++j)
                score += query[j]*load(page.k[base],row,j);
            score *= 1.f/16;
            const float next = std::max(maximum,score);
            const float a = std::exp(maximum-next), b = std::exp(score-next);
            sum = sum*a+b;
            for (unsigned j = 0; j < head_dim; ++j) y[j] = y[j]*a+b*load(page.v[base],row,j);
            maximum = next;
        }
        for (float& v : y) v /= sum;
        if (rot) quant::rht_kv::inverse<head_dim>(y.data());
        if (!gate.empty()) for (unsigned j = 0; j < head_dim; ++j)
            y[j] *= sigmoid(gate[h*head_dim+j]);
        if (lse_out) lse_out[h] = maximum + std::log(sum);
    }
    return finite(out);
}
bool qsa_decode(std::span<const QsaPage* const> p, uint32_t n, std::span<const Selection> groups,
                std::span<const float> q, std::span<float> out, float* lse,
                RhtKvPolicy policy, std::span<const float> gate) {
    return valid_policy(policy) && policy.kv_format != KvFormat::Bf16 &&
           decode(p,n,groups,q,out,lse,rotate_v(policy),gate);
}
bool qsa_decode(std::span<const Bf16Page* const> p, uint32_t n, std::span<const Selection> groups,
                std::span<const float> q, std::span<float> out, float* lse,
                std::span<const float> gate) {
    return decode(p,n,groups,q,out,lse,false,gate);
}
bool apply_mrope(std::span<float> head, std::span<const int32_t,3> pos) {
    if (head.size() != head_dim) return false;
    const Mrope rotation(0,pos.data());
    for (unsigned j = 0; j < Mrope::pairs; ++j) rotation.rotate(head.data(),j);
    return finite(head);
}
} // namespace hdlab::qwen38
