#pragma once

#include "quant/common/epilogues.hpp"
#include "quant/common/views.hpp"
#include "quant/fitq10/fitq10_loader.hpp"

namespace hdlab::capabilities {
// Both plugins borrow the verified Tier 3 mapping. No tensor data is copied
// or expanded. The owner must keep the Container alive through shutdown.
inline bool valid_weight(const WeightView& w) {
    if (!quant::valid_rank(w) || w.rank || w.rank_count != 1 || w.shard != Shard::Local)
        return false;
    if (w.format == QuantFormatId::Exact || w.format == QuantFormatId::Bf16) {
        const auto type = w.data.dtype;
        if (type != Dtype::Bf16 && (w.format == QuantFormatId::Bf16 ||
            (type != Dtype::F32 && type != Dtype::F16 && type != Dtype::I8 &&
             type != Dtype::U8 && type != Dtype::U32))) return false;
        return w.input_rotation == 1 && w.output_rotation == 1 &&
               !w.input_signs.data && !w.output_signs.data &&
               quant::valid_storage(w.data,w.rows,uint64_t(w.columns)*quant::item_bytes(type));
    }
#if HDLAB_ENABLE_QUANT_FITQ10
    return w.input_rotation <= 4096 && w.output_rotation <= 128 && fitq10::valid_view(w);
#else
    return false;
#endif
}
inline const WeightView* weight(const fitq10::Container& source, std::string_view name) {
    const auto it = source.tensors.find(name);
    if (it == source.tensors.end() || !it->second.weight ||
        !valid_weight(*it->second.weight)) return nullptr;
    return &*it->second.weight;
}
inline bool charge_weight(const WeightView& w, uint64_t& bytes) {
    for (const auto& part : {w.data,w.scales,w.input_signs,w.output_signs})
        if (!checked_add(bytes,part.bytes,bytes)) return false;
    return true;
}
} // namespace hdlab::capabilities
