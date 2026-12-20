#include "quant/gguf/gguf_loader.hpp"

#if defined(HDLAB_ENABLE_QUANT_GGUF) && HDLAB_ENABLE_QUANT_GGUF
#include <set>
#include <stdexcept>

namespace hdlab::gguf {
namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid or unsupported GGUF v3");
}

struct Reader {
    std::span<const uint8_t> bytes;
    const uint8_t* take(uint64_t n) {
        check(n <= bytes.size());
        const auto* p = bytes.data();
        bytes = bytes.subspan(n);
        return p;
    }
    uint32_t u32() { return quant::load32(take(4)); }
    uint64_t u64() {
        const uint64_t lo = u32();
        return lo | (uint64_t(u32()) << 32);
    }
    std::string_view text() {
        const auto n = u64();
        return {reinterpret_cast<const char*>(take(n)), n};
    }
    void skip(uint32_t type, unsigned depth = 0) {
        constexpr uint8_t sizes[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        check(type < sizeof(sizes) && depth <= 16);
        if (type == 8) text();
        else if (type == 9) {
            const auto item = u32();
            const auto n = u64();
            check(item < sizeof(sizes) && n <= bytes.size());
            if (sizes[item]) {
                uint64_t length;
                check(checked_mul(n, sizes[item], length));
                take(length);
            } else {
                for (uint64_t i = 0; i < n; ++i) skip(item, depth + 1);
            }
        } else take(sizes[type]);
    }
};
} // namespace

Header read_v3(std::span<const uint8_t> file) {
    Reader r{file};
    check(r.u32() == 0x46554747 && r.u32() == 3);
    const auto count = r.u64(), metadata = r.u64();
    Header h;
    std::set<std::string_view> keys;
    for (uint64_t i = 0; i < metadata; ++i) {
        const auto key = r.text();
        check(!key.empty() && keys.insert(key).second);
        const auto type = r.u32();
        if (key == "general.alignment") {
            check(type == 4);
            h.alignment = r.u32();
            check(power_of_two(h.alignment));
        } else r.skip(type);
    }
    std::map<uint64_t, Tensor*> by_offset;
    for (uint64_t i = 0; i < count; ++i) {
        const auto name = r.text();
        const auto dims = r.u32();
        check(!name.empty() && name.size() <= 64 && dims && dims <= 4);
        auto [it, unique] = h.tensors.try_emplace(std::string(name));
        check(unique);
        auto& t = it->second;
        for (uint32_t j = 0; j < dims; ++j) {
            t.dimensions.push_back(r.u64());
            check(t.dimensions.back() != 0);
        }
        t.type = Type(r.u32());
        t.offset = r.u64();
        check(t.offset % h.alignment == 0 && by_offset.emplace(t.offset, &t).second);
    }
    check(align_up(file.size() - r.bytes.size(), h.alignment, h.data_offset) && h.data_offset <= file.size());
    auto payload = file.subspan(h.data_offset);
    uint64_t end = 0;
    for (auto [offset, t] : by_offset) {
        const auto block = elements(t->type);
        uint64_t size = block_bytes(t->type);
        check(size && t->dimensions[0] % block == 0);
        for (size_t i = 0; i < t->dimensions.size(); ++i)
            check(checked_mul(size, t->dimensions[i] / (i ? 1 : block), size));
        check(offset >= end && fits(offset, size, payload.size()));
        t->data = payload.subspan(offset, size);
        end = offset + size;
    }
    return h;
}
} // namespace hdlab::gguf
#endif
