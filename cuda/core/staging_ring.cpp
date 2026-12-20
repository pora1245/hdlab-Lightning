#include "staging_ring.hpp"

#include <cstring>

namespace hdlab {

bool validate_delta(const PageDelta& d, const ResidentMap& map, std::span<const PageLease> leases) {
    uint64_t end = 0;
    if (!same_owner(d.owner, map.owner) || d.committed_pos != map.committed_pos ||
        map.pages.size() != ceil_div(d.committed_pos, page_tokens) ||
        !checked_add(d.committed_pos, d.append_tokens, end) ||
        d.additions.size() != ceil_div(end, page_tokens) - map.pages.size() + d.private_pages)
        return false;
    auto valid = [&](PageRef p, bool reserved) {
        return p.id < leases.size() && leases[p.id].live &&
               leases[p.id].generation == p.generation && leases[p.id].reserved == reserved &&
               !(reserved && leases[p.id].immutable);
    };
    // Only the current tail and explicit replacements touch the resident map.
    if (!map.pages.empty() && !valid(map.pages.back(), false)) return false;
    bool needs_copy = d.append_tokens && d.committed_pos % page_tokens &&
                      leases[map.pages.back().id].immutable;
    for (size_t i = 0; i < d.additions.size(); ++i) {
        const auto p = d.additions[i];
        if (!valid(p, true)) return false;
        for (size_t j = 0; j < i; ++j)
            if (d.additions[j].id == p.id) return false;
    }
    for (size_t i = 0; i < d.copies.size(); ++i) {
        const auto& c = d.copies[i];
        if (c.slot_index != d.slot_index || c.page_index >= map.pages.size() ||
            c.src != map.pages[c.page_index] || !valid(c.src, false) || !valid(c.dst, true))
            return false;
        const auto remaining = d.committed_pos - uint64_t(c.page_index) * page_tokens;
        if (c.valid_tokens != (remaining < page_tokens ? remaining : page_tokens)) return false;
        if (uint64_t(c.page_index) + 1 == map.pages.size()) needs_copy = false;
        for (const auto p : d.additions)
            if (p.id == c.dst.id) return false;
        for (size_t j = 0; j < i; ++j)
            if (d.copies[j].page_index == c.page_index || d.copies[j].dst.id == c.dst.id)
                return false;
    }
    return !needs_copy;
}

namespace {
template<class T>
bool reserve(StageHeader& h, StageRange& range, std::span<const T> values, size_t count) {
    uint64_t bytes = 0;
    range.count = count;
    if (count < values.size() || !checked_mul(sizeof(T), count, bytes) ||
        !align_up(h.used, alignof(T), range.offset) || !checked_add(range.offset, bytes, h.used))
        return false;
    return true;
}
template<class T>
void pack(std::byte* dst, StageRange r, std::span<const T> src) {
    if (!src.empty()) std::memcpy(dst + r.offset, src.data(), src.size_bytes());
}
bool validate(const StageInput& in, StageLimits limits, std::span<const ResidentMap> maps,
              std::span<const PageLease> leases) {
    const bool bind = in.kind == StageKind::Bind;
    if ((!bind && in.kind != StageKind::Decode && in.kind != StageKind::Prefill) ||
        in.slots.empty() || in.slots.size() > limits.slots ||
        in.bucket_rows > limits.rows || in.rows.size() > in.bucket_rows ||
        in.tokens.size() != in.rows.size() || in.pages.size() > in.rows.size() ||
        in.copies.size() > in.rows.size() || bind != in.rows.empty() ||
        (bind && (in.bucket_rows || !in.tails.empty())) ||
        (!bind && maps.size() != in.slots.size()) || in.tails.size() > UINT32_MAX)
        return false;
    size_t rows = 0, tails = 0, pages = 0, copies = 0;
    for (size_t i = 0; i < in.slots.size(); ++i) {
        const auto& s = in.slots[i];
        if (s.row_start != rows || s.tail_start != tails || s.page_start != pages ||
            s.copy_start != copies || !fits(rows, s.row_count, in.rows.size()) ||
            !fits(tails, s.tail_count, in.tails.size()) || s.tail_count > limits.max_tail ||
            !fits(pages, s.page_count, in.pages.size()) ||
            !fits(copies, s.copy_count, in.copies.size()) ||
            (in.kind == StageKind::Decode && s.row_count != 1) ||
            (!bind && !s.row_count) || (bind && s.committed_pos) ||
            s.valid_tail_tokens != (s.committed_pos ? 1 + (s.committed_pos - 1) % page_tokens : 0))
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto& other = in.slots[j].owner;
            if (s.owner.slot_id == other.slot_id || s.owner.state_slot_id == other.state_slot_id)
                return false;
        }
        if (bind) continue;
        PageDelta d{uint32_t(i), s.row_count, 0, s.committed_pos, s.owner,
                    in.pages.subspan(pages, s.page_count), in.copies.subspan(copies, s.copy_count)};
        if (!validate_delta(d, maps[i], leases)) return false;
        for (uint32_t k = 0; k < s.row_count; ++k) {
            const auto& r = in.rows[rows + k];
            const auto guard = make_write_guard(s.owner, r.slot_generation, r.cache_salt,
                                                r.write_mask, false);
            if (r.slot_index != i || r.position != s.committed_pos + k ||
                r.token_index != rows + k || r.sample > 1 ||
                write_access(k, s.row_count, &guard, &maps[i].owner, true) == WriteAccess::Invalid)
                return false;
        }
        rows += s.row_count;
        tails += s.tail_count;
        pages += s.page_count;
        copies += s.copy_count;
    }
    if (rows != in.rows.size() || tails != in.tails.size() || pages != in.pages.size() ||
        copies != in.copies.size()) return false;
    for (auto ids : {in.tokens, in.tails})
        for (int32_t id : ids)
            if (id < 0 || uint32_t(id) >= limits.vocab) return false;
    // An exclusive destination cannot be shared even across different slots.
    for (size_t i = 0; i < pages + copies; ++i) {
        const auto dst = [&](size_t j) {
            return j < pages ? in.pages[j].id : in.copies[j - pages].dst.id;
        };
        for (size_t j = 0; j < i; ++j)
            if (dst(i) == dst(j)) return false;
    }
    return true;
}
} // namespace

bool StagingRing::bind(const std::array<StageBuffer, 2>& buffers, StageLimits limits) {
    if (limits_.slots || !limits.slots || !limits.rows || !limits.vocab) return false;
    uintptr_t starts[4]{}, ends[4]{};
    for (size_t i = 0; i < 4; ++i) {
        const auto& b = buffers[i / 2];
        starts[i] = reinterpret_cast<uintptr_t>(i % 2 ? b.d_in : b.h_in);
        if (!starts[i] || starts[i] % alignof(StageHeader) || b.capacity < sizeof(StageHeader) ||
            !checked_add(starts[i], b.capacity, ends[i])) return false;
        for (size_t j = 0; j < i; ++j)
            if (starts[i] < ends[j] && starts[j] < ends[i]) return false;
    }
    for (size_t i = 0; i < 2; ++i) banks_[i].buffer = buffers[i];
    limits_ = limits;
    return true;
}
bool StagingRing::stage(const StageInput& in, std::span<const ResidentMap> maps,
                        std::span<const PageLease> leases, StageTicket& ticket) {
    const unsigned index = in.step_epoch & 1;
    Bank& bank = banks_[index];
    if (in.step_epoch <= last_epoch_ || bank.epoch || !limits_.slots) return false;
    StageHeader h{};
    h.step_epoch = in.step_epoch;
    h.used = sizeof(h);
    h.kind = in.kind;
    h.bucket_rows = in.bucket_rows;
    if (!reserve(h, h.slots, in.slots, in.slots.size()) ||
        !reserve(h, h.rows, in.rows, in.bucket_rows) ||
        !reserve(h, h.pages, in.pages, in.pages.size()) ||
        !reserve(h, h.copies, in.copies, in.copies.size()) ||
        !reserve(h, h.tokens, in.tokens, in.tokens.size()) ||
        !reserve(h, h.tails, in.tails, in.tails.size()) || h.used > bank.buffer.capacity ||
        !validate(in, limits_, maps, leases)) return false;
    h.active_rows = uint32_t(in.rows.size());
    auto* dst = bank.buffer.h_in;
    std::memset(dst, 0, h.used);
    std::memcpy(dst, &h, sizeof(h));
    pack(dst, h.slots, in.slots);
    pack(dst, h.rows, in.rows);
    pack(dst, h.pages, in.pages);
    pack(dst, h.copies, in.copies);
    pack(dst, h.tokens, in.tokens);
    pack(dst, h.tails, in.tails);
    last_epoch_ = bank.epoch = h.step_epoch;
    bank.used = h.used;
    ticket = {h.step_epoch, h.used, index};
    return true;
}
StagingRing::Bank* StagingRing::find(const StageTicket& ticket) {
    if (ticket.bank >= 2 || !ticket.step_epoch) return nullptr;
    Bank& bank = banks_[ticket.bank];
    return bank.epoch == ticket.step_epoch && bank.used == ticket.used ? &bank : nullptr;
}
bool StagingRing::upload(const StageTicket& ticket, Upload copy, void* stream) {
    Bank* bank = find(ticket);
    if (!bank || bank->submitted || !copy) return false;
    bank->submitted = true;
    return copy(bank->buffer.d_in, bank->buffer.h_in, bank->used, stream);
}
bool StagingRing::retire(const StageTicket& ticket) {
    Bank* bank = find(ticket);
    if (!bank) return false;
    bank->epoch = 0;
    bank->submitted = false;
    return true;
}
#ifdef __CUDACC__
bool upload_h2d(void* dst, const void* src, uint64_t bytes, void* stream) {
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice,
                           static_cast<cudaStream_t>(stream)) == cudaSuccess;
}
#endif

} // namespace hdlab
