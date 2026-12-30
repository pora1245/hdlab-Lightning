#pragma once
#include "abi_shim.hpp"
#include "platform_handle.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace hdlab::abi {
// Deterministic host fixture. One group per submission thread. Deliberately
// small extents make transfer, cancellation and output tests asset-free.
class MockDriver : public IBackendDriver {
    static constexpr uint32_t vocab = 256, limit = 4096;
    struct Lease {
        uint64_t generation{}, owner{}, salt{}, epoch{}, position{}, state{};
        bool live{};
        uint64_t last_page{}, seed_cursor{};
        std::array<uint32_t,vocab> counts{};
    };
    struct Page {
        uint64_t generation{}, tentative{};
        uint32_t refs{}; bool writable{};
        std::array<int32_t,64> tokens{};
    };
    struct Mapping {
        std::byte* data{};
        uint64_t length{};
        bool open(int fd, uint64_t n) {
            if (!n) return true;
            auto* base = handles::map_shared(fd, n);
            if (!base) return false;
            data = static_cast<std::byte*>(base); length = n;
            return true;
        }
        void clear() { if (data) handles::unmap(data,length); data = nullptr; length = 0; }
        ~Mapping() { clear(); }
    };
    struct Fd {
        int fd = -1;
        bool take(int source, uint64_t bytes) {
            if (source == -1 && !bytes) return true;
            if (!bytes || !handles::valid(source)) return false;
            fd = handles::duplicate(source, bytes);
            return handles::valid(fd);
        }
        void clear() { if (handles::valid(fd)) handles::close_file(fd); fd = -1; }
        ~Fd() { clear(); }
    } manifest, bundle;
    uint64_t last_generation{}, group_id{}, layout{}, seq{}, submitted{}, next_op{}, extent{};
    uint64_t last_ram_bundle{};
    uint32_t ranks{};
    bool initialized{}, sealed{}, canceled{}, pending{};
    ArenaConfigC config{};
    std::vector<Lease> slots;
    std::vector<Page> pool;
    std::vector<std::array<std::byte,256>> mock_p_buf;
    std::vector<std::vector<uint64_t>> maps;
    Mapping mapping;
    uint64_t prepare_id{}, restore_id{};
    bool available(const PageRefC& ref) {
        if (ref.id >= pool.size() || !ref.generation) return false;
        auto& page = pool[ref.id];
        if (page.tentative == prepare_id || (restore_id && page.tentative == restore_id) || page.generation >= ref.generation) return false;
        if (page.refs)
            return false;
        page.tentative = prepare_id;
        return true;
    }
    void assign(const PageRefC& ref, uint32_t slot, uint32_t index) {
        auto& page = pool[ref.id];
        page.generation = ref.generation; page.refs = 1; page.writable = true;
        maps[slot][index] = ref.id;
        slots[slot].last_page = ref.id;
        page.tokens.fill(0);
    }
    // Mock bundle directory and payload use only little-endian values. Validate
    // all rank images before touching any destination. Poll simulates one delay.
    bool copy_vram() {
        const auto& o = transfer;
        const bool save = o.direction == 2;
        const auto full = o.anchor_pos/64, tail = uint64_t(o.anchor_pos%64 != 0);
        const auto state_start = (save ? 0 : full) + 2*tail;
        const bool vram_ram = o.page_count == state_start;
        auto& map = maps[o.slot_id];
        auto& slot = slots[o.slot_id];
        const auto* state = vram_ram ? nullptr : (o.pages + o.page_count - 2);
        uint64_t digest = 0xcbf29ce484222325ULL;
        auto mix = [&](uint64_t id) {
            for (unsigned j=0; j<8; ++j) digest = (digest ^ ((id >> (8*j)) & 255))*0x100000001b3ULL;
        };
        for (unsigned i=0; i<full; ++i) mix(save ? map[i] : o.pages[i].id);
        if (tail) mix(save ? o.pages[1].id : o.pages[full+1].id);
        std::array<uint64_t,32> header{0x5652414d,vram_ram ? 2ULL : 1ULL,last_generation,layout,o.bundle_id,
            o.bundle_generation,o.cache_salt,o.namespace_epoch,o.anchor_pos,o.shm_bytes,digest,
            vram_ram ? 0ULL : state[1].id};
        static_assert(sizeof(header)==256);
        for (unsigned i=0; i<header.size()-1; ++i) mix(header[i]);
        header.back() = digest;
        auto* hdr_dst = vram_ram ? (mapping.data + o.shm_offset) : mock_p_buf[state[0].id].data();
        auto* body_dst = vram_ram ? (mapping.data + o.shm_offset + 256) : mock_p_buf[state[1].id].data();
        if (save) {
            for (unsigned i=0; i<full; ++i) pool[map[i]].writable = false;
            for (unsigned i=tail; i<o.page_count; ++i) {
                auto& page = pool[o.pages[i].id];
                page.generation = o.pages[i].generation;
                page.writable = false;
            }
            if (tail) {
                auto& dst = pool[o.pages[1].id].tokens;
                dst.fill(0);
                std::copy_n(pool[o.pages[0].id].tokens.begin(),o.anchor_pos%64,dst.begin());
            }
            std::memcpy(hdr_dst,header.data(),256);
            // The fixture reconstructs sampler counts from KV token IDs.
            std::memcpy(body_dst,header.data(),128);
        } else {
            if (std::memcmp(hdr_dst,header.data(),256) ||
                std::memcmp(body_dst,header.data(),128)) return false;
            for (unsigned i=0; i<full; ++i) {
                auto& page = pool[map[i] = o.pages[i].id];
                ++page.refs; page.writable = false;
            }
            if (tail) {
                assign(o.pages[full],o.slot_id,full);
                pool[map[full]].tokens = pool[o.pages[full+1].id].tokens;
            }
            slot.position = o.anchor_pos;
            slot.counts.fill(0);
            for (unsigned i=0; i<slot.position; ++i) ++slot.counts[pool[map[i/64]].tokens[i%64]];
        }
        return true;
    }
    bool copy_bundle() {
        const auto& o = transfer;
        auto& slot = slots[o.slot_id];
        auto* start = mapping.data + o.shm_offset;
        const auto stride = o.shm_bytes/ranks;
        for (unsigned r = 0; r < ranks; ++r) {
            auto* base = start + r*stride;
            std::array<uint64_t,16> meta{layout,o.bundle_id,o.bundle_generation,o.cache_salt,
                o.namespace_epoch,o.anchor_pos,r,ranks,last_generation};
            uint64_t checksum = 0xcbf29ce484222325ULL;
            for (unsigned i = 0; i < o.page_count; ++i) {
                const auto& page = pool[o.pages[i].id];
                auto* dst = base + 128 + 256*i;
                if (!o.direction) std::memcpy(dst,page.tokens.data(),256);
                for (unsigned j = 0; j < 256; j+=8) {
                    uint64_t v;
                    std::memcpy(&v,dst+j,8);
                    if (o.direction && (v & 0xffffff00ffffff00ULL)) return false;
                    checksum = (checksum ^ v)*0x100000001b3ULL;
                }
            }
            meta.back() = checksum;
            if (o.direction) {
                if (std::memcmp(base,meta.data(),128)) return false;
            } else std::memcpy(base,meta.data(),128);
        }
        if (o.direction) {
            slot.counts.fill(0);
            for (unsigned i = 0; i < o.page_count; ++i) {
                assign(o.pages[i],o.slot_id,i);
                auto& page = pool[o.pages[i].id];
                std::memcpy(page.tokens.data(),start+128+256*i,256);
                for (unsigned j = 0; j < 64 && i*64+j < o.anchor_pos; ++j) {
                    ++slot.counts[page.tokens[j]];
                }
            }
            slot.position = o.anchor_pos;
        } else {
            last_ram_bundle = o.bundle_id;
        }
        return true;
    }
    std::vector<std::byte> staging;
    std::vector<PageRefC> transfer_pages;
    OffloadC transfer{};
    TransferIdC op{};
    bool owns(const GroupC& g) const {
        return ranks && g.id == group_id && g.generation == last_generation;
    }
    template<class T> static bool array(const T* ptr, uint32_t count, size_t max = limit) {
        auto base = reinterpret_cast<uintptr_t>(ptr);
        return count ? base && count <= max && base % alignof(T) == 0 &&
            count <= (UINTPTR_MAX - base) / sizeof(T) : !ptr;
    }
    template<class T> static bool records(const T* ptr, uint32_t n, size_t max = limit) {
        if (!array(ptr, n, max)) return false;
        for (uint32_t i = 0; i < n; ++i) if (!header(ptr + i)) return false;
        return true;
    }
    static bool fits(uint32_t start, uint32_t n, uint32_t bound) {
        return start <= bound && n <= bound - start;
    }
    RankCapsC caps(uint32_t rank) const {
        auto c = record<RankCapsC>();
        c.rank = rank;
        c.page_tokens = 64;
        c.W = 4096;
        c.F = 4096 + config.pages * (sizeof(Page) - 256) +
              (config.n_active + config.n_pm + config.n_transit)*vocab*4;
        c.C = ranks > 1 ? 4096 : 0;
        c.S_slot = 128;
        c.S = c.S_slot * (config.n_active + config.n_pm + config.n_transit +
                          std::min(config.n_active, config.n_verify_cap));
        c.kv_bytes_per_token = 4;
        c.page_bytes = 256;
        c.page_count = config.pages;
        c.P = c.page_count * c.page_bytes + config.draft_kv_bytes;
        c.T = config.chunk_tokens * 64;
        c.G = config.guard_bytes;
        c.arena_align = c.page_align = c.state_align = c.io_align = 64;
        c.input_bytes = c.output_bytes = 4 << 20;
        c.init_peak_bytes = c.serve_peak_bytes = c.W + c.F + c.C + c.S + c.P + c.T;
        c.usable_bytes = 1ULL << 30;
        return c;
    }
public:
    size_t staged_bytes{};
    StatusC probe(const OpenC& o, GroupC& g, ProbeC& p) override {
        if (ranks || o.generation <= last_generation) return status(5);
        if (o.device_count < 1 || o.device_count > 4 ||
            !array(o.device_ids, o.device_count, 4) || p.device_capacity < o.device_count ||
            !records(p.devices, p.device_capacity, 4)) return status(1);
        for (unsigned i = 0; i < o.device_count; ++i)
            if (o.device_ids[i] < 0 || std::find(o.device_ids, o.device_ids+i, o.device_ids[i]) != o.device_ids+i)
                return status(1);
        if (o.required_features & ~(64 | HDLAB_FEATURE_VRAM_PREFIX_CACHE | HDLAB_FEATURE_VRAM_STATE_RAM)) return status(2);
        if (!manifest.take(o.manifest_fd, o.manifest_bytes) || !bundle.take(o.bundle_fd, o.bundle_bytes)) {
            manifest.clear(); bundle.clear(); return status(7);
        }
        if (!mapping.open(bundle.fd, o.bundle_bytes)) {
            manifest.clear(); bundle.clear(); return status(7);
        }
        extent = o.bundle_bytes;
        g.generation = last_generation = o.generation;
        g.id = ++group_id;
        p.feature_bits = 64 | HDLAB_FEATURE_VRAM_PREFIX_CACHE | HDLAB_FEATURE_VRAM_STATE_RAM;
        ranks = p.device_count = o.device_count;
        for (unsigned i = 0; i < ranks; ++i) {
            auto& d = p.devices[i];
            d = record<DeviceC>(); d.rank = i; d.device_id = o.device_ids[i];
            d.available_bytes = d.total_bytes = 1ULL << 30;
            d.peer_mask = d.atomic_mask = ((1u << ranks) - 1) ^ (1u << i);
        }
        last_ram_bundle = submitted = seq = 0;
        return status();
    }
    StatusC query(const GroupC& g, const ArenaConfigC& a, ModelCapsC& c) override {
        if (!owns(g) || initialized) return status(5);
        if (!a.n_active || !a.n_transit || uint64_t(a.n_active) + a.n_pm + a.n_transit > limit ||
            !a.bucket_rows || a.bucket_rows > limit || !a.chunk_tokens || a.chunk_tokens > limit ||
            a.pages > (1u << 24) || a.logprobs_k > vocab || a.guard_bytes > (1u << 30) ||
            a.table_mode > 3 || c.rank_capacity < ranks || !records(c.ranks, c.rank_capacity, 4))
            return status(1);
        if (a.draft_mask || a.draft_kv_bytes || a.n_verify_cap || a.vision || a.max_vision_pixels ||
            a.max_image_tiles || a.graph_count || a.graph_rows[0] || a.graph_rows[1]) return status(2);
        config = a;
        c.layout_id = ++layout; c.generation = g.generation; c.vocab = vocab;
        c.context_tokens = 1 << 20; c.rank_count = ranks; c.feature_bits = 64 | HDLAB_FEATURE_VRAM_PREFIX_CACHE | HDLAB_FEATURE_VRAM_STATE_RAM;
        for (unsigned i = 0; i < ranks; ++i) {
            c.ranks[i] = caps(i);
            c.bundle_align[i] = 64; c.bundle_state_bytes[i] = 128; c.bundle_page_bytes[i] = 256;
        }
        return status();
    }
    StatusC init(const GroupC& g, const ArenaConfigC& a, uint64_t id, ArenaLayoutC& l) override {
        if (!owns(g) || initialized || !id || id != layout || std::memcmp(&a, &config, sizeof(a)))
            return status(5);
        if (caps(0).init_peak_bytes + a.guard_bytes > caps(0).usable_bytes) return status(3);
        if (l.rank_capacity < ranks || !records(l.ranks, l.rank_capacity, 4)) return status(1);
        slots.assign(a.n_active + a.n_pm + a.n_transit, Lease{});
        pool.assign(a.pages,Page{});
        staging.resize(caps(0).input_bytes);
        transfer_pages.resize(std::min<uint64_t>(a.pages, (1 << 20) / 64 + 256));
        initialized = true;
        return stats(g, l);
    }
    StatusC seal(const GroupC& g) override {
        if (!owns(g) || !initialized || sealed) return status(5);
        mock_p_buf.resize(pool.size());
        maps.assign(slots.size(), std::vector<uint64_t>(transfer_pages.size()));
        sealed = true; return status();
    }
    StatusC stats(const GroupC& g, ArenaLayoutC& l) override {
        if (!owns(g) || !initialized) return status(5);
        if (l.rank_capacity < ranks || !records(l.ranks, l.rank_capacity, 4)) return status(1);
        l.layout_id = layout; l.rank_count = ranks; l.sealed = sealed;
        l.generation = g.generation; l.collective_seq = seq;
        for (unsigned i = 0; i < ranks; ++i) l.ranks[i] = caps(i);
        return status();
    }
    StatusC step(const GroupC& g, const StepPlanC& p, StepResultC& out) override;
    StatusC enqueue(const GroupC& g, const OffloadC& o, TransferIdC& id) override {
        if (!owns(g) || !sealed || o.layout_id != layout) return status(5);
        if (op.op_id) return status(4);
        const bool vram = o.direction >= 2, restore = o.direction & 1;
        if (o.direction > 3 || o.slot_id >= slots.size() || o.state_slot_id != o.slot_id ||
            !o.bundle_generation || !o.bundle_id || o.anchor_pos > (1 << 20) ||
            !records(o.pages, o.page_count, transfer_pages.size())) return status(1);
        const auto full = o.anchor_pos/64, tail = uint64_t(o.anchor_pos%64 != 0), k = full+tail;
        const auto state_start = (restore ? full : 0) + 2*tail;
        const bool vram_ram = vram && o.page_count == state_start;
        if (vram) {
            if (ranks != 1 || !full || o.shm_bytes != 384)
                return status(1);
            if (vram_ram) {
                if (!mapping.data || o.shm_offset % 64 ||
                    o.shm_offset > extent || o.shm_bytes > extent - o.shm_offset)
                    return status(1);
            } else if (o.shm_offset != (restore ? k : tail) || o.page_count != state_start + 2) {
                return status(1);
            }
        } else if (!mapping.data || o.page_count != k || o.shm_offset % 64 ||
            o.shm_bytes != ranks * (128ULL + 256ULL * k) ||
            o.shm_offset > extent || o.shm_bytes > extent - o.shm_offset) return status(1);
        auto& l = slots[o.slot_id];
        if (!l.live || l.salt != o.cache_salt || l.epoch != o.namespace_epoch ||
            l.generation != o.slot_generation || l.state != o.state_generation ||
            l.position != (restore ? 0 : o.anchor_pos)) return status(5);
        // Host-only serving tests can model a catalog smaller than the SHM store.
        if (o.direction == 1) {
            if (const auto* mode = std::getenv("HDLAB_MOCK_RAM_RESTORE")) {
                if (!std::strcmp(mode, "single") && o.bundle_id != last_ram_bundle)
                    return status(5, "evicted RAM KV bundle");
                if (!std::strcmp(mode, "fatal")) return status(10, "fatal RAM restore");
            }
        }
        ++prepare_id;
        for (unsigned i = 0; i < o.page_count; ++i) {
            const auto& ref = o.pages[i];
            if (ref.id >= pool.size() || !ref.generation) return status(5);
            auto& page = pool[ref.id];
            bool fresh = restore ? (!vram || (tail && i == full)) : (vram && i >= tail);
            if (fresh) {
                if (!available(ref)) return status(5);
                continue;
            }
            if (page.tentative == prepare_id || page.generation != ref.generation) return status(5);
            page.tentative = prepare_id;
            if (!restore) {
                if (maps[o.slot_id][vram ? full : i] != ref.id || !page.refs) return status(5);
            } else if (page.refs && (page.writable || i >= k+tail)) return status(5);
        }
        if (o.page_count) std::copy_n(o.pages, o.page_count, transfer_pages.begin());
        transfer = o; transfer.pages = o.page_count ? transfer_pages.data() : nullptr;
        id = op = {HDLAB_ABI_VERSION, sizeof(id), g.generation, ++next_op,
                   o.slot_generation, o.namespace_epoch};
        restore_id = (restore || vram) ? prepare_id : 0;
        canceled = false; pending = true; return status();
    }
    bool current(const GroupC& g, const TransferIdC& id) const {
        return owns(g) && op.op_id && !std::memcmp(&op, &id, sizeof(id));
    }
    StatusC poll(const GroupC& g, const TransferIdC& id, CompletionC& c) override {
        if (!current(g,id)) return status(5);
        c = record<CompletionC>(); c.id = op; c.result = status();
        c.bundle_id = transfer.bundle_id; c.bundle_generation = transfer.bundle_generation;
        if (pending) { pending = false; return status(); }
        c.state = canceled ? 2 : 1;
        c.completed_rank_mask = (1u << ranks) - 1;
        if (canceled) c.result = status(6);
        else if (!(transfer.direction >= 2 ? copy_vram() : copy_bundle())) { c.state = 3; c.result = status(7, "invalid bundle image"); }
        else c.bytes_done = transfer.shm_bytes;
        op = {}; restore_id = 0; return status();
    }
    StatusC cancel(const GroupC& g, const TransferIdC& id) override {
        if (!current(g,id)) return status(5);
        canceled = true; return status();
    }
    StatusC shutdown(const GroupC& g) override {
        if (!owns(g)) return status(5);
        ranks = 0; initialized = sealed = false; op = {}; restore_id = 0;
        manifest.clear(); bundle.clear();
        mapping.clear(); mock_p_buf.clear(); maps.clear(); pool.clear(); slots.clear(); transfer_pages.clear(); staging.clear();
        return status();
    }
};
inline MockDriver& mock_driver() {
    static thread_local MockDriver driver;
    return driver;
}

inline StatusC MockDriver::step(const GroupC& g, const StepPlanC& p, StepResultC& out) {
    if (!owns(g) || !sealed || p.generation != g.generation || p.layout_id != layout ||
        p.group_epoch != 1 || p.step_epoch <= submitted || p.collective_seq != seq)
        return status(5, "stale submission");
    submitted = p.step_epoch;
    if (p.step_kind > 2 || p.draft_strategy || p.tap_enabled || p.tap || p.num_vision_spans ||
        p.vision_spans || p.verify_words_len || p.verify_words || !records(p.copies,p.num_copies))
        return status(2);
    if (!p.num_slots || p.active_rows != p.num_rows || p.num_rows > p.bucket_rows ||
        p.bucket_rows > config.bucket_rows || (!p.step_kind != !p.num_rows) ||
        !records(p.slots, p.num_slots, slots.size()) || !records(p.rows, p.num_rows) ||
        !array(p.input_token_ids, p.input_tokens_len) || !array(p.history, p.history_len, config.chunk_tokens) ||
        !records(p.flat_page_ids, p.flat_page_ids_len, p.num_rows) ||
        !records(p.grammar_masks, p.num_grammar_masks, p.num_rows) ||
        !array(p.tail_ids, p.tail_ids_len, 2*p.num_slots) || !array(p.stop_ids, p.stop_ids_len) ||
        (p.step_kind && p.history_len)) return status(1);
    if (out.capacity < p.num_slots || !records(out.results, out.capacity) ||
        !records(out.tokens, out.token_capacity) || !records(out.topk, out.topk_capacity, limit*vocab))
        return status(3);
    for (unsigned i = 0; i < out.capacity; ++i) if (out.results[i].reserved) return status(1);
    ++prepare_id;
    for (unsigned i = 0; i < p.flat_page_ids_len; ++i)
        if (!available(p.flat_page_ids[i])) return status(5);

    for (unsigned i=0; i<p.num_copies; ++i) {
        const auto& c = p.copies[i];
        if (c.slot_index >= p.num_slots || c.valid_tokens > 64 || !header(&c.src) || !header(&c.dst)) return status(1);
        const auto& d = p.slots[c.slot_index];
        if (d.slot_id >= slots.size() || d.op || c.slot_generation != d.slot_generation ||
            c.cache_salt != d.cache_salt || c.page_index >= (slots[d.slot_id].position+63)/64 ||
            c.src.id != maps[d.slot_id][c.page_index] || pool[c.src.id].generation != c.src.generation ||
            !pool[c.src.id].refs || !available(c.dst)) return status(5);
        for (unsigned j=0;j<i;++j) if (p.copies[j].slot_index==c.slot_index &&
            p.copies[j].page_index==c.page_index) return status(1);
    }
    // Check all writable ranges, including overlap with each other, before any output.
    struct Range {
        uintptr_t lo, hi;
        bool hits(Range b) const { return lo < b.hi && b.lo < hi; }
    };
    auto range = [](auto* ptr, size_t n) {
        auto lo = reinterpret_cast<uintptr_t>(ptr);
        return Range{lo, lo + n * sizeof(*ptr)};
    };
    Range writes[]{range(&out,1), range(out.results,out.capacity), range(out.tokens,out.token_capacity),
                   range(out.topk,out.topk_capacity)};
    auto disjoint = [&](Range a) {
        return std::none_of(std::begin(writes), std::end(writes), [&](Range w){return w.hits(a);});
    };
    for (auto& a : writes) for (auto& b : writes) if (&a != &b && a.hits(b)) return status(1);
    if (!disjoint(range(&p,1)) || !disjoint(range(&g,1))) return status(1);
    staged_bytes = sizeof(p);
    // Never retain caller pointers in the packed header.
    StepPlanC staged = p;
    staged.slots = nullptr; staged.rows = nullptr; staged.flat_page_ids = nullptr;
    staged.input_token_ids = staged.tail_ids = staged.history = staged.stop_ids = nullptr;
    staged.grammar_masks = nullptr; staged.copies = nullptr;
    std::memcpy(staging.data(), &staged, sizeof(staged));
    auto pack = [&](auto* ptr, size_t n) {
        size_t bytes = sizeof(*ptr) * n;
        if (!disjoint(range(ptr,n)) || bytes > staging.size() - staged_bytes) return false;
        if (bytes) std::memcpy(staging.data()+staged_bytes, ptr, bytes);
        staged_bytes += bytes;
        return true;
    };
    if (!pack(p.copies,p.num_copies) || !pack(p.slots,p.num_slots) || !pack(p.rows,p.num_rows) ||
        !pack(p.input_token_ids,p.input_tokens_len) || !pack(p.flat_page_ids,p.flat_page_ids_len) ||
        !pack(p.tail_ids,p.tail_ids_len) || !pack(p.history,p.history_len) ||
        !pack(p.stop_ids,p.stop_ids_len) || !disjoint(range(p.grammar_masks,p.num_grammar_masks))) return status(1);
    for (unsigned i = 0; i < p.num_grammar_masks; ++i) {
        auto& b = p.grammar_masks[i];
        auto desc = b;
        desc.ptr = nullptr;
        if (!pack(&desc,1)) return status(1);
        auto* bits = static_cast<const uint32_t*>(b.ptr);
        if (b.space || b.lease || b.rank != HDLAB_NONE || b.bytes != vocab / 8 ||
            !array(bits,vocab/32) || !pack(bits,vocab/32)) return status(1);
    }
    // The mock scores the supplied ID first, with lower-ID fallback for masked tokens.
    std::array<bool,limit> seen{};
    uint32_t rows = 0, draws = 0, top = 0, pages = 0;
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        const auto& s = d.sampler;
        if (!header(&s) || d.slot_id >= slots.size() || seen[d.slot_id] ||
            d.state_slot_id != d.slot_id || d.conv_state_slot != d.slot_id ||
            d.role > 1 || d.op > 3 || (!p.step_kind != !!d.op) ||
            (p.step_kind && !d.row_count) || (d.role && !config.n_pm) ||
            !d.namespace_epoch || !d.cache_salt || !d.slot_generation || !d.state_generation ||
            d.row_start != rows || !fits(rows,d.row_count,p.num_rows) ||
            !fits(d.token_offset,d.token_count,p.input_tokens_len) ||
            !fits(d.page_start,d.page_count,p.flat_page_ids_len) ||
            !fits(d.ple_tail_start,d.ple_tail_count,p.tail_ids_len) ||
            !fits(s.history_start,s.history_count,p.history_len) ||
            !fits(s.stop_start,s.stop_count,p.stop_ids_len) ||
            d.verify_kind || d.draft_k || d.ple_tail_count > 2) return status(1);
        seen[d.slot_id] = true;
        if (op.op_id && transfer.slot_id == d.slot_id) return status(4);
        auto& l = slots[d.slot_id];
        if (d.op == 1) {
            if (l.live || d.slot_generation <= l.generation || d.state_generation <= l.state ||
                d.committed_pos) return status(5);
        } else if (!l.live || l.generation != d.slot_generation || l.salt != d.cache_salt ||
                   l.owner != d.seq_id || l.epoch != d.namespace_epoch || l.state != d.state_generation ||
                   l.position != d.committed_pos) return status(5);
        if (d.valid_tail_tokens != (d.committed_pos ? 1+(d.committed_pos-1)%64 : 0)) return status(1);
        if ((d.op == 3 && s.history_count > l.position-l.seed_cursor) ||
            (!d.op && l.seed_cursor && l.seed_cursor != l.position) ||
            (d.op != 3 && s.history_count) || (d.op == 3 && !s.history_count) ||
            (d.page_count && d.page_start != pages)) return status(1);
        for (unsigned k = 0; k < s.history_count; ++k)
            if (uint32_t(p.history[s.history_start+k]) >= vocab ||
                p.history[s.history_start+k] != pool[maps[d.slot_id][(l.seed_cursor+k)/64]].tokens[(l.seed_cursor+k)%64])
                return status(1, "seed differs from committed KV");
        for (unsigned k = 0; k < s.stop_count; ++k)
            if (uint32_t(p.stop_ids[s.stop_start+k]) >= vocab) return status(1);
        uint32_t writes_in_slot = 0;
        for (unsigned j = 0; j < d.row_count; ++j, ++rows) {
            auto& r = p.rows[rows];
            if (r.reserved || r.slot_index != i || r.slot_generation != d.slot_generation ||
                r.cache_salt != d.cache_salt || r.position != d.committed_pos+j ||
                r.sample > 1 || r.write_mask > 1 || r.stop_after > 1 ||
                !fits(d.token_offset,d.token_count,p.input_tokens_len) || r.token_index < d.token_offset ||
                r.token_index >= d.token_offset+d.token_count ||
                uint32_t(p.input_token_ids[r.token_index]) >= vocab ||
                (r.grammar_index != HDLAB_NONE && r.grammar_index >= p.num_grammar_masks)) return status(1);
            if (r.write_mask && j != writes_in_slot++) return status(1);
            if (!r.sample || !r.write_mask) continue;
            if (j+1 != d.row_count || !std::isfinite(s.temperature) || s.temperature < 0 ||
                !std::isfinite(s.repetition_penalty) || s.repetition_penalty <= 0 ||
                !(s.top_p > 0 && s.top_p <= 1 && s.min_p >= 0 && s.min_p <= 1) ||
                !std::isfinite(s.presence_penalty) || !std::isfinite(s.frequency_penalty) ||
                s.top_k > vocab || s.logprobs_requested > 1 || s.logprobs_k > config.logprobs_k ||
                s.stop_flags > 7 || s.lang_guard_flags > 1 || (s.temperature && s.rng_offset == UINT64_MAX))
                return status(1);
            if (r.grammar_index != HDLAB_NONE) {
                auto* bits = static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr);
                if (std::all_of(bits,bits+vocab/32,[](auto word){return !word;})) return status(8);
            }
            ++draws;
            if (s.logprobs_requested) top += s.logprobs_k;
        }
        const auto need = (l.position + writes_in_slot + 63)/64 - (l.position + 63)/64;
        if (d.page_count != need || l.position + writes_in_slot > (1 << 20)) return status(1);
        pages += d.page_count;
    }
    if (rows != p.num_rows || pages != p.flat_page_ids_len) return status(1);
    if (draws > out.token_capacity || top > out.topk_capacity) return status(3);

    for (unsigned i=0;i<p.num_copies;++i) {
        const auto& c=p.copies[i];
        auto slot=p.slots[c.slot_index].slot_id;
        --pool[c.src.id].refs;
        assign(c.dst,slot,c.page_index);
        std::copy_n(pool[c.src.id].tokens.begin(),c.valid_tokens,pool[c.dst.id].tokens.begin());
        slots[slot].last_page=maps[slot][(slots[slot].position-1)/64];
    }
    out.generation = g.generation; out.group_epoch = 1; out.step_epoch = submitted;
    out.num_results = p.num_slots; out.num_tokens = out.num_topk = 0;
    if (ranks > 1 && rows) ++seq;
    out.next_collective_seq = seq;
    for (unsigned i = 0; i < p.num_slots; ++i) {
        const auto& d = p.slots[i];
        auto& l = slots[d.slot_id];
        if (d.op == 1) l = {d.slot_generation,d.seq_id,d.cache_salt,d.namespace_epoch,0,d.state_generation,true};
        if (d.op == 2) {
            for (unsigned j=0;j<(l.position+63)/64;++j) {
                auto& page=pool[maps[d.slot_id][j]];
                if (!page.refs) return status(5);
                --page.refs;
            }
            l.live = false;
        }
        if (d.op == 3) {
            if (!l.seed_cursor) l.counts.fill(0);
            for (unsigned j = 0; j < d.sampler.history_count; ++j)
                ++l.counts[p.history[d.sampler.history_start+j]];
            l.seed_cursor += d.sampler.history_count;
        }
        if (!d.op) l.seed_cursor = 0;
        auto& res = out.results[i];
        res = record<SlotResultC>();
        res.slot_id = d.slot_id; res.slot_generation = l.generation; res.cache_salt = l.salt;
        res.seq_id = l.owner; res.pending_index = HDLAB_NONE;
        res.token_start = out.num_tokens; res.next_rng_offset = d.sampler.rng_offset;
        unsigned next_page = d.page_start;
        for (unsigned j = 0; j < d.row_count; ++j) {
            const auto& r = p.rows[d.row_start+j];
            if (!r.write_mask) continue;
            if (l.position % 64 == 0)
                assign(p.flat_page_ids[next_page++],d.slot_id,static_cast<uint32_t>(l.position/64));
            const int32_t token = p.input_token_ids[r.token_index];
            pool[l.last_page].tokens[l.position % 64] = token;
            ++l.counts[token];
            ++l.position;
            if (!r.sample) continue;
            auto& t = out.tokens[out.num_tokens];
            t = record<TokenResultC>();
            t.flags = 2; t.source_row = d.row_start+j; t.token_id = p.input_token_ids[r.token_index];
            if (r.grammar_index != HDLAB_NONE) {
                auto* bits = static_cast<const uint32_t*>(p.grammar_masks[r.grammar_index].ptr);
                auto allowed = [&](int id){ return bits[id/32] & (1u << (id%32)); };
                if (!allowed(t.token_id)) for (t.token_id = 0; !allowed(t.token_id); ++t.token_id) {}
            }
            t.rng_offset = res.next_rng_offset;
            if (d.sampler.temperature) ++res.next_rng_offset;
            if (d.sampler.logprobs_requested && d.sampler.logprobs_k) {
                t.topk_offset = out.num_topk; t.topk_count = 1;
                auto& score = out.topk[out.num_topk++];
                score = record<LogprobC>(); score.token_id = t.token_id;
            }
            res.pending_index = out.num_tokens++; ++res.token_count;
        }
        res.new_committed_pos = res.rollback_token_cursor = res.state_restore_cursor = l.position;
    }
    return status();
}
} // namespace hdlab::abi
