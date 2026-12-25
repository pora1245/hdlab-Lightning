#pragma once
#include "qwen38_sm80.cuh"

namespace hdlab::qwen38::ple_async {
struct Part { const uint8_t* bytes; const uint16_t* scale; };
static_assert(sizeof(Part) == 16 && alignof(Part) == 8);
struct Lookup { Part part[verify_rows*16]; };
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#if !defined(HDLAB_QWEN38_LINK_BATCH) && !defined(HDLAB_QWEN38_DEFINE_BATCH)
__attribute__((weak))
#endif
cudaError_t launch(const Lookup&,unsigned,float*,unsigned*,cudaStream_t);
#if !defined(HDLAB_QWEN38_LINK_BATCH) && !defined(HDLAB_QWEN38_DEFINE_BATCH)
__attribute__((weak))
#endif
cudaError_t launch_ptr(const Part*,unsigned,float*,unsigned*,cudaStream_t);
#endif
} // namespace hdlab::qwen38::ple_async

#if defined(HDLAB_HAS_CUDA) || defined(__CUDACC__)
#include <sys/mman.h>
#include <unistd.h>

namespace hdlab::qwen38::ple_async {
// Remap only verified inode leases. Never reopen a checkpoint by name.
// File-backed THP is a hint. Registration pins even ordinary 4 KiB pages.
struct Mapping {
    void* base{};
    size_t bytes{};
    bool pinned{};
    bool owns_mmap{};
    const uint8_t* data{};
    void reset() {
        if (pinned && base) cudaHostUnregister(base);
        if (owns_mmap && base) munmap(base,bytes);
        base = nullptr;
        bytes = 0;
        pinned = false;
        owns_mmap = false;
        data = nullptr;
    }
    ~Mapping() { reset(); }
    bool register_base(size_t extra) {
        pinned = cudaHostRegister(base,bytes,cudaHostRegisterMapped|cudaHostRegisterReadOnly) == cudaSuccess;
        void* ptr = nullptr;
        if (!pinned || cudaHostGetDevicePointer(&ptr,base,0) != cudaSuccess) {
            cudaGetLastError();
            reset();
            return false;
        }
        data = static_cast<const uint8_t*>(ptr)+extra;
        return true;
    }
    // Reuse an existing RamShard mmap to avoid duplicate VMAs and 2x file-rss accounting.
    // Caller must call Table::reset() before the RamShard owner unmaps the region.
    bool bind_existing(void* existing_base,size_t existing_bytes,const uint8_t* existing_data) {
        if (!existing_base || !existing_bytes || !existing_data) return false;
        const auto start = reinterpret_cast<uintptr_t>(existing_base);
        const auto ptr = reinterpret_cast<uintptr_t>(existing_data);
        if (ptr < start || ptr - start > existing_bytes) return false;
        base = existing_base;
        bytes = existing_bytes;
        owns_mmap = false;
        return register_base(size_t(ptr - start));
    }
    bool bind(int fd,const TablePart& part,size_t page) {
        const auto extra = part.offset%page;
        bytes = part.length+extra;
        base = mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,part.offset-extra);
        if (base == MAP_FAILED) { base = nullptr; bytes = 0; return false; }
        owns_mmap = true;
        (void)madvise(base,bytes,MADV_HUGEPAGE);
        return register_base(extra);
    }
};
struct Table {
    Mapping maps[128][2];
    PleIndex index;
    // One byte per 64K rows. A bucket crossing a shard boundary falls
    // back to the checked search for IDs outside the predicted shard.
    static constexpr unsigned shift = 16;
    uint8_t hint[1+(ple_rows >> shift)]{};
    std::span<const TableDescriptor> shards;
    void reset() {
        for (auto& pair : maps) for (auto& part : pair) part.reset();
        shards = {};
    }
    using ExistingFn = bool (*)(const void*,size_t,unsigned,void*&,size_t&,const uint8_t*&);
    bool bind(std::span<const TableDescriptor> tables,ExistingFn existing = nullptr,const void* ctx = nullptr) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || tables.empty() || tables.size() > 128) return false;
        for (size_t i = 0; i < tables.size(); ++i) {
            const auto& t = tables[i];
            if (t.mode != TableMode::Ram || t.parts.size() != 2 ||
                t.parts[0].backing == PinKind::EvictableCache || t.parts[1].backing == PinKind::EvictableCache ||
                t.parts[0].row_stride != ple_width || t.parts[1].row_stride != 2 ||
                t.parts[1].offset%2) {
                reset();
                return false;
            }
            for (unsigned p = 0; p < 2; ++p) {
                void* eb{};
                size_t en{};
                const uint8_t* ed{};
                const bool ok = (existing && existing(ctx,i,p,eb,en,ed))
                    ? maps[i][p].bind_existing(eb,en,ed)
                    : maps[i][p].bind(int(t.fd_lease),t.parts[p],page);
                if (!ok) {
                    reset();
                    return false;
                }
            }
        }
        shards = tables;
        size_t shard = 0;
        for (size_t b = 0; b < std::size(hint); ++b) {
            while (shard+1 < tables.size() && tables[shard+1].first_row <= (b << shift)) ++shard;
            hint[b] = uint8_t(shard);
        }
        return true;
    }
    bool resolve(uint64_t id,Part& dst) const {
        if (id < ple_rows && !shards.empty()) {
            const auto i = hint[id >> shift];
            const auto row = id-shards[i].first_row;
            if (row < shards[i].row_count) {
                dst = {maps[i][0].data+row*ple_width,
                       reinterpret_cast<const uint16_t*>(maps[i][1].data)+row};
                return true;
            }
        }
        size_t lo = 0, hi = shards.size();
        while (lo < hi) {
            const size_t mid = (lo+hi)/2;
            const auto& s = shards[mid];
            if (id < s.first_row) hi = mid;
            else if (id-s.first_row >= s.row_count) lo = mid+1;
            else {
                const auto row = id-s.first_row;
                dst = {maps[mid][0].data+row*ple_width,
                       reinterpret_cast<const uint16_t*>(maps[mid][1].data)+row};
                return true;
            }
        }
        return false;
    }
};
} // namespace hdlab::qwen38::ple_async
#endif
