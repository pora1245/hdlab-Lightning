#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace hdlab::platform {

enum class ReadResult { Ok, Truncated, RetryBuffered, Failed };

class OsFile {
#ifdef _WIN32
    void* handle_{};
#else
    int handle_{-1};
#endif
    friend class OsMapping;
    ReadResult read(void*, size_t, uint64_t, bool direct) const noexcept;
public:
    OsFile() = default;
    OsFile(const OsFile&) = delete;
    OsFile& operator=(const OsFile&) = delete;
    ~OsFile();
    bool open(const std::string& path, bool direct = false);
    explicit operator bool() const noexcept;
    bool size(uint64_t& bytes) const noexcept;
    void discard(uint64_t offset, size_t bytes) const noexcept;
    ReadResult pread_all(void* dst, size_t bytes, uint64_t offset) const noexcept {
        return read(dst, bytes, offset, false);
    }
    ReadResult pread_direct(void* dst, size_t bytes, uint64_t offset) const noexcept {
        return read(dst, bytes, offset, true);
    }
};

class OsMapping {
    void* addr_{};
    size_t size_{};
public:
    OsMapping() = default;
    OsMapping(OsMapping&& other) noexcept;
    OsMapping& operator=(OsMapping&& other) noexcept;
    ~OsMapping();
    bool open(const OsFile& file, size_t bytes, bool prefetch = false) noexcept;
    void close() noexcept;
    const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(addr_); }
};

size_t page_size() noexcept;
void* aligned_io_alloc(size_t bytes, size_t alignment);
void aligned_io_free(void* ptr, size_t alignment) noexcept;
void* virtual_alloc_rw(size_t bytes) noexcept;
void virtual_free(void* ptr, size_t bytes) noexcept;
bool virtual_lock(void* ptr, size_t bytes) noexcept;
bool has_sha_ni() noexcept;
bool has_avx2() noexcept;
uint64_t monotonic_ns() noexcept;
bool query_dxgi_local_vram(const uint8_t luid[8], uint64_t& budget_bytes,
                           uint64_t& current_usage_bytes) noexcept;
bool query_dxgi_nonlocal_vram(const uint8_t luid[8], uint64_t& budget_bytes,
                              uint64_t& current_usage_bytes) noexcept;
bool query_nvml_pcie_link(const char* pci_bus_id, uint32_t& gen, uint32_t& width) noexcept;

} // namespace hdlab::platform
