#include "platform_os.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <new>
#include <utility>
#ifdef _WIN32
#include "abi/platform_handle.hpp"
#include <dxgi1_4.h>
#include <intrin.h>
#else
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hdlab::platform {
#ifdef _WIN32
namespace {
std::wstring wide_path(const std::string& path) {
    if (path.empty() || path.find('\0') != path.npos) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
    if (!n) return {};
    std::wstring w(n, L'\0');
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, w.data(), n)) return {};
    w.pop_back();
    std::replace(w.begin(), w.end(), L'/', L'\\');
    if (w.starts_with(L"\\\\?\\") || w.starts_with(L"\\\\.\\")) return w;
    // Normalize dot segments before entering the extended-length namespace.
    const DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    if (!need) return {};
    std::wstring full(need, L'\0');
    const DWORD used = GetFullPathNameW(w.c_str(), need, full.data(), nullptr);
    if (!used || used >= need) return {};
    full.resize(used);
    if (full.starts_with(L"\\\\")) return L"\\\\?\\UNC\\" + full.substr(2);
    return L"\\\\?\\" + full;
}
} // namespace

OsFile::~OsFile() { if (handle_) CloseHandle(handle_); }
OsFile::operator bool() const noexcept { return handle_ != nullptr; }
bool OsFile::open(const std::string& path, bool direct) {
    const auto wide = wide_path(path);
    if (handle_ || wide.empty()) return false;
    DWORD flags = FILE_FLAG_OVERLAPPED;
    if (direct) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    FILE_STORAGE_INFO info{};
    if (!SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE) ||
        (direct && (!GetFileInformationByHandleEx(h, FileStorageInfo, &info, sizeof(info)) ||
                    info.LogicalBytesPerSector > 4096 ||
                    info.PhysicalBytesPerSectorForAtomicity > 4096 ||
                    info.PhysicalBytesPerSectorForPerformance > 4096 ||
                    info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity > 4096))) {
        CloseHandle(h);
        return false;
    }
    handle_ = h;
    return true;
}
bool OsFile::size(uint64_t& bytes) const noexcept {
    LARGE_INTEGER value{};
    if (!GetFileSizeEx(handle_, &value) || value.QuadPart < 0) return false;
    bytes = static_cast<uint64_t>(value.QuadPart);
    return true;
}
void OsFile::discard(uint64_t, size_t) const noexcept {}
ReadResult OsFile::read(void* dst, size_t bytes, uint64_t offset, bool direct) const noexcept {
    const DWORD error = abi::handles::read_at(handle_, dst, bytes, offset);
    if (!error) return ReadResult::Ok;
    if (error == ERROR_HANDLE_EOF) return ReadResult::Truncated;
    if (direct && error == ERROR_INVALID_PARAMETER) return ReadResult::RetryBuffered;
    return ReadResult::Failed;
}

bool OsMapping::open(const OsFile& file, size_t bytes, bool prefetch) noexcept {
    if (addr_ || !file || !bytes) return false;
    HANDLE section = CreateFileMappingW(file.handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!section) return false;
    addr_ = MapViewOfFile(section, FILE_MAP_READ, 0, 0, bytes);
    CloseHandle(section);
    if (!addr_) return false;
    size_ = bytes;
    if (prefetch) {
        WIN32_MEMORY_RANGE_ENTRY range{addr_, bytes};
        auto hint = std::bit_cast<decltype(&PrefetchVirtualMemory)>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
        if (hint) hint(GetCurrentProcess(), 1, &range, 0);
    }
    return true;
}
void OsMapping::close() noexcept {
    if (addr_) UnmapViewOfFile(std::exchange(addr_, nullptr));
}
size_t page_size() noexcept {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize;
}
void* virtual_alloc_rw(size_t bytes) noexcept {
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
void virtual_free(void* ptr, size_t) noexcept { VirtualFree(ptr, 0, MEM_RELEASE); }
bool virtual_lock(void* ptr, size_t bytes) noexcept {
    HANDLE process = GetCurrentProcess();
    SIZE_T lo{}, hi{};
    DWORD flags{};
    if (GetProcessWorkingSetSizeEx(process, &lo, &hi, &flags) && bytes <= SIZE_MAX - hi)
        SetProcessWorkingSetSizeEx(process, lo + bytes, hi + bytes, flags);
    return VirtualLock(ptr, bytes) != FALSE;
}
uint64_t monotonic_ns() noexcept {
    static const uint64_t f = [] {
        LARGE_INTEGER freq{};
        QueryPerformanceFrequency(&freq);
        return static_cast<uint64_t>(freq.QuadPart);
    }();
    LARGE_INTEGER counter{};
    QueryPerformanceCounter(&counter);
    const auto q = static_cast<uint64_t>(counter.QuadPart);
    return (q / f) * 1000000000ULL + (q % f) * 1000000000ULL / f;
}
#else
OsFile::~OsFile() { if (handle_ >= 0) ::close(handle_); }
OsFile::operator bool() const noexcept { return handle_ >= 0; }
bool OsFile::open(const std::string& path, bool direct) {
    if (*this) return false;
    handle_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
    return handle_ >= 0;
}
bool OsFile::size(uint64_t& bytes) const noexcept {
    struct stat st{};
    if (fstat(handle_, &st) || st.st_size < 0) return false;
    bytes = static_cast<uint64_t>(st.st_size);
    return true;
}
void OsFile::discard(uint64_t offset, size_t bytes) const noexcept {
    (void)posix_fadvise(handle_, offset, bytes, POSIX_FADV_DONTNEED);
}
ReadResult OsFile::read(void* dst, size_t bytes, uint64_t offset, bool direct) const noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    while (bytes) {
        const ssize_t got = ::pread(handle_, p, bytes, static_cast<off_t>(offset));
        if (got < 0) {
            if (errno == EINTR) continue;
            if (direct && errno == EINVAL) return ReadResult::RetryBuffered;
            return ReadResult::Failed;
        }
        if (!got) return ReadResult::Truncated;
        p += got;
        bytes -= got;
        offset += got;
    }
    return ReadResult::Ok;
}
bool OsMapping::open(const OsFile& file, size_t bytes, bool prefetch) noexcept {
    if (addr_ || !file || !bytes) return false;
    void* view = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, file.handle_, 0);
    if (view == MAP_FAILED) return false;
    addr_ = view;
    size_ = bytes;
    if (prefetch) (void)madvise(addr_, size_, MADV_SEQUENTIAL);
    return true;
}
void OsMapping::close() noexcept {
    if (addr_) munmap(std::exchange(addr_, nullptr), size_);
}
size_t page_size() noexcept {
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<size_t>(page) : 0;
}
void* virtual_alloc_rw(size_t bytes) noexcept {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
void virtual_free(void* ptr, size_t bytes) noexcept { munmap(ptr, bytes); }
bool virtual_lock(void* ptr, size_t bytes) noexcept { return mlock(ptr, bytes) == 0; }
uint64_t monotonic_ns() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}
#endif

OsMapping::OsMapping(OsMapping&& other) noexcept { *this = std::move(other); }
OsMapping& OsMapping::operator=(OsMapping&& other) noexcept {
    if (this != &other) {
        close();
        addr_ = std::exchange(other.addr_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}
OsMapping::~OsMapping() { close(); }

void* aligned_io_alloc(size_t bytes, size_t alignment) {
    return ::operator new(bytes, std::align_val_t{alignment});
}
void aligned_io_free(void* ptr, size_t alignment) noexcept {
    ::operator delete(ptr, std::align_val_t{alignment});
}

bool has_sha_ni() noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if (!(regs[2] & (1 << 19)) || !(regs[2] & (1 << 9))) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 29)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1") &&
           __builtin_cpu_supports("ssse3");
#else
    return false;
#endif
}
bool has_avx2() noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if (!(regs[2] & (1 << 27)) || !(regs[2] & (1 << 28)) || (_xgetbv(0) & 6) != 6)
        return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#ifdef _WIN32
namespace {
struct Library {
    HMODULE module;
    ~Library() { if (module) FreeLibrary(module); }
    template<class T> T lookup(const char* name) const noexcept {
        return module ? std::bit_cast<T>(GetProcAddress(module, name)) : nullptr;
    }
};

bool query_dxgi_vram(const uint8_t luid[8], DXGI_MEMORY_SEGMENT_GROUP segment,
                     uint64_t& budget, uint64_t& usage) noexcept {
    Library dxgi{LoadLibraryExA("dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    auto create = dxgi.lookup<decltype(&CreateDXGIFactory1)>("CreateDXGIFactory1");
    IDXGIFactory1* factory{};
    if (!create || FAILED(create(IID_PPV_ARGS(&factory)))) return false;
    bool ok = false;
    IDXGIAdapter1* adapter{};
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &adapter)); ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) &&
            std::memcmp(luid, &desc.AdapterLuid, sizeof(desc.AdapterLuid)) == 0) {
            IDXGIAdapter3* local{};
            if (SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&local)))) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(local->QueryVideoMemoryInfo(0, segment, &info))) {
                    budget = info.Budget;
                    usage = info.CurrentUsage;
                    ok = true;
                }
                local->Release();
            }
            adapter->Release();
            break;
        }
        adapter->Release();
    }
    factory->Release();
    return ok;
}

} // namespace

bool query_dxgi_local_vram(const uint8_t luid[8], uint64_t& budget, uint64_t& usage) noexcept {
    return query_dxgi_vram(luid, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, budget, usage);
}

bool query_dxgi_nonlocal_vram(const uint8_t luid[8], uint64_t& budget, uint64_t& usage) noexcept {
    return query_dxgi_vram(luid, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, budget, usage);
}

bool query_nvml_pcie_link(const char* bus, uint32_t& gen, uint32_t& width) noexcept {
    Library nvml{LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)};
    using Control = int (*)();
    using Find = int (*)(const char*, void**);
    using Query = int (*)(void*, unsigned*);
    auto init = nvml.lookup<Control>("nvmlInit_v2");
    auto shutdown = nvml.lookup<Control>("nvmlShutdown");
    auto find = nvml.lookup<Find>("nvmlDeviceGetHandleByPciBusId_v2");
    auto generation = nvml.lookup<Query>("nvmlDeviceGetCurrPcieLinkGeneration");
    auto lanes = nvml.lookup<Query>("nvmlDeviceGetCurrPcieLinkWidth");
    if (!init || !shutdown || !find || !generation || !lanes || init()) return false;
    void* device{};
    unsigned g{}, w{};
    const bool ok = !find(bus, &device) && !generation(device, &g) && !lanes(device, &w) && g && w;
    shutdown();
    if (ok) {
        gen = g;
        width = w;
    }
    return ok;
}
#else
bool query_dxgi_local_vram(const uint8_t[8], uint64_t&, uint64_t&) noexcept { return false; }
bool query_dxgi_nonlocal_vram(const uint8_t[8], uint64_t&, uint64_t&) noexcept { return false; }
bool query_nvml_pcie_link(const char*, uint32_t&, uint32_t&) noexcept { return false; }
#endif
} // namespace hdlab::platform
