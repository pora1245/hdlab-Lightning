#pragma once

// Host-only. The standalone ABI build has no dependency on the core library.
#include <cassert>
#include <cstddef>
#include <cstdint>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hdlab::abi::handles {
#ifdef _WIN32
// Win64 kernel handles have 32 significant bits. Preserve the sign bit.
inline bool valid(int32_t fd) { return fd != 0 && fd != -1; }
inline HANDLE from_abi(int32_t fd) {
    return valid(fd) ? reinterpret_cast<HANDLE>(static_cast<intptr_t>(fd)) : nullptr;
}
inline int32_t to_abi(HANDLE h) {
    if (!h) return -1;
    const auto raw = reinterpret_cast<intptr_t>(h);
    const auto narrow = static_cast<int32_t>(raw);
    assert(static_cast<intptr_t>(narrow) == raw);
    if (static_cast<intptr_t>(narrow) != raw) return -1;
    return narrow;
}

// No throwing operations between submission and completion. A distinct event
// per reader keeps concurrent reads independent even on one shared file.
inline DWORD read_at(HANDLE h, void* dst, size_t bytes, uint64_t offset) noexcept {
    struct Event {
        HANDLE value = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        ~Event() { if (value) CloseHandle(value); }
    };
    thread_local Event event;
    if (!event.value) return ERROR_NOT_ENOUGH_MEMORY;
    auto* p = static_cast<unsigned char*>(dst);
    while (bytes) {
        OVERLAPPED op{};
        op.Offset = static_cast<DWORD>(offset);
        op.OffsetHigh = static_cast<DWORD>(offset >> 32);
        op.hEvent = event.value;
        constexpr DWORD chunk = 1u << 30;
        const DWORD len = bytes > chunk ? chunk : static_cast<DWORD>(bytes);
        DWORD got = 0;
        if (!ReadFile(h, p, len, nullptr, &op)) {
            const DWORD error = GetLastError();
            if (error != ERROR_IO_PENDING) return error;
        }
        // Use the OVERLAPPED byte count even for synchronous completion.
        if (!GetOverlappedResult(h, &op, &got, TRUE)) {
            const DWORD error = GetLastError();
            CancelIoEx(h, &op);
            GetOverlappedResult(h, &op, &got, TRUE);
            return error;
        }
        if (!got) return ERROR_HANDLE_EOF;
        offset += got;
        bytes -= got;
        p += got;
    }
    return ERROR_SUCCESS;
}

inline bool read_manifest_bytes(int32_t fd, char* dst, size_t bytes, int32_t& error) {
    const DWORD result = read_at(from_abi(fd), dst, bytes, 0);
    error = result == ERROR_HANDLE_EOF ? 0 : static_cast<int32_t>(result);
    return result == ERROR_SUCCESS;
}
inline int32_t duplicate(int32_t fd, uint64_t bytes) {
    HANDLE h = from_abi(fd), copy{};
    LARGE_INTEGER size{};
    if (!h || !GetFileSizeEx(h, &size) || size.QuadPart < 0 ||
        bytes > static_cast<uint64_t>(size.QuadPart) ||
        !DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &copy, 0,
                         FALSE, DUPLICATE_SAME_ACCESS)) return -1;
    const auto result = to_abi(copy);
    if (!valid(result)) CloseHandle(copy);
    return result;
}
inline void close_file(int32_t fd) { CloseHandle(from_abi(fd)); }
inline void* map_shared(int32_t fd, size_t bytes) {
    HANDLE section = CreateFileMappingW(from_abi(fd), nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!section) return nullptr;
    void* view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes);
    CloseHandle(section);
    return view;
}
inline void unmap(void* view, size_t) { UnmapViewOfFile(view); }
#else
inline bool valid(int32_t fd) { return fd >= 0; }
inline bool read_manifest_bytes(int32_t fd, char* dst, size_t bytes, int32_t& error) {
    for (size_t pos = 0; pos < bytes;) {
        auto n = pread(fd, dst + pos, bytes - pos, pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            error = n ? errno : 0;
            return false;
        }
        pos += size_t(n);
    }
    return true;
}
inline int32_t duplicate(int32_t fd, uint64_t bytes) {
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 0 || bytes > uint64_t(st.st_size)) return -1;
    return fcntl(fd, F_DUPFD_CLOEXEC, 0);
}
inline void close_file(int32_t fd) { close(fd); }
inline void* map_shared(int32_t fd, size_t bytes) {
    auto* view = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    return view == MAP_FAILED ? nullptr : view;
}
inline void unmap(void* view, size_t bytes) { munmap(view, bytes); }
#endif
} // namespace hdlab::abi::handles
