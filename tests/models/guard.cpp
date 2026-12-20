#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
// Test-only glibc interposer.
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
namespace {
std::atomic<bool> sealed{};
// NVIDIA libcuda.so.1 workers (cuda-EvtHandlr, etc.) allocate periodically.
// All hdlab threads and ci/preload_alloc_guard.c remain strictly guarded.
thread_local bool cuda_driver_thread = false;
struct StartArg {
    void* (*fn)(void*);
    void* arg;
};
void* start_trampoline(void* raw) {
    cuda_driver_thread = true;
    auto* s = static_cast<StartArg*>(raw);
    auto [fn,arg] = *s;
    std::free(s);
    return fn(arg);
}
void check() {
    if (!sealed.load(std::memory_order_relaxed) || cuda_driver_thread) return;
    constexpr char error[] = "allocation after seal\n";
    while (write(STDERR_FILENO,error,sizeof(error)-1) < 0 && errno == EINTR) {}
    _exit(91);
}
}
extern "C" {
void allocation_guard(bool enable) { sealed = enable; }
void* __libc_malloc(size_t);
void* __libc_calloc(size_t,size_t);
void* __libc_realloc(void*,size_t);
void* __libc_memalign(size_t,size_t);
int pthread_create(pthread_t* t,const pthread_attr_t* a,void* (*fn)(void*),void* arg) noexcept {
    static auto real_create = reinterpret_cast<decltype(&pthread_create)>(
        dlsym(RTLD_NEXT,"pthread_create"));
    if (!real_create) return EAGAIN;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(fn),&info) && info.dli_fname &&
        std::strstr(info.dli_fname,"libcuda.so") != nullptr) {
        auto* s = static_cast<StartArg*>(__libc_malloc(sizeof(StartArg)));
        if (!s) return ENOMEM;
        *s = {fn,arg};
        int rc = real_create(t,a,start_trampoline,s);
        if (rc) std::free(s);
        return rc;
    }
    return real_create(t,a,fn,arg);
}
void* malloc(size_t n) noexcept { check(); return __libc_malloc(n); }
void* calloc(size_t n,size_t width) noexcept { check(); return __libc_calloc(n,width); }
void* realloc(void* ptr,size_t n) noexcept { check(); return __libc_realloc(ptr,n); }
void* aligned_alloc(size_t a,size_t n) noexcept { check(); return __libc_memalign(a,n); }
int posix_memalign(void** ptr,size_t a,size_t n) noexcept {
    check();
    if (!a || (a&(a-1)) || a%sizeof(void*)) return EINVAL;
    auto p = __libc_memalign(a,n);
    if (!p) return ENOMEM;
    *ptr = p;
    return 0;
}
}

// Count outstanding C++ allocations separately from the sealed-region check.
// A before/after delta excludes process-lifetime allocations in the loader.
#include <new>
namespace {
std::atomic<long> outstanding{};
void* allocate(size_t bytes,size_t alignment = 0) {
    check();
    auto ptr = alignment ? __libc_memalign(alignment,bytes ? bytes : 1) :
                           __libc_malloc(bytes ? bytes : 1);
    if (!ptr) throw std::bad_alloc();
    ++outstanding;
    return ptr;
}
void release(void* ptr) noexcept {
    if (ptr) {
        --outstanding;
        std::free(ptr);
    }
}
}
extern "C" long live_allocations() { return outstanding.load(); }
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n,std::align_val_t a) { return allocate(n,size_t(a)); }
void* operator new[](size_t n,std::align_val_t a) { return allocate(n,size_t(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p,size_t) noexcept { release(p); }
void operator delete[](void* p,size_t) noexcept { release(p); }
void operator delete(void* p,std::align_val_t) noexcept { release(p); }
void operator delete[](void* p,std::align_val_t) noexcept { release(p); }
void operator delete(void* p,size_t,std::align_val_t) noexcept { release(p); }
void operator delete[](void* p,size_t,std::align_val_t) noexcept { release(p); }
