/* Linux x86-64 LD_PRELOAD guard. Keep the preload independent of CUDA headers
 * and libraries. Device pointers and allocation handles are 64-bit CUDA ABI
 * values. Stream, pool and property pointers are opaque. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef unsigned long long device_ptr;
typedef unsigned long long alloc_handle;

static atomic_bool sealed;
static atomic_ullong calls;
static atomic_ullong violations;
static atomic_ullong denied_bytes;

/* The worker must quiesce threads at the seal and teardown boundaries. */
void hdlab_alloc_guard_arm(void) { atomic_store(&sealed, true); }
void hdlab_alloc_guard_disarm(void) { atomic_store(&sealed, false); }
unsigned long long hdlab_alloc_guard_calls(void) { return atomic_load(&calls); }
unsigned long long hdlab_alloc_guard_violations(void) { return atomic_load(&violations); }
unsigned long long hdlab_alloc_guard_denied_bytes(void) { return atomic_load(&denied_bytes); }

static void *resolve_allocation(const char *api, size_t size)
{
    atomic_fetch_add(&calls, 1);
    if (atomic_load(&sealed)) {
        atomic_fetch_add(&violations, 1);
        atomic_fetch_add(&denied_bytes, size);
        dprintf(STDERR_FILENO,
                "hdlab_alloc_guard post-seal api=%s bytes=%zu calls=%llu violations=%llu denied_bytes=%llu\n",
                api, size, hdlab_alloc_guard_calls(), hdlab_alloc_guard_violations(),
                hdlab_alloc_guard_denied_bytes());
        abort();
    }

    void *real = dlsym(RTLD_NEXT, api);
    if (!real) {
        dprintf(STDERR_FILENO, "hdlab_alloc_guard unresolved api=%s\n", api);
        abort();
    }
    return real;
}

#define INTERPOSE(name, params, args)                                  \
    int name params                                                    \
    {                                                                  \
        int (*real) params = resolve_allocation(#name, size);           \
        return real args;                                              \
    }

/* A free also mutates the sealed arena, but requests no new bytes. */
int cudaFree(void *p)
{
    int (*real)(void *) = resolve_allocation("cudaFree", 0);
    return real(p);
}

INTERPOSE(cudaMalloc, (void **p, size_t size), (p, size))
INTERPOSE(cudaMallocManaged, (void **p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cudaMallocHost, (void **p, size_t size), (p, size))
INTERPOSE(cudaHostAlloc, (void **p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cudaHostRegister, (void *p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cuMemAlloc_v2, (device_ptr *p, size_t size), (p, size))
INTERPOSE(cuMemAllocManaged, (device_ptr *p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cuMemAllocHost_v2, (void **p, size_t size), (p, size))
INTERPOSE(cuMemHostAlloc, (void **p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cuMemHostRegister_v2, (void *p, size_t size, unsigned flags), (p, size, flags))
INTERPOSE(cuMemCreate, (alloc_handle *h, size_t size, const void *prop, unsigned long long flags),
          (h, size, prop, flags))
INTERPOSE(cuMemAddressReserve,
          (device_ptr *p, size_t size, size_t alignment, device_ptr address, unsigned long long flags),
          (p, size, alignment, address, flags))

/* Include the per-thread default stream entry points. */
#define ASYNC(name, type) \
    INTERPOSE(name, (type *p, size_t size, void *stream), (p, size, stream))
#define POOL(name, type) \
    INTERPOSE(name, (type *p, size_t size, void *pool, void *stream), (p, size, pool, stream))
ASYNC(cudaMallocAsync, void *)
ASYNC(cudaMallocAsync_ptsz, void *)
ASYNC(cuMemAllocAsync, device_ptr)
ASYNC(cuMemAllocAsync_ptsz, device_ptr)
POOL(cudaMallocFromPoolAsync, void *)
POOL(cudaMallocFromPoolAsync_ptsz, void *)
POOL(cuMemAllocFromPoolAsync, device_ptr)
POOL(cuMemAllocFromPoolAsync_ptsz, device_ptr)
