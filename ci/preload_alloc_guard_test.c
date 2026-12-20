/* Link with -rdynamic. Executable definitions normally take precedence over
 * preloaded symbols. Leave the CUDA imports weak and supply the fake functions
 * only to the guard's RTLD_NEXT lookup. No CUDA library or GPU is needed. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#define WEAK __attribute__((weak))
extern void hdlab_alloc_guard_arm(void) WEAK;
extern void hdlab_alloc_guard_disarm(void) WEAK;
extern unsigned long long hdlab_alloc_guard_calls(void) WEAK;
extern unsigned long long hdlab_alloc_guard_violations(void) WEAK;
extern unsigned long long hdlab_alloc_guard_denied_bytes(void) WEAK;

typedef unsigned long long device_ptr;
static void *host;
static device_ptr device;
static int stream, pool, prop;
enum { BYTES = 4096 };

#define ASYNC(X, name, type, out) \
    X(name, (type *p, size_t n, void *s), (&out, BYTES, &stream), p == &out && s == &stream)
#define POOL(X, name, type, out) \
    X(name, (type *p, size_t n, void *m, void *s), (&out, BYTES, &pool, &stream), \
      p == &out && m == &pool && s == &stream)
#define FLAGS(X, name, type, out) \
    X(name, (type *p, size_t n, unsigned f), (&out, BYTES, 3), p == &out && f == 3)
#define ALLOCATIONS(X) \
    X(cudaMalloc, (void **p, size_t n), (&host, BYTES), p == &host) \
    X(cuMemAlloc_v2, (device_ptr *p, size_t n), (&device, BYTES), p == &device) \
    FLAGS(X, cudaHostAlloc, void *, host) \
    FLAGS(X, cudaHostRegister, void, host) \
    FLAGS(X, cudaMallocManaged, void *, host) \
    FLAGS(X, cuMemAllocManaged, device_ptr, device) \
    FLAGS(X, cuMemHostAlloc, void *, host) \
    FLAGS(X, cuMemHostRegister_v2, void, host) \
    X(cudaMallocHost, (void **p, size_t n), (&host, BYTES), p == &host) \
    X(cuMemAllocHost_v2, (void **p, size_t n), (&host, BYTES), p == &host) \
    X(cuMemCreate, (device_ptr *p, size_t n, const void *a, unsigned long long f), \
      (&device, BYTES, &prop, 7), p == &device && a == &prop && f == 7) \
    X(cuMemAddressReserve, (device_ptr *p, size_t n, size_t a, device_ptr d, unsigned long long f), \
      (&device, BYTES, 64, 128, 9), p == &device && a == 64 && d == 128 && f == 9) \
    ASYNC(X, cudaMallocAsync, void *, host) \
    ASYNC(X, cudaMallocAsync_ptsz, void *, host) \
    ASYNC(X, cuMemAllocAsync, device_ptr, device) \
    ASYNC(X, cuMemAllocAsync_ptsz, device_ptr, device) \
    POOL(X, cudaMallocFromPoolAsync, void *, host) \
    POOL(X, cudaMallocFromPoolAsync_ptsz, void *, host) \
    POOL(X, cuMemAllocFromPoolAsync, device_ptr, device) \
    POOL(X, cuMemAllocFromPoolAsync_ptsz, device_ptr, device)

#define STUB(name, params, args, valid)                             \
    extern int name params WEAK;                                    \
    static int fake_##name params { return (valid) ? 0 : -1; }       \
    static int invoke_##name(void) { return name ? name args : -1; }
#define ALLOC_STUB(name, params, args, valid) STUB(name, params, args, n == BYTES && (valid))
ALLOCATIONS(ALLOC_STUB)
STUB(cudaFree, (void *p), (&host), p == &host)

/* This shim lives only in the test executable. Calls still have to resolve
 * to the real preloaded wrappers before any fake can be reached. */
void *dlsym(void *handle, const char *symbol)
{
    if (handle != RTLD_NEXT)
        return NULL;
#define LOOKUP(name, params, args, valid) if (!strcmp(symbol, #name)) return fake_##name;
    ALLOCATIONS(LOOKUP)
    if (!strcmp(symbol, "cudaFree")) return fake_cudaFree;
#undef LOOKUP
    return NULL;
}

struct test_case {
    const char *name;
    int (*invoke)(void);
    int bytes;
};
#define CASE(name, params, args, valid) { #name, invoke_##name, BYTES },
static const struct test_case tests[] = { ALLOCATIONS(CASE) { "cudaFree", invoke_cudaFree, 0 } };

static int expect_abort(const struct test_case *test)
{
    int fds[2];
    if (pipe(fds))
        return 0;
    pid_t child = fork();
    if (child == 0) {
        close(fds[0]);
        if (dup2(fds[1], STDERR_FILENO) < 0)
            _exit(2);
        close(fds[1]);
        hdlab_alloc_guard_arm();
        test->invoke();
        _exit(3);
    }
    close(fds[1]);
    char report[512] = {0};
    size_t total = 0;
    while (total < sizeof(report) - 1) {
        ssize_t n = read(fds[0], report + total, sizeof(report) - 1 - total);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            break;
        total += (size_t)n;
    }
    close(fds[0]);
    int status;
    if (child < 0 || waitpid(child, &status, 0) != child)
        return 0;
    char expected[128], counters[64];
    snprintf(expected, sizeof(expected), "post-seal api=%s bytes=%d ", test->name, test->bytes);
    snprintf(counters, sizeof(counters), "violations=1 denied_bytes=%d\n", test->bytes);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT &&
           strstr(report, expected) && strstr(report, counters);
}

int main(void)
{
    const struct rlimit no_core = {0, 0};
    if (setrlimit(RLIMIT_CORE, &no_core) || prctl(PR_SET_DUMPABLE, 0) ||
        !hdlab_alloc_guard_arm || !hdlab_alloc_guard_disarm ||
        !hdlab_alloc_guard_calls || !hdlab_alloc_guard_violations || !hdlab_alloc_guard_denied_bytes) {
        fprintf(stderr, "require LD_PRELOAD guard and disabled core dumps\n");
        return 1;
    }
    const size_t count = sizeof(tests) / sizeof(tests[0]);
    for (size_t i = 0; i < count; ++i) {
        if (tests[i].invoke() || hdlab_alloc_guard_calls() != i + 1) {
            fprintf(stderr, "pre-seal forwarding failed for %s\n", tests[i].name);
            return 1;
        }
        if (!expect_abort(&tests[i])) {
            fprintf(stderr, "missing post-seal abort or counters for %s\n", tests[i].name);
            return 1;
        }
    }
    hdlab_alloc_guard_arm();
    hdlab_alloc_guard_disarm();
    if (tests[0].invoke() || hdlab_alloc_guard_calls() != count + 1 ||
        hdlab_alloc_guard_violations() || hdlab_alloc_guard_denied_bytes())
        return 1;
    printf("LD_PRELOAD passed (%zu APIs forwarded pre-seal and aborted post-seal, disarm verified)\n", count);
    return 0;
}
