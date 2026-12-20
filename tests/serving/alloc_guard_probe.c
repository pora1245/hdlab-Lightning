/* Exercise the CI preload hooks on a CPU worker and record their ordering. */
#define hdlab_alloc_guard_arm guard_arm
#define hdlab_alloc_guard_disarm guard_disarm
#include "../../ci/preload_alloc_guard.c"
#undef hdlab_alloc_guard_arm
#undef hdlab_alloc_guard_disarm

static void record(char event) {
    FILE *out = fopen(getenv("HDLAB_TEST_GUARD_LOG"), "a");
    if (!out || fputc(event, out) == EOF || fclose(out)) abort();
}

void hdlab_alloc_guard_arm(void) {
    guard_arm();
    record('A');
}

void hdlab_alloc_guard_disarm(void) {
    guard_disarm();
    record('D');
}
