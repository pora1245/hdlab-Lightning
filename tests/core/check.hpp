#pragma once

#include <cstdio>
#include <cstdlib>

// Remains active under the Release preset.
#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::exit(EXIT_FAILURE); \
} } while (false)
