#pragma once
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <cstdint>

namespace hdlab::dsv41 {
inline int decode_min_rows(const char* key, int fallback) {
    const char* s = std::getenv(key);
    if (!s) return fallback;
    const char* end = s + std::strlen(s);
    int value{};
    auto result = std::from_chars(s, end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0 ? value : fallback;
}
constexpr uint64_t execution_bytes(uint64_t arena, uint64_t collective, uint64_t slices,
                                   uint64_t ring, uint64_t metadata) {
    return arena + collective + slices + ring + metadata;
}
} // namespace hdlab::dsv41
