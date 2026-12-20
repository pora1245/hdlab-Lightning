#include "hdlab_backend_abi.h"
#include <bit>
#include <cstddef>
#include <limits>
#include <type_traits>
#define CHECK(expr) static_assert(expr)
#define ALIGN alignof
#define SIGNATURE(name, ret, args) static_assert(std::is_same_v<decltype(&name), ret (*)args>)
CHECK(sizeof(void *) == 8 && sizeof(long) == 8);
CHECK(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
CHECK(std::endian::native == std::endian::little);
#include "layout.h"
int main() { return 0; }
