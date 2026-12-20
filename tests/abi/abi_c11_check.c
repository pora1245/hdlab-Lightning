#include "hdlab_backend_abi.h"
#include <stddef.h>
#include <float.h>
#define CHECK(expr) _Static_assert((expr), #expr)
#define ALIGN _Alignof
#define SIGNATURE(name, ret, args) CHECK(_Generic(&name, ret (*)args: 1, default: 0))
CHECK(sizeof(void *) == 8 && sizeof(long) == 8);
CHECK(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128);
CHECK(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
#include "layout.h"
int main(void) { return 0; }
