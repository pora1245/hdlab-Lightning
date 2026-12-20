#pragma once

#if HDLAB_FAST_FMAD
#include <cstdlib>

namespace hdlab {
// Prime during backend configuration, before graph capture or sealing.
inline bool c1_fast() {
    static const bool enabled = [] {
        const char* v = std::getenv("HDLAB_C1_FAST");
        return !v || v[0] != '0' || v[1] != '\0';
    }();
    return enabled;
}
}
#endif
