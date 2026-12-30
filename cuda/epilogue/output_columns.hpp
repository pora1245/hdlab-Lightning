// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace hdlab::epilogue {
// A submission callback, never a device or stream callback. The producer
// retains the full row stride. Adjacent ranges own complete RHT tiles.
struct OutputColumns {
    static constexpr unsigned slices = 4, tile = 128;
    void* context{};
    bool (*publish)(void*, unsigned, unsigned){};
    unsigned parts{slices};
    bool accept_slots{}; // callback consumes the original, unweighted BF16 slots
    static constexpr unsigned parse_parts(const char* value) {
        if (value && value[0] && !value[1]) {
            if (*value == '1') return 1;
            if (*value == '2') return 2;
            if (*value == '8') return 8;
        }
        return slices;
    }
    static constexpr bool supported(unsigned width) {
        return width % tile == 0 && width / tile >= slices;
    }
    // Never submit empty slices for widths with fewer than eight tiles.
    static constexpr unsigned fit(unsigned width, unsigned requested) {
        return requested == 8 && width / tile < 8 ? slices : requested;
    }
    static constexpr unsigned boundary(unsigned width, unsigned i, unsigned parts = slices) {
        return ((width / tile) * i / parts) * tile;
    }
    unsigned count() const { return !publish ? 1 : (parts == 1 || parts == 2 || parts == 8 ? parts : slices); }
    unsigned at(unsigned width, unsigned i) const {
        return publish ? boundary(width,i,count()) : i*width;
    }
    bool submit(unsigned first, unsigned end) const {
        return !publish || publish(context,first,end);
    }
};
} // namespace hdlab::epilogue
