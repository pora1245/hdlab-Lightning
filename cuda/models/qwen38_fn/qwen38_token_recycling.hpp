#pragma once
#include "core/sm80_common.hpp"

namespace hdlab::qwen38::dspark {
// Prefer the longest matching suffix, then the most recent continuation.
// The caller owns the history and resets it at sequence boundaries.
template<unsigned Capacity = 128, unsigned Depth = 4>
struct TokenRing {
    static_assert(Capacity >= 4 && !(Capacity & (Capacity-1)));
    int32_t tokens[Capacity];
    unsigned next, size;
    HDLAB_HD void reset() { next = size = 0; }
    HDLAB_HD void push(int32_t id) {
        tokens[next] = id;
        next = (next+1)&(Capacity-1);
        if (size < Capacity) ++size;
    }
    HDLAB_HD int32_t back(unsigned i) const { return tokens[(next-1-i)&(Capacity-1)]; }
    HDLAB_HD int32_t choose(int32_t winner,float probability,float cut,bool recycle) {
        if (probability < cut) return -1;
        if (recycle) {
            const int32_t recycled = probability < .45f ? predict() : -1;
            if (recycled >= 0) winner = recycled;
            push(winner);
        }
        return winner;
    }
    HDLAB_HD int32_t predict() const {
        unsigned longest = 0;
        int32_t result = -1;
        for (unsigned gap = 1; gap < size; ++gap) {
            unsigned n = 0;
            while (n < Depth && gap+n < size && back(n) == back(gap+n)) ++n;
            if (n > longest) {
                longest = n;
                result = back(gap-1);
                if (n == Depth) break;
            }
        }
        return result;
    }
};
} // namespace hdlab::qwen38::dspark
