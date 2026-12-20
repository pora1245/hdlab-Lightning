#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace serving_test {
inline bool enabled() {
    const char* mode = std::getenv("HDLAB_TOLERANCE_MODE");
    return mode && std::strcmp(mode, "1") == 0;
}

// Keep the FP32 oracle's multiply rounded even in a contracting host build.
inline float product(float a, float b) {
    volatile float rounded = a * b;
    return rounded;
}

inline bool compare(const char* label, const float* ref, const float* got, size_t n) {
    double rr = 0, gg = 0, rg = 0, peak = 0, error = 0;
    size_t invalid = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], g = got[i];
        if (!std::isfinite(r) || !std::isfinite(g)) {
            invalid += !std::isfinite(r) + !std::isfinite(g);
            continue;
        }
        peak = std::max(peak, std::abs(r));
        error = std::max(error, std::abs(r - g));
        rr += r * r;
        gg += g * g;
        rg += r * g;
    }
    // A finite subset must never look like a passing result for an invalid tensor.
    const bool valid = n && !invalid;
    const double cosine = !valid ? NAN : (rr && gg ? rg / std::sqrt(rr * gg) : double(rr == gg));
    // Relative infinity norm, matching the production parity suite.
    const double relative = peak ? error / peak : (error ? INFINITY : 0.);
    std::printf("%s count=%zu cosine_sim=%.17g max_abs_err=%.17g max_rel_err=%.17g nan_inf_count=%zu\n",
                label, n, cosine, valid ? error : NAN, valid ? relative : NAN, invalid);
    return valid && cosine >= .9999;
}
} // namespace serving_test
