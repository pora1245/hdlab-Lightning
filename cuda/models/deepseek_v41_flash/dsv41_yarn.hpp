#pragma once
#include <algorithm>
#include <cmath>

namespace hdlab::dsv41 {
struct YarnFrequencies { float f[2][32]; };
inline YarnFrequencies yarn_frequencies() {
    YarnFrequencies freq;
    auto corrected = [](double r) { return 32 * log(65536 / (r * 2 * M_PI)) / log(160000.); };
    int lo = floor(corrected(32)), hi = ceil(corrected(1));
    for (int i = 0; i < 32; ++i) {
        freq.f[0][i] = 1.f / powf(10000.f, i / 32.f);
        float f = 1.f / powf(160000.f, i / 32.f);
        float smooth = 1 - std::clamp(float(i - lo) / (hi - lo), 0.f, 1.f);
        freq.f[1][i] = f / 16 * (1 - smooth) + f * smooth;
    }
    return freq;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int group_end_row(int start, int group, int ratio) {
    return (group + 1) * ratio - 1 - start % ratio;
}

// Keep the original rounding and range reduction, including the SM90 path.
#ifdef __CUDACC__
__host__ __device__
#endif
inline void yarn_pair(float frequency, int position, float& c, float& s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    double x = double(position * frequency) * 0.318309886183790671537767526745028724;
    sincospif(float(x - rint(x * 0.5) * 2.0), &s, &c);
#elif defined(__CUDA_ARCH__)
    sincosf(position * frequency, &s, &c);
#else
    c = std::cos(position * frequency);
    s = std::sin(position * frequency);
#endif
}
} // namespace hdlab::dsv41
