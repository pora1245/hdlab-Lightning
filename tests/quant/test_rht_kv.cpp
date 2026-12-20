#include "check.hpp"
#include "quant/fp8/fp8.hpp"
#include "quant/rht_kv/rht_kv.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <memory>
#include <random>

using namespace hdlab::quant;
namespace kv = hdlab::quant::rht_kv;

// Independent layout oracle. SplitMix64 outputs 5056..5063, in coordinate
// order, least significant bit first. Changing these bits invalidates old KV.
static_assert(kv::sign_mask_version == 1);
static constexpr uint64_t signs[] = {
    0x0d0ec3a4ac5fb5e3ull, 0x592fbcc8671340a3ull, 0x5c18e85b94ace1b3ull, 0x67bee4dd9170c7b7ull,
    0xc5a53feda267e546ull, 0x03450f57919291c8ull, 0x563a87cc2f42e65cull, 0x985abc628b548d73ull
};

template<unsigned D>
static void orthogonality() {
    // Check every column against H[i,j] = (-1)^popcount(i & j) / sqrt(D).
    const float norm = float(1. / std::sqrt(double(D)));
    for (unsigned j = 0; j < D; ++j) {
        std::array<float, D> x{};
        x[j] = 1.f;
        kv::rotate<D>(x.data());
        const unsigned negative = (signs[j / 64] >> (j % 64)) & 1;
        for (unsigned i = 0; i < D; ++i)
            CHECK(x[i] == ((negative ^ (std::popcount(i & j) & 1)) ? -norm : norm));
        kv::inverse<D>(x.data());
        for (unsigned i = 0; i < D; ++i) {
            if (i == j) CHECK(std::abs(x[i] - 1.f) <= std::numeric_limits<float>::epsilon());
            else CHECK(x[i] == 0.f);
        }
    }

    // A merged output can stay rotated until after the weighted sum.
    std::array<float, D> a, b, expected;
    for (unsigned i = 0; i < D; ++i) {
        a[i] = float(int(i % 29) - 14) / 8;
        b[i] = float(int(i % 13) - 6) / 4;
        expected[i] = .25f * a[i] + .75f * b[i];
    }
    kv::rotate<D>(a.data());
    kv::rotate<D>(b.data());
    for (unsigned i = 0; i < D; ++i) a[i] = .25f * a[i] + .75f * b[i];
    kv::inverse<D>(a.data());
    for (unsigned i = 0; i < D; ++i) CHECK(std::abs(a[i] - expected[i]) < 1e-6f);
}

static int rounded(float v) {
    return std::clamp(int(std::nearbyint(v)), -127, 127);
}

template<unsigned D>
static void rounding() {
    std::array<float, D> y{};
    std::array<int8_t, D> q;
    float s = 0.f;
    for (int base = -127; base <= 126; base += int(D) - 1) {
        for (float toward : {-INFINITY, 0.f, INFINITY}) {
            for (unsigned j = 0; j < D - 1; ++j) {
                const float tie = std::min(base + int(j), 126) + .5f;
                y[j] = toward == 0.f ? tie : std::nextafter(tie, toward);
            }
            y.back() = -127.f;
            CHECK(kv::quantize<D>(y.data(), q.data(), s) && s == 1.f);
            for (unsigned j = 0; j < D; ++j) CHECK(q[j] == rounded(y[j]));
        }
    }
    // A rounded subnormal scale can yield a quotient beyond the code range.
    y.fill(160 * 0x1p-149f);
    y[0] = -y[0];
    CHECK(kv::quantize<D>(y.data(), q.data(), s) && s == 0x1p-149f);
    CHECK(q[0] == -127 && q[1] == 127);
    y.fill(0x1p-149f);
    CHECK(!kv::quantize<D>(y.data(), q.data(), s)); // no positive FP32 scale
    CHECK(s == 0x1p-149f && q[0] == -127);
}

template<unsigned D>
static void pages_and_scales() {
    using Page = kv::Page<D>;
    static_assert(Page::slots == 64 && alignof(Page) == 16);
    static_assert(offsetof(Page, scale) == 64 * D && sizeof(Page::scale) == 256);
    static_assert(sizeof(Page) == 64 * (D + 4));
    Page page{};
    std::array<float, D> x{}, y{};
    for (unsigned t = 0; t < Page::slots; ++t) {
        CHECK(uintptr_t(page.row(t)) % 16 == 0);
        CHECK(uintptr_t(page.row(t)) == uintptr_t(&page) + t * D);
        x[t] = float(t + 1);
        CHECK(page.store(t, x.data()));
        x[t] = 0.f;
    }
    for (unsigned t = 0; t < Page::slots; ++t) {
        CHECK(page.load_rotated(t, y.data()));
        kv::inverse<D>(y.data());
        for (unsigned i = 0; i < D; ++i)
            CHECK(std::abs(y[i] - (i == t ? float(t + 1) : 0.f)) < 2e-5f);
    }
    CHECK(!page.row(64) && !page.store(64, x.data()) && !page.load_rotated(64, y.data()));
    for (float c : {1.f, 0.f, -0.f, 0x1p-138f, -1e-34f, 1e30f, -1e38f}) {
        x.fill(c);
        CHECK(page.store(63, x.data()));
        kv::rotate<D>(x.data());
        float peak = 0.f;
        double energy = 0.;
        for (float v : x) {
            CHECK(std::isfinite(v));
            peak = std::max(peak, std::abs(v));
            energy += double(v) * v;
        }
        if (c == 1.f) {
            const double crest = peak / std::sqrt(energy / D);
            CHECK(crest >= 3.2 && crest <= 3.4);
            CHECK(std::abs(x[0]) <= .5f);
            std::cout << "D=" << D << " DC crest " << crest << ", coordinate 0 " << x[0] << '\n';
        }
        const float s = page.scale[63];
        CHECK(std::isfinite(s) && s > 0.f && s == (peak > 0.f ? peak / 127.f : 1.f));
        CHECK(page.load_rotated(63, y.data()));
        for (unsigned i = 0; i < D; ++i) {
            CHECK(page.data[63][i] == rounded(x[i] / s));
            CHECK(y[i] == page.data[63][i] * s && std::isfinite(y[i]));
            if (c == 0.f) CHECK(s == 1.f && page.data[63][i] == 0);
        }
        kv::inverse<D>(y.data());
        for (float v : y) CHECK(std::isfinite(v));
    }
    constexpr float largest = std::numeric_limits<float>::max();
    x.fill(0.f);
    x[0] = largest;
    x[1] = -largest;
    CHECK(kv::quantize<D>(x.data(), page.row(0), page.scale[0]));
    CHECK(page.scale[0] == largest / 127.f && page.load_rotated(0, y.data()));
    CHECK(y[0] == largest && y[1] == -largest);
    x[1] = 0.f;
    CHECK(page.store(0, x.data()) && page.load_rotated(0, y.data()));
    kv::inverse<D>(y.data());
    CHECK(std::isfinite(y[0]) && y[0] > .99999f * largest);
    x.fill(largest);
    CHECK(!page.store(0, x.data())); // rotated peak itself is unrepresentable
    for (float bad : {INFINITY, -INFINITY, NAN}) {
        x[0] = bad;
        CHECK(!page.store(0, x.data()));
        page.scale[0] = bad;
        CHECK(!page.load_rotated(0, y.data()));
    }
}

template<unsigned Window, unsigned Sink>
static void ring_rollback() {
    using Ring = kv::Ring<128, Window, Sink>;
    static_assert(Ring::slots == Window + 16 && sizeof(Ring) == Ring::slots * 132);
    static_assert(offsetof(Ring, scale) == Ring::slots * 128);
    auto ring = std::make_unique<Ring>();
    for (unsigned i = 0; i < Ring::slots; ++i) {
        CHECK(Ring::slot(i) == i);
        CHECK(uintptr_t(ring->row(i)) % 16 == 0);
    }
    CHECK(Ring::slot(Ring::slots) == Sink);
    const auto write = [&](uint64_t pos) {
        const auto t = Ring::slot(pos);
        ring->scale[t] = float(pos + 1);
        std::fill_n(ring->row(t), 128, int8_t(pos % 127));
    };
    uint64_t cursor = 3 * Window + 5;
    for (uint64_t i = 0; i < cursor; ++i) write(i);
    const auto verify = [&] {
        for (unsigned i = 0; i < Window; ++i) {
            const uint64_t pos = i < Sink ? i : cursor - Window + i;
            const auto t = Ring::slot(pos);
            CHECK(ring->scale[t] == float(pos + 1));
            for (auto q : ring->data[t]) CHECK(q == int8_t(pos % 127));
        }
    };
    for (unsigned accepted : {0u, 5u, 16u}) {
        for (unsigned i = 0; i < 16; ++i) write(cursor + i);
        verify(); // outstanding proposals cannot evict any committed byte
        cursor += accepted;
        verify();
    }
    CHECK(Ring::slot(cursor + (uint64_t{1} << 32) * (Ring::slots - Sink)) == Ring::slot(cursor));
}

template<unsigned D>
static void compare_mse(bool outlier, bool normalize) {
    constexpr unsigned samples = 2048;
    std::mt19937 random(12345);
    std::normal_distribution<float> normal;
    std::array<float, D> x, decoded;
    std::array<uint8_t, D + 2 * (D / 64)> fp8;
    kv::Page<D> page;
    double rht = 0., ue8 = 0., half = 0.;
    const auto error = [&] {
        double sum = 0.;
        for (unsigned i = 0; i < D; ++i) {
            const double diff = double(decoded[i]) - x[i];
            sum += diff * diff;
        }
        return sum;
    };
    for (unsigned n = 0; n < samples; ++n) {
        // One 15x outlier, or a heavy-tailed product of independent normals.
        for (auto& v : x) {
            v = normal(random);
            if (!outlier) v *= normal(random);
        }
        if (outlier) x[n % D] *= 15.f;
        if (normalize) {
            float energy = 0.f;
            for (float v : x) energy += v * v;
            const float rms = std::sqrt(energy / D);
            for (auto& v : x) v /= rms;
        }
        const unsigned t = n % page.slots;
        CHECK(page.store(t, x.data()) && page.load_rotated(t, decoded.data()));
        kv::inverse<D>(decoded.data());
        rht += error();
        CHECK(pack_plane<true>(x.data(), D, fp8.data()));
        CHECK(unpack_plane<true>(fp8.data(), D, decoded.data()));
        ue8 += error();
        CHECK(pack_plane<false>(x.data(), D, fp8.data()));
        CHECK(unpack_plane<false>(fp8.data(), D, decoded.data()));
        half += error();
    }
    std::cout << "D=" << D << (outlier ? " outlier" : " heavy tail")
              << (normalize ? " RMS-normalized" : " raw")
              << " E4M3FN/RHT MSE ratios " << ue8 / rht << "x (UE8M0), " << half / rht << "x (FP16)\n";
    // Section 7.4 uses per-64 UE8M0. Report the FP16 scale variant separately.
    CHECK(rht > 0 && ue8 >= 10 * rht);
    CHECK(half > rht);
    if (normalize && D <= 256) CHECK(half >= 10 * rht);
}

template<unsigned D>
static void exercise() {
    orthogonality<D>();
    rounding<D>();
    pages_and_scales<D>();
    for (bool normalize : {false, true}) {
        compare_mse<D>(true, normalize);
        compare_mse<D>(false, normalize);
    }
}

int main() {
    exercise<128>();
    exercise<256>();
    exercise<512>();
    ring_rollback<2048, 0>();
    ring_rollback<4096, 4>();
    ring_rollback<4096, 16>();
    std::cout << "RHT INT8 transforms, scales, planes, accuracy and ring rollback passed\n";
}
