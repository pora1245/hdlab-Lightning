#include "dsv41_marlin_repack.hpp"
#include <stdexcept>
#include <cstring>

namespace hdlab::dsv41 {
void slice_mxfp8(Projection &p, Slice slice, std::array<std::vector<uint8_t>, 2> &buffers) {
    auto [offset, rows] = slice.range;
    const auto &w = p.weight;
    const auto &s = p.scale;
    if (w.shape.size() != 2 || s.shape.size() != 2 || w.dtype != safetensors::Dtype::E4M3 ||
        s.dtype != safetensors::Dtype::E8M0 || !w.data || !s.data || w.shape[0] != 32 * s.shape[0] ||
        w.shape[1] != 32 * s.shape[1] || w.nbytes != w.numel() || s.nbytes != s.numel() || offset < 0 ||
        rows <= 0 || (offset | rows) % 32 || offset > w.shape[slice.columns] - rows)
        throw std::invalid_argument("invalid MXFP8 slice");
    auto cut = [&](auto &t, int divisor, auto &buf) {
        size_t stride = t.shape[1], start = offset / divisor;
        t.shape[slice.columns] = rows / divisor;
        t.nbytes = t.numel();
        if (!slice.columns) {
            t.data += start * stride;
            return;
        }
        size_t width = t.shape[1];
        buf.resize(t.nbytes);
        for (int i = 0; i < t.shape[0]; ++i)
            std::memcpy(buf.data() + i * width, t.data + i * stride + start, width);
        t.data = buf.data();
    };
    cut(p.weight, 1, buffers[0]);
    cut(p.scale, 32, buffers[1]);
}
Marlin repack(std::span<const Projection> projections) {
    using Type = safetensors::Dtype;
    if (projections.empty())
        throw std::invalid_argument("empty projection");
    const bool fp4 = projections.front().weight.dtype == Type::I8;
    const int pack = fp4 ? 2 : 1;
    Marlin out;
    for (const auto &[w, s] : projections) {
        if (w.dtype != (fp4 ? Type::I8 : Type::E4M3) || s.dtype != Type::E8M0 || w.shape.size() != 2 ||
            s.shape.size() != 2 || !w.data || !s.data || w.shape[0] <= 0 || w.shape[0] > INT32_MAX - out.n ||
            w.shape[0] % 64 || w.shape[1] <= 0 || w.shape[1] > INT32_MAX / pack || w.shape[1] * pack % 32 ||
            (out.k && out.k != w.shape[1] * pack) || s.shape[1] != w.shape[1] * pack / 32 ||
            (s.shape[0] != w.shape[0] && (fp4 || s.shape[0] != w.shape[0] / 32)) || w.nbytes != w.numel() ||
            s.nbytes != s.numel())
            throw std::invalid_argument("invalid MX projection " + w.name);
        out.n += w.shape[0];
        out.k = w.shape[1] * pack;
    }
    const int K = out.k, N = out.n;
    out.weights.resize(size_t(N) * K / pack);
    out.scales.resize(size_t(N) * K / 32);
    int base = 0;
    for (const auto &[w, s] : projections) {
        for (int r = 0; r < w.shape[0]; ++r) {
            const int n = base + r, lo = n % 8, hi = n / 8 % 8;
            const int sc = n / 64 * 64 + lo * 8 + (hi & 4) + (hi & 1) * 2 + (hi & 2) / 2;
            const auto *scale = s.data + size_t(s.shape[0] == w.shape[0] ? r : r / 32) * (K / 32);
            for (int k = 0; k < K / 32; ++k)
                out.scales[size_t(k) * N + sc] = scale[k];
        }
        // Complete a 64-row Marlin tile before touching the next group. This
        // avoids streaming a cache line per byte on the large expert shards.
        for (int block = 0; block < w.shape[0]; block += 64)
            for (int k = 0; k < K; k += 16)
                for (int r = block; r < block + 64; ++r) {
                    const int n = base + r, lo = n % 8, hi = n / 8 % 8;
                    const auto *row = w.data + size_t(r) * K / pack;
                    // A lane owns K pairs (2t,2t+1) and (2t+8,2t+9).
                    {
                        auto *tile = out.weights.data() + (size_t(k) * N + n / 64 * 1024) / pack;
                        for (int t = 0; t < 4; ++t) {
                            if (fp4) {
                                // Two adjacent 8-column groups share each word.
                                auto *dst = tile + (lo * 4 + t) * 16 + (hi / 2) * 4;
                                for (int j = 0; j < 2; ++j) {
                                    const auto pair = row[k / 2 + t + 4 * j];
                                    const int shift = 4 * j;
                                    dst[hi % 2] |= (pair & 15) << shift;
                                    dst[hi % 2 + 2] |= (pair >> 4) << shift;
                                }
                            } else {
                                auto *dst = tile + (lo * 4 + t) * 32 + hi * 4;
                                const auto *src = row + k + 2 * t;
                                dst[0] = src[0];
                                dst[1] = src[8];
                                dst[2] = src[1];
                                dst[3] = src[9];
                            }
                        }
                    }
                }
        base += w.shape[0];
    }
    return out;
}
} // namespace hdlab::dsv41
