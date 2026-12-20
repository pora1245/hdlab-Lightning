#pragma once
#include "core/tap_vision_hooks.hpp"
#include "capabilities/weights.hpp"
#include "hdlab_backend_abi.h"

namespace hdlab::vision {
inline constexpr uint32_t blocks = 27, tile_pixels = 32*32, tile_width = tile_pixels*3;
inline constexpr uint32_t recipe_version = 1;
struct Recipe {
    uint32_t pixels{}, tiles{}, hidden{2560}, placeholder{248056};
    uint32_t width{8}, heads{2}, intermediate{16};
};
// Either a row-major F32 matrix or a borrowed Tier 3 projection.
struct LinearView {
    const float *weight{}, *bias{};
    WeightView descriptor{};
    bool bind(const fitq10::Container&, std::string_view name);
    bool valid(uint32_t rows, uint32_t columns) const;
};
struct NormView { const float *weight{}, *bias{}; };
struct Block {
    NormView norm1{}, norm2{};
    LinearView qkv{}, out{}, up{}, down{};
};
struct Tower {
    LinearView patch{}, projector{};
    Block block[blocks]{};
    uint64_t resident_bytes{};
};
class VisionEncoder final : public VisionAdapterIface {
public:
    explicit VisionEncoder(Recipe recipe, const Tower* tower = nullptr)
        : recipe_(recipe), tower_(tower) {}
    bool bound_tower() const { return tower_ != nullptr; }
    bool configure_kernels() const;
    CapabilityCost cost() const noexcept override;
    bool project(MatrixView, uint32_t t, uint32_t h, uint32_t w, Workspace, VisionSpan&) override;
    bool project_at(MatrixView, uint32_t t, uint32_t h, uint32_t w, uint64_t absolute,
                    int64_t prior, Workspace, VisionSpan&);
    // All ABI buffers here are borrowed host fixtures. Backend device leases
    // must be resolved by the caller before entering this path.
    bool prepare(const VisionSpanC&, std::span<const int32_t> tokens, uint64_t absolute,
                 int64_t prior, Workspace, VisionSpan&);
    bool dimensions(uint32_t t, uint32_t h, uint32_t w, uint32_t& count) const;
    uint64_t workspace_bytes(uint32_t tiles) const;
private:
    Recipe recipe_;
    const Tower* tower_;
    uint64_t launches_{};
};
} // namespace hdlab::vision
