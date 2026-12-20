#pragma once

#include <cstdint>
#include <span>
#include <type_traits>

namespace hdlab {

enum class QuantFormatId : uint32_t {
    FitqPacked, Plain8, Int8Row, Exact, Fp8E4M3, Bf16, GgufCompat,
    PackedRow, Signs, MxFp4, MxFp8
};
enum class Dtype : uint32_t { U8, I8, F16, Bf16, F32, Fp8E4M3, E8M0, U32 };
enum class Shard : uint32_t { Local, Replicated, Row, Column };

struct StorageView {
    const void* data{};
    uint64_t bytes{}, stride_bytes{};
    uint32_t alignment{};
    Dtype dtype{};
};
struct WeightView {
    QuantFormatId format{};
    uint32_t code{}, rows{}, columns{}, blocks{}, rank{}, rank_count{1};
    Shard shard{};
    StorageView data{}, scales{}, input_signs{}, output_signs{};
    uint32_t input_rotation{1}, output_rotation{1};
};
struct MatrixView {
    void* data{};
    uint64_t bytes{}, stride_bytes{};
    uint32_t rows{}, columns{}, alignment{};
    Dtype dtype{};
};
struct Workspace {
    void* data{};
    uint64_t bytes{};
    void* stream{};
};
struct Route {
    uint32_t row{}, expert{};
    float weight{};
    uint32_t output_order{};
};

struct IdentityEpilogue {
#ifdef __CUDACC__
    __device__ __forceinline__
#endif
    float operator()(float x, uint32_t, uint32_t) const { return x; }
};

// Specialize the tuple in a plugin translation unit. Missing tuples fail
// closed. Epilogues travel by value to the kernel with no virtual dispatch.
template<QuantFormatId Format, class Epilogue>
struct EpilogueTraits {
    static constexpr bool built = false;
};

enum class DispatchStatus : uint32_t { Ok, Unsupported, Invalid, Capacity };

template<QuantFormatId Format, class Epilogue = IdentityEpilogue>
DispatchStatus Linear(MatrixView input, const WeightView& weight, MatrixView output,
                      Workspace scratch, Epilogue epilogue = {}) {
    static_assert(std::is_trivially_copyable_v<Epilogue>);
    if (weight.format != Format) return DispatchStatus::Invalid;
    using Ops = EpilogueTraits<Format, Epilogue>;
    if constexpr (Ops::built)
        return Ops::linear(input, weight, output, scratch, epilogue);
    return DispatchStatus::Unsupported;
}

// Dispatch one compatible bucket. Keep route.output_order across buckets.
template<QuantFormatId Format, class Epilogue = IdentityEpilogue>
DispatchStatus MoE(MatrixView input, std::span<const Route> routes,
                   std::span<const WeightView> weights, MatrixView output,
                   Workspace scratch, Epilogue epilogue = {}) {
    static_assert(std::is_trivially_copyable_v<Epilogue>);
    if (weights.empty()) return DispatchStatus::Invalid;
    for (const auto& w : weights)
        if (w.format != Format) return DispatchStatus::Invalid;
    using Ops = EpilogueTraits<Format, Epilogue>;
    if constexpr (Ops::built)
        return Ops::moe(input, routes, weights, output, scratch, epilogue);
    return DispatchStatus::Unsupported;
}

} // namespace hdlab
