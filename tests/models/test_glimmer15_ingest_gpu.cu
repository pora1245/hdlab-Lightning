// Opt-in GPU certification. Compare the entire ring, including untouched
// slots, rejected gaps and both sides of a wrap, against serial ingestion.
#include "models/muse_glimmer15/glimmer15_dflash2.cuh"
#include "../core/check.hpp"

using namespace hdlab;
using namespace hdlab::glimmer15;

static void compare(KvFormat format) {
    constexpr unsigned h = 128, rows = 64, slots = 5, taps = 5, width = h * taps;
    dflash2::DFlash2Engine engine;
    qlinear::Context context{};
    engine.lctx.legacy = &context;
    auto& cfg = engine.cfg;
    cfg.kv_format = format;
    cfg.hidden_size = cfg.head_dim = h;
    cfg.num_key_value_heads = cfg.num_hidden_layers = 1;
    cfg.capture_layer_zero.resize(taps);
    cfg.sliding_window = 16;
    engine.max_slots = slots;
    engine.max_chunk_rows = rows;
    engine.ring_cap = cfg.ring_capacity(0);
    engine.kv_slot_stride_elems = engine.ring_cap * kv_row_bytes(format) / 2;
    engine.kv_layer_stride_elems = slots * engine.kv_slot_stride_elems;
    engine.layout(cfg, slots, rows, 0, slots);
    CHECK(cudaMalloc(&engine.s_buf, engine.bytes) == cudaSuccess);
    engine.layout(cfg, slots, rows, 0, slots, engine.s_buf);
    engine.kv_ring_base = reinterpret_cast<__nv_bfloat16*>(engine.s_buf);
    engine.loaded = true;

    __nv_bfloat16* data{};
    uint32_t* meta{};
    CHECK(cudaMallocManaged(&data, (width * (h + rows) + h) * sizeof(*data)) == cudaSuccess);
    CHECK(cudaMallocManaged(&meta, 3 * rows * sizeof(*meta)) == cudaSuccess);
    auto* compact = data + width * h + h;
    for (unsigned i = 0; i < width * h; ++i)
        data[i] = __float2bfloat16(float(int(i * 7919u % 2039) - 1019) / 8192.f);
    for (unsigned i = 0; i < h; ++i) data[width * h + i] = __float2bfloat16(1.f);
    engine.hidden_norm = data + width * h;
    engine.fc_w.bf16 = {reinterpret_cast<uint16_t*>(data), h, width};
    auto& layer = engine.layers.emplace_back();
    layer.k_norm = engine.hidden_norm;
    layer.k_proj.bf16 = {reinterpret_cast<uint16_t*>(data), h, h};
    layer.v_proj.bf16 = {reinterpret_cast<uint16_t*>(data + h * h), h, h};
    for (unsigned i = 0; i < rows * width; ++i)
        compact[i] = __float2bfloat16(float(int(i * 31u % 151) - 75) / 64.f);
    CHECK(cudaMemcpy(engine.d_tap_buf, compact, rows * width * sizeof(*data),
                     cudaMemcpyDefault) == cudaSuccess);
    const size_t bytes = slots * cfg.kv_ring_bytes_per_slot(engine.ring_cap);
    std::vector<uint8_t> serial(bytes), batched(bytes);
    struct Span { unsigned first, count, slot, position; };
    constexpr Span spans[]{{0, 1, 4, 32}, {8, 2, 0, 31}, {20, 7, 3, 30}, {40, 14, 1, 15}};
    for (auto s : spans)
        for (unsigned j = 0; j < s.count; ++j) meta[s.first+j] = s.position + j;
    CHECK(cudaMemset(engine.s_buf, 0, bytes) == cudaSuccess);
    for (auto s : spans)
        CHECK(engine.ingest_context(nullptr, s.slot, meta + s.first, s.count, s.first));
    CHECK(cudaMemcpy(serial.data(), engine.s_buf, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);

    CHECK(cudaMemset(engine.s_buf, 0, bytes) == cudaSuccess);
    unsigned dst = 0;
    auto* positions = meta + rows;
    auto* owners = positions + rows;
    for (auto s : spans) {
        dflash2::gather_context<<<s.count, 256>>>(engine.d_tap_buf + s.first * width,
            compact + dst * width, positions + dst, owners + dst, width, s.position, s.slot);
        dst += s.count;
    }
    CHECK(engine.ingest_context_batched(nullptr, compact, positions, owners, dst, nullptr, {3, 21}));
    CHECK(cudaMemcpy(batched.data(), engine.s_buf, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(serial == batched);
    CHECK(cudaFree(meta) == cudaSuccess);
    CHECK(cudaFree(data) == cudaSuccess);
    engine.cleanup();
}

int main() {
    compare(KvFormat::Bf16);
    compare(KvFormat::RhtInt8Kv);
}
