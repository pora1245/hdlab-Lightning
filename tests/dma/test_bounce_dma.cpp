#include "dma/bounce_dma.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

using namespace hdlab;
using namespace std::chrono_literals;

namespace {
DmaBatch batch(std::span<const DmaSegment> segments, DmaDirection direction = DmaDirection::H2D) {
    return {47, 21, 18, 22, 19, direction, DmaPriority::Bulk, segments};
}

TransferIdC submit(BounceDma& dma, DmaBatch b) {
    TransferIdC id{};
    assert(dma.enqueue(b, id) == DmaStatus::Ok);
    return id;
}

CompletionC finish(BounceDma& dma, TransferIdC id, std::span<uint32_t> crc = {},
                   DmaStats* stats = nullptr) {
    auto until = std::chrono::steady_clock::now() + 10s;
    CompletionC out{};
    uint64_t progress = 0;
    do {
        assert(dma.poll(id, out, crc, stats) == DmaStatus::Ok);
        assert(out.bytes_done >= progress);
        progress = out.bytes_done;
        assert(std::chrono::steady_clock::now() < until);
        std::this_thread::yield();
    } while (!out.state);
    assert(out.id.op_id == id.op_id && out.id.slot_generation == 21 && out.id.namespace_epoch == 18);
    assert(out.bundle_id == 22 && out.bundle_generation == 19);
    assert(dma.poll(id, out) == DmaStatus::Stale);
    return out;
}

void page_runs() {
    // Five planes per page/layer, using smaller planes to bound host memory.
    constexpr size_t groups = 512 * 12, count = groups * 5;
    constexpr size_t sizes[] = {64, 64, 2, 2, 32};
    constexpr size_t stride = 164, bytes = stride * groups;
    static_assert(count == 30720);
    std::vector<std::byte> src(bytes), dst(bytes), restored(bytes), stage(2 << 20);
    for (size_t i = 0; i < bytes; ++i) src[i] = std::byte((i + i / 37) % 251);
    BounceDma dma({0, 1, 2, count, 47, stage.size(), stage});
    std::vector<DmaSegment> rows(count);
    std::vector<uint32_t> crc(count);
    DmaStats stats{};
    for (bool scatter : {false, true}) {
        for (size_t i = 0; i < groups; ++i) {
            size_t group = scatter ? (5 * i) % groups : i;
            size_t offset = 0;
            for (size_t j = 0; j < 5; ++j) {
                rows[i * 5 + j] = {src.data() + group * stride + offset,
                                   dst.data() + i * stride + offset, sizes[j]};
                offset += sizes[j];
            }
        }
        auto download = batch(rows, DmaDirection::D2H);
        download.staged = scatter;
        auto id = submit(dma, download);
        auto completion = finish(dma, id, crc, &stats);
        assert(completion.state == 1 && completion.bytes_done == bytes &&
               completion.completed_rank_mask == 2);
        assert(stats.segments == count && stats.runs == (scatter ? groups : 1));
        assert(stats.payload_copies == 1 && stats.slices == 1);
        for (size_t i = 0; i < count; ++i) {
            auto& r = rows[i];
            const auto* first = static_cast<const std::byte*>(r.src);
            assert(crc[i] == dma_crc32({first, r.bytes}));
            r = {r.dst, restored.data() + (first - src.data()), r.bytes, crc[i], true};
        }
        auto upload = batch(rows);
        upload.staged = scatter;
        std::fill(restored.begin(), restored.end(), std::byte{});
        completion = finish(dma, submit(dma, upload), {}, &stats);
        assert(completion.state == 1 && restored == src);
        assert(stats.runs == (scatter ? groups : 1) && stats.payload_copies == 1);
        if (scatter) {
            upload.staged = false;
            assert(finish(dma, submit(dma, upload), {}, &stats).state == 1);
            assert(stats.payload_copies == groups);
        }
    }
    std::puts("30,720 segments: 1 contiguous run, 6,144 scattered runs, 1 staged payload each way");
}

struct Gate {
    std::thread::id worker;
    std::array<uint64_t, 32> order{};
    size_t calls{};
    std::atomic<bool> paused{}, open{};

    static bool bind(int device, void* ctx) noexcept {
        auto& gate = *static_cast<Gate*>(ctx);
        gate.worker = std::this_thread::get_id();
        return device == 7;
    }
    static void record(void* ctx, TransferIdC id, unsigned bank) noexcept {
        auto& gate = *static_cast<Gate*>(ctx);
        assert(gate.worker == std::this_thread::get_id());
        assert(gate.calls < gate.order.size());
        gate.order[gate.calls++] = id.op_id * 2 + bank;
        gate.paused = true;
        wait_for(gate.open);
    }
    static void wait_for(const std::atomic<bool>& flag) {
        auto until = std::chrono::steady_clock::now() + 10s;
        while (!flag) {
            assert(std::chrono::steady_clock::now() < until);
            std::this_thread::yield();
        }
    }
};

void priority_and_cancel(bool cancel) {
    Gate gate;
    BounceDma first({7, 0, 4, 4, 47, 16, {}, &gate, Gate::bind, Gate::record});
    BounceDma other({8, 1, 1, 4, 47, 17});
    assert(gate.worker != std::this_thread::get_id());
    std::array<std::byte, 80> src{}, dest{}, peer{};
    src.fill(std::byte{0x4b});
    DmaSegment segment{src.data(), dest.data(), 64};
    auto main = batch({&segment, 1}, DmaDirection::D2H);
    auto bulk = submit(first, main);
    Gate::wait_for(gate.paused);
    CompletionC out{};
    auto stale = bulk;
    ++stale.slot_generation;
    assert(first.cancel(stale) == DmaStatus::Stale);
    stale = bulk;
    ++stale.namespace_epoch;
    assert(first.poll(stale, out) == DmaStatus::Stale);
    ++main.generation;
    assert(first.enqueue(main, stale) == DmaStatus::Stale);
    --main.generation;
    if (cancel) {
        assert(first.cancel(bulk) == DmaStatus::Ok);
        assert(first.cancel(bulk) == DmaStatus::Ok);
    }
    assert(first.poll(bulk, out) == DmaStatus::Ok && !out.state && !out.bytes_done);
    assert(first.enqueue(main, stale) == DmaStatus::Busy);
    segment = {src.data(), peer.data(), 80};
    assert(finish(other, submit(other, main)).state == 1 && peer == src);
    segment = {src.data(), dest.data() + 64, 4};
    auto waiting = submit(first, main);
    segment.dst = dest.data() + 68;
    main.priority = DmaPriority::Decode;
    auto urgent = submit(first, main);
    segment.dst = dest.data() + 72;
    auto drop = submit(first, main);
    assert(first.cancel(drop) == DmaStatus::Ok);
    segment.dst = dest.data() + 76;
    assert(first.enqueue(main, stale) == DmaStatus::Busy);
    segment = {};
    gate.open = true;
    first.shutdown();
    assert(first.enqueue(main, stale) == DmaStatus::Stale);
    out = finish(first, bulk);
    assert(out.state == (cancel ? 2U : 1U) && out.bytes_done == (cancel ? 16U : 64U));
    assert(out.result.code == (cancel ? 6U : 0U));
    assert(finish(first, urgent).state == 1);
    assert(finish(first, waiting).state == 1);
    assert(finish(first, drop).state == 2);
    for (size_t i = 0; i < dest.size(); ++i) {
        bool valid = i < out.bytes_done || (i >= 64 && i < 72);
        assert(dest[i] == (valid ? src[i] : std::byte{}));
    }
    assert(gate.order[cancel ? 1 : 2] == urgent.op_id * 2);
    if (!cancel) {
        assert(gate.order[1] == bulk.op_id * 2 + 1);
        assert(gate.order[3] == bulk.op_id * 2);
    }
}

void integrity() {
    std::array<std::byte, 144> src{}, dst{};
    alignas(8) std::array<std::byte, 96> stage{};
    src.fill(std::byte{0x23});
    BounceDma dma({1, 0, 2, 3, 47, stage.size(), stage});
    DmaSegment bad{src.data(), dst.data(), src.size(), dma_crc32(src) ^ 1, true};
    auto b = batch({&bad, 1});
    b.staged = true;
    auto result = finish(dma, submit(dma, b));
    assert(result.state == 3 && result.result.code == 7 && result.bytes_done == stage.size());
    assert(dst.back() == std::byte{});
    bad.crc32 ^= 1;
    assert(finish(dma, submit(dma, b)).state == 1 && dst == src);
    b.direction = DmaDirection::D2H;
    src.back() ^= std::byte{1};
    assert(finish(dma, submit(dma, b)).state == 3);
    TransferIdC id{};
    bad.dst = src.data();
    assert(dma.enqueue(b, id) == DmaStatus::Invalid);
    bad = {src.data(), dst.data(), UINT64_MAX};
    assert(dma.enqueue(b, id) == DmaStatus::Invalid);
    assert(dma_crc32({reinterpret_cast<const std::byte*>("123456789"), 9}) == 0xcbf43926);
}

void reuse_after_cancel() {
    Gate gate;
    BounceDma dma({7, 0, 2, 3, 47, 13, {}, &gate, Gate::bind, Gate::record});
    std::array<std::byte, 57> src{}, dst{};
    src.fill(std::byte{0x92});
    DmaSegment s{src.data(), dst.data(), src.size(), dma_crc32(src), true};
    auto transfer = batch({&s, 1});
    auto old = submit(dma, transfer);
    Gate::wait_for(gate.paused);
    assert(dma.cancel(old) == DmaStatus::Ok);
    TransferIdC id{};
    assert(dma.enqueue(transfer, id) == DmaStatus::Busy);
    gate.open = true;
    auto out = finish(dma, old);
    assert(out.state == 2 && out.bytes_done == 13);
    id = submit(dma, transfer);
    assert(id.op_id != old.op_id && dma.cancel(old) == DmaStatus::Stale);
    assert(finish(dma, id).state == 1 && dst == src);
}
} // namespace

int main() {
    page_runs();
    priority_and_cancel(true);
    priority_and_cancel(false);
    integrity();
    reuse_after_cancel();
    std::puts("DMA priority, two devices, cancellation, drain, generation and CRC32 passed");
}
