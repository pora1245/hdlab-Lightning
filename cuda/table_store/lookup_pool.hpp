// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace hdlab {
// One producer, including the submitting thread in the lane count. Each
// invocation joins before the caller can reuse its buffers or stack closure.
class LookupPool {
    struct Worker {
        std::binary_semaphore start{0}, done{0};
        std::thread thread;
    };
    std::array<Worker, 15> pool;
    unsigned workers{};
    void* context{};
    void (*invoke)(void*, unsigned) noexcept{};

    void stop() noexcept {
        invoke = nullptr;
        for (unsigned i = 0; i < workers; ++i) pool[i].start.release();
        for (unsigned i = 0; i < workers; ++i) pool[i].thread.join();
    }

public:
    static constexpr size_t threshold = 512;
    explicit LookupPool(unsigned lanes) {
        if (!lanes || lanes > pool.size() + 1) throw std::invalid_argument("lookup thread count");
        try {
            for (; workers + 1 < lanes; ++workers) {
                pool[workers].thread = std::thread([this, i = workers] {
                    for (;;) {
                        pool[i].start.acquire();
                        if (!invoke) return;
                        invoke(context, i);
                        pool[i].done.release();
                    }
                });
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~LookupPool() { stop(); }
    unsigned lanes() const noexcept { return workers + 1; }

    template<class F>
    void ranges(size_t length, F fn, size_t minimum = threshold) noexcept {
        static_assert(std::is_nothrow_invocable_v<F&, unsigned, size_t, size_t>);
        if (!workers || length < minimum) return fn(0, 0, length);
        auto run = [&](unsigned i) noexcept {
            fn(i, length * i / lanes(), length * (i + 1) / lanes());
        };
        context = &run;
        invoke = [](void* ctx, unsigned i) noexcept { (*static_cast<decltype(run)*>(ctx))(i); };
        for (unsigned i = 0; i < workers; ++i) pool[i].start.release();
        run(workers);
        for (unsigned i = 0; i < workers; ++i) pool[i].done.acquire();
    }
};
} // namespace hdlab
