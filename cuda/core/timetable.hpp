#pragma once
#include <cstdint>
#include "platform_os.hpp"

// Installed once by the worker before opening the driver or starting loader
// threads. All names and details must be string literals (deferred formatting).
namespace timetable {
using Sink = void (*)(const char*,uint64_t,uint64_t,uint64_t,uint32_t,const char*);
inline Sink sink{};
inline uint64_t now() {
    return hdlab::platform::monotonic_ns();
}
struct Context {
    uint64_t step;
    uint32_t rows;
};
inline thread_local Context current{};

struct Span {
    const char* name;
    const char* detail;
    uint64_t start;
    Context ctx;
    explicit Span(const char* label,const char* info="",Context c=sink ? current : Context{})
        : name(label), detail(info), start(sink && (c.step || label[0]=='c') ? now() : 0), ctx(c) {}
    uint64_t end() {
        if (start) {
            const auto stop = now();
            sink(name,start,stop,ctx.step,ctx.rows,detail);
            start = 0;
            return stop;
        }
        return 0;
    }
    ~Span() { end(); }
};
} // namespace timetable
