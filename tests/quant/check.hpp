#pragma once
#include <cstdlib>
#include <iostream>
#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << " failed " #expr << '\n'; std::exit(1); \
} } while (false)

template<class Fn> void rejects(Fn f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    CHECK(false);
}
