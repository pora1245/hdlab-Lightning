#include "mock_driver.hpp"
#include <cassert>
#include <stdexcept>
#include <string>
using namespace hdlab::abi;
struct Throwing final : MockDriver {
    StatusC probe(const OpenC&, GroupC&, ProbeC&) override { return status(9); }
    StatusC seal(const GroupC&) override { throw std::runtime_error(std::string(2048, 'x')); }
    StatusC shutdown(const GroupC&) override { throw 42; }
};
int main() {
    Throwing driver;
    install_driver(&driver);
    auto g = record<GroupC>();
    auto o = record<OpenC>();
    auto p = record<ProbeC>();
    o.manifest_fd = -1;
    assert(hdlab_backend_probe(&o, &g, &p).code == 9);
    o.required_features = HDLAB_FEATURE_GREEN_CTX_ACTIVE;
    assert(hdlab_backend_probe(&o, &g, &p).code == 9); // driver decides availability
    o.required_features = HDLAB_FEATURE_CED_V1;
    assert(hdlab_backend_probe(&o, &g, &p).code == 9);
    o.required_features = 1ull << 15;
    assert(hdlab_backend_probe(&o, &g, &p).code == 1);
    g.generation = 99;
    auto s = hdlab_arena_seal(&g);
    assert(s.status_class == 2 && s.code == 13 && s.generation == 99);
    assert(s.message[190] == 'x' && !s.message[191] && s.rank == HDLAB_NONE);
    assert(hdlab_backend_shutdown(&g).code == 13);
    install_driver(nullptr);
#ifdef HDLAB_MOCK_DRIVER
    assert(hdlab_arena_seal(&g).code == 5);
#else
    assert(hdlab_arena_seal(&g).code == 2);
#endif
}
