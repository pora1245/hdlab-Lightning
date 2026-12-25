#pragma once
#include "quant/safetensors/safetensors.hpp"
#include <stdexcept>
namespace hdlab::dsv41::checkpoint {
using std::runtime_error;
using std::string;
using Cursor = safetensors::detail::JsonCursor;
using Index = std::unordered_map<string, string>;
inline void expect(bool ok, const string &name = "checkpoint JSON") {
    if (!ok)
        throw runtime_error("invalid " + name);
}
template <class F> void object(Cursor &c, F field) {
    expect(c.eat('{'));
    if (c.eat('}'))
        return;
    string key;
    do {
        expect(c.parse_string(key) && c.eat(':'));
        field(key);
    } while (c.eat(','));
    expect(c.eat('}'));
}

template <class Keep> Index read_index(const string &dir, Keep keep) {
    Index files;
    string data;
    expect(safetensors::detail::read_file_bytes(dir + "/model.safetensors.index.json", data));
    Cursor j(data);
    object(j, [&](auto k) {
        if (k != "weight_map") {
            expect(j.skip_value());
            return;
        }
        object(j, [&](auto name) {
            string f;
            expect(j.parse_string(f) && !f.empty() && f.find('/') == string::npos &&
                       f.ends_with(".safetensors"),
                   name);
            if (keep(name))
                expect(files.emplace(name, f).second, name);
        });
    });
    j.skip_ws();
    expect(j.empty() && !files.empty());
    return files;
}
inline const string &file_for(const Index &files, const string &key) {
    auto it = files.find(key);
    if (it == files.end())
        throw runtime_error("missing tensor " + key);
    return it->second;
}
} // namespace hdlab::dsv41::checkpoint
