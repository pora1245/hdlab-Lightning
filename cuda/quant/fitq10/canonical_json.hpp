#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hdlab::fitq10::detail {
using Text = std::string_view;

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Json {
    Text raw;
    std::string value;
    // Canonical FITQ JSON enforces strictly ascending key order during parsing.
    // Storing object entries in a flat sorted vector avoids >1M RB-tree node
    // allocations/frees on large checkpoints while preserving sorted iteration.
    std::vector<std::pair<std::string, Json>> object;
    std::vector<Json> items;

    const Json* find_ptr(Text key) const {
        if (object.size() <= 8) {
            for (const auto& [k, v] : object)
                if (k == key) return &v;
            return nullptr;
        }
        auto it = std::lower_bound(object.begin(), object.end(), key,
            [](const std::pair<std::string, Json>& entry, Text target) {
                return entry.first < target;
            });
        return (it != object.end() && it->first == key) ? &it->second : nullptr;
    }
    bool has(Text key) const { return find_ptr(key) != nullptr; }
    const Json& at(Text key) const {
        if (const Json* p = find_ptr(key)) return *p;
        throw std::runtime_error("missing FITQ field " + std::string(key));
    }
    const std::string& str() const {
        require(!raw.empty() && raw.front() == '"', "expected string");
        return value;
    }
    template<typename T> T number() const {
        T n{};
        const auto end = raw.data() + raw.size();
        const auto r = std::from_chars(raw.data(), end, n);
        require(r.ec == std::errc{} && r.ptr == end, "invalid number");
        return n;
    }
};

// Recognize the writer's canonical spelling directly. Keep the exact ranges
// for both hashes, including every escaped name and floating point digit.
class Parser {
    Text rest;
    char take() {
        require(!rest.empty(), "short JSON");
        const char c = rest.front();
        rest.remove_prefix(1);
        return c;
    }
    bool eat(char c) {
        if (!rest.starts_with(c)) return false;
        rest.remove_prefix(1);
        return true;
    }
    uint32_t hex4() {
        uint32_t n = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = take();
            require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "bad unicode escape");
            n = n * 16 + (c <= '9' ? c - '0' : c - 'a' + 10);
        }
        return n;
    }
    std::string string() {
        require(eat('"'), "expected quoted key");
        // Fast path for unescaped printable ASCII strings (99.99% of keys/values).
        const char* p = rest.data();
        const size_t n = rest.size();
        size_t i = 0;
        for (; i < n; ++i) {
            const unsigned char uc = static_cast<unsigned char>(p[i]);
            if (uc == '"') {
                std::string s(p, i);
                rest.remove_prefix(i + 1);
                return s;
            }
            if (uc == '\\') break;
            require(uc >= 32 && uc < 127, "noncanonical character");
        }
        std::string s(p, i);
        rest.remove_prefix(i);
        while (!eat('"')) {
            char c = take();
            const unsigned char uc = static_cast<unsigned char>(c);
            require(uc >= 32 && uc < 127, "noncanonical character");
            if (c != '\\') { s += c; continue; }
            c = take();
            constexpr Text escapes = "\"\\bfnrt";
            const auto pos = escapes.find(c);
            if (pos != Text::npos) { s += "\"\\\b\f\n\r\t"[pos]; continue; }
            require(c == 'u', "bad JSON escape");
            uint32_t u = hex4();
            if (u < 128) {
                require((u < 32 || u == 127) && u != 8 && u != 9 && u != 10 && u != 12 && u != 13,
                        "noncanonical escape");
                s += char(u);
                continue;
            }
            if (u >= 0xd800 && u < 0xdc00) {
                require(eat('\\') && eat('u'), "missing surrogate");
                const auto lo = hex4();
                require(lo >= 0xdc00 && lo < 0xe000, "invalid surrogate");
                u = 0x10000 + ((u - 0xd800) << 10) + lo - 0xdc00;
            } else require(u < 0xdc00 || u >= 0xe000, "lone surrogate");
            // UTF-8 lexical order equals code point order for scalar values.
            if (u >= 0x10000) s += char(0xf0 | (u >> 18));
            if (u >= 0x800) s += char((u >= 0x10000 ? 0x80 : 0xe0) | ((u >> 12) & 63));
            s += char((u >= 0x800 ? 0x80 : 0xc0) | ((u >> 6) & 63));
            s += char(0x80 | (u & 63));
        }
        return s;
    }
    static void scalar(const Json& j) {
        Text t = j.raw;
        if (t == "null" || t == "true" || t == "false") return;
        if (t.find_first_of("e.") == Text::npos) {
            if (t == "0") return;
            if (t.starts_with('-')) t.remove_prefix(1);
            require(!t.empty() && t.front() != '0' && t.find_first_not_of("0123456789") == Text::npos,
                    "invalid integer");
            return;
        }
        const double x = j.number<double>();
        require(std::isfinite(x), "nonfinite JSON");
        char buf[64];
        const double a = std::abs(x);
        const bool fixed = !a || (a >= 1e-4 && a < 1e16);
        auto r = std::to_chars(buf, buf + sizeof(buf), x,
                               fixed ? std::chars_format::fixed : std::chars_format::scientific);
        require(r.ec == std::errc{}, "float conversion");
        std::string repr(buf, r.ptr);
        if (fixed && repr.find('.') == std::string::npos) repr += ".0";
        require(t == repr, "noncanonical float");
    }
    Json parse(unsigned depth) {
        require(depth <= 128 && !rest.empty(), "invalid JSON depth or truncation");
        Json j;
        const Text start = rest;
        if (eat('{')) {
            if (!eat('}')) {
                do {
                    auto key = string();
                    require(j.object.empty() || j.object.back().first < key, "duplicate or unsorted key");
                    require(eat(':'), "expected colon");
                    j.object.emplace_back(std::move(key), parse(depth + 1));
                } while (eat(','));
                require(eat('}'), "unterminated object");
            }
        } else if (eat('[')) {
            if (!eat(']')) {
                do { j.items.push_back(parse(depth + 1)); } while (eat(','));
                require(eat(']'), "unterminated array");
            }
        } else if (rest.front() == '"') {
            j.value = string();
        } else {
            j.raw = rest.substr(0, rest.find_first_of(",]}"));
            scalar(j);
            rest.remove_prefix(j.raw.size());
            return j;
        }
        j.raw = start.substr(0, start.size() - rest.size());
        return j;
    }
public:
    explicit Parser(Text padded) : rest(padded) {}
    Json header() {
        Json j = parse(0);
        require(rest.find_first_not_of(' ') == Text::npos, "invalid JSON padding");
        return j;
    }
};
} // namespace hdlab::fitq10::detail
