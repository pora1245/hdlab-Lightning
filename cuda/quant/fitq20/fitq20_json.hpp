// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hdlab::fitq20::detail {

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Json {
    enum class Kind : uint8_t { Null, Bool, Int, Float, String, Array, Object };
    Kind kind{Kind::Null};
    std::string_view raw;
    std::string str;
    bool boolean{};
    int64_t i64{};
    uint64_t u64{};
    bool is_unsigned{};
    double f64{};
    std::vector<std::pair<std::string, Json>> object;
    std::vector<Json> items;

    bool is_null() const noexcept { return kind == Kind::Null; }
    bool is_bool() const noexcept { return kind == Kind::Bool; }
    bool is_int() const noexcept { return kind == Kind::Int; }
    bool is_number() const noexcept { return kind == Kind::Int || kind == Kind::Float; }
    bool is_string() const noexcept { return kind == Kind::String; }
    bool is_array() const noexcept { return kind == Kind::Array; }
    bool is_object() const noexcept { return kind == Kind::Object; }

    double as_double() const {
        require(is_number(), "expected JSON number");
        if (kind == Kind::Float) return f64;
        return is_unsigned ? static_cast<double>(u64) : static_cast<double>(i64);
    }
    int64_t as_i64() const {
        require(kind == Kind::Int && !is_unsigned, "expected signed JSON integer");
        return i64;
    }
    uint64_t as_u64() const {
        require(kind == Kind::Int, "expected non-negative JSON integer");
        if (is_unsigned) return u64;
        require(i64 >= 0, "expected non-negative JSON integer");
        return static_cast<uint64_t>(i64);
    }

    const Json* find(std::string_view key) const {
        require(kind == Kind::Object, "expected JSON object");
        if (object.size() <= 8) {
            for (const auto& [k, v] : object)
                if (k == key) return &v;
            return nullptr;
        }
        auto it = std::lower_bound(object.begin(), object.end(), key,
            [](const auto& kv, std::string_view k) { return kv.first < k; });
        return (it != object.end() && it->first == key) ? &it->second : nullptr;
    }

    const Json& at(std::string_view key) const {
        const Json* p = find(key);
        if (!p) throw std::runtime_error("missing required JSON key: " + std::string(key));
        return *p;
    }
};

class CanonicalJsonParser {
    std::string_view rest_;

    char take() {
        require(!rest_.empty(), "truncated JSON");
        const char c = rest_.front();
        rest_.remove_prefix(1);
        return c;
    }
    bool eat(char c) {
        if (rest_.empty() || rest_.front() != c) return false;
        rest_.remove_prefix(1);
        return true;
    }
    uint32_t hex4() {
        uint32_t n = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = take();
            require((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'), "bad lowercase unicode escape");
            n = (n << 4) | static_cast<uint32_t>(c <= '9' ? c - '0' : c - 'a' + 10);
        }
        return n;
    }
    std::string parse_string() {
        require(eat('"'), "expected quoted string");
        const char* p = rest_.data();
        const size_t n = rest_.size();
        size_t i = 0;
        for (; i < n; ++i) {
            const unsigned char uc = static_cast<unsigned char>(p[i]);
            if (uc == '"') {
                std::string s(p, i);
                rest_.remove_prefix(i + 1);
                return s;
            }
            if (uc == '\\') break;
            require(uc >= 32 && uc < 127, "non-ASCII or control byte in canonical JSON");
        }
        std::string s(p, i);
        rest_.remove_prefix(i);
        while (!eat('"')) {
            char c = take();
            const unsigned char uc = static_cast<unsigned char>(c);
            require(uc >= 32 && uc < 127, "non-ASCII or control byte in canonical JSON");
            if (c != '\\') { s.push_back(c); continue; }
            c = take();
            constexpr std::string_view kEsc = "\"\\bfnrt";
            const size_t pos = kEsc.find(c);
            if (pos != std::string_view::npos) { s.push_back("\"\\\b\f\n\r\t"[pos]); continue; }
            require(c == 'u', "bad JSON escape");
            uint32_t u = hex4();
            if (u < 128u) {
                require((u < 32u || u == 127u) && u != 8u && u != 9u && u != 10u && u != 12u && u != 13u,
                        "noncanonical ASCII unicode escape");
                s.push_back(static_cast<char>(u));
                continue;
            }
            if (u >= 0xd800u && u < 0xdc00u) {
                require(eat('\\') && eat('u'), "missing low surrogate");
                const uint32_t lo = hex4();
                require(lo >= 0xdc00u && lo < 0xe000u, "invalid low surrogate");
                u = 0x10000u + ((u - 0xd800u) << 10) + (lo - 0xdc00u);
            } else {
                require(u < 0xdc00u || u >= 0xe000u, "lone surrogate");
            }
            if (u >= 0x10000u) s.push_back(static_cast<char>(0xf0u | (u >> 18)));
            if (u >= 0x800u)   s.push_back(static_cast<char>((u >= 0x10000u ? 0x80u : 0xe0u) | ((u >> 12) & 63u)));
            s.push_back(static_cast<char>((u >= 0x800u ? 0x80u : 0xc0u) | ((u >> 6) & 63u)));
            s.push_back(static_cast<char>(0x80u | (u & 63u)));
        }
        return s;
    }

    Json parse_val(unsigned depth) {
        require(depth <= 128u && !rest_.empty(), "JSON depth limit or truncation");
        Json j;
        const std::string_view start = rest_;
        if (eat('{')) {
            j.kind = Json::Kind::Object;
            if (!eat('}')) {
                do {
                    std::string k = parse_string();
                    require(j.object.empty() || j.object.back().first < k, "duplicate or unsorted canonical JSON key");
                    require(eat(':'), "expected colon");
                    j.object.emplace_back(std::move(k), parse_val(depth + 1u));
                } while (eat(','));
                require(eat('}'), "unterminated object");
            }
        } else if (eat('[')) {
            j.kind = Json::Kind::Array;
            if (!eat(']')) {
                do { j.items.push_back(parse_val(depth + 1u)); } while (eat(','));
                require(eat(']'), "unterminated array");
            }
        } else if (rest_.front() == '"') {
            j.kind = Json::Kind::String;
            j.str = parse_string();
        } else {
            const size_t end = rest_.find_first_of(",]}");
            j.raw = rest_.substr(0, end);
            require(!j.raw.empty(), "empty JSON scalar");
            rest_.remove_prefix(j.raw.size());
            if (j.raw == "null") {
                j.kind = Json::Kind::Null;
            } else if (j.raw == "true" || j.raw == "false") {
                j.kind = Json::Kind::Bool;
                j.boolean = (j.raw == "true");
            } else if (j.raw.find_first_of(".eE") == std::string_view::npos) {
                j.kind = Json::Kind::Int;
                std::string_view digits = j.raw;
                if (digits != "0") {
                    if (digits.starts_with('-')) digits.remove_prefix(1);
                    require(!digits.empty() && digits.front() != '0' &&
                            digits.find_first_not_of("0123456789") == std::string_view::npos,
                            "invalid integer token");
                }
                if (j.raw.starts_with('-')) {
                    auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.i64);
                    require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size(), "i64 overflow");
                } else {
                    auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.u64);
                    require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size(), "u64 overflow");
                    if (j.u64 <= static_cast<uint64_t>(INT64_MAX)) {
                        j.i64 = static_cast<int64_t>(j.u64);
                        j.is_unsigned = false;
                    } else {
                        j.is_unsigned = true;
                    }
                }
            } else {
                j.kind = Json::Kind::Float;
                auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.f64);
                require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size() && std::isfinite(j.f64),
                        "invalid or nonfinite JSON float");
            }
            return j;
        }
        j.raw = start.substr(0, start.size() - rest_.size());
        return j;
    }

public:
    explicit CanonicalJsonParser(std::string_view text) : rest_(text) {}
    Json parse_exact() {
        Json j = parse_val(0);
        require(rest_.empty(), "trailing bytes after canonical JSON");
        return j;
    }
};

inline void append_canonical_string(std::string& out, std::string_view s) {
    out.push_back('"');
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = p[i];
        if (c == '"')       { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\b') { out += "\\b"; ++i; }
        else if (c == '\f') { out += "\\f"; ++i; }
        else if (c == '\n') { out += "\\n"; ++i; }
        else if (c == '\r') { out += "\\r"; ++i; }
        else if (c == '\t') { out += "\\t"; ++i; }
        else if (c < 0x20u || c == 0x7fu) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
            out += buf;
            ++i;
        } else if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else {
            uint32_t cp = 0;
            if ((c & 0xe0u) == 0xc0u && i + 1 < n) {
                cp = ((c & 0x1fu) << 6) | (p[i + 1] & 0x3fu);
                i += 2;
            } else if ((c & 0xf0u) == 0xe0u && i + 2 < n) {
                cp = ((c & 0x0fu) << 12) | ((p[i + 1] & 0x3fu) << 6) | (p[i + 2] & 0x3fu);
                i += 3;
            } else if ((c & 0xf8u) == 0xf0u && i + 3 < n) {
                cp = ((c & 0x07u) << 18) | ((p[i + 1] & 0x3fu) << 12) |
                     ((p[i + 2] & 0x3fu) << 6) | (p[i + 3] & 0x3fu);
                i += 4;
            } else {
                require(false, "invalid UTF-8 in canonical string");
            }
            char buf[16];
            if (cp <= 0xFFFFu) {
                std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
            } else {
                cp -= 0x10000u;
                const uint32_t hi = 0xD800u + (cp >> 10);
                const uint32_t lo = 0xDC00u + (cp & 0x3FFu);
                std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", hi, lo);
            }
            out += buf;
        }
    }
    out.push_back('"');
}

inline void append_canonical_value(std::string& out, const Json& j) {
    switch (j.kind) {
    case Json::Kind::Null:   out += "null"; break;
    case Json::Kind::Bool:   out += j.boolean ? "true" : "false"; break;
    case Json::Kind::Int:    out.append(j.raw.data(), j.raw.size()); break;
    case Json::Kind::Float:  out.append(j.raw.data(), j.raw.size()); break;
    case Json::Kind::String: append_canonical_string(out, j.str); break;
    case Json::Kind::Array:
        out.push_back('[');
        for (size_t i = 0; i < j.items.size(); ++i) {
            if (i) out.push_back(',');
            append_canonical_value(out, j.items[i]);
        }
        out.push_back(']');
        break;
    case Json::Kind::Object:
        out.push_back('{');
        for (size_t i = 0; i < j.object.size(); ++i) {
            if (i) out.push_back(',');
            append_canonical_string(out, j.object[i].first);
            out.push_back(':');
            append_canonical_value(out, j.object[i].second);
        }
        out.push_back('}');
        break;
    }
}

class RelaxedJsonParser {
    std::string_view s_;

    void skip_ws() {
        while (!s_.empty()) {
            const char c = s_.front();
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') s_.remove_prefix(1);
            else break;
        }
    }
    bool eat(char c) {
        skip_ws();
        if (s_.empty() || s_.front() != c) return false;
        s_.remove_prefix(1);
        return true;
    }
    std::string parse_string() {
        skip_ws();
        require(!s_.empty() && s_.front() == '"', "safetensors header: expected string");
        s_.remove_prefix(1);
        std::string out;
        while (!s_.empty()) {
            char c = s_.front();
            s_.remove_prefix(1);
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            require(!s_.empty(), "safetensors header: truncated escape");
            char e = s_.front();
            s_.remove_prefix(1);
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'b') out.push_back('\b');
            else if (e == 'f') out.push_back('\f');
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u') {
                require(s_.size() >= 4, "safetensors header: bad unicode escape");
                uint32_t cp = 0;
                auto r = std::from_chars(s_.data(), s_.data() + 4, cp, 16);
                require(r.ec == std::errc{} && r.ptr == s_.data() + 4, "safetensors header: bad hex");
                s_.remove_prefix(4);
                if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                else if (cp < 0x800u) {
                    out.push_back(static_cast<char>(0xc0u | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                } else {
                    out.push_back(static_cast<char>(0xe0u | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3fu)));
                    out.push_back(static_cast<char>(0x80u | (cp & 0x3fu)));
                }
            } else {
                require(false, "safetensors header: invalid escape");
            }
        }
        require(false, "safetensors header: unterminated string");
        return out;
    }
    Json parse_val(unsigned depth) {
        require(depth <= 64u, "safetensors header: depth limit");
        skip_ws();
        require(!s_.empty(), "safetensors header: unexpected end");
        Json j;
        if (s_.front() == '{') {
            s_.remove_prefix(1);
            j.kind = Json::Kind::Object;
            if (!eat('}')) {
                do {
                    std::string k = parse_string();
                    require(eat(':'), "safetensors header: expected colon");
                    j.object.emplace_back(std::move(k), parse_val(depth + 1u));
                } while (eat(','));
                require(eat('}'), "safetensors header: expected }");
            }
            std::sort(j.object.begin(), j.object.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 1; i < j.object.size(); ++i)
                require(j.object[i - 1].first != j.object[i].first, "safetensors header: duplicate key");
            return j;
        }
        if (s_.front() == '[') {
            s_.remove_prefix(1);
            j.kind = Json::Kind::Array;
            if (!eat(']')) {
                do { j.items.push_back(parse_val(depth + 1u)); } while (eat(','));
                require(eat(']'), "safetensors header: expected ]");
            }
            return j;
        }
        if (s_.front() == '"') {
            j.kind = Json::Kind::String;
            j.str = parse_string();
            return j;
        }
        const size_t end = s_.find_first_of(",]} \t\r\n");
        j.raw = s_.substr(0, end);
        s_.remove_prefix(j.raw.size());
        if (j.raw == "null") { j.kind = Json::Kind::Null; }
        else if (j.raw == "true" || j.raw == "false") { j.kind = Json::Kind::Bool; j.boolean = (j.raw == "true"); }
        else if (j.raw.find_first_of(".eE") == std::string_view::npos) {
            j.kind = Json::Kind::Int;
            if (j.raw.starts_with('-')) {
                auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.i64);
                require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size(), "safetensors header: bad int");
            } else {
                auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.u64);
                require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size(), "safetensors header: bad uint");
                if (j.u64 <= static_cast<uint64_t>(INT64_MAX)) j.i64 = static_cast<int64_t>(j.u64);
                else j.is_unsigned = true;
            }
        } else {
            j.kind = Json::Kind::Float;
            auto r = std::from_chars(j.raw.data(), j.raw.data() + j.raw.size(), j.f64);
            require(r.ec == std::errc{} && r.ptr == j.raw.data() + j.raw.size(), "safetensors header: bad float");
        }
        return j;
    }
public:
    explicit RelaxedJsonParser(std::string_view text) : s_(text) {}
    Json parse_header() {
        Json j = parse_val(0);
        require(s_.find_first_not_of(" \t\r\n") == std::string_view::npos, "safetensors header: invalid trailing bytes");
        return j;
    }
};

} // namespace hdlab::fitq20::detail
