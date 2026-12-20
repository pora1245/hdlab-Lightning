#pragma once
// Standard-library-only helpers for small in-memory FITQ fixtures.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fitq {
using Bytes = std::string;
using View = std::string_view;
using Size = std::uint64_t;

inline void check(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}

inline Size product(Size n, Size m) {
    check(!m || n <= UINT64_MAX / m, "size overflow");
    return n * m;
}

inline Size le(View bytes, Size at, unsigned n) {
    check(at <= bytes.size() && n <= bytes.size() - at && n <= 8, "truncated integer");
    Size v = 0;
    for (unsigned i = 0; i < n; ++i) v |= Size(std::uint8_t(bytes[at + i])) << (8 * i);
    return v;
}

inline Bytes little(Size value, unsigned n) {
    Bytes data;
    for (unsigned i = 0; i < n; ++i) data += char(value >> (8 * i));
    return data;
}

// SHA-256, FIPS 180-4. Tested against published answers and Python hashlib.
inline Bytes sha256(Bytes bytes) {
    using U = std::uint32_t;
    constexpr U k[] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::array<U, 8> hash{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                          0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const Size length = bytes.size() * 8;
    bytes += char(0x80);
    while (bytes.size() % 64 != 56) bytes += '\0';
    for (int i = 7; i >= 0; --i) bytes += char(length >> (8 * i));
    using std::rotr;
    for (Size start = 0; start < bytes.size(); start += 64) {
        U w[64]{};
        for (int i = 0; i < 64; ++i)
            w[i / 4] = (w[i / 4] << 8) | std::uint8_t(bytes[start + i]);
        auto [a,b,c,d,e,f,g,h] = hash;
        for (int i = 0; i < 64; ++i) {
            if (i >= 16) {
                const U x = w[i-15], y = w[i-2];
                w[i] = w[i-16] + (rotr(x,7) ^ rotr(x,18) ^ (x >> 3)) + w[i-7]
                     + (rotr(y,17) ^ rotr(y,19) ^ (y >> 10));
            }
            const U t = h + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25))
                      + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const U m = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & b) ^ (b & c) ^ (a & c));
            h = g; g = f; f = e; e = d + t;
            d = c; c = b; b = a; a = t + m;
        }
        const U block[] = {a,b,c,d,e,f,g,h};
        for (int i = 0; i < 8; ++i) hash[i] += block[i];
    }
    Bytes out;
    for (U x : hash)
        for (int i = 28; i >= 0; i -= 4) out += "0123456789abcdef"[(x >> i) & 15];
    return out;
}

// Keys stay ASCII escaped to retain exact stored texts. Compare by Unicode
// scalar value, including surrogate pairs whose escape order differs.
inline std::u32string codepoints(View key) {
    std::u32string result;
    for (Size i = 0; i < key.size(); ++i) {
        char32_t c = key[i];
        if (c == '\\') {
            check(++i < key.size(), "short escape");
            if (key[i] == 'u') {
                c = 0;
                for (int j = 0; j < 4; ++j) {
                    const Size digit = View("0123456789abcdef").find(key.at(++i));
                    check(digit < 16, "bad unicode escape");
                    c = c * 16 + digit;
                }
                check((c < 32 && !(c >= 8 && c <= 13 && c != 11)) || c >= 127,
                      "noncanonical escape");
                if (c >= 0xdc00 && c <= 0xdfff && !result.empty()
                    && result.back() >= 0xd800 && result.back() <= 0xdbff) {
                    c = 0x10000 + ((result.back() - 0xd800) << 10) + c - 0xdc00;
                    result.pop_back();
                }
            } else {
                const Size index = View("\"\\bfnrt").find(key[i]);
                check(index != View::npos, "bad short escape");
                c = "\"\\\b\f\n\r\t"[index];
            }
        } else check(c >= 32 && c <= 126 && c != '"', "invalid string");
        result += c;
    }
    return result;
}

struct Order {
    bool operator()(const Bytes& a, const Bytes& b) const {
        if (a.find('\\') == Bytes::npos && b.find('\\') == Bytes::npos) return a < b;
        return codepoints(a) < codepoints(b);
    }
};

inline Bytes decimal(double x) {
    check(std::isfinite(x), "nonfinite number");
    char buf[64];
    auto end = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific).ptr;
    const Bytes sci(buf, end);
    const int power = std::stoi(sci.substr(sci.find('e') + 1));
    if (power < -4 || power >= 16) return sci;
    // Python emits the shortest significant digits even for integral doubles.
    Bytes digits = sci.substr(0, sci.find('e'));
    const Bytes sign = std::signbit(x) ? "-" : "";
    digits.erase(0, sign.size());
    std::erase(digits, '.');
    if (power < 0) return sign + "0." + Bytes(-1 - power, '0') + digits;
    if (Size(power + 1) >= digits.size())
        return sign + digits + Bytes(power + 1 - digits.size(), '0') + ".0";
    return sign + digits.insert(power + 1, ".");
}

struct Json {
    char type = '{';
    Bytes atom;
    std::map<Bytes, Json, Order> fields;
    std::vector<Json> items;

    const Json& at(const Bytes& key) const { return fields.at(key); }
    Json& operator[](const Bytes& key) {
        check(type == '{', "object required");
        return fields[key];
    }
    Bytes str() const {
        check(type == '"', "string required");
        return atom.substr(1, atom.size() - 2);
    }
    Size integer() const {
        Size u{};
        auto r = std::from_chars(atom.data(), atom.data() + atom.size(), u);
        check(type == 'i' && r.ec == std::errc{} && r.ptr == atom.data() + atom.size(),
              "unsigned integer required");
        return u;
    }
    double number() const {
        double x{};
        auto r = std::from_chars(atom.data(), atom.data() + atom.size(), x);
        check((type == 'i' || type == 'f') && r.ec == std::errc{}
              && r.ptr == atom.data() + atom.size(), "number required");
        return x;
    }
    Bytes dump() const {
        if (type != '{' && type != '[') return atom;
        Bytes result(1, type);
        for (const auto& [key, value] : fields) result += "\"" + key + "\":" + value.dump() + ",";
        for (const auto& item : items) result += item.dump() + ",";
        if (result.size() > 1) result.pop_back();
        return result + (type == '{' ? '}' : ']');
    }
    static Json parse(View input) {
        Size pos = 0;
        Json value = next(input, pos, 0);
        check(pos == input.size() && value.dump() == input, "noncanonical header");
        return value;
    }

private:
    static Json next(View s, Size& i, int depth) {
        check(depth < 128, "excessive nesting");
        Json v;
        const Size first = i;
        v.type = s.at(i++);
        if (v.type == '{' || v.type == '[') {
            const char end = v.type == '{' ? '}' : ']';
            if (s.at(i) != end) {
                for (;;) {
                    if (v.type == '{') {
                        const auto key = next(s, i, depth + 1).str();
                        check(s.at(i++) == ':' && !v.fields.contains(key), "invalid or duplicate key");
                        v[key] = next(s, i, depth + 1);
                    } else v.items.push_back(next(s, i, depth + 1));
                    if (s.at(i) != ',') break;
                    ++i;
                }
            }
            check(s.at(i++) == end, "missing terminator");
        } else if (v.type == '"') {
            while (s.at(i) != '"') {
                if (s[i] == '\\') ++i;
                ++i;
            }
            v.atom = s.substr(first, ++i - first);
            codepoints(v.str());
        } else {
            while (i < s.size() && View(",]}").find(s[i]) == View::npos) ++i;
            v.atom = s.substr(first, i - first);
            if (v.atom == "null" || v.atom == "true" || v.atom == "false") return v;
            if (v.atom.find_first_of(".eE") != Bytes::npos) {
                v.type = 'f';
                check(decimal(v.number()) == v.atom, "noncanonical float");
            } else {
                v.type = 'i';
                const View digits = View(v.atom).substr(v.atom[0] == '-');
                check(!digits.empty() && digits.find_first_not_of("0123456789") == View::npos
                      && (digits.front() != '0' || v.atom == "0"), "bad integer");
            }
        }
        return v;
    }
};
} // namespace fitq
