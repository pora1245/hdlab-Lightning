// Host reference only. No device functions or driver/runtime dependencies.
#include "fitq10_codes.hpp"
#include "fitq10_io.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>

namespace fitq {
using Parts = std::map<Bytes, Bytes, Order>;
using Payload = std::map<Bytes, Parts, Order>;

struct File {
    Json meta;
    Json tensors;
    Payload payload;
};
Bytes decode(const File& file, const Bytes& name);
File read_fitq(View file, View trusted = {}, const std::set<Bytes>* need = nullptr);

Bytes weights(const Json& hashes, const Json& tensors) {
    return sha256("{\"tensor_sha256\":" + hashes.dump() + ",\"tensors\":" + tensors.dump() + "}");
}

Bytes signature(Bytes text) {
    constexpr View marker = "\"signature\":\"";
    const auto at = text.find(marker);
    check(at != Bytes::npos && at == text.rfind(marker), "ambiguous signature");
    return sha256(text.replace(at + marker.size(), 64, 64, '0'));
}

Json quoted(const Bytes& digest) { return Json::parse("\"" + digest + "\""); }

// Write a fresh canonical file from part bytes and record attributes. The
// writer ignores any original part spans and rederives all integrity fields.
Bytes write_fitq(File file) {
    Json hashes;
    Bytes body;
    check(file.payload.size() == file.tensors.fields.size(), "tensor count");
    for (auto& [name, record] : file.tensors.fields) {
        Bytes contents;
        Json parts;
        for (const auto& [key, data] : file.payload.at(name)) {
            body.append((64 - body.size() % 64) % 64, '\0');
            parts[key] = Json::parse("[" + std::to_string(body.size()) + ","
                                     + std::to_string(data.size()) + "]");
            body += data;
            contents += data;
        }
        hashes[name] = quoted(sha256(contents));
        record["parts"] = parts;
    }
    file.meta["tensor_sha256"] = hashes;
    file.meta["weights_sha256"] = quoted(weights(hashes, file.tensors));
    file.meta["signature"] = quoted(Bytes(64, '0'));
    Json doc = Json::parse(R"({"format":"FITQ","version":1})");
    doc["meta"] = file.meta;
    doc["tensors"] = file.tensors;
    doc["meta"]["signature"] = quoted(signature(doc.dump()));
    Bytes header = doc.dump();
    header.append((64 - (16 + header.size()) % 64) % 64, ' ');
    Bytes data = "FITQ" + little(1, 4) + little(header.size(), 8) + header + body;
    read_fitq(data);
    return data;
}

File read_fitq(View file, View trusted, const std::set<Bytes>* need) {
    check(file.substr(0, 4) == "FITQ" && le(file, 4, 4) == 1, "prefix");
    const Size h = le(file, 8, 8);
    check(h <= file.size() - 16 && (16 + h) % 64 == 0, "header size");
    View text = file.substr(16, h);
    while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
    check(h - text.size() < 64, "excess padding");
    const Json header = Json::parse(text);
    check(header.fields.size() == 4 && header.at("format").str() == "FITQ"
          && header.at("version").integer() == 1, "header");
    File result{header.at("meta"), header.at("tensors"), {}};
    const auto& meta = result.meta;
    check(meta.at("partial").atom == "null" && meta.at("snapshot").str() == "1.0"
          && !meta.fields.contains("stats") && !meta.fields.contains("sizes")
          && result.tensors.type == '{', "snapshot");
    check(signature(Bytes(text)) == meta.at("signature").str(), "signature");
    const auto& hashes = meta.at("tensor_sha256");
    const auto digest = weights(hashes, result.tensors);
    check(digest == meta.at("weights_sha256").str() && (trusted.empty() || digest == trusted)
          && hashes.type == '{' && hashes.fields.size() == result.tensors.fields.size(), "weights");
    file.remove_prefix(16 + h);
    Size cursor = 0;
    for (const auto& [name, record] : result.tensors.fields) {
        const auto& parts = record.at("parts");
        check(parts.type == '{' && record.at("shape").type == '[' && record.at("layer").type == 'i'
              && record.at("role").type == '"' && record.at("kind").type == '"', "record");
        Bytes concatenated;
        auto& payload = result.payload[name];
        for (const auto& [key, span] : parts.fields) {
            check(span.items.size() == 2, "part");
            const Size start = span.items[0].integer(), size = span.items[1].integer();
            check(start <= file.size() && size <= file.size() - start && start >= cursor
                  && start - cursor == (64 - cursor % 64) % 64, "offset");
            check(file.substr(cursor, start - cursor).find_first_not_of('\0') == View::npos, "gap");
            concatenated += payload[key] = file.substr(start, size);
            cursor = start + size;
        }
        check(hashes.at(name).str() == sha256(concatenated), "tensor digest");
    }
    check(cursor == file.size(), "trailing bytes");
    // Optional records are opaque only after every offset and digest passed.
    if (need)
        for (const auto& name : *need) check(result.payload.contains(name), "missing tensor");
    for (const auto& [name, record] : result.tensors.fields) {
        const auto kind = record.at("kind").str();
        check(kind != "plain6" && kind != "int6row", "retired kind");
        for (const auto& d : record.at("shape").items) d.integer();
        if (!need || need->contains(name)) decode(result, name);
    }
    return result;
}

float half(View scales, Size row) {
    const unsigned bits = le(scales, row * 2, 2);
    const int exp = (bits >> 10) & 31;
    const int mant = bits & 1023;
    check(exp != 31 && (exp || mant), "invalid scale");
    return std::ldexp(float((bits & 32768 ? -1 : 1) * (mant + (exp ? 1024 : 0))),
                      exp ? exp - 25 : -24);
}

const Code& geometry(const Json& record) {
    const Bytes code = record.at("code").str();
    for (const auto& c : codes) {
        if (code != c.name) continue;
        const double unit = record.at("unit").number();
        check(unit > 0 && unit == double(float(unit)) && record.at("centre").number() == c.centre
              && record.at("L").integer() == Size(c.L) && record.at("V").integer() == 4
              && record.at("kS").integer() == Size(c.kS) && record.at("effort").type == '"',
              "invalid code geometry");
        return c;
    }
    throw std::invalid_argument("unknown code");
}

Size piece_bytes(const Code& c, unsigned count) {
    return 4 * ((count / 4 * c.kS + 31) / 32);
}

// One bit at a time, starting at the oldest bit of the window. Plane
// offsets are counted in words, and each fine lane has a separate byte.
Bytes ring(View& stream, const Code& c, unsigned count) {
    const unsigned stride = c.kS_c ? c.kS_c : c.kS;
    const unsigned bits = count / 4 * stride;
    const unsigned planes = (bits + 31) / 32;
    const Size bytes = piece_bytes(c, count);
    check(count && count <= 256 && count % 32 == 0 && bytes <= stream.size(), "ring");
    const View part = stream.substr(0, bytes);
    stream.remove_prefix(bytes);
    auto word = [&](unsigned i) { return std::uint32_t(le(part, 4 * i, 4)); };
    if (bits % 32) check((word(planes - 1) << (bits % 32)) == 0, "tail bits");
    Bytes q;
    for (unsigned t = 0; t < count / 4; ++t) {
        std::uint32_t x = 0;
        for (int j = c.L; j > 0; --j) {
            const auto bit = (bits + (t + 1) * stride - j) % bits;
            x = 2 * x + ((word(bit / 32) >> (31 - bit % 32)) & 1);
        }
        const auto phase = t % 4;
        if (!c.f_bits) {
            const auto r = x * K_T2[phase];
            q += little(r + MUL * (MASK & r), 4);
            continue;
        }
        const auto a = x * K0[phase], b = x * K1[phase];
        for (int lane = 0; lane < 4; ++lane) {
            const int shift = lane * 8;
            int coarse = ((a >> shift) & 15) + ((a >> (shift + 4)) & 15);
            if (c.L == 32) coarse += (b >> shift) & 15;
            unsigned fine = 0;
            for (int j = 0; j < c.f_bits; ++j) {
                unsigned bit = t * c.f_bits + j;
                if (c.f_bits == 3) {
                    const unsigned s = t % 8;
                    const unsigned spare = (s - 6) * 3 + j;
                    bit = (t / 8) * 24 + (s < 6 ? (s / 2) * 8 + (s % 2) * 3 + j
                                                 : (spare / 2) * 8 + 6 + spare % 2);
                }
                const auto v = word(planes + bit / 8);
                fine |= ((v >> (shift + bit % 8)) & 1) << j;
            }
            q += char(c.sc * coarse + c.delta * fine);
        }
    }
    return q;
}

void block(Size n, Size b) {
    check(n && std::has_single_bit(b) && n % b == 0, "block");
}

Bytes signs(View raw, Size n) {
    check(raw.size() == 4 * (n / 32 + (n % 32 != 0)), "sign length");
    Bytes out;
    for (Size j = 0; j < raw.size() * 8; ++j) {
        const int bit = (std::uint8_t(raw[j / 8]) >> (j % 8)) & 1;
        if (j < n) out += bit ? char(-1) : char(1);
        else check(!bit, "sign padding");
    }
    return out;
}

// In-place normalized butterfly, then diagonal signs. Use on rows for U
// and on strided columns for V^T. All intermediate elements remain FP64.
void rotate(double* values, Size stride, Size width, Size b, View sign) {
    const double divisor = std::sqrt(double(b));
    for (Size start = 0; start < width; start += b) {
        for (Size step = 1; step < b; step *= 2)
            for (Size j = start; j < start + b; ++j) {
                if (j & step) continue;
                const double x = values[j * stride], y = values[(j + step) * stride];
                values[j * stride] = x + y;
                values[(j + step) * stride] = x - y;
            }
        for (Size j = start; j < start + b; ++j)
            // The direct sum starts at positive zero, before applying signs.
            values[j * stride] = (0.0 + values[j * stride]) / (sign[j] == 1 ? divisor : -divisor);
    }
}

Bytes decode(const File& file, const Bytes& name) {
    const auto& r = file.tensors.at(name);
    const auto& p = file.payload.at(name);
    const auto& shape = r.at("shape").items;
    const auto kind = r.at("kind").str();
    if (r.at("role").str() == "experts" && (name.ends_with(".gate_up") || name.ends_with(".down")))
        check(!file.meta.at("names").fields.empty(), "expert names");
    if (kind == "exact") {
        static const std::map<Bytes, Size> widths{
            {"BOOL",1},{"I8",1},{"U8",1},{"I16",2},{"U16",2},{"I32",4},{"U32",4},
            {"I64",8},{"U64",8},{"F16",2},{"BF16",2},{"F32",4},{"F64",8},{"F8_E4M3",1},{"F8_E5M2",1}};
        Size size = widths.at(r.at("dtype").str());
        for (const auto& d : shape) size = product(size, d.integer());
        check(p.size() == 1 && r.fields.size() == 6 && p.at("data").size() == size, "exact");
        return p.at("data");
    }
    const Size n = shape.at(0).integer();
    if (kind == "signs") {
        check(shape.size() == 1 && r.at("n").integer() == n && p.size() == 1
              && r.fields.size() == 7, "signs");
        block(n, r.at("block").integer());
        return signs(p.at("bits"), n);
    }

    const Size k = shape.at(1).integer(), count = product(n, k);
    const bool matrix = kind == "packed" || kind == "plain8";
    const bool packed = kind == "packed" || kind == "packedrow";
    const Size ri = matrix ? r.at("rot_in").integer() : 1;
    const Size ro = matrix ? r.at("rot_out").integer() : 1;
    check(shape.size() == 2 && (matrix || packed || kind == "int8row")
          && (!matrix || (n % 16 == 0 && k % 16 == 0))
          && p.size() == (ro > 1 ? 3u : 2u)
          && r.fields.size() == 5u + 3u * matrix + 7u * packed, "matrix fields");
    block(n, ro);
    block(k, ri);
    const View scales = p.at(matrix ? "s_row" : "scale");
    check(scales.size() == product(n, 2), "scales");
    Bytes q;
    float centre = 128, unit = 1;
    if (packed) {
        const auto& c = geometry(r);
        centre = float(c.centre);
        unit = float(r.at("unit").number());
        View stream = p.at("streams");
        if (matrix) {
            check(stream.size() == product(count / 256, piece_bytes(c, 256)), "tile size");
            q.resize(count);
            for (Size row = 0; row < n; row += 16)
                for (Size col = 0; col < k; col += 16) {
                    const Bytes tile = ring(stream, c, 256);
                    for (int i = 0; i < 16; ++i)
                        q.replace((row + i) * k + col, 16, tile, i * 16, 16);
                }
        } else {
            const Size row_bytes = product(k / 256, piece_bytes(c, 256)) + piece_bytes(c, k % 256);
            check(k % 32 == 0 && stream.size() == product(n, row_bytes), "row size");
            for (Size row = 0; row < n; ++row)
                for (Size j = 0; j < k; j += 256)
                    q += ring(stream, c, std::min<Size>(k - j, 256));
        }
    } else {
        q = p.at("u8");
        check(q.size() == count, "u8 size");
    }
    std::vector<double> w(count);
    for (Size j = 0; j < count; ++j) {
        const float unscaled = (float(std::uint8_t(q[j])) - centre) * unit;
        w[j] = unscaled * half(scales, j / k);
    }
    if (ri > 1) {
        const auto key = r.at("sign_in").str();
        const auto& s = file.tensors.at(key);
        check(s.at("kind").str() == "signs" && s.at("n").integer() == k
              && s.at("block").integer() == ri, "sign reference");
        const auto in = decode(file, key);
        for (Size i = 0; i < n; ++i) rotate(w.data() + k * i, 1, k, ri, in);
    } else if (matrix) check(r.at("sign_in").atom == "null", "unexpected sign reference");
    if (ro > 1) {
        const auto out = signs(p.at("out_signs"), n);
        for (Size i = 0; i < k; ++i) rotate(w.data() + i, k, n, ro, out);
    }
    for (const auto value : w) q += little(std::bit_cast<std::uint32_t>(float(value)), 4);
    return q;
}

Bytes answers(const File& file) {
    Bytes output;
    for (const auto& [name, record] : file.tensors.fields) output += decode(file, name);
    return output;
}

Bytes load(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(Bytes("cannot open ") + path);
    return {std::istreambuf_iterator<char>(in), {}};
}

void self_test() {
    check(sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
          && sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256");
    const File sample{Json::parse(R"({"partial":null,"snapshot":"1.0"})"),
        Json::parse(R"({"x":{"kind":"int8row","layer":-1,"role":"table","shape":[1,2]}})"),
        {{"x", {{"u8", little(0xff00, 2)}, {"scale", little(0x3c00, 2)}}}}};
    const auto file = write_fitq(sample);
    const auto parsed = read_fitq(file);
    check(write_fitq(parsed) == file && answers(parsed) ==
          little(0xff00, 2) + little(0xc3000000, 4) + little(0x42fe0000, 4), "int8 test");
    for (const auto& c : codes) {
        const Bytes zeros(piece_bytes(c, 256), 0);
        View view = zeros;
        check(ring(view, c, 256) == Bytes(256, 0) && view.empty(), "zero stream");
    }
}
} // namespace fitq

int main(int argc, char** argv) {
    using namespace fitq;
    try {
        self_test();
        if (argc == 3 && View(argv[1]) != "--reject") {
            const auto data = load(argv[1]);
            const auto file = read_fitq(data);
            check(write_fitq(file) == data, "writer byte mismatch");
            const auto expected = load(argv[2]);
            Size at = 0;
            for (const auto& [name, record] : file.tensors.fields) {
                const Bytes result = decode(file, name);
                if (View(expected).substr(at, result.size()) != result) {
                    const auto diff = std::mismatch(result.begin(), result.end(), expected.begin() + at,
                                                    expected.end()).first - result.begin();
                    throw std::runtime_error(name + " mismatch at byte " + std::to_string(diff));
                }
                at += result.size();
            }
            check(at == expected.size(), "unexpected answer length");
        } else if (argc >= 3 && View(argv[1]) == "--reject") {
            for (int i = 2; i < argc; ++i) {
                const auto data = load(argv[i]);
                try {
                    read_fitq(data);
                } catch (const std::logic_error&) {
                    continue;
                }
                throw std::runtime_error(Bytes("unexpected acceptance of ") + argv[i]);
            }
        } else check(argc == 1, "usage: fitq10_ref [file.fitq expected.bin | --reject bad ...]");
        std::cout << "FITQ C++ PASS";
        if (argc > 1) std::cout << " " << argv[1];
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "FITQ C++ FAIL " << error.what() << '\n';
        return 1;
    }
}
