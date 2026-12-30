#pragma once
#include "quant/fitq20/fitq20_sha256.hpp"
#include "models/deepseek_v41_flash/dsv41_fitq20.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <map>
namespace hdlab::dsv41::test {
using namespace std;
namespace fs = std::filesystem;
// Construct a canonical, fully checksummed FITQ v2 shard, including real
// K-major streams, to exercise Container::open and payload verification.
using Object = map<string,string>;
string quote(string s) { return "\"" + s + "\""; }
string json(const Object& obj) {
    string s = "{";
    for (auto& [k,v] : obj) {
        if (s.size() > 1) s += ",";
        s += quote(k) + ":" + v;
    }
    return s + "}";
}
struct Fixture {
    Object header, tensors, hashes;
    string bytes;
    void add(string name, string kind, int n, int k, fitq20::Code code = fitq20::Code::fq2,
             int rotation = 1) {
        const string shape = "[" + to_string(n) + "," + to_string(k) + "]";
        Object desc{{"kind",quote(kind)}, {"layer","0"}, {"role",quote("test")}, {"shape",shape}, {"shard","0"}};
        Object parts;
        string payload;
        auto part = [&](string key, string dtype, string dims, string data) {
            const string id = name + "." + key;
            bytes.resize((bytes.size()+255) / 256 * 256);
            auto begin = bytes.size();
            bytes += data;
            payload += data;
            header[id] = json({{"data_offsets", "[" + to_string(begin) + "," + to_string(bytes.size()) + "]"},
                               {"dtype",quote(dtype)}, {"shape",dims}});
            parts[key] = quote(id);
        };
        if (kind == "signs") {
            desc["shape"] = "[" + to_string(n) + "]";
            desc["n"] = to_string(n);
            desc["block"] = to_string(rotation == 1 ? 256 : rotation);
            part("bits","U32","[" + to_string(n/32) + "]",string(n/8,0));
        } else if (kind == "exact") {
            desc["dtype"] = quote("BF16");
            part("data","BF16",shape,string(n*k*2,0));
        } else if (kind == "int8row") {
            string scales(2*n,0);
            for (int i = 0; i < n; ++i) scales[2*i+1] = 0x3c;
            part("scale","F16","[" + to_string(n) + "]",scales);
            part("u8","U8",shape,string(n*k,char(129)));
        } else {
            desc["rot_in"] = desc["rot_out"] = to_string(rotation);
            desc["sign_in"] = "null";
            if (rotation > 1) {
                const string signs = "signs." + to_string(k);
                if (!tensors.contains(signs)) add(signs, "signs", k, 1, code, rotation);
                desc["sign_in"] = quote(signs);
            }
            if (name.ends_with("down_proj.weight")) {
                desc["rot_in"] = "256";
                desc["sign_in"] = quote("down.signs");
            }
            if (name.ends_with("gate_up_proj.weight")) desc["rot_out"] = "256";
            if (desc["rot_out"] != "1")
                part("out_signs","U32","[" + to_string(n/32) + "]",string(n/8,0));
            string scales(4*n,0);
            for (int i = 0; i < n; ++i) {
                float scale = rotation > 1 ? (i + 1) * .001f : 1.f;
                memcpy(scales.data()+4*i, &scale, 4);
            }
            part("s_row","F32","[" + to_string(n) + "]",scales);
            if (kind == "packed") {
                desc["code"] = quote(string(fitq20::code_name(code)));
                desc["unit"] = "1";
                desc["effort"] = quote("1x");
                desc["tile_order"] = quote("input_major");
                int words = fitq20::tile_words(code);
                part("streams","U32","[" + to_string(k/16) + "," + to_string(n/16) + "," + to_string(words) + "]",
                     string(k/16 * (n/16) * words * 4,0));
            } else part("u8","U8",shape,string(n*k,char(128)));
        }
        desc["parts"] = json(parts);
        tensors[name] = json(desc);
        hashes[name] = quote(fitq20::detail::sha256_hex(payload));
    }
    void save(const fs::path& root) {
        using fitq20::detail::sha256_hex;
        string data = json(header);
        assert(data.size() <= 16384-8);
        data.resize(16384-8,' ');
        uint64_t length = data.size();
        data.insert(0,reinterpret_cast<char*>(&length),8);
        data += bytes;
        data.resize((data.size()+16383)/16384*16384);
        ofstream(root / "fixture.safetensors", ios::binary) << data;
        const auto shard = json({{"file",quote("fixture.safetensors")}, {"data_offset","16384"},
                                 {"bytes",to_string(data.size())}, {"sha256",quote(sha256_hex(data))}});
        Object meta{{"names",R"({"embedding":"embed","experts":"experts","head":"head","layers":"layers"})"},
                    {"partial","null"}, {"shards","[" + shard + "]"}, {"signature",quote(string(64,'0'))},
                    {"tensor_sha256",json(hashes)}};
        auto manifest = [&] {
            return json({{"format",quote("FITQ")}, {"meta",json(meta)}, {"tensors",json(tensors)},
                         {"tile_order",quote("input_major")}, {"version","2"}});
        };
        meta["weights_sha256"] = quote(fitq20::compute_weights_sha256_v2_from_manifest(manifest()));
        meta["signature"] = quote(sha256_hex(manifest()));
        ofstream(root / "fitq_manifest.json") << manifest();
    }
};
} // namespace hdlab::dsv41::test
