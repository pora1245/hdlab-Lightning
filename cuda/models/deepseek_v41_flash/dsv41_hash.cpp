#include "dsv41_engram.hpp"
#include "quant/common/sha256.hpp"
#include <fstream>
#include <cstring>
#include <stdexcept>

namespace hdlab::dsv41 {
namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
} // namespace
HashTables::HashTables(const std::string& dir) : map(129280) {
    auto path = dir + "/engram_hash_tables.bin";
    std::ifstream file(path, std::ios::binary);
    std::vector<uint8_t> bytes(518016);
    require(file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) && file.peek() == EOF,
            "bad hash asset size");
    std::string expected;
    std::ifstream(path + ".sha256") >> expected;
    auto hex = hashing::sha256_hex(bytes);
    require(expected == hex && expected == "017f60413523978334f0abee02a790eee7d6e69885476c7c3f6ec1b0438c7a6a",
            "hash asset SHA-256 mismatch");
    memcpy(multipliers.data(), bytes.data() + 64, 64);
    memcpy(primes.data(), bytes.data() + 128, 384);
    for (size_t i=0; i<primes.size(); ++i)
        magic[i] = uint64_t((__uint128_t(1) << 64) / primes[i]);
    memcpy(offsets.data(), bytes.data() + 512, 384);
    memcpy(map.data(), bytes.data() + 896, map.size() * 4);
}
void HashTables::layer_suffix(LookupPool& pool, std::span<HashRow> out, unsigned layer,
                              std::span<const int> history, std::span<const int> tokens) const {
    require(layer < 2 && out.size() == tokens.size(), "invalid layer suffix");
    const auto tail = history.last(std::min<size_t>(3, history.size()));
    for (int token : tail) require(unsigned(token) < map.size(), "invalid history");
    for (int token : tokens) require(unsigned(token) < map.size(), "invalid token");
    pool.ranges(tokens.size(), [&](unsigned, size_t lo, size_t hi) noexcept {
        for (size_t p=lo; p<hi; ++p) {
            uint64_t hash = 0;
            for (unsigned d=0; d<4; ++d) {
                const int token = p >= d ? tokens[p-d] :
                    p + tail.size() >= d ? tail[p+tail.size()-d] : 2;
                hash ^= map[token]*multipliers[4*layer+d];
                if (!d) continue;
                for (unsigned h=0; h<8; ++h) {
                    const unsigned col = (d-1)*8+h, i = layer*24+col;
                    out[p][layer][col] = offsets[i] + fastmod(hash,primes[i],magic[i]);
                }
            }
        }
    });
}
void HashTables::append_suffix(std::vector<HashRow>& out, std::span<const int> history,
                               std::span<const int> tokens) const {
    const auto tail = history.last(std::min<size_t>(3, history.size()));
    std::vector<int> joined;
    if (!tail.empty()) {
        joined.reserve(tail.size() + tokens.size());
        joined.insert(joined.end(), tail.begin(), tail.end());
        joined.insert(joined.end(), tokens.begin(), tokens.end());
        tokens = joined;
    }
    auto rows = suffix(tokens, tail.size());
    if (out.empty()) out = std::move(rows);
    else out.insert(out.end(), rows.begin(), rows.end());
}
std::vector<HashRow> HashTables::suffix(std::span<const int> tokens, size_t committed,
                                        std::span<const uint8_t> mask) const {
    require(committed <= tokens.size() && (mask.empty() || mask.size() == tokens.size()), "invalid suffix");
    std::vector<HashRow> result(tokens.size() - committed);
    for (size_t p = committed; p < tokens.size(); ++p) {
        bool dead = false;
        uint64_t hash[2]{};
        for (unsigned d = 0; d < 4; ++d) {
            dead = dead || d > p || (!mask.empty() && !mask[p - d]);
            uint64_t x = dead ? map[2] : map.at(tokens[p - d]);
            for (int l = 0; l < 2; ++l) {
                hash[l] ^= x * multipliers[4 * l + d];
                if (d)
                    for (int h = 0; h < 8; ++h) {
                        int col = (d - 1) * 8 + h, i = l * 24 + col;
                        result[p - committed][l][col] = offsets[i] + hash[l] % primes[i];
                    }
            }
        }
    }
    return result;
}
} // namespace hdlab::dsv41
