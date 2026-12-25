#include "dsv41_engram.hpp"
#include <openssl/sha.h>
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
    uint8_t digest[32];
    SHA256(bytes.data(), bytes.size(), digest);
    char hex[65]{};
    for (int i = 0; i < 32; i++)
        snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    require(expected == hex && expected == "017f60413523978334f0abee02a790eee7d6e69885476c7c3f6ec1b0438c7a6a",
            "hash asset SHA-256 mismatch");
    memcpy(multipliers.data(), bytes.data() + 64, 64);
    memcpy(primes.data(), bytes.data() + 128, 384);
    memcpy(offsets.data(), bytes.data() + 512, 384);
    memcpy(map.data(), bytes.data() + 896, map.size() * 4);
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
