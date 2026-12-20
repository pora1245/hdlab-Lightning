#pragma once
// Test-only adapter for the SHA-256 calls in the separately owned FITQ loader.
// Only fitq10_loader.cpp gets this include path. Keep its integrity checks live
// on hosts without the crypto development package.
#include "models/qwen38_fn/qwen38_sha256.hpp"
#include <algorithm>

namespace {
using EVP_MD_CTX = hdlab::qwen38::Sha256;
struct Sha256Algorithm {};
inline Sha256Algorithm EVP_sha256() { return {}; }
inline EVP_MD_CTX* EVP_MD_CTX_new() { return new EVP_MD_CTX; }
inline void EVP_MD_CTX_free(EVP_MD_CTX* ctx) { delete ctx; }
inline int EVP_DigestInit_ex(EVP_MD_CTX* ctx, Sha256Algorithm, std::nullptr_t) {
    *ctx = EVP_MD_CTX{};
    return 1;
}
inline int EVP_DigestUpdate(EVP_MD_CTX* ctx, const void* data, size_t n) {
    ctx->update(data,n);
    return 1;
}
inline int EVP_DigestFinal_ex(EVP_MD_CTX* ctx, unsigned char* out, unsigned* size) {
    const auto digest = ctx->finish();
    std::copy(digest.begin(),digest.end(),out);
    if (size) *size = digest.size();
    return 1;
}
} // namespace
