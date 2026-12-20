#pragma once

#include "quant/fitq10/canonical_json.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hdlab::safetensors {

enum class Dtype : uint8_t { Unknown, BF16, F16, F32, F64, U8, I8, I16, I32, I64, Bool };

inline uint64_t dtype_bytes(Dtype dt) {
    switch (dt) {
    case Dtype::U8:
    case Dtype::I8:
    case Dtype::Bool: return 1;
    case Dtype::BF16:
    case Dtype::F16:
    case Dtype::I16: return 2;
    case Dtype::F32:
    case Dtype::I32: return 4;
    case Dtype::F64:
    case Dtype::I64: return 8;
    default: return 0;
    }
}

inline Dtype parse_dtype(std::string_view s) {
    if (s == "BF16") return Dtype::BF16;
    if (s == "F16") return Dtype::F16;
    if (s == "F32") return Dtype::F32;
    if (s == "F64") return Dtype::F64;
    if (s == "U8") return Dtype::U8;
    if (s == "I8") return Dtype::I8;
    if (s == "I16") return Dtype::I16;
    if (s == "I32") return Dtype::I32;
    if (s == "I64") return Dtype::I64;
    if (s == "BOOL") return Dtype::Bool;
    return Dtype::Unknown;
}

struct TensorView {
    std::string name;
    Dtype dtype{Dtype::Unknown};
    std::vector<int64_t> shape;
    const uint8_t* data{};
    uint64_t nbytes{};

    uint64_t numel() const {
        uint64_t n = 1;
        for (int64_t d : shape) {
            if (d < 0) return 0;
            n *= static_cast<uint64_t>(d);
        }
        return n;
    }
};

namespace detail {
class JsonCursor {
    std::string_view s_;
public:
    explicit JsonCursor(std::string_view s) : s_(s) {}
    void skip_ws() {
        while (!s_.empty()) {
            char c = s_.front();
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') s_.remove_prefix(1);
            else break;
        }
    }
    bool empty() const { return s_.empty(); }
    char peek() const { return s_.empty() ? '\0' : s_.front(); }
    bool eat(char c) {
        skip_ws();
        if (s_.empty() || s_.front() != c) return false;
        s_.remove_prefix(1);
        return true;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        out.clear();
        if (s_.empty() || s_.front() != '"') return false;
        s_.remove_prefix(1);
        while (!s_.empty()) {
            char c = s_.front();
            s_.remove_prefix(1);
            if (c == '"') return true;
            if (c == '\\') {
                if (s_.empty()) return false;
                char e = s_.front();
                s_.remove_prefix(1);
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'b') out.push_back('\b');
                else if (e == 'f') out.push_back('\f');
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else if (e == 'u') {
                    if (s_.size() < 4) return false;
                    uint32_t cp = 0;
                    auto r = std::from_chars(s_.data(), s_.data() + 4, cp, 16);
                    if (r.ec != std::errc{}) return false;
                    s_.remove_prefix(4);
                    if (cp < 0x80) out.push_back(char(cp));
                    else if (cp < 0x800) {
                        out.push_back(char(0xC0 | (cp >> 6)));
                        out.push_back(char(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back(char(0xE0 | (cp >> 12)));
                        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(char(0x80 | (cp & 0x3F)));
                    }
                } else return false;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_uint64(uint64_t& out) {
        skip_ws();
        auto r = std::from_chars(s_.data(), s_.data() + s_.size(), out);
        if (r.ec != std::errc{}) return false;
        s_.remove_prefix(static_cast<size_t>(r.ptr - s_.data()));
        return true;
    }
    bool parse_int64(int64_t& out) {
        skip_ws();
        auto r = std::from_chars(s_.data(), s_.data() + s_.size(), out);
        if (r.ec != std::errc{}) return false;
        s_.remove_prefix(static_cast<size_t>(r.ptr - s_.data()));
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (s_.empty()) return false;
        char c = s_.front();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            s_.remove_prefix(1);
            skip_ws();
            if (eat('}')) return true;
            std::string k;
            do {
                if (!parse_string(k) || !eat(':') || !skip_value()) return false;
            } while (eat(','));
            return eat('}');
        }
        if (c == '[') {
            s_.remove_prefix(1);
            skip_ws();
            if (eat(']')) return true;
            do {
                if (!skip_value()) return false;
            } while (eat(','));
            return eat(']');
        }
        // number, true, false, null
        while (!s_.empty()) {
            char ch = s_.front();
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')
                break;
            s_.remove_prefix(1);
        }
        return true;
    }
};

inline bool read_file_bytes(const std::string& path, std::string& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0 || static_cast<uint64_t>(st.st_size) > (64ull << 20)) {
        ::close(fd);
        return false;
    }
    out.resize(static_cast<size_t>(st.st_size));
    size_t pos = 0;
    while (pos < out.size()) {
        ssize_t n = ::read(fd, out.data() + pos, out.size() - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ::close(fd); return false; }
        pos += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}
} // namespace detail

class MappedShard {
    int fd_{-1};
    const uint8_t* base_{};
    uint64_t file_size_{};
    uint64_t data_offset_{};
public:
    MappedShard() = default;
    MappedShard(const MappedShard&) = delete;
    MappedShard& operator=(const MappedShard&) = delete;
    MappedShard(MappedShard&& o) noexcept
        : fd_(o.fd_), base_(o.base_), file_size_(o.file_size_), data_offset_(o.data_offset_) {
        o.fd_ = -1; o.base_ = nullptr; o.file_size_ = 0; o.data_offset_ = 0;
    }
    MappedShard& operator=(MappedShard&& o) noexcept {
        if (this != &o) {
            close();
            fd_ = o.fd_; base_ = o.base_; file_size_ = o.file_size_; data_offset_ = o.data_offset_;
            o.fd_ = -1; o.base_ = nullptr; o.file_size_ = 0; o.data_offset_ = 0;
        }
        return *this;
    }
    ~MappedShard() { close(); }

    void close() {
        if (base_ && file_size_) ::munmap(const_cast<uint8_t*>(base_), file_size_);
        if (fd_ >= 0) ::close(fd_);
        base_ = nullptr; file_size_ = 0; data_offset_ = 0; fd_ = -1;
    }

    bool open(const std::string& path,
              std::unordered_map<std::string, TensorView>& out_tensors,
              const std::function<bool(std::string_view)>& keep_filter,
              std::string* err = nullptr) {
        auto fail = [&](const char* msg) { if (err) *err = msg; close(); return false; };
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return fail("cannot open safetensors shard");
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 8) return fail("invalid safetensors shard size");
        file_size_ = static_cast<uint64_t>(st.st_size);
        void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (m == MAP_FAILED) return fail("mmap failed");
        base_ = static_cast<const uint8_t*>(m);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base_, 8);
        if (hlen > file_size_ - 8 || hlen > (256ull << 20)) return fail("corrupt safetensors header length");
        data_offset_ = 8 + hlen;
        const uint64_t payload_bytes = file_size_ - data_offset_;

        detail::JsonCursor cur(std::string_view(reinterpret_cast<const char*>(base_ + 8), hlen));
        if (!cur.eat('{')) return fail("safetensors header not JSON object");
        cur.skip_ws();
        if (cur.eat('}')) return true;

        std::string name, key, sval;
        do {
            if (!cur.parse_string(name) || !cur.eat(':')) return fail("bad tensor key");
            if (name == "__metadata__") {
                if (!cur.skip_value()) return fail("bad __metadata__");
                continue;
            }
            if (keep_filter && !keep_filter(name)) {
                if (!cur.skip_value()) return fail("bad skipped tensor value");
                continue;
            }
            if (!cur.eat('{')) return fail("tensor entry not object");
            TensorView tv;
            tv.name = name;
            uint64_t d0 = 0, d1 = 0;
            bool got_off = false, got_dt = false, got_sh = false;
            cur.skip_ws();
            if (!cur.eat('}')) {
                do {
                    if (!cur.parse_string(key) || !cur.eat(':')) return fail("bad entry field");
                    if (key == "dtype") {
                        if (!cur.parse_string(sval)) return fail("bad dtype");
                        tv.dtype = parse_dtype(sval);
                        got_dt = true;
                    } else if (key == "shape") {
                        if (!cur.eat('[')) return fail("bad shape");
                        cur.skip_ws();
                        if (!cur.eat(']')) {
                            do {
                                int64_t dim = 0;
                                if (!cur.parse_int64(dim) || dim < 0) return fail("bad shape dim");
                                tv.shape.push_back(dim);
                            } while (cur.eat(','));
                            if (!cur.eat(']')) return fail("unclosed shape");
                        }
                        got_sh = true;
                    } else if (key == "data_offsets") {
                        if (!cur.eat('[') || !cur.parse_uint64(d0) || !cur.eat(',') ||
                            !cur.parse_uint64(d1) || !cur.eat(']')) return fail("bad data_offsets");
                        got_off = true;
                    } else {
                        if (!cur.skip_value()) return fail("bad extra field");
                    }
                } while (cur.eat(','));
                if (!cur.eat('}')) return fail("unclosed tensor entry");
            }
            if (!got_dt || !got_sh || !got_off || tv.dtype == Dtype::Unknown)
                return fail("incomplete or unsupported tensor metadata");
            if (d0 > d1 || d1 > payload_bytes) return fail("tensor data_offsets out of bounds");
            tv.nbytes = d1 - d0;
            const uint64_t expect = tv.numel() * dtype_bytes(tv.dtype);
            if (expect != tv.nbytes) return fail("tensor byte size mismatch");
            tv.data = base_ + data_offset_ + d0;
            out_tensors.emplace(tv.name, std::move(tv));
        } while (cur.eat(','));
        if (!cur.eat('}')) return fail("unclosed safetensors header");
        return true;
    }
};

class Checkpoint {
    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorView> tensors_;
public:
    bool open_dir(const std::string& dir,
                  const std::function<bool(std::string_view)>& keep_filter = {},
                  std::string* err = nullptr) {
        shards_.clear();
        tensors_.clear();
        const std::string index_path = dir + "/model.safetensors.index.json";
        std::string index_json;
        if (detail::read_file_bytes(index_path, index_json)) {
            std::vector<std::string> shard_names;
            detail::JsonCursor cur(index_json);
            if (!cur.eat('{')) { if (err) *err = "bad index json"; return false; }
            std::string key, tk, sv;
            bool found_wm = false;
            cur.skip_ws();
            if (!cur.eat('}')) {
                do {
                    if (!cur.parse_string(key) || !cur.eat(':')) { if (err) *err = "bad index key"; return false; }
                    if (key == "weight_map") {
                        found_wm = true;
                        if (!cur.eat('{')) { if (err) *err = "bad weight_map"; return false; }
                        cur.skip_ws();
                        if (!cur.eat('}')) {
                            do {
                                if (!cur.parse_string(tk) || !cur.eat(':') || !cur.parse_string(sv)) {
                                    { if (err) *err = "bad weight_map entry"; return false; }
                                }
                                if (!keep_filter || keep_filter(tk)) shard_names.push_back(sv);
                            } while (cur.eat(','));
                            if (!cur.eat('}')) { if (err) *err = "unclosed weight_map"; return false; }
                        }
                    } else {
                        if (!cur.skip_value()) { if (err) *err = "bad index field"; return false; }
                    }
                } while (cur.eat(','));
            }
            if (!found_wm || shard_names.empty()) { if (err) *err = "empty weight_map"; return false; }
            std::sort(shard_names.begin(), shard_names.end());
            shard_names.erase(std::unique(shard_names.begin(), shard_names.end()), shard_names.end());
            for (const auto& sn : shard_names) {
                MappedShard sh;
                if (!sh.open(dir + "/" + sn, tensors_, keep_filter, err)) return false;
                shards_.push_back(std::move(sh));
            }
            return true;
        }
        MappedShard sh;
        if (!sh.open(dir + "/model.safetensors", tensors_, keep_filter, err)) return false;
        shards_.push_back(std::move(sh));
        return true;
    }

    const TensorView* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const std::unordered_map<std::string, TensorView>& tensors() const { return tensors_; }
    size_t shard_count() const { return shards_.size(); }
};

} // namespace hdlab::safetensors
