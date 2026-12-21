#include <cstdint>
#include "quant/fitq10/canonical_json.hpp"
#include "quant/fitq10/plain8_rows.hpp"
#ifdef FITQ_OPENSSL
#include <openssl/evp.h>
#else
#include "models/qwen38_fn/qwen38_sha256.hpp"
#endif
#include <charconv>
#include <memory>
#include <vector>
#include <array>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <thread>
#ifdef _WIN32
#include <cerrno>
#include <process.h>
#endif

namespace {
using namespace hdlab::fitq10;
using namespace hdlab::fitq10::detail;
using std::string;
using std::to_string;
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
constexpr size_t chunk = 16u << 20;
constexpr ReadOptions streamed{.verify=VerifyMode::Streamed, .allow_unpinned=true};
static_assert(std::endian::native == std::endian::little);

struct Digest {
#ifdef FITQ_OPENSSL
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(), EVP_MD_CTX_free};
    Digest() {
        require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "SHA init failed");
    }
    void update(const void* p, size_t n) {
        require(EVP_DigestUpdate(ctx.get(), p, n), "SHA update failed");
    }
    auto finish() {
        std::array<uint8_t,32> bytes;
        require(EVP_DigestFinal_ex(ctx.get(), bytes.data(), nullptr), "SHA final failed");
        return bytes;
    }
#else
    hdlab::qwen38::Sha256 ctx;
    void update(const void* p, size_t n) { ctx.update(p,n); }
    auto finish() { return ctx.finish(); }
#endif
    string hex() {
        string result;
        constexpr char digits[] = "0123456789abcdef";
        for (auto b : finish()) {
            result += digits[b >> 4];
            result += digits[b & 15];
        }
        return result;
    }
};

string hash(std::initializer_list<Text> pieces) {
    Digest digest;
    for (Text s : pieces) digest.update(s.data(), s.size());
    return digest.hex();
}

void seek(FILE* f, uint64_t off) {
#ifdef _WIN32
    require(off <= INT64_MAX && !_fseeki64(f, static_cast<int64_t>(off), SEEK_SET), "seek failed");
#else
    require(!fseeko(f,off,SEEK_SET), "seek failed");
#endif
}

FILE* scratch_file() {
#ifdef _WIN32
    // The MS CRT tmpfile() may require write access to the drive root.
    const auto dir = std::filesystem::temp_directory_path();
    for (int i = 0; i < 64; ++i) {
        auto path = dir / ("fitq-" + to_string(_getpid()) + "-" + to_string(i) + ".tmp");
        if (auto* file = _wfopen(path.c_str(), L"w+bxD")) return file;
        if (errno != EEXIST) break;
    }
    return nullptr;
#else
    return tmpfile();
#endif
}
void read_bytes(FILE* f, void* p, size_t n) { require(fread(p,1,n,f)==n, "short read"); }
void write_bytes(FILE* f, const void* p, size_t n) { require(fwrite(p,1,n,f)==n, "short write"); }

// Replace only selected values in ascending order. Retain escaped keys, numeric
// spellings and all unknown metadata verbatim for the canonical signature.
struct Rewrite {
    Text rest;
    string out;
    void replace(Text old, Text value) {
        const size_t pos = old.data()-rest.data();
        out.append(rest.substr(0,pos)).append(value);
        rest.remove_prefix(pos+old.size());
    }
    string finish() { out.append(rest); return std::move(out); }
};

struct Span {
    uint64_t offset, before, after;
};

struct Repack {
    FILE *src, *scratch;
    int threads;
    std::vector<Span> changes;
    Container::StreamScratch io{};
    uint64_t start{}, payload{};

    // Only converted rows need a prepass, since their hashes precede the payload.
    string convert(const Tensor& t, Text expected) {
        require(t.weight && t.shape[0] && t.shape[1] && !(t.shape[0]%16) && !(t.shape[1]%16),
                "HC requires 16-aligned matrix dimensions");
        const auto rows=t.shape[0], cols=t.shape[1];
        const auto& part=t.parts.at("data");
        changes.push_back({part.offset,part.byte_size(),row8_size(rows,cols)});
        seek(src,part.offset);
        Digest original, converted;
        std::vector<float> scales(rows);
        const size_t batch=std::max<size_t>(1,chunk/(2*cols));
        std::vector<uint8_t> codes(std::min(rows,batch)*cols);
        auto* buf=io.ensure_io(std::max<uint64_t>(chunk,2*cols));
        for (size_t r=0;r<rows;r+=batch) {
            const size_t n=std::min(batch,rows-r);
            read_bytes(src,buf,2*n*cols);
            original.update(buf,2*n*cols);
            require(valid_finite_exact({buf,2*n*cols},hdlab::Dtype::Bf16),"nonfinite HC weight");
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) if(n*cols >= 65536)
#endif
            for (int64_t i=0;i<static_cast<int64_t>(n);++i)
                scales[r+i]=quantize_row8(buf+2*i*cols,cols,codes.data()+i*cols);
            converted.update(codes.data(),n*cols);
            write_bytes(scratch,codes.data(),n*cols);
        }
        require(original.hex()==expected,"HC tensor checksum mismatch");
        converted.update(scales.data(),4*rows);
        write_bytes(scratch,scales.data(),4*rows);
        return converted.hex();
    }

    string header(const Container& input, bool hc,bool shared) {
        seek(src,8);
        uint64_t len;
        read_bytes(src,&len,8);
        require(len<=input.streamed_file_size()-16,"invalid header length");
        start=16+len;
        string raw(len,' ');
        read_bytes(src,raw.data(),len);
        const auto root=Parser(raw).header();
        const auto& meta=root.at("meta");
        const auto& hashes=meta.at("tensor_sha256");
        const auto& records=root.at("tensors");
        Rewrite tensors{records.raw,{}}, sums{hashes.raw,{}};
        for (const auto& [name,j] : records.object) {
            const auto& t=input.tensors.at(name);
            payload=(payload+63)&~uint64_t(63);
            if (t.format==hdlab::QuantFormatId::Exact && t.dtype=="BF16" &&
                ((hc && (name.ends_with("input_mix_weight_down.weight") || name.ends_with("input_mix_weight_up.weight"))) ||
                 (shared && hdlab::fitq10::shared_projection(name)))) {
                const auto& sum=hashes.at(name);
                sums.replace(sum.raw.substr(1,64),convert(t,sum.str()));
                const auto rows=t.shape[0], count=rows*t.shape[1];
                tensors.replace(j.raw, "{\"kind\":\"plain8\",\"layer\":"+string(j.at("layer").raw)+
                    ",\"parts\":{\"i8\":["+to_string(payload)+","+to_string(count)+"],\"s_row\":["+
                    to_string(payload+count)+","+to_string(4*rows)+"]},\"role\":"+string(j.at("role").raw)+
                    ",\"rot_in\":1,\"rot_out\":1,\"shape\":"+string(j.at("shape").raw)+",\"sign_in\":null}");
                payload+=count+4*rows;
            } else {
                for (const auto& [key,p] : j.at("parts").object) {
                    payload=(payload+63)&~uint64_t(63);
                    tensors.replace(p.items[0].raw,to_string(payload));
                    payload+=t.parts.at(key).byte_size();
                }
            }
        }
        const auto directory=tensors.finish(), digests=sums.finish();
        const auto weights=hash({"{\"tensor_sha256\":",digests,",\"tensors\":",directory,"}"});
        Rewrite result{root.raw,{}};
        const auto sig=meta.at("signature").raw.substr(1,64);
        result.replace(sig,string(64,'0'));
        result.replace(hashes.raw,digests);
        result.replace(meta.at("weights_sha256").raw.substr(1,64),weights);
        result.replace(records.raw,directory);
        auto header=result.finish();
        header.replace(sig.data()-root.raw.data(),64,hash({header}));
        header.append((-(16+header.size()))%64,' ');
        return header;
    }

    string emit(FILE* dst, const string& manifest, uint64_t size) {
        Digest file;
        auto* buf=io.ensure_io(chunk);
        auto write=[&](const void* p,size_t n) {
            write_bytes(dst,p,n);
            file.update(p,n);
        };
        auto copy=[&](FILE* f,uint64_t n) {
            while (n) {
                const auto take=std::min<uint64_t>(chunk,n);
                read_bytes(f,buf,take);
                write(buf,take);
                n-=take;
            }
        };
        uint64_t len=manifest.size();
        write("FITQ\1\0\0\0",8);
        write(&len,8);
        write(manifest.data(),len);
        seek(scratch,0);
        seek(src,start);
        // Both HC encodings occupy multiples of 64 bytes. All intervening
        // tensor parts and their alignment gaps can travel in one run.
        uint64_t cursor=start;
        for (auto [offset,before,after] : changes) {
            copy(src,offset-cursor);
            copy(scratch,after);
            cursor=offset+before;
            seek(src,cursor);
        }
        copy(src,size-cursor);
        return file.hex();
    }
};

void run(const string& input,const string& output,bool hc,bool shared,int threads) {
    auto source=Container::open(input,streamed);
    File src(fopen(input.c_str(),"rb"),fclose), scratch(scratch_file(),fclose);
    require(src && scratch,"cannot open input or scratch file");
    Repack job{src.get(),scratch.get(),threads,{}};
    auto header=job.header(source,hc,shared);
    const auto size=source.streamed_file_size();
    source=Container{};
    const string side=output+".sha256", pin=output+".weights_sha256";
    require(!std::filesystem::exists(side) && !std::filesystem::exists(pin),"checksum already exists");
    File dst(fopen(output.c_str(),"wbx"),fclose);
    require(bool(dst),"cannot create output (must not exist)");
    bool created=false, pinned=false;
    try {
        auto digest=job.emit(dst.get(),header,size);
        require(!fclose(dst.release()),"output close failed");
        auto check=Container::open(output,streamed);
        require(check.streamed_file_size()==16+header.size()+job.payload,"output length mismatch");
        check.finalize_stream(threads);
        File checksum(fopen(side.c_str(),"wbx"),fclose);
        require(bool(checksum),"cannot create checksum (must not exist)");
        created=true;
        const string line=digest+"  "+std::filesystem::path(output).filename().string()+"\n";
        write_bytes(checksum.get(),line.data(),line.size());
        require(!fclose(checksum.release()),"checksum close failed");
        File weights(fopen(pin.c_str(),"wbx"),fclose);
        require(bool(weights),"cannot create weights checksum");
        pinned=true;
        const string value=check.weights_sha256+"\n";
        write_bytes(weights.get(),value.data(),value.size());
        require(!fclose(weights.release()),"weights checksum close failed");
        std::cout << job.changes.size() << " tensors converted, " << check.streamed_file_size()
                  << " bytes verified\n" << line;
    } catch (...) {
        dst.reset();
        if (pinned) std::remove(pin.c_str());
        if (created) std::remove(side.c_str());
        std::remove(output.c_str());
        throw;
    }
}
}

int main(int argc,char** argv) try {
    string input,output;
    bool hc=false, shared=false;
    int threads=8;
    constexpr auto usage="usage: fitq_repack --input SRC --output DST [--hc-plain8] [--shared-plain8] [--threads N]";
    for (int i=1;i<argc;++i) {
        Text arg=argv[i];
        if (arg=="--hc-plain8") hc=true;
        else if (arg=="--shared-plain8") shared=true;
        else if (arg=="--input" && i+1<argc) input=argv[++i];
        else if (arg=="--output" && i+1<argc) output=argv[++i];
        else if (arg=="--threads" && i+1<argc) {
            Text value=argv[++i];
            auto [end,ec]=std::from_chars(value.data(),value.data()+value.size(),threads);
            require(ec==std::errc{} && end==value.data()+value.size() && threads>0,"invalid thread count");
        } else throw std::runtime_error(usage);
    }
    require(!input.empty() && !output.empty(),usage);
    const unsigned available=std::max(1u,std::thread::hardware_concurrency());
    run(input,output,hc,shared,std::min<unsigned>(threads,available));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "fitq_repack: " << e.what() << '\n';
    return 1;
}
