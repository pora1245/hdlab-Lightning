#include "core/timetable.hpp"
#include "qwen38_live.hpp"
#include "qwen38_sha256.hpp"
#ifdef HDLAB_MODEL_QWEN4_35B
#include "quant/safetensors/safetensors.hpp"
#endif
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include "quant/fitq10/plain8_rows.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <cstdio>
#include <system_error>
#include <thread>

namespace hdlab::qwen38 {
namespace {
namespace fs = std::filesystem;
using Format = QuantFormatId;
void require(bool ok,const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
std::vector<fs::path> discover(const DriverOptions& o) {
    std::vector<fs::path> paths;
    for (auto& path : {o.checkpoint_dir,o.ple_table_path,o.vision_path,o.drafter_path}) {
        if (path.empty()) continue;
        auto add = [&](const fs::path& p) {
            if (p.filename()=="vision.fitq" && path==o.checkpoint_dir && !o.vision_path.empty()) return;
            if (p.extension() == ".fitq" && fs::is_regular_file(p)) paths.push_back(fs::canonical(p));
        };
        if (fs::is_directory(path)) {
            for (auto& e : fs::directory_iterator(path)) add(e.path());
        } else {
            require(fs::is_regular_file(path) && fs::path(path).extension() == ".fitq",
                    "expected FITQ file or directory: "+path);
            add(path);
        }
    }
    require(!paths.empty(),"no .fitq shards in checkpoint_dir");
    std::sort(paths.begin(),paths.end());
    paths.erase(std::unique(paths.begin(),paths.end()),paths.end());
    return paths;
}
// A .weights_sha256 sibling can pin the expected digest independently.
// Without one, check internal consistency only. Container::open recomputes
// every tensor hash, directory digest and signature before exposing views.
std::string pinned_digest(const fs::path& path) {
    std::ifstream pinned(path.string()+".weights_sha256");
    std::string digest;
    if (pinned) {
        pinned >> digest;
        require(digest.size() == 64,"invalid FITQ digest sidecar");
        return digest;
    }
    return {};
}
// Fault disjoint contiguous ranges before mlock walks the page tables.
// The shared mapping remains usable even under a small RLIMIT_MEMLOCK.
void prefault(void* base,size_t bytes,size_t page) {
    if (!bytes) return;
    const size_t pages = 1+(bytes-1)/page;
    const size_t count = bytes > (64u << 20) ? 4 : 1;
    auto touch = [=](size_t i) {
        const auto* data = static_cast<const volatile uint8_t*>(base);
        for (size_t j = pages*i/count; j < pages*(i+1)/count; ++j)
            (void)data[j*page];
    };
    std::jthread workers[3];
    for (size_t i = 1; i < count; ++i) workers[i-1] = std::jthread(touch,i);
    touch(0);
}
unsigned shard_id(const std::string& name) {
    auto pos = name.find("shard_")+6;
    unsigned id = 0;
    auto end = name.data()+name.size()-7;
    auto parsed = std::from_chars(name.data()+pos,end,id);
    require(parsed.ec == std::errc{} && parsed.ptr == end && id < 128,"invalid PLE shard number");
    return id;
}
void read_constants(const std::string& name,const fitq10::Tensor& t,PleConstants& c) {
    require(t.dtype == "I64" || t.dtype == "U64","expected 64-bit PLE constants");
    auto bytes = t.parts.at("data").bytes;
    auto copy = [&](auto& dst) {
        require(bytes.size() == sizeof(dst),"invalid PLE constant shape");
        std::memcpy(dst,bytes.data(),sizeof(dst));
    };
    if (name.ends_with("layer_multipliers")) copy(c.layer_multipliers);
    else if (name.ends_with("ngram_heads_offsets")) copy(c.head_offsets);
    else copy(c.head_vocab_sizes);
}
} // namespace

ShardFile::~ShardFile() { if (fd >= 0) close(fd); }
RamShard::Mapping::~Mapping() { if (base) munmap(base,bytes); }

RamShard::RamShard(const TableDescriptor& t,int fd,bool defer_populate) : desc(t) {
    // Keep the verified inode mapped even when the process cannot lock 48 GiB.
    const auto page = sysconf(_SC_PAGESIZE);
    require(page > 0,"invalid system page size");
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = parts[i] = t.parts[i];
        auto& m = map[i];
        const auto extra = p.offset%page;
        m.bytes = p.length+extra;
        void* base = mmap(nullptr,m.bytes,PROT_READ,MAP_SHARED,fd,p.offset-extra);
        if (base == MAP_FAILED) throw std::system_error(errno,std::generic_category(),"PLE mmap");
        m.base = base;
        m.data = static_cast<const uint8_t*>(base)+extra;
    }
    desc.parts = parts;
    if (!defer_populate) finish_populate(false);
}
void RamShard::finish_populate(bool already_faulted) {
    const auto page = sysconf(_SC_PAGESIZE);
    require(page > 0,"invalid system page size");
    bool locked = true;
    for (unsigned i = 0; i < 2; ++i) {
        auto& p = parts[i];
        auto& m = map[i];
        if (!already_faulted) {
            (void)madvise(m.base,m.bytes,MADV_SEQUENTIAL);
            (void)madvise(m.base,m.bytes,MADV_WILLNEED);
            prefault(m.base,m.bytes,page);
        }
        (void)madvise(m.base,m.bytes,MADV_NORMAL);
        if (mlock(m.base,m.bytes)) {
            const auto error = errno;
            if (error != ENOMEM && error != EAGAIN && error != EPERM)
                throw std::system_error(error,std::generic_category(),"PLE mlock");
            if (locked) std::fprintf(stderr,"PLE shard %u mlock failed (%s), using pageable RAM. Check RLIMIT_MEMLOCK.\n",
                                     desc.shard,std::strerror(error));
            p.backing = PinKind::EvictableCache;
            locked = false;
        }
    }
    desc.parts = parts;
}
DispatchStatus RamShard::lookup(std::span<const uint64_t> ids,uint64_t,MatrixView out,Workspace ws) {
    if (!out.data || out.rows != ids.size() || out.stride_bytes < 4*ple_width ||
        uint64_t(out.rows)*out.stride_bytes > out.bytes) return DispatchStatus::Invalid;
    auto* dst = static_cast<uint8_t*>(out.data);
    for (auto id : ids) {
        const auto row = id-desc.first_row;
        if (row >= desc.row_count) return DispatchStatus::Invalid;
        StorageView src[] = {{map[0].data+row*ple_width,ple_width,ple_width,1,Dtype::U8},
                             {map[1].data+row*2,2,2,2,Dtype::F16}};
        out.data = dst;
        out.rows = 1;
        out.bytes = out.stride_bytes;
        if (decode_ple(desc,src,out,ws) != DispatchStatus::Ok) return DispatchStatus::Invalid;
        dst += out.stride_bytes;
    }
    return DispatchStatus::Ok;
}

#ifdef HDLAB_MODEL_QWEN4_35B
void Live::open_hf(DriverOptions& o,bool hc8,bool shared8) {
    require(!o.manifest_vision && !o.manifest_draft && o.ple_table_path.empty(),
            "Qwen4 BF16 requires text-only inference with the embedded PLE table");
    auto& w = o.weights;
    w.bf16_table = true;
    Sha256 digest,tokenizer;
    auto hash = [&](Sha256& h,const char* file) {
        std::string bytes;
        require(safetensors::detail::read_file_bytes(o.checkpoint_dir+"/"+file,bytes),
                std::string("cannot read ")+file);
        h.update(bytes.data(),bytes.size());
    };
    hash(digest,"model.safetensors.index.json");
    hash(digest,"config.json");
    if (hc8) digest.update("HDLAB_HC_PLAIN8=1",17);
    if (shared8) digest.update("HDLAB_SHARED_PLAIN8=1",21);
    w.digest = digest.finish();
    const std::string prefix = fs::exists(fs::path(o.checkpoint_dir)/"tokenizer.json")
        ? "" : "tokenizer-compat/";
    for (auto file : {"tokenizer.json","tokenizer_config.json","chat_template.jinja"}) {
        const auto path = prefix+file;
        if (fs::exists(fs::path(o.checkpoint_dir)/path)) hash(tokenizer,path.c_str());
    }
    w.tokenizer_digest = tokenizer.finish();

    hf_ = std::make_shared<safetensors::Checkpoint>();
    std::string error;
    auto text = [](std::string_view k) {
        return k.starts_with("model.language_model.") || k == "lm_head.weight";
    };
    if (!hf_->open_dir(o.checkpoint_dir,text,&error)) throw std::runtime_error(error);
    const std::string ple = "model.language_model.layers.1.ple.ple_embedding.";
    for (const auto& [name,v] : hf_->tensors()) {
        using DT = safetensors::Dtype;
        if (name.starts_with(ple+"ngram_embedding.shard_") && name.ends_with(".weight")) {
            auto id = shard_id(name);
            require(!bf16_rows_[id] && v.dtype == DT::BF16 &&
                    v.shape == std::vector<int64_t>{ple_rows/128,ple_width},"invalid shard "+name);
            bf16_rows_[id] = v.data;
            continue;
        }
        // Adapt mmap spans to the existing Exact resolver and staging workers.
        auto& t = exact_[name];
        t.format = Format::Exact;
        t.parts["data"].bytes = {v.data,v.nbytes};
        t.shape.assign(v.shape.begin(),v.shape.end());
        if (name.starts_with(ple)) {
            const bool mult = name == ple+"layer_multipliers";
            require((mult || name == ple+"ngram_heads_offsets" || name == ple+"ngram_heads_vocab_sizes") &&
                    v.dtype == DT::I64 && v.shape == std::vector<int64_t>{mult ? 3 : 16},
                    "invalid PLE constant "+name);
            t.dtype = "I64";
            read_constants(name,t,constants);
            continue;
        }
        require(v.dtype == DT::BF16,"expected BF16 "+name);
        t.dtype = "BF16";
        if (name.ends_with(".experts.gate_up_proj") || name.ends_with(".experts.down_proj")) {
            const bool gu = name.ends_with("gate_up_proj");
            require(v.shape == std::vector<int64_t>{experts,gu ? 2*expert_width : hidden,
                    gu ? hidden : expert_width},"invalid expert stack "+name);
            t.shape = {experts*t.shape[1],t.shape[2]};
        }
        const bool row8 = (hc8 && (name.ends_with("input_mix_weight_down.weight") ||
                                   name.ends_with("input_mix_weight_up.weight"))) ||
                          (shared8 && fitq10::shared_projection(name));
        if (row8) require(t.shape.size()==2 && t.shape[1]%16==0,"invalid Plain8 shape");
        uint64_t bytes = row8 ? fitq10::row8_size(t.shape[0],t.shape[1]) : v.nbytes;
        index_.emplace(name,Record{nullptr,&t,w.trunk,bytes,nullptr,Destination::Device,row8});
        require(checked_add(w.trunk,bytes,w.trunk) && align_up(w.trunk,16,w.trunk),"BF16 W overflow");
    }
    for (auto ptr : bf16_rows_) require(ptr,"missing BF16 PLE shard");
    for (auto suffix : {"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"})
        require(exact_.contains(ple+suffix),"missing PLE constant "+ple+suffix);
    PleRows ids;
    require(ple_ids(constants,{},0,ids),"invalid PLE offsets or vocabularies");
    resolve();
}
#endif

void Live::open(DriverOptions& o) {
    options_.mode = o.exec_mode == ExecMode::Fast ? fitq10::Mode::Fast : fitq10::Mode::Strict;
    auto& w = o.weights;
    w.trunk = w.vision = w.mtp = w.block_drafter = 0;
    Sha256 hashes;
    const char* env8 = std::getenv("HDLAB_HC_PLAIN8");
    const bool convert = env8 && std::string_view(env8) == "1";
    if (convert) hashes.update("HDLAB_HC_PLAIN8=1",17);
    const char* shared8 = std::getenv("HDLAB_SHARED_PLAIN8");
    const bool convert_shared = shared8 && std::string_view(shared8) == "1";
    if (convert_shared) hashes.update("HDLAB_SHARED_PLAIN8=1",21);
#ifdef HDLAB_MODEL_QWEN4_35B
    const fs::path dir(o.checkpoint_dir);
    if (!fs::exists(dir/"model.fitq") && fs::is_regular_file(dir/"model.safetensors.index.json"))
        return open_hf(o,convert,convert_shared);
#endif
    auto paths = discover(o);
    files_.reserve(paths.size());
    const auto external = o.ple_table_path.empty() ? fs::path{} : fs::canonical(o.ple_table_path);
    fs::path draft;
    if (o.manifest_draft == 8 && !o.drafter && !o.drafter_path.empty()) {
        draft = fs::canonical(o.drafter_path);
        require(fs::is_regular_file(draft) && hidden == 2560 && vocab == 248320,
                "incompatible DSpark target or path");
        const char* env = std::getenv("HDLAB_DSPARK_TAP_MODE");
        std::string_view mode = env ? env : "hc4_mean";
        if (mode == "hc4_mean") tap_mode_ = TapMode::Mean;
        else if (mode == "attn_mix") tap_mode_ = TapMode::Attention;
        else require(mode == "final_mix","invalid HDLAB_DSPARK_TAP_MODE");
        const char* soff = std::getenv("HDLAB_DSPARK_SAMPLE_OFF");
        if (soff && *soff) {
            std::string_view sv(soff);
            require(sv == "0" || sv == "1","invalid HDLAB_DSPARK_SAMPLE_OFF");
            dspark_sample_off_ = sv == "1" ? 1u : 0u;
        } else {
            dspark_sample_off_ = 0u;
        }
        const char* qrows = std::getenv("HDLAB_DSPARK_QUERY_ROWS");
        if (qrows && *qrows) {
            std::string_view qv(qrows);
            require(qv == "6" || qv == "7","invalid HDLAB_DSPARK_QUERY_ROWS");
            dspark_query_rows_ = qv == "7" ? 7u : 6u;
        } else {
            dspark_query_rows_ = dspark_sample_off_ ? 7u : 6u;
        }
        require(dspark_query_rows_ >= 6u+dspark_sample_off_ && dspark_query_rows_ <= 7u,
                "invalid DSpark query row layout");
    }
    uint64_t streamed_min_bytes = 64ULL << 20;
    if (const char* env = std::getenv("HDLAB_STREAMED_MIN_MB"); env && *env) {
        uint64_t mb = 0;
        const auto end = env + std::strlen(env);
        const auto r = std::from_chars(env, end, mb);
        if (r.ec == std::errc{} && r.ptr == end && mb <= (UINT64_MAX >> 20))
            streamed_min_bytes = mb << 20;
    }
    for (auto& path : paths) {
        const bool table_source = external.empty() || path == external || path.parent_path() == external;
        // Hold the same inode from verification through table binding. A
        // directory update between probe and init cannot redirect PLE reads.
        auto source = std::make_shared<ShardFile>();
        source->fd = ::open(path.c_str(),O_RDONLY|O_CLOEXEC);
        require(source->fd >= 0,"cannot open FITQ "+path.string());
        auto alias = "/proc/self/fd/"+std::to_string(source->fd);
        const auto file_bytes = fs::file_size(path);
        const auto verify_mode = file_bytes >= streamed_min_bytes
            ? fitq10::VerifyMode::Streamed
            : fitq10::VerifyMode::Immediate;
        if (path == draft) {
            timetable::Span sidecar_load("cb_dspark_load","kind=open");
            sidecar_ = std::make_unique<DSparkSidecar>(
                DSparkSidecar::open_pinned(alias,DSparkSidecar::resolve_expected_digest(path.string()),
                                           options_,verify_mode));
            dspark_plan_ = sidecar_->weights();
            w.block_drafter = dspark_plan_.bytes;
            const auto& digest = sidecar_->weights_sha256();
            require(digest.size() == 2*w.sidecar_digest.size(),"invalid DSpark digest");
            for (size_t i = 0; i < w.sidecar_digest.size(); ++i) {
                const auto* p = digest.data()+2*i;
                auto result = std::from_chars(p,p+2,w.sidecar_digest[i],16);
                require(result.ec == std::errc{} && result.ptr == p+2,"invalid DSpark digest");
            }
            continue;
        }
        const auto pin = pinned_digest(path);
        auto& file = files_.emplace_back(fitq10::Container::open(alias,{
            .trusted_weights_sha256 = pin, .verify = verify_mode, .allow_unpinned = pin.empty()}));
        hashes.update(file.weights_sha256.data(),file.weights_sha256.size());
        for (const auto& [name,t] : file.tensors) {
            const auto role = resolve_role(name);
            require(bool(role),"unknown Qwen tensor "+name);
            require(accepts_format(role,t.format),"wrong FITQ format for "+name);
            if (role.layer != HDLAB_NONE)
                require(t.layer == int(role.layer),"wrong FITQ layer for "+name);
            // The verified consumer plan already charges its input signs.
            if (t.format == Format::Signs) continue;
            if (role.host) {
                if (!table_source) continue;
                require(t.weight && t.weight->columns == ple_width &&
                        (file.is_streamed() ? fitq10::valid_streamed_view(*t.weight) : fitq10::valid_view(*t.weight)),
                        "invalid int8row PLE shard "+name);
                shards_.push_back({shard_id(name),t.weight->rows,t.parts.at("u8").offset,
                                   t.parts.at("scale").offset,source,&file,name});
                continue;
            }
            auto dest = role.name == "vision" ? Destination::Vision :
                        role.sidecar ? Destination::ExternalMtp : Destination::Device;
            if (role.name == "table_const") {
                read_constants(name,t,constants);
                dest = Destination::HostTable;
            }
            uint64_t bytes = 0;
            const bool hc = (name.ends_with("input_mix_weight_down.weight") ||
                               name.ends_with("input_mix_weight_up.weight"));
            const bool shared = fitq10::shared_projection(name);
            const bool row8 = (hc || shared) &&
                (((hc ? convert : convert_shared) && t.format == Format::Exact && t.dtype == "BF16") ||
                 (t.format == Format::Plain8 && t.input_rotation == 1 && t.output_rotation == 1));
            if (row8) {
                require(t.shape.size()==2 && t.shape[1]%16==0,"invalid Plain8 width");
                bytes=fitq10::row8_size(t.shape[0],t.shape[1]);
            } else if (t.format == Format::FitqPacked || t.format == Format::Plain8)
                bytes = file.sm80_plan(name,options_).bytes();
            else if (dest != Destination::HostTable)
                for (auto& [key,part] : t.parts) bytes += part.byte_size();
            auto& sum = dest == Destination::Vision ? w.vision :
                        dest == Destination::ExternalMtp ? w.mtp : w.trunk;
            require(index_.emplace(name,Record{&file,&t,sum,bytes,nullptr,dest,row8}).second,
                    "duplicate FITQ tensor "+name);
            require(checked_add(sum,bytes,sum) && align_up(sum,16,sum),"FITQ W overflow");
        }
    }
    w.digest = hashes.finish();
    if (w.mtp) {
        if (!has_dspark()) w.sidecar_digest = w.digest;
        mtp_bytes_ = w.mtp;
        require(align_up(w.trunk,256,mtp_offset_),"FITQ W extent overflow");
    }
    if (w.vision) {
        w.vision_digest = w.digest;
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES)
        if (o.manifest_vision && !o.encoder) {
            vision_ = std::make_unique<vit::Weights<Tensor>>();
            // W holds the trunk, MTP (when active), vision, DSpark and adapters.
            uint64_t offset{};
            require(align_up(w.trunk,256,offset),"vision base overflow");
            if (o.manifest_draft==4)
                require(checked_add(offset,w.mtp,offset) && align_up(offset,256,offset),"MTP extent overflow");
            for (auto& [name,r]:index_) if (r.destination==Destination::Vision)
                require(checked_add(r.offset,offset,r.offset),"vision extent overflow");
        }
#endif
    }
    std::sort(shards_.begin(),shards_.end(),[](auto& a,auto& b){return a.id < b.id;});
    uint64_t rows = 0;
    for (unsigned i = 0; i < shards_.size(); ++i) {
        require(shards_[i].id == i,"missing or duplicate PLE shard");
#ifdef HDLAB_MODEL_QWEN4_35B
        require(shards_[i].rows == ple_rows/128,"invalid Qwen4 PLE shard height");
#endif
        rows += shards_[i].rows;
    }
    require(rows == ple_rows,"missing or incomplete PLE table");
    for (auto suffix : {"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"}) {
        const auto name = std::string("model.language_model.layers.1.ple.ple_embedding.")+suffix;
        require(index_.contains(name),"missing required tensor "+name);
    }
    PleRows ids;
    require(ple_ids(constants,{},0,ids),"invalid PLE offsets or vocabularies");
    if (o.from_manifest && o.manifest_draft == 4)
        require(has_mtp(),"external-mtp requires a Qwen MTP sidecar");
    if (o.from_manifest && o.manifest_vision && !o.encoder)
        require(w.vision != 0,"vision requested without a vision checkpoint or encoder");
    resolve();
}

void Live::resolve() {
    bool bind_vision=false;
    const std::string base = "model.language_model.";
    auto take = [&](Tensor& dst,const std::string& name,unsigned rows,unsigned cols,
                    bool optional = false,bool flatten = false) {
        auto it = index_.find(name);
        if (optional && it == index_.end()) return;
        require(it != index_.end(),"missing required tensor "+name);
        auto& r = it->second;
        const auto& t = *r.tensor;
        dst.rows = rows;
        dst.cols = cols;
        if (t.format == Format::Exact) {
            require(t.dtype == "F32" || t.dtype == "F16" || t.dtype == "BF16",
                    "unsupported exact format "+name);
            dst.type = t.dtype == "F32" ? Dtype::F32 : t.dtype == "F16" ? Dtype::F16 : Dtype::Bf16;
            const auto width = quant::item_bytes(dst.type);
            const auto& data_part = t.parts.at("data");
            // Norms can span multiple streams, and depthwise filters have
            // a singleton channel axis. Projections always require [out,in].
            const bool matrix = t.shape.size() == 2 && t.shape[0] == rows && t.shape[1] == cols;
            const bool vector = flatten && !t.shape.empty() && (r.file || t.shape.size()==1);
            const bool filter = name.ends_with("conv1d.weight") && t.shape.size() == 3 &&
                t.shape[0] == rows && t.shape[1] == 1 && t.shape[2] == cols;
            uint64_t bytes;
            require((matrix || vector || filter) && checked_mul(uint64_t(rows)*cols,width,bytes) &&
                    (r.row8 || r.bytes == bytes) && data_part.byte_size() == bytes,"wrong shape for "+name);
            if (r.file && !r.file->is_streamed()) {
                if (!fitq10::valid_finite_exact(data_part.bytes, dst.type))
                    throw std::runtime_error("nonfinite exact weight "+name);
            }
        } else {
            require(t.weight && t.weight->rows == rows && t.weight->columns == cols &&
                    (r.row8 || (r.file->is_streamed() ? fitq10::valid_streamed_view(*t.weight) : fitq10::valid_view(*t.weight))),
                    "wrong matrix shape for "+name);
        }
        if (r.row8) dst.type = Dtype::I8;
        r.target = &dst;
    };
#if HDLAB_ENABLE_VISION && defined(HDLAB_QWEN38_FIXED_TILES)
    if (vision_) {
        bind_vision=true;
        auto& v=*vision_;
        const std::string root="model.visual.";
        auto bind=[&](Tensor& dst,std::string name,unsigned n,unsigned k=0) {
            auto& t=*index_.at(root+name).tensor;
            std::vector<uint64_t> shape{n};
            if (k) shape.push_back(k);
            const bool patch=name=="patch_embed.proj.weight";
            if (patch) shape={vit::width,3,2,16,16};
            const bool matrix=k && !patch && name!="pos_embed.weight";
            require(t.shape==shape && ((t.format==Format::Exact && t.dtype=="BF16") ||
                    (matrix && (t.format==Format::Plain8 || t.format==Format::FitqPacked))),
                    "invalid visual parameter "+name);
            take(dst,root+name,k?n:1,k?k:n,false,patch || !k);
        };
        auto affine=[&](auto& a,std::string name,unsigned n,unsigned k=0) {
            bind(a.weight,name+".weight",n,k);
            bind(a.bias,name+".bias",n);
        };
        affine(v.embed,"patch_embed.proj",vit::width,vit::patch);
        bind(v.position,"pos_embed.weight",48*48,vit::width);
        for (unsigned i=0;i<vit::depth;++i) {
            auto& l=v.blocks[i];
            auto pre="blocks."+std::to_string(i)+".";
            affine(l.norm1,pre+"norm1",vit::width);
            affine(l.qkv,pre+"attn.qkv",3*vit::width,vit::width);
            affine(l.proj,pre+"attn.proj",vit::width,vit::width);
            affine(l.norm2,pre+"norm2",vit::width);
            affine(l.fc1,pre+"mlp.linear_fc1",vit::intermediate,vit::width);
            affine(l.fc2,pre+"mlp.linear_fc2",vit::width,vit::intermediate);
        }
        affine(v.norm,"merger.norm",vit::width);
        affine(v.fc1,"merger.linear_fc1",vit::merged,vit::merged);
        affine(v.fc2,"merger.linear_fc2",vit::output,vit::merged);
    }
#endif
    take(embed_,base+"embed_tokens.weight",vocab,hidden);
    take(head_,"lm_head.weight",vocab,hidden);
    auto vector = [&](Tensor& dst,const std::string& name,unsigned size,bool optional = false) {
        take(dst,name,1,size,optional,true);
    };
    vector(norm_,base+"norm.weight",hidden,true);
    auto mixer = [&](Mixer& m,const std::string& pre,bool inject) {
        const auto down = pre+"input_mix_weight_down.weight";
        auto it = index_.find(down);
        require(it != index_.end() && it->second.tensor->shape.size() == 2,
                "missing or invalid mixer "+down);
        auto rank = it->second.tensor->shape.front();
#ifdef HDLAB_MODEL_QWEN4_35B
        require(rank == hidden/8,"invalid Qwen4 HC rank");
#endif
        require(rank && rank <= hidden,"unsupported HC rank");
        vector(m.norm,pre+"hc_norm.weight",4*hidden);
        take(m.down,down,rank,4*hidden);
        take(m.up,pre+"input_mix_weight_up.weight",4*hidden,rank);
        if (inject) take(m.inject,pre+"block_inject_weight.weight",4,4*hidden);
    };
    mixer(final_,base+"hyper_connection_mixer.",false);
    if (has_mtp()) {
        mixer(mtp_final_,"mtp.hyper_connection_mixer.",false);
        take(mtp_h_,"mtp.fc_hidden.weight",hidden,hidden);
        take(mtp_e_,"mtp.fc_embedding.weight",hidden,hidden);
        vector(norm_h_,"mtp.pre_fc_norm_hidden.weight",hidden);
        vector(norm_e_,"mtp.pre_fc_norm_embedding.weight",hidden);
        vector(mtp_norm_,"mtp.norm.weight",hidden,true);
    }
    for (unsigned i = 0; i < layers+has_mtp(); ++i) {
        auto& l = layers_[i];
        auto pre = i == layers ? "mtp.layers.0." : base+"layers."+std::to_string(i)+".";
        mixer(l.attn,pre+"attn_hyper_connection.",true);
        mixer(l.mlp,pre+"mlp_hyper_connection.",true);
        vector(l.input_norm,pre+"input_layernorm.weight",hidden,true);
        vector(l.post_norm,pre+"post_attention_layernorm.weight",hidden,true);
        if (i == ple_layer) {
            take(ple_key_,pre+"ple.key_proj.weight",4*hidden,hidden);
            take(ple_value_,pre+"ple.value_proj.weight",hidden,hidden);
            vector(ple_nk_,pre+"ple.norm_key.weight",4*hidden);
            vector(ple_nq_,pre+"ple.norm_query.weight",4*hidden);
            vector(ple_nc_,pre+"ple.norm_conv.weight",4*hidden);
            take(ple_conv_,pre+"ple.conv1d.weight",4*hidden,4);
        }
        if (i%4 == 3 || i == layers) {
            auto a = pre+"self_attn.";
            take(l.q,a+"q_proj.weight",2*q_heads*head_dim,hidden);
            take(l.k,a+"k_proj.weight",kv_heads*head_dim,hidden);
            take(l.v,a+"v_proj.weight",kv_heads*head_dim,hidden);
            take(l.out,a+"o_proj.weight",hidden,q_heads*head_dim);
            vector(l.q_norm,a+"q_norm.weight",head_dim);
            vector(l.k_norm,a+"k_norm.weight",head_dim);
            take(l.index,a+"indexer.index_qk_proj.weight",5*index_dim,hidden);
            vector(l.iq_norm,a+"indexer.q_layernorm.weight",index_dim);
            vector(l.ik_norm,a+"indexer.k_layernorm.weight",index_dim);
        } else {
            auto a = pre+"linear_attn.";
            take(l.qkv,a+"in_proj_qkv.weight",channels,hidden);
            take(l.z,a+"in_proj_z.weight",gdn_heads*state_dim,hidden);
            take(l.a,a+"in_proj_a.weight",gdn_heads,hidden);
            take(l.b,a+"in_proj_b.weight",gdn_heads,hidden);
            take(l.conv,a+"conv1d.weight",channels,4);
            vector(l.decay,a+"A_log",gdn_heads);
            vector(l.bias,a+"dt_bias",gdn_heads);
            vector(l.gdn_norm,a+"norm.weight",state_dim);
            take(l.out,a+"out_proj.weight",hidden,gdn_heads*state_dim);
        }
        auto m = pre+"mlp.";
        take(l.router,m+"gate.weight",experts,hidden);
        take(l.shared_router,m+"shared_expert_gate.weight",1,hidden);
        take(l.shared_gate,m+"shared_expert.gate_proj.weight",shared_width,hidden);
        take(l.shared_up,m+"shared_expert.up_proj.weight",shared_width,hidden);
        take(l.shared_down,m+"shared_expert.down_proj.weight",hidden,shared_width);
        require((l.shared_gate.type==Dtype::I8)==(l.shared_up.type==Dtype::I8) &&
                (l.shared_gate.type==Dtype::I8)==(l.shared_down.type==Dtype::I8),
                "incomplete shared Plain8 projections");
#ifdef HDLAB_MODEL_QWEN4_35B
        if (hf_) {
            take(l.stacked_gu,m+"experts.gate_up_proj",experts*2*expert_width,hidden);
            take(l.stacked_down,m+"experts.down_proj",experts*hidden,expert_width);
            continue;
        }
#endif
        for (unsigned e = 0; e < experts; ++e) {
            auto expert = m+"experts."+std::to_string(e)+".";
            take(l.expert[e].gate_up,expert+"gate_up",2*expert_width,hidden);
            take(l.expert[e].down,expert+"down",hidden,expert_width);
        }
    }
    for (const auto& [name,r] : index_)
        require(r.target || r.destination == Destination::HostTable ||
                (!bind_vision && r.destination == Destination::Vision),"unused Qwen tensor "+name);
}

bool Live::ram_shard_mapping(size_t shard,unsigned part,void*& base,size_t& bytes,
                             const uint8_t*& data) const noexcept {
    if (shard >= ram_shards_.size() || part >= 2 || !ram_shards_[shard]) return false;
    const auto& m = ram_shards_[shard]->map[part];
    if (!m.base || !m.bytes || !m.data) return false;
    base = m.base;
    bytes = m.bytes;
    data = m.data;
    return true;
}

DispatchStatus Live::lookup(std::span<const uint64_t> ids,uint64_t generation,MatrixView output,
                            Workspace scratch) {
#ifdef HDLAB_MODEL_QWEN4_35B
    if (hf_) {
        if (output.rows != ids.size() || !output.data || output.dtype != Dtype::F32 ||
            output.columns != ple_width || output.stride_bytes < ple_width*4 ||
            output.stride_bytes%4 || uintptr_t(output.data)%4 ||
            output.rows > output.bytes/output.stride_bytes) return DispatchStatus::Invalid;
        constexpr unsigned height = ple_rows/128;
        auto* dst = static_cast<uint8_t*>(output.data);
        // ple_ids has already applied the integer multipliers to token IDs.
        for (auto row : ids) {
            if (row >= ple_rows) return DispatchStatus::Invalid;
            auto src = bf16_rows_[row/height]+(row%height)*ple_width*2;
            for (unsigned j=0;j<ple_width;++j)
                reinterpret_cast<float*>(dst)[j] = quant::from_bf16(quant::load16(src+2*j));
            dst += output.stride_bytes;
        }
        return DispatchStatus::Ok;
    }
#endif
    size_t first = 0;
    for (const auto& store : tables_) {
        const auto& t = store->descriptor();
        size_t end = first;
        while (end < ids.size() && ids[end] < t.first_row+t.row_count) ++end;
        if (end == first) continue;
        auto slice = output;
        slice.data = static_cast<uint8_t*>(output.data)+first*output.stride_bytes;
        slice.rows = end-first;
        slice.bytes = slice.rows*slice.stride_bytes;
        auto status = store->lookup(ids.subspan(first,end-first),generation,slice,scratch);
        if (status != DispatchStatus::Ok) return status;
        first = end;
    }
    return first == ids.size() ? DispatchStatus::Ok : DispatchStatus::Invalid;
}
} // namespace hdlab::qwen38
