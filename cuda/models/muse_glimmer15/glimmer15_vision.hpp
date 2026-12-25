#pragma once
#include "quant/fitq10/fitq10_loader.hpp"
#include <array>
#include <cstring>
#include <stdexcept>

namespace hdlab::glimmer15::vision {
// Groups 0 and 51..53 are the patch embedder and three adapter matrices.
// A group's offsets are identical in a resident arena and a staging bank.
struct Param {
    std::string name;
    uint64_t offset{}, size{};
    fitq10::Sm80Weight plan{};
    unsigned n{}, k{};
    bool packed{};
};
struct Group {
    std::vector<Param> params;
    uint64_t start{}, bytes{};
};
struct Layout {
    std::array<Group,54> groups{};
    uint64_t bytes{}, bank{};
    fitq10::RepackOptions options{};
    static fitq10::Container open(const std::string& path, bool probe) {
        fitq10::ReadOptions ro{};
        ro.allow_unpinned = true;
        if (probe) ro.verify = fitq10::VerifyMode::Streamed;
        return fitq10::Container::open(path, ro);
    }
    Layout(const fitq10::Container& c, fitq10::Mode mode) {
        options.mode = mode;
        const std::string base = "model.vision_tower.";
        unsigned count = 0;
        for (int i=0;i<54;++i) {
            auto& g = groups[i];
            g.start = bytes;
            auto add = [&](std::string name, unsigned n, unsigned k=0, bool packed=false, bool position=false) {
                auto& t = c.tensors.at(name);
                std::vector<uint64_t> shape{n};
                if (k) shape.push_back(k);
                const bool t4 = t.code==fitq10::Code::t4 && t.weight;
                const bool exact = t.format==QuantFormatId::Exact && t.dtype=="BF16" &&
                                   t.parts.at("data").byte_size()==2ull*n*(k?k:1);
                if (t.shape!=shape || !(exact || ((packed || position) && t4)))
                    throw std::runtime_error("invalid Glimmer vision parameter "+name);
                Param p{name,g.bytes,2ull*n*(k?k:1)};
                p.n=n;
                p.k=k;
                p.packed=packed && t4;
                if (p.packed) {
                    p.plan=c.sm80_plan(name,options);
                    p.size=p.plan.bytes();
                }
                g.bytes+=(p.size+255)&~255ull;
                g.params.push_back(std::move(p));
                ++count;
            };
            auto norm = [&](std::string s) {add(s+".weight",1536); add(s+".bias",1536);};
            if (!i) {
                add(base+"patch_embedder.patch_embedding.weight",1536,1176);
                add(base+"patch_embedder.position_embedding_table.weight",1024,1536,false,true);
                norm(base+"ln_pre");
                norm(base+"ln_post");
            } else if(i<=50) {
                auto l=base+"layers."+std::to_string(i-1)+".";
                norm(l+"norm1"); norm(l+"norm2");
                auto linear=[&](std::string s,unsigned n,unsigned k) {
                    add(l+s+".weight",n,k,true); add(l+s+".bias",n);
                };
                for(auto s:{"attn.q_proj","attn.k_proj","attn.v_proj","attn.proj"})
                    linear(s,1536,1536);
                linear("mlp.fc1",8960,1536);
                linear("mlp.fc2",1536,8960);
            } else if(i==51) add("model.vision_adapter.fc1.weight",4096,6144,true);
            else if(i==52) add("model.vision_adapter.fc2.weight",4096,4096,true);
            else add("model.vision_projection.weight",6656,4096,true);
            bytes+=g.bytes;
            bank=std::max(bank,g.bytes);
        }
        if(count!=809) throw std::runtime_error("incomplete Glimmer vision layout");
        for(auto& [name,t]:c.tensors) if(t.format==QuantFormatId::Signs) ++count;
        if(count!=c.tensors.size()) throw std::runtime_error("unexpected Glimmer vision tensors");
    }
    void load(const fitq10::Container& c, uint8_t* host) const {
        std::vector<uint8_t> strip(fitq10::min_strip_bytes);
        for(auto& g:groups) for(auto& p:g.params) {
            auto dst=host+g.start+p.offset;
            auto& t=c.tensors.at(p.name);
            if(p.packed) {
                c.repack_sm80(p.name,strip,[&](uint64_t off,fitq10::Bytes b) {
                    if(off>p.size || b.size()>p.size-off) return false;
                    std::memcpy(dst+off,b.data(),b.size());
                    return true;
                },options);
            } else if(t.format==QuantFormatId::Exact) {
                std::memcpy(dst,t.parts.at("data").bytes.data(),p.size);
            } else {
                std::vector<float> table(1024*1536);
                if(!fitq10::decode_matrix(*t.weight,table)) throw std::runtime_error("invalid position table");
                for(size_t j=0;j<table.size();++j) {
                    uint32_t u;
                    std::memcpy(&u,&table[j],4);
                    reinterpret_cast<uint16_t*>(dst)[j]=(u+0x7fff+((u>>16)&1))>>16;
                }
            }
        }
    }
};
}
