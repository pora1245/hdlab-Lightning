#include "check.hpp"
#include "quant/fitq10/plain8_rows.hpp"
#include <filesystem>
#include <fstream>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace hdlab::fitq10;
namespace fs = std::filesystem;

namespace {
// Use the independent canonical writer and hashlib. Powers of two permit a
// known-answer native file, including a zero row and negative signed codes.
constexpr auto fixture=R"PY(
import json, hashlib, pathlib, runpy, struct, subprocess, sys
root=pathlib.Path(sys.argv[1])
writer=runpy.run_path(sys.argv[2])
write=writer['write']
write.__globals__['dst']=root
src={}
for name,data in [('a',b'123'),('m',bytes(range(256))*65537),('z',b'last')]:
    src[name]=(writer['record']('exact',[len(data)],dtype='U8'),{'data':data})
src['layers.0.mlp.shared_expert_gate.weight']=(writer['record']('exact',[1,128],dtype='BF16'),{'data':bytes(256)})
native=src.copy()
for side,n,k in [('down',256,512),('up',512,256),('gate_proj',96,128),('up_proj',96,128),('down_proj',128,96)]:
    role='input_mix_weight_'+side+'.weight'
    key='layers.0.hc.'+role
    if side.endswith('_proj'):
        role=side+'.weight'
        key='layers.0.mlp.shared_expert.'+role
    fields=dict(shape=[n,k],role=role,layer=0)
    scales=[1.]+[2.**(-i%8-6) for i in range(1,n)]
    codes=[0 if i==0 else 127 if j==0 else (i*13+j*17)%255-127 for i in range(n) for j in range(k)]
    raw=b''.join(struct.pack('<f',x*scales[i//k])[2:] for i,x in enumerate(codes))
    src[key]=(dict(fields,kind='exact',dtype='BF16'),{'data':raw})
    native[key]=(dict(fields,kind='plain8',rot_in=1,rot_out=1,sign_in=None),
                 {'i8':bytes(x%256 for x in codes),'s_row':struct.pack(f'<{n}f',*scales)})
write('input',src)
write('expected',native)
write('shared_only',{key:(native[key] if '.shared_expert.' in key else src[key]) for key in src})
def repack(name,dest,*args):
    subprocess.run([sys.argv[3],'--input',root/name,'--output',root/dest,*args],check=True)
    data=(root/dest).read_bytes()
    assert (root/(dest+'.sha256')).read_text()==hashlib.sha256(data).hexdigest()+'  '+dest+'\n'
    header=json.loads(data[16:16+struct.unpack_from("<Q",data,8)[0]])
    assert (root/(dest+".weights_sha256")).read_text()==header["meta"]["weights_sha256"]+"\n"
    return data
assert repack('input.fitq','copy.fitq')==(root/'input.fitq').read_bytes()
assert repack('input.fitq','shared.fitq','--shared-plain8')==(root/'shared_only.fitq').read_bytes()
result=repack('input.fitq','model.fitq','--hc-plain8','--shared-plain8','--threads','3')
assert result==(root/'expected.fitq').read_bytes()
assert repack('model.fitq','again.fitq','--hc-plain8')==result
# A bad untouched tensor must fail verification and leave no published output.
with (root/'input.fitq').open('r+b') as f:
    f.seek(-1,2)
    f.write(b'!')
bad=root/'bad.fitq'
assert subprocess.run([sys.argv[3],'--input',root/'input.fitq','--output',bad,'--hc-plain8']).returncode
assert not bad.exists() and not (root/'bad.fitq.sha256').exists()
write('input',src)
)PY";

std::vector<uint8_t> stage(const Tensor& t) {
    std::vector<uint8_t> w(row8_size(t.shape[0],t.shape[1]));
    uint64_t offset=0;
    for (const auto& [key,p] : t.parts) {
        stage_rows8(t,offset,p.bytes,[&](uint64_t dst,Bytes bytes) {
            CHECK(dst+bytes.size()<=w.size());
            std::memcpy(w.data()+dst,bytes.data(),bytes.size());
        });
        offset+=p.byte_size();
    }
    return w;
}
}

int main(int argc,char** argv) {
#ifdef _WIN32
    CHECK(argc==4);
    const auto dir = fs::temp_directory_path() / ("fitq-repack-" + std::to_string(_getpid()));
    CHECK(fs::create_directory(dir));
    const auto script = dir / "fixture.py";
    CHECK(std::ofstream(script, std::ios::binary) << fixture);
    // The CRT joins spawn arguments with spaces. Quote each path separately.
    auto quote = [](const fs::path& p) { return L"\"" + p.wstring() + L"\""; };
    CHECK(_wspawnl(_P_WAIT, fs::path(argv[3]).c_str(), quote(argv[3]).c_str(), L"-B",
                   quote(script).c_str(), quote(dir).c_str(), quote(argv[2]).c_str(),
                   quote(argv[1]).c_str(), nullptr) == 0);
#else
    CHECK(argc==3);
    char path[]="/tmp/fitq-repack-XXXXXX";
    CHECK(mkdtemp(path));
    const fs::path dir(path);
    const auto pid=fork();
    CHECK(pid>=0);
    if (!pid) {
        execlp("python3","python3","-B","-c",fixture,path,argv[2],argv[1],nullptr);
        _exit(127);
    }
    int status;
    CHECK(waitpid(pid,&status,0)==pid && status==0);
#endif
    auto src=Container::open((dir/"input.fitq").string(),{.allow_unpinned=true});
    const auto model=dir/"model.fitq";
    std::vector<uint8_t> data(fs::file_size(model));
    CHECK(std::ifstream(model,std::ios::binary).read(reinterpret_cast<char*>(data.data()),data.size()));
    const auto original=fs::file_size(dir/"input.fitq");
    CHECK(data.size()<original);
    for (auto mode : {VerifyMode::Immediate,VerifyMode::Streamed}) {
        auto dst=Container::parse(data,{.verify=mode,.allow_unpinned=true});
        CHECK(dst.tensors.size()==src.tensors.size());
        size_t saved=0;
        for (const auto& [name,t] : src.tensors) {
            const auto& out=dst.tensors.at(name);
            if (t.dtype=="BF16" && !name.ends_with("shared_expert_gate.weight")) {
                CHECK(out.format==hdlab::QuantFormatId::Plain8);
                CHECK(out.input_rotation==1 && out.output_rotation==1);
                CHECK(stage(t)==stage(out));
                saved+=t.shape[0]*(t.shape[1]-4);
            } else {
                CHECK(std::ranges::equal(t.parts.at("data").bytes,out.parts.at("data").bytes));
            }
        }
        auto start=[](const Container& c){ return c.tensors.at("a").parts.at("data").offset; };
        CHECK(original-start(src)==data.size()-start(dst)+saved);
    }
    auto streamed=Container::open(model.string(),{.verify=VerifyMode::Streamed,.allow_unpinned=true});
    CHECK(streamed.is_streamed());
    // Share both file handles, including a read across the final direct-I/O
    // boundary. Compare with the independently read binary image.
    {
        std::vector<std::jthread> readers;
        for (size_t i=0; i<24; ++i) readers.emplace_back([&,i] {
            Container::StreamScratch scratch;
            constexpr size_t len=8193;
            auto* buffer=scratch.ensure_io(len+8192);
            CHECK(reinterpret_cast<uintptr_t>(buffer)%4096==0);
            for (const auto offset : {i*4097, data.size()-len-i}) {
                for (bool warm : {true,false}) {
                    const auto delta=streamed.pread_raw_into(buffer,scratch.io_cap,offset,len,warm);
                    CHECK(delta+len<=scratch.io_cap);
                    CHECK(!std::memcmp(buffer+delta,data.data()+offset,len));
                }
            }
        });
    }
    streamed.finalize_stream(3);
    streamed = Container{};
    src = Container{};
    fs::remove_all(dir);
    std::cout << "FITQ repack checks passed\n";
}
