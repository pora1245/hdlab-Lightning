#include "check.hpp"
#include "quant/fitq10/plain8_rows.hpp"
#include <filesystem>
#include <fstream>
#include <sys/wait.h>
#include <unistd.h>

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
native=src.copy()
for side,n,k in [('down',256,512),('up',512,256)]:
    role='input_mix_weight_'+side+'.weight'
    key='layers.0.hc.'+role
    fields=dict(shape=[n,k],role=role,layer=0)
    scales=[1.]+[2.**(-i%8-6) for i in range(1,n)]
    codes=[0 if i==0 else 127 if j==0 else (i*13+j*17)%255-127 for i in range(n) for j in range(k)]
    raw=b''.join(struct.pack('<f',x*scales[i//k])[2:] for i,x in enumerate(codes))
    src[key]=(dict(fields,kind='exact',dtype='BF16'),{'data':raw})
    native[key]=(dict(fields,kind='plain8',rot_in=1,rot_out=1,sign_in=None),
                 {'i8':bytes(x%256 for x in codes),'s_row':struct.pack(f'<{n}f',*scales)})
write('input',src)
write('expected',native)
def repack(name,dest,*args):
    subprocess.run([sys.argv[3],'--input',root/name,'--output',root/dest,*args],check=True)
    data=(root/dest).read_bytes()
    assert (root/(dest+'.sha256')).read_text()==hashlib.sha256(data).hexdigest()+'  '+dest+'\n'
    header=json.loads(data[16:16+struct.unpack_from("<Q",data,8)[0]])
    assert (root/(dest+".weights_sha256")).read_text()==header["meta"]["weights_sha256"]+"\n"
    return data
assert repack('input.fitq','copy.fitq')==(root/'input.fitq').read_bytes()
result=repack('input.fitq','model.fitq','--hc-plain8','--threads','3')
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
    auto src=Container::open(dir/"input.fitq",{.allow_unpinned=true});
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
            if (t.dtype=="BF16") {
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
    auto streamed=Container::open(model,{.verify=VerifyMode::Streamed,.allow_unpinned=true});
    CHECK(streamed.is_streamed());
    streamed.finalize_stream(3);
    fs::remove_all(dir);
    std::cout << "FITQ repack checks passed\n";
}
