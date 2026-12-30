// SPDX-License-Identifier: Apache-2.0
#pragma once
// Replay the DP rank's owned rows and the sparse EP fixture independently.
// Widths and per-layer codes come from the same manifest as the M1 test.
namespace multi {
static void run(const char* path, unsigned rank, unsigned tp, unsigned sms, cudaStream_t st) {
    std::ifstream file(path);
    unsigned layers,h,r,kv,q,o,groups,d,k;
    float clamp;
    constexpr unsigned rows=32;
    if (!(file>>layers>>h>>r>>kv>>q>>o>>groups>>d>>k>>clamp) ||
        !layers || !tp || rows%tp || !k || !groups || groups>8 || q%(128*groups) ||
        o%(128*groups) || h%128 || r%128 || kv%128 || d%128 ||
        !h || !r || !kv || !q || !o || !d) std::exit(2);
    const unsigned m=rows/tp;
    auto code = [&] {
        std::string str;
        file >> str;
        const Code c = str=="plain8" ? Code::plain8 : parse_code(str);
        if (c==Code::invalid) std::exit(2);
        return c;
    };
    Arena mem;
    std::mt19937 gen(732);
    const unsigned width=std::max({h,r,kv,q,o,d});
    auto signs = [&] {
        std::vector<unsigned> v(width/32);
        for (auto& x:v) x=gen();
        return mem.put(v);
    };
    auto* basis=signs();
    auto* scale=mem.put(std::vector<float>(width,1.f/std::sqrt(float(h))));
    std::vector<BF> host(size_t(rows)*width);
    for (auto& x:host) x=float(int(gen()%2049)-1024)/1024.f;
    auto* input=mem.put(host);
    auto view=[](BF* p,unsigned n,unsigned cols,unsigned pitch=0) {
        if (!pitch) pitch=cols;
        return MatrixView{p,2ull*n*pitch,2ull*pitch,n,cols,16,Dtype::Bf16};
    };
    auto& policy=decode_state();
    const auto saved=policy;
    policy={true,true,saved.resident};
    policy.m1=saved.m1;
    policy.tickets=mem.alloc<unsigned>(2*DecodePolicy::ticket_count);
    check(cudaMemsetAsync(policy.tickets,0,8*DecodePolicy::ticket_count,st));
    const auto bytes=moe_device_workspace_bytes(rows,h,d,k)+size_t(width)*rows*32;
    Workspace ws{mem.alloc<uint8_t>(bytes),bytes,st};
    uint64_t payload=0;
    auto weight = [&](unsigned n,unsigned cols,Code c,const unsigned* sign) {
        const unsigned count=unsigned(size_t(n)*cols/256*geometry(c).W);
        auto* p=mem.alloc<uint32_t>(count);
        m1::fill<<<(count+255)/256,256,0,st>>>(p,count,gen());
        check(cudaGetLastError());
        payload+=4ull*count;
        return Fitq20Weight{p,scale,sign,signs(),n,cols,c,
                            std::bit_cast<float>(geometry(c).unit_bits),128,128,128,1};
    };
    const unsigned stride=m*(r+q+o+h)+rows*kv;
    auto* dense=mem.alloc<BF>(size_t(layers)*stride);
    std::vector<m1::Layer> all(layers);
    for (unsigned l=0;l<layers;++l) {
        auto& a=all[l];
        auto* y=dense+size_t(l)*stride;
        a.pair.segments[0]={weight(r,h,code(),basis),view(y,m,r)};
        a.pair.segments[1]={weight(kv,h,code(),signs()),view(y+m*r,rows,kv)};
        a.qb=weight(q,r,code(),basis);
        a.q=view(y+m*r+rows*kv,m,q);
        const auto oa=code();
        for (unsigned g=0;g<groups;++g)
            if (!a.oa.append(weight(o/groups,q/groups,oa,basis),
                    view(y+m*(r+q)+rows*kv+g*(o/groups),m,o/groups,o))) std::exit(2);
        a.ob=weight(h,o,code(),basis);
        a.o=view(y+stride-m*h,m,h);
        for (unsigned i=0;i<2*k;++i) code();
    }
    check(cudaStreamSynchronize(nullptr));
    check(cudaStreamSynchronize(st));
    m1::compare(dense,size_t(layers)*stride,layers,[&] {
        for (const auto& a:all) {
            for (unsigned i=0;i<2;++i) {
                const auto& s=a.pair.segments[i];
                check(linear(view(input,s.output.rows,h),s.weight,s.output,ws,sms));
            }
            check(linear(view(input,m,r),a.qb,a.q,ws,sms));
            check(linear_independent(view(input,m,q),a.oa,ws,sms));
            check(linear(view(static_cast<BF*>(a.oa.segments[0].output.data),m,o),a.ob,a.o,ws,sms));
        }
    },"dense_dp_m16_ms",rank,"dp",payload,st,rows);

    // Same 152-expert union as routed_real(32) at 41b27e6. In the EP
    // control every second ID is remote. Use distinct physical weights.
    constexpr unsigned experts=152;
    payload=0;
    std::vector<Fitq20ExpertSlot> table;
    std::vector<int> map(2*experts,-1),ids(rows*k);
    for (unsigned i=0;i<experts;++i) {
        map[i]=i;
        table.push_back({weight(d,h,Code::fq2p5,basis),weight(d,h,Code::fq2p5,basis),
                         weight(h,d,Code::fq2p5,signs())});
    }
    auto* device=mem.put(table);
    auto* mapping=mem.put(map);
    auto* scores=mem.put(std::vector<float>(rows*k,1.f/k));
    auto* out=mem.alloc<float>(rows*h);
    MatrixView y{out,4ull*rows*h,4ull*h,rows,h,16,Dtype::F32};
    for (bool local : {false,true}) {
        for (unsigned i=0;i<ids.size();++i) {
            const unsigned id=i%experts;
            ids[i]=int(local || !(id&1) ? id : experts+id);
        }
        auto* routes=mem.put(ids);
        check(cudaStreamSynchronize(nullptr));
        check(cudaStreamSynchronize(st));
        m1::compare(out,rows*h,1,[&] {
            check(moe_routed_forward_device(view(input,rows,h),y,routes,mapping,scores,device,
                rows,k,h,d,experts,1.5f,basis,128,nullptr,128,128,ws,st,sms,route_family(table)));
        },"stream_m8_fq2p5_ms",rank,local ? "all_local" : "ep",local ? payload : payload/2,st,rows);
    }
    policy=saved;
}
} // namespace multi
