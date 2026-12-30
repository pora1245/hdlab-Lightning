// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <fstream>
#include <string>

// One graph per arm with independent layer weights. Feed actual BF16
// intermediates through both projection chains, including query RMSNorm.
// Attention, routing, communication and allocation are outside the events.
namespace m1 {
__global__ void fill(uint32_t* dst, unsigned n, unsigned seed) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    unsigned v = seed + j;
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    dst[j] = v ^ (v >> 16);
}

__global__ void normalize_reference(BF* x, const BF* w, unsigned width) {
    __shared__ float sum[256];
    const unsigned t = threadIdx.x;
    float v = 0.f;
    for (unsigned i=t; i<width; i+=256) v += float(x[i])*float(x[i]);
    sum[t] = v;
    for (unsigned n=128; n; n>>=1) {
        __syncthreads();
        if (t<n) sum[t] += sum[t+n];
    }
    __syncthreads();
    for (unsigned i=t; i<width; i+=256)
        x[i] = float(x[i])*rsqrtf(sum[0]/width + 1e-20f)*float(w[i]);
}

struct Layer {
    SegTab pair{}, oa{};
    Fitq20Weight qb{}, ob{};
    MatrixView q{}, o{};
    const Fitq20ExpertSlot* experts{};
    RouteFamily low{};
};

template<class T>
void compare(T* out, size_t count, unsigned layers, auto enqueue, const char* name,
             int rank, const char* mode, uint64_t payload, cudaStream_t stream, unsigned rows=1) {
    auto& policy = decode_state();
    const bool multi = rows > 1;
    const bool dp = !std::strcmp(mode,"dp");
    const double tolerance = multi && !dp ? 1.e-3 : .01;
    cudaGraphExec_t exec[2]{};
    std::vector<T> ref(count), got(count);
    for (int arm = 0; arm < 2; ++arm) {
        policy.m1_dense = policy.m1_routed = arm;
        policy.dense16 = policy.prefetch8 = !multi || arm;
        policy.tiles16 = policy.wave16 = policy.streamed = 0;
        policy.compact_dense = policy.compact_gate = policy.fused_down = 0;
        policy.fused_norm = policy.fused_pack = policy.prepacked_hits = 0;
        policy.low_gate = policy.low_down = 0;
        policy.gate_wave = policy.down_wave = policy.dense_wave = 0;
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueue();
        check(cudaStreamEndCapture(stream, &graph));
        if (multi && (dp ? policy.tiles16 != arm*5*layers || policy.wave16 != policy.tiles16
                         : policy.streamed != layers)) {
            std::fprintf(stderr,"incomplete multi path arm=%d tiles16=%u wave16=%u stream8=%u\n",
                         arm,policy.tiles16,policy.wave16,policy.streamed);
            std::exit(4);
        }
        if (!multi && arm && (std::strcmp(mode,"tp")==0 ? policy.compact_dense != 4*layers ||
                    policy.fused_norm != layers || policy.fused_pack != layers ||
                    policy.prepacked_hits != 4*layers :
                    policy.fused_down != layers || policy.compact_gate != layers)) {
            std::fprintf(stderr,"incomplete M1 path dense=%u gate=%u down=%u\n",
                         policy.compact_dense, policy.compact_gate, policy.fused_down);
            std::exit(4);
        }
        check(cudaGraphInstantiate(&exec[arm],graph,0));
        check(cudaGraphDestroy(graph));
        check(cudaMemsetAsync(out,0xff,count*sizeof(T),stream));
        check(cudaGraphLaunch(exec[arm],stream));
        check(cudaStreamSynchronize(stream));
        check(cudaMemcpy(arm ? got.data() : ref.data(),out,count*sizeof(T),cudaMemcpyDeviceToHost));
    }
    double norm=0, err=0, max_abs=0;
    for (size_t j=0;j<count;++j) {
        const double v = float(ref[j]), diff = v - float(got[j]);
        norm += v*v;
        max_abs=std::max(max_abs,std::abs(diff));
        err += diff*diff;
    }
    const double rel = std::sqrt(err/norm);
    if (!(norm>0) || !std::isfinite(rel) || rel>tolerance) {
        std::fprintf(stderr,"%s parity failed mode=%s rel_l2=%g\n",name,mode,rel);
        std::exit(3);
    }
    cudaEvent_t first{}, last{};
    check(cudaEventCreate(&first));
    check(cudaEventCreate(&last));
    // Heat both arms equally before recording short event intervals.
    for (unsigned i=0; i<32; ++i) check(cudaGraphLaunch(exec[i%2],stream));
    check(cudaStreamSynchronize(stream));
    std::vector<float> samples[2];
    for (int i=0;i<24;++i) {
        const int arm = (i ^ (i>>1)) & 1;
        check(cudaEventRecord(first,stream));
        check(cudaGraphLaunch(exec[arm],stream));
        check(cudaEventRecord(last,stream));
        check(cudaEventSynchronize(last));
        float ms{};
        check(cudaEventElapsedTime(&ms,first,last));
        if (i>=2) samples[arm].push_back(ms);
    }
    // A stale ticket or partial can be invisible on a first replay.
    check(cudaMemsetAsync(out,0xff,count*sizeof(T),stream));
    check(cudaGraphLaunch(exec[1],stream));
    check(cudaStreamSynchronize(stream));
    auto replay=readback(out,count);
    auto tickets=readback(policy.tickets,2*DecodePolicy::ticket_count);
    double drift=0, replay_error=0;
    for (size_t j=0; j<count; ++j) {
        const double d=float(replay[j])-float(got[j]), e=float(replay[j])-float(ref[j]);
        drift += d*d;
        replay_error += e*e;
    }
    // Dense BF16 remains exact across replays. Atomic FP32 addition can
    // reorder slot terms, but must still agree within FP32 rounding noise.
    const double replay_l2 = std::sqrt(drift/norm);
    if (!(replay_l2 <= (std::is_same_v<T,float> ? 1.e-6 : 0.)) ||
        !(std::sqrt(replay_error/norm) <= tolerance) ||
        std::any_of(tickets.begin(),tickets.end(),[](unsigned n){ return n!=0; })) {
        std::fprintf(stderr,"%s replay mismatch or stale ticket mode=%s\n",name,mode);
        std::exit(3);
    }
    for (auto& v : samples) std::sort(v.begin(),v.end());
    const float a=samples[0][5], b=samples[1][5];
    std::printf("%s=%.6f baseline_ms=%.6f saved_ms=%.6f rank=%d mode=%s layers=%u "
                "weight_bytes=%llu rel_l2=%.6g samples=11 replay_l2=%.6g "
                "low_gate=%u low_down=%u q_pack=%u o_pack=%u wave_dense=%u wave_gate=%u wave_down=%u "
                "low_resident=%u/%u rows=%u max_abs=%.6g tiles16=%u wave16=%u stream8=%u\n",
                name,b,a,a-b,rank,mode,layers,(unsigned long long)payload,rel,replay_l2,
                policy.low_gate,policy.low_down,policy.fused_norm,policy.fused_pack,
                policy.dense_wave,policy.gate_wave,policy.down_wave,policy.m1.gate[1],policy.m1.down[1],
                rows,max_abs,policy.tiles16,policy.wave16,policy.streamed);
    check(cudaEventDestroy(first));
    check(cudaEventDestroy(last));
    for (auto e : exec) check(cudaGraphExecDestroy(e));
}

static void run(const char* path, unsigned rank, unsigned tp, unsigned sms, cudaStream_t st) {
    std::ifstream file(path);
    unsigned layers,h,r,kv,q,o,groups,d,k;
    float clamp;
    if (!(file>>layers>>h>>r>>kv>>q>>o>>groups>>d>>k>>clamp) ||
        !layers || !groups || !tp || !k || k>8 || k%tp || groups%tp || groups/tp<2 ||
        groups/tp>8 || d%(128*tp) || q%(128*groups) || o%(128*groups) ||
        h%128 || r%128 || kv%128 || !h || !r || !kv || !q || !o || !d) std::exit(2);
    auto code = [&] {
        std::string str;
        file >> str;
        const Code c = str=="plain8" ? Code::plain8 : parse_code(str);
        if (c==Code::invalid) std::exit(2);
        return c;
    };
    Arena mem;
    std::mt19937 gen(1729);
    const unsigned width=std::max({h,r,q,o,d});
    auto words = [&](unsigned n) {
        std::vector<unsigned> v(n);
        for (auto& x : v) x=gen();
        return mem.put(v);
    };
    auto* signs=words(width/32);
    auto* second=words(width/32);
    auto* out_signs=words(width/32);
    auto* scale=mem.put(std::vector<float>(width,1.f/std::sqrt(float(h))));
    std::vector<BF> host(width);
    for (auto& a:host) a=float(int(gen()%257)-128)/128.f;
    auto* input=mem.put(host);
    auto view = [](BF* p, unsigned n) {return MatrixView{p,2ull*n,2ull*n,1,n,16,Dtype::Bf16};};
    auto& policy=decode_state();
    const auto residency=policy.m1;
    policy={true,true,policy.resident,k};
    policy.m1=residency;
    policy.tickets=mem.alloc<unsigned>(2*DecodePolicy::ticket_count);
    check(cudaMemsetAsync(policy.tickets,0,8*DecodePolicy::ticket_count,st));
    const size_t bytes=moe_device_workspace_bytes(1,h,d,k)+size_t(width)*k*256;
    Workspace ws{mem.alloc<uint8_t>(bytes),bytes,st};
    const auto slab=rht_workspace_bytes(2,h);
    RhtA8Rows packed{};
    if (!bind_rht_workspace({mem.alloc<uint8_t>(slab),slab,st},2,h,128,packed)) std::exit(2);
    const size_t chain_bytes=rht_workspace_bytes(2,std::max(r,o/tp));
    Workspace chain{mem.alloc<uint8_t>(chain_bytes),chain_bytes,st};
    auto* gain=mem.put(std::vector<BF>(r,BF(.875f)));
    const unsigned stride = r+kv+q/tp+o/tp+h;
    auto* dense=mem.alloc<BF>(size_t(layers)*stride);
    auto* routed=mem.alloc<float>(size_t(layers)*h);
    std::vector<Layer> all(layers);
    std::vector<Code> gu(layers*k),down(layers*k);
    uint64_t payload=0;
    auto weight = [&](unsigned n,unsigned cols,Code c) {
        const unsigned count=unsigned(size_t(n)*cols/256*geometry(c).W);
        auto* p=mem.alloc<uint32_t>(count);
        fill<<<(count+255)/256,256,0,st>>>(p,count,gen());
        check(cudaGetLastError());
        payload+=4ull*count;
        return Fitq20Weight{p,scale,signs,out_signs,n,cols,c,
                            std::bit_cast<float>(geometry(c).unit_bits),128,128,128,1};
    };
    for (unsigned l=0;l<layers;++l) {
        auto& a=all[l];
        auto* y=dense+size_t(l)*stride;
        a.pair.count=2;
        a.pair.segments[0]={weight(r,h,code()),view(y,r)};
        a.pair.segments[1]={weight(kv,h,code()),view(y+r,kv)};
        a.pair.segments[1].weight.sign_in=second;
        a.qb=weight(q/tp,r,code());
        a.q=view(y+r+kv,q/tp);
        const auto oa=code();
        for (unsigned g=0;g<groups/tp;++g)
            if (!a.oa.append(weight(o/groups,q/groups,oa),
                    view(y+r+kv+q/tp+g*(o/groups),o/groups))) std::exit(2);
        a.ob=weight(h,o,code());
        payload-=uint64_t(h)*(o-o/tp)*geometry(a.ob.code).W/64;
        a.o=view(y+stride-h,h);
        for (unsigned i=0;i<k;++i) { gu[l*k+i]=code(); down[l*k+i]=code(); }
    }
    check(cudaStreamSynchronize(nullptr));
    check(linear_bases(view(input,h),all.front().pair,packed,ws,sms));
    check(cudaStreamSynchronize(st));
    compare(dense,size_t(layers)*stride,layers,[&] {
        for (const auto& a:all) {
            policy.prepacked=packed;
            policy.prepacked.rows=1;
            policy.source=input;
            policy.signs=signs;
            policy.second_signs=second;
            policy.rotation=policy.second_rotation=128;
            auto* qr=static_cast<BF*>(a.pair.segments[0].output.data);
            auto* oa=static_cast<BF*>(a.oa.segments[0].output.data);
            check(linear_bases(view(input,h),a.pair,packed,ws,sms,plan_m1_pack(chain,a.qb,0,r,gain)));
            if (policy.source!=qr) {
                normalize_reference<<<1,256,0,st>>>(qr,gain,r);
                check(cudaGetLastError());
            }
            check(linear(view(qr,r),a.qb,a.q,ws,sms));
            policy.source=nullptr;
            const auto begin=rank*(o/tp);
            check(linear_independent(view(input,q/tp),a.oa,ws,sms,plan_m1_pack(chain,a.ob,begin,o/tp)));
            check(linear_columns(view(oa,o/tp),a.ob,begin,a.o,ws,sms));
            policy.source=nullptr;
        }
    },"dense_qkv_wo_m1_ms",rank,"tp",payload,st);
    std::vector<int> ids(k);
    for (unsigned i=0;i<k;++i) ids[i]=int(i);
    auto* routes=mem.put(ids);
    std::vector<float> weights(k);
    for (unsigned i=0;i<k;++i) weights[i]=2.f*(k-i)/(k*(k+1));
    auto* scores=mem.put(weights);
    for (bool ep : {false,true}) {
        payload=0;
        const unsigned local=ep ? k/tp : k, inter=ep ? d : d/tp;
        std::vector<int> map(k,-1);
        for (unsigned l=0;l<layers;++l) {
            std::vector<Fitq20ExpertSlot> slots;
            for (unsigned i=0;i<k;++i) {
                if (ep && i%tp!=rank) continue;
                map[i]=int(slots.size());
                slots.push_back({weight(inter,h,gu[l*k+i]),weight(inter,h,gu[l*k+i]),
                                 weight(h,inter,down[l*k+i])});
            }
            all[l].low=route_family(slots);
            all[l].experts=mem.put(slots);
        }
        auto* mapping=mem.put(map);
        check(cudaStreamSynchronize(nullptr));
        check(cudaStreamSynchronize(st));
        compare(routed,size_t(layers)*h,layers,[&] {
            for (unsigned l=0;l<layers;++l) {
                MatrixView y{routed+size_t(l)*h,4ull*h,4ull*h,1,h,16,Dtype::F32};
                check(moe_routed_forward_device(view(input,h),y,routes,mapping,scores,all[l].experts,
                    1,k,h,inter,local,clamp,signs,128,signs,128,128,ws,st,sms,all[l].low));
            }
        },"routed_m1_ms",rank,ep ? "ep" : "column_split",payload,st);
    }
    // Force an empty EP rank after full and partial occupancy. The fused
    // reducer must overwrite every output even though no slot is local.
    auto* empty=mem.put(std::vector<int>(k,-1));
    check(cudaStreamSynchronize(nullptr));
    check(cudaMemsetAsync(routed,0xff,h*sizeof(float),st));
    MatrixView y{routed,4ull*h,4ull*h,1,h,16,Dtype::F32};
    check(moe_routed_forward_device(view(input,h),y,routes,empty,scores,all.front().experts,
        1,k,h,d,k/tp,clamp,signs,128,signs,128,128,ws,st,sms,all.front().low));
    check(cudaStreamSynchronize(st));
    for (float v:readback(routed,h)) if (v!=0.f) std::exit(3);
    policy={false,false,policy.resident};
    policy.m1=residency;
}
} // namespace m1
