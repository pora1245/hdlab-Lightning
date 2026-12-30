// SPDX-License-Identifier: Apache-2.0
// Synthetic paired gate/up, routed down and independent projection positive
// control. Run only on PM-reserved devices. Nothing here loads a checkpoint.
#include "quant/fitq20/fitq20_moe.cuh"
#include "models/deepseek_v41_flash/dsv41_tp_fused.cuh"
#include "models/deepseek_v41_flash/dsv41_kernels.cuh"
#include <algorithm>
#include <bit>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace hdlab;
using namespace hdlab::fitq20;
using BF = __nv_bfloat16;
static void check(cudaError_t rc) {
    if (rc != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(rc)); std::exit(2); }
}
static void check(DispatchStatus rc) {
    if (rc != DispatchStatus::Ok) { std::fprintf(stderr, "dispatch=%d\n", int(rc)); std::exit(2); }
}
struct Arena {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        T* ptr{};
        check(cudaMalloc(&ptr, n * sizeof(T)));
        ptrs.push_back(ptr);
        return ptr;
    }
    template<class T> T* get(size_t n) { return alloc<T>(n); }
    template<class T> T* put(const std::vector<T>& host) {
        auto* ptr = alloc<T>(host.size());
        check(cudaMemcpy(ptr, host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
    ~Arena() { for (auto* p : ptrs) check(cudaFree(p)); }
};

static void trial(unsigned m, unsigned h, unsigned d, Code code, unsigned sms, cudaStream_t stream) {
    Arena mem;
    std::mt19937 gen(1234 + m);
    auto words = [&](size_t n) {
        std::vector<uint32_t> raw(n);
        for (auto& x : raw) x = gen();
        return mem.put(raw);
    };
    auto* signs = words(std::max(h, d) / 32);
    auto weight = [&](unsigned rows, unsigned cols) {
        const auto g = geometry(code);
        Fitq20Weight w{};
        w.data = words(size_t(rows) * cols / 256 * g.W);
        w.s_row = mem.put(std::vector<float>(rows, 1.f / std::sqrt(float(cols))));
        w.sign_in = signs;
        w.out_signs = words(rows / 32);
        w.rows = rows;
        w.cols = cols;
        w.code = code;
        w.unit = std::bit_cast<float>(g.unit_bits);
        w.rot_in = w.rot_out = 128;
        w.layout = 1;
        return w;
    };
    Fitq20ExpertSlot e{weight(d,h), weight(d,h), weight(h,d)};
    auto narrow = Fitq20ExpertSlot{weight(d/2,h),weight(d/2,h),weight(h,d/2)};
    narrow.active_start = 16;
    narrow.active_width = d/2 - 32;
    const auto* experts = mem.put(std::vector<Fitq20ExpertSlot>{e, narrow});
    auto* map = mem.put(std::vector<int>{0,1,-1});
    std::vector<int> ids(2*m);
    for (size_t i=0; i<ids.size(); ++i) ids[i] = i % 2 ? ((i / 2) % 3 ? 1 : 2) : 0;
    auto* routes = mem.put(ids);
    auto* scores = mem.put(std::vector<float>(2*m,0.75f));
    std::vector<BF> input(2ull*m*h);
    for (auto& v : input) v = float(int(gen()%257) - 128) / 128.f;
    auto* x = mem.put(input);
    auto* out = mem.alloc<float>(m * std::max(h, 2*d));
    const auto bytes = moe_device_workspace_bytes(m,h,d,2) + rht_workspace_bytes(2*m,h) +
                       (size_t(4) << 20);
    auto& policy = decode_state();
    const auto residency = policy.m1;
    policy = {false, false, policy.resident, 3};
    policy.m1 = residency;
    policy.tickets = mem.alloc<unsigned>(2 * DecodePolicy::ticket_count);
    check(cudaMemsetAsync(policy.tickets, 0, 2 * DecodePolicy::ticket_count * sizeof(unsigned), stream));
    std::vector<Route> unit(m);
    for (unsigned j=0; j<m; ++j) unit[j] = {j,0,1.f,0};
    auto* shared_out = mem.alloc<BF>(m*h);
    Workspace ws{mem.alloc<uint8_t>(bytes),bytes,stream};
    auto in = [&](BF* p, unsigned width) {
        return MatrixView{p,4ull*m*h,4ull*h,m,width,16,Dtype::Bf16};
    };
    auto dst = [&](float* p, unsigned width, unsigned pitch) {
        return MatrixView{p,4ull*m*pitch,4ull*pitch,m,width,16,Dtype::F32};
    };
    auto routed = [&](bool fast) {
        check(moe_routed_forward_device(in(x,h),dst(out,h,h),routes,map,scores,experts,
            m,2,h,d,2,7.f,signs,128,signs,128,128,ws,stream,fast ? sms : 0,route_family({&e,1})));
    };
    auto shared = [&](bool fast) {
        MatrixView y{shared_out,2ull*m*h,2ull*h,m,h,16,Dtype::Bf16};
        check(moe_routed_forward(in(x,h),y,{&e,1},unit,1,d,7.f,ws,sms,fast));
    };
    auto dense = [&](bool fast) {
        SegTab tab{};
        if (!tab.append(e.gate,dst(out,d,2*d)) || !tab.append(e.up,dst(out+d,d,2*d))) std::exit(2);
        if (fast) check(linear_independent(in(x,2*h),tab,ws,sms));
        else for (unsigned j=0; j<2; ++j)
            check(linear(in(x+j*h,h),tab.segments[j].weight,tab.segments[j].output,ws,sms));
    };
    // Exercise different signed input bases and unequal output sizes. DP
    // owns a contiguous query slice while all rows contribute to KV.
    auto kv = weight(d/2,h);
    kv.sign_in = words(h / 32);
    RhtA8Rows packed{};
    const auto slab = rht_workspace_bytes(2*m,h);
    if (!bind_rht_workspace({mem.alloc<uint8_t>(slab),slab,stream},2*m,h,128,packed)) std::exit(2);
    auto attention = [&](bool fast, bool dp) {
        const unsigned width = d + d/2;
        SegTab tab{};
        tab.count = 2;
        tab.segments[0] = {e.gate,dst(out,d,width)};
        tab.segments[1] = {kv,dst(out+d,d/2,width)};
        if (fast && !dp) {
            check(linear_bases(in(x,h),tab,packed,ws,sms));
            return;
        }
        const unsigned partition = fast && dp ? (m+1)/2 : m;
        for (unsigned first=0; first<m; first+=partition) {
            auto input = in(x+size_t(first)*2*h,h);
            auto output = dst(out+size_t(first)*width,d,width);
            input.rows = output.rows = std::min(partition,m-first);
            check(linear(input,e.gate,output,ws,sms));
        }
        check(linear(in(x,h),kv,tab.segments[1].output,ws,sms));
    };
    auto run = [&](const char* name, unsigned width, auto op, bool bf16=false) {
        std::vector<float> ref(m*width), got(m*width);
        auto copy = [&](auto& v) {
            check(cudaStreamSynchronize(stream));
            if (bf16) {
                std::vector<BF> data(v.size());
                check(cudaMemcpy(data.data(),shared_out,v.size()*sizeof(BF),cudaMemcpyDeviceToHost));
                for (size_t i=0; i<v.size(); ++i) v[i] = float(data[i]);
            } else check(cudaMemcpy(v.data(),out,v.size()*sizeof(float),cudaMemcpyDeviceToHost));
        };
        auto poison = [&] {
            if (bf16) check(cudaMemsetAsync(shared_out,0xff,got.size()*sizeof(BF),stream));
            else check(cudaMemsetAsync(out,0xff,got.size()*sizeof(float),stream));
        };
        policy.split = policy.grouped = false;
        op(false);
        copy(ref);
        policy.split = policy.grouped = true;
        poison();
        op(true);
        check(cudaStreamSynchronize(stream));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        op(true);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphDestroy(graph));
        poison();
        check(cudaGraphLaunch(exec,stream));
        copy(got);
        double norm=0, err=0;
        for (size_t j=0; j<got.size(); ++j) {
            norm += double(ref[j])*ref[j];
            err += std::pow(double(ref[j])-got[j],2);
        }
        const double rel = std::sqrt(err/norm);
        if (!(norm>0) || !std::isfinite(rel) || rel > 0.01) {
            std::fprintf(stderr,"%s parity failed rows=%u code=%u rel_l2=%g\n",name,m,unsigned(code),rel);
            std::exit(3);
        }
        cudaEvent_t begin{},end{};
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        check(cudaEventRecord(begin,stream));
        for (int i=0;i<8;++i) check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(end,stream));
        check(cudaEventSynchronize(end));
        float ms{};
        check(cudaEventElapsedTime(&ms,begin,end));
        std::printf("%s rows=%u code=%u rel_l2=%.6g hot_replay_us=%.3f\n",name,m,unsigned(code),rel,ms*125);
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        check(cudaGraphExecDestroy(exec));
    };
    // All Arena::put uploads must precede the first nonblocking launch.
    check(cudaStreamSynchronize(nullptr));
    run("ep",h,routed);
    run("dense",2*d,dense);
    run("tp-attn-projections",d+d/2,[&](bool fast){attention(fast,false);});
    run("dp-attn-projections",d+d/2,[&](bool fast){attention(fast,true);});
    run("shared",h,shared,true);
    // Compare a nonzero TP slice of a replica with an independently
    // compacted matrix. This catches a logical K used as physical pitch.
    if (m==1 || m==16 || m==32 || m==64) {
        const auto& full=e.gate;
        const auto pitch=size_t(h)*2*geometry(code).W;
        auto* compact=mem.alloc<uint8_t>(pitch/2*(d/128));
        check(cudaMemcpy2DAsync(compact,pitch/2,static_cast<const uint8_t*>(full.data)+pitch/2,
              pitch,pitch/2,d/128,cudaMemcpyDeviceToDevice,stream));
        auto half=full;
        half.data=compact;
        half.cols=h/2;
        half.sign_in+=h/64;
        run("tp-column-window",d,[&](bool fast) {
            auto input=in(x+h/2,h/2);
            if (fast) check(linear_columns(input,full,h/2,dst(out,d,d),ws,sms));
            else check(linear(input,half,dst(out,d,d),ws,sms));
        });
        Fitq20Weight slice{};
        if (!row_window(full,d/2,d/2,slice)) std::exit(7);
        auto* whole=mem.alloc<float>(size_t(m)*d);
        run("tp-row-window",d/2,[&](bool fast) {
            if (fast) check(linear(in(x,h),slice,dst(out,d/2,d/2),ws,sms));
            else {
                check(linear(in(x,h),full,dst(whole,d,d),ws,sms));
                check(cudaMemcpy2DAsync(out,2*d,whole+d/2,4*d,2*d,m,cudaMemcpyDeviceToDevice,stream));
            }
        });
    }
    if ((m == 1 && (!policy.routed || !policy.dense)) ||
        (m > 16 && !policy.groups) || !policy.shared) std::exit(4);
}

// Count element differences (including signed zeros), without short-circuiting
// after the first failing field. Print the first bad coordinate and magnitude.
template<class T>
static size_t differences(const char* field, const T* got, const T* ref,
                          size_t count, size_t stride) {
    size_t mismatches = 0, first = count;
    double peak = 0.;
    for (size_t i=0; i<count; ++i) {
        if (!std::memcmp(got+i,ref+i,sizeof(T))) continue;
        if (!mismatches) first = i;
        ++mismatches;
        const double delta = std::abs(double(got[i])-double(ref[i]));
        if (!std::isfinite(delta) || delta > peak) peak = delta;
    }
    if (mismatches)
        std::fprintf(stderr, "%s first_row=%zu col=%zu got=%.9g expected=%.9g max_abs=%.9g\n",
                     field,first/stride,first%stride,double(got[first]),double(ref[first]),peak);
    return mismatches;
}

template<class T>
static std::vector<T> readback(const T* device, size_t n) {
    std::vector<T> out(n);
    check(cudaMemcpy(out.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}

// Exercise the same two-rank BF16 graph transport used between projections.
// Submit on both devices before synchronizing either stream. Changing the
// epoch on replay checks the four-bank protocol across changing row counts.
static void transport() {
    using namespace hdlab::dsv41;
    constexpr unsigned rows = 64, width = 5120, n = rows * width;
    TpFusedRing ring{2,rows,width};
    struct Rank {
        Arena mem;
        TpFusedArgs a{};
        float* partial{};
        float* samples[2]{};
        uint64_t* epoch{};
        cudaStream_t stream{};
        cudaGraphExec_t exec{};
        RhtA8Rows packed{}, reference[2]{};
    };
    Rank ranks[2];
    std::vector<BF> pattern[2]{std::vector<BF>(n),std::vector<BF>(n)};
    for (unsigned i=0; i<n; ++i) {
        const float v = ((i * 17 + i / 64) % 13 < 6) ? -1.f : 1.f;
        pattern[0][i] = v;
        pattern[1][i] = -v;
    }
    for (unsigned r = 0; r < 2; ++r) {
        check(cudaSetDevice(r));
        check(init_gpu());
        int peer{};
        check(cudaDeviceCanAccessPeer(&peer,r,1-r));
        if (!peer) { std::fprintf(stderr, "TP2 requires both peer directions\n"); std::exit(5); }
        const auto status = cudaDeviceEnablePeerAccess(1-r,0);
        if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(status);
        auto& p = ranks[r];
        check(cudaStreamCreateWithFlags(&p.stream,cudaStreamNonBlocking));
        ring.inbox[r] = p.mem.alloc<float>(ring.floats_per_rank());
        ring.ready[r] = p.mem.put(std::vector<uint64_t>(ring.flags_per_rank()));
        ring.local_abort[r] = p.mem.put(std::vector<unsigned>(1));
        ring.completed[r] = p.mem.put(std::vector<unsigned>(rows));
        ring.moments[r] = p.mem.alloc<float>(2 * rows * ring.stripes);
        p.partial = p.mem.alloc<float>(n);
        auto& a = p.a;
        a.wire = comm::RowWire::Bf16;
        a.mode = TpFusedMode::ArHcPostPreNormA8;
        a.comb = p.mem.put(std::vector<float>(rows*16));
        a.post = p.mem.put(std::vector<float>(rows*4,1.f));
        a.next_pre = p.mem.put(std::vector<float>(rows*4,.25f));
        a.residual = p.mem.put(std::vector<BF>(4*n,BF(0.f)));
        a.norm = p.mem.put(std::vector<BF>(width,BF(1.f)));
        a.activation = p.mem.alloc<BF>(n);
        a.inv_rms = p.mem.alloc<float>(rows);
        p.epoch = p.mem.alloc<uint64_t>(1);
        a.d_epoch_base = p.epoch;
        a.signs = p.mem.put(std::vector<unsigned>(width/32,0xa5d3291bu));
        a.rotation = 128;
        a.second_signs = p.mem.put(std::vector<unsigned>(width/32,~0xa5d3291bu));
        auto bytes = rht_workspace_bytes(2*rows,width);
        if (!bind_rht_workspace({p.mem.alloc<uint8_t>(bytes),bytes,p.stream},2*rows,width,128,p.packed))
            std::exit(5);
        a.xq = p.packed.xq;
        a.scales = p.packed.scales;
        a.weighted_sum = p.packed.weighted_sum;
        for (unsigned j=0; j<2; ++j) {
            std::vector<float> values(n);
            for (unsigned i=0; i<n; ++i) values[i] = float(pattern[j][i]) * (r ? .75f : .25f);
            p.samples[j] = p.mem.put(values);
            MatrixView input{p.mem.put(pattern[j]),2*n,2*width,rows,width,16,Dtype::Bf16};
            Workspace ws{p.mem.alloc<uint8_t>(bytes),bytes,p.stream};
            // Arena::put uses the default stream. Finish initialization
            // before handing those pointers to a nonblocking stream.
            check(cudaStreamSynchronize(nullptr));
            check(prequant_rht_a8(input,a.signs,128,128,ws,p.reference[j]));
        }
        check(cudaStreamSynchronize(p.stream));
    }
    ring.abort = ring.local_abort[0];
    uint64_t epoch = 0;
    for (unsigned m=1; m<=rows; ++m) {
        for (unsigned r=0; r<2; ++r) {
            check(cudaSetDevice(r));
            auto& p = ranks[r];
            p.a.rows = m;
            p.a.second_rotation = m <= 8 ? 128 : 0;
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(p.stream,cudaStreamCaptureModeThreadLocal));
            check(tp_fused_launch(ring,r,epoch,p.partial,p.a,p.stream));
            check(cudaStreamEndCapture(p.stream,&graph));
            check(cudaGraphInstantiate(&p.exec,graph,0));
            check(cudaGraphDestroy(graph));
        }
        for (unsigned replay=0; replay<2; ++replay,++epoch) {
            // Flip the sign on every reuse of a bank, and between replays.
            const unsigned sample = (epoch ^ (epoch >> 2)) & 1u;
            const auto& expected = pattern[sample];
            for (unsigned r=0; r<2; ++r) {
                check(cudaSetDevice(r));
                auto& p = ranks[r];
                const size_t len = size_t(m)*width;
                check(cudaMemcpyAsync(p.epoch,&epoch,sizeof(epoch),cudaMemcpyHostToDevice,p.stream));
                check(cudaMemcpyAsync(p.partial,p.samples[sample],len*sizeof(float),cudaMemcpyDeviceToDevice,p.stream));
                check(cudaMemsetAsync(p.a.activation,0xff,2*len,p.stream));
                check(cudaMemsetAsync(p.packed.xq,0x80,2*len,p.stream));
                check(cudaMemsetAsync(p.packed.scales,0xff,2*len/128*sizeof(float),p.stream));
                check(cudaMemsetAsync(p.packed.weighted_sum,0xff,2*m*sizeof(float),p.stream));
            }
            for (unsigned r=0; r<2; ++r) {
                check(cudaSetDevice(r));
                check(cudaGraphLaunch(ranks[r].exec,ranks[r].stream));
            }
            for (unsigned r=0; r<2; ++r) {
                check(cudaSetDevice(r));
                auto& p = ranks[r];
                check(cudaStreamSynchronize(p.stream));
                unsigned aborted = 0;
                check(cudaMemcpy(&aborted,ring.local_abort[r],sizeof(aborted),cudaMemcpyDeviceToHost));
                const size_t len = size_t(m)*width;
                const auto got = readback(static_cast<const BF*>(p.a.activation),len);
                double e = 0;
                for (size_t i=0; i<len; ++i) e += std::pow(float(got[i])-float(expected[i]),2);
                const double rms = std::sqrt(e/len);
                const auto& ref = p.reference[sample];
                const auto compare = [](const char* field, const auto* x, const auto* y,
                                        size_t count, size_t stride) {
                    return differences(field,readback(x,count).data(),readback(y,count).data(),count,stride);
                };
                const size_t xq = compare("xq",p.packed.xq,ref.xq,len,width);
                const size_t scales = compare("scales",p.packed.scales,ref.scales,len/128,width/128);
                const size_t wsum = compare("weighted_sum",p.packed.weighted_sum,ref.weighted_sum,m,1);
                // Inverting the basis is equivalent to inverting this input.
                size_t second=0;
                if (p.a.second_rotation) {
                    const auto& neg=p.reference[1-sample];
                    second+=compare("kv_xq",p.packed.xq+len,neg.xq,len,width);
                    second+=compare("kv_scales",p.packed.scales+len/128,neg.scales,len/128,width/128);
                    second+=compare("kv_wsum",p.packed.weighted_sum+m,neg.weighted_sum,m,1);
                }
                if (aborted || !(rms <= .01) || xq || scales || wsum || second) {
                    const auto act = differences("activation",got.data(),expected.data(),len,width);
                    std::fprintf(stderr,"TP2 peer/mHC/A8 mismatch rank=%u rows=%u epoch=%llu replay=%u "
                        "bank=%u abort=%u rms=%.9g activation_diff=%zu xq_diff=%zu scales_diff=%zu wsum_diff=%zu second_basis_diff=%zu\n",
                        r,m,(unsigned long long)epoch,replay,unsigned(epoch&3),aborted,rms,act,xq,scales,wsum,second);
                    const auto counts = readback(ring.completed[r],m);
                    const auto residual = readback(static_cast<const BF*>(p.a.residual),4*len);
                    const auto device_epoch = readback(p.epoch,1).front();
                    size_t residual_diff = 0;
                    for (size_t i=0; i<4*len; ++i)
                        residual_diff += float(residual[i]) != float(expected[i/(4*width)*width+i%width]);
                    std::fprintf(stderr,"device_epoch=%llu nonzero_tickets=%zu residual_diff=%zu\n",
                        (unsigned long long)device_epoch,size_t(m)-std::count(counts.begin(),counts.end(),0u),
                        residual_diff);
                    for (unsigned src=0; src<2; ++src) {
                        size_t bad = 0, first = len;
                        for (unsigned row=0; row<m; ++row) {
                            const auto* bank = ring.inbox[r]+ring.index(epoch,src,row)*width;
                            const auto payload = readback(reinterpret_cast<const BF*>(bank),width);
                            for (unsigned col=0; col<width; ++col) {
                                const unsigned i = row*width+col;
                                if (float(payload[col]) != float(expected[i])*(src ? .75f : .25f)) {
                                    if (!bad) first = i;
                                    ++bad;
                                }
                            }
                        }
                        std::fprintf(stderr,"inbox src=%u diff=%zu",src,bad);
                        if (bad) std::fprintf(stderr," first_row=%zu col=%zu",first/width,first%width);
                        std::fputc('\n',stderr);
                    }
                    std::fflush(stderr);
                    std::exit(5);
                }
                if (replay) check(cudaGraphExecDestroy(p.exec));
            }
        }
        std::printf("TP2 peer/mHC/A8 rows=%u last_epoch=%llu passed\n",m,(unsigned long long)(epoch-1));
    }
    for (unsigned r=0; r<2; ++r) {
        check(cudaSetDevice(r));
        check(cudaStreamDestroy(ranks[r].stream));
        for (auto* p : ranks[r].mem.ptrs) check(cudaFree(p));
        ranks[r].mem.ptrs.clear();
    }
    std::puts("TP2 BF16 graph, residual and signed A8 parity passed for rows 1..64");
}

// Compare the one-token ticket kernel against the original two launches,
// including all three coefficient planes and the half-warp Sinkhorn.
static void mix_parity(cudaStream_t st) {
    constexpr int k=20480, splits=32;
    Arena mem;
    std::mt19937 rng(8701);
    auto random_bf=[&](size_t n,float scale) {
        std::vector<BF> v(n);
        for (auto& z:v) z=float(int(rng()%257)-128)*scale;
        return mem.put(v);
    };
    auto* x=random_bf(k,1.f/128);
    auto* fn=random_bf(24*k,1.f/16384);
    auto* inv=mem.put(std::vector<float>{1.f});
    auto* scale=mem.put(std::vector<float>{.9f,1.f,1.1f});
    auto* bias=mem.put(std::vector<float>(24,.05f));
    auto* ticket=mem.put(std::vector<unsigned>(1));
    auto* ws=mem.alloc<float>(24*splits);
    auto* ref=mem.alloc<float>(24);
    auto* got=mem.alloc<float>(24);
    check(cudaStreamSynchronize(nullptr));
    if (hdlab_mhc_mix_gemm_sinkhorn_fused(x,true,fn,ws,inv,scale,bias,ref,ref+4,ref+8,
            1,k,splits,1e-6f,1e-6f,2.f,20,st)) std::exit(7);
    for (unsigned i=0;i<3;++i)
        if (hdlab_mhc_mix_decode_one(x,fn,k,ws,ticket,inv,scale,bias,got,got+4,got+8,
                splits,1e-6f,1e-6f,2.f,20,st)) std::exit(7);
    check(cudaStreamSynchronize(st));
    const auto a=readback(ref,24), b=readback(got,24);
    if (differences("mhc_mix",b.data(),a.data(),24,24) || readback(ticket,1)[0]) std::exit(7);
    std::puts("mhc_mix_one bitwise parity passed");
}

// Replay the DP transport sequence without a model or a host handshake
// between steps. An odd number of operations flips both banks every replay.
// The third replay begins at the sequence reported by the failing trace.
namespace dp_test {
constexpr unsigned rows=32, width=5120, count=rows*width, layers=40, ops=layers+3, repeats=1000;
constexpr uint64_t first=1251-2*ops;
struct Failure { unsigned op, index, got, want; uint64_t base; };
__device__ unsigned pattern(uint64_t seq, unsigned i) {
    return unsigned((seq*17+i*13+i/256)%61)+1;
}
__global__ void prepare(const uint64_t* base, unsigned op, unsigned rank, float* sum, BF* send) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    if (!op) sum[i]=float(pattern(*base,i)+rank);
    else if (i<count/2) send[i]=BF(float(pattern(*base+op,i+rank*(count/2))));
}
__global__ void validate(const uint64_t* base, unsigned op, const DeviceSequence* state,
                         const float* sum, const BF* recv, Failure* fail) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const auto seq=*base+op;
    const float want=op ? float(pattern(seq,i)) : float(2*pattern(seq,i)+1);
    const float got=op ? float(recv[i]) : sum[i];
    if (got!=want || (!i && (state->error || state->collective_seq!=seq+1 || state->done[seq&1]!=seq+1))) {
        if (!atomicCAS(&fail->op,0u,op+1)) {
            fail->index=i;
            fail->base=*base;
            fail->got=__float_as_uint(got);
            fail->want=__float_as_uint(want);
        }
    }
}
__global__ void advance(uint64_t* base) { *base+=ops; }
static void require(bool ok,const char* msg) {
    if (!ok) { std::fprintf(stderr,"DP graph setup failed at %s\n",msg); std::exit(6); }
}
static void stress() {
    const int32_t devices[]{0,1};
    comm::ProbeTable table{};
    require(comm::probe_cuda(devices,table)==comm::ProbeStatus::Ok,"probe");
    require(comm::enable_cuda_peers(table)==comm::ProbeStatus::Ok,"peer mapping");
    comm::Config config{Topology::Tp2Selector,Tp2Mode::Bf16DirectP2P,rows,width};
    config.local_mailbox=true;
    config.comm_mode=CommMode::Direct;
    config.allgather_bytes_per_row=width*sizeof(BF);
    comm::Layout layout{};
    require(comm::plan_collective(config,layout),"plan");
    struct Rank {
        Arena arena;
        comm::Transport wire;
        cudaStream_t st{},copy{};
        cudaEvent_t pack{},done{};
        cudaGraphExec_t exec{};
        float* sum{};
        BF *send{},*recv{};
        uint64_t* base{};
        Failure* fail{};
    } rank[2];
    comm::RankBuffers buffers[2]{};
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        auto& p=rank[r];
        check(cudaStreamCreateWithFlags(&p.st,cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&p.copy,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&p.pack,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&p.done,cudaEventDisableTiming));
        buffers[r]={p.arena.alloc<uint8_t>(layout.bytes),layout.bytes,p.copy,p.pack,p.done};
        require(comm::initialize_rank(config,buffers[r],1,first),"rank initialization");
        p.base=p.arena.put(std::vector<uint64_t>{first});
        p.sum=p.arena.alloc<float>(count);
        p.send=p.arena.alloc<BF>(count/2);
        p.recv=p.arena.alloc<BF>(count);
        p.fail=p.arena.put(std::vector<Failure>(1));
        check(cudaStreamSynchronize(nullptr));
    }
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        auto& p=rank[r];
        require(p.wire.bind(config,table,r,buffers),"transport bind");
        auto* seq=buffers[r].sequence();
        p.wire.set_graph_seq_base(p.base);
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(p.st,cudaStreamCaptureModeThreadLocal));
        for (unsigned op=0;op<ops;++op) {
            prepare<<<(count+255)/256,256,0,p.st>>>(p.base,op,r,p.sum,p.send);
            if (!op) {
                require(p.wire.enqueue({1,0,0,rows,width,true},p.sum,seq,p.st),"embedding reduction");
            } else {
                require(p.wire.hdlab_comm_allgather_bytes({1,op,42+op,rows/2,width*sizeof(BF)},
                     {reinterpret_cast<const std::byte*>(p.send),count/2*sizeof(BF)},
                     {reinterpret_cast<std::byte*>(p.recv),count*sizeof(BF)},seq,p.st),"attention gather");
            }
            validate<<<(count+255)/256,256,0,p.st>>>(p.base,op,seq,p.sum,p.recv,p.fail);
        }
        advance<<<1,1,0,p.st>>>(p.base);
        check(cudaStreamEndCapture(p.st,&graph));
        p.wire.set_graph_seq_base(nullptr);
        check(cudaGraphInstantiate(&p.exec,graph,0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphUpload(p.exec,p.st));
        check(cudaStreamSynchronize(p.st));
    }
    for (unsigned rep=0;rep<repeats;++rep)
        for (unsigned r=0;r<2;++r) {
            check(cudaSetDevice(r));
            check(cudaGraphLaunch(rank[r].exec,rank[r].st));
        }
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        check(cudaStreamSynchronize(rank[r].st));
    }
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        auto& p=rank[r];
        const auto state=readback(buffers[r].sequence(),1).front();
        const auto fail=readback(p.fail,1).front();
        if (fail.op || state.error || state.collective_seq!=first+repeats*ops) {
            std::fprintf(stderr,"DP graph rank=%u replay=%llu base=%llu op=%d index=%u got=%g want=%g error=%u next=%llu done=%llu/%llu\n",
                r,(unsigned long long)(fail.op ? (fail.base-first)/ops : repeats),(unsigned long long)fail.base,
                int(fail.op)-1,fail.index,std::bit_cast<float>(fail.got),std::bit_cast<float>(fail.want),
                state.error,(unsigned long long)state.collective_seq,(unsigned long long)state.done[0],
                (unsigned long long)state.done[1]);
            std::exit(6);
        }
        check(cudaGraphExecDestroy(p.exec));
        check(cudaEventDestroy(p.pack));
        check(cudaEventDestroy(p.done));
        check(cudaStreamDestroy(p.st));
        check(cudaStreamDestroy(p.copy));
        for (auto* ptr:p.arena.ptrs) check(cudaFree(ptr));
        p.arena.ptrs.clear();
    }
    std::printf("DP transport rows=%u replays=%u tickets_per_replay=%u timeouts=0 mismatches=0\n",rows,repeats,ops);
}
} // namespace dp_test

// Persistent TP2 probes exclude graph launches, math, quantization and host
// submission. Duplex measures one simultaneous 10 KiB push in each direction
// per barrier. Serial measures request + response, not half the round trip.
namespace peer_test {
constexpr unsigned packets = 10240 / sizeof(uint4), steps = 80, runs = 32;
struct Peer {
    uint4* inbox;
    unsigned* ready;
    unsigned* timeout;
    uint64_t* ns;
};

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

__host__ __device__ inline uint4 packet(unsigned rank, unsigned ticket, unsigned i) {
    return make_uint4(ticket, rank, i, ~(ticket ^ i));
}

__device__ __forceinline__ void send(Peer remote, unsigned rank, unsigned ticket) {
    for (unsigned i=threadIdx.x; i<packets; i+=blockDim.x)
        remote.inbox[(ticket-1)*packets+i] = packet(rank,ticket,i);
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x)
        comm::rows::SystemWord<unsigned>(*remote.ready).store(ticket,cuda::memory_order_release);
}

__device__ __forceinline__ bool receive(Peer local, unsigned ticket) {
    bool failed=false;
    if (!threadIdx.x) {
        const uint64_t begin=now_ns();
        comm::rows::SystemWord<unsigned> flag(*local.ready);
        while (flag.load(cuda::memory_order_acquire)<ticket) {
            if (now_ns()-begin>2000000000ull) {
                *local.timeout=ticket;
                failed=true;
                break;
            }
        }
    }
    return !__syncthreads_or(failed);
}

__global__ void exchange(Peer local, Peer remote, unsigned rank, bool serial) {
    const bool reply = serial && rank==1;
    for (unsigned run=0;run<runs;++run) {
        const auto start=now_ns();
        for (unsigned step=1;step<=steps;++step) {
            const unsigned ticket=run*steps+step;
            if (!reply) send(remote,rank,ticket);
            if (!receive(local,ticket)) return;
            if (reply) send(remote,rank,ticket);
        }
        if (!threadIdx.x) local.ns[run]=now_ns()-start;
        __syncthreads();
    }
}

static void measure() {
    Peer p[2]{};
    cudaStream_t stream[2]{};
    // Preload both entry points before the first peer starts polling.
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr,exchange));
        check(cudaStreamCreateWithFlags(&stream[r],cudaStreamNonBlocking));
        check(cudaMalloc(&p[r].inbox,sizeof(uint4)*runs*steps*packets));
        check(cudaMalloc(&p[r].ready,sizeof(unsigned)));
        check(cudaMalloc(&p[r].timeout,sizeof(unsigned)));
        check(cudaMalloc(&p[r].ns,sizeof(uint64_t)*runs));
    }
    for (bool serial : {false,true}) {
        for (unsigned r=0;r<2;++r) {
            check(cudaSetDevice(r));
            check(cudaMemsetAsync(p[r].ready,0,sizeof(unsigned),stream[r]));
            check(cudaMemsetAsync(p[r].timeout,0,sizeof(unsigned),stream[r]));
            check(cudaMemsetAsync(p[r].inbox,0,sizeof(uint4)*runs*steps*packets,stream[r]));
            check(cudaStreamSynchronize(stream[r]));
        }
        for (unsigned r=0;r<2;++r) {
            check(cudaSetDevice(r));
            exchange<<<1,256,0,stream[r]>>>(p[r],p[1-r],r,serial);
            check(cudaGetLastError());
        }
        for (unsigned r=0;r<2;++r) {
            check(cudaSetDevice(r));
            check(cudaStreamSynchronize(stream[r]));
        }
        std::vector<uint64_t> times[2];
        for (unsigned r=0;r<2;++r) {
            check(cudaSetDevice(r));
            unsigned timeout=readback(p[r].timeout,1)[0], end=readback(p[r].ready,1)[0];
            if (timeout || end!=steps*runs) {
                std::fprintf(stderr,"P2P barrier rank=%u serial=%d timeout_ticket=%u end=%u\n",
                             r,int(serial),timeout,end);
                std::exit(8);
            }
            times[r]=readback(p[r].ns,runs);
            const auto data=readback(p[r].inbox,steps*runs*packets);
            for (unsigned i=0;i<data.size();++i) {
                const auto want=packet(1-r,1+i/packets,i%packets);
                if (std::memcmp(&data[i],&want,sizeof(want))) {
                    std::fprintf(stderr,"P2P payload rank=%u serial=%d ticket=%u packet=%u\n",
                                 r,int(serial),1+i/packets,i%packets);
                    std::exit(8);
                }
            }
        }
        // Discard the warm-up. Only the initiator observes the full serial RTT.
        std::vector<double> ms;
        for (unsigned i=1;i<runs;++i) {
            const auto ns=serial ? times[0][i] : std::max(times[0][i],times[1][i]);
            if (!ns) std::exit(8);
            ms.push_back(double(ns)*1.e-6);
        }
        std::sort(ms.begin(),ms.end());
        std::printf("%s=%.6f min_ms=%.6f p95_ms=%.6f bytes_each_way=%zu steps=%u samples=%zu "
                    "timeouts=0 mismatches=0\n",
                    serial ? "p2p_80pingpong_ms" : "p2p_80barriers_ms",
                    ms[ms.size()/2],ms.front(),ms[ms.size()*95/100],packets*sizeof(uint4),steps,ms.size());
    }
    for (unsigned r=0;r<2;++r) {
        check(cudaSetDevice(r));
        check(cudaFree(p[r].ns));
        check(cudaFree(p[r].timeout));
        check(cudaFree(p[r].ready));
        check(cudaFree(p[r].inbox));
        check(cudaStreamDestroy(stream[r]));
    }
}
} // namespace peer_test

#include "track_b_comm.cuh"

#include "track_b_m1.cuh"
#include "track_b_multi.cuh"

int main(int argc, char** argv) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    int count=0;
    check(cudaGetDeviceCount(&count));
    const bool m1_only = argc == 3 && !std::strcmp(argv[1],"--m1-only");
    const bool multi_only = argc == 3 && !std::strcmp(argv[1],"--multi-only");
    const bool full = argc == 3 && !std::strcmp(argv[1],"--all");
    const bool with_m1 = full || m1_only || (argc == 3 && !std::strcmp(argv[1],"--m1"));
    const bool only = argc == 2 && !std::strcmp(argv[1],"--comm-only");
    if (count < 2 || unsigned(count) > comm::Q8Transport::max_peers || (argc != 1 && !only && !multi_only && !with_m1)) return 1;
    if (!m1_only && !multi_only) {
        for (unsigned m : {1u,32u,64u,1147u,2048u,3072u,3103u,4063u,4096u,8192u})
            comm_test::trial(count,m,5120,false,m<=64 ? comm_test::stress : 2);
        comm_test::trial(count,32,5120,true,comm_test::stress);
        comm_test::trial(count,64,5120,false,comm_test::stress,2);
        comm_test::trial(count,7,3584,false,8);
        comm_test::trial(count,65,3584,false,8,8);
        // Odd scale pitch and an unaligned residual exercise both CE fallbacks.
        comm_test::trial(count,67,576,true,2);
        comm_test::trial(count,69,576,true,2,4,1);
        if (only) return 0;
        if (count == 2) { dp_test::stress(); peer_test::measure(); transport(); }
    }
    for (int i=0;i<count;++i) {
        check(cudaSetDevice(i));
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,i));
        check(init_gpu());
        cudaStream_t stream{};
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        std::printf("rank=%d sms=%d\n", i, prop.multiProcessorCount);
        if (with_m1) m1::run(argv[2],i,count,prop.multiProcessorCount,stream);
        if (full || multi_only) multi::run(argv[2],i,count,prop.multiProcessorCount,stream);
        if (m1_only || multi_only) { check(cudaStreamDestroy(stream)); continue; }
        mix_parity(stream);
        for (unsigned rows = 1; rows <= 64; ++rows)
            for (unsigned code = 0; code < unsigned(Code::invalid); ++code)
                trial(rows,2048,512,Code(code),prop.multiProcessorCount,stream);
        check(cudaStreamDestroy(stream));
    }
}
