// SPDX-License-Identifier: Apache-2.0
// Included by track_b_decode.cu. No checkpoint, no CPU handshake between replays.
namespace comm_test {
using namespace hdlab::comm;
constexpr unsigned steps = 80, stress = 1000;
struct Rank {
    Arena mem;
    TpFusedArgs a;
    float* partial{};
    BF *shared{}, *h{}, *x{}, *baseline{}, *slots{};
    uint64_t* epoch{};
    unsigned* mismatch{};
    cudaStream_t stream{}, copy{};
    cudaEvent_t packed{}, done{};
    int8_t* codes{};
    float *scales{}, *sums{};
    cudaGraphExec_t exec{};
    cudaEvent_t start{}, stop{};
};

__host__ __device__ inline float signal(unsigned i, unsigned p) {
    return (i / 64 % 11 == 0) ? 0.f : (int((i * 37 + p * 29 + i / 64) % 241) - 120) / 128.f;
}
__host__ __device__ inline float shared_value(unsigned i, unsigned p) {
    return (i / 64 % 11 == 0) ? 0.f : (int((i * 7 + p * 13) % 19) - 9) / 64.f;
}
__host__ __device__ inline float history(unsigned i, unsigned k) {
    return (int((i * 23 + k * 17) % 109) - 54) / 128.f;
}
__device__ inline float sign_for(uint64_t epoch) { return ((epoch ^ (epoch >> 1)) & 1) ? -1.f : 1.f; }

__global__ void prepare(unsigned rank, unsigned width, unsigned n, const uint64_t* epoch,
                        float* partial, BF* shared, BF* h, BF* slots) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sign = sign_for(*epoch);
    partial[i] = sign * signal(i, rank);
    shared[i] = BF(sign * shared_value(i, rank));
    if (slots) {
        auto* cell = slots + (i / width * 3) * width + i % width;
        cell[0] = cell[2*width] = BF(.5f * partial[i]);
        cell[width] = BF(__int_as_float(0x7fc00000)); // masked nonlocal expert
    }
    for (unsigned k = 0; k < 4; ++k)
        h[(i / width * 4 + k) * width + i % width] = BF(sign * history(i, k));
}
__global__ void validate(unsigned n, const uint64_t* epoch, const BF* x, const BF* baseline, unsigned* fail) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && float(x[i]) != sign_for(*epoch) * float(baseline[i]))
        atomicCAS(fail, 0u, unsigned(*epoch) + 1);
}
__global__ void validate_a8(unsigned n, const uint64_t* epoch, TpFusedArgs a, const int8_t* codes,
                            const float* scales, const float* sums, unsigned* fail) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float sign = sign_for(*epoch);
    if ((i < n && a.xq[i] != sign*codes[i]) ||
        (i < (a.ce_row_a8 ? a.rows : n/128) && a.scales[i] != scales[i]) ||
        (i < a.rows*(a.second_rotation ? 2u : 1u) && a.weighted_sum[i] != sign*sums[i]))
        atomicCAS(fail,0u,unsigned(*epoch)+1);
}
__global__ void advance(uint64_t* epoch) { ++*epoch; }

static double reference(unsigned peers, unsigned m, unsigned width, bool gather,
                        const std::vector<BF>& x, const std::vector<BF>& residual,
                        const std::vector<float>& inv) {
    double e[3]{}, l2[3]{};
    auto add = [&](int k, double got, double want) {
        e[k] += (got - want) * (got - want);
        l2[k] += want * want;
    };
    std::vector<float> collapse(width);
    for (unsigned row = 0; row < m; ++row) {
        double ss = 0, rs = 0;
        for (unsigned d = 0; d < width; ++d) {
            const unsigned i = row * width + d;
            float sum = 0, col = 0;
            for (unsigned p = 0; p < peers; ++p)
                if (!gather || (row >= m*p/peers && row < m*(p+1)/peers))
                    sum += signal(i, p) + shared_value(i, p);
            for (unsigned k = 0; k < 4; ++k) {
                float z = 0;
                for (unsigned j = 0; j < 4; ++j)
                    z += history(i, j) * (j == k ? .375f : .0625f);
                z = float(BF(z + float(BF(sum)) * (.5f + k * .125f)));
                add(1, float(residual[(row*4+k)*width+d]), z);
                rs += z*z;
                col += .25f * z;
            }
            collapse[d] = float(BF(col));
            ss += collapse[d] * collapse[d];
        }
        add(2, inv[row], 1. / std::sqrt(rs/(4*width) + 1.e-20));
        const float scale = float(1. / std::sqrt(ss/width + 1.e-20));
        for (unsigned d = 0; d < width; ++d)
            add(0, float(x[row*width+d]), float(BF(collapse[d] * scale * (d%2 ? .875f : 1.f))));
    }
    double worst = 0;
    for (int k=0; k<3; ++k) {
        const double rel = std::sqrt(e[k] / l2[k]);
        if (!(rel <= 1.e-2)) {
            std::fprintf(stderr, "comm BF16 reference field=%d rows=%u rel_l2=%.9g\n",k,m,rel);
            std::exit(9);
        }
        worst = std::max(worst, rel);
    }
    return worst;
}

static void trial(unsigned peers, unsigned m, unsigned width, bool gather, unsigned replays,
                  unsigned parts = hdlab::epilogue::OutputColumns::slices, unsigned misalign = 0) {
    const auto n = m * width;
    auto ring = TpFusedRing::plan(peers, m, width);
    std::vector<Rank> ranks(peers);
    auto each = [&](auto fn) {
        for (unsigned r=0; r<peers; ++r) {
            check(cudaSetDevice(r));
            fn(r, ranks[r]);
        }
    };
    auto drain = [&] { each([](unsigned, Rank& p) { check(cudaStreamSynchronize(p.stream)); }); };
    each([&](unsigned r, Rank& p) {
        check(init_gpu());
        for (unsigned j=0; j<peers; ++j) if (j != r) {
            const auto rc = cudaDeviceEnablePeerAccess(j,0);
            if (rc == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            else check(rc);
        }
        check(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&p.copy,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&p.packed,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&p.done,cudaEventDisableTiming));
        check(cudaEventCreate(&p.start));
        check(cudaEventCreate(&p.stop));
        auto& mem = p.mem;
        check(ring.q8.initialize(r, width, peers, mem, p.stream));
        ring.inbox[r] = mem.alloc<float>(ring.floats_per_rank());
        ring.ready[r] = mem.put(std::vector<uint64_t>(ring.flags_per_rank()));
        ring.local_abort[r] = mem.put(std::vector<unsigned>(1));
        ring.completed[r] = mem.put(std::vector<unsigned>(ring.capacity));
        ring.moments[r] = mem.alloc<float>(2 * ring.capacity * ring.stripes);
        p.partial = mem.alloc<float>(n);
        p.shared = mem.alloc<BF>(n);
        p.epoch = mem.put(std::vector<uint64_t>(1));
        p.mismatch = mem.put(std::vector<unsigned>(1));
        p.baseline = mem.alloc<BF>(n);
        auto& a = p.a;
        a.rows = m;
        a.wire = RowWire::Q8;
        a.gather = gather;
        a.owned_begin = m*r/peers;
        a.owned_end = m*(r+1)/peers;
        a.mode = TpFusedMode::ArHcPostPreNormA8;
        a.addend = p.shared;
        if (m == 7 || m == 65) {
            std::vector<int> ids(m * 3);
            for (unsigned j=0; j<ids.size(); ++j) ids[j] = j%3;
            p.slots = mem.alloc<BF>(3*n);
            a.slots = {p.slots,mem.put(ids),mem.put(std::vector<int>{0,-1,1}),3,3};
        }
        a.d_epoch_base = p.epoch;
        a.residual = p.h = mem.alloc<BF>(4*n + misalign) + misalign;
        a.activation = p.x = mem.alloc<BF>(n);
        a.inv_rms = mem.alloc<float>(m);
        std::vector<float> post(4*m), comb(16*m);
        std::vector<BF> norm(width);
        for (unsigned i=0; i<4*m; ++i) post[i] = .5f + (i%4)*.125f;
        for (unsigned i=0; i<16*m; ++i) comb[i] = i%16/4 == i%4 ? .375f : .0625f;
        for (unsigned i=0; i<width; ++i) norm[i] = i%2 ? .875f : 1.f;
        a.comb = mem.put(comb);
        a.post = mem.put(post);
        a.next_pre = mem.put(std::vector<float>(4*m,.25f));
        a.norm = mem.put(norm);
        if (m < Q8Transport::ce_rows || (m == 64 && parts == 2)) {
            a.ce_row_a8 = m >= Q8Transport::ce_rows;
            a.xq = mem.alloc<int8_t>(2*n);
            a.signs = mem.put(std::vector<unsigned>(width/32,0xa5d3291bu));
            a.scales = mem.alloc<float>(2*n/128);
            a.weighted_sum = mem.alloc<float>(2*m);
            a.rotation = 128;
        }
        check(cudaStreamSynchronize(nullptr));
        check(cudaStreamSynchronize(p.stream));
    });
    ring.abort = ring.local_abort[0];
    // Compare the full-panel reference to sliced graph replay. Capture
    // includes every event edge and reuses one CE generation per panel.
    bool sliced = false;
    auto run = [&](unsigned r, Rank& p, unsigned offset) {
        auto a = p.a;
        a.epoch_offset = offset;
        if (sliced) {
            Q8Columns sender{ring,r,p.stream,p.copy,p.packed,p.done,p.slots ? nullptr : p.partial,a};
            const auto columns = sender.output(parts);
            if (columns.count() != parts) std::exit(9);
            for (unsigned i=0; i<columns.count(); ++i)
                check(sender.submit(columns.at(width,i),columns.at(width,i+1)));
            a.ce_prepacked = true;
        }
        check(tp_fused_launch(ring, r, 0, p.slots ? nullptr : p.partial, a, p.stream, 1u<<22,
                              nullptr, nullptr, true, p.done));
    };
    auto fill = [&](unsigned r, Rank& p) {
        prepare<<<(n+255)/256,256,0,p.stream>>>(r,width,n,p.epoch,p.partial,p.shared,p.h,p.slots);
        check(cudaGetLastError());
    };
    each([&](unsigned r, Rank& p) {
        fill(r,p);
        run(r,p,0);
        check(cudaMemcpyAsync(p.baseline,p.x,n*sizeof(BF),cudaMemcpyDeviceToDevice,p.stream));
    });
    drain();
    double rel = 0;
    std::vector<BF> expected;
    each([&](unsigned r, Rank& p) {
        auto x = readback(p.x,n);
        if (!r) {
            rel = reference(peers,m,width,gather,x,readback(p.h,4*n),readback(p.a.inv_rms,m));
            expected = x;
        } else if (differences("peer",x.data(),expected.data(),n,width)) std::exit(9);
        if (p.a.xq) {
            RhtA8Rows ref{};
            const auto size = rht_workspace_bytes(m,width);
            MatrixView input{p.x,2ull*n,2ull*width,m,width,16,Dtype::Bf16};
            const unsigned block = p.a.ce_row_a8 ? width : 128;
            check(prequant_rht_a8(input,p.a.signs,128,block,{p.mem.alloc<uint8_t>(size),size,p.stream},ref));
            check(cudaStreamSynchronize(p.stream));
            if (readback(ref.xq,n) != readback(p.a.xq,n) ||
                readback(ref.scales,n/block) != readback(p.a.scales,n/block) ||
                readback(ref.weighted_sum,m) != readback(p.a.weighted_sum,m)) std::exit(9);
            if (p.a.ce_row_a8) {
                p.codes = ref.xq;
                p.scales = ref.scales;
                p.sums = ref.weighted_sum;
            }
        }
    });
    sliced = m >= Q8Transport::ce_rows && hdlab::epilogue::OutputColumns::supported(width);
    // Keep the legacy byte-exact check above. For stripe packing measure
    // reconstructed A8 against that BF16 boundary, and verify the signed
    // sum separately from the L2 comparison on both bases.
    if (m < Q8Transport::ce_rows) {
        const unsigned bases = m <= 8 ? 2 : 1;
        each([&](unsigned r, Rank& p) {
            auto& a = p.a;
            a.block_sums = p.mem.alloc<int>(bases*n/128);
            p.codes = p.mem.alloc<int8_t>(bases*n);
            p.scales = p.mem.alloc<float>(bases*n/128);
            p.sums = p.mem.alloc<float>(bases*m);
            if (bases==2) {
                a.second_signs=p.mem.put(std::vector<unsigned>(width/32,0x325ac631u));
                a.second_rotation=128;
            }
            check(cudaStreamSynchronize(nullptr));
            fill(r,p);
            run(r,p,0);
        });
        drain();
        each([&](unsigned r, Rank& p) {
            if (readback(p.x,n)!=expected) std::exit(9);
            auto& a=p.a;
            const auto codes=readback(a.xq,bases*n);
            const auto scales=readback(a.scales,bases*n/128);
            const auto sums=readback(a.weighted_sum,bases*m);
            for (unsigned b=0;b<bases;++b) {
                RhtA8Rows ref{};
                const auto size=rht_workspace_bytes(m,width);
                MatrixView input{p.x,2ull*n,2ull*width,m,width,16,Dtype::Bf16};
                check(prequant_rht_a8(input,b ? a.second_signs : a.signs,128,128,
                                      {p.mem.alloc<uint8_t>(size),size,p.stream},ref));
                check(cudaStreamSynchronize(p.stream));
                const auto rc=readback(ref.xq,n);
                const auto rs=readback(ref.scales,n/128);
                double err=0, norm=0;
                for (unsigned row=0;row<m;++row) {
                    double sum=0, mass=0;
                    for (unsigned j=row*width;j<(row+1)*width;++j) {
                        const auto i=b*n+j;
                        const double got=codes[i]*scales[i/128], want=rc[j]*rs[j/128];
                        err+=(got-want)*(got-want);
                        norm+=want*want;
                        sum+=got;
                        mass+=std::abs(got);
                    }
                    if (!(std::abs(sum-sums[b*m+row]) <= 1.e-6*(1+mass))) std::exit(9);
                }
                const double l2=std::sqrt(err/norm);
                std::printf("stripe_a8 rank=%u rows=%u gather=%u basis=%u rel_l2=%.8g\n",
                            r,m,unsigned(gather),b,l2);
                if (!(l2<=1.e-2)) std::exit(9);
            }
            check(cudaMemcpyAsync(p.codes,a.xq,bases*n,cudaMemcpyDeviceToDevice,p.stream));
            check(cudaMemcpyAsync(p.scales,a.scales,bases*n/128*sizeof(float),cudaMemcpyDeviceToDevice,p.stream));
            check(cudaMemcpyAsync(p.sums,a.weighted_sum,bases*m*sizeof(float),cudaMemcpyDeviceToDevice,p.stream));
        });
        drain();
    }
    auto capture = [&](auto body) {
        each([&](unsigned r, Rank& p) {
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(p.stream,cudaStreamCaptureModeThreadLocal));
            body(r,p);
            check(cudaStreamEndCapture(p.stream,&graph));
            check(cudaGraphInstantiate(&p.exec,graph,0));
            check(cudaGraphDestroy(graph));
            check(cudaGraphUpload(p.exec,p.stream));
            check(cudaStreamSynchronize(p.stream));
        });
    };
    auto replay = [&] { each([](unsigned, Rank& p) { check(cudaGraphLaunch(p.exec,p.stream)); }); };
    capture([&](unsigned r, Rank& p) {
        fill(r,p);
        run(r,p,0);
        validate<<<(n+255)/256,256,0,p.stream>>>(n,p.epoch,p.x,p.baseline,p.mismatch);
        if (p.codes) {
            const unsigned len=n*(p.a.second_rotation ? 2 : 1);
            validate_a8<<<(len+255)/256,256,0,p.stream>>>(len,p.epoch,p.a,p.codes,p.scales,p.sums,p.mismatch);
        }
        advance<<<1,1,0,p.stream>>>(p.epoch);
    });
    for (unsigned i=0; i<replays; ++i) replay();
    drain();
    each([&](unsigned r, Rank& p) {
        const unsigned fail = readback(p.mismatch,1)[0];
        if (fail || readback(p.epoch,1)[0] != replays || readback(ring.local_abort[r],1)[0]) {
            std::fprintf(stderr,"comm replay failure rank=%u rows=%u first_bad=%u\n",r,m,fail);
            std::exit(9);
        }
        check(cudaGraphExecDestroy(p.exec));
    });
    const bool ce = m >= Q8Transport::ce_rows;
    std::printf("comm_mhc path=%s tp=%u rows=%u gather=%u replays=%u rel_l2=%.8g bit_diff=0 graph_diff=0\n",
                ce ? "ce_int8" : "true_ring", peers,m,unsigned(gather),replays,rel);
    if (sliced) std::printf("column_ce rows=%u slices=%u bit_diff=0\n",m,parts);
    if (!gather) {
        const unsigned count = ce ? 1 : steps;
        capture([&](unsigned r, Rank& p) {
            for (unsigned i=0; i<count; ++i) run(r,p,i);
        });
        replay();
        drain();
        std::vector<float> times;
        for (unsigned i=0; i<31; ++i) {
            each([](unsigned, Rank& p) {
                check(cudaEventRecord(p.start,p.stream));
                check(cudaGraphLaunch(p.exec,p.stream));
                check(cudaEventRecord(p.stop,p.stream));
            });
            float maximum = 0;
            each([&](unsigned, Rank& p) {
                check(cudaEventSynchronize(p.stop));
                float ms{};
                check(cudaEventElapsedTime(&ms,p.start,p.stop));
                maximum = std::max(maximum,ms);
            });
            times.push_back(maximum);
        }
        std::sort(times.begin(),times.end());
        std::printf("%s=%.6f rows=%u steps=%u samples=%zu payload_bytes=%zu\n",
            ce ? "ce_int8_mhc_ms" : "mhc_ar_80steps_ms",times[times.size()/2],m,count,times.size(),
            Q8Transport::bytes(n));
        each([](unsigned, Rank& p) { check(cudaGraphExecDestroy(p.exec)); });
    }
    each([&](unsigned r, Rank& p) {
        const auto state = readback(ring.q8.control[r],1)[0];
        const auto tickets = readback(ring.completed[r],ring.capacity);
        if ((ce && state.generation != 1 + replays + (gather ? 0 : 32)) ||
            state.next_tile || state.arrived || readback(ring.local_abort[r],1)[0] ||
            std::any_of(tickets.begin(),tickets.end(),[](unsigned x){return x != 0;})) std::exit(9);
        check(cudaEventDestroy(p.packed));
        check(cudaEventDestroy(p.done));
        check(cudaStreamDestroy(p.copy));
        check(cudaEventDestroy(p.start));
        check(cudaEventDestroy(p.stop));
        check(cudaStreamDestroy(p.stream));
        for (auto* ptr : p.mem.ptrs) check(cudaFree(ptr));
        p.mem.ptrs.clear();
    });
}
} // namespace comm_test
