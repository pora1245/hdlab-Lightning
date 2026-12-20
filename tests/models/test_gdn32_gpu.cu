namespace {
// Exercise both specializations without changing the pre-seal environment cache.
void gdn_coalw_parity(DeviceGdn b,bool packed) {
    const size_t tiles = size_t(gdn_heads)*((b.tokens+31)/32);
    Buffer<uint8_t> ref(tiles*wy_chunk_bytes);
    auto run = [&](void* work,bool coalw) {
        DeviceGdn input = b;
        input.work = work;
        std::memset(work,0xff,ref.size);
        gpu(test_gdn_wy_prep(input,packed,coalw));
        gpu(cudaDeviceSynchronize());
    };
    run(ref.p,false);
    run(b.work,true);

    // Compare each BF16 field separately, excluding record padding.
    constexpr size_t matrix = 32*128, gram = 32*32;
    static_assert((4*matrix+gram)*sizeof(uint16_t)+16 == wy_chunk_bytes);
    Buffer<float> x(tiles*matrix), y(x.size);
    size_t offset = 0;
    for (size_t width : {matrix,matrix,matrix,matrix,gram,size_t(1)}) {
        auto unpack = [&](const void* work,float* dst) {
            for (size_t i = 0; i < tiles; ++i) {
                const auto* src = static_cast<const uint8_t*>(work)+i*wy_chunk_bytes+offset;
                if (width == 1) std::memcpy(dst+i,src,sizeof(float));
                else for (size_t j = 0; j < width; ++j)
                    dst[i*width+j] = quant::from_bf16(reinterpret_cast<const uint16_t*>(src)[j]);
            }
        };
        unpack(ref.p,x.p);
        unpack(b.work,y.p);
        // Error checks both inputs for NaNs and infinities.
        CHECK(Error(x.p,y.p,tiles*width).cosine_sim >= .999999);
        offset += width*sizeof(uint16_t);
    }
    std::printf("GDN CoalW heads=%u n=%u packed=%d nan_inf=0\n",gdn_heads,b.tokens,int(packed));
}

// Compare raw state and output bits, including compact BF16 stores and tails.
void gdn_v64_parity(DeviceGdn b,const float* initial) {
    Buffer<BatchRow> row(1);
    row[0] = b.batch[0];
    b.batch = row.p;
    auto compare = [&]<class State,class Output>() {
        constexpr size_t count = recurrent_bytes/sizeof(float);
        constexpr bool compact = sizeof(Output) == 2;
        b.bf16_state = sizeof(State) == 2;
        Buffer<State> ref(count), got(count);
        Buffer<Output> y(size_t(b.tokens)*gdn_heads*state_dim), wide(y.size);
        for (size_t i = 0; i < count; ++i) {
            if constexpr (sizeof(State) == 2) ref[i] = quant::to_bf16(initial[i]);
            else ref[i] = initial[i];
        }
        std::copy_n(ref.p,count,got.p);
        auto run = [&](State* state,Output* out,bool v64) {
            std::memset(out,0xff,y.size*sizeof(Output));
            row[0].state = reinterpret_cast<uint8_t*>(state);
            b.out = reinterpret_cast<float*>(out);
            gpu(test_gdn_recur64(b,compact,v64));
            gpu(cudaDeviceSynchronize());
        };
        run(ref.p,y.p,false);
        run(got.p,wide.p,true);
        auto exact = []<class T>(const Buffer<T>& a,const Buffer<T>& d) {
            CHECK(std::memcmp(a.p,d.p,a.size*sizeof(T)) == 0);
            for (size_t i = 0; i < a.size; ++i) {
                if constexpr (sizeof(T) == 2) CHECK(std::isfinite(quant::from_bf16(a.p[i])));
                else CHECK(std::isfinite(a.p[i]));
            }
        };
        exact(ref,got);
        exact(y,wide);
    };
    compare.operator()<float,float>();
    compare.operator()<uint16_t,float>();
    compare.operator()<uint16_t,uint16_t>();
    std::printf("GDN V32 vs V64 heads=%u tokens=%u state/output bitwise equal nan_inf=0\n",
                gdn_heads,b.tokens);
}
} // namespace

// The kernel-only GDN32 binary supplies already normalized QKV. Production
// runs both convolution variants, including halo reads and ring publication.
void gdn_bf16_conv_parity() {
    constexpr unsigned span = key_heads*state_dim, width = gdn_heads*state_dim;
    constexpr unsigned count = stored_recurrent_bytes(true)/sizeof(uint16_t);
    for (unsigned n : {64u,65u,127u,128u,256u,300u}) {
        Buffer<float> raw(n*channels), a(n*gdn_heads), b(a.size);
        Buffer<float> ref(n*width), got(ref.size), final_ref(count), final_got(count);
        Buffer<uint16_t> initial(count), state(count);
        Buffer<BatchRow> rows(n);
        randomize(raw.p,raw.size,.1f);
        for (size_t i = 0; i < a.size; ++i) {
            a[i] = .85f+.1f*sample();
            b[i] = .5f+.25f*sample();
        }
        for (size_t i = 0; i < count; ++i) initial[i] = quant::to_bf16(.001f*sample());
        rows[0].count = n;
#ifndef HDLAB_QWEN38_TEST_GDN32
        Buffer<float> conv(4*channels), decay(gdn_heads), bias(gdn_heads);
        Buffer<float> halo(3*channels), ring(halo.size), published(halo.size);
        const auto w = vector_weight(conv), d = vector_weight(decay), dt = vector_weight(bias);
        randomize(halo.p,halo.size);
#endif
        for (bool packed : {false,true}) {
            const size_t prefix = raw.size*(packed ? sizeof(uint16_t) : sizeof(float));
            const size_t need = size_t(gdn_heads)*((n+31)/32)*wy_chunk_bytes;
            Buffer<uint8_t> scratch(prefix+need);
            std::memset(scratch.p,0xff,scratch.size);
            auto* qkv = reinterpret_cast<float*>(scratch.p);
            auto* out = packed ? got.p : ref.p;
            std::memset(out,0xff,ref.size*sizeof(float));
            Buffer<float> ga(a.size), gb(b.size);
            std::copy_n(a.p,a.size,ga.p);
            std::copy_n(b.p,b.size,gb.p);
#ifdef HDLAB_QWEN38_TEST_GDN32
            if (packed) {
                for (size_t i = 0; i < raw.size; ++i)
                    reinterpret_cast<uint16_t*>(qkv)[i] = quant::to_bf16(raw[i]);
            } else std::copy_n(raw.p,raw.size,qkv);
#else
            std::copy_n(halo.p,halo.size,ring.p);
            for (unsigned i = 0; i < n; ++i) {
                rows[i].pos = i+5;
                rows[i].state = reinterpret_cast<uint8_t*>(ring.p);
            }
            const auto run = packed ? test_conv_norm_bf16 : test_conv_norm;
            CHECK(run(n,rows.p,raw.p,ga.p,gb.p,w,d,dt,qkv));
            gpu(cudaDeviceSynchronize());
            if (packed) CHECK(!std::memcmp(published.p,ring.p,ring.size*sizeof(float)));
            else std::copy_n(ring.p,ring.size,published.p);
#endif
            std::copy_n(initial.p,count,state.p);
            rows[0].state = reinterpret_cast<uint8_t*>(state.p);
            const unsigned step = packed ? span/2 : span;
            DeviceGdn scan{nullptr,out,qkv,qkv+step,qkv+2*step,ga.p,gb.p,n};
            scan.batch = rows.p;
            scan.sequences = 1;
            scan.bf16_state = scan.fast = true;
            scan.work = scratch.p+prefix;
            if (packed) {
                scan.work_bytes = need-1;
                CHECK(launch_gdn(scan,nullptr,false,nullptr,true) == cudaErrorInvalidValue);
            }
            scan.work_bytes = need;
            gdn_coalw_parity(scan,packed);
            gpu(launch_gdn(scan,nullptr,false,nullptr,packed));
            gpu(cudaDeviceSynchronize());
            for (size_t i = 0; i < count; ++i)
                (packed ? final_got : final_ref)[i] = quant::from_bf16(state[i]);
        }
        std::printf("GDN BF16 QKV heads=%u n=%u output/state\n",gdn_heads,n);
        CHECK(Error(ref.p,got.p,ref.size).cosine_sim >= .9999);
        CHECK(Error(final_ref.p,final_got.p,count).cosine_sim >= .9999);
        std::puts("nan_inf=0");
    }
}

// Included by the production parity harness for both 32 and 48 value heads.
void gdn_prefill_parity() {
    constexpr unsigned span = key_heads*state_dim, width = gdn_heads*state_dim;
#ifndef HDLAB_QWEN38_TEST_GDN32
    Packed weight(2560,width,2048,fitq10::Code::t5,128);
#endif
    for (unsigned n : {64u,65u,127u,128u,256u,300u}) for (bool packed : {false,true}) {
        const unsigned seqs = packed ? 3 : 1, slots = (n+31)/32+seqs-1;
        constexpr unsigned stride = stored_recurrent_bytes(true)/2;
        Buffer<uint16_t> state(seqs*stride), candidate(state.size);
        Buffer<float> qkv(n*channels), decay(n*gdn_heads), beta(decay.size);
        Buffer<float> ref(n*width), got(ref.size);
        Buffer<uint8_t> wy(size_t(gdn_heads)*slots*wy_chunk_bytes);
        Buffer<BatchRow> rows(n);
        randomize(qkv.p,qkv.size,.1f);
        for (size_t i = 0; i < decay.size; ++i) {
            decay[i] = .85f+.1f*sample();
            beta[i] = .5f+.25f*sample();
        }
        for (size_t i = 0; i < state.size; ++i)
            candidate[i] = state[i] = quant::to_bf16(.001f*sample());
        unsigned first = 0;
        for (unsigned s = 0; s < seqs; ++s) {
            rows[s].start = first;
            rows[first].state = reinterpret_cast<uint8_t*>(state.p+s*stride);
            rows[first].count = s+1 == seqs ? n-first : s ? 33 : 5;
            first += rows[first].count;
        }
        DeviceGdn scan{nullptr,ref.p,qkv.p,qkv.p+span,qkv.p+2*span,decay.p,beta.p,n};
        scan.batch = rows.p;
        scan.sequences = seqs;
        scan.bf16_state = true;
        scan.fast = true;
        scan.work = wy.p;
        scan.work_bytes = wy.size;
        gpu(launch_gdn(scan,nullptr));
        gpu(cudaDeviceSynchronize());
        for (unsigned s = 0; s < seqs; ++s)
            rows[rows[s].start].state = reinterpret_cast<uint8_t*>(candidate.p+s*stride);
        scan.out = got.p;
        bool compact = false;
        gpu(launch_gdn(scan,nullptr,false,&compact));
        gpu(cudaDeviceSynchronize());
        CHECK(compact);
        CHECK(!std::memcmp(state.p,candidate.p,state.size*sizeof(uint16_t)));
        std::printf("GDN BF16 recurrent output heads=%u n=%u sequences=%u\n",gdn_heads,n,seqs);
        Buffer<float> unpacked(got.size);
        for (size_t i = 0; i < got.size; ++i)
            unpacked[i] = quant::from_bf16(reinterpret_cast<uint16_t*>(got.p)[i]);
        CHECK(Error(ref.p,unpacked.p,ref.size).cosine_sim >= .9999);
#ifndef HDLAB_QWEN38_TEST_GDN32
        Buffer<float> gate(ref.size), gain(state_dim), scale(2*n);
        Buffer<int32_t> sums(2*n);
        Buffer<int8_t> codes(2*ref.size);
        randomize(gate.p,gate.size);
        randomize(gain.p,gain.size,.25f);
        const Tensor norm = vector_weight(gain);
        fitq10::sm80::RhtRows x{codes.p,scale.p,sums.p,width,n};
        fitq10::sm80::RhtRows y{codes.p+ref.size,scale.p+n,sums.p+n,width,n};
        CHECK(test_gdn_rht(n,ref.p,gate.p,norm,weight.w,x,false));
        CHECK(test_gdn_compact_rht(n,got.p,gate.p,norm,weight.w,y));
        gpu(cudaDeviceSynchronize());
        for (auto packet : {x,y}) for (unsigned t = 0; t < n; ++t) {
            int sum = 0;
            for (unsigned j = 0; j < width; ++j) {
                const unsigned i = t*width+j;
                sum += packet.xq[i];
                (packet.xq == x.xq ? ref : unpacked)[i] = packet.xq[i]*packet.xamax[t]/127.f;
            }
            CHECK(sum == packet.xsum[t]);
        }
        CHECK(Error(ref.p,unpacked.p,ref.size).cosine_sim >= .9999);
#endif
        std::puts("nan_inf=0");
    }
    gdn_bf16_conv_parity();
}
