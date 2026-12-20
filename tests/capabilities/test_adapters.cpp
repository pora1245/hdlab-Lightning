#include "../core/check.hpp"
#include "abi/abi_shim.hpp"
#include "capabilities/vision/vision_sm80.cuh"
#include "capabilities/drafter/drafter_suite.hpp"
#include <algorithm>
#include <numeric>
#include <cstring>

using namespace hdlab;
using namespace hdlab::drafter;
using namespace hdlab::vision;

static void images() {
    VisionEncoder off({});
    const auto c = off.cost();
    CHECK(!c.weights && !c.host_bytes && !c.slot_bytes && !c.scratch_bytes && !c.launches);
    VisionSpan output;
    CHECK(!off.project({},1,1,1,{},output));
    CHECK(!off.cost().launches);
    VisionEncoder model({5*tile_pixels,6,8,17});
    uint32_t n;
    CHECK(!model.dimensions(UINT32_MAX,UINT32_MAX,UINT32_MAX,n));
    CHECK(!model.dimensions(1,2,3,n));
    CHECK(model.dimensions(1,2,2,n) && n == 4);
    std::vector<std::byte> ws(model.cost().scratch_bytes);
    Workspace work{ws.data(),ws.size(),nullptr};
    std::vector<uint16_t> data(4*tile_width,pack_bf16(.25f));
    std::vector<int32_t> ids{1,17,17,17,17,2,17};
    auto s = abi::record<VisionSpanC>();
    s.first_row = 1;
    s.grid_t = s.encoding = 1;
    s.grid_h = s.grid_w = 2;
    s.hidden = 8;
    s.token_count = 4;
    s.rope_delta = -2;
    s.data = s.positions = abi::record<BufferC>();
    s.data.rank = s.positions.rank = HDLAB_NONE;
    s.data.ptr = data.data();
    s.data.bytes = data.size()*2;
    CHECK(model.prepare(s,ids,1,0,work,output));
    CHECK(model.cost().launches == 2*27+2);
    CHECK(output.rope_delta == -2 && output.positions[11] == 2 && output.embeddings.size() == 32);
    CHECK(std::any_of(output.embeddings.begin(),output.embeddings.end(),[](auto x){return x != 0;}));
    ids[2] = 1;
    CHECK(!model.prepare(s,ids,1,0,work,output));
    ids[2] = 17;
    ++s.rope_delta;
    CHECK(!model.prepare(s,ids,1,0,work,output));
    --s.rope_delta;
    --s.data.bytes;
    CHECK(!model.prepare(s,ids,1,0,work,output));
    ++s.data.bytes;
    CHECK(!model.prepare(s,ids,1,0,{ws.data(),1,nullptr},output));
    std::array<int32_t,3> pos{4,4,4};
    std::array<uint16_t,8> emb{};
    emb.fill(pack_bf16(1.f));
    s.data.ptr = emb.data();
    s.data.bytes = sizeof(emb);
    s.positions.ptr = pos.data();
    s.positions.bytes = sizeof(pos);
    s.encoding = 0;
    s.grid_w = s.grid_h = s.token_count = 1;
    s.first_row = 6;
    VisionSpan spans[2] = {output,{}};
    CHECK(model.prepare(s,ids,6,-2,work,spans[1]));
    std::array<uint16_t,56> dest{};
    std::array<int32_t,21> positions{};
    int64_t delta = 0;
    VisionBatch batch{0,0,7,8,spans,dest,positions};
    CHECK(splice_vision<true>(&batch,&delta));
    CHECK(delta == -2 && positions.back() == 4 && dest.back() == emb[0] && !dest[0]);
    spans[1].first_row = 4;
    CHECK(!splice_vision<true>(&batch,&delta));
    CHECK(splice_vision<false>(nullptr,nullptr));
    pos[1] = 5;
    CHECK(!model.prepare(s,ids,6,-2,work,spans[1]));
}
static bool predict(std::span<const WeightView> views, StorageView, StorageView,
                    const TapBuffer*, Workspace, std::span<const int32_t> ids, std::span<int32_t> out) {
    if (views.empty()) return false;
    std::fill(out.begin(),out.end(),ids.empty() ? 1 : ids.back());
    return true;
}
static void adapters() {
    SuffixDrafter suffix;
    int32_t hist[] = {1,2,3,4,1,2}, result[2]{};
    StorageView h{hist,sizeof(hist),4,4,Dtype::U32};
    CHECK(suffix.propose(h,{},nullptr,{},result) && result[0] == 3 && result[1] == 4);
    CHECK(!suffix.cost().scratch_bytes && !suffix.cost().weights && !suffix.cost().launches);
    NativeMtpStub stub;
    CHECK(stub.init({},{}));
    CHECK(!stub.tap_hidden({},{},{}) && !stub.propose({}, {},nullptr,{},result));
    CHECK(stub.update({},1,{}));
    CHECK(suffix.init({},{}));
    CHECK(!suffix.tap_hidden({},{},{}));
    suffix.remember(42,43);
    suffix.remember(43,44);
    int32_t singleton = 42;
    CHECK(suffix.candidates({&singleton,1},result) == 2 && result[0] == 43 && result[1] == 44);
    CHECK(suffix.update(result,.5f,{}) && suffix.accepted() == 2);
    CHECK(!suffix.update(result,NAN,{}) && suffix.accepted() == 2);
    CHECK(suffix.init({.token_recycling=false},{}));
    CHECK(!suffix.candidates({&singleton,1},result));
    Digest digest{};
    CHECK(!parse_sha256("abc",digest));
    CHECK(parse_sha256("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",digest));
    Target t{digest,{2},2560,248320,48};
    std::vector<WeightView> views(34);
    for (auto& view : views) {
        view.rows = view.columns = 1;
        view.format = QuantFormatId::Exact;
        view.data = h;
    }
    Sidecar s{Container::Fitq,digest,t.tokenizer,{3},0,0,1024,0,t.hidden,t.vocab,1,true,views,{}};
    ExternalMtpDrafter mtp;
    s.weights_sha256[4] ^= 1;
    CHECK(!mtp.bind(t,s,predict));
    s.weights_sha256 = digest;
    s.verified = false;
    CHECK(!mtp.bind(t,s,predict));
    s.verified = true;
    CHECK(mtp.bind(t,s,predict));
    CHECK(mtp.init({.block_size=3,.confidence_threshold=.5f},{}));
    CHECK(!mtp.tap_hidden({},{},{}));
    std::vector<int32_t> ids(65536);
    std::iota(ids.begin(),ids.end(),0);
    ids[10] = ids[20];
    CHECK(!mtp.vocab64k(ids));
    ids[10] = 10;
    CHECK(mtp.vocab64k(ids));
    ids.push_back(65536);
    CHECK(!mtp.vocab64k(ids) && mtp.draft_ids().size() == 65536);
    std::vector<uint16_t> x(t.hidden);
    StorageView hidden{x.data(),x.size()*2,2,2,Dtype::Bf16};
    CHECK(mtp.propose(h,hidden,nullptr,{},result) && result[1] == 65535);
    CHECK(!mtp.propose(h,{},nullptr,{},result));
    CHECK(mtp.update({},.2f,{}) && !mtp.depth(2));
    CHECK(!mtp.propose(h,hidden,nullptr,{},result) && mtp.cost().launches == 1);
    CHECK(mtp.update({},1.f,{}) && mtp.depth(2) == 2);
    ExternalMtpDrafter legacy;
    s.format = Container::Vxd;
    s.fingerprint = vxd_fingerprint;
    s.token_tag = vxd_token_tag;
    s.inventory = {3,1,11,10,9};
    LegacyMapping m{vxd_fingerprint,vxd_token_tag,digest,t.tokenizer,s.file_sha256};
    CHECK(!legacy.bind(t,s,predict));
    ++m.token_tag;
    CHECK(!legacy.bind(t,s,predict,&m));
    --m.token_tag;
    CHECK(legacy.bind(t,s,predict,&m));
    CHECK(legacy.propose(h,hidden,nullptr,{},result));
    DFlash2TapClient client;
    TapConfig cfg{2,11,kv_limit+1,100,8,t.vocab,2,48,{0,1,7,20,47}};
    CHECK(!client.bind_synthetic(cfg));
    cfg.kv_bytes = kv_limit;
    CHECK(client.bind_synthetic(cfg));
    CHECK(client.init({.tap_layers=cfg.layer_ids,.block_size=7},{}));
    TapBuffer tap;
    CHECK(!client.lease(11,1,0,2,cfg.layer_ids,0,160,tap));
    CHECK(!client.lease(11,2,0,2,cfg.layer_ids,2,160,tap));
    CHECK(client.lease(11,2,0,2,cfg.layer_ids,0,160,tap));
    uint16_t activations[16]{};
    for (auto l : cfg.layer_ids) {
        CHECK(!client.propose(h,{},&tap,{},result));
        activations[15] = l;
        CHECK(client.capture(tap,{11,2,0,l,2,8,2,std::as_bytes(std::span{activations})}));
    }
    CHECK(static_cast<uint16_t*>(tap.data)[79] == 47);
    CHECK(client.propose(h,{},&tap,{},result));
    ++tap.generation;
    CHECK(!client.propose(h,{},&tap,{},result));
    CHECK(record_tap<false>(nullptr,nullptr));
    CHECK(admitted_depth({5,2,8,0,2,100,1,2,true,false}) == 5);
    CHECK(!admitted_depth({5,2,8,2,2,100,1,2,true,false}));
}
static void verification() {
    int32_t tokens[] = {7,8,9,10,11};
    uint32_t parents[] = {no_row,0,0,1,2}, words[5], path[5];
    VerifyNode nodes[5];
    CHECK(candidate_tree(VerifyKind::Tree,5,63,2,tokens,parents,nodes,words));
    VerifyBatch batch{VerifyKind::Tree,5,2,63,nodes,words};
    TargetDraw draws[5] = {{9,true,false},{},{11,true,false},{},{123,true,false}};
    VerifyResult res;
    CHECK(verify_path(batch,draws,6,10,path,res));
    CHECK(res.cut == 66 && res.pending == 123 && res.accepted_count == 2 &&
          res.next_rng_offset == 13 && path[0] == 7 && path[1] == 9);
    words[4] |= 2;
    CHECK(!validate_verify(batch));
    CHECK(candidate_tree(VerifyKind::Chain,0,63,4,tokens,{},nodes,words));
    for (unsigned reject = 0; reject < 5; ++reject) {
        for (unsigned i = 0; i < 5; ++i) draws[i] = {i == reject ? 999u : 8+i,true,false};
        CHECK(verify_path({VerifyKind::Chain,0,4,63,nodes,words},draws,6,10,path,res));
        CHECK(res.pending == 999 && res.accepted_count == reject && res.cut == 64+reject);
    }
}
static bool block_predict(std::span<const WeightView> views, const WeightView* head,
                          TapAttnKind kind, StorageView, StorageView, const TapBuffer& tap,
                          Workspace, std::span<int32_t> ids, std::span<float> scores) {
    CHECK(kind == TapAttnKind::SlidingAttention && tap.layer_ids.size() == 7);
    CHECK(views.size() == 1 && views[0].format == QuantFormatId::FitqPacked);
    CHECK(head && head->format == QuantFormatId::Plain8 && ids.size() == 8);
    std::iota(ids.begin(),ids.end(),1);
    std::fill(scores.begin(),scores.end(),.9f);
    scores[3] = .4f;
    return true;
}
static void unified(const char* file, const char* digest) {
    auto source = fitq10::Container::open(file,{digest});
    LinearView invalid;
    CHECK(!invalid.bind(source,"missing") && !invalid.bind(source,"a"));
    for (const auto* name : {"á","layers.2.ff.3.down","b","c","d"}) {
        LinearView m;
        CHECK(m.bind(source,name));
        const auto& w = m.descriptor;
        CHECK(m.valid(w.rows,w.columns) && !m.valid(w.rows+1,w.columns));
        std::vector<float> x(w.columns), work(w.columns+w.rows), result(w.rows);
        std::iota(x.begin(),x.end(),-.5f);
        linear(m,w.columns,w.rows,x.data(),work.data(),result.data(),0);
        std::vector<float> matrix(w.rows*w.columns);
        if (w.format != QuantFormatId::Exact) CHECK(fitq10::decode_matrix(w,matrix));
        for (unsigned r = 0; r < w.rows; ++r) {
            float expected = 0;
            for (unsigned c = 0; c < w.columns; ++c) expected += x[c]*matrix[r*w.columns+c];
            CHECK(std::abs(result[r]-expected) <= 1e-4f*(1+std::abs(expected)));
        }
        --m.descriptor.data.bytes;
        CHECK(!m.valid(w.rows,w.columns));
    }
    // A complete mixed tower, including a BF16 patch, packed FFN and
    // two-sided plain8 projector from the same mapping as the drafter.
    Tower tower;
    std::vector<uint16_t> patch(16*tile_width);
    float bias[16], norm[16], zeros[48*16]{};
    std::iota(bias,bias+16,.5f);
    std::fill_n(norm,16,1.f);
    auto& patch_view = tower.patch.descriptor;
    patch_view.format = QuantFormatId::Bf16;
    patch_view.rows = 16;
    patch_view.columns = tile_width;
    patch_view.data = {patch.data(),patch.size()*2,tile_width*2,2,Dtype::Bf16};
    tower.patch.bias = bias;
    CHECK(tower.projector.bind(source,"b"));
    for (auto& m : tower.block) {
        m.norm1.weight = m.norm2.weight = norm;
        m.qkv.weight = m.out.weight = m.up.weight = zeros;
        CHECK(m.down.bind(source,"c"));
    }
    tower.resident_bytes = patch_view.data.bytes+sizeof(zeros)+sizeof(norm)+sizeof(bias);
    CHECK(capabilities::charge_weight(tower.projector.descriptor,tower.resident_bytes));
    CHECK(capabilities::charge_weight(tower.block[0].down.descriptor,tower.resident_bytes));
    VisionEncoder encoder({tile_pixels,1,16,17,16,2,32},&tower);
    CHECK(encoder.cost().weights == tower.resident_bytes);
    std::vector<float> temp(encoder.cost().scratch_bytes/4);
    Workspace ws{temp.data(),temp.size()*4,nullptr};
    uint16_t pixels[tile_width]{};
    MatrixView image{pixels,sizeof(pixels),sizeof(pixels),1,tile_width,2,Dtype::Bf16};
    VisionSpan result_span;
    CHECK(encoder.project(image,1,1,1,ws,result_span));
    float expected[16], scratch[32];
    linear(tower.projector,16,16,bias,scratch,expected,0);
    for (unsigned i = 0; i < 16; ++i) CHECK(result_span.embeddings[i] == pack_bf16(expected[i]));
    --tower.block[5].down.descriptor.columns;
    CHECK(!encoder.project(image,1,1,1,ws,result_span));
    const auto* head = capabilities::weight(source,"b");
    std::string_view names[] = {"c"};
    TapConfig binding{3,17,DraftLayout{}.bytes(),0,16,16,2,48,{20,28,32,36,40,44,45}};
    BlockTapDrafter shared, own;
    auto project = [](std::span<const WeightView> w,int32_t token,uint64_t pos,
                      std::span<float> k,std::span<float> v) {
        CHECK(w.size() == 1 && k.size() == 40*128 && k.size() == v.size());
        std::fill(k.begin(),k.end(),float(token));
        std::fill(v.begin(),v.end(),0.f);
        v[0] = 2.f+pos;
        return true;
    };
    auto predict_ring = [](std::span<const WeightView> w,const WeightView* h,TapAttnKind kind,
                           StorageView history,StorageView hidden,const TapBuffer& tap,Workspace ws,
                           const DraftRing& ring,std::span<int32_t> ids,std::span<float> confidence) {
        CHECK(ring.end() == 1 && ring.committed() == 0);
        float q[128]{}, out[128];
        CHECK(ring.attend(0,0,0,q,out) && std::abs(out[0]-2.f) < 1e-5f);
        return block_predict(w,h,kind,history,hidden,tap,ws,ids,confidence);
    };
    CHECK(shared.bind(binding,source,{names,head,true,project,predict_ring},nullptr));
    CHECK(shared.bound_ring());
    CHECK(own.bind(binding,source,{names,head,false},block_predict));
    uint64_t head_bytes = 0;
    CHECK(capabilities::charge_weight(*head,head_bytes));
    CHECK(own.cost().weights == shared.cost().weights+head_bytes && head_bytes);
    DrafterConfig cfg{binding.layer_ids,TapAttnKind::SlidingAttention,8,true,true,.5f};
    CHECK(!own.init(cfg,{}));
    CHECK(shared.init(cfg,{}) && shared.attention() == TapAttnKind::SlidingAttention);
    TapBuffer tap;
    CHECK(shared.lease(17,3,1,1,binding.layer_ids,0,shared.tap_bytes(),tap));
    std::array<uint16_t,32> activation{};
    StorageView x{activation.data(),sizeof(activation),32,2,Dtype::Bf16};
    DrafterAdapterIface& hooks = shared;
    for (auto id : binding.layer_ids) {
        activation[16] = id;
        CHECK(hooks.tap_hidden(tap,x,{}));
    }
    CHECK(!hooks.tap_hidden(tap,x,{}));
    CHECK(static_cast<const uint16_t*>(tap.data)[6*16] == 45);
    int32_t result[8]{};
    StorageView history{nullptr,0,4,4,Dtype::U32};
    CHECK(shared.select(0,9));
    CHECK(hooks.propose(history,{},&tap,{},result));
    CHECK(shared.ring(0)->end() == 4);
    CHECK(shared.candidate_count() == 3 && std::abs(shared.mean_confidence()-.9f) < 1e-6f);
    CHECK(hooks.update({result,2},.25f,{}) && shared.accepted() == 2 && !shared.depth(8));
    CHECK(shared.ring(0)->end() == 3 && shared.ring(0)->committed() == 3);
    CHECK(!hooks.propose(history,{},&tap,{},result));
    CHECK(hooks.update({},.75f,{}) && shared.depth(8) == 6);
    CHECK(shared.depth(6) == 6);
    CHECK(!hooks.propose(history,{},&tap,{},result));
    binding.layer_ids.back() = 44;
    CHECK(!BlockTapDrafter{}.bind_synthetic(binding));
    binding.layer_ids.back() = 48;
    CHECK(!BlockTapDrafter{}.bind_synthetic(binding));
}
static void sliding_ring() {
    static_assert(DraftLayout{}.allocation(16) == 16ULL*4112*10560);
    CHECK(DraftLayout{}.allocation(16) < (648ULL<<30)/1000);
    CHECK(!DraftLayout{}.allocation(100) && !DraftLayout{2047,4}.valid() &&
          !DraftLayout{4097,4}.valid() && !DraftLayout{4096,8}.valid());
    for (unsigned sink : {0u,4u,16u}) {
        DraftLayout layout{2049,sink};
        std::vector<std::byte> memory(layout.bytes()), before(layout.bundle_bytes()), after(before.size());
        DraftRing r;
        CHECK(r.bind(layout,memory));
        constexpr uint64_t wrap = 4107;
        // Initialize a saturated ring from a valid compact image.
        for (unsigned i = 0; i < layout.planes*layout.window; ++i) {
            float one = 1;
            std::memcpy(before.data()+layout.planes*layout.window*128+i*4,&one,4);
        }
        CHECK(r.transfer(before,wrap,true));
        std::array<float,40*128> x{}, y{};
        for (unsigned j = 0; j < 128; ++j) {
            x[j] = std::sin(float(j));
            y[j] = std::cos(float(j));
        }
        CHECK(r.append(x,y) && r.commit(1));
        CHECK(r.transfer(before,wrap+1,false));
        for (unsigned i = 0; i < 16; ++i) CHECK(r.append(x,y));
        CHECK(!r.append(x,y));
        CHECK(r.size() == layout.window);
        for (unsigned j = 0; j < sink; ++j) CHECK(r.position(j,r.end()) == j);
        CHECK(r.position(sink,r.end()) == r.end()-layout.window+sink);
        r.rewind();
        CHECK(r.end() == wrap+1 && r.transfer(after,r.end(),false) && before == after);
        for (unsigned j = 0; j < layout.planes; ++j)
            CHECK(uintptr_t(r.codes(j,wrap))%16 == 0);
        float expected[128];
        std::copy_n(x.data(),128,expected);
        for (unsigned j = 0; j < 64; ++j) {
            const float t = float(wrap)*std::pow(1e7f,-float(j)/64);
            expected[j] = x[j]*std::cos(t)-x[j+64]*std::sin(t);
            expected[j+64] = x[j]*std::sin(t)+x[j+64]*std::cos(t);
        }
        quant::rht_kv::rotate<128>(expected);
        for (unsigned j = 0; j < 128; ++j)
            CHECK(std::abs(r.codes(0,wrap)[j]*r.scale(0,wrap)-expected[j]) <= r.scale(0,wrap)*.501f);
        for (unsigned j = 0; j < 8; ++j) CHECK(r.append(x,y));
        CHECK(r.commit(3) && r.end() == wrap+4);
        CHECK(r.transfer(after,r.end(),false));
        CHECK(r.transfer(before,wrap+1,true));
        for (unsigned j = 0; j < 3; ++j) CHECK(r.append(x,y) && r.commit(1));
        CHECK(r.transfer(before,r.end(),false) && before == after);
        r.reset();
        for (unsigned i = 0; i < sink; ++i) CHECK(r.append(x,y) && r.commit(1));
        CHECK(r.resume_suffix(wrap));
        CHECK(r.committed() == wrap-layout.window+sink);
        CHECK(!r.resume_suffix(wrap));
        r.reset();
        float result[128];
        CHECK(r.append(x,y) && r.attend(0,0,0,DraftRing::Vector{x.data(),128},result));
        for (unsigned j = 0; j < 128; ++j) CHECK(std::abs(result[j]-y[j]) < .025f);
    }
}
int main(int argc, char** argv) {
    sliding_ring();
    CHECK(argc == 3);
    unified(argv[1],argv[2]);
    images();
    adapters();
    verification();
    std::puts("Vision, adapters, tap leases and per-depth verification passed");
}
