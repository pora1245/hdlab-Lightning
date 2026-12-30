#include "models/deepseek_v41_flash/dsv41_dspark.hpp"
#include "models/deepseek_v41_flash/dsv41_engram.hpp"
#include "models/deepseek_v41_flash/dsv41_tp_fused.cuh"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>

using namespace hdlab;
using namespace hdlab::dsv41;

namespace {
void gates() {
    constexpr std::array ids{3, 0, 7, 2};
    for (int n = 1; n <= max_engram_ranks; ++n) {
        auto devices = std::span(ids).first(n);
        EngramGateState state(devices);
        assert(state.tp_size() == n);
        for (uint64_t gen = 0; gen < 16; ++gen) {
            for (bool second : {true, false}) {
                for (int r = n - 1; r >= 0; --r) {
                    assert(state.device(r) == ids[r]);
                    assert(state.release(second, r, gen));
                }
                for (int r = 0; r < n; ++r) assert(state.acquire(second, r, gen, 1));
            }
        }
        assert(!state.aborted());
        assert(!state.acquire(true, n-1, 16, 10));
        assert(state.aborted() && !state.release(true, n-1, 16));
        assert(!state.acquire(false, 0, 15));

        EngramGateState missing(devices);
        assert(missing.release(false, 0, 0));
        assert(!missing.acquire(n == 1, n-1, 0, 2));
        assert(missing.aborted());
        EngramGateState stale(devices);
        assert(stale.release(false, 0, 4));
        assert(!stale.acquire(false, 0, 3, 1) && stale.aborted());
        EngramGateState duplicate(devices);
        assert(duplicate.release(false, 0, 7));
        assert(!duplicate.release(false, 0, 7) && duplicate.aborted());
    }
    for (auto bad : {std::vector<int>{}, {0, 0}, {-1}, {0, 1, 2, 3, 4}}) {
        try {
            EngramGateState invalid(bad);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
    puts("Engram TP1..4, device mapping, generations, timeout and sticky abort passed");
}

struct RingStorage {
    TpFusedRing ring;
    uint32_t abort{};
    std::vector<float> inbox[4];
    std::vector<uint64_t> flags[4];
    RingStorage(unsigned tp, unsigned rows, unsigned width) : ring{tp, rows, width} {
        ring.abort = &abort;
        for (unsigned p = 0; p < tp; ++p) {
            inbox[p].resize(ring.floats_per_rank());
            flags[p].resize(ring.flags_per_rank());
            ring.inbox[p] = inbox[p].data();
            ring.ready[p] = flags[p].data();
        }
    }
};

struct Result {
    std::vector<float> h, x, scales;
    std::vector<int8_t> q;
    Result(size_t rows, size_t d)
        : h(4*rows*d, -9), x(rows*d, -9), scales(rows*((d+127)/128), -9), q(rows*d, -9) {}
    void compare(const Result& expected) const {
        for (auto pair : {std::pair{&h, &expected.h}, {&x, &expected.x}, {&scales, &expected.scales}})
            assert(!std::memcmp(pair.first->data(), pair.second->data(), pair.first->size()*sizeof(float)));
        assert(q == expected.q);
    }
};

// Separate passes over materialized intermediate arrays, independent of the ring.
Result unfused(const std::vector<std::vector<float>>& partial, unsigned width, const TpFusedArgs& a) {
    const unsigned m = a.rows;
    Result ref(m, width);
    std::vector<float> ar(m*width), pre(m*width);
    for (const auto& shard : partial)
        std::transform(shard.begin(), shard.end(), ar.begin(), ar.begin(), std::plus<float>());
    for (unsigned i = 0; i < ref.h.size(); ++i) {
        unsigned stream = i / width, r = stream / 4, d = i % width;
        const float* c = a.comb + stream*4;
        const float* h = a.h_in + r*4*width + d;
        float dot = std::fma(c[0], h[0], 0.f);
        dot = std::fma(c[1], h[width], dot);
        dot = std::fma(c[2], h[2*width], dot);
        dot = std::fma(c[3], h[3*width], dot);
        ref.h[i] = std::fma(a.post[stream], ar[r*width+d], dot);
    }
    if (a.mode == TpFusedMode::ArHcPostOnly) return ref;
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned i = 0; i < pre.size(); ++i) {
            unsigned stream = (i/width)*4+s;
            pre[i] = std::fma(a.next_pre[stream], ref.h[stream*width+i%width], pre[i]);
        }
    for (unsigned r = 0; r < m; ++r) {
        float sum[256]{};
        for (unsigned t = 0; t < 256; ++t)
            for (unsigned d = t; d < width; d += 256) {
                float v = pre[r*width+d];
                sum[t] = std::fma(v, v, sum[t]);
            }
        for (unsigned n = 256; n > 1; n /= 2)
            std::transform(sum, sum+n/2, sum+n/2, sum, std::plus<float>());
        float rms = 1.f / std::sqrt(sum[0] / float(width) + 1.e-20f);
        for (unsigned d = 0; d < width; ++d)
            ref.x[r*width+d] = pre[r*width+d] * rms * a.next_norm[d];
        if (!a.xq) continue;
        for (unsigned b = 0; b*128 < width; ++b) {
            unsigned lo = r*width+b*128, hi = std::min(lo+128, (r+1)*width);
            float peak = std::abs(*std::max_element(ref.x.begin()+lo, ref.x.begin()+hi,
                [](float x, float y) { return std::abs(x) < std::abs(y); }));
            ref.scales[r*((width+127)/128)+b] = peak == 0 ? 1.f : peak/127.f;
            for (unsigned i = lo; i < hi; ++i)
                ref.q[i] = peak == 0 ? 0 : std::lrintf(ref.x[i]/peak*127.f);
        }
    }
    return ref;
}

void parity(unsigned tp, unsigned m, unsigned width) {
    RingStorage storage(tp, m, width);
    auto ring = storage.ring;
    std::vector<std::vector<float>> partial(tp, std::vector<float>(m*width));
    std::vector<float> h(4*m*width), comb(16*m), post(4*m), pre(4*m), norm(width);
    uint32_t seed = 1234;
    auto value = [&] {
        seed = seed*1664525u + 1013904223u;
        return float(int(seed >> 16)-32768) / 17001.f;
    };
    for (auto v : {&h, &comb, &post, &pre, &norm}) std::generate(v->begin(), v->end(), value);
    std::fill_n(norm.begin(), 128, 0.f); // Zero block with unit scale.
    for (unsigned epoch = 0; epoch < 16; ++epoch) {
        for (unsigned p = tp; p-- > 0;) {
            std::generate(partial[p].begin(), partial[p].end(), value);
            if (tp >= 3) partial[p][129] = p == 0 ? 1e10f : p == 1 ? -1e10f : .75f;
            assert(tp_fused_host_push(ring, p, epoch, partial[p], m));
        }
        auto mode = epoch % 2 ? TpFusedMode::ArHcPostPreNormA8 : TpFusedMode::ArHcPostOnly;
        bool quant = epoch % 4 == 3;
        Result out(m, width);
        TpFusedArgs a{mode, m, h.data(), comb.data(), post.data(), out.h.data()};
        if (mode == TpFusedMode::ArHcPostPreNormA8) {
            a.next_pre = pre.data();
            a.next_norm = norm.data();
            a.x = out.x.data();
            if (quant) {
                a.xq = out.q.data();
                a.scales = out.scales.data();
                auto bf16 = a;
                bf16.residual = h.data();
                bf16.activation = out.x.data();
                bf16.norm = norm.data();
                bf16.inv_rms = out.x.data();
                assert(bf16.valid(ring, 0, epoch));
                bf16.scales = nullptr;
                assert(!bf16.valid(ring, 0, epoch));
            }
        }
        uint64_t base = epoch / 4 * 4;
        a.d_epoch_base = &base;
        a.epoch_offset = epoch % 4;
        auto ref = unfused(partial, width, a);
        for (unsigned p = 0; p < tp; ++p) {
            for (unsigned src = 0; src < tp; ++src) {
                size_t i = ((epoch % 4)*tp+src)*m;
                assert(storage.flags[p][i] == epoch+1);
                assert(storage.inbox[p][i*width] == partial[src][0]);
            }
            std::fill(out.h.begin(), out.h.end(), -9);
            std::fill(out.x.begin(), out.x.end(), -9);
            std::fill(out.q.begin(), out.q.end(), -9);
            std::fill(out.scales.begin(), out.scales.end(), -9);
            assert(tp_fused_host_ref(ring, p, 0, a));
            out.compare(ref);
        }
    }
    assert(!storage.abort);
}

void fences() {
    float h[4]{}, comb[16]{}, post[4]{}, out[4]{42}, partial[]{1};
    TpFusedArgs a{TpFusedMode::ArHcPostOnly, 1, h, comb, post, out};
    for (int failure = 0; failure < 4; ++failure) {
        RingStorage storage(2, 1, 1);
        auto ring = storage.ring;
        assert(tp_fused_host_push(ring, 0, 0, partial, 1));
        if (failure == 1) {
            float nan[]{NAN};
            assert(!tp_fused_host_push(ring, 1, 0, nan, 1));
        } else if (failure >= 2) {
            assert(tp_fused_host_push(ring, 1, 0, partial, 1));
            if (failure == 2) comb[7] = NAN;
        }
        assert(!tp_fused_host_ref(ring, 0, failure == 3 ? 4 : 0, a, 3));
        assert(storage.abort && out[0] == 42);
        comb[7] = 0;
        assert(!tp_fused_host_push(ring, 1, 1, partial, 1));
        assert(!tp_fused_host_ref(ring, 1, 0, a));
    }
}

void draft(unsigned ranks, unsigned k) {
    constexpr unsigned n = max_draft_slots;
    const unsigned stride = k + 3; // Poison padding, including after the bonus.
    assert(draft_bytes(n, ranks, k) == n*k*sizeof(DraftProposal) +
           n*ranks*16*sizeof(DraftTopK) + sizeof(DraftControls));
    std::vector<DraftTopK> gathered(n*ranks*16, prob_draft::empty);
    std::vector<int64_t> chain(n*k);
    std::vector<SampleOutput> out(n*stride);
    std::vector<SampleStatus> status(n*stride, SampleStatus::Invalid);
    SamplingParams p{};
    p.temperature = .8f;
    p.rng_seed = 987;
    p.top_k = 1;
    assert(prob_draft::valid(p, k));
    for (unsigned i = 0; i < k; ++i)
        for (unsigned slot = 0; slot < n; ++slot) {
            unsigned best = (slot+i) % ranks;
            for (unsigned r = 0; r < ranks; ++r)
                gathered[(r*n+slot)*16] = {r == best ? 1.f : 0.f, slot*256+i*4+r};
            auto q = prob_draft::merge(gathered.data(), ranks, n, slot, p, i);
            assert(q.count == 1 && q.chosen_prob == 1 && unsigned(q.chosen_id) == slot*256+i*4+best);
            chain[i*n+slot] = out[slot*stride+i].chosen.token = q.chosen_id;
            status[slot*stride+i] = SampleStatus::Ok;
        }
    for (unsigned slot = 0; slot < n; ++slot) {
        unsigned last = slot*stride + k;
        status[last] = SampleStatus::Ok;
        out[last].chosen.token = 77777;
        DraftCommit c{};
        auto verify = [&] {
            prob_draft::verify_into(c, out.data(), status.data(), chain.data(), n, slot, k, nullptr, stride);
        };
        verify();
        assert(c.status == SampleStatus::Ok && c.accepted == k && c.count == k+1 && c.tokens[k] == 77777);
        for (unsigned i = 0; i < k; ++i) assert(c.tokens[i] == chain[i*n+slot]);
        if (k) {
            out[last-1].chosen.token = 88888;
            status[last] = SampleStatus::Invalid;
            verify();
            assert(c.status == SampleStatus::Ok && c.accepted == k-1 && c.tokens[k-1] == 88888);
            status[last-1] = SampleStatus::Numerical;
            verify();
            assert(!c.count && c.status == SampleStatus::Numerical);
        }
        prob_draft::verify_into(c, out.data(), status.data(), chain.data(), n, slot, k, nullptr, k);
        assert(c.status == SampleStatus::Invalid);
    }
    assert(draft_index(200, 128+k, k) == -1);
    if (k) assert(draft_index(200, 127+k, k) == int(191+k));
}
} // namespace

int main() {
    using Q8 = hdlab::comm::Q8Transport;
    for (unsigned peers=2; peers<=Q8::max_peers; ++peers) {
        for (unsigned width : {128u, 3584u, 5120u, 8192u}) {
            for (unsigned rows : {1u, 31u, 63u, 64u, 65u, 2048u, 3072u, 3103u, 4063u, 4096u}) {
                auto ring = TpFusedRing::plan(peers, rows, width);
                auto& q = ring.q8;
                assert(q.capacity == rows);
                assert(q.tiles(width) * q.tile >= width);
                auto slot = size_t(rows) * (width + width/64 * sizeof(float));
                assert(q.bytes(size_t(rows) * width) == slot);
                const auto prefix = 2 * q.ring_words(width, peers);
                const auto slots = (q.words(width, peers) - prefix) * sizeof(uint32_t);
                assert(slots == (rows < Q8::ce_rows ? 0 : peers * slot));
                assert(q.stage_blocks(peers) * peers * Q8::block >= Q8::tile);
                assert(q.tile_words(peers) >= (peers == 2 ? 1 : 2*(peers-1)) * q.stage_blocks(peers)*32);
            }
        }
    }
    using hdlab::comm::RowWire;
    using hdlab::comm::row_payload_bytes;
    static_assert(row_payload_bytes(RowWire::Q8, 128) == 144);
    static_assert(row_payload_bytes(RowWire::Bf16, 128) == 256);
    static_assert(row_payload_bytes(RowWire::Float, 128) == 512);
    gates();
    for (unsigned tp : {2, 3, 4})
        for (unsigned m : {1, 4, 16}) {
            parity(tp, m, 5120);
            parity(tp, m, 259);
        }
    parity(4, 64, 259);
    fences();
    puts("TP2/3/4 M=1/4/16 D=5120/259 epochs 0..15 bitwise parity and abort fencing passed");
    static_assert(!draft_bytes(129) && !draft_bytes(1, 5) && !draft_bytes(1, 1, 64));
    ProposalBinding binding{};
    binding.slot = 42;
    binding.count = max_draft_k;
    std::iota(std::begin(binding.tokens), std::end(binding.tokens), 1);
    std::array<int, max_chain_rows> input{};
    std::iota(input.begin(), input.end(), 0);
    Sampling draw{};
    draw.temperature = 1;
    assert(binding.matches(42, 0, input, draw));
    ++binding.count;
    assert(!binding.matches(42, 0, input, draw));
    assert(!prob_draft::valid({}, max_chain_rows));
    for (unsigned tp : {1, 2, 3, 4}) {
        int offset = 0;
        for (unsigned p = 0; p < tp; ++p) {
            auto v = draft_shard(PartitionPlan::uniform(tp), p, tp);
            assert(v.offset == offset && !(v.rows % 128));
            offset += v.rows;
        }
        assert(offset == int(sample_vocab));
        for (unsigned k : {0, 7, 15, 31, 63}) draft(tp, k);
    }
    puts("Draft TP1..4 128 slots K=0/7/15/31/63 and padded verification passed");
}
