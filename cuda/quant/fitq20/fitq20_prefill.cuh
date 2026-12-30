// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "quant/fitq20/fitq20_moe.cuh"
#include "quant/fitq20/fitq20_prefill_job.hpp"
#include "epilogue/output_columns.hpp"

namespace hdlab::fitq20 {
HDLAB_HD constexpr Code reuse_cap(Code c) {
    return geometry(c).W<=geometry(Code::fq3).W ? Code::fq3 : Code::plain8;
}
struct PrefillPlan {
    unsigned tile{}, width{}, gate_words{}, down_words{};
};

// Check every descriptor once before launch. Wide rotations, compact tails,
// unrelated gate/up bases and wider packets retain their original backend.
inline PrefillPlan prefill_plan(std::span<const Fitq20ExpertSlot> table, unsigned h,
                                unsigned rows, unsigned k, unsigned sms, unsigned global_experts = 0, bool small = false) {
    if (table.empty() || !rows || (!small && rows <= 16) || !h || h%128 || !k || rows > 65535 || uint64_t(rows)*k > UINT32_MAX)
        return {};
    const auto& basis = table.front().gate;
    unsigned d = 0, words = 0, down = 0;
    for (const auto& e : table) {
        if (e.gate.rows%128 || e.up.rows != e.gate.rows || e.down.cols != e.gate.rows ||
            e.down.rows != h || e.gate.cols != h || e.up.cols != h ||
            e.gate.code != e.up.code || e.down.rot_in > 128 ||
            (e.active_width && (e.active_start >= e.gate.rows ||
                                e.active_width > e.gate.rows - e.active_start))) return {};
        for (auto* w : {&e.gate, &e.up, &e.down}) {
            if (!w->valid() || w->layout != 1 || w->a8_block_size != 128 ||
                w->rot_out > 128 || !geometry(w->code).W || (uintptr_t(w->data) & 15))
                return {};
            if (w != &e.down && (w->rot_in != basis.rot_in || w->sign_in != basis.sign_in))
                return {};
        }
        d = std::max(d, e.gate.rows);
        words = std::max(words, geometry(e.gate.code).W);
        down = std::max(down, geometry(e.down.code).W);
    }
    if ((words > 32 && rows < 1024) || uint64_t(rows)*k*std::max(h,d) > UINT32_MAX ||
        fitq20::prefill::job_capacity(rows*k,table.size(),32)>65535) return {};
    // Device counts, not a host mean, select 1..32 vs 33..64. The long
    // queue is needed whenever even one expert can receive more than 32 rows.
    (void)sms;
    (void)global_experts;
    const bool wide = words <= 28 && down <= 48 && rows > 32;
    return {wide ? 64u : 32u, d, words, down};
}

inline uint64_t prefill_bytes(unsigned m, unsigned h, unsigned d, unsigned k, unsigned experts) {
    const uint64_t slots = uint64_t(m)*k;
    if (!slots || m > 65535 || slots > UINT32_MAX || fitq20::prefill::job_capacity(slots,experts,32)>65535 || !h || !d || (h|d)%128 ||
        slots*std::max(h,d) > UINT32_MAX || (!experts && k != 1)) return 0;
    auto align = [](uint64_t b) { return (b + 255) & ~255ull; };
    const auto jobs = std::max(fitq20::prefill::job_capacity(slots, experts, 8),
                               experts + fitq20::prefill::job_capacity(slots, experts, 64));
    const auto queue = experts ? align(4*(2ull*experts + slots + 2*(unsigned(Code::fq3)+1)+1) +
                                        sizeof(fitq20::prefill::Job)*jobs) : 0;
    return rht_workspace_bytes(m,h) + rht_workspace_bytes(slots,d) +
           align(4*slots*(d/128)) + queue;
}

#ifdef __CUDACC__
// A null device table denotes one dense shared expert. Otherwise partial
// is an existing BF16 [m*k,h] arena, disjoint from scratch and output.
enum class RoutedPath { Grouped, Stream, Split, RowA8, TwoStage, SmemReuse };
DispatchStatus moe_prefill(MatrixView x, MatrixView y, const int* ids, const int* map,
    const float* weights, std::span<const Fitq20ExpertSlot> table, const Fitq20ExpertSlot* device,
    unsigned k, float limit, MatrixView partial, Workspace ws, unsigned sms, unsigned global_experts = 0,
    RoutedPath* path = nullptr, epilogue::OutputColumns columns = {}, Workspace extra = {},
    const RhtA8Rows* basis = nullptr);

// Independent input slices, homogeneous packet geometry. No shared RHT
// basis is assumed. The CTA z coordinate selects the group.
struct DenseGroup {
    MatrixView input, output;
    Fitq20Weight weight;
};
void* create_dense_plan();
void destroy_dense_plan(void* handle);
DispatchStatus plan2_dense(void*, std::span<const DenseGroup>, Workspace, bool reuse = false,
                           bool allow_int8 = false, bool* used_int8 = nullptr, Workspace extra = {}, const RhtA8Rows* basis = nullptr);
// Keep the activation basis at the start of ws across output windows.
// Only an INT8 producer can be reused as A8. A failure after publishing
// any window must never fall through to a second collective generation.
inline DispatchStatus plan2_dense_columns(void* handle, const DenseGroup& g, Workspace ws,
        Workspace extra, epilogue::OutputColumns columns, bool& integer) {
    using S = DispatchStatus;
    const unsigned n = g.weight.rows;
    if (!columns.publish || !columns.supported(n) || g.output.columns != n ||
        !g.output.data || g.output.dtype != Dtype::Bf16 || g.output.bytes < 2ull*n ||
        g.output.stride_bytes < 2ull*n || g.weight.rot_out > 128) return S::Unsupported;
    bool reuse = false;
    integer = true;
    for (unsigned i=0; i<columns.count(); ++i) {
        const unsigned first = columns.at(n,i), end = columns.at(n,i+1);
        DenseGroup part = g;
        if (!row_window(g.weight,first,end-first,part.weight)) return i ? S::Invalid : S::Unsupported;
        part.output.data = static_cast<uint8_t*>(g.output.data)+2*first;
        part.output.bytes -= 2*first;
        part.output.columns = end-first;
        bool used = false;
        const auto rc = plan2_dense(handle,{&part,1},ws,reuse,true,&used,extra);
        if (rc != S::Ok) return i ? S::Invalid : rc;
        reuse = used;
        integer &= used;
        if (!columns.submit(first,end)) return S::Invalid;
    }
    return S::Ok;
}
DispatchStatus plan2_shared(void*, MatrixView, MatrixView, const Fitq20ExpertSlot&, float, Workspace, MatrixView, MatrixView,
                            bool* used_int8 = nullptr, const RhtA8Rows* basis = nullptr);
DispatchStatus dense_prefill(std::span<const DenseGroup> groups, Workspace ws, unsigned sms);
#endif
} // namespace hdlab::fitq20
