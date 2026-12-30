// SPDX-License-Identifier: Apache-2.0
#include "comm/tp_fused.cuh"
#include "comm/q8_collective.cuh"
#include "epilogue/mhc_post.cuh"

namespace hdlab::comm {
cudaError_t Q8Columns::submit(unsigned first, unsigned end) {
    if (!ring.valid() || rank >= ring.tp_size || !packed || !done || !copy || copy == compute ||
        args.rows < Q8Transport::ce_rows || args.rows > ring.q8.capacity || args.rows > 65535 ||
        !epilogue::OutputColumns::supported(ring.width) || first != next || end <= first ||
        end > ring.width || (first|end)%128 || (!partial && !args.addend && !args.slots.values) ||
        (uintptr_t(partial)&15) || (uintptr_t(args.addend)&7) ||
        (args.gather && (args.owned_begin > args.owned_end || args.owned_end > args.rows)))
        return cudaErrorInvalidValue;
    if (args.slots.values && (partial || !args.slots.count || (uintptr_t(args.slots.values)&7) ||
        (args.slots.map && (!args.slots.ids || !args.slots.experts)))) return cudaErrorInvalidValue;
    for (unsigned p=0; p<ring.tp_size; ++p)
        if (!ring.local_abort[p] || !ring.q8.control[p] || !ring.q8.scratch[p]) return cudaErrorInvalidValue;
    if (slot_weights && (!args.slots.values || !args.slots.map || !args.addend || encoded))
        return cudaErrorInvalidValue;
    if (!first && addend_ready) {
        const auto wait = cudaStreamWaitEvent(compute,addend_ready,0);
        if (wait != cudaSuccess) return wait;
    }
    auto rc = rows::send_columns(ring,rank,partial,args,compute,copy,packed,1u<<22,first,end,slot_weights,encoded);
    if (rc != cudaSuccess) return rc;
    next = end;
    ++submitted;
    if (end != ring.width) return cudaSuccess;
    return cudaEventRecord(done,copy);
}

cudaError_t tp_fused_launch(TpFusedRing ring, unsigned rank, uint64_t epoch, const float* partial,
                            TpFusedArgs a, cudaStream_t stream, unsigned polls, cudaEvent_t ready, cudaEvent_t join, bool vector_ring, cudaEvent_t ce_done) {
    if (a.slot_weights && (!a.slots.values || !a.slots.map || a.rows >= Q8Transport::ce_rows))
        return cudaErrorInvalidValue;
    if (a.ce_prepacked && (!ce_done || a.wire != RowWire::Q8 || a.rows < Q8Transport::ce_rows ||
        !epilogue::OutputColumns::supported(ring.width))) return cudaErrorInvalidValue;
    if ((!partial && !a.addend && !a.slots.values) || (a.wire == RowWire::Q8 && ring.width % 32) ||
        !a.valid(ring, rank, epoch)) return cudaErrorInvalidValue;
    if (a.slots.values && (a.wire != RowWire::Q8 || !ring.q8.capacity || partial || !a.slots.count ||
        (reinterpret_cast<uintptr_t>(a.slots.values) & 7) ||
        (a.slots.map && (!a.slots.ids || !a.slots.experts)))) return cudaErrorInvalidValue;
    for (unsigned i = 0; i < ring.tp_size; ++i)
        if (!ring.local_abort[i]) return cudaErrorInvalidValue;
    a.moments = ring.moments[rank];
    a.completed = ring.completed[rank];
    if (a.wire == RowWire::Q8 && ring.q8.capacity)
        return rows::launch_q8(ring, rank, epoch, partial, a, stream, polls, ready, join, vector_ring, ce_done);
    if (a.gather || a.rows > ring.capacity) return cudaErrorInvalidValue;
    unsigned stripes = 1;
    if (a.activation && a.completed && a.moments && a.wire == comm::RowWire::Bf16 && !(ring.width % 8))
        stripes = std::min(TpFusedRing::stripes, std::min((ring.width + 127) / 128, std::max(4u, (32 + a.rows - 1) / a.rows)));
    const unsigned threads = stripes == 1 ? 256 : std::min(256u, 32 * ((ring.width + 255*stripes) / (256*stripes)));
    comm::rows::push_rows<<<dim3(stripes, a.rows), threads, 0, stream>>>(ring, rank, epoch, partial, a);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if (ready) {
        comm::rows::probe_ready<<<a.rows, 256, 0, stream>>>(ring, rank, epoch, polls, stripes);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        status = cudaEventRecord(ready, stream);
        if (status != cudaSuccess) return status;
    }
    if (join && (status = cudaStreamWaitEvent(stream, join, 0)) != cudaSuccess) return status;
    if (a.mode == TpFusedMode::ArHcPostOnly)
        comm::rows::fused_rows<epilogue::MhcPost<false>><<<a.rows, 256, 0, stream>>>(ring, rank, epoch, a, polls, stripes);
    else
        comm::rows::fused_rows<epilogue::MhcPost<true>><<<dim3(a.rows, stripes), 256, ring.width * sizeof(float), stream>>>(ring, rank, epoch, a, polls, stripes);
    return cudaGetLastError();
}
} // namespace hdlab::comm
