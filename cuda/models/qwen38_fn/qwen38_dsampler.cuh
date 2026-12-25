#pragma once
#include "qwen38_sm80.cuh"
#include "core/sampling_ops.hpp"

namespace hdlab::qwen38::ds {
// The optional worker mapping is a sealed memfd trailer outside the bundle
// address space. The native consumer always owns a separate fallback ring.
constexpr uint64_t magic = 0x48444c4453500001ULL;
constexpr unsigned capacity = 16, partitions = 32, max_k = 64;
struct alignas(128) Entry {
    uint64_t ticket, epoch, seq, generation, pos, offset;
    unsigned accepted, count, finish, error;
    uint32_t ids[verify_rows];
    float logp[verify_rows];
};
struct alignas(4096) Ring {
    uint64_t version, generation, consumed;
    Entry entries[capacity];
};
static_assert(sizeof(Ring) == 4096 && offsetof(Ring,entries) == 128 &&
              sizeof(Entry) == 128 && offsetof(Entry,ids) == 64);

struct Best { float score; unsigned id; };
struct DeviceAcceptOut {
    uint32_t first, count, path_bits, writes, bonus_root, finish_reason, valid, seq_count;
};
struct Scratch {
    DeviceAcceptOut accept;
    unsigned bad_ple;
    Best lists[verify_rows][partitions][max_k];
    SampleInput inputs[verify_rows];
    SampleBuffers buffers[verify_rows];
    SampleOutput draws[verify_rows];
    SampleStatus status[verify_rows];
};
struct Job {
    const float* logits[verify_rows];
    unsigned input[verify_rows];
    TokenMask mask;
    SamplingParams params;
    unsigned rows, remaining;
    const DraftProposal* proposals{};
    unsigned proposal_count{};
    bool relax, stop_eos, uva;
    SampleInput* dense_input;
    SampleBuffers* dense_buffers;
    Candidate* candidates;
    uint64_t epoch, seq, generation, pos, ticket;
    Scratch* scratch;
    const uint32_t* stage_bad{};
    const uint32_t* ingest_error{};
    Entry *result, *worker;
    uint64_t worker_ticket;
};
// Only a selected row can consume RNG or propagate a sampling failure.
// A terminal match enters recurrent state even when no bonus is drawn.
HDLAB_HD void prefix(const Job& j,Entry* out) {
    unsigned accepted = 0, count = 0, finish = 0, error = 0;
    uint64_t offset = j.params.rng_offset;
    for (unsigned r = 0; r < j.rows; ++r) {
        if (j.scratch->status[r] != SampleStatus::Ok) { error = 1; break; }
        const auto d = j.scratch->draws[r];
        out->ids[r] = d.chosen.token;
        out->logp[r] = d.chosen.logprob;
        offset = d.next_rng_offset;
        ++count;
        if (j.stop_eos && d.chosen.token == eos_id) finish = 1;
        else if (count == j.remaining) finish = 3;
        if (count == j.rows || j.input[count] != d.chosen.token) break;
        ++accepted;
        if (finish) break;
    }
    out->epoch = j.epoch;
    out->generation = j.generation;
    out->seq = j.seq;
    out->pos = j.pos+accepted+1;
    out->offset = offset;
    out->count = count;
    out->accepted = accepted;
    out->finish = finish;
    out->error = error || (j.uva && j.scratch->bad_ple);
    if (j.ingest_error && *j.ingest_error) out->error = 1;
    if (j.stage_bad && (*j.stage_bad & ((2u<<accepted)-1))) out->error = 1;
    if (out == j.result) {
        const unsigned writes = out->error ? 0 : accepted+1;
        // Single linear chain, four bits per row. A matched terminal
        // token commits without producing a pending root.
        j.scratch->accept = {0,count,0x76543210u,writes,
            count > accepted ? j.scratch->draws[accepted].chosen.token : 0,finish,!out->error,j.rows};
    }
}
#if defined(__CUDACC__) || defined(HDLAB_HAS_CUDA)
#if !defined(HDLAB_QWEN38_LINK_BATCH) && !defined(HDLAB_QWEN38_DEFINE_BATCH)
__attribute__((weak))
#endif
cudaError_t launch(const Job&,cudaStream_t);
#endif
} // namespace hdlab::qwen38::ds
