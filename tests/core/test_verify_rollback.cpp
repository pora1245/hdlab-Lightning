#include "core/verify_rollback.hpp"
#include "check.hpp"
#include <algorithm>

using namespace hdlab;

static void verify() {
    VerifyNode nodes[]{{no_row, 5, 61}, {9, 7, 62}, {9, 8, 62}, {11, 6, 63}};
    uint32_t masks[]{1, 3, 5, 13};
    VerifyBatch batch{VerifyKind::Tree, 9, 2, 61, nodes, masks};
    CHECK(validate_verify(batch));
    CHECK(visible(masks + 3, 0) && !visible(masks + 3, 1));
    masks[3] |= 2;
    CHECK(!validate_verify(batch));
    masks[3] = 13;
    masks[1] |= 1u << 31;
    CHECK(!validate_verify(batch));
    masks[1] = 3;
    nodes[1].token = 8;
    CHECK(!validate_verify(batch));
    nodes[1].token = 7;
    nodes[2].parent_row = 11;
    CHECK(!validate_verify(batch));
    nodes[2].parent_row = 9;
    nodes[3].position = 64;
    CHECK(!validate_verify(batch));
    nodes[3].position = 63;
    batch.kind = VerifyKind::Chain;
    CHECK(!validate_verify(batch));
    batch.kind = VerifyKind::Tree;
    TargetDraw draws[]{{8, true}, {10, true}, {6, false}, {22, true}};
    uint32_t path[3]{};
    VerifyResult result{};
    CHECK(verify_path(batch, draws, 4, 50, path, result));
    CHECK(result.accepted_count == 2 && result.cut == 64 && result.pending == 22);
    CHECK(path[0] == 11 && path[1] == 12 && result.next_rng_offset == 52);
    nodes[2].stop_after = true;
    CHECK(verify_path(batch, draws, 4, 50, path, result));
    CHECK(result.accepted_count == 1 && result.pending == no_row && result.next_rng_offset == 51);
    nodes[2].stop_after = false;
    CHECK(verify_path(batch, draws, 2, 50, path, result));
    CHECK(result.pending == no_row && result.cut == 64 && result.next_rng_offset == 51);
    draws[0].token = 42;
    CHECK(verify_path(batch, draws, 3, 50, path, result));
    CHECK(!result.accepted_count && result.pending == 42 && result.cut == 62);
    CHECK(!verify_path(batch, draws, 3, UINT64_MAX, path, result));

    VerifyNode chain[33]{};
    uint32_t words[66]{};
    for (uint32_t i = 0; i < 33; ++i) {
        chain[i] = {i ? i - 1 : no_row, i, i};
        words[2 * i] = i < 31 ? (1u << (i + 1)) - 1 : UINT32_MAX;
    }
    words[65] = 1;
    VerifyBatch long_chain{VerifyKind::Chain, 0, 32, 0, chain, words};
    CHECK(validate_verify(long_chain));
    long_chain.max_depth = 31;
    CHECK(!validate_verify(long_chain));
}

int main() {
    verify();
    LeaseIdentity owner{1, 2, 3, 4, 5, 6, 7};
    WriteGuard guard{owner, 1, false};
    CHECK(write_access(32, 32, nullptr, nullptr, false) == WriteAccess::ReadOnly);
    CHECK(write_access(0, 32, &guard, &owner, true) == WriteAccess::Persistent);
    guard.verifying = true;
    CHECK(write_access(0, 32, &guard, &owner, true) == WriteAccess::Private);
    guard.write_mask = 0;
    CHECK(write_access(0, 32, &guard, &owner, true) == WriteAccess::ReadOnly);
    CHECK(write_access(0, 32, &guard, &owner, false) == WriteAccess::Invalid);
    for (auto field : {&LeaseIdentity::slot_generation, &LeaseIdentity::state_generation,
                       &LeaseIdentity::seq_id, &LeaseIdentity::namespace_epoch,
                       &LeaseIdentity::cache_salt}) {
        auto stale = owner;
        ++(stale.*field);
        CHECK(write_access(0, 32, &guard, &stale, true) == WriteAccess::Invalid);
    }
    std::byte shadow[128]{}, state[128]{};
    for (size_t i = 0; i < 128; ++i) state[i] = std::byte(i);
    VerifyShadow journal(shadow);
    StateCursor committed{owner, 61, 61}, replay{};
    CHECK(!journal.save({owner, 61, 62}, state));
    CHECK(!journal.save(committed, shadow));
    CHECK(journal.save(committed, state) && !journal.save(committed, state));
    std::fill_n(state, 128, std::byte{0});
    auto stale = owner;
    ++stale.slot_generation;
    CHECK(!journal.rollback(stale, state, replay));
    CHECK(journal.restore(owner, state, replay) && journal.frozen());
    for (size_t i = 0; i < 128; ++i) CHECK(state[i] == std::byte(i));
    replay.rollback_token_cursor = 64;
    CHECK(!journal.commit(replay, 2, committed));
    replay.state_restore_cursor = 64;
    ++committed.owner.namespace_epoch;
    CHECK(!journal.commit(replay, 2, committed) && journal.frozen());
    --committed.owner.namespace_epoch;
    CHECK(journal.commit(replay, 2, committed) && !journal.frozen());
    CHECK(committed.rollback_token_cursor == 64 && committed.state_restore_cursor == 64);
    CHECK(journal.save(committed, state));
    state[127] = std::byte{0};
    CHECK(journal.rollback(owner, state, committed) && state[127] == std::byte{127});
    CHECK(!journal.rollback(owner, state, committed));
    std::puts("verify_rollback passed");
}
