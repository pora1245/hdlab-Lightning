#include "verify_rollback.hpp"

#include <cstring>

namespace hdlab {

bool validate_verify(const VerifyBatch& b) {
    const auto nodes = b.nodes;
    const uint64_t stride = ceil_div(nodes.size(), 32);
    if ((b.kind != VerifyKind::Chain && b.kind != VerifyKind::Tree) ||
        nodes.empty() || nodes.size() > no_row - b.row_start ||
        b.words.size() != stride * nodes.size()) return false;

    for (uint32_t i = 0; i < nodes.size(); ++i) {
        const auto& node = nodes[i];
        if (node.position < b.committed_pos || node.position == UINT64_MAX ||
            node.position - b.committed_pos > b.max_depth) return false;
        uint32_t parent = 0;
        if (!i) {
            if (node.parent_row != no_row || node.position != b.committed_pos) return false;
        } else {
            if (node.parent_row < b.row_start || node.parent_row >= b.row_start + i)
                return false;
            parent = node.parent_row - b.row_start;
            if (node.position != nodes[parent].position + 1 ||
                (b.kind == VerifyKind::Chain && parent != i - 1)) return false;
            for (uint32_t j = parent + 1; j < i; ++j)
                if (nodes[j].parent_row == node.parent_row && nodes[j].token == node.token)
                    return false;
        }
        for (uint64_t w = 0; w < stride; ++w) {
            uint32_t expected = i ? b.words[parent * stride + w] : 0;
            if (w == i / 32) expected |= 1u << (i % 32);
            if (b.words[i * stride + w] != expected) return false;
        }
    }
    return true;
}

bool verify_path(const VerifyBatch& b, std::span<const TargetDraw> draws, uint32_t remaining,
                 uint64_t rng_offset, std::span<uint32_t> path, VerifyResult& out) {
    if (!validate_verify(b) || draws.size() != b.nodes.size() ||
        path.size() < b.nodes.size() - 1) return false;
    VerifyResult result{0, no_row, b.committed_pos + 1, rng_offset};
    uint32_t row = 0;
    while (remaining && !b.nodes[row].stop_after) {
        const auto& draw = draws[row];
        if (draw.token == no_row || (draw.stochastic &&
            !checked_add(result.next_rng_offset, 1, result.next_rng_offset))) return false;
        --remaining;
        uint32_t child = row + 1;
        while (child < b.nodes.size() &&
               (b.nodes[child].parent_row != b.row_start + row ||
                b.nodes[child].token != draw.token)) ++child;
        if (child == b.nodes.size()) {
            result.pending = draw.token;
            break;
        }
        row = child;
        path[result.accepted_count++] = b.row_start + row;
        result.cut = b.nodes[row].position + 1;
        if (draw.stop) break;
    }
    out = result;
    return true;
}

namespace {
bool separate(std::span<const std::byte> a, std::span<const std::byte> b) {
    if (a.size() != b.size()) return false;
    const auto x = reinterpret_cast<uintptr_t>(a.data());
    const auto y = reinterpret_cast<uintptr_t>(b.data());
    return (x > y ? x - y : y - x) >= a.size();
}
} // namespace

bool VerifyShadow::save(const StateCursor& cursor, std::span<const std::byte> state) {
    if (frozen_ || !separate(storage_, state) ||
        cursor.rollback_token_cursor != cursor.state_restore_cursor) return false;
    if (!state.empty()) std::memcpy(storage_.data(), state.data(), state.size());
    base_ = cursor;
    frozen_ = true;
    return true;
}
bool VerifyShadow::restore(const LeaseIdentity& live, std::span<std::byte> state,
                           StateCursor& cursor) const {
    if (!frozen_ || !same_owner(live, base_.owner) || !separate(storage_, state)) return false;
    if (!state.empty()) std::memcpy(state.data(), storage_.data(), state.size());
    cursor = base_;
    return true;
}
bool VerifyShadow::commit(const StateCursor& replay, uint32_t accepted_count,
                          StateCursor& published) {
    uint64_t cut = 0;
    if (!frozen_ || !same_owner(replay.owner, base_.owner) ||
        !same_owner(published.owner, base_.owner) ||
        published.rollback_token_cursor != base_.rollback_token_cursor ||
        published.state_restore_cursor != base_.state_restore_cursor ||
        !checked_add(base_.rollback_token_cursor, uint64_t{1} + accepted_count, cut) ||
        replay.rollback_token_cursor != cut || replay.state_restore_cursor != cut) return false;
    published = replay;
    frozen_ = false;
    return true;
}
bool VerifyShadow::rollback(const LeaseIdentity& live, std::span<std::byte> state,
                            StateCursor& published) {
    if (!restore(live, state, published)) return false;
    frozen_ = false;
    return true;
}

} // namespace hdlab
