#include "core/staging_ring.hpp"
#include "check.hpp"
#include <cstring>

using namespace hdlab;
constexpr size_t capacity = 256 + 32 * (264 + 72 + 4 + 2 * 4 + 24);
static_assert(capacity == 12160);

static bool mock_upload(void* d_in, const void* h_in, uint64_t bytes, void*) {
    std::memcpy(d_in, h_in, bytes);
    return true;
}
static void delta_checks() {
    PageRef resident[]{{0, 1}, {1, 2}};
    PageLease leases[]{{1, true, false}, {2, true, false}, {3, true, true}, {4, true, true}};
    LeaseIdentity owner{0, 1, 3, 4, 5, 6, 7};
    ResidentMap map{owner, 66, resident};
    PageCopy copy[]{{0, 1, 2, {1, 2}, {2, 3}}, {0, 1, 2, {1, 2}, {3, 4}}};
    PageDelta d{0, 1, 0, 66, owner, {}, {copy, 1}};
    CHECK(validate_delta(d, map, leases));
    leases[1].immutable = true;
    d.copies = {};
    CHECK(!validate_delta(d, map, leases));
    d.copies = {copy, 1};
    CHECK(validate_delta(d, map, leases));
    d.copies = copy;
    CHECK(!validate_delta(d, map, leases));
    d.copies = {copy, 1};
    copy[0].valid_tokens = 3;
    CHECK(!validate_delta(d, map, leases));
    copy[0].valid_tokens = 2;
    copy[0].src.generation = 8;
    CHECK(!validate_delta(d, map, leases));
    copy[0].src.generation = 2;
    ++d.owner.cache_salt;
    CHECK(!validate_delta(d, map, leases));
    d.owner = owner;
    PageRef branch[]{copy[0].dst};
    d.private_pages = 1;
    d.additions = branch;
    CHECK(!validate_delta(d, map, leases));
    branch[0] = {3, 4};
    CHECK(validate_delta(d, map, leases));
    leases[3].live = false;
    CHECK(!validate_delta(d, map, leases));
}

int main() {
    delta_checks();
    alignas(16) std::byte storage[4][capacity]{};
    const std::array<StageBuffer, 2> buffers{{
        {storage[0], storage[1], capacity}, {storage[2], storage[3], capacity}
    }};
    StagingRing ring;
    constexpr StageLimits limits{32, 64, 2, 100};
    CHECK(!ring.bind({buffers[0], buffers[0]}, limits));
    CHECK(ring.bind(buffers, limits));
    CHECK(!ring.bind(buffers, limits));
    SlotRecord slots[32]{};
    RowRecord rows[32]{};
    int32_t tokens[32]{}, tails[64]{};
    PageRef additions[32]{};
    ResidentMap maps[32]{};
    PageRef resident[32][512]{};
    PageLease leases[32 * 512 + 32]{};
    for (unsigned i = 0; i < 32; ++i) {
        slots[i].owner = {i, i, 9, 10, 11, 12, 13};
        for (unsigned j = 0; j < 512; ++j) {
            const unsigned id = 32 + i * 512 + j;
            resident[i][j] = {id, 7};
            leases[id] = {7, true, false};
        }
        additions[i] = {i, 3};
        leases[i] = {3, true, true};
    }
    StageTicket control{};
    CHECK(ring.stage({1, StageKind::Bind, 0, slots}, {}, {}, control));
    CHECK(ring.retire(control));
    StageInput in{2, StageKind::Decode, 32, slots, rows, tokens, tails, additions};
    StageTicket first{}, second{};
    for (uint64_t pos : {64, 32768}) {
        for (uint32_t i = 0; i < 32; ++i) {
            auto& s = slots[i];
            s.committed_pos = pos;
            s.valid_tail_tokens = 64;
            s.row_start = s.page_start = i;
            s.tail_start = 2 * i;
            s.tail_count = 2;
            s.row_count = s.page_count = 1;
            tokens[i] = i;
            rows[i] = {pos, 10, 12, i, 1, 1, i};
            maps[i] = {s.owner, pos, {resident[i], size_t(pos / 64)}};
        }
        auto& ticket = pos == 64 ? first : second;
        CHECK(ring.stage(in, maps, leases, ticket));
        CHECK(ticket.used <= capacity);
        tokens[0] = 90;
        CHECK(ring.upload(ticket, mock_upload, nullptr));
        CHECK(!ring.upload(ticket, mock_upload, nullptr));
        auto& device = storage[2 * ticket.bank + 1];
        StageHeader h{};
        std::memcpy(&h, device, sizeof(h));
        CHECK(h.active_rows == 32 && h.used == ticket.used && h.pages.count == 32);
        int32_t id = -1;
        std::memcpy(&id, device + h.tokens.offset, sizeof(id));
        CHECK(id == 0);
        ++in.step_epoch;
    }
    CHECK(first.used == second.used && first.bank != second.bank);
    CHECK(!ring.stage(in, maps, leases, control));
    CHECK(ring.retire(first) && ring.retire(second));
    CHECK(!ring.retire(first));
    std::memset(storage[0], 0x55, capacity);
    ++rows[31].slot_generation;
    CHECK(!ring.stage(in, maps, leases, control));
    --rows[31].slot_generation;
    additions[31] = additions[0];
    CHECK(!ring.stage(in, maps, leases, control));
    additions[31] = {31, 3};
    in.bucket_rows = 65;
    CHECK(!ring.stage(in, maps, leases, control));
    in.bucket_rows = 33;
    for (auto b : storage[0]) CHECK(b == std::byte{0x55});
    CHECK(ring.stage(in, maps, leases, control));
    CHECK(!ring.retire(first));
    StageHeader h{};
    std::memcpy(&h, storage[0], sizeof(h));
    for (size_t j = 0; j < sizeof(RowRecord); ++j)
        CHECK(storage[0][h.rows.offset + 32 * sizeof(RowRecord) + j] == std::byte{0});
    auto small = buffers;
    small[0].capacity = control.used - 1;
    StagingRing bounded;
    CHECK(bounded.bind(small, limits));
    CHECK(!bounded.stage(in, maps, leases, control));
    std::printf("staging_ring passed: %llu B at both cuts (ABI %zu B)\n",
                static_cast<unsigned long long>(first.used), capacity);
}
