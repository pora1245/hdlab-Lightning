#include "comm/collective_sm80.cuh"

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

using namespace hdlab;
using namespace hdlab::comm;

namespace {

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #test); \
    std::abort(); \
} } while (false)

constexpr uint64_t epoch = 1234;
constexpr auto lossless = Tp2Mode::LosslessReduceScatterAllGather;
constexpr auto direct = Tp2Mode::Bf16DirectP2P;
constexpr auto compressed = Tp2Mode::CompressedInt8;
constexpr auto tp2 = Topology::Tp2Selector;
constexpr auto tp4 = Topology::Tp4BlockInt8;

struct MockPeers final : PeerAccess {
    int calls{}, fail_at{-1}, undo{};
    bool cleanup{true};
    bool live[4][4]{};
    Mapping enable(int source, int peer) override {
        CHECK(source != peer);
        if (calls++ == fail_at) return Mapping::Failed;
        if (live[source][peer]) return Mapping::Existing;
        live[source][peer] = true;
        return Mapping::Added;
    }
    bool disable(int source, int peer) override {
        CHECK(live[source][peer]);
        live[source][peer] = false;
        ++undo;
        return cleanup;
    }
};

ProbeTable inventory(uint32_t ranks) {
    ProbeTable t{};
    t.count = ranks;
    t.uva_mask = (1u << ranks) - 1;
    const uint32_t ids[]{3, 0, 2, 1};
    for (uint32_t i = 0; i < ranks; ++i) {
        const auto others = t.uva_mask ^ (1u << i);
        t.devices[i] = {HDLAB_ABI_VERSION, sizeof(DeviceC), i, 108 - 2 * i,
                        4, 16, others, others, ids[i], 80ull << 30, 73ull << 30};
    }
    return t;
}

void test_adaptive_probe() {
    CHECK(!min_sm_count({}) && !all_p2p_connected({}) && !needs_host_mailbox({}));
    constexpr unsigned sms[]{128, 126, 110, 108};
    for (unsigned n : {1, 2, 3, 4}) {
        auto t = inventory(n);
        for (unsigned r = 0; r < n; ++r) {
            t.devices[r].sm_count = sms[r];
            t.l2_bytes[r] = (40 + r) << 20;
        }
        CHECK(min_sm_count(t) == sms[n - 1]);
        std::swap(t.devices[0].sm_count, t.devices[n - 1].sm_count);
        CHECK(min_sm_count(t) == sms[n - 1]);
        CHECK(all_p2p_connected(t) && !needs_host_mailbox(t));
        CHECK(validate_topology_with_fallback(t, true) == ProbeStatus::Ok);
        if (n == 1) continue;
        t.devices[1].peer_mask &= ~1u;
        CHECK(!all_p2p_connected(t) && needs_host_mailbox(t));
        CHECK(validate_topology_with_fallback(t, false) == ProbeStatus::Asymmetric);
        CHECK(validate_topology_with_fallback(t, true) == ProbeStatus::Ok);
        t.devices[0].peer_mask &= ~2u;
        t.host_mailbox_fallback = true;
        CHECK(validate_topology(t) == ProbeStatus::Unsupported);
        MockPeers mock;
        CHECK(enable_peers(t, mock) == ProbeStatus::Ok && !mock.calls);
        t.devices[n - 1].sm_count = 0;
        CHECK(validate_topology_with_fallback(t, true) == ProbeStatus::Invalid);
        CHECK(!min_sm_count(t));
    }
}

void test_probe() {
    MockPeers peers;
    auto t = inventory(4);
    CHECK(enable_peers(t, peers) == ProbeStatus::Ok);
    CHECK(peers.calls == 12);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(t.mapped[i] == (15u ^ (1u << i)));
        for (uint32_t j = 0; j < 4; ++j) CHECK(peers.live[i][j] == (i != j));
    }
    DeviceC devices[4]{};
    ProbeC out{HDLAB_ABI_VERSION, sizeof(ProbeC), 7, 3, 0, devices};
    CHECK(!export_probe(t, out) && !devices[0].sm_count);
    out.device_capacity = 4;
    CHECK(export_probe(t, out) && out.device_count == 4 && out.feature_bits == 7);
    CHECK(devices[0].device_id == 3 && devices[1].device_id == 0);
    CHECK(devices[1].sm_count == 106 && devices[1].pcie_width == 16 &&
          devices[1].pcie_gen == 4 && devices[1].atomic_mask == 13);

    MockPeers reject;
    for (uint32_t n : {2, 3, 4}) {
        auto bad = inventory(n);
        bad.devices[0].peer_mask &= ~2u;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Asymmetric);
        bad.devices[1].peer_mask &= ~1u;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Unsupported);
        bad = inventory(n);
        bad.devices[1].atomic_mask &= ~1u;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Asymmetric);
        bad.devices[0].atomic_mask &= ~2u;
        CHECK(validate_topology(bad) == ProbeStatus::Ok);
        for (auto& d : bad.devices) d.atomic_mask = 0;
        MockPeers peers_without_atomics;
        CHECK(enable_peers(bad, peers_without_atomics) == ProbeStatus::Ok);
        bad.devices[0].atomic_mask = 1u << n;
        CHECK(validate_topology(bad) == ProbeStatus::Invalid);
        bad = inventory(n);
        bad.uva_mask &= ~2u;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Unsupported);
        bad = inventory(n);
        bad.devices[0].device_id = bad.devices[1].device_id;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Invalid);
        bad = inventory(n);
        bad.devices[0].sm_count = 0;
        CHECK(enable_peers(bad, reject) == ProbeStatus::Invalid);
    }
    CHECK(reject.calls == 0);
    CHECK(validate_topology(inventory(3)) == ProbeStatus::Ok);
    CHECK(validate_topology({}) == ProbeStatus::Invalid);
    ProbeTable too_many{};
    too_many.count = max_ranks + 1;
    CHECK(validate_topology(too_many) == ProbeStatus::Invalid);
    // A failed remap must invalidate even a previously successful snapshot.
    reject.live[3][0] = true;
    reject.fail_at = 5;
    CHECK(enable_peers(t, reject) == ProbeStatus::EnableFailed);
    CHECK(reject.undo == 4 && reject.live[3][0]);
    for (auto mask : t.mapped) CHECK(!mask);
    reject.fail_at = reject.calls + 3;
    reject.cleanup = false;
    CHECK(enable_peers(t, reject) == ProbeStatus::CleanupFailed);
    std::puts("probe: rank order, directed mappings, rejection and rollback passed");
}

void test_planning() {
    Layout layout;
    Transport local;
    CHECK(plan_collective({}, layout) && layout.bytes == 0);
    CHECK(local.bind({}, inventory(1), 0, {}));
    CommIface& iface = local;
    CHECK(iface.topology() == Topology::Tp1Local && !iface.workspace_bytes());
    CHECK(iface.enqueue({}, nullptr, nullptr, nullptr));
    float x = 3.5f;
    DeviceSequence device{};
    CHECK(iface.enqueue({epoch, 0, 0, 1, 1}, &x, &device, nullptr));
    CHECK(x == 3.5f && !device.collective_seq && !device.ready[0] && !device.done[0]);
    const Collective op{epoch, 0, 0, 64, 128, true};
    for (auto mode : {Tp2Mode::Unset, static_cast<Tp2Mode>(100)}) {
        Config c{tp2, mode, 64, 128};
        CHECK(path_for(c, op) == Path::Invalid && !plan_collective(c, layout));
        Transport unbound;
        CHECK(!unbound.bind(c, inventory(2), 0, {}));
        CHECK(!unbound.enqueue(op, &x, &device, nullptr));
    }
    CHECK(!plan_collective({tp2, direct, 64, 0}, layout));
    CHECK(!plan_collective({tp2, direct, 1, 1, 0}, layout));
    CHECK(!plan_collective({tp2, lossless, UINT32_MAX, UINT32_MAX}, layout));
    CHECK(!plan_collective({tp4, {}, UINT32_MAX, UINT32_MAX}, layout));
    CHECK(!plan_collective({static_cast<Topology>(5), {}, 1, 1}, layout));
    CHECK(plan_collective({tp2, direct, 64, 128}, layout));
    // Two banks and one staging slot per source, including TP2.
    CHECK(layout.stride == 64 * 128 * 2 && layout.bytes == sizeof(detail::Header) + 4 * layout.stride);
    CHECK(plan_collective({tp2, lossless, 64, 128}, layout));
    CHECK(layout.stride == 64 * 128 * 4);
    CHECK(plan_collective({tp2, compressed, 64, 65}, layout));
    CHECK(layout.stride == 64 * 2 * sizeof(Block64));
    Config triple{Topology::Tp3BlockInt8, {}, 3072, 5120};
    CHECK(plan_collective(triple, layout));
    CHECK(layout.stride == 3072 * 80 * sizeof(Block64));
    CHECK(layout.bytes == sizeof(detail::Header) + 5 * layout.stride);
    triple.allow_bf16_override = true;
    CHECK(plan_collective(triple, layout) && layout.stride == 3072 * 5120 * 2);
    triple.allgather_bytes_per_row = 7;
    CHECK(!plan_collective(triple, layout));
    CHECK(plan_collective({tp4, {}, 48, 5120}, layout));
    CHECK(layout.stride == 48 * 80 * sizeof(Block64));
    CHECK(layout.bytes == sizeof(detail::Header) + 6 * layout.stride);
    std::puts("TP1: 0 B, identity. TP2: explicit selector required. Layout checks passed");
}

using Values = std::array<std::vector<float>, max_ranks>;
using Ops = std::array<Collective, max_ranks>;

struct alignas(workspace_alignment) Unit { unsigned char bytes[workspace_alignment]; };
struct Group {
    Config c;
    uint32_t n;
    Layout layout;
    ProbeTable table;
    std::vector<Unit> storage[max_ranks], mail[max_ranks];
    RankBuffers buffers[max_ranks]{};
    Transport ranks[max_ranks];

    explicit Group(Config config, uint64_t first = 0, Tp2Mode other = Tp2Mode::Unset,
                   bool missing_links = false)
        : c(config), n(static_cast<uint32_t>(config.topology)), table(inventory(n)) {
        CHECK(plan_collective(c, layout) && layout.bytes % sizeof(Unit) == 0);
        MockPeers mock;
        if (missing_links) {
            table.devices[0].peer_mask &= ~2u;
            table.devices[1].peer_mask &= ~1u;
        } else {
            CHECK(enable_peers(table, mock) == ProbeStatus::Ok);
        }
        for (uint32_t r = 0; r < n; ++r) {
            auto& mem = storage[r];
            mem.resize(layout.bytes / sizeof(Unit) + 2);
            std::memset(mem.data(), 0x5a, mem.size() * sizeof(Unit));
            buffers[r] = {mem.data() + 1, layout.bytes};
            if (missing_links || c.comm_mode == CommMode::HostMailbox) {
                const auto bytes = host_mailbox_size(layout);
                mail[r].resize(bytes / sizeof(Unit) + 2);
                std::memset(mail[r].data(), 0x5a, bytes + 2 * sizeof(Unit));
                buffers[r].host_mailbox = mail[r].data() + 1;
                buffers[r].host_mailbox_bytes = bytes;
            }
            CHECK(initialize_rank(c, buffers[r], epoch, first));
        }
        for (uint32_t r = 0; r < n; ++r) {
            auto selected = c;
            if (r && other != Tp2Mode::Unset) selected.tp2 = other;
            CHECK(ranks[r].bind(selected, table, r, {buffers, n}));
            CHECK(ranks[r].topology() == c.topology);
            Layout own;
            CHECK(plan_collective(selected, own) && ranks[r].workspace_bytes() == own.bytes);
        }
    }

    ~Group() {
        for (uint32_t r = 0; r < n; ++r) {
            for (auto byte : storage[r].front().bytes) CHECK(byte == 0x5a);
            for (auto byte : storage[r].back().bytes) CHECK(byte == 0x5a);
            if (!mail[r].empty()) {
                for (auto byte : mail[r].front().bytes) CHECK(byte == 0x5a);
                for (auto byte : mail[r].back().bytes) CHECK(byte == 0x5a);
            }
        }
    }

    detail::Header& header(uint32_t r) { return *static_cast<detail::Header*>(buffers[r].data); }
    DeviceSequence& seq(uint32_t r) { return header(r).seq; }
    Path submitted(uint32_t r, uint64_t s) {
        return c.local_mailbox ? header(r).mail.path : header(r).tickets[s & 1].path;
    }
    uint64_t offer(uint32_t src, uint64_t s) {
        const auto dst = (src + 1) % n;
        return c.local_mailbox ? header(dst).mail.from(dst, src).offer : header(src).tickets[s & 1].offer;
    }
    uint64_t& ack_to_zero(uint32_t src, unsigned bank) {
        return c.local_mailbox ? header(0).mail.from(0, src).done[bank] : seq(src).done[bank];
    }
    const unsigned char* bank(uint32_t r, uint64_t seq) {
        return static_cast<unsigned char*>(buffers[r].data) +
               sizeof(detail::Header) + (seq & 1) * layout.stride;
    }

    template<class Run> void parallel(Run run) {
        std::barrier gate(n);
        std::thread workers[max_ranks];
        for (uint32_t r = 0; r < n; ++r) {
            workers[r] = std::thread([&, r] {
                gate.arrive_and_wait();
                run(r);
            });
        }
        for (uint32_t r = 0; r < n; ++r) workers[r].join();
    }

    void run(Values& data, const Ops& ops, bool want) {
        bool result[max_ranks]{};
        parallel([&](uint32_t r) {
            result[r] = ranks[r].enqueue(ops[r], data[r].data(), buffers[r].sequence(), nullptr);
        });
        for (uint32_t r = 0; r < n; ++r) CHECK(result[r] == want);
    }
};

void test_reject() {
    const Config c{tp2, direct, 5, 7};
    Group g(c);
    Transport rank;
    auto bad = g.buffers[0];
    --bad.bytes;
    CHECK(!initialize_rank(c, bad, epoch));
    CHECK(!initialize_rank(c, g.buffers[0], 0));
    CHECK(!initialize_rank(c, g.buffers[0], epoch, UINT64_MAX));
    const auto bind = [&] { return rank.bind(c, g.table, 0, {g.buffers, g.n}); };
    g.table.mapped[1] = 0;
    CHECK(!bind());
    g.table.mapped[1] = 1;
    const auto orig = g.buffers[1];
    g.buffers[1] = bad;
    CHECK(!bind());
    g.buffers[1] = g.buffers[0];
    CHECK(!bind());
    g.buffers[1] = orig;
    g.buffers[1].data = static_cast<unsigned char*>(orig.data) + 1;
    CHECK(!bind());
    g.buffers[1] = orig;
    CHECK(bind() && !bind());
    float data[35]{};
    auto* seq = &g.seq(0);
    Collective op{epoch, 0, 8, 5, 7, false};
    CHECK(!rank.enqueue(op, nullptr, seq, nullptr));
    CHECK(!rank.enqueue(op, data, &g.seq(1), nullptr));
    CHECK(!rank.enqueue(op, seq, seq, nullptr));
    CHECK(!rank.enqueue(op, reinterpret_cast<char*>(data) + 1, seq, nullptr));
    op.columns = 8;
    CHECK(!rank.enqueue(op, data, seq, nullptr));
    op.columns = 0;
    CHECK(!rank.enqueue(op, data, seq, nullptr));
    CHECK(!seq->collective_seq && !seq->error && !g.offer(0, 0));
}

void test_codec() {
    float x[64]{127, -127, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 126.5f, -126.5f};
    Block64 out{};
    CHECK(pack_block64_int8(x, 10, out) && out.scale == 1);
    const int8_t expected[64]{127, -127, 0, 0, 2, -2, 2, -2, 126, -126};
    CHECK(std::memcmp(out.codes, expected, sizeof(expected)) == 0);
    CHECK(pack_block64_int8(x + 10, 54, out));
    Block64 zero{};
    CHECK(std::memcmp(&out, &zero, sizeof(out)) == 0);
    x[0] = std::numeric_limits<float>::denorm_min();
    CHECK(pack_block64_int8(x, 1, out) && out.scale == x[0] && out.codes[0] == 1);
    x[0] = std::numeric_limits<float>::infinity();
    CHECK(!pack_block64_int8(x, 64, out));
    CHECK(!pack_block64_int8(nullptr, 1, out) && !pack_block64_int8(x, 65, out));
    std::puts("codec: symmetric ties-to-even, tails, zero blocks and subnormals passed");
}

float reference_bf16(float x) {
    const uint32_t word = std::bit_cast<uint32_t>(x);
    uint32_t upper = word >> 16;
    const uint32_t lower = word & 0xffff;
    if (lower > 0x8000 || (lower == 0x8000 && (upper % 2))) ++upper;
    return std::bit_cast<float>(upper << 16);
}

Block64 reference_block(const float* x, uint32_t n) {
    Block64 out{};
    float peak = 0;
    for (uint32_t i = 0; i < n; ++i) peak = std::max(peak, std::abs(x[i]));
    if (peak == 0) return out;
    out.scale = std::max(peak / 127.f, std::numeric_limits<float>::denorm_min());
    for (uint32_t i = 0; i < n; ++i) {
        const float rounded = std::nearbyint(x[i] / out.scale);
        out.codes[i] = static_cast<int8_t>(std::clamp(rounded, -127.f, 127.f));
    }
    return out;
}

Values inputs(const Collective& op, uint32_t ranks) {
    Values data;
    for (uint32_t r = 0; r < ranks; ++r) {
        auto& v = data[r];
        v.resize(size_t(op.rows) * op.columns + 1);
        for (uint32_t row = 0; row < op.rows; ++row) {
            for (uint32_t col = 0; col < op.columns; ++col) {
                const int z = static_cast<int>((col * 37 + r * 31 + row * 19) % 241) - 120;
                float x = float(z) / (r + 3);
                if (row == 0 && col == 0) x = r ? -1.01171875f : 1.00390625f;
                if (row == 1 && col < 64) x = 0;
                if (row == 2 && col < 64) {
                    // Reordering these four values changes the result.
                    const float ordered[]{0x1p26f, 1.f, -0x1p26f, 1.f};
                    x = ordered[r];
                }
                v[size_t(row) * op.columns + col] = x;
            }
        }
        v.back() = -98765.5f;
    }
    return data;
}

void compare(Group& group, Collective op, Path path) {
    CHECK(path_for(group.c, op) == path);
    const auto original = inputs(op, group.n);
    auto output = original;
    Ops ops;
    ops.fill(op);
    group.run(output, ops, true);
    const auto bank = op.collective_seq & 1;
    const auto size = size_t(op.rows) * op.columns;
    std::vector<float> expected(size);
    for (uint32_t r = 0; r < group.n; ++r) {
        const auto& header = group.header(r);
        const auto& seq = header.seq;
        CHECK(!seq.error && seq.group_epoch == op.group_epoch);
        CHECK(header.bank == bank && seq.collective_seq == op.collective_seq + 1);
        CHECK(seq.ready[bank] == op.collective_seq + 1 && seq.done[bank] == seq.ready[bank]);
        CHECK(group.offer(r, op.collective_seq) == seq.ready[bank]);
        const auto sums = group.c.local_mailbox ? header.mail.sums : header.tickets[bank].sums;
        CHECK((sums == seq.ready[bank]) == (path == Path::SplitFloat));
        if (group.c.local_mailbox) {
            for (uint32_t j = 0; j < group.n - 1; ++j) {
                const auto& box = header.mail.peers[j];
                CHECK(box.offer == seq.ready[bank] && box.ready == box.offer && box.done[bank] == box.offer);
            }
        }
        const auto* payload = reinterpret_cast<const unsigned char*>(&header) +
                              sizeof(header) + bank * group.layout.stride;
        if (path == Path::BlockInt8) {
            size_t k = 0;
            for (uint32_t row = 0; row < op.rows; ++row) {
                for (uint32_t col = 0; col < op.columns; col += 64, ++k) {
                    const auto i = size_t(row) * op.columns + col;
                    const auto n = std::min(64u, op.columns - col);
                    const auto block = reference_block(&original[r][i], n);
                    CHECK(!std::memcmp(payload + k * sizeof(block), &block, sizeof(block)));
                    for (uint32_t j = 0; j < n; ++j)
                        expected[i + j] += block.codes[j] * block.scale;
                }
            }
        } else {
            for (size_t i = 0; i < size; ++i) {
                const float x = original[r][i];
                const float val = (path == Path::Bf16 || path == Path::Bf16Staged) ? reference_bf16(x) : x;
                expected[i] = r == 0 ? val : expected[i] + val;
            }
        }
        CHECK(output[r].back() == original[r].back());
    }
    for (uint32_t r = 0; r < group.n; ++r) {
        CHECK(!std::memcmp(output[r].data(), expected.data(), size * sizeof(float)));
        CHECK(!std::memcmp(output[r].data(), output[0].data(), size * sizeof(float)));
    }
    if (path == Path::BlockInt8 && group.n == 4 && op.rows >= 3)
        CHECK(output[0][2 * op.columns] == 1.f);
}

void test_selector() {
    CHECK(parse_comm_mode(nullptr) == CommMode::Auto);
    CHECK(parse_comm_mode("unknown") == CommMode::Auto);
    CHECK(parse_comm_mode("DIRECT") == CommMode::Direct);
    CHECK(parse_comm_mode("staged") == CommMode::Staged);
    CHECK(parse_comm_mode("Push") == CommMode::Push);
    CHECK(parse_comm_mode("ce-ring") == CommMode::CeRing);
    CHECK(parse_comm_mode("host_mailbox") == CommMode::HostMailbox);
    for (const char* bad : {"", "-1", "1x", "18446744073709551616"})
        CHECK(detail::ring_threshold(bad) == 262144);
#ifndef _WIN32
    CHECK(!setenv("HDLAB_COMM_MODE", "CeRing", 1));
    CHECK(!setenv("HDLAB_COMM_CE_RING_MIN_BYTES", "256", 1));
    Config snapshot;
    CHECK(!unsetenv("HDLAB_COMM_MODE") && !unsetenv("HDLAB_COMM_CE_RING_MIN_BYTES"));
    CHECK(snapshot.comm_mode == CommMode::CeRing && snapshot.ce_ring_min_bytes == 256);
#endif
    Config c{tp4, {}, 256, 256};
    CHECK(c.comm_mode == CommMode::Auto && c.ce_ring_min_bytes == 262144);
    Collective op{epoch, 0, 1, 256, 256};
    CHECK(path_for(c, op) == Path::BlockInt8 && transfer_path_for(c, op) == Path::CeRing);
    --op.rows;
    CHECK(transfer_path_for(c, op) == Path::BlockInt8);
    c.allow_bf16_override = true;
    op.precision = CollectivePrecision::Bf16;
    c.comm_mode = CommMode::Direct;
    CHECK(transfer_path_for(c, op) == Path::Bf16);
    c.comm_mode = CommMode::Staged;
    CHECK(transfer_path_for(c, op) == Path::Bf16Staged);
    c.comm_mode = CommMode::Push;
    CHECK(transfer_path_for(c, op) == Path::Bf16Push);
    c.comm_mode = CommMode::HostMailbox;
    CHECK(transfer_path_for(c, op) == Path::HostMailbox);
    op.columns = 0;
    CHECK(transfer_path_for(c, op) == Path::Invalid);
    CHECK(transfer_path_for({}, op) == Path::Local);
}

void test_transfers() {
    for (auto topology : {tp2, Topology::Tp3BlockInt8, tp4}) {
        for (auto mode : {direct, compressed, lossless}) {
            if (topology != tp2 && mode == lossless) continue;
            Config c{topology, topology == tp2 ? mode : Tp2Mode::Unset, 9, 129};
            c.allow_bf16_override = topology != tp2;
            const auto precision = mode == direct ? CollectivePrecision::Bf16 :
                                   mode == compressed ? CollectivePrecision::BlockInt8 :
                                                        CollectivePrecision::FullFloat;
            for (auto policy : {CommMode::Direct, CommMode::Staged, CommMode::Push,
                                CommMode::CeRing, CommMode::HostMailbox, CommMode::Auto}) {
                const bool fallback = policy == CommMode::Auto;
                c.comm_mode = policy;
                c.ce_ring_min_bytes = 0;
                constexpr auto first = (1ull << 34) + 3;
                Group g(c, first, Tp2Mode::Unset, fallback);
                auto ref = c;
                ref.comm_mode = CommMode::Auto;
                ref.ce_ring_min_bytes = UINT64_MAX;
                Group baseline(ref, first);
                uint64_t seq = first;
                for (uint32_t cols : {1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 129}) {
                    const Collective op{epoch, seq, 7, cols < 16 ? 1u : 9u, cols, true, precision};
                    auto data = inputs(op, g.n), expected = data;
                    Ops ops;
                    ops.fill(op);
                    baseline.run(expected, ops, true);
                    g.run(data, ops, true);
                    for (unsigned r = 0; r < g.n; ++r) {
                        CHECK(!std::memcmp(data[r].data(), expected[r].data(),
                                           data[r].size() * sizeof(float)));
                        CHECK(g.seq(r).collective_seq == seq + 1 && !g.seq(r).error);
                        CHECK(g.seq(r).done[seq & 1] == seq + 1);
                        if (fallback || policy == CommMode::HostMailbox) {
                            auto& h = *static_cast<detail::Header*>(g.buffers[r].host_mailbox);
                            CHECK((c.local_mailbox ? h.mail.path : h.tickets[seq & 1].path) ==
                                  Path::HostMailbox);
                            CHECK(h.seq.done[seq & 1] == seq + 1 && !h.seq.error);
                            CHECK(g.bank(r, seq)[0] == 0x5a);
                        } else {
                            CHECK(g.submitted(r, seq) == transfer_path_for(c, op));
                        }
                    }
                    ++seq;
                }
            }
        }
    }
    std::puts("TP2/3/4 transfers passed for direct, staged, push, ring and mapped host paths");
}

void test_ring_reuse() {
    for (auto topology : {tp2, Topology::Tp3BlockInt8, tp4}) {
        Config c{topology, compressed, 1, 257};
        c.ce_ring_min_bytes = 32;
        Group g(c);
        g.parallel([&](uint32_t r) {
            for (uint64_t seq = 0; seq < 128; ++seq) {
                const auto cols = seq % 3 ? 257u : 7u;
                const Collective op{epoch, seq, 7, 1, cols};
                float values[258];
                std::fill_n(values, cols, 127.f * (r + 1 + seq % 5));
                values[cols] = -17;
                CHECK(g.ranks[r].enqueue(op, values, &g.seq(r), nullptr));
                CHECK(g.submitted(r, seq) == (cols == 7 ? Path::BlockInt8 : Path::CeRing));
                const float sum = 127.f * (g.n * (g.n + 1) / 2 + g.n * (seq % 5));
                for (unsigned j = 0; j < cols; ++j) CHECK(values[j] == sum);
                CHECK(values[cols] == -17 && !g.seq(r).error);
            }
        });
    }
}

void test_slices() {
    for (auto topology : {tp2, Topology::Tp3BlockInt8, tp4}) {
        for (auto mode : {CommMode::Auto, CommMode::CeRing, CommMode::HostMailbox}) {
            Config c{topology, topology == tp2 ? lossless : Tp2Mode::Unset, 65, 129};
            c.comm_mode = mode;
            c.ce_ring_min_bytes = 20000;
            c.allow_bf16_override = true;
            Group g(c, 7);
            Group lane(c), main(c);
            for (unsigned r = 0; r < main.n; ++r) main.ranks[r].set_slice_lane(lane.ranks[r]);
            uint64_t seq = 7, paired = 0;
            for (auto rows : {1u, 2u, 3u, 9u, 64u, 65u}) {
                const Collective op{epoch, seq, 12, rows, 129, true,
                    topology != tp2 && rows % 2 ? CollectivePrecision::Bf16 : CollectivePrecision::Default};
                auto data = inputs(op, g.n), expected = data;
                Group baseline(c, seq);
                Ops ops;
                ops.fill(op);
                baseline.run(expected, ops, true);
                if (rows >= 64) {
                    auto two = data;
                    auto split = op;
                    split.collective_seq = paired;
                    main.parallel([&](unsigned r) {
                        CHECK(main.ranks[r].enqueue_slices(split, two[r].data(), 2, &main.seq(r), &main, &lane));
                        CHECK(two[r] == expected[r] && main.seq(r).collective_seq == paired + 1);
                        CHECK(lane.seq(r).collective_seq == paired + 1 && !lane.seq(r).error);
                    });
                    ++paired;
                }
                const unsigned slices = rows == 9 ? 1 : 2;
                const auto next = seq + (slices == 2 && rows > 1 ? 2 : 1);
                g.parallel([&](uint32_t r) {
                    auto& rank = g.ranks[r];
                    CHECK(rank.enqueue_slices(op, data[r].data(), slices, &g.seq(r), nullptr));
                    CHECK(!std::memcmp(data[r].data(), expected[r].data(), data[r].size() * sizeof(float)));
                    CHECK(g.seq(r).collective_seq == next && !g.seq(r).error);
                    CHECK(g.seq(r).done[seq & 1] == seq + 1);
                    CHECK(g.seq(r).done[(next - 1) & 1] == next);
                });
                seq = next;
            }
            float data[2]{};
            Collective op{epoch, seq, 0, 2, 1};
            for (auto bad : {0u, 3u})
                CHECK(!g.ranks[0].enqueue_slices(op, data, bad, &g.seq(0), nullptr));
            op.collective_seq = UINT64_MAX - 1;
            CHECK(!g.ranks[0].enqueue_slices(op, data, 2, &g.seq(0), nullptr));
            CHECK(g.seq(0).collective_seq == seq);
        }
    }
    std::puts("two row slices passed for odd/even rows, single-row fallback and both banks");
}

void test_transfer_errors() {
    for (auto mode : {CommMode::CeRing, CommMode::HostMailbox}) {
        Config c{tp4, {}, 9, 65};
        c.comm_mode = mode;
        const Collective op{epoch, 0, 9, 9, 65};
        for (auto value : {std::numeric_limits<float>::quiet_NaN(),
                           std::numeric_limits<float>::infinity(), 0x1p127f}) {
            Group g(c);
            auto data = inputs(op, g.n);
            for (auto& row : data) row[64] = value;
            Ops ops;
            ops.fill(op);
            g.run(data, ops, false);
            for (unsigned r = 0; r < g.n; ++r) CHECK(g.seq(r).error && !g.seq(r).done[0]);
            g.run(data, ops, false);
        }
        Group g(c);
        Ops ops;
        ops.fill(op);
        ++ops[2].group_epoch;
        auto data = inputs(op, g.n);
        g.run(data, ops, false);
        for (unsigned r = 0; r < g.n; ++r) CHECK(g.seq(r).error);
    }
    Config c{tp2, direct, 2, 5};
    Group no_mail(c);
    c.comm_mode = CommMode::HostMailbox;
    Transport t;
    CHECK(!t.bind(c, no_mail.table, 0, {no_mail.buffers, 2}));
    Group g(c);
    --g.buffers[0].host_mailbox_bytes;
    CHECK(!initialize_rank(c, g.buffers[0], epoch));
    CHECK(!t.bind(c, g.table, 0, {g.buffers, 2}));
    ++g.buffers[0].host_mailbox_bytes;
    g.buffers[1].host_mailbox = g.buffers[0].host_mailbox;
    CHECK(!t.bind(c, g.table, 0, {g.buffers, 2}));
}

void test_fused_ring() {
    using namespace fused;
    constexpr uint64_t width = 9;
    for (auto topology : {tp2, Topology::Tp3BlockInt8, tp4}) {
        Group group({topology, direct, 1, width});
        alignas(8) uint16_t inbox[max_ranks][4 * max_ranks * width]{};
        FusedRingHeader flags[max_ranks]{};
        FusedRingView views[max_ranks]{};
        uint32_t abort_flag = 0;
        for (uint32_t r = 0; r < group.n; ++r) {
            flags[r].epoch = epoch;
            auto& v = views[r];
            v.count = group.n;
            v.rank = r;
            v.stride = width;
            v.epoch = epoch;
            v.polls = group.c.polls;
            v.abort_flag = &abort_flag;
            for (uint32_t dst = 0; dst < group.n; ++dst) {
                v.peer_inboxes[dst] = inbox[dst];
                v.peer_flags[dst] = &flags[dst];
            }
        }
        constexpr uint64_t first = (1ull << 35) + 3;
        auto value = [](uint32_t r, uint64_t k, uint64_t seq) {
            const float ordered[]{0x1p26f, 1.f, -0x1p26f, 1.f};
            return k ? float(k + r * 3 + seq % 31) / 7.f : ordered[r];
        };
        group.parallel([&](uint32_t r) {
            const auto& v = views[r];
            for (uint64_t seq = first; seq < first + 37; ++seq) {
                CHECK(ring_slot(seq) == seq % 4);
                float row[width], out[width];
                for (uint64_t k = 0; k < width; ++k) row[k] = value(r, k, seq);
                CHECK(push_bf16_vec4_to_peers(v, seq, 0, row));
                CHECK(push_bf16_vec4_to_peers(v, seq, 4, row + 4));
                CHECK(push_bf16_scalar_to_peers(v, seq, 8, row[8]));
                CHECK(arrive_and_wait_peers(v, seq));
                CHECK(ordered_reduce_bf16_row(v, seq, 0, width, out));
                for (uint64_t k = 0; k < width; ++k) {
                    auto expected = reference_bf16(value(0, k, seq));
                    for (uint32_t src = 1; src < group.n; ++src)
                        expected += reference_bf16(value(src, k, seq));
                    CHECK(std::bit_cast<uint32_t>(out[k]) == std::bit_cast<uint32_t>(expected));
                }
            }
        });
        CHECK(!abort_flag);
        auto& v = views[0];
        v.polls = 8;
        CHECK(!arrive_and_wait_peers(v, first + 37) && abort_flag);
        CHECK(!push_bf16_scalar_to_peers(views[1], first + 37, 0, 1.f));
        abort_flag = 0;
        CHECK(!push_bf16_scalar_to_peers(v, 0, 0, std::numeric_limits<float>::quiet_NaN()));
        CHECK(abort_flag);
        abort_flag = 0;
        float bad[]{0.f, 1.f, 2.f, std::numeric_limits<float>::infinity()};
        CHECK(!push_bf16_vec4_to_peers(v, 0, 0, bad) && abort_flag);
        abort_flag = 0;
        inbox[0][width] = 0x7fc0;
        float out;
        CHECK(!ordered_reduce_bf16_row(v, 0, 0, 1, &out) && abort_flag);
        abort_flag = 0;
        ++flags[1].epoch;
        CHECK(!arrive_and_wait_peers(v, first + 38) && abort_flag);
        abort_flag = 0;
        CHECK(!push_bf16_vec4_to_peers(v, 1, width - 3, bad) && abort_flag);
    }
    std::puts("four-slot fused ring passed for TP2/3/4 wrap, exact source order, timeout and NaN");
}

void test_relative_gather() {
    Config c{Topology::Tp3BlockInt8, direct, 2048, 5120};
    c.allow_bf16_override = true;
    Layout small, large;
    c.allgather_bytes_per_row = 64;
    CHECK(plan_collective(c, small));
    c.allgather_bytes_per_row = 10240;
    CHECK(plan_collective(c, large));
    CHECK(large.stride == 2048 * 10240 && small.stride == large.stride && small.bytes == large.bytes);
    c.max_rows = 8;
    Group g(c, 7);
    g.parallel([&](uint32_t r) {
        uint64_t base = 7;
        g.ranks[r].set_graph_seq_base(&base);
        for (; base < 16; base += 3) {
            for (unsigned offset = 0; offset < 3; ++offset) {
                unsigned width = offset ? 8192 : 8;
                std::vector<std::byte> send(8 * width, std::byte(base + r + offset)), recv(send.size() * 3);
                Collective op{epoch, offset, 5, 8, width};
                CHECK(g.ranks[r].hdlab_comm_allgather_bytes(op, send, recv, &g.seq(r), nullptr));
                auto seq = base + offset;
                CHECK(g.submitted(r, seq) == (offset ? Path::AllGatherStaged : Path::AllGather));
                CHECK(g.seq(r).collective_seq == seq + 1 && g.seq(r).done[seq & 1] == seq + 1);
                for (size_t i = 0; i < recv.size(); ++i)
                    CHECK(recv[i] == std::byte(base + i / send.size() + offset));
            }
        }
        if (!r) ++base;
        float x = 1;
        CHECK(!g.ranks[r].enqueue({epoch, 0, 7, 1, 1}, &x, &g.seq(r), nullptr));
    });
    for (unsigned r = 0; r < 3; ++r) CHECK(g.seq(r).error);
    Group overflow(c);
    uint64_t base = UINT64_MAX;
    overflow.ranks[0].set_graph_seq_base(&base);
    float x = 1;
    CHECK(!overflow.ranks[0].enqueue({epoch, 1, 7, 1, 1}, &x, &overflow.seq(0), nullptr));
    CHECK(overflow.seq(0).error);
}

void test_push() {
    for (const char* bad : {"", "-1", "0", "6x", " 8", "2147483648", "999999999999"})
        CHECK(detail::crossover(bad) == 6);
    CHECK(detail::crossover(nullptr) == 6 && detail::crossover("9") == 9);
    CHECK(detail::default_enabled(nullptr) && !detail::default_enabled("0") && detail::default_enabled("1"));
    CHECK(!detail::opt_in_enabled(nullptr) && !detail::opt_in_enabled("0") &&
          !detail::opt_in_enabled("bad") && detail::opt_in_enabled("1"));
    for (auto topology : {Topology::Tp3BlockInt8, tp4}) {
        Config c{topology, {}, 25, 65};
        c.allow_bf16_override = true;
        Group g(c);
        uint64_t seq = 0;
        for (uint32_t rows : {1, 3, 4, 5, 6, 8, 9, 24, 25}) {
            for (auto precision : {CollectivePrecision::Bf16, CollectivePrecision::BlockInt8}) {
                const bool bf = precision == CollectivePrecision::Bf16;
                const bool staged = bf ? rows >= bf16_staged_min_rows : !c.peer_push || rows < 4 || rows > 24;
                const auto path = bf ? (staged ? Path::Bf16Staged : Path::Bf16) : Path::BlockInt8;
                compare(g, {epoch, seq, 1, rows, 65, true, precision}, path);
                for (uint32_t r = 0; r < g.n; ++r) {
                    const auto ticket = g.submitted(r, seq);
                    CHECK(uses_staging(g.n, ticket) == staged);
                    CHECK(ticket == (staged ? path : !bf ? Path::BlockInt8Push :
                                     c.peer_push ? Path::Bf16Push : Path::Bf16));
                }
                ++seq;
            }
        }
        // A reader and a writer must reject each other's ticket before
        // touching the receive slots, even with identical logical precision.
        c.staged_min_rows = 9;
        Group mismatch(c);
        c.peer_push = !c.peer_push;
        Transport other;
        CHECK(other.bind(c, mismatch.table, 0, {mismatch.buffers, mismatch.n}));
        const Collective op{epoch, 0, 1, 4, 65, false, CollectivePrecision::Bf16};
        auto values = inputs(op, mismatch.n);
        const auto original = values;
        mismatch.parallel([&](uint32_t r) {
            auto& rank = r ? mismatch.ranks[r] : other;
            CHECK(!rank.enqueue(op, values[r].data(), &mismatch.seq(r), nullptr));
        });
        CHECK(values == original);
        for (uint32_t r = 0; r < mismatch.n; ++r)
            CHECK(mismatch.seq(r).error && !mismatch.seq(r).ready[0]);
    }
}

void test_compressed_gather() {
    double worst = 0;
    for (auto topology : {Topology::Tp1Local, tp2, Topology::Tp3BlockInt8, tp4}) {
        Config c{topology, direct, 17, 2048};
        c.allgather_bytes_per_row = 4096;
        Group g(c);
        uint64_t seq = 0;
        for (uint32_t cols : {1, 31, 32, 33, 129, 2048}) {
            Collective op{epoch, seq, 1, 17, cols, true};
            detail::Batch batch{};
            batch.op = op;
            batch.path = Path::AllGatherInt8;
            CHECK(batch.staging_bytes() == op.rows * (cols + 2 * ((cols + 31) / 32)));
            const size_t n = size_t(op.rows) * cols;
            std::vector<uint16_t> input(n * g.n);
            for (size_t i = 0; i < input.size(); ++i) {
                const float x = i % n < cols ? 0.f : float(int(i * 37 % 251) - 125) / 11.f;
                input[i] = detail::bf16(x);
            }
            std::vector<uint16_t> output[max_ranks];
            for (uint32_t r = 0; r < g.n; ++r) output[r].resize(input.size() + 1, 0xabcd);
            const auto send = std::span(input).first(n);
            auto& t = g.ranks[0];
            CHECK(!t.hdlab_comm_allgather_bf16_int8(op, send, input, &g.seq(0), nullptr));
            CHECK(!t.hdlab_comm_allgather_bf16_int8(op, send.first(n - 1), output[0], &g.seq(0), nullptr));
            CHECK(!t.hdlab_comm_allgather_bf16_int8(op, send, std::span(output[0]).first(input.size() - 1),
                                                   &g.seq(0), nullptr));
            g.parallel([&](uint32_t r) {
                CHECK(g.ranks[r].hdlab_comm_allgather_bf16_int8(op, std::span(input).subspan(r * n, n),
                                                                output[r], &g.seq(r), nullptr));
                CHECK(g.seq(r).done[seq & 1] == seq + 1 && output[r].back() == 0xabcd);
            });
            double error = 0, norm = 0;
            for (size_t i = 0; i < input.size(); ++i) {
                const double ref = detail::widen(input[i]);
                const double diff = detail::widen(output[0][i]) - ref;
                error += diff * diff;
                norm += ref * ref;
                if (!ref) CHECK(!diff);
            }
            for (uint32_t r = 1; r < g.n; ++r) CHECK(output[r] == output[0]);
            CHECK(std::sqrt(error / norm) < 1e-2);
            worst = std::max(worst, std::sqrt(error / norm));
            ++seq;
        }
    }
    std::printf("BF16 INT8 AllGather worst rel_l2 = %.6f\n", worst);
}

void test_compressed_edges() {
    for (auto topology : {tp2, Topology::Tp3BlockInt8}) {
        Config c{topology, direct, 1, 4};
        c.allgather_bytes_per_row = 8;
        Group g(c);
        Collective op{epoch, 0, 1, 1, 4};
        const uint16_t tiny[]{1, 0x8001, 0, 1};
        uint16_t out[4 * max_ranks]{};
        auto& t = g.ranks[0];
        auto* workspace = static_cast<uint16_t*>(g.buffers[1].data);
        CHECK(!t.hdlab_comm_allgather_bf16_int8(op, {workspace, 4}, out, &g.seq(0), nullptr));
        CHECK(!t.hdlab_comm_allgather_bf16_int8(op, tiny, {workspace, 4 * g.n}, &g.seq(0), nullptr));
        auto empty = op;
        empty.rows = 0;
        CHECK(!t.hdlab_comm_allgather_bf16_int8(empty, {}, out, &g.seq(0), nullptr));
        CHECK(!g.seq(0).error && !g.seq(0).collective_seq);
        g.parallel([&](uint32_t r) {
            uint16_t recv[4 * max_ranks]{};
            CHECK(g.ranks[r].hdlab_comm_allgather_bf16_int8(op, tiny, recv, &g.seq(r), nullptr));
            for (unsigned i = 0; i < 4 * g.n; ++i) CHECK(recv[i] == tiny[i % 4]);
        });
        for (uint16_t bad : {0x7fc1, 0x7f80, 0xff80}) {
            Group invalid(c);
            invalid.parallel([&](uint32_t r) {
                uint16_t send[]{0, 1, 0, 0}, recv[4 * max_ranks]{};
                if (r == 1) send[3] = bad;
                CHECK(!invalid.ranks[r].hdlab_comm_allgather_bf16_int8(
                    op, send, recv, &invalid.seq(r), nullptr));
            });
            for (uint32_t r = 0; r < invalid.n; ++r) {
                CHECK(invalid.seq(r).error && !invalid.seq(r).done[0]);
                auto next = op;
                next.collective_seq = invalid.seq(r).collective_seq;
                CHECK(!invalid.ranks[r].hdlab_comm_allgather_bf16_int8(
                    next, tiny, out, &invalid.seq(r), nullptr));
            }
        }
    }
}

void test_precision_and_allgather() {
    for (auto topology : {Topology::Tp1Local, tp2, Topology::Tp3BlockInt8, tp4}) {
        Config c{topology, direct, 3, 65};
        c.allgather_bytes_per_row = 256;
        Collective op{epoch, 0, 1, 3, 65, false, CollectivePrecision::Bf16};
        if (topology == Topology::Tp3BlockInt8 || topology == tp4) {
            CHECK(path_for(c, op) == Path::Invalid);
            c.allow_bf16_override = true;
        }
        Group g(c);
        CHECK(g.layout.stride == 768);
        alignas(8) std::byte input[3 * 16]{}, output[max_ranks * sizeof(input)]{};
        op.columns = 16;
        op.precision = CollectivePrecision::Default;
        auto run = [&](std::span<const std::byte> in, std::span<std::byte> out, DeviceSequence* seq) {
            return g.ranks[0].hdlab_comm_allgather_bytes(op, in, out, seq, nullptr);
        };
        CHECK(!run(input, output, nullptr));
        CHECK(!run(std::span(input).first(40), output, &g.seq(0)));
        CHECK(!run(input, std::span(output, 48 * g.n - 1), &g.seq(0)));
        alignas(8) std::byte alias[4 * 48]{};
        CHECK(!run(std::span(alias, 48), alias, &g.seq(0)));
        CHECK(!run(std::span(alias + 1, 48), output, &g.seq(0)));
        op.rows = 4;
        op.columns = 8;
        CHECK(!run(std::span(input, 32), output, &g.seq(0)));
        op.rows = 3;
        op.columns = 16;
        CHECK(!run(std::span(static_cast<std::byte*>(g.buffers[0].data), 48), output, &g.seq(0)));
        g.parallel([&](uint32_t r) {
            alignas(8) std::byte send[48], recv[4 * 48];
            std::memset(send, r + 1, sizeof(send));
            CHECK(g.ranks[r].hdlab_comm_allgather_bytes(op, send, recv, &g.seq(r), nullptr));
            for (uint32_t i = 0; i < g.n * 48; ++i) CHECK(recv[i] == std::byte(i / 48 + 1));
            CHECK(g.seq(r).done[0] == 1);
        });
        if (g.n >= 3) {
            compare(g, {epoch, 1, 2, 3, 65, false, CollectivePrecision::Bf16},
                    3 < bf16_staged_min_rows ? Path::Bf16 : Path::Bf16Staged);
            compare(g, {epoch, 2, 3, 3, 65, false, CollectivePrecision::BlockInt8}, Path::BlockInt8);
        }
    }
}

void test_replicas() {
    for (auto mode : {direct, lossless, compressed}) {
        Group g({tp2, mode, 65, 129});
        uint64_t seq = 0;
        for (auto rows : {1u, 63u, 64u, 65u, 64u, 65u, 47u, 48u, 49u}) {
            const bool prefill = seq != 4 && seq != 5;
            const auto path = mode == direct ? Path::Bf16 : mode == compressed ? Path::BlockInt8 :
                              prefill && rows >= 64 ? Path::SplitFloat : Path::FullFloat;
            compare(g, {epoch, seq, seq + 10, rows, 129, prefill}, path);
            ++seq;
        }
        std::printf("TP2 mode %u: bit_diff=0, both banks, decode and prefill passed\n",
                    static_cast<unsigned>(mode));
    }
    constexpr uint64_t first = (1ull << 33) + 1;
    Group g({tp4, {}, 65, 5120}, first);
    uint64_t seq = first;
    for (auto cols : {1u, 3u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 4097u}) {
        compare(g, {epoch, seq, seq + 6, 5, cols, false}, Path::BlockInt8);
        ++seq;
    }
    for (auto rows : {47u, 48u, 49u, 64u, 65u}) {
        compare(g, {epoch, seq, seq + 6, rows, 5120, rows >= 64}, Path::BlockInt8);
        ++seq;
    }
    std::puts("TP4: exact block bytes, rank order, bit_diff=0, >32-bit sequences passed");
}

void test_row_ownership() {
    Group g({tp2, lossless, 65, 7});
    const Collective op{epoch, 0, 19, 65, 7, true};
    compare(g, op, Path::SplitFloat);
    const auto input = inputs(op, 2);
    for (unsigned r = 0; r < 2; ++r) {
        const auto* start = static_cast<const unsigned char*>(g.buffers[r].data);
        const auto* data = start + sizeof(detail::Header);
        for (size_t i = 0; i < op.rows * op.columns; ++i) {
            uint32_t word;
            std::memcpy(&word, data + i * sizeof(float), sizeof(word));
            const unsigned owner = i < 32 * op.columns ? 0 : 1;
            if (r == owner)
                CHECK(word == std::bit_cast<uint32_t>(input[0][i] + input[1][i]));
            else
                CHECK(word == 0x5a5a5a5a); // no full-buffer exchange
        }
        for (size_t i = 0; i < g.layout.stride; ++i)
            CHECK(data[g.layout.stride + i] == 0x5a); // opposite bank untouched
    }
}

void test_back_to_back() {
    Group g({tp4, {}, 1, 65});
    g.parallel([&](uint32_t r) {
        for (uint64_t i = 0; i < 256; ++i) {
            float data[65]{};
            std::fill_n(data, 65, 127.f * (r + 1 + i % 3));
            if ((i + r) % 7 == 0) std::this_thread::yield();
            CHECK(g.ranks[r].enqueue({epoch, i, 6, 1, 65}, data, g.buffers[r].sequence(), nullptr));
            for (float x : data) CHECK(x == 127.f * (10 + 4 * (i % 3)));
        }
    });
    for (uint32_t r = 0; r < 4; ++r) CHECK(g.seq(r).collective_seq == 256);
}

Config exchanges(uint32_t rows, uint32_t stride, uint32_t heads, uint32_t dim) {
    Config c{tp2, direct, rows, 4};
    c.shard_degree = 2;
    c.topk_stride = stride;
    c.max_heads = heads;
    c.max_head_dim = dim;
    return c;
}

void test_exchange_plan() {
    Layout layout;
    CHECK(plan_collective(exchanges(32, 512, 0, 0), layout));
    CHECK(layout.stride == 128 * 1024 && layout.bytes == sizeof(detail::Header) + 4 * layout.stride);
    CHECK(plan_collective(exchanges(32, 512, 64, 512), layout));
    CHECK(layout.stride == 32 * 32 * (512 + 1) * sizeof(float));
    CHECK(layout.bytes == sizeof(detail::Header) + 4 * layout.stride);
    CHECK(!plan_collective(exchanges(UINT32_MAX, UINT32_MAX, 0, 0), layout));
    CHECK(!plan_collective(exchanges(UINT32_MAX, 0, UINT32_MAX - 1, UINT32_MAX), layout));
    CHECK(!plan_collective(exchanges(1, 0, 3, 5), layout));
    CHECK(!plan_collective(exchanges(1, 0, 2, 0), layout));
    CHECK(!plan_collective(exchanges(1, 0, 0, 7), layout));
    auto bad = exchanges(1, 1, 2, 1);
    bad.topology = tp4;
    CHECK(!plan_collective(bad, layout));
    bad.topology = tp2;
    bad.shard_degree = 3;
    CHECK(!plan_collective(bad, layout));

    // Degree is independent of the reduction topology. No peer needs to run.
    for (auto topology : {Topology::Tp1Local, tp2}) {
        auto c = exchanges(1, 512, 64, 512);
        c.topology = topology;
        c.shard_degree = 1;
        Group g(c);
        CHECK(g.layout.stride == (topology == tp2 ? workspace_alignment : 0));
        ScoredPair src[]{ {3.f, 7} }, dst[]{ {-3.f, 9} };
        uint64_t received = 99;
        const Collective op{epoch, 0, 8, 1, 1};
        CHECK(g.ranks[0].hdlab_comm_exchange_topk_pairs(op, src, dst, &received, nullptr, nullptr));
        float x[2]{7, 8}, z[2]{0, 1}, out = -4, lse = -7;
        CHECK(g.ranks[0].hdlab_comm_exchange_head_partials_lse(
            op, {2, PartialType::Float32, x, z, &out, &lse}, nullptr, nullptr));
        CHECK(received == 99 && dst[0].score == -3 && dst[0].global_id == 9);
        CHECK(out == -4 && lse == -7 && x[0] == 7 && x[1] == 8);
        if (topology == tp2) CHECK(!g.seq(0).collective_seq && !g.offer(0, 0));
    }
}

double reference_lse(const std::vector<ScoredPair>& sorted) {
    const double peak = sorted.front().score;
    double sum = 0;
    for (const auto pair : sorted) sum += std::exp(double(pair.score) - peak);
    return peak + std::log(sum);
}

void test_sharded_topk_lse() {
    constexpr uint32_t rows = 3, vocab = 137;
    constexpr float target = 0.95f;
    static_assert(alignof(ShardedTopkLse) == 8 && ShardedTopkLse::capacity == 64);
    for (uint32_t count = 1; count <= max_ranks; ++count) {
        std::vector<ScoredPair> full[rows], local[max_ranks][rows];
        float lse[max_ranks][rows]{};
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t rank = 0; rank < count; ++rank) {
                auto& shard = local[rank][row];
                for (uint32_t j = 0; j < vocab; ++j) {
                    const auto id = rank * vocab + j;
                    // Sharp last-rank peak, flat ties, interleaved negative logits.
                    const float score = row == 0 ? (id == count * vocab - 2 ? 15.f : -2.f)
                                      : row == 1 ? 3.f : -10.f - float(id * 47 % 541) * 0.041f;
                    shard.push_back({score, id});
                    full[row].push_back({score, id});
                }
                std::sort(shard.begin(), shard.end(), scored_pair_before);
                lse[rank][row] = static_cast<float>(reference_lse(shard));
            }
            std::sort(full[row].begin(), full[row].end(), scored_pair_before);
        }
        for (bool mailbox : {false, true}) {
            Config c{static_cast<Topology>(count), direct, rows, 4};
            c.shard_degree = count;
            c.topk_stride = 64;
            c.local_mailbox = mailbox;
            Group g(c);
            if (count > 1) CHECK(g.layout.stride >= rows * 65 * sizeof(uint64_t));
            g.parallel([&](uint32_t rank) {
                uint64_t seq = 0;
                for (uint32_t k : {64u, 1u, 7u, 64u}) {
                    std::vector<ScoredPair> send, recv(count * rows * k);
                    std::vector<float> recv_lse(count * rows);
                    for (auto& shard : local[rank])
                        send.insert(send.end(), shard.begin(), shard.begin() + k);
                    const Collective op{epoch, seq, 23, rows, k};
                    CHECK(g.ranks[rank].hdlab_comm_allgather_topk_lse(
                        op, send, lse[rank], recv, recv_lse, k,
                        count == 1 ? nullptr : &g.seq(rank), nullptr));
                    if (count > 1) {
                        ++seq;
                        CHECK(g.seq(rank).collective_seq == seq);
                    }
                    if (count > 2) {
                        std::vector<ScoredPair> peers((count - 1) * send.size());
                        uint64_t received = 0;
                        CHECK(g.ranks[rank].hdlab_comm_exchange_topk_pairs(
                            {epoch, seq, 24, rows, k}, send, peers, &received, &g.seq(rank), nullptr));
                        ++seq;
                        CHECK(received == peers.size() && g.seq(rank).collective_seq == seq);
                        for (uint32_t src = 0; src < count; ++src) {
                            if (src == rank) continue;
                            const auto offset = (src - (src > rank)) * send.size();
                            CHECK(!std::memcmp(&peers[offset], &recv[src * send.size()],
                                               send.size() * sizeof(ScoredPair)));
                        }
                    }
                    for (uint32_t row = 0; row < rows; ++row) {
                        for (uint32_t src = 0; src < count; ++src) {
                            const auto index = src * rows + row;
                            CHECK(recv_lse[index] == lse[src][row]);
                            CHECK(!std::memcmp(&recv[index * k], local[src][row].data(), k * sizeof(ScoredPair)));
                        }
                        ShardedTopkLse out;
                        CHECK(merge_sharded_topk_lse(recv.data(), recv_lse.data(), count, k,
                                                     target, out, rows, row));
                        const auto& ref = full[row];
                        const double log_z = reference_lse(ref);
                        CHECK(out.size == k && out.max_logit == ref.front().score);
                        CHECK(out.pairs[0].global_id == ref.front().global_id);
                        CHECK(std::abs(out.lse - log_z) < 2.e-6);
                        CHECK(std::abs(out.sum_exp / std::exp(log_z - out.max_logit) - 1.) < 2.e-6);
                        double mass = 0.;
                        for (uint32_t i = 0; i < k; ++i) {
                            const double prob = std::exp(ref[i].score - log_z);
                            CHECK(out.pairs[i].global_id == ref[i].global_id && out.pairs[i].score == ref[i].score);
                            CHECK(std::abs(out.probabilities[i] - prob) < 2.e-6 * prob);
                            mass += prob;
                        }
                        CHECK(std::abs(out.tail_mass_bound - (1. - mass)) < 3.e-6);
                        CHECK(out.needs_full_vocab_fallback == (mass < target));
                        if (row < 2) CHECK(out.needs_full_vocab_fallback == (row == 1));
                    }
                }
            });
        }
    }
    std::puts("Top-K and LSE exchange passed for 1 to 4 ranks");
}

void test_sharded_topk_edges() {
    ShardedTopkLse out;
    ScoredPair pairs[]{{-INFINITY, 2}, {1000.f, 5}};
    float lse[]{-INFINITY, 1000.f};
    CHECK(merge_sharded_topk_lse(pairs, lse, 2, 1, 1.f, out));
    CHECK(out.pairs[0].global_id == 5 && out.probabilities[0] == 1 && !out.needs_full_vocab_fallback);
    CHECK(!merge_sharded_topk_lse(pairs, lse, 1, 1, 1.f, out));
    CHECK(out.needs_full_vocab_fallback && out.size == 0);
    CHECK(!merge_sharded_topk_lse(pairs, lse, 5, 1, 1.f, out));
    CHECK(!merge_sharded_topk_lse(pairs, lse, 2, 65, 1.f, out));
    CHECK(!merge_sharded_topk_lse(pairs, lse, 2, 1, NAN, out));
    CHECK(!merge_sharded_topk_lse(pairs, lse, 2, 1, 1.f, out, 1, 1));
    Config c{tp4, {}, 1, 4};
    c.shard_degree = 4;
    c.topk_stride = 65;
    Group g(c);
    ScoredPair src[65]{}, dst[4 * 65]{};
    float z[4]{};
    auto run = [&](uint32_t k, std::span<ScoredPair> result, std::span<float> logs) {
        return g.ranks[0].hdlab_comm_allgather_topk_lse(
            {epoch, 0, 0, 1, k}, {src, k}, {lse, 1}, result, logs, k, &g.seq(0), nullptr);
    };
    CHECK(!run(0, dst, z) && !run(65, dst, z));
    CHECK(!run(1, src, z) && !run(2, {dst, 7}, z) && !run(2, dst, {z, 3}));
    CHECK(!g.seq(0).collective_seq && !g.seq(0).error);
}

void test_topk_pairs() {
    constexpr ScoredPair sentinel{-9.f, UINT32_MAX};
    Group g(exchanges(32, 519, 0, 0));
    uint64_t seq = 0;
    const auto check = [&](uint32_t rows, uint32_t k, uint32_t n, uint32_t m) {
        const Collective op{epoch, seq++, 41, rows, k};
        const uint32_t counts[]{n, m};
        std::vector<ScoredPair> send[2], recv[2];
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t row = 0; row < rows; ++row) {
                for (uint32_t j = 0; j < counts[r]; ++j) {
                    // Every run crosses ranks, including ties at the cutoff.
                    const float score = j ? 1.0f - float(j / 4) * 0x1p-22f : INFINITY;
                    send[r].push_back({score, (row * k + j) * 2 + 1 - r});
                }
            }
            recv[r].resize(rows * k + 1, sentinel);
        }
        const auto original = std::array{send[0], send[1]};
        uint64_t received[]{UINT64_MAX, UINT64_MAX};
        g.parallel([&](uint32_t r) {
            CHECK(g.ranks[r].hdlab_comm_exchange_topk_pairs(
                op, send[r], recv[r], &received[r], &g.seq(r), nullptr));
        });
        for (uint32_t r = 0; r < 2; ++r) {
            const auto& peer = original[1 - r];
            CHECK(received[r] == peer.size() && g.seq(r).collective_seq == seq);
            if (!peer.empty()) {
                CHECK(!std::memcmp(peer.data(), recv[r].data(), peer.size() * sizeof(ScoredPair)));
                CHECK(!std::memcmp(peer.data(), g.bank(r, op.collective_seq),
                                   peer.size() * sizeof(ScoredPair)));
            }
            for (size_t i = peer.size(); i < recv[r].size(); ++i)
                CHECK(!std::memcmp(&sentinel, &recv[r][i], sizeof(sentinel)));
        }
        for (uint32_t row = 0; row < rows; ++row) {
            std::vector<ScoredPair> gold;
            for (uint32_t r = 0; r < 2; ++r) {
                const auto first = original[r].begin() + row * counts[r];
                gold.insert(gold.end(), first, first + counts[r]);
            }
            std::sort(gold.begin(), gold.end(), [](ScoredPair a, ScoredPair b) {
                return a.score == b.score ? a.global_id < b.global_id : a.score > b.score;
            });
            gold.resize(std::min<size_t>(k, gold.size()));
            for (uint32_t r = 0; r < 2; ++r) {
                std::vector<ScoredPair> merged(k + 1, sentinel);
                const auto a = counts[r], b = counts[1 - r];
                CHECK(merge_topk_pairs(a ? send[r].data() + row * a : nullptr, a,
                                       b ? recv[r].data() + row * b : nullptr, b,
                                       merged.data(), k) == gold.size());
                for (size_t j = 0; j < gold.size(); ++j)
                    CHECK(!std::memcmp(&merged[j], &gold[j], sizeof(ScoredPair)));
                CHECK(merged[gold.size()].global_id == UINT32_MAX);
            }
        }
    };
    check(32, 512, 512, 512);
    check(32, 519, 519, 517);
    check(3, 7, 0, 6);
    check(3, 7, 3, 0);
    check(1, 1, 0, 0);
    check(2, 17, 2, 3);
    const ScoredPair a{-0.f, UINT32_MAX}, b{0.f, 1};
    ScoredPair out[2]{};
    CHECK(merge_topk_pairs(&a, 1, &b, 1, out, 0) == 0);
    CHECK(merge_topk_pairs(&a, 1, &b, 1, out, 2) == 2);
    CHECK(out[0].global_id == 1 && out[1].global_id == UINT32_MAX);
    std::puts("pairs: exact wire bytes, ties, empty lists and general counts passed");
}

template<class T> void check_heads(uint32_t rows, uint32_t heads, uint32_t dim) {
    constexpr bool bf = std::is_same_v<T, uint16_t>;
    constexpr auto type = bf ? PartialType::Bf16 : PartialType::Float32;
    const auto widen = [](T v) {
        if constexpr (bf) return detail::widen(v);
        else return v;
    };
    Group g(exchanges(rows, 0, heads, dim));
    const size_t count = size_t(rows) * heads / 2;
    const Collective op{epoch, 0, 53, rows, dim};
    std::vector<T> values[2], peer[2];
    std::vector<float> lse[2], peer_lse[2];
    for (uint32_t r = 0; r < 2; ++r) {
        for (size_t h = 0; h < 2 * count; ++h) {
            // One empty side, both empty, near-equal large logs and an extreme gap.
            const float logs[][2]{{-INFINITY, -9}, {19, -INFINITY}, {-INFINITY, -INFINITY},
                                  {10000, 9999.5f}, {-10000, 10000}, {0.1f, -0.2f}};
            const float z = logs[h % 6][r];
            lse[r].push_back(z);
            for (uint32_t j = 0; j < dim; ++j) {
                const float value = std::isfinite(z)
                    ? float((h * 79 + j * 13) % 1021 + 1) / (r ? -17.f : 23.f) : 0.f;
                if constexpr (bf)
                    values[r].push_back(std::bit_cast<uint32_t>(reference_bf16(value)) >> 16);
                else
                    values[r].push_back(value);
            }
        }
        peer[r].resize(count * dim + 1, T(73));
        peer_lse[r].resize(count + 1, -77.f);
    }
    g.parallel([&](uint32_t r) {
        const HeadPartials x{heads, type, values[r].data(), lse[r].data(),
                             peer[r].data(), peer_lse[r].data()};
        CHECK(g.ranks[r].hdlab_comm_exchange_head_partials_lse(op, x, &g.seq(r), nullptr));
    });
    for (uint32_t r = 0; r < 2; ++r) {
        CHECK(peer[r].back() == T(73) && peer_lse[r].back() == -77.f);
        const auto* bank = g.bank(r, 0);
        const auto lse_bytes = count * sizeof(float), value_bytes = count * dim * sizeof(T);
        CHECK(!std::memcmp(bank, peer_lse[r].data(), lse_bytes));
        CHECK(!std::memcmp(bank + lse_bytes, peer[r].data(), value_bytes));
        for (size_t i = lse_bytes + value_bytes; i < 2 * g.layout.stride; ++i)
            CHECK(bank[i] == 0x5a);
        for (size_t h = 0; h < count; ++h) {
            const auto full = h / (heads / 2) * heads + r * (heads / 2) + h % (heads / 2);
            const auto self = lse[r][full], remote = peer_lse[r][h];
            CHECK(remote == lse[1 - r][full]);
            const auto weights = head_weights(self, remote);
            for (uint32_t j = 0; j < dim; ++j) {
                const auto idx = full * dim + j;
                CHECK(peer[r][h * dim + j] == values[1 - r][idx]);
                const float a = widen(values[r][idx]), b = widen(peer[r][h * dim + j]);
                const float merged = bf ? weights.merge_bf16(values[r][idx], peer[r][h * dim + j])
                                        : weights.merge(a, b);
                CHECK(std::isfinite(merged));
                if (!std::isfinite(self) && !std::isfinite(remote)) CHECK(merged == 0);
                else if (!std::isfinite(self)) CHECK(merged == b);
                else if (!std::isfinite(remote)) CHECK(merged == a);
                else {
                    const double alpha = 1. / (1. + std::exp(double(remote) - self));
                    const double gold = alpha * a + (1. - alpha) * b;
                    CHECK(std::abs(merged - gold) <= 2.e-6 * (1 + std::abs(a) + std::abs(b)));
                }
            }
        }
    }
}

void test_head_partials_lse() {
    for (auto dim : {1u, 5u, 256u, 512u}) {
        const auto rows = dim < 256 ? 3 : 32;
        const auto heads = dim < 256 ? 6 : 64;
        check_heads<uint16_t>(rows, heads, dim);
        check_heads<float>(rows, heads, dim);
    }
    CHECK(head_weights(-INFINITY, -INFINITY).merge(NAN, NAN) == 0);
    CHECK(head_weights(-INFINITY, 0).merge(NAN, -7) == -7);
    CHECK(head_weights(0, -INFINITY).merge(9, NAN) == 9);
    std::puts("heads: BF16 and FP32 half transfers, stable LSE, empty sides and zero NaNs passed");
}

void test_exchange_sequences() {
    Group g(exchanges(1, 2, 2, 1));
    constexpr uint64_t steps = 257;
    for (uint64_t round = 0; round < 3; ++round) {
        const uint64_t first = round ? (1ull << 34) + round : 0;
        for (uint32_t r = 0; r < 2; ++r)
            CHECK(initialize_rank(g.c, g.buffers[r], epoch + round, first));
        g.parallel([&](uint32_t r) {
            auto& rank = g.ranks[r];
            auto& seq = g.seq(r);
            for (uint64_t i = 0; i < steps; ++i) {
                const uint64_t s = first + i;
                const Collective op{epoch + round, s, 62, 1, 1};
                const float v = float(round * steps + i);
                if ((i + r) % 5 == 0) std::this_thread::yield();
                switch (i % 3) {
                case 0: {
                    const ScoredPair x{v, r};
                    ScoredPair y{-1, 7};
                    uint64_t n = 99;
                    const bool empty = (i + r) % 4 == 0;
                    const bool peer_empty = (i + 1 - r) % 4 == 0;
                    CHECK(rank.hdlab_comm_exchange_topk_pairs(
                        op, {&x, empty ? 0u : 1u}, {&y, peer_empty ? 0u : 1u}, &n, &seq, nullptr));
                    if (peer_empty) CHECK(!n && y.score == -1 && y.global_id == 7);
                    else CHECK(n == 1 && y.score == v && y.global_id == 1 - r);
                    break;
                }
                case 1: {
                    float x[]{v + 2 * r, v + 2 * r + 1}, log[]{-v, v}, y = -1, z = -1;
                    CHECK(rank.hdlab_comm_exchange_head_partials_lse(
                        op, {2, PartialType::Float32, x, log, &y, &z}, &seq, nullptr));
                    CHECK(y == v + 2 - r && z == log[r]);
                    break;
                }
                default: {
                    float x = float(i % 100) + r;
                    CHECK(rank.enqueue(op, &x, &seq, nullptr));
                    CHECK(x == 2 * (i % 100) + 1);
                }
                }
                CHECK(seq.collective_seq == s + 1 && g.header(r).bank == (s & 1));
                CHECK(seq.ready[s & 1] == s + 1 && seq.done[s & 1] == s + 1);
            }
        });
        for (uint32_t r = 0; r < 2; ++r)
            CHECK(!g.seq(r).error && g.seq(r).group_epoch == epoch + round);
    }
    std::puts("exchange sequencing: three epochs, alternating banks and mixed reductions passed");
}

void test_exchange_reject() {
    const Collective op{epoch, 0, 70, 1, 2};
    auto c = exchanges(1, 2, 4, 2);
    Group g(c);
    auto& rank = g.ranks[0];
    auto* seq = &g.seq(0);
    ScoredPair pairs[3]{}, recv[2]{};
    uint64_t n = 0;
    CHECK(!rank.hdlab_comm_exchange_topk_pairs(op, pairs, recv, &n, seq, nullptr));
    CHECK(!rank.hdlab_comm_exchange_topk_pairs(op, recv, recv, &n, seq, nullptr));
    CHECK(!rank.hdlab_comm_exchange_topk_pairs(op, {}, recv, nullptr, seq, nullptr));
    CHECK(!rank.hdlab_comm_exchange_topk_pairs(op, {}, recv, &n, &g.seq(1), nullptr));
    CHECK(!rank.hdlab_comm_exchange_topk_pairs(op, {}, recv, &seq->done[0], seq, nullptr));
    float x[8]{}, z[4]{}, y[4]{}, w[2]{};
    HeadPartials args{4, PartialType::Float32, x, z, y, w};
    for (unsigned i = 0; i < 7; ++i) {
        auto bad = args;
        switch (i) {
        case 0: bad.heads = 3; break;
        case 1: bad.heads = 6; break;
        case 2: bad.type = static_cast<PartialType>(99); break;
        case 3: bad.lse = nullptr; break;
        case 4: bad.peer_lse = z; break;
        case 5: bad.peer_partials = g.buffers[1].data; break;
        case 6: bad.partials = reinterpret_cast<char*>(x) + 1; break;
        }
        CHECK(!rank.hdlab_comm_exchange_head_partials_lse(op, bad, seq, nullptr));
    }
    for (const auto shape : {Collective{epoch, 0, 70, 0, 1}, Collective{epoch, 0, 70, 2, 1},
                             Collective{epoch, 0, 70, 1, 0}, Collective{epoch, 0, 70, 1, 3}}) {
        CHECK(!rank.hdlab_comm_exchange_head_partials_lse(shape, args, seq, nullptr));
        CHECK(!rank.hdlab_comm_exchange_topk_pairs(shape, {}, recv, &n, seq, nullptr));
    }
    CHECK(!seq->error && !seq->collective_seq && !g.offer(0, 0));

    // Both ranks must reject before either writes the other rank's bank.
    for (unsigned change = 0; change < 5; ++change) {
        Group mismatch(c);
        mismatch.parallel([&](uint32_t r) {
            auto& t = mismatch.ranks[r];
            auto* device = &mismatch.seq(r);
            float dst[4]{-1}, log[2]{-1};
            ScoredPair result[2]{{-1, 8}};
            uint64_t received = 17;
            if (change == 0 || (change == 1 && r)) {
                CHECK(!t.hdlab_comm_exchange_topk_pairs(
                    op, {pairs, 2}, {result, 2 - r}, &received, device, nullptr));
            } else if (change == 2 && r) {
                CHECK(!t.enqueue(op, dst, device, nullptr));
            } else {
                auto heads = args;
                heads.peer_partials = dst;
                heads.peer_lse = log;
                if (change == 3 && r) heads.type = PartialType::Bf16;
                if (change == 4 && r) heads.heads = 2;
                CHECK(!t.hdlab_comm_exchange_head_partials_lse(op, heads, device, nullptr));
            }
            CHECK(received == 17 && result[0].score == -1 && dst[0] == -1 && log[0] == -1);
        });
        for (uint32_t r = 0; r < 2; ++r) {
            CHECK(mismatch.seq(r).error && !mismatch.seq(r).collective_seq);
            CHECK(!mismatch.seq(r).ready[0] && !mismatch.seq(r).done[0]);
            for (size_t j = 0; j < 2 * mismatch.layout.stride; ++j)
                CHECK(mismatch.bank(r, 0)[j] == 0x5a);
        }
    }

    c.polls = 8;
    for (uint64_t s : {2, 3}) {
        Group stalled(c, s);
        stalled.ack_to_zero(1, s & 1) = 0;
        const Collective next{epoch, s, 70, 1, 2};
        CHECK(!stalled.ranks[0].hdlab_comm_exchange_topk_pairs(
            next, {pairs, 2}, recv, &n, &stalled.seq(0), nullptr));
        CHECK(stalled.seq(0).error && stalled.seq(1).error);
        CHECK(!stalled.offer(0, s) && stalled.seq(0).collective_seq == s);
    }
    std::puts("exchange rejection: bounds, aliasing, peer capacity, path, shape and stale banks passed");
}

// Simulate a peer with no usable remote flags. Only local arrivals can
// advance this rank. Check the reciprocal posted flags at every phase.
void test_local_polling() {
    Config c{tp2, lossless, 64, 1, 8};
    if (!c.local_mailbox) return;
    Group g(c, 3);
    detail::Batch b{};
    b.slots[0] = &g.header(0);
    b.slots[1] = &g.header(1);
    b.op = {epoch, 3, 9, 64, 1, true};
    b.stride = g.layout.stride;
    b.count = 2;
    b.polls = c.polls;
    b.mode = lossless;
    b.path = Path::SplitFloat;
    b.local_mailbox = true;
    auto& local = g.header(0).mail;
    auto& peer = g.header(1).mail;
    auto& in = local.from(0, 1);
    auto& out = peer.from(1, 0);
    g.seq(1).ready[1] = g.seq(1).done[1] = UINT64_MAX;
    in.ticket = detail::pack_ticket(b, 1);
    in.offer = 4;
    CHECK(detail::begin(b) && out.offer == 4);
    in.ready = 4;
    CHECK(detail::barrier(b, detail::Phase::Ready) && out.ready == 4);
    local.sums = 4;
    CHECK(detail::barrier(b, detail::Phase::Sums) && peer.sums == 4);
    // Missing Done must trigger a permanent group fence.
    CHECK(!detail::barrier(b, detail::Phase::Done) && out.done[1] == 4);
    CHECK(g.seq(0).error && g.seq(1).error);
    in.done[1] = 4;
    CHECK(!detail::barrier(b, detail::Phase::Done));
}

void test_fencing() {
    const Collective op{epoch, 0, 21, 4, 65, true};
    for (int change = 0; change < 8; ++change) {
        Group g({tp2, lossless, 8, 128}, 0, change == 6 ? direct : Tp2Mode::Unset);
        Ops ops;
        ops.fill(op);
        switch (change) {
        case 0: ++ops[1].op_id; break;
        case 1: --ops[1].rows; break;
        case 2: --ops[1].columns; break;
        case 3: ++ops[1].group_epoch; break;
        case 4: ++ops[1].collective_seq; break;
        case 5: ops[1].prefill = false; break;
        case 7: ops[1].precision = CollectivePrecision::FullFloat; break;
        }
        auto data = inputs(op, 2);
        const auto old = data;
        g.run(data, ops, false);
        CHECK(old == data);
        for (uint32_t r = 0; r < g.n; ++r)
            CHECK(g.seq(r).error && !g.seq(r).collective_seq && !g.seq(r).ready[0]);
    }
    for (uint64_t first : {0, 2, 3}) {
        Group g({tp4, {}, 4, 65, 8}, first);
        auto current = op;
        current.collective_seq = first;
        if (first == 2) g.ack_to_zero(3, 0) = 0; // stalled reader of bank zero
        if (first == 3) g.ack_to_zero(2, 1) = 4; // future acknowledgement
        auto data = inputs(op, 4);
        const auto old = data;
        CHECK(!g.ranks[0].enqueue(current, data[0].data(), g.buffers[0].sequence(), nullptr));
        for (uint32_t r = 0; r < 4; ++r) {
            CHECK(g.seq(r).error && g.seq(r).collective_seq == first);
            CHECK(!g.seq(r).ready[first & 1]);
            if (first) CHECK(!g.offer(r, first));
        }
        Ops ops;
        ops.fill(current);
        g.run(data, ops, false); // a late arrival cannot revive the group
        CHECK(old == data);
    }
    // All peers agree on the operation, then stall before publishing ready.
    Group stalled({tp4, {}, 4, 65, 8});
    for (uint32_t r = 1; r < 4; ++r) {
        const auto path = transfer_path_for(stalled.c, op);
        if (stalled.c.local_mailbox) {
            detail::Batch b{};
            b.op = op;
            b.path = path;
            b.count = stalled.n;
            b.stride = stalled.layout.stride;
            auto& box = stalled.header(0).mail.from(0, r);
            box.ticket = detail::pack_ticket(b, r);
            box.offer = 1;
            continue;
        }
        auto& t = stalled.header(r).tickets[0];
        t.op = op;
        t.path = path;
        t.rank = r;
        t.count = stalled.n;
        t.stride = stalled.layout.stride;
        t.offer = 1;
    }
    auto pending = inputs(op, 4);
    const auto before = pending;
    CHECK(!stalled.ranks[0].enqueue(op, pending[0].data(), &stalled.seq(0), nullptr));
    CHECK(pending == before && stalled.seq(0).ready[0] == 1);
    for (uint32_t r = 0; r < 4; ++r)
        CHECK(stalled.seq(r).error && !stalled.seq(r).done[0]);

    Group limit({tp2, direct, 4, 65}, UINT64_MAX - 1);
    compare(limit, {epoch, UINT64_MAX - 1, 7, 4, 65}, Path::Bf16);
    auto data = inputs(op, 2);
    Ops ops;
    ops.fill({epoch, UINT64_MAX, 8, 4, 65});
    limit.run(data, ops, false);
    CHECK(limit.seq(0).collective_seq == UINT64_MAX && limit.seq(1).error);
    Group invalid({tp4, {}, 4, 65});
    data = inputs(op, 4);
    data[3][15] = std::numeric_limits<float>::quiet_NaN();
    ops.fill(op);
    invalid.run(data, ops, false);
    for (uint32_t r = 0; r < 4; ++r) CHECK(invalid.seq(r).error && !invalid.seq(r).done[0]);
    std::puts("fencing: operation mismatch, bounded timeout, stale banks, wrap and NaN passed");
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4) {
        CHECK(bf16_staged_min_rows == std::strtoul(argv[1], nullptr, 10));
        CHECK(Config{}.peer_push == (argv[2][0] == '1'));
        CHECK(Config{}.local_mailbox == (argv[3][0] == '1'));
    }
    test_adaptive_probe();
    test_selector();
    test_transfers();
    test_ring_reuse();
    test_slices();
    test_transfer_errors();
    test_fused_ring();
    test_push();
    test_compressed_gather();
    test_compressed_edges();
    test_probe();
    test_planning();
    test_reject();
    test_codec();
    test_relative_gather();
    test_precision_and_allgather();
    test_replicas();
    test_row_ownership();
    test_back_to_back();
    test_exchange_plan();
    test_topk_pairs();
    test_sharded_topk_lse();
    test_sharded_topk_edges();
    test_head_partials_lse();
    test_exchange_sequences();
    test_exchange_reject();
    test_local_polling();
    test_fencing();
    std::puts("comm host tests passed");
}
