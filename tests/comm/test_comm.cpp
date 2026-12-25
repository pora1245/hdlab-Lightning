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
    CHECK(layout.stride == 64 * 128 * 2 && layout.bytes == sizeof(detail::Header) + 2 * layout.stride);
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
    std::vector<Unit> storage[max_ranks];
    RankBuffers buffers[max_ranks]{};
    Transport ranks[max_ranks];

    explicit Group(Config config, uint64_t first = 0, Tp2Mode other = Tp2Mode::Unset)
        : c(config), n(static_cast<uint32_t>(config.topology)), table(inventory(n)) {
        CHECK(plan_collective(c, layout) && layout.bytes % sizeof(Unit) == 0);
        MockPeers mock;
        CHECK(enable_peers(table, mock) == ProbeStatus::Ok);
        for (uint32_t r = 0; r < n; ++r) {
            auto& mem = storage[r];
            mem.resize(layout.bytes / sizeof(Unit) + 2);
            std::memset(mem.data(), 0x5a, mem.size() * sizeof(Unit));
            buffers[r] = {mem.data() + 1, layout.bytes};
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
        }
    }

    detail::Header& header(uint32_t r) { return *static_cast<detail::Header*>(buffers[r].data); }
    DeviceSequence& seq(uint32_t r) { return header(r).seq; }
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
    CHECK(!seq->collective_seq && !seq->error && !g.header(0).tickets[0].offer);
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
        CHECK(header.tickets[bank].offer == seq.ready[bank]);
        CHECK((header.tickets[bank].sums == seq.ready[bank]) == (path == Path::SplitFloat));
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
                auto& ticket = g.header(r).tickets[seq & 1];
                CHECK(ticket.path == (offset ? Path::AllGatherStaged : Path::AllGather));
                CHECK(ticket.op.collective_seq == seq && g.seq(r).done[seq & 1] == seq + 1);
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
            compare(g, {epoch, 1, 2, 3, 65, false, CollectivePrecision::Bf16}, Path::Bf16);
            compare(g, {epoch, 2, 3, 3, 65, false, CollectivePrecision::BlockInt8}, Path::BlockInt8);
            c.max_rows = 9;
            Group staged(c);
            compare(staged, {epoch, 0, 1, bf16_staged_min_rows - 1, 65, true, CollectivePrecision::Bf16},
                    Path::Bf16);
            compare(staged, {epoch, 1, 2, bf16_staged_min_rows, 65, false, CollectivePrecision::Bf16},
                    Path::Bf16Staged);
            compare(staged, {epoch, 2, 3, 8, 65, false, CollectivePrecision::Bf16}, Path::Bf16Staged);
            compare(staged, {epoch, 3, 4, 9, 65, true, CollectivePrecision::Bf16}, Path::Bf16Staged);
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
    CHECK(layout.stride == 128 * 1024 && layout.bytes == sizeof(detail::Header) + 2 * layout.stride);
    CHECK(plan_collective(exchanges(32, 512, 64, 512), layout));
    CHECK(layout.stride == 32 * 32 * (512 + 1) * sizeof(float));
    CHECK(layout.bytes == sizeof(detail::Header) + 2 * layout.stride);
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
        if (topology == tp2) CHECK(!g.seq(0).collective_seq && !g.header(0).tickets[0].offer);
    }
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
    CHECK(!seq->error && !seq->collective_seq && !g.header(0).tickets[0].offer);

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
        stalled.seq(1).done[s & 1] = 0;
        const Collective next{epoch, s, 70, 1, 2};
        CHECK(!stalled.ranks[0].hdlab_comm_exchange_topk_pairs(
            next, {pairs, 2}, recv, &n, &stalled.seq(0), nullptr));
        CHECK(stalled.seq(0).error && stalled.seq(1).error);
        CHECK(!stalled.header(0).tickets[s & 1].offer && stalled.seq(0).collective_seq == s);
    }
    std::puts("exchange rejection: bounds, aliasing, peer capacity, path, shape and stale banks passed");
}

void test_fencing() {
    const Collective op{epoch, 0, 21, 4, 65, true};
    for (int change = 0; change < 7; ++change) {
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
        if (first == 2) g.seq(3).done[0] = 0; // stalled reader of bank zero
        if (first == 3) g.seq(2).done[1] = 4; // future acknowledgement
        auto data = inputs(op, 4);
        const auto old = data;
        CHECK(!g.ranks[0].enqueue(current, data[0].data(), g.buffers[0].sequence(), nullptr));
        for (uint32_t r = 0; r < 4; ++r) {
            CHECK(g.seq(r).error && g.seq(r).collective_seq == first);
            CHECK(!g.seq(r).ready[first & 1]);
            if (first) CHECK(!g.header(r).tickets[first & 1].offer);
        }
        Ops ops;
        ops.fill(current);
        g.run(data, ops, false); // a late arrival cannot revive the group
        CHECK(old == data);
    }
    // All peers agree on the operation, then stall before publishing ready.
    Group stalled({tp4, {}, 4, 65, 8});
    for (uint32_t r = 1; r < 4; ++r) {
        auto& t = stalled.header(r).tickets[0];
        t.op = op;
        t.path = Path::BlockInt8;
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

int main() {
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
    test_head_partials_lse();
    test_exchange_sequences();
    test_exchange_reject();
    test_fencing();
    std::puts("comm host tests passed");
}
