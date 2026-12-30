#include "core/green_context.hpp"
#include "check.hpp"

#include <array>
#include <limits>

using namespace hdlab;

namespace {
template<size_t N>
void check_plan(std::array<uint32_t, N> sms, uint32_t priority,
                std::array<uint32_t, N> workers, GreenContextConfig cfg = {true}) {
    std::array<int, N> ids{};
    for (size_t i = 0; i < N; ++i) ids[i] = static_cast<int>(N - i);
    const auto plan = GreenContextPlan::compute(ids, sms, cfg);
    CHECK(plan.ranks.size() == N && plan.priority_sms == priority);
    CHECK(plan.active == (priority != 0));
    for (size_t i = 0; i < N; ++i) {
        const auto& r = plan.ranks[i];
        CHECK(r.device_id == ids[i] && r.total_sms == sms[i]);
        CHECK(r.active == plan.active && r.priority_sms == priority && r.worker_sms == workers[i]);
        CHECK(r.priority_sms + r.worker_sms == sms[i]);
        if (r.active) CHECK(priority % cfg.sm_granularity == 0 && r.worker_sms >= cfg.min_worker_sms);
    }
}

void planner() {
    check_plan<4>({128, 126, 110, 108}, 32, {96, 94, 78, 76});
    check_plan<2>({128, 126}, 32, {96, 94});
    check_plan<2>({108, 108}, 32, {76, 76});
    check_plan<2>({108, 126}, 40, {68, 86}, {true, 0.f, 40});
    check_plan<2>({108, 126}, 40, {68, 86}, {true, 0.f, 47});
    check_plan<2>({108, 126}, 88, {20, 38}, {true, 0.f, UINT32_MAX, 8, 18});
    check_plan<1>({16}, 8, {8}, {true, 0.f, 1});
    check_plan<1>({12}, 0, {12});
    check_plan<2>({128, 12}, 0, {128, 12});
    check_plan<1>({12}, 4, {8}, {true, 0.28f, 0, 4, 4});
    check_plan<1>({108}, 0, {108}, {});
    check_plan<1>({108}, 0, {108}, {true, 0.5f, 0, 0});
    check_plan<1>({108}, 0, {108}, {true, 0.5f, 0, UINT32_MAX});
    for (float f : {-1.f, 0.f, 1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()})
        check_plan<1>({108}, 0, {108}, {true, f});
    const int ids[]{3, 4}, duplicate[]{3, 3}, negative[]{3, -1};
    const uint32_t counts[]{108, 126}, invalid[]{108, 0};
    CHECK(GreenContextPlan::compute(ids, counts, {true}).min_sm == 108);
    CHECK(GreenContextPlan::compute({}, {}, {true}).ranks.empty());
    CHECK(GreenContextPlan::compute(ids, {}, {true}).ranks.empty());
    CHECK(GreenContextPlan::compute(ids, invalid, {true}).ranks.empty());
    CHECK(GreenContextPlan::compute(duplicate, counts, {true}).ranks.empty());
    CHECK(GreenContextPlan::compute(negative, counts, {true}).ranks.empty());
}

struct Mock final : GreenContextLane::Driver {
    int ctx[2]{}, streams[4]{}, partitions{}, closed{}, freed{};
    bool partial{}, fail_green{}, fail_standard{}, fail_aux{};
    bool partition(const GreenContextRankSplit& s, void*& p, void*& w) override {
        CHECK(s.device_id == 3 && s.priority_sms == 32 && s.worker_sms == 76);
        ++partitions;
        p = &ctx[0];
        if (partial) return false;
        w = &ctx[1];
        return true;
    }
    void* stream(int id, void* context, int priority) override {
        const unsigned index = priority == 0;
        CHECK(id == 3 && (!context || context == &ctx[index]));
        if (index && (context ? fail_green : fail_standard)) return nullptr;
        unsigned slot = index + (streams[index] ? 2 : 0);
        if (slot == 3 && fail_aux) return nullptr;
        CHECK(!streams[slot]);
        streams[slot] = 1;
        return &streams[slot];
    }
    void destroy_stream(void* s) override {
        CHECK(s == &streams[0] || s == &streams[1] || s == &streams[2] || s == &streams[3]);
        CHECK(*static_cast<int*>(s) == 1);
        *static_cast<int*>(s) = 0;
        ++closed;
    }
    void destroy_context(void* c) override {
        CHECK(c == &ctx[0] || c == &ctx[1]);
        for (int live : streams) CHECK(!live);
        ++freed;
    }
};

void lifecycle() {
    Mock mock;
    const GreenContextRankSplit s{3, 108, 32, 76, true};
    {
        GreenContextLane lane;
        CHECK(!lane.init({3, 108, 32, 75, true}, &mock));
        CHECK(lane.init(s, &mock) && lane.active());
        CHECK(lane.priority_stream() == &mock.streams[0] && lane.worker_stream() == &mock.streams[1]);
        CHECK(lane.priority_aux_stream() == &mock.streams[2] && lane.worker_aux_stream() == &mock.streams[3]);
        lane.destroy();
        lane.destroy();
        CHECK(!lane.priority_aux_stream() && !lane.worker_aux_stream());
        CHECK(!lane.active() && !lane.priority_stream() && !lane.worker_stream());
        CHECK(mock.closed == 4 && mock.freed == 2);
        mock.fail_green = true;
        CHECK(lane.init(s, &mock) && !lane.active());
        CHECK(lane.priority_stream() && lane.worker_stream() && lane.priority_stream() != lane.worker_stream());
        CHECK(mock.closed == 5 && mock.freed == 4);
        mock.partial = true;
        CHECK(lane.init(s, &mock) && !lane.active());
        CHECK(mock.closed == 7 && mock.freed == 5);
        mock.fail_standard = true;
        CHECK(!lane.init(s, &mock));
        CHECK(!lane.priority_stream() && !lane.worker_stream() && !lane.active());
        CHECK(mock.closed == 10 && mock.freed == 6);
        mock.fail_standard = false;
        CHECK(lane.init({3, 108, 0, 108, false}, &mock) && !lane.active());
        CHECK(mock.partitions == 4);
    }
    CHECK(mock.closed == 12 && mock.freed == 6);
    Mock partial;
    partial.fail_aux = true;
    GreenContextLane lane;
    CHECK(lane.init(s, &partial) && !lane.active());
    CHECK(partial.closed == 3 && partial.freed == 2);
    CHECK(!lane.priority_aux_stream() && !lane.worker_aux_stream());
}
} // namespace

int main() {
    planner();
    lifecycle();
    std::puts("Green context planner and mock lifecycle passed");
}
