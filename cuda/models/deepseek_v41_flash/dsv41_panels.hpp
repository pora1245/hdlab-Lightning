#pragma once
#include "dsv41_driver.hpp"
namespace hdlab::dsv41 {
// A logical prefill can span several physical panels. Retire each request
// once, keeping only its final draw. Prefix state advances in input order.
template<class Run>
void prefill_panels(std::span<const Request> requests, unsigned limit, std::span<Output> out, Run run) {
    std::vector<Request> panel;
    unsigned used = 0, first = 0;
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto &q = requests[i];
        unsigned offset = 0;
        while (offset < q.input.size()) {
            unsigned count = std::min(limit-used, unsigned(q.input.size())-offset);
            auto part = q;
            part.input = q.input.subspan(offset,count);
            part.reset = q.reset && !offset;
            part.active_rows = std::min(count,q.active_rows-std::min(offset,q.active_rows));
            const auto rest=q.input.subspan(offset+count);
            part.next_input=rest.first(std::min<size_t>(limit,rest.size()));
            panel.push_back(part);
            used += count;
            offset += count;
            if (used == limit || i+1 == requests.size()) {
                auto draws = run(panel);
                for (unsigned j = 0; j < draws.size(); ++j) out[first+j] = std::move(draws[j]);
                panel.clear();
                first = i + (offset == q.input.size());
                used = 0;
            }
        }
    }
}

// Exact tree fallback. Each frontier advances only the path selected by
// target draws. Siblings never enter the target KV or sampling history.
template<class Parent, class Run>
void verify_tree(std::span<const Request> requests, std::span<Output> out, Parent parent, Run run) {
    std::vector<unsigned> live, node(requests.size());
    for (unsigned i = 0; i < requests.size(); ++i) live.push_back(i);
    for (unsigned depth = 0; !live.empty(); ++depth) {
        std::vector<Request> frontier;
        for (auto i : live) {
            auto q = requests[i];
            q.input = q.input.subspan(node[i],1);
            q.active_rows = 1;
            if (q.sampling.temperature > 0) q.sampling.offset += depth;
            frontier.push_back(q);
        }
        auto draws = run(frontier);
        std::vector<unsigned> next;
        for (unsigned b = 0; b < live.size(); ++b) {
            unsigned i = live[b];
            auto &q = requests[i];
            out[i].tokens.push_back(draws[b].token);
            out[i].scores[depth] = draws[b].scores[0];
            out[i].matched = depth;
            for (unsigned j = node[i]+1; j < std::min(q.active_rows,unsigned(q.input.size())); ++j)
                if (parent(i,j) == node[i] && q.input[j] == draws[b].token) {
                    node[i] = j;
                    next.push_back(i);
                    break;
                }
        }
        live.swap(next);
    }
}
} // namespace hdlab::dsv41
