#pragma once

#include "core/sampling_ops.hpp"

struct SamplingExtreme {
    float logits[3];
    unsigned vocab;
    float temperature;
    float penalty;

    hdlab::SamplingParams params() const {
        hdlab::SamplingParams p{};
        p.temperature = temperature;
        p.repetition_penalty = penalty;
        p.logprobs_requested = true;
        p.logprobs_k = 2;
        return p;
    }
};

// Token 0 has all the mass. Greedy still reports the runner-up at -FLT_MAX.
constexpr SamplingExtreme sampling_extremes[] = {
    {{10, 0}, 2, 1e-38f, 1},
    {{10, 0, -5}, 3, 1e-38f, 1},
    {{10, 0}, 2, 1, 1e-38f},
    {{10, 0}, 2, 0, 1e-38f},
    {{0, -10}, 2, 1, 1e38f},
    {{0, -10}, 2, 0, 1e38f},
    {{3e38f, -3e38f}, 2, 0, 1},
};
