// SPDX-License-Identifier: Apache-2.0
// GPU-only positive control. Do not register with CPU CTest.
#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace hdlab::dsv41;
namespace {
constexpr int subsequent=256, chunk=16384;
using Trace = std::vector<Output>;
Trace evaluate(Engine& engine, const std::vector<int>& prompt, int split, const Trace* teacher) {
    const int p=int(prompt.size())-1;
    for (int start=0; start<p;) {
        const int stop=std::min(start+chunk,start<split ? split : p);
        Request req{0,std::span(prompt).subspan(start,stop-start),{},!start,false,p};
        const int next=std::min(chunk,p-stop);
        if (!split && next) req.next_input=std::span(prompt).subspan(stop,next);
        auto out = engine.step(Phase::Prefill,{&req,1},false,false);
        if (out.size()!=1 || !out.front().tokens.empty()) throw std::runtime_error("prefill sampled");
        start=stop;
    }
    Trace rows;
    int id = prompt.back();
    for (int t=0; t<=subsequent; ++t) {
        Request req{0,{&id,1}};
        auto step = engine.step(Phase::Target,{&req,1},true,false);
        auto &out = step.front();
        if (out.logits.size()!=sample_vocab ||
            !std::all_of(out.logits.begin(),out.logits.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("missing or nonfinite full-vocab logits");
        if (out.token != std::max_element(out.logits.begin(),out.logits.end())-out.logits.begin())
            throw std::runtime_error("inconsistent greedy ID");
        id = teacher ? teacher->at(t).token : out.token;
        rows.emplace_back(std::move(out));
    }
    return rows;
}
void compare(const char* label, const Trace& a, const Trace& b) {
    uint64_t bits=0, tokens=0;
    double max_abs=0;
    for (size_t t=0; t<a.size(); ++t) {
        tokens += a[t].token != b.at(t).token;
        for (size_t j=0; j<a[t].logits.size(); ++j) {
            float x=a[t].logits[j], y=b[t].logits[j];
            if (!bits && std::bit_cast<uint32_t>(x)!=std::bit_cast<uint32_t>(y))
                std::cerr << label << " first_t=" << t << " step=" << t << " vocab_id=" << j << " a=" << x << " b=" << y << std::endl;
            bits += std::bit_cast<uint32_t>(x)!=std::bit_cast<uint32_t>(y);
            max_abs=std::max(max_abs,std::abs(double(x)-y));
        }
    }
    std::cout << label << " rows=" << a.size() << " vocab=" << sample_vocab << " bit_diff=" << bits
              << " max_abs=" << max_abs << " token_diff=" << tokens << std::endl;
    if (bits || tokens || max_abs) throw std::runtime_error("CED parity failed");
}
}
int main(int argc, char** argv) try {
    if (argc!=3) throw std::invalid_argument("checkpoint engram");
    if (setenv("HDLAB_FITQ20_DETERMINISTIC_MOE", "1", 1)) throw std::runtime_error("MoE mode");
    Options opt{argv[1],argv[2],hdlab::TableMode::Hybrid};
    opt.format=CheckpointFormat::Fitq20;
    opt.attn_mode=AttnModePolicy::Tp;
    opt.device_ids={0,1};
    for (const int n:{8192,32768}) {
        const int p=n-1;
        opt.rows=std::min(n,chunk);
        opt.context=n+512;
        opt.timetable_detail=true; // emit plan counters, no timing or graph capture for prefill
        // Standalone runs have no worker to register a timetable sink. Only the
        // host dispatch counters are needed, so do not create timing events.
        opt.timetable_events=false;
        timetable::sink = [](const char*,uint64_t,uint64_t,uint64_t,uint32_t,const char*) {};
        std::vector<int> ids(n);
        for (int i=0; i<n; ++i) ids[i]=512+(i*811+i/31)%32000;
        const auto split=CedPlan::make(p,{},CedMode::Exact,false).split;
        if (split != (n==8192 ? 5504 : 30080) || p-split != 2687) throw std::runtime_error("unexpected CED split");
        Trace ref;
        // Positive control compares the same token boundaries with each new
        // prefill transform disabled, including the original four Wo slices.
        auto pipeline = [](bool on) {
            for (auto name : {"HDLAB_DSV41_PREFILL_MHC_A8","HDLAB_DSV41_PREFILL_Q_ROPE",
                              "HDLAB_DSV41_SPLIT_INDEX","HDLAB_DSV41_MQA_PRUNE"})
                if (setenv(name,on ? "1" : "0",1)) throw std::runtime_error("pipeline flag");
            if (setenv("HDLAB_PREFILL_WO_COL_SLICES",on ? "2" : "4",1)) throw std::runtime_error("Wo flag");
        };
        pipeline(false);
        setenv("HDLAB_PREFILL_WO_Q8","0",1);
        setenv("HDLAB_PREFILL_MOE_SLOTS","0",1);
        {
            opt.ced_mode=CedMode::Off;
            Engine engine(opt);
            ref=evaluate(engine,ids,split,nullptr);
        }
        pipeline(true);
        setenv("HDLAB_PREFILL_WO_Q8","1",1);
        setenv("HDLAB_PREFILL_MOE_SLOTS","1",1);
        {
            Engine engine(opt);
            compare("off vs off",ref,evaluate(engine,ids,split,&ref));
        }
        {
            opt.ced_mode=CedMode::Exact;
            Engine engine(opt);
            compare(n==8192 ? "off/split vs exact 5504+2687" : "off/split vs exact 16384+13696+2687",
                    ref,evaluate(engine,ids,split,&ref));
            setenv("HDLAB_DSV41_CED_MERGE_TAIL","0",1);
            compare("exact kill switch",ref,evaluate(engine,ids,0,&ref));
            setenv("HDLAB_DSV41_CED_MERGE_TAIL","1",1);
            compare(n==8192 ? "exact merged 5504+2687" : "exact merged 16384+(13696+2687)",
                    ref,evaluate(engine,ids,0,&ref));
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
