#include "models/deepseek_v41_flash/dsv41_driver.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <cstring>
using namespace hdlab::dsv41;
using namespace std;
using Clock = chrono::steady_clock;
void require(bool ok, const char *msg) {
    if (!ok)
        throw runtime_error(msg);
}
int main(int argc, char **argv) try {
    require(argc == 3 || (argc == 4 && string(argv[3]) == "--hybrid-first"),
            "usage: test_dsv41_stage2b checkpoint engram [--hybrid-first] < prompts");
    bool hybrid_first = argc == 4;
    for (auto [name, value] : {pair{"CUDA_VISIBLE_DEVICES", "1,2,3"}, pair{"CUDA_MODULE_LOADING", "EAGER"},
                               pair{"CUDA_DEVICE_ORDER", "PCI_BUS_ID"}})
        require(getenv(name) && string(getenv(name)) == value, "unsafe GPU environment");
    cout << unitbuf;
    vector<vector<int>> prompts;
    for (string line; getline(cin, line);) {
        istringstream in(line);
        vector<int> ids;
        for (int id; in >> id;)
            ids.push_back(id);
        require(!ids.empty(), "empty prompt");
        prompts.push_back(ids);
    }
    require(prompts.size() == 5, "four prompts and long-context filler required");
    Options opts{argv[1], argv[2], hybrid_first ? hdlab::TableMode::Hybrid : hdlab::TableMode::NvmeCache};
    opts.device_ids = {0, 1, 2};
    opts.debug_check_rank_determinism = true;
    auto start = Clock::now();
    Engine e(opts);
    cout << "load seconds=" << chrono::duration<double>(Clock::now() - start).count() << "\n";
    auto base = e.forward_raw(prompts[0], true, true);
    cout << (hybrid_first ? "hybrid" : "nvme-cache") << " top1=" << base.token
         << " rank bit_diff=0 layers=0..39\n";
    for (int i = 0; i < 4; i++) {
        auto ids = prompts[i];
        cout << "generated " << i;
        for (int j = 0; j < 64; j++) {
            auto y = e.forward_raw(ids, !j);
            cout << " " << y.token;
            if (y.token == 1)
                break;
            ids = {y.token};
        }
        cout << "\n";
        if ((i == 1 || i == 3) && ids.size() == 1 && ids[0] != 1) {
            cout << (i == 1 ? "generated math_continuation" : "generated code_continuation");
            for (int j = 0; j < (i == 1 ? 192 : 64); j++) {
                auto y = e.forward_raw(ids, false);
                cout << " " << y.token;
                if (y.token == 1)
                    break;
                ids = {y.token};
            }
            cout << "\n";
        }
    }
    auto sample = e.forward_raw(prompts[0], true, true, false, {.75f, .9f, 8, 17});
    auto again = e.forward_raw(prompts[0], true, false, false, {.75f, .9f, 8, 17});
    require(sample.token == again.token, "seeded sampling");
    cout << "sample top_k=8 top_p=.9 token=" << sample.token << "\n";
    auto unrestricted = e.forward_raw(prompts[0], true, false, false, {.75f, .95f, 0, 17});
    cout << "sample top_p=.95 token=" << unrestricted.token << "\n";
    auto context = [&](int n) {
        vector<int> ids{0};
        while (int(ids.size() + prompts[0].size()) <= n)
            ids.push_back(prompts[4][(ids.size() - 1) % prompts[4].size()]);
        ids.insert(ids.end(), prompts[0].begin() + 1, prompts[0].end());
        require(int(ids.size()) == n, "wrong context length");
        return ids;
    };
    for (int m : {1, 6, 16, 512, 2048}) {
        auto ids = m < 32 ? vector<int>(m, prompts[0][2]) : context(m);
        bool batch = m <= 16;
        auto forward = [&](bool reset, bool timing = false) {
            auto output = e.forward_raw(ids, reset, false, timing, {}, batch);
            if (batch) {
                require(int(output.tokens.size()) == m, "decode batch size");
                for (int token : output.tokens)
                    require(token == output.token, "identical decode histories diverged");
                ids = output.tokens;
            }
            return output;
        };
        forward(true);
        int reps = m < 32 ? 10 : 2;
        auto t = Clock::now();
        for (int i = 0; i < reps; i++)
            forward(false);
        double elapsed = chrono::duration<double>(Clock::now() - t).count();
        auto y = forward(false, true);
        cout << "M=" << m << " tok/s=" << m * reps / elapsed
             << " rank0 ms attention FITQ MXFP4 shared engram comm head";
        for (auto ms : y.milliseconds)
            cout << " " << ms;
        cout << "\n";
    }
    auto input = context(1536);
    auto one = e.forward_raw(input, true, true);
    Output chunks;
    for (int offset = 0; offset < 1536; offset += 512) {
        chunks = e.forward_raw(span(input).subspan(offset, 512), !offset, true);
        for (int i = 0; i < 40; i++)
            if (one.panels[offset / 512 * 40 + i] != chunks.panels[i]) {
                cout << "first residual mismatch panel=" << offset / 512 << " layer=" << i << "\n";
                break;
            }
    }
    double diff = 0, norm = 0;
    for (int i = 0; i < 129280; i++) {
        diff += pow(double(one.logits[i]) - chunks.logits[i], 2);
        norm += pow(double(one.logits[i]), 2);
    }
    cout << "1536 single=" << one.token << " chunked=" << chunks.token << " rel_l2=" << sqrt(diff / norm)
         << " rank bit_diff=0\n";
    start = Clock::now();
    e.placement(hybrid_first ? hdlab::TableMode::NvmeCache : hdlab::TableMode::Hybrid);
    cout << "table placement seconds=" << chrono::duration<double>(Clock::now() - start).count() << "\n";
    auto alternate = e.forward_raw(prompts[0], true, true);
    require(base.hashes == alternate.hashes &&
                !memcmp(base.logits.data(), alternate.logits.data(), 129280 * 4),
            "placement parity");
    cout << "hybrid vs nvme-cache hashes and final logits bit_diff=0\n";
    for (int n : {20480, 66000}) {
        auto ids = context(n);
        Output y;
        for (int p = 0; p < n; p += 2048) {
            y = e.forward_raw(span(ids).subspan(p, min(n - p, 2048)), !p);
            cout << "prefill " << min(p + 2048, n) << "/" << n << "\n";
        }
        cout << "generated " << n;
        for (int j = 0; j < 32; j++) {
            cout << " " << y.token;
            if (y.token == 1)
                break;
            y = e.forward_raw(span(&y.token, 1), false);
        }
        cout << "\n";
    }
    require(one.token == chunks.token && sqrt(diff / norm) < 5e-3, "chunk parity");
    cout << "Stage 2B passed\n";
} catch (const exception &e) {
    cerr << "error: " << e.what() << endl;
    return 1;
}
