// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Replays recorded requests on the NPU engine and writes the head scores.
//
//   d1o_engine_run MODEL_DIR XCLBIN_DIR IN.jsonl OUT.jsonl [--iters N] [--single] [--limit N]
//
// IN.jsonl, one request per line: {"id", "prefix": raw float32 file of P x 1024 ("" for none), "P",
// "questions": [{"ids", "markers", "qtype"}]}. OUT.jsonl: {"id", "logits": [[score per marker] per question], "ms"}
// (ms: the fastest of the iterations). --single scores one question per call instead of the whole request.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "models/d1o/d1o_npu.hpp"

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL_DIR XCLBIN_DIR IN.jsonl OUT.jsonl [--iters N] [--single] [--limit N]\n", argv[0]);
        return 2;
    }
    int iters = 1, limit = 1 << 30;
    bool single = false;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]);
        else if (a == "--single") single = true;
    }
    xrt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    d1o_npu engine(argv[1], argv[2], &npu);
    std::ifstream in(argv[3]);
    std::ofstream out(argv[4]);
    std::string line;
    int n = 0;
    while (n < limit && std::getline(in, line)) {
        const auto r = nlohmann::json::parse(line);
        const int P = r.value("P", 0);
        std::vector<float> prefix((size_t)P * engine.hidden_size());
        if (P > 0) {
            std::ifstream pf(r["prefix"].get<std::string>(), std::ios::binary);
            if (!pf.read((char*)prefix.data(), (std::streamsize)(prefix.size() * sizeof(float)))) {
                std::fprintf(stderr, "%s: cannot read the prefix\n", r["id"].get<std::string>().c_str());
                return 1;
            }
        }
        std::vector<d1o_question> qs;
        for (const auto& q : r["questions"]) qs.push_back({q["ids"].get<std::vector<int>>(), q["markers"].get<std::vector<int>>(), q["qtype"].get<int>()});
        std::vector<std::vector<float>> logits;
        double best = 1e30;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            if (single) {
                logits.clear();
                for (const auto& q : qs) logits.push_back(engine.score(prefix.data(), P, {q})[0]);
            } else {
                logits = engine.score(prefix.data(), P, qs);
            }
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (std::getenv("D1O_RIG_ALL"))   // every iteration's first scores (a repeatability check)
                std::fprintf(stderr, "[rig] %s it %d: %.7f %.7f\n", r["id"].get<std::string>().c_str(), it, logits[0][0],
                             logits[0].size() > 1 ? logits[0][1] : 0.f);
        }
        out << nlohmann::json{{"id", r["id"]}, {"logits", logits}, {"ms", best}}.dump() << "\n";
        out.flush();
        size_t tokens = 0;
        for (const auto& q : qs) tokens += q.ids.size();
        std::fprintf(stderr, "%s: P %d, %zu questions, %zu tokens, %.2f ms\n", r["id"].get<std::string>().c_str(), P, qs.size(), tokens, best);
        ++n;
    }
    return 0;
}
