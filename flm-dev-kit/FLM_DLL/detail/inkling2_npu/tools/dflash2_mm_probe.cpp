// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_mm_probe.cpp
/// \brief the drafter's NPU matrix products (npu_matmul) on the real bfp16 weights against a host fp64 reference
/// usage: dflash2_mm_probe DFLASH_PKG verify.xclbin [T] [iters]
///        qkv (layer 0, concatenated), o, gate+up, down, fc, and the five layers' K+V (concatenated), one matrix per run
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../inkling2_q4nx_file.hpp"
#include "speculate/dflash2_matmul.hpp"

using namespace inkling2_host;

static double ref_row(const uint8_t* w, int K, const float* x) {
    double s = 0;
    for (int b = 0; b < K / 8; b++) {
        const uint8_t* p = w + (size_t)b * 9;
        if (p[0] < 6) continue;
        const double sc = std::ldexp(1.0, (int)p[0] - 133);
        for (int i = 0; i < 8; i++) s += sc * (int8_t)p[1 + i] * x[b * 8 + i];
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: dflash2_mm_probe DFLASH_PKG verify.xclbin [T] [iters]\n"); return 3; }
    const int T = argc > 3 ? std::atoi(argv[3]) : 8, iters = argc > 4 ? std::atoi(argv[4]) : 5;
    q4nx_file f;
    f.open(std::string(argv[1]) + "/dflash_weight.q4nx");
    auto W = [&](const std::string& n, int N) { return dflash2::npu_matmul::part{f.find(n).data, N}; };
    const std::string b0 = "model.layers.0.";
    struct Case { const char* name; std::vector<dflash2::npu_matmul::part> parts; int K; };
    std::vector<Case> cases;
    cases.push_back({"qkv", {W(b0 + "self_attn.q_proj.weight", 4096), W(b0 + "self_attn.k_proj.weight", 1024), W(b0 + "self_attn.v_proj.weight", 1024)}, 2304});
    cases.push_back({"o", {W(b0 + "self_attn.o_proj.weight", 2304)}, 4096});
    cases.push_back({"gate_up", {W(b0 + "mlp.gate_proj.weight", 6912), W(b0 + "mlp.up_proj.weight", 6912)}, 2304});
    cases.push_back({"down", {W(b0 + "mlp.down_proj.weight", 2304)}, 6912});
    cases.push_back({"fc", {W("model.fc.weight", 2304)}, 9216});
    Case kv{"kv5", {}, 2304};
    for (int l = 0; l < 5; l++) {
        const std::string b = "model.layers." + std::to_string(l) + ".";
        kv.parts.push_back(W(b + "self_attn.k_proj.weight", 1024));
        kv.parts.push_back(W(b + "self_attn.v_proj.weight", 1024));
    }
    cases.push_back(kv);
    auto t0 = std::chrono::steady_clock::now();
    dflash2::npu_matmul mm(new npu_xclbin_manager(npu_device::device_npu2, new xrt::device(0), false), argv[2]);
    std::vector<int> ids;
    for (auto& c : cases) ids.push_back(mm.add(c.parts, c.K));
    mm.commit();
    std::printf("commit %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0, 1);
    int bad = 0;
    for (size_t ci = 0; ci < cases.size(); ci++) {
        const Case& c = cases[ci];
        int N = 0;
        for (auto& p : c.parts) N += p.N;
        std::vector<float> X((size_t)T * c.K), Y((size_t)T * N);
        for (auto& v : X) v = nd(rng);
        double best = 1e9, tot = 0;
        for (int it = 0; it < iters; it++) {
            const auto t1 = std::chrono::steady_clock::now();
            mm.run(ids[ci], X.data(), T, Y.data(), N);
            const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            best = std::min(best, d);
            tot += d;
        }
        double e2 = 0, r2 = 0;
        for (int t = 0; t < T; t++) {
            int row = 0;
            for (auto& p : c.parts) {
                for (int r = 0; r < p.N; r += (r % 97 == 0 ? 1 : 13), row = row) {   // a sample of rows
                    const double ref = ref_row(p.data + (size_t)r * (c.K / 8) * 9, c.K, X.data() + (size_t)t * c.K);
                    const double y = Y[(size_t)t * N + row + r];
                    e2 += (y - ref) * (y - ref);
                    r2 += ref * ref;
                }
                row += p.N;
            }
        }
        const double rel = std::sqrt(e2 / r2);
        bad += rel > 3e-2;
        std::printf("%-8s N %5d K %5d T %d: rel rms %.3e, %.2f ms (best %.2f)\n", c.name, N, c.K, T, rel, tot / iters, best);
    }
    return bad ? 1 : 0;
}
