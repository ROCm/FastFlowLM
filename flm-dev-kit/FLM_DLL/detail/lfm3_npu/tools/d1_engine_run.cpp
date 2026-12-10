// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host harness for d1_npu: run one reference request (packed sequences with the d1 set mask) on the NPU, compare
// every final-norm hidden row with the reference, and time the pass.
//
//   d1_engine_run --pkg <dir> --xclbin-root <dir> --req <file.bin> [--iters N] [--max-length L]
//     req: int32 B, T, has_in; per sequence n, ng, e[0..ng]; int32 ids [B][T]; bf16 input rows [B][T][2048] when
//          has_in (media: they replace the token embeddings); float32 reference rows [B][T][2048]
//   prints the min / mean row cosine (all real rows) and the pass time (mean of N timed runs, last row only)
//   d1_engine_run --pkg <dir> --xclbin-root <dir> --serve
//     one engine for many requests: each stdin line "<req> <out>" (req without the reference rows) writes every
//     row's final-norm hidden state to out, float32 [B][T][2048] (zero on padding), and prints "ok <ms>"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "models/d1/d1_npu.hpp"
#include "npu_utils/npu_utils.hpp"

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static int serve_loop(const std::string& pkg, const std::string& xroot, int max_length) {
    constexpr int D = 2048;
    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    { std::ifstream cf(std::filesystem::path(pkg) / "config.json"); cfg._json_config = nlohmann::json::parse(cf); }
    Q4NX q4nx(pkg);
    auto device = std::make_unique<flm_rt::device>(0);
    auto npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
    d1_npu engine(cfg, npu.get(), max_length);
    engine.load_weights(q4nx);
    std::printf("ready\n");
    std::fflush(stdout);
    std::string req, outp;
    while (std::cin >> req >> outp) {
        std::ifstream in(req, std::ios::binary);
        auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
        int hdr[3];
        rd(hdr, sizeof(hdr));
        const int B = hdr[0], T = hdr[1];
        std::vector<d1_sequence> seqs(B);
        for (auto& s : seqs) {
            int n, ng;
            rd(&n, 4);
            rd(&ng, 4);
            s.edges.resize(ng + 1);
            rd(s.edges.data(), (ng + 1) * 4);
            s.ids.resize(n);
            s.rows.resize(n);
            for (int p = 0; p < n; p++) s.rows[p] = p;
        }
        std::vector<int> ids((size_t)B * T);
        rd(ids.data(), ids.size() * 4);
        buffer<bf16> embeds;
        if (hdr[2]) {
            embeds = buffer<bf16>((size_t)B * T * D);
            rd(embeds.data(), embeds.size() * 2);
        }
        if (!in) { std::printf("err short request %s\n", req.c_str()); std::fflush(stdout); continue; }
        for (int b = 0; b < B; b++) {
            d1_sequence& s = seqs[b];
            std::copy(ids.begin() + (size_t)b * T, ids.begin() + (size_t)b * T + s.ids.size(), s.ids.begin());
            if (hdr[2]) { s.embeds = embeds.data() + (size_t)b * T * D; s.embed_pos = 0; s.embed_rows = (int)s.ids.size(); }
        }
        auto t = std::chrono::steady_clock::now();
        try {
            const auto out = engine.encode_rows(seqs);
            const double ms = ms_since(t);
            std::vector<float> o((size_t)B * T * D, 0.0f);
            for (int b = 0; b < B; b++)
                for (size_t p = 0; p < out[b].size(); p++)
                    for (int i = 0; i < D; i++) o[((size_t)b * T + p) * D + i] = (float)out[b][p][i];
            std::ofstream f(outp, std::ios::binary);
            f.write(reinterpret_cast<const char*>(o.data()), (std::streamsize)(o.size() * 4));
            std::printf("ok %.1f\n", ms);
        } catch (const std::exception& e) {
            std::printf("err %s\n", e.what());
        }
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string pkg, xroot, req;
    int iters = 3, max_length = 32768;
    bool serve = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--pkg") pkg = next();
        else if (a == "--xclbin-root") xroot = next();
        else if (a == "--req") req = next();
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--max-length") max_length = std::stoi(next());
        else if (a == "--serve") serve = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (pkg.empty() || (req.empty() && !serve)) { std::fprintf(stderr, "usage: %s --pkg DIR --xclbin-root DIR --req F\n", argv[0]); return 2; }

    constexpr int D = 2048;
    if (serve) return serve_loop(pkg, xroot, max_length);
    std::ifstream in(req, std::ios::binary);
    auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
    int hdr[3];
    rd(hdr, sizeof(hdr));
    const int B = hdr[0], T = hdr[1];
    std::vector<d1_sequence> seqs(B);
    for (auto& s : seqs) {
        int n, ng;
        rd(&n, 4);
        rd(&ng, 4);
        s.edges.resize(ng + 1);
        rd(s.edges.data(), (ng + 1) * 4);
        s.ids.resize(n);
    }
    std::vector<int> ids((size_t)B * T);
    rd(ids.data(), ids.size() * 4);
    buffer<bf16> embeds;
    if (hdr[2]) {
        embeds = buffer<bf16>((size_t)B * T * D);
        rd(embeds.data(), embeds.size() * 2);
    }
    std::vector<float> ref((size_t)B * T * D);
    rd(ref.data(), ref.size() * 4);
    if (!in) { std::fprintf(stderr, "short request file %s\n", req.c_str()); return 2; }
    for (int b = 0; b < B; b++) {
        d1_sequence& s = seqs[b];
        std::copy(ids.begin() + (size_t)b * T, ids.begin() + (size_t)b * T + s.ids.size(), s.ids.begin());
        if (hdr[2]) { s.embeds = embeds.data() + (size_t)b * T * D; s.embed_pos = 0; s.embed_rows = (int)s.ids.size(); }
    }

    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    { std::ifstream cf(std::filesystem::path(pkg) / "config.json"); cfg._json_config = nlohmann::json::parse(cf); }

    auto t = std::chrono::steady_clock::now();
    Q4NX q4nx(pkg);
    auto device = std::make_unique<flm_rt::device>(0);
    auto npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
    d1_npu engine(cfg, npu.get(), max_length);
    engine.load_weights(q4nx);
    std::fprintf(stderr, "load_ms,%.0f\n", ms_since(t));

    // accuracy: every real row
    std::vector<d1_sequence> all = seqs;
    for (auto& s : all) { s.rows.resize(s.ids.size()); for (size_t p = 0; p < s.ids.size(); p++) s.rows[p] = (int)p; }
    t = std::chrono::steady_clock::now();
    const auto out = engine.encode_rows(all);
    const double first_ms = ms_since(t);
    double min_cos = 1, sum_cos = 0;
    int rows = 0, worst_b = 0, worst_p = 0;
    for (int b = 0; b < B; b++)
        for (size_t p = 0; p < seqs[b].ids.size(); p++) {
            const float* r = &ref[((size_t)b * T + p) * D];
            const buffer<bf16>& y = out[b][p];
            double xy = 0, xx = 0, yy = 0;
            for (int i = 0; i < D; i++) { const double u = r[i], v = (float)y[i]; xy += u * v; xx += u * u; yy += v * v; }
            const double c = xy / (std::sqrt(xx * yy) + 1e-30);
            if (c < min_cos) { min_cos = c; worst_b = b; worst_p = (int)p; }
            sum_cos += c;
            rows++;
        }
    std::printf("rows %d  cos min %.6f (seq %d pos %d)  mean %.6f  first pass %.1f ms\n", rows, min_cos, worst_b, worst_p, sum_cos / rows, first_ms);

    // timing: the readout rows only
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        t = std::chrono::steady_clock::now();
        engine.encode_rows(seqs);
        tot += ms_since(t);
    }
    int tokens = 0;
    for (auto& s : seqs) tokens += (int)s.ids.size();
    if (iters) std::printf("pass %.1f ms (%d tokens, %d sequences, mean of %d)\n", tot / iters, tokens, B, iters);
    return min_cos >= 0.999 ? 0 : 1;
}
