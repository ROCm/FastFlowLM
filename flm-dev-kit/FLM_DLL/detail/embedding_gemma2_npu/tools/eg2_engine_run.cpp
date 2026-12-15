// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host harness for embedding_gemma2_npu: run one reference request on the NPU, compare the embedding (and, when the
// request has them, the residual after the embedding and after every layer) with the reference, and time the pass.
//
//   eg2_engine_run --pkg <dir> --xclbin-root <dir> --req <file.bin> [--iters N]
//     req: int32 n, spans; int32 ids [n]; per span int32 pos, rows, float32 rows [rows][512] (they replace the token
//          embeddings); float32 reference embedding [768]; int32 has_hidden; float32 reference residuals [25][n][512]
//          when has_hidden
//     prints the embedding cosine, per residual the min / mean row cosine, and the pass time (mean of N timed runs)
//   eg2_engine_run --pkg <dir> --xclbin-root <dir> --serve
//     one engine for many requests: each stdin line "<req> <out>" (req without the references) writes the embedding,
//     float32 [768], to out and prints "ok <ms>" (or "err <message>")
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "models/embedding_gemma2/embedding_gemma2_npu.hpp"
#include "npu_utils/npu_utils.hpp"

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static double row_cos(const float* r, const float* y, int n) {
    double xy = 0, xx = 0, yy = 0;
    for (int i = 0; i < n; i++) { xy += (double)r[i] * y[i]; xx += (double)r[i] * r[i]; yy += (double)y[i] * y[i]; }
    return xy / (std::sqrt(xx * yy) + 1e-30);
}

struct request {
    std::vector<int> ids;
    std::vector<std::vector<float>> rows;
    std::vector<eg2_embed_span> spans;
    std::vector<float> ref;
    std::vector<float> hidden;   // [25][n][512] or empty
};

static bool read_request(const std::string& file, request& q, bool refs) {
    std::ifstream in(file, std::ios::binary);
    auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
    int h[2] = {0, 0};
    rd(h, 8);
    if (!in || h[0] < 1 || h[1] < 0) return false;
    q.ids.resize(h[0]);
    rd(q.ids.data(), (size_t)h[0] * 4);
    q.rows.resize(h[1]);
    q.spans.resize(h[1]);
    for (int s = 0; s < h[1]; s++) {
        int pr[2];
        rd(pr, 8);
        if (!in || pr[1] < 0) return false;
        q.rows[s].resize((size_t)pr[1] * 512);
        rd(q.rows[s].data(), q.rows[s].size() * 4);
        q.spans[s] = eg2_embed_span{pr[0], pr[1], q.rows[s].data()};
    }
    if (refs) {
        q.ref.resize(768);
        rd(q.ref.data(), 768 * 4);
        int has = 0;
        rd(&has, 4);
        if (has) {
            q.hidden.resize((size_t)25 * h[0] * 512);
            rd(q.hidden.data(), q.hidden.size() * 4);
        }
    }
    return (bool)in;
}

int main(int argc, char** argv) {
    std::string pkg, xroot, req;
    int iters = 3;
    bool serve = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--pkg" && i + 1 < argc) pkg = argv[++i];
        else if (a == "--xclbin-root" && i + 1 < argc) xroot = argv[++i];
        else if (a == "--req" && i + 1 < argc) req = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--serve") serve = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (pkg.empty() || xroot.empty() || (req.empty() && !serve)) {
        std::fprintf(stderr, "usage: eg2_engine_run --pkg <dir> --xclbin-root <dir> (--req <file> [--iters N] | --serve)\n");
        return 2;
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
    embedding_gemma2_npu engine(cfg, npu.get());
    engine.load_weights(q4nx);
    std::fprintf(stderr, "load_ms,%.0f\n", ms_since(t));

    if (serve) {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream ls(line);
            std::string in_file, out_file;
            if (!(ls >> in_file >> out_file)) continue;
            request q;
            if (!read_request(in_file, q, false)) { std::printf("err bad request %s\n", in_file.c_str()); std::fflush(stdout); continue; }
            try {
                t = std::chrono::steady_clock::now();
                const std::vector<float> v = engine.embed_f32(q.ids, q.spans);
                const double ms = ms_since(t);
                std::ofstream out(out_file, std::ios::binary);
                out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * 4));
                std::printf("ok %.2f\n", ms);
            } catch (const std::exception& e) {
                std::printf("err %s\n", e.what());
            }
            std::fflush(stdout);
        }
        return 0;
    }

    request q;
    if (!read_request(req, q, true)) { std::fprintf(stderr, "bad request %s\n", req.c_str()); return 2; }
    const int n = (int)q.ids.size();
    std::vector<std::vector<float>> hidden;
    t = std::chrono::steady_clock::now();
    const std::vector<float> v = engine.embed_f32(q.ids, q.spans, q.hidden.empty() ? nullptr : &hidden);
    const double first_ms = ms_since(t);
    if (!q.hidden.empty())
        for (size_t s = 0; s < hidden.size() && s < 25; s++) {
            double mn = 1, sum = 0;
            for (int r = 0; r < n; r++) {
                const double c = row_cos(&q.hidden[((size_t)s * n + r) * 512], &hidden[s][(size_t)r * 512], 512);
                mn = std::min(mn, c);
                sum += c;
            }
            std::printf("residual %2zu  min_cos %.6f  mean_cos %.6f\n", s, mn, sum / n);
        }
    std::printf("tokens %d  embedding_cos %.6f  first_ms %.1f\n", n, row_cos(q.ref.data(), v.data(), 768), first_ms);
    if (iters > 0) {
        t = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) engine.embed_f32(q.ids, q.spans);
        std::printf("pass_ms,%.2f\n", ms_since(t) / iters);
    }
    return 0;
}
