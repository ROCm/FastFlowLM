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
//   d1_engine_run --pkg <dir> --xclbin-root <dir> --vision <file.bin> [--iters N]
//     the vision tower + projector (pkg/vision_weight.q4nx) on images: int32 count; per image int32 gh, gw, bf16
//     patches [gh gw][1536] (merge-block order), float32 reference tower [gh gw][1024] and tokens [gh gw / 4][2048]
//     (LFM2 backbone: patches [gh gw][768] of one LFM2-VL crop, raster order, tower [gh gw][1152]).
//     Prints the min / mean row cosines and the call time (all images in one call)
//   d1_engine_run --pkg <dir> --xclbin-root <dir> --audio <file.bin> [--iters N] [--max-length L]
//     the audio front end, encoder + projector (pkg/audio_weight.q4nx) on clips: int32 count; per clip int32 samples,
//     float32 wave (mono 16 kHz), reference log-mel [128][frames], encoder [tokens][768] and tokens [tokens][2048].
//     Prints the mel / encoder / token cosines and the call time (all clips in one call)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static double row_cos(const float* r, const float* y, int n) {
    double xy = 0, xx = 0, yy = 0;
    for (int i = 0; i < n; i++) { xy += (double)r[i] * y[i]; xx += (double)r[i] * r[i]; yy += (double)y[i] * y[i]; }
    return xy / (std::sqrt(xx * yy) + 1e-30);
}

static int vision_run(const std::string& pkg, const std::string& xroot, const std::string& file, int iters) {
    std::ifstream in(file, std::ios::binary);
    auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
    int count = 0;
    rd(&count, 4);
    std::vector<buffer<bf16>> patches(count);
    std::vector<std::vector<float>> ref_tower(count), ref_tok(count);
    nlohmann::json cj;
    { std::ifstream cf(std::filesystem::path(pkg) / "config.json"); cj = nlohmann::json::parse(cf); }
    const bool lfm2 = cj.value("model_type", "") == "lfm2";
    const size_t PD = lfm2 ? 768 : 1536, TD = lfm2 ? 1152 : 1024;
    std::vector<d1_image> imgs(count);
    for (int j = 0; j < count; j++) {
        int g[2];
        rd(g, 8);
        const size_t n = (size_t)g[0] * g[1];
        patches[j] = buffer<bf16>(n * PD);
        rd(patches[j].data(), n * PD * 2);
        ref_tower[j].resize(n * TD);
        rd(ref_tower[j].data(), n * TD * 4);
        ref_tok[j].resize(n / 4 * 2048);
        rd(ref_tok[j].data(), n / 4 * 2048 * 4);
        imgs[j] = d1_image{g[0], g[1], patches[j].data()};
    }
    if (!in) { std::fprintf(stderr, "short vision file %s\n", file.c_str()); return 2; }
    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    { std::ifstream cf(std::filesystem::path(pkg) / "config.json"); cfg._json_config = nlohmann::json::parse(cf); }
    auto t = std::chrono::steady_clock::now();
    Q4NX q4nx(pkg);
    auto device = std::make_unique<flm_rt::device>(0);
    auto npu = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device.get(), false);
    d1_npu engine(cfg, npu.get(), 4096);
    engine.load_weights(q4nx);
    engine.load_vision((std::filesystem::path(pkg) / "vision_weight.q4nx").string());
    std::fprintf(stderr, "load_ms,%.0f\n", ms_since(t));
    std::vector<std::vector<float>> tower;
    t = std::chrono::steady_clock::now();
    const auto out = engine.encode_images(imgs, &tower);
    const double first_ms = ms_since(t);
    double worst = 1;
    for (int j = 0; j < count; j++) {
        const size_t n = (size_t)imgs[j].grid_h * imgs[j].grid_w;
        double tmin = 1, tsum = 0, fmin = 1, fsum = 0;
        for (size_t r = 0; r < n; r++) {
            const double c = row_cos(&ref_tower[j][r * TD], &tower[j][r * TD], (int)TD);
            tmin = std::min(tmin, c);
            tsum += c;
        }
        std::vector<float> y(2048);
        for (size_t r = 0; r < n / 4; r++) {
            for (int i = 0; i < 2048; i++) y[i] = (float)out[j][r * 2048 + i];
            const double c = row_cos(&ref_tok[j][r * 2048], y.data(), 2048);
            fmin = std::min(fmin, c);
            fsum += c;
        }
        worst = std::min(worst, fmin);
        std::printf("image %d grid %dx%d  tower cos min %.6f mean %.6f  tokens cos min %.6f mean %.6f\n", j, imgs[j].grid_h,
                    imgs[j].grid_w, tmin, tsum / n, fmin, fsum / (n / 4));
    }
    if (const char* dump = std::getenv("D1_VISION_DUMP")) {
        // float32 tower rows then token rows, image after image
        std::ofstream f(dump, std::ios::binary);
        for (int j = 0; j < count; j++) {
            f.write(reinterpret_cast<const char*>(tower[j].data()), (std::streamsize)(tower[j].size() * 4));
            std::vector<float> y(out[j].size());
            for (size_t i = 0; i < y.size(); i++) y[i] = (float)out[j][i];
            f.write(reinterpret_cast<const char*>(y.data()), (std::streamsize)(y.size() * 4));
        }
    }
    std::printf("first call %.1f ms\n", first_ms);
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        t = std::chrono::steady_clock::now();
        engine.encode_images(imgs);
        tot += ms_since(t);
    }
    size_t np = 0;
    for (auto& im : imgs) np += (size_t)im.grid_h * im.grid_w;
    if (iters) std::printf("vision %.1f ms (%zu patches, %d images, mean of %d)\n", tot / iters, np, count, iters);
    return worst >= 0.999 ? 0 : 1;
}

static int audio_run(const std::string& pkg, const std::string& xroot, const std::string& file, int iters, int max_length) {
    std::ifstream in(file, std::ios::binary);
    auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
    int count = 0;
    rd(&count, 4);
    std::vector<std::vector<float>> wave(count), ref_mel(count), ref_enc(count), ref_tok(count);
    std::vector<d1_audio_clip> clips(count);
    for (int j = 0; j < count; j++) {
        int n = 0;
        rd(&n, 4);
        wave[j].resize(n);
        rd(wave[j].data(), (size_t)n * 4);
        int frames = 0;
        const size_t tok = (size_t)d1_npu::audio_tokens(n);
        clips[j] = d1_audio_clip{n, wave[j].data()};
        // the reference mel's frame count follows from the clip length
        const std::vector<float> mel = d1_npu::audio_mel(wave[j].data(), n, &frames);
        ref_mel[j].resize((size_t)128 * frames);
        rd(ref_mel[j].data(), ref_mel[j].size() * 4);
        ref_enc[j].resize(tok * 768);
        rd(ref_enc[j].data(), ref_enc[j].size() * 4);
        ref_tok[j].resize(tok * 2048);
        rd(ref_tok[j].data(), ref_tok[j].size() * 4);
        std::printf("clip %d samples %d frames %d tokens %zu  mel cos %.6f\n", j, n, frames, tok,
                    row_cos(ref_mel[j].data(), mel.data(), (int)mel.size()));
    }
    if (!in) { std::fprintf(stderr, "short audio file %s\n", file.c_str()); return 2; }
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
    engine.load_audio((std::filesystem::path(pkg) / "audio_weight.q4nx").string());
    std::fprintf(stderr, "load_ms,%.0f\n", ms_since(t));
    std::vector<std::vector<float>> enc;
    t = std::chrono::steady_clock::now();
    const auto out = engine.encode_audio(clips, &enc);
    const double first_ms = ms_since(t);
    double worst = 1;
    size_t ntok = 0;
    for (int j = 0; j < count; j++) {
        const size_t n = (size_t)d1_npu::audio_tokens(clips[j].samples);
        ntok += n;
        double emin = 1, esum = 0, fmin = 1, fsum = 0;
        for (size_t r = 0; r < n; r++) {
            const double c = row_cos(&ref_enc[j][r * 768], &enc[j][r * 768], 768);
            emin = std::min(emin, c);
            esum += c;
        }
        std::vector<float> y(2048);
        for (size_t r = 0; r < n; r++) {
            for (int i = 0; i < 2048; i++) y[i] = (float)out[j][r * 2048 + i];
            const double c = row_cos(&ref_tok[j][r * 2048], y.data(), 2048);
            fmin = std::min(fmin, c);
            fsum += c;
        }
        worst = std::min(worst, fmin);
        std::printf("clip %d tokens %zu  encoder cos min %.6f mean %.6f  tokens cos min %.6f mean %.6f\n", j, n, emin,
                    esum / n, fmin, fsum / n);
    }
    std::printf("first call %.1f ms\n", first_ms);
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        t = std::chrono::steady_clock::now();
        engine.encode_audio(clips);
        tot += ms_since(t);
    }
    if (iters) std::printf("audio %.1f ms (%zu tokens, %d clips, mean of %d)\n", tot / iters, ntok, count, iters);
    // the projector's bfp16 activations and weights alone cost ~1.3e-3 of the worst row's cosine on 30 s of speech
    return worst >= 0.997 ? 0 : 1;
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
            if (hdr[2]) s.embeds.push_back({0, (int)s.ids.size(), embeds.data() + (size_t)b * T * D});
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
    std::string pkg, xroot, req, vision, audio;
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
        else if (a == "--vision") vision = next();
        else if (a == "--audio") audio = next();
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!pkg.empty() && !vision.empty()) return vision_run(pkg, xroot, vision, iters);
    if (!pkg.empty() && !audio.empty()) return audio_run(pkg, xroot, audio, iters, max_length);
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
        if (hdr[2]) s.embeds.push_back({0, (int)s.ids.size(), embeds.data() + (size_t)b * T * D});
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
