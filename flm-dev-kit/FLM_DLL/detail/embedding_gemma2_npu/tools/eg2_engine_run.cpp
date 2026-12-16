// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host harness for embedding_gemma2_npu: run one reference request on the NPU, compare the embedding (and, when the
// request has them, the residual after the embedding and after every layer) with the reference, and time the pass.
//
//   eg2_engine_run --pkg <dir> --xclbin-root <dir> --req <file.bin> [--iters N] [--no-media] [--dump-towers <prefix>]
//     req: int32 n, spans; int32 ids [n]; per span int32 pos, rows, float32 rows [rows][512] (they replace the token
//          embeddings); float32 reference embedding [768]; int32 has_hidden; float32 reference residuals [25][n][512]
//          when has_hidden
//     prints the embedding cosine, per residual the min / mean row cosine, and the pass time (mean of N timed runs)
//     with <req>.media.bin next to it (rig/mkreq_media.py; --no-media skips it): the image / audio tower inputs in the
//     FLM payload layout and the reference tower outputs. Runs encode_images / encode_audios, prints per tower the
//     row cosines (mean / min) against the reference, puts the tower rows into the media spans (in order, by the
//     placeholder token of each row) and prints that embedding's cosine too; the warm tower times are means of N runs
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

constexpr int IMAGE_TOKEN = 258880, AUDIO_TOKEN = 258881;

/// the media tower inputs of a request and the reference tower outputs [rows][512]
struct media {
    eg2_image_payload_t images;
    eg2_audio_payload_t audios;
    std::vector<float> ref_image, ref_audio;
};

static bool read_media(const std::string& file, media& m) {
    std::ifstream in(file, std::ios::binary);
    auto rd = [&](void* p, size_t n) { in.read(reinterpret_cast<char*>(p), (std::streamsize)n); };
    char magic[4];
    rd(magic, 4);
    if (!in || std::string(magic, 4) != "EG2M") return false;
    int ni = 0;
    rd(&ni, 4);
    for (int i = 0; i < ni && in; i++) {
        int h[3];
        rd(h, 12);
        std::vector<bf16> px((size_t)h[0] * 768);
        rd(px.data(), px.size() * 2);
        std::vector<int> grid((size_t)h[0] * 2);
        rd(grid.data(), grid.size() * 4);
        m.images.image_patch__element_per_patch.push_back({h[0], 768});
        m.images.valid_patch_size_per_image.push_back((uint32_t)h[1]);
        m.images.num_soft_tokens_per_image.push_back((unsigned)h[2]);
        m.images.pixel_values.push_back(std::move(px));
        m.images.image_grid_pairs_per_image.push_back(std::move(grid));
    }
    m.images.num_images = (unsigned)ni;
    int na = 0;
    rd(&na, 4);
    for (int i = 0; i < na && in; i++) {
        int h[3];
        rd(h, 12);
        std::vector<bf16> mel((size_t)h[0] * h[1]);
        rd(mel.data(), mel.size() * 2);
        m.audios.mel_spectrograms.push_back(std::move(mel));
        m.audios.mel_spectrogram_frames_per_audio.push_back(h[0]);
        m.audios.mel_spectrogram_bins_per_audio.push_back(h[1]);
        m.audios.num_soft_tokens_per_audio.push_back((unsigned)h[2]);
    }
    m.audios.num_audios = (unsigned)na;
    for (std::vector<float>* r : {&m.ref_image, &m.ref_audio}) {
        int rows = 0;
        rd(&rows, 4);
        r->resize((size_t)rows * 512);
        rd(r->data(), r->size() * 4);
    }
    return (bool)in;
}

/// the row cosines of y against the reference (both [rows][512]): prints mean / min
static void tower_cos(const char* what, const std::vector<float>& ref, const std::vector<float>& y, double first_ms) {
    const size_t rows = std::min(ref.size(), y.size()) / 512;
    double mn = 1, sum = 0;
    for (size_t r = 0; r < rows; r++) {
        const double c = row_cos(&ref[r * 512], &y[r * 512], 512);
        mn = std::min(mn, c);
        sum += c;
    }
    std::printf("%s rows %zu (ref %zu)  mean_cos %.6f  min_cos %.6f  first_ms %.1f\n", what, y.size() / 512,
                ref.size() / 512, rows ? sum / rows : 0.0, mn, first_ms);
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
    std::string pkg, xroot, req, dump;
    int iters = 3;
    bool serve = false, no_media = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--pkg" && i + 1 < argc) pkg = argv[++i];
        else if (a == "--xclbin-root" && i + 1 < argc) xroot = argv[++i];
        else if (a == "--req" && i + 1 < argc) req = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--serve") serve = true;
        else if (a == "--no-media") no_media = true;
        else if (a == "--dump-towers" && i + 1 < argc) dump = argv[++i];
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

    // the media towers: their rows replace the reference rows of the spans
    const std::string media_file = req.size() > 4 && req.substr(req.size() - 4) == ".bin"
                                       ? req.substr(0, req.size() - 4) + ".media.bin" : req + ".media.bin";
    media m;
    const bool has_media = !no_media && std::filesystem::exists(media_file);
    if (has_media) {
        if (!read_media(media_file, m)) { std::fprintf(stderr, "bad media %s\n", media_file.c_str()); return 2; }
        std::printf("towers: vision %d audio %d\n", (int)engine.has_vision(), (int)engine.has_audio());
        std::vector<float> img, aud;
        if (m.images.num_images) {
            t = std::chrono::steady_clock::now();
            img = engine.encode_images(m.images);
            tower_cos("vision", m.ref_image, img, ms_since(t));
        }
        if (m.audios.num_audios) {
            t = std::chrono::steady_clock::now();
            aud = engine.encode_audios(m.audios);
            tower_cos("audio", m.ref_audio, aud, ms_since(t));
        }
        if (!dump.empty()) {   // <dump>.image.f32 / <dump>.audio.f32: the tower rows [rows][512]
            std::ofstream(dump + ".image.f32", std::ios::binary).write(reinterpret_cast<const char*>(img.data()), (std::streamsize)(img.size() * 4));
            std::ofstream(dump + ".audio.f32", std::ios::binary).write(reinterpret_cast<const char*>(aud.data()), (std::streamsize)(aud.size() * 4));
        }
        size_t ii = 0, ai = 0;
        for (size_t s = 0; s < q.spans.size(); s++)
            for (int k = 0; k < q.spans[s].rows; k++) {
                const int id = q.ids[q.spans[s].pos + k];
                const std::vector<float>& src = id == IMAGE_TOKEN ? img : aud;
                size_t& at = id == IMAGE_TOKEN ? ii : ai;
                if (id != IMAGE_TOKEN && id != AUDIO_TOKEN) continue;
                if ((at + 1) * 512 > src.size()) { std::fprintf(stderr, "too few tower rows\n"); return 2; }
                std::copy_n(&src[at * 512], 512, &q.rows[s][(size_t)k * 512]);
                at++;
            }
        if (ii * 512 != img.size() || ai * 512 != aud.size())
            std::printf("WARNING: placeholders image %zu audio %zu, tower rows image %zu audio %zu\n", ii, ai,
                        img.size() / 512, aud.size() / 512);
        t = std::chrono::steady_clock::now();
        const std::vector<float> w = engine.embed_f32(q.ids, q.spans);
        std::printf("tower rows: embedding_cos %.6f  first_ms %.1f\n", row_cos(q.ref.data(), w.data(), 768), ms_since(t));
    }
    if (iters > 0) {
        t = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++) engine.embed_f32(q.ids, q.spans);
        std::printf("pass_ms,%.2f\n", ms_since(t) / iters);
        if (has_media && m.images.num_images) {
            t = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) engine.encode_images(m.images);
            std::printf("vision_ms,%.2f\n", ms_since(t) / iters);
        }
        if (has_media && m.audios.num_audios) {
            t = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) engine.encode_audios(m.audios);
            std::printf("audio_ms,%.2f\n", ms_since(t) / iters);
        }
    }
    return 0;
}
