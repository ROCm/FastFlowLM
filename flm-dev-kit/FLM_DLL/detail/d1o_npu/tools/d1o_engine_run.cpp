// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Replays recorded requests on the NPU engine and writes the head scores.
//
//   d1o_engine_run MODEL_DIR XCLBIN_DIR IN.jsonl OUT.jsonl [--iters N] [--single] [--limit N] [--from-rgb] [--check-crops]
//
// IN.jsonl, one request per line: {"id", "prefix": raw float32 file of P x 1024 ("" for none), "P",
// "questions": [{"ids", "markers", "qtype"}]}, and for images optionally
//   "crops": {"pixels": raw float32 file of every crop's patches (768 each), "shapes": [[ph, pw], ...]},
//   "images": [{"rgb": raw 8-bit RGB file, "w", "h"}, ...].
// With "crops" (or "images" and --from-rgb: the crops made here) the prefix is the engine's vision tower output; with
//   "audio": {"pcm": raw float32 file of 16 kHz samples}
// the audio encoder's.
// OUT.jsonl: {"id", "logits": [[score per marker] per question], "ms", "media_ms"} (the fastest of the iterations).
// --single scores one question per call instead of the whole request. --check-crops (no NPU): compares the crops made
// here from "images" with "crops" and prints the differences.
#include <algorithm>
#include <cmath>
#include <stdexcept>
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

namespace {

template <class T>
std::vector<T> read_file(const std::string& path, size_t n) {
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f.read((char*)v.data(), (std::streamsize)(n * sizeof(T)))) throw std::runtime_error("cannot read " + path);
    return v;
}

std::vector<d1o_crop> crops_of_file(const nlohmann::json& c) {
    std::vector<d1o_crop> crops;
    size_t total = 0;
    for (const auto& s : c["shapes"]) total += (size_t)s[0].get<int>() * s[1].get<int>() * 768;
    const auto px = read_file<float>(c["pixels"].get<std::string>(), total);
    size_t at = 0;
    for (const auto& s : c["shapes"]) {
        d1o_crop k;
        k.ph = s[0];
        k.pw = s[1];
        k.pixels.assign(px.begin() + at, px.begin() + at + (size_t)k.ph * k.pw * 768);
        at += k.pixels.size();
        crops.push_back(std::move(k));
    }
    return crops;
}

std::vector<d1o_crop> crops_of_images(const nlohmann::json& images) {
    std::vector<d1o_crop> crops;
    for (const auto& im : images) {
        const int w = im["w"], h = im["h"];
        const auto rgb = read_file<uint8_t>(im["rgb"].get<std::string>(), (size_t)w * h * 3);
        for (auto& k : d1o_image_crops(rgb.data(), w, h)) crops.push_back(std::move(k));
    }
    return crops;
}

/// --check-crops: the crops made here against the reference's, value by value
int check_crops(const char* in_path) {
    std::ifstream in(in_path);
    std::string line;
    int bad = 0, n = 0;
    while (std::getline(in, line)) {
        const auto r = nlohmann::json::parse(line);
        if (!r.contains("images") || !r.contains("crops")) continue;
        const auto ref = crops_of_file(r["crops"]), got = crops_of_images(r["images"]);
        size_t diff = 0, total = 0;
        float worst = 0;
        bool shapes = ref.size() == got.size();
        for (size_t c = 0; shapes && c < ref.size(); ++c) {
            shapes = ref[c].ph == got[c].ph && ref[c].pw == got[c].pw;
            for (size_t i = 0; shapes && i < ref[c].pixels.size(); ++i) {
                const float d = std::abs(ref[c].pixels[i] - got[c].pixels[i]);
                diff += d > 0;
                worst = std::max(worst, d);
            }
            total += ref[c].pixels.size();
        }
        const bool ok = shapes && diff == 0;
        bad += !ok;
        ++n;
        std::fprintf(stderr, "%s: %zu crops, %s, %zu of %zu values differ (max %.6f)\n", r["id"].get<std::string>().c_str(), ref.size(),
                     shapes ? "shapes match" : "SHAPES DIFFER", diff, total, worst);
    }
    std::fprintf(stderr, "check-crops: %d of %d requests differ\n", bad, n);
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL_DIR XCLBIN_DIR IN.jsonl OUT.jsonl [--iters N] [--single] [--limit N]\n", argv[0]);
        return 2;
    }
    int iters = 1, limit = 1 << 30;
    bool single = false, from_rgb = false;
    for (int i = 5; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]);
        else if (a == "--single") single = true;
        else if (a == "--from-rgb") from_rgb = true;
        else if (a == "--check-crops") return check_crops(argv[3]);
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
        int P = r.value("P", 0);
        std::vector<float> prefix((size_t)P * engine.hidden_size());
        std::vector<d1o_crop> crops;
        if (from_rgb && r.contains("images")) crops = crops_of_images(r["images"]);
        else if (r.contains("crops")) crops = crops_of_file(r["crops"]);
        std::vector<float> pcm;
        if (r.contains("audio")) {
            const std::string path = r["audio"]["pcm"].get<std::string>();
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("cannot read " + path);
            pcm = read_file<float>(path, (size_t)f.tellg() / sizeof(float));
            P = d1o_npu::audio_rows(pcm.size());
            if (P != r.value("P", P)) std::fprintf(stderr, "%s: the clip gives %d prefix rows, the reference %d\n", r["id"].get<std::string>().c_str(), P, r.value("P", 0));
        } else if (!crops.empty()) {
            P = 0;
            for (const auto& k : crops) P += k.ph * k.pw / 4;
            if (P != r.value("P", P)) std::fprintf(stderr, "%s: the crops give %d prefix rows, the reference %d\n", r["id"].get<std::string>().c_str(), P, r.value("P", 0));
        } else if (P > 0) {
            std::ifstream pf(r["prefix"].get<std::string>(), std::ios::binary);
            if (!pf.read((char*)prefix.data(), (std::streamsize)(prefix.size() * sizeof(float)))) {
                std::fprintf(stderr, "%s: cannot read the prefix\n", r["id"].get<std::string>().c_str());
                return 1;
            }
        }
        std::vector<d1o_question> qs;
        for (const auto& q : r["questions"]) qs.push_back({q["ids"].get<std::vector<int>>(), q["markers"].get<std::vector<int>>(), q["qtype"].get<int>()});
        std::vector<std::vector<float>> logits;
        double best = 1e30, best_media = 0;
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            double media_ms = 0;
            if (!pcm.empty() || !crops.empty()) {
                prefix = !pcm.empty() ? engine.encode_audio(pcm.data(), pcm.size()) : engine.encode_crops(crops);
                media_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            if (single) {
                logits.clear();
                for (const auto& q : qs) logits.push_back(engine.score(prefix.data(), P, {q})[0]);
            } else {
                logits = engine.score(prefix.data(), P, qs);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (ms < best) {
                best = ms;
                best_media = media_ms;
            }
            if (std::getenv("D1O_RIG_ALL")) {   // every iteration's first scores and a hash of all (a repeatability check)
                uint64_t hash = 1469598103934665603ull;
                for (const auto& l : logits)
                    for (float f : l) {
                        uint32_t b;
                        std::memcpy(&b, &f, 4);
                        hash = (hash ^ b) * 1099511628211ull;
                    }
                std::fprintf(stderr, "[rig] %s it %d: %.7f %.7f hash %016llx\n", r["id"].get<std::string>().c_str(), it,
                             logits[0][0], logits[0].size() > 1 ? logits[0][1] : 0.f, (unsigned long long)hash);
            }
        }
        out << nlohmann::json{{"id", r["id"]}, {"logits", logits}, {"ms", best}, {"media_ms", best_media}}.dump() << "\n";
        out.flush();
        size_t tokens = 0;
        for (const auto& q : qs) tokens += q.ids.size();
        std::fprintf(stderr, "%s: P %d, %zu questions, %zu tokens, %.2f ms (media %.2f)\n", r["id"].get<std::string>().c_str(), P, qs.size(), tokens, best, best_media);
        ++n;
    }
    return 0;
}
