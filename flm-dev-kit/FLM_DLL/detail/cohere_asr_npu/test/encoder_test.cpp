// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// Accuracy / speed test of cohere_asr_encoder against the transformers goldens (tools/dump_goldens.py).
///   ./encoder_test <model.safetensors> <goldens dir> clip [clip ...]
/// Per clip: the whole encoder from the golden mel, compared stage by stage (sub, hs_01, hs_09, hs_19, hs_24, enc) with the bf16
/// golden; the fp32 golden (*_f32.npy) gives the noise floor: how far the bf16 reference itself is from fp32. Then each stage alone
/// from the previous golden (block 0 from sub, blocks 19..23 from hs_19), which shows the error one stage adds.
/// PASS when each stage alone stays close to the reference: block 0 from the golden subsampler output within 1 % relative L2 of
/// the golden block output, blocks 19..23 from the golden block 18 output within 1.5 %. The whole-encoder rows are informational:
/// bf16 is chaotic on the few tokens that carry the encoder's massive activations (channels 170, 371, 602, 636 near -800): there
/// the bf16 reference itself is far from the fp32 one (worst-token cosine 0.38 on fl35), and any rounding change moves them. The
/// whole-encoder check is tools/decode_check.py: the reference's decoder on our encoder output against the golden transcripts.
/// NPU build (-DENC_TEST_NPU): the products on audio_gemm.xclbin, COHERE_GEMM_XCLBIN=<path>; or the blocks as one chain,
/// COHERE_ENC_DIR=<folder of cohere_enc.xclbin and cohere_enc.switches> (npu_backend.hpp).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "../audio/cohere_asr_encoder.hpp"
#ifdef ENC_TEST_NPU
#include "npu_backend.hpp"
#endif
#include "npy.hpp"

namespace {
struct cmp {
    double cos = 1, min_cos = 1, max_abs = 0, rel = 0;
    int worst = 0;   // token of min_cos
};
cmp compare(const float* a, const float* r, int rows, int cols) {
    cmp c;
    double num = 0, den = 0, gd = 0, ga = 0, gr = 0;
    for (int i = 0; i < rows; i++) {
        double d = 0, na = 0, nr = 0;
        for (int j = 0; j < cols; j++) {
            const double x = a[(size_t)i * cols + j], y = r[(size_t)i * cols + j];
            d += x * y;
            na += x * x;
            nr += y * y;
            num += (x - y) * (x - y);
            c.max_abs = std::max(c.max_abs, std::fabs(x - y));
        }
        const double ci = d / (std::sqrt(na * nr) + 1e-30);
        if (ci < c.min_cos) { c.min_cos = ci; c.worst = i; }
        gd += d;
        ga += na;
        gr += nr;
        den += nr;
    }
    c.cos = gd / (std::sqrt(ga * gr) + 1e-30);
    c.rel = std::sqrt(num / (den + 1e-30));
    return c;
}
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s model.safetensors goldens_dir clip...\n", argv[0]);
        return 2;
    }
    auto t0 = clk::now();
#ifdef ENC_TEST_NPU
    npu_backend nb(argv[1]);   // COHERE_ENC_DIR (the chain) or COHERE_GEMM_XCLBIN
    cohere_asr_encoder enc(argv[1], {}, nb.gemm.get(), /*host_copy=*/std::getenv("HOST_TOO") != nullptr, nb.chain.get());
#else
    cohere_asr_encoder enc(argv[1]);
#endif
    std::printf("load %.1f s\n", since(t0));
    const int D = enc.config().d_model;
    const int runs = std::getenv("RUNS") ? std::atoi(std::getenv("RUNS")) : 1;
    int fails = 0;
    for (int a = 3; a < argc; a++) {
        const std::string clip = argv[a], dir = std::string(argv[2]) + "/" + clip;
        nlohmann::json meta;
        std::ifstream(dir + "/meta.json") >> meta;
        npy mel = npy::load(dir + "/mel.npy");
        const int valid = meta["bf16"]["valid_frames"].get<int>();
        const int n = cohere_asr_tokens(valid);
        if (n != meta["bf16"]["tokens"].get<int>()) throw std::runtime_error("token count differs from the golden's");

        cohere_asr_encoder::output out;
        double best = 1e9;
        for (int r = 0; r < runs; r++) {
            auto t1 = clk::now();
            enc.encode(mel.data.data(), valid, out, {0, 8, 18, 23});
            best = std::min(best, since(t1));
        }
        const auto& tm = enc.last_timing();
        std::printf("\n%s: %.2f s audio, %d frames, %d tokens: encode %.0f ms (sub %.0f, ffn %.0f, attn mm %.0f, attn %.0f, conv %.0f)\n",
                    clip.c_str(), meta["seconds"].get<double>(), valid, n, best * 1e3, tm.sub * 1e3, tm.ffn * 1e3, tm.attn_mm * 1e3,
                    tm.attn * 1e3, tm.conv * 1e3);
        if (const char* dd = std::getenv("DUMP_DIR"))   // our encoder output, for tools/decode_check.py
            npy::save(std::string(dd) + "/" + clip + "_enc.npy", out.enc.data(), {(long)n, (long)D});
        std::vector<float> sub((size_t)n * D);
        enc.subsample(mel.data.data(), valid, sub.data());
        const std::map<std::string, const float*> ours = {{"sub", sub.data()},          {"hs_01", out.keep[0].data()},
                                                          {"hs_09", out.keep[1].data()}, {"hs_19", out.keep[2].data()},
                                                          {"hs_24", out.keep[3].data()}, {"enc", out.enc.data()}};
        std::printf("  %-6s %9s %9s %9s %9s | %9s %9s | %9s %9s %5s | %s\n", "stage", "cos", "min_cos", "max|d|", "rel", "rel_f32", "floor",
                    "mcos_f32", "floor", "tok", "");
        for (const char* st : {"sub", "hs_01", "hs_09", "hs_19", "hs_24", "enc"}) {
            npy g = npy::load(dir + "/" + st + ".npy"), g32 = npy::load(dir + "/" + st + "_f32.npy");
            const float* o = ours.at(st);
            const cmp c = compare(o, g.data.data(), n, D), c32 = compare(o, g32.data.data(), n, D),
                      fl = compare(g.data.data(), g32.data.data(), n, D);
            const bool ok = c32.rel <= 1.5 * fl.rel + 0.005 && c32.min_cos >= fl.min_cos - 0.03;   // informational
            std::printf("  %-6s %9.6f %9.6f %9.4f %9.5f | %9.5f %9.5f | %9.6f %9.6f %5d | %s\n", st, c.cos, c.min_cos, c.max_abs, c.rel,
                        c32.rel, fl.rel, c32.min_cos, fl.min_cos, c.worst, ok ? "" : "(beyond the bf16 floor)");
        }
        // single stages from the golden input
        {
            npy g0 = npy::load(dir + "/sub.npy"), g1 = npy::load(dir + "/hs_01.npy");
            std::vector<float> x = g0.data;
            enc.block(0, x.data(), n);
            const cmp c = compare(x.data(), g1.data.data(), n, D);
            fails += c.rel > 0.01;
            std::printf("  block 0 from golden sub:      cos %.6f min_cos %.6f max|d| %.4f rel %.5f %s\n", c.cos, c.min_cos, c.max_abs, c.rel,
                        c.rel > 0.01 ? "FAIL" : "ok");
            npy g19 = npy::load(dir + "/hs_19.npy"), g24 = npy::load(dir + "/hs_24.npy");
            x = g19.data;
            for (int l = 19; l < 24; l++) enc.block(l, x.data(), n);
            const cmp c2 = compare(x.data(), g24.data.data(), n, D);
            fails += c2.rel > 0.015;
            std::printf("  blocks 19..23 from golden 19: cos %.6f min_cos %.6f max|d| %.4f rel %.5f %s\n", c2.cos, c2.min_cos, c2.max_abs, c2.rel,
                        c2.rel > 0.015 ? "FAIL" : "ok");
        }
    }
    std::printf("\n%s (%d stage failures)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
