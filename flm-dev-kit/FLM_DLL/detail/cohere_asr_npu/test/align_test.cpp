// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file align_test.cpp
/// \brief Word timestamps vs transformers, per golden clip (tools/dump_goldens.py, then tools/dump_alignment.py for align.json):
///   1. the aligner on the reference's own head logits (ctc.npy, boundary.npy) and words: the same times as
///      align_word_timestamps (hf_words), and without the boundary logits as the CTC head's alone (ctc_words);
///   2. the heads on the reference's block outputs (hs_09, hs_19) and features: logits vs ctc.npy / boundary.npy, then times;
///   3. the encoder from the features, the heads and the aligner: times.
/// Times are compared word by word: the share of starts and ends within 10, 20 and 50 ms of the reference's.
/// Exit 1 when step 1 differs.
///
///   align_test MODEL_DIR GOLDENS_DIR CLIP...      (NPU build: COHERE_GEMM_XCLBIN=<audio_gemm.xclbin>)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../align/cohere_asr_align_heads.hpp"
#include "../align/cohere_asr_aligner.hpp"
#include "../audio/cohere_asr_encoder.hpp"
#include "nlohmann/json.hpp"
#include "npy.hpp"

#ifdef COHERE_NPU
#include "npu_backend.hpp"
#endif

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
namespace al = cohere_asr_align;

struct tally {
    int n = 0, exact = 0, w10 = 0, w20 = 0, w50 = 0;
    double worst = 0;
    void add(double a, double b) {
        const double d = std::fabs(a - b);
        n++;
        exact += d < 1e-6;
        w10 += d <= 0.010 + 1e-6;
        w20 += d <= 0.020 + 1e-6;
        w50 += d <= 0.050 + 1e-6;
        worst = std::max(worst, d);
    }
    void add(const tally& o) {
        n += o.n;
        exact += o.exact;
        w10 += o.w10;
        w20 += o.w20;
        w50 += o.w50;
        worst = std::max(worst, o.worst);
    }
    void print(const char* what) const {
        auto pct = [&](int k) { return n ? 100.0 * k / n : 0.0; };
        std::printf("  %-34s %4d bounds: exact %5.1f%%  <=10ms %5.1f%%  <=20ms %5.1f%%  <=50ms %5.1f%%  worst %.0f ms\n", what, n,
                    pct(exact), pct(w10), pct(w20), pct(w50), worst * 1e3);
    }
};

double r2(double x) { return std::round(x * 100.0) / 100.0; }

/// starts and ends of `ours` vs the reference's words (same words, same order)
tally compare(const al::result& ours, const nlohmann::json& ref) {
    tally t;
    if (ours.words.size() != ref.size()) {
        std::printf("    %zu words vs the reference's %zu (%s)\n", ours.words.size(), ref.size(), ours.error.c_str());
        return t;
    }
    for (size_t i = 0; i < ref.size(); i++) {
        const double ds = r2(ours.words[i].start) - ref[i]["start"].get<double>(), de = r2(ours.words[i].end) - ref[i]["end"].get<double>();
        if (std::fabs(ds) > 0.0501 || std::fabs(de) > 0.0501)
            std::printf("    %-16s ours %.2f-%.2f, reference %.2f-%.2f\n", ours.words[i].text.c_str(), ours.words[i].start, ours.words[i].end,
                        ref[i]["start"].get<double>(), ref[i]["end"].get<double>());
        t.add(r2(ours.words[i].start), ref[i]["start"].get<double>());
        t.add(r2(ours.words[i].end), ref[i]["end"].get<double>());
    }
    return t;
}

void stats(const char* what, const float* a, const float* ref, int rows, int cols, int lda, int ldr) {
    double num = 0, den = 0, mx = 0;
    int argmax_same = 0;
    for (int r = 0; r < rows; r++) {
        int ia = 0, ir = 0;
        for (int c = 0; c < cols; c++) {
            const double x = a[(size_t)r * lda + c], y = ref[(size_t)r * ldr + c];
            num += (x - y) * (x - y);
            den += y * y;
            mx = std::max(mx, std::fabs(x - y));
            if (x > a[(size_t)r * lda + ia]) ia = c;
            if (y > ref[(size_t)r * ldr + ir]) ir = c;
        }
        argmax_same += ia == ir;
    }
    std::printf("  %-34s rel %.4f  max abs %.3f  argmax same %d/%d\n", what, std::sqrt(num / std::max(den, 1e-30)), mx, argmax_same,
                rows);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL_DIR GOLDENS_DIR CLIP...\n", argv[0]);
        return 2;
    }
    const std::string weights = std::string(argv[1]) + "/model.safetensors";
    auto t0 = clk::now();
#ifdef COHERE_NPU
    npu_backend nb(weights);   // COHERE_ENC_DIR (the chain) or COHERE_GEMM_XCLBIN
    cohere_asr_gemm* g = nb.gemm.get();
    cohere_asr_blocks* blocks = nb.chain.get();
#else
    cohere_asr_gemm* g = nullptr;
    cohere_asr_blocks* blocks = nullptr;
#endif
    cohere_asr_encoder enc(weights, {}, g, false, blocks);
    cohere_asr_align_heads heads(weights, g);
    std::printf("load %.1f s\n", since(t0));
    int fails = 0;
    tally all_ref, all_heads, all_full, all_pass;
    for (int a = 3; a < argc; a++) {
        const std::string clip = argv[a], dir = std::string(argv[2]) + "/" + clip;
        nlohmann::json J;
        std::ifstream(dir + "/align.json") >> J;
        const int valid = J["valid_frames"].get<int>();
        std::vector<al::word_labels> words;
        for (const auto& w : J["words"]) words.push_back({w["text"].get<std::string>(), w["labels"].get<std::vector<int>>()});
        const npy ctc = npy::load(dir + "/ctc.npy"), bnd = npy::load(dir + "/boundary.npy");
        const int T = (int)ctc.shape[0], C = (int)ctc.shape[1];
        std::printf("\n%s: %d frames, %d head frames, %zu words\n", clip.c_str(), valid, T, words.size());

        // 1. the aligner on the reference's logits
        const al::result ref = al::align_row(words, ctc.data.data(), T, C, C, bnd.data.data(), valid);
        const al::result ref_ctc = al::align_row(words, ctc.data.data(), T, C, C, nullptr, valid);
        const tally t1 = compare(ref, J["hf_words"]), t1c = compare(ref_ctc, J["ctc_words"]);
        t1.print("aligner, reference logits");
        t1c.print("aligner, reference CTC logits only");
        if (t1.n == 0 || t1.exact != t1.n || t1c.exact != t1c.n) fails++;
        all_ref.add(t1);

        // 2. the heads on the reference's block outputs
        const npy h9 = npy::load(dir + "/hs_09.npy"), h19 = npy::load(dir + "/hs_19.npy"), mel = npy::load(dir + "/mel.npy");
        std::vector<float> lc, lb;
        auto t2 = clk::now();
        heads.timestamp_logits(h9.data.data(), T, lc);
        const double t_ctc = since(t2);
        t2 = clk::now();
        heads.boundary_logits(h19.data.data(), T, mel.data.data(), valid, lb);
        const double t_bnd = since(t2);
        std::printf("  heads: CTC %.1f ms, boundary %.1f ms\n", t_ctc * 1e3, t_bnd * 1e3);
        stats("CTC logits vs ctc.npy", lc.data(), ctc.data.data(), T, C, heads.stride(), C);
        stats("boundary logits vs boundary.npy", lb.data(), bnd.data.data(), valid, 2, 2, 2);
        t2 = clk::now();
        const al::result r2_ = al::align_row(words, lc.data(), T, heads.classes(), heads.stride(), lb.data(), valid);
        std::printf("  aligner %.1f ms\n", since(t2) * 1e3);
        const tally t2t = compare(r2_, J["hf_words"]);
        t2t.print("heads on reference block outputs");
        all_heads.add(t2t);

        // 3. encoder, heads and aligner from the features
        cohere_asr_encoder::output o;
        enc.encode(mel.data.data(), valid, o, {cohere_asr_align_heads::timestamp_block, cohere_asr_align_heads::boundary_block});
        heads.timestamp_logits(o.keep[0].data(), o.tokens, lc);
        heads.boundary_logits(o.keep[1].data(), o.tokens, mel.data.data(), valid, lb);
        const al::result r3 = al::align_row(words, lc.data(), o.tokens, heads.classes(), heads.stride(), lb.data(), valid);
        const tally t3 = compare(r3, J["hf_words"]);
        t3.print("encoder + heads from the features");
        all_full.add(t3);
#ifdef COHERE_NPU
        // 4. the encoder side as one NPU pass: its CTC logits and boundary logits (or the boundary head's input, the blocks here)
        if (nb.chain && nb.chain->can_encode(cohere_asr_chain::TIMED)) {
            cohere_asr_chain::pass_out po;
            nb.chain->encode(mel.data.data(), valid, cohere_asr_chain::TIMED, po);
            if (!po.bnd.empty()) lb = po.bnd;
            else heads.boundary_from_input(po.bnd_x.data(), valid, lb);
            stats("pass: CTC logits vs ctc.npy", po.ctc.data(), ctc.data.data(), T, C, nb.chain->ctc_stride(), C);
            stats("pass: boundary logits vs boundary.npy", lb.data(), bnd.data.data(), valid, 2, 2, 2);
            const al::result r4 = al::align_row(words, po.ctc.data(), po.tokens, heads.classes(), nb.chain->ctc_stride(), lb.data(), valid);
            const tally t4 = compare(r4, J["hf_words"]);
            t4.print("one NPU pass from the features");
            all_pass.add(t4);
        }
#endif
    }
    std::printf("\nall clips:\n");
    all_ref.print("aligner, reference logits");
    all_heads.print("heads on reference block outputs");
    all_full.print("encoder + heads from the features");
    if (all_pass.n) all_pass.print("one NPU pass from the features");
    std::printf("%s\n", fails ? "FAIL: the aligner differs from align_word_timestamps" : "aligner OK");
    return fails ? 1 : 0;
}
