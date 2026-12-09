// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file transcribe.cpp
/// \brief End-to-end Cohere Transcribe 2 Nano: wav -> chunks -> features -> encoder -> greedy decoder -> text.
///
///   transcribe MODEL_DIR --goldens DIR CLIP...   check against tools/dump_goldens.py's goldens, per clip:
///       features from the clip's audio vs mel.npy; the decoder on the reference's encoder output (enc.npy) vs its greedy ids
///       and first-step logits; the whole chain vs the reference's transcript. Exit 1 when a transcript differs.
///   transcribe MODEL_DIR WAV [--lang fr] [--json OUT]   transcribe a 16 kHz recording, one JSON segment per chunk
///       ({"language", "segments": [{"start", "end", "text"}]}).
///   transcribe MODEL_DIR WAV --bench-decode CACHE_DIR   decoding speed, unbatched vs greedy_batch, alternated (BENCH_ROUNDS,
///       BENCH_BATCHES="1 16"); the chunks' encoder outputs cached in CACHE_DIR
///
/// NPU build (-DCOHERE_NPU): the encoder's products on audio_gemm.xclbin, COHERE_GEMM_XCLBIN=<path>; or its blocks as one
/// chain, COHERE_ENC_DIR=<folder of cohere_enc.xclbin and cohere_enc.switches> (npu_backend.hpp).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../audio/cohere_asr_encoder.hpp"
#include "../audio/cohere_asr_mel.hpp"
#include "../decoder/cohere_asr_decoder.hpp"
#include "../decoder/cohere_asr_tokenizer.hpp"
#include "nlohmann/json.hpp"
#include "npy.hpp"
#include "wav.hpp"

#ifdef COHERE_NPU
#include "npu_backend.hpp"
#endif

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

struct engine {
    cohere_asr_mel mel;
    cohere_asr_encoder* enc = nullptr;
    cohere_asr_decoder* dec = nullptr;
    cohere_asr_tokenizer* tok = nullptr;
#ifdef COHERE_NPU
    cohere_asr_chain* pass = nullptr;   // the encoder side as one NPU pass (cohere_asr_chain::encode)
#endif
    double t_mel = 0, t_enc = 0, t_dec = 0;
    int max_new = 448;

    /// one chunk -> generated ids (prompt included)
    std::vector<int> chunk(const float* x, size_t n, const std::vector<int>& prompt, std::vector<float>* enc_out = nullptr) {
        auto t0 = clk::now();
        std::vector<float> f;
#ifdef COHERE_NPU
        const bool pcm = pass && pass->can_encode_pcm();   // the pass makes the features
#else
        const bool pcm = false;
#endif
        if (!pcm) f = mel.features(x, n);
        const int frames = mel.frames(n);
        t_mel += since(t0);
        t0 = clk::now();
#ifdef COHERE_NPU
        if (pass) {
            cohere_asr_chain::pass_out po;
            const int what = cohere_asr_chain::CROSS | (enc_out ? cohere_asr_chain::ENC : 0);
            if (pcm) pass->encode_pcm(x, n, what, po);
            else pass->encode(f.data(), frames, what, po);
            t_enc += since(t0);
            if (enc_out) *enc_out = po.enc;
            t0 = clk::now();
            dec->set_audio(po.ck.data(), po.cv.data(), po.tokens);
            std::vector<int> ids = dec->greedy(prompt, max_new);
            t_dec += since(t0);
            return ids;
        }
#endif
        cohere_asr_encoder::output o;
        enc->encode(f.data(), frames, o);
        t_enc += since(t0);
        if (enc_out) *enc_out = o.enc;
        t0 = clk::now();
        dec->set_audio(o.enc.data(), o.tokens);
        std::vector<int> ids = dec->greedy(prompt, max_new);
        t_dec += since(t0);
        return ids;
    }
};

double log_softmax_kl(const float* p_logits, const float* q_logits, int n) {   // KL(softmax(p) || softmax(q))
    auto lse = [n](const float* l) {
        const double m = *std::max_element(l, l + n);
        double s = 0;
        for (int i = 0; i < n; i++) s += std::exp(l[i] - m);
        return m + std::log(s);
    };
    const double lp = lse(p_logits), lq = lse(q_logits);
    double kl = 0;
    for (int i = 0; i < n; i++) {
        const double a = p_logits[i] - lp, b = q_logits[i] - lq;
        kl += std::exp(a) * (a - b);
    }
    return kl;
}

int run_goldens(engine& E, const std::string& gdir, char** clips, int nclips) {
    int differ = 0;
    for (int c = 0; c < nclips; c++) {
        const std::string clip = clips[c], dir = gdir + "/" + clip;
        nlohmann::json meta;
        std::ifstream(dir + "/meta.json") >> meta;
        const auto& g = meta["bf16"];
        // audio as dump_goldens.py cut it
        std::string src = meta["source"].get<std::string>();
        double s0 = -1, s1 = -1;
        if (const size_t at = src.rfind('@'); at != std::string::npos) {
            std::sscanf(src.c_str() + at + 1, "%lf:%lf", &s0, &s1);
            src = src.substr(0, at);
        }
        int sr = 0;
        std::vector<float> a = read_wav(src, &sr);
        if (sr != 16000) throw std::runtime_error(src + ": not 16 kHz");
        if (s0 >= 0) a = std::vector<float>(a.begin() + std::lround(s0 * sr), a.begin() + std::min<long>(std::lround(s1 * sr), (long)a.size()));
        std::printf("%s (%.2f s): %s\n", clip.c_str(), a.size() / 16000.0, g["text"].get<std::string>().c_str());

        // features
        const std::vector<float> f = E.mel.features(a.data(), a.size());
        const int frames = E.mel.frames(a.size());
        if (const char* dd = std::getenv("DUMP_DIR")) npy::save(std::string(dd) + "/" + clip + "_mel.npy", f.data(), {(long)frames, 128L});
        npy gm = npy::load(dir + "/mel.npy");
        double d2 = 0, n2 = 0, mx = 0;
        for (int t = 0; t < frames; t++)
            for (int m = 0; m < 128; m++) {
                const double d = f[(size_t)t * 128 + m] - gm.data[(size_t)t * 128 + m];
                d2 += d * d;
                n2 += (double)gm.data[(size_t)t * 128 + m] * gm.data[(size_t)t * 128 + m];
                mx = std::max(mx, std::fabs(d));
            }
        std::printf("  features   %d frames (golden %d valid): rel %.2e max|d| %.2e\n", frames, g["valid_frames"].get<int>(),
                    std::sqrt(d2 / n2), mx);

        // decoder on the reference's encoder output
        const std::vector<int> prompt = E.tok->prompt("fr");
        const std::vector<int> gprompt = g["prompt_ids"].get<std::vector<int>>(), gids = g["greedy_ids"].get<std::vector<int>>();
        if (prompt != gprompt) std::printf("  PROMPT DIFFERS from the golden's\n");
        npy genc = npy::load(dir + "/enc.npy"), gl0 = npy::load(dir + "/logits0.npy");
        auto t0 = clk::now();
        E.dec->set_audio(genc.data.data(), (int)genc.shape[0]);
        std::vector<float> l0;
        const std::vector<int> ids = E.dec->greedy(gprompt, E.max_new, &l0);
        const double td = since(t0);
        const int V = (int)l0.size();
        double ml = 0;
        for (int i = 0; i < V; i++) ml = std::max(ml, (double)std::fabs(l0[i] - gl0.data[i]));
        const int t_ours = (int)(std::max_element(l0.begin(), l0.end()) - l0.begin());
        const int t_ref = (int)(std::max_element(gl0.data.begin(), gl0.data.begin() + V) - gl0.data.begin());
        size_t same = 0;
        while (same < ids.size() && same < gids.size() && ids[same] == gids[same]) same++;
        std::printf("  decoder on golden enc: logits0 max|d| %.3f top1 %s KL %.2e; ids %s (%zu vs %zu, first diff at %zu); "
                    "%.0f ms (%.1f ms/token)\n",
                    ml, t_ours == t_ref ? "same" : "DIFF", log_softmax_kl(gl0.data.data(), l0.data(), V),
                    ids == gids ? "same" : "DIFFER", ids.size(), gids.size(), same, td * 1e3,
                    E.dec->step_seconds() * 1e3 / std::max<size_t>(1, ids.size() - 1));
        if (ids != gids) std::printf("    ours: %s\n", E.tok->decode(ids).c_str());

        // whole chain
        const std::vector<int> ids2 = E.chunk(a.data(), a.size(), prompt);
        const std::string text = E.tok->decode(ids2), ref = g["text"].get<std::string>();
        const bool ok = text == ref;
        differ += !ok;
        std::printf("  whole chain: %s%s%s\n", ok ? "same text" : "TEXT DIFFERS: ", ok ? "" : text.c_str(),
                    ids2 == gids ? " (same ids)" : "");
    }

    // batched decoding (greedy_batch) of all the clips' reference encoder outputs at once: the same ids as transformers'
    std::vector<npy> encs;
    std::vector<std::vector<int>> gold;
    std::vector<int> gprompt;
    for (int c = 0; c < nclips; c++) {
        const std::string dir = gdir + "/" + clips[c];
        nlohmann::json meta;
        std::ifstream(dir + "/meta.json") >> meta;
        encs.push_back(npy::load(dir + "/enc.npy"));
        gold.push_back(meta["bf16"]["greedy_ids"].get<std::vector<int>>());
        gprompt = meta["bf16"]["prompt_ids"].get<std::vector<int>>();
    }
    for (int B : {2, 16}) {
        size_t next = 0;
        std::vector<std::vector<int>> res(nclips);
        auto t0 = clk::now();
        E.dec->greedy_batch(
            B, gprompt, E.max_new,
            [&](bool, cohere_asr_decoder::chunk_in& c) {
                if (next >= encs.size()) return false;
                c = {(int)next, encs[next].data.data(), (int)encs[next].shape[0]};
                next++;
                return true;
            },
            [&](int id, std::vector<int> ids) { res[id] = std::move(ids); });
        size_t tokens = 0;
        int bad = 0;
        for (int c = 0; c < nclips; c++) {
            tokens += res[c].size() - gprompt.size();
            if (res[c] != gold[c]) {
                bad++;
                std::printf("  batch %d: %s ids DIFFER: %s\n", B, clips[c], E.tok->decode(res[c]).c_str());
            }
        }
        differ += bad;
        std::printf("batched decoding, batch %d: %s ids on %d clips, %.0f ms (%.2f ms per generated token)\n", B, bad ? "DIFFERENT" : "the same",
                    nclips, since(t0) * 1e3, since(t0) * 1e3 / std::max<size_t>(1, tokens));
    }
    return differ;
}

/// decoding speed on a recording's chunks: unbatched (set_audio + greedy per chunk) and greedy_batch, alternated `rounds`
/// times; the encoder outputs are cached in cache_dir (enc_<i>.npy) between runs
int bench_decode(engine& E, const std::string& wav, const std::string& lang, const std::string& cache_dir, int rounds,
                 const std::vector<int>& batches) {
    int sr = 0;
    const std::vector<float> a = read_wav(wav, &sr);
    if (sr != 16000) throw std::runtime_error("only 16 kHz input (resample first)");
    std::vector<npy> encs;
    for (const auto& [b, e] : E.mel.chunks(a.data(), a.size())) {
        const std::string f = cache_dir + "/enc_" + std::to_string(encs.size()) + ".npy";
        if (std::ifstream(f).good()) {
            encs.push_back(npy::load(f));
            continue;
        }
        const std::vector<float> ft = E.mel.features(a.data() + b, e - b);
        cohere_asr_encoder::output o;
        E.enc->encode(ft.data(), E.mel.frames(e - b), o);
        npy::save(f, o.enc.data(), {(long)o.tokens, 768L});
        encs.push_back(npy::load(f));
    }
    const std::vector<int> prompt = E.tok->prompt(lang);
    std::vector<std::vector<int>> ref;
    int differ = 0;
    for (int round = 0; round < rounds; round++)
        for (int B : batches) {
            std::vector<std::vector<int>> res(encs.size());
            auto t0 = clk::now();
            if (B <= 1) {
                for (size_t c = 0; c < encs.size(); c++) {
                    E.dec->set_audio(encs[c].data.data(), (int)encs[c].shape[0]);
                    res[c] = E.dec->greedy(prompt, E.max_new);
                }
            } else {
                size_t next = 0;
                E.dec->greedy_batch(
                    B, prompt, E.max_new,
                    [&](bool, cohere_asr_decoder::chunk_in& c) {
                        if (next >= encs.size()) return false;
                        c = {(int)next, encs[next].data.data(), (int)encs[next].shape[0]};
                        next++;
                        return true;
                    },
                    [&](int id, std::vector<int> ids) { res[id] = std::move(ids); });
            }
            const double t = since(t0);
            size_t tokens = 0;
            for (const auto& r : res) tokens += r.size() - prompt.size();
            if (ref.empty()) ref = res;
            const bool same = res == ref;
            differ += !same;
            std::printf("round %d, batch %2d: %zu chunks, %zu tokens, %.2f s, %.2f ms per token%s\n", round, B, encs.size(), tokens, t,
                        t * 1e3 / tokens, same ? "" : ", IDS DIFFER from the first run");
            std::fflush(stdout);
        }
    return differ;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL_DIR --goldens DIR CLIP...\n       %s MODEL_DIR WAV [--lang fr] [--json OUT]\n", argv[0],
                     argv[0]);
        return 2;
    }
    const std::string model = argv[1];
    auto t0 = clk::now();
#ifdef COHERE_NPU
    npu_backend nb(model + "/model.safetensors");   // COHERE_ENC_DIR (the chain) or COHERE_GEMM_XCLBIN
    cohere_asr_encoder enc(model + "/model.safetensors", {}, nb.gemm.get(), false, nb.chain.get());
#else
    cohere_asr_encoder enc(model + "/model.safetensors");
#endif
    cohere_asr_decoder dec(model + "/model.safetensors");
    cohere_asr_tokenizer tok(model + "/tokenizer.json");
    engine E;
    E.enc = &enc;
    E.dec = &dec;
    E.tok = &tok;
#ifdef COHERE_NPU
    {   // COHERE_ASR_PASS=0: the chain's blocks only, as before
        const char* p = std::getenv("COHERE_ASR_PASS");
        if (nb.chain && (!p || *p != '0') && nb.chain->can_encode(cohere_asr_chain::CROSS)) E.pass = nb.chain.get();
        std::fprintf(stderr, "encoder: %s\n", E.pass ? (E.pass->can_encode_pcm() ? "one NPU pass from the samples" : "one NPU pass")
                                                 : nb.chain ? "chain" : "products on the NPU");
    }
#endif
    std::fprintf(stderr, "load %.1f s\n", since(t0));

    if (std::string(argv[2]) == "--goldens") {
        if (argc < 5) return 2;
        const int differ = run_goldens(E, argv[3], argv + 4, argc - 4);
        std::printf("%s\n", differ ? "TRANSCRIPTS DIFFER" : "ALL TRANSCRIPTS MATCH");
        return differ ? 1 : 0;
    }

    std::string lang = "fr", json_out, bench;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--lang") lang = argv[i + 1];
        else if (std::string(argv[i]) == "--json") json_out = argv[i + 1];
        else if (std::string(argv[i]) == "--bench-decode") bench = argv[i + 1];
    }
    if (!bench.empty()) {   // --bench-decode CACHE_DIR: unbatched vs batched decoding speed (BENCH_ROUNDS, BENCH_BATCHES="1 16")
        std::vector<int> batches;
        std::istringstream bs(std::getenv("BENCH_BATCHES") ? std::getenv("BENCH_BATCHES") : "1 16");
        for (int b; bs >> b;) batches.push_back(b);
        const int rounds = std::getenv("BENCH_ROUNDS") ? std::atoi(std::getenv("BENCH_ROUNDS")) : 3;
        return bench_decode(E, argv[2], lang, bench, rounds, batches) ? 1 : 0;
    }
    int sr = 0;
    const std::vector<float> a = read_wav(argv[2], &sr);
    if (sr != 16000) throw std::runtime_error("only 16 kHz input (resample first)");
    const std::vector<int> prompt = tok.prompt(lang);
    t0 = clk::now();
    const auto chunks = E.mel.chunks(a.data(), a.size());
    std::vector<std::string> texts;
    nlohmann::json segs = nlohmann::json::array();
    int tokens = 0;
    for (const auto& [b, e] : chunks) {
        const std::vector<int> ids = E.chunk(a.data() + b, e - b, prompt);
        tokens += (int)(ids.size() - prompt.size());
        const std::string t = tok.decode(ids);
        texts.push_back(t);
        std::printf("[%7.2f-%7.2f] %s\n", b / 16000.0, e / 16000.0, t.c_str());
        std::fflush(stdout);
        segs.push_back({{"start", std::round(b / 160.0) / 100.0}, {"end", std::round(e / 160.0) / 100.0}, {"text", t}});
    }
    const double total = since(t0), dur = a.size() / 16000.0;
    std::fprintf(stderr, "%.1f s audio, %zu chunks, %d tokens: %.2f s (features %.2f, encoder %.2f, decoder %.2f), RTFx %.1f\n", dur,
                 chunks.size(), tokens, total, E.t_mel, E.t_enc, E.t_dec, dur / total);
    if (!json_out.empty()) {
        nlohmann::json j = {{"language", lang}, {"segments", segs}};
        std::ofstream(json_out) << j.dump(1) << "\n";
    }
    return 0;
}
