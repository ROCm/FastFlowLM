// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dec_chain_test.cpp
/// \brief cohere_asr_dec_chain (the decoder's batched step on the NPU) against transformers' greedy ids on the goldens:
///   dec_chain_test MODEL_DIR DEC_DIR GOLDENS CLIP... [--batch B] [--also XCLBIN]...
///   dec_chain_test MODEL_DIR DEC_DIR - - --cache DIR [--out FILE] [--batch B]     timing on cached encoder outputs
/// DEC_DIR holds cohere_dec.xclbin and cohere_dec.switches (FLM_Xclbin/cohere_asr/dec_one/build.sh). The clips
/// go through `B` slots (default 2, so slots are reused), with the control loop the engine would run.
#include <cstdio>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "../decoder/cohere_asr_tokenizer.hpp"
#include "../npu/cohere_asr_dec_chain.hpp"
#include "npy.hpp"
#include "nlohmann/json.hpp"

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL_DIR DEC_DIR GOLDENS CLIP... [--batch B]\n", argv[0]);
        return 2;
    }
    const std::string model = argv[1], dir = argv[2], goldens = argv[3];
    std::vector<std::string> clips;
    int B = 2, max_new = 448;
    std::string cache, out;   // --cache DIR: the chunks are DIR/enc_0.npy, enc_1.npy, ... (GOLDENS and CLIP ignored); --out FILE: their text
    std::vector<std::string> also;   // --also XCLBIN: more hardware contexts held open meanwhile (the encoder's, a chat model's)
    for (int i = 4; i < argc; i++) {
        if (std::string(argv[i]) == "--batch") B = std::stoi(argv[++i]);
        else if (std::string(argv[i]) == "--also") also.push_back(argv[++i]);
        else if (std::string(argv[i]) == "--cache") cache = argv[++i];
        else if (std::string(argv[i]) == "--out") out = argv[++i];
        else clips.push_back(argv[i]);
    }
    cohere_asr_tokenizer tok(model + "/tokenizer.json");
    const std::vector<int> prompt = tok.prompt("fr");
    std::vector<std::vector<float>> encs;
    std::vector<std::vector<int>> gold;
    for (int i = 0; !cache.empty(); i++) {
        const std::string f = cache + "/enc_" + std::to_string(i) + ".npy";
        if (!std::ifstream(f)) break;
        encs.push_back(npy::load(f).data);
    }
    if (!cache.empty()) clips.assign(encs.size(), "");
    for (const auto& c : clips) {
        if (!cache.empty()) break;
        encs.push_back(npy::load(goldens + "/" + c + "/enc.npy").data);
        nlohmann::json meta;
        std::ifstream(goldens + "/" + c + "/meta.json") >> meta;
        gold.push_back(meta["bf16"]["greedy_ids"].get<std::vector<int>>());
    }

    xrt::device device{0};
    npu_xclbin_manager npu{npu_device::device_npu2, &device, false};
    for (const auto& x : also) npu.register_xclbin(x), std::printf("context of %s\n", x.c_str());
    cohere_asr_dec_chain dec(npu.register_xclbin(dir + "/cohere_dec.xclbin"), dir + "/cohere_dec.switches", model + "/model.safetensors", B);

    struct slot { int chunk = -1; size_t next = 0; std::vector<int> ids; };
    std::vector<slot> S(B);
    std::deque<int> waiting;
    for (int i = 0; i < (int)clips.size(); i++) waiting.push_back(i);
    std::vector<std::vector<int>> result(clips.size());
    auto load = [&](int r) {
        S[r].chunk = waiting.front();
        waiting.pop_front();
        S[r].next = 0;
        S[r].ids = prompt;
        dec.set_audio(r, encs[S[r].chunk].data(), (int)(encs[S[r].chunk].size() / 768));
    };
    int active = 0;
    for (int r = 0; r < B && !waiting.empty(); r++) load(r), active++;
    std::vector<int> tokens(B), ids(B);
    long generated = 0;
    while (active > 0) {
        for (int r = 0; r < B; r++) tokens[r] = S[r].chunk >= 0 ? S[r].ids[S[r].next] : -1;
        dec.step(tokens.data(), ids.data());
        for (int r = 0; r < B; r++) {
            slot& s = S[r];
            if (s.chunk < 0 || ++s.next < s.ids.size()) continue;
            s.ids.push_back(ids[r]);
            generated++;
            if (ids[r] == tok.eos() || (int)(s.ids.size() - prompt.size()) >= max_new) {
                result[s.chunk] = s.ids;
                s.chunk = -1;
                active--;
                if (!waiting.empty()) load(r), active++;
            }
        }
    }
    int differ = 0;
    if (!out.empty()) {
        std::ofstream of(out);
        for (const auto& r : result) of << tok.decode(r) << "\n";
    }
    for (size_t c = 0; c < clips.size() && cache.empty(); c++) {
        const bool eq = result[c] == gold[c];
        differ += !eq;
        std::printf("%s: %zu ids, %s transformers' (%zu)\n", clips[c].c_str(), result[c].size(), eq ? "the same as" : "DIFFER from", gold[c].size());
    }
    const auto t = dec.total_timing();
    std::printf("%d slots, %ld steps, %ld generated tokens: device %.2f ms per step, host %.2f ms per step (of it sequences %.2f), chunk setup %.3f s\n",
                B, t.steps, generated, t.device * 1e3 / t.steps, t.host * 1e3 / t.steps, t.sequences * 1e3 / t.steps, t.audio);
    std::printf("steps %.3f s = %.2f ms per step, %.3f ms per generated token\n", t.device + t.host, (t.device + t.host) * 1e3 / t.steps,
                (t.device + t.host) * 1e3 / generated);
    if (cache.empty()) std::printf("%s\n", differ ? "TRANSCRIPTS DIFFER" : "ALL TRANSCRIPTS MATCH");
    return differ ? 1 : 0;
}
