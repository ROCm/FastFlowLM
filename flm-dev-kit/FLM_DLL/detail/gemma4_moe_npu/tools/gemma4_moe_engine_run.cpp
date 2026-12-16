// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host harness for the gemma4_moe engine: load a package (config.json + model.q4nx), prefill token ids, write the
// last-position logits and optionally run greedy decode on the NPU.
//
//   gemma4_moe_engine_run --pkg <dir> --ids-file <file> --xclbin-root <dir> [--logits-out <file>] [--greedy N]
//                         [--max-length L] [--teacher <file> --logits-trace <file>] [--ckpt-test] [--state-test]
//     ids-file: whitespace separated token ids (one prompt)
//     xclbin-root: directory holding xclbins/<package dir name>/{layer,lm_head}.xclbin
//     logits-out: float32 little endian, vocab values
//     teacher: token ids fed through decode after the prompt; logits-trace gets the logits of every step
//   prints: load_ms, prefill_ms, decode tok/s, and the greedy token ids on one line ("greedy: ...")
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "models/gemma4_moe/gemma4_moe_npu.hpp"
#include "npu_utils/npu_utils.hpp"

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char** argv) {
    std::string pkg, ids_file, logits_out, xroot, teacher_file, trace_out;
    int greedy = 0, max_length = 4096, prefill_runs = 1;
    int eos_token_id = 106;   // <turn|>
    bool ckpt_test = false, state_test = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--pkg") pkg = next();
        else if (a == "--ids-file") ids_file = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--greedy") greedy = std::stoi(next());
        else if (a == "--max-length") max_length = std::stoi(next());
        else if (a == "--prefill-runs") prefill_runs = std::stoi(next());   // the prompt N times from an empty context (the last one is kept)
        else if (a == "--xclbin-root") xroot = next();
        else if (a == "--eos-token") eos_token_id = std::stoi(next());
        else if (a == "--teacher") teacher_file = next();
        else if (a == "--logits-trace") trace_out = next();
        else if (a == "--ckpt-test") ckpt_test = true;     // checkpoint after the prefill, decode N, restore, decode N again: must match
        else if (a == "--state-test") state_test = true;   // read_state after the prefill, decode N, write_state, decode N again: must match
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (pkg.empty() || ids_file.empty() || xroot.empty()) {
        std::fprintf(stderr, "usage: %s --pkg DIR --ids-file F --xclbin-root DIR [--logits-out F] [--greedy N] [--max-length L]\n", argv[0]);
        return 2;
    }

    std::vector<int> ids;
    { std::ifstream f(ids_file); int v; while (f >> v) ids.push_back(v); }
    if (ids.empty()) { std::fprintf(stderr, "no ids in %s\n", ids_file.c_str()); return 2; }

    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    { std::ifstream cf(std::filesystem::path(pkg) / "config.json"); cfg._json_config = nlohmann::json::parse(cf); }
    cfg._json_config["is_vlm"] = false;
    cfg._json_config["is_audio"] = false;

    auto t = std::chrono::steady_clock::now();
    Q4NX q4nx(pkg);
    flm_rt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    gemma4_moe_npu engine(cfg, &npu, max_length);
    engine.load_weights(q4nx);
    std::fprintf(stderr, "load_ms,%.0f\n", ms_since(t));

    for (int r = 1; r < prefill_runs; r++) {
        t = std::chrono::steady_clock::now();
        engine.prefill(ids);
        std::fprintf(stderr, "prefill_ms,%.0f,tokens,%zu,run,%d\n", ms_since(t), ids.size(), r);
        engine.clear_context();
    }
    t = std::chrono::steady_clock::now();
    buffer<bf16> logits = engine.prefill(ids);
    std::fprintf(stderr, "prefill_ms,%.0f,tokens,%zu\n", ms_since(t), ids.size());

    auto write_f32 = [](std::ofstream& fo, buffer<bf16>& l) {
        std::vector<float> f(l.size());
        for (size_t i = 0; i < l.size(); i++) f[i] = (float)l[i];
        fo.write(reinterpret_cast<const char*>(f.data()), f.size() * sizeof(float));
    };
    if (!logits_out.empty()) {
        std::ofstream fo(logits_out, std::ios::binary);
        write_f32(fo, logits);
    }
    auto argmax = [](buffer<bf16>& l) {
        size_t best = 0;
        float bv = (float)l[0];
        for (size_t i = 1; i < l.size(); i++) { float v = (float)l[i]; if (v > bv) { bv = v; best = i; } }
        return (int)best;
    };
    auto decode = [&](int first, int n, int eos) {
        std::vector<int> tokens;
        if (n <= 0) return tokens;
        tokens.push_back(first);
        while ((int)tokens.size() < n && tokens.back() != eos) {
            buffer<bf16> l = engine.forward(tokens.back());
            tokens.push_back(argmax(l));
        }
        return tokens;
    };

    if (!teacher_file.empty()) {
        // teacher forcing: the logits after each forced token, for comparing two engines step by step
        std::vector<int> forced;
        { std::ifstream f(teacher_file); int v; while (f >> v) forced.push_back(v); }
        std::ofstream fo(trace_out, std::ios::binary);
        if (!fo) { std::fprintf(stderr, "cannot open logits trace %s\n", trace_out.c_str()); return 2; }
        t = std::chrono::steady_clock::now();
        for (int id : forced) {
            buffer<bf16> l = engine.forward(id);
            write_f32(fo, l);
        }
        std::fprintf(stderr, "teacher_ms,%.0f,tokens,%zu\n", ms_since(t), forced.size());
        return 0;
    }

    if (ckpt_test || state_test) {
        const int first = argmax(logits);
        const int at = engine.get_current_context_length();
        std::vector<int> runs[2];
        if (ckpt_test) {
            engine.checkpoint();
            runs[0] = decode(first, greedy, -1);
            engine.restore();
            runs[1] = decode(first, greedy, -1);
        } else {
            auto st = engine.new_state();
            if (engine.read_state(*st, 0) != at) { std::fprintf(stderr, "read_state failed\n"); return 1; }
            runs[0] = decode(first, greedy, -1);
            if (engine.write_state(*st) != at) { std::fprintf(stderr, "write_state failed\n"); return 1; }
            runs[1] = decode(first, greedy, -1);
        }
        std::printf("run1:"); for (int v : runs[0]) std::printf(" %d", v);
        std::printf("\nrun2:"); for (int v : runs[1]) std::printf(" %d", v);
        std::printf("\n%s\n", runs[0] == runs[1] ? "RESTORE_OK" : "RESTORE_MISMATCH");
        return runs[0] == runs[1] ? 0 : 1;
    }

    t = std::chrono::steady_clock::now();
    const auto out = decode(argmax(logits), greedy, eos_token_id);
    if (greedy > 0) {
        const double ms = ms_since(t);
        // the first token comes from the prefill: out.size() - 1 forward() calls
        const size_t steps = out.size() > 1 ? out.size() - 1 : 0;
        std::fprintf(stderr, "decode_ms,%.0f,tokens,%zu,tok_s,%.2f\n", ms, steps, steps * 1000.0 / std::max(ms, 1e-3));
        std::printf("greedy:");
        for (int v : out) std::printf(" %d", v);
        std::printf("\n");
    }
    return 0;
}
