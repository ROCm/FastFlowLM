// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Engine-level harness for bonsai_npu, on token ids (no tokenizer, no AutoModel).
//
//   bonsai_run <pkg_dir> <xclbin_root> tf <requests.txt> <out.jsonl> [--topk K] [--full out.bin] [--max-length N]
//              [--grow-to N]
//   bonsai_run <pkg_dir> <xclbin_root> gen <requests.txt> <out.txt> [--tokens N] [--max-length N]
//   bonsai_run <pkg_dir> <xclbin_root> speed <ctx,ctx,...> <out.csv> [--tokens N] [--max-length N]
//
// requests.txt: one request per line, "<key> P <prompt ids> R <reference ids>".
// tf:    teacher forced. The prompt minus its last token is prefilled (host), then the last prompt
//        token and every reference token but the last go through forward() one by one; the logits
//        before reference token i are scored. One JSON line per request:
//        {"key":..,"top":[[[id,logprob],..],..],"argmax":[..]}; log-softmax over the first vocab_size.
//        --full: every scored row of bf16 logits too ([positions][vocab_size], request order).
//        --grow-to: after the first request, update_max_length(N) (the context grows, as in /set ctx-len).
// gen:   greedy (argmax) after the prompt, N tokens or until EOS 151645; "<key> <ids>" per line.
// speed: for each context length C, prefill C tokens, then N decode tokens; ms per token and the
//        engine's host time per token (before submit / waiting / after).
// BONSAI_HOST=1 in the environment runs decode and lm_head on the host.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lm_config.hpp"
#include "models/bonsai/bonsai_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

struct request {
    std::string key;
    std::vector<int> prompt;
    std::vector<int> ref;
};

static std::vector<request> read_requests(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<request> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        request r;
        ss >> r.key;
        std::string tok;
        std::vector<int>* dst = nullptr;
        while (ss >> tok) {
            if (tok == "P") dst = &r.prompt;
            else if (tok == "R") dst = &r.ref;
            else if (dst) dst->push_back(std::stoi(tok));
            else throw std::runtime_error("request " + r.key + ": id before P/R");
        }
        if (r.prompt.empty()) throw std::runtime_error("request " + r.key + ": empty prompt");
        out.push_back(r);
    }
    return out;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

static int argmax(const buffer<bf16>& logits, int vocab) {
    int best = 0;
    float bv = (float)logits[0];
    for (int i = 1; i < vocab; i++) {
        const float v = (float)logits[i];
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return best;
}

/// @brief log-softmax top-k (double precision) of the first vocab logits
static void top_logprobs(const buffer<bf16>& logits, int vocab, int k, std::vector<std::pair<int, double>>& out) {
    double mx = -1e300;
    for (int i = 0; i < vocab; i++) mx = std::max(mx, (double)(float)logits[i]);
    double sum = 0.0;
    for (int i = 0; i < vocab; i++) sum += std::exp((double)(float)logits[i] - mx);
    const double lse = mx + std::log(sum);
    std::vector<int> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float va = (float)logits[a];
        const float vb = (float)logits[b];
        return va > vb || (va == vb && a < b);
    });
    out.clear();
    for (int i = 0; i < k; i++) out.push_back({idx[i], (double)(float)logits[idx[i]] - lse});
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s pkg_dir xclbin_root tf|gen|speed <in> <out> [options]\n", argv[0]);
        return 2;
    }
    std::string pkg = argv[1];
    const std::string xroot = argv[2];
    const std::string mode = argv[3];
    const std::string in_arg = argv[4];
    const std::string out_path = argv[5];
    int topk = 20;
    int tokens = 64;
    int max_length = 10240;
    int grow_to = 0;
    std::string full_path;
    for (int i = 6; i < argc; i++) {
        const std::string a = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "%s needs a value\n", a.c_str());
            return 2;
        }
        const std::string v = argv[++i];
        if (a == "--topk") topk = std::stoi(v);
        else if (a == "--tokens") tokens = std::stoi(v);
        else if (a == "--max-length") max_length = std::stoi(v);
        else if (a == "--full") full_path = v;
        else if (a == "--grow-to") grow_to = std::stoi(v);
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    {
        std::filesystem::path p = std::filesystem::absolute(pkg).lexically_normal();
        if (p.filename().empty()) p = p.parent_path();
        pkg = p.string();
    }

    flm_rt::device device(0);
    npu_xclbin_manager npu(npu_device::device_npu2, &device, false);
    LM_Config cfg;
    cfg.model_path = pkg;
    cfg.model_name = std::filesystem::path(pkg).filename().string();
    cfg.exec_path = xroot;
    {
        std::ifstream cf(std::filesystem::path(pkg) / "config.json");
        cfg._json_config = nlohmann::json::parse(cf);
        cfg._json_config["is_vlm"] = false;
        cfg._json_config["is_audio"] = false;
        cfg.flm_version = cfg._json_config.value("flm_version", std::string("0.0.0"));
    }
    const int vocab = cfg._json_config["vocab_size"].get<int>();
    const int eos = 151645;

    auto t_load = std::chrono::steady_clock::now();
    Q4NX q4nx(pkg);
    bonsai_npu engine(cfg, &npu, max_length);
    engine.load_weights(q4nx);
    std::fprintf(stderr, "load_ms,%.0f decode_on_npu,%d\n", ms_since(t_load), (int)engine.decode_on_npu());

    if (mode == "tf" || mode == "gen") {
        const std::vector<request> reqs = read_requests(in_arg);
        std::ofstream out(out_path);
        std::ofstream full;
        if (!full_path.empty()) full.open(full_path, std::ios::binary);
        std::vector<std::pair<int, double>> top;
        for (size_t n = 0; n < reqs.size(); n++) {
            const request& r = reqs[n];
            if (n == 1 && grow_to > 0) engine.update_max_length((uint32_t)grow_to);
            const auto t0 = std::chrono::steady_clock::now();
            engine.clear_context();
            std::vector<int> head(r.prompt.begin(), r.prompt.end() - 1);
            if (!head.empty()) engine.prefill(head);
            const double prefill_ms = ms_since(t0);
            const auto t1 = std::chrono::steady_clock::now();
            int fed = r.prompt.back();
            int steps = 0;
            if (mode == "tf") {
                out << "{\"key\":\"" << r.key << "\",\"top\":[";
                std::vector<int> am;
                for (size_t i = 0; i < r.ref.size(); i++) {
                    buffer<bf16> logits = engine.forward(fed);
                    steps++;
                    top_logprobs(logits, vocab, topk, top);
                    am.push_back(argmax(logits, vocab));
                    if (full.is_open()) full.write(reinterpret_cast<const char*>(logits.data()), (size_t)vocab * sizeof(bf16));
                    out << (i ? "," : "") << "[";
                    for (int j = 0; j < topk; j++) {
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), "%s[%d,%.9g]", j ? "," : "", top[j].first, top[j].second);
                        out << buf;
                    }
                    out << "]";
                    fed = r.ref[i];
                }
                out << "],\"argmax\":[";
                for (size_t i = 0; i < am.size(); i++) out << (i ? "," : "") << am[i];
                out << "]}\n";
            } else {
                out << r.key;
                for (int i = 0; i < tokens; i++) {
                    buffer<bf16> logits = engine.forward(fed);
                    steps++;
                    fed = argmax(logits, vocab);
                    out << " " << fed;
                    if (fed == eos) break;
                }
                out << "\n";
            }
            out.flush();
            std::fprintf(stderr, "%s,prompt %zu,prefill_ms %.0f,steps %d,decode_ms_per_token %.2f\n", r.key.c_str(),
                         r.prompt.size(), prefill_ms, steps, steps ? ms_since(t1) / steps : 0.0);
        }
        return 0;
    }

    if (mode == "speed") {
        std::vector<int> ctxs;
        {
            std::stringstream ss(in_arg);
            std::string c;
            while (std::getline(ss, c, ',')) ctxs.push_back(std::stoi(c));
        }
        std::ofstream out(out_path);
        out << "ctx,tokens,ms_per_token,median_ms,min_ms,max_ms,host_before_us,wait_us,host_after_us,prefill_ms\n";
        for (int ctx : ctxs) {
            engine.clear_context();
            std::vector<int> ids(ctx);
            for (int i = 0; i < ctx; i++) ids[i] = 1000 + (i * 7919) % 100000;
            const auto t0 = std::chrono::steady_clock::now();
            if (ctx > 0) engine.prefill(ids);
            const double prefill_ms = ms_since(t0);
            int fed = 1000;
            for (int w = 0; w < 4; w++) fed = argmax(engine.forward(fed), vocab);
            engine.reset_decode_profile();
            std::vector<double> per;
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < tokens; i++) {
                const auto ts = std::chrono::steady_clock::now();
                fed = argmax(engine.forward(fed), vocab);
                per.push_back(ms_since(ts));
            }
            const double total = ms_since(t1);
            double before = 0.0, wait = 0.0, after = 0.0;
            long n = 0;
            engine.decode_profile(before, wait, after, n);
            std::vector<double> sorted = per;
            std::sort(sorted.begin(), sorted.end());
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%d,%d,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.0f\n", ctx, tokens, total / tokens,
                          sorted[sorted.size() / 2], sorted.front(), sorted.back(), n ? before / n : 0.0,
                          n ? wait / n : 0.0, n ? after / n : 0.0, prefill_ms);
            out << buf;
            out.flush();
            std::fprintf(stderr, "%s", buf);
        }
        return 0;
    }
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 2;
}
