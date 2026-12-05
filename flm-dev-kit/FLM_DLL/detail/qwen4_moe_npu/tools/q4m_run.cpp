// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file q4m_run.cpp
/// \brief the host model alone (no NPU, no engine library) over prompt ids
/// \note Usage: q4m_run [options] <model_dir> <prompt_ids.json> [out.txt] [prompt keys ...]
///       model_dir holds config.json, model.q4nx and the n-gram table (ple.table_file). prompt_ids.json maps a key to
///       {"ids": [...]}. Checks config.json and loads the model, then writes one line per prompt position.
///       Default (rows): <key> <pos> <id> <16 n-gram rows> <sum(embed row)> <sum(n-gram row)> <sum((j + 1) n-gram row[j])>
///         sums in double over j = 0 .. 2047 in order (the cross-check against the GGUF files reads them back).
///       --logits: <key> <pos> <id>:<logprob> x 100, the next-token distribution after pos, most likely first
///       --chunk N    tokens per forward pass (default 512)
///       --max-len N  cache length (default 4096)
///       --npu X      run the decode products (passes of one token) on the NPU with decode.xclbin X (XRT builds);
///                    Q4M_NPU_PROF=1 prints the per-product profile after every prompt
///       --prefill X  with --npu: run the products of passes of more than one token on the NPU with the prefill
///                    overlay X (FLM_Xclbin/Qwen4/prefill_overlay)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "../qwen4_moe_host.hpp"
#ifndef FLM_USE_HRX
#include "../qwen4_moe_decode.hpp"
#include "../qwen4_moe_prefill.hpp"
#include "npu_utils/npu_utils.hpp"
#endif

using namespace q4m;

namespace {

/// \brief the rows line of every position (no forward pass)
size_t write_rows(const model& m, const std::string& key, const std::vector<int>& ids, FILE* out) {
    std::vector<float> emb(D), ple(PLE_DIM);
    for (size_t i = 0; i < ids.size(); ++i) {
        const int prev[PLE_NGRAM - 1] = {i >= 1 ? ids[i - 1] : -1, i >= 2 ? ids[i - 2] : -1};
        int32_t rows[PLE_HEADS];
        m.ple().hash(ids[i], prev, rows);
        m.ple().gather(rows, ple.data());
        m.embed_token(ids[i], emb.data());
        double se = 0, sp = 0, sw = 0;
        for (int j = 0; j < D; ++j) se += emb[j];
        for (int j = 0; j < PLE_DIM; ++j) {
            sp += ple[j];
            sw += (double)(j + 1) * ple[j];
        }
        std::fprintf(out, "%s %zu %d", key.c_str(), i, ids[i]);
        for (int h = 0; h < PLE_HEADS; ++h) std::fprintf(out, " %d", rows[h]);
        std::fprintf(out, " %.9e %.9e %.9e\n", se, sp, sw);
    }
    return ids.size();
}

/// \brief the top-100 log-probabilities after every position; decode > 0: the last decode positions one token per pass
///        (timed alone), the ones before in passes of chunk tokens (top-100 of the last decode positions only)
size_t write_logits(model& m, const std::string& key, const std::vector<int>& ids, FILE* out, int decode, int chunk) {
    std::vector<int> idx(VOCAB);
    m.reset();
    int first = 0;
    if (decode > 0) {
        first = std::max(0, (int)ids.size() - decode);
        if (first > 0) {
            const auto tp = std::chrono::steady_clock::now();
            m.run(ids.data(), first, nullptr);
            std::fprintf(stderr, "%s prefill of %d tokens: %.1f ms\n", key.c_str(), first,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count());
        }
        m.set_chunk(1);
    }
    const auto t0 = std::chrono::steady_clock::now();
    m.run_all(ids.data() + first, (int)ids.size() - first, [&](int p, const float* lg) {
        const int pos = first + p;
        float mx = lg[0];
        for (int i = 1; i < VOCAB; ++i) mx = std::max(mx, lg[i]);
        double s = 0;
        for (int i = 0; i < VOCAB; ++i) s += std::exp((double)lg[i] - mx);
        const float lse = mx + (float)std::log(s);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 100, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        std::fprintf(out, "%s %d", key.c_str(), pos);
        for (int k = 0; k < 100; ++k) std::fprintf(out, " %d:%.6f", idx[k], lg[idx[k]] - lse);
        std::fprintf(out, "\n");
    });
    std::fflush(out);
    if (decode > 0) {
        const int n = (int)ids.size() - first;
        std::fprintf(stderr, "%s decode of %d tokens after %d: %.1f ms/token\n", key.c_str(), n, first,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / std::max(n, 1));
        m.set_chunk(chunk);
    }
    return ids.size();
}

}  // namespace

int main(int argc, char** argv) {
    bool logits = false;
    int chunk = 512, max_len = 4096, decode = 0;
    std::string npu, prefill;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--logits") logits = true;
        else if (a == "--npu" && i + 1 < argc) npu = argv[++i];
        else if (a == "--prefill" && i + 1 < argc) prefill = argv[++i];
        else if (a == "--chunk" && i + 1 < argc) chunk = std::stoi(argv[++i]);
        else if (a == "--max-len" && i + 1 < argc) max_len = std::stoi(argv[++i]);
        else if (a == "--decode" && i + 1 < argc) decode = std::stoi(argv[++i]);
        else args.push_back(a);
    }
    if (args.size() < 2) {
        std::fprintf(stderr, "usage: %s [--logits] [--chunk N] [--max-len N] [--decode N] <model_dir> <prompt_ids.json> [out.txt] [prompt keys ...]\n",
                     argv[0]);
        return 2;
    }
    const std::string dir = args[0];
    try {
        std::ifstream cf(dir + "/config.json");
        if (!cf) throw std::runtime_error("no config.json in " + dir);
        const auto config = nlohmann::json::parse(cf);
        check_config(config.contains("text_config") ? config["text_config"] : config);
        std::printf("config.json: ok\n");

        model m;
        const auto t0 = std::chrono::steady_clock::now();
        m.load(dir + "/model.q4nx");
        m.set_max_length(max_len);
        m.set_chunk(chunk);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("model.q4nx: %d tensors located (all), n-gram table %zu rows, load %.0f ms\n", m.tensors_located(),
                    m.ple().rows(), ms);

#ifndef FLM_USE_HRX
        std::unique_ptr<xrt::device> dev;
        std::unique_ptr<npu_xclbin_manager> mgr;
        std::unique_ptr<npu_decode> nd;
        std::unique_ptr<npu_prefill> np;
        if (!prefill.empty() && npu.empty()) throw std::runtime_error("--prefill needs --npu (the weights are the decode's)");
        if (!npu.empty()) {
            const auto tn = std::chrono::steady_clock::now();
            dev = std::make_unique<xrt::device>(0);
            mgr = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, dev.get(), false);
            nd = std::make_unique<npu_decode>(*mgr, npu, m.w());
            m.set_backend(nd.get());
            std::printf("npu decode: %.2f GB of weights, setup %.1f s\n", nd->weight_bytes() / 1e9,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tn).count());
            if (!prefill.empty()) {
                np = std::make_unique<npu_prefill>(*mgr, prefill, *nd);
                m.set_prefill_backend(np.get());
                std::printf("npu prefill: %s\n", prefill.c_str());
            }
        }
        const bool prof = std::getenv("Q4M_NPU_PROF") != nullptr;
#else
        if (!npu.empty() || !prefill.empty()) throw std::runtime_error("--npu / --prefill need an XRT build");
#endif

        std::ifstream pf(args[1]);
        if (!pf) throw std::runtime_error("cannot open " + args[1]);
        const auto prompts = nlohmann::json::parse(pf);
        std::vector<std::string> keys(args.begin() + std::min<size_t>(3, args.size()), args.end());
        if (keys.empty())
            for (auto it = prompts.begin(); it != prompts.end(); ++it) keys.push_back(it.key());

        FILE* out = args.size() > 2 ? std::fopen(args[2].c_str(), "w") : stdout;
        if (!out) throw std::runtime_error("cannot write " + args[2]);
        size_t positions = 0;
        const auto t1 = std::chrono::steady_clock::now();
        for (const auto& key : keys) {
            const std::vector<int> ids = prompts[key]["ids"].get<std::vector<int>>();
            const auto tk = std::chrono::steady_clock::now();
            positions += logits ? write_logits(m, key, ids, out, decode, chunk) : write_rows(m, key, ids, out);
            if (logits)
                std::fprintf(stderr, "%s %zu tokens %.1f s\n", key.c_str(), ids.size(),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - tk).count());
#ifndef FLM_USE_HRX
            if (np && prof) {
                const int pre = decode > 0 ? std::max(0, (int)ids.size() - decode) : (int)ids.size();
                if (pre > 1) np->print_profile((pre + chunk - 1) / chunk);
            }
            if (nd && prof) nd->print_profile(decode > 0 ? std::min(decode, (int)ids.size()) : (int)ids.size());
#endif
        }
        const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        if (out != stdout) std::fclose(out);
        std::printf("%zu positions of %zu prompts: %s, %.1f us/position\n", positions, keys.size(),
                    logits ? "forward + top-100" : "n-gram rows hashed + gathered (cold page cache counts)",
                    1000.0 * gms / std::max<size_t>(positions, 1));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4m_run: %s\n", e.what());
        return 1;
    }
    return 0;
}
