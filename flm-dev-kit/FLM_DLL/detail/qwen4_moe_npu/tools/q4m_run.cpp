// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file q4m_run.cpp
/// \brief the host model alone (no NPU, no engine library) over prompt ids
/// \note Usage: q4m_run <model_dir> <prompt_ids.json> [out.txt] [prompt keys ...]
///       model_dir holds config.json, model.q4nx and the n-gram table (ple.table_file). prompt_ids.json maps a key to
///       {"ids": [...]}. Checks config.json and loads the model, then writes one line per prompt position:
///         <key> <pos> <id> <16 n-gram rows> <sum(embed row)> <sum(n-gram row)> <sum((j + 1) n-gram row[j])>
///       sums in double over j = 0 .. 2047 in order (the cross-check against the GGUF files reads them back).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../qwen4_moe_host.hpp"

using namespace q4m;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model_dir> <prompt_ids.json> [out.txt] [prompt keys ...]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    try {
        std::ifstream cf(dir + "/config.json");
        if (!cf) throw std::runtime_error("no config.json in " + dir);
        const auto config = nlohmann::json::parse(cf);
        check_config(config.contains("text_config") ? config["text_config"] : config);
        std::printf("config.json: ok\n");

        model m;
        const auto t0 = std::chrono::steady_clock::now();
        m.load(dir + "/model.q4nx");
        m.set_max_length(4096);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("model.q4nx: %d tensors located (all), n-gram table %zu rows, load %.0f ms\n", m.tensors_located(),
                    m.ple().rows(), ms);

        std::ifstream pf(argv[2]);
        if (!pf) throw std::runtime_error(std::string("cannot open ") + argv[2]);
        const auto prompts = nlohmann::json::parse(pf);
        std::vector<std::string> keys;
        for (int i = 4; i < argc; ++i) keys.push_back(argv[i]);
        if (keys.empty())
            for (auto it = prompts.begin(); it != prompts.end(); ++it) keys.push_back(it.key());

        FILE* out = argc > 3 ? std::fopen(argv[3], "w") : stdout;
        if (!out) throw std::runtime_error(std::string("cannot write ") + argv[3]);
        std::vector<float> emb(D), ple(PLE_DIM);
        size_t positions = 0;
        const auto t1 = std::chrono::steady_clock::now();
        for (const auto& key : keys) {
            const std::vector<int> ids = prompts[key]["ids"].get<std::vector<int>>();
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
                ++positions;
            }
        }
        const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        if (out != stdout) std::fclose(out);
        std::printf("%zu positions of %zu prompts: n-gram rows hashed + gathered, %.1f us/position (cold page cache counts)\n",
                    positions, keys.size(), 1000.0 * gms / std::max<size_t>(positions, 1));

        // the forward pass is not there yet (E1): run() must say so, not compute anything
        try {
            const int id = 0;
            m.run(&id, 1, nullptr);
            std::printf("run: unexpectedly returned\n");
            return 1;
        } catch (const std::exception& e) {
            std::printf("run: %s (expected until E1)\n", e.what());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4m_run: %s\n", e.what());
        return 1;
    }
    return 0;
}
