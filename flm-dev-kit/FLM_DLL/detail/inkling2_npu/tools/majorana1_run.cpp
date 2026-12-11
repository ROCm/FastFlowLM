// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Standalone end-to-end Majorana-1 (26B / 1.716 bpw) runner using inkling2_host::model

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../inkling2_host.hpp"

using namespace inkling2_host;
using clk = std::chrono::steady_clock;

static void read_mem_mb(double& rss_mb, double& hwm_mb) {
    rss_mb = hwm_mb = 0.0;
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        long kb = 0;
        if (line.rfind("VmRSS:", 0) == 0 && std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1)
            rss_mb = (double)kb / 1024.0;
        if (line.rfind("VmHWM:", 0) == 0 && std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1)
            hwm_mb = (double)kb / 1024.0;
    }
#endif
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string ids_str;
    int max_new = 128;
    int ctx = 2048;
    int eos_id = 200006;
    int stop_id2 = -1;
    int threads = 6;
    int bench_kv_len = 0;
    kv_fmt kv = kv_fmt::int8;
    const char* kv_name = "int8";

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--ids") && i + 1 < argc) ids_str = argv[++i];
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--eos") && i + 1 < argc) eos_id = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--stop2") && i + 1 < argc) stop_id2 = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench-kv") && i + 1 < argc) bench_kv_len = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--kv") && i + 1 < argc) {
            kv_name = argv[++i];
            if (!std::strcmp(kv_name, "bf16")) kv = kv_fmt::bf16;
            else if (!std::strcmp(kv_name, "int8")) kv = kv_fmt::int8;
            else if (!std::strcmp(kv_name, "q84") || !std::strcmp(kv_name, "q8k_q4v")) kv = kv_fmt::q8k_q4v;
            else { std::fprintf(stderr, "Unknown --kv %s (use bf16|int8|q84)\n", kv_name); return 2; }
        }
    }

    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --model <Majorana-1 dir> [--ids \"1,2,...\"] [--bench-kv N] [--kv bf16|int8|q84] [--ctx N] [--threads N]\n", argv[0]);
        return 2;
    }

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    // Optional synthetic long-context KV benchmark & parity test (no full prefill needed!)
    if (bench_kv_len > 0) {
        std::vector<float> Q(QD), R(NH * NREL), sinks(NH, 0.0f), rel_bias(REL_EXT * NREL);
        for (int i = 0; i < QD; ++i) Q[i] = std::sin(0.11f * i + 0.3f) * 1.5f;
        for (int i = 0; i < NH * NREL; ++i) R[i] = std::cos(0.17f * i) * 0.5f;
        for (int i = 0; i < REL_EXT * NREL; ++i) rel_bias[i] = std::sin(0.03f * i) * 0.1f;

        std::vector<float> ref_O(QD);
        const struct { kv_fmt f; const char* name; } modes[] = {
            {kv_fmt::bf16, "bf16   "},
            {kv_fmt::int8, "int8   "},
            {kv_fmt::q8k_q4v, "q8k_q4v"},
        };
        std::printf("=== Long-Context Global KV Benchmark (len=%d, 8 global slots, threads=%d) ===\n",
                    bench_kv_len, threads);
        for (const auto& md : modes) {
            paged_global_slot slot;
            slot.reset(md.f);
            slot.ensure_rows(bench_kv_len);
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < bench_kv_len; ++p) {
                float kr[KVD], vr[KVD];
                const float base = 0.0013f * p;
                for (int c = 0; c < KVD; ++c) {
                    kr[c] = std::sin(base + 0.07f * c) * 1.2f;
                    vr[c] = std::cos(base * 0.7f - 0.05f * c) * 0.8f;
                }
                slot.write_row_f32(p, kr, vr);
            }
            std::vector<float> O(QD);
            attention_paged_global(O.data(), Q.data(), R.data(), sinks.data(), rel_bias.data(), slot, bench_kv_len - 1, 1);
            const int N = (bench_kv_len >= 131072) ? 8 : 16;
            auto t0 = clk::now();
            for (int i = 0; i < N; ++i) {
                attention_paged_global(O.data(), Q.data(), R.data(), sinks.data(), rel_bias.data(), slot, bench_kv_len - 1, 1);
            }
            double ms_slot = 1e3 * std::chrono::duration<double>(clk::now() - t0).count() / N;
            double ms_8 = ms_slot * model::NGLOBAL;
            double gb_8 = (double)(slot.bytes() * model::NGLOBAL) / (1024.0 * 1024.0 * 1024.0);
            double cos_sim = 1.0, max_d = 0.0;
            if (md.f == kv_fmt::bf16) {
                ref_O = O;
            } else {
                double dotp = 0, na = 0, nb = 0;
                for (int i = 0; i < QD; ++i) {
                    dotp += (double)O[i] * ref_O[i];
                    na += (double)O[i] * O[i];
                    nb += (double)ref_O[i] * ref_O[i];
                    max_d = std::max(max_d, std::fabs((double)O[i] - ref_O[i]));
                }
                cos_sim = dotp / (std::sqrt(na * nb) + 1e-30);
            }
            std::printf("  %s | 8-slot KV = %5.2f GiB | 8-slot attn = %6.2f ms/tok | cos=%.6f max|d|=%.4f\n",
                        md.name, gb_8, ms_8, cos_sim, max_d);
        }
        return 0;
    }

    if (ids_str.empty()) {
        std::fprintf(stderr, "Usage: %s --ids \"1,2,3\" [--model DIR] [--max-new N] [--ctx N] [--kv bf16|int8|q84]\n", argv[0]);
        return 2;
    }

    std::vector<int> prompt_ids;
    {
        std::stringstream ss(ids_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt_ids.push_back(std::stoi(item));
        }
    }

    auto t0 = clk::now();
    model m;
    m.load_majorana1(model_dir);
    m.set_kv_fmt(kv);
    m.set_max_length(std::max(ctx, (int)prompt_ids.size() + max_new + 16));
    double t_load = std::chrono::duration<double>(clk::now() - t0).count();
    double rss0, hwm0;
    read_mem_mb(rss0, hwm0);
    std::fprintf(stderr, "[majorana1] load: %.2f s | kv=%s ctx=%d kv_alloc=%.1f MB | RSS=%.1f MB HWM=%.1f MB | prompt=%zu tok\n",
                 t_load, kv_name, m.max_length(), (double)m.global_kv_bytes() / (1024.0 * 1024.0), rss0, hwm0, prompt_ids.size());

    std::vector<float> logits(VOCAB);
    auto tp0 = clk::now();
    m.run(prompt_ids.data(), (int)prompt_ids.size(), logits.data());
    double t_pre = std::chrono::duration<double>(clk::now() - tp0).count();
    std::fprintf(stderr, "[majorana1] prefill: %zu tok in %.2f s (%.2f tok/s)\n",
                 prompt_ids.size(), t_pre, prompt_ids.size() / std::max(t_pre, 1e-9));

    int next = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> gen;
    auto td0 = clk::now();
    int decode_steps = 0;
    for (int i = 0; i < max_new; ++i) {
        gen.push_back(next);
        std::printf("%d%s", next, (i + 1 < max_new) ? "," : "");
        std::fflush(stdout);
        if (next == eos_id || next == stop_id2) break;
        if (i + 1 == max_new) break;
        m.run(&next, 1, logits.data());
        next = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        decode_steps++;
    }
    std::printf("\n");
    double t_dec = std::chrono::duration<double>(clk::now() - td0).count();
    double rss1, hwm1;
    read_mem_mb(rss1, hwm1);
    std::fprintf(stderr,
                 "[majorana1] decode: %d steps in %.2f s (%.1f ms/tok, %.2f tok/s) | kv_alloc=%.1f MB | RSS=%.1f MB HWM=%.1f MB\n",
                 decode_steps, t_dec,
                 decode_steps ? (1000.0 * t_dec / decode_steps) : 0.0,
                 decode_steps ? (decode_steps / t_dec) : 0.0,
                 (double)m.global_kv_bytes() / (1024.0 * 1024.0),
                 rss1, hwm1);
    return 0;
}
