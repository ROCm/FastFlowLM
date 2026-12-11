// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Stage 1 Parity & Zen 5 AVX-512 Benchmark for Majorana-1 (inkling_packed_v1)

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../majorana1_packed.hpp"

using namespace majorana1;
using clk = std::chrono::steady_clock;

static void fill_det(std::vector<float>& v, float seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = std::sin(0.131f * (float)i + seed) * 0.5f + std::cos(0.073f * (float)i - seed * 0.7f) * 0.3f;
    }
}

static void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(float)));
}

static double get_rss_mb() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb);
            return (double)kb / 1024.0;
        }
    }
#endif
    return 0.0;
}

static inline float situ_scalar(float g, float u) {
    constexpr float B = 4.0f, LB = 25.0f;
    return B * std::tanh(g / B) / (1.0f + std::exp(-g)) * LB * std::tanh(u / LB);
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string dump_dir;
    bool run_bench = true;
    int threads = 6;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--dump-parity") && i + 1 < argc) dump_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-bench")) run_bench = false;
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "Usage: %s --model <Majorana-1 dir> [--dump-parity <dir>] [--threads N] [--no-bench]\n", argv[0]);
        return 2;
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    auto t0 = clk::now();
    codebooks cb;
    cb.load(model_dir + "/packed/experts/codebook.safetensors");

    std::vector<packed_expert_layer> experts(NLAYERS);
    for (int L = 0; L < NLAYERS; ++L) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/packed/experts/L%02d.safetensors", L);
        experts[L].load(model_dir + buf, cb);
    }

    st_file attn_f, spine_f;
    attn_f.open(model_dir + "/packed/ne/attn.safetensors");
    spine_f.open(model_dir + "/packed/ne/spine.safetensors");

    const auto attn_entries = nlohmann::json::parse(attn_f.meta("entries"));
    std::vector<packed_matrix> attn_mats;
    attn_mats.reserve(attn_entries.size());
    for (const auto& sp : attn_entries) {
        attn_mats.push_back(make_ne_trellis_matrix(attn_f, sp, cb, true));
    }

    const auto spine_tr_entries = nlohmann::json::parse(spine_f.meta("trellis"));
    std::vector<packed_matrix> spine_tr_mats;
    for (const auto& sp : spine_tr_entries) {
        spine_tr_mats.push_back(make_ne_trellis_matrix(spine_f, sp, cb, false));
    }
    const auto spine_mx_entries = nlohmann::json::parse(spine_f.meta("mxfp8"));
    std::vector<packed_matrix> spine_mx_mats;
    for (const auto& sp : spine_mx_entries) {
        spine_mx_mats.push_back(make_mxfp8_matrix(spine_f, sp["pfx"].get<std::string>()));
    }

    packed_embed embed;
    embed.load(model_dir + "/packed/ne/embed.safetensors", cb);

    packed_unembed unembed;
    unembed.load(model_dir + "/packed/head/unembed.safetensors", cb);

    double t_load = std::chrono::duration<double>(clk::now() - t0).count();
    std::printf("Loaded full Majorana-1 (24 layers + attn + spine + embed + unembed) in %.3f s | RSS = %.1f MB\n",
                t_load, get_rss_mb());

    std::vector<float> x_h(HIDDEN), x_i(INTER), x_q(3072), x_2h(2 * HIDDEN);
    fill_det(x_h, 0.37f);
    fill_det(x_i, 0.91f);
    fill_det(x_q, 1.23f);
    fill_det(x_2h, 0.55f);

    if (!dump_dir.empty()) {
        std::filesystem::create_directories(dump_dir);
        std::ofstream manifest(dump_dir + "/cases.txt");

        auto dump_expert = [&](const std::string& tag, int L, const std::string& proj, int e) {
            const packed_matrix& M = (proj == "gate") ? experts[L].gate[e]
                                   : (proj == "up") ? experts[L].up[e] : experts[L].down[e];
            const std::vector<float>& xin = (proj == "down") ? x_i : x_h;
            std::vector<float> y(M.m);
            matvec(M, xin.data(), y.data(), false);
            write_f32(dump_dir + "/" + tag + ".bin", y);
            manifest << "expert " << tag << " " << L << " " << proj << " " << e << "\n";
        };

        // Pick one representative expert for every distinct code in L00 and L09
        auto pick_first = [&](int L, const std::string& proj, mat_kind kind, int tbits) -> int {
            for (int e = 0; e < NEXP; ++e) {
                const packed_matrix& M = (proj == "gate") ? experts[L].gate[e]
                                       : (proj == "up") ? experts[L].up[e] : experts[L].down[e];
                if (M.kind == kind && (kind == mat_kind::fp4 || M.tbits == tbits)) return e;
            }
            return -1;
        };

        const struct { const char* tag; int L; const char* proj; mat_kind kind; int tb; } ex_tests[] = {
            {"L00_gate_v4_050", 0, "gate", mat_kind::trellis_v4, 2},
            {"L00_gate_v4_075", 0, "gate", mat_kind::trellis_v4, 3},
            {"L00_gate_v4_100", 0, "gate", mat_kind::trellis_v4, 4},
            {"L00_gate_v4_125", 0, "gate", mat_kind::trellis_v4, 5},
            {"L00_gate_v4_150", 0, "gate", mat_kind::trellis_v4, 6},
            {"L00_up_v4_175",   0, "up",   mat_kind::trellis_v4, 7},
            {"L00_down_v1_200", 0, "down", mat_kind::trellis_v1, 2},
            {"L09_down_v4_225", 9, "down", mat_kind::trellis_v4, 9},
            {"L09_down_v4_250", 9, "down", mat_kind::trellis_v4, 10},
            {"L09_down_v1_300", 9, "down", mat_kind::trellis_v1, 3},
            {"L09_down_v1_400", 9, "down", mat_kind::trellis_v1, 4},
            {"L09_down_fp4",    9, "down", mat_kind::fp4,        0},
        };
        for (const auto& t : ex_tests) {
            int e = pick_first(t.L, t.proj, t.kind, t.tb);
            if (e >= 0) dump_expert(t.tag, t.L, t.proj, e);
            else std::printf("WARN: could not find %s\n", t.tag);
        }

        // Also check any fp4 with mult!
        for (int L = 0; L < NLAYERS; ++L) {
            for (int e = 0; e < NEXP; ++e) {
                if (experts[L].down[e].kind == mat_kind::fp4 && experts[L].down[e].fp4_mult_mode != 0) {
                    dump_expert("fp4_mult_down", L, "down", e);
                }
            }
        }

        // Attention layer 0 (first 6 entries)
        for (int i = 0; i < 6; ++i) {
            const auto& M = attn_mats[i];
            const std::vector<float>& xin = (M.n == 3072) ? x_q : x_h;
            std::vector<float> y(M.m);
            matvec(M, xin.data(), y.data(), true);
            const std::string tag = "attn_" + std::to_string(i);
            write_f32(dump_dir + "/" + tag + ".bin", y);
            manifest << "attn " << tag << " " << i << "\n";
        }

        // Spine trellis s0 + mxfp8 c0 (64x4608) & c1 (2304x64)
        {
            std::vector<float> y(spine_tr_mats[0].m);
            matvec(spine_tr_mats[0], x_h.data(), y.data(), false);
            write_f32(dump_dir + "/spine_tr_0.bin", y);
            manifest << "spine_tr spine_tr_0 0\n";
        }
        {
            std::vector<float> y(spine_mx_mats[0].m);
            matvec(spine_mx_mats[0], x_2h.data(), y.data(), false);
            write_f32(dump_dir + "/spine_mx_0.bin", y);
            manifest << "spine_mx spine_mx_0 0\n";
        }
        {
            std::vector<float> x64(64);
            fill_det(x64, 2.11f);
            std::vector<float> y(spine_mx_mats[1].m);
            matvec(spine_mx_mats[1], x64.data(), y.data(), false);
            write_f32(dump_dir + "/spine_mx_1.bin", y);
            manifest << "spine_mx spine_mx_1 1\n";
        }

        // Embed: pick 1 token for each K in 1..4
        for (int K = 1; K <= 4; ++K) {
            for (int tid = 0; tid < VOCAB_ACTIVE; ++tid) {
                if ((int)embed.row_format[tid] == K) {
                    std::vector<float> row(HIDDEN);
                    embed.decode_row(tid, row.data());
                    const std::string tag = "embed_k" + std::to_string(K);
                    write_f32(dump_dir + "/" + tag + ".bin", row);
                    manifest << "embed " << tag << " " << tid << "\n";
                    break;
                }
            }
        }

        // Unembed full 200,058 logits
        {
            std::vector<float> logits(VOCAB_ACTIVE, 0.0f);
            unembed.matvec_raw(x_h.data(), logits.data());
            write_f32(dump_dir + "/unembed_full.bin", logits);
            manifest << "unembed unembed_full 0\n";
        }

        std::printf("Dumped parity test vectors to %s\n", dump_dir.c_str());
    }

    if (!run_bench) return 0;

    std::printf("\n--- Zen 5 AVX-512 Benchmarks (OMP_NUM_THREADS=%d) ---\n", threads);

    // 1. Embed latency
    {
        std::vector<float> row(HIDDEN);
        const int N = 1000;
        auto b0 = clk::now();
        for (int i = 0; i < N; ++i) embed.decode_row(1000 + (i % 500), row.data());
        double us = 1e6 * std::chrono::duration<double>(clk::now() - b0).count() / N;
        std::printf("embed (1 token):                 %7.2f us\n", us);
    }

    // 2. Unembed latency (200,058 rows, ~139 MB)
    {
        std::vector<float> logits(VOCAB_ACTIVE, 0.0f);
        unembed.matvec_raw(x_h.data(), logits.data());  // warmup
        const int N = 10;
        auto b0 = clk::now();
        for (int i = 0; i < N; ++i) unembed.matvec_raw(x_h.data(), logits.data());
        double ms = 1e3 * std::chrono::duration<double>(clk::now() - b0).count() / N;
        std::printf("unembed (200k rows, 139 MB):     %7.2f ms  (eff %.1f GB/s)\n", ms, 0.145 / (ms * 1e-3));
    }

    // 3. Single attention layer (6 matrices = ~13.4 MB in v1 4-bpw) x 48 visits
    {
        std::vector<float> yq(3072), yk(1024), yv(1024), yg(3072), yr(384), yo(2304);
        auto run_attn_48 = [&]() {
            for (int v = 0; v < 48; ++v) {
                int L = (v < 6) ? v : (v < 42 ? (6 + (v - 6) % 12) : (18 + v - 42));
                for (int j = 0; j < 6; ++j) {
                    const auto& M = attn_mats[L * 6 + j];
                    const float* xin = (M.n == 3072) ? x_q.data() : x_h.data();
                    float* yout = (M.m == 3072) ? yq.data() : (M.m == 1024 ? yk.data() : (M.m == 384 ? yr.data() : yo.data()));
                    matvec(M, xin, yout, true);
                }
            }
        };
        run_attn_48();  // warmup
        const int N = 5;
        auto b0 = clk::now();
        for (int i = 0; i < N; ++i) run_attn_48();
        double ms = 1e3 * std::chrono::duration<double>(clk::now() - b0).count() / N;
        std::printf("attn (48 visits, 288 mats):      %7.2f ms  (%.2f ms/visit, eff %.1f GB/s)\n",
                    ms, ms / 48.0, (0.322 * 2.0) / (ms * 1e-3));
    }

    // 4. Full MoE (TOPK=8 experts per visit x 48 visits = 384 expert evaluations!)
    // Parallelized cleanly across the 8 active experts (or row blocks inside each expert!)
    {
        alignas(64) float g_out[8][INTER];
        alignas(64) float u_out[8][INTER];
        alignas(64) float d_out[8][HIDDEN];

        // Mode A: parallelize across 8 active experts
        auto run_moe_48 = [&](int iter_seed, bool par_rows) {
            for (int v = 0; v < 48; ++v) {
                int L = (v < 6) ? v : (v < 42 ? (6 + (v - 6) % 12) : (18 + v - 42));
                int eids[8];
                for (int k = 0; k < 8; ++k) eids[k] = (iter_seed * 17 + v * 11 + k * 13) & 127;

                if (!par_rows) {
                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int k = 0; k < 8; ++k) {
                        const int e = eids[k];
                        matvec(experts[L].gate[e], x_h.data(), g_out[k], false);
                        matvec(experts[L].up[e], x_h.data(), u_out[k], false);
                        for (int i = 0; i < INTER; ++i) g_out[k][i] = situ_scalar(g_out[k][i], u_out[k][i]);
                        matvec(experts[L].down[e], g_out[k], d_out[k], false);
                    }
                } else {
                    for (int k = 0; k < 8; ++k) {
                        const int e = eids[k];
                        matvec(experts[L].gate[e], x_h.data(), g_out[k], true);
                        matvec(experts[L].up[e], x_h.data(), u_out[k], true);
                        for (int i = 0; i < INTER; ++i) g_out[k][i] = situ_scalar(g_out[k][i], u_out[k][i]);
                        matvec(experts[L].down[e], g_out[k], d_out[k], true);
                    }
                }
            }
        };

        // Mode C: balanced single-region (16 gate/up tasks -> situ -> 8 down tasks)
        auto run_moe_48_bal = [&](int iter_seed) {
            for (int v = 0; v < 48; ++v) {
                int L = (v < 6) ? v : (v < 42 ? (6 + (v - 6) % 12) : (18 + v - 42));
                int eids[8];
                for (int k = 0; k < 8; ++k) eids[k] = (iter_seed * 17 + v * 11 + k * 13) & 127;

                #pragma omp parallel
                {
                    #pragma omp for schedule(dynamic, 1)
                    for (int t = 0; t < 16; ++t) {
                        const int k = t >> 1;
                        const int e = eids[k];
                        if ((t & 1) == 0) matvec(experts[L].gate[e], x_h.data(), g_out[k], false);
                        else matvec(experts[L].up[e], x_h.data(), u_out[k], false);
                    }
                    #pragma omp for schedule(static)
                    for (int k = 0; k < 8; ++k) {
                        for (int i = 0; i < INTER; ++i) g_out[k][i] = situ_scalar(g_out[k][i], u_out[k][i]);
                    }
                    #pragma omp for schedule(dynamic, 1)
                    for (int k = 0; k < 8; ++k) {
                        matvec(experts[L].down[eids[k]], g_out[k], d_out[k], false);
                    }
                }
            }
        };

        run_moe_48(0, false);  // warmup
        const int N = 5;
        auto b0 = clk::now();
        for (int i = 1; i <= N; ++i) run_moe_48(i, false);
        double ms_exp = 1e3 * std::chrono::duration<double>(clk::now() - b0).count() / N;

        b0 = clk::now();
        for (int i = 10; i < 10 + N; ++i) run_moe_48_bal(i);
        double ms_bal = 1e3 * std::chrono::duration<double>(clk::now() - b0).count() / N;

        std::printf("MoE 48 visits (par=expert):      %7.2f ms  (%.2f ms/visit)\n", ms_exp, ms_exp / 48.0);
        std::printf("MoE 48 visits (par=balanced):    %7.2f ms  (%.2f ms/visit)\n", ms_bal, ms_bal / 48.0);
    }

    std::printf("Peak RSS after touching weights: %.1f MB\n", get_rss_mb());
    return 0;
}
