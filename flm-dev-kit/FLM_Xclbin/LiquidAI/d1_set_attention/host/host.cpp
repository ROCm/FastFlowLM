// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdfloat>
#include "utils/debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "lm_config.hpp"
#include <math.h>
#include "metrices.hpp"
#include "seq_gen.hpp"
#include "attn_ref.hpp"
#include "tensor_2d.hpp"

namespace po = boost::program_options;

int main(int argc, char **argv) {
    // Fix the seed to ensure reproducibility in CI.
    srand(0);
    // Program arguments parsing
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);

    // Add custom options
    desc.add_options()("Seed,s", po::value<unsigned int>()->default_value(32), "Random seed");
    desc.add_options()("Verify,v", po::value<bool>()->default_value(true), "Verify against the CPU reference");
    desc.add_options()("L_wanted,l", po::value<int>()->default_value(256), "Number of query tokens");
    desc.add_options()("L_begin,b", po::value<int>()->default_value(0), "Global position of the first query token, multiple of 128");
    desc.add_options()("Iteration,i", po::value<int>()->default_value(100), "Iteration");
    desc.add_options()("Mode,m", po::value<int>()->default_value(1), "0 causal (sliding window -w, 0 = none), 1 d1 set mask");
    desc.add_options()("Window,w", po::value<int>()->default_value(0), "causal mode: sliding window, 0 = plain causal");
    desc.add_options()("State,S", po::value<int>()->default_value(-1), "set mode: state length (default L_wanted / 2)");
    desc.add_options()("Questions,g", po::value<int>()->default_value(4), "set mode: questions after the state (<= 16), random lengths");
    desc.add_options()("QScale,x", po::value<float>()->default_value(1.0f), "q scale: > 1 makes softmax rows peaky, so a wrong key stands out at long L");
    desc.add_options()("Heads,H", po::value<int>()->default_value(32), "query heads (multiple of 4; kv heads = heads / 4; d1 = 16)");
    arg_utils::parse_options(argc, argv, desc, vm);

    // User logic
    const int NT = vm["Iteration"].as<int>();
    const bool VERIFY = vm["Verify"].as<bool>();
    const unsigned int SEED = vm["Seed"].as<unsigned int>();
    const int MODE = vm["Mode"].as<int>();

    // Must match `lq` in kernel/common.h and `lq` in iron/attn_aie.py.
    const int KERNEL_LQ = 16;

    const int d = 128;
    const int HEADS = vm["Heads"].as<int>();
    const int KV_HEADS = HEADS / 4;
    if (HEADS % 16 != 0) { header_print("error", "heads must be a multiple of 16 (4 kv heads per cache chunk)"); return 1; }
    const int DQ = d * HEADS;
    const int DK = d * KV_HEADS;
    const int DV = DK;
    // The KV cache is stored as 2 chunks of 4 kv heads each; seq_gen indexes it
    // with `Num_of_d_in_KV_cache` = KV_HEADS_PER_CHUNK.
    const int KV_HEADS_PER_CHUNK = 4;
    const int KV_CHUNKS = KV_HEADS / KV_HEADS_PER_CHUNK;

    const int L_wanted = vm["L_wanted"].as<int>();
    const int L_begin = vm["L_begin"].as<int>();
    // 8 cores per CU x lq query rows each is the round granularity.
    const int TOKENS_PER_ROUND = 8 * KERNEL_LQ;
    if (L_begin % TOKENS_PER_ROUND != 0) {
        header_print("error", "L_begin must be a multiple of " << TOKENS_PER_ROUND << ", got " << L_begin);
        return 1;
    }
    const int L_q_rows = ((L_wanted + TOKENS_PER_ROUND - 1) / TOKENS_PER_ROUND) * TOKENS_PER_ROUND;
    const int L_end = L_begin + L_q_rows;
    // K/V are addressed from global token 0, so the cache spans [0, L_end).
    const int MAX_L = L_end;
    header_print("info", "L_begin: " << L_begin << " L_wanted: " << L_wanted
                        << " L_q_rows: " << L_q_rows << " L_end: " << L_end);

    // Must match what is handed to gen_seq_1_4 below.
    const int WINDOW_SIZE = vm["Window"].as<int>();
    const bool IS_SLIDING = MODE == 0 && WINDOW_SIZE > 0;
    const int using_window_size = IS_SLIDING ? WINDOW_SIZE : L_end;

    // set mode: one row, [state][q1]..[qN] over the L_wanted real tokens, the rest padding
    d1_set_pack pack;
    std::vector<int> group(L_end, -1);
    if (MODE == 1) {
        if (L_begin != 0) { header_print("error", "set mode runs a whole row: L_begin must be 0"); return 1; }
        const int S = vm["State"].as<int>() >= 0 ? vm["State"].as<int>() : L_wanted / 2;
        const int ng = std::min(vm["Questions"].as<int>(), L_wanted - S);
        if (S > L_wanted || ng > 16) { header_print("error", "bad packing: S " << S << " questions " << ng); return 1; }
        std::mt19937 prng(SEED + 1);
        std::vector<int> cuts;
        for (int t = S + 1; t < L_wanted; t++) cuts.push_back(t);
        std::shuffle(cuts.begin(), cuts.end(), prng);
        cuts.resize(std::max(0, ng - 1));
        std::sort(cuts.begin(), cuts.end());
        pack.n = L_wanted;
        pack.ng = ng;
        pack.e[0] = S;
        for (int g = 1; g < ng; g++) pack.e[g] = cuts[g - 1];
        if (ng > 0) pack.e[ng] = L_wanted;
        std::ostringstream es;
        for (int g = 0; g <= ng; g++) es << pack.e[g] << " ";
        header_print("info", "set mask: n " << L_wanted << " S " << S << " questions " << ng << " edges " << es.str());
        for (int g = 0; g < ng; g++)
            for (int t = pack.e[g]; t < pack.e[g + 1]; t++) group[t] = g + 1;
    }

    const int Q_VOLUME = L_q_rows * DQ;
    const int K_VOLUME = MAX_L * DK;
    const int V_VOLUME = MAX_L * DV;
    const int O_VOLUME = L_q_rows * DQ;
    const int KV_CACHE_SIZE = MAX_L * (DK + DV);

    // Host side staging buffers in the plain [rows][heads * dh] layout the CPU
    // reference expects: q_host row r is global token (L_begin + r), k/v_host
    // row r is global token r.
    buffer<bf16> q_host(Q_VOLUME);
    buffer<bf16> k_host(K_VOLUME);
    buffer<bf16> v_host(V_VOLUME);

    header_print("info", "Generating random q/k/v, seed " << SEED);
    std::mt19937 rng(SEED);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const float q_scale = vm["QScale"].as<float>();
    for (int i = 0; i < Q_VOLUME; i++) q_host[i] = (bf16)(q_scale * dist(rng));
    for (int i = 0; i < K_VOLUME; i++) k_host[i] = (bf16)dist(rng);
    for (int i = 0; i < V_VOLUME; i++) v_host[i] = (bf16)dist(rng);
    if (MODE == 1) {
        // padding keys large (an unmasked one would take the softmax), padding values zero (bfp16 blocks)
        for (int r = L_wanted; r < MAX_L; r++)
            for (int c = 0; c < DK; c++) { k_host[(size_t)r * DK + c] = (bf16)30.0f; v_host[(size_t)r * DV + c] = (bf16)0.0f; }
    }

    bool pass = true;
    // NPU instance
    xrt::device npu_device = xrt::device(0); // NPU device should always be 0

    std::string xclbin_name = "build/xclbins/attn.xclbin";
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_app_mgr = xclbin_mgr.register_xclbin(xclbin_name);

    npu_app app_0 = attn_app_mgr->create_app();

    header_print("info", "Matrix size " << L_q_rows << "x" << DQ << "x" << MAX_L);

    buffer<bf16> o_0 = app_0.create_bo_buffer<bf16>(O_VOLUME);
    buffer<bf16> q_0 = app_0.create_bo_buffer<bf16>(Q_VOLUME);
    buffer<bf16> kv_0 = app_0.create_bo_buffer<bf16>(K_VOLUME + V_VOLUME);

    // q keeps the host layout as is.
    q_0.copy_from(q_host.data(), Q_VOLUME);
    q_0.sync_to_device();

    // kv is chunked: K for kv heads 0-3, K for kv heads 4-7, then the same two
    // chunks for V. Each chunk is [MAX_L][KV_HEADS_PER_CHUNK * d].
    const size_t chunk_stride = (size_t)MAX_L * KV_HEADS_PER_CHUNK * d;
    const size_t v_base = (size_t)KV_CACHE_SIZE / 2;
    for (int c = 0; c < KV_CHUNKS; c++) {
        for (int l = 0; l < MAX_L; l++) {
            const size_t src = (size_t)l * DK + (size_t)c * KV_HEADS_PER_CHUNK * d;
            const size_t dst = (size_t)c * chunk_stride + (size_t)l * KV_HEADS_PER_CHUNK * d;
            memcpy(kv_0.data() + dst, k_host.data() + src, KV_HEADS_PER_CHUNK * d * sizeof(bf16));
            memcpy(kv_0.data() + v_base + dst, v_host.data() + src, KV_HEADS_PER_CHUNK * d * sizeof(bf16));
        }
    }
    kv_0.sync_to_device();

    time_utils::time_with_unit npu_time = {0.0, "us"};
    header_print("info", "Running runtime test.");
    header_print("info", "Running kernel with bare call (direct based).");
    gen_seq_1_4(app_0.seq(), L_begin, L_end, MAX_L, WINDOW_SIZE, KERNEL_LQ, d, HEADS,
                KV_HEADS_PER_CHUNK, KV_CACHE_SIZE, IS_SLIDING, MODE == 1 ? &pack : nullptr);

    for (int i = 0; i < NT; i++) {
        time_utils::time_point start = time_utils::now();
        app_0(o_0, q_0, kv_0);
        time_utils::time_point stop = time_utils::now();
        npu_time.first += time_utils::duration_us(start, stop).first;
    }
    npu_time.first /= NT;
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time with bare call: " << npu_time.first << " us");
    MSG_BONDLINE(60);

    o_0.sync_from_device();

    if (VERIFY) {
        buffer<bf16> o_npu(L_wanted * DQ);
        memcpy(o_npu.data(), o_0.data(), (size_t)L_wanted * DQ * sizeof(bf16));

        header_print("info", "Computing the CPU reference");
        attn_ref_config cfg;
        cfg.dh = d;
        cfg.n_q_heads = HEADS;
        cfg.n_kv_heads = KV_HEADS;
        cfg.window_size = using_window_size;
        cfg.scale = 1.0f / std::sqrt((float)d);
        buffer<bf16> o_ref(L_q_rows * DQ);
        time_utils::time_point cpu_start = time_utils::now();
        if (MODE == 1)
            attn_cpu_ref_set(o_ref, q_host, k_host, v_host, L_q_rows, MAX_L, group, pack.e[0], pack.n, cfg);
        else
            attn_cpu_ref(o_ref, q_host, k_host, v_host, L_q_rows, L_begin, cfg);
        time_utils::time_with_unit cpu_time = time_utils::duration_ms(cpu_start, time_utils::now());
        header_print("info", "CPU reference time: " << cpu_time.first << " ms");

        buffer<bf16> o_ref_wanted(L_wanted * DQ);
        memcpy(o_ref_wanted.data(), o_ref.data(), (size_t)L_wanted * DQ * sizeof(bf16));

        error_metrics metrics = get_error_metrics(o_npu, o_ref_wanted);
        print_error_metrics(metrics);
        // Random N(0,1) q/k give near-uniform softmax rows: past ~512 keys every output row is a tiny
        // average and bf16 rounding sets the floor (plain causal -l 2048 -w 0 reaches 0.973 worst row).
        const bool long_rows = L_wanted > 512;
        pass = (metrics.CosineSimilarity > (long_rows ? 0.97f : 0.99f)) && (metrics.NormalizedMSE < 6e-2f);
        // worst row: a mask bug hits whole rows, which the global metrics can average away
        double worst = 1.0;
        int worst_row = -1;
        for (int r = 0; r < L_wanted; r++) {
            double dot = 0, na = 0, nb = 0;
            for (int c = 0; c < DQ; c++) {
                const double a = (float)o_npu[(size_t)r * DQ + c], b = (float)o_ref_wanted[(size_t)r * DQ + c];
                dot += a * b; na += a * a; nb += b * b;
            }
            const double cs = dot / (std::sqrt(na * nb) + 1e-30);
            if (cs < worst) { worst = cs; worst_row = r; }
        }
        header_print("info", "worst row cosine " << worst << " at row " << worst_row << " (group " << group[std::max(0, worst_row)] << ")");
        pass = pass && worst > (long_rows ? 0.965 : 0.98);
    }

    header_print("info", "Finished running kernel");
    header_print("info", "NPU time: " << npu_time.first << " us");

    if (pass){
        header_print("info", "PASSED ");
    } else {
        header_print("info", "FAILED!");
    }
    return pass ? 0 : 1;
}
