// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include "utils/debug_utils.hpp"

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include <math.h>
#include "metrices.hpp"
#include "seq_gen.hpp"

namespace po = boost::program_options;

int main(int argc, char **argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("Seed,s", po::value<unsigned int>()->default_value(32), "Random seed");
    desc.add_options()("L_valid,l", po::value<int>()->default_value(2048), "real rows");
    desc.add_options()("Window,w", po::value<int>()->default_value(512), "keys with |k - q| <= window");
    desc.add_options()("Std,t", po::value<float>()->default_value(0.25f), "std of the random q and k");
    desc.add_options()("Iteration,i", po::value<int>()->default_value(20), "Iteration");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int NT = vm["Iteration"].as<int>();
    const int L = vm["L_valid"].as<int>();
    const int W = vm["Window"].as<int>();
    const float SD = vm["Std"].as<float>();
    constexpr int DH = 256, H = 4, NKV = 2;
    const int Lp = (L + 127) / 128 * 128;
    std::cout << "L_valid " << L << " L_padded " << Lp << " window " << W << std::endl;

    std::mt19937 rng(vm["Seed"].as<unsigned int>());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t)L * H * DH), k((size_t)L * NKV * DH), v((size_t)L * NKV * DH);
    for (auto& x : q) x = (float)(bf16)(nd(rng) * SD);
    for (auto& x : k) x = (float)(bf16)(nd(rng) * SD);
    for (auto& x : v) x = (float)(bf16)nd(rng);
    // Std 0: uniform attention, V = key / L (even dims) and 1 (odd dims), so every output is the mean key
    // position over the row's window and a misplaced window edge shows up directly
    if (SD == 0.0f)
        for (size_t j = 0; j < v.size(); j++) v[j] = (j % 2) ? 1.0f : (float)(bf16)((float)(j / (NKV * DH)) / L);
    // Std < 0: uniform attention, V[key][d] = 1 when (key / 16) % 256 == d: the output is the share of the window
    // in each 16-key bucket, exact in bf16, so one key off at a window edge (~1e-3) stands far above rounding
    if (SD < 0.0f){
        for (auto& x : q) x = 0.0f;
        for (auto& x : k) x = 0.0f;
        for (size_t j = 0; j < v.size(); j++) v[j] = ((j / (NKV * DH)) / 16 % DH == j % DH) ? 1.0f : 0.0f;
    }

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_app_mgr = xclbin_mgr.register_xclbin("build/xclbins/attn_sliding_bidir.xclbin");
    npu_app app_0 = attn_app_mgr->create_app();

    buffer<bf16> o_0 = app_0.create_bo_buffer<bf16>((size_t)Lp * H * DH);
    buffer<bf16> q_0 = app_0.create_bo_buffer<bf16>((size_t)Lp * H * DH);
    buffer<bf16> kv_0 = app_0.create_bo_buffer<bf16>((size_t)2 * Lp * NKV * DH);
    // zero padding rows, as the engine writes them: an unmasked zero key would still add exp(-max) to the
    // softmax sums, so the L_valid mask is still checked (the matmuls run as bfp16, 8 values per shared
    // exponent, so large padding values would swamp the real keys of the block they share)
    for (size_t i = 0; i < q_0.size(); i++) q_0[i] = (bf16)(i < q.size() ? q[i] : 0.0f);
    for (size_t i = 0; i < (size_t)Lp * NKV * DH; i++){
        kv_0[i] = (bf16)(i < k.size() ? k[i] : 0.0f);
        kv_0[(size_t)Lp * NKV * DH + i] = (bf16)(i < v.size() ? v[i] : 0.0f);
    }
    q_0.sync_to_device();
    kv_0.sync_to_device();
    o_0.memset((bf16)(-1.0f));
    o_0.sync_to_device();

    gen_seq_bidir(app_0.seq(), L, Lp, W, DH);
    time_utils::time_with_unit npu_time = {0.0, "us"};
    for (int i = 0; i < NT; i++) {
        time_utils::time_point start = time_utils::now();
        app_0(o_0, q_0, kv_0);
        time_utils::time_point stop = time_utils::now();
        npu_time.first += time_utils::duration_us(start, stop).first;
    }
    if (NT > 0) npu_time.first /= NT;
    MSG_BONDLINE(60);
    MSG_BOX_LINE(60, "NPU time: " << npu_time.first << " us");
    MSG_BONDLINE(60);
    o_0.sync_from_device();

    // fp32 reference
    buffer<bf16> o_npu((size_t)L * H * DH), o_ref((size_t)L * H * DH);
    std::vector<float> s(L);
    float max_abs = 0.0f;
    for (int h = 0; h < H; h++){
        const int g = h / 2;
        for (int i = 0; i < L; i++){
            const int lo = std::max(0, i - W), hi = std::min(L - 1, i + W);
            float m = -INFINITY;
            for (int j = lo; j <= hi; j++){
                float acc = 0.0f;
                for (int d = 0; d < DH; d++) acc += q[((size_t)i * H + h) * DH + d] * k[((size_t)j * NKV + g) * DH + d];
                s[j] = acc;
                m = std::max(m, acc);
            }
            float den = 0.0f;
            for (int j = lo; j <= hi; j++){ s[j] = expf(s[j] - m); den += s[j]; }
            for (int d = 0; d < DH; d++){
                float acc = 0.0f;
                for (int j = lo; j <= hi; j++) acc += s[j] * v[((size_t)j * NKV + g) * DH + d];
                const size_t at = ((size_t)i * H + h) * DH + d;
                o_ref[at] = (bf16)(acc / den);
                o_npu[at] = o_0[at];
                max_abs = std::max(max_abs, fabsf((float)o_npu[at] - acc / den));
            }
        }
    }
    if (getenv("ATTN_DIAG")){
        // per head, per 16-row group: mean |err|
        for (int h = 0; h < H; h++){
            std::cout << "head " << h << ":";
            for (int r0 = 0; r0 < L; r0 += 16){
                float e = 0.0f;
                int cnt = 0;
                for (int i = r0; i < std::min(L, r0 + 16); i++)
                    for (int d = 0; d < DH; d++, cnt++){
                        const size_t at = ((size_t)i * H + h) * DH + d;
                        e += fabsf((float)o_npu[at] - (float)o_ref[at]);
                    }
                std::cout << " " << std::fixed << std::setprecision(2) << e / cnt;
            }
            std::cout << std::endl;
        }
    }
    error_metrics metrics = get_error_metrics(o_npu, o_ref);
    print_error_metrics(metrics);
    header_print("info", "max |err| " << max_abs);
    const bool pass = metrics.CosineSimilarity > 0.999 && std::isfinite(max_abs);
    header_print("info", (pass ? "PASSED" : "FAILED!"));
    return pass ? 0 : 1;
}
