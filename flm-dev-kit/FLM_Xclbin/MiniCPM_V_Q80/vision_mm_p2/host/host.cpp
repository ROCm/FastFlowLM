// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file host.cpp
/// \brief vision_mm_p2 against vision_mm_p: the same packed operands and the same shim sequence through both
/// designs; y must be bit-identical (the whole padded block), and a second dispatch must repeat it. Then both are
/// timed in blocks (one xclbin at a time, so no context switch is timed).
#include <bits/stdc++.h>
#include <boost/program_options.hpp>
#include "utils/debug_utils.hpp"
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "utils/vm_args.hpp"
#include "lm_config.hpp"
#include "metrices.hpp"
#include "../../vision_mm_p/host/seq_gen.hpp"
#include "pack_bfp16.hpp"

namespace po = boost::program_options;

namespace {

struct mm_shape {
    std::string name;
    int M, K, N;
};

constexpr int kM = 64, kK = 384, kN = 96;
constexpr int kTileM = kM * 8, kTileN = kN * 4;

int round_up(int v, int q) { return ((v + q - 1) / q) * q; }

void fill_random(bf16* p, size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (size_t i = 0; i < n; i++) p[i] = (bf16)dist(rng);
}

void preround_rows(bf16* p, size_t rows, size_t K) {
    uint16_t* u = reinterpret_cast<uint16_t*>(p);
    for (size_t i = 0; i < rows * K; i += 8) pack_bfp16::preround8(u + i);
}

uint32_t read_rtp(const std::string& file) {
    std::ifstream f(file);
    if (!f) throw std::runtime_error("missing " + file);
    uint32_t a = 0;
    f >> a;
    return a;
}

double time_block(npu_app& app, buffer<bf16>& y, buffer<bf16>& x, buffer<bf16>& w, int iters) {
    app(y, x, w);
    double acc = 0.0;
    for (int i = 0; i < iters; i++) {
        time_utils::time_point a = time_utils::now();
        app(y, x, w);
        acc += time_utils::duration_us(a, time_utils::now()).first;
    }
    return acc / iters;
}

}  // namespace

int main(int argc, char** argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("Rows,L", po::value<int>()->default_value(1536), "rows M of the block ops");
    desc.add_options()("Iterations,i", po::value<int>()->default_value(20), "timing iterations");
    desc.add_options()("Only", po::value<std::string>()->default_value(""), "run only this shape");
    desc.add_options()("PDir", po::value<std::string>()->default_value("../vision_mm_p/build/VISION_MM_P"), "design P build");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["Rows"].as<int>();
    const int iters = vm["Iterations"].as<int>();
    const std::string only = vm["Only"].as<std::string>();
    const std::string p_dir = vm["PDir"].as<std::string>();
    const std::string p2_dir = "build/VISION_MM_P2";
    const int H = 1152, I = 4304, MERGE = 4608, VF = 17280;
    const int Lm = std::max(512, L / 4);

    const std::vector<mm_shape> shapes = {
        {"qkv", L, H, 3 * H},          {"proj", L, H, H},
        {"fc1", L, H, I},              {"fc2", L, I, H},
        {"merger.fc1", Lm, MERGE, MERGE}, {"vit_merger.fc1", Lm, MERGE, VF},
        {"vit_merger.fc2", Lm, VF, H},
    };

    xrt::device dev = xrt::device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* mgr_p = mgr.register_xclbin(p_dir + "/xclbins/vision_mm_p.xclbin");
    npu_app_manager* mgr_p2 = mgr.register_xclbin(p2_dir + "/xclbins/vision_mm_p2.xclbin");
    const uint32_t rtp_p = read_rtp(p_dir + "/rtp_addr.txt");
    const uint32_t rtp_p2 = read_rtp(p2_dir + "/rtp_addr.txt");
    header_print("info", "rtp P = " << rtp_p << ", P2 = " << rtp_p2 << ", L = " << L);

    bool all_pass = true;
    for (const mm_shape& s : shapes) {
        if (!only.empty() && s.name != only) continue;
        const int M_pad = round_up(s.M, kTileM), K_pad = round_up(s.K, kK), N_pad = round_up(s.N, kTileN);

        std::vector<bf16> x_src((size_t)s.M * s.K), w_src((size_t)s.N * s.K), b_src((size_t)s.N);
        fill_random(x_src.data(), x_src.size(), 0x1234u, 1.0f);
        fill_random(w_src.data(), w_src.size(), 0x5678u, 1.0f / std::sqrt((float)s.K));
        fill_random(b_src.data(), b_src.size(), 0x9abcu, 0.1f);
        preround_rows(x_src.data(), s.M, s.K);
        preround_rows(w_src.data(), s.N, s.K);
        std::vector<bf16> x_pad((size_t)M_pad * K_pad, (bf16)0.0f), w_pad((size_t)N_pad * K_pad, (bf16)0.0f);
        for (int i = 0; i < s.M; i++)
            memcpy(x_pad.data() + (size_t)i * K_pad, x_src.data() + (size_t)i * s.K, s.K * sizeof(bf16));
        for (int j = 0; j < s.N; j++)
            memcpy(w_pad.data() + (size_t)j * K_pad, w_src.data() + (size_t)j * s.K, s.K * sizeof(bf16));

        const size_t y_vol = (size_t)M_pad * N_pad;
        const size_t xp_bytes = (size_t)M_pad * K_pad / 8 * 9;
        const size_t wp_bytes = (size_t)N_pad * 2 + (size_t)N_pad * K_pad / 8 * 9;
        std::vector<uint8_t> xp(xp_bytes), wp(wp_bytes, 0);
        pack_bfp16::pack_rows(xp.data(), reinterpret_cast<const uint16_t*>(x_pad.data()), M_pad, M_pad, K_pad, kM);
        memcpy(wp.data(), b_src.data(), s.N * sizeof(bf16));
        pack_bfp16::pack_rows(wp.data() + (size_t)N_pad * 2, reinterpret_cast<const uint16_t*>(w_pad.data()),
                              N_pad, N_pad, K_pad, kN);

        std::vector<uint16_t> y_ref(y_vol), y_new(y_vol), y_new2(y_vol);
        double us_p = 0.0, us_p2 = 0.0;
        bool ok = true;
        int idx = 0;
        for (npu_app_manager* m : {mgr_p, mgr_p2}) {
            npu_app app = m->create_app();
            buffer<bf16> y_bo = app.create_bo_buffer<bf16>(y_vol);
            buffer<bf16> x_bo = app.create_bo_buffer<bf16>(xp_bytes / 2);
            buffer<bf16> w_bo = app.create_bo_buffer<bf16>(wp_bytes / 2);
            memcpy(x_bo.data(), xp.data(), xp_bytes);
            memcpy(w_bo.data(), wp.data(), wp_bytes);
            y_bo.memset((bf16)(-1.0f));
            x_bo.sync_to_device();
            w_bo.sync_to_device();
            y_bo.sync_to_device();
            gen_mm_p_seq(app.seq(), M_pad, K_pad, N_pad, kM, kK, kN, 0, idx == 0 ? rtp_p : rtp_p2);
            for (int rep = 0; rep < (idx == 0 ? 1 : 2); rep++) {
                const ert_cmd_state st = app(y_bo, x_bo, w_bo);
                if (st != ERT_CMD_STATE_COMPLETED) {
                    header_print("error", s.name << ": state " << (int)st << " design " << idx);
                    ok = false;
                    break;
                }
                y_bo.sync_from_device();
                std::vector<uint16_t>& dst = idx == 0 ? y_ref : (rep == 0 ? y_new : y_new2);
                memcpy(dst.data(), y_bo.data(), y_vol * 2);
                y_bo.memset((bf16)(-1.0f));
                y_bo.sync_to_device();
            }
            if (!ok) break;
            const double us = iters > 0 ? time_block(app, y_bo, x_bo, w_bo, iters) : 0.0;
            (idx == 0 ? us_p : us_p2) = us;
            idx++;
        }
        if (!ok) { all_pass = false; continue; }
        size_t diff = 0, diff2 = 0;
        for (size_t i = 0; i < y_vol; i++) {
            diff += y_ref[i] != y_new[i];
            diff2 += y_new[i] != y_new2[i];
        }
        const bool pass = diff == 0 && diff2 == 0;
        all_pass = all_pass && pass;
        const double bytes = (double)(M_pad / kTileM) * N_pad * K_pad * 9 / 8 + (double)(N_pad / kTileN) * M_pad * K_pad * 9 / 8 +
                             (double)M_pad * N_pad * 2;
        header_print("info", std::left << std::setw(15) << s.name << " " << M_pad << "x" << K_pad << "x" << N_pad
                     << "  P2 vs P: " << (diff == 0 ? "bit-identical" : std::to_string(diff) + " differ")
                     << ", redispatch " << (diff2 == 0 ? "same" : std::to_string(diff2) + " differ")
                     << "  us P " << std::fixed << std::setprecision(0) << us_p << "  P2 " << us_p2 << "  ("
                     << std::setprecision(1) << 100.0 * (us_p2 - us_p) / us_p << "%)  P2 GB/s "
                     << bytes / (us_p2 * 1e-6) / 1e9 << (pass ? "  PASS" : "  FAIL"));
    }
    header_print("info", all_pass ? "PASSED" : "FAILED!");
    return all_pass ? 0 : 1;
}
