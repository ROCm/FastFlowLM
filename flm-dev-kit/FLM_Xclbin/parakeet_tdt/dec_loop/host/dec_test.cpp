// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dec_test.cpp
/// \brief The loop test: the engine's NPU decoder (parakeet_tdt_dec_npu) against the engine's host decoder on joint_enc
///        dumps (npz files with "joint_enc" [frames][640], as the engine harness writes them with PARAKEET_DUMP_ENC).
///   run.exe --model <package> --xclbin_dir <dir> --enc <dir of npz> [--path b|a|e] [--reps N]
/// Per chunk: the free greedy paths (same or not), teacher-forced on the host's path (largest logit difference, top-1
/// agreement), and the NPU decoder's time (median of N).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "audio/parakeet_tdt_common.hpp"
#include "decoder/parakeet_tdt_decoder.hpp"
#include "npu/parakeet_tdt_dec_npu.hpp"
#include "npu_utils/npu_utils.hpp"
#include "npz.hpp"

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::string model, xd, enc_dir, ps = "b";
    int reps = 3;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model = v;
        else if (k == "--xclbin_dir") xd = v;
        else if (k == "--enc") enc_dir = v;
        else if (k == "--path") ps = v;
        else if (k == "--reps") reps = std::max(1, std::atoi(v.c_str()));
    }
    if (model.empty() || xd.empty() || enc_dir.empty()) {
        std::fprintf(stderr, "usage: run.exe --model <package> --xclbin_dir <dir> --enc <dir of npz> [--path b|a|e] [--reps N]\n");
        return 2;
    }
    const auto p = ps == "e" ? parakeet_tdt_dec_npu::path::e : ps == "a" ? parakeet_tdt_dec_npu::path::a : parakeet_tdt_dec_npu::path::b;
    try {
        xrt::device dev(0);
        npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
        const parakeet_tdt_cpu::safetensors_file f(model + "/model.safetensors");
        const auto cfg = parakeet_tdt_decoder_config::load(model + "/config.json");
        parakeet_tdt_decoder host(f, cfg);
        parakeet_tdt_dec_npu npu(&mgr, xd, f, cfg, p);
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(enc_dir))
            if (e.path().extension() == ".npz") files.push_back(e.path());
        std::sort(files.begin(), files.end());
        int same = 0, steps = 0, top1 = 0;
        double worst = 0, t_npu = 0;
        const int NO = host.outputs();
        for (const auto& file : files) {
            const auto z = npz::load(file.string());
            const auto& a = z.at("joint_enc");
            const int F = (int)a.shape[0];
            const std::vector<float> je = a.as<float>();
            const auto hs = host.greedy(je.data(), F);
            std::vector<double> ts;
            std::vector<parakeet_tdt_decoder::step> ns;
            for (int r = 0; r < reps; r++) {
                ns = npu.greedy(je.data(), F);
                ts.push_back(npu.last_timing().total);
            }
            std::sort(ts.begin(), ts.end());
            t_npu += ts[ts.size() / 2];
            bool eq = hs.size() == ns.size();
            for (size_t i = 0; eq && i < hs.size(); i++) eq = hs[i].t == ns[i].t && hs[i].token == ns[i].token && hs[i].duration == ns[i].duration;
            same += eq;
            std::vector<int> tv, tok;
            for (const auto& s : hs) {
                tv.push_back(s.t);
                tok.push_back(s.token);
            }
            std::vector<float> lg;
            npu.forced(je.data(), F, tv, tok, lg);
            parakeet_tdt_decoder::state st;
            host.start(st);
            std::vector<float> hl(NO);
            double cw = 0;
            for (size_t k = 0; k < tv.size(); k++) {
                host.joint(je.data() + (size_t)tv[k] * cfg.hidden, st, hl.data());
                int t1, d1, t2, d2;
                host.pick(hl.data(), t1, d1);
                host.pick(lg.data() + k * NO, t2, d2);
                top1 += t1 == t2;
                for (int i = 0; i < NO; i++)   // v3: the streamed tokens other than the best come back as -inf
                    if (std::isfinite(lg[k * NO + i])) cw = std::max(cw, (double)std::fabs(hl[i] - lg[k * NO + i]));
                if (tok[k] != cfg.blank) host.predict(st, tok[k]);
            }
            steps += (int)tv.size();
            worst = std::max(worst, cw);
            std::printf("%s frames %d steps %zu same %d largest logit difference %.4f npu %.3f ms\n", file.stem().c_str(), F, hs.size(), (int)eq, cw,
                        1e3 * ts[ts.size() / 2]);
        }
        std::printf("path %s: %zu chunks, same path %d, forced top-1 %d / %d, largest logit difference %.4f, NPU decoder %.3f s\n", ps.c_str(),
                    files.size(), same, top1, steps, worst, t_npu);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
