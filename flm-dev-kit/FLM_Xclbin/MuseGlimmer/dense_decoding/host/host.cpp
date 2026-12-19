// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Single-layer decode test for Muse-Glimmer-1.5-30B.
//
//   run.exe --weights <pack_layer.py dir> --data <layer_ref.py dir> [--start S] [--steps N]
//
// KV rows 0..S-1 come from the reference (k.bin / v.bin), then positions
// S..S+N-1 are decoded one call each with the reference layer input, and each
// call's layer output and new K / V cache row are compared with the reference
// (cos, rel L2). --bench times back-to-back calls with no host syncs.

#include "typedef.hpp"
#include "buffer.hpp"
#include "decoding_layer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/vm_args.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"
#include "models.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

using namespace muse_glimmer;

static std::vector<bf16> read_bf16(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        header_print("error", "Cannot open " << path);
        exit(1);
    }
    std::vector<bf16> v((size_t)f.tellg() / sizeof(bf16));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(bf16));
    return v;
}

static double cosine(const bf16* a, const bf16* b, size_t n, double* rel_l2) {
    double ab = 0, aa = 0, bb = 0, dd = 0;
    for (size_t i = 0; i < n; i++) {
        const double x = (float)a[i], y = (float)b[i];
        ab += x * y; aa += x * x; bb += y * y; dd += (x - y) * (x - y);
    }
    if (rel_l2) *rel_l2 = std::sqrt(dd / (bb + 1e-30));
    return ab / (std::sqrt(aa * bb) + 1e-30);
}

// on anything but COMPLETED: keep the context ~90 s (the NPU may still be
// running the command), then exit without another run
// ~/.npu_suspect makes npu_guard.sh refuse every later run until a human
// has looked at the device.  _exit: no static destructors touching the device.
[[noreturn]] static void hold_and_exit(ert_cmd_state state, int pos) {
    header_print("error", "call at position " << pos << " ended in state " << (int)state
                 << "; holding the context 90 s before teardown, no further runs");
    if (const char* home = std::getenv("HOME")) {
        std::ofstream(std::string(home) + "/.npu_suspect") << "muse-glimmer decode layer run.exe: state "
                                                            << (int)state << " at position " << pos << "\n";
    }
    std::cout.flush();
    std::this_thread::sleep_for(std::chrono::seconds(90));
    std::_Exit(2);
}

int main(int argc, char** argv) {
    arg_utils::po::options_description desc("Allowed options");
    arg_utils::po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("weights,w", arg_utils::po::value<std::string>()->required(), "pack_layer.py output dir");
    desc.add_options()("data", arg_utils::po::value<std::string>()->required(), "layer_ref.py output dir");
    desc.add_options()("start", arg_utils::po::value<int>()->default_value(-1), "first decoded position (KV rows before it from the reference); -1 = the last position");
    desc.add_options()("steps", arg_utils::po::value<int>()->default_value(1), "positions to decode");
    desc.add_options()("ctx", arg_utils::po::value<int>()->default_value(4096), "KV cache rows (MAX_L, multiple of 16)");
    desc.add_options()("timeout_ms", arg_utils::po::value<int>()->default_value(20000), "per-call wait bound");
    desc.add_options()("bench", arg_utils::po::value<int>()->default_value(0), "after the check: time this many back-to-back calls");
    desc.add_options()("bench_ctx", arg_utils::po::value<std::string>()->default_value("128"), "comma-separated context lengths for --bench");
    desc.add_options()("xclbin", arg_utils::po::value<std::string>()->default_value(default_xclbin()), "layer.xclbin");
    desc.add_options()("per_step", arg_utils::po::bool_switch()->default_value(false), "print every position");
    desc.add_options()("poison", arg_utils::po::bool_switch()->default_value(false), "window check: cache rows already outside the window get a recent K row and V = 64, so reading any of them wrecks the output");
    desc.add_options()("full_attn", arg_utils::po::bool_switch()->default_value(false), "negative control: no window on a sliding layer (RoPE stays on); expected to miss the reference past 2048");
    arg_utils::parse_options(argc, argv, desc, vm);

    const std::string data = vm["data"].as<std::string>();
    const int max_l = vm["ctx"].as<int>();
    const unsigned timeout_ms = vm["timeout_ms"].as<int>();

    // meta.json: T and whether the layer is sliding-window
    std::ifstream mf(data + "/meta.json");
    std::stringstream ms;
    ms << mf.rdbuf();
    const std::string meta = ms.str();
    auto field = [&](const std::string& key) {
        const size_t p = meta.find("\"" + key + "\"");
        if (p == std::string::npos) { header_print("error", key << " not in meta.json"); exit(1); }
        return meta.substr(meta.find(':', p) + 1, 8);
    };
    const int T = std::stoi(field("T"));
    const bool sliding = field("swa").find("true") != std::string::npos;
    const int layer_idx = std::stoi(field("layer"));

    std::vector<bf16> x_in = read_bf16(data + "/x_in.bin");
    std::vector<bf16> x_out = read_bf16(data + "/x_out.bin");
    std::vector<bf16> k_ref = read_bf16(data + "/k.bin");
    std::vector<bf16> v_ref = read_bf16(data + "/v.bin");
    assert(x_in.size() == (size_t)T * D && k_ref.size() == (size_t)T * DK);

    int start = vm["start"].as<int>();
    if (start < 0) start = T - 1;
    const int steps = std::min(vm["steps"].as<int>(), T - start);
    if (start + steps + 1 > max_l) {
        header_print("error", "--ctx " << max_l << " too small for position " << start + steps - 1);
        return 1;
    }

    xrt::device npu_inst = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_inst, false);
    const std::string xclbin = vm["xclbin"].as<std::string>();
    npu_app_manager* app_mgr = xclbin_mgr.register_xclbin(xclbin);

    decoding_layer layer(app_mgr, xclbin, max_l);
    layer.load_raw(vm["weights"].as<std::string>());
    if (start > 0) {
        std::vector<bf16> k_fill(k_ref.begin(), k_ref.begin() + (size_t)start * DK);
        std::vector<bf16> v_fill(v_ref.begin(), v_ref.begin() + (size_t)start * DK);
        const int stale = start + 1 - SLIDING_WINDOW;  // rows out of the window from the first call on
        if (vm["poison"].as<bool>() && sliding && stale > 0) {
            for (int r = 0; r < stale; r++) {
                std::copy(k_ref.begin() + (size_t)(start - 1) * DK, k_ref.begin() + (size_t)start * DK, k_fill.begin() + (size_t)r * DK);
                std::fill(v_fill.begin() + (size_t)r * DK, v_fill.begin() + (size_t)(r + 1) * DK, bf16(64.0f));
            }
            header_print("info", "poisoned KV rows 0.." << stale - 1);
        }
        layer.fill_kv(k_fill.data(), v_fill.data(), start);
    }
    layer.set_layer_kind(sliding);
    layer.set_window(!vm["full_attn"].as<bool>());
    layer.set_context_length(start);

    header_print("info", "layer " << layer_idx << (sliding ? " (sliding, RoPE)" : " (global, NoPE)") << ": positions "
                 << start << ".." << start + steps - 1 << " of " << T << ", KV rows " << max_l);

    std::vector<bf16> out(D), k_row(DK), v_row(DK);
    double min_cos[3] = {1, 1, 1}, sum_cos[3] = {0, 0, 0}, max_l2[3] = {0, 0, 0};
    int min_pos[3] = {0, 0, 0}, below = 0;
    double total_ms = 0;
    for (int s = 0; s < steps; s++) {
        const int p = start + s;
        auto t0 = std::chrono::steady_clock::now();
        ert_cmd_state st = layer.step(x_in.data() + (size_t)p * D, out.data(), timeout_ms);
        auto t1 = std::chrono::steady_clock::now();
        if (st != ERT_CMD_STATE_COMPLETED) hold_and_exit(st, p);
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        layer.get_kv_row(p, k_row.data(), v_row.data());
        double l2[3];
        const double c[3] = {
            cosine(out.data(), x_out.data() + (size_t)p * D, D, &l2[0]),
            cosine(k_row.data(), k_ref.data() + (size_t)p * DK, DK, &l2[1]),
            cosine(v_row.data(), v_ref.data() + (size_t)p * DK, DK, &l2[2]),
        };
        bool bad = false;
        for (int i = 0; i < 3; i++) {
            sum_cos[i] += c[i];
            max_l2[i] = std::max(max_l2[i], l2[i]);
            if (c[i] < min_cos[i]) { min_cos[i] = c[i]; min_pos[i] = p; }
            bad |= !(c[i] > 0.999);
        }
        below += bad;
        if (vm["per_step"].as<bool>() || steps <= 8 || bad) {
            std::cout << std::fixed << std::setprecision(6) << "  pos " << p << "  x_out cos " << c[0] << " (L2 " << l2[0]
                      << ")  K cos " << c[1] << "  V cos " << c[2] << (bad ? "  <-- below 0.999" : "") << std::endl;
        }
    }
    const char* names[3] = {"x_out", "K row", "V row"};
    std::cout << "\n==== layer " << layer_idx << ", " << steps << " positions ====" << std::endl;
    for (int i = 0; i < 3; i++) {
        std::cout << "  " << names[i] << ": mean cos " << std::fixed << std::setprecision(6) << sum_cos[i] / steps
                  << "  min " << min_cos[i] << " (pos " << min_pos[i] << ")  max rel L2 " << std::setprecision(4) << max_l2[i] << std::endl;
    }
    std::cout << "  positions with any cos <= 0.999: " << below << std::endl;
    std::cout << "  host time per call (incl. syncs): " << std::setprecision(2) << total_ms / steps << " ms" << std::endl;

    const int bench_calls = vm["bench"].as<int>();
    if (bench_calls > 0) {
        std::stringstream ctxs(vm["bench_ctx"].as<std::string>());
        std::string item;
        while (std::getline(ctxs, item, ',')) {
            const int ctx = std::stoi(item);
            if (ctx + 1 >= max_l) continue;
            const float ms = layer.bench(bench_calls, ctx, timeout_ms * 4);
            if (ms < 0) hold_and_exit(ERT_CMD_STATE_TIMEOUT, ctx);
            std::cout << "  NPU time per call: " << std::setprecision(3) << ms << " ms (context " << ctx
                      << ", " << bench_calls << " calls back to back)" << std::endl;
        }
    }
    std::cout << "=================================================" << std::endl;
    return below == 0 ? 0 : 1;
}
