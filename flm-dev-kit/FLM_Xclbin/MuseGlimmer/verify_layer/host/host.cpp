// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Single-layer verify test for Muse-Glimmer-1.5-30B: L_ROWS rows per call.
//
//   run.exe --weights <pack_layer.py dir> --data <layer_ref.py dir> --pos 30,1000,2044
//
// For each P in --pos: KV rows 0..P-1 come from the reference (k.bin / v.bin),
// every later row is zeroed, then one call runs rows P..P+L_ROWS-1 with the
// reference layer inputs. Each row's layer output and the L_ROWS new K / V
// cache rows are compared with the reference (cos, rel L2).
// --bench times back-to-back calls with no host syncs at each --bench_ctx.

#include "typedef.hpp"
#include "buffer.hpp"
#include "verify_layer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/vm_args.hpp"
#include "utils/utils.hpp"
#include "models.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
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

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(std::stoi(item));
    return out;
}

// On anything but COMPLETED: keep the context ~90 s (the NPU may still be
// running the command), then exit without another run. ~/.npu_suspect makes
// npu_guard.sh refuse every later run until a human has looked at the device.
// _Exit: no static destructors touching the device.
[[noreturn]] static void hold_and_exit(ert_cmd_state state, int pos) {
    header_print("error", "call at P = " << pos << " ended in state " << (int)state
                 << "; holding the context 90 s before teardown, no further runs");
    if (const char* home = std::getenv("HOME")) {
        std::ofstream(std::string(home) + "/.npu_suspect") << "muse-glimmer verify layer run.exe: state "
                                                            << (int)state << " at P " << pos << "\n";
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
    desc.add_options()("pos", arg_utils::po::value<std::string>()->default_value("30"), "comma-separated P (cached rows) to check; rows P..P+L_ROWS-1 run");
    desc.add_options()("ctx", arg_utils::po::value<int>()->default_value(4096), "KV cache rows (MAX_L, multiple of 16)");
    desc.add_options()("timeout_ms", arg_utils::po::value<int>()->default_value(20000), "per-call wait bound");
    desc.add_options()("iters", arg_utils::po::value<int>()->default_value(1), "calls per P (the same rows again; checks repeatability)");
    desc.add_options()("bench", arg_utils::po::value<int>()->default_value(0), "after the check: time this many back-to-back calls");
    desc.add_options()("bench_ctx", arg_utils::po::value<std::string>()->default_value("30"), "comma-separated P for --bench");
    desc.add_options()("xclbin", arg_utils::po::value<std::string>()->default_value(default_xclbin()), "layer.xclbin");
    desc.add_options()("poison", arg_utils::po::bool_switch()->default_value(false), "window check: cache rows before the replay start s0 get a recent K row and V = 64, so streaming any of them wrecks the output");
    desc.add_options()("no_front", arg_utils::po::bool_switch()->default_value(false), "negative control: no front mask on a sliding layer; expected to miss the reference when the window edge falls inside the pass");
    arg_utils::parse_options(argc, argv, desc, vm);

    const std::string data = vm["data"].as<std::string>();
    const int max_l = vm["ctx"].as<int>();
    const unsigned timeout_ms = vm["timeout_ms"].as<int>();
    const int iters = std::max(1, vm["iters"].as<int>());

    // meta.json: T, whether the layer is sliding-window, and which layer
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

    const std::vector<int> positions = parse_list(vm["pos"].as<std::string>());
    for (int P : positions) {
        if (P < 0 || P + L_ROWS > T || P + L_ROWS > max_l) {
            header_print("error", "P = " << P << " out of range (T " << T << ", --ctx " << max_l << ")");
            return 1;
        }
    }

    xrt::device npu_inst = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_inst, false);
    const std::string xclbin = vm["xclbin"].as<std::string>();
    npu_app_manager* app_mgr = xclbin_mgr.register_xclbin(xclbin);

    verify_layer layer(app_mgr, xclbin, max_l);
    layer.load_raw(vm["weights"].as<std::string>());
    layer.set_layer_kind(sliding);
    layer.set_front_mask(!vm["no_front"].as<bool>());

    header_print("info", "layer " << layer_idx << (sliding ? " (sliding, RoPE)" : " (global, NoPE)")
                 << ", " << L_ROWS << " rows per call, T " << T << ", KV rows " << max_l);

    std::vector<bf16> out((size_t)L_ROWS * D), k_row(DK), v_row(DK);
    const char* names[3] = {"h2", "K", "V"};
    double worst[3] = {1, 1, 1};
    int below = 0;
    for (int P : positions) {
        int s0 = 0;
        const uint32_t word = verify_layer::attn_word(P, sliding, !vm["no_front"].as<bool>(), &s0);
        layer.fill_kv(k_ref.data(), v_ref.data(), P);
        if (vm["poison"].as<bool>() && s0 > 0) {
            layer.poison_kv(0, s0, k_ref.data() + (size_t)(P - 1) * DK);
        }
        layer.set_context_length(P);
        std::cout << "P " << P << ": s0 " << s0 << ", l_max " << (word & 0xFFFFFF) << ", front allowance a "
                  << (word >> 24) << (vm["poison"].as<bool>() && s0 > 0 ? ", rows 0.." + std::to_string(s0 - 1) + " poisoned" : "")
                  << std::endl;
        for (int it = 0; it < iters; it++) {
            auto t0 = std::chrono::steady_clock::now();
            ert_cmd_state st = layer.run(x_in.data() + (size_t)P * D, out.data(), timeout_ms);
            auto t1 = std::chrono::steady_clock::now();
            if (st != ERT_CMD_STATE_COMPLETED) hold_and_exit(st, P);
            const double host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double min_c[3] = {1, 1, 1}, max_l2[3] = {0, 0, 0};
            for (int t = 0; t < L_ROWS; t++) {
                const int p = P + t;
                layer.get_kv_row(p, k_row.data(), v_row.data());
                double l2[3];
                const double c[3] = {
                    cosine(out.data() + (size_t)t * D, x_out.data() + (size_t)p * D, D, &l2[0]),
                    cosine(k_row.data(), k_ref.data() + (size_t)p * DK, DK, &l2[1]),
                    cosine(v_row.data(), v_ref.data() + (size_t)p * DK, DK, &l2[2]),
                };
                bool bad = false;
                for (int i = 0; i < 3; i++) {
                    min_c[i] = std::min(min_c[i], c[i]);
                    max_l2[i] = std::max(max_l2[i], l2[i]);
                    worst[i] = std::min(worst[i], c[i]);
                    bad |= !(c[i] >= 0.999);
                }
                below += bad;
                std::cout << std::fixed << std::setprecision(6) << "  row " << t << " (pos " << p << ")  h2 cos " << c[0]
                          << " (L2 " << std::setprecision(4) << l2[0] << ")  K cos " << std::setprecision(6) << c[1]
                          << "  V cos " << c[2] << (bad ? "  <-- below 0.999" : "") << std::endl;
            }
            std::cout << "  P " << P << " iter " << it << ": min cos";
            for (int i = 0; i < 3; i++) std::cout << "  " << names[i] << " " << std::setprecision(6) << min_c[i];
            std::cout << "  max rel L2 h2 " << std::setprecision(4) << max_l2[0]
                      << "  host ms (incl. syncs) " << std::setprecision(2) << host_ms << std::endl;
        }
    }
    std::cout << "\n==== layer " << layer_idx << ", " << positions.size() << " passes x " << L_ROWS << " rows ====" << std::endl;
    for (int i = 0; i < 3; i++) std::cout << "  worst " << names[i] << " cos " << std::setprecision(6) << worst[i] << std::endl;
    std::cout << "  rows with any cos < 0.999: " << below << std::endl;

    const int bench_calls = vm["bench"].as<int>();
    if (bench_calls > 0) {
        for (int ctx : parse_list(vm["bench_ctx"].as<std::string>())) {
            if (ctx + L_ROWS > max_l) continue;
            const float ms_call = layer.bench(bench_calls, ctx, timeout_ms * 4);
            if (ms_call < 0) hold_and_exit(ERT_CMD_STATE_TIMEOUT, ctx);
            std::cout << "  NPU time per call: " << std::setprecision(3) << ms_call << " ms (P " << ctx << ", "
                      << bench_calls << " calls back to back, " << std::setprecision(3) << ms_call / L_ROWS
                      << " ms per row)" << std::endl;
        }
    }
    std::cout << "=================================================" << std::endl;
    return below == 0 ? 0 : 1;
}
