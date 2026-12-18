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
#include "seq_gen.hpp"
#include "pack.hpp"

namespace po = boost::program_options;

// Bonsai-8B (Qwen3-8B) attention: 32 q heads, 8 kv heads (GQA 4:1), head dim 128.
static constexpr int Heads = 32;
static constexpr int KV_heads = 8;
static constexpr int DH = 128;

static uint64_t fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// fp64 causal attention for one query row of one head; keys 0 .. pos.
static void ref_attention_row(double* out, const bf16* q_row, const bf16* k_cache, const bf16* v_cache, int pos, int kv_head) {
    const int kv_stride = KV_heads * DH;
    const double scale = 1.0 / std::sqrt((double)DH);
    std::vector<double> score(pos + 1);
    double max_score = -INFINITY;
    for (int t = 0; t <= pos; t++) {
        const bf16* k_row = k_cache + (size_t)t * kv_stride + kv_head * DH;
        double dot = 0.0;
        for (int d = 0; d < DH; d++) dot += (double)(float)q_row[d] * (double)(float)k_row[d];
        score[t] = dot * scale;
        max_score = std::max(max_score, score[t]);
    }
    double sum = 0.0;
    for (int t = 0; t <= pos; t++) {
        score[t] = std::exp(score[t] - max_score);
        sum += score[t];
    }
    for (int d = 0; d < DH; d++) out[d] = 0.0;
    for (int t = 0; t <= pos; t++) {
        const bf16* v_row = v_cache + (size_t)t * kv_stride + kv_head * DH;
        const double p = score[t] / sum;
        for (int d = 0; d < DH; d++) out[d] += p * (double)(float)v_row[d];
    }
}

struct err_acc {
    double dot = 0, gg = 0, rr = 0, ee = 0, max_err = 0, max_ref = 0;
    void add(double g, double r) {
        dot += g * r;
        gg += g * g;
        rr += r * r;
        ee += (g - r) * (g - r);
        max_err = std::max(max_err, std::fabs(g - r));
        max_ref = std::max(max_ref, std::fabs(r));
    }
    void merge(const err_acc& o) {
        dot += o.dot; gg += o.gg; rr += o.rr; ee += o.ee;
        max_err = std::max(max_err, o.max_err);
        max_ref = std::max(max_ref, o.max_ref);
    }
    double cos() const { return dot / std::sqrt(gg * rr); }
    double rel_l2() const { return std::sqrt(ee / rr); }
};

int main(int argc, char **argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("len,L", po::value<int>()->default_value(2048), "query rows (a multiple of 256)");
    desc.add_options()("iters,i", po::value<int>()->default_value(3), "timed calls (after 1 warmup)");
    desc.add_options()("check,c", po::value<int>()->default_value(128), "query rows checked against the fp64 CPU reference (all heads)");
    desc.add_options()("xclbin,x", po::value<std::string>()->default_value("build/bonsai/xclbins/attn.xclbin"), "xclbin");
    desc.add_options()("begin,B", po::value<int>()->default_value(0), "rows already in the KV cache before the query rows");
    desc.add_options()("round", po::value<std::string>()->default_value("rne"), "host rounding to bfp16: rne (default) or floor");
    desc.add_options()("qk-w", po::value<float>()->default_value(1.0f), "q is drawn from N(0, qk_w^2): larger = sharper softmax");
    desc.add_options()("seed", po::value<int>()->default_value(0), "random seed of q / K / V");
    desc.add_options()("dump", po::value<std::string>()->default_value(""), "write the NPU output (bf16 [L][32 * 128]) to this file");
    desc.add_options()("per-head", po::value<int>()->default_value(0), "1: print a line per head");
    desc.add_options()("rtp-mlir", po::value<std::string>()->default_value(""), "read the RTP addresses from this build's input_with_addresses.mlir");
    desc.add_options()("kv-layout", po::value<std::string>()->default_value("prefill"), "prefill (K / V^T buffers of this kernel) or decode (the decode cache's bfp16 copy, strided reads)");
    desc.add_options()("hash-reps", po::value<int>()->default_value(0), "N more calls, output cleared before each; count distinct output hashes");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["len"].as<int>();
    const int iters = vm["iters"].as<int>();
    const int check_rows = vm["check"].as<int>();
    assert(L % 256 == 0);
    const int L_begin = vm["begin"].as<int>();
    const std::string round_mode = vm["round"].as<std::string>();
    assert(round_mode == "floor" || round_mode == "rne");
    const bool rne = round_mode == "rne";
    const float qk_w = vm["qk-w"].as<float>();
    const int MAX_L = (L_begin + L + 127) / 128 * 128;
    const int DQ = Heads * DH;
    const int DKV = KV_heads * DH;
    const size_t kv_cache_size = (size_t)2 * MAX_L * DKV;

    const std::string rtp_mlir = vm["rtp-mlir"].as<std::string>();
    if (!rtp_mlir.empty()) {
        std::ifstream f(rtp_mlir);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        auto address_of = [&](const std::string& name) -> uint32_t {
            const size_t at = text.find("%" + name + " = aie.buffer");
            if (at == std::string::npos) throw std::runtime_error("no " + name + " in " + rtp_mlir);
            const size_t a = text.find("address = ", at);
            return (uint32_t)std::stoul(text.substr(a + 10));
        };
        l_begin_mha_address = address_of("L_begin_attn_core_2_0");
        l_end_mha_address = address_of("L_chunks_attn_core_2_0");
        window_size_address = address_of("window_size_attn_core_2_0");
    }
    std::cout << "RTP addresses " << l_begin_mha_address << " " << l_end_mha_address << " " << window_size_address << std::endl;

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = attn_mgr->create_app();
    const bool decode_kv = vm["kv-layout"].as<std::string>() == "decode";
    gen_mha_engine_seq(app.seq(), L_begin, L, MAX_L, Heads, KV_heads, DH, decode_kv);

    buffer<bf16> o = app.create_bo_buffer<bf16>((size_t)L * DQ);
    buffer<bf16> q((size_t)L * DQ);
    buffer<bf16> kv(kv_cache_size);
    {
        std::mt19937 rng(vm["seed"].as<int>());
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < q.size(); i++) q[i] = bf16(qk_w * dist(rng));
        for (size_t i = 0; i < kv.size(); i++) kv[i] = bf16(dist(rng));
        // rows past the prompt are never valid keys: zero, as a fresh engine cache is
        const size_t valid = (size_t)(L_begin + L) * DKV;
        for (int part = 0; part < 2; part++)
            for (size_t i = valid; i < (size_t)MAX_L * DKV; i++) kv[part * kv_cache_size / 2 + i] = bf16(0.0f);
    }
    o.memset(bf16(0.0f));
    o.sync_to_device();

    buffer<uint8_t> qb = app.create_bo_buffer<uint8_t>((size_t)L * Heads * DH * 9 / 8);
    buffer<uint8_t> kvb = app.create_bo_buffer<uint8_t>((size_t)2 * KV_heads * MAX_L * DH * 9 / 8);
    const float q_scale = (float)(1.4426950408889634 / std::sqrt((double)DH));
    const auto t_pack0 = std::chrono::steady_clock::now();
    prefill_attn_pack::pack_q(qb.data(), q.data(), L, Heads, DH, q_scale, rne);
    if (decode_kv) {
        prefill_attn_pack::pack_kv_decode(kvb.data(), kv.data(), kv.data() + kv_cache_size / 2, KV_heads, DH, MAX_L, rne);
    } else {
        prefill_attn_pack::pack_k(kvb.data(), kv.data(), KV_heads, DH, MAX_L, 0, MAX_L, rne);
        prefill_attn_pack::pack_vt(kvb.data() + (size_t)KV_heads * MAX_L * DH * 9 / 8, kv.data() + kv_cache_size / 2, KV_heads, DH, MAX_L, 0, MAX_L, rne);
    }
    const auto t_pack1 = std::chrono::steady_clock::now();
    qb.sync_to_device();
    kvb.sync_to_device();
    auto call = [&]() { app(o, qb, kvb); };

    call();
    std::vector<double> times;
    std::ostringstream call_times;
    for (int i = 0; i < iters; i++) {
        time_utils::time_point start = time_utils::now();
        call();
        time_utils::time_point stop = time_utils::now();
        double us = time_utils::duration_us(start, stop).first;
        times.push_back(us);
        call_times << " " << (int)us;
    }
    o.sync_from_device();
    header_print("attn", "call times (us):" << call_times.str());

    const int hash_reps = vm["hash-reps"].as<int>();
    if (hash_reps > 0) {
        std::vector<bf16> first(o.data(), o.data() + o.size());
        const uint64_t first_hash = fnv1a(o.data(), o.size() * sizeof(bf16));
        std::map<uint64_t, int> seen;
        int first_bad = -1;
        for (int i = 0; i < hash_reps; i++) {
            o.memset(bf16(-1.0f));
            o.sync_to_device();
            call();
            o.sync_from_device();
            const uint64_t h = fnv1a(o.data(), o.size() * sizeof(bf16));
            seen[h]++;
            if (h != first_hash && first_bad < 0) {
                first_bad = i;
                size_t n_diff = 0, first_diff = o.size();
                for (size_t e = 0; e < o.size(); e++)
                    if (memcmp(&first[e], o.data() + e, 2) != 0) { n_diff++; first_diff = std::min(first_diff, e); }
                std::cout << "HASHREP first mismatch at rep " << i << ": " << n_diff << " values differ, first at row "
                          << first_diff / (Heads * DH) << " col " << first_diff % (Heads * DH) << std::endl;
            }
        }
        std::cout << "HASHREP reps=" << hash_reps << " first=" << std::hex << first_hash << std::dec;
        for (auto& [h, n] : seen) std::cout << " " << std::hex << h << std::dec << ":" << n;
        std::cout << std::endl;
        memcpy(o.data(), first.data(), first.size() * sizeof(bf16));
    }

    const std::string dump = vm["dump"].as<std::string>();
    if (!dump.empty()) {
        std::ofstream f(dump, std::ios::binary);
        f.write((const char*)o.data(), o.size() * sizeof(bf16));
    }

    std::vector<int> rows = {0, 1, 15, 16, 127, 128, 255, 256, L - 1};
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> pick(0, L - 1);
    while ((int)rows.size() < check_rows) rows.push_back(pick(rng));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const int R = rows.size();

    const bf16* k_cache = kv.data();
    const bf16* v_cache = kv.data() + kv_cache_size / 2;
    std::vector<err_acc> per_row_head((size_t)R * Heads), per_row_head_bf16((size_t)R * Heads);
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < R; r++) {
        std::vector<double> out(DH);
        for (int h = 0; h < Heads; h++) {
            ref_attention_row(out.data(), q.data() + (size_t)rows[r] * DQ + h * DH, k_cache, v_cache, L_begin + rows[r], h / (Heads / KV_heads));
            for (int d = 0; d < DH; d++) {
                const double g = (double)(float)o[(size_t)rows[r] * DQ + h * DH + d];
                per_row_head[(size_t)r * Heads + h].add(g, out[d]);
                per_row_head_bf16[(size_t)r * Heads + h].add((double)(float)bf16((float)out[d]), out[d]);
            }
        }
    }
    err_acc all, all_bf16;
    std::vector<err_acc> head(Heads);
    for (int r = 0; r < R; r++)
        for (int h = 0; h < Heads; h++) {
            head[h].merge(per_row_head[(size_t)r * Heads + h]);
            all.merge(per_row_head[(size_t)r * Heads + h]);
            all_bf16.merge(per_row_head_bf16[(size_t)r * Heads + h]);
        }
    double worst_cos = 1.0, worst_rel = 0.0, worst_max = 0.0;
    int worst_h = 0;
    for (int h = 0; h < Heads; h++) {
        if (head[h].cos() < worst_cos) { worst_cos = head[h].cos(); worst_h = h; }
        worst_rel = std::max(worst_rel, head[h].rel_l2());
        worst_max = std::max(worst_max, head[h].max_err);
        if (vm["per-head"].as<int>())
            std::cout << "HEAD " << h << " cos=" << std::setprecision(6) << head[h].cos() << " relL2=" << head[h].rel_l2()
                      << " max_err=" << head[h].max_err << " max_ref=" << head[h].max_ref << std::endl;
    }

    std::sort(times.begin(), times.end());
    const double us_med = times[times.size() / 2];
    const double us_min = times.front();
    double macs = 0.0;
    for (int r = 0; r < L; r++) macs += (double)(L_begin + r + 1);
    macs *= 2.0 * Heads * DH;
    std::cout << std::setprecision(6)
              << "ACC L=" << L << " B=" << L_begin << " qk_w=" << qk_w << " round=" << round_mode << " rows=" << R
              << " cos=" << all.cos() << " relL2=" << all.rel_l2() << " max_err=" << all.max_err << " max_ref=" << all.max_ref
              << " | worst head " << worst_h << " cos=" << worst_cos << " worst relL2=" << worst_rel << " worst max_err=" << worst_max
              << " | bf16-rounded ref: cos=" << all_bf16.cos() << " relL2=" << all_bf16.rel_l2() << std::endl;
    std::cout << "SUMMARY L=" << L << " B=" << L_begin << " round=" << round_mode << std::fixed << std::setprecision(0)
              << " us/call(median)=" << us_med << " us/call(min)=" << us_min
              << " useful TFLOPS=" << std::setprecision(2) << 2.0 * macs / (us_med * 1e-6) / 1e12
              << " host_pack_ms=" << std::setprecision(1) << std::chrono::duration<double, std::milli>(t_pack1 - t_pack0).count()
              << " hash=" << std::hex << fnv1a(o.data(), o.size() * sizeof(bf16)) << std::dec << std::endl;
    return 0;
}
