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

namespace po = boost::program_options;

static constexpr int Heads = vis_heads;
static constexpr int DH = vis_dh;
static constexpr int D = Heads * DH;
static constexpr int DHB = DH / 8;

static uint64_t fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// 8 bf16 values (stride apart) -> one bfp16 block: largest exponent byte + 8 two's complement mantissas,
// q = signed 24-bit mantissa >> (17 + max_exp - exp) rounded to nearest (VA_TRUNC=1: truncated), the shift capped at 31.
static void bfp16_block(uint8_t* out, const bf16* v, size_t stride) {
    uint32_t bits[8];
    uint32_t max_exp = 0;
    for (int i = 0; i < 8; i++) {
        uint16_t b;
        memcpy(&b, v + i * stride, 2);
        bits[i] = (uint32_t)b << 16;
        max_exp = std::max(max_exp, (bits[i] >> 23) & 0xFF);
    }
    out[0] = (uint8_t)max_exp;
    for (int i = 0; i < 8; i++) {
        const uint32_t exp = (bits[i] >> 23) & 0xFF;
        int32_t mantissa = (int32_t)((bits[i] & 0x7FFFFF) | (exp ? 0x800000 : 0));
        if (bits[i] >> 31) mantissa = -mantissa;
        const int shift = std::min<int>(17 + max_exp - exp, 31);
        if (getenv("VA_TRUNC")) {
            out[1 + i] = (uint8_t)(mantissa >> shift);
        } else {
            // round to nearest like the NPU's conversion under round-to-nearest-even (a truncating pack biases every value
            // by half a step, which dominates a near-uniform softmax average)
            const int32_t rounded = (int32_t)(((int64_t)mantissa + ((int64_t)1 << (shift - 1))) >> shift);
            out[1 + i] = (uint8_t)std::min<int32_t>(std::max<int32_t>(rounded, -128), 127);
        }
    }
}

// The kernel's inputs (all tiles 8 x 8, 72 bytes; a tile row is one bfp16 block):
//   q    [head][Lq_pad / 16][9 dh blocks][2 row groups][72]       q pre-scaled by 1/sqrt(72), zero rows past L
//   kv   [head][kv_blocks][K 5184 B][V^T 5184 B], per 64-key block:
//        K    [key tile 0..3][9 dh blocks][2 key groups][72]      a tile row = 8 dh of one key
//        V^T  [dh pair 0..3][key tile 0..3][V00 V01 V10 V11][72], then [key tile 0..3][V0 V1][72] for dh block 8;
//             V(j, kb) = dh block 2 pair + j, keys 8 kb .. 8 kb + 7 of the tile; a tile row = 8 keys of one dh column
// q, k, v: [L_pad][16 * 72] bf16, rows past L zero (L_pad >= both paddings).
static void gen_vision_bfp16_layout(uint8_t* q_out, uint8_t* kv_out, const bf16* q, const bf16* k, const bf16* v, int Lq_pad, int kv_blocks) {
    const size_t row_bytes = vis_row_bytes;
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < Heads; h++)
        for (int r = 0; r < Lq_pad; r++)
            for (int kb = 0; kb < DHB; kb++)
                bfp16_block(q_out + ((size_t)h * Lq_pad + (r / 16) * 16) * row_bytes + ((kb * 2) + (r % 16) / 8) * 72 + (r % 8) * 9,
                            q + (size_t)r * D + h * DH + kb * 8, 1);
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < Heads; h++)
        for (int blk = 0; blk < kv_blocks; blk++) {
            uint8_t* kb_out = kv_out + ((size_t)h * kv_blocks + blk) * vis_block_bytes;
            uint8_t* vb_out = kb_out + vis_block_bytes / 2;
            for (int t = 0; t < vis_block_keys; t++)
                for (int kb = 0; kb < DHB; kb++)
                    bfp16_block(kb_out + (((t / 16) * DHB + kb) * 2 + (t % 16) / 8) * 72 + (t % 8) * 9,
                                k + (size_t)(blk * vis_block_keys + t) * D + h * DH + kb * 8, 1);
            for (int t = 0; t < vis_block_keys; t += 8)
                for (int d = 0; d < DH; d++) {
                    const int dblk = d / 8, kt = t / 16, kb = (t % 16) / 8;
                    const int tile = dblk < DHB - 1 ? (dblk / 2) * 16 + kt * 4 + (dblk % 2) * 2 + kb
                                                    : 4 * 16 + kt * 2 + kb;
                    bfp16_block(vb_out + tile * 72 + (d % 8) * 9, v + (size_t)(blk * vis_block_keys + t) * D + h * DH + d, D);
                }
        }
}

// fp64 attention of one query row of one head over keys [0, L), scale 1/sqrt(72).
static void cpu_attention_row(float* out, const bf16* q_row, const bf16* k, const bf16* v, int L, int h) {
    std::vector<double> score(L);
    double max_score = -INFINITY;
    for (int t = 0; t < L; t++) {
        const bf16* k_row = k + (size_t)t * D + h * DH;
        double dot = 0.0;
        for (int d = 0; d < DH; d++) dot += (double)(float)q_row[d] * (double)(float)k_row[d];
        score[t] = dot / std::sqrt((double)DH);
        max_score = std::max(max_score, score[t]);
    }
    double sum = 0.0;
    for (int t = 0; t < L; t++) {
        score[t] = std::exp(score[t] - max_score);
        sum += score[t];
    }
    std::vector<double> acc(DH, 0.0);
    for (int t = 0; t < L; t++) {
        const bf16* v_row = v + (size_t)t * D + h * DH;
        const double p = score[t] / sum;
        for (int d = 0; d < DH; d++) acc[d] += p * (double)(float)v_row[d];
    }
    for (int d = 0; d < DH; d++) out[d] = (float)acc[d];
}

int main(int argc, char **argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("len,L", po::value<int>()->default_value(3680), "tokens (queries = keys)");
    desc.add_options()("iters,i", po::value<int>()->default_value(5), "timed calls (after 1 warmup)");
    desc.add_options()("check,c", po::value<int>()->default_value(48), "query rows checked against the CPU (all heads)");
    desc.add_options()("qscale,s", po::value<float>()->default_value(1.0f), "q multiplier (sharper softmax when > 1)");
    desc.add_options()("log2e,e", po::bool_switch()->default_value(false), "q pre-scale also by log2(e) (kernels scoring in base 2)");
    desc.add_options()("xclbin,x", po::value<std::string>()->default_value("build/final/xclbins/attn.xclbin"), "xclbin");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["len"].as<int>();
    const int iters = vm["iters"].as<int>();
    const int check_rows = vm["check"].as<int>();
    const float qscale = vm["qscale"].as<float>();
    const int Lq_pad = vis_lq_pad(L);
    const int kv_blocks = vis_kv_blocks(L);
    const int L_pad = std::max(Lq_pad, kv_blocks * vis_block_keys);

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = attn_mgr->create_app();
    gen_vision_attn_seq(app.seq(), L);

    buffer<bf16> o = app.create_bo_buffer<bf16>((size_t)Lq_pad * D);
    buffer<bf16> q((size_t)L_pad * D), qs((size_t)L_pad * D), k((size_t)L_pad * D), v((size_t)L_pad * D);
    {
        q.memset(bf16(0.0f));
        k.memset(bf16(0.0f));
        v.memset(bf16(0.0f));
        std::mt19937 rng(0);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < (size_t)L * D; i++) q[i] = bf16(dist(rng) * qscale);
        for (size_t i = 0; i < (size_t)L * D; i++) k[i] = bf16(dist(rng));
        for (size_t i = 0; i < (size_t)L * D; i++) v[i] = bf16(dist(rng));
        const float inv_sqrt_dh = (vm["log2e"].as<bool>() ? 1.4426950408889634f : 1.0f) / std::sqrt((float)DH);
        for (size_t i = 0; i < q.size(); i++) qs[i] = bf16((float)q[i] * inv_sqrt_dh);
    }
    o.memset(bf16(0.0f));
    o.sync_to_device();

    buffer<uint8_t> qb = app.create_bo_buffer<uint8_t>((size_t)Heads * Lq_pad * vis_row_bytes);
    buffer<uint8_t> kvb = app.create_bo_buffer<uint8_t>((size_t)Heads * kv_blocks * vis_block_bytes);
    time_utils::time_point pack_start = time_utils::now();
    gen_vision_bfp16_layout(qb.data(), kvb.data(), qs.data(), k.data(), v.data(), Lq_pad, kv_blocks);
    time_utils::time_point pack_stop = time_utils::now();
    qb.sync_to_device();
    kvb.sync_to_device();
    auto call = [&]() { app(o, qb, kvb); };

    call();
    o.sync_from_device();
    const uint64_t first_hash = fnv1a(o.data(), (size_t)L * D * sizeof(bf16));
    double total_us = 0.0, best_us = 1e30;
    std::ostringstream call_times;
    for (int i = 0; i < iters; i++) {
        time_utils::time_point start = time_utils::now();
        call();
        time_utils::time_point stop = time_utils::now();
        double us = time_utils::duration_us(start, stop).first;
        total_us += us;
        best_us = std::min(best_us, us);
        call_times << " " << (int)us;
    }
    o.sync_from_device();
    const uint64_t hash = fnv1a(o.data(), (size_t)L * D * sizeof(bf16));
    header_print("attn", "call times (us):" << call_times.str() << "  host pack (us): " << (int)time_utils::duration_us(pack_start, pack_stop).first);

    std::vector<int> rows = {0, 1, 15, 16, 63, 64, L - 1};
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> pick(0, L - 1);
    while ((int)rows.size() < check_rows) rows.push_back(pick(rng));
    for (auto& r : rows) r = std::min(std::max(r, 0), L - 1);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

    const int R = rows.size();
    buffer<bf16> got((size_t)R * D);
    buffer<bf16> want((size_t)R * D);
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < R; r++) {
        std::vector<float> out(DH);
        for (int h = 0; h < Heads; h++) {
            cpu_attention_row(out.data(), q.data() + (size_t)rows[r] * D + h * DH, k.data(), v.data(), L, h);
            for (int d = 0; d < DH; d++) {
                want[(size_t)r * D + h * DH + d] = bf16(out[d]);
                got[(size_t)r * D + h * DH + d] = o[(size_t)rows[r] * D + h * DH + d];
            }
        }
    }
    print_error_metrics(get_error_metrics(got, want), "vs fp64 CPU (" + std::to_string(R) + " rows x 16 heads)");
    if (getenv("VA_DEBUG")) {
        size_t nan_count = 0;
        for (size_t i = 0; i < (size_t)L * D; i++) nan_count += std::isnan((float)o[i]) ? 1 : 0;
        std::cout << "debug nan=" << nan_count << " of " << (size_t)L * D << "\n";
        for (int r : {0, 1, 8, 9, 16}) {
            std::vector<float> out(DH);
            cpu_attention_row(out.data(), q.data() + (size_t)r * D, k.data(), v.data(), L, 0);
            std::cout << "row " << r << " got:";
            for (int d = 0; d < 10; d++) std::cout << " " << (float)o[(size_t)r * D + d];
            std::cout << "\n       want:";
            for (int d = 0; d < 10; d++) std::cout << " " << out[d];
            std::cout << "\n";
        }
    }

    const double flops = 4.0 * Heads * DH * (double)L * L;
    const double flops_pad = 4.0 * Heads * DH * (double)Lq_pad * kv_blocks * vis_block_keys;
    const double us = total_us / iters;
    std::cout << "SUMMARY L=" << L << " us/call=" << std::fixed << std::setprecision(0) << us << " best=" << best_us
              << " useful TOPS=" << std::setprecision(2) << flops / (us * 1e-6) / 1e12
              << " padded TOPS=" << flops_pad / (us * 1e-6) / 1e12
              << " deterministic=" << (hash == first_hash ? "yes" : "NO")
              << " hash=" << std::hex << hash << std::dec << std::endl;
    return 0;
}
