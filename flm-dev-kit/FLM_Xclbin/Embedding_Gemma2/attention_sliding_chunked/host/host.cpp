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
#include <math.h>
#include "metrices.hpp"
#include "seq_gen.hpp"

namespace po = boost::program_options;

// embedding_gemma2 sliding layer: 4 q heads, 2 kv heads (GQA 2:1), head dim 256, bidirectional window.
static constexpr int Heads = 4;
static constexpr int KV_heads = 2;
static constexpr int DH = 256;

static uint64_t fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// 8 bf16 values (stride apart) -> one bfp16 block: largest exponent byte + 8 two's complement mantissas
// q = signed 24-bit mantissa >> (17 + max_exp - exp), rounded to nearest and saturated (truncation floors every value, a
// bias that does not average out over a window of keys).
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
        const int64_t q = ((int64_t)mantissa + ((int64_t)1 << (shift - 1))) >> shift;
        out[1 + i] = (uint8_t)(int8_t)std::clamp<int64_t>(q, -128, 127);
    }
}

// bfp16 round trip of 8 values (stride apart), for a CPU reference on the kernel's own inputs
static void bfp16_fake_quant(bf16* v, size_t stride) {
    uint8_t blk[9];
    bfp16_block(blk, v, stride);
    for (int i = 0; i < 8; i++) v[i * stride] = bf16(std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 127 - 6));
}

// The kernel's inputs (all tiles 8 x 8, 72 bytes, rows of 16 = 2 tiles stacked):
//   q    [head][L/16][dh/8][2][72]      a tile row = 8 dh of one query row
//   kv   [kv head][MAX_L/128][16 slots][4608]
//        slot j < 8:   K of keys 16 j .. 16 j + 15, [dh/8][2][72], a tile row = 8 dh of one key
//        slot 8 + j:   V^T dh blocks 2 j, 2 j + 1 | 16 + 2 j, 17 + 2 j, a tile row = 8 keys of one dh column
static void gen_mha_bfp16_layout(uint8_t* q_out, uint8_t* kv_out, const bf16* q, const bf16* kv, int L, int MAX_L, size_t kv_cache_size) {
    const int DQ = Heads * DH;
    const int DKV = KV_heads * DH;
    const size_t row_bytes = DH * 9 / 8;
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < Heads; h++)
        for (int r = 0; r < L; r++)
            for (int kb = 0; kb < DH / 8; kb++)
                bfp16_block(q_out + (size_t)h * L * row_bytes + (((size_t)(r / 16) * (DH / 8) + kb) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9,
                            q + (size_t)r * DQ + h * DH + kb * 8, 1);
    // kv: per kv head and 128-key block, 16 slots of 4608 B (seq_gen.hpp): slots 0 .. 7 the K tiles, slot 8 + j V^T dh blocks
    // 2 j, 2 j + 1 then 16 + 2 j, 17 + 2 j (each half [key tile][V00 V01 V10 V11], see attn_kernel.h)
    const bf16* v = kv + kv_cache_size / 2;
    const size_t block_bytes = 128 * 2 * row_bytes;
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < KV_heads; h++)
        for (int t = 0; t < MAX_L; t++)
            for (int kb = 0; kb < DH / 8; kb++)
                bfp16_block(kv_out + (size_t)h * MAX_L * 2 * row_bytes + (size_t)(t / 128) * block_bytes + (size_t)((t % 128) / 16) * 4608
                                + (kb * 2 + (t % 16) / 8) * 72 + (t % 8) * 9,
                            kv + (size_t)t * DKV + h * DH + kb * 8, 1);
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < KV_heads; h++)
        for (int t = 0; t < MAX_L; t += 8)
            for (int d = 0; d < DH; d++) {
                const int db = d / 8, piece = db / 2;
                const int inner = ((t % 128) / 16) * 4 + (db % 2) * 2 + (t % 16) / 8;
                bfp16_block(kv_out + (size_t)h * MAX_L * 2 * row_bytes + (size_t)(t / 128) * block_bytes + (size_t)(8 + piece % 8) * 4608
                                + (piece / 8) * 2304 + inner * 72 + (d % 8) * 9,
                            v + (size_t)t * DKV + h * DH + d, DKV);
            }
}

// fp32 attention for one query row of one head; keys max(0, pos - W) .. min(L_valid - 1, pos + W).
static void cpu_attention_row(float* out, const bf16* q_row, const bf16* k_cache, const bf16* v_cache, int pos, int kv_head, int L_valid, int W) {
    const int kv_stride = KV_heads * DH;
    const int k0 = std::max(0, pos - W), k1 = std::min(L_valid - 1, pos + W);
    std::vector<float> score(k1 - k0 + 1);
    float max_score = -INFINITY;
    for (int t = k0; t <= k1; t++) {
        const bf16* k_row = k_cache + (size_t)t * kv_stride + kv_head * DH;
        float dot = 0.0f;
        for (int d = 0; d < DH; d++) dot += (float)q_row[d] * (float)k_row[d];
        score[t - k0] = dot;   // attention scale 1
        max_score = std::max(max_score, score[t - k0]);
    }
    float sum = 0.0f;
    for (float& x : score) {
        x = std::exp(x - max_score);
        sum += x;
    }
    for (int d = 0; d < DH; d++) out[d] = 0.0f;
    for (int t = k0; t <= k1; t++) {
        const bf16* v_row = v_cache + (size_t)t * kv_stride + kv_head * DH;
        const float p = score[t - k0] / sum;
        for (int d = 0; d < DH; d++) out[d] += p * (float)v_row[d];
    }
}

int main(int argc, char **argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("len,L", po::value<int>()->default_value(2048), "query rows (prompt length)");
    desc.add_options()("window,W", po::value<int>()->default_value(512), "sliding window: keys |k - q| <= W");
    desc.add_options()("iters,i", po::value<int>()->default_value(3), "timed calls (after 1 warmup)");
    desc.add_options()("zero_q,z", po::bool_switch()->default_value(false), "q = 0: uniform attention over the visible keys");
    desc.add_options()("check,c", po::value<int>()->default_value(48), "query rows checked against the CPU (all heads)");
    desc.add_options()("xclbin,x", po::value<std::string>()->default_value("build/final/xclbins/attn.xclbin"), "xclbin");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["len"].as<int>();
    const int W = vm["window"].as<int>();
    const int iters = vm["iters"].as<int>();
    const int check_rows = vm["check"].as<int>();
    const int MAX_L = sliding_padded(L);
    const int DQ = Heads * DH;
    const int DKV = KV_heads * DH;
    const size_t kv_cache_size = (size_t)2 * MAX_L * DKV;

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = attn_mgr->create_app();
    gen_sliding_seq(app.seq(), L, MAX_L, W, Heads, KV_heads, DH);

    // o: bfp16 [MAX_L / 8][DQ / 8][8 rows][9 B] (the o projection's x), decoded into ob after the run
    buffer<uint8_t> ox = app.create_bo_buffer<uint8_t>((size_t)MAX_L * DQ * 9 / 8);
    buffer<bf16> o((size_t)MAX_L * DQ);
    buffer<bf16> q((size_t)MAX_L * DQ);
    buffer<bf16> kv(kv_cache_size);
    {
        // rows L .. MAX_L stay zero (the engine pads the same way)
        std::mt19937 rng(0);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const bool zq = vm["zero_q"].as<bool>();
        for (size_t i = 0; i < q.size(); i++) q[i] = bf16((int)(i / DQ) < L && !zq ? dist(rng) : 0.0f);
        for (size_t i = 0; i < kv.size(); i++) kv[i] = bf16((int)((i % (kv_cache_size / 2)) / DKV) < L ? dist(rng) : 0.0f);
    }
    ox.memset(0);
    ox.sync_to_device();

    buffer<uint8_t> qb = app.create_bo_buffer<uint8_t>((size_t)MAX_L * Heads * DH * 9 / 8);
    buffer<uint8_t> kvb = app.create_bo_buffer<uint8_t>((size_t)2 * KV_heads * MAX_L * DH * 9 / 8);
    gen_mha_bfp16_layout(qb.data(), kvb.data(), q.data(), kv.data(), MAX_L, MAX_L, kv_cache_size);
    qb.sync_to_device();
    kvb.sync_to_device();
    auto call = [&]() { app(ox, qb, kvb); };

    call();
    double total_us = 0.0;
    std::ostringstream call_times;
    for (int i = 0; i < iters; i++) {
        time_utils::time_point start = time_utils::now();
        call();
        time_utils::time_point stop = time_utils::now();
        double us = time_utils::duration_us(start, stop).first;
        total_us += us;
        call_times << " " << (int)us;
    }
    ox.sync_from_device();
    header_print("attn", "call times (us):" << call_times.str());
    for (int r = 0; r < MAX_L; r++)
        for (int c = 0; c < DQ; c++) {
            const uint8_t* blk = ox.data() + (size_t)r / 8 * DQ * 9 + (size_t)c / 8 * 72 + r % 8 * 9;
            o[(size_t)r * DQ + c] = bf16(blk[0] ? std::ldexp((float)(int8_t)blk[1 + c % 8], (int)blk[0] - 133) : 0.0f);
        }

    std::vector<int> rows = {0, 1, 15, 16, 127, 128, 255, 256, 511, 512, 513, L / 2, L - 2, L - 1};
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int r) { return r < 0 || r >= L; }), rows.end());
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> pick(0, L - 1);
    while ((int)rows.size() < check_rows) rows.push_back(pick(rng));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

    if (getenv("EG2_QREF")) {
        for (int r = 0; r < L; r++)
            for (int i = 0; i < DQ; i += 8) bfp16_fake_quant(q.data() + (size_t)r * DQ + i, 1);
        for (int t = 0; t < L; t++)
            for (int i = 0; i < DKV; i += 8) bfp16_fake_quant(kv.data() + (size_t)t * DKV + i, 1);
        for (int t = 0; t + 8 <= MAX_L; t += 8)
            for (int i = 0; i < DKV; i++) bfp16_fake_quant(kv.data() + kv_cache_size / 2 + (size_t)t * DKV + i, DKV);
    }
    const int R = rows.size();
    buffer<bf16> got((size_t)R * DQ);
    buffer<bf16> want((size_t)R * DQ);
    const bf16* k_cache = kv.data();
    const bf16* v_cache = kv.data() + kv_cache_size / 2;
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < R; r++) {
        std::vector<float> out(DH);
        for (int h = 0; h < Heads; h++) {
            cpu_attention_row(out.data(), q.data() + (size_t)rows[r] * DQ + h * DH, k_cache, v_cache, rows[r], h / (Heads / KV_heads), L, W);
            for (int d = 0; d < DH; d++) {
                want[(size_t)r * DQ + h * DH + d] = bf16(out[d]);
                got[(size_t)r * DQ + h * DH + d] = o[(size_t)rows[r] * DQ + h * DH + d];
            }
        }
    }
    if (getenv("EG2_ROWS")) {
        for (int r = 0; r < R; r++) {
            std::cout << "row " << std::setw(5) << rows[r];
            for (int h = 0; h < Heads; h++) {
                double gw = 0, gg = 0, ww = 0;
                for (int d = 0; d < DH; d++) {
                    const double a = (float)got[(size_t)r * DQ + h * DH + d], b = (float)want[(size_t)r * DQ + h * DH + d];
                    gw += a * b; gg += a * a; ww += b * b;
                }
                std::cout << " " << std::fixed << std::setprecision(4) << gw / std::sqrt(gg * ww + 1e-30) << " (" << std::setprecision(3) << std::sqrt(ww / DH) << ")";
            }
            std::cout << std::endl;
        }
    }
    print_error_metrics(get_error_metrics(got, want), "vs fp32 CPU (" + std::to_string(R) + " rows x 4 heads)");

    double pairs = 0;
    for (int r = 0; r < L; r++) pairs += std::min(L - 1, r + W) - std::max(0, r - W) + 1;
    const double macs = 2.0 * Heads * DH * pairs;
    const double us = total_us / iters;
    std::cout << "SUMMARY L=" << L << " W=" << W << " us/call=" << std::fixed << std::setprecision(0) << us
              << " useful TMAC/s=" << std::setprecision(2) << macs / (us * 1e-6) / 1e12
              << " hash=" << std::hex << fnv1a(o.data(), (size_t)L * DQ * sizeof(bf16)) << std::dec << std::endl;
    return 0;
}
