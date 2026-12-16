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

// embedding_gemma2 global layer: 4 q heads sharing one kv head (MQA), head dim 512, bidirectional over all keys.
using namespace eg2_global;
static constexpr int KV_heads = 1;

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

// The kernel's inputs (all tiles 8 x 8, 72 bytes):
//   q    [round][group][port][core 8][dh/8][2][72]   a core's 16 rows of one head, a tile row = 8 dh of one query row
//   K    [L/16][dh/8][2][72]                          a tile row = 8 dh of one key
//   V^T  [L/128][dh/16][key tile 8][4][72]            a tile row = 8 keys of one dh column, [V00 V01 V10 V11] per
//                                                     dh pair and key tile (see _attn_pv_pair)
// q row (pos, head) goes to the core (row r, column c) with c = 2 head + c', where pos % 128 = (2 (r % 2) + c') 16 +
// (r / 2) 64 + i; that core is number (c % 4) 4 + r of group c / 4, on port number / 8.
static void gen_global_layout(uint8_t* q_out, uint8_t* kv_out, const bf16* q, const bf16* k, const bf16* v, int L_padded) {
    const int DQ = Heads * DH;
    #pragma omp parallel for collapse(2)
    for (int pos = 0; pos < L_padded; pos++)
        for (int h = 0; h < Heads; h++) {
            const int off = pos % rows_per_round, rem = off % 64;
            const int c = 2 * h + (rem / 16) % 2, r = (off / 64) * 2 + rem / 32;
            const int member = (c % 4) * 4 + r;
            uint8_t* base = q_out + (size_t)(pos / rows_per_round * 2 + c / 4) * 2 * q_port_bytes + (size_t)member * 16 * row_bytes;
            const int i = off % 16;
            for (int kb = 0; kb < DH / 8; kb++)
                bfp16_block(base + (size_t)(kb * 2 + i / 8) * 72 + (i % 8) * 9, q + (size_t)pos * DQ + h * DH + kb * 8, 1);
        }
    #pragma omp parallel for
    for (int t = 0; t < L_padded; t++)
        for (int kb = 0; kb < DH / 8; kb++)
            bfp16_block(kv_out + (((size_t)(t / 16) * (DH / 8) + kb) * 2 + (t % 16) / 8) * 72 + (t % 8) * 9, k + (size_t)t * DH + kb * 8, 1);
    uint8_t* v_out = kv_out + (size_t)L_padded * row_bytes;
    #pragma omp parallel for
    for (int t = 0; t < L_padded; t += 8)
        for (int d = 0; d < DH; d++) {
            const int db = d / 8;
            bfp16_block(v_out + ((size_t)(t / 128) * (DH / 16 * 32) + (size_t)(db / 2) * 32 + (size_t)((t % 128) / 16) * 4 + (db % 2) * 2 + (t % 16) / 8) * 72 + (d % 8) * 9,
                        v + (size_t)t * DH + d, DH);
        }
}

// fp32 attention for one query row of one head over keys 0 .. L_valid - 1 (attention scale 1)
static void cpu_attention_row(float* out, const bf16* q_row, const bf16* k_cache, const bf16* v_cache, int L_valid) {
    std::vector<float> score(L_valid);
    float max_score = -INFINITY;
    for (int t = 0; t < L_valid; t++) {
        const bf16* k_row = k_cache + (size_t)t * DH;
        float dot = 0.0f;
        for (int d = 0; d < DH; d++) dot += (float)q_row[d] * (float)k_row[d];
        score[t] = dot;
        max_score = std::max(max_score, dot);
    }
    float sum = 0.0f;
    for (float& x : score) {
        x = std::exp(x - max_score);
        sum += x;
    }
    for (int d = 0; d < DH; d++) out[d] = 0.0f;
    for (int t = 0; t < L_valid; t++) {
        const bf16* v_row = v_cache + (size_t)t * DH;
        const float p = score[t] / sum;
        for (int d = 0; d < DH; d++) out[d] += p * (float)v_row[d];
    }
}

int main(int argc, char **argv) {
    po::options_description desc("Allowed options");
    po::variables_map vm;
    arg_utils::add_default_options(desc);
    desc.add_options()("len,L", po::value<int>()->default_value(2048), "query rows (prompt length)");
    desc.add_options()("iters,i", po::value<int>()->default_value(3), "timed calls (after 1 warmup)");
    desc.add_options()("zero_q,z", po::bool_switch()->default_value(false), "q = 0: uniform attention over the visible keys");
    desc.add_options()("check,c", po::value<int>()->default_value(48), "query rows checked against the CPU (all heads)");
    desc.add_options()("xclbin,x", po::value<std::string>()->default_value("build/final/xclbins/attn.xclbin"), "xclbin");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["len"].as<int>();
    const int iters = vm["iters"].as<int>();
    const int check_rows = vm["check"].as<int>();
    const int MAX_L = padded(L);
    const int DQ = Heads * DH;
    const int DKV = KV_heads * DH;
    const size_t kv_cache_size = (size_t)2 * MAX_L * DKV;
    const float q_scale = getenv("EG2_QSCALE") ? atof(getenv("EG2_QSCALE")) : 0.1f;

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = attn_mgr->create_app();
    gen_global_seq(app.seq(), L, MAX_L);

    buffer<bf16> o = app.create_bo_buffer<bf16>((size_t)MAX_L * DQ);
    buffer<bf16> q((size_t)MAX_L * DQ);
    buffer<bf16> kv(kv_cache_size);
    {
        // rows L .. MAX_L stay zero (the engine pads the same way)
        std::mt19937 rng(0);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const bool zq = vm["zero_q"].as<bool>();
        // q_norm / k_norm keep |q k| moderate; scale q so the scores spread over a few units, as in the model
        for (size_t i = 0; i < q.size(); i++) q[i] = bf16((int)(i / DQ) < L && !zq ? q_scale * dist(rng) : 0.0f);
        for (size_t i = 0; i < kv.size(); i++) kv[i] = bf16((int)((i % (kv_cache_size / 2)) / DKV) < L ? dist(rng) : 0.0f);
    }
    o.memset(bf16(0.0f));
    o.sync_to_device();

    buffer<uint8_t> qb = app.create_bo_buffer<uint8_t>((size_t)MAX_L * Heads * row_bytes);
    buffer<uint8_t> kvb = app.create_bo_buffer<uint8_t>((size_t)2 * MAX_L * row_bytes);
    gen_global_layout(qb.data(), kvb.data(), q.data(), kv.data(), kv.data() + kv_cache_size / 2, MAX_L);
    qb.sync_to_device();
    kvb.sync_to_device();
    auto call = [&]() { app(o, qb, kvb); };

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
    o.sync_from_device();
    header_print("attn", "call times (us):" << call_times.str());

    std::vector<int> rows = {0, 1, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 255, 256, L / 2, L - 2, L - 1};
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
            cpu_attention_row(out.data(), q.data() + (size_t)rows[r] * DQ + h * DH, k_cache, v_cache, L);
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
                std::cout << " " << std::fixed << std::setprecision(4) << gw / std::sqrt(gg * ww + 1e-30) << " (" << std::setprecision(3) << std::sqrt(ww / DH) << " " << std::sqrt(gg / DH) << ")";
            }
            std::cout << std::endl;
        }
    }
    print_error_metrics(get_error_metrics(got, want), "vs fp32 CPU (" + std::to_string(R) + " rows x 4 heads)");

    const double pairs = (double)L * L;
    const double macs = 2.0 * Heads * DH * pairs;
    const double us = total_us / iters;
    std::cout << "SUMMARY L=" << L << " us/call=" << std::fixed << std::setprecision(0) << us
              << " useful TMAC/s=" << std::setprecision(2) << macs / (us * 1e-6) / 1e12
              << " hash=" << std::hex << fnv1a(o.data(), (size_t)L * DQ * sizeof(bf16)) << std::dec << std::endl;
    return 0;
}
