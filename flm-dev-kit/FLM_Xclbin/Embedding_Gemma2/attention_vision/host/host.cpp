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

// embedding_gemma2 vision tower: heads of 64, each with its own K / V, bidirectional over all keys.
using namespace eg2_vattn;

static uint64_t fnv1a(const void* data, size_t bytes) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; i++) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// 8 fp32 bit patterns -> one bfp16 block: largest exponent byte + 8 two's complement mantissas
// q = signed 24-bit mantissa >> (17 + max_exp - exp), rounded to nearest and saturated (truncation floors every value, a
// bias that does not average out over a window of keys).
static void bfp16_block_bits(uint8_t* out, const uint32_t* bits) {
    uint32_t max_exp = 0;
    for (int i = 0; i < 8; i++) max_exp = std::max(max_exp, (bits[i] >> 23) & 0xFF);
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

// 8 bf16 values (stride apart), times scale (exact in fp32 for scale 1) -> one bfp16 block
static void bfp16_block(uint8_t* out, const bf16* v, size_t stride, float scale = 1.0f) {
    uint32_t bits[8];
    for (int i = 0; i < 8; i++) {
        const float x = (float)v[i * stride] * scale;
        memcpy(&bits[i], &x, 4);
    }
    bfp16_block_bits(out, bits);
}

// q's scale: scores in log2 units, so the kernel's softmax is exp2
constexpr float log2e = 1.44269504088896341f;

// bfp16 round trip of 8 values (stride apart), for a CPU reference on the kernel's own inputs
static void bfp16_fake_quant(bf16* v, size_t stride) {
    uint8_t blk[9];
    bfp16_block(blk, v, stride);
    for (int i = 0; i < 8; i++) v[i * stride] = bf16(std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 127 - 6));
}

// The kernel's inputs (layouts in seq_gen.hpp) from q, k, v bf16 [L][heads x 64]; the buffers start zeroed
static void gen_vattn_layout(uint8_t* q_out, uint8_t* kv_out, const bf16* q, const bf16* k, const bf16* v, const shape& s) {
    const int D = s.heads * DH;
    const uint32_t q_bytes = s.q_item_bytes / 16;
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < s.heads; h++)
        for (int r = 0; r < s.L_valid; r++) {
            const int c = r / s.chunk, member = (r % s.chunk) / s.lq, i = r % s.lq;
            uint8_t* base = q_out + (size_t)(h * s.chunks + c) * s.q_item_bytes + (size_t)member * q_bytes;
            for (int kb = 0; kb < DH / 8; kb++)
                bfp16_block(base + (size_t)((i / 8) * 8 + kb) * 72 + (i % 8) * 9, q + (size_t)r * D + h * DH + kb * 8, 1, log2e);
        }
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < s.heads; h++)
        for (int t = 0; t < s.L_valid; t++)
            for (int kb = 0; kb < DH / 8; kb++)
                bfp16_block(kv_out + (size_t)h * s.kv_head_bytes + (size_t)(t / KBLK) * piece_bytes + (size_t)((((t % KBLK) / 32) * 8 + kb) * 4 + ((t % KBLK) / 8) % 4) * 72 + (t % 8) * 9,
                            k + (size_t)t * D + h * DH + kb * 8, 1);
    uint8_t* v_out = kv_out + (size_t)s.heads * s.kv_head_bytes;
    #pragma omp parallel for collapse(2)
    for (int h = 0; h < s.heads; h++)
        for (int t = 0; t < s.Lk; t += 8)
            for (int d = 0; d < DH; d++) {
                const int dt = d / 8, kt = (t % KBLK) / 8;
                bfp16_block(v_out + (size_t)h * s.kv_head_bytes + (size_t)(t / KBLK) * piece_bytes + (size_t)(((dt / 2) * 8 + kt) * 2 + dt % 2) * 72 + (d % 8) * 9,
                            v + (size_t)t * D + h * DH + d, D);
            }
}

// fp32 attention for one query row of one head over keys 0 .. L_valid - 1 (attention scale 1); k / v [L][64]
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
    desc.add_options()("len,L", po::value<int>()->default_value(2394), "query rows (patches)");
    desc.add_options()("heads,H", po::value<int>()->default_value(12), "heads");
    desc.add_options()("lq,q", po::value<int>()->default_value(64), "rows per core (the build's LQ)");
    desc.add_options()("iters,i", po::value<int>()->default_value(3), "timed calls (after 1 warmup)");
    desc.add_options()("zero_q,z", po::bool_switch()->default_value(false), "q = 0: uniform attention over the visible keys");
    desc.add_options()("check,c", po::value<int>()->default_value(48), "query rows checked against the CPU (all heads)");
    desc.add_options()("xclbin,x", po::value<std::string>()->default_value("build/final/xclbins/attn.xclbin"), "xclbin");
    arg_utils::parse_options(argc, argv, desc, vm);

    const int L = vm["len"].as<int>();
    const int iters = vm["iters"].as<int>();
    const int check_rows = vm["check"].as<int>();
    const shape sh = make_shape(L, vm["heads"].as<int>(), vm["lq"].as<int>());
    const int Heads = sh.heads;
    const int D = Heads * DH;
    const float q_scale = getenv("EG2_QSCALE") ? atof(getenv("EG2_QSCALE")) : 0.3f;

    xrt::device npu_device = xrt::device(0);
    npu_xclbin_manager xclbin_mgr(npu_device::device_npu2, &npu_device, false);
    npu_app_manager* attn_mgr = xclbin_mgr.register_xclbin(vm["xclbin"].as<std::string>());
    npu_app app = attn_mgr->create_app();
    gen_vattn_seq(app.seq(), sh);

    buffer<bf16> o = app.create_bo_buffer<bf16>(o_elems(sh));
    // q, k, v [Lk][D]: rows L .. Lk stay zero (the engine pads the same way)
    buffer<bf16> q((size_t)sh.Lk * D), k((size_t)sh.Lk * D), v((size_t)sh.Lk * D);
    {
        std::mt19937 rng(0);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        const bool zq = vm["zero_q"].as<bool>();
        for (size_t i = 0; i < q.size(); i++) {
            const bool real = (int)(i / D) < L;
            q[i] = bf16(real && !zq ? q_scale * dist(rng) : 0.0f);
            k[i] = bf16(real ? dist(rng) : 0.0f);
            v[i] = bf16(real ? dist(rng) : 0.0f);
        }
    }
    o.memset(bf16(0.0f));
    o.sync_to_device();

    buffer<uint8_t> qb = app.create_bo_buffer<uint8_t>(q_size(sh));
    buffer<uint8_t> kvb = app.create_bo_buffer<uint8_t>(kv_size(sh));
    qb.memset(0);
    kvb.memset(0);
    gen_vattn_layout(qb.data(), kvb.data(), q.data(), k.data(), v.data(), sh);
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

    std::vector<int> rows = {0, 1, 7, 8, 15, 16, 63, 64, 65, 127, 1023, 1024, L / 2, L - 2, L - 1};
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int r) { return r < 0 || r >= L; }), rows.end());
    std::mt19937 rng(2);
    std::uniform_int_distribution<int> pick(0, L - 1);
    while ((int)rows.size() < check_rows) rows.push_back(pick(rng));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

    if (getenv("EG2_QREF")) {
        for (int r = 0; r < L; r++)
            for (int i = 0; i < D; i += 8) {
                bfp16_fake_quant(q.data() + (size_t)r * D + i, 1);
                bfp16_fake_quant(k.data() + (size_t)r * D + i, 1);
            }
        for (int t = 0; t + 8 <= sh.Lk; t += 8)
            for (int i = 0; i < D; i++) bfp16_fake_quant(v.data() + (size_t)t * D + i, D);
    }
    const int R = rows.size();
    buffer<bf16> got((size_t)R * D);
    buffer<bf16> want((size_t)R * D);
    #pragma omp parallel for schedule(dynamic)
    for (int r = 0; r < R; r++) {
        std::vector<float> out(DH);
        std::vector<bf16> kh((size_t)L * DH), vh((size_t)L * DH);
        for (int h = 0; h < Heads; h++) {
            for (int t = 0; t < L; t++)
                for (int d = 0; d < DH; d++) {
                    kh[(size_t)t * DH + d] = k[(size_t)t * D + h * DH + d];
                    vh[(size_t)t * DH + d] = v[(size_t)t * D + h * DH + d];
                }
            cpu_attention_row(out.data(), q.data() + (size_t)rows[r] * D + h * DH, kh.data(), vh.data(), L);
            for (int d = 0; d < DH; d++) {
                want[(size_t)r * D + h * DH + d] = bf16(out[d]);
                got[(size_t)r * D + h * DH + d] = o[((size_t)h * sh.rows + rows[r]) * DH + d];
            }
        }
    }
    if (getenv("EG2_ROWS")) {
        for (int r = 0; r < R; r++) {
            std::cout << "row " << std::setw(5) << rows[r];
            for (int h = 0; h < Heads; h++) {
                double gw = 0, gg = 0, ww = 0;
                for (int d = 0; d < DH; d++) {
                    const double a = (float)got[(size_t)r * D + h * DH + d], b = (float)want[(size_t)r * D + h * DH + d];
                    gw += a * b; gg += a * a; ww += b * b;
                }
                std::cout << " " << std::fixed << std::setprecision(4) << gw / std::sqrt(gg * ww + 1e-30);
            }
            std::cout << std::endl;
        }
    }
    print_error_metrics(get_error_metrics(got, want), "vs fp32 CPU (" + std::to_string(R) + " rows x " + std::to_string(Heads) + " heads)");

    const double macs = 2.0 * Heads * DH * (double)L * L;
    const double us = total_us / iters;
    std::cout << "SUMMARY L=" << L << " lq=" << sh.lq << " us/call=" << std::fixed << std::setprecision(0) << us
              << " useful TMAC/s=" << std::setprecision(2) << macs / (us * 1e-6) / 1e12
              << " hash=" << std::hex << fnv1a(o.data(), o_elems(sh) * sizeof(bf16)) << std::dec << std::endl;
    return 0;
}
