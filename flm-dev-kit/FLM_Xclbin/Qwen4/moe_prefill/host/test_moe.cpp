// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Standalone NPU hardware verification & benchmark for Qwen4/moe_prefill (q4m_moe).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "moe_seq.hpp"

using clk = std::chrono::steady_clock;

static constexpr int D = 2048;
static constexpr int FF = 512;
static constexpr int NE_REF = 16;   // unique random experts for accuracy & invariance
static constexpr int NE_BENCH = 256;

struct q4k_matrix {
    int N = 0, K = 0;
    std::vector<uint8_t> raw;   // [N/32][K/256] x 4736 B (q4nx layout)
    std::vector<float> W;       // [N][K] dequantized truth

    const uint8_t* block(int rb, int cb) const {
        return raw.data() + ((size_t)rb * (K / 256) + cb) * q4m_moe::UNIT_BYTES;
    }

    q4k_matrix(int N_, int K_, uint32_t seed) : N(N_), K(K_) {
        const int RB = N / 32, CB = K / 256;
        raw.resize((size_t)RB * CB * q4m_moe::UNIT_BYTES);
        W.resize((size_t)N * K);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < RB * CB; i++) {
            std::mt19937 rng(seed * 7919u + (uint32_t)i);
            std::uniform_int_distribution<int> byte_d(0, 255), six_d(0, 63);
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            uint8_t* b = raw.data() + (size_t)i * q4m_moe::UNIT_BYTES;
            const int rb = i / CB, cb = i % CB;
            for (int k = 0; k < 256; k++) {
                b[k] = (uint8_t)six_d(rng);
                b[256 + k] = (uint8_t)six_d(rng);
            }
            for (int k = 0; k < 4096; k++) b[512 + k] = (uint8_t)byte_d(rng);
            uint16_t* S = reinterpret_cast<uint16_t*>(b + 4608);
            uint16_t* M = reinterpret_cast<uint16_t*>(b + 4672);
            for (int r = 0; r < 32; r++) {
                S[r] = q4m_moe::f32_to_bf16_rne(4e-5f + 8e-5f * uni(rng));
                M[r] = q4m_moe::f32_to_bf16_rne(-3e-4f - 6e-4f * uni(rng));
            }
            for (int c = 0; c < 256; c++) {
                for (int r = 0; r < 32; r++) {
                    const int g = c / 32;
                    const int byt = b[512 + c * 16 + r / 2];
                    const int q = (r & 1) ? (byt >> 4) : (byt & 15);
                    W[(size_t)(32 * rb + r) * K + 256 * cb + c] =
                        (float)q * (q4m_moe::bf16_to_f32(S[r]) * b[g * 32 + r]) +
                        q4m_moe::bf16_to_f32(M[r]) * b[256 + g * 32 + r];
                }
            }
        }
    }
};

static void q4k_to_npu(uint8_t* dst, const uint8_t* src) {
    for (int H = 0; H < 2; H++) {
        for (int par = 0; par < 2; par++) {
            const int hp = 2 * H + par;
            for (int r = 0; r < 8; r++) {
                const int row = 16 * H + 2 * r + par;
                for (int g = 0; g < 8; g++) {
                    dst[hp * 64 + g * 8 + r] = src[g * 32 + row];
                    dst[256 + hp * 64 + g * 8 + r] = src[256 + g * 32 + row];
                }
                std::memcpy(dst + 4608 + hp * 16 + 2 * r, src + 4608 + 2 * row, 2);
                std::memcpy(dst + 4672 + hp * 16 + 2 * r, src + 4672 + 2 * row, 2);
            }
        }
    }
    for (int H = 0; H < 2; H++) {
        for (int kt = 0; kt < 32; kt++) {
            uint8_t* d0 = dst + 512 + 2048 * H + 32 * kt;
            uint8_t* d1 = d0 + 1024;
            for (int r = 0; r < 8; r++) {
                for (int k = 0; k < 8; k += 2) {
                    const uint8_t a = src[512 + (8 * kt + k) * 16 + 8 * H + r];
                    const uint8_t b = src[512 + (8 * kt + k + 1) * 16 + 8 * H + r];
                    d0[(r * 8 + k) / 2] = (uint8_t)((a & 0x0F) | (b << 4));
                    d1[(r * 8 + k) / 2] = (uint8_t)((a >> 4) | (b & 0xF0));
                }
            }
        }
    }
}

static void cpu_expert_ref(
    const uint16_t* const* row_ptrs,
    int n_rows,
    const q4k_matrix& gate,
    const q4k_matrix& up,
    const q4k_matrix& down,
    int exp_id,
    std::vector<double>& out) {
    out.assign((size_t)n_rows * D, 0.0);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_rows; r++) {
        double h[FF];
        for (int f = 0; f < FF; f++) {
            const float* wg = gate.W.data() + (size_t)(exp_id * FF + f) * D;
            const float* wu = up.W.data() + (size_t)(exp_id * FF + f) * D;
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < D; k++) {
                const double xk = (double)q4m_moe::bf16_to_f32(row_ptrs[r][k]);
                ag += xk * (double)wg[k];
                au += xk * (double)wu[k];
            }
            const double sig = 1.0 / (1.0 + std::exp(-ag));
            h[f] = ag * sig * au;
        }
        for (int d = 0; d < D; d++) {
            const float* wd = down.W.data() + (size_t)(exp_id * D + d) * FF;
            double ad = 0.0;
            for (int f = 0; f < FF; f++) ad += h[f] * (double)wd[f];
            out[(size_t)r * D + d] = ad;
        }
    }
}

int main() {
    std::cout << std::fixed;
    xrt::device device(0);
    npu_xclbin_manager mgr(device_npu2, &device, false);
    npu_app_manager* moe_mgr = mgr.register_xclbin("build/xclbins/q4m_moe.xclbin");
    npu_app app = moe_mgr->create_app();

    // Generate NE_REF unique random experts and pack into P.gu / P.dn layout (tiled to NE_BENCH)
    q4k_matrix gate_m(NE_REF * FF, D, 101);
    q4k_matrix up_m(NE_REF * FF, D, 202);
    q4k_matrix down_m(NE_REF * D, FF, 303);

    const size_t GU_E = (size_t)2 * q4m_moe::GU_HALF_WORDS * 4u;
    const size_t DN_E = (size_t)2 * q4m_moe::DN_HALF_WORDS * 4u;
    buffer<uint8_t> gub = app.create_bo_buffer<uint8_t>((size_t)NE_BENCH * GU_E);
    buffer<uint8_t> dnb = app.create_bo_buffer<uint8_t>((size_t)NE_BENCH * DN_E);

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)NE_REF * 256; i++) {
        const int b = (int)(i % 2);
        const int cb = (int)(i / 2 % 8);
        const int g = (int)(i / 16 % 8);
        const int h = (int)(i / 128 % 2);
        const int id = (int)(i / 256);
        q4k_to_npu(gub.data() + i * q4m_moe::UNIT_BYTES, (b ? up_m : gate_m).block(id * 16 + 8 * h + g, cb));
    }
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < (int64_t)NE_REF * 128; i++) {
        const int b = (int)(i % 2);
        const int cb = (int)(i / 2 % 2);
        const int g = (int)(i / 4 % 16);
        const int h = (int)(i / 64 % 2);
        const int id = (int)(i / 128);
        q4k_to_npu(dnb.data() + i * q4m_moe::UNIT_BYTES, down_m.block(id * 64 + 32 * h + 2 * g + b, cb));
    }
    for (int e = NE_REF; e < NE_BENCH; e++) {
        std::memcpy(gub.data() + e * GU_E, gub.data() + (e % NE_REF) * GU_E, GU_E);
        std::memcpy(dnb.data() + e * DN_E, dnb.data() + (e % NE_REF) * DN_E, DN_E);
    }
    gub.sync_to_device();
    dnb.sync_to_device();

    // Random bf16 activation pool (2048 rows x 2048 D)
    std::vector<uint16_t> x_pool((size_t)2048 * D);
    {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x_pool) v = q4m_moe::f32_to_bf16_rne(nd(rng));
    }

    // Allocate X and Y BOs large enough for 256 experts x M16=8 (1024 M16 blocks total = 16384 rows -> ~38 MB X, ~67 MB Y)
    const size_t MAX_M16_TOTAL = 1280;  // 20,480 rows
    buffer<uint32_t> x_bo = app.create_bo_buffer<uint32_t>(MAX_M16_TOTAL * q4m_moe::X_WORDS_PER_M16);
    buffer<uint32_t> y_bo = app.create_bo_buffer<uint32_t>(MAX_M16_TOTAL * 2u * q4m_moe::Y_PAIR_WORDS_PER_M16);

    uint32_t cur_m16 = (uint32_t)q4m_moe::M16_MAX;
    bool all_ok = true;

    // ---- Test 1: Single-expert accuracy across even M16 in {2, 4, 6, 8} (incl. padded rows) ----
    struct acc_case {
        int exp_id;
        uint32_t rows;
        uint32_t m16;
    };
    const std::vector<acc_case> acc_cases = {
        {0, 13, 2}, {1, 32, 2}, {2, 37, 4}, {3, 64, 4}, {4, 91, 6}, {5, 105, 8}, {6, 128, 8}
    };
    std::vector<std::vector<uint16_t>> single_outputs;
    for (size_t ci = 0; ci < acc_cases.size(); ci++) {
        const auto& c = acc_cases[ci];
        std::vector<const uint16_t*> rptrs(c.rows);
        for (uint32_t r = 0; r < c.rows; r++) rptrs[r] = x_pool.data() + (size_t)((ci * 131 + r) % 2048) * D;

        q4m_moe::xbfp_pack_expert(rptrs.data(), c.rows, c.m16, reinterpret_cast<uint8_t*>(x_bo.data()));
        x_bo.sync_to_device();

        const uint32_t y_words_pair = q4m_moe::Y_PAIR_WORDS_PER_M16 * c.m16;
        std::fill(y_bo.data(), y_bo.data() + 2u * y_words_pair + 64u, 0xDEAD0000u);
        y_bo.sync_to_device();

        q4m_moe::moe_job job;
        job.expert_id = (uint32_t)c.exp_id;
        job.m16 = c.m16;
        job.x_word_off = 0;
        job.y0_word_off = 0;
        job.y1_word_off = y_words_pair;
        q4m_moe::gen_moe_seq(app.seq(), {job}, cur_m16);

        const ert_cmd_state st = app(y_bo, x_bo, gub, dnb);
        y_bo.sync_from_device();
        if (st != ERT_CMD_STATE_COMPLETED) {
            std::cout << "[acc] exp=" << c.exp_id << " M16=" << c.m16 << " RUN FAILED (" << st << ")\n";
            return 1;
        }
        bool guard_ok = true;
        for (uint32_t k = 0; k < 64u; k++) {
            if (y_bo.data()[2u * y_words_pair + k] != 0xDEAD0000u) guard_ok = false;
        }

        std::vector<uint16_t> y_unpacked((size_t)c.rows * D);
        q4m_moe::unpack_y_expert(
            reinterpret_cast<const uint16_t*>(y_bo.data()),
            reinterpret_cast<const uint16_t*>(y_bo.data() + y_words_pair),
            c.rows, c.m16, y_unpacked.data());
        single_outputs.push_back(y_unpacked);

        std::vector<double> ref;
        cpu_expert_ref(rptrs.data(), (int)c.rows, gate_m, up_m, down_m, c.exp_id, ref);
        double E = 0.0, R = 0.0;
        for (size_t i = 0; i < ref.size(); i++) {
            const double d = (double)q4m_moe::bf16_to_f32(y_unpacked[i]) - ref[i];
            E += d * d;
            R += ref[i] * ref[i];
        }
        const double rel = std::sqrt(E / R);
        const bool ok = (rel < 0.035) && std::isfinite(rel) && guard_ok;
        all_ok &= ok;
        std::cout << "[acc] exp=" << c.exp_id << " rows=" << std::setw(3) << c.rows
                  << " M16=" << c.m16 << " rel-rms=" << std::setprecision(3) << 100.0 * rel << "%"
                  << " guard=" << (guard_ok ? "OK" : "FAIL")
                  << (ok ? "  OK" : "  FAIL") << "\n";
    }

    // ---- Test 2: Mixed-M16 multi-wave invariance (32 jobs spanning M16=1..8, incl. exact copies of acc_cases) ----
    {
        std::vector<q4m_moe::moe_job> jobs;
        uint32_t x_off = 0, y_off = 0;
        // First 7 jobs are exact copies of acc_cases; next 25 fill out multiple waves across buckets
        for (size_t i = 0; i < 32; i++) {
            const size_t ci = i % acc_cases.size();
            const auto& c = acc_cases[ci];
            std::vector<const uint16_t*> rptrs(c.rows);
            for (uint32_t r = 0; r < c.rows; r++) rptrs[r] = x_pool.data() + (size_t)((ci * 131 + r) % 2048) * D;

            q4m_moe::xbfp_pack_expert(
                rptrs.data(), c.rows, c.m16,
                reinterpret_cast<uint8_t*>(x_bo.data() + x_off));

            const uint32_t y_pair_w = q4m_moe::Y_PAIR_WORDS_PER_M16 * c.m16;
            q4m_moe::moe_job j;
            j.expert_id = (uint32_t)c.exp_id;
            j.m16 = c.m16;
            j.x_word_off = x_off;
            j.y0_word_off = y_off;
            j.y1_word_off = y_off + y_pair_w;
            jobs.push_back(j);
            x_off += q4m_moe::X_WORDS_PER_M16 * c.m16;
            y_off += 2u * y_pair_w;
        }
        x_bo.sync_to_device();
        std::fill(y_bo.data(), y_bo.data() + y_off + 64u, 0xCAFE0000u);
        y_bo.sync_to_device();

        q4m_moe::gen_moe_seq(app.seq(), jobs, cur_m16);
        const ert_cmd_state st = app(y_bo, x_bo, gub, dnb);
        y_bo.sync_from_device();
        if (st != ERT_CMD_STATE_COMPLETED) {
            std::cout << "[mix32] RUN FAILED (" << st << ")\n";
            return 1;
        }
        size_t mismatches = 0;
        for (size_t i = 0; i < jobs.size(); i++) {
            const size_t ci = i % acc_cases.size();
            const auto& c = acc_cases[ci];
            std::vector<uint16_t> y_unpacked((size_t)c.rows * D);
            q4m_moe::unpack_y_expert(
                reinterpret_cast<const uint16_t*>(y_bo.data() + jobs[i].y0_word_off),
                reinterpret_cast<const uint16_t*>(y_bo.data() + jobs[i].y1_word_off),
                c.rows, c.m16, y_unpacked.data());
            if (y_unpacked != single_outputs[ci]) mismatches++;
        }
        bool guard_ok = true;
        for (uint32_t k = 0; k < 64u; k++) {
            if (y_bo.data()[y_off + k] != 0xCAFE0000u) guard_ok = false;
        }
        const bool ok = (mismatches == 0) && guard_ok;
        all_ok &= ok;
        std::cout << "[mix32] 32 mixed-M16 jobs bit-exact vs single: mismatches=" << mismatches
                  << " guard=" << (guard_ok ? "OK" : "FAIL")
                  << (ok ? "  OK" : "  FAIL") << "\n";
    }

    if (!all_ok) {
        std::cout << "FAILED\n";
        return 1;
    }

    // ---- Test 3: 256-expert T=2048 layer benchmark (uniform M16=4 AND skewed M16=1..8) ----
    auto bench_layer = [&](const char* label, const std::vector<uint32_t>& m16s) {
        std::vector<q4m_moe::moe_job> jobs;
        uint32_t x_off = 0, y_off = 0;
        uint32_t total_rows = 0;
        for (size_t e = 0; e < m16s.size(); e++) {
            uint32_t rem = m16s[e];
            while (rem > 0) {
                const uint32_t chunk = std::min<uint32_t>(rem, (uint32_t)q4m_moe::M16_MAX);
                const uint32_t y_pair_w = q4m_moe::Y_PAIR_WORDS_PER_M16 * chunk;
                q4m_moe::moe_job j;
                j.expert_id = (uint32_t)(e % NE_BENCH);
                j.m16 = chunk;
                j.x_word_off = x_off;
                j.y0_word_off = y_off;
                j.y1_word_off = y_off + y_pair_w;
                jobs.push_back(j);
                x_off += q4m_moe::X_WORDS_PER_M16 * chunk;
                y_off += 2u * y_pair_w;
                total_rows += 16u * chunk;
                rem -= chunk;
            }
        }
        q4m_moe::gen_moe_seq(app.seq(), jobs, cur_m16, /*restore_max=*/true);
        // Warmup
        for (int i = 0; i < 3; i++) {
            if (app(y_bo, x_bo, gub, dnb) != ERT_CMD_STATE_COMPLETED) {
                std::cout << "[bench] " << label << " warmup FAILED\n";
                std::exit(1);
            }
        }
        const int ITERS = 20;
        const auto t0 = clk::now();
        for (int i = 0; i < ITERS; i++) {
            if (app(y_bo, x_bo, gub, dnb) != ERT_CMD_STATE_COMPLETED) {
                std::cout << "[bench] " << label << " iter FAILED\n";
                std::exit(1);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count() / ITERS;
        // 16384 rows * 3 * 2048 * 512 * 2 = 103.08 GFLOP per layer
        const double gflop = (double)total_rows * 3.0 * D * FF * 2.0 / 1e9;
        const double tops = gflop / ms;
        std::cout << "[bench] " << std::left << std::setw(26) << label
                  << " jobs=" << std::setw(3) << jobs.size()
                  << " rows=" << std::setw(5) << total_rows
                  << "  " << std::setprecision(3) << ms << " ms/layer"
                  << "  (" << std::setprecision(1) << ms * 40.0 << " ms / 40L, "
                  << std::setprecision(2) << tops << " TOPS)\n";
    };

    bench_layer("uniform 256x M16=4", std::vector<uint32_t>(256, 4u));
    {
        // Skewed routing: ~16,384 rows across 256 experts rounded up to even M16 in {2, 4, 6, 8}
        std::mt19937 rng(777);
        std::gamma_distribution<double> gd(2.0, 32.0);
        std::vector<uint32_t> m16s(256);
        for (int e = 0; e < 256; e++) {
            uint32_t rows = std::max<uint32_t>(1u, (uint32_t)std::lround(gd(rng)));
            m16s[e] = ((rows + 31u) / 32u) * 2u;
        }
        bench_layer("skewed 256e gamma(2,32)", m16s);
    }

    std::cout << "PASSED\n";
    return 0;
}
