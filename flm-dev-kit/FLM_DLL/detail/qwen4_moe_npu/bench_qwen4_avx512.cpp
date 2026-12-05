// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bench_qwen4_avx512.cpp
/// \brief Standalone accuracy verification + microsecond benchmark suite for
///        qwen4_avx512_kernels.hpp on AMD Ryzen AI 5 340 (Zen 5 AVX512-BF16).
///
/// Build:
///   g++ -std=c++20 -O3 -fopenmp -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512bf16 -mfma -I../../include bench_qwen4_avx512.cpp -o /tmp/bench_qwen4_avx512

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "qwen4_moe_ops.hpp"
#include "qwen4_avx512_kernels.hpp"

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double bench_us(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    // Median for noise resilience
    return samples[samples.size() / 2];
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || d > md) md = d;
    }
    return md;
}

std::vector<float> rand_f32(size_t n, float stddev, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    qwen4_avx512::convert_f32_to_bf16(dst.data(), src.data(), static_cast<int>(src.size()));
    return dst;
}

std::vector<float> roundtrip_bf16_f32(const std::vector<uint16_t>& src) {
    std::vector<float> dst(src.size());
    qwen4_avx512::convert_bf16_to_f32(dst.data(), src.data(), static_cast<int>(src.size()));
    return dst;
}

/// Generate a synthetic valid FLM Q4_K packed weight matrix [out_dim, in_dim] (4736 B / 32x256 blk).
qwen4_cpu::QuantLinearWeight make_synthetic_q4k(int out_dim, int in_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::uniform_int_distribution<int> s8_dist(1, 63);
    std::normal_distribution<float> sc_dist(0.0f, 0.002f);

    qwen4_cpu::QuantLinearWeight w;
    w.format = qwen4_cpu::WeightFormat::Q4_K;
    w.rows = out_dim;
    w.cols = in_dim;
    w.cols_padded = ((in_dim + 255) / 256) * 256;
    const int row_blocks = (out_dim + 31) / 32;
    const int col_blocks = w.cols_padded / 256;
    w.raw.resize(static_cast<size_t>(row_blocks) * col_blocks * qwen4_cpu::Q4K_BLK_BYTES);

    for (int rb = 0; rb < row_blocks; ++rb) {
        for (int cb = 0; cb < col_blocks; ++cb) {
            uint8_t* blk = w.raw.data() + (static_cast<size_t>(rb) * col_blocks + cb) * qwen4_cpu::Q4K_BLK_BYTES;
            for (int i = 0; i < 256; ++i) {
                blk[i]       = static_cast<uint8_t>(s8_dist(rng));  // s8
                blk[256 + i] = static_cast<uint8_t>(s8_dist(rng));  // m8
            }
            for (int i = 0; i < 4096; ++i) {
                blk[512 + i] = static_cast<uint8_t>(u8_dist(rng));  // qs nibbles
            }
            uint16_t* S_u16 = reinterpret_cast<uint16_t*>(blk + 4608);
            uint16_t* M_u16 = reinterpret_cast<uint16_t*>(blk + 4672);
            for (int r = 0; r < 32; ++r) {
                S_u16[r] = qwen4_cpu::f32_to_bf16_bits(std::fabs(sc_dist(rng)) + 1e-4f);
                M_u16[r] = qwen4_cpu::f32_to_bf16_bits(-std::fabs(sc_dist(rng)));
            }
        }
    }
    return w;
}

/// Generate a synthetic valid FLM Q8_0 packed weight matrix [out_dim, in_dim] (8704 B / 32x256 blk).
qwen4_cpu::QuantLinearWeight make_synthetic_q80(int out_dim, int in_dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::normal_distribution<float> sc_dist(0.0f, 0.001f);

    qwen4_cpu::QuantLinearWeight w;
    w.format = qwen4_cpu::WeightFormat::Q8_0;
    w.rows = out_dim;
    w.cols = in_dim;
    w.cols_padded = ((in_dim + 255) / 256) * 256;
    const int row_blocks = (out_dim + 31) / 32;
    const int col_blocks = w.cols_padded / 256;
    w.raw.resize(static_cast<size_t>(row_blocks) * col_blocks * qwen4_cpu::Q80_BLK_BYTES);

    // Parallel fill for large matrices like LM head (540 MB)
    #pragma omp parallel for schedule(static) if (row_blocks >= 64)
    for (int rb = 0; rb < row_blocks; ++rb) {
        std::mt19937 lrng(seed + static_cast<uint32_t>(rb) * 2654435761u);
        std::uniform_int_distribution<int> li8(-127, 127);
        std::normal_distribution<float> lsc(0.0f, 0.001f);
        for (int cb = 0; cb < col_blocks; ++cb) {
            uint8_t* blk = w.raw.data() + (static_cast<size_t>(rb) * col_blocks + cb) * qwen4_cpu::Q80_BLK_BYTES;
            uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
            for (int i = 0; i < 256; ++i) {
                sc[i] = qwen4_cpu::f32_to_bf16_bits(lsc(lrng));
            }
            int8_t* qs = reinterpret_cast<int8_t*>(blk + 512);
            for (int i = 0; i < 8192; ++i) {
                qs[i] = static_cast<int8_t>(li8(lrng));
            }
        }
    }
    return w;
}

bool check_accuracy(const char* name, float diff, float tol) {
    bool ok = (diff < tol) && !std::isnan(diff);
    std::printf("  [%-44s] max_abs_diff = %.6e  (tol %.1e)  %s\n",
                name, diff, tol, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    std::printf("=== Qwen4 AVX512-BF16 Kernel Verification & Benchmark ===\n");
#ifdef _OPENMP
    std::printf("OpenMP threads: %d\n", omp_get_max_threads());
#else
    std::printf("OpenMP: disabled\n");
#endif
    std::printf("ISA macros: AVX512F=%d AVX512BW=%d AVX512VL=%d AVX512DQ=%d AVX512BF16=%d\n\n",
#ifdef __AVX512F__
        1,
#else
        0,
#endif
#ifdef __AVX512BW__
        1,
#else
        0,
#endif
#ifdef __AVX512VL__
        1,
#else
        0,
#endif
#ifdef __AVX512DQ__
        1,
#else
        0,
#endif
#ifdef __AVX512BF16__
        1
#else
        0
#endif
    );

    bool all_ok = true;
    constexpr float TOL = 2e-3f;

    std::printf("--- 1. Numerical Accuracy Verification (vs qwen4_cpu FP32 scalar reference) ---\n");

    // 1a. bf16_gemv_dpbf16 (aligned 8192->256 + tail 301->37)
    {
        auto test_gemv = [&](const char* label, int in_dim, int out_dim, uint32_t seed) {
            auto x_f32 = rand_f32(in_dim, 1.0f, seed);
            auto w_f32 = rand_f32(static_cast<size_t>(out_dim) * in_dim, 1.0f / std::sqrt(static_cast<float>(in_dim)), seed + 1);
            auto x_bf16 = to_bf16_vec(x_f32);
            auto w_bf16 = to_bf16_vec(w_f32);
            auto x_ref = roundtrip_bf16_f32(x_bf16);
            auto w_ref = roundtrip_bf16_f32(w_bf16);

            std::vector<float> y_ref(out_dim, 0.0f), y_opt(out_dim, 0.0f);
            qwen4_cpu::linear_f32(y_ref.data(), x_ref.data(), w_ref.data(), 1, in_dim, out_dim);
            qwen4_avx512::bf16_gemv_dpbf16(y_opt.data(), x_bf16.data(), w_bf16.data(), in_dim, out_dim);
            all_ok &= check_accuracy(label, max_abs_diff(y_ref, y_opt), TOL);
        };
        test_gemv("bf16_gemv_dpbf16 (8192->256)", 8192, 256, 101);
        test_gemv("bf16_gemv_dpbf16 (256->8192)", 256, 8192, 102);
        test_gemv("bf16_gemv_dpbf16 (8192->4)", 8192, 4, 103);
        test_gemv("bf16_gemv_dpbf16 (tail 301->37)", 301, 37, 104);
    }

    // 1b. bf16_gemm_dpbf16 (seq_len = 7, tail dims 523->67)
    {
        const int S = 7, K = 523, N = 67;
        auto x_bf16 = to_bf16_vec(rand_f32(S * K, 1.0f, 201));
        auto w_bf16 = to_bf16_vec(rand_f32(N * K, 1.0f / std::sqrt(static_cast<float>(K)), 202));
        auto x_ref = roundtrip_bf16_f32(x_bf16);
        auto w_ref = roundtrip_bf16_f32(w_bf16);

        std::vector<float> y_ref(S * N, 0.0f), y_opt(S * N, 0.0f);
        qwen4_cpu::linear_f32(y_ref.data(), x_ref.data(), w_ref.data(), S, K, N);
        qwen4_avx512::bf16_gemm_dpbf16(y_opt.data(), x_bf16.data(), w_bf16.data(), S, K, N);
        all_ok &= check_accuracy("bf16_gemm_dpbf16 (7x523->67)", max_abs_diff(y_ref, y_opt), TOL);
    }

    // 1c. rms_norm_1plus_avx512
    {
        auto test_rmsnorm = [&](const char* label, int S, int H, int G, bool shared, uint32_t seed) {
            auto x = rand_f32(S * H, 1.0f, seed);
            auto w = rand_f32(shared ? G : H, 0.2f, seed + 1);
            std::vector<float> y_ref(S * H), y_opt(S * H);
            qwen4_cpu::qwen4_rms_norm_1plus(y_ref.data(), x.data(), w.data(), S, H, G, 1e-6f, shared);
            qwen4_avx512::rms_norm_1plus_avx512(y_opt.data(), x.data(), w.data(), S, H, G, 1e-6f, shared);
            all_ok &= check_accuracy(label, max_abs_diff(y_ref, y_opt), TOL);
        };
        test_rmsnorm("rms_norm_1plus_avx512 (4x2048)", 1, 8192, 2048, false, 301);
        test_rmsnorm("rms_norm_1plus_avx512 (shared tail)", 5, 3 * 77, 77, true, 302);
    }

    // 1d. rms_norm_gated_sigmoid_avx512 (sigmoid & silu)
    {
        auto test_gated = [&](const char* label, int rows, int dim, bool use_sig, uint32_t seed) {
            auto x = rand_f32(rows * dim, 1.0f, seed);
            auto g = rand_f32(rows * dim, 2.0f, seed + 1);
            auto w = rand_f32(dim, 0.5f, seed + 2);
            std::vector<float> y_ref(rows * dim), y_opt(rows * dim);
            qwen4_cpu::qwen4_rms_norm_gated(y_ref.data(), x.data(), g.data(), w.data(), rows, dim, 1e-6f, use_sig);
            qwen4_avx512::rms_norm_gated_sigmoid_avx512(y_opt.data(), x.data(), g.data(), w.data(), rows, dim, 1e-6f, use_sig);
            all_ok &= check_accuracy(label, max_abs_diff(y_ref, y_opt), TOL);
        };
        test_gated("rms_norm_gated_sigmoid (32x128 sig)", 32, 128, true, 401);
        test_gated("rms_norm_gated_sigmoid (19x77 silu)", 19, 77, false, 402);
    }

    // 1e. qwen4_gated_residual_mix_avx512 (seq_len=1 & seq_len=5 vs pure FP32 qwen4_cpu::gated_residual_mix)
    {
        auto test_hc_mix = [&](const char* label, int S, int D, int C, int R, bool with_inject, uint32_t seed) {
            const int H = C * D;
            auto hyp = rand_f32(S * H, 1.0f, seed);
            auto nw  = rand_f32(H, 0.1f, seed + 1);
            auto dw_bf16 = to_bf16_vec(rand_f32(R * H, 1.0f / std::sqrt(static_cast<float>(H)), seed + 2));
            auto uw_bf16 = to_bf16_vec(rand_f32(H * R, 1.0f / std::sqrt(static_cast<float>(R)), seed + 3));
            auto iw_bf16 = to_bf16_vec(rand_f32(C * H, 1.0f / std::sqrt(static_cast<float>(H)), seed + 4));
            auto dw_f32 = roundtrip_bf16_f32(dw_bf16);
            auto uw_f32 = roundtrip_bf16_f32(uw_bf16);
            auto iw_f32 = roundtrip_bf16_f32(iw_bf16);

            std::vector<float> m_ref(S * D), m_opt(S * D);
            std::vector<float> i_ref(S * C, 0.0f), i_opt(S * C, 0.0f);
            qwen4_avx512::GatedResidualScratch scratch;

            qwen4_cpu::gated_residual_mix(
                m_ref.data(), with_inject ? i_ref.data() : nullptr,
                hyp.data(), nw.data(), dw_f32.data(), uw_f32.data(),
                with_inject ? iw_f32.data() : nullptr,
                S, D, C, R, 1e-6f);

            qwen4_avx512::qwen4_gated_residual_mix_avx512(
                m_opt.data(), with_inject ? i_opt.data() : nullptr,
                hyp.data(), nw.data(), dw_bf16.data(), uw_bf16.data(),
                with_inject ? iw_bf16.data() : nullptr,
                S, D, C, R, scratch, 1e-6f);

            float diff = std::max(max_abs_diff(m_ref, m_opt), max_abs_diff(i_ref, i_opt));
            all_ok &= check_accuracy(label, diff, TOL);
        };
        test_hc_mix("gated_residual_mix (S=1 8192->256->8192)", 1, 2048, 4, 256, true, 501);
        test_hc_mix("gated_residual_mix (S=1 final no-inject)", 1, 2048, 4, 256, false, 502);
        test_hc_mix("gated_residual_mix (S=5 prefill)", 5, 256, 4, 64, true, 503);
        test_hc_mix("gated_residual_mix (S=1 tail D=77)", 1, 77, 4, 37, true, 504);
    }

    // 1f. qwen4_gated_residual_inject_avx512
    {
        auto test_inject = [&](const char* label, int S, int D, int C, uint32_t seed) {
            auto h_ref = rand_f32(S * C * D, 1.0f, seed);
            auto h_opt = h_ref;
            auto b = rand_f32(S * D, 1.0f, seed + 1);
            auto w = rand_f32(S * C, 1.0f, seed + 2);
            qwen4_cpu::gated_residual_inject(h_ref.data(), b.data(), w.data(), S, D, C);
            qwen4_avx512::qwen4_gated_residual_inject_avx512(h_opt.data(), b.data(), w.data(), S, D, C);
            all_ok &= check_accuracy(label, max_abs_diff(h_ref, h_opt), TOL);
        };
        test_inject("gated_residual_inject (S=1 4x2048)", 1, 2048, 4, 601);
        test_inject("gated_residual_inject (S=5 3x77 tail)", 5, 77, 3, 602);
    }

    // 1g. q4k_gemv_avx512 & q4k_gemm_avx512 vs qwen4_cpu::linear_quant_f32
    {
        auto test_q4k = [&](const char* label, int S, int K, int N, uint32_t seed) {
            auto w = make_synthetic_q4k(N, K, seed);
            auto x = rand_f32(S * K, 1.0f, seed + 1);
            std::vector<float> y_ref(S * N, 0.0f), y_opt(S * N, 0.0f);
            qwen4_cpu::linear_quant_f32(y_ref.data(), x.data(), w.view(), S);
            if (S == 1) {
                qwen4_avx512::q4k_gemv_avx512(y_opt.data(), x.data(), w.raw.data(), K, N, w.cols_padded);
            } else {
                qwen4_avx512::q4k_gemm_avx512(y_opt.data(), x.data(), w.raw.data(), S, K, N, w.cols_padded);
            }
            all_ok &= check_accuracy(label, max_abs_diff(y_ref, y_opt), TOL);
        };
        test_q4k("q4k_gemv_avx512 (2048->512)", 1, 2048, 512, 701);
        test_q4k("q4k_gemv_avx512 (tail 300->45)", 1, 300, 45, 702);
        test_q4k("q4k_gemm_avx512 (S=5 512->2048)", 5, 512, 2048, 703);
    }

    // 1h. q80_gemv_avx512 & q80_gemm_avx512 vs qwen4_cpu::linear_quant_f32
    {
        auto test_q80 = [&](const char* label, int S, int K, int N, uint32_t seed) {
            auto w = make_synthetic_q80(N, K, seed);
            auto x = rand_f32(S * K, 1.0f, seed + 1);
            std::vector<float> y_ref(S * N, 0.0f), y_opt(S * N, 0.0f);
            qwen4_cpu::linear_quant_f32(y_ref.data(), x.data(), w.view(), S);
            if (S == 1) {
                qwen4_avx512::q80_gemv_avx512(y_opt.data(), x.data(), w.raw.data(), K, N, w.cols_padded);
            } else {
                qwen4_avx512::q80_gemm_avx512(y_opt.data(), x.data(), w.raw.data(), S, K, N, w.cols_padded);
            }
            all_ok &= check_accuracy(label, max_abs_diff(y_ref, y_opt), TOL);
        };
        test_q80("q80_gemv_avx512 (2048->512)", 1, 2048, 512, 801);
        test_q80("q80_gemv_avx512 (tail 300->45)", 1, 300, 45, 802);
        test_q80("q80_gemm_avx512 (S=5 300->45)", 5, 300, 45, 803);
    }

    if (!all_ok) {
        std::fprintf(stderr, "\nERROR: One or more accuracy tests FAILED!\n");
        return 1;
    }
    std::printf("All numerical accuracy checks PASSED (max_abs_diff < %.1e)!\n\n", TOL);

    // -----------------------------------------------------------------------
    // 2. Microsecond Benchmarks (Qwen4-35B-A3B exact dimensions)
    // -----------------------------------------------------------------------
    std::printf("--- 2. Qwen4-35B-A3B Microsecond Benchmarks (median us/call) ---\n");
    std::printf("%-44s %10s %10s %9s %9s\n",
                "Kernel / Workload", "AVX512 us", "Ref us", "Speedup", "Eff GB/s");
    std::printf("----------------------------------------------------------------------------------------\n");

    auto print_row = [](const char* name, double opt_us, double ref_us, double bytes) {
        double gb_s = (bytes / 1e9) / (opt_us / 1e6);
        if (ref_us > 0.0) {
            std::printf("%-44s %10.1f %10.1f %8.1fx %9.1f\n",
                        name, opt_us, ref_us, ref_us / opt_us, gb_s);
        } else {
            std::printf("%-44s %10.1f %10s %9s %9.1f\n",
                        name, opt_us, "-", "-", gb_s);
        }
    };

    // Helper for BF16 GEMV benchmark (opt vs qwen4_cpu BF16 linear_quant_f32)
    auto bench_bf16_gemv = [&](const char* name, int in_dim, int out_dim, int iters, bool run_ref) -> double {
        auto x_f32 = rand_f32(in_dim, 1.0f, 1001);
        auto x_bf16 = to_bf16_vec(x_f32);
        auto w_bf16 = to_bf16_vec(rand_f32(static_cast<size_t>(out_dim) * in_dim, 0.02f, 1002));
        std::vector<float> y(out_dim, 0.0f);

        qwen4_cpu::QuantLinearWeight qw = qwen4_cpu::QuantLinearWeight::from_bf16(w_bf16.data(), out_dim, in_dim);
        auto qv = qw.view();

        double opt_us = bench_us([&]() {
            qwen4_avx512::bf16_gemv_dpbf16(y.data(), x_bf16.data(), w_bf16.data(), in_dim, out_dim);
        }, 20, iters);

        double ref_us = 0.0;
        if (run_ref) {
            ref_us = bench_us([&]() {
                qwen4_cpu::linear_quant_f32(y.data(), x_f32.data(), qv, 1);
            }, 3, std::min(iters, 20));
        }
        double bytes = static_cast<double>(out_dim) * in_dim * 2.0;
        print_row(name, opt_us, ref_us, bytes);
        return opt_us;
    };

    double us_hc_down   = bench_bf16_gemv("bf16_gemv HC down (8192->256)",       8192,  256, 80, true);
    double us_hc_up     = bench_bf16_gemv("bf16_gemv HC up (256->8192)",         256,  8192, 80, true);
    double us_hc_inj    = bench_bf16_gemv("bf16_gemv HC inject (8192->4)",       8192,    4, 200, true);
    double us_ple_key   = bench_bf16_gemv("bf16_gemv PLE key_proj (2048->8192)", 2048, 8192, 40, true);
    double us_ple_val   = bench_bf16_gemv("bf16_gemv PLE val_proj (2048->2048)", 2048, 2048, 60, true);
    double us_idx_q     = bench_bf16_gemv("bf16_gemv QSA idx_q (2048->512)",     2048,  512, 100, true);
    double us_idx_k     = bench_bf16_gemv("bf16_gemv QSA idx_k (2048->128)",     2048,  128, 100, true);
    double us_router    = bench_bf16_gemv("bf16_gemv MoE router (2048->256)",    2048,  256, 100, true);
    (void)us_hc_down; (void)us_hc_up; (void)us_hc_inj;

    // Prefill GEMM S=32
    {
        const int S = 32, K = 8192, N = 256;
        auto x_bf16 = to_bf16_vec(rand_f32(S * K, 1.0f, 1101));
        auto w_bf16 = to_bf16_vec(rand_f32(N * K, 0.02f, 1102));
        std::vector<float> y(S * N, 0.0f);
        double opt_us = bench_us([&]() {
            qwen4_avx512::bf16_gemm_dpbf16(y.data(), x_bf16.data(), w_bf16.data(), S, K, N);
        }, 5, 30);
        // Report effective weight bytes read + compute
        print_row("bf16_gemm HC down (S=32, 8192->256)", opt_us, 0.0,
                  static_cast<double>(N) * K * 2.0 + static_cast<double>(S) * K * 2.0);
    }

    // Fused Gated Residual Mix (HC 8192->256->8192 + inject 4)
    double us_hc_mix = 0.0;
    {
        const int D = 2048, C = 4, R = 256, H = C * D;
        auto hyp = rand_f32(H, 1.0f, 1201);
        auto nw  = rand_f32(H, 0.1f, 1202);
        auto dw_f32 = rand_f32(R * H, 0.01f, 1203);
        auto uw_f32 = rand_f32(H * R, 0.06f, 1204);
        auto iw_f32 = rand_f32(C * H, 0.01f, 1205);
        auto dw_bf16 = to_bf16_vec(dw_f32);
        auto uw_bf16 = to_bf16_vec(uw_f32);
        auto iw_bf16 = to_bf16_vec(iw_f32);

        std::vector<float> mixed(D), inj(C);
        qwen4_avx512::GatedResidualScratch scratch;
        scratch.ensure(1, H, R);

        us_hc_mix = bench_us([&]() {
            qwen4_avx512::qwen4_gated_residual_mix_avx512(
                mixed.data(), inj.data(), hyp.data(), nw.data(),
                dw_bf16.data(), uw_bf16.data(), iw_bf16.data(),
                1, D, C, R, scratch, 1e-6f);
        }, 10, 60);

        double ref_us = bench_us([&]() {
            qwen4_cpu::gated_residual_mix(
                mixed.data(), inj.data(), hyp.data(), nw.data(),
                dw_f32.data(), uw_f32.data(), iw_f32.data(),
                1, D, C, R, 1e-6f);
        }, 2, 10);

        double bytes = static_cast<double>(R * H + H * R + C * H) * 2.0 + H * 8.0;
        print_row("FUSED gated_residual_mix (8192->256->8192)", us_hc_mix, ref_us, bytes);
    }

    // Gated Residual Inject (4 x 2048)
    double us_hc_inject_op = 0.0;
    {
        auto hyp = rand_f32(8192, 1.0f, 1301);
        auto blk = rand_f32(2048, 1.0f, 1302);
        float w[4] = {1.1f, 0.9f, 1.05f, 0.95f};
        us_hc_inject_op = bench_us([&]() {
            qwen4_avx512::qwen4_gated_residual_inject_avx512(hyp.data(), blk.data(), w, 1, 2048, 4);
        }, 50, 500);
        double ref_us = bench_us([&]() {
            qwen4_cpu::gated_residual_inject(hyp.data(), blk.data(), w, 1, 2048, 4);
        }, 50, 500);
        print_row("gated_residual_inject (4x2048)", us_hc_inject_op, ref_us, (8192 * 2 + 2048) * 4.0);
    }

    // RMSNorms
    double us_rmsnorm = 0.0, us_rmsnorm_gated = 0.0;
    {
        auto x = rand_f32(8192, 1.0f, 1401);
        auto w = rand_f32(8192, 0.1f, 1402);
        std::vector<float> o(8192);
        us_rmsnorm = bench_us([&]() {
            qwen4_avx512::rms_norm_1plus_avx512(o.data(), x.data(), w.data(), 1, 8192, 2048, 1e-6f, false);
        }, 50, 500);
        double ref_us = bench_us([&]() {
            qwen4_cpu::qwen4_rms_norm_1plus(o.data(), x.data(), w.data(), 1, 8192, 2048, 1e-6f, false);
        }, 50, 500);
        print_row("rms_norm_1plus (4x2048)", us_rmsnorm, ref_us, 8192 * 3 * 4.0);
    }
    {
        auto x = rand_f32(32 * 128, 1.0f, 1403);
        auto g = rand_f32(32 * 128, 1.0f, 1404);
        auto w = rand_f32(128, 0.5f, 1405);
        std::vector<float> o(32 * 128);
        us_rmsnorm_gated = bench_us([&]() {
            qwen4_avx512::rms_norm_gated_sigmoid_avx512(o.data(), x.data(), g.data(), w.data(), 32, 128, 1e-6f, true);
        }, 50, 500);
        double ref_us = bench_us([&]() {
            qwen4_cpu::qwen4_rms_norm_gated(o.data(), x.data(), g.data(), w.data(), 32, 128, 1e-6f, true);
        }, 50, 500);
        print_row("rms_norm_gated_sigmoid (32x128)", us_rmsnorm_gated, ref_us, 32 * 128 * 3 * 4.0);
    }

    // Q4_K MoE expert projections (8 routed experts x [gate 2048->512, up 2048->512, down 512->2048])
    // Allocate distinct weight buffers for all 8 experts so we measure cold-L2/DRAM behavior honestly!
    double us_moe_8exp = 0.0;
    {
        constexpr int N_EXP = 8;
        std::vector<qwen4_cpu::QuantLinearWeight> g_w, u_w, d_w;
        g_w.reserve(N_EXP); u_w.reserve(N_EXP); d_w.reserve(N_EXP);
        for (int e = 0; e < N_EXP; ++e) {
            g_w.push_back(make_synthetic_q4k(512, 2048, 2000 + e * 3));
            u_w.push_back(make_synthetic_q4k(512, 2048, 2001 + e * 3));
            d_w.push_back(make_synthetic_q4k(2048, 512, 2002 + e * 3));
        }
        auto x_d = rand_f32(2048, 1.0f, 2100);
        std::vector<float> mid_g(512), mid_u(512), out_d(2048);

        // Single projection 2048->512
        double opt_1 = bench_us([&]() {
            qwen4_avx512::q4k_gemv_avx512(mid_g.data(), x_d.data(), g_w[0].raw.data(), 2048, 512, g_w[0].cols_padded);
        }, 10, 100);
        auto gv0 = g_w[0].view();
        double ref_1 = bench_us([&]() {
            qwen4_cpu::linear_quant_f32(mid_g.data(), x_d.data(), gv0, 1);
        }, 3, 20);
        print_row("q4k_gemv MoE 1-proj (2048->512)", opt_1, ref_1, static_cast<double>(g_w[0].raw.size()));

        // Full 8 routed experts (gate + up + down)
        us_moe_8exp = bench_us([&]() {
            for (int e = 0; e < N_EXP; ++e) {
                qwen4_avx512::q4k_gemv_avx512(mid_g.data(), x_d.data(), g_w[e].raw.data(), 2048, 512, g_w[e].cols_padded);
                qwen4_avx512::q4k_gemv_avx512(mid_u.data(), x_d.data(), u_w[e].raw.data(), 2048, 512, u_w[e].cols_padded);
                qwen4_avx512::q4k_gemv_avx512(out_d.data(), mid_g.data(), d_w[e].raw.data(), 512, 2048, d_w[e].cols_padded);
            }
        }, 5, 30);

        double ref_8exp = bench_us([&]() {
            for (int e = 0; e < N_EXP; ++e) {
                qwen4_cpu::linear_quant_f32(mid_g.data(), x_d.data(), g_w[e].view(), 1);
                qwen4_cpu::linear_quant_f32(mid_u.data(), x_d.data(), u_w[e].view(), 1);
                qwen4_cpu::linear_quant_f32(out_d.data(), mid_g.data(), d_w[e].view(), 1);
            }
        }, 1, 5);

        double bytes_8 = static_cast<double>(N_EXP) * (g_w[0].raw.size() + u_w[0].raw.size() + d_w[0].raw.size());
        print_row("q4k_gemv MoE 8 experts (3x 2048x512)", us_moe_8exp, ref_8exp, bytes_8);
    }

    // Q4_K DeltaNet QKV projection (2048 -> 8192)
    double us_dn_qkv = 0.0;
    {
        auto w = make_synthetic_q4k(8192, 2048, 2500);
        auto x = rand_f32(2048, 1.0f, 2501);
        std::vector<float> y(8192);
        us_dn_qkv = bench_us([&]() {
            qwen4_avx512::q4k_gemv_avx512(y.data(), x.data(), w.raw.data(), 2048, 8192, w.cols_padded);
        }, 5, 30);
        auto wv = w.view();
        double ref_us = bench_us([&]() {
            qwen4_cpu::linear_quant_f32(y.data(), x.data(), wv, 1);
        }, 1, 5);
        print_row("q4k_gemv DeltaNet QKV (2048->8192)", us_dn_qkv, ref_us, static_cast<double>(w.raw.size()));
    }

    // Q8_0 LM head (2048 -> 248320, ~540.3 MB)
    double us_lm_head = 0.0;
    {
        auto w = make_synthetic_q80(248320, 2048, 3000);
        auto x = rand_f32(2048, 1.0f, 3001);
        std::vector<float> y(248320);

        us_lm_head = bench_us([&]() {
            qwen4_avx512::q80_gemv_avx512(y.data(), x.data(), w.raw.data(), 2048, 248320, w.cols_padded);
        }, 2, 10);

        auto wv = w.view();
        double ref_us = bench_us([&]() {
            qwen4_cpu::linear_quant_f32(y.data(), x.data(), wv, 1);
        }, 1, 2);

        print_row("q80_gemv LM head (2048->248320)", us_lm_head, ref_us, static_cast<double>(w.raw.size()));
    }

    // -----------------------------------------------------------------------
    // 3. Implied Qwen4-35B-A3B Decode Latency & tok/s Budget
    // -----------------------------------------------------------------------
    // Architecture counts (qwen4_moe_model_def.hpp):
    //   - 40 layers = 30 GatedDeltaNet + 10 QSA Full Attention
    //   - 81 Hyper-Connection mixers (2 per layer + 1 final) + 80 HC injects
    //   - 40 MoE layers (router 2048->256, 8 routed + 1 shared expert of 2048x512)
    //   - 10 QSA indexers (q_proj 2048->512, k_proj 2048->128)
    //   - 1 PLE layer (key_proj 2048->8192, value_proj 2048->2048)
    //   - 1 LM head (Q8_0 2048->248320)
    const double ms_hc_total      = (81.0 * us_hc_mix + 80.0 * us_hc_inject_op) / 1000.0;
    const double ms_router_total  = (40.0 * us_router) / 1000.0;
    const double ms_qsa_idx_total = (10.0 * (us_idx_q + us_idx_k)) / 1000.0;
    const double ms_ple_total     = (1.0 * (us_ple_key + us_ple_val)) / 1000.0;
    const double ms_norms_total   = (30.0 * us_rmsnorm_gated + 10.0 * us_rmsnorm) / 1000.0;

    const double ms_host_non_npu  = ms_hc_total + ms_router_total + ms_qsa_idx_total + ms_ple_total + ms_norms_total;

    // Tier-1 CPU-only estimate for quantized linear projections:
    //   - MoE: 40 layers x (8 routed + 1 shared = 9/8 of 8-expert time)
    //   - DeltaNet Q4_K (30 layers): QKV(8192) + Z(4096) + Out(4096->2048) ~= 2.5x QKV(2048->8192)
    //   - QSA Attn Q4_K (10 layers): Q+gate(8192) + K(512) + V(512) + O(4096->2048) ~= 1.625x QKV(2048->8192)
    //   - LM head Q8_0 (1x): 2048->248320
    const double ms_moe_cpu       = 40.0 * (us_moe_8exp * 9.0 / 8.0) / 1000.0;
    const double ms_attn_dn_cpu   = (30.0 * 2.5 + 10.0 * 1.625) * us_dn_qkv / 1000.0;
    const double ms_lm_head_cpu   = us_lm_head / 1000.0;
    const double ms_full_cpu      = ms_host_non_npu + ms_moe_cpu + ms_attn_dn_cpu + ms_lm_head_cpu;

    std::printf("\n--- 3. Implied Qwen4-35B-A3B Decode Budget (1 token) ---\n");
    std::printf("  [Host BF16/F32 Ops (always CPU or hybrid)]\n");
    std::printf("    81x HC mix + 80x HC inject  : %7.2f ms\n", ms_hc_total);
    std::printf("    40x MoE router (2048->256)  : %7.2f ms\n", ms_router_total);
    std::printf("    10x QSA idx q/k_proj        : %7.2f ms\n", ms_qsa_idx_total);
    std::printf("     1x PLE key/value_proj      : %7.2f ms\n", ms_ple_total);
    std::printf("    RMSNorms (DeltaNet + QSA)   : %7.2f ms\n", ms_norms_total);
    std::printf("    ----------------------------------------\n");
    std::printf("    Host-ops subtotal           : %7.2f ms  (host-only ceiling: %.1f tok/s)\n",
                ms_host_non_npu, 1000.0 / ms_host_non_npu);
    std::printf("\n  [Tier-1 CPU Quantized Fallback Ops]\n");
    std::printf("    40x MoE 9 experts (Q4_K)    : %7.2f ms\n", ms_moe_cpu);
    std::printf("    30x DeltaNet + 10x Attn Q4K : %7.2f ms\n", ms_attn_dn_cpu);
    std::printf("     1x LM head (Q8_0 248320)   : %7.2f ms\n", ms_lm_head_cpu);
    std::printf("    ----------------------------------------\n");
    std::printf("    Full CPU decode total       : %7.2f ms  (implied Tier-1 CPU: %.2f tok/s)\n",
                ms_full_cpu, 1000.0 / ms_full_cpu);

    return 0;
}
