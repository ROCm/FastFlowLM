// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_gpu_attention_test.cpp
/// \brief Standalone host-reference check for the Radeon heads of Qwen4 prefill. No NPU, model or HIP link needed.
/// Run without arguments for correctness, or with --fail-start / --fail-finish and Q4M_FAKE_GPU_FAIL_AT=1 / 2.
/// Exit code 77 means no usable Radeon runtime.
#include "qwen4_moe_gpu_attention.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace {
using q4m::gpu_attention;
constexpr int NH = 16, NKV = 2, DH = 256, QD = NH * DH, KVD = NKV * DH;
constexpr float sentinel = -123.0f;

uint16_t bf16(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float fp32(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

struct inputs {
    int pos0, rows, begin;
    std::vector<float> qf;
    std::vector<uint16_t> k, v;
    std::vector<std::vector<int>> sel;

    inputs(int pos0, int rows, int begin, int mode, float q_scale = 1.0f)
        : pos0(pos0), rows(rows), begin(begin), qf((size_t)rows * 2 * QD),
          k((size_t)(pos0 + rows) * KVD), v(k.size()), sel(rows) {
        std::mt19937 rng(17);
        std::normal_distribution<float> random;
        for (int t = 0; t < rows; ++t) {
            float* q = qf.data() + (size_t)t * 2 * QD;
            for (int i = begin * DH; i < QD; ++i) {
                q[i] = random(rng) * q_scale;
                q[QD + i] = random(rng) * 2;
            }
            // Q/G of other heads are not part of the request, and gate extremes exercise clamping.
            std::fill(q, q + begin * DH, std::numeric_limits<float>::quiet_NaN());
            std::fill(q + QD, q + QD + begin * DH, std::numeric_limits<float>::quiet_NaN());
            q[QD + begin * DH + 1] = -120.0f;
            q[QD + begin * DH + 2] = 120.0f;
            if (!mode || (mode == 1 && t % 4 == 0)) continue;
            const int p = pos0 + t;
            if ((mode < 3 && (t % 7 == 0 || p < 2)) || (mode == 4 && t > 0)) {
                sel[t].push_back(p / 2);  // single selected key (often not the query's own key)
                continue;
            }
            const int step = mode >= 3 ? 2 : 11 + t % 5;
            for (int j = t % 3; j < p; j += step) sel[t].push_back(j);
            if (t % 2 == 0 || sel[t].empty()) sel[t].push_back(p);
        }
        for (size_t i = 0; i < k.size(); ++i) {
            const float x = random(rng), y = random(rng);
            const int h = (i / DH) % NKV;
            k[i] = bf16(x + h * 0.125f);
            v[i] = bf16((y + 0.25f * h) * (i / KVD % 29 == 0 ? 6.0f : 1.0f));
        }
    }

    bool start(gpu_attention& gpu) const {
        return gpu.start(qf.data(), k.data(), v.data(), pos0, rows, begin, sel);
    }
};

std::vector<float> reference(const inputs& in) {
    std::vector<float> out((size_t)in.rows * QD, sentinel);
    std::vector<float> score((size_t)in.pos0 + in.rows);
    for (int t = 0; t < in.rows; ++t) {
        const auto& row = in.sel[t];
        const int count = row.empty() ? in.pos0 + t + 1 : (int)row.size();
        auto pos = [&](int i) { return row.empty() ? i : row[i]; };
        for (int h = in.begin; h < NH; ++h) {
            const int kvh = h / (NH / NKV);
            const float* q = in.qf.data() + (size_t)t * 2 * QD + h * DH;
            for (int j = 0; j < count; ++j) {
                const uint16_t* k = in.k.data() + (size_t)pos(j) * KVD + kvh * DH;
                float x = 0.0f;
                for (int d = 0; d < DH; ++d) x += q[d] * fp32(k[d]);
                score[j] = x / 16.0f;
            }
            const float mx = *std::max_element(score.begin(), score.begin() + count);
            float sum = 0.0f;
            for (int j = 0; j < count; ++j) sum += (score[j] = std::exp(score[j] - mx));
            float acc[DH] = {};
            for (int j = 0; j < count; ++j) {
                const uint16_t* v = in.v.data() + (size_t)pos(j) * KVD + kvh * DH;
                const float p = score[j] / sum;
                for (int d = 0; d < DH; ++d) acc[d] += p * fp32(v[d]);
            }
            for (int d = 0; d < DH; ++d)
                out[(size_t)t * QD + h * DH + d] = acc[d] / (1.0f + std::exp(-std::clamp(q[QD + d], -80.0f, 80.0f)));
        }
    }
    return out;
}

bool check(gpu_attention& gpu, int pos0, int rows, int begin, int mode, float scale = 1.0f, bool discard_inputs = false) {
    inputs in(pos0, rows, begin, mode, scale);
    if (pos0 > 1 && rows == 1 && mode == 2) {
        // A single sparse key not at zero: even masked tail lanes must not load this poison.
        std::fill_n(in.k.data(), KVD, uint16_t(0x7fc0));
        std::fill_n(in.v.data(), KVD, uint16_t(0x7fc0));
    }
    std::vector<float> out((size_t)rows * QD, sentinel);
    if (!in.start(gpu)) {
        printf("FAIL start P0=%d T=%d head=%d mode=%d: %s\n", pos0, rows, begin, mode, gpu.error().c_str());
        return false;
    }
    const std::vector<float> ref = reference(in);
    if (discard_inputs) {
        std::fill(in.qf.begin(), in.qf.end(), std::numeric_limits<float>::quiet_NaN());
        std::fill(in.k.begin(), in.k.end(), 0);
        std::fill(in.v.begin(), in.v.end(), 0);
        in.sel.clear();
    }
    if (!gpu.finish(out.data(), discard_inputs ? nullptr : in.qf.data())) {
        printf("FAIL finish P0=%d T=%d head=%d mode=%d: %s\n", pos0, rows, begin, mode, gpu.error().c_str());
        return false;
    }
    bool ok = true;
    double worst = 0.0, peak_diff = 0.0;
    int worst_row = 0, worst_head = 0;
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < NH; ++h) {
            double error_sq = 0.0, signal_sq = 0.0;
            for (int d = 0; d < DH; ++d) {
                const size_t i = (size_t)t * QD + h * DH + d;
                if (h < begin) { ok &= out[i] == sentinel; continue; }
                ok &= std::isfinite(out[i]);
                const double error = (double)out[i] - ref[i];
                error_sq += error * error;
                signal_sq += (double)ref[i] * ref[i];
                peak_diff = std::max(peak_diff, std::abs(error));
            }
            if (h >= begin) {
                const double rel = std::sqrt(error_sq / std::max(1e-20, signal_sq));
                if (rel > worst) { worst = rel; worst_row = t; worst_head = h; }
            }
        }
    ok &= worst < (scale <= 1.0f ? 0.006 : 0.017);
    printf("%s P0=%d T=%d head=%d mode=%d Qx%.1f relative L2 %.6f (row %d head %d), max abs %.6f\n",
           ok ? "ok" : "FAIL", pos0, rows, begin, mode, scale, worst, worst_row, worst_head, peak_diff);
    return ok;
}

bool failure(gpu_attention& gpu, const std::string& mode) {
    inputs in(13, 2, 12, 2);
    std::vector<float> out((size_t)in.rows * QD, sentinel);
    if (mode == "--fail-start") return !in.start(gpu) && gpu.error() == "Q4M_FAKE_GPU_FAIL_AT"
        && !gpu.finish(out.data(), nullptr) && std::all_of(out.begin(), out.end(), [](float x) { return x == sentinel; });
    if (mode == "--fail-finish") return in.start(gpu) && !gpu.finish(out.data(), nullptr)
        && gpu.error() == "Q4M_FAKE_GPU_FAIL_AT" && std::all_of(out.begin(), out.end(), [](float x) { return x == sentinel; });
    return false;
}
}  // namespace

int main(int argc, char** argv) {
    std::string why;
    auto gpu = gpu_attention::create(why);
    if (!gpu) { printf("skipped: %s\n", why.c_str()); return 77; }
    printf("%s\n", gpu->device().c_str());
    if (argc == 2) {
        const bool ok = failure(*gpu, argv[1]);
        printf("%s: %s (error: %s)\n", ok ? "ok" : "FAIL", argv[1], gpu->error().c_str());
        return ok ? 0 : 1;
    }

    inputs invalid(1, 2, 0, 0);
    std::vector<float> out((size_t)invalid.rows * QD, sentinel);
    const auto* q = invalid.qf.data();
    const auto* k = invalid.k.data();
    const auto* v = invalid.v.data();
    bool ok = !gpu->finish(out.data(), nullptr);
    ok &= !gpu->start(q, k, v, 1, 2, 2, invalid.sel);
    ok &= !gpu->start(q, k, v, 1, 2, 16, invalid.sel);
    ok &= !gpu->start(q, k, v, 1, 0, 12, invalid.sel);
    ok &= !gpu->start(q, k, v, -1, 2, 12, invalid.sel);
    ok &= !gpu->start(q, k, v, std::numeric_limits<int>::max(), 2, 0, invalid.sel);
    ok &= !gpu->start(nullptr, k, v, 1, 2, 0, invalid.sel);
    ok &= !gpu->start(q, k, v, 1, 1, 0, invalid.sel);
    for (const auto& bad : std::vector<std::vector<int>>{{-1}, {1, 0}, {1, 1}, {2}}) {
        invalid.sel[0] = bad;
        ok &= !invalid.start(*gpu);
        ok &= !gpu->finish(out.data(), nullptr);
    }
    ok &= std::all_of(out.begin(), out.end(), [](float x) { return x == sentinel; });
    printf("%s invalid input, empty finish, and untouched fallback output\n", ok ? "ok" : "FAIL");

    ok &= check(*gpu, 0, 1, 0, 0);
    ok &= check(*gpu, 31, 31, 4, 0);
    ok &= check(*gpu, 32, 32, 8, 0);
    ok &= check(*gpu, 33, 33, 12, 0, 4.0f);
    for (int head : {0, 4, 8, 12}) ok &= check(*gpu, 63, 53, head, 1);
    ok &= check(*gpu, 1983, 67, 0, 1, 1.0f, true);
    ok &= check(*gpu, 4093, 19, 4, 3);
    ok &= check(*gpu, 4093, 167, 0, 4);  // 334 sparse groups; the long row forces a second dispatch
    ok &= check(*gpu, 8193, 1, 12, 2);
    ok &= check(*gpu, 64, 33, 0, 1, 0.0f);
    // Losing a result (e.g. NPU exception) must not let either run read stale staging.
    {
        const inputs discarded(129, 34, 0, 1);
        ok &= discarded.start(*gpu);
    }
    ok &= check(*gpu, 10, 11, 12, 2);
    {
        const inputs discarded(129, 34, 0, 1);
        ok &= discarded.start(*gpu);
        gpu->trim();
        ok &= !gpu->finish(out.data(), nullptr);
    }
    ok &= check(*gpu, 59, 37, 4, 1);
    printf("%s\n", ok ? "all passed" : "FAILED");
    return ok ? 0 : 1;
}
