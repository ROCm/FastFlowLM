// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "../detail/qwen4_moe_npu/qwen4_moe_gpu_moe.hpp"
#include "../detail/qwen4_moe_npu/qwen4_moe_vnni.hpp"

namespace {

constexpr int D = 2048;
constexpr int FF = 512;
constexpr int NE = 256;
constexpr int TOPK = 8;

bool check_large_dispatch(const std::vector<int>& ids, int T, int wg_cap);
bool check_large_output(const std::vector<float>& cpu, const std::vector<float>& gpu, int T);

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void fill_random_iq(std::vector<uint8_t>& buf, q4m::vnni::MoeWeightFmt fmt, int experts, int rows, int cols, std::mt19937& rng) {
    const size_t blk_bytes = q4m::vnni::moe_fmt_block_bytes(fmt);
    const size_t row_bytes = static_cast<size_t>(cols / 256) * blk_bytes;
    const size_t exp_bytes = static_cast<size_t>(rows) * row_bytes;
    buf.resize(static_cast<size_t>(experts) * exp_bytes);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(0.002f, 0.015f);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(byte_dist(rng));

    // Overwrite FP16 super-block scale headers with finite small positive values so no NaN/Inf occurs.
    const size_t n_blocks = buf.size() / blk_bytes;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * blk_bytes;
        const uint16_t d16 = f32_to_f16(scale_dist(rng));
        if (fmt == q4m::vnni::MoeWeightFmt::IQ1_M) {
            uint16_t sc[4];
            std::memcpy(sc, p + 48, 8);
            sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((d16 & 0x000Fu) << 12));
            sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((d16 & 0x00F0u) << 8));
            sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((d16 & 0x0F00u) << 4));
            sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (d16 & 0xF000u));
            std::memcpy(p + 48, sc, 8);
        } else {
            std::memcpy(p, &d16, 2);
        }
    }
}

bool check_format(q4m::gpu_moe& gpu, q4m::vnni::MoeWeightFmt gfmt, q4m::vnni::MoeWeightFmt ufmt,
                  q4m::vnni::MoeWeightFmt dfmt, int T, std::mt19937& rng) {
    std::vector<uint8_t> wg, wu, wd;
    fill_random_iq(wg, gfmt, NE, FF, D, rng);
    fill_random_iq(wu, ufmt, NE, FF, D, rng);
    fill_random_iq(wd, dfmt, NE, D, FF, rng);

    q4m::vnni::LayerHostMoe exps{};
    exps.gate_fmt = gfmt; exps.up_fmt = ufmt; exps.down_fmt = dfmt;
    exps.gate_raw = wg.data(); exps.up_raw = wu.data(); exps.down_raw = wd.data();
    exps.gate_row_bytes = (D / 256) * q4m::vnni::moe_fmt_block_bytes(gfmt);
    exps.up_row_bytes   = (D / 256) * q4m::vnni::moe_fmt_block_bytes(ufmt);
    exps.dn_row_bytes   = (FF / 256) * q4m::vnni::moe_fmt_block_bytes(dfmt);
    exps.gate_exp_bytes = FF * exps.gate_row_bytes;
    exps.up_exp_bytes   = FF * exps.up_row_bytes;
    exps.dn_exp_bytes   = D  * exps.dn_row_bytes;

    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> ed(0, NE - 1);
    std::vector<float> X(static_cast<size_t>(T) * D);
    for (float& v : X) v = nd(rng);
    std::vector<int> top_ids(static_cast<size_t>(T) * TOPK);
    std::vector<float> top_w(static_cast<size_t>(T) * TOPK);
    for (int t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < TOPK; ++k) {
            // Distinct experts per token.
            int id = (t * 7 + k * 29 + ed(rng)) % NE;
            bool dup = true;
            while (dup) {
                dup = false;
                for (int j = 0; j < k; ++j) if (top_ids[t * TOPK + j] == id) { dup = true; id = (id + 1) % NE; break; }
            }
            top_ids[t * TOPK + k] = id;
            top_w[t * TOPK + k] = 0.1f + 0.01f * ((t * 13 + k * 17) % 31);
            wsum += top_w[t * TOPK + k];
        }
        for (int k = 0; k < TOPK; ++k) top_w[t * TOPK + k] /= wsum;
    }

    if (T >= 512 && !check_large_dispatch(top_ids, T, gpu.policy().max_wg_per_launch)) return false;
    const float unwritten = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> cpu_out(static_cast<size_t>(T) * D, unwritten);
    std::vector<float> gpu_out(cpu_out.size(), unwritten);
    q4m::vnni::eval_host_moe_batch(cpu_out.data(), X.data(), top_ids.data(), top_w.data(), exps, T, D, FF, NE, TOPK);
    if (!gpu.eval(gpu_out.data(), X.data(), top_ids.data(), top_w.data(), exps, T)) {
        std::printf("FAIL %s/%s/%s: %s\n", q4m::vnni::moe_fmt_name(gfmt), q4m::vnni::moe_fmt_name(ufmt),
                    q4m::vnni::moe_fmt_name(dfmt), gpu.error().c_str());
        return false;
    }

    double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        const double a = cpu_out[i], b = gpu_out[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            std::printf("FAIL %s T=%d: non-finite output at %zu (CPU=%g GPU=%g)\n",
                        q4m::vnni::moe_fmt_name(gfmt), T, i, a, b);
            return false;
        }
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(a));
    }
    const double cos = dot / std::sqrt(std::max(1e-30, na * nb));
    const double rel = max_diff / std::max(1e-6, max_ref);
    std::printf("PARITY %-7s/%-7s/%-7s T=%-4d | cos=%.6f max_diff=%.5f rel=%.5f\n",
                q4m::vnni::moe_fmt_name(gfmt), q4m::vnni::moe_fmt_name(ufmt), q4m::vnni::moe_fmt_name(dfmt),
                T, cos, max_diff, rel);
    return cos > 0.9990 && rel < 0.05 && (T < 512 || check_large_output(cpu_out, gpu_out, T));
}

bool check_large_dispatch(const std::vector<int>& ids, int T, int wg_cap) {
    // The GPU launch grid has one entry per (expert, up to 8 routes), including partial entries.
    int counts[NE] = {};
    for (int id : ids) ++counts[id];
    int entries = 0;
    for (int count : counts) entries += (count + 7) / 8;
    const int swiglu_wg = 4 * entries, project_wg = 8 * entries;
    const int swiglu_launches = (swiglu_wg + wg_cap - 1) / wg_cap;
    const int project_launches = (project_wg + wg_cap - 1) / wg_cap;
    std::printf("DISPATCH T=%d | cap=%d wg | SwiGLU=%d wg/%d launches | project=%d wg/%d launches\n",
                T, wg_cap, swiglu_wg, swiglu_launches, project_wg, project_launches);
    // At T=512 higher-CU devices may fit both grids in one launch. The T=2048 fixture
    // must split at least the projection grid even at the largest supported cap.
    if (T == 2048 && project_launches < 2) {
        std::printf("FAIL T=%d: fixture does not exercise a nonzero work-group offset\n", T);
        return false;
    }
    return true;
}

bool check_large_output(const std::vector<float>& cpu, const std::vector<float>& gpu, int T) {
    // CPU IQ uses Q8 scales per 256 activations; GPU uses 32. Compare relative L2 in
    // 32-channel blocks to allow quantization noise without hiding dropped routes
    // or channel blocks in a global cosine. The floor only protects near-zero blocks.
    constexpr int channels = 32;
    constexpr double max_relative_l2 = 0.10;
    constexpr double reference_rms_floor = 1e-6;
    double worst = 0.0;
    size_t worst_base = 0;
    for (size_t base = 0; base < cpu.size(); base += channels) {
        double err2 = 0.0, ref2 = 0.0;
        for (size_t i = base; i < base + channels; ++i) {
            const double a = cpu[i], b = gpu[i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                std::printf("FAIL large T=%d: non-finite output at token=%zu channel=%zu (CPU=%g GPU=%g)\n",
                            T, i / D, i % D, a, b);
                return false;
            }
            err2 += (a - b) * (a - b);
            ref2 += a * a;
        }
        const double rel = std::sqrt(err2 / std::max(ref2, channels * reference_rms_floor * reference_rms_floor));
        if (rel > worst) { worst = rel; worst_base = base; }
    }
    const bool ok = worst <= max_relative_l2;
    std::printf("%s large T=%d | worst %d-channel relative L2=%.5f (limit %.2f) at token=%zu channel=%zu\n",
                ok ? "PARITY" : "FAIL", T, channels, worst, max_relative_l2, worst_base / D, worst_base % D);
    return ok;
}

bool check_lifecycle(q4m::gpu_moe& gpu, std::string_view expected_failure) {
    // Only the first eight experts are routed. Zero blocks give deterministic zero output.
    q4m::vnni::LayerHostMoe exps{};
    exps.gate_fmt = exps.up_fmt = exps.down_fmt = q4m::vnni::MoeWeightFmt::IQ3_S;
    const size_t block = q4m::vnni::moe_fmt_block_bytes(exps.gate_fmt);
    exps.gate_row_bytes = exps.up_row_bytes = (D / 256) * block;
    exps.dn_row_bytes = (FF / 256) * block;
    exps.gate_exp_bytes = exps.up_exp_bytes = FF * exps.gate_row_bytes;
    exps.dn_exp_bytes = D * exps.dn_row_bytes;
    std::vector<uint8_t> raw(TOPK * exps.gate_exp_bytes);
    exps.gate_raw = exps.up_raw = exps.down_raw = raw.data();
    const float x[D] = {};
    const int ids[TOPK] = {0, 1, 2, 3, 4, 5, 6, 7};
    const float w[TOPK] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
    std::array<float, D> out;
    const auto start = [&] { return gpu.start(x, ids, w, exps, 1); };
    const auto output_is = [&](float value) {
        return std::all_of(out.begin(), out.end(), [value](float v) { return v == value; });
    };
    const auto eval = [&] {
        out.fill(1.0f);
        return gpu.eval(out.data(), x, ids, w, exps, 1);
    };
    const auto fail = [&](const char* what) {
        std::printf("FAIL lifecycle: %s (GPU error: %s)\n", what, gpu.error().c_str());
        return false;
    };

    if (gpu.scratch_usage() != q4m::gpu_moe::scratch_bytes{} || !eval() || !output_is(0.0f))
        return fail("initial evaluation");
    const auto allocated = gpu.scratch_usage();
    if (!allocated.pinned || !allocated.device) return fail("missing pinned or device scratch");
    if (!expected_failure.empty()) {
        if (eval() || gpu.error() != expected_failure || !output_is(1.0f) || gpu.scratch_usage() != allocated)
            return fail("expected synthetic failure after scratch allocation");
    }
    gpu.trim();
    if (gpu.scratch_usage() != q4m::gpu_moe::scratch_bytes{}) return fail("trim did not release all scratch");
    gpu.trim();
    if (gpu.scratch_usage() != q4m::gpu_moe::scratch_bytes{}) return fail("trim is not idempotent");
    if (!expected_failure.empty()) {
        if (gpu.worthwhile(std::numeric_limits<int>::max()) || start() || gpu.error() != expected_failure)
            return fail("trim re-enabled a disabled GPU or lost its original error");
    } else {
        if (!eval() || !output_is(0.0f) || gpu.scratch_usage() != allocated)
            return fail("evaluation after scratch reload");
        if (!start()) return fail("start before discarding in-flight work");
        gpu.trim();
        if (gpu.scratch_usage() != q4m::gpu_moe::scratch_bytes{} || gpu.finish(out.data()) || !eval() || !output_is(0.0f))
            return fail("trim must safely discard an outstanding result and allow another evaluation");
        gpu.trim();
        if (gpu.scratch_usage() != q4m::gpu_moe::scratch_bytes{}) return fail("trim after reuse");
    }
    std::printf("PASS lifecycle: released pinned=%zu device=%zu bytes%s%s\n", allocated.pinned, allocated.device,
                expected_failure.empty() ? " and reloaded scratch" : " after ",
                expected_failure.empty() ? "" : expected_failure.data());
    return true;
}

bool gpu_unavailable(std::string_view why) {
    // create() exposes text only. HIP status 100 is hipErrorNoDevice; module load,
    // allocation and other unexpected init failures must remain test failures.
    return why == "no HIP 7 runtime (amdhip64_7.dll)"
        || why.starts_with("GPU IQ-MoE kernel is compiled for gfx11-generic (found arch ")
        || ((why.starts_with("hipInit failed:") || why.starts_with("hipDeviceGetName failed:"))
            && why.ends_with(" (100)"));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view arg = argc == 2 ? argv[1] : "";
    const bool large_parity_only = arg == "--large-parity";
    const bool format_parity_only = arg == "--format-parity";
    const bool start_fail = arg == "--lifecycle-start-fail";
    const bool finish_fail = arg == "--lifecycle-finish-fail";
    const bool lifecycle = arg == "--lifecycle" || start_fail || finish_fail;
    if (argc != 1 && !large_parity_only && !format_parity_only && !lifecycle) {
        std::printf("Usage: qwen4_moe_gpu_moe_test [--large-parity|--format-parity|--lifecycle|--lifecycle-start-fail|--lifecycle-finish-fail]\n"
                    "  --large-parity   check IQ3_S at T=512/2048 and mixed formats at T=2048 (no timing repeats)\n"
                    "  --format-parity  check small inputs in all supported formats (no timing repeats)\n"
                    "  --lifecycle     verify releasing and reloading scratch with no fault injection\n"
                    "  --lifecycle-start-fail   set Q4M_FAKE_GPU_MOE_FAIL_AT=2\n"
                    "  --lifecycle-finish-fail  set Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT=2\n"
                    "  Exit 77 means no supported HIP GPU/runtime.\n");
        return arg == "--help" ? 0 : 1;
    }

    // 1. CU policy checks across 8 / 12 / 16 / 32 / 40 and arbitrary CU counts.
    int prev_min_t = 10000;
    for (int cus : {1, 8, 12, 16, 24, 32, 40, 64}) {
        const auto p = q4m::gpu_moe_policy::for_cus(cus);
        std::printf("POLICY cu=%-2d -> min_tokens=%-3d max_wg=%-5d dual=%d\n",
                    p.physical_cus, p.min_tokens, p.max_wg_per_launch, p.allow_dual_overlap ? 1 : 0);
        if (p.min_tokens > prev_min_t || p.max_wg_per_launch < 1024) {
            std::printf("FAIL policy monotonicity at cu=%d\n", cus);
            return 1;
        }
        prev_min_t = p.min_tokens;
    }

    std::string why;
    auto gpu = q4m::gpu_moe::create(why);
    if (!gpu) {
        const bool skip = gpu_unavailable(why);
        std::printf("%s GPU init: %s\n", skip ? "SKIP" : "FAIL", why.c_str());
        return skip ? 77 : 1;
    }
    std::printf("GPU READY: %s | physical_cus=%d (wgp=%d) arch=%d.%d min_T=%d\n",
                gpu->device().c_str(), gpu->policy().physical_cus, gpu->policy().wgp_count,
                gpu->policy().arch_major, gpu->policy().arch_minor, gpu->policy().min_tokens);

    if (lifecycle) {
        const char* expected = start_fail ? "Q4M_FAKE_GPU_MOE_FAIL_AT"
                             : finish_fail ? "Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT" : "";
        return check_lifecycle(*gpu, expected) ? 0 : 1;
    }

    using F = q4m::vnni::MoeWeightFmt;
    if (!large_parity_only) {
        std::mt19937 rng(42);
        const F all_fmts[] = {F::IQ1_S, F::IQ1_M, F::IQ2_XXS, F::IQ2_XS, F::IQ2_S, F::IQ3_XXS, F::IQ3_S};
        for (F f : all_fmts) {
            if (!check_format(*gpu, f, f, f, 37, rng)) return 2;
        }
        if (!check_format(*gpu, F::IQ2_S, F::IQ3_XXS, F::IQ3_S, 64, rng)) return 3;
        if (!check_format(*gpu, F::IQ1_M, F::IQ2_XS, F::IQ2_XXS, 19, rng)) return 4;
    }
    if (format_parity_only) return 0;

    // Mixed gate/up formats take a different GPU path; exercise its nonzero dispatch offsets too.
    std::mt19937 mixed_rng(44);
    if (!check_format(*gpu, F::IQ2_S, F::IQ3_XXS, F::IQ3_S, 2048, mixed_rng)) return 5;

    // 2. Real 1-layer IQ3_S sweep, sharing the same large fixtures in either mode.
    std::mt19937 weights_rng(43);
    std::vector<uint8_t> wg, wu, wd;
    fill_random_iq(wg, F::IQ3_S, NE, FF, D, weights_rng);
    fill_random_iq(wu, F::IQ3_S, NE, FF, D, weights_rng);
    fill_random_iq(wd, F::IQ3_S, NE, D, FF, weights_rng);
    q4m::vnni::LayerHostMoe exps{};
    exps.gate_fmt = exps.up_fmt = exps.down_fmt = F::IQ3_S;
    exps.gate_raw = wg.data(); exps.up_raw = wu.data(); exps.down_raw = wd.data();
    exps.gate_row_bytes = (D / 256) * 110; exps.up_row_bytes = exps.gate_row_bytes;
    exps.dn_row_bytes = (FF / 256) * 110;
    exps.gate_exp_bytes = FF * exps.gate_row_bytes; exps.up_exp_bytes = exps.gate_exp_bytes;
    exps.dn_exp_bytes = D * exps.dn_row_bytes;

    std::printf("\n--- 1-Layer IQ3_S %s (Radeon vs CPU AVX-512 VNNI) ---\n",
                large_parity_only ? "Large Parity" : "T-Sweep");
    for (int T : {16, 32, 48, 64, 96, 128, 256, 512, 1024, 2048}) {
        const bool check_parity = T == 512 || T == 2048;
        if (large_parity_only && !check_parity) continue;
        std::mt19937 rng(42 + T);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::uniform_int_distribution<int> ed(0, NE - 1);
        std::vector<float> X(static_cast<size_t>(T) * D);
        for (float& v : X) v = nd(rng);
        std::vector<int> ids(static_cast<size_t>(T) * TOPK);
        std::vector<float> w(static_cast<size_t>(T) * TOPK);
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                ids[t * TOPK + k] = ed(rng);
                w[t * TOPK + k] = 0.1f + 0.01f * ((t * 19 + k * 23 + 5) % 37);
                sum += w[t * TOPK + k];
            }
            for (int k = 0; k < TOPK; ++k) w[t * TOPK + k] /= sum;
        }
        if (check_parity && !check_large_dispatch(ids, T, gpu->policy().max_wg_per_launch)) return 5;

        const float unwritten = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> co(static_cast<size_t>(T) * D, unwritten), go(co.size(), unwritten);
        // Compare the first evaluation and reuse it as the sweep warmup.
        q4m::vnni::eval_host_moe_batch(co.data(), X.data(), ids.data(), w.data(), exps, T, D, FF, NE, TOPK);
        if (!gpu->eval(go.data(), X.data(), ids.data(), w.data(), exps, T)) {
            std::printf("FAIL IQ3_S T=%d first GPU eval: %s\n", T, gpu->error().c_str());
            return 5;
        }
        if (check_parity && !check_large_output(co, go, T)) return 5;
        if (large_parity_only) continue;

        const int reps = T >= 1024 ? 3 : 5;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            q4m::vnni::eval_host_moe_batch(co.data(), X.data(), ids.data(), w.data(), exps, T, D, FF, NE, TOPK);
        double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!gpu->eval(go.data(), X.data(), ids.data(), w.data(), exps, T)) {
                std::printf("FAIL IQ3_S T=%d timed GPU eval %d/%d: %s\n", T, r + 1, reps, gpu->error().c_str());
                return 5;
            }
        }
        double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / reps;

        std::printf("T=%-4d | CPU VNNI=%7.2f ms (40L=%5.2fs) | GPU IQ-MoE=%6.2f ms (40L=%5.2fs) | speedup=%5.2fx\n",
                    T, cpu_ms, cpu_ms * 40 / 1000, gpu_ms, gpu_ms * 40 / 1000, cpu_ms / gpu_ms);
    }
    return 0;
}
