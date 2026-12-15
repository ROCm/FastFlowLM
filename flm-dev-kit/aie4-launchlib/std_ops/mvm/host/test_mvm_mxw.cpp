//===- test_mvm_mxw.cpp - mvm design mxw against the CPU and rms_add -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random W (uniform / sqrt(K), a hash per value) quantized to MX33 rows with mxint8_ref::quantize, packed by
// mvm_mxw::pack_rows / pack_glu_rows (checked byte for byte against the offset formula of the layout); random x.
// Row 0 of each panel has an all-zero block, row 1 a block with one value 40x the rest. Every case is one call.
//   plain: y = act(W x_mx), x_mx = MX33 of the bf16 x (one call for all segments of a case)
//   norm:  h' = h + r, x = rmsnorm(h') gamma made on the cores; [x | h'] out; y against x_mx.
//          The check runlist runs the call, then rms_add (L = 1) and rms_add_mxint8 (L = 1): [x | h'] must equal
//          rms_add's bit for bit, and the CPU model takes x_mx from rms_add_mxint8's y.
//   glu:   norm mode, program mvm_mxw_glu: a panel is [32 gate | 32 up] rows, y = bf16(bf16(act(g)) u) (M / 2).
// Checks of y:
//   - model: the MX MMAC numerics (mxint8_ref.hpp) per row: lo = the 64-k steps k 0..63 of each 128-k unit, hi =
//     k 64..127, y = bf16(act(fp32(lo + hi))). The count of bit-exact rows is printed (act 0: expected all).
//   - rel L2 <= 2e-3 against fp64 sums of the same x_mx and W (the rounding of y only);
//   - model level: cos >= 0.999, rel L2 <= 3e-2 against fp64 sums of the bf16 x (norm: the cores' bf16 x) and the
//     unquantized W.
// Each case is timed as 1 cold call + N reruns into a poisoned y, median of 5 runlists; then a mixed runlist of all
// cases (warm calls). The CPU reference runs after all runlists.
//
//   test_mvm_mxw.exe --package DIR [--plain S,S..] [--norm S,S..] [--glu S,S..] [--calls N] [--act N] [--big-calls N]
//   S = M[+M..]xK (plain) or M[+M..] (norm, glu: K = D). Empty list: no case of that kind.
//   Defaults from the params header: plain "6144+2048xD,1024x2D,1024xX_K,248320xD", norm "5120,248320", glu "7168"
//   (act 2).
//   --dump N: print y and the references of the first N rows of the first segment.
//   --big-calls: reruns for a case with more than 64 MB of W (default 20).
//
//===----------------------------------------------------------------------===//

#include "mvm_mxw_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "rms_add_mxint8_seq.hpp"
#include "rms_add_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

namespace mb = mvm_mxw;

static float bf(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t to_bf(float f) { // RNE
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static double act_ref(double g, int act) {
    if (act == mb::ACT_SILU)
        return g / (1 + std::exp(-g));
    if (act == mb::ACT_GELU)
        return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
    return g;
}

/// The unquantized W value of row r, column k of case ci (the same hash fills W and the model-level reference).
static float w_value(long long r, int k, int K, size_t ci) {
    uint64_t h = (uint64_t)(r * K + k) * 0x9E3779B97F4A7C15ull + ci * 0xD1B54A32D192ED03ull;
    h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
    const float ws = 1.0f / std::sqrt((float)K);
    float v = ws * ((float)(h >> 40) / (float)(1 << 23) - 1.0f);
    const int row_in_panel = (int)(r % 64);
    if (row_in_panel == 0 && k < 32)
        v = 0; // an all-zero block
    if (row_in_panel == 1 && k == 37)
        v = 40 * ws; // one large value in block 1
    return v;
}

/// One 64-k step of the MX MMAC on one output (mxint8_ref::mx_matmul's step): acc = f(acc, x . w).
static double mmac_step(double acc, const int8_t *xm, const uint8_t *xe, const int8_t *wm, const uint8_t *we) {
    int scale[2], group_sum[8];
    for (int b = 0; b < 2; b++)
        scale[b] = xe[b] + we[b];
    for (int g = 0; g < 8; g++) {
        group_sum[g] = 0;
        for (int i = 0; i < 8; i++)
            group_sum[g] += xm[8 * g + i] * wm[8 * g + i];
    }
    int lsb = std::max(scale[0], scale[1]) - 277;
    if (acc != 0) {
        int e;
        std::frexp(acc, &e);
        lsb = std::max(lsb, e - 24);
    }
    double t = 0;
    for (int g = 0; g < 8; g++)
        t += std::nearbyint(group_sum[g] * std::ldexp(1.0, scale[g / 4] - 266 - lsb));
    const double a = std::nearbyint(std::ldexp(acc, -lsb)) + t;
    return mxint8_ref::ftz((float)std::ldexp(a, lsb));
}

/// The kernel's sum of one row: lo over the steps k 0..63 of each 128-k unit, hi over k 64..127, fp32 lo + hi.
/// exact: the fp64 sum of the dequantized products.
static float row_model(const int8_t *xm, const uint8_t *xe, const uint8_t *row, int K, double &exact) {
    double lo = 0, hi = 0;
    exact = 0;
    for (int step = 0; step < K / 64; step++) {
        int8_t wm[64];
        uint8_t we[2];
        for (int b = 0; b < 2; b++) {
            const uint8_t *blk = row + (size_t)(2 * step + b) * 33;
            we[b] = blk[0];
            std::memcpy(wm + 32 * b, blk + 1, 32);
            for (int i = 0; i < 32; i++) {
                const int k = 64 * step + 32 * b + i;
                exact += std::ldexp((double)xm[k] * wm[32 * b + i], xe[k / 32] + we[b] - 266);
            }
        }
        if (step % 2 == 0)
            lo = mmac_step(lo, xm + 64 * step, xe + 2 * step, wm, we);
        else
            hi = mmac_step(hi, xm + 64 * step, xe + 2 * step, wm, we);
    }
    return (float)lo + (float)hi;
}

struct Case {
    std::string kind; // plain, norm, glu
    std::vector<int> Ms;
    int K;
    std::string name;
    size_t wbytes = 0, ysum = 0;
    std::vector<uint8_t> src; // plain MX33 rows: per segment its M rows (GLU: M / 2 gate rows, then M / 2 up rows)
    xrt::bo w, a; // a: arena [x or h | r | gamma | xh (norm) | xh (rms_add) | x_mx (rms_add_mxint8) | h | y]
    size_t r_at, g_at, xhn_at, xhr_at, xmx_at, hmx_at, y_at;
    npu_utils::npu_app main, rms, rmx;
    std::vector<double> us;
    uint32_t hash = 2166136261u;
    bool xh_same = true, rerun_same = true, pack_same = true;
    std::vector<uint16_t> y_timed; // y of the last timed runlist (reruns)
};

int main(int argc, char **argv) {
    const int D = mb::D, XK = mb::X_K;
    std::string package, plain_s = std::format("6144+2048x{},1024x{},1024x{},248320x{}", D, std::min(2 * D, XK), XK, D),
                         norm_s = "5120,248320", glu_s = "7168";
    int calls = 100, big_calls = 20, act = -1, dump = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string o = argv[i];
        if (o == "--package")
            package = argv[i + 1];
        else if (o == "--plain")
            plain_s = argv[i + 1];
        else if (o == "--norm")
            norm_s = argv[i + 1];
        else if (o == "--glu")
            glu_s = argv[i + 1];
        else if (o == "--calls")
            calls = std::atoi(argv[i + 1]);
        else if (o == "--big-calls")
            big_calls = std::atoi(argv[i + 1]);
        else if (o == "--act")
            act = std::atoi(argv[i + 1]);
        else if (o == "--dump")
            dump = std::atoi(argv[i + 1]);
    }
    static_assert(rms_add::D == mb::D && rms_add_mxint8::D == mb::D, "the rms_add apps make the check values");

    std::vector<Case> cases;
    std::stringstream lists[3] = {std::stringstream(plain_s), std::stringstream(norm_s), std::stringstream(glu_s)};
    const char *kinds[3] = {"plain", "norm", "glu"};
    for (int kind = 0; kind < 3; kind++)
        for (std::string s; std::getline(lists[kind], s, ',');) {
            if (s.empty())
                continue;
            Case c{kinds[kind], {}, D, std::string(kinds[kind]) + " " + s};
            const size_t xp = s.find('x');
            if (xp != std::string::npos)
                c.K = std::stoi(s.substr(xp + 1));
            std::stringstream ms(s.substr(0, xp));
            for (std::string m; std::getline(ms, m, '+');)
                c.Ms.push_back(std::stoi(m));
            cases.push_back(std::move(c));
        }

    xrt::device device(0);
    npu_utils::npu_app_manager npu(device, package);
    std::mt19937 gen(7);
    std::normal_distribution<float> nd(0, 1);
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        Case &c = cases[ci];
        const bool glu = c.kind == "glu", norm = c.kind != "plain";
        const int cact = act >= 0 ? act : (glu ? mb::ACT_SILU : mb::ACT_NONE);
        for (int M : c.Ms)
            c.wbytes += mb::weight_bytes(c.K, M), c.ysum += (size_t)(glu ? M / 2 : M) * 2;
        c.src.resize(c.wbytes);
        c.w = xrt::ext::bo{device, c.wbytes};
        const size_t row_bytes = (size_t)(c.K / 32) * mb::MX_BLOCK;
        const long long rows = (long long)(c.wbytes / row_bytes);
#pragma omp parallel for num_threads(8)
        for (long long r = 0; r < rows; ++r) {
            std::vector<float> v(c.K);
            std::vector<int8_t> m(c.K);
            std::vector<uint8_t> e(c.K / 32);
            for (int k = 0; k < c.K; ++k)
                v[k] = w_value(r, k, c.K, ci);
            mxint8_ref::quantize(v.data(), c.K, m.data(), e.data());
            mxint8_ref::pack33(m.data(), e.data(), c.K, c.src.data() + (size_t)r * row_bytes);
        }
        {
            uint8_t *w = c.w.map<uint8_t *>();
            size_t wo = 0;
            for (int M : c.Ms) {
                const size_t sb = (size_t)M * row_bytes;
                if (glu)
                    mb::pack_glu_rows(c.K, w + wo, c.src.data() + wo, c.src.data() + wo + sb / 2, M / 2);
                else
                    mb::pack_rows(c.K, w + wo, c.src.data() + wo, M);
                // The layout's offset formula (op-catalog dqmm.md "Design mxw"), block by block
                bool same = true;
#pragma omp parallel for reduction(&& : same) num_threads(8)
                for (int row = 0; row < M; ++row) {
                    const int panel = row / 64, n = row % 64;
                    const int src_row = !glu ? row : (n < 32 ? panel * 32 + n : M / 2 + panel * 32 + n - 32);
                    for (int k = 0; k < c.K; k += 32) {
                        const size_t off = ((size_t)panel * (c.K / 256) + k / 256) * 16896 +
                                           (((k % 256) / 128) * 64 + n) * 132 + ((k % 128) / 32) * 33;
                        same = same && !std::memcmp(w + wo + off, c.src.data() + wo + src_row * row_bytes + k / 32 * 33, 33);
                    }
                }
                c.pack_same = c.pack_same && same;
                wo += sb;
            }
        }
        const size_t row = 2 * (size_t)D, xb = 2 * (size_t)c.K;
        c.r_at = xb, c.g_at = c.r_at + row, c.xhn_at = c.g_at + row, c.xhr_at = c.xhn_at + 2 * row;
        c.xmx_at = c.xhr_at + 2 * row, c.hmx_at = (c.xmx_at + (size_t)D / 32 * 33 + 63) / 64 * 64;
        c.y_at = (c.hmx_at + row + 4095) / 4096 * 4096;
        c.a = xrt::ext::bo{device, c.y_at + c.ysum};
        uint16_t *a = c.a.map<uint16_t *>();
        for (int i = 0; i < c.K; ++i)
            a[i] = to_bf((norm ? 3 : 1) * nd(gen));
        for (int i = 0; i < D; ++i)
            a[c.r_at / 2 + i] = to_bf(nd(gen)), a[c.g_at / 2 + i] = to_bf(1 + 0.5f * nd(gen));
        c.w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        // argument 0: the arena; 1: W (the segments one after the other)
        std::vector<mb::Segment> segs;
        size_t wo = 0, yo = 0;
        for (int M : c.Ms) {
            segs.push_back({{1, wo}, {0, c.y_at + yo}, M});
            wo += mb::weight_bytes(c.K, M), yo += (size_t)(glu ? M / 2 : M) * 2;
        }
        if (norm) {
            c.main = npu.create_app(std::make_unique<mb::norm_metadata>(D, Bind{0, 0}, Bind{0, c.r_at}, Bind{0, c.g_at},
                                                                        Bind{0, c.xhn_at}, segs, glu, cact));
            c.rms = npu.create_app(std::make_unique<rms_add::metadata>(1, Bind{0, 0}, Bind{0, c.r_at}, Bind{0, c.g_at},
                                                                       Bind{0, c.xhr_at}));
            c.rmx = npu.create_app(std::make_unique<rms_add_mxint8::metadata>(
                1, Bind{0, 0}, Bind{0, c.r_at}, Bind{0, c.g_at}, Bind{0, c.xmx_at}, Bind{0, c.hmx_at}));
        } else {
            c.main = npu.create_app(std::make_unique<mb::metadata>(c.K, Bind{0, 0}, segs, cact));
        }
        const int n = c.wbytes > (64u << 20) ? big_calls : calls;
        for (int i = 0; i <= n; ++i)
            npu.runlist(c.name).add(c.main, {c.a, c.w});
        if (norm) {
            npu.runlist("check " + c.name).add(c.main, {c.a, c.w});
            npu.runlist("check " + c.name).add(c.rms, {c.a, c.w});
            npu.runlist("check " + c.name).add(c.rmx, {c.a, c.w});
        }
    }
    size_t mix_calls = 0;
    for (int i = 0; i < 10; ++i)
        for (Case &c : cases)
            if (c.wbytes <= (64u << 20))
                npu.runlist("mix").add(c.main, {c.a, c.w}), ++mix_calls;
    npu.build();

    // Timed runlists first (poisoned y), the check runlists last; the CPU reference after all of them.
    for (Case &c : cases) {
        npu_utils::npu_runlist &rl = npu.runlist(c.name);
        rl.run_ms();
        for (int r = 0; r < 5; ++r) {
            std::memset(c.a.map<char *>() + c.y_at, 0xff, c.ysum);
            c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            c.us.push_back(rl.run_ms() * 1000 / rl.size());
        }
        std::sort(c.us.begin(), c.us.end());
    }
    double mix_us = 0;
    if (mix_calls) {
        npu.runlist("mix").run_ms();
        mix_us = npu.runlist("mix").run_ms() * 1000 / 10;
    }
    for (Case &c : cases) {
        c.a.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        const uint16_t *yt = c.a.map<uint16_t *>() + c.y_at / 2;
        c.y_timed.assign(yt, yt + c.ysum / 2);
        for (uint16_t v : c.y_timed)
            c.hash = (c.hash ^ v) * 16777619u;
        if (c.kind == "plain")
            continue;
        char *a = c.a.map<char *>();
        std::memset(a + c.xhn_at, 0xff, 4 * (size_t)D);
        std::memset(a + c.xhr_at, 0xff, 4 * (size_t)D);
        std::memset(a + c.xmx_at, 0xff, (size_t)D / 32 * 33);
        std::memset(a + c.y_at, 0xff, c.ysum);
        c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        npu.runlist("check " + c.name).run_ms();
        c.a.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        c.xh_same = !std::memcmp(a + c.xhn_at, a + c.xhr_at, 4 * (size_t)D);
        c.rerun_same = !std::memcmp(a + c.y_at, c.y_timed.data(), c.ysum); // the cold check call = the reruns
    }

    int fails = 0;
    for (Case &c : cases) {
        const bool glu = c.kind == "glu", norm = c.kind != "plain";
        const int cact = act >= 0 ? act : (glu ? mb::ACT_SILU : mb::ACT_NONE);
        const uint16_t *a = c.a.map<uint16_t *>();
        // x_mx: plain mode the MX33 of the bf16 x; norm mode rms_add_mxint8's y. x_bf: the bf16 x of the model level.
        const uint16_t *x_bf = norm ? a + c.xhn_at / 2 : a;
        std::vector<int8_t> xm(c.K);
        std::vector<uint8_t> xe(c.K / 32);
        if (norm) {
            mxint8_ref::unpack33((const uint8_t *)a + c.xmx_at, c.K, xm.data(), xe.data());
        } else {
            std::vector<float> xf(c.K);
            for (int k = 0; k < c.K; ++k)
                xf[k] = bf(x_bf[k]);
            mxint8_ref::quantize(xf.data(), c.K, xm.data(), xe.data());
        }
        double num = 0, den = 0, mnum = 0, mden = 0, mdot = 0, gnorm = 0;
        size_t exact_rows = 0, n_rows = 0;
        size_t so = 0, yo = 0, seg_first = 0;
        const size_t row_bytes = (size_t)(c.K / 32) * mb::MX_BLOCK;
        const size_t ci = &c - cases.data();
        for (int M : c.Ms) {
            const uint8_t *src = c.src.data() + so;
            const uint16_t *y = a + c.y_at / 2 + yo;
            const int n_out = glu ? M / 2 : M;
            const int8_t *pxm = xm.data();
            const uint8_t *pxe = xe.data();
#pragma omp parallel for reduction(+ : num, den, mnum, mden, mdot, gnorm, exact_rows) num_threads(8)
            for (int i = 0; i < n_out; ++i) {
                double g_exact, u_exact = 0;
                const float g_model = row_model(pxm, pxe, src + (size_t)i * row_bytes, c.K, g_exact);
                float u_model = 0;
                if (glu)
                    u_model = row_model(pxm, pxe, src + (size_t)(n_out + i) * row_bytes, c.K, u_exact);
                // the bit model (act in fp64, then the kernel's roundings) and the fp64 reference on x_mx
                const uint16_t model = glu ? to_bf(bf(to_bf((float)act_ref(g_model, cact))) * u_model)
                                           : to_bf((float)act_ref(g_model, cact));
                const double e = glu ? (double)bf(to_bf(bf(to_bf((float)act_ref(g_exact, cact))) * (float)u_exact))
                                     : act_ref(g_exact, cact);
                const double got = bf(y[i]);
                exact_rows += y[i] == model;
                num += std::isfinite(got) ? (got - e) * (got - e) : 1e30;
                den += e * e;
                // model level: bf16 x, unquantized W (rows of this segment start at seg_first)
                double gl = 0, ul = 0;
                for (int k = 0; k < c.K; ++k) {
                    gl += (double)bf(x_bf[k]) * w_value((long long)(seg_first + i), k, c.K, ci);
                    if (glu)
                        ul += (double)bf(x_bf[k]) * w_value((long long)(seg_first + n_out + i), k, c.K, ci);
                }
                const double ml = glu ? act_ref(gl, cact) * ul : act_ref(gl, cact);
                mnum += std::isfinite(got) ? (got - ml) * (got - ml) : 1e30;
                mden += ml * ml, mdot += got * ml, gnorm += got * got;
                if (i < dump && so == 0)
                    std::printf("  %s y[%d] %.6g  model %.6g  fp64 %.6g  model level %.6g\n", c.name.c_str(), i, got,
                                bf(model), e, ml);
            }
            n_rows += n_out;
            so += (size_t)M * row_bytes, yo += n_out, seg_first += M;
        }
        const double rel = std::sqrt(num / den), mrel = std::sqrt(mnum / mden);
        const double mcos = mdot / std::sqrt(std::max(mden * gnorm, 1e-300));
        const bool ok = rel <= 2e-3 && mrel <= 3e-2 && mcos >= 0.999 && c.xh_same && c.rerun_same && c.pack_same;
        fails += !ok;
        const double med = c.us[c.us.size() / 2];
        std::printf("%-22s K %5d act %d  rel L2 %.2e  model level rel L2 %.2e cos %.6f  bit-exact %zu / %zu",
                    c.name.c_str(), c.K, cact, rel, mrel, mcos, exact_rows, n_rows);
        if (norm)
            std::printf("  [x | h'] %s rms_add", c.xh_same ? "==" : "DIFFERS from");
        if (!c.pack_same)
            std::printf("  PACK DIFFERS from the layout");
        if (!c.rerun_same)
            std::printf("  y of the reruns DIFFERS from the check call");
        std::printf("  %s  %8.1f us/call [%.1f-%.1f] (1 cold + %zu rerun, median of 5)  %6.1f GB/s W  y %08x\n",
                    ok ? "PASS" : "FAIL", med, c.us.front(), c.us.back(), npu.runlist(c.name).size() - 1,
                    c.wbytes / med / 1e3, c.hash);
    }
    if (mix_us > 0)
        std::printf("mix (all cases <= 64 MB of W, warm calls): %.1f us a round\n", mix_us);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
