// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano row operations on the NPU (rowops.xclbin), one operation per run:
//   ./run.exe --op conv|swiglu|glu|silu|qknorm|qknorm_norope|resnorm|norm [--n 438] [--iters 20] [--pitch 1] [--refs DIR]
// Random operands by default; --refs takes a block's own tensors and parameters (../tools/dump_refs.py). The reference is
// the engine's host code (cohere_asr_encoder.cpp): every op output rounded to bf16, sums in fp32.
// --pitch 1 pads the rows of both buffers (the layouts of the GEMM's outputs) and checks the padding stays untouched.

#include <boost/program_options.hpp>
#include <iostream>
#include <random>
#include <omp.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "npy.hpp"
#include "seq_gen.hpp"
#include "test_util.hpp"

namespace po = boost::program_options;
using namespace cohere_test;
using namespace cohere_asr_rowops;

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu(float x) { return rbf(x * sigmoid(x)); }

// one RMSNorm row, as the engine's rms_row
static void rms_row(const float* x, int d, const float* w, float eps, float* y) {
    float s = 0;
    for (int i = 0; i < d; i++) s += x[i] * x[i];
    const float r = 1.0f / std::sqrt(s / (float)d + eps);
    for (int i = 0; i < d; i++) y[i] = rbf(rbf(x[i] * r) * w[i]);
}

struct tensors {
    std::vector<float> a, b;        // inputs [rows][width]
    std::vector<float> y, y2;       // reference outputs
    std::vector<float> gy, gy2;     // transformers' own outputs, when --refs has them
    std::vector<uint16_t> w;        // parameter block(s)
    int width = D;                  // elements per row of a, b, y (2304 for swiglu)
};

static void conv_reference(const std::vector<float>& a, const std::vector<float>& b, int n, const std::vector<float>& taps,
                           const std::vector<float>& bias, const std::vector<float>& bn_a, const std::vector<float>& bn_b,
                           std::vector<float>& y, uint32_t skip) {
    std::vector<float> g((size_t)n * D);
#pragma omp parallel for
    for (int i = 0; i < n * D; i++) g[i] = (skip & 1) ? a[i] : rbf(a[i] * sigmoid(b[i]));
    y.resize((size_t)n * D);
#pragma omp parallel for
    for (int t = 0; t < n; t++)
        for (int c = 0; c < D; c++) {
            float acc = 0;
            for (int k = 0; k < TAPS; k++) {
                const int u = t - HALO + k;
                if (u >= 0 && u < n) acc += g[(size_t)u * D + c] * taps[(size_t)c * TAPS + k];
            }
            float v = rbf(acc + bias[c]);
            if (!(skip & 2)) v = rbf(v * bn_a[c] + bn_b[c]);
            y[(size_t)t * D + c] = (skip & 4) ? v : silu(v);
        }
}

int main(int argc, char** argv) {
    uint32_t n, iters, seed, pitch, skip;
    int rtp;
    std::string xclbin, refs, op;
    po::options_description desc("Cohere ASR row operations test");
    desc.add_options()("help,h", "help")
        ("op", po::value<std::string>(&op)->default_value("conv"), "conv, swiglu, glu, silu, qknorm, qknorm_norope, resnorm, norm")
        ("n", po::value<uint32_t>(&n)->default_value(438), "tokens")
        ("iters", po::value<uint32_t>(&iters)->default_value(20), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(1), "rng seed")
        ("pitch", po::value<uint32_t>(&pitch)->default_value(0), "1: padded rows in both buffers")
        ("skip", po::value<uint32_t>(&skip)->default_value(0), "conv: leave stages out, kernel and reference: 1 GLU gate, 2 BatchNorm, 4 SiLU")
        ("refs", po::value<std::string>(&refs)->default_value(""), "a block's folder from tools/dump_refs.py (overrides --n)")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/rowops.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }

    const bool real = !refs.empty();
    auto load = [&](const std::string& name, long cols) {
        npy a = npy::load(refs + "/" + name + ".npy");
        if (cols && (a.shape.size() != 2 || a.shape[1] != cols)) throw std::runtime_error(name + ".npy: unexpected shape");
        if (cols) n = (uint32_t)a.shape[0];
        return std::move(a.data);
    };
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randn = [&](size_t count, float scale, float mean = 0.f) {
        std::vector<float> v(count);
        for (auto& x : v) x = rbf(mean + scale * nd(rng));
        return v;
    };
    auto bits = [](const std::vector<float>& v) {
        std::vector<uint16_t> o(v.size());
        for (size_t i = 0; i < v.size(); i++) o[i] = f2bf(v[i]);
        return o;
    };

    call_t call;
    tensors T;
    int n_out = 1;
    double tol = 2e-3;
    if (op == "conv") {
        call.mode = CONV;
        call.skip = skip;
        std::vector<float> taps, bias, bn_a(D), bn_b(D);
        if (real) {
            const auto x = load("conv_pw1", 2 * D);
            T.a.resize((size_t)n * D), T.b.resize((size_t)n * D);
            for (uint32_t t = 0; t < n; t++)
                for (int c = 0; c < D; c++) T.a[(size_t)t * D + c] = x[(size_t)t * 2 * D + c], T.b[(size_t)t * D + c] = x[(size_t)t * 2 * D + D + c];
            taps = load("w_conv_depthwise_conv_weight", 0), bias = load("w_conv_depthwise_conv_bias", 0);
            const auto g = load("w_conv_norm_weight", 0), b = load("w_conv_norm_bias", 0), m = load("w_conv_norm_running_mean", 0),
                       v = load("w_conv_norm_running_var", 0);
            for (int c = 0; c < D; c++) {   // as the engine folds it
                bn_a[c] = g[c] * (1.0f / std::sqrt(v[c] + 1e-5f));
                bn_b[c] = b[c] - m[c] * bn_a[c];
            }
            if (!skip) T.gy = load("conv_act", D);
        } else {
            T.a = randn((size_t)n * D, 2.f), T.b = randn((size_t)n * D, 2.f);
            for (uint32_t t = 0; t < n; t += 37) T.a[(size_t)t * D + (t % D)] = -800.0f, T.b[(size_t)t * D + (t % D)] = 300.0f;   // outliers
            taps = randn((size_t)D * TAPS, 0.3f), bias = randn(D, 0.2f);
            for (int c = 0; c < D; c++) bn_a[c] = 1.0f + 0.3f * nd(rng), bn_b[c] = 0.5f * nd(rng);
        }
        conv_reference(T.a, T.b, n, taps, bias, bn_a, bn_b, T.y, skip);
        T.w.resize(W_SLOTS);
        pack_conv(T.w.data(), bits(taps).data(), bits(bias).data(), bn_a.data(), bn_b.data());
    } else if (op == "swiglu" || op == "glu" || op == "silu") {
        call.mode = GATE;
        call.gate = op == "swiglu" ? SWIGLU : op == "glu" ? GLU : SILU;
        T.width = op == "swiglu" ? 3 * D : D;
        call.chunks = T.width / D;
        if (real) {
            if (op != "swiglu") throw std::runtime_error("--refs: swiglu only among the gates");
            T.a = load("ffn1_gate", 3 * D), T.b = load("ffn1_up", 3 * D);
        } else {
            T.a = randn((size_t)n * T.width, 2.f), T.b = randn((size_t)n * T.width, 2.f);
            for (uint32_t t = 0; t < n; t += 37) T.a[(size_t)t * T.width + (t % D)] = -800.0f, T.b[(size_t)t * T.width + (t % D)] = 300.0f;
            for (uint32_t t = 5; t < n; t += 41) T.a[(size_t)t * T.width + (t % D)] = 700.0f;
        }
        T.y.resize(T.a.size());
#pragma omp parallel for
        for (size_t i = 0; i < T.a.size(); i++)
            T.y[i] = op == "swiglu" ? rbf(silu(T.a[i]) * T.b[i]) : op == "glu" ? rbf(T.a[i] * sigmoid(T.b[i])) : silu(T.a[i]);
    } else if (op == "qknorm" || op == "qknorm_norope") {
        call.mode = QKNORM;
        call.rope = op == "qknorm";
        call.w_per_column = true;
        n_out = 2;
        std::vector<float> qw, kw;
        if (real) {
            T.a = load("attn_qp", D), T.b = load("attn_kp", D);
            qw = load("w_self_attn_q_norm_weight", 0), kw = load("w_self_attn_k_norm_weight", 0);
            if (call.rope) T.gy = load("q", D), T.gy2 = load("k", D);
        } else {
            T.a = randn((size_t)n * D, 3.f), T.b = randn((size_t)n * D, 0.05f);
            for (uint32_t t = 0; t < n; t += 29) T.a[(size_t)t * D + (t % D)] = -800.0f;
            qw = randn(HD, 0.3f, 1.f), kw = randn(HD, 0.3f, 1.f);
        }
        if (seg_rows(n) > (uint32_t)MAX_SEG) { std::cerr << "qknorm: at most " << 8 * MAX_SEG << " rows per call\n"; return 2; }
        T.w.resize((size_t)8 * W_SLOTS);
        pack_qknorm(T.w.data(), n, bits(qw).data(), bits(kw).data(), f2bf);
        T.y.resize((size_t)n * D), T.y2.resize((size_t)n * D);
        std::vector<float> inv(HD / 2);
        for (int i = 0; i < HD / 2; i++) inv[i] = 1.0f / std::pow(10000.f, (float)(2 * i) / (float)HD);
#pragma omp parallel for
        for (uint32_t r = 0; r < n; r++)
            for (int part = 0; part < 2; part++)
                for (int h = 0; h < D / HD; h++) {
                    const float* x = (part ? T.b : T.a).data() + (size_t)r * D + h * HD;
                    float* y = (part ? T.y2 : T.y).data() + (size_t)r * D + h * HD;
                    float xn[HD];
                    rms_row(x, HD, (part ? kw : qw).data(), call.eps, xn);
                    for (int i = 0; i < HD; i++) {
                        if (!call.rope) { y[i] = xn[i]; continue; }
                        const float ang = (float)r * inv[i % (HD / 2)], cs = rbf(std::cos(ang)), sn = rbf(std::sin(ang));
                        const float rot = i < HD / 2 ? -xn[i + HD / 2] : xn[i - HD / 2];
                        y[i] = rbf(rbf(xn[i] * cs) + rbf(rot * sn));
                    }
                }
    } else if (op == "resnorm" || op == "norm") {
        call.mode = RESNORM;
        call.has_branch = op == "resnorm";
        call.emit_x = op == "resnorm";
        call.s = 0.5f;
        n_out = call.emit_x ? 2 : 1;
        std::vector<float> w;
        if (real) {   // resnorm: after the first FFN (x + 0.5 ffn1_down, then norm_self_att); norm: norm_feed_forward1
            T.a = load("x_in", D);
            if (call.has_branch) T.b = load("ffn1_down", D), w = load("w_norm_self_att_weight", 0), T.gy2 = load("attn_norm", D);
            else w = load("w_norm_feed_forward1_weight", 0), T.gy = load("ffn1_norm", D);
        } else {
            T.a = randn((size_t)n * D, 20.f), T.b = randn((size_t)n * D, 5.f);
            for (uint32_t t = 0; t < n; t += 23) T.a[(size_t)t * D + (t % D)] = -800.0f;
            for (uint32_t t = 7; t < n; t += 31)
                for (int c = 0; c < D; c++) T.a[(size_t)t * D + c] = rbf(T.a[(size_t)t * D + c] * 1e-3f);   // quiet rows
            w = randn(D, 0.3f, 1.f);
        }
        if (!call.has_branch) T.b.assign((size_t)n * D, std::nanf(""));   // read, never used
        T.w.resize(W_SLOTS);
        pack_resnorm(T.w.data(), bits(w).data());
        std::vector<float> xp((size_t)n * D), xn((size_t)n * D);
#pragma omp parallel for
        for (uint32_t r = 0; r < n; r++) {
            for (int c = 0; c < D; c++) {
                const size_t i = (size_t)r * D + c;
                xp[i] = call.has_branch ? rbf(T.a[i] + call.s * T.b[i]) : T.a[i];
            }
            rms_row(xp.data() + (size_t)r * D, D, w.data(), call.eps, xn.data() + (size_t)r * D);
        }
        if (call.emit_x) T.y = std::move(xp), T.y2 = std::move(xn);
        else T.y = std::move(xn);
    } else {
        std::cerr << "unknown --op " << op << "\n";
        return 2;
    }
    if (n == 0 || n > 8 * 1015 || (call.chunks > 1 && seg_rows(n) > MAX_CHUNKED_SEG)) { std::cerr << "unsupported n\n"; return 2; }
    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "rtp_rowops_2_0");
        if (rtp < 0) { std::cerr << "no rtp_rowops_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    // layouts: a | b side by side in the input rows, y | y2 in the output rows; --pitch 1 pads both and separates the parts
    const uint32_t W = T.width, gap = pitch ? 256 : 0;
    call.n = n;
    call.rtp_address = rtp;
    call.a_offset = 0;
    call.b_offset = W + gap;
    call.in_pitch = 2 * W + 2 * gap;
    call.y_offset = 0;
    call.y2_offset = W + gap;
    call.out_pitch = n_out * (W + gap);
    std::printf("%s  n %u  in pitch %u  out pitch %u  rtp %d  %s\n", op.c_str(), n, call.in_pitch, call.out_pitch, rtp, real ? refs.c_str() : "random");

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app app = app_mgr->create_app();

    buffer<u16> bx = app.create_bo_buffer<u16>((size_t)n * call.in_pitch), by = app.create_bo_buffer<u16>((size_t)n * call.out_pitch);
    buffer<u16> bw = app.create_bo_buffer<u16>(std::max<size_t>(T.w.size(), 64));
    std::fill(bx.data(), bx.data() + bx.size(), (u16)0x7FC0);   // NaN between the parts: must never be read
    for (uint32_t t = 0; t < n; t++)
        for (uint32_t c = 0; c < W; c++) {
            bx.data()[(size_t)t * call.in_pitch + c] = f2bf(T.a[(size_t)t * W + c]);
            bx.data()[(size_t)t * call.in_pitch + call.b_offset + c] = f2bf(T.b[(size_t)t * W + c]);
        }
    if (!T.w.empty()) std::memcpy(bw.data(), T.w.data(), T.w.size() * 2);
    std::fill(by.data(), by.data() + by.size(), (u16)0x7FC0);
    bx.sync_to_device();
    bw.sync_to_device();
    by.sync_to_device();
    gen_seq(app.seq(), call);

    std::vector<double> us;
    std::vector<u16> first;
    bool repeat_same = true;
    for (uint32_t i = 0; i < std::max(iters, 2u); i++) {
        xrt::run run = app.create_run(by, bx, bw);
        const auto t0 = std::chrono::steady_clock::now();
        if (!guarded_run(run, "cohere_asr rowops run.exe")) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (i < 2) {
            by.sync_from_device();
            if (i == 0) first.assign(by.data(), by.data() + by.size());
            else repeat_same = std::memcmp(first.data(), by.data(), by.size() * 2) == 0;
        }
    }
    by.sync_from_device();
    std::printf("NPU: min %.1f us  median %.1f us per call\n", *std::min_element(us.begin(), us.end()), median(us));

    bool pass = repeat_same;
    if (!repeat_same) std::printf("two runs differ\n");
    const u16* y = by.data();
    size_t touched = 0;
    for (uint32_t t = 0; t < n; t++)
        for (uint32_t c = 0; c < call.out_pitch; c++) {
            const bool in_y = c < W, in_y2 = n_out == 2 && c >= call.y2_offset && c < call.y2_offset + W;
            if (!in_y && !in_y2) touched += y[(size_t)t * call.out_pitch + c] != 0x7FC0;
        }
    for (int o = 0; o < n_out; o++) {
        const std::vector<float>& ref = o ? T.y2 : T.y;
        const std::vector<float>& gold = o ? T.gy2 : T.gy;
        const uint32_t off = o ? call.y2_offset : call.y_offset;
        auto got = [&](size_t i) { return (double)bf2f(y[(i / W) * call.out_pitch + off + i % W]); };
        const err_t e = compare(got, [&](size_t i) { return (double)ref[i]; }, (size_t)n * W);
        size_t exact = 0;
        for (size_t i = 0; i < (size_t)n * W; i++) exact += f2bf(ref[i]) == y[(i / W) * call.out_pitch + off + i % W];
        std::printf("y%s vs host reference: rel L2 %.3e  cosine %.7f  max abs %.3e  bit-exact %.2f%%  unwritten %zu\n", o ? "2" : " ",
                    e.rel_l2, e.cosine, e.max_abs, 100.0 * exact / ((double)n * W), e.nan);
        if (!(e.rel_l2 < tol) || e.nan) pass = false;
        if (!gold.empty()) {
            const err_t eg = compare(got, [&](size_t i) { return (double)gold[i]; }, (size_t)n * W);
            const err_t er = compare([&](size_t i) { return (double)ref[i]; }, [&](size_t i) { return (double)gold[i]; }, (size_t)n * W);
            std::printf("y%s against transformers: NPU rel L2 %.3e cosine %.7f; host reference rel L2 %.3e\n", o ? "2" : " ", eg.rel_l2,
                        eg.cosine, er.rel_l2);
        }
    }
    if (touched) std::printf("written outside the output rows: %zu\n", touched), pass = false;
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
