// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano subsampler convolutions on the NPU (subsample.xclbin):
//   ./run.exe --op stem|dw [--rows 3500] [--iters 5]                      random mel / activations and weights
//   ./run.exe --op stem|dw --model <model.safetensors> --mel <mel.npy>    the checkpoint's convolutions on a clip's mel
// stem: mel -> conv 3x3 s2 -> SiLU -> depthwise 3x3 s2; dw: SiLU -> depthwise 3x3 s2 on the first pointwise product's
// output (with --model computed here from the reference's stem). The reference is the engine's host code
// (cohere_asr_encoder.cpp): every op output rounded to bf16, sums in fp32.

#include <boost/program_options.hpp>
#include <iostream>
#include <random>
#include <omp.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "cohere_asr_common.hpp"   // FLM_DLL/detail/cohere_asr_npu/audio: the safetensors reader
#include "npy.hpp"
#include "seq_gen.hpp"
#include "test_util.hpp"

namespace po = boost::program_options;
using namespace cohere_test;
using namespace cohere_asr_subsample;

static float silu(float x) { return rbf(x * (1.0f / (1.0f + std::exp(-x)))); }

// depthwise 3x3 stride 2 pad 1 on [H][W][C] -> [(H+1)/2][(W+1)/2][C]: rbf(b + sum w x); w [C][9]
static void dw3x3s2(const std::vector<float>& in, int H, int W, const std::vector<float>& w, const std::vector<float>& b, std::vector<float>& out) {
    const int Ho = (H + 1) / 2, Wo = (W + 1) / 2;
    out.assign((size_t)Ho * Wo * C, 0.f);
#pragma omp parallel for
    for (int p = 0; p < Ho * Wo; p++) {
        const int ho = p / Wo, wo = p % Wo;
        for (int c = 0; c < C; c++) {
            float acc = 0;
            for (int kh = 0; kh < 3; kh++)
                for (int kw = 0; kw < 3; kw++) {
                    const int h = 2 * ho - 1 + kh, x = 2 * wo - 1 + kw;
                    if (h >= 0 && h < H && x >= 0 && x < W) acc += in[((size_t)h * W + x) * C + c] * w[(size_t)c * 9 + kh * 3 + kw];
                }
            out[(size_t)p * C + c] = rbf(acc + b[c]);
        }
    }
}
// stem conv on mel [H][128] -> SiLU -> [(H+1)/2][64][C]
static void stem(const std::vector<float>& mel, int H, const std::vector<float>& w, const std::vector<float>& b, std::vector<float>& out) {
    const int H1 = (H + 1) / 2, W1 = MEL / 2;
    out.assign((size_t)H1 * W1 * C, 0.f);
#pragma omp parallel for
    for (int p = 0; p < H1 * W1; p++) {
        const int ho = p / W1, wo = p % W1;
        float x[9];
        for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++) {
                const int h = 2 * ho - 1 + kh, m = 2 * wo - 1 + kw;
                x[kh * 3 + kw] = (h < 0 || h >= H || m < 0 || m >= MEL) ? 0.f : mel[(size_t)h * MEL + m];
            }
        for (int c = 0; c < C; c++) {
            float acc = 0;
            for (int k = 0; k < 9; k++) acc += x[k] * w[(size_t)c * 9 + k];
            out[(size_t)p * C + c] = silu(rbf(acc + b[c]));
        }
    }
}

int main(int argc, char** argv) {
    uint32_t rows, iters, seed;
    int rtp;
    std::string xclbin, model, melf, op;
    po::options_description desc("Cohere ASR subsampler convolutions test");
    desc.add_options()("help,h", "help")
        ("op", po::value<std::string>(&op)->default_value("stem"), "stem or dw")
        ("rows", po::value<uint32_t>(&rows)->default_value(3500), "input rows: mel frames (stem), rows of [32][256] (dw)")
        ("iters", po::value<uint32_t>(&iters)->default_value(5), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(1), "rng seed")
        ("model", po::value<std::string>(&model)->default_value(""), "model.safetensors: the checkpoint's weights (with --mel)")
        ("mel", po::value<std::string>(&melf)->default_value(""), "mel.npy [frames][128] (dump_goldens.py); --rows frames of it are used")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/subsample.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }
    const bool is_stem = op == "stem";
    if (!is_stem && op != "dw") { std::cerr << "unknown --op\n"; return 2; }

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randn = [&](size_t count, float scale) {
        std::vector<float> v(count);
        for (auto& x : v) x = rbf(scale * nd(rng));
        return v;
    };
    auto bits = [](const std::vector<float>& v) {
        std::vector<uint16_t> o(v.size());
        for (size_t i = 0; i < v.size(); i++) o[i] = f2bf(v[i]);
        return o;
    };
    // the convolutions: w0, b0 the stem; w1, b1 / w2, b2 the depthwise convs; pw, pb the first pointwise product
    std::vector<float> in, w0, b0, w1, b1, w2, b2, ref;
    uint32_t H = rows;
    if (!model.empty()) {
        cohere_asr_cpu::safetensors_file f(model);
        auto F = [&](const std::string& n) { return cohere_asr_cpu::to_f32(f.get("encoder.pre_encode." + n)); };
        w0 = F("conv.0.weight"), b0 = F("conv.0.bias"), w1 = F("conv.2.weight"), b1 = F("conv.2.bias"), w2 = F("conv.5.weight"), b2 = F("conv.5.bias");
        const npy m = npy::load(melf);
        if (m.shape.size() != 2 || m.shape[1] != MEL) { std::cerr << "--mel: expect [frames][128]\n"; return 2; }
        const uint32_t frames = std::min<uint32_t>(rows, (uint32_t)m.shape[0]);
        std::vector<float> mel(m.data.begin(), m.data.begin() + (size_t)frames * MEL);
        for (auto& v : mel) v = rbf(v);
        if (is_stem) {
            in = std::move(mel);
            H = frames;
        } else {   // the dw call's input: the stem, the first depthwise conv, the first pointwise product
            std::vector<float> a, d;
            stem(mel, frames, w0, b0, a);
            dw3x3s2(a, (frames + 1) / 2, MEL / 2, w1, b1, d);
            const auto pw = F("conv.3.weight"), pb = F("conv.3.bias");
            H = ((frames + 1) / 2 + 1) / 2;
            in.resize((size_t)H * DW_IN_PX * C);
#pragma omp parallel for
            for (size_t p = 0; p < (size_t)H * DW_IN_PX; p++)
                for (int n = 0; n < C; n++) {
                    float acc = 0;
                    for (int k = 0; k < C; k++) acc += d[p * C + k] * pw[(size_t)n * C + k];
                    in[p * C + n] = rbf(acc + pb[n]);
                }
        }
    } else {
        w0 = randn((size_t)C * 9, 0.3f), b0 = randn(C, 0.2f), w1 = randn((size_t)C * 9, 0.3f), b1 = randn(C, 0.2f);
        w2 = w1, b2 = b1;
        in = is_stem ? randn((size_t)H * MEL, 2.f) : randn((size_t)H * DW_IN_PX * C, 2.f);
        for (size_t i = 0; i < in.size(); i += 997) in[i] = (i / 997) % 2 ? -800.f : 300.f;   // outliers
    }
    if (H == 0) { std::cerr << "no rows\n"; return 2; }
    if (is_stem) {
        std::vector<float> a;
        stem(in, H, w0, b0, a);
        dw3x3s2(a, (H + 1) / 2, MEL / 2, w1, b1, ref);
    } else {
        std::vector<float> a(in.size());
#pragma omp parallel for
        for (size_t i = 0; i < in.size(); i++) a[i] = silu(in[i]);
        dw3x3s2(a, H, DW_IN_PX, w2, b2, ref);
    }
    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "rtp_subsample_2_0");
        if (rtp < 0) { std::cerr << "no rtp_subsample_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    call_t call;
    call.mode = is_stem ? STEM : DW;
    call.H = H;
    call.rtp_address = rtp;
    const uint32_t R = out_rows(call);
    std::printf("%s  %u input rows -> %u output rows x %d x 256  rtp %d  %s\n", op.c_str(), H, R, is_stem ? STEM_PX : DW_PX, rtp,
                model.empty() ? "random" : "checkpoint");
    if ((R + 7) / 8 > 250) { std::cerr << "too many rows for one call\n"; return 2; }

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app app = app_mgr->create_app();

    buffer<u16> bx = app.create_bo_buffer<u16>(in.size() + 64), by = app.create_bo_buffer<u16>(ref.size());
    buffer<u16> bw = app.create_bo_buffer<u16>((size_t)STEM_BLOCKS * BLOCK);
    std::fill(bx.data(), bx.data() + bx.size(), (u16)0);
    for (size_t i = 0; i < in.size(); i++) bx.data()[i] = f2bf(in[i]);
    if (is_stem) pack_stem(bw.data(), bits(w0).data(), bits(b0).data(), bits(w1).data(), bits(b1).data());
    else pack_dw(bw.data(), bits(w2).data(), bits(b2).data());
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
        if (!guarded_run(run, "cohere_asr subsample run.exe", 20000)) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (i < 2) {
            by.sync_from_device();
            if (i == 0) first.assign(by.data(), by.data() + by.size());
            else repeat_same = std::memcmp(first.data(), by.data(), by.size() * 2) == 0;
        }
    }
    by.sync_from_device();
    std::printf("NPU: min %.1f us  median %.1f us per call\n", *std::min_element(us.begin(), us.end()), median(us));
    const u16* y = by.data();
    const err_t e = compare([&](size_t i) { return (double)bf2f(y[i]); }, [&](size_t i) { return (double)ref[i]; }, ref.size());
    size_t exact = 0;
    for (size_t i = 0; i < ref.size(); i++) exact += f2bf(ref[i]) == y[i];
    std::printf("vs host reference: rel L2 %.3e  cosine %.7f  max abs %.3e  bit-exact %.2f%%  unwritten %zu\n", e.rel_l2, e.cosine, e.max_abs,
                100.0 * exact / (double)ref.size(), e.nan);
    if (!repeat_same) std::printf("two runs differ\n");
    const bool pass = repeat_same && e.rel_l2 < 2e-3 && e.nan == 0;
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
