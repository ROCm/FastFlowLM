// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The boundary head's norm on the NPU (bnorm.xclbin): x' = rbf(a + b), xn = GroupNorm(x') over all F frames.
//   ./run.exe [--frames 3500] [--phases 1|2|4|8] [--zero 2] [--iters 5]
// Random a, b (a with an offset and spread per channel, as the head's activations), norm weight and bias; the reference
// is the engine's host code (cohere_asr_align_heads.cpp): bf16 statistics, every op output rounded.

#include <boost/program_options.hpp>
#include <iostream>
#include <random>
#include <omp.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "seq_gen.hpp"
#include "test_util.hpp"

namespace po = boost::program_options;
using namespace cohere_test;
using namespace cohere_asr_bnorm;

int main(int argc, char** argv) {
    uint32_t F, iters, seed, phases, zero;
    int rtp;
    std::string xclbin;
    po::options_description desc("Cohere ASR boundary-head norm test");
    desc.add_options()("help,h", "help")
        ("frames", po::value<uint32_t>(&F)->default_value(3500), "frames")
        ("phases", po::value<uint32_t>(&phases)->default_value(1), "xn's phases (a dilated conv's input)")
        ("zero", po::value<uint32_t>(&zero)->default_value(2), "zero blocks after the frames in xn")
        ("iters", po::value<uint32_t>(&iters)->default_value(5), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(1), "rng seed")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/bnorm.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) {
        std::cout << desc << "\n";
        return 0;
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> a((size_t)F * C), b((size_t)F * C), w(C), bias(C);
    std::vector<float> off(C), sc(C);
    for (uint32_t c = 0; c < C; c++) off[c] = rbf(0.3f * nd(rng)), sc[c] = rbf(0.5f + std::fabs(nd(rng)));
    for (size_t i = 0; i < a.size(); i++) {
        const uint32_t c = i % C;
        a[i] = rbf(off[c] + sc[c] * nd(rng));
        b[i] = rbf(0.3f * nd(rng));
    }
    for (uint32_t c = 0; c < C; c++) w[c] = rbf(1.0f + 0.2f * nd(rng)), bias[c] = rbf(0.1f * nd(rng));

    // the host reference (align_heads' boundary_from_input)
    const float eps = 1e-5f;
    std::vector<float> x(a.size()), xn(a.size());
    for (size_t i = 0; i < a.size(); i++) x[i] = rbf(a[i] + b[i]);
    const size_t count = x.size();
    double s = 0;
    for (size_t i = 0; i < count; i++) s += x[i];
    const float mean = rbf(rbf((float)s) / (float)count);
    double q = 0;
    for (size_t i = 0; i < count; i++) {
        const float d = rbf(x[i] - mean);
        q += rbf(d * d);
    }
    const float var = rbf(rbf((float)q) / (float)count);
    const float den = rbf(std::sqrt(rbf(var + eps)));
    for (size_t i = 0; i < count; i++) {
        const uint32_t c = i % C;
        xn[i] = rbf(rbf(rbf(rbf(x[i] - mean) / den) * w[c]) + bias[c]);
    }
    std::printf("frames %u: mean %g var %g den %g\n", F, mean, var, den);

    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "rtp_bnorm_2_0");
        if (rtp < 0) { std::cerr << "no rtp_bnorm_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    // a and b in one buffer as the engine has them ([x | t] rows of 512), x' and xn apart in the output buffer
    const uint32_t FP = blocks(F) * BLK;
    call_t call;
    call.F = F;
    call.rtp_address = rtp;
    call.a_offset = 0, call.a_pitch = 2 * C;
    call.b_offset = C, call.b_pitch = 2 * C;
    call.x_offset = 0, call.x_pitch = 2 * C;
    const uint32_t PAD = 2, PP = PAD + (FP + zero * BLK) / phases + 2;   // phase rows: zero pad, frames, zero pad
    call.n_offset = FP * 2 * C + PAD * C;
    call.phases = phases, call.phase_pitch = PP;
    call.zero_blocks = zero;
    call.eps = eps;

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app app = app_mgr->create_app();
    buffer<u16> bin = app.create_bo_buffer<u16>((size_t)FP * 2 * C), bout = app.create_bo_buffer<u16>((size_t)FP * 2 * C + (size_t)phases * PP * C + 64);
    buffer<u16> bw = app.create_bo_buffer<u16>(W_SLOTS);
    std::fill(bin.data(), bin.data() + bin.size(), (u16)0x7FC0);   // NaN rows past F: must be ignored
    for (uint32_t t = 0; t < F; t++)
        for (uint32_t c = 0; c < C; c++) {
            bin.data()[(size_t)t * 2 * C + c] = f2bf(a[(size_t)t * C + c]);
            bin.data()[(size_t)t * 2 * C + C + c] = f2bf(b[(size_t)t * C + c]);
        }
    std::vector<u16> wb(C), bb(C);
    for (uint32_t c = 0; c < C; c++) wb[c] = f2bf(w[c]), bb[c] = f2bf(bias[c]);
    pack(bw.data(), wb.data(), bb.data());
    std::fill(bout.data(), bout.data() + bout.size(), (u16)0x7FC0);
    bin.sync_to_device();
    bw.sync_to_device();
    bout.sync_to_device();
    gen_seq(app.seq(), call);

    std::vector<double> us;
    std::vector<u16> first;
    bool repeat_same = true;
    for (uint32_t i = 0; i < std::max(iters, 2u); i++) {
        xrt::run run = app.create_run(bout, bin, bin, bw);
        const auto t0 = std::chrono::steady_clock::now();
        if (!guarded_run(run, "cohere_asr bnorm run.exe", 20000)) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (i < 2) {
            bout.sync_from_device();
            if (i == 0) first.assign(bout.data(), bout.data() + bout.size());
            else repeat_same = std::memcmp(first.data(), bout.data(), bout.size() * 2) == 0;
        }
    }
    bout.sync_from_device();
    std::printf("NPU: min %.1f us  median %.1f us per call\n", *std::min_element(us.begin(), us.end()), median(us));
    const u16* y = bout.data();
    auto check = [&](const char* name, auto at, const std::vector<float>& ref) {
        const err_t e = compare([&](size_t i) { return (double)bf2f(at(i)); }, [&](size_t i) { return (double)ref[i]; }, ref.size());
        size_t exact = 0;
        for (size_t i = 0; i < ref.size(); i++) exact += f2bf(ref[i]) == at(i);
        std::printf("%-3s vs host reference: rel L2 %.3e  cosine %.7f  max abs %.3e  bit-exact %.2f%%  unwritten %zu\n", name, e.rel_l2, e.cosine,
                    e.max_abs, 100.0 * exact / (double)ref.size(), e.nan);
        return e.rel_l2 < 2e-3 && e.nan == 0;
    };
    bool ok = check("x'", [&](size_t i) { return y[(i / C) * 2 * C + i % C]; }, x);
    auto at_n = [&](size_t t) { return call.n_offset + ((t % phases) * PP + t / phases) * C; };
    ok &= check("xn", [&](size_t i) { return y[at_n(i / C) + i % C]; }, xn);
    size_t tail = 0, written = 0;   // rows past F up to the block and the zero blocks: zeros; nothing else written
    for (uint32_t t = F; t < FP + zero * BLK; t++)
        for (uint32_t c = 0; c < C; c++) tail += (t < FP && y[(size_t)t * 2 * C + c] != 0) || y[at_n(t) + c] != 0;
    for (size_t i = (size_t)FP * 2 * C; i < bout.size(); i++) written += y[i] != 0x7FC0;
    if (tail) std::printf("%zu values past F not zero\n", tail);
    if (written != (size_t)(FP + zero * BLK) * C) std::printf("xn region: %zu values written, %zu expected\n", written, (size_t)(FP + zero * BLK) * C);
    ok &= written == (size_t)(FP + zero * BLK) * C;
    if (!repeat_same) std::printf("two runs differ\n");
    const bool pass = ok && repeat_same && tail == 0;
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
