// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The feature extractor's NPU modes (melfe.xclbin) on a recording, against the engine's host features (cohere_asr_mel):
//   ./run.exe [--wav fleurs_fr.wav] [--seconds 35] [--iters 3]
// PRE runs on the NPU and is checked against the host's dithered, preemphasised samples. The STFT product (a gemm call in
// the engine) is emulated here on the NPU's PRE output with the device's number formats (x: bfp16 plus its rest, weights:
// bfp16 values of stft_weights(), bf16 output), then LOGMEL and NORM run on the NPU. The features are compared with the
// host's, and with a float64 LOGMEL + NORM of the same spectrum (the kernel's own error).

#include <boost/program_options.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "seq_gen.hpp"
#include "test_util.hpp"
#include "pack_bfp16.hpp"
#include "cohere_asr_mel.hpp"

namespace po = boost::program_options;
using namespace cohere_test;
using namespace cohere_asr_melfe;

namespace {

/// 16 kHz mono 16-bit PCM WAV -> floats (value / 32768)
std::vector<float> load_wav(const std::string& path, double offset_s, double seconds) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<char> d((std::istreambuf_iterator<char>(f)), {});
    auto u32 = [&](size_t i) { uint32_t v; std::memcpy(&v, d.data() + i, 4); return v; };
    auto u16 = [&](size_t i) { uint16_t v; std::memcpy(&v, d.data() + i, 2); return v; };
    if (d.size() < 12 || std::memcmp(d.data(), "RIFF", 4) || std::memcmp(d.data() + 8, "WAVE", 4)) throw std::runtime_error("not a WAV file");
    size_t i = 12, data = 0, bytes = 0;
    while (i + 8 <= d.size()) {
        const uint32_t len = u32(i + 4);
        if (!std::memcmp(d.data() + i, "fmt ", 4) && (u16(i + 8) != 1 || u16(i + 10) != 1 || u32(i + 12) != 16000 || u16(i + 22) != 16))
            throw std::runtime_error("want 16 kHz mono 16-bit PCM");
        if (!std::memcmp(d.data() + i, "data", 4)) {
            data = i + 8;
            bytes = std::min<size_t>(len, d.size() - data);
            break;
        }
        i += 8 + len + (len & 1);
    }
    const size_t total = bytes / 2, s0 = std::min(total, (size_t)(offset_s * 16000)), s1 = std::min(total, s0 + (size_t)(seconds * 16000));
    std::vector<float> x(s1 - s0);
    for (size_t k = 0; k < x.size(); k++) x[k] = (float)(int16_t)u16(data + 2 * (s0 + k)) / 32768.f;
    return x;
}

/// device values of bf16 v[0..7] as one bfp16 block
void bfp_block(const float* v, float* out) {
    uint16_t b[8];
    uint8_t e[9];
    for (int i = 0; i < 8; i++) b[i] = f2bf(v[i]);
    pack_bfp16::encode_block(e, b);
    for (int i = 0; i < 8; i++) out[i] = std::ldexp((float)(int8_t)e[1 + i], (int)e[0] - 133);
}

}  // namespace

int main(int argc, char** argv) {
    std::string wav, xclbin;
    double seconds, offset;
    uint32_t iters;
    int rtp;
    po::options_description desc("Cohere ASR feature extractor (NPU modes) test");
    desc.add_options()("help,h", "help")
        ("wav", po::value<std::string>(&wav)->required(), "16 kHz mono PCM16 WAV (e.g. one of the model repository's tests/audio clips)")
        ("offset", po::value<double>(&offset)->default_value(0), "start (s)")
        ("seconds", po::value<double>(&seconds)->default_value(35), "length (s)")
        ("iters", po::value<uint32_t>(&iters)->default_value(3), "timed calls of each mode")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/melfe.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    if (vm.count("help")) {
        std::cout << desc << "\n";
        return 0;
    }
    po::notify(vm);
    const std::vector<float> x = load_wav(wav, offset, seconds);
    const uint32_t n = (uint32_t)x.size(), T = n / HOP, U = units(T), TP = U * UNIT, B = pre_blocks(n);
    if (T < 2) { std::cerr << "too short\n"; return 2; }
    cohere_asr_mel mel;
    const auto t_ref = std::chrono::steady_clock::now();
    const std::vector<float> ref = mel.features(x.data(), n);
    std::printf("%u samples, %u frames; host features %.1f ms\n", n, T,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ref).count());
    const std::vector<float> noise = mel.noise(n);
    std::vector<float> xd(n), y(n);
    for (uint32_t i = 0; i < n; i++) xd[i] = x[i] + 1e-5f * noise[i];
    y[0] = xd[0];
    for (uint32_t i = 1; i < n; i++) y[i] = xd[i] - 0.97f * xd[i - 1];

    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "rtp_melfe_2_0");
        if (rtp < 0) { std::cerr << "no rtp_melfe_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app pre_app = app_mgr->create_app(), lm_app = app_mgr->create_app(), norm_app = app_mgr->create_app();
    std::vector<double> us[3];
    auto timed = [&](npu_app& app, int k, auto&&... bufs) {
        for (uint32_t i = 0; i < std::max(iters, 1u); i++) {
            xrt::run run = app.create_run(bufs...);
            const auto t0 = std::chrono::steady_clock::now();
            if (!guarded_run(run, "cohere_asr melfe run.exe", 20000)) return false;
            us[k].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        return true;
    };

    // PRE: samples and noise with a zero block before sample 0; ys with YPAD zero samples before sample 0
    constexpr uint32_t YPAD = 256;
    buffer<float> bs = pre_app.create_bo_buffer<float>((size_t)(B + 1) * L), bn = pre_app.create_bo_buffer<float>((size_t)(B + 1) * L);
    const size_t ys_words = YPAD + (size_t)(B + 1) * L + 2 * L;
    buffer<u16> bys = pre_app.create_bo_buffer<u16>(2 * ys_words);
    std::fill(bs.data(), bs.data() + bs.size(), 0.f);
    std::fill(bn.data(), bn.data() + bn.size(), 0.f);
    for (uint32_t i = 0; i < n; i++) bs.data()[L + i] = x[i], bn.data()[L + i] = noise[i];
    for (size_t i = (size_t)L + n; i < bs.size(); i++) bs.data()[i] = std::nanf(""), bn.data()[i] = std::nanf("");   // past n: ignored
    std::fill(bys.data(), bys.data() + bys.size(), (u16)0x7FC0);
    std::fill(bys.data(), bys.data() + 2 * YPAD, (u16)0);
    bs.sync_to_device();
    bn.sync_to_device();
    bys.sync_to_device();
    call_t pc;
    pc.mode = MODE_PRE;
    pc.rtp_address = rtp;
    pc.n = n;
    pc.s_offset = L;
    pc.y_offset = 2 * YPAD;
    gen_seq(pre_app.seq(), pc);
    if (!timed(pre_app, 0, bys, bs, bn)) return 3;
    bys.sync_from_device();
    const u16* ys = bys.data() + 2 * YPAD;
    size_t pair_exact = 0, tail_bad = 0, head_bad = 0;
    double e2 = 0, r2 = 0;
    for (uint32_t i = 0; i < n; i++) {
        const u16 hi = f2bf(y[i]), lo = f2bf(y[i] - bf2f(hi));
        pair_exact += ys[2 * i] == hi && ys[2 * i + 1] == lo;
        const double v = (double)bf2f(ys[2 * i]) + bf2f(ys[2 * i + 1]);
        e2 += (v - y[i]) * (v - y[i]);
        r2 += (double)y[i] * y[i];
    }
    for (size_t i = 2 * (size_t)n; i < 2 * (size_t)(B + 1) * L; i++) tail_bad += ys[i] != 0;
    for (size_t i = 0; i < 2 * YPAD; i++) head_bad += bys.data()[i] != 0;
    std::printf("PRE: (hi, lo) pairs as the host's %.3f%%  rel L2 of hi + lo %.3e  nonzero past n %zu  pad touched %zu\n", 100.0 * pair_exact / n,
                std::sqrt(e2 / r2), tail_bad, head_bad);
    bool ok = std::sqrt(e2 / r2) < 1e-5 && tail_bad == 0 && head_bad == 0;   // y keeps 16 bits: 2^-17 relative

    // the STFT product, emulated: x_eff = bfp16(x) + bfp16(x - bfp16(x)), weights' bfp16 values, bf16 output
    auto quantize = [](const float* W, uint32_t N, uint32_t K) {
        std::vector<float> q((size_t)N * K);
        for (size_t i = 0; i < (size_t)N * K; i += 8) bfp_block(W + i, q.data() + i);
        return q;
    };
    const uint32_t KS = 2 * STFT_K;
    const std::vector<float> W = stft_weights(mel.window().data(), quantize), Wq = quantize(W.data(), SPEC_N, KS);
    buffer<u16> bspec = lm_app.create_bo_buffer<u16>((size_t)TP * SPEC_N);
    std::fill(bspec.data(), bspec.data() + bspec.size(), (u16)0x7FC0);   // rows past T: NaN, must not reach the sums
#pragma omp parallel for schedule(dynamic, 8)
    for (uint32_t t = 0; t < T; t++) {
        float xr[2 * STFT_K], q1[2 * STFT_K], rest[2 * STFT_K], q2[2 * STFT_K];
        const long s0 = (long)t * HOP - (long)(N_FFT / 2) + (long)STFT_OFF;   // >= -YPAD
        for (uint32_t k = 0; k < KS; k++) xr[k] = bf2f(ys[2 * s0 + k]);
        for (uint32_t k = 0; k < KS; k += 8) bfp_block(xr + k, q1 + k);
        for (uint32_t k = 0; k < KS; k++) rest[k] = xr[k] - q1[k];
        for (uint32_t k = 0; k < KS; k += 8) bfp_block(rest + k, q2 + k);
        for (uint32_t c = 0; c < SPEC_N; c++) {
            double s = 0;
            const float* w = Wq.data() + (size_t)c * KS;
            for (uint32_t k = 0; k < KS; k++) s += ((double)q1[k] + q2[k]) * w[k];
            bspec.data()[(size_t)t * SPEC_N + c] = f2bf((float)s);
        }
    }
    bspec.sync_to_device();

    // LOGMEL, NORM
    buffer<int32_t> bfb = lm_app.create_bo_buffer<int32_t>(FB_WORDS);
    pack_filterbank(bfb.data(), mel.filters().data());
    bfb.sync_to_device();
    const size_t sums = (size_t)TP * MELS;
    buffer<float> blm = lm_app.create_bo_buffer<float>(sums + 8 * BLK_WORDS);
    std::fill(blm.data(), blm.data() + blm.size(), std::nanf(""));
    blm.sync_to_device();
    call_t lc;
    lc.mode = MODE_LOGMEL;
    lc.rtp_address = rtp;
    lc.T = T;
    lc.spec_offset = 0, lc.lm_offset = 0, lc.sums_offset = sums;
    gen_seq(lm_app.seq(), lc);
    if (!timed(lm_app, 1, blm, bspec, bfb)) return 3;
    constexpr uint32_t FPAD = 4;   // features: FPAD rows before frame 0, as the chain's MEL_PAD; NaN around
    buffer<u16> bf = norm_app.create_bo_buffer<u16>((size_t)(FPAD + TP + 4) * MELS);
    std::fill(bf.data(), bf.data() + bf.size(), (u16)0x7FC0);
    bf.sync_to_device();
    call_t nc = lc;
    nc.mode = MODE_NORM;
    nc.f_offset = FPAD * MELS;
    gen_seq(norm_app.seq(), nc);
    if (!timed(norm_app, 2, bf, blm, blm)) return 3;
    bf.sync_from_device();
    blm.sync_from_device();

    // float64 LOGMEL + NORM of the same spectrum
    const auto& F = mel.filters();
    std::vector<double> lm64((size_t)T * MELS);
#pragma omp parallel for
    for (uint32_t t = 0; t < T; t++) {
        const u16* r = bspec.data() + (size_t)t * SPEC_N;
        double p[BINS];
        for (uint32_t b = 0; b < BINS; b++) {
            const uint32_t ri = b < 256 ? b : 256, ii = 256 + b;
            const double re = (double)bf2f(r[ri]) + bf2f(r[512 + ri]);
            const double im = b == 0 || b == 256 ? 0.0 : (double)bf2f(r[ii]) + bf2f(r[512 + ii]);
            p[b] = re * re + im * im;
        }
        for (uint32_t m = 0; m < MELS; m++) {
            double s = 0;
            for (uint32_t b = 0; b < BINS; b++) s += (double)F[(size_t)m * BINS + b] * p[b];
            lm64[(size_t)t * MELS + m] = std::log(s + std::ldexp(1.0, -24));
        }
    }
    std::vector<float> f64((size_t)T * MELS);
    for (uint32_t m = 0; m < MELS; m++) {
        double s = 0, q = 0;
        for (uint32_t t = 0; t < T; t++) s += lm64[(size_t)t * MELS + m];
        const double mu = s / T;
        for (uint32_t t = 0; t < T; t++) q += (lm64[(size_t)t * MELS + m] - mu) * (lm64[(size_t)t * MELS + m] - mu);
        const double sd = std::sqrt(q / (T - 1));
        for (uint32_t t = 0; t < T; t++) f64[(size_t)t * MELS + m] = (float)((lm64[(size_t)t * MELS + m] - mu) / (sd + 1e-5));
    }
    const double shift = 24 * std::log(2.0);   // LOGMEL writes log(mel + 2^-24) + 24 ln 2
    const err_t elm = compare([&](size_t i) { return (double)blm.data()[i] - shift; }, [&](size_t i) { return lm64[i]; }, lm64.size());
    std::printf("LOGMEL log-mel vs float64 of the same spectrum: rel L2 %.3e  max abs %.3e  unwritten %zu\n", elm.rel_l2, elm.max_abs, elm.nan);
    if (std::getenv("MELFE_DEBUG")) {   // the worst log-mel values
        int shown = 0;
        std::map<long, int> hist;
        for (size_t i = 0; i < lm64.size(); i++) {
            const double d = blm.data()[i] - shift - lm64[i];
            hist[std::lround(d / 0.05)]++;
            if (std::fabs(d) > 0.1 && shown < 12) {
                std::printf("  t %zu m %zu: mel %.6e  log %.6f  npu %.6f  diff %.6f\n", i / MELS, i % MELS, std::exp(lm64[i]), lm64[i], blm.data()[i], d);
                shown++;
            }
        }
        for (auto& [k, c] : hist) std::printf("  diff ~%.2f: %d\n", k * 0.05, c);
    }
    const u16* fo = bf.data() + FPAD * MELS;
    const err_t ek = compare([&](size_t i) { return (double)bf2f(fo[i]); }, [&](size_t i) { return (double)f64[i]; }, f64.size());
    const err_t eh = compare([&](size_t i) { return (double)bf2f(fo[i]); }, [&](size_t i) { return (double)ref[i]; }, ref.size());
    const err_t e16 = compare([&](size_t i) { return (double)rbf(ref[i]); }, [&](size_t i) { return (double)ref[i]; }, ref.size());
    size_t tail = 0, outside = 0;
    for (size_t i = (size_t)T * MELS; i < (size_t)TP * MELS; i++) tail += fo[i] != 0;
    for (size_t i = 0; i < bf.size(); i++)
        if (i < FPAD * MELS || i >= (FPAD + TP) * MELS) outside += bf.data()[i] != 0x7FC0;
    std::printf("features vs float64 of the same spectrum: rel L2 %.3e  max abs %.3e  (the kernels' error)\n", ek.rel_l2, ek.max_abs);
    std::printf("features vs the host's: rel L2 %.3e  cosine %.7f  max abs %.3e  unwritten %zu  (bf16 of the host's: %.3e)\n", eh.rel_l2,
                eh.cosine, eh.max_abs, eh.nan, e16.rel_l2);
    // in digital silence the host's own fp32 log-mel (-16.6, its ulp 2e-6, against a bin's spread of ~1e-4) is the larger error
    const err_t hf = compare([&](size_t i) { return (double)ref[i]; }, [&](size_t i) { return (double)f64[i]; }, ref.size());
    std::printf("(the host's features vs float64 of the same spectrum: rel L2 %.3e)\n", hf.rel_l2);
    std::printf("rows past T not zero: %zu values; written outside the rows: %zu\n", tail, outside);
    ok &= elm.rel_l2 < 1e-4 && ek.rel_l2 < 3e-3 && eh.rel_l2 < std::max(4e-3, 1.5 * hf.rel_l2) && eh.nan == 0 && tail == 0 && outside == 0;
    const char* names[3] = {"PRE", "LOGMEL", "NORM"};
    for (int k = 0; k < 3; k++)
        std::printf("%-6s min %.1f us  median %.1f us\n", names[k], *std::min_element(us[k].begin(), us[k].end()), median(us[k]));
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
