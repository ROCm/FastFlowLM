// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano encoder attention on the NPU: 8 heads x 96, bidirectional, n <= 512 tokens per round.
//   ./run.exe [--n 438] [--iters 20] [--mode 0] [--layout 0|1] [--refs DIR]
// Inputs: random correlated q / k (--mode 0), q = 0 (1: uniform weights, o = mean of v), every v row equal (2: o = that
// row), or the encoder's own q / k / v from --refs (q.npy, k.npy, v.npy [n][768] after the QK norm and RoPE, as
// ../tools/dump_refs.py writes them). The reference is the engine's host attention (cohere_asr_encoder.cpp, PyTorch's CPU
// flash kernel for bf16): fp32 scores, exp(s - max) rounded to bf16 for the product with v, fp32 sums.
// --layout 1 reads q, k, v from one [n][2304] buffer (the engine's [q | k | v] rows) instead of three [n][768] buffers.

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
using namespace cohere_asr_attn;

// o [n][D]; head h of q scored against head perm[h] of k / v
static void reference(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, int n,
                      std::vector<float>& o, const int* perm = nullptr) {
    const float scale = 1.0f / std::sqrt((float)DH);
    o.assign((size_t)n * D, 0.f);
#pragma omp parallel for collapse(2)
    for (int h = 0; h < HEADS; h++)
        for (int t = 0; t < n; t++) {
            const int hk = perm ? perm[h] : h;
            std::vector<float> s(n);
            const float* qp = &q[(size_t)t * D + h * DH];
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) {
                const float* kp = &k[(size_t)j * D + hk * DH];
                float acc = 0;
                for (int d = 0; d < DH; d++) acc += qp[d] * kp[d];
                s[j] = acc * scale;
                mx = std::max(mx, s[j]);
            }
            float sum = 0;
            for (int j = 0; j < n; j++) {
                const float e = std::exp(s[j] - mx);
                sum += e;
                s[j] = rbf(e);
            }
            float acc[DH] = {};
            for (int j = 0; j < n; j++) {
                const float* vp = &v[(size_t)j * D + hk * DH];
                for (int d = 0; d < DH; d++) acc[d] += s[j] * vp[d];
            }
            for (int d = 0; d < DH; d++) o[(size_t)t * D + h * DH + d] = rbf(acc[d] / sum);
        }
}

int main(int argc, char** argv) {
    uint32_t n, iters, seed, mode, layout;
    int rtp;
    std::string xclbin, refs;
    po::options_description desc("Cohere ASR encoder attention test");
    desc.add_options()("help,h", "help")
        ("n", po::value<uint32_t>(&n)->default_value(438), "tokens")
        ("iters", po::value<uint32_t>(&iters)->default_value(20), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(32), "rng seed")
        ("mode", po::value<uint32_t>(&mode)->default_value(0), "0 random, 1 q = 0 (uniform weights), 2 constant v")
        ("layout", po::value<uint32_t>(&layout)->default_value(0), "0: q, k, v [n][768] each; 1: one [n][2304] buffer of [q | k | v] rows")
        ("refs", po::value<std::string>(&refs)->default_value(""), "folder with q.npy, k.npy, v.npy [n][768] (overrides --n, --mode)")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "L RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/attn.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }

    std::vector<float> qf, kf, vf;
    if (!refs.empty()) {
        npy a = npy::load(refs + "/q.npy"), b = npy::load(refs + "/k.npy"), c = npy::load(refs + "/v.npy");
        if (a.shape.size() != 2 || a.shape[1] != D || b.shape != a.shape || c.shape != a.shape) { std::cerr << "refs: expect [n][768]\n"; return 2; }
        n = (uint32_t)a.shape[0];
        qf = std::move(a.data), kf = std::move(b.data), vf = std::move(c.data);
        mode = 0;
    } else {
        // correlated q / k: independent rows would put all of the softmax mass on one key, which passes however keys are addressed
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        qf.resize((size_t)n * D), kf.resize((size_t)n * D), vf.resize((size_t)n * D);
        std::vector<float> base(D);
        for (auto& b : base) b = nd(rng);
        for (uint32_t t = 0; t < n; t++)
            for (int d = 0; d < D; d++) {
                const size_t i = (size_t)t * D + d;
                qf[i] = mode == 1 ? 0.f : rbf(0.7f * base[d] + 0.7f * nd(rng));
                kf[i] = rbf(0.7f * base[d] + 0.7f * nd(rng));
                vf[i] = rbf(mode == 2 && t > 0 ? vf[d] : nd(rng));
            }
    }
    if (n == 0 || n > 31 * ROUND_ROWS) { std::cerr << "unsupported n\n"; return 2; }
    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "L_attn_core_2_0");
        if (rtp < 0) { std::cerr << "no L_attn_core_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    const uint32_t L = padded_rows(n);
    std::printf("n %u (queries padded to %u)  heads %d x %d  layout %u  rtp %d  %s\n", n, L, HEADS, DH, layout, rtp,
                refs.empty() ? (mode == 0 ? "random" : mode == 1 ? "q = 0" : "constant v") : refs.c_str());

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* attn_mgr = mgr.register_xclbin(xclbin);
    npu_app app = attn_mgr->create_app();

    call_t call;
    call.n = n;
    call.rtp_address = rtp;
    const uint32_t pitch = layout ? 3 * D : D;
    buffer<u16> bo = app.create_bo_buffer<u16>((size_t)L * D);
    buffer<u16> bq = app.create_bo_buffer<u16>((size_t)L * pitch);
    buffer<u16> bk = app.create_bo_buffer<u16>((size_t)L * D), bv = app.create_bo_buffer<u16>((size_t)L * D);
    std::memset(bq.data(), 0, bq.size() * 2);
    std::memset(bk.data(), 0, bk.size() * 2);
    std::memset(bv.data(), 0, bv.size() * 2);
    u16 *pk = layout ? bq.data() + D : bk.data(), *pv = layout ? bq.data() + 2 * D : bv.data();
    if (layout) {
        call.q.pitch = call.k.pitch = call.v.pitch = pitch;
        call.k.offset = D;
        call.v.offset = 2 * D;
    }
    for (uint32_t t = 0; t < n; t++)
        for (int d = 0; d < D; d++) {
            bq.data()[(size_t)t * pitch + d] = f2bf(qf[(size_t)t * D + d]);
            pk[(size_t)t * pitch + d] = f2bf(kf[(size_t)t * D + d]);
            pv[(size_t)t * pitch + d] = f2bf(vf[(size_t)t * D + d]);
        }
    std::fill(bo.data(), bo.data() + bo.size(), (u16)0x7FC0);   // NaN: shows rows never written
    bq.sync_to_device();
    bk.sync_to_device();
    bv.sync_to_device();
    bo.sync_to_device();
    gen_attn_seq(app.seq(), call);

    std::vector<double> us;
    std::vector<u16> first;
    bool repeat_same = true;
    for (uint32_t i = 0; i < std::max(iters, 2u); i++) {
        xrt::run run = layout ? app.create_run(bo, bq, bq, bq) : app.create_run(bo, bq, bk, bv);
        const auto t0 = std::chrono::steady_clock::now();
        if (!guarded_run(run, "cohere_asr attention run.exe")) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (i < 2) {
            bo.sync_from_device();
            if (i == 0) first.assign(bo.data(), bo.data() + (size_t)n * D);
            else repeat_same = std::memcmp(first.data(), bo.data(), (size_t)n * D * 2) == 0;
        }
    }
    bo.sync_from_device();
    std::printf("NPU: min %.1f us  median %.1f us per call (8 heads)\n", *std::min_element(us.begin(), us.end()), median(us));

    std::vector<float> ref, imposter;
    reference(qf, kf, vf, n, ref);
    const int rot[HEADS] = {1, 2, 3, 4, 5, 6, 7, 0};
    reference(qf, kf, vf, n, imposter, rot);

    bool pass = repeat_same;
    if (!repeat_same) std::printf("two runs differ\n");
    const u16* o = bo.data();
    for (int h = 0; h < HEADS; h++) {
        auto got = [&](size_t i) { return (double)bf2f(o[(i / DH) * D + h * DH + i % DH]); };
        const err_t e = compare(got, [&](size_t i) { return (double)ref[(i / DH) * D + h * DH + i % DH]; }, (size_t)n * DH);
        const err_t c = compare(got, [&](size_t i) { return (double)imposter[(i / DH) * D + h * DH + i % DH]; }, (size_t)n * DH);
        std::printf("  head %d  rel L2 %.3e  cosine %.6f  max abs %.3e  (next head's k, v: rel L2 %.2e)  unwritten %zu\n", h, e.rel_l2,
                    e.cosine, e.max_abs, c.rel_l2, e.nan);
        // the cores multiply block float (8 values share an exponent, 7 mantissa bits): a few percent on random operands
        if (!(e.rel_l2 < 0.06) || e.nan) pass = false;
        if (mode == 0 && refs.empty() && !(c.rel_l2 > 10 * e.rel_l2)) pass = false;
    }
    const err_t all = compare([&](size_t i) { return (double)bf2f(o[i]); }, [&](size_t i) { return (double)ref[i]; }, (size_t)n * D);
    std::printf("all heads: rel L2 %.3e  cosine %.6f  max abs %.3e\n", all.rel_l2, all.cosine, all.max_abs);
    if (!refs.empty() && std::ifstream(refs + "/attn_o.npy").good()) {   // transformers' own attention output
        const npy g = npy::load(refs + "/attn_o.npy");
        const err_t eg = compare([&](size_t i) { return (double)bf2f(o[i]); }, [&](size_t i) { return (double)g.data[i]; }, (size_t)n * D);
        const err_t er = compare([&](size_t i) { return (double)ref[i]; }, [&](size_t i) { return (double)g.data[i]; }, (size_t)n * D);
        std::printf("against attn_o.npy: NPU rel L2 %.3e cosine %.6f; host reference rel L2 %.3e\n", eg.rel_l2, eg.cosine, er.rel_l2);
    }
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
