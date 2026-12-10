// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano decoder row operations on the NPU (dec_rows.xclbin), one operation per run, random operands:
//   ./run.exe --op swiglu|qknorm|qnorm|resnorm|norm|attn_self|attn_cross|argmax [--B 16] [--keys 438] [--iters 20]
// The reference is the engine's host decoder arithmetic: every op output rounded to bf16, sums in fp32.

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
using namespace cohere_asr_dec_rows;

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu(float x) { return rbf(x * sigmoid(x)); }
static void rms_row(const float* x, int d, const float* w, float eps, float* y) {
    float s = 0;
    for (int i = 0; i < d; i++) s += x[i] * x[i];
    const float r = 1.0f / std::sqrt(s / (float)d + eps);
    for (int i = 0; i < d; i++) y[i] = rbf(rbf(x[i] * r) * w[i]);
}
static void rope(float* v, const float* cs, const float* sn) {   // tables of 64
    float t[HD];
    for (int i = 0; i < HD; i++) {
        const float rot = i < HD / 2 ? -v[i + HD / 2] : v[i - HD / 2];
        t[i] = rbf(rbf(v[i] * cs[i % (HD / 2)]) + rbf(rot * sn[i % (HD / 2)]));
    }
    std::memcpy(v, t, sizeof t);
}
// one head: m keys / values of stride rs
static void attend(const float* q, const float* k, const float* v, size_t rs, int m, float* o) {
    std::vector<float> s(m);
    float mx = -INFINITY, sum = 0;
    for (int j = 0; j < m; j++) {
        float acc = 0;
        for (int d = 0; d < HD; d++) acc += q[d] * k[(size_t)j * rs + d];
        s[j] = acc / std::sqrt((float)HD);
        mx = std::max(mx, s[j]);
    }
    for (int j = 0; j < m; j++) {
        const float e = std::exp(s[j] - mx);
        sum += e;
        s[j] = rbf(e);
    }
    for (int d = 0; d < HD; d++) {
        float acc = 0;
        for (int j = 0; j < m; j++) acc += s[j] * v[(size_t)j * rs + d];
        o[d] = rbf(acc / sum);
    }
}

int main(int argc, char** argv) {
    uint32_t B, iters, seed, keys;
    int rtp;
    std::string xclbin, op;
    po::options_description desc("Cohere ASR decoder row operations test");
    desc.add_options()("help,h", "help")
        ("op", po::value<std::string>(&op)->default_value("resnorm"), "swiglu, qknorm, qnorm, resnorm, norm, attn_self, attn_cross, argmax")
        ("B", po::value<uint32_t>(&B)->default_value(16), "rows (slots), at most 64 (attn: 16)")
        ("keys", po::value<uint32_t>(&keys)->default_value(438), "attn: keys that count per slot (slot r: keys - 3 r)")
        ("iters", po::value<uint32_t>(&iters)->default_value(20), "timed calls")
        ("seed", po::value<uint32_t>(&seed)->default_value(1), "rng seed")
        ("rtp", po::value<int>(&rtp)->default_value(-1), "RTP address (-1: rtp_addresses.txt next to the xclbin)")
        ("xclbin", po::value<std::string>(&xclbin)->default_value("build/xclbins/dec_rows.xclbin"), "xclbin");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    if (vm.count("help")) { std::cout << desc << "\n"; return 0; }
    if (B == 0 || B > MAX_B || (op.rfind("attn", 0) == 0 && B > MAX_ATTN_B)) { std::cerr << "B: 1 ... 64 (attn: 16)\n"; return 2; }
    if (rtp < 0) {
        const std::string f = xclbin.substr(0, xclbin.find_last_of('/') + 1) + "rtp_addresses.txt";
        rtp = rtp_address(f, "rtp_dec_rows_2_0");
        if (rtp < 0) { std::cerr << "no rtp_dec_rows_2_0 in " << f << ": pass --rtp\n"; return 2; }
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randn = [&](size_t count, float scale, float mean = 0.f) {
        std::vector<float> v(count);
        for (auto& x : v) x = rbf(mean + scale * nd(rng));
        return v;
    };

    xrt::device device(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &device, false);
    npu_app_manager* app_mgr = mgr.register_xclbin(xclbin);
    npu_app app = app_mgr->create_app();
    auto make = [&](size_t elems, u16 fill) {
        buffer<u16> b = app.create_bo_buffer<u16>(elems);
        std::fill(b.data(), b.data() + elems, fill);
        return b;
    };
    auto put = [](buffer<u16>& b, size_t at, const float* v, size_t n) {
        for (size_t i = 0; i < n; i++) b.data()[at + i] = f2bf(v[i]);
    };

    call_t c;
    c.B = B;
    c.rtp_address = rtp;
    // every test: in / out rows 4096 apart, the parts NaN-separated where the operation leaves room
    const uint32_t IP = 8192, OP = 4096;
    buffer<u16> bin = make((size_t)B * IP + 4096, 0x7FC0), bout = make((size_t)B * OP, 0x7FC0), p0 = make(4 * D + (size_t)B * D, 0), p1 = make(4 * D + B * HD, 0);
    const float UNSET = -7.0e37f;                              // marks the elements a call must not write (-ffast-math: no NaN tests)
    std::vector<float> ref((size_t)B * OP, UNSET);
    std::vector<int> ref_int(B, -1);
    double tol = 2e-3;

    if (op == "swiglu") {
        const bool sl = false;
        const int W = sl ? D : FF;
        const auto a = randn((size_t)B * W, 2.f), b = randn((size_t)B * W, 2.f);
        c.mode = GATE;
        c.in_pitch = IP, c.a_offset = 0, c.b_offset = W;
        c.out_pitch = OP, c.y_offset = 0;
        for (uint32_t r = 0; r < B; r++) {
            put(bin, (size_t)r * IP, &a[(size_t)r * W], W);
            put(bin, (size_t)r * IP + W, &b[(size_t)r * W], W);
            for (int i = 0; i < W; i++) ref[(size_t)r * OP + i] = sl ? silu(a[(size_t)r * W + i]) : rbf(silu(a[(size_t)r * W + i]) * b[(size_t)r * W + i]);
        }
    } else if (op == "qknorm" || op == "qnorm") {
        const bool q_only = op == "qnorm";
        const auto x = randn((size_t)B * 2 * D, 3.f), qw = randn(HD, 0.3f, 1.f), kw = randn(HD, 0.3f, 1.f);
        std::vector<float> tab((size_t)B * HD);
        for (uint32_t r = 0; r < B; r++)
            for (int i = 0; i < HD / 2; i++) {
                const float ang = (float)(7 * r + 3) / std::pow(10000.f, (float)(2 * i) / (float)HD);
                tab[(size_t)r * HD + i] = rbf(std::cos(ang)), tab[(size_t)r * HD + HD / 2 + i] = rbf(std::sin(ang));
            }
        c.mode = QKNORM;
        c.q_only = q_only;
        c.rope = !q_only;
        c.in_pitch = IP, c.a_offset = 0, c.b_offset = D;
        c.out_pitch = OP, c.y_offset = 0, c.y2_offset = 2 * D;
        put(p0, 0, qw.data(), HD);
        put(p0, HD, kw.data(), HD);
        put(p1, 0, tab.data(), tab.size());
        for (uint32_t r = 0; r < B; r++) {
            put(bin, (size_t)r * IP, &x[(size_t)r * 2 * D], 2 * D);
            const float* cs = &tab[(size_t)r * HD];
            for (int h = 0; h < 8; h++) {
                float t[HD];
                rms_row(&x[(size_t)r * 2 * D + h * HD], HD, qw.data(), c.eps, t);
                if (c.rope) rope(t, cs, cs + HD / 2);
                std::memcpy(&ref[(size_t)r * OP + h * HD], t, sizeof t);
            }
            for (int h = 0; h < 4 && !q_only; h++) {
                const float* kv = &x[(size_t)r * 2 * D + D + h * 2 * HD];
                float t[HD];
                rms_row(kv, HD, kw.data(), c.eps, t);
                rope(t, cs, cs + HD / 2);
                std::memcpy(&ref[(size_t)r * OP + 2 * D + h * 2 * HD], t, sizeof t);
                std::memcpy(&ref[(size_t)r * OP + 2 * D + h * 2 * HD + HD], kv + HD, sizeof t);
            }
        }
    } else if (op == "resnorm" || op == "norm") {
        const bool br = op == "resnorm";
        auto a = randn((size_t)B * D, 0.05f), b = randn((size_t)B * D, 0.02f);
        const auto w = randn(D, 0.3f, 1.f);
        for (uint32_t r = 1; r < B; r += 3)
            for (int i = 0; i < D; i++) a[(size_t)r * D + i] = rbf(a[(size_t)r * D + i] * 300.f);
        c.mode = RESNORM;
        c.has_branch = br, c.emit_x = br;
        c.in_pitch = IP, c.a_offset = 0, c.b_offset = 2048;
        c.out_pitch = OP, c.y_offset = 0, c.y2_offset = 2048;
        put(p0, 0, w.data(), D);
        for (uint32_t r = 0; r < B; r++) {
            put(bin, (size_t)r * IP, &a[(size_t)r * D], D);
            if (br) put(bin, (size_t)r * IP + 2048, &b[(size_t)r * D], D);
            std::vector<float> xp(D);
            for (int i = 0; i < D; i++) xp[i] = br ? rbf(a[(size_t)r * D + i] + b[(size_t)r * D + i]) : a[(size_t)r * D + i];
            if (br) std::memcpy(&ref[(size_t)r * OP], xp.data(), sizeof(float) * D);
            rms_row(xp.data(), D, w.data(), c.eps, &ref[(size_t)r * OP + (br ? 2048 : 0)]);
        }
    } else if (op == "attn_self" || op == "attn_cross") {
        const bool cross = op == "attn_cross";
        const uint32_t rows = (keys + 15) / 16 * 16;   // rows read per slot; the last `count` of them count (self) or the first (cross)
        if (rows > MAX_KEYS) { std::cerr << "at most 512 keys\n"; return 2; }
        const uint32_t KP = cross ? 2 * D : D, SP = rows * KP;
        buffer<u16> kv = make((size_t)B * SP + 4096, 0);
        const auto q = randn((size_t)B * D, 1.f);
        c.mode = ATTN;
        c.cross = cross;
        c.q_pitch = D;
        c.slot_pitch = SP, c.kv_pitch = KP, c.k_offset = 0, c.v_offset = cross ? D : 0;
        c.out_pitch = OP, c.y_offset = 0;
        put(p0, 0, q.data(), q.size());
        std::vector<float> all((size_t)B * rows * KP);
        for (auto& v : all) v = rbf(nd(rng));
        // correlate the keys with the query a little, so the weights spread over several keys
        for (uint32_t r = 0; r < B; r++) {
            const uint32_t count = keys > 3 * r ? keys - 3 * r : 1, first = cross ? 0 : rows - count;
            c.rows[r] = rows;
            ((int*)p1.data())[2 * r] = (int)first, ((int*)p1.data())[2 * r + 1] = (int)count;
            float* slot = &all[(size_t)r * rows * KP];
            for (uint32_t j = 0; j < rows; j++)
                for (int h = 0; h < 8; h++) {
                    float* k = cross ? slot + (size_t)j * KP + h * HD : slot + (size_t)j * KP + (h / 2) * 2 * HD;
                    if (cross || h % 2 == 0)
                        for (int d = 0; d < HD; d++) k[d] = rbf(0.3f * k[d] + 0.1f * q[(size_t)r * D + h * HD + d]);
                }
            for (int h = 0; h < 8; h++) {
                const float* k = cross ? slot + h * HD : slot + (h / 2) * 2 * HD;
                const float* v = cross ? slot + D + h * HD : slot + (h / 2) * 2 * HD + HD;
                attend(&q[(size_t)r * D + h * HD], k + (size_t)first * KP, v + (size_t)first * KP, KP, (int)count, &ref[(size_t)r * OP + h * HD]);
            }
        }
        put(kv, 0, all.data(), all.size());
        kv.sync_to_device();
        bin = kv;
        tol = 5e-3;
    } else if (op == "argmax") {
        auto lg = randn((size_t)B * VOCAB, 3.f);
        c.mode = ARGMAX;
        c.a_offset = 0, c.b_offset = B * 8192;
        c.out_pitch = OP, c.y_offset = 0;
        buffer<u16> l2 = make((size_t)2 * B * 8192, 0);
        for (uint32_t r = 0; r < B; r++) {
            const int want = (int)((r * 2731u + 17u) % VOCAB);
            float* row = &lg[(size_t)r * VOCAB];
            row[want] = 40.f;
            if (r % 3 == 0 && want + 700 < VOCAB) row[want + 700] = 40.f;   // an equal maximum later: the first one wins
            ref_int[r] = want;
            put(l2, (size_t)r * 8192, row, 8192);
            put(l2, (size_t)(B + r) * 8192, row + 8192, 8192);
        }
        l2.sync_to_device();
        bin = l2;
    } else {
        std::cerr << "unknown --op " << op << "\n";
        return 2;
    }
    bin.sync_to_device(), bout.sync_to_device(), p0.sync_to_device(), p1.sync_to_device();
    gen_seq(app.seq(), c);
    std::printf("%s  B %u  rtp %d\n", op.c_str(), B, rtp);

    std::vector<double> us;
    std::vector<u16> first;
    bool repeat_same = true;
    for (uint32_t i = 0; i < std::max(iters, 2u); i++) {
        xrt::run run = app.create_run(bout, bin, p0, p1);
        const auto t0 = std::chrono::steady_clock::now();
        if (!guarded_run(run, "cohere_asr dec_rows run.exe")) return 3;
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        if (i < 2) {
            bout.sync_from_device();
            if (i == 0) first.assign(bout.data(), bout.data() + bout.size());
            else repeat_same = std::memcmp(first.data(), bout.data(), bout.size() * 2) == 0;
        }
    }
    bout.sync_from_device();
    std::printf("NPU: min %.1f us  median %.1f us per call\n", *std::min_element(us.begin(), us.end()), median(us));
    bool pass = repeat_same;
    if (!repeat_same) std::printf("two runs differ\n");
    const u16* y = bout.data();
    if (op == "argmax") {
        int wrong = 0;
        for (uint32_t r = 0; r < B; r++) {
            int got;
            std::memcpy(&got, y + (size_t)r * OP, 4);
            if (got != ref_int[r]) wrong++, std::printf("  row %u: %d, expected %d\n", r, got, ref_int[r]);
        }
        std::printf("%d of %u indices wrong\n", wrong, B);
        pass = pass && wrong == 0;
    } else {
        double se = 0, sr = 0, mx = 0;
        size_t n = 0, exact = 0, unwritten = 0, stray = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            const bool expect = ref[i] != UNSET;
            if (!expect) { stray += y[i] != 0x7FC0; continue; }
            if (bf_is_nan(y[i])) { unwritten++; continue; }
            const double g = bf2f(y[i]), e = g - ref[i];
            se += e * e, sr += (double)ref[i] * ref[i], mx = std::max(mx, std::fabs(e));
            exact += f2bf(ref[i]) == y[i];
            n++;
        }
        const double rel = std::sqrt(se / std::max(sr, 1e-30));
        std::printf("vs host reference: rel L2 %.3e  max abs %.3e  bit-exact %.2f%%  unwritten %zu  written elsewhere %zu\n", rel, mx,
                    100.0 * exact / std::max<size_t>(n, 1), unwritten, stray);
        pass = pass && rel < tol && unwritten == 0 && stray == 0;
    }
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
