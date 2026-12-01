// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// The 8-token lm_head (FLM_Xclbin/Inkling2/lm_head8) as a GUEST in the verify overlay's hardware context (warm switches,
// decode_switches/build.sh with VERIFY=1): one window = cold_dec, dec_then_lmh, the lm_head8 run, lmh_then_dec.
// Random Q8_0 weights, 8 random x rows, logits vs an fp64 reference, and the window time.
//   i2lmh8win verify.xclbin inkling2_verify.switches [iters] [rpb]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "../inkling2_launch.hpp"

#ifndef LMH_D
#define LMH_D 2304
#endif
#ifndef LMH_VOCAB
#define LMH_VOCAB 201024
#endif
static constexpr int D = LMH_D, COLS = 8, M_PER_ROUND = 1024, ROUNDS = (LMH_VOCAB + 1023) / 1024, ROWS = ROUNDS * 1024;
static constexpr int KB = D / 256, BLK = 8704, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = 8;
static constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72;
static constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

static float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

static void bfp_enc8(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t sg = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = sg >> sh;
        const int32_t rem = sg - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}
static void bfp_dec8(float* d, const uint8_t* b) {
    for (int i = 0; i < 8; i++) d[i] = (float)std::ldexp((double)(int8_t)b[1 + i], (int)b[0] - 133);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s verify.xclbin switches [iters] [rpb]\n", argv[0]); return 2; }
    const int iters = argc > 3 ? std::atoi(argv[3]) : 3, rpb = argc > 4 ? std::max(1, std::atoi(argv[4])) : 1;
    std::mt19937_64 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    // weights: q[row][k], scale[row][k / 32]
    std::vector<int8_t> q((size_t)ROWS * D);
    std::vector<uint16_t> sc((size_t)ROWS * (D / 32));
    for (auto& v : q) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : sc) v = f2bf(0.0005f * (1 + (rng() % 1000) / 1000.0f));
    std::vector<float> x((size_t)TOK * D);
    for (auto& v : x) v = nd(rng);

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin(argv[1]);
    npu_app app = am->create_app();
    const size_t wbytes = (size_t)ROUNDS * COLS * COL_BYTES;
    buffer<uint8_t> wb = app.create_bo_buffer<uint8_t>(wbytes);
    buffer<uint16_t> y = app.create_bo_buffer<uint16_t>((size_t)ROUNDS * 8192);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(2 * XT);
    memset(y.data(), 0xFF, y.size() * 2);
    // x tiles: [hi: D/8][lo: D/8], each tile [token 8][9 B]
    std::vector<float> xe((size_t)TOK * D);   // the decoded hi + lo x
    for (int kt = 0; kt < D / 8; kt++)
        for (int t = 0; t < TOK; t++) {
            uint16_t b[8];
            float dh[8], dl[8];
            const float* xs = &x[(size_t)t * D + 8 * kt];
            for (int i = 0; i < 8; i++) b[i] = f2bf(xs[i]);
            bfp_enc8(xb.data() + (size_t)kt * 72 + t * 9, b);
            bfp_dec8(dh, xb.data() + (size_t)kt * 72 + t * 9);
            for (int i = 0; i < 8; i++) b[i] = f2bf(xs[i] - dh[i]);
            bfp_enc8(xb.data() + XT + (size_t)kt * 72 + t * 9, b);
            bfp_dec8(dl, xb.data() + XT + (size_t)kt * 72 + t * 9);
            for (int i = 0; i < 8; i++) xe[(size_t)t * D + 8 * kt + i] = dh[i] + dl[i];
        }
    // weights: per round, per column: stream a (cores 0, 1), stream b (cores 2, 3); each k block holds its two cores
    {
        uint8_t* d = wb.data();
        for (int r = 0; r < ROUNDS; r++)
            for (int col = 0; col < COLS; col++)
                for (int half = 0; half < 2; half++)
                    for (int c = 0; c < KB; c++)
                        for (int i = 0; i < 2; i++, d += BLK) {
                            const int row0 = r * M_PER_ROUND + col * 128 + (2 * half + i) * 32;
                            uint16_t* s = (uint16_t*)d;
                            int8_t* qd = (int8_t*)(d + 512);
                            for (int g = 0; g < 8; g++)
                                for (int n = 0; n < 32; n++) s[g * 32 + n] = sc[(size_t)(row0 + n) * (D / 32) + c * 8 + g];
                            for (int rt = 0; rt < 4; rt++)
                                for (int kt = 0; kt < 32; kt++)
                                    for (int ri = 0; ri < 8; ri++)
                                        for (int k = 0; k < 8; k++)
                                            qd[((rt * 32 + kt) * 8 + ri) * 8 + k] = q[(size_t)(row0 + rt * 8 + ri) * D + c * 256 + kt * 8 + k];
                        }
    }
    wb.sync_to_device();
    xb.sync_to_device();

    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2, W_IN = 1536;
    if ((COL_BYTES / 4) % W_IN) { std::printf("COL_BYTES/4 not a multiple of W_IN\n"); return 1; }
    npu_sequence* seq = app.seq();
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(2 * XT)}, {0, 0, 0, 1},
                           X_PKT_ID, 0, false, aggressive_cache);
    const int steps = (ROUNDS + rpb - 1) / rpb;
    for (int st = 0; st < steps; st++) {
        const int r = st * rpb, n = std::min(rpb, ROUNDS - r);
        const int bo = (st % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
        for (int col = 0; col < COLS; col++) {
            const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * 8192 + col * 1024;
            if (n == 1) {
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, 1024u}, {0, 0, 0, 1}, NO_PKT, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, NO_PKT, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                       col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            } else {
                const uint32_t nn = (uint32_t)n, wr = W_PER_STREAM / W_IN;
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, nn, 1024u}, {0, 0, 8192u, 1}, NO_PKT, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, nn, wr, W_IN}, {0, W_PER_ROUND, W_IN, 1}, NO_PKT, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, nn, wr, W_IN}, {0, W_PER_ROUND, W_IN, 1},
                                       col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            }
            if (st > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (int col = 0; col < COLS; col++)
        for (int i = 0; i < std::min(LOOKAHEAD, steps); i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();

    inkling2_launch ll;
    ll.names = {"cold_dec", "dec_then_lmh", "lmh_then_dec"};
    ll.load_file(argv[2], am->get_device(), am->get_context(), am->get_kernel_name());
    xrt::run guest = app.create_run(y, wb, xb);
    std::vector<double> ms;
    for (int it = 0; it < iters; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        xrt::runlist rl = am->create_runlist();
        rl.add(ll.make_run("cold_dec"));
        rl.add(ll.make_run("dec_then_lmh"));
        rl.add(guest);
        rl.add(ll.make_run("lmh_then_dec"));
        rl.execute();
        std::cv_status cs = std::cv_status::timeout;
        try { cs = rl.wait(std::chrono::milliseconds(5000)); } catch (const std::exception& e) { std::printf("window: %s\n", e.what()); }
        if (cs != std::cv_status::no_timeout) {
            if (FILE* f = fopen((std::string(getenv("HOME") ? getenv("HOME") : "/tmp") + "/.npu_suspect").c_str(), "w")) { std::fprintf(f, "window did not complete\n"); fclose(f); }
            std::printf("WINDOW DID NOT COMPLETE: holding the context 90 s\n");
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(90));
            return 2;
        }
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    y.sync_from_device();
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("run: median %.3f ms (min %.3f)  weights %.1f MB -> %.1f GB/s\n", med, ms[0], wbytes / 1e6, wbytes / med / 1e6);

    // reference
    double mx = 0, se = 0, sr = 0;
    long bad = 0;
    std::vector<double> errs(8, 0.0);
#pragma omp parallel for reduction(max : mx) reduction(+ : se, sr, bad)
    for (int row = 0; row < ROWS; row++) {
        const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
        for (int t = 0; t < TOK; t++) {
            double acc = 0;
            for (int g = 0; g < D / 32; g++) {
                double p = 0;
                for (int k = 0; k < 32; k++) p += (double)q[(size_t)row * D + g * 32 + k] * xe[(size_t)t * D + g * 32 + k];
                acc += p * bf2f(sc[(size_t)row * (D / 32) + g]);
            }
            const double got = bf2f(y.data()[(size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri]);
            const double e = std::fabs(got - acc);
            mx = std::max(mx, e / (std::fabs(acc) + 1.0));
            se += e * e; sr += acc * acc;
            if (e > 0.02 * std::fabs(acc) + 0.5) bad++;
        }
    }
    std::printf("vs fp64: rms rel %.3e  max |err|/(|ref|+1) %.3e  bad %ld of %ld\n", std::sqrt(se / sr), mx, bad, (long)ROWS * TOK);
    return bad ? 1 : 0;
}
