// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stand-alone test of the 8-token Q4_K lm_head (kernel/qmm8.cc): random Q4_K weights in the one-token kernel's block
// layout (../lm_head_npu_bin), 8 random x rows, logits vs an fp64 reference of the same dequantized weights, and the
// speed.   run.exe [iters]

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

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

#ifndef LMH_D
#define LMH_D 2560
#endif
#ifndef LMH_VOCAB
#define LMH_VOCAB 248320
#endif
#ifndef LMH_XSPLIT
#define LMH_XSPLIT 0
#endif
#ifndef LMH_MODEL_TYPE
#define LMH_MODEL_TYPE "QWEN3_5_4B_Q4K"
#endif
static constexpr int D = LMH_D, COLS = 8, M_PER_ROUND = 1024, ROUNDS = (LMH_VOCAB + 1023) / 1024, ROWS = ROUNDS * 1024;
static constexpr int KB = D / 256, BLK = 4736, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = 8;
static constexpr int B_SCALES = 0, B_MINS = 256, B_QS = 512, B_S = 4608, B_M = 4672;
static constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72, XST = (size_t)KB * 72;
// The kernel's x buffer, padded to 64 B: [hi tiles][lo tiles][sum hi tiles][sum lo tiles]; with LMH_XSPLIT two halves
// of XH bytes, [hi tiles][sum hi tiles] then [lo tiles][sum lo tiles], one per core of a vertical pair.
static constexpr size_t XH = (XT + XST + 63) / 64 * 64;
static constexpr size_t XBYTES = LMH_XSPLIT ? 2 * XH : (2 * XT + 2 * XST + 63) / 64 * 64;
static constexpr size_t X_LO = LMH_XSPLIT ? XH : XT, XS_HI = LMH_XSPLIT ? XT : 2 * XT, XS_LO = LMH_XSPLIT ? XH + XT : 2 * XT + XST;
static constexpr int X_LO_PKT_ID = 2;
static constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

static ert_cmd_state wait_run(xrt::run& run, int ms) {
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::printf("wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = fopen((std::string(getenv("HOME") ? getenv("HOME") : "/tmp") + "/.npu_suspect").c_str(), "w")) {
            std::fprintf(f, "run state %d\n", (int)st);
            fclose(f);
        }
        std::printf("RUN DID NOT COMPLETE (state %d): holding the context 90 s for the driver timeout, then exiting\n", (int)st);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
        std::printf("after hold: state %d\n", (int)st);
    }
    return st;
}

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
// v ~= hi + lo as two bfp16 rows of 8 (9 B each); returns the decoded hi + lo in d
static void bfp_pair8(uint8_t* hi, uint8_t* lo, const double* v, double* d) {
    uint16_t b[8];
    float dh[8], dl[8];
    for (int i = 0; i < 8; i++) b[i] = f2bf((float)v[i]);
    bfp_enc8(hi, b);
    bfp_dec8(dh, hi);
    for (int i = 0; i < 8; i++) b[i] = f2bf((float)(v[i] - dh[i]));
    bfp_enc8(lo, b);
    bfp_dec8(dl, lo);
    for (int i = 0; i < 8; i++) d[i] = (double)dh[i] + dl[i];
}

// the weight BO, as ../lm_head_npu_bin streams it: per round, per column: stream a (cores 0, 1), stream b (cores 2,
// 3); each k block holds its two cores' blocks back to back
static size_t blk_off(int row, int c) {
    const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, half = core / 2, i = core % 2;
    return ((((size_t)r * COLS + col) * 2 + half) * KB * 2 + (size_t)c * 2 + i) * BLK;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 3;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x((size_t)TOK * D);
    for (auto& v : x) v = nd(rng);

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin("build/" LMH_MODEL_TYPE "/xclbins/lm_head8.xclbin");
    npu_app app = am->create_app();
    const size_t wbytes = (size_t)ROUNDS * COLS * COL_BYTES;
    buffer<uint8_t> wb = app.create_bo_buffer<uint8_t>(wbytes);
    buffer<uint16_t> y = app.create_bo_buffer<uint16_t>((size_t)ROUNDS * 8192);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(XBYTES);
    memset(y.data(), 0xFF, y.size() * 2);

    // x: [hi tiles][lo tiles][sum hi tiles][sum lo tiles] (LMH_XSPLIT: [hi tiles][sum hi tiles][lo tiles][sum lo tiles]),
    // a tile = [token 8][9 B]
    std::vector<double> xe((size_t)TOK * D), xs((size_t)TOK * D / 32);   // decoded hi + lo x, and its group sums
    for (int kt = 0; kt < D / 8; kt++)
        for (int t = 0; t < TOK; t++)
            bfp_pair8(xb.data() + (size_t)kt * 72 + t * 9, xb.data() + X_LO + (size_t)kt * 72 + t * 9, &x[(size_t)t * D + 8 * kt],
                      &xe[(size_t)t * D + 8 * kt]);
    for (int b = 0; b < KB; b++)
        for (int t = 0; t < TOK; t++) {
            double s[8], d[8];
            for (int g = 0; g < 8; g++) {
                s[g] = 0;
                for (int k = 0; k < 32; k++) s[g] += xe[(size_t)t * D + b * 256 + g * 32 + k];
            }
            bfp_pair8(xb.data() + XS_HI + (size_t)b * 72 + t * 9, xb.data() + XS_LO + (size_t)b * 72 + t * 9, s, d);
            for (int g = 0; g < 8; g++) xs[(size_t)t * D / 32 + b * 8 + g] = d[g];
        }

    // weights: random bytes for s', m' and q (every byte is valid), S > 0 and M < 0 per row and block
#pragma omp parallel for
    for (size_t blk = 0; blk < wbytes / BLK; blk++) {
        uint64_t s = 0x9E3779B97F4A7C15ull * (blk + 1);
        uint8_t* d = wb.data() + blk * BLK;
        for (int i = 0; i < B_S; i += 8) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            memcpy(d + i, &s, 8);
        }
        uint16_t* S = (uint16_t*)(d + B_S);
        uint16_t* M = (uint16_t*)(d + B_M);
        for (int r = 0; r < 32; r++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            S[r] = f2bf(2e-5f * (1.0f + (s & 1023) / 1024.0f));
            M[r] = f2bf(-1e-4f * (1.0f + ((s >> 10) & 1023) / 1024.0f));
        }
    }
    wb.sync_to_device();
    xb.sync_to_device();

    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    npu_sequence* seq = app.seq();
    seq->clear_cmds();
    const uint32_t x_len = (uint32_t)(LMH_XSPLIT ? XH : XBYTES), y_col = 1024;
    seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, x_len}, {0, 0, 0, 1},
                           X_PKT_ID, 0, false, aggressive_cache);
    if (LMH_XSPLIT)   // the lo half, to the lower core of each pair (bd 13: the rounds take 1-12)
        seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(13), it_channel_0, {0, 0, 0, (uint32_t)XH}, {1, 1, 1, x_len},
                               {0, 0, 0, 1}, X_LO_PKT_ID, 0, false, aggressive_cache);
    for (int r = 0; r < ROUNDS; r++) {
        const int bo = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
        for (int col = 0; col < COLS; col++) {
            const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * 8 * y_col + col * y_col;
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, y_col}, {0, 0, 0, 1}, NO_PKT, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                   col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (r > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (int col = 0; col < COLS; col++)
        for (int i = 0; i < std::min(LOOKAHEAD, ROUNDS); i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();

    xrt::run run = app.create_run(y, wb, xb);
    std::vector<double> ms;
    for (int it = 0; it < iters; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        run.start();
        if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) return 2;
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    y.sync_from_device();
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("run: median %.3f ms (min %.3f)  weights %.1f MB -> %.1f GB/s\n", med, ms[0], wbytes / 1e6, wbytes / med / 1e6);

    // fp64 reference of the dequantized weights against the decoded x (scale path) and its group sums (min path)
    double mx = 0, se = 0, sr = 0;
    long bad = 0;
    std::vector<double> ref((size_t)ROWS * TOK);
#pragma omp parallel for reduction(max : mx) reduction(+ : se, sr, bad)
    for (int row = 0; row < ROWS; row++) {
        const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
        const int n = row % 32;
        for (int t = 0; t < TOK; t++) {
            double acc = 0;
            for (int c = 0; c < KB; c++) {
                const uint8_t* b = wb.data() + blk_off(row, c);
                const double S = bf2f(((const uint16_t*)(b + B_S))[n]), M = bf2f(((const uint16_t*)(b + B_M))[n]);
                for (int g = 0; g < 8; g++) {
                    double p = 0;
                    for (int k = 0; k < 32; k++) {
                        const int cc = g * 32 + k;
                        const uint8_t byte = b[B_QS + cc * 16 + n / 2];
                        p += (double)((n & 1) ? byte >> 4 : byte & 15) * xe[(size_t)t * D + c * 256 + cc];
                    }
                    acc += S * b[B_SCALES + g * 32 + n] * p + M * b[B_MINS + g * 32 + n] * xs[(size_t)t * D / 32 + c * 8 + g];
                }
            }
            ref[(size_t)row * TOK + t] = acc;
            const double got = bf2f(y.data()[(size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri]);
            const double e = std::fabs(got - acc);
            mx = std::max(mx, e / (std::fabs(acc) + 1.0));
            se += e * e; sr += acc * acc;
            if (!(e <= 0.02 * std::fabs(acc) + 0.05)) bad++;
        }
    }
    int top_ok = 0;
    for (int t = 0; t < TOK; t++) {
        int ar = 0, ag = 0;
        for (int row = 0; row < LMH_VOCAB; row++) {
            const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
            if (ref[(size_t)row * TOK + t] > ref[(size_t)ar * TOK + t]) ar = row;
            const size_t yi = (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri;
            const int rg = ag / M_PER_ROUND, cg = (ag % M_PER_ROUND) / 128, kg = (ag % 128) / 32, tg = (ag % 32) / 8, ig = ag % 8;
            if (bf2f(y.data()[yi]) > bf2f(y.data()[(size_t)rg * 8192 + cg * 1024 + kg * 256 + tg * 64 + t * 8 + ig])) ag = row;
        }
        top_ok += ar == ag;
        std::printf("token %d: argmax ref %d (%.4f) npu %d\n", t, ar, ref[(size_t)ar * TOK + t], ag);
    }
    std::printf("vs fp64: rms rel %.3e  max |err|/(|ref|+1) %.3e  bad %ld of %ld  argmax %d/8\n", std::sqrt(se / sr), mx, bad,
                (long)ROWS * TOK, top_ok);
    return bad ? 1 : 0;
}
