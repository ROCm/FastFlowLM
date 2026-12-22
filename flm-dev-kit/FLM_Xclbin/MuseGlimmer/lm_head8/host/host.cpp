// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stand-alone test of the 8-token Q4_K lm_head (kernel/qmm8.cc) of Muse-Glimmer-1.5-30B: logits vs an fp64 reference
// of the same dequantized weights and packed x, and the speed.
//   run.exe [--data DIR] [--dec lm_head.xclbin] [--iters N]
// Without --data: random Q4_K weights in the one-token kernel's block layout (../lm_head_npu_bin) and 8 random x rows.
// --data DIR: lmw.bin (the padded lm_head in that layout), norm.bin (the final norm weight, bf16), h.bin (8 hidden rows
// before the final norm, bf16) and, if present, ref.bin (a reference's soft-capped logits, f32 [8][vocab]).
// --dec: the model's one-token lm_head.xclbin, run on each row with the same weight BO (created in its context, as the
// engine does); argmax and cosine of the two heads' logits.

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
#define LMH_D 6656
#endif
#ifndef LMH_VOCAB
#define LMH_VOCAB 202048
#endif
#ifndef LMH_KPASS
#define LMH_KPASS 3
#endif
#ifndef LMH_MODEL_TYPE
#define LMH_MODEL_TYPE "MUSE_GLIMMER_30B_Q4K"
#endif
static constexpr int D = LMH_D, COLS = 8, M_PER_ROUND = 1024, ROUNDS = (LMH_VOCAB + 1023) / 1024, ROWS = ROUNDS * 1024;
static constexpr int KB = D / 256, BLK = 4736, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, TOK = 8;
static constexpr int KPASS = LMH_KPASS, KPB = (KB + KPASS - 1) / KPASS;
static constexpr int B_SCALES = 0, B_MINS = 256, B_QS = 512, B_S = 4608, B_M = 4672;
static constexpr float SOFTCAP = 20.0f, OUT_MULT = 0.19611613513818404f, EPS = 1e-5f;
static constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)KPB * 32 * 72, XST = (size_t)KPB * 72;
// one pass's x chunk, padded to 64 B: [hi tiles][lo tiles][sum hi tiles][sum lo tiles], KPB blocks (the last pass's
// unused blocks zero)
static constexpr size_t XP = (2 * XT + 2 * XST + 63) / 64 * 64, XBYTES = KPASS * XP;
static constexpr size_t Y_PASS = (size_t)ROUNDS * 8192;   // floats per pass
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
// row's word in one pass's y: [round][col][core][row tile 4][token 8][row 8]
static size_t y_at(int row, int t) {
    const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
    return (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri;
}

static bool read_file(const std::string& path, void* dst, size_t bytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { std::printf("cannot open %s\n", path.c_str()); return false; }
    const size_t n = fread(dst, 1, bytes, f);
    fclose(f);
    if (n != bytes) { std::printf("%s: read %zu of %zu bytes\n", path.c_str(), n, bytes); return false; }
    return true;
}

// the 8-token pass: per K pass the x chunk, then per column the pass's y out and its weight blocks in two streams
// (rounds x the pass's blocks as a 3-d BD). bds: y 1 + 3 p, wa 2 + 3 p, wb 3 + 3 p, x 10 + p. Column 0's shim MM2S 0
// carries x and stream b: its queue holds at most x and wb of two passes, so pass p + 2 waits for pass p's y.
static void gen_lm8_seq(npu_sequence* seq) {
    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    seq->clear_cmds();
    for (int p = 0; p < KPASS; p++) {
        const int k0 = p * KPB, nk = std::min(KPB, KB - k0);
        if (p >= 2)
            for (int col = 0; col < COLS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(10 + p), it_channel_0, {0, 0, 0, (uint32_t)(p * XP)}, {1, 1, 1, (uint32_t)XP},
                               {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);
        const npu_bd_id bd_y = npu_bd_id(1 + 3 * p), bd_wa = npu_bd_id(2 + 3 * p), bd_wb = npu_bd_id(3 + 3 * p);
        for (int col = 0; col < COLS; col++) {
            const uint32_t yo = (uint32_t)(p * Y_PASS + col * 1024), wo = col * W_PER_COL + k0 * (BLK);   // bf16 units: 2 blocks = BLK
            seq->npu_dma_memcpy_nd(4, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, (uint32_t)ROUNDS, 2, 512}, {0, 8192, 512, 1},
                                   NO_PKT, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, (uint32_t)ROUNDS, (uint32_t)nk * 4, 1184},
                                   {0, W_PER_ROUND, 1184, 1}, NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM},
                                   {1, (uint32_t)ROUNDS, (uint32_t)nk * 4, 1184}, {0, W_PER_ROUND, 1184, 1}, col == 0 ? W_PKT_ID : NO_PKT, 0, false,
                                   aggressive_cache);
        }
    }
    for (int p = std::max(0, KPASS - 2); p < KPASS; p++)
        for (int col = 0; col < COLS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

// the decode lm_head's sequence (FLM_DLL muse_glimmer_npu_sequence::gen_lm_head_seq)
static void gen_dec_seq(npu_sequence* seq) {
    constexpr int y_arg = 0, w_arg = 1, x_arg = 2, LOOKAHEAD = 3, M_PER_COL = 128;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(2, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, 2 * D}, {0, 0, 0, 1}, X_PKT_ID, 0, false,
                           aggressive_cache);
    for (int r = 0; r < ROUNDS; r++) {
        const int bo = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
        for (int col = 0; col < COLS; col++) {
            const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * M_PER_ROUND + col * M_PER_COL;
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, (uint32_t)M_PER_COL}, {0, 0, 0, 1}, NO_PKT, 0,
                                   true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, NO_PKT, 0, false,
                                   aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                   col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (r > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (int col = 0; col < COLS; col++)
        for (int i = 0; i < LOOKAHEAD; i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

static double cosine(const float* a, const float* b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
    return ab / std::sqrt(aa * bb + 1e-300);
}
static int argmax_of(const float* v, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    return b;
}
static float softcap(float z) { return SOFTCAP * std::tanh(z * OUT_MULT / SOFTCAP); }

int main(int argc, char** argv) {
    std::string data, dec;
    int iters = 5;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data = argv[++i];
        else if (a == "--dec" && i + 1 < argc) dec = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else { std::printf("usage: run.exe [--data DIR] [--dec lm_head.xclbin] [--iters N]\n"); return 2; }
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin("build/" LMH_MODEL_TYPE "/xclbins/lm_head8.xclbin");
    npu_app app = am->create_app();
    npu_app dapp;
    if (!dec.empty()) dapp = mgr.register_xclbin(dec)->create_app();
    // the weights in the decode head's context when it runs (as in the engine), else in this one
    const size_t wbytes = (size_t)ROUNDS * COLS * COL_BYTES;
    buffer<uint8_t> wb = dec.empty() ? app.create_bo_buffer<uint8_t>(wbytes) : dapp.create_bo_buffer<uint8_t>(wbytes);
    buffer<float> y = app.create_bo_buffer<float>(KPASS * Y_PASS);
    buffer<uint8_t> xb = app.create_bo_buffer<uint8_t>(XBYTES);
    for (size_t i = 0; i < y.size(); i++) y.data()[i] = NAN;
    memset(xb.data(), 0, XBYTES);

    // x rows: the final norm of the data's hidden rows (bf16, as the engine's host norm), or random
    std::vector<uint16_t> h((size_t)TOK * D), nw(D, f2bf(1.0f));
    std::vector<double> x((size_t)TOK * D);
    std::vector<float> ref;
    if (!data.empty()) {
        if (!read_file(data + "/lmw.bin", wb.data(), wbytes) || !read_file(data + "/norm.bin", nw.data(), (size_t)D * 2) ||
            !read_file(data + "/h.bin", h.data(), h.size() * 2))
            return 2;
        ref.resize((size_t)TOK * LMH_VOCAB);
        if (!read_file(data + "/ref.bin", ref.data(), ref.size() * 4)) ref.clear();
    } else {
        std::mt19937_64 rng(7);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (auto& v : h) v = f2bf((float)nd(rng));
        // random bytes for s', m' and q (every byte is valid), S > 0 and M < 0 per row and block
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
    }
    for (int t = 0; t < TOK; t++) {
        const uint16_t* r = h.data() + (size_t)t * D;
        double ss = 0;
        for (int i = 0; i < D; i++) ss += (double)bf2f(r[i]) * bf2f(r[i]);
        const float rv = 1.0f / std::sqrt((float)(ss / D) + EPS);
        for (int i = 0; i < D; i++) x[(size_t)t * D + i] = bf2f(f2bf(bf2f(f2bf(bf2f(r[i]) * rv)) * bf2f(nw[i])));
    }

    // x per pass p: [hi tiles][lo tiles][sum hi tiles][sum lo tiles] of blocks p KPB .., a tile = [token 8][9 B]
    std::vector<double> xe((size_t)TOK * D), xs((size_t)TOK * D / 32);   // decoded hi + lo x, and its group sums
    for (int kt = 0; kt < D / 8; kt++) {
        const int p = kt / (KPB * 32), j = kt % (KPB * 32);
        uint8_t* base = xb.data() + p * XP;
        for (int t = 0; t < TOK; t++)
            bfp_pair8(base + (size_t)j * 72 + t * 9, base + XT + (size_t)j * 72 + t * 9, &x[(size_t)t * D + 8 * kt], &xe[(size_t)t * D + 8 * kt]);
    }
    for (int b = 0; b < KB; b++) {
        uint8_t* base = xb.data() + (b / KPB) * XP + 2 * XT;
        const int bl = b % KPB;
        for (int t = 0; t < TOK; t++) {
            double s[8], d[8];
            for (int g = 0; g < 8; g++) {
                s[g] = 0;
                for (int k = 0; k < 32; k++) s[g] += xe[(size_t)t * D + b * 256 + g * 32 + k];
            }
            bfp_pair8(base + (size_t)bl * 72 + t * 9, base + XST + (size_t)bl * 72 + t * 9, s, d);
            for (int g = 0; g < 8; g++) xs[(size_t)t * D / 32 + b * 8 + g] = d[g];
        }
    }
    wb.sync_to_device();
    xb.sync_to_device();
    y.sync_to_device();

    gen_lm8_seq(app.seq());
    xrt::run run = app.create_run(y, wb, xb);
    std::vector<double> ms;
    for (int it = 0; it < iters; it++) {
        const auto t0 = std::chrono::steady_clock::now();
        run.start();
        if (wait_run(run, 10000) != ERT_CMD_STATE_COMPLETED) return 3;
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    y.sync_from_device();
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("lm8: median %.3f ms (min %.3f) over %d  weights %.1f MB -> %.1f GB/s\n", med, ms[0], iters, wbytes / 1e6, wbytes / med / 1e6);

    // z[t][row] = the passes' partials summed
    std::vector<float> z((size_t)TOK * ROWS);
    long nan = 0;
#pragma omp parallel for reduction(+ : nan)
    for (int row = 0; row < ROWS; row++)
        for (int t = 0; t < TOK; t++) {
            float s = 0;
            for (int p = 0; p < KPASS; p++) s += y.data()[p * Y_PASS + y_at(row, t)];
            nan += std::isnan(s);
            z[(size_t)t * ROWS + row] = s;
        }
    std::printf("lm8: %ld NaN words (unwritten y)\n", nan);

    // fp64 reference of the dequantized weights against the decoded x (scale path) and its group sums (min path)
    double mx = 0, se = 0, sr = 0;
    long bad = 0;
    std::vector<float> zr((size_t)TOK * ROWS);
#pragma omp parallel for reduction(max : mx) reduction(+ : se, sr, bad) schedule(dynamic, 256)
    for (int row = 0; row < ROWS; row++) {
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
            zr[(size_t)t * ROWS + row] = (float)acc;
            const double e = std::fabs(z[(size_t)t * ROWS + row] - acc);
            mx = std::max(mx, e / (std::fabs(acc) + 1.0));
            se += e * e; sr += acc * acc;
            if (!(e <= 0.02 * std::fabs(acc) + 0.05)) bad++;
        }
    }
    int top_ok = 0;
    for (int t = 0; t < TOK; t++) top_ok += argmax_of(&z[(size_t)t * ROWS], LMH_VOCAB) == argmax_of(&zr[(size_t)t * ROWS], LMH_VOCAB);
    std::printf("lm8 vs fp64: rms rel %.3e  max |err|/(|ref|+1) %.3e  bad %ld of %ld  argmax %d/8\n", std::sqrt(se / sr), mx, bad, (long)ROWS * TOK,
                top_ok);

    // the decode head on each row, same weights
    int dec_ok = TOK;
    if (!dec.empty()) {
        buffer<uint16_t> lx = dapp.create_bo_buffer<uint16_t>(2 * D);
        buffer<uint16_t> lg = dapp.create_bo_buffer<uint16_t>(ROWS);
        memcpy(lx.data() + D, nw.data(), (size_t)D * 2);
        gen_dec_seq(dapp.seq());
        xrt::run drun = dapp.create_run(lg, wb, lx);
        std::vector<float> zd(ROWS), zc(LMH_VOCAB), zdc(LMH_VOCAB);
        std::vector<double> dms;
        dec_ok = 0;
        for (int t = 0; t < TOK; t++) {
            memcpy(lx.data(), h.data() + (size_t)t * D, (size_t)D * 2);
            lx.sync_to_device();
            const auto t0 = std::chrono::steady_clock::now();
            drun.start();
            if (wait_run(drun, 10000) != ERT_CMD_STATE_COMPLETED) return 3;
            dms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            lg.sync_from_device();
            for (int r = 0; r < ROWS; r++) zd[r] = bf2f(lg.data()[r]);
            const float* zt = &z[(size_t)t * ROWS];
            const int a8 = argmax_of(zt, LMH_VOCAB), ad = argmax_of(zd.data(), LMH_VOCAB);
            dec_ok += a8 == ad;
            for (int r = 0; r < LMH_VOCAB; r++) { zc[r] = softcap(zt[r]); zdc[r] = softcap(zd[r]); }
            std::printf("row %d: argmax lm8 %d (z %.4f) decode %d (z %.4f)%s  cos(z lm8, z decode) %.6f  max|dz| %.4f", t, a8, zt[a8], ad, zd[ad],
                        a8 == ad ? "" : " MISMATCH", cosine(zt, zd.data(), LMH_VOCAB), [&] {
                            float m = 0;
                            for (int r = 0; r < LMH_VOCAB; r++) m = std::max(m, std::fabs(zt[r] - zd[r]));
                            return m;
                        }());
            if (!ref.empty()) {
                const float* rr = &ref[(size_t)t * LMH_VOCAB];
                std::printf("  vs ref: argmax %d  cos lm8 %.6f decode %.6f", argmax_of(rr, LMH_VOCAB), cosine(zc.data(), rr, LMH_VOCAB),
                            cosine(zdc.data(), rr, LMH_VOCAB));
            }
            std::printf("\n");
        }
        std::sort(dms.begin(), dms.end());
        std::printf("decode lm_head: median %.3f ms per row; 8 rows %.1f ms vs lm8 %.3f ms\n", dms[dms.size() / 2], 8 * dms[dms.size() / 2], med);
        std::printf("argmax lm8 == decode: %d/8\n", dec_ok);
    } else if (!ref.empty()) {
        std::vector<float> zc(LMH_VOCAB);
        for (int t = 0; t < TOK; t++) {
            for (int r = 0; r < LMH_VOCAB; r++) zc[r] = softcap(z[(size_t)t * ROWS + r]);
            std::printf("row %d: argmax lm8 %d ref %d  cos %.6f\n", t, argmax_of(zc.data(), LMH_VOCAB), argmax_of(&ref[(size_t)t * LMH_VOCAB], LMH_VOCAB),
                        cosine(zc.data(), &ref[(size_t)t * LMH_VOCAB], LMH_VOCAB));
        }
    }
    const bool pass = !nan && !bad && top_ok == TOK && dec_ok == TOK;
    std::printf("%s\n", pass ? "PASSED" : "FAILED");
    return pass ? 0 : 1;
}
