// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/lm8.cpp
/// \brief see lm8.hpp. The sequence and the x packing are FLM_Xclbin/Qwen3_5/lm_head8/host's, argument for argument.
#include "lm8.hpp"

#if !defined(FLM_USE_HRX)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace q35v {
namespace {
constexpr int D = 2560, COLS = 8, M_PER_ROUND = 1024, ROWS = 248320, ROUNDS = (ROWS + 1023) / 1024;
constexpr int KB = D / 256, BLK = 4736, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = lm8::TOK;
constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72, XST = (size_t)KB * 72;
constexpr size_t XBYTES = (2 * XT + 2 * XST + 63) / 64 * 64;
constexpr size_t W_BYTES = (size_t)ROUNDS * COLS * COL_BYTES;
constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

void bfp_enc8(uint8_t* out, const uint16_t* v) {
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
void bfp_dec8(float* d, const uint8_t* b) {
    for (int i = 0; i < 8; i++) d[i] = (float)std::ldexp((double)(int8_t)b[1 + i], (int)b[0] - 133);
}
// v ~= hi + lo as two bfp16 rows of 8 (9 B each); returns the decoded hi + lo in d
void bfp_pair8(uint8_t* hi, uint8_t* lo, const double* v, double* d) {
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
size_t y_at(int row, int t) {
    const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
    return (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri;
}
} // namespace

bool lm8::fits(size_t weight_bytes) { return weight_bytes >= W_BYTES; }

lm8::lm8(npu_app app, buffer<u8>& w) : app_(std::move(app)) {
    y_ = app_.create_bo_buffer<u16>((size_t)ROUNDS * 8192);
    xb_ = app_.create_bo_buffer<u8>(XBYTES);
    std::memset(y_.data(), 0xFF, y_.size() * 2);
    std::memset(xb_.data(), 0, xb_.size());
    y_.sync_to_device();
    xb_.sync_to_device();

    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    npu_sequence* seq = app_.seq();
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)XBYTES}, {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);
    for (int r = 0; r < ROUNDS; r++) {
        const int bo = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
        for (int col = 0; col < COLS; col++) {
            const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * 8 * 1024 + col * 1024;
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, 1024u}, {0, 0, 0, 1}, NO_PKT, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                   col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (r > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (int col = 0; col < COLS; col++)
        for (int i = 0; i < std::min(LOOKAHEAD, ROUNDS); i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
    run_ = app_.create_run(y_, w, xb_);
}

void lm8::pack(const bf16* h, int T, size_t ld, const bf16* norm_w) {
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(h);
    const uint16_t* nw = reinterpret_cast<const uint16_t*>(norm_w);
    static thread_local std::vector<double> x, xe;
    x.assign((size_t)TOK * D, 0.0);
    xe.assign((size_t)TOK * D, 0.0);
    // the base decode's final norm, float sum over the bf16 row
    for (int t = 0; t < T; t++) {
        const uint16_t* r = hs + (size_t)t * ld;
        float ss = 0.f;
        for (int i = 0; i < D; i++) { const float v = bf2f(r[i]); ss += v * v; }
        const float dr = 1.f / std::sqrt(ss / D + 1e-6f);
        for (int i = 0; i < D; i++) x[(size_t)t * D + i] = bf2f(f2bf(bf2f(r[i]) * bf2f(nw[i]) * dr));
    }
    uint8_t* xb = xb_.data();
    // x and xe are this thread's: the workers below see empty vectors of their own, so they get the pointers
    const double* xp = x.data();
    double* xep = xe.data();
#pragma omp parallel for schedule(static)
    for (int kt = 0; kt < D / 8; kt++)
        for (int t = 0; t < TOK; t++)
            bfp_pair8(xb + (size_t)kt * 72 + t * 9, xb + XT + (size_t)kt * 72 + t * 9, xp + (size_t)t * D + 8 * kt, xep + (size_t)t * D + 8 * kt);
    for (int b = 0; b < KB; b++)
        for (int t = 0; t < TOK; t++) {
            double s[8], d[8];
            for (int g = 0; g < 8; g++) {
                s[g] = 0;
                for (int k = 0; k < 32; k++) s[g] += xe[(size_t)t * D + b * 256 + g * 32 + k];
            }
            bfp_pair8(xb + 2 * XT + (size_t)b * 72 + t * 9, xb + 2 * XT + XST + (size_t)b * 72 + t * 9, s, d);
        }
    xb_.sync_to_device();
}

void lm8::sync_y() { y_.sync_from_device(); }

void lm8::argmax(int T, int vocab, int* out) {
    // y in memory order: per (round, col, core, row tile) 64 words = [token 8][row 8]
    const uint16_t* y = y_.data();
    float bv[TOK];
    int bi[TOK];
    for (int t = 0; t < TOK; t++) { bv[t] = -INFINITY; bi[t] = 0; }
#pragma omp parallel
    {
        float lv[TOK];
        int li[TOK];
        for (int t = 0; t < TOK; t++) { lv[t] = -INFINITY; li[t] = 0; }
#pragma omp for schedule(static) nowait
        for (int blk = 0; blk < ROUNDS * 128; blk++) {
            const int r = blk / 128, col = (blk / 16) % 8, core = (blk / 4) % 4, rt = blk % 4;
            const int row0 = r * M_PER_ROUND + col * 128 + core * 32 + rt * 8;
            if (row0 >= vocab) continue;
            const uint16_t* yp = y + (size_t)blk * 64;
            const int n = std::min(8, vocab - row0);
            for (int t = 0; t < T; t++)
                for (int ri = 0; ri < n; ri++) {
                    const float v = bf2f(yp[t * 8 + ri]);
                    if (v > lv[t] || (v == lv[t] && row0 + ri < li[t])) { lv[t] = v; li[t] = row0 + ri; }
                }
        }
#pragma omp critical
        for (int t = 0; t < T; t++)
            if (lv[t] > bv[t] || (lv[t] == bv[t] && li[t] < bi[t])) { bv[t] = lv[t]; bi[t] = li[t]; }
    }
    for (int t = 0; t < T; t++) out[t] = bi[t];
}

void lm8::logits(int t, int vocab, float* out) {
    const uint16_t* y = y_.data();
#pragma omp parallel for schedule(static)
    for (int row = 0; row < vocab; row++) out[row] = bf2f(y[y_at(row, t)]);
}

} // namespace q35v
#endif
