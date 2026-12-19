// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/lm8.cpp
/// \brief see lm8.hpp. The sequence and the x packing are FLM_Xclbin/Qwen3_5/lm_head8/host's, argument for argument.
#include "lm8.hpp"

#if !defined(FLM_USE_HRX)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace q35v {
namespace {
constexpr int COLS = 8, M_PER_ROUND = 1024, ROWS = 248320, ROUNDS = (ROWS + 1023) / 1024;
constexpr int BLK = 4736, X_PKT_ID = 0, X_LO_PKT_ID = 2, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = lm8::TOK;
constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

// the kernel's buffers at hidden size D: x = [hi tiles][lo tiles][sum hi tiles][sum lo tiles], padded to 64 B; at
// D 4096 (8 tokens' x does not fit in one core) two halves of XH bytes, [hi tiles][sum hi tiles] then [lo tiles][sum
// lo tiles], one per core of a vertical pair (FLM_Xclbin/Qwen3_5/lm_head8 LMH_XSPLIT)
struct geom {
    int D, KB;
    bool split;
    size_t COL_BYTES, XT, XST, XH, XBYTES, X_LO, XS_HI, XS_LO, W_BYTES;
    explicit geom(int d) : D(d), KB(d / 256), split(d > 2560) {
        COL_BYTES = (size_t)4 * KB * BLK;
        XT = (size_t)D / 8 * 72;
        XST = (size_t)KB * 72;
        XH = (XT + XST + 63) / 64 * 64;
        XBYTES = split ? 2 * XH : (2 * XT + 2 * XST + 63) / 64 * 64;
        X_LO = split ? XH : XT;
        XS_HI = split ? XT : 2 * XT;
        XS_LO = split ? XH + XT : 2 * XT + XST;
        W_BYTES = (size_t)ROUNDS * COLS * COL_BYTES;
    }
};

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
// bfp_enc8 on two groups of 8 (lanes 0-7, 8-15), bf16 bits in each lane's low half: q per lane, the groups' exponent
// in *mx_out
inline __m512i bfp_enc16(__m512i b, __m512i* mx_out) {
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(b, 7), _mm512_set1_epi32(0xFF));
    __m512i mx = _mm512_max_epi32(ex, _mm512_shuffle_epi32(ex, _MM_PERM_CDAB));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_i32x4(mx, mx, _MM_SHUFFLE(2, 3, 0, 1)));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __mmask16 neg = _mm512_test_epi32_mask(b, _mm512_set1_epi32(0x8000));
    const __m512i sg = _mm512_mask_sub_epi32(mag, neg, _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(sg, sh);
    const __m512i rem = _mm512_sub_epi32(sg, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_sub_epi32(sh, _mm512_set1_epi32(1)));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, _mm512_set1_epi32(1)));
    q = _mm512_mask_add_epi32(q, up, q, _mm512_set1_epi32(1));
    *mx_out = mx;
    return _mm512_min_epi32(q, _mm512_set1_epi32(127));
}
// f2bf per lane (the bf16 bits in the low half)
inline __m512i f2bf16(__m512 f) {
    const __m512i u = _mm512_castps_si512(f);
    return _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))), 16);
}
// bfp_dec8 per lane: q * 2^(mx - 133), exact in float
inline __m512 bfp_dec16(__m512i q, __m512i mx) {
    return _mm512_scalef_ps(_mm512_cvtepi32_ps(q), _mm512_cvtepi32_ps(_mm512_sub_epi32(mx, _mm512_set1_epi32(133))));
}
// the two groups as two 9-byte bfp rows, at o and o + 9
inline void put9x2(uint8_t* o, __m512i q, __m512i mx) {
    alignas(64) int32_t qa[16], ma[16];
    _mm512_store_si512((__m512i*)qa, q);
    _mm512_store_si512((__m512i*)ma, mx);
    o[0] = (uint8_t)ma[0];
    o[9] = (uint8_t)ma[8];
    for (int i = 0; i < 8; i++) {
        o[1 + i] = (uint8_t)(int8_t)qa[i];
        o[10 + i] = (uint8_t)(int8_t)qa[8 + i];
    }
}
size_t y_at(int row, int t) {
    const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
    return (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + t * 8 + ri;
}
} // namespace

bool lm8::fits(size_t weight_bytes, int d) { return (d == 2560 || d == 4096) && weight_bytes >= geom(d).W_BYTES; }

lm8::lm8(npu_app app, buffer<u8>& w, int d) : app_(std::move(app)), d_(d) {
    const geom g(d);
    y_ = app_.create_bo_buffer<u16>((size_t)ROUNDS * 8192);
    xb_ = app_.create_bo_buffer<u8>(g.XBYTES);
    std::memset(y_.data(), 0xFF, y_.size() * 2);
    std::memset(xb_.data(), 0, xb_.size());
    y_.sync_to_device();
    xb_.sync_to_device();

    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = (uint32_t)(g.COL_BYTES / 2), W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    npu_sequence* seq = app_.seq();
    seq->clear_cmds();
    const uint32_t x_len = (uint32_t)(g.split ? g.XH : g.XBYTES);
    seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, x_len}, {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);
    if (g.split)   // the lo half, to the lower core of each pair (bd 13: the rounds take 1-12)
        seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(13), it_channel_0, {0, 0, 0, (uint32_t)g.XH}, {1, 1, 1, x_len}, {0, 0, 0, 1}, X_LO_PKT_ID, 0, false, aggressive_cache);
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
    const geom gm(d_);
    const int D = gm.D, KB = gm.KB;
    const size_t X_LO = gm.X_LO, XS_HI = gm.XS_HI, XS_LO = gm.XS_LO;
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
    // bfp_pair8 on two tokens at a time, on this thread: a team woken after the layers window costs more than the work
    for (int kt = 0; kt < D / 8; kt++)
        for (int t = 0; t < TOK; t += 2) {
            const double* v0 = x.data() + (size_t)t * D + 8 * kt;
            const __m512 v = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(_mm512_loadu_pd(v0))), _mm512_cvtpd_ps(_mm512_loadu_pd(v0 + D)), 1);
            __m512i mh, ml;
            const __m512i qh = bfp_enc16(f2bf16(v), &mh);
            const __m512 dh = bfp_dec16(qh, mh);
            const __m512i ql = bfp_enc16(f2bf16(_mm512_sub_ps(v, dh)), &ml);
            const __m512 dl = bfp_dec16(ql, ml);
            put9x2(xb + (size_t)kt * 72 + t * 9, qh, mh);
            put9x2(xb + X_LO + (size_t)kt * 72 + t * 9, ql, ml);
            double* e0 = xe.data() + (size_t)t * D + 8 * kt;
            _mm512_storeu_pd(e0, _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(dh)), _mm512_cvtps_pd(_mm512_castps512_ps256(dl))));
            _mm512_storeu_pd(e0 + D, _mm512_add_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(dh, 1)), _mm512_cvtps_pd(_mm512_extractf32x8_ps(dl, 1))));
        }
    for (int b = 0; b < KB; b++)
        for (int t = 0; t < TOK; t++) {
            double s[8], d[8];
            for (int g = 0; g < 8; g++) {
                s[g] = 0;
                for (int k = 0; k < 32; k++) s[g] += xe[(size_t)t * D + b * 256 + g * 32 + k];
            }
            bfp_pair8(xb + XS_HI + (size_t)b * 72 + t * 9, xb + XS_LO + (size_t)b * 72 + t * 9, s, d);
        }
    xb_.sync_to_device();
}

void lm8::sync_y() { y_.sync_from_device(); }

void lm8::argmax(int T, int vocab, int* out) {
    // y in memory order: per (round, col, core, row tile) 64 words = [token 8][row 8]
    // so tile b holds rows 8b .. 8b + 7. On this thread: per (token, row in tile) lane the first maximum over the
    // tiles, then per token the largest lane, ties to the smaller row
    const uint16_t* y = y_.data();
    const int nblk = std::min(vocab, ROUNDS * M_PER_ROUND) / 8;
    __m512 m[4];
    __m512i bi[4];
    for (int q = 0; q < 4; q++) { m[q] = _mm512_set1_ps(-INFINITY); bi[q] = _mm512_setzero_si512(); }
    for (int blk = 0; blk < nblk; blk++) {
        const __m512i b = _mm512_set1_epi32(blk);
        const uint16_t* yp = y + (size_t)blk * 64;
        for (int q = 0; q < 4; q++) {
            const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(yp + 16 * q))), 16));
            const __mmask16 k = _mm512_cmp_ps_mask(v, m[q], _CMP_GT_OQ);
            m[q] = _mm512_mask_mov_ps(m[q], k, v);
            bi[q] = _mm512_mask_mov_epi32(bi[q], k, b);
        }
    }
    alignas(64) float mv[64];
    alignas(64) int32_t iv[64];
    for (int q = 0; q < 4; q++) {
        _mm512_store_ps(mv + 16 * q, m[q]);
        _mm512_store_si512((__m512i*)(iv + 16 * q), bi[q]);
    }
    for (int t = 0; t < T; t++) {
        float bv = -INFINITY;
        int br = 0;
        for (int ri = 0; ri < 8; ri++) {
            const float v = mv[t * 8 + ri];
            const int row = iv[t * 8 + ri] * 8 + ri;
            if (v > bv || (v == bv && row < br)) { bv = v; br = row; }
        }
        for (int row = nblk * 8; row < vocab && row < ROUNDS * M_PER_ROUND; row++) {   // a partial last tile
            const float v = bf2f(y[(size_t)(row / 8) * 64 + t * 8 + row % 8]);
            if (v > bv) { bv = v; br = row; }
        }
        out[t] = br;
    }
}

void lm8::logits(int t, int vocab, float* out) {
    const uint16_t* y = y_.data();
#pragma omp parallel for schedule(static)
    for (int row = 0; row < vocab; row++) out[row] = bf2f(y[y_at(row, t)]);
}

} // namespace q35v
#endif
