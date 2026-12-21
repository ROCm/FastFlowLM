// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/muse_lm8.cpp
/// \brief see muse_lm8.hpp. The sequence and the x packing are FLM_Xclbin/MuseGlimmer/lm_head8/host's,
///        argument for argument.
#include "muse_lm8.hpp"

#if !defined(FLM_USE_HRX)
#include "../muse_glimmer_cpu_functions.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace muse_verify {
namespace {
constexpr int D = 6656, KB = D / 256, KPASS = 3, KPB = (KB + KPASS - 1) / KPASS;
constexpr int COLS = 8, M_PER_ROUND = 1024, ROUNDS = 198, ROWS = ROUNDS * M_PER_ROUND;   // vocab padded to 202752
constexpr int BLK = 4736, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, TOK = muse_lm8::TOK;
constexpr float EPS = 1e-5f;   // rms_norm_eps, the final norm's
constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, W_BYTES = (size_t)ROUNDS * COLS * COL_BYTES;
// one pass's x chunk, padded to 64 B: [hi tiles][lo tiles][sum hi tiles][sum lo tiles] of KPB blocks (the last
// pass's unused blocks stay zero)
constexpr size_t XT = (size_t)KPB * 32 * 72, XST = (size_t)KPB * 72, XP = (2 * XT + 2 * XST + 63) / 64 * 64, XBYTES = KPASS * XP;
constexpr size_t Y_PASS = (size_t)ROUNDS * 8192;   // floats per pass
constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

// the largest bf16 value below f, itself a bf16 value
float bf16_below(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t b = (uint16_t)(u >> 16);
    b = (b & 0x7FFF) == 0 ? 0x8001 : (b & 0x8000) ? b + 1 : b - 1;
    u = (uint32_t)b << 16;
    std::memcpy(&f, &u, 4);
    return f;
}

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
// v ~= hi + lo as two bfp16 rows of 8 (9 B each)
void bfp_pair8(uint8_t* hi, uint8_t* lo, const double* v) {
    uint16_t b[8];
    float dh[8];
    for (int i = 0; i < 8; i++) b[i] = f2bf((float)v[i]);
    bfp_enc8(hi, b);
    bfp_dec8(dh, hi);
    for (int i = 0; i < 8; i++) b[i] = f2bf((float)(v[i] - dh[i]));
    bfp_enc8(lo, b);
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
// row's word in one pass's y: [round][col][core][row tile 4][token 8][row 8] = tile row / 8, then [token][row % 8]
size_t y_at(int row, int t) { return (size_t)(row / 8) * 64 + t * 8 + row % 8; }
} // namespace

bool muse_lm8::fits(size_t weight_bytes, int d) { return d == D && weight_bytes >= W_BYTES; }

muse_lm8::muse_lm8(npu_app app, buffer<u8>& w, int d, float softcap, float mult)
    : app_(std::move(app)), d_(d), softcap_(softcap), mult_(mult) {
    y_ = app_.create_bo_buffer<float>(KPASS * Y_PASS);
    xb_ = app_.create_bo_buffer<u8>(XBYTES);
    std::memset(y_.data(), 0, y_.size() * sizeof(float));
    std::memset(xb_.data(), 0, xb_.size());
    y_.sync_to_device();
    xb_.sync_to_device();

    // per K pass the x chunk, then per column the pass's y out and its weight blocks in two streams (rounds x the
    // pass's blocks as a 3-d BD). bds: y 1 + 3 p, wa 2 + 3 p, wb 3 + 3 p, x 10 + p. Column 0's shim MM2S 0 carries
    // x and stream b: its queue holds at most x and wb of two passes, so pass p + 2 waits for pass p's y.
    constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
    const uint32_t W_PER_COL = (uint32_t)(COL_BYTES / 2), W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    npu_sequence* seq = app_.seq();
    seq->clear_cmds();
    for (int p = 0; p < KPASS; p++) {
        const int k0 = p * KPB, nk = std::min(KPB, KB - k0);
        if (p >= 2)
            for (int col = 0; col < COLS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(10 + p), it_channel_0, {0, 0, 0, (uint32_t)(p * XP)}, {1, 1, 1, (uint32_t)XP},
                               {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);
        const npu_bd_id bd_y = npu_bd_id(1 + 3 * p), bd_wa = npu_bd_id(2 + 3 * p), bd_wb = npu_bd_id(3 + 3 * p);
        for (int col = 0; col < COLS; col++) {
            // bf16 units: a k block's two cores' blocks = BLK
            const uint32_t yo = (uint32_t)(p * Y_PASS + col * 1024), wo = col * W_PER_COL + k0 * BLK;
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
    run_ = app_.create_run(y_, w, xb_);
}

void muse_lm8::pack(const bf16* h, int T, size_t ld, const bf16* norm_w) {
    static thread_local std::vector<bf16> xn;
    static thread_local std::vector<double> xe;
    xn.assign((size_t)TOK * D, bf16(0.0f));
    xe.assign((size_t)TOK * D, 0.0);
    // the decode's host final norm: w * bf16(x * rsqrt(mean(x^2) + eps)), in bf16
    for (int t = 0; t < T && t < TOK; t++) muse_cpu::rms_norm_row(xn.data() + (size_t)t * D, h + (size_t)t * ld, norm_w, D, EPS);
    const uint16_t* xs = reinterpret_cast<const uint16_t*>(xn.data());
    uint8_t* xb = xb_.data();
    // bfp pairs on two tokens at a time, on this thread: a team woken after the layers window costs more than the work.
    // Group kt of 8 values lives in pass kt / (KPB * 32) as that chunk's tile j = kt % (KPB * 32).
    for (int kt = 0; kt < D / 8; kt++) {
        uint8_t* base = xb + (size_t)(kt / (KPB * 32)) * XP;
        const size_t j = (size_t)(kt % (KPB * 32)) * 72;
        for (int t = 0; t < TOK; t += 2) {
            const uint16_t* v0 = xs + (size_t)t * D + 8 * kt;
            const __m256i b8 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)v0)),
                                                       _mm_loadu_si128((const __m128i*)(v0 + D)), 1);
            const __m512i b = _mm512_cvtepu16_epi32(b8);
            const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(b, 16));
            __m512i mh, ml;
            const __m512i qh = bfp_enc16(b, &mh);
            const __m512 dh = bfp_dec16(qh, mh);
            const __m512i ql = bfp_enc16(f2bf16(_mm512_sub_ps(v, dh)), &ml);
            const __m512 dl = bfp_dec16(ql, ml);
            put9x2(base + j + t * 9, qh, mh);
            put9x2(base + XT + j + t * 9, ql, ml);
            double* e0 = xe.data() + (size_t)t * D + 8 * kt;
            _mm512_storeu_pd(e0, _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(dh)), _mm512_cvtps_pd(_mm512_castps512_ps256(dl))));
            _mm512_storeu_pd(e0 + D, _mm512_add_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(dh, 1)), _mm512_cvtps_pd(_mm512_extractf32x8_ps(dl, 1))));
        }
    }
    // per block the 8 group sums of the decoded x, in the block's pass
    for (int b = 0; b < KB; b++) {
        uint8_t* base = xb + (size_t)(b / KPB) * XP + 2 * XT;
        const size_t bl = (size_t)(b % KPB) * 72;
        for (int t = 0; t < TOK; t++) {
            double s[8];
            for (int g = 0; g < 8; g++) {
                s[g] = 0;
                for (int k = 0; k < 32; k++) s[g] += xe[(size_t)t * D + b * 256 + g * 32 + k];
            }
            bfp_pair8(base + bl + t * 9, base + XST + bl + t * 9, s);
        }
    }
    xb_.sync_to_device();
}

void muse_lm8::sync_y() { y_.sync_from_device(); }

void muse_lm8::argmax(int T, int vocab, int* out) {
    // y in memory order: per (round, col, core, row tile) 64 floats = [token 8][row 8], so tile b holds rows
    // 8b .. 8b + 7; z = the 3 passes' sum. Per thread and (token, row in tile) lane the first maximum over its
    // tiles, then per token the largest lane, ties to the smaller row.
    const float* y = y_.data();
    const int nblk = std::min(vocab, ROWS) / 8;
    const int nth = std::max(1, std::min(omp_get_max_threads(), 16));
    std::vector<float> mv((size_t)nth * 64, -INFINITY);
    std::vector<int32_t> iv((size_t)nth * 64, 0);
#pragma omp parallel num_threads(nth)
    {
        const int th = omp_get_thread_num(), n = omp_get_num_threads();
        const int b0 = (int)((int64_t)nblk * th / n), b1 = (int)((int64_t)nblk * (th + 1) / n);
        __m512 m[4];
        __m512i bi[4];
        for (int q = 0; q < 4; q++) { m[q] = _mm512_set1_ps(-INFINITY); bi[q] = _mm512_set1_epi32(b0); }
        for (int blk = b0; blk < b1; blk++) {
            const __m512i bv = _mm512_set1_epi32(blk);
            const float* yp = y + (size_t)blk * 64;
            for (int q = 0; q < 4; q++) {
                const __m512 v = _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(yp + 16 * q), _mm512_loadu_ps(yp + Y_PASS + 16 * q)),
                                               _mm512_loadu_ps(yp + 2 * Y_PASS + 16 * q));
                const __mmask16 k = _mm512_cmp_ps_mask(v, m[q], _CMP_GT_OQ);
                m[q] = _mm512_mask_mov_ps(m[q], k, v);
                bi[q] = _mm512_mask_mov_epi32(bi[q], k, bv);
            }
        }
        for (int q = 0; q < 4; q++) {
            _mm512_storeu_ps(mv.data() + (size_t)th * 64 + 16 * q, m[q]);
            _mm512_storeu_si512((__m512i*)(iv.data() + (size_t)th * 64 + 16 * q), bi[q]);
        }
    }
    for (int t = 0; t < T; t++) {
        float bv = -INFINITY;
        int br = 0;
        for (int th = 0; th < nth; th++)
            for (int ri = 0; ri < 8; ri++) {
                const float v = mv[(size_t)th * 64 + t * 8 + ri];
                const int row = iv[(size_t)th * 64 + t * 8 + ri] * 8 + ri;
                if (v > bv || (v == bv && row < br)) { bv = v; br = row; }
            }
        for (int row = nblk * 8; row < vocab && row < ROWS; row++) {   // a partial last tile
            const size_t i = y_at(row, t);
            const float v = y[i] + y[i + Y_PASS] + y[i + 2 * Y_PASS];
            if (v > bv) { bv = v; br = row; }
        }
        out[t] = br;
    }

    // One-token decode picks the first maximum of bf16(cap * tanh(bf16(z) * mult / cap)) (_lm_head_finish), and
    // the two roundings make near-maxima tie there. That value is monotonic in z, so the decode's token is the
    // smallest row whose value equals the raw maximum's. A z below zlo cannot round to it: rows at or above it
    // (a handful) are checked exactly.
    const float cap = softcap_, mult = mult_;
    auto dec = [cap, mult](float z) {
        const float v = (float)(bf16)z * mult;
        return (float)(bf16)(cap > 0.0f ? cap * std::tanh(v / cap) : v);
    };
    alignas(64) float zlo[64];
    float tgt[TOK] = {};
    for (int t = 0; t < TOK; t++) {
        float lo = -INFINITY;
        if (t < T) {
            const size_t i = y_at(out[t], t);
            tgt[t] = dec(y[i] + y[i + Y_PASS] + y[i + 2 * Y_PASS]);
            const float below = bf16_below(tgt[t]);   // the next bf16 under the target
            const float x = cap > 0.0f ? (below / cap > -1.0f ? cap * std::atanh(below / cap) : -INFINITY) : below;
            const float u = x / mult;
            lo = std::isfinite(u) ? u - std::fabs(u) * 0x1p-6f : -INFINITY;   // bf16(z) is within 2^-8 |z| of z
        }
        for (int ri = 0; ri < 8; ri++) zlo[t * 8 + ri] = t < T ? lo : INFINITY;
    }
    std::vector<int32_t> fv((size_t)nth * 64, INT32_MAX);
#pragma omp parallel num_threads(nth)
    {
        const int th = omp_get_thread_num(), n = omp_get_num_threads();
        const int b0 = (int)((int64_t)nblk * th / n), b1 = (int)((int64_t)nblk * (th + 1) / n);
        int32_t* f = fv.data() + (size_t)th * 64;
        for (int blk = b0; blk < b1; blk++) {
            const float* yp = y + (size_t)blk * 64;
            for (int q = 0; q < 4; q++) {
                const __m512 v = _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(yp + 16 * q), _mm512_loadu_ps(yp + Y_PASS + 16 * q)),
                                               _mm512_loadu_ps(yp + 2 * Y_PASS + 16 * q));
                __mmask16 k = _mm512_cmp_ps_mask(v, _mm512_load_ps(zlo + 16 * q), _CMP_GE_OQ);
                while (k) {
                    const int l = 16 * q + std::countr_zero((unsigned)k);
                    k &= k - 1;
                    if (f[l] == INT32_MAX && dec(yp[l] + yp[l + Y_PASS] + yp[l + 2 * Y_PASS]) == tgt[l / 8]) f[l] = blk * 8 + l % 8;
                }
            }
        }
    }
    for (int t = 0; t < T; t++) {
        int br = out[t];
        for (int th = 0; th < nth; th++)
            for (int ri = 0; ri < 8; ri++) br = std::min(br, (int)fv[(size_t)th * 64 + t * 8 + ri]);
        for (int row = nblk * 8; row < vocab && row < ROWS && row < br; row++) {   // a partial last tile
            const size_t i = y_at(row, t);
            if (dec(y[i] + y[i + Y_PASS] + y[i + 2 * Y_PASS]) == tgt[t]) { br = row; break; }
        }
        out[t] = br;
    }
}

void muse_lm8::logits(int t, int vocab, float* out) {
    const float* y = y_.data();
    const int n = std::min(vocab, ROWS);
    const float cap = softcap_, mult = mult_;
#pragma omp parallel for schedule(static)
    for (int row = 0; row < n; row++) {
        const size_t i = y_at(row, t);
        const float z = (y[i] + y[i + Y_PASS] + y[i + 2 * Y_PASS]) * mult;
        out[row] = cap > 0.0f ? cap * std::tanh(z / cap) : z;
    }
}

} // namespace muse_verify
#endif
