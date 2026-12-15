// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_fe_fast.hpp
/// \brief Fast Parakeet features on the host: the same maths as parakeet_tdt_mel's exact path (preemphasis, centred STFT
///        n_fft 512 / hop 160 / Hann 400, power, 128 slaney mel filters, log(x + 2^-24), per-bin normalisation), computed
///        16 frames at a time (one frame per AVX-512 lane), the real 512-point FFT as a 256-point complex FFT of the (even,
///        odd) samples plus one untangling step, in float, with the mel filters as their non-zero bin ranges and a vector
///        log. The mean / std sums are fixed-order, so the result does not depend on the thread count.
#pragma once
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace parakeet_tdt_fe {

constexpr int NF = 512, NH = 256, BINS = 257, MELS = 128, HOP = 160, WIN = 400, LANES = 16;

struct tables {
    float window[NF];
    float tw_re[NH / 2], tw_im[NH / 2];   // e^{-2 pi i k / 256}
    float un_re[NH + 1], un_im[NH + 1];   // e^{-2 pi i k / 512}
    int bitrev[NH];
    std::vector<int> f_lo, f_hi;          // filter m: bins [f_lo, f_hi)
    std::vector<float> f_w;               // packed weights, filter after filter
    std::vector<int> f_off;
};

inline void make_tables(tables& t, const float* filters /* [128][257] */) {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < NF; i++) t.window[i] = 0.f;
    for (int i = 0; i < WIN; i++) t.window[(NF - WIN) / 2 + i] = (float)(0.5 - 0.5 * std::cos(2.0 * pi * i / (WIN - 1)));
    for (int k = 0; k < NH / 2; k++) {
        t.tw_re[k] = (float)std::cos(-2.0 * pi * k / NH);
        t.tw_im[k] = (float)std::sin(-2.0 * pi * k / NH);
    }
    for (int k = 0; k <= NH; k++) {
        t.un_re[k] = (float)std::cos(-2.0 * pi * k / NF);
        t.un_im[k] = (float)std::sin(-2.0 * pi * k / NF);
    }
    for (int i = 0; i < NH; i++) {
        int r = 0;
        for (int b = 0; b < 8; b++) r |= ((i >> b) & 1) << (7 - b);
        t.bitrev[i] = r;
    }
    t.f_lo.resize(MELS);
    t.f_hi.resize(MELS);
    t.f_off.resize(MELS);
    t.f_w.clear();
    for (int m = 0; m < MELS; m++) {
        int lo = BINS, hi = 0;
        for (int b = 0; b < BINS; b++)
            if (filters[m * BINS + b] != 0.f) lo = std::min(lo, b), hi = b + 1;
        if (hi <= lo) lo = hi = 0;
        t.f_lo[m] = lo;
        t.f_hi[m] = hi;
        t.f_off[m] = (int)t.f_w.size();
        for (int b = lo; b < hi; b++) t.f_w.push_back(filters[m * BINS + b]);
    }
}

// log(x) for x > 0: x = 2^e m, m in [0.75, 1.5); log m = 2 atanh(s), s = (m - 1) / (m + 1), |s| <= 0.2, odd series to s^11
inline __m512 vlog(__m512 x) {
    const __m512 e = _mm512_getexp_ps(x);
    __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_p75_1p5, _MM_MANT_SIGN_src);
    // getexp gives floor(log2 x); getmant in [0.75, 1.5) needs e + 1 when m < 1 was taken from the next octave
    const __mmask16 lo = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.0f), _CMP_LT_OQ);
    const __m512 ee = _mm512_mask_add_ps(e, lo, e, _mm512_set1_ps(1.0f));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 s = _mm512_div_ps(_mm512_sub_ps(m, one), _mm512_add_ps(m, one));
    const __m512 s2 = _mm512_mul_ps(s, s);
    __m512 p = _mm512_set1_ps(1.f / 11);
    p = _mm512_fmadd_ps(p, s2, _mm512_set1_ps(1.f / 9));
    p = _mm512_fmadd_ps(p, s2, _mm512_set1_ps(1.f / 7));
    p = _mm512_fmadd_ps(p, s2, _mm512_set1_ps(1.f / 5));
    p = _mm512_fmadd_ps(p, s2, _mm512_set1_ps(1.f / 3));
    p = _mm512_fmadd_ps(p, s2, one);
    const __m512 lm = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(2.f), s), p);
    return _mm512_fmadd_ps(ee, _mm512_set1_ps(0.693147180559945309f), lm);
}

// 16 frames starting at frame t0 (lanes past T are computed on zeros and dropped) -> logmel[t][128]
inline void group(const tables& tb, const float* y, long n, int t0, int T, float* out) {
    alignas(64) float fr[LANES][NF];
    alignas(64) float re[NH][LANES], im[NH][LANES];
    alignas(64) float pw[BINS][LANES];
    for (int l = 0; l < LANES; l++) {
        const long base = (long)(t0 + l) * HOP - NF / 2;
        for (int k = 0; k < NF; k++) {
            const long i = base + k;
            fr[l][k] = (t0 + l >= T || i < 0 || i >= n) ? 0.f : y[i] * tb.window[k];
        }
    }
    const __m512i lane_off = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi32(NF));
    for (int k = 0; k < NH; k++) {
        const int j = tb.bitrev[k];
        const __m512i idx = _mm512_add_epi32(lane_off, _mm512_set1_epi32(2 * j));
        _mm512_store_ps(re[k], _mm512_i32gather_ps(idx, &fr[0][0], 4));
        _mm512_store_ps(im[k], _mm512_i32gather_ps(_mm512_add_epi32(idx, _mm512_set1_epi32(1)), &fr[0][0], 4));
    }
    for (int len = 2; len <= NH; len <<= 1) {
        const int half = len / 2, step = NH / len;
        for (int i = 0; i < NH; i += len)
            for (int k = 0; k < half; k++) {
                const __m512 wr = _mm512_set1_ps(tb.tw_re[k * step]), wi = _mm512_set1_ps(tb.tw_im[k * step]);
                const int a = i + k, b = a + half;
                const __m512 br = _mm512_load_ps(re[b]), bi = _mm512_load_ps(im[b]);
                const __m512 vr = _mm512_fmsub_ps(br, wr, _mm512_mul_ps(bi, wi));
                const __m512 vi = _mm512_fmadd_ps(br, wi, _mm512_mul_ps(bi, wr));
                const __m512 ar = _mm512_load_ps(re[a]), ai = _mm512_load_ps(im[a]);
                _mm512_store_ps(re[a], _mm512_add_ps(ar, vr));
                _mm512_store_ps(im[a], _mm512_add_ps(ai, vi));
                _mm512_store_ps(re[b], _mm512_sub_ps(ar, vr));
                _mm512_store_ps(im[b], _mm512_sub_ps(ai, vi));
            }
    }
    // untangle: X[k] = (Z[k] + conj Z[N-k]) / 2 - i e^{-2 pi i k / 512} (Z[k] - conj Z[N-k]) / 2, Z[256] = Z[0]
    const __m512 half = _mm512_set1_ps(0.5f);
    for (int k = 0; k <= NH; k++) {
        const int a = k & (NH - 1), b = (NH - k) & (NH - 1);
        const __m512 zr = _mm512_load_ps(re[a]), zi = _mm512_load_ps(im[a]);
        const __m512 cr = _mm512_load_ps(re[b]), ci = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_load_ps(im[b]));
        const __m512 er = _mm512_mul_ps(half, _mm512_add_ps(zr, cr)), ei = _mm512_mul_ps(half, _mm512_add_ps(zi, ci));
        const __m512 dr = _mm512_mul_ps(half, _mm512_sub_ps(zr, cr)), di = _mm512_mul_ps(half, _mm512_sub_ps(zi, ci));
        // o = -i w d: w d = (wr dr - wi di) + i (wr di + wi dr); times -i: (wr di + wi dr) - i (wr dr - wi di)
        const __m512 wr = _mm512_set1_ps(tb.un_re[k]), wi = _mm512_set1_ps(tb.un_im[k]);
        const __m512 or_ = _mm512_fmadd_ps(wr, di, _mm512_mul_ps(wi, dr));
        const __m512 oi = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_fmsub_ps(wr, dr, _mm512_mul_ps(wi, di)));
        const __m512 xr = _mm512_add_ps(er, or_), xi = _mm512_add_ps(ei, oi);
        _mm512_store_ps(pw[k], _mm512_fmadd_ps(xr, xr, _mm512_mul_ps(xi, xi)));
    }
    const __m512 guard = _mm512_set1_ps(std::ldexp(1.0f, -24));
    alignas(64) float lm[MELS][LANES];
    for (int m = 0; m < MELS; m++) {
        __m512 s = _mm512_setzero_ps();
        const float* w = tb.f_w.data() + tb.f_off[m];
        for (int b = tb.f_lo[m]; b < tb.f_hi[m]; b++) s = _mm512_fmadd_ps(_mm512_set1_ps(*w++), _mm512_load_ps(pw[b]), s);
        _mm512_store_ps(lm[m], vlog(_mm512_add_ps(s, guard)));
    }
    for (int l = 0; l < LANES && t0 + l < T; l++)
        for (int m = 0; m < MELS; m++) out[(size_t)(t0 + l) * MELS + m] = lm[m][l];
}

/// per-bin sums over each block of BT frames of out [T][MELS] into part [blocks][MELS]: of x, or of (x - mu)^2 when mu is given
inline void block_sums(const float* out, int T, int BT, int blocks, const float* mu, double* part, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int b = 0; b < blocks; b++) {
        double* p = part + (size_t)b * MELS;
        for (int m = 0; m < MELS; m++) p[m] = 0.0;
        for (int t = b * BT; t < std::min(T, (b + 1) * BT); t++) {
            const float* r = out + (size_t)t * MELS;
            for (int m = 0; m < MELS; m++) {
                const double d = mu ? (double)(r[m] - mu[m]) : (double)r[m];
                p[m] += mu ? d * d : d;
            }
        }
    }
}

inline std::vector<float> features(const tables& tb, const float* x, size_t n, int threads) {
    const int T = (int)(n / HOP);
    std::vector<float> out((size_t)T * MELS);
    if (T == 0) return out;
    std::vector<float> y(n);
    const long chunk = 1 << 16;
    const long pieces = ((long)n + chunk - 1) / chunk;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (long c = 0; c < pieces; c++) {
        const long i0 = c * chunk, i1 = std::min<long>((long)n, i0 + chunk);
        for (long i = std::max<long>(i0, 1); i < i1; i++) y[i] = x[i] - 0.97f * x[i - 1];
    }
    y[0] = x[0];
    const int groups = (T + LANES - 1) / LANES;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int g = 0; g < groups; g++) group(tb, y.data(), (long)n, g * LANES, T, out.data());
    // per-bin mean and unbiased std over the frames: double partial sums per block of 64 frames, blocks added in order
    // (the same sums for any thread count)
    const int BT = 64, blocks = (T + BT - 1) / BT;
    std::vector<double> part((size_t)blocks * MELS);
    alignas(64) float mu[MELS], inv[MELS];
    block_sums(out.data(), T, BT, blocks, nullptr, part.data(), threads);
    for (int m = 0; m < MELS; m++) {
        double s = 0;
        for (int b = 0; b < blocks; b++) s += part[(size_t)b * MELS + m];
        mu[m] = (float)(s / T);
    }
    block_sums(out.data(), T, BT, blocks, mu, part.data(), threads);
    for (int m = 0; m < MELS; m++) {
        double q = 0;
        for (int b = 0; b < blocks; b++) q += part[(size_t)b * MELS + m];
        const float sd = T > 1 ? (float)std::sqrt(q / (T - 1)) : 0.f;
        inv[m] = 1.f / (sd + 1e-5f);
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int t = 0; t < T; t++)
        for (int v = 0; v < 8; v++) {
            float* o = out.data() + (size_t)t * MELS + 16 * v;
            _mm512_storeu_ps(o, _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(o), _mm512_load_ps(mu + 16 * v)), _mm512_load_ps(inv + 16 * v)));
        }
    return out;
}

}  // namespace parakeet_tdt_fe
