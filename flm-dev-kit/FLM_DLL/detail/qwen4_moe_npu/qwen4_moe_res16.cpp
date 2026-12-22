// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_res16.cpp
/// \brief the bf16 residual of a long pass (qwen4_moe_res16.hpp): the same operations as qwen4_moe_forward.cpp's
///        hc_combine and hc_mix (lean path), on bf16 rows
#include "qwen4_moe_res16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

#include "qwen4_moe_hct.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_xbfp.hpp"

namespace q4m::res16 {
namespace {

// copies of qwen4_moe_forward.cpp's helpers (the same roundings)
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-std::clamp(x, -80.0f, 80.0f))); }

inline __m512 exp16(__m512 x) {
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

inline __m512 sigmoid16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

inline void store_bf16x16(u16* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

inline __m512 round_store_bf16x16(u16* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
    return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u)));
}

inline float dot(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    return _mm512_reduce_add_ps(acc);
}

}  // namespace

bool on() {
    static const bool v = !(std::getenv("Q4M_RES16") && std::atoi(std::getenv("Q4M_RES16")) == 0);
    return v;
}

int min_t() {
    static const int v = std::getenv("Q4M_RES16_MIN") ? std::atoi(std::getenv("Q4M_RES16_MIN")) : 64;
    return v;
}

void narrow(u16* res16, const float* res, int T) {
    par_for((int64_t)T * HCD / 16, [&](int64_t i) { store_bf16x16(res16 + i * 16, _mm512_loadu_ps(res + i * 16)); });
}

void widen(float* res, const u16* res16, int T) {
    par_for((int64_t)T * HCD / 16, [&](int64_t i) { _mm512_storeu_ps(res + i * 16, load_bf16x16(res16 + i * 16)); });
}

void combine(u16* res, const float* out, const float* inj, int T) {
    par_for((int64_t)T * HC, [&](int64_t i) {
        const __m512 w = _mm512_set1_ps(2.0f * sigmoid(inj[i]));
        u16* r = res + i * D;
        const float* o = out + (i / HC) * D;
        for (int d = 0; d < D; d += 16) store_bf16x16(r + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(o + d), load_bf16x16(r + d)));
    });
}

namespace {

bool hct_nt() {
    static const bool v = [] { const char* e = std::getenv("Q4M_HCT_NT"); return !e || std::atoi(e) != 0; }();
    return v;
}

/// \brief hc_mix's norm sweep on the hcT path with streaming stores, units (16 tokens) [u0, u1): combine (cout), rinv
///        and xt
void hct_units(const hc_mixer& m, u16* res, int T, u8* xt, const float* cout, const float* cinj, float* rinv, uint32_t u0,
               uint32_t u1) {
    const uint32_t xt_g = q4m::hct::groups(T);
    constexpr int UB = D / 256;
    constexpr size_t QB = 256 + 4096;   // a unit's scales and q (the rest is padding, left as it is)
    par_for((int64_t)(u1 - u0) * HC, [&](int64_t k) {
            const uint32_t u = u0 + (uint32_t)(k / HC), s = (uint32_t)(k % HC);
            alignas(64) uint8_t stg[UB][QB];
            alignas(64) float row[D];
            for (uint32_t rw = 0; rw < 16; rw++) {
                const int64_t i = (int64_t)(16 * u + rw) * HC + s;
                u16* const r = res + i * D;
                __m512 ss = _mm512_setzero_ps();
                if (cout) {
                    const __m512 w = _mm512_set1_ps(2.0f * sigmoid(cinj[i]));
                    const float* o = cout + (i / HC) * D;
                    for (int d = 0; d < D; d += 16) {
                        const __m512 rv = round_store_bf16x16(r + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(o + d), load_bf16x16(r + d)));
                        _mm512_store_ps(row + d, rv);
                        ss = _mm512_fmadd_ps(rv, rv, ss);
                    }
                } else {
                    for (int d = 0; d < D; d += 16) {
                        const __m512 rv = load_bf16x16(r + d);
                        _mm512_store_ps(row + d, rv);
                        ss = _mm512_fmadd_ps(rv, rv, ss);
                    }
                }
                const float* g = m.norm + (size_t)s * D;
                const float rn = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / D + EPS);
                const __m512 inv = _mm512_set1_ps(rn);
                rinv[i] = rn;
                for (int d = 0; d < D; d += 32) {
                    const __m512 v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row + d), inv), _mm512_loadu_ps(g + d));
                    const __m512 v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row + d + 16), inv), _mm512_loadu_ps(g + d + 16));
                    q4m::hct::put32_unit(stg[d / 256], rw, (uint32_t)(d % 256) / 32, v0, v1);
                }
            }
            for (int cb = 0; cb < UB; cb++) {
                uint8_t* dst = q4m::hct::unit_at(xt, xt_g, u, s * D + 256 * cb);
                for (size_t b = 0; b < QB; b += 64)
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + b), _mm512_load_si512(reinterpret_cast<const void*>(stg[cb] + b)));
            }
        });
    _mm_sfence();
}

}  // namespace

bool hc_norm_ahead(const hc_mixer& m, u16* res, int T, mm_backend* mm, const float* cout, const float* cinj, int t1,
                   std::vector<float>& rinv) {
    if (!hct_nt() || T % 16 || t1 % 16 || t1 <= 0 || t1 > T) return false;
    u8* const xt = mm->hc_xt(T);
    if (!xt) return false;
    rinv.resize((size_t)T * HC);
    hct_units(m, res, T, xt, cout, cinj, rinv.data(), 0, (uint32_t)t1 / 16);
    return true;
}

void hc_mix(const hc_mixer& m, u16* res, int T, float* x, float* inj, int il, bool ffn, mm_backend* mm, const float* cout,
            const float* cinj, const std::function<void(const char*)>& lap, int done, std::vector<float>* rinv_done) {
    uint32_t nb = 0, rg = 16;
    u8* const xt = mm->hc_xt(T);   // mHC down transposed: xn as its Q8_0 weights
    const uint32_t xt_g = q4m::hct::groups(T);
    u8* const xq = xt ? nullptr : mm->hc_xq(T, nb, rg);
    // byte offset of token t, column col (a multiple of 8) in xq: k chunks of kc columns, each kc / 8 blocks of 8
    auto xq_off = [nb, rg](uint32_t t, uint32_t col) {
        const uint32_t kc = 32 * rg;
        return (((size_t)(col / kc) * nb + t / rg) * (kc / 8) + col % kc / 8) * (rg * q4m_xbfp::XB_ROW8) + t % rg * q4m_xbfp::XB_ROW8;
    };
    u16* const xb = xq || xt ? nullptr : mm->hc_x(T);
    if (!xt && !xq && !xb) throw std::logic_error("qwen4_moe: the bf16 residual needs the backend's hc x");
    std::vector<float> rinv_own;
    if (!done || !rinv_done) done = 0;
    if (!done) rinv_own.resize((size_t)T * HC);
    std::vector<float>& rinv = done ? *rinv_done : rinv_own;
    const int bl = il < 0 ? NL : il, mx = il < 0 ? 2 : (int)ffn;
    // hcT x of 16 tokens x a stream (its 8 units) made in a block on the stack, then its lines written whole with
    // streaming stores: no read for ownership, nothing for the sync to flush (Q4M_HCT_NT=0, or T not a multiple of 16:
    // put32() in place). The same values. done: tokens [0, done) swept already (hc_norm_ahead())
    if (xt && hct_nt() && T % 16 == 0)
        hct_units(m, res, T, xt, cout, cinj, rinv.data(), (uint32_t)done / 16, (uint32_t)T / 16);
    else
    // the combine (rounded), rms_norm() per stream and the backend's x in one sweep
    par_for((int64_t)T * HC, [&](int64_t i) {
        u16* const r = res + i * D;
        alignas(64) float row[D];
        __m512 ss = _mm512_setzero_ps();
        if (cout) {
            const __m512 w = _mm512_set1_ps(2.0f * sigmoid(cinj[i]));
            const float* o = cout + (i / HC) * D;
            for (int d = 0; d < D; d += 16) {
                const __m512 rv = round_store_bf16x16(r + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(o + d), load_bf16x16(r + d)));
                _mm512_store_ps(row + d, rv);
                ss = _mm512_fmadd_ps(rv, rv, ss);
            }
        } else {
            for (int d = 0; d < D; d += 16) {
                const __m512 rv = load_bf16x16(r + d);
                _mm512_store_ps(row + d, rv);
                ss = _mm512_fmadd_ps(rv, rv, ss);
            }
        }
        const float* g = m.norm + (size_t)(i % HC) * D;
        const float rn = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / D + EPS);
        const __m512 inv = _mm512_set1_ps(rn);
        rinv[i] = rn;
        const uint32_t qt = (uint32_t)(i / HC), qc = (uint32_t)(i % HC) * D;
        if (xt) {
            for (int d = 0; d < D; d += 32) {
                const __m512 v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row + d), inv), _mm512_loadu_ps(g + d));
                const __m512 v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row + d + 16), inv), _mm512_loadu_ps(g + d + 16));
                q4m::hct::put32(xt, xt_g, qt, qc + d, v0, v1);
            }
            return;
        }
        for (int d = 0; d < D; d += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(row + d), inv), _mm512_loadu_ps(g + d));
            if (xb) store_bf16x16(xb + i * D + d, v);
            else q4m_xbfp::put16_f32(v, xq + xq_off(qt, qc + d), xq + xq_off(qt, qc + d + 8));
        }
    });
    lap("hc_norm");
    const u16* const g16 = mm->hc_bf16(bl, mx, T);
    lap("hc_mm");
    // stream by stream, so the inject dots sum in dot()'s order
    par_for(T, [&](int t) {
        const u16* rt = res + (size_t)t * HCD;
        const u16* gt = g16 + (size_t)t * HCD;
        float* o = x + (size_t)t * D;
        __m512 ia[HC];
        for (int k = 0; k < HC; k++) ia[k] = _mm512_setzero_ps();
        const __m512 inv_hc = _mm512_set1_ps(1.0f / HC);
        for (int s = 0; s < HC; s++) {
            const __m512 inv = _mm512_set1_ps(rinv[(size_t)t * HC + s]);
            const float* nw = m.norm + (size_t)s * D;
            for (int d = 0; d < D; d += 16) {
                const __m512 xv = _mm512_mul_ps(_mm512_mul_ps(load_bf16x16(rt + s * D + d), inv), _mm512_loadu_ps(nw + d));
                const __m512 prev = s ? _mm512_loadu_ps(o + d) : _mm512_setzero_ps();
                const __m512 acc = _mm512_fmadd_ps(xv, sigmoid16(load_bf16x16(gt + s * D + d)), prev);
                _mm512_storeu_ps(o + d, s == HC - 1 ? _mm512_mul_ps(acc, inv_hc) : acc);
                if (inj)
                    for (int k = 0; k < HC; k++)
                        ia[k] = _mm512_fmadd_ps(_mm512_loadu_ps(m.inject + (size_t)k * HCD + s * D + d), xv, ia[k]);
            }
        }
        if (inj)
            for (int k = 0; k < HC; k++) inj[t * HC + k] = _mm512_reduce_add_ps(ia[k]) / HC;
    });
    lap("hc_mix");
}

}  // namespace q4m::res16
