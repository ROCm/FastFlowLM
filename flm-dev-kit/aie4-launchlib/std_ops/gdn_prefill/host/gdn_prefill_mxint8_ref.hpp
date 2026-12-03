//===- gdn_prefill_mxint8_ref.hpp - the CPU model of the gdn_prefill_mxint8 kernel, bit for bit -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel math in the kernel's order, on the dequantized bf16 rows (the identity MX MMAC is exact). HW rules
// (measured on npu3 with single-core probes, 2026-11-24):
//   - fp32 vector mul / add: RNE, results below 2^-126 flushed (FTZ); aie::mac / msc: fused (one rounding);
//   - mac_square of bf16 into accfloat: the exact squares added one by one, each add RNE;
//   - mul(fp32 vector, float).to_vector<bf16>(): RNE to fp32, then RNE to bf16 (two roundings);
//   - reduce_add (vaddr.f): each element RNE to 2^(max field - 157), the exact sum, RNE to fp32;
//   - bf16 MMAC (32 k a vec, 64 n): each group of 16 k: Sg = max(field(vec) + field(mat)) (zeros: field 0), each
//     product RNE to 2^(Sg - 277), exact sum; G = max Sg; the group sums and the accumulator RNE to
//     L = max(2^(G - 277), ulp(acc)); the sum RNE to fp32, FTZ.
// 1 / sqrt is the kernel's Newton form (aie::invsqrt is a table unit, not modeled).
//
//===----------------------------------------------------------------------===//
#pragma once

#include "gdn_prefill_mxint8_params.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

namespace gdn_prefill_mxint8_ref {

namespace P = gdn_prefill_mxint8;
constexpr int CH = P::CHUNK, LN = P::LANES, KD = P::DK, VD = P::DV, VC = P::VC, KB = P::KB, TB = P::T;
constexpr int H = P::V_HEADS, QKH = P::QK_HEADS, CV = 2 * QKH * KD + H * VD, O_ROW = H * VD; // fp32 values of an o row (the kernel converts them to MX33)
constexpr int S0_PIECES = P::S0_PIECES; // bf16 pieces of the state for X and P (kernel make_pieces)
constexpr int SUB_MIN = 4;   // kernel SUB_MIN: rows up to max(n, SUB_MIN) are computed
static_assert(CH == LN && CH == 2 * TB && VC == 2 * LN && KB * LN == KD && VD % VC == 0);

inline uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline float fbits(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
inline float ftz(float x) { return std::fabs(x) < 0x1p-126f ? std::copysign(0.0f, x) : x; }
inline float mul(float a, float b) { return ftz(a * b); }
inline float add(float a, float b) { return ftz(a + b); }
inline float sub(float a, float b) { return ftz(a - b); }
inline float fma_(float a, float b, float c) { return ftz(std::fmaf(a, b, c)); } // c + a b, one rounding
inline uint16_t bf(float x) { const uint32_t u = bits(x); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
inline float fb(uint16_t b) { return fbits((uint32_t)b << 16); }

/// RNE of x / 2^sh (sh >= 0), symmetric in the sign.
inline int64_t rne_shift(int64_t x, int sh) {
  if (sh <= 0) return x;
  if (sh >= 62) return 0;
  const int64_t a = x < 0 ? -x : x, half = int64_t(1) << (sh - 1);
  int64_t q = a >> sh;
  const int64_t r = a & ((int64_t(1) << sh) - 1);
  if (r > half || (r == half && (q & 1))) ++q;
  return x < 0 ? -q : q;
}

/// bf16 operands as (signed 8-bit mantissa, field); field 0 counts as zero.
struct Op {
  int16_t m;
  int16_t e;
};
inline Op op(uint16_t b) {
  const int e = (b >> 7) & 0xff;
  const int m = e ? ((b & 0x7f) | 0x80) : 0;
  return {(int16_t)(b & 0x8000 ? -m : m), (int16_t)e};
}

/// One MMAC: out[n] = acc[n] + sum_k vec[k] M[n][k], n < 64, k < 32 (M row-major [64][32]); acc null: zero. out may be acc.
inline void mmac(const Op *vec, const Op *M, const float *acc, float *out) {
  for (int n = 0; n < 2 * LN; ++n) {
    const Op *m = M + n * LN;
    int64_t s[2];
    int sg[2];
    for (int g = 0; g < 2; ++g) {
      int Sg = 0;
      for (int k = g * 16; k < g * 16 + 16; ++k) Sg = std::max(Sg, vec[k].e + m[k].e);
      int64_t sum = 0;
      for (int k = g * 16; k < g * 16 + 16; ++k) {
        if (!vec[k].m || !m[k].m) continue;
        const int64_t p = (int64_t)vec[k].m * m[k].m;
        const int d = Sg - vec[k].e - m[k].e;
        sum += d <= 9 ? p * (int64_t(1) << (9 - d)) : rne_shift(p, d - 9);
      }
      s[g] = sum, sg[g] = Sg;
    }
    int lexp = std::max(sg[0], sg[1]) - 277;
    const float a = acc ? acc[n] : 0.0f;
    const uint32_t ab = bits(a);
    const int fa = (ab >> 23) & 0xff;
    if (fa) lexp = std::max(lexp, fa - 150);
    int64_t tot = rne_shift(s[0], lexp - (sg[0] - 277)) + rne_shift(s[1], lexp - (sg[1] - 277));
    if (fa) {
      const int64_t q = rne_shift((int64_t)((ab & 0x7fffffu) | 0x800000u), lexp - (fa - 150));
      tot += ab >> 31 ? -q : q;
    }
    out[n] = ftz((float)std::ldexp((double)tot, lexp));
  }
}

/// reduce_add of 32 fp32 (vaddr.f).
inline float reduce_add(const float *x) {
  int mf = 0;
  for (int i = 0; i < LN; ++i) mf = std::max(mf, (int)((bits(x[i]) >> 23) & 0xff));
  int64_t tot = 0;
  for (int i = 0; i < LN; ++i) {
    const uint32_t u = bits(x[i]);
    const int f = (u >> 23) & 0xff;
    if (!f) continue;
    const int64_t m = (u & 0x7fffffu) | 0x800000u;
    const int sh = mf - f - 7; // to units of 2^(mf - 157)
    const int64_t q = sh <= 0 ? m << -sh : rne_shift(m, sh);
    tot += u >> 31 ? -q : q;
  }
  return ftz((float)std::ldexp((double)tot, mf - 157));
}

inline float rsqrt_newton(float x) {
  const float h = mul(x, 0.5f);
  float y = fbits((uint32_t)(0x5f375a86 - ((int32_t)bits(x) >> 1)));
  for (int s = 0; s < 3; ++s) y = mul(y, fma_(-h, mul(y, y), 1.5f));
  return y;
}

inline float exp2_c(float t) {
  constexpr float R = 12582912.0f;
  t = std::min(std::max(t, -126.0f), 126.0f);
  const float m = add(t, R), f = sub(t, sub(m, R)), n127 = sub(m, R - 127.0f);
  const float p2n = fbits((uint32_t)((int32_t)n127 << 23));
  float h = 1.5403530e-4f;
  for (float c : {1.3333558e-3f, 9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f}) h = fma_(h, f, c);
  return mul(h, p2n);
}

inline float recip_1_2(float d) {
  float r = fma_(-d, 8.0f / 17.0f, 24.0f / 17.0f);
  for (int i = 0; i < 3; ++i) r = mul(r, fma_(-d, r, 2.0f));
  return r;
}

/// The X | P (or Gram) rows: out[r][n] = sum over k blocks b of MMAC(vec kq[b][r], M[b]), r < 64.
inline void mmac_rows(const Op *kq, const Op *M, float *out) {
  for (int r = 0; r < 2 * LN; ++r)
    for (int b = 0; b < KB; ++b)
      mmac(kq + (b * 2 * LN + r) * LN, M + b * 2 * LN * LN, b ? out + r * VC : nullptr, out + r * VC);
}

/// One unit (v head h, v columns c VC .. c VC + VC - 1): S [KD][VC] in place, o rows into o ([L][O_ROW], zeros before).
inline void run_unit(const uint16_t *qbf, const uint16_t *ab, float A, float dt, int L, int V, int h, int c, float *S,
                     float *o) {
  const int m = h / (H / QKH), nblk = (L + TB - 1) / TB;
  std::vector<Op> kq(KB * 2 * LN * LN), pc(S0_PIECES * KB * VC * LN), up(P::U_PIECES * VC * LN), kt(KD * LN);
  std::vector<float> xp(S0_PIECES * 2 * LN * VC), gm(2 * LN * VC), vv(CH * VC);
  float a[CH], b[CH], d[CH], beta[CH], G[CH], BG[CH], R[CH];
  const float A2 = A * 1.44269504f; // scalar fp32 mul (RNE)
  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int t0 = b0 * TB, n = std::clamp(V - t0, 0, CH);
    if (!n) continue; // zero o rows, the state as it is
    std::fill(kq.begin(), kq.end(), Op{0, 0});
    std::fill(vv.begin(), vv.end(), 0.0f);
    for (int t = 0; t < CH; ++t) a[t] = b[t] = 0.0f;
    for (int t = 0; t < n; ++t) {
      const uint16_t *row = qbf + (size_t)(t0 + t) * CV;
      const uint16_t *q = row + m * KD, *k = row + QKH * KD + m * KD, *v = row + 2 * QKH * KD + h * VD + c * VC;
      float sq[LN], sk[LN];
      for (int l = 0; l < LN; ++l) {
        sq[l] = sk[l] = 0.0f;
        for (int bb = 0; bb < KB; ++bb) {
          const float x = fb(q[bb * LN + l]), y = fb(k[bb * LN + l]);
          sq[l] = add(sq[l], x * x), sk[l] = add(sk[l], y * y);
        }
      }
      const float iq = rsqrt_newton(reduce_add(sq) + P::L2_EPS), ik = rsqrt_newton(reduce_add(sk) + P::L2_EPS);
      for (int i = 0; i < KD; ++i) {
        const int bb = i / LN, l = i % LN;
        kq[(bb * 2 * LN + t) * LN + l] = op(bf(mul(fb(k[i]), ik)));
        const float qr = fb(bf(mul(fb(q[i]), iq)));
        kq[(bb * 2 * LN + CH + t) * LN + l] = op(bf(mul(qr, P::Q_SCALE)));
      }
      for (int j = 0; j < VC; ++j) vv[t * VC + j] = fb(v[j]);
      a[t] = fb(ab[(size_t)(t0 + t) * 2 * H + h]);
      b[t] = fb(ab[(size_t)(t0 + t) * 2 * H + H + h]);
    }
    // gates
    for (int t = 0; t < CH; ++t) {
      const float x = add(a[t], dt);
      const float e = exp2_c(mul(std::min(x, -x), 1.44269504f));
      const float half = mul(e, 0.5f), s = mul(half, recip_1_2(add(half, 1.0f))), s2 = mul(s, s);
      float p = 1.0f / 11;
      for (float cc : {1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f}) p = fma_(p, s2, cc);
      const float sp = add(std::max(x, 0.0f), mul(mul(p, s), 2.0f));
      d[t] = exp2_c(mul(sp, A2));
      const float eb = exp2_c(mul(std::min(b[t], -b[t]), 1.44269504f)), r = recip_1_2(add(eb, 1.0f));
      beta[t] = b[t] < 0.0f ? mul(eb, r) : r;
      if (t >= n) d[t] = 1.0f, beta[t] = 0.0f;
    }
    float gp[CH], rs[CH];
    for (int t = 0; t < CH; ++t) gp[t] = d[t], rs[t] = t + 1 < CH ? d[t + 1] : 1.0f;
    for (int st = 1; st < CH; st *= 2) {
      float g2[CH], r2[CH];
      for (int t = 0; t < CH; ++t) {
        g2[t] = mul(gp[t], t >= st ? gp[t - st] : 1.0f);
        r2[t] = mul(rs[t], t + st < CH ? rs[t + st] : 1.0f);
      }
      std::memcpy(gp, g2, sizeof gp), std::memcpy(rs, r2, sizeof rs);
    }
    for (int t = 0; t < CH; ++t) G[t] = gp[t], R[t] = rs[t], BG[t] = mul(beta[t], gp[t]);
    // the state pieces [KB][VC v][LN k], X | P of each piece
    for (int k = 0; k < KD; ++k)
      for (int v = 0; v < VC; ++v) {
        float x = S[k * VC + v];
        for (int p = 0; p < S0_PIECES; ++p) {
          const uint16_t q = bf(x);
          pc[((p * KB + k / LN) * VC + v) * LN + k % LN] = op(q);
          x = sub(x, fb(q));
        }
      }
    for (int p = 0; p < S0_PIECES; ++p) mmac_rows(kq.data(), pc.data() + p * KB * VC * LN, xp.data() + p * 2 * LN * VC);
    float *X = xp.data(), *Pr = xp.data() + CH * VC; // the rows of piece 0 (the kernel's xp)
    const int nn = std::max(n, SUB_MIN);
    for (int t = 0; t < nn; ++t)
      for (int v = 0; v < VC; ++v) {
        float y = mul(vv[t * VC + v], beta[t]), ps = Pr[t * VC + v];
        y = fma_(-X[t * VC + v], BG[t], y);
        for (int p = 1; p < S0_PIECES; ++p) {
          y = fma_(-xp[(p * 2 * LN + t) * VC + v], BG[t], y);
          ps = add(ps, xp[(p * 2 * LN + CH + t) * VC + v]);
        }
        X[t * VC + v] = y;
        Pr[t * VC + v] = mul(ps, G[t]);
      }
    // Gram and the coefficient rows
    mmac_rows(kq.data(), kq.data(), gm.data());
    {
      float e[LN] = {};
      for (int i = 0; i < nn; ++i) {
        float *gk = gm.data() + i * VC, *gq = gm.data() + (CH + i) * VC;
        float ep[LN];
        for (int j = 0; j < LN; ++j) ep[j] = mul(e[j], d[i]);
        for (int j = 0; j < LN; ++j) e[j] = add(ep[j], j == i ? 1.0f : 0.0f);
        gq[CH] = gq[i];
        for (int j = 0; j < LN; ++j) gk[j] = mul(mul(ep[j], beta[i]), gk[j]), gq[j] = mul(ep[j], gq[j]);
      }
    }
    // the forward substitution, in place
    for (int i = 0; i < n; ++i) {
      const float *ca = gm.data() + i * VC, *cq = gm.data() + (CH + i) * VC;
      const int jn = i < SUB_MIN ? SUB_MIN : (i + 1) & ~1;
      float u[VC], ov[VC];
      for (int v = 0; v < VC; ++v) u[v] = X[i * VC + v], ov[v] = Pr[i * VC + v];
      for (int j = 0; j < jn; ++j)
        for (int v = 0; v < VC; ++v) {
          u[v] = fma_(-X[j * VC + v], ca[j], u[v]);
          ov[v] = fma_(X[j * VC + v], cq[j], ov[v]);
        }
      for (int v = 0; v < VC; ++v) X[i * VC + v] = u[v], Pr[i * VC + v] = fma_(u[v], cq[CH], ov[v]);
    }
    for (int t = 0; t < CH && t0 + t < L; ++t)
      for (int v = 0; v < VC; ++v) o[(size_t)(t0 + t) * O_ROW + h * VD + c * VC + v] = Pr[t * VC + v];
    // the state update: S = G_C S + K^^T U', u'_t = R_t u_t in U_PIECES bf16 pieces
    for (int t = 0; t < CH; ++t)
      for (int v = 0; v < VC; ++v) {
        float x = mul(X[t * VC + v], R[t]);
        for (int p = 0; p < P::U_PIECES; ++p) {
          const uint16_t q = bf(x);
          up[(p * VC + v) * LN + t] = op(q);
          x = sub(x, fb(q));
        }
      }
    for (int k = 0; k < KD; ++k)
      for (int t = 0; t < CH; ++t) kt[k * LN + t] = kq[((k / LN) * 2 * LN + t) * LN + k % LN];
    for (int i = 0; i < KD * VC; ++i) S[i] = mul(S[i], G[CH - 1]);
    for (int k = 0; k < KD; ++k)
      for (int p = 0; p < P::U_PIECES; ++p) mmac(kt.data() + k * LN, up.data() + p * VC * LN, S + k * VC, S + k * VC);
  }
}

/// All units: qbf [L][CV] (dequantized rows), ab [L][2 H] bf16, A, dt [H]; S [H][KD][VD] (model order) in place;
/// o [L][O_ROW] fp32, before the MX33 conversion (all rows written). V: the valid tokens (rows from V on: null tokens, zero o rows).
inline void run(const uint16_t *qbf, const uint16_t *ab, const float *A, const float *dt, int L, int V, float *S,
                float *o) {
  std::fill(o, o + (size_t)L * O_ROW, 0.0f);
#pragma omp parallel for num_threads(16) schedule(dynamic)
  for (int u = 0; u < H * (VD / VC); ++u) {
    const int h = u / (VD / VC), c = u % (VD / VC);
    std::vector<float> s(KD * VC);
    for (int k = 0; k < KD; ++k)
      for (int v = 0; v < VC; ++v) s[k * VC + v] = S[((size_t)h * KD + k) * VD + c * VC + v];
    run_unit(qbf, ab, A[h], dt[h], L, V, h, c, s.data(), o);
    for (int k = 0; k < KD; ++k)
      for (int v = 0; v < VC; ++v) S[((size_t)h * KD + k) * VD + c * VC + v] = s[k * VC + v];
  }
}

} // namespace gdn_prefill_mxint8_ref

#pragma GCC pop_options
