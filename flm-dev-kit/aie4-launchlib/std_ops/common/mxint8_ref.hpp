//
// common/mxint8_ref.hpp -- the CPU reference of MXINT8 on AIE4 (npu3), bit-exact to HW.
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// C++ copy of mxint8_ref.py (the rules are in its docstring). Header only, host code.
// Self test: g++ -std=c++17 -O2 -DMXINT8_REF_SELF_TEST -x c++ mxint8_ref.hpp -o t && ./t
// Block: E8M0 E + 32 int8 m, value = m / 64 * 2^(E - 127). Needs the default FP rounding (RNE).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mxint8_ref {

constexpr int BLK = 32;
constexpr int NAN_E = 255;

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float ftz(float a) { return std::fabs(a) < 0x1p-126f ? 0.0f : a; }

// fp32 x[n] (n % 32 == 0) -> m[n], E[n / 32]. The HW conv rule (DAZ, E = max field, clamp +-127).
inline void quantize(const float *x, size_t n, int8_t *m, uint8_t *E) {
  for (size_t b = 0; b < n / BLK; b++) {
    const float *v = x + b * BLK;
    int e = 0; bool nan = false;
    for (int i = 0; i < BLK; i++) {
      uint32_t u = f2u(v[i]); int ef = (u >> 23) & 0xFF;
      if (ef == 255 && (u & 0x7FFFFF)) nan = true;
      e = std::max(e, ef == 255 ? 254 : ef);
    }
    if (nan) e = NAN_E;
    E[b] = (uint8_t)e;
    for (int i = 0; i < BLK; i++) {
      uint32_t u = f2u(v[i]); int ef = (u >> 23) & 0xFF;
      double q;
      if (ef == 255) q = (u >> 31) ? -127 : 127;
      else q = std::clamp(std::nearbyint((ef ? (double)v[i] : 0.0) * std::ldexp(1.0, 133 - e)), -127.0, 127.0);
      m[b * BLK + i] = (int8_t)q;
    }
  }
}

// m[n], E[n / 32] -> fp32 y[n]. Output denormals -> +0. E = 255 -> NaN (not HW-tested).
inline void dequantize(const int8_t *m, const uint8_t *E, size_t n, float *y) {
  for (size_t i = 0; i < n; i++) {
    int e = E[i / BLK];
    y[i] = e == NAN_E ? NAN : ftz((float)(m[i] / 64.0 * std::ldexp(1.0, e - 127)));
  }
}

// fp32 -> bf16 bits, RNE (finite values).
inline uint16_t to_bf16(float a) {
  uint64_t u = f2u(a);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// m[n], E[n / 32] -> n / 32 blocks of 33 B: [E][32 m].
inline void pack33(const int8_t *m, const uint8_t *E, size_t n, uint8_t *out) {
  for (size_t b = 0; b < n / BLK; b++) {
    out[b * 33] = E[b];
    std::memcpy(out + b * 33 + 1, m + b * BLK, BLK);
  }
}

// 36 B units 4 x [E][8 m] (conv output) -> m[n], E[n / 32].
inline void unpack36(const uint8_t *u, size_t n, int8_t *m, uint8_t *E) {
  for (size_t b = 0; b < n / BLK; b++) {
    E[b] = u[b * 36];
    for (int j = 0; j < 4; j++) std::memcpy(m + b * BLK + j * 8, u + b * 36 + j * 9 + 1, 8);
  }
}

// m[n], E[n / 32] -> n / 32 units of 36 B: 4 x [E][8 m] (the MX36 edge, E written 4 times).
inline void pack36(const int8_t *m, const uint8_t *E, size_t n, uint8_t *u) {
  for (size_t b = 0; b < n / BLK; b++)
    for (int j = 0; j < 4; j++) {
      u[b * 36 + j * 9] = E[b];
      std::memcpy(u + b * 36 + j * 9 + 1, m + b * BLK + j * 8, 8);
    }
}

// fp32 x[n] -> MX36 edge bytes and the fp32 values that the edge holds (the reference of an MX output).
inline void round_mx36(const float *x, size_t n, uint8_t *u, float *y) {
  std::vector<int8_t> m(n); std::vector<uint8_t> E(n / BLK);
  quantize(x, n, m.data(), E.data());
  if (u) pack36(m.data(), E.data(), n, u);
  if (y) dequantize(m.data(), E.data(), n, y);
}

// Tolerance check (user, 2026-11-25): mx ops need not be bit-exact. Compare with an fp32 CPU reference.
struct Score { double cos, rel_l2; size_t nonfinite; };
inline Score score(const float *ref, const float *got, size_t n) {
  double d = 0, rr = 0, gg = 0, rg = 0; size_t bad = 0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(got[i])) { bad++; continue; }
    double a = ref[i], b = got[i];
    rr += a * a; gg += b * b; rg += a * b; d += (a - b) * (a - b);
  }
  double c = (rr == 0 && gg == 0) ? 1.0 : rg / std::sqrt(std::max(rr * gg, 1e-300));
  return {c, rr == 0 ? std::sqrt(d) : std::sqrt(d / rr), bad};
}
constexpr double COS_F = 0.9999, L2_F = 1e-2;   // bf16 or fp32 outputs
constexpr double COS_MX = 0.999, L2_MX = 3e-2;  // MX outputs (36 B edge, 33 B cache)
// Print one line "<name> cos .. relL2 .. PASS|FAIL" and return the result.
inline bool check(const char *name, const float *ref, const float *got, size_t n, bool mx_out) {
  Score s = score(ref, got, n);
  double cmin = mx_out ? COS_MX : COS_F, lmax = mx_out ? L2_MX : L2_F;
  bool ok = s.nonfinite == 0 && s.cos >= cmin && s.rel_l2 <= lmax;
  std::printf("%s cos %.7f relL2 %.3e nonfinite %zu (%s: cos>=%g l2<=%g) %s\n", name, s.cos, s.rel_l2,
              s.nonfinite, mx_out ? "mx" : "f", cmin, lmax, ok ? "PASS" : "FAIL");
  return ok;
}

// C[M][N] = A[M][K] x B[N][K]^T with the MX MMAC numerics. Ae[M][K/32], Be[N][K/32]. K % 64 == 0.
inline void mx_matmul(const int8_t *Am, const uint8_t *Ae, const int8_t *Bm, const uint8_t *Be,
                      int M, int N, int K, float *C) {
  const int KB = K / BLK;
  for (int r = 0; r < M; r++)
    for (int c = 0; c < N; c++) {
      double acc = 0;
      for (int k = 0; k < K / 64; k++) {
        int S[2], G[8];
        for (int b = 0; b < 2; b++) S[b] = Ae[r * KB + 2 * k + b] + Be[c * KB + 2 * k + b];
        for (int g = 0; g < 8; g++) {
          G[g] = 0;
          for (int i = 0; i < 8; i++) {
            int kk = 64 * k + 8 * g + i;
            G[g] += Am[r * K + kk] * Bm[c * K + kk];
          }
        }
        int lsb = std::max(S[0], S[1]) - 277;
        if (acc != 0) { int e; std::frexp(acc, &e); lsb = std::max(lsb, e - 24); }
        double t = 0;
        for (int g = 0; g < 8; g++) t += std::nearbyint(G[g] * std::ldexp(1.0, S[g / 4] - 266 - lsb));
        double a = std::nearbyint(std::ldexp(acc, -lsb)) + t;
        acc = ftz((float)std::ldexp(a, lsb));
      }
      C[r * N + c] = (float)acc;
    }
}

// ---- self test: the same LCG inputs and HW golden hashes as mxint8_ref.py ----
struct Lcg {
  uint64_t s;
  explicit Lcg(uint64_t seed) : s(seed) {}
  uint64_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return s >> 33; }
};

inline uint64_t fnv64(const void *p, size_t n) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 0x100000001b3ULL;
  return h;
}

inline std::vector<float> gen_quant_input(int nblk = 128, uint64_t seed = 1) {
  Lcg r(seed); std::vector<float> x(nblk * BLK);
  for (int b = 0; b < nblk; b++) {
    int kind = b % 4, s = (int)(r.next() % 61) - 30;
    for (int i = 0; i < BLK; i++) {
      uint64_t u = r.next(); uint32_t w;
      if (kind == 0) w = (uint32_t)((u << 1) | (r.next() & 1));
      else if (kind == 1) w = ((uint32_t)u & 0x807FFFFF) | (uint32_t)((r.next() % 4) << 23);
      else if (kind == 2) w = f2u((float)(((int)(u % 2001) - 1000) / 1000.0 * std::ldexp(1.0, s)));
      else w = f2u(i == 0 ? 64.0f : (float)(((int)(u % 256) - 128) + 0.5));
      x[b * BLK + i] = u2f(w);
    }
  }
  return x;
}

inline void gen_mx(Lcg &r, int R, int K, std::vector<int8_t> &m, std::vector<uint8_t> &e) {
  m.resize(R * K); e.resize(R * K / BLK);
  for (auto &v : m) v = (int8_t)((int)(r.next() % 255) - 127);
  for (auto &v : e) v = (uint8_t)(107 + r.next() % 41);
  for (size_t j = 0; j < e.size(); j += 7) std::fill(m.begin() + j * BLK, m.begin() + (j + 1) * BLK, 0);
}

constexpr uint64_t HASH_QUANT = 0x92f5e0e0eb80e002ULL;  // HW quant a4 kernel (2026-11-19)
constexpr uint64_t HASH_MM = 0xf687c0daedb5981fULL;     // HW MX MMAC asm tile 64x256x64
constexpr uint64_t HASH_DEQ = 0x8b8bd982dcf07801ULL;    // HW identity-MMAC deq 64x64

inline bool self_test(bool verbose = true) {
  auto x = gen_quant_input();
  std::vector<int8_t> m(x.size()); std::vector<uint8_t> E(x.size() / BLK), q(x.size() / BLK * 33);
  quantize(x.data(), x.size(), m.data(), E.data());
  pack33(m.data(), E.data(), x.size(), q.data());
  uint64_t hq = fnv64(q.data(), q.size());
  const int M = 64, K = 256, N = 64;
  Lcg r(2); std::vector<int8_t> Am, Bm; std::vector<uint8_t> Ae, Be;
  gen_mx(r, M, K, Am, Ae); gen_mx(r, N, K, Bm, Be);
  std::vector<float> C(M * N), D(M * 64);
  mx_matmul(Am.data(), Ae.data(), Bm.data(), Be.data(), M, N, K, C.data());
  uint64_t hm = fnv64(C.data(), C.size() * 4);
  std::vector<int8_t> a(M * 64); std::vector<uint8_t> ae(M * 2);
  for (int i = 0; i < M; i++) {
    std::memcpy(&a[i * 64], &Am[i * K], 64);
    ae[2 * i] = Ae[i * K / BLK]; ae[2 * i + 1] = Ae[i * K / BLK + 1];
  }
  dequantize(a.data(), ae.data(), a.size(), D.data());
  uint64_t hd = fnv64(D.data(), D.size() * 4);
  std::vector<uint8_t> u(x.size() / BLK * 36), E2(E.size()); std::vector<int8_t> m2(x.size());
  pack36(m.data(), E.data(), x.size(), u.data());
  unpack36(u.data(), x.size(), m2.data(), E2.data());
  bool rt = m2 == m && E2 == E;
  std::vector<float> g(D); for (auto &v : g) v *= 1.001f;
  bool tol = check("tol", D.data(), g.data(), D.size(), true);
  bool ok = hq == HASH_QUANT && hm == HASH_MM && hd == HASH_DEQ && rt && tol;
  if (verbose) std::printf("pack36 round trip %s\n", rt ? "OK" : "FAIL");
  if (verbose)
    std::printf("quant %016llx %s\nmm    %016llx %s\ndeq   %016llx %s\n", (unsigned long long)hq,
                hq == HASH_QUANT ? "OK" : "FAIL", (unsigned long long)hm, hm == HASH_MM ? "OK" : "FAIL",
                (unsigned long long)hd, hd == HASH_DEQ ? "OK" : "FAIL");
  return ok;
}

}  // namespace mxint8_ref

#ifdef MXINT8_REF_SELF_TEST
int main() { return mxint8_ref::self_test() ? 0 : 1; }
#endif
