//
// common/q8_1_ref.hpp -- CPU reference of Q8_1 (288 B / 256 values, 32B-aligned) on AIE4 (npu3).
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// C++ copy of q8_1_ref.py. Header only, host code.
// Self test: g++ -std=c++17 -O2 -DQ8_1_REF_SELF_TEST -x c++ q8_1_ref.hpp -o /tmp/t_q81 && /tmp/t_q81
//
// Layout of one 256-value group (288 B = 9 x 32 B = 72 int32 words, 32-byte aligned):
//   bytes   0..255 : int8_t qs[256]    (8 sub-blocks b=0..7 of 32 int8 values in [-127, 127])
//   bytes 256..271 : uint16_t d[8]     (8 bf16 scales: d[b] = to_bf16(max_i |x[32b+i]| / 127.0f))
//   bytes 272..287 : uint16_t s[8]     (8 bf16 sums:   s[b] = to_bf16(bf16_to_fp32(d[b]) * sum_i qs[32b+i]))
// Value: y[32b + i] = float(qs[32b + i]) * bf16_to_fp32(d[b]).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace q8_1_ref {

constexpr int BLK = 32;
constexpr int GRP = 256;
constexpr int SUBS = GRP / BLK; // 8
constexpr int GRP_BYTES = 288;  // 256 B qs + 16 B d + 16 B s

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float ftz(float a) { return std::fabs(a) < 0x1p-126f ? 0.0f : a; }

inline uint16_t to_bf16(float a) {
  uint64_t u = f2u(a);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
inline float from_bf16(uint16_t b) { return u2f((uint32_t)b << 16); }

// fp32 x[n] (n % 32 == 0) -> qs[n], d[n / 32], s[n / 32].
inline void quantize(const float *x, size_t n, int8_t *qs, uint16_t *d, uint16_t *s = nullptr) {
  for (size_t b = 0; b < n / BLK; ++b) {
    const float *v = x + b * BLK;
    float amax = 0.0f;
    for (int i = 0; i < BLK; ++i) {
      float a = ftz(v[i]);
      amax = std::max(amax, std::fabs(a));
    }
    uint16_t db = to_bf16(amax * (1.0f / 127.0f));
    float df = from_bf16(db);
    float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
    int sum_q = 0;
    for (int i = 0; i < BLK; ++i) {
      float a = ftz(v[i]);
      int q = (df > 0.0f) ? (int)std::clamp(std::nearbyint((double)((float)(a * inv_d))), -127.0, 127.0) : 0;
      qs[b * BLK + i] = (int8_t)q;
      sum_q += q;
    }
    d[b] = db;
    if (s) s[b] = to_bf16(df * (float)sum_q);
  }
}

// qs[n], d[n / 32] -> fp32 y[n].
inline void dequantize(const int8_t *qs, const uint16_t *d, size_t n, float *y) {
  for (size_t b = 0; b < n / BLK; ++b) {
    float df = from_bf16(d[b]);
    for (int i = 0; i < BLK; ++i)
      y[b * BLK + i] = ftz((float)qs[b * BLK + i] * df);
  }
}

// Pack n values (n % 256 == 0) into n / 256 groups of 288 B: [256 qs][8 bf16 d][8 bf16 s].
inline void pack288(const int8_t *qs, const uint16_t *d, const uint16_t *s, size_t n, uint8_t *out) {
  if (n % GRP != 0) throw std::invalid_argument("q8_1_ref::pack288: n must be a multiple of 256");
  const uint16_t zero_s[SUBS] = {0};
  for (size_t g = 0; g < n / GRP; ++g) {
    uint8_t *dst = out + g * GRP_BYTES;
    std::memcpy(dst, qs + g * GRP, GRP);
    std::memcpy(dst + 256, d + g * SUBS, SUBS * sizeof(uint16_t));
    std::memcpy(dst + 272, s ? (s + g * SUBS) : zero_s, SUBS * sizeof(uint16_t));
  }
}

// Unpack n / 256 groups of 288 B into qs[n], d[n / 32], and optional s[n / 32].
inline void unpack288(const uint8_t *u, size_t n, int8_t *qs, uint16_t *d, uint16_t *s = nullptr) {
  if (n % GRP != 0) throw std::invalid_argument("q8_1_ref::unpack288: n must be a multiple of 256");
  for (size_t g = 0; g < n / GRP; ++g) {
    const uint8_t *src = u + g * GRP_BYTES;
    std::memcpy(qs + g * GRP, src, GRP);
    std::memcpy(d + g * SUBS, src + 256, SUBS * sizeof(uint16_t));
    if (s) std::memcpy(s + g * SUBS, src + 272, SUBS * sizeof(uint16_t));
  }
}

// Direct unpack + dequantize of packed 288 B groups -> fp32 y[n].
inline void unpack_to_fp32(const uint8_t *u, size_t n, float *y) {
  std::vector<int8_t> qs(n);
  std::vector<uint16_t> d(n / BLK);
  unpack288(u, n, qs.data(), d.data(), nullptr);
  dequantize(qs.data(), d.data(), n, y);
}

// fp32 x[n] (n % 256 == 0) -> packed 288 B groups u and/or dequantized fp32 edge values y.
inline void round_q8_1(const float *x, size_t n, uint8_t *u, float *y) {
  std::vector<int8_t> qs(n);
  std::vector<uint16_t> d(n / BLK), s(n / BLK);
  quantize(x, n, qs.data(), d.data(), s.data());
  if (u) pack288(qs.data(), d.data(), s.data(), n, u);
  if (y) dequantize(qs.data(), d.data(), n, y);
}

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

constexpr double COS_F = 0.9999, L2_F = 1e-2;
constexpr double COS_Q8 = 0.999, L2_Q8 = 2.5e-2;

inline bool check(const char *name, const float *ref, const float *got, size_t n, bool q8_out) {
  Score sc = score(ref, got, n);
  double cmin = q8_out ? COS_Q8 : COS_F, lmax = q8_out ? L2_Q8 : L2_F;
  bool ok = sc.nonfinite == 0 && sc.cos >= cmin && sc.rel_l2 <= lmax;
  std::printf("%s cos %.7f relL2 %.3e nonfinite %zu (%s: cos>=%g l2<=%g) %s\n", name, sc.cos, sc.rel_l2,
              sc.nonfinite, q8_out ? "q8_1" : "f", cmin, lmax, ok ? "PASS" : "FAIL");
  return ok;
}

inline uint64_t fnv64(const void *p, size_t n) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 0x100000001b3ULL;
  return h;
}

} // namespace q8_1_ref

#ifdef Q8_1_REF_SELF_TEST
int main() {
  using namespace q8_1_ref;
  const size_t N = 16 * GRP;
  std::vector<float> x(N), y(N), y2(N);
  uint64_t st = 123456789ULL;
  for (size_t i = 0; i < N; ++i) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    float v = ((int32_t)(st >> 33) / (float)(1 << 29));
    if (i >= 256 && i < 288) v = 0.0f; // all-zero sub-block
    if (i == 513) v *= 25.0f;          // spike
    x[i] = v;
  }
  std::vector<uint8_t> packed(N / GRP * GRP_BYTES);
  round_q8_1(x.data(), N, packed.data(), y.data());
  unpack_to_fp32(packed.data(), N, y2.data());
  if (std::memcmp(y.data(), y2.data(), N * sizeof(float)) != 0) return 1;
  bool ok = check("q8_1_self_test", x.data(), y.data(), N, true);
  std::printf("hash packed=0x%016llx\n", (unsigned long long)fnv64(packed.data(), packed.size()));
  return ok ? 0 : 1;
}
#endif
