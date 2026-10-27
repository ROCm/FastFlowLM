//===- q4k_chunk.hpp - decode's Q4_K weights, as the cores read them -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
//
//===----------------------------------------------------------------------===//
//
// One chunk is 64 rows x 256 k of FLM's Q4_K (FLM_Q4NX_Converter/quant.md):
//
//   w[n][k] = S[n] s[j][n] q[n][k] + M[n] m[j][n],     j = k / 32
//
// s, m uint8; S, M bf16 (M carries the sign).  9472 B, all of it q4nx's pair
// of two 32-row blocks, rearranged:
//
//   [0, 1024)     s, m as 16 staging words: s[j][n] at meta_at(n, j),
//                 m[j][n] at meta_at(n, 8 + j)
//   [1024, 1152)  S[64] bf16
//   [1152, 1280)  M[64] bf16
//   [1280, 9472)  q, group j at 1280 + 1024 j: byte 64 v + i (v < 16,
//                 i < 64) = q[r][k] | q[r + 32][k] << 4, r = 2 v + i / 32,
//                 k = 32 j + i % 32
//
// docs/q4k_weights.md has the whole picture: every tensor's chunk order.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4k_params {

constexpr int kRows = 64, kK = 256, kGroups = 8, kGroup = 32;
constexpr int kSOff = 1024, kMOff = 1152, kQOff = 1280;
constexpr int kChunkBytes = 9472;

// The pair (two 32-row blocks side by side), what prefill's moe kernel reads:
// scales[8 j][64 n], mins[8 j][64 n] uint8, q[8 j][64 n][32 k] with k, k + 1
// in one byte (low nibble even k), S[64], M[64] bf16.
constexpr int kPairMinsOff = 512, kPairQsOff = 1024, kPairSOff = 9216,
              kPairMOff = 9344;

/// The byte of value t of row n in the s | m part: t = j for s[j], 8 + j
/// for m[j].  Staging insert r holds rows 2r, 2r+1 (32 k each); row n's 16
/// values sit at k 0..15, row n + 32's at k 16..31 of row n.
inline size_t meta_at(int n, int t) {
  return (size_t)(n % 32) / 2 * 64 + 32 * (n % 2) + 16 * (n / 32) + t;
}

/// The byte holding q[n][k]; *shift is its nibble.
inline size_t q_at(int n, int k, int *shift) {
  const int r = n % 32;
  *shift = 4 * (n / 32);
  return kQOff + (size_t)(k / kGroup) * 1024 + 64 * (r / 2) + 32 * (r % 2) +
         k % kGroup;
}

/// bytes of an M x K matrix, [M / 64 panels][K / 256 chunks]
inline size_t chunk_bytes(int M, int K) {
  return (size_t)M / kRows * (K / kK) * kChunkBytes;
}

/// One q4nx pair -> one chunk.  Exact: the same s, m, S, M and q.
inline void pair_to_chunk(uint8_t *dst, const uint8_t *pair) {
  std::memset(dst, 0, kChunkBytes);
  for (int j = 0; j < kGroups; j++)
    for (int n = 0; n < kRows; n++) {
      dst[meta_at(n, j)] = pair[j * kRows + n];
      dst[meta_at(n, 8 + j)] = pair[kPairMinsOff + j * kRows + n];
      const uint8_t *src = pair + kPairQsOff + (size_t)(j * kRows + n) * 16;
      for (int i = 0; i < kGroup; i++) {
        int shift;
        const uint8_t q = (src[i / 2] >> (4 * (i & 1))) & 15;
        dst[q_at(n, kGroup * j + i, &shift)] |= (uint8_t)(q << shift);
      }
    }
  std::memcpy(dst + kSOff, pair + kPairSOff, 2 * kRows);
  std::memcpy(dst + kMOff, pair + kPairMOff, 2 * kRows);
}

/// Two q4nx blocks (32 rows x 256 k, 4736 B: scales[8 j][32 n], mins
/// [8 j][32 n], q[256 k][32 n] with rows 2i, 2i + 1 in one byte, S[32],
/// M[32]) -> one chunk, b0 rows 0..31 and b1 rows 32..63.  Exact.
constexpr int kBlockBytes = 4736;
inline void blocks_to_chunk(uint8_t *dst, const uint8_t *b0, const uint8_t *b1) {
  std::memset(dst, 0, kChunkBytes);
  for (int h = 0; h < 2; h++) {
    const uint8_t *b = h ? b1 : b0;
    for (int r = 0; r < 32; r++) {
      const int n = 32 * h + r;
      for (int j = 0; j < kGroups; j++) {
        dst[meta_at(n, j)] = b[j * 32 + r];
        dst[meta_at(n, 8 + j)] = b[256 + j * 32 + r];
      }
      for (int k = 0; k < kK; k++) {
        int shift;
        const uint8_t q = (b[512 + k * 16 + r / 2] >> (4 * (r & 1))) & 15;
        dst[q_at(n, k, &shift)] |= (uint8_t)(q << shift);
      }
    }
    std::memcpy(dst + kSOff + 64 * h, b + 4608, 64);
    std::memcpy(dst + kMOff + 64 * h, b + 4672, 64);
  }
}

/// One chunk -> one pair (pair_to_chunk undone), for the kernels that read
/// pairs (moe_expert).
inline void chunk_to_pair(uint8_t *dst, const uint8_t *chunk) {
  std::memset(dst, 0, kChunkBytes);
  for (int j = 0; j < kGroups; j++)
    for (int n = 0; n < kRows; n++) {
      dst[j * kRows + n] = chunk[meta_at(n, j)];
      dst[kPairMinsOff + j * kRows + n] = chunk[meta_at(n, 8 + j)];
      uint8_t *row = dst + kPairQsOff + (size_t)(j * kRows + n) * 16;
      for (int i = 0; i < kGroup; i++) {
        int shift;
        const uint8_t q = (chunk[q_at(n, kGroup * j + i, &shift)] >> shift) & 15;
        row[i / 2] |= (uint8_t)(q << (4 * (i & 1)));
      }
    }
  std::memcpy(dst + kPairSOff, chunk + kSOff, 2 * kRows);
  std::memcpy(dst + kPairMOff, chunk + kMOff, 2 * kRows);
}

inline void chunks_of_pairs(uint8_t *dst, const uint8_t *src, size_t pairs) {
  for (size_t i = 0; i < pairs; i++)
    pair_to_chunk(dst + i * kChunkBytes, src + i * kChunkBytes);
}

inline float bf16_to_float(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t float_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

/// w[64][256] of a chunk, row-major.  fp32 products, as on the cores.
inline void dequant(const uint8_t *chunk, float *w) {
  const uint16_t *S = (const uint16_t *)(chunk + kSOff);
  const uint16_t *M = (const uint16_t *)(chunk + kMOff);
  for (int n = 0; n < kRows; n++)
    for (int k = 0; k < kK; k++) {
      const int j = k / kGroup;
      int shift;
      const int q = (chunk[q_at(n, k, &shift)] >> shift) & 15;
      w[n * kK + k] = bf16_to_float(S[n]) * chunk[meta_at(n, j)] * q +
                      bf16_to_float(M[n]) * chunk[meta_at(n, 8 + j)];
    }
}

/// quant.md's re-fit of eight t_j of one sign into a bf16 T and uint8 u_j,
/// T u_j ~ t_j: T = bf16 of t_max / 255 rounded away from zero, or one of the
/// next two bf16 values if it fits better.
inline void refit(const float t[8], uint16_t *T, uint8_t u[8]) {
  float tmax = 0, tsum = 0;
  for (int j = 0; j < 8; j++) {
    tmax = std::max(tmax, std::fabs(t[j]));
    tsum += t[j];
  }
  *T = 0;
  std::fill(u, u + 8, 0);
  if (tmax == 0)
    return;
  const uint16_t sign = tsum < 0 ? 0x8000 : 0;
  uint16_t base = float_to_bf16(tmax / 255.f);
  if (bf16_to_float(base) < tmax / 255.f)
    base++;
  double best = INFINITY;
  for (uint16_t c = base; c < base + 3; c++) {
    const float Tc = bf16_to_float(c | sign);
    uint8_t uc[8];
    double err = 0;
    for (int j = 0; j < 8; j++) {
      uc[j] = (uint8_t)std::clamp((int)std::lrint(t[j] / Tc), 0, 255);
      err += std::pow((double)Tc * uc[j] - t[j], 2);
    }
    if (err < best) {
      best = err;
      *T = c | sign;
      std::copy(uc, uc + 8, u);
    }
  }
}

/// w[64][ldw] (256 columns) -> one chunk: per row and group, scale and min
/// from the group's range (the min at most 0, as in llama.cpp), re-fit, then
/// q against the fitted values.
inline void quantize(uint8_t *chunk, const float *w, size_t ldw) {
  std::memset(chunk, 0, kChunkBytes);
  uint16_t *S = (uint16_t *)(chunk + kSOff), *M = (uint16_t *)(chunk + kMOff);
  for (int n = 0; n < kRows; n++) {
    const float *row = w + n * ldw;
    float scale[8], mins[8];
    for (int j = 0; j < kGroups; j++) {
      float lo = 0, hi = -INFINITY;
      for (int i = 0; i < kGroup; i++) {
        lo = std::min(lo, row[kGroup * j + i]);
        hi = std::max(hi, row[kGroup * j + i]);
      }
      scale[j] = (hi - lo) / 15;
      mins[j] = lo;
    }
    uint8_t s[8], m[8];
    refit(scale, &S[n], s);
    refit(mins, &M[n], m);
    for (int j = 0; j < kGroups; j++) {
      chunk[meta_at(n, j)] = s[j];
      chunk[meta_at(n, 8 + j)] = m[j];
      const float a = bf16_to_float(S[n]) * s[j], c = bf16_to_float(M[n]) * m[j];
      for (int i = 0; i < kGroup; i++) {
        const int k = kGroup * j + i;
        const int q = a > 0 ? std::clamp((int)std::lrint((row[k] - c) / a), 0, 15) : 0;
        int shift;
        chunk[q_at(n, k, &shift)] |= (uint8_t)(q << shift);
      }
    }
  }
}

} // namespace q4k_params
