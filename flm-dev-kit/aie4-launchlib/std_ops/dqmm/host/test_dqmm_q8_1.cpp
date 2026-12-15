//===- test_dqmm_q8_1.cpp - dqmm_q8_1 on the NPU against the CPU Q8_1 & BF16 references -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per case (K, L, N, GLU): 1 cold call + --calls reruns (y poisoned before timed runs), warm median of 3 runlists.
// Checks both:
//   1. Core-path reference (bf16(dequant_q8_1(x)) * bf16_dequant(W)): bit-exact / 0.99999+ on ybf, >= 0.9995 on Q8_1 y.
//   2. End-to-end quality against golden BF16 op reference (bf16(x) * bf16_dequant(W)).
//   3. Mixed runlist bit-identical hash check against single runs.
//   4. Batched MoE jobs (64-row and 32-row jobs, gate|up GLU N=1024 -> N_out=512 and down K=512 -> N=2048).
//   5. --ab: Step 1 gatekeeper comparison of K1 (NPU Q8_1->BF16 MMAC.f) vs K2a (K=64 MMAC.i) vs K2b (K=128 MMAC.i) vs MX33.
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_q8_1_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "q8_1_ref.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace {

void random_chunks(uint8_t *w, size_t bytes, uint64_t seed, float scale) {
  for (size_t i = 0; i < bytes / q4kc::kChunkBytes; ++i) {
    uint8_t *ch = w + i * q4kc::kChunkBytes;
    uint64_t s = seed ^ (i * 0x9E3779B97F4A7C15ull) ^ 0xD1B54A32D192ED03ull;
    for (int b = 0; b < q4kc::kChunkBytes; b += 8) {
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      std::memcpy(ch + b, &s, 8);
    }
    for (int b = 0; b < q4kc::kSOff; ++b) ch[b] &= 63;
    uint16_t *S = (uint16_t *)(ch + q4kc::kSOff), *M = (uint16_t *)(ch + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      S[n] = q4kc::float_to_bf16(scale * 0.0004f * (1 + (S[n] & 15)));
      M[n] = q4kc::float_to_bf16(-scale * 0.002f * (1 + (M[n] & 15)));
    }
  }
}

float silu_bf16(uint16_t gb, uint16_t ub) {
  float g = cpux::from_bf16(gb), u = cpux::from_bf16(ub);
  float sig = 1.0f / (1.0f + std::exp(-g));
  float s = cpux::round_to_bf16(g * sig);
  return cpux::round_to_bf16(s * u);
}

// Exact hardware-matching common-denominator G in {64, 128, 256} INT8 MMAC.i reference (Q14 X rescale, fp32 dx/dw):
void q8i_hw_matmul(const uint8_t *x_q8_rows, const std::vector<int> &rows_idx, const uint8_t *w_q4k, int N, int K, int G,
                   std::vector<uint16_t> &out_bf16) {
  const int R = (int)rows_idx.size();
  const int kcs = K / 256, ng_c = 256 / G, m_sub = G / 32;
  std::vector<float> Wf((size_t)N * K);
#pragma omp parallel for
  for (int p = 0; p < N / 64; ++p)
    for (int kc = 0; kc < kcs; ++kc) {
      const uint8_t *ch = w_q4k + ((size_t)p * kcs + kc) * q4kc::kChunkBytes;
      const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
      for (int n = 0; n < 64; ++n)
        for (int j = 0; j < 8; ++j) {
          const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, j)]);
          const float c = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + j)]);
          const float c2 = c - 128.0f * a;
          for (int i = 0; i < 32; ++i) {
            int sh;
            const int q = (ch[q4kc::q_at(n, 32 * j + i, &sh)] >> sh) & 15;
            Wf[((size_t)p * 64 + n) * K + kc * 256 + 32 * j + i] = cpux::round_to_bf16((128 + q) * a + c2);
          }
        }
    }
  const int NG = K / G;
  std::vector<int8_t> Xq((size_t)R * K), Wq((size_t)N * K);
  std::vector<float> Xd((size_t)R * NG), Wd((size_t)N * NG);
  const size_t x_row_bytes = (size_t)kcs * q8_1_ref::GRP_BYTES;
  for (int ri = 0; ri < R; ++ri) {
    const uint8_t *xrow = x_q8_rows + (size_t)rows_idx[ri] * x_row_bytes;
    for (int kc = 0; kc < kcs; ++kc) {
      const uint8_t *grp = xrow + (size_t)kc * q8_1_ref::GRP_BYTES;
      const uint16_t *dp = (const uint16_t *)(grp + 256);
      float df[8];
      for (int b = 0; b < 8; ++b) df[b] = q8_1_ref::from_bf16(dp[b]);
      for (int g = 0; g < ng_c; ++g) {
        const int b0 = g * m_sub;
        float D = df[b0];
        for (int sb = 1; sb < m_sub; ++sb) D = std::max(D, df[b0 + sb]);
        Xd[(size_t)ri * NG + kc * ng_c + g] = D;
        const float scale_q14 = (D > 0.0f) ? (16384.0f / D) : 0.0f;
        for (int sb = 0; sb < m_sub; ++sb) {
          const int b = b0 + sb;
          int ratio = std::min(16384, (int)(df[b] * scale_q14 + 0.5f));
          const int8_t *qs = (const int8_t *)(grp + b * 32);
          for (int i = 0; i < 32; ++i) {
            int prod = (int)qs[i] * ratio;
            float qf = (float)prod / 16384.0f;
            Xq[(size_t)ri * K + kc * 256 + b * 32 + i] = (int8_t)std::clamp((int)std::nearbyint(qf), -127, 127);
          }
        }
      }
    }
  }
#pragma omp parallel for
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < NG; ++g) {
      float am = 0.0f;
      for (int i = 0; i < G; ++i) am = std::max(am, std::fabs(Wf[(size_t)n * K + g * G + i]));
      float d = am * (1.0f / 127.0f);
      Wd[(size_t)n * NG + g] = d;
      float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      for (int i = 0; i < G; ++i)
        Wq[(size_t)n * K + g * G + i] = (int8_t)std::clamp((int)std::nearbyint(Wf[(size_t)n * K + g * G + i] * inv), -127, 127);
    }
  out_bf16.resize((size_t)R * N);
#pragma omp parallel for
  for (int ri = 0; ri < R; ++ri)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int g = 0; g < NG; ++g) {
        int32_t isum = 0;
        for (int i = 0; i < G; ++i)
          isum += (int32_t)Xq[(size_t)ri * K + g * G + i] * (int32_t)Wq[(size_t)n * K + g * G + i];
        acc += ((float)isum * Xd[(size_t)ri * NG + g]) * Wd[(size_t)n * NG + g];
      }
      out_bf16[(size_t)ri * N + n] = cpux::to_bf16(acc);
    }
}

// Common-denominator K=G (64 or 128) INT8 MMAC.i + vmac.f #796 reference for Step 1 A/B comparison:
void common_denom_int8_matmul(const float *x_q8_deq, const uint8_t *w_q4k, int R, int N, int K, int G, float *out) {
  const int kcs = K / 256;
  std::vector<float> Wf((size_t)N * K);
#pragma omp parallel for
  for (int p = 0; p < N / 64; ++p)
    for (int kc = 0; kc < kcs; ++kc) {
      const uint8_t *ch = w_q4k + ((size_t)p * kcs + kc) * q4kc::kChunkBytes;
      const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
      for (int n = 0; n < 64; ++n)
        for (int j = 0; j < 8; ++j) {
          const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, j)]);
          const float c = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + j)]);
          const float c2 = c - 128.0f * a;
          for (int i = 0; i < 32; ++i) {
            int sh;
            const int q = (ch[q4kc::q_at(n, 32 * j + i, &sh)] >> sh) & 15;
            Wf[((size_t)p * 64 + n) * K + kc * 256 + 32 * j + i] = cpux::round_to_bf16((128 + q) * a + c2);
          }
        }
    }
  const int NG = K / G;
  std::vector<int8_t> Xq((size_t)R * K), Wq((size_t)N * K);
  std::vector<float> Xd((size_t)R * NG), Wd((size_t)N * NG);
  for (int r = 0; r < R; ++r)
    for (int g = 0; g < NG; ++g) {
      float am = 0.0f;
      for (int i = 0; i < G; ++i) am = std::max(am, std::fabs(x_q8_deq[(size_t)r * K + g * G + i]));
      float d = q8_1_ref::from_bf16(q8_1_ref::to_bf16(am / 127.0f));
      Xd[(size_t)r * NG + g] = d;
      float inv = d > 0 ? 1.0f / d : 0.0f;
      for (int i = 0; i < G; ++i)
        Xq[(size_t)r * K + g * G + i] = (int8_t)std::clamp((int)std::nearbyint(x_q8_deq[(size_t)r * K + g * G + i] * inv), -127, 127);
    }
#pragma omp parallel for
  for (int n = 0; n < N; ++n)
    for (int g = 0; g < NG; ++g) {
      float am = 0.0f;
      for (int i = 0; i < G; ++i) am = std::max(am, std::fabs(Wf[(size_t)n * K + g * G + i]));
      float d = q8_1_ref::from_bf16(q8_1_ref::to_bf16(am / 127.0f));
      Wd[(size_t)n * NG + g] = d;
      float inv = d > 0 ? 1.0f / d : 0.0f;
      for (int i = 0; i < G; ++i)
        Wq[(size_t)n * K + g * G + i] = (int8_t)std::clamp((int)std::nearbyint(Wf[(size_t)n * K + g * G + i] * inv), -127, 127);
    }
#pragma omp parallel for
  for (int r = 0; r < R; ++r)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int g = 0; g < NG; ++g) {
        int32_t isum = 0;
        for (int i = 0; i < G; ++i)
          isum += (int32_t)Xq[(size_t)r * K + g * G + i] * (int32_t)Wq[(size_t)n * K + g * G + i];
        acc += (float)isum * (Xd[(size_t)r * NG + g] * Wd[(size_t)n * NG + g]);
      }
      out[(size_t)r * N + n] = acc;
    }
}

uint64_t hash_bytes_ptr(const uint8_t *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct Case {
  int K, L, N;
  bool glu, k_parts = false, ybf = false;
  int rows = 0;
  size_t y_bytes = 0;
  std::string key;
  xrt::bo w, x, y;
  std::vector<int> check;
  std::vector<float> ref_core;
  std::vector<float> ref_bf16;
  std::vector<float> y_k64, y_k128, y_mx33;
  double us = 0.0;
  uint64_t h = 0;
};

struct MoeCase {
  int job_rows = 64, n_jobs = 6;
  size_t h_bytes = 0, y_bytes = 0;
  xrt::bo x_bo, h_bo, y_bo;
  std::vector<xrt::bo> w_gu, w_dn;
  std::vector<float> y_ref;
  std::string name;
};

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20;
  std::string prog = "auto";
  bool run_moe = true, run_ab = false;
  std::string cases_arg;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--prog") prog = argv[i + 1];
    else if (o == "--moe") run_moe = std::atoi(argv[i + 1]) != 0;
    else if (o == "--ab") run_ab = std::atoi(argv[i + 1]) != 0;
    else if (o == "--cases") cases_arg = argv[i + 1];
  }
  const std::string pkg_dir = package + "/" + dqmm_q8::PKG_NAME + "/dqmm_q8";
  if (!std::filesystem::exists(pkg_dir)) {
    std::printf("skipped: no program %s\n", pkg_dir.c_str());
    return 0;
  }

  struct Spec {
    int K, L, N;
    bool glu, ybf = false;
  };
  std::vector<Spec> specs = {
      // dqmm_q8 shapes (including cg=1 N=256, cg=2 N=512 & glu N=1024, cg=4 N>=1024, ybf, streamed-K K=9216):
      {2048, 1, 2048, false},    {2048, 33, 2048, false},   {2048, 64, 2048, false},
      {2048, 64, 512, false},    {2048, 64, 256, false},    {512, 64, 2048, false},
      {4096, 64, 2048, false},   {2048, 1, 1024, true},     {2048, 64, 1024, true},
      {2048, 64, 2048, true},    {2048, 1, 256, false, true}, {2048, 64, 4096, false, true},
      {9216, 64, 2048, false},
      // dqmm_q8s shapes (L=256 lb=1, L=512 lb=2, K=2048/4096/8192, plain, GLU, ybf, Qwen3.6 projections):
      {2048, 256, 2048, false},  {2048, 512, 8192, false},  {2048, 512, 9216, false},
      {4096, 512, 2048, false},  {8192, 256, 2048, false},  {2048, 512, 1024, true},
      {2048, 512, 256, false, true},
  };
  if (!cases_arg.empty()) {
    specs.clear();
    for (size_t at = 0; at < cases_arg.size();) {
      size_t end = cases_arg.find(',', at);
      if (end == std::string::npos) end = cases_arg.size();
      Spec sp{};
      int g = 0, yb = 0;
      int nread = std::sscanf(cases_arg.substr(at, end - at).c_str(), "%d:%d:%d:%d:%d", &sp.K, &sp.L, &sp.N, &g, &yb);
      if (nread >= 4) {
        sp.glu = g != 0, sp.ybf = (nread >= 5 ? yb != 0 : false);
        specs.push_back(sp);
      }
      at = end + 1;
    }
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};

  // Compute all CPU references BEFORE npu.build() and timed NPU runs:
  std::vector<Case> cases;
  std::map<std::pair<int, int>, xrt::bo> weights;
  for (const Spec &sp : specs) {
    if (prog == "q8s" && (dqmm_q8s::sub_split(sp.K).k_subs <= 0 || sp.N % dqmm_q8s::unit_cols(sp.glu, sp.ybf))) continue;
    Case c;
    c.K = sp.K, c.L = sp.L, c.N = sp.N, c.glu = sp.glu, c.ybf = sp.ybf;
    c.k_parts = (prog == "k") || (sp.K > dqmm_q8::X_K);
    c.rows = prog == "q8s" ? dqmm_q8s::linear_rows(sp.K, sp.L, sp.glu, sp.ybf)
           : prog == "q8" || prog == "k" ? dqmm_q8::linear_rows(sp.K, sp.L, sp.glu, c.k_parts)
                                         : dqmm_q8_1::linear_rows(sp.K, sp.L, sp.N, sp.glu, sp.ybf);
    const char *chosen = prog == "q8s" ? "dqmm_q8s"
                       : prog == "q8" || prog == "k" ? "dqmm_q8"
                                                     : dqmm_q8_1::plan(sp.K, sp.L, sp.N, sp.glu, false, sp.ybf).app;
    c.key = std::format("{}{}K{}_L{}_N{}_{}", sp.ybf ? "ybf_" : "", sp.glu ? "glu_" : "", sp.K, sp.L, sp.N, chosen);
    const int K = sp.K, N = sp.N, y_cols = sp.glu ? N / 2 : N;
    if (!weights.count({K, N})) {
      const size_t wb = q4kc::chunk_bytes(N, K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 17 + N + K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{K, N}] = w;
    }
    c.w = weights[{K, N}];
    std::vector<float> xf_raw((size_t)c.rows * K), x_deq((size_t)c.rows * K);
    cpux::normal_fill(xf_raw.size(), sp.L + K, [&](size_t i, float v) {
      xf_raw[i] = (i % 257 == 0) ? v * 12.0f : v; // LLM outlier channels
    });
    c.x = xrt::ext::bo{device, (size_t)c.rows * (K / 256) * q8_1_ref::GRP_BYTES};
    q8_1_ref::round_q8_1(xf_raw.data(), xf_raw.size(), c.x.map<uint8_t *>(), x_deq.data());
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    c.y_bytes = (size_t)c.rows * (sp.ybf ? (size_t)y_cols * 2 : (size_t)(y_cols / 256) * q8_1_ref::GRP_BYTES);
    c.y = xrt::ext::bo{device, c.y_bytes};

    for (int t = 0; t < sp.L; ++t)
      if (t < 16 || t >= sp.L - 8) c.check.push_back(t);
    const int R = (int)c.check.size();
    std::vector<uint16_t> x_q8_bf((size_t)R * K), x_raw_bf((size_t)R * K);
    for (int i = 0; i < R; ++i)
      for (int k = 0; k < K; ++k) {
        x_q8_bf[(size_t)i * K + k] = cpux::to_bf16(x_deq[(size_t)c.check[i] * K + k]);
        x_raw_bf[(size_t)i * K + k] = cpux::to_bf16(xf_raw[(size_t)c.check[i] * K + k]);
      }
    std::vector<uint16_t> core_bf((size_t)R * N), bf16_bf((size_t)R * N);
    q8i_hw_matmul(c.x.map<const uint8_t *>(), c.check, c.w.map<const uint8_t *>(), N, K, dqmm_q8::INT8_GRP, core_bf);
    cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, x_raw_bf.data(), R, bf16_bf.data());

    c.ref_core.resize((size_t)R * y_cols);
    c.ref_bf16.resize((size_t)R * y_cols);
    for (int i = 0; i < R; ++i) {
      if (!c.glu) {
        for (int j = 0; j < y_cols; ++j) {
          c.ref_core[(size_t)i * y_cols + j] = cpux::from_bf16(core_bf[(size_t)i * N + j]);
          c.ref_bf16[(size_t)i * y_cols + j] = cpux::from_bf16(bf16_bf[(size_t)i * N + j]);
        }
      } else {
        for (int p = 0; p < N / 64; ++p)
          for (int j = 0; j < 32; ++j) {
            const size_t base = (size_t)i * N + p * 64;
            c.ref_core[(size_t)i * y_cols + p * 32 + j] = silu_bf16(core_bf[base + j], core_bf[base + 32 + j]);
            c.ref_bf16[(size_t)i * y_cols + p * 32 + j] = silu_bf16(bf16_bf[base + j], bf16_bf[base + 32 + j]);
          }
      }
    }

    if (run_ab && !c.glu && !c.ybf && R > 0) {
      c.y_k64.resize((size_t)R * N);
      c.y_k128.resize((size_t)R * N);
      c.y_mx33.resize((size_t)R * N);
      std::vector<float> x_sub((size_t)R * K);
      for (int i = 0; i < R; ++i)
        std::memcpy(&x_sub[(size_t)i * K], &x_deq[(size_t)c.check[i] * K], K * sizeof(float));
      common_denom_int8_matmul(x_sub.data(), c.w.map<const uint8_t *>(), R, N, K, 64, c.y_k64.data());
      common_denom_int8_matmul(x_sub.data(), c.w.map<const uint8_t *>(), R, N, K, 128, c.y_k128.data());
      for (int i = 0; i < R; ++i) {
        q8_1_ref::round_q8_1(&c.y_k64[(size_t)i * N], N, nullptr, &c.y_k64[(size_t)i * N]);
        q8_1_ref::round_q8_1(&c.y_k128[(size_t)i * N], N, nullptr, &c.y_k128[(size_t)i * N]);
      }
      std::vector<int8_t> Am((size_t)R * K), Bm((size_t)N * K);
      std::vector<uint8_t> Ae((size_t)R * K / 32), Be((size_t)N * K / 32);
      for (int i = 0; i < R; ++i)
        mxint8_ref::quantize(&xf_raw[(size_t)c.check[i] * K], K, &Am[(size_t)i * K], &Ae[(size_t)i * K / 32]);
      const int kcs = K / 256;
      const uint8_t *wp = c.w.map<const uint8_t *>();
      for (int p = 0; p < N / 64; ++p)
        for (int kc = 0; kc < kcs; ++kc) {
          const uint8_t *ch = wp + ((size_t)p * kcs + kc) * q4kc::kChunkBytes;
          const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
          for (int n = 0; n < 64; ++n)
            for (int j = 0; j < 8; ++j) {
              const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, j)]);
              const float cm = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + j)]);
              const float c2 = cm - 128.0f * a;
              float v[32];
              for (int q_i = 0; q_i < 32; ++q_i) {
                int sh;
                const int qv = (ch[q4kc::q_at(n, 32 * j + q_i, &sh)] >> sh) & 15;
                v[q_i] = (128 + qv) * a + c2;
              }
              const size_t r_idx = (size_t)p * 64 + n, k0 = (size_t)kc * 256 + 32 * j;
              mxint8_ref::quantize(v, 32, &Bm[r_idx * K + k0], &Be[r_idx * (K / 32) + k0 / 32]);
            }
        }
      mxint8_ref::mx_matmul(Am.data(), Ae.data(), Bm.data(), Be.data(), R, N, K, c.y_mx33.data());
      mxint8_ref::round_mx33(c.y_mx33.data(), c.y_mx33.size(), nullptr, c.y_mx33.data());
    }
    cases.push_back(std::move(c));
  }

  std::vector<npu_utils::npu_app> mix_apps;
  for (Case &c : cases) {
    auto make_meta = [&]() -> std::unique_ptr<npu_utils::npu_metadata> {
      if (prog == "q8s")
        return std::make_unique<dqmm_q8s::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, c.ybf);
      if (prog == "q8" || prog == "k")
        return std::make_unique<dqmm_q8::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, c.k_parts, c.ybf);
      return std::make_unique<dqmm_q8_1::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, false, c.ybf);
    };
    const npu_utils::npu_app ia = npu.create_app(make_meta());
    for (int it = 0; it <= calls; ++it) npu.runlist("one_" + c.key).add(ia, {c.x, c.w, c.y});
    mix_apps.push_back(npu.create_app(make_meta()));
  }
  if (cases.size() > 1) {
    for (size_t i = 0; i < cases.size(); ++i)
      npu.runlist("mixed").add(mix_apps[i], {cases[i].x, cases[i].w, cases[i].y});
  }

  std::vector<MoeCase> moe_cases;
  if (run_moe && (prog == "auto" || prog == "q8")) {
    for (int job_rows : {64, 32}) {
      MoeCase mc;
      mc.job_rows = job_rows;
      mc.n_jobs = 6;
      mc.name = std::format("moe_jobs_{}", job_rows);
      const int rows_tot = mc.n_jobs * job_rows;
      const size_t x_gu_bytes = (size_t)rows_tot * (D / 256) * q8_1_ref::GRP_BYTES;
      mc.h_bytes = (size_t)rows_tot * (MOE_I / 256) * q8_1_ref::GRP_BYTES;
      mc.y_bytes = (size_t)rows_tot * (D / 256) * q8_1_ref::GRP_BYTES;
      mc.x_bo = xrt::ext::bo{device, x_gu_bytes};
      mc.h_bo = xrt::ext::bo{device, mc.h_bytes};
      mc.y_bo = xrt::ext::bo{device, mc.y_bytes};
      mc.w_gu.resize(mc.n_jobs);
      mc.w_dn.resize(mc.n_jobs);
      const size_t wb_gu = q4kc::chunk_bytes(2 * MOE_I, D), wb_dn = q4kc::chunk_bytes(D, MOE_I);
      for (int j = 0; j < mc.n_jobs; ++j) {
        mc.w_gu[j] = xrt::ext::bo{device, wb_gu};
        mc.w_dn[j] = xrt::ext::bo{device, wb_dn};
        random_chunks(mc.w_gu[j].map<uint8_t *>(), wb_gu, 100 + j, 0.25f);
        random_chunks(mc.w_dn[j].map<uint8_t *>(), wb_dn, 200 + j, 0.25f);
        mc.w_gu[j].sync(XCL_BO_SYNC_BO_TO_DEVICE);
        mc.w_dn[j].sync(XCL_BO_SYNC_BO_TO_DEVICE);
      }
      std::vector<float> xf((size_t)rows_tot * D), x_deq((size_t)rows_tot * D);
      cpux::normal_fill(xf.size(), 77 + job_rows, [&](size_t i, float v) { xf[i] = v; });
      q8_1_ref::round_q8_1(xf.data(), xf.size(), mc.x_bo.map<uint8_t *>(), x_deq.data());
      mc.x_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

      mc.y_ref.resize((size_t)rows_tot * D);
      std::vector<int> jrows(job_rows);
      std::iota(jrows.begin(), jrows.end(), 0);
      for (int j = 0; j < mc.n_jobs; ++j) {
        const uint8_t *xj = mc.x_bo.map<const uint8_t *>() + (size_t)j * job_rows * (D / 256) * q8_1_ref::GRP_BYTES;
        std::vector<uint16_t> gu_ref;
        q8i_hw_matmul(xj, jrows, mc.w_gu[j].map<const uint8_t *>(), 2 * MOE_I, D, dqmm_q8::INT8_GRP, gu_ref);
        std::vector<float> hf((size_t)job_rows * MOE_I);
        for (int r = 0; r < job_rows; ++r)
          for (int p = 0; p < (2 * MOE_I) / 64; ++p)
            for (int c = 0; c < 32; ++c)
              hf[(size_t)r * MOE_I + p * 32 + c] =
                  silu_bf16(gu_ref[(size_t)r * 2 * MOE_I + p * 64 + c], gu_ref[(size_t)r * 2 * MOE_I + p * 64 + 32 + c]);
        std::vector<uint8_t> h_q8((size_t)job_rows * (MOE_I / 256) * q8_1_ref::GRP_BYTES);
        q8_1_ref::round_q8_1(hf.data(), hf.size(), h_q8.data(), nullptr);
        std::vector<uint16_t> dn_ref;
        q8i_hw_matmul(h_q8.data(), jrows, mc.w_dn[j].map<const uint8_t *>(), D, MOE_I, dqmm_q8::INT8_GRP, dn_ref);
        for (size_t i = 0; i < dn_ref.size(); ++i) mc.y_ref[(size_t)j * job_rows * D + i] = cpux::from_bf16(dn_ref[i]);
      }

      auto app_gu = npu.create_app(
          std::make_unique<dqmm_q8_1::jobs_metadata>(D, true, job_rows, mc.n_jobs, 2 * MOE_I, Bind{0, 0}, Bind{2, 0}, Bind{1, 0}));
      auto app_dn = npu.create_app(
          std::make_unique<dqmm_q8_1::jobs_metadata>(MOE_I, false, job_rows, mc.n_jobs, D, Bind{0, 0}, Bind{2, 0}, Bind{1, 0}));
      std::vector<xrt::bo> args_gu = {mc.x_bo, mc.h_bo};
      std::vector<xrt::bo> args_dn = {mc.h_bo, mc.y_bo};
      for (int j = 0; j < mc.n_jobs; ++j) {
        args_gu.push_back(mc.w_gu[j]);
        args_dn.push_back(mc.w_dn[j]);
      }
      npu.runlist(mc.name).add(app_gu, args_gu);
      npu.runlist(mc.name).add(app_dn, args_dn);
      moe_cases.push_back(std::move(mc));
    }
  }

  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  // Execute all timed NPU runlists back-to-back with zero CPU reference work between runlists:
  for (Case &c : cases) {
    npu_utils::npu_runlist &one = npu.runlist("one_" + c.key);
    one.run_ms(); // cold untimed
    std::memset(c.y.map<void *>(), 0xA5, c.y_bytes);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    double times[3];
    for (int round = 0; round < 3; ++round) times[round] = one.run_ms() * 1000.0 / one.size();
    std::sort(times, times + 3);
    c.us = times[1];
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.h = hash_bytes_ptr(c.y.map<const uint8_t *>(), c.y_bytes);
  }

  int fails = 0;
  for (Case &c : cases) {
    const int R = (int)c.check.size(), y_cols = c.glu ? c.N / 2 : c.N;
    const double tops = 2.0 * (double)c.K * (double)c.L * (double)c.N / (c.us * 1e6);
    std::vector<float> got((size_t)R * y_cols);
    const uint8_t *yp = c.y.map<const uint8_t *>();
    for (int i = 0; i < R; ++i) {
      const int r = c.check[i];
      if (c.ybf) {
        const uint16_t *yb = (const uint16_t *)yp + (size_t)r * y_cols;
        for (int j = 0; j < y_cols; ++j) got[(size_t)i * y_cols + j] = cpux::from_bf16(yb[j]);
      } else {
        q8_1_ref::unpack_to_fp32(yp + (size_t)r * (y_cols / 256) * q8_1_ref::GRP_BYTES, y_cols, &got[(size_t)i * y_cols]);
      }
    }
    auto sc_core = q8_1_ref::score(c.ref_core.data(), got.data(), got.size());
    auto sc_bf16 = q8_1_ref::score(c.ref_bf16.data(), got.data(), got.size());
    const double cmin = c.ybf ? 0.99999 : 0.9995, lmax = c.ybf ? 5e-3 : 2e-2;
    const bool ok = sc_core.nonfinite == 0 && sc_core.cos >= cmin && sc_core.rel_l2 <= lmax;
    if (!ok) ++fails;
    std::printf("%-34s %7.1f us (%5.2f TOPS) | core cos %.7f l2 %.2e | vs_bf16 cos %.7f l2 %.2e | %s\n",
                c.key.c_str(), c.us, tops, sc_core.cos, sc_core.rel_l2, sc_bf16.cos, sc_bf16.rel_l2, ok ? "PASS" : "FAIL");

    if (run_ab && !c.y_k64.empty()) {
      auto s64 = q8_1_ref::score(c.ref_bf16.data(), c.y_k64.data(), got.size());
      auto s128 = q8_1_ref::score(c.ref_bf16.data(), c.y_k128.data(), got.size());
      auto smx = q8_1_ref::score(c.ref_bf16.data(), c.y_mx33.data(), got.size());
      std::printf("  [AB vs BF16] K1_NPU(K=32 BF16): cos %.7f l2 %.3e | K2a(K=64 i8): cos %.7f l2 %.3e | "
                  "K2b(K=128 i8): cos %.7f l2 %.3e | MX33: cos %.7f l2 %.3e\n",
                  sc_bf16.cos, sc_bf16.rel_l2, s64.cos, s64.rel_l2, s128.cos, s128.rel_l2, smx.cos, smx.rel_l2);
    }
  }

  if (cases.size() > 1) {
    for (Case &c : cases) {
      std::memset(c.y.map<void *>(), 0x5A, c.y_bytes);
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    npu.runlist("mixed").run_ms();
    int mix_bad = 0;
    for (Case &c : cases) {
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      uint64_t hm = hash_bytes_ptr(c.y.map<const uint8_t *>(), c.y_bytes);
      if (hm != c.h) {
        ++mix_bad;
        const int R = (int)c.check.size(), y_cols = c.glu ? c.N / 2 : c.N;
        std::vector<float> got((size_t)R * y_cols);
        const uint8_t *yp = c.y.map<const uint8_t *>();
        for (int i = 0; i < R; ++i) {
          const int r = c.check[i];
          if (c.ybf) {
            const uint16_t *yb = (const uint16_t *)yp + (size_t)r * y_cols;
            for (int j = 0; j < y_cols; ++j) got[(size_t)i * y_cols + j] = cpux::from_bf16(yb[j]);
          } else {
            q8_1_ref::unpack_to_fp32(yp + (size_t)r * (y_cols / 256) * q8_1_ref::GRP_BYTES, y_cols, &got[(size_t)i * y_cols]);
          }
        }
        auto sc = q8_1_ref::score(c.ref_core.data(), got.data(), got.size());
        std::printf("  mix_mismatch: %s cos=%.7f l2=%.2e (got 0x%016lx vs one 0x%016lx)\n",
                    c.key.c_str(), sc.cos, sc.rel_l2, hm, c.h);
      }
    }
    if (mix_bad) ++fails;
    std::printf("mixed_runlist (%zu cases) mismatches=%d %s\n", cases.size(), mix_bad, mix_bad ? "FAIL" : "PASS");
  }

  for (MoeCase &mc : moe_cases) {
    std::memset(mc.h_bo.map<void *>(), 0xA5, mc.h_bytes);
    std::memset(mc.y_bo.map<void *>(), 0xA5, mc.y_bytes);
    mc.h_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    mc.y_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    double us = npu.runlist(mc.name).run_ms() * 1000.0;
    mc.y_bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<float> y_got(mc.y_ref.size());
    q8_1_ref::unpack_to_fp32(mc.y_bo.map<const uint8_t *>(), y_got.size(), y_got.data());
    auto sc = q8_1_ref::score(mc.y_ref.data(), y_got.data(), y_got.size());
    const bool ok = sc.nonfinite == 0 && sc.cos >= 0.9995 && sc.rel_l2 <= 2e-2;
    if (!ok) ++fails;
    std::printf("%-34s %7.1f us | cos %.7f relL2 %.3e | %s\n",
                mc.name.c_str(), us, sc.cos, sc.rel_l2, ok ? "PASS" : "FAIL");
  }

  std::printf("dqmm_q8_1 summary: %d failures\n", fails);
  return fails ? 1 : 0;
}
