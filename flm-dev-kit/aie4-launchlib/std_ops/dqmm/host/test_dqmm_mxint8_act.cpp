//===- test_dqmm_mxint8_act.cpp - HW test for dqmm_mxint8 standalone activations -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_mxint8_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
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

float apply_act(float x, int act) {
  if (act == dqmm_mx::ACT_NONE) return x;
  if (act == dqmm_mx::ACT_GELU)
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  if (act == dqmm_mx::ACT_SILU) return x / (1.0f + std::exp(-x));
  if (act == dqmm_mx::ACT_SIGMOID) return 1.0f / (1.0f + std::exp(-x));
  return x;
}

const char *act_name(int act) {
  static const char *kN[4] = {"none", "gelu", "silu", "sigmoid"};
  return kN[act & 3];
}

struct Case {
  const char *tag;
  const char *prog; // "mx", "mxs", "auto"
  int K, L, N, act;
  bool ybf;
  int rows = 0;
  std::string chosen;
  xrt::bo w, x, y;
  std::vector<float> xf;
};

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
  }
  if (!std::filesystem::exists(package + "/dqmm_mxint8/dqmm_mx")) {
    std::printf("skipped: no program dqmm_mx in the package\n");
    return 0;
  }

  std::vector<Case> cases = {
      {"mx_gelu_mx",    "mx",   512,  64,  512, dqmm_mx::ACT_GELU,    false},
      {"mx_silu_mx",    "mx",   512,  64,  512, dqmm_mx::ACT_SILU,    false},
      {"mx_sig_mx",     "mx",   512,  64,  512, dqmm_mx::ACT_SIGMOID, false},
      {"mx_gelu_bf",    "mx",   512,  64,  256, dqmm_mx::ACT_GELU,    true},
      {"mx_silu_bf",    "mx",   512,  64,  256, dqmm_mx::ACT_SILU,    true},
      {"mx_sig_bf",     "mx",   512,  64,  256, dqmm_mx::ACT_SIGMOID, true},
      {"mxs_gelu_mx",   "mxs",  512, 256,  256, dqmm_mx::ACT_GELU,    false},
      {"mxs_silu_mx",   "mxs",  512, 256,  256, dqmm_mx::ACT_SILU,    false},
      {"mxs_sig_mx",    "mxs",  512, 256,  256, dqmm_mx::ACT_SIGMOID, false},
      {"mxs_gelu_bf",   "mxs",  512, 256,  256, dqmm_mx::ACT_GELU,    true},
      {"mxs_silu_bf",   "mxs",  512, 256,  256, dqmm_mx::ACT_SILU,    true},
      {"mxs_sig_bf",    "mxs",  512, 256,  256, dqmm_mx::ACT_SIGMOID, true},
      {"mhc_in_mx64",   "auto", 8192,  64,  256, dqmm_mx::ACT_SILU,    false},
      {"mhc_in_mx256",  "auto", 8192, 256,  256, dqmm_mx::ACT_SILU,    false},
      {"mhc_out_bf64",  "auto",  256,  64, 8192, dqmm_mx::ACT_SIGMOID, true},
      {"mhc_out_bf256", "auto",  256, 256, 8192, dqmm_mx::ACT_SIGMOID, true},
  };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  std::map<std::pair<int, int>, xrt::bo> weights;

  for (size_t i = 0; i < cases.size(); ++i) {
    auto &c = cases[i];
    std::string pn = c.prog;
    std::unique_ptr<npu_utils::npu_metadata> md;
    if (pn == "auto") {
      auto lm = std::make_unique<dqmm_mxint8::linear_metadata>(c.K, c.L, c.N, false, bx, bw, by, false, c.ybf, 0, 0, c.act);
      c.rows = dqmm_mxint8::linear_rows(c.K, c.L, c.N, false, c.ybf);
      c.chosen = lm->stream ? "dqmm_mxint8/dqmm_mxs" : "dqmm_mxint8/dqmm_mx";
      md = std::move(lm);
    } else if (pn == "mx") {
      const bool kp = c.K > dqmm_mx::X_K || (c.K % dqmm_mx::K_PAD != 0);
      auto m = std::make_unique<dqmm_mx::linear_metadata>(c.K, c.L, c.N, false, bx, bw, by, kp, c.ybf, c.act);
      m->rerun = true;
      c.rows = dqmm_mx::linear_rows(c.K, c.L, false, kp);
      c.chosen = "dqmm_mxint8/dqmm_mx";
      md = std::move(m);
    } else {
      auto m = std::make_unique<dqmm_mxs::linear_metadata>(c.K, c.L, c.N, false, bx, bw, by, c.ybf, c.act);
      m->rerun = true;
      c.rows = dqmm_mxs::linear_rows(c.K, c.L, false, c.ybf);
      c.chosen = "dqmm_mxint8/dqmm_mxs";
      md = std::move(m);
    }
    if (!weights.count({c.K, c.N})) {
      const size_t wb = q4kc::chunk_bytes(c.N, c.K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 29 + c.N + c.K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{c.K, c.N}] = w;
    }
    c.w = weights[{c.K, c.N}];
    const size_t KB = (size_t)c.K / 32;
    const size_t y_row_b = c.ybf ? (size_t)c.N * 2 : (size_t)(c.N / 32) * 33;
    c.xf.resize((size_t)c.rows * c.K);
    cpux::normal_fill(c.xf.size(), (uint32_t)(c.L + c.K + i * 11), [&](size_t j, float v) { c.xf[j] = v; });
    std::vector<int8_t> Am(c.xf.size());
    std::vector<uint8_t> Ae(c.xf.size() / 32);
    mxint8_ref::quantize(c.xf.data(), c.xf.size(), Am.data(), Ae.data());
    mxint8_ref::dequantize(Am.data(), Ae.data(), c.xf.size(), c.xf.data());
    c.x = xrt::ext::bo{device, (size_t)c.rows * KB * 33};
    mxint8_ref::pack33(Am.data(), Ae.data(), c.xf.size(), c.x.map<uint8_t *>());
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.y = xrt::ext::bo{device, (size_t)c.rows * y_row_b};
    const npu_utils::npu_app app = npu.create_app(std::move(md));
    for (int t = 0; t <= calls; ++t) npu.runlist(c.tag).add(app, {c.x, c.w, c.y});
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fail = 0;
  for (auto &c : cases) {
    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 24 || t >= c.L - 8) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * c.K), ref_bf((size_t)R * c.N);
    for (int i = 0; i < R; ++i)
      for (int k = 0; k < c.K; ++k) xs[(size_t)i * c.K + k] = cpux::to_bf16(c.xf[(size_t)rows[i] * c.K + k]);
    cpux::q4_matmul(c.w.map<uint8_t *>(), c.N, c.K, xs.data(), R, ref_bf.data());

    auto &rl = npu.runlist(c.tag);
    rl.run_ms();
    std::memset(c.y.map<char *>(), 0x5A, c.y.size());
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> us;
    for (int r = 0; r < 3; ++r) us.push_back(rl.run_ms() * 1000.0 / rl.size());
    std::sort(us.begin(), us.end());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    std::vector<float> got((size_t)R * c.N);
    if (c.ybf) {
      const uint16_t *yp = c.y.map<uint16_t *>();
      for (int i = 0; i < R; ++i)
        for (int n = 0; n < c.N; ++n) got[(size_t)i * c.N + n] = cpux::from_bf16(yp[(size_t)rows[i] * c.N + n]);
    } else {
      const uint8_t *yp = c.y.map<uint8_t *>();
      const size_t y_row_b = (size_t)(c.N / 32) * 33;
      std::vector<int8_t> m(c.N);
      std::vector<uint8_t> e(c.N / 32);
      for (int i = 0; i < R; ++i) {
        mxint8_ref::unpack33(yp + (size_t)rows[i] * y_row_b, c.N, m.data(), e.data());
        mxint8_ref::dequantize(m.data(), e.data(), c.N, &got[(size_t)i * c.N]);
      }
    }

    double dot = 0, n1 = 0, n2 = 0, err2 = 0;
    int nf = 0;
    for (size_t j = 0; j < got.size(); ++j) {
      float want = apply_act(cpux::from_bf16(ref_bf[j]), c.act);
      if (!std::isfinite(got[j])) { ++nf; continue; }
      double g = got[j], e = want;
      dot += g * e; n1 += g * g; n2 += e * e; err2 += (g - e) * (g - e);
    }
    double cos = (n1 > 0 && n2 > 0) ? dot / std::sqrt(n1 * n2) : 0.0;
    double rel = (n2 > 0) ? std::sqrt(err2 / n2) : std::sqrt(err2);
    bool ok = c.ybf ? (nf == 0 && cos >= 0.9995 && rel <= 3e-2) : (nf == 0 && cos >= 0.999 && rel <= 3e-2);
    if (!ok) ++fail;
    std::printf("%-14s %-20s K=%4d L=%3d N=%4d y=%-4s act=%-7s rel=%.2e cos=%.7f nf=%d %6.1f us  %s\n",
                c.tag, c.chosen.c_str(), c.K, c.L, c.N, c.ybf ? "bf16" : "mx33", act_name(c.act), rel, cos, nf, us[1], ok ? "PASS" : "FAIL");
  }
  std::printf("test_dqmm_mxint8_act: %zu cases, %d FAIL\n", cases.size(), fail);
  return fail ? 1 : 0;
}
