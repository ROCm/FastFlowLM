//===- test_mm_act.cpp - HW test for mm standalone activations (GELU/SiLU/sigmoid) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "mm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using mm::Act;
float bf(uint16_t h) { return cpux::from_bf16(h); }
uint16_t tobf(float f) { return cpux::to_bf16(f); }

float apply_act(float x, Act act) {
  if (act == Act::none) return x;
  if (act == Act::gelu) return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  if (act == Act::silu) return x / (1.0f + std::exp(-x));
  if (act == Act::sigmoid) return 1.0f / (1.0f + std::exp(-x));
  return x;
}

const char *act_name(Act act) {
  static const char *kN[4] = {"none", "gelu", "silu", "sigmoid"};
  return kN[(int)act & 3];
}

struct Case {
  const char *tag;
  int K, L, N;
  Act act;
  bool bias;
  std::string prog;
  std::vector<float> W, B;
  xrt::bo x, wp, y;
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

  std::vector<Case> cases = {
      {"res_none",    512,  64,  512, Act::none,    false},
      {"res_gelu",    512,  64,  512, Act::gelu,    true},
      {"res_silu",    512,  64,  512, Act::silu,    false},
      {"res_sig",     512,  64,  512, Act::sigmoid, true},
      {"res_silu256", 512, 256,  512, Act::silu,    true},
      {"res_sig256",  512, 256,  512, Act::sigmoid, false},
      {"mhc_in_64",  8192,  64,  256, Act::silu,    false},
      {"mhc_in_256", 8192, 256,  256, Act::silu,    false},
      {"mhc_in_512", 8192, 512,  256, Act::silu,    false},
      {"mhc_out_64",  256,  64, 8192, Act::sigmoid, false},
      {"mhc_out_256", 256, 256, 8192, Act::sigmoid, false},
      {"mhc_out_512", 256, 512, 8192, Act::sigmoid, false},
      {"k_sig_bias", 6144,  64,  512, Act::sigmoid, true},
  };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};

  for (size_t i = 0; i < cases.size(); ++i) {
    auto &c = cases[i];
    c.prog = mm::app_name(c.K, c.L, c.N, c.act, c.bias, false);
    const int N_pad = mm::round_up(c.N, 64);
    std::vector<uint16_t> rows((size_t)N_pad * c.K, 0), bias_v(N_pad, 0);
    c.W.assign((size_t)c.N * c.K, 0.0f);
    c.B.assign(c.N, 0.0f);
    std::mt19937 gen(1000 + (uint32_t)i);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float wsc = 1.0f / std::sqrt((float)c.K);
    cpux::normal_fill((size_t)c.N * c.K, gen(), [&](size_t j, float v) {
      rows[j] = tobf(wsc * v);
      c.W[j] = bf(rows[j]);
    });
    if (c.bias) {
      for (int n = 0; n < c.N; ++n) {
        bias_v[n] = tobf(0.3f * nd(gen));
        c.B[n] = bf(bias_v[n]);
      }
    }
    c.wp = xrt::ext::bo{device, mm::weight_bytes(c.K, c.N, c.bias)};
    mm::pack_rows(c.K, c.wp.map<uint8_t *>(), rows.data(), c.bias ? bias_v.data() : nullptr, c.N, c.N);
    c.wp.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    c.x = xrt::ext::bo{device, (size_t)c.L * c.K * 2};
    uint16_t *xp = c.x.map<uint16_t *>();
    cpux::normal_fill((size_t)c.L * c.K, gen(), [&](size_t j, float v) { xp[j] = tobf(v); });
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    c.y = xrt::ext::bo{device, (size_t)(c.L + 8) * c.N * 2};
    auto md = std::make_unique<mm::metadata>(c.K, c.L, c.N, c.act, bx, bw, by, 0, 0, c.bias);
    md->rerun = true;
    const npu_utils::npu_app app = npu.create_app(std::move(md));
    for (int t = 0; t <= calls; ++t) npu.runlist(c.tag).add(app, {c.x, c.wp, c.y});
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fail = 0;
  for (auto &c : cases) {
    auto &rl = npu.runlist(c.tag);
    rl.run_ms();
    std::memset(c.y.map<char *>(), 0x5A, c.y.size());
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> us;
    for (int r = 0; r < 3; ++r) us.push_back(rl.run_ms() * 1000.0 / rl.size());
    std::sort(us.begin(), us.end());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    const uint16_t *xp = c.x.map<uint16_t *>();
    const uint16_t *yp = c.y.map<uint16_t *>();
    int guard_bad = 0;
    for (size_t j = (size_t)c.L * c.N; j < (size_t)(c.L + 8) * c.N; ++j)
      if (yp[j] != 0x5A5Au) ++guard_bad;

    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 16 || t >= c.L - 8) rows.push_back(t);
    double dot = 0, n1 = 0, n2 = 0, err2 = 0;
    int nf = 0;
#pragma omp parallel for reduction(+ : dot, n1, n2, err2, nf)
    for (size_t ri = 0; ri < rows.size(); ++ri) {
      const int t = rows[ri];
      for (int n = 0; n < c.N; ++n) {
        double acc = c.bias ? (double)c.B[n] : 0.0;
        const uint16_t *xr = xp + (size_t)t * c.K;
        const float *wr = c.W.data() + (size_t)n * c.K;
        for (int k = 0; k < c.K; ++k) acc += (double)bf(xr[k]) * (double)wr[k];
        float want = apply_act((float)acc, c.act);
        float got = bf(yp[(size_t)t * c.N + n]);
        if (!std::isfinite(got)) { ++nf; continue; }
        double g = got, e = want;
        dot += g * e; n1 += g * g; n2 += e * e; err2 += (g - e) * (g - e);
      }
    }
    double cos = (n1 > 0 && n2 > 0) ? dot / std::sqrt(n1 * n2) : 0.0;
    double rel = (n2 > 0) ? std::sqrt(err2 / n2) : std::sqrt(err2);
    bool ok = (nf == 0 && guard_bad == 0 && cos >= 0.99995 && rel <= 5e-3);
    if (!ok) ++fail;
    std::printf("%-12s %-10s K=%4d L=%3d N=%4d b=%d act=%-7s rel=%.2e cos=%.7f guard=%d %6.1f us  %s\n",
                c.tag, c.prog.c_str(), c.K, c.L, c.N, (int)c.bias, act_name(c.act), rel, cos, guard_bad, us[1], ok ? "PASS" : "FAIL");
  }
  std::printf("test_mm_act: %zu cases, %d FAIL\n", cases.size(), fail);
  return fail ? 1 : 0;
}
