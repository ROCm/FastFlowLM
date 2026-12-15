//===- test_dqmm_act.cpp - HW test for dqmm standalone activations + 1-chunk K=256 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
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
  if (act == dqmm::ACT_NONE) return x;
  if (act == dqmm::ACT_GELU)
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  if (act == dqmm::ACT_SILU) return x / (1.0f + std::exp(-x));
  if (act == dqmm::ACT_SIGMOID) return 1.0f / (1.0f + std::exp(-x));
  return x;
}

const char *act_name(int act) {
  static const char *kN[4] = {"none", "gelu", "silu", "sigmoid"};
  return kN[act & 3];
}

struct Case {
  const char *tag;
  const char *prog; // "dqmm", "dqmm_s", "dqmm_k", "auto"
  int K, L, N, act;
  int rows = 0;
  std::string chosen;
  xrt::bo w, x, y;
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
  if (!std::filesystem::exists(package + "/dqmm/dqmm")) {
    std::printf("skipped: no program dqmm in the package\n");
    return 0;
  }

  std::vector<Case> cases = {
      {"img_none",     "dqmm",   512,  64,  512, dqmm::ACT_NONE},
      {"img_gelu",     "dqmm",   512,  64,  512, dqmm::ACT_GELU},
      {"img_silu",     "dqmm",   512,  64,  512, dqmm::ACT_SILU},
      {"img_sigmoid",  "dqmm",   512,  64,  512, dqmm::ACT_SIGMOID},
      {"s_gelu",       "dqmm_s", 512, 256,  256, dqmm::ACT_GELU},
      {"s_silu",       "dqmm_s", 512, 256,  256, dqmm::ACT_SILU},
      {"s_sigmoid",    "dqmm_s", 512, 256,  256, dqmm::ACT_SIGMOID},
      {"k_gelu",       "dqmm_k", 512, 128,  256, dqmm::ACT_GELU},
      {"k_silu",       "dqmm_k", 512, 128,  256, dqmm::ACT_SILU},
      {"k_sigmoid",    "dqmm_k", 512, 128,  256, dqmm::ACT_SIGMOID},
      {"mhc_in_k",     "dqmm_k", 8192, 128,  256, dqmm::ACT_SILU},
      {"mhc_in_256",   "auto",   8192, 256,  256, dqmm::ACT_SILU},
      {"mhc_out_k256", "dqmm_k",  256, 128, 8192, dqmm::ACT_SIGMOID},
      {"mhc_out_auto", "auto",    256,  64, 8192, dqmm::ACT_SIGMOID},
      {"mhc_in_auto",  "auto",   8192,  64,  256, dqmm::ACT_SILU},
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
      auto lm = std::make_unique<dqmm::linear_metadata>(c.K, c.L, c.N, false, bx, bw, by, false, c.act);
      c.rows = dqmm::linear_rows(c.K, c.L, c.N, false);
      c.chosen = "dqmm/" + std::string(lm->p.app);
      md = std::move(lm);
    } else if (pn == "dqmm") {
      const int mt = dqmm::image_tiles(c.K, c.L, false);
      auto s = dqmm::img_shape(c.K, mt, false);
      c.rows = dqmm::padded_rows(c.L);
      c.chosen = "dqmm/dqmm";
      auto m = std::make_unique<dqmm::metadata>(s, c.L, c.N, bx, bw, by, c.act);
      m->rerun = true;
      md = std::move(m);
    } else if (pn == "dqmm_s") {
      c.rows = dqmm::stream_padded_rows(c.K, c.L, c.N, false);
      c.chosen = "dqmm/dqmm_s";
      auto m = std::make_unique<dqmm::stream_metadata>(c.K, c.L, c.N, bx, bw, by, false, c.act);
      m->rerun = true;
      md = std::move(m);
    } else {
      c.rows = dqmm::k_rows(c.L);
      c.chosen = "dqmm/dqmm_k";
      auto m = std::make_unique<dqmm::k_metadata>(c.K, c.L, c.N, bx, bw, by, false, c.act);
      m->rerun = true;
      md = std::move(m);
    }
    if (!weights.count({c.K, c.N})) {
      const size_t wb = q4kc::chunk_bytes(c.N, c.K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 17 + c.N + c.K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{c.K, c.N}] = w;
    }
    c.w = weights[{c.K, c.N}];
    c.x = xrt::ext::bo{device, (size_t)c.rows * c.K * 2};
    c.y = xrt::ext::bo{device, (size_t)c.rows * c.N * 2};
    uint16_t *xp = c.x.map<uint16_t *>();
    cpux::normal_fill((size_t)c.rows * c.K, (uint32_t)(c.L + c.K + i * 7), [xp](size_t j, float v) { xp[j] = cpux::to_bf16(v); });
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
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
      std::memcpy(&xs[(size_t)i * c.K], c.x.map<uint16_t *>() + (size_t)rows[i] * c.K, (size_t)c.K * 2);
    cpux::q4_matmul(c.w.map<uint8_t *>(), c.N, c.K, xs.data(), R, ref_bf.data());

    auto &rl = npu.runlist(c.tag);
    rl.run_ms();
    std::memset(c.y.map<char *>(), 0x5A, c.y.size());
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> us;
    for (int r = 0; r < 3; ++r) us.push_back(rl.run_ms() * 1000.0 / rl.size());
    std::sort(us.begin(), us.end());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    const uint16_t *yp = c.y.map<uint16_t *>();
    double dot = 0, n1 = 0, n2 = 0, err2 = 0;
    int nf = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < c.N; ++n) {
        float got = cpux::from_bf16(yp[(size_t)rows[i] * c.N + n]);
        float want = apply_act(cpux::from_bf16(ref_bf[(size_t)i * c.N + n]), c.act);
        if (!std::isfinite(got)) { ++nf; continue; }
        double g = got, e = want;
        dot += g * e; n1 += g * g; n2 += e * e; err2 += (g - e) * (g - e);
      }
    double cos = (n1 > 0 && n2 > 0) ? dot / std::sqrt(n1 * n2) : 0.0;
    double rel = (n2 > 0) ? std::sqrt(err2 / n2) : std::sqrt(err2);
    bool ok = (nf == 0 && cos >= 0.99999 && rel <= 3e-3);
    if (!ok) ++fail;
    std::printf("%-13s %-11s K=%4d L=%3d N=%4d act=%-7s rel=%.2e cos=%.7f nf=%d %6.1f us  %s\n",
                c.tag, c.chosen.c_str(), c.K, c.L, c.N, act_name(c.act), rel, cos, nf, us[1], ok ? "PASS" : "FAIL");
  }
  std::printf("test_dqmm_act: %zu cases, %d FAIL\n", cases.size(), fail);
  return fail ? 1 : 0;
}
