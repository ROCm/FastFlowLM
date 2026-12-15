//===- test_dqmm_mxw.cpp - dqmm design mxw (packed MX33 W) on the NPU against the CPU MXINT8 reference -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per case (K, L, N, GLU, bf16 y): random bf16 W and fp32 x, both quantized to MX33 (mxint8_ref quantize; rows 0..2
// of x and W hold an all-zero block, a block with one large value and a block that rounds to 128 -> 127); W packed by
// dqmm_mxw::pack_rows (GLU: pack_glu_rows from the gate and up rows). Checked rows: the first 24, the last 8, every 97th.
//   bit-exact: the fp32 sums of mxint8_ref::mx_matmul, then the kernel's epilogue: bf16 y = RNE of the sum; MX33 y = the
//     HW quantize of the sum, where the image stages a 64-col panel as bf16 first (dqmm_mxwr: the 1st panel of each
//     128-col unit; dqmm_mxws: both). GLU (h by the HW silu) is checked by the mx tolerance only ("units" = share equal).
//   model: y against fp64 x W_bf16 (GLU: silu(g) u), cos >= 0.999 and rel L2 <= 3e-2 (MX33 or bf16 y).
// Time: 1 cold run + --calls reruns, y poisoned; median of --iters runlist runs, us per call. Then one mixed runlist of
// all cases: its y must equal the single runs.
//
//   test_dqmm_mxw.exe --package DIR [--calls 20] [--iters 3] [--prog auto|r|s]
//                     [--shapes KxN[g|b],...] [--L 1,32,...] [--cases K:L:N:glu:ybf,...] [--pack-out DIR]
//   --shapes: "1024x7168g" a GLU call, "3584x1024b" a bf16 y. Default: the shapes of minicpm_4_7_mx (request
//   mx_proj_prefill) at L 1, 32, 64, 129, 257, 1024, 2048. --prog r | s: force dqmm_mxwr | dqmm_mxws (else plan()).
//   --pack-out DIR: write rows_plain.bin / packed_plain.bin (K 512, M 128) and gate.bin / up.bin / packed_glu.bin
//   (K 512, n_half 64) from a fixed seed, for a byte compare against FLM_DLL/detail/aie_next/minicpm_v_4_7_mxint8_npu/docs/MiniCPM-V-4.7-1B-MXINT8/mx33_pack.py;
//   no NPU run.
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_mxw_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>

namespace {

float silu(float g) { return g / (1.0f + std::exp(-g)); }

/// fp32 rows [R][K] with the three edge blocks in rows 0..2 (when R > 2 and K >= 96).
std::vector<float> random_rows(int R, int K, uint32_t seed, float scale, bool to_bf16) {
  std::vector<float> v((size_t)R * K);
  std::mt19937 gen(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  for (float &f : v) f = to_bf16 ? cpux::from_bf16(cpux::to_bf16(nd(gen))) : nd(gen);
  if (R > 2 && K >= 96) {
    std::fill(v.begin(), v.begin() + 32, 0.0f);                            // row 0, block 0: all zero
    v[(size_t)K + 32 + 5] = 1000.0f * scale;                               // row 1, block 1: one large value
    // row 2, block 2: 1.9921875 2^e (exact in bf16) is m 127.5 -> RNE 128 -> 127
    std::fill(v.begin() + 2 * (size_t)K + 64, v.begin() + 2 * (size_t)K + 96, std::ldexp(1.9921875f, std::ilogb(scale)));
  }
  return v;
}

/// fp32 rows -> MX33 (m, E) and the plain 33 B rows.
void to_mx(const std::vector<float> &v, std::vector<int8_t> &m, std::vector<uint8_t> &e, std::vector<uint8_t> &rows) {
  m.resize(v.size()), e.resize(v.size() / 32), rows.resize(v.size() / 32 * 33);
  mxint8_ref::quantize(v.data(), v.size(), m.data(), e.data());
  mxint8_ref::pack33(m.data(), e.data(), v.size(), rows.data());
}

struct Case {
  int K, L, N;
  bool glu, ybf;
  bool stream = false;
  int rows = 0;
  size_t y_bytes = 0;
  std::string key;
  xrt::bo x, w, y;
  std::vector<int> check;
  std::vector<float> sums;  // mx_matmul fp32 [check][N] (logical W rows; GLU: panels of 32 gate | 32 up)
  std::vector<double> f64;  // fp64 x W_bf16 [check][y_cols]
  uint64_t h = 0;
};

uint64_t hash_bytes(const uint8_t *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

void write_file(const std::string &path, const std::vector<uint8_t> &b) {
  std::ofstream(path, std::ios::binary).write((const char *)b.data(), (std::streamsize)b.size());
}

} // namespace

int main(int argc, char **argv) {
  std::string package, prog = "auto", shapes, lens = "1,32,64,129,257,1024,2048", cases_arg, pack_out;
  int calls = 20, iters = 3;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--prog") prog = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--pack-out") pack_out = argv[i + 1];
  }
  auto split = [](const std::string &str) {
    std::vector<std::string> v;
    std::stringstream ss(str);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) v.push_back(t);
    return v;
  };

  if (!pack_out.empty()) {
    constexpr int PK = 512, PM = 128;
    std::vector<int8_t> m;
    std::vector<uint8_t> e, rows, gate, up;
    to_mx(random_rows(PM, PK, 7, 1.0f, true), m, e, rows);
    std::vector<uint8_t> packed(dqmm_mxw::weight_bytes(PK, PM));
    dqmm_mxw::pack_rows(PK, packed.data(), rows.data(), PM);
    write_file(pack_out + "/rows_plain.bin", rows);
    write_file(pack_out + "/packed_plain.bin", packed);
    to_mx(random_rows(PM / 2, PK, 8, 1.0f, true), m, e, gate);
    to_mx(random_rows(PM / 2, PK, 9, 1.0f, true), m, e, up);
    dqmm_mxw::pack_glu_rows(PK, packed.data(), gate.data(), up.data(), PM / 2);
    write_file(pack_out + "/gate.bin", gate);
    write_file(pack_out + "/up.bin", up);
    write_file(pack_out + "/packed_glu.bin", packed);
    std::printf("pack-out: wrote %s (K %d, M %d)\n", pack_out.c_str(), PK, PM);
    return 0;
  }
  if (!std::filesystem::exists(package + "/dqmm_mxw/dqmm_mxwr")) {
    std::printf("skipped: no program dqmm_mxwr in the package\n");
    return 0;
  }

  struct Spec {
    int K, L, N;
    bool glu, ybf;
  };
  std::vector<Spec> specs;
  for (const std::string &c : split(cases_arg)) {
    Spec sp{};
    int g = 0, b = 0;
    std::sscanf(c.c_str(), "%d:%d:%d:%d:%d", &sp.K, &sp.L, &sp.N, &g, &b);
    sp.glu = g, sp.ybf = b;
    specs.push_back(sp);
  }
  if (specs.empty()) {
    if (shapes.empty()) shapes = "1024x6144,1024x2048,1024x5120,2048x1024,1024x7168g,3584x1024b";
    for (const std::string &s : split(shapes))
      for (const std::string &l : split(lens)) {
        Spec sp{};
        char tag = 0;
        std::sscanf(s.c_str(), "%dx%d%c", &sp.K, &sp.N, &tag);
        sp.L = std::stoi(l), sp.glu = tag == 'g', sp.ybf = tag == 'b';
        specs.push_back(sp);
      }
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  std::vector<Case> cases;
  struct Weights {
    xrt::bo bo;
    std::vector<int8_t> m;
    std::vector<uint8_t> e;
    std::vector<float> f; // bf16 values, logical rows
  };
  std::map<std::tuple<int, int, bool>, Weights> weights;
  for (const Spec &sp : specs) {
    Case c;
    c.K = sp.K, c.L = sp.L, c.N = sp.N, c.glu = sp.glu, c.ybf = sp.ybf;
    const int K = c.K, N = c.N, y_cols = c.glu ? N / 2 : N;
    if (prog == "auto") c.stream = dqmm_mxw::plan(K, c.L, N, c.glu, false, c.ybf).stream;
    else c.stream = prog == "s";
    c.rows = prog == "auto" ? dqmm_mxw::linear_rows(K, c.L, N, c.glu, c.ybf)
             : c.stream     ? dqmm_mxws::linear_rows(K, c.L, c.glu, c.ybf)
                            : dqmm_mxwr::linear_rows(K, c.L, c.glu);
    c.key = std::format("{}{}K{}_L{}_N{}_{}", c.ybf ? "ybf_" : "", c.glu ? "glu_" : "", K, c.L, N, c.stream ? "s" : "r");
    auto wk = std::make_tuple(K, N, c.glu);
    if (!weights.count(wk)) {
      Weights &wt = weights[wk];
      std::vector<uint8_t> rows;
      const size_t wb = dqmm_mxw::weight_bytes(K, N);
      wt.bo = xrt::ext::bo{device, wb};
      if (!c.glu) {
        wt.f = random_rows(N, K, 11 + N + K, 0.05f, true);
        to_mx(wt.f, wt.m, wt.e, rows);
        dqmm_mxw::pack_rows(K, wt.bo.map<uint8_t *>(), rows.data(), N);
      } else {
        const int nh = N / 2;
        std::vector<float> g = random_rows(nh, K, 12 + N + K, 0.05f, true), u = random_rows(nh, K, 13 + N + K, 0.05f, true);
        std::vector<int8_t> gm, um;
        std::vector<uint8_t> ge, ue, grows, urows;
        to_mx(g, gm, ge, grows);
        to_mx(u, um, ue, urows);
        dqmm_mxw::pack_glu_rows(K, wt.bo.map<uint8_t *>(), grows.data(), urows.data(), nh);
        // logical rows of the kernel: panel p = gate rows 32p.. over up rows 32p..
        wt.f.resize((size_t)N * K), wt.m.resize((size_t)N * K), wt.e.resize((size_t)N * K / 32);
        for (int n = 0; n < N; ++n) {
          const int p = n / 64, j = n % 64, src = 32 * p + j % 32;
          const bool is_up = j >= 32;
          const std::vector<float> &f = is_up ? u : g;
          const std::vector<int8_t> &mm = is_up ? um : gm;
          const std::vector<uint8_t> &ee = is_up ? ue : ge;
          std::copy(f.begin() + (size_t)src * K, f.begin() + (size_t)(src + 1) * K, wt.f.begin() + (size_t)n * K);
          std::copy(mm.begin() + (size_t)src * K, mm.begin() + (size_t)(src + 1) * K, wt.m.begin() + (size_t)n * K);
          std::copy(ee.begin() + (size_t)src * K / 32, ee.begin() + (size_t)(src + 1) * K / 32, wt.e.begin() + (size_t)n * K / 32);
        }
      }
      wt.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const Weights &wt = weights[wk];
    c.w = wt.bo;
    const std::vector<float> xf = random_rows(c.rows, K, 21 + c.L + K, 1.0f, false);
    std::vector<int8_t> Am;
    std::vector<uint8_t> Ae, xrows;
    to_mx(xf, Am, Ae, xrows);
    c.x = xrt::ext::bo{device, xrows.size()};
    std::copy(xrows.begin(), xrows.end(), c.x.map<uint8_t *>());
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.y_bytes = (size_t)c.rows * (c.ybf ? (size_t)y_cols * 2 : (size_t)y_cols / 32 * 33);
    c.y = xrt::ext::bo{device, c.y_bytes};
    for (int t = 0; t < c.L; ++t)
      if (t < 24 || t >= c.L - 8 || t % 97 == 0) c.check.push_back(t);
    const int R = (int)c.check.size();
    c.sums.resize((size_t)R * N);
    c.f64.resize((size_t)R * y_cols);
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < R; ++i) {
      const size_t r = c.check[i];
      mxint8_ref::mx_matmul(&Am[r * K], &Ae[r * K / 32], wt.m.data(), wt.e.data(), 1, N, K, &c.sums[(size_t)i * N]);
      std::vector<double> full(N);
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double)xf[r * K + k] * (double)wt.f[(size_t)n * K + k];
        full[n] = s;
      }
      for (int n = 0; n < y_cols; ++n) {
        if (!c.glu) {
          c.f64[(size_t)i * y_cols + n] = full[n];
          continue;
        }
        const double g = full[64 * (n / 32) + n % 32], u = full[64 * (n / 32) + 32 + n % 32];
        c.f64[(size_t)i * y_cols + n] = g / (1.0 + std::exp(-g)) * u;
      }
    }
    cases.push_back(std::move(c));
  }

  std::vector<npu_utils::npu_app> mixed_apps;
  for (Case &c : cases) {
    auto make_meta = [&]() -> std::unique_ptr<npu_utils::npu_metadata> {
      if (prog == "auto") return std::make_unique<dqmm_mxw::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, false, c.ybf);
      if (c.stream) return std::make_unique<dqmm_mxws::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, c.ybf);
      return std::make_unique<dqmm_mxwr::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, false, c.ybf);
    };
    std::unique_ptr<npu_utils::npu_metadata> a = make_meta();
    std::printf("%-30s program %s rerun %d rows %d\n", c.key.c_str(), a->program.c_str(), (int)a->rerun, c.rows);
    const npu_utils::npu_app ia = npu.create_app(std::move(a));
    for (int i = 0; i <= calls; ++i) npu.runlist("one_" + c.key).add(ia, {c.x, c.w, c.y});
    mixed_apps.push_back(npu.create_app(make_meta()));
  }
  for (int round = 0; round < 2; ++round)
    for (size_t i = 0; i < cases.size(); ++i) npu.runlist("mixed").add(mixed_apps[i], {cases[i].x, cases[i].w, cases[i].y});
  npu.build();

  int fails = 0;
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  for (Case &c : cases) {
    const int N = c.N, y_cols = c.glu ? N / 2 : N, R = (int)c.check.size();
    npu_utils::npu_runlist &one = npu.runlist("one_" + c.key);
    one.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>(), 0xff, c.y_bytes); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> t;
    for (int it = 0; it < iters; ++it) t.push_back(one.run_ms() * 1000 / one.size());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t row_bytes = c.ybf ? (size_t)y_cols * 2 : (size_t)y_cols / 32 * 33;
    const uint8_t *ybase = c.y.map<uint8_t *>();
    std::vector<float> got((size_t)R * y_cols), model((size_t)R * y_cols), fref((size_t)R * y_cols);
    std::vector<int8_t> m(y_cols);
    std::vector<uint8_t> e(y_cols / 32), u(row_bytes);
    size_t same = 0, total = 0;
    for (int i = 0; i < R; ++i) {
      const uint8_t *yr = ybase + (size_t)c.check[i] * row_bytes;
      const float *s = &c.sums[(size_t)i * N];
      for (int n = 0; n < y_cols; ++n) model[(size_t)i * y_cols + n] = (float)c.f64[(size_t)i * y_cols + n];
      if (c.ybf) {
        const uint16_t *yb = (const uint16_t *)yr;
        for (int n = 0; n < y_cols; ++n) {
          got[(size_t)i * y_cols + n] = cpux::from_bf16(yb[n]);
          fref[(size_t)i * y_cols + n] = s[n];
          same += yb[n] == cpux::to_bf16(s[n]);
        }
        total += y_cols;
        continue;
      }
      mxint8_ref::unpack33(yr, y_cols, m.data(), e.data());
      mxint8_ref::dequantize(m.data(), e.data(), y_cols, &got[(size_t)i * y_cols]);
      std::vector<float> path(y_cols);
      for (int n = 0; n < y_cols; ++n) {
        if (c.glu) {
          const float g = s[64 * (n / 32) + n % 32], uu = s[64 * (n / 32) + 32 + n % 32];
          fref[(size_t)i * y_cols + n] = silu(g) * uu;
          path[n] = cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * uu);
          continue;
        }
        // the epilogue: a 128-col unit = panel 0 (cols 0..63) and panel 1; bf16-staged panels are rounded first
        const bool staged = c.stream || (n % 128) < 64;
        fref[(size_t)i * y_cols + n] = s[n];
        path[n] = staged ? cpux::round_to_bf16(s[n]) : s[n];
      }
      mxint8_ref::round_mx33(path.data(), y_cols, u.data(), nullptr);
      for (int b = 0; b < y_cols / 32; ++b) same += !std::memcmp(&u[b * 33], yr + b * 33, 33);
      total += y_cols / 32;
    }
    const double flops = 2.0 * c.L * (double)c.K * (double)N;
    std::printf("%-30s %8.1f us %6.2f TFLOP/s | units %6.2f%% | ", c.key.c_str(), med(t), flops / med(t) * 1e-6,
                100.0 * same / total);
    bool ok = c.glu || same == total;
    if (!c.glu) std::printf("bit-exact %s | ", same == total ? "PASS" : "FAIL");
    ok &= mxint8_ref::check("model vs fp64:", model.data(), got.data(), got.size(), true);
    if (c.glu) ok &= mxint8_ref::check("  GLU vs fp32 sums:", fref.data(), got.data(), got.size(), true);
    std::fflush(stdout);
    c.h = hash_bytes(ybase, (size_t)c.L * row_bytes);
    fails += !ok;
  }
  if (!cases.empty()) {
    npu_utils::npu_runlist &mixed = npu.runlist("mixed");
    for (Case &c : cases) {
      std::memset(c.y.map<char *>(), 0xff, c.y_bytes);
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const double us_mixed = mixed.run_ms() * 1000 / mixed.size();
    int bad = 0;
    for (Case &c : cases) {
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const size_t y_cols = c.glu ? c.N / 2 : c.N;
      const bool same = hash_bytes(c.y.map<uint8_t *>(), (size_t)c.L * (c.ybf ? y_cols * 2 : y_cols / 32 * 33)) == c.h;
      bad += !same;
      if (!same) std::printf("mixed %s: y DIFFERENT from the single runs\n", c.key.c_str());
    }
    fails += bad;
    std::printf("mixed runlist (%zu calls): %.1f us/call, %d of %zu y differ  %s\n", mixed.size(), us_mixed, bad, cases.size(),
                bad ? "FAIL" : "PASS");
  }
  std::printf("dqmm_mxw: %zu cases, %d FAIL\n", cases.size(), fails);
  return fails ? 1 : 0;
}
