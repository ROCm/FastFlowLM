//===- test_mm_k.cpp - the check of the streamed-K images mm_k, mm_glu_k of the op mm -----------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// For each case K:N:bias:act[:glu] and each L of --L: random x (N(0, 1)), W (N(0, 1 / sqrt K)), bias (N(0, 0.25)); a cold call alone into
// poisoned y, then the runlist (1 cold call + --calls reruns) once untimed and --iters times timed (us per call, median). A run passes if
//   - the CPU check of test_mm.cpp passes (sampled rows; plain: cosine and excess over the bf16 floor; GLU: rel and the check against
//     the plain image mm_k on the same pack, act none),
//   - every y equals the cold y bit for bit and the 8 guard rows after row L - 1 keep their poison.
// A K above X_K also goes through the entry points of the op (mm::weight_bytes, mm::pack_rows, mm::pack_glu_rows, mm::metadata): the same
// bytes as mm_k, and the app is the one plan() takes.
//
//   test_mm_k.exe --package PKG [--cases K:N:bias:act[:glu],...] [--L 1,64,300] [--calls 20] [--iters 5]
//   act: 0 none, 1 gelu, 2 silu (GLU only). N: the rows of W (GLU: gate and up together).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "mm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <sstream>

namespace {

using mm::Act;
float bf(uint16_t h) { return cpux::from_bf16(h); }
uint16_t tobf(float f) { return cpux::to_bf16(f); }
constexpr int kGuardRows = 8;

std::vector<std::string> split(const std::string &s, char sep = ',') {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, sep);)
    if (!t.empty()) v.push_back(t);
  return v;
}
uint64_t hash_y(const uint16_t *y, int L, int width, int stride) {
  uint64_t h = 1469598103934665603ull;
  for (int t = 0; t < L; ++t)
    for (int j = 0; j < width; ++j) h = (h ^ y[(size_t)t * stride + j]) * 1099511628211ull;
  return h;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, cases_arg = "4608:1024:1:0,4608:1024:0:2:1,6144:1024:1:1,6144:1024:0:2:1", lens = "1,64,300";
  int calls = 20, iters = 5, plan_only = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--plan") plan_only = std::atoi(argv[i + 1]);
  }
  const auto t_start = std::chrono::steady_clock::now();
  struct Case {
    int K, N, N_pad, L, width;
    bool bias, glu;
    Act act;
    std::string key;
    std::vector<float> W;
    std::vector<uint16_t> bias_v;
    xrt::bo x, wp, y, y_plain;
    npu_utils::npu_app app, app_plain;
  };
  std::vector<std::unique_ptr<Case>> cases;
  std::vector<int> Ls;
  for (const std::string &t : split(lens)) Ls.push_back(std::stoi(t));
  if (plan_only) { // the parts and units of each case (no NPU)
    for (const std::string &cs : split(cases_arg))
      for (int L : Ls) {
        const auto f = split(cs, ':');
        const int K = std::stoi(f[0]), N = std::stoi(f[1]);
        const bool glu = f.size() > 4 && std::stoi(f[4]);
        const mm_k::Plan p = mm_k::plan(K, L, N, (Act)std::stoi(f[3]), std::stoi(f[2]), glu);
        std::printf("K %d N %d L %d %s: P %d S %d C %d D %d hs %d NB %d Q %d units %d cols %d %d %d wb %zu\n", K, N, L, p.img->name, p.pt.P, p.pt.S,
                    p.pt.C, p.pt.D, p.pt.hs, p.NB, p.Q, p.units, p.col_first[1], p.col_first[2] - p.col_first[1], p.col_first[3] - p.col_first[2],
                    mm_k::weight_bytes(K, N, std::stoi(f[2])));
      }
    return 0;
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind b0{0, 0}, b1{1, 0}, b2{2, 0};
  for (const std::string &cs : split(cases_arg)) {
    const auto f = split(cs, ':');
    const int K = std::stoi(f[0]), N = std::stoi(f[1]);
    const bool bias = std::stoi(f[2]), glu = f.size() > 4 && std::stoi(f[4]);
    const Act act = (Act)std::stoi(f[3]);
    const int N_pad = mm::round_up(N, 64);
    // the weights of the case (one set for all L)
    std::vector<float> W((size_t)N_pad * K, 0.0f);
    std::vector<uint16_t> rows((size_t)N_pad * K, 0), bias_v(N_pad, 0);
    std::mt19937 gen(N + K + bias);
    std::normal_distribution<float> nd(0, 1);
    const float wsc = 1.0f / std::sqrt((float)K);
    cpux::normal_fill((size_t)N * K, gen(), [&](size_t i, float v) { rows[i] = tobf(wsc * v), W[i] = bf(rows[i]); });
    for (int n = 0; n < N; ++n)
      if (bias) bias_v[n] = tobf(0.5f * nd(gen));
    xrt::bo wp = xrt::ext::bo{device, mm_k::weight_bytes(K, N, bias)};
    mm_k::pack_rows(K, wp.map<uint8_t *>(), rows.data(), bias ? bias_v.data() : nullptr, N, N);
    const bool streamed = mm::k_streamed(K, bias);
    if (streamed) { // the entry points of the op give the same bytes
      std::vector<uint8_t> op_wp(mm::weight_bytes(K, N, bias));
      mm::pack_rows(K, op_wp.data(), rows.data(), bias ? bias_v.data() : nullptr, N, N);
      if (op_wp.size() != wp.size() || std::memcmp(op_wp.data(), wp.map<uint8_t *>(), op_wp.size())) {
        std::printf("K %d N %d: mm::pack_rows differs from mm_k::pack_rows\n", K, N);
        return 1;
      }
    }
    if (glu) { // pack_glu_rows (gate and up apart) gives the same bytes on the panel-ordered rows
      const int half = N_pad / 2;
      std::vector<uint16_t> gate((size_t)half * K), up((size_t)half * K), bg(half), bu(half);
      for (int p = 0; p < N_pad / 64; ++p)
        for (int r = 0; r < 32; ++r) {
          std::memcpy(&gate[(size_t)(p * 32 + r) * K], &rows[(size_t)(p * 64 + r) * K], (size_t)K * 2);
          std::memcpy(&up[(size_t)(p * 32 + r) * K], &rows[(size_t)(p * 64 + 32 + r) * K], (size_t)K * 2);
          bg[p * 32 + r] = bias_v[p * 64 + r], bu[p * 32 + r] = bias_v[p * 64 + 32 + r];
        }
      std::vector<uint8_t> gp(wp.size());
      mm_k::pack_glu_rows(K, gp.data(), gate.data(), up.data(), bias ? bg.data() : nullptr, bias ? bu.data() : nullptr, half);
      if (std::memcmp(gp.data(), wp.map<uint8_t *>(), gp.size())) {
        std::printf("K %d N %d: pack_glu_rows differs from pack_rows\n", K, N);
        return 1;
      }
      if (streamed) mm::pack_glu_rows(K, gp.data(), gate.data(), up.data(), bias ? bg.data() : nullptr, bias ? bu.data() : nullptr, half);
      if (std::memcmp(gp.data(), wp.map<uint8_t *>(), gp.size())) {
        std::printf("K %d N %d: mm::pack_glu_rows differs from pack_rows\n", K, N);
        return 1;
      }
    }
    wp.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int L : Ls) {
      auto c = std::make_unique<Case>();
      c->K = K, c->N = N, c->N_pad = N_pad, c->L = L, c->bias = bias, c->glu = glu, c->act = act, c->width = glu ? N_pad / 2 : N_pad;
      c->key = std::format("K{}_N{}_b{}_a{}_g{}_L{}", K, N, (int)bias, (int)act, (int)glu, L);
      c->W = W, c->bias_v = bias_v, c->wp = wp;
      c->x = xrt::ext::bo{device, (size_t)L * K * 2};
      c->y = xrt::ext::bo{device, (size_t)(L + kGuardRows) * c->width * 2};
      uint16_t *x = c->x.map<uint16_t *>();
      cpux::normal_fill((size_t)L * K, L + K + N, [x](size_t i, float v) { x[i] = tobf(v); });
      c->x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      if (streamed) { // the app of the op (plan() takes mm_k / mm_glu_k)
        auto meta = std::make_unique<mm::metadata>(K, L, N, act, b0, b1, b2, 0, 0, bias, -1, 0, 0, glu);
        meta->rerun = true;
        c->app = npu.create_app(std::move(meta));
      } else {
        auto meta = std::make_unique<mm_k::metadata>(K, L, N, act, b0, b1, b2, bias, glu);
        meta->rerun = true;
        c->app = npu.create_app(std::move(meta));
      }
      npu.runlist("one_" + c->key).add(c->app, {c->x, c->wp, c->y});
      for (int i = 0; i <= calls; ++i) npu.runlist("many_" + c->key).add(c->app, {c->x, c->wp, c->y});
      if (glu) { // the plain image on the same pack: gate | up
        c->y_plain = xrt::ext::bo{device, (size_t)L * N_pad * 2};
        auto pm = std::make_unique<mm_k::metadata>(K, L, N, Act::none, b0, b1, b2, bias, false);
        pm->rerun = true;
        c->app_plain = npu.create_app(std::move(pm));
        npu.runlist("plain_" + c->key).add(c->app_plain, {c->x, c->wp, c->y_plain});
      }
      cases.push_back(std::move(c));
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms; %zu cases\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms(), cases.size());
  std::fflush(stdout);
  auto poison = [](xrt::bo &y) {
    std::memset(y.map<char *>(), 0xff, y.size());
    y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  auto run = [&](const std::string &list, xrt::bo &y) {
    poison(y);
    double ms = 0;
    try {
      ms = npu.runlist(list).run_ms();
    } catch (const std::exception &e) {
      std::printf("%s: the run failed (%s)\n", list.c_str(), e.what());
      std::fflush(stdout);
      std::exit(1);
    }
    y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    return ms * 1000 / npu.runlist(list).size();
  };
  int fails = 0, passes = 0;
  for (auto &cp : cases) {
    Case &c = *cp;
    const int K = c.K, N = c.N, L = c.L, width = c.width;
    std::vector<int> rows;
    for (int t = 0; t < L; ++t)
      if (t < 24 || t >= L - 8 || t % 13 == 0) rows.push_back(t);
    const size_t R = rows.size();
    auto gate_act = [&](float g) -> float {
      return c.act == Act::silu   ? (float)(g / (1.0 + std::exp(-(double)g)))
             : c.act == Act::gelu ? (float)(0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))))
                                  : g;
    };
    auto glu_h = [&](float g, float u) { return bf(tobf(bf(tobf(gate_act(bf(tobf(g))))) * bf(tobf(u)))); };
    std::vector<float> want_y(R * width, 0.0f), sum(c.glu ? R * c.N_pad : 0);
    const uint16_t *xh = c.x.map<uint16_t *>();
#pragma omp parallel for num_threads(8) schedule(dynamic, 4)
    for (size_t i = 0; i < R; ++i) {
      std::vector<float> xf(K);
      for (int k = 0; k < K; ++k) xf[k] = bf(xh[(size_t)rows[i] * K + k]);
      for (int r = 0; r < c.N_pad; ++r) {
        const float *wr = c.W.data() + (size_t)r * K;
        double acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int k = 0; k < K; ++k) acc += (double)xf[k] * wr[k];
        const float t = (float)(acc + (c.bias ? bf(c.bias_v[r]) : 0.0f));
        if (c.glu) sum[i * c.N_pad + r] = t;
        else want_y[i * width + r] = gate_act(t);
      }
    }
    if (c.glu)
      for (size_t i = 0; i < R; ++i)
        for (int j = 0; j < width; ++j)
          want_y[i * width + j] = glu_h(sum[i * c.N_pad + 64 * (j / 32) + j % 32], sum[i * c.N_pad + 64 * (j / 32) + 32 + j % 32]);
    const int ncols = c.glu ? width : N;
    std::vector<float> want_plain;
    if (c.glu) {
      run("plain_" + c.key, c.y_plain);
      const uint16_t *gp = c.y_plain.map<uint16_t *>();
      want_plain.resize(R * width);
      for (size_t i = 0; i < R; ++i)
        for (int j = 0; j < width; ++j) {
          const uint16_t *pr = gp + (size_t)rows[i] * c.N_pad + 64 * (j / 32) + j % 32;
          want_plain[i * width + j] = glu_h(bf(pr[0]), bf(pr[32]));
        }
    }
    size_t guard = 0, nan = 0;
    auto guard_check = [&] {
      const uint16_t *ys = c.y.map<uint16_t *>();
      for (size_t i = (size_t)L * width; i < (size_t)(L + kGuardRows) * width; ++i) guard += ys[i] != 0xffff;
    };
    run("one_" + c.key, c.y);
    guard_check();
    const uint16_t *ys = c.y.map<uint16_t *>();
    const uint64_t cold = hash_y(ys, L, width, width);
    std::vector<uint16_t> got(R * width);
    for (size_t i = 0; i < R; ++i) std::memcpy(&got[i * width], ys + (size_t)rows[i] * width, (size_t)width * 2);
    run("many_" + c.key, c.y);
    guard_check();
    bool same = hash_y(c.y.map<uint16_t *>(), L, width, width) == cold;
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
      t.push_back(run("many_" + c.key, c.y));
      same = same && hash_y(c.y.map<uint16_t *>(), L, width, width) == cold;
      guard_check();
    }
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    double dot = 0, ng = 0, nr = 0, num = 0, floor_num = 0, num_plain = 0, den_plain = 0;
    for (size_t i = 0; i < R; ++i)
      for (int j = 0; j < ncols; ++j) {
        const double g = bf(got[i * width + j]), f = want_y[i * width + j], q = bf(tobf(want_y[i * width + j]));
        nan += !std::isfinite(g);
        dot += g * f, ng += g * g, nr += f * f, num += (g - f) * (g - f), floor_num += (q - f) * (q - f);
        if (c.glu) num_plain += (g - want_plain[i * width + j]) * (g - want_plain[i * width + j]), den_plain += (double)want_plain[i * width + j] * want_plain[i * width + j];
      }
    const double rel_plain = c.glu ? std::sqrt(num_plain / den_plain) : 0.0;
    const double cosine = dot / std::sqrt(ng * nr), rel = std::sqrt(num / nr), fl = std::sqrt(floor_num / nr);
    const double excess = std::sqrt(std::max(0.0, rel * rel - fl * fl));
    const double cos_min = std::min(c.act == Act::gelu ? 0.99999 : 0.9999985, 1 - fl * fl / 2 - 1e-7);
    const bool num_ok = c.glu ? (rel <= 2e-3 && rel_plain <= 2e-3 && cosine >= 0.99999 && (c.act != Act::none || rel_plain == 0.0))
                              : (cosine >= cos_min && excess <= 1e-3);
    const bool ok = num_ok && !nan && same && !guard;
    fails += !ok, passes += ok;
    const mm_k::Plan p = mm_k::plan(K, L, N, c.act, c.bias, c.glu);
    const char *an = c.act == Act::silu ? "silu" : c.act == Act::gelu ? "gelu" : "none";
    std::printf("RES|%s|%d|%d|%d|%d|%s|P%d S%d|cos %.7f|rel %.2e|floor %.2e|excess %.2e|plain %.2e|guard %zu|%s|%s|%.1f\n", p.img->name, L, K, N,
                (int)c.bias, an, p.pt.P, p.pt.S, cosine, rel, fl, excess, rel_plain, guard, same ? "same" : "DIFF", ok ? "PASS" : "FAIL", us);
    std::fflush(stdout);
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::printf("%d of %d runs PASS; wall %.1f s\n%s\n", passes, passes + fails, wall, fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
