//===- test_conv1d.cpp - the conv1d app against the CPU ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random x, w and state; conv1d on the NPU (12 cores) against
// cpux::conv1d_silu, the state updated in place (one buffer, as the engine's
// cache). Each L is one call (checked), then a runlist of 16 calls (timed).
//
//   test_conv1d.exe --package DIR [--L 1,256,2048] [--iters N]
//
//===----------------------------------------------------------------------===//

#include "conv1d_seq.hpp"
#include "cpu_ref.hpp"
#include "qwen_model.hpp"
#include "npu_utils/npu_utils.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  std::string package, Ls = "1,37,256";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  std::vector<int> lens;
  std::stringstream ss(Ls);
  for (std::string s; std::getline(ss, s, ',');) lens.push_back(std::stoi(s));

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  constexpr int C = conv1d::D, TAPS = conv1d::TAPS, STATE = conv1d::STATE_ROWS;
  static_assert(C == LIN_QKV && STATE == qwen3_5_spec::linear_conv_state, "cpux::conv1d_silu has the Qwen3.6 numbers");
  struct Case {
    int L;
    xrt::bo x, w, state, y;
    std::vector<uint16_t> state0;
  };
  std::vector<Case> cases;
  for (int L : lens) {
    Case c{L, xrt::ext::bo{device, (size_t)L * C * 2}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
           xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)L * C * 2}, {}};
    for (size_t i = 0; i < (size_t)L * C; ++i) c.x.map<uint16_t *>()[i] = cpux::to_bf16(nd(gen));
    for (size_t i = 0; i < (size_t)TAPS * C; ++i) c.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
    c.state0.resize((size_t)STATE * C);
    for (auto &v : c.state0) v = cpux::to_bf16(nd(gen));
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    std::memset(c.y.map<char *>(), 0xff, (size_t)L * C * 2);
    for (xrt::bo *b : {&c.x, &c.w, &c.state, &c.y}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = std::format("conv1d_{}", L);
    apps[key] = npu.create_app(
        std::make_unique<conv1d::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{2, 0}));
    npu.runlist("one_" + key).add(apps.at(key), {c.x, c.w, c.state, c.y});
    for (int i = 0; i < 16; ++i) npu.runlist("many_" + key).add(apps.at(key), {c.x, c.w, c.state, c.y});
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const std::string key = std::format("conv1d_{}", c.L);
    npu.runlist("one_" + key).run_ms();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<uint16_t> ref((size_t)c.L * C), st = c.state0;
    cpux::conv1d_silu(c.x.map<uint16_t *>(), c.w.map<uint16_t *>(), c.L, st.data(), ref.data());
    const uint16_t *y = c.y.map<uint16_t *>(), *s = c.state.map<uint16_t *>();
    double num = 0, den = 0;
    size_t bad = 0, off = 0; // not `far`: a macro of Windows' headers
    for (size_t i = 0; i < ref.size(); ++i) {
      const double a = cpux::from_bf16(y[i]), b = cpux::from_bf16(ref[i]);
      num += (a - b) * (a - b);
      den += b * b;
      bad += !std::isfinite(a);
      off += std::abs(a - b) > 1e-2 * std::abs(b) + 1e-3;
    }
    const size_t st_bad = std::memcmp(s, st.data(), st.size() * 2) != 0;
    const double rel = std::sqrt(num / den);
    const bool ok = rel < 5e-3 && !bad && !st_bad && off < ref.size() / 1000 + 1;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + key);
    many.run_ms();
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t);
      sum += t;
    }
    std::printf("L %5d  y rel L2 %.2e  off %zu  NaN %zu  state %s  %s   %8.1f us/call (best of %d, mean %.1f)\n", c.L,
                rel, off, bad, st_bad ? "DIFF" : "exact", ok ? "PASS" : "FAIL", best * 1000 / 16, iters,
                sum / iters * 1000 / 16);
  }
  return fails ? 1 : 0;
}
