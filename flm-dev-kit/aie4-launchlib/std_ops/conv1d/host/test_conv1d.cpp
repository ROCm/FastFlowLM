//===- test_conv1d.cpp - the conv1d app against the CPU ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random x, w and state; conv1d on the NPU (12 cores) against two references: a bf16 CPU one (fp32 sum, bf16 y;
// conv1d_ref: cpux::conv1d_silu's arithmetic at any D, with or without the SiLU) and an fp64 one (no rounding of y).
// The function is the build's ACTIVATION (config.toml). Test both: make test, and
// make test CONFIG=$PWD/config_none.toml OP_BLD=$PWD/build/none (from conv1d/).
// Per L:
//   1. one call with state_in == state_out (the engine's cache, in place):
//      y, new state, both checked;
//   2. one runlist of 1 cold call + N reruns (--rerun 0: N + 1 warm calls),
//      state_in != state_out so every call has the same result. It runs once
//      untimed, then y and state_out are poisoned (0xff), then R times timed;
//      the y and state_out of the first timed run are checked.
//      us/call = time / (N + 1), the median of the R runs.
// At the end: one runlist with all the L one after the other, 3 times, all
// reruns (each L leaves the rings of the cores at another slot); y and
// state_out of each L are poisoned before it and checked after it.
//
//   test_conv1d.exe --package DIR [--L 1,2,3,4,5,6,7,8,9,37,37o,100,256,256o,1023,2048,4095,4096,4097,8192,16384,65536]
//                   [--calls N] [--runs R] [--rerun 0|1]
// L has no limit in the op. The test allocates its buffers for the L it is given (65536 rows: 1 GiB each for x and y).
// The time must grow linearly with L (L 4096 .. 65536): a jump is a bug or a hidden limit. A call above 2048 rows times
// min(--calls, 20) reruns.
//
// y and state_out have one guard row after the data (poisoned 0xff): an out of range write is an error.
// Pass: rel L2 against the bf16 CPU reference <= 1e-3, cosine against fp64 >= 0.99999, no NaN, state bit-exact,
// guard rows untouched. `y hash` is an FNV-1a hash of the timed y: the same hash = the same bits (compare builds).
//
// An L with the suffix o (37o) has outliers: one x in 64 is 20..200 in size, so some conv sums are
// beyond +-44 and +-89 (the range of the exp2 of the SiLU), a case for the saturation of the kernel.
//
//===----------------------------------------------------------------------===//

#include "conv1d_seq.hpp"
#include "cpu_ref.hpp"
#include "qwen_model.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

namespace {

struct Err {
  double rel_cpu, rel_f64, cosine;
  size_t nan, off;
};

/// y (NPU) against the bf16 CPU reference and the fp64 reference.
Err compare(const uint16_t *y, const uint16_t *ref, const std::vector<double> &ref64, size_t n) {
  double num = 0, den = 0, num64 = 0, den64 = 0, dot = 0, nn = 0;
  Err e{};
  for (size_t i = 0; i < n; ++i) {
    const double a = cpux::from_bf16(y[i]), b = cpux::from_bf16(ref[i]);
    num += (a - b) * (a - b);
    den += b * b;
    num64 += (a - ref64[i]) * (a - ref64[i]);
    den64 += ref64[i] * ref64[i];
    dot += a * ref64[i];
    nn += a * a;
    e.nan += !std::isfinite(a);
    e.off += std::abs(a - b) > 1e-2 * std::abs(b) + 1e-3;
  }
  e.rel_cpu = std::sqrt(num / den);
  e.rel_f64 = std::sqrt(num64 / den64);
  e.cosine = dot / std::sqrt(nn * den64);
  return e;
}

/// The bf16 CPU reference at the package's D: y = bf16(act(sum_k w[k] xs[t + k])) in fp32, act silu (ACT_SILU, the
/// arithmetic of cpux::conv1d_silu, which has the Qwen3.6 D only) or none; state updated in place.
void conv1d_ref(const uint16_t *x, const uint16_t *w, int L, uint16_t *state, uint16_t *y) {
  constexpr int C = conv1d::D, TAPS = conv1d::TAPS, DILATION = conv1d::DILATION, STATE = conv1d::STATE_ROWS;
  std::vector<uint16_t> xs((size_t)(L + STATE) * C);
  std::memcpy(xs.data(), state, (size_t)STATE * C * 2);
  std::memcpy(xs.data() + (size_t)STATE * C, x, (size_t)L * C * 2);
#pragma omp parallel for num_threads(8) if (L > 4)
  for (int t = 0; t < L; ++t)
    for (int ch = 0; ch < C; ++ch) {
      float sum = 0.0f;
      for (int k = 0; k < TAPS; ++k)
        sum += cpux::from_bf16(w[(size_t)k * C + ch]) * cpux::from_bf16(xs[(size_t)(t + k * DILATION) * C + ch]);
      if constexpr (conv1d::ACT == conv1d::ACT_SILU)
        sum = sum / (1.0f + std::exp(-sum));
      y[(size_t)t * C + ch] = cpux::to_bf16(sum);
    }
  std::memcpy(state, xs.data() + (size_t)L * C, (size_t)STATE * C * 2);
}

/// FNV-1a 64 of a byte range.
uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
  return h;
}

/// All bytes of [p, p + n) are 0xff (a guard row nobody wrote).
bool untouched(const void *p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (((const uint8_t *)p)[i] != 0xff) return false;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,3,4,5,6,7,8,9,37,37o,100,256,256o,1023,2048,4095,4096,4097,8192,16384,65536";
  int calls = 100, runs = 5, rerun = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
  }
  // reruns of the timed runlist: --calls, at most 20 above 2048 rows (a call is 0.66 ms and more there)
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  std::vector<int> lens;
  std::vector<bool> outlier;
  std::stringstream ss(Ls);
  for (std::string s; std::getline(ss, s, ',');) {
    lens.push_back(std::stoi(s));
    outlier.push_back(s.back() == 'o');
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  constexpr int C = conv1d::D, TAPS = conv1d::TAPS, DILATION = conv1d::DILATION, STATE = conv1d::STATE_ROWS;
  std::printf("conv1d: D %d, TAPS %d, DILATION %d, ACTIVATION %s\n", C, TAPS, DILATION, conv1d::ACTIVATION);
  struct Case {
    int L;
    bool outliers;
    xrt::bo x, w, state, y, state_out;
    std::vector<uint16_t> state0;
    uint64_t hash = 0; // of the timed y
  };
  std::vector<Case> cases;
  std::vector<npu_utils::npu_app> timed_apps;
  std::uniform_real_distribution<float> ud(0, 1);
  for (size_t li = 0; li < lens.size(); ++li) {
    const int L = lens[li];
    // y and state_out: one guard row after the data
    Case c{L, outlier[li], xrt::ext::bo{device, (size_t)L * C * 2}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
           xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)(L + 1) * C * 2},
           xrt::ext::bo{device, (size_t)(STATE + 1) * C * 2}, {}};
    for (size_t i = 0; i < (size_t)L * C; ++i) {
      float v = nd(gen);
      if (c.outliers && ud(gen) < 1.0f / 64) v = (ud(gen) < 0.5f ? -1 : 1) * (20 + 180 * ud(gen));
      c.x.map<uint16_t *>()[i] = cpux::to_bf16(v);
    }
    for (size_t i = 0; i < (size_t)TAPS * C; ++i) c.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
    c.state0.resize((size_t)STATE * C);
    for (auto &v : c.state0) v = cpux::to_bf16(nd(gen));
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    for (xrt::bo *b : {&c.x, &c.w, &c.state}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    // in place: the engine's cache (state_out is state_in)
    npu.runlist(std::format("inplace_{}{}", L, c.outliers ? "o" : ""))
        .add(npu.create_app(std::make_unique<conv1d::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                               Bind{2, 0})),
             {c.x, c.w, c.state, c.y});
    // timed: state_out is its own buffer, so every call gives the same y
    auto meta = std::make_unique<conv1d::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0});
    meta->rerun = rerun != 0;
    const npu_utils::npu_app app = npu.create_app(std::move(meta));
    for (int i = 0; i <= calls_of(L); ++i)
      npu.runlist(std::format("timed_{}{}", L, c.outliers ? "o" : "")).add(app, {c.x, c.w, c.state, c.y, c.state_out});
    timed_apps.push_back(app);
    cases.push_back(std::move(c));
  }
  for (int i = 0; i < 3; ++i) // all the L in turn, 3 times: reruns that start at other ring slots
    for (size_t k = 0; k < cases.size(); ++k) {
      Case &c = cases[k];
      npu.runlist("mixed").add(timed_apps[k], {c.x, c.w, c.state, c.y, c.state_out});
    }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * C;
    // references: the CPU one (state updated in place) and fp64
    std::vector<uint16_t> ref(n), st = c.state0;
    conv1d_ref(c.x.map<uint16_t *>(), c.w.map<uint16_t *>(), c.L, st.data(), ref.data());
    std::vector<double> ref64(n);
    {
      const uint16_t *x = c.x.map<uint16_t *>(), *w = c.w.map<uint16_t *>();
#pragma omp parallel for num_threads(8)
      for (int t = 0; t < c.L; ++t)
        for (int ch = 0; ch < C; ++ch) {
          double s = 0;
          for (int k = 0; k < TAPS; ++k) {
            const int row = t + k * DILATION; // row 0..STATE-1 is the state
            const double v = row < STATE ? cpux::from_bf16(c.state0[(size_t)row * C + ch])
                                         : cpux::from_bf16(x[(size_t)(row - STATE) * C + ch]);
            s += (double)cpux::from_bf16(w[(size_t)k * C + ch]) * v;
          }
          ref64[(size_t)t * C + ch] = conv1d::ACT == conv1d::ACT_SILU ? s / (1.0 + std::exp(-s)) : s;
        }
    }

    // 1. in place
    std::memset(c.y.map<char *>(), 0xff, (n + C) * 2); // the data and the guard row
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(std::format("inplace_{}{}", c.L, c.outliers ? "o" : "")).run_ms();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const Err e1 = compare(c.y.map<uint16_t *>(), ref.data(), ref64, n);
    const bool st1_bad = std::memcmp(c.state.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard1_bad = !untouched(c.y.map<uint16_t *>() + n, C * 2);
    const bool ok1 = e1.rel_cpu <= 1e-3 && e1.cosine >= 0.99999 && !e1.nan && !st1_bad && !guard1_bad &&
                     e1.off < n / 1000 + 1;

    // 2. timed rerun runlist (state_in is the in-place output now: restore it)
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    c.state.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu_utils::npu_runlist &timed = npu.runlist(std::format("timed_{}{}", c.L, c.outliers ? "o" : ""));
    timed.run_ms();
    std::memset(c.y.map<char *>(), 0xff, (n + C) * 2); // a timed run that writes nothing fails
    std::memset(c.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    double us = timed.run_ms() * 1000 / timed.size();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE); // the first timed run is the checked one
    c.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    {
      std::vector<double> all{us};
      for (int r = 1; r < runs; ++r) all.push_back(timed.run_ms() * 1000 / timed.size());
      std::sort(all.begin(), all.end());
      us = all[all.size() / 2];
    }
    const Err e2 = compare(c.y.map<uint16_t *>(), ref.data(), ref64, n);
    const bool st2_bad = std::memcmp(c.state_out.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard2_bad = !untouched(c.y.map<uint16_t *>() + n, C * 2) ||
                            !untouched(c.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
    const bool ok2 = e2.rel_cpu <= 1e-3 && e2.cosine >= 0.99999 && !e2.nan && !st2_bad && !guard2_bad &&
                     e2.off < n / 1000 + 1;
    if (!ok2) { // the first elements that differ
      int shown = 0;
      const uint16_t *yy = c.y.map<uint16_t *>();
      for (size_t i = 0; i < n && shown < 12; ++i)
        if (std::abs(cpux::from_bf16(yy[i]) - cpux::from_bf16(ref[i])) > 1e-2 * std::abs(cpux::from_bf16(ref[i])) + 1e-3) {
          std::printf("  row %zu ch %zu: got %g ref %g fp64 %g\n", i / C, i % C, cpux::from_bf16(yy[i]),
                      cpux::from_bf16(ref[i]), ref64[i]);
          ++shown;
        }
    }
    fails += !ok1 + !ok2;
    c.hash = fnv1a(c.y.map<uint16_t *>(), n * 2);
    std::printf("L %4d%s inplace %s (rel cpu %.2e, state %s)  timed %s: rel cpu %.2e  rel fp64 %.2e  cos %.8f  off %zu"
                "  NaN %zu  state %s  guard %s  y hash %016llx  %8.1f us/call %6.1f GB/s (median of %d; 1 cold + %d %s)\n",
                c.L, c.outliers ? "o" : " ", ok1 ? "PASS" : "FAIL", e1.rel_cpu, st1_bad ? "DIFF" : "exact", ok2 ? "PASS" : "FAIL", e2.rel_cpu,
                e2.rel_f64, e2.cosine, e2.off, e2.nan, st2_bad ? "DIFF" : "exact", guard2_bad ? "HIT" : "ok",
                (unsigned long long)c.hash, us, (double)c.L * C * 4 / (us * 1e3), runs, calls_of(c.L), rerun ? "rerun" : "warm");
  }
  // The mixed runlist: every L after every other L as a rerun. The same y bits and state as the timed run.
  for (Case &c : cases) {
    std::memset(c.y.map<char *>(), 0xff, ((size_t)c.L * C + C) * 2);
    std::memset(c.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  npu.runlist("mixed").run_ms();
  int mixed_bad = 0;
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * C;
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const bool bad = fnv1a(c.y.map<uint16_t *>(), n * 2) != c.hash || !untouched(c.y.map<uint16_t *>() + n, C * 2) ||
                     std::memcmp(c.state_out.map<uint16_t *>(), c.x.map<uint16_t *>() + (size_t)(c.L - STATE) * C,
                                 c.L >= STATE ? (size_t)STATE * C * 2 : 0) != 0;
    if (bad) std::printf("mixed: L %d%s differs from its timed run\n", c.L, c.outliers ? "o" : "");
    mixed_bad += bad;
  }
  std::printf("mixed runlist (%zu calls, %s): %s\n", npu.runlist("mixed").size(), rerun ? "rerun" : "warm",
              mixed_bad ? "FAIL" : "PASS");

  // valid < L tests: verify y[0..valid-1], y[0..min(L, ceil32(valid))-1], bit-exact state_out at row valid, and guards.
  int valid_bad = 0;
  {
    struct VCase {
      int L, valid;
      xrt::bo x, w, state_in, state_ip, y, state_out;
      std::vector<uint16_t> state0;
    };
    npu_utils::npu_app_manager vnpu(device, package);
    std::vector<VCase> vcases;
    for (auto [L, V] : std::vector<std::pair<int, int>>{{128, 37}, {512, 300}, {64, 37}, {32, 3}, {32, 2}}) {
      VCase vc{L, V, xrt::ext::bo{device, (size_t)L * C * 2}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
               xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)STATE * C * 2},
               xrt::ext::bo{device, (size_t)(L + 1) * C * 2}, xrt::ext::bo{device, (size_t)(STATE + 1) * C * 2}, {}};
      for (size_t i = 0; i < (size_t)L * C; ++i) vc.x.map<uint16_t *>()[i] = cpux::to_bf16(nd(gen));
      for (size_t i = 0; i < (size_t)TAPS * C; ++i) vc.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
      vc.state0.resize((size_t)STATE * C);
      for (auto &sv : vc.state0) sv = cpux::to_bf16(nd(gen));
      std::memcpy(vc.state_in.map<uint16_t *>(), vc.state0.data(), vc.state0.size() * 2);
      std::memcpy(vc.state_ip.map<uint16_t *>(), vc.state0.data(), vc.state0.size() * 2);
      for (xrt::bo *b : {&vc.x, &vc.w, &vc.state_in, &vc.state_ip}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const std::string tag = std::format("{}_{}", L, V);
      vnpu.runlist("vip_" + tag)
          .add(vnpu.create_app(std::make_unique<conv1d::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                                  Bind{2, 0}, V)),
               {vc.x, vc.w, vc.state_ip, vc.y});
      auto meta = std::make_unique<conv1d::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0}, V);
      meta->rerun = rerun != 0;
      const npu_utils::npu_app app = vnpu.create_app(std::move(meta));
      for (int i = 0; i <= 8; ++i)
        vnpu.runlist("vrep_" + tag).add(app, {vc.x, vc.w, vc.state_in, vc.y, vc.state_out});
      vnpu.runlist("vmix").add(app, {vc.x, vc.w, vc.state_in, vc.y, vc.state_out});
      vcases.push_back(std::move(vc));
    }
    vnpu.build();
    for (VCase &vc : vcases) {
      const int n_run = std::min(vc.L, (vc.valid + 31) / 32 * 32);
      std::vector<uint16_t> ref_y((size_t)n_run * C), st_n = vc.state0, st_v = vc.state0;
      conv1d_ref(vc.x.map<uint16_t *>(), vc.w.map<uint16_t *>(), n_run, st_n.data(), ref_y.data());
      {
        std::vector<uint16_t> tmp_y((size_t)vc.valid * C);
        conv1d_ref(vc.x.map<uint16_t *>(), vc.w.map<uint16_t *>(), vc.valid, st_v.data(), tmp_y.data());
      }
      std::vector<double> ref64((size_t)n_run * C);
      const uint16_t *xp = vc.x.map<uint16_t *>(), *wp = vc.w.map<uint16_t *>();
      for (int t = 0; t < n_run; ++t)
        for (int ch = 0; ch < C; ++ch) {
          double s = 0;
          for (int k = 0; k < TAPS; ++k) {
            const int row = t + k * DILATION;
            const double v = row < STATE ? cpux::from_bf16(vc.state0[(size_t)row * C + ch])
                                         : cpux::from_bf16(xp[(size_t)(row - STATE) * C + ch]);
            s += (double)cpux::from_bf16(wp[(size_t)k * C + ch]) * v;
          }
          ref64[(size_t)t * C + ch] = conv1d::ACT == conv1d::ACT_SILU ? s / (1.0 + std::exp(-s)) : s;
        }
      const std::string tag = std::format("{}_{}", vc.L, vc.valid);
      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vnpu.runlist("vip_" + tag).run_ms();
      vc.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      vc.state_ip.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const Err ev1 = compare(vc.y.map<uint16_t *>(), ref_y.data(), ref64, (size_t)vc.valid * C);
      const Err en1 = compare(vc.y.map<uint16_t *>(), ref_y.data(), ref64, (size_t)n_run * C);
      const bool st1_bad = std::memcmp(vc.state_ip.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g1_bad = !untouched(vc.y.map<uint16_t *>() + (size_t)n_run * C, (size_t)(vc.L + 1 - n_run) * C * 2);

      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * C * 2);
      std::memset(vc.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vnpu.runlist("vrep_" + tag).run_ms();
      vc.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const Err ev2 = compare(vc.y.map<uint16_t *>(), ref_y.data(), ref64, (size_t)vc.valid * C);
      const Err en2 = compare(vc.y.map<uint16_t *>(), ref_y.data(), ref64, (size_t)n_run * C);
      const bool st2_bad = std::memcmp(vc.state_out.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g2_bad = !untouched(vc.y.map<uint16_t *>() + (size_t)n_run * C, (size_t)(vc.L + 1 - n_run) * C * 2) ||
                          !untouched(vc.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
      const bool ok = ev1.rel_cpu <= 1e-3 && ev1.cosine >= 0.99999 && !ev1.nan && !st1_bad && !g1_bad &&
                      en1.rel_cpu <= 1e-3 && !en1.nan && ev2.rel_cpu <= 1e-3 && ev2.cosine >= 0.99999 && !ev2.nan &&
                      en2.rel_cpu <= 1e-3 && !en2.nan && !st2_bad && !g2_bad;
      std::printf("valid<L (%4d, valid %3d, n %3d): %s  y[0..valid) cos %.8f rel %.2e  state %s/%s  guard %s\n",
                  vc.L, vc.valid, n_run, ok ? "PASS" : "FAIL", ev2.cosine, ev2.rel_cpu,
                  st1_bad ? "DIFF" : "exact", st2_bad ? "DIFF" : "exact", (g1_bad || g2_bad) ? "HIT" : "ok");
      valid_bad += !ok;
    }
    for (VCase &vc : vcases) {
      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * C * 2);
      std::memset(vc.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    vnpu.runlist("vmix").run_ms();
    vnpu.runlist("vmix").run_ms();
    for (VCase &vc : vcases) {
      std::vector<uint16_t> st_v = vc.state0, tmp_y((size_t)vc.valid * C);
      conv1d_ref(vc.x.map<uint16_t *>(), vc.w.map<uint16_t *>(), vc.valid, st_v.data(), tmp_y.data());
      vc.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      valid_bad += std::memcmp(vc.state_out.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
    }
  }
  return fails + mixed_bad + valid_bad ? 1 : 0;
}
