//===- test_rms_add_mxint8.cpp - rms_add_mxint8 against the CPU --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Tests rms_add_mxint8 across all [io] combinations:
//   - r = "bf16" or r = "mx33" (bit-exact h = bf16(fp32(x) + fp32(dequant_mx33(r))), cos == 1.0)
//   - out_h = "bf16" or out_h = "none" (verifies zero writes past y)
//   - Both 5-arg yh Bind (compatible with --save/--cmp) and 6-arg separate (y, h) Binds
//     with compact y [L * Y_ROW_BYTES], 0xa5 canary gap, and separate h [L * D] bf16.
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "mxint8_ref.hpp"
#include "rms_add_mxint8_seq.hpp"
#include "rms_add_grouped_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_add_mxint8::D;
using rms_add_mxint8::R_ROW_BYTES;
using rms_add_mxint8::Y_ROW_BYTES;

static uint16_t bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float f32(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static float model_s(const uint16_t *h) {
  float s0[32] = {}, s1[32] = {}, t[32], u[16];
  for (int i = 0; i < D / 64; ++i)
    for (int j = 0; j < 32; ++j) {
      const float a = f32(h[64 * i + j]), b = f32(h[64 * i + 32 + j]);
      s0[j] += a * a;
      s1[j] += b * b;
    }
  for (int j = 0; j < 32; ++j) t[j] = s0[j] + s1[j];
  for (int j = 0; j < 16; ++j) u[j] = t[j] + t[j + 16];
  for (int k = 8; k >= 1; k /= 2)
    for (int j = 0; j < k; ++j) u[j] = u[j] + u[j + k];
  volatile float m = u[0] * (1.0f / D);
  m = m + (float)rms_add_mxint8::EPS;
  const float half = m * 0.5f;
  float y = mxint8_ref::u2f(0x5f3759df - (int32_t)(mxint8_ref::f2u(m) >> 1));
  for (int k = 0; k < 3; ++k) {
    volatile float a = y * y;
    volatile float b = half * a;
    volatile float c = 1.5f - b;
    y = y * c;
  }
  return y;
}

static void reference(const uint16_t *x, const uint8_t *r_raw, const uint16_t *w, int L, uint16_t *h, uint8_t *y,
                      float *y32) {
  std::vector<float> yf(D), rf(D);
  std::vector<int8_t> m(D);
  std::vector<uint8_t> E(D / 32);
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * D;
    if constexpr (rms_add_mxint8::FMT_R == rms_add_mxint8::FMT_MX33) {
      mxint8_ref::unpack33(r_raw + (size_t)t * R_ROW_BYTES, D, m.data(), E.data());
      mxint8_ref::dequantize(m.data(), E.data(), D, rf.data());
    } else {
      const uint16_t *rb = reinterpret_cast<const uint16_t *>(r_raw) + at;
      for (int i = 0; i < D; ++i) rf[i] = f32(rb[i]);
    }
    double sumsq = 0;
    for (int i = 0; i < D; ++i) {
      h[at + i] = bf16(f32(x[at + i]) + rf[i]);
      sumsq += (double)f32(h[at + i]) * f32(h[at + i]);
    }
    const float s = model_s(h + at);
    const float s32 = (float)(1.0 / std::sqrt(sumsq / D + rms_add_mxint8::EPS));
    for (int i = 0; i < D; ++i) {
      const float p = f32(h[at + i]) * f32(w[i]);
      yf[i] = p * s;
      y32[at + i] = p * s32;
    }
    mxint8_ref::quantize(yf.data(), D, m.data(), E.data());
    mxint8_ref::pack33(m.data(), E.data(), D, y + (size_t)t * Y_ROW_BYTES);
  }
}

struct Error {
  size_t h_bad = 0, y_bad = 0;
  bool ok = false;
};

int main(int argc, char **argv) {
  if constexpr (rms_add_mxint8::GROUPS > 1 || rms_add_mxint8::HAS_R == 0 || rms_add_mxint8::HAS_SCALE != 0) {
    return rms_add_grouped_test::run<true, rms_add_mxint8::D, rms_add_mxint8::GROUPS, rms_add_mxint8::HAS_R,
                                     rms_add_mxint8::HAS_SCALE, rms_add_mxint8::WRITE_H,
                                     rms_add_mxint8::FMT_R == rms_add_mxint8::FMT_MX33 ? 1 : 0,
                                     rms_add_mxint8::R_ROW_BYTES, rms_add_mxint8::Y_ROW_BYTES,
                                     rms_add_mxint8::metadata>(
        argc, argv, rms_add_mxint8::EPS, "rms_add_mxint8");
  }
  std::string package, Ls = "1,2,3,5,6,7,8,12,13,16,32,36,37,64,100,256,2048,4095,4096,4097,8192,16384,65536", save, cmp;
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
  }
  struct Case {
    int L;
    size_t x_at, r_at, w_at, out_at, h_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<uint16_t> h;
    std::vector<uint8_t> y;
    std::vector<float> y32;
  };
  struct SepCase {
    int L;
    size_t x_at, r_at, w_at, y_at, guard_at, h_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<uint16_t> h;
    std::vector<uint8_t> y;
    std::vector<float> y32;
  };
  std::vector<Case> cases;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back({std::stoi(s)});
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  static const float x_scale[] = {3.0f, 0.01f, 100.0f, 1000.0f, 0.0f}, r_scale[] = {1.0f, 0.01f, 30.0f, 0.0f, 0.0f};

  auto fill_inputs = [&](uint8_t *ab, size_t x_at, size_t r_at, size_t w_at, int L) {
    uint16_t *ax = reinterpret_cast<uint16_t *>(ab + x_at);
    uint16_t *aw = reinterpret_cast<uint16_t *>(ab + w_at);
    if constexpr (rms_add_mxint8::FMT_R == rms_add_mxint8::FMT_MX33) {
      std::vector<float> r_row(D);
      for (int t = 0; t < L; ++t) {
        for (int i = 0; i < D; ++i) {
          ax[(size_t)t * D + i] = bf16(x_scale[t % 5] * nd(gen));
          r_row[i] = f32(bf16(r_scale[t % 5] * nd(gen)));
        }
        mxint8_ref::round_mx33(r_row.data(), D, ab + r_at + (size_t)t * R_ROW_BYTES, nullptr);
      }
    } else {
      uint16_t *ar = reinterpret_cast<uint16_t *>(ab + r_at);
      for (int t = 0; t < L; ++t)
        for (int i = 0; i < D; ++i) {
          ax[(size_t)t * D + i] = bf16(x_scale[t % 5] * nd(gen));
          ar[(size_t)t * D + i] = bf16(r_scale[t % 5] * nd(gen));
        }
    }
    for (int i = 0; i < D; ++i) aw[i] = bf16(1 + 0.5f * nd(gen));
  };

  for (Case &c : cases) {
    const size_t n = (size_t)c.L * D;
    c.x_at = 64;
    c.r_at = c.x_at + 2 * n;
    c.w_at = c.r_at + (size_t)c.L * R_ROW_BYTES;
    c.out_at = c.w_at + 2 * D + 4;
    c.h_at = c.out_at + (rms_add_mxint8::WRITE_H ? 2 * n : (size_t)c.L * Y_ROW_BYTES);
    c.end = c.h_at + 2 * n;
    c.arena = xrt::ext::bo{device, c.end};
    uint8_t *ab = c.arena.map<uint8_t *>();
    fill_inputs(ab, c.x_at, c.r_at, c.w_at, c.L);
    c.h.resize(n);
    c.y.resize((size_t)c.L * Y_ROW_BYTES);
    c.y32.resize(n);
    reference(reinterpret_cast<const uint16_t *>(ab + c.x_at), ab + c.r_at,
              reinterpret_cast<const uint16_t *>(ab + c.w_at), c.L, c.h.data(), c.y.data(), c.y32.data());
    c.key = std::format("rms_add_mxint8_{}", c.L);
    auto meta = std::make_unique<rms_add_mxint8::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.r_at}, Bind{0, c.w_at},
                                                           Bind{0, c.out_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }

  // Separate (y, h) 6-arg Bind cases: compact y [L * Y_ROW_BYTES] with NO dead hole, 68 B canary, then h [L * D].
  std::vector<SepCase> sep_cases;
  for (int L : {1, 7, 13, 37, 256, 2048}) {
    SepCase sc{};
    sc.L = L;
    const size_t n = (size_t)L * D;
    sc.x_at = 64;
    sc.r_at = sc.x_at + 2 * n;
    sc.w_at = sc.r_at + (size_t)L * R_ROW_BYTES;
    sc.y_at = sc.w_at + 2 * D + 4;
    sc.guard_at = sc.y_at + (size_t)L * Y_ROW_BYTES;
    sc.h_at = sc.guard_at + 68;
    sc.end = sc.h_at + 2 * n;
    sc.arena = xrt::ext::bo{device, sc.end};
    uint8_t *ab = sc.arena.map<uint8_t *>();
    fill_inputs(ab, sc.x_at, sc.r_at, sc.w_at, L);
    sc.h.resize(n);
    sc.y.resize((size_t)L * Y_ROW_BYTES);
    sc.y32.resize(n);
    reference(reinterpret_cast<const uint16_t *>(ab + sc.x_at), ab + sc.r_at,
              reinterpret_cast<const uint16_t *>(ab + sc.w_at), L, sc.h.data(), sc.y.data(), sc.y32.data());
    sc.key = std::format("rms_add_mxint8_sep_{}", L);
    auto meta = std::make_unique<rms_add_mxint8::metadata>(L, Bind{0, sc.x_at}, Bind{0, sc.r_at}, Bind{0, sc.w_at},
                                                           Bind{0, sc.y_at}, Bind{0, sc.h_at});
    meta->rerun = rerun;
    apps[sc.key] = npu.create_app(std::move(meta));
    npu.runlist("sep").add(apps.at(sc.key), {sc.arena});
    sep_cases.push_back(std::move(sc));
  }

  apps["empty"] = npu.create_app(
      std::make_unique<npu_utils::empty_metadata>(std::string(rms_add_mxint8::PKG_NAME) + "/rms_add_mxint8"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("D %d FMT_R %d WRITE_H %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", D,
              rms_add_mxint8::FMT_R, rms_add_mxint8::WRITE_H, rerun ? "1 cold call + reruns" : "no rerun",
              npu.kernel_count(), npu.elf_bytes(), npu.packet_bytes(), npu.build_ms());
  {
    npu_utils::npu_runlist &many = npu.runlist("many_empty");
    many.run_ms();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    std::printf("empty warm launch (no rerun)   %8.1f us/call (median of %d runs of %d calls)\n", t[t.size() / 2],
                iters, calls);
  }
  auto check_bufs = [](int L, const uint8_t *y, const uint8_t *h_bytes, const std::vector<uint16_t> &h_ref,
                       const std::vector<uint8_t> &y_ref, const std::vector<float> &y32_ref, const char *when,
                       bool verbose) {
    const size_t n = h_ref.size();
    Error e;
    bool h_ok = true;
    if constexpr (rms_add_mxint8::WRITE_H != 0) {
      const uint16_t *h = reinterpret_cast<const uint16_t *>(h_bytes);
      std::vector<float> hr(n), hg(n);
      for (size_t i = 0; i < n; ++i) {
        e.h_bad += h[i] != h_ref[i];
        hr[i] = f32(h_ref[i]), hg[i] = f32(h[i]);
      }
      const std::string name = std::format("L {:5d} {:4s} h", L, when);
      h_ok = (verbose ? mxint8_ref::check(name.c_str(), hr.data(), hg.data(), n, false)
                      : mxint8_ref::score(hr.data(), hg.data(), n).nonfinite == 0) &&
             !e.h_bad; // h must be bit-exact (cosine == 1.0, 0 words off)
    } else {
      for (size_t i = 0; i < 2 * n; ++i) e.h_bad += h_bytes[i] != 0xa5;
      h_ok = !e.h_bad;
    }
    for (size_t i = 0; i < y_ref.size(); ++i) e.y_bad += y[i] != y_ref[i];
    std::vector<int8_t> m(D);
    std::vector<uint8_t> E(D / 32);
    std::vector<float> yg(n);
    for (int t = 0; t < L; ++t) {
      mxint8_ref::unpack33(y + (size_t)t * Y_ROW_BYTES, D, m.data(), E.data());
      mxint8_ref::dequantize(m.data(), E.data(), D, yg.data() + (size_t)t * D);
    }
    const std::string yname = std::format("L {:5d} {:4s} y", L, when);
    const bool y_ok = verbose ? mxint8_ref::check(yname.c_str(), y32_ref.data(), yg.data(), n, true) : [&]() {
      const auto sc = mxint8_ref::score(y32_ref.data(), yg.data(), n);
      return sc.nonfinite == 0 && sc.cos >= mxint8_ref::COS_MX && sc.rel_l2 <= mxint8_ref::L2_MX;
    }();
    e.ok = h_ok && y_ok;
    return e;
  };
  auto check = [&](Case &c, const char *when) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *a = c.arena.map<uint8_t *>();
    return check_bufs(c.L, a + c.out_at, a + c.h_at, c.h, c.y, c.y32, when, true);
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.out_at, 0xa5, c.end - c.out_at);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  FILE *golden = cmp.empty() ? nullptr : std::fopen(cmp.c_str(), "rb");
  FILE *saved = save.empty() ? nullptr : std::fopen(save.c_str(), "wb");
  if (!cmp.empty() && !golden) {
    std::fprintf(stderr, "--cmp: cannot open %s\n", cmp.c_str());
    return 2;
  }
  int fails = 0;
  for (Case &c : cases) {
    poison(c);
    npu.runlist("one_" + c.key).run_ms();
    const Error cold = check(c, "cold");
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms();
    poison(c);
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    const Error warm = check(c, "warm");
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold.ok && warm.ok;
    fails += !ok;
    const double row_bytes = 2.0 * D + R_ROW_BYTES + Y_ROW_BYTES + (rms_add_mxint8::WRITE_H ? 2.0 * D : 0.0);
    const double bytes = (size_t)c.L * row_bytes;
    std::printf("L %5d  %s  h/guard off %zu, y bytes off the kernel model %zu (cold %zu, %zu)\n",
                c.L, ok ? "PASS" : "FAIL", warm.h_bad, warm.y_bad, cold.h_bad, cold.y_bad);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint8_t *got = c.arena.map<uint8_t *>() + c.out_at;
    const size_t out_n = rms_add_mxint8::WRITE_H ? (c.end - c.out_at) : (size_t)c.L * Y_ROW_BYTES;
    if (saved) std::fwrite(got, 1, out_n, saved);
    if (golden) {
      std::vector<uint8_t> want(out_n);
      const size_t r = std::fread(want.data(), 1, out_n, golden);
      size_t diff = 0;
      for (size_t i = 0; i < r; ++i) diff += got[i] != want[i];
      std::printf("        vs %s: %zu of %zu bytes differ%s\n", cmp.c_str(), diff, out_n,
                  r != out_n ? " (file too short)" : "");
      fails += diff || r != out_n;
    }
  }
  if (saved) std::fclose(saved);
  if (golden) std::fclose(golden);
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c, "mix").ok;
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;

  auto poison_sep = [](SepCase &sc) {
    std::memset(sc.arena.map<char *>() + sc.y_at, 0xa5, sc.end - sc.y_at);
    sc.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  for (SepCase &sc : sep_cases) poison_sep(sc);
  npu.runlist("sep").run_ms();
  for (SepCase &sc : sep_cases) poison_sep(sc);
  npu.runlist("sep").run_ms();
  size_t sep_bad = 0;
  for (SepCase &sc : sep_cases) {
    sc.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *ab = sc.arena.map<uint8_t *>();
    const Error e = check_bufs(sc.L, ab + sc.y_at, ab + sc.h_at, sc.h, sc.y, sc.y32, "sep", false);
    size_t canary_bad = 0;
    for (size_t i = sc.guard_at; i < sc.h_at; ++i) canary_bad += ab[i] != 0xa5;
    sep_bad += !e.ok || canary_bad != 0;
  }
  std::printf("separate (y, h) 6-arg Bind runlist (%zu cases, no dead hole): %zu failed  %s\n", sep_cases.size(),
              sep_bad, sep_bad ? "FAIL" : "PASS");
  fails += sep_bad != 0;
  return fails ? 1 : 0;
}
