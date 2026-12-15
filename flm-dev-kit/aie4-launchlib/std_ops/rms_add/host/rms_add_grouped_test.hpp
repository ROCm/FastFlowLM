//===- rms_add_grouped_test.hpp - HW test for grouped / r=none / scale rms_add -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#pragma once

#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace rms_add_grouped_test {

inline float bf16_f32(uint16_t b) { return mxint8_ref::u2f((uint32_t)b << 16); }

template <bool IS_MX, int D, int GROUPS, int HAS_R, int HAS_SCALE, int WRITE_H, int R_IS_MX,
          int R_ROW_BYTES, int Y_ROW_BYTES, typename MetaT>
int run(int argc, char **argv, float eps, const char *tag) {
  std::string package, Ls = "1,5,13,64,256,2048";
  int calls = 100, iters = 5;
  bool rerun = true;
  float scale_mult = HAS_SCALE ? 2.0f : 1.0f;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]) != 0;
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }

  std::vector<int> ls;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) ls.push_back(std::stoi(s));
  }

  struct Case {
    int L;
    size_t x_at, r_at, s_at, w_at, y_at, guard_at, h_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<uint16_t> h_ref;
    std::vector<float> y_ref;
  };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> sd(0.1f, 0.9f);

  std::vector<Case> cases;
  for (int L : ls) {
    Case c{L, 0, 0, 0, 0, 0, 0, 0, 0, {}, std::format("c_{}", L), {}, {}};
    const size_t x_elems = (size_t)L * GROUPS * D;
    const size_t r_rows = HAS_SCALE ? (size_t)L : (size_t)L * GROUPS;
    const size_t r_bytes = HAS_R ? r_rows * R_ROW_BYTES : 0;
    const size_t s_bytes = HAS_SCALE ? (size_t)L * GROUPS * 4 : 0;
    const size_t w_bytes = (size_t)GROUPS * D * 2;
    const size_t y_bytes = (size_t)L * GROUPS * Y_ROW_BYTES;
    const size_t h_bytes = WRITE_H ? x_elems * 2 : 0;
    auto align64 = [](size_t v) { return (v + 63) & ~63ull; };
    c.x_at = 64;
    c.r_at = align64(c.x_at + x_elems * 2 + 64);
    c.s_at = align64(c.r_at + r_bytes + 64);
    c.w_at = align64(c.s_at + s_bytes + 64);
    c.y_at = align64(c.w_at + w_bytes + 64);
    c.guard_at = c.y_at + y_bytes;
    c.h_at = align64(c.guard_at + 68);
    c.end = align64(c.h_at + h_bytes + 64);
    c.arena = xrt::ext::bo{device, c.end};
    uint8_t *ab = c.arena.template map<uint8_t *>();

    auto *ax = reinterpret_cast<uint16_t *>(ab + c.x_at);
    auto *aw = reinterpret_cast<uint16_t *>(ab + c.w_at);
    for (size_t i = 0; i < x_elems; ++i) ax[i] = mxint8_ref::to_bf16(nd(rng));
    for (size_t i = 0; i < (size_t)GROUPS * D; ++i) aw[i] = mxint8_ref::to_bf16(0.5f + 0.5f * nd(rng));

    std::vector<float> r_f(HAS_R ? r_rows * D : 0);
    if constexpr (HAS_R != 0) {
      if constexpr (R_IS_MX != 0) {
        std::vector<float> tmp(D);
        for (size_t row = 0; row < r_rows; ++row) {
          for (int d = 0; d < D; ++d) tmp[d] = nd(rng);
          mxint8_ref::round_mx33(tmp.data(), D, ab + c.r_at + row * R_ROW_BYTES, r_f.data() + row * D);
        }
      } else {
        auto *ar = reinterpret_cast<uint16_t *>(ab + c.r_at);
        for (size_t i = 0; i < r_rows * D; ++i) {
          ar[i] = mxint8_ref::to_bf16(nd(rng));
          r_f[i] = bf16_f32(ar[i]);
        }
      }
    }

    std::vector<float> s_f(HAS_SCALE ? (size_t)L * GROUPS : 0);
    if constexpr (HAS_SCALE != 0) {
      auto *as = reinterpret_cast<int32_t *>(ab + c.s_at);
      for (size_t i = 0; i < (size_t)L * GROUPS; ++i) {
        uint16_t b = mxint8_ref::to_bf16(sd(rng));
        as[i] = (int32_t)((uint32_t)b << 16);
        s_f[i] = bf16_f32(b);
      }
    }

    c.h_ref.resize(x_elems);
    c.y_ref.resize(x_elems);
    for (int t = 0; t < L; ++t) {
      for (int g = 0; g < GROUPS; ++g) {
        const size_t base = ((size_t)t * GROUPS + g) * D;
        const size_t rbase = (HAS_SCALE ? (size_t)t : ((size_t)t * GROUPS + g)) * D;
        const float alpha = HAS_SCALE ? (scale_mult * s_f[(size_t)t * GROUPS + g]) : 1.0f;
        double ssq = 0.0;
        for (int d = 0; d < D; ++d) {
          float xv = bf16_f32(ax[base + d]);
          float hv = xv;
          if constexpr (HAS_R != 0) {
            hv = bf16_f32(mxint8_ref::to_bf16(xv + alpha * r_f[rbase + d]));
          }
          c.h_ref[base + d] = mxint8_ref::to_bf16(hv);
          ssq += (double)hv * (double)hv;
        }
        const float inv = 1.0f / std::sqrt((float)(ssq / D) + eps);
        for (int d = 0; d < D; ++d) {
          const float hv = bf16_f32(c.h_ref[base + d]);
          const float wv = bf16_f32(aw[(size_t)g * D + d]);
          c.y_ref[base + d] = (hv * wv) * inv;
        }
      }
    }

    std::unique_ptr<MetaT> meta;
    if constexpr (HAS_SCALE != 0)
      meta = std::make_unique<MetaT>(L, Bind{0, c.x_at}, Bind{0, c.r_at}, Bind{0, c.s_at}, Bind{0, c.w_at},
                                     Bind{0, c.y_at}, WRITE_H ? Bind{0, c.h_at} : Bind{}, scale_mult);
    else if constexpr (HAS_R != 0)
      meta = std::make_unique<MetaT>(L, Bind{0, c.x_at}, Bind{0, c.r_at}, Bind{0, c.w_at},
                                     Bind{0, c.y_at}, WRITE_H ? Bind{0, c.h_at} : Bind{});
    else
      meta = std::make_unique<MetaT>(L, Bind{0, c.x_at}, Bind{0, c.w_at}, Bind{0, c.y_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("cold_" + c.key).add(apps.at(c.key), {c.arena});
    const int nc = (L >= 2048) ? std::min(calls, 30) : calls;
    for (int k = 0; k < nc; ++k) npu.runlist("warm_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    cases.push_back(std::move(c));
  }

  npu.build();
  std::printf("%s D=%d GROUPS=%d HAS_R=%d HAS_SCALE=%d WRITE_H=%d R_MX=%d; ELF %zu kernels, %zu B; build %.0f ms\n",
              tag, D, GROUPS, HAS_R, HAS_SCALE, WRITE_H, R_IS_MX, npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  auto decode_y = [](const uint8_t *raw, int L) {
    const size_t n = (size_t)L * GROUPS * D;
    std::vector<float> out(n);
    if constexpr (IS_MX) {
      std::vector<int8_t> m(D);
      std::vector<uint8_t> E(D / 32);
      for (size_t row = 0; row < (size_t)L * GROUPS; ++row) {
        mxint8_ref::unpack33(raw + row * Y_ROW_BYTES, D, m.data(), E.data());
        mxint8_ref::dequantize(m.data(), E.data(), D, out.data() + row * D);
      }
    } else {
      auto *yp = reinterpret_cast<const uint16_t *>(raw);
      for (size_t i = 0; i < n; ++i) out[i] = bf16_f32(yp[i]);
    }
    return out;
  };

  auto check_one = [&](const Case &c, const uint8_t *ab) {
    const size_t n = (size_t)c.L * GROUPS * D;
    auto ygot = decode_y(ab + c.y_at, c.L);
    auto sy = mxint8_ref::score(c.y_ref.data(), ygot.data(), n);
    size_t guard_bad = 0, h_bad = 0;
    for (size_t i = 0; i < 64; ++i) guard_bad += (ab[c.guard_at + i] != 0xA5);
    if constexpr (WRITE_H != 0) {
      auto *hp = reinterpret_cast<const uint16_t *>(ab + c.h_at);
      for (size_t i = 0; i < n; ++i) h_bad += (hp[i] != c.h_ref[i]);
    }
    const double cmin = IS_MX ? mxint8_ref::COS_MX : mxint8_ref::COS_F;
    const double lmax = IS_MX ? mxint8_ref::L2_MX : mxint8_ref::L2_F;
    const bool ok = sy.nonfinite == 0 && sy.cos >= cmin && sy.rel_l2 <= lmax && guard_bad == 0 && h_bad == 0;
    return std::tuple{ok, sy, h_bad, guard_bad};
  };

  int fails = 0;
  for (auto &c : cases) {
    uint8_t *ab = c.arena.template map<uint8_t *>();
    const size_t y_bytes = (size_t)c.L * GROUPS * Y_ROW_BYTES;
    const size_t h_bytes = WRITE_H ? (size_t)c.L * GROUPS * D * 2 : 0;
    std::memset(ab + c.y_at, 0x5A, y_bytes);
    std::memset(ab + c.guard_at, 0xA5, 64);
    if (h_bytes) std::memset(ab + c.h_at, 0x5A, h_bytes);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    npu.runlist("cold_" + c.key).run_ms();
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto [ok_cold, sc_cold, hb_cold, gb_cold] = check_one(c, ab);

    std::memset(ab + c.y_at, 0x3C, y_bytes);
    std::memset(ab + c.guard_at, 0xA5, 64);
    if (h_bytes) std::memset(ab + c.h_at, 0x3C, h_bytes);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto &rl = npu.runlist("warm_" + c.key);
    std::vector<double> ts;
    for (int it = 0; it < iters; ++it) ts.push_back(rl.run_ms() * 1000.0 / rl.size());
    std::sort(ts.begin(), ts.end());
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto [ok, sc, hb, gb] = check_one(c, ab);

    const bool pass = ok && ok_cold;
    fails += !pass;
    const double us = ts[ts.size() / 2];
    const double r_bytes_tok = HAS_R ? (double)(HAS_SCALE ? 1 : GROUPS) * R_ROW_BYTES : 0.0;
    const double s_bytes_tok = HAS_SCALE ? (double)GROUPS * 4.0 : 0.0;
    const double bytes = (double)c.L * ((double)GROUPS * D * 2.0 + r_bytes_tok + s_bytes_tok +
                                        (double)GROUPS * Y_ROW_BYTES + (WRITE_H ? (double)GROUPS * D * 2.0 : 0.0));
    std::printf("L %5d  %s  y cos %.7f relL2 %.3e (cold %.3e)  h_off %zu guard %zu  %7.1f us/call  %6.1f GB/s\n",
                c.L, pass ? "PASS" : "FAIL", sc.cos, sc.rel_l2, sc_cold.rel_l2, hb, gb, us, bytes / us / 1e3);
  }

  for (auto &c : cases) {
    uint8_t *ab = c.arena.template map<uint8_t *>();
    std::memset(ab + c.y_at, 0x5A, (size_t)c.L * GROUPS * Y_ROW_BYTES);
    std::memset(ab + c.guard_at, 0xA5, 64);
    if constexpr (WRITE_H != 0) std::memset(ab + c.h_at, 0x5A, (size_t)c.L * GROUPS * D * 2);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  npu.runlist("mixed").run_ms();
  int mix_bad = 0;
  for (auto &c : cases) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    auto [ok, sc, hb, gb] = check_one(c, c.arena.template map<const uint8_t *>());
    if (!ok) mix_bad++;
  }
  std::printf("mixed runlist: %d/%zu failed  %s\n", mix_bad, cases.size(), mix_bad ? "FAIL" : "PASS");
  return (fails || mix_bad) ? 1 : 0;
}

} // namespace rms_add_grouped_test
