//===- test_mvm_norm.cpp - mvm's norm mode against rms_add + mvm --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// mvm::sequence_norm (x = rmsnorm(h + r) w made on the cores, [x | h'] out)
// against the two calls it replaces: rms_add (L = 1), then mvm::sequence
// on its x. [x | h'] and every y must be bit-identical; [x | h'] within 1 bf16
// ulp of cpux::rms_add, y within rel L2 1e-2 of cpux::q4k_mvm. Then runlists
// of 16 of each, timed.
//
//   test_mvm_norm.exe --package DIR [--segs M,M..] [--iters N]   (K = 2048; default 8192,4096: lin_qkv_z)
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "mvm_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "rms_add_seq.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  std::string package, seg_list = "8192,4096";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--segs") seg_list = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  constexpr int K = 2048;
  std::vector<int> Ms;
  std::stringstream ss(seg_list);
  for (std::string s; std::getline(ss, s, ',');) Ms.push_back(std::stoi(s));

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);

  // arena (bytes): h, r, w, xh (norm), xh (rms), then the y of each segment, twice
  constexpr size_t row = 2 * K;
  const size_t h_at = 0, r_at = row, w_at = 2 * row, xhn_at = 3 * row, xhr_at = 5 * row, y_at = 7 * row;
  size_t ysum = 0;
  for (int M : Ms) ysum += 2 * (size_t)M;
  xrt::bo arena = xrt::ext::bo{device, y_at + 2 * ysum};
  uint16_t *a = arena.map<uint16_t *>();
  for (int i = 0; i < K; ++i) {
    a[h_at / 2 + i] = q4kc::float_to_bf16(3 * nd(gen));
    a[r_at / 2 + i] = q4kc::float_to_bf16(nd(gen));
    a[w_at / 2 + i] = q4kc::float_to_bf16(1 + 0.5f * nd(gen));
  }
  std::vector<xrt::bo> wbo;
  for (int M : Ms) {
    const size_t wb = q4kc::chunk_bytes(M, K);
    wbo.push_back(xrt::ext::bo{device, wb});
    uint8_t *w = wbo.back().map<uint8_t *>();
    for (size_t i = 0; i < wb; i += q4kc::kChunkBytes) {
      for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
      uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
      for (int n = 0; n < 64; ++n) {
        S[n] = q4kc::float_to_bf16(0.0004f * (1 + (byte(gen) & 15)));
        Mn[n] = q4kc::float_to_bf16(-0.002f * (1 + (byte(gen) & 15)));
      }
      for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
    }
    wbo.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  // argument 0: the arena; 1 + i: segment i's W
  const unsigned A = 0;
  std::vector<mvm::Segment> segs_n, segs_r;
  for (size_t i = 0, at = y_at; i < Ms.size(); at += 4 * (size_t)Ms[i], ++i) {
    segs_n.push_back({{A + 1 + (unsigned)i, 0}, {A, at}, Ms[i]});
    segs_r.push_back({{A + 1 + (unsigned)i, 0}, {A, at + 2 * (size_t)Ms[i]}, Ms[i]});
  }
  apps["norm_mvm"] = npu.create_app(
      std::make_unique<mvm::norm_metadata>(K, Bind{A, h_at}, Bind{A, r_at}, Bind{A, w_at}, Bind{A, xhn_at}, segs_n));
  apps["rms_add"] = npu.create_app(std::make_unique<rms_add::metadata>(1, Bind{A, h_at}, Bind{A, r_at}, Bind{A, w_at},
                                                                       Bind{A, xhr_at}));
  apps["mvm"] = npu.create_app(std::make_unique<mvm::metadata>(K, Bind{A, xhr_at}, segs_r));
  std::vector<xrt::bo> args = {arena};
  args.insert(args.end(), wbo.begin(), wbo.end());
  npu.runlist("check").add(apps.at("norm_mvm"), args);
  npu.runlist("check").add(apps.at("rms_add"), args);
  npu.runlist("check").add(apps.at("mvm"), args);
  for (int i = 0; i < 16; ++i) {
    npu.runlist("fused").add(apps.at("norm_mvm"), args);
    npu.runlist("pair").add(apps.at("rms_add"), args);
    npu.runlist("pair").add(apps.at("mvm"), args);
  }
  // plain and norm calls in turn, a norm call last (warm after a plain one)
  for (int i = 0; i < 8; ++i) {
    npu.runlist("mix").add(apps.at("mvm"), args);
    npu.runlist("mix").add(apps.at("norm_mvm"), args);
  }
  npu.build();
  std::printf("ELF: %zu kernels; build %.0f ms\n", npu.kernel_count(), npu.build_ms());

  int fails = 0;
  // checked after the check runlist, then after 16 fused calls (warm after
  // itself), then after plain and fused calls in turn
  for (const char *rl : {"check", "fused", "mix"}) {
    // poison what the runlist writes: everything, or the fused call's outputs only
    std::memset(a + xhn_at / 2, 0xff, 2 * row);
    if (rl == std::string("check")) std::memset(a + xhr_at / 2, 0xff, y_at - xhr_at + 2 * ysum);
    else
      for (size_t i = 0, at = y_at; i < Ms.size(); at += 4 * (size_t)Ms[i], ++i) std::memset(a + at / 2, 0xff, 2 * Ms[i]);
    arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(rl).run_ms();
    arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<uint16_t> want(2 * K);
    cpux::rms_add(a + h_at / 2, a + r_at / 2, a + w_at / 2, 1, want.data(), want.data() + K);
    size_t xh_diff = 0, xh_far = 0;
    for (int i = 0; i < 2 * K; ++i) {
      const uint16_t n = a[xhn_at / 2 + i], r = a[xhr_at / 2 + i];
      auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; };
      xh_diff += n != r;
      xh_far += std::abs(ord(n) - ord(want[i])) > 1;
    }
    size_t y_diff = 0;
    double num = 0, den = 0;
    for (size_t i = 0, at = y_at; i < Ms.size(); at += 4 * (size_t)Ms[i], ++i) {
      const uint16_t *yn = a + at / 2, *yr = a + at / 2 + Ms[i];
      std::vector<uint16_t> yc(Ms[i]);
      cpux::q4k_mvm(wbo[i].map<uint8_t *>(), Ms[i], K, a + xhr_at / 2, yc.data());
      for (int m = 0; m < Ms[i]; ++m) {
        y_diff += yn[m] != yr[m];
        const double g = q4kc::bf16_to_float(yn[m]), e = q4kc::bf16_to_float(yc[m]);
        num += std::isfinite(g) ? (g - e) * (g - e) : 1e30;
        den += e * e;
      }
    }
    const double rel = std::sqrt(num / den);
    const bool ok = !xh_diff && !xh_far && !y_diff && rel < 1e-2;
    fails += !ok;
    std::printf("%-6s [x | h'] %zu differ from rms_add, %zu > 1 ulp from cpu; y %zu differ from rms_add + mvm, rel L2 %.2e vs "
                "cpu  %s\n",
                rl, xh_diff, xh_far, y_diff, rel, ok ? "PASS" : "FAIL");
  }
  for (const char *rl : {"fused", "pair"}) {
    double best = 1e9;
    for (int i = 0; i < iters; ++i) best = std::min(best, npu.runlist(rl).run_ms());
    std::printf("%-6s %8.1f us per norm + mvm (best of %d runlists of 16)\n", rl, best * 1000 / 16, iters);
  }
  return fails ? 1 : 0;
}
