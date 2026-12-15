//===- test_mvm_norm.cpp - mvm's norm mode against rms_add + mvm --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// mvm::sequence_norm (x = rmsnorm(h + r) w made on the cores, [x | h'] out)
// against the two calls it replaces: rms_add (L = 1), then mvm::sequence on
// its x (runlist "check"). [x | h'] and y must be bit-identical to them; y
// within rel L2 1e-2 of cpux::q4k_mvm. Timed runlists, run once untimed, then
// once timed and checked:
//   norm: 1 cold + N reruns of the norm call
//   mix:  1 cold + N x (plain, norm), no reset between calls
// --glu 1 (program mvm_glu): each panel is [32 gate | 32 up], y is
// h = act(g) u (M / 2), checked against the CPU only. mix then switches
// programs, so its calls are warm, not reruns.
// --act 0|1|2 (none, GELU tanh form, silu; the codes of mm): y = act(y), or with glu h = act(g) u. The plain call (rms_add + mvm)
// uses the same act, so y stays bit-identical to it.
//
//   test_mvm_norm.exe --package DIR [--segs M,M..] [--calls N] [--glu 1] [--act N]   (K = mvm::D; default 8192,4096)
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "mvm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "rms_add_seq.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

/// The CPU activation: 0 none, 1 GELU (tanh form), 2 silu (mvm::ACT_*).
static double act_ref(double g, int act) {
  if (act == mvm::ACT_SIGMOID) return 1.0 / (1.0 + std::exp(-g));
  if (act == mvm::ACT_SILU) return g / (1 + std::exp(-g));
  if (act == mvm::ACT_GELU) return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
  return g;
}

int main(int argc, char **argv) {
  std::string package, seg_list = "8192,4096";
  int calls = 100, act = 0;
  bool glu = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--segs") seg_list = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--glu") glu = std::atoi(argv[i + 1]);
    else if (o == "--act") act = std::atoi(argv[i + 1]);
  }
  constexpr int K = mvm::D;
  static_assert(rms_add::D == mvm::D, "the rms_add app makes the x of the plain mvm call");
  std::vector<int> Ms;
  std::stringstream ss(seg_list);
  for (std::string s; std::getline(ss, s, ',');) Ms.push_back(std::stoi(s));

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);

  // arena (bytes): h, r, w, xh (norm), xh (rms), then per segment y (norm) and y (rms + mvm)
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
  auto norm_meta = std::make_unique<mvm::norm_metadata>(K, Bind{A, h_at}, Bind{A, r_at}, Bind{A, w_at},
                                                        Bind{A, xhn_at}, segs_n, glu, act);
  auto plain_meta = std::make_unique<mvm::metadata>(K, Bind{A, xhr_at}, segs_r, act);
  norm_meta->rerun = plain_meta->rerun = true; // rms_add cannot rerun (its weight BD runs once)
  const npu_utils::npu_app norm = npu.create_app(std::move(norm_meta)), plain = npu.create_app(std::move(plain_meta));
  const npu_utils::npu_app rms =
      npu.create_app(std::make_unique<rms_add::metadata>(1, Bind{A, h_at}, Bind{A, r_at}, Bind{A, w_at}, Bind{A, xhr_at}));
  std::vector<xrt::bo> args = {arena};
  args.insert(args.end(), wbo.begin(), wbo.end());
  for (const npu_utils::npu_app &app : {norm, rms, plain}) npu.runlist("check").add(app, args);
  npu.runlist("norm").add(norm, args);
  npu.runlist("mix").add(norm, args);
  for (int i = 0; i < calls; ++i) {
    npu.runlist("norm").add(norm, args);
    npu.runlist("mix").add(plain, args);
    npu.runlist("mix").add(norm, args);
  }
  npu.build();

  // "check" writes the reference [x | h'] and y (rms); the timed runlists then rewrite only the norm call's outputs.
  // The CPU reference (cpux::q4k_mvm reads all of W on many threads) runs AFTER all runlists: when it ran between two
  // runlists, the next list ran 12 us a call (2048 rows) too slow for tens of ms (2026-11-14, bisect <work>/r2/mvmbisect).
  struct Run {
    const char *name;
    bool timed, xh_same;
    size_t y_diff, calls;
    double us;
    uint32_t hash;
    std::vector<uint16_t> xh, y; // [x | h'] and all y as the run left them
  };
  std::vector<Run> runs;
  for (const char *name : {"check", "norm", "mix"}) {
    npu_utils::npu_runlist &runlist = npu.runlist(name);
    const bool timed = name != std::string("check");
    if (timed) runlist.run_ms();
    std::memset(a + xhn_at / 2, 0xff, 2 * row);
    for (size_t i = 0, at = y_at; i < Ms.size(); at += 4 * (size_t)Ms[i], ++i)
      std::memset(a + at / 2, 0xff, (timed ? 2 : 4) * (size_t)Ms[i]);
    if (!timed) std::memset(a + xhr_at / 2, 0xff, 2 * row);
    arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    Run r{name, timed, false, 0, runlist.size(), runlist.run_ms() * 1000 / runlist.size(), 2166136261u, {}, {}};
    arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    r.xh_same = !std::memcmp(a + xhn_at / 2, a + xhr_at / 2, 2 * row);
    if (!glu)
      for (size_t i = 0, at = y_at; i < Ms.size(); at += 4 * (size_t)Ms[i], ++i)
        for (int m = 0; m < Ms[i]; ++m) r.y_diff += a[at / 2 + m] != a[at / 2 + Ms[i] + m];
    r.xh.assign(a + xhn_at / 2, a + xhn_at / 2 + 2 * K);
    r.y.assign(a + y_at / 2, a + y_at / 2 + ysum);
    for (uint16_t v : r.xh) r.hash = (r.hash ^ v) * 16777619u; // FNV-1a of [x | h'] and of all y: the same in each build that is bit-exact
    for (uint16_t v : r.y) r.hash = (r.hash ^ v) * 16777619u;
    runs.push_back(std::move(r));
  }
  int fails = 0;
  for (const Run &r : runs) {
    double num = 0, den = 0;
    size_t y_at_run = 0;
    for (size_t i = 0; i < Ms.size(); y_at_run += 2 * (size_t)Ms[i], ++i) {
      const uint16_t *yn = r.y.data() + y_at_run;
      std::vector<uint16_t> yc(Ms[i]);
      cpux::q4k_mvm(wbo[i].map<uint8_t *>(), Ms[i], K, r.xh.data(), yc.data());
      for (int m = 0; m < (glu ? Ms[i] / 2 : Ms[i]); ++m) {
        double e = act_ref(q4kc::bf16_to_float(yc[m]), act);
        if (glu) { // h m: gate row 64 (m / 32) + m % 32, up row 32 below it
          const float g = q4kc::bf16_to_float(yc[m / 32 * 64 + m % 32]);
          const float u = q4kc::bf16_to_float(yc[m / 32 * 64 + m % 32 + 32]);
          e = q4kc::bf16_to_float(q4kc::float_to_bf16(q4kc::bf16_to_float(q4kc::float_to_bf16(act_ref(g, act))) * u));
        }
        const double g = q4kc::bf16_to_float(yn[m]);
        num += std::isfinite(g) ? (g - e) * (g - e) : 1e30;
        den += e * e;
      }
    }
    const double rel = std::sqrt(num / den);
    const bool ok = r.xh_same && !r.y_diff && rel < 1e-2;
    fails += !ok;
    std::printf("%-5s act %d [x | h'] %s rms_add; y %zu differ from rms_add + mvm, rel L2 %.2e vs cpu  %s", r.name, act,
                r.xh_same ? "same as" : "DIFFERS from", r.y_diff, rel, ok ? "PASS" : "FAIL");
    if (r.timed) std::printf("  %7.1f us/call (%zu calls)", r.us, r.calls);
    std::printf("  out %08x\n", r.hash);
  }
  return fails ? 1 : 0;
}
