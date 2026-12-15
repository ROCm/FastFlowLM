// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Host of a plain-XRT build of vision_attn_row (bench_row/build_bench.sh; the design's own sequence for R rows, S tokens).
//   bench_host.exe x.elf R S [reps] [seed] [sigma] [stress]
// One cold run (checked against fp64), then `reps` more runs (out poisoned before each; timed; the last one checked).
// ONLY THE COLD RUN IS A VALID TEST (2026-11-11, NOTES.md 17:10): in a warm run of the plain full ELF with more than 4
// units a core the mem tile S2MM of q is one token ahead and units get a mix of two q items. The package program
// with the launch library and `rerun` does not have this. EVERY=1 checks each warm run, QSAME=n gives unit u the q rows
// of unit u % n; DUMPQ=1 needed a kernel built with -DDEBUG_Q (removed).
#include "vision_attn_seq.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace vr = vision_attn_row;
static float bf(uint16_t v) { return std::bit_cast<float>((uint32_t)v << 16); }

int main(int argc, char **argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s x.elf R S [reps] [seed] [sigma] [stress]\n", argv[0]);
    return 2;
  }
  const int R = std::atoi(argv[2]), S = std::atoi(argv[3]), reps = argc > 4 ? std::atoi(argv[4]) : 0;
  const int seed = argc > 5 ? std::atoi(argv[5]) : 11;
  const float sigma = argc > 6 ? std::atof(argv[6]) : 1.5f;
  const bool stress = argc > 7 && std::atoi(argv[7]);
  const bool every = std::getenv("EVERY") != nullptr; // check each warm run
  constexpr int H = vr::HEADS, HD = vr::HEAD_DIM, HID = H * HD, O_ROW = vr::TRACE_O_ROW;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(seed);
  std::normal_distribution<float> nd(0, 1);

  std::vector<xrt::bo> bo;
  for (size_t n : {vr::q_bytes(R), vr::kv_bytes(S), (size_t)R * O_ROW * 2})
    bo.push_back(xrt::ext::bo{device, n});
  uint8_t *q = bo[0].map<uint8_t *>(), *kv = bo[1].map<uint8_t *>();
  uint16_t *out = bo[2].map<uint16_t *>();
  std::vector<uint16_t> qkv((size_t)S * 3 * HID);
  for (uint16_t &v : qkv) v = vr::bf16_bits(sigma * nd(gen));
  if (stress) // q x 3, k grows with the key index: the max of a row is in a late block
    for (int t = 0; t < S; ++t)
      for (int c = 0; c < HID; ++c) {
        uint16_t &qq = qkv[(size_t)t * 3 * HID + c], &kk = qkv[(size_t)t * 3 * HID + HID + c];
        qq = vr::bf16_bits(3.0f * bf(qq));
        kk = vr::bf16_bits((1.0f + 5.0f * t / S) * bf(kk));
      }
  if (const char *e = std::getenv("QSAME")) { // unit u gets the q rows of unit u % QSAME: a mix of these units does not show
    const int period = vr::QROWS * std::atoi(e);
    for (int t = period; t < S; ++t)
      std::memcpy(&qkv[(size_t)t * 3 * HID], &qkv[(size_t)(t % period) * 3 * HID], HID * 2);
  }
  std::memset(kv, 0, vr::kv_bytes(S));
  for (int h = 0; h < H; ++h)
    for (int b = 0; b < R / vr::QROWS; ++b)
      vr::pack_block(S, R, h, b, qkv.data(), 3 * HID, 0, HID, 2 * HID, nullptr, nullptr, q, kv);
  bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo[1].sync(XCL_BO_SYNC_BO_TO_DEVICE);

  // the fp64 reference: all rows (S <= 512) or 256 rows spread over S
  std::vector<int> rows;
  const int n = std::min(S, S <= 512 ? S : 256);
  for (int i = 0; i < n; ++i) rows.push_back((int)((long long)i * (S - 1) / std::max(n - 1, 1)));
  std::vector<double> want((size_t)rows.size() * HID);
#pragma omp parallel for collapse(2)
  for (int h = 0; h < H; ++h)
    for (int i = 0; i < (int)rows.size(); ++i) {
      const int t = rows[i];
      std::vector<double> p(S);
      double m = -1e300, l = 0;
      for (int j = 0; j < S; ++j) {
        double s = 0;
        for (int d = 0; d < HD; ++d)
          s += (double)bf(qkv[(size_t)t * 3 * HID + h * HD + d]) * bf(qkv[(size_t)j * 3 * HID + HID + h * HD + d]);
        m = std::max(m, p[j] = s / std::sqrt((double)HD));
      }
      for (int j = 0; j < S; ++j) l += (p[j] = std::exp(p[j] - m));
      for (int d = 0; d < HD; ++d) {
        double y = 0;
        for (int j = 0; j < S; ++j) y += p[j] * bf(qkv[(size_t)j * 3 * HID + 2 * HID + h * HD + d]);
        want[(size_t)i * HID + h * HD + d] = y / l;
      }
    }

  auto check = [&](const char *tag, double us) {
    double num = 0, den = 0, dot = 0, aa = 0, fnum = 0;
    long bad = 0, badrows = 0;
    std::vector<int> bad_units;
    for (int t = 0; t < R; ++t)
      for (int c = 0; c < HID; ++c) bad += !std::isfinite(bf(out[(size_t)t * O_ROW + c]));
    for (size_t i = 0; i < rows.size(); ++i) {
      double rn = 0, rd = 0;
      for (int c = 0; c < HID; ++c) {
        const double y = want[i * HID + c], got = bf(out[(size_t)rows[i] * O_ROW + c]);
        const double fl = bf(vr::bf16_bits((float)y)) - y;
        if (!std::isfinite(got)) continue;
        rn += (got - y) * (got - y), rd += y * y, dot += got * y, aa += got * got, fnum += fl * fl;
      }
      num += rn, den += rd;
      if (std::sqrt(rn / std::max(rd, 1e-30)) > 0.02) {
        if (badrows < 3) std::printf("  bad row %d: rel %.3e\n", rows[i], std::sqrt(rn / std::max(rd, 1e-30)));
        ++badrows;
        if (bad_units.empty() || bad_units.back() != rows[i] / vr::QROWS) bad_units.push_back(rows[i] / vr::QROWS);
      }
    }
    if (badrows) {
      std::printf("  bad units (64 rows each):");
      for (int u : bad_units) std::printf(" %d", u);
      std::printf("\n");
    }
    const double rel = std::sqrt(num / den), cos = dot / std::sqrt(aa * den), floor = std::sqrt(fnum / den);
    const bool ok = cos >= 0.99999 && !bad && !badrows;
    std::printf("%s R %d S %d: %.1f us  cos %.7f rel L2 %.2e (floor %.2e, excess %.2e)  not finite %ld  bad rows %ld  %s\n",
                tag, R, S, us, cos, rel, floor, std::sqrt(std::max(rel * rel - floor * floor, 0.0)), bad, badrows,
                ok ? "PASS" : "FAIL");
    return ok;
  };

  // DIAG: which unit's reference does the out of unit u (its first row, head 0) match?
  auto diag = [&]() {
    const int U = R / vr::QROWS;
    std::vector<double> w((size_t)U * HD);
    for (int u = 0; u < U && u * vr::QROWS < S; ++u) {
      const int t = u * vr::QROWS;
      std::vector<double> p(S);
      double m = -1e300, l = 0;
      for (int j = 0; j < S; ++j) {
        double s = 0;
        for (int d = 0; d < HD; ++d) s += (double)bf(qkv[(size_t)t * 3 * HID + d]) * bf(qkv[(size_t)j * 3 * HID + HID + d]);
        m = std::max(m, p[j] = s / std::sqrt((double)HD));
      }
      for (int j = 0; j < S; ++j) l += (p[j] = std::exp(p[j] - m));
      for (int d = 0; d < HD; ++d) {
        double y = 0;
        for (int j = 0; j < S; ++j) y += p[j] * bf(qkv[(size_t)j * 3 * HID + 2 * HID + d]);
        w[(size_t)u * HD + d] = y / l;
      }
    }
    std::printf("  diag (unit: best reference unit, rel):");
    for (int u = 0; u < U && u * vr::QROWS < S; ++u) {
      int best = -1;
      double br = 1e30;
      for (int v = 0; v < U && v * vr::QROWS < S; ++v) {
        double num = 0, den = 0;
        for (int d = 0; d < HD; ++d) {
          const double g = bf(out[(size_t)u * vr::QROWS * O_ROW + d]), y = w[(size_t)v * HD + d];
          num += (g - y) * (g - y), den += y * y;
        }
        if (std::sqrt(num / den) < br) br = std::sqrt(num / den), best = v;
      }
      std::printf(" %d:%d(%.3f)", u, best, br);
    }
    std::printf("\n");
  };

  // DUMPQ (kernel built with -DDEBUG_Q): out row t = the q row that the unit used. Which unit's q is each d slice?
  auto dumpq = [&]() {
    const int U = R / vr::QROWS;
    std::printf("  dumpq (unit: row r -> units whose q matches d 0..31 / 32..63 / 64..71):\n");
    for (int u = 0; u < U; ++u) {
      std::printf("   %2d:", u);
      for (int r : {0, 21, 42, 63}) {
        std::printf(" r%d", r);
        for (auto [d0, d1] : {std::pair{0, 32}, std::pair{32, 64}, std::pair{64, 72}}) {
          int found = -1;
          for (int v = 0; v < U; ++v)
            if (!std::memcmp(&out[(size_t)(u * vr::QROWS + r) * O_ROW + d0], &qkv[(size_t)(v * vr::QROWS + r) * 3 * HID + d0], (d1 - d0) * 2))
              found = v;
          std::printf("%c%d", d0 ? '/' : ' ', found);
        }
      }
      std::printf("\n");
    }
  };
  const bool dq = std::getenv("DUMPQ") != nullptr;

  bool ok = true, diag_done = false;
  std::vector<double> times;
  for (int i = 0; i <= reps; ++i) {
    std::memset(out, 0xff, (size_t)R * O_ROW * 2);
    bo[2].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    xrt::run run(kernel);
    for (size_t a = 0; a < bo.size(); ++a) run.set_arg((int)a, bo[a]);
    const auto t0 = std::chrono::steady_clock::now();
    run.start();
    const auto state = run.wait(std::chrono::milliseconds(20000));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (state != ERT_CMD_STATE_COMPLETED) {
      std::fprintf(stderr, "run %d: ert state %d\n", i, int(state));
      return 1;
    }
    bo[2].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    if (i == 0) ok &= check("cold", us);
    else times.push_back(us);
    if (dq) {
      std::printf("run %d: %.1f us\n", i, us);
      dumpq();
      continue;
    }
    if (i && i < reps && every) {
      const bool good = check(std::format("run {}", i).c_str(), us);
      ok &= good;
      if (!good && !diag_done) diag(), diag_done = true;
    }
    if (i && i == reps) {
      std::sort(times.begin(), times.end());
      ok &= check("last", times[times.size() / 2]);
      std::printf("warm runs: median %.1f us, min %.1f, max %.1f (%d runs, plain XRT)\n", times[times.size() / 2],
                  times.front(), times.back(), reps);
    }
  }
  return ok ? 0 : 1;
}
