// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Host of the one-core bench of attn_prefill_row. usage: host x.elf nd nb [mode] [seed] [sq]
// nd = key blocks of the design, nb = key blocks to run (multiple of 2), mode 0 full, 1 QK + exp only, 3 scores of block 0.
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

static float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

enum { ROWS = 64, D = 256, STEPS = 8, TILES = 4, PASS = 2 };

int main(int argc, char **argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: %s x.elf nd nb [mode] [seed] [sq]\n", argv[0]); return 2; }
  const int ND = std::atoi(argv[2]), nb = std::atoi(argv[3]), mode = argc > 4 ? std::atoi(argv[4]) : 0;
  const int seed = argc > 5 ? std::atoi(argv[5]) : 5;
  const float sq = argc > 6 ? std::atof(argv[6]) : 2.5f;
  const int keys = nb * 64;
  const int t0 = argc > 7 ? std::atoi(argv[7]) : keys + 100;  // token i (row >> 3) sees the keys 0 .. t0 + i
  if (nb > ND || nb % PASS) { std::fprintf(stderr, "nb must be a multiple of %d and <= nd\n", PASS); return 2; }
  std::mt19937 gen(seed);
  std::normal_distribution<float> nd(0, 1);
  std::vector<uint16_t> q(ROWS * D), K((size_t)keys * D), V((size_t)keys * D);
  for (auto &v : q) v = f2bf(sq * nd(gen));
  for (auto &v : K) v = f2bf(nd(gen));
  for (auto &v : V) v = f2bf(nd(gen));
  const double c = std::log2(std::exp(1.0)) / std::sqrt((double)D);

  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  const size_t in_bytes = 64 + 32768, w_bytes = (size_t)ND * 65536, out_bytes = 4 * 16384 + 512 + PASS * 8192;
  xrt::bo in = xrt::ext::bo{device, in_bytes}, w = xrt::ext::bo{device, w_bytes}, out = xrt::ext::bo{device, out_bytes};
  int32_t *cfg = in.map<int32_t *>();
  std::memset(cfg, 0, 64);
  const float cf = (float)c;
  cfg[0] = nb; cfg[1] = PASS; std::memcpy(&cfg[2], &cf, 4); cfg[3] = STEPS; cfg[4] = (int)std::lround((895.0 + 1.0 / 2048) / c); cfg[5] = mode; cfg[6] = t0;
  uint16_t *qs = (uint16_t *)(cfg + 16);  // [step][row][32]
  for (int j = 0; j < STEPS; ++j)
    for (int r = 0; r < ROWS; ++r) std::memcpy(qs + ((size_t)j * ROWS + r) * 32, &q[r * D + 32 * j], 64);
  // port 1, per pass: K images [block][step][key][32], then V^T images [tile][block][half][d][32 keys]
  uint16_t *ws = w.map<uint16_t *>();
  std::memset(ws, 0, w_bytes);
  size_t at = 0;
  if (mode == 6) {  // header leaf
    for (int i = 0; i < 4096; ++i) ws[i] = (uint16_t)(i * 7 + 3);
    at = 4096;
  }
  if (mode == 4 || mode == 5)  // transposer: the natural V images of block 0, [step][key][32 d]
    for (int j = 0; j < STEPS; ++j)
      for (int n = 0; n < 64; ++n, at += 32) std::memcpy(ws + at, &V[(size_t)n * D + 32 * j], 64);
  for (int b0 = 0; b0 < nb && mode < 4; b0 += PASS) {
    for (int b = b0; b < b0 + PASS; ++b)
      for (int j = 0; j < STEPS; ++j)
        for (int n = 0; n < 64; ++n, at += 32) std::memcpy(ws + at, &K[(size_t)(64 * b + n) * D + 32 * j], 64);
    for (int t = 0; t < TILES; ++t)
      for (int b = b0; b < b0 + PASS; ++b)
        for (int h = 0; h < 2; ++h)
          for (int n = 0; n < 64; ++n)
            for (int k = 0; k < 32; ++k) ws[at++] = V[(size_t)(64 * b + 32 * h + k) * D + 64 * t + n];
  }
  std::memset(out.map<char *>(), 0xff, out_bytes);
  in.sync(XCL_BO_SYNC_BO_TO_DEVICE); w.sync(XCL_BO_SYNC_BO_TO_DEVICE); out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  xrt::run run(kernel);
  run.set_arg(0, in); run.set_arg(1, w); run.set_arg(2, out);
  const auto tstart = std::chrono::steady_clock::now();
  run.start();
  const auto st = run.wait(std::chrono::milliseconds(20000));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tstart).count();
  if (st != ERT_CMD_STATE_COMPLETED) { std::fprintf(stderr, "ert state %d\n", int(st)); return 1; }
  out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  const float *y = out.map<float *>();
  const float *l = y + TILES * ROWS * 64 + 32;
  const uint16_t *P = (const uint16_t *)(y + TILES * ROWS * 64 + 128);

  // reference scores (double)
  std::vector<double> S((size_t)ROWS * keys);
  for (int r = 0; r < ROWS; ++r)
    for (int k = 0; k < keys; ++k) {
      double s = 0;
      for (int d = 0; d < D; ++d) s += (double)bf2f(q[r * D + d]) * bf2f(K[(size_t)k * D + d]);
      S[(size_t)r * keys + k] = s;
    }
  bool ok = true;
  if (mode == 6) {
    int bad = 0;
    for (int i = 0; i < 64; ++i) bad += P[i] != (uint16_t)(i * 7 + 3);
    std::printf("mode 6: %.1f us  header words: %d of 64 differ  %s\n", us, bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
  }
  if (mode == 4 || mode == 5) {  // P region = V^T tiles [64 d][64 keys] of d tiles 0, 1 (mode 4) or 2, 3 (mode 5)
    int bad = 0;
    for (int t = 0; t < 2; ++t)
      for (int d = 0; d < 64; ++d)
        for (int k = 0; k < 64; ++k) bad += P[(t * 64 + d) * 64 + k] != V[(size_t)k * D + 64 * (t + (mode == 5 ? 2 : 0)) + d];
    std::printf("mode %d: %.1f us  V^T tiles %s: %d of 8192 values differ  %s\n", mode, us, mode == 4 ? "0, 1" : "2, 3", bad, bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
  }
  if (mode == 3) {  // P region = fp32 scores of block 0
    const float *Sd = (const float *)P;
    double num = 0, den = 0; int badrows = 0;
    for (int r = 0; r < ROWS; ++r) {
      double e = 0, d2 = 0;
      for (int k = 0; k < 64; ++k) { const double x = Sd[r * 64 + k] - S[(size_t)r * keys + k]; e += x * x; d2 += S[(size_t)r * keys + k] * S[(size_t)r * keys + k]; }
      num += e; den += d2; badrows += std::sqrt(e / d2) > 1e-4;
    }
    ok = badrows == 0;
    std::printf("mode 3 nb %d: %.1f us  scores of block 0 rel L2 %.2e, bad rows %d  %s\n", nb, us, std::sqrt(num / den), badrows, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  // P of the last pass: log2(P) - c S must be one constant a row
  double pe = 0; int pn = 0, pbadrows = 0, pmask = 0, pmask_bad = 0; double off_min = 1e9, off_max = -1e9;
  std::vector<double> lsum(ROWS, 0.0);
  for (int r = 0; r < ROWS; ++r) {
    double mean = 0; int cnt = 0;
    std::vector<double> dv;
    for (int b = 0; b < PASS; ++b)
      for (int h = 0; h < 2; ++h)
        for (int k = 0; k < 32; ++k) {
          const double p = bf2f(P[((b * 2 + h) * ROWS + r) * 32 + k]);
          lsum[r] += p;
          if ((nb - PASS + b) * 64 + 32 * h + k > t0 + (r >> 3)) { ++pmask; pmask_bad += P[((b * 2 + h) * ROWS + r) * 32 + k] != 0; continue; }
          const double s = c * S[(size_t)r * keys + (nb - PASS + b) * 64 + 32 * h + k];
          if (p > 0 && std::isfinite(p)) { dv.push_back(std::log2(p) - s); mean += dv.back(); ++cnt; }
        }
    mean /= std::max(cnt, 1);
    double e = 0;
    for (double d : dv) e += (d - mean) * (d - mean);
    pe += e; pn += cnt;
    pbadrows += (cnt < 100 && pmask == 0) || std::sqrt(e / std::max(cnt, 1)) > 0.01;
    off_min = std::min(off_min, mean); off_max = std::max(off_max, mean);
  }
  std::printf("P of the last pass: rms of log2(P) - c S - row offset = %.2e (%d values), bad rows %d, row offsets %.1f .. %.1f\n",
              std::sqrt(pe / std::max(pn, 1)), pn, pbadrows, off_min, off_max);
  ok &= pbadrows == 0 && pmask_bad == 0;
  if (pmask) std::printf("masked P (keys after the token): %d values, %d not zero\n", pmask, pmask_bad);
  if (nb == PASS) {  // l = the sum of the bf16 P
    double le = 0, ld = 0;
    for (int r = 0; r < ROWS; ++r) { le += (l[r] - lsum[r]) * (l[r] - lsum[r]); ld += lsum[r] * lsum[r]; }
    std::printf("l against the sum of the P that came back: rel L2 %.2e\n", std::sqrt(le / ld));
    ok &= std::sqrt(le / ld) < 1e-5;
  }
  if (mode == 0) {  // out = y / l against softmax(S / 16) V in double
    double num = 0, den = 0, dp = 0, nn = 0; int nonfinite = 0, badrows = 0;
    std::vector<double> p(keys);
    for (int r = 0; r < ROWS; ++r) {
      double m = -1e300, ls = 0;
      const int nv = std::min(keys, t0 + (r >> 3) + 1);
      for (int k = 0; k < nv; ++k) m = std::max(m, S[(size_t)r * keys + k]);
      for (int k = 0; k < keys; ++k) { p[k] = k < nv ? std::exp((S[(size_t)r * keys + k] - m) / std::sqrt((double)D)) : 0.0; ls += p[k]; }
      double re = 0, rd = 0;
      for (int d = 0; d < D; ++d) {
        double ref = 0;
        for (int k = 0; k < keys; ++k) ref += p[k] * bf2f(V[(size_t)k * D + d]);
        ref /= ls;
        const double got = (double)y[((d / 64) * ROWS + r) * 64 + d % 64] / l[r];
        if (!std::isfinite(got)) { ++nonfinite; continue; }
        re += (got - ref) * (got - ref); rd += ref * ref; dp += got * ref; nn += got * got;
      }
      num += re; den += rd; badrows += std::sqrt(re / rd) > 0.02;
    }
    const double rel = std::sqrt(num / den), cosv = dp / std::sqrt(nn * den);
    ok &= nonfinite == 0 && rel < 5e-3 && cosv > 0.99999;
    std::printf("mode 0 nb %d (%d keys): %.1f us  out = y / l: rel L2 %.3e cos %.8f nonfinite %d bad rows %d  %s\n", nb, keys, us, rel,
                cosv, nonfinite, badrows, ok ? "PASS" : "FAIL");
  } else {
    std::printf("mode %d nb %d: %.1f us\n", mode, nb, us);
  }
  return ok ? 0 : 1;
}
