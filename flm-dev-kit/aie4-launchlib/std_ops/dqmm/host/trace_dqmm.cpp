//===- trace_dqmm.cpp - `make trace`: the traced ELF on the NPU --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// x, w, y, one plain call of TRACE_L x TRACE_N) with plain XRT. The program is
// the name of the ELF. The inputs and the CPU check are those of test_dqmm.cpp
// (first 8 and last 8 rows). The trace goes to trace.bin.
//
//   trace_dqmm.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "dqmm_ab_params.hpp"
#include "dqmm_params.hpp"
#include "q4nx/q4k_chunk.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

struct Prog {
  const char *name;
  int k, glu, bf16w, trace_l, trace_n, n_tile, n_out;
};
#define PROG(ns) {#ns, ns::K_TOTAL, ns::GLU, ns::BF16W, ns::TRACE_L, ns::TRACE_N, ns::N_TILE, ns::N_OUT}
// (The run-time images have no trace of a call with its own K, M tiles and GLU: the design's runtime sequence of the trace build does not write the
// RTP words and the mem tile words, host/dqmm_seq.hpp. dqmm_s, the stream image, has no trace build at all (stage D, 2026-11-13): its dataflow is
// the one of the six static programs in deprecated/dqmm/ (removed in 01b1d046a, git history), which have one.)
const Prog kProgs[] = {PROG(dqmm), PROG(dqmm_ab)};
#undef PROG

float silu(float g) { return g / (1.0f + std::exp(-g)); }

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  const std::string stem = std::filesystem::path(argv[1]).stem().string();
  const Prog *pg = nullptr;
  for (const Prog &p : kProgs)
    if (stem == p.name) pg = &p;
  if (!pg) {
    std::fprintf(stderr, "no program %s\n", stem.c_str());
    return 2;
  }
  // One launch: the x BD of the mem tile and core S2MM chains runs only once
  // (loop_from = 1). The launch library restarts the chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 20000;
  const int L = pg->trace_l, N = pg->trace_n, K = pg->k;
  const int panels = pg->bf16w ? 1 : N / pg->n_tile;
  const int y_row = N / pg->n_tile * pg->n_out; // y columns
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  const size_t wb = pg->bf16w ? (size_t)K * pg->n_tile * 2 : q4kc::chunk_bytes(N, K);
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, w, y
  for (size_t n : {(size_t)L * K * 2, wb, (size_t)L * y_row * 2}) bo.push_back(xrt::ext::bo{device, n});
  uint16_t *x = bo[0].map<uint16_t *>(), *y = bo[2].map<uint16_t *>();
  uint8_t *w = bo[1].map<uint8_t *>();
  std::mt19937 gen(11);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
  if (pg->bf16w) {
    uint16_t *wp = (uint16_t *)w;
    for (size_t i = 0; i < wb / 2; ++i) wp[i] = cpux::to_bf16(0.05f * nd(gen));
  } else {
    for (size_t i = 0; i < wb; i += q4kc::kChunkBytes) {
      for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
      uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
      for (int n = 0; n < 64; ++n) {
        S[n] = q4kc::float_to_bf16(0.25f * 0.0004f * (1 + (byte(gen) & 15)));
        Mn[n] = q4kc::float_to_bf16(-0.25f * 0.002f * (1 + (byte(gen) & 15)));
      }
      for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
    }
  }
  for (size_t i = 0; i < (size_t)L * K; ++i) x[i] = cpux::to_bf16(nd(gen));
  std::memset(y, 0xff, (size_t)L * y_row * 2);
  for (xrt::bo &b : bo) b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  aie_trace::Buffer trace{device};
  xrt::run run(kernel);
  for (size_t i = 0; i < bo.size(); ++i) run.set_arg((int)i, bo[i]);
  if (trace) run.set_arg(trace.index(), trace.bo()); // buffer_index of trace.toml
  const auto t0 = std::chrono::steady_clock::now();
  run.start();
  const auto state = run.wait(std::chrono::milliseconds(TIMEOUT_MS));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  std::printf("launch: %.1f us (host, start to wait)\n", us);
  if (trace) trace.save("trace.bin", /*append=*/false); // also on a hang: it shows where it stopped
  if (state != ERT_CMD_STATE_COMPLETED) {
    std::fprintf(stderr, "launch: ert state %d\n", int(state));
    return 1;
  }
  bo[2].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference (as test_dqmm.cpp) on the first 8 and the last 8 rows
  const int NN = pg->bf16w ? pg->n_tile : N;
  std::vector<int> rows;
  for (int t = 0; t < L; ++t)
    if (t < 8 || t >= L - 8) rows.push_back(t);
  const int R = (int)rows.size();
  std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * NN);
  for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], x + (size_t)rows[i] * K, K * 2);
  if (pg->bf16w) { // W [64 n][K] from the MMAC order [K chunk][8 g][64 n][32 k]
    const uint16_t *wp = (const uint16_t *)w;
    std::vector<float> wkn((size_t)K * NN), yf((size_t)R * NN);
    for (int k = 0; k < K; ++k)
      for (int n = 0; n < NN; ++n)
        wkn[(size_t)k * NN + n] = cpux::from_bf16(wp[(((size_t)(k / 256) * 8 + (k % 256) / 32) * 64 + n) * 32 + k % 32]);
    cpux::matmul_kn(xs.data(), wkn.data(), R, K, NN, yf.data());
    for (size_t i = 0; i < yf.size(); ++i) ref[i] = cpux::to_bf16(yf[i]);
  } else {
    cpux::q4_matmul(w, NN, K, xs.data(), R, ref.data());
  }
  const int cols = pg->bf16w ? pg->n_tile : y_row;
  double num = 0, den = 0, dot = 0, nn = 0;
  int bad = 0;
  for (int i = 0; i < R; ++i)
    for (int n = 0; n < cols; ++n) {
      double want;
      if (pg->glu) {
        const int p = n / 32, j = n % 32;
        const float g = cpux::from_bf16(ref[(size_t)i * NN + 64 * p + j]);
        const float u = cpux::from_bf16(ref[(size_t)i * NN + 64 * p + 32 + j]);
        want = cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * u);
      } else {
        want = cpux::from_bf16(ref[(size_t)i * NN + n]);
      }
      const double got = cpux::from_bf16(y[(size_t)rows[i] * y_row + n]);
      num += (got - want) * (got - want);
      den += want * want;
      dot += got * want;
      nn += got * got;
      bad += !std::isfinite(got);
    }
  (void)panels;
  const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
  const bool ok = rel < 1e-2 && cosine > 0.99999 && !bad;
  std::printf("trace %s L %d N %d K %d: y rel L2 %.2e cosine %.7f NaN %d  %s\n", pg->name, L, N, K, rel, cosine, bad,
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
