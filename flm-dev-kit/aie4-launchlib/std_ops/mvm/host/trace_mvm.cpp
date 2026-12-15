//===- trace_mvm.cpp - `make trace`: the traced ELF on the NPU ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// x, w, y, one plain call of TRACE_M x TRACE_K) with plain XRT. The inputs and
// the CPU check are those of test_mvm.cpp. The trace goes to trace.bin.
//
//   trace_mvm.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "mvm_params.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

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
#include <random>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch. The launch library restarts the BD chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 5000;
  constexpr int M = mvm::TRACE_M, K = mvm::TRACE_K;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(11);
  const size_t wb = q4kc::chunk_bytes(M, K);
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, w, y
  for (size_t n : {(size_t)K * 2, wb, (size_t)M * 2}) bo.push_back(xrt::ext::bo{device, n});
  uint16_t *x = bo[0].map<uint16_t *>(), *y = bo[2].map<uint16_t *>();
  uint8_t *w = bo[1].map<uint8_t *>();
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
  for (size_t i = 0; i < wb; i += q4kc::kChunkBytes) {
    for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
    uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      S[n] = q4kc::float_to_bf16(0.0004f * (1 + (byte(gen) & 15)));
      Mn[n] = q4kc::float_to_bf16(-0.002f * (1 + (byte(gen) & 15)));
    }
    for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
  }
  std::normal_distribution<float> nd(0, 1);
  for (int k = 0; k < K; ++k) x[k] = q4kc::float_to_bf16(nd(gen));
  std::memset(y, 0xff, (size_t)M * 2);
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

  // the CPU reference (as test_mvm.cpp)
  const int chunks = K / 256;
  double num = 0, den = 0;
  int bad = 0;
  std::vector<float> wf(64 * 256);
  for (int p = 0; p < M / 64; ++p) {
    std::vector<double> acc(64, 0);
    for (int ch = 0; ch < chunks; ++ch) {
      q4kc::dequant(w + ((size_t)p * chunks + ch) * q4kc::kChunkBytes, wf.data());
      for (int n = 0; n < 64; ++n)
        for (int k = 0; k < 256; ++k) acc[n] += (double)wf[n * 256 + k] * q4kc::bf16_to_float(x[ch * 256 + k]);
    }
    for (int n = 0; n < 64; ++n) {
      const double got = q4kc::bf16_to_float(y[p * 64 + n]);
      num += (got - acc[n]) * (got - acc[n]);
      den += acc[n] * acc[n];
      bad += !std::isfinite(got);
    }
  }
  const double rel = std::sqrt(num / den);
  const bool ok = rel < 1e-2 && !bad;
  std::printf("trace %d x %d: y rel L2 %.2e  NaN %d  %s\n", M, K, rel, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
