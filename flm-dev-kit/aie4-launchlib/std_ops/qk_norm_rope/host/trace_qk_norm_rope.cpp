//===- trace_qk_norm_rope.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// pos, qkv, norm, rope, q, k, v; one plain call of TRACE_L rows at pos 0) with
// plain XRT, and checks q, k and v against the CPU (as test_qk_norm_rope.cpp).
// The trace goes to trace.bin.
//
//   trace_qk_norm_rope.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "qk_norm_rope_params.hpp"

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

using cpux::from_bf16;
using cpux::to_bf16;
using namespace qk_norm_rope;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: the q_norm BD of the mem tile and core S2MM chains runs only once
  // (loop_from = 1). The launch library restarts the chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 5000, L = TRACE_L, KV_ROWS = TRACE_L;
  constexpr float ROPE_THETA = 1e7f;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);
  const size_t cache = (size_t)KV_HEADS * KV_ROWS * HEAD_DIM;
  std::vector<xrt::bo> bo; // in the argument order of the sequence: pos, qkv, norm, rope, q, k, v
  for (size_t n : {(size_t)PARAM_LEN * 4, (size_t)L * ROW * 2, (size_t)2 * HEAD_DIM * 2, (size_t)L * ROPE_DIM * 2,
                   (size_t)L * Q_LEN * 2, cache * 2, cache * 2})
    bo.push_back(xrt::ext::bo{device, n});
  std::memset(bo[0].map<char *>(), 0, PARAM_LEN * 4);
  uint16_t *qkv = bo[1].map<uint16_t *>(), *norm = bo[2].map<uint16_t *>(), *rope = bo[3].map<uint16_t *>();
  uint16_t *q = bo[4].map<uint16_t *>(), *k = bo[5].map<uint16_t *>(), *v = bo[6].map<uint16_t *>();
  for (size_t i = 0; i < (size_t)L * ROW; ++i) qkv[i] = to_bf16(nd(gen));
  for (int i = 0; i < 2 * HEAD_DIM; ++i) norm[i] = to_bf16(ud(gen));
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < ROPE_HALF; ++j) {
      const float angle = 1.0f / std::pow(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM) * (float)p;
      rope[(size_t)p * ROPE_DIM + j] = to_bf16((float)std::cos((double)angle));
      rope[(size_t)p * ROPE_DIM + ROPE_HALF + j] = to_bf16((float)std::sin((double)angle));
    }
  std::memset(q, 0xff, (size_t)L * Q_LEN * 2);
  std::memset(k, 0xff, cache * 2);
  std::memset(v, 0xff, cache * 2);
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
  for (xrt::bo &b : bo) b.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference (as test_qk_norm_rope.cpp): rel L2 of q and k, v exact
  double qn = 0, qd = 0, kn = 0, kd = 0;
  long v_bad = 0, nan = 0;
  std::vector<float> nrm(HEAD_DIM);
  for (int t = 0; t < L; ++t) {
    const uint16_t *cs = rope + (size_t)t * ROPE_DIM;
    for (int is_k = 0; is_k < 2; ++is_k) {
      const int heads = is_k ? KV_HEADS : Q_HEADS;
      for (int h = 0; h < heads; ++h) {
        const uint16_t *x = qkv + (size_t)t * ROW + (is_k ? K_AT : 0) + h * HEAD_DIM, *wn = norm + is_k * HEAD_DIM;
        const uint16_t *got = is_k ? k + ((size_t)h * KV_ROWS + t) * HEAD_DIM : q + ((size_t)t * Q_HEADS + h) * HEAD_DIM;
        double ssq = 0;
        for (int i = 0; i < HEAD_DIM; ++i) ssq += (double)from_bf16(x[i]) * from_bf16(x[i]);
        const float inv = (float)(1.0 / std::sqrt(ssq / HEAD_DIM + EPS));
        for (int i = 0; i < HEAD_DIM; ++i) nrm[i] = from_bf16(x[i]) * from_bf16(wn[i]) * inv;
        for (int i = 0; i < HEAD_DIM; ++i) {
          float ref = nrm[i];
          if (i < ROPE_HALF) ref = nrm[i] * from_bf16(cs[i]) - nrm[i + ROPE_HALF] * from_bf16(cs[ROPE_HALF + i]);
          else if (i < ROPE_DIM)
            ref = nrm[i] * from_bf16(cs[i - ROPE_HALF]) + nrm[i - ROPE_HALF] * from_bf16(cs[i]);
          const double a = from_bf16(got[i]), b = from_bf16(to_bf16(ref));
          nan += !std::isfinite(a);
          (is_k ? kn : qn) += (a - b) * (a - b), (is_k ? kd : qd) += b * b;
        }
      }
    }
    for (int h = 0; h < KV_HEADS; ++h)
      for (int d = 0; d < HEAD_DIM; ++d)
        v_bad += v[((size_t)h * KV_ROWS + t) * HEAD_DIM + d] != qkv[(size_t)t * ROW + V_AT + h * HEAD_DIM + d];
  }
  const double qrel = std::sqrt(qn / qd), krel = std::sqrt(kn / kd);
  const bool ok = qrel < 2.8e-3 && krel < 2.8e-3 && !v_bad && !nan;
  std::printf("trace L %d: q rel L2 %.2e  k rel L2 %.2e  v bad %ld  NaN %ld  %s\n", L, qrel, krel, v_bad, nan,
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
