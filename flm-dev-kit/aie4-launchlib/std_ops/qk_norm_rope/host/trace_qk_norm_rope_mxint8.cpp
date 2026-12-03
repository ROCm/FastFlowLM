//===- trace_qk_norm_rope_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: one call of TRACE_L rows at pos 0,
// kv_rows = TRACE_L) with plain XRT, then checks it against an fp32 CPU reference: q (MX33, dequantized) and K
// (MXINT8 33-B blocks, dequantized) cos >= 0.999 and rel L2 <= 3e-2, V equal to the MXINT8 pack of the bf16 v.
// The trace goes to trace.bin.
//
//   trace_qk_norm_rope_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "mxint8_ref.hpp"
#include "qk_norm_rope_mx_params.hpp"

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
using namespace qk_norm_rope_mx;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: plain XRT does not restart the chains of the cores and mem tiles (the launch library does).
  constexpr int TIMEOUT_MS = 5000, L = TRACE_L, KV_ROWS = TRACE_L;
  constexpr float ROPE_THETA = 1e7f;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);
  const size_t cache = (size_t)KV_HEADS * KV_ROWS * MX_ROW_BYTES;
  std::vector<xrt::bo> bo; // in the argument order of the sequence: pos, qkv, norm, rope, q, k, v
  for (size_t n : {(size_t)PARAM_LEN * 4, (size_t)L * QKV_ROW_WORDS * 4, (size_t)2 * HEAD_DIM * 2, (size_t)L * ROPE_DIM * 2,
                   (size_t)L * QM_ROW_BYTES, cache, cache})
    bo.push_back(xrt::ext::bo{device, n});
  std::memset(bo[0].map<char *>(), 0, PARAM_LEN * 4);
  uint16_t *norm = bo[2].map<uint16_t *>(), *rope = bo[3].map<uint16_t *>();
  uint8_t *q = bo[4].map<uint8_t *>(), *k = bo[5].map<uint8_t *>(), *v = bo[6].map<uint8_t *>();
  std::vector<uint16_t> qkv_bf((size_t)L * ROW);   // qkv is MX33; the CPU check takes the rounded values
  {
    std::vector<float> f(qkv_bf.size()), y(f.size());
    for (float &x : f) x = nd(gen);
    mxint8_ref::round_mx33(f.data(), f.size(), bo[1].map<uint8_t *>(), y.data());
    for (size_t i = 0; i < f.size(); ++i) qkv_bf[i] = to_bf16(y[i]);
  }
  const uint16_t *qkv = qkv_bf.data();
  for (int i = 0; i < 2 * HEAD_DIM; ++i) norm[i] = to_bf16(ud(gen));
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < ROPE_HALF; ++j) {
      const float angle = 1.0f / std::pow(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM) * (float)p;
      rope[(size_t)p * ROPE_DIM + j] = to_bf16((float)std::cos((double)angle));
      rope[(size_t)p * ROPE_DIM + ROPE_HALF + j] = to_bf16((float)std::sin((double)angle));
    }
  std::memset(q, 0xff, (size_t)L * QM_ROW_BYTES);
  std::memset(k, 0xff, cache);
  std::memset(v, 0xff, cache);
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

  // the fp32 reference: rmsnorm, then rope (rotate-half on the first ROPE_DIM values)
  std::vector<float> q_ref((size_t)L * Q_LEN), q_got(q_ref.size()), k_ref((size_t)L * KV_HEADS * HEAD_DIM),
      k_got(k_ref.size()), nrm(HEAD_DIM), f(HEAD_DIM);
  std::vector<int8_t> m(Q_LEN);
  std::vector<uint8_t> E(Q_LEN / 32), row(MX_ROW_BYTES);
  auto unpack33 = [&](const uint8_t *r, float *y) {
    for (int b = 0; b < HEAD_DIM / 32; ++b) {
      E[b] = r[b * 33];
      std::memcpy(&m[b * 32], r + b * 33 + 1, 32);
    }
    mxint8_ref::dequantize(m.data(), E.data(), HEAD_DIM, y);
  };
  long v_bad = 0;
  for (int t = 0; t < L; ++t) {
    const uint16_t *cs = rope + (size_t)t * ROPE_DIM;
    for (int is_k = 0; is_k < 2; ++is_k) {
      const int heads = is_k ? KV_HEADS : Q_HEADS;
      for (int h = 0; h < heads; ++h) {
        const uint16_t *x = qkv + (size_t)t * ROW + (is_k ? K_AT : 0) + h * HEAD_DIM, *wn = norm + is_k * HEAD_DIM;
        float *ref = is_k ? &k_ref[((size_t)t * KV_HEADS + h) * HEAD_DIM] : &q_ref[((size_t)t * Q_HEADS + h) * HEAD_DIM];
        double ssq = 0;
        for (int i = 0; i < HEAD_DIM; ++i) ssq += (double)from_bf16(x[i]) * from_bf16(x[i]);
        const float inv = (float)(1.0 / std::sqrt(ssq / HEAD_DIM + EPS));
        for (int i = 0; i < HEAD_DIM; ++i) nrm[i] = from_bf16(x[i]) * from_bf16(wn[i]) * inv;
        for (int i = 0; i < HEAD_DIM; ++i) {
          ref[i] = nrm[i];
          if (i < ROPE_HALF) ref[i] = nrm[i] * from_bf16(cs[i]) - nrm[i + ROPE_HALF] * from_bf16(cs[ROPE_HALF + i]);
          else if (i < ROPE_DIM)
            ref[i] = nrm[i] * from_bf16(cs[i - ROPE_HALF]) + nrm[i - ROPE_HALF] * from_bf16(cs[i]);
        }
        if (is_k) unpack33(k + ((size_t)h * KV_ROWS + t) * MX_ROW_BYTES, &k_got[((size_t)t * KV_HEADS + h) * HEAD_DIM]);
      }
    }
    mxint8_ref::unpack33(q + (size_t)t * QM_ROW_BYTES, Q_LEN, m.data(), E.data());
    mxint8_ref::dequantize(m.data(), E.data(), Q_LEN, &q_got[(size_t)t * Q_LEN]);
    for (int h = 0; h < KV_HEADS; ++h) { // v: the MXINT8 pack of the bf16 row, byte for byte
      for (int i = 0; i < HEAD_DIM; ++i) f[i] = from_bf16(qkv[(size_t)t * ROW + V_AT + h * HEAD_DIM + i]);
      mxint8_ref::quantize(f.data(), HEAD_DIM, m.data(), E.data());
      mxint8_ref::pack33(m.data(), E.data(), HEAD_DIM, row.data());
      v_bad += std::memcmp(row.data(), v + ((size_t)h * KV_ROWS + t) * MX_ROW_BYTES, MX_ROW_BYTES) != 0;
    }
  }
  std::printf("trace L %d:\n", L);
  const bool qok = mxint8_ref::check("  q", q_ref.data(), q_got.data(), q_ref.size(), true);
  const bool kok = mxint8_ref::check("  k", k_ref.data(), k_got.data(), k_ref.size(), true);
  std::printf("  v rows not equal to the MXINT8 pack: %ld  %s\n", v_bad, v_bad ? "FAIL" : "PASS");
  const bool ok = qok && kok && !v_bad;
  std::printf("trace L %d: %s\n", L, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
