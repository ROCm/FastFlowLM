//===- trace_attn_prefill_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence; one call of TRACE_L tokens at
// TRACE_POS, static lengths) with plain XRT. The inputs are those of test_attn_prefill_mx.cpp: MXINT8 K / V caches,
// MX33 q, an MX33 gate (rows of Q_HEADS x HEAD_DIM). The CPU check is on a few tokens. The trace goes to trace.bin.
// The buffers are hdr, q, gate, k, v, scratch, out; with no HAS_GATE: hdr, q, k, v, scratch, out
// (trace_nogate.toml has buffer_index 6).
//
//   trace_attn_prefill_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "attn_prefill_mxint8_seq.hpp"
#include "mxint8_ref.hpp"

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
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  namespace apr = attn_prefill_mx;
  constexpr int TIMEOUT_MS = 20000;
  constexpr int QH = apr::Q_HEADS, KVH = apr::KV_HEADS, HD = apr::HEAD_DIM, QD = QH * HD, NB = HD / 32;
  constexpr int MXB = apr::MX_ROW_BYTES;
  constexpr size_t QMB = (size_t)QD / 32 * 33;  // bytes of a q (or out) row: MX33 units
  constexpr bool HAS_GATE = apr::HAS_GATE;
  const int kv_rows = apr::TRACE_KV_ROWS, pos = apr::TRACE_POS, L = apr::TRACE_L, blocks = apr::TRACE_BLOCKS;
  const int L8 = (L + apr::TOKENS - 1) / apr::TOKENS * apr::TOKENS, rows = pos + L;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");

  // in the argument order of the sequence: hdr, q, gate (HAS_GATE only), k, v, scratch, out
  constexpr int G = HAS_GATE ? 1 : 0;
  const size_t mx_bytes = (size_t)KVH * kv_rows * MXB;
  std::vector<size_t> sizes{(size_t)apr::HDR_WORDS * 4, L8 * QMB};
  if (HAS_GATE)
    sizes.push_back(L8 * QMB);
  for (size_t n : {mx_bytes, mx_bytes, apr::scratch_elems(blocks) * 2, L8 * QMB}) sizes.push_back(n);
  std::vector<xrt::bo> bo;
  for (size_t n : sizes) bo.push_back(xrt::ext::bo{device, n});
  const int K = 2 + G, V = 3 + G, SCRATCH = 4 + G, OUT = 5 + G;
  int32_t *hdr = bo[0].map<int32_t *>();
  std::memset(hdr, 0, sizes[0]);
  apr::pack_header(hdr, pos, L, blocks, /*all=*/true);  // one class: every round reads all blocks
  std::memset(bo[SCRATCH].map<char *>(), 0xff, sizes[SCRATCH]);
  std::memset(bo[OUT].map<char *>(), 0xff, sizes[OUT]);

  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> qf((size_t)L8 * QD), gf((size_t)L8 * QD), kf((size_t)KVH * kv_rows * HD), vf(kf.size());
  for (int t = 0; t < L8; ++t) {  // MX33 q; qf: the values that it holds
    std::vector<float> x(QD);
    for (float &a : x) a = nd(gen);
    mxint8_ref::round_mx33(x.data(), QD, bo[1].map<uint8_t *>() + t * QMB, qf.data() + (size_t)t * QD);
  }
  if (HAS_GATE) {
    std::vector<float> x(QD);
    for (int t = 0; t < L8; ++t) {
      for (float &a : x) a = nd(gen);
      mxint8_ref::round_mx33(x.data(), QD, bo[2].map<uint8_t *>() + t * QMB, gf.data() + (size_t)t * QD);
    }
  }
  for (int pass = 0; pass < 2; ++pass) {  // MXINT8 caches; the rows past the chunk: E = 255 (must be masked)
    uint8_t *dev = bo[pass ? V : K].map<uint8_t *>();
    float *sh = (pass ? vf : kf).data();
    for (int h = 0; h < KVH; ++h)
      for (int r = 0; r < kv_rows; ++r) {
        uint8_t *o = dev + ((size_t)h * kv_rows + r) * MXB;
        if (r >= rows) {
          for (int i = 0; i < MXB; ++i) o[i] = i % 33 ? (uint8_t)gen() : 255;
          continue;
        }
        float x[HD];
        int8_t m[HD];
        uint8_t E[NB];
        for (float &a : x) a = nd(gen);
        mxint8_ref::quantize(x, HD, m, E);
        mxint8_ref::pack33(m, E, HD, o);
        mxint8_ref::dequantize(m, E, HD, sh + ((size_t)h * kv_rows + r) * HD);
      }
  }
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
  bo[OUT].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference (fp32 softmax on the MX q and the dequantized K / V) for a few tokens
  std::vector<int> toks;
  for (int t : {0, 1, L / 3, L / 2, L - 2, L - 1}) toks.push_back(std::clamp(t, 0, L - 1));
  std::sort(toks.begin(), toks.end());
  toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
  std::vector<float> ref, got;
  std::vector<int8_t> m(QD);
  std::vector<uint8_t> E(QD / 32);
  std::vector<float> outf(QD);
  for (int t : toks) {
    mxint8_ref::unpack33(bo[OUT].map<uint8_t *>() + t * QMB, QD, m.data(), E.data());
    mxint8_ref::dequantize(m.data(), E.data(), QD, outf.data());
    for (int h = 0; h < QH; ++h) {
      const int g = h / (QH / KVH), n = pos + t + 1;
      const float *q = qf.data() + ((size_t)t * QH + h) * HD;
      std::vector<float> p(n), acc(HD, 0.0f);
      float mx = -1e30f;
      for (int row = 0; row < n; ++row) {
        const float *k = kf.data() + ((size_t)g * kv_rows + row) * HD;
        float d = 0;
        for (int e = 0; e < HD; ++e) d += q[e] * k[e];
        mx = std::max(mx, p[row] = d / std::sqrt((float)HD));
      }
      double sum = 0;
      for (int row = 0; row < n; ++row) {
        const float *v = vf.data() + ((size_t)g * kv_rows + row) * HD;
        sum += p[row] = std::exp(p[row] - mx);
        for (int e = 0; e < HD; ++e) acc[e] += p[row] * v[e];
      }
      for (int e = 0; e < HD; ++e) {
        const float sig = HAS_GATE ? 1.0f / (1.0f + std::exp(-gf[(size_t)t * QD + h * HD + e])) : 1.0f;
        ref.push_back((float)(acc[e] / sum) * sig);
        got.push_back(outf[h * HD + e]);
      }
    }
  }
  char name[64];
  std::snprintf(name, sizeof name, "trace L %d pos %d: out", L, pos);
  const bool ok = mxint8_ref::check(name, ref.data(), got.data(), ref.size(), /*mx_out=*/true);
  return ok ? 0 : 1;
}
