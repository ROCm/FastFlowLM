//===- trace_moe.cpp - `make trace`: the traced ELF on the NPU ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: one
// row of moe, or of moe_norm) with plain XRT. The buffers are those of
// iron/moe_design.py: moe (x, router, experts, shared, moe_out), moe_norm ([h | r |
// w | x | h' | moe_out], router, experts, shared, a dummy). The trace goes to trace.bin.
//
// The trace sequence has no uC to patch the expert addresses: each core of
// column c reads the experts of its slots (0..7; the shared expert apart). So
// the CPU reference is the MoE with the experts 0..7 and the softmax weights
// of the router's top 8 (in rank order), not the router's own experts.
//
//   trace_moe.exe <program>.elf       (program: moe or moe_norm)
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "moe_params.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  constexpr int TIMEOUT_MS = 20000;
  constexpr size_t CHUNK = q4kc::kChunkBytes;
  const bool norm = std::string(argv[1]).find("moe_norm") != std::string::npos;
  const size_t router_bytes = (size_t)moe::ROUTER_CHUNKS * CHUNK, experts_bytes = (size_t)EXPERTS * EXPERT_BYTES,
               shared_bytes = CHUNK + EXPERT_BYTES;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  // The argument order of the sequence
  std::vector<xrt::bo> bo;
  for (size_t n : {norm ? 6 * ROW_BYTES : ROW_BYTES, router_bytes, experts_bytes, shared_bytes,
                   norm ? (size_t)4 : ROW_BYTES})
    bo.push_back(xrt::ext::bo{device, n});
  uint16_t *a = bo[0].map<uint16_t *>();
  uint8_t *rw = bo[1].map<uint8_t *>(), *ew = bo[2].map<uint8_t *>(), *sw = bo[3].map<uint8_t *>();
  // Q4_K chunks as test_moe.cpp (s, m < 64, S > 0, M < 0; the router smaller). Only the experts 0..7 are read.
  auto fill = [](uint8_t *dst, size_t chunks, float scale, uint64_t seed) {
#pragma omp parallel for num_threads(8)
    for (size_t i = 0; i < chunks; ++i) {
      uint64_t z = seed + i * 0x9E3779B97F4A7C15ull;
      auto next = [&z]() {
        z += 0x9E3779B97F4A7C15ull;
        uint64_t v = z;
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
        return v ^ (v >> 31);
      };
      uint8_t *c = dst + i * CHUNK;
      for (int b = 0; b < q4kc::kSOff; b += 8) {
        const uint64_t v = next() & 0x3F3F3F3F3F3F3F3Full;
        std::memcpy(c + b, &v, 8);
      }
      uint16_t *S = (uint16_t *)(c + q4kc::kSOff), *M = (uint16_t *)(c + q4kc::kMOff);
      for (int n = 0; n < 64; ++n) {
        const uint64_t v = next();
        S[n] = q4kc::float_to_bf16(scale * 0.0004f * (1 + (v & 15)));
        M[n] = q4kc::float_to_bf16(-scale * 0.0015f * (1 + ((v >> 4) & 15)));
      }
      for (int b = q4kc::kQOff; b < (int)CHUNK; b += 8) {
        const uint64_t v = next();
        std::memcpy(c + b, &v, 8);
      }
    }
  };
  fill(rw, router_bytes / CHUNK, 0.1f, 1);
  fill(ew, 8 * EXPERT_BYTES / CHUNK, 1.0f, 2);
  std::memset(sw, 0, CHUNK);
  fill(sw + CHUNK, EXPERT_BYTES / CHUNK, 1.0f, 3);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 0.05f);
  for (int k = 0; k < D; ++k) ((uint16_t *)sw)[k] = q4kc::float_to_bf16(nd(gen));
  gen.seed(11);
  std::normal_distribution<float> xd(0, 1);
  uint16_t *hb = a, *rb = a + D, *wb = a + 2 * D, *xh = a + 3 * D, *yn = a + 5 * D;
  if (norm) {
    std::normal_distribution<float> wd(1, 0.1f);
    for (int k = 0; k < D; ++k) {
      hb[k] = q4kc::float_to_bf16(2 * xd(gen));
      rb[k] = q4kc::float_to_bf16(xd(gen));
      wb[k] = q4kc::float_to_bf16(wd(gen));
    }
    std::memset(xh, 0xff, 3 * ROW_BYTES);
  } else {
    for (int k = 0; k < D; ++k) a[k] = q4kc::float_to_bf16(xd(gen));
    std::memset(bo[4].map<char *>(), 0xff, ROW_BYTES);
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
  bo[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  bo[4].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  const uint16_t *x = norm ? xh : a, *y = norm ? yn : bo[4].map<uint16_t *>();

  // The CPU reference: experts 0..7 with the weights of the router's top 8, the shared expert
  std::vector<float> rf((size_t)D * EXPERTS), gate(D), wf(64 * 256);
  for (int p = 0; p < EXPERTS / 64; ++p)
    for (int ch = 0; ch < D / 256; ++ch) {
      q4kc::dequant(rw + ((size_t)p * (D / 256) + ch) * CHUNK, wf.data());
      for (int n = 0; n < 64; ++n)
        for (int k = 0; k < 256; ++k) rf[(size_t)(ch * 256 + k) * EXPERTS + p * 64 + n] = wf[n * 256 + k];
    }
  for (int k = 0; k < D; ++k) gate[k] = cpux::from_bf16(((uint16_t *)sw)[k]);
  int fails = 0;
  if (norm) {
    std::vector<uint16_t> cy(D), ch(D);
    cpux::rms_add(hb, rb, wb, 1, cy.data(), ch.data());
    int bad = 0;
    for (int i = 0; i < D; ++i)
      bad += xh[D + i] != ch[i] || std::abs((int)(int16_t)xh[i] - (int)(int16_t)cy[i]) > 1;
    fails += bad != 0;
    std::printf("trace moe_norm [x | h']: %d words differ from cpux::rms_add  %s\n", bad, bad ? "FAIL" : "PASS");
  }
  const cpux::routing ro = cpux::route(x, 1, rf.data(), gate.data());
  std::vector<double> exact(D, 0.0);
  for (int k = 0; k <= TOPK; ++k) {
    const float scale = k < TOPK ? 1.0f : ro.shared[0];
    const uint8_t *stream = k < TOPK ? ew + (size_t)k * EXPERT_BYTES : sw + CHUNK; // the fixed slot k
    const double coef = k < TOPK ? ro.weight[k] : 1.0;
    std::vector<float> hh(MOE_I), down(D);
#pragma omp parallel for num_threads(8)
    for (int p = 0; p < MOE_A_PANELS; ++p) {
      std::vector<float> wp(64 * 256);
      double acc[64] = {};
      for (int ch = 0; ch < MOE_A_CHUNKS; ++ch) {
        q4kc::dequant(stream + ((size_t)p * MOE_A_CHUNKS + ch) * CHUNK, wp.data());
        for (int n = 0; n < 64; ++n)
          for (int kk = 0; kk < 256; ++kk) acc[n] += (double)wp[n * 256 + kk] * cpux::from_bf16(x[ch * 256 + kk]);
      }
      for (int n = 0; n < 32; ++n) {
        const float g = cpux::round_to_bf16((float)acc[n]), u = cpux::round_to_bf16((float)acc[32 + n]);
        hh[32 * p + n] = cpux::round_to_bf16(cpux::round_to_bf16(g / (1 + std::exp(-g))) * u);
      }
    }
#pragma omp parallel for num_threads(8)
    for (int p = 0; p < MOE_B_PANELS; ++p) {
      std::vector<float> wp(64 * 256);
      double acc[64] = {};
      for (int ch = 0; ch < MOE_B_CHUNKS; ++ch) {
        q4kc::dequant(stream + EXPERT_DOWN_AT + ((size_t)p * MOE_B_CHUNKS + ch) * CHUNK, wp.data());
        for (int n = 0; n < 64; ++n)
          for (int kk = 0; kk < 256; ++kk) acc[n] += (double)wp[n * 256 + kk] * hh[ch * 256 + kk];
      }
      for (int n = 0; n < 64; ++n)
        down[64 * p + n] = cpux::round_to_bf16(cpux::round_to_bf16((float)acc[n]) * scale);
    }
    for (int i = 0; i < D; ++i) exact[i] += coef * down[i];
  }
  double num = 0, den = 0;
  int bad = 0;
  for (int i = 0; i < D; ++i) {
    const double got = cpux::from_bf16(y[i]);
    bad += !std::isfinite(got);
    num += (got - exact[i]) * (got - exact[i]);
    den += exact[i] * exact[i];
  }
  const double rel = std::sqrt(num / den);
  const bool ok = rel < 1e-2 && !bad;
  fails += !ok;
  std::printf("trace %s: moe_out rel L2 %.2e (experts 0..7)  NaN %d  %s\n", norm ? "moe_norm" : "moe", rel, bad,
              ok ? "PASS" : "FAIL");
  return fails ? 1 : 0;
}
