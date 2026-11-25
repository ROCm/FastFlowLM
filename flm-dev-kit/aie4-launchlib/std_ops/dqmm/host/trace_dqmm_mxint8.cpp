//===- trace_dqmm_mxint8.cpp - `make trace`: the traced ELF of dqmm_mx on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: x, w, y; one jobs call of TRACE_JOBS 64-row
// jobs, K TRACE_K, N TRACE_N, GLU TRACE_GLU; job j's W at j N K / 256 chunks of w) with plain XRT. x and y are MX36.
// Check: the first 4 and the last 4 rows of each job against the fp32 MX reference (as test_dqmm_mxint8.cpp). The trace
// goes to trace.bin.
//
//   trace_dqmm_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "dqmm_mx_params.hpp"
#include "mxint8_ref.hpp"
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
#include <random>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  using namespace dqmm_mx;
  constexpr int TIMEOUT_MS = 20000, J = TRACE_JOBS, K = TRACE_K, N = TRACE_N, KB = K / 32, RJ = 64;
  constexpr bool GLU = TRACE_GLU;
  constexpr int y_cols = GLU ? N / 2 : N;
  // yb: bytes of a y row; GLU: the trace build writes the 2nd [h36] half of a row after the row (pitch 2 yb)
  const size_t xb = (size_t)K / 32 * 36, yb = (size_t)y_cols / 32 * 36 * (GLU ? 2 : 1), wj = q4kc::chunk_bytes(N, K);
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // the argument order of the sequence: x, w, y
  for (size_t n : {J * RJ * xb, J * wj, J * RJ * yb}) bo.push_back(xrt::ext::bo{device, n});
  uint8_t *x = bo[0].map<uint8_t *>(), *w = bo[1].map<uint8_t *>(), *y = bo[2].map<uint8_t *>();
  std::mt19937 gen(11);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
  for (size_t i = 0; i < J * wj; i += q4kc::kChunkBytes) {
    for (int b = 0; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)(b < q4kc::kSOff ? sm(gen) : byte(gen));
    uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      S[n] = q4kc::float_to_bf16(0.25f * 0.0004f * (1 + (byte(gen) & 15)));
      Mn[n] = q4kc::float_to_bf16(-0.25f * 0.002f * (1 + (byte(gen) & 15)));
    }
  }
  std::vector<float> xf((size_t)J * RJ * K);
  for (float &v : xf) v = nd(gen);
  std::vector<int8_t> Am(xf.size());
  std::vector<uint8_t> Ae(xf.size() / 32);
  mxint8_ref::quantize(xf.data(), xf.size(), Am.data(), Ae.data());
  mxint8_ref::pack36(Am.data(), Ae.data(), xf.size(), x);
  std::memset(y, 0xff, J * RJ * yb);
  for (xrt::bo &b : bo) b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  aie_trace::Buffer trace{device};
  xrt::run run(kernel);
  for (size_t i = 0; i < bo.size(); ++i) run.set_arg((int)i, bo[i]);
  if (trace) run.set_arg(trace.index(), trace.bo()); // buffer_index of trace.toml
  const auto t0 = std::chrono::steady_clock::now();
  run.start();
  const auto state = run.wait(std::chrono::milliseconds(TIMEOUT_MS));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  std::printf("launch: %.1f us (host, start to wait); %d jobs of 64 rows, K %d N %d GLU %d\n", us, J, K, N, (int)GLU);
  if (trace) trace.save("trace.bin", /*append=*/false); // also on a hang: it shows where it stopped
  if (state != ERT_CMD_STATE_COMPLETED) {
    std::fprintf(stderr, "launch: ert state %d\n", int(state));
    return 1;
  }
  bo[2].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  // the reference: the core's convert of each job's W (as test_dqmm_mxint8.cpp convert_w), mx_matmul in fp32
  std::vector<float> want, got;
  std::vector<int8_t> m(y_cols);
  std::vector<uint8_t> e(y_cols / 32);
  for (int j = 0; j < J; ++j) {
    const uint8_t *wjp = w + j * wj;
    std::vector<int8_t> Bm((size_t)N * K);
    std::vector<uint8_t> Be((size_t)N * KB);
#pragma omp parallel for
    for (int p = 0; p < N / 64; ++p)
      for (int kc = 0; kc < K / q4kc::kK; ++kc) {
        const uint8_t *ch = wjp + ((size_t)p * (K / q4kc::kK) + kc) * q4kc::kChunkBytes;
        const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
        for (int n = 0; n < 64; ++n)
          for (int g = 0; g < q4kc::kGroups; ++g) {
            const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, g)]);
            const float c = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + g)]);
            const float c2 = (float)((double)c - 128.0 * (double)a);
            float v[32];
            for (int i = 0; i < 32; ++i) {
              int sh;
              const int q = (ch[q4kc::q_at(n, 32 * g + i, &sh)] >> sh) & 15;
              v[i] = (float)((double)(128 + q) * (double)a + (double)c2);
            }
            const size_t row = (size_t)p * 64 + n, k0 = (size_t)kc * 256 + 32 * g;
            mxint8_ref::quantize(v, 32, &Bm[row * K + k0], &Be[row * KB + k0 / 32]);
          }
      }
    for (int t : {0, 1, 2, 3, RJ - 4, RJ - 3, RJ - 2, RJ - 1}) {
      const size_t r = (size_t)j * RJ + t;
      std::vector<float> s(N);
      mxint8_ref::mx_matmul(&Am[r * K], &Ae[r * KB], Bm.data(), Be.data(), 1, N, K, s.data());
      for (int n = 0; n < y_cols; ++n) {
        if (GLU) {
          const float g = s[64 * (n / 32) + n % 32], u = s[64 * (n / 32) + 32 + n % 32];
          want.push_back(g / (1.0f + std::exp(-g)) * u);
        } else {
          want.push_back(s[n]);
        }
      }
      mxint8_ref::unpack36(y + r * yb, y_cols, m.data(), e.data());
      got.resize(want.size());
      mxint8_ref::dequantize(m.data(), e.data(), y_cols, &got[want.size() - y_cols]);
    }
  }
  return mxint8_ref::check("trace call y vs fp32 ref:", want.data(), got.data(), got.size(), true) ? 0 : 1;
}
