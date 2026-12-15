//===- trace_attn_fused.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: pos, qkv, norm, k, v, out; one call
// at TRACE_POS) with plain XRT. The inputs and the CPU check are those of test_attn_fused.cpp (the flags HAS_QK_NORM
// and HAS_GATE come from the config of the build). The trace goes to trace.bin.
//
//   trace_attn_fused.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "attn_fused_s_params.hpp"
#include "cpu_ref.hpp"
#include "qwen_model.hpp"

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

using cpux::from_bf16;
using cpux::to_bf16;
using attn_fused_s::GROUP;
using attn_fused_s::HAS_GATE;
using attn_fused_s::HAS_QK_NORM;
using attn_fused_s::KV_HEADS;
using attn_fused_s::Q_HEADS;

constexpr int Q_LEN = Q_HEADS * HEAD_DIM;
constexpr int K_AT = (HAS_GATE ? 2 : 1) * Q_LEN, V_AT = K_AT + KV_HEADS * HEAD_DIM;
constexpr int QKV_LEN = V_AT + KV_HEADS * HEAD_DIM;
constexpr int SPEC_GROUP = qwen3_5_spec::q_per_kv;
constexpr int ROPE_LEN = attn_fused_s::ROPE_DIM; // bf16 of a rope row

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  constexpr int TIMEOUT_MS = 5000;
  constexpr int kv_rows = attn_fused_s::TRACE_KV_ROWS, pos = attn_fused_s::TRACE_POS;
  const size_t cache_elems = (size_t)KV_HEADS * kv_rows * HEAD_DIM;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  // in the argument order of the sequence: pos, qkv, norm, k, v, out
  std::vector<xrt::bo> bo;
  for (size_t n : {(size_t)4096, (size_t)QKV_LEN * 2, (size_t)1024, cache_elems * 2, cache_elems * 2,
                   (size_t)Q_LEN * 2})
    bo.push_back(xrt::ext::bo{device, n});
  int32_t *param = bo[0].map<int32_t *>();
  uint16_t *x = bo[1].map<uint16_t *>(), *norm = bo[2].map<uint16_t *>();
  uint16_t *kc = bo[3].map<uint16_t *>(), *vc = bo[4].map<uint16_t *>(), *out = bo[5].map<uint16_t *>();
  std::vector<uint16_t> q_norm(256), k_norm(256);
  for (int i = 0; i < 256; ++i) {
    norm[i] = q_norm[i] = to_bf16(ud(gen));
    norm[256 + i] = k_norm[i] = to_bf16(ud(gen));
  }
  for (int i = 0; i < QKV_LEN; ++i) x[i] = to_bf16(nd(gen));
  // the pos buffer: pos, then the rope row of the token (rope offset 0)
  std::memset(param, 0, 4096);
  param[attn_fused_s::PARAM_IDX_POS] = pos;
  std::vector<uint16_t> rope_row(ROPE_LEN);
  for (int j = 0; j < ROPE_LEN / 2; ++j) {
    const float angle = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f) * (float)pos;
    rope_row[j] = to_bf16((float)std::cos((double)angle));
    rope_row[ROPE_LEN / 2 + j] = to_bf16((float)std::sin((double)angle));
  }
  std::memcpy(param + attn_fused_s::PARAM_IDX_ROPE, rope_row.data(), ROPE_LEN * 2);
  const uint16_t nan = 0x7fc0;
  for (size_t i = 0; i < cache_elems; ++i) {
    kc[i] = to_bf16(nd(gen));
    vc[i] = to_bf16(nd(gen));
  }
  for (int h = 0; h < KV_HEADS; ++h) // row pos: the NPU writes it; past it: must be masked
    for (int row = pos; row < kv_rows; ++row)
      for (int d = 0; d < 256; ++d) kc[kv_at(kv_rows, h, row) + d] = vc[kv_at(kv_rows, h, row) + d] = nan;
  std::memset(out, 0xff, (size_t)Q_LEN * 2);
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
  bo[3].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  bo[4].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  bo[5].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference (as test_attn_fused.cpp, rope offset 0)
  auto rope_head = [&](const uint16_t *src, uint16_t *dst) { // rope only (no norm)
    for (int i = 0; i < ROPE_LEN / 2; ++i) {
      const float cs = from_bf16(rope_row[i]), sn = from_bf16(rope_row[ROPE_LEN / 2 + i]);
      const float a = from_bf16(src[i]), b = from_bf16(src[ROPE_LEN / 2 + i]);
      dst[i] = to_bf16(a * cs - b * sn);
      dst[ROPE_LEN / 2 + i] = to_bf16(b * cs + a * sn);
    }
    std::copy(src + ROPE_LEN, src + HEAD_DIM, dst + ROPE_LEN);
  };
  std::vector<uint16_t> q_ref(Q_LEN), k_ref((size_t)KV_HEADS * DK), ref(Q_LEN);
  const int rows = pos + 1;
  double kn = 0, kd = 0;
  long v_bad = 0;
  for (int p = 0; p < KV_HEADS / ATT_KV_HEADS; ++p) {
    std::vector<uint16_t> row(ATT_QKV, 0), kp(DK), qs(DQ), gs(DQ), os(DQ);
    if constexpr (HAS_QK_NORM) {
      std::copy(x, x + Q_LEN, row.begin());
      std::copy(x + K_AT + p * DK, x + K_AT + (p + 1) * DK, row.begin() + qwen3_5_spec::attn_k_at);
      cpux::qk_norm_rope(row.data(), q_norm.data(), k_norm.data(), &pos, 1, q_ref.data(), kp.data());
    } else {
      for (int h = 0; h < Q_HEADS; ++h) rope_head(x + h * HEAD_DIM, &q_ref[h * HEAD_DIM]);
      for (int s = 0; s < ATT_KV_HEADS; ++s) rope_head(x + K_AT + p * DK + s * HEAD_DIM, &kp[s * HEAD_DIM]);
    }
    std::copy(kp.begin(), kp.end(), k_ref.begin() + p * DK);
    for (int j = 0; j < Q_HEADS; ++j) {
      const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
      std::copy(&q_ref[h * HEAD_DIM], &q_ref[(h + 1) * HEAD_DIM], &qs[j * HEAD_DIM]);
      if constexpr (HAS_GATE)
        std::copy(x + Q_LEN + h * HEAD_DIM, x + Q_LEN + (h + 1) * HEAD_DIM, &gs[j * HEAD_DIM]);
      else
        std::fill(&gs[j * HEAD_DIM], &gs[(j + 1) * HEAD_DIM], to_bf16(40.0f)); // sigmoid(40) = 1
    }
    std::vector<uint16_t> kr((size_t)rows * DK), vr((size_t)rows * DV);
    for (int r = 0; r < rows; ++r)
      for (int s = 0; s < ATT_KV_HEADS; ++s)
        for (int d = 0; d < 256; ++d) {
          const int h = p * ATT_KV_HEADS + s;
          const size_t at = kv_at(kv_rows, h, r) + d;
          kr[(size_t)r * DK + s * 256 + d] = r < pos ? kc[at] : k_ref[h * 256 + d];
          vr[(size_t)r * DV + s * 256 + d] = r < pos ? vc[at] : x[V_AT + h * 256 + d];
          if (r == pos) {
            const double a = from_bf16(kc[at]), b = from_bf16(k_ref[h * 256 + d]);
            kn += (a - b) * (a - b), kd += b * b;
            v_bad += vc[at] != x[V_AT + h * 256 + d];
          }
        }
    cpux::attention(qs.data(), gs.data(), DQ, kr.data(), vr.data(), 1, pos, os.data());
    for (int j = 0; j < Q_HEADS; ++j)
      if (j % SPEC_GROUP < GROUP) {
        const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
        std::copy(&os[j * HEAD_DIM], &os[(j + 1) * HEAD_DIM], &ref[h * HEAD_DIM]);
      }
  }
  double num = 0, den = 0;
  int bad = 0;
  for (int i = 0; i < Q_LEN; ++i) {
    const double a = from_bf16(out[i]), b = from_bf16(ref[i]);
    bad += !std::isfinite(a);
    num += (a - b) * (a - b), den += b * b;
  }
  const double rel = std::sqrt(num / den), krel = std::sqrt(kn / kd);
  const bool ok = rel < 1e-2 && krel < 4e-3 && !bad && !v_bad;
  std::printf("trace pos %d (HAS_QK_NORM %d, HAS_GATE %d): out rel L2 %.2e  k row rel %.2e  v bad %ld  nonfinite %d  %s\n",
              pos, (int)HAS_QK_NORM, (int)HAS_GATE, rel, krel, v_bad, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
