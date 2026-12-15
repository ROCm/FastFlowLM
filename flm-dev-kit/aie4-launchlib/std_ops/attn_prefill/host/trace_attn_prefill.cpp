//===- trace_attn_prefill.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence; one call
// of TRACE_L tokens at TRACE_POS) with plain XRT. The inputs and the CPU check (a few
// tokens) are those of test_attn_prefill_row.cpp. The trace goes to trace.bin. The
// buffers are q, gate, k, v, scratch (the header block at its start), out; with no HAS_GATE: q, k, v, scratch, out
// (trace_nogate.toml has buffer_index 5). (The old program attn_prefill, with pos as its first buffer, is in
// deprecated/attn_prefill (removed in 01b1d046a, git history).)
//
//   trace_attn_prefill.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "attn_prefill_row_params.hpp"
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
#include <string>
#include <vector>

using cpux::from_bf16;
using cpux::to_bf16;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  namespace apr = attn_prefill_row;
  constexpr int TIMEOUT_MS = 20000;
  constexpr int QH = apr::Q_HEADS, KVH = apr::KV_HEADS, HD = apr::HEAD_DIM;
  constexpr int QD = QH * HD, QKV = 2 * QD + 2 * KVH * HD, GATE_AT = QD;
  const int kv_rows = apr::TRACE_KV_ROWS, pos = apr::TRACE_POS;
  const int L = apr::TRACE_L, TOK = apr::TOKENS;
  const int L4 = (L + TOK - 1) / TOK * TOK;
  const size_t scratch_words = apr::HDR_WORDS + ((size_t)KVH * apr::TRACE_BLOCKS + apr::ROWS - 1) * apr::BLOCK_WORDS;
  const size_t cache_elems = (size_t)KVH * kv_rows * HD;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);

  // in the argument order of the sequence: q, gate (qkv rows; HAS_GATE only), k, v, scratch, out
  constexpr bool HAS_GATE = apr::HAS_GATE;
  constexpr int G = HAS_GATE ? 1 : 0;  // the index of k, v, scratch, out is shifted by G
  std::vector<xrt::bo> bo;
  const size_t q_bytes = (size_t)L4 * QD * 2, gate_bytes = (size_t)L4 * QKV * 2;
  std::vector<size_t> sizes{q_bytes};
  if (HAS_GATE)
    sizes.push_back(gate_bytes);
  for (size_t n : {cache_elems * 2, cache_elems * 2, scratch_words * 4, q_bytes}) sizes.push_back(n);
  for (size_t n : sizes)
    bo.push_back(xrt::ext::bo{device, n});
  const int SCRATCH = 3 + G, OUT = 4 + G;
  int32_t *param = bo[SCRATCH].map<int32_t *>();  // the scratch buffer, the header block at its start
  uint16_t *q = bo[0].map<uint16_t *>(), *gate = HAS_GATE ? bo[1].map<uint16_t *>() : nullptr;
  uint16_t *kc = bo[1 + G].map<uint16_t *>(), *vc = bo[2 + G].map<uint16_t *>(), *out = bo[OUT].map<uint16_t *>();
  {
    std::memset(param, 0xff, scratch_words * 4);
    std::memset(param, 0, (size_t)apr::HDR_WORDS * 4);
    param[apr::HDR_IDX_POS] = pos, param[apr::HDR_IDX_L] = L, param[apr::HDR_IDX_BLOCKS] = apr::TRACE_BLOCKS;
    // one class of rounds: every round reads all blocks, as the sequence of the trace build
    param[apr::HDR_IDX_PER] = 1 << 20, param[apr::HDR_IDX_CAP] = apr::TRACE_BLOCKS * apr::BLOCK_WORDS;
    param[apr::ROW_WORDS - 16 + apr::HDR_IDX_HEADS] = KVH, param[apr::ROW_WORDS - 16 + apr::HDR_IDX_GSTRIDE] = apr::COLS;
    for (int c = 0; c < apr::COLS; ++c) {  // the rounds of column c (attn_prefill_row::pack_header)
      const int groups = L4 / TOK, mine = groups > c ? (groups - c + apr::COLS - 1) / apr::COLS : 0;
      param[apr::HDR_IDX_ROUNDS + c] = (mine + apr::ROWS - 1) / apr::ROWS;
      const int i = apr::HDR_IDX_LEN + apr::K_CLASSES * c;  // buffer word i of a core: header word hdr_at(i)
      param[i < 16 ? i : apr::ROW_WORDS - 16 + i] = apr::TRACE_BLOCKS * apr::BLOCK_WORDS;
    }
  }
  for (size_t i = 0; i < (size_t)L4 * QD; ++i) q[i] = to_bf16(nd(gen));
  if (HAS_GATE)
    for (size_t i = 0; i < (size_t)L4 * QKV; ++i) gate[i] = to_bf16(nd(gen));
  for (size_t i = 0; i < cache_elems; ++i) {
    kc[i] = to_bf16(nd(gen));
    vc[i] = to_bf16(nd(gen));
  }
  const uint16_t nan = 0x7fc0;
  const int rows = pos + L;
  for (int h = 0; h < KVH; ++h) // past the chunk: must be masked
    for (int row = rows; row < std::min(kv_rows, rows + 130); ++row)
      for (int d = 0; d < HD; ++d) kc[kv_at(kv_rows, h, row) + d] = vc[kv_at(kv_rows, h, row) + d] = nan;
  std::memset(out, 0xff, (size_t)L4 * QD * 2);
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
  {  // the V^T of each kv head in the scratch buffer: [block][d tile][64 d][64 keys], bit-exact
    bo[SCRATCH].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *vt = (const uint16_t *)param + (size_t)apr::HDR_WORDS * 2;
    for (int h = 0; h < KVH; ++h) {
      long diff = 0, first = -1;
      for (size_t i = 0; i < (size_t)apr::TRACE_BLOCKS * apr::BLOCK_WORDS * 2; ++i) {
        const int key = (int)(i % 64), d = (int)(i / 64 % 64);
        const int t = (int)(i / 4096 % apr::TILES), b = (int)(i / ((size_t)apr::BLOCK_WORDS * 2));
        const int row = 64 * b + key;
        const uint16_t want = row < rows ? vc[kv_at(kv_rows, h, row) + 64 * t + d] : 0;
        if (vt[(size_t)h * apr::TRACE_BLOCKS * apr::BLOCK_WORDS * 2 + i] != want && ++diff == 1) first = (long)i;
      }
      std::printf("  V^T of kv head %d in the scratch buffer: %ld values differ (first at %ld)\n", h, diff, first);
    }
  }

  // the CPU reference for a few tokens (as test_attn_prefill_row.cpp)
  std::vector<int> toks;
  for (int t : {0, 1, L / 3, L / 2, L - 2, L - 1}) toks.push_back(std::clamp(t, 0, L - 1));
  std::sort(toks.begin(), toks.end());
  toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
  double num = 0, den = 0, dot = 0, aa = 0;
  long bad = 0;
  std::vector<long> bad_head(KVH, 0), first_bad(KVH, -1);  // per kv head: non-finite values, the first token with one
  for (size_t i = 0; i < (size_t)L * QD; ++i)
    if (!std::isfinite(from_bf16(out[i]))) {
      const int g = (i % QD) / (QD / KVH);
      ++bad, ++bad_head[g];
      if (first_bad[g] < 0) first_bad[g] = (long)(i / QD);
    }
  for (int g = 0; g < KVH && bad; ++g)
    std::printf("  kv head %d: %ld non-finite values, first token %ld\n", g, bad_head[g], first_bad[g]);
  for (int t : toks)
    for (int h = 0; h < QH; ++h) {
      const int g = h / (QH / KVH), n = pos + t + 1;
      if (bad_head[g])
        continue;  // reported above; rel L2 is of the kv heads that are finite
      std::vector<float> p(n), acc(HD, 0.0f);
      float mx = -1e30f;
      for (int row = 0; row < n; ++row) {
        float d = 0;
        for (int e = 0; e < HD; ++e)
          d += from_bf16(q[((size_t)t * QH + h) * HD + e]) * from_bf16(kc[kv_at(kv_rows, g, row) + e]);
        mx = std::max(mx, p[row] = d / std::sqrt((float)HD));
      }
      double sum = 0;
      for (int row = 0; row < n; ++row) {
        sum += p[row] = std::exp(p[row] - mx);
        for (int e = 0; e < HD; ++e) acc[e] += p[row] * from_bf16(vc[kv_at(kv_rows, g, row) + e]);
      }
      for (int e = 0; e < HD; ++e) {
        const float sig_inv = HAS_GATE ? 1.0f + std::exp(-from_bf16(gate[(size_t)t * QKV + GATE_AT + h * HD + e])) : 1.0f;
        const double b = from_bf16(to_bf16((float)(acc[e] / sum) / sig_inv));
        const double a = from_bf16(out[((size_t)t * QH + h) * HD + e]);
        num += (a - b) * (a - b), den += b * b, dot += a * b, aa += a * a;
      }
    }
  const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(aa * den);
  const bool ok = rel < 1e-2 && cosine >= 0.99995 && !bad;
  std::printf("trace L %d pos %d: out rel L2 %.2e cos %.7f  nonfinite %ld  %s\n", L, pos, rel, cosine, bad,
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
