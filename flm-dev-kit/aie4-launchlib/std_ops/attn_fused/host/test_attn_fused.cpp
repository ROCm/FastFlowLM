//===- test_attn_fused.cpp - the attn_fused app against the CPU ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One decode token in one call: a random qkv row at pos, random cache rows
// 0..pos-1 (rows past pos NaN). Checked: the cache row pos (k against
// cpux::qk_norm_rope, v exact) and out against cpux::attention over the
// CPU's q and the cache with that row. One sequence serves every position;
// each is one call alone (checked), then a runlist of 16 calls (timed).
// The heads are those of attn_fused_params.hpp. cpux has the 35B heads (2 kv
// heads of 8 q heads): the test calls it for each pair of kv heads, with each
// q head of the pair repeated to fill the 8 q heads of a kv head. Fewer q
// heads than cpux's 16 (Q 8 / KV 2) work too: the loops run over cpux's 16
// q slots, not Q_HEADS.
//
// A position p:off puts rope_offset off in word 1 (rope row p + off).
//
//   test_attn_fused.exe --package DIR [--pos p[:off],..] [--iters N] [--max-l N]
//
//===----------------------------------------------------------------------===//

#include "attn_fused_seq.hpp"
#include "cpu_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen_model.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <sstream>

using cpux::from_bf16;
using cpux::to_bf16;
using attn_fused::GROUP;
using attn_fused::KV_HEADS;
using attn_fused::Q_HEADS;

// The qkv row and out of the op: q | gate | k | v
constexpr int Q_LEN = Q_HEADS * HEAD_DIM, QKV_LEN = 2 * Q_LEN + 2 * KV_HEADS * HEAD_DIM;
constexpr int K_AT = 2 * Q_LEN, V_AT = K_AT + KV_HEADS * HEAD_DIM;
// cpux: ATT_KV_HEADS kv heads of SPEC_GROUP q heads
constexpr int SPEC_GROUP = qwen3_5_spec::q_per_kv, SPEC_Q = DQ / HEAD_DIM;
static_assert(attn_fused::HEAD_DIM == HEAD_DIM && attn_fused::ROPE_DIM == qwen3_5_spec::rope_dim &&
                  Q_HEADS <= qwen3_5_spec::num_attention_heads && KV_HEADS % ATT_KV_HEADS == 0 &&
                  SPEC_GROUP % GROUP == 0,
              "the cpux reference cannot take these heads");

int main(int argc, char **argv) {
  std::string package, pos_arg = "0,1,63,64,383,1000,500:-300,100:400";
  int iters = 5, max_l = 1024;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--pos") pos_arg = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--max-l") max_l = std::atoi(argv[i + 1]);
  }
  std::vector<std::pair<int, int>> positions;   // cache row, rope offset
  std::stringstream ss(pos_arg);
  for (std::string s; std::getline(ss, s, ',');)
    positions.push_back({std::stoi(s), s.find(':') == std::string::npos ? 0 : std::stoi(s.substr(s.find(':') + 1))});
  const int kv_rows = kv_cache_rows(max_l);
  const size_t cache_elems = (size_t)KV_HEADS * kv_rows * HEAD_DIM;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  xrt::bo qkv = xrt::ext::bo{device, (size_t)QKV_LEN * 2}, norm = xrt::ext::bo{device, 1024};
  // the engine's table: kv_rows + 2048 rows (image rows, the spare-row decode of an image token)
  const int rope_rows = kv_rows + 2048;
  xrt::bo rope = xrt::ext::bo{device, (size_t)rope_rows * 128};
  xrt::bo k = xrt::ext::bo{device, cache_elems * 2}, v = xrt::ext::bo{device, cache_elems * 2};
  std::vector<uint16_t> q_norm(256), k_norm(256);
  for (int i = 0; i < 256; ++i) {
    norm.map<uint16_t *>()[i] = q_norm[i] = to_bf16(ud(gen));
    norm.map<uint16_t *>()[256 + i] = k_norm[i] = to_bf16(ud(gen));
  }
  for (int i = 0; i < QKV_LEN; ++i) qkv.map<uint16_t *>()[i] = to_bf16(nd(gen));
  for (int p = 0; p < rope_rows; ++p)
    for (int j = 0; j < 32; ++j) {
      const float angle = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f) * (float)p;
      rope.map<uint16_t *>()[p * 64 + j] = to_bf16((float)std::cos((double)angle));
      rope.map<uint16_t *>()[p * 64 + 32 + j] = to_bf16((float)std::sin((double)angle));
    }
  uint16_t *kc = k.map<uint16_t *>(), *vc = v.map<uint16_t *>();
  for (size_t i = 0; i < cache_elems; ++i) {
    kc[i] = to_bf16(nd(gen));
    vc[i] = to_bf16(nd(gen));
  }
  for (xrt::bo *b : {&qkv, &norm, &rope}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  apps["attn_fused"] = npu.create_app(std::make_unique<attn_fused::metadata>(
      kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0}, Bind{5, 0}, Bind{6, 0}));
  struct Case {
    int pos, off;
    xrt::bo param, out;
  };
  std::vector<Case> cases;
  for (auto [pos, off] : positions) {
    Case c{pos, off, xrt::ext::bo{device, 4096}, xrt::ext::bo{device, (size_t)Q_LEN * 2}};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[0] = pos;
    c.param.map<int32_t *>()[1] = off;
    c.param.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string name = std::format("pos{}:{}", pos, off);
    npu.runlist("one_" + name).add(apps.at("attn_fused"), {c.param, qkv, norm, rope, k, v, c.out});
    for (int i = 0; i < 16; ++i) npu.runlist("many_" + name).add(apps.at("attn_fused"), {c.param, qkv, norm, rope, k, v, c.out});
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  int fails = 0;
  const uint16_t nan = 0x7fc0;
  for (Case &c : cases) {
    std::vector<uint16_t> keep_k((size_t)KV_HEADS * 130 * 256), keep_v(keep_k.size());
    for (int h = 0; h < KV_HEADS; ++h)
      for (int row = c.pos; row < std::min(kv_rows, c.pos + 130); ++row)
        for (int d = 0; d < 256; ++d) {
          const size_t at = kv_at(kv_rows, h, row) + d, i = ((size_t)h * 130 + row - c.pos) * 256 + d;
          keep_k[i] = kc[at], keep_v[i] = vc[at];
          kc[at] = vc[at] = nan;   // row pos: the NPU writes it; past it: must be masked
        }
    k.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::memset(c.out.map<char *>(), 0xff, (size_t)Q_LEN * 2);
    c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string name = std::format("pos{}:{}", c.pos, c.off);
    npu.runlist("one_" + name).run_ms();
    c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    k.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    v.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    const uint16_t *x = qkv.map<uint16_t *>();
    std::vector<uint16_t> q_ref(DQ), k_ref((size_t)KV_HEADS * HEAD_DIM), ref(Q_LEN);
    const int rope_pos = c.pos + c.off;
    const int rows = c.pos + 1;
    double kn = 0, kd = 0;
    long v_bad = 0, beyond = 0;
    // cpux for kv heads p ATT_KV_HEADS ..: spec q head j is q head (p ATT_KV_HEADS + j / SPEC_GROUP) GROUP + j mod GROUP
    for (int p = 0; p < KV_HEADS / ATT_KV_HEADS; ++p) {
      std::vector<uint16_t> row(ATT_QKV, 0), kp(DK), qs(DQ), gs(DQ), os(DQ);
      std::copy(x, x + Q_LEN, row.begin());
      std::copy(x + K_AT + p * DK, x + K_AT + (p + 1) * DK, row.begin() + qwen3_5_spec::attn_k_at);
      cpux::qk_norm_rope(row.data(), q_norm.data(), k_norm.data(), &rope_pos, 1, q_ref.data(), kp.data());
      std::copy(kp.begin(), kp.end(), k_ref.begin() + p * DK);
      for (int j = 0; j < SPEC_Q; ++j) {
        const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
        std::copy(&q_ref[h * HEAD_DIM], &q_ref[(h + 1) * HEAD_DIM], &qs[j * HEAD_DIM]);
        std::copy(x + Q_LEN + h * HEAD_DIM, x + Q_LEN + (h + 1) * HEAD_DIM, &gs[j * HEAD_DIM]);
      }
      std::vector<uint16_t> kr((size_t)rows * DK), vr((size_t)rows * DV);
      for (int r = 0; r < rows; ++r)
        for (int s = 0; s < ATT_KV_HEADS; ++s)
          for (int d = 0; d < 256; ++d) {
            const int h = p * ATT_KV_HEADS + s;
            const size_t at = kv_at(kv_rows, h, r) + d;
            kr[(size_t)r * DK + s * 256 + d] = r < c.pos ? kc[at] : k_ref[h * 256 + d];
            vr[(size_t)r * DV + s * 256 + d] = r < c.pos ? vc[at] : x[V_AT + h * 256 + d];
            if (r == c.pos) {
              const double a = from_bf16(kc[at]), b = from_bf16(k_ref[h * 256 + d]);
              kn += (a - b) * (a - b), kd += b * b;
              v_bad += vc[at] != x[V_AT + h * 256 + d];
            }
          }
      cpux::attention(qs.data(), gs.data(), DQ, kr.data(), vr.data(), 1, c.pos, os.data());
      for (int j = 0; j < SPEC_Q; ++j)
        if (j % SPEC_GROUP < GROUP) {
          const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
          std::copy(&os[j * HEAD_DIM], &os[(j + 1) * HEAD_DIM], &ref[h * HEAD_DIM]);
        }
    }
    for (int h = 0; h < KV_HEADS; ++h)   // the row after pos stays as it was (NaN here)
      if (c.pos + 1 < kv_rows)
        for (int d = 0; d < 256; ++d) beyond += kc[kv_at(kv_rows, h, c.pos + 1) + d] != nan;
    const uint16_t *out = c.out.map<uint16_t *>();
    double num = 0, den = 0;
    int bad = 0;
    for (int i = 0; i < Q_LEN; ++i) {
      const double a = from_bf16(out[i]), b = from_bf16(ref[i]);
      bad += !std::isfinite(a);
      num += (a - b) * (a - b), den += b * b;
    }
    const double rel = std::sqrt(num / den), krel = std::sqrt(kn / kd);
    const bool ok = rel < 1e-2 && krel < 4e-3 && !bad && !v_bad && !beyond;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + name);
    many.run_ms();
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t), sum += t;
    }
    std::printf("fused pos %5d rope %+5d  out rel L2 %.2e  k row rel %.2e  v bad %ld  nonfinite %d  %s   %7.1f us/call (best of %d, "
                "mean %.1f)\n", c.pos, c.off, rel, krel, v_bad, bad, ok ? "PASS" : "FAIL", best * 1000 / 16, iters,
                sum / iters * 1000 / 16);
    for (int h = 0; h < KV_HEADS; ++h)   // put the rows back for the next case
      for (int row = c.pos; row < std::min(kv_rows, c.pos + 130); ++row)
        for (int d = 0; d < 256; ++d) {
          const size_t at = kv_at(kv_rows, h, row) + d, i = ((size_t)h * 130 + row - c.pos) * 256 + d;
          kc[at] = keep_k[i], vc[at] = keep_v[i];
        }
  }
  return fails ? 1 : 0;
}
