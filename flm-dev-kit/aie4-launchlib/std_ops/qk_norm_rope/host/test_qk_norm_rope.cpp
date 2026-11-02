//===- test_qk_norm_rope.cpp - the qk_norm_rope app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random qkv rows, norm weights and a static rope table; q, and k / v in the
// cache rows of their positions, against cpux::qk_norm_rope. One sequence per
// L serves every position (pos is a device-side parameter): each case is one
// call alone (checked: q, k, v, and the cache rows around them untouched),
// then a runlist of 16 calls (timed). Case forms: L@pos (rope row = pos),
// L@pos:off (rope_offset off in word 1 of the pos block: rope rows pos + off ..),
// L@posm (a per-chunk M-RoPE table [L][64], frequency j at position t / h / w
// for j % 3 = 0 / 1 / 2, checked against a reference that takes any cos / sin rows).
//
//   test_qk_norm_rope.exe --package DIR [--cases L@pos[:off|m],...] [--iters N] [--max-l N]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qk_norm_rope_seq.hpp"
#include "qwen_model.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <set>
#include <sstream>

using cpux::from_bf16;
using cpux::to_bf16;

// The op's config (qk_norm_rope/config.toml) has the Qwen3.6 numbers.
namespace qs = qwen3_5_spec;
static_assert(qk_norm_rope::HEAD_DIM == qs::head_dim && qk_norm_rope::Q_HEADS == qs::num_attention_heads &&
              qk_norm_rope::KV_HEADS == qs::num_key_value_heads && qk_norm_rope::ROPE_DIM == qs::rope_dim &&
              qk_norm_rope::ROW == qs::attn_qkv_dim && qk_norm_rope::K_AT == qs::attn_k_at &&
              qk_norm_rope::V_AT == qs::attn_v_at);

int main(int argc, char **argv) {
  std::string package, cases_arg = "1@100,1@1000,64@0,256@300,37@5,1@500:-300,1@100:400,64@300:-200,64@300m,37@5m";
  int iters = 5, max_l = 1024;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--max-l") max_l = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L, pos, off = 0;
    bool mrope = false;
    xrt::bo param, qkv, q, k, v, table;
    std::vector<int> t, h, w;   // M-RoPE positions per row
  };
  std::vector<Case> cases;
  std::stringstream ss(cases_arg);
  for (std::string s; std::getline(ss, s, ',');) {
    Case c{std::stoi(s.substr(0, s.find('@'))), std::stoi(s.substr(s.find('@') + 1))};
    if (s.find(':') != std::string::npos) c.off = std::stoi(s.substr(s.find(':') + 1));
    c.mrope = s.back() == 'm';
    cases.push_back(std::move(c));
  }
  // cos / sin rows (bf16) of position p_j per frequency j, as HF: fp32 angle, rounded
  auto rope_row = [](uint16_t *row, const int *p3) {
    for (int j = 0; j < 32; ++j) {
      const float inv_freq = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f);
      const float angle = inv_freq * (float)p3[j % 3];
      row[j] = to_bf16((float)std::cos((double)angle));
      row[32 + j] = to_bf16((float)std::sin((double)angle));
    }
  };
  const int kv_rows = kv_cache_rows(max_l);
  const size_t cache_elems = (size_t)ATT_KV_HEADS * kv_rows * HEAD_DIM;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  // the shared inputs: norm weights, the rope table (HF: fp32 angle, cos / sin rounded to bf16)
  xrt::bo norm = xrt::ext::bo{device, 1024}, rope = xrt::ext::bo{device, (size_t)kv_rows * 128};
  std::vector<uint16_t> q_norm(256), k_norm(256);
  for (int i = 0; i < 256; ++i) {
    q_norm[i] = to_bf16(ud(gen));
    k_norm[i] = to_bf16(ud(gen));
    norm.map<uint16_t *>()[i] = q_norm[i];
    norm.map<uint16_t *>()[256 + i] = k_norm[i];
  }
  for (int p = 0; p < kv_rows; ++p) {
    const int p3[3] = {p, p, p};
    rope_row(rope.map<uint16_t *>() + p * 64, p3);
  }
  norm.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  rope.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  std::set<std::pair<int, bool>> Ls;
  for (Case &c : cases) {
    c.param = xrt::ext::bo{device, 4096};
    c.qkv = xrt::ext::bo{device, (size_t)c.L * ATT_QKV * 2};
    c.q = xrt::ext::bo{device, (size_t)c.L * DQ * 2};
    c.k = xrt::ext::bo{device, cache_elems * 2};
    c.v = xrt::ext::bo{device, cache_elems * 2};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[0] = c.pos;
    c.param.map<int32_t *>()[1] = c.off;
    c.table = xrt::ext::bo{device, std::max<size_t>(4096, (size_t)c.L * 128)};
    if (c.mrope) {   // an image-like chunk: t fixed, h / w over a 16-wide grid, offset by 7
      for (int r = 0; r < c.L; ++r) {
        c.t.push_back(c.pos + 3), c.h.push_back(c.pos + 7 + r / 16), c.w.push_back(c.pos + 7 + r % 16);
        const int p3[3] = {c.t[r], c.h[r], c.w[r]};
        rope_row(c.table.map<uint16_t *>() + r * 64, p3);
      }
      c.table.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (size_t i = 0; i < (size_t)c.L * ATT_QKV; ++i) c.qkv.map<uint16_t *>()[i] = to_bf16(nd(gen));
    std::memset(c.q.map<char *>(), 0xff, (size_t)c.L * DQ * 2);
    for (size_t i = 0; i < cache_elems; ++i) c.k.map<uint16_t *>()[i] = c.v.map<uint16_t *>()[i] = (uint16_t)(0x3f00 + (i & 0x7f));
    for (xrt::bo *b : {&c.param, &c.qkv, &c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = std::format("qkr_L{}{}", c.L, c.mrope ? "m" : "");
    if (Ls.insert({c.L, c.mrope}).second)
      apps[key] = npu.create_app(std::make_unique<qk_norm_rope::metadata>(
          c.L, kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0}, Bind{5, 0}, Bind{6, 0}, c.mrope));
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    xrt::bo &rope_bo = c.mrope ? c.table : rope;
    npu.runlist("one_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
    for (int i = 0; i < 16; ++i) npu.runlist("many_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    npu.runlist("one_" + name).run_ms();
    for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<uint16_t> q_ref((size_t)c.L * DQ), k_ref((size_t)c.L * DK);
    const uint16_t *qkv = c.qkv.map<uint16_t *>();
    if (!c.mrope) {   // rope position = cache row + offset
      std::vector<int> pos(c.L);
      for (int t = 0; t < c.L; ++t) pos[t] = c.pos + c.off + t;
      cpux::qk_norm_rope(qkv, q_norm.data(), k_norm.data(), pos.data(), c.L, q_ref.data(), k_ref.data());
    } else {   // cpux::qk_norm_rope's arithmetic on any cos / sin row (the chunk's table)
      for (int t = 0; t < c.L; ++t) {
        const uint16_t *cs = c.table.map<uint16_t *>() + t * 64;
        for (int is_k = 0; is_k < 2; ++is_k) {
          const int heads = is_k ? 2 : 16;
          const uint16_t *src = qkv + (size_t)t * ATT_QKV + (is_k ? qwen3_5_spec::attn_k_at : 0);
          const uint16_t *wn = is_k ? k_norm.data() : q_norm.data();
          uint16_t *dst = (is_k ? k_ref.data() : q_ref.data()) + (size_t)t * heads * 256;
          for (int h = 0; h < heads; ++h) {
            const uint16_t *x = src + h * 256;
            double ssq = 0;
            for (int i = 0; i < 256; ++i) ssq += (double)from_bf16(x[i]) * from_bf16(x[i]);
            const float inv = (float)(1.0 / std::sqrt(ssq / 256 + qwen3_5_spec::rms_norm_eps));
            float nrm[256];
            for (int i = 0; i < 256; ++i) nrm[i] = from_bf16(x[i]) * from_bf16(wn[i]) * inv;
            uint16_t *o = dst + h * 256;
            for (int i = 0; i < 32; ++i) {
              const float co = from_bf16(cs[i]), si = from_bf16(cs[32 + i]);
              o[i] = to_bf16(nrm[i] * co - nrm[i + 32] * si);
              o[i + 32] = to_bf16(nrm[i + 32] * co + nrm[i] * si);
            }
            for (int i = 64; i < 256; ++i) o[i] = to_bf16(nrm[i]);
          }
        }
      }
    }
    const uint16_t *q = c.q.map<uint16_t *>(), *k = c.k.map<uint16_t *>(), *v = c.v.map<uint16_t *>();
    double qn = 0, qd = 0, kn = 0, kd = 0;
    long v_bad = 0, k_nan = 0, q_nan = 0, outside = 0;
    for (size_t i = 0; i < q_ref.size(); ++i) {
      const double a = from_bf16(q[i]), b = from_bf16(q_ref[i]);
      q_nan += !std::isfinite(a);
      qn += (a - b) * (a - b), qd += b * b;
    }
    for (int t = 0; t < c.L; ++t)
      for (int h = 0; h < 2; ++h)
        for (int d = 0; d < 256; ++d) {
          const size_t at = kv_at(kv_rows, h, c.pos + t) + d;
          const double a = from_bf16(k[at]), b = from_bf16(k_ref[((size_t)t * 2 + h) * 256 + d]);
          k_nan += !std::isfinite(a);
          kn += (a - b) * (a - b), kd += b * b;
          v_bad += v[at] != qkv[(size_t)t * ATT_QKV + qwen3_5_spec::attn_v_at + h * 256 + d];
        }
    // rows around the written ones keep their sentinel
    for (int h = 0; h < 2; ++h)
      for (int row : {c.pos - 1, c.pos + c.L})
        if (row >= 0 && row < kv_rows)
          for (int d = 0; d < 256; ++d) {
            const size_t at = kv_at(kv_rows, h, row) + d;
            outside += k[at] != (uint16_t)(0x3f00 + (at & 0x7f)) || v[at] != (uint16_t)(0x3f00 + (at & 0x7f));
          }
    const double qrel = std::sqrt(qn / qd), krel = std::sqrt(kn / kd);
    const bool ok = qrel < 4e-3 && krel < 4e-3 && !v_bad && !k_nan && !q_nan && !outside;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + name);
    many.run_ms();
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t), sum += t;
    }
    std::printf("L %4d pos %5d rope %-8s  q rel %.2e  k rel %.2e  v bad %ld  outside %ld  %s   %7.1f us/call (best of %d, mean %.1f)\n",
                c.L, c.pos, c.mrope ? "m-rope" : std::format("{:+d}", c.off).c_str(), qrel, krel, v_bad, outside, ok ? "PASS" : "FAIL", best * 1000 / 16, iters,
                sum / iters * 1000 / 16);
  }
  return fails ? 1 : 0;
}
