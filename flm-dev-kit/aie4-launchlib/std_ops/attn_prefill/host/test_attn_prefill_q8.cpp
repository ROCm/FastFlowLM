//===- test_attn_prefill_q8.cpp - attn_prefill_q8 against CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Tests attn_prefill_q8_1/attn_prefill_q8 across L@pos cases (including adversarial
// softmax scores, stale cache NaN/garbage poisoning past pos + L, rerun timing) plus
// an end-to-end qk_norm_rope_q8_1(64) -> attn_prefill_q8(64) chain test.
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_q8_1_seq.hpp"
#include "cpu_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q8_1_ref.hpp"
#include "qwen_model.hpp"
#if __has_include("qk_norm_rope_q8_1_seq.hpp")
#include "qk_norm_rope_q8_1_seq.hpp"
#define HAVE_CHAIN 1
#else
#define HAVE_CHAIN 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <vector>

using cpux::from_bf16;
using cpux::to_bf16;
namespace row = attn_prefill_q8;

int main(int argc, char **argv) {
  std::string package,
      prefill_arg = "1@0,1@63,8@1,64@0,64@64,100@63,256@0,512@0,1@1984,64@1984,100@1000,256@1000,1024@0,1024@1000,"
                    "2048@0,64@2048,256@4000,64@4000a,4095@0,4096@0,4097@0";
  int calls = 25, reps = 4, rows_checked = 48, adv = 0, chain_L = 64;
  float adv_top = 7.5f;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--prefill") prefill_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--reps") reps = std::atoi(argv[i + 1]);
    else if (o == "--rows") rows_checked = std::atoi(argv[i + 1]);
    else if (o == "--adv") adv = std::atoi(argv[i + 1]);
    else if (o == "--adv-top") adv_top = std::atof(argv[i + 1]);
    else if (o == "--chain") chain_L = std::atoi(argv[i + 1]);
  }
  if (package.empty()) {
    std::fprintf(stderr, "usage: test_attn_prefill_q8.exe --package DIR\n");
    return 2;
  }
#if !HAVE_CHAIN
  chain_L = 0;
#endif

  constexpr int HD = row::HEAD_DIM, QH = row::Q_HEADS, KVH = row::KV_HEADS, TOK = row::TOKENS, BLK = row::BLK;
  constexpr int QD = QH * HD, Q8B = row::Q8_ROW_BYTES, Q8RowB = QH * Q8B;
  constexpr int QKV = 2 * QD + 2 * KVH * HD, GATE_AT = QD, QKV_Q8B = (QKV / 256) * Q8B;
  constexpr int CPU_THREADS = 16;

  struct Case {
    int L, pos, blocks;
    bool adv;
    xrt::bo hdr, q, gate, out;
    std::vector<float> qf, gf;
  };
  std::vector<Case> cases;
  int kv_rows = 2048;
  {
    std::stringstream ss(prefill_arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      bool a = tok.back() == 'a';
      if (a) tok.pop_back();
      auto at = tok.find('@');
      int L = std::stoi(tok.substr(0, at)), pos = std::stoi(tok.substr(at + 1));
      int blocks = row::key_blocks(pos, L);
      kv_rows = std::max(kv_rows, blocks * BLK);
      cases.push_back(Case{L, pos, blocks, a, {}, {}, {}, {}, {}, {}});
    }
  }
  const int cap = kv_rows / BLK / row::ROWS * row::ROWS;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);

  xrt::bo k = xrt::ext::bo{device, (size_t)KVH * kv_rows * Q8B};
  xrt::bo v = xrt::ext::bo{device, (size_t)KVH * kv_rows * Q8B};
  xrt::bo scratch = xrt::ext::bo{device, row::scratch_elems(cap) * 2};

  auto pairs = [](int L, int pos) { return (double)L * (pos + (L + 1) * 0.5); };
  auto calls_of = [&](int L, int pos) { return pairs(L, pos) > 4e6 ? std::min(calls, 4) : calls; };
  auto reps_of = [&](int L, int pos) { return pairs(L, pos) > 4e6 ? std::min(reps, 2) : reps; };

  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 0.5f);
  std::uniform_real_distribution<float> unif(-2.0f, 2.0f);

  std::map<int, npu_utils::npu_app> app_of;
  for (auto &c : cases) {
    const int L8 = (c.L + TOK - 1) / TOK * TOK;
    c.hdr = xrt::ext::bo{device, (size_t)row::HDR_WORDS * 4};
    c.q = xrt::ext::bo{device, (size_t)L8 * Q8RowB};
    c.gate = xrt::ext::bo{device, (size_t)L8 * QKV_Q8B};
    c.out = xrt::ext::bo{device, (size_t)L8 * Q8RowB};
    std::memset(c.hdr.map<char *>(), 0, row::HDR_WORDS * 4);
    row::pack_header(c.hdr.map<int32_t *>(), c.pos, c.L, c.blocks);
    c.hdr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    c.qf.resize((size_t)c.L * QD);
    c.gf.resize((size_t)c.L * QKV);
    uint8_t *qd = c.q.map<uint8_t *>();
    uint8_t *gd = c.gate.map<uint8_t *>();
    std::memset(qd, 0, (size_t)L8 * Q8RowB);
    std::memset(gd, 0, (size_t)L8 * QKV_Q8B);
    std::vector<float> tmp(HD);
    for (int t = 0; t < c.L; ++t) {
      for (int h = 0; h < QH; ++h) {
        for (int d = 0; d < HD; ++d) tmp[d] = norm(rng);
        if (c.adv || adv > 0) {
          for (int d = 0; d < HD; ++d) tmp[d] = 0.25f * tmp[d] + ((d & 1) ? -0.5f : 0.5f);
        }
        uint8_t *dst = qd + ((size_t)t * QH + h) * Q8B;
        q8_1_ref::round_q8_1(tmp.data(), HD, dst, c.qf.data() + ((size_t)t * QH + h) * HD);
      }
      for (int b = 0; b < QKV / HD; ++b) {
        for (int d = 0; d < HD; ++d) tmp[d] = unif(rng);
        uint8_t *dst = gd + (size_t)t * QKV_Q8B + (size_t)b * Q8B;
        q8_1_ref::round_q8_1(tmp.data(), HD, dst, c.gf.data() + (size_t)t * QKV + (size_t)b * HD);
      }
    }
    c.q.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.gate.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    if (!app_of.count(c.L)) {
      const Bind hdr{0, 0}, q{1, 0}, gate{2, (size_t)(GATE_AT / 256) * Q8B}, k_b{3, 0}, v_b{4, 0}, sc_b{5, 0}, o_b{6, 0};
      auto meta = std::make_unique<row::metadata>(c.L, cap, kv_rows, QKV, hdr, q, gate, k_b, v_b, sc_b, o_b);
      meta->rerun = true;
      app_of[c.L] = npu.create_app(std::move(meta));
    }
    const std::string name = std::format("pf{}@{}{}", c.L, c.pos, c.adv ? "a" : "");
    const std::vector<xrt::bo> args = {c.hdr, c.q, c.gate, k, v, scratch, c.out};
    npu.runlist("one_" + name).add(app_of.at(c.L), args);
    auto &many = npu.runlist("many_" + name);
    const int nc = calls_of(c.L, c.pos);
    for (int i = 0; i < nc; ++i) many.add(app_of.at(c.L), args);
  }

  // Chain test buffers: qk_norm_rope_q8_1(L) -> attn_prefill_q8(L)
#if HAVE_CHAIN
  xrt::bo c_param, c_hdr, c_qkv, c_norm, c_rope, c_q, c_k, c_v, c_out;
  std::vector<float> chain_qkv;
  std::vector<uint16_t> q_norm(HD), k_norm(HD);
  const int chain_L8 = (chain_L + TOK - 1) / TOK * TOK;
  if (chain_L > 0) {
    const int c_blocks = row::key_blocks(0, chain_L);
    const size_t kv_bytes = (size_t)KVH * kv_rows * Q8B;
    c_param = xrt::ext::bo{device, 4096};
    c_hdr = xrt::ext::bo{device, (size_t)row::HDR_WORDS * 4};
    c_qkv = xrt::ext::bo{device, (size_t)chain_L8 * QKV_Q8B};
    c_norm = xrt::ext::bo{device, (size_t)HD * 4};
    c_rope = xrt::ext::bo{device, (size_t)kv_rows * 128};
    c_q = xrt::ext::bo{device, (size_t)chain_L8 * Q8RowB};
    c_out = xrt::ext::bo{device, (size_t)chain_L8 * Q8RowB};
    c_k = xrt::ext::bo{device, kv_bytes};
    c_v = xrt::ext::bo{device, kv_bytes};

    std::memset(c_param.map<char *>(), 0, 4096);
    std::memset(c_hdr.map<char *>(), 0, row::HDR_WORDS * 4);
    row::pack_header(c_hdr.map<int32_t *>(), 0, chain_L, c_blocks);

    std::uniform_real_distribution<float> ud(0.8f, 1.2f);
    for (int d = 0; d < HD; ++d) {
      c_norm.map<uint16_t *>()[d] = q_norm[d] = to_bf16(ud(rng));
      c_norm.map<uint16_t *>()[HD + d] = k_norm[d] = to_bf16(ud(rng));
    }
    for (int p = 0; p < kv_rows; ++p)
      for (int j = 0; j < 32; ++j) {
        const float angle = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f) * (float)p;
        c_rope.map<uint16_t *>()[p * 64 + j] = to_bf16((float)std::cos((double)angle));
        c_rope.map<uint16_t *>()[p * 64 + 32 + j] = to_bf16((float)std::sin((double)angle));
      }
    std::memset(c_k.map<char *>(), 0, kv_bytes);
    std::memset(c_v.map<char *>(), 0, kv_bytes);

    chain_qkv.resize((size_t)chain_L * QKV);
    uint8_t *qkv_d = c_qkv.map<uint8_t *>();
    std::memset(qkv_d, 0, (size_t)chain_L8 * QKV_Q8B);
    std::vector<float> tmp(HD);
    for (int r = 0; r < chain_L; ++r)
      for (int b = 0; b < QKV / HD; ++b) {
        for (int d = 0; d < HD; ++d) tmp[d] = norm(rng);
        uint8_t *dst = qkv_d + (size_t)r * QKV_Q8B + (size_t)b * Q8B;
        q8_1_ref::round_q8_1(tmp.data(), HD, dst, chain_qkv.data() + (size_t)r * QKV + (size_t)b * HD);
      }
    for (auto *bo : {&c_param, &c_hdr, &c_qkv, &c_norm, &c_rope, &c_k, &c_v}) bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto qkr = std::make_unique<qk_norm_rope_q8::metadata>(chain_L, kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0},
                                                           Bind{3, 0}, Bind{4, 0}, Bind{5, 0}, Bind{6, 0});
    auto att = std::make_unique<row::metadata>(chain_L, cap, kv_rows, QKV, Bind{0, 0}, Bind{1, 0},
                                               Bind{2, (size_t)(GATE_AT / 256) * Q8B}, Bind{3, 0}, Bind{4, 0},
                                               Bind{5, 0}, Bind{6, 0});
    auto &ch = npu.runlist("chain");
    ch.add(npu.create_app(std::move(qkr)), {c_param, c_qkv, c_norm, c_rope, c_q, c_k, c_v});
    ch.add(npu.create_app(std::move(att)), {c_hdr, c_q, c_qkv, c_k, c_v, scratch, c_out});
  }
#endif

  npu.build();

  int fails = 0;
  std::vector<float> kc((size_t)KVH * kv_rows * HD), vc((size_t)KVH * kv_rows * HD);
  auto kv_at = [&](int h, int r) { return ((size_t)h * kv_rows + r) * HD; };

  for (auto &c : cases) {
    const int rows = c.pos + c.L;
    const int adv_n = c.adv ? 300 : adv;
    std::mt19937 g2(1000 + c.L * 37 + c.pos);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    uint8_t *kd = k.map<uint8_t *>(), *vd = v.map<uint8_t *>();
    std::vector<float> tmp(HD);
    for (int h = 0; h < KVH; ++h) {
      for (int r = 0; r < kv_rows; ++r) {
        uint8_t *ko = kd + ((size_t)h * kv_rows + r) * Q8B;
        uint8_t *vo = vd + ((size_t)h * kv_rows + r) * Q8B;
        if (r >= rows) {
          // Poison stale cache rows with NaN scales (bf16 0x7fc0) and random qs
          std::memset(ko, 0x7f, Q8B);
          std::memset(vo, 0x7f, Q8B);
          continue;
        }
        float scale_adv = 0.0f;
        if (adv_n > 0) {
          if (r >= rows - adv_n) scale_adv = adv_top * (float)(r - (rows - adv_n) + 1) / (float)adv_n;
          else if (r == rows / 2) scale_adv = 2.0f;
        }
        for (int d = 0; d < HD; ++d) {
          float x = nd(g2);
          if (scale_adv != 0.0f) x = 0.25f * x + ((d & 1) ? -scale_adv : scale_adv);
          tmp[d] = x;
        }
        q8_1_ref::round_q8_1(tmp.data(), HD, ko, kc.data() + kv_at(h, r));
        for (int d = 0; d < HD; ++d) tmp[d] = nd(g2);
        q8_1_ref::round_q8_1(tmp.data(), HD, vo, vc.data() + kv_at(h, r));
      }
    }
    k.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    v.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    const int L8 = (c.L + TOK - 1) / TOK * TOK;
    auto poison = [&] {
      std::memset(c.out.map<char *>(), 0xff, (size_t)L8 * Q8RowB);
      std::memset(scratch.map<char *>(), 0xff, row::scratch_elems(cap) * 2);
      c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      scratch.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };

    std::vector<int> toks;
    {
      std::set<int> s;
      if (rows_checked >= c.L)
        for (int t = 0; t < c.L; ++t) s.insert(t);
      else {
        for (int t : {0, 1, 2, c.L - 1, c.L - 2, c.L - 3}) s.insert(std::clamp(t, 0, c.L - 1));
        const int edge = 63 - (c.pos + 63) % 64;
        for (int t = edge; t < c.L && (int)s.size() < rows_checked / 2; t += 64 * 3) s.insert(t);
        for (int i = 0; (int)s.size() < rows_checked; ++i) s.insert((int)((long)c.L * (2 * i + 1) / (2 * rows_checked)));
      }
      toks.assign(s.begin(), s.end());
    }

    std::vector<float> exact(toks.size() * QD);
    const float *qh = c.qf.data(), *gh = c.gf.data() + GATE_AT;
#pragma omp parallel for schedule(dynamic) num_threads(CPU_THREADS)
    for (int ti = 0; ti < (int)toks.size() * QH; ++ti) {
      const int t = toks[ti / QH], h = ti % QH, g = h / (QH / KVH), n = c.pos + t + 1;
      std::vector<float> p(n), acc(HD, 0.0f);
      float mx = -1e30f;
      for (int r = 0; r < n; ++r) {
        float dot = 0.0f;
        const float *kr = kc.data() + kv_at(g, r);
        const float *qr = qh + ((size_t)t * QH + h) * HD;
        for (int d = 0; d < HD; ++d) dot += qr[d] * kr[d];
        mx = std::max(mx, p[r] = dot / std::sqrt((float)HD));
      }
      double sum = 0.0;
      for (int r = 0; r < n; ++r) {
        sum += p[r] = std::exp(p[r] - mx);
        const float *vr = vc.data() + kv_at(g, r);
        for (int d = 0; d < HD; ++d) acc[d] += p[r] * vr[d];
      }
      for (int d = 0; d < HD; ++d) {
        const float sig = 1.0f / (1.0f + std::exp(-gh[(size_t)t * QKV + h * HD + d]));
        exact[(size_t)ti * HD + d] = (float)(acc[d] / sum) * sig;
      }
    }

    struct Result {
      bool ok;
      double rel, cosine;
      long bad;
    };
    std::vector<float> outf((size_t)c.L * QD);
    auto check = [&] {
      c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint8_t *od = c.out.map<uint8_t *>();
      for (int t = 0; t < c.L; ++t)
        q8_1_ref::unpack_to_fp32(od + (size_t)t * Q8RowB, QD, outf.data() + (size_t)t * QD);
      Result r{};
      for (float x : outf) r.bad += !std::isfinite(x);
      double num = 0, den = 0, dot = 0, aa = 0;
      for (size_t ti = 0; ti < toks.size(); ++ti)
        for (size_t e = 0; e < (size_t)QD; ++e) {
          const double a = outf[(size_t)toks[ti] * QD + e], b = exact[ti * QD + e];
          num += (a - b) * (a - b), den += b * b, dot += a * b, aa += a * a;
        }
      r.rel = std::sqrt(num / den), r.cosine = dot / std::sqrt(aa * den);
      r.ok = r.rel <= 2.0e-2 && r.cosine >= 0.9998 && !r.bad;
      return r;
    };

    const std::string name = std::format("pf{}@{}{}", c.L, c.pos, c.adv ? "a" : "");
    std::printf("  %s (%d key blocks): cold ...", name.c_str(), c.blocks);
    std::fflush(stdout);
    poison();
    const double cold_ms = npu.runlist("one_" + name).run_ms();
    const Result one = check();
    const int ncalls = calls_of(c.L, c.pos), nreps = reps_of(c.L, c.pos);
    std::printf(" %.2f ms rel L2 %.2e cos %.7f; runlist (%d calls) ...", cold_ms, one.rel, one.cosine, ncalls);
    std::fflush(stdout);
    auto &many = npu.runlist("many_" + name);
    poison();
    many.run_ms();
    std::vector<double> us;
    Result last{};
    for (int i = 0; i < nreps; ++i) {
      poison();
      us.push_back(many.run_ms() * 1000.0 / many.size());
      last = check();
    }
    std::sort(us.begin(), us.end());
    const bool ok = one.ok && last.ok;
    fails += !ok;
    std::printf(" %s  %8.1f us/call (med %dx%d, %.3f ns/pair) rel L2 %.2e cos %.7f bad %ld\n", ok ? "PASS" : "FAIL",
                us[us.size() / 2], nreps, ncalls, us[us.size() / 2] * 1000.0 / pairs(c.L, c.pos), last.rel, last.cosine,
                last.bad);
  }

#if HAVE_CHAIN
  if (chain_L > 0) {
    std::memset(c_out.map<char *>(), 0xff, (size_t)chain_L8 * Q8RowB);
    c_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const double ms = npu.runlist("chain").run_ms();
    c_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    constexpr int DQ = QD, DK = KVH * HD, DV = KVH * HD;
    std::vector<uint16_t> qkv((size_t)chain_L * QKV), qr((size_t)chain_L * DQ), kr((size_t)chain_L * DK),
        vr((size_t)chain_L * DV), ref((size_t)chain_L * DQ);
    std::vector<int> pos(chain_L);
    for (int r = 0; r < chain_L; ++r) {
      pos[r] = r;
      for (int e = 0; e < QKV; ++e) qkv[(size_t)r * QKV + e] = to_bf16(chain_qkv[(size_t)r * QKV + e]);
      std::memcpy(&vr[(size_t)r * DV], &qkv[(size_t)r * QKV + qwen3_5_spec::attn_v_at], DV * 2);
    }
    cpux::qk_norm_rope(qkv.data(), q_norm.data(), k_norm.data(), pos.data(), chain_L, qr.data(), kr.data());
    auto round_q8 = [](uint16_t *a, size_t n) {
      std::vector<float> x(n), y(n);
      for (size_t i = 0; i < n; ++i) x[i] = from_bf16(a[i]);
      q8_1_ref::round_q8_1(x.data(), n, nullptr, y.data());
      for (size_t i = 0; i < n; ++i) a[i] = to_bf16(y[i]);
    };
    round_q8(qr.data(), qr.size());
    round_q8(kr.data(), kr.size());
    round_q8(vr.data(), vr.size());
    cpux::attention(qr.data(), qkv.data() + GATE_AT, QKV, kr.data(), vr.data(), chain_L, 0, ref.data());
    std::vector<float> reff((size_t)chain_L * DQ), got((size_t)chain_L * DQ);
    for (size_t e = 0; e < reff.size(); ++e) reff[e] = from_bf16(ref[e]);
    for (int t = 0; t < chain_L; ++t)
      q8_1_ref::unpack_to_fp32(c_out.map<uint8_t *>() + (size_t)t * Q8RowB, QD, got.data() + (size_t)t * QD);
    const q8_1_ref::Score s = q8_1_ref::score(reff.data(), got.data(), got.size());
    const bool ok = s.rel_l2 <= 2.0e-2 && s.cos >= 0.9998 && !s.nonfinite;
    fails += !ok;
    std::printf("chain: qk_norm_rope_q8_1 -> attn_prefill_q8, L %d pos 0: rel L2 %.2e cos %.7f bad %zu  %s  %.1f us\n",
                chain_L, s.rel_l2, s.cos, s.nonfinite, ok ? "PASS" : "FAIL", ms * 1000.0);
  }
#endif
  std::printf("Summary: %d failures\n", fails);
  return fails ? 1 : 0;
}
