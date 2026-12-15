//===- test_attn_prefill_mx.cpp - attn_prefill_mx against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Program attn_prefill_mxint8/attn_prefill_mx: L rows at pos (each pos + L: one app a L, the key count is in the header)
// against random MXINT8 K / V caches (head-major [KV_HEADS][kv_rows][MX_ROW_BYTES]: each row quantized with
// common/mxint8_ref.hpp; the rows past the chunk have E = 255 and random m), the gate read
// from MX33 qkv-like rows (q | gate | k | v), against a CPU loop (fp32 softmax) on the MX q and the dequantized K / V;
// the MX33 out is decoded and checked with the MX tolerance (the MX values of q, K and V are exact in bf16).
// --adv N (all cases), or a case L@pos with the suffix a (N = 300): adversarial scores (softmax range): each q row gets
// a common part; the last N keys of the chunk get scores that grow to about 120 above the others (--adv-top 7.5), and
// one key in the middle of the context is about 32 above.
//
// Timing: one cold call (checked). Then a runlist of --calls calls of the same app (1 cold + reruns: only the
// runtime sequence) runs once untimed; then out and the scratch buffer are poisoned and the runlist runs --reps
// times, timed (median us/call); the output of the last timed run is checked. The old program attn_prefill/attn_prefill
// is in deprecated/attn_prefill (removed in 01b1d046a, git history) since 2026-11-12 (no A/B).
// --rows N checks N tokens of the output (first, last, block edges, spread). --stress N: N more checked runlists.
// Chain (--chain L, default 64; 0: none; only with the default config, which has the program of qk_norm_rope_mxint8):
// one runlist qk_norm_rope_mxint8(L) -> attn_prefill_mx(L) at pos 0, as the engine runs a prefill chunk: the MX cache
// and the MX33 q are written by the device only; the out against the CPU (cpux::qk_norm_rope, the MX rounding of q, K
// and V, cpux::attention) with the MX tolerance.
//
// L and pos have no limit. The default list has L 4095, 4096, 4097, 8192 and 16384 with pos + L up to 32768 (the cache
// rows of this test). The time of a call is quadratic in L at pos 0, so the line prints ns per (token x key) pair too:
// that number must stay about constant from 1024 up. A call that takes more than 20 ms runs fewer calls and reps
// (--calls and --reps are the upper limits).
//
//   test_attn_prefill_mx.exe --package DIR [--prefill L@pos,..] [--calls N] [--reps R] [--rows N] [--stress N]
//                             [--adv N] [--adv-top S] [--blocks-api 0|1] [--chain L]
//
//===----------------------------------------------------------------------===//

#include "attn_prefill_mxint8_seq.hpp"
#include "cpu_ref.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"
// the chain's op: the Makefile gives it (TEST_OPS) with the default config only
#if __has_include("qk_norm_rope_mxint8_seq.hpp")
#include "qk_norm_rope_mxint8_seq.hpp"
#define HAVE_CHAIN 1
#else
#define HAVE_CHAIN 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <sstream>

using cpux::from_bf16;
using cpux::to_bf16;
namespace row = attn_prefill_mx;

// The app of L: the constructors depend on HAS_GATE (hdr, q, gate, k, v, scratch, out; no gate: hdr, q, k, v, scratch, out)
template <bool G>
std::unique_ptr<row::metadata> make_meta(bool by_blocks, int L, int blocks, int kv_rows, int qkv, int gate_at) {
  if constexpr (G) {
    const Bind hdr{0, 0}, q{1, 0}, gate{2, (size_t)gate_at / 32 * 33}, k{3, 0}, v{4, 0}, scratch{5, 0}, out{6, 0};
    return by_blocks ? std::make_unique<row::metadata>(L, blocks, kv_rows, qkv, hdr, q, gate, k, v, scratch, out)
                     : std::make_unique<row::metadata>(L, kv_rows, qkv, hdr, q, gate, k, v, scratch, out);
  } else {
    const Bind hdr{0, 0}, q{1, 0}, k{2, 0}, v{3, 0}, scratch{4, 0}, out{5, 0};
    return by_blocks ? std::make_unique<row::metadata>(L, blocks, kv_rows, hdr, q, k, v, scratch, out)
                     : std::make_unique<row::metadata>(L, kv_rows, hdr, q, k, v, scratch, out);
  }
}

int main(int argc, char **argv) {
  // The default cases: L below a token group, one group, one round of a column, a last round with a dump pad (100),
  // more rounds (256, 1024); pos 0, in the first block (1, 63), on a block edge (64), long (1000, 1984), past 2048
  // keys (64@2048, 256@4000).
  std::string package,
      prefill_arg = "1@0,1@63,8@1,64@0,64@64,100@63,256@0,512@0,1@1984,64@1984,100@1000,256@1000,1024@0,1024@1000,2048@0,64@2048,"
                    "256@4000,64@4000a,4095@0,4096@0,4097@0,8192@0,16384@0,16384@16384,8192@24576";
  int calls = 25, reps = 4, rows_checked = 48, stress = 0, adv = 0, blocks_api = 0, chain_L = 64;
  // the common part of the last adversarial key: its score is about 16 x this above the others (120: more than the
  // range of fp32 in base 2, so a kernel that keeps the scale of the first key block fails)
  float adv_top = 7.5f;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--prefill") prefill_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--reps") reps = std::atoi(argv[i + 1]);
    else if (o == "--rows") rows_checked = std::atoi(argv[i + 1]);
    else if (o == "--stress") stress = std::atoi(argv[i + 1]);
    else if (o == "--adv") adv = std::atoi(argv[i + 1]);
    else if (o == "--adv-top") adv_top = std::atof(argv[i + 1]);
    else if (o == "--blocks-api") blocks_api = std::atoi(argv[i + 1]);
    else if (o == "--chain") chain_L = std::atoi(argv[i + 1]);
  }
  std::vector<std::pair<int, int>> prefills;
  std::vector<int> advs;  // adversarial keys of each case: --adv N for all cases, or 300 for a case L@pos with the suffix a
  std::stringstream ps(prefill_arg);
  for (std::string s; std::getline(ps, s, ',');) {
    prefills.push_back({std::stoi(s.substr(0, s.find('@'))), std::stoi(s.substr(s.find('@') + 1))});
    advs.push_back(adv ? adv : s.back() == 'a' ? 300 : 0);
  }
  // the numbers of the config (attn_prefill_mx_params.hpp); a qkv row is q | gate | k | v
  constexpr int QH = row::Q_HEADS, KVH = row::KV_HEADS, HD = row::HEAD_DIM;
  constexpr int QD = QH * HD, QKV = 2 * QD + 2 * KVH * HD, GATE_AT = QD, TOK = row::TOKENS;
  constexpr bool HAS_GATE = row::HAS_GATE;  // no gate: no gate buffer; the CPU reference has no sigmoid
  int kv_rows = 0;
  for (auto [L, pos] : prefills)
    kv_rows = std::max(kv_rows, row::key_blocks(pos, L) * row::BLK);
  if (chain_L > 0 && (!HAVE_CHAIN || !HAS_GATE || KVH != ATT_KV_HEADS || QD != DQ || KVH * HD != DK)) {
    std::printf("chain: skipped (it runs qk_norm_rope_mxint8 of the default, gated config)\n");
    chain_L = 0;
  }
  if (chain_L > 0)
    kv_rows = std::max(kv_rows, row::key_blocks(0, chain_L) * row::BLK);
  const int cap = kv_rows / row::BLK;  // the key blocks that an app can serve
  // Model of a call: about 1 us for 1000 (token x key) pairs. A call above 20 ms runs fewer calls (at least 3) and reps (at least 2).
  auto pairs = [](int L, int pos) { return (double)L * (pos + 0.5 * L); };
  auto long_call = [&](int L, int pos) { return pairs(L, pos) * 1e-3 > 20000; };
  auto calls_of = [&](int L, int pos) { return long_call(L, pos) ? std::min(calls, 3) : calls; };
  auto reps_of = [&](int L, int pos) { return long_call(L, pos) ? std::min(reps, 2) : reps; };
  const size_t cache_elems = (size_t)KVH * kv_rows * HD;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);

  constexpr int MXB = row::MX_ROW_BYTES, NB = HD / 32;  // an MX row: NB blocks [E][32 m]
  constexpr size_t QMB = (size_t)QD / 32 * 33;  // bytes of a q (or out) row: MX33 units
  constexpr size_t QKVB = (size_t)QKV / 32 * 33;  // bytes of an MX33 qkv row (the gate source; the dqmm mx33 y)
  const size_t mx_bytes = (size_t)KVH * kv_rows * MXB;
  xrt::bo k = xrt::ext::bo{device, mx_bytes}, v = xrt::ext::bo{device, mx_bytes};
  xrt::bo scratch = xrt::ext::bo{device, row::scratch_elems(cap) * 2};  // the V^T of the op (all cases)

  struct Prefill {
    int L, pos, blocks, adv;
    xrt::bo hdr, q, gate, out;
    std::vector<float> qf;  // the values of the MX q (the CPU reference)
    std::vector<float> gf;  // the values of the MX33 qkv rows that hold the gate (HAS_GATE)
  };
  std::vector<Prefill> pcases;
  for (size_t ci = 0; ci < prefills.size(); ++ci) {
    const auto [L, pos] = prefills[ci];
    const int adv = advs[ci];
    const int L8 = (L + TOK - 1) / TOK * TOK, blocks = row::key_blocks(pos, L);
    Prefill c{L, pos, blocks, adv, xrt::ext::bo{device, (size_t)row::HDR_WORDS * 4},
              xrt::ext::bo{device, (size_t)L8 * QMB},
              HAS_GATE ? xrt::ext::bo{device, (size_t)L8 * QKVB} : xrt::bo{},  // no gate: no buffer
              xrt::ext::bo{device, (size_t)L8 * QMB}, std::vector<float>((size_t)L8 * QD),
              std::vector<float>(HAS_GATE ? (size_t)L8 * QKV : 0)};
    std::memset(c.hdr.map<char *>(), 0, (size_t)row::HDR_WORDS * 4);
    row::pack_header(c.hdr.map<int32_t *>(), pos, L, blocks);
    {  // q: MX33 rows (the qk_norm_rope_mxint8 out); qf holds their values
      std::vector<float> x(QD);
      for (int t = 0; t < L8; ++t) {
        for (float &e : x) e = nd(gen) + (adv ? 1.0f : 0.0f);
        mxint8_ref::round_mx33(x.data(), QD, c.q.map<uint8_t *>() + t * QMB, c.qf.data() + (size_t)t * QD);
      }
    }
    for (xrt::bo *b : {&c.hdr, &c.q}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if constexpr (HAS_GATE) {
      std::vector<float> x(QKV);
      for (int t = 0; t < L8; ++t) {
        for (float &e : x) e = nd(gen);
        mxint8_ref::round_mx33(x.data(), QKV, c.gate.map<uint8_t *>() + t * QKVB, c.gf.data() + (size_t)t * QKV);
      }
      c.gate.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const std::vector<xrt::bo> args = HAS_GATE ? std::vector<xrt::bo>{c.hdr, c.q, c.gate, k, v, scratch, c.out}
                                               : std::vector<xrt::bo>{c.hdr, c.q, k, v, scratch, c.out};
    // one app a L: the key count of the call is in the header. --blocks-api 1: one app a (L, key blocks), made with
    // the block count (the form of 2026-11-11 that the engine has)
    const std::string key = blocks_api ? std::format("row_L{}_B{}", L, blocks) : std::format("row_L{}", L);
    const std::string name = std::format("pf{}@{}{}", L, pos, adv ? "a" : "");
    if (!apps.count(key)) {
      auto meta = make_meta<HAS_GATE>(blocks_api, L, blocks, kv_rows, QKV, GATE_AT);
      meta->rerun = true;
      apps[key] = npu.create_app(std::move(meta));
    }
    npu.runlist("one_" + name).add(apps.at(key), args);
    for (int i = 0; i < calls_of(L, pos); ++i)
      npu.runlist("many_" + name).add(apps.at(key), args);
    pcases.push_back(std::move(c));
  }
  // -- the chain: qk_norm_rope_mxint8(L) -> attn_prefill_mx(L) at pos 0; the cache is filled by the device only -----
  const int chain_L8 = (chain_L + TOK - 1) / TOK * TOK;
  xrt::bo c_param, c_hdr, c_qkv, c_norm, c_rope, c_q, c_out, c_k, c_v;
  std::vector<uint16_t> q_norm(HD), k_norm(HD);
  std::vector<float> chain_qkv((size_t)chain_L8 * QKV);  // the values of the MX33 qkv rows (exact in bf16)
#if HAVE_CHAIN
  if (chain_L > 0) {
    const int blocks = row::key_blocks(0, chain_L);
    c_param = xrt::ext::bo{device, 4096}, c_hdr = xrt::ext::bo{device, (size_t)row::HDR_WORDS * 4};
    c_qkv = xrt::ext::bo{device, (size_t)chain_L8 * QKVB}, c_norm = xrt::ext::bo{device, (size_t)HD * 4};
    c_rope = xrt::ext::bo{device, (size_t)kv_rows * 128}, c_q = xrt::ext::bo{device, (size_t)chain_L8 * QMB};
    c_out = xrt::ext::bo{device, (size_t)chain_L8 * QMB}, c_k = xrt::ext::bo{device, mx_bytes};
    c_v = xrt::ext::bo{device, mx_bytes};
    std::memset(c_param.map<char *>(), 0, 4096);  // pos 0
    std::memset(c_hdr.map<char *>(), 0, (size_t)row::HDR_WORDS * 4);
    row::pack_header(c_hdr.map<int32_t *>(), 0, chain_L, blocks);
    std::uniform_real_distribution<float> ud(0.8f, 1.2f);
    for (int i = 0; i < HD; ++i) {
      c_norm.map<uint16_t *>()[i] = q_norm[i] = to_bf16(ud(gen));
      c_norm.map<uint16_t *>()[HD + i] = k_norm[i] = to_bf16(ud(gen));
    }
    for (int p = 0; p < kv_rows; ++p)
      for (int j = 0; j < 32; ++j) {
        const float angle = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f) * (float)p;
        c_rope.map<uint16_t *>()[p * 64 + j] = to_bf16((float)std::cos((double)angle));
        c_rope.map<uint16_t *>()[p * 64 + 32 + j] = to_bf16((float)std::sin((double)angle));
      }
    std::memset(c_k.map<char *>(), 0, mx_bytes);
    std::memset(c_v.map<char *>(), 0, mx_bytes);
    for (int t = 0; t < chain_L8; ++t) {
      std::vector<float> x(QKV);
      for (float &e : x) e = nd(gen);
      mxint8_ref::round_mx33(x.data(), QKV, c_qkv.map<uint8_t *>() + t * QKVB, chain_qkv.data() + (size_t)t * QKV);
    }
    for (xrt::bo *b : {&c_param, &c_hdr, &c_qkv, &c_norm, &c_rope, &c_k, &c_v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto qkr = std::make_unique<qk_norm_rope_mx::metadata>(chain_L, kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0},
                                                            Bind{3, 0}, Bind{4, 0}, Bind{5, 0}, Bind{6, 0});
    auto att = make_meta<HAS_GATE>(false, chain_L, 0, kv_rows, QKV, GATE_AT);
    npu_utils::npu_runlist &chain = npu.runlist("chain");
    chain.add(npu.create_app(std::move(qkr)), {c_param, c_qkv, c_norm, c_rope, c_q, c_k, c_v});
    chain.add(npu.create_app(std::move(att)), {c_hdr, c_q, c_qkv, c_k, c_v, scratch, c_out});
  }
#endif
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  std::vector<uint16_t> kcv(cache_elems), vcv(cache_elems);  // bf16 shadow: the dequantized rows (CPU reference)
  uint16_t *kc = kcv.data(), *vc = vcv.data();
  for (Prefill &c : pcases) {
    const int rows = c.pos + c.L, L8 = (c.L + TOK - 1) / TOK * TOK;
    // the cache rows past the chunk: NaN (the kernel must not use them); the rows before: random again
    std::mt19937 g2(c.pos * 4099 + c.L);
    for (int h = 0; h < KVH; ++h)
      for (int r = 0; r < kv_rows; ++r)
        for (int d = 0; d < HD; ++d) {
          const size_t at = kv_at(kv_rows, h, r) + d;
          kc[at] = r < rows ? to_bf16(nd(g2)) : 0x7fc0;
          vc[at] = r < rows ? to_bf16(nd(g2)) : 0x7fc0;
          // adversarial keys: a common part s (the q rows have a common part 1): score about 16 s above the others
          const int adv = c.adv, ramp = r - (rows - adv);
          const float s = !adv ? 0.0f : r == rows / 2 ? 2.0f : ramp >= 0 && r < rows ? adv_top * (ramp + 1) / adv : 0.0f;
          if (s != 0.0f)
            kc[at] = to_bf16(s + 0.25f * from_bf16(kc[at]));
        }
    // quantize each row (the rows past the chunk: E = 255, random m); the shadow gets the dequantized row
    for (int pass = 0; pass < 2; ++pass) {
      uint16_t *sh = pass ? vc : kc;
      uint8_t *dev = (pass ? v : k).map<uint8_t *>();
      for (int h = 0; h < KVH; ++h)
        for (int r = 0; r < kv_rows; ++r) {
          uint8_t *o = dev + ((size_t)h * kv_rows + r) * MXB;
          if (r >= rows) {
            for (int i = 0; i < MXB; ++i) o[i] = i % 33 ? (uint8_t)g2() : 255;
            continue;
          }
          float x[HD], y[HD];
          int8_t m[HD];
          uint8_t E[NB];
          for (int d = 0; d < HD; ++d) x[d] = from_bf16(sh[kv_at(kv_rows, h, r) + d]);
          mxint8_ref::quantize(x, HD, m, E);
          mxint8_ref::pack33(m, E, HD, o);
          mxint8_ref::dequantize(m, E, HD, y);
          for (int d = 0; d < HD; ++d) {
            sh[kv_at(kv_rows, h, r) + d] = to_bf16(y[d]);
            if (from_bf16(to_bf16(y[d])) != y[d]) {
              std::printf("dequantized value not exact in bf16\n");
              return 1;
            }
          }
        }
    }
    k.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto poison = [&] {
      std::memset(c.out.map<char *>(), 0xff, (size_t)L8 * QMB);
      std::memset(scratch.map<char *>(), 0xff, row::scratch_elems(cap) * 2);
      c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      scratch.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    const std::string name = std::format("pf{}@{}{}", c.L, c.pos, c.adv ? "a" : "");
    // the tokens that the CPU checks: all when rows_checked >= L, else the first 3, the last 3, the edges of the
    // 64-row blocks of the cache and an even spread
    std::vector<int> toks;
    {
      std::set<int> s;
      if (rows_checked >= c.L)
        for (int t = 0; t < c.L; ++t) s.insert(t);
      else {
        for (int t : {0, 1, 2, c.L - 1, c.L - 2, c.L - 3}) s.insert(std::clamp(t, 0, c.L - 1));
        const int edge = 63 - (c.pos + 63) % 64;  // the token whose key row ends a 64-row block
        for (int t = edge; t < c.L && (int)s.size() < rows_checked / 2; t += 64 * 3) s.insert(t);
        for (int i = 0; (int)s.size() < rows_checked; ++i) s.insert((int)((long)c.L * (2 * i + 1) / (2 * rows_checked)));
      }
      toks.assign(s.begin(), s.end());
    }
    // the CPU: softmax(q k^T / sqrt(HD), causal) v * sigmoid(gate) in fp32, rounded to bf16
    // ref: the bf16 result. exact: the same before the bf16 rounding. modelp: exact, but with P rounded to bf16 before
    // the sums (the PV vector operand of the MMAC is bf16): the numerics model of the program.
    std::vector<float> ref(toks.size() * QH * HD), exact(ref.size()), modelp(ref.size());
    const float *qh = c.qf.data();
    const float *gh = HAS_GATE ? c.gf.data() + GATE_AT : nullptr;
#pragma omp parallel for schedule(dynamic) num_threads(CPU_THREADS)
    for (int ti = 0; ti < (int)toks.size() * QH; ++ti) {
      const int t = toks[ti / QH], h = ti % QH, g = h / (QH / KVH), n = c.pos + t + 1;
      std::vector<float> p(n), acc(HD, 0.0f), accp(HD, 0.0f);
      float mx = -1e30f;
      for (int r = 0; r < n; ++r) {
        float dot = 0;
        for (int d = 0; d < HD; ++d)
          dot += qh[((size_t)t * QH + h) * HD + d] * from_bf16(kc[kv_at(kv_rows, g, r) + d]);
        mx = std::max(mx, p[r] = dot / std::sqrt((float)HD));
      }
      double sum = 0, sump = 0;
      for (int r = 0; r < n; ++r) {
        sum += p[r] = std::exp(p[r] - mx);
        const float pb = from_bf16(to_bf16(p[r]));
        sump += pb;
        for (int d = 0; d < HD; ++d) {
          const float vd = from_bf16(vc[kv_at(kv_rows, g, r) + d]);
          acc[d] += p[r] * vd, accp[d] += pb * vd;
        }
      }
      for (int d = 0; d < HD; ++d) {
        const float sig = HAS_GATE ? 1.0f / (1.0f + std::exp(-gh[(size_t)t * QKV + h * HD + d])) : 1.0f;
        exact[(size_t)ti * HD + d] = (float)(acc[d] / sum) * sig;
        modelp[(size_t)ti * HD + d] = (float)(accp[d] / sump) * sig;
        ref[(size_t)ti * HD + d] = from_bf16(to_bf16(exact[(size_t)ti * HD + d]));
      }
    }
    // rel L2 of a against b over the checked tokens
    auto rel_l2 = [&](auto &&a, const std::vector<float> &b) {
      double num = 0, den = 0;
      for (size_t i = 0; i < b.size(); ++i) num += (a(i) - b[i]) * (a(i) - b[i]), den += (double)b[i] * b[i];
      return std::sqrt(num / den);
    };
    std::vector<float> mx_exact(exact.size());  // exact as an MX33 out holds it: the floor of the MX out
    for (size_t i = 0; i < exact.size(); i += HD)
      mxint8_ref::round_mx33(exact.data() + i, HD, nullptr, mx_exact.data() + i);
    const double floor_out = rel_l2([&](size_t i) { return (double)mx_exact[i]; }, exact);
    const double model_p = rel_l2([&](size_t i) { return (double)modelp[i]; }, exact);
    struct Result {
      bool ok;
      double rel, cosine;
      long bad;
    };
    // The MX33 out rows as fp32 (outf: [L][QD]).
    std::vector<float> outf((size_t)c.L * QD);
    auto decode = [&] {
      std::vector<int8_t> m(QD);
      std::vector<uint8_t> E(QD / 32);
      for (int t = 0; t < c.L; ++t) {
        mxint8_ref::unpack33(c.out.map<uint8_t *>() + t * QMB, QD, m.data(), E.data());
        mxint8_ref::dequantize(m.data(), E.data(), QD, outf.data() + (size_t)t * QD);
      }
    };
    // the checked tokens against the fp32 CPU result; every row of the output must be finite. Gate: the MX tolerance
    // (mxint8_ref COS_MX, L2_MX; user, 2026-11-25).
    auto check = [&] {
      c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      decode();
      Result r{};
      for (float x : outf) r.bad += !std::isfinite(x);
      double num = 0, den = 0, dot = 0, aa = 0;
      for (size_t ti = 0; ti < toks.size(); ++ti)
        for (size_t e = 0; e < (size_t)QD; ++e) {
          const double a = outf[(size_t)toks[ti] * QD + e], b = exact[ti * QD + e];
          num += (a - b) * (a - b), den += b * b, dot += a * b, aa += a * a;
        }
      r.rel = std::sqrt(num / den), r.cosine = dot / std::sqrt(aa * den);
      r.ok = r.rel <= mxint8_ref::L2_MX && r.cosine >= mxint8_ref::COS_MX && !r.bad;
      return r;
    };
    // flushed progress lines: a hang (ERT_CMD_STATE_TIMEOUT aborts the process) shows which launch it was
    std::printf("  %s (%d key blocks): cold call ...", name.c_str(), c.blocks);
    std::fflush(stdout);
    poison();
    const double cold_ms = npu.runlist("one_" + name).run_ms();
    const Result one = check();
    const int ncalls = calls_of(c.L, c.pos), nreps = reps_of(c.L, c.pos);
    std::printf(" %.2f ms rel L2 %.2e; runlist (%d calls) ...", cold_ms, one.rel, ncalls);
    std::fflush(stdout);
    npu_utils::npu_runlist &many = npu.runlist("many_" + name);
    poison();
    many.run_ms();  // untimed
    std::printf(" ok\n");
    std::fflush(stdout);
    std::vector<double> us;
    Result last{};
    for (int i = 0; i < nreps; ++i) {
      poison();
      us.push_back(many.run_ms() * 1000 / many.size());
      last = check();
    }
    std::sort(us.begin(), us.end());
    const bool ok = one.ok && last.ok;
    fails += !ok;
    std::printf("prefill_row L %4d pos %5d  rel L2 %.2e cos %.7f (cold %.2e)  nonfinite %ld  %s   %9.1f us/call (median of %d "
                "x %d calls, min %.1f max %.1f; %zu tokens checked)  %.3f ns per (token x key)",
                c.L, c.pos, last.rel, last.cosine, one.rel, last.bad, ok ? "PASS" : "FAIL", us[us.size() / 2], nreps, ncalls,
                us.front(), us.back(), toks.size(), us[us.size() / 2] * 1000 / pairs(c.L, c.pos));
    {  // FNV-1a of the whole output: before / after a kernel change that keeps the math (bit-exact check)
      std::printf("  hash %016llx", (unsigned long long)mxint8_ref::fnv64(c.out.map<uint8_t *>(), (size_t)c.L * QMB));
    }
    std::printf("\n");
    // Where the error comes from: the output against the fp32 CPU result, the floor of the bf16 output rounding, and
    // the CPU model with P rounded to bf16 (no output rounding). excess = sqrt(error^2 - floor^2).
    {
      const double e = rel_l2([&](size_t i) { return (double)outf[(size_t)toks[i / QD] * QD + i % QD]; }, exact);
      std::printf("  numerics L %d pos %d: against fp32 CPU %.2e; MX33 output floor %.2e; excess %.2e; CPU model with bf16 P "
                  "%.2e\n", c.L, c.pos, e, floor_out, std::sqrt(std::max(0.0, e * e - floor_out * floor_out)), model_p);
    }
    if (last.bad) {  // where the values that are not finite are: token group : kv head : count
      std::printf("  not finite (group:kv head:values):");
      for (int g = 0; g < (c.L + TOK - 1) / TOK; ++g)
        for (int h = 0; h < KVH; ++h) {
          long n = 0;
          for (int t = g * TOK; t < std::min(c.L, (g + 1) * TOK); ++t)
            for (int e = h * (QD / KVH); e < (h + 1) * (QD / KVH); ++e) n += !std::isfinite(outf[(size_t)t * QD + e]);
          if (n) std::printf(" %d:%d:%ld", g, h, n);
        }
      std::printf("\n");
    }
    for (int s = 0; s < stress; ++s) {
      poison();
      many.run_ms();
      const Result r = check();
      fails += !r.ok;
      std::printf("  stress %d/%d: rel L2 %.2e cos %.7f nonfinite %ld %s\n", s + 1, stress, r.rel, r.cosine, r.bad,
                  r.ok ? "ok" : "FAIL");
    }
  }

  if (chain_L > 0) {
    std::memset(c_out.map<char *>(), 0xff, (size_t)chain_L8 * QMB);
    c_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const double ms = npu.runlist("chain").run_ms();
    c_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    // the CPU: q and k of each row (norm, rope), the MX rounding of q (MX33) and of K / V (each 32-block, as the
    // device stores them; exact in bf16), the attention of each row
    std::vector<uint16_t> qkv((size_t)chain_L * QKV), qr((size_t)chain_L * DQ), kr((size_t)chain_L * DK);
    std::vector<uint16_t> vr((size_t)chain_L * DV), ref((size_t)chain_L * DQ);
    std::vector<int> pos(chain_L);
    for (int r = 0; r < chain_L; ++r) {
      pos[r] = r;
      for (int e = 0; e < QKV; ++e) qkv[(size_t)r * QKV + e] = to_bf16(chain_qkv[(size_t)r * QKV + e]);
      std::memcpy(&vr[(size_t)r * DV], &qkv[(size_t)r * QKV + qwen3_5_spec::attn_v_at], DV * 2);
    }
    cpux::qk_norm_rope(qkv.data(), q_norm.data(), k_norm.data(), pos.data(), chain_L, qr.data(), kr.data());
    auto round_rows = [](uint16_t *a, size_t n) {
      std::vector<float> x(n), y(n);
      for (size_t i = 0; i < n; ++i) x[i] = from_bf16(a[i]);
      mxint8_ref::round_mx33(x.data(), n, nullptr, y.data());
      for (size_t i = 0; i < n; ++i) a[i] = to_bf16(y[i]);
    };
    round_rows(qr.data(), qr.size());
    round_rows(kr.data(), kr.size());
    round_rows(vr.data(), vr.size());
    cpux::attention(qr.data(), qkv.data() + GATE_AT, QKV, kr.data(), vr.data(), chain_L, 0, ref.data());
    std::vector<float> reff((size_t)chain_L * DQ), got((size_t)chain_L * DQ);
    for (size_t e = 0; e < reff.size(); ++e) reff[e] = from_bf16(ref[e]);
    {
      std::vector<int8_t> m(QD);
      std::vector<uint8_t> E(QD / 32);
      for (int t = 0; t < chain_L; ++t) {
        mxint8_ref::unpack33(c_out.map<uint8_t *>() + t * QMB, QD, m.data(), E.data());
        mxint8_ref::dequantize(m.data(), E.data(), QD, got.data() + (size_t)t * QD);
      }
    }
    const mxint8_ref::Score s = mxint8_ref::score(reff.data(), got.data(), got.size());
    const bool ok = s.rel_l2 <= mxint8_ref::L2_MX && s.cos >= mxint8_ref::COS_MX && !s.nonfinite;
    fails += !ok;
    std::printf("chain: qk_norm_rope_mxint8 -> attn_prefill_mx, L %d at pos 0: rel L2 %.2e cos %.7f  nonfinite %zu  %s   "
                "%.1f us (one cold run of both)\n",
                chain_L, s.rel_l2, s.cos, s.nonfinite, ok ? "PASS" : "FAIL", ms * 1000);
  }
  return fails ? 1 : 0;
}
