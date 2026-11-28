//===- test_attn_fused_mxint8.cpp - attn_fused_mx against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Program attn_fused_mx (MXINT8 KV cache) on the NPU against the CPU reference, for each position. The build has the flags of its
// config (HAS_QK_NORM, HAS_GATE: attn_fused_mx_params.hpp), so one build tests one combination: make test_flags
// builds and runs the four. The cache: random bf16 rows, quantized (common/mxint8_ref.hpp). The reference:
//   HAS_QK_NORM: cpux::qk_norm_rope; else the rope row of the token on q and k as they are.
//   HAS_GATE:    cpux::attention with the gate of the qkv row; else with a gate of +40 (sigmoid = 1 in bf16).
//   cpux::attention gets the dequantized cache rows (row pos: the reference k and v, quantized)
//   and q quantized as on the device (MX, dequantized).
// Checks: the cache row at pos (k: MX-aware, see k_block_ok; v: bytes exact); the row after
// pos (untouched); out against the reference (rel L2 < 1e-2); out has no NaN or inf. "bf16 rel" is out against
// the reference on the bf16 rows before the quantization (the quality of the MXINT8 cache, not checked). Timing: runlists of N warm calls (reset and state
// load, no PM write), REPS times; the cache rows from pos on and out are poisoned before each run, and the
// last timed run is checked. The line ends with an FNV-1a hash of out | k rows | v rows (bits).
//
//   test_attn_fused.exe --package DIR [--pos p[:off],..] [--calls N] [--reps R] [--max-l N] [--rerun 0|1] [--chain P]
//
// Chain (--chain P, default 1; 0: none; only with the default config): one runlist qk_norm_rope_mxint8(P rows at
// pos 0) -> attn_fused_mx(pos P), as the engine runs decode after a prefill. The qk_norm_rope_mxint8 rows against
// cpux (k: k_block_ok, v: exact), then the case pos P runs on these device rows and the chain out must equal it.
//
//===----------------------------------------------------------------------===//

#include "attn_fused_mxint8_seq.hpp"
#include "cpu_ref.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen_model.hpp"
#if __has_include("qk_norm_rope_mxint8_seq.hpp") && __has_include("qk_norm_rope_mx_params.hpp")
#include "qk_norm_rope_mxint8_seq.hpp"
#define HAVE_CHAIN 1
#else
#define HAVE_CHAIN 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>

using cpux::from_bf16;
using cpux::to_bf16;
using attn_fused_mx::GROUP;
using attn_fused_mx::HAS_GATE;
using attn_fused_mx::HAS_QK_NORM;
using attn_fused_mx::KV_HEADS;
using attn_fused_mx::Q_HEADS;

// The qkv row and out of the op: q | gate (HAS_GATE) | k | v
constexpr int Q_LEN = Q_HEADS * HEAD_DIM;
constexpr int K_AT = (HAS_GATE ? 2 : 1) * Q_LEN, V_AT = K_AT + KV_HEADS * HEAD_DIM;
constexpr int QKV_LEN = V_AT + KV_HEADS * HEAD_DIM;
static_assert(QKV_LEN == 2 * attn_fused_mx::QKV_WORDS, "the qkv row of the header");
#if HAVE_CHAIN // the chain needs the qkv row and the cache rows of qk_norm_rope_mxint8 (the default, gated config)
constexpr bool CHAIN_OK = HAS_QK_NORM && qk_norm_rope_mx::ROW == QKV_LEN && qk_norm_rope_mx::K_AT == K_AT &&
                          qk_norm_rope_mx::V_AT == V_AT && qk_norm_rope_mx::KV_HEADS == KV_HEADS &&
                          qk_norm_rope_mx::MX_ROW_BYTES == attn_fused_mx::MX_ROW_BYTES;
#else
constexpr bool CHAIN_OK = false;
#endif
// cpux: ATT_KV_HEADS kv heads of SPEC_GROUP q heads (SPEC_Q q head slots). The test calls it for each ATT_KV_HEADS
// kv heads of the package; slot j of kv head s takes the package's q head s GROUP + j % GROUP (repeated to fill)
constexpr int SPEC_GROUP = qwen3_5_spec::q_per_kv, SPEC_Q = qwen3_5_spec::num_attention_heads;
constexpr int POISON_ROWS = 130; // rows from pos on that the test poisons and puts back
constexpr int ROPE_LEN = attn_fused_mx::ROPE_DIM; // bf16 of a rope row
constexpr int MXROW = attn_fused_mx::MX_ROW_BYTES; // bytes of an MX cache row
constexpr uint8_t POISON = 0xff;                      // E = 255: NaN

// A bf16 row (HEAD_DIM) -> MX cache row (MXROW)
static void quant_row(const uint16_t *x, uint8_t *row) {
  float f[HEAD_DIM];
  int8_t m[HEAD_DIM];
  uint8_t e[HEAD_DIM / 32];
  for (int i = 0; i < HEAD_DIM; ++i) f[i] = from_bf16(x[i]);
  mxint8_ref::quantize(f, HEAD_DIM, m, e);
  mxint8_ref::pack33(m, e, HEAD_DIM, row);
}
// An MX cache row -> bf16 (exact: 7-bit m)
static void dequant_row(const uint8_t *row, uint16_t *x) {
  int8_t m[HEAD_DIM];
  uint8_t e[HEAD_DIM / 32];
  float f[HEAD_DIM];
  for (int b = 0; b < HEAD_DIM / 32; ++b) {
    e[b] = row[b * 33];
    std::memcpy(m + b * 32, row + b * 33 + 1, 32);
  }
  mxint8_ref::dequantize(m, e, HEAD_DIM, f);
  for (int i = 0; i < HEAD_DIM; ++i) x[i] = to_bf16(f[i]);
}
// k block check: the device k (own bf16 rmsnorm + rope) differs from cpux by bf16 ulps, so MX rounding can move an
// int8 by 1 or E by 1. Pass: E equal and each int8 within 1; or E differs by 1 and each value within 1 step of the larger E.
static bool k_block_ok(const uint8_t *a, const uint8_t *b) {
  const int ea = a[0], eb = b[0];
  if (ea == 255 || eb == 255 || std::abs(ea - eb) > 1) return false;
  const double step = std::ldexp(1.0, std::max(ea, eb) - 133);
  for (int i = 1; i <= 32; ++i) {
    const int ma = (int8_t)a[i], mb = (int8_t)b[i];
    if (ea == eb ? std::abs(ma - mb) > 1
                 : std::fabs(ma * std::ldexp(1.0, ea - 133) - mb * std::ldexp(1.0, eb - 133)) > step)
      return false;
  }
  return true;
}
static_assert(attn_fused_mx::HEAD_DIM == HEAD_DIM && attn_fused_mx::ROPE_DIM == qwen3_5_spec::rope_dim &&
                  Q_HEADS <= SPEC_Q && KV_HEADS % ATT_KV_HEADS == 0 &&
                  SPEC_GROUP % GROUP == 0,
              "the cpux reference cannot take these heads");

int main(int argc, char **argv) {
  std::string package, pos_arg = "0,1,31,32,63,64,127,128,255,256,319,320,383,1000,2559,2560,3000,4223,500:-300,100:400";
  int calls = 100, reps = 5, max_l = 4096, rerun = 0, chain = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--pos") pos_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--reps") reps = std::atoi(argv[i + 1]);
    else if (o == "--max-l") max_l = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--chain") chain = std::atoi(argv[i + 1]);
  }
  std::vector<std::pair<int, int>> positions; // cache row, rope offset
  std::stringstream ss(pos_arg);
  for (std::string s; std::getline(ss, s, ',');)
    positions.push_back({std::stoi(s), s.find(':') == std::string::npos ? 0 : std::stoi(s.substr(s.find(':') + 1))});
  if (chain > 0 && !CHAIN_OK) {
    std::printf("chain: skipped (it runs qk_norm_rope_mxint8 of the default, gated config)\n");
    chain = 0;
  }
  if (chain > 0) positions.insert(positions.begin(), {chain, 0}); // the case of the chain: first
  const int kv_rows = kv_cache_rows(max_l);
  const size_t cache_elems = (size_t)KV_HEADS * kv_rows * HEAD_DIM;
  for (auto [pos, off] : positions)
    if (pos < 0 || pos + attn_fused_mx::BLK > kv_rows || pos + off < 0 || pos + off >= kv_rows) {
      std::fprintf(stderr, "pos %d:%d does not fit kv_rows %d (--max-l)\n", pos, off, kv_rows);
      return 2;
    }
  std::printf("attn_fused_mx: HAS_QK_NORM %d  HAS_GATE %d  (qkv row %d bf16)\n", (int)HAS_QK_NORM, (int)HAS_GATE,
              QKV_LEN);

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  xrt::bo qkv = xrt::ext::bo{device, (size_t)QKV_LEN * 2}, norm = xrt::ext::bo{device, 1024};
  xrt::bo rope = xrt::ext::bo{device, (size_t)kv_rows * 128}; // the host's rope table (the device gets one row)
  const size_t cache_bytes = cache_elems / HEAD_DIM * MXROW;
  xrt::bo k = xrt::ext::bo{device, cache_bytes}, v = xrt::ext::bo{device, cache_bytes};
  std::vector<uint16_t> q_norm(256), k_norm(256);
  for (int i = 0; i < 256; ++i) {
    norm.map<uint16_t *>()[i] = q_norm[i] = to_bf16(ud(gen));
    norm.map<uint16_t *>()[256 + i] = k_norm[i] = to_bf16(ud(gen));
  }
  for (int i = 0; i < QKV_LEN; ++i) qkv.map<uint16_t *>()[i] = to_bf16(nd(gen));
  for (int p = 0; p < kv_rows; ++p)
    for (int j = 0; j < 32; ++j) {
      const float angle = 1.0f / std::pow(qwen3_5_spec::rope_theta, (float)(2 * j) / 64.0f) * (float)p;
      rope.map<uint16_t *>()[p * 64 + j] = to_bf16((float)std::cos((double)angle));
      rope.map<uint16_t *>()[p * 64 + 32 + j] = to_bf16((float)std::sin((double)angle));
    }
  // kb, vb: the bf16 rows; kc, vc: the MX cache; kd, vd: the cache dequantized (bf16)
  std::vector<uint16_t> kb(cache_elems), vb(cache_elems), kd(cache_elems), vd(cache_elems);
  uint8_t *kc = k.map<uint8_t *>(), *vc = v.map<uint8_t *>();
  for (size_t i = 0; i < cache_elems; ++i) {
    kb[i] = to_bf16(nd(gen));
    vb[i] = to_bf16(nd(gen));
  }
  auto row_at = [&](int h, int r) { return ((size_t)h * kv_rows + r) * MXROW; };
  for (int h = 0; h < KV_HEADS; ++h)
    for (int r = 0; r < kv_rows; ++r) {
      quant_row(&kb[kv_at(kv_rows, h, r)], kc + row_at(h, r));
      quant_row(&vb[kv_at(kv_rows, h, r)], vc + row_at(h, r));
      dequant_row(kc + row_at(h, r), &kd[kv_at(kv_rows, h, r)]);
      dequant_row(vc + row_at(h, r), &vd[kv_at(kv_rows, h, r)]);
    }
  for (xrt::bo *b : {&qkv, &norm, &rope}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto meta = std::make_unique<attn_fused_mx::metadata>(kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                        Bind{4, 0}, Bind{5, 0});
  meta->rerun = rerun != 0; // --rerun 1 faults (UC_CRITICAL_ERROR): the DMA chains run one time a call
  npu_utils::npu_app app = npu.create_app(std::move(meta));
  struct Case {
    int pos, off;
    xrt::bo param, out;
    std::string name;
    bool chain = false;
  };
  std::vector<uint16_t> c_qkv_bf; // the chain qkv rows (MX36-rounded) as bf16
  xrt::bo c_param, c_qkv, c_q, c_out; // the chain: qk_norm_rope_mxint8 param, P qkv rows, q out; attn_fused out
  std::vector<Case> cases;
  for (auto [pos, off] : positions) {
    Case c{pos, off, xrt::ext::bo{device, 4096}, xrt::ext::bo{device, (size_t)Q_LEN * 2}, ""};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[attn_fused_mx::PARAM_IDX_POS] = pos;
    c.param.map<int32_t *>()[attn_fused_mx::PARAM_IDX_ROPE_OFFSET] = off;
    // the host's part: the rope row of the token behind the param
    std::memcpy(c.param.map<int32_t *>() + attn_fused_mx::PARAM_IDX_ROPE,
                rope.map<uint16_t *>() + (size_t)(pos + off) * ROPE_LEN, ROPE_LEN * 2);
    c.param.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.name = std::format("pos{}:{}", pos, off);
#if HAVE_CHAIN
    if (cases.empty() && chain > 0) {
      c.chain = true, c.name = "chain_" + c.name;
      c_param = xrt::ext::bo{device, 4096}, c_out = xrt::ext::bo{device, (size_t)Q_LEN * 2};
      c_qkv = xrt::ext::bo{device, (size_t)chain * qk_norm_rope_mx::QKV_ROW_WORDS * 4};
      c_q = xrt::ext::bo{device, (size_t)chain * qk_norm_rope_mx::QM_ROW_BYTES};
      std::memset(c_param.map<char *>(), 0, 4096); // pos 0, rope offset 0
      std::mt19937 g3(11);
      { // qk_norm_rope_mxint8 takes MX36 qkv (2026-11-27); the check uses the rounded values as bf16
        std::vector<float> f((size_t)chain * QKV_LEN), y(f.size());
        for (float &e : f) e = nd(g3);
        mxint8_ref::round_mx36(f.data(), f.size(), c_qkv.map<uint8_t *>(), y.data());
        c_qkv_bf.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) c_qkv_bf[i] = to_bf16(y[i]);
      }
      for (xrt::bo *b : {&c_param, &c_qkv}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      auto qkr = std::make_unique<qk_norm_rope_mx::metadata>(chain, kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0},
                                                              Bind{3, 0}, Bind{4, 0}, Bind{5, 0}, Bind{6, 0});
      npu_utils::npu_runlist &rl = npu.runlist("chain");
      rl.add(npu.create_app(std::move(qkr)), {c_param, c_qkv, norm, rope, c_q, k, v});
      rl.add(app, {c.param, qkv, norm, k, v, c_out});
    }
#endif
    npu.runlist("one_" + c.name).add(app, {c.param, qkv, norm, k, v, c.out});
    for (int i = 0; i < calls; ++i) npu.runlist("many_" + c.name).add(app, {c.param, qkv, norm, k, v, c.out});
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const int rope_pos = c.pos + c.off, rows = c.pos + 1;
    bool chain_ok = true;
    if (c.chain) { // rows 0..P-1 by qk_norm_rope_mxint8, then row P and out by attn_fused_mx; row P is put back
      std::vector<uint8_t> row_k((size_t)KV_HEADS * MXROW), row_v(row_k.size()), mxr(MXROW);
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memcpy(&row_k[h * MXROW], kc + row_at(h, c.pos), MXROW);
        std::memcpy(&row_v[h * MXROW], vc + row_at(h, c.pos), MXROW);
        std::memset(kc + row_at(h, 0), POISON, (size_t)c.pos * MXROW);
        std::memset(vc + row_at(h, 0), POISON, (size_t)c.pos * MXROW);
      }
      std::memset(c_out.map<char *>(), 0xff, (size_t)Q_LEN * 2);
      for (xrt::bo *b : {&k, &v, &c_out}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist("chain").run_ms();
      for (xrt::bo *b : {&k, &v, &c_out}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      long kbad = 0, vbad = 0;
      for (int r = 0; r < c.pos; ++r) {
        const uint16_t *xr = c_qkv_bf.data() + (size_t)r * QKV_LEN;
        for (int p = 0; p < KV_HEADS / ATT_KV_HEADS; ++p) {
          std::vector<uint16_t> row(ATT_QKV, 0), kp(DK), qo(std::max(Q_LEN, DQ));
          std::copy(xr, xr + Q_LEN, row.begin());
          std::copy(xr + K_AT + p * DK, xr + K_AT + (p + 1) * DK, row.begin() + qwen3_5_spec::attn_k_at);
          cpux::qk_norm_rope(row.data(), q_norm.data(), k_norm.data(), &r, 1, qo.data(), kp.data());
          for (int s = 0; s < ATT_KV_HEADS; ++s) {
            const int h = p * ATT_KV_HEADS + s;
            const size_t at = kv_at(kv_rows, h, r);
            quant_row(&kp[s * HEAD_DIM], mxr.data());
            for (int b = 0; b < MXROW / 33; ++b) kbad += !k_block_ok(kc + row_at(h, r) + b * 33, &mxr[b * 33]);
            quant_row(xr + V_AT + h * HEAD_DIM, mxr.data());
            vbad += std::memcmp(vc + row_at(h, r), mxr.data(), MXROW) != 0;
            dequant_row(kc + row_at(h, r), &kd[at]); // the reference of the case uses the device rows
            dequant_row(vc + row_at(h, r), &vd[at]);
            std::copy(&kd[at], &kd[at] + HEAD_DIM, &kb[at]);
            std::copy(&vd[at], &vd[at] + HEAD_DIM, &vb[at]);
          }
        }
      }
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memcpy(kc + row_at(h, c.pos), &row_k[h * MXROW], MXROW);
        std::memcpy(vc + row_at(h, c.pos), &row_v[h * MXROW], MXROW);
      }
      chain_ok = !kbad && !vbad;
      std::printf("chain: qk_norm_rope_mxint8 (L %d at pos 0) -> attn_fused_mx (pos %d): k blocks bad %ld  v rows bad %ld"
                  "  %s\n", c.pos, c.pos, kbad, vbad, chain_ok ? "PASS" : "FAIL");
    }
    const uint16_t *rope_row = rope.map<uint16_t *>() + (size_t)rope_pos * ROPE_LEN;
    // Rope only (no norm): rotate-half on dims 0..ROPE_LEN-1 of one head, the rest as it is; bf16 cos / sin.
    auto rope_head = [&](const uint16_t *src, uint16_t *dst) {
      for (int i = 0; i < ROPE_LEN / 2; ++i) {
        const float cs = from_bf16(rope_row[i]), sn = from_bf16(rope_row[ROPE_LEN / 2 + i]);
        const float a = from_bf16(src[i]), b = from_bf16(src[ROPE_LEN / 2 + i]);
        dst[i] = to_bf16(a * cs - b * sn);
        dst[ROPE_LEN / 2 + i] = to_bf16(b * cs + a * sn);
      }
      std::copy(src + ROPE_LEN, src + HEAD_DIM, dst + ROPE_LEN);
    };
    // The CPU reference, from the cache rows 0..pos-1 (the test never changes them)
    const uint16_t *x = qkv.map<uint16_t *>();
    std::vector<uint16_t> q_ref(std::max(Q_LEN, DQ)), k_ref((size_t)KV_HEADS * HEAD_DIM), ref(Q_LEN), ref_bf(Q_LEN);
    // the new rows at pos as the device must write them (MX) and dequantized
    std::vector<uint8_t> k_mx((size_t)KV_HEADS * MXROW), v_mx((size_t)KV_HEADS * MXROW);
    std::vector<uint16_t> k_dq((size_t)KV_HEADS * HEAD_DIM), v_dq((size_t)KV_HEADS * HEAD_DIM);
    for (int p = 0; p < KV_HEADS / ATT_KV_HEADS; ++p) {
      std::vector<uint16_t> row(ATT_QKV, 0), kp(DK), qs(DQ), gs(DQ), os(DQ);
      if constexpr (HAS_QK_NORM) {
        std::copy(x, x + Q_LEN, row.begin());
        std::copy(x + K_AT + p * DK, x + K_AT + (p + 1) * DK, row.begin() + qwen3_5_spec::attn_k_at);
        cpux::qk_norm_rope(row.data(), q_norm.data(), k_norm.data(), &rope_pos, 1, q_ref.data(), kp.data());
      } else {
        for (int h = 0; h < Q_HEADS; ++h) rope_head(x + h * HEAD_DIM, &q_ref[h * HEAD_DIM]);
        for (int s = 0; s < ATT_KV_HEADS; ++s) rope_head(x + K_AT + p * DK + s * HEAD_DIM, &kp[s * HEAD_DIM]);
      }
      std::copy(kp.begin(), kp.end(), k_ref.begin() + p * DK);
      for (int s = 0; s < ATT_KV_HEADS; ++s) {
        const int h = p * ATT_KV_HEADS + s;
        quant_row(&k_ref[h * 256], &k_mx[h * MXROW]);
        quant_row(x + V_AT + h * 256, &v_mx[h * MXROW]);
        dequant_row(&k_mx[h * MXROW], &k_dq[h * 256]);
        dequant_row(&v_mx[h * MXROW], &v_dq[h * 256]);
      }
      for (int j = 0; j < SPEC_Q; ++j) {
        const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
        std::copy(&q_ref[h * HEAD_DIM], &q_ref[(h + 1) * HEAD_DIM], &qs[j * HEAD_DIM]);
        if constexpr (HAS_GATE)
          std::copy(x + Q_LEN + h * HEAD_DIM, x + Q_LEN + (h + 1) * HEAD_DIM, &gs[j * HEAD_DIM]);
        else
          std::fill(&gs[j * HEAD_DIM], &gs[(j + 1) * HEAD_DIM], to_bf16(40.0f)); // sigmoid(40) = 1
      }
      std::vector<uint16_t> kr((size_t)rows * DK), vr((size_t)rows * DV), qd(DQ);
      std::vector<uint8_t> qrow(MXROW);
      for (int j = 0; j < SPEC_Q; ++j) { // q as the device uses it (MX, dequantized)
        quant_row(&qs[j * HEAD_DIM], qrow.data());
        dequant_row(qrow.data(), &qd[j * HEAD_DIM]);
      }
      for (int mx = 0; mx < 2; ++mx) { // 1: the MX cache (dequantized), 0: the bf16 rows
        for (int r = 0; r < rows; ++r)
          for (int s = 0; s < ATT_KV_HEADS; ++s)
            for (int d = 0; d < 256; ++d) {
              const int h = p * ATT_KV_HEADS + s;
              const size_t at = kv_at(kv_rows, h, r) + d;
              kr[(size_t)r * DK + s * 256 + d] =
                  r < c.pos ? (mx ? kd[at] : kb[at]) : (mx ? k_dq[h * 256 + d] : k_ref[h * 256 + d]);
              vr[(size_t)r * DV + s * 256 + d] =
                  r < c.pos ? (mx ? vd[at] : vb[at]) : (mx ? v_dq[h * 256 + d] : x[V_AT + h * 256 + d]);
            }
        cpux::attention(mx ? qd.data() : qs.data(), gs.data(), DQ, kr.data(), vr.data(), 1, c.pos, os.data());
        for (int j = 0; j < SPEC_Q; ++j)
          if (j % SPEC_GROUP < GROUP) {
            const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
            std::copy(&os[j * HEAD_DIM], &os[(j + 1) * HEAD_DIM], &(mx ? ref : ref_bf)[h * HEAD_DIM]);
          }
      }
    }

    // The rows from pos on: the NPU writes row pos, the rest must be masked or untouched
    std::vector<uint8_t> keep_k((size_t)KV_HEADS * POISON_ROWS * MXROW), keep_v(keep_k.size());
    const int n_rows = std::min(kv_rows, c.pos + POISON_ROWS) - c.pos;
    for (int h = 0; h < KV_HEADS; ++h) {
      const size_t i = (size_t)h * POISON_ROWS * MXROW;
      std::memcpy(&keep_k[i], kc + row_at(h, c.pos), (size_t)n_rows * MXROW);
      std::memcpy(&keep_v[i], vc + row_at(h, c.pos), (size_t)n_rows * MXROW);
    }
    auto poison = [&] {
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memset(kc + row_at(h, c.pos), POISON, (size_t)n_rows * MXROW);
        std::memset(vc + row_at(h, c.pos), POISON, (size_t)n_rows * MXROW);
      }
      k.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      std::memset(c.out.map<char *>(), 0xff, (size_t)Q_LEN * 2);
      c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    // out, the cache row pos and the row after it against the reference; `bits`: out | k rows | v rows at pos
    struct Result {
      bool ok;
      double rel, cosine, krel, rel_bf;
      long v_bad, beyond, k_bad;
      int bad;
      std::vector<uint16_t> bits;
    };
    auto check = [&] {
      c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      k.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      v.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      Result r{};
      double kn = 0, kdn = 0, num = 0, den = 0, dot = 0, aa = 0, nbf = 0, dbf = 0;
      const uint16_t *out = c.out.map<uint16_t *>();
      r.bits.assign(out, out + Q_LEN);
      for (int h = 0; h < KV_HEADS; ++h) {
        uint16_t kdev[HEAD_DIM];
        dequant_row(kc + row_at(h, c.pos), kdev);
        for (int d = 0; d < 256; ++d) {
          const double a = from_bf16(kdev[d]), b = from_bf16(k_dq[h * 256 + d]);
          kn += (a - b) * (a - b), kdn += b * b;
        }
        for (int b = 0; b < MXROW / 33; ++b)
          r.k_bad += !k_block_ok(kc + row_at(h, c.pos) + b * 33, &k_mx[h * MXROW + b * 33]);
        for (int i = 0; i < MXROW; ++i) {
          r.v_bad += vc[row_at(h, c.pos) + i] != v_mx[h * MXROW + i];
          r.bits.push_back(kc[row_at(h, c.pos) + i]);
          r.bits.push_back(vc[row_at(h, c.pos) + i]);
        }
        if (c.pos + 1 < kv_rows) // the row after pos stays as it was (poison here)
          for (int i = 0; i < MXROW; ++i)
            r.beyond += (kc[row_at(h, c.pos + 1) + i] != POISON) + (vc[row_at(h, c.pos + 1) + i] != POISON);
      }
      for (int i = 0; i < Q_LEN; ++i) {
        const double a = from_bf16(out[i]), b = from_bf16(ref[i]);
        r.bad += !std::isfinite(a);
        num += (a - b) * (a - b), den += b * b, dot += a * b, aa += a * a;
        const double bb = from_bf16(ref_bf[i]);
        nbf += (a - bb) * (a - bb), dbf += bb * bb;
      }
      r.rel = std::sqrt(num / den), r.krel = std::sqrt(kn / kdn), r.cosine = dot / std::sqrt(aa * den);
      r.rel_bf = std::sqrt(nbf / dbf);
      r.ok = r.rel < 1e-2 && !r.k_bad && !r.bad && !r.v_bad && !r.beyond;
      return r;
    };

    poison();
    npu.runlist("one_" + c.name).run_ms();
    const Result one = check();
    if (c.chain) { // the chain out = the out of attn_fused alone on the same rows
      const bool same_out = std::memcmp(c_out.map<char *>(), c.out.map<char *>(), (size_t)Q_LEN * 2) == 0;
      std::printf("chain: out == the out of attn_fused_mx alone: %d  %s\n", (int)same_out, same_out ? "PASS" : "FAIL");
      chain_ok = chain_ok && same_out;
    }
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.name);
    poison();
    many.run_ms(); // untimed
    std::vector<double> us;
    Result last{};
    for (int i = 0; i < reps; ++i) {
      poison();
      us.push_back(many.run_ms() * 1000 / many.size());
      last = check();
    }
    std::sort(us.begin(), us.end());
    const bool same = one.bits == last.bits; // a single call and a runlist of calls give the same bits
    const bool ok = one.ok && last.ok && same && chain_ok;
    fails += !ok;
    uint32_t hash = 2166136261u; // FNV-1a of out | rows
    for (uint16_t b : last.bits) hash = (hash ^ b) * 16777619u;
    std::printf("pos %5d rope %+5d  out rel L2 %.2e cos %.7f  bf16 rel %.2e  k row rel %.2e  k bad %ld  v bad %ld  beyond %ld  nonfinite %d  "
                "one == runlist %d  %s   %7.1f us/call (%s, median of %d x %d calls; min %.1f max %.1f)  "
                "bits %08x\n",
                c.pos, c.off, last.rel, last.cosine, last.rel_bf, last.krel, last.k_bad, last.v_bad, last.beyond, last.bad, (int)same,
                ok ? "PASS" : "FAIL", us[us.size() / 2], rerun ? "1 cold + reruns" : "warm", reps, calls, us.front(), us.back(), hash);
    std::fflush(stdout);
    for (int h = 0; h < KV_HEADS; ++h) { // put the rows back for the next case
      const size_t i = (size_t)h * POISON_ROWS * MXROW;
      std::memcpy(kc + row_at(h, c.pos), &keep_k[i], (size_t)n_rows * MXROW);
      std::memcpy(vc + row_at(h, c.pos), &keep_v[i], (size_t)n_rows * MXROW);
    }
  }
  std::printf("attn_fused_mx HAS_QK_NORM %d HAS_GATE %d: %s\n", (int)HAS_QK_NORM, (int)HAS_GATE,
              fails ? "FAIL" : "ALL PASS");
  return fails ? 1 : 0;
}
