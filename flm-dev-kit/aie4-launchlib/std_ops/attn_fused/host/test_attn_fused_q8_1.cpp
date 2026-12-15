//===- test_attn_fused_q8_1.cpp - attn_fused_q8 against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "attn_fused_q8_1_seq.hpp"
#include "cpu_ref.hpp"
#include "q8_1_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"
#if __has_include("qk_norm_rope_q8_1_seq.hpp") && __has_include("qk_norm_rope_q8_params.hpp")
#include "qk_norm_rope_q8_1_seq.hpp"
#define HAVE_CHAIN 1
#else
#define HAVE_CHAIN 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

using cpux::from_bf16;
using cpux::to_bf16;
using attn_fused_q8::GROUP;
using attn_fused_q8::HAS_GATE;
using attn_fused_q8::HAS_QK_NORM;
using attn_fused_q8::KV_HEADS;
using attn_fused_q8::Q_HEADS;

constexpr int Q_LEN = Q_HEADS * HEAD_DIM;
constexpr int K_AT = (HAS_GATE ? 2 : 1) * Q_LEN, V_AT = K_AT + KV_HEADS * HEAD_DIM;
constexpr int QKV_LEN = V_AT + KV_HEADS * HEAD_DIM;
static_assert(QKV_LEN == 2 * attn_fused_q8::QKV_WORDS);
#if HAVE_CHAIN
constexpr bool CHAIN_OK = HAS_QK_NORM && qk_norm_rope_q8::ROW == QKV_LEN && qk_norm_rope_q8::K_AT == K_AT &&
                          qk_norm_rope_q8::V_AT == V_AT && qk_norm_rope_q8::KV_HEADS == KV_HEADS &&
                          qk_norm_rope_q8::Q8_ROW_BYTES == attn_fused_q8::Q8_ROW_BYTES;
#else
constexpr bool CHAIN_OK = false;
#endif
constexpr int SPEC_GROUP = qwen3_5_spec::q_per_kv, SPEC_Q = qwen3_5_spec::num_attention_heads;
constexpr int POISON_ROWS = 130;
constexpr int ROPE_LEN = attn_fused_q8::ROPE_DIM;
constexpr int Q8ROW = attn_fused_q8::Q8_ROW_BYTES;
constexpr uint8_t POISON = 0xff;

static void quant_row(const uint16_t *x, uint8_t *row) {
  float f[HEAD_DIM];
  for (int i = 0; i < HEAD_DIM; ++i) f[i] = from_bf16(x[i]);
  q8_1_ref::round_q8_1(f, HEAD_DIM, row, nullptr);
}

static void dequant_row(const uint8_t *row, uint16_t *x) {
  float f[HEAD_DIM];
  q8_1_ref::unpack_to_fp32(row, HEAD_DIM, f);
  for (int i = 0; i < HEAD_DIM; ++i) x[i] = to_bf16(f[i]);
}

static bool row_close(const uint8_t *got, const uint8_t *ref) {
  float fg[HEAD_DIM], fr[HEAD_DIM];
  q8_1_ref::unpack_to_fp32(got, HEAD_DIM, fg);
  q8_1_ref::unpack_to_fp32(ref, HEAD_DIM, fr);
  auto sc = q8_1_ref::score(fr, fg, HEAD_DIM);
  return sc.nonfinite == 0 && sc.cos >= 0.999 && sc.rel_l2 <= 2.5e-2;
}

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
  std::vector<std::pair<int, int>> positions;
  std::stringstream ss(pos_arg);
  for (std::string s; std::getline(ss, s, ',');)
    positions.push_back({std::stoi(s), s.find(':') == std::string::npos ? 0 : std::stoi(s.substr(s.find(':') + 1))});
  if (chain > 0 && !CHAIN_OK) {
    std::printf("chain: skipped\n");
    chain = 0;
  }
  if (chain > 0) positions.insert(positions.begin(), {chain, 0});
  const int kv_rows = kv_cache_rows(max_l);
  const size_t cache_elems = (size_t)KV_HEADS * kv_rows * HEAD_DIM;
  std::printf("attn_fused_q8: HAS_QK_NORM %d  HAS_GATE %d  (qkv row %d bf16)\n", (int)HAS_QK_NORM, (int)HAS_GATE,
              QKV_LEN);

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  xrt::bo qkv = xrt::ext::bo{device, (size_t)QKV_LEN * 2}, norm = xrt::ext::bo{device, 1024};
  xrt::bo rope = xrt::ext::bo{device, (size_t)kv_rows * 128};
  const size_t cache_bytes = cache_elems / HEAD_DIM * Q8ROW;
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
  std::vector<uint16_t> kb(cache_elems), vb(cache_elems), kd(cache_elems), vd(cache_elems);
  uint8_t *kc = k.map<uint8_t *>(), *vc = v.map<uint8_t *>();
  for (size_t i = 0; i < cache_elems; ++i) {
    kb[i] = to_bf16(nd(gen));
    vb[i] = to_bf16(nd(gen));
  }
  auto row_at = [&](int h, int r) { return ((size_t)h * kv_rows + r) * Q8ROW; };
  for (int h = 0; h < KV_HEADS; ++h)
    for (int r = 0; r < kv_rows; ++r) {
      quant_row(&kb[kv_at(kv_rows, h, r)], kc + row_at(h, r));
      quant_row(&vb[kv_at(kv_rows, h, r)], vc + row_at(h, r));
      dequant_row(kc + row_at(h, r), &kd[kv_at(kv_rows, h, r)]);
      dequant_row(vc + row_at(h, r), &vd[kv_at(kv_rows, h, r)]);
    }
  for (xrt::bo *b : {&qkv, &norm, &rope}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto meta = std::make_unique<attn_fused_q8::metadata>(kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                        Bind{4, 0}, Bind{5, 0});
  meta->rerun = rerun != 0;
  npu_utils::npu_app app = npu.create_app(std::move(meta));
  struct Case {
    int pos, off;
    xrt::bo param, out;
    std::string name;
    bool chain = false;
  };
  std::vector<uint16_t> c_qkv_bf;
  xrt::bo c_param, c_qkv, c_q, c_out;
  std::vector<Case> cases;
  for (auto [pos, off] : positions) {
    Case c{pos, off, xrt::ext::bo{device, 4096}, xrt::ext::bo{device, (size_t)Q_LEN * 2}, ""};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[attn_fused_q8::PARAM_IDX_POS] = pos;
    c.param.map<int32_t *>()[attn_fused_q8::PARAM_IDX_ROPE_OFFSET] = off;
    std::memcpy(c.param.map<int32_t *>() + attn_fused_q8::PARAM_IDX_ROPE,
                rope.map<uint16_t *>() + (size_t)(pos + off) * ROPE_LEN, ROPE_LEN * 2);
    c.param.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.name = std::format("pos{}:{}", pos, off);
#if HAVE_CHAIN
    if (cases.empty() && chain > 0) {
      c.chain = true, c.name = "chain_" + c.name;
      c_param = xrt::ext::bo{device, 4096}, c_out = xrt::ext::bo{device, (size_t)Q_LEN * 2};
      c_qkv = xrt::ext::bo{device, (size_t)chain * qk_norm_rope_q8::QKV_ROW_WORDS * 4};
      c_q = xrt::ext::bo{device, (size_t)chain * qk_norm_rope_q8::QQ8_ROW_BYTES};
      std::memset(c_param.map<char *>(), 0, 4096);
      std::mt19937 g3(11);
      {
        std::vector<float> f((size_t)chain * QKV_LEN), y(f.size());
        for (float &e : f) e = nd(g3);
        q8_1_ref::round_q8_1(f.data(), f.size(), c_qkv.map<uint8_t *>(), y.data());
        c_qkv_bf.resize(f.size());
        for (size_t i = 0; i < f.size(); ++i) c_qkv_bf[i] = to_bf16(y[i]);
      }
      for (xrt::bo *b : {&c_param, &c_qkv}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      auto qkr = std::make_unique<qk_norm_rope_q8::metadata>(chain, kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0},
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
    if (c.chain) {
      std::vector<uint8_t> row_k((size_t)KV_HEADS * Q8ROW), row_v(row_k.size()), q8r(Q8ROW);
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memcpy(&row_k[h * Q8ROW], kc + row_at(h, c.pos), Q8ROW);
        std::memcpy(&row_v[h * Q8ROW], vc + row_at(h, c.pos), Q8ROW);
        std::memset(kc + row_at(h, 0), POISON, (size_t)c.pos * Q8ROW);
        std::memset(vc + row_at(h, 0), POISON, (size_t)c.pos * Q8ROW);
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
            quant_row(&kp[s * HEAD_DIM], q8r.data());
            kbad += !row_close(kc + row_at(h, r), q8r.data());
            quant_row(xr + V_AT + h * HEAD_DIM, q8r.data());
            vbad += !row_close(vc + row_at(h, r), q8r.data());
            dequant_row(kc + row_at(h, r), &kd[at]);
            dequant_row(vc + row_at(h, r), &vd[at]);
            std::copy(&kd[at], &kd[at] + HEAD_DIM, &kb[at]);
            std::copy(&vd[at], &vd[at] + HEAD_DIM, &vb[at]);
          }
        }
      }
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memcpy(kc + row_at(h, c.pos), &row_k[h * Q8ROW], Q8ROW);
        std::memcpy(vc + row_at(h, c.pos), &row_v[h * Q8ROW], Q8ROW);
      }
      chain_ok = !kbad && !vbad;
      std::printf("chain: qk_norm_rope_q8_1 (L %d at pos 0) -> attn_fused_q8 (pos %d): k bad %ld  v bad %ld  %s\n",
                  c.pos, c.pos, kbad, vbad, chain_ok ? "PASS" : "FAIL");
    }
    const uint16_t *rope_row = rope.map<uint16_t *>() + (size_t)rope_pos * ROPE_LEN;
    auto rope_head = [&](const uint16_t *src, uint16_t *dst) {
      for (int i = 0; i < ROPE_LEN / 2; ++i) {
        const float cs = from_bf16(rope_row[i]), sn = from_bf16(rope_row[ROPE_LEN / 2 + i]);
        const float a = from_bf16(src[i]), b = from_bf16(src[ROPE_LEN / 2 + i]);
        dst[i] = to_bf16(a * cs - b * sn);
        dst[ROPE_LEN / 2 + i] = to_bf16(b * cs + a * sn);
      }
      std::copy(src + ROPE_LEN, src + HEAD_DIM, dst + ROPE_LEN);
    };
    const uint16_t *x = qkv.map<uint16_t *>();
    std::vector<uint16_t> q_ref(std::max(Q_LEN, DQ)), k_ref((size_t)KV_HEADS * HEAD_DIM), ref(Q_LEN), ref_bf(Q_LEN);
    std::vector<uint8_t> k_q8((size_t)KV_HEADS * Q8ROW), v_q8((size_t)KV_HEADS * Q8ROW);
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
        quant_row(&k_ref[h * 256], &k_q8[h * Q8ROW]);
        quant_row(x + V_AT + h * 256, &v_q8[h * Q8ROW]);
        dequant_row(&k_q8[h * Q8ROW], &k_dq[h * 256]);
        dequant_row(&v_q8[h * Q8ROW], &v_dq[h * 256]);
      }
      for (int j = 0; j < SPEC_Q; ++j) {
        const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
        std::copy(&q_ref[h * HEAD_DIM], &q_ref[(h + 1) * HEAD_DIM], &qs[j * HEAD_DIM]);
        if constexpr (HAS_GATE)
          std::copy(x + Q_LEN + h * HEAD_DIM, x + Q_LEN + (h + 1) * HEAD_DIM, &gs[j * HEAD_DIM]);
        else
          std::fill(&gs[j * HEAD_DIM], &gs[(j + 1) * HEAD_DIM], to_bf16(40.0f));
      }
      std::vector<uint16_t> kr((size_t)rows * DK), vr((size_t)rows * DV);
      for (int q8 = 0; q8 < 2; ++q8) {
        for (int r = 0; r < rows; ++r)
          for (int s = 0; s < ATT_KV_HEADS; ++s)
            for (int d = 0; d < 256; ++d) {
              const int h = p * ATT_KV_HEADS + s;
              const size_t at = kv_at(kv_rows, h, r) + d;
              kr[(size_t)r * DK + s * 256 + d] =
                  r < c.pos ? (q8 ? kd[at] : kb[at]) : (q8 ? k_dq[h * 256 + d] : k_ref[h * 256 + d]);
              vr[(size_t)r * DV + s * 256 + d] =
                  r < c.pos ? (q8 ? vd[at] : vb[at]) : (q8 ? v_dq[h * 256 + d] : x[V_AT + h * 256 + d]);
            }
        cpux::attention(qs.data(), gs.data(), DQ, kr.data(), vr.data(), 1, c.pos, os.data());
        for (int j = 0; j < SPEC_Q; ++j)
          if (j % SPEC_GROUP < GROUP) {
            const int h = (p * ATT_KV_HEADS + j / SPEC_GROUP) * GROUP + j % GROUP;
            std::copy(&os[j * HEAD_DIM], &os[(j + 1) * HEAD_DIM], &(q8 ? ref : ref_bf)[h * HEAD_DIM]);
          }
      }
    }

    std::vector<uint8_t> keep_k((size_t)KV_HEADS * POISON_ROWS * Q8ROW), keep_v(keep_k.size());
    const int n_rows = std::min(kv_rows, c.pos + POISON_ROWS) - c.pos;
    for (int h = 0; h < KV_HEADS; ++h) {
      const size_t i = (size_t)h * POISON_ROWS * Q8ROW;
      std::memcpy(&keep_k[i], kc + row_at(h, c.pos), (size_t)n_rows * Q8ROW);
      std::memcpy(&keep_v[i], vc + row_at(h, c.pos), (size_t)n_rows * Q8ROW);
    }
    auto poison = [&] {
      for (int h = 0; h < KV_HEADS; ++h) {
        std::memset(kc + row_at(h, c.pos), POISON, (size_t)n_rows * Q8ROW);
        std::memset(vc + row_at(h, c.pos), POISON, (size_t)n_rows * Q8ROW);
      }
      k.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      std::memset(c.out.map<char *>(), 0xff, (size_t)Q_LEN * 2);
      c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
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
        r.k_bad += !row_close(kc + row_at(h, c.pos), &k_q8[h * Q8ROW]);
        r.v_bad += !row_close(vc + row_at(h, c.pos), &v_q8[h * Q8ROW]);
        for (int i = 0; i < Q8ROW; ++i) {
          r.bits.push_back(kc[row_at(h, c.pos) + i]);
          r.bits.push_back(vc[row_at(h, c.pos) + i]);
        }
        if (c.pos + 1 < kv_rows)
          for (int i = 0; i < Q8ROW; ++i)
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
    if (c.chain) {
      const bool same_out = std::memcmp(c_out.map<char *>(), c.out.map<char *>(), (size_t)Q_LEN * 2) == 0;
      std::printf("chain: out == the out of attn_fused_q8 alone: %d  %s\n", (int)same_out, same_out ? "PASS" : "FAIL");
      chain_ok = chain_ok && same_out;
    }
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.name);
    poison();
    many.run_ms();
    std::vector<double> us;
    Result last{};
    for (int i = 0; i < reps; ++i) {
      poison();
      us.push_back(many.run_ms() * 1000 / many.size());
      last = check();
    }
    std::sort(us.begin(), us.end());
    const bool same = one.bits == last.bits;
    const bool ok = one.ok && last.ok && same && chain_ok;
    fails += !ok;
    uint32_t hash = 2166136261u;
    for (uint16_t b : last.bits) hash = (hash ^ b) * 16777619u;
    std::printf("pos %5d rope %+5d  out rel L2 %.2e cos %.7f  bf16 rel %.2e  k row rel %.2e  k bad %ld  v bad %ld  beyond %ld  nonfinite %d  "
                "one == runlist %d  %s   %7.1f us/call (median of %d x %d)  bits %08x\n",
                c.pos, c.off, last.rel, last.cosine, last.rel_bf, last.krel, last.k_bad, last.v_bad, last.beyond, last.bad, (int)same,
                ok ? "PASS" : "FAIL", us[us.size() / 2], reps, calls, hash);
    std::fflush(stdout);
    for (int h = 0; h < KV_HEADS; ++h) {
      const size_t i = (size_t)h * POISON_ROWS * Q8ROW;
      std::memcpy(kc + row_at(h, c.pos), &keep_k[i], (size_t)n_rows * Q8ROW);
      std::memcpy(vc + row_at(h, c.pos), &keep_v[i], (size_t)n_rows * Q8ROW);
    }
  }
  return fails ? 1 : 0;
}
