//===- test_gdn_prefill_mxint8.cpp - gdn_prefill_mxint8 against an fp32 CPU reference and gdn_prefill -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// gdn_prefill_mxint8 is gdn_prefill with q, k, v in MX33 (the conv1d_mxint8 output, 33 B blocks) and o in MX33
// ([L][H DV / 32][33]: [E8M0][32 int8]). The kernel makes bf16 q, k, v from the blocks by the identity MX MMAC
// (exact), runs the chunk math of gdn_prefill and converts o on the core output stream (put_ms_v32mxint8_ebs32). Cases: L, LvV
// (L rows of which V are valid, word ABW_VALID of ab_w), LxN (N calls in one runlist on the same rows, S in place).
//   1. the gate (mx tolerance, user 2026-11-25): against the fp32 recurrence (fp32 S) on the dequantized rows:
//      o (MX, the valid rows) cos >= 0.999, rel L2 <= 3e-2; S cos >= 0.9999, rel L2 <= 1e-2; no NaN, no poison;
//      o rows n .. ceil32(L) - 1 are zeros;
//   2. info: against the CPU model of the kernel (gdn_prefill_mxint8_ref.hpp; its fp32 o rounded to MX33 by the
//      reference rule): o bytes and S bits that differ;
//   3. info: against gdn_prefill on the bf16 rows before the quantization: o (dequantized) and S, o by chunk of 32;
//   4. time A/B (L and LvV): one runlist of 1 cold + N reruns (--calls, at most 20 above 2048 tokens) for each op,
//      --reps rounds in turn, the median; the o of the timed list is poisoned first and must be not poison after.
//
//   test_gdn_prefill_mxint8.exe --package DIR [--L 1,5,..,2048v1949,..,100x3] [--calls N] [--reps R]
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <vector>

#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_mxint8_ref.hpp"
#include "gdn_prefill_mxint8_seq.hpp"
#include "gdn_prefill_seq.hpp"
struct _mx_hdr_guard {}
#define namespace ; namespace
#include "mxint8_ref.hpp"
#undef namespace
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"

namespace {

namespace mx = gdn_prefill_mxint8;
namespace bfop = gdn_prefill;
constexpr int H = mx::V_HEADS, QKH = mx::QK_HEADS, KD = LIN_DK, VD = LIN_DV, KVD = LIN_DK * LIN_DV;
constexpr int CV = 2 * QKH * KD + H * VD;                  // values of a qkv row
constexpr int OV = H * VD;                                 // values of an o row
constexpr size_t MX_ROW_BYTES = (size_t)mx::QKV_ROW_WORDS * 4; // bytes of an MX33 qkv row (33 B blocks)
constexpr size_t O_ROW_BYTES = (size_t)mx::O_ROW_WORDS * 4;    // bytes of an MX33 o row
constexpr int BF_O_ROW = 2 * bfop::O_ROW_WORDS;            // bf16 of a gdn_prefill o row
static_assert(mx::DK == LIN_DK && mx::DV == LIN_DV && 2 * bfop::QKV_ROW_WORDS == CV && bfop::V_HEADS == H &&
              bfop::QK_HEADS == QKH && BF_O_ROW == OV && bfop::T == mx::T);
static_assert(MX_ROW_BYTES == (size_t)CV / 32 * 33, "the MX33 qkv row is CV / 32 blocks of 33 B");
static_assert(O_ROW_BYTES == (size_t)OV / 32 * 33, "the o row is OV / 32 MX33 blocks");
static_assert(gdn_decode::V_HEADS == H && gdn_decode::D == mx::D, "ab_w comes from gdn_decode::pack_ab_w");
constexpr size_t kStateFloats = (size_t)H * KVD;

double bf(uint16_t x) { return cpux::from_bf16(x); }

/// The fp32 recurrence (fp32 S) on the dequantized rows: S [H][KD][VD] in place, o [L][OV].
void ref32(const uint16_t *qkv, const std::vector<float> &alpha, const std::vector<float> &beta,
           const std::vector<float> &A, const std::vector<float> &dt, int L, std::vector<float> &S, std::vector<float> &o) {
  constexpr float q_scale = 0.08837890625f; // bf16(1 / sqrt(128)), the constant of the op
  o.assign((size_t)L * OV, 0.0f);
#pragma omp parallel for num_threads(16) schedule(static)
  for (int h = 0; h < H; ++h) {
    const int m = h / mx::GROUP;
    float *st = S.data() + (size_t)h * KVD;
    std::vector<float> q(KD), k(KD), u(VD), sk(VD), out(VD);
    for (int t = 0; t < L; ++t) {
      const uint16_t *row = qkv + (size_t)t * CV;
      for (int is_k = 0; is_k < 2; ++is_k) {
        const uint16_t *src = row + is_k * QKH * KD + m * KD;
        float ss = 0;
        for (int i = 0; i < KD; ++i) ss += (float)bf(src[i]) * (float)bf(src[i]);
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (int i = 0; i < KD; ++i) (is_k ? k : q)[i] = (float)bf(src[i]) * inv * (is_k ? 1.0f : q_scale);
      }
      const float dtv = alpha[(size_t)t * H + h] + dt[h];
      const float sp = dtv > 20 ? dtv : std::log1p(std::exp(dtv));
      const float decay = std::exp(A[h] * sp), b = 1.0f / (1.0f + std::exp(-beta[(size_t)t * H + h]));
      const uint16_t *v = row + 2 * QKH * KD + h * VD;
      std::fill(sk.begin(), sk.end(), 0.0f);
      for (int i = 0; i < KD; ++i)
        for (int j = 0; j < VD; ++j) sk[j] += st[i * VD + j] * k[i];
      for (int j = 0; j < VD; ++j) u[j] = b * ((float)bf(v[j]) - decay * sk[j]);
      std::fill(out.begin(), out.end(), 0.0f);
      for (int i = 0; i < KD; ++i)
        for (int j = 0; j < VD; ++j) {
          float &c = st[i * VD + j];
          c = decay * c + k[i] * u[j];
          out[j] += c * q[i];
        }
      for (int j = 0; j < VD; ++j) o[(size_t)t * OV + h * VD + j] = out[j];
    }
  }
}

/// MX33 o rows [0, rows) -> fp32 values.
std::vector<float> deq_o(const uint8_t *o, size_t rows) {
  std::vector<float> y(rows * OV);
#pragma omp parallel for num_threads(16) schedule(static)
  for (size_t t = 0; t < rows; ++t) {
    std::vector<int8_t> m(OV);
    std::vector<uint8_t> E(OV / 32);
    mxint8_ref::unpack33(o + t * O_ROW_BYTES, OV, m.data(), E.data());
    mxint8_ref::dequantize(m.data(), E.data(), OV, y.data() + t * OV);
  }
  return y;
}

/// The fp32 conv output of row t of case ci (normal, sigma 1): the same values each time (a seed for each row).
void gen_row(int ci, int t, float *x) {
  std::mt19937 g(0x9e3779b9u * (uint32_t)(ci + 1) + (uint32_t)t);
  std::normal_distribution<float> nd(0, 1);
  for (int i = 0; i < CV; ++i) x[i] = nd(g);
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,5,31,32,33,64,100,256,1024,2048,2048v1949,4096,4097,8192,32768,33x3,1024x2";
  int calls = 100, reps = 3;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--reps") reps = std::atoi(argv[i + 1]);
  }
  std::vector<std::string> list;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) list.push_back(s);
  }
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  xrt::bo abw = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
  std::vector<float> A(H), dt(H);
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.7f * nd(gen) - 0.5f);
    dt[h] = 0.5f * nd(gen);
  }
  {
    std::vector<uint16_t> zero((size_t)gdn_decode::D * H, 0);
    gdn_decode::pack_ab_w(abw.map<uint32_t *>(), zero.data(), zero.data(), A.data(), dt.data());
    abw.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  struct Case {
    int ci, L, Lp, Lc; // Lp: rows of the inputs (ceil T); Lc: rows of the MX o (ceil CHUNK)
    xrt::bo qmx, qbf, ab, S, o, ob; // qmx: MX33 rows; qbf: bf16 rows; o: MX33 o; ob: bf16 o of gdn_prefill
    std::vector<float> S0;
    int V = 0, N = 1; // V: valid rows (0: all); N: calls in a chain
    xrt::bo abw_v;
  };
  std::map<std::string, Case> cases;
  for (const std::string &name : list) {
    if (cases.count(name)) continue;
    const int ci = (int)cases.size(), L = std::stoi(name);
    const int Lp = (L + mx::T - 1) / mx::T * mx::T, Lc = (L + mx::CHUNK - 1) / mx::CHUNK * mx::CHUNK;
    Case c{ci, L, Lp, Lc, xrt::ext::bo{device, (size_t)Lp * MX_ROW_BYTES}, xrt::ext::bo{device, (size_t)Lp * CV * 2},
           xrt::ext::bo{device, (size_t)Lp * 2 * H * 2}, xrt::ext::bo{device, kStateFloats * 4},
           xrt::ext::bo{device, (size_t)Lc * O_ROW_BYTES}, xrt::ext::bo{device, (size_t)Lp * BF_O_ROW * 2}, {}};
    if (const size_t at = name.find('x'); at != std::string::npos) c.N = std::stoi(name.substr(at + 1));
    if (const size_t at = name.find('v'); at != std::string::npos) {
      c.V = std::stoi(name.substr(at + 1));
      if (c.V < 1 || c.V > L) throw std::invalid_argument("case " + name + ": V is not in 1 .. L");
      c.abw_v = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
      std::memcpy(c.abw_v.map<uint32_t *>(), abw.map<uint32_t *>(), (size_t)H * gdn_decode::ABW_WORDS * 4);
      c.abw_v.map<int32_t *>()[mx::ABW_VALID] = c.V;
      c.abw_v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    if (c.N < 1) throw std::invalid_argument("case " + name + ": N < 1");
    // the rows: quantize (the HW conv rule), pack, dequantize to bf16 (exact: 7 bits); rows past the valid ones: NaN
    const int used = c.V ? c.V : L;
    uint8_t *qm = c.qmx.map<uint8_t *>();
    uint16_t *qb = c.qbf.map<uint16_t *>();
    size_t gap = 0, inexact = 0;
#pragma omp parallel for num_threads(16) schedule(static) reduction(+ : gap, inexact)
    for (int t = 0; t < Lp; ++t) {
      if (t >= used) {
        std::memset(qm + (size_t)t * MX_ROW_BYTES, 0xff, MX_ROW_BYTES);
        std::fill(qb + (size_t)t * CV, qb + (size_t)(t + 1) * CV, (uint16_t)0x7fc0);
        continue;
      }
      std::vector<float> x(CV), y(CV);
      std::vector<int8_t> m(CV);
      std::vector<uint8_t> E(CV / 32);
      gen_row(ci, t, x.data());
      mxint8_ref::quantize(x.data(), CV, m.data(), E.data());
      mxint8_ref::pack33(m.data(), E.data(), CV, qm + (size_t)t * MX_ROW_BYTES);
      mxint8_ref::dequantize(m.data(), E.data(), CV, y.data());
      for (int i = 0; i < CV; ++i) {
        qb[(size_t)t * CV + i] = cpux::to_bf16(y[i]);
        inexact += cpux::from_bf16(qb[(size_t)t * CV + i]) != y[i] || (y[i] != 0 && std::fabs(y[i]) < 0x1p-126f);
      }
      for (int j = 0; j < CV / 64; ++j) gap += std::abs((int)E[2 * j] - (int)E[2 * j + 1]) > 144; // an MMAC vec
    }
    if (gap || inexact) {
      std::printf("case %s: %zu MMAC vecs with an exponent gap > 144, %zu values not exact in bf16: the identity MMAC "
                  "is not the reference there\n", name.c_str(), gap, inexact);
      return 2;
    }
    std::mt19937 ga(77 + ci);
    for (int t = 0; t < Lp; ++t)
      for (int h = 0; h < H; ++h) {
        const bool pad = t >= used;
        c.ab.map<uint16_t *>()[t * 2 * H + h] = pad ? 0x7fc0 : cpux::to_bf16(nd(ga) - 2.0f);
        c.ab.map<uint16_t *>()[t * 2 * H + H + h] = pad ? 0x7fc0 : cpux::to_bf16(1.5f * nd(ga));
      }
    c.S0.resize(kStateFloats);
    for (size_t i = 0; i < kStateFloats; ++i) c.S0[i] = 0.05f * nd(ga);
    c.qmx.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.qbf.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.ab.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const xrt::bo &w = c.V ? c.abw_v : abw;
    for (int op = 0; op < 2; ++op) {
      const std::string key = std::format("{}_{}", op ? "bf" : "mx", name);
      for (int rr = 0; rr < 2; ++rr) {
        std::unique_ptr<npu_utils::npu_metadata> meta;
        if (op) meta = std::make_unique<bfop::metadata>(L, 2 * H, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0});
        else meta = std::make_unique<mx::metadata>(L, 2 * H, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0});
        meta->rerun = rr;
        apps.emplace(key + (rr ? "_rr" : ""), npu.create_app(std::move(meta)));
      }
      const xrt::bo &q = op ? c.qbf : c.qmx, &o = op ? c.ob : c.o;
      for (int i = 0; i < c.N; ++i) npu.runlist("one_" + key).add(apps.at(i ? key + "_rr" : key), {q, c.ab, w, c.S, o});
      if (c.N == 1)
        for (int i = 0; i <= calls_of(L); ++i) npu.runlist("many_" + key).add(apps.at(key + "_rr"), {q, c.ab, w, c.S, o});
    }
    cases.emplace(name, std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  auto load_state = [&](Case &c) {
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) c.S.map<float *>()[gdn_state_at(h, k, v)] = c.S0[(size_t)h * KVD + k * VD + v];
    std::memset(c.o.map<char *>(), 0xff, (size_t)c.Lc * O_ROW_BYTES);
    std::memset(c.ob.map<char *>(), 0xff, (size_t)c.Lp * BF_O_ROW * 2);
    c.S.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.ob.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  auto read_state = [&](Case &c, std::vector<float> &S) {
    c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    S.resize(kStateFloats);
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) S[(size_t)h * KVD + k * VD + v] = c.S.map<float *>()[gdn_state_at(h, k, v)];
  };
  // MX33 blocks of rows [0, rows): NaN E (255), blocks all 0xff (poison)
  auto units = [&](const uint8_t *o, size_t rows, size_t &e_bad, size_t &poison) {
    e_bad = poison = 0;
    for (size_t u = 0; u < rows * OV / 32; ++u) {
      const uint8_t *p = o + u * 33;
      e_bad += p[0] == mxint8_ref::NAN_E;
      poison += std::all_of(p, p + 33, [](uint8_t b) { return b == 0xff; });
    }
  };

  int fails = 0;
  for (const std::string &name : list) {
    Case &c = cases.at(name);
    const int n = c.V ? c.V : c.L;
    // the MX op: N calls, then o (Lc rows) and S
    load_state(c);
    npu.runlist("one_mx_" + name).run_ms();
    c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<uint8_t> o_mx(c.o.map<uint8_t *>(), c.o.map<uint8_t *>() + (size_t)c.Lc * O_ROW_BYTES);
    std::vector<float> S_mx;
    read_state(c, S_mx);
    const std::vector<float> y_mx = deq_o(o_mx.data(), c.Lc);
    size_t e_bad, poison, nonzero = 0, bad = 0;
    units(o_mx.data(), c.Lc, e_bad, poison);
    for (size_t i = (size_t)n * OV; i < y_mx.size(); ++i) nonzero += y_mx[i] != 0;
    for (float s : S_mx) bad += !std::isfinite(s);
    // 1. the gate: the fp32 recurrence, N times on the same rows
    std::vector<float> alpha((size_t)n * H), beta(alpha.size());
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < H; ++h) {
        alpha[(size_t)t * H + h] = (float)bf(c.ab.map<uint16_t *>()[t * 2 * H + h]);
        beta[(size_t)t * H + h] = (float)bf(c.ab.map<uint16_t *>()[t * 2 * H + H + h]);
      }
    std::vector<float> S32(c.S0), o32;
    for (int i = 0; i < c.N; ++i) ref32(c.qbf.map<uint16_t *>(), alpha, beta, A, dt, n, S32, o32);
    const std::string tag = std::format("gdn_prefill_mxint8 L {:>8}", name);
    const bool go = mxint8_ref::check((tag + " o (MX33)").c_str(), o32.data(), y_mx.data(), (size_t)n * OV, true);
    const bool gs = mxint8_ref::check((tag + " S (fp32)").c_str(), S32.data(), S_mx.data(), kStateFloats, false);
    std::vector<float>().swap(o32);
    std::vector<float>().swap(S32);
    // 2. info: the CPU model of the kernel, its o rounded to MX33
    size_t obytes = 0, sdiff = 0;
    {
      std::vector<float> S_bd(c.S0), o_bd((size_t)c.L * OV);
      for (int i = 0; i < c.N; ++i)
        gdn_prefill_mxint8_ref::run(c.qbf.map<uint16_t *>(), c.ab.map<uint16_t *>(), A.data(), dt.data(), c.L, n,
                                    S_bd.data(), o_bd.data());
#pragma omp parallel for num_threads(16) schedule(static) reduction(+ : obytes)
      for (int t = 0; t < n; ++t) {
        std::vector<uint8_t> u(O_ROW_BYTES);
        mxint8_ref::round_mx33(o_bd.data() + (size_t)t * OV, OV, u.data(), nullptr);
        for (size_t b = 0; b < O_ROW_BYTES; ++b) obytes += u[b] != o_mx[(size_t)t * O_ROW_BYTES + b];
      }
      for (size_t i = 0; i < kStateFloats; ++i) sdiff += std::memcmp(&S_mx[i], &S_bd[i], 4) != 0;
    }
    // 3. info: gdn_prefill on the bf16 rows before the quantization
    {
      uint16_t *qb = c.qbf.map<uint16_t *>();
#pragma omp parallel for num_threads(16) schedule(static)
      for (int t = 0; t < n; ++t) {
        std::vector<float> x(CV);
        gen_row(c.ci, t, x.data());
        for (int i = 0; i < CV; ++i) qb[(size_t)t * CV + i] = cpux::to_bf16(x[i]);
      }
      c.qbf.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    load_state(c);
    npu.runlist("one_bf_" + name).run_ms();
    c.ob.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<float> S_br, y_br((size_t)n * OV);
    read_state(c, S_br);
    for (size_t i = 0; i < y_br.size(); ++i) y_br[i] = (float)bf(c.ob.map<uint16_t *>()[i]);
    const mxint8_ref::Score qo = mxint8_ref::score(y_br.data(), y_mx.data(), (size_t)n * OV);
    const mxint8_ref::Score qs = mxint8_ref::score(S_br.data(), S_mx.data(), kStateFloats);
    const int nch = (n + mx::CHUNK - 1) / mx::CHUNK;
    std::vector<double> chunk_rel(nch);
    for (int j = 0; j < nch; ++j) {
      const size_t b = (size_t)j * mx::CHUNK * OV, e = std::min((size_t)(j + 1) * mx::CHUNK, (size_t)n) * OV;
      chunk_rel[j] = mxint8_ref::score(y_br.data() + b, y_mx.data() + b, e - b).rel_l2;
    }
    const double ch_max = *std::max_element(chunk_rel.begin(), chunk_rel.end());

    // 4. time A/B: no CPU work between the timed lists (the poison memset only)
    std::vector<double> t_mx, t_bf;
    size_t poison2 = 0;
    if (c.N == 1) {
      for (const char *op : {"mx", "bf"}) {
        load_state(c);
        npu.runlist(std::format("many_{}_{}", op, name)).run_ms(); // untimed
      }
      for (int r = 0; r < reps; ++r)
        for (const char *op : {"mx", "bf"}) {
          npu_utils::npu_runlist &many = npu.runlist(std::format("many_{}_{}", op, name));
          const bool m = op[0] == 'm';
          xrt::bo &o = m ? c.o : c.ob;
          std::memset(o.map<char *>(), 0xff, m ? (size_t)c.Lc * O_ROW_BYTES : (size_t)c.Lp * BF_O_ROW * 2);
          o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
          const double us = many.run_ms() * 1000 / many.size();
          (m ? t_mx : t_bf).push_back(us);
          if (m) {
            o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            size_t eb, pz;
            units(o.map<uint8_t *>(), c.Lc, eb, pz);
            poison2 += pz + eb;
          }
        }
    }
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    const double us_mx = median(t_mx), us_bf = median(t_bf);

    const bool ok = go && gs && !bad && !e_bad && !poison && !nonzero && !poison2;
    fails += !ok;
    std::printf("%s  E NaN %zu poison %zu/%zu  rows>n nonzero %zu  S NaN %zu  %s\n", tag.c_str(), e_bad, poison,
                poison2, nonzero, bad, ok ? "PASS" : "FAIL");
    std::printf("         info vs CPU model (o -> MX33): o bytes off %zu of %zu  S bits off %zu of %zu\n", obytes,
                (size_t)n * O_ROW_BYTES, sdiff, kStateFloats);
    std::printf("         quality vs gdn_prefill(bf16 rows): o cos %.7f rel %.2e  S cos %.7f rel %.2e  o rel by chunk: "
                "first %.2e mid %.2e last %.2e max %.2e (%d chunks)\n",
                qo.cos, qo.rel_l2, qs.cos, qs.rel_l2, chunk_rel.front(), chunk_rel[nch / 2], chunk_rel.back(), ch_max, nch);
    if (c.N == 1)
      std::printf("         time (median of %d, 1 cold + %d reruns): mxint8 %9.1f us  bf16 %9.1f us  ratio %.3f  "
                  "(%.3f us/token)  hash o %016llx S %016llx\n",
                  reps, calls_of(c.L), us_mx, us_bf, us_mx / us_bf, us_mx / c.L,
                  (unsigned long long)mxint8_ref::fnv64(o_mx.data(), (size_t)n * O_ROW_BYTES),
                  (unsigned long long)mxint8_ref::fnv64(S_mx.data(), kStateFloats * 4));
    std::fflush(stdout);
  }
  return fails ? 1 : 0;
}
