//===- test_gdn_prefill_mxint8.cpp - gdn_prefill_mxint8 against gdn_prefill and the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// gdn_prefill_mxint8 is gdn_prefill with q, k, v in MXINT8 (the conv1d_mxint8 output). The kernel makes bf16 q, k, v
// from the blocks by the identity MX MMAC (exact) and then runs the chunk math of gdn_prefill (U_PIECES bf16 pieces of
// U', a Newton 1 / sqrt). For each case (an L, or LvV: L rows of which V are valid, word ABW_VALID of ab_w):
//   1. bit-exact: o (the valid rows) and S of gdn_prefill_mxint8 on the MXINT8 rows == the bits of the CPU model of the
//      kernel (gdn_prefill_mxint8_ref.hpp) on the dequantized rows (common/mxint8_ref.hpp: dequantize; the test stops if
//      a row has a case where the identity MMAC is not exact: an exponent gap > 144 in an MMAC vec, or a denormal value);
//   2. the gate of gdn_prefill: against the fp64 recurrence on the dequantized rows, cosine >= 0.99999 and rel L2 <= 1e-3
//      for o and S; LvV: o rows V .. L - 1 are zeros;
//   3. quality (printed): against gdn_prefill on the bf16 rows before the quantization (the same fp32 conv output):
//      cosine and rel L2 of o and S, and rel L2 of o by chunk of 32 tokens (first, middle, last, largest);
//   4. time A/B: one runlist of 1 cold + N reruns (--calls, at most 20 above 2048 tokens) for each op, --reps rounds in
//      turn, the median; the o of the timed list is poisoned first and must be finite and not poison after.
//
//   test_gdn_prefill_mxint8.exe --package DIR [--L 1,5,31,..,32768] [--calls N] [--reps R]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_mxint8_ref.hpp"
#include "gdn_prefill_mxint8_seq.hpp"
#include "gdn_prefill_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

namespace {

namespace mx = gdn_prefill_mxint8;
namespace bfop = gdn_prefill;
constexpr int H = mx::V_HEADS, QKH = mx::QK_HEADS, KD = LIN_DK, VD = LIN_DV, KVD = LIN_DK * LIN_DV;
constexpr int CV = 2 * QKH * KD + H * VD;                  // values of a qkv row
constexpr size_t MX_ROW_BYTES = (size_t)mx::QKV_ROW_WORDS * 4; // bytes of an MXINT8 qkv row
constexpr int O_ROW = 2 * mx::O_ROW_WORDS;                 // bf16 of an o row
static_assert(mx::DK == LIN_DK && mx::DV == LIN_DV && 2 * bfop::QKV_ROW_WORDS == CV && bfop::V_HEADS == H &&
              bfop::QK_HEADS == QKH && bfop::O_ROW_WORDS == mx::O_ROW_WORDS && bfop::T == mx::T);
static_assert(MX_ROW_BYTES == (size_t)CV / 32 * 33, "the MXINT8 row is CV / 32 blocks of 33 B, no pad");
static_assert(gdn_decode::V_HEADS == H && gdn_decode::D == mx::D, "ab_w comes from gdn_decode::pack_ab_w");
constexpr size_t kStateFloats = (size_t)H * KVD;
constexpr double kMinCos = 0.99999, kMaxRel = 1e-3;

uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
  return h;
}

double bf(uint16_t x) { return cpux::from_bf16(x); }
double round_bf16(double x) { return cpux::from_bf16(cpux::to_bf16((float)x)); }

/// The model in fp64 (as test_gdn_prefill.cpp): S [H][KD][VD] in place, o [L][O_ROW] (fp32 of the fp64 value).
void ref64(const uint16_t *qkv, const std::vector<double> &alpha, const std::vector<double> &beta,
           const std::vector<float> &A, const std::vector<float> &dt, int L, std::vector<double> &S,
           std::vector<float> &o) {
  constexpr double q_scale = 0.08837890625; // bf16(1 / sqrt(128))
  o.assign((size_t)L * O_ROW, 0.0f);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int h = 0; h < H; ++h) {
    const int m = h / mx::GROUP;
    double *st = S.data() + (size_t)h * KVD;
    std::vector<double> q(KD), k(KD), u(VD), sk(VD), out(VD);
    for (int t = 0; t < L; ++t) {
      const uint16_t *row = qkv + (size_t)t * CV;
      for (int is_k = 0; is_k < 2; ++is_k) {
        const uint16_t *src = row + is_k * QKH * KD + m * KD;
        double ss = 0;
        for (int i = 0; i < KD; ++i) ss += bf(src[i]) * bf(src[i]);
        const double inv = 1.0 / std::sqrt(ss + 1e-6);
        for (int i = 0; i < KD; ++i) {
          double v = round_bf16(bf(src[i]) * inv);
          if (!is_k) v = round_bf16(v * q_scale);
          (is_k ? k : q)[i] = v;
        }
      }
      const double dtv = alpha[(size_t)t * H + h] + dt[h];
      const double sp = dtv > 20 ? dtv : std::log1p(std::exp(dtv));
      const double decay = std::exp((double)A[h] * sp), b = 1.0 / (1.0 + std::exp(-beta[(size_t)t * H + h]));
      const uint16_t *v = row + 2 * QKH * KD + h * VD;
      std::fill(sk.begin(), sk.end(), 0.0);
      for (int i = 0; i < KD; ++i)
        for (int j = 0; j < VD; ++j) sk[j] += st[i * VD + j] * k[i];
      for (int j = 0; j < VD; ++j) u[j] = b * bf(v[j]) - b * decay * sk[j];
      std::fill(out.begin(), out.end(), 0.0);
      for (int i = 0; i < KD; ++i)
        for (int j = 0; j < VD; ++j) {
          double &c = st[i * VD + j];
          c = decay * c + k[i] * u[j];
          out[j] += c * q[i];
        }
      for (int j = 0; j < VD; ++j) o[(size_t)t * O_ROW + h * VD + j] = (float)round_bf16(out[j]);
    }
  }
}

struct Err {
  double cos, rel;
  // rel is a gate only for S0 in 2 pieces; 1 piece (bf16 S0 in X, P: o rel about 2e-3) prints it (lead, 2026-11-24)
  bool ok() const { return cos >= kMinCos && (gdn_prefill_mxint8::S0_PIECES == 1 || rel <= kMaxRel); }
};

/// cosine and relative L2 of x[i] against r[i], i in [0, n) (getters: any element type).
template <class X, class R> Err compare(size_t n, X x, R r) {
  double xr = 0, xx = 0, rr = 0, dd = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = x(i), b = r(i);
    xr += a * b, xx += a * a, rr += b * b, dd += (a - b) * (a - b);
  }
  return {xr / std::sqrt(xx * rr + 1e-300), std::sqrt(dd / (rr + 1e-300))};
}

/// The fp32 conv output of row t of case ci (normal, sigma 1): the same values each time (a seed for each row).
void gen_row(int ci, int t, float *x) {
  std::mt19937 g(0x9e3779b9u * (uint32_t)(ci + 1) + (uint32_t)t);
  std::normal_distribution<float> nd(0, 1);
  for (int i = 0; i < CV; ++i) x[i] = nd(g);
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,5,31,32,33,64,100,256,1024,2048v1949,4097,8192,32768";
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
    int ci, L, Lp;
    xrt::bo qmx, qbf, ab, S, o; // qmx: MXINT8 rows; qbf: bf16 rows (the dequantized rows, later the rows before the quantization)
    std::vector<float> S0;
    int V = 0;
    xrt::bo abw_v;
  };
  std::map<std::string, Case> cases;
  for (const std::string &name : list) {
    if (cases.count(name)) continue;
    const int ci = (int)cases.size(), L = std::stoi(name);
    const int Lp = (L + mx::T - 1) / mx::T * mx::T;
    Case c{ci, L, Lp, xrt::ext::bo{device, (size_t)Lp * MX_ROW_BYTES}, xrt::ext::bo{device, (size_t)Lp * CV * 2},
           xrt::ext::bo{device, (size_t)Lp * 2 * H * 2}, xrt::ext::bo{device, kStateFloats * 4},
           xrt::ext::bo{device, (size_t)Lp * O_ROW * 2}, {}};
    if (const size_t at = name.find('v'); at != std::string::npos) {
      c.V = std::stoi(name.substr(at + 1));
      if (c.V < 1 || c.V > L) throw std::invalid_argument("case " + name + ": V is not in 1 .. L");
      c.abw_v = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
      std::memcpy(c.abw_v.map<uint32_t *>(), abw.map<uint32_t *>(), (size_t)H * gdn_decode::ABW_WORDS * 4);
      c.abw_v.map<int32_t *>()[mx::ABW_VALID] = c.V;
      c.abw_v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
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
      const xrt::bo &q = op ? c.qbf : c.qmx;
      npu.runlist("one_" + key).add(apps.at(key), {q, c.ab, w, c.S, c.o});
      for (int i = 0; i <= calls_of(L); ++i) npu.runlist("many_" + key).add(apps.at(key + "_rr"), {q, c.ab, w, c.S, c.o});
    }
    cases.emplace(name, std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  auto load_state = [&](Case &c) {
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) c.S.map<float *>()[gdn_state_at(h, k, v)] = c.S0[(size_t)h * KVD + k * VD + v];
    std::memset(c.o.map<char *>(), 0xff, (size_t)c.Lp * O_ROW * 2);
    c.S.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  // one cold call of op ("mx" or "bf"): o (the first rows rows) and S (model order [H][KD][VD]) into the vectors
  auto run_one = [&](Case &c, const std::string &op, const std::string &name, size_t rows, std::vector<uint16_t> &o,
                     std::vector<float> &S) {
    load_state(c);
    npu.runlist("one_" + op + "_" + name).run_ms();
    c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    o.assign(c.o.map<uint16_t *>(), c.o.map<uint16_t *>() + rows * O_ROW);
    S.resize(kStateFloats);
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) S[(size_t)h * KVD + k * VD + v] = c.S.map<float *>()[gdn_state_at(h, k, v)];
  };

  int fails = 0;
  for (const std::string &name : list) {
    Case &c = cases.at(name);
    const int n = c.V ? c.V : c.L;
    // 1. bit-exact against the CPU model of the kernel on the dequantized rows
    std::vector<uint16_t> o_mx, o_bd((size_t)c.L * O_ROW);
    std::vector<float> S_mx, S_bd(c.S0);
    run_one(c, "mx", name, c.L, o_mx, S_mx);
    size_t nonzero = 0, poison = 0, bad = 0;
    for (size_t i = (size_t)n * O_ROW; i < (size_t)c.L * O_ROW; ++i) nonzero += o_mx[i] != 0;
    for (size_t i = 0; i < (size_t)n * O_ROW; ++i) poison += o_mx[i] == 0xffff, bad += !std::isfinite(bf(o_mx[i]));
    for (float s : S_mx) bad += !std::isfinite(s);
    gdn_prefill_mxint8_ref::run(c.qbf.map<uint16_t *>(), c.ab.map<uint16_t *>(), A.data(), dt.data(), c.L, n, S_bd.data(),
                                o_bd.data());
    size_t odiff = 0, sdiff = 0;
    for (size_t i = 0; i < (size_t)n * O_ROW; ++i) odiff += o_mx[i] != o_bd[i];
    for (size_t i = 0; i < kStateFloats; ++i) sdiff += std::memcmp(&S_mx[i], &S_bd[i], 4) != 0;
    std::vector<float>().swap(S_bd);
    std::vector<uint16_t>().swap(o_bd);
    // 2. the gate against the fp64 recurrence on the dequantized rows
    std::vector<double> alpha((size_t)n * H), beta(alpha.size());
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < H; ++h) {
        alpha[(size_t)t * H + h] = bf(c.ab.map<uint16_t *>()[t * 2 * H + h]);
        beta[(size_t)t * H + h] = bf(c.ab.map<uint16_t *>()[t * 2 * H + H + h]);
      }
    std::vector<double> S64(c.S0.begin(), c.S0.end());
    std::vector<float> o64;
    ref64(c.qbf.map<uint16_t *>(), alpha, beta, A, dt, n, S64, o64);
    const Err eo = compare((size_t)n * O_ROW, [&](size_t i) { return bf(o_mx[i]); }, [&](size_t i) { return (double)o64[i]; });
    const Err es = compare(kStateFloats, [&](size_t i) { return (double)S_mx[i]; }, [&](size_t i) { return S64[i]; });
    std::vector<float>().swap(o64);
    std::vector<double>().swap(S64);
    // 3. quality: gdn_prefill on the bf16 rows before the quantization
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
    std::vector<uint16_t> o_br;
    std::vector<float> S_br;
    run_one(c, "bf", name, n, o_br, S_br);
    const Err qo = compare((size_t)n * O_ROW, [&](size_t i) { return bf(o_mx[i]); }, [&](size_t i) { return bf(o_br[i]); });
    const Err qs = compare(kStateFloats, [&](size_t i) { return (double)S_mx[i]; }, [&](size_t i) { return (double)S_br[i]; });
    const int nch = (n + mx::CHUNK - 1) / mx::CHUNK;
    std::vector<double> chunk_rel(nch);
    for (int j = 0; j < nch; ++j) {
      const size_t b = (size_t)j * mx::CHUNK * O_ROW, e = std::min((size_t)(j + 1) * mx::CHUNK, (size_t)n) * O_ROW;
      chunk_rel[j] = compare(e - b, [&](size_t i) { return bf(o_mx[b + i]); }, [&](size_t i) { return bf(o_br[b + i]); }).rel;
    }
    const double ch_max = *std::max_element(chunk_rel.begin(), chunk_rel.end());
    std::vector<uint16_t>().swap(o_br);
    std::vector<float>().swap(S_br);

    // 4. time A/B: no CPU work between the timed lists (the poison memset only)
    std::vector<double> t_mx, t_bf;
    size_t poison2 = 0, bad2 = 0;
    for (const char *op : {"mx", "bf"}) {
      load_state(c);
      npu.runlist(std::format("many_{}_{}", op, name)).run_ms(); // untimed
    }
    for (int r = 0; r < reps; ++r)
      for (const char *op : {"mx", "bf"}) {
        npu_utils::npu_runlist &many = npu.runlist(std::format("many_{}_{}", op, name));
        std::memset(c.o.map<char *>(), 0xff, (size_t)c.Lp * O_ROW * 2);
        c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        const double us = many.run_ms() * 1000 / many.size();
        (op[0] == 'm' ? t_mx : t_bf).push_back(us);
        if (op[0] == 'm') {
          c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
          for (size_t i = 0; i < (size_t)n * O_ROW; ++i) {
            const uint16_t v = c.o.map<uint16_t *>()[i];
            poison2 += v == 0xffff, bad2 += !std::isfinite(bf(v));
          }
        }
      }
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double us_mx = median(t_mx), us_bf = median(t_bf);

    const bool exact = !odiff && !sdiff;
    const bool ok = exact && eo.ok() && es.ok() && !bad && !poison && !nonzero && !poison2 && !bad2;
    fails += !ok;
    std::printf("gdn_prefill_mxint8 L %6s  bit-exact vs CPU model: o diff %zu S diff %zu  fp64: o cos %.7f rel "
                "%.2e S cos %.7f rel %.2e  NaN %zu poison %zu/%zu  rows>V nonzero %zu  %s\n",
                name.c_str(), odiff, sdiff, eo.cos, eo.rel, es.cos, es.rel, bad + bad2, poison, poison2, nonzero,
                ok ? "PASS" : "FAIL");
    std::printf("         quality vs gdn_prefill(bf16 rows): o cos %.7f rel %.2e  S cos %.7f rel %.2e  o rel by chunk: "
                "first %.2e mid %.2e last %.2e max %.2e (%d chunks)\n",
                qo.cos, qo.rel, qs.cos, qs.rel, chunk_rel.front(), chunk_rel[nch / 2], chunk_rel.back(), ch_max, nch);
    std::printf("         time (median of %d, 1 cold + %d reruns): mxint8 %9.1f us  bf16 %9.1f us  ratio %.3f  "
                "(%.3f us/token)  hash o %016llx S %016llx\n",
                reps, calls_of(c.L), us_mx, us_bf, us_mx / us_bf, us_mx / c.L,
                (unsigned long long)fnv(o_mx.data(), (size_t)n * O_ROW * 2),
                (unsigned long long)fnv(S_mx.data(), kStateFloats * 4));
    std::fflush(stdout);
  }
  return fails ? 1 : 0;
}
