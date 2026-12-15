//===- test_gdn_prefill.cpp - the gdn_prefill app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A random state (slab-major), conv output rows and raw a|b; the gated delta
// rule over L tokens on the NPU (12 cores) against
//   - the fp64 recurrence (ref64: the model, no state scale; o rounded to bf16), the pass criterion:
//     cosine >= 0.99999 and relative L2 <= 1e-3 for o and S;
//   - cpux::decay_beta + gdn_recurrence (the fp32 scaled model of the old kernel; printed).
// Then, for L <= 256, 3 calls (1 cold + 2 reruns) on the same state, checked
// against ref64 applied 3 times. Then the timing: one runlist per L of 1 cold
// call and N reruns (--calls, only the runtime sequence), run once untimed,
// then the o buffer is poisoned (0xff) and the runlist runs timed; its o
// and S must be finite and o not poison. us/call = time / (N + 1).
//
// One program (chunks of 32 tokens, MMAC) for every L. A case is an L, or an L with the suffix s: slow gates (decay
// near 1, beta near 1; the error of a recurrence grows there), or LvV: L rows of which the first V are valid (word
// ABW_VALID of ab_w; the rows V .. L - 1 are NaN). Such a case is checked against the fp64 recurrence over V tokens, its
// o rows V .. L - 1 must be zeros, and its o rows < V and S must be the bits of a call of V tokens on the same buffers.
//
// L has no limit (the sequence cuts a call into passes of PASS_ROWS tokens). The default list has L 1 .. 15 (small
// chunks of a prompt), 4095, 4096, 4097, 8192 and 16384: the time must grow linearly with L (a jump is a bug or a hidden
// cap), o and the final state S are checked after every pass. A call above 2048 tokens times min(--calls, 20) reruns;
// the fp32 scaled model of the old kernel (printed only) is not run above 4096 tokens (it is slow).
//
//   test_gdn_prefill.exe --package DIR [--L 1,2,5,8,15,16,31,32,33,100,256,2048,2048s,4095,..,16384] [--calls N]
//       [--ab-row R]   (bf16 a row of ab, default 2 V_HEADS; the engines pass 64, columns >= 2 V_HEADS are NaN)
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

namespace {

// The package's shape (its config): H v heads, QKH q, k heads (GROUP = H / QKH v heads a q, k head)
constexpr int H = gdn_prefill::V_HEADS, QKH = gdn_prefill::QK_HEADS, KD = LIN_DK, VD = LIN_DV, KVD = LIN_DK * LIN_DV;
constexpr int QKV_ROW = 2 * gdn_prefill::QKV_ROW_WORDS, O_ROW = 2 * gdn_prefill::O_ROW_WORDS; // bf16 of a qkv, o row
static_assert(gdn_prefill::DK == LIN_DK && gdn_prefill::DV == LIN_DV);
static_assert(gdn_decode::V_HEADS == H && gdn_decode::D == gdn_prefill::D, "ab_w comes from gdn_decode::pack_ab_w");
constexpr size_t kStateFloats = (size_t)H * KVD;
constexpr double kMinCos = 0.99999, kMaxRel = 1e-3;

/// FNV-1a of n bytes: two runs (two sequences, two starts) gave the same bits when the hashes are equal.
uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
  return h;
}

double bf(uint16_t x) { return cpux::from_bf16(x); }
double round_bf16(double x) { return cpux::from_bf16(cpux::to_bf16((float)x)); }

/// The model in fp64: S [H][KD][VD] in place, o [L][O_ROW]. alpha, beta: [L][H] (the bf16 values).
void ref64(const uint16_t *qkv, const std::vector<double> &alpha, const std::vector<double> &beta,
           const std::vector<float> &A, const std::vector<float> &dt, int L, std::vector<double> &S,
           std::vector<double> &o) {
  constexpr double q_scale = 0.08837890625; // bf16(1 / sqrt(128))
  o.assign((size_t)L * O_ROW, 0.0);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int h = 0; h < H; ++h) {
    const int m = h / gdn_prefill::GROUP; // q, k head of v head h
    double *st = S.data() + (size_t)h * KVD;
    std::vector<double> q(KD), k(KD), u(VD), sk(VD), out(VD);
    for (int t = 0; t < L; ++t) {
      const uint16_t *row = qkv + (size_t)t * QKV_ROW;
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
      for (int j = 0; j < VD; ++j) o[(size_t)t * O_ROW + h * VD + j] = out[j];
    }
  }
}

struct Err {
  double cos, rel;
  bool ok() const { return cos >= kMinCos && rel <= kMaxRel; }
};

/// cosine and relative L2 of x against the reference r.
Err compare(const std::vector<double> &x, const std::vector<double> &r) {
  double xr = 0, xx = 0, rr = 0, dd = 0;
  for (size_t i = 0; i < r.size(); ++i) {
    xr += x[i] * r[i];
    xx += x[i] * x[i];
    rr += r[i] * r[i];
    dd += (x[i] - r[i]) * (x[i] - r[i]);
  }
  return {xr / std::sqrt(xx * rr + 1e-300), std::sqrt(dd / (rr + 1e-300))};
}

size_t count_bad(const std::vector<double> &x) {
  size_t bad = 0;
  for (double v : x) bad += !std::isfinite(v);
  return bad;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,5,8,15,16,17,31,32,33,37,100,256,2048,2048s,4095,4096,4097,8192,16384,"
                             "8v3,32v5,64v1,64v33,100v64,512v470,2048v1949,2048v31";
  int calls = 100;
  int ab_row = 2 * gdn_prefill::V_HEADS; // bf16 a row of ab; columns >= 2 V_HEADS hold NaN (must not be read)
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--ab-row") ab_row = std::atoi(argv[i + 1]);
  }
  std::printf("V_HEADS %d QK_HEADS %d D %d ab_row %d\n", H, QKH, gdn_prefill::D, ab_row);
  // the cases: "L" or "Ls" (slow gates)
  std::vector<std::string> list;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) list.push_back(s);
  }
  // reruns of the timed runlist: --calls, at most 20 above 2048 tokens (a call is 7 ms and more there)
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  // A, dt_bias in ab_w's records (the projection weights are not read)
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
    int L, Lp;
    xrt::bo qkv, ab, S, o;
    std::vector<float> S0;
    int V = 0;      // LvV: the valid rows (0: all L)
    xrt::bo abw_v;  // LvV: ab_w with the valid word
  };
  std::map<std::string, Case> cases; // by case name
  {
    for (const std::string &name : list) {
      if (!cases.count(name)) {
        const int L = std::stoi(name);
        const bool slow = name.back() == 's';
        const int Lp = (L + gdn_prefill::T - 1) / gdn_prefill::T * gdn_prefill::T;
        Case c{L, Lp, xrt::ext::bo{device, (size_t)Lp * QKV_ROW * 2}, xrt::ext::bo{device, (size_t)Lp * ab_row * 2},
               xrt::ext::bo{device, kStateFloats * 4}, xrt::ext::bo{device, (size_t)Lp * O_ROW * 2}, {}};
        if (const size_t at = name.find('v'); at != std::string::npos) {
          c.V = std::stoi(name.substr(at + 1));
          if (c.V < 1 || c.V > L)
            throw std::invalid_argument("case " + name + ": V is not in 1 .. L");
          c.abw_v = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
          std::memcpy(c.abw_v.map<uint32_t *>(), abw.map<uint32_t *>(), (size_t)H * gdn_decode::ABW_WORDS * 4);
          c.abw_v.map<int32_t *>()[gdn_prefill::ABW_VALID] = c.V; // head 0's record
          c.abw_v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        for (size_t i = 0; i < (size_t)Lp * QKV_ROW; ++i) c.qkv.map<uint16_t *>()[i] = cpux::to_bf16(nd(gen));
        for (int t = 0; t < Lp; ++t) {
          for (int h = 0; h < H; ++h) {
            // slow: softplus(a + dt) ~ 1e-3 (decay ~ 0.999), beta ~ 0.98
            c.ab.map<uint16_t *>()[t * ab_row + h] = cpux::to_bf16(slow ? 0.5f * nd(gen) - 7.0f : nd(gen) - 2.0f);
            c.ab.map<uint16_t *>()[t * ab_row + H + h] = cpux::to_bf16(slow ? nd(gen) + 4.0f : 1.5f * nd(gen));
          }
          for (int i = 2 * H; i < ab_row; ++i) c.ab.map<uint16_t *>()[t * ab_row + i] = 0x7fc0;
        }
        c.S0.resize(kStateFloats);
        for (size_t i = 0; i < kStateFloats; ++i) c.S0[i] = 0.05f * nd(gen);
        // The rows L (V) .. Lp - 1 are read but not part of the call: NaN (a kernel that uses them fails)
        const size_t used = c.V ? c.V : L;
        for (size_t i = used * QKV_ROW; i < (size_t)Lp * QKV_ROW; ++i) c.qkv.map<uint16_t *>()[i] = 0x7fc0;
        for (size_t i = used * ab_row; i < (size_t)Lp * ab_row; ++i) c.ab.map<uint16_t *>()[i] = 0x7fc0;
        c.qkv.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        c.ab.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        cases.emplace(name, std::move(c));
      }
      Case &c = cases.at(name);
      const std::string key = std::format("gdn_prefill_{}", name);
      auto add = [&](const std::string &app_key, int L, bool rerun) {
        auto meta = std::make_unique<gdn_prefill::metadata>(L, ab_row, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                            Bind{4, 0});
        meta->rerun = rerun;
        apps.emplace(app_key, npu.create_app(std::move(meta)));
      };
      add(key, c.L, false);
      add(key + "_rr", c.L, true);
      const xrt::bo &w = c.V ? c.abw_v : abw;
      npu.runlist("one_" + key).add(apps.at(key), {c.qkv, c.ab, w, c.S, c.o});
      for (int i = 0; i < 3; ++i) npu.runlist("rep_" + key).add(apps.at(key + "_rr"), {c.qkv, c.ab, w, c.S, c.o});
      for (int i = 0; i <= calls_of(c.L); ++i)
        npu.runlist("many_" + key).add(apps.at(key + "_rr"), {c.qkv, c.ab, w, c.S, c.o});
      if (c.V) { // the same buffers as a call of V tokens
        add(key + "_exact", c.V, false);
        npu.runlist("exact_" + key).add(apps.at(key + "_exact"), {c.qkv, c.ab, w, c.S, c.o});
      }
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  auto load_state = [&](Case &c) { // the start state, and poison in o
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) c.S.map<float *>()[gdn_state_at(h, k, v)] = c.S0[(size_t)h * KVD + k * VD + v];
    std::memset(c.o.map<char *>(), 0xff, (size_t)c.Lp * O_ROW * 2);
    c.S.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  auto read_back = [&](Case &c, std::vector<double> &o, std::vector<double> &S) { // o: the valid rows
    c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    o.resize((size_t)(c.V ? c.V : c.L) * O_ROW);
    for (size_t i = 0; i < o.size(); ++i) o[i] = bf(c.o.map<uint16_t *>()[i]);
    S.resize(kStateFloats);
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) S[(size_t)h * KVD + k * VD + v] = c.S.map<float *>()[gdn_state_at(h, k, v)];
  };

  int fails = 0;
  for (const std::string &name : list) {
    Case &c = cases.at(name);
    const std::string key = std::format("gdn_prefill_{}", name);
    const int n = c.V ? c.V : c.L; // the tokens of the reference
    std::vector<double> alpha((size_t)n * H), beta(alpha.size());
    std::vector<float> a(alpha.size()), b(alpha.size()), abf((size_t)n * H * 3);
    for (int t = 0; t < n; ++t)
      for (int h = 0; h < H; ++h) {
        a[(size_t)t * H + h] = cpux::from_bf16(c.ab.map<uint16_t *>()[t * ab_row + h]);
        b[(size_t)t * H + h] = cpux::from_bf16(c.ab.map<uint16_t *>()[t * ab_row + H + h]);
        alpha[(size_t)t * H + h] = a[(size_t)t * H + h];
        beta[(size_t)t * H + h] = b[(size_t)t * H + h];
      }
    std::vector<double> S64(c.S0.begin(), c.S0.end()), o64;
    ref64(c.qkv.map<uint16_t *>(), alpha, beta, A, dt, n, S64, o64);
    for (double &x : o64) x = round_bf16(x); // the model's o is bf16

    // 1. one cold call
    load_state(c);
    npu.runlist("one_" + key).run_ms();
    std::vector<double> o, S;
    read_back(c, o, S);
    const uint64_t hash_o = fnv(c.o.map<uint16_t *>(), (size_t)n * O_ROW * 2),
                   hash_s = fnv(c.S.map<float *>(), kStateFloats * 4);
    const Err eo = compare(o, o64), es = compare(S, S64);
    const size_t bad = count_bad(o) + count_bad(S);
    // LvV: the o rows V .. L - 1 are zeros; o (rows < V) and S are the bits of a call of V tokens
    size_t nonzero = 0;
    bool same_bits = true;
    if (c.V) {
      for (size_t i = (size_t)c.V * O_ROW; i < (size_t)c.L * O_ROW; ++i) nonzero += c.o.map<uint16_t *>()[i] != 0;
      load_state(c);
      npu.runlist("exact_" + key).run_ms();
      c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      same_bits = fnv(c.o.map<uint16_t *>(), (size_t)n * O_ROW * 2) == hash_o &&
                  fnv(c.S.map<float *>(), kStateFloats * 4) == hash_s;
    }
    if (std::getenv("GP_DIAG")) { // debug: rel L2 of o by token, by v head and by v column of a unit
      auto rel_of = [&](auto pick) {
        double d = 0, r = 0;
        for (size_t i = 0; i < o.size(); ++i)
          if (pick(i)) d += (o[i] - o64[i]) * (o[i] - o64[i]), r += o64[i] * o64[i];
        return std::sqrt(d / (r + 1e-300));
      };
      std::printf("diag o by token:");
      for (int t = 0; t < std::min(c.L, 40); ++t) std::printf(" %.0e", rel_of([&](size_t i) { return (int)(i / O_ROW) == t; }));
      std::printf("\ndiag o by head:");
      for (int h = 0; h < H; ++h) std::printf(" %.0e", rel_of([&](size_t i) { return (int)(i % O_ROW) / VD == h; }));
      std::printf("\ndiag o by column of a unit:");
      for (int v = 0; v < 64; ++v) std::printf(" %.0e", rel_of([&](size_t i) { return (int)(i % 64) == v; }));
      std::printf("\n");
    }
    // the fp32 scaled model of the old kernel (printed only): cpux has the 35B's heads only
    Err e32o{0, NAN}, e32s{0, NAN}, e32ref{0, NAN}; // NaN: not run (L above 4096, or not the 35B's heads)
    if (n <= 4096 && H == LIN_V_HEADS && QKH == LIN_V_HEADS / 2) {
      std::vector<float> S1 = c.S0;
      std::vector<uint16_t> o32((size_t)n * O_ROW);
      cpux::decay_beta(a.data(), b.data(), A.data(), dt.data(), n, abf.data());
      cpux::gdn_recurrence(c.qkv.map<uint16_t *>(), abf.data(), n, true, S1.data(), o32.data());
      std::vector<double> o32d(o32.size()), S32d(S1.begin(), S1.end());
      for (size_t i = 0; i < o32.size(); ++i) o32d[i] = bf(o32[i]);
      e32o = compare(o, o32d), e32s = compare(S, S32d), e32ref = compare(o32d, o64);
    }
    bool ok = eo.ok() && es.ok() && !bad && !nonzero && same_bits;

    // 2. three calls (1 cold + 2 reruns) on the same state
    Err ro{1, 0}, rs{1, 0};
    if (c.L <= 256) {
      load_state(c);
      npu.runlist("rep_" + key).run_ms();
      read_back(c, o, S);
      std::vector<double> Sr(c.S0.begin(), c.S0.end()), orr;
      for (int i = 0; i < 3; ++i) ref64(c.qkv.map<uint16_t *>(), alpha, beta, A, dt, n, Sr, orr);
      for (double &x : orr) x = round_bf16(x);
      ro = compare(o, orr);
      rs = compare(S, Sr);
      ok = ok && ro.ok() && rs.ok() && !count_bad(o) && !count_bad(S);
    }

    // 3. timing: 1 cold + calls reruns; run once untimed, poison o, run timed
    npu_utils::npu_runlist &many = npu.runlist("many_" + key);
    load_state(c);
    many.run_ms();
    std::memset(c.o.map<char *>(), 0xff, (size_t)c.Lp * O_ROW * 2);
    c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const int ncalls = calls_of(c.L);
    const double us = many.run_ms() * 1000 / many.size();
    read_back(c, o, S);
    const uint64_t hash_o2 = fnv(c.o.map<uint16_t *>(), (size_t)n * O_ROW * 2),
                   hash_s2 = fnv(c.S.map<float *>(), kStateFloats * 4);
    size_t poison = 0;
    for (size_t i = 0; i < (size_t)c.L * O_ROW; ++i) poison += c.o.map<uint16_t *>()[i] == 0xffff; // all L rows
    ok = ok && !count_bad(o) && !count_bad(S) && !poison;
    fails += !ok;
    if (c.V)
      std::printf("gdn_prefill L %5s  valid %d of %d: o rows past V nonzero %zu, o and S %s the bits of a call of %d\n",
                  name.c_str(), c.V, c.L, nonzero, same_bits ? "==" : "!=", c.V);
    std::printf("gdn_prefill L %5s  o cos %.7f rel %.2e  S cos %.7f rel %.2e  NaN %zu  3 calls o %.2e S %.2e  %s\n"
                "         (fp32 model: o vs it %.2e, S vs it %.2e; it vs fp64 %.2e)  %9.1f us/call "
                "(1 cold + %d rerun)  %.3f us/token\n",
                name.c_str(), eo.cos, eo.rel, es.cos, es.rel, bad, ro.rel, rs.rel, ok ? "PASS" : "FAIL", e32o.rel, e32s.rel,
                e32ref.rel, us, ncalls, us / c.L);
    // the bits of o (L rows) and S: after the cold call, and after the timed runlist (1 cold + reruns)
    std::printf("         hash L %5s  cold o %016llx S %016llx  runlist o %016llx S %016llx\n", name.c_str(),
                (unsigned long long)hash_o, (unsigned long long)hash_s, (unsigned long long)hash_o2,
                (unsigned long long)hash_s2);
  }
  return fails ? 1 : 0;
}
