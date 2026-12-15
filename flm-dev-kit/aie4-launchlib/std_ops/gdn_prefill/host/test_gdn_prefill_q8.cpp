//===- test_gdn_prefill_q8.cpp - gdn_prefill_q8_1 HW test against fp32 ref -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Tests gdn_prefill_q8 (Q8_1 qkv in, Q8_1 o out, fp32 S in/out) across L = 1..32768,
// valid-row masks (LvV), and chained reruns (LxN).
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
#include "gdn_prefill_q8_1_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q8_1_ref.hpp"
#include "qwen_model.hpp"

namespace {

namespace q8 = gdn_prefill_q8;
constexpr int H = q8::V_HEADS, QKH = q8::QK_HEADS, KD = LIN_DK, VD = LIN_DV, KVD = LIN_DK * LIN_DV;
constexpr int CV = 2 * QKH * KD + H * VD;
constexpr int OV = H * VD;
constexpr size_t QKV_ROW_BYTES = (size_t)q8::QKV_ROW_WORDS * 4;
constexpr size_t O_ROW_BYTES = (size_t)q8::O_ROW_WORDS * 4;
constexpr size_t kStateFloats = (size_t)H * KVD;

static_assert(q8::DK == LIN_DK && q8::DV == LIN_DV && QKV_ROW_BYTES == (size_t)(CV / 256) * 288);
static_assert(O_ROW_BYTES == (size_t)(OV / 256) * 288);

void ref32(const float *qkv, const std::vector<float> &alpha, const std::vector<float> &beta,
           const std::vector<float> &A, const std::vector<float> &dt, int L, std::vector<float> &S,
           std::vector<float> &o) {
  constexpr float q_scale = 0.08837890625f;
  o.assign((size_t)L * OV, 0.0f);
#pragma omp parallel for num_threads(16) schedule(static)
  for (int h = 0; h < H; ++h) {
    const int m = h / q8::GROUP;
    float *st = S.data() + (size_t)h * KVD;
    std::vector<float> q(KD), k(KD), u(VD), sk(VD), out(VD);
    for (int t = 0; t < L; ++t) {
      const float *row = qkv + (size_t)t * CV;
      for (int is_k = 0; is_k < 2; ++is_k) {
        const float *src = row + is_k * QKH * KD + m * KD;
        float ss = 0;
        for (int i = 0; i < KD; ++i) ss += src[i] * src[i];
        const float inv = 1.0f / std::sqrt(ss + 1e-6f);
        for (int i = 0; i < KD; ++i) (is_k ? k : q)[i] = src[i] * inv * (is_k ? 1.0f : q_scale);
      }
      const float dtv = alpha[(size_t)t * H + h] + dt[h];
      const float sp = dtv > 20 ? dtv : std::log1p(std::exp(dtv));
      const float decay = std::exp(A[h] * sp), b = 1.0f / (1.0f + std::exp(-beta[(size_t)t * H + h]));
      const float *v = row + 2 * QKH * KD + h * VD;
      std::fill(sk.begin(), sk.end(), 0.0f);
      for (int i = 0; i < KD; ++i)
        for (int j = 0; j < VD; ++j) sk[j] += st[i * VD + j] * k[i];
      for (int j = 0; j < VD; ++j) u[j] = b * (v[j] - decay * sk[j]);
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

void gen_row(int ci, int t, float *x) {
  std::mt19937 g(0x9e3779b9u * (uint32_t)(ci + 1) + (uint32_t)t);
  std::normal_distribution<float> nd(0, 1);
  for (int i = 0; i < CV; ++i) x[i] = nd(g);
}

struct Metrics {
  double rel = 0, cos = 0;
  size_t bad = 0;
};

Metrics cmp(const float *a, const float *b, size_t n) {
  double num = 0, den = 0, dot = 0, aa = 0;
  size_t bad = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) {
      ++bad;
      continue;
    }
    const double x = a[i], y = b[i];
    num += (x - y) * (x - y);
    den += y * y;
    dot += x * y;
    aa += x * x;
  }
  return {den > 0 ? std::sqrt(num / den) : 0.0, (aa > 0 && den > 0) ? dot / std::sqrt(aa * den) : 1.0, bad};
}

}  // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,5,31,32,33,64,100,256,1024,2048,2048v1949,4096,4097,8192,32768,33x3,1024x2";
  int calls = 40, reps = 3;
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
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 6) : L >= 1024 ? std::min(calls, 15) : calls; };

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
    int ci, L, Lp, Lc;
    xrt::bo qkv, ab, S, o;
    std::vector<float> qkv_ref, alpha_ref, beta_ref, S0;
    int V = 0, N = 1;
    xrt::bo abw_v;
  };
  std::map<std::string, Case> cases;
  for (const std::string &name : list) {
    if (cases.count(name)) continue;
    const int ci = (int)cases.size(), L = std::stoi(name);
    const int Lp = (L + q8::T - 1) / q8::T * q8::T, Lc = (L + q8::CHUNK - 1) / q8::CHUNK * q8::CHUNK;
    Case c{ci, L, Lp, Lc, xrt::ext::bo{device, (size_t)Lp * QKV_ROW_BYTES},
           xrt::ext::bo{device, (size_t)Lp * 2 * H * 2}, xrt::ext::bo{device, kStateFloats * 4},
           xrt::ext::bo{device, (size_t)Lc * O_ROW_BYTES}, {}, {}, {}, {}};
    if (const size_t at = name.find('x'); at != std::string::npos) c.N = std::stoi(name.substr(at + 1));
    if (const size_t at = name.find('v'); at != std::string::npos) {
      c.V = std::stoi(name.substr(at + 1));
      c.abw_v = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
      std::memcpy(c.abw_v.map<uint32_t *>(), abw.map<uint32_t *>(), (size_t)H * gdn_decode::ABW_WORDS * 4);
      c.abw_v.map<int32_t *>()[q8::ABW_VALID] = c.V;
      c.abw_v.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const int used = c.V ? c.V : L;
    c.qkv_ref.resize((size_t)used * CV);
    uint8_t *qm = c.qkv.map<uint8_t *>();
#pragma omp parallel for num_threads(16) schedule(static)
    for (int t = 0; t < Lp; ++t) {
      if (t >= used) {
        std::memset(qm + (size_t)t * QKV_ROW_BYTES, 0x7f, QKV_ROW_BYTES);
        continue;
      }
      std::vector<float> x(CV);
      gen_row(ci, t, x.data());
      q8_1_ref::round_q8_1(x.data(), CV, qm + (size_t)t * QKV_ROW_BYTES, c.qkv_ref.data() + (size_t)t * CV);
    }
    c.alpha_ref.resize((size_t)used * H);
    c.beta_ref.resize((size_t)used * H);
    std::mt19937 ga(77 + ci);
    for (int t = 0; t < Lp; ++t)
      for (int h = 0; h < H; ++h) {
        const bool pad = t >= used;
        const uint16_t a_b = pad ? 0x7fc0 : cpux::to_bf16(nd(ga) - 2.0f);
        const uint16_t b_b = pad ? 0x7fc0 : cpux::to_bf16(1.5f * nd(ga));
        c.ab.map<uint16_t *>()[t * 2 * H + h] = a_b;
        c.ab.map<uint16_t *>()[t * 2 * H + H + h] = b_b;
        if (!pad) {
          c.alpha_ref[(size_t)t * H + h] = cpux::from_bf16(a_b);
          c.beta_ref[(size_t)t * H + h] = cpux::from_bf16(b_b);
        }
      }
    c.S0.resize(kStateFloats);
    for (size_t i = 0; i < kStateFloats; ++i) c.S0[i] = 0.05f * nd(ga);
    c.qkv.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.ab.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const xrt::bo &w = c.V ? c.abw_v : abw;
    for (int rr = 0; rr < 2; ++rr) {
      auto meta = std::make_unique<q8::metadata>(L, 2 * H, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0});
      meta->rerun = rr;
      apps.emplace(name + (rr ? "_rr" : ""), npu.create_app(std::move(meta)));
    }
    for (int i = 0; i < c.N; ++i)
      npu.runlist("one_" + name).add(apps.at(i ? name + "_rr" : name), {c.qkv, c.ab, w, c.S, c.o});
    if (c.N == 1)
      for (int i = 0; i <= calls_of(L); ++i)
        npu.runlist("many_" + name).add(apps.at(name + "_rr"), {c.qkv, c.ab, w, c.S, c.o});
    cases.emplace(name, std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  auto load_state = [&](Case &c) {
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) c.S.map<float *>()[gdn_state_at(h, k, v)] = c.S0[(size_t)h * KVD + k * VD + v];
    c.S.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  auto read_state = [&](Case &c) {
    c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<float> s(kStateFloats);
    const float *p = c.S.map<const float *>();
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) s[(size_t)h * KVD + k * VD + v] = p[gdn_state_at(h, k, v)];
    return s;
  };

  int fails = 0;
  for (const std::string &name : list) {
    Case &c = cases.at(name);
    const int used = c.V ? c.V : c.L;
    load_state(c);
    std::memset(c.o.map<char *>(), 0x5a, (size_t)c.Lc * O_ROW_BYTES);
    c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist("one_" + name).run_ms();
    c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

    std::vector<float> S_ref = c.S0, o_ref;
    for (int n = 0; n < c.N; ++n) ref32(c.qkv_ref.data(), c.alpha_ref, c.beta_ref, A, dt, used, S_ref, o_ref);

    std::vector<float> o_got((size_t)used * OV);
    const uint8_t *ob = c.o.map<const uint8_t *>();
#pragma omp parallel for num_threads(16) schedule(static)
    for (int t = 0; t < used; ++t) q8_1_ref::unpack_to_fp32(ob + (size_t)t * O_ROW_BYTES, OV, o_got.data() + (size_t)t * OV);

    size_t pad_nz = 0;
    for (size_t i = (size_t)used * O_ROW_BYTES; i < (size_t)c.Lc * O_ROW_BYTES; ++i) pad_nz += ob[i] != 0;

    const Metrics mo = cmp(o_got.data(), o_ref.data(), (size_t)used * OV);
    const std::vector<float> S_got = read_state(c);
    const Metrics ms = cmp(S_got.data(), S_ref.data(), kStateFloats);

    double med_us = 0;
    size_t timed_poison = 0;
    if (c.N == 1) {
      const int nc = calls_of(c.L);
      auto &rl = npu.runlist("many_" + name);
      std::vector<double> us;
      for (int r = 0; r < reps; ++r) {
        load_state(c);
        std::memset(c.o.map<char *>(), 0x5a, (size_t)c.Lc * O_ROW_BYTES);
        c.o.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        const double ms_t = rl.run_ms();
        us.push_back(ms_t * 1000.0 / (nc + 1));
      }
      c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint8_t *ob2 = c.o.map<const uint8_t *>();
      bool all_5a = true;
      for (size_t i = 0; i < O_ROW_BYTES; ++i) all_5a &= (ob2[i] == 0x5a);
      if (all_5a) timed_poison = 1;
      std::sort(us.begin(), us.end());
      med_us = us[us.size() / 2];
    }

    const bool ok = mo.cos >= 0.9999 && mo.rel <= 1.5e-2 && !mo.bad && ms.cos >= 0.9999 && ms.rel <= 1.0e-2 &&
                    !ms.bad && pad_nz == 0 && timed_poison == 0;
    fails += !ok;
    std::printf("  %-10s %s  o rel %.2e cos %.7f  S rel %.2e cos %.7f  pad_nz %zu",
                name.c_str(), ok ? "PASS" : "FAIL", mo.rel, mo.cos, ms.rel, ms.cos, pad_nz);
    if (c.N == 1) std::printf("  %.1f us (%.3f us/tok)", med_us, med_us / c.L);
    std::printf("\n");
  }
  std::printf("Summary: %d failures\n", fails);
  return fails != 0;
}
