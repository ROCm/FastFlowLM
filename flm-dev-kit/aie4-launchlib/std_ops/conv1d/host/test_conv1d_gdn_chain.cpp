//===- test_conv1d_gdn_chain.cpp - conv1d_mxint8 then gdn_prefill_mxint8 in one runlist -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The edge conv1d_mxint8 -> gdn_prefill_mxint8 (y = qkv: MX33 rows of 33 B blocks) in one runlist.
// Per L: random MX33 x, w, conv state, ab, A, dt and S.
//   chain: one runlist: conv1d_mxint8 (x -> y, conv state in place), then gdn_prefill_mxint8 (y -> o, S in place);
//   split: conv1d_mxint8 alone, then gdn_prefill_mxint8 alone (2 runlists), on copies of the same inputs.
// Pass: the y, conv state, o and S bytes of the chain = the split ones; the chain o and S against the fp32 CPU chain
// (the conv in fp64 on the MX33 x values, act, bf16, MX blocks by the reference rule, then the fp32 recurrence of
// test_gdn_prefill_mxint8 on the dequantized y, as its gate):
// o cos >= 0.999, rel L2 <= 3e-2 (mxint8_ref::check). S: cos >= 0.9999, rel L2 <= 1e-2 against the fp32 recurrence
// on the NPU y (the gdn gate); S against the CPU chain is info (the conv y MX error adds about 1e-2, HW run 2026-11-25).
// Time: the chain runlist of 1 cold + N reruns (pairs), us a pair, the median of R runs. No CPU work between them.
//
//   test_conv1d_gdn_chain.exe --package DIR [--L 1,37,256,2048] [--calls N] [--runs R]
//
//===----------------------------------------------------------------------===//

#include "conv1d_mxint8_seq.hpp"
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_mxint8_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <vector>

namespace {

namespace cm = conv1d_mxint8;
namespace mx = gdn_prefill_mxint8;
constexpr int H = mx::V_HEADS, QKH = mx::QK_HEADS, KD = mx::DK, VD = mx::DV, KVD = KD * VD;
constexpr int CV = 2 * QKH * KD + H * VD, OV = H * VD;
constexpr int C = cm::D, TAPS = cm::TAPS, DILATION = cm::DILATION, STATE = cm::STATE_ROWS;
constexpr size_t YB = cm::Y_ROW_BYTES, XRB = cm::X_ROW_BYTES, OB = (size_t)mx::O_ROW_WORDS * 4;
constexpr size_t NS = (size_t)H * KVD;
static_assert(C == CV, "the conv1d_mxint8 channel count D must match gdn qkv channels");
static_assert(gdn_decode::V_HEADS == H && gdn_decode::D == mx::D, "ab_w comes from gdn_decode::pack_ab_w");

float fb(uint16_t b) { return cpux::from_bf16(b); }

/// The fp32 recurrence of test_gdn_prefill_mxint8 (ref32) on fp32 rows: S [H][KD][VD] in place, o [L][OV].
void ref32(const float *qkv, const std::vector<float> &alpha, const std::vector<float> &beta,
           const std::vector<float> &A, const std::vector<float> &dt, int L, std::vector<float> &S, std::vector<float> &o) {
  constexpr float q_scale = 0.08837890625f; // bf16(1 / sqrt(128)), the constant of the op
  o.assign((size_t)L * OV, 0.0f);
#pragma omp parallel for num_threads(16) schedule(static)
  for (int h = 0; h < H; ++h) {
    const int m = h / mx::GROUP;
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

/// MX33 o rows [0, rows) -> fp32 values.
std::vector<float> deq_o(const uint8_t *o, size_t rows) {
  std::vector<float> y(rows * OV);
#pragma omp parallel for num_threads(16) schedule(static)
  for (size_t t = 0; t < rows; ++t) {
    std::vector<int8_t> m(OV);
    std::vector<uint8_t> E(OV / 32);
    mxint8_ref::unpack33(o + t * OB, OV, m.data(), E.data());
    mxint8_ref::dequantize(m.data(), E.data(), OV, y.data() + t * OV);
  }
  return y;
}

bool same(xrt::bo &a, xrt::bo &b, size_t n) {
  a.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  b.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  return std::memcmp(a.map<uint8_t *>(), b.map<uint8_t *>(), n) == 0;
}

} // namespace

int main(int argc, char **argv) {
  if constexpr (YB != (size_t)mx::QKV_ROW_WORDS * 4) {
    std::printf("SKIP: gdn_prefill_mxint8 QKV_ROW_WORDS * 4 (%zu B) != conv1d_mxint8 Y_ROW_BYTES (%zu B)\n",
                (size_t)mx::QKV_ROW_WORDS * 4, YB);
    return 0;
  }
  std::string package, Ls = "1,37,256,2048";
  int calls = 50, runs = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
  }
  std::vector<int> lens;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');) lens.push_back(std::stoi(s));
  }
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(11);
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
  std::printf("conv1d_mxint8 -> gdn_prefill_mxint8: D %d, ACTIVATION %s, y row %zu B, o row %zu B\n", C,
              cm::ACTIVATION, YB, OB);
  struct Case {
    int L, Lp, Lc;
    xrt::bo x, w, ab, st[2], y[2], S[2], o[2]; // [0]: chain, [1]: split
    std::vector<uint16_t> xbf, st0;
    std::vector<float> S0;
  };
  std::vector<Case> cases;
  for (const int L : lens) {
    const int Lp = (L + mx::T - 1) / mx::T * mx::T, Lc = (L + mx::CHUNK - 1) / mx::CHUNK * mx::CHUNK;
    Case c{L, Lp, Lc, xrt::ext::bo{device, (size_t)L * XRB}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
           xrt::ext::bo{device, (size_t)Lp * 2 * H * 2}};
    for (int i = 0; i < 2; ++i) {
      c.st[i] = xrt::ext::bo{device, (size_t)STATE * C * 2};
      c.y[i] = xrt::ext::bo{device, (size_t)Lp * YB};
      c.S[i] = xrt::ext::bo{device, NS * 4};
      c.o[i] = xrt::ext::bo{device, (size_t)Lc * OB};
    }
    std::vector<float> xf((size_t)L * C), xd((size_t)L * C);
    for (float &v : xf) v = nd(gen);
    mxint8_ref::round_mx33(xf.data(), xf.size(), c.x.map<uint8_t *>(), xd.data());
    c.xbf.resize(xd.size());
    for (size_t i = 0; i < xd.size(); ++i) c.xbf[i] = cpux::to_bf16(xd[i]); // exact
    for (size_t i = 0; i < (size_t)TAPS * C; ++i) c.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
    c.st0.resize((size_t)STATE * C);
    for (auto &v : c.st0) v = cpux::to_bf16(nd(gen));
    for (int t = 0; t < Lp; ++t)
      for (int h = 0; h < H; ++h) {
        c.ab.map<uint16_t *>()[t * 2 * H + h] = t >= L ? 0x7fc0 : cpux::to_bf16(nd(gen) - 2.0f);
        c.ab.map<uint16_t *>()[t * 2 * H + H + h] = t >= L ? 0x7fc0 : cpux::to_bf16(1.5f * nd(gen));
      }
    c.S0.resize(NS);
    for (float &v : c.S0) v = 0.05f * nd(gen);
    for (xrt::bo *b : {&c.x, &c.w, &c.ab}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto conv_app = [&](int L) {
      auto m = std::make_unique<cm::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{2, 0});
      m->rerun = true;
      return npu.create_app(std::move(m));
    };
    const npu_utils::npu_app ca = conv_app(L), ga = npu.create_app(std::make_unique<mx::metadata>(
                                                   L, 2 * H, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0}));
    const std::string tag = std::to_string(L);
    npu.runlist("chain_" + tag).add(ca, {c.x, c.w, c.st[0], c.y[0]});
    npu.runlist("chain_" + tag).add(ga, {c.y[0], c.ab, abw, c.S[0], c.o[0]});
    npu.runlist("conv_" + tag).add(ca, {c.x, c.w, c.st[1], c.y[1]});
    npu.runlist("gdn_" + tag).add(ga, {c.y[1], c.ab, abw, c.S[1], c.o[1]});
    for (int i = 0; i <= calls_of(L); ++i)
    {
      npu.runlist("timed_" + tag).add(ca, {c.x, c.w, c.st[0], c.y[0]});
      npu.runlist("timed_" + tag).add(ga, {c.y[0], c.ab, abw, c.S[0], c.o[0]});
    }
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const std::string tag = std::to_string(c.L);
    for (int i = 0; i < 2; ++i) {
      std::memcpy(c.st[i].map<uint16_t *>(), c.st0.data(), c.st0.size() * 2);
      for (int h = 0; h < H; ++h)
        for (int k = 0; k < KD; ++k)
          for (int v = 0; v < VD; ++v) c.S[i].map<float *>()[gdn_state_at(h, k, v)] = c.S0[(size_t)h * KVD + k * VD + v];
      std::memset(c.y[i].map<char *>(), 0xff, (size_t)c.Lp * YB);
      std::memset(c.o[i].map<char *>(), 0xff, (size_t)c.Lc * OB);
      for (xrt::bo *b : {&c.st[i], &c.S[i], &c.y[i], &c.o[i]}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    npu.runlist("chain_" + tag).run_ms();
    npu.runlist("conv_" + tag).run_ms();
    npu.runlist("gdn_" + tag).run_ms();
    const bool y_ok = same(c.y[0], c.y[1], (size_t)c.L * YB), st_ok = same(c.st[0], c.st[1], c.st0.size() * 2);
    const bool o_ok = same(c.o[0], c.o[1], (size_t)c.Lc * OB), S_ok = same(c.S[0], c.S[1], NS * 4);

    // the fp32 CPU chain
    std::vector<float> y32((size_t)c.L * C);
    {
      const uint16_t *w = c.w.map<uint16_t *>();
#pragma omp parallel for num_threads(16)
      for (int t = 0; t < c.L; ++t)
        for (int ch = 0; ch < C; ++ch) {
          double s = 0;
          for (int k = 0; k < TAPS; ++k) {
            const int row = t + k * DILATION;
            const double v = row < STATE ? fb(c.st0[(size_t)row * C + ch]) : fb(c.xbf[(size_t)(row - STATE) * C + ch]);
            s += (double)fb(w[(size_t)k * C + ch]) * v;
          }
          y32[(size_t)t * C + ch] = (float)(cm::ACT == cm::ACT_SILU ? s / (1.0 + std::exp(-s)) : s);
        }
    }
    std::vector<float> alpha((size_t)c.L * H), beta((size_t)c.L * H), S32(c.S0), o32;
    for (int t = 0; t < c.L; ++t)
      for (int h = 0; h < H; ++h) {
        alpha[(size_t)t * H + h] = fb(c.ab.map<uint16_t *>()[t * 2 * H + h]);
        beta[(size_t)t * H + h] = fb(c.ab.map<uint16_t *>()[t * 2 * H + H + h]);
      }
    // gdn sees y as MX blocks: bf16(y32) -> MX (reference rule) -> fp32, as the gate of test_gdn_prefill_mxint8.
    for (float &v : y32) v = mxint8_ref::u2f((uint32_t)mxint8_ref::to_bf16(v) << 16);
    {
      std::vector<int8_t> m(y32.size());
      std::vector<uint8_t> E(y32.size() / 32);
      mxint8_ref::quantize(y32.data(), y32.size(), m.data(), E.data());
      mxint8_ref::dequantize(m.data(), E.data(), y32.size(), y32.data());
    }
    ref32(y32.data(), alpha, beta, A, dt, c.L, S32, o32);
    const std::vector<float> o_np = deq_o(c.o[0].map<uint8_t *>(), c.L);
    std::vector<float> S_np(NS);
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < KD; ++k)
        for (int v = 0; v < VD; ++v) S_np[(size_t)h * KVD + k * VD + v] = c.S[0].map<float *>()[gdn_state_at(h, k, v)];
    const std::string name = std::format("chain L {:>5}", c.L);
    const bool go = mxint8_ref::check((name + " o (MX33) vs fp32 chain").c_str(), o32.data(), o_np.data(),
                                      (size_t)c.L * OV, true);
    {
      const mxint8_ref::Score s = mxint8_ref::score(S32.data(), S_np.data(), NS);
      std::printf("%s info S (fp32) vs fp32 chain cos %.7f relL2 %.3e nonfinite %zu (info)\n",
                  name.c_str(), s.cos, s.rel_l2, s.nonfinite);
    }
    bool gs;
    {  // the S gate of gdn: the fp32 recurrence on the NPU y (dequantized MX33)
      const uint8_t *yb = c.y[0].map<uint8_t *>();
      std::vector<float> yn((size_t)c.L * C), Sn(c.S0), on;
      std::vector<int8_t> ym(yn.size());
      std::vector<uint8_t> yE(yn.size() / 32);
      mxint8_ref::unpack33(yb, yn.size(), ym.data(), yE.data());
      mxint8_ref::dequantize(ym.data(), yE.data(), yn.size(), yn.data());
      ref32(yn.data(), alpha, beta, A, dt, c.L, Sn, on);
      gs = mxint8_ref::check((name + " S (fp32) vs fp32 on NPU y").c_str(), Sn.data(), S_np.data(), NS, false);
      const mxint8_ref::Score sy = mxint8_ref::score(y32.data(), yn.data(), yn.size());
      std::printf("%s info y CPU MX vs NPU y cos %.7f relL2 %.3e nonfinite %zu (info)\n",
                  name.c_str(), sy.cos, sy.rel_l2, sy.nonfinite);
    }

    // time: the chain runlist (inputs as they are now; S and the conv state change from call to call)
    npu_utils::npu_runlist &timed = npu.runlist("timed_" + tag);
    timed.run_ms();
    std::vector<double> all;
    for (int r = 0; r < runs; ++r) all.push_back(timed.run_ms() * 1000 / (timed.size() / 2));
    std::sort(all.begin(), all.end());
    const bool ok = y_ok && st_ok && o_ok && S_ok && go && gs;
    fails += !ok;
    std::printf("%s: chain = split: y %s state %s o %s S %s; %8.1f us a pair (median of %d; 1 cold + %d reruns)  %s\n",
                name.c_str(), y_ok ? "same" : "DIFF", st_ok ? "same" : "DIFF", o_ok ? "same" : "DIFF",
                S_ok ? "same" : "DIFF", all[all.size() / 2], runs, calls_of(c.L), ok ? "PASS" : "FAIL");
  }
  std::printf("%s\n", fails ? "FAIL" : "ALL PASS");
  return fails ? 1 : 0;
}
