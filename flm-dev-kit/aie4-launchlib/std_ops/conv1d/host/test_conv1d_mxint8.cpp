//===- test_conv1d_mxint8.cpp - the conv1d_mxint8 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random x (MX36: fp32 values made MX by common/mxint8_ref.hpp round_mx36), w and state; conv1d_mxint8 on the NPU
// (12 cores). The reference models the kernel bit for bit: x as its exact bf16 values, the fp32 steps of
// kernel/conv1d_mxint8.cc in their order (fused mac, FTZ, the VEXP2 table host/exp2_t12.hpp, the 1 / d seed and the
// cubic step), then the fp32 y through common/mxint8_ref.hpp quantize + pack33 (no bf16 step).
// The function is the build's ACTIVATION (config.toml). Test both: make test, and
// make test CONFIG=$PWD/config_none.toml OP_BLD=$PWD/build/none (from conv1d_mxint8/).
// Per L:
//   1. one call with state_in == state_out (the engine's cache, in place): y and the new state, both checked;
//   2. one runlist of 1 cold call + N reruns (--rerun 0: N + 1 warm calls), state_in != state_out. It runs once
//      untimed, then y and state_out are poisoned (0xff), then R times timed; the output of the first timed run is
//      checked. us/call = time / (N + 1), the median of the R runs. No CPU work between the timed runs.
// At the end: one runlist with all the L one after the other, 3 times, all reruns; each output is checked again.
//
//   test_conv1d_mxint8.exe --package DIR [--L 1,2,3,..,65536] [--calls N] [--runs R] [--rerun 0|1]
//
// Pass: y bytes bit-exact (every block), state bit-exact, guard rows (one row after y and state_out) untouched.
// Quality (printed): the dequantized y against fp64 act(conv) of the MX36 x (cosine, rel L2), and against bf16(y).
// Layout (printed, if gdn_prefill_mxint8/build/gen has its params header): a y row is a qkv row of
// gdn_prefill_mxint8 (QKV_ROW_WORDS), and the counts of blocks that its identity-MMAC dequant does not take exactly
// (an exponent gap > 144 in a pair, or a denormal value): its test reference refuses those.
// An L with the suffix o (37o) has outliers: one x in 64 is 20..200 in size (sums beyond the exp2 range).
//
//===----------------------------------------------------------------------===//

#include "conv1d_mxint8_seq.hpp"
#include "cpu_ref.hpp"
#include "exp2_t12.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#if __has_include("gdn_prefill_mxint8_params.hpp")
#include "gdn_prefill_mxint8_params.hpp"
#define HAVE_GDN_MX 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

namespace cm = conv1d_mxint8;
using mxint8_ref::f2u;
using mxint8_ref::ftz;
using mxint8_ref::u2f;

namespace {

constexpr int C = cm::D, TAPS = cm::TAPS, STATE = cm::STATE_ROWS;
constexpr size_t YB = cm::Y_ROW_BYTES;

// fp32 steps of the kernel; volatile keeps each one a separate rounding
float fmul(float a, float b) { volatile float r = ftz(a) * ftz(b); return ftz(r); }
float fadd(float a, float b) { volatile float r = ftz(a) + ftz(b); return ftz(r); }
/// vmac.f / vmsc.f: one rounding of a b + c
float ffma(float a, float b, float c) { volatile float r = std::fmaf(ftz(a), ftz(b), ftz(c)); return ftz(r); }

/// VEXP2.fp32 of t (biased by 895). Table model, HW-checked for t - 895 in [-64, 64); below -64 the value is
/// below 2^-64, and 1 + e = 1 in fp32 for any e below 2^-25: 0 gives the same d.
float vexp2(float t) {
  const int64_t k = (int64_t)std::floor(((double)t - 895.0) * 2048.0);
  const int64_t n = k >> 11, f = k & 2047;
  if (n < -64) return 0.0f;
  return u2f((uint32_t)((n + 127) << 23) | ((uint32_t)EXP2_T12[f] << 11));
}

/// The kernel's y of one conv sum s (pass_d, rcy_put).
float act_core(float s) {
  if constexpr (cm::ACT == cm::ACT_NONE) return s;
  const float sv = std::max(s, -44.0f);
  const float t = ffma(sv, -1.4426950408889634f, 895.001f);
  const float d = fadd(vexp2(t), 1.0f);
  const float r0 = u2f((uint32_t)(0x7EF311C7 - (int32_t)f2u(d)));
  const float c = ffma(-d, r0, 1.0f);
  const float q = ffma(c, c, c);
  const float r = ffma(r0, q, r0);
  return fmul(s, r);
}

float from_bf16(uint16_t b) { return u2f((uint32_t)b << 16); }

/// The reference: the kernel's fp32 y of L rows (x: the bf16 values of the MX36 x), and the state (in place).
void conv_ref(const uint16_t *x, const uint16_t *w, int L, uint16_t *state, float *y) {
  std::vector<uint16_t> xs((size_t)(L + STATE) * C);
  std::memcpy(xs.data(), state, (size_t)STATE * C * 2);
  std::memcpy(xs.data() + (size_t)STATE * C, x, (size_t)L * C * 2);
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t)
    for (int ch = 0; ch < C; ++ch) {
      float s = fmul(from_bf16(w[ch]), from_bf16(xs[(size_t)t * C + ch]));
      for (int k = 1; k < TAPS; ++k)
        s = ffma(from_bf16(w[(size_t)k * C + ch]), from_bf16(xs[(size_t)(t + k) * C + ch]), s);
      y[(size_t)t * C + ch] = act_core(s);
    }
  std::memcpy(state, xs.data() + (size_t)L * C, (size_t)STATE * C * 2);
}

/// fp32 y rows -> MXINT8 rows (Y_ROW_BYTES each).
void quantize_rows(const float *y, int L, uint8_t *out) {
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t) {
    std::vector<int8_t> m(C);
    std::vector<uint8_t> E(C / 32);
    mxint8_ref::quantize(y + (size_t)t * C, C, m.data(), E.data());
    mxint8_ref::pack33(m.data(), E.data(), C, out + (size_t)t * YB);
  }
}

/// MXINT8 rows -> fp32 values.
void dequantize_rows(const uint8_t *q, int L, std::vector<float> &v) {
  v.resize((size_t)L * C);
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t) {
    std::vector<int8_t> m(C);
    std::vector<uint8_t> E(C / 32);
    for (int b = 0; b < C / 32; ++b) {
      const uint8_t *blk = q + (size_t)t * YB + (size_t)b * 33;
      E[b] = blk[0];
      std::memcpy(m.data() + b * 32, blk + 1, 32);
    }
    mxint8_ref::dequantize(m.data(), E.data(), C, v.data() + (size_t)t * C);
  }
}

/// Blocks of the NPU y that differ from the reference.
size_t blocks_off(const uint8_t *a, const uint8_t *b, int L) {
  size_t n = 0;
  for (size_t i = 0; i < (size_t)L * C / 32; ++i) n += std::memcmp(a + i * 33, b + i * 33, 33) != 0;
  return n;
}

/// FNV-1a 64 of a byte range.
uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
  return h;
}

/// All bytes of [p, p + n) are 0xff (a guard row nobody wrote).
bool untouched(const void *p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (((const uint8_t *)p)[i] != 0xff) return false;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,3,4,5,6,7,8,9,37,37o,100,256,256o,1023,2048,4095,4096,4097,8192,16384,65536";
  int calls = 100, runs = 5, rerun = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
  }
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  std::vector<int> lens;
  std::vector<bool> outlier;
  std::stringstream ss(Ls);
  for (std::string s; std::getline(ss, s, ',');) {
    lens.push_back(std::stoi(s));
    outlier.push_back(s.back() == 'o');
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::printf("conv1d_mxint8: D %d, TAPS %d, ACTIVATION %s, y row %zu B, core widths %d %d %d\n", C, TAPS,
              cm::ACTIVATION, YB, cm::COL_WIDTH[0], cm::COL_WIDTH[1], cm::COL_WIDTH[2]);
#ifdef HAVE_GDN_MX
  const bool layout_ok = (size_t)gdn_prefill_mxint8::QKV_ROW_WORDS * 4 == YB;
  std::printf("layout: y row %zu B, gdn_prefill_mxint8 qkv row %zu B: %s\n", YB,
              (size_t)gdn_prefill_mxint8::QKV_ROW_WORDS * 4, layout_ok ? "same" : "DIFFERENT");
#else
  const bool layout_ok = true;
  std::printf("layout: gdn_prefill_mxint8_params.hpp not found (build gdn_prefill_mxint8 first): not checked\n");
#endif
  struct Case {
    int L;
    bool outliers;
    xrt::bo x, w, state, y, state_out;
    std::vector<uint16_t> state0, xbf; // xbf: the bf16 values of the MX36 x
    uint64_t hash = 0; // of the timed y
  };
  std::vector<Case> cases;
  std::vector<npu_utils::npu_app> timed_apps;
  std::uniform_real_distribution<float> ud(0, 1);
  for (size_t li = 0; li < lens.size(); ++li) {
    const int L = lens[li];
    // y and state_out: one guard row after the data
    Case c{L, outlier[li], xrt::ext::bo{device, (size_t)L * cm::X_ROW_BYTES}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
           xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)(L + 1) * YB},
           xrt::ext::bo{device, (size_t)(STATE + 1) * C * 2}, {}};
    {
      std::vector<float> xf((size_t)L * C), xd((size_t)L * C);
      for (float &v : xf) {
        v = nd(gen);
        if (c.outliers && ud(gen) < 1.0f / 64) v = (ud(gen) < 0.5f ? -1 : 1) * (20 + 180 * ud(gen));
      }
      mxint8_ref::round_mx36(xf.data(), xf.size(), c.x.map<uint8_t *>(), xd.data());
      c.xbf.resize(xd.size());
      for (size_t i = 0; i < xd.size(); ++i) c.xbf[i] = mxint8_ref::to_bf16(xd[i]); // exact
    }
    for (size_t i = 0; i < (size_t)TAPS * C; ++i) c.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
    c.state0.resize((size_t)STATE * C);
    for (auto &v : c.state0) v = cpux::to_bf16(nd(gen));
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    for (xrt::bo *b : {&c.x, &c.w, &c.state}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(std::format("inplace_{}{}", L, c.outliers ? "o" : ""))
        .add(npu.create_app(std::make_unique<cm::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                           Bind{2, 0})),
             {c.x, c.w, c.state, c.y});
    auto meta = std::make_unique<cm::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0});
    meta->rerun = rerun != 0;
    const npu_utils::npu_app app = npu.create_app(std::move(meta));
    for (int i = 0; i <= calls_of(L); ++i)
      npu.runlist(std::format("timed_{}{}", L, c.outliers ? "o" : "")).add(app, {c.x, c.w, c.state, c.y, c.state_out});
    timed_apps.push_back(app);
    cases.push_back(std::move(c));
  }
  for (int i = 0; i < 3; ++i)
    for (size_t k = 0; k < cases.size(); ++k) {
      Case &c = cases[k];
      npu.runlist("mixed").add(timed_apps[k], {c.x, c.w, c.state, c.y, c.state_out});
    }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = !layout_ok;
  std::vector<std::vector<uint8_t>> refs(cases.size());
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    Case &c = cases[ci];
    const size_t n = (size_t)c.L * C, nb = (size_t)c.L * YB;
    const char *tag = c.outliers ? "o" : " ";
    // the reference (state updated in place), the fp64 one, and the bf16 conv1d one (std::exp)
    std::vector<float> yf(n);
    std::vector<uint16_t> st = c.state0;
    conv_ref(c.xbf.data(), c.w.map<uint16_t *>(), c.L, st.data(), yf.data());
    std::vector<uint8_t> &ref = refs[ci];
    ref.resize(nb);
    quantize_rows(yf.data(), c.L, ref.data());
    std::vector<double> ref64(n);
    {
      const uint16_t *x = c.xbf.data(), *w = c.w.map<uint16_t *>();
#pragma omp parallel for num_threads(16)
      for (int t = 0; t < c.L; ++t)
        for (int ch = 0; ch < C; ++ch) {
          double s = 0;
          for (int k = 0; k < TAPS; ++k) {
            const int row = t + k;
            const double v = row < STATE ? from_bf16(c.state0[(size_t)row * C + ch])
                                         : from_bf16(x[(size_t)(row - STATE) * C + ch]);
            s += (double)from_bf16(w[(size_t)k * C + ch]) * v;
          }
          ref64[(size_t)t * C + ch] = cm::ACT == cm::ACT_SILU ? s / (1.0 + std::exp(-s)) : s;
        }
    }

    // 1. in place
    std::memset(c.y.map<char *>(), 0xff, nb + YB);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(std::format("inplace_{}{}", c.L, tag[0] == 'o' ? "o" : "")).run_ms();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t off1 = blocks_off(c.y.map<uint8_t *>(), ref.data(), c.L);
    const bool st1_bad = std::memcmp(c.state.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard1_bad = !untouched(c.y.map<uint8_t *>() + nb, YB);
    const bool ok1 = !off1 && !st1_bad && !guard1_bad;

    // 2. timed rerun runlist (state_in is the in-place output now: restore it)
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    c.state.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu_utils::npu_runlist &timed = npu.runlist(std::format("timed_{}{}", c.L, tag[0] == 'o' ? "o" : ""));
    timed.run_ms();
    std::memset(c.y.map<char *>(), 0xff, nb + YB); // a timed run that writes nothing fails
    std::memset(c.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    double us = timed.run_ms() * 1000 / timed.size();
    std::vector<double> all{us};
    for (int r = 1; r < runs; ++r) all.push_back(timed.run_ms() * 1000 / timed.size());
    std::sort(all.begin(), all.end());
    us = all[all.size() / 2];
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE); // all timed runs write the same bytes
    c.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *yq = c.y.map<uint8_t *>();
    const size_t off2 = blocks_off(yq, ref.data(), c.L);
    const bool st2_bad = std::memcmp(c.state_out.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard2_bad = !untouched(yq + nb, YB) ||
                            !untouched(c.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
    const bool ok2 = !off2 && !st2_bad && !guard2_bad;
    if (off2) { // the first blocks that differ
      int shown = 0;
      for (size_t i = 0; i < n / 32 && shown < 6; ++i)
        if (std::memcmp(yq + i * 33, ref.data() + i * 33, 33)) {
          std::printf("  row %zu block %zu: E got %u ref %u, m0 got %d ref %d\n", i / (C / 32), i % (C / 32),
                      yq[i * 33], ref[i * 33], (int8_t)yq[i * 33 + 1], (int8_t)ref[i * 33 + 1]);
          ++shown;
        }
    }
    // quality of the NPU y: the dequantized values against fp64 and against the bf16 y of conv1d (the kernel's)
    std::vector<float> v;
    dequantize_rows(yq, c.L, v);
    double num = 0, den = 0, dot = 0, nn = 0, numb = 0, denb = 0;
    size_t nan = 0, gap = 0, inexact = 0;
    for (size_t i = 0; i < n; ++i) {
      const double a = v[i], b = from_bf16(mxint8_ref::to_bf16(yf[i]));
      num += (a - ref64[i]) * (a - ref64[i]), den += ref64[i] * ref64[i], dot += a * ref64[i], nn += a * a;
      numb += (a - b) * (a - b), denb += b * b;
      nan += !std::isfinite(a);
      inexact += v[i] != 0 && std::fabs(v[i]) < 0x1p-126f;
    }
    for (size_t j = 0; j < n / 64; ++j) gap += std::abs((int)yq[2 * j * 33] - (int)yq[(2 * j + 1) * 33]) > 144;
    fails += !ok1 + !ok2 + (nan != 0);
    c.hash = fnv1a(yq, nb);
    const double gbs = (double)c.L * (cm::X_ROW_BYTES + YB) / (us * 1e3);
    std::printf("L %5d%s inplace %s (blocks off %zu, state %s)  timed %s: blocks off %zu  state %s  guard %s  "
                "deq vs fp64: cos %.7f rel %.2e  vs bf16(y): rel %.2e  NaN %zu  gdn: gap %zu denorm %zu  "
                "y hash %016llx  %8.1f us/call %6.1f GB/s (median of %d; 1 cold + %d %s)\n",
                c.L, tag, ok1 ? "PASS" : "FAIL", off1, st1_bad ? "DIFF" : "exact", ok2 ? "PASS" : "FAIL", off2,
                st2_bad ? "DIFF" : "exact", guard2_bad ? "HIT" : "ok", dot / std::sqrt(nn * den),
                std::sqrt(num / den), std::sqrt(numb / denb), nan, gap, inexact, (unsigned long long)c.hash, us, gbs,
                runs, calls_of(c.L), rerun ? "rerun" : "warm");
  }
  // The mixed runlist: every L after every other L as a rerun. The same y bits and state as the timed run.
  for (Case &c : cases) {
    std::memset(c.y.map<char *>(), 0xff, (size_t)(c.L + 1) * YB);
    std::memset(c.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  npu.runlist("mixed").run_ms();
  int mixed_bad = 0;
  for (Case &c : cases) {
    const size_t nb = (size_t)c.L * YB;
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const bool bad = fnv1a(c.y.map<uint8_t *>(), nb) != c.hash || !untouched(c.y.map<uint8_t *>() + nb, YB) ||
                     std::memcmp(c.state_out.map<uint16_t *>(), c.xbf.data() + (size_t)(c.L - STATE) * C,
                                 c.L >= STATE ? (size_t)STATE * C * 2 : 0) != 0;
    if (bad) std::printf("mixed: L %d%s differs from its timed run\n", c.L, c.outliers ? "o" : "");
    mixed_bad += bad;
  }
  std::printf("mixed runlist (%zu calls, %s): %s\n", npu.runlist("mixed").size(), rerun ? "rerun" : "warm",
              mixed_bad ? "FAIL" : "PASS");

  // valid < L tests: verify bit-exact y[0..valid-1] & y[0..min(L, ceil32(valid))-1], bit-exact state_out at valid, and guards.
  int valid_bad = 0;
  {
    struct VCase {
      int L, valid;
      xrt::bo x, w, state_in, state_ip, y, state_out;
      std::vector<uint16_t> state0, xbf;
    };
    npu_utils::npu_app_manager vnpu(device, package);
    std::vector<VCase> vcases;
    for (auto [L, V] : std::vector<std::pair<int, int>>{{128, 37}, {512, 300}, {64, 37}, {32, 3}, {32, 2}}) {
      VCase vc{L, V, xrt::ext::bo{device, (size_t)L * cm::X_ROW_BYTES}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
               xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)STATE * C * 2},
               xrt::ext::bo{device, (size_t)(L + 1) * YB}, xrt::ext::bo{device, (size_t)(STATE + 1) * C * 2}, {}, {}};
      std::vector<float> xf((size_t)L * C), xd((size_t)L * C);
      for (float &v : xf) v = nd(gen);
      mxint8_ref::round_mx36(xf.data(), xf.size(), vc.x.map<uint8_t *>(), xd.data());
      vc.xbf.resize(xd.size());
      for (size_t i = 0; i < xd.size(); ++i) vc.xbf[i] = mxint8_ref::to_bf16(xd[i]);
      for (size_t i = 0; i < (size_t)TAPS * C; ++i) vc.w.map<uint16_t *>()[i] = cpux::to_bf16(0.5f * nd(gen));
      vc.state0.resize((size_t)STATE * C);
      for (auto &sv : vc.state0) sv = cpux::to_bf16(nd(gen));
      std::memcpy(vc.state_in.map<uint16_t *>(), vc.state0.data(), vc.state0.size() * 2);
      std::memcpy(vc.state_ip.map<uint16_t *>(), vc.state0.data(), vc.state0.size() * 2);
      for (xrt::bo *b : {&vc.x, &vc.w, &vc.state_in, &vc.state_ip}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const std::string tag = std::format("{}_{}", L, V);
      vnpu.runlist("vip_" + tag)
          .add(vnpu.create_app(std::make_unique<cm::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                              Bind{2, 0}, V)),
               {vc.x, vc.w, vc.state_ip, vc.y});
      auto meta = std::make_unique<cm::metadata>(L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0}, Bind{4, 0}, V);
      meta->rerun = rerun != 0;
      const npu_utils::npu_app app = vnpu.create_app(std::move(meta));
      for (int i = 0; i <= 8; ++i)
        vnpu.runlist("vrep_" + tag).add(app, {vc.x, vc.w, vc.state_in, vc.y, vc.state_out});
      vnpu.runlist("vmix").add(app, {vc.x, vc.w, vc.state_in, vc.y, vc.state_out});
      vcases.push_back(std::move(vc));
    }
    vnpu.build();
    for (VCase &vc : vcases) {
      const int n_run = std::min(vc.L, (vc.valid + 31) / 32 * 32);
      std::vector<float> yf((size_t)n_run * C), yv((size_t)vc.valid * C);
      std::vector<uint16_t> st_n = vc.state0, st_v = vc.state0;
      conv_ref(vc.xbf.data(), vc.w.map<uint16_t *>(), n_run, st_n.data(), yf.data());
      conv_ref(vc.xbf.data(), vc.w.map<uint16_t *>(), vc.valid, st_v.data(), yv.data());
      std::vector<uint8_t> ref_q((size_t)n_run * YB);
      quantize_rows(yf.data(), n_run, ref_q.data());

      const std::string tag = std::format("{}_{}", vc.L, vc.valid);
      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * YB);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vnpu.runlist("vip_" + tag).run_ms();
      vc.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      vc.state_ip.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const size_t off1_v = blocks_off(vc.y.map<uint8_t *>(), ref_q.data(), vc.valid);
      const size_t off1_n = blocks_off(vc.y.map<uint8_t *>(), ref_q.data(), n_run);
      const bool st1_bad = std::memcmp(vc.state_ip.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g1_bad = !untouched(vc.y.map<uint8_t *>() + (size_t)n_run * YB, (size_t)(vc.L + 1 - n_run) * YB);

      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * YB);
      std::memset(vc.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vnpu.runlist("vrep_" + tag).run_ms();
      vc.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const size_t off2_v = blocks_off(vc.y.map<uint8_t *>(), ref_q.data(), vc.valid);
      const size_t off2_n = blocks_off(vc.y.map<uint8_t *>(), ref_q.data(), n_run);
      const bool st2_bad = std::memcmp(vc.state_out.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g2_bad = !untouched(vc.y.map<uint8_t *>() + (size_t)n_run * YB, (size_t)(vc.L + 1 - n_run) * YB) ||
                          !untouched(vc.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
      const bool ok = !off1_v && !off1_n && !st1_bad && !g1_bad && !off2_v && !off2_n && !st2_bad && !g2_bad;
      std::printf("valid<L (%4d, valid %3d, n %3d): %s  blocks off %zu/%zu  state %s/%s  guard %s\n",
                  vc.L, vc.valid, n_run, ok ? "PASS" : "FAIL", off1_n, off2_n,
                  st1_bad ? "DIFF" : "exact", st2_bad ? "DIFF" : "exact", (g1_bad || g2_bad) ? "HIT" : "ok");
      valid_bad += !ok;
    }
    for (VCase &vc : vcases) {
      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * YB);
      std::memset(vc.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    vnpu.runlist("vmix").run_ms();
    vnpu.runlist("vmix").run_ms();
    for (VCase &vc : vcases) {
      std::vector<float> yv((size_t)vc.valid * C);
      std::vector<uint16_t> st_v = vc.state0;
      conv_ref(vc.xbf.data(), vc.w.map<uint16_t *>(), vc.valid, st_v.data(), yv.data());
      vc.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      valid_bad += std::memcmp(vc.state_out.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
    }
  }
  std::printf("%s\n", fails + mixed_bad + valid_bad ? "FAIL" : "ALL PASS");
  return fails + mixed_bad + valid_bad ? 1 : 0;
}
