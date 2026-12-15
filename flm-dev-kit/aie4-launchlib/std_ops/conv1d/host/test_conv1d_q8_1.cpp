//===- test_conv1d_q8_1.cpp - the conv1d_q8_1 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "conv1d_q8_1_seq.hpp"
#include "cpu_ref.hpp"
#include "exp2_t12.hpp"
#include "q8_1_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <vector>

namespace cm = conv1d_q8_1;
using q8_1_ref::f2u;
using q8_1_ref::ftz;
using q8_1_ref::u2f;

namespace {

constexpr int C = cm::D, TAPS = cm::TAPS, DILATION = cm::DILATION, STATE = cm::STATE_ROWS;
constexpr size_t YB = cm::Y_ROW_BYTES;

float fmul(float a, float b) { volatile float r = ftz(a) * ftz(b); return ftz(r); }
float fadd(float a, float b) { volatile float r = ftz(a) + ftz(b); return ftz(r); }
float ffma(float a, float b, float c) { volatile float r = std::fmaf(ftz(a), ftz(b), ftz(c)); return ftz(r); }

float vexp2(float t) {
  const int64_t k = (int64_t)std::floor(((double)t - 895.0) * 2048.0);
  const int64_t n = k >> 11, f = k & 2047;
  if (n < -64) return 0.0f;
  return u2f((uint32_t)((n + 127) << 23) | ((uint32_t)EXP2_T12[f] << 11));
}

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

void conv_ref(const uint16_t *x, const uint16_t *w, int L, uint16_t *state, float *y) {
  std::vector<uint16_t> xs((size_t)(L + STATE) * C);
  std::memcpy(xs.data(), state, (size_t)STATE * C * 2);
  std::memcpy(xs.data() + (size_t)STATE * C, x, (size_t)L * C * 2);
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t)
    for (int ch = 0; ch < C; ++ch) {
      float s = fmul(from_bf16(w[ch]), from_bf16(xs[(size_t)t * C + ch]));
      for (int k = 1; k < TAPS; ++k)
        s = ffma(from_bf16(w[(size_t)k * C + ch]), from_bf16(xs[(size_t)(t + k * DILATION) * C + ch]), s);
      y[(size_t)t * C + ch] = act_core(s);
    }
  std::memcpy(state, xs.data() + (size_t)L * C, (size_t)STATE * C * 2);
}

void quantize_rows(const float *y, int L, uint8_t *out) {
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t)
    q8_1_ref::round_q8_1(y + (size_t)t * C, C, out + (size_t)t * YB, nullptr);
}

void dequantize_rows(const uint8_t *q, int L, std::vector<float> &v) {
  v.resize((size_t)L * C);
#pragma omp parallel for num_threads(16) if (L > 4)
  for (int t = 0; t < L; ++t)
    q8_1_ref::unpack_to_fp32(q + (size_t)t * YB, C, v.data() + (size_t)t * C);
}

size_t groups_off(const uint8_t *a, const uint8_t *b, int L) {
  size_t n = 0;
  for (size_t i = 0; i < (size_t)L * C / 256; ++i) n += std::memcmp(a + i * 288, b + i * 288, 288) != 0;
  return n;
}

uint64_t fnv1a(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
  return h;
}

bool untouched(const void *p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (((const uint8_t *)p)[i] != 0xff) return false;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,3,4,5,6,7,8,9,37,37o,100,256,256o,1023,2048,4095,4096,4097";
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
  std::printf("conv1d_q8_1: D %d, TAPS %d, DILATION %d, ACTIVATION %s, y row %zu B, core widths %d %d %d\n", C, TAPS, DILATION,
              cm::ACTIVATION, YB, cm::COL_WIDTH[0], cm::COL_WIDTH[1], cm::COL_WIDTH[2]);

  struct Case {
    int L;
    bool outliers;
    xrt::bo x, w, state, y, state_out;
    std::vector<uint16_t> state0, xbf;
    uint64_t hash = 0;
  };
  std::vector<Case> cases;
  std::vector<npu_utils::npu_app> timed_apps;
  std::uniform_real_distribution<float> ud(0, 1);
  for (size_t li = 0; li < lens.size(); ++li) {
    const int L = lens[li];
    Case c{L, outlier[li], xrt::ext::bo{device, (size_t)L * cm::X_ROW_BYTES}, xrt::ext::bo{device, (size_t)TAPS * C * 2},
           xrt::ext::bo{device, (size_t)STATE * C * 2}, xrt::ext::bo{device, (size_t)(L + 1) * YB},
           xrt::ext::bo{device, (size_t)(STATE + 1) * C * 2}, {}};
    {
      std::vector<float> xf((size_t)L * C), xd((size_t)L * C);
      for (float &v : xf) {
        v = nd(gen);
        if (c.outliers && ud(gen) < 1.0f / 64) v = (ud(gen) < 0.5f ? -1 : 1) * (20 + 180 * ud(gen));
      }
      q8_1_ref::round_q8_1(xf.data(), xf.size(), c.x.map<uint8_t *>(), xd.data());
      c.xbf.resize(xd.size());
      for (size_t i = 0; i < xd.size(); ++i) c.xbf[i] = q8_1_ref::to_bf16(xd[i]);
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

  int fails = 0;
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    Case &c = cases[ci];
    const size_t n = (size_t)c.L * C, nb = (size_t)c.L * YB;
    const char *tag = c.outliers ? "o" : " ";
    std::vector<float> yf(n);
    std::vector<uint16_t> st = c.state0;
    conv_ref(c.xbf.data(), c.w.map<uint16_t *>(), c.L, st.data(), yf.data());
    std::vector<uint8_t> ref(nb);
    quantize_rows(yf.data(), c.L, ref.data());
    std::vector<float> ref32(n);
    {
      const uint16_t *x = c.xbf.data(), *w = c.w.map<uint16_t *>();
#pragma omp parallel for num_threads(16)
      for (int t = 0; t < c.L; ++t)
        for (int ch = 0; ch < C; ++ch) {
          double s = 0;
          for (int k = 0; k < TAPS; ++k) {
            const int row = t + k * DILATION;
            const double v = row < STATE ? from_bf16(c.state0[(size_t)row * C + ch])
                                         : from_bf16(x[(size_t)(row - STATE) * C + ch]);
            s += (double)from_bf16(w[(size_t)k * C + ch]) * v;
          }
          ref32[(size_t)t * C + ch] = (float)(cm::ACT == cm::ACT_SILU ? s / (1.0 + std::exp(-s)) : s);
        }
    }

    // 1. in place
    std::memset(c.y.map<char *>(), 0xff, nb + YB);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(std::format("inplace_{}{}", c.L, tag[0] == 'o' ? "o" : "")).run_ms();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t off1 = groups_off(c.y.map<uint8_t *>(), ref.data(), c.L);
    const bool st1_bad = std::memcmp(c.state.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard1_bad = !untouched(c.y.map<uint8_t *>() + nb, YB);
    std::vector<float> v1;
    dequantize_rows(c.y.map<uint8_t *>(), c.L, v1);
    const auto sc1 = q8_1_ref::score(ref32.data(), v1.data(), n);
    const bool ok1 = sc1.nonfinite == 0 && sc1.cos >= q8_1_ref::COS_Q8 && sc1.rel_l2 <= q8_1_ref::L2_Q8 && !st1_bad && !guard1_bad;

    // 2. timed rerun runlist
    std::memcpy(c.state.map<uint16_t *>(), c.state0.data(), c.state0.size() * 2);
    c.state.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu_utils::npu_runlist &timed = npu.runlist(std::format("timed_{}{}", c.L, tag[0] == 'o' ? "o" : ""));
    timed.run_ms();
    std::memset(c.y.map<char *>(), 0xff, nb + YB);
    std::memset(c.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    double us = timed.run_ms() * 1000 / timed.size();
    std::vector<double> all{us};
    for (int r = 1; r < runs; ++r) all.push_back(timed.run_ms() * 1000 / timed.size());
    std::sort(all.begin(), all.end());
    us = all[all.size() / 2];
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *yq = c.y.map<uint8_t *>();
    const size_t off2 = groups_off(yq, ref.data(), c.L);
    const bool st2_bad = std::memcmp(c.state_out.map<uint16_t *>(), st.data(), st.size() * 2) != 0;
    const bool guard2_bad = !untouched(yq + nb, YB) ||
                            !untouched(c.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
    std::vector<float> v2;
    dequantize_rows(yq, c.L, v2);
    const auto sc2 = q8_1_ref::score(ref32.data(), v2.data(), n);
    const bool ok2 = sc2.nonfinite == 0 && sc2.cos >= q8_1_ref::COS_Q8 && sc2.rel_l2 <= q8_1_ref::L2_Q8 && !st2_bad && !guard2_bad;

    fails += !ok1 + !ok2;
    c.hash = fnv1a(yq, nb);
    const double gbs = (double)c.L * (cm::X_ROW_BYTES + YB) / (us * 1e3);
    std::printf("L %5d%s inplace %s (grps off %zu, state %s)  timed %s: grps off %zu  state %s  guard %s  "
                "deq vs fp64: cos %.7f rel %.2e  NaN %zu  y hash %016llx  %8.1f us/call %6.1f GB/s\n",
                c.L, tag, ok1 ? "PASS" : "FAIL", off1, st1_bad ? "DIFF" : "exact", ok2 ? "PASS" : "FAIL", off2,
                st2_bad ? "DIFF" : "exact", guard2_bad ? "HIT" : "ok", sc2.cos, sc2.rel_l2, sc2.nonfinite,
                (unsigned long long)c.hash, us, gbs);
  }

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
      q8_1_ref::round_q8_1(xf.data(), xf.size(), vc.x.map<uint8_t *>(), xd.data());
      vc.xbf.resize(xd.size());
      for (size_t i = 0; i < xd.size(); ++i) vc.xbf[i] = q8_1_ref::to_bf16(xd[i]);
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
      std::vector<float> d1;
      dequantize_rows(vc.y.map<uint8_t *>(), n_run, d1);
      const auto sc1 = q8_1_ref::score(yf.data(), d1.data(), (size_t)n_run * C);
      const bool st1_bad = std::memcmp(vc.state_ip.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g1_bad = !untouched(vc.y.map<uint8_t *>() + (size_t)n_run * YB, (size_t)(vc.L + 1 - n_run) * YB);

      std::memset(vc.y.map<char *>(), 0xff, (size_t)(vc.L + 1) * YB);
      std::memset(vc.state_out.map<char *>(), 0xff, (size_t)(STATE + 1) * C * 2);
      vc.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      vnpu.runlist("vrep_" + tag).run_ms();
      vc.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      vc.state_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::vector<float> d2;
      dequantize_rows(vc.y.map<uint8_t *>(), n_run, d2);
      const auto sc2 = q8_1_ref::score(yf.data(), d2.data(), (size_t)n_run * C);
      const bool st2_bad = std::memcmp(vc.state_out.map<uint16_t *>(), st_v.data(), st_v.size() * 2) != 0;
      const bool g2_bad = !untouched(vc.y.map<uint8_t *>() + (size_t)n_run * YB, (size_t)(vc.L + 1 - n_run) * YB) ||
                          !untouched(vc.state_out.map<uint16_t *>() + (size_t)STATE * C, C * 2);
      const bool ok = sc1.nonfinite == 0 && sc1.cos >= q8_1_ref::COS_Q8 && sc1.rel_l2 <= q8_1_ref::L2_Q8 &&
                      sc2.nonfinite == 0 && sc2.cos >= q8_1_ref::COS_Q8 && sc2.rel_l2 <= q8_1_ref::L2_Q8 &&
                      !st1_bad && !g1_bad && !st2_bad && !g2_bad;
      std::printf("valid<L (%4d, valid %3d, n %3d): %s  cos %.7f/%.7f  state %s/%s  guard %s\n",
                  vc.L, vc.valid, n_run, ok ? "PASS" : "FAIL", sc1.cos, sc2.cos,
                  st1_bad ? "DIFF" : "exact", st2_bad ? "DIFF" : "exact", (g1_bad || g2_bad) ? "HIT" : "ok");
      valid_bad += !ok;
    }
  }
  return (fails || mixed_bad || valid_bad) ? 1 : 0;
}
