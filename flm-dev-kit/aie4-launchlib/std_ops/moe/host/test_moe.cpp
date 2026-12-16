//===- test_moe.cpp - the moe app against the CPU ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One token row's MoE on the NPU (all 12 cores: router, top 8, 8 experts, the
// shared expert, the sum) against the CPU: cpux::route on the dequantized
// router, cpux::expert_ffn for every expert. Random Q4_K weights (no model
// file). --tokens rows of random x are each one call of a runlist, and all of
// them (and 2 and 3 of them: odd and even row counts) one call (rows = N):
// all checked, and the rows of a multi-row call must be bit-identical to the
// one-row calls. moe_norm (the post-attention rms_add folded in) once: [x | h']
// against cpux::rms_add and the rms_add app, its MoE as above. Sizes come from
// moe_params.hpp, so the test runs at any config. The router is one round of
// ROUTER_ROWS rows: rows EXPERTS.. are zero. One more call ("neg") has a router
// whose every real logit is negative: a padded row (logit 0) must not be picked.
//
// Timing: one runlist for each of moe (1 row), moe (--tokens rows) and moe_norm:
// 1 cold call and --calls reruns (only the runtime sequence). It runs once
// untimed, the y buffers are poisoned (0xff), it runs timed, and the timed
// outputs are checked like the others (a timed run that writes nothing, or a
// rerun that is wrong, fails). us a row = time / (calls + 1) / rows.
// rms_add + moe as two calls is timed without rerun (the rms_add weight BD runs once).
//
//   test_moe.exe --package DIR [--tokens N] [--calls N] [--save FILE] [--cmp FILE]
//
// --save writes the outputs (the one-row calls, the rows call, moe_norm) to
// FILE; --cmp compares them with a FILE of an earlier run, bit for bit.
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "moe_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "rms_add_seq.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <cstdio>
#include <random>
#ifdef _MSC_VER
#include <immintrin.h>
#endif

namespace {
using moe::D, moe::EXPERTS, moe::EXPERT_BYTES;
constexpr int TOPK = moe::TOP_K, MOE_I = moe::INTER;
constexpr int MOE_A_PANELS = moe::A_PANELS, MOE_A_CHUNKS = moe::A_CHUNKS;
constexpr int MOE_B_PANELS = moe::B_PANELS, MOE_B_CHUNKS = moe::B_CHUNKS;
constexpr size_t ROW_BYTES = (size_t)D * 2;
constexpr size_t EXPERT_DOWN_AT = (size_t)MOE_A_PANELS * MOE_A_CHUNKS * moe::CHUNK_BYTES;
// cpux::expert_ffn is written for x [2048] and experts of 192 chunks; at other sizes ref = exact.
constexpr bool FFN_REF = D == 2048 && moe::EXPERT_CHUNKS == 192;

// The CPU reference of one row x.
struct Ref {
  cpux::routing ro;
  float gap;                   // logit 8 - logit 9: a near tie can flip the 8th expert
  float max_logit;
  bool near_tie;
  std::vector<double> ref;     // cpux::expert_ffn (prefill's dequant: every weight rounded to bf16)
  std::vector<double> exact;   // the decode kernel's numerics (q4kc::dequant, fp64 sums, the same bf16 points)
};
} // namespace

int main(int argc, char **argv) {
  std::string package, save, cmp;
  int tokens = 4, calls = 100;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--tokens") tokens = std::atoi(argv[i + 1]);
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
  }
  if (tokens < 3) {
    std::fprintf(stderr, "--tokens >= 3\n");
    return 2;
  }
  constexpr size_t CHUNK = q4kc::kChunkBytes;
  static_assert(CHUNK == moe::CHUNK_BYTES);
  const size_t router_bytes = (size_t)moe::ROUTER_CHUNKS * CHUNK, experts_bytes = (size_t)EXPERTS * EXPERT_BYTES,
               shared_bytes = CHUNK + EXPERT_BYTES;
  // The router panels that hold real rows (the last one may be half padding)
  constexpr int REAL_PANELS = (EXPERTS + moe::PANEL_ROWS - 1) / moe::PANEL_ROWS;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  xrt::bo router = xrt::ext::bo{device, router_bytes}, experts = xrt::ext::bo{device, experts_bytes},
          shared = xrt::ext::bo{device, shared_bytes}, router_neg = xrt::ext::bo{device, router_bytes};
  uint8_t *rw = router.map<uint8_t *>(), *ew = experts.map<uint8_t *>(), *sw = shared.map<uint8_t *>();
  uint8_t *rn = router_neg.map<uint8_t *>();
  std::memset(rw, 0, router_bytes);
  std::memset(sw, 0, CHUNK);
  {
    // Q4_K chunks: s, m < 64, S > 0, M < 0 (scaled), q any; the router smaller
    // so its logits spread over a few units, not tens.
    auto fill = [](uint8_t *dst, size_t chunks, float scale, uint64_t seed) {
#pragma omp parallel for num_threads(8)
      for (size_t i = 0; i < chunks; ++i) {
        uint64_t z = seed + i * 0x9E3779B97F4A7C15ull;
        auto next = [&z]() {
          z += 0x9E3779B97F4A7C15ull;
          uint64_t v = z;
          v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
          v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
          return v ^ (v >> 31);
        };
        uint8_t *c = dst + i * CHUNK;
        for (int b = 0; b < q4kc::kSOff; b += 8) {
          const uint64_t v = next() & 0x3F3F3F3F3F3F3F3Full;
          std::memcpy(c + b, &v, 8);
        }
        uint16_t *S = (uint16_t *)(c + q4kc::kSOff), *M = (uint16_t *)(c + q4kc::kMOff);
        for (int n = 0; n < 64; ++n) {
          const uint64_t v = next();
          S[n] = q4kc::float_to_bf16(scale * 0.0004f * (1 + (v & 15)));
          M[n] = q4kc::float_to_bf16(-scale * 0.0015f * (1 + ((v >> 4) & 15)));
        }
        for (int b = q4kc::kQOff; b < (int)CHUNK; b += 8) {
          const uint64_t v = next();
          std::memcpy(c + b, &v, 8);
        }
      }
    };
    fill(rw, (size_t)REAL_PANELS * MOE_A_CHUNKS, 0.1f, 1);
    // rows EXPERTS .. of the last real panel: S = M = 0, so the row is 0
    for (int ch = 0; ch < MOE_A_CHUNKS; ++ch)
      for (int n = EXPERTS - (REAL_PANELS - 1) * moe::PANEL_ROWS; n < moe::PANEL_ROWS; ++n) {
        uint8_t *c = rw + ((size_t)(REAL_PANELS - 1) * MOE_A_CHUNKS + ch) * CHUNK;
        ((uint16_t *)(c + q4kc::kSOff))[n] = 0;
        ((uint16_t *)(c + q4kc::kMOff))[n] = 0;
      }
    // router_neg: the real rows with S = 0, so each weight has the sign of M: all real logits of x = +-|x| < 0
    std::memcpy(rn, rw, router_bytes);
    for (size_t i = 0; i < (size_t)REAL_PANELS * MOE_A_CHUNKS; ++i)
      std::memset(rn + i * CHUNK + q4kc::kSOff, 0, 2 * moe::PANEL_ROWS);
    fill(ew, experts_bytes / CHUNK, 1.0f, 2);
    fill(sw + CHUNK, EXPERT_BYTES / CHUNK, 1.0f, 3);
    std::mt19937 gen(5);
    std::normal_distribution<float> nd(0, 0.05f);
    for (int k = 0; k < D; ++k) ((uint16_t *)sw)[k] = q4kc::float_to_bf16(nd(gen));
  }
  // out of the CPU caches, as the engine does after loading: the NPU reads
  // lines a CPU cache still holds at about half speed
  for (xrt::bo *b : {&router, &experts, &shared, &router_neg}) {
    const char *p = b->map<char *>();
#ifdef _MSC_VER
    for (size_t i = 0; i < b->size(); i += 64)
      _mm_clflushopt((void *)(p + i));
    _mm_sfence();
#else
    for (size_t i = 0; i < b->size(); i += 64)
      asm volatile("clflushopt %0" ::"m"(p[i]));
    asm volatile("sfence" ::: "memory");
#endif
    b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }

  // tokens rows of x: each its own call (decode), and all as one call (rows)
  std::vector<xrt::bo> xs, ys;
  xrt::bo xall = xrt::ext::bo{device, (size_t)tokens * D * 2}, yall = xrt::ext::bo{device, (size_t)tokens * D * 2};
  std::mt19937 gen(11);
  std::normal_distribution<float> nd(0, 1);
  for (int t = 0; t < tokens; ++t) {
    xs.push_back(xrt::ext::bo{device, (size_t)D * 2});
    ys.push_back(xrt::ext::bo{device, (size_t)D * 2});
    for (int k = 0; k < D; ++k) xs[t].map<uint16_t *>()[k] = q4kc::float_to_bf16(nd(gen));
    std::memcpy(xall.map<uint16_t *>() + (size_t)t * D, xs[t].map<uint16_t *>(), (size_t)D * 2);
    std::memset(ys[t].map<char *>(), 0xff, (size_t)D * 2);
    xs[t].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    ys[t].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  // xn: |x of token 0| with the sign that makes every real logit of router_neg negative (its weights share one sign)
  xrt::bo xn = xrt::ext::bo{device, ROW_BYTES}, yn_neg = xrt::ext::bo{device, ROW_BYTES};
  {
    std::vector<float> wf(64 * 256);
    q4kc::dequant(rn, wf.data());
    const float wsum = std::accumulate(wf.begin(), wf.end(), 0.0f);
    for (int k = 0; k < D; ++k) {
      const uint16_t a = xs[0].map<uint16_t *>()[k] & 0x7fff;
      xn.map<uint16_t *>()[k] = wsum > 0 ? a | 0x8000 : a;
    }
    std::memset(yn_neg.map<char *>(), 0xff, ROW_BYTES);
    xn.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    yn_neg.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  std::memset(yall.map<char *>(), 0xff, (size_t)tokens * D * 2);
  xall.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  yall.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  // The row counts of the multi-row calls: 2 and 3 (even, odd: the parity of the BD sets), and tokens.
  std::vector<int> row_counts{2, 3};
  if (tokens > 3) row_counts.push_back(tokens);
  std::map<int, xrt::bo> yrows; // moe_out of the call of that many rows (tokens: yall)
  for (int rows : row_counts)
    yrows[rows] = rows == tokens ? yall : xrt::ext::bo{device, (size_t)rows * D * 2};
  auto make_moe = [&](int rows, bool rerun) {
    auto meta = std::make_unique<moe::metadata>(rows, Bind{0, 0}, ROW_BYTES, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                Bind{4, 0}, ROW_BYTES);
    meta->rerun = rerun;
    return npu.create_app(std::move(meta));
  };
  apps["moe_1"] = make_moe(1, false);
  for (int rows : row_counts) apps[std::format("moe_{}", rows)] = make_moe(rows, false);
  apps["moe_1_rerun"] = make_moe(1, true);
  apps["moe_rows_rerun"] = make_moe(tokens, true);
  for (int t = 0; t < tokens; ++t) npu.runlist("check").add(apps.at("moe_1"), {xs[t], router, experts, shared, ys[t]});
  npu.runlist("check_neg").add(apps.at("moe_1"), {xn, router_neg, experts, shared, yn_neg});
  for (int rows : row_counts) {
    std::memset(yrows[rows].map<char *>(), 0xff, (size_t)rows * D * 2);
    yrows[rows].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist(std::format("check_rows_{}", rows))
        .add(apps.at(std::format("moe_{}", rows)), {xall, router, experts, shared, yrows[rows]});
  }
  for (int i = 0; i <= calls; ++i) {
    npu.runlist("time_1").add(apps.at("moe_1_rerun"), {xs[0], router, experts, shared, ys[0]});
    npu.runlist("time_rows").add(apps.at("moe_rows_rerun"), {xall, router, experts, shared, yall});
  }
  // moe_norm: h (input_norm's h), r (attn_out), w (norm_post) -> [x | h'] and
  // moe_out in one call; against rms_add then moe, two calls. One BO
  // each (h | r | w | x | h' | moe_out rows), as the engine's arenas: an
  // argument past the 6th is patched by the host every run.
  xrt::bo nb = xrt::ext::bo{device, 6 * ROW_BYTES}, pb = xrt::ext::bo{device, 6 * ROW_BYTES};
  uint16_t *hb = nb.map<uint16_t *>(), *rb = hb + D, *wb = hb + 2 * D, *xh = hb + 3 * D, *yn = hb + 5 * D;
  uint16_t *xh2 = pb.map<uint16_t *>() + 3 * D;
  {
    std::normal_distribution<float> wd(1, 0.1f);
    for (int k = 0; k < D; ++k) {
      hb[k] = q4kc::float_to_bf16(2 * nd(gen));
      rb[k] = q4kc::float_to_bf16(nd(gen));
      wb[k] = q4kc::float_to_bf16(wd(gen));
    }
    std::memset(xh, 0xff, 3 * ROW_BYTES);
    std::memcpy(pb.map<uint16_t *>(), hb, 3 * ROW_BYTES);
    std::memset(xh2, 0xff, 3 * ROW_BYTES);
    nb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    pb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  const Bind h{0, 0}, r = h.at(ROW_BYTES), w = h.at(2 * ROW_BYTES), x = h.at(3 * ROW_BYTES),
             y = h.at(5 * ROW_BYTES), bind_router{1, 0}, bind_experts{2, 0}, bind_shared{3, 0};
  {
    apps["moe_norm"] = npu.create_app(
        std::make_unique<moe::norm_metadata>(h, r, w, x, bind_router, bind_experts, bind_shared, y));
    auto meta = std::make_unique<moe::norm_metadata>(h, r, w, x, bind_router, bind_experts, bind_shared, y);
    meta->rerun = true;
    apps["moe_norm_rerun"] = npu.create_app(std::move(meta));
    apps["rms_add"] = npu.create_app(std::make_unique<rms_add::metadata>(1, h, r, w, x));
    apps["moe_pair"] =
        npu.create_app(std::make_unique<moe::metadata>(1, x, 0, bind_router, bind_experts, bind_shared, y, 0));
  }
  const int pair_calls = std::min(calls, 20);
  npu.runlist("check_norm").add(apps.at("moe_norm"), {nb, router, experts, shared});
  npu.runlist("check_pair").add(apps.at("rms_add"), {pb});
  npu.runlist("check_pair").add(apps.at("moe_pair"), {pb, router, experts, shared});
  for (int i = 0; i <= calls; ++i) npu.runlist("time_norm").add(apps.at("moe_norm_rerun"), {nb, router, experts, shared});
  for (int i = 0; i < pair_calls; ++i) {
    npu.runlist("time_pair").add(apps.at("rms_add"), {pb});
    npu.runlist("time_pair").add(apps.at("moe_pair"), {pb, router, experts, shared});
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", npu.kernel_count(),
              npu.elf_bytes(), npu.packet_bytes(), npu.build_ms());
  npu.runlist("check").run_ms();
  npu.runlist("check_neg").run_ms();
  for (int rows : row_counts) npu.runlist(std::format("check_rows_{}", rows)).run_ms();
  npu.runlist("check_norm").run_ms();
  npu.runlist("check_pair").run_ms();
  int fails = 0;
  auto sync_from = [&]() {
    for (xrt::bo &b : ys) b.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    yn_neg.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    for (auto &kv : yrows) kv.second.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    nb.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    pb.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  };
  sync_from();
  // [x | h']: h' bit-exact to cpux::rms_add, x within 1 ulp; both against the rms_add app
  auto check_norm_xh = [&](const char *tag, bool vs_app) {
    std::vector<uint16_t> cy(D), ch(D);
    cpux::rms_add(hb, rb, wb, 1, cy.data(), ch.data());
    const uint16_t *nx = xh, *px = xh2;
    int h_bad = 0, x_ulp = 0, x_bad = 0, vs_rms = 0;
    for (int i = 0; i < D; ++i) {
      h_bad += nx[D + i] != ch[i];
      const int d = std::abs((int)(int16_t)nx[i] - (int)(int16_t)cy[i]);
      x_ulp += d == 1;
      x_bad += d > 1;
      vs_rms += vs_app && (nx[i] != px[i] || nx[D + i] != px[D + i]);
    }
    const bool ok = !h_bad && !x_bad && !vs_rms;
    fails += !ok;
    std::printf("%s [x | h']: h' %d differ from cpux::rms_add, x %d at 1 ulp, %d further; %d words differ "
                "from the rms_add app  %s\n", tag, h_bad, x_ulp, x_bad, vs_rms, ok ? "PASS" : "FAIL");
  };
  check_norm_xh("moe_norm", true);

  // The CPU: the router dequantized, k-major, for cpux::route; every expert by cpux::expert_ffn.
  // rf: the real rows (0 .. EXPERTS) of a router, k-major
  auto dequant_router = [&](const uint8_t *src) {
    std::vector<float> rf((size_t)D * EXPERTS), wf(64 * 256);
    for (int p = 0; p < REAL_PANELS; ++p)
      for (int ch = 0; ch < MOE_A_CHUNKS; ++ch) {
        q4kc::dequant(src + ((size_t)p * MOE_A_CHUNKS + ch) * CHUNK, wf.data());
        for (int n = 0; n < 64 && p * 64 + n < EXPERTS; ++n)
          for (int k = 0; k < 256; ++k) rf[(size_t)(ch * 256 + k) * EXPERTS + p * 64 + n] = wf[n * 256 + k];
      }
    return rf;
  };
  const std::vector<float> rf = dequant_router(rw), rf_neg = dequant_router(rn);
  std::vector<float> gate(D);
  for (int k = 0; k < D; ++k) gate[k] = cpux::from_bf16(((uint16_t *)sw)[k]);
  // The routing of the op's math at EXPERTS: fp32 logits, the top TOPK (ties: the lower id), w = bf16(softmax
  // of the top TOPK), shared = bf16(sigmoid(gate . x)).
  auto make_ref = [&](const uint16_t *x, const std::vector<float> &router_f) {
    Ref R;
    std::vector<float> logits(EXPERTS);
    cpux::matmul_kn(x, router_f.data(), 1, D, EXPERTS, logits.data());
    std::vector<int> order(EXPERTS);
    for (int e = 0; e < EXPERTS; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    R.ro.ids.assign(order.begin(), order.begin() + TOPK);
    double sum = 0;
    for (int k = 0; k < TOPK; ++k) sum += std::exp((double)logits[order[k]] - logits[order[0]]);
    for (int k = 0; k < TOPK; ++k)
      R.ro.weight.push_back(cpux::round_to_bf16((float)(std::exp((double)logits[order[k]] - logits[order[0]]) / sum)));
    float g = 0;
    for (int k = 0; k < D; ++k) g += cpux::from_bf16(x[k]) * gate[k];
    R.ro.shared.push_back(cpux::round_to_bf16(1.0f / (1.0f + std::exp(-g))));
    R.max_logit = logits[order[0]];
    R.gap = logits[order[TOPK - 1]] - logits[order[TOPK]];
    R.near_tie = R.gap < 1e-3f * (std::fabs(logits[order[TOPK]]) + 1);
    R.ref.assign(D, 0.0);
    R.exact.assign(D, 0.0);
    std::vector<uint16_t> ye(D);
    for (int k = 0; k <= TOPK; ++k) {
      const float scale = k < TOPK ? 1.0f : R.ro.shared[0];
      const uint8_t *stream = k < TOPK ? ew + (size_t)R.ro.ids[k] * EXPERT_BYTES : sw + CHUNK;
      const double coef = k < TOPK ? R.ro.weight[k] : 1.0;
      if (FFN_REF) {
        cpux::expert_ffn(stream, x, 1, &scale, ye.data());
        for (int i = 0; i < D; ++i) R.ref[i] += coef * cpux::from_bf16(ye[i]);
      }
      std::vector<float> hh(MOE_I), down(D);
#pragma omp parallel for num_threads(8)
      for (int p = 0; p < MOE_A_PANELS; ++p) {
        std::vector<float> wf(64 * 256);
        double acc[64] = {};
        for (int ch = 0; ch < MOE_A_CHUNKS; ++ch) {
          q4kc::dequant(stream + ((size_t)p * MOE_A_CHUNKS + ch) * CHUNK, wf.data());
          for (int n = 0; n < 64; ++n)
            for (int kk = 0; kk < 256; ++kk) acc[n] += (double)wf[n * 256 + kk] * cpux::from_bf16(x[ch * 256 + kk]);
        }
        for (int n = 0; n < 32; ++n) {
          const float g = cpux::round_to_bf16((float)acc[n]), u = cpux::round_to_bf16((float)acc[32 + n]);
          hh[32 * p + n] = cpux::round_to_bf16(cpux::round_to_bf16(g / (1 + std::exp(-g))) * u);
        }
      }
#pragma omp parallel for num_threads(8)
      for (int p = 0; p < MOE_B_PANELS; ++p) {
        std::vector<float> wf(64 * 256);
        double acc[64] = {};
        for (int ch = 0; ch < MOE_B_CHUNKS; ++ch) {
          q4kc::dequant(stream + EXPERT_DOWN_AT + ((size_t)p * MOE_B_CHUNKS + ch) * CHUNK, wf.data());
          for (int n = 0; n < 64; ++n)
            for (int kk = 0; kk < 256; ++kk) acc[n] += (double)wf[n * 256 + kk] * hh[ch * 256 + kk];
        }
        for (int n = 0; n < 64; ++n)
          down[64 * p + n] = cpux::round_to_bf16(cpux::round_to_bf16((float)acc[n]) * scale);
      }
      for (int i = 0; i < D; ++i) R.exact[i] += coef * down[i];
    }
    if (!FFN_REF) R.ref = R.exact;
    return R;
  };
  std::vector<Ref> refs;
  for (int t = 0; t < tokens; ++t) refs.push_back(make_ref(xs[t].map<uint16_t *>(), rf));
  Ref ref_norm = make_ref(xh, rf);
  Ref ref_neg = make_ref(xn.map<uint16_t *>(), rf_neg);

  // The error of y against the references: rel L2 and cosine, as printed.
  // Gates: no NaN/Inf, rel L2 < 3e-2 against cpux::expert_ffn (it rounds every
  // weight to bf16), rel L2 < 3.4e-3 (2 x the 1.7e-3 of the kernel, measured 2026-11-09) and
  // cosine >= 0.99999 against the kernel's numerics.
  auto verdict = [&](const char *tag, int tok, const uint16_t *y, const Ref &R) {
    double num = 0, den = 0, num_x = 0, den_x = 0, dot_x = 0, dot_r = 0, nn = 0;
    int bad = 0;
    for (int i = 0; i < D; ++i) {
      const double got = cpux::from_bf16(y[i]);
      bad += !std::isfinite(got);
      num += (got - R.ref[i]) * (got - R.ref[i]);
      den += R.ref[i] * R.ref[i];
      num_x += (got - R.exact[i]) * (got - R.exact[i]);
      den_x += R.exact[i] * R.exact[i];
      dot_x += got * R.exact[i];
      dot_r += got * R.ref[i];
      nn += got * got;
    }
    const double rel = std::sqrt(num / den), rel_x = std::sqrt(num_x / den_x);
    const double cos_x = dot_x / std::sqrt(nn * den_x), cos_r = dot_r / std::sqrt(nn * den);
    const bool near_tie = R.near_tie;
    const bool ok = !bad && rel < 3e-2 && rel_x < 3.4e-3 && cos_x >= 0.99999;
    fails += !ok && !near_tie;
    std::printf("%-7s token %d: top8 %d %d %d %d %d %d %d %d  logit gap 8/9 %.4f  rel L2 %.2e (exact %.2e)  "
                "cos %.7f (exact %.7f)  %s\n", tag, tok, R.ro.ids[0], R.ro.ids[1], R.ro.ids[2], R.ro.ids[3],
                R.ro.ids[4], R.ro.ids[5], R.ro.ids[6], R.ro.ids[7], R.gap, rel, rel_x, cos_r, cos_x,
                ok ? "PASS" : near_tie ? "FAIL (near tie at the 8th logit: not counted)" : "FAIL");
    return ok;
  };
  for (int t = 0; t < tokens; ++t) verdict("call", t, ys[t].map<uint16_t *>(), refs[t]);
  for (int rows : row_counts)
    for (int t = 0; t < rows; ++t)
      verdict(std::format("rows{}", rows).c_str(), t, yrows[rows].map<uint16_t *>() + (size_t)t * D, refs[t]);
  verdict("norm", 0, yn, ref_norm);
  // neg: every real logit < 0, so the zero rows past EXPERTS (logit 0) would win if top_k looked at them
  {
    const bool all_neg = ref_neg.max_logit < 0;
    const bool ids_ok = std::all_of(ref_neg.ro.ids.begin(), ref_neg.ro.ids.end(), [](int e) { return e < EXPERTS; });
    fails += !all_neg || !ids_ok;
    std::printf("neg: max real logit %.4f, %d padded router rows  %s\n", ref_neg.max_logit, moe::ROUTER_ROWS - EXPERTS,
                all_neg && ids_ok ? "PASS" : "FAIL (setup)");
    verdict("neg", 0, yn_neg.map<uint16_t *>(), ref_neg);
  }
  // The rows of a multi-row call equal the one-row calls, bit for bit.
  for (int rows : row_counts) {
    int diff = 0;
    for (int t = 0; t < rows; ++t)
      diff += std::memcmp(yrows[rows].map<uint16_t *>() + (size_t)t * D, ys[t].map<uint16_t *>(), (size_t)D * 2) != 0;
    fails += diff != 0;
    std::printf("rows %d vs the one-row calls: %d of %d rows differ  %s\n", rows, diff, rows, diff ? "FAIL" : "PASS");
  }
  // The outputs of the cold calls: --save, --cmp, and the reruns must give the same bits.
  std::vector<uint16_t> blob;
  for (int t = 0; t < tokens; ++t)
    blob.insert(blob.end(), ys[t].map<uint16_t *>(), ys[t].map<uint16_t *>() + D);
  blob.insert(blob.end(), yn, yn + D);
  blob.insert(blob.end(), xh, xh + 2 * D);
  if (!save.empty()) {
    if (FILE *f = std::fopen(save.c_str(), "wb")) {
      std::fwrite(blob.data(), 2, blob.size(), f);
      std::fclose(f);
      std::printf("saved %zu outputs to %s\n", blob.size(), save.c_str());
    }
  }
  if (!cmp.empty()) {
    std::vector<uint16_t> old(blob.size());
    FILE *f = std::fopen(cmp.c_str(), "rb");
    const bool read = f && std::fread(old.data(), 2, old.size(), f) == old.size();
    if (f) std::fclose(f);
    size_t diff = 0;
    for (size_t i = 0; i < blob.size() && read; ++i) diff += blob[i] != old[i];
    fails += !read || diff;
    std::printf("vs %s: %s, %zu of %zu words differ  %s\n", cmp.c_str(), read ? "read" : "NOT READ", diff,
                blob.size(), read && !diff ? "PASS (bit-identical)" : "FAIL");
  }

  const double mb = (1.0 * moe::ROUTER_CHUNKS * CHUNK + 9.0 * EXPERT_BYTES + CHUNK) / 1e6;
  // The timed runlists: 1 cold + `calls` reruns. Run once untimed, poison the outputs, run timed, check the outputs.
  for (const char *name : {"time_1", "time_rows", "time_norm", "time_pair"}) {
    npu_utils::npu_runlist &many = npu.runlist(name);
    const bool is_rows = name == std::string("time_rows"), is_norm = name == std::string("time_norm");
    const bool is_pair = name == std::string("time_pair");
    const int rows = is_rows ? tokens : 1;
    const int n = is_pair ? pair_calls : calls + 1; // calls of the runlist that count as a row
    many.run_ms();
    if (is_norm || is_pair) {
      std::memset(is_norm ? xh : xh2, 0xff, 3 * ROW_BYTES);
      (is_norm ? nb : pb).sync(XCL_BO_SYNC_BO_TO_DEVICE);
    } else {
      xrt::bo &yb = is_rows ? yall : ys[0];
      std::memset(yb.map<char *>(), 0xff, (size_t)rows * D * 2);
      yb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const double ms = many.run_ms();
    const double us = ms * 1000 / n / rows;
    std::printf("%-9s %d x %d rows: %.1f us/row (%s), %.2f MB of weights a row: %.1f GB/s\n", name, n, rows, us,
                is_pair ? "rms_add + moe, no rerun" : "1 cold + reruns", mb, mb * 1e3 / us);
    if (is_pair) continue;
    if (is_norm) {
      nb.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      check_norm_xh("t-norm", false);
      verdict("t-norm", 0, yn, ref_norm);
    } else if (is_rows) {
      yall.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      for (int t = 0; t < tokens; ++t) verdict("t-rows", t, yall.map<uint16_t *>() + (size_t)t * D, refs[t]);
      int diff = 0;
      for (int t = 0; t < tokens; ++t)
        diff += std::memcmp(yall.map<uint16_t *>() + (size_t)t * D, blob.data() + (size_t)t * D, (size_t)D * 2) != 0;
      fails += diff != 0;
      std::printf("t-rows: %d of %d rows differ from the cold one-row calls  %s\n", diff, tokens, diff ? "FAIL" : "PASS");
    } else {
      ys[0].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      verdict("t-call", 0, ys[0].map<uint16_t *>(), refs[0]);
      const bool same = !std::memcmp(ys[0].map<uint16_t *>(), blob.data(), (size_t)D * 2);
      fails += !same;
      std::printf("t-call: rerun output %s the cold call  %s\n", same ? "equals" : "DIFFERS from", same ? "PASS" : "FAIL");
    }
  }
  return fails ? 1 : 0;
}
