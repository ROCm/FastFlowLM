//===- test_dqmm.cpp - the dqmm apps against the CPU, and a batched-MoE round -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Projections: random Q4_K chunks (bf16 W for ab) and x; y = x W^T on the NPU
// (all 12 cores) against cpux::q4_matmul on a sample of rows (the first 24
// and the last 8). Each (shape, L) is one runlist of 1 cold call and N reruns
// (only the runtime sequence; --calls N, default 100). It runs once untimed,
// then y is poisoned (0xff) and it runs once timed (us/call); the timed y is
// checked: cosine >= 0.99999 and relative L2 <= 1e-3 (user tolerance,
// 2026-11-09) against the CPU. A shape whose app is not in the package is
// skipped.
//
// --moe L: one batched-MoE round as the engine runs it. Random router
// logits pick each row's top 8 of 256 experts; the host groups the (row,
// slot) pairs by expert into 64-row jobs (what is left: a 32-row job) and
// gathers their x into a pool; the NPU runs gate|up (the run-time image dqmm with GLU, 2 M tiles for 64-row
// jobs, 1 M tile for 32-row jobs) then down (the image, 2 / 1 M tiles) as calls of up to --jobs jobs, each job's weights
// a kernel argument pointed at its expert. Checked: sampled pairs' y against
// cpux::expert_ffn (scale 1); time: best of --iters. The A/B against the
// one-pass job programs (same y bits, 2026-11-12) is in
// deprecated/dqmm/host/test_dqmm.cpp (removed in 01b1d046a, git history).
//
// chain: the first case of four programs A B C D in one runlist A B C D C' C D'
// (C', D': a second case of C's and D's program, else the first; the second C
// writes a y of its own), every output checked; it prints its kernels (each
// program's PM written once, C and D kept in their banks). --rerun 1
// (default): the projection apps allow launch's rerun (a repeat runs only its
// sequence); 0: a repeat is a warm kernel on its bank.
//
//   test_dqmm.exe --package DIR [--shapes qkv,z,...] [--L 256,1024,2048] [--calls 100] [--moe 1024] [--jobs 32]
//                 [--rerun 0|1] [--dyn 0|1]
//
// --dyn 1: the MoE rounds run as the engine runs them, through npu_dynamic_list (every call a cold kernel). Default 0: one
// runlist (a cold call, then warm calls), which can time out at random on some data (dqmm/NOTES.md section 7).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

namespace {

struct Proj {
  const char *name;
  int K;
  bool glu, ab;
  int N;
};
// The projections of the model (the K of each is the model's: the op has no model number). A plain projection runs on the run-time image
// dqmm with the M tiles that dqmm::image_tiles takes for its rows (the engine's dqmm::linear_metadata picks them, and the stream image dqmm_s
// where it is faster: test_dqmm_s); the shared gate | up has GLU; ab is dqmm_ab (bf16 W).
const Proj kProjs[] = {
    {"qkv", D, false, false, LIN_QKV}, {"qkv_attn", D, false, false, ATT_QKV}, {"z", D, false, false, LIN_O},
    {"router", D, false, false, MOE_ROUTER_ROWS}, {"out", LIN_O, false, false, D}, {"shared_gu", D, true, false, 2 * MOE_I},
    {"down", MOE_I, false, false, D}, {"ab", dqmm_ab::K_TOTAL, false, true, dqmm::kRoundCols},
};
/// The shape that a case of `p` runs at L rows.
dqmm::Shape shape_of(const Proj &p, int L) { return p.ab ? dqmm::kAb : dqmm::img_shape(p.K, dqmm::image_tiles(p.K, L, p.glu), p.glu); }

/// Random Q4_K chunks: s, m < 64, S and M bf16 scaled so w stays O(scale).
void random_chunks(uint8_t *w, size_t bytes, uint64_t seed, float scale) {
#pragma omp parallel for num_threads(8) schedule(static)
  for (size_t i = 0; i < bytes / q4kc::kChunkBytes; ++i) {
    uint8_t *ch = w + i * q4kc::kChunkBytes;
    uint64_t s = seed ^ (i * 0x9E3779B97F4A7C15ull) ^ 0xD1B54A32D192ED03ull;
    for (int b = 0; b < q4kc::kChunkBytes; b += 8) {
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      std::memcpy(ch + b, &s, 8);
    }
    for (int b = 0; b < q4kc::kSOff; ++b) ch[b] &= 63;
    uint16_t *S = (uint16_t *)(ch + q4kc::kSOff), *M = (uint16_t *)(ch + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      S[n] = q4kc::float_to_bf16(scale * 0.0004f * (1 + (S[n] & 15)));
      M[n] = q4kc::float_to_bf16(-scale * 0.002f * (1 + (M[n] & 15)));
    }
  }
}

float silu(float g) { return g / (1.0f + std::exp(-g)); }

// The tolerance against the CPU reference (user, 2026-11-09)
constexpr double kMaxRel = 1e-3, kMinCos = 0.99999;

} // namespace

int main(int argc, char **argv) {
  std::string package, shapes = "qkv,qkv_attn,z,router,out,shared_gu,down,ab", lens = "1,33,64,100,256,1024",
              moe = "256,1024";
  int iters = 5, jobs_per_call = 32, calls = 100;
  bool rerun = true, dyn = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--moe") moe = argv[i + 1];
    else if (o == "--jobs") jobs_per_call = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--dyn") dyn = std::atoi(argv[i + 1]);
  }
  auto split = [](const std::string &s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) v.push_back(t);
    return v;
  };
  auto have = [&](const dqmm::Shape &s) { return std::filesystem::exists(package + "/dqmm/" + dqmm::app_name(s)); };

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  npu_utils::npu_runlist &chain = npu.runlist("chain"); // first: its kernels come first in the ELF

  // -- the projections ------------------------------------------------------------------
  struct Case {
    const Proj *p;
    int L;
    xrt::bo w, x, y;
    std::string key;
    dqmm::Shape s;
  };
  std::vector<Case> cases;
  for (const std::string &name : split(shapes)) {
    const Proj *p = std::find_if(std::begin(kProjs), std::end(kProjs), [&](const Proj &q) { return name == q.name; });
    if (p == std::end(kProjs)) throw std::invalid_argument("no shape " + name);
    if (!have(shape_of(*p, 64))) {
      std::printf("%-10s skipped: no app %s in the package\n", p->name, dqmm::app_name(shape_of(*p, 64)));
      continue;
    }
    const int K = p->K;
    const size_t wb = p->ab ? (size_t)K * dqmm::kRoundCols / 4 * 2 : q4kc::chunk_bytes(p->N, K);
    xrt::bo w = xrt::ext::bo{device, wb};
    if (p->ab) {
      uint16_t *wp = w.map<uint16_t *>();
      cpux::normal_fill(wb / 2, 3, [wp](size_t i, float v) { wp[i] = cpux::to_bf16(0.05f * v); });
    } else {
      random_chunks(w.map<uint8_t *>(), wb, 17 + p->N + K, 0.25f);
    }
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (const std::string &ls : split(lens)) {
      const int L = std::stoi(ls), Lp = dqmm::padded_rows(L);
      const dqmm::Shape s = shape_of(*p, L);
      const int y_cols = p->N / dqmm::N_TILE * s.n_out();
      Case c{p, L, w, xrt::ext::bo{device, (size_t)Lp * K * 2}, xrt::ext::bo{device, (size_t)Lp * y_cols * 2},
             std::format("{}_{}", p->name, L), s};
      uint16_t *x = c.x.map<uint16_t *>();
      cpux::normal_fill((size_t)Lp * K, L + K, [x](size_t i, float v) { x[i] = cpux::to_bf16(v); });
      std::memset(c.y.map<char *>(), 0xff, (size_t)Lp * y_cols * 2);
      c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
      const int N = p->N;
      std::unique_ptr<npu_utils::npu_metadata> meta;
      if (s.bf16w)
        meta = std::make_unique<dqmm::panel_metadata>(L, bx, bw, by);
      else
        meta = std::make_unique<dqmm::metadata>(s, L, N, bx, bw, by);
      meta->rerun = rerun;
      apps[c.key] = npu.create_app(std::move(meta));
      for (int i = 0; i <= calls; ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.x, c.w, c.y});
      cases.push_back(std::move(c));
    }
  }

  // -- the batched-MoE rounds ----------------------------------------------------------------
  struct Round {
    int L, n_jobs;
    std::vector<int> job_expert, job_rows;     // per job (64-row jobs first)
    std::vector<std::pair<int, int>> pairs;    // per pool row: (token, slot), or (-1, -1)
    std::vector<int> pair_expert;              // per pool row
    xrt::bo x, xp, hp, yp;                     // tokens' x; pool x, h, y
    std::vector<std::pair<std::string, std::vector<xrt::bo>>> dyn_calls; // --dyn 1: the calls (app key, buffers) of the round
    std::string name;
  };
  std::vector<Round> rounds;
  xrt::bo experts;
  std::vector<xrt::bo> expert_bo;
  if (!moe.empty()) {
    if (!have(dqmm::job_shape(D, true, 32)))
      throw std::runtime_error("--moe needs the program dqmm (the image)");
    experts = xrt::ext::bo{device, (size_t)EXPERTS * EXPERT_BYTES};
    random_chunks(experts.map<uint8_t *>(), (size_t)EXPERTS * EXPERT_BYTES, 99, 0.25f);
    experts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int e = 0; e < EXPERTS; ++e) expert_bo.emplace_back(experts, EXPERT_BYTES, (size_t)e * EXPERT_BYTES);
    const Bind bx{0, 0}, by{1, 0};
    for (const std::string &ls : split(moe)) {
      Round rd;
      rd.L = std::stoi(ls);
      rd.name = std::format("moe_{}", rd.L);
      const int L = rd.L;
      // each token's top 8 of random logits; the (token, slot) pairs by expert
      std::mt19937 gen(L);
      std::normal_distribution<float> nd(0, 1);
      std::vector<std::vector<std::pair<int, int>>> by_expert(EXPERTS);
      for (int t = 0; t < L; ++t) {
        float l[EXPERTS];
        for (float &v : l) v = nd(gen);
        int idx[EXPERTS];
        std::iota(idx, idx + EXPERTS, 0);
        std::partial_sort(idx, idx + TOPK, idx + EXPERTS, [&](int a, int b) { return l[a] > l[b]; });
        for (int k = 0; k < TOPK; ++k) by_expert[idx[k]].push_back({t, k});
      }
      // an expert's pairs are 64-row jobs; what is left a 32-row job (the j1 programs) when it fits.
      // The pool: setup 1's (64-row) calls, then setup 0's (32-row), whole calls of jobs_per_call
      std::vector<std::pair<int, int>> jobs[2]; // per setup: (expert, first pair)
      for (int e = 0; e < EXPERTS; ++e)
        for (int i = 0; i < (int)by_expert[e].size(); i += 64) {
          const int left = (int)by_expert[e].size() - i;
          jobs[left <= 32 ? 0 : 1].push_back({e, i});
        }
      size_t calls_rows[2], first_row[2] = {};
      for (int st = 1; st >= 0; --st) {
        const int l = st ? 64 : 32, n = (int)jobs[st].size();
        calls_rows[st] = (size_t)((n + jobs_per_call - 1) / jobs_per_call) * jobs_per_call * l;
        if (st == 0) first_row[0] = calls_rows[1];
        for (int j = 0; j < n; ++j) {
          rd.job_expert.push_back(jobs[st][j].first);
          rd.job_rows.push_back(l);
        }
      }
      const size_t rows = calls_rows[0] + calls_rows[1];
      rd.pairs.assign(rows, {-1, -1});
      rd.pair_expert.assign(rows, -1);
      for (int st = 0; st < 2; ++st) {
        const int l = st ? 64 : 32;
        for (size_t j = 0; j < jobs[st].size(); ++j) {
          const auto [e, i0] = jobs[st][j];
          for (int i = i0; i < std::min(i0 + l, (int)by_expert[e].size()); ++i) {
            rd.pairs[first_row[st] + j * l + i - i0] = by_expert[e][i];
            rd.pair_expert[first_row[st] + j * l + i - i0] = e;
          }
        }
      }
      rd.n_jobs = (int)rd.job_expert.size();
      rd.x = xrt::ext::bo{device, (size_t)L * ROW_BYTES};
      rd.xp = xrt::ext::bo{device, rows * ROW_BYTES};
      rd.hp = xrt::ext::bo{device, rows * MOE_I * 2};
      rd.yp = xrt::ext::bo{device, rows * ROW_BYTES};
      uint16_t *x = rd.x.map<uint16_t *>(), *xp = rd.xp.map<uint16_t *>();
      for (size_t i = 0; i < (size_t)L * D; ++i) x[i] = cpux::to_bf16(nd(gen));
      for (size_t r = 0; r < rd.pairs.size(); ++r)
        if (rd.pairs[r].first >= 0) std::memcpy(xp + r * D, x + (size_t)rd.pairs[r].first * D, ROW_BYTES);
      std::memset(rd.yp.map<char *>(), 0xff, rows * ROW_BYTES);
      for (xrt::bo *b : {&rd.xp, &rd.yp}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      // calls of jobs_per_call (the last of the jobs left); gate|up first, then down
      npu_utils::npu_runlist &rl = npu.runlist(rd.name);
      for (int stage = 0; stage < 2; ++stage)
        for (int st = 1; st >= 0; --st)
          for (int j0 = 0; j0 < (int)jobs[st].size(); j0 += jobs_per_call) {
            const int n = std::min(jobs_per_call, (int)jobs[st].size() - j0), l = st ? 64 : 32;
            const std::string key = std::format("moe_{}{}_{}", stage ? "dn" : "gu", l, n);
            if (!apps.count(key)) {
              const dqmm::Shape s = dqmm::job_shape(stage ? MOE_I : D, !stage, st ? 64 : 32);
              const int N = stage ? D : 2 * MOE_I;
              const Bind bw{2, stage ? EXPERT_DOWN_AT : 0};
              auto meta = std::make_unique<dqmm::jobs_metadata>(s, n, N, bx, bw, by);
              apps[key] = dyn ? npu.create_dynamic_app(std::move(meta)) : npu.create_app(std::move(meta));
            }
            const size_t row0 = first_row[st] + (size_t)j0 * l, nrows = (size_t)n * l;
            std::vector<xrt::bo> args;
            if (stage == 0) {
              args.emplace_back(rd.xp, nrows * ROW_BYTES, row0 * ROW_BYTES);
              args.emplace_back(rd.hp, nrows * MOE_I * 2, row0 * MOE_I * 2);
            } else {
              args.emplace_back(rd.hp, nrows * MOE_I * 2, row0 * MOE_I * 2);
              args.emplace_back(rd.yp, nrows * ROW_BYTES, row0 * ROW_BYTES);
            }
            for (int j = 0; j < n; ++j) args.push_back(expert_bo[jobs[st][j0 + j].first]);
            if (dyn)
              rd.dyn_calls.push_back({key, args});
            else
              rl.add(apps.at(key), args);
          }
      rounds.push_back(std::move(rd));
    }
  }

  // A B C D C' C D': the cases by program, in case order
  std::vector<std::vector<Case *>> by_program;
  for (Case &c : cases) {
    auto same = std::find_if(by_program.begin(), by_program.end(),
                             [&](const auto &v) { return dqmm::app_name(v[0]->s) == dqmm::app_name(c.s); });
    if (same == by_program.end())
      by_program.push_back({&c});
    else
      same->push_back(&c);
  }
  std::vector<Case *> chained;
  Case again; // the second C: C's first case into a y of its own, so that this call is checked alone
  if (by_program.size() >= 4) {
    const auto &C = by_program[2], &D = by_program[3];
    again = *C[0];
    again.y = xrt::ext::bo{device, C[0]->y.size()};
    chained = {by_program[0][0], by_program[1][0], C[0], D[0], C[C.size() > 1], &again, D[D.size() > 1]};
    for (Case *c : chained) chain.add(apps.at(c->key), {c->x, c->w, c->y});
  }

  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  // a case's y against cpux on the sampled rows: rel L2 over them, and whether it passes
  auto check = [](Case &c) {
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const dqmm::Shape &s = c.s;
    // ab: one 64-wide panel, y [L_pad][256] holds it once per core: check the first 64
    const int K = s.k, y_cols = c.p->N / dqmm::N_TILE * s.n_out(), N = s.bf16w ? dqmm::N_TILE : c.p->N;
    // the sampled rows: the first 24 and the last 8
    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 24 || t >= c.L - 8) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * N);
    for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], c.x.map<uint16_t *>() + (size_t)rows[i] * K, K * 2);
    if (s.bf16w) {
      // W [64 n][K] from the MMAC order [K chunk][8 g][64 n][32 k], as w[K][N] for matmul_kn
      const uint16_t *wp = c.w.map<uint16_t *>();
      std::vector<float> wkn((size_t)K * N), y((size_t)R * N);
      for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
          wkn[(size_t)k * N + n] = cpux::from_bf16(wp[(((size_t)(k / 256) * 8 + (k % 256) / 32) * 64 + n) * 32 + k % 32]);
      cpux::matmul_kn(xs.data(), wkn.data(), R, K, N, y.data());
      for (size_t i = 0; i < y.size(); ++i) ref[i] = cpux::to_bf16(y[i]);
    } else {
      cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, xs.data(), R, ref.data());
    }
    const int cols = s.bf16w ? dqmm::N_TILE : y_cols;
    std::vector<float> want((size_t)R * cols);
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < cols; ++n) {
        if (s.glu) {
          // panel p: gate rows 64p..64p+31, up rows 64p+32..
          const int p = n / 32, j = n % 32;
          const float g = cpux::from_bf16(ref[(size_t)i * N + 64 * p + j]);
          const float u = cpux::from_bf16(ref[(size_t)i * N + 64 * p + 32 + j]);
          want[(size_t)i * cols + n] = cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * u);
        } else {
          want[(size_t)i * cols + n] = cpux::from_bf16(ref[(size_t)i * N + n]);
        }
      }
    double num = 0, den = 0, dot = 0, nn = 0;
    int bad = 0;
    const uint16_t *y = c.y.map<uint16_t *>();
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < cols; ++n) {
        const double got = cpux::from_bf16(y[(size_t)rows[i] * y_cols + n]), w = want[(size_t)i * cols + n];
        num += (got - w) * (got - w);
        den += w * w;
        dot += got * w;
        nn += got * got;
        bad += !std::isfinite(got);
      }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
    return std::tuple{rel, cosine, rel <= kMaxRel && cosine >= kMinCos && !bad};
  };
  int fails = 0;
  for (Case &c : cases) {
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const double us = many.run_ms() * 1000 / many.size();
    const auto [rel, cosine, ok] = check(c);
    fails += !ok;
    const dqmm::Shape &s = c.s;
    const int K = s.k, N = s.bf16w ? dqmm::N_TILE : c.p->N;
    std::printf("%-10s %-10s N %5d K %4d L %5d  rel L2 %.2e cos %.7f  %s  %8.1f us/call  %6.1f TFLOP/s\n", c.p->name,
                dqmm::app_name(s), N, K, c.L, rel, cosine, ok ? "PASS" : "FAIL", us, 2.0 * c.L * N * K / us / 1e6);
  }

  if (!chained.empty()) {
    std::printf("chain A B C D C' C D' (%s):\n", rerun ? "rerun" : "no rerun");
    for (size_t i = 0; i < chained.size(); ++i)
      std::printf("  %-14s %s\n", chained[i]->key.c_str(), npu.kernel_reports()[i].name.c_str());
    for (Case *c : chained) {
      std::memset(c->y.map<char *>(), 0xff, c->y.size());
      c->y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    double first = chain.run_ms(), best = 1e9;
    std::set<Case *> checked;
    for (Case *c : chained)
      if (checked.insert(c).second) {
        const auto [rel, cosine, ok] = check(*c);
        fails += !ok;
        std::printf("  %-14s%s rel L2 %.2e cos %.7f  %s\n", c->key.c_str(), c == &again ? " (again)" : "", rel, cosine,
                    ok ? "PASS" : "FAIL");
      }
    for (int i = 0; i < iters; ++i) best = std::min(best, chain.run_ms());
    std::printf("  %.1f us/runlist (best of %d, first %.1f)\n", best * 1000, iters, first * 1000);
  }

  // One run of a round: its runlist (warm kernels after the first call), or --dyn 1: the engine's way, npu_dynamic_list, every call a
  // cold kernel (see dqmm/NOTES.md section 7: warm job calls can hang at random, cold calls never did in the tests).
  auto run_round = [&](Round &rd, npu_utils::npu_runlist &rl) -> double {
    if (!dyn) return rl.run_ms();
    const auto start = std::chrono::steady_clock::now();
    npu_utils::npu_dynamic_list &list = npu.dynamic_list();
    list.clear();
    for (auto &call : rd.dyn_calls) list.add(apps.at(call.first), call.second);
    list.execute();
    list.wait();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  for (Round &rd : rounds) {
    npu_utils::npu_runlist &rl = npu.runlist(rd.name);
    const double first = run_round(rd, rl);
    rd.yp.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    // sampled pairs: every 37th pool row that holds one
    std::vector<size_t> sample;
    for (size_t r = 0; r < rd.pairs.size(); r += 37)
      if (rd.pairs[r].first >= 0) sample.push_back(r);
    const uint16_t *x = rd.x.map<uint16_t *>(), *yp = rd.yp.map<uint16_t *>();
    const uint8_t *ew = experts.map<uint8_t *>();
    double num = 0, den = 0, dot = 0, nn = 0;
    int bad = 0;
    const float one = 1.0f;
#pragma omp parallel for num_threads(8) reduction(+ : num, den, dot, nn, bad) schedule(dynamic)
    for (size_t i = 0; i < sample.size(); ++i) {
      const size_t r = sample[i];
      const int e = rd.pair_expert[r];
      std::vector<uint16_t> y(D);
      cpux::expert_ffn(ew + (size_t)e * EXPERT_BYTES, x + (size_t)rd.pairs[r].first * D, 1, &one, y.data());
      for (int n = 0; n < D; ++n) {
        const double got = cpux::from_bf16(yp[r * D + n]), w = cpux::from_bf16(y[n]);
        num += (got - w) * (got - w);
        den += w * w;
        dot += got * w;
        nn += got * got;
        bad += !std::isfinite(got);
      }
    }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
    const bool ok = rel <= kMaxRel && cosine >= kMinCos && !bad;
    fails += !ok;
    double best = 1e9;
    for (int i = 0; i < iters; ++i) best = std::min(best, run_round(rd, rl));
    size_t used = 0;
    for (auto &p : rd.pairs) used += p.first >= 0;
    const int n64 = (int)std::count(rd.job_rows.begin(), rd.job_rows.end(), 64);
    std::printf("moe L %5d: %d jobs (%d of 64 rows, %d of 32; %zu of %zu rows used), %zu calls; %zu pairs checked, rel L2 %.2e "
                "cos %.7f  %s  %.2f ms/round (first %.2f)\n",
                rd.L, rd.n_jobs, n64, rd.n_jobs - n64, used, rd.pairs.size(), dyn ? rd.dyn_calls.size() : rl.size(), sample.size(), rel, cosine,
                ok ? "PASS" : "FAIL", best, first);
  }
  return fails ? 1 : 0;
}
