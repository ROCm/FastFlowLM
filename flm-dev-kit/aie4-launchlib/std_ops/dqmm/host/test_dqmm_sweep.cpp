//===- test_dqmm_sweep.cpp - dqmm: free K, L, N, GLU on the image, the plan and the MoE jobs, against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A sweep of the shapes that no fixed test has (step 7c, 2026-11-14). The cross product of --K, --N, --L (and --glu) is run in one of
// three modes. Each case is one runlist of 1 cold call and --calls reruns. The cold call alone runs first (y poisoned), then the
// runlist (y poisoned): both y must be finite on the rows < L, equal to the CPU (cosine >= 0.99999, rel L2 <= 1e-3 on the sampled
// rows: the first 24, the last 8, every 61st) and equal to each other bit for bit; the rows past the padded rows keep their poison.
//
//   --mode lin   (default) dqmm::linear_metadata: the engine's entry. plan() picks the image (L1-fed) or the stream image dqmm_s.
//                x and y have linear_rows(K, L, N, glu) rows. The line says which path ran.
//   --mode img   the image dqmm forced (N a multiple of 256, at least 512), M tiles as image_tiles; --tiles 2|4 forces them.
//                x and y have padded_rows(L) rows (L rounded up to 64).
//   --mode jobs  dqmm::jobs_metadata: the MoE jobs. --L is the list of job counts (1 .. 64), --rows 32,64 the rows of a job.
//                Each job has its own random weights (buffer w.arg + j); each job's first 3 and last 3 rows are checked.
//
//   test_dqmm_sweep.exe --package DIR [--mode lin|img|jobs] [--K 512,2048] [--N 1024,2048] [--L 1,7,64] [--glu 0|1|2] [--calls 5]
//                       [--rows 32,64] [--tiles 0|2|4] [--first 1]
//
// --glu 2: both (default 0). --first 1: the cold call only (a new process is a cold start: the test of the first call after a load).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <sstream>

namespace {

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

constexpr double kMaxRel = 1e-3, kMinCos = 0.99999; // against the CPU (user, 2026-11-09): the same limits as the other dqmm tests
constexpr int kGuardRows = 16;
float silu(float g) { return g / (1.0f + std::exp(-g)); }

std::vector<int> ints(const std::string &s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) v.push_back(std::stoi(t));
  return v;
}

uint64_t hash_rows(const uint16_t *p, size_t words) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < words; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct Case {
  std::string key, path;
  int K, L, N, jobs = 0, job_rows = 0, rows = 0, y_cols = 0;
  bool glu;
  xrt::bo x, y;
  std::vector<xrt::bo> w;
};

} // namespace

int main(int argc, char **argv) {
  std::string package, mode = "lin", ks = "2048", ns = "1024", ls = "1,64,100", rows_arg = "32,64";
  int glu_mode = 0, calls = 5, tiles_arg = 0, first = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--mode") mode = argv[i + 1];
    else if (o == "--K") ks = argv[i + 1];
    else if (o == "--N") ns = argv[i + 1];
    else if (o == "--L") ls = argv[i + 1];
    else if (o == "--glu") glu_mode = std::atoi(argv[i + 1]);
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--rows") rows_arg = argv[i + 1];
    else if (o == "--tiles") tiles_arg = std::atoi(argv[i + 1]);
    else if (o == "--first") first = std::atoi(argv[i + 1]);
  }
  if (first) calls = 0;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0}; // lin, img
  const Bind jx{0, 0}, jy{1, 0}, jw{2, 0}; // jobs: x, y, then one weight buffer a job

  std::vector<std::unique_ptr<Case>> cases;
  int skipped = 0;
  for (int K : ints(ks))
    for (int N : ints(ns))
      for (int g = 0; g < 2; ++g) {
        if (glu_mode != 2 && g != glu_mode) continue;
        const bool glu = g != 0;
        for (int L : ints(ls)) {
          for (int job_rows : mode == "jobs" ? ints(rows_arg) : std::vector<int>{0}) {
            auto c = std::make_unique<Case>();
            c->K = K, c->N = N, c->glu = glu;
            c->y_cols = glu ? N / 2 : N;
            Bind a_x = bx, a_w = bw, a_y = by;
            std::unique_ptr<npu_utils::npu_metadata> meta;
            try {
              if (mode == "lin") {
                const dqmm::Plan p = dqmm::plan(K, L, N, glu);
                c->path = p.stream ? "stream" : "image";
                c->L = L, c->rows = dqmm::linear_rows(K, L, N, glu);
                meta = std::make_unique<dqmm::linear_metadata>(K, L, N, glu, bx, bw, by);
              } else if (mode == "img") {
                if (N % dqmm::kRoundCols || N / dqmm::kRoundCols < 2) {
                  std::printf("skip K %d N %d L %d glu %d: the image needs N a multiple of %d, at least %d\n", K, N, L, g, dqmm::kRoundCols,
                              2 * dqmm::kRoundCols);
                  ++skipped;
                  continue;
                }
                const int tiles = tiles_arg ? tiles_arg : dqmm::image_tiles(K, L, glu);
                const dqmm::Shape s = dqmm::img_shape(K, tiles, glu);
                c->path = std::format("image{}t", tiles);
                c->L = L, c->rows = dqmm::padded_rows(L);
                meta = std::make_unique<dqmm::metadata>(s, L, N, bx, bw, by);
                meta->rerun = true;
              } else if (mode == "jobs") {
                if (N % dqmm::kRoundCols || N / dqmm::kRoundCols < 2) {
                  std::printf("skip K %d N %d jobs %d glu %d: the image needs N a multiple of %d, at least %d\n", K, N, L, g, dqmm::kRoundCols,
                              2 * dqmm::kRoundCols);
                  ++skipped;
                  continue;
                }
                c->path = std::format("jobs{}x{}", L, job_rows);
                c->jobs = L, c->job_rows = job_rows, c->L = L * job_rows, c->rows = L * job_rows;
                a_x = jx, a_y = jy, a_w = jw;
                meta = std::make_unique<dqmm::jobs_metadata>(K, glu, job_rows, L, N, jx, jw, jy);
                meta->rerun = true;
              } else {
                throw std::invalid_argument("--mode lin, img or jobs");
              }
            } catch (const std::invalid_argument &e) {
              std::printf("skip K %d N %d L %d glu %d: %s\n", K, N, L, g, e.what());
              ++skipped;
              continue;
            }
            (void)a_x, (void)a_w, (void)a_y;
            c->key = std::format("{}{}_K{}_N{}_L{}{}", mode, glu ? "_glu" : "", K, N, L, job_rows ? std::format("_r{}", job_rows) : "");
            const size_t wb = q4kc::chunk_bytes(N, K);
            c->x = xrt::ext::bo{device, (size_t)c->rows * K * 2};
            c->y = xrt::ext::bo{device, (size_t)(c->rows + kGuardRows) * c->y_cols * 2};
            uint16_t *x = c->x.map<uint16_t *>();
            cpux::normal_fill((size_t)c->rows * K, L + K + N, [x](size_t i, float v) { x[i] = cpux::to_bf16(v); });
            c->x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            for (int j = 0; j < (mode == "jobs" ? c->jobs : 1); ++j) {
              xrt::bo w = xrt::ext::bo{device, wb};
              random_chunks(w.map<uint8_t *>(), wb, 17 + N + K + 1000003ull * j, 0.25f);
              w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
              c->w.push_back(w);
            }
            npu_utils::npu_runlist &one = npu.runlist("one_" + c->key), &many = npu.runlist("many_" + c->key);
            const npu_utils::npu_app app = npu.create_app(std::move(meta));
            std::vector<xrt::bo> args;
            if (mode == "jobs") {
              args = {c->x, c->y};
              for (xrt::bo &w : c->w) args.push_back(w);
            } else {
              args = {c->x, c->w[0], c->y};
            }
            one.add(app, args);
            for (int i = 0; i <= calls; ++i) many.add(app, args);
            cases.push_back(std::move(c));
          }
        }
      }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms; %zu cases, %d skipped\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms(),
              cases.size(), skipped);
  std::fflush(stdout);

  int fails = 0, passes = 0;
  for (auto &cp : cases) {
    Case &c = *cp;
    const int K = c.K, N = c.N, y_cols = c.y_cols;
    // the sampled rows (lin, img: the first 24, the last 8, every 61st; jobs: the first 3 and last 3 rows of each job) and their CPU y
    std::vector<int> rows;
    std::vector<int> row_job;
    if (c.jobs) {
      for (int j = 0; j < c.jobs; ++j)
        for (int t = 0; t < c.job_rows; ++t)
          if (t < 3 || t >= c.job_rows - 3) rows.push_back(j * c.job_rows + t), row_job.push_back(j);
    } else {
      for (int t = 0; t < c.L; ++t)
        if (t < 24 || t >= c.L - 8 || t % 61 == 0) rows.push_back(t), row_job.push_back(0);
    }
    const int R = (int)rows.size();
    std::vector<double> want((size_t)R * y_cols);
    {
      const uint16_t *xh = c.x.map<uint16_t *>();
      for (int i0 = 0; i0 < R;) { // the rows of one weight set (one job) in one q4_matmul call
        int i1 = i0;
        while (i1 < R && row_job[i1] == row_job[i0]) ++i1;
        const int n_rows = i1 - i0;
        std::vector<uint16_t> xs((size_t)n_rows * K), ref((size_t)n_rows * N);
        for (int i = i0; i < i1; ++i) std::memcpy(&xs[(size_t)(i - i0) * K], xh + (size_t)rows[i] * K, K * 2);
        cpux::q4_matmul(c.w[row_job[i0]].map<uint8_t *>(), N, K, xs.data(), n_rows, ref.data());
        for (int i = i0; i < i1; ++i)
          for (int n = 0; n < y_cols; ++n) {
            const uint16_t *r = &ref[(size_t)(i - i0) * N];
            if (c.glu) {
              const float gt = cpux::from_bf16(r[64 * (n / 32) + n % 32]), up = cpux::from_bf16(r[64 * (n / 32) + 32 + n % 32]);
              want[(size_t)i * y_cols + n] = cpux::round_to_bf16(cpux::round_to_bf16(silu(gt)) * up);
            } else {
              want[(size_t)i * y_cols + n] = cpux::from_bf16(r[n]);
            }
          }
        i0 = i1;
      }
    }
    auto poison = [&] {
      std::memset(c.y.map<char *>(), 0xff, c.y.size());
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    auto run = [&](const std::string &list) {
      poison();
      double ms = 0;
      try {
        ms = npu.runlist(list).run_ms();
      } catch (const std::exception &e) {
        std::printf("%s: the run failed (%s)\n", list.c_str(), e.what());
        std::fflush(stdout);
        std::exit(1);
      }
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      return ms * 1000 / npu.runlist(list).size();
    };
    run("one_" + c.key);
    const uint16_t *y = c.y.map<uint16_t *>();
    const uint64_t cold = hash_rows(y, (size_t)c.L * y_cols);
    double us = 0;
    bool same = true;
    size_t guard = 0;
    for (size_t i = (size_t)c.rows * y_cols; i < (size_t)(c.rows + kGuardRows) * y_cols; ++i) guard += y[i] != 0xffff;
    std::vector<uint16_t> got_cold(y, y + (size_t)c.L * y_cols);
    if (calls) {
      run("many_" + c.key); // untimed
      us = run("many_" + c.key);
      same = hash_rows(y, (size_t)c.L * y_cols) == cold;
      for (size_t i = (size_t)c.rows * y_cols; i < (size_t)(c.rows + kGuardRows) * y_cols; ++i) guard += y[i] != 0xffff;
    }
    double num = 0, den = 0, dot = 0, nn = 0;
    size_t bad = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < y_cols; ++n) {
        const double w = want[(size_t)i * y_cols + n], got = cpux::from_bf16(got_cold[(size_t)rows[i] * y_cols + n]);
        num += (got - w) * (got - w), den += w * w, dot += got * w, nn += got * got;
        bad += !std::isfinite(got);
      }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
    const bool ok = !bad && same && !guard && rel <= kMaxRel && cosine >= kMinCos;
    fails += !ok, passes += ok;
    // hash: the y bits of the cold run (an A/B of two builds is bit-exact when the hashes are equal)
    std::printf("%-34s %-10s rows %5d  rel L2 %.2e cos %.7f nonfinite %zu guard %zu %s %s %9.1f us hash %016llx\n", c.key.c_str(),
                c.path.c_str(), c.rows, rel, cosine, bad, guard, calls ? (same ? "same" : "DIFF") : "cold", ok ? "PASS" : "FAIL", us,
                (unsigned long long)cold);
    std::fflush(stdout);
  }
  std::printf("dqmm sweep (%s): %d of %zu PASS, %d skipped%s\n", mode.c_str(), passes, cases.size(), skipped, fails ? "  FAIL" : "");
  return fails ? 1 : 0;
}
