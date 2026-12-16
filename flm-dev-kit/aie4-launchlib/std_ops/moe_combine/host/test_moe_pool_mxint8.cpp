//===- test_moe_pool.cpp - the MXINT8 prefill MoE through the token pool, on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   test_moe_pool.exe --package DIR [--L 8,256,2048] [--pool ROWS] [--iters 3]
// The MX form of moe_combine/host/test_moe_pool.cpp: x, sy, h and y are MX33 rows (33 B for 32 values);
// moe_gather_mxint8 -> dqmm_mxint8 jobs -> moe_combine_mxint8 (fp32 accumulate, bf16 out). The host
// decodes MX33 with mxint8_ref::dequantize (= the NPU's identity MMAC for finite values).
// The batched MoE of one layer two ways, on random Q4_K experts and random routing:
//   A (the engine before): x gathered on the host into a pool of every (token, slot), the
//     dqmm jobs, the weighted sum on the host (slot order);
//   B (the engine now, qwen3_6_moe_prefill.hpp run_moe): rounds of at most --pool rows
//     (default the gather's 8448), each moe_gather -> gate|up -> down -> moe_combine.
// Checked: B bit for bit against the host sum of A's y in B's order (round by round, a
// round's rows of a token in slot order); one round: B equals A. Timed: best of --iters
// (host work and NPU, as the engine runs it).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_mxint8_seq.hpp"
#include "moe_combine_mxint8_seq.hpp"
#include "moe_gather_mxint8_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

namespace {

/// Random Q4_K chunks: s, m < 64, S and M bf16 scaled so w stays O(scale) (test_dqmm's).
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

float f32(uint16_t b) { return q4kc::bf16_to_float(b); }
uint16_t bf16(float f) { return q4kc::float_to_bf16(f); }

constexpr int kJobsPerCall[] = {64, 32, 16, 8, 4, 2, 1};
constexpr int kJobCallSizes = 7;
constexpr size_t X33 = D / 32 * 33, H33 = MOE_I / 32 * 33; // MX33 bytes of an x / y row and of an h row

/// n values (a multiple of 32) of MX33 blocks -> fp32
void decode33(const uint8_t *u, int n, float *y) {
  int8_t m[D];
  uint8_t e[D / 32];
  mxint8_ref::unpack33(u, n, m, e);
  mxint8_ref::dequantize(m, e, n, y);
}

struct Job {
  int expert, first, real; // first: its first pair in `pairs`; real: its pairs
};

} // namespace

int main(int argc, char **argv) {
  std::string package, Ls = "8,256,2048";
  int pool_rows = moe_gather_mxint8::COLS * moe_gather_mxint8::SETS * moe_gather_mxint8::SET_ROWS, iters = 3;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--pool") pool_rows = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  const int gather_rows = moe_gather_mxint8::COLS * moe_gather_mxint8::SETS * moe_gather_mxint8::SET_ROWS;
  if (pool_rows < 64 || pool_rows % 64 || pool_rows > gather_rows) {
    std::printf("--pool: a multiple of 64, 64 .. %d\n", gather_rows);
    return 1;
  }
  std::vector<int> lens;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) lens.push_back(std::stoi(s));
  }
  const int max_L = *std::max_element(lens.begin(), lens.end());
  const int max_rounds = (max_L * TOPK + EXPERTS * 63 + pool_rows - 64) / (pool_rows - 63);
  const size_t gtab_bytes = ((size_t)moe_gather_mxint8::COLS * moe_gather_mxint8::TAB_COL_WORDS * 4 + 4095) / 4096 * 4096;
  const size_t ctab_bytes = ((size_t)(max_L + moe_combine_mxint8::COLS) * moe_combine_mxint8::TAB_WORDS * 4 + 4095) / 4096 * 4096;
  const size_t full_rows = (size_t)max_L * TOPK + EXPERTS * 64; // A's pool

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  // act: x [max_L][X33] MX33, sy [max_L][X33] MX33, acc [max_L][D] fp32, moe_out [max_L][D] bf16
  const size_t x_at = 0, sy_at = (size_t)max_L * X33, acc_at = 2 * sy_at, out_at = acc_at + (size_t)max_L * D * 4;
  xrt::bo act = xrt::ext::bo{device, out_at + (size_t)max_L * D * 2};
  // B's pool: xy (+ the scratch set), h, the tables of each round
  const size_t xy_at = 0, h_at = (size_t)(pool_rows + moe_gather_mxint8::SET_ROWS) * X33;
  const size_t gtab_at = (h_at + (size_t)pool_rows * H33 + 4095) / 4096 * 4096;
  const size_t ctab_at = gtab_at + max_rounds * gtab_bytes;
  xrt::bo pool = xrt::ext::bo{device, ctab_at + max_rounds * ctab_bytes};
  // A's pool: x, h, y of every pair
  xrt::bo full_x = xrt::ext::bo{device, full_rows * X33}, full_h = xrt::ext::bo{device, full_rows * H33},
          full_y = xrt::ext::bo{device, full_rows * X33};
  xrt::bo experts = xrt::ext::bo{device, (size_t)EXPERTS * EXPERT_BYTES};
  random_chunks(experts.map<uint8_t *>(), (size_t)EXPERTS * EXPERT_BYTES, 99, 0.25f);
  experts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::vector<xrt::bo> expert_bo;
  for (int e = 0; e < EXPERTS; ++e)
    expert_bo.emplace_back(experts, EXPERT_BYTES, (size_t)e * EXPERT_BYTES);

  npu_utils::npu_app job_apps[2][2][kJobCallSizes]; // [stage][setup][call size], as the engine's
  for (int stage = 0; stage < 2; ++stage)
    for (int setup = 0; setup < 2; ++setup)
      for (int index = 0; index < kJobCallSizes; ++index)
        job_apps[stage][setup][index] = npu.create_dynamic_app(std::make_unique<dqmm_mxint8::jobs_metadata>(
            stage ? MOE_I : D, !stage, setup ? 64 : 32, kJobsPerCall[index], stage ? D : 2 * MOE_I, Bind{0, 0},
            Bind{2, stage ? EXPERT_DOWN_AT : 0}, Bind{1, 0}));
  const npu_utils::npu_app gather_app = npu.create_dynamic_app(
      std::make_unique<moe_gather_mxint8::metadata>(Bind{0, x_at}, Bind{1, 0}, Bind{2, xy_at}));
    std::map<int, std::array<npu_utils::npu_app, 4>> combine_apps;
  const size_t scratch_at = xy_at + (size_t)pool_rows * X33;
  for (int L : lens)
    for (int mode = 0; mode < 4; ++mode)
      combine_apps[L][mode] = npu.create_dynamic_app(std::make_unique<moe_combine_mxint8::metadata>(
          L, mode, Bind{0, xy_at}, Bind{1, mode & moe_combine_mxint8::kShared ? sy_at : acc_at}, Bind{2, 0},
          Bind{1, mode & moe_combine_mxint8::kBf16 ? out_at : acc_at}, Bind{0, scratch_at}));
  npu.build();
  npu_utils::npu_dynamic_list &calls = npu.dynamic_list();

  // the job calls of jobs[setup][first .. first + count) at pool rows from row0: gate|up (x -> h), then down (h -> y)
  auto add_jobs = [&](int stage, int setup, const std::vector<Job> &jobs, size_t first, size_t count, size_t row0,
                      xrt::bo &xb, xrt::bo &hb, xrt::bo &yb) {
    const int job_rows = setup ? 64 : 32;
    for (size_t done = 0; done < count;) {
      int call_size = kJobCallSizes - 1;
      for (int index = 0; index < kJobCallSizes; ++index)
        if ((size_t)kJobsPerCall[index] <= count - done) {
          call_size = index;
          break;
        }
      const size_t n = kJobsPerCall[call_size], r = row0 + done * job_rows, rows = n * job_rows;
      std::vector<xrt::bo> args;
      args.emplace_back(stage ? hb : xb, rows * (stage ? H33 : X33), r * (stage ? H33 : X33));
      args.emplace_back(stage ? yb : hb, rows * (stage ? X33 : H33), r * (stage ? X33 : H33));
      for (size_t j = 0; j < n; ++j)
        args.push_back(expert_bo[jobs[first + done + j].expert]);
      calls.add(job_apps[stage][setup][call_size], args);
      done += n;
    }
  };

  using clock = std::chrono::steady_clock;
  auto ms_since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
  int fails = 0;
  for (int L : lens) {
    std::mt19937 gen(L);
    std::normal_distribution<float> nd(0, 1);
    uint8_t *x = (uint8_t *)(act.map<char *>() + x_at);
    std::vector<float> xf((size_t)L * D), syd((size_t)L * D);
    {
      std::vector<int8_t> m((size_t)L * D);
      std::vector<uint8_t> e((size_t)L * D / 32);
      for (size_t i = 0; i < (size_t)L * D; ++i) {
        xf[i] = nd(gen);
        syd[i] = 0.5f * nd(gen);
      }
      mxint8_ref::quantize(xf.data(), xf.size(), m.data(), e.data());
      mxint8_ref::pack33(m.data(), e.data(), xf.size(), x);
      mxint8_ref::quantize(syd.data(), syd.size(), m.data(), e.data());
      mxint8_ref::pack33(m.data(), e.data(), syd.size(), (uint8_t *)(act.map<char *>() + sy_at));
      mxint8_ref::dequantize(m.data(), e.data(), syd.size(), syd.data()); // sy as the NPU reads it
    }
    // routing: each token's top 8 of random logits, softmax weights; the shared expert's weight a bf16 value
    std::vector<int> top((size_t)L * TOPK);
    std::vector<float> weight((size_t)L * TOPK), sw(L);
    for (int t = 0; t < L; ++t) {
      float logit[EXPERTS];
      for (float &v : logit) v = nd(gen);
      int idx[EXPERTS];
      std::iota(idx, idx + EXPERTS, 0);
      std::partial_sort(idx, idx + TOPK, idx + EXPERTS, [&](int a, int b) { return logit[a] > logit[b]; });
      float sum = 0;
      for (int k = 0; k < TOPK; ++k) sum += std::exp(logit[idx[k]] - logit[idx[0]]);
      for (int k = 0; k < TOPK; ++k) {
        top[t * TOPK + k] = idx[k];
        weight[t * TOPK + k] = std::exp(logit[idx[k]] - logit[idx[0]]) / sum;
      }
      sw[t] = f32(bf16(1.0f / (1.0f + std::exp(-nd(gen)))));
    }
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    // the jobs (as run_moe): each expert's pairs in token order, 64 a job, the rest 32 when it fits
    int first_pair[EXPERTS + 1] = {}, cursor[EXPERTS];
    for (int p = 0; p < L * TOPK; ++p) ++first_pair[top[p] + 1];
    for (int e = 0; e < EXPERTS; ++e) {
      cursor[e] = first_pair[e];
      first_pair[e + 1] += first_pair[e];
    }
    std::vector<int> pairs((size_t)L * TOPK);
    for (int p = 0; p < L * TOPK; ++p) pairs[cursor[top[p]]++] = p;
    std::vector<Job> jobs[2];
    for (int e = 0; e < EXPERTS; ++e)
      for (int f = first_pair[e]; f < first_pair[e + 1]; f += 64) {
        const int left = first_pair[e + 1] - f;
        jobs[left <= 32 ? 0 : 1].push_back({e, f, std::min(left, 64)});
      }

    // ---- A: the host gather, the jobs over every pair, the host sum (slot order)
    std::vector<int> a_row((size_t)L * TOPK);
    for (int setup = 1; setup >= 0; --setup)
      for (size_t j = 0; j < jobs[setup].size(); ++j) {
        const size_t row0 = (setup ? 0 : jobs[1].size() * 64) + j * (setup ? 64 : 32);
        for (int k = 0; k < jobs[setup][j].real; ++k) a_row[pairs[jobs[setup][j].first + k]] = (int)(row0 + k);
      }
    std::vector<uint16_t> a_out((size_t)L * D);
    double a_ms = 1e9, a_jobs_ms = 1e9;
    for (int it = 0; it < iters; ++it) {
      const auto t0 = clock::now();
      uint8_t *px = full_x.map<uint8_t *>();
#pragma omp parallel for num_threads(8)
      for (int p = 0; p < L * TOPK; ++p) std::memcpy(px + (size_t)a_row[p] * X33, x + (size_t)(p / TOPK) * X33, X33);
      full_x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      calls.clear();
      for (int stage = 0; stage < 2; ++stage)
        for (int setup = 1; setup >= 0; --setup)
          add_jobs(stage, setup, jobs[setup], 0, jobs[setup].size(), setup ? 0 : jobs[1].size() * 64, full_x, full_h,
                   full_y);
      const auto j0 = clock::now();
      calls.execute();
      calls.wait();
      a_jobs_ms = std::min(a_jobs_ms, ms_since(j0));
      full_y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint8_t *py = full_y.map<uint8_t *>();
#pragma omp parallel for num_threads(8)
      for (int t = 0; t < L; ++t) {
        float yd[TOPK][D];
        for (int k = 0; k < TOPK; ++k) decode33(py + (size_t)a_row[t * TOPK + k] * X33, D, yd[k]);
        for (int i = 0; i < D; ++i) {
          float sum = f32(bf16(syd[(size_t)t * D + i] * sw[t]));
          for (int k = 0; k < TOPK; ++k) sum += f32(bf16(yd[k][i] * weight[t * TOPK + k]));
          a_out[(size_t)t * D + i] = bf16(sum);
        }
      }
      a_ms = std::min(a_ms, ms_since(t0));
    }

    // ---- B: the token pool (run_moe's plan, then the NPU)
    struct Round {
      size_t first[2] = {}, count[2] = {};
      int rows = 0;
    };
    std::vector<int> pair_round((size_t)L * TOPK), pair_row((size_t)L * TOPK);
    size_t n_rounds = 0;
    double b_ms = 1e9, plan_ms = 1e9;
    for (int it = 0; it < iters; ++it) {
      const auto t0 = clock::now();
      std::vector<Round> rounds(1);
      for (int setup = 1; setup >= 0; --setup)
        for (size_t index = 0; index < jobs[setup].size(); ++index) {
          if (rounds.back().rows + (setup ? 64 : 32) > pool_rows) rounds.emplace_back();
          Round &r = rounds.back();
          if (!r.count[setup]) r.first[setup] = index;
          ++r.count[setup];
          r.rows += setup ? 64 : 32;
        }
      n_rounds = rounds.size();
      constexpr int kSetRows = moe_gather_mxint8::SET_ROWS, kSetWords = moe_gather_mxint8::SET_WORDS, kCols = moe_gather_mxint8::COLS;
      for (size_t r = 0; r < rounds.size(); ++r) {
        std::vector<int32_t> sets;
        for (int setup = 1; setup >= 0; --setup)
          for (size_t index = 0; index < rounds[r].count[setup]; ++index) {
            const Job &j = jobs[setup][rounds[r].first[setup] + index];
            const int row0 = (setup ? 0 : (int)rounds[r].count[1] * 64) + (int)index * (setup ? 64 : 32);
            for (int k = 0; k < j.real; ++k) {
              pair_round[pairs[j.first + k]] = (int)r;
              pair_row[pairs[j.first + k]] = row0 + k;
            }
            for (int k0 = 0; k0 < j.real; k0 += kSetRows) {
              sets.push_back((row0 + k0) / kSetRows);
              for (int k = k0; k < k0 + kSetRows; ++k) sets.push_back(pairs[j.first + (k < j.real ? k : 0)] / TOPK);
            }
          }
        while (sets.size() < (size_t)kCols * kSetWords) {
          sets.push_back(pool_rows / kSetRows);
          sets.insert(sets.end(), kSetRows, 0);
        }
        int32_t *tab = (int32_t *)(pool.map<char *>() + gtab_at + r * gtab_bytes);
        const int count = (int)(sets.size() / kSetWords);
        for (int c = 0; c < kCols; ++c) {
          int32_t *column = moe_gather_mxint8::table_column(tab, c, (count - c + kCols - 1) / kCols, pool_rows / kSetRows);
          for (int s = c; s < count; s += kCols, column += kSetWords)
            std::memcpy(column, &sets[(size_t)s * kSetWords], kSetWords * 4);
        }
      }
#pragma omp parallel for num_threads(8)
      for (int t = 0; t < L; ++t)
        for (size_t r = 0; r < rounds.size(); ++r) {
          int32_t *row = (int32_t *)(pool.map<char *>() + ctab_at + r * ctab_bytes) +
                         (size_t)moe_combine_mxint8::table_row(L, t) * moe_combine_mxint8::TAB_WORDS;
          int n = 0;
          for (int k = 0; k < TOPK; ++k)
            if (pair_round[t * TOPK + k] == (int)r) {
              row[moe_combine_mxint8::TAB_IDX_ROW + n] = pair_row[t * TOPK + k];
              std::memcpy(&row[moe_combine_mxint8::TAB_IDX_W + n], &weight[t * TOPK + k], 4);
              ++n;
            }
          row[moe_combine_mxint8::TAB_IDX_N] = n;
          std::memcpy(&row[moe_combine_mxint8::TAB_IDX_SW], &sw[t], 4);
        }
      pool.sync(XCL_BO_SYNC_BO_TO_DEVICE, max_rounds * (gtab_bytes + ctab_bytes), gtab_at);
      calls.clear();
      for (size_t r = 0; r < rounds.size(); ++r) {
        calls.add(gather_app, {act, xrt::bo(pool, gtab_bytes, gtab_at + r * gtab_bytes), pool});
        xrt::bo xy(pool, (size_t)pool_rows * X33, xy_at), h(pool, (size_t)pool_rows * H33, h_at);
        for (int stage = 0; stage < 2; ++stage)
          for (int setup = 1; setup >= 0; --setup)
            add_jobs(stage, setup, jobs[setup], rounds[r].first[setup], rounds[r].count[setup],
                     setup ? 0 : rounds[r].count[1] * 64, xy, h, xy);
        const int mode = (r == 0 ? moe_combine_mxint8::kShared : 0) | (r + 1 == rounds.size() ? moe_combine_mxint8::kBf16 : 0);
        calls.add(combine_apps.at(L)[mode], {pool, act, xrt::bo(pool, ctab_bytes, ctab_at + r * ctab_bytes)});
      }
      plan_ms = std::min(plan_ms, ms_since(t0));
      calls.execute();
      calls.wait();
      b_ms = std::min(b_ms, ms_since(t0));
    }
    act.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *b_out = (const uint16_t *)(act.map<char *>() + out_at);
    const uint8_t *py = full_y.map<uint8_t *>();
    // B's order over A's y: round by round, a round's rows in slot order
    size_t off = 0, off_a = 0;
    std::vector<float> yd((size_t)TOPK * D);
    for (int t = 0; t < L; ++t) {
      for (int k = 0; k < TOPK; ++k) decode33(py + (size_t)a_row[t * TOPK + k] * X33, D, &yd[(size_t)k * D]);
      for (int i = 0; i < D; ++i) {
        float sum = f32(bf16(syd[(size_t)t * D + i] * sw[t]));
        for (size_t r = 0; r < n_rounds; ++r)
          for (int k = 0; k < TOPK; ++k)
            if (pair_round[t * TOPK + k] == (int)r) sum += f32(bf16(yd[(size_t)k * D + i] * weight[t * TOPK + k]));
        off += b_out[(size_t)t * D + i] != bf16(sum);
        off_a += b_out[(size_t)t * D + i] != a_out[(size_t)t * D + i];
      }
    }

    const bool ok = off == 0 && (n_rounds > 1 || off_a == 0);
    fails += !ok;
    std::printf("L %5d, pool %d rows: %zu rounds, %zu + %zu jobs; B vs host sum in B's order: %zu of %zu differ; "
                "B vs A: %zu differ  %s\n",
                L, pool_rows, n_rounds, jobs[1].size(), jobs[0].size(), off, (size_t)L * D, off_a, ok ? "PASS" : "FAIL");
    std::printf("         A (host gather + jobs + host sum) %.2f ms, its jobs %.2f ms;  B (plan %.2f + NPU) %.2f ms   (best "
                "of %d)\n",
                a_ms, a_jobs_ms, plan_ms, b_ms, iters);
  }
  return fails ? 1 : 0;
}
