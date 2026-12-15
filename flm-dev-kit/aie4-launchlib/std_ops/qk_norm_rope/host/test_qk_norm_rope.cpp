//===- test_qk_norm_rope.cpp - the qk_norm_rope app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random qkv rows, norm weights and a static rope table; q, and k / v in the
// cache rows of their positions, against a CPU reference. One sequence per
// L serves every position (pos is a device-side parameter): each case is one
// call alone (checked: q, k, v, and the cache rows around them untouched),
// then a runlist of 1 cold call + N reruns (--rerun 0: N + 1 warm calls).
// The runlist runs once untimed. Then q,
// k and v are poisoned and it runs timed R times; the output of the first
// timed run is checked (cosine, rel L2, v exact, cache rows around), and
// the checksum of q / k / v is printed (equal checksums = bit-exact to
// another build). us/call = median of R runs / (N + 1). At the end: one
// runlist with all the cases in turn, 2 times, all reruns (each L leaves the
// rings of the cores at another slot); the outputs are poisoned before it
// and must have the checksum of the timed run after it. Case forms: L@pos (rope row = pos),
// L@pos:off (rope_offset off in word 1 of the pos block: rope rows pos + off ..),
// L@posm (a per-chunk M-RoPE table [L][ROPE_DIM], frequency j at position t / h / w
// for j % 3 = 0 / 1 / 2). The reference has cpux::qk_norm_rope's arithmetic on
// the cos / sin rows that the op reads. The shapes come from the op's config.
//
//   test_qk_norm_rope.exe --package DIR [--cases L@pos[:off|m],...] [--calls N] [--runs R] [--rerun 0|1] [--cols N]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qk_norm_rope_seq.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <set>
#include <sstream>
#include <tuple>

using cpux::from_bf16;
using cpux::to_bf16;

using qk_norm_rope::HEAD_DIM, qk_norm_rope::Q_HEADS, qk_norm_rope::KV_HEADS, qk_norm_rope::ROPE_DIM;
using qk_norm_rope::ROPE_HALF, qk_norm_rope::ROW, qk_norm_rope::K_AT, qk_norm_rope::V_AT, qk_norm_rope::Q_LEN;

// Test data: the rope theta of the table (Qwen3.5 / 3.6), and the KV cache
// rows past max_l (as the engine's kv_cache_rows).
constexpr float ROPE_THETA = 1e7f;
constexpr int KV_ROWS_PAD = 192;
constexpr size_t kv_at(int rows, int head, int row) { return ((size_t)head * rows + row) * HEAD_DIM; }

int main(int argc, char **argv) {
  // small (L < COLS: columns with no rows), typical, large; rope offsets; M-RoPE tables
  std::string package, cases_arg = "1@100,1@1000,2@7,4@0,37@5,64@0,256@300,1024@2000,2048@0,1@500:-300,1@100:400,"
                                   "64@300:-200,64@300m,37@5m,1@0,3@0,5@131000,4095@17,16@0,33@40,"
                                   // no limit on L: 4096 / 4097 / 8192 are one pass (up to 3 x 4095 rows), 12286 is the
                                   // smallest call of 2 passes, 16384 has 2 passes (pos 1000: the cache rows of pass 2)
                                   "4096@0,4097@300,8192@17,12286@5,16384@1000";
  int calls = 100, runs = 5, rerun = 1, cols = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--cols") cols = std::atoi(argv[i + 1]); // columns used (0: by L)
  }
  struct Case {
    int L, pos, off = 0;
    int kv_rows = 0;     // rows of a head of the cache of this case
    bool mrope = false;
    std::string key;     // its app
    uint64_t hash = 0;   // of the timed q / k / v
    xrt::bo param, qkv, q, k, v, table;
    std::vector<int> t, h, w;   // M-RoPE positions per row
  };
  std::vector<Case> cases;
  std::stringstream ss(cases_arg);
  for (std::string s; std::getline(ss, s, ',');) {
    Case c{std::stoi(s.substr(0, s.find('@'))), std::stoi(s.substr(s.find('@') + 1))};
    if (s.find(':') != std::string::npos) c.off = std::stoi(s.substr(s.find(':') + 1));
    c.mrope = s.back() == 'm';
    cases.push_back(std::move(c));
  }
  // cos / sin rows (bf16) of position p_j per frequency j, as HF: fp32 angle, rounded
  auto rope_row = [](uint16_t *row, const int *p3) {
    for (int j = 0; j < ROPE_HALF; ++j) {
      const float inv_freq = 1.0f / std::pow(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM);
      const float angle = inv_freq * (float)p3[j % 3];
      row[j] = to_bf16((float)std::cos((double)angle));
      row[ROPE_HALF + j] = to_bf16((float)std::sin((double)angle));
    }
  };
  // the cache of the engine has KV_ROWS_PAD rows past the last position; the rope table covers the
  // rope rows of all cases
  int rope_rows = 0;
  for (Case &c : cases) {
    c.kv_rows = c.pos + c.L + KV_ROWS_PAD;
    rope_rows = std::max(rope_rows, std::max(c.kv_rows, c.pos + c.off + c.L));
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  // the shared inputs: norm weights, the rope table (HF: fp32 angle, cos / sin rounded to bf16)
  xrt::bo norm = xrt::ext::bo{device, 2 * HEAD_DIM * 2}, rope = xrt::ext::bo{device, (size_t)rope_rows * ROPE_DIM * 2};
  std::vector<uint16_t> q_norm(HEAD_DIM), k_norm(HEAD_DIM);
  for (int i = 0; i < HEAD_DIM; ++i) {
    q_norm[i] = to_bf16(ud(gen));
    k_norm[i] = to_bf16(ud(gen));
    norm.map<uint16_t *>()[i] = q_norm[i];
    norm.map<uint16_t *>()[HEAD_DIM + i] = k_norm[i];
  }
  for (int p = 0; p < rope_rows; ++p) {
    const int p3[3] = {p, p, p};
    rope_row(rope.map<uint16_t *>() + (size_t)p * ROPE_DIM, p3);
  }
  norm.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  rope.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  std::set<std::tuple<int, int, bool>> Ls;
  for (Case &c : cases) {
    const size_t cache_elems = (size_t)KV_HEADS * c.kv_rows * HEAD_DIM;
    c.param = xrt::ext::bo{device, 4096};
    c.qkv = xrt::ext::bo{device, (size_t)c.L * ROW * 2};
    c.q = xrt::ext::bo{device, (size_t)c.L * Q_LEN * 2};
    c.k = xrt::ext::bo{device, cache_elems * 2};
    c.v = xrt::ext::bo{device, cache_elems * 2};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[0] = c.pos;
    c.param.map<int32_t *>()[1] = c.off;
    c.table = xrt::ext::bo{device, std::max<size_t>(4096, (size_t)c.L * ROPE_DIM * 2)};
    if (c.mrope) {   // an image-like chunk: t fixed, h / w over a 16-wide grid, offset by 7
      for (int r = 0; r < c.L; ++r) {
        c.t.push_back(c.pos + 3), c.h.push_back(c.pos + 7 + r / 16), c.w.push_back(c.pos + 7 + r % 16);
        const int p3[3] = {c.t[r], c.h[r], c.w[r]};
        rope_row(c.table.map<uint16_t *>() + (size_t)r * ROPE_DIM, p3);
      }
      c.table.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    for (size_t i = 0; i < (size_t)c.L * ROW; ++i) c.qkv.map<uint16_t *>()[i] = to_bf16(nd(gen));
    std::memset(c.q.map<char *>(), 0xff, (size_t)c.L * Q_LEN * 2);
    for (size_t i = 0; i < cache_elems; ++i) c.k.map<uint16_t *>()[i] = c.v.map<uint16_t *>()[i] = (uint16_t)(0x3f00 + (i & 0x7f));
    for (xrt::bo *b : {&c.param, &c.qkv, &c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = c.key = std::format("qkr_L{}_kv{}{}", c.L, c.kv_rows, c.mrope ? "m" : "");
    if (Ls.insert({c.L, c.kv_rows, c.mrope}).second) {
      auto meta = std::make_unique<qk_norm_rope::metadata>(c.L, c.kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                           Bind{4, 0}, Bind{5, 0}, Bind{6, 0}, c.mrope, cols);
      meta->rerun = rerun != 0;
      apps[key] = npu.create_app(std::move(meta));
    }
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    xrt::bo &rope_bo = c.mrope ? c.table : rope;
    npu.runlist("one_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
    for (int i = 0; i <= calls; ++i) npu.runlist("many_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
  }
  for (int i = 0; i < 2; ++i) // all the cases in turn, 2 times: reruns that start at other ring slots
    for (Case &c : cases)
      npu.runlist("mixed").add(apps.at(c.key), {c.param, c.qkv, norm, c.mrope ? c.table : rope, c.q, c.k, c.v});
  // FNV-1a of q, then the written k and v rows
  auto hash_of = [](Case &c) {
    const uint16_t *q = c.q.map<uint16_t *>(), *k = c.k.map<uint16_t *>(), *v = c.v.map<uint16_t *>();
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&](uint16_t x) { hash = (hash ^ x) * 1099511628211ull; };
    for (size_t i = 0; i < (size_t)c.L * Q_LEN; ++i) mix(q[i]);
    for (int t = 0; t < c.L; ++t)
      for (int h = 0; h < KV_HEADS; ++h)
        for (int d = 0; d < HEAD_DIM; ++d) mix(k[kv_at(c.kv_rows, h, c.pos + t) + d]), mix(v[kv_at(c.kv_rows, h, c.pos + t) + d]);
    return hash;
  };
  auto poison = [](Case &c) {
    const size_t cache_elems = (size_t)KV_HEADS * c.kv_rows * HEAD_DIM;
    std::memset(c.q.map<char *>(), 0xff, (size_t)c.L * Q_LEN * 2);
    for (size_t i = 0; i < cache_elems; ++i) c.k.map<uint16_t *>()[i] = c.v.map<uint16_t *>()[i] = (uint16_t)(0x3f00 + (i & 0x7f));
    for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const int kv_rows = c.kv_rows;
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    npu.runlist("one_" + name).run_ms();
    for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<uint16_t> q_ref((size_t)c.L * Q_LEN), k_ref((size_t)c.L * KV_HEADS * HEAD_DIM);
    const uint16_t *qkv = c.qkv.map<uint16_t *>();
    for (int t = 0; t < c.L; ++t) {   // cos / sin: the chunk's row t, or the static row pos + off + t
      const uint16_t *cs = c.mrope ? c.table.map<uint16_t *>() + (size_t)t * ROPE_DIM
                                   : rope.map<uint16_t *>() + (size_t)(c.pos + c.off + t) * ROPE_DIM;
      for (int is_k = 0; is_k < 2; ++is_k) {
        const int heads = is_k ? KV_HEADS : Q_HEADS;
        const uint16_t *src = qkv + (size_t)t * ROW + (is_k ? K_AT : 0);
        const uint16_t *wn = is_k ? k_norm.data() : q_norm.data();
        uint16_t *dst = (is_k ? k_ref.data() : q_ref.data()) + (size_t)t * heads * HEAD_DIM;
        for (int h = 0; h < heads; ++h) {
          const uint16_t *x = src + h * HEAD_DIM;
          double ssq = 0;
          for (int i = 0; i < HEAD_DIM; ++i) ssq += (double)from_bf16(x[i]) * from_bf16(x[i]);
          const float inv = (float)(1.0 / std::sqrt(ssq / HEAD_DIM + qk_norm_rope::EPS));
          std::vector<float> nrm(HEAD_DIM);
          for (int i = 0; i < HEAD_DIM; ++i) nrm[i] = from_bf16(x[i]) * from_bf16(wn[i]) * inv;
          uint16_t *o = dst + h * HEAD_DIM;
          for (int i = 0; i < ROPE_HALF; ++i) {
            const float co = from_bf16(cs[i]), si = from_bf16(cs[ROPE_HALF + i]);
            o[i] = to_bf16(nrm[i] * co - nrm[i + ROPE_HALF] * si);
            o[i + ROPE_HALF] = to_bf16(nrm[i + ROPE_HALF] * co + nrm[i] * si);
          }
          for (int i = ROPE_DIM; i < HEAD_DIM; ++i) o[i] = to_bf16(nrm[i]);
        }
      }
    }
    // check: q, k against the reference, v exact, the cache rows around the written ones
    auto check = [&](const char *when, double us) {
      for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint16_t *q = c.q.map<uint16_t *>(), *k = c.k.map<uint16_t *>(), *v = c.v.map<uint16_t *>();
      double qn = 0, qd = 0, kn = 0, kd = 0, dot = 0, aa = 0, bb = 0;
      long v_bad = 0, k_nan = 0, q_nan = 0, outside = 0;
      uint64_t hash = 1469598103934665603ull; // FNV-1a of q, the k rows, the v rows
      auto mix = [&](uint16_t x) { hash = (hash ^ x) * 1099511628211ull; };
      auto acc = [&](double a, double b) { dot += a * b, aa += a * a, bb += b * b; };
      for (size_t i = 0; i < q_ref.size(); ++i) {
        const double a = from_bf16(q[i]), b = from_bf16(q_ref[i]);
        q_nan += !std::isfinite(a);
        qn += (a - b) * (a - b), qd += b * b;
        acc(a, b), mix(q[i]);
      }
      for (int t = 0; t < c.L; ++t)
        for (int h = 0; h < KV_HEADS; ++h)
          for (int d = 0; d < HEAD_DIM; ++d) {
            const size_t at = kv_at(kv_rows, h, c.pos + t) + d;
            const double a = from_bf16(k[at]), b = from_bf16(k_ref[((size_t)t * KV_HEADS + h) * HEAD_DIM + d]);
            k_nan += !std::isfinite(a);
            kn += (a - b) * (a - b), kd += b * b;
            acc(a, b), mix(k[at]), mix(v[at]);
            v_bad += v[at] != qkv[(size_t)t * ROW + V_AT + h * HEAD_DIM + d];
          }
      for (int h = 0; h < KV_HEADS; ++h) // rows around the written ones keep their sentinel
        for (int row : {c.pos - 1, c.pos + c.L})
          if (row >= 0 && row < kv_rows)
            for (int d = 0; d < HEAD_DIM; ++d) {
              const size_t at = kv_at(kv_rows, h, row) + d;
              outside += k[at] != (uint16_t)(0x3f00 + (at & 0x7f)) || v[at] != (uint16_t)(0x3f00 + (at & 0x7f));
            }
      const double qrel = std::sqrt(qn / qd), krel = std::sqrt(kn / kd), cosine = dot / std::sqrt(aa * bb);
      // the kernel rounds the normed row to bf16 before the rope (the reference does not): ~1.3e-3 is
      // the known error; the limit is 2x that, and the cosine 0.99999
      const bool ok = qrel < 2.8e-3 && krel < 2.8e-3 && cosine >= 0.99999 && !v_bad && !k_nan && !q_nan && !outside;
      fails += !ok;
      c.hash = hash;
      std::printf("L %4d pos %6d rope %-7s %-5s q rel %.2e k rel %.2e cos %.7f v bad %ld outside %ld %s %016llx",
                  c.L, c.pos, c.mrope ? "m-rope" : std::format("{:+d}", c.off).c_str(), when, qrel, krel, cosine,
                  v_bad, outside, ok ? "PASS" : "FAIL", (unsigned long long)hash);
      if (us > 0) std::printf("  %8.1f us/call", us);
      std::printf("\n");
    };
    check("alone", 0);

    // N calls: one untimed run, poison q, k, v, then R timed runs (the first is checked)
    npu_utils::npu_runlist &many = npu.runlist("many_" + name);
    many.run_ms();
    poison(c);
    std::vector<double> us;
    for (int i = 0; i < runs; ++i) us.push_back(many.run_ms() * 1000 / many.size());
    std::vector<double> sorted = us;
    std::sort(sorted.begin(), sorted.end());
    check("timed", sorted[sorted.size() / 2]);
    std::printf("      (1 cold + %d %s) x %d runs: median %.1f, min %.1f, max %.1f us/call\n", calls,
                rerun ? "rerun" : "warm", runs, sorted[sorted.size() / 2], sorted.front(), sorted.back());
  }
  // The mixed runlist: every case after another as a rerun. The same bits as the timed run.
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  int mixed_bad = 0;
  for (Case &c : cases) {
    for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const bool bad = hash_of(c) != c.hash;
    if (bad) std::printf("mixed: %d@%d:%d%s differs from its timed run\n", c.L, c.pos, c.off, c.mrope ? "m" : "");
    mixed_bad += bad;
  }
  std::printf("mixed runlist (%zu calls, %s): %s\n", npu.runlist("mixed").size(), rerun ? "rerun" : "warm",
              mixed_bad ? "FAIL" : "PASS");
  return fails + mixed_bad ? 1 : 0;
}
