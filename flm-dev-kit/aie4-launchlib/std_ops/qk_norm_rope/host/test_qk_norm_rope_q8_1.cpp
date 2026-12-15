//===- test_qk_norm_rope_q8_1.cpp - qk_norm_rope_q8_1 against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "q8_1_ref.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qk_norm_rope_q8_1_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <tuple>

using cpux::from_bf16;
using q8_1_ref::to_bf16;

using qk_norm_rope_q8::HEAD_DIM, qk_norm_rope_q8::Q_HEADS, qk_norm_rope_q8::KV_HEADS, qk_norm_rope_q8::ROPE_DIM;
using qk_norm_rope_q8::ROPE_HALF, qk_norm_rope_q8::ROW, qk_norm_rope_q8::K_AT, qk_norm_rope_q8::V_AT;
using qk_norm_rope_q8::Q_LEN, qk_norm_rope_q8::Q8_ROW_BYTES, qk_norm_rope_q8::QQ8_ROW_BYTES;

constexpr float ROPE_THETA = 1e7f;
constexpr int KV_ROWS_PAD = 192;
constexpr size_t kv_at(int rows, int head, int row) { return ((size_t)head * rows + row) * Q8_ROW_BYTES; }
constexpr uint8_t sentinel(size_t i) { return (uint8_t)(0x40 + i % 61); }

static void model_head(const uint16_t *x, const uint16_t *w, const uint16_t *cs, uint16_t *o) {
  using q8_1_ref::f2u, q8_1_ref::u2f;
  float s[32], u[16];
  for (int j = 0; j < 32; ++j) s[j] = from_bf16(x[j]) * from_bf16(x[j]);
  for (int i = 1; i < HEAD_DIM / 32; ++i)
    for (int j = 0; j < 32; ++j) s[j] = s[j] + from_bf16(x[32 * i + j]) * from_bf16(x[32 * i + j]);
  for (int j = 0; j < 16; ++j) u[j] = s[j] + s[j + 16];
  for (int k = 8; k >= 1; k /= 2)
    for (int j = 0; j < k; ++j) u[j] = u[j] + u[j + k];
  volatile float m = u[0] * (1.0f / HEAD_DIM);
  m = m + (float)qk_norm_rope_q8::EPS;
  const float half = m * 0.5f;
  float y = u2f(0x5f3759df - (int32_t)(f2u(m) >> 1));
  for (int k = 0; k < 2; ++k) {
    volatile float a = y * y;
    volatile float b = half * a;
    volatile float c = 1.5f - b;
    y = y * c;
  }
  uint16_t n[HEAD_DIM];
  for (int i = 0; i < HEAD_DIM; ++i) {
    volatile float p = from_bf16(x[i]) * from_bf16(w[i]);
    n[i] = to_bf16(p * y);
  }
  for (int i = 0; i < ROPE_HALF; ++i) {
    const float a = from_bf16(n[i]), b = from_bf16(n[i + ROPE_HALF]);
    const float c = from_bf16(cs[i]), sn = from_bf16(cs[ROPE_HALF + i]);
    volatile float ac = a * c, bs = b * sn, bc = b * c, as = a * sn;
    o[i] = to_bf16(ac - bs);
    o[i + ROPE_HALF] = to_bf16(bc + as);
  }
  for (int i = ROPE_DIM; i < HEAD_DIM; ++i) o[i] = n[i];
}

static void q8_row(const uint16_t *x, uint8_t *out) {
  float f[HEAD_DIM];
  for (int i = 0; i < HEAD_DIM; ++i) f[i] = from_bf16(x[i]);
  q8_1_ref::round_q8_1(f, HEAD_DIM, out, nullptr);
}

int main(int argc, char **argv) {
  std::string package, cases_arg = "1@100,1@1000,2@7,4@0,37@5,64@0,256@300,1024@2000,2048@0,1@500:-300,1@100:400,"
                                   "64@300:-200,64@300m,37@5m,1@0,3@0,5@131000,4095@17,4096@0,4097@300,8192@17,12286@5";
  int calls = 100, runs = 5, rerun = 1, cols = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--cols") cols = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L, pos, off = 0;
    int kv_rows = 0;
    bool mrope = false;
    std::string key;
    uint64_t hash = 0;
    xrt::bo param, qkv, q, k, v, table;
    std::vector<uint16_t> qkv_bf;
    std::vector<int> t, h, w;
  };
  std::vector<Case> cases;
  std::stringstream ss(cases_arg);
  for (std::string s; std::getline(ss, s, ',');) {
    Case c{std::stoi(s.substr(0, s.find('@'))), std::stoi(s.substr(s.find('@') + 1))};
    if (s.find(':') != std::string::npos) c.off = std::stoi(s.substr(s.find(':') + 1));
    c.mrope = s.back() == 'm';
    cases.push_back(std::move(c));
  }
  auto rope_row = [](uint16_t *row, const int *p3) {
    for (int j = 0; j < ROPE_HALF; ++j) {
      const float inv_freq = 1.0f / std::pow(ROPE_THETA, (float)(2 * j) / (float)ROPE_DIM);
      const float angle = inv_freq * (float)p3[j % 3];
      row[j] = to_bf16((float)std::cos((double)angle));
      row[ROPE_HALF + j] = to_bf16((float)std::sin((double)angle));
    }
  };
  int rope_rows = 0;
  for (Case &c : cases) {
    c.kv_rows = c.pos + c.L + KV_ROWS_PAD;
    rope_rows = std::max(rope_rows, std::max(c.kv_rows, c.pos + c.off + c.L));
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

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
    const size_t cache_bytes = (size_t)KV_HEADS * c.kv_rows * Q8_ROW_BYTES;
    c.param = xrt::ext::bo{device, 4096};
    c.qkv = xrt::ext::bo{device, (size_t)c.L * qk_norm_rope_q8::QKV_ROW_WORDS * 4};
    c.q = xrt::ext::bo{device, (size_t)c.L * QQ8_ROW_BYTES};
    c.k = xrt::ext::bo{device, cache_bytes};
    c.v = xrt::ext::bo{device, cache_bytes};
    std::memset(c.param.map<char *>(), 0, 4096);
    c.param.map<int32_t *>()[0] = c.pos;
    c.param.map<int32_t *>()[1] = c.off;
    c.table = xrt::ext::bo{device, std::max<size_t>(4096, (size_t)c.L * ROPE_DIM * 2)};
    if (c.mrope) {
      for (int r = 0; r < c.L; ++r) {
        c.t.push_back(c.pos + 3), c.h.push_back(c.pos + 7 + r / 16), c.w.push_back(c.pos + 7 + r % 16);
        const int p3[3] = {c.t[r], c.h[r], c.w[r]};
        rope_row(c.table.map<uint16_t *>() + (size_t)r * ROPE_DIM, p3);
      }
      c.table.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    {
      std::vector<float> f((size_t)c.L * ROW), y(f.size());
      for (float &x : f) x = nd(gen);
      q8_1_ref::round_q8_1(f.data(), f.size(), c.qkv.map<uint8_t *>(), y.data());
      c.qkv_bf.resize(f.size());
      for (size_t i = 0; i < f.size(); ++i) c.qkv_bf[i] = to_bf16(y[i]);
    }
    std::memset(c.q.map<char *>(), 0xff, (size_t)c.L * QQ8_ROW_BYTES);
    for (size_t i = 0; i < cache_bytes; ++i) c.k.map<uint8_t *>()[i] = c.v.map<uint8_t *>()[i] = sentinel(i);
    for (xrt::bo *b : {&c.param, &c.qkv, &c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = c.key = std::format("qkrq8_L{}_kv{}{}", c.L, c.kv_rows, c.mrope ? "m" : "");
    if (Ls.insert({c.L, c.kv_rows, c.mrope}).second) {
      auto meta = std::make_unique<qk_norm_rope_q8::metadata>(c.L, c.kv_rows, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{3, 0},
                                                              Bind{4, 0}, Bind{5, 0}, Bind{6, 0}, c.mrope, cols);
      meta->rerun = rerun != 0;
      apps[key] = npu.create_app(std::move(meta));
    }
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    xrt::bo &rope_bo = c.mrope ? c.table : rope;
    npu.runlist("one_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
    const int ncalls = c.L > 2048 ? std::min(calls, 10) : calls;
    for (int i = 0; i <= ncalls; ++i) npu.runlist("many_" + name).add(apps.at(key), {c.param, c.qkv, norm, rope_bo, c.q, c.k, c.v});
  }
  for (int i = 0; i < 2; ++i)
    for (Case &c : cases)
      npu.runlist("mixed").add(apps.at(c.key), {c.param, c.qkv, norm, c.mrope ? c.table : rope, c.q, c.k, c.v});

  auto hash_of = [](Case &c) {
    const uint8_t *q = c.q.map<uint8_t *>();
    const uint8_t *k = c.k.map<uint8_t *>(), *v = c.v.map<uint8_t *>();
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&](uint16_t x) { hash = (hash ^ x) * 1099511628211ull; };
    for (size_t i = 0; i < (size_t)c.L * QQ8_ROW_BYTES; ++i) mix(q[i]);
    for (int t = 0; t < c.L; ++t)
      for (int h = 0; h < KV_HEADS; ++h)
        for (int d = 0; d < Q8_ROW_BYTES; ++d) mix(k[kv_at(c.kv_rows, h, c.pos + t) + d]), mix(v[kv_at(c.kv_rows, h, c.pos + t) + d]);
    return hash;
  };
  auto poison = [](Case &c) {
    const size_t cache_bytes = (size_t)KV_HEADS * c.kv_rows * Q8_ROW_BYTES;
    std::memset(c.q.map<char *>(), 0xff, (size_t)c.L * QQ8_ROW_BYTES);
    for (size_t i = 0; i < cache_bytes; ++i) c.k.map<uint8_t *>()[i] = c.v.map<uint8_t *>()[i] = sentinel(i);
    for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const int kv_rows = c.kv_rows;
    const std::string name = std::format("{}@{}:{}{}", c.L, c.pos, c.off, c.mrope ? "m" : "");
    npu.runlist("one_" + name).run_ms();
    const size_t kv_len = (size_t)c.L * KV_HEADS * HEAD_DIM;
    std::vector<uint16_t> q_exp((size_t)c.L * Q_LEN), k_bf(kv_len);
    std::vector<uint8_t> k_exp((size_t)c.L * KV_HEADS * Q8_ROW_BYTES), v_exp(k_exp.size());
    std::vector<double> q64(q_exp.size()), k64(kv_len);
    const uint16_t *qkv = c.qkv_bf.data();
    const uint8_t *qkv_raw = c.qkv.map<uint8_t *>();
    for (int t = 0; t < c.L; ++t) {
      const uint16_t *cs = c.mrope ? c.table.map<uint16_t *>() + (size_t)t * ROPE_DIM
                                   : rope.map<uint16_t *>() + (size_t)(c.pos + c.off + t) * ROPE_DIM;
      for (int is_k = 0; is_k < 2; ++is_k) {
        const int heads = is_k ? KV_HEADS : Q_HEADS;
        const uint16_t *src = qkv + (size_t)t * ROW + (is_k ? K_AT : 0);
        const uint16_t *wn = is_k ? k_norm.data() : q_norm.data();
        for (int h = 0; h < heads; ++h) {
          const size_t at = ((size_t)t * heads + h) * HEAD_DIM;
          const uint16_t *x = src + h * HEAD_DIM;
          model_head(x, wn, cs, (is_k ? k_bf.data() : q_exp.data()) + at);
          double ssq = 0;
          for (int i = 0; i < HEAD_DIM; ++i) ssq += (double)from_bf16(x[i]) * from_bf16(x[i]);
          const double inv = 1.0 / std::sqrt(ssq / HEAD_DIM + qk_norm_rope_q8::EPS);
          double *o = (is_k ? k64.data() : q64.data()) + at;
          for (int i = 0; i < HEAD_DIM; ++i) o[i] = (double)from_bf16(x[i]) * from_bf16(wn[i]) * inv;
          for (int i = 0; i < ROPE_HALF; ++i) {
            const double co = from_bf16(cs[i]), si = from_bf16(cs[ROPE_HALF + i]), a = o[i], b = o[i + ROPE_HALF];
            o[i] = a * co - b * si;
            o[i + ROPE_HALF] = b * co + a * si;
          }
          if (is_k) {
            q8_row(k_bf.data() + at, k_exp.data() + ((size_t)t * KV_HEADS + h) * Q8_ROW_BYTES);
            // V passes through bit-exact from qkv input
            std::memcpy(v_exp.data() + ((size_t)t * KV_HEADS + h) * Q8_ROW_BYTES,
                        qkv_raw + (size_t)t * qk_norm_rope_q8::QKV_ROW_WORDS * 4 + (size_t)(qk_norm_rope_q8::K_AT_WORDS + (KV_HEADS + h) * qk_norm_rope_q8::HEAD_Q8_WORDS) * 4,
                        Q8_ROW_BYTES);
          }
        }
      }
    }
    std::vector<uint8_t> qq8_exp((size_t)c.L * QQ8_ROW_BYTES);
    std::vector<float> q_ref(q64.begin(), q64.end()), q_got(q64.size());
    {
      std::vector<float> f(Q_LEN);
      for (int t = 0; t < c.L; ++t) {
        for (int i = 0; i < Q_LEN; ++i) f[i] = from_bf16(q_exp[(size_t)t * Q_LEN + i]);
        q8_1_ref::round_q8_1(f.data(), Q_LEN, qq8_exp.data() + (size_t)t * QQ8_ROW_BYTES, nullptr);
      }
    }
    auto check = [&](const char *when, double us) {
      for (xrt::bo *b : {&c.q, &c.k, &c.v}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint8_t *q = c.q.map<uint8_t *>();
      const uint8_t *k = c.k.map<uint8_t *>(), *v = c.v.map<uint8_t *>();
      long q_bad = 0, k_bad = 0, v_bad = 0, outside = 0;
      double kn = 0, kd = 0, vn = 0, vd = 0, bn = 0, dot = 0, aa = 0, bb = 0;
      uint64_t hash = 1469598103934665603ull;
      auto mix = [&](uint16_t x) { hash = (hash ^ x) * 1099511628211ull; };
      for (size_t i = 0; i < qq8_exp.size(); ++i) q_bad += q[i] != qq8_exp[i], mix(q[i]);
      for (int t = 0; t < c.L; ++t)
        q8_1_ref::unpack_to_fp32(q + (size_t)t * QQ8_ROW_BYTES, Q_LEN, q_got.data() + (size_t)t * Q_LEN);
      const q8_1_ref::Score qs = q8_1_ref::score(q_ref.data(), q_got.data(), q_got.size());
      const bool q_ok = qs.nonfinite == 0 && qs.cos >= q8_1_ref::COS_Q8 && qs.rel_l2 <= q8_1_ref::L2_Q8;
      float kf[HEAD_DIM], vf[HEAD_DIM];
      for (int t = 0; t < c.L; ++t)
        for (int h = 0; h < KV_HEADS; ++h) {
          const size_t at = kv_at(kv_rows, h, c.pos + t), ex = ((size_t)t * KV_HEADS + h) * Q8_ROW_BYTES;
          for (int d = 0; d < Q8_ROW_BYTES; ++d) {
            k_bad += k[at + d] != k_exp[ex + d];
            v_bad += v[at + d] != v_exp[ex + d];
            mix(k[at + d]), mix(v[at + d]);
          }
          q8_1_ref::unpack_to_fp32(k + at, HEAD_DIM, kf);
          q8_1_ref::unpack_to_fp32(v + at, HEAD_DIM, vf);
          const size_t e = ((size_t)t * KV_HEADS + h) * HEAD_DIM;
          for (int d = 0; d < HEAD_DIM; ++d) {
            const double a = kf[d], b = k64[e + d], vr = from_bf16(qkv[(size_t)t * ROW + V_AT + h * HEAD_DIM + d]);
            kn += (a - b) * (a - b), kd += b * b, dot += a * b, aa += a * a, bb += b * b;
            bn += (from_bf16(k_bf[e + d]) - b) * (from_bf16(k_bf[e + d]) - b);
            vn += (vf[d] - vr) * (vf[d] - vr), vd += vr * vr;
          }
        }
      for (int h = 0; h < KV_HEADS; ++h)
        for (int row : {c.pos - 1, c.pos + c.L})
          if (row >= 0 && row < kv_rows)
            for (int d = 0; d < Q8_ROW_BYTES; ++d) {
              const size_t at = kv_at(kv_rows, h, row) + d;
              outside += k[at] != sentinel(at) || v[at] != sentinel(at);
            }
      const double qrel = qs.rel_l2, krel = std::sqrt(kn / kd), vrel = std::sqrt(vn / vd);
      const double kbf = std::sqrt(bn / kd), kcos = dot / std::sqrt(aa * bb);
      const bool ok = !v_bad && !outside && q_ok && krel < 2.5e-2 && kcos >= 0.999 && vrel < 1e-2;
      fails += !ok;
      c.hash = hash;
      std::printf("L %5d pos %6d rope %-7s %-5s diffB q %ld k %ld v %ld out %ld | rel q %.2e k %.2e (bf16 %.2e) v %.2e "
                  "k cos %.6f %s %016llx",
                  c.L, c.pos, c.mrope ? "m-rope" : std::format("{:+d}", c.off).c_str(), when, q_bad, k_bad, v_bad,
                  outside, qrel, krel, kbf, vrel, kcos, ok ? "PASS" : "FAIL", (unsigned long long)hash);
      if (us > 0) std::printf("  %8.1f us/call", us);
      std::printf("\n");
    };

    npu_utils::npu_runlist &many = npu.runlist("many_" + name);
    many.run_ms();
    poison(c);
    std::vector<double> us;
    for (int i = 0; i < runs; ++i) us.push_back(many.run_ms() * 1000 / many.size());
    std::vector<double> sorted = us;
    std::sort(sorted.begin(), sorted.end());
    check("timed", sorted[sorted.size() / 2]);
  }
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
