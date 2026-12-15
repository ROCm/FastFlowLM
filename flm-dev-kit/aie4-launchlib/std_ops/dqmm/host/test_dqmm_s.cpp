//===- test_dqmm_s.cpp - the stream image dqmm_s against the CPU and against the six old static programs -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per shape (K, N, GLU) and L: random Q4_K chunks and x; y = x W^T on the NPU (dqmm::stream_metadata, the ONE image dqmm_s) against
// cpux::q4_matmul. Each case is one runlist of 1 cold call and --calls reruns (only the runtime sequence). It runs once untimed, then y is
// poisoned (0xff: NaN) and it runs once timed (us per call). The timed y is checked: every element of the rows < L is finite (all of y was
// written); on the sampled rows (the first 24, the last 8, every 61st: all N columns) cosine >= 0.9999985 and relative L2 <= 1e-3 against the
// CPU. The old static program of the same K (dqmm_old.hpp: dqmm_o* in the package, if it is there) runs on the same x and w, in turn with the
// new image: y must be bit-identical on the rows < L ("same bits" or the count of values that differ), and the times are printed (new / old).
// --first 1: only the cold call of each case, checked.
//
//   test_dqmm_s.exe --package DIR [--shapes qkv,z,...] [--K 512,2048 --N 1024,2048 [--glu 0|1|2]] [--L 1,64,...] [--calls 100] [--old 1]
//                   [--first 0] [--repeat 1] [--suite weird] [--mixed 12]
//
// --mixed M: after the single runs, ONE runlist of M cases spread over the case list (at most 16 apps: a runlist of 18 or more different apps can hang),
// 3 rounds: K, the group, GLU, L and N change at each call; the y of each case must equal its y of the single run (the hash of the rows < L).
//
// --shapes: named shapes of the engine and a few more; --K / --N / --glu: the cross product of the lists (glu 2: both). --suite weird: the
// L list of odd and edge values. A case whose K is not in the old programs, or an old program that is not in the package, has no A/B.
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
// The old static stream programs (the A/B and bit-equality references of stage D) are in deprecated/dqmm/stage_d_ab/ (removed in 01b1d046a, git history) (README there). Without them
// in host/ the test checks against the CPU only.
#if __has_include("dqmm_old.hpp")
#include "dqmm_old.hpp"
#else
namespace dqmm_old {
struct StreamProgram {
  const char *name;
};
inline const StreamProgram *find_program(int, int, bool = false) { return nullptr; }
inline int stream_padded_rows(int, int, bool = false) { return 0; }
struct stream_metadata : npu_utils::npu_metadata {
  stream_metadata(int, int, int, Bind, Bind, Bind, bool = false) : npu_metadata("", nullptr) {}
};
} // namespace dqmm_old
#endif
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <tuple>

namespace {

struct Proj {
  const char *name;
  int K, N;
  bool glu = false;
};
// The shapes of the Qwen3.6 model and a few more (K 1024, 1536, 3072: other K that the image takes)
constexpr Proj kProjs[] = {
    {"qkv", 2048, 8192}, {"qkv_attn", 2048, 9216}, {"z", 2048, 4096}, {"router", 2048, 512},
    {"gu", 2048, 1024},  {"n64", 2048, 64},        {"n1088", 2048, 1088},
    {"out", 4096, 2048}, {"down", 512, 2048},      {"down8192", 512, 8192},
    {"k1024", 1024, 2048}, {"k1536", 1536, 2048},  {"k3072", 3072, 2048},
    {"gu_glu", 2048, 1024, true}, {"glu64", 2048, 64, true}, {"glu1088", 2048, 1088, true},
    {"glu_k512", 512, 1024, true}, {"glu_k1536", 1536, 1024, true}, {"glu_k4096", 4096, 1024, true},
};

float silu(float g) { return g / (1.0f + std::exp(-g)); }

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

// The tolerance against the CPU reference
constexpr double kMaxRel = 1e-3, kMinCos = 0.9999985;

std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) v.push_back(t);
  return v;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, shapes, lens = "1,64,100,256,512,513,1024,3000", glu_lens = "1,33,64,100,256,512,513,1024,2048,3000", ks, ns, suite;
  std::string default_shapes = "qkv,qkv_attn,z,router,gu,n64,n1088,out,down,k1024,k1536,gu_glu,glu64,glu1088,glu_k512,glu_k4096";
  int calls = 100, repeat = 1, glu_mode = 2, mixed_n = 12;
  bool with_old = true, first_only = false, lens_given = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--K") ks = argv[i + 1];
    else if (o == "--N") ns = argv[i + 1];
    else if (o == "--glu") glu_mode = std::atoi(argv[i + 1]);
    else if (o == "--L") lens = glu_lens = argv[i + 1], lens_given = true;
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--repeat") repeat = std::atoi(argv[i + 1]);
    else if (o == "--old") with_old = std::atoi(argv[i + 1]);
    else if (o == "--first") first_only = std::atoi(argv[i + 1]);
    else if (o == "--suite") suite = argv[i + 1];
    else if (o == "--mixed") mixed_n = std::atoi(argv[i + 1]);
  }
  if (suite == "weird" && !lens_given)
    lens = glu_lens = "1,2,7,8,33,63,64,65,100,127,128,129,255,256,257,300,511,512,513,1000,1023,1024,2048,3000,4095";
  if (first_only) calls = 0;

  // the cases: the named shapes, or the cross product of --K and --N
  std::vector<Proj> projs;
  static std::vector<std::string> names; // the names of the generated shapes (Proj keeps a pointer)
  names.reserve(512);
  if (!ks.empty() || !ns.empty()) {
    for (const std::string &k : split(ks.empty() ? "2048" : ks))
      for (const std::string &n : split(ns.empty() ? "1024" : ns))
        for (int g = 0; g < 2; ++g) {
          if (glu_mode != 2 && glu_mode != g) continue;
          names.push_back(std::format("{}k{}n{}", g ? "glu_" : "", k, n));
          projs.push_back({names.back().c_str(), std::stoi(k), std::stoi(n), g != 0});
        }
  } else {
    for (const std::string &name : split(shapes.empty() ? default_shapes : shapes)) {
      const Proj *p = std::find_if(std::begin(kProjs), std::end(kProjs), [&](const Proj &q) { return name == q.name; });
      if (p == std::end(kProjs)) throw std::invalid_argument("no shape " + name);
      projs.push_back(*p);
    }
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  struct Case {
    const Proj *p;
    int L;
    xrt::bo w, x, y;
    std::string key;
    xrt::bo y_old; // the old static program on the same x and w, if it is in the package
    const dqmm_old::StreamProgram *old = nullptr;
    uint64_t h = 0; // the hash of the y rows < L of the timed single run
  };
  std::vector<Case> cases;
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  for (const Proj &pr : projs) {
    const Proj *p = &pr;
    const int K = p->K, N = p->N;
    const size_t wb = q4kc::chunk_bytes(N, K);
    xrt::bo w = xrt::ext::bo{device, wb};
    random_chunks(w.map<uint8_t *>(), wb, 17 + N + K, 0.25f);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const int y_cols = p->glu ? N / 2 : N;
    for (const std::string &ls : split(p->glu ? glu_lens : lens)) {
      const int L = std::stoi(ls);
      const dqmm_old::StreamProgram *old = with_old && !first_only ? dqmm_old::find_program(K, L, p->glu) : nullptr;
      if (old && !std::filesystem::exists(package + "/dqmm/" + old->name)) old = nullptr;
      const int Lp = dqmm::stream_padded_rows(K, L, N, p->glu), Lo = old ? dqmm_old::stream_padded_rows(K, L, p->glu) : 0;
      Case c{p, L, w, xrt::ext::bo{device, (size_t)std::max(Lp, Lo) * K * 2}, xrt::ext::bo{device, (size_t)Lp * y_cols * 2},
             std::format("{}_{}", p->name, L)};
      uint16_t *x = c.x.map<uint16_t *>();
      cpux::normal_fill((size_t)std::max(Lp, Lo) * K, L + K, [x](size_t i, float v) { x[i] = cpux::to_bf16(v); });
      std::memset(c.y.map<char *>(), 0xff, c.y.size());
      for (xrt::bo *b : {&c.x, &c.y}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      std::unique_ptr<npu_utils::npu_metadata> meta = std::make_unique<dqmm::stream_metadata>(K, L, N, bx, bw, by, p->glu);
      const npu_utils::npu_app a = npu.create_app(std::move(meta));
      npu_utils::npu_runlist &rl = npu.runlist("many_" + c.key);
      for (int i = 0; i <= calls; ++i) rl.add(a, {c.x, c.w, c.y});
      if (old) {
        c.old = old;
        c.y_old = xrt::ext::bo{device, (size_t)Lo * y_cols * 2};
        std::unique_ptr<npu_utils::npu_metadata> om = std::make_unique<dqmm_old::stream_metadata>(K, L, N, bx, bw, by, p->glu);
        const npu_utils::npu_app b = npu.create_app(std::move(om));
        npu_utils::npu_runlist &ro = npu.runlist("old_" + c.key);
        for (int i = 0; i <= calls; ++i) ro.add(b, {c.x, c.w, c.y_old});
      }
      cases.push_back(std::move(c));
    }
  }
  if (cases.empty()) return 0;
  // the mixed runlist: M cases spread over the list, each with an app of its own
  std::vector<size_t> mixed_idx;
  std::vector<npu_utils::npu_app> mixed_apps;
  if (mixed_n > 1 && !first_only) {
    mixed_n = std::min<int>({mixed_n, 16, (int)cases.size()});
    for (int i = 0; i < mixed_n; ++i) mixed_idx.push_back((size_t)i * cases.size() / (size_t)mixed_n);
    for (size_t i : mixed_idx) {
      Case &c = cases[i];
      mixed_apps.push_back(npu.create_app(std::make_unique<dqmm::stream_metadata>(c.p->K, c.L, c.p->N, bx, bw, by, c.p->glu)));
    }
    for (int round = 0; round < 3; ++round)
      for (size_t j = 0; j < mixed_idx.size(); ++j) {
        Case &c = cases[mixed_idx[j]];
        npu.runlist("mixed").add(mixed_apps[j], {c.x, c.w, c.y});
      }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0, passes = 0;
  for (Case &c : cases) {
    const int K = c.p->K, NW = c.p->N, N = c.p->glu ? NW / 2 : NW; // NW: rows of W; N: columns of y
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    // the CPU reference on the sampled rows
    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 24 || t >= c.L - 8 || t % 61 == 0) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * NW);
    for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], c.x.map<uint16_t *>() + (size_t)rows[i] * K, K * 2);
    cpux::q4_matmul(c.w.map<uint8_t *>(), NW, K, xs.data(), R, ref.data());
    std::vector<float> want((size_t)R * N);
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < N; ++n) {
        if (c.p->glu) { // panel p: gate rows 64 p .. 64 p + 31, up rows 64 p + 32 ..
          const float g = cpux::from_bf16(ref[(size_t)i * NW + 64 * (n / 32) + n % 32]);
          const float u = cpux::from_bf16(ref[(size_t)i * NW + 64 * (n / 32) + 32 + n % 32]);
          want[(size_t)i * N + n] = cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * u);
        } else {
          want[(size_t)i * N + n] = cpux::from_bf16(ref[(size_t)i * N + n]);
        }
      }
    // y (after a sync from the device) against the CPU: (rel L2, cosine, values of the rows < L that are not finite)
    auto check = [&](xrt::bo &bo) {
      const uint16_t *y = bo.map<uint16_t *>();
      size_t bad = 0;
      for (int row = 0; row < c.L; ++row)
        for (int n = 0; n < N; ++n) bad += !std::isfinite(cpux::from_bf16(y[(size_t)row * N + n]));
      double num = 0, den = 0, dot = 0, nn = 0;
      for (int i = 0; i < R; ++i)
        for (int n = 0; n < N; ++n) {
          const double got = cpux::from_bf16(y[(size_t)rows[i] * N + n]), w = want[(size_t)i * N + n];
          num += (got - w) * (got - w);
          den += w * w;
          dot += got * w;
          nn += got * got;
        }
      return std::tuple{std::sqrt(num / den), dot / std::sqrt(nn * den), bad};
    };
    const int Lp = dqmm::stream_padded_rows(K, c.L, NW, c.p->glu);

    many.run_ms(); // cold, untimed
    if (first_only) {
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const auto [rel, cosine, bad] = check(c.y);
      const bool ok = !bad && rel <= kMaxRel && cosine >= kMinCos;
      fails += !ok, passes += ok;
      std::printf("%-9s N %5d K %4d L %5d (rows %5d)  rel L2 %.2e cos %.7f nonfinite %zu  %s  (cold call only)\n", c.p->name, NW, K, c.L, Lp, rel,
                  cosine, bad, ok ? "PASS" : "FAIL");
      if (!ok) { // where is y wrong: the panels (columns of 64, GLU 32) and the sampled rows with an error above 1e-2
        const uint16_t *y = c.y.map<uint16_t *>();
        const int pw = c.p->glu ? 32 : 64;
        std::vector<int> bad_panels, bad_rows;
        for (int p = 0; p < N / pw; ++p) {
          double num = 0, den = 0;
          for (int i = 0; i < R; ++i)
            for (int n = p * pw; n < (p + 1) * pw; ++n) {
              const double got = cpux::from_bf16(y[(size_t)rows[i] * N + n]), w = want[(size_t)i * N + n];
              num += (got - w) * (got - w), den += w * w;
            }
          if (std::sqrt(num / std::max(den, 1e-30)) > 1e-2) bad_panels.push_back(p);
        }
        for (int i = 0; i < R; ++i) {
          double num = 0, den = 0;
          for (int n = 0; n < N; ++n) {
            const double got = cpux::from_bf16(y[(size_t)rows[i] * N + n]), w = want[(size_t)i * N + n];
            num += (got - w) * (got - w), den += w * w;
          }
          if (std::sqrt(num / std::max(den, 1e-30)) > 1e-2) bad_rows.push_back(rows[i]);
        }
        std::printf("   wrong panels (%zu of %d):", bad_panels.size(), N / pw);
        for (size_t i = 0; i < bad_panels.size() && i < 40; ++i) std::printf(" %d", bad_panels[i]);
        std::printf("\n   wrong sampled rows (%zu of %d):", bad_rows.size(), R);
        for (size_t i = 0; i < bad_rows.size() && i < 40; ++i) std::printf(" %d", bad_rows[i]);
        std::printf("\n");
        if (!bad_rows.empty()) { // the first wrong row: the error of each panel
          const int row = bad_rows[0];
          int ri = 0;
          while (rows[ri] != row) ++ri;
          std::printf("   row %d, error of each panel (x = ok, E = wrong):", row);
          for (int p = 0; p < N / pw; ++p) {
            double num = 0, den = 0;
            for (int n = p * pw; n < (p + 1) * pw; ++n) {
              const double got = cpux::from_bf16(y[(size_t)row * N + n]), w = want[(size_t)ri * N + n];
              num += (got - w) * (got - w), den += w * w;
            }
            std::printf("%c", std::sqrt(num / std::max(den, 1e-30)) > 1e-2 ? 'E' : 'x');
          }
          std::printf("\n");
        }
        // the y of a wrong row against the CPU result of the x of the group before (row - group rows): is the x store stale?
        const int g_rows = dqmm::stream_group_rows(K, c.L, NW, c.p->glu);
        for (size_t i = 0; i < bad_rows.size() && i < 6; ++i) {
          const int row = bad_rows[i];
          if (row < g_rows) continue;
          std::vector<uint16_t> xr(K), rr(NW);
          std::memcpy(xr.data(), c.x.map<uint16_t *>() + (size_t)(row - g_rows) * K, K * 2);
          cpux::q4_matmul(c.w.map<uint8_t *>(), NW, K, xr.data(), 1, rr.data());
          double num = 0, den = 0;
          for (int n = 0; n < N; ++n) {
            const double got = cpux::from_bf16(y[(size_t)row * N + n]), w = cpux::from_bf16(rr[n]);
            num += (got - w) * (got - w), den += w * w;
          }
          std::printf("   row %d against the x of row %d (the group before): rel L2 %.2e\n", row, row - g_rows, std::sqrt(num / den));
        }
      }
      std::fflush(stdout);
      continue;
    }
    const bool old = c.old != nullptr;
    if (old) npu.runlist("old_" + c.key).run_ms(); // cold, untimed
    std::vector<double> times, old_times;
    bool ok = true;
    double rel = 0, cosine = 1, old_rel = 0, old_cos = 1;
    size_t bad = 0, old_bad = 0, differ = 0;
    for (int rep = 0; rep < repeat; ++rep) {
      std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      times.push_back(many.run_ms() * 1000 / many.size());
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::tie(rel, cosine, bad) = check(c.y);
      ok = ok && !bad && rel <= kMaxRel && cosine >= kMinCos;
      if (!old) continue;
      npu_utils::npu_runlist &ro = npu.runlist("old_" + c.key);
      std::memset(c.y_old.map<char *>(), 0xff, c.y_old.size());
      c.y_old.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      old_times.push_back(ro.run_ms() * 1000 / ro.size());
      c.y_old.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::tie(old_rel, old_cos, old_bad) = check(c.y_old);
      const uint16_t *y = c.y.map<uint16_t *>(), *yo = c.y_old.map<uint16_t *>();
      differ = 0;
      for (size_t i = 0; i < (size_t)c.L * N; ++i) differ += y[i] != yo[i];
      ok = ok && !differ; // the same bits as the old static program
    }
    fails += !ok, passes += ok;
    {
      uint64_t h = 1469598103934665603ull;
      const uint16_t *yy = c.y.map<uint16_t *>();
      for (size_t i = 0; i < (size_t)c.L * N; ++i) h = (h ^ yy[i]) * 1099511628211ull;
      c.h = h;
    }
    std::sort(times.begin(), times.end());
    const double us = times[times.size() / 2];
    std::printf("%-9s dqmm_s N %5d K %4d L %5d (rows %5d)  rel L2 %.2e cos %.7f nonfinite %zu  %s  %8.1f us/call (min %.1f)  %5.1f TFLOP/s\n",
                c.p->name, NW, K, c.L, Lp, rel, cosine, bad, ok ? "PASS" : "FAIL", us, times.front(), 2.0 * c.L * NW * K / us / 1e6);
    if (old) {
      std::sort(old_times.begin(), old_times.end());
      const double old_us = old_times[old_times.size() / 2];
      const std::string same = differ ? std::format("{} values differ", differ) : "same bits";
      std::printf("%-9s %-9s old: rel L2 %.2e cos %.7f nonfinite %zu  %8.1f us/call (min %.1f)  new / old %.3f  %s\n", c.p->name, c.old->name, old_rel,
                  old_cos, old_bad, old_us, old_times.front(), us / old_us, same.c_str());
    }
    std::fflush(stdout);
  }
  if (!mixed_idx.empty()) {
    npu_utils::npu_runlist &mixed = npu.runlist("mixed");
    for (size_t i : mixed_idx) {
      std::memset(cases[i].y.map<char *>(), 0xff, cases[i].y.size());
      cases[i].y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const double us_mixed = mixed.run_ms() * 1000 / mixed.size();
    int mixed_bad = 0;
    for (size_t i : mixed_idx) {
      Case &c = cases[i];
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const int N = c.p->glu ? c.p->N / 2 : c.p->N;
      uint64_t h = 1469598103934665603ull;
      const uint16_t *yy = c.y.map<uint16_t *>();
      for (size_t k = 0; k < (size_t)c.L * N; ++k) h = (h ^ yy[k]) * 1099511628211ull;
      if (h != c.h) {
        ++mixed_bad;
        std::printf("mixed %s: y DIFFERENT from the single run\n", c.key.c_str());
      }
    }
    fails += mixed_bad;
    passes += mixed_bad == 0;
    std::printf("mixed runlist (%zu calls of %zu cases: K, group, GLU, L and N change at each call): %.1f us/call, %d of %zu y differ  %s\n", mixed.size(),
                mixed_idx.size(), us_mixed, mixed_bad, mixed_idx.size(), mixed_bad ? "FAIL" : "PASS");
  }
  std::printf("dqmm_s: %d PASS, %d FAIL\n", passes, fails);
  return fails ? 1 : 0;
}
