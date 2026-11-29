//===- test_dqmm_mxint8.cpp - dqmm_mxint8 on the NPU against the CPU MXINT8 reference -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per case (K, L, N, GLU): 1 cold call + --calls reruns (y poisoned before the timed runs), warm median of 3 runlist runs.
// x and y are MX36 (36 B per 32 values). Tolerance check (user, 2026-11-25: mx ops need not be bit-exact):
// mxint8_ref::check(mx_out) of y against the fp32 reference. The reference converts each Q4_K chunk as the core does
// (a = bf16(S s), c = bf16(M m), w = fp32((128 + q) a + fp32(c - 128 a)), HW quantize per 32 k), then
// mxint8_ref::mx_matmul over the whole K (fp32); GLU: h = silu(g) u in fp32. "units" = the share of the 36 B units equal
// to round_mx36 of the core path (fp32 sum; GLU in bf16) (a diagnostic). Quality: y against the bf16 op's reference (bf16 x, Q4_K -> bf16 W).
// Then one mixed runlist of all cases: its y must equal the single runs. All references are made before any NPU run.
// A bf16-y case (key "ybf_", y_bf16 of linear_metadata): MX36 x, y L x N bf16. Checked against the same fp32
// reference with the bf16 bar (check(mx_out = false)) and the mx bar; "units" = the share of y equal to bf16 RNE of
// the reference. The set mx has some bf16-y cases; --set ybf: the attention / router shapes at L 1 .. 4097.
// --ybf 1: the cases of --cases and --shapes have a bf16 y.
//
//   test_dqmm_mxint8.exe --package DIR [--calls 20] [--set mx|img|k|ybf] [--cases K:L:N:glu,...] [--ybf 0|1] [--prog auto|mx|mxs|k|mxk] [--rerun meta|0|1]
//   --prog auto (default): the program of dqmm_mxint8::plan(). --prog k: program dqmm_mx with x in K parts (the streamed-K path; a K above X_K always takes it).
//   --prog mxk: dqmm_mx, K parts in every 2nd case (both paths in one runlist). --rerun meta (default): the rerun of the metadata; 0 / 1: forced (a rerun proof).
//   --shapes qkv,z,... --L 64,1024: the model projections (qwen_model.hpp) at each L (in place of --set). --set none: no linear case.
//
// --moe L,...: one batched-MoE round of L tokens as the engine runs it (dqmm/host/test_dqmm.cpp --moe): random router logits pick
// each token's top 8 experts; the (token, slot) pairs by expert make 64-row jobs (what is left: a 32-row job); the MX36 x rows go
// to a pool; gate|up (GLU, h MX36) then down (y MX36) as calls of up to --jobs jobs (dqmm_mxint8::jobs_metadata), each job's W a
// buffer of its expert. Every 37th pool row is checked: h and y against the fp32 reference of the MX path (h = silu(g) u in fp32,
// quantized to MX for down), and y against cpux::expert_ffn (the bf16 op). Time: 1 cold run, then best and median of --iters runs;
// the y of every timed run must equal the first. --dyn 1: npu_dynamic_list (each call a cold kernel, the engine's way); 0: a runlist.
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_mxint8_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <chrono>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

namespace {

void random_chunks(uint8_t *w, size_t bytes, uint64_t seed, float scale) {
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

/// The core's convert of all chunks: W [N][K] -> Bm [N][K], Be [N][K / 32].
void convert_w(const uint8_t *w, int N, int K, std::vector<int8_t> &Bm, std::vector<uint8_t> &Be) {
  const int kcs = K / q4kc::kK;
  Bm.assign((size_t)N * K, 0), Be.assign((size_t)N * K / 32, 0);
#pragma omp parallel for
  for (int p = 0; p < N / 64; ++p)
    for (int kc = 0; kc < kcs; ++kc) {
      const uint8_t *ch = w + ((size_t)p * kcs + kc) * q4kc::kChunkBytes;
      const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
      for (int n = 0; n < 64; ++n)
        for (int j = 0; j < q4kc::kGroups; ++j) {
          const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, j)]);
          const float c = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + j)]);
          const float c2 = (float)((double)c - 128.0 * (double)a);
          float v[32];
          for (int i = 0; i < 32; ++i) {
            int sh;
            const int q = (ch[q4kc::q_at(n, 32 * j + i, &sh)] >> sh) & 15;
            v[i] = (float)((double)(128 + q) * (double)a + (double)c2);
          }
          const size_t row = (size_t)p * 64 + n, k0 = (size_t)kc * 256 + 32 * j;
          mxint8_ref::quantize(v, 32, &Bm[row * K + k0], &Be[row * (K / 32) + k0 / 32]);
        }
    }
}

float silu(float g) { return g / (1.0f + std::exp(-g)); }

int bf16_ulp(uint16_t a, uint16_t b) {
  auto ord = [](uint16_t u) -> int { return (u & 0x8000u) ? -(int)(u & 0x7fffu) : (int)u; };
  return std::abs(ord(a) - ord(b));
}

struct Case {
  int K, L, N;
  bool glu, k_parts = false, ybf = false, ab = false, abn = false;
  int rows;
  size_t y_off = 0, y_bytes = 0;
  std::string key;
  xrt::bo w, nw, x, y;
  std::vector<int> check;     // the rows that are checked
  std::vector<float> ref;      // MX reference fp32 [check][N] (the sums of g and u for GLU)
  std::vector<uint16_t> bref;
  std::array<std::vector<uint16_t>, 5> bref_env;  // +-2 fp32 invsqrt ULP bracket
  uint64_t h = 0;
};

uint64_t hash_bytes_ptr(const uint8_t *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

uint64_t hash_bytes(xrt::bo &bo, size_t n) { return hash_bytes_ptr(bo.map<uint8_t *>(), n); }

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20;
  std::string set = "mx";
  std::string cases_arg; // --cases K:L:N:glu,... (overrides --set)
  std::string prog = "auto"; // --prog auto | mx | mxs | k | mxk: plan(), or the program dqmm_mx, dqmm_mxs, dqmm_mx in K parts, both dqmm_mx paths
  std::string rerun = "meta";
  std::string shapes, lens = "64,1024", moe;
  int jobs_per_call = 32, iters = 5;
  bool dyn = false, ybf_arg = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--set") set = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--prog") prog = argv[i + 1];
    else if (o == "--rerun") rerun = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--moe") moe = argv[i + 1];
    else if (o == "--jobs") jobs_per_call = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--dyn") dyn = std::atoi(argv[i + 1]);
    else if (o == "--ybf") ybf_arg = std::atoi(argv[i + 1]);
  }
  auto split = [](const std::string &str) {
    std::vector<std::string> v;
    std::stringstream ss(str);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) v.push_back(t);
    return v;
  };
  if (!std::filesystem::exists(package + "/dqmm_mxint8/dqmm_mx")) {
    std::printf("skipped: no program dqmm_mx in the package\n");
    return 0;
  }
  struct Spec {
    int K, L, N;
    bool glu, ybf = false, ab = false, abn = false;
  };
  // --set img: the cases of dqmm/host/test_dqmm_img.cpp, for a like-for-like mixed runlist against bf16 dqmm.
  const std::vector<Spec> img = {{2048, 100, 2048, false}, {2048, 128, 2048, false}, {2048, 192, 2048, false},
                                 {2048, 64, 2048, false},  {2048, 33, 2048, false},  {512, 100, 2048, false},
                                 {512, 128, 2048, false},  {512, 64, 2048, false},   {4096, 100, 2048, false},
                                 {4096, 64, 2048, false},  {1536, 100, 2048, false}, {1024, 33, 2048, false},
                                 {2048, 1, 1024, true},    {2048, 33, 1024, true},   {2048, 64, 1024, true},
                                 {2048, 64, 2304, true},   {2048, 100, 1024, false}};
  const std::vector<Spec> mx = {{2048, 128, 2048, false}, {2048, 100, 2048, false}, {2048, 64, 2048, false}, {2048, 33, 2048, false},
                        {2048, 1, 512, false},    {512, 128, 2048, false},  {512, 64, 2048, false},  {4096, 100, 2048, false},
                        {4096, 64, 2048, false},  {1536, 192, 2048, false}, {2048, 256, 2048, false}, {2048, 64, 1024, true},
                        {2048, 1, 1024, true},    {2048, 200, 2304, true},  {2048, 128, 9216, false, true},
                        {2048, 1, 4096, false, true}, {2048, 4097, 512, false, true}, {2048, 512, 256, false, true},
                        {2048, 8, 512, false, true}, {2048, 8, 256, false}, {2048, 8, 256, false, true}, {512, 100, 2048, false, true}};
  // --set ybf: bf16 y at the shapes of the attention qkv (and its q, gate, k, v parts) and of the router
  std::vector<Spec> ybf;
  for (int N : {9216, 4096, 512, 256})
    for (int L : {1, 8, 128, 512, 2048, 4097}) ybf.push_back({2048, L, N, false, true});
  // --set k: K above X_K (always in K parts) and the K-parts path at small K.
  const std::vector<Spec> kset = {{4608, 64, 2048, false}, {4608, 200, 2048, false}, {6144, 33, 1024, true},
                                  {768, 128, 2048, false},  {2048, 128, 2048, false}, {2048, 1, 1024, true}};
  std::vector<Spec> given;
  for (size_t at = 0; at < cases_arg.size();) {
    size_t end = cases_arg.find(',', at);
    if (end == std::string::npos) end = cases_arg.size();
    Spec sp{};
    int g = 0;
    std::sscanf(cases_arg.substr(at, end - at).c_str(), "%d:%d:%d:%d", &sp.K, &sp.L, &sp.N, &g);
    sp.glu = g != 0, sp.ybf = ybf_arg;
    given.push_back(sp);
    at = end + 1;
  }
  // --shapes: the projections of the model (dqmm/host/test_dqmm.cpp kProjs) at each --L
  const bool have_ab = std::filesystem::exists(package + "/dqmm_mxint8/dqmm_ab_mx");
  const bool have_abn = std::filesystem::exists(package + "/dqmm_mxint8/dqmm_ab_n");
  std::vector<Spec> mx_all = mx;
  std::vector<Spec> abset, abnset;
  if (have_ab) {
    for (int L : {1, 8, 16, 32, 37, 64, 128, 512, 1024, 2048})
      abset.push_back({dqmm_mxint8::AB_K, L, dqmm_mxint8::kRoundCols, false, true, true, false});
    if (prog == "auto")
      for (const Spec &sp : abset) mx_all.push_back(sp);
  }
  if (have_abn) {
    for (int L : {1, 8, 16, 32, 37, 64, 128, 512, 1024, 2048})
      abnset.push_back({dqmm_mxint8::AB_K, L, dqmm_mxint8::kRoundCols, false, true, false, true});
    if (prog == "auto")
      for (const Spec &sp : abnset) mx_all.push_back(sp);
  }
  const std::map<std::string, Spec> model = {
      {"qkv", {D, 0, LIN_QKV, false}},
      {"qkv_attn", {D, 0, ATT_QKV, false}},
      {"z", {D, 0, LIN_O, false}},
      {"router", {D, 0, MOE_ROUTER_ROWS, false}},
      {"out", {LIN_O, 0, D, false}},
      {"shared_gu", {D, 0, 2 * MOE_I, true}},
      {"down", {MOE_I, 0, D, false}},
      {"ab", {dqmm_mxint8::AB_K, 0, dqmm_mxint8::kRoundCols, false, true, true, false}},
      {"abn", {dqmm_mxint8::AB_K, 0, dqmm_mxint8::kRoundCols, false, true, false, true}}};
  for (const std::string &name : split(shapes))
    for (const std::string &l : split(lens)) {
      if (!model.count(name)) throw std::invalid_argument("no shape " + name);
      Spec sp = model.at(name);
      sp.L = std::stoi(l);
      if (!sp.ab && !sp.abn) sp.ybf = ybf_arg;
      given.push_back(sp);
    }
  const std::vector<Spec> none;
  const std::vector<Spec> &specs = !given.empty() ? given
                                   : set == "none" ? none
                                   : set == "img"  ? img
                                   : set == "k"    ? kset
                                   : set == "ybf"  ? ybf
                                   : set == "ab"   ? abset
                                   : set == "abn"  ? abnset
                                                   : mx_all;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  std::vector<Case> cases;
  std::map<std::pair<int, int>, xrt::bo> weights;
  std::map<std::pair<int, int>, std::pair<std::vector<int8_t>, std::vector<uint8_t>>> wmx;
  xrt::bo ab_w, ab_nw;
  std::vector<float> ab_wkn;
  for (const Spec &sp : specs) {
    if (sp.ab && !have_ab) continue;
    if (sp.abn && !have_abn) continue;
    if (!sp.ab && !sp.abn && prog == "mxs" && sp.K > dqmm_mxs::X_K) continue;
    Case c;
    c.K = sp.K, c.L = sp.L, c.N = sp.N, c.glu = sp.glu, c.ybf = sp.ybf, c.ab = sp.ab, c.abn = sp.abn;
    c.k_parts = !sp.ab && !sp.abn && (prog == "k" || (prog == "mxk" && cases.size() % 2));
    c.rows = (sp.ab || sp.abn) ? dqmm_mxint8::padded_rows(sp.L)
             : prog == "auto"  ? dqmm_mxint8::linear_rows(sp.K, sp.L, sp.N, sp.glu)
             : prog == "mxs"   ? dqmm_mxs::linear_rows(sp.K, sp.L, sp.glu)
                               : dqmm_mx::linear_rows(sp.K, sp.L, sp.glu, c.k_parts);
    if (sp.abn) {
      c.key = std::format("abn_K{}_L{}_N{}_dqmm_ab_n", sp.K, sp.L, sp.N);
    } else if (sp.ab) {
      c.key = std::format("ab_K{}_L{}_N{}_dqmm_ab_mx", sp.K, sp.L, sp.N);
    } else {
      c.key = std::format("{}{}K{}_L{}_N{}", sp.ybf ? "ybf_" : "", sp.glu ? "glu_" : "", sp.K, sp.L, sp.N);
      if (prog == "auto") c.key += std::string("_") + dqmm_mxint8::plan(sp.K, sp.L, sp.N, sp.glu).app;
      if (prog == "mxk" && c.k_parts) c.key += "_kp";
    }
    const int K = sp.K, KB = K / 32, y_cols = sp.glu ? sp.N / 2 : sp.N, N = sp.N;
    if (sp.ab || sp.abn) {
      if (!ab_w) {
        const size_t wb = (size_t)K * N * 2;
        ab_w = xrt::ext::bo{device, wb};
        uint16_t *wp = ab_w.map<uint16_t *>();
        cpux::normal_fill((size_t)K * N, 3, [wp](size_t i, float v) { wp[i] = cpux::to_bf16(0.05f * v); });
        ab_w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        ab_wkn.resize((size_t)K * N);
        for (int k = 0; k < K; ++k)
          for (int n = 0; n < N; ++n)
            ab_wkn[(size_t)k * N + n] = cpux::from_bf16(wp[(((size_t)(k / 256) * 8 + (k % 256) / 32) * 64 + n) * 32 + k % 32]);
      }
      if (sp.abn && !ab_nw) {
        ab_nw = xrt::ext::bo{device, (size_t)K * 2};
        uint16_t *nwp = ab_nw.map<uint16_t *>();
        cpux::normal_fill((size_t)K, 5, [nwp](size_t i, float v) { nwp[i] = cpux::to_bf16(1.0f + 0.2f * v); });
        ab_nw.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      }
      c.w = ab_w;
      c.nw = ab_nw;
    } else {
      if (!weights.count({sp.K, sp.N})) {
        const size_t wb = q4kc::chunk_bytes(sp.N, sp.K);
        xrt::bo w = xrt::ext::bo{device, wb};
        random_chunks(w.map<uint8_t *>(), wb, 17 + sp.N + sp.K, 0.25f);
        w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        weights[{sp.K, sp.N}] = w;
        convert_w(w.map<uint8_t *>(), sp.N, sp.K, wmx[{sp.K, sp.N}].first, wmx[{sp.K, sp.N}].second);
      }
      c.w = weights[{sp.K, sp.N}];
    }
    std::vector<float> xf((size_t)c.rows * K);
    cpux::normal_fill(xf.size(), sp.L + sp.K, [&](size_t i, float v) { xf[i] = v; });
    c.y_bytes = (size_t)c.rows * (sp.ybf ? (size_t)y_cols * 2 : (size_t)y_cols / 32 * 36);
    std::vector<int8_t> Am;
    std::vector<uint8_t> Ae;
    if (sp.abn) {
      // Exact 3-BO engine layout: h and y share one activations BO (4 KiB aligned), norm_w in tables BO, w in weights BO.
      const size_t h_bytes = (size_t)c.rows * K * 2;
      c.y_off = (h_bytes + 4095u) & ~size_t(4095u);
      c.x = xrt::ext::bo{device, c.y_off + c.y_bytes};
      uint16_t *hp = c.x.map<uint16_t *>();
      for (size_t i = 0; i < xf.size(); ++i) hp[i] = cpux::to_bf16(xf[i]);
      c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      c.y = c.x;
    } else {
      Am.resize(xf.size());
      Ae.resize(xf.size() / 32);
      mxint8_ref::quantize(xf.data(), xf.size(), Am.data(), Ae.data());
      c.x = xrt::ext::bo{device, (size_t)c.rows * KB * 36};
      mxint8_ref::pack36(Am.data(), Ae.data(), xf.size(), c.x.map<uint8_t *>());
      c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      c.y = xrt::ext::bo{device, c.y_bytes};
    }
    for (int t = 0; t < sp.L; ++t)
      if (t < 24 || t >= sp.L - 8) c.check.push_back(t);
    const int R = (int)c.check.size();
    c.ref.resize((size_t)R * N);
    std::vector<uint16_t> xs((size_t)R * K);
    for (int i = 0; i < R; ++i)
      for (int k = 0; k < K; ++k) xs[(size_t)i * K + k] = cpux::to_bf16(xf[(size_t)c.check[i] * K + k]);
    c.bref.resize((size_t)R * N);
    if (sp.abn) {
      const uint16_t *nwp = ab_nw.map<const uint16_t *>();
      std::vector<uint16_t> xn_bf((size_t)R * K);
      if (K == D) {
        cpux::rms_add(xs.data(), nullptr, nwp, R, xn_bf.data(), nullptr);
      } else {
        for (int i = 0; i < R; ++i) {
          double sumsq = 0;
          for (int k = 0; k < K; ++k) {
            const float hv = cpux::from_bf16(xs[(size_t)i * K + k]);
            sumsq += (double)hv * hv;
          }
          const double inv_rms = 1.0 / std::sqrt(sumsq / K + dqmm_ab_n::EPS);
          for (int k = 0; k < K; ++k)
            xn_bf[(size_t)i * K + k] =
                cpux::to_bf16((float)((double)cpux::from_bf16(xs[(size_t)i * K + k]) * cpux::from_bf16(nwp[k]) * inv_rms));
        }
      }
      cpux::matmul_kn(xn_bf.data(), ab_wkn.data(), R, K, N, c.ref.data());
      // Exact fp32 rms_add -> dqmm_ab reference: 64-lane fp32 square sum + 32-lane tree reduce + AIE4 1-fp32-ulp invsqrt.
      for (auto &v : c.bref_env) v.resize((size_t)R * N);
      for (int i = 0; i < R; ++i) {
        float s0[32] = {}, s1[32] = {};
        for (int b = 0; b < K / 64; ++b)
          for (int l = 0; l < 32; ++l) {
            const float h0 = cpux::from_bf16(xs[(size_t)i * K + b * 64 + l]);
            const float h1 = cpux::from_bf16(xs[(size_t)i * K + b * 64 + 32 + l]);
            s0[l] += h0 * h0;
            s1[l] += h1 * h1;
          }
        for (int l = 0; l < 32; ++l) s0[l] += s1[l];
        for (int st = 16; st >= 1; st >>= 1)
          for (int l = 0; l < st; ++l) s0[l] += s0[l + st];
        const float s_mid = 1.0f / std::sqrt(s0[0] * (1.0f / K) + (float)dqmm_ab_n::EPS);
        uint32_t su = 0;
        std::memcpy(&su, &s_mid, 4);
        std::vector<uint16_t> x_cand(K);
        std::vector<float> y_cand(N);
        for (int ci = 0; ci < 5; ++ci) {
          const uint32_t cu = (uint32_t)((int32_t)su + (ci - 2));
          float s_try = 0;
          std::memcpy(&s_try, &cu, 4);
          for (int k = 0; k < K; ++k) {
            const float p = cpux::from_bf16(xs[(size_t)i * K + k]) * cpux::from_bf16(nwp[k]);
            x_cand[k] = cpux::to_bf16(p * s_try);
          }
          cpux::matmul_kn(x_cand.data(), ab_wkn.data(), 1, K, N, y_cand.data());
          for (int n = 0; n < N; ++n) {
            const uint16_t u = cpux::to_bf16(y_cand[n]);
            c.bref_env[ci][(size_t)i * N + n] = u;
            if (ci == 2) c.bref[(size_t)i * N + n] = u;
          }
        }
      }
    } else if (sp.ab) {
      std::vector<uint16_t> xm_bf((size_t)R * K);
      for (int i = 0; i < R; ++i) {
        const size_t r = c.check[i];
        std::vector<float> xmf(K);
        mxint8_ref::dequantize(&Am[r * K], &Ae[r * KB], K, xmf.data());
        for (int k = 0; k < K; ++k) xm_bf[(size_t)i * K + k] = cpux::to_bf16(xmf[k]);
      }
      cpux::matmul_kn(xm_bf.data(), ab_wkn.data(), R, K, N, c.ref.data());
      std::vector<float> ybf_ref((size_t)R * N);
      cpux::matmul_kn(xs.data(), ab_wkn.data(), R, K, N, ybf_ref.data());
      for (size_t i = 0; i < ybf_ref.size(); ++i) c.bref[i] = cpux::to_bf16(ybf_ref[i]);
    } else {
      const auto &[Bm, Be] = wmx[{sp.K, sp.N}];
#pragma omp parallel for
      for (int i = 0; i < R; ++i) {
        const size_t r = c.check[i];
        mxint8_ref::mx_matmul(&Am[r * K], &Ae[r * KB], Bm.data(), Be.data(), 1, N, K, &c.ref[(size_t)i * N]);
      }
      cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, xs.data(), R, c.bref.data());
    }
    cases.push_back(std::move(c));
  }
  std::vector<npu_utils::npu_app> mixed_apps;
  for (Case &c : cases) {
    auto make_meta = [&]() -> std::unique_ptr<npu_utils::npu_metadata> {
      if (c.abn) return std::make_unique<dqmm_mxint8::panel_norm_metadata>(c.L, Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, Bind{0, c.y_off});
      if (c.ab) return std::make_unique<dqmm_mxint8::panel_metadata>(c.L, bx, bw, by);
      if (prog == "auto") return std::make_unique<dqmm_mxint8::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, false, c.ybf);
      if (prog == "mxs") return std::make_unique<dqmm_mxs::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, c.ybf);
      return std::make_unique<dqmm_mx::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by, c.k_parts, c.ybf);
    };
    auto case_bos = [&](Case &cs) -> std::vector<xrt::bo> {
      if (cs.abn) return {cs.x, cs.nw, cs.w};
      return {cs.x, cs.w, cs.y};
    };
    std::unique_ptr<npu_utils::npu_metadata> a = make_meta();
    if (rerun != "meta") a->rerun = rerun == "1";
    std::printf("%-26s program %s rerun %d\n", c.key.c_str(), a->program.c_str(), (int)a->rerun);
    const npu_utils::npu_app ia = npu.create_app(std::move(a));
    for (int i = 0; i <= calls; ++i) npu.runlist("one_" + c.key).add(ia, case_bos(c));
    std::unique_ptr<npu_utils::npu_metadata> m = make_meta();
    if (rerun != "meta") m->rerun = rerun == "1";
    mixed_apps.push_back(npu.create_app(std::move(m)));
  }
  for (int round = 0; round < 3; ++round)
    for (size_t i = 0; i < cases.size(); ++i)
      npu.runlist("mixed").add(mixed_apps[i], cases[i].abn ? std::vector<xrt::bo>{cases[i].x, cases[i].nw, cases[i].w}
                                                           : std::vector<xrt::bo>{cases[i].x, cases[i].w, cases[i].y});

  // -- the batched-MoE rounds (MX36 x, h, y; the references before any NPU run) --
  constexpr size_t XB = (size_t)D / 32 * 36, HB = (size_t)MOE_I / 32 * 36; // bytes of an x | y row, of an h row
  struct Round {
    int L, n_jobs = 0, n64 = 0;
    std::vector<std::pair<int, int>> pairs; // per pool row: (token, slot), or (-1, -1)
    std::vector<int> pair_expert;           // per pool row
    std::vector<size_t> sample;             // the checked pool rows
    std::vector<float> h_ref, y_ref, y_bf;  // [sample][MOE_I], [sample][D] (fp32 MX path), [sample][D] (bf16 op)
    xrt::bo xp, hp, yp;
    std::vector<std::pair<std::string, std::vector<xrt::bo>>> calls;
    std::string name;
  };
  std::vector<Round> rounds;
  xrt::bo experts;
  std::vector<xrt::bo> expert_bo;
  std::map<std::string, npu_utils::npu_app> job_apps;
  if (!moe.empty()) {
    experts = xrt::ext::bo{device, (size_t)EXPERTS * EXPERT_BYTES};
    random_chunks(experts.map<uint8_t *>(), (size_t)EXPERTS * EXPERT_BYTES, 99, 0.25f);
    experts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for (int e = 0; e < EXPERTS; ++e) expert_bo.emplace_back(experts, EXPERT_BYTES, (size_t)e * EXPERT_BYTES);
    const uint8_t *ew = experts.map<uint8_t *>();
    const Bind jx{0, 0}, jy{1, 0};
    for (const std::string &ls : split(moe)) {
      Round rd;
      rd.L = std::stoi(ls);
      rd.name = "moe_" + ls;
      const int L = rd.L;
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
      std::vector<std::pair<int, int>> jobs[2]; // per setup (0: 32 rows, 1: 64 rows): (expert, first pair)
      for (int e = 0; e < EXPERTS; ++e)
        for (int i = 0; i < (int)by_expert[e].size(); i += 64) jobs[(int)by_expert[e].size() - i <= 32 ? 0 : 1].push_back({e, i});
      const size_t rows = jobs[1].size() * 64 + jobs[0].size() * 32, first_row[2] = {jobs[1].size() * 64, 0};
      rd.n64 = (int)jobs[1].size(), rd.n_jobs = (int)(jobs[0].size() + jobs[1].size());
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
      // tokens' x (fp32 -> MX), the pool rows
      std::vector<float> xf((size_t)L * D);
      for (float &v : xf) v = nd(gen);
      std::vector<int8_t> Am(xf.size());
      std::vector<uint8_t> Ae(xf.size() / 32);
      mxint8_ref::quantize(xf.data(), xf.size(), Am.data(), Ae.data());
      rd.xp = xrt::ext::bo{device, rows * XB};
      rd.hp = xrt::ext::bo{device, rows * HB};
      rd.yp = xrt::ext::bo{device, rows * XB};
      std::memset(rd.xp.map<char *>(), 0, rows * XB);
      for (size_t r = 0; r < rows; ++r)
        if (rd.pairs[r].first >= 0) {
          const size_t t = rd.pairs[r].first;
          mxint8_ref::pack36(&Am[t * D], &Ae[t * D / 32], D, rd.xp.map<uint8_t *>() + r * XB);
        }
      rd.xp.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      // references of the sampled rows
      for (size_t r = 0; r < rows; r += 37)
        if (rd.pairs[r].first >= 0) rd.sample.push_back(r);
      const size_t S = rd.sample.size();
      rd.h_ref.resize(S * MOE_I), rd.y_ref.resize(S * D), rd.y_bf.resize(S * D);
#pragma omp parallel for schedule(dynamic)
      for (size_t i = 0; i < S; ++i) {
        const size_t r = rd.sample[i], t = rd.pairs[r].first;
        const uint8_t *e = ew + (size_t)rd.pair_expert[r] * EXPERT_BYTES;
        std::vector<int8_t> Bm, hm(MOE_I);
        std::vector<uint8_t> Be, he(MOE_I / 32);
        std::vector<float> gu(2 * MOE_I);
        convert_w(e, 2 * MOE_I, D, Bm, Be);
        mxint8_ref::mx_matmul(&Am[t * D], &Ae[t * D / 32], Bm.data(), Be.data(), 1, 2 * MOE_I, D, gu.data());
        float *h = &rd.h_ref[i * MOE_I];
        for (int n = 0; n < MOE_I; ++n) h[n] = silu(gu[64 * (n / 32) + n % 32]) * gu[64 * (n / 32) + 32 + n % 32];
        mxint8_ref::quantize(h, MOE_I, hm.data(), he.data());
        convert_w(e + EXPERT_DOWN_AT, D, MOE_I, Bm, Be);
        mxint8_ref::mx_matmul(hm.data(), he.data(), Bm.data(), Be.data(), 1, D, MOE_I, &rd.y_ref[i * D]);
        std::vector<uint16_t> xs(D), yb(D);
        for (int k = 0; k < D; ++k) xs[k] = cpux::to_bf16(xf[t * D + k]);
        const float one = 1.0f;
        cpux::expert_ffn(e, xs.data(), 1, &one, yb.data());
        for (int n = 0; n < D; ++n) rd.y_bf[i * D + n] = cpux::from_bf16(yb[n]);
      }
      // calls of up to jobs_per_call jobs: gate|up (64-row jobs, then 32-row), then down
      for (int stage = 0; stage < 2; ++stage)
        for (int st = 1; st >= 0; --st)
          for (int j0 = 0; j0 < (int)jobs[st].size(); j0 += jobs_per_call) {
            const int n = std::min(jobs_per_call, (int)jobs[st].size() - j0), l = st ? 64 : 32;
            const std::string key = std::format("moe_{}{}_{}", stage ? "dn" : "gu", l, n);
            if (!job_apps.count(key)) {
              auto meta = std::make_unique<dqmm_mxint8::jobs_metadata>(stage ? MOE_I : D, !stage, l, n, stage ? D : 2 * MOE_I, jx,
                                                                       Bind{2, stage ? EXPERT_DOWN_AT : 0}, jy);
              if (rerun != "meta") meta->rerun = rerun == "1";
              job_apps[key] = dyn ? npu.create_dynamic_app(std::move(meta)) : npu.create_app(std::move(meta));
            }
            const size_t row0 = first_row[st] + (size_t)j0 * l, nrows = (size_t)n * l;
            std::vector<xrt::bo> args;
            if (stage == 0) {
              args.emplace_back(rd.xp, nrows * XB, row0 * XB);
              args.emplace_back(rd.hp, nrows * HB, row0 * HB);
            } else {
              args.emplace_back(rd.hp, nrows * HB, row0 * HB);
              args.emplace_back(rd.yp, nrows * XB, row0 * XB);
            }
            for (int j = 0; j < n; ++j) args.push_back(expert_bo[jobs[st][j0 + j].first]);
            rd.calls.push_back({key, args});
            if (!dyn) npu.runlist(rd.name).add(job_apps.at(key), args);
          }
      rounds.push_back(std::move(rd));
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  for (Case &c : cases) {
    const int N = c.N, y_cols = c.glu ? N / 2 : N, R = (int)c.check.size();
    npu_utils::npu_runlist &one = npu.runlist("one_" + c.key);
    one.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>() + c.y_off, 0xff, c.y_bytes); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> t;
    const char *re = std::getenv("DQMM_ROUNDS"); // test only: more timed runlist runs, all times printed
    const int rounds = re && *re ? std::max(3, std::atoi(re)) : 3;
    for (int round = 0; round < rounds; ++round) t.push_back(one.run_ms() * 1000 / one.size());
    if (rounds > 3) {
      std::vector<double> ts = t;
      std::sort(ts.begin(), ts.end());
      std::printf("times:");
      for (double v : ts) std::printf(" %.0f", v);
      std::printf("\n");
    }
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t row_bytes = c.ybf ? (size_t)y_cols * 2 : (size_t)y_cols / 32 * 36;
    const uint8_t *ybase = c.y.map<uint8_t *>() + c.y_off;
    std::vector<float> got((size_t)R * y_cols), want((size_t)R * y_cols), bwant((size_t)R * y_cols);
    std::vector<int8_t> m(y_cols);
    std::vector<uint8_t> e(y_cols / 32), u(row_bytes);
    size_t same_units = 0;
    int max_ulp = 0;
    for (int i = 0; i < R; ++i) {
      const uint8_t *yr = ybase + (size_t)c.check[i] * row_bytes;
      if (c.ybf) {
        const uint16_t *yb = (const uint16_t *)yr;
        for (int n = 0; n < y_cols; ++n) {
          got[(size_t)i * y_cols + n] = cpux::from_bf16(yb[n]);
          want[(size_t)i * y_cols + n] = c.ref[(size_t)i * N + n];
          bwant[(size_t)i * y_cols + n] = cpux::from_bf16(c.bref[(size_t)i * N + n]);
          const uint16_t ref_u = cpux::to_bf16(c.ref[(size_t)i * N + n]);
          same_units += yb[n] == ref_u;
          int d = bf16_ulp(yb[n], c.bref[(size_t)i * N + n]);
          if (!c.bref_env[0].empty())
            for (const auto &ev : c.bref_env) d = std::min(d, bf16_ulp(yb[n], ev[(size_t)i * N + n]));
          max_ulp = std::max(max_ulp, d);
        }
        continue;
      }
      mxint8_ref::unpack36(yr, y_cols, m.data(), e.data());
      mxint8_ref::dequantize(m.data(), e.data(), y_cols, &got[(size_t)i * y_cols]);
      std::vector<float> path(y_cols); // the bf16 path of the core (diagnostic)
      for (int n = 0; n < y_cols; ++n) {
        float w, bw, p;
        if (c.glu) {
          const size_t g = (size_t)i * N + 64 * (n / 32) + n % 32, uu = g + 32;
          w = silu(c.ref[g]) * c.ref[uu];
          p = cpux::round_to_bf16(cpux::round_to_bf16(silu(cpux::round_to_bf16(c.ref[g]))) * cpux::round_to_bf16(c.ref[uu]));
          bw = cpux::round_to_bf16(cpux::round_to_bf16(silu(cpux::from_bf16(c.bref[g]))) * cpux::from_bf16(c.bref[uu]));
        } else {
          w = c.ref[(size_t)i * N + n];
          p = w; // the core converts the fp32 sum to MX36
          bw = cpux::from_bf16(c.bref[(size_t)i * N + n]);
        }
        want[(size_t)i * y_cols + n] = w, bwant[(size_t)i * y_cols + n] = bw, path[n] = p;
      }
      mxint8_ref::round_mx36(path.data(), y_cols, u.data(), nullptr);
      for (int b = 0; b < y_cols / 32; ++b) same_units += !std::memcmp(&u[b * 36], yr + b * 36, 36);
    }
    const mxint8_ref::Score q = mxint8_ref::score(bwant.data(), got.data(), got.size());
    std::printf("%-22s rows %4d units %5.1f%%  ", c.key.c_str(), c.rows, 100.0 * same_units / (c.ybf ? R * y_cols : R * y_cols / 32));
    if (c.abn)
      std::printf("| vs bf16 op: rel L2 %.2e cos %.7f max_ulp %d | %7.1f us | ", q.rel_l2, q.cos, max_ulp, med(t));
    else
      std::printf("| vs bf16 op: rel L2 %.2e cos %.6f | %7.1f us | ", q.rel_l2, q.cos, med(t));
    bool ok = mxint8_ref::check("vs fp32 ref:", want.data(), got.data(), got.size(), !c.ybf);
    if (c.abn) {
      ok &= q.nonfinite == 0 && q.cos >= 0.999999 && max_ulp <= 1;
      if (!(q.nonfinite == 0 && q.cos >= 0.999999 && max_ulp <= 1))
        std::printf("FAIL abn: cos %.7f max_ulp %d\n", q.cos, max_ulp);
    } else if (c.ab) {
      const mxint8_ref::Score s = mxint8_ref::score(want.data(), got.data(), got.size());
      ok &= s.nonfinite == 0 && s.cos >= 0.99999 && s.rel_l2 <= 2e-3;
    } else if (c.ybf) {
      ok &= mxint8_ref::check("  bf16 y, the mx bar:", want.data(), got.data(), got.size(), true);
    }
    std::fflush(stdout);
    c.h = hash_bytes_ptr(ybase, (size_t)c.L * row_bytes);
    if (std::getenv("DQMM_HASH")) std::printf("hash %s %016llx\n", c.key.c_str(), (unsigned long long)c.h); // test only: A/B bit-exact
    fails += !ok;
  }
  if (!cases.empty()) {
  npu_utils::npu_runlist &mixed = npu.runlist("mixed");
  for (Case &c : cases) {
    std::memset(c.y.map<char *>() + c.y_off, 0xff, c.y_bytes);
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  const double us_mixed = mixed.run_ms() * 1000 / mixed.size();
  int mixed_bad = 0;
  for (Case &c : cases) {
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t y_cols = c.glu ? c.N / 2 : c.N;
    const bool same = hash_bytes_ptr(c.y.map<uint8_t *>() + c.y_off, (size_t)c.L * (c.ybf ? y_cols * 2 : y_cols / 32 * 36)) == c.h;
    mixed_bad += !same;
    if (!same) std::printf("mixed %s: y DIFFERENT from the single runs\n", c.key.c_str());
  }
  fails += mixed_bad;
  std::printf("mixed runlist (%zu calls): %.1f us/call, %d of %zu y differ  %s\n", mixed.size(), us_mixed, mixed_bad, cases.size(),
              mixed_bad ? "FAIL" : "PASS");
  }

  // One run of a round: its runlist (warm kernels after the first call), or --dyn 1: npu_dynamic_list, every call a cold kernel.
  auto run_round = [&](Round &rd) -> double {
    if (!dyn) return npu.runlist(rd.name).run_ms();
    const auto start = std::chrono::steady_clock::now();
    npu_utils::npu_dynamic_list &list = npu.dynamic_list();
    list.clear();
    for (auto &call : rd.calls) list.add(job_apps.at(call.first), call.second);
    list.execute();
    list.wait();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  for (Round &rd : rounds) {
    for (xrt::bo *b : {&rd.hp, &rd.yp}) {
      std::memset(b->map<char *>(), 0xff, b->size()); // a run that writes nothing fails
      b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    const double first = run_round(rd);
    rd.hp.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    rd.yp.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const size_t S = rd.sample.size();
    std::vector<float> got_h(S * MOE_I), got_y(S * D);
    std::vector<int8_t> m(D);
    std::vector<uint8_t> e(D / 32);
    for (size_t i = 0; i < S; ++i) {
      mxint8_ref::unpack36(rd.hp.map<uint8_t *>() + rd.sample[i] * HB, MOE_I, m.data(), e.data());
      mxint8_ref::dequantize(m.data(), e.data(), MOE_I, &got_h[i * MOE_I]);
      mxint8_ref::unpack36(rd.yp.map<uint8_t *>() + rd.sample[i] * XB, D, m.data(), e.data());
      mxint8_ref::dequantize(m.data(), e.data(), D, &got_y[i * D]);
    }
    size_t used = 0;
    for (auto &p : rd.pairs) used += p.first >= 0;
    std::printf("moe L %5d: %d jobs (%d of 64 rows, %d of 32; %zu of %zu rows used), %zu calls of up to %d jobs; %zu rows checked\n", rd.L,
                rd.n_jobs, rd.n64, rd.n_jobs - rd.n64, used, rd.pairs.size(), rd.calls.size(), jobs_per_call, S);
    bool ok = mxint8_ref::check("  h vs fp32 ref:", rd.h_ref.data(), got_h.data(), got_h.size(), true);
    ok &= mxint8_ref::check("  y vs fp32 ref:", rd.y_ref.data(), got_y.data(), got_y.size(), true);
    const mxint8_ref::Score q = mxint8_ref::score(rd.y_bf.data(), got_y.data(), got_y.size());
    const uint64_t h0 = hash_bytes(rd.yp, rd.yp.size()), hh0 = hash_bytes(rd.hp, rd.hp.size());
    if (std::getenv("DQMM_HASH")) std::printf("hash moe_%d %016llx %016llx\n", rd.L, (unsigned long long)h0, (unsigned long long)hh0);
    std::vector<double> t;
    int differ = 0;
    for (int i = 0; i < iters; ++i) {
      std::memset(rd.yp.map<char *>(), 0xff, rd.yp.size());
      rd.yp.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      t.push_back(run_round(rd));
      rd.yp.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      rd.hp.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      differ += hash_bytes(rd.yp, rd.yp.size()) != h0 || hash_bytes(rd.hp, rd.hp.size()) != hh0;
    }
    ok &= differ == 0;
    fails += !ok;
    std::sort(t.begin(), t.end());
    std::printf("  y vs bf16 op: rel L2 %.2e cos %.6f | %d of %d runs differ | %.3f ms/round best, %.3f median (first %.3f, %s)  %s\n",
                q.rel_l2, q.cos, differ, iters, t[0], t[t.size() / 2], first, dyn ? "dyn" : "runlist", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
  }
  std::printf("dqmm_mxint8: %zu cases, %d FAIL\n", cases.size(), fails);
  return fails ? 1 : 0;
}
