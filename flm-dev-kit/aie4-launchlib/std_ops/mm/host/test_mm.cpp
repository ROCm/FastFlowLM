//===- test_mm.cpp - the images of the op mm (run-time M, K, N) against the CPU and the static mm_xr programs -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Two modes (--mode):
//
// check (default). Per case (shape, variant, L): random bf16 x (exactly L rows of the real K, a stride if the variant has one)
// and W (N(0, 1 / sqrt K), zero rows past the real N) and bias; the image that plan() takes; a cold call alone into poisoned
// y; then the runlist (1 cold call + --calls reruns) once untimed, y poisoned, and timed --iters times (us per call, median).
// Each y is checked:
//   - against the CPU on sampled rows (the first 24, the last 8, every 13th): cosine >= 0.9999985 (GELU 0.99999) and the excess
//     of the rel L2 over the bf16 rounding floor <= 1e-3;
//   - the timed y equals the cold call's y bit for bit; the 8 guard rows after row L - 1 keep their poison (and the gap
//     columns of a strided y);
//   - with --static 1 (and the static mm_xr headers: -DMM_AB): the planned static program of the main tree (mm_xr_*, same x, same
//     W in its own pack) gives the same y bit for bit (only the shapes it has a program for); both are timed.
// Then the `mixed` runlists, one for each image (the cases that plan() sends to it; --mixed-group all: one chain of all): every case once,
// 3 rounds, in an order where the shape (K, bias, activation) changes at each call, in ONE process: the y of every case equals its cold y
// bit for bit.
//
// ab. Timing only. Per case every image that holds K (and the static programs of that K), each a runlist of 1 cold + --calls
// reruns with y poisoned; --rounds rounds in turn (case by case, variant by variant); a round = one untimed run and --iters timed
// runs, the median of those; at the end the median of the rounds and the minimum of all timed runs. Variants with a model cost
// above --prune x the least cost of their family are not run. Every variant's y equals the first variant's y bit for bit.
// Lines: AB|shape|variant tag|L|N|K|bias|act|planned image|variant|kind|median us|min us|same
//
//   test_mm.exe --package DIR [--mode check|ab] [--shapes qkv,...] [--L 1,33,64,...] [--extras 1] [--static 0|1] [--calls 100]
//               [--iters 5] [--rounds 3] [--prune 2.5] [--all-images 1] [--cases K:N:bias:act[:glu[:s]],...]
// A --cases entry with a 6th field s runs with row strides (x K + 64, y width + 128), as the engines' padded rows.
// --all-images 1 (check): every image that holds K runs and is checked against the CPU, not only the planned one.
// --only-image NAME (check): the cases run on this image only (all its y groups; a case it does not hold is skipped). With --wbufs both
//   and --mixed-variant 99 the mixed runlist of the image changes the number of W buffers at each call.
// --only-group G (check): the candidates have the y group G only. --mixed-range a,b (check, with --mixed-only 1): each mixed runlist has only
//   its calls a .. b (counted over the 3 rounds): the tool that bisects a hang of a long mixed runlist.
// --wbufs both (check): each image (planned, or all with --all-images 1) runs with 2 and with 3 W buffers (3 only where the mem tile holds them
//   for K): the y of every variant equals the y of the first one bit for bit. Default: the number plan() takes. --wbufs 2 / 3: that number.
// --mixed 0 (check): no mixed runlists (a sweep of many L); --def 0: only the --extras variants; --extras-L LIST: the L list of every --extras variant.
//   test_mm.exe --dump K [--bias 1] [--image mm_t8] [--wbufs 2|3]   print the mem tile writes of a call (checked by dump_check.py)
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "mm_seq.hpp"
#ifdef MM_AB
#include "mm_xr_seq.hpp"
#endif
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <sstream>

namespace {

using mm::Act;

float bf(uint16_t h) { return cpux::from_bf16(h); }
uint16_t tobf(float f) { return cpux::to_bf16(f); }
constexpr int kGuardRows = 8;

/// A shape: K, N (the real rows of W), the default activation and bias. glu: the GLU op (image mm_glu): N is the gate and up rows together, a panel is
/// 32 gate rows over 32 up rows, y has N / 2 columns, act is the activation of the gate (none, gelu, silu).
struct Shape {
  const char *name;
  int K, N;
  Act act;
  bool bias;
  bool glu = false;
};
/// A run of a shape: the activation, the bias and the strides can differ from the default.
struct Var {
  const char *tag;
  Act act;
  bool bias, strided;
  std::vector<int> lens; // empty: the --L list
};
const std::vector<Shape> kShapes = {
    {"qkv", D, LIN_QKV, Act::none, false},
    {"ab", D, 64, Act::none, false},
    {"ab128", D, 128, Act::none, true},
    {"ab192", D, 192, Act::gelu, false},
    {"qkv_attn", D, ATT_QKV, Act::none, false},
    {"z", D, LIN_O, Act::none, false},
    {"router", D, MOE_ROUTER_ROWS, Act::none, false},
    {"out", LIN_O, D, Act::none, true},
    {"down", MOE_I, D, Act::none, false},
    {"v_qkv", 1152, 3456, Act::none, true},
    {"v_proj", 1152, 1152, Act::none, true},
    {"v_fc1", 1152, 4304, Act::gelu, true},
    {"v_fc2", 4304, 1152, Act::none, true},
    {"v_m_fc1", 4608, 4608, Act::gelu, true},
    {"v_m_fc2", 4608, 2048, Act::none, true},
    {"v_patch", 1536, 1152, Act::none, true},
    // GLU (mm_glu): the shapes of the static mm_xr_glu* programs (K 2048, N 1024 and 2048) and other K and N
    {"gu_glu", D, 2 * MOE_I, Act::silu, false, true},
    {"gu_glu2", D, 2048, Act::silu, false, true},
    {"g_k512", 512, 1024, Act::silu, false, true},
    {"g_k1152", 1152, 1024, Act::silu, false, true},
    {"g_k4096", 4096, 1024, Act::silu, false, true},
    {"g_n256", D, 256, Act::silu, false, true},
    {"g_n512", D, 512, Act::silu, false, true},
    {"g_n4096", D, 4096, Act::silu, false, true},
};
// the variants of --extras: shape name -> runs (L list empty: --L)
const std::vector<std::pair<const char *, Var>> kExtras = {
    {"qkv", {"gelu", Act::gelu, false, false, {100, 513}}},
    {"z", {"gelu+bias", Act::gelu, true, false, {1, 129}}},
    {"router", {"bias", Act::none, true, true, {64, 513}}},
    {"out", {"nobias", Act::none, false, false, {1, 100, 513}}},
    {"out", {"gelu+bias", Act::gelu, true, true, {64, 129}}},
    {"v_proj", {"nobias", Act::none, false, false, {1, 100, 513}}},
    {"v_qkv", {"stride", Act::none, true, true, {8, 100, 513}}},
    {"v_fc1", {"nobias", Act::gelu, false, false, {100, 513}}},
    {"v_fc1", {"plain", Act::none, true, false, {100, 513}}},
    {"v_m_fc2", {"gelu", Act::gelu, true, true, {1, 129}}},
    {"down", {"gelu", Act::gelu, false, false, {8, 129}}},
    {"gu_glu", {"gelu", Act::gelu, false, false, {1, 100, 513}}},
    {"gu_glu", {"none", Act::none, false, false, {8, 129}}},
    {"gu_glu", {"stride", Act::silu, false, true, {1, 100, 513}}},
    {"gu_glu2", {"bias", Act::silu, true, false, {64, 129}}},
    {"g_k1152", {"gelu+bias", Act::gelu, true, true, {1, 100}}},
};

std::vector<std::string> split(const std::string &s, char sep = ',') {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, sep);)
    if (!t.empty()) v.push_back(t);
  return v;
}
std::vector<int> ints(const std::string &list) {
  std::vector<int> v;
  for (const std::string &t : split(list)) v.push_back(std::stoi(t));
  return v;
}

uint64_t hash_y(const uint16_t *y, int L, int width, int stride) {
  uint64_t h = 1469598103934665603ull;
  for (int t = 0; t < L; ++t)
    for (int j = 0; j < width; ++j) h = (h ^ y[(size_t)t * stride + j]) * 1099511628211ull;
  return h;
}

#ifdef MM_AB
mm_xr::Act to_xr(Act a, bool glu = false) { return glu ? mm_xr::Act::glu : a == Act::gelu ? mm_xr::Act::gelu : mm_xr::Act::none; }

/// The plan of a given static program (the choice of mm_xr::plan is not used: the A/B runs every program of the K).
mm_xr::Plan static_plan(const mm_xr::Program &q, int L, int N, Act act) {
  mm_xr::Plan p;
  p.prog = &q, p.L = L, p.N = N, p.act = to_xr(act);
  p.segs = (L + q.seg_rows - 1) / q.seg_rows;
  p.panels = N / mm_xr::N_TILE;
  p.groups = (p.panels + q.group - 1) / q.group;
  for (int c = 0; c < mm_xr::COLS; ++c) p.col_first[c + 1] = p.col_first[c] + p.groups / mm_xr::COLS + (c < p.groups % mm_xr::COLS);
  return p;
}
long static_cost(const mm_xr::Program &q, int L, int panels) {
  const long segs = (L + q.seg_rows - 1) / q.seg_rows, groups = (panels + q.group - 1) / q.group;
  return segs * (mm_xr::SEG_FIXED_ROWS + q.seg_rows) * ((groups + mm_xr::COLS - 1) / mm_xr::COLS) * q.group * q.panel_cost;
}
struct StaticMeta : npu_utils::npu_metadata {
  StaticMeta(const mm_xr::Program &q, int L, int N, Act act, Bind x, Bind wb, Bind y, int xs, int ys)
      : npu_metadata(std::string("mm/") + q.name, seq_gen), q(&q), L(L), N(N), act(act), x(x), wb(wb), y(y), xs(xs), ys(ys) {}
  const mm_xr::Program *q;
  int L, N;
  Act act;
  Bind x, wb, y;
  int xs, ys;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const StaticMeta &m = npu_utils::metadata_cast<StaticMeta>(meta);
    mm_xr::emit(seq, static_plan(*m.q, m.L, m.N, m.act), m.x, m.wb, m.y, m.xs, m.ys); // a GLU program does GLU for each word
  }
};
#endif

} // namespace

int main(int argc, char **argv) {
  std::string package, mode = "check", shapes, lens, cases_arg, wbufs_arg = "auto", only_image;
  std::vector<int> mixed_range;
  int only_group = 0, mixed_max = 0; // mixed_max: at most this many cases in a mixed list of the GLU image (0: 12)
  int calls = 100, iters = 5, rounds = 3, extras = 1, with_static = -1, dump = 0, dump_bias = 0, dump_group = 0, dump_rows = 0, all_images = 0, mixed_only = 0, mixed_idx = 0, mixed_all = 0;
  double prune = 2.5;
  bool with_mixed = true, with_def = true;
  std::string extras_lens, dump_image = "mm_t8", ybufs_arg = "auto";
  int dump_split = -1, dump_ybufs = 0;
  std::string xbufs_arg = "1"; // --xbufs 1 | 2 | both: the variants with 1 x block, 2 x blocks (where they fit), or both
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--mode") mode = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--xbufs") xbufs_arg = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--rounds") rounds = std::atoi(argv[i + 1]);
    else if (o == "--extras") extras = std::atoi(argv[i + 1]);
    else if (o == "--static") with_static = std::atoi(argv[i + 1]);
    else if (o == "--prune") prune = std::atof(argv[i + 1]);
    else if (o == "--mixed-group") mixed_all = std::string(argv[i + 1]) == "all";
    else if (o == "--mixed-variant") mixed_idx = std::atoi(argv[i + 1]);
    else if (o == "--mixed-only") mixed_only = std::atoi(argv[i + 1]);
    else if (o == "--all-images") all_images = std::atoi(argv[i + 1]);
    else if (o == "--dump") dump = std::atoi(argv[i + 1]);
    else if (o == "--bias") dump_bias = std::atoi(argv[i + 1]);
    else if (o == "--group") dump_group = std::atoi(argv[i + 1]);
    else if (o == "--rows") dump_rows = std::atoi(argv[i + 1]);
    else if (o == "--image") dump_image = argv[i + 1];
    else if (o == "--wbufs") wbufs_arg = argv[i + 1];
    else if (o == "--ybufs") ybufs_arg = argv[i + 1];
    else if (o == "--split") dump_split = std::atoi(argv[i + 1]);
    else if (o == "--ysplit") dump_ybufs = std::atoi(argv[i + 1]);
    else if (o == "--only-image") only_image = argv[i + 1];
    else if (o == "--only-group") only_group = std::atoi(argv[i + 1]); // the candidates have this y group only
    else if (o == "--mixed-max") mixed_max = std::atoi(argv[i + 1]);
    else if (o == "--mixed") with_mixed = std::atoi(argv[i + 1]) != 0;  // 0: no mixed runlists (a sweep of many L)
    else if (o == "--def") with_def = std::atoi(argv[i + 1]) != 0;      // 0: the --extras variants only
    else if (o == "--extras-L") extras_lens = argv[i + 1];              // the L list of every --extras variant (else its own)
    else if (o == "--mixed-range") mixed_range = ints(argv[i + 1]); // the calls a, b (index over the 3 rounds) of each mixed runlist: bisects a hang
  }
  const bool ab = mode == "ab";
  if (with_static < 0) with_static = ab ? 1 : 0; // the static programs: with -DMM_AB and their package (build/pkg_ab); ab mode needs them
#ifndef MM_AB
  with_static = 0;
#endif
  if (mode == "images") { // the images: their numbers
    for (const mm::Image &q : mm::kImages)
      for (int si = 0; si < q.split_count; ++si)
        std::printf("%s.%s rows %d passes %d parts %d group_max %d seg_rows %d tokens %d k_cap %d y_words_max %d\n", q.name, q.splits[si].name, q.rows,
                    q.splits[si].passes, q.splits[si].parts, q.splits[si].group_max, 64 * q.rows * q.splits[si].passes, q.tokens, q.k_cap, q.y_words_max);
    return 0;
  }
  if (dump) { // the mem tile writes of a call: no NPU
    for (int i = 0; i < (int)std::size(mm::kImages); ++i)
      if (dump_image == mm::kImages[i].name) {
        const int wb = wbufs_arg == "auto" || wbufs_arg == "both" ? 0 : std::stoi(wbufs_arg);
        const mm::Plan p = mm::plan(dump, 1, 64 * 48, Act::none, dump_bias, i, dump_group, wb, mm::kImages[i].glu, dump_split, dump_ybufs);
        for (const mm::Wr &w : mm::mem_tile_writes(*p.img, *p.split, p.lay, p.group, dump_rows, dump_rows, p.w_bufs, p.y_bufs))
          std::printf("%#x %#x %#x\n", w.offset, w.value, w.mask);
      }
    return 0;
  }
  if (lens.empty()) lens = ab ? "1,33,64,100,256,257,512,1024,2048" : "1,8,64,100,129,256,513,2048";
  std::vector<std::string> want = split(shapes);
  std::vector<Shape> table = kShapes;
  std::vector<std::string> custom_names;
  std::vector<std::string> strided_names; // --cases with a 6th field "s": x and y rows with a stride (K + 64, width + 128)
  for (const std::string &c : split(cases_arg)) { // K:N:bias:act[:glu[:s]]
    const std::vector<std::string> f = split(c, ':');
    const bool g = f.size() > 4 && f[4] != "0";
    const bool st = f.size() > 5 && f[5] == "s";
    custom_names.push_back(std::string(g ? "g" : "c") + (st ? "s" : "") + f[0] + "x" + f[1]);
    if (st) strided_names.push_back(custom_names.back());
    table.push_back({nullptr, std::stoi(f[0]), std::stoi(f[1]), (Act)std::stoi(f[3]), f[2] != "0", g});
  }
  for (size_t i = 0; i < custom_names.size(); ++i) table[kShapes.size() + i].name = custom_names[i].c_str();

  if (mode == "plan") { // what plan() takes for each shape and L (no NPU)
    for (const Shape &sh : table)
      for (int L : ints(lens.empty() ? "1,33,64,100,129,256,257,512,1024,2048" : lens)) {
        const mm::Plan p = mm::plan(sh.K, L, sh.N, sh.act, sh.bias, -1, 0, 0, sh.glu);
        if (p.streamed)
          std::printf("PLAN|%s|%d|%s:P%d:S%d|streamed\n", sh.name, L, p.name(), p.k_plan.pt.P, p.k_plan.pt.S);
        else
          std::printf("PLAN|%s|%d|%s.%s:g%d:w%d:y%d|%.1f us\n", sh.name, L, p.img->name, p.split->name, p.group, p.w_bufs, p.y_bufs,
                      mm::cost_us(*p.img, *p.split, p.group, L, p.panels, p.lay.k_pad));
      }
    return 0;
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind b0{0, 0}, b1{1, 0}, b2{2, 0};

  struct Weights {
    const Shape *s;
    bool bias;
    int N_pad;
    xrt::bo wp, wp_st; // the pack of mm and of the static programs
    bool has_static = false; // a static program has this K with this bias layout
    std::vector<float> W;
    std::vector<uint16_t> bias_v;
  };
  struct Variant {
    std::string tag, list; // list: the runlist of the reruns ("one_" + list: the cold call alone)
    int image = -1;        // index in mm::kImages, or -1: a static program
    const char *program = "";
    bool is_static = false;
    std::optional<npu_utils::npu_app> app;
    std::vector<double> round_us;
    double min_us = 1e30;
    bool same = true;
  };
  struct Case {
    const Shape *s;
    Var v;
    int L, xs, ys, K, N, N_pad, width; // width: the y columns (GLU: N_pad / 2)
    Weights *w;
    xrt::bo x, y, y_plain; // y_plain (GLU): the bf16 gate | up of the plain call on the same x and W
    bool glu = false;
    std::vector<Variant> variants;
    std::string key, planned;
    uint64_t cold_hash = 0;
  };
  std::vector<std::unique_ptr<Weights>> sets;
  int packs_checked = 0; // GLU weight sets for which pack_glu_rows equals pack_rows
  std::vector<std::unique_ptr<Case>> cases;

  auto add_cases = [&](const Shape &s, const Var &v, const std::vector<int> &Ls) {
    const bool bias = v.bias;
    const int K = s.K, N = s.N, N_pad = mm::round_up(N, mm::N_PAD);
    Weights *ws = nullptr;
    for (auto &w : sets)
      if (w->s == &s && w->bias == bias) ws = w.get();
    if (!ws) {
      auto w = std::make_unique<Weights>();
      w->s = &s, w->bias = bias, w->N_pad = N_pad;
      std::mt19937 gen(N + K + bias);
      std::normal_distribution<float> nd(0, 1);
      const float wsc = 1.0f / std::sqrt((float)K);
      std::vector<uint16_t> rows((size_t)N_pad * K, 0);
      w->W.assign((size_t)N_pad * K, 0.0f);
      cpux::normal_fill((size_t)N * K, gen(), [&](size_t i, float v) { rows[i] = tobf(wsc * v), w->W[i] = bf(rows[i]); });
      w->bias_v.assign(N_pad, 0);
      for (int n = 0; n < N; ++n)
        if (bias) w->bias_v[n] = tobf(0.5f * nd(gen));
      w->wp = xrt::ext::bo{device, mm::weight_bytes(K, N, bias)};
      mm::pack_rows(K, w->wp.map<uint8_t *>(), rows.data(), bias ? w->bias_v.data() : nullptr, N, N);
      w->wp.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      if (s.glu) { // pack_glu_rows (gate and up apart) gives the bytes of pack_rows on the panel-ordered rows (host only)
        const int half = N_pad / 2, kw = mm::N_TILE / 2;
        std::vector<uint16_t> gate((size_t)half * K), up((size_t)half * K), bg(half, 0), bu(half, 0);
        for (int p = 0; p < N_pad / mm::N_TILE; ++p)
          for (int r = 0; r < kw; ++r) {
            std::memcpy(&gate[(size_t)(p * kw + r) * K], &rows[(size_t)(p * mm::N_TILE + r) * K], (size_t)K * 2);
            std::memcpy(&up[(size_t)(p * kw + r) * K], &rows[(size_t)(p * mm::N_TILE + kw + r) * K], (size_t)K * 2);
            bg[p * kw + r] = w->bias_v[p * mm::N_TILE + r], bu[p * kw + r] = w->bias_v[p * mm::N_TILE + kw + r];
          }
        std::vector<uint8_t> glu_pack(mm::weight_bytes(K, N, bias));
        mm::pack_glu_rows(K, glu_pack.data(), gate.data(), up.data(), bias ? bg.data() : nullptr, bias ? bu.data() : nullptr, half);
        if (glu_pack.size() != w->wp.size() || std::memcmp(glu_pack.data(), w->wp.map<uint8_t *>(), glu_pack.size())) {
          std::printf("%s: pack_glu_rows differs from pack_rows\n", s.name);
          std::exit(1);
        }
        ++packs_checked;
      }
#ifdef MM_AB
      if (with_static) {
        const bool lay = mm_xr::layout_bias(K, bias);
        for (const mm_xr::Program &q : mm_xr::kPrograms) w->has_static = w->has_static || (q.k == K && (bool)q.glu == s.glu && q.bias == (int)lay);
        if (w->has_static) {
          w->wp_st = xrt::ext::bo{device, mm_xr::weight_bytes(K, N_pad, bias)};
          mm_xr::pack_rows(K, w->wp_st.map<uint8_t *>(), rows.data(), bias ? w->bias_v.data() : nullptr, N, N_pad);
          w->wp_st.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
      }
#endif
      ws = w.get();
      sets.push_back(std::move(w));
    }
    for (int L : Ls) {
      const int width = s.glu ? N_pad / 2 : N_pad;
      const int xs = v.strided ? K + 64 : K, ys = v.strided ? width + 128 : width;
      auto c = std::make_unique<Case>();
      c->s = &s, c->v = v, c->L = L, c->xs = xs, c->ys = ys, c->K = K, c->N = N, c->N_pad = N_pad, c->width = width, c->glu = s.glu, c->w = ws;
      c->x = xrt::ext::bo{device, (size_t)L * xs * 2};
      c->y = xrt::ext::bo{device, (size_t)(L + kGuardRows) * ys * 2};
      c->key = std::format("{}_{}_{}", s.name, v.tag, L);
      uint16_t *x = c->x.map<uint16_t *>();
      cpux::normal_fill((size_t)L * xs, L + K + N, [x](size_t i, float v) { x[i] = tobf(v); });
      c->x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      auto add_variant = [&](Variant var, std::unique_ptr<npu_utils::npu_metadata> meta, xrt::bo &wp) {
        meta->rerun = true;
        if (std::getenv("MM_VERBOSE")) { std::printf("app %s for %s\n", meta->program.c_str(), c->key.c_str()); std::fflush(stdout); }
        const npu_utils::npu_app app = npu.create_app(std::move(meta));
        var.app = app;
        var.list = c->key + "_" + var.tag;
        if (!ab) npu.runlist("one_" + var.list).add(app, {c->x, wp, c->y});
        for (int i = 0; i <= calls; ++i) npu.runlist("many_" + var.list).add(app, {c->x, wp, c->y});
        c->variants.push_back(std::move(var));
      };
      const int xa = v.strided ? xs : 0, ya = v.strided ? ys : 0;
      // the planned image first; in ab mode every image that holds K (pruned by the cost), then the static programs
      const mm::Plan planned = mm::plan(K, L, N, v.act, bias, -1, 0, 0, s.glu);
      if (planned.streamed) {
        c->planned = std::format("{}:P{}:S{}", planned.name(), planned.k_plan.pt.P, planned.k_plan.pt.S);
        if (!only_group && (only_image.empty() || only_image == planned.name())) {
          Variant var;
          var.tag = c->planned, var.program = planned.name();
          add_variant(var, std::make_unique<mm::metadata>(K, L, N, v.act, b0, b1, b2, xa, ya, bias, -1, 0, 0, s.glu), ws->wp);
        }
        if (s.glu && !ab) {
          c->y_plain = xrt::ext::bo{device, (size_t)(L + kGuardRows) * N_pad * 2};
          auto meta = std::make_unique<mm::metadata>(K, L, N, Act::none, b0, b1, b2, xa, 0, bias);
          meta->rerun = false;
          npu.runlist("plain_" + c->key).add(npu.create_app(std::move(meta)), {c->x, ws->wp, c->y_plain});
        }
        cases.push_back(std::move(c));
        continue;
      }
      c->planned = std::format("{}.{}:g{}", planned.img->name, planned.split->name, planned.group);
      double least = 0;
      struct Cand {
        int image, split, group;
        double cost;
        int wbufs = 0, ybufs = 0; // 0: plan() takes the most that fit
      };
      std::vector<Cand> cand;
      const bool allow_wbcast = std::getenv("MM_WBCAST") && std::atoi(std::getenv("MM_WBCAST")) != 0;
      for (int i = 0; i < (int)std::size(mm::kImages); ++i) {
        if (mm::kImages[i].w_bcast && only_image.empty() && !allow_wbcast) continue;
        for (int si = 0; si < mm::kImages[i].split_count; ++si)
          for (int g : {1, 2, 4, 6, 8, 12, 16, 24, 32})
            if (g <= mm::kImages[i].splits[si].group_max) {
              try {
                const mm::Plan p = mm::plan(K, L, N, v.act, bias, i, g, 0, s.glu, si);
                const double cost = mm::cost_us(*p.img, *p.split, g, L, p.panels, p.lay.k_pad, p.pool, v.act, p.y_bufs);
                cand.push_back({i, si, g, cost});
                least = least == 0 ? cost : std::min(least, cost);
              } catch (const std::invalid_argument &) {
              }
            }
      }
      const int planned_i = (int)(planned.img - mm::kImages), planned_s = (int)(planned.split - planned.img->splits);
      auto is_planned = [&](const Cand &c) { return c.image == planned_i && c.split == planned_s && c.group == planned.group; };
      if (!ab && !all_images && only_image.empty()) cand = {{planned_i, planned_s, planned.group, 0}};
      if (only_group) cand.erase(std::remove_if(cand.begin(), cand.end(), [&](const Cand &cd) { return cd.group != only_group; }), cand.end());
      if (only_group && cand.empty()) continue;
      if (!only_image.empty()) { // --only-image NAME (check): only this image, all its groups; a case it does not hold has no variant
        cand.erase(std::remove_if(cand.begin(), cand.end(), [&](const Cand &cd) { return only_image != mm::kImages[cd.image].name; }), cand.end());
        if (cand.empty()) continue;
      }
      std::stable_sort(cand.begin(), cand.end(), [&](auto &a, auto &b) { return is_planned(a) > is_planned(b); });
      if (!ab && (wbufs_arg != "auto" || ybufs_arg != "auto")) { // the W and y buffers are numbers of the call: each count that fits, or the one given
        std::vector<Cand> with_w;
        auto counts = [](const std::string &a, int lo, int hi) {
          std::vector<int> v;
          if (a == "auto") v = {0};
          else if (a == "both") for (int n = lo; n <= hi; ++n) v.push_back(n);
          else v = {std::stoi(a)};
          return v;
        };
        for (const Cand &cd : cand)
          for (int w : counts(wbufs_arg, mm::W_BUFS_MIN, mm::W_BUFS_MAX))
            for (int y : counts(ybufs_arg, 1, mm::Y_BUFS_MAX)) {
              try {
                mm::plan(K, L, N, v.act, bias, cd.image, cd.group, w, s.glu, cd.split, y);
                with_w.push_back({cd.image, cd.split, cd.group, cd.cost, w, y});
              } catch (const std::invalid_argument &) {
              }
            }
        cand = with_w;
      }
      for (const Cand &cd : cand) {
        if (ab && !is_planned(cd) && cd.cost > prune * least) continue; // check: all feasible images with --all-images 1
        for (int xb = 1; xb <= 2; ++xb) {
          if ((xb == 1 && xbufs_arg == "2") || (xb == 2 && xbufs_arg == "1")) continue;
          if (xb == 2 && mm::plan(K, L, N, v.act, bias, cd.image, cd.group, cd.wbufs, s.glu, cd.split, cd.ybufs, 2).x_bufs != 2) continue;
          Variant var;
          var.tag = std::format("{}.{}:g{}", mm::kImages[cd.image].name, mm::kImages[cd.image].splits[cd.split].name, cd.group) +
                    (cd.wbufs ? std::format(":w{}", cd.wbufs) : "") + (cd.ybufs ? std::format(":y{}", cd.ybufs) : "") + (xb == 2 ? ":x2" : "");
          var.image = cd.image, var.program = mm::kImages[cd.image].name;
          add_variant(var, std::make_unique<mm::metadata>(K, L, N, v.act, b0, b1, b2, xa, ya, bias, cd.image, cd.group, cd.wbufs, s.glu, cd.split,
                                                          cd.ybufs, xb),
                      ws->wp);
        }
      }
      if (s.glu && !ab) { // the bf16 gate | up of the same x and W (the plain op, no activation): the reference of the activation of the kernel
        c->y_plain = xrt::ext::bo{device, (size_t)(L + kGuardRows) * N_pad * 2};
        auto meta = std::make_unique<mm::metadata>(K, L, N, Act::none, b0, b1, b2, xa, 0, bias);
        meta->rerun = false;
        npu.runlist("plain_" + c->key).add(npu.create_app(std::move(meta)), {c->x, ws->wp, c->y_plain});
      }
#ifdef MM_AB
      if (with_static && ws->has_static && (!s.glu || v.act == Act::silu)) { // the static GLU programs do silu only
        const bool lay = mm_xr::layout_bias(K, bias);
        long st_least = 0;
        std::vector<const mm_xr::Program *> sc;
        for (const mm_xr::Program &q : mm_xr::kPrograms)
          if (q.k == K && (bool)q.glu == s.glu && q.bias == (int)lay && q.group <= N_pad / 64) sc.push_back(&q);
        for (const mm_xr::Program *q : sc) st_least = st_least == 0 ? static_cost(*q, L, N_pad / 64) : std::min(st_least, static_cost(*q, L, N_pad / 64));
        if (!ab && !sc.empty() && !all_static) { // check: the program that mm_xr::plan takes (--all-static 1: every program of the shape)
          const mm_xr::Plan sp = mm_xr::plan(K, L, N_pad, to_xr(v.act, s.glu), bias);
          sc = {sp.prog};
        }
        for (const mm_xr::Program *q : sc) {
          if (ab && static_cost(*q, L, N_pad / 64) > prune * st_least) continue;
          Variant var;
          var.tag = q->name, var.program = q->name, var.is_static = true;
          add_variant(var, std::make_unique<StaticMeta>(*q, L, N_pad, v.act, b0, b1, b2, xa, ya), ws->wp_st);
        }
      }
#endif
      cases.push_back(std::move(c));
    }
  };

  for (const Shape &s : table) {
    if (!want.empty() && std::find(want.begin(), want.end(), s.name) == want.end()) continue;
    if (want.empty() && !custom_names.empty() && &s < table.data() + kShapes.size()) continue; // --cases only: just those
    const bool strided = std::find(strided_names.begin(), strided_names.end(), s.name) != strided_names.end();
    if (with_def) add_cases(s, Var{"def", s.act, s.bias, strided, {}}, ints(lens));
    if (extras && !ab && custom_names.empty())
      for (const auto &[name, v] : kExtras)
        if (std::string(name) == s.name) add_cases(s, v, !extras_lens.empty() ? ints(extras_lens) : v.lens.empty() ? ints(lens) : v.lens);
  }
  // The mixed runlists (check): a runlist for each image, with the cases that plan() sends to it (and, with --mixed-group all, one with
  // every case: a chain of different images). The shape (K, bias, activation) changes at each call. NOTE: a runlist (a chain) with 4 or
  // more different programs can hang on the NPU with the static programs too (logs/s2_mix4.log): the default is one image a runlist.
  std::vector<std::pair<std::string, std::vector<Case *>>> mixed;
  if (!ab && with_mixed) {
    std::map<std::string, std::vector<Case *>> by_group;
    for (auto &c : cases) {
      const int mi = mixed_idx == 99 ? 0 : mixed_idx;
      if ((int)c->variants.size() <= mi) continue; // --mixed-variant 1: the static program of each case that has one
      by_group[mixed_all ? "all" : c->variants[mi].program].push_back(c.get());
    }
    for (auto &[group, list] : by_group) {
      std::map<std::string, std::vector<Case *>> by_shape;
      std::vector<std::string> order;
      for (Case *c : list) {
        const std::string k = std::format("{}_{}", c->s->name, c->v.tag);
        if (!by_shape.count(k)) order.push_back(k);
        by_shape[k].push_back(c);
      }
      std::vector<Case *> ordered;
      for (size_t i = 0;; ++i) {
        bool any = false;
        for (const std::string &k : order)
          if (i < by_shape[k].size()) ordered.push_back(by_shape[k][i]), any = true;
        if (!any) break;
      }
      // a long heterogeneous mixed list can hang (an old open fault, NOTES.md section 6): the GLU list is short (--mixed-max, default 12)
      if (group == "mm_glu" && ordered.size() > (size_t)(mixed_max ? mixed_max : 12)) ordered.resize(mixed_max ? mixed_max : 12);
      const std::string name = "mixed_" + group;
      // --mixed-variant 99 (with --only-image and --wbufs both): the variant (the W buffers) changes at each call and from round to round
      for (int r = 0; r < 3; ++r)
        for (size_t pos = 0; pos < ordered.size(); ++pos) {
          const int flat = r * (int)ordered.size() + (int)pos;
          if (mixed_range.size() == 2 && (flat < mixed_range[0] || flat > mixed_range[1])) continue;
          Case *c = ordered[pos];
          const size_t vi = mixed_idx == 99 ? (pos + r) % c->variants.size() : (size_t)mixed_idx;
          npu.runlist(name).add(*c->variants[vi].app, {c->x, mixed_idx && mixed_idx != 99 && c->variants[vi].is_static ? c->w->wp_st : c->w->wp, c->y});
        }
      if (mixed_range.size() == 2 && (int)ordered.size() * 3 <= mixed_range[0]) continue; // no call in the range
      mixed.push_back({name, ordered});
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms; %zu cases\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms(), cases.size());
  std::fflush(stdout);

  auto poison = [](xrt::bo &y) {
    std::memset(y.map<char *>(), 0xff, y.size());
    y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  // one run of a runlist into poisoned y (us per call); a failed run stops the test
  auto run = [&](const std::string &list, Case &c) {
    poison(c.y);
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
  auto guard_gap = [&](Case &c, size_t &guard, size_t &gap) {
    const uint16_t *ys = c.y.map<uint16_t *>();
    for (size_t i = (size_t)c.L * c.ys; i < (size_t)(c.L + kGuardRows) * c.ys; ++i) guard += ys[i] != 0xffff;
    if (c.ys > c.width)
      for (int t = 0; t < c.L; ++t)
        for (int j = c.width; j < c.ys; ++j) gap += ys[(size_t)t * c.ys + j] != 0xffff;
  };
  auto act_name = [](Act a) { return a == Act::gelu ? "GELU" : "none"; };

  if (ab) {
    for (int r = 0; r < rounds; ++r)
      for (auto &cp : cases) {
        Case &c = *cp;
        std::vector<uint16_t> first;
        for (size_t vi = 0; vi < c.variants.size(); ++vi) {
          Variant &v = c.variants[vi];
          run("many_" + v.list, c); // untimed (the cold call of the runlist is in it)
          const uint16_t *ys = c.y.map<uint16_t *>();
          std::vector<uint16_t> got(ys, ys + (size_t)c.L * c.ys);
          if (vi == 0 && r == 0) c.cold_hash = hash_y(ys, c.L, c.width, c.ys);
          v.same = v.same && hash_y(ys, c.L, c.width, c.ys) == c.cold_hash;
          std::vector<double> t;
          for (int i = 0; i < iters; ++i) t.push_back(run("many_" + v.list, c));
          std::sort(t.begin(), t.end());
          v.round_us.push_back(t[t.size() / 2]);
          v.min_us = std::min(v.min_us, t.front());
        }
      }
    for (auto &cp : cases) {
      Case &c = *cp;
      for (Variant &v : c.variants) {
        std::vector<double> r = v.round_us;
        std::sort(r.begin(), r.end());
        std::printf("AB|%s|%s|%d|%d|%d|%d|%s|%s|%s|%s|%.2f|%.2f|%d\n", c.s->name, c.v.tag, c.L, c.N, c.K, (int)c.v.bias, act_name(c.v.act),
                    c.planned.c_str(), v.tag.c_str(), v.is_static ? "static" : "dyn", r[r.size() / 2], v.min_us, (int)v.same);
      }
    }
    std::printf("AB_DONE\n");
    return 0;
  }

  int fails = 0, passes = 0;
  size_t n_static = 0, n_vs_first = 0;
  if (mixed_only) { // only the mixed runlists: the first pass is the reference of the others
    for (auto &[name, list] : mixed) {
      std::printf("chain %s:", name.c_str());
      for (Case *c : list) std::printf(" %s/%s/L%d/%s", c->s->name, c->v.tag, c->L, c->variants[mixed_idx == 99 ? 0 : mixed_idx].program);
      std::printf("\n");
      std::fflush(stdout);
      for (Case *c : list) poison(c->y);
      npu.runlist(name).run_ms();
      for (Case *c : list) {
        c->y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        c->cold_hash = hash_y(c->y.map<uint16_t *>(), c->L, c->width, c->ys);
      }
    }
  }
  for (auto &cp : cases) {
    if (mixed_only) break;
    Case &c = *cp;
    const int K = c.K, N = c.N, L = c.L, width = c.width;
    const bool bias = c.v.bias;
    std::vector<int> rows;
    for (int t = 0; t < L; ++t)
      if (t < 24 || t >= L - 8 || t % 13 == 0) rows.push_back(t);
    const size_t R = rows.size();
    // the CPU reference: fp32 sums of the bf16 products (+ bias), then the activation
    // GLU: the activation of the gate, bf16 gate and up as the kernel rounds them: h = bf16(bf16(act(bf16 g)) bf16 u)
    auto gate_act = [&](float g) -> float {
      return c.v.act == Act::silu   ? (float)(g / (1.0 + std::exp(-(double)g)))
             : c.v.act == Act::gelu ? (float)(0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))))
                                    : g;
    };
    auto glu_h = [&](float g, float u) { return bf(tobf(bf(tobf(gate_act(bf(tobf(g))))) * bf(tobf(u)))); };
    std::vector<float> want_y(R * width, 0.0f), sum(c.glu ? R * N : 0);
    const uint16_t *xh = c.x.map<uint16_t *>();
#pragma omp parallel for num_threads(8) schedule(dynamic, 4)
    for (size_t i = 0; i < R; ++i) {
      std::vector<float> xf(K);
      for (int k = 0; k < K; ++k) xf[k] = bf(xh[(size_t)rows[i] * c.xs + k]);
      for (int r = 0; r < N; ++r) {
        const float *wr = c.w->W.data() + (size_t)r * K;
        double acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int k = 0; k < K; ++k) acc += (double)xf[k] * wr[k];
        const float t = (float)(acc + (bias ? bf(c.w->bias_v[r]) : 0.0f));
        if (c.glu) sum[i * N + r] = t;
        else want_y[i * width + r] = c.v.act == Act::gelu ? (float)(0.5 * t * (1 + std::tanh(0.7978845608028654 * (t + 0.044715 * t * t * t)))) : t;
      }
    }
    if (c.glu) // panel p: gate rows 64 p .. 64 p + 31, up rows 64 p + 32 .. 64 p + 63
      for (size_t i = 0; i < R; ++i)
        for (int j = 0; j < width; ++j) want_y[i * width + j] = glu_h(sum[i * N + 64 * (j / 32) + j % 32], sum[i * N + 64 * (j / 32) + 32 + j % 32]);
    const int ncols = c.glu ? width : N; // the columns that count (the plain call: not the padded rows of W)
    // GLU: the gate | up of the plain call (the same leaf, the same bf16 values), then the activation on the CPU: only the sigmoid / polynomial of the kernel differs
    std::vector<float> want_plain;
    if (c.glu) {
      std::memset(c.y_plain.map<char *>(), 0xff, c.y_plain.size());
      c.y_plain.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      try {
        npu.runlist("plain_" + c.key).run_ms();
      } catch (const std::exception &e) {
        std::printf("plain_%s: the run failed (%s)\n", c.key.c_str(), e.what());
        std::exit(1);
      }
      c.y_plain.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const uint16_t *gp = c.y_plain.map<uint16_t *>();
      want_plain.resize(R * width);
      for (size_t i = 0; i < R; ++i)
        for (int j = 0; j < width; ++j) {
          const uint16_t *pr = gp + (size_t)rows[i] * c.N_pad + 64 * (j / 32) + j % 32;
          want_plain[i * width + j] = glu_h(bf(pr[0]), bf(pr[32]));
        }
    }
    std::vector<uint16_t> dyn_y; // the whole y of the first variant (the planned image)
    for (size_t vi = 0; vi < c.variants.size(); ++vi) {
      Variant &v = c.variants[vi];
      size_t guard = 0, gap = 0, nan = 0, differ = 0;
      bool same = true;
      run("one_" + v.list, c);
      guard_gap(c, guard, gap);
      const uint16_t *ys = c.y.map<uint16_t *>();
      const uint64_t cold = hash_y(ys, L, width, c.ys);
      std::vector<uint16_t> whole((size_t)L * width);
      for (int t = 0; t < L; ++t) std::memcpy(&whole[(size_t)t * width], ys + (size_t)t * c.ys, (size_t)width * 2);
      std::vector<uint16_t> got(R * width);
      for (size_t i = 0; i < R; ++i) std::memcpy(&got[i * width], ys + (size_t)rows[i] * c.ys, (size_t)width * 2);
      if (vi == 0) {
        dyn_y = whole;
        c.cold_hash = cold;
      } else {
        for (size_t i = 0; i < whole.size(); ++i) differ += whole[i] != dyn_y[i];
        ++(v.is_static ? n_static : n_vs_first);
      }
      run("many_" + v.list, c); // the runlist untimed: y equals the cold y
      guard_gap(c, guard, gap);
      same = same && hash_y(c.y.map<uint16_t *>(), L, width, c.ys) == cold;
      std::vector<double> t;
      for (int i = 0; i < iters; ++i) {
        t.push_back(run("many_" + v.list, c));
        same = same && hash_y(c.y.map<uint16_t *>(), L, width, c.ys) == cold;
        guard_gap(c, guard, gap);
      }
      std::sort(t.begin(), t.end());
      const double us = t[t.size() / 2];
      double dot = 0, ng = 0, nr = 0, num = 0, floor_num = 0;
      double num_plain = 0, den_plain = 0;
      for (size_t i = 0; i < R; ++i)
        for (int j = 0; j < ncols; ++j) {
          const double g = bf(got[i * width + j]), f = want_y[i * width + j], q = bf(tobf(want_y[i * width + j]));
          nan += !std::isfinite(g);
          dot += g * f, ng += g * g, nr += f * f, num += (g - f) * (g - f), floor_num += (q - f) * (q - f);
          if (c.glu) num_plain += (g - want_plain[i * width + j]) * (g - want_plain[i * width + j]), den_plain += (double)want_plain[i * width + j] * want_plain[i * width + j];
        }
      const double rel_plain = c.glu ? std::sqrt(num_plain / den_plain) : 0.0;
      const double cosine = dot / std::sqrt(ng * nr), rel = std::sqrt(num / nr), fl = std::sqrt(floor_num / nr);
      const double excess = std::sqrt(std::max(0.0, rel * rel - fl * fl));
      // the bf16 floor alone gives cos 1 - floor^2 / 2 (0.9999983 for v_qkv, L 1): the bound is the least of 0.9999985 and the floor's cosine - 1e-7
      const double cos_min = std::min(c.v.act == Act::gelu ? 0.99999 : 0.9999985, 1 - fl * fl / 2 - 1e-7);
      if (std::getenv("MM_DEBUG") && cosine < cos_min) {
        for (size_t i = 0; i < 2; ++i) {
          for (int pnl = 0; pnl < std::min(N / 64, 40); ++pnl) {
            double e = 0, n2 = 0;
            for (int j = pnl * 64; j < pnl * 64 + 64; ++j) e += std::pow(bf(got[i * width + j]) - want_y[i * width + j], 2), n2 += std::pow(want_y[i * width + j], 2);
            std::printf("  row %d panel %d rel %.3e\n", rows[i], pnl, std::sqrt(e / n2));
          }
        }
        for (size_t i = 0; i < 0; ++i) {
          double e = 0, n2 = 0;
          for (int j = 0; j < N; ++j) e += std::pow(bf(got[i * width + j]) - want_y[i * width + j], 2), n2 += std::pow(want_y[i * width + j], 2);
          std::printf("  row %d rel %.3e first got %.4f want %.4f\n", rows[i], std::sqrt(e / n2), bf(got[i * width]), want_y[i * width]);
        }
      }
      // GLU: the same acceptance as the static GLU test (the reference has the roundings of g and u: its floor is in rel): rel <= 2e-3 against the CPU
      // and against the CPU activation of the plain gate | up, cosine >= 0.99999; act none: h = bf16(g u) is exact, so rel_plain must be 0
      const bool num_ok = c.glu ? (rel <= 2e-3 && rel_plain <= 2e-3 && cosine >= 0.99999 && (c.v.act != Act::none || rel_plain == 0.0))
                                : (cosine >= cos_min && excess <= 1e-3);
      const bool ok = num_ok && !nan && same && !guard && !gap && differ == 0;
      fails += !ok, passes += ok;
      const std::string plain = c.glu ? std::format(" (vs plain gate|up: rel {:.2e})", rel_plain) : "";
      std::printf("%-9s %-9s %-7s L %5d N %4d K %5d %-4s%-5s cos %.7f rel %.2e floor %.2e excess %.2e past L %zu gap %zu %s%s %s %8.1f us%s\n",
                  c.s->name, c.v.tag, v.tag.c_str(), L, N, K, c.glu ? (c.v.act == Act::silu ? "GLU-silu" : c.v.act == Act::gelu ? "GLU-gelu" : "GLU-none") : act_name(c.v.act), bias ? "+bias" : "", cosine, rel, fl, excess, guard, gap,
                  same ? "same" : "DIFF", vi ? std::format(" vs dyn differ {}", differ).c_str() : "", ok ? "PASS" : "FAIL", us, plain.c_str());
      std::fflush(stdout);
    }
  }
  if (packs_checked) std::printf("pack_glu_rows == pack_rows (panel-ordered rows) for %d GLU weight sets\n", packs_checked);
  std::printf("%d of %zu runs PASS (%zu static programs and %zu more images, each bit for bit against the first image of its case)\n", passes,
              (size_t)(passes + fails), n_static, n_vs_first);
  // the mixed runlists: ONE process, the shape changes at each call; every y equals its cold y
  for (auto &[name, list] : mixed)
    for (int pass = 0; pass < 3; ++pass) {
      for (Case *c : list) poison(c->y);
      const double ms = npu.runlist(name).run_ms();
      size_t bad = 0;
      for (Case *c : list) {
        c->y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        bad += hash_y(c->y.map<uint16_t *>(), c->L, c->width, c->ys) != c->cold_hash;
      }
      std::printf("%s (%zu calls, %zu cases x 3 rounds, the shape changes at each call): %.2f us/call, %zu cases differ from their cold y  %s\n",
                  name.c_str(), npu.runlist(name).size(), list.size(), ms * 1000 / npu.runlist(name).size(), bad, bad ? "FAIL" : "PASS");
      fails += bad != 0;
    }
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
