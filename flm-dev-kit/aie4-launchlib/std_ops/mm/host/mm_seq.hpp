//===- mm_seq.hpp - the runtime sequence of the op mm (M, K, N, bias and activation are numbers of the call) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = act(x[L x K] W^T + b), bf16, on all 12 cores (iron/mm_design.py: the x block is resident in the mem tile of each
// column, W goes through once a segment). One image serves every K up to its k_cap, with or without a bias, with act none
// or GELU: this header makes the whole sequence of a call (the mem tile BD words that depend on K, the shim BDs, the RTP words
// of the cores). Buffers:
//
//   x   [L][K] bf16 (K even, no padding), rows x_stride bf16 apart (default K): exactly L rows are read
//   wb  pack_weights (or pack_rows, pack_from_dequant): [head block: HEAD_ROWS x HEAD_LEN bf16][N / 64 panels][STEPS steps]
//       [64 n][32 k] bf16. With a bias, step 0 is the bias step (the bias in k 0). The k order of the steps is HEAD_LEN (- 32
//       with a bias) zeros, then the K of W. K_PAD' = K up to a multiple of K_PAD (the config): STEPS = bias + K_PAD' / 32.
//       weight_bytes(K, N, bias)
//   y   [L][N] bf16, rows y_stride bf16 apart (default the width): exactly L rows are written
//
// Granules (config.toml): K is padded to K_PAD by zeros that come from the head block (x is not copied); N is rounded up to
// N_PAD (W has zero rows past N, y has the rounded width, at least 4 panels); L is not rounded (a segment with fewer rows
// than the block fills it with its rows again, the same y bytes go to the same place again).
// L goes in segments of SEG_ROWS rows (the x block of the image). N goes in y groups of `group` panels (64 n each); the
// columns take thirds of the groups; when N / 64 is not a multiple of the group the last group starts early.
// GLU (`glu` of plan / metadata, or glu_metadata): the image mm_glu, y = act(gate) up, [L][N / 2]; a panel is 32 gate rows over 32 up rows (pack_glu_rows).
// plan() picks the image, its split (passes and W parts) and the y group (pure): the least cost_us (a fitted model of segments x panels of the
// busiest column) among the ones whose buffers fit the mem tile for K. Then the W buffers (3 when they fit, else 2) and the y buffers (2 when
// they fit, else 1). The mem tile is one buffer [y group buffers | x block | W buffers] (arena()): the sequence writes every BD word that
// depends on the call.
// A K above every resident image (K_PAD' > X_K, k_streamed()) goes to the streamed-K image mm_k / mm_glu_k (namespace mm_k below,
// iron/mm_k_design.py): plan(), emit(), weight_bytes() and the packs choose it by K only, so the caller has one pack for each K.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mm_t8_params.hpp"
#include "mm_h6_params.hpp"
#include "mm_params.hpp"
#include "mm_glu_params.hpp"
#include "mm_k_params.hpp"
#include "mm_glu_k_params.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mm {

using npu_utils::dma_dir;

/// The activation of a call (the RTP word of the cores). silu: only the GLU image computes it (h = silu(gate) up); plan() refuses it without `glu`.
/// With `glu`: none is h = gate up.
/// The codes come from the params header (iron/mm_design.py takes them from common/act_codes.py, as mvm does).
enum class Act : int { none = mm_img::ACT_NONE, gelu = mm_img::ACT_GELU, silu = mm_img::ACT_SILU };
#define MM_SAME_ACT(P) static_assert(P::ACT_NONE == mm_img::ACT_NONE && P::ACT_GELU == mm_img::ACT_GELU && P::ACT_SILU == mm_img::ACT_SILU)
MM_SAME_ACT(mm_t8); MM_SAME_ACT(mm_h6); MM_SAME_ACT(mm_glu);
#undef MM_SAME_ACT
// every resident image holds the same largest K, so k_streamed() is the same for the plain and the GLU op
static_assert(mm_t8::STEPS_MAX == mm_img::STEPS_MAX && mm_h6::STEPS_MAX == mm_img::STEPS_MAX && mm_glu::STEPS_MAX == mm_img::STEPS_MAX);

/// A split of an image: the passes (L tiles a core does against one W piece) and the parts (W pieces of a panel: 1 or 2). The y group of a
/// call is at most `group_max`; the cost model has its numbers for each group (index (group - 4) / 2: 4, 6, 8).
struct Split {
  const char *name;
  int passes, parts, group_max;
  float cost_fixed_us[3], cost_panel_ns[3], cost_k_ns[3], cost_row_ns[3];
};
/// An image: the numbers of its params header as one record.
struct Image {
  int rows, group_max, tokens, k_cap; // k_cap: the largest K of the image (X_K of the config): (STEPS_MAX - 1) x K_INNER
  int glu, n_out, y_tile_words;       // GLU image (y half as wide), y columns of a panel (64, GLU: 32), int32 of a y tile
  int passes_max, y_words_max;        // above 1: the pass dimensions of the replay and y BDs; y buffer 1 starts at y_words_max
  int split_count;
  Split splits[3];
  const char *name, *rtp_name, *go_name, *wfree_name, *wready_name, *yfree_name, *yfull_name;
};
#define MM_SPLIT(P, I)                                                                                                     \
  Split {                                                                                                                  \
    P::SPLIT##I##_NAME, P::SPLIT##I##_PASSES, P::SPLIT##I##_PARTS, P::SPLIT##I##_GROUP_MAX,                                \
        {P::SPLIT##I##_COST_FIXED_US_4, P::SPLIT##I##_COST_FIXED_US_6, P::SPLIT##I##_COST_FIXED_US_8},                     \
        {P::SPLIT##I##_COST_PANEL_NS_4, P::SPLIT##I##_COST_PANEL_NS_6, P::SPLIT##I##_COST_PANEL_NS_8},                     \
        {P::SPLIT##I##_COST_K_NS_4, P::SPLIT##I##_COST_K_NS_6, P::SPLIT##I##_COST_K_NS_8},                                 \
        {P::SPLIT##I##_COST_ROW_NS_4, P::SPLIT##I##_COST_ROW_NS_6, P::SPLIT##I##_COST_ROW_NS_8}                            \
  }
#define MM_IMAGE(P)                                                                                                        \
  Image {                                                                                                                  \
    P::ROWS, P::GROUP_MAX, P::TOKENS, (P::STEPS_MAX - 1) * P::K_INNER, P::GLU, P::N_OUT, P::Y_TILE_WORDS, P::PASSES_MAX,   \
        P::Y_WORDS_MAX, P::SPLIT_COUNT,                                                                                    \
        {MM_SPLIT(P, 0), MM_SPLIT(P, 1), MM_SPLIT(P, 2)}, P::PROGRAM, P::RTP_BUF_NAME, P::GO_LOCK_NAME, P::MT_WFREE_NAME,  \
        P::MT_WREADY_NAME, P::MT_YFREE_NAME, P::MT_YFULL_NAME                                                              \
  }
// The images of the product (iron/mm_design.py PROGRAMS), in the order of a tie of plan().
inline const Image kImages[] = {MM_IMAGE(mm_t8), MM_IMAGE(mm_h6), MM_IMAGE(mm_img), MM_IMAGE(mm_glu)};
#undef MM_IMAGE
#undef MM_SPLIT

// The numbers that every image has the same (the config and the design)
inline constexpr int COLS = mm_img::COLS, STEP_WORDS = mm_img::STEP_WORDS, N_TILE = mm_img::N_TILE, K_INNER = mm_img::K_INNER,
                     K_PAD = mm_img::K_PAD, N_PAD = mm_img::N_PAD, M_PAD = mm_img::M_PAD, MIN_STEPS = mm_img::MIN_STEPS,
                     HEAD_ROWS = mm_img::HEAD_ROWS, SLOTS = mm_img::SLOTS, RTP_ACT_BITS = mm_img::RTP_ACT_BITS,
                     RTP_IDX_PARAMS = mm_img::RTP_IDX_PARAMS, RTP_IDX_STEPS = mm_img::RTP_IDX_STEPS, MT_WRAP_MAX = mm_img::MT_WRAP_MAX,
                     SHIM_MM2S_X = mm_img::SHIM_MM2S_X, SHIM_MM2S_WA = mm_img::SHIM_MM2S_WA, SHIM_MM2S_WB = mm_img::SHIM_MM2S_WB,
                     SHIM_S2MM_OUT = mm_img::SHIM_S2MM_OUT, SHIM_BD_X = mm_img::SHIM_BD_X, SHIM_BD_HEAD = mm_img::SHIM_BD_HEAD,
                     SHIM_BD_WA = mm_img::SHIM_BD_WA, SHIM_BD_WB = mm_img::SHIM_BD_WB, SHIM_BD_OUT = mm_img::SHIM_BD_OUT,
                     MT_S2MM_X = mm_img::MT_S2MM_X, MT_S2MM_WA = mm_img::MT_S2MM_WA, MT_S2MM_WB = mm_img::MT_S2MM_WB,
                     MT_MM2S_X0 = mm_img::MT_MM2S_X0, MT_MM2S_W = mm_img::MT_MM2S_W, MT_MM2S_Y = mm_img::MT_MM2S_Y,
                     MT_S2MM_Y0 = mm_img::MT_S2MM_Y0, RTP_TILES_BITS = mm_img::RTP_TILES_BITS, W_BUFS_MIN = mm_img::W_BUFS_MIN,
                     W_BUFS_MAX = mm_img::W_BUFS_MAX, Y_BUFS_MAX = mm_img::Y_BUFS_MAX, GROUP_MIN = mm_img::GROUP_MIN;
inline constexpr uint32_t MT_WORDS = mm_img::MT_BYTES / 4;
inline constexpr int MEM_ROW = 1;
inline constexpr uint32_t kSpreadRows = 32, kSpreadTurns = 16; // a segment with fewer rows spreads the copies of its y rows

// ------------------------------------------------------------------ the shape of a call
/// The K of a call: the real K, the bias step, K padded to K_PAD, the head columns of a row of the x block and the MMAC steps.
struct Layout {
  int k, bias, k_pad, head_len, steps;
  int xp, pw; // a row of x as xp blocks of pw words: each at most MT_WRAP_MAX (a 12-bit wrap of a mem tile or shim BD)
  int head_words() const { return head_len / 2; }
  int x_words() const { return k / 2; }
};

inline int round_up(int v, int granule) { return (v + granule - 1) / granule * granule; }

/// K (even, > 0) and the bias -> the layout. The pad: K up to K_PAD, and at least MIN_STEPS steps with the bias step.
inline Layout layout(int k, bool bias) {
  if (k <= 0 || k % 2) throw std::invalid_argument(std::format("mm: K {} must be even and positive", k));
  Layout l;
  l.k = k, l.bias = bias;
  l.k_pad = std::max(round_up(k, K_PAD), K_INNER * (MIN_STEPS - (bias ? 1 : 0)));
  l.head_len = K_INNER * (bias ? 1 : 0) + l.k_pad - k;
  l.steps = (l.head_len + k) / K_INNER;
  for (l.xp = 1; l.xp <= k / 2 && (k / 2 % l.xp || k / 2 / l.xp > MT_WRAP_MAX); ++l.xp) {} // the design does the same
  l.pw = k / 2 / l.xp;
  return l;
}

// ------------------------------------------------------------------ mem tile register map (AIE4 register database)
// BD i of S2MM n: 0x8000 + 0x300 n + 0x30 i (n 0..3), 0x48000 + 0x300 (n - 4) + 0x30 i (n 4..7); of MM2S n: 0x8C00 + 0x300 n +
// 0x30 i (n 0..4), 0x48C00 + 0x300 (n - 5) + 0x30 i (n 5..9). Word 0: base address [23:0] (words; the local memory starts at word
// 0x800000). Word 1: Lock_Acq_Value [31:25] (-n: >= n), Buffer_Length [22:0]. Word 3: D1 step. Word 4: D2 step. Word 9: D1 wrap
// [30:19], D0 wrap [16:5]. Word 10: Next_BD [30:27], Use_Next_BD [26], D2 wrap [25:14]. Ctrl: S2MM n 0x9E00 + 8 n (n 0..3),
// 0x49E00 + 8 (n - 4); MM2S n 0x9E60 + 8 n (n 0..4), 0x49E60 + 8 (n - 5); Reset = bit 1; Start_Queue = Ctrl + 4: Start_BD_ID
// [3:0], Repeat_Count [27:16].
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
/// Word 1 of a BD: acquire "greater or equal n" (7 bits, -n) and the length (words).
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }
inline constexpr uint32_t kLocalBase = 0x800000; // word 0 of a BD of the first buffer of the mem tile (the x block)

/// One op of a column's mem tile: mask 0 = write the word, else mask write; mask kLockFree / kLockReady: set the value of the
/// lock `free` / `ready` of W buffer `offset`, kLockYFree / kLockYFull: of y group buffer `offset` (by name).
struct Wr {
  uint32_t offset, value, mask;
};
inline constexpr uint32_t kLockFree = 0xF0000001u, kLockReady = 0xF0000002u, kLockYFree = 0xF0000003u, kLockYFull = 0xF0000004u;

/// The mem tile of a call: [y group buffers | x block | W buffers] (int32 offsets in the buffer). y buffer 0 is at 0, y buffer 1 at
/// Y_WORDS_MAX (static bases); x follows the last y buffer of the call, the W buffers (steps_a steps each) follow the x block.
struct Arena {
  uint32_t steps_a, steps_b, pitch, seg, y_words, x_at, w_words;
  uint32_t w_at(int j) const { return x_at + seg * pitch + (uint32_t)j * w_words; }
  bool fits(int w_bufs) const { return w_at(w_bufs) <= MT_WORDS; }
};
inline Arena arena(const Image &q, const Split &s, const Layout &lay, int group, int y_bufs) {
  Arena a;
  const uint32_t steps = (uint32_t)lay.steps;
  a.steps_a = s.parts == 1 ? steps : (steps + 1) / 2;
  a.steps_b = s.parts == 1 ? steps : steps - a.steps_a;
  a.pitch = steps * (K_INNER / 2);
  a.seg = 64u * (uint32_t)(q.rows * s.passes);
  a.y_words = a.seg * (uint32_t)group * (uint32_t)(q.n_out / 2);
  a.x_at = y_bufs == 2 ? (uint32_t)q.y_words_max + a.y_words : a.y_words;
  a.w_words = a.steps_a * STEP_WORDS;
  return a;
}

/// The ops of a call on the mem tile of a column, in order: the channel resets (assert, then release), the lock values, the BD
/// words that depend on the call, the task pushes. The channels are rings that never end (a BD of a running channel cannot be
/// written). rows_in / rows_out: the rows of the x block / of y of a call of one short segment (0: the full block).
inline std::vector<Wr> mem_tile_writes(const Image &q, const Split &s, const Layout &lay, int group, int rows_in, int rows_out, int w_bufs, int y_bufs) {
  const Arena a = arena(q, s, lay, group, y_bufs);
  if (w_bufs < W_BUFS_MIN || w_bufs > W_BUFS_MAX || y_bufs < 1 || y_bufs > Y_BUFS_MAX || !a.fits(w_bufs))
    throw std::invalid_argument(std::format("mm: {} W buffers and {} y buffers do not fit", w_bufs, y_bufs));
  const uint32_t hw = (uint32_t)lay.head_words(), kw = (uint32_t)lay.x_words(), P = (uint32_t)s.passes, R = (uint32_t)q.rows;
  const uint32_t T = (uint32_t)q.y_tile_words, G = (uint32_t)group, half = (uint32_t)q.n_out / 2, pitch = a.pitch;
  const bool multi = q.passes_max > 1;
  const uint32_t seg = rows_in ? (uint32_t)rows_in : a.seg, lb = kLocalBase;
  // The (W buffer, first step, steps) of a turn: a BD of the replay rings (BD t has the locks of buffer t mod W_BUFS_MAX)
  struct Turn {
    int buf, first, steps;
  };
  std::vector<Turn> turns;
  if (s.parts == 1)
    for (int j = 0; j < w_bufs; ++j) turns.push_back({j, 0, (int)a.steps_a});
  else
    for (int t = 0; t < std::lcm(w_bufs, 2); ++t) turns.push_back({t % w_bufs, (t % 2) * (int)a.steps_a, (int)(t % 2 ? a.steps_b : a.steps_a)});
  std::vector<Wr> w;
  std::vector<uint32_t> ctrl = {mt_s2mm_ctrl(MT_S2MM_X), mt_s2mm_ctrl(MT_S2MM_WA), mt_s2mm_ctrl(MT_S2MM_WB)};
  for (int r = 0; r < q.rows; ++r) ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_X0 + r));
  ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_W));
  // the y channels too: their BDs are numbers of the call. The S2MM y channels of the cores go back to BD 0 with them.
  for (int r = 0; r < q.rows; ++r) ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_Y0 + r));
  ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_Y));
  for (uint32_t c : ctrl) w.push_back({c, 2, 2});
  for (uint32_t c : ctrl) w.push_back({c, 0, 2});
  // a BD that waits holds its free lock acquired: after the reset the rings restart at BD 0 and need the start values of the `free` locks
  for (int j = 0; j < W_BUFS_MAX; ++j) w.push_back({(uint32_t)j, (uint32_t)q.tokens, kLockFree});
  for (int j = 0; j < y_bufs; ++j) w.push_back({(uint32_t)j, R, kLockYFree});
  // x in: BD 0 the head columns (rows of hw words, a row apart), BD 1 the x rows (D0 a block of a row; 3 dimensions when the
  // row has more than MT_WRAP_MAX words). With no head the channel starts at BD 1 and BD 1 is a ring of its own.
  if (hw) {
    w.push_back({mt_s2mm_bd(MT_S2MM_X, 0), lb + a.x_at, 0});
    w.push_back({mt_s2mm_bd(MT_S2MM_X, 0) + 4, bd_w1(0, seg * hw), 0});
    w.push_back({mt_s2mm_bd(MT_S2MM_X, 0) + 12, pitch, 0});
    w.push_back({mt_s2mm_bd(MT_S2MM_X, 0) + 36, seg << 19 | hw << 5, 0});
  }
  const uint32_t xp = (uint32_t)lay.xp, pw = (uint32_t)lay.pw;
  const uint32_t x_bd = mt_s2mm_bd(MT_S2MM_X, 1), x_next = hw ? 0u : 1u;
  w.push_back({x_bd, lb + a.x_at + hw, 0});
  w.push_back({x_bd + 4, bd_w1(0, seg * kw), 0});
  if (xp == 1) {
    w.push_back({x_bd + 12, pitch, 0});
    w.push_back({x_bd + 16, 1, 0}); // the unused D2 step (as aiecc makes it)
    w.push_back({x_bd + 36, seg << 19 | pw << 5, 0});
    w.push_back({x_bd + 40, x_next << 27 | 1u << 26, 0});
  } else {
    w.push_back({x_bd + 12, pw, 0});
    w.push_back({x_bd + 16, pitch, 0});
    w.push_back({x_bd + 36, xp << 19 | pw << 5, 0});
    w.push_back({x_bd + 40, x_next << 27 | 1u << 26 | seg << 14, 0});
  }
  // W in: channel A fills the even pieces, B the odd ones; the ring of a channel has w_bufs / gcd(w_bufs, 2) BDs. BD i of channel
  // `side` has the buffer (2 i + side) mod W_BUFS_MAX (its locks are static).
  const int ring = w_bufs / std::gcd(w_bufs, 2);
  for (int side = 0; side < 2; ++side)
    for (int i = 0; i < ring; ++i) {
      const uint32_t at = mt_s2mm_bd(side ? MT_S2MM_WB : MT_S2MM_WA, i);
      w.push_back({at, lb + a.w_at((2 * i + side) % W_BUFS_MAX), 0});
      w.push_back({at + 4, bd_w1((uint32_t)q.tokens, (side ? a.steps_b : a.steps_a) * STEP_WORDS), 0});
      w.push_back({at + 40, (uint32_t)((i + 1) % ring) << 27 | 1u << 26, 0});
    }
  // W out (the piece P times) and x out to core r (its tile of each pass, from step `first`): a BD a turn
  for (size_t t = 0; t < turns.size(); ++t) {
    const uint32_t wo = mt_mm2s_bd(MT_MM2S_W, (int)t), next = (uint32_t)((t + 1) % turns.size()) << 27 | 1u << 26, st = (uint32_t)turns[t].steps;
    w.push_back({wo, lb + a.w_at(turns[t].buf), 0});
    w.push_back({wo + 4, bd_w1(1, P * st * STEP_WORDS), 0});
    if (multi) {
      w.push_back({wo + 36, st << 19 | (uint32_t)STEP_WORDS << 5, 0});
      if (P == 2) w.push_back({wo + 16, 0, 0}); // the pass dimension: step 0 (the same piece again)
    }
    w.push_back({wo + 40, next, 0});
    for (uint32_t r = 0; r < R; ++r) {
      const uint32_t at = mt_mm2s_bd(MT_MM2S_X0 + (int)r, (int)t);
      w.push_back({at, lb + a.x_at + r * 64u * pitch + (uint32_t)turns[t].first * (K_INNER / 2), 0});
      w.push_back({at + 4, bd_w1(1, P * st * 64 * (K_INNER / 2)), 0});
      w.push_back({at + 12, pitch, 0});
      if (P == 2) w.push_back({at + 20, R * 64u * pitch, 0}); // the pass dimension: the rows of the next ROWS tiles
      w.push_back({at + 40, next | st << 14, 0});
    }
  }
  // y in from core r: [pass][panel][ROWS tiles][T] (the bases are static); y out: the buffer row by row, the panels of a row in turn
  for (uint32_t r = 0; r < R; ++r)
    for (int j = 0; j < y_bufs; ++j) {
      const uint32_t at = mt_s2mm_bd(MT_S2MM_Y0 + (int)r, j);
      w.push_back({at + 4, bd_w1(1, G * P * T), 0});
      if (multi) {
        w.push_back({at + 36, P << 19 | T << 5, 0});
        if (P == 2) w.push_back({at + 12, G * R * T, 0});
      }
      if (j == 0) w.push_back({at + 40, (uint32_t)(y_bufs == 2) << 27 | 1u << 26 | (multi ? G << 14 : 0u), 0});
    }
  const uint32_t yrows = rows_out ? (uint32_t)rows_out : a.seg;
  for (int j = 0; j < y_bufs; ++j) {
    const uint32_t at = mt_mm2s_bd(MT_MM2S_Y, j);
    w.push_back({at + 4, bd_w1(R, yrows * G * half), 0});
    w.push_back({at + 36, G << 19 | half << 5, 0});
    if (P == 2) w.push_back({at + 20, G * R * T, 0});
    if (j == 0) w.push_back({at + 40, (uint32_t)(y_bufs == 2) << 27 | 1u << 26 | R * 64u << 14, 0});
  }
  for (uint32_t c : ctrl) w.push_back({c + 4, c == mt_s2mm_ctrl(MT_S2MM_X) && !hw ? 1u : 0u, 0});
  return w;
}

} // namespace mm

// ------------------------------------------------------------------ the streamed-K images mm_k, mm_glu_k (no K limit)
// K goes through the mem tile in P overlapping parts of C columns (parts()); the core adds the parts. Buffers:
//   x   [L][K] bf16 (K even, >= 32), rows x_stride bf16 apart (default K)
//   wb  mm_k::pack (pack_rows, pack_glu_rows): [head: 64 rows x 32 bf16, row r = (1, 0, ..)][N / 64 panels][P parts][S steps][64 n][32 k];
//       with a bias, step 0 of a part is the bias step (the bias in part 0, zeros after). mm_k::weight_bytes(K, N, bias)
//   y   [L][N] bf16 (GLU: [L][N / 2]), rows y_stride bf16 apart (default the width)
// mm::plan / mm::emit use it for K above X_K. test_mm_k calls it directly for any K (the A/B against the resident images).
namespace mm_k {

using mm::Act;
using mm::bd_w1;
using mm::kLocalBase;
using mm::mt_mm2s_bd;
using mm::mt_mm2s_ctrl;
using mm::mt_s2mm_bd;
using mm::mt_s2mm_ctrl;
using npu_utils::dma_dir;
namespace P0 = mm_k_img;

#define MMK_SAME(X) static_assert(mm_k_img::X == mm_glu_k_img::X)
MMK_SAME(ROWS); MMK_SAME(COLS); MMK_SAME(STEP_WORDS); MMK_SAME(HEAD_WORDS); MMK_SAME(SLOTS); MMK_SAME(MT_S2MM_X); MMK_SAME(MT_MM2S_X);
MMK_SAME(MT_S2MM_WA); MMK_SAME(MT_S2MM_WB); MMK_SAME(MT_S2MM_Y0); MMK_SAME(MT_MM2S_W0); MMK_SAME(MT_MM2S_Y); MMK_SAME(SHIM_BD_X);
MMK_SAME(SHIM_BD_HEAD); MMK_SAME(SHIM_BD_WA); MMK_SAME(SHIM_BD_WB); MMK_SAME(SHIM_BD_OUT); MMK_SAME(SHIM_MM2S_X); MMK_SAME(SHIM_MM2S_WA);
MMK_SAME(SHIM_MM2S_WB); MMK_SAME(SHIM_S2MM_OUT); MMK_SAME(RTP_ACT_BITS); MMK_SAME(RTP_TILES_BITS); MMK_SAME(MIN_STEPS);
#undef MMK_SAME
static_assert(P0::ACT_GELU == (int)Act::gelu && P0::ACT_SILU == (int)Act::silu);

inline constexpr int ROWS = P0::ROWS, COLS = P0::COLS, MEM_ROW = 1;
inline constexpr uint32_t SW = P0::STEP_WORDS;

/// The numbers that differ between the two images.
struct Image {
  const char *name;
  bool glu;
  int n_out, T, s_max, x_at;
};
inline constexpr Image kImages[] = {
    {mm_k_img::PROGRAM, false, mm_k_img::N_OUT, mm_k_img::Y_TILE_WORDS, mm_k_img::S_MAX, mm_k_img::X_AT},
    {mm_glu_k_img::PROGRAM, true, mm_glu_k_img::N_OUT, mm_glu_k_img::Y_TILE_WORDS, mm_glu_k_img::S_MAX, mm_glu_k_img::X_AT}};

/// The steps limit of a part in both images: one pack serves the plain and the GLU image.
inline constexpr int kSMax = std::min(mm_k_img::S_MAX, mm_glu_k_img::S_MAX);

/// The K parts of a call: P parts of C columns, part j at column j D, S = hs + C / 32 steps a part.
struct Parts {
  int P = 0, S = 0, C = 0, D = 0, hs = 0;
};
/// The least P S (>= MIN_STEPS) with S <= s_max; a tie: the smaller P. Throws if K is odd or below 32.
inline Parts parts(int k, bool bias, int s_max = kSMax) {
  if (k < 32 || k % 2) throw std::invalid_argument(std::format("mm_k: K {} must be even and >= 32", k));
  const int hs = bias ? 1 : 0;
  Parts best;
  long best_cost = 0;
  for (int P = 1; P <= k / 32 + 6; ++P)
    for (int ps = 1; ps <= s_max - hs; ++ps) {
      const int C = 32 * ps;
      if (C > k + 31) break;
      int D = 0;
      if (P == 1) {
        if (C != k) continue;
      } else {
        if (C > k || (k - C) % (P - 1)) continue;
        D = (k - C) / (P - 1);
        if (D % 2 || D > C || D <= 0) continue;
      }
      const long cost = (long)P * (hs + ps);
      if (cost < P0::MIN_STEPS) continue;
      if (!best.P || cost < best_cost) best = {P, hs + ps, C, D, hs}, best_cost = cost;
    }
  if (!best.P) throw std::invalid_argument(std::format("mm_k: no K parts for K {}", k));
  return best;
}

/// A call: the image, the parts, the units of each column.
struct Plan {
  const Image *img = nullptr;
  Parts pt;
  int k = 0, L = 0, N = 0, panels = 0, NB = 0, Q = 0, units = 0;
  Act act = Act::none;
  bool bias = false;
  int col_first[COLS + 1] = {};
  uint32_t panel_words() const { return (uint32_t)(pt.P * pt.S) * SW; }
  int block_row0(int b) const { return NB == 1 ? 0 : std::min(64 * b, L - 64); }
  int rows() const { return NB == 1 ? L : 64; }
  int unit_panel(int q) const { return std::min(4 * q, panels - 4); }
};

/// N: rows of W (GLU: gate and up together, panels of 32 gate over 32 up rows); rounded up to 64, at least 4 panels.
inline Plan plan(int k, int L, int N, Act act, bool bias, bool glu) {
  Plan p;
  p.img = &kImages[glu ? 1 : 0];
  if (act == Act::silu && !glu) throw std::invalid_argument("mm_k: silu needs glu");
  if (L < 1) throw std::invalid_argument("mm_k: L >= 1");
  p.pt = parts(k, bias);
  p.k = k, p.L = L, p.act = act, p.bias = bias;
  p.panels = mm::round_up(N, 64) / 64;
  p.N = p.panels * 64;
  if (p.panels < 4) throw std::invalid_argument(std::format("mm_k: N {} below 256 (the smallest y group is 4 panels)", N));
  if (p.panel_words() >= (1u << 22)) throw std::invalid_argument("mm_k: a panel above the 22-bit shim step");
  p.NB = L <= 64 ? 1 : (L + 63) / 64;
  p.Q = (p.panels + 3) / 4;
  p.units = p.NB * p.Q;
  for (int c = 0; c < COLS; ++c) p.col_first[c + 1] = p.col_first[c] + p.units / COLS + (c < p.units % COLS);
  return p;
}

inline size_t weight_bytes(int k, int N, bool bias) {
  const Parts pt = parts(k, bias);
  return ((size_t)P0::HEAD_WORDS + (size_t)mm::round_up(N, 64) / 64 * pt.P * pt.S * SW) * 4;
}

/// get(n, kk): bf16 bits of W[n][kk], n < N, kk < k; bias_v[n_bias] (nullptr: no bias).
template <class Get>
inline void pack(int k, uint8_t *dst, int N, Get get, const uint16_t *bias_v, int n_bias) {
  const bool bias = bias_v != nullptr;
  const Parts pt = parts(k, bias);
  uint16_t *head = (uint16_t *)dst;
  std::memset(head, 0, (size_t)P0::HEAD_WORDS * 4);
  for (int r = 0; r < 64; ++r) head[r * 32] = 0x3f80;
  uint16_t *out = head + 2 * P0::HEAD_WORDS;
  const int panels = mm::round_up(N, 64) / 64;
#pragma omp parallel for num_threads(8) schedule(static)
  for (int p = 0; p < panels; ++p)
    for (int j = 0; j < pt.P; ++j)
      for (int s = 0; s < pt.S; ++s)
        for (int r = 0; r < 64; ++r) {
          uint16_t *row = out + ((((size_t)p * pt.P + j) * pt.S + s) * 64 + r) * 32;
          const int n = p * 64 + r;
          if (s < pt.hs) {
            std::memset(row, 0, 64);
            if (j == 0 && n < n_bias) row[0] = bias_v[n];
            continue;
          }
          for (int kk = 0; kk < 32; ++kk) {
            const int in = (s - pt.hs) * 32 + kk, col = j * pt.D + in;
            const bool own = j == pt.P - 1 || in < pt.D;
            row[kk] = own && col < k && n < N ? get(n, col) : 0;
          }
        }
}
inline void pack_rows(int k, uint8_t *dst, const uint16_t *w, const uint16_t *bias, int n_bias, int N) {
  pack(k, dst, N, [&](int n, int kk) { return w[(size_t)n * k + kk]; }, bias, n_bias);
}
/// GLU: gate[n_half][K], up[n_half][K] -> panel p = gate rows 32 p .. over up rows 32 p .. (as mm::pack_glu_rows).
inline void pack_glu_rows(int k, uint8_t *dst, const uint16_t *gate, const uint16_t *up, const uint16_t *bias_gate, const uint16_t *bias_up, int n_half) {
  if (n_half % 32) throw std::invalid_argument(std::format("mm_k: GLU n_half {} must be a multiple of 32", n_half));
  std::vector<uint16_t> bias_pan;
  if (bias_gate) {
    bias_pan.assign((size_t)n_half * 2, 0);
    for (int n = 0; n < n_half; ++n) {
      bias_pan[(size_t)(n / 32) * 64 + n % 32] = bias_gate[n];
      bias_pan[(size_t)(n / 32) * 64 + 32 + n % 32] = bias_up ? bias_up[n] : 0;
    }
  }
  pack(k, dst, 2 * n_half,
       [&](int n, int kk) {
         const int p = n / 64, r = n % 64;
         return r < 32 ? gate[(size_t)(p * 32 + r) * k + kk] : up[(size_t)(p * 32 + r - 32) * k + kk];
       },
       bias_gate ? bias_pan.data() : nullptr, 2 * n_half);
}

/// The sequence of plan `p`. All actions run on uC 0 (the tokens of all shims go to the controller of column 0); the units of the
/// columns go in turns, so a wait of one column does not stop the others. A column with no unit does nothing (column 0 always has one).
inline void emit(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0) {
  const Image &q = *p.img;
  const Parts &pt = p.pt;
  const uint32_t half = (uint32_t)q.n_out / 2, S = (uint32_t)pt.S, Pt = 16 * S, XS = S * SW, ch = (uint32_t)pt.C / 2, lb = kLocalBase;
  const uint32_t xs = x_stride ? (uint32_t)x_stride / 2 : (uint32_t)p.k / 2, y_row = (uint32_t)p.panels * half;
  const uint32_t ys = y_stride ? (uint32_t)y_stride / 2 : y_row, pw = p.panel_words(), rows = (uint32_t)p.rows(), hs = (uint32_t)pt.hs;
  if ((x_stride | y_stride) % 2 || xs < (uint32_t)p.k / 2 || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("mm_k: x_stride {} / y_stride {}: even, at least K {} / the y width {}, below 2^23 (a shim BD "
                                            "stride has 22 bits of words)", x_stride, y_stride, p.k, y_row * 2));
  auto xa = [&](uint32_t s) { return (uint32_t)q.x_at + s * XS; };
  auto wa = [&](uint32_t r, uint32_t s) { return (uint32_t)q.x_at + 2 * XS + (2 * r + s) * XS; };
  auto lk = [](const char *name, int c, int i) { return std::format("{}_{}_{}", name, c, i); };
  for (int c = 0; c < COLS; ++c) {
    const int n_units = p.col_first[c + 1] - p.col_first[c];
    if (n_units == 0) continue;
    // uC DMA chains (no order in a chain; on one uC, WRITE_32 ops are serial: ~70 ns each): the resets, then the reset ends with
    // the BD words; then the lock values; then the starts. A reset is a plain word (no other bit is set, CDO 2026-11-18).
    std::vector<npu_utils::uc_write32> set, bds, starts;
    auto w32 = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, MEM_ROW, off), v}); };
    // the mem tile: reset the 13 channels, the lock values, the BD words of the call, start
    std::vector<uint32_t> ctrl = {mt_s2mm_ctrl(P0::MT_S2MM_X), mt_s2mm_ctrl(P0::MT_S2MM_WA), mt_s2mm_ctrl(P0::MT_S2MM_WB), mt_mm2s_ctrl(P0::MT_MM2S_X),
                                  mt_mm2s_ctrl(P0::MT_MM2S_Y)};
    for (int r = 0; r < ROWS; ++r) ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_Y0 + r)), ctrl.push_back(mt_mm2s_ctrl(P0::MT_MM2S_W0 + r));
    for (uint32_t a : ctrl) {
      set.push_back({seq.tile_addr(c, MEM_ROW, a), 2});
      w32(a, 0);
      starts.push_back({seq.tile_addr(c, MEM_ROW, a + 4), a == mt_s2mm_ctrl(P0::MT_S2MM_X) && !hs ? 2u : 0u});
    }
    for (uint32_t s = 0; s < 2; ++s) {
      if (hs) {
        const uint32_t h = mt_s2mm_bd(P0::MT_S2MM_X, (int)s);
        w32(h, lb + xa(s)), w32(h + 4, bd_w1(0, 1024)), w32(h + 12, Pt);
      }
      const uint32_t xb = mt_s2mm_bd(P0::MT_S2MM_X, 2 + (int)s);
      w32(xb, lb + xa(s) + 16 * hs), w32(xb + 4, bd_w1(1, rows * ch)), w32(xb + 12, Pt), w32(xb + 36, rows << 19 | ch << 5);
      const uint32_t mb = mt_mm2s_bd(P0::MT_MM2S_X, (int)s);
      w32(mb, lb + xa(s)), w32(mb + 4, bd_w1(1, XS)), w32(mb + 12, Pt), w32(mb + 40, (1 - s) << 27 | 1u << 26 | S << 14);
    }
    for (int side = 0; side < 2; ++side)
      for (int i = 0; i < 4; ++i) {
        const uint32_t at = mt_s2mm_bd(side ? P0::MT_S2MM_WB : P0::MT_S2MM_WA, i);
        w32(at, lb + wa(2 * side + i % 2, i / 2)), w32(at + 4, bd_w1(1, XS));
      }
    for (uint32_t r = 0; r < ROWS; ++r)
      for (uint32_t s = 0; s < 2; ++s) {
        const uint32_t at = mt_mm2s_bd(P0::MT_MM2S_W0 + (int)r, (int)s);
        w32(at, lb + wa(r, s)), w32(at + 4, bd_w1(1, XS));
      }
    for (uint32_t j = 0; j < 2; ++j) {
      const uint32_t at = mt_mm2s_bd(P0::MT_MM2S_Y, (int)j);
      w32(at + 4, bd_w1(ROWS, rows * ROWS * half)), w32(at + 40, (1 - j) << 27 | 1u << 26 | rows << 14);
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (int s = 0; s < 2; ++s) seq.set_lock_value(lk(P0::XFREE_NAME, c, s), 1), seq.set_lock_value(lk(P0::XREADY_NAME, c, s), 0);
    for (int i = 0; i < 2 * ROWS; ++i) seq.set_lock_value(lk(P0::WFREE_NAME, c, i), 1), seq.set_lock_value(lk(P0::WREADY_NAME, c, i), 0);
    for (int j = 0; j < 2; ++j) seq.set_lock_value(lk(P0::YFREE_NAME, c, j), ROWS), seq.set_lock_value(lk(P0::YFULL_NAME, c, j), 0);
    seq.npu_write32_chain(starts);
  }

  // the shim: the head, then per run of units of one block an x push; per unit W A, W B, y. Unit i of each column in turn.
  std::vector<std::vector<int>> col_us(COLS);
  std::vector<int> runs(COLS, 0), x_flights(COLS, 0), y_flights(COLS, 0);
  size_t most = 0;
  for (int c = 0; c < COLS; ++c) {
    std::vector<int> &us = col_us[c];
    for (int u = p.col_first[c]; u < p.col_first[c + 1]; ++u) us.push_back(u);
    if (us.empty()) continue;
    if (us.size() % 2) us.push_back(us.back()); // a kernel group is 2 tiles
    most = std::max(most, us.size());
    if (hs) shim_copy(seq, {c, dma_dir::mm2s, P0::SHIM_MM2S_X}, P0::SHIM_BD_HEAD, wb, 0, {1, 1, 2, 1024}, {0, 0, 0, 1});
  }
  for (size_t i = 0; i < most; ++i)
    for (int c = 0; c < COLS; ++c) {
      const std::vector<int> &us = col_us[c];
      if (i >= us.size()) continue;
      const npu_utils::shim_channel xch{c, dma_dir::mm2s, P0::SHIM_MM2S_X}, out{c, dma_dir::s2mm, P0::SHIM_S2MM_OUT};
      int &run = runs[c], &x_flight = x_flights[c], &y_flight = y_flights[c];
      const int b = us[i] / p.Q, qq = us[i] % p.Q;
      if (i == 0 || us[i - 1] / p.Q != b) {
        uint32_t n = 0;
        for (size_t t = i; t < us.size() && us[t] / p.Q == b; ++t) ++n;
        if (x_flight == 2) seq.npu_dma_wait(xch), --x_flight;
        const uint32_t at = (uint32_t)p.block_row0(b) * xs;
        if (pt.P == 1) shim_copy(seq, xch, P0::SHIM_BD_X + run % 2, x, at, {1, n, rows, ch}, {0, 0, xs, 1}, true);
        else shim_copy(seq, xch, P0::SHIM_BD_X + run % 2, x, at, {n, (uint32_t)pt.P, rows, ch}, {0, (uint32_t)pt.D / 2, xs, 1}, true);
        ++run, ++x_flight;
      }
      if (y_flight == P0::SLOTS) seq.npu_dma_wait(out), --y_flight;
      const uint32_t slot = (uint32_t)(i % P0::SLOTS), pg = (uint32_t)p.unit_panel(qq);
      shim_copy(seq, {c, dma_dir::mm2s, P0::SHIM_MM2S_WA}, P0::SHIM_BD_WA + slot, wb, P0::HEAD_WORDS + pg * pw, {(uint32_t)pt.P, 2, S, SW},
                {XS, pw, SW, 1});
      shim_copy(seq, {c, dma_dir::mm2s, P0::SHIM_MM2S_WB}, P0::SHIM_BD_WB + slot, wb, P0::HEAD_WORDS + (pg + 2) * pw, {(uint32_t)pt.P, 2, S, SW},
                {XS, pw, SW, 1});
      shim_copy(seq, out, P0::SHIM_BD_OUT + slot, y, (uint32_t)p.block_row0(b) * ys + pg * half, {1, 1, rows, ROWS * half}, {0, 0, ys, 1}, true);
      ++y_flight;
      if (i == 0) {
        const uint32_t word = (uint32_t)(us.size() / 2) << (P0::RTP_ACT_BITS + P0::RTP_TILES_BITS) | 2u << P0::RTP_ACT_BITS | (uint32_t)p.act;
        std::vector<npu_utils::uc_write32> words; // one uC DMA chain
        for (int r = 0; r < ROWS; ++r) {
          const std::string rtp = lk(P0::RTP_BUF_NAME, c, r);
          words.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_PARAMS), word});
          words.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_STEPS), (uint32_t)(pt.P * pt.S)});
        }
        seq.npu_write32_chain(words);
        for (int r = 0; r < ROWS; ++r) seq.lock_release(lk(P0::GO_LOCK_NAME, c, r), 1);
      }
    }
  for (int c = 0; c < COLS; ++c) {
    for (; y_flights[c] > 0; --y_flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, P0::SHIM_S2MM_OUT});
    for (; x_flights[c] > 0; --x_flights[c]) seq.npu_dma_wait({c, dma_dir::mm2s, P0::SHIM_MM2S_X});
  }
}

/// emit as an app's op on the image mm/mm_k or mm/mm_glu_k for any K (the tests; an app calls mm::metadata).
struct metadata : npu_utils::npu_metadata {
  metadata(int k, int L, int N, Act act, Bind x, Bind wb, Bind y, bool bias = false, bool glu = false, int x_stride = 0, int y_stride = 0)
      : npu_metadata(std::string("mm/") + plan(k, L, N, act, bias, glu).img->name, seq_gen), k(k), L(L), N(N), act(act), x(x), wb(wb), y(y),
        bias(bias), glu(glu), x_stride(x_stride), y_stride(y_stride) {}
  int k, L, N;
  Act act;
  Bind x, wb, y;
  bool bias, glu;
  int x_stride, y_stride;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    emit(seq, plan(op.k, op.L, op.N, op.act, op.bias, op.glu), op.x, op.wb, op.y, op.x_stride, op.y_stride);
  }
};

} // namespace mm_k

namespace mm {

/// K above every resident image (K padded to K_PAD > X_K): the call goes to mm_k / mm_glu_k, and the weights have the mm_k pack. A rule of K
/// only (the resident images are slower at each L: NOTES.md), so weight_bytes(), the packs and plan() agree for each K.
inline bool k_streamed(int k, bool bias) { return layout(k, bias).k_pad > (mm_img::STEPS_MAX - 1) * K_INNER; }

// ------------------------------------------------------------------ plan
/// What a call does: the image and its split, the layout, the segments of L, the y groups of N and the groups of each column.
struct Plan {
  const Image *img = nullptr;
  const Split *split = nullptr;
  int group = 0;                // the y group of the call (panels): even, 4 .. split->group_max
  int w_bufs = 0, y_bufs = 0;   // W buffers (3 when they fit, else 2), y buffers (2 when they fit, else 1)
  int seg_rows = 0;             // rows of the x block: 64 x ROWS x passes
  Layout lay{};
  int L = 0, N = 0; // N: rounded up to N_PAD (GLU: the gate and up rows together; y has N / 2 columns)
  Act act = Act::none;
  bool glu = false;             // GLU: the image mm_glu (a panel is 32 gate rows over 32 up rows)
  int segs = 0;                 // segments of L (seg_rows rows each, the last one the rest)
  int panels = 0, groups = 0;   // N / 64; y groups (the last one starts early when panels % group != 0)
  int col_first[COLS + 1] = {}; // column c has the groups col_first[c] .. col_first[c + 1] - 1
  bool streamed = false;        // K above X_K: k_plan on mm_k / mm_glu_k (img, split and the fields above L are not set)
  mm_k::Plan k_plan;
  int group_panel(int g) const { return std::min(g * group, panels - group); }
  const char *name() const { return streamed ? k_plan.img->name : img->name; }
};

/// The model time of a call on image `q`, split `s`, y group `g` (us): its fixed time + (panel_ns + k_ns K / 2048) for each panel of the
/// busiest column in each segment of L. A segment always computes its whole block, so L counts only in segments. Fitted (calib.py).
inline double cost_us(const Image &q, const Split &s, int g, int L, int panels, int k_pad) {
  const long seg_rows = 64L * q.rows * s.passes, segs = (L + seg_rows - 1) / seg_rows, groups = (panels + g - 1) / g;
  const double rows = segs == 1 ? (double)L : (double)(segs * seg_rows); // one segment: a short call moves only its L rows
  const int gi = (g - 4) / 2;
  const double busy = (double)(((groups + COLS - 1) / COLS) * g);
  return s.cost_fixed_us[gi] + 1e-3 * busy * (s.cost_panel_ns[gi] * segs + s.cost_k_ns[gi] * segs * k_pad / 2048.0 + s.cost_row_ns[gi] * rows / 64.0);
}

/// The plan of y = act(x wb^T + b) (pure). The image, the split and the y group: the least cost_us among the ones whose buffers fit the mem tile
/// (2 W buffers, 1 y buffer) for K, with the even groups from 4 up to the group of the split (and at most N / 64 panels). Then 3 W buffers if they
/// fit, and 2 y buffers if they fit too. Test forces: `force` the index in kImages, `force_split` the split index, `force_group` the group,
/// `force_wbufs` 2 or 3, `force_ybufs` 1 or 2 (0 / -1: the plan picks); a forced buffer count that does not fit throws. A tie: the first image and
/// split, then the larger group. `glu` (y = act(gate) up, N = the gate and up rows together, y has N / 2 columns): only the GLU image serves it,
/// and only it serves `glu` (act none, gelu or silu); a plain call may not have act silu. A K above X_K (k_streamed) with no `force`: the plan of
/// mm_k / mm_glu_k (p.streamed).
inline Plan plan(int k, int L, int N, Act act = Act::none, bool bias = false, int force = -1, int force_group = 0, int force_wbufs = 0, bool glu = false,
                 int force_split = -1, int force_ybufs = 0) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("mm: L {} and N {} must be positive", L, N));
  if (act == Act::silu && !glu) throw std::invalid_argument("mm: act silu only in the GLU op (h = silu(gate) up): use glu");
  if (force_wbufs && (force_wbufs < W_BUFS_MIN || force_wbufs > W_BUFS_MAX)) throw std::invalid_argument(std::format("mm: {} W buffers", force_wbufs));
  if (force_ybufs && (force_ybufs < 1 || force_ybufs > Y_BUFS_MAX)) throw std::invalid_argument(std::format("mm: {} y buffers", force_ybufs));
  Plan p;
  p.lay = layout(k, bias);
  p.L = L, p.N = round_up(N, N_PAD), p.act = act, p.glu = glu;
  p.panels = p.N / N_TILE;
  if (force < 0 && force_split < 0 && k_streamed(k, bias)) {
    p.streamed = true, p.k_plan = mm_k::plan(k, L, N, act, bias, glu);
    return p;
  }
  double best = 0;
  for (int i = 0; i < (int)std::size(kImages); ++i) {
    const Image &q = kImages[i];
    if ((force >= 0 && force != i) || (bool)q.glu != glu || p.lay.k_pad > q.k_cap) continue;
    for (int si = 0; si < q.split_count; ++si) {
      const Split &s = q.splits[si];
      if (force_split >= 0 && force_split != si) continue;
      for (int g = GROUP_MIN; g <= s.group_max && g <= p.panels; g += 2) {
        if ((force_group && force_group != g) || !arena(q, s, p.lay, g, 1).fits(W_BUFS_MIN)) continue;
        const double c = cost_us(q, s, g, L, p.panels, p.lay.k_pad);
        if (!p.img || c < best || (c == best && g > p.group && p.split == &s)) p.img = &q, p.split = &s, p.group = g, best = c;
      }
    }
  }
  if (!p.img) {
    int most = 0;
    for (const Image &q : kImages) most = std::max(most, q.k_cap);
    throw std::invalid_argument(std::format("mm: no image for K {} (padded {}), N {} ({} panels): the largest K of an image is {} (the mem tile holds the x "
                                            "block and the W buffers), the smallest y group is 4 panels (N 256)", k, p.lay.k_pad, N, p.panels, most));
  }
  const Image &q = *p.img;
  const Split &s = *p.split;
  p.w_bufs = force_wbufs ? force_wbufs : arena(q, s, p.lay, p.group, 1).fits(W_BUFS_MAX) ? W_BUFS_MAX : W_BUFS_MIN;
  p.y_bufs = force_ybufs ? force_ybufs : arena(q, s, p.lay, p.group, Y_BUFS_MAX).fits(p.w_bufs) ? Y_BUFS_MAX : 1;
  if (!arena(q, s, p.lay, p.group, p.y_bufs).fits(p.w_bufs))
    throw std::invalid_argument(std::format("mm: {} split {} group {}: {} W buffers and {} y buffers do not fit for K {}", q.name, s.name, p.group,
                                            p.w_bufs, p.y_bufs, k));
  p.seg_rows = 64 * q.rows * s.passes;
  p.segs = (L + p.seg_rows - 1) / p.seg_rows;
  p.groups = (p.panels + p.group - 1) / p.group;
  for (int c = 0; c < COLS; ++c) p.col_first[c + 1] = p.col_first[c] + p.groups / COLS + (c < p.groups % COLS);
  return p;
}

inline std::string app_name(int k, int L, int N, Act act = Act::none, bool bias = false, bool glu = false) {
  return plan(k, L, N, act, bias, -1, 0, 0, glu).name();
}

/// Bytes of wb for N rows of W (rounded up to N_PAD): the head block and the panels (the same for every resident image; a streamed K: mm_k).
inline size_t weight_bytes(int k, int N, bool bias = false) {
  if (k_streamed(k, bias)) return mm_k::weight_bytes(k, N, bias);
  const Layout l = layout(k, bias);
  return ((size_t)HEAD_ROWS * l.head_len / 2 + (size_t)round_up(N, N_PAD) / N_TILE * l.steps * STEP_WORDS) * 4;
}

/// The pack of wb: get(n, kk) is the bf16 (bits) of W[n][kk], n < N, kk < k; bias[n_bias] (zeros past it; nullptr: none) -> dst:
/// the head block (rows of 1, 0, .. with a bias step), then [panel][step][64 n][32 k]: the k order is HEAD_LEN zeros (the bias in
/// k 0 of step 0 when there is a bias), then the K of W. The rows of W past N are zeros. The layout has a bias step iff `bias`.
/// A streamed K: the mm_k pack (a bias with no bias_v: zeros).
template <class Get>
inline void pack(int k, bool bias, uint8_t *dst, int N, Get get, const uint16_t *bias_v, int n_bias) {
  if (k_streamed(k, bias)) {
    const std::vector<uint16_t> zeros(bias && !bias_v ? N : 0, 0);
    if (bias && !bias_v) bias_v = zeros.data(), n_bias = N;
    mm_k::pack(k, dst, N, get, bias ? bias_v : nullptr, n_bias);
    return;
  }
  const Layout l = layout(k, bias);
  constexpr uint16_t kOne = 0x3f80; // 1.0 in bf16
  uint16_t *head = (uint16_t *)dst;
  std::memset(head, 0, (size_t)HEAD_ROWS * l.head_len * 2);
  if (bias)
    for (int r = 0; r < HEAD_ROWS; ++r) head[(size_t)r * l.head_len] = kOne;
  uint16_t *out = (uint16_t *)(dst + (size_t)HEAD_ROWS * l.head_len * 2);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int p = 0; p < round_up(N, N_PAD) / N_TILE; ++p)
    for (int s = 0; s < l.steps; ++s)
      for (int r = 0; r < N_TILE; ++r) {
        uint16_t *row = out + (((size_t)p * l.steps + s) * N_TILE + r) * K_INNER;
        const int n = p * N_TILE + r;
        for (int j = 0; j < K_INNER; ++j) {
          const int kk = s * K_INNER + j - l.head_len; // the k of W; < 0: the head columns
          row[j] = kk >= 0 && kk < k && n < N ? get(n, kk) : 0;
        }
        if (s == 0 && bias) row[0] = bias_v && n < n_bias ? bias_v[n] : 0;
      }
}

/// W as vision_weight.q4nx holds it ([N / 64][K_src / tile_k][64 n][tile_k k] b16, K_src = K rounded up to tile_k: 256 for
/// Qwen3.6; the k past K are not read) and bias[n_bias] (nullptr: no bias) -> dst. The layout has the bias step iff `bias` is not null.
inline void pack_weights(int k, uint8_t *dst, const uint16_t *w_blocks, const uint16_t *bias, int n_bias, int N, int tile_k = 256) {
  const int k_tiles = (k + tile_k - 1) / tile_k;
  pack(k, bias != nullptr, dst, N,
       [&](int n, int kk) { return w_blocks[(((size_t)(n / N_TILE) * k_tiles + kk / tile_k) * N_TILE + n % N_TILE) * tile_k + kk % tile_k]; },
       bias, n_bias);
}

/// W as rows ([N][K] bf16) -> dst (as pack_weights).
inline void pack_rows(int k, uint8_t *dst, const uint16_t *w, const uint16_t *bias, int n_bias, int N) {
  pack(k, bias != nullptr, dst, N, [&](int n, int kk) { return w[(size_t)n * k + kk]; }, bias, n_bias);
}

/// W as the "wb" output of dequant holds it ([N / 64][K / 32][64][32] bf16; K a multiple of 32) -> dst (as pack_weights).
inline void pack_from_dequant(int k, uint8_t *dst, const uint16_t *wb, const uint16_t *bias, int n_bias, int N) {
  pack(k, bias != nullptr, dst, N,
       [&](int n, int kk) { return wb[(((size_t)(n / N_TILE) * (k / 32) + kk / 32) * N_TILE + n % N_TILE) * 32 + kk % 32]; }, bias, n_bias);
}

/// The GLU weights: gate[n_half][K] and up[n_half][K] (bf16 rows) -> dst. Panel p (64 rows of W) is gate rows 32 p .. 32 p + 31 over up rows 32 p ..
/// 32 p + 31 (the layout of mm_xr_glu: a weight buffer of the static GLU programs works as it is). n_half is a multiple of 32; the bias (nullptr: none)
/// is the gate bias and the up bias. The buffer size is weight_bytes(k, 2 n_half, bias != nullptr). The pack functions above copy any panel
/// as it is, so a source that is in the panel layout (for example the dequant output) needs no GLU flag.
inline void pack_glu_rows(int k, uint8_t *dst, const uint16_t *gate, const uint16_t *up, const uint16_t *bias_gate, const uint16_t *bias_up, int n_half) {
  if (n_half % (N_TILE / 2)) throw std::invalid_argument(std::format("mm: GLU n_half {} must be a multiple of {}", n_half, N_TILE / 2));
  const int half = N_TILE / 2;
  std::vector<uint16_t> bias_pan;
  if (bias_gate) {
    bias_pan.assign((size_t)n_half * 2, 0);
    for (int n = 0; n < n_half; ++n) {
      const int p = n / half, r = n % half;
      bias_pan[(size_t)p * N_TILE + r] = bias_gate[n];
      bias_pan[(size_t)p * N_TILE + half + r] = bias_up ? bias_up[n] : 0;
    }
  }
  pack(k, bias_gate != nullptr, dst, 2 * n_half,
       [&](int n, int kk) {
         const int p = n / N_TILE, r = n % N_TILE;
         return r < half ? gate[(size_t)(p * half + r) * k + kk] : up[(size_t)(p * half + r - half) * k + kk];
       },
       bias_gate ? bias_pan.data() : nullptr, 2 * n_half);
}

// ------------------------------------------------------------------ the sequence
/// The sequence of plan `p`. All actions run on uC 0: the tokens of all shims go to the controller of column 0. In each segment the
/// groups of the columns go in turns, so a wait of one column does not stop the others. x_stride, y_stride: bf16 between rows (0: K,
/// the y width).
inline void emit(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0) {
  if (p.streamed) return mm_k::emit(seq, p.k_plan, x, wb, y, x_stride, y_stride);
  const Image &q = *p.img;
  const Layout &lay = p.lay;
  const uint32_t half_out = (uint32_t)q.n_out / 2; // int32 of the y of a row and panel (GLU: 16)
  const uint32_t x_row = (uint32_t)lay.x_words(), xs = x_stride ? (uint32_t)x_stride / 2 : x_row;
  const uint32_t y_row = (uint32_t)p.panels * half_out, ys = y_stride ? (uint32_t)y_stride / 2 : y_row, run = (uint32_t)p.group * half_out;
  if ((x_stride | y_stride) % 2 || xs < x_row || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("mm: x_stride {} / y_stride {}: even, at least K {} / the y width {}, below 2^23 (a shim BD "
                                            "stride has 22 bits of words)", x_stride, y_stride, lay.k, y_row * 2));
  const uint32_t steps = (uint32_t)lay.steps, head = (uint32_t)HEAD_ROWS * (uint32_t)lay.head_words(), panel = steps * STEP_WORDS;
  const uint32_t parts = (uint32_t)p.split->parts, steps_a = parts == 1 ? steps : (steps + 1) / 2, steps_b = parts == 1 ? steps : steps - steps_a;
  const uint32_t w_pieces = (uint32_t)p.group * parts / 2; // pieces of a group that go to one W channel
  const uint32_t piece_stride = panel * 2 / parts;         // from a piece of a channel to its next one
  const uint32_t at_b = parts == 1 ? panel : steps_a * STEP_WORDS;
  const uint32_t xp = (uint32_t)lay.xp, pw = (uint32_t)lay.pw;
  const int trim_mode = std::getenv("MM_TRIM") ? std::atoi(std::getenv("MM_TRIM")) : 3; // 1: x, 2: y, 3: both
  const bool one_short = p.segs == 1 && p.L < p.seg_rows; // one short segment: the block has L rows, no copies of the rows
  const bool trim = one_short && (trim_mode & 1), trim_y = one_short && (trim_mode & 2);
  const uint32_t seg_eff = trim ? (uint32_t)p.L : (uint32_t)p.seg_rows, seg_y = trim_y ? (uint32_t)p.L : (uint32_t)p.seg_rows;
  // a row of x as xp blocks of pw words (a shim BD wrap has 12 bits): the same bytes in the same order
  auto x_copy = [&](const npu_utils::shim_channel &ch, uint32_t bd, uint32_t at, uint32_t again, uint32_t rows, bool token) {
    if (xp == 1) shim_copy(seq, ch, bd, x, at, {1, again, rows, x_row}, {0, 0, xs, 1}, token);
    else shim_copy(seq, ch, bd, x, at, {again, rows, xp, pw}, {0, xs, pw, 1}, token);
  };
  int most = 0;
  for (int c = 0; c < COLS; ++c) {
    const int groups_c = p.col_first[c + 1] - p.col_first[c];
    most = std::max(most, groups_c);
    if (groups_c == 0) continue;
    // The words go as uC DMA chains (on one uC, ~550 WRITE_32 cost ~40 us). No order in a chain: the resets, then the reset ends
    // with the BD words; then the lock values and masked words as plain ops; then the starts (the word after a reset word).
    const std::vector<Wr> ws = mem_tile_writes(q, *p.split, lay, p.group, trim ? p.L : 0, trim_y ? p.L : 0, p.w_bufs, p.y_bufs);
    std::set<uint32_t> resets;
    for (const Wr &w : ws)
      if (w.mask == 2) resets.insert(w.offset);
    // A reset is a plain word: the design sets no other bit of a DMA control word (CDO 2026-11-18).
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (const Wr &w : ws) {
      const npu_utils::uc_write32 u = {seq.tile_addr(c, MEM_ROW, w.offset), w.value};
      if (w.mask == 2) (w.value ? set : bds).push_back(u);
      else if (!w.mask) (resets.count(w.offset - 4) ? starts : bds).push_back(u);
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (const Wr &w : ws)
      if (w.mask >= kLockFree && w.mask <= kLockYFull)
        seq.set_lock_value(std::format("{}_{}_{}", w.mask == kLockFree ? q.wfree_name : w.mask == kLockReady ? q.wready_name : w.mask == kLockYFree ? q.yfree_name : q.yfull_name, c, w.offset), w.value);
      else if (w.mask && w.mask != 2)
        seq.npu_maskwrite32(c, MEM_ROW, w.offset, w.value, w.mask);
    seq.npu_write32_chain(starts);
  }
  for (int seg = 0; seg < p.segs; ++seg) {
    // The x block: the head columns, then the rows of the segment `again` times and its first `rest` rows. Block row j is row
    // j % rows. At most 3 BDs on the x channel (the shim queue holds 4): only the last has a token.
    const uint32_t row0 = (uint32_t)seg * p.seg_rows, rows = std::min<uint32_t>(seg_eff, p.L - row0);
    const uint32_t again = seg_eff / rows, rest = seg_eff % rows, again_y = seg_y / rows, rest_y = seg_y % rows;
    for (int c = 0; c < COLS; ++c) {
      if (p.col_first[c + 1] == p.col_first[c]) continue;
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_X};
      if (head) shim_linear(seq, ch, SHIM_BD_HEAD, wb, 0, seg_eff * (uint32_t)lay.head_words());
      x_copy(ch, SHIM_BD_X, row0 * xs, again, rows, rest == 0);
      if (rest) x_copy(ch, SHIM_BD_X + 1, row0 * xs, 1, rest, true);
    }
    std::vector<int> flights(COLS, 0);
    for (int i = 0; i < most; ++i)
      for (int c = 0; c < COLS; ++c) {
        const int g = p.col_first[c] + i, groups_c = p.col_first[c + 1] - p.col_first[c];
        if (i >= groups_c) continue;
        const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_X}, out{c, dma_dir::s2mm, SHIM_S2MM_OUT};
        int &flight = flights[c];
        // the group SLOTS back is done when its y is: its BD ids are free
        if (flight == SLOTS) seq.npu_dma_wait(out), --flight;
        ++flight;
        const uint32_t slot = (uint32_t)(g - p.col_first[c]) % SLOTS, pg = (uint32_t)p.group_panel(g);
        // y: the rows of the group buffer in order, each a run of GROUP panels, to row j % rows. A short segment writes each row
        // `again` times. Many runs to one address in a row stall the DDR (measured in mm). So the copies go in turn to the places
        // of the next `turn` groups of this column too: each of those groups writes its own y there later, on this channel.
        const uint32_t y_at = row0 * ys + pg * half_out;
        uint32_t turn = 1;
        if (rows < kSpreadRows)
          turn = std::min({again_y, kSpreadTurns, (uint32_t)(p.col_first[c + 1] - g), ((uint32_t)p.panels - pg) / (uint32_t)p.group});
        const uint32_t more = again_y % turn, bd = SHIM_BD_OUT + 3 * slot; // the last BD of the group has the token
        shim_copy(seq, out, bd, y, y_at, {again_y / turn, turn, rows, run}, {0, run, ys, 1}, !more && !rest_y);
        if (more) shim_copy(seq, out, bd + 1, y, y_at, {1, more, rows, run}, {0, run, ys, 1}, !rest_y);
        if (rest_y) shim_copy(seq, out, bd + 2, y, y_at, {1, 1, rest_y, run}, {0, 0, ys, 1}, true);
        // W: the pieces of the group in turn to channel A and channel B (a piece = a panel, or a half of a panel). The replay chains
        // start with the first piece of channel A, and the x replay BDs have no lock of their own: the first A pieces of a segment
        // go when the x block is in the mem tile. B does not wait.
        shim_copy(seq, {c, dma_dir::mm2s, SHIM_MM2S_WB}, SHIM_BD_WB + slot, wb, head + pg * panel + at_b, {1, w_pieces, steps_b, STEP_WORDS},
                  {0, piece_stride, STEP_WORDS, 1});
        if (i == 0) seq.npu_dma_wait(ch);
        shim_copy(seq, {c, dma_dir::mm2s, SHIM_MM2S_WA}, SHIM_BD_WA + slot, wb, head + pg * panel, {1, w_pieces, steps_a, STEP_WORDS},
                  {0, piece_stride, STEP_WORDS, 1});
        if (i == 0 && seg == 0) {
          // The core words of the call: the groups of the core, the activation and the steps, then `go` (the core waits for it
          // before it reads the words). The uC does it here: the x block is still on its way, so it costs no time.
          const uint32_t word = (uint32_t)(groups_c * p.segs) << (RTP_ACT_BITS + RTP_TILES_BITS) | (uint32_t)(p.group * p.split->passes) << RTP_ACT_BITS | (uint32_t)p.act;
          std::vector<npu_utils::uc_write32> words; // one uC DMA chain
          for (int r = 0; r < q.rows; ++r) {
            const std::string rtp = std::format("{}_{}_{}", q.rtp_name, c, r);
            words.push_back({seq.buffer_addr(rtp, RTP_IDX_PARAMS), word});
            words.push_back({seq.buffer_addr(rtp, RTP_IDX_STEPS), steps});
          }
          seq.npu_write32_chain(words);
          for (int r = 0; r < q.rows; ++r) seq.lock_release(std::format("{}_{}_{}", q.go_name, c, r), 1);
        }
      }
    // the x block of the next segment comes when every group of this one is done
    for (int c = 0; c < COLS; ++c)
      for (; flights[c] > 0; --flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
  }
}

/// emit as an app's op (image mm/<the image of K, L, N, activation and bias>). bias: the weights have a bias (packed with it). glu: the GLU op (image
/// mm_glu): N is the gate and up rows together, y is [L][N / 2]; act none, gelu or silu. `glu_metadata` below is the short form.
struct metadata : npu_utils::npu_metadata {
  metadata(int k, int L, int N, Act act, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0, bool bias = false, int force = -1,
           int force_group = 0, int force_wbufs = 0, bool glu = false, int force_split = -1, int force_ybufs = 0)
      : npu_metadata(std::string("mm/") + plan(k, L, N, act, bias, force, force_group, force_wbufs, glu, force_split, force_ybufs).name(), seq_gen), k(k), L(L), N(N), act(act), x(x),
        wb(wb), y(y), x_stride(x_stride), y_stride(y_stride), bias(bias), force(force), force_group(force_group), force_wbufs(force_wbufs), glu(glu), force_split(force_split), force_ybufs(force_ybufs) {}
  int k, L, N;
  Act act;
  Bind x, wb, y;
  int x_stride, y_stride;
  bool bias;
  int force, force_group, force_wbufs;
  bool glu;
  int force_split, force_ybufs;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    emit(seq, plan(op.k, op.L, op.N, op.act, op.bias, op.force, op.force_group, op.force_wbufs, op.glu, op.force_split, op.force_ybufs), op.x, op.wb, op.y, op.x_stride, op.y_stride);
  }
};

/// The GLU op: y[L x N / 2] = act(gate) up, N = the gate and up rows together (a multiple of 64: 32 gate rows over 32 up rows a panel), act silu (the default),
/// gelu or none. Same buffers as `metadata`: wb from weight_bytes(k, N, bias) and pack_glu_rows.
struct glu_metadata : metadata {
  glu_metadata(int k, int L, int N, Bind x, Bind wb, Bind y, Act act = Act::silu, int x_stride = 0, int y_stride = 0, bool bias = false)
      : metadata(k, L, N, act, x, wb, y, x_stride, y_stride, bias, -1, 0, 0, true) {}
};

} // namespace mm
