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

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "mm_t8_params.hpp"
#include "mm_h6_params.hpp"
#include "mm_params.hpp"
#include "mm_glu_params.hpp"
#include "mm_w_params.hpp"
#include "mm_glu_w_params.hpp"
#include "mm_k_params.hpp"
#include "mm_glu_k_params.hpp"
#include "mm_vp_params.hpp"
#include "mm_vt_params.hpp"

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
enum class Act : int { none = mm_img::ACT_NONE, gelu = mm_img::ACT_GELU, silu = mm_img::ACT_SILU, sigmoid = mm_img::ACT_SIGMOID };
#define MM_SAME_ACT(P) static_assert(P::ACT_NONE == mm_img::ACT_NONE && P::ACT_GELU == mm_img::ACT_GELU && P::ACT_SILU == mm_img::ACT_SILU && P::ACT_SIGMOID == mm_img::ACT_SIGMOID)
MM_SAME_ACT(mm_t8); MM_SAME_ACT(mm_h6); MM_SAME_ACT(mm_glu); MM_SAME_ACT(mm_w); MM_SAME_ACT(mm_glu_w);
#undef MM_SAME_ACT
// every resident image holds the same largest K, so k_streamed() is the same for the plain and the GLU op
static_assert(mm_t8::STEPS_MAX == mm_img::STEPS_MAX && mm_h6::STEPS_MAX == mm_img::STEPS_MAX && mm_glu::STEPS_MAX == mm_img::STEPS_MAX &&
              mm_w::STEPS_MAX == mm_img::STEPS_MAX && mm_glu_w::STEPS_MAX == mm_img::STEPS_MAX);

/// A split of an image: the passes (L tiles a core does against one W piece) and the parts (W pieces of a panel: 1, 2 or 3). The y group of a
/// call is at most `group_max`; the cost model has its numbers for each group (index (group - 4) / 2: 4, 6, 8).
struct Split {
  const char *name;
  int passes, parts, group_max;
  float cost_fixed_us[3], cost_panel_ns[3], cost_k_ns[3], cost_row_ns[3];
};
/// An image: the numbers of its params header as one record.
struct Image {
  int rows, group_max, tokens, k_cap; // k_cap: the largest K of the image (X_K of the config): (STEPS_MAX - 1) x K_INNER
  int glu, w_bcast, n_out, y_tile_words;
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
    P::ROWS, P::GROUP_MAX, P::TOKENS, (P::STEPS_MAX - 1) * P::K_INNER, P::GLU, P::W_BCAST, P::N_OUT, P::Y_TILE_WORDS,      \
        P::PASSES_MAX, P::Y_WORDS_MAX, P::SPLIT_COUNT,                                                                     \
        {MM_SPLIT(P, 0), MM_SPLIT(P, 1), MM_SPLIT(P, 2)}, P::PROGRAM, P::RTP_BUF_NAME, P::GO_LOCK_NAME, P::MT_WFREE_NAME,  \
        P::MT_WREADY_NAME, P::MT_YFREE_NAME, P::MT_YFULL_NAME                                                              \
  }
// The images of the product (iron/mm_design.py PROGRAMS), in the order of a tie of plan(). Indices 0..3 stay fixed for force tests.
inline const Image kImages[] = {MM_IMAGE(mm_t8), MM_IMAGE(mm_h6), MM_IMAGE(mm_img), MM_IMAGE(mm_glu), MM_IMAGE(mm_w), MM_IMAGE(mm_glu_w)};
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
                     MT_S2MM_X = mm_img::MT_S2MM_X, MT_S2MM_WA = mm_img::MT_S2MM_WA, MT_S2MM_W1 = mm_img::MT_S2MM_W1,
                     MT_S2MM_WB = mm_img::MT_S2MM_WB, MT_MM2S_W = mm_img::MT_MM2S_W, MT_MM2S_Y = mm_img::MT_MM2S_Y,
                     MT_S2MM_Y0 = mm_img::MT_S2MM_Y0, RTP_TILES_BITS = mm_img::RTP_TILES_BITS, W_BUFS_MIN = mm_img::W_BUFS_MIN,
                     W_BUFS_MAX = mm_img::W_BUFS_MAX, Y_BUFS_MAX = mm_img::Y_BUFS_MAX, POOL_MAX = mm_img::POOL_MAX,
                     MT_WFREE_ID0 = mm_img::MT_WFREE_ID0, MT_WREADY_ID0 = mm_img::MT_WREADY_ID0, GROUP_MIN = mm_img::GROUP_MIN,
                     MT_YFREE_ID0 = 12, MT_YFULL_ID0 = 14, W_LOCKS_BCAST = 6;
inline constexpr int MT_S2MM_W_BCAST[3] = {MT_S2MM_WA, MT_S2MM_W1, MT_S2MM_WB};
inline constexpr int MT_MM2S_X[4] = {mm_img::MT_MM2S_X[0], mm_img::MT_MM2S_X[1], mm_img::MT_MM2S_X[2], mm_img::MT_MM2S_X[3]};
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
/// Word 2 of a BD: Lock_Acq_ID [29:20], Lock_Rel_Value [17:11], Lock_Rel_ID [10:1], Lock_Acq_Enable [0].
constexpr uint32_t bd_w2(bool acq, uint32_t acq_id, uint32_t rel_val, uint32_t rel_id) {
  return (acq ? (acq_id & 0x3ffu) << 20 | 1u : 0u) | ((rel_val & 0x7fu) << 11) | (rel_val ? (rel_id & 0x3ffu) << 1 : 0u);
}
inline constexpr uint32_t kLocalBase = 0x800000, kMtLockBase = 448;
/// Word-0 base of `dst_col`'s mem tile as seen from `src_col`'s mem tile DMA (Spec Table 6-7, 32-bit word address).
constexpr uint32_t mt_base(int src_col, int dst_col) { return kLocalBase + (uint32_t)((dst_col - src_col) * 0x0C0000); }
/// Which mem tile column `c` reads on sub-segment `u` (0 .. pool - 1).
/// For pool == 2, [MT 0, MT 1, MT 2] load [seg+0, seg+1, seg+0] so every read is 0 or +-1 hop (64 B/cyc; +-2 hop is 47 B/cyc).
constexpr int mt_col(int c, int u, int pool) {
  return pool == 1 ? c : pool == 2 ? (c == 1 ? 1 - u : (u == 0 ? c : 1)) : (c + u) % 3;
}
constexpr int seg_off_of(int c, int u, int pool) {
  return pool == 1 ? 0 : pool == 2 ? (c == 1 ? 1 - u : u) : (c + u) % 3;
}
constexpr int load_seg_off(int c, int pool) {
  return pool == 1 ? 0 : pool == 2 ? (c == 1 ? 1 : 0) : c;
}

/// One op of a column's mem tile: mask 0 = write the word, else mask write; mask kLockFree / kLockReady: set the value of the
/// lock `free` / `ready` of W buffer `offset`, kLockYFree / kLockYFull: of y group buffer `offset` (by name).
struct Wr {
  uint32_t offset, value, mask;
};
inline constexpr uint32_t kLockFree = 0xF0000001u, kLockReady = 0xF0000002u, kLockYFree = 0xF0000003u, kLockYFull = 0xF0000004u;

/// The mem tile of a call: [y group buffers | x block (+ core bank-skew pad) x x_bufs | W buffers] (int32 offsets in the buffer).
/// x_bufs 2: two x blocks, so the x of the next wave loads while the cores work on this one.
struct Arena {
  uint32_t steps_a, steps_b, steps_c, half_steps, ha, hb, hc, pitch, seg, skew, y_words, x_at, x_words, x_bufs, w_words, w_end;
  int w_mode; // 0: standard mm; 1: w_bcast whole-panel ring; 2: w_bcast 2-panel ping-pong; 6: w_bcast 6-piece 1-panel ping-pong; 3: w_bcast 3-piece 1-panel
  uint32_t w_off[6];
  uint32_t w_at(int j) const { return w_mode ? w_off[j] : x_at + x_bufs * x_words + (uint32_t)j * w_words; }
  bool fits(int w_bufs) const { return (w_mode ? w_end : w_at(w_bufs)) <= MT_WORDS; }
};
inline Arena arena(const Image &q, const Split &s, const Layout &lay, int group, int y_bufs, int pool = 1, bool allow_skew = true,
                   int x_bufs = 1) {
  Arena a{};
  a.x_bufs = (uint32_t)x_bufs;
  const uint32_t steps = (uint32_t)lay.steps;
  if (s.parts == 1) {
    a.steps_a = a.steps_b = a.steps_c = steps;
  } else if (s.parts == 2) {
    a.steps_a = (steps + 1) / 2;
    a.steps_b = steps - a.steps_a;
  } else {
    a.steps_a = (steps + 2) / 3;
    a.steps_b = (steps - a.steps_a + 1) / 2;
    a.steps_c = steps - a.steps_a - a.steps_b;
  }
  a.pitch = steps * (K_INNER / 2);
  a.seg = 64u * (uint32_t)(q.rows * s.passes);
  // Spec 6.2.2.1: 24-bank Skewed Storage has period 576 lines (9 steps x 64 rows). When steps % 9 == 0, all 4 cores
  // collide on the same bank unless shifted by 1 line (16 words = 64 B) per core block.
  a.skew = (allow_skew && s.passes == 1 && lay.xp == 1 && q.rows > 1 && (steps % 9u) == 0) ? 16u : 0u;
  a.y_words = (uint32_t)pool * a.seg * (uint32_t)group * (uint32_t)(q.n_out / 2);
  a.x_at = (uint32_t)y_bufs * a.y_words;
  a.x_words = a.seg * a.pitch + (uint32_t)(q.rows - 1) * a.skew;
  a.w_words = a.steps_a * STEP_WORDS;
  if (q.w_bcast) {
    const uint32_t x_end = a.x_at + a.x_words;
    if (s.parts == 1) {
      a.w_mode = 1;
      for (int k = 0; k < 3; ++k) a.w_off[2 * k] = a.w_off[2 * k + 1] = x_end + (uint32_t)k * steps * STEP_WORDS;
      a.w_end = x_end + 3u * steps * STEP_WORDS;
    } else if (x_end + 2u * steps * STEP_WORDS <= MT_WORDS) {
      a.w_mode = 2;
      const uint32_t st_p[3] = {a.steps_a, a.steps_b, a.steps_c};
      uint32_t cur = x_end;
      for (int k = 0; k < 3; ++k)
        for (int sl = 0; sl < 2; ++sl) a.w_off[2 * k + sl] = cur, cur += st_p[k] * STEP_WORDS;
      a.w_end = cur;
    } else if (s.passes == 1 && steps >= 6 && (steps % 2u) == 0) {
      a.w_mode = 6;
      a.half_steps = steps / 2u;
      a.ha = (a.half_steps + 2u) / 3u;
      a.hb = (a.half_steps - a.ha + 1u) / 2u;
      a.hc = a.half_steps - a.ha - a.hb;
      const uint32_t hp[3] = {a.ha, a.hb, a.hc};
      uint32_t cur = x_end;
      for (int k = 0; k < 3; ++k)
        for (int sl = 0; sl < 2; ++sl) a.w_off[2 * k + sl] = cur, cur += hp[k] * STEP_WORDS;
      a.w_end = cur;
    } else {
      a.w_mode = 3;
      const uint32_t st_p[3] = {a.steps_a, a.steps_b, a.steps_c};
      uint32_t cur = x_end;
      for (int k = 0; k < 3; ++k) a.w_off[2 * k] = a.w_off[2 * k + 1] = cur, cur += st_p[k] * STEP_WORDS;
      a.w_end = cur;
    }
  }
  return a;
}

/// The ops of a call on the mem tile of column `col`, in order: the channel resets (assert, then release), the lock values, the BD
/// words that depend on the call, the task pushes. `pool` (1..3): mem tiles sharing one W stream; `wave_y`: TLAST-suppressed wave y runs.
/// x_bufs 2 (2 W buffers, pool 1 or 2): the x S2MM BDs go through both x blocks in turn (BDs 0, 1 and 2, 3), each x replay channel has
/// two chains of turns (BDs 0.. for x block 0, T.. for x block 1, T = the turns) and no task: the host pushes one each wave.
inline std::vector<Wr> mem_tile_writes(const Image &q, const Split &s, const Layout &lay, int group, int rows_in, int rows_out, int w_bufs, int y_bufs,
                                       int col = 0, int pool = 1, bool load_x = true, bool wave_y = false, int x_bufs = 1) {
  const bool use_skew = rows_in == 0 && (!std::getenv("MM_SKEW") || std::atoi(std::getenv("MM_SKEW")) != 0);
  const Arena a = arena(q, s, lay, group, y_bufs, pool, use_skew, x_bufs);
  if (w_bufs < (q.w_bcast ? W_BUFS_MAX : W_BUFS_MIN) || w_bufs > W_BUFS_MAX || y_bufs < 1 || y_bufs > Y_BUFS_MAX || pool < 1 || pool > POOL_MAX || !a.fits(w_bufs))
    throw std::invalid_argument(std::format("mm: {} W buffers and {} y buffers (pool {}) do not fit", w_bufs, y_bufs, pool));
  if (x_bufs == 2 && (q.w_bcast || w_bufs != W_BUFS_MIN || pool > 2))
    throw std::invalid_argument(std::format("mm: 2 x blocks need 2 W buffers and pool 1 or 2 ({} W buffers, pool {})", w_bufs, pool));
  const uint32_t hw = (uint32_t)lay.head_words(), kw = (uint32_t)lay.x_words(), P = (uint32_t)s.passes, R = (uint32_t)q.rows;
  const uint32_t T = (uint32_t)q.y_tile_words, G = (uint32_t)group, half = (uint32_t)q.n_out / 2, pitch = a.pitch, skew = a.skew;
  const uint32_t seg = rows_in ? (uint32_t)rows_in : a.seg, lb = kLocalBase;
  struct Turn {
    int buf, first, steps, u, pass_idx;
    bool acq, rel;
  };
  std::vector<Turn> turns;
  if (q.w_bcast) {
    const uint32_t st_p[3] = {a.steps_a, a.steps_b, a.steps_c};
    const uint32_t fi_p[3] = {0, s.parts == 3 ? a.steps_a : 0, s.parts == 3 ? a.steps_a + a.steps_b : 0};
    if (a.w_mode == 2) {
      for (int sl = 0; sl < 2; ++sl) {
        if (s.passes == 2) {
          for (int p_i = 0; p_i < 2; ++p_i)
            for (int k = 0; k < 3; ++k) turns.push_back({2 * k + sl, (int)fi_p[k], (int)st_p[k], 0, p_i, p_i == 0, p_i == 1});
        } else {
          for (int k = 0; k < 3; ++k) turns.push_back({2 * k + sl, (int)fi_p[k], (int)st_p[k], 0, -1, true, true});
        }
      }
    } else if (a.w_mode == 6) {
      const uint32_t hp[3] = {a.ha, a.hb, a.hc};
      const uint32_t fh[3] = {0, a.ha, a.ha + a.hb};
      for (int sl = 0; sl < 2; ++sl)
        for (int k = 0; k < 3; ++k)
          turns.push_back({2 * k + sl, (int)(sl * a.half_steps + fh[k]), (int)hp[k], 0, -1, true, true});
    } else if (s.parts == 3 && s.passes == 2) {
      for (int p_i = 0; p_i < 2; ++p_i)
        for (int k = 0; k < 3; ++k) turns.push_back({2 * k, (int)fi_p[k], (int)st_p[k], 0, p_i, p_i == 0, p_i == 1});
    } else {
      for (int k = 0; k < 3; ++k) turns.push_back({2 * k, (int)fi_p[k], (int)st_p[k], 0, -1, true, true});
    }
  } else if (s.parts == 1) {
    for (int j = 0; j < w_bufs; ++j)
      for (int u = 0; u < pool; ++u) turns.push_back({j, 0, (int)a.steps_a, u, -1, u == 0, u + 1 == pool});
  } else if (pool == 1) {
    for (int t = 0; t < std::lcm(w_bufs, 2); ++t)
      turns.push_back({t % w_bufs, (t % 2) * (int)a.steps_a, (int)(t % 2 ? a.steps_b : a.steps_a), 0, -1, true, true});
  } else {
    for (int u = 0; u < pool; ++u) {
      turns.push_back({0, 0, (int)a.steps_a, u, -1, u == 0, u + 1 == pool});
      turns.push_back({1, (int)a.steps_a, (int)a.steps_b, u, -1, u == 0, u + 1 == pool});
    }
  }
  std::vector<Wr> w;
  std::vector<uint32_t> ctrl;
  if (load_x) ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_X));
  if (q.w_bcast) {
    for (int k = 0; k < 3; ++k) ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_W_BCAST[k]));
  } else {
    ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_WA)), ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_WB));
  }
  for (int r = 0; r < q.rows; ++r) ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_X[r]));
  ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_W));
  for (int r = 0; r < q.rows; ++r) ctrl.push_back(mt_s2mm_ctrl(MT_S2MM_Y0 + r));
  ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_Y));
  for (uint32_t c : ctrl) w.push_back({c, 2, 2});
  for (uint32_t c : ctrl) w.push_back({c, 0, 2});
  const int w_lks = q.w_bcast ? W_LOCKS_BCAST : W_BUFS_MAX;
  for (int j = 0; j < w_lks; ++j) w.push_back({(uint32_t)j, (uint32_t)q.tokens, kLockFree}), w.push_back({(uint32_t)j, 0, kLockReady});
  for (int j = 0; j < Y_BUFS_MAX; ++j) w.push_back({(uint32_t)j, R, kLockYFree}), w.push_back({(uint32_t)j, 0, kLockYFull});
  for (uint32_t b = 0; load_x && b < (uint32_t)x_bufs; ++b) {
    // x block b: BD 2 b the head columns, BD 2 b + 1 the rows; the rows BD goes on to the head BD of the other block (or itself)
    const uint32_t xp = (uint32_t)lay.xp, pw = (uint32_t)lay.pw, x_base = lb + a.x_at + b * a.x_words, other = (b + 1) % (uint32_t)x_bufs;
    if (hw) {
      const uint32_t h_bd = mt_s2mm_bd(MT_S2MM_X, (int)(2 * b));
      w.push_back({h_bd, x_base, 0});
      w.push_back({h_bd + 4, bd_w1(0, seg * hw), 0});
      w.push_back({h_bd + 12, pitch, 0});
      if (skew) {
        w.push_back({h_bd + 16, 64u * pitch + skew, 0});
        w.push_back({h_bd + 36, 64u << 19 | hw << 5, 0});
        w.push_back({h_bd + 40, (2 * b + 1) << 27 | 1u << 26 | R << 14, 0});
      } else {
        w.push_back({h_bd + 16, 1, 0});
        w.push_back({h_bd + 36, seg << 19 | hw << 5, 0});
        w.push_back({h_bd + 40, (2 * b + 1) << 27 | 1u << 26, 0});
      }
      // block 1's BDs are not in the design: their other words too
      for (uint32_t word : {8u, 20u, 24u, 28u, 32u})
        if (b) w.push_back({h_bd + word, 0, 0});
    }
    const uint32_t x_bd = mt_s2mm_bd(MT_S2MM_X, (int)(2 * b + 1)), x_next = hw ? 2 * other : 2 * other + 1;
    w.push_back({x_bd, x_base + hw, 0});
    w.push_back({x_bd + 4, bd_w1(0, seg * kw), 0});
    if (skew) {
      w.push_back({x_bd + 12, pitch, 0});
      w.push_back({x_bd + 16, 64u * pitch + skew, 0});
      w.push_back({x_bd + 36, 64u << 19 | pw << 5, 0});
      w.push_back({x_bd + 40, x_next << 27 | 1u << 26 | R << 14, 0});
    } else if (xp == 1) {
      w.push_back({x_bd + 12, pitch, 0});
      w.push_back({x_bd + 16, 1, 0});
      w.push_back({x_bd + 36, seg << 19 | pw << 5, 0});
      w.push_back({x_bd + 40, x_next << 27 | 1u << 26, 0});
    } else {
      w.push_back({x_bd + 12, pw, 0});
      w.push_back({x_bd + 16, pitch, 0});
      w.push_back({x_bd + 36, xp << 19 | pw << 5, 0});
      w.push_back({x_bd + 40, x_next << 27 | 1u << 26 | seg << 14, 0});
    }
    for (uint32_t word : {8u, 20u, 24u, 28u, 32u})
      if (b) w.push_back({x_bd + word, 0, 0});
  }
  if (q.w_bcast) {
    const uint32_t st_p[3] = {a.w_mode == 6 ? a.ha : a.steps_a, a.w_mode == 6 ? a.hb : a.steps_b, a.w_mode == 6 ? a.hc : a.steps_c};
    const bool pp_w = (a.w_mode == 2 || a.w_mode == 6);
    for (int k = 0; k < 3; ++k) {
      if (pp_w) {
        for (int sl = 0; sl < 2; ++sl) {
          const uint32_t at = mt_s2mm_bd(MT_S2MM_W_BCAST[k], sl), jb = (uint32_t)(2 * k + sl);
          const uint32_t lk_in = bd_w2(true, kMtLockBase + (uint32_t)MT_WFREE_ID0 + jb, (uint32_t)q.tokens, kMtLockBase + (uint32_t)MT_WREADY_ID0 + jb);
          w.push_back({at, lb + a.w_at((int)jb), 0});
          w.push_back({at + 4, bd_w1((uint32_t)q.tokens, st_p[k] * STEP_WORDS), 0});
          w.push_back({at + 8, lk_in, 0});
          w.push_back({at + 40, (uint32_t)(1 - sl) << 27 | 1u << 26, 0});
        }
      } else {
        const uint32_t at = mt_s2mm_bd(MT_S2MM_W_BCAST[k], 0), jb = (uint32_t)(2 * k);
        const uint32_t lk_in = bd_w2(true, kMtLockBase + (uint32_t)MT_WFREE_ID0 + jb, (uint32_t)q.tokens, kMtLockBase + (uint32_t)MT_WREADY_ID0 + jb);
        w.push_back({at, lb + a.w_at((int)jb), 0});
        w.push_back({at + 4, bd_w1((uint32_t)q.tokens, st_p[k] * STEP_WORDS), 0});
        w.push_back({at + 8, lk_in, 0});
        w.push_back({at + 40, 1u << 26, 0});
      }
    }
  } else {
    const int ring = w_bufs / std::gcd(w_bufs, 2);
    for (int side = 0; side < 2; ++side)
      for (int i = 0; i < ring; ++i) {
        const uint32_t at = mt_s2mm_bd(side ? MT_S2MM_WB : MT_S2MM_WA, i);
        w.push_back({at, lb + a.w_at((2 * i + side) % W_BUFS_MAX), 0});
        w.push_back({at + 4, bd_w1((uint32_t)q.tokens, (side ? a.steps_b : a.steps_a) * STEP_WORDS), 0});
        w.push_back({at + 40, (uint32_t)((i + 1) % ring) << 27 | 1u << 26, 0});
      }
  }
  for (size_t t = 0; t < turns.size(); ++t) {
    const Turn &tr = turns[t];
    const uint32_t P_bd = tr.pass_idx >= 0 ? 1u : P;
    const uint32_t pass_off = tr.pass_idx > 0 ? (uint32_t)tr.pass_idx * R * 64u * pitch : 0u;
    const uint32_t wo = mt_mm2s_bd(MT_MM2S_W, (int)t), next = (uint32_t)((t + 1) % turns.size()) << 27 | 1u << 26, st = (uint32_t)tr.steps;
    const uint32_t wr_id = kMtLockBase + (uint32_t)MT_WREADY_ID0 + (uint32_t)tr.buf;
    const uint32_t wf_id = kMtLockBase + (uint32_t)MT_WFREE_ID0 + (uint32_t)tr.buf;
    const uint32_t w_lk = bd_w2(tr.acq, wr_id, tr.rel ? 1u : 0u, wf_id);
    w.push_back({wo, lb + a.w_at(tr.buf), 0});
    w.push_back({wo + 4, bd_w1(tr.acq ? 1u : 0u, P_bd * st * STEP_WORDS), 0});
    w.push_back({wo + 8, w_lk, 0});
    w.push_back({wo + 16, P_bd > 1 ? 0u : 1u, 0});
    w.push_back({wo + 36, st << 19 | (uint32_t)STEP_WORDS << 5, 0});
    w.push_back({wo + 40, next, 0});
    const uint32_t xb_base = mt_base(col, mt_col(col, tr.u, pool)), T_turns = (uint32_t)turns.size();
    for (uint32_t b = 0; b < (uint32_t)x_bufs; ++b) {
      // one x block: the ring of the turns; two: chain b (BDs b T ..), it ends at its last turn
      const uint32_t bd = b * T_turns + (uint32_t)t;
      const uint32_t x_next = x_bufs == 1 ? next : t + 1 < turns.size() ? (bd + 1) << 27 | 1u << 26 : 0u;
      for (uint32_t r = 0; r < R; ++r) {
        const uint32_t at = mt_mm2s_bd(MT_MM2S_X[r], (int)bd);
        w.push_back({at, xb_base + a.x_at + b * a.x_words + pass_off + r * (64u * pitch + skew) + (uint32_t)tr.first * (K_INNER / 2), 0});
        w.push_back({at + 4, bd_w1(tr.acq ? 1u : 0u, P_bd * st * 64u * (K_INNER / 2)), 0});
        w.push_back({at + 8, w_lk, 0});
        w.push_back({at + 12, pitch, 0});
        w.push_back({at + 20, P_bd > 1 ? R * 64u * pitch : 0u, 0});
        w.push_back({at + 40, x_next | st << 14, 0});
      }
    }
  }
  const uint32_t U = (uint32_t)pool;
  for (uint32_t r = 0; r < R; ++r)
    for (int j = 0; j < y_bufs; ++j) {
      const uint32_t at = mt_s2mm_bd(MT_S2MM_Y0 + (int)r, j), next_j = (uint32_t)((j + 1) % y_bufs);
      w.push_back({at, lb + (uint32_t)j * a.y_words + r * T, 0});
      w.push_back({at + 4, bd_w1(1, G * U * P * T), 0});
      w.push_back({at + 12, G * R * T, 0});
      w.push_back({at + 16, P * G * R * T, 0});
      w.push_back({at + 20, R * T, 0});
      w.push_back({at + 36, P << 19 | T << 5, 0});
      w.push_back({at + 40, next_j << 27 | 1u << 26 | U << 14, 0});
    }
  const uint32_t yrows = U > 1 ? U * a.seg : (rows_out ? (uint32_t)rows_out : a.seg);
  if (q.w_bcast && wave_y) {
    // 10 BDs (5 starting at y0, 5 at y1) for TLAST-suppressed wave runs: +0..+1 non-last pair, +2..+3 final pair, +4 final single.
    for (uint32_t s_par = 0; s_par < 2; ++s_par)
      for (uint32_t k = 0; k < 5; ++k) {
        const uint32_t bd_i = 5u * s_par + k, slot_j = y_bufs == 2 ? (s_par ^ (k & 1u)) : 0u;
        const uint32_t at = mt_mm2s_bd(MT_MM2S_Y, (int)bd_i);
        const uint32_t y_lk = bd_w2(true, kMtLockBase + (uint32_t)MT_YFULL_ID0 + slot_j, R, kMtLockBase + (uint32_t)MT_YFREE_ID0 + slot_j);
        const uint32_t supp = (k <= 2u) ? (1u << 31) : 0u;
        const uint32_t use_nxt = (k == 0u || k == 2u) ? 1u : 0u;
        const uint32_t nxt = k == 0u ? (5u * s_par + 1u) : k == 2u ? (5u * s_par + 3u) : 0u;
        w.push_back({at, lb + slot_j * a.y_words, 0});
        w.push_back({at + 4, bd_w1(R, yrows * G * half), 0});
        w.push_back({at + 8, y_lk, 0});
        w.push_back({at + 12, R * T, 0});
        w.push_back({at + 16, half, 0});
        w.push_back({at + 20, G * R * T, 0});
        w.push_back({at + 24, supp, 0});
        w.push_back({at + 36, G << 19 | half << 5, 0});
        w.push_back({at + 40, nxt << 27 | use_nxt << 26 | R * 64u << 14, 0});
      }
  } else {
    for (int j = 0; j < y_bufs; ++j) {
      const uint32_t at = mt_mm2s_bd(MT_MM2S_Y, j), next_j = (uint32_t)((j + 1) % y_bufs);
      const uint32_t y_lk = bd_w2(true, kMtLockBase + (uint32_t)MT_YFULL_ID0 + (uint32_t)j, R, kMtLockBase + (uint32_t)MT_YFREE_ID0 + (uint32_t)j);
      w.push_back({at, lb + (uint32_t)j * a.y_words, 0});
      w.push_back({at + 4, bd_w1(R, yrows * G * half), 0});
      w.push_back({at + 8, y_lk, 0});
      w.push_back({at + 12, R * T, 0});
      w.push_back({at + 16, half, 0});
      w.push_back({at + 20, G * R * T, 0});
      if (q.w_bcast) w.push_back({at + 24, 0u, 0});
      w.push_back({at + 36, G << 19 | half << 5, 0});
      w.push_back({at + 40, next_j << 27 | 1u << 26 | R * 64u << 14, 0});
    }
  }
  for (uint32_t c : ctrl) {
    if (q.w_bcast && wave_y && c == mt_mm2s_ctrl(MT_MM2S_Y)) continue;
    bool x_replay = false;
    for (int r = 0; r < q.rows; ++r) x_replay |= c == mt_mm2s_ctrl(MT_MM2S_X[r]);
    if (x_bufs == 2 && x_replay) continue; // the host pushes a task each wave (x_task)
    w.push_back({c + 4, c == mt_s2mm_ctrl(MT_S2MM_X) && !hw ? 1u : 0u, 0});
  }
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
using mm::bd_w2;
using mm::kLocalBase;
using mm::kMtLockBase;
using mm::mt_base;
using mm::mt_mm2s_bd;
using mm::mt_mm2s_ctrl;
using mm::mt_s2mm_bd;
using mm::mt_s2mm_ctrl;
using npu_utils::dma_dir;
namespace P0 = mm_k_img;

#define MMK_SAME(X) static_assert(mm_k_img::X == mm_glu_k_img::X)
MMK_SAME(ROWS); MMK_SAME(COLS); MMK_SAME(GROUP); MMK_SAME(SEG_ROWS); MMK_SAME(TOKENS); MMK_SAME(STEP_WORDS); MMK_SAME(HEAD_WORDS);
MMK_SAME(SLOTS); MMK_SAME(S_DIST_MAX); MMK_SAME(S_STREAM_MAX); MMK_SAME(MT_S2MM_X); MMK_SAME(MT_S2MM_WA); MMK_SAME(MT_S2MM_WB);
MMK_SAME(MT_S2MM_Y0); MMK_SAME(MT_MM2S_W); MMK_SAME(MT_MM2S_Y); MMK_SAME(WFREE_ID0); MMK_SAME(WREADY_ID0); MMK_SAME(XFREE_ID0);
MMK_SAME(XREADY_ID0); MMK_SAME(SHIM_BD_X); MMK_SAME(SHIM_BD_HEAD); MMK_SAME(SHIM_BD_WA); MMK_SAME(SHIM_BD_WB); MMK_SAME(SHIM_BD_OUT);
MMK_SAME(SHIM_MM2S_X); MMK_SAME(SHIM_MM2S_WA); MMK_SAME(SHIM_MM2S_WB); MMK_SAME(SHIM_S2MM_OUT); MMK_SAME(RTP_ACT_BITS);
MMK_SAME(RTP_TILES_BITS); MMK_SAME(MIN_STEPS);
#undef MMK_SAME
static_assert(P0::ACT_GELU == (int)Act::gelu && P0::ACT_SILU == (int)Act::silu && P0::ACT_SIGMOID == (int)Act::sigmoid);

inline constexpr int ROWS = P0::ROWS, COLS = P0::COLS, GROUP = P0::GROUP, SEG_ROWS = P0::SEG_ROWS, MEM_ROW = 1;
inline constexpr int MT_MM2S_X[4] = {P0::MT_MM2S_X[0], P0::MT_MM2S_X[1], P0::MT_MM2S_X[2], P0::MT_MM2S_X[3]};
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

inline constexpr int kSMax = std::min(mm_k_img::S_DIST_MAX, mm_glu_k_img::S_DIST_MAX);

/// The K parts of a call: P parts of C columns, part j at column j D, S = hs + C / 32 steps a part (sub x ws sub-chunks when S > S_DIST_MAX).
struct Parts {
  int P = 0, S = 0, C = 0, D = 0, hs = 0, sub = 1, ws = 0;
};
/// The least P S (>= MIN_STEPS) with S <= S_DIST_MAX (P <= 3), or P == 3 with sub x ws = S (up to K ~ 17280), else S_STREAM_MAX (P >= 4: any K).
inline Parts parts(int k, bool bias, int s_max = kSMax) {
  if (k < 32 || k % 2) throw std::invalid_argument(std::format("mm_k: K {} must be even and >= 32", k));
  const int hs = bias ? 1 : 0;
  Parts best;
  long best_cost = 0;
  for (int P = 1; P <= k / 32 + 6; ++P) {
    const int cap = P <= COLS ? s_max : std::min(s_max, P0::S_STREAM_MAX);
    for (int ps = 1; ps <= cap - hs; ++ps) {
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
      const bool dist = P <= COLS, best_dist = best.P && best.P <= COLS;
      if (best_dist && !dist) continue;
      if (!best.P || (dist && !best_dist) || cost < best_cost) best = {P, hs + ps, C, D, hs, 1, hs + ps}, best_cost = cost;
    }
  }
  if (best.P > COLS && s_max == kSMax) {
    // Sub-chunked 3-MemTile resident X (1 y buffer = 32768 words -> 736 step-units for 4 S + 3 ws): keeps X resident up to K ~ 17280.
    constexpr int kSubStepBudget = (P0::MT_BYTES / 4 - 32768) / (int)SW;
    long sub_best = 0;
    for (int ps = s_max - hs + 1; ps <= kSubStepBudget / ROWS - hs; ++ps) {
      const int S = hs + ps, C = 32 * ps;
      if (C > k) break;
      if ((k - C) % (COLS - 1)) continue;
      const int D = (k - C) / (COLS - 1);
      if (D % 2 || D > C || D <= 0) continue;
      int pick_sub = 0, pick_ws = 0;
      for (int sub = 2; sub <= 64 && sub <= S; ++sub) {
        if (S % sub) continue;
        const int ws = S / sub;
        if (ws >= 4 && ROWS * S + 3 * ws <= kSubStepBudget && 2 * COLS * sub <= 4095) {
          pick_sub = sub, pick_ws = ws;
          break;
        }
      }
      if (!pick_sub) continue;
      const long cost = (long)COLS * S;
      if (!sub_best || cost < sub_best) best = {COLS, S, C, D, hs, pick_sub, pick_ws}, sub_best = cost;
    }
  }
  if (!best.P) throw std::invalid_argument(std::format("mm_k: no K parts for K {}", k));
  return best;
}

/// A call: the image, the parts, the 256-row segments (NB), and the 4-panel groups (Q).
struct Plan {
  const Image *img = nullptr;
  Parts pt;
  int k = 0, L = 0, N = 0, panels = 0, NB = 0, Q = 0, units = 0;
  Act act = Act::none;
  bool bias = false;
  int grp_first[COLS + 1] = {};
  int col_first[COLS + 1] = {};
  bool dist_x() const { return pt.P <= COLS; }
  uint32_t panel_words() const { return (uint32_t)(pt.P * pt.S) * SW; }
  int block_row0(int b) const { return NB == 1 ? 0 : std::min(SEG_ROWS * b, L - SEG_ROWS); }
  int rows() const { return NB == 1 ? L : SEG_ROWS; }
  int unit_panel(int q) const { return panels <= GROUP ? 0 : std::min(GROUP * q, panels - GROUP); }
};

/// N: rows of W (GLU: gate and up together, panels of 32 gate over 32 up rows); rounded up to 64 (skinny N < 256 pads W to 4 panels).
inline Plan plan(int k, int L, int N, Act act, bool bias, bool glu) {
  Plan p;
  p.img = &kImages[glu ? 1 : 0];
  if (act == Act::sigmoid && glu) throw std::invalid_argument("mm_k: GLU does not support sigmoid");
  if (L < 1 || N < 1) throw std::invalid_argument("mm_k: L, N >= 1");
  p.pt = parts(k, bias);
  p.k = k, p.L = L, p.act = act, p.bias = bias;
  p.panels = mm::round_up(N, 64) / 64;
  p.N = p.panels * 64;
  if (p.panel_words() >= (1u << 22) || 2 * p.pt.P * p.pt.sub > 4095) throw std::invalid_argument("mm_k: panel or K parts above shim BD limits");
  p.NB = L <= SEG_ROWS ? 1 : (L + SEG_ROWS - 1) / SEG_ROWS;
  p.Q = (p.panels + GROUP - 1) / GROUP;
  p.units = p.NB * p.Q;
  for (int c = 0; c < COLS; ++c) {
    p.grp_first[c + 1] = p.grp_first[c] + p.Q / COLS + (c < p.Q % COLS);
    p.col_first[c + 1] = p.dist_x() ? p.NB * p.grp_first[c + 1] : p.col_first[c] + p.units / COLS + (c < p.units % COLS);
  }
  return p;
}

inline size_t weight_bytes(int k, int N, bool bias) {
  const Parts pt = parts(k, bias);
  const int w_panels = std::max(GROUP, mm::round_up(N, 64) / 64);
  return ((size_t)P0::HEAD_WORDS + (size_t)w_panels * pt.P * pt.S * SW) * 4;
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
  const int panels = std::max(GROUP, mm::round_up(N, 64) / 64);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int p = 0; p < panels; ++p)
    for (int u = 0; u < pt.sub; ++u)
      for (int j = 0; j < pt.P; ++j)
        for (int sw = 0; sw < pt.ws; ++sw) {
          const int s = u * pt.ws + sw;
          uint16_t *row_base = out + ((((size_t)p * pt.sub + u) * pt.P + j) * pt.ws + sw) * 64 * 32;
          for (int r = 0; r < 64; ++r) {
            uint16_t *row = row_base + r * 32;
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

/// The sequence of plan `p`. For P <= 3 (all K <= 9504), K-parts 0..P-1 of each 256-row segment live in MemTiles 0..P-1 and all
/// active columns read them via East/West inter-MEM ports (X read once per call, W read once per 256 rows). For P >= 4 (any K),
/// each column streams 256-row K-parts through 2 local x slots and 2 local W slots.
inline void emit(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0) {
  const Image &q = *p.img;
  const Parts &pt = p.pt;
  const uint32_t half = (uint32_t)q.n_out / 2, S = (uint32_t)pt.S, Pt = 16 * S, XS = S * SW, ch = (uint32_t)pt.C / 2, lb = kLocalBase;
  const uint32_t xs = x_stride ? (uint32_t)x_stride / 2 : (uint32_t)p.k / 2, y_row = (uint32_t)p.panels * half;
  const uint32_t ys = y_stride ? (uint32_t)y_stride / 2 : y_row, pw = p.panel_words(), rows = (uint32_t)p.rows(), hs = (uint32_t)pt.hs;
  if ((x_stride | y_stride) % 2 || xs < (uint32_t)p.k / 2 || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("mm_k: x_stride {} / y_stride {}: even, at least K {} / the y width {}, below 2^23 (a shim BD "
                                            "stride has 22 bits of words)", x_stride, y_stride, p.k, y_row * 2));
  auto lk = [](const char *name, int c, int i) { return std::format("{}_{}_{}", name, c, i); };

  if (p.dist_x()) {
    const uint32_t y_bufs_k = pt.sub > 1 ? 1u : 2u, T_w = (uint32_t)q.T;
    const uint32_t x_at = pt.sub > 1 ? (uint32_t)(q.x_at / 2) : (uint32_t)q.x_at;
    const uint32_t WS = (uint32_t)pt.ws, XS_w = WS * SW, w_base = x_at + ROWS * XS;
    auto w_at = [&](int j) { return w_base + (uint32_t)j * XS_w; };
    const int nt = std::lcm(3, pt.P);
    int most_grp = 0;
    for (int c = 0; c < COLS; ++c) most_grp = std::max(most_grp, p.grp_first[c + 1] - p.grp_first[c]);

    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (int c = 0; c < COLS; ++c) {
      const int grp_c = p.grp_first[c + 1] - p.grp_first[c];
      const bool has_x = c < pt.P, has_w = grp_c > 0;
      if (!has_x && !has_w) continue;
      auto w32 = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, MEM_ROW, off), v}); };
      std::vector<uint32_t> ctrl;
      if (has_x) ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_X));
      if (has_w) {
        ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_WA)), ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_WB));
        for (int r = 0; r < ROWS; ++r) ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_X[r])), ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_Y0 + r));
        ctrl.push_back(mt_mm2s_ctrl(P0::MT_MM2S_W)), ctrl.push_back(mt_mm2s_ctrl(P0::MT_MM2S_Y));
      }
      for (uint32_t a : ctrl) {
        set.push_back({seq.tile_addr(c, MEM_ROW, a), 2});
        w32(a, 0);
        starts.push_back({seq.tile_addr(c, MEM_ROW, a + 4), a == mt_s2mm_ctrl(P0::MT_S2MM_X) && !hs ? 2u : 0u});
      }
      if (has_x) {
        if (hs) {
          const uint32_t h = mt_s2mm_bd(P0::MT_S2MM_X, 0);
          w32(h, lb + x_at), w32(h + 4, bd_w1(0, rows * 16u)), w32(h + 8, 0), w32(h + 12, Pt);
          w32(h + 36, rows << 19 | 16u << 5), w32(h + 40, 2u << 27 | 1u << 26);
        }
        const uint32_t xb = mt_s2mm_bd(P0::MT_S2MM_X, 2), x_next = hs ? 0u : 2u;
        w32(xb, lb + x_at + 16u * hs), w32(xb + 4, bd_w1(0, rows * ch)), w32(xb + 8, 0), w32(xb + 12, Pt);
        w32(xb + 36, rows << 19 | ch << 5), w32(xb + 40, x_next << 27 | 1u << 26);
      }
      if (has_w) {
        for (int side = 0; side < 2; ++side)
          for (int i = 0; i < 3; ++i) {
            const int jb = (2 * i + side) % 3;
            const uint32_t at = mt_s2mm_bd(side ? P0::MT_S2MM_WB : P0::MT_S2MM_WA, i);
            const uint32_t lk_w = bd_w2(true, kMtLockBase + P0::WFREE_ID0 + jb, P0::TOKENS, kMtLockBase + P0::WREADY_ID0 + jb);
            w32(at, lb + w_at(jb)), w32(at + 4, bd_w1(P0::TOKENS, XS_w)), w32(at + 8, lk_w), w32(at + 40, (uint32_t)((i + 1) % 3) << 27 | 1u << 26);
          }
        for (int t = 0; t < nt; ++t) {
          const int jb = t % 3, jp = t % pt.P;
          const uint32_t next = (uint32_t)((t + 1) % nt) << 27 | 1u << 26;
          const uint32_t lk_r = bd_w2(true, kMtLockBase + P0::WREADY_ID0 + jb, 1, kMtLockBase + P0::WFREE_ID0 + jb);
          const uint32_t wo = mt_mm2s_bd(P0::MT_MM2S_W, t);
          w32(wo, lb + w_at(jb)), w32(wo + 4, bd_w1(1, XS_w)), w32(wo + 8, lk_r), w32(wo + 40, next);
          const uint32_t xb_base = mt_base(c, jp);
          for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t at = mt_mm2s_bd(MT_MM2S_X[r], t);
            w32(at, xb_base + x_at + r * 64u * Pt), w32(at + 4, bd_w1(1, XS_w)), w32(at + 8, lk_r), w32(at + 12, Pt);
            w32(at + 24, pt.sub > 1 ? WS * 16u : 0u), w32(at + 28, 0u);
            w32(at + 40, next | WS << 14 | (uint32_t)(pt.sub - 1));
          }
        }
        const uint32_t g_out = (uint32_t)std::min(GROUP, p.panels);
        for (uint32_t r = 0; r < ROWS; ++r)
          for (uint32_t j = 0; j < y_bufs_k; ++j) {
            const uint32_t ay_in = mt_s2mm_bd(P0::MT_S2MM_Y0 + (int)r, (int)j), nxt_j = (j + 1u) % y_bufs_k;
            w32(ay_in, lb + j * GROUP * ROWS * T_w + r * T_w), w32(ay_in + 40, nxt_j << 27 | 1u << 26);
          }
        for (uint32_t j = 0; j < y_bufs_k; ++j) {
          const uint32_t at = mt_mm2s_bd(P0::MT_MM2S_Y, (int)j), nxt_j = (j + 1u) % y_bufs_k;
          w32(at + 4, bd_w1(ROWS, rows * g_out * half)), w32(at + 36, g_out << 19 | half << 5), w32(at + 40, nxt_j << 27 | 1u << 26 | rows << 14);
        }
        const uint32_t word = (uint32_t)(grp_c * p.NB) << (P0::RTP_ACT_BITS + P0::RTP_TILES_BITS) |
                              (uint32_t)GROUP << P0::RTP_ACT_BITS | (uint32_t)p.act;
        for (int r = 0; r < ROWS; ++r) {
          const std::string rtp = lk(P0::RTP_BUF_NAME, c, r);
          bds.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_PARAMS), word});
          bds.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_STEPS), (uint32_t)(pt.P * pt.S)});
        }
      }
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (int c = 0; c < COLS; ++c) {
      if (p.grp_first[c + 1] == p.grp_first[c]) continue;
      for (int j = 0; j < 3; ++j) seq.set_lock_value(lk(P0::WFREE_NAME, c, j), P0::TOKENS), seq.set_lock_value(lk(P0::WREADY_NAME, c, j), 0);
      for (int j = 0; j < 2; ++j) seq.set_lock_value(lk(P0::YFREE_NAME, c, j), ROWS), seq.set_lock_value(lk(P0::YFULL_NAME, c, j), 0);
    }
    seq.npu_write32_chain(starts);
    for (int c = 0; c < COLS; ++c)
      if (p.grp_first[c + 1] > p.grp_first[c])
        for (int r = 0; r < ROWS; ++r) seq.lock_release(lk(P0::GO_LOCK_NAME, c, r), 1);

    const uint32_t g_out = (uint32_t)std::min(GROUP, p.panels);
    const uint32_t w_pieces = 2u * (uint32_t)(pt.P * pt.sub), w_stride = 2u * XS_w, run = g_out * half;
    for (int b = 0; b < p.NB; ++b) {
      const uint32_t row0 = (uint32_t)p.block_row0(b);
      {
        std_ops::BdBatch bx(seq);
        for (int c = 0; c < pt.P; ++c) {
          const npu_utils::shim_channel xch{c, dma_dir::mm2s, P0::SHIM_MM2S_X};
          if (hs) bx.copy(xch, P0::SHIM_BD_HEAD, Dtype::i32, wb, 0, {1, 1, rows, 16}, {0, 0, 0, 1});
          bx.copy(xch, P0::SHIM_BD_X, Dtype::i32, x, row0 * xs + (uint32_t)c * ((uint32_t)pt.D / 2), {1, 1, rows, ch}, {0, 0, xs, 1}, true);
        }
        bx.emit();
      }
      std::vector<int> flights(COLS, 0);
      for (int i = 0; i < most_grp; ++i) {
        for (int c = 0; c < COLS; ++c) {
          const int grp_c = p.grp_first[c + 1] - p.grp_first[c];
          if (i < grp_c && flights[c] == P0::SLOTS)
            seq.npu_dma_wait({c, dma_dir::s2mm, P0::SHIM_S2MM_OUT}), --flights[c];
        }
        std_ops::BdBatch batch(seq);
        for (int c = 0; c < COLS; ++c) {
          const int qg = p.grp_first[c] + i, grp_c = p.grp_first[c + 1] - p.grp_first[c];
          if (i >= grp_c) continue;
          ++flights[c];
          const uint32_t slot = (uint32_t)i % P0::SLOTS, pg = (uint32_t)p.unit_panel(qg);
          batch.copy({c, dma_dir::s2mm, P0::SHIM_S2MM_OUT}, P0::SHIM_BD_OUT + slot, Dtype::i32, y, row0 * ys + pg * half,
                     {1, 1, rows, run}, {0, 0, ys, 1}, true);
          batch.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_WB}, P0::SHIM_BD_WB + slot, Dtype::i32, wb, P0::HEAD_WORDS + pg * pw + XS_w,
                     {1, w_pieces, WS, SW}, {0, w_stride, SW, 1});
          if (i > 0)
            batch.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_WA}, P0::SHIM_BD_WA + slot, Dtype::i32, wb, P0::HEAD_WORDS + pg * pw,
                       {1, w_pieces, WS, SW}, {0, w_stride, SW, 1});
        }
        batch.emit();
        if (i == 0) {
          for (int c = 0; c < pt.P; ++c) seq.npu_dma_wait({c, dma_dir::mm2s, P0::SHIM_MM2S_X});
          std_ops::BdBatch bwa(seq);
          for (int c = 0; c < COLS; ++c) {
            const int qg = p.grp_first[c], grp_c = p.grp_first[c + 1] - p.grp_first[c];
            if (grp_c == 0) continue;
            const uint32_t pg = (uint32_t)p.unit_panel(qg);
            bwa.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_WA}, P0::SHIM_BD_WA, Dtype::i32, wb, P0::HEAD_WORDS + pg * pw,
                     {1, w_pieces, WS, SW}, {0, w_stride, SW, 1});
          }
          bwa.emit();
        }
      }
      for (int c = 0; c < COLS; ++c)
        for (; flights[c] > 0; --flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, P0::SHIM_S2MM_OUT});
    }
    return;
  }

  // Streamed 2-slot local x mode (P >= 4: arbitrary K > 9504, no upper limit)
  const uint32_t x_blk = ROWS * XS;
  auto xa = [&](uint32_t s) { return (uint32_t)q.x_at + s * x_blk; };
  auto wa = [&](uint32_t s) { return (uint32_t)q.x_at + 2 * x_blk + s * XS; };
  std::vector<std::vector<int>> col_us(COLS);
  size_t most = 0;
  for (int c = 0; c < COLS; ++c) {
    for (int u = p.col_first[c]; u < p.col_first[c + 1]; ++u) col_us[c].push_back(u);
    most = std::max(most, col_us[c].size());
  }
  std::vector<uint32_t> ctrl = {mt_s2mm_ctrl(P0::MT_S2MM_X), mt_s2mm_ctrl(P0::MT_S2MM_WA), mt_s2mm_ctrl(P0::MT_S2MM_WB),
                                mt_mm2s_ctrl(P0::MT_MM2S_W), mt_mm2s_ctrl(P0::MT_MM2S_Y)};
  for (int r = 0; r < ROWS; ++r) ctrl.push_back(mt_s2mm_ctrl(P0::MT_S2MM_Y0 + r)), ctrl.push_back(mt_mm2s_ctrl(MT_MM2S_X[r]));
  std::vector<npu_utils::uc_write32> set, bds, starts;
  for (int c = 0; c < COLS; ++c) {
    if (col_us[c].empty()) continue;
    auto w32 = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, MEM_ROW, off), v}); };
    for (uint32_t a : ctrl) {
      set.push_back({seq.tile_addr(c, MEM_ROW, a), 2});
      w32(a, 0);
      starts.push_back({seq.tile_addr(c, MEM_ROW, a + 4), a == mt_s2mm_ctrl(P0::MT_S2MM_X) && !hs ? 2u : 0u});
    }
    for (uint32_t s = 0; s < 2; ++s) {
      if (hs) {
        const uint32_t h = mt_s2mm_bd(P0::MT_S2MM_X, (int)s);
        w32(h, lb + xa(s)), w32(h + 4, bd_w1(0, rows * 16u)), w32(h + 8, 0), w32(h + 12, Pt);
        w32(h + 36, rows << 19 | 16u << 5), w32(h + 40, (s + 1) << 27 | 1u << 26);
      }
      const uint32_t xb = mt_s2mm_bd(P0::MT_S2MM_X, 2 + (int)s);
      const uint32_t lk_xw = bd_w2(true, kMtLockBase + P0::XFREE_ID0 + s, ROWS, kMtLockBase + P0::XREADY_ID0 + s);
      w32(xb, lb + xa(s) + 16u * hs), w32(xb + 4, bd_w1(ROWS, rows * ch)), w32(xb + 8, lk_xw), w32(xb + 12, Pt);
      w32(xb + 36, rows << 19 | ch << 5), w32(xb + 40, (3 - s) << 27 | 1u << 26);
      const uint32_t lk_xr = bd_w2(true, kMtLockBase + P0::XREADY_ID0 + s, 1, kMtLockBase + P0::XFREE_ID0 + s);
      for (uint32_t r = 0; r < ROWS; ++r) {
        const uint32_t mb = mt_mm2s_bd(MT_MM2S_X[r], (int)s);
        w32(mb, lb + xa(s) + r * 64u * Pt), w32(mb + 4, bd_w1(1, XS)), w32(mb + 8, lk_xr), w32(mb + 12, Pt);
        w32(mb + 40, (1 - s) << 27 | 1u << 26 | S << 14);
      }
      const uint32_t at_w = mt_s2mm_bd(s ? P0::MT_S2MM_WB : P0::MT_S2MM_WA, 0);
      const uint32_t lk_ww = bd_w2(true, kMtLockBase + P0::WFREE_ID0 + s, 1, kMtLockBase + P0::WREADY_ID0 + s);
      w32(at_w, lb + wa(s)), w32(at_w + 4, bd_w1(1, XS)), w32(at_w + 8, lk_ww), w32(at_w + 40, 1u << 26);
      const uint32_t wo = mt_mm2s_bd(P0::MT_MM2S_W, (int)s);
      const uint32_t lk_wr = bd_w2(true, kMtLockBase + P0::WREADY_ID0 + s, 1, kMtLockBase + P0::WFREE_ID0 + s);
      w32(wo, lb + wa(s)), w32(wo + 4, bd_w1(1, XS)), w32(wo + 8, lk_wr), w32(wo + 40, (1 - s) << 27 | 1u << 26);
      const uint32_t g_out = (uint32_t)std::min(GROUP, p.panels);
      const uint32_t ay = mt_mm2s_bd(P0::MT_MM2S_Y, (int)s);
      w32(ay + 4, bd_w1(ROWS, rows * g_out * half)), w32(ay + 36, g_out << 19 | half << 5), w32(ay + 40, (1 - s) << 27 | 1u << 26 | rows << 14);
    }
    const uint32_t word = (uint32_t)col_us[c].size() << (P0::RTP_ACT_BITS + P0::RTP_TILES_BITS) |
                          (uint32_t)GROUP << P0::RTP_ACT_BITS | (uint32_t)p.act;
    for (int r = 0; r < ROWS; ++r) {
      const std::string rtp = lk(P0::RTP_BUF_NAME, c, r);
      bds.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_PARAMS), word});
      bds.push_back({seq.buffer_addr(rtp, P0::RTP_IDX_STEPS), (uint32_t)(pt.P * pt.S)});
    }
  }
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  for (int c = 0; c < COLS; ++c) {
    if (col_us[c].empty()) continue;
    for (int s = 0; s < 2; ++s) {
      seq.set_lock_value(lk(P0::XFREE_NAME, c, s), ROWS), seq.set_lock_value(lk(P0::XREADY_NAME, c, s), 0);
      seq.set_lock_value(lk(P0::WFREE_NAME, c, s), 1), seq.set_lock_value(lk(P0::WREADY_NAME, c, s), 0);
      seq.set_lock_value(lk(P0::YFREE_NAME, c, s), ROWS), seq.set_lock_value(lk(P0::YFULL_NAME, c, s), 0);
    }
  }
  seq.npu_write32_chain(starts);
  for (int c = 0; c < COLS; ++c)
    if (!col_us[c].empty())
      for (int r = 0; r < ROWS; ++r) seq.lock_release(lk(P0::GO_LOCK_NAME, c, r), 1);

  std::vector<int> runs(COLS, 0), x_flights(COLS, 0), y_flights(COLS, 0);
  if (hs) {
    std_ops::BdBatch bh(seq);
    for (int c = 0; c < COLS; ++c)
      if (!col_us[c].empty())
        bh.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_X}, P0::SHIM_BD_HEAD, Dtype::i32, wb, 0, {1, 2, rows, 16}, {0, 0, 0, 1});
    bh.emit();
  }
  const uint32_t g_out = (uint32_t)std::min(GROUP, p.panels);
  const uint32_t w_pieces = 2u * (uint32_t)pt.P, w_stride = 2u * XS, run = g_out * half;
  for (size_t i = 0; i < most; ++i) {
    for (int c = 0; c < COLS; ++c) {
      const std::vector<int> &us = col_us[c];
      if (i >= us.size()) continue;
      if (x_flights[c] == 2) seq.npu_dma_wait({c, dma_dir::mm2s, P0::SHIM_MM2S_X}), --x_flights[c];
      if (y_flights[c] == P0::SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, P0::SHIM_S2MM_OUT}), --y_flights[c];
    }
    std_ops::BdBatch batch(seq);
    for (int c = 0; c < COLS; ++c) {
      const std::vector<int> &us = col_us[c];
      if (i >= us.size()) continue;
      const npu_utils::shim_channel xch{c, dma_dir::mm2s, P0::SHIM_MM2S_X}, out{c, dma_dir::s2mm, P0::SHIM_S2MM_OUT};
      const int b = us[i] / p.Q, qq = us[i] % p.Q;
      const uint32_t at = (uint32_t)p.block_row0(b) * xs;
      batch.copy(xch, P0::SHIM_BD_X + runs[c] % 2, Dtype::i32, x, at, {GROUP, (uint32_t)pt.P, rows, ch}, {0, (uint32_t)pt.D / 2, xs, 1}, true);
      ++runs[c], ++x_flights[c];
      const uint32_t slot = (uint32_t)(i % P0::SLOTS), pg = (uint32_t)p.unit_panel(qq);
      batch.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_WA}, P0::SHIM_BD_WA + slot, Dtype::i32, wb, P0::HEAD_WORDS + pg * pw,
                 {1, w_pieces, S, SW}, {0, w_stride, SW, 1});
      batch.copy({c, dma_dir::mm2s, P0::SHIM_MM2S_WB}, P0::SHIM_BD_WB + slot, Dtype::i32, wb, P0::HEAD_WORDS + pg * pw + XS,
                 {1, w_pieces, S, SW}, {0, w_stride, SW, 1});
      batch.copy(out, P0::SHIM_BD_OUT + slot, Dtype::i32, y, (uint32_t)p.block_row0(b) * ys + pg * half, {1, 1, rows, run},
                 {0, 0, ys, 1}, true);
      ++y_flights[c];
    }
    batch.emit();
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
        bias(bias), glu(glu), x_stride(x_stride), y_stride(y_stride) { rerun = true; }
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

inline bool k_streamed(int k, bool bias) { return layout(k, bias).k_pad > (mm_img::STEPS_MAX - 1) * K_INNER; }

struct Plan {
  const Image *img = nullptr;
  const Split *split = nullptr;
  int group = 0;                // the y group of the call (panels): even, 4 .. split->group_max
  int w_bufs = 0, y_bufs = 0;   // W buffers (3 when they fit, else 2), y buffers (2 when they fit, else 1)
  int pool = 1;                 // mem tiles sharing one W stream via cyclic inter-MEM reads (1 .. POOL_MAX)
  int x_bufs = 1;               // x blocks in the mem tile: 2 loads the x of the next wave during this one (2 W buffers, pool <= 2)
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

/// The model time of a call on image `q`, split `s`, y group `g` (us), including `pool` (1..3) and `w_bcast` M-partitioned waves.
inline double cost_us(const Image &q, const Split &s, int g, int L, int panels, int k_pad, int pool = 1, Act act = Act::none, int y_bufs = 2) {
  const long seg_rows = 64L * q.rows * s.passes, segs = (L + seg_rows - 1) / seg_rows, groups = (panels + g - 1) / g;
  if (q.w_bcast) {
    const long wave_rows = COLS * seg_rows, full_waves = L / wave_rows, rem_rows = L % wave_rows;
    const double eff_panels = (double)(groups * g);
    const double tail_grp_pen = (panels % g) ? 18.0 : 0.0;
    const Layout lay_est = layout(k_pad, false);
    const Arena ar_est = arena(q, s, lay_est, g, y_bufs, 1);
    const bool w_ovlp = (ar_est.w_mode == 1 || ar_est.w_mode == 2 || ar_est.w_mode == 6);
    const double tile_ns = 1.70 * k_pad + (!q.glu && act != Act::none ? (act == Act::gelu ? 1950.0 : 1550.0) : q.glu ? 1450.0 : 0.0);
    auto wave_cost = [&](double r_col, int yb_w, int g_w, bool ovlp) {
      const double x_us = 48.0 + (3.0 * r_col * k_pad * 2.0) / 115e3;
      const double comp_us = 1e-3 * (r_col / 256.0) * eff_panels * tile_ns;
      const double w_us = (eff_panels * 64.0 * k_pad * 2.0) / 124e3;
      const double y_jump_us = ((eff_panels / std::max(1, g_w)) * 7.2) * (r_col / 256.0);
      const double y_data_us = (3.0 * r_col * eff_panels * q.n_out * 2.0) / 105e3;
      const double core_w = ovlp ? (std::max(comp_us, w_us) + 0.28 * std::min(comp_us, w_us)) : (comp_us + 0.85 * w_us);
      const double body = yb_w == 2 ? core_w + 0.70 * y_jump_us + std::max(0.0, y_data_us - 0.85 * core_w)
                                    : core_w + y_data_us + y_jump_us;
      return x_us + body + tail_grp_pen;
    };
    double total = 52.0 + (double)full_waves * wave_cost((double)seg_rows, y_bufs, g, w_ovlp);
    if (rem_rows > 0 || full_waves == 0) {
      double tail_r = (double)seg_rows;
      int tail_yb = y_bufs, tail_g = g;
      bool tail_ovlp = w_ovlp;
      if (full_waves > 0 && s.passes > 1 && rem_rows <= 768)
        tail_r = 256.0, tail_yb = 2, tail_g = std::min(panels, 16), tail_ovlp = true, total += 18.0;
      else if (full_waves > 0 && s.passes == 4 && rem_rows <= 1536 && k_pad <= 2048)
        tail_r = 512.0, tail_ovlp = true, total += 18.0;
      total += wave_cost(tail_r, tail_yb, tail_g, tail_ovlp);
    }
    return total;
  }
  const int gi = g < 4 ? 0 : (g - 4) / 2;
  // M-parallel skinny-N: when groups == 1 and segs > 1 (N = 64 or 128), segments distribute across all 3 columns.
  const long eff_segs = (groups == 1 && pool == 1 && segs > 1) ? (segs + COLS - 1) / COLS : segs;
  const double busy = (double)(((groups + COLS - 1) / COLS) * g);
  const double eff_p = pool > 1 ? 0.7 * busy + 0.3 * ((double)(groups * g) / COLS) : busy;
  const double rows = segs == 1 ? (double)L : (double)(eff_segs * seg_rows);
  double pn = s.cost_panel_ns[gi];
  if (s.passes == 2 && g == 6 && y_bufs == 2) pn = 180.0;
  // On dedicated AXI Intf 1 (S2MM 1), g = 8 emits 1 KiB contiguous Y bursts/row (~145 ns/64 rows vs 311 ns on shared S2MM 0).
  const double rn = (s.passes == 1 && g == 8 && !q.glu && y_bufs == 2) ? 145.0 : s.cost_row_ns[gi];
  const double seg_w = pn + s.cost_k_ns[gi] * k_pad / 2048.0;
  // Per-wave X DDR read cost (~8 us per 256 rows at K=2048) favors larger q.rows when skinny-N is X-dominated.
  const double x_wave_us = (panels < 4 ? 6.5 : 0.0) * (double)eff_segs * (k_pad / 2048.0);
  const long full_segs = L / seg_rows, waves = full_segs / pool, rem_full = full_segs % pool, tail_rows = L % seg_rows;
  const long w_reads = pool <= 1 ? eff_segs : waves + (rem_full > 0) + (tail_rows > 0);
  const long saved_reads = eff_segs - w_reads;
  const int phases = pool <= 1 ? 1 : (waves > 0) + (rem_full > 0) + (tail_rows > 0);
  const double alpha = (!q.glu && act != Act::none) ? 0.36 : q.glu ? 0.42 : (s.passes > 1 ? 0.28 : s.parts > 1 ? 0.18 : 0.54);
  const double save_ns = (double)saved_reads * alpha * seg_w;
  const double y_w = (double)pool * (double)seg_rows * (double)g * (double)(q.n_out / 2);
  const double yb1_pen = y_bufs == 1 ? 1100.0 * (double)w_reads * std::max(0.0, (y_w - 65536.0) / 32768.0) : 0.0;
  return s.cost_fixed_us[gi] + x_wave_us + 20.0 * std::max(0, phases - 1) +
         1e-3 * eff_p * (seg_w * eff_segs + rn * rows / 64.0 - save_ns + yb1_pen);
}

/// want_xbufs 2: take only the variants that hold 2 x blocks (2 W buffers, pool <= 2, no w_bcast); none: the plan of 1 x block.
inline Plan plan(int k, int L, int N, Act act = Act::none, bool bias = false, int force = -1, int force_group = 0, int force_wbufs = 0, bool glu = false,
                 int force_split = -1, int force_ybufs = 0, int want_xbufs = 1) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("mm: L {} and N {} must be positive", L, N));
  if (act == Act::sigmoid && glu) throw std::invalid_argument("mm: GLU does not support sigmoid");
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
  const bool allow_pool = !std::getenv("MM_POOL") || std::atoi(std::getenv("MM_POOL")) != 0;
  const int forced_pool = std::getenv("MM_POOL") ? std::atoi(std::getenv("MM_POOL")) : 0;
  const bool allow_wbcast = std::getenv("MM_WBCAST") && std::atoi(std::getenv("MM_WBCAST")) != 0;
  double best = 0;
  for (int xb = want_xbufs; xb >= 1 && !p.img; --xb)
  for (int i = 0; i < (int)std::size(kImages); ++i) {
    const Image &q = kImages[i];
    if ((force >= 0 && force != i) || (bool)q.glu != glu || p.lay.k_pad > q.k_cap) continue;
    if (q.w_bcast && (xb == 2 || (force < 0 && !allow_wbcast))) continue;
    if (q.w_bcast && force_wbufs == W_BUFS_MIN) continue;
    for (int si = 0; si < q.split_count; ++si) {
      const Split &s = q.splits[si];
      if (force_split >= 0 && force_split != si) continue;
      const int seg_r = 64 * q.rows * s.passes, full_segs = L / seg_r;
      std::vector<int> gs;
      if (q.w_bcast) {
        if (p.panels == 1) gs.push_back(1);
        else {
          if (s.passes > 1) gs.push_back(1);
          for (int g : {2, 4, 6, 8, 12, 16, 24, 32})
            if (g <= s.group_max && g <= p.panels) gs.push_back(g);
        }
      } else if (p.panels >= 4) {
        if (force_group == 2) gs.push_back(2);
        for (int g = 4; g <= s.group_max && g <= p.panels; g += 2) gs.push_back(g);
      } else if (p.panels == 2) {
        gs.push_back(2);
      } else if (s.parts == 2) {
        gs.push_back(1);
      }
      for (int g : gs) {
        if (force_group && force_group != g) continue;
        const int grps = (p.panels + g - 1) / g;
        const int max_u = (!q.w_bcast && allow_pool) ? std::min({xb == 2 ? 2 : POOL_MAX, COLS, grps, std::max(1, full_segs)}) : 1;
        for (int u = 1; u <= max_u; ++u) {
          if (!q.w_bcast && forced_pool > 0 && u != forced_pool && max_u >= forced_pool) continue;
          if (xb == 2 && force_wbufs > W_BUFS_MIN) continue;
          const int req_w = q.w_bcast ? W_BUFS_MAX : (force_wbufs ? force_wbufs : W_BUFS_MIN);
          const int req_y = force_ybufs ? force_ybufs : 1;
          if ((s.parts == 2 && u > 1 && req_w > 2) || !arena(q, s, p.lay, g, req_y, u, true, xb).fits(req_w)) {
            if (u == 1 && !arena(q, s, p.lay, g, 1, 1, true, xb).fits(q.w_bcast ? W_BUFS_MAX : W_BUFS_MIN)) break;
            continue;
          }
          const int max_w_u = (s.parts == 2 && u > 1) || xb == 2 ? W_BUFS_MIN : W_BUFS_MAX;
          const int wb_u = q.w_bcast ? W_BUFS_MAX : (force_wbufs ? force_wbufs : arena(q, s, p.lay, g, 1, u, true, xb).fits(max_w_u) ? max_w_u : W_BUFS_MIN);
          const int yb_u = force_ybufs ? force_ybufs : arena(q, s, p.lay, g, Y_BUFS_MAX, u, true, xb).fits(wb_u) ? Y_BUFS_MAX : 1;
          if (!q.w_bcast && !forced_pool && u > 1 && s.passes > 1 && (yb_u < 2 || u > 2)) continue;
          const double c = cost_us(q, s, g, L, p.panels, p.lay.k_pad, u, act, yb_u);
          if (!p.img || c < best || (c == best && g > p.group && p.split == &s && p.pool == u))
            p.img = &q, p.split = &s, p.group = g, p.pool = u, p.w_bufs = wb_u, p.y_bufs = yb_u, p.x_bufs = xb, best = c;
        }
      }
    }
  }
  if (!p.img) {
    if (force_wbufs || force_ybufs) {
      for (int i = 0; i < (int)std::size(kImages); ++i) {
        const Image &q = kImages[i];
        if ((force >= 0 && force != i) || (bool)q.glu != glu || p.lay.k_pad > q.k_cap) continue;
        if (q.w_bcast && force < 0 && !allow_wbcast) continue;
        for (int si = 0; si < q.split_count; ++si) {
          const Split &s = q.splits[si];
          if (force_split >= 0 && force_split != si) continue;
          std::vector<int> gs;
          if (p.panels >= 4) {
            for (int g = 4; g <= s.group_max && g <= p.panels; g += 2) gs.push_back(g);
          } else if (p.panels == 2) {
            gs.push_back(2);
          } else if (s.parts == 2) {
            gs.push_back(1);
          }
          for (int g : gs)
            if ((!force_group || force_group == g) && arena(q, s, p.lay, g, 1, 1).fits(W_BUFS_MIN))
              p.img = &q, p.split = &s, p.group = g, p.pool = 1, p.w_bufs = force_wbufs ? force_wbufs : W_BUFS_MIN,
              p.y_bufs = force_ybufs ? force_ybufs : 1;
        }
      }
    }
    if (!p.img) {
      int most = 0;
      for (const Image &q : kImages) most = std::max(most, q.k_cap);
      throw std::invalid_argument(std::format("mm: no image for K {} (padded {}), N {} ({} panels): the largest K of an image is {} (the mem tile holds the x "
                                              "block and the W buffers)", k, p.lay.k_pad, N, p.panels, most));
    }
  }
  const Image &q = *p.img;
  const Split &s = *p.split;
  if ((s.parts == 2 && p.pool > 1 && p.w_bufs > 2) || !arena(q, s, p.lay, p.group, p.y_bufs, p.pool, true, p.x_bufs).fits(p.w_bufs))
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

inline void pack_rows(int k, uint8_t *dst, const uint16_t *w, const uint16_t *bias, int n_bias, int N) {
  pack(k, bias != nullptr, dst, N, [&](int n, int kk) { return w[(size_t)n * k + kk]; }, bias, n_bias);
}

inline void pack_from_dequant(int k, uint8_t *dst, const uint16_t *wb, const uint16_t *bias, int n_bias, int N) {
  pack(k, bias != nullptr, dst, N,
       [&](int n, int kk) { return wb[(((size_t)(n / N_TILE) * (k / 32) + kk / 32) * N_TILE + n % N_TILE) * 32 + kk % 32]; }, bias, n_bias);
}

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

/// The x block of wave `wv` of a phase (from segment seg_start) on the x channel of each column that has the wave: the head
/// columns (from wb), then the rows (seg_eff rows; a short L repeats its rows). xs: words between the rows of x.
inline void push_x_wave(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, uint32_t xs, uint32_t seg_eff, int seg_start, int wv,
                        const int *col_waves, bool m_par, int U) {
  const Layout &lay = p.lay;
  const uint32_t x_row = (uint32_t)lay.x_words(), xp = (uint32_t)lay.xp, pw = (uint32_t)lay.pw;
  const int seg0 = seg_start + wv * (m_par ? COLS : U);
  std_ops::BdBatch bx(seq);
  for (int c = 0; c < COLS; ++c) {
    if (wv >= col_waves[c]) continue;
    const uint32_t s_idx = (uint32_t)(m_par ? seg0 + c : seg0 + load_seg_off(c, U));
    const uint32_t row0 = s_idx * (uint32_t)p.seg_rows, rows = std::min<uint32_t>(seg_eff, p.L - row0);
    const uint32_t again = seg_eff / rows, rest = seg_eff % rows;
    const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_X};
    if (lay.head_words() > 0) bx.linear(ch, SHIM_BD_HEAD, Dtype::i32, wb, 0, seg_eff * (uint32_t)lay.head_words());
    if (xp == 1) {
      bx.copy(ch, SHIM_BD_X, Dtype::i32, x, row0 * xs, {1, again, rows, x_row}, {0, 0, xs, 1}, rest == 0);
      if (rest) bx.copy(ch, SHIM_BD_X + 1, Dtype::i32, x, row0 * xs, {1, 1, rest, x_row}, {0, 0, xs, 1}, true);
    } else {
      bx.copy(ch, SHIM_BD_X, Dtype::i32, x, row0 * xs, {again, rows, xp, pw}, {0, xs, pw, 1}, rest == 0);
      if (rest) bx.copy(ch, SHIM_BD_X + 1, Dtype::i32, x, row0 * xs, {1, rest, xp, pw}, {0, xs, pw, 1}, true);
    }
  }
  bx.emit();
}

inline void emit(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0) {
  if (p.streamed) return mm_k::emit(seq, p.k_plan, x, wb, y, x_stride, y_stride);
  const Image &q = *p.img;
  const Layout &lay = p.lay;
  const uint32_t half_out = (uint32_t)q.n_out / 2;
  const uint32_t x_row = (uint32_t)lay.x_words(), xs = x_stride ? (uint32_t)x_stride / 2 : x_row;
  const uint32_t y_row = (uint32_t)p.panels * half_out, ys = y_stride ? (uint32_t)y_stride / 2 : y_row, run = (uint32_t)p.group * half_out;
  if ((x_stride | y_stride) % 2 || xs < x_row || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("mm: x_stride {} / y_stride {}: even, at least K {} / the y width {}, below 2^23 (a shim BD "
                                            "stride has 22 bits of words)", x_stride, y_stride, lay.k, y_row * 2));
  const uint32_t steps = (uint32_t)lay.steps, head = (uint32_t)HEAD_ROWS * (uint32_t)lay.head_words(), panel = steps * STEP_WORDS;
  const uint32_t parts = (uint32_t)p.split->parts, steps_a = parts == 1 ? steps : (steps + 1) / 2, steps_b = parts == 1 ? steps : steps - steps_a;
  const uint32_t w_pieces = (uint32_t)p.group * parts / 2;
  const uint32_t piece_stride = panel * 2 / parts;
  const uint32_t at_b = parts == 1 ? panel : steps_a * STEP_WORDS;
  const uint32_t xp = (uint32_t)lay.xp, pw = (uint32_t)lay.pw;
  const int trim_mode = std::getenv("MM_TRIM") ? std::atoi(std::getenv("MM_TRIM")) : 3;

  if (q.w_bcast) {
    auto run_wbcast_phase = [&](const Split &sp, int grp, int yb, int row_start, int rows_rem) {
      const int seg_r = 64 * q.rows * sp.passes, wave_r = COLS * seg_r;
      const int n_wv = std::max(1, (rows_rem + wave_r - 1) / wave_r);
      const bool wave_y = p.L >= seg_r;
      const int grps = (p.panels + grp - 1) / grp, n_full_grps = p.panels / grp;
      const bool has_tail_grp = (p.panels % grp) != 0;
      const uint32_t run_g = (uint32_t)grp * half_out;
      const Arena ar = arena(q, sp, lay, grp, yb, 1);

      std::vector<std::vector<Wr>> col_ws(COLS);
      std::vector<npu_utils::uc_write32> set, bds, starts;
      for (int c = 0; c < COLS; ++c) {
        col_ws[c] = mem_tile_writes(q, sp, lay, grp, 0, 0, W_BUFS_MAX, yb, c, 1, true, wave_y);
        std::set<uint32_t> resets;
        for (const Wr &w : col_ws[c])
          if (w.mask == 2) resets.insert(w.offset);
        for (const Wr &w : col_ws[c]) {
          const npu_utils::uc_write32 u = {seq.tile_addr(c, MEM_ROW, w.offset), w.value};
          if (w.mask == 2) (w.value ? set : bds).push_back(u);
          else if (!w.mask) (resets.count(w.offset - 4) ? starts : bds).push_back(u);
        }
        const uint32_t word = (uint32_t)(grps * n_wv) << (RTP_ACT_BITS + RTP_TILES_BITS) |
                              (uint32_t)(grp * sp.passes) << RTP_ACT_BITS | (uint32_t)p.act;
        for (int r = 0; r < q.rows; ++r) {
          const std::string rtp = std::format("{}_{}_{}", q.rtp_name, c, r);
          bds.push_back({seq.buffer_addr(rtp, RTP_IDX_PARAMS), word});
          bds.push_back({seq.buffer_addr(rtp, RTP_IDX_STEPS), steps});
        }
      }
      seq.npu_write32_chain(set);
      seq.npu_write32_chain(bds);
      for (int c = 0; c < COLS; ++c) {
        for (const Wr &w : col_ws[c])
          if (w.mask >= kLockFree && w.mask <= kLockYFull)
            seq.set_lock_value(std::format("{}_{}_{}", w.mask == kLockFree ? q.wfree_name : w.mask == kLockReady ? q.wready_name : w.mask == kLockYFree ? q.yfree_name : q.yfull_name, c, w.offset), w.value);
          else if (w.mask && w.mask != 2)
            seq.npu_maskwrite32(c, MEM_ROW, w.offset, w.value, w.mask);
      }
      seq.npu_write32_chain(starts);
      for (int c = 0; c < COLS; ++c)
        for (int r = 0; r < q.rows; ++r) seq.lock_release(std::format("{}_{}_{}", q.go_name, c, r), 1);

      uint32_t y_par[COLS] = {};
      int w_rot = 0;
      auto enqueue_y_run = [&](std_ops::BdBatch &bx, int c, int m) {
        const uint32_t sq = seq.tile_addr(c, MEM_ROW, mt_mm2s_ctrl(MT_MM2S_Y) + 4), s_p = y_par[c];
        if (m % 2 == 0) {
          const int pre = m / 2 - 1;
          if (pre > 0) bx.write(sq, ((uint32_t)(pre - 1) << 16) | (5u * s_p + 0u));
          bx.write(sq, 5u * s_p + 2u);
        } else {
          const int pre = (m - 1) / 2;
          if (pre > 0) bx.write(sq, ((uint32_t)(pre - 1) << 16) | (5u * s_p + 0u));
          bx.write(sq, 5u * s_p + 4u);
          y_par[c] ^= 1u;
        }
      };
      auto push_w_run = [&](std_ops::BdBatch &bw, uint32_t bd_id, int p_base, int m_panels) {
        if (sp.parts == 1) {
          for (int sc = 0; sc < COLS; ++sc) {
            const int off_p = (sc - w_rot + COLS) % COLS;
            const int cnt = off_p < m_panels ? (m_panels - 1 - off_p) / COLS + 1 : 0;
            if (cnt > 0)
              bw.copy({sc, dma_dir::mm2s, SHIM_MM2S_WA}, bd_id, Dtype::i32, wb, head + (uint32_t)(p_base + off_p) * panel,
                      {(uint32_t)cnt, 1, steps, STEP_WORDS}, {3u * panel, 0, STEP_WORDS, 1});
          }
          w_rot = (w_rot + m_panels) % COLS;
        } else if (ar.w_mode == 6) {
          const uint32_t hp[3] = {ar.ha, ar.hb, ar.hc};
          const uint32_t fh[3] = {0, ar.ha, ar.ha + ar.hb};
          for (int sc = 0; sc < COLS; ++sc)
            bw.copy({sc, dma_dir::mm2s, SHIM_MM2S_WA}, bd_id, Dtype::i32, wb, head + (uint32_t)p_base * panel + fh[sc] * STEP_WORDS,
                    {(uint32_t)m_panels, 2, hp[sc], STEP_WORDS}, {panel, ar.half_steps * STEP_WORDS, STEP_WORDS, 1});
        } else {
          const uint32_t st_p[3] = {ar.steps_a, ar.steps_b, ar.steps_c};
          const uint32_t off_s[3] = {0, ar.steps_a, ar.steps_a + ar.steps_b};
          for (int sc = 0; sc < COLS; ++sc)
            bw.copy({sc, dma_dir::mm2s, SHIM_MM2S_WA}, bd_id, Dtype::i32, wb, head + (uint32_t)p_base * panel + off_s[sc] * STEP_WORDS,
                    {(uint32_t)m_panels, 1, st_p[sc], STEP_WORDS}, {panel, 0, STEP_WORDS, 1});
        }
      };

      for (int wv = 0; wv < n_wv; ++wv) {
        uint32_t r0_col[COLS] = {};
        {
          std_ops::BdBatch bx(seq);
          auto x_copy_b = [&](const npu_utils::shim_channel &ch, uint32_t bd, uint32_t at, uint32_t ag, uint32_t rw, bool tok) {
            if (xp == 1) bx.copy(ch, bd, Dtype::i32, x, at, {1, ag, rw, x_row}, {0, 0, xs, 1}, tok);
            else bx.copy(ch, bd, Dtype::i32, x, at, {ag, rw, xp, pw}, {0, xs, pw, 1}, tok);
          };
          for (int c = 0; c < COLS; ++c) {
            r0_col[c] = wave_y ? (uint32_t)std::min(row_start + (wv * COLS + c) * seg_r, p.L - seg_r) : 0u;
            const uint32_t valid_r = wave_y ? (uint32_t)seg_r : (uint32_t)p.L;
            const uint32_t again = (uint32_t)seg_r / valid_r, rest = (uint32_t)seg_r % valid_r;
            const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X};
            if (head) bx.copy(xch, SHIM_BD_HEAD, Dtype::i32, wb, 0, {1, 1, (uint32_t)seg_r, (uint32_t)lay.head_words()}, {0, 0, 0, 1});
            x_copy_b(xch, SHIM_BD_X, r0_col[c] * xs, again, valid_r, rest == 0);
            if (rest) x_copy_b(xch, SHIM_BD_X + 1, r0_col[c] * xs, 1, rest, true);
            if (wave_y) {
              const npu_utils::shim_channel out{c, dma_dir::s2mm, SHIM_S2MM_OUT};
              if (n_full_grps > 0) {
                enqueue_y_run(bx, c, n_full_grps);
                bx.copy(out, SHIM_BD_OUT, Dtype::i32, y, r0_col[c] * ys,
                        {(uint32_t)n_full_grps, 1, (uint32_t)seg_r, run_g}, {run_g, 0, ys, 1}, !has_tail_grp);
              }
              if (has_tail_grp) {
                enqueue_y_run(bx, c, 1);
                bx.copy(out, SHIM_BD_OUT + 1, Dtype::i32, y, r0_col[c] * ys + (uint32_t)(p.panels - grp) * half_out,
                        {1, 1, (uint32_t)seg_r, run_g}, {0, 0, ys, 1}, true);
              }
            }
          }
          bx.emit();
        }
        for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::mm2s, SHIM_MM2S_X});
        {
          std_ops::BdBatch bw(seq);
          if (n_full_grps > 0) push_w_run(bw, SHIM_BD_WA, 0, n_full_grps * grp);
          if (has_tail_grp) push_w_run(bw, SHIM_BD_WA + 1, p.panels - grp, grp);
          bw.emit();
        }
        if (wave_y) {
          for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
        } else {
          std::vector<int> flights(COLS, 0);
          const uint32_t valid_r = (uint32_t)p.L, again_y = (uint32_t)seg_r / valid_r, rest_y = (uint32_t)seg_r % valid_r;
          for (int g = 0; g < grps; ++g) {
            for (int c = 0; c < COLS; ++c)
              if (flights[c] == SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT}), --flights[c];
            std_ops::BdBatch by(seq);
            const uint32_t slot = (uint32_t)g % SLOTS, pg = (uint32_t)std::min(g * grp, p.panels - grp), bd = SHIM_BD_OUT + 3 * slot;
            for (int c = 0; c < COLS; ++c) {
              ++flights[c];
              const npu_utils::shim_channel out{c, dma_dir::s2mm, SHIM_S2MM_OUT};
              const uint32_t y_at = pg * half_out;
              by.copy(out, bd, Dtype::i32, y, y_at, {again_y, 1, valid_r, run_g}, {0, 0, ys, 1}, !rest_y);
              if (rest_y) by.copy(out, bd + 2, Dtype::i32, y, y_at, {1, 1, rest_y, run_g}, {0, 0, ys, 1}, true);
            }
            by.emit();
          }
          for (int c = 0; c < COLS; ++c)
            for (; flights[c] > 0; --flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
        }
      }
    };

    const int wave_rows = COLS * p.seg_rows, full_waves = p.L / wave_rows, rem_rows = p.L % wave_rows;
    if (full_waves > 0 && rem_rows > 0 && p.split->passes > 1) {
      const Split *tail_sp = nullptr;
      if (rem_rows <= 768) tail_sp = &q.splits[2];
      else if (p.split->passes == 4 && rem_rows <= 1536 && arena(q, q.splits[1], lay, 1, 1, 1).fits(W_BUFS_MAX)) tail_sp = &q.splits[1];
      if (tail_sp) {
        int tail_g = p.panels == 1 ? 1 : 2;
        for (int g : {2, 4, 6, 8, 12, 16, 24, 32})
          if (g <= tail_sp->group_max && g <= p.panels && arena(q, *tail_sp, lay, g, Y_BUFS_MAX, 1).fits(W_BUFS_MAX)) tail_g = g;
        const int tail_yb = arena(q, *tail_sp, lay, tail_g, Y_BUFS_MAX, 1).fits(W_BUFS_MAX) ? Y_BUFS_MAX : 1;
        run_wbcast_phase(*p.split, p.group, p.y_bufs, 0, full_waves * wave_rows);
        run_wbcast_phase(*tail_sp, tail_g, tail_yb, full_waves * wave_rows, rem_rows);
        return;
      }
    }
    run_wbcast_phase(*p.split, p.group, p.y_bufs, 0, p.L);
    return;
  }

  auto run_phase = [&](int U, int seg_start, int n_waves, bool one_short_phase, bool m_par = false) {
    const bool trim = one_short_phase && (trim_mode & 1), trim_y = one_short_phase && (trim_mode & 2);
    const uint32_t seg_eff = trim ? (uint32_t)(p.L - seg_start * p.seg_rows) : (uint32_t)p.seg_rows;
    const uint32_t seg_y = trim_y ? (uint32_t)(p.L - seg_start * p.seg_rows) : (uint32_t)p.seg_rows;
    int col_g0[COLS] = {}, col_gc[COLS] = {}, col_waves[COLS] = {};
    int most_c = 0;
    for (int c = 0; c < COLS; ++c) {
      if (m_par) {
        const int rem = p.segs - seg_start - c;
        col_waves[c] = rem > 0 ? std::min(n_waves, (rem + COLS - 1) / COLS) : 0;
        col_g0[c] = 0;
        col_gc[c] = col_waves[c] > 0 ? 1 : 0;
      } else {
        col_g0[c] = p.col_first[c];
        col_gc[c] = p.col_first[c + 1] - p.col_first[c];
        col_waves[c] = col_gc[c] > 0 ? n_waves : 0;
      }
      most_c = std::max(most_c, col_gc[c]);
    }
    // 2 x blocks: the x of wave w + 1 loads during wave w (into the other block); the waves do not drain in between
    const bool dbl = p.x_bufs == 2 && !m_par && n_waves >= 2;
    std::vector<std::vector<Wr>> col_ws(COLS);
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (int c = 0; c < COLS; ++c) {
      if (col_waves[c] == 0) continue;
      col_ws[c] = mem_tile_writes(q, *p.split, lay, p.group, trim ? (int)seg_eff : 0, trim_y ? (int)seg_y : 0, p.w_bufs, p.y_bufs, c, U, true, false,
                                  dbl ? 2 : 1);
      std::set<uint32_t> resets;
      for (const Wr &w : col_ws[c])
        if (w.mask == 2) resets.insert(w.offset);
      for (const Wr &w : col_ws[c]) {
        const npu_utils::uc_write32 u = {seq.tile_addr(c, MEM_ROW, w.offset), w.value};
        if (w.mask == 2) (w.value ? set : bds).push_back(u);
        else if (!w.mask) (resets.count(w.offset - 4) ? starts : bds).push_back(u);
      }
      const uint32_t word = (uint32_t)(col_gc[c] * col_waves[c]) << (RTP_ACT_BITS + RTP_TILES_BITS) |
                            (uint32_t)(p.group * p.split->passes * U) << RTP_ACT_BITS | (uint32_t)p.act;
      for (int r = 0; r < q.rows; ++r) {
        const std::string rtp = std::format("{}_{}_{}", q.rtp_name, c, r);
        bds.push_back({seq.buffer_addr(rtp, RTP_IDX_PARAMS), word});
        bds.push_back({seq.buffer_addr(rtp, RTP_IDX_STEPS), steps});
      }
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (int c = 0; c < COLS; ++c) {
      if (col_waves[c] == 0) continue;
      for (const Wr &w : col_ws[c])
        if (w.mask >= kLockFree && w.mask <= kLockYFull)
          seq.set_lock_value(std::format("{}_{}_{}", w.mask == kLockFree ? q.wfree_name : w.mask == kLockReady ? q.wready_name : w.mask == kLockYFree ? q.yfree_name : q.yfull_name, c, w.offset), w.value);
        else if (w.mask && w.mask != 2)
          seq.npu_maskwrite32(c, MEM_ROW, w.offset, w.value, w.mask);
    }
    seq.npu_write32_chain(starts);
    for (int c = 0; c < COLS; ++c)
      if (col_waves[c] > 0)
        for (int r = 0; r < q.rows; ++r) seq.lock_release(std::format("{}_{}_{}", q.go_name, c, r), 1);

    // dbl: the x replay task of a column's core for wave w: the chain of x block w % 2 (T = 2 U turns), once for each 2 W pieces
    std::vector<npu_utils::uc_write32> x_tasks[2];
    for (int b = 0; dbl && b < 2; ++b)
      for (int c = 0; c < COLS; ++c) {
        if (col_waves[c] == 0) continue;
        const uint32_t repeats = (uint32_t)(col_gc[c] * p.group * p.split->parts / 2), start = (uint32_t)(b * 2 * U);
        for (int r = 0; r < q.rows; ++r)
          x_tasks[b].push_back({seq.tile_addr(c, MEM_ROW, mt_mm2s_ctrl(MT_MM2S_X[r]) + 4), (repeats - 1) << 16 | start});
      }
    std::vector<int> flights(COLS, 0);
    for (int wv = 0; wv < n_waves; ++wv) {
      const int seg0 = seg_start + wv * (m_par ? COLS : U);
      if (!dbl || wv == 0) push_x_wave(seq, p, x, wb, xs, seg_eff, seg_start, wv, col_waves, m_par, U);
      if (dbl && wv == 0) seq.npu_write32_chain(x_tasks[0]);
      for (int i = 0; i < most_c; ++i) {
        for (int c = 0; c < COLS; ++c) {
          if (wv < col_waves[c] && i < col_gc[c] && flights[c] == SLOTS)
            seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT}), --flights[c];
        }
        std_ops::BdBatch batch(seq);
        for (int c = 0; c < COLS; ++c) {
          if (wv >= col_waves[c] || i >= col_gc[c]) continue;
          const int g = col_g0[c] + i;
          ++flights[c];
          const npu_utils::shim_channel out{c, dma_dir::s2mm, SHIM_S2MM_OUT};
          // dbl: the waves do not drain, so the slots (shim BDs of y and W) go on from the wave before
          const uint32_t slot = (uint32_t)((dbl ? wv * col_gc[c] : 0) + i) % SLOTS, pg = (uint32_t)p.group_panel(g), bd = SHIM_BD_OUT + 3 * slot;
          if (U == 1) {
            const uint32_t s_cur = (uint32_t)(m_par ? seg0 + c : seg0);
            const uint32_t row0 = s_cur * (uint32_t)p.seg_rows, rows = std::min<uint32_t>(seg_eff, p.L - row0);
            const uint32_t again_y = seg_y / rows, rest_y = seg_y % rows, y_at = row0 * ys + pg * half_out;
            uint32_t turn = 1;
            if (rows < kSpreadRows)
              turn = std::min({again_y, kSpreadTurns, (uint32_t)(col_gc[c] - i), ((uint32_t)p.panels - pg) / (uint32_t)p.group});
            const uint32_t more = again_y % turn;
            batch.copy(out, bd, Dtype::i32, y, y_at, {again_y / turn, turn, rows, run}, {0, run, ys, 1}, !more && !rest_y);
            if (more) batch.copy(out, bd + 1, Dtype::i32, y, y_at, {1, more, rows, run}, {0, run, ys, 1}, !rest_y);
            if (rest_y) batch.copy(out, bd + 2, Dtype::i32, y, y_at, {1, 1, rest_y, run}, {0, 0, ys, 1}, true);
          } else {
            struct SegRun { int s0, cnt; };
            std::vector<SegRun> runs_y;
            for (int u = 0; u < U; ++u) {
              const int s_cur = seg0 + seg_off_of(c, u, U);
              if (!runs_y.empty() && runs_y.back().s0 + runs_y.back().cnt == s_cur) ++runs_y.back().cnt;
              else runs_y.push_back({s_cur, 1});
            }
            for (size_t ri = 0; ri < runs_y.size(); ++ri) {
              const uint32_t y_at = (uint32_t)(runs_y[ri].s0 * p.seg_rows) * ys + pg * half_out;
              batch.copy(out, bd + (uint32_t)ri, Dtype::i32, y, y_at, {1, 1, (uint32_t)(runs_y[ri].cnt * p.seg_rows), run}, {0, 0, ys, 1},
                         ri + 1 == runs_y.size());
            }
          }
          batch.copy({c, dma_dir::mm2s, SHIM_MM2S_WB}, SHIM_BD_WB + slot, Dtype::i32, wb, head + pg * panel + at_b,
                     {1, w_pieces, steps_b, STEP_WORDS}, {0, piece_stride, STEP_WORDS, 1});
          if (i > 0)
            batch.copy({c, dma_dir::mm2s, SHIM_MM2S_WA}, SHIM_BD_WA + slot, Dtype::i32, wb, head + pg * panel,
                       {1, w_pieces, steps_a, STEP_WORDS}, {0, piece_stride, STEP_WORDS, 1});
        }
        batch.emit();
        if (i == 0) {
          for (int c = 0; c < COLS; ++c)
            if (wv < col_waves[c]) seq.npu_dma_wait({c, dma_dir::mm2s, SHIM_MM2S_X});
          std_ops::BdBatch bwa(seq);
          for (int c = 0; c < COLS; ++c) {
            if (wv >= col_waves[c] || col_gc[c] == 0) continue;
            const uint32_t pg = (uint32_t)p.group_panel(col_g0[c]);
            const uint32_t slot = (uint32_t)(dbl ? wv * col_gc[c] : 0) % SLOTS;
            bwa.copy({c, dma_dir::mm2s, SHIM_MM2S_WA}, SHIM_BD_WA + slot, Dtype::i32, wb, head + pg * panel,
                     {1, w_pieces, steps_a, STEP_WORDS}, {0, piece_stride, STEP_WORDS, 1});
          }
          bwa.emit();
          if (dbl && wv + 1 < n_waves) {
            // wave w - 1 read the other x block: its last y group out means its x replays are done (all columns: pool reads)
            for (int c = 0; c < COLS; ++c)
              if (flights[c] > 1) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT}), --flights[c];
            push_x_wave(seq, p, x, wb, xs, seg_eff, seg_start, wv + 1, col_waves, m_par, U);
            seq.npu_write32_chain(x_tasks[(wv + 1) % 2]);
          }
        }
      }
      for (int c = 0; !dbl && c < COLS; ++c)
        for (; flights[c] > 0; --flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
    }
    for (int c = 0; c < COLS; ++c)
      for (; flights[c] > 0; --flights[c]) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
  };

  if (p.pool <= 1) {
    if (p.groups == 1 && p.segs > 1)
      run_phase(1, 0, (p.segs + COLS - 1) / COLS, false, true);
    else
      run_phase(1, 0, p.segs, p.segs == 1 && p.L < p.seg_rows);
  } else {
    const int full_segs = p.L / p.seg_rows, waves = full_segs / p.pool, rem_full = full_segs % p.pool;
    const bool has_tail = (p.L % p.seg_rows) != 0;
    int cur = 0;
    if (waves > 0) run_phase(p.pool, cur, waves, false), cur += waves * p.pool;
    if (rem_full > 0) {
      if (rem_full == 1 && has_tail) run_phase(1, cur, 2, false), cur += 2;
      else {
        run_phase(rem_full, cur, 1, false), cur += rem_full;
        if (has_tail) run_phase(1, cur, 1, true);
      }
    } else if (has_tail) {
      run_phase(1, cur, 1, true);
    }
  }
}

/// emit as an app's op (image mm/<the image of K, L, N, activation and bias>). bias: the weights have a bias (packed with it). glu: the GLU op (image
/// mm_glu): N is the gate and up rows together, y is [L][N / 2]; act none, gelu or silu. `glu_metadata` below is the short form.
struct metadata : npu_utils::npu_metadata {
  metadata(int k, int L, int N, Act act, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0, bool bias = false, int force = -1,
           int force_group = 0, int force_wbufs = 0, bool glu = false, int force_split = -1, int force_ybufs = 0, int x_bufs = 1)
      : npu_metadata(std::string("mm/") + plan(k, L, N, act, bias, force, force_group, force_wbufs, glu, force_split, force_ybufs, x_bufs).name(), seq_gen), k(k), L(L), N(N), act(act), x(x),
        wb(wb), y(y), x_stride(x_stride), y_stride(y_stride), bias(bias), force(force), force_group(force_group), force_wbufs(force_wbufs), glu(glu), force_split(force_split), force_ybufs(force_ybufs),
        x_bufs(x_bufs) { rerun = true; }
  int k, L, N;
  Act act;
  Bind x, wb, y;
  int x_stride, y_stride;
  bool bias;
  int force, force_group, force_wbufs;
  bool glu;
  int force_split, force_ybufs, x_bufs;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    emit(seq, plan(op.k, op.L, op.N, op.act, op.bias, op.force, op.force_group, op.force_wbufs, op.glu, op.force_split, op.force_ybufs, op.x_bufs), op.x, op.wb, op.y, op.x_stride, op.y_stride);
  }
};

/// The GLU op: y[L x N / 2] = act(gate) up, N = the gate and up rows together (a multiple of 64: 32 gate rows over 32 up rows a panel), act silu (the default),
/// gelu or none. Same buffers as `metadata`: wb from weight_bytes(k, N, bias) and pack_glu_rows.
struct glu_metadata : metadata {
  glu_metadata(int k, int L, int N, Bind x, Bind wb, Bind y, Act act = Act::silu, int x_stride = 0, int y_stride = 0, bool bias = false)
      : metadata(k, L, N, act, x, wb, y, x_stride, y_stride, bias, -1, 0, 0, true) {}
};

} // namespace mm
namespace mm_v {

using npu_utils::dma_dir;

enum class Act : int { none = mm_vp::ACT_NONE, gelu = mm_vp::ACT_GELU };

/// An image: the numbers of its params header as one record.
struct Image {
  const char *name;
  int k, parts, passes_max, steps, x_steps, piece_steps[3], rows_max, row_words, x_at, block_words;
};
#define VMM_IMAGE(P)                                                                                                       \
  Image {                                                                                                                  \
    P::PROGRAM, P::K, P::PARTS, P::PASSES_MAX, P::STEPS, P::X_STEPS, {P::PIECE_STEPS[0], P::PIECE_STEPS[1], P::PIECE_STEPS[2]}, \
        P::ROWS_MAX, P::ROW_WORDS, P::X_AT, P::BLOCK_WORDS                                                                  \
  }
inline const Image kImages[] = {VMM_IMAGE(mm_vp), VMM_IMAGE(mm_vt)};
#undef VMM_IMAGE

// The numbers that both images have the same
inline constexpr int COLS = mm_vp::COLS, CORES = mm_vp::CORES, STEP_WORDS = mm_vp::STEP_WORDS, HEAD_WORDS = mm_vp::HEAD_WORDS,
                     N_TILE = mm_vp::N_TILE, L_TILE = mm_vp::L_TILE, K_INNER = mm_vp::K_INNER, Y_TILE_WORDS = mm_vp::Y_TILE_WORDS,
                     MT_WORDS = mm_vp::MT_WORDS, MEM_ROW = 1;
inline constexpr int kGroupMax = 31, kGroupGood = 8; // the most panels of a y group; a group of this many panels writes y well
inline constexpr uint32_t kHeadBlockWords = (uint32_t)CORES * HEAD_WORDS; // the head tiles at the start of wb
inline constexpr double kWaveFixedUs = 30.0, kCyclesPerUs = 1200.0;       // the cost model of plan()
static_assert(mm_vt::BD_Y_LAST == mm_vp::BD_Y_LAST && mm_vt::BD_WOUT_RING == mm_vp::BD_WOUT_RING && mm_vt::MT_MM2S_W == mm_vp::MT_MM2S_W);

// Mem tile register map (as mm/host/mm_seq.hpp): BD i of a channel, the control register (reset = bit 1; + 4: the task queue).
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
/// Word 1 of a BD: acquire "greater or equal n" (7 bits, -n) and the length (words).
constexpr uint32_t bd_length(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }
/// A task: BD `bd`, `times` times.
constexpr uint32_t task(int bd, int times) { return (uint32_t)(times - 1) << 16 | (uint32_t)bd; }
inline constexpr uint32_t kUseNext = 1u << 26, kNoTlast = 1u << 31;

/// The image of K, or nullptr.
inline const Image *image_of(int k) {
  for (const Image &image : kImages)
    if (image.k == k) return &image;
  return nullptr;
}
inline bool holds(int k) { return image_of(k) != nullptr; }

/// A wave: the first row and the rows of each column, the tiles a core does for each W panel, the panels of a y group.
struct Wave {
  int row0[COLS], rows[COLS], passes, group;
};
/// The largest y group (panels) of a wave of `passes`: two group buffers after the x blocks of the passes.
/// A group is a multiple of `unit` panels (y in column blocks: a group holds whole blocks); 0: no group fits.
inline int group_of(const Image &image, int passes, int panels, int unit = 1) {
  const int free_words = MT_WORDS - image.x_at - CORES * passes * image.block_words;
  const int group = std::min({panels, kGroupMax, free_words / (2 * passes * CORES * Y_TILE_WORDS)});
  return group - group % unit;
}
struct Plan {
  const Image *image = nullptr;
  int L = 0, N = 0, panels = 0;
  Act act = Act::none;
  std::vector<Wave> waves;
  const char *name() const { return image->name; }
};

/// The waves of a call. `full` waves of `passes` tiles a core, then one wave with the rest: the least model time.
/// `y_block` > 0: y goes out in column blocks of `y_block` bf16 (emit), so a y group is whole blocks.
inline Plan plan(int k, int L, int N, Act act = Act::none, int y_block = 0) {
  Plan p;
  p.image = image_of(k);
  if (!p.image) throw std::invalid_argument(std::format("vmm: no image for K {}", k));
  if (N <= 0 || N % N_TILE || L < 1) throw std::invalid_argument(std::format("vmm: N {} must be a positive multiple of {}, L {} at least 1", N, N_TILE, L));
  p.L = L, p.N = N, p.panels = N / N_TILE, p.act = act;
  const int unit = y_block ? std::lcm(N_TILE, y_block) / N_TILE : 1;
  if (y_block < 0 || y_block % 2 || p.panels % unit || !group_of(*p.image, 1, p.panels, unit))
    throw std::invalid_argument(std::format("vmm: y_block {}: even, and N {} whole groups of {} panels that fit the mem tile", y_block, N, unit));
  const int tiles = (L + L_TILE - 1) / L_TILE, column_tiles = COLS * CORES;
  const double tile_us = (double)p.image->steps * 64 / kCyclesPerUs * (act == Act::gelu ? 1.9 : 1.0);
  int best_passes = 1;
  double best_us = 1e30;
  for (int passes = 1; passes <= p.image->passes_max; ++passes) {
    // more passes leave less room for y: a small y group writes short pieces of each row, and that DDR write is slow
    if (passes > 1 && group_of(*p.image, passes, p.panels, unit) < std::min(p.panels, kGroupGood)) break;
    const int full = tiles / (column_tiles * passes), rest = tiles - full * column_tiles * passes;
    const int rest_passes = (rest + column_tiles - 1) / column_tiles;
    const double us = full * (kWaveFixedUs + p.panels * passes * tile_us) + (rest ? kWaveFixedUs + p.panels * rest_passes * tile_us : 0.0);
    if (us < best_us) best_us = us, best_passes = passes;
  }
  for (int tile0 = 0; tile0 < tiles;) {
    const int wave_tiles = std::min(tiles - tile0, column_tiles * best_passes);
    Wave wave{};
    wave.passes = (wave_tiles + column_tiles - 1) / column_tiles;
    int row = tile0 * L_TILE;
    const int wave_end = std::min(L, row + wave_tiles * L_TILE);
    for (int c = 0; c < COLS; ++c) {
      const int want = L_TILE * (wave_tiles / COLS + (c < wave_tiles % COLS));
      wave.row0[c] = row, wave.rows[c] = std::min(want, wave_end - row);
      row += wave.rows[c];
      // a column with no rows does the rows of column 0 again (every column must move data: the W broadcast)
      if (wave.rows[c] == 0) wave.row0[c] = wave.row0[0], wave.rows[c] = wave.rows[0];
    }
    wave.group = group_of(*p.image, wave.passes, p.panels, unit);
    p.waves.push_back(wave);
    tile0 += wave_tiles;
  }
  return p;
}

/// The int32 offset in wb of shim stream `s` (after the head tiles), and its W pieces.
inline int stream_pieces(const Image &image, int panels, int s) { return image.parts == 1 ? (panels - s + 2) / 3 : panels; }
inline uint32_t stream_at(const Image &image, int panels, int s) {
  uint32_t at = kHeadBlockWords;
  for (int t = 0; t < s; ++t) at += (uint32_t)stream_pieces(image, panels, t) * image.piece_steps[t] * STEP_WORDS;
  return at;
}
inline size_t weight_bytes(int k, int N) {
  const Image *image = image_of(k);
  if (!image || N % N_TILE) throw std::invalid_argument(std::format("vmm: no image for K {} or N {} not a multiple of {}", k, N, N_TILE));
  return (size_t)stream_at(*image, N / N_TILE, 3) * 4;
}

/// The pack of wb: get(n, kk) is the bf16 (bits) of W[n][kk]; bias[n_bias] (zeros past it; nullptr: zeros).
/// The head tiles: 64 rows of (1, 0 x 31), one tile a core. Then stream 0, 1, 2. A piece is [step][64 n][32 k];
/// step 0 of a panel is the bias step (the bias in k 0), step s the k 32 (s - 1) .. of W.
template <class Get>
inline void pack(int k, uint8_t *dst, int N, Get get, const uint16_t *bias, int n_bias) {
  const Image &image = *image_of(k);
  const int panels = N / N_TILE;
  uint16_t *out = (uint16_t *)dst;
  std::memset(out, 0, (size_t)kHeadBlockWords * 4);
  for (int row = 0; row < CORES * L_TILE; ++row) out[(size_t)row * K_INNER] = 0x3f80; // 1.0
  uint32_t at[3];
  for (int s = 0; s < 3; ++s) at[s] = stream_at(image, panels, s);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int panel = 0; panel < panels; ++panel)
    for (int step = 0; step < image.steps; ++step) {
      // the stream of this step and the step index in the stream
      int s = panel % 3, local = (panel / 3) * image.steps + step;
      if (image.parts == 3) {
        s = step < image.piece_steps[0] ? 0 : step < image.piece_steps[0] + image.piece_steps[1] ? 1 : 2;
        const int first = s == 0 ? 0 : s == 1 ? image.piece_steps[0] : image.piece_steps[0] + image.piece_steps[1];
        local = panel * image.piece_steps[s] + step - first;
      }
      uint16_t *tile = out + 2 * ((size_t)at[s] + (size_t)local * STEP_WORDS);
      for (int r = 0; r < N_TILE; ++r) {
        uint16_t *row = tile + r * K_INNER;
        const int n = panel * N_TILE + r;
        if (step == 0) {
          std::memset(row, 0, K_INNER * 2);
          row[0] = bias && n < n_bias ? bias[n] : 0;
          continue;
        }
        for (int j = 0; j < K_INNER; ++j) row[j] = get(n, (step - 1) * K_INNER + j);
      }
    }
}
/// W as rows [N][k] bf16.
inline void pack_rows(int k, uint8_t *dst, const uint16_t *w, const uint16_t *bias, int n_bias, int N) {
  pack(k, dst, N, [&](int n, int kk) { return w[(size_t)n * k + kk]; }, bias, n_bias);
}

/// The sequence of a call.
/// `y_block` > 0 (the plan's): y in column blocks. Column n of row r is at y[(n / y_block) y_block_pitch + r y_block + n % y_block]:
/// each block of columns is a contiguous [rows][y_block] array (the reader of one block reads long runs). y_stride is not used then.
inline void emit(npu_utils::npu_sequence &seq, const Plan &p, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0, int y_block = 0,
                 int y_block_pitch = 0) {
  const Image &q = *p.image;
  const uint32_t row_words = (uint32_t)q.row_words, xs = x_stride ? (uint32_t)x_stride / 2 : row_words;
  const uint32_t y_width = (uint32_t)p.panels * (N_TILE / 2), ys = y_stride ? (uint32_t)y_stride / 2 : y_width;
  if ((x_stride | y_stride) % 2 || xs < row_words || ys < y_width || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("vmm: x_stride {} / y_stride {}: even, at least K {} / N {}", x_stride, y_stride, q.k, p.N));
  const uint32_t block_words = (uint32_t)y_block / 2, pitch_words = (uint32_t)y_block_pitch / 2;
  if (y_block && (y_block_pitch % 2 || y_block_pitch < p.L * y_block))
    throw std::invalid_argument(std::format("vmm: y_block_pitch {}: even, at least L {} x y_block {}", y_block_pitch, p.L, y_block));
  // the waves with the passes of the first wave are the full waves; plan() makes at most one more wave after them
  int full_waves = 0;
  for (const Wave &wave : p.waves) full_waves += wave.passes == p.waves[0].passes;

  int passes_now = 1; // the passes that the W replay BDs have (the design: 1)
  for (size_t w = 0; w < p.waves.size(); ++w) {
    const Wave &wave = p.waves[w];
    const uint32_t passes = (uint32_t)wave.passes, group = (uint32_t)wave.group;
    // the y groups of the wave: `full` whole groups, then the last group of `last_panels` panels in buffer full % 2
    const int last_panels = p.panels % wave.group ? p.panels % wave.group : wave.group, full = (p.panels - last_panels) / wave.group;
    const int pairs = full / 2, last_buf = full % 2;
    const uint32_t group_words = group * passes * CORES * Y_TILE_WORDS, row_group_words = group * (N_TILE / 2);
    const uint32_t y_base = 0x800000u + (uint32_t)q.x_at + (uint32_t)CORES * passes * (uint32_t)q.block_words;
    std::vector<npu_utils::uc_write32> resets, words;
    for (int c = 0; c < COLS; ++c) {
      auto reg = [&](uint32_t offset, uint32_t value) { words.push_back({seq.tile_addr(c, MEM_ROW, offset), value}); };
      const uint32_t rows = (uint32_t)wave.rows[c];
      if (w == 0) {
        // every channel sits on its parking BD: reset, then release
        std::vector<uint32_t> controls = {mt_s2mm_ctrl(mm_vp::MT_S2MM_X), mt_mm2s_ctrl(mm_vp::MT_MM2S_W), mt_mm2s_ctrl(mm_vp::MT_MM2S_Y)};
        for (int s = 0; s < 3; ++s) controls.push_back(mt_s2mm_ctrl(mm_vp::MT_S2MM_W[s]));
        for (int r = 0; r < CORES; ++r) controls.push_back(mt_mm2s_ctrl(mm_vp::MT_MM2S_X[r])), controls.push_back(mt_s2mm_ctrl(mm_vp::MT_S2MM_Y0 + r));
        for (uint32_t control : controls) resets.push_back({seq.tile_addr(c, MEM_ROW, control), 2}), reg(control, 0);
        for (int r = 0; r < CORES; ++r) {
          const std::string rtp = std::format("{}_{}_{}", mm_vp::RTP_BUF_NAME, c, r);
          words.push_back({seq.buffer_addr(rtp, mm_vp::RTP_IDX_ACT), (uint32_t)p.act});
          words.push_back({seq.buffer_addr(rtp, mm_vp::RTP_IDX_STEPS), (uint32_t)q.steps});
          words.push_back({seq.buffer_addr(rtp, mm_vp::RTP_IDX_TILES), (uint32_t)(p.panels * p.waves[0].passes)});
          words.push_back({seq.buffer_addr(rtp, mm_vp::RTP_IDX_WAVES), (uint32_t)full_waves});
          words.push_back({seq.buffer_addr(rtp, mm_vp::RTP_IDX_REST), (uint32_t)(full_waves < (int)p.waves.size() ? p.panels * p.waves.back().passes : 0)});
        }
      }
      // x in: the length of the rows BD
      reg(mt_s2mm_bd(mm_vp::MT_S2MM_X, mm_vp::BD_XIN_ROWS) + 4, bd_length(0, rows * row_words));
      // W replay: a panel `passes` times (a dimension of step 0). BDs 1 .. 6: ring 1 -> 2 -> 3, one 4, two 5 -> 6.
      if (wave.passes != passes_now) {
        for (int bd = mm_vp::BD_WOUT_RING; bd <= mm_vp::BD_WOUT_TWO + 1; ++bd) {
          const uint32_t at = mt_mm2s_bd(mm_vp::MT_MM2S_W, bd), steps = (uint32_t)q.steps;
          const bool has_next = bd == 1 || bd == 2 || bd == 5;
          reg(at + 4, bd_length(1, passes * steps * STEP_WORDS));
          reg(at + 12, STEP_WORDS);
          reg(at + 16, 0);
          reg(at + 36, steps << 19 | (uint32_t)STEP_WORDS << 5);
          reg(at + 40, has_next ? (uint32_t)(bd + 1) << 27 | kUseNext : 0u);
        }
      }
      // The group buffer is row major: [pass][core][64 rows][group x 32 words], so the rows of a column are in order.
      // y in: the tile of (panel g, pass, core r) is a [64 rows][32 words] stream; each row piece goes to its row.
      // y out: the rows as they are (row major y), or block by block, all rows of a block in one run (y in column blocks).
      // Every word of these BDs that depends on the call.
      struct YBd {
        int bd, buf, panels, next;
        bool used;
      };
      const YBd y_bds[] = {{mm_vp::BD_Y_PAIR, 0, wave.group, mm_vp::BD_Y_PAIR + 1, pairs > 0}, {mm_vp::BD_Y_PAIR + 1, 1, wave.group, 0, pairs > 0},
                           {mm_vp::BD_Y_SINGLE, 0, wave.group, 0, full % 2 == 1}, {mm_vp::BD_Y_LAST + last_buf, last_buf, last_panels, 0, true}};
      for (const YBd &b : y_bds) {
        if (!b.used) continue;
        const uint32_t base = y_base + (uint32_t)b.buf * group_words, next = b.next ? (uint32_t)b.next << 27 | kUseNext : 0u;
        const uint32_t piece = (uint32_t)b.panels * (N_TILE / 2); // int32 of a row of this group
        for (int r = 0; r < CORES; ++r) {
          const uint32_t at = mt_s2mm_bd(mm_vp::MT_S2MM_Y0 + r, b.bd);
          reg(at, base + (uint32_t)r * L_TILE * piece);
          reg(at + 4, bd_length(1, (uint32_t)b.panels * passes * Y_TILE_WORDS));
          reg(at + 12, piece);                                      // a row
          reg(at + 16, (uint32_t)(CORES * L_TILE) * piece);         // a pass
          reg(at + 20, N_TILE / 2);                                 // a panel
          reg(at + 36, (uint32_t)L_TILE << 19 | (uint32_t)(N_TILE / 2) << 5);
          reg(at + 40, next | passes << 14);
        }
        const uint32_t at = mt_mm2s_bd(mm_vp::MT_MM2S_Y, b.bd);
        const bool last = b.bd >= mm_vp::BD_Y_LAST;
        reg(at, base);
        reg(at + 4, bd_length(CORES, rows * piece));
        reg(at + 12, piece);                                        // a row
        reg(at + 16, block_words);                                  // a block
        reg(at + 24, last ? 0u : kNoTlast);
        reg(at + 36, y_block ? rows << 19 | block_words << 5 : 0u); // row major: one run
        reg(at + 40, next);
      }
      const uint32_t y_last = (uint32_t)(mm_vp::BD_Y_LAST + last_buf);
      const int y_out = mm_vp::MT_MM2S_Y;

      // the tasks: x in, W in, W replay, y in, y out (the x replay waits for x: below)
      reg(mt_s2mm_ctrl(mm_vp::MT_S2MM_X) + 4, task(w == 0 ? mm_vp::BD_XIN_HEAD : mm_vp::BD_XIN_ROWS, 1));
      for (int s = 0; s < 3; ++s)
        if (stream_pieces(q, p.panels, s)) reg(mt_s2mm_ctrl(mm_vp::MT_S2MM_W[s]) + 4, task(mm_vp::BD_WIN, stream_pieces(q, p.panels, s)));
      const int rings = q.parts == 1 ? p.panels / 3 : p.panels, ring_rest = q.parts == 1 ? p.panels % 3 : 0;
      if (rings) reg(mt_mm2s_ctrl(mm_vp::MT_MM2S_W) + 4, task(mm_vp::BD_WOUT_RING, rings));
      if (ring_rest) reg(mt_mm2s_ctrl(mm_vp::MT_MM2S_W) + 4, task(ring_rest == 1 ? mm_vp::BD_WOUT_ONE : mm_vp::BD_WOUT_TWO, 1));
      std::vector<uint32_t> y_queues = {mt_mm2s_ctrl(y_out) + 4};
      for (int r = 0; r < CORES; ++r) y_queues.push_back(mt_s2mm_ctrl(mm_vp::MT_S2MM_Y0 + r) + 4);
      for (uint32_t queue : y_queues) {
        if (pairs) reg(queue, task(mm_vp::BD_Y_PAIR, pairs));
        if (full % 2) reg(queue, task(mm_vp::BD_Y_SINGLE, 1));
        reg(queue, task((int)y_last, 1));
      }
    }
    passes_now = wave.passes;
    if (!resets.empty()) seq.npu_write32_chain(resets);
    seq.npu_write32_chain(words);
    if (w == 0)
      for (int c = 0; c < COLS; ++c)
        for (int r = 0; r < CORES; ++r) seq.lock_release(std::format("{}_{}_{}", mm_vp::GO_LOCK_NAME, c, r), 1);

    // the shim BDs of the wave: head tiles (first wave) and x, the W stream, y
    std_ops::BdBatch batch(seq);
    for (int c = 0; c < COLS; ++c) {
      const uint32_t rows = (uint32_t)wave.rows[c], row0 = (uint32_t)wave.row0[c];
      const npu_utils::shim_channel x_channel{c, dma_dir::mm2s, mm_vp::SHIM_MM2S_X}, out{c, dma_dir::s2mm, mm_vp::SHIM_S2MM_OUT};
      if (w == 0) batch.copy(x_channel, mm_vp::SHIM_BD_HEAD, Dtype::i32, wb, 0, {1, 1, (uint32_t)CORES, (uint32_t)HEAD_WORDS}, {0, 0, (uint32_t)HEAD_WORDS, 1});
      batch.copy(x_channel, mm_vp::SHIM_BD_X, Dtype::i32, x, row0 * xs, {1, 1, rows, row_words}, {0, 0, xs, 1}, true);
      const uint32_t pieces = (uint32_t)stream_pieces(q, p.panels, c), piece_words = (uint32_t)q.piece_steps[c] * STEP_WORDS;
      if (pieces)
        batch.copy({c, dma_dir::mm2s, mm_vp::SHIM_MM2S_W}, mm_vp::SHIM_BD_W, Dtype::i32, wb, stream_at(q, p.panels, c),
                   {1, pieces, (uint32_t)q.piece_steps[c], (uint32_t)STEP_WORDS}, {0, piece_words, (uint32_t)STEP_WORDS, 1});
      if (y_block) {
        // a group comes block by block, a block as all its rows: one run into each block array
        const uint32_t group_blocks = row_group_words / block_words, last_blocks = (uint32_t)last_panels * (N_TILE / 2) / block_words;
        if (full)
          batch.copy(out, mm_vp::SHIM_BD_OUT, Dtype::i32, y, row0 * block_words, {1, (uint32_t)full * group_blocks, rows, block_words},
                     {0, pitch_words, block_words, 1});
        batch.copy(out, mm_vp::SHIM_BD_OUT + 1, Dtype::i32, y, (uint32_t)full * group_blocks * pitch_words + row0 * block_words,
                   {1, last_blocks, rows, block_words}, {0, pitch_words, block_words, 1}, true);
        continue;
      }
      if (full)
        batch.copy(out, mm_vp::SHIM_BD_OUT, Dtype::i32, y, row0 * ys, {1, (uint32_t)full, rows, row_group_words}, {0, row_group_words, ys, 1});
      batch.copy(out, mm_vp::SHIM_BD_OUT + 1, Dtype::i32, y, row0 * ys + (uint32_t)full * row_group_words,
                 {1, 1, rows, (uint32_t)last_panels * (N_TILE / 2)}, {0, 0, ys, 1}, true);
    }
    batch.emit();

    // x is in the mem tiles: the x replay of each core, `panels` times the chain of `passes` [head tile, x tile]
    for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::mm2s, mm_vp::SHIM_MM2S_X});
    std::vector<npu_utils::uc_write32> replays;
    for (int c = 0; c < COLS; ++c)
      for (int r = 0; r < CORES; ++r)
        replays.push_back({seq.tile_addr(c, MEM_ROW, mt_mm2s_ctrl(mm_vp::MT_MM2S_X[r]) + 4), task(1 + wave.passes * (wave.passes - 1), p.panels)});
    seq.npu_write32_chain(replays);
    for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::s2mm, mm_vp::SHIM_S2MM_OUT});
  }
}

/// emit as an app's op (image vmm/<the image of K>).
struct metadata : npu_utils::npu_metadata {
  metadata(int k, int L, int N, Act act, Bind x, Bind wb, Bind y, int x_stride = 0, int y_stride = 0, int y_block = 0, int y_block_pitch = 0)
      : npu_metadata(std::string("mm/") + plan(k, L, N, act, y_block).name(), seq_gen), k(k), L(L), N(N), act(act), x(x), wb(wb), y(y),
        x_stride(x_stride), y_stride(y_stride), y_block(y_block), y_block_pitch(y_block_pitch) { rerun = true; }
  int k, L, N;
  Act act;
  Bind x, wb, y;
  int x_stride, y_stride, y_block, y_block_pitch;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    emit(seq, plan(op.k, op.L, op.N, op.act, op.y_block), op.x, op.wb, op.y, op.x_stride, op.y_stride, op.y_block, op.y_block_pitch);
  }
};

} // namespace mm_v


