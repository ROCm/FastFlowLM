//===- dqmm_seq.hpp - the dqmm apps' runtime sequences -----------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = x[L x K] W^T on all 12 cores (iron/dqmm_design.py). Buffers:
//
//   x  [L_pad][K] bf16, L_pad = L rounded up to 64; rows past L are read
//   w  [N / 64][K / 256][9472 B] Q4_K chunks (bf16w: [K / 256][8][64][32] bf16, one panel)
//   y  [L_pad][N n_out / 64] bf16 (glu: h, 32 per 64-row panel); rows past L are written
//
// The work is items: one L block (64 rows; the 4 M tile apps: 128 rows) against
// R rounds, a round being one 64-wide panel on each of a column's 4 cores (core r
// of round j takes panel 4j + r of the item). Items go to the columns in turn,
// kSlots in flight per column (3 shim BDs each: x, W, y). When N / 256 is not a
// multiple of R the last item of an L block starts early and recomputes a round
// of the one before it: the same bytes to the same place. A 128-row block of
// which only the last 64 rows are left (L_pad = 64 mod 128) reads those rows
// twice and writes the same y rows twice (the same bytes to the same place).
//
// An app per kernel binary (the knobs): app_name(shape) names it. The
// generated headers (gen/<app>_params.hpp) give the numbers; the numbers
// that all apps share come from namespace dqmm.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "dqmm_params.hpp"
#include "dqmm_ab_params.hpp"
#include "dqmm_s_params.hpp"
#include "dqmm_k_params.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dqmm {

using npu_utils::dma_dir;
constexpr int kRoundCols = ROUND_COLS; // output features per round

/// One app's knobs (its kernel binary): K, GLU, bf16 weights.
struct Shape {
  int k = K_TOTAL;
  bool glu = false;
  bool bf16w = false;
  int m_tiles = M_TILES;                                 // 1: 32-row L blocks (jobs)
  const char *app = PROGRAM;
  bool rt_k = false; // the run-time image (program dqmm): the call sets K, M tiles and GLU (RTP word, mem tile words); else the build's
  int l_block() const { return M * m_tiles; }
  int replays() const { return bf16w ? 1 : 2; }
  int k_chunks() const { return k / K_CHUNK; }
  int n_out() const { return glu ? N_TILE / 2 : N_TILE; } // y columns per panel
  uint32_t chunk_words() const { return bf16w ? N_TILE * K_CHUNK / 2 : CHUNK_WORDS; }
};

/// The knobs of the app with the numbers of namespace P. In git history (01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/dqmm/README.md): the programs that the run-time image
/// (program dqmm, stage C 2026-11-13) took over: the static K 2048 program with 4 M tiles, dqmm_glu, dqmm_k512_m4, the 32-row job
/// programs dqmm_glu_j1 and dqmm_k512_j1, the stage B image dqmm_m2_dyn, and before them the 2 M tile programs of K 2048, 4096
/// and 512 and the others of 2026-11-12.
#define DQMM_SHAPE(P) Shape{P::K_TOTAL, P::GLU != 0, P::BF16W != 0, P::M_TILES, P::PROGRAM}
constexpr Shape kAb = DQMM_SHAPE(dqmm_ab);
#undef DQMM_SHAPE
constexpr Shape kApps[] = {kAb};

/// The app built with `s`'s knobs.
inline const char *app_name(const Shape &s) {
  if (s.rt_k) return s.app; // the run-time image: one app for each K, M tiles and GLU
  for (const Shape &a : kApps)
    if (a.k == s.k && a.glu == s.glu && a.bf16w == s.bf16w && a.m_tiles == s.m_tiles)
      return a.app;
  throw std::invalid_argument(
      std::format("dqmm: no app for K {} glu {} bf16w {} m_tiles {}", s.k, s.glu, s.bf16w, s.m_tiles));
}

/// L rounded up to the 64-row L block of the projections
inline int padded_rows(int L) { return (L + 63) / 64 * 64; }

/// The run-time image (program dqmm) at K, M tiles (1, 2, 4) and GLU. K: a multiple of K_PAD, at most X_K (the K of its x store).
/// M tiles: at most X_ROWS / M (the rows of its x store). GLU: 1 or 2 M tiles, y [L][N / 2].
inline constexpr int kRtMax = dqmm::X_K;
inline constexpr int kImgTiles = dqmm::X_ROWS / M; // the most M tiles of a call
static_assert(dqmm::K_TOTAL == kRtMax && kImgTiles >= 1 && kImgTiles <= dqmm::M_TILES, "the image is built from X_K and X_ROWS");
/// `want` M tiles, or the most the image has (X_ROWS 32 or 64).
constexpr int img_tiles(int want) { return std::min(want, kImgTiles); }
inline Shape img_shape(int k, int m_tiles, bool glu) {
  if (k <= 0 || k % dqmm::K_PAD || k > kRtMax)
    throw std::invalid_argument(std::format("dqmm: K {} of the run-time image: a multiple of {}, at most {}", k,
                                            (int)dqmm::K_PAD, kRtMax));
  if (m_tiles != 1 && m_tiles != 2 && m_tiles != 4) throw std::invalid_argument("dqmm: the image takes 1, 2 or 4 M tiles");
  if (m_tiles > kImgTiles)
    throw std::invalid_argument(std::format("dqmm: {} M tiles are {} rows of x: X_ROWS {} of the config is less", m_tiles,
                                            m_tiles * M, (int)dqmm::X_ROWS));
  if (glu && m_tiles == 4) throw std::invalid_argument("dqmm: GLU on the image: 1 or 2 M tiles (the stream image takes L > 64)");
  Shape s{k, glu, false, m_tiles, dqmm::PROGRAM};
  s.rt_k = true;
  return s;
}
/// True for a Shape of the image (its K, M tiles and GLU are words of the call).
inline bool is_img(const Shape &s) { return s.rt_k; }

/// One item: L block `lb` of x and y (job `lb`'s rows) against rounds
/// [round, round + R), its weights `w`. `row0`: the first row of the block;
/// `dup`: a 128-row block of which 64 rows are left: they are the block twice.
struct Item {
  int lb, round;
  Bind w;
  int row0 = 0;
  bool dup = false;
};

inline void check(const Shape &s, int L, int N) {
  if (L <= 0 || N <= 0 || N % kRoundCols || N / kRoundCols < s.replays())
    throw std::invalid_argument(std::format("dqmm: L {} > 0, N {} a multiple of {}, at least {}", L, N, kRoundCols,
                                            kRoundCols * s.replays()));
}

/// The items of every L block of [L_pad x N] (or of every job), in hand-out order.
inline std::vector<Item> items(const Shape &s, int rows, int N, Bind w, bool job_args) {
  const int rounds = N / kRoundCols, R = s.replays(), lb_rows = s.l_block();
  const int blocks = (rows + lb_rows - 1) / lb_rows;
  std::vector<Item> v;
  for (int lb = 0; lb < blocks; ++lb) {
    const bool dup = (lb + 1) * lb_rows > rows; // 64 rows left of a 128-row block
    for (int r = 0; r < rounds; r += R)
      v.push_back({lb, std::min(r, rounds - R), job_args ? Bind{w.arg + (unsigned)lb, w.byte_offset} : w,
                   dup ? rows - 64 : lb * lb_rows, dup});
  }
  return v;
}

// ---- run-time K of the dyn apps (stage B): the mem tile words that depend on K ----------------------------------------
//
// The x block of an item is L_BLOCK rows of K / 2 words, from word 0 of each of the two x buffers of the mem tile (the
// buffers have the size of the K of the app). The x fill is one BD of each of the 2 BDs of S2MM MT_S2MM_X; the sends to the
// cores are the X_REPLAYS BDs of MM2S MT_MM2S_X for each buffer. Only these words depend on K (diff of the CDOs of dqmm_m2
// and dqmm_k512, 2026-11-12): word 1 of each BD (the length), and for the sends word 3 (D1 step: a row, K / 2 words) and word 4
// (D2 step: an M tile, M K / 2 words). The channels run rings that never end, and a BD of a running channel cannot be written:
// the call resets the two channels, sets the two mem tile locks to their start values, writes the words and starts both rings
// at BD 0 (as the static design does after init.cdo). Register map: AIE4 register database, mem tile.
inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
/// Word 1 of a BD: the lock acquire "greater or equal n" (7 bits of -n) and the length in words (23 bits).
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }

/// The writes of column c for a call with K: 4 channel resets, 2 lock values, 2 + 3 X_REPLAYS * 2 BD words, 2 task starts.
inline void dyn_k_writes(npu_utils::npu_sequence &seq, int c, const Shape &s) {
  namespace P2 = dqmm; // the image's numbers
  const uint32_t R = (uint32_t)s.replays(), x_row = (uint32_t)s.k / 2, lb_rows = (uint32_t)s.l_block();
  std::vector<uint32_t> ctrl = {mt_s2mm_ctrl(P2::MT_S2MM_X), mt_mm2s_ctrl(P2::MT_MM2S_X)};
  if (is_img(s)) ctrl.push_back(mt_mm2s_ctrl(P2::MT_MM2S_Y)); // the y chain restarts at BD 0 with its new order
  for (uint32_t v : {2u, 0u})
    for (uint32_t r : ctrl) seq.npu_maskwrite32(c, kMemRow, r, v, 2);
  seq.set_lock_value(std::format("{}_{}", P2::MT_XFREE_NAME, c), 2 * R);
  seq.set_lock_value(std::format("{}_{}", P2::MT_XREADY_NAME, c), 0);
  for (int i = 0; i < 2; ++i) seq.npu_write32(c, kMemRow, mt_s2mm_bd(P2::MT_S2MM_X, i) + 4, bd_w1(R, lb_rows * x_row));
  for (uint32_t j = 0; j < 2 * R; ++j) {
    const uint32_t at = mt_mm2s_bd(P2::MT_MM2S_X, (int)j);
    seq.npu_write32(c, kMemRow, at + 4, bd_w1(1, lb_rows * x_row));
    seq.npu_write32(c, kMemRow, at + 12, x_row);                     // D1 step: a row
    seq.npu_write32(c, kMemRow, at + 16, (uint32_t)M * x_row);        // D2 step: an M tile
  }
  if (is_img(s)) {
    // Stage C: the words that depend on the M tiles (diff of the CDOs of dqmm_m2 and dqmm, 2026-11-12). The x send BDs: D2 wrap =
    // M tiles, with their next-BD fields as aiecc made them. The y MM2S chain is built for 4 M tiles: BD j = core j / 4, tile j % 4
    // (16 BDs, next = j + 1); the call sets the next-BD field of the BDs that end a core's run: 4 M tiles: core by core, 4 tiles each;
    // 2: tiles 0, 1 of each core (BD 1 goes to BD 4, 5 to 8, 9 to 12, 13 to 0); 1: the tile 0 of each core, then tile 1 (0 4 8 12 1 5 9 13).
    for (uint32_t j = 0; j < 2 * R; ++j)
      seq.npu_write32(c, kMemRow, mt_mm2s_bd(P2::MT_MM2S_X, (int)j) + 40, ((j + 1) % (2 * R)) << 27 | 1u << 26 | (uint32_t)s.m_tiles << 14);
    // BD j = 0, 1, 4, 5, 8, 9, 12, 13 are the ones whose next-BD field differs between the modes (the others stay j + 1)
    constexpr uint32_t kEnds[8] = {0, 1, 4, 5, 8, 9, 12, 13};
    constexpr uint32_t kNext[3][8] = {{4, 5, 8, 9, 12, 13, 1, 0},  // 1 M tile:  0 4 8 12 1 5 9 13
                                      {1, 4, 5, 8, 9, 12, 13, 0},  // 2 M tiles: 0 1 4 5 8 9 12 13
                                      {1, 2, 5, 6, 9, 10, 13, 14}}; // 4 M tiles: all 16 in order
    const uint32_t *next = kNext[s.m_tiles == 1 ? 0 : s.m_tiles == 2 ? 1 : 2];
    for (int e = 0; e < 8; ++e)
      seq.npu_write32(c, kMemRow, mt_mm2s_bd(P2::MT_MM2S_Y, (int)kEnds[e]) + 40, next[e] << 27 | 1u << 26);
  }
  for (uint32_t r : ctrl) seq.npu_write32(c, kMemRow, r + 4, 0);     // start at BD 0
}

/// The transfers and waits of `work`. `one_panel`: every core of every
/// round takes the weights' first panel (bf16w's alpha | beta).
inline void send_items(npu_utils::npu_sequence &seq, const Shape &s, const std::vector<Item> &work, int N, Bind x, Bind y,
                       bool one_panel) {
  const uint32_t cw = s.chunk_words(), kc = s.k_chunks(), R = s.replays();
  const uint32_t lb_rows = s.l_block(), x_block = lb_rows * s.k / 2, y_row = (uint32_t)(N / N_TILE * s.n_out() / 2);
  const uint32_t round_w = ROWS * kc * cw, half_out = (uint32_t)s.n_out() / 2;
  std::vector<int> issued(COLS, 0);
  if (s.rt_k) {
    // The run-time image: one uC a column (its tokens go to its own column: iron/dqmm_design.py); K, M tiles and GLU of the
    // call and the panels of each core (R a item of its column) in one RTP word, then `go` (the core waits for it before it
    // reads the word); the mem tile words that depend on K. All before the data: the uC does it in this order.
    if (s.k <= 0 || s.k % dqmm::K_PAD || s.k > kRtMax)
      throw std::invalid_argument(std::format("dqmm: K {} of the run-time image: a multiple of {}, at most {}", s.k,
                                              (int)dqmm::K_PAD, kRtMax));
    seq.uc(cert::UcSplit::per_column);
    std::vector<uint32_t> panels(COLS, 0);
    for (size_t i = 0; i < work.size(); ++i) panels[i % COLS] += R;
    for (int c = 0; c < COLS; ++c) {
      if (panels[c]) dyn_k_writes(seq, c, s); // a column with no item stays as it is
      for (int r = 0; r < ROWS; ++r) {
        seq.npu_rtp_write(std::format("{}_{}_{}", dqmm::RTP_BUF_NAME, c, r), 0,
                          kc | (uint32_t)s.m_tiles << 5 | (uint32_t)s.glu << 8 | panels[c] << 9);
        seq.lock_release(std::format("{}_{}_{}", dqmm::GO_LOCK_NAME, c, r), 1);
      }
    }
  }
  for (size_t i = 0; i < work.size(); ++i) {
    const int c = (int)(i % COLS);
    const Item &it = work[i];
    const uint32_t bd = (uint32_t)(issued[c] % SLOTS) * 3;
    // the slot's last item (SLOTS back on this column) is done when its y is
    if (issued[c]++ >= SLOTS)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    if (it.dup) // the 64 rows twice
      shim_copy(seq, {c, dma_dir::mm2s, SHIM_X}, bd, x, (uint32_t)it.row0 * (s.k / 2), {1, 2, 64, (uint32_t)s.k / 2},
                {0, 0, (uint32_t)s.k / 2, 1});
    else
      shim_linear(seq, {c, dma_dir::mm2s, SHIM_X}, bd, x, (uint32_t)it.row0 * (s.k / 2), x_block);
    // [round][K chunk][core]: the order the mem tile deals them out in; one_panel:
    // a chunk to every core in 2048-word pieces (D0 is 12 bits)
    if (one_panel)
      shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, it.w, 0, {1, kc, cw / 2048, 2048}, {0, cw, 2048, 1});
    else
      shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, it.w, (uint32_t)it.round * round_w, {R, kc, ROWS, cw},
                {round_w, cw, kc * cw, 1});
    // stream order: round and core (= panel), 64 rows, the panel's n_out columns
    if (it.dup)
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y,
                (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                {R * ROWS, 2, 64, half_out}, {half_out, 0, y_row, 1}, true);
    else if (is_img(s) && s.glu)
      // the core sends the whole 64-wide row (h in the second half, the first half is stale): both halves to the same words, h last
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y,
                (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                {R * ROWS, lb_rows, 2, half_out}, {half_out, y_row, 0, 1}, true);
    else
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y,
                (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                {1, R * ROWS, lb_rows, half_out}, {0, half_out, y_row, 1}, true);
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
  if (s.rt_k) seq.uc(cert::UcSplit::uc_0);
}

/// y = x W^T: the projections (qkv, z, out, router, the shared expert).
inline void sequence(npu_utils::npu_sequence &seq, const Shape &s, int L, int N, Bind x, Bind w, Bind y) {
  check(s, L, N);
  if (s.m_tiles == 1)
    throw std::invalid_argument("dqmm::sequence: 64 or 128-row L blocks only");
  if (s.bf16w)
    throw std::invalid_argument("dqmm::sequence: bf16w is shared_panel");
  send_items(seq, s, items(s, padded_rows(L), N, w, false), N, x, y, false);
}

/// bf16w: y = x W^T for one 64-wide panel (alpha | beta), on every core:
/// y [L_pad][256] holds the panel once per core; its first 64 columns are y.
inline void shared_panel(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind y) {
  check(kAb, L, kRoundCols);
  send_items(seq, kAb, items(kAb, padded_rows(L), kRoundCols, w, false), kRoundCols, x, y, true);
}

/// The MoE's grouped work: job j is rows [l j, l j + l) of x and y (l = s.l_block(), 64 or 32) against
/// its own weights, buffer w.arg + j of the call from byte w.byte_offset (an
/// expert: gate|up at 0, down at EXPERT_DOWN_AT). The engine passes each job's
/// expert as that buffer (npu_dynamic_list::add).
inline void jobs(npu_utils::npu_sequence &seq, const Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y) {
  check(s, s.l_block(), N);
  if (n_jobs <= 0) throw std::invalid_argument(std::format("dqmm::jobs: n_jobs {}: at least one job", n_jobs));
  if (s.l_block() > 64)
    throw std::invalid_argument("dqmm::jobs: jobs of 64 or 32 rows");
  send_items(seq, s, items(s, n_jobs * s.l_block(), N, w, true), N, x, y, false);
}

/// sequence as an app's op (program dqmm/app_name(s)).
struct metadata : npu_utils::npu_metadata {
  metadata(const Shape &s0, int L, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm/") + app_name(s0), seq_gen), s(s0), L(L), N(N), x(x), w(w), y(y) {}
  Shape s;
  int L, N;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.s, op.L, op.N, op.x, op.w, op.y);
  }
};

/// shared_panel as an app's op (program dqmm/dqmm_ab).
struct panel_metadata : npu_utils::npu_metadata {
  panel_metadata(int L, Bind x, Bind w, Bind y) : npu_metadata(std::string("dqmm/") + app_name(kAb), seq_gen), L(L), x(x), w(w), y(y) {}
  int L;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const panel_metadata &op = npu_utils::metadata_cast<panel_metadata>(meta);
    shared_panel(seq, op.L, op.x, op.w, op.y);
  }
};

/// The shape of an expert job: K, GLU and the rows of a job (64: 2 M tiles, 32: 1 M tile). Any K that the image holds.
inline Shape job_shape(int k, bool glu, int job_rows) {
  if (job_rows != 64 && job_rows != 32)
    throw std::invalid_argument(std::format("dqmm: jobs of 64 or 32 rows, not {}", job_rows));
  if (job_rows > dqmm::X_ROWS)
    throw std::invalid_argument(std::format("dqmm: jobs of {} rows need X_ROWS of the config to be at least {}, not {}", job_rows, job_rows,
                                            (int)dqmm::X_ROWS));
  return img_shape(k, job_rows == 64 ? img_tiles(2) : 1, glu);
}

/// jobs as an app's op (program dqmm/app_name(s)): a dynamic app of the batched MoE.
struct jobs_metadata : npu_utils::npu_metadata {
  jobs_metadata(const Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm/") + app_name(s), seq_gen), s(s), n_jobs(n_jobs), N(N), x(x), w(w), y(y) {}
  /// The engine's entry: the op picks the program from K, GLU and the rows of a job (no program names outside the op).
  jobs_metadata(int k, bool glu, int job_rows, int n_jobs, int N, Bind x, Bind w, Bind y)
      : jobs_metadata(job_shape(k, glu, job_rows), n_jobs, N, x, w, y) {}
  Shape s;
  int n_jobs, N;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const jobs_metadata &op = npu_utils::metadata_cast<jobs_metadata>(meta);
    jobs(seq, op.s, op.n_jobs, op.N, op.x, op.w, op.y);
  }
};

// ---- dqmm_s: the stream image (iron/dqmm_s_design.py) -------------------------------------------------------------------
//
//   x  [L_pad][K] bf16, L_pad = stream_padded_rows(K, L, N, glu); rows past L are read (any finite values)
//   w  [N / 64][K / 256][9472 B] Q4_K chunks (the same bytes as the image dqmm)
//   y  [L_pad][N] bf16; rows past L are written
//
// glu: a panel of w is 32 gate rows over 32 up rows and y is [L_pad][N / 2]: h = bf16(bf16(silu(gate)) up), 32 for each panel.
//
// ONE image serves every K (a multiple of K_PAD, at most X_K), a group of 256 or 512 rows and GLU or not. A group is GROUP_ROWS rows of x,
// resident in the mem tile of each column; the x store holds STREAM_ROWS rows at K = X_K, so a smaller K holds 512 rows. Column c takes the
// panels (64 output features) [panels c / COLS, panels (c + 1) / COLS). Per group: S::X_SRC x BDs (token; x is read one time), and a column
// one Q4_K BD (its panels are contiguous in DDR) and one y BD (token). The x of a group goes in after the y of the group before it is
// done; the Q4_K goes in after the x tokens. The data phase is on uC 0: 9 BDs and 5 tokens a group.
//
// Before the data, a call writes what differs between calls (stream_mem_writes, stream_core_writes): on the uC of each column, in
// parallel: the mem tile channels are reset, the free locks get their start values, the BD words (base address, length, steps, next
// BD) are written and the channels start at BD 0; the core DMA is reset and restarted at its first W BD (the ring of a core closes
// there); the RTP words and the lock `go` start the cores. A barrier joins the 3 uCs; then uC 0 sends the data.

namespace S = dqmm_s; // the numbers of the image

/// The mem tile register of the stream image (ops of stream_mem_writes): mask 0 = write the word, else mask write; the special masks
/// set the value of a mem tile lock by name: Q4_K free / W part free / y free of core `offset` of the column.
inline constexpr uint32_t kLockQFree = 0xF0000011u, kLockWFree = 0xF0000012u, kLockYFree = 0xF0000013u;
struct Wr {
  uint32_t offset, value, mask;
};
inline constexpr uint32_t kLocalBase = 0x800000; // word 0 of a BD of the first buffer of the mem tile (the arena)
inline constexpr uint32_t kNextMask = 0x7C000000u; // Next_BD [30:27] and Use_Next_BD [26] (word 10 of a mem tile BD, word 5 of a core BD)
constexpr uint32_t next_bits(uint32_t next) { return next << 27 | 1u << 26; }
inline constexpr uint32_t kRelMask = 0x3F800u; // Lock_Rel_Value of word 2 of a mem tile BD (bit 11 up)
// the compute tile (core) DMA: BD i at 0xAC000 + 0x20 i, word 5 has Next_BD; MM2S 0 Ctrl 0xACE10 (Reset = bit 1), Start_Queue = Ctrl + 4
constexpr uint32_t ct_bd(int i) { return 0xAC000u + 0x20u * (uint32_t)i; }
inline constexpr uint32_t kCtMm2sCtrl = 0xACE10u;

/// The chunks of a panel that core r dequantizes: [first, first + count) (K_CHUNKS a multiple of ROWS: equal parts; K_CHUNKS 6, 10, ...: the
/// parts differ by one chunk); with fewer chunks than cores (K_CHUNKS 2) each chunk is dequantized by ROWS / K_CHUNKS neighbour cores
/// (core r takes chunk r / owners: the W send in the order of the cores is the k order).
struct Fill {
  int first, count;
};
inline std::array<Fill, S::ROWS> stream_fills(int kc) {
  std::array<Fill, S::ROWS> f;
  for (int r = 0; r < S::ROWS; ++r)
    f[r] = kc >= S::ROWS ? Fill{kc * r / S::ROWS, kc * (r + 1) / S::ROWS - kc * r / S::ROWS} : Fill{r / (S::ROWS / kc), 1};
  return f;
}
/// The W send of core r (the BD r of MT_MM2S_W): int32 offset in the panel W and length. With fewer chunks than cores each
/// core gates a piece of its chunk (the cores of a chunk write the same bytes).
inline std::array<std::pair<uint32_t, uint32_t>, S::ROWS> stream_sends(int kc) {
  std::array<std::pair<uint32_t, uint32_t>, S::ROWS> s;
  const std::array<Fill, S::ROWS> f = stream_fills(kc);
  const uint32_t wb = S::WB_CHUNK_WORDS;
  for (int r = 0; r < S::ROWS; ++r) {
    if (kc >= S::ROWS) {
      s[r] = {(uint32_t)f[r].first * wb, (uint32_t)f[r].count * wb};
    } else {
      const int owners = S::ROWS / kc;
      const uint32_t piece = wb / (uint32_t)owners;
      s[r] = {(uint32_t)(r / owners) * wb + (uint32_t)(r % owners) * piece, piece};
    }
  }
  return s;
}

/// The model of the time of a call (us): a fixed part and the work of the busiest column. Fitted by least squares to the times measured on the NPU
/// (1 cold + 100 reruns, 2026-11-13: the image at 66 points, the stream image at 222 points; mean error 3.8 % and 1.9 %, at most 16 % and 11 %;
/// the fit and its data: NOTES.md section 3).
///   image dqmm, `t` M tiles of 32 rows (blocks of 32 t rows; an item is one block against 2 rounds of 4 panels; the 3 columns take the items in
///   turn; `p` = panels of the busiest column = items of it x 2): fixed + p (panel + K chunks x (chunk + t tile + GLU glu_chunk)) us.
///   image dqmm_s: fixed + for each group (group + x load) + for each panel of the busiest column in each group (panel + fill chunks x dequant) +
///   for each y block of it (block + K steps x step + GLU glu_block) us.
struct Cost {
  double img_fixed_us, img_panel_us, img_chunk_us, img_tile_us, img_glu_chunk_us;
  double s_fixed_us, s_group_us, s_x_us_per_mb, s_panel_us, s_dequant_us, s_block_us, s_step_us, s_glu_block_us;
};
inline constexpr Cost kCost = {13.7485, 1.0365, 0.7855, 0.6806, 0.2612, 16.8924, 1.2193, 11.6603, 0.2430, 1.8901, 0.3887, 0.0558, 2.0861};

/// The time that the model gives for the image dqmm_s with the group of `g` rows (us).
inline double stream_cost_g_us(int k, int L, int N, bool glu, int g) {
  const int groups = (L + g - 1) / g, panels = N / S::N_TILE;
  const int busiest = (panels + S::COLS - 1) / S::COLS, kc = k / S::K_CHUNK;
  const int fill = kc >= S::ROWS ? (kc + S::ROWS - 1) / S::ROWS : 1, lb = g / S::GROUP_ROWS_MIN;
  const double x_mb = (double)g * k * 2 / 1e6;
  const double per_panel = kCost.s_panel_us + fill * kCost.s_dequant_us + lb * (kCost.s_block_us + (k / S::K_INNER) * kCost.s_step_us + (glu ? kCost.s_glu_block_us : 0.0));
  return kCost.s_fixed_us + groups * (kCost.s_group_us + x_mb * kCost.s_x_us_per_mb + busiest * per_panel);
}

/// True when a group of `g` rows of x at K fits the x store of the image.
inline bool stream_group_fits(int k, int g) { return (int64_t)g * (k / 2) <= S::X_STORE_WORDS; }

/// The group of a call (256 or 512 rows): the one with the least modelled time among those that the x store holds at K (a tie: the larger).
/// A small K takes the larger group (fewer groups: each group costs a fixed time), a K with a long dequant the one with fewer padded rows.
inline int stream_group_rows(int k, int L, int N, bool glu) {
  int best = 0;
  double best_us = 0;
  for (int g = S::GROUP_ROWS_MIN; g <= S::GROUP_ROWS_MAX; g += S::GROUP_ROWS_MIN) {
    if (!stream_group_fits(k, g)) continue;
    const double us = stream_cost_g_us(k, L, N, glu, g);
    if (!best || us < best_us || us == best_us) best = g, best_us = us;
  }
  return best;
}

inline void stream_check(int k, int L, int N, bool glu) {
  if (k <= 0 || k % S::K_PAD || k > S::X_K)
    throw std::invalid_argument(std::format("dqmm_s: K {}: a multiple of {}, at most {} (X_K of the config)", k, (int)S::K_PAD, (int)S::X_K));
  if (L <= 0 || N <= 0 || N % S::N_TILE)
    throw std::invalid_argument(std::format("dqmm_s: L {} > 0, N {} a multiple of {}", L, N, (int)S::N_TILE));
  if (stream_group_rows(k, L, N, glu) == 0) throw std::invalid_argument(std::format("dqmm_s: the x store holds no group at K {}", k));
}

/// L rounded up to the group of the call
inline int stream_padded_rows(int k, int L, int N, bool glu) {
  const int g = stream_group_rows(k, L, N, glu);
  return (L + g - 1) / g * g;
}

/// The ops of a call on the mem tile of a column (the same in each column), in order: the channel resets (assert, then release), the lock
/// values, the BD words that depend on K, on the group and on GLU, the task starts. A BD of a running channel cannot be written, so every
/// channel that has a changed BD is reset and restarted at BD 0; a BD that waits for data HOLDS the free lock it acquired (the reset does
/// not give it back): the free locks get their start values. The `ready` locks are 0 when a call is done. The chains are rings with
/// their longest form in the design; the Next_BD of the last BD of a call closes the ring (LB 1 cuts the rings of y, of the W send and of
/// the x send).
struct StreamWrites {
  std::vector<Wr> x;                    // the x channels (reset, BD, start): they must be ready before the x data of group 0
  std::vector<std::vector<Wr>> groups;  // the other channels, one group each (reset, free locks, BD words, start): needed after the x data
};
inline StreamWrites stream_mem_writes_split(int k, int group_rows, bool glu) {
  const uint32_t lb = (uint32_t)group_rows / S::GROUP_ROWS_MIN, kc = (uint32_t)k / S::K_CHUNK, x_row = (uint32_t)k / 2;
  const uint32_t blk = S::L_BLOCK * x_row, src_words = (uint32_t)group_rows / S::X_SRC * x_row;
  const std::array<Fill, S::ROWS> fills = stream_fills((int)kc);
  const std::array<std::pair<uint32_t, uint32_t>, S::ROWS> sends = stream_sends((int)kc);
  const uint32_t qw = S::Q4_CHUNK_WORDS, wb = S::WB_CHUNK_WORDS, y_words = glu ? S::Y_WORDS / 2 : S::Y_WORDS;
  const int qx[S::ROWS] = {S::MT_MM2S_QX0, S::MT_MM2S_QX1, S::MT_MM2S_QX2, S::MT_MM2S_QX3};
  StreamWrites out;
  // a group: the reset of a channel, then what the caller adds, then the start at BD 0
  auto group = [&](uint32_t ctrl, auto fill) {
    std::vector<Wr> g = {{ctrl, 2, 2}, {ctrl, 0, 2}};
    fill(g);
    g.push_back({ctrl + 4, 0, 0});
    return g;
  };
  // x in: one BD a source, the rows [s G / 2, (s + 1) G / 2) of the group
  for (int s = 0; s < S::X_SRC; ++s) {
    const uint32_t ctrl = mt_s2mm_ctrl(s ? S::MT_S2MM_X1 : S::MT_S2MM_X0), bd = mt_s2mm_bd(s ? S::MT_S2MM_X1 : S::MT_S2MM_X0, 0);
    const std::vector<Wr> g = group(ctrl, [&](std::vector<Wr> &g) {
      g.push_back({bd, kLocalBase + S::X_AT + (uint32_t)s * src_words, 0});
      g.push_back({bd + 4, bd_w1(0, src_words), 0});
    });
    // the x channels of both sources: reset, reset, BD, BD, start, start (the order of the first version)
    out.x.insert(out.x.end(), g.begin(), g.end());
  }
  // a reset does not give back the free lock that a BD holds while it waits for data: the free locks get their start values (after the reset)
  // Q4_K in: BD r takes the chunks of core r; the Q4_K free locks
  out.groups.push_back(group(mt_s2mm_ctrl(S::MT_S2MM_Q), [&](std::vector<Wr> &g) {
    for (int r = 0; r < S::ROWS; ++r) g.push_back({(uint32_t)r, 1, kLockQFree});
    for (int r = 0; r < S::ROWS; ++r) g.push_back({mt_s2mm_bd(S::MT_S2MM_Q, r) + 4, bd_w1(1, (uint32_t)fills[r].count * qw), 0});
  }));
  // W part and y in from core r: BD 0 the W part (it takes LB free, gives LB ready), BD 1 + s the y slot s (LB 1: the ring is BD 0, 1)
  for (int r = 0; r < S::ROWS; ++r)
    out.groups.push_back(group(mt_s2mm_ctrl(S::MT_S2MM_WY0 + r), [&](std::vector<Wr> &g) {
      const uint32_t bd = mt_s2mm_bd(S::MT_S2MM_WY0 + r, 0);
      g.push_back({(uint32_t)r, lb, kLockWFree});
      g.push_back({(uint32_t)r, lb, kLockYFree});
      g.push_back({bd, kLocalBase + S::W_AT + (uint32_t)fills[r].first * wb, 0});
      g.push_back({bd + 4, bd_w1(lb, (uint32_t)fills[r].count * wb), 0});
      g.push_back({bd + 8, lb << 11, kRelMask});
      g.push_back({mt_s2mm_bd(S::MT_S2MM_WY0 + r, 1) + 40, next_bits(lb == 2 ? 2 : 0), kNextMask});
    }));
  // W out: the 4 parts in the order of the cores, a ring of 4 BDs. The LB passes of a panel are the lock counts (the part write gives LB
  // `ready`), not more BDs: aiecc makes the same ring of 4 BDs for LB 1 and LB 2.
  out.groups.push_back(group(mt_mm2s_ctrl(S::MT_MM2S_W), [&](std::vector<Wr> &g) {
    for (int r = 0; r < S::ROWS; ++r) {
      const uint32_t bd = mt_mm2s_bd(S::MT_MM2S_W, r);
      g.push_back({bd, kLocalBase + S::W_AT + sends[r].first, 0});
      g.push_back({bd + 4, bd_w1(1, sends[r].second), 0});
    }
  }));
  // Q4_K and x out to core r: BD 0 the Q4_K, BD 1 + s the x block s ROWS + r (step by step, each step the 64 rows of its 32 k)
  for (int r = 0; r < S::ROWS; ++r)
    out.groups.push_back(group(mt_mm2s_ctrl(qx[r]), [&](std::vector<Wr> &g) {
      g.push_back({mt_mm2s_bd(qx[r], 0) + 4, bd_w1(1, (uint32_t)fills[r].count * qw), 0});
      for (uint32_t s = 0; s < lb; ++s) {
        const uint32_t bd = mt_mm2s_bd(qx[r], 1 + (int)s);
        g.push_back({bd, kLocalBase + S::X_AT + (s * S::ROWS + (uint32_t)r) * blk, 0});
        g.push_back({bd + 4, bd_w1(0, blk), 0});
        g.push_back({bd + 12, x_row, 0});      // D1 step: a row
        g.push_back({bd + 16, 32 * x_row, 0}); // D2 step: 32 rows
      }
      g.push_back({mt_mm2s_bd(qx[r], 1) + 40, next_bits(lb == 2 ? 2 : 0), kNextMask});
    }));
  // y out: block s ROWS + r = slot s of core r; the first half of the slot with GLU
  out.groups.push_back(group(mt_mm2s_ctrl(S::MT_MM2S_Y), [&](std::vector<Wr> &g) {
    for (uint32_t s = 0; s < lb; ++s)
      for (int r = 0; r < S::ROWS; ++r) g.push_back({mt_mm2s_bd(S::MT_MM2S_Y, (int)s * S::ROWS + r) + 4, bd_w1(1, y_words), 0});
    g.push_back({mt_mm2s_bd(S::MT_MM2S_Y, S::ROWS - 1) + 40, next_bits(lb == 2 ? S::ROWS : 0), kNextMask});
  }));
  return out;
}
/// All the writes of a call on the mem tile of a column (the x channels first).
inline std::vector<Wr> stream_mem_writes(int k, int group_rows, bool glu) {
  StreamWrites s = stream_mem_writes_split(k, group_rows, glu);
  std::vector<Wr> all = s.x;
  for (const auto &g : s.groups) all.insert(all.end(), g.begin(), g.end());
  return all;
}

/// The ops of a call on the DMA of core r (compute tile): reset the MM2S channel, close the ring [W_0 .. W_(F_MAX - 1), Y_0, Y_1] at the first
/// W BD of this core (F_MAX - fill: the W BDs before it are not used), start the channel there.
inline std::vector<Wr> stream_core_writes(int k, int group_rows, int r) {
  const int lb = group_rows / S::GROUP_ROWS_MIN, kc = k / S::K_CHUNK;
  const uint32_t head = (uint32_t)(S::F_MAX - stream_fills(kc)[r].count), y0 = S::CT_BD_Y0;
  return {{kCtMm2sCtrl, 2, 2},
          {kCtMm2sCtrl, 0, 2},
          {ct_bd((int)y0) + 20, next_bits(lb == 2 ? y0 + 1 : head), kNextMask},
          {ct_bd((int)y0 + 1) + 20, next_bits(head), kNextMask},
          {kCtMm2sCtrl + 4, head, 0}};
}

/// The RTP word 0 of core r: its fill, the y blocks a panel, GLU and the MMAC steps of a panel.
inline uint32_t stream_rtp_word(int k, int group_rows, bool glu, int r) {
  const int kc = k / S::K_CHUNK;
  return (uint32_t)stream_fills(kc)[r].count | (uint32_t)(group_rows / S::GROUP_ROWS_MIN) << S::RTP_LB_SHIFT | (uint32_t)glu << S::RTP_GLU_SHIFT |
         (uint32_t)(k / S::K_INNER) << S::RTP_STEPS_SHIFT;
}

/// y = x W^T with the image dqmm_s: N a multiple of 64. glu: h = silu(gate) up, y is N / 2 wide. `per_column`: the writes of the call go
/// on the uCs 1 .. 5, joined by barriers to the data on uC 0 (false: all on uC 0, no barrier). Default off on Windows (cert::kMajorUcsOnly):
/// uCs 1, 3, 5 with code (and fill_idle_ucs on every run) make a 24-run chain exceed the driver's 4 KiB command.
inline void stream_sequence(npu_utils::npu_sequence &seq, int k, int L, int N, Bind x, Bind w, Bind y, bool glu = false, bool per_column = !cert::kMajorUcsOnly) {
  stream_check(k, L, N, glu);
  const int g_rows = stream_group_rows(k, L, N, glu), panels = N / S::N_TILE, groups = stream_padded_rows(k, L, N, glu) / g_rows, kc = k / S::K_CHUNK;
  const uint32_t x_row = (uint32_t)k / 2, half_out = (uint32_t)(glu ? S::N_TILE / 2 : S::N_TILE) / 2;
  const uint32_t y_row = (uint32_t)panels * half_out, g_blocks = (uint32_t)g_rows / S::L_BLOCK;
  const uint32_t cw = S::Q4_CHUNK_WORDS, dup = kc < S::ROWS ? (uint32_t)(S::ROWS / kc) : 1u;
  if ((uint64_t)S::L_BLOCK * y_row >= (1u << 22))
    throw std::invalid_argument(std::format("dqmm_s: N {}: a shim stride of the L block does not fit 22 bits", N));
  auto first = [&](int c) { return panels * c / S::COLS; };
  // The writes of the call, in two phases, on the uCs 1 .. 5 (uC 0 sends the data). Phase A: the x channels of the mem tiles (a few ops, the
  // minor uCs). A barrier, then uC 0 sends the x of group 0 (the shims). Phase B: the rest (the other channels of the mem tiles, the cores) runs
  // while the x data is on its way (about 8 us a group of 256 rows). A barrier before the Q4_K joins the uCs.
  const StreamWrites mw = stream_mem_writes_split(k, g_rows, glu);
  const char *lock_names[3] = {S::MT_QFREE_NAME, S::MT_WFREE_NAME, S::MT_YFREE_NAME};
  auto mem_ops = [&](int c, const std::vector<Wr> &ops) {
    for (const Wr &op : ops) {
      if (op.mask >= kLockQFree && op.mask <= kLockYFree)
        seq.set_lock_value(std::format("{}_{}_{}", lock_names[op.mask - kLockQFree], c, op.offset), op.value);
      else if (op.mask)
        seq.npu_maskwrite32(c, kMemRow, op.offset, op.value, op.mask);
      else
        seq.npu_write32(c, kMemRow, op.offset, op.value);
    }
  };
  auto core_ops = [&](int c, int r, uint32_t n_panels) {
    for (const Wr &op : stream_core_writes(k, g_rows, r)) {
      if (op.mask)
        seq.npu_maskwrite32(c, 2 + r, op.offset, op.value, op.mask);
      else
        seq.npu_write32(c, 2 + r, op.offset, op.value);
    }
    seq.npu_rtp_write(std::format("{}_{}_{}", S::RTP_BUF_NAME, c, r), S::RTP_IDX_PARAMS, stream_rtp_word(k, g_rows, glu, r));
    seq.npu_rtp_write(std::format("{}_{}_{}", S::RTP_BUF_NAME, c, r), S::RTP_IDX_PANELS, n_panels * (uint32_t)groups);
    seq.lock_release(std::format("{}_{}_{}", S::GO_LOCK_NAME, c, r), 1);
  };
  constexpr uint32_t kMinorAndUc0 = 0x3F; // uCs 0 .. 5
  const cert::Barrier rb_start = cert::Barrier::rb4, rb_a = cert::Barrier::rb5, rb_b = cert::Barrier::rb6;
  // The first barrier: the uCs 1 .. 5 write only after uC 0 has done its work before the call. On a cold start (HW) the writes of the uCs 1 .. 5
  // were lost without it: 12 of 20 starts gave wrong x rows, and a delay of 6 reads on each uC gave none (logs/coldloop_dly*_summary.txt).
  if (per_column) seq.barrier(rb_start, kMinorAndUc0);
  const cert::UcSplit minor_of[S::COLS] = {cert::UcSplit::uc_1, cert::UcSplit::uc_3, cert::UcSplit::uc_5};
  if (!per_column) seq.uc(cert::UcSplit::uc_0);
  for (int c = 0; c < S::COLS; ++c)
    if (first(c + 1) > first(c)) { // a column with no panel stays as it is
      if (per_column) seq.uc(minor_of[c]);
      mem_ops(c, mw.x);
    }
  if (per_column) seq.barrier(rb_a, kMinorAndUc0);
  // phase B: the jobs (a channel of a mem tile: reset, locks, BDs, start; a core: DMA reset and restart, RTP words, `go`) of the columns with
  // panels go to the uCs 1 .. 5 (uC 0 sends the data): the biggest first, each to the uC with the least ops. The ops of a job stay in order.
  struct Job {
    size_t size;
    int c, group, r; // group >= 0: that write group of the mem tile of column c; else the core r of column c
  };
  std::vector<Job> jobs;
  for (int c = 0; c < S::COLS; ++c) {
    if (first(c + 1) == first(c)) continue;
    for (size_t g = 0; g < mw.groups.size(); ++g) jobs.push_back({mw.groups[g].size(), c, (int)g, 0});
    for (int r = 0; r < S::ROWS; ++r) jobs.push_back({8, c, -1, r});
  }
  auto run_job = [&](const Job &j) {
    if (j.group >= 0)
      mem_ops(j.c, mw.groups[j.group]);
    else
      core_ops(j.c, j.r, (uint32_t)(first(j.c + 1) - first(j.c)));
  };
  constexpr int kJobUcs = 5;
  if (per_column) {
    const cert::UcSplit uc_of[kJobUcs] = {cert::UcSplit::uc_1, cert::UcSplit::uc_2, cert::UcSplit::uc_3, cert::UcSplit::uc_4, cert::UcSplit::uc_5};
    std::stable_sort(jobs.begin(), jobs.end(), [](const Job &a, const Job &b) { return a.size > b.size; });
    std::vector<const Job *> by_uc[kJobUcs];
    size_t load[kJobUcs] = {};
    for (const Job &j : jobs) {
      const int u = (int)(std::min_element(load, load + kJobUcs) - load);
      by_uc[u].push_back(&j), load[u] += j.size;
    }
    for (int u = 0; u < kJobUcs; ++u) {
      seq.uc(uc_of[u]);
      for (const Job *j : by_uc[u]) run_job(*j);
    }
  } else {
    for (const Job &j : jobs) run_job(j);
  }
  seq.uc(cert::UcSplit::uc_0);
  for (int g = 0; g < groups; ++g) {
    const uint32_t bd = (uint32_t)(g % S::BD_GROUPS) * 3;
    // the x of the group before is in use until its last y
    for (int c = 0; c < S::COLS; ++c)
      if (g > 0 && first(c + 1) > first(c)) seq.npu_dma_wait({c, dma_dir::s2mm, S::SHIM_Y});
    // x of the group: shim s reads its half one time; it goes to the mem tiles of all columns
    const uint32_t src_rows = (uint32_t)g_rows / S::X_SRC;
    for (int s = 0; s < S::X_SRC; ++s)
      shim_linear(seq, {s, dma_dir::mm2s, S::SHIM_X}, bd, x, ((uint32_t)g * (uint32_t)g_rows + (uint32_t)s * src_rows) * x_row, src_rows * x_row, true);
    for (int s = 0; s < S::X_SRC; ++s) seq.npu_dma_wait({s, dma_dir::mm2s, S::SHIM_X});
    if (g == 0 && per_column) seq.barrier(rb_b, kMinorAndUc0); // the writes of phase B are done: the Q4_K may come
    for (int c = 0; c < S::COLS; ++c) {
      const uint32_t p0 = (uint32_t)first(c), n = (uint32_t)first(c + 1) - p0;
      if (!n) continue;
      // the Q4_K of the panels of the column, in DDR order (K_CHUNKS < ROWS: each chunk `dup` times in a row)
      if (dup == 1)
        shim_linear(seq, {c, dma_dir::mm2s, S::SHIM_W}, bd + 1, w, p0 * (uint32_t)kc * cw, n * (uint32_t)kc * cw);
      else
        shim_copy(seq, {c, dma_dir::mm2s, S::SHIM_W}, bd + 1, w, p0 * (uint32_t)kc * cw, {n, (uint32_t)kc, dup, cw},
                  {(uint32_t)kc * cw, cw, 0, 1});
      // stream order: panel, L block, 64 rows, the y columns of the panel
      shim_copy(seq, {c, dma_dir::s2mm, S::SHIM_Y}, bd + 2, y, (uint32_t)g * (uint32_t)g_rows * y_row + p0 * half_out,
                {n, g_blocks, (uint32_t)S::L_BLOCK, half_out}, {half_out, S::L_BLOCK * y_row, y_row, 1}, true);
    }
  }
  for (int c = 0; c < S::COLS; ++c)
    if (first(c + 1) > first(c)) seq.npu_dma_wait({c, dma_dir::s2mm, S::SHIM_Y});
}

/// stream_sequence as an app's op (program dqmm/dqmm_s). `rerun` is set (the image resets its channels in each call; a rerun call writes no state).
struct stream_metadata : npu_utils::npu_metadata {
  stream_metadata(int k, int L, int N, Bind x, Bind w, Bind y, bool glu = false)
      : npu_metadata(std::string("dqmm/") + S::PROGRAM, seq_gen), k(k), L(L), N(N), x(x), w(w), y(y), glu(glu) {
    rerun = true;
  }
  int k, L, N;
  Bind x, w, y;
  bool glu;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const stream_metadata &op = npu_utils::metadata_cast<stream_metadata>(meta);
    stream_sequence(seq, op.k, op.L, op.N, op.x, op.w, op.y, op.glu);
  }
};

// ---- dqmm_k: the run-time image with streamed K (iron/dqmm_k_design.py) ----------------------------------------------
//
//   x  [L_pad][K] bf16, L_pad = k_rows(L, tiles): L rounded up to the L block (64 or 128 rows); rows past L are read
//   w  [N / 64][K / 256][9472 B] Q4_K chunks (the same bytes as the image dqmm)
//   y  [L_pad][N] bf16 (glu: [L_pad][N / 2]); rows past L are written
//
// K: any multiple of 256 from 512 (no X_K limit). N: a multiple of 64, at least 256. An item is one L block against one round (4
// panels, one a core); the last round of a block starts at panel N / 64 - 4. The shim sends x of an item in parts of `pc` chunks
// (pc: the largest divisor of K / 256 that is at most X_PART_CHUNKS); the mem tile holds X_BUFS parts and sends each to the 4 cores.

namespace KK = dqmm_k; // the numbers of the image

/// K chunks of an x part of a call
inline int k_part_chunks(int kc) {
  for (int d = KK::X_PART_CHUNKS; d > 1; --d)
    if (kc % d == 0) return d;
  return 1;
}
/// M tiles of a call: 4 (128-row L blocks) when the rows need more than one 64-row block and the image has 4; else 2.
inline int k_tiles(int L) { return padded_rows(L) > 64 && KK::M_TILES >= 4 ? 4 : 2; }
/// L rounded up to the L block of the call
inline int k_rows(int L) {
  const int b = KK::M * k_tiles(L);
  return (L + b - 1) / b * b;
}
inline void k_check(int k, int L, int N) {
  const int64_t kc = k / KK::K_CHUNK;
  if (k <= 0 || k % KK::K_CHUNK || k < KK::K_MIN || kc * KK::CHUNK_WORDS >= (1 << 22))
    throw std::invalid_argument(std::format("dqmm_k: K {}: a multiple of {}, at least {} (the W step of a core: 22 bits)", k, (int)KK::K_CHUNK,
                                            (int)KK::K_MIN));
  if (L <= 0 || N < KK::ROUND_COLS || N % KK::N_TILE)
    throw std::invalid_argument(std::format("dqmm_k: L {} > 0, N {} a multiple of {}, at least {}", L, N, (int)KK::N_TILE, (int)KK::ROUND_COLS));
}

/// The writes of column c for a call: reset the x channels and the y send, the x lock values, the x BD words of the part, the y order.
inline void k_mem_writes(npu_utils::npu_sequence &seq, int c, int tiles, int pc) {
  const uint32_t rows = (uint32_t)(KK::M * tiles), xp_row = (uint32_t)(pc * KK::K_CHUNK / 2);
  const uint32_t ctrl[3] = {mt_s2mm_ctrl(KK::MT_S2MM_X), mt_mm2s_ctrl(KK::MT_MM2S_X), mt_mm2s_ctrl(KK::MT_MM2S_Y)};
  for (uint32_t v : {2u, 0u})
    for (uint32_t r : ctrl) seq.npu_maskwrite32(c, kMemRow, r, v, 2);
  seq.set_lock_value(std::format("{}_{}", KK::MT_XFREE_NAME, c), KK::X_BUFS);
  seq.set_lock_value(std::format("{}_{}", KK::MT_XREADY_NAME, c), 0);
  for (int i = 0; i < KK::X_BUFS; ++i) {
    seq.npu_write32(c, kMemRow, mt_s2mm_bd(KK::MT_S2MM_X, i) + 4, bd_w1(1, rows * xp_row));
    const uint32_t at = mt_mm2s_bd(KK::MT_MM2S_X, i);
    seq.npu_write32(c, kMemRow, at + 4, bd_w1(1, rows * xp_row));
    seq.npu_write32(c, kMemRow, at + 12, xp_row);                  // D1 step: a row of the part
    seq.npu_write32(c, kMemRow, at + 16, (uint32_t)KK::M * xp_row); // D2 step: an M tile
    seq.npu_write32(c, kMemRow, at + 40, (uint32_t)((i + 1) % KK::X_BUFS) << 27 | 1u << 26 | (uint32_t)tiles << 14);
  }
  if (KK::M_TILES == 4) { // the y chain is built for 4 M tiles (16 BDs); 2 M tiles: tiles 0, 1 of each core (as the image dqmm)
    constexpr uint32_t kEnds[8] = {0, 1, 4, 5, 8, 9, 12, 13};
    constexpr uint32_t kNext[2][8] = {{1, 4, 5, 8, 9, 12, 13, 0}, {1, 2, 5, 6, 9, 10, 13, 14}};
    for (int e = 0; e < 8; ++e)
      seq.npu_write32(c, kMemRow, mt_mm2s_bd(KK::MT_MM2S_Y, (int)kEnds[e]) + 40, kNext[tiles == 4][e] << 27 | 1u << 26);
  }
  for (uint32_t r : ctrl) seq.npu_write32(c, kMemRow, r + 4, 0); // start at BD 0
}

/// y = x W^T with the image dqmm_k (any K, a multiple of 256 from 512). glu: y is N / 2 wide.
inline void k_sequence(npu_utils::npu_sequence &seq, int k, int L, int N, Bind x, Bind w, Bind y, bool glu = false) {
  k_check(k, L, N);
  const int tiles = k_tiles(L), rows = KK::M * tiles, kc = k / KK::K_CHUNK, pc = k_part_chunks(kc), P = N / KK::N_TILE;
  const uint32_t x_row = (uint32_t)k / 2, xp_row = (uint32_t)(pc * KK::K_CHUNK / 2), cw = KK::CHUNK_WORDS;
  const uint32_t half_out = (uint32_t)(glu ? KK::N_TILE / 2 : KK::N_TILE) / 2, y_row = (uint32_t)P * half_out;
  if ((uint64_t)rows * y_row >= (1u << 22)) throw std::invalid_argument(std::format("dqmm_k: N {}: a y step does not fit 22 bits", N));
  struct KItem {
    int row0, p0;
  };
  std::vector<KItem> work;
  for (int r0 = 0; r0 < k_rows(L); r0 += rows)
    for (int p = 0; p < P; p += KK::ROWS) work.push_back({r0, std::min(p, P - KK::ROWS)});
  seq.uc(cert::UcSplit::per_column);
  std::vector<uint32_t> panels(KK::COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) panels[i % KK::COLS] += 1;
  for (int c = 0; c < KK::COLS; ++c) {
    if (panels[c]) k_mem_writes(seq, c, tiles, pc); // a column with no item stays as it is
    for (int r = 0; r < KK::ROWS; ++r) {
      const std::string rtp = std::format("{}_{}_{}", KK::RTP_BUF_NAME, c, r);
      seq.npu_rtp_write(rtp, KK::RTP_IDX_SHAPE, (uint32_t)tiles | (uint32_t)glu << 3 | panels[c] << 4);
      seq.npu_rtp_write(rtp, KK::RTP_IDX_K_CHUNKS, (uint32_t)kc);
      seq.lock_release(std::format("{}_{}_{}", KK::GO_LOCK_NAME, c, r), 1);
    }
  }
  std::vector<int> issued(KK::COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) {
    const int c = (int)(i % KK::COLS);
    const KItem &it = work[i];
    const uint32_t bd = (uint32_t)(issued[c] % KK::SLOTS) * 3;
    if (issued[c]++ >= KK::SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, KK::SHIM_Y});
    // x: part by part, the rows of the block, the k of the part
    shim_copy(seq, {c, dma_dir::mm2s, KK::SHIM_X}, bd, x, (uint32_t)it.row0 * x_row, {1, (uint32_t)(kc / pc), (uint32_t)rows, xp_row},
              {0, xp_row, x_row, 1});
    // W: [K chunk][core], the 4 panels of the round
    shim_copy(seq, {c, dma_dir::mm2s, KK::SHIM_W}, bd + 1, w, (uint32_t)it.p0 * (uint32_t)kc * cw, {1, (uint32_t)kc, (uint32_t)KK::ROWS, cw},
              {0, cw, (uint32_t)kc * cw, 1});
    // y: core by core (= panel), the rows of the block, the panel's columns (GLU: the 64-wide row, both halves to one place, h last)
    const uint32_t y_at = (uint32_t)it.row0 * y_row + (uint32_t)it.p0 * half_out;
    if (glu)
      shim_copy(seq, {c, dma_dir::s2mm, KK::SHIM_Y}, bd + 2, y, y_at, {(uint32_t)KK::ROWS, (uint32_t)rows, 2, half_out}, {half_out, y_row, 0, 1}, true);
    else
      shim_copy(seq, {c, dma_dir::s2mm, KK::SHIM_Y}, bd + 2, y, y_at, {1, (uint32_t)KK::ROWS, (uint32_t)rows, half_out}, {0, half_out, y_row, 1}, true);
  }
  for (int c = 0; c < KK::COLS; ++c)
    for (int i = std::max(0, issued[c] - KK::SLOTS); i < issued[c]; ++i) seq.npu_dma_wait({c, dma_dir::s2mm, KK::SHIM_Y});
  seq.uc(cert::UcSplit::uc_0);
}

/// The model of a call of dqmm_k (us): the image formula with one round an item (fitted constants of the image; NOTES.md section 3).
inline double cost_k_us(int k, int L, int N, bool glu) {
  const int tiles = k_tiles(L), blocks = k_rows(L) / (KK::M * tiles), P = N / KK::N_TILE;
  const int items = blocks * ((P + KK::ROWS - 1) / KK::ROWS), panels = (items + KK::COLS - 1) / KK::COLS, kc = k / KK::K_CHUNK;
  return kCost.img_fixed_us + panels * (kCost.img_panel_us + kc * (kCost.img_chunk_us + tiles * kCost.img_tile_us + (glu ? kCost.img_glu_chunk_us : 0.0)));
}

/// k_sequence as an app's op (program dqmm/dqmm_k). `rerun` is set (a call resets the channels it changes; the core rings stay in step).
struct k_metadata : npu_utils::npu_metadata {
  k_metadata(int k, int L, int N, Bind x, Bind w, Bind y, bool glu = false)
      : npu_metadata(std::string("dqmm/") + KK::PROGRAM, seq_gen), k(k), L(L), N(N), x(x), w(w), y(y), glu(glu) {
    rerun = true;
  }
  int k, L, N;
  Bind x, w, y;
  bool glu;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const k_metadata &op = npu_utils::metadata_cast<k_metadata>(meta);
    k_sequence(seq, op.k, op.L, op.N, op.x, op.w, op.y, op.glu);
  }
};

// ---- linear: the one entry of a projection (the engine names no program) -----------------------------------------
//
// y[L x N] = x[L x K] W^T on the Q4_K weights as they are (glu: h = silu(gate) up, y N / 2 wide). plan() picks the path, a pure function of
// K, L, N and GLU: the image dqmm_s (stream-fed, x resident in the mem tiles; a group of 256 or 512 rows) or the image dqmm (L1-fed) with the
// M tiles that fit the rows. The choice is the least modelled time (cost_us); the numbers of the model are fitted to the times measured on the
// NPU (NOTES.md section 3, kCost below). Buffers: x and y have linear_rows(K, L, N, glu) rows.

/// M tiles of the image for a call: 4 (blocks of 128 rows) when the rows need more than one 64-row block, K is at most kFourTileKMax (a 4 M tile
/// call at a larger K is slower than 64-row blocks, measured 2026-11-13) and there is no GLU; else 2 (64-row blocks).
inline constexpr int kFourTileKMax = 2048;
inline int image_tiles(int k, int L, bool glu) { return img_tiles(padded_rows(L) > 64 && !glu && k <= kFourTileKMax ? 4 : 2); }

inline double cost_image_us(int k, int L, int N, int tiles, bool glu) {
  const int rounds = N / kRoundCols, blocks = (padded_rows(L) + 32 * tiles - 1) / (32 * tiles), items = blocks * ((rounds + 1) / 2);
  const int panels = (items + COLS - 1) / COLS * 2, kc = k / K_CHUNK;
  return kCost.img_fixed_us + panels * (kCost.img_panel_us + kc * (kCost.img_chunk_us + tiles * kCost.img_tile_us + (glu ? kCost.img_glu_chunk_us : 0.0)));
}
inline double cost_stream_us(int k, int L, int N, bool glu) { return stream_cost_g_us(k, L, N, glu, stream_group_rows(k, L, N, glu)); }

/// What linear() runs for K, L, N, GLU: the stream image or an L1-fed shape.
struct Plan {
  bool stream;
  Shape shape; // the L1-fed shape with the M tiles for L (the stream path: the image shape at 2 M tiles)
  const char *app;
  double cost_us = 0;
  bool k_img = false; // the image dqmm_k (streamed K): K above X_K
};
/// A plain call (no GLU) of at most this many rows goes to dqmm_k when its model is not above the resident one. Measured 2026-11-14 (test_dqmm_k
/// --ab 1 and 2, 52 points at L <= 128, linear path): dqmm_k faster at all, median 0.78 x (0.45..0.97); at L >= 300 it is 1.1..2.0 x slower.
inline constexpr int kKSmallRows = 128;

/// resident: only the images that keep x in the mem tile (dqmm, dqmm_s); an A/B uses it.
inline Plan plan(int k, int L, int N, bool glu = false, bool resident = false) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("dqmm::plan: L {} and N {} must be positive", L, N));
  if (k > kRtMax) { // K above the x store of the resident images: x goes through the mem tile in K parts
    k_check(k, L, N);
    return {false, Shape{k, glu, false, k_tiles(L), KK::PROGRAM}, KK::PROGRAM, cost_k_us(k, L, N, glu), true};
  }
  if (k <= 0 || k % K_PAD) throw std::invalid_argument(std::format("dqmm::plan: K {}: a multiple of {}", k, (int)K_PAD));
  // the image: N a multiple of the round (256), at least 2 rounds; the stream image: N a multiple of 64
  const bool image_ok = N % kRoundCols == 0 && N / kRoundCols >= 2;
  const bool stream_ok = N % S::N_TILE == 0 && stream_group_rows(k, L, N, glu) != 0 && (int64_t)S::L_BLOCK * (N / S::N_TILE * (glu ? S::N_TILE / 4 : S::N_TILE / 2)) < (1 << 22);
  if (!image_ok && !stream_ok) throw std::invalid_argument(std::format("dqmm::plan: N {} is not served (a multiple of 64 for the stream image)", N));
  const int tiles = image_tiles(k, L, glu);
  const Shape s = img_shape(k, tiles, glu);
  const double ci = image_ok ? cost_image_us(k, L, N, tiles, glu) : 1e30, cs = stream_ok ? cost_stream_us(k, L, N, glu) : 1e30;
  const double cr = std::min(ci, cs), ck = cost_k_us(k, L, N, glu);
  if (!resident && !glu && L <= kKSmallRows && N >= KK::ROWS * KK::N_TILE && ck <= cr)
    return {false, Shape{k, glu, false, k_tiles(L), KK::PROGRAM}, KK::PROGRAM, ck, true};
  if (cs < ci) return {true, s, S::PROGRAM, cs};
  return {false, s, app_name(s), ci};
}

/// Rows that x and y of linear() must have: L rounded up to what the program reads and writes.
inline int linear_rows(int k, int L, int N, bool glu = false) {
  const Plan p = plan(k, L, N, glu);
  return p.k_img ? k_rows(L) : p.stream ? stream_padded_rows(k, L, N, glu) : padded_rows(L);
}

/// linear() as an app's op (program dqmm/<plan(K, L, N, GLU).app>). `rerun` is set for the stream image (see stream_metadata).
struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int k, int L, int N, bool glu, Bind x, Bind w, Bind y)
      : linear_metadata(plan(k, L, N, glu), k, L, N, glu, x, w, y) {}
  /// resident: plan() among dqmm and dqmm_s only (an A/B against dqmm_k).
  linear_metadata(int k, int L, int N, bool glu, Bind x, Bind w, Bind y, bool resident)
      : linear_metadata(plan(k, L, N, glu, resident), k, L, N, glu, x, w, y) {}
  Plan p;
  int k, L, N;
  bool glu;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    if (op.p.k_img)
      k_sequence(seq, op.k, op.L, op.N, op.x, op.w, op.y, op.glu);
    else if (op.p.stream)
      stream_sequence(seq, op.k, op.L, op.N, op.x, op.w, op.y, op.glu);
    else
      sequence(seq, op.p.shape, op.L, op.N, op.x, op.w, op.y);
  }

private:
  linear_metadata(const Plan &p, int k, int L, int N, bool glu, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm/") + p.app, seq_gen), p(p), k(k), L(L), N(N), glu(glu), x(x), w(w), y(y) {
    rerun = p.stream || p.k_img;
  }
};

} // namespace dqmm
