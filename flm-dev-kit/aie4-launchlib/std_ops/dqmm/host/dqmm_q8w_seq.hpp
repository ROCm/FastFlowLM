//===- dqmm_q8w_seq.hpp - design q8w of dqmm: y = x W^T on packed Q8_0 W -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The sequences of dqmm (host/dqmm_seq.hpp: the image dqmm and the stream image dqmm_s) on Q8_0 weights: programs dqmm_q8w (use-once,
// L1-fed) and dqmm_q8w_s (stream-fed), iron/dqmm_q8w_design.py and iron/dqmm_q8w_s_design.py. Only W differs from design bf16.
// The engine calls linear_metadata(k, L, N, glu, x, w, y) (plan() picks the program, rerun = true) and sizes x, y with linear_rows().
//
//   x  [rows][K] bf16, rows = linear_rows(K, L, N, glu) (L rounded up to 64, or to the 256 / 512-row group of the stream image);
//      rows past L are read (any finite values)
//   w  packed Q8_0 (the bytes of mvm q8w): [N / 64 panels][K / 256 chunks][17408 B]; a chunk = d fp16 [8 blocks][64 rows] (1024 B),
//      then q int8 [8 blocks][64 rows][32 k] (16384 B). N K 34 / 32 B in all. GLU: panel p = gate rows 32 p .. over up rows 32 p ..
//      Made from llama.cpp block_q8_0 rows by pack_rows / pack_glu_rows below.
//   y  [rows][N] bf16 (GLU [rows][N / 2]: h = bf16(bf16(silu(g)) u)); rows past L are written
//
// Math: w = bf16(d q) (one rounding; d q has 19 significant bits at most), fp32 sums in the bf16 MMAC, y RNE to bf16.
// Limits: K a multiple of K_PAD (512), 512 .. X_K (no streamed-K image in q8w); N a multiple of 256 (the use-once image: at least 512)
// or of 64 (the stream image, K >= 1024); L >= 1, no upper limit. Bind offsets 4 KiB aligned.
// L1 of the use-once image: ONE 17408 B q slot (two do not fit next to the 4 M tile sums); the stream image as dqmm_s.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "dqmm_q8w_params.hpp"
#include "dqmm_q8w_s_params.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace dqmm_q8w {

using npu_utils::dma_dir;
constexpr int kRoundCols = ROUND_COLS; // output features per round

/// One app's knobs (its kernel binary): K, GLU, bf16 weights.
struct Shape {
  int k = K_TOTAL;
  bool glu = false;
  int m_tiles = M_TILES;                                 // 2 or 4 (the projections)
  const char *app = PROGRAM;
  bool rt_k = false; // the run-time image (program dqmm): the call sets K, M tiles and GLU (RTP word, mem tile words); else the build's
  int l_block() const { return M * m_tiles; }
  int replays() const { return X_REPLAYS; }
  int k_chunks() const { return k / K_CHUNK; }
  int n_out() const { return glu ? N_TILE / 2 : N_TILE; } // y columns per panel
  uint32_t chunk_words() const { return CHUNK_WORDS; }
};

/// The app built with `s`'s knobs.
inline const char *app_name(const Shape &s) {
  if (s.rt_k) return s.app; // the run-time image: one app for each K, M tiles and GLU
  throw std::invalid_argument(
      std::format("dqmm_q8w: no app for K {} glu {} m_tiles {}", s.k, s.glu, s.m_tiles));
}

/// L rounded up to the 64-row L block of the projections
inline int padded_rows(int L) { return (L + 63) / 64 * 64; }

/// The run-time image (program dqmm) at K, M tiles (1, 2, 4) and GLU. K: a multiple of K_PAD, at most X_K (the K of its x store).
/// M tiles: at most X_ROWS / M (the rows of its x store). GLU: 1 or 2 M tiles, y [L][N / 2].
inline constexpr int kRtMax = dqmm_q8w::X_K;
inline constexpr int kImgTiles = dqmm_q8w::X_ROWS / M; // the most M tiles of a call
static_assert(dqmm_q8w::K_TOTAL == kRtMax && kImgTiles >= 1 && kImgTiles <= dqmm_q8w::M_TILES, "the image is built from X_K and X_ROWS");
/// `want` M tiles, or the most the image has (X_ROWS 32 or 64).
constexpr int img_tiles(int want) { return std::min(want, kImgTiles); }
inline Shape img_shape(int k, int m_tiles, bool glu) {
  if (k <= 0 || k % dqmm_q8w::K_PAD || k > kRtMax)
    throw std::invalid_argument(std::format("dqmm_q8w: K {} of the run-time image: a multiple of {}, at most {}", k,
                                            (int)dqmm_q8w::K_PAD, kRtMax));
  if (m_tiles != 1 && m_tiles != 2 && m_tiles != 4) throw std::invalid_argument("dqmm_q8w: the image takes 1, 2 or 4 M tiles");
  if (m_tiles > kImgTiles)
    throw std::invalid_argument(std::format("dqmm_q8w: {} M tiles are {} rows of x: X_ROWS {} of the config is less", m_tiles,
                                            m_tiles * M, (int)dqmm_q8w::X_ROWS));
  if (glu && m_tiles == 4) throw std::invalid_argument("dqmm_q8w: GLU on the image: 1 or 2 M tiles (the stream image takes L > 64)");
  Shape s{k, glu, m_tiles, dqmm_q8w::PROGRAM};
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
    throw std::invalid_argument(std::format("dqmm_q8w: L {} > 0, N {} a multiple of {}, at least {}", L, N, kRoundCols,
                                            kRoundCols * s.replays()));
}

/// The items of every L block of [L_pad x N] (or of every job), in hand-out order.
inline std::vector<Item> items(const Shape &s, int rows, int N, Bind w) {
  const int rounds = N / kRoundCols, R = s.replays(), lb_rows = s.l_block();
  const int blocks = (rows + lb_rows - 1) / lb_rows;
  std::vector<Item> v;
  for (int lb = 0; lb < blocks; ++lb) {
    const bool dup = (lb + 1) * lb_rows > rows; // 64 rows left of a 128-row block
    for (int r = 0; r < rounds; r += R)
      v.push_back({lb, std::min(r, rounds - R), w,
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

inline void dyn_k_collect(npu_utils::npu_sequence &seq, int c, const Shape &s, std::vector<npu_utils::uc_write32> &set,
                          std::vector<npu_utils::uc_write32> &bds, std::vector<npu_utils::uc_write32> &starts) {
  namespace P2 = dqmm_q8w; // the image's numbers
  const uint32_t R = (uint32_t)s.replays(), x_row = (uint32_t)s.k / 2, lb_rows = (uint32_t)s.l_block();
  std::vector<uint32_t> ctrl = {mt_s2mm_ctrl(P2::MT_S2MM_X), mt_mm2s_ctrl(P2::MT_MM2S_X)};
  if (is_img(s)) ctrl.push_back(mt_mm2s_ctrl(P2::MT_MM2S_Y)); // the y chain restarts at BD 0 with its new order
  auto bw = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, kMemRow, off), v}); };
  for (uint32_t r : ctrl) {
    set.push_back({seq.tile_addr(c, kMemRow, r), 2});
    bw(r, 0);
    starts.push_back({seq.tile_addr(c, kMemRow, r + 4), 0}); // start at BD 0
  }
  for (int i = 0; i < 2; ++i) bw(mt_s2mm_bd(P2::MT_S2MM_X, i) + 4, bd_w1(R, lb_rows * x_row));
  for (uint32_t j = 0; j < 2 * R; ++j) {
    const uint32_t at = mt_mm2s_bd(P2::MT_MM2S_X, (int)j);
    bw(at + 4, bd_w1(1, lb_rows * x_row));
    bw(at + 12, x_row);              // D1 step: a row
    bw(at + 16, (uint32_t)M * x_row); // D2 step: an M tile
  }
  if (is_img(s)) {
    for (uint32_t j = 0; j < 2 * R; ++j)
      bw(mt_mm2s_bd(P2::MT_MM2S_X, (int)j) + 40, ((j + 1) % (2 * R)) << 27 | 1u << 26 | (uint32_t)s.m_tiles << 14);
    constexpr uint32_t kEnds[8] = {0, 1, 4, 5, 8, 9, 12, 13};
    constexpr uint32_t kNext[3][8] = {{4, 5, 8, 9, 12, 13, 1, 0},
                                      {1, 4, 5, 8, 9, 12, 13, 0},
                                      {1, 2, 5, 6, 9, 10, 13, 14}};
    const uint32_t *next = kNext[s.m_tiles == 1 ? 0 : s.m_tiles == 2 ? 1 : 2];
    for (int e = 0; e < 8; ++e)
      bw(mt_mm2s_bd(P2::MT_MM2S_Y, (int)kEnds[e]) + 40, next[e] << 27 | 1u << 26);
  }
}

/// The writes of column c for a call with K: 4 channel resets, 2 lock values, 2 + 3 X_REPLAYS * 2 BD words, 2 task starts.
inline void dyn_k_writes(npu_utils::npu_sequence &seq, int c, const Shape &s) {
  std::vector<npu_utils::uc_write32> set, bds, starts;
  dyn_k_collect(seq, c, s, set, bds, starts);
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  seq.set_lock_value(std::format("{}_{}", dqmm_q8w::MT_XFREE_NAME, c), 2 * (uint32_t)s.replays());
  seq.set_lock_value(std::format("{}_{}", dqmm_q8w::MT_XREADY_NAME, c), 0);
  seq.npu_write32_chain(starts);
}

/// The transfers and waits of `work`. An item has 2 + R shim BDs: x, the W of each of its R rounds, y.
inline void send_items(npu_utils::npu_sequence &seq, const Shape &s, const std::vector<Item> &work, int N, Bind x, Bind y) {
  const uint32_t cw = s.chunk_words(), kc = s.k_chunks(), R = s.replays();
  const uint32_t lb_rows = s.l_block(), x_block = lb_rows * s.k / 2, y_row = (uint32_t)(N / N_TILE * s.n_out() / 2);
  const uint32_t round_w = ROWS * kc * cw, half_out = (uint32_t)s.n_out() / 2;
  std::vector<int> issued(COLS, 0);
  if (s.rt_k) {
    if (s.k <= 0 || s.k % dqmm_q8w::K_PAD || s.k > kRtMax)
      throw std::invalid_argument(std::format("dqmm_q8w: K {} of the run-time image: a multiple of {}, at most {}", s.k,
                                              (int)dqmm_q8w::K_PAD, kRtMax));
    std::vector<uint32_t> panels(COLS, 0);
    for (size_t i = 0; i < work.size(); ++i) panels[i % COLS] += R;
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (int c = 0; c < COLS; ++c) {
      if (panels[c]) dyn_k_collect(seq, c, s, set, bds, starts);
      for (int r = 0; r < ROWS; ++r)
        bds.push_back({seq.buffer_addr(std::format("{}_{}_{}", dqmm_q8w::RTP_BUF_NAME, c, r), 0),
                       kc | (uint32_t)s.m_tiles << 5 | (uint32_t)s.glu << 8 | panels[c] << 9});
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (int c = 0; c < COLS; ++c)
      if (panels[c]) {
        seq.set_lock_value(std::format("{}_{}", dqmm_q8w::MT_XFREE_NAME, c), 2 * R);
        seq.set_lock_value(std::format("{}_{}", dqmm_q8w::MT_XREADY_NAME, c), 0);
      }
    seq.npu_write32_chain(starts);
    for (int c = 0; c < COLS; ++c)
      for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", dqmm_q8w::GO_LOCK_NAME, c, r), 1);
  }
  for (size_t base = 0; base < work.size(); base += COLS) {
    const size_t end = std::min(work.size(), base + (size_t)COLS);
    for (size_t i = base; i < end; ++i) {
      const int c = (int)(i % COLS);
      if (issued[c] >= SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    }
    std_ops::BdBatch batch(seq);
    for (size_t i = base; i < end; ++i) {
      const int c = (int)(i % COLS);
      const Item &it = work[i];
      const uint32_t bd = (uint32_t)(issued[c]++ % SLOTS) * (2 + R);
      if (it.dup)
        batch.copy({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::i32, x, (uint32_t)it.row0 * (s.k / 2), {1, 2, 64, (uint32_t)s.k / 2},
                   {0, 0, (uint32_t)s.k / 2, 1});
      else
        batch.linear({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::i32, x, (uint32_t)it.row0 * (s.k / 2), x_block);
      // A Q8_0 chunk is 4352 words, more than a 12-bit shim D0: two halves, and one BD a round (no dimension left for R).
      for (uint32_t rr = 0; rr < R; ++rr)
        batch.copy({c, dma_dir::mm2s, SHIM_W}, bd + 1 + rr, Dtype::i32, it.w, ((uint32_t)it.round + rr) * round_w,
                   {kc, ROWS, 2, cw / 2}, {cw, kc * cw, cw / 2, 1});
      if (it.dup)
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, bd + 1 + R, Dtype::i32, y,
                   (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                   {R * ROWS, 2, 64, half_out}, {half_out, 0, y_row, 1}, true);
      else if (is_img(s) && s.glu)
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, bd + 1 + R, Dtype::i32, y,
                   (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                   {R * ROWS, lb_rows, 2, half_out}, {half_out, y_row, 0, 1}, true);
      else
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, bd + 1 + R, Dtype::i32, y,
                   (uint32_t)it.row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                   {1, R * ROWS, lb_rows, half_out}, {0, half_out, y_row, 1}, true);
    }
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

/// y = x W^T: the projections (qkv, z, out, router, the shared expert).
inline void sequence(npu_utils::npu_sequence &seq, const Shape &s, int L, int N, Bind x, Bind w, Bind y) {
  check(s, L, N);
  if (s.m_tiles == 1)
    throw std::invalid_argument("dqmm_q8w::sequence: 64 or 128-row L blocks only");
  send_items(seq, s, items(s, padded_rows(L), N, w), N, x, y);
}

// ---- dqmm_q8w_s: the stream image (iron/dqmm_q8w_s_design.py; dqmm_s_design.py) -------------------------------------------------------------------
//
//   x  [L_pad][K] bf16, L_pad = stream_padded_rows(K, L, N, glu); rows past L are read (any finite values)
//   w  [N / 64][K / 256][17408 B] packed Q8_0 chunks (the same bytes as the image dqmm_q8w); K >= 1024 (a chunk a core at least)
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
// Before the data, a call writes what differs between calls (stream_mem_writes, stream_core_writes), all on uC 0: the mem tile
// channels are reset, the free locks get their start values, the BD words (base address, length, steps, next BD) are written and
// the channels start at BD 0; the core DMA is reset and restarted at its first W BD (the ring of a core closes there); the RTP
// words and the lock `go` start the cores. Then uC 0 sends the data.

namespace S = dqmm_q8w_s; // the numbers of the image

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
inline constexpr Cost kCost = {20.6413, 3.6877, 0.3236, 0.6136, 0.1709, 40.1174, 1.9389, 12.6033, 0.3442, 1.5247, 0.1874, 0.0561, 0.2050};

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
  // K 512 (2 chunks for 4 cores) would send each chunk twice in one shim BD: a 4352-word chunk does not fit the 12-bit D0 (the image takes it)
  if (k < S::ROWS * S::K_CHUNK || k % S::K_PAD || k > S::X_K)
    throw std::invalid_argument(std::format("dqmm_q8w_s: K {}: a multiple of {}, {} .. {} (X_K of the config)", k, (int)S::K_PAD,
                                            S::ROWS * S::K_CHUNK, (int)S::X_K));
  if (L <= 0 || N <= 0 || N % S::N_TILE)
    throw std::invalid_argument(std::format("dqmm_q8w_s: L {} > 0, N {} a multiple of {}", L, N, (int)S::N_TILE));
  if (stream_group_rows(k, L, N, glu) == 0) throw std::invalid_argument(std::format("dqmm_q8w_s: the x store holds no group at K {}", k));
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

/// y = x W^T with the image dqmm_s: N a multiple of 64. glu: h = silu(gate) up, y is N / 2 wide. All on uC 0.
inline void stream_sequence(npu_utils::npu_sequence &seq, int k, int L, int N, Bind x, Bind w, Bind y, bool glu = false) {
  stream_check(k, L, N, glu);
  const int g_rows = stream_group_rows(k, L, N, glu), panels = N / S::N_TILE, groups = stream_padded_rows(k, L, N, glu) / g_rows, kc = k / S::K_CHUNK;
  const uint32_t x_row = (uint32_t)k / 2, half_out = (uint32_t)(glu ? S::N_TILE / 2 : S::N_TILE) / 2;
  const uint32_t y_row = (uint32_t)panels * half_out, g_blocks = (uint32_t)g_rows / S::L_BLOCK;
  const uint32_t cw = S::Q4_CHUNK_WORDS;
  if ((uint64_t)S::L_BLOCK * y_row >= (1u << 22))
    throw std::invalid_argument(std::format("dqmm_q8w_s: N {}: a shim stride of the L block does not fit 22 bits", N));
  auto first = [&](int c) { return panels * c / S::COLS; };
  // The writes of the call: first the x channels of the mem tiles, then the rest (the other channels of the mem tiles, the cores).
  const StreamWrites mw = stream_mem_writes_split(k, g_rows, glu);
  const char *lock_names[3] = {S::MT_QFREE_NAME, S::MT_WFREE_NAME, S::MT_YFREE_NAME};
  // uC DMA chains (no order in a chain): the resets, then the reset ends with the plain BD words (and the RTP words); then the lock
  // values and masked words as plain ops; then the starts (the word after a control word). A reset is a plain word: the design sets
  // no other bit of a DMA control word (CDO, 2026-11-18).
  std::vector<Wr> all_mw = mw.x;
  for (const auto &grp : mw.groups) all_mw.insert(all_mw.end(), grp.begin(), grp.end());
  std::set<uint32_t> mt_ctrls;
  for (const Wr &op : all_mw)
    if (op.mask == 2) mt_ctrls.insert(op.offset);
  std::array<std::vector<Wr>, S::ROWS> c_ops;
  for (int r = 0; r < S::ROWS; ++r) c_ops[r] = stream_core_writes(k, g_rows, r);
  std::vector<npu_utils::uc_write32> set, bds, starts;
  for (int c = 0; c < S::COLS; ++c) {
    const uint32_t n_panels = (uint32_t)(first(c + 1) - first(c));
    if (!n_panels) continue;
    for (const Wr &op : all_mw) {
      const npu_utils::uc_write32 uw = {seq.tile_addr(c, kMemRow, op.offset), op.value};
      if (op.mask == 2) (op.value ? set : bds).push_back(uw);
      else if (!op.mask) (mt_ctrls.count(op.offset - 4) ? starts : bds).push_back(uw);
    }
    for (int r = 0; r < S::ROWS; ++r) {
      for (const Wr &op : c_ops[r]) {
        const npu_utils::uc_write32 uw = {seq.tile_addr(c, 2 + r, op.offset), op.value};
        if (op.mask == 2) (op.value ? set : bds).push_back(uw);
        else if (!op.mask) starts.push_back(uw);
      }
      const std::string rtp = std::format("{}_{}_{}", S::RTP_BUF_NAME, c, r);
      bds.push_back({seq.buffer_addr(rtp, S::RTP_IDX_PARAMS), stream_rtp_word(k, g_rows, glu, r)});
      bds.push_back({seq.buffer_addr(rtp, S::RTP_IDX_PANELS), n_panels * (uint32_t)groups});
    }
  }
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  for (int c = 0; c < S::COLS; ++c) {
    if (first(c + 1) == first(c)) continue;
    for (const Wr &op : all_mw)
      if (op.mask >= kLockQFree && op.mask <= kLockYFree)
        seq.set_lock_value(std::format("{}_{}_{}", lock_names[op.mask - kLockQFree], c, op.offset), op.value);
      else if (op.mask && op.mask != 2)
        seq.npu_maskwrite32(c, kMemRow, op.offset, op.value, op.mask);
    for (int r = 0; r < S::ROWS; ++r)
      for (const Wr &op : c_ops[r])
        if (op.mask && op.mask != 2) seq.npu_maskwrite32(c, 2 + r, op.offset, op.value, op.mask);
  }
  seq.npu_write32_chain(starts);
  for (int c = 0; c < S::COLS; ++c)
    if (first(c + 1) > first(c))
      for (int r = 0; r < S::ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", S::GO_LOCK_NAME, c, r), 1);
  for (int g = 0; g < groups; ++g) {
    const uint32_t bd = (uint32_t)(g % S::BD_GROUPS) * 3;
    for (int c = 0; c < S::COLS; ++c)
      if (g > 0 && first(c + 1) > first(c)) seq.npu_dma_wait({c, dma_dir::s2mm, S::SHIM_Y});
    const uint32_t src_rows = (uint32_t)g_rows / S::X_SRC;
    {
      std_ops::BdBatch bx(seq);
      for (int s = 0; s < S::X_SRC; ++s)
        bx.linear({s, dma_dir::mm2s, S::SHIM_X}, bd, Dtype::i32, x, ((uint32_t)g * (uint32_t)g_rows + (uint32_t)s * src_rows) * x_row,
                  src_rows * x_row, true);
      bx.emit();
    }
    for (int s = 0; s < S::X_SRC; ++s) seq.npu_dma_wait({s, dma_dir::mm2s, S::SHIM_X});
    std_ops::BdBatch bwy(seq);
    for (int c = 0; c < S::COLS; ++c) {
      const uint32_t p0 = (uint32_t)first(c), n = (uint32_t)first(c + 1) - p0;
      if (!n) continue;
      bwy.linear({c, dma_dir::mm2s, S::SHIM_W}, bd + 1, Dtype::i32, w, p0 * (uint32_t)kc * cw, n * (uint32_t)kc * cw);
      bwy.copy({c, dma_dir::s2mm, S::SHIM_Y}, bd + 2, Dtype::i32, y, (uint32_t)g * (uint32_t)g_rows * y_row + p0 * half_out,
               {n, g_blocks, (uint32_t)S::L_BLOCK, half_out}, {half_out, S::L_BLOCK * y_row, y_row, 1}, true);
    }
    bwy.emit();
  }
  for (int c = 0; c < S::COLS; ++c)
    if (first(c + 1) > first(c)) seq.npu_dma_wait({c, dma_dir::s2mm, S::SHIM_Y});
}

// ---- linear: the one entry of a projection (the engine names no program) -----------------------------------------
//
// y[L x N] = x[L x K] W^T on the packed Q8_0 weights (glu: h = silu(gate) up, y N / 2 wide). plan() picks the program, a pure function of
// K, L, N and GLU: the stream image dqmm_q8w_s (x resident in the mem tiles; a group of 256 or 512 rows) or the use-once image dqmm_q8w
// (L1-fed) with the M tiles that fit the rows. The choice is the least modelled time; kCost is the fit of design bf16 (Q4_K, NOTES.md
// section 3), used here as it is (the q8w times are in README.md). Buffers: x and y have linear_rows(K, L, N, glu) rows.

/// M tiles of the image for a call: 4 (blocks of 128 rows) when the rows need more than one 64-row block, K is at most kFourTileKMax (a 4 M tile
/// call at a larger K is slower than 64-row blocks, design bf16, measured 2026-11-13) and there is no GLU; else 2 (64-row blocks).
inline constexpr int kFourTileKMax = 2048;
inline int image_tiles(int k, int L, bool glu) { return img_tiles(padded_rows(L) > 64 && !glu && k <= kFourTileKMax ? 4 : 2); }

inline double cost_image_us(int k, int L, int N, int tiles, bool glu) {
  const int rounds = N / kRoundCols, blocks = (padded_rows(L) + 32 * tiles - 1) / (32 * tiles), items = blocks * ((rounds + 1) / 2);
  const int panels = (items + COLS - 1) / COLS * 2, kc = k / K_CHUNK;
  return kCost.img_fixed_us + panels * (kCost.img_panel_us + kc * (kCost.img_chunk_us + tiles * kCost.img_tile_us + (glu ? kCost.img_glu_chunk_us : 0.0)));
}
inline double cost_stream_us(int k, int L, int N, bool glu) { return stream_cost_g_us(k, L, N, glu, stream_group_rows(k, L, N, glu)); }

/// The program of a call: plan() picks (kAuto), or a test forces one.
enum class Path { kAuto, kImage, kStream };

/// What linear() runs for K, L, N, GLU: the stream image or the use-once image with its shape.
struct Plan {
  bool stream;
  Shape shape; // the use-once image's shape with the M tiles for L
  const char *app;
  double cost_us = 0;
};

inline Plan plan(int k, int L, int N, bool glu = false, Path path = Path::kAuto) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("dqmm_q8w::plan: L {} and N {} must be positive", L, N));
  if (k <= 0 || k % K_PAD || k > kRtMax)
    throw std::invalid_argument(std::format("dqmm_q8w::plan: K {}: a multiple of {}, at most {} (X_K; q8w has no streamed-K image)", k,
                                            (int)K_PAD, kRtMax));
  // the image: N a multiple of the round (256), at least 2 rounds; the stream image: N a multiple of 64, K at least a chunk a core
  const bool image_ok = path != Path::kStream && N % kRoundCols == 0 && N / kRoundCols >= 2;
  const bool stream_ok = path != Path::kImage && k >= S::ROWS * S::K_CHUNK && N % S::N_TILE == 0 && stream_group_rows(k, L, N, glu) != 0 &&
                         (int64_t)S::L_BLOCK * (N / S::N_TILE * (glu ? S::N_TILE / 4 : S::N_TILE / 2)) < (1 << 22);
  if (!image_ok && !stream_ok)
    throw std::invalid_argument(std::format("dqmm_q8w::plan: K {} N {} is not served (the image: N a multiple of 256, at least 512; the stream "
                                            "image: N a multiple of 64 and K at least 1024)", k, N));
  const int tiles = image_tiles(k, L, glu);
  const Shape s = img_shape(k, tiles, glu);
  const double ci = image_ok ? cost_image_us(k, L, N, tiles, glu) : 1e30, cs = stream_ok ? cost_stream_us(k, L, N, glu) : 1e30;
  if (cs < ci) return {true, s, S::PROGRAM, cs};
  return {false, s, app_name(s), ci};
}

/// Rows that x and y of linear() must have: L rounded up to what the program reads and writes.
inline int linear_rows(int k, int L, int N, bool glu = false, Path path = Path::kAuto) {
  const Plan p = plan(k, L, N, glu, path);
  return p.stream ? stream_padded_rows(k, L, N, glu) : padded_rows(L);
}

/// linear() as an app's op (program dqmm_q8w/<plan(K, L, N, GLU).app>). rerun = true: both images reset what they change in each call.
struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int k, int L, int N, bool glu, Bind x, Bind w, Bind y, Path path = Path::kAuto)
      : linear_metadata(plan(k, L, N, glu, path), k, L, N, glu, x, w, y) {}
  Plan p;
  int k, L, N;
  bool glu;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    if (op.p.stream)
      stream_sequence(seq, op.k, op.L, op.N, op.x, op.w, op.y, op.glu);
    else
      sequence(seq, op.p.shape, op.L, op.N, op.x, op.w, op.y);
  }

private:
  linear_metadata(const Plan &p, int k, int L, int N, bool glu, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm_q8w/") + p.app, seq_gen), p(p), k(k), L(L), N(N), glu(glu), x(x), w(w), y(y) {
    rerun = true;
  }
};

// ---- the packed Q8_0 layout (the bytes of mvm q8w): the engine packs W at load ---------------------------------------------
//
// Source: llama.cpp block_q8_0 rows, K / 32 blocks of [fp16 d][32 int8 q] = 34 B. Packed: [M / 64 panels][K / 256 chunks][17408 B],
// a chunk = d [8 blocks][64 rows] fp16, then q [8 blocks][64 rows][32 k] int8. GLU: panel p = gate rows 32 p .. 32 p + 31 (chunk rows
// 0..31) over up rows 32 p .. (chunk rows 32..63).

inline constexpr int kQ8Block = 32, kQ8BlockBytes = 34, kQ8ChunkRows = 64, kQ8ChunkK = 256, kQ8ChunkBlocks = kQ8ChunkK / kQ8Block;
inline constexpr size_t kQ8ChunkBytes = (size_t)kQ8ChunkBlocks * kQ8ChunkRows * (2 + kQ8Block); // 17408
inline constexpr size_t kQ8DBytes = (size_t)kQ8ChunkBlocks * kQ8ChunkRows * 2;                    // 1024
static_assert(kQ8ChunkBytes == (size_t)CHUNK_BYTES && kQ8DBytes == (size_t)Q8_QS_OFF, "the packed chunk of the params header");

/// Bytes of a packed [M][K] Q8_0 matrix: M K 34 / 32.
inline size_t weight_bytes(int K, int M) { return (size_t)M * (size_t)K / kQ8Block * kQ8BlockBytes; }

/// Packs rows[0 .. 64) (pointers to llama.cpp rows; nullptr = a zero row) into dst (weight_bytes(K, 64) B, one panel).
inline void pack_panel(int K, uint8_t *dst, const uint8_t *const rows[kQ8ChunkRows]) {
  if (K <= 0 || K % kQ8ChunkK) throw std::invalid_argument(std::format("dqmm_q8w::pack: K {} a multiple of {}", K, kQ8ChunkK));
  for (int ch = 0; ch < K / kQ8ChunkK; ++ch) {
    uint8_t *c = dst + (size_t)ch * kQ8ChunkBytes;
    for (int b = 0; b < kQ8ChunkBlocks; ++b)
      for (int n = 0; n < kQ8ChunkRows; ++n) {
        uint8_t *d = c + ((size_t)b * kQ8ChunkRows + n) * 2;
        uint8_t *q = c + kQ8DBytes + ((size_t)b * kQ8ChunkRows + n) * kQ8Block;
        if (!rows[n]) {
          std::memset(d, 0, 2), std::memset(q, 0, kQ8Block);
          continue;
        }
        const uint8_t *src = rows[n] + (size_t)(ch * kQ8ChunkBlocks + b) * kQ8BlockBytes;
        std::memcpy(d, src, 2), std::memcpy(q, src + 2, kQ8Block);
      }
  }
}

/// q8_rows: M llama.cpp rows (K / 32 blocks each). dst: weight_bytes(K, M) B. M a multiple of 64.
inline void pack_rows(int K, uint8_t *dst, const uint8_t *q8_rows, int M) {
  if (M <= 0 || M % kQ8ChunkRows) throw std::invalid_argument(std::format("dqmm_q8w::pack_rows: M {} a multiple of {}", M, kQ8ChunkRows));
  const size_t row_bytes = (size_t)K / kQ8Block * kQ8BlockBytes;
  for (int p = 0; p < M / kQ8ChunkRows; ++p) {
    const uint8_t *rows[kQ8ChunkRows];
    for (int n = 0; n < kQ8ChunkRows; ++n) rows[n] = q8_rows + (size_t)(p * kQ8ChunkRows + n) * row_bytes;
    pack_panel(K, dst + weight_bytes(K, kQ8ChunkRows) * (size_t)p, rows);
  }
}

/// GLU: gate_rows and up_rows n_half llama.cpp rows each (n_half a multiple of 32). dst: weight_bytes(K, 2 n_half) B.
inline void pack_glu_rows(int K, uint8_t *dst, const uint8_t *gate_rows, const uint8_t *up_rows, int n_half) {
  constexpr int kHalf = kQ8ChunkRows / 2;
  if (n_half <= 0 || n_half % kHalf) throw std::invalid_argument(std::format("dqmm_q8w::pack_glu_rows: n_half {} a multiple of {}", n_half, kHalf));
  const size_t row_bytes = (size_t)K / kQ8Block * kQ8BlockBytes;
  for (int p = 0; p < n_half / kHalf; ++p) {
    const uint8_t *rows[kQ8ChunkRows];
    for (int n = 0; n < kHalf; ++n) {
      rows[n] = gate_rows + (size_t)(p * kHalf + n) * row_bytes;
      rows[kHalf + n] = up_rows + (size_t)(p * kHalf + n) * row_bytes;
    }
    pack_panel(K, dst + weight_bytes(K, kQ8ChunkRows) * (size_t)p, rows);
  }
}

} // namespace dqmm_q8w
