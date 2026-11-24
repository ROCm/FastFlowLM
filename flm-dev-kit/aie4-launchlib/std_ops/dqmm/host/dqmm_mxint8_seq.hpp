//===- dqmm_mxint8_seq.hpp - the runtime sequence of dqmm_mxint8 -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = x[L x K] W^T on all 12 cores (iron/dqmm_mx_design.py). Buffers:
//
//   x  [rows][K / 32 blocks of 33 B] MXINT8, rows = linear_rows(K, L, glu); rows past L are read (any finite blocks)
//   w  [N / 64][K / 256][9472 B] Q4_K chunks (the bytes of dqmm)
//   y  [rows][N] bf16 (glu: [rows][N / 2], h = bf16(bf16(silu(g)) u), 32 for each 64-row panel of w); rows past L are written
//
// The work is items: one L block (64 rows: 1 M tile, or 128 rows: 2 M tiles) against X_REPLAYS rounds, a round being one
// 64-wide panel on each of the 4 cores of a column. Items go to the columns in turn, SLOTS in flight a column. The call sets
// K, M tiles and GLU: the RTP word and `go` of each core, and the mem tile words that depend on them (dyn_writes). All on uC 0.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "dqmm_mx_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace dqmm_mx {

using npu_utils::dma_dir;

/// int32 of a row of x (K / 32 blocks of 33 B).
constexpr uint32_t x_row_words(int k) { return (uint32_t)k * MX_BLOCK_BYTES / MX_BLOCK / 4; }

/// The shape of a call: K, M tiles (1: L <= 64, else 2 when the image has X_ROWS 128) and GLU.
struct Shape {
  int k = X_K;
  int m_tiles = M_TILES;
  bool glu = false;
  int l_block() const { return M * m_tiles; }
  int k_chunks() const { return k / K_CHUNK; }
};

inline Shape shape(int k, int L, bool glu) {
  if (k <= 0 || k % K_PAD || k > X_K)
    throw std::invalid_argument(std::format("dqmm_mxint8: K {}: a multiple of {}, at most X_K {} (config)", k, (int)K_PAD, (int)X_K));
  if (L <= 0) throw std::invalid_argument(std::format("dqmm_mxint8: L {} > 0", L));
  return {k, L > M && M_TILES >= 2 ? 2 : 1, glu};
}

/// Rows of x and y of a call: L rounded up to the L block (64 or 128 rows).
inline int linear_rows(int k, int L, bool glu) {
  const int b = shape(k, L, glu).l_block();
  return (L + b - 1) / b * b;
}

inline void check_n(int N) {
  if (N <= 0 || N % ROUND_COLS || N / ROUND_COLS < X_REPLAYS)
    throw std::invalid_argument(std::format("dqmm_mxint8: N {}: a multiple of {}, at least {}", N, (int)ROUND_COLS,
                                            ROUND_COLS * X_REPLAYS));
}

// ---- the mem tile words of a call (as dqmm's run-time image; register map: AIE4 register database, mem tile) ----
inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
/// Word 1 of a BD: the lock acquire "greater or equal n" (7 bits of -n) and the length in words (23 bits).
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }

/// Column c: reset the x and y channels, write the BD words of K and the M tiles, set the x locks, start at BD 0.
/// x sends: word 1 (length), 3 (D1 step: a row), 4 (D2 step: an M tile), 10 (next BD, D2 wrap = M tiles).
/// y chain: BD j = core j / 2, tile j % 2; 2 M tiles: 0 1 2 .. 7; 1 M tile: 0 2 4 6 1 3 5 7 (next-BD fields).
inline void dyn_writes(npu_utils::npu_sequence &seq, int c, const Shape &s, uint32_t R) {
  const uint32_t x_row = x_row_words(s.k), lb_rows = (uint32_t)s.l_block();
  const uint32_t ctrl[3] = {mt_s2mm_ctrl(MT_S2MM_X), mt_mm2s_ctrl(MT_MM2S_X), mt_mm2s_ctrl(MT_MM2S_Y)};
  std::vector<npu_utils::uc_write32> set, bds, starts;
  auto bw = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, kMemRow, off), v}); };
  for (uint32_t r : ctrl) {
    set.push_back({seq.tile_addr(c, kMemRow, r), 2});
    bw(r, 0);
    starts.push_back({seq.tile_addr(c, kMemRow, r + 4), 0});
  }
  for (int i = 0; i < 2; ++i) bw(mt_s2mm_bd(MT_S2MM_X, i) + 4, bd_w1(R, lb_rows * x_row));
  // the x sends: BD j sends fill j / X_REPLAYS; R 1 uses BDs 0 and X_REPLAYS only
  for (uint32_t j = 0; j < 2 * X_REPLAYS; j += X_REPLAYS / R) {
    const uint32_t at = mt_mm2s_bd(MT_MM2S_X, (int)j);
    bw(at + 4, bd_w1(1, lb_rows * x_row));
    bw(at + 12, x_row);
    bw(at + 16, (uint32_t)M * x_row);
    bw(at + 40, ((j + X_REPLAYS / R) % (2 * X_REPLAYS)) << 27 | 1u << 26 | (uint32_t)s.m_tiles << 14);
  }
  constexpr uint32_t kNext1[8] = {2, 3, 4, 5, 6, 7, 1, 0}; // BD j -> next (1 M tile: 0 2 4 6 1 3 5 7)
  for (uint32_t j = 0; j < 2 * ROWS; ++j)
    bw(mt_mm2s_bd(MT_MM2S_Y, (int)j) + 40, (s.m_tiles == 2 ? (j + 1) % (2 * ROWS) : kNext1[j]) << 27 | 1u << 26);
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  for (int i = 0; i < 2; ++i) // Lock_Rel_Value (word 2, bits 17:11) of the x fill: R
    seq.npu_maskwrite32(c, kMemRow, mt_s2mm_bd(MT_S2MM_X, i) + 8, R << 11, 0x3F800u);
  seq.set_lock_value(std::format("{}_{}", MT_XFREE_NAME, c), 2 * R);
  seq.set_lock_value(std::format("{}_{}", MT_XREADY_NAME, c), 0);
  seq.npu_write32_chain(starts);
}

/// y = x W^T. L: any value > 0; x and y have linear_rows(K, L, glu) rows.
inline void sequence(npu_utils::npu_sequence &seq, int K, int L, int N, bool glu, Bind x, Bind w, Bind y) {
  const Shape s = shape(K, L, glu);
  check_n(N);
  const uint32_t kc = s.k_chunks(), cw = CHUNK_WORDS, x_row = x_row_words(K);
  const uint32_t lb_rows = s.l_block(), x_block = lb_rows * x_row, n_out = glu ? N_TILE / 2 : N_TILE;
  const uint32_t y_row = (uint32_t)(N / N_TILE) * n_out / 2, half_out = n_out / 2, round_w = ROWS * kc * cw;
  const int rounds = N / ROUND_COLS, blocks = linear_rows(K, L, glu) / (int)lb_rows;
  // Rounds of an item: 2 (x read once for 2 rounds) unless 1 gives the busiest column fewer rounds (N 2048: 4 items on 3 columns).
  auto busiest = [&](int r) { return (blocks * ((rounds + r - 1) / r) + COLS - 1) / COLS * r; };
  const uint32_t R = busiest(1) < busiest(X_REPLAYS) ? 1 : X_REPLAYS;
  struct Item {
    int lb, round;
  };
  std::vector<Item> work;
  for (int lb = 0; lb < blocks; ++lb)
    for (int r = 0; r < rounds; r += R) work.push_back({lb, std::min(r, rounds - (int)R)});
  std::vector<uint32_t> panels(COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) panels[i % COLS] += R;
  for (int c = 0; c < COLS; ++c) {
    if (panels[c]) dyn_writes(seq, c, s, R); // a column with no item stays as it is
    std::vector<npu_utils::uc_write32> rtp;
    for (int r = 0; r < ROWS; ++r)
      rtp.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), 0),
                     kc | (uint32_t)s.m_tiles << 5 | (uint32_t)glu << 8 | panels[c] << 9});
    seq.npu_write32_chain(rtp);
    for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  }
  std::vector<int> issued(COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) {
    const int c = (int)(i % COLS);
    const Item &it = work[i];
    const uint32_t bd = (uint32_t)(issued[c] % SLOTS) * 3, row0 = (uint32_t)it.lb * lb_rows;
    if (issued[c]++ >= SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    shim_linear(seq, {c, dma_dir::mm2s, SHIM_X}, bd, x, row0 * x_row, x_block);
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, w, (uint32_t)it.round * round_w, {R, kc, ROWS, cw}, {round_w, cw, kc * cw, 1});
    if (glu) // the core sends the whole 64-wide row (h in the second half): both halves to the same words, h last
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y, row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                {R * ROWS, lb_rows, 2, half_out}, {half_out, y_row, 0, 1}, true);
    else
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y, row0 * y_row + (uint32_t)it.round * ROWS * half_out,
                {1, R * ROWS, lb_rows, half_out}, {0, half_out, y_row, 1}, true);
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
  // An odd panel count (R 1) leaves the 2-slot y S2MM chains at slot 1: restart them at BD 0 with both y slots free.
  for (int c = 0; c < COLS; ++c) {
    if (panels[c] % 2 == 0) continue;
    std::vector<npu_utils::uc_write32> rst, go;
    for (int r = 0; r < ROWS; ++r) {
      rst.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r)), 2});
      rst.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r)), 0});
      go.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r) + 4), 0});
    }
    seq.npu_write32_chain(rst);
    for (int r = 0; r < ROWS; ++r) seq.set_lock_value(std::format("{}_{}_{}", MT_YFREE_NAME, c, r), 2);
    seq.npu_write32_chain(go);
  }
}

/// sequence as an op (program dqmm_mxint8/dqmm_mx).
struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm_mxint8/") + PROGRAM, seq_gen), K(K), L(L), N(N), glu(glu), x(x), w(w), y(y) {
    shape(K, L, glu);
    check_n(N);
  }
  int K, L, N;
  bool glu;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y);
  }
};

} // namespace dqmm_mx
