//===- dqmm_mxint8_seq.hpp - the runtime sequence of dqmm_mxint8 -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = x[L x K] W^T on all 12 cores. Programs:
//   dqmm_mx    (iron/dqmm_mx_design.py): the use-once / replay image (X_REPLAYS = 8); with k_parts > 1, streamed-K.
//   dqmm_mxs   (iron/dqmm_mxs_design.py): the stream image (W converted once per panel and group).
//   dqmm_ab_mx (iron/dqmm_ab_mx_design.py): shared bf16 panel w [AB_K/256][8][64][32] from MX36 x -> bf16 y [L, 64].
//   dqmm_ab_n  (iron/dqmm_ab_n_design.py):  norm-fused bf16 panel rmsnorm(h, norm_w) w^T -> bf16 y [L, 64].
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "seq_common.hpp"
#include "dqmm_mx_params.hpp"
#include "dqmm_mxs_params.hpp"
#include "dqmm_ab_mx_params.hpp"
#include "dqmm_ab_n_params.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace dqmm_mx {

using npu_utils::dma_dir;

/// int32 of a row of x (K / 32 units of 36 B).
constexpr uint32_t x_row_words(int k) { return (uint32_t)k * MX_BLOCK_BYTES / MX_BLOCK / 4; }

/// The shape of a call: K, M tiles (1: L <= 64, else 2 when the image has X_ROWS 128), GLU and the chunks of an x part.
struct Shape {
  int k = X_K;
  int m_tiles = M_TILES;
  bool glu = false;
  int part_chunks = X_K_CHUNKS;
  int job_rows = 0; // jobs: the rows of a job (64 or 32); 0: a linear call
  bool ybf = false; // y as bf16 rows (not MX36)
  int l_block() const { return M * m_tiles; }
  int k_chunks() const { return k / K_CHUNK; }
  int parts() const { return k_chunks() / part_chunks; }
};

/// Chunks of an x part: the largest divisor of the K chunks that the x store holds (all parts the same size: one BD length).
inline int part_chunks(int kc) {
  for (int p = std::min(kc, (int)X_K_CHUNKS); p > 1; --p)
    if (kc % p == 0) return p;
  return 1;
}

/// k_parts: send x in K parts (a K above X_K always does).
inline Shape shape(int k, int L, bool glu, bool k_parts = false) {
  if (k <= 0 || k % K_CHUNK || k / K_CHUNK > K_CHUNKS_MAX)
    throw std::invalid_argument(std::format("dqmm_mxint8: K {}: a multiple of {}, at most {}", k, (int)K_CHUNK, K_CHUNK * K_CHUNKS_MAX));
  if (k > X_K) k_parts = true;
  if (!k_parts && k % K_PAD)
    throw std::invalid_argument(std::format("dqmm_mxint8: K {}: a multiple of {} (or the streamed-K path)", k, (int)K_PAD));
  if (L <= 0) throw std::invalid_argument(std::format("dqmm_mxint8: L {} > 0", L));
  const int kc = k / K_CHUNK;
  return {k, L > M && M_TILES >= 2 ? 2 : 1, glu, k_parts ? part_chunks(kc) : kc};
}

/// Rows of x and y of a call: L rounded up to the L block (64 or 128 rows).
inline int linear_rows(int k, int L, bool glu, bool k_parts = false) {
  const int b = shape(k, L, glu, k_parts).l_block();
  return (L + b - 1) / b * b;
}

inline void check_n(int N) {
  if (N <= 0 || N % ROUND_COLS)
    throw std::invalid_argument(std::format("dqmm_mxint8: N {}: a positive multiple of {}", N, (int)ROUND_COLS));
}

/// Choose replays R in 1 .. min(rounds, X_REPLAYS) to minimize pipeline prologue + max(DDR, compute) + uC dispatch.
inline uint32_t pick_replays(const Shape &s, int blocks, int rounds) {
  if (s.parts() > 1 || rounds <= 1) return 1u;
  const int max_r = std::min(rounds, (int)X_REPLAYS);
  const double lb_rows = s.job_rows == 32 ? 32.0 : (double)s.l_block();
  const double x_bytes = lb_rows * (double)x_row_words(s.k) * 4.0;
  const double w_round_bytes = (double)ROWS * (double)s.k_chunks() * (double)CHUNK_BYTES;
  const double y_panel_bytes = lb_rows * (double)(s.ybf ? N_TILE * 2 : (s.glu ? Y_ROW_WORDS * 2 : Y_ROW_WORDS * 4));
  const double tile_us = s.job_rows == 32 ? 0.36 : 0.65 * s.m_tiles;
  const double panel_us = 1.25 + (double)s.k_chunks() * (1.28 + tile_us + (s.glu ? 0.25 : 0.0));
  const double prologue_us = x_bytes / 28000.0;
  uint32_t best_r = 1u;
  double best_cost = 1e30;
  for (int r = 1; r <= max_r; ++r) {
    if (rounds % r != 0 && !(s.m_tiles >= 2 && rounds >= 32)) continue;
    const int items_per_blk = (rounds + r - 1) / r;
    const int total_items = blocks * items_per_blk;
    const int col_items = (total_items + COLS - 1) / COLS;
    const int col_panels = col_items * r;
    const double ddr_us = (double)total_items * (x_bytes + (double)r * (w_round_bytes + (double)ROWS * y_panel_bytes)) / 75000.0;
    const double comp_us = prologue_us + (double)col_panels * panel_us + (total_items == 1 ? 8.0 : (col_items == 1 && rounds >= 8 && blocks == 1 ? 4.5 : 0.0)) + 0.35 * (double)r;
    const double cost = std::max(ddr_us, comp_us) + 0.22 * (double)total_items;
    if (cost < best_cost - 1e-6) {
      best_cost = cost;
      best_r = (uint32_t)r;
    }
  }
  return best_r;
}

inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }
inline constexpr uint32_t kD1WrapMask = 0xFFFu << 19; // mem tile BD word 9: D1_Wrap

/// Column c: reset the x and y channels, write the BD words of K, M tiles and R (1..X_REPLAYS), set locks, start at BD 0.
inline void dyn_writes(npu_utils::npu_sequence &seq, int c, const Shape &s, uint32_t R) {
  const uint32_t x_row = (uint32_t)s.part_chunks * CHUNK_X_WORDS; // a row of an x part
  const uint32_t lb_rows = s.job_rows == 32 ? 32u : (uint32_t)s.l_block(); // rows of an x fill
  const uint32_t ctrl[3] = {mt_s2mm_ctrl(MT_S2MM_X), mt_mm2s_ctrl(MT_MM2S_X), mt_mm2s_ctrl(MT_MM2S_Y)};
  std::vector<npu_utils::uc_write32> set, bds, starts;
  auto bw = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, kMemRow, off), v}); };
  for (uint32_t r : ctrl) {
    set.push_back({seq.tile_addr(c, kMemRow, r), 2});
    bw(r, 0);
    starts.push_back({seq.tile_addr(c, kMemRow, r + 4), s.ybf && r == ctrl[2] ? (uint32_t)MT_Y_BF16_BD0 : 0u});
  }
  for (int i = 0; i < 2; ++i) bw(mt_s2mm_bd(MT_S2MM_X, i) + 4, bd_w1(R, lb_rows * x_row));
  // Chain BDs 0 .. R-1 (x_l2[0]) -> X_REPLAYS .. X_REPLAYS+R-1 (x_l2[1]) -> 0 for any R in 1..X_REPLAYS.
  for (int half = 0; half < 2; ++half) {
    for (uint32_t i = 0; i < R; ++i) {
      const uint32_t j = (uint32_t)half * X_REPLAYS + i;
      const uint32_t next = i + 1 < R ? j + 1 : (half ? 0u : (uint32_t)X_REPLAYS);
      const uint32_t at = mt_mm2s_bd(MT_MM2S_X, (int)j);
      bw(at + 4, bd_w1(1, lb_rows * x_row));
      bw(at + 12, x_row);
      bw(at + 16, (uint32_t)M * x_row);
      bw(at + 36, ((s.job_rows == 32 ? 32u : (uint32_t)M) << 19) | ((uint32_t)CHUNK_X_WORDS << 5));
      bw(at + 40, next << 27 | 1u << 26 | (uint32_t)s.m_tiles << 14);
    }
  }
  constexpr uint32_t kNext1[8] = {2, 3, 4, 5, 6, 7, 1, 0}; // BD j -> next (1 M tile: 0 2 4 6 1 3 5 7)
  const uint32_t y0 = s.ybf ? (uint32_t)MT_Y_BF16_BD0 : 0u;
  for (uint32_t j = 0; j < 2 * ROWS; ++j)
    bw(mt_mm2s_bd(MT_MM2S_Y, (int)(y0 + j)) + 40, (y0 + (s.m_tiles == 2 ? (j + 1) % (2 * ROWS) : kNext1[j])) << 27 | 1u << 26);
  const uint32_t y_out_row = s.glu ? Y_ROW_WORDS / 2 : Y_ROW_WORDS;
  for (uint32_t j = 0; j < 2 * ROWS; ++j)
    bw(mt_mm2s_bd(MT_MM2S_Y, (int)j) + 4, bd_w1(1, (uint32_t)(s.job_rows == 32 ? 32 : M) * y_out_row));
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  for (int i = 0; i < 2; ++i)
    seq.npu_maskwrite32(c, kMemRow, mt_s2mm_bd(MT_S2MM_X, i) + 8, R << 11, 0x3F800u);
  seq.set_lock_value(std::format("{}_{}", MT_XFREE_NAME, c), 2 * R);
  seq.set_lock_value(std::format("{}_{}", MT_XREADY_NAME, c), 0);
  seq.npu_write32_chain(starts);
}

/// y = x W^T. L: any value > 0; x and y have linear_rows(K, L, glu, k_parts) rows.
inline void sequence(npu_utils::npu_sequence &seq, int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool k_parts = false,
                     int job_rows = 0, bool y_bf16 = false) {
  if (y_bf16 && (glu || job_rows))
    throw std::invalid_argument("dqmm_mxint8: a bf16 y has no GLU and no jobs (32-row jobs: the bf16 y BD would hang)");
  Shape s = shape(K, job_rows ? M : L, glu, k_parts);
  s.job_rows = job_rows;
  s.ybf = y_bf16;
  check_n(N);
  const uint32_t kc = s.k_chunks(), cw = CHUNK_WORDS, x_row = x_row_words(K), parts = s.parts();
  const uint32_t xp_row = (uint32_t)s.part_chunks * CHUNK_X_WORDS, lb_rows = s.l_block(), x_block = lb_rows * x_row;
  const uint32_t half_out = y_bf16 ? N_TILE / 2 : glu ? Y_ROW_WORDS / 2 : Y_ROW_WORDS;
  const uint32_t y_row = (uint32_t)(N / N_TILE) * half_out, round_w = ROWS * kc * cw;
  const int rounds = N / ROUND_COLS, blocks = job_rows ? L / job_rows : linear_rows(K, L, glu, k_parts) / (int)lb_rows;
  const uint32_t y_rows = job_rows ? (uint32_t)job_rows : lb_rows;
  const int pass_blocks = std::max(1, (int)((0xFFFFu - 8) * COLS / (uint32_t)(rounds + 8)));
  if (blocks > pass_blocks) {
    for (int b0 = 0; b0 < blocks; b0 += pass_blocks) {
      const int nb = std::min(pass_blocks, blocks - b0), row0 = b0 * (int)y_rows;
      const int lp = job_rows ? nb * job_rows : std::min(L - row0, nb * (int)lb_rows);
      const Bind wp = job_rows ? Bind{w.arg + (unsigned)b0, w.byte_offset} : w;
      sequence(seq, K, lp, N, glu, x.at((size_t)row0 * x_row * 4), wp, y.at((size_t)row0 * y_row * 4), k_parts, job_rows,
               y_bf16);
    }
    return;
  }
  const uint32_t R = pick_replays(s, blocks, rounds);
  struct Item {
    int lb, round;
  };
  std::vector<Item> work;
  for (int lb = 0; lb < blocks; ++lb)
    for (int r = 0; r < rounds; r += (int)R) work.push_back({lb, std::min(r, rounds - (int)R)});
  std::vector<uint32_t> panels(COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) panels[i % COLS] += R;
  for (int c = 0; c < COLS; ++c) {
    if (panels[c]) dyn_writes(seq, c, s, R);
    std::vector<npu_utils::uc_write32> rtp;
    for (int r = 0; r < ROWS; ++r)
      rtp.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), 0),
                     kc | (job_rows == 32 ? 0u : (uint32_t)s.m_tiles) << RTP_MT_SHIFT | (uint32_t)glu << RTP_GLU_SHIFT |
                         (uint32_t)y_bf16 << RTP_YBF_SHIFT | panels[c] << RTP_PANELS_SHIFT});
    seq.npu_write32_chain(rtp);
    for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  }
  std::vector<int> issued(COLS, 0);
  for (size_t i0 = 0; i0 < work.size(); i0 += COLS) {
    const size_t i1 = std::min(work.size(), i0 + (size_t)COLS);
    for (size_t i = i0; i < i1; ++i) {
      const int c = (int)(i % COLS);
      if (issued[c] >= SLOTS) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    }
    std_ops::BdBatch batch(seq);
    for (size_t i = i0; i < i1; ++i) {
      const int c = (int)(i % COLS);
      const Item &it = work[i];
      const uint32_t bd = (uint32_t)(issued[c]++ % SLOTS) * 3, row0 = (uint32_t)it.lb * y_rows;
      const Bind wi = job_rows ? Bind{w.arg + (unsigned)it.lb, w.byte_offset} : w;
      if (parts == 1)
        batch.linear({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::word, x, row0 * x_row, job_rows == 32 ? 32 * x_row : x_block);
      else
        batch.copy({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::word, x, row0 * x_row, {1, parts, lb_rows, xp_row}, {0, xp_row, x_row, 1});
      batch.copy({c, dma_dir::mm2s, SHIM_W}, bd + 1, Dtype::word, wi, (uint32_t)it.round * round_w, {R, kc, ROWS, cw},
                 {round_w, cw, kc * cw, 1});
      batch.copy({c, dma_dir::s2mm, SHIM_Y}, (SHIM_Y ? 16u : 0u) + bd + 2, Dtype::word, y,
                 row0 * y_row + (uint32_t)it.round * ROWS * half_out, {1, R * ROWS, y_rows, half_out}, {0, half_out, y_row, 1}, true);
    }
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
  // An odd panel count leaves the 2-slot y S2MM chains at slot 1: restart them at BD 0 with both y slots free.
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

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool k_parts = false, bool y_bf16 = false)
      : npu_metadata(std::string("dqmm_mxint8/") + PROGRAM, seq_gen), K(K), L(L), N(N), glu(glu), k_parts(k_parts || K > X_K),
        y_bf16(y_bf16), x(x), w(w), y(y) {
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_mxint8: a bf16 y has no GLU");
    shape(K, L, glu, k_parts);
    check_n(N);
    rerun = true;
  }
  int K, L, N;
  bool glu, k_parts, y_bf16;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.k_parts, 0, op.y_bf16);
  }
};

} // namespace dqmm_mx

// ---- program dqmm_mxs (iron/dqmm_mxs_design.py) ----
namespace dqmm_mxs {

using npu_utils::dma_dir;

constexpr uint32_t x_row_words(int k) { return (uint32_t)k * MX_BLOCK_BYTES / MX_BLOCK / 4; }

inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }
inline constexpr uint32_t kLocalBase = 0x800000;
inline constexpr uint32_t kNextMask = 0x7C000000u; // Next_BD [30:27], Use_Next_BD [26]
constexpr uint32_t next_bits(uint32_t next) { return next << 27 | 1u << 26; }
inline constexpr uint32_t kRelMask = 0x3F800u;
constexpr uint32_t ct_bd(int i) { return 0xAC000u + 0x20u * (uint32_t)i; }
inline constexpr uint32_t kCtMm2sCtrl = 0xACE10u;

inline constexpr uint32_t kLockQFree = 0xF0000011u, kLockWFree = 0xF0000012u, kLockYFree = 0xF0000013u;
struct Wr {
  uint32_t offset, value, mask;
};

struct Fill {
  int first, count;
};
inline std::array<Fill, ROWS> fills(int kc) {
  std::array<Fill, ROWS> f;
  for (int r = 0; r < ROWS; ++r)
    f[r] = kc >= ROWS ? Fill{kc * r / ROWS, kc * (r + 1) / ROWS - kc * r / ROWS} : Fill{r / (ROWS / kc), 1};
  return f;
}
inline std::array<std::pair<uint32_t, uint32_t>, ROWS> sends(int kc) {
  std::array<std::pair<uint32_t, uint32_t>, ROWS> s;
  const std::array<Fill, ROWS> f = fills(kc);
  const uint32_t wb = W36_WORDS;
  for (int r = 0; r < ROWS; ++r) {
    if (kc >= ROWS) {
      s[r] = {(uint32_t)f[r].first * wb, (uint32_t)f[r].count * wb};
    } else {
      const int owners = ROWS / kc;
      const uint32_t piece = wb / (uint32_t)owners;
      s[r] = {(uint32_t)(r / owners) * wb + (uint32_t)(r % owners) * piece, piece};
    }
  }
  return s;
}

inline int group_lb(int k, int L) {
  const int64_t fit = std::min<int64_t>(LB_MAX, (int64_t)X_STORE_WORDS / ((int64_t)GROUP_ROWS_MIN * x_row_words(k)));
  if (fit < 1) throw std::invalid_argument(std::format("dqmm_mxs: the x store holds no group at K {}", k));
  const int need = (L + GROUP_ROWS_MIN - 1) / GROUP_ROWS_MIN;
  const int groups = (need + (int)fit - 1) / (int)fit;
  return (need + groups - 1) / groups;
}

inline void check(int k, int L, int N) {
  if (k <= 0 || k % K_PAD || k > X_K)
    throw std::invalid_argument(std::format("dqmm_mxs: K {}: a multiple of {}, at most X_K {} (config)", k, (int)K_PAD, (int)X_K));
  if (L <= 0 || N <= 0 || N % N_TILE) throw std::invalid_argument(std::format("dqmm_mxs: L {} > 0, N {} a multiple of {}", L, N, (int)N_TILE));
  group_lb(k, L);
}

inline int linear_rows(int k, int L, bool) {
  const int g = group_lb(k, L) * GROUP_ROWS_MIN;
  return (L + g - 1) / g * g;
}

inline std::vector<Wr> mem_writes(int k, int lb, bool glu, bool ybf = false) {
  const uint32_t kc = (uint32_t)k / K_CHUNK, x_row = x_row_words(k), blk = L_BLOCK * x_row;
  const uint32_t src_words = (uint32_t)lb * GROUP_ROWS_MIN / X_SRC * x_row, ulb = (uint32_t)lb;
  const std::array<Fill, ROWS> f = fills((int)kc);
  const std::array<std::pair<uint32_t, uint32_t>, ROWS> sd = sends((int)kc);
  const uint32_t y_words = ybf ? Y_BF16_WORDS : glu ? Y_WORDS / 2 : Y_WORDS;
  const int qx[ROWS] = {MT_MM2S_QX0, MT_MM2S_QX1, MT_MM2S_QX2, MT_MM2S_QX3};
  std::vector<Wr> out;
  auto group = [&](uint32_t ctrl, auto fill) {
    out.push_back({ctrl, 2, 2});
    out.push_back({ctrl, 0, 2});
    fill();
    out.push_back({ctrl + 4, 0, 0});
  };
  for (int s = 0; s < X_SRC; ++s) {
    const int ch = s ? MT_S2MM_X1 : MT_S2MM_X0;
    group(mt_s2mm_ctrl(ch), [&] {
      const uint32_t bd = mt_s2mm_bd(ch, 0);
      out.push_back({bd, kLocalBase + X_AT + (uint32_t)s * src_words, 0});
      out.push_back({bd + 4, bd_w1(0, blk), 0});
      out.push_back({bd + 24, blk, 0});
      out.push_back({bd + 28, 0, 0});
      out.push_back({bd + 40, kc << 14 | (src_words / blk - 1), 0xFFFu << 14 | 0xFFu});
    });
  }
  group(mt_s2mm_ctrl(MT_S2MM_Q), [&] {
    for (int r = 0; r < ROWS; ++r) out.push_back({(uint32_t)r, 1, kLockQFree});
    for (int r = 0; r < ROWS; ++r) out.push_back({mt_s2mm_bd(MT_S2MM_Q, r) + 4, bd_w1(1, (uint32_t)f[r].count * CHUNK_WORDS), 0});
  });
  for (int r = 0; r < ROWS; ++r)
    group(mt_s2mm_ctrl(MT_S2MM_WY0 + r), [&] {
      const uint32_t bd = mt_s2mm_bd(MT_S2MM_WY0 + r, 0);
      out.push_back({(uint32_t)r, ulb, kLockWFree});
      out.push_back({(uint32_t)r, ulb, kLockYFree});
      out.push_back({bd, kLocalBase + W_AT + (uint32_t)f[r].first * W36_WORDS, 0});
      out.push_back({bd + 4, bd_w1(ulb, (uint32_t)f[r].count * W36_WORDS), 0});
      out.push_back({bd + 8, ulb << 11, kRelMask});
      for (int s = 0; s < lb; ++s) {
        out.push_back({mt_s2mm_bd(MT_S2MM_WY0 + r, 1 + s) + 4, bd_w1(1, y_words), 0});
        out.push_back({mt_s2mm_bd(MT_S2MM_WY0 + r, 1 + s) + 40, next_bits(s + 1 < lb ? 2 + s : 0), kNextMask});
      }
    });
  group(mt_mm2s_ctrl(MT_MM2S_W), [&] {
    for (int r = 0; r < ROWS; ++r) {
      out.push_back({mt_mm2s_bd(MT_MM2S_W, r), kLocalBase + W_AT + sd[r].first, 0});
      out.push_back({mt_mm2s_bd(MT_MM2S_W, r) + 4, bd_w1(1, sd[r].second), 0});
    }
  });
  for (int r = 0; r < ROWS; ++r)
    group(mt_mm2s_ctrl(qx[r]), [&] {
      out.push_back({mt_mm2s_bd(qx[r], 0) + 4, bd_w1(1, (uint32_t)f[r].count * QX_WORDS), 0});
      for (int s = 0; s < lb; ++s) {
        const uint32_t bd = mt_mm2s_bd(qx[r], 1 + s);
        out.push_back({bd, kLocalBase + X_AT + ((uint32_t)s * ROWS + (uint32_t)r) * blk, 0});
        out.push_back({bd + 4, bd_w1(0, kc * QX_WORDS), 0});
        out.push_back({bd + 40, next_bits(s + 1 < lb ? 2 + s : 0), kNextMask});
      }
    });
  group(mt_mm2s_ctrl(MT_MM2S_Y), [&] {
    const int n = lb * ROWS;
    for (int j = 0; j < n; ++j) {
      out.push_back({mt_mm2s_bd(MT_MM2S_Y, j) + 4, bd_w1(1, y_words), 0});
      out.push_back({mt_mm2s_bd(MT_MM2S_Y, j) + 40, next_bits((uint32_t)((j + 1) % n)), kNextMask});
    }
  });
  return out;
}

inline std::vector<Wr> core_writes(int k, int lb, int r, bool glu = false, bool ybf = false) {
  const int kc = k / K_CHUNK;
  const uint32_t head = (uint32_t)(F_MAX - fills(kc)[r].count), y0 = CT_BD_Y0;
  const uint32_t y_words = ybf ? (uint32_t)Y_BF16_WORDS : glu ? (uint32_t)(Y_WORDS / 2) : (uint32_t)Y_WORDS;
  std::vector<Wr> w = {{kCtMm2sCtrl, 2, 2}, {kCtMm2sCtrl, 0, 2}};
  for (int s = 0; s < lb; ++s) {
    w.push_back({ct_bd((int)y0 + s), y_words, 0x7FFFu});
    w.push_back({ct_bd((int)y0 + s) + 20, next_bits(s + 1 < lb ? y0 + (uint32_t)s + 1 : head), kNextMask});
  }
  w.push_back({kCtMm2sCtrl + 4, head, 0});
  return w;
}

inline uint32_t rtp_word(int k, int lb, bool glu, int r, bool ybf = false) {
  const int kc = k / K_CHUNK;
  return (uint32_t)fills(kc)[r].count | (uint32_t)lb << RTP_LB_SHIFT | (uint32_t)glu << RTP_GLU_SHIFT | (uint32_t)kc << RTP_KC_SHIFT |
         (uint32_t)ybf << RTP_YBF_SHIFT;
}

inline void sequence(npu_utils::npu_sequence &seq, int k, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16 = false) {
  check(k, L, N);
  if (y_bf16 && glu) throw std::invalid_argument("dqmm_mxs: a bf16 y has no GLU");
  const int lb = group_lb(k, L), g_rows = lb * GROUP_ROWS_MIN, panels = N / N_TILE, kc = k / K_CHUNK;
  const int groups = linear_rows(k, L, glu) / g_rows;
  const uint32_t x_row = x_row_words(k), half_out = y_bf16 ? N_TILE / 2 : glu ? Y_ROW_WORDS / 2 : Y_ROW_WORDS;
  const uint32_t y_row = (uint32_t)panels * half_out;
  const uint32_t cw = CHUNK_WORDS, dup = kc < ROWS ? (uint32_t)(ROWS / kc) : 1u;
  const bool alias = y_row * 4 % 1024 == 0;
  if (y_row >= (1u << 22)) throw std::invalid_argument(std::format("dqmm_mxs: N {}: the y row stride does not fit 22 bits", N));
  auto cnt = [&](int c) { return c < panels ? (panels - 1 - c) / COLS + 1 : 0; };
  const std::vector<Wr> all = mem_writes(k, lb, glu, y_bf16);
  const size_t x_ops = 8 * X_SRC;
  const std::vector<Wr> mx(all.begin(), all.begin() + x_ops), rest(all.begin() + x_ops, all.end());
  const char *lock_names[3] = {MT_QFREE_NAME, MT_WFREE_NAME, MT_YFREE_NAME};
  auto mem_ops = [&](int c, const std::vector<Wr> &ops) {
    std::set<uint32_t> ctrls;
    for (const Wr &op : ops)
      if (op.mask == 2) ctrls.insert(op.offset);
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (const Wr &op : ops) {
      const npu_utils::uc_write32 wr = {seq.tile_addr(c, kMemRow, op.offset), op.value};
      if (op.mask == 2) (op.value ? set : bds).push_back(wr);
      else if (!op.mask) (ctrls.count(op.offset - 4) ? starts : bds).push_back(wr);
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (const Wr &op : ops)
      if (op.mask >= kLockQFree && op.mask <= kLockYFree)
        seq.set_lock_value(std::format("{}_{}_{}", lock_names[op.mask - kLockQFree], c, op.offset), op.value);
      else if (op.mask && op.mask != 2)
        seq.npu_maskwrite32(c, kMemRow, op.offset, op.value, op.mask);
    seq.npu_write32_chain(starts);
  };
  auto core_ops = [&](int c, uint32_t n_panels) {
    std::array<std::vector<Wr>, ROWS> ops;
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (int r = 0; r < ROWS; ++r) {
      ops[r] = core_writes(k, lb, r, glu, y_bf16);
      for (const Wr &op : ops[r]) {
        const npu_utils::uc_write32 wr = {seq.tile_addr(c, 2 + r, op.offset), op.value};
        if (op.mask == 2) (op.value ? set : bds).push_back(wr);
        else if (!op.mask) starts.push_back(wr);
      }
      const std::string rtp = std::format("{}_{}_{}", RTP_BUF_NAME, c, r);
      bds.push_back({seq.buffer_addr(rtp, RTP_IDX_PARAMS), rtp_word(k, lb, glu, r, y_bf16)});
      bds.push_back({seq.buffer_addr(rtp, RTP_IDX_PANELS), n_panels * (uint32_t)groups});
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    for (int r = 0; r < ROWS; ++r)
      for (const Wr &op : ops[r])
        if (op.mask && op.mask != 2) seq.npu_maskwrite32(c, 2 + r, op.offset, op.value, op.mask);
    seq.npu_write32_chain(starts);
    for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  };
  for (int c = 0; c < COLS; ++c)
    if (cnt(c) > 0) mem_ops(c, mx);
  for (int c = 0; c < COLS; ++c) {
    if (!cnt(c)) continue;
    mem_ops(c, rest);
    core_ops(c, (uint32_t)cnt(c));
  }
  for (int g = 0; g < groups; ++g) {
    const uint32_t bd = (uint32_t)(g % BD_GROUPS) * 5;
    for (int c = 0; c < COLS; ++c)
      if (g > 0 && cnt(c) > 0) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    const uint32_t src_rows = (uint32_t)g_rows / X_SRC;
    for (int s = 0; s < X_SRC; ++s)
      shim_linear(seq, {s, dma_dir::mm2s, SHIM_X}, bd, x, ((uint32_t)g * (uint32_t)g_rows + (uint32_t)s * src_rows) * x_row, src_rows * x_row, true);
    for (int s = 0; s < X_SRC; ++s) seq.npu_dma_wait({s, dma_dir::mm2s, SHIM_X});
    for (int c = 0; c < COLS; ++c) {
      const uint32_t p0 = (uint32_t)c, n = (uint32_t)cnt(c), pw = COLS * (uint32_t)kc * cw;
      if (!n) continue;
      uint32_t rot = 0, best = 4096;
      for (uint32_t i = 0; alias && i < n; ++i) {
        const uint32_t off = ((i * COLS + p0) * half_out * 4) % 1024, want = p0 * 1024 / COLS;
        const uint32_t d = std::min((off - want) & 1023, (want - off) & 1023);
        if (d < best) best = d, rot = i;
      }
      for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t m = part ? rot : n - rot, q0 = p0 + (part ? 0 : rot) * COLS;
        if (!m) continue;
        shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1 + 2 * part, w, q0 * (uint32_t)kc * cw, {m, (uint32_t)kc, dup, cw}, {pw, cw, 0, 1});
        shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, (SHIM_Y ? 16u : 0u) + bd + 2 + 2 * part, y, (uint32_t)g * (uint32_t)g_rows * y_row + q0 * half_out,
                  {1, m, (uint32_t)g_rows, half_out}, {0, COLS * half_out, y_row, 1}, part == 1 || !rot);
      }
    }
  }
  for (int c = 0; c < COLS; ++c)
    if (cnt(c) > 0) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16 = false)
      : npu_metadata(std::string("dqmm_mxint8/") + PROGRAM, seq_gen), K(K), L(L), N(N), glu(glu), y_bf16(y_bf16), x(x), w(w), y(y) {
    check(K, L, N);
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_mxs: a bf16 y has no GLU");
    rerun = true;
  }
  int K, L, N;
  bool glu, y_bf16;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.y_bf16);
  }
};

} // namespace dqmm_mxs

// ---- program dqmm_ab_mx (iron/dqmm_ab_mx_design.py): shared bf16 panel [AB_K/256][8][64][32] from MX36 x ----
namespace dqmm_ab_mx {

using npu_utils::dma_dir;

inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }

inline int padded_rows(int L) { return (L + L_BLOCK - 1) / L_BLOCK * L_BLOCK; }

inline void pass(npu_utils::npu_sequence &seq, int blocks, Bind x, Bind w, Bind y) {
  const int mm2s_x[ROWS] = {MT_MM2S_X0, MT_MM2S_X1, MT_MM2S_X2, MT_MM2S_X3};
  for (int c = 0; c < COLS; ++c) {
    const uint32_t bc = c < blocks ? (uint32_t)((blocks - 1 - c) / COLS + 1) : 0u;
    if (!bc) continue;
    std::vector<uint32_t> ctrls = {mt_s2mm_ctrl(MT_S2MM_X), mt_s2mm_ctrl(MT_S2MM_W), mt_mm2s_ctrl(MT_MM2S_W), mt_mm2s_ctrl(MT_MM2S_Y)};
    for (int r = 0; r < ROWS; ++r) {
      ctrls.push_back(mt_s2mm_ctrl(MT_S2MM_Y0 + r));
      ctrls.push_back(mt_mm2s_ctrl(mm2s_x[r]));
    }
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (uint32_t reg : ctrls) {
      set.push_back({seq.tile_addr(c, kMemRow, reg), 2});
      bds.push_back({seq.tile_addr(c, kMemRow, reg), 0});
    }
    // Single-shot W load + broadcast (Use_Next_BD = 0 on MT_S2MM_W BD 0 and MT_MM2S_W BDs 0, 1)
    bds.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_bd(MT_S2MM_W, 0) + 40), 0});
    bds.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_bd(MT_MM2S_W, 0) + 40), 0});
    bds.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_bd(MT_MM2S_W, 1) + 40), 0});
    for (int r = 0; r < ROWS; ++r)
      bds.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), 0), bc});
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    seq.set_lock_value(std::format("{}_{}", MT_WFREE_NAME, c), 1);
    seq.set_lock_value(std::format("{}_{}", MT_WREADY_NAME, c), 0);
    for (int r = 0; r < ROWS; ++r) {
      seq.set_lock_value(std::format("{}_{}_{}", MT_XFREE_NAME, c, r), 2);
      seq.set_lock_value(std::format("{}_{}_{}", MT_XREADY_NAME, c, r), 0);
      seq.set_lock_value(std::format("{}_{}_{}", MT_YFREE_NAME, c, r), 2);
      seq.set_lock_value(std::format("{}_{}_{}", MT_YREADY_NAME, c, r), 0);
    }
    starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_X) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_W) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_W) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_Y) + 4), 0});
    for (int r = 0; r < ROWS; ++r) {
      starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r) + 4), 0});
      starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(mm2s_x[r]) + 4), 0});
    }
    seq.npu_write32_chain(starts);
    if (bc > 1)
      seq.npu_write32(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_W) + 4, ((bc - 2u) << 16) | 1u);
    for (int r = 0; r < ROWS; ++r)
      seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  }
  std_ops::BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t bc = c < blocks ? (uint32_t)((blocks - 1 - c) / COLS + 1) : 0u;
    if (!bc) continue;
    batch.linear({c, dma_dir::mm2s, SHIM_W}, 1, Dtype::word, w, 0, W_WORDS);
    batch.copy({c, dma_dir::mm2s, SHIM_X}, 0, Dtype::word, x, (uint32_t)c * L_BLOCK * X_ROW_WORDS,
               {1, bc, L_BLOCK, X_ROW_WORDS}, {0, COLS * L_BLOCK * X_ROW_WORDS, X_ROW_WORDS, 1});
    batch.copy({c, dma_dir::s2mm, SHIM_Y}, (SHIM_Y ? 16u : 0u) + 2, Dtype::word, y, (uint32_t)c * L_BLOCK * Y_ROW_WORDS,
               {1, bc, L_BLOCK * 1u, Y_ROW_WORDS}, {0, COLS * L_BLOCK * Y_ROW_WORDS, Y_ROW_WORDS, 1}, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (c < blocks) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind y) {
  if (L <= 0) throw std::invalid_argument(std::format("dqmm_ab_mx: L {} > 0", L));
  const int blocks = padded_rows(L) / L_BLOCK;
  const int max_blocks = COLS * PASS_BLOCKS_COL;
  for (int b0 = 0; b0 < blocks; b0 += max_blocks) {
    const int nb = std::min(max_blocks, blocks - b0);
    const size_t r0 = (size_t)b0 * L_BLOCK;
    pass(seq, nb, x.at(r0 * X_ROW_WORDS * 4), w, y.at(r0 * Y_ROW_WORDS * 4));
  }
}

} // namespace dqmm_ab_mx

// ---- program dqmm_ab_n (iron/dqmm_ab_n_design.py): norm-fused bf16 panel rmsnorm(h, norm_w) W^T ----
namespace dqmm_ab_n {

using npu_utils::dma_dir;

inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
constexpr uint32_t next_bits(uint32_t next) { return next << 27 | 1u << 26; }

inline int padded_rows(int L) { return (L + PAD_BLOCK - 1) / PAD_BLOCK * PAD_BLOCK; }

inline void pass(npu_utils::npu_sequence &seq, int blocks, Bind h, Bind norm_w, Bind w, Bind y) {
  const int mm2s_x[ROWS] = {MT_MM2S_X0, MT_MM2S_X1, MT_MM2S_X2, MT_MM2S_X3};
  for (int c = 0; c < COLS; ++c) {
    const uint32_t bc = c < blocks ? (uint32_t)((blocks - 1 - c) / COLS + 1) : 0u;
    if (!bc) continue;
    std::vector<uint32_t> ctrls = {mt_s2mm_ctrl(MT_S2MM_X), mt_s2mm_ctrl(MT_S2MM_W), mt_mm2s_ctrl(MT_MM2S_W), mt_mm2s_ctrl(MT_MM2S_Y)};
    for (int r = 0; r < ROWS; ++r) {
      ctrls.push_back(mt_s2mm_ctrl(MT_S2MM_Y0 + r));
      ctrls.push_back(mt_mm2s_ctrl(mm2s_x[r]));
    }
    std::vector<npu_utils::uc_write32> set, bds, starts;
    for (uint32_t reg : ctrls) {
      set.push_back({seq.tile_addr(c, kMemRow, reg), 2});
      bds.push_back({seq.tile_addr(c, kMemRow, reg), 0});
    }
    // Single-shot W load + broadcast, and norm_w prefix BD -> looping h ring on MT_S2MM_X and MT_MM2S_X[r]
    bds.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_bd(MT_S2MM_W, 0) + 40), 0});
    bds.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_bd(MT_MM2S_W, 0) + 40), 0});
    bds.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_bd(MT_MM2S_W, 1) + 40), 0});
    bds.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_bd(MT_S2MM_X, MT_X_RING_LAST) + 40), next_bits(MT_X_RING_BD0)});
    for (int r = 0; r < ROWS; ++r) {
      bds.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_bd(mm2s_x[r], 2) + 40), next_bits(1)});
      bds.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), 0), bc});
    }
    seq.npu_write32_chain(set);
    seq.npu_write32_chain(bds);
    seq.set_lock_value(std::format("{}_{}", MT_WFREE_NAME, c), 1);
    seq.set_lock_value(std::format("{}_{}", MT_WREADY_NAME, c), 0);
    for (int r = 0; r < ROWS; ++r) {
      seq.set_lock_value(std::format("{}_{}_{}", MT_NWFREE_NAME, c, r), 1);
      seq.set_lock_value(std::format("{}_{}_{}", MT_NWREADY_NAME, c, r), 0);
      seq.set_lock_value(std::format("{}_{}_{}", MT_XFREE_NAME, c, r), 2);
      seq.set_lock_value(std::format("{}_{}_{}", MT_XREADY_NAME, c, r), 0);
      seq.set_lock_value(std::format("{}_{}_{}", MT_YFREE_NAME, c, r), 2);
      seq.set_lock_value(std::format("{}_{}_{}", MT_YREADY_NAME, c, r), 0);
    }
    starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_X) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_W) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_W) + 4), 0});
    starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_Y) + 4), 0});
    for (int r = 0; r < ROWS; ++r) {
      starts.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r) + 4), 0});
      starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(mm2s_x[r]) + 4), 0});
    }
    seq.npu_write32_chain(starts);
    if (bc > 1)
      seq.npu_write32(c, kMemRow, mt_mm2s_ctrl(MT_MM2S_W) + 4, ((bc - 2u) << 16) | 1u);
    for (int r = 0; r < ROWS; ++r)
      seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  }
  std_ops::BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t bc = c < blocks ? (uint32_t)((blocks - 1 - c) / COLS + 1) : 0u;
    if (!bc) continue;
    batch.linear({c, dma_dir::mm2s, SHIM_W}, 2, Dtype::word, w, 0, W_WORDS);
    batch.copy({c, dma_dir::mm2s, SHIM_X}, 0, Dtype::word, norm_w, 0, {1, 1, ROWS, X_ROW_WORDS}, {0, 0, 0, 1});
    batch.copy({c, dma_dir::mm2s, SHIM_X}, 1, Dtype::word, h, (uint32_t)c * L_BLOCK * X_ROW_WORDS,
               {1, bc, L_BLOCK, X_ROW_WORDS}, {0, COLS * L_BLOCK * X_ROW_WORDS, X_ROW_WORDS, 1});
    batch.copy({c, dma_dir::s2mm, SHIM_Y}, (SHIM_Y ? 16u : 0u) + 3, Dtype::word, y, (uint32_t)c * L_BLOCK * Y_ROW_WORDS,
               {1, bc, L_BLOCK, Y_ROW_WORDS}, {0, COLS * L_BLOCK * Y_ROW_WORDS, Y_ROW_WORDS, 1}, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (c < blocks) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind h, Bind norm_w, Bind w, Bind y) {
  if (L <= 0) throw std::invalid_argument(std::format("dqmm_ab_n: L {} > 0", L));
  const int blocks = padded_rows(L) / L_BLOCK;
  const int max_blocks = COLS * PASS_BLOCKS_COL;
  for (int b0 = 0; b0 < blocks; b0 += max_blocks) {
    const int nb = std::min(max_blocks, blocks - b0);
    const size_t r0 = (size_t)b0 * L_BLOCK;
    pass(seq, nb, h.at(r0 * X_ROW_WORDS * 4), norm_w, w, y.at(r0 * Y_ROW_WORDS * 4));
  }
}

} // namespace dqmm_ab_n

namespace dqmm_mxint8 {

namespace X = dqmm_mx;
namespace S = dqmm_mxs;

inline constexpr int AB_K = dqmm_ab_mx::AB_K;
inline constexpr int kRoundCols = dqmm_ab_mx::N_TILE;

inline int padded_rows(int L) { return dqmm_ab_mx::padded_rows(L); }

inline void shared_panel(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind y) {
  dqmm_ab_mx::sequence(seq, L, x, w, y);
}

struct panel_metadata : npu_utils::npu_metadata {
  panel_metadata(int L, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm_mxint8/") + dqmm_ab_mx::PROGRAM, seq_gen), L(L), x(x), w(w), y(y) {
    if (L <= 0) throw std::invalid_argument(std::format("dqmm_mxint8::panel_metadata: L {} > 0", L));
    rerun = true;
  }
  int L;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const panel_metadata &op = npu_utils::metadata_cast<panel_metadata>(meta);
    shared_panel(seq, op.L, op.x, op.w, op.y);
  }
};

inline void shared_panel_norm(npu_utils::npu_sequence &seq, int L, Bind h, Bind norm_w, Bind w, Bind y) {
  dqmm_ab_n::sequence(seq, L, h, norm_w, w, y);
}

struct panel_norm_metadata : npu_utils::npu_metadata {
  panel_norm_metadata(int L, Bind h_bf16, Bind norm_w_bf16, Bind ab_mm_bf16, Bind y_bf16)
      : npu_metadata(std::string("dqmm_mxint8/") + dqmm_ab_n::PROGRAM, seq_gen), L(L), h(h_bf16), norm_w(norm_w_bf16),
        w(ab_mm_bf16), y(y_bf16) {
    if (L <= 0) throw std::invalid_argument(std::format("dqmm_mxint8::panel_norm_metadata: L {} > 0", L));
    rerun = true;
  }
  int L;
  Bind h, norm_w, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const panel_norm_metadata &op = npu_utils::metadata_cast<panel_norm_metadata>(meta);
    shared_panel_norm(seq, op.L, op.h, op.norm_w, op.w, op.y);
  }
};

inline constexpr double kMxFixed = 24.0, kMxPanel = 1.10, kMxChunk = 1.25, kMxTile = 0.62, kMxGlu = 0.28;
inline constexpr double kSFixed = 15.98, kSGroup = 15.98, kSFill = 1.759, kSBlock = 2.239, kSStep = 0.365, kSGlu = 1.05;
inline constexpr double kSYAlias = 1.18;

inline double cost_mx_us(int k, int L, int N, bool glu, bool k_parts = false) {
  const X::Shape s = X::shape(k, L, glu, k_parts);
  const int kc = s.k_chunks(), blocks = X::linear_rows(k, L, glu, k_parts) / s.l_block(), rounds = N / X::ROUND_COLS;
  const int r = (int)X::pick_replays(s, blocks, rounds);
  const int total_items = blocks * ((rounds + r - 1) / r);
  const int col_items = (total_items + X::COLS - 1) / X::COLS;
  const int P = col_items * r;
  const double x_bytes = (double)s.l_block() * (double)X::x_row_words(k) * 4.0;
  const double w_bytes = (double)X::ROWS * (double)kc * (double)X::CHUNK_BYTES;
  const double y_bytes = (double)s.l_block() * (double)(glu ? X::Y_ROW_WORDS * 2 : X::Y_ROW_WORDS * 4);
  const double ddr_us = (double)total_items * (x_bytes + (double)r * (w_bytes + (double)X::ROWS * y_bytes)) / 85000.0;
  const double comp_us = P * (kMxPanel + kc * (kMxChunk + s.m_tiles * kMxTile + (glu ? kMxGlu : 0.0)));
  return kMxFixed + std::max(ddr_us, comp_us) + 0.35 * total_items;
}

inline double cost_mxs_us(int k, int L, int N, bool glu) {
  const int lb = S::group_lb(k, L), need = (L + S::GROUP_ROWS_MIN - 1) / S::GROUP_ROWS_MIN, groups = (need + lb - 1) / lb;
  const int kc = k / S::K_CHUNK, fill = (kc + S::ROWS - 1) / S::ROWS, busiest = (N / S::N_TILE + S::COLS - 1) / S::COLS;
  const double us = kSFixed + groups * (kSGroup + busiest * (fill * kSFill + lb * (kSBlock + kc * kSStep + (glu ? kSGlu : 0.0))));
  return glu || N % 8192 ? us : us * kSYAlias;
}

struct Plan {
  bool stream;         // dqmm_mxs
  bool k_parts;        // dqmm_mx with x in K parts (K above X_K)
  const char *app;
  double cost_us = 0;
};

inline Plan plan(int k, int L, int N, bool glu, bool resident = false) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("dqmm_mxint8: L {} and N {} > 0", L, N));
  const bool kp = k > X::X_K;
  if (kp && resident) throw std::invalid_argument(std::format("dqmm_mxint8: K {} above X_K {}: no resident image", k, (int)X::X_K));
  bool mx_ok = N % X::ROUND_COLS == 0 && N >= X::ROUND_COLS;
  if (mx_ok) X::shape(k, L, glu, kp);
  bool s_ok = !kp && k > 0 && k % S::K_PAD == 0 && N % S::N_TILE == 0;
  if (s_ok) try { S::check(k, L, N); } catch (const std::invalid_argument &) { s_ok = false; }
  if (!mx_ok && !s_ok)
    throw std::invalid_argument(std::format("dqmm_mxint8: no image for K {} N {} (N a multiple of {}; K a multiple of {}, at most {})", k, N,
                                            (int)S::N_TILE, (int)S::K_PAD, (int)S::X_K));
  const double cs = s_ok ? cost_mxs_us(k, L, N, glu) : 0, cm = mx_ok ? cost_mx_us(k, L, N, glu, kp) : 0;
  if (s_ok && (!mx_ok || cs < cm)) return {true, false, S::PROGRAM, cs};
  return {false, kp, X::PROGRAM, cm};
}

inline int linear_rows(int k, int L, int N, bool glu) {
  const Plan p = plan(k, L, N, glu);
  return p.stream ? S::linear_rows(k, L, glu) : X::linear_rows(k, L, glu, p.k_parts);
}

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool resident = false, bool y_bf16 = false)
      : linear_metadata(plan(K, L, N, glu, resident), K, L, N, glu, x, w, y, y_bf16) {}
  int K, L, N;
  bool glu, stream, k_parts, y_bf16;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    if (op.stream) S::sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.y_bf16);
    else X::sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.k_parts, 0, op.y_bf16);
  }

private:
  linear_metadata(const Plan &p, int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16)
      : npu_metadata(std::string("dqmm_mxint8/") + p.app, seq_gen), K(K), L(L), N(N), glu(glu), stream(p.stream), k_parts(p.k_parts),
        y_bf16(y_bf16), x(x), w(w), y(y) {
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_mxint8: a bf16 y has no GLU");
    rerun = true;
  }
};

inline X::Shape job_shape(int k, bool glu, int job_rows) {
  if (job_rows != 64 && job_rows != 32)
    throw std::invalid_argument(std::format("dqmm_mxint8: jobs of 64 or 32 rows, not {}", job_rows));
  if (k > X::X_K) throw std::invalid_argument(std::format("dqmm_mxint8: jobs: K {} above X_K {}", k, (int)X::X_K));
  X::Shape s = X::shape(k, X::M, glu);
  s.job_rows = job_rows;
  return s;
}

inline void jobs(npu_utils::npu_sequence &seq, const X::Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y) {
  if (n_jobs <= 0) throw std::invalid_argument(std::format("dqmm_mxint8::jobs: n_jobs {}: at least one job", n_jobs));
  if (s.job_rows != 64 && s.job_rows != 32) throw std::invalid_argument("dqmm_mxint8::jobs: jobs of 64 or 32 rows (job_shape)");
  X::sequence(seq, s.k, n_jobs * s.job_rows, N, s.glu, x, w, y, false, s.job_rows);
}

struct jobs_metadata : npu_utils::npu_metadata {
  jobs_metadata(const X::Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm_mxint8/") + X::PROGRAM, seq_gen), s(s), n_jobs(n_jobs), N(N), x(x), w(w), y(y) {
    if (n_jobs <= 0) throw std::invalid_argument(std::format("dqmm_mxint8::jobs: n_jobs {}: at least one job", n_jobs));
    if (s.job_rows != 64 && s.job_rows != 32) throw std::invalid_argument("dqmm_mxint8::jobs: jobs of 64 or 32 rows (job_shape)");
    X::check_n(N);
    rerun = true;
  }
  jobs_metadata(int k, bool glu, int job_rows, int n_jobs, int N, Bind x, Bind w, Bind y)
      : jobs_metadata(job_shape(k, glu, job_rows), n_jobs, N, x, w, y) {}
  X::Shape s;
  int n_jobs, N;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const jobs_metadata &op = npu_utils::metadata_cast<jobs_metadata>(meta);
    jobs(seq, op.s, op.n_jobs, op.N, op.x, op.w, op.y);
  }
};

} // namespace dqmm_mxint8
