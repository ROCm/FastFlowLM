//===- dqmm_q8_1_seq.hpp - the runtime sequence of dqmm_q8_1 ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N_out] = x[L x K] W^T on all 12 cores. x: Q8_1 (288 B / 256 values), W: Q4_K, y: Q8_1 | bf16.
// Programs:
//   dqmm_q8   (iron/dqmm_q8_design.py):  replay / MoE-jobs / streamed-K image (X_REPLAYS = 8).
//   dqmm_q8s  (iron/dqmm_q8s_design.py): streamed-W image (W converted once per panel and group).
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "dqmm_q8_params.hpp"
#include "dqmm_q8s_params.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace dqmm_q8 {

using npu_utils::dma_dir;

/// int32 of a row of Q8_1 x (K % 256 == 0: 72 words per 256 values).
constexpr uint32_t x_row_words(int k) { return (uint32_t)(k / K_CHUNK) * CHUNK_X_WORDS; }

/// 64-col W panels consumed by one word-aligned core output unit (1 for bf16, 4 for Q8_1 plain, 8 for Q8_1 GLU).
constexpr int sub_panels(bool glu, bool ybf) { return ybf ? 1 : (glu ? 8 : 4); }

/// W columns consumed by one core output unit (64, 256, or 512).
constexpr int unit_cols(bool glu, bool ybf) { return sub_panels(glu, ybf) * N_TILE; }

/// Active column-groups across the 4 cores of a column in one round (4, 2, or 1).
constexpr int col_groups(int N, bool glu, bool ybf) {
  const int uc = unit_cols(glu, ybf);
  const int tu = N / uc;
  return (tu % 4 == 0) ? 4 : ((tu % 2 == 0) ? 2 : 1);
}

/// W columns consumed by one 4-core column round.
constexpr int round_cols(int N, bool glu, bool ybf) { return col_groups(N, glu, ybf) * unit_cols(glu, ybf); }

/// int32 words per row of one core output unit (72 for Q8_1, 32 for plain bf16, 16 for GLU bf16).
constexpr uint32_t unit_out_words(bool glu, bool ybf) {
  return ybf ? (uint32_t)(glu ? Y_BF16_ROW_WORDS / 2 : Y_BF16_ROW_WORDS) : (uint32_t)Y_Q8_ROW_WORDS;
}

struct Shape {
  int k = X_K;
  int m_tiles = 1;
  bool glu = false;
  int part_chunks = X_K_CHUNKS;
  int job_rows = 0; // jobs: 64 or 32; 0: linear call
  bool ybf = false;
  int l_block() const { return M; }
  int k_chunks() const { return k / K_CHUNK; }
  int parts() const { return k_chunks() / part_chunks; }
};

inline int part_chunks(int kc) {
  for (int p = std::min(kc, (int)X_K_CHUNKS); p > 1; --p)
    if (kc % p == 0) return p;
  return 1;
}

inline Shape shape(int k, int L, bool glu, bool k_parts = false) {
  if (k <= 0 || k % K_CHUNK || k / K_CHUNK > K_CHUNKS_MAX)
    throw std::invalid_argument(std::format("dqmm_q8_1: K {}: a multiple of {}, at most {}", k, (int)K_CHUNK, K_CHUNK * K_CHUNKS_MAX));
  if (k > X_K) k_parts = true;
  if (!k_parts && k % K_PAD)
    throw std::invalid_argument(std::format("dqmm_q8_1: K {}: a multiple of {} (or the streamed-K path)", k, (int)K_PAD));
  if (L <= 0) throw std::invalid_argument(std::format("dqmm_q8_1: L {} > 0", L));
  const int kc = k / K_CHUNK;
  return {k, 1, glu, k_parts ? part_chunks(kc) : kc};
}

inline int linear_rows(int k, int L, bool glu, bool k_parts = false) {
  const int b = shape(k, L, glu, k_parts).l_block();
  return (L + b - 1) / b * b;
}

inline void check_n(int N, bool glu, bool ybf, int job_rows = 0) {
  const int uc = unit_cols(glu, ybf);
  if (N <= 0 || N % uc)
    throw std::invalid_argument(std::format("dqmm_q8: N {}: a positive multiple of {}", N, uc));
  if (ybf && N % (ROWS * uc) != 0)
    throw std::invalid_argument(std::format("dqmm_q8: bf16 y N {}: a multiple of {}", N, ROWS * uc));
  const int cg = col_groups(N, glu, ybf);
  if (job_rows == 32 && cg == 1)
    throw std::invalid_argument("dqmm_q8: 32-row jobs require at least 2 output units (N_out >= 512)");
}

inline uint32_t pick_replays(const Shape &s, int blocks, int rounds, int cg) {
  if (cg < 4) return 1u;
  const int sub_p = sub_panels(s.glu, s.ybf);
  const int max_r = std::min(rounds, (int)X_REPLAYS / sub_p);
  if (rounds <= 1 || max_r <= 1 || s.k_chunks() >= 4096) return 1u;
  const uint64_t lbr = s.job_rows == 32 ? 32u : (uint64_t)s.l_block();
  const uint64_t x_words_1 = lbr * (uint64_t)x_row_words(s.k);
  const uint64_t w_words_1 = (uint64_t)ROWS * (uint64_t)sub_p * (uint64_t)s.k_chunks() * (uint64_t)CHUNK_WORDS;
  const double lb_rows = (double)lbr;
  const double x_bytes = (double)x_words_1 * 4.0;
  const double w_round_bytes = (double)w_words_1 * 4.0;
  const double y_unit_bytes = lb_rows * (double)unit_out_words(s.glu, s.ybf) * 4.0;
  const double tile_us = s.job_rows == 32 ? 0.58 : 0.96;
  const double unit_us = (double)sub_p * (0.90 + (double)s.k_chunks() * (0.85 + tile_us)) + (s.glu ? 0.85 : 0.35);
  const double prologue_us = s.parts() > 1 ? 0.0 : x_bytes / 28000.0;
  uint32_t best_r = 1u;
  double best_cost = 1e30;
  for (int r = 1; r <= max_r; ++r) {
    if ((uint64_t)r * w_words_1 >= (1ull << 23)) break;
    if (s.parts() > 1 && (uint64_t)(r * sub_p) * x_words_1 >= (1ull << 23)) break;
    if (rounds % r != 0) continue;
    const int items_per_blk = (rounds + r - 1) / r;
    const int total_items = blocks * items_per_blk;
    const int col_items = (total_items + COLS - 1) / COLS;
    const int col_units = col_items * r;
    const double x_read = s.parts() > 1 ? (double)(r * sub_p) * x_bytes : x_bytes;
    const double w_read = (double)r * w_round_bytes;
    const double y_write = (double)r * (double)ROWS * y_unit_bytes;
    const double ddr_us = (double)total_items * std::max(x_read / 68000.0, (w_read + y_write) / 68000.0);
    const double comp_us = prologue_us + (double)col_units * unit_us + (total_items == 1 ? 8.0 : 0.0) + 0.35 * (double)r;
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

inline void dyn_writes(npu_utils::npu_sequence &seq, int c, const Shape &s, uint32_t R_mt, uint32_t out_rows) {
  const uint32_t x_row = (uint32_t)s.part_chunks * CHUNK_X_WORDS;
  const uint32_t lb_rows = s.job_rows == 32 ? 32u : (uint32_t)s.l_block();
  const uint32_t ctrl[3] = {mt_s2mm_ctrl(MT_S2MM_X), mt_mm2s_ctrl(MT_MM2S_X), mt_mm2s_ctrl(MT_MM2S_Y)};
  std::vector<npu_utils::uc_write32> set, bds, starts;
  auto bw = [&](uint32_t off, uint32_t v) { bds.push_back({seq.tile_addr(c, kMemRow, off), v}); };
  for (uint32_t r : ctrl) {
    set.push_back({seq.tile_addr(c, kMemRow, r), 2});
    bw(r, 0);
    starts.push_back({seq.tile_addr(c, kMemRow, r + 4), 0u});
  }
  for (int i = 0; i < 2; ++i) bw(mt_s2mm_bd(MT_S2MM_X, i) + 4, bd_w1(R_mt, lb_rows * x_row));
  for (int half = 0; half < 2; ++half) {
    for (uint32_t i = 0; i < R_mt; ++i) {
      const uint32_t j = (uint32_t)half * X_REPLAYS + i;
      const uint32_t next = i + 1 < R_mt ? j + 1 : (half ? 0u : (uint32_t)X_REPLAYS);
      const uint32_t at = mt_mm2s_bd(MT_MM2S_X, (int)j);
      bw(at + 4, bd_w1(1, lb_rows * x_row));
      bw(at + 12, x_row);
      bw(at + 16, CHUNK_X_WORDS);
      bw(at + 36, (lb_rows << 19) | ((uint32_t)CHUNK_X_WORDS << 5));
      bw(at + 40, next << 27 | 1u << 26 | ((uint32_t)s.part_chunks << 14));
    }
  }
  constexpr uint32_t kNext1[8] = {2, 3, 4, 5, 6, 7, 1, 0};
  const uint32_t y_out_row = unit_out_words(s.glu, s.ybf);
  const uint32_t y_tile_words = out_rows * y_out_row;
  for (uint32_t j = 0; j < 2 * ROWS; ++j) {
    bw(mt_mm2s_bd(MT_MM2S_Y, (int)j) + 4, bd_w1(1, y_tile_words));
    bw(mt_mm2s_bd(MT_MM2S_Y, (int)j) + 40, kNext1[j] << 27 | 1u << 26);
  }
  for (int r = 0; r < ROWS; ++r)
    for (int i = 0; i < 2; ++i)
      bw(mt_s2mm_bd(MT_S2MM_Y0 + r, i) + 4, bd_w1(1, y_tile_words));
  seq.npu_write32_chain(set);
  seq.npu_write32_chain(bds);
  for (int i = 0; i < 2; ++i)
    seq.npu_maskwrite32(c, kMemRow, mt_s2mm_bd(MT_S2MM_X, i) + 8, R_mt << 11, 0x3F800u);
  seq.set_lock_value(std::format("{}_{}", MT_XFREE_NAME, c), 2 * R_mt);
  seq.set_lock_value(std::format("{}_{}", MT_XREADY_NAME, c), 0);
  seq.npu_write32_chain(starts);
}

inline void sequence(npu_utils::npu_sequence &seq, int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool k_parts = false,
                     int job_rows = 0, bool y_bf16 = false, int x_stride = 0, int y_stride = 0) {
  if (y_bf16 && (glu || job_rows))
    throw std::invalid_argument("dqmm_q8_1: a bf16 y has no GLU and no jobs");
  if (job_rows == 32 && K % 512)
    throw std::invalid_argument("dqmm_q8_1: 32-row jobs require K % 512 == 0");
  Shape s = shape(K, job_rows ? M : L, glu, k_parts);
  s.job_rows = job_rows;
  s.ybf = y_bf16;
  check_n(N, glu, y_bf16, job_rows);
  const int sub_p = sub_panels(glu, y_bf16), cg = col_groups(N, glu, y_bf16), rc = round_cols(N, glu, y_bf16);
  const int row_splits = ROWS / cg; // 1 (cg==4), 2 (cg==2), or 4 (cg==1)
  const uint32_t kc = s.k_chunks(), cw = CHUNK_WORDS, x_row = x_row_words(K), parts = s.parts();
  const uint32_t xp_row = (uint32_t)s.part_chunks * CHUNK_X_WORDS, lb_rows = s.l_block(), x_block = lb_rows * x_row;
  const uint32_t out_words = unit_out_words(glu, y_bf16);
  const uint32_t unit_w = (uint32_t)sub_p * kc * cw, round_w = (uint32_t)cg * unit_w;
  const int rounds = N / rc;
  const uint32_t y_row = (uint32_t)rounds * (uint32_t)cg * out_words;
  const uint32_t xs = x_stride ? (uint32_t)x_stride : x_row, ys = y_stride ? (uint32_t)y_stride : y_row;
  if (xs < x_row || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("dqmm_q8: x_stride {} / y_stride {} words out of [row_words, 2^22)", xs, ys));
  const int blocks = job_rows ? L / job_rows : linear_rows(K, L, glu, k_parts) / (int)lb_rows;
  const uint32_t y_rows = job_rows ? (uint32_t)job_rows : lb_rows;
  const uint32_t out_rows = y_rows / (uint32_t)row_splits; // 64, 32, or 16
  const uint32_t pk32 = (job_rows == 32) ? 1u : 0u;
  const int pass_blocks = std::max(1, (int)((0xFFFFu - 8) * COLS / (uint32_t)(rounds + 8)));
  if (blocks > pass_blocks) {
    for (int b0 = 0; b0 < blocks; b0 += pass_blocks) {
      const int nb = std::min(pass_blocks, blocks - b0), row0 = b0 * (int)y_rows;
      const int lp = job_rows ? nb * job_rows : std::min(L - row0, nb * (int)lb_rows);
      const Bind wp = job_rows ? Bind{w.arg + (unsigned)b0, w.byte_offset} : w;
      sequence(seq, K, lp, N, glu, x.at((size_t)row0 * xs * 4), wp, y.at((size_t)row0 * ys * 4), k_parts, job_rows,
               y_bf16, x_stride, y_stride);
    }
    return;
  }
  const uint32_t R_u = pick_replays(s, blocks, rounds, cg);
  struct Item {
    int lb, round;
  };
  std::vector<Item> work;
  for (int lb = 0; lb < blocks; ++lb)
    for (int r = 0; r < rounds; r += (int)R_u) work.push_back({lb, std::min(r, rounds - (int)R_u)});
  std::vector<uint32_t> units(COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) units[i % COLS] += R_u;
  const uint32_t R_x = R_u * (uint32_t)sub_p;
  const uint32_t R_mt = parts > 1 ? 1u : R_x;
  for (int c = 0; c < COLS; ++c) {
    if (units[c]) dyn_writes(seq, c, s, R_mt, out_rows);
    if (units[c]) {
      std::vector<npu_utils::uc_write32> y_rst, y_go;
      for (int r = 0; r < ROWS; ++r) {
        y_rst.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r)), 2});
        y_rst.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r)), 0});
        y_go.push_back({seq.tile_addr(c, kMemRow, mt_s2mm_ctrl(MT_S2MM_Y0 + r) + 4), 0});
      }
      seq.npu_write32_chain(y_rst);
      for (int r = 0; r < ROWS; ++r) {
        seq.set_lock_value(std::format("{}_{}_{}", MT_YFREE_NAME, c, r), 2);
        seq.set_lock_value(std::format("{}_{}_{}", MT_YREADY_NAME, c, r), 0);
      }
      seq.npu_write32_chain(y_go);
      std::vector<npu_utils::uc_write32> rtp;
      for (int r = 0; r < ROWS; ++r) {
        const uint32_t roff = (uint32_t)(r / cg) * out_rows;
        const uint32_t cfg = kc | (out_rows << RTP_ROWS_SHIFT) | (roff << RTP_ROFF_SHIFT) | (pk32 << RTP_PK32_SHIFT) |
                             ((uint32_t)glu << RTP_GLU_SHIFT) | ((uint32_t)y_bf16 << RTP_YBF_SHIFT);
        const std::string bname = std::format("{}_{}_{}", RTP_BUF_NAME, c, r);
        rtp.push_back({seq.buffer_addr(bname, RTP_IDX_CFG), cfg});
        rtp.push_back({seq.buffer_addr(bname, RTP_IDX_UNITS), units[c]});
      }
      seq.npu_write32_chain(rtp);
      for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
    }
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
      if (parts == 1 && xs == x_row)
        batch.linear({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::word, x, row0 * xs, job_rows == 32 ? 32 * x_row : x_block);
      else
        batch.copy({c, dma_dir::mm2s, SHIM_X}, bd, Dtype::word, x, row0 * xs,
                   {parts > 1 ? R_x : 1u, parts, job_rows == 32 ? 32u : lb_rows, xp_row}, {0, xp_row, xs, 1});

      const uint32_t w_bd = (SHIM_W >= 2 ? 16u : 0u) + bd + 1;
      const uint32_t y_bd = (SHIM_Y ? 16u : 0u) + bd + 2;
      if (cg == 4) {
        batch.copy({c, dma_dir::mm2s, SHIM_W}, w_bd, Dtype::word, wi, (uint32_t)it.round * round_w,
                   {R_u, (uint32_t)sub_p * kc, ROWS, cw}, {round_w, cw, unit_w, 1});
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, y_bd, Dtype::word, y,
                   row0 * ys + (uint32_t)it.round * ROWS * out_words, {1, R_u * ROWS, y_rows, out_words},
                   {0, out_words, ys, 1}, true);
      } else if (cg == 2) {
        batch.copy({c, dma_dir::mm2s, SHIM_W}, w_bd, Dtype::word, wi, (uint32_t)it.round * round_w,
                   {(uint32_t)sub_p * kc, 2u, 2u, cw}, {cw, 0, unit_w, 1});
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, y_bd, Dtype::word, y,
                   row0 * ys + (uint32_t)it.round * 2u * out_words, {2u, 2u, out_rows, out_words},
                   {out_rows * ys, out_words, ys, 1}, true);
      } else {
        batch.copy({c, dma_dir::mm2s, SHIM_W}, w_bd, Dtype::word, wi, (uint32_t)it.round * round_w,
                   {1u, (uint32_t)sub_p * kc, 4u, cw}, {0, cw, 0, 1});
        batch.copy({c, dma_dir::s2mm, SHIM_Y}, y_bd, Dtype::word, y,
                   row0 * ys + (uint32_t)it.round * out_words, {1u, 4u, out_rows, out_words},
                   {0, out_rows * ys, ys, 1}, true);
      }
    }
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool k_parts = false, bool y_bf16 = false)
      : npu_metadata(std::string(PKG_NAME) + "/" + PROGRAM, seq_gen), K(K), L(L), N(N), glu(glu),
        k_parts(k_parts || K > X_K), y_bf16(y_bf16), x(x), w(w), y(y) {
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_q8_1: a bf16 y has no GLU");
    shape(K, L, glu, this->k_parts);
    check_n(N, glu, y_bf16);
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

} // namespace dqmm_q8

// ---- program dqmm_q8s (iron/dqmm_q8s_design.py) ----
namespace dqmm_q8s {

using npu_utils::dma_dir;

constexpr uint32_t x_row_words(int k) { return (uint32_t)(k / K_CHUNK) * CHUNK_X_WORDS; }

inline constexpr int kMemRow = 1;
constexpr uint32_t mt_s2mm_bd(int ch, int i) { return (ch < 4 ? 0x8000u + 0x300u * ch : 0x48000u + 0x300u * (ch - 4)) + 0x30u * i; }
constexpr uint32_t mt_mm2s_bd(int ch, int i) { return (ch < 5 ? 0x8C00u + 0x300u * ch : 0x48C00u + 0x300u * (ch - 5)) + 0x30u * i; }
constexpr uint32_t mt_s2mm_ctrl(int ch) { return ch < 4 ? 0x9E00u + 8u * ch : 0x49E00u + 8u * (ch - 4); }
constexpr uint32_t mt_mm2s_ctrl(int ch) { return ch < 5 ? 0x9E60u + 8u * ch : 0x49E60u + 8u * (ch - 5); }
constexpr uint32_t bd_w1(uint32_t acquire, uint32_t words) { return ((uint32_t)(-(int)acquire) & 0x7fu) << 25 | words; }
inline constexpr uint32_t kLocalBase = 0x800000;
constexpr uint32_t mt_base(int src_col, int dst_col) { return kLocalBase + (uint32_t)((dst_col - src_col) * 0x0C0000); }
inline constexpr uint32_t kNextMask = 0x7C000000u;
constexpr uint32_t next_bits(uint32_t next) { return next << 27 | 1u << 26; }
inline constexpr uint32_t kRelMask = 0x3F800u;

inline constexpr uint32_t kLockQFree = 0xF0000011u, kLockQReady = 0xF0000012u, kLockWFree = 0xF0000013u,
                          kLockWReady = 0xF0000014u, kLockYFree = 0xF0000015u, kLockYReady = 0xF0000016u,
                          kLockXGate = 0xF0000017u;
struct Wr {
  uint32_t offset, value, mask;
};

struct SubSplit {
  int k_subs, kc_sub;
};
inline SubSplit sub_split(int k) {
  if (k <= 0 || k > K_MAX || k % K_PAD != 0) return {0, 0};
  const int kc = k / K_CHUNK;
  if (kc <= KC_SUB_MAX) return {1, kc};
  for (int kc_sub : {16, 8})
    if (kc % kc_sub == 0 && kc / kc_sub <= 4) return {kc / kc_sub, kc_sub};
  return {0, 0};
}

struct Fill {
  int first, count;
};
inline std::array<Fill, ROWS> fills(int kc_sub) {
  std::array<Fill, ROWS> f;
  for (int r = 0; r < ROWS; ++r)
    f[r] = kc_sub >= ROWS ? Fill{kc_sub * r / ROWS, kc_sub * (r + 1) / ROWS - kc_sub * r / ROWS} : Fill{r / (ROWS / kc_sub), 1};
  return f;
}
inline std::array<std::pair<uint32_t, uint32_t>, ROWS> sends(int kc_sub) {
  std::array<std::pair<uint32_t, uint32_t>, ROWS> s;
  const std::array<Fill, ROWS> f = fills(kc_sub);
  const uint32_t wb = W_STAGE_WORDS;
  for (int r = 0; r < ROWS; ++r) {
    if (kc_sub >= ROWS) {
      s[r] = {(uint32_t)f[r].first * wb, (uint32_t)f[r].count * wb};
    } else {
      const int owners = ROWS / kc_sub;
      const uint32_t piece = wb / (uint32_t)owners;
      s[r] = {(uint32_t)(r / owners) * wb + (uint32_t)(r % owners) * piece, piece};
    }
  }
  return s;
}

constexpr int sub_panels(bool glu, bool ybf) { return ybf ? 1 : (glu ? 8 : 4); }
constexpr int unit_cols(bool glu, bool ybf) { return sub_panels(glu, ybf) * N_TILE; }
constexpr uint32_t unit_out_words(bool glu, bool ybf) {
  return (uint32_t)(ybf ? Y_BF16_ROW_WORDS : Y_Q8_ROW_WORDS);
}
constexpr uint32_t unit_y_words(bool glu, bool ybf) {
  return (uint32_t)(ybf ? Y_BF16_WORDS : Y_Q8_WORDS);
}

struct Arena {
  uint32_t x_mt_words, w_at, q_at0, q_stride, q_panel, y_at0, y_slot_stride;
};
inline Arena layout(int k, int lb, int G, uint32_t half_out, uint32_t u_slots = 2) {
  const SubSplit sp = sub_split(k);
  const uint32_t kc_sub = (uint32_t)sp.kc_sub;
  const uint32_t f_max = (kc_sub + ROWS - 1) / ROWS;
  const uint32_t w_panel = kc_sub * W_STAGE_WORDS;
  const uint32_t q_stride = f_max * CHUNK_WORDS, q_panel = ROWS * q_stride;
  const uint32_t q_all = 2 * q_panel;
  const uint32_t panel_y = (uint32_t)(lb * GROUP_ROWS_MIN) * half_out + Y_PANEL_SKEW;
  const uint32_t y_slot_stride = (uint32_t)G * panel_y + W_SKEW;
  const uint32_t y_all = u_slots * y_slot_stride;
  const uint32_t used = 3 * W_SKEW + w_panel + q_all + y_all;
  const uint32_t x_mt = used < MT_ARENA_WORDS ? (MT_ARENA_WORDS - used) & ~15u : 0u;
  const uint32_t w_at = x_mt + W_SKEW;
  const uint32_t q_at0 = w_at + w_panel + W_SKEW;
  const uint32_t y_at0 = q_at0 + q_all + W_SKEW;
  return {x_mt, w_at, q_at0, q_stride, q_panel, y_at0, y_slot_stride};
}

inline int max_lb_for_k(int k, bool glu = false, bool ybf = true) {
  const SubSplit sp = sub_split(k);
  if (sp.k_subs <= 0) return 0;
  if (sp.k_subs == 1) return ybf ? (int)LB_MAX : 2;
  return ybf ? 2 : 1;
}

inline int wy_slots(int g, int sub_p, int k_subs) {
  const int w_cnt = sub_p * k_subs;
  // Reserve BD 15 on MT_S2MM_WY0+r for Phase-0 X_PACK loopback: u_slots=2 only when g < G_MAX (uses <= BD 14).
  if (g * w_cnt <= 4 && g < G_MAX) return 2;
  return (g <= G_MAX && g * w_cnt <= 8) ? 1 : 0;
}

inline bool arena_fits(int k, int lb, int G, uint32_t half_out, bool pool_x, int sub_p = 1, bool glu = false, bool ybf = true) {
  const SubSplit sp = sub_split(k);
  const int u_slots = wy_slots(G, sub_p, sp.k_subs);
  if (sp.k_subs <= 0 || lb < 1 || lb > max_lb_for_k(k, glu, ybf) || u_slots <= 0 || sp.k_subs * lb > 8) return false;
  const uint32_t blk_pitch = L_BLOCK * x_row_words(k) + X_BLK_SKEW;
  const uint32_t need_mt0 = pool_x ? (uint32_t)((lb * ROWS + COLS - 1) / COLS) : (uint32_t)(lb * ROWS);
  return layout(k, lb, G, half_out, (uint32_t)u_slots).x_mt_words >= need_mt0 * blk_pitch;
}

inline int group_lb(int k, int L, bool glu = false, bool ybf = true) {
  const int sub_p = sub_panels(glu, ybf);
  const uint32_t half_out = unit_out_words(glu, ybf);
  int fit = 0;
  for (int lb = max_lb_for_k(k, glu, ybf); lb >= 1; --lb)
    if (arena_fits(k, lb, 1, half_out, true, sub_p, glu, ybf)) {
      fit = lb;
      break;
    }
  if (fit < 1) throw std::invalid_argument(std::format("dqmm_q8s: the x store holds no group at K {}", k));
  const int need = (L + GROUP_ROWS_MIN - 1) / GROUP_ROWS_MIN;
  const int groups = (need + fit - 1) / fit;
  return (need + groups - 1) / groups;
}

inline void check(int k, int L, int N, bool glu = false, bool ybf = false) {
  if (sub_split(k).k_subs <= 0)
    throw std::invalid_argument(std::format("dqmm_q8s: K {}: a supported multiple of {}, at most K_MAX {}", k, (int)K_PAD, (int)K_MAX));
  const int uc = unit_cols(glu, ybf);
  if (L <= 0 || N <= 0 || N % uc)
    throw std::invalid_argument(std::format("dqmm_q8s: L {} > 0, N {} a multiple of {}", L, N, uc));
  group_lb(k, L, glu, ybf);
}

inline int linear_rows(int k, int L, bool glu = false, bool ybf = false) {
  const int g = group_lb(k, L, glu, ybf) * GROUP_ROWS_MIN;
  return (L + g - 1) / g * g;
}

struct Mode {
  bool pool_x;
  int lb, G, u_slots;
  double cost_us;
};

inline Mode choose_mode(int k, int L, int N, bool glu, bool y_bf16) {
  const SubSplit sp = sub_split(k);
  const int sub_p = sub_panels(glu, y_bf16), uc = unit_cols(glu, y_bf16);
  const int total_u = linear_rows(k, L, glu, y_bf16) / GROUP_ROWS_MIN;
  const int need = (L + GROUP_ROWS_MIN - 1) / GROUP_ROWS_MIN;
  const int units = N / uc, panels_w = N / N_TILE, kc = k / K_CHUNK, fill = (kc + ROWS - 1) / ROWS;
  const uint32_t x_row = x_row_words(k), half_out = unit_out_words(glu, y_bf16);
  const bool alias = (uint32_t)units * half_out * 4 % 1024 == 0;
  Mode best{true, group_lb(k, L, glu, y_bf16), 1, 1, 1e30};
  for (bool pool_x : {false, true}) {
    for (int lb = max_lb_for_k(k, glu, y_bf16); lb >= 1; --lb) {
      if (!y_bf16 && pool_x && lb > 1) continue;
      const int groups = (need + lb - 1) / lb;
      if (groups * lb > total_u) continue;
      const double g_rows = (double)(lb * GROUP_ROWS_MIN);
      for (int g : {4, 2, 1}) {
        const int u_slots = wy_slots(g, sub_p, sp.k_subs);
        if (g > G_MAX || u_slots <= 0 || units % g != 0) continue;
        if (!arena_fits(k, lb, g, half_out, pool_x, sub_p, glu, y_bf16)) continue;
        const int n_sp = units / g;
        const int col_units = ((n_sp + COLS - 1) / COLS) * g;
        const double x_one_bytes = g_rows * (double)x_row * 4.0;
        const double x_us = x_one_bytes / 115000.0 + (pool_x ? 2.0 : 2.0 + (double)lb * (double)kc * 0.65);
        const double fill_us = 1.0 + 3.1 * (double)INT8_NG;
        const double chunk_us = (0.35 + 0.42 * (double)INT8_NG) + (pool_x ? 0.65 : 0.0);
        const double sub_acc_us = sp.k_subs > 1 ? 0.15 * (double)sp.k_subs : 0.0;
        const double epilogue_us = glu ? 1.10 : (y_bf16 ? 0.08 : 0.65);
        const double core_us = (double)col_units *
                               ((double)sub_p * ((double)fill * fill_us + (double)lb * ((double)kc * chunk_us + sub_acc_us)) +
                                (double)lb * epilogue_us);
        const double pen = g >= 4 ? 1.00 : (g == 2 ? (alias ? 1.05 : 1.03) : (alias ? 1.16 : 1.05));
        const double w_ddr_us = (double)panels_w * (double)kc * (double)CHUNK_BYTES / 105000.0;
        const double y_bw = g >= 4 ? 95000.0 : (alias && g == 1 ? 34000.0 : 75000.0);
        const double y_ddr_us = g_rows * (double)units * (double)half_out * 4.0 / y_bw;
        const double total_us = 38.0 + (double)groups * (x_us + std::max(core_us * pen, std::max(w_ddr_us, y_ddr_us)) + 2.0);
        if (total_us < best.cost_us - 1e-6) best = {pool_x, lb, g, u_slots, total_us};
      }
    }
  }
  return best;
}

inline std::vector<Wr> mem_x_writes(int c, int k, int lb, int G, uint32_t half_out, bool pool_x, uint32_t u_slots = 1) {
  const uint32_t kc = (uint32_t)k / K_CHUNK, x_row = x_row_words(k), blk = L_BLOCK * x_row, blk_pitch = blk + X_BLK_SKEW;
  const uint32_t total_blks = (uint32_t)(lb * ROWS);
  const uint32_t b_cnt[COLS] = {(total_blks + 2) / 3, (total_blks + 1) / 3, total_blks / 3};
  const uint32_t b_off[COLS] = {0, b_cnt[0], b_cnt[0] + b_cnt[1]};
  const int mt_x[COLS] = {MT_S2MM_X0, MT_S2MM_X1, MT_S2MM_X2};
  const Arena ar = layout(k, lb, G, half_out, u_slots);
  std::vector<Wr> out;
  for (int sc = 0; sc < COLS; ++sc) {
    if (!b_cnt[sc]) continue;
    const bool keep = !pool_x || (sc == c);
    const uint32_t bd_idx = keep ? 0u : 1u;
    const uint32_t ctrl = mt_s2mm_ctrl(mt_x[sc]), bd = mt_s2mm_bd(mt_x[sc], (int)bd_idx);
    out.push_back({ctrl, 2, 2});
    out.push_back({ctrl, 0, 2});
    if (keep) {
      const uint32_t dst_off = pool_x ? 0u : b_off[sc] * blk_pitch;
      out.push_back({bd, kLocalBase + X_AT + dst_off, 0});
      out.push_back({bd + 4, bd_w1(0, blk), 0});
      out.push_back({bd + 24, blk_pitch, 0});
      out.push_back({bd + 28, 0, 0});
      out.push_back({bd + 36, (kc << 19) | ((uint32_t)CHUNK_X_WORDS << 5), 0});
      out.push_back({bd + 40, next_bits(0) | ((uint32_t)L_BLOCK << 14) | (b_cnt[sc] - 1), 0});
    } else {
      out.push_back({bd, kLocalBase + ar.w_at, 0});
      out.push_back({bd + 4, bd_w1(0, blk), 0});
      out.push_back({bd + 24, 1, 0});
      out.push_back({bd + 28, 0, 0});
      out.push_back({bd + 36, (kc << 19) | ((uint32_t)CHUNK_X_WORDS << 5), 0});
      out.push_back({bd + 40, next_bits(1) | ((uint32_t)L_BLOCK << 14) | (b_cnt[sc] - 1), 0});
    }
    out.push_back({ctrl + 4, bd_idx, 0});
  }
  return out;
}

inline std::vector<Wr> mem_rest_writes(int c, int k, int lb, int G, bool glu, bool ybf, bool pool_x, uint32_t u_slots) {
  const SubSplit sp = sub_split(k);
  const uint32_t kc_sub = (uint32_t)sp.kc_sub, k_subs = (uint32_t)sp.k_subs;
  const uint32_t sub_p = (uint32_t)sub_panels(glu, ybf), w_cnt = sub_p * k_subs;
  const uint32_t x_row = x_row_words(k), blk_pitch = L_BLOCK * x_row + X_BLK_SKEW, ulb = (uint32_t)lb;
  const uint32_t total_blks = (uint32_t)(lb * ROWS);
  const uint32_t b0 = (total_blks + 2) / 3, b1 = b0 + (total_blks + 1) / 3;
  const std::array<Fill, ROWS> f = fills((int)kc_sub);
  const std::array<std::pair<uint32_t, uint32_t>, ROWS> sd = sends((int)kc_sub);
  const uint32_t half_out = unit_out_words(glu, ybf);
  const Arena ar = layout(k, lb, G, half_out, u_slots);
  const uint32_t y_words = unit_y_words(glu, ybf), g_rows = (uint32_t)(lb * GROUP_ROWS_MIN);
  const uint32_t panel_y_stride = g_rows * half_out + Y_PANEL_SKEW, uG = (uint32_t)G;
  const int s0 = (!pool_x || lb <= 1 || c == 0) ? 0 : std::min(lb - 1, (c * lb + COLS - 1) / COLS);
  const int mx[ROWS] = {MT_MM2S_X0, MT_MM2S_X1, MT_MM2S_X2, MT_MM2S_X3};
  std::vector<Wr> out;
  auto group = [&](uint32_t ctrl, int start_bd, auto fill_fn) {
    out.push_back({ctrl, 2, 2});
    out.push_back({ctrl, 0, 2});
    fill_fn();
    if (start_bd >= 0) out.push_back({ctrl + 4, (uint32_t)start_bd, 0});
  };
  group(mt_s2mm_ctrl(MT_S2MM_Q), 0, [&] {
    for (int r = 0; r < ROWS; ++r) {
      out.push_back({(uint32_t)r, 2u * (uint32_t)f[r].count, kLockQFree});
      out.push_back({(uint32_t)r, 0, kLockQReady});
      const uint32_t bd = mt_s2mm_bd(MT_S2MM_Q, r), fc = (uint32_t)f[r].count;
      out.push_back({bd, kLocalBase + ar.q_at0 + (uint32_t)r * ar.q_stride, 0});
      out.push_back({bd + 4, bd_w1(fc, fc * CHUNK_WORDS), 0});
      out.push_back({bd + 8, fc << 11, kRelMask});
      out.push_back({bd + 24, ar.q_panel, 0});
      out.push_back({bd + 28, 0, 0});
    }
  });
  group(mt_mm2s_ctrl(MT_MM2S_Q), 0, [&] {
    struct QItem { uint32_t bd, r, j; };
    std::vector<QItem> qring;
    const int m = f[0].count;
    for (int j = 0; j < std::min(m, 3); ++j)
      for (int r = 0; r < ROWS; ++r) qring.push_back({(uint32_t)(4 * j + r), (uint32_t)r, (uint32_t)j});
    if (m == 4) {
      qring.push_back({14, 0, 3});
      qring.push_back({12, 1, 3});
      qring.push_back({15, 2, 3});
      qring.push_back({13, 3, 3});
    } else if (f[1].count > m) {
      qring.push_back({12, 1, (uint32_t)m});
      qring.push_back({13, 3, (uint32_t)m});
    }
    for (size_t i = 0; i < qring.size(); ++i) {
      const QItem &qi = qring[i];
      const uint32_t next_bd = qring[(i + 1) % qring.size()].bd;
      const uint32_t bd = mt_mm2s_bd(MT_MM2S_Q, (int)qi.bd);
      out.push_back({bd, kLocalBase + ar.q_at0 + qi.r * ar.q_stride + qi.j * CHUNK_WORDS, 0});
      out.push_back({bd + 4, bd_w1(1, CHUNK_WORDS), 0});
      out.push_back({bd + 24, ar.q_panel, 0});
      out.push_back({bd + 28, (1u << 21) | ((PKT_Q_BASE + qi.r) << 16), 0});
      out.push_back({bd + 40, next_bits(next_bd) | 1u, 0});
    }
  });
  const uint32_t kc_total = (uint32_t)k / K_CHUNK;
  for (uint32_t u = 0; u < u_slots; ++u) {
    out.push_back({u, ROWS * uG, kLockYFree});
    out.push_back({u, 0, kLockYReady});
  }
  for (int r = 0; r < ROWS; ++r)
    group(mt_s2mm_ctrl(MT_S2MM_WY0 + r), pool_x ? 0 : -1, [&] {
      out.push_back({(uint32_t)r, ulb, kLockWFree});
      out.push_back({(uint32_t)r, 0, kLockWReady});
      out.push_back({(uint32_t)r, pool_x ? ulb : 0u, kLockXGate});
      for (uint32_t u = 0; u < u_slots; ++u) {
        for (uint32_t g = 0; g < uG; ++g) {
          const uint32_t w_base = u_slots == 1 ? (2u * g * w_cnt) : (8u * u + 2u * g * w_cnt);
          const uint32_t yb_idx = 8u * u + 2u * g + 1u;
          for (uint32_t w = 0; w < w_cnt; ++w) {
            const uint32_t wb_idx = w_base + 2u * w;
            const uint32_t wb = mt_s2mm_bd(MT_S2MM_WY0 + r, (int)wb_idx);
            const uint32_t next_w = w + 1 < w_cnt ? wb_idx + 2u : yb_idx;
            out.push_back({wb, kLocalBase + ar.w_at + (uint32_t)f[r].first * W_STAGE_WORDS, 0});
            out.push_back({wb + 4, bd_w1(ulb, (uint32_t)f[r].count * W_STAGE_WORDS), 0});
            out.push_back({wb + 8, ulb << 11, kRelMask});
            out.push_back({wb + 40, next_bits(next_w), 0});
          }
          const uint32_t yb = mt_s2mm_bd(MT_S2MM_WY0 + r, (int)yb_idx);
          const uint32_t nu = g + 1 < uG ? u : (u + 1) % u_slots;
          const uint32_t ng = g + 1 < uG ? g + 1 : 0u;
          const uint32_t next_after_y = u_slots == 1 ? (2u * ng * w_cnt) : (8u * nu + 2u * ng * w_cnt);
          out.push_back({yb, kLocalBase + ar.y_at0 + u * ar.y_slot_stride + g * panel_y_stride + (uint32_t)r * y_words, 0});
          out.push_back({yb + 4, bd_w1(1, ulb * y_words), 0});
          out.push_back({yb + 12, lb > 1 ? half_out : 1u, 0});
          out.push_back({yb + 16, lb > 1 ? ROWS * y_words : 1u, 0});
          out.push_back({yb + 36, lb > 1 ? (((uint32_t)L_BLOCK << 19) | (half_out << 5)) : 0u, 0});
          out.push_back({yb + 40, next_bits(next_after_y) | (lb > 1 ? (ulb << 14) : 0u), 0});
        }
      }
      if (!pool_x) {
        // BD 15: Phase-0 X_PACK loopback -> runs ulb times (repeat = ulb-1), releasing x_gate[r] (+1 each -> +ulb), then BD 0 starts Phase 1/2.
        const uint32_t p0b = mt_s2mm_bd(MT_S2MM_WY0 + r, 15);
        out.push_back({p0b, kLocalBase + X_AT + (uint32_t)r * blk_pitch, 0});
        out.push_back({p0b + 4, bd_w1(0, kc_total * QX_WORDS), 0});
        out.push_back({p0b + 8, 1u << 11, kRelMask});
        out.push_back({p0b + 24, ROWS * blk_pitch, 0});
        out.push_back({p0b + 28, 0, 0});
        out.push_back({p0b + 40, ulb - 1u, 0});
        out.push_back({mt_s2mm_ctrl(MT_S2MM_WY0 + r) + 4, ((ulb - 1u) << 16) | 15u, 0});
        out.push_back({mt_s2mm_ctrl(MT_S2MM_WY0 + r) + 4, 0u, 0});
      }
    });
  group(mt_mm2s_ctrl(MT_MM2S_W), 0, [&] {
    for (int r = 0; r < ROWS; ++r) {
      out.push_back({mt_mm2s_bd(MT_MM2S_W, r), kLocalBase + ar.w_at + sd[r].first, 0});
      out.push_back({mt_mm2s_bd(MT_MM2S_W, r) + 4, bd_w1(1, sd[r].second), 0});
    }
  });
  for (int r = 0; r < ROWS; ++r)
    group(mt_mm2s_ctrl(mx[r]), -1, [&] {
      if (!pool_x) {
        // BD 9: Phase-0 raw Q8_1 read for core r's lb blocks (no lock wait, no next BD).
        const uint32_t bd9 = mt_mm2s_bd(mx[r], 9);
        out.push_back({bd9, kLocalBase + X_AT + (uint32_t)r * blk_pitch, 0});
        out.push_back({bd9 + 4, bd_w1(0, kc_total * QX_WORDS), 0});
        out.push_back({bd9 + 24, ROWS * blk_pitch, 0});
        out.push_back({bd9 + 28, 0, 0});
        out.push_back({bd9 + 40, ulb - 1u, 0});
      }
      const int total_xbds = (int)k_subs * lb;
      for (uint32_t sub = 0; sub < k_subs; ++sub) {
        const uint32_t sub_off = sub * kc_sub * QX_WORDS;
        for (int t = 0; t < lb; ++t) {
          const int idx = (int)sub * lb + t;
          const int s = (t + s0) % lb;
          const uint32_t b = (uint32_t)s * ROWS + (uint32_t)r;
          const uint32_t bd = mt_mm2s_bd(mx[r], 1 + idx);
          if (pool_x) {
            const int owner = b < b0 ? 0 : (b < b1 ? 1 : 2);
            const uint32_t slot = b < b0 ? b : (b < b1 ? b - b0 : b - b1);
            out.push_back({bd, mt_base(c, owner) + X_AT + slot * blk_pitch + sub_off, 0});
          } else {
            out.push_back({bd, kLocalBase + X_AT + b * blk_pitch + sub_off, 0});
          }
          out.push_back({bd + 4, bd_w1(idx == 0 ? ulb : 0u, kc_sub * QX_WORDS), 0});
          if (idx == 0) out.push_back({bd + 8, ulb << 11, kRelMask});
          out.push_back({bd + 40, idx + 1 < total_xbds ? next_bits((uint32_t)(2 + idx)) : 0u, 0});
        }
      }
    });
  group(mt_mm2s_ctrl(MT_MM2S_Y), s0 > 0 ? 2 : 0, [&] {
    if (s0 == 0) {
      for (uint32_t u = 0; u < u_slots; ++u) {
        const uint32_t bd = mt_mm2s_bd(MT_MM2S_Y, (int)u);
        out.push_back({bd, kLocalBase + ar.y_at0 + u * ar.y_slot_stride, 0});
        out.push_back({bd + 4, bd_w1(ROWS * uG, g_rows * uG * half_out), 0});
        out.push_back({bd + 8, (ROWS * uG) << 11, kRelMask});
        out.push_back({bd + 12, G > 1 ? panel_y_stride : 0u, 0});
        out.push_back({bd + 16, G > 1 ? half_out : 0u, 0});
        out.push_back({bd + 36, G > 1 ? ((uG << 19) | (half_out << 5)) : 0u, 0});
        out.push_back({bd + 40, next_bits(u_slots == 1 ? 0u : 1u - u), 0});
      }
    } else {
      const uint32_t rows_a = (uint32_t)(s0 * GROUP_ROWS_MIN), rows_b = g_rows - rows_a;
      for (uint32_t u = 0; u < u_slots; ++u) {
        const uint32_t bda = mt_mm2s_bd(MT_MM2S_Y, (int)(2 + 2 * u));
        const uint32_t bdb = mt_mm2s_bd(MT_MM2S_Y, (int)(3 + 2 * u));
        out.push_back({bda, kLocalBase + ar.y_at0 + u * ar.y_slot_stride + rows_b * half_out, 0});
        out.push_back({bda + 4, bd_w1(ROWS * uG, rows_a * uG * half_out), 0});
        out.push_back({bda + 12, G > 1 ? panel_y_stride : 0u, 0});
        out.push_back({bda + 16, G > 1 ? half_out : 0u, 0});
        out.push_back({bda + 36, G > 1 ? ((uG << 19) | (half_out << 5)) : 0u, 0});
        out.push_back({bda + 40, next_bits(3 + 2 * u), 0});
        out.push_back({bdb, kLocalBase + ar.y_at0 + u * ar.y_slot_stride, 0});
        out.push_back({bdb + 4, bd_w1(0, rows_b * uG * half_out), 0});
        out.push_back({bdb + 8, (ROWS * uG) << 11, kRelMask});
        out.push_back({bdb + 12, G > 1 ? panel_y_stride : 0u, 0});
        out.push_back({bdb + 16, G > 1 ? half_out : 0u, 0});
        out.push_back({bdb + 36, G > 1 ? ((uG << 19) | (half_out << 5)) : 0u, 0});
        out.push_back({bdb + 40, next_bits(u_slots == 1 ? 2u : (u == 0 ? 4u : 2u)), 0});
      }
    }
  });
  return out;
}

inline uint32_t rtp_word(int k, int lb, bool glu, int r, bool ybf = false) {
  const SubSplit sp = sub_split(k);
  return (uint32_t)fills(sp.kc_sub)[r].count | (uint32_t)lb << RTP_LB_SHIFT | (uint32_t)glu << RTP_GLU_SHIFT |
         (uint32_t)sp.kc_sub << RTP_KC_SHIFT | (uint32_t)sp.k_subs << RTP_KSUBS_SHIFT | (uint32_t)ybf << RTP_YBF_SHIFT;
}

inline void sequence(npu_utils::npu_sequence &seq, int k, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16 = false,
                     int x_stride = 0, int y_stride = 0) {
  if (y_bf16 && glu) throw std::invalid_argument("dqmm_q8s: a bf16 y has no GLU");
  check(k, L, N, glu, y_bf16);
  const SubSplit sp = sub_split(k);
  const Mode md = choose_mode(k, L, N, glu, y_bf16);
  const bool pool_x = md.pool_x;
  const int lb = md.lb, g_rows = lb * GROUP_ROWS_MIN, sub_p = sub_panels(glu, y_bf16), uc = unit_cols(glu, y_bf16);
  const int units = N / uc, kc = k / K_CHUNK, G = md.G;
  const uint32_t u_slots = (uint32_t)md.u_slots;
  const int need = (L + GROUP_ROWS_MIN - 1) / GROUP_ROWS_MIN, groups = (need + lb - 1) / lb;
  const uint32_t x_row = x_row_words(k), half_out = unit_out_words(glu, y_bf16);
  const uint32_t y_row = (uint32_t)units * half_out;
  const uint32_t xs = x_stride ? (uint32_t)x_stride : x_row, ys = y_stride ? (uint32_t)y_stride : y_row;
  const uint32_t cw = CHUNK_WORDS, dup = sp.kc_sub < ROWS ? (uint32_t)(ROWS / sp.kc_sub) : 1u;
  const bool alias = ys * 4 % 1024 == 0;
  if (xs < x_row || ys < y_row || xs >= (1u << 22) || ys >= (1u << 22))
    throw std::invalid_argument(std::format("dqmm_q8s: x_stride {} / y_stride {} words out of [row_words, 2^22)", xs, ys));
  const int n_sp = units / G;
  auto sp_cnt = [&](int c) { return c < n_sp ? (n_sp - 1 - c) / COLS + 1 : 0; };
  const char *lock_names[7] = {MT_QFREE_NAME, MT_QREADY_NAME, MT_WFREE_NAME, MT_WREADY_NAME,
                               MT_YFREE_NAME, MT_YREADY_NAME, MT_XGATE_NAME};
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
      if (op.mask >= kLockQFree && op.mask <= kLockXGate)
        seq.set_lock_value(std::format("{}_{}_{}", lock_names[op.mask - kLockQFree], c, op.offset), op.value);
      else if (op.mask && op.mask != 2)
        seq.npu_maskwrite32(c, kMemRow, op.offset, op.value, op.mask);
    if (!starts.empty()) seq.npu_write32_chain(starts);
  };
  auto core_ops = [&](int c, uint32_t n_units) {
    std::vector<npu_utils::uc_write32> rtp;
    for (int r = 0; r < ROWS; ++r) {
      const std::string buf = std::format("{}_{}_{}", RTP_BUF_NAME, c, r);
      rtp.push_back({seq.buffer_addr(buf, RTP_IDX_PARAMS), rtp_word(k, lb, glu, r, y_bf16)});
      rtp.push_back({seq.buffer_addr(buf, RTP_IDX_UNITS), n_units * (uint32_t)groups});
      rtp.push_back({seq.buffer_addr(buf, RTP_IDX_GUNITS), pool_x ? 0u : n_units});
    }
    seq.npu_write32_chain(rtp);
    for (int r = 0; r < ROWS; ++r) seq.lock_release(std::format("{}_{}_{}", GO_LOCK_NAME, c, r), 1);
  };
  for (int c = 0; c < COLS; ++c)
    mem_ops(c, mem_x_writes(c, k, lb, G, half_out, pool_x || sp_cnt(c) == 0, u_slots));
  for (int c = 0; c < COLS; ++c) {
    if (!sp_cnt(c)) continue;
    mem_ops(c, mem_rest_writes(c, k, lb, G, glu, y_bf16, pool_x, u_slots));
    core_ops(c, (uint32_t)(sp_cnt(c) * G));
  }
  const uint32_t total_blks = (uint32_t)(lb * ROWS);
  const uint32_t b_cnt[COLS] = {(total_blks + 2) / 3, (total_blks + 1) / 3, total_blks / 3};
  const uint32_t b_off[COLS] = {0, b_cnt[0], b_cnt[0] + b_cnt[1]};
  const uint32_t uG = (uint32_t)G, uSub = (uint32_t)sub_p;
  const int mx_ch[ROWS] = {MT_MM2S_X0, MT_MM2S_X1, MT_MM2S_X2, MT_MM2S_X3};
  for (int g = 0; g < groups; ++g) {
    const uint32_t bd_x = (uint32_t)(g % BD_GROUPS);
    const uint32_t bd_wy = 16u + (uint32_t)(g % BD_GROUPS) * 4u;
    for (int c = 0; c < COLS; ++c)
      if (g > 0 && sp_cnt(c) > 0) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    {
      std_ops::BdBatch bx(seq);
      for (int sc = 0; sc < COLS; ++sc) {
        if (!b_cnt[sc]) continue;
        const uint32_t c_rows = b_cnt[sc] * L_BLOCK;
        const uint32_t at = ((uint32_t)g * (uint32_t)g_rows + b_off[sc] * L_BLOCK) * xs;
        if (xs == x_row)
          bx.linear({sc, dma_dir::mm2s, SHIM_X}, bd_x, Dtype::word, x, at, c_rows * x_row, true);
        else
          bx.copy({sc, dma_dir::mm2s, SHIM_X}, bd_x, Dtype::word, x, at, {1, 1, c_rows, x_row}, {0, 0, xs, 1}, true);
      }
      bx.emit();
    }
    for (int sc = 0; sc < COLS; ++sc)
      if (b_cnt[sc]) seq.npu_dma_wait({sc, dma_dir::mm2s, SHIM_X});
    if (!pool_x && g > 0) {
      // Re-arm MT_S2MM_WY0+r at BD 15 (repeat ulb-1) then BD 0, and MT_MM2S_Y at BD 0 (u=0 lockstep) for group g.
      const uint32_t ulb = (uint32_t)lb;
      std::vector<npu_utils::uc_write32> rst_set, rst_clr, rst_go;
      for (int c = 0; c < COLS; ++c) {
        if (!sp_cnt(c)) continue;
        for (int r = 0; r < ROWS; ++r) {
          const uint32_t ctrl = mt_s2mm_ctrl(MT_S2MM_WY0 + r);
          rst_set.push_back({seq.tile_addr(c, kMemRow, ctrl), 2});
          rst_clr.push_back({seq.tile_addr(c, kMemRow, ctrl), 0});
          rst_go.push_back({seq.tile_addr(c, kMemRow, ctrl + 4), ((ulb - 1u) << 16) | 15u});
          rst_go.push_back({seq.tile_addr(c, kMemRow, ctrl + 4), 0u});
        }
        const uint32_t yctrl = mt_mm2s_ctrl(MT_MM2S_Y);
        rst_set.push_back({seq.tile_addr(c, kMemRow, yctrl), 2});
        rst_clr.push_back({seq.tile_addr(c, kMemRow, yctrl), 0});
        rst_go.push_back({seq.tile_addr(c, kMemRow, yctrl + 4), 0u});
      }
      seq.npu_write32_chain(rst_set);
      seq.npu_write32_chain(rst_clr);
      for (int c = 0; c < COLS; ++c) {
        if (!sp_cnt(c)) continue;
        for (int r = 0; r < ROWS; ++r) {
          seq.set_lock_value(std::format("{}_{}_{}", MT_WFREE_NAME, c, r), ulb);
          seq.set_lock_value(std::format("{}_{}_{}", MT_WREADY_NAME, c, r), 0);
          seq.set_lock_value(std::format("{}_{}_{}", MT_XGATE_NAME, c, r), 0);
        }
        for (uint32_t u = 0; u < u_slots; ++u) {
          seq.set_lock_value(std::format("{}_{}_{}", MT_YFREE_NAME, c, u), ROWS * uG);
          seq.set_lock_value(std::format("{}_{}_{}", MT_YREADY_NAME, c, u), 0);
        }
      }
      seq.npu_write32_chain(rst_go);
    }
    if (!pool_x) {
      const uint32_t ulb = (uint32_t)lb;
      std::vector<npu_utils::uc_write32> p0_starts;
      for (int c = 0; c < COLS; ++c) {
        if (!sp_cnt(c)) continue;
        for (int r = 0; r < ROWS; ++r)
          p0_starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(mx_ch[r]) + 4), ((ulb - 1u) << 16) | 9u});
      }
      if (!p0_starts.empty()) seq.npu_write32_chain(p0_starts);
    }
    {
      std::vector<npu_utils::uc_write32> x_starts;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n_w_panels = (uint32_t)(sp_cnt(c) * G) * uSub;
        if (!n_w_panels) continue;
        for (int r = 0; r < ROWS; ++r)
          x_starts.push_back({seq.tile_addr(c, kMemRow, mt_mm2s_ctrl(mx_ch[r]) + 4), ((n_w_panels - 1u) << 16) | 1u});
      }
      if (!x_starts.empty()) seq.npu_write32_chain(x_starts);
    }
    std_ops::BdBatch byw(seq);
    for (int c = 0; c < COLS; ++c) {
      const uint32_t sp0 = (uint32_t)c, n = (uint32_t)sp_cnt(c), sp_w = COLS * uG * uSub * (uint32_t)kc * cw;
      if (!n) continue;
      uint32_t rot = 0, best = 4096;
      for (uint32_t i = 0; alias && G < 4 && i < n; ++i) {
        const uint32_t off = ((i * COLS + sp0) * uG * half_out * 4) % 1024, want = sp0 * 1024 / COLS;
        const uint32_t d = std::min((off - want) & 1023, (want - off) & 1023);
        if (d < best) best = d, rot = i;
      }
      for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t m = part ? rot : n - rot, s0 = sp0 + (part ? 0 : rot) * COLS;
        if (!m) continue;
        if (dup > 1)
          byw.copy({c, dma_dir::mm2s, SHIM_W}, bd_wy + 2 * part, Dtype::word, w, s0 * uG * uSub * (uint32_t)kc * cw,
                   {m, uG * uSub * (uint32_t)kc, dup, cw}, {sp_w, cw, 0, 1});
        else
          byw.copy({c, dma_dir::mm2s, SHIM_W}, bd_wy + 2 * part, Dtype::word, w, s0 * uG * uSub * (uint32_t)kc * cw,
                   {1, m, uG * uSub * (uint32_t)kc, cw}, {0, sp_w, cw, 1});
        byw.copy({c, dma_dir::s2mm, SHIM_Y}, bd_wy + 1 + 2 * part, Dtype::word, y,
                 (uint32_t)g * (uint32_t)g_rows * ys + s0 * uG * half_out, {1, m, (uint32_t)g_rows, uG * half_out},
                 {0, COLS * uG * half_out, ys, 1}, part == 1 || !rot);
      }
    }
    byw.emit();
  }
  for (int c = 0; c < COLS; ++c)
    if (sp_cnt(c) > 0) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16 = false)
      : npu_metadata(std::string(PKG_NAME) + "/" + PROGRAM, seq_gen), K(K), L(L), N(N), glu(glu), y_bf16(y_bf16),
        x(x), w(w), y(y) {
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_q8s: a bf16 y has no GLU");
    check(K, L, N, glu, y_bf16);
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

} // namespace dqmm_q8s

namespace dqmm_q8_1 {

namespace X = dqmm_q8;
namespace S = dqmm_q8s;

inline constexpr double kQ8Fixed = 24.0, kQ8Panel = 0.90, kQ8Glu = 0.35;

inline double cost_q8_us(int k, int L, int N, bool glu, bool k_parts = false, bool y_bf16 = false) {
  const X::Shape s = X::shape(k, L, glu, k_parts);
  const int kc = s.k_chunks(), blocks = X::linear_rows(k, L, glu, k_parts) / s.l_block();
  const int sub_p = X::sub_panels(glu, y_bf16), cg = X::col_groups(N, glu, y_bf16);
  const int rounds = N / X::round_cols(N, glu, y_bf16);
  const int r = (int)X::pick_replays(s, blocks, rounds, cg);
  const int total_items = blocks * ((rounds + r - 1) / r);
  const int col_items = (total_items + X::COLS - 1) / X::COLS;
  const int P = col_items * r * sub_p;
  const double x_bytes = (double)s.l_block() * (double)X::x_row_words(k) * 4.0 * (s.parts() > 1 ? (double)(r * sub_p) : 1.0);
  const double w_bytes = (double)r * (double)cg * (double)sub_p * (double)kc * (double)X::CHUNK_BYTES;
  const double y_bytes = (double)r * (double)cg * (double)s.l_block() * (double)X::unit_out_words(glu, y_bf16) * 4.0;
  const double ddr_us = (double)total_items * std::max(x_bytes / 68000.0, (w_bytes + y_bytes) / 68000.0);
  const double q8_chunk = 1.0 + 3.1 * (double)X::INT8_NG;
  const double q8_tile = 0.80 + 0.65 * (double)X::INT8_NG;
  const double tile_us = (cg == 4) ? q8_tile : (cg == 2 ? q8_tile * 0.60 : q8_tile * 0.45);
  const double comp_us = P * (kQ8Panel + kc * (q8_chunk + tile_us)) + (glu ? col_items * r * kQ8Glu : 0.0);
  return kQ8Fixed + std::max(ddr_us, comp_us) + 0.35 * total_items;
}

inline double cost_q8s_us(int k, int L, int N, bool glu, bool y_bf16 = false) {
  return S::choose_mode(k, L, N, glu, y_bf16).cost_us;
}

struct Plan {
  bool stream;
  bool k_parts;
  const char *app;
  double cost_us = 0;
};

inline Plan plan(int k, int L, int N, bool glu, bool resident = false, bool y_bf16 = false) {
  if (L <= 0 || N <= 0) throw std::invalid_argument(std::format("dqmm_q8_1: L {} and N {} > 0", L, N));
  const bool kp = k > X::X_K || (k % X::K_PAD != 0);
  if (kp && resident) throw std::invalid_argument(std::format("dqmm_q8_1: K {} above X_K {}: no resident image", k, (int)X::X_K));
  const int uc = X::unit_cols(glu, y_bf16);
  bool q8_ok = (N >= uc) && (N % uc == 0) && (!y_bf16 || N % (X::ROWS * uc) == 0);
  if (q8_ok) X::shape(k, L, glu, kp);
  bool s_ok = S::sub_split(k).k_subs > 0 && N % S::unit_cols(glu, y_bf16) == 0;
  if (s_ok) try { S::check(k, L, N, glu, y_bf16); } catch (const std::invalid_argument &) { s_ok = false; }
  if (!q8_ok && !s_ok)
    throw std::invalid_argument(std::format("dqmm_q8_1: no image for K {} N {} (N a multiple of {})", k, N, uc));
  const double cs = s_ok ? cost_q8s_us(k, L, N, glu, y_bf16) : 0, cm = q8_ok ? cost_q8_us(k, L, N, glu, kp, y_bf16) : 0;
  if (s_ok && (!q8_ok || cs < cm)) return {true, false, S::PROGRAM, cs};
  return {false, kp, X::PROGRAM, cm};
}

inline int linear_rows(int k, int L, int N, bool glu, bool y_bf16 = false) {
  const Plan p = plan(k, L, N, glu, false, y_bf16);
  return p.stream ? S::linear_rows(k, L, glu, y_bf16) : X::linear_rows(k, L, glu, p.k_parts);
}

struct linear_metadata : npu_utils::npu_metadata {
  linear_metadata(int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool resident = false, bool y_bf16 = false,
                  int x_stride = 0, int y_stride = 0)
      : linear_metadata(plan(K, L, N, glu, resident, y_bf16), K, L, N, glu, x, w, y, y_bf16, x_stride, y_stride) {}
  int K, L, N;
  bool glu, stream, k_parts, y_bf16;
  int x_stride, y_stride;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const linear_metadata &op = npu_utils::metadata_cast<linear_metadata>(meta);
    if (op.stream) S::sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.y_bf16, op.x_stride, op.y_stride);
    else X::sequence(seq, op.K, op.L, op.N, op.glu, op.x, op.w, op.y, op.k_parts, 0, op.y_bf16, op.x_stride, op.y_stride);
  }

private:
  linear_metadata(const Plan &p, int K, int L, int N, bool glu, Bind x, Bind w, Bind y, bool y_bf16, int x_stride, int y_stride)
      : npu_metadata(std::string(X::PKG_NAME) + "/" + p.app, seq_gen), K(K), L(L), N(N), glu(glu), stream(p.stream),
        k_parts(p.k_parts), y_bf16(y_bf16), x_stride(x_stride), y_stride(y_stride), x(x), w(w), y(y) {
    if (y_bf16 && glu) throw std::invalid_argument("dqmm_q8_1: a bf16 y has no GLU");
    rerun = true;
  }
};

inline X::Shape job_shape(int k, bool glu, int job_rows) {
  if (job_rows != 64 && job_rows != 32)
    throw std::invalid_argument(std::format("dqmm_q8_1: jobs of 64 or 32 rows, not {}", job_rows));
  if (k > X::X_K) throw std::invalid_argument(std::format("dqmm_q8_1: jobs: K {} above X_K {}", k, (int)X::X_K));
  X::Shape s = X::shape(k, X::M, glu);
  s.job_rows = job_rows;
  return s;
}

inline void jobs(npu_utils::npu_sequence &seq, const X::Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y) {
  if (n_jobs <= 0) throw std::invalid_argument(std::format("dqmm_q8_1::jobs: n_jobs {}: at least one job", n_jobs));
  if (s.job_rows != 64 && s.job_rows != 32) throw std::invalid_argument("dqmm_q8_1::jobs: jobs of 64 or 32 rows (job_shape)");
  X::sequence(seq, s.k, n_jobs * s.job_rows, N, s.glu, x, w, y, false, s.job_rows);
}

struct jobs_metadata : npu_utils::npu_metadata {
  jobs_metadata(const X::Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string(X::PKG_NAME) + "/" + X::PROGRAM, seq_gen), s(s), n_jobs(n_jobs), N(N), x(x), w(w), y(y) {
    if (n_jobs <= 0) throw std::invalid_argument(std::format("dqmm_q8_1::jobs: n_jobs {}: at least one job", n_jobs));
    if (s.job_rows != 64 && s.job_rows != 32) throw std::invalid_argument("dqmm_q8_1::jobs: jobs of 64 or 32 rows (job_shape)");
    X::check_n(N, s.glu, false, s.job_rows);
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

} // namespace dqmm_q8_1
