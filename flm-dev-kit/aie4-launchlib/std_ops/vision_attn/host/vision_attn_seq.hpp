//===- vision_attn_seq.hpp - the runtime sequence of vision_attn -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// out = softmax(q k^T / sqrt(HEAD_DIM)) v for one image of S tokens and HEADS heads: the program
// vision_attn/vision_attn_row (iron/vision_attn_row_design.py). The old program `vision_attn` (a unit = 64 q rows
// against all key blocks) is in git history (01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/vision_attn).
// The numbers are in vision_attn_row_params.hpp.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "seq_common.hpp"
#include "vision_attn_row_params.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <stdexcept>
#include <vector>


// Program vision_attn/vision_attn_row (vision_attn/iron/vision_attn_row_design.py): the same op, row form.
// A call is for S tokens in R = padded_rows(S) rows. It streams key_blocks(S) blocks of BLK keys (no padding blocks).
//
//   q    [HEADS][R / QROWS q items][QK_STEPS][QROWS][32] bf16 (pack_block)
//   kv   [HEADS][key_blocks(S) blocks, in passes: K images, V^T images] bf16 (pack_block)
//   out  [R][o_row] bf16: head h at columns HEAD_DIM h .. (the rows S .. R - 1 are written: finite values)
//
// A round = GROUP_ROWS q rows of a head (one unit on each core of a column). The HEADS x R / GROUP_ROWS rounds, in head
// order, are split over the columns in COLS runs of the same length (col_begin); column c is on uC 2 c.
namespace vision_attn_row {

using npu_utils::dma_dir;

/// fp32 to bf16 bits, round to nearest even.
constexpr uint16_t bf16_bits(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

inline int padded_rows(int S) { return (S + GROUP_ROWS - 1) / GROUP_ROWS * GROUP_ROWS; }
/// Key blocks of a call of S tokens: S / BLK rounded up, 2 or more (a pass has 2 or more blocks).
inline int key_blocks(int S) { return std::max(2, (S + BLK - 1) / BLK); }
/// Blocks of the next pass when `rem` blocks are left: PASS; PASS + 1 left: PASS - 1, then 2 (the kernel has this rule).
inline int pass_blocks(int rem) { return rem == PASS + 1 ? PASS - 1 : std::min(rem, (int)PASS); }
/// Column c runs the rounds col_begin(c, rounds) .. col_begin(c + 1, rounds) - 1 (round index = head x rounds + round
/// of the head). Column 0 has work for any size (the uC split needs it).
inline uint32_t col_begin(int c, uint32_t rounds) { return (HEADS * rounds * c + COLS - 1) / COLS; }
inline size_t q_bytes(int R) { return (size_t)HEADS * (R / QROWS) * Q_WORDS * 4; }
inline size_t kv_bytes(int S) { return (size_t)HEADS * key_blocks(S) * BLOCK_WORDS * 4; }

/// No limit on S or R here: R is S padded to a multiple of GROUP_ROWS. The limits are shim BD fields (sequence()).
inline void check(int S, int R) {
  if (S <= 0 || S > R || R % GROUP_ROWS)
    throw std::invalid_argument(std::format("vision_attn_row: S {} in R {} rows (R a multiple of {}, R >= S)", S, R, GROUP_ROWS));
  // the key block count is a raw 16-bit word of the q item (Q_IDX_BLOCKS); the BD base offset below ends the range first
  if (key_blocks(S) > 65535)
    throw std::invalid_argument(std::format("vision_attn_row: S {}: the key block count is a 16-bit field of the q item", S));
}

/// The shim BD fields that depend on R or S (launch library: shimbd.hpp, rt.hpp). A BD field that is too small for
/// a call is a clear error, not a wrap.
/// - The repeat count of the K / V BD (12 bit: 4096 runs) is the rounds of a head on a column (KV_REPEAT_MAX): R <=
///   4096 x GROUP_ROWS = 1,048,576 rows. The D2 size of an out BD (12 bit, 4095) is the rounds of an out piece
///   (pieces of at most BD_ROUNDS_MAX rounds): no limit on R.
/// - BD_BASE_MAX: the base address of a BD is a 32-bit byte offset into its buffer (4 GiB). The K / V BD of the last
///   head starts at (HEADS - 1) x key_blocks(S) x BLOCK_WORDS x 4 B (28672 B a key block and head: S <= 638,976 with 16
///   heads), so this field ends the range first (the K / V repeat limit is 2496 rounds there: it cannot be reached).
/// - The out BD stride D2 (GROUP_ROWS o_row / 2 words, 22 bit) does not depend on R.
/// - The uC wait for a token: the firmware stops a uC that waits longer than about 0.36 to 0.4 s (S 38016, a 358 ms
///   call with ONE wait at its end, ran; S 39424 and more did not: ERT_CMD_STATE_TIMEOUT, CTRL_HANG at `wait_tcts`).
///   So each out BD is a piece of at most piece_rounds(S) rounds with its own token, and the uC waits for a token
///   each time: a wait is a piece, about WAIT_BLOCK_ROUNDS key blocks x 0.76 us = 100 ms (a round of a column takes
///   about key_blocks x 0.76 us: 113 GB/s of K / V over 3 columns, or 930 core cycles a block).
inline constexpr uint32_t BD_ROUNDS_MAX = 4095, KV_REPEAT_MAX = 4096, WAIT_BLOCK_ROUNDS = 131072;
inline constexpr uint64_t BD_BASE_MAX = 1ull << 32;
/// Rounds of an out piece (the span between two tokens): at least 1.
inline uint32_t piece_rounds(int S) { return std::clamp<uint32_t>(WAIT_BLOCK_ROUNDS / key_blocks(S), 1, BD_ROUNDS_MAX); }
inline void check_base(const char *bd, int S, int R, const Bind &buffer, uint64_t byte_offset) {
  if (buffer.byte_offset + byte_offset >= BD_BASE_MAX)
    throw std::invalid_argument(std::format(
        "vision_attn_row: S {} R {}: the {} BD starts at byte {} of its buffer; the shim BD base offset is a 32-bit field "
        "(4 GiB). Use a smaller call",
        S, R, bd, buffer.byte_offset + byte_offset));
}

/// Head h, block b of an image of S tokens: the q item b (rows QROWS b ..) and, if b < key_blocks(S), the K and V^T
/// images of the keys BLK b .. The arguments of pack_block are the engine's: the qkv rows and the columns of q, k and v.
/// q item: [QK_STEPS][QROWS][32]: d 0 .. HEAD_DIM - 1, 1 at MASK_D, BIAS0 at BIAS_D, - (the score of the row and key
/// 0) at MREF_D; row 0 of the last step: the key block count at lane 31, the valid flag at lane 30. K images [QK_STEPS][BLK keys][32 d]: MASKED at MASK_D of a key >= S, 1 at BIAS_D
/// and MREF_D. V^T images [TILES][block of the pass][2 key halves][64 d][32 keys]; lane L_LANE of the last tile is 1.
inline void pack_block(int S, int R, int h, int b, const uint16_t *qkv, size_t stride, int q_col, int k_col, int v_col,
                       const float *cs, const float *sn, uint8_t *q_buf, uint8_t *kv_buf) {
  constexpr uint16_t one = bf16_bits(1.0f), masked = bf16_bits(MASKED);
  check(S, R);
  if (h < 0 || h >= HEADS || b < 0 || b >= R / QROWS)
    throw std::invalid_argument(std::format("vision_attn_row pack_block: head {} block {}", h, b));
  const int items = R / QROWS, blocks = key_blocks(S);
  auto rope = [&](const uint16_t *x, int t, uint16_t *o) {
    if (!cs) {
      std::memcpy(o, x, HEAD_DIM * 2);
      return;
    }
    const float *c = cs + (size_t)t * (HEAD_DIM / 2), *s = sn + (size_t)t * (HEAD_DIM / 2);
    for (int d = 0; d < HEAD_DIM / 2; d++) {
      const float x1 = std::bit_cast<float>((uint32_t)x[d] << 16);
      const float x2 = std::bit_cast<float>((uint32_t)x[d + HEAD_DIM / 2] << 16);
      o[d] = bf16_bits(x1 * c[d] - x2 * s[d]);
      o[d + HEAD_DIM / 2] = bf16_bits(x2 * c[d] + x1 * s[d]);
    }
  };
  uint16_t row[DQ];
  uint16_t *q = (uint16_t *)(q_buf + ((size_t)h * items + b) * Q_WORDS * 4);
  // The reference of a q row = its score of key 0 (token 0 is in every call): the kernel computes
  // P = 2^(scale (score - reference) - P_SHIFT). It goes into the q row (- reference at MREF_D, BIAS0 at BIAS_D).
  auto bf = [](uint16_t x) { return std::bit_cast<float>((uint32_t)x << 16); };
  float k0[HEAD_DIM];
  rope(qkv + k_col + HEAD_DIM * h, 0, row);
  for (int d = 0; d < HEAD_DIM; d++)
    k0[d] = bf(row[d]);
  for (int r = 0; r < QROWS; r++) {
    const int t = b * QROWS + r;
    std::memset(row, 0, sizeof(row));
    float ref[4] = {0, 0, 0, 0}; // 4 sums: the adds do not wait for each other
    if (t < S) {
      rope(qkv + (size_t)t * stride + q_col + HEAD_DIM * h, t, row);
      for (int d = 0; d < HEAD_DIM; d++)
        ref[d & 3] += bf(row[d]) * k0[d];
    }
    row[MASK_D] = one;
    row[BIAS_D] = bf16_bits(BIAS0);
    row[MREF_D] = bf16_bits(-((ref[0] + ref[1]) + (ref[2] + ref[3])));
    for (int j = 0; j < QK_STEPS; j++)
      std::memcpy(q + (j * QROWS + r) * 32, row + 32 * j, 64);
  }
  q[Q_IDX_BLOCKS] = (uint16_t)blocks;
  q[Q_IDX_VALID] = b * QROWS < S;
  if (b >= blocks)
    return;
  // the pass of the block: [K images of its nb blocks][V^T images: tile, block, half]
  int b0 = 0, nb = pass_blocks(blocks);
  while (b >= b0 + nb) {
    b0 += nb;
    nb = pass_blocks(blocks - b0);
  }
  const int i = b - b0;
  uint16_t *pass = (uint16_t *)(kv_buf + ((size_t)h * blocks + b0) * BLOCK_WORDS * 4);
  uint16_t *K = pass + (size_t)i * BLOCK_K_WORDS * 2, *V = pass + (size_t)nb * BLOCK_K_WORDS * 2;
  for (int n = 0; n < BLK; n++) {
    const int t = b * BLK + n;
    std::memset(row, 0, sizeof(row));
    if (t < S)
      rope(qkv + (size_t)t * stride + k_col + HEAD_DIM * h, t, row);
    else
      row[MASK_D] = masked;
    row[BIAS_D] = row[MREF_D] = one;
    for (int j = 0; j < QK_STEPS; j++)
      std::memcpy(K + (j * BLK + n) * 32, row + 32 * j, 64);
  }
  for (int tile = 0; tile < TILES; tile++)
    for (int kh = 0; kh < 2; kh++) {
      uint16_t *img = V + ((size_t)(tile * nb + i) * 2 + kh) * IMG_WORDS * 2;
      std::memset(img, 0, IMG_WORDS * 4);
      for (int kk = 0; kk < 32; kk++) {
        const int t = b * BLK + kh * 32 + kk;
        if (t >= S)
          continue;
        const uint16_t *vr = qkv + (size_t)t * stride + v_col + HEAD_DIM * h;
        for (int d = 64 * tile; d < std::min((int)HEAD_DIM, 64 * tile + 64); d++)
          img[(d - 64 * tile) * 32 + kk] = vr[d];
        if (tile == TILES - 1)
          img[L_LANE * 32 + kk] = one;
      }
    }
}

/// The attention of one image of S tokens packed for R rows (pack_block, all heads, all R / QROWS blocks). o_row: the
/// row stride of out in bf16. Per column: one q BD, for each head with rounds on the column (at most COL_SEGS) one
/// K / V^T BD (it runs once a round), and the out in pieces of at most piece_rounds(S) rounds of one head, one BD
/// and one token each. The out BDs are a ring of COL_SEGS BDs: before the uC writes a BD again, it waits for the
/// token of the piece that used it last. The q and K / V BDs are pushed first. Each wait is a piece: it is at most
/// about 100 ms (the uC is stopped by the firmware after about 0.36 s in one wait). `piece_override` > 0: the rounds of
/// a piece (the test uses small pieces to run the ring at small S); 0: piece_rounds(S).
inline void sequence(npu_utils::npu_sequence &seq, int S, int R, Bind q, Bind kv, Bind out, int o_row,
                     int piece_override = 0) {
  check(S, R);
  // D2 step of the out BD (GROUP_ROWS o_row / 2 words) is a 22 bit field
  if (o_row % 2 || o_row < HEADS * HEAD_DIM || GROUP_ROWS * (o_row / 2) >= (1 << 22))
    throw std::invalid_argument(std::format("vision_attn_row: o_row {} an even number from {} to {}", o_row,
                                            HEADS * HEAD_DIM, 2 * ((1 << 22) / GROUP_ROWS) - 2));
  const uint32_t rounds = R / GROUP_ROWS, items = R / QROWS, head_words = (uint32_t)key_blocks(S) * BLOCK_WORDS;
  if (rounds > KV_REPEAT_MAX)
    throw std::invalid_argument(std::format(
        "vision_attn_row: R {} is {} rounds of a head: the repeat count of the K / V BD is a 12 bit field (at most {} "
        "rounds, {} rows)",
        R, rounds, KV_REPEAT_MAX, KV_REPEAT_MAX * GROUP_ROWS));
  const uint32_t piece = piece_override > 0 ? std::min<uint32_t>(piece_override, BD_ROUNDS_MAX) : piece_rounds(S);
  const uint32_t ring = COL_SEGS;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0. First the q and K / V BDs
  // of all columns, then the out pieces of the columns in turns (a ring wait of one column does not stop the others).
  (void)items;
  struct Piece {
    uint32_t h, g, n;
  };
  std::vector<std::vector<Piece>> pieces(COLS); // out BDs (tokens) of each column
  std_ops::BdBatch batch(seq);
  std::vector<std::vector<npu_utils::uc_op>> kv_by_rank;
  for (int c = 0; c < COLS; c++) {
    const uint32_t t0 = col_begin(c, rounds), t1 = col_begin(c + 1, rounds);
    if (t0 < t1) {
      check_base("q", S, R, q, (uint64_t)t0 * ROWS * Q_WORDS * 4);
      batch.linear({c, dma_dir::mm2s, SHIM_Q}, BD_Q, Dtype::word, q, t0 * ROWS * Q_WORDS, (t1 - t0) * ROWS * Q_WORDS);
    }
    // the heads of the column: head h has its rounds g0 .. g1 - 1 here; one K / V BD, run once a round
    for (uint32_t t = t0, i = 0; t < t1; i++) {
      const uint32_t h = t / rounds, g0 = t % rounds, g1 = std::min(rounds, g0 + t1 - t);
      check_base("K / V", S, R, kv, (uint64_t)h * head_words * 4);
      batch.linear({c, dma_dir::mm2s, SHIM_KV}, BD_KV + i, Dtype::word, kv, h * head_words, head_words, false, false);
      if (kv_by_rank.size() <= i)
        kv_by_rank.resize(i + 1);
      const uint32_t q_addr = launch::ShimTile(c).chan(dma_dir::mm2s, SHIM_KV).queue;
      const uint32_t q_val = ((BD_KV + i) & 0xfu) | ((g1 - g0 - 1) << 16);
      kv_by_rank[i].push_back(kv_by_rank[i].empty()
                                  ? npu_utils::uc_op{cert::Write32{q_addr, q_val}}
                                  : npu_utils::uc_op{cert::DmaSyncCopy{q_addr, {q_val}}});
      t += g1 - g0;
    }
    // the out: pieces of at most `piece` rounds of one head, one BD with a token each, in a ring of COL_SEGS BDs
    for (uint32_t t = t0; t < t1;) {
      const uint32_t h = t / rounds, g0 = t % rounds, g1 = std::min(rounds, g0 + t1 - t);
      for (uint32_t g = g0; g < g1; g += piece)
        pieces[c].push_back({h, g, std::min(piece, g1 - g)});
      t += g1 - g0;
    }
  }
  size_t most = 0;
  for (int c = 0; c < COLS; c++)
    most = std::max(most, pieces[c].size());
  for (size_t p = 0; p < std::min<size_t>(most, ring); p++)
    for (int c = 0; c < COLS; c++) {
      if (p >= pieces[c].size())
        continue;
      const auto [h, g, n] = pieces[c][p];
      check_base("out", S, R, out, ((uint64_t)g * GROUP_ROWS * o_row + (uint64_t)h * HEAD_DIM) * 2);
      batch.copy({c, dma_dir::s2mm, SHIM_O}, BD_O + p, Dtype::bf16, out, g * GROUP_ROWS * o_row + h * HEAD_DIM,
                 {1, n, GROUP_ROWS, HEAD_DIM}, {0, (uint32_t)GROUP_ROWS * o_row, (uint32_t)o_row, 1}, false, false);
    }
  std::vector<npu_utils::uc_op> kv_pushes;
  for (const auto &v : kv_by_rank)
    kv_pushes.insert(kv_pushes.end(), v.begin(), v.end());
  batch.emit(kv_pushes);
  for (size_t p = 0; p < most; p++)
    for (int c = 0; c < COLS; c++) {
      if (p >= pieces[c].size())
        continue;
      const npu_utils::shim_channel co{c, dma_dir::s2mm, SHIM_O};
      if (p < ring) {
        seq.npu_push_bd(co, BD_O + p, true);
      } else {
        const auto [h, g, n] = pieces[c][p];
        seq.npu_dma_wait(co); // the BD of the piece `ring` before is free when its token has come
        check_base("out", S, R, out, ((uint64_t)g * GROUP_ROWS * o_row + (uint64_t)h * HEAD_DIM) * 2);
        shim_copy(seq, co, BD_O + p % ring, Dtype::bf16, out, g * GROUP_ROWS * o_row + h * HEAD_DIM,
                  {1, n, GROUP_ROWS, HEAD_DIM}, {0, (uint32_t)GROUP_ROWS * o_row, (uint32_t)o_row, 1}, true);
      }
    }
  for (int c = 0; c < COLS; c++) // the tokens that are left: the last COL_SEGS pieces
    for (size_t k = 0; k < std::min<size_t>(pieces[c].size(), ring); k++)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_O});
}

/// sequence as an op of an app (program vision_attn/vision_attn_row). Set `rerun = true`.
struct metadata : npu_utils::npu_metadata {
  metadata(int S, int R, Bind q, Bind kv, Bind out, int o_row, int piece_override = 0)
      : npu_metadata("vision_attn/vision_attn_row", seq_gen), S(S), R(R), q(q), kv(kv), out(out), o_row(o_row),
        piece_override(piece_override) {
    rerun = true;
  }
  int S, R;
  Bind q, kv, out;
  int o_row, piece_override;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.S, op.R, op.q, op.kv, op.out, op.o_row, op.piece_override);
  }
};

} // namespace vision_attn_row
