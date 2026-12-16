//===- moe_seq.hpp - The runtime sequence of moe and moe_norm ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The MoE of one token row, or of some rows one after the other (short
// prefill): moe_out = the sum of the top TOP_K of softmax(router x),
// normalized, times their experts, plus sigmoid(gate . x) shared(x).
// moe/iron/moe_design.py has the floorplan. moe_params.hpp has the numbers.
// The buffers of the engine:
//   x        [D] bf16 (the x half of post_attn_norm)
//   router   router_lb: Q4_K chunks; the op reads ROUTER_CHUNKS (ROUTER_ROWS rows): EXPERTS rows, then padding
//            (any value, zero by custom: top_k only looks at logits 0 .. EXPERTS)
//   experts  experts_lb: [EXPERTS][EXPERT_BYTES], each has the gate|up
//            chunks, then the down chunks
//   shared   shared_lb: one chunk (its start is the gate), then the chunks
//            of the shared expert
//   out      moe_out [D] bf16
// The device makes the addresses of the routed experts. The row-0 core of
// each column gets the start of the experts (from a shim BD that is not
// pushed), and writes the BD words of its column. The uC copies them into
// the BDs and pushes them.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "moe_params.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe {

using npu_utils::dma_dir;

/// The name of a buffer or a lock of core (c, r).
inline std::string core_sym(const char *name, int c, int r) { return std::format("{}_{}_{}", name, c, r); }

/// The extra buffers of moe_norm: h (the h row of input_norm), r (attn_out),
/// w (norm_post), xh (post_attn_norm: [x | h'], as rms_add writes it).
struct Norm {
  Bind h, r, w, xh;
};

/// The MoE of `rows` token rows, one after the other in one call: x row t at
/// x + t x_stride bytes, its moe_out at out + t out_stride. With `norm` (the
/// moe_norm program, one row) the cores make x: [x | h'] = rms_add(h, r) w.
inline void sequence(npu_utils::npu_sequence &seq, int rows, Bind x, size_t x_stride, Bind router, Bind experts,
                     Bind shared, Bind out, size_t out_stride, const Norm *norm = nullptr) {
  if (rows < 1 || (norm && rows != 1))
    throw std::invalid_argument(std::format("moe: {} rows{}", rows, norm ? " (moe_norm: 1)" : ""));
  // The weights of a column go as two halves of each round, one on each shim
  // channel: [rounds][HALF_CHUNKS chunks], the second half HALF_CHUNKS on.
  constexpr int HALVES = 2, ADDR_WORDS = 2, PARITIES = 2;
  constexpr std::array<uint32_t, 4> sizes = {1, EXPERT_CHUNKS / ROUND_CHUNKS, HALF_CHUNKS, CHUNK_WORDS},
                                    strides = {0, ROUND_WORDS, CHUNK_WORDS, 1};
  constexpr uint32_t half_words = HALF_CHUNKS * CHUNK_WORDS;
  const npu_utils::shim_channel y{0, dma_dir::s2mm, SHIM_Y};
  auto channel = [](int c, int half) { return npu_utils::shim_channel{c, dma_dir::mm2s, half ? SHIM_W1 : SHIM_W0}; };
  auto bd = [](int half, int n) { return (uint32_t)(half ? BD_UPPER + n : n); };
  auto routed = [](int c) { return c == SHARED_COL ? COL_EXPERTS - 1 : COL_EXPERTS; };

  // Register highest buffer index in Rt::args() on BD_EXPERT of SHARED_COL (immediately overwritten at t == 0).
  Bind max_b = router;
  auto take_max = [&](Bind b) {
    if (b.arg > max_b.arg)
      max_b = b;
  };
  take_max(experts), take_max(shared), take_max(out);
  if (norm)
    take_max(norm->h), take_max(norm->r), take_max(norm->w), take_max(norm->xh);
  else
    take_max(x);
  seq.npu_dma_memcpy_nd({.metadata = channel(SHARED_COL, 0),
                         .bd_id = BD_EXPERT,
                         .mem = max_b.mem(),
                         .offsets = {0, 0, 0, 0, 0},
                         .sizes = {1, 1, 1, 1, 1},
                         .strides = {0, 0, 0, 0, 1},
                         .push = false});

  auto bd_copy = [&](npu_utils::shim_channel ch, uint32_t bd_id, Bind b, uint32_t word_off,
                     std::array<uint32_t, 4> sz, std::array<uint32_t, 4> st, bool patch = true) {
    launch::Memcpy m{.metadata = ch,
                     .bd_id = bd_id,
                     .mem = {npu_utils::detail::kFirstBufferArg + b.arg, 4},
                     .offsets = {0, 0, 0, 0, element_at(b, Dtype::word) + word_off},
                     .sizes = {1, sz[0], sz[1], sz[2], sz[3]},
                     .strides = {0, st[0], st[1], st[2], st[3]},
                     .push = false};
    const auto w = launch::detail::memcpy_bd_words(m);
    return cert::DmaSyncCopy{seq.shim_bd_addr(ch, bd_id), {w.begin(), w.end()},
                             patch ? std::optional<uint32_t>(m.mem.index) : std::nullopt};
  };

  bool y_token_set = false;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (moe_design.py).
  // Row t waits for moe_out of row t - 2.
  for (int t = 0; t < rows; ++t) {
    const int p = t & 1;
    // moe_out of row t - 2 is out, so its BDs (of this parity) are done
    if (t >= PARITIES)
      seq.npu_dma_wait(y);
    // First x, then (shared column) the router (the routed experts wait for its top TOP_K), the gate of
    // the shared expert and the shared expert: one DES_SYNC + plain queue pushes per column.
    auto first_bds = [&](int c) {
      std::vector<npu_utils::uc_op> copies, pushes;
      auto add_push = [&](npu_utils::shim_channel ch, uint32_t bd_id, Bind b, uint32_t off,
                          std::array<uint32_t, 4> sz, std::array<uint32_t, 4> st) {
        copies.push_back(bd_copy(ch, bd_id, b, off, sz, st));
        pushes.push_back(cert::Write32{launch::ShimTile(ch.col).chan(ch.dir, ch.channel).queue, bd_id & 0xfu});
      };
      auto add_lin = [&](npu_utils::shim_channel ch, uint32_t bd_id, Bind b, uint32_t off, uint32_t len) {
        add_push(ch, bd_id, b, off, {1, 1, 1, len}, {0, 0, 0, 1});
      };
      const npu_utils::shim_channel xs{c, dma_dir::mm2s, SHIM_X};
      if (norm) {
        add_lin(xs, BD_X, norm->h, 0, X_WORDS);
        add_lin(xs, BD_R, norm->r, 0, X_WORDS);
        add_lin(xs, BD_W, norm->w, 0, X_WORDS);
      } else {
        add_lin(xs, BD_X + p, x.at(t * x_stride), 0, X_WORDS);
      }
      if (c == SHARED_COL) {
        for (int half = 0; half < HALVES; ++half)
          add_lin(channel(c, half), bd(half, BD_ROUTER + p), router, half * half_words, half_words);
        copies.insert(copies.end(), pushes.begin(), pushes.end());
        seq.npu_uc_bundle(copies);
        copies.clear();
        pushes.clear();
        add_lin(xs, BD_G + p, shared, 0, X_WORDS);
        for (int half = 0; half < HALVES; ++half)
          add_push(channel(c, half), bd(half, BD_SHARED + p), shared, CHUNK_WORDS + half * half_words, sizes, strides);
      }
      copies.insert(copies.end(), pushes.begin(), pushes.end());
      seq.npu_uc_bundle(copies);
    };
    // moe_out (and [x | h'])
    auto out_bds = [&]() {
      std::vector<npu_utils::uc_op> ops, pushes;
      const auto y_chan = launch::ShimTile(y.col).chan(y.dir, y.channel);
      if (!y_token_set) {
        pushes.push_back(cert::MaskWrite32{y_chan.ctrl, launch::ShimTile::kTokenMask,
                                           launch::ShimTile::token_field(y.col)});
        y_token_set = true;
      }
      if (norm) {
        ops.push_back(bd_copy(y, BD_XH, norm->xh, 0, {1, 1, 1, 2 * X_WORDS}, {0, 0, 0, 1}));
        pushes.push_back(cert::Write32{y_chan.queue, (BD_XH & 0xfu) | 0x80000000u});
      }
      ops.push_back(bd_copy(y, BD_Y + p, out.at(t * out_stride), 0, {1, 1, 1, Y_WORDS}, {0, 0, 0, 1}));
      pushes.push_back(cert::Write32{y_chan.queue, ((BD_Y + p) & 0xfu) | 0x80000000u});
      ops.insert(ops.end(), pushes.begin(), pushes.end());
      seq.npu_uc_bundle(ops);
    };
    // One time: all the routed BDs at the start of the experts, not pushed, while the router runs.
    // Only BD_EXPERT on channel(c, 0) needs XRT patching; the uC overwrites words 0..1 of all routed BDs.
    auto routed_bds = [&](int c) {
      std::vector<npu_utils::uc_op> ops;
      for (int q = 0; q < std::min(rows, PARITIES); ++q)
        for (int k = 0; k < routed(c); ++k)
          for (int half = 0; half < HALVES; ++half) {
            const bool first = q == 0 && k == 0 && half == 0;
            ops.push_back(bd_copy(channel(c, half), bd(half, BD_EXPERT + COL_EXPERTS * q + k),
                                  experts.at(half * HALF_BYTES), 0, sizes, strides, first));
          }
      const uint32_t rtp_start = seq.buffer_addr(core_sym(RTP_BUF_NAME, c, 0), RTP_IDX_START, 2);
      ops.push_back(npu_utils::uc_read32{0, seq.shim_bd_addr(channel(c, 0), BD_EXPERT, 1)});
      ops.push_back(npu_utils::uc_read32{1, seq.shim_bd_addr(channel(c, 0), BD_EXPERT, 0)});
      ops.push_back(npu_utils::uc_write32_d{rtp_start, 0});
      ops.push_back(npu_utils::uc_write32_d{rtp_start + 4, 1});
      seq.npu_uc_bundle(ops);
      seq.lock_release(core_sym(BASE_LOCK_NAME, c, 0), 1);
    };
    // Copy BD words 0..1 of up to 2 routed experts ($r0..$r7) and push both channels in one uC bundle.
    auto push_routed = [&](int c, int k0, int k1) {
      const std::string rtp = core_sym(RTP_BUF_NAME, c, 0);
      if (k0 == 0)
        seq.lock_acquire(core_sym(ADDR_LOCK_NAME, c, 0), 1);
      const int end = std::min(k1, routed(c));
      const uint32_t q0 = launch::ShimTile(c).chan(dma_dir::mm2s, SHIM_W0).queue,
                     q1 = launch::ShimTile(c).chan(dma_dir::mm2s, SHIM_W1).queue;
      for (int k = k0; k < end; k += 2) {
        const int cnt = std::min(2, end - k);
        std::vector<npu_utils::uc_op> ops;
        ops.reserve(cnt * 10);
        for (int j = 0; j < cnt; ++j) {
          const uint32_t src = seq.buffer_addr(rtp, RTP_IDX_BD + ADDR_WORDS * HALVES * (k + j), ADDR_WORDS * HALVES);
          const unsigned r = 4 * j;
          ops.push_back(npu_utils::uc_read32{r + 0, src});
          ops.push_back(npu_utils::uc_read32{r + 1, src + 4});
          ops.push_back(npu_utils::uc_read32{r + 2, src + 8});
          ops.push_back(npu_utils::uc_read32{r + 3, src + 12});
        }
        for (int j = 0; j < cnt; ++j) {
          const uint32_t id = BD_EXPERT + COL_EXPERTS * p + k + j;
          const uint32_t dst0 = npu_utils::npu_sequence::shim_bd_addr(channel(c, 0), bd(0, id), 0),
                         dst1 = npu_utils::npu_sequence::shim_bd_addr(channel(c, 1), bd(1, id), 0);
          const unsigned r = 4 * j;
          ops.push_back(npu_utils::uc_write32_d{dst0, r + 0});
          ops.push_back(npu_utils::uc_write32_d{dst0 + 4, r + 1});
          ops.push_back(npu_utils::uc_write32_d{dst1, r + 2});
          ops.push_back(npu_utils::uc_write32_d{dst1 + 4, r + 3});
        }
        for (int j = 0; j < cnt; ++j) {
          const uint32_t id = BD_EXPERT + COL_EXPERTS * p + k + j;
          ops.push_back(cert::Write32{q0, bd(0, id) & 0xfu});
          ops.push_back(cert::Write32{q1, bd(1, id) & 0xfu});
        }
        seq.npu_uc_bundle(ops);
      }
    };
    // One uC does all columns in series, so the order is the critical path (2026-11-18, -2.5 us). The shared
    // column first: its router makes the top TOP_K. Then the other columns east to west (the top TOP_K goes west).
    // Columns without the shared expert wait for their first expert: they get it first. The shared column
    // has the shared expert in its queue, so its routed experts come last.
    first_bds(SHARED_COL);
    for (int c = 0; c < COLS; ++c)
      if (c != SHARED_COL)
        first_bds(c);
    out_bds();
    if (t == 0) {
      for (int c = COLS - 1; c >= 0; --c)
        if (c != SHARED_COL)
          routed_bds(c);
      routed_bds(SHARED_COL);
    }
    for (int c = COLS - 1; c >= 0; --c)
      if (c != SHARED_COL)
        push_routed(c, 0, 1);
    for (int c = COLS - 1; c >= 0; --c)
      if (c != SHARED_COL)
        push_routed(c, 1, COL_EXPERTS);
    push_routed(SHARED_COL, 0, COL_EXPERTS);
    if (t == 0) {
      std::vector<npu_utils::uc_op> rtp_ops;
      rtp_ops.reserve(COLS * ROWS);
      for (int c = 0; c < COLS; ++c)
        for (int r = 0; r < ROWS; ++r)
          rtp_ops.push_back(
              cert::DmaSyncCopy{seq.buffer_addr(core_sym(RTP_BUF_NAME, c, r), RTP_IDX_ROWS), {(uint32_t)rows}});
      seq.npu_uc_bundle(rtp_ops);
      for (int c = 0; c < COLS; ++c)
        for (int r = 0; r < ROWS; ++r)
          seq.lock_release(core_sym(ROWS_LOCK_NAME, c, r), 1);
    }
  }
  for (int t = std::max(rows - PARITIES, 0) - (norm ? 1 : 0); t < rows; ++t)
    seq.npu_dma_wait(y);
}

/// The post-attention norm and the MoE of decode in one call (moe_norm):
/// post_attn_norm [x | h'] = rms_add(h, r) with norm_post w, then moe_out = MoE(x).
inline void sequence_norm(npu_utils::npu_sequence &seq, Bind h, Bind r, Bind w, Bind xh, Bind router, Bind experts,
                          Bind shared, Bind out) {
  const Norm n{h, r, w, xh};
  sequence(seq, 1, xh, 0, router, experts, shared, out, 0, &n);
}

/// sequence (no norm) as an op of an app (program moe/moe).
struct metadata : npu_utils::npu_metadata {
  metadata(int rows, Bind x, size_t x_stride, Bind router, Bind experts, Bind shared, Bind out, size_t out_stride)
      : npu_metadata("moe/moe", seq_gen), rows(rows), x(x), x_stride(x_stride), router(router), experts(experts),
        shared(shared), out(out), out_stride(out_stride) {
    rerun = true;
  }
  int rows;
  Bind x;
  size_t x_stride;
  Bind router, experts, shared, out;
  size_t out_stride;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.rows, op.x, op.x_stride, op.router, op.experts, op.shared, op.out, op.out_stride);
  }
};

/// sequence_norm as an op of an app (program moe/moe_norm).
struct norm_metadata : npu_utils::npu_metadata {
  norm_metadata(Bind h, Bind r, Bind w, Bind xh, Bind router, Bind experts, Bind shared, Bind out)
      : npu_metadata("moe/moe_norm", seq_gen), h(h), r(r), w(w), xh(xh), router(router), experts(experts),
        shared(shared), out(out) {
    rerun = true;
  }
  Bind h, r, w, xh, router, experts, shared, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const norm_metadata &op = npu_utils::metadata_cast<norm_metadata>(meta);
    sequence_norm(seq, op.h, op.r, op.w, op.xh, op.router, op.experts, op.shared, op.out);
  }
};

} // namespace moe
