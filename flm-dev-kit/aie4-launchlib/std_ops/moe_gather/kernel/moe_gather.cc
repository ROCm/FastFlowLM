//===- moe_gather.cc - the prefill MoE's gather, rows steered by token -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Iteration i: steer set i's SET_ROWS x rows (shim MM2S BD addresses + one push
// of the chained set), then steer set i - 1's pool set (shim S2MM BD address +
// push) and let the MM2S chain send it. The core never touches the rows. See
// the design file.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include OP_PARAMS_HDR

using namespace OP_PARAMS_NS;

// Control word: opcode [26:25] (0 write), beats - 1 [24:21], word address [20:0].
static inline uint32_t ctrl_write(uint32_t address, uint32_t words) { return ((words - 1) << 21) | (address >> 2); }

/// The 3 words of a BD address packet: BD word 0 (high), word 1 (low) of base + offset.
static inline void address_packet(int32_t *cw, uint32_t bd_reg, uint32_t base_lo, uint32_t base_hi, uint32_t offset) {
  const uint32_t lo = base_lo + offset; // a 64-bit add is two 32-bit halves (no 64-bit multiply on Peano)
  cw[0] = ctrl_write(bd_reg, 2);
  cw[1] = base_hi + (lo < base_lo);
  cw[2] = lo;
}

extern "C" void moe_gather_sets(int32_t *tab, int32_t *cw0, int32_t *cw1, int32_t *cw2, int32_t *cw3, int32_t *cw4,
                                int32_t *cw5, int32_t *cw6, int32_t *cw7, int32_t *cp, int32_t *dcw, int32_t *dcp,
                                int32_t *rtp, int32_t in_cons, int32_t tab_prod, int32_t tab_cons, int32_t send,
                                int32_t ctrl_free, int32_t fwd) {
  static_assert(SET_ROWS == 8, "the kernel takes 8 cw buffers");
  int32_t *const cw[SET_ROWS] = {cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7};
  const uint32_t src_lo = rtp[RTP_IDX_SRC_LO], src_hi = rtp[RTP_IDX_SRC_HI];
  const uint32_t dst_lo = rtp[RTP_IDX_DST_LO], dst_hi = rtp[RTP_IDX_DST_HI];
  const uint32_t src_bd = rtp[RTP_IDX_SRC_BD], dst_bd = rtp[RTP_IDX_DST_BD], stride = rtp[RTP_IDX_BD_STRIDE];
  const uint32_t src_queue = ctrl_write(rtp[RTP_IDX_SRC_QUEUE], 1), dst_queue = ctrl_write(rtp[RTP_IDX_DST_QUEUE], 1);
  constexpr uint32_t row_bytes = ROW_WORDS * 4u, set_bytes = SET_ROWS * ROW_WORDS * 4u;
  acquire_greater_equal(tab, tab_cons, 1);
  const int sets = tab[HDR_SETS];
  const int32_t *set_tab = tab + HDR_WORDS;
  for (int i = 0; i <= sets; ++i) {
    // the control buffers are free: the packets of iteration i - 1 are out
    acquire_greater_equal(cp, ctrl_free, 1);
    // 1. set i's rows: half i % 2 of the src BDs (set i - 2 used it: its rows are in)
    const uint32_t half = (uint32_t)(i & 1) * SET_ROWS;
    if (i < sets) {
      const int32_t *tokens = set_tab + i * SET_WORDS + 1;
      for (int s = 0; s < SET_ROWS; ++s)
        address_packet(cw[s], src_bd + (half + s) * stride, src_lo, src_hi, (uint32_t)tokens[s] * row_bytes);
      cp[0] = src_queue;
      cp[1] = (SRC_BD0 + half) & 0xf; // the queue keeps the BD number in its bank
    } else { // no set i: x row 0 into the free half, and no push (word 0 of its first BD, as written)
      for (int s = 0; s < SET_ROWS; ++s)
        address_packet(cw[s], src_bd + (half + s) * stride, src_lo, src_hi, 0);
      cp[0] = ctrl_write(src_bd + half * stride, 1);
      cp[1] = src_hi;
    }
    // 2. set i - 1 to its pool set (iteration 0: the scratch set takes a set of nothing); the last asks a token
    const uint32_t ring = (uint32_t)(i % DST_RING);
    const uint32_t pool_set = (uint32_t)(i == 0 ? tab[HDR_SCRATCH] : set_tab[(i - 1) * SET_WORDS]);
    address_packet(dcw, dst_bd + ring * stride, dst_lo, dst_hi, pool_set * set_bytes);
    dcp[0] = dst_queue;
    dcp[1] = ((DST_BD0 + ring) & 0xf) | (i == sets ? 0x80000000u : 0u);
    release(cp, send, 1);
    if (i > 0)
      acquire_greater_equal(cp, in_cons, 1); // set i - 1 is in its slot
    release(cp, fwd, 1);
  }
  release(tab, tab_prod, 1);
}
