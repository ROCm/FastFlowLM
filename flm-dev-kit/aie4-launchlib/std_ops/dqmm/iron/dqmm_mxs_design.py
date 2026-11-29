#
# dqmm/mxint8/iron/dqmm_mxs_design.py -- y = x W^T, x MX36, W Q4_K: W converted ONE time a panel and group, x group resident.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mxs image (the dqmm_s structure of ../../dqmm with MX36 x and y). This file is the only place of its numbers.

  python3 dqmm_mxs_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mxs_design.py [--config PATH] --header PATH   write dqmm_mxs_params.hpp

y[L x N] = x[L x K] W^T. x: MX36 rows (units of 36 B = 4 x [E][8 int8] along K, K * 36 / 32 B a row). W: Q4_K chunks (64 rows x 256 k,
frozen). y: MX36 rows (GLU: h = bf16(bf16(silu(g)) u), N / 2 wide).
Per column (the same in each column; host/dqmm_mxs_seq.hpp writes what a call changes):

  * A GROUP of 256 LB rows of x (LB 1 .. LB_MAX) is resident in the mem tile. Core r takes the L blocks s ROWS + r (s < LB).
  * A PANEL is 64 output features. Phase 1: core r converts its part of the panel (fill chunks) from Q4_K to MXINT8 W36 (18432 B a
    chunk: kernel/dqmm_mx_cvt.hpp) and sends it to the mem tile. Phase 2: the mem tile sends the panel W36 to the 4 cores together
    (one MM2S, 4 destinations) LB times; core r runs the asm leaf mx_leafs on each chunk of its L block (the fp32 sums stay in the
    accumulator registers over the whole K; the last chunk writes bf16 y to L1; the core converts it to MX36 rows in place).
  * Q4_K and x share core S2MM 1 (slots of 18432 B, linear). The mem tile S2MM stores x in the L1 order [block][chunk][step 4][row 64][18
    words]: the x sends to the cores and the core writes are linear (DMA cycles = 64 B groups, spec 9.2.2.3).
    A Q4_K chunk goes as 18432 B (the tail is not used).

  shim s MM2S SHIM_X --> mem S2MM MT_S2MM_X[s] (all columns): x of the group, half each (ONE BD a 64-row block, iteration over the
  blocks, no lock: the host waits for the tokens).
  shim MM2S SHIM_W --> mem S2MM MT_S2MM_Q: Q4_K of the panels, a panel = [core r][the chunks of core r].
  mem MM2S MT_MM2S_QX[r] --> core r S2MM 1: [Q4_K of core r] + LB x [x block s ROWS + r, chunk by chunk].
  core r MM2S 0 --> mem S2MM MT_S2MM_WY0 + r: [the W36 chunks of core r] + LB x [y of a block] (core ring [O_0 .. O_(F_MAX - 1), Y_0 ..]).
  mem MM2S MT_MM2S_W --> S2MM 0 of the 4 cores: the panel W36, part by part (part r waits for core r), LB times.
  mem MM2S MT_MM2S_Y --> shim S2MM SHIM_Y: y block by block (block s ROWS + r).
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, lock, mem,
                              memtile_dma, packetflow, tile)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "K_PAD": (int, "Padding granule of K: K of a call is a multiple of it (an even number of Q4_K chunks)."),
    "X_K": (int, "The largest K of a call (a multiple of K_PAD): K of the x store of the mem tile."),
    "X_ROWS": (int, "Rows of x in one mem tile block of dqmm_mx (not used here)."),
    "STREAM_ROWS": (int, "Rows of x that this image holds in the mem tile at K = X_K (a multiple of 256; a smaller K holds more)."),
}
PROGRAM = "dqmm_mxs"
MT_BYTES = 3 << 20
MT_SPARE = 64 << 10  # mem tile bytes left free
FIRST_ROW = 2
STACK_BYTES = 4096
CORE_BDS = 16
CT_S2MM_W, CT_S2MM_QX, CT_MM2S_OY = 0, 1, 0
MT_S2MM_X = (0, 6)
MT_S2MM_Q = 1
MT_S2MM_WY0 = 2
MT_MM2S_W = 0
MT_MM2S_QX = (1, 2, 3, 5)
MT_MM2S_Y = 4
LOCK_QX_PROD, LOCK_QX_CONS, LOCK_W_PROD, LOCK_W_CONS, LOCK_O_PROD, LOCK_O_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO = range(9)
RTP_FILL_BITS, RTP_LB_SHIFT, RTP_GLU_SHIFT, RTP_KC_SHIFT, RTP_YBF_SHIFT = 4, 4, 7, 8, 14  # K chunks: 6 bits


def make_numbers(config):
    n = Numbers(PROGRAM, "dqmm_mxint8/iron/dqmm_mxs_design.py")
    n.load_config(config, CONFIG, optional={"AB_K": (int, 2048, "K of dqmm_ab_mx / dqmm_ab_n (optional, default 2048)."), "EPS": (float, 1e-6, "Epsilon of dqmm_ab_n RMS norm.")})
    n.add("PROGRAM", PROGRAM, "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("N_TILE", 64, "Output features of a panel (W rows of a chunk).")
    n.add("L_BLOCK", 64, "Rows of an L block (the 64 accumulators of the leaf).")
    n.add("M", 64, "Rows of an M tile (= L_BLOCK).")
    n.add("N_OUT", 64, "y columns of a core y slot.")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("MX_BLOCK", 32, "Values of an MX block.")
    n.add("MX_BLOCK_BYTES", 36, "Bytes of an MX36 unit of 32 values: 4 x [E][8 int8].")
    n.add("CHUNK_BYTES", 9472, "Bytes of a Q4_K chunk.")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a Q4_K chunk.")
    n.add("CHUNK_S_OFF", 1024, "Byte offset of the bf16 S of the rows in a Q4_K chunk.")
    n.add("CHUNK_M_OFF", 1152, "Byte offset of the bf16 M of the rows in a Q4_K chunk.")
    n.add("CHUNK_QS_OFF", 1280, "Byte offset of the nibbles in a Q4_K chunk.")
    n.add("Q4_GROUPS", 8, "Groups of 32 k of a chunk.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the convert's picker matrix (bf16).")
    n.add("W36_WORDS", n.N_TILE * n.K_CHUNK * 9 // 8 // 4, "int32 of a converted chunk: [step 4][n 64][2 units][36 B].")
    n.add("SCALE_BYTES", n.Q4_GROUPS * n.N_TILE * 6, "Bytes of the convert scales: bf16 a and fp32 c for each group and row.")
    n.add("CHUNK_X_WORDS", n.K_CHUNK * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4, "int32 of one row of x in a K chunk (8 blocks).")
    n.add("STEP_WORDS", n.CHUNK_X_WORDS // 4, "int32 of one row of x in a 64-k step (2 units).")
    n.add("QX_WORDS", n.L_BLOCK * n.CHUNK_X_WORDS, "int32 of a core Q4_K / x slot: x [step 4][row 64][STEP_WORDS] or a Q4_K chunk (linear).")
    n.add("Y_STAGE_WORDS", n.L_BLOCK * n.N_OUT // 2, "int32 of the L1 y buffer: 64 rows of 64 bf16 from the leaf (MX36 rows in place after).")
    n.add("Y_ROW_WORDS", n.N_OUT * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4, "int32 of a y row of a panel (2 MX36 units; GLU: [h36][h36]).")
    n.add("Y_WORDS", n.L_BLOCK * n.Y_ROW_WORDS, "int32 of a y slot sent: 64 MX36 rows of a panel.")
    n.add("Y_BF16_WORDS", n.Y_STAGE_WORDS, "int32 of a y slot sent in a bf16-y call: 64 rows of 64 bf16.")
    n.add("Y_SLOT_WORDS", max(n.Y_WORDS, n.Y_BF16_WORDS), "Words between two mem tile y slots (MX36 or bf16 y).")
    n.add("K_CHUNKS_MAX", n.X_K // n.K_CHUNK, "Q4_K chunks of a panel at K = X_K.")
    f_max = -(-n.K_CHUNKS_MAX // n.ROWS)
    f_max += f_max & 1
    n.add("F_MAX", f_max, "The most chunks that a core converts a panel (even): W36 BDs of the core ring.")
    n.add("LB_MAX", 4, "L blocks of a core a panel at most (a group of 256 LB_MAX rows).")
    n.add("GROUP_ROWS_MIN", n.ROWS * n.L_BLOCK, "Rows of the group at LB 1.")
    if n.F_MAX + n.LB_MAX > CORE_BDS or n.F_MAX >= 1 << RTP_FILL_BITS or n.K_CHUNKS_MAX >= 1 << 6:
        sys.exit(f"{config}: X_K {n.X_K}: the core ring has {n.F_MAX + n.LB_MAX} BDs (at most {CORE_BDS}) or the RTP word does not hold the fill")
    n.add("X_SRC", len(MT_S2MM_X), "Shims that read x: each reads half of the group one time and sends it to the mem tiles of all columns.")
    q_stride = n.F_MAX * n.CHUNK_WORDS
    q_all = n.ROWS * q_stride + n.QX_WORDS  # the last Q4_K send reads a slot past its chunk
    w_panel = n.K_CHUNKS_MAX * n.W36_WORDS
    y_all = n.ROWS * n.LB_MAX * n.Y_SLOT_WORDS
    free = (MT_BYTES - MT_SPARE) // 4 - q_all - w_panel - y_all
    x_row = n.X_K * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4
    if n.STREAM_ROWS <= 0 or n.STREAM_ROWS % n.GROUP_ROWS_MIN:
        sys.exit(f"{config}: STREAM_ROWS {n.STREAM_ROWS} must be a positive multiple of {n.GROUP_ROWS_MIN}")
    x_store = n.STREAM_ROWS * x_row
    if x_store > free:
        sys.exit(f"{PROGRAM}: the mem tile cannot hold STREAM_ROWS {n.STREAM_ROWS} rows of x at X_K {n.X_K} ({4 * free} B free). "
                 f"Lower STREAM_ROWS or X_K in {config}.")
    n.add("X_AT", 0, "Word of the x store in the arena (rows of x, K * 9 / 32 words a row).")
    n.add("X_STORE_WORDS", x_store, "int32 of the x store (a group of G rows at K needs G K * 9 / 32).")
    n.add("W_AT", x_store, "Word of the W36 panel in the arena (the K_CHUNKS chunks in k order).")
    n.add("Q_AT0", x_store + w_panel, "Word of the Q4_K buffer of core 0 in the arena.")
    n.add("Q_STRIDE", q_stride, "Words between the Q4_K buffers of two cores.")
    n.add("Y_AT0", x_store + w_panel + q_all, "Word of y slot 0 of core 0 (slot s of core r: Y_AT0 + (r LB_MAX + s) Y_SLOT_WORDS).")
    n.add("ARENA_WORDS", x_store + w_panel + q_all + y_all, "int32 of the arena.")
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of the Q4_K W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    n.add("BD_GROUPS", 3, "Groups before a shim BD id is used again (5 ids a group: x, W 2, y 2).")
    n.add("MT_S2MM_X0", MT_S2MM_X[0], "Mem tile S2MM channel of x from source 0.")
    n.add("MT_S2MM_X1", MT_S2MM_X[1], "Mem tile S2MM channel of x from source 1.")
    n.add("MT_S2MM_Q", MT_S2MM_Q, "Mem tile S2MM channel of the Q4_K (BD r: core r).")
    n.add("MT_S2MM_WY0", MT_S2MM_WY0, "Mem tile S2MM channel of the W36 part and y of core 0 (core r: + r; BD 0 the part, BD 1 + s y slot s).")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S channel of the panel W36 (BD r: the part of core r).")
    n.add("MT_MM2S_QX0", MT_MM2S_QX[0], "Mem tile MM2S channel of the Q4_K and x of core 0.")
    n.add("MT_MM2S_QX1", MT_MM2S_QX[1], "Mem tile MM2S channel of core 1.")
    n.add("MT_MM2S_QX2", MT_MM2S_QX[2], "Mem tile MM2S channel of core 2.")
    n.add("MT_MM2S_QX3", MT_MM2S_QX[3], "Mem tile MM2S channel of core 3.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y (BD s ROWS + r: slot s of core r).")
    n.add("MT_QFREE_NAME", "dqmxs_mt_qfree", "Mem tile lock `Q4_K free` of core r of column c: <name>_<c>_<r>.")
    n.add("MT_WFREE_NAME", "dqmxs_mt_wfree", "Mem tile lock `W36 part free` of core r of column c (start value LB).")
    n.add("MT_YFREE_NAME", "dqmxs_mt_yfree", "Mem tile lock `y free` of core r of column c (start value LB).")
    n.add("RTP_BUF_NAME", "dqmxs_rtp", "The RTP buffer (2 int32) of core (c, r).")
    n.add("GO_LOCK_NAME", "dqmxs_go", "The lock `go` of core (c, r).")
    n.add("RTP_FILL_BITS", RTP_FILL_BITS, "RTP word 0: bits of the fill (chunks the core converts a panel).")
    n.add("RTP_LB_SHIFT", RTP_LB_SHIFT, "RTP word 0: shift of lb (L blocks of a panel, 3 bits).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word 0: shift of the GLU bit.")
    n.add("RTP_KC_SHIFT", RTP_KC_SHIFT, "RTP word 0: shift of the K chunks of a panel (6 bits).")
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word 0: shift of the bf16-y bit (0: MX36 y).")
    n.add("RTP_IDX_PARAMS", 0, "Index in the RTP buffer: the word fill | lb | glu | chunks.")
    n.add("RTP_IDX_PANELS", 1, "Index in the RTP buffer: the panels the core runs in this call.")
    n.add("PP_IDX_QX", 0, "Index in the ping-pong buffer: the Q4_K / x slot of the next transfer.")
    n.add("PP_IDX_W", 1, "Index in the ping-pong buffer: the W36 slot of the next transfer.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("CT_BD_O0", 0, "Core DMA BD id of the first W36 out BD of the ring.")
    n.add("CT_BD_Y0", n.F_MAX, "Core DMA BD id of the y BD 0 of the ring (y BD s: CT_BD_Y0 + s).")
    return n


def design(n):
    w_ty = vector(n.W36_WORDS, np.int32)
    qx_ty = vector(n.QX_WORDS, np.int32)
    y_ty = vector(n.Y_STAGE_WORDS, np.int32)
    scale_ty = vector(n.SCALE_BYTES // 4, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(2, np.int32)
    arena_ty = vector(n.ARENA_WORDS, np.int32)
    rows = range(n.ROWS)
    # the reference call (the static BD values that a call does not write): K = X_K, the largest LB that the x store holds there
    k_ref = n.X_K
    kc_ref = k_ref // n.K_CHUNK
    x_row = k_ref * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4
    lb_ref = min(n.LB_MAX, n.X_STORE_WORDS // (n.GROUP_ROWS_MIN * x_row))
    blk = n.L_BLOCK * x_row
    fills = [(kc_ref * r // n.ROWS, kc_ref * (r + 1) // n.ROWS - kc_ref * r // n.ROWS) for r in rows]

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        # Explicit 4-bank L1 layout: w0/pick Bank 0, w1/scale Bank 1, qx0 Bank 2, qx1/y Bank 3; o0/o1 Phase-1 only
        pick = buffer(ct, pick_ty, name=f"dqmxs_pick_{tag}", address=4608)
        w = [buffer(ct, w_ty, name=f"dqmxs_w0_{tag}", address=6656),
             buffer(ct, w_ty, name=f"dqmxs_w1_{tag}", address=43520)]
        o = [buffer(ct, w_ty, name=f"dqmxs_o0_{tag}", address=25088),
             buffer(ct, w_ty, name=f"dqmxs_o1_{tag}", address=83968)]
        scale = buffer(ct, scale_ty, name=f"dqmxs_scale_{tag}", address=61952)
        qx = [buffer(ct, qx_ty, name=f"dqmxs_qx0_{tag}", address=65536),
              buffer(ct, qx_ty, name=f"dqmxs_qx1_{tag}", address=102400)]
        y = buffer(ct, y_ty, name=f"dqmxs_y_{tag}", address=120832)
        pp = buffer(ct, pp_ty, name=f"dqmxs_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        qx_prod = lock(ct, lock_id=LOCK_QX_PROD, init=2)
        qx_cons = lock(ct, lock_id=LOCK_QX_CONS, init=0)
        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=2)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        o_prod = lock(ct, lock_id=LOCK_O_PROD, init=2)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=1)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a panel
                ids = [LOCK_QX_PROD, LOCK_QX_CONS, LOCK_W_PROD, LOCK_W_CONS, LOCK_O_PROD, LOCK_O_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO]
                panel(rtp, qx[0], qx[1], w[0], w[1], o[0], o[1], y, scale, pick, pp, *[constant(CORE_LOCK_BASE + i) for i in ids])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                # the MM2S ring first: its BD ids are 0 .. (CT_BD_O0, CT_BD_Y0 of the host)
                Chain(DMAChannelDir.MM2S, CT_MM2S_OY,
                      [Bd(o[p % 2], o_cons, o_prod) for p in range(n.F_MAX)] + [Bd(y, y_cons, y_prod, length=n.Y_WORDS) for _ in range(n.LB_MAX)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(b, w_prod, w_cons) for b in w]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_QX, [Bd(b, qx_prod, qx_cons) for b in qx]),
            ])

    def mem_tile(mt, c):
        ar = buffer(mt, arena_ty, name=f"dqmxs_mt_arena_{c}")
        q_free = [lock(mt, init=1, sym_name=f"{n.MT_QFREE_NAME}_{c}_{r}") for r in rows]
        q_ready = [lock(mt, init=0) for _ in rows]
        w_free = [lock(mt, init=lb_ref, sym_name=f"{n.MT_WFREE_NAME}_{c}_{r}") for r in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=lb_ref, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0) for _ in rows]
        src_words = lb_ref * n.GROUP_ROWS_MIN // n.X_SRC * x_row

        def y_at(r, s):
            return n.Y_AT0 + (r * n.LB_MAX + s) * n.Y_SLOT_WORDS

        def w_at(r):
            return n.W_AT + fills[r][0] * n.W36_WORDS, fills[r][1] * n.W36_WORDS

        # x rows [row 64][chunk][step 4][18] go to [chunk][step 4][row 64][18]; the BD runs once a block (iteration: the blocks of a source)
        step_all = n.L_BLOCK * n.STEP_WORDS
        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_X[s], [Bd(ar, None, None, offset=n.X_AT + s * src_words, length=blk,
                                                             sizes=(n.L_BLOCK, kc_ref, 4, n.STEP_WORDS), strides=(n.STEP_WORDS, n.QX_WORDS, step_all, 1),
                                                             iteration=(src_words // blk, blk, 0))])
                  for s in range(n.X_SRC)]
        chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Q,
                            [Bd(ar, q_free[r], q_ready[r], offset=n.Q_AT0 + r * n.Q_STRIDE, length=fills[r][1] * n.CHUNK_WORDS) for r in rows]))
        for r in rows:
            at, length = w_at(r)
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_WY0 + r,
                                [Bd(ar, w_free[r], w_ready[r], acquire_count=lb_ref, release_count=lb_ref, offset=at, length=length)] +
                                [Bd(ar, y_free[r], y_ready[r], offset=y_at(r, s), length=n.Y_WORDS) for s in range(n.LB_MAX)]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, [Bd(ar, w_ready[r], w_free[r], offset=w_at(r)[0], length=w_at(r)[1]) for r in rows]))
        for r in rows:
            # a Q4_K chunk as one slot transfer (linear, 64 B aligned runs; D0 wrap at most 4095)
            q4 = n.QX_WORDS // 4
            qbd = Bd(ar, q_ready[r], q_free[r], offset=n.Q_AT0 + r * n.Q_STRIDE, length=fills[r][1] * n.QX_WORDS,
                     sizes=(fills[r][1], 2, 2, q4), strides=(n.CHUNK_WORDS, 2 * q4, q4, 1))
            xbds = [Bd(ar, None, None, offset=n.X_AT + ((s * n.ROWS + r) * blk if s < lb_ref else 0), length=kc_ref * n.QX_WORDS)
                    for s in range(n.LB_MAX)]
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_QX[r], [qbd] + xbds))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                            [Bd(ar, y_ready[r], y_free[r], offset=y_at(r, s), length=n.Y_WORDS) for s in range(n.LB_MAX) for r in rows]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{PROGRAM}.o"
        args = [rtp_ty, qx_ty, qx_ty, w_ty, w_ty, w_ty, w_ty, y_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 9
        panel = external_func("dqmm_mxs_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in rows] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for c in range(n.COLS):
            for r in rows:
                core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)
            for s in range(n.X_SRC):
                dma_flow(shims[s], n.SHIM_X, mems[c], MT_S2MM_X[s])
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_Q)
            for r in rows:
                dma_flow(mems[c], MT_MM2S_W, cores[c][r], CT_S2MM_W)
                dma_flow(mems[c], MT_MM2S_QX[r], cores[c][r], CT_S2MM_QX)
                dma_flow(cores[c][r], CT_MM2S_OY, mems[c], MT_S2MM_WY0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        @runtime_sequence(vector(1, np.int32))  # the host makes the sequence (host/dqmm_mxint8_seq.hpp)
        def _(_unused):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    args = ap.parse_args()
    n = make_numbers(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(n)
        res = ctx.module.operation.verify()
        if res is not True:
            sys.exit(f"verify: {res}")
        print(ctx.module)


if __name__ == "__main__":
    main()
