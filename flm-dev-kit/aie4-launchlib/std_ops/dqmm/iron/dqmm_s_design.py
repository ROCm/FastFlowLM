#
# dqmm/iron/dqmm_s_design.py -- y = x W^T, W in Q4_K chunks, dequantized ONE time a panel, stream-fed MMAC cores. ONE run-time image.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_s image (the stream-fed family of dqmm; stage D, 2026-11-13). This file is the only place of its numbers.

  python3 dqmm_s_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_s_design.py [--config PATH] --header PATH   write dqmm_s_params.hpp

y[L x N] = x[L x K] W^T, W in Q4_K chunks (the bytes in DDR as dqmm reads them). ONE image serves every K (a multiple of K_PAD, up to
X_K), a group of 256 or 512 rows, with or without GLU. The six static programs that it replaced (dqmm_s, _l256, _k4096, _k512, _glu,
_glu_l256) are in deprecated/dqmm/ (removed in 01b1d046a, git history). The array is static; the CALL sets what differs (host/dqmm_seq.hpp, the sequence of a call):

  * the cores: an RTP word (fill chunks of the core, y blocks a panel, GLU, MMAC steps) and the number of panels, then the lock `go`;
    the core DMA: the ring is [W_0 .. W_(F_MAX - 1), Y_0, Y_1]; a call starts it at BD F_MAX - fill (the W BDs that the core
    uses are the last `fill`), and sets the next-BD field of Y_0 and Y_1 (the ring is closed at the start BD of the call);
  * the mem tile: the channels are reset, the free locks get their start values, the BD words that depend on K, on the rows of the group
    and on GLU are written (base address, length, steps, next BD), and a task is pushed on each channel (the rings then run as in a
    static design; a BD of a running channel cannot be written).

Per column (the same in each column):

  * A GROUP of GROUP_ROWS rows of x (GROUP_BLOCKS L blocks of 64 rows; 256 or 512) is RESIDENT in the mem tile of each column. The
    x store holds STREAM_ROWS rows at K = X_K; a smaller K holds more rows (the host takes 512 rows when they fit). DDR gives x one
    time a group: shim s (s < X_SRC) reads half of the group and its stream goes to the 3 mem tiles (one linear BD a source).
  * A PANEL is 64 output features (the K_CHUNKS Q4_K chunks of 64 W rows). DDR gives its Q4_K one time a group. The 4 cores of the
    column dequantize a part of the panel each (fill_plan in the host; kernel/dqmm_dequant.hpp, the dequant of dqmm, bit-identical W)
    and send the bf16 W to the mem tile: the panel W (K x 64 bf16) is there one time.
  * Then the mem tile sends the panel W to the 4 cores together (one MM2S, 4 destinations) LB times; core r multiplies it with its LB
    L blocks (block s ROWS + r) from its own x stream. The core runs the hand-asm leaf mm_steps (kernel/asm/gen_mm_asm.py): 64 MMACs in
    64 cycles a step, the 64 x 64 output tile in the 64 accumulators for the whole K loop, x and W from the two stream ports.
  * GLU: a panel of W is 32 gate rows over 32 up rows. The leaf writes the bf16 tile [row][gate | up] into the L1 buffer gu; the epilogue
    (kernel/dqmm_stream_dyn.hpp) writes h = bf16(bf16(silu(gate)) up) into the first half of the y slot (64 rows of 32 bf16). The core
    DMA sends the whole slot (8 KB, the second half is stale); the mem tile y MM2S BD sends the first half only.

Mem tile (the same in each column): ONE buffer, the arena [x store | W panel | Q4_K of the 4 cores | y slots]. The base words of the BDs
are numbers of the call (the layout of x depends on K).

  shim s MM2S SHIM_X --> mem S2MM MT_S2MM_X[s]: x of the group, rows [s G / 2, (s + 1) G / 2), ONE BD (no lock: the host sends x, waits for
                       its tokens, then sends the Q4_K of the group).
  shim MM2S SHIM_W --> mem S2MM 1: Q4_K of the panels, a panel = [core r][the chunks of core r] (K 512: each chunk twice).
  mem MM2S MT_MM2S_QX[r] --> core r stream port 1, a ring of [Q4_K of core r] + LB x [x block, step by step].
  core r MM2S 0 --> mem S2MM 2 + r, a ring of [its part of the panel W] + LB x [y of a block].
  mem MM2S 0 --> stream port 0 of the 4 cores: the panel W, part by part (part r waits for core r), LB times.
  mem MM2S 4 --> shim S2MM SHIM_Y: y block by block (block s ROWS + r = slot s of core r): the rows in order.

Each chain is back at its start after a panel; a call resets the channels and starts them at their first BD.
The build stops with a message when the arena does not hold X_K at STREAM_ROWS rows (check below).
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (
    AIEDevice,
    DMAChannelDir,
    WireBundle,
    buffer,
    core,
    device,
    external_func,
    flow,
    lock,
    mem,
    memtile_dma,
    packetflow,
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from act_codes import add_act_codes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

from dqmm_design import add_chunk_numbers, read_config

PROGRAM = "dqmm_s"

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 3072
Q8W_STACK_BYTES = 4096  # design q8w keeps its stack (its layout is the one before the 4-bank map)
MT_BYTES = 3 * 1024 * 1024  # data memory of a mem tile
CORE_BDS = 16  # BDs of a core DMA channel

# Core stream input ports (the 2 `ss` ports of the core) and the DMA channel of W and y
CORE_PORT_W = 0   # the panel W (the same stream to the 4 cores)
CORE_PORT_QX = 1  # Q4_K of the core, then its x blocks
CT_MM2S_WY = 0

# Mem tile DMA channels. MM2S 4 reaches only the south ports: y. MM2S 0 goes to the 4 cores.
MT_S2MM_X = (0, 6)  # x of source s: half of the rows of the group each
MT_S2MM_Q = 1
MT_S2MM_WY0 = 2  # W part and y of core r: MT_S2MM_WY0 + r
MT_MM2S_W = 0
MT_MM2S_QX = (1, 2, 3, 5)
MT_MM2S_Y = 4

# Core lock ids (the kernel takes the locks: CORE_LOCK_BASE + id). LOCK_GO: the host gives it once a call, after the RTP words.
LOCK_W_PROD, LOCK_W_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO = range(5)

# The RTP word 0 of a core: fill | lb << 4 | glu << 6 | steps << 7 ; word 1: the panels of the call
RTP_FILL_BITS, RTP_LB_SHIFT, RTP_GLU_SHIFT, RTP_STEPS_SHIFT = 4, 4, 6, 7


def arena_words(n_x_k, stream_rows, f_max, k_chunks_max, rows, lb_max, chunk_q, chunk_w, y_words):
    """(x store, W panel, Q4_K, y slots, total) in int32 of the mem tile arena."""
    x_store = stream_rows * n_x_k // 2
    w_panel = k_chunks_max * chunk_w
    q_all = rows * f_max * chunk_q
    y_all = rows * lb_max * y_words
    return x_store, w_panel, q_all, y_all, x_store + w_panel + q_all + y_all


def make_numbers(program, config, q8w=0):
    n = Numbers(program, f"dqmm/iron/{program}_design.py")
    read_config(n, config)
    n.add("PROGRAM", program, "The name of this program in the package.")
    add_chunk_numbers(n, q8w)
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("L_BLOCK", 64, "Rows of an L block: the 64 accumulators of a core.")
    n.add("LB_MAX", 2, "L blocks of a core a panel at most: the group has 4 LB rows of 64 (the W send and the y chain of the mem tile have "
          "4 LB BDs, 16 at most a channel).")
    n.add("GROUP_ROWS_MIN", n.ROWS * n.L_BLOCK, "Rows of the smallest group (LB 1).")
    n.add("GROUP_ROWS_MAX", n.ROWS * n.LB_MAX * n.L_BLOCK, "Rows of the largest group (LB_MAX).")
    if n.STREAM_ROWS < n.GROUP_ROWS_MIN or n.STREAM_ROWS % n.GROUP_ROWS_MIN:
        sys.exit(f"{config}: STREAM_ROWS {n.STREAM_ROWS} must be a multiple of {n.GROUP_ROWS_MIN} (the smallest group), at least {n.GROUP_ROWS_MIN}")
    if n.X_K < n.ROWS * n.K_CHUNK or n.X_K % n.K_PAD or n.K_PAD % (2 * n.K_CHUNK):
        sys.exit(f"{config}: X_K {n.X_K} must be a multiple of K_PAD {n.K_PAD} (itself a multiple of {2 * n.K_CHUNK}: an even number of Q4_K "
                 f"chunks of {n.K_CHUNK} k) and at least {n.ROWS * n.K_CHUNK} (one chunk for each core of a column)")
    n.add("K_CHUNKS_MAX", n.X_K // n.K_CHUNK, "Q4_K chunks of a panel at K = X_K.")
    n.add("STEPS_MAX", n.X_K // n.K_INNER, "MMAC steps of a panel at K = X_K.")
    f_max = -(-n.K_CHUNKS_MAX // n.ROWS)
    f_max += f_max & 1  # even: the W slots of a panel
    n.add("F_MAX", f_max, "The most chunks that a core dequantizes a panel (rounded up to even): W BDs of the core ring.")
    if n.F_MAX + n.LB_MAX > CORE_BDS or n.F_MAX >= 1 << RTP_FILL_BITS or n.STEPS_MAX >= 1 << (32 - RTP_STEPS_SHIFT):
        sys.exit(f"{config}: X_K {n.X_K}: the core ring has {n.F_MAX + n.LB_MAX} BDs (at most {CORE_BDS}); the RTP word does not hold the fill or the steps")
    n.add("Q_DUP_MAX", max(1, n.ROWS // 2), "Times the shim sends the Q4_K of a panel at K_PAD (K_CHUNKS = 2 < ROWS: ROWS / 2).")
    n.add("X_SRC", len(MT_S2MM_X), "Shims that read x (columns 0 .. X_SRC - 1): each reads half of the group one time and sends it to "
          "the mem tiles of all columns.")
    n.add("X_ROW_WORDS_MAX", n.X_K // 2, "int32 of a row of x at K = X_K.")
    n.add("Y_WORDS", n.L_BLOCK * n.N_TILE // 2, "int32 of a y slot: 64 rows of N_TILE bf16 (GLU: h in the first half).")
    n.add("GU_WORDS", n.L_BLOCK * n.N_TILE // 2, "int32 of the bf16 tile [gate | up] of the leaf (GLU: the scratch in L1).")
    # the arena of the mem tile
    x_store, w_panel, q_all, y_all, total = arena_words(n.X_K, n.STREAM_ROWS, n.F_MAX, n.K_CHUNKS_MAX, n.ROWS, n.LB_MAX,
                                                        n.Q4_CHUNK_WORDS, n.WB_CHUNK_WORDS, n.Y_WORDS)
    if total * 4 > MT_BYTES:
        k_fit = {}
        for rows in range(n.GROUP_ROWS_MIN, n.GROUP_ROWS_MAX + 1, n.GROUP_ROWS_MIN):
            k = n.X_K
            while k > 0:
                f = -(-(k // n.K_CHUNK) // n.ROWS)
                f += f & 1
                if arena_words(k, rows, f, k // n.K_CHUNK, n.ROWS, n.LB_MAX, n.Q4_CHUNK_WORDS, n.WB_CHUNK_WORDS, n.Y_WORDS)[4] * 4 <= MT_BYTES:
                    break
                k -= n.K_PAD
            k_fit[rows] = k
        sys.exit(f"{program}: the mem tile cannot hold the x store of STREAM_ROWS {n.STREAM_ROWS} rows x X_K {n.X_K}: the arena needs {total * 4} B "
                 f"(x {4 * x_store}, W panel {4 * w_panel}, Q4_K {4 * q_all}, y {4 * y_all}), a mem tile has {MT_BYTES} B. Largest X_K (a multiple of "
                 f"{n.K_PAD}) for STREAM_ROWS " + ", ".join(f"{r}: {k}" for r, k in k_fit.items()) + f". Lower X_K or STREAM_ROWS in {config}.")
    n.add("X_AT", 0, "Word of the x store in the arena (rows of x, a row K / 2 words apart).")
    n.add("X_STORE_WORDS", x_store, "int32 of the x store: STREAM_ROWS rows at K = X_K.")
    n.add("W_AT", x_store, "Word of the W panel in the arena (the K_CHUNKS chunks, bf16 in the MMAC order).")
    n.add("Q_AT0", x_store + w_panel, "Word of the Q4_K buffer of core 0 in the arena.")
    n.add("Q_STRIDE", n.F_MAX * n.Q4_CHUNK_WORDS, "Words between the Q4_K buffers of two cores.")
    n.add("Y_AT0", x_store + w_panel + q_all, "Word of the y slot 0 of core 0 in the arena (slot s of core r: Y_AT0 + (r LB_MAX + s) Y_WORDS).")
    n.add("ARENA_WORDS", total, "int32 of the arena (all the mem tile data memory that the image uses).")
    # Shim DMA channels and BD ids
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of the Q4_K W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    n.add("BD_GROUPS", 5, "Groups before a shim BD id is used again (3 ids a group: x, W, y).")
    # The run-time words
    n.add("MT_S2MM_X0", MT_S2MM_X[0], "Mem tile S2MM channel of x from source 0 (ONE BD).")
    n.add("MT_S2MM_X1", MT_S2MM_X[1], "Mem tile S2MM channel of x from source 1 (ONE BD).")
    n.add("MT_S2MM_Q", MT_S2MM_Q, "Mem tile S2MM channel of the Q4_K (BD r: core r).")
    n.add("MT_S2MM_WY0", MT_S2MM_WY0, "Mem tile S2MM channel of the W part and y of core 0 (core r: + r; BD 0 the W part, BD 1 + s y slot s).")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S channel of the panel W (a ring of ROWS BDs: BD r sends the part of core r; the LB passes are lock counts).")
    n.add("MT_MM2S_QX0", MT_MM2S_QX[0], "Mem tile MM2S channel of the Q4_K and x of core 0 (core r: MT_MM2S_QX[r] = 1, 2, 3, 5).")
    n.add("MT_MM2S_QX1", MT_MM2S_QX[1], "Mem tile MM2S channel of core 1.")
    n.add("MT_MM2S_QX2", MT_MM2S_QX[2], "Mem tile MM2S channel of core 2.")
    n.add("MT_MM2S_QX3", MT_MM2S_QX[3], "Mem tile MM2S channel of core 3.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y (BD s ROWS + r: the slot s of core r).")
    n.add("MT_QFREE_NAME", "dqs_mt_qfree", "The mem tile lock `Q4_K free` of core r of column c is <MT_QFREE_NAME>_<c>_<r> (start value 1).")
    n.add("MT_WFREE_NAME", "dqs_mt_wfree", "The mem tile lock `W part free` of core r of column c is <MT_WFREE_NAME>_<c>_<r> (start value LB).")
    n.add("MT_YFREE_NAME", "dqs_mt_yfree", "The mem tile lock `y free` of core r of column c is <MT_YFREE_NAME>_<c>_<r> (start value LB).")
    n.add("RTP_BUF_NAME", "dqs_rtp", "The RTP buffer (2 int32) of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dqs_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>: the host gives it after the RTP words.")
    n.add("RTP_FILL_BITS", RTP_FILL_BITS, "RTP word 0: bits of the fill (chunks the core dequantizes a panel).")
    n.add("RTP_LB_SHIFT", RTP_LB_SHIFT, "RTP word 0: shift of lb (y blocks of a panel: 1 or 2).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word 0: shift of the GLU bit.")
    n.add("RTP_STEPS_SHIFT", RTP_STEPS_SHIFT, "RTP word 0: shift of the MMAC steps of a panel (K / K_INNER).")
    n.add("RTP_ACT_SHIFT", 29, "RTP word 0: shift of 2-bit output act (0=none, 1=GELU, 2=SiLU, 3=sigmoid).")
    add_act_codes(n, "RTP_ACT_SHIFT", sigmoid=True)
    n.add("RTP_IDX_PARAMS", 0, "Index in the RTP buffer: the word fill | lb | glu | steps.")
    n.add("RTP_IDX_PANELS", 1, "Index in the RTP buffer: the panels the core runs in this call.")
    n.add("CT_BD_W0", 0, "Core DMA BD id of the first W BD of the ring (BD p: the W slot p mod 2).")
    n.add("CT_BD_Y0", n.F_MAX, "Core DMA BD id of the y BD 0 of the ring (y BD s: CT_BD_Y0 + s).")
    return n


def design(n):
    q8w = getattr(n, "Q8W", 0)
    q_ty = vector(n.Q4_CHUNK_WORDS, np.int32)
    w_ty = vector(n.WB_CHUNK_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    gu_ty = vector(n.GU_WORDS, np.int32)
    scale_ty = vector(n.SCALE_WORDS, np.int32)
    pick_ty = vector(16 if getattr(n, "Q8W", 0) else n.PICK_LANES * n.PICK_LANES // 2, np.int32)  # Q8_0: no picker
    rtp_ty = vector(2, np.int32)
    arena_ty = vector(n.ARENA_WORDS, np.int32)
    rows = range(n.ROWS)
    # The reference call (the static values of the BDs that a call does not write): K = X_K, a group of STREAM_ROWS rows. The
    # words that depend on K, on the rows of the group and on GLU are written by each call (host/dqmm_seq.hpp, stream_writes).
    k_ref, g_ref = n.X_K, n.STREAM_ROWS
    lb_ref = g_ref // n.GROUP_ROWS_MIN
    kc_ref = k_ref // n.K_CHUNK
    x_row = k_ref // 2
    blk = n.L_BLOCK * x_row
    fills = [(kc_ref * r // n.ROWS, kc_ref * (r + 1) // n.ROWS - kc_ref * r // n.ROWS) for r in rows]
    assert min(f for _, f in fills) >= 1 and max(f for _, f in fills) <= n.F_MAX

    def core_tile(ct, c, r, dq_init, dq_panel):
        """Core r of column c: L1 buffers, locks, the core body and its DMA. Q4_K and x come on stream port 1, the panel W on port 0."""
        tag = f"{c}_{r}"
        if q8w:
            # design q8w: its 17408 B q slot does not fit the Q4_K bank map below; the compiler places the buffers
            # (the layout before the 4-bank map, so its images stay as they were)
            q = buffer(ct, q_ty, name=f"dqs_q_{tag}")
            w = [buffer(ct, w_ty, name=f"dqs_w{i}_{tag}") for i in range(2)]
            y = [buffer(ct, y_ty, name=f"dqs_y{i}_{tag}") for i in range(2)]
            gu = buffer(ct, gu_ty, name=f"dqs_gu_{tag}")
            scale = buffer(ct, scale_ty, name=f"dqs_scale_{tag}")
            pick = buffer(ct, pick_ty, name=f"dqs_pick_{tag}")
            rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        else:
            # Explicit 4-bank 32 KiB Core L1 layout (AIE4 Arch Spec §4.4.1):
            # Bank 0: stack/GLU_TBL (0..4096), q (4096..13568), y0 (13568..21760), y1 (21760..29952), pick (29952..32000)
            # Bank 1: w0 (32768..65536)
            # Bank 2: w1 (65536..98304)
            # Bank 3: scale (98304..101376), gu (101376..109568), rtp (109568..109576)
            q = buffer(ct, q_ty, name=f"dqs_q_{tag}", address=4096)
            w = [buffer(ct, w_ty, name=f"dqs_w{i}_{tag}", address=32768 + i * 32768) for i in range(2)]
            y = [buffer(ct, y_ty, name=f"dqs_y{i}_{tag}", address=13568 + i * 8192) for i in range(2)]
            gu = buffer(ct, gu_ty, name=f"dqs_gu_{tag}", address=101376)  # the tile of the leaf (GLU); only the kernel uses it
            scale = buffer(ct, scale_ty, name=f"dqs_scale_{tag}", address=98304)
            pick = buffer(ct, pick_ty, name=f"dqs_pick_{tag}", address=29952)
            rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r), address=109568)
        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=2)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=Q8W_STACK_BYTES if q8w else STACK_BYTES)
        def _():
            dq_init(pick)  # one time: the rounding mode and the picker matrix of the dequant
            for _ in range_(sys.maxsize):  # one iteration a panel: the kernel waits for `go` at the start of a call
                dq_panel(rtp, q, w[0], w[1], y[0], y[1], gu, scale, pick,
                         *[constant(CORE_LOCK_BASE + i) for i in (LOCK_W_PROD, LOCK_W_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO)])

        @mem(ct)
        def _(block):
            # The ring [W_0 .. W_(F_MAX - 1), Y_0, Y_1]. A call starts it at W_(F_MAX - fill) and closes it there (host).
            dma_chains(block, [
                Chain(DMAChannelDir.MM2S, CT_MM2S_WY,
                      [Bd(w[p % 2], w_cons, w_prod) for p in range(n.F_MAX)] + [Bd(y[s], y_cons, y_prod) for s in range(2)]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: the arena and the chains. The static values are those of the reference call."""
        ar = buffer(mt, arena_ty, name=f"dqs_mt_arena_{c}")  # the first buffer: word 0 of the mem tile (the host writes addresses)
        q_free = [lock(mt, init=1, sym_name=f"{n.MT_QFREE_NAME}_{c}_{r}") for r in rows]
        q_ready = [lock(mt, init=0) for _ in rows]
        # the W part of core r: its write takes LB free and gives LB ready; a send takes one ready, gives one free (LB: a number of the call)
        w_free = [lock(mt, init=lb_ref, sym_name=f"{n.MT_WFREE_NAME}_{c}_{r}") for r in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=lb_ref, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0) for _ in rows]
        src_words = g_ref // n.X_SRC * x_row

        def q_bd(r, free, ready):
            return Bd(ar, free, ready, offset=n.Q_AT0 + r * n.Q_STRIDE, length=fills[r][1] * n.Q4_CHUNK_WORDS)

        def w_at(r):
            return n.W_AT + fills[r][0] * n.WB_CHUNK_WORDS, fills[r][1] * n.WB_CHUNK_WORDS

        def y_at(r, s):
            return n.Y_AT0 + (r * n.LB_MAX + s) * n.Y_WORDS

        def x_bd(s, r):  # block s ROWS + r of the reference group, as the leaf reads it: step by step, each step the 64 rows of its 32 k
            at = n.X_AT + (s * n.ROWS + r) * blk if s < lb_ref else n.X_AT
            return Bd(ar, None, None, offset=at, length=blk, sizes=(k_ref // n.K_INNER, 2, 32, n.K_INNER // 2),
                      strides=(n.K_INNER // 2, 32 * x_row, x_row, 1))

        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_X[s], [Bd(ar, None, None, offset=n.X_AT + s * src_words, length=src_words)])
                  for s in range(n.X_SRC)]
        chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Q, [q_bd(r, q_free[r], q_ready[r]) for r in rows]))
        for r in rows:
            at, length = w_at(r)
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_WY0 + r,
                                [Bd(ar, w_free[r], w_ready[r], acquire_count=lb_ref, release_count=lb_ref, offset=at, length=length)] +
                                [Bd(ar, y_free[r], y_ready[r], offset=y_at(r, s), length=n.Y_WORDS) for s in range(n.LB_MAX)]))
        # The LB passes of a panel are lock counts (the part write gives LB `ready`), not more BDs: a ring of ROWS BDs
        sends = []
        for r in rows:
            at, length = w_at(r)
            sends.append(Bd(ar, w_ready[r], w_free[r], offset=at, length=length))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, sends))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_QX[r],
                         [q_bd(r, q_ready[r], q_free[r])] + [x_bd(s, r) for s in range(n.LB_MAX)]) for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                            [Bd(ar, y_ready[r], y_free[r], offset=y_at(r, s), length=n.Y_WORDS) for s in range(n.LB_MAX) for r in rows]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        dq_init = external_func("dq_init", inputs=[pick_ty], link_with=obj)
        dq_panel = external_func("dq_panel_dyn", inputs=[rtp_ty, q_ty, w_ty, w_ty, y_ty, y_ty, gu_ty, scale_ty, pick_ty] + [np.int32] * 5,
                                 link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in rows] for c in range(n.COLS)]

        # The task-complete tokens of each column go to the controller of column 0 (packet id = column), on the
        # two Control32 channels. Make all token flows before the launch routes.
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
                core_tile(cores[c][r], c, r, dq_init, dq_panel)
            mem_tile(mems[c], c)
            for s in range(n.X_SRC):  # one stream of a source to the 3 mem tiles
                dma_flow(shims[s], n.SHIM_X, mems[c], MT_S2MM_X[s])
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_Q)
            for r in rows:
                flow(mems[c], WireBundle.DMA, MT_MM2S_W, cores[c][r], WireBundle.Core, CORE_PORT_W)
                flow(mems[c], WireBundle.DMA, MT_MM2S_QX[r], cores[c][r], WireBundle.Core, CORE_PORT_QX)
                dma_flow(cores[c][r], CT_MM2S_WY, mems[c], MT_S2MM_WY0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        # The host makes the sequence (host/dqmm_seq.hpp). With no sequence, aiebu-asm crashes on the full ELF
        # of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program=PROGRAM, q8w=0):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the config (TOML); default dqmm/config.toml")
    ap.add_argument("--header", metavar="PATH", help=f"write {program}_params.hpp to PATH, not the design")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config, q8w)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main()
