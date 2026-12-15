#
# mvm/iron/mvm_design.py -- y = W x, W in Q4_K chunks (design bf16), bf16 (design bf16w), Q8_0 (design q8w) or
# MX33 (design mxw), on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mvm design. It is the only place of the numbers.

  python3 mvm_design.py [--config PATH]                 print the design (MLIR)
  python3 mvm_design.py [--config PATH] --header PATH   write mvm_params.hpp

The config (default mvm/config.toml) has the model numbers: D, X_K (the largest K), EPS.
This file adds the design numbers. The kernel (kernel/mvm_core.hpp,
kernel/q4k_kernel.hpp) and the host (host/mvm_seq.hpp) include
<program>_params.hpp. Do not write its numbers again in C++.

Programs (PROGRAMS): mvm; mvm_glu (iron/mvm_glu_design.py), where each
64-row panel of W is [32 gate | 32 up] rows and its y is the 32 values
h = bf16(bf16(act(gate)) up) (the dense MLP's gate | up).
Design bf16w: mvm_bf16w and mvm_bf16w_glu, the same dataflow with bf16 W in
mm's packed layout ([M / 64 panels][K / 32 steps][64 n][32 k], knob W_BF16):
a chunk is STEPS steps (CHUNK_K = 128 k, 16 KiB), one MMAC a step, no dequant.
Design q8w: mvm_q8w and mvm_q8w_glu, the same dataflow with Q8_0 W (knob W_Q8): a chunk is 64 rows x 256 k,
d fp16 [BLOCKS][64 rows] then q int8 [BLOCKS][64 rows][32 k] (17408 B); one MMAC a block (kernel/mvm_core.hpp, asm
leaf kernel/asm/q8_blocks.s).
Design mxw: mvm_mxw and mvm_mxw_glu, the same dataflow with MX33 W (knob W_MX): a chunk (tile) is 64 rows x
256 k, [kp 2][n 64][132 B] (16896 B; the bytes dqmm mxw reads); x is made MX33 on the cores and the MX MMAC runs
MX x MX (kernel/mvm_core.hpp).

Activation: the RTP word has a 2-bit field ACT for the launch (the same for all
segments). ACT_NONE (0): y as it is (mvm), or gate x up (mvm_glu). ACT_GELU (1):
y = GELU(y), tanh form, or GELU(gate) x up. ACT_SILU (2): the same with silu.
The codes are the ones of mm (common/act_codes.py).

y[M] = W[M x K] x[K]. W is in Q4_K chunks of PANEL_ROWS rows x CHUNK_K k
(CHUNK_WORDS int32). A panel is PANEL_ROWS rows of y. The panels go in
rounds of ROWS. Round g goes to column g % COLS; core r does panel r of
each round of its column. Per column:

  shim MM2S SHIM_X --(packet PKT_X, broadcast)--> core 0..3 S2MM CT_S2MM_X:
                  the x slot, one time a launch (all cores, also with 0 panels)
  shim MM2S r --> mem S2MM MT_S2MM_W[r]: the W chunks of row r
              into the 2 mem slots (ping-pong) --> mem MM2S MT_MM2S_W[r] --> core r
              S2MM CT_S2MM_W: the chunks into w0, w1, w0, ...
              (row SHIM_X: packet PKT_W[SHIM_X], behind x on that channel; each other row: a circuit)
  core r MM2S CT_MM2S_Y --> mem S2MM MT_S2MM_Y[r] --> mem MM2S MT_MM2S_Y
                            (core by core, round by round) --> shim S2MM SHIM_Y
              (core 0_0: packet PKT_Y[0], its port also sends [x | h']; each other core: a circuit)

A packet flow is used only where one DMA channel sends two streams. A packet that
stalls holds its switch arbiter, and W stalls until the core has x. With W of
row 3 and x on one arbiter of the mem tile, each launch hung when the W packet
came before the last x packet (HW 2026-11-19, mvm/NOTES.md section 7).

Norm mode (K = D): the x slot has [h | r | norm w]. Each core makes x =
rmsnorm(h + r) w and h' = h + r in its slot (the arithmetic of rms_add).
The core with the RTP xh bit (the host sets it on core 0_0 in norm mode)
sends [x | h'] at the end of its launch, in pieces of Y_LEN bf16 through its y
slot (a core tile has one DMA MM2S channel):

  core 0_0 MM2S CT_MM2S_Y --(packet PKT_XH)--> shim 0 S2MM SHIM_XH

The kernel writes a packet header (PKT_Y[r] or PKT_XH) in the word before the
data of the y slot (Y_HDR_IDX). The y BD of core 0_0 sends header + data (the
BD has no packet of its own): y and [x | h'] of core 0_0 leave on one port, so
the router needs only 4 south ports there (with a separate XH port it put a y
on the 32-bit network). The y BD of each other core sends the data only.
The shim S2MM does not finish on TLAST (FoT off, spec 3.5.4.1 p.134): the
pieces fill the one XH BD.

The mem tile switch connects a port to some S2MM channels only (AIE4 spec
Figure 6-7): from the shim (south 0..3) S2MM {0,2,3} {1,2,3} {4,6,7} {5,6,7};
from the cores (north 0..3) {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7}. MM2S 4
and 9 reach one north port only. Other channels send a flow through the shim
or on the 32-bit network (4 B a cycle).

Locks (counting semaphores), with their ids:
  core: 0 w prod (init 2: two W slots)        1 w cons (init 0)
        2 x prod (init 1)                     3 x cons (init 0)
        4 y prod (init 1)                     5 y cons (init 0)
  mem:  2 + 2 r + i   y free of core r, slot i (init 1)
        10 + 2 r + i  y full of core r, slot i (init 0)
        18 + 2 r + i  W free of row r, slot i (init 1)
        26 + 2 r + i  W full of row r, slot i (init 0)

The two W slots of a core are in different banks (w0 bank 1, w1 bank 2):
the DMA writes one while the kernel reads the other.

Data types: bf16 for x, y, [x | h'] and the picker; uint8 for the Q4_K
bytes (W); int32 for the RTP and ping-pong words. A BD length is
in elements of its buffer type.

`make trace` (--trace-size N > 0): no launch routes, the trace units of
all cores and mem tiles, and a runtime sequence of one plain call
(TRACE_M x TRACE_K; host/trace_mvm.cpp runs it). Else the host makes the
sequence (host/mvm_seq.hpp).

The kernel does the core locks but the x cons lock (the core body takes it:
it starts the launch). The core body gives the kernel the lock values
(CORE_LOCK_BASE + lock id).

A launch: the host writes the RTP word of each core of a column (one packed
word: chunks, panels, act, norm, xh), then sends x. The core body waits for x (the
x cons lock), then calls the kernel, which reads the word. There is no RTP
lock. A column with no round gets no x.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_W is the W slot of
the next chunk. The core sets the words to 0 (zero_int32) one time, before
its launch loop: the BD chains also start at slot 0 only when the DMA starts.
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Numbers, core_name
from aie4_hw import CORE_LOCK_BASE
from act_codes import ACT_BITS, add_act_codes  # common/act_codes.py: the codes of act (the same as mm)

BF16 = np.dtype[bfloat16]
U8 = np.dtype[np.uint8]
I32 = np.dtype[np.int32]

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: K of norm mode."),
    "X_K": (int, "K of the x store: the largest K. K of a call is a multiple of CHUNK_K, at most X_K (any size: X_LEN = max(3 D, X_K))."),
    "EPS": (float, "Epsilon of the RMS norm in norm mode."),
}

FIRST_ROW = 2  # array row of the first core
# The kernel keeps X_K / CHUNK_K q4k::XChunk on the stack: 12 KiB holds X_K 6144 (aiecc measured X_K 9216 at
# 14464 B, 2026-11-16); above 6144, 1 KiB more for each 1024 of X_K (stack_bytes()).
STACK_BYTES = 12288
STACK_BYTES_BF16W = 2048  # the bf16w kernel keeps nothing of X_K on the stack


def stack_bytes_q8(x_k):
    """q8w: x 2^k (X_K bf16), the block sums (X_K / 32 fp32) and y of a panel (64 fp32) on the stack, + 2 KiB,
    in whole KiB."""
    return -(-(2048 + 2 * x_k + 4 * (x_k // 32) + 256) // 1024) * 1024


def stack_bytes_mx(x_k):
    """mxw: x_mx (X_K / 64 units of XMX_UNIT_BYTES, + 128 B of store-FIFO tail) on the stack, + 3 KiB, in whole KiB."""
    return -(-(3072 + 72 * (x_k // 64) + 128) // 1024) * 1024


def stack_bytes(x_k):
    return STACK_BYTES + 1024 * max(0, -(-(x_k - 6144) // 1024))
# A key of an old config and its new name: the config reader says "K_MAX is now X_K".
RENAMED = {"K_MAX": "X_K"}

# Core DMA channels
CT_S2MM_X = 0
CT_S2MM_W = 1
CT_MM2S_Y = 0  # the only core MM2S channel: y, and [x | h'] of core 0_0

# Mem tile DMA channels (see the switch notes above)
MT_S2MM_W = (0, 1, 4, 5)  # W of row r (from shim MM2S r, south port r)
MT_S2MM_Y = (2, 3, 6, 7)  # y of core r
MT_MM2S_W = (0, 1, 2, 3)  # W of row r to core r
MT_MM2S_Y = 4

# Core lock ids (the kernel gets CORE_LOCK_BASE + id of the first 6)
LOCK_W_PROD, LOCK_W_CONS, LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS = range(6)

# Mem tile lock ids (+ 2 r + i)
MT_LOCK_Y_FREE, MT_LOCK_Y_FULL = 2, 10
MT_LOCK_W_FREE, MT_LOCK_W_FULL = 18, 26


# The knobs of each program: (GLU, W format: 0 Q4_K, 1 bf16 (W_BF16), 2 Q8_0 (W_Q8), 3 MX33 (W_MX))
PROGRAMS = {"mvm": (0, 0), "mvm_glu": (1, 0), "mvm_bf16w": (0, 1), "mvm_bf16w_glu": (1, 1),
            "mvm_q8w": (0, 2), "mvm_q8w_glu": (1, 2), "mvm_mxw": (0, 3), "mvm_mxw_glu": (1, 3)}


def make_numbers(config, program):
    n = Numbers(program, f"mvm/iron/{program}_design.py")
    n.load_config(config, CONFIG, RENAMED)
    n.add("PROGRAM", program, "The name of this program in the package.")
    glu, w_fmt = PROGRAMS[program]
    w_bf16, w_q8, w_mx = int(w_fmt == 1), int(w_fmt == 2), int(w_fmt == 3)
    n.add("GLU", glu, "1: a panel is [PANEL_ROWS / 2 gate | PANEL_ROWS / 2 up] rows; y is h = act(g) u.")
    n.add("W_BF16", w_bf16, "1: W is bf16 in mm's packed layout (design bf16w); 0: Q4_K chunks.")
    if w_q8:  # only in the q8w headers: the bf16 and bf16w headers stay as they were
        n.add("W_Q8", 1, "1: W is Q8_0 in the packed chunks of design q8w (W_BF16 is 0).")
    if w_mx:  # only in the mxw headers
        n.add("W_MX", 1, "1: W is MX33 in the packed tiles of design mxw (W_BF16 is 0).")
    add_act_codes(n, "RTP act field", none_note=" (mvm: y; mvm_glu: h = g u)", sigmoid=True)
    n.add("PANEL_ROWS", 64, "Rows of a panel and of a chunk (the MMAC lanes).")
    if w_mx:
        # The packed MX33 tile (also read by dqmm mxw): [kp 2][PANEL_ROWS n][UNIT_BYTES]
        n.add("TILE_K", 32, "k of an MX33 block (one E).")
        n.add("CHUNK_K", 256, "k of a chunk (tile): the K granule of a call.")
        n.add("UNIT_BYTES", 132, "Bytes of a unit: 4 MX33 blocks = 128 k of one row (one staging row of the MX MMAC).")
        n.add("CHUNK_WORDS", 2 * n.PANEL_ROWS * n.UNIT_BYTES // 4, "int32 of a chunk (16896 B).")
        n.add("XMX_UNIT_BYTES", 72, "Bytes of 64 values of x_mx as the core's MX store writes them (read back as "
              "the MMAC A operand).")
    elif w_q8:
        # The packed Q8_0 chunk (also read by dqmm q8w): d fp16 [BLOCKS][PANEL_ROWS], q int8 [BLOCKS][PANEL_ROWS][TILE_K]
        n.add("TILE_K", 32, "k of a Q8_0 block (one d) and of an MMAC.")
        n.add("CHUNK_K", 256, "k of a chunk: the K granule of a call.")
        n.add("BLOCKS", n.CHUNK_K // n.TILE_K, "Q8_0 blocks of a chunk row.")
        n.add("Q_OFF", 2 * n.BLOCKS * n.PANEL_ROWS, "Byte offset of q in a chunk (after the fp16 d).")
        n.add("Q_BLOCK_BYTES", n.PANEL_ROWS * n.TILE_K, "Bytes of the q of one block (64 rows x 32 k).")
        n.add("CHUNK_WORDS", (n.Q_OFF + n.BLOCKS * n.Q_BLOCK_BYTES) // 4, "int32 of a chunk (17408 B).")
        n.add("X_EXP_TOP", 247, "The kernel scales x by 2^k, k = X_EXP_TOP - exponent(max |x|) (clamped to "
              "X_SHIFT_MIN..X_SHIFT_MAX): max |x 2^k| < 2^121.")
        n.add("X_SHIFT_MIN", 6, "Least k of the x scale.")
        n.add("X_SHIFT_MAX", 126, "Largest k of the x scale.")
    elif w_bf16:
        # mm's packed layout: a panel is [K / TILE_K steps][PANEL_ROWS n][TILE_K k] bf16
        n.add("TILE_K", 32, "k of a step (the MMAC depth): a step is [PANEL_ROWS n][TILE_K k] bf16, 4 KiB.")
        n.add("CHUNK_K", 128, "k of a chunk (STEPS steps, 16 KiB): the K granule of a call.")
        n.add("STEPS", n.CHUNK_K // n.TILE_K, "Steps (MMACs) of a chunk.")
        n.add("STEP_LEN", n.PANEL_ROWS * n.TILE_K, "bf16 of a step.")
        n.add("CHUNK_WORDS", n.PANEL_ROWS * n.CHUNK_K // 2, "int32 of a chunk.")
    else:
        # The Q4_K chunk (q4nx/aie4/q4k_chunk.hpp)
        n.add("TILE_K", 32, "k of a group (the MMAC depth).")
        n.add("CHUNK_K", 256, "k of a chunk (one super-block).")
        n.add("TILES", n.CHUNK_K // n.TILE_K, "Groups of a chunk.")
        n.add("CHUNK_WORDS", 2368, "int32 of a chunk: s | m | S | M, then q.")
        n.add("SM_WORDS", 320, "int32 of the s | m | S | M part of a chunk.")
        n.add("Q_WORDS", n.CHUNK_WORDS - n.SM_WORDS, "int32 of the q part of a chunk (after s | m | S | M).")
        n.add("S_OFF", 1024, "Byte offset of the bf16 S of the rows in a chunk (the s | m bytes come first).")
        n.add("M_OFF", 1152, "Byte offset of the bf16 M of the rows in a chunk.")
        n.add("STAGE_BYTES", 64, "Bytes of a staging insert (and of a q load).")
        n.add("SM_INSERTS", n.S_OFF // n.STAGE_BYTES, "Staging inserts of the s | m bytes of a chunk.")
        n.add("Q_GROUP_READS", n.PANEL_ROWS * n.TILE_K // 2 // n.STAGE_BYTES, "64-byte loads of the q of a group.")
        n.add("PICK_LANES", 32, "Rows (and lanes) of the picker matrix (bf16).")
        assert n.Q_WORDS * 4 == n.TILES * n.Q_GROUP_READS * n.STAGE_BYTES
    # x and y
    n.add("X_LEN", max(3 * n.D, n.X_K),
          "bf16 of the x slot: [h | r | w] in norm mode (then padding when X_K > 3 D); else x, sent again to fill the slot.")
    n.add("XH_LEN", 2 * n.D, "bf16 of [x | h'] (norm mode).")
    n.add("Y_LEN", n.PANEL_ROWS // (2 if n.GLU else 1), "bf16 of the y of a panel (and of an [x | h'] piece).")
    n.add("Y_DATA_OFFSET", 64, "bf16 offset of the data in the core y slot (128-byte aligned).")
    n.add("Y_HDR_IDX", n.Y_DATA_OFFSET // 2 - 1, "int32 index of the packet header in the core y slot (the word before the data).")
    n.add("Y_SLOT_LEN", n.Y_DATA_OFFSET + n.Y_LEN, "bf16 of the core y slot.")
    assert n.XH_LEN % n.Y_LEN == 0
    assert n.X_K % (2 * n.CHUNK_K) == 0 and n.D % (2 * n.CHUNK_K) == 0
    # RTP buffer of a core (int32): the host writes it for each launch
    # One packed word: one register write a core a launch. The host writes it before it sends x.
    n.add("RTP_IDX_PARAMS", 0, "Index in the RTP buffer: the packed parameters of the launch.")
    n.add("RTP_PANELS_OFFSET", 8, "Bit offset in the RTP word: the panels of this core. Below it: the chunks of a panel (K / CHUNK_K).")
    n.add("RTP_ACT_OFFSET", 26, "Bit offset in the RTP word: the activation (ACT_NONE, ACT_GELU, ACT_SILU, ACT_SIGMOID), ACT_BITS = 2 bits.")
    n.add("RTP_NORM_OFFSET", 28, "Bit offset in the RTP word: 1 in norm mode, else 0.")
    n.add("RTP_XH_OFFSET", 29, "Bit offset in the RTP word: 1 on core 0_0 in norm mode: it sends [x | h'].")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "mv_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    assert n.X_K // n.CHUNK_K < 1 << n.RTP_PANELS_OFFSET
    assert n.RTP_ACT_OFFSET + ACT_BITS == n.RTP_NORM_OFFSET
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_W", 0, "Index in the ping-pong buffer: the W slot of the next chunk.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    # Shim DMA channels, packet ids and BDs
    n.add("SHIM_X", 0, "Shim MM2S channel of the x broadcast (W of row 0 follows on it).")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    n.add("SHIM_XH", 1, "Shim S2MM channel of [x | h'] (column 0).")
    n.add("PKT_X", 3, "Packet id of the x broadcast (shim MM2S SHIM_X to all cores of the column).")
    n.add("PKT_W", (4, 5, 7, 15), "Packet id of the W of row r. Only row SHIM_X sends it (W follows x on that "
          "channel); each other row is a circuit.")
    n.add("PKT_XH", 6, "Packet id of [x | h'] (core 0_0 MM2S CT_MM2S_Y to shim 0 S2MM SHIM_XH).")
    n.add("PKT_Y", (8, 9, 10, 11), "Packet id that the kernel of row r writes in its y header. Only core 0_0 "
          "sends the header; the y of each other core is a circuit.")
    # BDs 0..15: MM2S 0, 1 and S2MM 0; BDs 16..31: MM2S 2, 3 and S2MM 1 (AIE4 spec S0512).
    n.add("SHIM_BD_X", 0, "First shim BD of the x slot (at most 4 BDs).")
    n.add("SHIM_BD_DEPTH", 2, "BDs in rotation (and in the queue) per W and y channel. 3 and 4 hang at large shapes.")
    n.add("SHIM_BD_W", (4, 8, 16, 20), "First shim BD of the W of MM2S r (SHIM_BD_DEPTH BDs).")
    n.add("SHIM_BD_Y", 12, "First shim BD of y (SHIM_BD_DEPTH BDs).")
    n.add("SHIM_BD_XH", 28, "Shim BD of [x | h'].")
    # make trace: the call of the design's own sequence (host/trace_mvm.cpp)
    n.add("TRACE_M", 8192, "M of the traced call (plain mode).")
    n.add("TRACE_K", n.X_K, "K of the traced call (plain mode).")
    return n


def bd(buf, length, acq, rel, nxt, offset=0, value_to_acquire=1, value_to_release=1, packet=None):
    """One BD: acquire `acq`, move `length` elements of `buf` from `offset`,
    release `rel`, then go to block `nxt`. packet = (type, id): an MM2S BD
    sends one packet."""
    use_lock(acq, LockAction.AcquireGreaterEqual, value=value_to_acquire)
    dma_bd(buf, offset=offset, transfer_len=length, packet=packet)
    use_lock(rel, LockAction.Release, value=value_to_release)
    next_bd(nxt)


def chain(block, at, direction, channel, bds):
    """A channel: dma_start in block[at], then one block a BD (args of bd()
    without nxt). The last BD goes to the first BD. Gives the next free block.
    block[0] is the entry block (the first channel: at = 0)."""
    first = at + 1
    if at == 0:
        dma_start(direction, channel, dest=block[first], chain=block[first + len(bds)])
    else:
        with block[at]:
            dma_start(direction, channel, dest=block[first], chain=block[first + len(bds)])
    for i, args in enumerate(bds):
        with block[first + i]:
            bd(*args[:4], block[first + i + 1 if i + 1 < len(bds) else first], **args[4])
    return first + len(bds)


def design(n, trace_size=0):
    chunk_bytes = 4 * n.CHUNK_WORDS
    q8 = getattr(n, "W_Q8", 0)
    mx = getattr(n, "W_MX", 0)
    q4k = not n.W_BF16 and not q8 and not mx

    w_ty = np.ndarray[(chunk_bytes,), U8]
    x_ty = np.ndarray[(n.X_LEN,), BF16]
    y_ty = np.ndarray[(n.Y_SLOT_LEN,), BF16]  # [pad | header | y]
    pick_ty = np.ndarray[(n.PICK_LANES * n.PICK_LANES,), BF16] if q4k else None
    rtp_ty = np.ndarray[(n.RTP_LEN,), I32]
    pp_ty = np.ndarray[(n.PP_LEN,), I32]
    mt_y_ty = np.ndarray[(n.ROWS * n.Y_LEN,), BF16]     # one y panel of each core
    mt_w_ty = np.ndarray[(n.ROWS * chunk_bytes,), U8]   # one W chunk of each row

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        mvm = external_func("mvm_core", inputs=[w_ty, w_ty, x_ty, y_ty, rtp_ty] + ([pick_ty] if q4k else []) +
                            [pp_ty] + [np.int32] * 6, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        if q4k:
            make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0
        # (uC 0; packet id = column), on the two Control32 channels (shim BDs
        # 16..31 report on channel 1): the sequence runs on uC 0 only. Make all token
        # flows before the launch routes: when they are mixed, the router finds no routing.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            # ---- Core r of column c ----
            for r in range(n.ROWS):
                ct = cores[c][r]
                tag = f"{c}_{r}"
                w = [buffer(ct, w_ty, name=f"mv_w{i}_{tag}", mem_bank=1 + i) for i in range(2)]
                xl = buffer(ct, x_ty, name=f"mv_x_{tag}", mem_bank=3)
                y = buffer(ct, y_ty, name=f"mv_y_{tag}", mem_bank=3)
                pick = [buffer(ct, pick_ty, name=f"mv_pick_{tag}", mem_bank=3)] if q4k else []
                rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
                pp = buffer(ct, pp_ty, name=f"mv_pp_{tag}")

                w_prod = lock(ct, lock_id=LOCK_W_PROD, init=2)
                w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
                x_prod = lock(ct, lock_id=LOCK_X_PROD, init=1)
                x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
                y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=1)
                y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

                @core(ct, stack_size=stack_bytes(n.X_K) if q4k else (stack_bytes_q8(n.X_K) if q8 else
                                                                    (stack_bytes_mx(n.X_K) if mx else STACK_BYTES_BF16W)))
                def _():
                    zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
                    if q4k:
                        make_pick(pick[0])
                    for _ in range_(sys.maxsize):  # one iteration a launch: x starts it (the RTP word is there)
                        use_lock(x_cons, LockAction.AcquireGreaterEqual, value=1)
                        mvm(w[0], w[1], xl, y, rtp, *pick, pp,
                            *[constant(CORE_LOCK_BASE + i) for i in
                              (LOCK_W_PROD, LOCK_W_CONS, LOCK_X_PROD, LOCK_Y_PROD, LOCK_Y_CONS)],
                            constant(n.PKT_Y[r]))

                # S2MM CT_S2MM_X: the x slot, one time a launch. S2MM CT_S2MM_W: w0, w1, w0, ...
                # MM2S CT_MM2S_Y: core 0_0 sends [header | y] (or an [x | h'] piece), the header written by the kernel;
                # each other core sends y only (a circuit)
                @mem(ct)
                def _(block):
                    at = chain(block, 0, DMAChannelDir.S2MM, CT_S2MM_X, [(xl, n.X_LEN, x_prod, x_cons, {})])
                    at = chain(block, at, DMAChannelDir.S2MM, CT_S2MM_W,
                               [(w[i], chunk_bytes, w_prod, w_cons, {}) for i in range(2)])
                    at = chain(block, at, DMAChannelDir.MM2S, CT_MM2S_Y,
                               [(y, n.Y_LEN + 2, y_cons, y_prod, {"offset": n.Y_DATA_OFFSET - 2}) if c == 0 and r == 0
                                else (y, n.Y_LEN, y_cons, y_prod, {"offset": n.Y_DATA_OFFSET})])
                    with block[at]:
                        EndOp()

            # ---- The mem tile of column c ----
            mt = mems[c]
            rows = range(n.ROWS)
            mt_y = [buffer(mt, mt_y_ty, name=f"mv_mt_y{i}_{c}") for i in range(2)]
            y_free = [[lock(mt, lock_id=MT_LOCK_Y_FREE + 2 * r + i, init=1) for i in range(2)] for r in rows]
            y_full = [[lock(mt, lock_id=MT_LOCK_Y_FULL + 2 * r + i, init=0) for i in range(2)] for r in rows]
            mt_w = [buffer(mt, mt_w_ty, name=f"mv_mt_w{i}_{c}") for i in range(2)]
            w_free = [[lock(mt, lock_id=MT_LOCK_W_FREE + 2 * r + i, init=1) for i in range(2)] for r in rows]
            w_full = [[lock(mt, lock_id=MT_LOCK_W_FULL + 2 * r + i, init=0) for i in range(2)] for r in rows]

            # S2MM MT_S2MM_W[r] / MM2S MT_MM2S_W[r]: the W chunk of row r in mt_w0, mt_w1, ...
            # S2MM MT_S2MM_Y[r]: y slice r of mt_y0, mt_y1, ...
            # MM2S MT_MM2S_Y: y of core 0..3 of mt_y0, then of mt_y1, ...
            @memtile_dma(mt)
            def _(block):
                at = 0
                for r in rows:
                    at = chain(block, at, DMAChannelDir.S2MM, MT_S2MM_W[r],
                               [(mt_w[i], chunk_bytes, w_free[r][i], w_full[r][i], {"offset": r * chunk_bytes})
                                for i in range(2)])
                    at = chain(block, at, DMAChannelDir.MM2S, MT_MM2S_W[r],
                               [(mt_w[i], chunk_bytes, w_full[r][i], w_free[r][i], {"offset": r * chunk_bytes})
                                for i in range(2)])
                for r in rows:
                    at = chain(block, at, DMAChannelDir.S2MM, MT_S2MM_Y[r],
                               [(mt_y[i], n.Y_LEN, y_free[r][i], y_full[r][i], {"offset": r * n.Y_LEN})
                                for i in range(2)])
                at = chain(block, at, DMAChannelDir.MM2S, MT_MM2S_Y,
                           [(mt_y[i], n.Y_LEN, y_full[r][i], y_free[r][i], {"offset": r * n.Y_LEN})
                            for i in range(2) for r in rows])
                with block[at]:
                    EndOp()

            # ---- Flows of column c ----
            # A packet only where one DMA channel sends two streams (x, then W of row SHIM_X; y and [x | h'] of
            # core 0_0). Else a circuit: a stalled packet holds its switch arbiter (W stalls until the core has x).
            packetflow(n.PKT_X, shims[c], WireBundle.DMA, n.SHIM_X,
                       [{"dest": ct, "port": WireBundle.DMA, "channel": CT_S2MM_X} for ct in cores[c]])
            for r in rows:
                ct = cores[c][r]
                if r == n.SHIM_X:
                    packetflow(n.PKT_W[r], shims[c], WireBundle.DMA, r,
                               [{"dest": mt, "port": WireBundle.DMA, "channel": MT_S2MM_W[r]}])
                else:
                    flow(shims[c], WireBundle.DMA, r, mt, WireBundle.DMA, MT_S2MM_W[r])
                flow(mt, WireBundle.DMA, MT_MM2S_W[r], ct, WireBundle.DMA, CT_S2MM_W)
                if c == 0 and r == 0:
                    packetflow(n.PKT_Y[r], ct, WireBundle.DMA, CT_MM2S_Y,
                               [{"dest": mt, "port": WireBundle.DMA, "channel": MT_S2MM_Y[r]}])
                else:
                    flow(ct, WireBundle.DMA, CT_MM2S_Y, mt, WireBundle.DMA, MT_S2MM_Y[r])
            flow(mt, WireBundle.DMA, MT_MM2S_Y, shims[c], WireBundle.DMA, n.SHIM_Y)
            if c == 0:
                packetflow(n.PKT_XH, cores[0][0], WireBundle.DMA, CT_MM2S_Y,
                           [{"dest": shims[0], "port": WireBundle.DMA, "channel": n.SHIM_XH}])

        if not trace_size:
            # The host makes the sequence (host/mvm_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(np.ndarray[(1,), I32])
            def sequence(_unused):
                pass
            return

        # ---- make trace: the units, and one plain call (a copy of host/mvm_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0 only (9 units, ids 12..20): the design uses ids 0..11, 32 ids in all.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_W[0], MT_MM2S_W[0]), first_packet_id=12)
        M, K = n.TRACE_M, n.TRACE_K
        chunks = K // n.CHUNK_K
        panel_words = chunks * n.CHUNK_WORDS
        total = M // (n.PANEL_ROWS * n.ROWS)  # rounds; round g goes to column g % COLS
        reps, pad_len = n.X_LEN // K, n.X_LEN % K  # x copies in the slot, then padding to fill it
        for c in range(n.COLS):
            for r in rows:
                shim_dma_allocation(f"mv_shim_mm2s{r}_{c}", shims[c], DMAChannelDir.MM2S, r)
            shim_dma_allocation(f"mv_shim_s2mm_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_Y)

        @runtime_sequence(np.ndarray[(K,), BF16], np.ndarray[(M // n.PANEL_ROWS * panel_words,), I32],
                          np.ndarray[(M * n.Y_LEN // n.PANEL_ROWS,), BF16])
        def sequence(x, w, y):
            ptrace.start_traces(trace_size, traces)
            # the packed RTP word of each core, then x to all cores of the column (x starts the cores)
            for c in range(n.COLS):
                for r in rows:
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, r), n.RTP_IDX_PARAMS,
                                  chunks | (total // n.COLS + (total % n.COLS > c)) << n.RTP_PANELS_OFFSET)
                ch = f"mv_shim_mm2s0_{c}"
                pkt = (0, n.PKT_X)
                npu_dma_memcpy_nd(metadata=ch, bd_id=n.SHIM_BD_X, mem=x, sizes=[1, 1, reps, K],
                                  strides=[0, 0, 0, 1], packet=pkt)
                if pad_len:
                    npu_dma_memcpy_nd(metadata=ch, bd_id=n.SHIM_BD_X + 1, mem=x, sizes=[1, 1, 1, pad_len],
                                      packet=pkt)
            # Per round: one W BD a row (one panel, no token; a packet on row SHIM_X only), then one y BD
            # (ROWS panels, with a token).
            # SHIM_BD_DEPTH BDs in rotation: the y token of round g - SHIM_BD_DEPTH frees the BD ids of round g.
            dep = n.SHIM_BD_DEPTH
            y_ch = [f"mv_shim_s2mm_y_{c}" for c in range(n.COLS)]
            w_ch = [[f"mv_shim_mm2s{r}_{c}" for r in rows] for c in range(n.COLS)]
            y_q, y_pp = [0] * n.COLS, [0] * n.COLS
            w_pp = [[0] * n.ROWS for _ in range(n.COLS)]
            for g in range(total):
                c = g % n.COLS
                if y_q[c] == dep:
                    npu_dma_wait(y_ch[c])
                    y_q[c] -= 1
                for r in rows:
                    npu_dma_memcpy_nd(metadata=w_ch[c][r], bd_id=n.SHIM_BD_W[r] + w_pp[c][r], mem=w,
                                      offsets=[0, 0, 0, (g * n.ROWS + r) * panel_words],
                                      sizes=[1, 1, 1, panel_words], packet=(0, n.PKT_W[r]) if r == n.SHIM_X else None)
                    w_pp[c][r] = (w_pp[c][r] + 1) % dep
                npu_dma_memcpy_nd(metadata=y_ch[c], bd_id=n.SHIM_BD_Y + y_pp[c], mem=y,
                                  offsets=[0, 0, 0, g * n.ROWS * n.Y_LEN],
                                  sizes=[1, 1, 1, n.ROWS * n.Y_LEN], issue_token=True)
                y_q[c] += 1
                y_pp[c] = (y_pp[c] + 1) % dep
            for c in range(n.COLS):
                for _ in range(y_q[c]):
                    npu_dma_wait(y_ch[c])


def main(program="mvm"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default mvm/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write mvm_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
    args = ap.parse_args()
    numbers = make_numbers(args.config, program)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, args.trace_size)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main()
