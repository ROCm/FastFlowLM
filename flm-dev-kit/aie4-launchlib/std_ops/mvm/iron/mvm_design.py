#
# mvm/iron/mvm_design.py -- y = W x, W in Q4_K chunks, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mvm design. It is the only place of the numbers.

  python3 mvm_design.py [--config PATH]                 print the design (MLIR)
  python3 mvm_design.py [--config PATH] --header PATH   write mvm_params.hpp

The config (default mvm/config.toml) has the model numbers: D, K_MAX, EPS.
This file adds the design numbers. The kernel (kernel/mvm_core.hpp,
kernel/q4k_kernel.hpp) and the host (host/mvm_seq.hpp) include
<program>_params.hpp. Do not write its numbers again in C++.

Programs (PROGRAMS): mvm; mvm_glu (iron/mvm_glu_design.py), where each
64-row panel of W is [32 gate | 32 up] rows and its y is the 32 values
h = bf16(bf16(silu(gate)) up) (the dense MLP's gate | up).

y[M] = W[M x K] x[K]. W is in Q4_K chunks of PANEL_ROWS rows x CHUNK_K k
(CHUNK_WORDS int32). A panel is PANEL_ROWS rows of y. The panels go in
rounds of ROWS. The rounds of a column are one run of panels; core r of a
column does panel ROWS j + r of the run. Per column:

  shim MM2S r --> mem S2MM MT_S2MM_W[r]: W chunks (row 0: the x slot first)
  mem MM2S MT_MM2S_SM + r --> core r S2MM CT_S2MM_W: the x slot one time,
                              then the s | m | S | M words of each chunk
  mem MM2S MT_MM2S_Q + r  --> core r stream Q_STREAM: the q of each chunk
  core r MM2S CT_MM2S_Y --> mem S2MM MT_S2MM_Y[r] --> mem MM2S MT_MM2S_Y
                            (core by core, round by round) --> shim S2MM SHIM_Y

Norm mode (K = D): the x slot has [h | r | norm w]. Each core makes x =
rmsnorm(h + r) w and h' = h + r in its slot (the arithmetic of rms_add). Core
0_0 sends [x | h'] first:

  core 0_0 MM2S CT_MM2S_Y --> mem 0 S2MM MT_S2MM_Y[0] --> MM2S MT_MM2S_XH
                          --> shim 0 S2MM SHIM_XH

In plain mode, core 0_0 also sends the front of its slot, but the mem tile
keeps it: MM2S MT_MM2S_XH waits for a lock value of 2, and only the norm
sequence releases the second count (MT_XH_FULL_NAME). A sent [x | h'] would
stay in the shim S2MM path, which no launch resets.

The mem tile switch connects a port to some S2MM channels only (AIE4 spec
Figure 6-7): from the shim (south 0..3) S2MM {0,2,3} {1,2,3} {4,6,7} {5,6,7};
from the cores (north 0..3) {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7}. MM2S 4
and 9 reach one north port only. Other channels send a flow through the shim
or on the 32-bit network (4 B a cycle).

Locks (counting semaphores):
  core: w:   prod (init 2: two s | m slots) and cons (init 0)
        x:   prod (init 1) and cons (init 0)
        y:   prod (init 1) and cons (init 0)
        xh:  prod and cons (init 0), core 0_0 only
        rtp: init 0; the host sets it to 1 after it writes the RTP words
  mem:  w:   free (init 2: two readers, s | m and q) and full, for each row
             and buffer
        x:   free (init ROWS: one reader for each row) and full
        y:   free (init 1) and full, for each row and slot
        xh:  free (init 1) and full (init 0), column 0 only

The kernel does the core locks. The core body gives it the lock values
(CORE_LOCK_BASE + lock id). The core body does the RTP lock.

A launch: the host writes the RTP words and the RTP lock of each core. The
core waits for the RTP lock, then calls the kernel one time.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_SM is the s | m slot of
the next chunk. The core sets the words to 0 (zero_int32) one time, before
its launch loop: the BD chains also start at slot 0 only when the DMA starts.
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
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: K of norm mode."),
    "K_MAX": (int, "The largest K. K of a call is a multiple of CHUNK_K, at most K_MAX."),
    "EPS": (float, "Epsilon of the RMS norm in norm mode."),
}

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 4096

# Core DMA channels
CT_S2MM_W = 0
CT_MM2S_Y = 0

# Mem tile DMA channels (see the switch notes above)
MT_S2MM_W = (0, 1, 4, 5)  # W of row r (row 0: the x slot first)
MT_S2MM_Y = (2, 3, 6, 7)  # y of core r (core 0_0: [x | h'] first)
MT_MM2S_SM = 0            # x and s | m of core r: MT_MM2S_SM + r
MT_MM2S_Y = 4
MT_MM2S_Q = 5             # q of core r: MT_MM2S_Q + r
MT_MM2S_XH = 9
MT_W_BUFS = 4             # W buffers (each has a chunk of each row)

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_W_PROD, LOCK_W_CONS, LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_XH_PROD, LOCK_XH_CONS = range(8)


# The knobs of each program: GLU
PROGRAMS = {"mvm": 0, "mvm_glu": 1}


def make_numbers(config, program):
    n = Numbers(program, f"mvm/iron/{program}_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", program, "The name of this program in the package.")
    n.add("GLU", PROGRAMS[program], "1: a panel is [PANEL_ROWS / 2 gate | PANEL_ROWS / 2 up] rows; y is h = silu(g) u.")
    # The Q4_K chunk (q4nx/q4k_chunk.hpp)
    n.add("PANEL_ROWS", 64, "Rows of a panel and of a chunk (the MMAC lanes).")
    n.add("TILE_K", 32, "k of a group (the MMAC depth).")
    n.add("CHUNK_K", 256, "k of a chunk (one super-block).")
    n.add("TILES", n.CHUNK_K // n.TILE_K, "Groups of a chunk.")
    n.add("CHUNK_WORDS", 2368, "int32 of a chunk: s | m | S | M, then q.")
    n.add("SM_WORDS", 320, "int32 of the s | m | S | M part of a chunk (in L1).")
    n.add("Q_WORDS", n.CHUNK_WORDS - n.SM_WORDS, "int32 of the q part of a chunk (on the core stream).")
    n.add("S_OFF", 1024, "Byte offset of the bf16 S of the rows in a chunk (the s | m bytes come first).")
    n.add("M_OFF", 1152, "Byte offset of the bf16 M of the rows in a chunk.")
    n.add("STAGE_BYTES", 64, "Bytes of a staging insert (and of a stream read).")
    n.add("SM_INSERTS", n.S_OFF // n.STAGE_BYTES, "Staging inserts of the s | m bytes of a chunk.")
    n.add("Q_GROUP_READS", n.PANEL_ROWS * n.TILE_K // 2 // n.STAGE_BYTES, "Stream reads of the q of a group.")
    n.add("Q_STREAM", 0, "Core input stream of q.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the picker matrix (bf16).")
    assert n.Q_WORDS * 4 == n.TILES * n.Q_GROUP_READS * n.STAGE_BYTES
    # x and y
    n.add("X_WORDS", max(3 * n.D // 2, n.K_MAX // 2),
          "int32 of the x slot: [h | r | w] (then h again) in norm mode; else x, sent again to fill the slot.")
    n.add("XH_WORDS", n.D, "int32 of [x | h'] (norm mode).")
    n.add("Y_WORDS", n.PANEL_ROWS // (4 if n.GLU else 2), "int32 of the y of a panel.")
    assert n.K_MAX % (2 * n.CHUNK_K) == 0 and n.D % (2 * n.CHUNK_K) == 0
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_CHUNKS", 0, "Index in the RTP buffer: the chunks of a panel (K / CHUNK_K).")
    n.add("RTP_IDX_PANELS", 1, "Index in the RTP buffer: the panels of this core.")
    n.add("RTP_IDX_NORM", 2, "Index in the RTP buffer: 1 in norm mode, else 0.")
    n.add("RTP_LEN", 3, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "mv_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("RTP_LOCK_NAME", "mv_rtp_lock", "The RTP lock of core (c, r) is <RTP_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XH_FULL_NAME", "mv_mt_xh_full", "The mem tile lock that the norm sequence releases one time.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_SM", 0, "Index in the ping-pong buffer: the s | m slot of the next chunk.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    # Shim DMA channels and BDs
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    n.add("SHIM_XH", 1, "Shim S2MM channel of [x | h'] (column 0).")
    n.add("SHIM_BD_W", (0, 6, 16, 22), "First shim BD of MM2S r (row 0: the x BDs first, then W).")
    n.add("SHIM_BD_Y", 11, "First shim BD of y.")
    n.add("SHIM_BD_XH", 27, "Shim BD of [x | h'].")
    n.add("MAX_SEGS", 5, "Most segments in a call (the BDs of a channel, less the x BDs).")
    return n


def design(n):
    sm_ty = vector(n.SM_WORDS, np.int32)
    x_ty = vector(n.X_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    chunk_ty = vector(n.ROWS * n.CHUNK_WORDS, np.int32)
    mt_y_ty = vector(n.ROWS * n.Y_WORDS, np.int32)
    xh_ty = vector(n.XH_WORDS, np.int32)

    def core_tile(ct, c, r, mvm, zero_int32, make_pick):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        sends_xh = c == 0 and r == 0
        sm = [buffer(ct, sm_ty, name=f"mv_sm{i}_{tag}", mem_bank=1 + i) for i in range(2)]
        xl = buffer(ct, x_ty, name=f"mv_x_{tag}", mem_bank=3)
        y = buffer(ct, y_ty, name=f"mv_y_{tag}", mem_bank=3)
        pick = buffer(ct, pick_ty, name=f"mv_pick_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        pp = buffer(ct, pp_ty, name=f"mv_pp_{tag}")

        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=2)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=1)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=1)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        if sends_xh:
            xh_prod = lock(ct, lock_id=LOCK_XH_PROD, init=0)
            xh_cons = lock(ct, lock_id=LOCK_XH_CONS, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                mvm(sm[0], sm[1], xl, y, rtp, pick, pp, constant(int(sends_xh)),
                    *[constant(CORE_LOCK_BASE + i) for i in
                      (LOCK_W_PROD, LOCK_W_CONS, LOCK_X_PROD, LOCK_X_CONS,
                       LOCK_Y_PROD, LOCK_Y_CONS, LOCK_XH_CONS)])

        # Core 0_0: [x | h'] (the front of its x slot) one time, before its y
        xh = [Bd(xl, xh_cons, xh_prod, length=n.XH_WORDS)] if sends_xh else []

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_W,
                      [Bd(xl, x_prod, x_cons)] + [Bd(b, w_prod, w_cons) for b in sm], loop_from=1),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, xh + [Bd(y, y_cons, y_prod)], loop_from=len(xh)),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: the x slot and W to the cores, y (and
        [x | h'] on column 0) from the cores."""
        rows = range(n.ROWS)
        bufs = range(MT_W_BUFS)
        cw = n.CHUNK_WORDS
        mt_w = [buffer(mt, chunk_ty, name=f"mv_mt_w{i}_{c}") for i in bufs]
        mt_x = buffer(mt, x_ty, name=f"mv_mt_x_{c}")
        mt_y = [buffer(mt, mt_y_ty, name=f"mv_mt_y{i}_{c}") for i in range(2)]
        # A W buffer has two readers (s | m and q): its free is 2.
        w_free = [[lock(mt, init=2) for _ in bufs] for _ in rows]
        w_full = [[lock(mt, init=0) for _ in bufs] for _ in rows]
        y_free = [[lock(mt, init=1) for _ in range(2)] for _ in rows]
        y_full = [[lock(mt, init=0) for _ in range(2)] for _ in rows]
        x_free = lock(mt, init=n.ROWS)  # one reader for each row
        x_full = lock(mt, init=0)
        if c == 0:
            mt_xh = buffer(mt, xh_ty, name=f"mv_mt_xh_{c}")
            xh_free = lock(mt, init=1)
            xh_full = lock(mt, init=0, sym_name=n.MT_XH_FULL_NAME)

        chains = []
        for r in rows:
            ring = [Bd(mt_w[i], w_free[r][i], w_full[r][i], release_count=2, acquire_count=2,
                       offset=r * cw, length=cw) for i in bufs]
            if r == 0:
                x_in = [Bd(mt_x, x_free, x_full, release_count=n.ROWS, acquire_count=n.ROWS)]
                chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_W[r], x_in + ring, loop_from=1))
            else:
                chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_W[r], ring))
        for r in rows:
            y_ring = [Bd(mt_y[i], y_free[r][i], y_full[r][i], offset=r * n.Y_WORDS, length=n.Y_WORDS)
                      for i in range(2)]
            xh_in = [Bd(mt_xh, xh_free, xh_full)] if c == 0 and r == 0 else []
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Y[r], xh_in + y_ring, loop_from=len(xh_in)))
        for r in rows:
            sm_ring = [Bd(mt_w[i], w_full[r][i], w_free[r][i], offset=r * cw, length=n.SM_WORDS) for i in bufs]
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_SM + r,
                                [Bd(mt_x, x_full, x_free)] + sm_ring, loop_from=1))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q + r,
                                [Bd(mt_w[i], w_full[r][i], w_free[r][i], offset=r * cw + n.SM_WORDS,
                                    length=n.Q_WORDS) for i in bufs]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                            [Bd(mt_y[i], y_full[r][i], y_free[r][i], offset=r * n.Y_WORDS, length=n.Y_WORDS)
                             for i in range(2) for r in rows]))
        if c == 0:
            # full >= 2: the write of the core and the release of the norm sequence
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_XH,
                                [Bd(mt_xh, xh_full, xh_free, acquire_count=2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        mvm = external_func("mvm_core", inputs=[sm_ty, sm_ty, x_ty, y_ty, rtp_ty, pick_ty, pp_ty] + [np.int32] * 8,
                            link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        # The task-complete tokens of each column go to the controller of
        # column 0 (packet id = column), on the two Control32 channels (shim
        # BDs 16..31 report on channel 1). Make all token flows before the
        # launch routes: when they are mixed, the router finds no routing.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, mvm, zero_int32, make_pick)
            mem_tile(mems[c], c)

            for r in range(n.ROWS):
                ct = cores[c][r]
                dma_flow(shims[c], r, mems[c], MT_S2MM_W[r])
                dma_flow(mems[c], MT_MM2S_SM + r, ct, CT_S2MM_W)
                flow(mems[c], WireBundle.DMA, MT_MM2S_Q + r, ct, WireBundle.Core, n.Q_STREAM)
                dma_flow(ct, CT_MM2S_Y, mems[c], MT_S2MM_Y[r])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)
            if c == 0:
                dma_flow(mems[c], MT_MM2S_XH, shims[c], n.SHIM_XH)

        # The host makes the sequence (host/mvm_seq.hpp). With no sequence,
        # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program="mvm"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default mvm/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write mvm_params.hpp to PATH, not the design")
    args = ap.parse_args()
    numbers = make_numbers(args.config, program)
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
