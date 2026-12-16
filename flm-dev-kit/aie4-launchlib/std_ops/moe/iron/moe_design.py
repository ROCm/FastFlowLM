#
# moe/iron/moe_design.py -- the MoE of token rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The moe design. It is the only place of the numbers.

  python3 moe_design.py [--config PATH]                 print the design (MLIR)
  python3 moe_design.py [--config PATH] --header PATH   write moe_params.hpp

moe has two programs (PROGRAMS below): moe, and moe_norm (one row, with the
RMS norm first). moe_norm_design.py calls main("moe_norm"). The config
(default moe/config.toml) has the model numbers: D, INTER, EXPERTS, TOP_K,
EPS. This file adds the design numbers. The kernel (kernel/moe_kernel.hpp,
kernel/q4k_l1.hpp) and the host (host/moe_seq.hpp) include
<program>_params.hpp. Do not write its numbers again in C++.

The MoE of one token row: the router, the top TOP_K and their softmax, the
TOP_K routed experts and the shared expert, and their weighted sum. Column c
does COL_EXPERTS experts on its ROWS cores (column 0: slots 0..2, column 1:
slots 3..5, column SHARED_COL: the shared expert, then slots 6, 7). The
shared column also does the router and sends the top TOP_K west on the core
streams. The weights of a column are rounds of ROUND_CHUNKS Q4_K chunks.
Core r gets chunks SLICE_CHUNKS r .. SLICE_CHUNKS (r + 1) - 1 of each round
(router: panel r; gate|up: panel ROWS j + r; down: panels 16 j + 4 r + i).
Per column c:

  shim MM2S SHIM_X  --> mem S2MM MT_X_IN: x (shared column: then the gate)
  shim MM2S SHIM_W0 --> mem S2MM MT_W_IN0: the half of rows 0, 1 of each round
  shim MM2S SHIM_W1 --> mem S2MM MT_W_IN1: the half of rows 2, 3 of each round
  mem MM2S MT_W_OUT + r --> core r S2MM CT_W_IN: the chunks (a ring of W_BUFS)
  mem MM2S MT_BC_OUT --> each core S2MM CT_IN: x, (shared column) the gate
                         and the logits, then the h of each expert
  core r MM2S CT_OUT --> mem S2MM MT_CORE_IN[r]: (shared column) its logits,
                         its h pieces, (column 0) its rows of moe_out
  core (c, r) stream --> core (c - 1, r) stream: the top TOP_K, then the
                         fp32 partial sums
  mem 0 MM2S MT_Y_OUT --> shim 0 S2MM SHIM_Y: moe_out

moe_norm: the first unit on shim MM2S SHIM_X is [h | r | w]. Each core makes
x = rmsnorm(h + r) w. Core 0_0 sends [x | h'] first; mem 0 sends it on
MT_Y_OUT before moe_out.

The task-complete tokens of shim c go to the controller of column c (uC 2c). With one
row the host runs column c on that uC (host/moe_seq.hpp).

`make trace` (--trace-size N > 0): no launch routes, the trace units of the
cores and the mem tile of column TRACE_COL, and a runtime sequence of one
row that copies host/moe_seq.hpp (host/trace_moe.cpp runs it). The routed
experts are fixed there (the experts' addresses are made by the uC in the
host sequence). Else the host makes the sequence.

The mem tile switch connects a port to some S2MM channels only (AIE4 spec
Figure 6-7): from the cores (north 0..3) {0,1,2} {0,1,3} {0,1,4,5,6}
{0,1,4,5,7}. MM2S 4 and 9 reach one north port only.

Locks (counting semaphores):
  core: w:       prod (init W_BUFS) and cons (init 0)
        in:      the S2MM CT_IN BDs release it; the kernel acquires it
        out:     the kernel releases it; the MM2S CT_OUT BDs acquire it
        in_free: the S2MM CT_IN BDs acquire it; the kernel releases the BDs
                 of a row at its end (init: the BDs of a row)
        done:    the MM2S CT_OUT BDs release it; the kernel acquires the BDs
                 of a row at its end
        base, addr, rows: with the host (row 0: the address of the experts;
                 all: the row count)
  mem:  free and full of each buffer

The kernel does the core locks. The core body gives it the lock values
(CORE_LOCK_BASE + lock id).

A launch: the core calls the kernel one time. The kernel does the rows of
the launch. The host releases the rows lock after it writes the row count.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_W is the w buffer of the
next chunk (the chunks of a row are not a multiple of W_BUFS). The core sets
the words to 0 (zero_int32) one time, before its launch loop.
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
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence, set_lock_value
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size."),
    "INTER": (int, "Intermediate size of an expert."),
    "EXPERTS": (int, "Routed experts."),
    "TOP_K": (int, "Experts that the router selects for a token."),
    "EPS": (float, "Epsilon of the RMS norm of moe_norm."),
}

# The programs: norm = 1 does x = rmsnorm(h + r) w first.
PROGRAMS = {
    "moe": dict(norm=0),
    "moe_norm": dict(norm=1),
}

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 6144  # aiecc measures the deepest call chain (4224 B with the q groups asm and top_k)

# Core DMA channels
CT_W_IN = 0
CT_IN = 1
CT_OUT = 0

# Mem tile DMA channels (see the switch notes above)
MT_X_IN = 0
MT_W_IN0 = 1          # slices of rows 0, 1
MT_W_IN1 = 4          # slices of rows 2, 3
MT_CORE_IN = (2, 3, 6, 7)
MT_W_OUT = 0          # W of core r: MT_W_OUT + r
MT_BC_OUT = 5
MT_Y_OUT = 4
MT_SLOTS = 4          # slots of a slice

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
(LOCK_W_PROD, LOCK_W_CONS, LOCK_IN, LOCK_OUT, LOCK_BASE, LOCK_ADDR, LOCK_IN_FREE, LOCK_DONE,
 LOCK_ROWS) = range(9)


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(program, f"moe/iron/{program}_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", program, "The name of this program in the package.")
    n.add("NORM", knobs["norm"], "1: x = rmsnorm(h + r) w first, from [h | r | w] (one row).")
    # The Q4_K chunk (q4nx/q4k_chunk.hpp)
    n.add("PANEL_ROWS", 64, "Rows of a panel and of a chunk (the MMAC lanes).")
    n.add("TILE_K", 32, "k of a group (the MMAC depth).")
    n.add("CHUNK_K", 256, "k of a chunk (one super-block).")
    n.add("TILES", n.CHUNK_K // n.TILE_K, "Groups of a chunk.")
    n.add("CHUNK_BYTES", 9472, "Bytes of a chunk: s | m | S | M, then q.")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a chunk.")
    n.add("S_OFF", 1024, "Byte offset of the bf16 S of the rows in a chunk (the s | m bytes come first).")
    n.add("M_OFF", 1152, "Byte offset of the bf16 M of the rows in a chunk.")
    n.add("Q_OFF", 1280, "Byte offset of the q of a chunk.")
    n.add("STAGE_BYTES", 64, "Bytes of a staging insert.")
    n.add("SM_INSERTS", n.S_OFF // n.STAGE_BYTES, "Staging inserts of the s | m bytes of a chunk.")
    n.add("Q_GROUP_READS", n.PANEL_ROWS * n.TILE_K // 2 // n.STAGE_BYTES, "L1 reads of the q of a group.")
    n.add("Q_GROUP_BYTES", n.Q_GROUP_READS * n.STAGE_BYTES, "Bytes of the q of a group.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the picker matrix (bf16).")
    assert n.Q_OFF + n.TILES * n.Q_GROUP_BYTES == n.CHUNK_BYTES
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("COL_EXPERTS", 3, "Experts of a column.")
    n.add("SHARED_COL", 2, "The column of the shared expert (its expert 0) and of the router.")
    assert n.COLS * n.COL_EXPERTS == n.TOP_K + 1
    # An expert: gate|up panels (PANEL_ROWS / 2 gate and up rows each), then down panels
    n.add("A_CHUNKS", n.D // n.CHUNK_K, "Chunks of a gate|up panel.")
    n.add("B_CHUNKS", n.INTER // n.CHUNK_K, "Chunks of a down panel.")
    n.add("A_PANELS", 2 * n.INTER // n.PANEL_ROWS, "gate|up panels of an expert.")
    n.add("B_PANELS", n.D // n.PANEL_ROWS, "down panels of an expert.")
    n.add("EXPERT_CHUNKS", n.A_PANELS * n.A_CHUNKS + n.B_PANELS * n.B_CHUNKS, "Chunks of an expert.")
    n.add("EXPERT_BYTES", n.EXPERT_CHUNKS * n.CHUNK_BYTES, "Bytes of an expert.")
    n.add("EXPERT_WORDS", n.EXPERT_BYTES // 4, "int32 of an expert.")
    n.add("SLICE_CHUNKS", n.A_CHUNKS, "Chunks of a core in a round.")
    n.add("ROUND_CHUNKS", n.ROWS * n.SLICE_CHUNKS, "Chunks of a round.")
    n.add("SLICE_WORDS", n.SLICE_CHUNKS * n.CHUNK_WORDS, "int32 of a slice.")
    n.add("ROUND_WORDS", n.ROUND_CHUNKS * n.CHUNK_WORDS, "int32 of a round.")
    n.add("HALF_CHUNKS", n.ROUND_CHUNKS // 2, "Chunks of a half round (one shim channel).")
    n.add("HALF_BYTES", n.HALF_CHUNKS * n.CHUNK_BYTES, "Bytes of a half round.")
    n.add("A_ROUNDS", n.A_PANELS // n.ROWS, "gate|up rounds of an expert.")
    n.add("B_ROUNDS", n.B_PANELS * n.B_CHUNKS // n.ROUND_CHUNKS, "down rounds of an expert.")
    n.add("DOWN_PANELS", n.B_PANELS // n.ROWS, "down panels of a core for an expert.")
    # The router is one round: ROUTER_ROWS rows, the rows past EXPERTS are padding the kernel's top_k skips
    n.add("ROUTER_ROWS", n.ROWS * n.PANEL_ROWS, "Rows of the router (EXPERTS, then zero rows).")
    n.add("ROUTER_CHUNKS", n.ROUND_CHUNKS, "Chunks of the router (one round).")
    assert n.EXPERTS % 32 == 0 and 0 < n.EXPERTS <= n.ROUTER_ROWS, "EXPERTS: a multiple of 32, at most ROUTER_ROWS"
    assert n.ROUTER_CHUNKS == n.ROUTER_ROWS // n.PANEL_ROWS * n.A_CHUNKS and n.A_ROUNDS * n.ROWS == n.A_PANELS
    assert n.B_CHUNKS * n.DOWN_PANELS == n.SLICE_CHUNKS * n.B_ROUNDS
    # Buffers (int32)
    n.add("X_WORDS", n.D // 2, "int32 of x.")
    n.add("XG_WORDS", (3 if n.NORM else 2) * n.X_WORDS, "int32 of xg: [x | g], or [x | h' | g] (moe_norm).")
    n.add("RW_WORDS", 3 * n.X_WORDS, "int32 of [h | r | w] (moe_norm).")
    n.add("LG_WORDS", n.ROUTER_ROWS, "int32 of the fp32 logits (all router rows).")
    n.add("LG_PIECE", n.PANEL_ROWS, "int32 of the fp32 logits of a core.")
    n.add("H_WORDS", n.INTER // 2, "int32 of the h of an expert.")
    n.add("HP_WORDS", n.A_ROUNDS * n.PANEL_ROWS // 2 // 2, "int32 of the h piece of a core for an expert.")
    n.add("Y_WORDS", n.D // 2, "int32 of moe_out.")
    n.add("YP_ROWS", n.DOWN_PANELS * n.PANEL_ROWS, "Rows of moe_out of a core.")
    n.add("YP_WORDS", n.YP_ROWS // 2, "int32 of the rows of moe_out of a core.")
    n.add("PICK_WORDS", n.PICK_LANES * n.PICK_LANES // 2, "int32 of the picker matrix.")
    n.add("LSEL_WORDS", 32, "fp32 of the top TOP_K scratch (and of the message on the stream).")
    n.add("SCRATCH_WORDS", n.YP_ROWS + n.PANEL_ROWS + n.LSEL_WORDS, "fp32 of the scratch: acc | pan | lsel.")
    n.add("MSG_WORDS", 16, "int32 of the top TOP_K message: ids, then bf16 weights as fp32.")
    n.add("W_BUFS", 3, "Chunk buffers of the w ring of a core.")
    n.add("CORE_STREAM", 0, "Core stream of the top TOP_K and of the partial sums.")
    assert 2 * n.TOP_K <= n.MSG_WORDS <= n.LSEL_WORDS
    # RTP buffer of a core (int32)
    n.add("RTP_IDX_START", 0, "Index in the RTP buffer: the start address of the experts (low; high next).")
    n.add("RTP_IDX_BD", 2, "Index in the RTP buffer (row 0): words 0, 1 of the two shim BDs of each routed expert.")
    n.add("RTP_IDX_ROWS", 15, "Index in the RTP buffer: the row count.")
    n.add("ADDR_HI_BITS", 25, "Bits of the high address in word 0 of a shim BD (its top bits stay).")
    n.add("RTP_LEN", 16, "int32 in the RTP buffer of a core.")
    assert n.RTP_IDX_BD + 4 * n.COL_EXPERTS <= n.RTP_IDX_ROWS
    n.add("RTP_BUF_NAME", "moe_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("BASE_LOCK_NAME", "moe_base", "The base lock of core (c, 0): the host wrote the start address.")
    n.add("ADDR_LOCK_NAME", "moe_addr", "The address lock of core (c, 0): the kernel wrote the BD words.")
    n.add("ROWS_LOCK_NAME", "moe_rows", "The rows lock of core (c, r): the host wrote the row count.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_W", 0, "Index in the ping-pong buffer: the w buffer of the next chunk.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels and BDs. Rows go on two BD sets (+ parity; the
    # experts: + 3 parity), thus row t + 1 is in the queue while row t runs.
    n.add("SHIM_X", 0, "Shim MM2S channel of x (and of the gate).")
    n.add("SHIM_W0", 1, "Shim MM2S channel of the half of rows 0, 1.")
    n.add("SHIM_W1", 2, "Shim MM2S channel of the half of rows 2, 3.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of moe_out.")
    n.add("BD_X", 0, "Shim BD of x (+ parity).")
    n.add("BD_G", 2, "Shim BD of the gate (+ parity).")
    n.add("BD_ROUTER", 4, "Shim BD of the router (+ parity).")
    n.add("BD_SHARED", 6, "Shim BD of the shared expert (+ parity).")
    n.add("BD_EXPERT", 8, "First shim BD of the routed experts (+ 3 parity).")
    n.add("BD_Y", 14, "Shim BD of moe_out (+ parity).")
    n.add("BD_UPPER", 16, "SHIM_W1 uses BD BD_UPPER + n for the BD n of SHIM_W0.")
    n.add("BD_R", 1, "Shim BD of r (moe_norm).")
    n.add("BD_W", 3, "Shim BD of the norm w (moe_norm).")
    n.add("BD_XH", 15, "Shim BD of [x | h'] (moe_norm).")
    n.add("TRACE_COL", 2, "make trace: the column whose cores and mem tile are traced (trace.toml: the same shim column).")
    return n


def design(n, trace_size=0):
    norm = bool(n.NORM)
    X, HW, HPW, NE, SH = n.X_WORDS, n.H_WORDS, n.HP_WORDS, n.COL_EXPERTS, n.SHARED_COL
    U = 3 * X if norm else X  # the first unit on SHIM_X: [h | r | w] or x
    chunk_ty = vector(n.CHUNK_WORDS, np.int32)
    slice_ty = vector(n.SLICE_WORDS, np.int32)
    xg_ty = vector(n.XG_WORDS, np.int32)
    rw_ty = vector(n.RW_WORDS, np.int32) if norm else xg_ty
    lg_ty = vector(n.LG_WORDS, np.int32)
    h_ty = vector(NE * HW, np.int32)
    lgo_ty = vector(n.LG_PIECE, np.int32)
    hp_ty = vector(NE * HPW, np.int32)
    yp_ty = vector(n.YP_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pick_ty = vector(n.PICK_WORDS, np.int32)
    scratch_ty = vector(n.SCRATCH_WORDS, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    lock_ids = (LOCK_W_PROD, LOCK_W_CONS, LOCK_IN, LOCK_OUT, LOCK_BASE, LOCK_ADDR, LOCK_IN_FREE, LOCK_DONE,
                LOCK_ROWS)

    def core_tile(ct, c, r, moe, zero_int32, make_pick):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        shared = c == SH
        sends_xh = norm and c == 0 and r == 0
        w = [buffer(ct, chunk_ty, name=f"moe_w{i}_{tag}", mem_bank=i) for i in range(n.W_BUFS)]
        xg = buffer(ct, xg_ty, name=f"moe_xg_{tag}", mem_bank=3)
        lg = buffer(ct, lg_ty, name=f"moe_lg_{tag}", mem_bank=3)
        h = buffer(ct, h_ty, name=f"moe_h_{tag}", mem_bank=3)
        lgo = buffer(ct, lgo_ty, name=f"moe_lgo_{tag}", mem_bank=3)
        hp = buffer(ct, hp_ty, name=f"moe_hp_{tag}", mem_bank=3)
        yo = buffer(ct, yp_ty, name=f"moe_yo_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r), mem_bank=3)
        pick = buffer(ct, pick_ty, name=f"moe_pick_{tag}", mem_bank=3)
        scratch = buffer(ct, scratch_ty, name=f"moe_scratch_{tag}", mem_bank=3)
        pp = buffer(ct, pp_ty, name=f"moe_pp_{tag}", mem_bank=3)
        rw = buffer(ct, rw_ty, name=f"moe_rw_{tag}", mem_bank=0) if norm else xg

        n_in = (3 if shared else 1) + NE  # the S2MM CT_IN BDs of a row
        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=n.W_BUFS)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        lk_in = lock(ct, lock_id=LOCK_IN, init=0)
        lk_out = lock(ct, lock_id=LOCK_OUT, init=0)
        lk_base = lock(ct, lock_id=LOCK_BASE, init=0, sym_name=core_name(n.BASE_LOCK_NAME, c, r))
        lock(ct, lock_id=LOCK_ADDR, init=0, sym_name=core_name(n.ADDR_LOCK_NAME, c, r))
        in_free = lock(ct, lock_id=LOCK_IN_FREE, init=n_in)
        done = lock(ct, lock_id=LOCK_DONE, init=0)
        lk_rows = lock(ct, lock_id=LOCK_ROWS, init=0, sym_name=core_name(n.ROWS_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the w ring starts at buffer 0
            make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a launch
                moe(*w, xg, lg, h, lgo, hp, yo, rtp, pick, scratch, rw, pp, constant(c), constant(r),
                    *[constant(CORE_LOCK_BASE + i) for i in lock_ids])

        # S2MM CT_IN: x (moe_norm: [h | r | w] into rw), (shared column) the
        # gate and the logits, the h of each expert. MM2S CT_OUT: (core 0_0
        # of moe_norm) [x | h'], (shared column) its logits, its h piece of
        # each expert, (column 0) its rows of moe_out.
        ins = [Bd(rw, in_free, lk_in) if norm else Bd(xg, in_free, lk_in, length=X)]
        if shared:
            ins.append(Bd(xg, in_free, lk_in, offset=(2 if norm else 1) * X, length=X))
            ins.append(Bd(lg, in_free, lk_in))
        ins += [Bd(h, in_free, lk_in, offset=e * HW, length=HW) for e in range(NE)]
        outs = [Bd(xg, lk_out, done, length=2 * X)] if sends_xh else []
        if shared:
            outs.append(Bd(lgo, lk_out, done))
        outs += [Bd(hp, lk_out, done, offset=e * HPW, length=HPW) for e in range(NE)]
        if c == 0:
            outs.append(Bd(yo, lk_out, done))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_W_IN, [Bd(b, w_prod, w_cons) for b in w]),
                Chain(DMAChannelDir.S2MM, CT_IN, ins),
                Chain(DMAChannelDir.MM2S, CT_OUT, outs),
            ])
        return lk_base, lk_rows

    def mem_tile(mt, c):
        """The mem tile of column c: W slices and the broadcast to the cores;
        the logits, h and (column 0) moe_out from the cores."""
        rows = range(n.ROWS)
        slots = range(MT_SLOTS)
        shared = c == SH
        mt_w = [[buffer(mt, slice_ty, name=f"moe_mt_w{s}_{r}_{c}") for r in rows] for s in slots]
        mt_xg = buffer(mt, vector(U + X, np.int32), name=f"moe_mt_xg_{c}")
        mt_lg = buffer(mt, lg_ty, name=f"moe_mt_lg_{c}")
        mt_h = buffer(mt, h_ty, name=f"moe_mt_h_{c}")
        w_free = [[lock(mt, init=1) for _ in rows] for _ in slots]
        w_full = [[lock(mt, init=0) for _ in rows] for _ in slots]
        x_free, x_full = lock(mt, init=1), lock(mt, init=0)
        g_free, g_full = lock(mt, init=1), lock(mt, init=0)
        lg_free, lg_full = lock(mt, init=n.ROWS), lock(mt, init=0)  # one writer for each row
        h_free = [lock(mt, init=n.ROWS) for _ in range(NE)]
        h_full = [lock(mt, init=0) for _ in range(NE)]
        if c == 0:
            mt_y = buffer(mt, vector(n.Y_WORDS, np.int32), name=f"moe_mt_y_{c}")
            y_free, y_full = lock(mt, init=n.ROWS), lock(mt, init=0)
            if norm:
                mt_xh = buffer(mt, vector(2 * X, np.int32), name=f"moe_mt_xh_{c}")
                xh_free, xh_full = lock(mt, init=1), lock(mt, init=0)

        xin = [Bd(mt_xg, x_free, x_full, length=U)]
        bc = [Bd(mt_xg, x_full, x_free, length=U)]
        if shared:
            xin.append(Bd(mt_xg, g_free, g_full, offset=U, length=X))
            bc.append(Bd(mt_xg, g_full, g_free, offset=U, length=X))
            bc.append(Bd(mt_lg, lg_full, lg_free, acquire_count=n.ROWS, release_count=n.ROWS))
        bc += [Bd(mt_h, h_full[e], h_free[e], acquire_count=n.ROWS, release_count=n.ROWS, offset=e * HW,
                  length=HW) for e in range(NE)]
        chains = [
            Chain(DMAChannelDir.S2MM, MT_X_IN, xin),
            Chain(DMAChannelDir.S2MM, MT_W_IN0, [Bd(mt_w[s][r], w_free[s][r], w_full[s][r])
                                                 for s in slots for r in (0, 1)]),
            Chain(DMAChannelDir.S2MM, MT_W_IN1, [Bd(mt_w[s][r], w_free[s][r], w_full[s][r])
                                                 for s in slots for r in (2, 3)]),
            Chain(DMAChannelDir.MM2S, MT_BC_OUT, bc),
        ]
        hpr = HPW // n.A_ROUNDS  # int32 of the h of a gate|up panel
        for r in rows:
            chains.append(Chain(DMAChannelDir.MM2S, MT_W_OUT + r,
                                [Bd(mt_w[s][r], w_full[s][r], w_free[s][r]) for s in slots]))
            # The logits of core r at LG_PIECE r. Its h piece: gate|up panels
            # ROWS j + r. Its rows of moe_out: down panels 16 j + 4 r + i,
            # thus runs of ROWS panels.
            ins = [Bd(mt_xh, xh_free, xh_full)] if norm and c == 0 and r == 0 else []
            if shared:
                ins.append(Bd(mt_lg, lg_free, lg_full, offset=r * n.LG_PIECE, length=n.LG_PIECE))
            ins += [Bd(mt_h, h_free[e], h_full[e], offset=e * HW + hpr * r, length=HPW,
                       sizes=[n.A_ROUNDS, hpr], strides=[n.ROWS * hpr, 1]) for e in range(NE)]
            if c == 0:
                run = n.ROWS * n.PANEL_ROWS // 2  # int32 of ROWS panels of moe_out
                ins.append(Bd(mt_y, y_free, y_full, offset=run * r, length=n.YP_WORDS,
                              sizes=[n.YP_WORDS // run, run], strides=[n.ROWS * run, 1]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_CORE_IN[r], ins))
        if c == 0:
            ys = [Bd(mt_xh, xh_full, xh_free)] if norm else []
            chains.append(Chain(DMAChannelDir.MM2S, MT_Y_OUT,
                                ys + [Bd(mt_y, y_full, y_free, acquire_count=n.ROWS, release_count=n.ROWS)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        moe = external_func("moe_core", inputs=[chunk_ty] * n.W_BUFS + [
            xg_ty, lg_ty, h_ty, lgo_ty, hp_ty, yp_ty, rtp_ty, pick_ty, scratch_ty, rw_ty, pp_ty]
            + [np.int32] * (2 + len(lock_ids)), link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0
        # (uC 0; packet id = column), on the two Control32 channels (shim BDs
        # 16..31 report on channel 1): the sequence runs on uC 0 only
        # (host/moe_seq.hpp). Make all token flows before the launch routes:
        # when they are mixed, the router finds no routing.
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

        locks = [[None] * n.ROWS for _ in range(n.COLS)]  # (base, rows) locks of core (c, r)
        for c in range(n.COLS):
            for r in range(n.ROWS):
                locks[c][r] = core_tile(cores[c][r], c, r, moe, zero_int32, make_pick)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_X, mems[c], MT_X_IN)
            dma_flow(shims[c], n.SHIM_W0, mems[c], MT_W_IN0)
            dma_flow(shims[c], n.SHIM_W1, mems[c], MT_W_IN1)
            for r in range(n.ROWS):
                ct = cores[c][r]
                dma_flow(mems[c], MT_W_OUT + r, ct, CT_W_IN)
                dma_flow(mems[c], MT_BC_OUT, ct, CT_IN)
                dma_flow(ct, CT_OUT, mems[c], MT_CORE_IN[r])
            if c == 0:
                dma_flow(mems[c], MT_Y_OUT, shims[c], n.SHIM_Y)

        # The top TOP_K and the partial sums: column 2 -> 1 -> 0, core stream
        # to core stream
        for c in range(1, n.COLS):
            for r in range(n.ROWS):
                flow(cores[c][r], WireBundle.Core, n.CORE_STREAM, cores[c - 1][r], WireBundle.Core,
                     n.CORE_STREAM)

        if not trace_size:
            # The host makes the sequence (host/moe_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one row (a copy of host/moe_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        tc = n.TRACE_COL
        traces = ptrace.add_traces(trace_size, cores=cores[tc], memtiles=mems[tc:tc + 1],
                                   memtile_channel=MT_W_IN0)
        HALVES, PARITY = 2, 0
        half_words = n.HALF_CHUNKS * n.CHUNK_WORDS
        sizes = [1, n.EXPERT_CHUNKS // n.ROUND_CHUNKS, n.HALF_CHUNKS, n.CHUNK_WORDS]
        strides = [0, n.ROUND_WORDS, n.CHUNK_WORDS, 1]
        names = {}
        for c in range(n.COLS):
            for ch in (n.SHIM_X, n.SHIM_W0, n.SHIM_W1):
                names[c, ch] = f"moe_shim_mm2s{ch}_{c}"
                shim_dma_allocation(names[c, ch], shims[c], DMAChannelDir.MM2S, ch)
        shim_dma_allocation("moe_shim_s2mm_y", shims[0], DMAChannelDir.S2MM, n.SHIM_Y)

        def routed_slots(c):  # the expert slots of the routed experts of column c (fixed: no router here)
            if c == SH:
                return [NE * SH - 1 + x for x in range(1, NE)]
            return [NE * c + k for k in range(NE)]

        def bd(half, k):
            return n.BD_UPPER + k if half else k

        a_ty = vector(6 * X if norm else X, np.int32)  # moe_norm: [h | r | w | x | h' | moe_out]; moe: x
        router_ty = vector(n.ROUTER_CHUNKS * n.CHUNK_WORDS, np.int32)
        experts_ty = vector(n.EXPERTS * n.EXPERT_WORDS, np.int32)
        shared_ty = vector(n.CHUNK_WORDS + n.EXPERT_WORDS, np.int32)
        last_ty = vector(1 if norm else n.Y_WORDS, np.int32)  # moe_out (moe_norm: it is in the first buffer)

        @runtime_sequence(a_ty, router_ty, experts_ty, shared_ty, last_ty)
        def sequence(a, router, experts, shared, out):
            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):
                if norm:
                    for k, off in enumerate((0, X, 2 * X)):
                        npu_dma_memcpy_nd(metadata=names[c, n.SHIM_X], bd_id=[n.BD_X, n.BD_R, n.BD_W][k], mem=a,
                                          offsets=[0, 0, 0, off], sizes=[1, 1, 1, X])
                else:
                    npu_dma_memcpy_nd(metadata=names[c, n.SHIM_X], bd_id=n.BD_X + PARITY, mem=a,
                                      sizes=[1, 1, 1, X])
                if c != SH:
                    continue
                for half in range(HALVES):
                    npu_dma_memcpy_nd(metadata=names[c, n.SHIM_W1 if half else n.SHIM_W0],
                                      bd_id=bd(half, n.BD_ROUTER + PARITY), mem=router,
                                      offsets=[0, 0, 0, half * half_words], sizes=[1, 1, 1, half_words],
                                      issue_token=True)
                npu_dma_memcpy_nd(metadata=names[c, n.SHIM_X], bd_id=n.BD_G + PARITY, mem=shared,
                                  sizes=[1, 1, 1, X])
                for half in range(HALVES):
                    npu_dma_memcpy_nd(metadata=names[c, n.SHIM_W1 if half else n.SHIM_W0],
                                      bd_id=bd(half, n.BD_SHARED + PARITY), mem=shared,
                                      offsets=[0, 0, 0, n.CHUNK_WORDS + half * half_words], sizes=sizes,
                                      strides=strides)
            if norm:
                npu_dma_memcpy_nd(metadata="moe_shim_s2mm_y", bd_id=n.BD_XH, mem=a,
                                  offsets=[0, 0, 0, 3 * X], sizes=[1, 1, 1, 2 * X], issue_token=True)
                npu_dma_memcpy_nd(metadata="moe_shim_s2mm_y", bd_id=n.BD_Y + PARITY, mem=a,
                                  offsets=[0, 0, 0, 5 * X], sizes=[1, 1, 1, n.Y_WORDS], issue_token=True)
            else:
                npu_dma_memcpy_nd(metadata="moe_shim_s2mm_y", bd_id=n.BD_Y + PARITY, mem=out,
                                  sizes=[1, 1, 1, n.Y_WORDS], issue_token=True)
            # The router is done (its tokens): the BDs of the routed experts. The host pushes them
            # after the uC wrote their addresses (the router, the top TOP_K, the stream hop).
            for half in range(HALVES):
                npu_dma_wait(names[SH, n.SHIM_W1 if half else n.SHIM_W0])
            for c in range(n.COLS):
                for k, slot in enumerate(routed_slots(c)):
                    for half in range(HALVES):
                        npu_dma_memcpy_nd(metadata=names[c, n.SHIM_W1 if half else n.SHIM_W0],
                                          bd_id=bd(half, n.BD_EXPERT + NE * PARITY + k), mem=experts,
                                          offsets=[0, 0, 0, slot * n.EXPERT_WORDS + half * half_words],
                                          sizes=sizes, strides=strides)
            # The base (the start of the experts: not used here) and the row count
            for c in range(n.COLS):
                for r in range(n.ROWS):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, r), n.RTP_IDX_ROWS, 1)
                    set_lock_value(locks[c][r][1], 1)
                set_lock_value(locks[c][0][0], 1)
            for _ in range(2 if norm else 1):
                npu_dma_wait("moe_shim_s2mm_y")


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default moe/config.toml")
    ap.add_argument("--header", metavar="PATH", help=f"write {program}_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config)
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
    main("moe")
