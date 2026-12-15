#
# gdn_decode/iron/gdn_decode_design.py -- the middle of a
# linear-attention layer for one decode token, on the 12 cores of npu3. Each
# core does whole v heads. Each core gets the q, k head of each of its v heads.
# A q, k head is read once from DDR and goes to the QK_REP cores that use it
# through the mem tile: QK_REP = V_HEADS / QK_HEADS is 2 (a pair of cores, the
# 35B, Qwen3.5-4B) or 1 (each core its own, Qwen3.5-2B).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The gdn_decode design. It is the only place of the numbers.

  python3 gdn_decode_design.py [--config PATH]                 print the design (MLIR)
  python3 gdn_decode_design.py [--config PATH] --header PATH   write gdn_decode_params.hpp

The config (default gdn_decode/config.toml) has the model numbers. The
kernel and the host include gdn_decode_params.hpp.

Head h: the v head h and the q, k head h / QK_REP. Round i is the heads
HEAD_STRIDE i .. + HEAD_STRIDE - 1: column c does the heads COL_H0[c] .. + CORES - 1
of it, core r the head COL_H0[c] + r. Column c does COL_NH[c] rounds.

Dataflow of column c (all inputs go through the mem tile). One shim BD a part
for ALL rounds of the column (17 input BDs a column), all queued at the start:

  shim MM2S 0 --> mem S2MM MT_S2MM_IN[0]: q|k raw, state, w (area A_QK), ab, S of core 0
  shim MM2S 1 --> mem S2MM MT_S2MM_IN[1]: v raw | z, state, w (area A_V), ab, S of core 1
  shim MM2S 2 --> mem S2MM MT_S2MM_IN[2]: ab, S of core 2
  shim MM2S 3 --> mem S2MM MT_S2MM_IN[3]: stage 0 (x, ssm_norm, A | dt_bias), ab, S of core 3
      An area holds all rounds ([round][rows]); a mem S2MM BD with strides places a part.
      ab and S of a core: a buffer of all its heads (S: one mem BD a head).
  mem MM2S r --> core r S2MM CT_S2MM_G: per head, FIRST the S of the head (a BD), then the
      head input (3 BDs that gather from the areas). The core ring: HEAD_SLABS slab BDs, then
      the gin BD. S first: see "Hazard" below.
  mem MM2S MT_MM2S_X --> each core S2MM CT_S2MM_X: stage 0
  core r stream --> per head S' (HEAD_SLABS slabs), then a tail (y, the new conv state of the
      q|k set and of the v set) --> mem S2MM MT_S2MM_CORE[r]: S' of all heads into a buffer of
      the core, the tails into a buffer of the pair ([round][core of the pair]). Write-behind:
      a core never waits for its output (the 3 MiB mem tile).
  mem MM2S MT_MM2S_OUT[p] (pair p = cores 2p, 2p + 1) --> shim S2MM SHIM_S2MM_OUT[p]: per
      round S' of the 2 heads of the pair (128 KB in a row in DDR); when all tails are in: y,
      the q|k state of the even core (QK_REP 2: the pair shares a q|k head; QK_REP 1: then the
      one of the odd core), the v state of both cores. 4 shim BDs a pair for all rounds (5 at
      QK_REP 1). One shim S2MM channel writes ~25 GB/s: one a pair.

Hazard (an area A_QK / A_V has 4 readers, the mem MM2S channels 0..3): with a counting lock
(full += C nh a launch, each reader takes 1 a round) a reader that wraps into the next launch
takes a token of a slower reader: its core gets the data of the old launch, or the slow reader
hangs. A mem tile chain runs round and round, the core and the host do not hold it. Here each
reader chain starts a launch with its S BD, whose lock (full of its core) only the shim S BD
of the next launch can release, and the host sends that only after the S2MM tokens of this
launch, i.e. after all readers are done. So a reader takes exactly nh tokens a launch, and
the tokens of launch n + 1 appear after all reads of launch n. The writers of the other
buffers (ab, S, S' of a core: one writer, one reader; the tails of a pair: 2 writers, each
waits for its core, and the readers wait for all tails) need no such gate.

Locks (counting): area free (init C nh: a read a round and core) and full; the 3 parts of an
area are chained by 2 mid locks. ab and S of a core: free (init nh) / full. S' of a core: the
same. Tails of a pair: free (init 2 nh), full, then 2 relay locks for the 3 readers (y, q|k
state, v state). 42 of the 64 locks of a mem tile, whatever nh.

Shim BD ids are literals (SHIM_BD_*, the table in host/gdn_decode_seq.hpp). The last BD of
each pair channel gives a task-complete token (to the controller of its own column; the trace
build sends all to column 0). The kernel does the core locks. There is no RTP.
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

# FLM_Xclbin_AIE4/std_ops/common: the numbers (and the params header), hardware constants
from placed import Numbers
from aie4_hw import CORE_LOCK_BASE
# aie4-launchlib/launchlib/iron: the routes of the launch library (not in the trace build)
from launch_routes import launch_routes

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: bf16 in a row of x."),
    "V_HEADS": (int, "v heads."),
    "QK_HEADS": (int, "q, k heads. V_HEADS / QK_HEADS v heads share one q, k head."),
    "DK": (int, "Size of a q, k head."),
    "DV": (int, "Size of a v head."),
    "TAPS": (int, "Taps of the conv: rows of conv_w."),
    "Z_OFFSET": (int, "bf16 from the qkv row to z in the qkvz buffer."),
    "L2_EPS": (float, "Epsilon of the l2 norm of q and k."),
    "RN_EPS": (float, "Epsilon of the gated rms norm."),
}

FIRST_ROW = 2  # array row of the first core

# Core DMA channels
CT_S2MM_G = 0  # per head: the head input, then the S slabs
CT_S2MM_X = 1  # stage 0: x, ssm_norm, A, dt_bias

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_G_PROD, LOCK_G_CONS, LOCK_S_PROD, LOCK_S_CONS, LOCK_X_PROD, LOCK_X_CONS = range(6)

# Mem tile DMA channels. Shim MM2S r reaches mem S2MM MT_S2MM_IN[r]. The core
# streams reach mem S2MM MT_S2MM_CORE[r]. MM2S 0..3 and MT_MM2S_X reach each core.
MT_S2MM_IN = (0, 1, 4, 5)
MT_S2MM_CORE = (2, 3, 6, 7)
MT_MM2S_X = 5
MT_MM2S_OUT = (4, 9)  # MM2S 4 and 9 reach the south (shim) ports: one a pair


def make_numbers(config):
    n = Numbers("gdn_decode", "gdn_decode/iron/gdn_decode_design.py")
    n.load_config(config, CONFIG)
    assert n.TAPS == 4, "the kernel does 4 taps"
    assert n.Z_OFFSET >= 2 * n.QK_HEADS * n.DK + n.V_HEADS * n.DV, "z comes after the qkv row"
    assert n.V_HEADS % n.QK_HEADS == 0
    n.add("QK_REP", n.V_HEADS // n.QK_HEADS, "v heads that share one q, k head.")
    assert n.QK_REP in (1, 2), "a pair of cores (2p, 2p + 1) has one q, k head (2) or two (1)"
    n.add("Q_SCALE", float(bfloat16(1.0 / np.sqrt(n.DK))), "bf16(1 / sqrt(DK)): the scale of q.")
    n.add("LANES", 32, "fp32 in a vector: v rows of a state slab.")
    n.add("HEAD_SLABS", n.DV // n.LANES, "State slabs of a head.")
    n.add("SLAB_WORDS", n.DK * n.LANES, "fp32 in a state slab: [k DK][v LANES].")
    n.add("SLABS", 4, "Slab slots of the state ring of a core. HEAD_SLABS % SLABS == 0.")
    assert n.HEAD_SLABS % n.SLABS == 0, "the slab BD chain of a head makes a ring"
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.V_HEADS % n.CORES == 0
    assert n.CORES % n.QK_REP == 0, "core r + CORES i uses the q, k head (r + CORES i) / QK_REP"
    n.add("HEAD_STRIDE", n.COLS * n.CORES, "Heads of a round: core r of column c does the heads CORES c + r + HEAD_STRIDE i.")
    rounds = n.V_HEADS // n.CORES
    nh = tuple(rounds // n.COLS + (c < rounds % n.COLS) for c in range(n.COLS))
    n.add("COL_NH", nh, "Heads of a core of column c (rounds of the column).")
    n.add("COL_H0", tuple(n.CORES * c for c in range(n.COLS)), "First head of column c.")
    n.add("NH_MAX", max(nh), "Most heads of a core.")
    assert min(nh) >= 1, "each column needs a round: V_HEADS >= COLS * CORES"
    # 16 BDs a mem tile channel: MM2S r has the S and 3 gather BDs a head; MM2S OUT has 2 S' BDs a round and 3 tail BDs
    assert 4 * n.NH_MAX <= 16 and 2 * n.NH_MAX + 5 - n.QK_REP <= 16, "a mem tile channel has 16 BDs"
    # Rows of a channel set: a q|k set (q head | k head) or a v set (v head)
    n.add("QK_CH", 2 * n.DK, "bf16 in a row of a q|k set.")
    n.add("V_CH", n.DV, "bf16 in a row of a v set.")
    n.add("STATE_ROWS", n.TAPS - 1, "Rows of the conv state.")
    n.add("ROW_RAW", 0, "Row of the raw row.")
    n.add("ROW_STATE", n.ROW_RAW + 1, "Row of the first conv state row.")
    n.add("ROW_W", 1 + n.STATE_ROWS, "Row of the first conv weight row.")
    n.add("QK_ROWS", 1 + n.STATE_ROWS + n.TAPS, "Rows of a q|k channel set: raw, state, w.")
    n.add("ROW_Z", n.QK_ROWS, "Row of z in a v channel set.")
    n.add("V_ROWS", n.QK_ROWS + 1, "Rows of a v channel set: raw, state, w, z.")
    # Stage 0 buffer of a core (words): x, ssm_norm, A, dt_bias
    n.add("X_WORDS", n.D // 2, "Words of x.")
    n.add("NORM_WORDS", n.DV // 2, "Words of ssm_norm.")
    n.add("XN_NORM", n.X_WORDS, "Word of ssm_norm in the stage 0 buffer.")
    n.add("XN_A", n.XN_NORM + n.NORM_WORDS, "Word of A (fp32 [V_HEADS]) in the stage 0 buffer.")
    n.add("XN_DT", n.XN_A + n.V_HEADS, "Word of dt_bias (fp32 [V_HEADS]) in the stage 0 buffer.")
    n.add("XN_WORDS", n.XN_DT + n.V_HEADS, "Words of the stage 0 buffer.")
    # Head input buffer of a core (words): q|k set, v set + z, ab_w of the v head
    # The ab_w record of a v head in DDR is the same as pack_ab_w makes (gdn_prefill reads it too)
    n.add("ABW_A", n.D, "Word of A in an ab_w record.")
    n.add("ABW_DT", n.D + 1, "Word of dt_bias in an ab_w record.")
    n.add("ABW_WORDS", n.D + 16, "Words of the ab_w record of a v head.")
    n.add("AB_WORDS", n.D, "Words of alpha | beta (bf16 [D] each) of a v head in L1.")
    n.add("GIN_V", n.QK_ROWS * n.QK_CH // 2, "Word of the v set in the head input.")
    n.add("GIN_AB", n.GIN_V + n.V_ROWS * n.V_CH // 2, "Word of ab_w in the head input.")
    n.add("GIN_WORDS", n.GIN_AB + n.AB_WORDS, "Words of the head input.")
    # The stream tail of a head (words): y, the new conv state of the q|k and v sets
    n.add("Y_WORDS", n.DV // 2, "Words of y of a head.")
    n.add("QK_ST_WORDS", n.STATE_ROWS * n.QK_CH // 2, "Words of the new conv state of a q|k set.")
    n.add("V_ST_WORDS", n.STATE_ROWS * n.V_CH // 2, "Words of the new conv state of a v set.")
    n.add("TAIL_WORDS", n.Y_WORDS + n.QK_ST_WORDS + n.V_ST_WORDS, "Words of the tail of a head.")
    # Scratch of a core (words)
    n.add("SCR_AB", 0, "Scratch: a | b | A | dt_bias of the v head, fp32 [4][LANES].")
    n.add("SCR_DB", 4 * n.LANES, "Scratch: decay | beta, fp32 [2][LANES].")
    n.add("SCR_O", n.SCR_DB + 2 * n.LANES, "Scratch: o of a head, bf16 [DV].")
    n.add("SCR_QK", n.SCR_O + n.DV // 2, "Scratch: the conv of the q|k set, bf16 [QK_CH].")
    n.add("SCR_V", n.SCR_QK + n.QK_CH // 2, "Scratch: the conv of the v set, bf16 [V_CH].")
    n.add("SCR_Y", n.SCR_V + n.V_CH // 2, "Scratch: y of the head, bf16 [DV].")
    n.add("SCR_WORDS", n.SCR_Y + n.Y_WORDS, "Words of the scratch of a core.")
    # Shim DMA channels. MM2S r: the inputs of one area and S of core r (MM2S 3: stage 0).
    n.add("SHIM_MM2S_X", 3, "Shim MM2S channel of stage 0.")
    n.add("SHIM_S2MM_OUT", (0, 1), "Shim S2MM channel of pair p: its S', y and the new conv state.")
    # Shim BDs (spec 7.4.4, p.336): MM2S 0, 1 and S2MM 0 use BDs 0..15, MM2S 2, 3 and S2MM 1 use BDs 16..31.
    n.add("SHIM_BD_IN", (0, 5, 16, 18), "First shim BD of MM2S channel r: its inputs, ab, then S (the last BD).")
    n.add("SHIM_BD_OUT", (10, 23), "First shim BD of the S2MM channel of pair p (4 BDs: S', y, q|k state, v state).")
    n.add("SHIM_BD_QK1", (14, 27), "Shim BD of pair p for the q|k state of the odd core (QK_REP 1 only).")
    return n


def design(n, trace_size=0):
    MM2S, S2MM = DMAChannelDir.MM2S, DMAChannelDir.S2MM
    w32 = np.int32
    x_ty = np.ndarray[(n.XN_WORDS,), np.dtype[w32]]
    g_ty = np.ndarray[(n.GIN_WORDS,), np.dtype[w32]]
    ring_ty = np.ndarray[(n.SLABS * n.SLAB_WORDS,), np.dtype[w32]]
    scr_ty = np.ndarray[(n.SCR_WORDS,), np.dtype[w32]]
    SW = n.SLAB_WORDS
    HW = n.HEAD_SLABS * SW  # words of S of a head
    TW = n.TAIL_WORDS
    HS = n.HEAD_STRIDE

    C, Q = n.CORES, n.CORES // n.QK_REP  # cores, q (or k) heads of a column round
    assert n.ROW_RAW == 0 and n.ROW_STATE == 1 and n.ROW_W == 1 + n.STATE_ROWS and n.ROW_Z == n.V_ROWS - 1
    QKR = Q * n.DK            # words of a q|k row of a round in an area: [q | k][Q][DK] bf16
    VR = C * n.DV // 2        # words of a v row of a round in an area: [C][DV] bf16
    DKW, DVW = n.DK // 2, n.DV // 2

    def bd(buf, length, acq, rel, nxt, offset=0, value_to_acquire=1, value_to_release=1, **kw):
        """One BD block: acquire `acq`, move `length` words, release `rel`, go to `nxt`. No lock: None."""
        if acq is not None:
            use_lock(acq, LockAction.AcquireGreaterEqual, value=value_to_acquire)
        dma_bd(buf, offset=offset, transfer_len=length, **kw)
        if rel is not None:
            use_lock(rel, LockAction.Release, value=value_to_release)
        next_bd(nxt)

    @device(AIEDevice.npu3)
    def _():
        kernel = external_func(
            "gdn_decode_core", inputs=[x_ty, g_ty, ring_ty, scr_ty] + [np.int32] * 8,
            link_with="gdn_decode.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.CORES)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0 (uC 0; packet id =
        # column), on the two Control32 channels (shim BDs 16..31 report on channel 1): the sequence runs
        # on uC 0 only. Make all token flows before the launch routes, else the router finds no routing.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        # The trace build (trace_size > 0) runs the sequence below, not the launch library
        if not trace_size:
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            nh = n.COL_NH[c]

            # ---------------------------------------------------------- cores
            for r in range(n.CORES):
                ct = cores[c][r]
                tag = f"{c}_{r}"
                xn = buffer(ct, x_ty, name=f"stage0_x_norm_A_dt_{tag}")
                gin = buffer(ct, g_ty, name=f"head_in_qk_v_z_ab_{tag}")
                ring = buffer(ct, ring_ty, name=f"S_slab_ring_{tag}")
                scr = buffer(ct, scr_ty, name=f"scratch_{tag}")

                g_prod = lock(ct, lock_id=LOCK_G_PROD, init=1)
                g_cons = lock(ct, lock_id=LOCK_G_CONS, init=0)
                s_prod = lock(ct, lock_id=LOCK_S_PROD, init=n.SLABS)
                s_cons = lock(ct, lock_id=LOCK_S_CONS, init=0)
                x_prod = lock(ct, lock_id=LOCK_X_PROD, init=1)
                x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)

                @core(ct, stack_size=4096)
                def _():
                    for _ in range_(sys.maxsize):  # one iteration a launch
                        kernel(xn, gin, ring, scr, constant(nh), constant(n.COL_H0[c] + r),
                               constant(CORE_LOCK_BASE + LOCK_G_PROD), constant(CORE_LOCK_BASE + LOCK_G_CONS),
                               constant(CORE_LOCK_BASE + LOCK_S_PROD), constant(CORE_LOCK_BASE + LOCK_S_CONS),
                               constant(CORE_LOCK_BASE + LOCK_X_PROD), constant(CORE_LOCK_BASE + LOCK_X_CONS))

                @mem(ct)
                def _(block):
                    # S2MM CT_S2MM_G: per head, HEAD_SLABS slabs in the slab ring, then the head input
                    assert n.HEAD_SLABS == 4 and n.SLABS == 4
                    dma_start(S2MM, CT_S2MM_G, dest=block[1], chain=block[6])
                    with block[1]:
                        bd(ring, SW, s_prod, s_cons, block[2], offset=0 * SW)
                    with block[2]:
                        bd(ring, SW, s_prod, s_cons, block[3], offset=1 * SW)
                    with block[3]:
                        bd(ring, SW, s_prod, s_cons, block[4], offset=2 * SW)
                    with block[4]:
                        bd(ring, SW, s_prod, s_cons, block[5], offset=3 * SW)
                    with block[5]:
                        bd(gin, n.GIN_WORDS, g_prod, g_cons, block[1])
                    # S2MM CT_S2MM_X: stage 0, once a launch
                    with block[6]:
                        dma_start(S2MM, CT_S2MM_X, dest=block[7], chain=block[8])
                    with block[7]:
                        bd(xn, n.XN_WORDS, x_prod, x_cons, block[7])
                    with block[8]:
                        EndOp()

            # ------------------------------------------------------- mem tile
            mt = mems[c]
            xm = buffer(mt, x_ty, name=f"mt_stage0_x_norm_A_dt_{c}")
            # The input areas of the column, all rounds and cores (words). A round of an area
            # has the rows of a channel set in the gin order, so one BD sends a set:
            #   A_QK: [nh][QK_ROWS][q | k][Q][DKW]   (raw, state, w)
            #   A_V:  [nh][V_ROWS][C][DVW]           (raw, state, w, z)
            SR = n.STATE_ROWS
            QKS, VS = n.QK_ROWS * QKR, n.V_ROWS * VR  # words of a round of A_QK, A_V
            area_len = (nh * QKS, nh * VS)
            area = [buffer(mt, np.ndarray[(w,), np.dtype[w32]], name=f"mt_in_{tag}_{c}")
                    for w, tag in zip(area_len, ("qk", "v_z"))]
            # ab of core r: [round][AB_WORDS], its own buffer (one writer, one reader)
            ab_m = [buffer(mt, np.ndarray[(nh * n.AB_WORDS,), np.dtype[w32]], name=f"mt_ab_tile{r}_{c}")
                    for r in range(C)]
            # per core: S of all its heads, S' of all its heads (write-behind: the core never waits)
            s_in = [buffer(mt, np.ndarray[(nh * HW,), np.dtype[w32]], name=f"mt_S_in_tile{r}_{c}")
                    for r in range(C)]
            s_out = [buffer(mt, np.ndarray[(nh * HW,), np.dtype[w32]], name=f"mt_S_out_tile{r}_{c}")
                     for r in range(C)]
            # per pair: the tails of its 2 cores, [round][core of the pair][TAIL_WORDS]
            tl = [buffer(mt, np.ndarray[(nh * 2 * TW,), np.dtype[w32]], name=f"mt_tail_y_qkst_vst_pair{p}_{c}")
                  for p in range(2)]

            # Mem tile locks, ids in this order. Do not share locks between cores.
            ids = iter(range(64))
            x_prod = lock(mt, lock_id=next(ids), init=1)
            x_cons = lock(mt, lock_id=next(ids), init=0)
            # area a (A_QK, A_V): free (init C nh: a read a round and core) and full. The writer of an area
            # takes C nh free and gives C nh full; each reader takes 1 full and gives 1 free a round.
            a_free = [lock(mt, lock_id=next(ids), init=C * nh) for _ in range(2)]
            a_full = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            # ab of core r: free (init nh) and full, one writer and one reader
            ab_free = [lock(mt, lock_id=next(ids), init=nh) for _ in range(C)]
            ab_full = [lock(mt, lock_id=next(ids), init=0) for _ in range(C)]
            # mid locks: the first part of A_QK (A_V) gives one to the second, the second to the third
            qk_mid = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            v_mid = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            # S of core r: free (init nh: a buffer a head) and full, one writer and one reader
            s_free = [lock(mt, lock_id=next(ids), init=nh) for _ in range(C)]
            s_full = [lock(mt, lock_id=next(ids), init=0) for _ in range(C)]
            # S' of core r: the same
            so_prod = [lock(mt, lock_id=next(ids), init=nh) for _ in range(C)]
            so_cons = [lock(mt, lock_id=next(ids), init=0) for _ in range(C)]
            # tails of pair p: free (init: its 2 nh tails) and full; the 3 readers (y, q|k state,
            # v state) run in turn through 2 relay locks (3 at QK_REP 1)
            tl_free = [lock(mt, lock_id=next(ids), init=2 * nh) for _ in range(2)]
            tl_full = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            tl_mid1 = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            tl_mid2 = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)]
            # QK_REP 1: a 4th reader (the q|k state of the odd core) after a 3rd relay lock
            tl_mid3 = [lock(mt, lock_id=next(ids), init=0) for _ in range(2)] if n.QK_REP == 1 else tl_mid2

            @memtile_dma(mt)
            def _(block):
                # MM2S MT_MM2S_X --> each core: stage 0
                dma_start(MM2S, MT_MM2S_X, dest=block[1], chain=block[2])
                with block[1]:
                    bd(xm, n.XN_WORDS, x_cons, x_prod, block[1])
                b = 2  # the block of the next dma_start; its BDs are the blocks b + 1 ..

                def chain(d, ch, bds):
                    """A BD loop on channel ch: bds = [(buf, length, acq, rel, kw)]."""
                    nonlocal b
                    first, last = b + 1, b + len(bds)
                    with block[b]:
                        dma_start(d, ch, dest=block[first], chain=block[last + 1])
                    for k, (buf, length, acq, rel, kw) in enumerate(bds):
                        with block[first + k]:
                            bd(buf, length, acq, rel, block[first if first + k == last else first + k + 1], **kw)
                    b = last + 1

                # Writers: S2MM MT_S2MM_IN[r] <-- shim MM2S r (the order of the shim BDs, one a part,
                # all rounds): a mem BD with strides puts the part of each round in its place.
                #   0: q|k raw (row 0 of A_QK), state (rows 1 .. SR), w (the rows after), ab, S of core 0
                #   1: v raw | z (rows 0, ROW_Z of A_V), state, w, ab, S of core 1
                #   2: ab, S of core 2
                #   3: stage 0, ab, S of core 3
                # The first part of an area takes C nh free, the last gives C nh full.
                R1 = 1 + SR  # the row of the w part: after raw and the state rows
                writer = [
                    [(area[0], nh * QKR, a_free[0], qk_mid[0], dict(sizes=[nh, QKR], strides=[QKS, 1], value_to_acquire=C * nh)),
                     (area[0], nh * SR * QKR, qk_mid[0], qk_mid[1],
                      dict(offset=QKR, sizes=[nh, SR * QKR], strides=[QKS, 1])),
                     (area[0], nh * n.TAPS * QKR, qk_mid[1], a_full[0],
                      dict(offset=R1 * QKR, sizes=[nh, n.TAPS * QKR], strides=[QKS, 1], value_to_release=C * nh))],
                    [(area[1], 2 * nh * VR, a_free[1], v_mid[0],
                      dict(sizes=[2, nh, VR], strides=[n.ROW_Z * VR, VS, 1], value_to_acquire=C * nh)),
                     (area[1], nh * SR * VR, v_mid[0], v_mid[1],
                      dict(offset=VR, sizes=[nh, SR * VR], strides=[VS, 1])),
                     (area[1], nh * n.TAPS * VR, v_mid[1], a_full[1],
                      dict(offset=R1 * VR, sizes=[nh, n.TAPS * VR], strides=[VS, 1], value_to_release=C * nh))],
                    [],
                    [(xm, n.XN_WORDS, x_prod, x_cons, {})],
                ]
                for r in range(C):
                    writer[r] += [(ab_m[r], nh * n.AB_WORDS, ab_free[r], ab_full[r],
                                   dict(value_to_acquire=nh, value_to_release=nh))]
                    writer[r] += [(s_in[r], HW, s_free[r], s_full[r], dict(offset=i * HW)) for i in range(nh)]
                    chain(S2MM, MT_S2MM_IN[r], writer[r])

                    # Reader r: MM2S r --> core r. Per head: S, then the gin: the q|k set of the head
                    # j = r / QK_REP, the v set (with z), ab. The S BD first: its lock is private to the
                    # core, so a reader cannot wrap into the next launch before the shim sends it (Hazard).
                    j = r // n.QK_REP
                    bds = []
                    for i in range(nh):
                        bds += [
                            (s_in[r], HW, s_full[r], s_free[r], dict(offset=i * HW)),
                            (area[0], n.GIN_V, a_full[0], a_free[0],
                             dict(offset=i * QKS + j * DKW, sizes=[n.QK_ROWS, 2, DKW], strides=[QKR, QKR // 2, 1])),
                            (area[1], n.GIN_AB - n.GIN_V, a_full[1], a_free[1],
                             dict(offset=i * VS + r * DVW, sizes=[n.V_ROWS, DVW], strides=[VR, 1])),
                            (ab_m[r], n.AB_WORDS, ab_full[r], ab_free[r], dict(offset=i * n.AB_WORDS)),
                        ]
                    chain(MM2S, r, bds)

                    # S2MM MT_S2MM_CORE[r] <-- core r stream: per round, S', then the tail into the
                    # buffer of the pair [round][core of the pair]
                    bds = []
                    for i in range(nh):
                        bds.append((s_out[r], HW, so_prod[r], so_cons[r], dict(offset=i * HW)))
                        bds.append((tl[r // 2], TW, tl_free[r // 2], tl_full[r // 2],
                                    dict(offset=(2 * i + r % 2) * TW)))
                    chain(S2MM, MT_S2MM_CORE[r], bds)

                # MM2S MT_MM2S_OUT[p] --> shim S2MM SHIM_S2MM_OUT[p]: per round S' of core 2p, then
                # 2p + 1; when all tails are in: y of the 2 cores of each round, the q|k state of the
                # even core ([SR][q | k][DKW] in its tail; one q|k head a pair at QK_REP 2), at QK_REP 1
                # then the one of the odd core, the v state of both.
                assert n.QK_CH // 2 == 2 * DKW
                for p in range(2):
                    bds = [(s_out[2 * p + q], HW, so_cons[2 * p + q], so_prod[2 * p + q], dict(offset=i * HW))
                           for i in range(nh) for q in range(2)]
                    bds += [
                        (tl[p], nh * 2 * n.Y_WORDS, tl_full[p], tl_mid1[p],
                         dict(sizes=[nh, 2, n.Y_WORDS], strides=[2 * TW, TW, 1], value_to_acquire=2 * nh)),
                        (tl[p], nh * n.QK_ST_WORDS, tl_mid1[p], tl_mid2[p],
                         dict(offset=n.Y_WORDS, sizes=[nh, n.QK_ST_WORDS], strides=[2 * TW, 1])),
                    ]
                    if n.QK_REP == 1:
                        bds.append((tl[p], nh * n.QK_ST_WORDS, tl_mid2[p], tl_mid3[p],
                                    dict(offset=TW + n.Y_WORDS, sizes=[nh, n.QK_ST_WORDS], strides=[2 * TW, 1])))
                    bds += [
                        (tl[p], nh * 2 * n.V_ST_WORDS, tl_mid3[p], tl_free[p],
                         dict(offset=n.Y_WORDS + n.QK_ST_WORDS, sizes=[nh, 2, n.V_ST_WORDS],
                              strides=[2 * TW, TW, 1], value_to_release=2 * nh)),
                    ]
                    chain(MM2S, MT_MM2S_OUT[p], bds)

                with block[b]:
                    EndOp()

            # ---------------------------------------------------------- flows
            shim, col = shims[c], cores[c]
            for r in range(n.CORES):
                flow(shim, WireBundle.DMA, r, mt, WireBundle.DMA, MT_S2MM_IN[r])
                flow(mt, WireBundle.DMA, r, col[r], WireBundle.DMA, CT_S2MM_G)
                flow(mt, WireBundle.DMA, MT_MM2S_X, col[r], WireBundle.DMA, CT_S2MM_X)
                flow(col[r], WireBundle.Core, 0, mt, WireBundle.DMA, MT_S2MM_CORE[r])
            for p in range(2):
                flow(mt, WireBundle.DMA, MT_MM2S_OUT[p], shim, WireBundle.DMA, n.SHIM_S2MM_OUT[p])

        # Trace units: cores 0 and 1 of column 0 (pair 0) and its mem tile. With more units the traces lost
        # events ("trace overrun") on a fast design. The packet ids 16.. are above the token ids (0..2).
        # Mem tile SEL0: S2MM MT_S2MM_CORE[0] (the stream of core 0), MM2S MT_MM2S_OUT[0] (pair 0 to the shim).
        if trace_size:
            from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk)
            traces = ptrace.add_traces(trace_size, cores=cores[0][:2], memtiles=mems[:1],
                                       memtile_channel=(MT_S2MM_CORE[0], MT_MM2S_OUT[0]), first_packet_id=16)

        # ------------------------------------------------------------ sequence
        # The sequence of host/gdn_decode_seq.hpp (the launch library builds its own;
        # the trace build runs this one).
        QK_LEN = n.QK_HEADS * n.DK               # bf16 of q (or k) in a qkv row
        ROW_LEN = 2 * QK_LEN + n.V_HEADS * n.DV  # bf16 of a qkv row
        HEAD_LEN = n.DK * n.DV                   # fp32 of the state of a head
        S_RUN_LEN = 2048                         # fp32 of one d0 run of S: a shim d0 size has 12 bits
        S_RUNS = HEAD_LEN // S_RUN_LEN
        name = {}
        for c in range(n.COLS):
            for r in range(n.CORES):
                name[c, MM2S, r] = f"g1_{c}_mm2s{r}"
                shim_dma_allocation(name[c, MM2S, r], shims[c], MM2S, r)
            for ch in n.SHIM_S2MM_OUT:
                name[c, S2MM, ch] = f"g1_{c}_s2mm{ch}"
                shim_dma_allocation(name[c, S2MM, ch], shims[c], S2MM, ch)

        # The XRT kernel "main:sequence"; argument i of the host is the tensor i here.
        if not trace_size:
            @runtime_sequence(np.ndarray[(1,), np.dtype[np.int32]])
            def sequence(_unused):
                pass
            return

        @runtime_sequence(
            np.ndarray[(n.Z_OFFSET + n.V_HEADS * n.DV,), np.dtype[bfloat16]],  # qkvz: qkv row, z at Z_OFFSET
            np.ndarray[(n.TAPS * ROW_LEN,), np.dtype[bfloat16]],         # conv_w
            np.ndarray[(n.STATE_ROWS * ROW_LEN,), np.dtype[bfloat16]],   # conv_state
            np.ndarray[(n.D,), np.dtype[bfloat16]],                      # x
            np.ndarray[(n.V_HEADS * n.ABW_WORDS,), np.dtype[np.int32]],  # ab_w (pack_ab_w records)
            np.ndarray[(n.V_HEADS * HEAD_LEN,), np.dtype[np.float32]],   # S
            np.ndarray[(n.DV,), np.dtype[bfloat16]],                     # ssm_norm
            np.ndarray[(n.V_HEADS * n.DV,), np.dtype[bfloat16]],         # y
        )
        def sequence(qkvz, conv_w, conv_state, x, ab_w, S, ssm_norm, y):
            if trace_size:
                ptrace.start_traces(trace_size, traces)

            def copy(c, d, ch, bd_id, buf, off, sizes, strides, token=False):
                npu_dma_memcpy_nd(metadata=name[c, d, ch], bd_id=bd_id, mem=buf,
                                  offsets=[0, 0, 0, off], sizes=sizes, strides=strides, issue_token=token)

            Q = C // n.QK_REP
            SR = n.STATE_ROWS
            qk_step = HS // n.QK_REP * n.DK
            S_ALL = lambda nh, runs: ([1, nh, runs, S_RUN_LEN], [0, HS * HEAD_LEN, S_RUN_LEN, 1])  # S of nh rounds
            for c in range(n.COLS):
                nh, hc = n.COL_NH[c], n.COL_H0[c]
                AB_ALL = ([1, 1, nh, n.AB_WORDS], [0, 0, HS * n.ABW_WORDS, 1])  # ab of the nh heads of a core
                qk, v = hc // n.QK_REP * n.DK, 2 * QK_LEN + hc * n.DV
                b = n.SHIM_BD_IN
                # MM2S 0: the q|k rows (raw, state, w) of all rounds, then S of core 0
                copy(c, MM2S, 0, b[0], qkvz, qk, [1, nh, 2, Q * n.DK], [0, qk_step, QK_LEN, 1])
                copy(c, MM2S, 0, b[0] + 1, conv_state, qk, [nh, SR, 2, Q * n.DK], [qk_step, ROW_LEN, QK_LEN, 1])
                copy(c, MM2S, 0, b[0] + 2, conv_w, qk, [nh, n.TAPS, 2, Q * n.DK], [qk_step, ROW_LEN, QK_LEN, 1])
                copy(c, MM2S, 0, b[0] + 3, ab_w, hc * n.ABW_WORDS, *AB_ALL)
                copy(c, MM2S, 0, b[0] + 4, S, hc * HEAD_LEN, *S_ALL(nh, S_RUNS))
                # MM2S 1: the v rows (raw | z, state, w) of all rounds, then S of core 1
                copy(c, MM2S, 1, b[1], qkvz, v, [1, 2, nh, C * n.DV], [0, n.Z_OFFSET - 2 * QK_LEN, HS * n.DV, 1])
                copy(c, MM2S, 1, b[1] + 1, conv_state, v, [1, nh, SR, C * n.DV], [0, HS * n.DV, ROW_LEN, 1])
                copy(c, MM2S, 1, b[1] + 2, conv_w, v, [1, nh, n.TAPS, C * n.DV], [0, HS * n.DV, ROW_LEN, 1])
                copy(c, MM2S, 1, b[1] + 3, ab_w, (hc + 1) * n.ABW_WORDS, *AB_ALL)
                copy(c, MM2S, 1, b[1] + 4, S, (hc + 1) * HEAD_LEN, *S_ALL(nh, S_RUNS))
                # MM2S 2: ab (alpha | beta, no A, dt_bias) of the heads of core 2, then its S
                copy(c, MM2S, 2, b[2], ab_w, (hc + 2) * n.ABW_WORDS, *AB_ALL)
                copy(c, MM2S, 2, b[2] + 1, S, (hc + 2) * HEAD_LEN, *S_ALL(nh, S_RUNS))
                # MM2S 3: stage 0 (x bf16 [D]; ssm_norm bf16 [DV]; A, dt_bias fp32 words), ab and S of core 3
                copy(c, MM2S, n.SHIM_MM2S_X, b[3], x, 0, [1, 1, 1, n.D], [0, 0, 0, 1])
                copy(c, MM2S, n.SHIM_MM2S_X, b[3] + 1, ssm_norm, 0, [1, 1, 1, n.DV], [0, 0, 0, 1])
                copy(c, MM2S, n.SHIM_MM2S_X, b[3] + 2, ab_w, n.ABW_A, [1, 2, n.V_HEADS, 1],
                     [0, n.ABW_DT - n.ABW_A, n.ABW_WORDS, 1])
                copy(c, MM2S, 3, b[3] + 3, ab_w, (hc + 3) * n.ABW_WORDS, *AB_ALL)
                copy(c, MM2S, 3, b[3] + 4, S, (hc + 3) * HEAD_LEN, *S_ALL(nh, S_RUNS))
                # Pair p (cores 2p, 2p + 1): the heads h, h + 1 of each round, the q|k head h / QK_REP.
                # S2MM SHIM_S2MM_OUT[p]: S' of all rounds, y, the q|k state, the v state (token on the last).
                for p in range(2):
                    h, o = hc + 2 * p, n.SHIM_BD_OUT[p]
                    ch = n.SHIM_S2MM_OUT[p]
                    copy(c, S2MM, ch, o, S, h * HEAD_LEN, *S_ALL(nh, 2 * S_RUNS))
                    copy(c, S2MM, ch, o + 1, y, h * n.DV, [1, 1, nh, 2 * n.DV], [0, 0, HS * n.DV, 1])
                    copy(c, S2MM, ch, o + 2, conv_state, h // n.QK_REP * n.DK, [nh, SR, 2, n.DK],
                         [qk_step, ROW_LEN, QK_LEN, 1])
                    if n.QK_REP == 1:
                        copy(c, S2MM, ch, n.SHIM_BD_QK1[p], conv_state, (h + 1) * n.DK, [nh, SR, 2, n.DK],
                             [qk_step, ROW_LEN, QK_LEN, 1])
                    copy(c, S2MM, ch, o + 3, conv_state, 2 * QK_LEN + h * n.DV, [nh, 2, SR, n.DV],
                         [HS * n.DV, n.DV, ROW_LEN, 1], token=True)

            # Wait for the outputs: S2MM dma_memcpy_nd issues a token per push on AIE4.
            n_s2mm = 4 + (1 if n.QK_REP == 1 else 0)
            for c in range(n.COLS):
                for ch in n.SHIM_S2MM_OUT:
                    for _ in range(n_s2mm):
                        npu_dma_wait(name[c, S2MM, ch])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default gdn_decode/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write gdn_decode_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0,
                    help="bytes of the trace buffer (make trace); 0: no trace, the launch library build")
    args = ap.parse_args()
    numbers = make_numbers(args.config)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, args.trace_size)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)
