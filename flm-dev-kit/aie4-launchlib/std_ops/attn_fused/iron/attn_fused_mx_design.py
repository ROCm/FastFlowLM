#
# attn_fused/mxint8/iron/attn_fused_mx_design.py -- decode attention on an MXINT8 KV cache, with the q / k norm and
# the rope in the attention cores.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The attn_fused_mx design. It is the only place of the numbers.

  python3 attn_fused_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 attn_fused_mx_design.py [--config PATH] --header PATH   write attn_fused_mx_params.hpp

The KV cache is MXINT8: a row of a head is 8 blocks of 33 B ([E][32 int8], 264 B, MX_ROW_WORDS int32). The DMAs
move the blocks as plain bytes: a K / V block (BLK rows) goes as it is from DDR to the mem tile and to the core.
The core uses the MX blocks as the B operand of the MX MMAC (QK) and of an identity MX MMAC (V transposed, PV).
The new k and v rows go to the cache as MXINT8 (the hardware quantize rule, common/mxint8_ref.py).

There are no norm cores. Each attention core gets the header of the call (the
param with the rope row of the token, the qkv row, the norms), and makes the
(normed,) roped q and k of its kv head itself. So the attention does not wait for
a norm stage on other cores and for the controller ops in front of it.

The host writes the rope row of the token behind the param (PARAM_IDX_ROPE):
no shim BD address for the rope table on the device.

Two config flags change the kernel and the data flow:
  HAS_QK_NORM  true: q and k get the RMS norm (weights q_norm | k_norm in the header), then the rope.
               false: the rope only; the header has no norm weights (one shim BD less).
  HAS_GATE     true: the qkv row is q | gate | k | v; the output is sigmoid(gate) * attention, written
               over the gate of the kv head in the header.
               false: the qkv row is q | k | v; the output is the attention, written over the q of the
               kv head in the header (the kernel is done with q by then).

Sizes: HEAD_DIM 256, KV_HEADS 2 or 4 (the floorplans), each pos up to kv_rows - BLK.

make trace (--trace-size): the same cores, plus the trace units on the cores of kv head 0 and one runtime sequence for
one call at TRACE_POS (static: the lengths and the DDR addresses of the cache rows are known, so no uC work and no BDW
words). The order of the DMA pushes is that of the host sequence, not its timing.

Per column with attention cores:
  shim MM2S 0 --> mem S2MM MT_S2MM_IN[0]: the header (param | rope row, then qkv | norms), then K of h 0
  shim MM2S t --> mem S2MM MT_S2MM_IN[t]: V of h 0, K of h 1, V of h 1 (t = 1, 2, 3)
  mem MM2S r  --> core r S2MM CT_S2MM_KV: the header, then the K / V blocks of its unit
  core MM2S CT_MM2S_OUT --> the next core S2MM CT_S2MM_PY (the partial), or shim c S2MM h (unit 0):
                  the new k row, the new v row (cache rows at pos), then the output of the kv head

Core (c, 0) changes pos into the length of the K / V streams of its column
(LEN buffer, LEN lock). Core (c, BDW_ROW) of a column with unit 0 changes pos
into the shim BD words of the cache rows of the column's heads (RTP: the
address of row 0 of the column's head 0, from the row BDs as written, and
kv_rows; BDW buffer and lock), before its own blocks.

Locks (counting semaphores) of a core: param, header, kv, py, out (+ 2 that
pass the output on between its 3 BDs), LEN, RTP, BDW. The kernel does the
core locks. The core body gives it the lock values (CORE_LOCK_BASE + lock id).

Ping-pong: PP_LEN int32 words a core. PP_IDX_KV is the kv buffer of the next
block. The core sets the words to 0 (zero_int32) one time, before its loop.
"""

import argparse
import math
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
    lock,
    mem,
    memtile_dma,
    packetflow,
    tile,
)
from aie.dialects.aie import shim_dma_allocation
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
    "HEAD_DIM": (int, "Dimension of a head (q, k and v)."),
    "Q_HEADS": (int, "Query heads."),
    "KV_HEADS": (int, "Key / value heads."),
    "ROPE_DIM": (int, "Dimensions of a head that get the rope; bf16 in a rope row [cos | sin]."),
    "EPS": (float, "The epsilon of the RMS norm."),
    "HAS_QK_NORM": (bool, "q and k get the RMS norm (weights in the header) before the rope; false: the rope only."),
    "HAS_GATE": (bool, "The qkv row has a gate after q and the output is sigmoid(gate) * attention; false: no gate."),
}

FIRST_ROW = 2  # array row of the first core
# Core stack. GROUP 8 uses the asm leaves (4096 B is enough). The C path of other
# GROUP values keeps GROUP accumulators of the MMAC per loop: 4480 B measured at GROUP 4.
STACK_BYTES_ASM = 4096
STACK_BYTES_C = 5120

# Core DMA channels
CT_S2MM_KV = 1   # the header, then the K / V blocks
CT_S2MM_PY = 0   # the partial of the previous core
CT_MM2S_OUT = 0  # the partial, or the new rows and the output

# Mem tile DMA channels: S2MM t from shim MM2S t (the switch reaches them)
MT_S2MM_IN = (0, 1, 4, 5)  # header + K0, V0, K1, V1

# Core lock ids (the kernel gets CORE_LOCK_BASE + id)
(LOCK_P_FREE, LOCK_P_FULL, LOCK_H_FREE, LOCK_H_FULL, LOCK_KV_PROD, LOCK_KV_CONS, LOCK_PY_FREE, LOCK_PY_FULL,
 LOCK_O_FREE, LOCK_O_FULL, LOCK_O_PASS1, LOCK_O_PASS2, LOCK_LEN, LOCK_RTP, LOCK_BDW) = range(15)


def is_attn(n, c, r):
    """Core (c, r) is an attention core (the others are idle)."""
    return (r & 1) < n.COL_UNITS[c]


def has_last(n, c):
    """Column c has the last cores (unit 0): they send the new rows and the output."""
    return n.COL_UNITS[c] > 0 and n.COL_UNIT0[c] == 0


def next_in_chain(n, c, r):
    """The core that the partial of attention core (c, r) goes to."""
    if r & 1:
        return (c, r - 1)
    return (c - 1, r + n.COL_UNITS[c - 1] - 1)


def unit_of(n, c, r):
    """The unit of attention core (c, r)."""
    return n.COL_UNIT0[c] + (r & 1)


def make_numbers(config):
    n = Numbers("attn_fused_mx", "attn_fused_mxint8/iron/attn_fused_mx_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "attn_fused_mx", "The name of this program in the package.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    if n.HEAD_DIM != 256 or n.KV_HEADS not in (2, 4):
        sys.exit(f"attn_fused_mx: HEAD_DIM {n.HEAD_DIM}, KV_HEADS {n.KV_HEADS}: the design is for HEAD_DIM 256 "
                 "and 2 or 4 kv heads")
    # Attention floorplan: units u of a head on rows 2 h + (u - COL_UNIT0[c]) of column c
    n.add("COL_HEADS", 2, "kv heads of a column with attention cores: h 0 on rows 0, 1; h 1 on rows 2, 3.")
    if n.KV_HEADS == 2:  # each head: two units in column 0, two in column 1, one in column 2
        units, col_head0, col_unit0, col_units = 5, (0, 0, 0), (0, 2, 4), (2, 2, 1)
    else:  # each head: two units in one column; column 2 is idle
        units, col_head0, col_unit0, col_units = 2, (0, 2, 0), (0, 0, 0), (2, 2, 0)
    n.add("UNITS", units, "Units of a kv head. Block b goes to unit b mod UNITS.")
    n.add("COL_HEAD0", col_head0, "kv head h of column c is COL_HEAD0[c] + h.")
    n.add("COL_UNIT0", col_unit0, "The first unit of column c (for each head of the column).")
    n.add("COL_UNITS", col_units, "Units of column c (for each head of the column); 0: no attention.")
    n.add("BDW_ROW", 1, "Core (c, BDW_ROW) of a column with unit 0 writes the BDW words (unit 1 of its head 0).")
    # The attention math (kernel/attn_core.hpp, the op's own copy)
    n.add("GROUP", n.Q_HEADS // n.KV_HEADS, "q heads of a kv head (the rows of a unit).")
    n.add("BLK", 64, "Keys of a block.")
    n.add("SUB", 8, "Blocks summed from zero before they join the partial of the unit.")
    n.add("Y_M", n.GROUP * n.HEAD_DIM, "fp32 index of the max (GROUP) in a partial; y comes first.")
    n.add("Y_L", n.Y_M + n.GROUP, "fp32 index of the sum (GROUP) in a partial.")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(n.HEAD_DIM),
          "Score scale: log2(e) / sqrt(HEAD_DIM) (the softmax is in base 2).")
    n.add("NEG_INF", -1.0e30, "The score of a masked key.")
    # The norm math (kernel/attn_fused_mx.cc)
    n.add("VEC", 32, "bf16 in a norm kernel step.")
    n.add("MAX_HEADS", 16, "Most heads in one norm call (the lanes of one rsqrt vector).")
    assert n.HEAD_DIM % n.VEC == 0 and n.ROPE_DIM == 2 * n.VEC and n.GROUP <= n.MAX_HEADS
    n.add("ROPE_HALF", n.ROPE_DIM // 2, "bf16 of cos (then of sin) in a rope row.")
    # Buffers (int32 words)
    n.add("ROW_WORDS", n.HEAD_DIM // 2, "int32 of one bf16 head row (q, k, v, gate, a norm) in the header.")
    n.add("MX_BLOCK", 32, "Values of an MXINT8 block.")
    n.add("MX_BLOCK_BYTES", 33, "Bytes of an MXINT8 block: the exponent (E8M0), then 32 int8.")
    n.add("MX_ROW_BYTES", n.HEAD_DIM // n.MX_BLOCK * n.MX_BLOCK_BYTES, "Bytes of a cache row (MXINT8).")
    n.add("MX_ROW_WORDS", n.MX_ROW_BYTES // 4, "int32 of a cache row (MXINT8).")
    n.add("MX_POP_BYTES", 4 * n.MX_BLOCK_BYTES, "Bytes of one MX load pop (4 blocks: 128 values).")
    n.add("MX_UNIT_BYTES", 72, "Bytes of 64 values as the MX store writes them (8 x [E][8 int8]).")
    n.add("BLOCK_WORDS", n.BLK * n.MX_ROW_WORDS, "int32 of a K (or V) block (MXINT8 rows).")
    n.add("DT", n.HEAD_DIM // 64, "d tiles of the output (64 d each).")
    n.add("Q_WORDS", n.GROUP * n.HEAD_DIM // 2, "int32 of the q (or gate, or out) of one kv head.")
    n.add("QALL_WORDS", n.KV_HEADS * n.Q_WORDS, "int32 of all q (or gate, or out).")
    n.add("QKV_WORDS", (2 if n.HAS_GATE else 1) * n.QALL_WORDS + 2 * n.KV_HEADS * n.ROW_WORDS,
          "int32 of the qkv row: q | gate | k | v (HAS_GATE), else q | k | v.")
    n.add("Y_WORDS", -(-(n.Y_L + n.GROUP) // 32) * 32, "int32 of a partial: y, max, sum (padded).")
    n.add("S_WORDS", n.GROUP * n.BLK // 2, "int32 of the scores of a block.")
    n.add("EYE_WORDS", 64 * 2 * n.MX_BLOCK_BYTES // 4, "int32 of the 64 x 64 MX identity (64 rows of 2 blocks).")
    n.add("QMX_WORDS", n.GROUP * (n.HEAD_DIM // 64) * n.MX_UNIT_BYTES // 4,
          "int32 of the MX q of a unit (the store layout, MX_UNIT_BYTES per 64 values).")
    n.add("ROWQ_WORDS", 2 * (n.HEAD_DIM // 64) * n.MX_UNIT_BYTES // 4,
          "int32 of the new k and v rows in the store layout (before the repack to 33 B blocks).")
    # The header of a core (int32 words): the qkv row, then (HAS_QK_NORM) q_norm | k_norm
    n.add("HDR_IDX_Q", 0, "Index in the header: q of all q heads.")
    n.add("HDR_IDX_OUT", n.QALL_WORDS if n.HAS_GATE else 0,
          "Index in the header: the output of all q heads (it replaces the gate, or q with no gate).")
    n.add("HDR_IDX_K", (2 if n.HAS_GATE else 1) * n.QALL_WORDS, "Index in the header: k of all kv heads.")
    n.add("HDR_IDX_V", n.HDR_IDX_K + n.KV_HEADS * n.ROW_WORDS, "Index in the header: v of all kv heads.")
    n.add("HDR_IDX_NORM", n.QKV_WORDS, "Index in the header: q_norm, then k_norm (HAS_QK_NORM only).")
    n.add("HDR_WORDS", n.QKV_WORDS + (2 * n.ROW_WORDS if n.HAS_QK_NORM else 0), "int32 of the header.")
    # The param (int32): the host writes it for each token
    n.add("PARAM_WORDS", 16, "int32 of the param in front of the rope row (64 B: the rope row is a vector load).")
    n.add("PARAM_IDX_POS", 0, "Index in the param: the position of the token (the cache row).")
    n.add("PARAM_IDX_ROPE_OFFSET", 1, "Index in the param: the rope row minus pos (the host uses it; signed).")
    n.add("PARAM_IDX_ROPE", n.PARAM_WORDS, "Index in the pos buffer: the rope row of the token (ROPE_DIM bf16).")
    n.add("POS_WORDS", n.PARAM_WORDS + n.ROPE_DIM // 2, "int32 of the pos buffer: the param, then the rope row.")
    # RTP of the core that writes the BDW words
    n.add("RTP_IDX_KV_ROWS", 0, "Index in the RTP buffer: rows of a head in the KV cache.")
    n.add("RTP_IDX_K_BD", 2, "Index in the RTP buffer: BD words 1, 0 of the K cache.")
    n.add("RTP_IDX_V_BD", 4, "Index in the RTP buffer: BD words 1, 0 of the V cache.")
    n.add("RTP_LEN", 8, "int32 in the RTP buffer.")
    n.add("RTP_BUF_NAME", "afs_rtp", "The RTP buffer of core (c, BDW_ROW) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("RTP_LOCK_NAME", "afs_rtp_lock", "The RTP lock of core (c, BDW_ROW) is <RTP_LOCK_NAME>_<c>_<r>.")
    n.add("BDW_IDX_ROW", 0, "Index in the BDW buffer: BD words 0, 1 of row pos of K of column head h at + 4 h, "
          "V at + 4 h + 2.")
    n.add("BDW_LEN", 16, "int32 in the BDW buffer.")
    assert n.BDW_IDX_ROW + 4 * n.COL_HEADS <= n.BDW_LEN
    n.add("BDW_BUF_NAME", "afs_bdw", "The BDW buffer of core (c, BDW_ROW) is <BDW_BUF_NAME>_<c>_<r>.")
    n.add("BDW_LOCK_NAME", "afs_bdw_lock", "The BDW lock of core (c, BDW_ROW) is <BDW_LOCK_NAME>_<c>_<r>.")
    # The K / V stream length of a column: core (c, 0) computes it from pos
    n.add("LEN_IDX_WORDS", 0, "Index in the LEN buffer: the length (int32 words) of the K / V streams of the column.")
    n.add("LEN_LEN", 8, "int32 in the LEN buffer of an attention core.")
    n.add("LEN_BUF_NAME", "afs_len", "The LEN buffer of core (c, 0) is <LEN_BUF_NAME>_<c>_0.")
    n.add("LEN_LOCK_NAME", "afs_len_lock", "The LEN lock of core (c, 0) is <LEN_LOCK_NAME>_<c>_0: the core releases it.")
    # Ping-pong buffer of an attention core (int32)
    n.add("PP_IDX_KV", 0, "Index in the ping-pong buffer: the kv buffer of the next block.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    # Shim BDs: MM2S 0 / 1 and S2MM 0 have BDs 0..15, MM2S 2 / 3 and S2MM 1 16..31
    n.add("SHIM_BD_PARAM", 0, "Shim BD of the param and the rope row (MM2S 0).")
    n.add("SHIM_BD_HDR", 1, "First shim BD of the header (MM2S 0): qkv at + 0, the norms at + 1 (HAS_QK_NORM only).")
    n.add("SHIM_BD_KV", (3, 4, 16, 17), "Shim BD of K, V of h 0, K, V of h 1 of a column (MM2S 0..3).")
    n.add("SHIM_BD_ROW", (5, 18), "First shim BD of the cache rows of h (S2MM h of a column with last cores): "
          "k at + 0, v at + 1.")
    n.add("SHIM_BD_OUT", (7, 20), "Shim BD of the out of h (S2MM h of a column with last cores).")
    # make trace: one call (host/trace_attn_fused_mxint8.cpp, the sequence at the end of design())
    n.add("TRACE_KV_ROWS", 4096, "Rows of a head in the cache of the traced call.")
    n.add("TRACE_POS", 2500, "pos of the traced call: 40 blocks, a multiple of UNITS, the last one partial.")
    assert (n.TRACE_POS // n.BLK + 1) % n.UNITS == 0 and n.TRACE_POS + n.BLK <= n.TRACE_KV_ROWS
    return n


def design(n, trace_size=0):
    blk_ty = vector(n.BLOCK_WORDS, np.int32)
    qmx_ty = vector(n.QMX_WORDS, np.int32)
    rowq_ty = vector(n.ROWQ_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    hdr_ty = vector(n.HDR_WORDS, np.int32)
    s_ty = vector(n.S_WORDS, np.int32)
    eye_ty = vector(n.EYE_WORDS, np.int32)
    p_ty = vector(n.POS_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    bdw_ty = vector(n.BDW_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    len_ty = vector(n.LEN_LEN, np.int32)

    def attn_tile(ct, c, r, kernel, zero_int32, make_eye):
        """Attention core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        head = n.COL_HEAD0[c] + (r >> 1)
        first, last = unit_of(n, c, r) == n.UNITS - 1, unit_of(n, c, r) == 0
        writes_bdw = has_last(n, c) and r == n.BDW_ROW
        kv = [buffer(ct, blk_ty, name=f"afs_kv{i}_{tag}") for i in range(2)]
        ym = buffer(ct, y_ty, name=f"afs_ym_{tag}")  # the partial of the unit, sent on
        y = buffer(ct, y_ty, name=f"afs_y_{tag}")    # the blocks since the last merge
        py = buffer(ct, y_ty, name=f"afs_py_{tag}")
        qmx = buffer(ct, qmx_ty, name=f"afs_qmx_{tag}")
        hdr = buffer(ct, hdr_ty, name=f"afs_hdr_{tag}")  # qkv | norms; q, k normed in place; the output in the gate (or q)
        s = buffer(ct, s_ty, name=f"afs_s_{tag}")
        eye = buffer(ct, eye_ty, name=f"afs_eye_{tag}")
        rowq = buffer(ct, rowq_ty, name=f"afs_rowq_{tag}")
        param = buffer(ct, p_ty, name=f"afs_param_{tag}")
        pp = buffer(ct, pp_ty, name=f"afs_pp_{tag}")
        len_buf = buffer(ct, len_ty, name=core_name(n.LEN_BUF_NAME, c, r))
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        bdw = buffer(ct, bdw_ty, name=core_name(n.BDW_BUF_NAME, c, r))

        p_free = lock(ct, lock_id=LOCK_P_FREE, init=1)
        p_full = lock(ct, lock_id=LOCK_P_FULL, init=0)
        h_free = lock(ct, lock_id=LOCK_H_FREE, init=1)
        h_full = lock(ct, lock_id=LOCK_H_FULL, init=0)
        kv_prod = lock(ct, lock_id=LOCK_KV_PROD, init=2)
        kv_cons = lock(ct, lock_id=LOCK_KV_CONS, init=0)
        py_free = lock(ct, lock_id=LOCK_PY_FREE, init=1)
        py_full = lock(ct, lock_id=LOCK_PY_FULL, init=0)
        o_free = lock(ct, lock_id=LOCK_O_FREE, init=1)
        o_full = lock(ct, lock_id=LOCK_O_FULL, init=0)
        o_pass1 = lock(ct, lock_id=LOCK_O_PASS1, init=0)
        o_pass2 = lock(ct, lock_id=LOCK_O_PASS2, init=0)
        lock(ct, lock_id=LOCK_LEN, init=0, sym_name=core_name(n.LEN_LOCK_NAME, c, r))
        rtp_lock = lock(ct, lock_id=LOCK_RTP, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))
        lock(ct, lock_id=LOCK_BDW, init=0, sym_name=core_name(n.BDW_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES_ASM if n.GROUP == 8 else STACK_BYTES_C)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chain starts at buffer 0
            make_eye(eye)
            for _ in range_(sys.maxsize):  # one iteration a launch
                kernel(param, hdr, kv[0], kv[1], ym, y, py, s, eye, qmx, rowq, pp, len_buf, rtp, bdw,
                       constant(head), constant(unit_of(n, c, r)), constant(int(first)), constant(int(last)),
                       constant(int(r == 0)), constant(int(writes_bdw)),
                       constant(n.COL_UNIT0[c]), constant(n.COL_UNITS[c]),
                       *[constant(CORE_LOCK_BASE + i) for i in
                         (LOCK_P_FULL, LOCK_H_FULL, LOCK_KV_PROD, LOCK_KV_CONS, LOCK_PY_FULL, LOCK_O_FULL,
                          LOCK_LEN, LOCK_RTP, LOCK_BDW)])

        # the header (param | rope row, then qkv | norms), then the K / V blocks; each row in 2 halves
        # (half h of row r at h BLK + r, in MX_ROW_WORDS / 2 units): a tile load is one run of pops
        hw = n.MX_ROW_WORDS // 2
        kv_sizes, kv_strides = (n.BLK, 2, hw), (hw, n.BLK * hw, 1)
        head_bds = [Bd(param, p_free, p_full), Bd(hdr, h_free, h_full)]
        if last:  # the new k row, the new v row, then the output (it is in the gate, or q, of the head)
            # the new rows are MXINT8 (MX_ROW_WORDS) at the start of the bf16 k / v rows of the head
            out = [Bd(hdr, o_full, o_pass1, offset=n.HDR_IDX_K + head * n.ROW_WORDS, length=n.MX_ROW_WORDS),
                   Bd(hdr, o_pass1, o_pass2, offset=n.HDR_IDX_V + head * n.ROW_WORDS, length=n.MX_ROW_WORDS),
                   Bd(hdr, o_pass2, o_free, offset=n.HDR_IDX_OUT + head * n.Q_WORDS, length=n.Q_WORDS)]
        else:
            out = [Bd(ym, o_full, o_free)]
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_KV, head_bds + [Bd(b, kv_prod, kv_cons, sizes=kv_sizes, strides=kv_strides) for b in kv],
                  loop_from=len(head_bds)),
            Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, out),
        ]
        if not first:
            chains.append(Chain(DMAChannelDir.S2MM, CT_S2MM_PY, [Bd(py, py_free, py_full)]))

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

        return rtp_lock

    def mem_tile(mt, c):
        """The mem tile of column c: the header of the call and the K / V rings."""
        units = n.COL_UNITS[c]
        n_slots = 2 * units  # two slots for each unit of a head
        slots = range(n_slots)
        att_rows = [r for r in range(n.ROWS) if is_attn(n, c, r)]
        mparam = buffer(mt, p_ty, name=f"afs_mparam_{c}")
        mhdr = buffer(mt, hdr_ty, name=f"afs_mhdr_{c}")
        ring = [[buffer(mt, blk_ty, name=f"afs_ring{t}_{i}_{c}") for i in slots] for t in range(4)]
        mp_free = lock(mt, init=1)
        mp_full = lock(mt, init=0)
        mh_free = lock(mt, init=1)
        mh_full = lock(mt, init=0)
        free = [[lock(mt, init=1) for _ in slots] for t in range(4)]
        full = [[lock(mt, init=0) for _ in slots] for t in range(4)]
        rings = [[Bd(ring[t][i], free[t][i], full[t][i]) for i in slots] for t in range(4)]
        head_in = [Bd(mparam, mp_free, mp_full, release_count=len(att_rows)),
                   Bd(mhdr, mh_free, mh_full, release_count=len(att_rows))]
        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_IN[0], head_in + rings[0], loop_from=len(head_in))]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_IN[t], rings[t]) for t in range(1, 4)]
        for r in att_rows:
            hd, p = r >> 1, r & 1
            head_out = [Bd(mparam, mp_full, mp_free), Bd(mhdr, mh_full, mh_free)]
            body = []
            for i in range(p, n_slots, units):  # the slots of this unit: K, then V, as they are
                body.append(Bd(ring[2 * hd][i], full[2 * hd][i], free[2 * hd][i]))
                body.append(Bd(ring[2 * hd + 1][i], full[2 * hd + 1][i], free[2 * hd + 1][i]))
            chains.append(Chain(DMAChannelDir.MM2S, r, head_out + body, loop_from=len(head_out)))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        kernel = external_func("afs_attn",
                               inputs=[p_ty, hdr_ty, blk_ty, blk_ty, y_ty, y_ty, y_ty, s_ty, eye_ty, qmx_ty, rowq_ty,
                                       pp_ty,
                                       len_ty, rtp_ty, bdw_ty] + [np.int32] * 17, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_eye = external_func("make_eye", inputs=[eye_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0 (uC 0; packet id = column),
        # on the two Control32 channels (shim BDs 16..31 report on channel 1): the sequence runs on uC 0 only.
        # Make all token flows before the launch routes: when they are mixed, the router finds no routing.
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

        rtp_locks = {}  # column -> the RTP lock of core (c, BDW_ROW) (a column with last cores)
        for c in range(n.COLS):
            if not n.COL_UNITS[c]:
                continue
            for r in range(n.ROWS):
                if is_attn(n, c, r):
                    lk = attn_tile(cores[c][r], c, r, kernel, zero_int32, make_eye)
                    if has_last(n, c) and r == n.BDW_ROW:
                        rtp_locks[c] = lk
            mem_tile(mems[c], c)
            for t in range(4):
                dma_flow(shims[c], t, mems[c], MT_S2MM_IN[t])
            for r in range(n.ROWS):
                if is_attn(n, c, r):
                    dma_flow(mems[c], r, cores[c][r], CT_S2MM_KV)
        for c in range(n.COLS):
            for r in range(n.ROWS):
                if not is_attn(n, c, r):
                    continue
                if unit_of(n, c, r) == 0:
                    dma_flow(cores[c][r], CT_MM2S_OUT, shims[c], r >> 1)
                else:
                    nc, nr = next_in_chain(n, c, r)
                    dma_flow(cores[c][r], CT_MM2S_OUT, cores[nc][nr], CT_S2MM_PY)

        if not trace_size:
            # The host makes the sequence (host/attn_fused_mxint8_seq.hpp). With no sequence, aiebu-asm crashes on the
            # full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call at TRACE_POS (host/attn_fused_mxint8_seq.hpp with the addresses
        # and the lengths known: no uC work; host/trace_attn_fused_mxint8.cpp runs it) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # The cores of kv head 0 (all its units); the packet ids 0 .. COLS - 1 are the tokens.
        traced = [cores[c][r] for c in range(n.COLS) for r in range(n.ROWS)
                  if is_attn(n, c, r) and n.COL_HEAD0[c] + (r >> 1) == 0]
        traces = ptrace.add_traces(trace_size, cores=traced, memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_IN[0], 0), first_packet_id=n.COLS)

        def mm2s(c, t):
            return f"afs_mm2s{t}_{c}"

        def s2mm(c, t):
            return f"afs_s2mm{t}_{c}"

        for c in range(n.COLS):
            if not n.COL_UNITS[c]:
                continue
            for t in range(4):
                shim_dma_allocation(mm2s(c, t), shims[c], DMAChannelDir.MM2S, t)
            for h in range(n.COL_HEADS if has_last(n, c) else 0):
                shim_dma_allocation(s2mm(c, h), shims[c], DMAChannelDir.S2MM, h)

        head_words = n.TRACE_KV_ROWS * n.MX_ROW_WORDS
        cache_ty = vector(n.KV_HEADS * head_words, np.int32)
        blocks = n.TRACE_POS // n.BLK + 1

        @runtime_sequence(p_ty, vector(n.QKV_WORDS, np.int32), vector(2 * n.ROW_WORDS, np.int32), cache_ty,
                          cache_ty, vector(n.QALL_WORDS, np.int32))
        def sequence(pos, qkv, norm_w, k, v, out):
            ptrace.start_traces(trace_size, traces)

            def lin(ch, bd, mem, off, words, token=False):
                npu_dma_memcpy_nd(metadata=ch, bd_id=bd, mem=mem, offsets=[0, 0, 0, off], sizes=[1, 1, 1, words],
                                  strides=[0, 0, 0, 1], issue_token=token)

            for c in range(n.COLS):
                if not n.COL_UNITS[c]:
                    continue
                # 1. The header: param | rope row (the host put the rope row of TRACE_POS behind the param),
                #    qkv, the norms
                lin(mm2s(c, 0), n.SHIM_BD_PARAM, pos, 0, n.POS_WORDS)
                lin(mm2s(c, 0), n.SHIM_BD_HDR, qkv, 0, n.QKV_WORDS)
                if n.HAS_QK_NORM:
                    lin(mm2s(c, 0), n.SHIM_BD_HDR + 1, norm_w, 0, 2 * n.ROW_WORDS)
                # 2. The K / V streams, the length known
                for t in range(2 * n.COL_HEADS):
                    at = (n.COL_HEAD0[c] + (t >> 1)) * head_words + n.COL_UNIT0[c] * n.BLOCK_WORDS
                    npu_dma_memcpy_nd(metadata=mm2s(c, t), bd_id=n.SHIM_BD_KV[t], mem=v if t & 1 else k,
                                      offsets=[0, 0, 0, at],
                                      sizes=[1, blocks // n.UNITS, n.COL_UNITS[c] * n.BLK, n.MX_ROW_WORDS],
                                      strides=[0, n.UNITS * n.BLOCK_WORDS, n.MX_ROW_WORDS, 1])
                if not has_last(n, c):
                    continue
                # 3. The core that makes the BDW words waits for its RTP (the BDW words are not used here: the
                #    row BDs have their address), then the cache rows at pos and the output
                npu_rtp_write(core_name(n.RTP_BUF_NAME, c, n.BDW_ROW), n.RTP_IDX_KV_ROWS, n.TRACE_KV_ROWS)
                set_lock_value(rtp_locks[c], 1)
                for h in range(n.COL_HEADS):
                    row = (n.COL_HEAD0[c] + h) * head_words + n.TRACE_POS * n.MX_ROW_WORDS
                    lin(s2mm(c, h), n.SHIM_BD_ROW[h], k, row, n.MX_ROW_WORDS)
                    lin(s2mm(c, h), n.SHIM_BD_ROW[h] + 1, v, row, n.MX_ROW_WORDS)
                    lin(s2mm(c, h), n.SHIM_BD_OUT[h], out, (n.COL_HEAD0[c] + h) * n.Q_WORDS, n.Q_WORDS, token=True)
            for c in range(n.COLS):
                for h in range(n.COL_HEADS if has_last(n, c) else 0):
                    npu_dma_wait(s2mm(c, h))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default attn_fused/mxint8/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write attn_fused_mx_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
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


if __name__ == "__main__":
    main()
