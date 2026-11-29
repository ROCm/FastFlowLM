#
# qk_norm_rope/mxint8/iron/qk_norm_rope_mx_design.py -- q / k RMSNorm + rope, and k and
# v into an MXINT8 KV cache, on the 12 cores of npu3. A copy of qk_norm_rope with the K / V path changed.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The qk_norm_rope_mx design. It is the only place of the numbers.

  python3 qk_norm_rope_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 qk_norm_rope_mx_design.py [--config PATH] --header PATH   write qk_norm_rope_mx_params.hpp

The config (default qk_norm_rope/mxint8/config.toml) has the model numbers. This
file adds the design numbers. The kernel (kernel/qk_norm_rope_mx.cc) and the
host (host/qk_norm_rope_mxint8_seq.hpp) include qk_norm_rope_mx_params.hpp. Do not
write its numbers again in C++.

A launch: L rows of qkv at the positions pos .. pos + L - 1. The qkv input is MX36 ([L][ROW / 32][36 B], the
dqmm_mxint8 x36 output): a core DMAs a row into the tail of its bf16 slot and decodes it in place (deq36).
  q rows = MX36(rope(rmsnorm(q) q_norm))  -> the q output: [L][Q_LEN / 32][36 B] (4 x [E][8 int8] a unit)
  k rows = MX(rope(rmsnorm(k) k_norm))    -> the K cache, rows pos ..  (head-major)
  v rows = MX(v)                          -> the V cache, rows pos ..
MX: the bf16 row as HEAD_DIM / 32 MXINT8 blocks [E][32 int8] (33 B each, MX_ROW_BYTES a row). The k core
converts on its output stream (put_ms_v32mxint8_ebs32): the cache row (head x kv_rows + row) is at
byte (head x kv_rows + row) x MX_ROW_BYTES.
The rope is on dims 0 .. ROPE_DIM - 1 (rotate-half). A rope row is
[cos | sin] (ROPE_DIM bf16) of one position.

Column c does the rows [ROW0(L, c), ROW0(L, c) + ROWS(L, c)) (the host
splits them). Cores 0 .. Q_CORES - 1 do its q rows (core r: rows
Q_CORES j + r). Core K_CORE does its k rows of head 0, of head 1, ... and
then its v rows of each head (a copy). Per column:

  shim MM2S SHIM_MM2S_Q     -> q rows       -> mem S2MM 2 (MT_Q_SLOTS) -> MM2S r     -> core r S2MM 0
  shim MM2S SHIM_MM2S_Q_AUX -> q_norm, rope -> mem S2MM 3 (MT_Q_SLOTS) -> MM2S 5 + r -> core r S2MM 1
  core r MM2S 0 -> q row (MX36) -> mem S2MM 0 / 1 / 4 -> MM2S 4 (core 0, 1, 2 in turn) -> shim S2MM SHIM_S2MM_Q
  shim MM2S SHIM_MM2S_K     -> k rows, v rows                 -> core K_CORE S2MM 0
  shim MM2S SHIM_MM2S_K_AUX -> pos param, k_norm, rope rows   -> core K_CORE S2MM 1
  core K_CORE output stream (put_ms, MXINT8 rows) -> shim S2MM SHIM_S2MM_KV

All BD chains are rings (no BD runs only once): a `rerun` works. The norm tables and the pos param
come in each launch as a header, in items of the rope ring (ROPE_DIM bf16):
  q aux: W_PIECES pieces of q_norm, each Q_CORES times (the mem tile deals one to each q core)
  k aux: K_HDR_PARAM_ROWS items [pos param | pad], then W_PIECES pieces of k_norm
The kernels copy the norm table to their w buffer. The host writes the RTP words before it pushes
the header; a kernel reads them when its header is there (no RTP lock).

The rope rows that a launch reads and the cache rows that it writes depend
on pos, which is in device memory. The k core of each column calculates
the shim BD addresses of its column from pos and from the BD base addresses
(RTP words). It writes them to its BDW buffer and releases the BDW lock. uC 0
(the task tokens of all shims go to the Controller32 of column 0) waits for the
BDW lock of each column, copies the words into the BDs and pushes the BDs.
The k core output stream ends each launch with TLAST: without it the last
partial 512-bit beat (odd rows) stays in the core and the K/V S2MM hangs.

Locks (counting semaphores):
  q core:  q slots: free (init Q_SLOTS) and full (init 0); the kernel frees a slot after it converts the row
           qm slots (MX36 rows): free (init QM_SLOTS) and full (init 0)
           rope:    free (init ROPE_SLOTS) and full (init 0)
  k core:  k ring: K_SLOTS row slots, a BD of K_BLOCK_ROWS rows; a lock operation counts rows.
           free (init K_SLOTS) and full (init 0): the kernel frees a row after it sends it on the stream
           rope:    ROPE_SLOTS_K rope row slots, a BD of ROPE_BLOCK_ROWS rows
           bdw:     init 0; the k core sets it to 1 after it writes the BDW words
  mem:     a free (init 1) and a full (init 0) lock for each slot

The kernels (one call a launch) do the locks; the core body gives them the
lock values (CORE_LOCK_BASE + lock id).

Ping-pong: each core has PP_LEN int32 words. PP_IDX_SLOT is the slot of the
next row, PP_IDX_ROPE the slot of the next rope item, PP_IDX_PHASE (q core)
the rows of the column so far mod Q_CORES (the mem tile deals the rows to
the q cores in turn and goes on over the launches). The kernel reads the
words and writes them back. The core sets the words to 0 (zero_int32) one
time, before its loop.
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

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
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence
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
    "HEAD_DIM": (int, "bf16 in one head."),
    "Q_HEADS": (int, "q heads in a row."),
    "KV_HEADS": (int, "k heads in a row, and v heads in a row."),
    "ROPE_DIM": (int, "Dimensions of a head that get the rope; bf16 in a rope row [cos | sin]."),
    "EPS": (float, "The epsilon of the RMS norm."),
}

FIRST_ROW = 2  # array row of the first core

# Core DMA channels
CT_S2MM_IN = 0
CT_S2MM_AUX = 1
CT_MM2S_OUT = 0
CT_STREAM_OUT = 0  # core output stream port of the k core (put_ms)

# Core lock ids of the locks that the kernels use (they get CORE_LOCK_BASE + id): rows full / done (q rows of a
# q core; the k core: k / v rows full / free), rope items free / full, and the BDW lock of the k core
LOCK_K_FULL, LOCK_K_DONE, LOCK_ROPE_FREE, LOCK_ROPE_FULL, LOCK_BDW = range(5)
LOCK_K_FREE = LOCK_K_DONE  # the k core has no done lock (no MM2S): the id is its free lock
LOCK_Q_FREE = LOCK_K_DONE  # the q core: the kernel frees the q slot (the MM2S sends the qm slot)
LOCK_QM_FREE, LOCK_QM_FULL = 5, 6  # the qm slots of a q core


def make_numbers(config):
    n = Numbers("qk_norm_rope_mx", "qk_norm_rope_mxint8/iron/qk_norm_rope_mx_design.py")
    n.load_config(config, CONFIG)
    n.add("VEC", 32, "bf16 in a kernel step.")
    # MXINT8 cache rows (OCP MXINT8, block 32: [E8M0][32 int8] = 33 B, no pad)
    n.add("MX_BLOCK", 32, "Values in an MXINT8 block.")
    n.add("MX_BLOCK_BYTES", 33, "Bytes of an MXINT8 block: E, then 32 int8.")
    assert n.HEAD_DIM % 128 == 0, "an MX cache row must be whole 32-bit words (HEAD_DIM a multiple of 128)"
    n.add("MX_ROW_BYTES", n.HEAD_DIM // n.MX_BLOCK * n.MX_BLOCK_BYTES, "Bytes of an MXINT8 K / V cache row (one head).")
    n.add("MX_ROW_WORDS", n.MX_ROW_BYTES // 4, "32-bit words of an MXINT8 K / V cache row.")
    n.add("MX_UNIT_BYTES", 36, "Bytes of an MX36 unit of the q output: 32 values as 4 x [E][8 int8].")
    n.add("MAX_HEADS", 16, "Most heads in one kernel call (the lanes of one rsqrt vector).")
    assert n.HEAD_DIM % n.VEC == 0, "HEAD_DIM must be whole vectors"
    assert n.ROPE_DIM == 2 * n.VEC, "the kernel does the rope halves as one vector each"
    assert n.Q_HEADS <= n.MAX_HEADS and n.KV_HEADS <= n.MAX_HEADS
    n.add("ROPE_HALF", n.ROPE_DIM // 2, "bf16 of cos (then of sin) in a rope row.")
    # A qkv row: [q Q_HEADS | gate Q_HEADS | k KV_HEADS | v KV_HEADS] heads
    n.add("Q_LEN", n.Q_HEADS * n.HEAD_DIM, "bf16 of the q heads of a row.")
    assert n.Q_LEN % 64 == 0, "the kernel converts 64 values at a time"
    n.add("QM_ROW_BYTES", n.Q_LEN // n.MX_BLOCK * n.MX_UNIT_BYTES, "Bytes of an MX36 q output row.")
    n.add("QM_ROW_WORDS", n.QM_ROW_BYTES // 4, "32-bit words of an MX36 q output row.")
    n.add("K_AT", 2 * n.Q_HEADS * n.HEAD_DIM, "bf16 index of k in a qkv row.")
    n.add("V_AT", n.K_AT + n.KV_HEADS * n.HEAD_DIM, "bf16 index of v in a qkv row.")
    n.add("ROW", n.V_AT + n.KV_HEADS * n.HEAD_DIM, "Values in a qkv row.")
    # The qkv input is MX36 (32 values = 36 B = 9 words): the cores DMA a row into the tail of a bf16 slot and
    # decode it in place (an identity MX MMAC, kernel deq36)
    n.add("MX_UNIT_WORDS", n.MX_UNIT_BYTES // 4, "32-bit words of an MX36 unit.")
    n.add("QKV_ROW_WORDS", n.ROW // n.MX_BLOCK * n.MX_UNIT_WORDS, "32-bit words of an MX36 qkv row.")
    n.add("K_AT_WORDS", n.K_AT // n.MX_BLOCK * n.MX_UNIT_WORDS, "Word index of k in an MX36 qkv row.")
    n.add("HEAD_MX_WORDS", n.HEAD_DIM // n.MX_BLOCK * n.MX_UNIT_WORDS, "32-bit words of an MX36 head.")
    n.add("Q_MX_OFFSET", n.Q_LEN - n.QM_ROW_BYTES // 2, "bf16 index in a q slot of the MX36 q row (the tail).")
    n.add("HEAD_MX_OFFSET", n.HEAD_DIM - n.HEAD_MX_WORDS * 2, "bf16 index in a k ring row of the MX36 head (the tail).")
    n.add("IDM_BYTES", 4224, "Bytes of the identity matrix in the MX form of the stage (64 columns x 66 B).")
    # Array
    # 3 columns: the launch library loads the next program (attn_prefill: 3 columns) on the packet routes of this one.
    n.add("COLS", 3, "Columns of the design.")
    # Above TWO_COL_ROWS, 3 columns beat 2 columns (L 256: 64.8 -> 54.3 us; L 4096: 803.6 -> 612.9 us)
    n.add("RUN_COLS", 3, "Columns that a launch of more than TWO_COL_ROWS rows uses (host/qk_norm_rope_mxint8_seq.hpp).")
    n.add("CORES", 4, "Cores in a column.")
    n.add("Q_CORES", 3, "Cores of a column that do q rows: 0 .. Q_CORES - 1.")
    n.add("K_CORE", 3, "The core of a column that does the k and v rows.")
    assert n.Q_CORES == 3 and n.K_CORE == 3, "the mem tile channels below are for 3 q cores"
    # Slots
    n.add("Q_SLOTS", 2, "q row slots of a q core.")
    n.add("QM_SLOTS", 2, "MX36 output row slots of a q core.")
    # A core tile has 16 BDs for all its channels. The k core streams 4 passes of n rows (k head 0,
    # k head 1, v head 0, v head 1) and 2 passes of n rope rows. 4 n is a multiple of 4 and 2 n of 2:
    # a BD is a block of rows (a lock operation counts rows), whatever n is.
    n.add("K_BLOCK_ROWS", 4, "Rows (HEAD_DIM) in a BD of the k core ring.")
    n.add("K_BLOCKS", 4, "BDs of the k core ring (in and out).")
    n.add("K_SLOTS", n.K_BLOCK_ROWS * n.K_BLOCKS, "Row slots of the k core ring.")
    n.add("ROPE_BLOCK_ROWS", 2, "Rope rows in a BD of the k core ring.")
    n.add("ROPE_BLOCKS", 4, "BDs of the k core rope ring.")
    n.add("ROPE_SLOTS_K", n.ROPE_BLOCK_ROWS * n.ROPE_BLOCKS, "Rope row slots of the k core ring.")
    n.add("K_BATCH", 8, "Most rows of a k batch (a few lock operations and one rsqrt): at most MAX_HEADS.")
    assert n.K_BATCH <= n.MAX_HEADS and 2 * n.K_BLOCKS + n.ROPE_BLOCKS <= 16  # k in, k out, rope
    assert (2 * n.KV_HEADS) % n.K_BLOCK_ROWS == 0 and n.KV_HEADS % n.ROPE_BLOCK_ROWS == 0, "the passes are whole BDs"
    n.add("ROPE_SLOTS", 2, "Rope row slots of a q core.")
    n.add("MT_Q_SLOTS", 6, "q row (and rope row) slots of a mem tile: MT_Q_SLOTS / Q_CORES for each q core.")
    n.add("MT_OUT_SLOTS", 2, "Output slots of a mem tile for each q core.")
    assert n.MT_Q_SLOTS % n.Q_CORES == 0
    # The pos param (int32): word 0 is pos (the cache row), word 1 the rope offset
    n.add("PARAM_IDX_POS", 0, "Index in the pos param: the cache row of row 0.")
    n.add("PARAM_IDX_ROPE_OFFSET", 1, "Index in the pos param: the rope row of row 0 minus pos (signed).")
    n.add("PARAM_LEN", 8, "int32 of the pos param that the k core reads.")
    # The header of a launch, in items of the rope ring (ROPE_DIM bf16 each)
    assert n.HEAD_DIM % n.ROPE_DIM == 0, "a norm table is whole rope items"
    n.add("W_PIECES", n.HEAD_DIM // n.ROPE_DIM, "Rope items of a norm table (q_norm, k_norm) in the header.")
    n.add("K_HDR_PARAM_ROWS", 2, "Rope items of the k header before k_norm: [pos param | pad].")
    n.add("K_HDR_ROWS", n.K_HDR_PARAM_ROWS + n.W_PIECES, "Rope items of the k header.")
    n.add("K_HDR_PAD_LEN", n.K_HDR_PARAM_ROWS * n.ROPE_DIM - 2 * n.PARAM_LEN,
          "bf16 of the pad of the k header: the host reads them from the end of q_norm (in front of k_norm).")
    assert 0 <= n.K_HDR_PAD_LEN <= n.HEAD_DIM and n.K_HDR_PAD_LEN % 2 == 0
    assert n.K_HDR_ROWS % n.ROPE_BLOCK_ROWS == 0 and n.K_HDR_ROWS <= n.ROPE_SLOTS_K, "the k header is whole BDs of the ring"
    # RTP buffer of a core (int32): the host writes it for each launch. A q core reads only RTP_IDX_ROW_COUNT.
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of this column (ROWS(L, c)).")
    n.add("RTP_IDX_KV_ROWS", 1, "Index in the RTP buffer: rows of a head in the KV cache.")
    n.add("RTP_IDX_ROW0", 2, "Index in the RTP buffer: ROW0(L, c), the first row of this column.")
    n.add("RTP_IDX_ROPE_BD", n.RTP_IDX_ROW0 + 1, "Index in the RTP buffer: BD words 1, 0 of the rope rows.")
    n.add("RTP_IDX_K_BD", n.RTP_IDX_ROPE_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the K cache.")
    n.add("RTP_IDX_V_BD", n.RTP_IDX_K_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the V cache.")
    n.add("RTP_LEN", n.RTP_IDX_V_BD + 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "qr_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r> (q cores and the k core).")
    n.add("BD_ROWS_MAX", 4095, "Largest D1 size (12-bit wrap) of a shim BD: the rows of a column in one pass. "
          "This is a BD field, not a limit on L: the host sequence runs a longer call in passes.")
    # L 16: 17.5 us on 1 column, 19.3 on 2; L 24: 19.3 / 20.1; L 32: 21.5 / 21.4 (2026-11-18, single uC)
    n.add("ONE_COL_ROWS", 24, "A launch of up to this many rows runs on column 0 only (host/qk_norm_rope_mxint8_seq.hpp).")
    n.add("TWO_COL_ROWS", 64, "A launch of ONE_COL_ROWS + 1 .. TWO_COL_ROWS rows runs on 2 columns (L 37: 25.0 vs 28.4 us).")
    # BDW buffer of a k core (int32): the pos-dependent BD words 0, 1 of its column
    n.add("BDW_IDX_ROPE", 0, "Index in the BDW words: the rope rows.")
    n.add("BDW_IDX_OUT", 2, "Index in the BDW words: output i (K heads, then V heads) at BDW_IDX_OUT + 2 i.")
    n.add("BDW_LEN", n.BDW_IDX_OUT + 2 * 2 * n.KV_HEADS, "int32 in the BDW buffer of a k core.")
    n.add("BDW_BUF_NAME", "qr_bdw", "The BDW buffer of core (c, K_CORE) is <BDW_BUF_NAME>_<c>_<K_CORE>.")
    n.add("BDW_LOCK_NAME", "qr_bdw_lock", "The BDW lock of core (c, K_CORE) is <BDW_LOCK_NAME>_<c>_<K_CORE>.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_SLOT", 0, "Index in the ping-pong buffer: the slot of the next row.")
    n.add("PP_IDX_ROPE", 1, "Index in the ping-pong buffer: the slot of the next rope row.")
    n.add("PP_IDX_PHASE", 2, "Index in the ping-pong buffer (q core): rows of the column so far, mod Q_CORES.")
    n.add("PP_IDX_QM", 3, "Index in the ping-pong buffer (q core): the qm slot of the next row.")
    n.add("PP_LEN", 4, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_Q", 0, "Shim MM2S channel of the q rows.")
    n.add("SHIM_MM2S_Q_AUX", 1, "Shim MM2S channel of q_norm and the q rope rows.")
    n.add("SHIM_MM2S_K", 2, "Shim MM2S channel of the k rows and the v rows.")
    n.add("SHIM_MM2S_K_AUX", 3, "Shim MM2S channel of the pos param, k_norm and the k rope rows.")
    n.add("SHIM_S2MM_Q", 0, "Shim S2MM channel of the q output.")
    n.add("SHIM_S2MM_KV", 1, "Shim S2MM channel of the K and V cache rows.")
    # Shim BD ids. BDs 0..15 report on Control32 channel 0, BDs 16..31 on channel 1: MM2S 0, 1 and S2MM 0
    # use bank 0, MM2S 2, 3 and S2MM 1 bank 1.
    n.add("BD_BANK", 16, "First shim BD id of bank 1.")
    n.add("BD_Q", 0, "Shim BD id: q rows.")
    n.add("BD_Q_NORM", 1, "Shim BD id: q_norm (the header of the q aux stream).")
    n.add("BD_ROPE_Q", 2, "Shim BD id: the rope rows of the q rows.")
    n.add("BD_Q_OUT", 3, "Shim BD id: the q output.")
    n.add("BD_PARAM", n.BD_BANK, "Shim BD id: the pos param (the start of the header of the k aux stream).")
    n.add("BD_KV", n.BD_BANK + 1, "Shim BD id: the k rows of all heads, then the v rows (v follows k in a qkv row).")
    n.add("BD_K_NORM", n.BD_BANK + 2, "Shim BD id: the pad (the end of q_norm) and k_norm.")
    n.add("BD_ROPE_K", n.BD_BANK + 3, "Shim BD id: the rope rows of the k rows.")
    n.add("BD_OUT", n.BD_BANK + 4, "Shim BD id: the K cache rows of head 0, ..., then of the V cache: BD_OUT + i.")
    assert n.BD_OUT + 2 * n.KV_HEADS <= 2 * n.BD_BANK and n.V_AT == n.K_AT + n.KV_HEADS * n.HEAD_DIM
    # make trace: one plain call (a copy of host/qk_norm_rope_mxint8_seq.hpp at pos 0, kv_rows = TRACE_L)
    n.add("TRACE_L", 768, "L of the traced call (a multiple of RUN_COLS, above ONE_COL_ROWS).")
    n.add("TRACE_K_CORE", 0, "1: trace the k core of column 0 too (the twin qk_norm_rope: its walk is flaky).")
    assert n.TRACE_L % n.RUN_COLS == 0 and n.ONE_COL_ROWS < n.TRACE_L <= n.RUN_COLS * n.BD_ROWS_MAX
    return n


def design(n, trace_size=0):
    q_ty = vector(n.Q_LEN, bfloat16)
    qm_ty = vector(n.QM_ROW_BYTES, np.int8)
    idm_ty = vector(n.IDM_BYTES, np.int8)
    h_ty = vector(n.HEAD_DIM, bfloat16)
    r_ty = vector(n.ROPE_DIM, bfloat16)
    param_ty = vector(n.PARAM_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    bdw_ty = vector(n.BDW_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    kring_ty = vector(n.K_SLOTS * n.HEAD_DIM, bfloat16)
    rring_ty = vector(n.ROPE_SLOTS_K * n.ROPE_DIM, bfloat16)

    # Mem tile DMA channels. From the shim: south 0 reaches S2MM {0, 2, 3},
    # south 1 {1, 2, 3}. From the cores: S2MM 0, 1 from each north port, 4
    # from north 2 and 3 (AIE4 spec Figure 6-7).
    MT_S2MM_Q = 2              # q rows
    MT_S2MM_AUX = 3            # q_norm, then rope rows
    MT_S2MM_OUT = (0, 1, 4)    # q output of core r
    MT_MM2S_Q0 = 0             # q rows to core r: MT_MM2S_Q0 + r
    MT_MM2S_AUX0 = 5           # q_norm and rope rows to core r: MT_MM2S_AUX0 + r
    MT_MM2S_OUT = 4            # q output to the shim

    def q_core(ct, c, r, qr_q, init_fn):
        """q core r of column c: its q rows (all heads of a row) a launch."""
        tag = f"{c}_{r}"
        qa = [buffer(ct, q_ty, name=f"qr_q{i}_{tag}") for i in range(n.Q_SLOTS)]
        w = buffer(ct, h_ty, name=f"qr_w_{tag}")
        ro = [buffer(ct, r_ty, name=f"qr_rope{i}_{tag}") for i in range(n.ROPE_SLOTS)]
        qm = [buffer(ct, qm_ty, name=f"qr_qm{i}_{tag}") for i in range(n.QM_SLOTS)]
        idm = buffer(ct, idm_ty, name=f"qr_idm_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        pp = buffer(ct, pp_ty, name=f"qr_pp_{tag}")
        q_free = lock(ct, lock_id=LOCK_Q_FREE, init=n.Q_SLOTS)
        q_full = lock(ct, lock_id=LOCK_K_FULL, init=0)
        qm_free = lock(ct, lock_id=LOCK_QM_FREE, init=n.QM_SLOTS)
        qm_full = lock(ct, lock_id=LOCK_QM_FULL, init=0)
        r_free = lock(ct, lock_id=LOCK_ROPE_FREE, init=n.ROPE_SLOTS)
        r_full = lock(ct, lock_id=LOCK_ROPE_FULL, init=0)

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, n.PP_LEN, idm)  # one time: pp = 0 and stage E = 127 MX identity
            for _ in range_(sys.maxsize):  # one iteration a launch: the kernel waits for its header
                qr_q(*qa, *qm, w, *ro, rtp, pp, constant(r),
                     *[constant(CORE_LOCK_BASE + i) for i in (LOCK_K_FULL, LOCK_Q_FREE, LOCK_ROPE_FREE, LOCK_ROPE_FULL,
                                                              LOCK_QM_FREE, LOCK_QM_FULL)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,  # the MX36 row into the tail of the slot
                      [Bd(b, q_free, q_full, offset=n.Q_MX_OFFSET, length=n.QM_ROW_BYTES // 2) for b in qa]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX, [Bd(b, r_free, r_full) for b in ro]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, qm_full, qm_free) for b in qm]),
            ])

    def k_core(ct, c, qr_kv, init_fn):
        """The k core of column c: its k rows and v rows a launch."""
        tag = f"{c}_{n.K_CORE}"
        ka = buffer(ct, kring_ty, name=f"qr_k_{tag}")      # K_SLOTS rows, one BD a row
        w = buffer(ct, h_ty, name=f"qr_w_{tag}")
        ro = buffer(ct, rring_ty, name=f"qr_rope_{tag}")   # ROPE_SLOTS_K rope rows
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, n.K_CORE))
        bdw = buffer(ct, bdw_ty, name=core_name(n.BDW_BUF_NAME, c, n.K_CORE))
        pp = buffer(ct, pp_ty, name=f"qr_pp_{tag}")
        idm = buffer(ct, idm_ty, name=f"qr_idm_{tag}")
        k_free = lock(ct, lock_id=LOCK_K_FREE, init=n.K_SLOTS)
        k_full = lock(ct, lock_id=LOCK_K_FULL, init=0)
        r_free = lock(ct, lock_id=LOCK_ROPE_FREE, init=n.ROPE_SLOTS_K)
        r_full = lock(ct, lock_id=LOCK_ROPE_FULL, init=0)
        lock(ct, lock_id=LOCK_BDW, init=0, sym_name=core_name(n.BDW_LOCK_NAME, c, n.K_CORE))

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, n.PP_LEN, idm)  # one time: pp = 0 and stage E = 127 MX identity
            for _ in range_(sys.maxsize):  # one iteration a launch: the kernel waits for its header
                qr_kv(ka, w, ro, rtp, bdw, pp,
                      *[constant(CORE_LOCK_BASE + i)
                        for i in (LOCK_K_FULL, LOCK_K_FREE, LOCK_ROPE_FREE, LOCK_ROPE_FULL, LOCK_BDW)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,
                      # each MX36 head into the tail of its row slot
                      [Bd(ka, k_free, k_full, offset=i * n.K_BLOCK_ROWS * n.HEAD_DIM + n.HEAD_MX_OFFSET,
                          length=n.K_BLOCK_ROWS * n.HEAD_MX_WORDS * 2, sizes=(n.K_BLOCK_ROWS, n.HEAD_MX_WORDS * 2),
                          strides=(n.HEAD_DIM, 1), acquire_count=n.K_BLOCK_ROWS, release_count=n.K_BLOCK_ROWS)
                       for i in range(n.K_BLOCKS)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX,
                      [Bd(ro, r_free, r_full, offset=i * n.ROPE_BLOCK_ROWS * n.ROPE_DIM,
                          length=n.ROPE_BLOCK_ROWS * n.ROPE_DIM, acquire_count=n.ROPE_BLOCK_ROWS,
                          release_count=n.ROPE_BLOCK_ROWS) for i in range(n.ROPE_BLOCKS)]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: q rows and rope rows dealt to the q
        cores in turn, and their q rows back in the same order."""
        NS = n.MT_Q_SLOTS
        mq = [buffer(mt, qm_ty, name=f"qr_mt_q{i}_{c}") for i in range(NS)]  # MX36 q rows
        mr = [buffer(mt, r_ty, name=f"qr_mt_rope{i}_{c}") for i in range(NS)]
        mo = [[buffer(mt, qm_ty, name=f"qr_mt_out{r}_{s}_{c}") for s in range(n.MT_OUT_SLOTS)]
              for r in range(n.Q_CORES)]
        mq_free = [lock(mt, init=1) for _ in range(NS)]
        mq_full = [lock(mt, init=0) for _ in range(NS)]
        mr_free = [lock(mt, init=1) for _ in range(NS)]
        mr_full = [lock(mt, init=0) for _ in range(NS)]
        mo_free = [[lock(mt, init=1) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]
        mo_full = [[lock(mt, init=0) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q, [Bd(mq[i], mq_free[i], mq_full[i]) for i in range(NS)]),
            # the rope items: the header (the pieces of q_norm, Q_CORES times each), then the rope rows
            Chain(DMAChannelDir.S2MM, MT_S2MM_AUX, [Bd(mr[i], mr_free[i], mr_full[i]) for i in range(NS)]),
            # The q cores in turn, slot by slot: the rows of the column in order
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT,
                  [Bd(mo[r][s], mo_full[r][s], mo_free[r][s]) for s in range(n.MT_OUT_SLOTS) for r in range(n.Q_CORES)]),
        ]
        for r in range(n.Q_CORES):
            mine = range(r, NS, n.Q_CORES)
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q0 + r, [Bd(mq[i], mq_full[i], mq_free[i]) for i in mine]))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_AUX0 + r, [Bd(mr[i], mr_full[i], mr_free[i]) for i in mine]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r],
                                [Bd(mo[r][s], mo_free[r][s], mo_full[r][s]) for s in range(n.MT_OUT_SLOTS)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        qr_q = external_func("qr_q", inputs=[q_ty] * n.Q_SLOTS + [qm_ty] * n.QM_SLOTS + [h_ty] + [r_ty] * n.ROPE_SLOTS +
                             [rtp_ty, pp_ty] + [np.int32] * 7, link_with="qk_norm_rope_mx.o")
        qr_kv = external_func("qr_kv", inputs=[kring_ty, h_ty, rring_ty, rtp_ty, bdw_ty, pp_ty] + [np.int32] * 5,
                              link_with="qk_norm_rope_mx.o")
        init_fn = external_func("qk_norm_rope_mx_init", inputs=[pp_ty, np.int32, idm_ty], link_with="qk_norm_rope_mx.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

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
        if not trace_size:  # make trace: no launch routes (plain XRT, no launch library)
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.Q_CORES):
                q_core(cores[c][r], c, r, qr_q, init_fn)
            k_core(cores[c][n.K_CORE], c, qr_kv, init_fn)
            mem_tile(mems[c], c)

            shim, mt, kc = shims[c], mems[c], cores[c][n.K_CORE]
            dma_flow(shim, n.SHIM_MM2S_Q, mt, MT_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_Q_AUX, mt, MT_S2MM_AUX)
            for r in range(n.Q_CORES):
                dma_flow(mt, MT_MM2S_Q0 + r, cores[c][r], CT_S2MM_IN)
                dma_flow(mt, MT_MM2S_AUX0 + r, cores[c][r], CT_S2MM_AUX)
                dma_flow(cores[c][r], CT_MM2S_OUT, mt, MT_S2MM_OUT[r])
            dma_flow(mt, MT_MM2S_OUT, shim, n.SHIM_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_K, kc, CT_S2MM_IN)
            dma_flow(shim, n.SHIM_MM2S_K_AUX, kc, CT_S2MM_AUX)
            # the MXINT8 rows: the k core output stream (put_ms), not a core DMA
            flow(kc, WireBundle.Core, CT_STREAM_OUT, shim, WireBundle.DMA, n.SHIM_S2MM_KV)

        if not trace_size:
            # The host makes the sequence (host/qk_norm_rope_mxint8_seq.hpp). With no
            # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
            # empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one plain call (a copy of host/qk_norm_rope_mxint8_seq.hpp) ----
        # pos 0, rope offset 0, kv_rows = TRACE_L: the BDs of the pos-dependent addresses are static and pushed
        # at once. The k core still writes its BDW words (the RTP BD words are 0): no one reads them.
        # host/trace_qk_norm_rope_mxint8.cpp runs it.
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0 only (the q cores and the mem tile): the design uses packet ids 0 .. COLS - 1.
        traced = cores[0] if n.TRACE_K_CORE else cores[0][:n.Q_CORES]
        traces = ptrace.add_traces(trace_size, cores=traced, memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_Q, MT_MM2S_Q0), first_packet_id=12)
        L, cols = n.TRACE_L, n.RUN_COLS
        for c in range(cols):
            for ch in (n.SHIM_MM2S_Q, n.SHIM_MM2S_Q_AUX, n.SHIM_MM2S_K, n.SHIM_MM2S_K_AUX):
                shim_dma_allocation(f"qr_shim_mm2s{ch}_{c}", shims[c], DMAChannelDir.MM2S, ch)
            for ch in (n.SHIM_S2MM_Q, n.SHIM_S2MM_KV):
                shim_dma_allocation(f"qr_shim_s2mm{ch}_{c}", shims[c], DMAChannelDir.S2MM, ch)
        cache_ty = vector(n.KV_HEADS * L * n.MX_ROW_WORDS, np.int32)

        @runtime_sequence(vector(n.PARAM_LEN, np.int32), vector(L * n.QKV_ROW_WORDS, np.int32), vector(2 * n.HEAD_DIM, bfloat16),
                          vector(L * n.ROPE_DIM, bfloat16), vector(L * n.QM_ROW_WORDS, np.int32), cache_ty, cache_ty)
        def sequence(pos, qkv, norm, rope, q, k, v):
            ptrace.start_traces(trace_size, traces)
            shim_mm2s = lambda ch, c: f"qr_shim_mm2s{ch}_{c}"
            shim_s2mm = lambda ch, c: f"qr_shim_s2mm{ch}_{c}"
            rows = L // cols
            for c in range(cols):  # the RTP words before the first push
                for r in range(n.Q_CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, r), n.RTP_IDX_ROW_COUNT, rows)
                kc = core_name(n.RTP_BUF_NAME, c, n.K_CORE)
                npu_rtp_write(kc, n.RTP_IDX_ROW_COUNT, rows)
                npu_rtp_write(kc, n.RTP_IDX_KV_ROWS, L)
                npu_rtp_write(kc, n.RTP_IDX_ROW0, c * rows)
            for c in range(cols):
                row0 = c * rows
                # outputs first: the K rows of all heads (one BD), then the V rows; then the q output (MX36)
                for i, t in enumerate((k, v)):
                    npu_dma_memcpy_nd(metadata=shim_s2mm(n.SHIM_S2MM_KV, c), bd_id=n.BD_OUT + i * n.KV_HEADS, mem=t,
                                      offsets=[0, 0, 0, row0 * n.MX_ROW_WORDS],
                                      sizes=[1, n.KV_HEADS, rows, n.MX_ROW_WORDS],
                                      strides=[0, L * n.MX_ROW_WORDS, n.MX_ROW_WORDS, 1], issue_token=i == 1)
                npu_dma_memcpy_nd(metadata=shim_s2mm(n.SHIM_S2MM_Q, c), bd_id=n.BD_Q_OUT, mem=q,
                                  offsets=[0, 0, 0, row0 * n.QM_ROW_WORDS], sizes=[1, 1, 1, rows * n.QM_ROW_WORDS],
                                  issue_token=True)
                # k stream: the k heads, then the v heads of the rows
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_K, c), bd_id=n.BD_KV, mem=qkv,
                                  offsets=[0, 0, 0, row0 * n.QKV_ROW_WORDS + n.K_AT_WORDS],
                                  sizes=[1, 2 * n.KV_HEADS, rows, n.HEAD_MX_WORDS],
                                  strides=[0, n.HEAD_MX_WORDS, n.QKV_ROW_WORDS, 1])
                # k aux: the header [pos param | pad (the end of q_norm) | k_norm], then the rope rows once a k head
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_K_AUX, c), bd_id=n.BD_PARAM, mem=pos,
                                  sizes=[1, 1, 1, n.PARAM_LEN])
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_K_AUX, c), bd_id=n.BD_K_NORM, mem=norm,
                                  offsets=[0, 0, 0, n.HEAD_DIM - n.K_HDR_PAD_LEN],
                                  sizes=[1, 1, 1, n.K_HDR_PAD_LEN + n.HEAD_DIM])
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_K_AUX, c), bd_id=n.BD_ROPE_K, mem=rope,
                                  offsets=[0, 0, 0, row0 * n.ROPE_DIM],
                                  sizes=[1, n.KV_HEADS, rows, n.ROPE_DIM], strides=[0, 0, n.ROPE_DIM, 1])
                # q stream and its aux (the header: each piece of q_norm Q_CORES times; then the rope rows)
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_Q, c), bd_id=n.BD_Q, mem=qkv,
                                  offsets=[0, 0, 0, row0 * n.QKV_ROW_WORDS], sizes=[1, 1, rows, n.QM_ROW_WORDS],
                                  strides=[0, 0, n.QKV_ROW_WORDS, 1])
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_Q_AUX, c), bd_id=n.BD_Q_NORM, mem=norm,
                                  sizes=[1, n.W_PIECES, n.Q_CORES, n.ROPE_DIM], strides=[0, n.ROPE_DIM, 0, 1])
                npu_dma_memcpy_nd(metadata=shim_mm2s(n.SHIM_MM2S_Q_AUX, c), bd_id=n.BD_ROPE_Q, mem=rope,
                                  offsets=[0, 0, 0, row0 * n.ROPE_DIM], sizes=[1, 1, 1, rows * n.ROPE_DIM])
            for c in range(cols):
                npu_dma_wait(shim_s2mm(n.SHIM_S2MM_Q, c))
                npu_dma_wait(shim_s2mm(n.SHIM_S2MM_KV, c))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default qk_norm_rope/mxint8/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write qk_norm_rope_mx_params.hpp to PATH, not the design")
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
