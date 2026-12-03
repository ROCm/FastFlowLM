#
# gdn_prefill/mxint8/iron/gdn_prefill_mxint8_design.py -- the gated delta rule over L tokens on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The gdn_prefill_mxint8 design. It is the only place of the numbers.

  python3 gdn_prefill_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 gdn_prefill_mxint8_design.py [--config PATH] --header PATH   write gdn_prefill_mxint8_params.hpp
  python3 gdn_prefill_mxint8_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the
                                                                trace units, one call of TRACE_L tokens

The config (default gdn_prefill/mxint8/config.toml) has the model numbers: D,
V_HEADS, QK_HEADS, DK, DV, L2_EPS, CHUNK. This file adds the design numbers. The
kernel (kernel/gdn_prefill_mxint8.cc) and the host (host/gdn_prefill_mxint8_seq.hpp)
include gdn_prefill_mxint8_params.hpp. Do not write its numbers again in C++.

One program, for every L >= 1: the tokens go in chunks of CHUNK = 32 (the matrix products on the MMAC; a last
chunk of fewer tokens has null tokens). The token-serial program that served L < 16 is in deprecated/gdn_prefill_mxint8 (removed in 01b1d046a, git history)
(2026-11-12).

For each v head h and token t (q, k l2-normed, q also times Q_SCALE):
  S = exp(g_t) S;  S += k_t (beta_t (v_t - S^T k_t))^T;  o_t = S^T q_t
with g = -exp(A) softplus(a + dt_bias), beta = sigmoid(b).

A unit is VC columns of the state of one v head: a head has DV / VC = 2
units. Round m is the 4 units of v heads 2m and 2m + 1 and their QK_ROUND = 2 / GROUP
q, k heads (GROUP = V_HEADS / QK_HEADS, 2 or 1): core r does v head 2m + r / 2,
columns (r % 2) VC, with the q, k head (r / 2) / GROUP of the round. Column c does COL_NR[c] rounds
from round COL_M0[c]. The tokens go in blocks of T.

Per column:

  DDR S  --shim MM2S 0--> mem S2MM 0: the unit states, round by round, core
                          by core (2 slots for each core)
         --mem MM2S r--> core r S2MM 0: 4 half-state slots (2 units)
  DDR qkv, ab, ab_w --shim MM2S 1, 2, 3--> mem S2MM 1, 4, 5 (2 slots each)
         --mem MM2S 5 (a q|k, v, ab block in turn)--> each core S2MM 1
                          (IN_SLOTS input slots of IN_WORDS)
  core 2u <-> core 2u+1 (cascade 2u+1->2u for rows 0..T-1; core 2u MM2S 0 -> core 2u+1 SS0 for rows T..CHUNK-1):
         each core MS0 --> T full-head MX33 o rows (put_ms_v32mxint8_ebs32), then S_SLOTS state slots
                       --> mem S2MM MT_S2MM_OUT[r] (2 slots)
  mem MM2S MT_MM2S_OUT --> the slots of the 4 cores in turn
                       --> shim S2MM SHIM_S2MM_OUT (AXI 1)

The pre block: each launch sends one input block first. Its ab part is the A
and dt_bias of each v head (PRE_STRIDE words for each head, from ab_w). Its
q|k and v parts are dummy data. Thus each ring of input blocks has one
block type and all the rings continue from launch to launch.

Locks (counting semaphores):
  core: s:   prod (init 4: half-state slots) and cons (init 0)
        in:  prod (init 2) and cons (init 0)
        out: prod (init 2) and cons (init 0)
        rtp: init 0; the host sets it to 1 after it writes the RTP word
  mem:  free (init 1) and full (init 0) for each slot

The kernel does the s, in and out locks. The core body gives it the lock
values (CORE_LOCK_BASE + lock id). The core body does the RTP lock.

A launch: the host writes the RTP word and the RTP lock of each core. The
core waits for the RTP lock, then calls the kernel one time.

Ping-pong: each core has PP_LEN int32 words, the slot (0 or 1) of the next
state unit, input block and output slot. The kernel reads the words and
writes them back. The core sets the words to 0 (zero_int32) one time, before
its launch loop: the BD chains also start at slot 0 only when the DMA starts.
"""

import argparse
import math
import os
import sys
import tomllib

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
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence, set_lock_value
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
    "D": (int, "Hidden size. An ab_w record of a head has D + 16 words (gdn_decode's pack_ab_w)."),
    "V_HEADS": (int, "v heads of the linear attention."),
    "QK_HEADS": (int, "q, k heads: V_HEADS / 2 (two v heads share one q, k head) or V_HEADS."),
    "DK": (int, "Size of a q, k head."),
    "DV": (int, "Size of a v head."),
    "L2_EPS": (float, "Epsilon of the l2 norm of q and k."),
    "CHUNK": (int, "Tokens of a chunk (the matrix products on the MMAC; only 32 is supported)."),
}

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 2   # mem tile slots for each ring

# Core DMA channels
CT_S2MM_S = 0
CT_S2MM_IN = 1
CT_MM2S_PEER = 0  # even core -> odd core SS0 (rows T..CHUNK-1 of o_lo)

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS, LOCK_PEER_PROD, LOCK_PEER_CONS = range(6)


def make_numbers(config):
    n = Numbers("gdn_prefill_mxint8", "gdn_prefill_mxint8/iron/gdn_prefill_mxint8_design.py")
    # CHUNK is optional in the file (an engine config written before the chunked kernel has no such key): default 32
    with open(config, "rb") as f:
        has_chunk = "CHUNK" in tomllib.load(f)
    n.load_config(config, CONFIG if has_chunk else {k: v for k, v in CONFIG.items() if k != "CHUNK"})
    if not has_chunk:
        n.add("CHUNK", 32, CONFIG["CHUNK"][1])
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("LANES", 32, "fp32 lanes of a kernel vector.")
    n.add("T", 16, "Tokens in a block.")
    n.add("VC", n.DV // 2, "Columns of the state in a unit.")
    assert n.V_HEADS % n.QK_HEADS == 0 and n.V_HEADS // n.QK_HEADS in (1, 2), "GROUP = V_HEADS / QK_HEADS is 1 or 2"
    n.add("GROUP", n.V_HEADS // n.QK_HEADS, "v heads that share one q, k head.")
    n.add("QK_ROUND", 2 // n.GROUP, "q, k heads of a round (the 2 v heads of a round).")
    assert n.CORES == 2 * (n.DV // n.VC), "a round is the 4 units of 2 v heads"
    assert n.DK == 4 * n.LANES and n.VC == 2 * n.LANES, "the kernel does DK = 128, VC = 64"
    assert n.T <= n.LANES and n.V_HEADS % 2 == 0, "a round is 2 v heads"
    # Rounds of a column (2 v heads a round), split as equally as possible
    rounds = n.V_HEADS // 2
    nr = tuple(rounds // n.COLS + (c < rounds % n.COLS) for c in range(n.COLS))
    n.add("COL_NR", nr, "Rounds of column c.")
    n.add("COL_M0", tuple(sum(nr[:c]) for c in range(n.COLS)), "First round of column c.")
    n.add("NR_MIN", min(nr), "Fewest rounds of a column.")
    n.add("NR_MAX", max(nr), "Most rounds of a column.")
    n.add("HEAD_STEP", 2, "v heads from one round of a core to the next.")
    # State of a unit: [DK k][VC v] fp32, a low and a high half of DK / 2 k rows
    n.add("S_WORDS", n.DK * n.VC, "Words of the state of a unit.")
    n.add("S_HALF_WORDS", n.S_WORDS // 2, "Words of a half-state slot of a core.")
    # qkv row in MX33 (the conv1d_mxint8 output): q [QK_HEADS][DK] | k [QK_HEADS][DK] | v [V_HEADS][DV] values as a
    # flat list of blocks: 1 exponent byte, then MX_BLOCK int8 (OCP MXINT8, 33 B a block). A head is DK / MX_BLOCK blocks.
    n.add("MX_BLOCK", 32, "Values of an MX33 block.")
    n.add("MX_BLOCK_BYTES", 33, "Bytes of an MX33 block: [E8M0][32 int8].")
    n.add("MX_POP_BYTES", 4 * n.MX_BLOCK_BYTES, "Bytes of one MX33 load FIFO pop (4 blocks = 128 values = 132 B).")
    if n.DK % (4 * n.MX_BLOCK) or n.DV % (4 * n.MX_BLOCK) or (2 * n.QK_HEADS * n.DK + n.V_HEADS * n.DV) % 128:
        sys.exit(f"gdn_prefill_mxint8: DK {n.DK} and DV {n.DV} must be multiples of {4 * n.MX_BLOCK} (a FIFO pop)")
    n.add("QH_BYTES", n.DK // n.MX_BLOCK * n.MX_BLOCK_BYTES, "Bytes of a q (or k) head of a token (MX33, 132 B).")
    n.add("VH_BYTES", n.DV // n.MX_BLOCK * n.MX_BLOCK_BYTES, "Bytes of a v head of a token (MX33, 132 B).")
    n.add("QKV_ROW_WORDS", (2 * n.QK_HEADS * n.QH_BYTES + n.V_HEADS * n.VH_BYTES) // 4, "Words of a qkv row (MX33).")
    n.add("QKV_K_OFF", n.QK_HEADS * n.QH_BYTES // 4, "Word of k in a qkv row.")
    n.add("QKV_V_OFF", 2 * n.QK_HEADS * n.QH_BYTES // 4, "Word of v in a qkv row.")
    # o row in MX33 (the rms_gated_mxint8 input): V_HEADS DV / 32 blocks of 33 B ([E8M0][32 int8]), 33 words per 128-d head
    n.add("OH_WORDS", n.DV // n.MX_BLOCK * n.MX_BLOCK_BYTES // 4, "Words of a 128-d v head in an o row (MX33, 33 words).")
    n.add("O_ROW_WORDS", n.V_HEADS * n.OH_WORDS, "Words of an o row (MX33).")
    n.add("AB_ROW_WORDS", n.V_HEADS, "Words of an ab row: a [V_HEADS] | b [V_HEADS] bf16.")
    # An input block of a round: q|k [T][q | k][QK_ROUND][DK], v [T][HEAD_STEP][DV] MX33, ab [T][2 V_HEADS] bf16
    n.add("QK_TOK_BYTES", 2 * n.QK_ROUND * n.QH_BYTES, "Bytes of a q|k token of an input block (MX33).")
    n.add("QK_K_OFF", n.QK_ROUND * n.QH_BYTES, "Byte of k in a q|k token of an input block.")
    n.add("QK_WORDS", n.T * n.QK_TOK_BYTES // 4, "Words of the q|k part of an input block.")
    n.add("V_TOK_BYTES", n.HEAD_STEP * n.VH_BYTES, "Bytes of a v token of an input block (MX33).")
    n.add("V_WORDS", n.T * n.V_TOK_BYTES // 4, "Words of the v part of an input block.")
    n.add("AB_WORDS", n.T * n.V_HEADS, "Words of the ab part of an input block.")
    n.add("V_OFF", n.QK_WORDS, "Word of v in an input block.")
    n.add("AB_OFF", n.QK_WORDS + n.V_WORDS, "Word of ab in an input block.")
    n.add("IN_WORDS", n.QK_WORDS + n.V_WORDS + n.AB_WORDS, "Words of an input block.")
    # ab_w record of a head (gdn_decode's pack_ab_w): alpha | beta [D] bf16, A, dt_bias fp32
    n.add("ABW_A", n.D, "Word of A in an ab_w record.")
    n.add("ABW_DT", n.D + 1, "Word of dt_bias in an ab_w record.")
    n.add("ABW_VALID", n.D + 2, "Word of the valid rows of a call in head 0's ab_w record (int32; 0: all L).")
    n.add("ABW_WORDS", n.D + 16, "Words of an ab_w record.")
    n.add("PRE_STRIDE", n.ABW_WORDS - n.ABW_A, "Words of a head in the ab part of the pre block.")
    assert n.V_HEADS * n.PRE_STRIDE == n.AB_WORDS, "the A, dt_bias of all the heads fill one ab part"
    # Output slot on MS0: T full-head MX33 o rows (528 words = 33 x 64 B), or one 64-B-aligned overlapping slice of a
    # unit state ([S_OUT_D3=2][S_OUT_D2=8] slices of OUT_WORDS covering all S_WORDS = 8192 words).
    n.add("OUT_WORDS", n.T * n.OH_WORDS, "Words of an MS0 output slot (T full-head MX33 o rows = 528 words).")
    n.add("S_OUT_D3", 2, "Outer dimension of state output slots (low half, high half).")
    n.add("S_OUT_D2", 8, "Inner dimension of state output slots per half.")
    n.add("S_SLOTS", n.S_OUT_D3 * n.S_OUT_D2, "Output slots of a unit state (16).")
    n.add("S_OUT_S2", 512, "Word stride between consecutive state slots within a half (32 x 64 B).")
    n.add("S_OUT_S3", n.S_WORDS - n.OUT_WORDS - (n.S_OUT_D2 - 1) * n.S_OUT_S2,
          "Word stride between the two state half-groups (255 x 64 B = 4080 words).")
    assert n.OUT_WORDS % 16 == 0 and n.S_OUT_S2 % 16 == 0 and n.S_OUT_S3 % 16 == 0
    assert n.S_OUT_S2 <= n.OUT_WORDS and n.S_OUT_S3 <= (n.S_OUT_D2 - 1) * n.S_OUT_S2 + n.OUT_WORDS
    assert (n.S_OUT_D3 - 1) * n.S_OUT_S3 + (n.S_OUT_D2 - 1) * n.S_OUT_S2 + n.OUT_WORDS == n.S_WORDS
    # The kernel is tuned for DK 128, DV 128, CHUNK 32 (the L1 budget and the MMAC tile fix these sizes).
    # The head counts (V_HEADS even, QK_HEADS = V_HEADS / GROUP) are general.
    if n.CHUNK != n.LANES or n.CHUNK != 2 * n.T:
        sys.exit(f"gdn_prefill_mxint8: CHUNK {n.CHUNK} is not supported: only {n.LANES} (one MMAC vec of tokens, 2 input blocks)")
    if n.DK != 128 or n.DV != 128:
        sys.exit(f"gdn_prefill_mxint8: DK {n.DK} / DV {n.DV} is not supported: only DK 128, DV 128 "
                 "(DV 128 = 2 units of 64 MMAC lanes; DK 128: state 32 KB + pieces 32 KB of the 128 KB L1)")
    n.add("KB", n.DK // n.LANES, "k blocks of a key: LANES k each (the summed index of an MMAC).")
    n.add("ROWS", 2 * n.CHUNK, "vec rows of a chunk: K^ of the tokens, then Q^ (one accumulator each).")
    n.add("MAT", 2 * n.LANES * n.LANES, "bf16 of an MMAC matrix [2 LANES n][LANES k].")
    n.add("PT_WORDS", max(n.KB * n.MAT // 2, n.ROWS * n.VC),
          "Words of a piece buffer: a bf16 piece of S as [KB][VC v][LANES k]; later ROWS x VC fp32 (X, P or the Gram rows).")
    n.add("U_PIECES", 1, "bf16 pieces of u' in the state update on the MMAC (1 piece: S rel 1.7e-3 vs fp64).")
    n.add("S0_PIECES", 1, "bf16 pieces of the state S0 for X = K^ S0, P = Q^ S0 (1 or 2; user rule: a bf16 copy of S is allowed).")
    assert n.S0_PIECES in (1, 2)
    assert n.U_PIECES <= n.KB and (n.U_PIECES * n.MAT + n.LANES * n.LANES) // 2 <= n.PT_WORDS, \
        "the u' pieces fit in the chunk buffer and in a piece buffer"
    n.add("CK_VB", n.KB * n.MAT // 2, "Word of the v rows [CHUNK][VC] bf16 in the chunk buffer (after K^ | Q^ [KB][ROWS][LANES]).")
    n.add("TQ_WORDS", n.T * n.DK, "Words of the dequantized q|k rows of a block of a core: [T][q | k][DK] bf16.")
    n.add("IDM_WORDS", 2 * n.LANES * 2 * n.MX_BLOCK_BYTES // 4,
          "Words of the identity of the MX MMAC: [64 n][2 blocks] MX33 (value 1 at n = k).")
    n.add("CK_WORDS", n.KB * n.MAT // 2 + n.CHUNK * n.VC // 2 + 32, "Words of the chunk buffer (with 128 B ZOL tail pad).")
    # Scratch of a core (fp32 words): one lane a token
    for i, (name, doc) in enumerate((("A", "a"), ("B", "b"), ("DECAY", "the decay d"), ("BETA", "beta"),
                                     ("G", "G_i = d_0 .. d_i"), ("BG", "beta_i G_i"),
                                     ("R", "G_C / G_i = d_(i+1) .. d_(C-1)"), ("IQ", "1 / |q|"), ("IK", "1 / |k|"))):
        n.add(f"SCR_{name}", i * n.LANES, f"Word of {doc} of the tokens in the scratch.")
    n.add("SCR_ONEHOT", 9 * n.LANES, "Word of the one-hot vecs [LANES][LANES] bf16 in the scratch.")
    n.add("SCR_IDM", n.SCR_ONEHOT + n.LANES * n.LANES // 2, "Word of the identity of the MX MMAC in the scratch.")
    n.add("SCR_WORDS", n.SCR_IDM + n.IDM_WORDS + 32, "Words of the scratch (with 128 B FIFO tail pad).")
    assert (n.SCR_ONEHOT * 4) % 128 == 0 and (n.SCR_WORDS * 4) % 128 == 0, "the vectors of the scratch are 128-byte aligned"
    n.add("Q_SCALE", float(bfloat16(1.0 / math.sqrt(n.DK))), "Scale of q: 1 / sqrt(DK) in bf16.")
    n.add("SCALE_MIN", 2.0 ** -64, "Smallest state scale before the kernel folds it into S.")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_L", 0, "Index in the RTP buffer: the tokens (L) of this launch.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "gpm_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "gpm_rtp_lock", "The RTP lock of core (c, k) is <RTP_LOCK_NAME>_<c>_<k>.")
    # L has no limit: the host (host/gdn_prefill_mxint8_seq.hpp) cuts a call into passes of PASS_ROWS tokens. The q|k BD has Lp in
    # its D2 size, the v and ab BDs in their D1 size: a 12-bit wrap field each (launchlib shimbd.hpp). D3 has no wrap.
    n.add("BD_WRAP_MAX", 4095, "Largest size of the D0, D1 and D2 dimension of a shim BD (12-bit wrap field).")
    n.add("PASS_ROWS", n.BD_WRAP_MAX // n.CHUNK * n.CHUNK,
          "Tokens of a pass: the most that fits the 12-bit wrap, a multiple of CHUNK and of T. The host cuts a longer call into passes.")
    assert n.PASS_ROWS % n.T == 0 and n.PASS_ROWS % n.CHUNK == 0 and 0 < n.PASS_ROWS <= n.BD_WRAP_MAX
    n.add("STACK_BYTES", 1536 if n.QK_ROUND == 1 else 6144, "Stack of a core.")
    n.add("S_HALF_SLOTS", 2, "Half-state slots of a core (2 for a unit: the kernel holds one unit).")
    n.add("IN_SLOTS", 2 if n.QK_ROUND == 1 else 1, "Input slots of a core.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_S", 0, "Index in the ping-pong buffer: the slot of the next state unit.")
    n.add("PP_IDX_IN", 1, "Index in the ping-pong buffer: the slot of the next input block.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels: S and q|k read on AXI 0 (MM2S 0, 1); v, ab read and o/S write on AXI 1 (MM2S 2, 3, S2MM 1).
    n.add("SHIM_MM2S_S", 0, "Shim MM2S channel of the state (AXI 0).")
    n.add("SHIM_MM2S_QK", 1, "Shim MM2S channel of q|k (AXI 0).")
    n.add("SHIM_MM2S_V", 2, "Shim MM2S channel of v (AXI 1).")
    n.add("SHIM_MM2S_AB", 3, "Shim MM2S channel of ab (and A, dt_bias) (AXI 1).")
    n.add("SHIM_S2MM_OUT", 1, "Shim S2MM channel of o and the state (AXI 1; the 4 cores of a column in turn).")
    # Shim BDs (the host sequence and the trace sequence use them). MM2S 0, 1 and S2MM 0 use BDs 0..15, MM2S 2, 3 and
    # S2MM 1 use BDs 16..31.
    n.add("SHIM_BD_S", 0, "Shim BD of the state, on MM2S SHIM_MM2S_S.")
    n.add("SHIM_BD_QK", 1, "Shim BD of q|k of the rounds, on MM2S SHIM_MM2S_QK.")
    n.add("SHIM_BD_QK_PRE", 14, "Shim BD of the filler q|k block, on MM2S SHIM_MM2S_QK.")
    n.add("SHIM_BD_V", 16, "Shim BD of v of the rounds, on MM2S SHIM_MM2S_V.")
    n.add("SHIM_BD_V_PRE", 31, "Shim BD of the filler v block, on MM2S SHIM_MM2S_V.")
    n.add("SHIM_BD_AB_PRE", 17, "Shim BD of A, dt_bias of the heads, on MM2S SHIM_MM2S_AB.")
    n.add("SHIM_BD_AB", 18, "Shim BD of a|b of the rounds, on MM2S SHIM_MM2S_AB.")
    n.add("SHIM_BD_OUT", 19, "Shim BD of the o blocks of round 0 on S2MM SHIM_S2MM_OUT; its state is + 1, round j: + 2 j.")
    assert n.SHIM_BD_OUT + 2 * n.NR_MAX <= n.SHIM_BD_V_PRE, "the o and state BDs of all rounds fit in BDs 19 .. 30"
    # make trace
    n.add("TRACE_L", int(os.environ.get("TRACE_L", 128)), "L of the traced call (host/trace_gdn_prefill_mxint8.cpp; env TRACE_L).")
    return n


def design(n, trace_size=0):
    half_ty = vector(n.S_HALF_WORDS, np.int32)
    s_ty = vector(n.S_WORDS, np.int32)
    in_ty = vector(n.IN_WORDS, np.int32)
    out_ty = vector(n.OUT_WORDS, np.int32)
    scr_ty = vector(n.SCR_WORDS, np.int32)
    qk_ty = vector(n.QK_WORDS, np.int32)
    v_ty = vector(n.V_WORDS, np.int32)
    ab_ty = vector(n.AB_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    pt_ty = vector(n.PT_WORDS, np.int32)
    ck_ty = vector(n.CK_WORDS, np.int32)
    tq_ty = vector(n.TQ_WORDS, np.int32)

    # Mem tile DMA channels. From the shim (mem south 0..3) the mem switch
    # reaches S2MM {0,2,3} {1,2,3} {4,6,7} {5,6,7}; from the cores (mem north
    # 0..3) S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7} (AIE4 spec Figure
    # 6-7). MM2S 4 and 9 reach each south port.
    MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB = 0, 1, 4, 5
    MT_MM2S_BCAST = 5
    MT_S2MM_OUT = (2, 3, 6, 7)  # output of core r
    MT_MM2S_OUT = 4             # output of the 4 cores, slot by slot (reaches south port 0: shim S2MM 0)

    def core_tile(ct, c, r, gdn_prefill_mxint8_core, zero_int32):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        # The low halves of a unit in bank 2, the high halves in bank 3; o and state stream out on MS0 (no L1 out bounce)
        s = [buffer(ct, half_ty, name=f"gp_s{i}_{tag}", mem_bank=2 + i % 2) for i in range(n.S_HALF_SLOTS)]
        inb = [buffer(ct, in_ty, name=f"gp_in{i}_{tag}", mem_bank=0) for i in range(n.IN_SLOTS)]
        scr = buffer(ct, scr_ty, name=f"gp_scr_{tag}", mem_bank=1)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r), mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"gp_pp_{tag}", mem_bank=0)
        # the piece buffers beside the state halves (banks 2, 3), the chunk buffer in bank 1
        pt = [buffer(ct, pt_ty, name=f"gp_pt{i}_{tag}", mem_bank=2 + i) for i in range(2)]
        ck = buffer(ct, ck_ty, name=f"gp_ck_{tag}", mem_bank=1)
        tq = buffer(ct, tq_ty, name=f"gp_tq_{tag}", mem_bank=0)  # the dequantized q|k rows, beside the input slot

        s_prod = lock(ct, lock_id=LOCK_S_PROD, init=n.S_HALF_SLOTS)
        s_cons = lock(ct, lock_id=LOCK_S_CONS, init=0)
        in_prod = lock(ct, lock_id=LOCK_IN_PROD, init=n.IN_SLOTS)
        in_cons = lock(ct, lock_id=LOCK_IN_CONS, init=0)
        peer_prod = lock(ct, lock_id=LOCK_PEER_PROD, init=0)
        peer_cons = lock(ct, lock_id=LOCK_PEER_CONS, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))

        nr = n.COL_NR[c]
        head0 = n.HEAD_STEP * n.COL_M0[c] + r // 2
        # bf16 offset of the v columns of the unit in a v token (HEAD_STEP heads)
        vcol = (r // 2) * n.DV + (r % 2) * n.VC

        @core(ct, stack_size=n.STACK_BYTES)
        def _():
            zero_int32(scr, pp)  # one time: the ping-pong words, the one-hot vecs, the MX identity
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                gdn_prefill_mxint8_core(*s, inb[0], inb[-1], pt[0], pt[1], ck, tq, scr, rtp, pp,
                                 constant(nr), constant(head0), constant(vcol),
                                 *[constant(CORE_LOCK_BASE + i) for i in
                                   (LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS,
                                    LOCK_PEER_PROD, LOCK_PEER_CONS)])

        @mem(ct)
        def _(block):
            peer_off = (n.CHUNK + (0 if (r % 2) else n.T)) * n.VC
            chains = [
                Chain(DMAChannelDir.S2MM, CT_S2MM_S, [Bd(b, s_prod, s_cons) for b in s]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [Bd(b, in_prod, in_cons) for b in inb]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_PEER,
                      [Bd(pt[0], peer_cons, peer_prod, offset=peer_off, length=n.T * n.VC)]),
            ]
            dma_chains(block, chains)

        return rtp_lock

    def mem_tile(mt, c):
        """The mem tile of column c: 22 buffers placed across disjoint 128-KiB hardware banks."""
        cores = range(n.CORES)
        slots = range(MT_SLOTS)
        mt_step = 131264  # 128 KiB + 192 B (coprime to 24 64-B banks; disjoint 128-KiB banks)
        sb = [[buffer(mt, s_ty, name=f"gp_mt_s{r}_{i}_{c}", address=(2 * r + i) * mt_step) for i in slots] for r in cores]
        qk = [buffer(mt, qk_ty, name=f"gp_mt_qk{i}_{c}", address=(8 + i) * mt_step) for i in slots]
        vb = [buffer(mt, v_ty, name=f"gp_mt_v{i}_{c}", address=(10 + i) * mt_step) for i in slots]
        ab = [buffer(mt, ab_ty, name=f"gp_mt_ab{i}_{c}", address=(12 + i) * mt_step) for i in slots]
        ob = [[buffer(mt, out_ty, name=f"gp_mt_o{r}_{i}_{c}", address=(14 + 2 * r + i) * mt_step) for i in slots] for r in cores]

        def pair():
            return lock(mt, init=1), lock(mt, init=0)  # free, full

        s_lk = [[pair() for _ in slots] for _ in cores]
        qk_lk = [pair() for _ in slots]
        v_lk = [pair() for _ in slots]
        ab_lk = [pair() for _ in slots]
        o_lk = [[pair() for _ in slots] for _ in cores]

        def fill(b, lk):
            return Bd(b, lk[0], lk[1])

        def drain(b, lk):
            return Bd(b, lk[1], lk[0])

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_S, [fill(sb[r][i], s_lk[r][i]) for i in slots for r in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_QK, [fill(qk[i], qk_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [fill(vb[i], v_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_AB, [fill(ab[i], ab_lk[i]) for i in slots]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_BCAST,
                  [bd for i in slots
                   for bd in (drain(qk[i], qk_lk[i]), drain(vb[i], v_lk[i]), drain(ab[i], ab_lk[i]))]),
        ]
        for r in cores:
            chains.append(Chain(DMAChannelDir.MM2S, r, [drain(sb[r][i], s_lk[r][i]) for i in slots]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r], [fill(ob[r][i], o_lk[r][i]) for i in slots]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [drain(ob[r][i], o_lk[r][i]) for i in slots for r in cores]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

        return MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB

    @device(AIEDevice.npu3)
    def _():
        gdn_prefill_mxint8_core = external_func(
            "gdn_prefill_mxint8_core",
            inputs=[half_ty] * 2 + [in_ty, in_ty, pt_ty, pt_ty, ck_ty, tq_ty, scr_ty, rtp_ty, pp_ty]
            + [np.int32] * 9,
            link_with="gdn_prefill_mxint8.o")
        zero_int32 = external_func("gdn_prefill_mxint8_init", inputs=[scr_ty, pp_ty], link_with="gdn_prefill_mxint8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.CORES)] for c in range(n.COLS)]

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

        rtp_locks = [[None] * n.CORES for _ in range(n.COLS)]
        for c in range(n.COLS):
            for r in range(n.CORES):
                rtp_locks[c][r] = core_tile(cores[c][r], c, r, gdn_prefill_mxint8_core, zero_int32)
            mt_in = mem_tile(mems[c], c)

            for shim_ch, mt_ch in zip((n.SHIM_MM2S_S, n.SHIM_MM2S_QK, n.SHIM_MM2S_V, n.SHIM_MM2S_AB), mt_in):
                dma_flow(shims[c], shim_ch, mems[c], mt_ch)
            for r in range(n.CORES):
                dma_flow(mems[c], r, cores[c][r], CT_S2MM_S)
                dma_flow(mems[c], MT_MM2S_BCAST, cores[c][r], CT_S2MM_IN)
                flow(cores[c][r], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT[r])
            for r in (0, 2):
                flow(cores[c][r], WireBundle.DMA, CT_MM2S_PEER, cores[c][r + 1], WireBundle.Core, 0)
                flow(cores[c][r + 1], WireBundle.DMA, CT_MM2S_PEER, cores[c][r], WireBundle.Core, 0)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        if not trace_size:
            # The host makes the sequence (host/gdn_prefill_mxint8_seq.hpp). With no
            # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
            # empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L tokens (a copy of host/gdn_prefill_mxint8_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. The token flows use ids 0..COLS-1.
        # Mem tile unit: S2MM of q|k, MM2S of the broadcast.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_QK, MT_MM2S_BCAST), first_packet_id=16)
        L = n.TRACE_L
        nblk = (L + n.T - 1) // n.T
        Lp = nblk * n.T
        nchunk = (L + n.CHUNK - 1) // n.CHUNK
        ab_row_words = n.AB_ROW_WORDS
        names = {}
        for c in range(n.COLS):
            for key, channel, direction in (("s", n.SHIM_MM2S_S, DMAChannelDir.MM2S),
                                            ("qk", n.SHIM_MM2S_QK, DMAChannelDir.MM2S),
                                            ("v", n.SHIM_MM2S_V, DMAChannelDir.MM2S),
                                            ("ab", n.SHIM_MM2S_AB, DMAChannelDir.MM2S),
                                            ("o", n.SHIM_S2MM_OUT, DMAChannelDir.S2MM)):
                names[key, c] = f"gp_shim_{key}_{c}"
                shim_dma_allocation(names[key, c], shims[c], direction, channel)

        @runtime_sequence(vector(Lp * n.QKV_ROW_WORDS, np.int32), vector(Lp * ab_row_words, np.int32),
                          vector(n.V_HEADS * n.ABW_WORDS, np.int32), vector(n.V_HEADS * 2 * n.S_WORDS, np.int32),
                          vector(nchunk * n.CHUNK * n.O_ROW_WORDS, np.int32))
        def sequence(qkv, ab, ab_w, S, o):
            def nd(key, c, bd, mem, offset, sizes, strides, token=False):
                """One shim BD: sizes / strides [d3, d2, d1, d0] (the 5-entry form: repeat 1 in front), in words."""
                npu_dma_memcpy_nd(metadata=names[key, c], bd_id=bd, mem=mem, offsets=[0, 0, 0, 0, offset],
                                  sizes=[1] + sizes, strides=[0] + strides, issue_token=token)

            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):
                nr, m0 = n.COL_NR[c], n.COL_M0[c]
                nd("s", c, n.SHIM_BD_S, S, n.CORES * m0 * n.S_WORDS, [1, 1, 1, n.CORES * nr * n.S_WORDS], [0, 0, 0, 1])
                nd("qk", c, n.SHIM_BD_QK_PRE, qkv, 0, [1, 1, 1, n.QK_WORDS], [0, 0, 0, 1])
                QW = n.QK_ROUND * n.QH_BYTES // 4
                nd("qk", c, n.SHIM_BD_QK, qkv, m0 * QW, [nr, Lp, 2, QW], [QW, n.QKV_ROW_WORDS, n.QKV_K_OFF, 1])
                nd("v", c, n.SHIM_BD_V_PRE, qkv, 0, [1, 1, 1, n.V_WORDS], [0, 0, 0, 1])
                VW = n.HEAD_STEP * n.VH_BYTES // 4
                nd("v", c, n.SHIM_BD_V, qkv, n.QKV_V_OFF + m0 * VW, [1, nr, Lp, VW], [0, VW, n.QKV_ROW_WORDS, 1])
                nd("ab", c, n.SHIM_BD_AB_PRE, ab_w, n.ABW_A, [1, 1, n.V_HEADS, n.PRE_STRIDE], [0, 0, n.ABW_WORDS, 1])
                nd("ab", c, n.SHIM_BD_AB, ab, 0, [1, nr, Lp, n.AB_ROW_WORDS], [0, 0, ab_row_words, 1])
                for j in range(nr):
                    bd, m = n.SHIM_BD_OUT + 2 * j, m0 + j
                    nd("o", c, bd, o, m * n.HEAD_STEP * n.OH_WORDS, [nchunk, n.HEAD_STEP, n.CHUNK, n.OH_WORDS],
                       [n.CHUNK * n.O_ROW_WORDS, n.OH_WORDS, n.O_ROW_WORDS, 1])
                    nd("o", c, bd + 1, S, n.CORES * m * n.S_WORDS,
                       [n.S_OUT_D3, n.S_OUT_D2, n.CORES, n.OUT_WORDS],
                       [n.S_OUT_S3, n.S_OUT_S2, n.S_WORDS, 1])
            for c in range(n.COLS):
                for r in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, r), n.RTP_IDX_L, L)
                    set_lock_value(rtp_locks[c][r], 1)
            for c in range(n.COLS):  # an S2MM BD always issues a token (aiex.npu.dma_memcpy_nd)
                for _ in range(2 * n.COL_NR[c]):
                    npu_dma_wait(names["o", c])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default gdn_prefill/mxint8/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write gdn_prefill_mxint8_params.hpp to PATH, not the design")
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
