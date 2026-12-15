#
# dqmm/iron/dqmm_design.py -- y = x W^T, W in Q4_K chunks (or bf16), on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm designs. This file is the only place of the numbers.

  python3 <prog>_design.py [--config PATH]                 print the design (MLIR)
  python3 <prog>_design.py [--config PATH] --header PATH   write <prog>_params.hpp

dqmm has a program for each set of knobs (PROGRAMS below): K, GLU, BF16W and
M_TILES change the kernel binary and the array. Each program has a small
<prog>_design.py that calls main(<prog>). The config (default
dqmm/config.toml) has: AB_K (K of dqmm_ab, the one program with a built-in K), the granule K_PAD, X_K (the largest K of a call of
the images dqmm and dqmm_s), X_ROWS (the rows of x in a mem tile block of the use-once image `dqmm`) and STREAM_ROWS (the rows of x
that the stream image `dqmm_s` holds at K = X_K). If an image cannot hold them, the build stops with a message (check_image,
dqmm_s_design.py). No model number is needed: the call gives K, L and N. The header of a
program has its numbers in namespace <prog>. The kernel
(kernel/dqmm_panel.hpp) and the host (host/dqmm_seq.hpp) include the
headers. Do not write their numbers again in C++.

y[L x N] = x[L x K] W^T. W is in chunks of N_TILE rows x K_CHUNK k (Q4_K:
CHUNK_BYTES; BF16W: bf16 in the MMAC order [KB][N_TILE][K_INNER]). A kernel
call is one panel: N_TILE output features against one L block (M_TILES tiles
of M rows). For each K chunk, the core dequantizes the chunk one time and
multiplies it into each M tile. The fp32 partial sums stay in L1. The last
chunk writes bf16 y (GLU: h = silu(g) u, N_TILE / 2 wide).

A round is one panel on each core of a column. An item is one L block against
X_REPLAYS rounds. The items go to the columns in turn. Per column:

  shim MM2S SHIM_X --> mem S2MM 0: x, one L block a fill. mem MM2S 0 sends
                       it X_REPLAYS times (one time a round) to each core
                       (S2MM CT_S2MM_X), [K chunk][M tile][M][K_CHUNK]
  shim MM2S SHIM_W --> mem S2MM 1: W [round][K chunk][core], to mem MM2S
                       MT_MM2S_W[r] --> core r S2MM CT_S2MM_W
  core r MM2S CT_MM2S_Y --> mem S2MM 2 + r --> mem MM2S 4 (core by core,
                       M tile by M tile) --> shim S2MM SHIM_Y

M_TILES is 1, 2 or 4 (L blocks of 32, 64 or 128 rows). 4 M tiles: the fp32 partial sums of the 4 tiles take 32 KB of L1,
so the core has one y slot (Y_SLOTS) and the y chain of the mem tile is 4 x 4 = 16 BDs.

Locks (counting semaphores):
  core: x, q: prod (init 2: two slots) and cons (init 0); y: prod (init Y_SLOTS) and cons (init 0)
  mem:  x: free (init 2 X_REPLAYS: a fill takes X_REPLAYS) and ready (init 0)
        w, y: free (init 2) and ready (init 0) per core

The kernel does the core locks (the core body gives it CORE_LOCK_BASE + id).
There is no RTP: the core calls the kernel one time a panel, forever.

BF16W (dqmm_ab): the shim sends the W panel once per item; the mem tile sends it to all 4 cores of the column
(one MM2S, 4 destinations).

`make trace` (--trace-size N > 0): no launch routes, trace units of cores 0 and 1 of column 0 and its mem tile, and a
runtime sequence of one plain call (TRACE_L x TRACE_N; a copy of send_items in host/dqmm_seq.hpp; host/trace_dqmm.cpp
runs it).

Ping-pong: each core has PP_LEN int32 words. PP_IDX_Y is the y slot (0 or 1)
of the next M tile. The core sets the words to 0 (zero_int32) one time,
before its loop. The x and q slots go back to slot 0 at the end of each
panel: K_CHUNKS is even.
"""

import argparse
import os
import sys
import tomllib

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
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from act_codes import add_act_codes
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "K_PAD": (int, "Padding granule of K of the run-time programs (dqmm, dqmm_s): K is a multiple of it."),
    "X_K": (int, "K of the x store of the run-time images dqmm and dqmm_s: the largest K of a call (a multiple of K_PAD)."),
    "X_ROWS": (int, "Rows of x in one mem tile block of the use-once image dqmm: 32, 64 or 128 (the largest L block of a call)."),
    "STREAM_ROWS": (int, "Rows of x that the stream image dqmm_s holds in the mem tile at K = X_K: a multiple of 256 (the group of a call "
                    "has 256 or 512 rows; a smaller K holds more rows)."),
}
X_ROWS_ALLOWED = (32, 64, 128)  # the fp32 sums of 4 M tiles of 32 rows take 32 KB of L1: no image has more rows
MT_BYTES = 3 << 20  # data memory of a mem tile
K_PAIR = 512  # K of two Q4_K chunks: K of the image is a multiple of it
K_CHUNKS_MAX = 31  # the RTP word has 5 bits for the K chunks of a call

# The programs: the config key of K, and the knobs.
# trace_l, trace_n: L and N of the call that `make trace` runs (host/trace_dqmm.cpp). Column 0 gets
# 2 or more items, and the trace buffer (4 MiB, 4 cores) must hold the call.
# `dqmm` is the run-time image (stage C, 2026-11-13): the one L1-fed program of the op. It is built for 4 M tiles
# (the L1 and the mem tile hold the most: 1 y slot, 128-row x blocks, 16 y BDs) and K = X_K (the largest). The CALL sets K
# (a multiple of K_PAD), the M tiles (1, 2, 4) and GLU: the RTP word, the mem tile words that depend on them and the shim y BD
# (host/dqmm_seq.hpp; kernel/dqmm_panel_dyn.hpp takes them from the RTP word). The numbers of namespace dqmm in the
# generated header are the ones all programs share.
# Step 3 (2026-11-13): the image is built from X_K and X_ROWS of the config (before: from V_DIM, a key that stage D removed): K_TOTAL = X_K (the K of the x store),
# the mem tile x buffers have X_ROWS rows. The L1 (4 M tile sums, y chain) is always built for 4 M tiles; a call uses up to
# X_ROWS / M of them (the host checks it). check_image stops the build when the mem tile cannot hold the x store.
# In deprecated/dqmm (removed in 01b1d046a, git history) (their lines are in its README; the files as they were: before_stage_c/): dqmm_k4096, dqmm_glu_m1,
# dqmm_k512_m1, dqmm_glu_m4, dqmm_glu_j2, dqmm_k512_j2 (2026-11-12); dqmm_m2, dqmm_k4096_m2, dqmm_k512 (stage B);
# stage C: the static dqmm (K D, 4 M tiles; kernel/dqmm_k2048.cc), dqmm_glu, dqmm_k512_m4, dqmm_glu_j1, dqmm_k512_j1 and the
# stage B image dqmm_m2_dyn. Their knobs: dqmm = k="D" m_tiles=4; dqmm_glu = k="D" glu=1 m_tiles=2; dqmm_k512_m4 = k="MOE_I"
# m_tiles=4 (trace_n=8192); dqmm_glu_j1 = k="D" glu=1 m_tiles=1; dqmm_k512_j1 = k="MOE_I" m_tiles=1 (trace_n=8192);
# dqmm_m2_dyn = k="V_DIM" m_tiles=2 dyn=1.
PROGRAMS = {
    "dqmm": dict(k="X_K", glu=0, bf16w=0, m_tiles=4, trace_l=128, trace_n=2048, dyn=1),
    # design q8w (2026-12-05): the image dqmm on packed Q8_0 chunks (kernel/dqmm_q8_dequant.hpp). One q slot in L1: a 17408 B
    # chunk twice does not fit next to the 4 M tile sums (the next chunk arrives while the M tiles run).
    "dqmm_q8w": dict(k="X_K", glu=0, bf16w=0, m_tiles=4, trace_l=128, trace_n=2048, dyn=1, q8w=1),
}

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 4096

# Core DMA channels
CT_S2MM_X = 0
CT_S2MM_W = 1
CT_MM2S_Y = 0

# Mem tile DMA channels. MM2S 4 reaches only the south ports: W to core r
# goes on MM2S 1, 2, 3, 5 and y on MM2S 4.
MT_S2MM_X = 0
MT_S2MM_W = 1
MT_S2MM_Y0 = 2  # y of core r: MT_S2MM_Y0 + r
MT_MM2S_X = 0
MT_MM2S_W = (1, 2, 3, 5)
MT_MM2S_Y = 4

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS = range(6)
LOCK_GO = 6  # dyn programs: the host gives it once a launch, after the RTP words


def add_chunk_numbers(n, q8w=0):
    """Add the numbers of the MMAC tile and of the Q4_K chunk. The dequant
    (kernel/dqmm_dequant.hpp) uses them. dqmm_s_design.py also calls this.
    q8w: the packed Q8_0 chunk of design q8w instead (kernel/dqmm_q8_dequant.hpp)."""
    n.add("N_TILE", 64, "Output features of a panel (W rows of a chunk).")
    n.add("K_INNER", 32, "k of an MMAC step.")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("KB", n.K_CHUNK // n.K_INNER, "MMAC steps of a chunk.")
    if q8w:
        n.add("Q8W", 1, "1: W is packed Q8_0 (design q8w), not Q4_K.")
        n.add("CHUNK_BYTES", 17408, "Bytes of a packed Q8_0 chunk: d fp16 [8 blocks][64 rows], then q int8 [8 blocks][64 rows][32 k].")
        n.add("Q8_D_OFF", 0, "Byte offset of the fp16 d [block][row] in a Q8_0 chunk.")
        n.add("Q8_QS_OFF", 1024, "Byte offset of the int8 q [block][row][32 k] in a Q8_0 chunk.")
        n.add("Q4_GROUP", 32, "k of a Q8_0 block (the name is shared with the Q4_K programs).")
        n.add("Q4_GROUPS", n.K_CHUNK // n.Q4_GROUP, "Blocks of a chunk.")
        assert n.KB == n.Q4_GROUPS, "the dequant writes one MMAC step a block"
        n.add("Q4_CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a packed W chunk (Q8_0 here; the name is shared with the Q4_K programs).")
        n.add("WB_CHUNK_WORDS", n.N_TILE * n.K_CHUNK // 2,
              "int32 of a bf16 W chunk in the MMAC order [KB][N_TILE][K_INNER].")
        n.add("SCALE_WORDS", n.Q4_GROUPS * n.N_TILE, "int32 of the dequant scratch: fp32 -1152 d of each block and row.")
        return
    n.add("CHUNK_BYTES", 9472, "Bytes of a Q4_K chunk.")
    n.add("CHUNK_S_OFF", 1024, "Byte offset of the bf16 S of the rows in a Q4_K chunk (the s | m bytes come first).")
    n.add("CHUNK_M_OFF", 1152, "Byte offset of the bf16 M of the rows in a Q4_K chunk.")
    n.add("CHUNK_QS_OFF", 1280, "Byte offset of the nibbles in a Q4_K chunk.")
    n.add("Q4_GROUP", 32, "k of a Q4_K group.")
    n.add("Q4_GROUPS", n.K_CHUNK // n.Q4_GROUP, "Groups of a chunk.")
    assert n.KB == n.Q4_GROUPS, "the dequant writes one MMAC step a group"
    n.add("Q4_CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a Q4_K chunk.")
    n.add("WB_CHUNK_WORDS", n.N_TILE * n.K_CHUNK // 2,
          "int32 of a bf16 W chunk in the MMAC order [KB][N_TILE][K_INNER].")
    n.add("SCALE_WORDS", n.Q4_GROUPS * n.N_TILE * 6 // 4,
          "int32 of the dequant scales: bf16 a and fp32 c for each group and row.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the dequant's picker matrix (bf16).")


def add_panel_numbers(n, k_total, glu, bf16w, m_tiles, q8w=0):
    """Add the numbers of the panel kernel (kernel/dqmm_panel.hpp). mm also
    calls this."""
    n.add("K_TOTAL", k_total, "K: bf16 in a row of x.")
    n.add("GLU", glu, "1: a panel is N_TILE / 2 gate rows over N_TILE / 2 up rows; y is h = silu(g) u.")
    n.add("BF16W", bf16w, "1: W is bf16 in the MMAC order [K chunk][KB][N_TILE][K_INNER]; no dequant.")
    n.add("M_TILES", m_tiles, "M tiles in an L block.")
    add_chunk_numbers(n, q8w)
    n.add("M", 32, "Rows of an M tile.")
    n.add("K_CHUNKS", n.K_TOTAL // n.K_CHUNK, "W chunks of a panel.")
    n.add("L_BLOCK", n.M * n.M_TILES, "Rows of an L block.")
    n.add("N_OUT", n.N_TILE // 2 if n.GLU else n.N_TILE, "y columns of a panel.")
    n.add("CHUNK_WORDS", n.WB_CHUNK_WORDS if n.BF16W else n.Q4_CHUNK_WORDS, "int32 of a W chunk.")
    assert n.K_TOTAL % (2 * n.K_CHUNK) == 0, "K_CHUNKS must be even: the x and q slots go back to 0 each panel"
    assert n.M_TILES in (1, 2, 4)
    n.add("Y_SLOTS", 1 if n.M_TILES == 4 else 2, "y slots of a core (4 M tiles: L1 has room for one).")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_Y", 0, "Index in the ping-pong buffer: the y slot of the next M tile.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")


def read_config(n, config):
    """Read the config into the numbers `n` and check the keys that every program has (dqmm_s_design.py and dqmm_k_design.py also call
    this). Old keys (D, V_DIM, MOE_I, AB_K) stop with a message."""
    with open(config, "rb") as f:
        keys = tomllib.load(f).keys()
    gone = [k for k in ("D", "V_DIM", "MOE_I", "AB_K") if k in keys]
    if gone:
        sys.exit(f"{config}: the keys {', '.join(gone)} are gone: the call gives K, L and N, and bf16 alpha | beta runs on std_ops/mm. "
                 f"Keep only K_PAD, X_K, X_ROWS and STREAM_ROWS.")
    new = [k for k in ("X_K", "X_ROWS", "STREAM_ROWS") if k not in keys]
    if new:
        sys.exit(f"{config}: the key{'s' if len(new) > 1 else ''} {', '.join(new)} {'are' if len(new) > 1 else 'is'} missing. "
                 f"X_K is K of the x store of the run-time images dqmm and dqmm_s (the largest K of a call, a multiple of K_PAD); "
                 f"X_ROWS the rows of x in a mem tile block of dqmm (32, 64 or 128); STREAM_ROWS the rows of x that dqmm_s holds at K = X_K "
                 f"(a multiple of 256). The defaults: X_K = 4096, X_ROWS = 128, STREAM_ROWS = 256.")
    n.load_config(config, CONFIG)
    if n.K_PAD <= 0 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: X_K {n.X_K} must be a positive multiple of K_PAD {n.K_PAD}")
    if n.X_ROWS not in X_ROWS_ALLOWED:
        sys.exit(f"{config}: X_ROWS {n.X_ROWS} must be {', '.join(str(r) for r in X_ROWS_ALLOWED[:-1])} or {X_ROWS_ALLOWED[-1]}: the fp32 sums "
                 f"of the M tiles of an L block (32 rows each) stay in L1, and 4 tiles take 32 KB, all it has for them")


def image_bytes(n, x_rows, k):
    """Bytes of the mem tile buffers of the image: 2 x buffers of x_rows rows of k bf16, 2 W buffers and 2 y buffers for each core."""
    return 2 * x_rows * k * 2 + 2 * n.ROWS * n.CHUNK_WORDS * 4 + 2 * n.ROWS * (n.M * n.N_OUT // 2) * 4


def check_image(n, config):
    """The hard stops of the run-time image (no silent lower K): the build stops with a message when it cannot hold X_K."""
    if n.K_CHUNKS > K_CHUNKS_MAX:
        sys.exit(f"{config}: X_K {n.X_K} is {n.K_CHUNKS} K chunks: the RTP word of the image has {K_CHUNKS_MAX} at most (K {K_CHUNKS_MAX * n.K_CHUNK})")
    if image_bytes(n, n.X_ROWS, n.X_K) > MT_BYTES:
        k_rtp = K_CHUNKS_MAX * n.K_CHUNK // K_PAIR * K_PAIR  # the most that the RTP word takes, in steps of K_PAIR
        fit = {}
        for rows in X_ROWS_ALLOWED:
            k = k_rtp
            while k > 0 and image_bytes(n, rows, k) > MT_BYTES:
                k -= K_PAIR
            fit[rows] = max(k, 0)
        sys.exit(f"{n.PROGRAM}: the mem tile cannot hold the x store of X_ROWS {n.X_ROWS} rows x X_K {n.X_K}: 2 buffers of {n.X_ROWS * n.X_K * 2} B "
                 f"and the W and y buffers need {image_bytes(n, n.X_ROWS, n.X_K)} B, a mem tile has {MT_BYTES} B. Largest X_K (a multiple of {n.K_PAD}) "
                 f"for X_ROWS " + ", ".join(f"{r}: {k}" for r, k in fit.items()) + f". Lower X_K or X_ROWS in {config}.")


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(program, f"dqmm/iron/{program}_design.py")
    read_config(n, config)
    n.add("PROGRAM", program, "The name of this program in the package.")
    if knobs.get("dyn") and n.X_K % K_PAIR:
        sys.exit(f"{config}: X_K {n.X_K} must be a multiple of {K_PAIR}: a core loop does an even number of Q4_K chunks of 256 k")
    add_panel_numbers(n, getattr(n, knobs["k"]), knobs["glu"], knobs["bf16w"], knobs["m_tiles"], knobs.get("q8w", 0))
    n.add("DYN", knobs.get("dyn", 0), "1: K chunks, M tiles and GLU of the core loops are RTP words (step 1 study).")
    assert not n.DYN or n.K_TOTAL % n.K_PAD == 0, "K of a dyn program is a multiple of K_PAD (config)"
    n.add("RTP_ACT_SHIFT", 29, "RTP word 0: shift of 2-bit output act (0=none, 1=GELU, 2=SiLU, 3=sigmoid).")
    add_act_codes(n, "RTP_ACT_SHIFT", sigmoid=True)
    n.add("RTP_BUF_NAME", "dq_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r> (dyn programs).")
    n.add("GO_LOCK_NAME", "dq_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r> (dyn programs).")
    n.add("MT_XFREE_NAME", "dq_mt_xfree", "The mem tile lock `x free` of column c is <MT_XFREE_NAME>_<c> (dyn programs).")
    n.add("MT_XREADY_NAME", "dq_mt_xready", "The mem tile lock `x ready` of column c is <MT_XREADY_NAME>_<c> (dyn programs).")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM channel of x (its 2 BDs: the x fills).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channel of x (its 2 X_REPLAYS BDs: the sends to the cores).")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y (its ring of 2 ROWS M_TILES BDs: core by core, tile by tile).")
    # design q8w keeps 2: its host sequence (host/dqmm_q8w_seq.hpp) is the one from before the dynamic R <= 4
    x_replays = 1 if n.BF16W else 2 if getattr(n, "Q8W", 0) else 4
    n.add("X_REPLAYS", x_replays, "Max rounds of an item: the mem tile sends an x fill up to this many times.")
    assert 0 < 2 * n.X_REPLAYS <= 0x3F, "the x free lock counts 2 X_REPLAYS"
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("SLOTS", 2, "Items in flight in a column (3 shim BDs each: x, W, y).")
    if n.DYN:
        check_image(n, config)
    # Shim DMA channels
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    # make trace: one plain call (a copy of send_items in host/dqmm_seq.hpp; host/trace_dqmm.cpp runs it)
    n.add("TRACE_L", knobs["trace_l"], "L of the traced call (plain mode).")
    n.add("TRACE_N", knobs["trace_n"], "N of the traced call (plain mode).")
    return n


def design(n, trace_size=0):
    x_ty = vector(n.M * n.K_CHUNK // 2, np.int32)            # one M tile of a K chunk
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    y_ty = vector(n.M * n.N_OUT // 2, np.int32)              # one M tile of the panel's y
    small = 16                                               # an unused buffer (BF16W)
    w_ty = vector(small if n.BF16W else n.N_TILE * n.K_CHUNK // 2, np.int32)
    acc_ty = vector(max(2, n.M_TILES) * n.M * n.N_TILE, np.int32)  # the M tiles (a pipelined loop reads past)
    scale_ty = vector(small if n.BF16W else n.SCALE_WORDS, np.int32)
    q8w = getattr(n, "Q8W", 0)
    pick_ty = vector(small if n.BF16W or q8w else n.PICK_LANES * n.PICK_LANES // 2, np.int32)  # Q8_0: no picker
    q_slots = 1 if q8w else 2  # Q8_0: one q slot (L1 has no room for two 17408 B chunks); the kernel gets it as both slots
    pp_ty = vector(n.PP_LEN, np.int32)
    x_rows = n.X_ROWS if n.DYN else n.L_BLOCK  # rows of an x block in the mem tile (the image: the config's X_ROWS)
    x_l2_ty = vector(x_rows * n.K_TOTAL // 2, np.int32)
    R, MT = n.X_REPLAYS, n.M_TILES
    x_row, x_chunk = n.K_TOTAL // 2, n.K_CHUNK // 2

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        x = [buffer(ct, x_ty, name=f"dq_x{i}_{tag}") for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"dq_qw{i}_{tag}") for i in range(q_slots)]
        y = [buffer(ct, y_ty, name=f"dq_y{i}_{tag}") for i in range(n.Y_SLOTS)]
        w = buffer(ct, w_ty, name=f"dq_w_{tag}")
        acc = buffer(ct, acc_ty, name=f"dq_acc_{tag}")
        scale = buffer(ct, scale_ty, name=f"dq_scale_{tag}")
        pick = buffer(ct, pick_ty, name=f"dq_pick_{tag}")
        pp = buffer(ct, pp_ty, name=f"dq_pp_{tag}")
        rtp = None
        if n.DYN:  # k_chunks | m_tiles << 5 (1, 2, 4) | glu << 8 | the panels of the launch << 9
            rtp = buffer(ct, vector(1, np.int32), name=f"dq_rtp_{tag}")
            lock(ct, lock_id=LOCK_GO, init=0, sym_name=f"dq_go_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=q_slots)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=n.Y_SLOTS)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            if not n.BF16W:
                make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a panel
                lock_ids = [LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS]
                if n.DYN:
                    lock_ids.append(LOCK_GO)
                panel(*([rtp] if n.DYN else []), x[0], x[1], qw[0], qw[-1], y[0], y[-1], w, acc, scale, pick, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in lock_ids])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(b, q_prod, q_cons) for b in qw]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod) for b in y]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: x (sent X_REPLAYS times), W to the cores,
        y from the cores."""
        rows = range(n.ROWS)
        # BF16W: one W stream for the 4 cores (MM2S MT_MM2S_W[0] to all of them); else one for each core
        w_rows = [0] if n.BF16W else list(rows)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dq_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dq_mt_w{r}_{i}_{c}") for i in range(2)] for r in w_rows]
        y_l2 = [[buffer(mt, y_ty, name=f"dq_mt_y{r}_{i}_{c}") for i in range(2)] for r in rows]
        # A fill takes R: it waits for the last send of the old contents.
        # dyn programs: the sequence sets both at the start of a call (named), after it reset the two x channels
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}" if n.DYN else None)
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}" if n.DYN else None)
        w_free = [lock(mt, init=2) for _ in w_rows]
        w_ready = [lock(mt, init=0) for _ in w_rows]
        y_free = [lock(mt, init=2) for _ in rows]
        y_ready = [lock(mt, init=0) for _ in rows]

        # One send is the x of one panel in the order of the core:
        # K chunk, M tile, M rows of K_CHUNK.
        send = dict(length=x_rows * x_row, sizes=(n.K_CHUNKS, x_rows // n.M, n.M, x_chunk),
                    strides=(x_chunk, n.M * x_row, x_row, 1))
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W,
                  [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in w_rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r,
                         [Bd(y_l2[r][i], y_free[r], y_ready[r]) for i in range(2)]) for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X,
                            [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r],
                         [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)]) for r in w_rows]
        # The M tiles of a core in a row, core by core. A core uses its two
        # slots in turn: with one M tile a panel, the chain is two rounds.
        y_bds = []
        for j in range(max(2, MT) * n.ROWS):
            q, rest = divmod(j, n.ROWS * MT)
            r, t = divmod(rest, MT)
            y_bds.append(Bd(y_l2[r][(q * MT + t) % 2], y_ready[r], y_free[r]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        args = [x_ty, x_ty, qw_ty, qw_ty, y_ty, y_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 6
        obj = f"{n.PROGRAM}.o"
        if n.DYN:
            panel = external_func("dequant_mm_panel_dyn", inputs=[vector(1, np.int32)] + args + [np.int32], link_with=obj)
        else:
            panel = external_func("dequant_mm_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = None if n.BF16W else external_func("make_pick", inputs=[pick_ty], link_with=obj)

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
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])  # the sequence runs on uC 0 only
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_W)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_X, cores[c][r], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_W[0 if n.BF16W else r], cores[c][r], CT_S2MM_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        if not trace_size:
            # The host makes the sequence (host/dqmm_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units of column 0, and one plain call (a copy of send_items) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Cores 0 and 1 of column 0 and its mem tile (5 units, ids 16..20): the token flows use ids 0..2. All 4 cores
        # of the column overran the 4 MiB buffer ("walk stopped: trace overrun").
        traces = ptrace.add_traces(trace_size, cores=cores[0][:2], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_W, MT_MM2S_W[0]), first_packet_id=16)
        L, N = n.TRACE_L, n.TRACE_N
        assert not n.DYN or n.X_ROWS == n.L_BLOCK, "make trace of the image: X_ROWS must be the 4 M tile block (128)"
        assert L % n.L_BLOCK == 0 and N % n.ROUND_COLS == 0
        kc, cw, R = n.K_CHUNKS, n.CHUNK_WORDS, n.X_REPLAYS
        x_block = n.L_BLOCK * n.K_TOTAL // 2
        half_out = n.N_OUT // 2
        y_row = N // n.N_TILE * half_out
        round_w = n.ROWS * kc * cw
        rounds = N // n.ROUND_COLS
        w_words = n.CHUNK_WORDS * kc * (1 if n.BF16W else N // n.N_TILE)  # bf16w: one panel
        for c in range(n.COLS):
            shim_dma_allocation(f"dq_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_X)
            shim_dma_allocation(f"dq_shim_w_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_W)
            shim_dma_allocation(f"dq_shim_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_Y)

        @runtime_sequence(vector(L * n.K_TOTAL // 2, np.int32), vector(w_words, np.int32),
                          vector(L * y_row, np.int32))
        def sequence(x, w, y):
            ptrace.start_traces(trace_size, traces)
            work = [(lb, min(r, rounds - R)) for lb in range(L // n.L_BLOCK) for r in range(0, rounds, R)]
            issued = [0] * n.COLS
            for i, (lb, rnd) in enumerate(work):
                c = i % n.COLS
                bd = (issued[c] % n.SLOTS) * 3
                if issued[c] >= n.SLOTS:
                    npu_dma_wait(f"dq_shim_y_{c}")
                issued[c] += 1
                npu_dma_memcpy_nd(metadata=f"dq_shim_x_{c}", bd_id=bd, mem=x, offsets=[0, 0, 0, lb * x_block],
                                  sizes=[1, 1, 1, x_block], strides=[0, 0, 0, 1])
                if n.BF16W:  # the first panel once, in pieces of 2048 words (D0 is 12 bits)
                    npu_dma_memcpy_nd(metadata=f"dq_shim_w_{c}", bd_id=bd + 1, mem=w, offsets=[0, 0, 0, 0],
                                      sizes=[1, kc, cw // 2048, 2048], strides=[0, cw, 2048, 1])
                else:
                    npu_dma_memcpy_nd(metadata=f"dq_shim_w_{c}", bd_id=bd + 1, mem=w, offsets=[0, 0, 0, rnd * round_w],
                                      sizes=[R, kc, n.ROWS, cw], strides=[round_w, cw, kc * cw, 1])
                npu_dma_memcpy_nd(metadata=f"dq_shim_y_{c}", bd_id=bd + 2, mem=y,
                                  offsets=[0, 0, 0, lb * n.L_BLOCK * y_row + rnd * n.ROWS * half_out],
                                  sizes=[1, R * n.ROWS, n.L_BLOCK, half_out], strides=[0, half_out, y_row, 1],
                                  issue_token=True)
            for c in range(n.COLS):
                for _ in range(min(issued[c], n.SLOTS)):
                    npu_dma_wait(f"dq_shim_y_{c}")


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default dqmm/config.toml")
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
    main("dqmm")
