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
dqmm/config.toml) has the model numbers: D, V_DIM, MOE_I. The header of a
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

Locks (counting semaphores):
  core: x, q, y: prod (init 2: two slots) and cons (init 0)
  mem:  x: free (init 2 X_REPLAYS: a fill takes X_REPLAYS) and ready (init 0)
        w, y: free (init 2) and ready (init 0) per core

The kernel does the core locks (the core body gives it CORE_LOCK_BASE + id).
There is no RTP: the core calls the kernel one time a panel, forever.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_Y is the y slot (0 or 1)
of the next M tile. The core sets the words to 0 (zero_int32) one time,
before its loop. The x and q slots go back to slot 0 at the end of each
panel: K_CHUNKS is even.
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
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: K of dqmm, dqmm_ab, dqmm_glu and dqmm_glu_m1."),
    "V_DIM": (int, "Input of out_proj: K of dqmm_k4096."),
    "MOE_I": (int, "Expert intermediate size: K of dqmm_k512 and dqmm_k512_m1."),
}

# The programs: the config key of K, and the knobs.
PROGRAMS = {
    "dqmm": dict(k="D", glu=0, bf16w=0, m_tiles=2),
    "dqmm_ab": dict(k="D", glu=0, bf16w=1, m_tiles=2),
    "dqmm_glu": dict(k="D", glu=1, bf16w=0, m_tiles=2),
    "dqmm_glu_m1": dict(k="D", glu=1, bf16w=0, m_tiles=1),
    "dqmm_k4096": dict(k="V_DIM", glu=0, bf16w=0, m_tiles=2),
    "dqmm_k512": dict(k="MOE_I", glu=0, bf16w=0, m_tiles=2),
    "dqmm_k512_m1": dict(k="MOE_I", glu=0, bf16w=0, m_tiles=1),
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


def add_chunk_numbers(n):
    """Add the numbers of the MMAC tile and of the Q4_K chunk. The dequant
    (kernel/dqmm_dequant.hpp) uses them. dequant and mm also call this."""
    n.add("N_TILE", 64, "Output features of a panel (W rows of a chunk).")
    n.add("K_INNER", 32, "k of an MMAC step.")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("KB", n.K_CHUNK // n.K_INNER, "MMAC steps of a chunk.")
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


def add_panel_numbers(n, k_total, glu, bf16w, m_tiles):
    """Add the numbers of the panel kernel (kernel/dqmm_panel.hpp). mm also
    calls this."""
    n.add("K_TOTAL", k_total, "K: bf16 in a row of x.")
    n.add("GLU", glu, "1: a panel is N_TILE / 2 gate rows over N_TILE / 2 up rows; y is h = silu(g) u.")
    n.add("BF16W", bf16w, "1: W is bf16 in the MMAC order [K chunk][KB][N_TILE][K_INNER]; no dequant.")
    n.add("M_TILES", m_tiles, "M tiles in an L block.")
    add_chunk_numbers(n)
    n.add("M", 32, "Rows of an M tile.")
    n.add("K_CHUNKS", n.K_TOTAL // n.K_CHUNK, "W chunks of a panel.")
    n.add("L_BLOCK", n.M * n.M_TILES, "Rows of an L block.")
    n.add("N_OUT", n.N_TILE // 2 if n.GLU else n.N_TILE, "y columns of a panel.")
    n.add("CHUNK_WORDS", n.WB_CHUNK_WORDS if n.BF16W else n.Q4_CHUNK_WORDS, "int32 of a W chunk.")
    assert n.K_TOTAL % (2 * n.K_CHUNK) == 0, "K_CHUNKS must be even: the x and q slots go back to 0 each panel"
    assert n.M_TILES in (1, 2)
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_Y", 0, "Index in the ping-pong buffer: the y slot of the next M tile.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(program, f"dqmm/iron/{program}_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", program, "The name of this program in the package.")
    add_panel_numbers(n, getattr(n, knobs["k"]), knobs["glu"], knobs["bf16w"], knobs["m_tiles"])
    n.add("X_REPLAYS", 1 if n.BF16W else 2, "Rounds of an item: the mem tile sends an x fill this many times.")
    assert 0 < 2 * n.X_REPLAYS <= 0x3F, "the x free lock counts 2 X_REPLAYS"
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("SLOTS", 4, "Items in flight in a column (3 shim BDs each: x, W, y).")
    # Shim DMA channels
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    return n


def design(n):
    x_ty = vector(n.M * n.K_CHUNK // 2, np.int32)            # one M tile of a K chunk
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    y_ty = vector(n.M * n.N_OUT // 2, np.int32)              # one M tile of the panel's y
    small = 16                                               # an unused buffer (BF16W)
    w_ty = vector(small if n.BF16W else n.N_TILE * n.K_CHUNK // 2, np.int32)
    acc_ty = vector(2 * n.M * n.N_TILE, np.int32)            # two M tiles (a pipelined loop reads past)
    scale_ty = vector(small if n.BF16W else n.SCALE_WORDS, np.int32)
    pick_ty = vector(small if n.BF16W else n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    x_l2_ty = vector(n.L_BLOCK * n.K_TOTAL // 2, np.int32)
    R, MT = n.X_REPLAYS, n.M_TILES
    x_row, x_chunk = n.K_TOTAL // 2, n.K_CHUNK // 2

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        x = [buffer(ct, x_ty, name=f"dq_x{i}_{tag}") for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"dq_qw{i}_{tag}") for i in range(2)]
        y = [buffer(ct, y_ty, name=f"dq_y{i}_{tag}") for i in range(2)]
        w = buffer(ct, w_ty, name=f"dq_w_{tag}")
        acc = buffer(ct, acc_ty, name=f"dq_acc_{tag}")
        scale = buffer(ct, scale_ty, name=f"dq_scale_{tag}")
        pick = buffer(ct, pick_ty, name=f"dq_pick_{tag}")
        pp = buffer(ct, pp_ty, name=f"dq_pp_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            if not n.BF16W:
                make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a panel
                panel(x[0], x[1], qw[0], qw[1], y[0], y[1], w, acc, scale, pick, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in
                        (LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS)])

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
        x_l2 = [buffer(mt, x_l2_ty, name=f"dq_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dq_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        y_l2 = [[buffer(mt, y_ty, name=f"dq_mt_y{r}_{i}_{c}") for i in range(2)] for r in rows]
        # A fill takes R: it waits for the last send of the old contents.
        x_free = lock(mt, init=2 * R)
        x_ready = lock(mt, init=0)
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2) for _ in rows]
        y_ready = [lock(mt, init=0) for _ in rows]

        # One send is the x of one panel in the order of the core:
        # K chunk, M tile, M rows of K_CHUNK.
        send = dict(length=n.L_BLOCK * x_row, sizes=(n.K_CHUNKS, MT, n.M, x_chunk),
                    strides=(x_chunk, n.M * x_row, x_row, 1))
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W,
                  [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r,
                         [Bd(y_l2[r][i], y_free[r], y_ready[r]) for i in range(2)]) for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X,
                            [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r],
                         [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)]) for r in rows]
        # The M tiles of a core in a row, core by core. A core uses its two
        # slots in turn: with one M tile a panel, the chain is two rounds.
        y_bds = []
        for j in range(2 * n.ROWS):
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
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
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
                dma_flow(mems[c], MT_MM2S_W[r], cores[c][r], CT_S2MM_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        # The host makes the sequence (host/dqmm_seq.hpp). With no sequence,
        # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default dqmm/config.toml")
    ap.add_argument("--header", metavar="PATH", help=f"write {program}_params.hpp to PATH, not the design")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config)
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
    main("dqmm")
