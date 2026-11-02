#
# mm/iron/mm_design.py -- y = x W^T with bf16 W, W held in the mem tiles, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm designs. This file is the only place of the numbers.

  python3 <prog>_design.py [--config PATH]                 print the design (MLIR)
  python3 <prog>_design.py [--config PATH] --header PATH   write <prog>_params.hpp

mm has a program for each set of knobs (PROGRAMS below): K, GLU, W_BUFS and
SHARED. Each program has a small <prog>_design.py that calls main(<prog>).
The config (default mm/config.toml) has the model numbers: D, V_DIM, MOE_I.
The header of a program has its numbers in namespace <prog>. The host
(host/mm_seq.hpp) includes the headers.

The kernel is the panel kernel of dqmm (dqmm/kernel/dqmm_panel.hpp) with
BF16W 1: the W of mm is the output of dequant, bf16 in the MMAC order. The
panel numbers come from dqmm_design.add_panel_numbers. A *_cols program has
the kernel of the program without _cols (KERNEL): the two programs have the
same panel numbers.

This is the array of dqmm with the roles of x and W swapped in the mem tile.
An item is one round (core r: panel ROWS j + r) against W_REPLAYS L blocks.
Per column:

  shim MM2S SHIM_X --> mem S2MM 0: x in the order of the cores ([L block]
                       [K chunk][L_BLOCK rows][K_CHUNK]; the shim reorders),
                       a ring of X_DEPTH chunks. mem MM2S 0 sends each chunk
                       one time to each core (S2MM CT_S2MM_X).
  shim MM2S SHIM_W --> mem S2MM 1: the 4 panels of the round,
                       [core][K chunk][KB][N_TILE][K_INNER]. mem MM2S
                       MT_MM2S_W[r] sends the panel of core r W_REPLAYS
                       times (one time an L block) --> core r S2MM CT_S2MM_W.
                       W_BUFS panels a core.
  core r MM2S CT_MM2S_Y --> mem S2MM 2 + r --> mem MM2S 4 (core by core,
                       M tile by M tile) --> shim S2MM SHIM_Y

SHARED 1: x goes only through column 0. Its mem MM2S 0 feeds all 12 cores.
An item is then 3 rounds (one a column) against the same L blocks. SHARED 0
(*_cols): x goes through each column.

Locks (counting semaphores):
  core: x, q, y: prod (init 2: two slots) and cons (init 0)
  mem:  x: free (init X_DEPTH) and ready (init 0)
        w: free (init W_BUFS), ready (init 0) and held (init 0) per core
        y: free (init 2) and ready (init 0) per core
A W replay BD has the two locks or no lock. The first BD of a panel takes
the fill and holds it (ready -> held). The middle BDs have no lock. The last
BD frees it (held -> free).

The kernel does the core locks (the core body gives it CORE_LOCK_BASE + id).
There is no RTP: the core calls the kernel one time a panel, forever. The
core sets its ping-pong words to 0 (zero_int32) one time, before its loop.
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

# The panel numbers of the dqmm kernel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dqmm", "iron"))
from dqmm_design import add_panel_numbers  # noqa: E402

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: K of mm, mm_cols, mm_glu and mm_glu_cols."),
    "V_DIM": (int, "Input of out_proj: K of mm_k4096."),
    "MOE_I": (int, "Expert intermediate size: K of mm_k512 and mm_k512_cols."),
}

# The programs: the config key of K, the knobs, and the program of the kernel binary.
PROGRAMS = {
    "mm": dict(k="D", glu=0, w_bufs=2, shared=1, kernel="mm"),
    "mm_cols": dict(k="D", glu=0, w_bufs=2, shared=0, kernel="mm"),
    "mm_k4096": dict(k="V_DIM", glu=0, w_bufs=1, shared=1, kernel="mm_k4096"),
    "mm_glu": dict(k="D", glu=1, w_bufs=2, shared=1, kernel="mm_glu"),
    "mm_glu_cols": dict(k="D", glu=1, w_bufs=2, shared=0, kernel="mm_glu"),
    "mm_k512": dict(k="MOE_I", glu=0, w_bufs=2, shared=1, kernel="mm_k512"),
    "mm_k512_cols": dict(k="MOE_I", glu=0, w_bufs=2, shared=0, kernel="mm_k512"),
}

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 4096
MT_BDS = 16    # BDs of a mem tile channel
MT_ROW = 128   # int32 of a row of the W send (a mem tile wrap has 8 bits)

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


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(program, f"mm/iron/{program}_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", program, "The name of this program in the package.")
    n.add("KERNEL", knobs["kernel"], "The program of the kernel binary (<KERNEL>.o).")
    add_panel_numbers(n, getattr(n, knobs["k"]), knobs["glu"], 1, 2)
    n.add("SHARED", knobs["shared"], "1: x goes only through column 0; its mem tile feeds all cores.")
    n.add("W_BUFS", knobs["w_bufs"], "Panels of a core in the mem tile.")
    n.add("W_REPLAYS", 8, "L blocks of an item: the mem tile sends a panel this many times.")
    n.add("X_DEPTH", 4, "x chunks in the ring of the mem tile.")
    n.add("X_CHUNK_WORDS", n.L_BLOCK * n.K_CHUNK // 2, "int32 of an x chunk: L_BLOCK rows of a K chunk.")
    n.add("PANEL_WORDS", n.K_CHUNKS * n.CHUNK_WORDS, "int32 of the W of a panel.")
    assert 2 <= n.W_REPLAYS and n.W_BUFS * n.W_REPLAYS <= MT_BDS
    assert n.CHUNK_WORDS % MT_ROW == 0
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("GROUP_ROWS", n.L_BLOCK * n.W_REPLAYS, "L rows of an item (one W fill).")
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
    small_ty = vector(16, np.int32)                          # the w, scale and pick of the dequant: not used
    acc_ty = vector(2 * n.M * n.N_TILE, np.int32)            # two M tiles (a pipelined loop reads past)
    pp_ty = vector(n.PP_LEN, np.int32)
    x_l2_ty = vector(n.X_CHUNK_WORDS, np.int32)
    w_l2_ty = vector(n.PANEL_WORDS, np.int32)
    MT, P, WB, XD = n.M_TILES, n.W_REPLAYS, n.W_BUFS, n.X_DEPTH

    def core_tile(ct, c, r, panel, zero_int32):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        x = [buffer(ct, x_ty, name=f"mm_x{i}_{tag}") for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"mm_qw{i}_{tag}") for i in range(2)]
        y = [buffer(ct, y_ty, name=f"mm_y{i}_{tag}") for i in range(2)]
        w = buffer(ct, small_ty, name=f"mm_w_{tag}")
        acc = buffer(ct, acc_ty, name=f"mm_acc_{tag}")
        scale = buffer(ct, small_ty, name=f"mm_scale_{tag}")
        pick = buffer(ct, small_ty, name=f"mm_pick_{tag}")
        pp = buffer(ct, pp_ty, name=f"mm_pp_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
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

    def mem_tile(mt, c, has_x):
        """The mem tile of column c: x (has_x), W to the cores (each panel
        W_REPLAYS times), y from the cores."""
        rows = range(n.ROWS)
        w_l2 = [[buffer(mt, w_l2_ty, name=f"mm_mt_w{r}_{i}_{c}") for i in range(WB)] for r in rows]
        y_l2 = [[buffer(mt, y_ty, name=f"mm_mt_y{r}_{i}_{c}") for i in range(2)] for r in rows]
        w_free = [lock(mt, init=WB) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        w_held = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2) for _ in rows]
        y_ready = [lock(mt, init=0) for _ in rows]

        chains = []
        if has_x:
            # The x chunks come in the order of the cores: in and out as they are.
            x_l2 = [buffer(mt, x_l2_ty, name=f"mm_mt_x{i}_{c}") for i in range(XD)]
            x_free = lock(mt, init=XD)
            x_ready = lock(mt, init=0)
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_X, [Bd(b, x_free, x_ready) for b in x_l2]))
        chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_W,
                            [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(WB) for r in rows]))
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r,
                         [Bd(y_l2[r][i], y_free[r], y_ready[r]) for i in range(2)]) for r in rows]
        if has_x:
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(b, x_ready, x_free) for b in x_l2]))

        # A panel in rows of MT_ROW int32. A stride of 0 does not encode: P
        # BDs a buffer replay the panel.
        w_send = dict(sizes=(n.K_CHUNKS, n.CHUNK_WORDS // MT_ROW, MT_ROW), strides=(n.CHUNK_WORDS, MT_ROW, 1))

        def replay(r, i, j):
            if j == 0:
                return Bd(w_l2[r][i], w_ready[r], w_held[r], **w_send)
            if j == P - 1:
                return Bd(w_l2[r][i], w_held[r], w_free[r], **w_send)
            return Bd(w_l2[r][i], None, None, **w_send)

        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r], [replay(r, i, j) for i in range(WB) for j in range(P)])
                   for r in rows]
        # An L block: core by core, its M tiles.
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                            [Bd(y_l2[j // MT][j % MT], y_ready[j // MT], y_free[j // MT])
                             for j in range(n.ROWS * MT)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        args = [x_ty, x_ty, qw_ty, qw_ty, y_ty, y_ty, small_ty, acc_ty, small_ty, small_ty, pp_ty] + [np.int32] * 6
        obj = f"{n.KERNEL}.o"
        panel = external_func("dequant_mm_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)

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
            has_x = c == 0 or not n.SHARED
            x_src = mems[0] if n.SHARED else mems[c]
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, panel, zero_int32)
            mem_tile(mems[c], c, has_x)

            if has_x:
                dma_flow(shims[c], n.SHIM_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_W)
            for r in range(n.ROWS):
                dma_flow(x_src, MT_MM2S_X, cores[c][r], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_W[r], cores[c][r], CT_S2MM_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        # The host makes the sequence (host/mm_seq.hpp). With no sequence,
        # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default mm/config.toml")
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
    main("mm")
