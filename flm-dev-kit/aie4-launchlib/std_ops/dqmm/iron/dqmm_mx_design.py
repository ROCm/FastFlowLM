#
# dqmm_mxint8/iron/dqmm_mx_design.py -- y = x W^T, x MXINT8, W Q4_K chunks, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mx design (the run-time image of ../dqmm/iron/dqmm_design.py with an MXINT8 x). This file is the only place of the numbers.

  python3 dqmm_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mx_design.py [--config PATH] --header PATH   write dqmm_mx_params.hpp

y[L x N] = x[L x K] W^T. x: MX36 rows (32 k a unit of 36 B = 4 x [E][8 int8], K * 36 / 32 B a row).
W: Q4_K chunks of 64 rows x 256 k (9472 B, frozen format). y: MX36 rows (N * 36 / 32 B; GLU: h = bf16(bf16(silu(g)) u), N / 2 wide).
A kernel call is one panel (64 output features) against one L block of 1 or 2 M tiles of 64 rows. For each K chunk the core
converts the Q4_K chunk to MXINT8 (W36, 18432 B, kernel/dqmm_mx.cc) and runs the MX MMAC leaf (kernel/asm/mx_leaf.s) for each
M tile; the fp32 sums stay in L1. The call sets K, M tiles and GLU (RTP word, mem tile words: host/dqmm_mxint8_seq.hpp).

Per column (as dqmm):
  shim MM2S SHIM_X --> mem S2MM 0: x, one L block (or one K part of it) a fill; mem MM2S 0 sends it up to X_REPLAYS times to
                       each core: [K chunk][M tile][row 64][72 words]; the core S2MM BD writes it as [step 4][row 64][18 words]
                       (the leaf pops 144 B = one 64-k step of 2 rows)
  shim MM2S SHIM_W --> mem S2MM 1: W [round][K chunk][core] --> mem MM2S MT_MM2S_W[r] --> core r
  core r MM2S 0 --> mem S2MM 2 + r --> mem MM2S 4 (core by core, M tile by M tile) --> shim S2MM SHIM_Y
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, lock, mem,
                              memtile_dma, packetflow, tile)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "K_PAD": (int, "Padding granule of K: K of a call is a multiple of it (an even number of Q4_K chunks)."),
    "X_K": (int, "The largest K of a call (a multiple of K_PAD): K of the x store of the mem tile."),
    "X_ROWS": (int, "Rows of x in one mem tile block: 64 or 128 (1 or 2 M tiles of 64 rows)."),
    "STREAM_ROWS": (int, "Rows of x of the stream image dqmm_mxs (not used here)."),
    "AB_K": (int, "K of the alpha | beta panel (not used here)."),
}
MT_BYTES = 3 << 20
RTP_KC_BITS, RTP_MT_SHIFT, RTP_GLU_SHIFT, RTP_PANELS_SHIFT = 12, 12, 14, 15  # RTP word: chunks | M tiles | GLU | panels
K_CHUNKS_MAX = (1 << RTP_KC_BITS) - 1
FIRST_ROW = 2
STACK_BYTES = 4096
CT_S2MM_X, CT_S2MM_W, CT_MM2S_Y = 0, 1, 0
MT_S2MM_X, MT_S2MM_W, MT_S2MM_Y0 = 0, 1, 2
MT_MM2S_X, MT_MM2S_W, MT_MM2S_Y = 0, (1, 2, 3, 5), 4
LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO = range(7)


def make_numbers(config):
    n = Numbers("dqmm_mx", "dqmm_mxint8/iron/dqmm_mx_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "dqmm_mx", "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    if n.X_ROWS not in (64, 128):
        sys.exit(f"{config}: X_ROWS {n.X_ROWS} must be 64 or 128: the fp32 sums of 2 M tiles of 64 rows take 32 KB of L1")
    n.add("N_TILE", 64, "Output features of a panel (W rows of a chunk).")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("MX_BLOCK", 32, "Values of an MX block.")
    n.add("MX_BLOCK_BYTES", 36, "Bytes of an MX36 unit of 32 values: 4 x [E][8 int8].")
    n.add("CHUNK_BYTES", 9472, "Bytes of a Q4_K chunk.")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a Q4_K chunk.")
    n.add("CHUNK_S_OFF", 1024, "Byte offset of the bf16 S of the rows in a Q4_K chunk.")
    n.add("CHUNK_M_OFF", 1152, "Byte offset of the bf16 M of the rows in a Q4_K chunk.")
    n.add("CHUNK_QS_OFF", 1280, "Byte offset of the nibbles in a Q4_K chunk.")
    n.add("Q4_GROUPS", 8, "Groups of 32 k of a chunk.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the convert's picker matrix (bf16).")
    n.add("W36_BYTES", n.N_TILE * n.K_CHUNK * 9 // 8, "Bytes of a converted chunk: [step 4][n 64][2 units][36 B].")
    n.add("SCALE_BYTES", n.Q4_GROUPS * n.N_TILE * 6, "Bytes of the convert scales: bf16 a and fp32 c for each group and row.")
    n.add("M", 64, "Rows of an M tile (the leaf: 64 rows x 64 n).")
    n.add("M_TILES", n.X_ROWS // n.M, "M tiles of the largest L block.")
    n.add("X_K_CHUNKS", n.X_K // n.K_CHUNK, "K chunks of X_K.")
    n.add("CHUNK_X_WORDS", n.K_CHUNK * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4, "int32 of one row of x in a K chunk (8 blocks).")
    n.add("STEP_WORDS", n.CHUNK_X_WORDS // 4, "int32 of one row of x in a 64-k step (2 units).")
    n.add("X_SLOT_WORDS", n.M * n.CHUNK_X_WORDS, "int32 of a core x slot: one M tile of a K chunk, [step 4][row M][STEP_WORDS].")
    n.add("N_OUT", n.N_TILE, "y columns of a core y slot.")
    n.add("Y_ROW_WORDS", n.N_OUT * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4, "int32 of a y row of a panel (2 MX36 units; GLU: [h36][h36]).")
    n.add("RTP_KC_BITS", RTP_KC_BITS, "RTP word: bits of the K chunks of a panel.")
    n.add("RTP_MT_SHIFT", RTP_MT_SHIFT, "RTP word: shift of the M tiles (2 bits).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word: shift of the GLU bit.")
    n.add("RTP_PANELS_SHIFT", RTP_PANELS_SHIFT, "RTP word: shift of the panels of the call.")
    n.add("Y_SLOTS", 2, "y slots of a core.")
    n.add("PP_IDX_Y", 0, "Index in the ping-pong buffer: the y slot of the next M tile.")
    n.add("PP_IDX_Q", 1, "Index in the ping-pong buffer: the Q4_K slot of the next chunk.")
    n.add("PP_IDX_X", 2, "Index in the ping-pong buffer: the x slot of the next transfer.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_BUF_NAME", "dqmx_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dqmx_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XFREE_NAME", "dqmx_mt_xfree", "The mem tile lock `x free` of column c.")
    n.add("MT_XREADY_NAME", "dqmx_mt_xready", "The mem tile lock `x ready` of column c.")
    n.add("MT_YFREE_NAME", "dqmx_mt_yfree", "The mem tile lock `y free` of column c, core r (_c_r).")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM channel of x.")
    n.add("MT_S2MM_Y0", MT_S2MM_Y0, "Mem tile S2MM channel of y of core 0 (core r: + r).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channel of x.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y.")
    n.add("X_REPLAYS", 2, "Most rounds of an item: the mem tile sends an x fill up to this many times (the call picks 1 or 2).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("SLOTS", 2, "Items in flight in a column (3 shim BDs each: x, W, y).")
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    n.add("K_CHUNKS_MAX", K_CHUNKS_MAX, "The most K chunks of a call (the RTP word).")
    x_row = n.X_K * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4
    need = 2 * n.X_ROWS * x_row * 4 + 2 * n.ROWS * n.CHUNK_BYTES + 2 * n.ROWS * n.M * n.Y_ROW_WORDS * 4
    if need > MT_BYTES:
        sys.exit(f"{config}: the mem tile cannot hold X_ROWS {n.X_ROWS} x X_K {n.X_K} of x ({need} B of {MT_BYTES}). Lower X_K or X_ROWS.")
    return n


def design(n):
    x_ty = vector(n.X_SLOT_WORDS, np.int32)
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    y_ty = vector(n.M * n.Y_ROW_WORDS, np.int32)
    w_ty = vector(n.W36_BYTES // 4, np.int32)
    acc_ty = vector(n.M_TILES * n.M * n.N_TILE, np.int32)
    scale_ty = vector(n.SCALE_BYTES // 4, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    x_row = n.X_K * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4  # int32 of a row of x in DDR and in the mem tile
    x_l2_ty = vector(n.X_ROWS * x_row, np.int32)
    R, MT = n.X_REPLAYS, n.M_TILES

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        # 128 B aligned buffers first (the leaf's acc and FIFO data), the small ones last
        acc = buffer(ct, acc_ty, name=f"dqmx_acc_{tag}")
        w = buffer(ct, w_ty, name=f"dqmx_w_{tag}")
        x = [buffer(ct, x_ty, name=f"dqmx_x{i}_{tag}") for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"dqmx_qw{i}_{tag}") for i in range(2)]
        y = [buffer(ct, y_ty, name=f"dqmx_y{i}_{tag}") for i in range(n.Y_SLOTS)]
        scale = buffer(ct, scale_ty, name=f"dqmx_scale_{tag}")
        pick = buffer(ct, pick_ty, name=f"dqmx_pick_{tag}")
        pp = buffer(ct, pp_ty, name=f"dqmx_pp_{tag}")
        rtp = buffer(ct, vector(1, np.int32), name=f"{n.RTP_BUF_NAME}_{tag}")
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=f"{n.GO_LOCK_NAME}_{tag}")
        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=n.Y_SLOTS)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a panel
                ids = [LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO]
                panel(rtp, x[0], x[1], qw[0], qw[1], y[0], y[1], w, acc, scale, pick, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in ids])

        # x arrives as [row 64][step 4][18 words]; L1 holds it as [step 4][row 64][18 words]
        xs = dict(sizes=(n.M, 4, n.STEP_WORDS), strides=(n.STEP_WORDS, n.M * n.STEP_WORDS, 1))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons, **xs) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(b, q_prod, q_cons) for b in qw]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod) for b in y]),
            ])

    def mem_tile(mt, c):
        rows = range(n.ROWS)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dqmx_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dqmx_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        y_l2 = [[buffer(mt, y_ty, name=f"dqmx_mt_y{r}_{i}_{c}") for i in range(2)] for r in rows]
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0) for _ in rows]
        # One send: K chunk, M tile, row, the 72 words of the row in the chunk. The call sets the length and the row / tile steps.
        send = dict(length=n.X_ROWS * x_row, sizes=(n.X_K_CHUNKS, MT, n.M, n.CHUNK_X_WORDS),
                    strides=(n.CHUNK_X_WORDS, n.M * x_row, x_row, 1))
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r, [Bd(y_l2[r][i], y_free[r], y_ready[r]) for i in range(2)])
                   for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r], [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)])
                   for r in rows]
        # y: BD j = core j / 2, tile j % 2 (8 BDs); the call sets the next-BD fields for 1 or 2 M tiles
        y_bds = []
        for j in range(2 * n.ROWS):
            r, t = divmod(j, 2)
            y_bds.append(Bd(y_l2[r][t], y_ready[r], y_free[r]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        args = [vector(1, np.int32), x_ty, x_ty, qw_ty, qw_ty, y_ty, y_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 7
        obj = "dqmm_mx.o"
        panel = external_func("dqmm_mx_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]
        # task-complete tokens of each column to the controller of column 0 (single uC)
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

        @runtime_sequence(vector(1, np.int32))  # the host makes the sequence (host/dqmm_mxint8_seq.hpp)
        def _(_unused):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    args = ap.parse_args()
    n = make_numbers(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(n)
        res = ctx.module.operation.verify()
        if res is not True:
            sys.exit(f"verify: {res}")
        print(ctx.module)


if __name__ == "__main__":
    main()
