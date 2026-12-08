#
# dqmm/iron/dqmm_mxwr_design.py -- design mxw, use-once / replay image: y = x W^T, x MX33, W packed MX33, y MX33 | bf16.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mxwr image (design mxw) (dqmm_mx_design.py with packed MX33 W: no Q4_K convert, no 32-row jobs). The only place of its numbers.

  python3 dqmm_mxwr_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mxwr_design.py [--config PATH] --header PATH   write dqmm_mxwr_params.hpp

y[L x N_out] = x[L x K] W^T. x: MX33 rows (32 k a block of 33 B = [E8M0][32 int8], 128 k = 132 B = 33 words).
W: packed MX33 tiles of 64 rows x 256 k ([kp 2][n 64][132 B], 16896 B; README "Design mxw"), sent as two pieces
(one per kp, 8448 B = CHUNK_BYTES here). y: MX33 rows (N_out % 128 == 0; GLU: h = bf16(bf16(silu(g)) u), N / 2 wide)
or bf16 rows (N % 64 == 0). One core unit computes 1 (bf16 y), 2 (plain MX33 y: 128 cols) or 4 (GLU MX33 y: 128 out
cols) 64-col W panels against one L block of 1 or 2 M tiles of 64 rows and streams the word-aligned output on Core MS0.
A core expands each piece into the leaf's ebs8 staging (kernel/asm/gen_expand_asm.py) and runs the mxint8 leaf.
Dataflow: as dqmm_mx (circuit flows; x broadcast to the 4 cores of a column, the existing reason: one x fill replayed
to all cores of the column).
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, flow, lock, mem,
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
    "K_PAD": (int, "Padding granule of K: K of a call is a multiple of it (a multiple of 512)."),
    "X_K": (int, "The largest K of a resident call (a multiple of K_PAD): K of the x store of the mem tile."),
    "X_ROWS": (int, "Rows of x in one mem tile block: 64 or 128 (1 or 2 M tiles of 64 rows)."),
    "STREAM_ROWS": (int, "Rows of x of the stream image dqmm_mxws (not used here)."),
}
MT_BYTES = 3 << 20
RTP_KC_BITS, RTP_MT_SHIFT, RTP_GLU_SHIFT, RTP_YBF_SHIFT, RTP_UNITS_SHIFT = 12, 12, 14, 15, 16
K_CHUNKS_MAX = (1 << RTP_KC_BITS) - 1
FIRST_ROW = 2
STACK_BYTES = 2560
CT_S2MM_X, CT_S2MM_W = 0, 1
MT_S2MM_X, MT_S2MM_W, MT_S2MM_Y0 = 0, 7, 2
MT_MM2S_X, MT_MM2S_W, MT_MM2S_Y = 0, (1, 2, 3, 5), 9
LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_GO = range(5)

# Explicit 128-B aligned Core L1 addresses (128 KiB total; 0..4096 holds stack + GLU_TBL/pp/rtp). The dqmm_mx map;
# 22528..27648 (the Q4_K convert scales) is free, a q slot holds an 8448 B piece in the old 9472 B slot:
W_ADDR = 4096
QW0_ADDR = 27648
X0_ADDR = 37120
QW1_ADDR = 54016
X1_ADDR = 63488
STAGE_ADDR = 81920
ACC_ADDR = 98304


def make_numbers(config):
    n = Numbers("dqmm_mxwr", "dqmm/iron/dqmm_mxwr_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "dqmm_mxwr", "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    if n.X_ROWS not in (64, 128):
        sys.exit(f"{config}: X_ROWS {n.X_ROWS} must be 64 or 128: the fp32 sums of 2 M tiles of 64 rows take 32 KB of L1")
    n.add("N_TILE", 64, "Output features of one W panel (W rows of a tile).")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("MX_BLOCK", 32, "Values of an MX33 block.")
    n.add("MX_BLOCK_BYTES", 33, "Bytes of an MX33 block of 32 values: [E8M0][32 int8].")
    n.add("PAIR_WORDS", 33, "int32 words of 4 MX33 blocks (128 values = 132 B).")
    n.add("TILE_BYTES", n.N_TILE * n.K_CHUNK * 33 // 32, "Bytes of a packed MX33 W tile (64 rows x 256 k).")
    n.add("PIECES", 2, "W pieces of a tile (one per kp, 128 k): the unit of every W transfer.")
    n.add("CHUNK_BYTES", n.TILE_BYTES // n.PIECES, "Bytes of a W piece [n 64][132 B] (8448 B).")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a W piece (2112).")
    n.add("W_STAGE_BYTES", n.N_TILE * n.K_CHUNK * 9 // 8, "Bytes of the expanded mxi_za ebs8 staging of a tile (18432 B).")
    n.add("M", 64, "Rows of an M tile (the leaf: 64 rows x 64 n).")
    n.add("M_TILES", n.X_ROWS // n.M, "M tiles of the largest L block.")
    n.add("X_K_CHUNKS", n.X_K // n.K_CHUNK, "K chunks of X_K.")
    n.add("CHUNK_X_WORDS", 2 * n.PAIR_WORDS, "int32 of one row of MX33 x in a 256-k chunk (8 blocks = 66 words).")
    n.add("X_SLOT_WORDS", n.M * n.CHUNK_X_WORDS, "int32 of a core x slot: [kp 2][row M][33 words] (4224 words = 16896 B).")
    n.add("STAGE_WORDS", 4096, "int32 of the core bf16 staging buffer (16384 B).")
    n.add("Y_MX_ROW_WORDS", n.PAIR_WORDS, "int32 per row of one MX33 core output unit (128 out cols = 33 words).")
    n.add("Y_BF16_ROW_WORDS", n.N_TILE // 2, "int32 per row of one bf16 core output unit (64 out cols = 32 words).")
    n.add("Y_MAX_ROW_WORDS", max(n.Y_MX_ROW_WORDS, n.Y_BF16_ROW_WORDS), "Max int32 per row of a core output unit (33 words).")
    n.add("RTP_KC_BITS", RTP_KC_BITS, "RTP word: bits of the K chunks of a panel.")
    n.add("RTP_MT_SHIFT", RTP_MT_SHIFT, "RTP word: shift of the M tiles (2 bits: 1..2).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word: shift of the GLU bit.")
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word: shift of the bf16-y bit (0: MX33 y).")
    n.add("RTP_UNITS_SHIFT", RTP_UNITS_SHIFT, "RTP word: shift of the output units of the call.")
    n.add("PP_IDX_Q", 0, "Index in the ping-pong buffer: the q slot of the next W piece.")
    n.add("PP_IDX_X", 1, "Index in the ping-pong buffer: the x slot of the next transfer.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_BUF_NAME", "dqmxw_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dqmxw_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XFREE_NAME", "dqmxw_mt_xfree", "The mem tile lock `x free` of column c.")
    n.add("MT_XREADY_NAME", "dqmxw_mt_xready", "The mem tile lock `x ready` of column c.")
    n.add("MT_YFREE_NAME", "dqmxw_mt_yfree", "The mem tile lock `y free` of column c, core r (_c_r).")
    n.add("MT_YREADY_NAME", "dqmxw_mt_yready", "The mem tile lock `y ready` of column c, core r (_c_r).")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM channel of x.")
    n.add("MT_S2MM_W", MT_S2MM_W, "Mem tile S2MM channel of W.")
    n.add("MT_S2MM_Y0", MT_S2MM_Y0, "Mem tile S2MM channel of y of core 0 (core r: + r).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channel of x.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y.")
    n.add("X_REPLAYS", 8, "Max mem tile replays of one x fill (1..8).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("SLOTS", 2, "Items in flight in a column (3 shim BDs each: x, W, y).")
    n.add("SHIM_X", 0, "Shim MM2S channel of x (AXI-MM interface 0).")
    n.add("SHIM_W", 2, "Shim MM2S channel of W (AXI-MM interface 1, BDs 16..31).")
    n.add("SHIM_Y", 1, "Shim S2MM channel of y (AXI-MM interface 1, BDs 16..31).")
    n.add("K_CHUNKS_MAX", K_CHUNKS_MAX, "The most K chunks of a call (the RTP word).")
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    need = 2 * n.X_ROWS * x_row * 4 + 2 * n.ROWS * n.CHUNK_BYTES + 2 * n.ROWS * n.M * n.Y_MAX_ROW_WORDS * 4
    if need > MT_BYTES:
        sys.exit(f"{config}: the mem tile cannot hold X_ROWS {n.X_ROWS} x X_K {n.X_K} of x ({need} B of {MT_BYTES}). Lower X_K or X_ROWS.")
    return n


def design(n):
    x_ty = vector(n.X_SLOT_WORDS, np.int32)
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    w_ty = vector(n.W_STAGE_BYTES // 4, np.int32)
    stage_ty = vector(n.STAGE_WORDS, np.int32)
    acc_ty = vector(n.M_TILES * n.M * n.N_TILE, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    x_l2_ty = vector(n.X_ROWS * x_row, np.int32)
    R = n.X_REPLAYS
    MT = n.M_TILES

    def core_tile(ct, c, r, panel, zero_int32):
        tag = f"{c}_{r}"
        w = buffer(ct, w_ty, name=f"dqmxw_w_{tag}", address=W_ADDR)
        qw = [buffer(ct, qw_ty, name=f"dqmxw_qw0_{tag}", address=QW0_ADDR),
              buffer(ct, qw_ty, name=f"dqmxw_qw1_{tag}", address=QW1_ADDR)]
        x = [buffer(ct, x_ty, name=f"dqmxw_x0_{tag}", address=X0_ADDR),
             buffer(ct, x_ty, name=f"dqmxw_x1_{tag}", address=X1_ADDR)]
        stage = buffer(ct, stage_ty, name=f"dqmxw_stage_{tag}", address=STAGE_ADDR)
        acc = buffer(ct, acc_ty, name=f"dqmxw_acc_{tag}", address=ACC_ADDR)
        pp = buffer(ct, pp_ty, name=f"dqmxw_pp_{tag}")
        rtp = buffer(ct, vector(1, np.int32), name=f"{n.RTP_BUF_NAME}_{tag}")
        go = lock(ct, lock_id=LOCK_GO, init=0, sym_name=f"{n.GO_LOCK_NAME}_{tag}")
        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                ids = [LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_GO]
                panel(rtp, x[0], x[1], qw[0], qw[1], stage, w, acc, pp, *[constant(CORE_LOCK_BASE + i) for i in ids])

        # x arrives as [row 64][kp 2][33 words]; L1 holds [kp 2][row 64][33 words]
        xs = dict(sizes=(n.M, 2, n.PAIR_WORDS), strides=(n.PAIR_WORDS, n.M * n.PAIR_WORDS, 1))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons, **xs) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(b, q_prod, q_cons) for b in qw]),
            ])

        return go

    def mem_tile(mt, c):
        rows = range(n.ROWS)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dqmxw_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dqmxw_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        yw = n.M * n.Y_MAX_ROW_WORDS
        y_l2 = [buffer(mt, vector(2 * yw, np.int32), name=f"dqmxw_mt_y{r}_{c}") for r in rows]
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0, sym_name=f"{n.MT_YREADY_NAME}_{c}_{r}") for r in rows]
        send = dict(length=MT * n.M * x_row, sizes=(n.X_K_CHUNKS, MT, n.M, n.CHUNK_X_WORDS),
                    strides=(n.CHUNK_X_WORDS, n.M * x_row, x_row, 1))
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r,
                         [Bd(y_l2[r], y_free[r], y_ready[r], offset=i * yw, length=yw) for i in range(2)])
                   for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r], [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)])
                   for r in rows]
        y_bds = []
        for j in range(2 * n.ROWS):
            r, t = divmod(j, 2)
            y_bds.append(Bd(y_l2[r], y_ready[r], y_free[r], offset=t * yw, length=yw))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        args = [vector(1, np.int32), x_ty, x_ty, qw_ty, qw_ty, stage_ty, w_ty, acc_ty, pp_ty] + [np.int32] * 5
        obj = "dqmm_mxw.o"
        panel = external_func("dqmm_mxw_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]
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
                core_tile(cores[c][r], c, r, panel, zero_int32)
            mem_tile(mems[c], c)
        # Broadcast 1-to-4 flows first so pathfinder routes them cleanly
        for c in range(n.COLS):
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_X, cores[c][r], CT_S2MM_X)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_W)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_W[r], cores[c][r], CT_S2MM_W)
                flow(cores[c][r], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        @runtime_sequence(vector(1, np.int32))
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
