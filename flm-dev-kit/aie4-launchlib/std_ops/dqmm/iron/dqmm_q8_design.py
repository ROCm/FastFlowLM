#
# dqmm/iron/dqmm_q8_design.py -- y = x W^T, x Q8_1, W Q4_K chunks, y Q8_1 | bf16, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_q8 design (replay / MoE-jobs / streamed-K image of dqmm_q8_1). This file is the only place of the numbers.

  python3 dqmm_q8_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_q8_design.py [--config PATH] --header PATH   write dqmm_q8_params.hpp
  python3 dqmm_q8_design.py [--config PATH] --trace-size N  the `make trace` build

y[L x N_out] = x[L x K] W^T. x: Q8_1 rows (288 B / 256 k = 72 int32 words, 32B-aligned).
W: Q4_K chunks of 64 rows x 256 k (9472 B, frozen format). y: Q8_1 rows (N_out % 256 == 0: 72 words per 256 cols;
GLU: h = bf16(bf16(silu(g)) u), N / 2 wide) or bf16 rows (N % 64 == 0: 32 words per 64 cols).
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, flow, lock, mem,
                              memtile_dma, packetflow, shim_dma_allocation, tile)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence, set_lock_value
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "K_PAD": (int, "Padding granule of K: K of a call is a multiple of it (an even number of Q4_K chunks)."),
    "X_K": (int, "The largest K of a resident call (a multiple of K_PAD): K of the x store of the mem tile."),
    "X_ROWS": (int, "Rows of x in one mem tile block: 64."),
    "STREAM_ROWS": (int, "Rows of x of the stream image dqmm_q8s (not used here)."),
    "INT8_GRP": (int, "Common-denominator INT8 scale group size for MMAC.i: 64, 128, or 256."),
}
MT_BYTES = 3 << 20
RTP_KC_BITS = 12
RTP_ROWS_SHIFT = 12   # 7 bits: out_rows (16, 32, or 64)
RTP_ROFF_SHIFT = 19   # 6 bits: row_off (0, 16, 32, 48)
RTP_PK32_SHIFT = 25   # 1 bit: 32-row packed 2-chunk job
RTP_GLU_SHIFT = 26    # 1 bit: GLU
RTP_YBF_SHIFT = 27    # 1 bit: bf16 y
K_CHUNKS_MAX = (1 << RTP_KC_BITS) - 1
FIRST_ROW = 2
STACK_BYTES = 1664
CT_S2MM_X, CT_S2MM_W = 0, 1
MT_S2MM_X, MT_S2MM_W, MT_S2MM_Y0 = 0, 7, 2
MT_MM2S_X, MT_MM2S_W, MT_MM2S_Y = 0, (1, 2, 3, 5), 9
LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_GO = range(5)

# Explicit 128-B aligned Core L1 addresses (128 KiB total; 0..2560 holds stack + GLU_TBL/pp/rtp):
W_ADDR = 2560        # 32768 B: dq_words bf16 W -> in-place W_STAGE int8 (<=17408 B); post-K gu_tmp (8192 B)
SCALE_ADDR = 35328   # 3072 B:  bf16 a_s[512] + fp32 c_s[512]; reused as dw_tmp / dx_tmp
PICK_ADDR = 38400    # 2048 B:  bf16 pick[32][32]
QW0_ADDR = 40448     # 9472 B:  Q4_K slot 0
QW1_ADDR = 49920     # 9472 B:  Q4_K slot 1
X0_ADDR = 59392      # 18432 B: Q8_1 x slot 0 -> in-place X_PACK (<=17408 B)
X1_ADDR = 77824      # 18432 B: Q8_1 x slot 1 -> in-place X_PACK (<=17408 B)
STAGE_ADDR = 96256   # 18432 B: Q8_1 y output tile (64 x 288 B) or bf16 y (64 x 128 B)
ACC_ADDR = 114688    # 16384 B: float acc_fp32[64][64] (ends at 131072 = 128 KiB)


def make_numbers(config):
    n = Numbers("dqmm_q8", "dqmm/iron/dqmm_q8_design.py")
    n.load_config(config, CONFIG)
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "dqmm_q8_1", "Package instance name under the images/ root.")
    n.add("PROGRAM", "dqmm_q8", "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    if n.X_ROWS != 64:
        sys.exit(f"{config}: X_ROWS {n.X_ROWS} must be 64 for dqmm_q8")
    if n.INT8_GRP not in (64, 128, 256):
        sys.exit(f"{config}: INT8_GRP {n.INT8_GRP} must be 64, 128, or 256")
    n.add("INT8_NG", 256 // n.INT8_GRP, "Common-denominator INT8 scale groups per 256-k chunk (4, 2, or 1).")
    n.add("INT8_STEPS", n.INT8_GRP // 64, "64-k MMAC.i steps per INT8 scale group (1, 2, or 4).")
    n.add("N_TILE", 64, "Output features of one Q4_K panel (W rows of a chunk).")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("K_INNER", 64, "k of one MMAC.i step.")
    n.add("Q8_GRP", 256, "Values of one 32B-aligned Q8_1 group.")
    n.add("Q8_GRP_BYTES", 288, "Bytes of one Q8_1 group: [256 int8][8 bf16 d][8 bf16 s].")
    n.add("Q8_GRP_WORDS", 72, "int32 words of one 288 B Q8_1 group.")
    n.add("CHUNK_BYTES", 9472, "Bytes of a Q4_K chunk.")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a Q4_K chunk.")
    n.add("CHUNK_S_OFF", 1024, "Byte offset of the bf16 S of the rows in a Q4_K chunk.")
    n.add("CHUNK_M_OFF", 1152, "Byte offset of the bf16 M of the rows in a Q4_K chunk.")
    n.add("CHUNK_QS_OFF", 1280, "Byte offset of the nibbles in a Q4_K chunk.")
    n.add("Q4_GROUPS", 8, "Groups of 32 k of a chunk.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the convert's picker matrix (bf16).")
    n.add("W_STAGE_BYTES", 16384 + n.INT8_NG * 256, "Bytes of an INT8 W_STAGE chunk (16640, 16896, or 17408 B).")
    n.add("W_BUF_BYTES", n.N_TILE * n.K_CHUNK * 2, "Bytes of the Core L1 W scratch buffer (32768 B for dq_words).")
    n.add("SCALE_BYTES", n.Q4_GROUPS * n.N_TILE * 6, "Bytes of the convert scales: bf16 a and fp32 c (3072 B).")
    n.add("M", 64, "Rows of an M tile (the leaf: 64 rows x 64 n).")
    n.add("M_TILES", 1, "M tiles of an L block.")
    n.add("X_K_CHUNKS", n.X_K // n.K_CHUNK, "K chunks of X_K.")
    n.add("CHUNK_X_WORDS", n.Q8_GRP_WORDS, "int32 of one row of Q8_1 x in a 256-k chunk (72 words = 288 B).")
    n.add("X_SLOT_WORDS", n.M * n.CHUNK_X_WORDS, "int32 of a core x slot: [row 64][72 words] (4608 words = 18432 B).")
    n.add("STAGE_WORDS", n.M * n.Q8_GRP_WORDS, "int32 of the core Q8_1 output staging buffer (4608 words = 18432 B).")
    n.add("ACC_WORDS", n.M * n.N_TILE, "int32 of the core fp32 [64][64] accumulator buffer (4096 words = 16384 B).")
    n.add("Y_Q8_ROW_WORDS", n.Q8_GRP_WORDS, "int32 per row of one Q8_1 core output unit (256 out cols = 72 words).")
    n.add("Y_BF16_ROW_WORDS", n.N_TILE // 2, "int32 per row of one bf16 core output unit (64 out cols = 32 words).")
    n.add("Y_MAX_ROW_WORDS", max(n.Y_Q8_ROW_WORDS, n.Y_BF16_ROW_WORDS), "Max int32 per row of a core output unit (72 words).")
    n.add("RTP_KC_BITS", RTP_KC_BITS, "RTP word 0: bits of K chunks.")
    n.add("RTP_ROWS_SHIFT", RTP_ROWS_SHIFT, "RTP word 0: shift of out_rows (7 bits: 16, 32, 64).")
    n.add("RTP_ROFF_SHIFT", RTP_ROFF_SHIFT, "RTP word 0: shift of row_off (6 bits: 0, 16, 32, 48).")
    n.add("RTP_PK32_SHIFT", RTP_PK32_SHIFT, "RTP word 0: shift of packed 32-row job bit.")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word 0: shift of GLU bit.")
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word 0: shift of bf16-y bit.")
    n.add("RTP_IDX_CFG", 0, "Index in RTP buffer: config word.")
    n.add("RTP_IDX_UNITS", 1, "Index in RTP buffer: output units.")
    n.add("PP_IDX_Q", 0, "Index in the ping-pong buffer: next Q4_K slot.")
    n.add("PP_IDX_X", 1, "Index in the ping-pong buffer: next x slot.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_BUF_NAME", "dqq8_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dqq8_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XFREE_NAME", "dqq8_mt_xfree", "The mem tile lock `x free` of column c.")
    n.add("MT_XREADY_NAME", "dqq8_mt_xready", "The mem tile lock `x ready` of column c.")
    n.add("MT_YFREE_NAME", "dqq8_mt_yfree", "The mem tile lock `y free` of column c, core r (_c_r).")
    n.add("MT_YREADY_NAME", "dqq8_mt_yready", "The mem tile lock `y ready` of column c, core r (_c_r).")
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
    n.add("TRACE_K", int(os.environ.get("TRACE_K", 2048)), "K of the traced jobs call.")
    n.add("TRACE_N", int(os.environ.get("TRACE_N", 2048)), "N of the traced jobs call.")
    n.add("TRACE_GLU", int(os.environ.get("TRACE_GLU", 0)), "GLU of the traced jobs call.")
    n.add("TRACE_JOBS", int(os.environ.get("TRACE_JOBS", 6)), "Jobs of 64 rows of the traced call.")
    n.add("K_CHUNKS_MAX", K_CHUNKS_MAX, "The most K chunks of a call (the RTP word).")
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    need = 2 * n.X_ROWS * x_row * 4 + 2 * n.ROWS * n.CHUNK_BYTES + 2 * n.ROWS * n.M * n.Y_MAX_ROW_WORDS * 4
    if need > MT_BYTES:
        sys.exit(f"{config}: the mem tile cannot hold X_ROWS {n.X_ROWS} x X_K {n.X_K} of x ({need} B of {MT_BYTES}).")
    return n


def design(n, trace_size=0):
    x_ty = vector(n.X_SLOT_WORDS, np.int32)
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    w_ty = vector(n.W_BUF_BYTES // 4, np.int32)
    stage_ty = vector(n.STAGE_WORDS, np.int32)
    acc_ty = vector(n.ACC_WORDS, np.int32)
    scale_ty = vector(n.SCALE_BYTES // 4, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(2, np.int32)
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    x_l2_ty = vector(n.X_ROWS * x_row, np.int32)
    tr_sub = 8 if n.TRACE_GLU else 4
    tr_units_round = n.ROWS * tr_sub * n.N_TILE
    R_units = max(1, min(n.X_REPLAYS // tr_sub, n.TRACE_N // tr_units_round)) if trace_size else 1
    R = R_units * tr_sub if trace_size else n.X_REPLAYS

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        w = buffer(ct, w_ty, name=f"dqq8_w_{tag}", address=W_ADDR)
        scale = buffer(ct, scale_ty, name=f"dqq8_scale_{tag}", address=SCALE_ADDR)
        pick = buffer(ct, pick_ty, name=f"dqq8_pick_{tag}", address=PICK_ADDR)
        qw = [buffer(ct, qw_ty, name=f"dqq8_qw0_{tag}", address=QW0_ADDR),
              buffer(ct, qw_ty, name=f"dqq8_qw1_{tag}", address=QW1_ADDR)]
        x = [buffer(ct, x_ty, name=f"dqq8_x0_{tag}", address=X0_ADDR),
             buffer(ct, x_ty, name=f"dqq8_x1_{tag}", address=X1_ADDR)]
        stage = buffer(ct, stage_ty, name=f"dqq8_stage_{tag}", address=STAGE_ADDR)
        acc = buffer(ct, acc_ty, name=f"dqq8_acc_{tag}", address=ACC_ADDR)
        pp = buffer(ct, pp_ty, name=f"dqq8_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=f"{n.RTP_BUF_NAME}_{tag}")
        go = lock(ct, lock_id=LOCK_GO, init=0, sym_name=f"{n.GO_LOCK_NAME}_{tag}")
        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            make_pick(pick)
            for _ in range_(sys.maxsize):
                ids = [LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_GO]
                panel(rtp, x[0], x[1], qw[0], qw[1], stage, w, acc, scale, pick, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in ids])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(b, q_prod, q_cons) for b in qw]),
            ])

        return go

    tr_xr = n.TRACE_K // n.K_CHUNK * n.CHUNK_X_WORDS if trace_size else x_row
    mt_mm2s_y = 4 if trace_size else MT_MM2S_Y
    mt_s2mm_w = 1 if trace_size else MT_S2MM_W
    shim_w = 1 if trace_size else n.SHIM_W
    shim_y = 0 if trace_size else n.SHIM_Y

    def mem_tile(mt, c):
        rows = range(n.ROWS)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dqq8_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dqq8_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        yw = n.M * n.Y_MAX_ROW_WORDS
        y_l2 = [buffer(mt, vector(2 * yw, np.int32), name=f"dqq8_mt_y{r}_{c}") for r in rows]
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0, sym_name=f"{n.MT_YREADY_NAME}_{c}_{r}") for r in rows]
        xr = tr_xr if trace_size else x_row
        kc_send = (n.TRACE_K // n.K_CHUNK) if trace_size else n.X_K_CHUNKS
        send = dict(length=n.M * xr, sizes=(kc_send, 1, n.M, n.CHUNK_X_WORDS),
                    strides=(n.CHUNK_X_WORDS, n.M * xr, xr, 1))
        fill = dict(length=n.M * xr) if trace_size else {}
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R, **fill) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, mt_s2mm_w, [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r,
                         [Bd(y_l2[r], y_free[r], y_ready[r], offset=i * yw, length=yw) for i in range(2)])
                   for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r], [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)])
                   for r in rows]
        y_bds = []
        for j in ([0, 2, 4, 6, 1, 3, 5, 7] if trace_size else range(2 * n.ROWS)):
            r, t = divmod(j, 2)
            y_bds.append(Bd(y_l2[r], y_ready[r], y_free[r], offset=t * yw, length=yw))
        chains.append(Chain(DMAChannelDir.MM2S, mt_mm2s_y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        args = [rtp_ty, x_ty, x_ty, qw_ty, qw_ty, stage_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 5
        obj = "dqmm_q8.o"
        panel = external_func("dqmm_q8_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)
        go = [[None] * n.ROWS for _ in range(n.COLS)]
        for c in range(n.COLS):
            for r in range(n.ROWS):
                go[c][r] = core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)
        for c in range(n.COLS):
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_X, cores[c][r], CT_S2MM_X)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], shim_w, mems[c], mt_s2mm_w)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_W[r], cores[c][r], CT_S2MM_W)
                flow(cores[c][r], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y0 + r)
            dma_flow(mems[c], mt_mm2s_y, shims[c], shim_y)

        if not trace_size:
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(here, "..", "configs", "q8_1.toml"))
    ap.add_argument("--header")
    ap.add_argument("--trace-size", type=int, default=0)
    args = ap.parse_args()
    n = make_numbers(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(n, args.trace_size)
        if not ctx.module.operation.verify():
            sys.exit("MLIR verification failed")
        print(ctx.module)


if __name__ == "__main__":
    main()
