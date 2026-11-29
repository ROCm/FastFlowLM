#
# dqmm/mxint8/iron/dqmm_mx_design.py -- y = x W^T, x MXINT8, W Q4_K chunks, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mx design (the run-time image of dqmm/bf16/iron/dqmm_design.py with an MXINT8 x). This file is the only place of the numbers.

  python3 dqmm_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mx_design.py [--config PATH] --header PATH   write dqmm_mx_params.hpp
  python3 dqmm_mx_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the trace units of
                                                           cores 0, 1 of column 0 and its mem tile, one jobs call (TRACE_*)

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
    "X_K": (int, "The largest K of a call (a multiple of K_PAD): K of the x store of the mem tile."),
    "X_ROWS": (int, "Rows of x in one mem tile block: 64 or 128 (1 or 2 M tiles of 64 rows)."),
    "STREAM_ROWS": (int, "Rows of x of the stream image dqmm_mxs (not used here)."),
}
MT_BYTES = 3 << 20
RTP_KC_BITS, RTP_MT_SHIFT, RTP_GLU_SHIFT, RTP_YBF_SHIFT, RTP_PANELS_SHIFT = 12, 12, 14, 15, 16  # RTP word: chunks | M tiles | GLU | bf16 y | panels
K_CHUNKS_MAX = (1 << RTP_KC_BITS) - 1
FIRST_ROW = 2
STACK_BYTES = 4096
CT_S2MM_X, CT_S2MM_W, CT_MM2S_Y = 0, 1, 0
MT_S2MM_X, MT_S2MM_W, MT_S2MM_Y0 = 0, 1, 2
MT_MM2S_X, MT_MM2S_W, MT_MM2S_Y = 0, (1, 2, 3, 5), 4
LOCK_X_PROD, LOCK_X_CONS, LOCK_Q_PROD, LOCK_Q_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO = range(7)


def make_numbers(config):
    n = Numbers("dqmm_mx", "dqmm_mxint8/iron/dqmm_mx_design.py")
    n.load_config(config, CONFIG, optional={"AB_K": (int, 2048, "K of dqmm_ab_mx / dqmm_ab_n (optional, default 2048)."), "EPS": (float, 1e-6, "Epsilon of dqmm_ab_n RMS norm.")})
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
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word: shift of the bf16-y bit (0: MX36 y).")
    n.add("RTP_PANELS_SHIFT", RTP_PANELS_SHIFT, "RTP word: shift of the panels of the call.")
    n.add("HALF_Y_BF16_WORDS", n.M // 2 * n.N_OUT // 2, "int32 of a bf16 y half (32 rows of 64 bf16): one core y slot.")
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
    n.add("X_REPLAYS", 8, "Most rounds of an item: the mem tile sends an x fill up to this many times (the call picks 1..8).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("MT_Y_BF16_BD0", 2 * n.ROWS, "Mem tile MM2S y BD of core 0 in a bf16-y call (BD MT_Y_BF16_BD0 + j: core j / 2).")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("SLOTS", 2, "Items in flight in a column (3 shim BDs each: x, W, y).")
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    # make trace (host/trace_dqmm_mxint8.cpp): one jobs call (dqmm_mxint8::jobs) of TRACE_JOBS jobs of 64 rows
    n.add("TRACE_K", int(os.environ.get("TRACE_K", 2048)), "K of the traced jobs call (env TRACE_K; default: gate|up).")
    n.add("TRACE_N", int(os.environ.get("TRACE_N", 1024)), "N of the traced jobs call (env TRACE_N).")
    n.add("TRACE_GLU", int(os.environ.get("TRACE_GLU", 1)), "GLU of the traced jobs call (env TRACE_GLU).")
    n.add("TRACE_JOBS", int(os.environ.get("TRACE_JOBS", 6)), "Jobs of 64 rows of the traced call (env TRACE_JOBS).")
    n.add("K_CHUNKS_MAX", K_CHUNKS_MAX, "The most K chunks of a call (the RTP word).")
    x_row = n.X_K * n.MX_BLOCK_BYTES // n.MX_BLOCK // 4
    need = 2 * n.X_ROWS * x_row * 4 + 2 * n.ROWS * n.CHUNK_BYTES + 2 * n.ROWS * n.M * n.Y_ROW_WORDS * 4
    if need > MT_BYTES:
        sys.exit(f"{config}: the mem tile cannot hold X_ROWS {n.X_ROWS} x X_K {n.X_K} of x ({need} B of {MT_BYTES}). Lower X_K or X_ROWS.")
    return n


def design(n, trace_size=0):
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
    R = min(n.X_REPLAYS, n.TRACE_N // n.ROUND_COLS) if trace_size else n.X_REPLAYS
    MT = n.M_TILES

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        # 128 B aligned buffers first (the leaf's acc and FIFO data), the small ones last
        # Banks: W (the store FIFO of mx_cvt) shares no bank with a qw (vldb reads, DMA of the next chunk)
        acc = buffer(ct, acc_ty, name=f"dqmx_acc_{tag}", mem_bank=3)
        w = buffer(ct, w_ty, name=f"dqmx_w_{tag}", mem_bank=0)
        x = [buffer(ct, x_ty, name=f"dqmx_x{i}_{tag}", mem_bank=1 + i) for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"dqmx_qw{i}_{tag}", mem_bank=1 + i) for i in range(2)]
        y = [buffer(ct, y_ty, name=f"dqmx_y{i}_{tag}", mem_bank=0) for i in range(n.Y_SLOTS)]
        scale = buffer(ct, scale_ty, name=f"dqmx_scale_{tag}", mem_bank=1)
        pick = buffer(ct, pick_ty, name=f"dqmx_pick_{tag}", mem_bank=2)
        pp = buffer(ct, pp_ty, name=f"dqmx_pp_{tag}")
        rtp = buffer(ct, vector(1, np.int32), name=f"{n.RTP_BUF_NAME}_{tag}")
        go = lock(ct, lock_id=LOCK_GO, init=0, sym_name=f"{n.GO_LOCK_NAME}_{tag}")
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

        return go

    # make trace: the mem tile BDs of the traced jobs call (1 M tile, K = TRACE_K); the host writes them in a normal call
    tr_xr = n.TRACE_K // n.K_CHUNK * n.CHUNK_X_WORDS if trace_size else x_row

    def mem_tile(mt, c):
        rows = range(n.ROWS)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dqmx_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dqmx_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        # 2 y slots of core r in one buffer: 2 MX36 tiles, or the 2 halves of one bf16 tile
        y_l2 = [buffer(mt, vector(2 * n.M * n.Y_ROW_WORDS, np.int32), name=f"dqmx_mt_y{r}_{c}") for r in rows]
        yw = n.M * n.Y_ROW_WORDS
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0) for _ in rows]
        # One send: K chunk, M tile, row, the 72 words of the row in the chunk. The call sets the length and the row / tile steps.
        mt_, xr = (1, tr_xr) if trace_size else (MT, x_row)
        send = dict(length=mt_ * n.M * xr, sizes=(n.X_K_CHUNKS, mt_, n.M, n.CHUNK_X_WORDS), strides=(n.CHUNK_X_WORDS, n.M * xr, xr, 1))
        fill = dict(length=n.M * xr) if trace_size else {}
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(x_l2[i], x_free, x_ready, release_count=R, acquire_count=R, **fill) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r, [Bd(y_l2[r], y_free[r], y_ready[r], offset=i * yw, length=yw) for i in range(2)])
                   for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(x_l2[j // R], x_ready, x_free, **send) for j in range(2 * R)]))
        chains += [Chain(DMAChannelDir.MM2S, MT_MM2S_W[r], [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)])
                   for r in rows]
        # y: BD j = core j / 2, tile j % 2 (8 BDs); the call sets the next-BD fields for 1 or 2 M tiles
        y_bds = []
        tr_yw = n.M * (n.Y_ROW_WORDS // 2 if n.TRACE_GLU else n.Y_ROW_WORDS) if trace_size else yw
        for j in ([0, 2, 4, 6, 1, 3, 5, 7] if trace_size else range(2 * n.ROWS)):  # trace: the 1 M tile order
            r, t = divmod(j, 2)
            y_bds.append(Bd(y_l2[r], y_ready[r], y_free[r], offset=t * yw, length=tr_yw))
        # bf16 y: BD MT_Y_BF16_BD0 + j = core j / 2, the 2 halves (slots 0, 1) of one tile; the call sets the next-BD fields
        # trace: no bf16 BDs (no host write sets the next-BD fields: the MX36 ring would run into them)
        hw = n.HALF_Y_BF16_WORDS
        for j in range(0 if trace_size else 2 * n.ROWS):
            y_bds.append(Bd(y_l2[j // 2], y_ready[j // 2], y_free[j // 2], acquire_count=2, release_count=2,
                            length=2 * hw, sizes=(2, hw), strides=(yw, 1)))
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
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)
        go = [[None] * n.ROWS for _ in range(n.COLS)]
        for c in range(n.COLS):
            for r in range(n.ROWS):
                go[c][r] = core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_W)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_X, cores[c][r], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_W[r], cores[c][r], CT_S2MM_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_Y)

        if not trace_size:
            @runtime_sequence(vector(1, np.int32))  # the host makes the sequence (host/dqmm_mxint8_seq.hpp)
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one jobs call (a copy of X::sequence of host/dqmm_mxint8_seq.hpp, 64-row jobs) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Cores 0 and 1 of column 0 and its mem tile (ids 16..20); the token flows use ids 0..2.
        traces = ptrace.add_traces(trace_size, cores=cores[0][:2], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_W, MT_MM2S_W[0]), first_packet_id=16)
        K, N, glu, J = n.TRACE_K, n.TRACE_N, n.TRACE_GLU, n.TRACE_JOBS
        kc, cw, rounds = K // n.K_CHUNK, n.CHUNK_WORDS, N // n.ROUND_COLS
        assert K % n.K_PAD == 0 and K <= n.X_K and N % n.ROUND_COLS == 0 and rounds >= R
        busiest = lambda r: (J * -(-rounds // r) + n.COLS - 1) // n.COLS * r
        assert not busiest(1) < busiest(R), "make trace: the call takes R 1 (the x BDs of the trace build are for R X_REPLAYS)"
        half_out = n.Y_ROW_WORDS // 2 if glu else n.Y_ROW_WORDS
        # y_row: y words of a row; GLU: a trace row is 2 y_row (the dqmm_mxint8::jobs BD writes [h36][h36] to one place with
        # a stride 0, which the Python npu_dma_memcpy_nd refuses: the 2nd half goes to the 2nd y_row, host/trace_dqmm_mxint8.cpp)
        y_row, round_w = N // n.N_TILE * half_out, n.ROWS * kc * cw
        x_job, y_pitch = n.M * tr_xr, y_row
        w_job = rounds * round_w
        work = [(j, min(r, rounds - R)) for j in range(J) for r in range(0, rounds, R)]
        panels = [R * len(work[c::n.COLS]) for c in range(n.COLS)]
        for c in range(n.COLS):
            shim_dma_allocation(f"dqmx_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_X)
            shim_dma_allocation(f"dqmx_shim_w_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_W)
            shim_dma_allocation(f"dqmx_shim_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_Y)

        @runtime_sequence(vector(J * x_job, np.int32), vector(J * w_job, np.int32), vector(J * n.M * y_pitch, np.int32))
        def sequence(x, w, y):
            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):
                for r in range(n.ROWS):
                    if panels[c]:
                        npu_rtp_write(f"{n.RTP_BUF_NAME}_{c}_{r}", 0,
                                      kc | 1 << RTP_MT_SHIFT | glu << RTP_GLU_SHIFT | panels[c] << RTP_PANELS_SHIFT)
                        set_lock_value(go[c][r], 1)
            issued = [0] * n.COLS
            for i, (j, rnd) in enumerate(work):
                c = i % n.COLS
                bd = (issued[c] % n.SLOTS) * 3
                if issued[c] >= n.SLOTS:
                    npu_dma_wait(f"dqmx_shim_y_{c}")
                issued[c] += 1
                npu_dma_memcpy_nd(metadata=f"dqmx_shim_x_{c}", bd_id=bd, mem=x, offsets=[0, 0, 0, j * x_job],
                                  sizes=[1, 1, 1, x_job], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"dqmx_shim_w_{c}", bd_id=bd + 1, mem=w, offsets=[0, 0, 0, j * w_job + rnd * round_w],
                                  sizes=[R, kc, n.ROWS, cw], strides=[round_w, cw, kc * cw, 1])
                y0 = j * n.M * y_pitch + rnd * n.ROWS * half_out
                sizes, strides = [1, R * n.ROWS, n.M, half_out], [0, half_out, y_row, 1]
                npu_dma_memcpy_nd(metadata=f"dqmx_shim_y_{c}", bd_id=bd + 2, mem=y, offsets=[0, 0, 0, y0],
                                  sizes=sizes, strides=strides, issue_token=True)
            for c in range(n.COLS):
                for _ in range(min(issued[c], n.SLOTS)):
                    npu_dma_wait(f"dqmx_shim_y_{c}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
    args = ap.parse_args()
    n = make_numbers(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(n, args.trace_size)
        res = ctx.module.operation.verify()
        if res is not True:
            sys.exit(f"verify: {res}")
        print(ctx.module)


if __name__ == "__main__":
    main()
