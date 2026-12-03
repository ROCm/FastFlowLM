#
# dqmm/iron/dqmm_mx_design.py -- y = x W^T, x MX33, W Q4_K chunks, y MX33 | bf16, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mx design (the run-time image of dqmm/iron/dqmm_design.py with an MX33 x). This file is the only place of the numbers.

  python3 dqmm_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mx_design.py [--config PATH] --header PATH   write dqmm_mx_params.hpp
  python3 dqmm_mx_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the trace units of
                                                           cores 0, 1 of column 0 and its mem tile, one jobs call (TRACE_*)

y[L x N_out] = x[L x K] W^T. x: MX33 rows (32 k a block of 33 B = [E8M0][32 int8], 128 k = 132 B = 33 words).
W: Q4_K chunks of 64 rows x 256 k (9472 B, frozen format). y: MX33 rows (N_out % 128 == 0: 33 words per 128 cols;
GLU: h = bf16(bf16(silu(g)) u), N / 2 wide) or bf16 rows (N % 64 == 0: 32 words per 64 cols).
One core unit computes 1 (bf16 y), 2 (plain MX33 y: 128 cols), or 4 (GLU MX33 y: 128 out cols) 64-col W panels against
one L block of 1 or 2 M tiles of 64 rows (or 32-row MoE job), and streams the word-aligned output tile on Core MS0.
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
    "X_ROWS": (int, "Rows of x in one mem tile block: 64 or 128 (1 or 2 M tiles of 64 rows)."),
    "STREAM_ROWS": (int, "Rows of x of the stream image dqmm_mxs (not used here)."),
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

# Explicit 128-B aligned Core L1 addresses (128 KiB total; 0..4096 holds stack + GLU_TBL/pp/rtp):
W_ADDR = 4096
SCALE_ADDR = 22528
PICK_ADDR = 25600
QW0_ADDR = 27648
X0_ADDR = 37120
QW1_ADDR = 54016
X1_ADDR = 63488
STAGE_ADDR = 81920
ACC_ADDR = 98304


def make_numbers(config):
    n = Numbers("dqmm_mx", "dqmm/iron/dqmm_mx_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "dqmm_mx", "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    if n.X_ROWS not in (64, 128):
        sys.exit(f"{config}: X_ROWS {n.X_ROWS} must be 64 or 128: the fp32 sums of 2 M tiles of 64 rows take 32 KB of L1")
    n.add("N_TILE", 64, "Output features of one Q4_K panel (W rows of a chunk).")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("MX_BLOCK", 32, "Values of an MX33 block.")
    n.add("MX_BLOCK_BYTES", 33, "Bytes of an MX33 block of 32 values: [E8M0][32 int8].")
    n.add("PAIR_WORDS", 33, "int32 words of 4 MX33 blocks (128 values = 132 B).")
    n.add("CHUNK_BYTES", 9472, "Bytes of a Q4_K chunk.")
    n.add("CHUNK_WORDS", n.CHUNK_BYTES // 4, "int32 of a Q4_K chunk.")
    n.add("CHUNK_S_OFF", 1024, "Byte offset of the bf16 S of the rows in a Q4_K chunk.")
    n.add("CHUNK_M_OFF", 1152, "Byte offset of the bf16 M of the rows in a Q4_K chunk.")
    n.add("CHUNK_QS_OFF", 1280, "Byte offset of the nibbles in a Q4_K chunk.")
    n.add("Q4_GROUPS", 8, "Groups of 32 k of a chunk.")
    n.add("PICK_LANES", 32, "Rows (and lanes) of the convert's picker matrix (bf16).")
    n.add("W_STAGE_BYTES", n.N_TILE * n.K_CHUNK * 9 // 8, "Bytes of an internal mxi_za ebs8 converted chunk (18432 B).")
    n.add("SCALE_BYTES", n.Q4_GROUPS * n.N_TILE * 6, "Bytes of the convert scales: bf16 a and fp32 c for each group and row.")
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
    n.add("RTP_MT_SHIFT", RTP_MT_SHIFT, "RTP word: shift of the M tiles (2 bits: 0 = 32-row job, 1..2 = M tiles).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word: shift of the GLU bit.")
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word: shift of the bf16-y bit (0: MX33 y).")
    n.add("RTP_UNITS_SHIFT", RTP_UNITS_SHIFT, "RTP word: shift of the output units of the call.")
    n.add("PP_IDX_Q", 0, "Index in the ping-pong buffer: the Q4_K slot of the next chunk.")
    n.add("PP_IDX_X", 1, "Index in the ping-pong buffer: the x slot of the next transfer.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_BUF_NAME", "dqmx_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dqmx_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XFREE_NAME", "dqmx_mt_xfree", "The mem tile lock `x free` of column c.")
    n.add("MT_XREADY_NAME", "dqmx_mt_xready", "The mem tile lock `x ready` of column c.")
    n.add("MT_YFREE_NAME", "dqmx_mt_yfree", "The mem tile lock `y free` of column c, core r (_c_r).")
    n.add("MT_YREADY_NAME", "dqmx_mt_yready", "The mem tile lock `y ready` of column c, core r (_c_r).")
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
    # make trace (host/trace_dqmm_mxint8.cpp): one jobs call (dqmm_mxint8::jobs) of TRACE_JOBS jobs of 64 rows
    n.add("TRACE_K", int(os.environ.get("TRACE_K", 2048)), "K of the traced jobs call (env TRACE_K; default: gate|up).")
    n.add("TRACE_N", int(os.environ.get("TRACE_N", 1024)), "N of the traced jobs call (env TRACE_N).")
    n.add("TRACE_GLU", int(os.environ.get("TRACE_GLU", 1)), "GLU of the traced jobs call (env TRACE_GLU).")
    n.add("TRACE_JOBS", int(os.environ.get("TRACE_JOBS", 6)), "Jobs of 64 rows of the traced call (env TRACE_JOBS).")
    n.add("K_CHUNKS_MAX", K_CHUNKS_MAX, "The most K chunks of a call (the RTP word).")
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    need = 2 * n.X_ROWS * x_row * 4 + 2 * n.ROWS * n.CHUNK_BYTES + 2 * n.ROWS * n.M * n.Y_MAX_ROW_WORDS * 4
    if need > MT_BYTES:
        sys.exit(f"{config}: the mem tile cannot hold X_ROWS {n.X_ROWS} x X_K {n.X_K} of x ({need} B of {MT_BYTES}). Lower X_K or X_ROWS.")
    return n


def design(n, trace_size=0):
    x_ty = vector(n.X_SLOT_WORDS, np.int32)
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    w_ty = vector(n.W_STAGE_BYTES // 4, np.int32)
    stage_ty = vector(n.STAGE_WORDS, np.int32)
    acc_ty = vector(n.M_TILES * n.M * n.N_TILE, np.int32)
    scale_ty = vector(n.SCALE_BYTES // 4, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    x_row = n.X_K_CHUNKS * n.CHUNK_X_WORDS
    x_l2_ty = vector(n.X_ROWS * x_row, np.int32)
    tr_sub = 4 if n.TRACE_GLU else 2
    tr_units_round = n.ROWS * tr_sub * n.N_TILE
    R_units = min(n.X_REPLAYS // tr_sub, n.TRACE_N // tr_units_round) if trace_size else 1
    R = R_units * tr_sub if trace_size else n.X_REPLAYS
    MT = n.M_TILES

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        w = buffer(ct, w_ty, name=f"dqmx_w_{tag}", address=W_ADDR)
        scale = buffer(ct, scale_ty, name=f"dqmx_scale_{tag}", address=SCALE_ADDR)
        pick = buffer(ct, pick_ty, name=f"dqmx_pick_{tag}", address=PICK_ADDR)
        qw = [buffer(ct, qw_ty, name=f"dqmx_qw0_{tag}", address=QW0_ADDR),
              buffer(ct, qw_ty, name=f"dqmx_qw1_{tag}", address=QW1_ADDR)]
        x = [buffer(ct, x_ty, name=f"dqmx_x0_{tag}", address=X0_ADDR),
             buffer(ct, x_ty, name=f"dqmx_x1_{tag}", address=X1_ADDR)]
        stage = buffer(ct, stage_ty, name=f"dqmx_stage_{tag}", address=STAGE_ADDR)
        acc = buffer(ct, acc_ty, name=f"dqmx_acc_{tag}", address=ACC_ADDR)
        pp = buffer(ct, pp_ty, name=f"dqmx_pp_{tag}")
        rtp = buffer(ct, vector(1, np.int32), name=f"{n.RTP_BUF_NAME}_{tag}")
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

        # x arrives as [row 64][kp 2][33 words] (or [chunk 2][row 32][kp 2][33 words]); L1 holds [kp 2][row 64][33 words]
        xs = dict(sizes=(n.M, 2, n.PAIR_WORDS), strides=(n.PAIR_WORDS, n.M * n.PAIR_WORDS, 1))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons, **xs) for b in x]),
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
        x_l2 = [buffer(mt, x_l2_ty, name=f"dqmx_mt_x{i}_{c}") for i in range(2)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dqmx_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        yw = n.M * n.Y_MAX_ROW_WORDS
        y_l2 = [buffer(mt, vector(2 * yw, np.int32), name=f"dqmx_mt_y{r}_{c}") for r in rows]
        x_free = lock(mt, init=2 * R, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2, sym_name=f"{n.MT_YFREE_NAME}_{c}_{r}") for r in rows]
        y_ready = [lock(mt, init=0, sym_name=f"{n.MT_YREADY_NAME}_{c}_{r}") for r in rows]
        mt_, xr = (1, tr_xr) if trace_size else (MT, x_row)
        kc_send = (n.TRACE_K // n.K_CHUNK) if trace_size else n.X_K_CHUNKS
        send = dict(length=mt_ * n.M * xr, sizes=(kc_send, mt_, n.M, n.CHUNK_X_WORDS),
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
        args = [vector(1, np.int32), x_ty, x_ty, qw_ty, qw_ty, stage_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 5
        obj = "dqmm_mx.o"
        panel = external_func("dqmm_mx_panel", inputs=args, link_with=obj)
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
        # Broadcast 1-to-4 flows first so pathfinder routes them cleanly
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

        from design.common import trace_api as ptrace
        traces = ptrace.add_traces(trace_size, cores=cores[0][:2], memtiles=mems[:1],
                                   memtile_channel=(mt_s2mm_w, MT_MM2S_W[0]), first_packet_id=16)
        K, N, glu, J = n.TRACE_K, n.TRACE_N, n.TRACE_GLU, n.TRACE_JOBS
        kc, cw = K // n.K_CHUNK, n.CHUNK_WORDS
        sub_p = 4 if glu else 2
        unit_cols = sub_p * n.N_TILE
        rounds = N // (n.ROWS * unit_cols)
        assert K % n.K_PAD == 0 and K <= n.X_K and N % (n.ROWS * unit_cols) == 0 and rounds >= R_units
        out_words = n.Y_MX_ROW_WORDS
        y_cols_total = N // 2 if glu else N
        y_row = y_cols_total // 128 * out_words
        unit_w = sub_p * kc * cw
        round_w = n.ROWS * unit_w
        x_job, y_pitch = n.M * tr_xr, y_row
        w_job = rounds * round_w
        work = [(j, min(r, rounds - R_units)) for j in range(J) for r in range(0, rounds, R_units)]
        units = [R_units * len(work[c::n.COLS]) for c in range(n.COLS)]
        for c in range(n.COLS):
            shim_dma_allocation(f"dqmx_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_X)
            shim_dma_allocation(f"dqmx_shim_w_{c}", shims[c], DMAChannelDir.MM2S, shim_w)
            shim_dma_allocation(f"dqmx_shim_y_{c}", shims[c], DMAChannelDir.S2MM, shim_y)

        @runtime_sequence(vector(J * x_job, np.int32), vector(J * w_job, np.int32), vector(J * n.M * y_pitch, np.int32))
        def sequence(x, w, y):
            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):
                for r in range(n.ROWS):
                    if units[c]:
                        npu_rtp_write(f"{n.RTP_BUF_NAME}_{c}_{r}", 0,
                                      kc | 1 << RTP_MT_SHIFT | glu << RTP_GLU_SHIFT | units[c] << RTP_UNITS_SHIFT)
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
                                  sizes=[R_units, sub_p * kc, n.ROWS, cw], strides=[round_w, cw, unit_w, 1])
                y0 = j * n.M * y_pitch + rnd * n.ROWS * out_words
                sizes, strides = [1, R_units * n.ROWS, n.M, out_words], [0, out_words, y_row, 1]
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
