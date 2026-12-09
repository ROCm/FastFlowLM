#
# dqmm/iron/dqmm_mxs_design.py -- y = x W^T, x MX33, W Q4_K, y MX33 | bf16: W converted ONCE a panel and group, x group resident.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The dqmm_mxs image (the dqmm_s structure of dqmm with MX33 x and MX33 | bf16 y). This file is the only place of its numbers.

  python3 dqmm_mxs_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_mxs_design.py [--config PATH] --header PATH   write dqmm_mxs_params.hpp

y[L x N_out] = x[L x K] W^T. x: MX33 rows (33 B per 32 values, 128 k = 132 B = 33 words). W: Q4_K chunks (64 rows x 256 k).
y: MX33 rows (N_out % 128 == 0: 33 words per 128 cols; GLU: h = bf16(bf16(silu(g)) u), N / 2 wide) or bf16 rows (N % 64 == 0).
Per column (host/dqmm_mxint8_seq.hpp writes what a call changes):
  * A GROUP of 256 * lb rows of x (lb 1 .. LB_MAX) is resident in the mem tile(s) as [block][chunk][kp 2][row 64][33 words]
    (transposed on arrival by MT_S2MM_X 4D DMA). Core r takes blocks s * ROWS + r (s < lb) via linear CT_S2MM_X.
  * Phase 1: core r converts its Q4_K share (CT_S2MM_Q) to internal mxi_za ebs8 staging (18432 B) and streams it on Core MS0
    into MT_S2MM_WY0 + r.
  * Phase 2: MT_MM2S_W broadcasts the panel staging to Core SS0 lb times while MT_MM2S_X[r] streams X33 into Core L1 x0/x1
    (CT_S2MM_X). After 1 (bf16 y), 2 (plain MX33 y), or 4 (GLU MX33 y) panels, Core MS0 streams word-aligned Y tiles into
    MT_S2MM_WY0 + r -> MT_MM2S_Y -> SHIM_Y.
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, flow, lock,
                              mem, memtile_dma, packetflow, tile)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from act_codes import add_act_codes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "K_PAD": (int, "Padding granule of K: K of a call is a multiple of it (an even number of Q4_K chunks)."),
    "X_K": (int, "The largest resident K of dqmm_mx (dqmm_mxs supports up to K_MAX = 16384 via sub-paneling)."),
    "X_ROWS": (int, "Rows of x in one mem tile block of dqmm_mx (not used here)."),
    "STREAM_ROWS": (int, "Rows of x that this image holds in the mem tile at K = X_K (a multiple of 256; a smaller K holds more)."),
}
PROGRAM = "dqmm_mxs"
MT_BYTES = 3 << 20
MT_SPARE = 8 << 10
X_BLK_SKEW = 96      # +6 512-bit banks per 64-row block: breaks the 9216-word AIE4 skewed-interleaver period (spec 6.2.2.1)
W_SKEW = 48          # +3 512-bit banks skew between dynamic MemTile arena regions
Y_PANEL_SKEW = 48    # +3 512-bit banks skew between adjacent units g inside a coalesced y super-unit
FIRST_ROW = 2
STACK_BYTES = 2560
LB_MAX = 8           # up to 8 L-blocks per core (2048 rows/group) when y_bf16 == 1 and k_subs == 1
ARENA_L1_FLOATS = 3 * 4096  # 48 KiB (49152 B) Core L1 arena at 0x14000..0x20000 for acc + y/h staging
KC_SUB_MAX = 16      # max chunks per sub-panel (4096 K per sub-panel, F_MAX = 4 chunks/core/sub-panel)
K_MAX_MXS = 16384    # max K supported by dqmm_mxs (4 sub-panels of 4096 K)

CORE_PORT_W, CORE_PORT_OUT = 0, 0
CT_S2MM_Q, CT_S2MM_X = 0, 1
MT_S2MM_X = (0, 1, 6)
MT_S2MM_Q = 7
MT_S2MM_WY0 = 2
MT_MM2S_Q = 1
MT_MM2S_W = 3
MT_MM2S_X = (0, 2, 5, 7)
MT_MM2S_Y = 9
PKT_Q_BASE = 8

LOCK_Q_PROD, LOCK_Q_CONS, LOCK_X_PROD, LOCK_X_CONS, LOCK_GO = range(5)
RTP_FILL_BITS = 4
RTP_LB_SHIFT = 4     # 4 bits (1..8)
RTP_GLU_SHIFT = 8    # 1 bit
RTP_KC_SHIFT = 9     # 5 bits: kc_sub (2..16)
RTP_KSUBS_SHIFT = 14 # 4 bits: k_subs (1..4)
RTP_YBF_SHIFT = 18   # 1 bit

# Explicit 128-B aligned 4-bank 32 KiB Core L1 layout (AIE4 Spec §4.4.1):
#   Bank 0 (0x00000..0x07FFF): stack+globals (0..4096), X0 (4096..20992), Q0 (20992..30464), PICK (30464..32512)
#   Bank 1 (0x08000..0x0FFFF): X1 (32768..49664), Q1 (49664..59136), SCALE (59136..62208), O[0..2K] (63488..65536)
#   Bank 2 (0x10000..0x17FFF): O[2K..18K] (65536..81920), ACC[lo] (81920..98304)
#   Bank 3 (0x18000..0x1FFFF): ACC[hi] (98304..131072)
# Phase-2 mx_leafs: X0 (Bank 0), X1 (Bank 1), ACC (Bank 2/3) -> ZERO bank conflicts!
# Phase-1 convert_chunk: Q0 (Bank 0), Q1/SCALE (Bank 1), O (89% Bank 2) -> near-zero bank conflicts!
X0_ADDR = 4096       # 16896 B (Bank 0: 4096..20992)
Q0_ADDR = 20992      # 9472 B  (Bank 0: 20992..30464)
PICK_ADDR = 30464    # 2048 B  (Bank 0: 30464..32512)
X1_ADDR = 32768      # 16896 B (Bank 1: 32768..49664)
Q1_ADDR = 49664      # 9472 B  (Bank 1: 49664..59136)
SCALE_ADDR = 59136   # 3072 B  (Bank 1: 59136..62208)
O_ADDR = 63488       # 18432 B (Bank 1/2: 63488..81920; 89% in Bank 2)
ACC_ADDR = 81920     # 49152 B (Bank 2/3: 81920..131072)

# Static MT_MM2S_Q 16-BD owner table: BDs 0..11 = 3x[0,1,2,3], BDs 12..13 = [1,3] odd tail, BDs 14..15 = [0,2] 4th round
Q_BD_OWNERS = (0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 3, 0, 2)


def make_numbers(config):
    n = Numbers(PROGRAM, "dqmm/iron/dqmm_mxs_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", PROGRAM, "The name of this program in the package.")
    if n.K_PAD % 512 or n.X_K <= 0 or n.X_K % n.K_PAD:
        sys.exit(f"{config}: K_PAD {n.K_PAD} must be a multiple of 512 and X_K {n.X_K} a positive multiple of it")
    n.add("K_MAX", max(n.X_K, K_MAX_MXS), "Largest K supported by dqmm_mxs via k_subs sub-paneling.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("N_TILE", 64, "Output features of one Q4_K panel (W rows of a chunk).")
    n.add("L_BLOCK", 64, "Rows of an L block (the 64 accumulators of the leaf).")
    n.add("M", 64, "Rows of an M tile (= L_BLOCK).")
    n.add("K_CHUNK", 256, "k of a W chunk.")
    n.add("KC_SUB_MAX", KC_SUB_MAX, "Max Q4_K chunks in one sub-panel.")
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
    n.add("W_STAGE_WORDS", n.N_TILE * n.K_CHUNK * 9 // 8 // 4, "int32 of an internal mxi_za ebs8 converted chunk (4608 words).")
    n.add("W_STAGE_BYTES", n.W_STAGE_WORDS * 4, "Bytes of an internal mxi_za ebs8 converted chunk (18432 B).")
    n.add("SCALE_BYTES", n.Q4_GROUPS * n.N_TILE * 6, "Bytes of the convert scales: bf16 a and fp32 c for each group and row.")
    n.add("CHUNK_X_WORDS", 2 * n.PAIR_WORDS, "int32 of one row of MX33 x in a 256-k chunk (66 words).")
    n.add("QX_WORDS", n.L_BLOCK * n.CHUNK_X_WORDS, "int32 of one 64-row MX33 x chunk [kp 2][row 64][33 words] (4224 words).")
    n.add("Y_MX_ROW_WORDS", n.PAIR_WORDS, "int32 per row of one MX33 output unit (128 out cols = 33 words).")
    n.add("Y_BF16_ROW_WORDS", n.N_TILE // 2, "int32 per row of one bf16 output unit (64 out cols = 32 words).")
    n.add("Y_MX_WORDS", n.L_BLOCK * n.Y_MX_ROW_WORDS, "int32 of a 64-row MX33 output unit (2112 words = 8448 B).")
    n.add("Y_BF16_WORDS", n.L_BLOCK * n.Y_BF16_ROW_WORDS, "int32 of a 64-row bf16 output unit (2048 words = 8192 B).")
    n.add("ARENA_L1_FLOATS", ARENA_L1_FLOATS, "float32 elements in the 48 KiB Core L1 acc/stage arena (12288).")
    n.add("ACC_ELEMS", n.L_BLOCK * n.N_TILE, "float32 elements per 64x64 accumulator tile (4096).")
    n.add("F_MAX", KC_SUB_MAX // n.ROWS, "Max chunks a core converts per sub-panel (4).")
    n.add("LB_MAX", LB_MAX, "Max L blocks per core (8 = 2048 rows/group).")
    n.add("G_MAX", 4, "Output units coalesced into one row-interleaved y super-unit at most.")
    n.add("GROUP_ROWS_MIN", n.ROWS * n.L_BLOCK, "Rows of the group at lb = 1 (256).")
    n.add("X_BLK_SKEW", X_BLK_SKEW, "Words of padding after each 64-row x block (+6 512-bit banks).")
    n.add("W_SKEW", W_SKEW, "Words of bank skew between dynamic MemTile arena regions (+3 512-bit banks).")
    n.add("Y_PANEL_SKEW", Y_PANEL_SKEW, "Words of padding after each unit inside a coalesced y super-unit.")

    mt_arena_words = ((MT_BYTES - MT_SPARE) // 4) & ~15
    q_stride = n.F_MAX * n.CHUNK_WORDS
    q_panel = n.ROWS * q_stride
    q_all = 2 * q_panel
    w_panel = n.KC_SUB_MAX * n.W_STAGE_WORDS
    x_row = (n.X_K // n.K_CHUNK) * n.CHUNK_X_WORDS
    if n.STREAM_ROWS <= 0 or n.STREAM_ROWS % n.GROUP_ROWS_MIN:
        sys.exit(f"{config}: STREAM_ROWS {n.STREAM_ROWS} must be a positive multiple of {n.GROUP_ROWS_MIN}")
    lb_cfg = n.STREAM_ROWS // n.GROUP_ROWS_MIN
    y_cfg_all = 2 * (lb_cfg * n.GROUP_ROWS_MIN * n.Y_MX_ROW_WORDS + Y_PANEL_SKEW + W_SKEW)
    x_mt_cfg = (mt_arena_words - 3 * W_SKEW - w_panel - q_all - y_cfg_all) & ~15
    blk_pitch_max = n.L_BLOCK * x_row + X_BLK_SKEW
    need_mt0 = -(-(n.STREAM_ROWS // n.L_BLOCK) // n.COLS)
    if x_mt_cfg <= 0 or need_mt0 * blk_pitch_max > x_mt_cfg:
        sys.exit(f"{PROGRAM}: the 3-mem-tile dynamic arena cannot hold STREAM_ROWS {n.STREAM_ROWS} rows at X_K {n.X_K} "
                 f"({4 * max(0, x_mt_cfg)} B free for x per mem tile, need {4 * need_mt0 * blk_pitch_max} B).")

    n.add("MT_ARENA_WORDS", mt_arena_words, "Total int32 words of the dynamic arena in each MemTile.")
    n.add("X_AT", 0, "Word offset of the x region in each MemTile arena (address = 0).")
    n.add("SHIM_X", 0, "Shim MM2S channel of x (AXI-MM Intf 0, 3-shim broadcast to all 3 MemTiles).")
    n.add("SHIM_W", 2, "Shim MM2S channel of Q4_K W (AXI-MM Intf 1, BDs 16..31).")
    n.add("SHIM_Y", 1, "Shim S2MM channel of y (AXI-MM Intf 1, BDs 16..31).")
    n.add("BD_GROUPS", 3, "Groups before a shim BD id is reused (Intf 0: 1 X BD/group; Intf 1: 4 W/Y BDs/group = 12 <= 16).")
    n.add("MT_S2MM_X0", MT_S2MM_X[0], "Mem tile S2MM channel of x from shim 0.")
    n.add("MT_S2MM_X1", MT_S2MM_X[1], "Mem tile S2MM channel of x from shim 1.")
    n.add("MT_S2MM_X2", MT_S2MM_X[2], "Mem tile S2MM channel of x from shim 2.")
    n.add("MT_S2MM_Q", MT_S2MM_Q, "Mem tile S2MM channel of Q4_K.")
    n.add("MT_S2MM_WY0", MT_S2MM_WY0, "Mem tile S2MM channel of W staging and y of core 0 (core r: + r).")
    n.add("MT_MM2S_Q", MT_MM2S_Q, "Mem tile MM2S channel of packet-switched Q4_K (pkt 8 + r).")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S channel of broadcast panel W -> Core SS0.")
    n.add("MT_MM2S_X0", MT_MM2S_X[0], "Mem tile MM2S channel of X33 -> Core 0 CT_S2MM_X.")
    n.add("MT_MM2S_X1", MT_MM2S_X[1], "Mem tile MM2S channel of X33 -> Core 1 CT_S2MM_X.")
    n.add("MT_MM2S_X2", MT_MM2S_X[2], "Mem tile MM2S channel of X33 -> Core 2 CT_S2MM_X.")
    n.add("MT_MM2S_X3", MT_MM2S_X[3], "Mem tile MM2S channel of X33 -> Core 3 CT_S2MM_X.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y.")
    n.add("PKT_Q_BASE", PKT_Q_BASE, "Packet ID of Core 0 Q4_K stream (Core r: PKT_Q_BASE + r).")
    n.add("MT_QFREE_NAME", "dqmxs_mt_qfree", "Mem tile lock `Q4_K free` of core r: <name>_<c>_<r>.")
    n.add("MT_QREADY_NAME", "dqmxs_mt_qready", "Mem tile lock `Q4_K ready` of core r: <name>_<c>_<r>.")
    n.add("MT_WFREE_NAME", "dqmxs_mt_wfree", "Mem tile lock `W part free` of core r: <name>_<c>_<r>.")
    n.add("MT_WREADY_NAME", "dqmxs_mt_wready", "Mem tile lock `W part ready` of core r: <name>_<c>_<r>.")
    n.add("MT_YFREE_NAME", "dqmxs_mt_yfree", "Mem tile lock `y slot free` u (0..1): <name>_<c>_<u>.")
    n.add("MT_YREADY_NAME", "dqmxs_mt_yready", "Mem tile lock `y slot ready` u (0..1): <name>_<c>_<u>.")
    n.add("RTP_BUF_NAME", "dqmxs_rtp", "The RTP buffer (2 int32) of core (c, r).")
    n.add("GO_LOCK_NAME", "dqmxs_go", "The lock `go` of core (c, r).")
    n.add("RTP_FILL_BITS", RTP_FILL_BITS, "RTP word 0: bits of fill (chunks per sub-panel).")
    n.add("RTP_LB_SHIFT", RTP_LB_SHIFT, "RTP word 0: shift of lb (4 bits: 1..8).")
    n.add("RTP_GLU_SHIFT", RTP_GLU_SHIFT, "RTP word 0: shift of the GLU bit.")
    n.add("RTP_KC_SHIFT", RTP_KC_SHIFT, "RTP word 0: shift of kc_sub (5 bits: 2..16).")
    n.add("RTP_KSUBS_SHIFT", RTP_KSUBS_SHIFT, "RTP word 0: shift of k_subs (4 bits: 1..4).")
    n.add("RTP_YBF_SHIFT", RTP_YBF_SHIFT, "RTP word 0: shift of the bf16-y bit.")
    n.add("RTP_ACT_SHIFT", 19, "RTP word 0: shift of 2-bit output act (0=none, 1=GELU, 2=SiLU, 3=sigmoid).")
    add_act_codes(n, "RTP_ACT_SHIFT", sigmoid=True)
    n.add("RTP_IDX_PARAMS", 0, "Index in the RTP buffer: packed params word.")
    n.add("RTP_IDX_UNITS", 1, "Index in the RTP buffer: output units the core runs in this call.")
    n.add("PP_IDX_Q", 0, "Index in the ping-pong buffer: next Q4_K slot.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    return n


def design(n):
    w_ty = vector(n.W_STAGE_WORDS, np.int32)
    q_ty = vector(n.CHUNK_WORDS, np.int32)
    x_ty = vector(n.QX_WORDS, np.int32)
    acc_ty = vector(n.ARENA_L1_FLOATS, np.float32)
    scale_ty = vector(n.SCALE_BYTES // 4, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(2, np.int32)
    mt_arena_ty = vector(n.MT_ARENA_WORDS, np.int32)
    rows = range(n.ROWS)

    # Static MLIR reference layout at kc_sub = 16, lb_ref = 1
    kc_ref = n.KC_SUB_MAX
    x_row = kc_ref * n.CHUNK_X_WORDS
    blk = n.L_BLOCK * x_row
    blk_pitch = blk + n.X_BLK_SKEW
    lb_ref = 1
    panel_y_ref = lb_ref * n.ROWS * n.Y_MX_WORDS + n.Y_PANEL_SKEW
    y_slot_stride_ref = n.G_MAX * panel_y_ref + n.W_SKEW
    y_all_ref = 2 * y_slot_stride_ref
    q_stride_ref = n.F_MAX * n.CHUNK_WORDS
    q_panel_ref = n.ROWS * q_stride_ref
    q_all_ref = 2 * q_panel_ref
    w_panel_ref = kc_ref * n.W_STAGE_WORDS
    x_mt_ref = (n.MT_ARENA_WORDS - 3 * n.W_SKEW - w_panel_ref - q_all_ref - y_all_ref) & ~15
    w_at_ref = x_mt_ref + n.W_SKEW
    q_at_ref = w_at_ref + w_panel_ref + n.W_SKEW
    y_at_ref = q_at_ref + q_all_ref + n.W_SKEW
    fills = [(n.F_MAX * r, n.F_MAX) for r in rows]

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        o = buffer(ct, w_ty, name=f"dqmxs_o_{tag}", address=O_ADDR)
        scale = buffer(ct, scale_ty, name=f"dqmxs_scale_{tag}", address=SCALE_ADDR)
        pick = buffer(ct, pick_ty, name=f"dqmxs_pick_{tag}", address=PICK_ADDR)
        q = [buffer(ct, q_ty, name=f"dqmxs_q0_{tag}", address=Q0_ADDR),
             buffer(ct, q_ty, name=f"dqmxs_q1_{tag}", address=Q1_ADDR)]
        x = [buffer(ct, x_ty, name=f"dqmxs_x0_{tag}", address=X0_ADDR),
             buffer(ct, x_ty, name=f"dqmxs_x1_{tag}", address=X1_ADDR)]
        acc = buffer(ct, acc_ty, name=f"dqmxs_acc_{tag}", address=ACC_ADDR)
        pp = buffer(ct, pp_ty, name=f"dqmxs_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            make_pick(pick)
            for _ in range_(sys.maxsize):
                ids = [LOCK_Q_PROD, LOCK_Q_CONS, LOCK_X_PROD, LOCK_X_CONS, LOCK_GO]
                panel(rtp, q[0], q[1], x[0], x[1], o, acc, scale, pick, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in ids])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_Q, [Bd(b, q_prod, q_cons) for b in q]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
            ])

    def mem_tile(mt, c):
        arena = buffer(mt, mt_arena_ty, name=f"dqmxs_mt_arena_{c}", address=0)
        q_free = [lock(mt, init=2 * n.F_MAX, sym_name=f"{n.MT_QFREE_NAME}_{c}_{r}") for r in rows]
        q_ready = [lock(mt, init=0, sym_name=f"{n.MT_QREADY_NAME}_{c}_{r}") for r in rows]
        w_free = [lock(mt, init=lb_ref, sym_name=f"{n.MT_WFREE_NAME}_{c}_{r}") for r in rows]
        w_ready = [lock(mt, init=0, sym_name=f"{n.MT_WREADY_NAME}_{c}_{r}") for r in rows]
        x_gate = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=n.ROWS, sym_name=f"{n.MT_YFREE_NAME}_{c}_{u}") for u in range(2)]
        y_ready = [lock(mt, init=0, sym_name=f"{n.MT_YREADY_NAME}_{c}_{u}") for u in range(2)]
        cnt_b = (lb_ref * n.ROWS + n.COLS - 1) // n.COLS

        def w_at(r):
            return w_at_ref + fills[r][0] * n.W_STAGE_WORDS, fills[r][1] * n.W_STAGE_WORDS

        kp_all = n.L_BLOCK * n.PAIR_WORDS
        chains = []
        # 3-Shim broadcast X: BD 0 stores 4D transposed [chunk][kp 2][row 64][33 words] into X_AT; BD 1 sinks non-owned blocks.
        for sc in range(n.COLS):
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_X[sc], [
                Bd(arena, None, None, offset=0, length=blk,
                   sizes=(n.L_BLOCK, kc_ref, 2, n.PAIR_WORDS), strides=(n.PAIR_WORDS, n.QX_WORDS, kp_all, 1),
                   iteration=(cnt_b, blk_pitch, 0)),
                Bd(arena, None, None, offset=w_at_ref, length=blk,
                   sizes=(n.L_BLOCK, kc_ref, 2, n.PAIR_WORDS), strides=(1, 1, 1, 1),
                   iteration=(cnt_b, 1, 0)),
            ]))
        chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Q,
                            [Bd(arena, q_free[r], q_ready[r], acquire_count=n.F_MAX, release_count=n.F_MAX,
                                offset=q_at_ref + r * q_stride_ref, length=fills[r][1] * n.CHUNK_WORDS,
                                iteration=(2, q_panel_ref, 0)) for r in rows]))
        q_mm2s_bds = [Bd(arena, q_ready[owner], q_free[owner], offset=q_at_ref + owner * q_stride_ref,
                         length=n.CHUNK_WORDS, iteration=(2, q_panel_ref, 0), packet=(0, PKT_Q_BASE + owner))
                      for owner in Q_BD_OWNERS]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q, q_mm2s_bds))
        for r in rows:
            at, length = w_at(r)
            wy_bds = []
            for u in range(2):
                for g in range(n.G_MAX):
                    wy_bds.append(Bd(arena, w_free[r], w_ready[r], acquire_count=lb_ref, release_count=lb_ref, offset=at, length=length))
                    wy_bds.append(Bd(arena, y_free[u], y_ready[u], offset=y_at_ref + u * y_slot_stride_ref + g * panel_y_ref + r * n.Y_MX_WORDS,
                                     length=lb_ref * n.Y_MX_WORDS))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_WY0 + r, wy_bds))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, [Bd(arena, w_ready[r], w_free[r], offset=w_at(r)[0], length=w_at(r)[1]) for r in rows]))
        for r in rows:
            xbds = [Bd(arena, x_gate[r], None, offset=0, length=16)] + [
                Bd(arena, None, None, offset=(1 + s) * 16, length=kc_ref * n.QX_WORDS) for s in range(n.LB_MAX)
            ]
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X[r], xbds))
        y_bds = [Bd(arena, y_ready[u], y_free[u], acquire_count=n.ROWS, release_count=n.ROWS,
                    offset=y_at_ref + u * y_slot_stride_ref, length=lb_ref * n.ROWS * n.Y_MX_WORDS) for u in range(2)]
        for u in range(2):
            y_bds.append(Bd(arena, y_ready[u], None, acquire_count=n.ROWS, offset=y_at_ref + u * y_slot_stride_ref, length=n.ROWS * n.Y_MX_WORDS))
            y_bds.append(Bd(arena, None, y_free[u], release_count=n.ROWS, offset=y_at_ref + u * y_slot_stride_ref, length=n.ROWS * n.Y_MX_WORDS))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{PROGRAM}.o"
        args = [rtp_ty, q_ty, q_ty, x_ty, x_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 5
        panel = external_func("dqmm_mxs_panel", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in rows] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for sc in range(n.COLS):
            for dc in range(n.COLS):
                flow(shims[sc], WireBundle.DMA, n.SHIM_X, mems[dc], WireBundle.DMA, MT_S2MM_X[sc])
        for c in range(n.COLS):
            for r in rows:
                core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)
        for c in range(n.COLS):
            for r in rows:
                flow(mems[c], WireBundle.DMA, MT_MM2S_W, cores[c][r], WireBundle.Core, CORE_PORT_W)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_W, mems[c], MT_S2MM_Q)
            for r in rows:
                dma_flow(mems[c], MT_MM2S_X[r], cores[c][r], CT_S2MM_X)
                packetflow(PKT_Q_BASE + r, mems[c], WireBundle.DMA, MT_MM2S_Q,
                           [{"dest": cores[c][r], "port": WireBundle.DMA, "channel": CT_S2MM_Q}], keep_pkt_header=False)
                flow(cores[c][r], WireBundle.Core, CORE_PORT_OUT, mems[c], WireBundle.DMA, MT_S2MM_WY0 + r)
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
