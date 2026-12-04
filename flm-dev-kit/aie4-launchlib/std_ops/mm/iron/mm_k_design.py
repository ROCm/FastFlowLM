#
# mm/iron/mm_k_design.py -- y = act(x W^T + b) with K streamed through the mem tile in parts (no K limit), 3 columns x 4 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The streamed-K images of the op mm: mm_k (plain) and mm_glu_k (GLU, knob `glu`). User-approved 2026-11-16.

  python3 mm_k_design.py [--config PATH]                 print the design (MLIR)
  python3 mm_k_design.py [--config PATH] --header PATH   write mm_k_params.hpp (namespace mm_k_img)

Design note.

  K parts. The images mm, mm_glu hold the whole x block of a segment in the mem tile, so K has a limit (X_K). mm_k holds only
  one K part of 64 rows of x at a time. A call cuts K into P parts of C = 32 PS columns: part j has the x columns [j D, j D + C),
  D = (K - C) / (P - 1) (an even integer, 0 <= D <= C; P = 1: C = K). The parts overlap; W of a column that is in two parts is
  in the part that owns it (part j owns column i < D of the part; the last part owns all its columns), the other W columns are 0.
  So K needs no padding and x no copy. A part is S = hs + PS MMAC steps (hs = 1 with a bias: the head step, x = (1, 0 x 31),
  W = the bias in part 0, else zeros). The core adds the parts in its accumulators: a tile is P S steps (RTP word 1).
  The host (host/mm_seq.hpp, namespace mm_k, parts()) takes the least P S with P S >= MIN_STEPS, S <= S_MAX; a tie: the smaller P.

  Units and loop order. A unit is 64 rows (a block) x 4 panels (one panel a core). Units u = b Q + q (block b of NB = ceil(L / 64),
  panel group q of Q = ceil(panels / 4); the last block and the last group start early and overlap). The 3 columns take balanced
  contiguous ranges of units. A column with an odd count does its last unit again (a group of the kernel is 2 tiles).
  For each unit: for each part j: x part j (64 rows) is broadcast to the 4 cores; core r gets part j of panel pg + r.

  Mem tile (int32 words). One buffer:
    [y buffer 0: 4 T | y buffer 1: 4 T | x slot 0: S 1024 | x slot 1 | W slot (r, s) for core r = 0..3, s = 0, 1: S 1024 each]
    T = 64 x N_OUT / 2 (a y tile). An x slot is 64 rows of pitch 16 S: the head (16 words, bias only, written once a call by
    the head BDs H0, H1), then the C / 2 words of the part. S_MAX = floor((MT_WORDS - 8 T) / (10 x 1024)): 75 (plain), 76 (GLU).
  Chains (static lock ids; the host writes all addresses, lengths, steps and wraps that depend on S, C, the bias and the rows):
    S2MM X (ch 0)       [H0, H1, X0, X1], loop from 2. X s: acq x_free[s] -> rel x_ready[s]. A call with no bias starts at BD 2.
    MM2S X (ch 5)       broadcast to port 0 of the 4 cores, [M0, M1]: acq x_ready[s] -> rel x_free[s]; (S, 64, 16) steps (16, pitch, 1).
    S2MM WA (ch 1)      [r0 s0, r1 s0, r0 s1, r1 s1]; WB (ch 7) the same for cores 2, 3. acq w_free[r][s] -> rel w_ready[r][s].
    MM2S W r (ch r)     to port 1 of core r, [s0, s1]: acq w_ready[r][s] -> rel w_free[r][s].
    S2MM Y r (ch 2 + r) [y0, y1] at y_j + r T: acq y_free[j] (start 4) -> rel y_full[j].
    MM2S Y (ch 4)       [y0, y1]: acq y_full[j] 4 -> rel y_free[j] 4; (rows, 4, N_OUT / 2) steps (N_OUT / 2, T, 1).
  Shim per column: the head (bias: 2 x 1024 words), the RTP words, then for each run of units of one block one x push
  ({units, P, rows, C / 2}), and for each unit W A (panels pg, pg + 1, {P, 2, S, 1024}), W B (pg + 2, pg + 3) and y (a token).

  DDR bytes of a call (bf16): W  NB x N x K x 2 (W again for each 64 rows), x  Q x L x K x 2 (x again for each 4 panels; the
  part overlap adds (P C - K) / K), y  L x N x 2. The resident images read W once a segment of 64 x ROWS x passes rows (256 / 512)
  and x once. So mm_k moves 4x (to 8x) the W of mm for a long L: it is DDR-bound on W. It is the image for a K that mm cannot
  hold (K > X_K) or a short L (one block: the same W bytes as mm).
  Expected cost: max(DDR bytes / about 60 GB/s, NB x Q / 3 x P S x 4 x 64 cycles) + about 15 us fixed.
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
    flow,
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

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE
from act_codes import ACT_BITS, add_act_codes
from mm_design import CONFIG, RENAMED, FIRST_ROW, STACK_BYTES, MT_BYTES, N_TILE, L_TILE, K_INNER, STEP_WORDS, MIN_STEPS

# The streamed-K images and their knobs. The kernel object of an image: KERNEL_OBJ (the only place of its name).
PROGRAMS = {"mm_k": dict(glu=0), "mm_glu_k": dict(glu=1)}
KERNEL_OBJ = {"mm_k": "mm.o", "mm_glu_k": "mm_glu.o"}
NAMESPACES = {"mm_k": "mm_k_img", "mm_glu_k": "mm_glu_k_img"}

ROWS = 4                 # cores of a column (each core owns 64 rows -> 256 rows a block)
COLS = 3
GROUP = 4                # panels of a y group (even -> no dummy group repeat)
SEG_ROWS = ROWS * L_TILE # 256 rows per block
TOKENS = 1 + ROWS        # 1 W broadcast + 4 core x streams
TURNS_MAX = 6            # lcm(3, P) for P in 1..3 is at most 6; streamed mode P>=4 uses 2
RTP_ACT_BITS = 4         # the RTP word of kernel/mm.cc: groups << 12 | tiles << 4 | act
RTP_TILES_BITS = 8
assert RTP_ACT_BITS >= ACT_BITS
CORE_PORT_X, CORE_PORT_W, CT_MM2S_Y = 0, 1, 0
LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GU, LOCK_GO = 0, 1, 2, 3
HEAD_WORDS = L_TILE * K_INNER // 2  # the head block at the start of wb: 64 rows of (1, 0 x 31) bf16
SLOT_WORDS = L_TILE * K_INNER // 2  # int32 of a step of a 64-row core slice (= STEP_WORDS)
S_REF = MIN_STEPS + 6    # static reference steps (11 -> st[t] = 11..6 >= MIN_STEPS)

# Mem tile channels: MM2S (0, 2, 5, 7) put each core on its own East/West inter-MEM read port; MM2S 3 broadcasts W; MM2S 4 drains y.
MT_S2MM_X, MT_S2MM_WA, MT_S2MM_WB, MT_S2MM_Y0 = 0, 1, 7, 2
MT_MM2S_X = (0, 2, 5, 7)
MT_MM2S_W, MT_MM2S_Y = 3, 4
WFREE_ID0, WREADY_ID0 = 0, 3
YFREE_ID0, YFULL_ID0 = 6, 8
XFREE_ID0, XREADY_ID0 = 10, 12


def make_numbers(program, config):
    glu = PROGRAMS[program]["glu"]
    n = Numbers(NAMESPACES[program], f"mm/iron/{program}_design.py")
    n.load_config(config, CONFIG, RENAMED)  # the keys of mm/config.toml (mm_k uses none of the K / L limits)
    n_out = N_TILE // 2 if glu else N_TILE
    T = L_TILE * n_out // 2
    x_at_common = 2 * GROUP * ROWS * (L_TILE * N_TILE // 2)  # 65536 words: identical across plain and GLU so parts() agrees
    s_dist_max = (MT_BYTES // 4 - x_at_common) // ((ROWS + 3) * STEP_WORDS)      # P <= 3: 1 256-row x part + 3 W buffers (100 steps -> K <= 9504)
    s_stream_max = (MT_BYTES // 4 - x_at_common) // ((2 * ROWS + 2) * STEP_WORDS) # P >= 4: 2 256-row x slots + 2 W slots (70 steps -> any K)
    assert s_dist_max >= S_REF and s_stream_max >= S_REF
    n.add("PROGRAM", program, "The name of this image in the package.")
    n.add("GLU", glu, "1: a panel is 32 gate rows over 32 up rows; y = act(gate) up, 32 columns a panel.")
    n.add("N_OUT", n_out, "y columns of a panel.")
    n.add("Y_TILE_WORDS", T, "int32 of a y tile (64 rows x N_OUT bf16).")
    n.add("ROWS", ROWS, "Cores of a column.")
    n.add("COLS", COLS, "Columns of the design.")
    n.add("GROUP", GROUP, "Panels of a y group.")
    n.add("SEG_ROWS", SEG_ROWS, "Rows of a segment (ROWS x 64 = 256).")
    n.add("TOKENS", TOKENS, "Acquire/release count of W buffers in distributed-x mode (1 + ROWS).")
    n.add("K_INNER", K_INNER, "k of an MMAC step.")
    n.add("N_TILE", N_TILE, "Rows of W in a panel.")
    n.add("L_TILE", L_TILE, "Rows of a core tile.")
    n.add("STEP_WORDS", STEP_WORDS, "int32 of a W step ([64 n][32 k] bf16) and of a 64-row x step.")
    n.add("MIN_STEPS", MIN_STEPS, "The asm leaf needs at least 5 MMAC steps a tile (P S).")
    n.add("S_MAX", s_dist_max, "The most steps of a part in distributed 3-MemTile mode (P <= 3).")
    n.add("S_DIST_MAX", s_dist_max, "Steps cap per part when P <= 3 (distributed across MemTiles 0..P-1).")
    n.add("S_STREAM_MAX", s_stream_max, "Steps cap per part when P >= 4 (2 local 256-row x slots + 2 W slots).")
    n.add("HEAD_WORDS", HEAD_WORDS, "int32 of the head block at the start of wb (64 rows of (1, 0 x 31) bf16).")
    n.add("X_AT", 2 * GROUP * ROWS * T, "int32 offset of x in the mem tile (after the 2 y group buffers).")
    n.add("MT_BYTES", MT_BYTES, "Bytes of the data memory of a mem tile.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of x and the head.")
    n.add("SHIM_MM2S_WA", 1, "Shim MM2S channel of even W pieces.")
    n.add("SHIM_MM2S_WB", 2, "Shim MM2S channel of odd W pieces (BDs 16..31).")
    n.add("SHIM_S2MM_OUT", 1, "Shim S2MM channel of y (AXI interface 1, BDs 16..31).")
    n.add("SHIM_BD_X", 0, "Shim BDs of x: SHIM_BD_X + slot % 2.")
    n.add("SHIM_BD_HEAD", 2, "Shim BD of the head.")
    n.add("SHIM_BD_WA", 3, "Shim BDs of W A: + slot.")
    n.add("SHIM_BD_WB", 16, "Shim BDs of W B: + slot.")
    n.add("SHIM_BD_OUT", 20, "Shim BDs of y on S2MM 1: + slot (BDs 20..22).")
    n.add("SLOTS", 3, "Groups in flight in a column.")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM of x: BDs H0, H1, X0, X1.")
    n.add("MT_S2MM_WA", MT_S2MM_WA, "Mem tile S2MM of W A.")
    n.add("MT_S2MM_WB", MT_S2MM_WB, "Mem tile S2MM of W B.")
    n.add("MT_S2MM_Y0", MT_S2MM_Y0, "Mem tile S2MM of y from core 0 (core r: + r).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channels of x to cores 0..3 (1 per inter-MEM port).")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S broadcast of W to cores 0..3.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S of y out.")
    n.add("WFREE_ID0", WFREE_ID0, "First local mem tile lock id of W free (3 locks).")
    n.add("WREADY_ID0", WREADY_ID0, "First local mem tile lock id of W ready (3 locks).")
    n.add("XFREE_ID0", XFREE_ID0, "First local mem tile lock id of x free (2 locks, P >= 4).")
    n.add("XREADY_ID0", XREADY_ID0, "First local mem tile lock id of x ready (2 locks, P >= 4).")
    n.add("RTP_BUF_NAME", "mmk_rtp", "The RTP buffer (2 int32) of core (c, r): <name>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "mmk_go", "The lock go of core (c, r): <name>_<c>_<r>.")
    n.add("RTP_IDX_PARAMS", 0, "RTP word: groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles << RTP_ACT_BITS | act.")
    n.add("RTP_IDX_STEPS", 1, "RTP word: the MMAC steps of a tile (P S).")
    n.add("RTP_ACT_BITS", RTP_ACT_BITS, "Bits of act in the RTP word.")
    n.add("RTP_TILES_BITS", RTP_TILES_BITS, "Bits of the tiles of a group in the RTP word.")
    n.add("XFREE_NAME", "mmk_xfree", "Mem tile lock: x slot s free, <name>_<c>_<s>.")
    n.add("XREADY_NAME", "mmk_xready", "Mem tile lock: x slot s ready, <name>_<c>_<s>.")
    n.add("WFREE_NAME", "mmk_wfree", "Mem tile lock: W buffer j free, <name>_<c>_<j>.")
    n.add("WREADY_NAME", "mmk_wready", "Mem tile lock: W buffer j ready, <name>_<c>_<j>.")
    n.add("YFREE_NAME", "mmk_yfree", "Mem tile lock: y buffer j free, <name>_<c>_<j> (start 4).")
    n.add("YFULL_NAME", "mmk_yfull", "Mem tile lock: y buffer j full, <name>_<c>_<j> (start 0).")
    add_act_codes(n, "RTP activation", none_note=" (GLU: h = gate up)", silu_note=". Only the GLU image computes it")
    return n


def design(n, program):
    glu = n.GLU
    T = n.Y_TILE_WORDS
    half = n.N_OUT // 2
    y_ty = vector(T + 16, np.int32)
    sums_ty = vector(L_TILE * N_TILE + 32, np.int32)
    gu_ty = vector(L_TILE * N_TILE // 2, np.int32)
    rtp_ty = vector(2, np.int32)
    arena_ty = vector(MT_BYTES // 4, np.int32)
    S = S_REF
    pitch = 16 * S
    x_blk_words = ROWS * S * SLOT_WORDS
    x_at = [n.X_AT + s * x_blk_words for s in range(2)]
    w_at = [n.X_AT + 2 * x_blk_words + j * S * STEP_WORDS for j in range(3)]
    y_at = [j * GROUP * ROWS * T for j in range(2)]
    c_half = (S - 1) * 16

    def core_tile(ct, c, r, call):
        tag = f"{c}_{r}"
        y = [buffer(ct, y_ty, name=f"mmk_y{i}_{tag}") for i in range(2)]
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        if glu:
            scratch = buffer(ct, gu_ty, name=f"mmk_gu_{tag}")
            lock(ct, lock_id=LOCK_GU, init=1)
        else:
            scratch = buffer(ct, sums_ty, name=f"mmk_sums_{tag}")
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            call[1]()
            for _ in range_(sys.maxsize):
                locks = [LOCK_Y_PROD, LOCK_Y_CONS] + ([LOCK_GU] if glu else []) + [LOCK_GO]
                call[0](rtp, y[0], y[1], scratch, *[constant(CORE_LOCK_BASE + lk) for lk in locks])

        @mem(ct)
        def _(block):
            dma_chains(block, [Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod, length=T) for b in y])])

    def mem_tile(mt, c):
        arena = buffer(mt, arena_ty, name=f"mmk_mt_{c}")
        w_free = [lock(mt, lock_id=WFREE_ID0 + j, init=TOKENS, sym_name=f"{n.WFREE_NAME}_{c}_{j}") for j in range(3)]
        w_ready = [lock(mt, lock_id=WREADY_ID0 + j, init=0, sym_name=f"{n.WREADY_NAME}_{c}_{j}") for j in range(3)]
        y_free = [lock(mt, lock_id=YFREE_ID0 + j, init=ROWS, sym_name=f"{n.YFREE_NAME}_{c}_{j}") for j in range(2)]
        y_full = [lock(mt, lock_id=YFULL_ID0 + j, init=0, sym_name=f"{n.YFULL_NAME}_{c}_{j}") for j in range(2)]
        x_free = [lock(mt, lock_id=XFREE_ID0 + s, init=ROWS, sym_name=f"{n.XFREE_NAME}_{c}_{s}") for s in range(2)]
        x_ready = [lock(mt, lock_id=XREADY_ID0 + s, init=0, sym_name=f"{n.XREADY_NAME}_{c}_{s}") for s in range(2)]
        # x in: [H0, H1, X0, X1] (the host rewires Next_BD and locks for distributed P<=3 vs streamed P>=4).
        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_X, [
            Bd(arena, None, None, offset=x_at[s], length=SEG_ROWS * 16, sizes=(SEG_ROWS, 16), strides=(pitch, 1)) for s in range(2)] + [
            Bd(arena, x_free[s], x_ready[s], acquire_count=ROWS, release_count=ROWS, offset=x_at[s] + 16, length=SEG_ROWS * c_half,
               sizes=(SEG_ROWS, c_half), strides=(pitch, 1)) for s in range(2)], loop_from=2)]
        # W in: 3-BD rings on WA (0, 2, 1) and WB (1, 0, 2); in P>=4 mode the host sets BD 0 to a 1-BD self-ring.
        chains += [Chain(DMAChannelDir.S2MM, ch, [
            Bd(arena, w_free[j], w_ready[j], offset=w_at[j] + i, length=(S - i) * STEP_WORDS, acquire_count=TOKENS, release_count=TOKENS)
            for i, j in enumerate([(2 * k + side) % 3 for k in range(3)])]) for side, ch in enumerate((MT_S2MM_WA, MT_S2MM_WB))]
        # x out (per core on its own inter-MEM port) and W broadcast: 6 distinct BDs so aiecc never merges two BDs.
        st = [S - t for t in range(TURNS_MAX)]
        for r in range(ROWS):
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X[r], [
                Bd(arena, w_ready[t % 3], w_free[t % 3], offset=x_at[0] + t + r * L_TILE * pitch, length=st[t] * SLOT_WORDS,
                   sizes=(st[t], L_TILE, 16), strides=(16, pitch, 1)) for t in range(TURNS_MAX)]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, [
            Bd(arena, w_ready[t % 3], w_free[t % 3], offset=w_at[t % 3] + t, length=st[t] * STEP_WORDS) for t in range(TURNS_MAX)]))
        # y in from core r: GROUP tiles of T words -> [GROUP][ROWS][T]; y out: [SEG_ROWS][GROUP][half] row-coalesced.
        for r in range(ROWS):
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r, [
                Bd(arena, y_free[j], y_full[j], offset=y_at[j] + r * T, length=GROUP * T, sizes=(GROUP, T), strides=(ROWS * T, 1))
                for j in range(2)]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [
            Bd(arena, y_full[j], y_free[j], acquire_count=ROWS, release_count=ROWS, offset=y_at[j], length=SEG_ROWS * GROUP * half,
               sizes=(SEG_ROWS, GROUP, half), strides=(half, ROWS * T, 1)) for j in range(2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = KERNEL_OBJ[program]
        if glu:
            call = (external_func("mm_call_glu", inputs=[rtp_ty, y_ty, y_ty, gu_ty] + [np.int32] * 4, link_with=obj),
                    external_func("mm_glu_init", inputs=[], link_with=obj))
        else:
            call = (external_func("mm_call", inputs=[rtp_ty, y_ty, y_ty, sums_ty] + [np.int32] * 3, link_with=obj),
                    external_func("mm_init", inputs=[], link_with=obj))
        shims = [tile(c, 0) for c in range(COLS)]
        mems = [tile(c, 1) for c in range(COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(4)] for c in range(COLS)]
        # the task-complete tokens of all columns go to the controller of column 0: the sequence runs on uC 0 only
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel, [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for c in range(COLS):
            for r in range(ROWS):
                core_tile(cores[c][r], c, r, call)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_WA, mems[c], MT_S2MM_WA)
            dma_flow(shims[c], n.SHIM_MM2S_WB, mems[c], MT_S2MM_WB)
            for r in range(ROWS):
                flow(mems[c], WireBundle.DMA, MT_MM2S_X[r], cores[c][r], WireBundle.Core, CORE_PORT_X)
                flow(mems[c], WireBundle.DMA, MT_MM2S_W, cores[c][r], WireBundle.Core, CORE_PORT_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, program)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main("mm_k")
