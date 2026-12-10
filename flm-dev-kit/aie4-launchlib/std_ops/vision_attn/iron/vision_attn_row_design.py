#
# vision_attn/iron/vision_attn_row_design.py -- the attention of the vision
# tower on the 12 cores of npu3, row form (program vision_attn_row).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The vision_attn_row design. It is the only place of the numbers.

  python3 vision_attn_row_design.py [--config PATH]                 print the design (MLIR)
  python3 vision_attn_row_design.py [--config PATH] --header PATH   write vision_attn_row_params.hpp
  ... --plain R,S [--cols C --rows N]   a plain-XRT build with its own sequence (bench_row/, make trace)

The config (default vision_attn/config.toml) has the model numbers: HEADS,
HEAD_DIM (no number of rows: the program serves each S). The kernel (kernel/vision_attn_row.cc) and the host
(host/vision_attn_seq.hpp, namespace vision_attn_row) include
vision_attn_row_params.hpp.

A unit is QROWS q rows of one head against the keys of the image. The scores
of a (64 q rows, 64 keys) block stay in the 64 MMAC accumulators; the softmax
reads them from there; P V is an MMAC against V^T images with y in the
accumulators (kernel/asm_row/gen_attn_asm.py has the leaves).

A round of a head = ROWS units, one on each core of a column. The rounds of
a call (head order) are split over the columns in runs of the same length.
The K and V^T images of the head come on core stream port CT_PORT_KV, the
same stream to the ROWS cores (broadcast), once a round.

Per column:
  shim MM2S SHIM_KV: K, V^T images of a head (one BD a head, repeated for
                  each round) --> mem S2MM MT_S2MM_KV --> a FIFO of
                  KV_FIFO_LEN key-block buffers --> mem MM2S MT_MM2S_KV -->
                  stream port CT_PORT_KV of the ROWS cores (broadcast)
  shim MM2S SHIM_Q: the q items of the column --> mem S2MM MT_S2MM_Q (two
                  slots a core) --> mem MM2S MT_MM2S_Q[r] --> core r S2MM CT_S2MM_Q
  core r MM2S CT_MM2S_O --> mem S2MM MT_S2MM_O[r] --> mem MM2S MT_MM2S_O
                  (cores 0.. in turn) --> shim S2MM SHIM_O

Locks (counting semaphores):
  core: q: prod (init 2: two buffers) and cons (init 0); o: prod (init 1) and cons (init 0)
  mem:  q, o: free (init 2) and ready (init 0) of each core
The kernel does the core locks (CORE_LOCK_BASE + lock id).

Ping-pong: each core has PP_LEN int32 words. PP_IDX_Q is the q buffer of the
next unit. The core sets the words to 0 one time, before its loop.

Sizes. TUNED: HEADS 16, HEAD_DIM 72 (3 QK steps, 2 d tiles). GENERAL: an even
HEAD_DIM up to 126 that fits L1 (the checks below stop the design with a
message), HEADS up to 18.
"""

import argparse
import math
import os
import struct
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
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "HEADS": (int, "Attention heads."),
    "HEAD_DIM": (int, "Dimension of a head (q, k and v)."),
}

FIRST_ROW = 2  # array row of the first core
# aiecc number for the kernel: see NOTES.md (checked after each kernel change)
STACK_BYTES = 4096
L1_BYTES = 128 * 1024

# Core DMA channels and the stream port of the K / V^T images
CT_S2MM_Q = 0
CT_MM2S_O = 0
CT_PORT_KV = 1

# Mem tile DMA channels
MT_S2MM_KV = 0
MT_MM2S_KV = 0
MT_S2MM_Q = 1
MT_S2MM_O = (2, 3, 4, 5)  # the output of core r
MT_MM2S_O = 4
MT_MM2S_Q = (1, 2, 3, 5)  # the q of core r

# Core lock ids (the kernel gets CORE_LOCK_BASE + id)
LOCK_Q_PROD, LOCK_Q_CONS, LOCK_O_PROD, LOCK_O_CONS = range(4)


def make_numbers(config, cols=3, rows=4):
    n = Numbers("vision_attn_row", "vision_attn/iron/vision_attn_row_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "vision_attn_row", "The name of this program in the package.")
    n.add("COLS", cols, "Columns of the design.")
    n.add("ROWS", rows, "Cores in a column.")
    D = n.HEAD_DIM
    if D < 2 or D % 2:
        sys.exit(f"vision_attn_row: HEAD_DIM {D} must be an even number (the out BD sends whole 32-bit words)")
    # Data layout. A q / K row is DQ bf16: HEAD_DIM, the mask lane, the bias lane, the reference lane, zeros, 2 header
    # words (q row 0).
    # (lanes D + 4, D + 5 of a q row: the rescale count of the row, written by the kernel; K is 0 there)
    n.add("DQ", max(96, -(-(D + 8) // 32) * 32), "bf16 of a q (or K) row: HEAD_DIM, 6 lanes, padding.")
    n.add("QK_STEPS", n.DQ // 32, "MMAC steps of a q K^T tile (32 d each).")
    n.add("TILES", D // 64 + 1, "d tiles of 64 lanes of y: HEAD_DIM and the ones lane (it gives the softmax sum l).")
    n.add("MASK_D", D, "The d of the mask lane: q is 1 there, K is 0 (valid key) or MASKED.")
    # BIAS_D is even and MREF_D = BIAS_D + 1: the two lanes are one 32-bit word of a q row (the kernel writes it)
    n.add("BIAS_D", D + 2, "The d of the bias lane: K is 1 there, q is BIAS0 (the kernel lowers it in a rescale).")
    n.add("MREF_D", D + 3, "The d of the reference lane: K is 1 there, q is - (score of key 0 of the row), from the host.")
    n.add("PORT_KV", CT_PORT_KV, "Core stream port of the K / V^T images.")
    n.add("MASKED", -1.0e30, "K at MASK_D of a padding key (its score goes to -inf).")
    n.add("L_LANE", D % 64, "The lane of the last d tile that is all ones in V^T: the softmax sum l of a row.")
    n.add("QROWS", 64, "q rows of a unit.")
    n.add("BLK", 64, "Keys of a block.")
    n.add("PASS", 4, "Maximum key blocks of a pass (their P is in L1). A pass has 2 or more blocks.")
    n.add("O_LD", -(-D // 32) * 32, "bf16 between two out rows in L1 (the BD sends HEAD_DIM of each).")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(D),
          "Score scale: log2(e) / sqrt(HEAD_DIM) (the softmax is in base 2).")
    # P = 2^(scale (s - ref) - P_SHIFT), ref = the score of key 0 of the row. A P below 2^-126 becomes 0 (a key
    # 2^(126 - P_SHIFT) times smaller than key 0: below the fp32 precision of the sums).
    # Softmax range: after a pass that is not the last one, if a row of the unit has a sum l above L_LIMIT, each row
    # with l >= 2^L_TARGET_EXP gets y and l times RESCALE^k (RESCALE = 2^-(SCORE_SCALE RESCALE_RAW)), k the smallest
    # count that gives l < 2^L_TARGET_EXP, and the bias lane of its q row goes down by k RESCALE_RAW (exact in bf16;
    # RESCALE_MAX steps a row at most): the P of the later keys have the new scale.
    # So the P of a pass can be 2^(127 - L_TARGET_EXP) times the sum of the row before (2^127 / L_LIMIT in a unit
    # with no row above L_LIMIT), and l stays above 2^(L_TARGET_EXP - 1 - step): 27 bits above the smallest P.
    n.add("P_SHIFT", 100, "log2 of 1 / P of key 0 of a row (the headroom for the other keys).")
    n.add("L_LIMIT", 2.0 ** -56, "A softmax sum l of a row above it after a pass: the rows of the unit are scaled down (rescale).")
    n.add("L_TARGET_EXP", -87, "After a rescale the sum l of a row is below 2^L_TARGET_EXP.")
    n.add("RESCALE_RAW", 64.0, "Step of the score bias of a row (raw score units) of a rescale.")
    n.add("RESCALE", 2.0 ** -(n.SCORE_SCALE * n.RESCALE_RAW), "Factor of y and l of a rescale step.")
    step = n.SCORE_SCALE * n.RESCALE_RAW  # log2 units
    n.add("RESCALE_F_MAX", int(100 // step), "Steps of one multiply of a rescale (RESCALE^steps is a normal fp32).")
    # steps for an exponent excess d (l < 2^(L_TARGET_EXP + d)): ceil(d / step) = (d INV + 2^SHIFT - 1) >> SHIFT, d < 512
    forms = [(inv, sh) for sh in range(12, 22) for inv in (int(2 ** sh / step), int(2 ** sh / step) + 1)
             if all((d * inv + 2 ** sh - 1) >> sh == math.ceil(d / step) for d in range(1, 512))]
    if not forms:
        sys.exit(f"vision_attn_row: HEAD_DIM {D}: no exact integer form of the rescale step count")
    n.add("RESCALE_INV", forms[0][0], "2^RESCALE_INV_SHIFT / (rescale step in log2 units): the step count of an exponent.")
    n.add("RESCALE_INV_SHIFT", forms[0][1], "Shift of RESCALE_INV.")
    bias0 = (895 - n.P_SHIFT) / n.SCORE_SCALE  # to 8 significant bits: a bf16 holds it; any constant near it is good
    n.add("BIAS0", float(round(bias0 / 2 ** (math.floor(math.log2(bias0)) - 7)) * 2 ** (math.floor(math.log2(bias0)) - 7)),
          "Score bias: (895 - P_SHIFT) / SCORE_SCALE (the exp2 of the hardware gives 2^(x - 895)), exact in bf16.")

    def bf16_exact(v):
        return struct.unpack("<I", struct.pack("<f", v))[0] & 0xffff == 0 and struct.unpack("<f", struct.pack("<f", v))[0] == v

    rescale_max = 0
    while rescale_max < 255 and bf16_exact(n.BIAS0 - n.RESCALE_RAW * (rescale_max + 1)):
        rescale_max += 1
    n.add("RESCALE_MAX", rescale_max, "Maximum rescale steps of a row: BIAS0 - RESCALE_RAW x count is exact in bf16 up to it.")
    if rescale_max < 128 or not bf16_exact(n.BIAS0):
        sys.exit(f"vision_attn_row: HEAD_DIM {D}: the score bias {n.BIAS0} allows {rescale_max} rescale steps, 128 are needed")
    if n.L_LANE >= 32:
        sys.exit(f"vision_attn_row: HEAD_DIM {D} is not supported: HEAD_DIM % 64 must be below 32 (the lane of the "
                 "softmax sum is in the low half of the last d tile: the leaves take its maximum there)")
    n.add("GROUP_ROWS", n.QROWS * n.ROWS, "q rows of a round (one unit on each core of a column).")
    # Buffers (int32 words)
    n.add("IMG_WORDS", 64 * 32 // 2, "int32 of one MMAC matrix image ([64 lanes][32 k] bf16).")
    n.add("Q_WORDS", n.QK_STEPS * n.IMG_WORDS, "int32 of the q of a unit ([QK_STEPS][QROWS][32] bf16).")
    n.add("Q_IDX_BIAS", (n.BIAS_D // 32) * n.QROWS * 32 + n.BIAS_D % 32,
          "bf16 index in a q item of the bias lane of row 0 (row r: + 32 r).")
    n.add("Q_IDX_MREF", (n.MREF_D // 32) * n.QROWS * 32 + n.MREF_D % 32,
          "bf16 index in a q item of the reference lane of row 0 (row r: + 32 r).")
    n.add("Q_IDX_BLOCKS", (n.QK_STEPS - 1) * n.QROWS * 32 + 31,
          "bf16 index in a q item of the key block count of the call (raw uint16, 2 or more).")
    n.add("Q_IDX_VALID", (n.QK_STEPS - 1) * n.QROWS * 32 + 30,
          "bf16 index in a q item: 1 if the unit has a row < S, else 0 (the core only drains the stream).")
    n.add("BLOCK_K_WORDS", n.QK_STEPS * n.IMG_WORDS, "int32 of the K images of a key block.")
    n.add("BLOCK_V_WORDS", ((n.TILES - 1) * 2 + 1) * n.IMG_WORDS, "int32 of the V^T images of a key block (last tile: half-0 only).")
    n.add("BLOCK_WORDS", n.BLOCK_K_WORDS + n.BLOCK_V_WORDS, "int32 of the K and V^T images of a key block.")
    n.add("O_WORDS", n.QROWS * D // 2, "int32 of the out of a unit (on the wire).")
    n.add("O_L1_WORDS", n.QROWS * n.O_LD // 2, "int32 of the out of a unit in L1.")
    n.add("Y_WORDS", n.TILES * n.QROWS * 64, "int32 (fp32) of y: [TILES][QROWS][64].")
    n.add("P_WORDS", n.PASS * 2 * n.QROWS * 32 // 2, "int32 of P of a pass: [block][half][QROWS][32 keys] bf16.")
    n.add("KV_FIFO_LEN", 16, "Key-block buffers (BLOCK_WORDS each) of the K / V^T FIFO in the mem tile (16 BDs a channel).")
    n.add("PP_IDX_Q", 0, "Index in the ping-pong buffer: the q buffer of the next unit.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    l1 = 4 * (2 * n.Q_WORDS + n.Y_WORDS + n.P_WORDS + n.O_L1_WORDS + n.PP_LEN) + STACK_BYTES
    if n.TILES > 2 or l1 > L1_BYTES:
        sys.exit(f"vision_attn_row: HEAD_DIM {D} is not supported: {n.TILES} d tiles, L1 {l1} B of {L1_BYTES} B "
                 "(at most 2 d tiles = HEAD_DIM <= 126)")
    assert n.MREF_D + 2 < n.DQ - 2 and n.BLOCK_WORDS % 64 == 0  # bias word, count word, then the 2 header lanes
    # Shim: dedicate AXI 0 (MM2S 0, BDs 0..15) exclusively to K / V^T reads; place q (MM2S 2) and out (S2MM 1) on AXI 1 (BDs 16..31)
    n.add("SHIM_KV", 0, "Shim MM2S (AXI 0) of the K / V^T images.")
    n.add("SHIM_Q", 2, "Shim MM2S (AXI 1) of q.")
    n.add("SHIM_O", 1, "Shim S2MM (AXI 1) of the output.")
    # The rounds of a call (head order) are split over the columns in runs of the same length: a column has all rounds
    # of some heads and a part of the rounds of at most two more.
    n.add("COL_SEGS", -(-n.HEADS // n.COLS) + 1, "Maximum heads with rounds on one column.")
    n.add("BD_KV", 0, "First shim BD of K / V^T on AXI 0 (one a head of the column).")
    n.add("BD_Q", 16, "Shim BD of q on AXI 1 (one a column).")
    n.add("BD_O", 17, "First shim BD of the output on AXI 1 (ring of COL_SEGS BDs).")
    if n.BD_KV + n.COL_SEGS > 16 or n.BD_O + n.COL_SEGS > 32:
        sys.exit(f"vision_attn_row: HEADS {n.HEADS} is not supported: {n.COL_SEGS} heads on a column, at most 15 "
                 f"(shim BDs): at most {(15 - 1) * n.COLS} heads")
    # The rows of a call are not in the design: the BD fields that depend on R or S are checked in sequence()
    # (host/vision_attn_seq.hpp). make trace: one call (the plain sequence at the end of design(); host/trace_vision_attn.cpp runs it)
    n.add("TRACE_R", n.GROUP_ROWS, "Rows of the traced call (one round: 4 key blocks a unit, one pass).")
    n.add("TRACE_O_ROW", n.HEADS * D, "bf16 between two out rows in the traced call.")
    return n


def design(n, trace_size=0, plain=None):
    q_ty = vector(n.Q_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    p_ty = vector(n.P_WORDS, np.int32)
    o_ty = vector(n.O_WORDS, np.int32)
    o_l1_ty = vector(n.O_L1_WORDS, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    R = n.ROWS

    # Dedicated 4-bank Core L1 placement (Bank 0: stack/rodata/pp + q[0..1]; Bank 1: o; Bank 2: p; Bank 3: y)
    # when q[0..1], o, p, y each fit in their own 32 KiB quadrant (true for tuned HEAD_DIM = 72)
    use_explicit_l1 = (
        STACK_BYTES + 2048 + 4 * (2 * n.Q_WORDS) <= 0x08000
        and 4 * n.O_L1_WORDS <= 0x08000
        and 4 * n.P_WORDS <= 0x08000
        and 4 * n.Y_WORDS <= 0x08000
    )

    def core_tile(ct, c, r, kernel, init):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        if use_explicit_l1:
            q0_addr = 0x08000 - 4 * (2 * n.Q_WORDS)
            q = [buffer(ct, q_ty, name=f"vr_q{i}_{tag}", address=q0_addr + i * 4 * n.Q_WORDS) for i in range(2)]
            o = buffer(ct, o_l1_ty, name=f"vr_o_{tag}", address=0x08000)
            p = buffer(ct, p_ty, name=f"vr_p_{tag}", address=0x10000)
            y = buffer(ct, y_ty, name=f"vr_y_{tag}", address=0x18000)
            pp = buffer(ct, pp_ty, name=f"vr_pp_{tag}", address=q0_addr - 128)
        else:
            q = [buffer(ct, q_ty, name=f"vr_q{i}_{tag}") for i in range(2)]
            y = buffer(ct, y_ty, name=f"vr_y_{tag}")
            p = buffer(ct, p_ty, name=f"vr_p_{tag}")
            o = buffer(ct, o_l1_ty, name=f"vr_o_{tag}")
            pp = buffer(ct, pp_ty, name=f"vr_pp_{tag}")
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        o_prod = lock(ct, lock_id=LOCK_O_PROD, init=1)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            init(pp)  # one time: the ping-pong words
            for _ in range_(sys.maxsize):  # one unit an iteration
                kernel(q[0], q[1], y, p, o, pp, *[constant(CORE_LOCK_BASE + i) for i in range(4)])

        # out rows are O_LD apart in L1; the BD sends the HEAD_DIM values of each
        o_dims = dict(length=n.O_WORDS, sizes=[n.QROWS, n.HEAD_DIM // 2], strides=[n.O_LD // 2, 1])
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_Q, [Bd(b, q_prod, q_cons) for b in q]),
            Chain(DMAChannelDir.MM2S, CT_MM2S_O, [Bd(o, o_cons, o_prod, **o_dims)]),
        ]

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

    def mem_tile(mt, c):
        """The mem tile of column c: the K / V^T FIFO, two q slots and two out slots of each core."""
        kvf = [buffer(mt, vector(n.BLOCK_WORDS, np.int32), name=f"vr_kv{i}_{c}") for i in range(n.KV_FIFO_LEN)]
        kv_free = lock(mt, init=n.KV_FIFO_LEN)
        kv_ready = lock(mt, init=0)
        mq = [[buffer(mt, q_ty, name=f"vr_mq{r}_{i}_{c}") for i in range(2)] for r in range(R)]
        mo = [[buffer(mt, o_ty, name=f"vr_mo{r}_{i}_{c}") for i in range(2)] for r in range(R)]
        q_free = [lock(mt, init=2) for _ in range(R)]
        q_ready = [lock(mt, init=0) for _ in range(R)]
        o_free = [lock(mt, init=2) for _ in range(R)]
        o_ready = [lock(mt, init=0) for _ in range(R)]
        chains = [
            # the K / V^T stream: a FIFO of key-block buffers (the cores read in bursts of 64 B a cycle; DDR gives less)
            Chain(DMAChannelDir.S2MM, MT_S2MM_KV, [Bd(b, kv_free, kv_ready) for b in kvf]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_KV, [Bd(b, kv_ready, kv_free) for b in kvf]),
            # the ROWS q of a round, one to each core
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q,
                  [Bd(mq[j % R][j // R], q_free[j % R], q_ready[j % R]) for j in range(2 * R)]),
            # the out of cores 0.. in turn
            Chain(DMAChannelDir.MM2S, MT_MM2S_O,
                  [Bd(mo[j % R][j // R], o_ready[j % R], o_free[j % R]) for j in range(2 * R)]),
        ]
        for r in range(R):
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q[r],
                                [Bd(mq[r][i], q_ready[r], q_free[r]) for i in range(2)]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_O[r],
                                [Bd(mo[r][i], o_free[r], o_ready[r]) for i in range(2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        kernel = external_func("vision_attn_row_unit",
                               inputs=[q_ty, q_ty, y_ty, p_ty, o_l1_ty, pp_ty] + [np.int32] * 4,
                               link_with=obj)
        init = external_func("vision_attn_row_init", inputs=[pp_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(R)] for c in range(n.COLS)]

        # The task-complete tokens of all shims go to the controller of column 0 (packet id = column), on the two
        # Control32 channels: the sequence runs on uC 0 only. Make the token flows before the launch routes.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        if not plain:  # a plain build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(R):
                core_tile(cores[c][r], c, r, kernel, init)
            mem_tile(mems[c], c)
        # The broadcast flows first: they are the hardest to place.
        for c in range(n.COLS):
            for r in range(R):
                flow(mems[c], WireBundle.DMA, MT_MM2S_KV, cores[c][r], WireBundle.Core, CT_PORT_KV)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_KV, mems[c], MT_S2MM_KV)
            dma_flow(shims[c], n.SHIM_Q, mems[c], MT_S2MM_Q)
            for r in range(R):
                dma_flow(mems[c], MT_MM2S_Q[r], cores[c][r], CT_S2MM_Q)
                dma_flow(cores[c][r], CT_MM2S_O, mems[c], MT_S2MM_O[r])
            dma_flow(mems[c], MT_MM2S_O, shims[c], n.SHIM_O)

        if not plain:
            # The host makes the sequence (host/vision_attn_seq.hpp). With no sequence, aiebu-asm crashes on the full ELF
            # of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- plain build (bench, make trace): one call of rows, S (a copy of vision_attn_row::sequence in
        # host/vision_attn_seq.hpp) ----
        rows, S = plain
        o_row = n.TRACE_O_ROW
        traces = None
        if trace_size:
            from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
            traces = ptrace.add_traces(trace_size, cores=cores[0][:1], first_packet_id=16)
        rounds, items = rows // n.GROUP_ROWS, rows // n.QROWS
        blocks = max(2, -(-S // n.BLK))
        head_words = blocks * n.BLOCK_WORDS
        names = {}
        for c in range(n.COLS):
            for key, channel, direction in (
                    ("kv", n.SHIM_KV, DMAChannelDir.MM2S), ("q", n.SHIM_Q, DMAChannelDir.MM2S),
                    ("o", n.SHIM_O, DMAChannelDir.S2MM)):
                names[key, c] = f"vr_shim_{key}_{c}"
                shim_dma_allocation(names[key, c], shims[c], direction, channel)

        @runtime_sequence(vector(n.HEADS * items * n.Q_WORDS, np.int32), vector(n.HEADS * head_words, np.int32),
                          vector(rows * o_row // 2, np.int32))
        def sequence(q, kv, out):
            if trace_size:
                ptrace.start_traces(trace_size, traces)
            # column c: the rounds begin[c] .. begin[c + 1] - 1 (head order), as segments (head, first round, end round)
            begin = [-(-n.HEADS * rounds * c // n.COLS) for c in range(n.COLS + 1)]
            waits = [0] * n.COLS
            for c in range(n.COLS):
                segs, t = [], begin[c]
                while t < begin[c + 1]:
                    h, g0 = divmod(t, rounds)
                    g1 = min(rounds, g0 + begin[c + 1] - t)
                    segs.append((h, g0, g1))
                    t += g1 - g0
                waits[c] = len(segs)
                # Two dimensions (rows, HEAD_DIM), as the plain sequence of vision_attn_design.py.
                for i, (h, g0, g1) in enumerate(segs):
                    npu_dma_memcpy_nd(metadata=names["o", c], bd_id=n.BD_O + i, mem=out,
                                      offsets=[0, 0, 0, (g0 * n.GROUP_ROWS * o_row + h * n.HEAD_DIM) // 2],
                                      sizes=[1, 1, (g1 - g0) * n.GROUP_ROWS, n.HEAD_DIM // 2],
                                      strides=[0, 0, o_row // 2, 1],
                                      issue_token=i + 1 == len(segs))
                if segs:
                    npu_dma_memcpy_nd(metadata=names["q", c], bd_id=n.BD_Q, mem=q,
                                      offsets=[0, 0, 0, begin[c] * n.ROWS * n.Q_WORDS],
                                      sizes=[1, 1, 1, (begin[c + 1] - begin[c]) * n.ROWS * n.Q_WORDS],
                                      strides=[0, 0, 0, 1])
                for i, (h, g0, g1) in enumerate(segs):
                    npu_dma_memcpy_nd(metadata=names["kv", c], bd_id=n.BD_KV + i, mem=kv,
                                      offsets=[0, 0, 0, h * head_words],
                                      sizes=[g1 - g0, 1, 1, head_words], strides=[0, 0, 0, 1])  # dim 0: queue repeat
            # The aiecc sequence sends a token for EVERY shim S2MM BD (mlir-aie AIEDmaToNpu: "if (!isMM2S) issue_token =
            # true"; attn_prefill/NOTES.md 16:55): one wait for each out BD. (With one wait a column the host read
            # the out before the launch was done: rows not written.)
            for c in range(n.COLS):
                for _ in range(waits[c]):
                    npu_dma_wait(names["o", c])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default vision_attn/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write vision_attn_row_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
    ap.add_argument("--plain", metavar="R,S", help="plain-XRT build: the design's own sequence for R rows, S tokens")
    ap.add_argument("--cols", type=int, default=3, help="columns (bench: 1)")
    ap.add_argument("--rows", type=int, default=4, help="cores a column (bench: 1)")
    args = ap.parse_args()
    numbers = make_numbers(args.config, args.cols, args.rows)
    plain = tuple(int(v) for v in args.plain.split(",")) if args.plain else None
    if args.trace_size and not plain:
        plain = (numbers.TRACE_R, numbers.TRACE_R)
    if args.header:
        numbers.write_header(args.header)
        os.chmod(args.header, 0o644)
        with open(args.header, "a") as f:
            f.write(f"\n#define VISION_ATTN_FAST_3_2 {1 if numbers.QK_STEPS == 3 and numbers.TILES == 2 else 0}\n")
        os.chmod(args.header, 0o444)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, args.trace_size, plain)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main()
