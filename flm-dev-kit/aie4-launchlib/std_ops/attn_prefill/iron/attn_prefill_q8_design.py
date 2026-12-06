#===- attn_prefill_q8_design.py - Q8_1 GQA prefill (stream-fed K/V) -*- Python -*-===#
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Q8_1 GQA causal prefill across 3 columns x 4 cores:
#   - Q8_1 inputs: q [L][Q_HEADS][288 B], gate [L][gate_stride_q8], k/v [KV_HEADS][kv_rows][288 B]
#   - Q8_1 output: out [L][Q_HEADS][288 B]
#   - Phase 1 (per KV head, blocks/2 waves of 2 blocks): SHIM_Q feeds Q8_1 K (each block x2),
#     SHIM_G feeds Q8_1 V (each block x2). Each core r (half = r & 1) dequantizes its half of K
#     and transposes its half of V into bf16 tiles; SHIM_OUT writes interleaved [K pair, V^T pair]
#     linearly to scratch.
#   - Phase 2 (per KV head): SHIM_K and SHIM_V stream bf16 K and V^T from scratch into the exact
#     same MemTile step/vt gathers and core asm_row/attn_asm.s + asm_row/fin_asm.s as attn_prefill_row.
#     Cores dequantize Q8_1 q into step order, dequantize Q8_1 gate in-place in P, and quantize out
#     in-place in P back to Q8_1.
#
#===------------------------------------------------------------------------------===#

import argparse
import math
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
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "HEAD_DIM": (int, "Dimension of a head (q, k and v)."),
    "Q_HEADS": (int, "Query heads."),
    "KV_HEADS": (int, "Key / value heads."),
    "HAS_GATE": (bool, "The output is gated: out = sigmoid(gate) x attention."),
}

FIRST_ROW = 2
STACK_BYTES = 3072

# Core L1 map (128 KiB, zero bank conflicts in QK/PV/fin):
#   0x01C00..0x02C00  img   (4 KiB)
#   0x02C00..0x03C00  xb    (4 KiB)
#   0x03C00..0x03E00  ol    (512 B)
#   0x03E00..0x03E80  hdr   (128 B, 32 int32)
#   0x04000..0x08000  p     (16 KiB: P scores / gate chunk at +7168 B / out chunk at +0)
#   0x08000..0x18000  y_all (64 KiB: y0..y3, also holds Q8_1 q_in or K_in 18,432 B at +0)
#   0x18000..0x20000  q     (32 KiB: step-order bf16 Q, or 32x32 eye in Phase 1)
L1_IMG_ADDR = 0x01C00
L1_XB_ADDR = 0x02C00
L1_OL_ADDR = 0x03C00
L1_HDR_ADDR = 0x03E00
L1_P_ADDR = 0x04000
L1_Y_ADDR = 0x08000
L1_Q_ADDR = 0x18000

CT_S2MM_QG, CT_MM2S_OUT = 0, 0
PORT_K, PORT_V = 0, 1

MT_S2MM_K, MT_S2MM_V, MT_S2MM_Q, MT_S2MM_G = 0, 1, 4, 5
MT_S2MM_O = (2, 3, 6, 7)
MT_MM2S_K, MT_MM2S_V, MT_MM2S_O = 0, 6, 4
MT_MM2S_QG = (1, 2, 3, 5)

LOCK_Q_PROD, LOCK_Q_CONS, LOCK_G_PROD, LOCK_G_CONS, LOCK_O_CONS, LOCK_O_DONE, LOCK_HDR = range(7)


def make_numbers(config):
    n = Numbers("attn_prefill_q8", "attn_prefill/iron/attn_prefill_q8_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "attn_prefill_q8", "The name of this program in the package.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column (a power of 2).")
    if n.HEAD_DIM != 256:
        sys.exit(f"attn_prefill_q8: HEAD_DIM {n.HEAD_DIM} is not supported (only 256)")
    if n.Q_HEADS % n.KV_HEADS or n.Q_HEADS // n.KV_HEADS not in (4, 8, 16):
        sys.exit(f"attn_prefill_q8: Q_HEADS {n.Q_HEADS} / KV_HEADS {n.KV_HEADS} is not supported")
    if not 1 <= n.KV_HEADS <= 4:
        sys.exit(f"attn_prefill_q8: KV_HEADS {n.KV_HEADS} is not supported (1..4)")
    if not n.HAS_GATE:
        sys.exit("attn_prefill_q8: requires HAS_GATE = true")

    n.add("GROUP", n.Q_HEADS // n.KV_HEADS, "q heads of a kv head.")
    n.add("ROWS_Q", 64, "q rows of a core: the rows of an MMAC tile.")
    n.add("TOKENS", n.ROWS_Q // n.GROUP, "Tokens of a core in a round.")
    n.add("BLK", 64, "Keys of a block.")
    n.add("STEPS", n.HEAD_DIM // 32, "MMAC steps of QK tile (32 d each).")
    n.add("TILES", n.HEAD_DIM // 64, "d tiles of PV product (64 d each).")
    n.add("PASS", 2, "Key blocks of a pass.")
    n.add("CHUNK_ROWS", n.ROWS_Q // 2, "q rows of a gate / out chunk.")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(n.HEAD_DIM), "Score scale log2(e) / sqrt(HEAD_DIM).")
    n.add("BIAS0", (895.0 + 1.0 / 2048) / n.SCORE_SCALE, "Row bias before score scale.")
    n.add("NEG_INF", -1.0e30, "Masked score sentinel.")
    n.add("MASK_LANE", 1, "Lane of token 0 in bias x row.")
    n.add("RS_LANE", n.MASK_LANE + n.TOKENS, "First lane of rescale count.")
    n.add("RESCALE_RAW", 256.0, "Step of row bias for a rescale.")
    n.add("RESCALE", 2.0 ** -(n.SCORE_SCALE * n.RESCALE_RAW), "Factor of y and l of a rescale.")
    n.add("L_LIMIT", 2.0 ** 24, "l above this value triggers rescale.")

    # bf16 geometry (Phase 2 streams & core compute)
    n.add("ROW_WORDS", n.HEAD_DIM // 2, "int32 of one bf16 key/value row.")
    n.add("BLOCK_WORDS", n.BLK * n.ROW_WORDS, "int32 of one bf16 K or V^T block (8192).")
    n.add("BLOCK_SHIFT", n.BLOCK_WORDS.bit_length() - 1, "log2(BLOCK_WORDS).")
    n.add("VT_PASS_WORDS", n.PASS * n.BLOCK_WORDS, "int32 of V^T of a pass (16384).")
    n.add("PIECE_WORDS", n.BLOCK_WORDS // n.TILES, "int32 of 16 bf16 K rows or one 64x64 V^T tile (2048).")
    n.add("Q_BF16_WORDS", n.ROWS_Q * n.ROW_WORDS, "int32 of step-order bf16 Q (8192).")
    n.add("P_WORDS", n.PASS * 2048, "int32 of P buffer (4096).")
    n.add("Y_WORDS", n.ROWS_Q * 64, "int32 of one fp32 y d-tile (4096).")
    n.add("OL_ELEMS", 256, "bf16 elements of ones + l + cnt buffer.")
    n.add("L_AT", 32, "fp32 index of l in ol.")
    n.add("CNT_AT", 192, "uint16 index of rescale counts in ol.")

    # Q8_1 geometry (288 B = 72 int32 per 256 values)
    n.add("Q8_ROW_BYTES", n.HEAD_DIM // 256 * 288, "Bytes of one Q8_1 head row (288).")
    n.add("Q8_ROW_WORDS", n.Q8_ROW_BYTES // 4, "int32 of one Q8_1 head row (72).")
    n.add("Q8_BLOCK_WORDS", n.BLK * n.Q8_ROW_WORDS, "int32 of 64 Q8_1 K/V rows (4608).")
    n.add("QQ8_WORDS", n.GROUP * n.Q8_ROW_WORDS, "int32 of Q8_1 q/gate/out of a token and kv head (576).")
    n.add("QQ8_CORE_WORDS", n.TOKENS * n.QQ8_WORDS, "int32 of Q8_1 q/gate/out of a core in a round (4608).")
    assert n.QQ8_CORE_WORDS == n.Q8_BLOCK_WORDS
    n.add("OUT_CHUNK_WORDS", n.CHUNK_ROWS * n.Q8_ROW_WORDS, "int32 of 32 Q8_1 rows / one output chunk (2304).")
    assert n.PIECE_WORDS <= n.OUT_CHUNK_WORDS
    n.add("Q8_ITEM_WORDS", n.ROWS * n.QQ8_CORE_WORDS, "int32 of Q8_1 q/gate of 4 cores (18432).")
    n.add("GM_OFFSET", n.P_WORDS - n.OUT_CHUNK_WORDS, "int32 offset in P where Q8_1 gate/V chunk lands (1792).")
    assert (n.GM_OFFSET * 4) % 64 == 0

    # Scratch layout: [KV_HEADS][cap/2 pairs][is_v=0..1][PASS * SBLOCK_WORDS]
    n.add("SBLOCK_WORDS", 4 * n.OUT_CHUNK_WORDS, "int32 of one bf16 K or V^T block in scratch (9216).")
    n.add("SCRATCH_HALF_PAIR", n.PASS * n.SBLOCK_WORDS, "int32 of 2 K or 2 V^T blocks in scratch (18432).")
    n.add("SCRATCH_PAIR_WORDS", 2 * n.SCRATCH_HALF_PAIR, "int32 of 2 K + 2 V^T blocks in scratch (36864).")
    n.add("DUMP_WORDS", (n.ROWS - 1) * n.QQ8_CORE_WORDS, "int32 of dump pad in scratch (13824).")

    # Header block (1 K block = 8,192 words sent via SHIM_K; cores keep first 32 words)
    n.add("HDR_IDX_POS", 0, "Header index: position of first token.")
    n.add("HDR_IDX_L", 1, "Header index: L tokens.")
    n.add("HDR_IDX_BLOCKS", 2, "Header index: key blocks (multiple of ROWS).")
    n.add("HDR_IDX_ROUNDS", 3, "Header index: rounds of column 0 (+ col).")
    n.add("K_CLASSES", 7, "Max K/VT BD classes per column.")
    n.add("HDR_IDX_PER", 3 + n.COLS, "Header index: rounds per class (6).")
    n.add("HDR_IDX_KV_IN", 4 + n.COLS, "Header index: 2 * blocks * Q8_BLOCK_WORDS (7).")
    n.add("HDR_IDX_LEN", 5 + n.COLS, "Header index: K/VT BD lengths (+ K_CLASSES * col + i; 8..28).")
    n.add("HDR_IDX_HEADS", 5 + n.COLS + n.COLS * n.K_CLASSES, "Header index: kv heads per column (29).")
    n.add("HDR_IDX_GSTRIDE", 6 + n.COLS + n.COLS * n.K_CLASSES, "Header index: token group stride (30).")
    n.add("HDR_IDX_S_OUT", 7 + n.COLS + n.COLS * n.K_CLASSES, "Header index: 2 * blocks * SBLOCK_WORDS (31).")
    n.add("HDR_BUF_WORDS", 32, "int32 of header buffer in core L1.")
    assert n.HDR_IDX_S_OUT < n.HDR_BUF_WORDS
    n.add("HDR_WORDS", n.BLOCK_WORDS, "int32 of header block on host.")
    n.add("HDR_PAIRS", n.STEPS * 16 - 1, "attn_hdr pairs argument.")

    for name, lock_id, doc in (
        ("Q_PROD", LOCK_Q_PROD, "q/K block can come"),
        ("Q_CONS", LOCK_Q_CONS, "q/K block is in L1"),
        ("G_PROD", LOCK_G_PROD, "gate/V chunk can come"),
        ("G_CONS", LOCK_G_CONS, "gate/V chunk is in L1"),
        ("O_CONS", LOCK_O_CONS, "out/KV chunk is ready"),
        ("O_DONE", LOCK_O_DONE, "out/KV chunk is sent"),
        ("HDR", LOCK_HDR, "header is in L1"),
    ):
        n.add(f"CORE_LOCK_{name}", CORE_LOCK_BASE + lock_id, f"Core lock id: {doc}.")
    n.add("HDR_LOCK_NAME", "apq_hdr_done", "Core header lock symbol prefix.")
    n.add("HDR_BUF_NAME", "apq_hdr", "Core header buffer symbol prefix.")

    # Shim channels and BDs
    n.add("SHIM_K", 0, "Shim MM2S: header and Phase-2 bf16 K.")
    n.add("SHIM_Q", 1, "Shim MM2S: Phase-1 Q8_1 K and Phase-2 Q8_1 Q.")
    n.add("SHIM_V", 2, "Shim MM2S: Phase-2 bf16 V^T.")
    n.add("SHIM_G", 3, "Shim MM2S: Phase-1 Q8_1 V and Phase-2 Q8_1 gate.")
    n.add("SHIM_OUT", 1, "Shim S2MM: Phase-1 scratch K/V^T and Phase-2 Q8_1 out.")
    n.add("SHIM_BD_HDR", 0, "Shim BD: header block.")
    n.add("SHIM_BD_K", 1, "First shim BD of Phase-2 K (1..7).")
    n.add("SHIM_BD_Q_K", 8, "Shim BD of Phase-1 Q8_1 K on SHIM_Q.")
    n.add("SHIM_BD_Q", 9, "Shim BD of Phase-2 Q (+1 pad; 9..10).")
    n.add("SHIM_BD_G_V", 16, "Shim BD of Phase-1 Q8_1 V on SHIM_G.")
    n.add("SHIM_BD_GATE", 17, "Shim BD of Phase-2 gate (+1 pad; 17..18).")
    n.add("SHIM_BD_OUT", 19, "Shim BD of Phase-1 scratch out (+1 Phase-2 out, +2 pad; 19..21).")
    n.add("SHIM_BD_VT", 22, "First shim BD of Phase-2 V^T (22..28).")
    return n


def build_module(n):
    q_ty = vector(n.Q_BF16_WORDS, np.int32)
    y_all_ty = vector(4 * n.Y_WORDS, np.int32)
    ol_ty = vector(n.OL_ELEMS // 2, np.int32)
    p_ty = vector(n.P_WORDS, np.int32)
    img_ty = vector(1024, np.int32)
    hdr_ty = vector(n.HDR_BUF_WORDS, np.int32)
    blk_ty = vector(n.BLOCK_WORDS, np.int32)
    vt_ty = vector(n.VT_PASS_WORDS, np.int32)
    item_ty = vector(n.Q8_ITEM_WORDS, np.int32)
    mo_ty = vector(n.QQ8_CORE_WORDS, np.int32)

    step_dims = dict(sizes=[n.STEPS, n.BLK, 16], strides=[16, n.ROW_WORDS, 1])
    vt_dims = dict(sizes=[n.TILES * n.PASS, 2, 64, 16], strides=[n.BLOCK_WORDS // n.TILES, 16, 32, 1])

    def core_tile(ct, c, r, kernel):
        tag = f"{c}_{r}"
        q = buffer(ct, q_ty, name=f"apq_q_{tag}", address=L1_Q_ADDR)
        y_all = buffer(ct, y_all_ty, name=f"apq_y_{tag}", address=L1_Y_ADDR)
        ol = buffer(ct, ol_ty, name=f"apq_ol_{tag}", address=L1_OL_ADDR)
        p = buffer(ct, p_ty, name=f"apq_p_{tag}", address=L1_P_ADDR)
        img = buffer(ct, img_ty, name=f"apq_img_{tag}", address=L1_IMG_ADDR)
        xb = buffer(ct, img_ty, name=f"apq_xb_{tag}", address=L1_XB_ADDR)
        hdr = buffer(ct, hdr_ty, name=f"{n.HDR_BUF_NAME}_{tag}", address=L1_HDR_ADDR)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=0)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        g_prod = lock(ct, lock_id=LOCK_G_PROD, init=0)
        g_cons = lock(ct, lock_id=LOCK_G_CONS, init=0)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)
        o_done = lock(ct, lock_id=LOCK_O_DONE, init=0)
        lock(ct, lock_id=LOCK_HDR, init=0, sym_name=f"{n.HDR_LOCK_NAME}_{tag}")

        @core(ct, stack_size=STACK_BYTES)
        def _():
            for _ in range_(sys.maxsize):
                kernel(q, y_all, ol, p, img, xb, hdr, constant(c), constant(r))

        qg = [
            Bd(y_all, q_prod, q_cons, length=n.QQ8_CORE_WORDS),
            Bd(p, g_prod, g_cons, offset=n.GM_OFFSET, length=n.OUT_CHUNK_WORDS),
            Bd(p, g_prod, g_cons, offset=n.GM_OFFSET, length=n.OUT_CHUNK_WORDS),
        ]
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_QG, qg),
            Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(p, o_cons, o_done, length=n.OUT_CHUNK_WORDS)]),
        ]

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

    def mem_tile(mt, c):
        kb = [buffer(mt, blk_ty, name=f"apq_kb{i}_{c}") for i in range(2)]
        vb = [buffer(mt, vt_ty, name=f"apq_vb{i}_{c}") for i in range(2)]
        mq = [buffer(mt, item_ty, name=f"apq_mq{i}_{c}") for i in range(2)]
        mg = [buffer(mt, item_ty, name=f"apq_mg{i}_{c}") for i in range(2)]
        mo = [[buffer(mt, mo_ty, name=f"apq_mo{r}_{i}_{c}") for i in range(2)] for r in range(n.ROWS)]
        k_prod = lock(mt, init=2)
        k_cons = lock(mt, init=0)
        v_prod = lock(mt, init=2)
        v_cons = lock(mt, init=0)
        mq_free = [lock(mt, init=n.ROWS) for _ in range(2)]
        mq_full = [lock(mt, init=0) for _ in range(2)]
        mg_free = [lock(mt, init=n.ROWS) for _ in range(2)]
        mg_full = [lock(mt, init=0) for _ in range(2)]
        mo_free = [[lock(mt, init=1) for _ in range(2)] for _ in range(n.ROWS)]
        mo_full = [[lock(mt, init=0) for _ in range(2)] for _ in range(n.ROWS)]

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_K, [Bd(b, k_prod, k_cons) for b in kb]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [Bd(b, v_prod, v_cons) for b in vb]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q,
                  [Bd(mq[i], mq_free[i], mq_full[i], acquire_count=n.ROWS, release_count=n.ROWS) for i in range(2)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_G,
                  [Bd(mg[i], mg_free[i], mg_full[i], acquire_count=n.ROWS, release_count=n.ROWS) for i in range(2)]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_K, [Bd(b, k_cons, k_prod, **step_dims) for b in kb]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_V, [Bd(b, v_cons, v_prod, **vt_dims) for b in vb]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_O,
                  [Bd(mo[r][i], mo_full[r][i], mo_free[r][i]) for i in range(2) for r in range(n.ROWS)]),
        ]
        for r in range(n.ROWS):
            mine = dict(offset=r * n.QQ8_CORE_WORDS, length=n.QQ8_CORE_WORDS)
            qg = []
            for i in range(2):
                qg.append(Bd(mq[i], mq_full[i], mq_free[i], **mine))
                qg.append(Bd(mg[i], mg_full[i], mg_free[i], **mine))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_QG[r], qg))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_O[r],
                                [Bd(mo[r][i], mo_free[r][i], mo_full[r][i]) for i in range(2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        kernel = external_func(
            "attn_prefill_q8_core",
            inputs=[q_ty, y_all_ty, ol_ty, p_ty, img_ty, img_ty, hdr_ty] + [np.int32] * 2,
            link_with=obj,
        )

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
                core_tile(cores[c][r], c, r, kernel)
            mem_tile(mems[c], c)
        for c in range(n.COLS):
            for r in range(n.ROWS):
                flow(mems[c], WireBundle.DMA, MT_MM2S_K, cores[c][r], WireBundle.Core, PORT_K)
                flow(mems[c], WireBundle.DMA, MT_MM2S_V, cores[c][r], WireBundle.Core, PORT_V)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_K, mems[c], MT_S2MM_K)
            dma_flow(shims[c], n.SHIM_V, mems[c], MT_S2MM_V)
            dma_flow(shims[c], n.SHIM_Q, mems[c], MT_S2MM_Q)
            dma_flow(shims[c], n.SHIM_G, mems[c], MT_S2MM_G)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_QG[r], cores[c][r], CT_S2MM_QG)
                dma_flow(cores[c][r], CT_MM2S_OUT, mems[c], MT_S2MM_O[r])
            dma_flow(mems[c], MT_MM2S_O, shims[c], n.SHIM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main():
    default_config = os.path.join(os.path.dirname(__file__), "..", "config.toml")
    ap = argparse.ArgumentParser(description="Emit the attn_prefill_q8 design (MLIR) or its C++ header.")
    ap.add_argument("--config", default=default_config, help="Model sizes (TOML).")
    ap.add_argument("--header", help="Write the C++ parameter header to this path and exit.")
    ap.add_argument("--trace", type=int, default=0, help="Unused; kept for op.mk compatibility.")
    args = ap.parse_args()
    n = make_numbers(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        build_module(n)
        ctx.module.operation.verify()
        print(ctx.module)


if __name__ == "__main__":
    main()

