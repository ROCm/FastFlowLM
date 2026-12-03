#
# attn_prefill/iron/attn_prefill_mx_design.py -- V-only dequant+transpose + direct-MX33 K prefill attention
# (causal, native MX33 q/gate/k/v/out) with ROWS_Q = 64 q rows a core on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The attn_prefill_mx design (medium/large L: V^T dequantized once across all 12 cores, K streamed directly as MX33).

  python3 attn_prefill_mx_design.py [--config PATH]                 print the design (MLIR)
  python3 attn_prefill_mx_design.py [--config PATH] --header PATH   write attn_prefill_mx_params.hpp

Two-phase dataflow (K is never dequantized to DDR; V is dequantized+transposed once per launch):
  Phase 1 (V -> bf16 V^T in scratch):
    shim MM2S SHIM_K: header block, then MX33 V blocks --> mem S2MM MT_S2MM_K (kb[0..1], 2 MX33 blocks each)
                    --> mem MM2S MT_MM2S_K (splits 264 B row into two 132 B 128-d halves) --> core S2MM CT_S2MM_KV
    core r stream MS0 (2 V^T d-tiles per 2-block group) --> mem S2MM MT_S2MM_O[r] --> mem MM2S MT_MM2S_O --> shim SHIM_OUT
  Phase 2 (attention rounds):
    shim MM2S SHIM_K: MX33 K blocks from cache --> kb[0..1] --> MT_MM2S_K --> core S2MM CT_S2MM_KV (qk_mx64)
    shim MM2S SHIM_V: bf16 V^T pass units from scratch --> vb[0..1] --> MT_MM2S_V --> core stream PORT_V (pv_bf16_pass)
    shim MM2S SHIM_Q / SHIM_G: MX33 q / gate --> mq / mg --> MT_MM2S_QG[r] --> core S2MM CT_S2MM_QG
    core r stream MS0 (2 MX33 out chunks a round, put_ms_v32mxint8_ebs32) --> MT_S2MM_O[r] --> MT_MM2S_O --> shim SHIM_OUT
"""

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
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, runtime_sequence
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
    "HAS_GATE": (bool, "The output is gated: out = sigmoid(gate) x attention. false: no gate channel, BD, buffer or "
                       "argument, and the finalize is y / l."),
}

FIRST_ROW = 2
STACK_BYTES = 2560

# Explicit Core L1 byte addresses (4 banks of 32 KiB: 0x00000, 0x08000, 0x10000, 0x18000; 0x0000..0x2000 free for stack+rodata,
# y[3] ends at 0x17C00 so attn_fin_asm's +256 B software-pipelined epilogue over-read stays inside valid L1!)
L1_Q_ADDR = 0x02000     # 16896 B (0x4200, Bank 0)
L1_EYE_ADDR = 0x06200   # 4352 B  (0x1100, Bank 0)
L1_BL_ADDR = 0x07700    # 640 B   (0x0280, Bank 0)
L1_HDR_ADDR = 0x07980   # 384 B   (0x0180, Bank 0)
L1_Y_ADDRS = (0x07C00, 0x0BC00, 0x0FC00, 0x13C00)  # 4 x 16 KiB across Banks 1 & 2
L1_P_ADDR = 0x17C00     # 16640 B (0x4100, Bank 3)
L1_KV0_ADDR = 0x1BD00   # 8448 B  (0x2100, Bank 3)
L1_KV1_ADDR = 0x1DE00   # 8448 B  (0x2100, Bank 3, ends at 0x1FF00 < 0x20000)

# Core DMA channels & stream ports
CT_S2MM_QG = 0    # MX33 q, then (HAS_GATE) the 2 MX33 gate chunks of each round
CT_S2MM_KV = 1    # broadcast MX33 half-blocks (128 d x 64 keys = 8448 B)
PORT_V = 0        # Phase 2: broadcast bf16 V^T images from MT_MM2S_V
PORT_OUT = 0      # Core MS0 output stream -> MT_S2MM_O[r] (Phase 1 bf16 V^T, Phase 2 MX33 out)

# Mem tile DMA channels
MT_S2MM_K = 0
MT_S2MM_V = 1
MT_S2MM_Q = 4
MT_S2MM_G = 5
MT_S2MM_O = (2, 3, 6, 7)
MT_MM2S_K = 0
MT_MM2S_O = 4
MT_MM2S_QG = (1, 2, 3, 5)
MT_MM2S_V = 6

# Core lock ids (the kernel gets CORE_LOCK_BASE + id)
(
    LOCK_Q_PROD,
    LOCK_Q_CONS,
    LOCK_G_PROD,
    LOCK_G_CONS,
    LOCK_HDR,
    LOCK_KV_PROD,
    LOCK_KV_CONS,
) = range(7)


def make_numbers(config):
    n = Numbers("attn_prefill_mx_v", "attn_prefill/iron/attn_prefill_mx_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "attn_prefill_mx", "The name of this program in the package.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column (a power of 2).")
    if n.HEAD_DIM != 256:
        sys.exit(f"attn_prefill_mx: HEAD_DIM {n.HEAD_DIM} is not supported (only 256)")
    if n.Q_HEADS % n.KV_HEADS or n.Q_HEADS // n.KV_HEADS not in (4, 8, 16):
        sys.exit(f"attn_prefill_mx: Q_HEADS {n.Q_HEADS} / KV_HEADS {n.KV_HEADS} is not supported (GROUP must be 4, 8 or 16)")
    if not 1 <= n.KV_HEADS <= 4:
        sys.exit(f"attn_prefill_mx: KV_HEADS {n.KV_HEADS} is not supported (1 to 4)")
    n.add("GROUP", n.Q_HEADS // n.KV_HEADS, "q heads of a kv head.")
    n.add("ROWS_Q", 64, "q rows of a core: the rows of an MMAC tile.")
    n.add("TOKENS", n.ROWS_Q // n.GROUP, "Tokens of a core in a round (a token group).")
    n.add("BLK", 64, "Keys of a block: the lanes of an MMAC tile.")
    n.add("STEPS64", n.HEAD_DIM // 64, "64-d MX steps of the QK tile.")
    n.add("TILES", n.HEAD_DIM // 64, "d tiles of the PV product (64 d each).")
    n.add("PASS", 2, "Key blocks of a pass: QK + exp2 of PASS blocks (P in L1), then PV of these blocks.")
    n.add("DQ_GROUP", 2, "V blocks dequantized+transposed per 4-core wave in Phase 1 (2 cores per block).")
    n.add("CHUNK_ROWS", n.ROWS_Q // 2, "q rows of a gate / out chunk (2 chunks a q block; whole tokens).")
    n.add("PORT_V", PORT_V, "Core stream port receiving bf16 V^T images in Phase 2.")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(n.HEAD_DIM),
          "Score scale: log2(e) / sqrt(HEAD_DIM) (the softmax is in base 2).")
    n.add("EXP2_BIAS", float.fromhex("0x1.bf802p+9"),
          "Fixed-point offset 895.0009765625 (0x445fc010) added in fp32 before vexp2.bf16.")
    n.add("NEG_INF", -1.0e30, "A score that the row maximum ignores.")
    n.add("RESCALE_LOG2", 32.0, "Log2 shift of bias_f on a softmax range rescale.")
    n.add("RESCALE", 2.0 ** -32.0, "Factor of y and l on a softmax range rescale (exact power of 2).")
    n.add("L_LIMIT", 2.0 ** 24, "l of a row above this value: rescale.")

    # MX33 KV cache geometry (int32 words)
    n.add("MX_ROW_BYTES", n.HEAD_DIM // 32 * 33, "Bytes of an MX33 cache row: HEAD_DIM / 32 blocks [E][32 int8].")
    n.add("MX_ROW_WORDS", n.MX_ROW_BYTES // 4, "int32 of an MX33 cache row (66 words = 264 B).")
    n.add("MX_POP_BYTES", 132, "Bytes of a 128-d half of an MX33 cache row (4 blocks of 33 B).")
    n.add("MX_POP_WORDS", n.MX_POP_BYTES // 4, "int32 of a 128-d half of an MX33 cache row (33 words).")
    n.add("MX_HALF_WORDS", n.BLK * n.MX_POP_WORDS, "int32 of a 128-d half of a 64-key MX33 block (2112 words = 8448 B).")
    n.add("MX_BLOCK_WORDS", n.BLK * n.MX_ROW_WORDS, "int32 of a 64-key MX33 block in DDR / MemTile (4224 words = 16896 B).")

    # bf16 V^T geometry in scratch and MemTile (int32 words)
    n.add("ROW_WORDS", n.HEAD_DIM // 2, "int32 of one bf16 value row (128 words).")
    n.add("BLOCK_WORDS", n.BLK * n.ROW_WORDS, "int32 of a bf16 V^T block (8192 words = 32768 B).")
    n.add("BLOCK_SHIFT", n.BLOCK_WORDS.bit_length() - 1, "log2(BLOCK_WORDS) = 13: nb = vlen >> BLOCK_SHIFT.")
    assert 1 << n.BLOCK_SHIFT == n.BLOCK_WORDS
    n.add("PIECE_WORDS", n.BLOCK_WORDS // n.TILES, "int32 of one 64x64 bf16 V^T d-tile (2048 words = 8192 B).")
    n.add("VT_PASS_WORDS", n.PASS * n.BLOCK_WORDS, "int32 of PASS bf16 V^T blocks in MemTile (16384 words = 65536 B).")

    # MX33 q, gate, out geometry (int32 words)
    n.add("QM_STEP_WORDS", n.ROWS_Q * 66 // 4, "int32 of one 64-row x 64-d MX33 Q step matrix in L1 (1056 words = 4224 B).")
    n.add("QM_ROW_WORDS", n.MX_ROW_WORDS, "int32 of the MX33 q (or out) of a q head (66 words = 264 B).")
    n.add("QM_WORDS", n.GROUP * n.QM_ROW_WORDS, "int32 of the MX33 q (or out) of a token and a kv head.")
    if n.QM_WORDS > 4095:
        sys.exit(f"attn_prefill_mx: QM_WORDS {n.QM_WORDS} > 4095")
    n.add("QM_CORE_WORDS", n.TOKENS * n.QM_WORDS, "int32 of the MX33 q (or out) of a core in a round (4224 words = 16896 B).")
    n.add("CHUNK_WORDS", n.CHUNK_ROWS * n.HEAD_DIM // 2, "int32 of a bf16 gate / out chunk in P (4096 words = 16384 B).")
    n.add("OUT_CHUNK_WORDS", n.CHUNK_ROWS * n.QM_ROW_WORDS, "int32 of a core MX33 out / gate / V^T-piece chunk (2112 words = 8448 B).")
    assert n.PIECE_WORDS <= n.OUT_CHUNK_WORDS
    n.add("SBLOCK_WORDS", n.TILES * n.OUT_CHUNK_WORDS, "int32 of a V^T block in scratch (4 chunks of OUT_CHUNK_WORDS = 8448 words).")
    n.add("P_WORDS", 4160, "int32 of the P buffer (4160 words = 16640 B, holds 2 P blocks or in-place MX33 gate decode).")
    n.add("GM_OFFSET", n.P_WORDS - n.OUT_CHUNK_WORDS, "int32 offset of the MX33 gate chunk in P (2048 words = 8192 B).")
    pops = n.OUT_CHUNK_WORDS // n.MX_POP_WORDS
    assert 256 * (pops - 1) + 256 <= 4 * n.GM_OFFSET + 132 * (pops - 1) and n.CHUNK_WORDS == 64 * pops
    assert n.CHUNK_WORDS <= n.P_WORDS
    n.add("HALF_ELEMS", n.ROWS_Q * (n.BLK // 2), "bf16 elements of one 32-key half of Pb (2048 bf16 = 4096 B).")
    n.add("Y_WORDS", n.ROWS_Q * 64, "int32 of a d tile of y (fp32 [64][64] = 4096 words).")
    n.add("EYE_WORDS", 1088, "int32 of the L1 MX identity matrix (4224 B + 128 B FIFO read tail = 4352 B).")
    n.add("BL_WORDS", 160, "int32 of bias_f[64] + ones_pad[32] + l[64] buffer (640 B).")
    n.add("DUMP_WORDS", max((n.ROWS - 1) * n.QM_CORE_WORDS, n.COLS * n.SBLOCK_WORDS),
          "int32 of the pad dump area at the end of scratch.")

    # Header block (1 MX33 block sent on SHIM_K at launch start)
    n.add("HDR_BUF_WORDS", 96, "int32 of the L1 header buffer of a core (first three 33-word key halves: host hdr_at).")
    n.add("K_CLASSES", 12, "Classes of rounds of a column (one shim BD each on SHIM_K and SHIM_V).")
    n.add("HDR_IDX_POS", 0, "Header index: pos of token 0.")
    n.add("HDR_IDX_L", 1, "Header index: L, tokens of the call.")
    n.add("HDR_IDX_PER", 2, "Header index: rounds per class.")
    n.add("HDR_IDX_HEADS", 3, "Header index: kv heads that a column runs (KV_HEADS, or 1 on split_heads).")
    n.add("HDR_IDX_GSTRIDE", 4, "Header index: token-group stride between columns (COLS, or 1 on split_heads).")
    n.add("HDR_IDX_ROUNDS", 5, "Header index: rounds of column 0; + column.")
    n.add("HDR_IDX_DQ_CNT", 5 + n.COLS, "Header index: V blocks per head dequantized by column 0; + column.")
    n.add("HDR_IDX_DQ_IN", 5 + 2 * n.COLS, "Header index: Phase-1 SHIM_BD_V_IN word-length of column 0; + column.")
    n.add("HDR_IDX_DQ_OUT", 5 + 3 * n.COLS, "Header index: Phase-1 SHIM_BD_VT_OUT word-length of column 0; + column.")
    n.add("HDR_IDX_DQ_END", 5 + 4 * n.COLS, "Header index: Phase-1 last-head SHIM_BD_VT_OUT word-length of column 0; + column.")
    n.add("HDR_IDX_KLEN", 5 + 5 * n.COLS, "Header index: Phase-2 SHIM_BD_K word-length of class 0 of col 0; + K_CLASSES*col + class.")
    n.add("HDR_IDX_VLEN", n.HDR_IDX_KLEN + n.COLS * n.K_CLASSES,
          "Header index: Phase-2 SHIM_BD_VT word-length (nb << BLOCK_SHIFT) of class 0 of col 0; + K_CLASSES*col + class.")
    assert n.HDR_IDX_VLEN + n.COLS * n.K_CLASSES <= n.HDR_BUF_WORDS
    n.add("HDR_WORDS", n.MX_BLOCK_WORDS, "int32 of the header block read on SHIM_K (4224 words).")

    for name, lock_id, doc in (
        ("Q_PROD", LOCK_Q_PROD, "the q block can come"),
        ("Q_CONS", LOCK_Q_CONS, "the q block is in L1"),
        ("G_PROD", LOCK_G_PROD, "a gate chunk can come"),
        ("G_CONS", LOCK_G_CONS, "the gate chunk is in L1"),
        ("HDR", LOCK_HDR, "the header is in L1 (core (c, 0); uC 0 takes it)"),
        ("KV_PROD", LOCK_KV_PROD, "a kv half-slot in L1 is free"),
        ("KV_CONS", LOCK_KV_CONS, "a kv half-slot in L1 is full"),
    ):
        n.add(f"CORE_LOCK_{name}", CORE_LOCK_BASE + lock_id, f"Core lock: {doc}.")
    n.add("HDR_BUF_NAME", "apr_hdr", "The header buffer of core (c, r) is <HDR_BUF_NAME>_<c>_<r>.")
    n.add("HDR_LOCK_NAME", "apr_hdr_lock", "The header lock of core (c, r) is <HDR_LOCK_NAME>_<c>_<r>.")

    # Shim channels & BDs: split high-volume K (AXI 0: MM2S 0/1, BDs 0..15) and V^T (AXI 1: MM2S 2/3 + S2MM 1, BDs 16..31)
    n.add("SHIM_K", 0, "Shim MM2S (AXI 0) of header, Phase-1 MX33 V blocks, and Phase-2 MX33 K blocks.")
    n.add("SHIM_Q", 1, "Shim MM2S (AXI 0) of MX33 q.")
    n.add("SHIM_V", 2, "Shim MM2S (AXI 1) of Phase-2 bf16 V^T pass units from scratch.")
    n.add("SHIM_G", 3, "Shim MM2S (AXI 1) of MX33 gate.")
    n.add("SHIM_OUT", 1, "Shim S2MM (AXI 1) of Phase-1 bf16 V^T blocks and Phase-2 MX33 out.")
    n.add("SHIM_BD_HDR", 0, "Shim BD of header block on SHIM_K (Phase 1).")
    n.add("SHIM_BD_V_IN", 1, "First shim BD of Phase-1 MX33 V blocks on SHIM_K (+ kv head; reused by SHIM_BD_K in Phase 2).")
    n.add("SHIM_BD_K", 0, "First shim BD of Phase-2 MX33 K classes on SHIM_K (+ class, after Phase 1 wait).")
    n.add("SHIM_BD_Q", 12, "Shim BD of MX33 q on SHIM_Q (+ 1: pad; + 2: odd head).")
    assert 1 + n.KV_HEADS <= n.SHIM_BD_Q and n.SHIM_BD_K + n.K_CLASSES <= n.SHIM_BD_Q and n.SHIM_BD_Q + 4 <= 16
    n.add("SHIM_BD_GATE", 16, "Shim BD of MX33 gate on SHIM_G (+ 1: pad).")
    n.add("SHIM_BD_OUT", 18, "Shim BD of Phase-2 MX33 out on SHIM_OUT (+ 1: pad).")
    n.add("SHIM_BD_VT_OUT", 20, "First shim BD of Phase-1 bf16 V^T blocks on SHIM_OUT (+ kv head; reused by SHIM_BD_VT in Phase 2).")
    n.add("SHIM_BD_VT", 20, "First shim BD of Phase-2 bf16 V^T classes on SHIM_V (+ class, after Phase 1 wait).")
    assert n.SHIM_BD_OUT + 2 <= n.SHIM_BD_VT_OUT and n.SHIM_BD_VT_OUT + n.KV_HEADS <= 32 and n.SHIM_BD_VT + n.K_CLASSES <= 32

    # make trace: one call
    n.add("TRACE_L", 256, "Tokens of the traced call.")
    n.add("TRACE_POS", 1000, "pos of the traced call.")
    n.add("TRACE_BLOCKS", -(-(n.TRACE_POS + n.TRACE_L) // (n.BLK * n.ROWS)) * n.ROWS, "Key blocks of the traced call.")
    n.add("TRACE_KV_ROWS", n.TRACE_BLOCKS * n.BLK, "Rows of a head in the cache of the traced call.")
    return n


def design(n, trace_size=0):
    q_ty = vector(n.QM_CORE_WORDS, np.int32)
    kv_ty = vector(n.MX_HALF_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    p_ty = vector(n.P_WORDS, np.int32)
    eye_ty = vector(n.EYE_WORDS, np.int32)
    bl_ty = vector(n.BL_WORDS, np.int32)
    hdr_ty = vector(n.HDR_BUF_WORDS, np.int32)

    k_blk_ty = vector(2 * n.MX_BLOCK_WORDS, np.int32)
    vt_ty = vector(n.VT_PASS_WORDS, np.int32)
    qm_item_ty = vector(n.ROWS * n.QM_CORE_WORDS, np.int32)
    mo_ty = vector(2 * n.OUT_CHUNK_WORDS, np.int32)

    # 1 MX33 block in MemTile [key=0..63][m=0..1][33 words] -> [m=0..1][key=0..63][33 words]
    k_1blk_dims = dict(
        sizes=[2, n.BLK, n.MX_POP_WORDS],
        strides=[n.MX_POP_WORDS, n.MX_ROW_WORDS, 1],
    )
    # V^T d-tiles [64 d][64 keys] of a pass unit -> stream image order [half=0..1][64 d][32 keys] per tile
    vt_dims = dict(
        sizes=[n.TILES * n.PASS, 2, 64, 16],
        strides=[n.PIECE_WORDS, 16, 32, 1],
    )
    # MX33 q rows [row=0..63][m=0..1][33 words] -> [m=0..1][row=0..63][33 words]
    qm_dims = dict(
        sizes=[2, n.ROWS_Q, n.MX_POP_WORDS],
        strides=[n.MX_POP_WORDS, n.QM_ROW_WORDS, 1],
    )

    def core_tile(ct, c, r, init_eye, kernel):
        tag = f"{c}_{r}"
        q = buffer(ct, q_ty, name=f"apr_q_{tag}", address=L1_Q_ADDR)
        kv0 = buffer(ct, kv_ty, name=f"apr_kv0_{tag}", address=L1_KV0_ADDR)
        kv1 = buffer(ct, kv_ty, name=f"apr_kv1_{tag}", address=L1_KV1_ADDR)
        y = [buffer(ct, y_ty, name=f"apr_y{t}_{tag}", address=L1_Y_ADDRS[t]) for t in range(n.TILES)]
        p = buffer(ct, p_ty, name=f"apr_p_{tag}", address=L1_P_ADDR)
        eye = buffer(ct, eye_ty, name=f"apr_eye_{tag}", address=L1_EYE_ADDR)
        bl = buffer(ct, bl_ty, name=f"apr_bl_{tag}", address=L1_BL_ADDR)
        hdr = buffer(ct, hdr_ty, name=f"{n.HDR_BUF_NAME}_{tag}", address=L1_HDR_ADDR)

        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=0)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        if n.HAS_GATE:
            g_prod = lock(ct, lock_id=LOCK_G_PROD, init=0)
            g_cons = lock(ct, lock_id=LOCK_G_CONS, init=0)
        lock(ct, lock_id=LOCK_HDR, init=0, sym_name=f"{n.HDR_LOCK_NAME}_{tag}")
        kv_prod = lock(ct, lock_id=LOCK_KV_PROD, init=2)
        kv_cons = lock(ct, lock_id=LOCK_KV_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            init_eye(eye)
            for _ in range_(sys.maxsize):
                kernel(
                    q,
                    kv0,
                    kv1,
                    *[y[t % n.TILES] for t in range(4)],
                    p,
                    eye,
                    bl,
                    hdr,
                    constant(c),
                    constant(r),
                )

        chunk = dict(offset=n.GM_OFFSET, length=n.OUT_CHUNK_WORDS)
        qg = [Bd(q, q_prod, q_cons, length=n.QM_CORE_WORDS)]
        if n.HAS_GATE:
            qg += [Bd(p, g_prod, g_cons, **chunk), Bd(p, g_prod, g_cons, **chunk)]
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_QG, qg),
            Chain(DMAChannelDir.S2MM, CT_S2MM_KV, [Bd(kv0, kv_prod, kv_cons), Bd(kv1, kv_prod, kv_cons)]),
        ]

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

    def mem_tile(mt, c):
        kb = [buffer(mt, k_blk_ty, name=f"apr_kb{i}_{c}") for i in range(2)]
        vb = [buffer(mt, vt_ty, name=f"apr_vb{i}_{c}") for i in range(2)]
        mq = [buffer(mt, qm_item_ty, name=f"apr_mq{i}_{c}") for i in range(2)]
        mg = [buffer(mt, qm_item_ty, name=f"apr_mg{i}_{c}") for i in range(2)] if n.HAS_GATE else []
        mo = [[buffer(mt, mo_ty, name=f"apr_mo{r}_{i}_{c}") for i in range(2)] for r in range(n.ROWS)]

        k_free = [lock(mt, init=1) for _ in range(4)]
        k_full = [lock(mt, init=0) for _ in range(4)]
        v_free = [lock(mt, init=1) for _ in range(2)]
        v_full = [lock(mt, init=0) for _ in range(2)]
        mq_free = [lock(mt, init=n.ROWS) for _ in range(2)]
        mq_full = [lock(mt, init=0) for _ in range(2)]
        mg_free = [lock(mt, init=n.ROWS) for _ in range(2)] if n.HAS_GATE else []
        mg_full = [lock(mt, init=0) for _ in range(2)] if n.HAS_GATE else []
        mo_free = [[lock(mt, init=1) for _ in range(2)] for _ in range(n.ROWS)]
        mo_full = [[lock(mt, init=0) for _ in range(2)] for _ in range(n.ROWS)]

        chains = [
            Chain(
                DMAChannelDir.S2MM,
                MT_S2MM_K,
                [
                    Bd(kb[i & 1], k_free[i], k_full[i], offset=(i >> 1) * n.MX_BLOCK_WORDS, length=n.MX_BLOCK_WORDS)
                    for i in range(4)
                ],
            ),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [Bd(vb[i], v_free[i], v_full[i]) for i in range(2)]),
            Chain(
                DMAChannelDir.S2MM,
                MT_S2MM_Q,
                [Bd(mq[i], mq_free[i], mq_full[i], acquire_count=n.ROWS, release_count=n.ROWS) for i in range(2)],
            ),
        ]
        if n.HAS_GATE:
            chains.append(
                Chain(
                    DMAChannelDir.S2MM,
                    MT_S2MM_G,
                    [Bd(mg[i], mg_free[i], mg_full[i], acquire_count=n.ROWS, release_count=n.ROWS) for i in range(2)],
                )
            )
        chains += [
            Chain(
                DMAChannelDir.MM2S,
                MT_MM2S_K,
                [
                    Bd(kb[i & 1], k_full[i], k_free[i], offset=(i >> 1) * n.MX_BLOCK_WORDS, length=n.MX_BLOCK_WORDS, **k_1blk_dims)
                    for i in range(4)
                ],
            ),
            Chain(
                DMAChannelDir.MM2S,
                MT_MM2S_V,
                [Bd(vb[i], v_full[i], v_free[i], **vt_dims) for i in range(2)],
            ),
            Chain(
                DMAChannelDir.MM2S,
                MT_MM2S_O,
                [Bd(mo[r][i], mo_full[r][i], mo_free[r][i]) for i in range(2) for r in range(n.ROWS)],
            ),
        ]
        for r in range(n.ROWS):
            mine = dict(offset=r * n.QM_CORE_WORDS, length=n.QM_CORE_WORDS)
            qg = []
            for i in range(2):
                qg.append(Bd(mq[i], mq_full[i], mq_free[i], offset=r * n.QM_CORE_WORDS, length=n.QM_CORE_WORDS, **qm_dims))
                if n.HAS_GATE:
                    qg.append(Bd(mg[i], mg_full[i], mg_free[i], **mine))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_QG[r], qg))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_O[r], [Bd(mo[r][i], mo_free[r][i], mo_full[r][i]) for i in range(2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        init_eye = external_func("attn_prefill_mx_init", inputs=[eye_ty], link_with=obj)
        kernel = external_func(
            "attn_prefill_mx_core",
            inputs=[q_ty, kv_ty, kv_ty, y_ty, y_ty, y_ty, y_ty, p_ty, eye_ty, bl_ty, hdr_ty] + [np.int32] * 2,
            link_with=obj,
        )

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(
                    c,
                    shim,
                    WireBundle.Control32,
                    channel,
                    [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}],
                )
        if not trace_size:
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, init_eye, kernel)
            mem_tile(mems[c], c)

        # Broadcast 1-to-4 flows FIRST so pathfinder routes them cleanly before unicast flows
        for c in range(n.COLS):
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_K, cores[c][r], CT_S2MM_KV)
                flow(mems[c], WireBundle.DMA, MT_MM2S_V, cores[c][r], WireBundle.Core, PORT_V)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_K, mems[c], MT_S2MM_K)
            dma_flow(shims[c], n.SHIM_V, mems[c], MT_S2MM_V)
            dma_flow(shims[c], n.SHIM_Q, mems[c], MT_S2MM_Q)
            if n.HAS_GATE:
                dma_flow(shims[c], n.SHIM_G, mems[c], MT_S2MM_G)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_QG[r], cores[c][r], CT_S2MM_QG)
                flow(cores[c][r], WireBundle.Core, PORT_OUT, mems[c], WireBundle.DMA, MT_S2MM_O[r])
            dma_flow(mems[c], MT_MM2S_O, shims[c], n.SHIM_OUT)

        if not trace_size:
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: column 0 cores and its mem tile, one call of TRACE_L tokens at TRACE_POS ----
        from design.common import trace_api as ptrace
        traces = ptrace.add_traces(
            trace_size,
            cores=cores[0],
            memtiles=mems[:1],
            memtile_channel=(MT_S2MM_K, MT_MM2S_V),
            first_packet_id=16,
        )
        L, blocks, kv_rows = n.TRACE_L, n.TRACE_BLOCKS, n.TRACE_KV_ROWS
        groups = -(-L // n.TOKENS)
        assert groups > 2 * n.ROWS
        mx_head_words = kv_rows * n.MX_ROW_WORDS
        cap_words = blocks * n.SBLOCK_WORDS
        dump_at = n.KV_HEADS * cap_words
        row_words = n.KV_HEADS * n.QM_WORDS
        gate_words = n.KV_HEADS * n.QM_WORDS
        step = n.COLS * n.TOKENS
        names = {}
        for c in range(n.COLS):
            for key, channel, direction in (
                ("k", n.SHIM_K, DMAChannelDir.MM2S),
                ("v", n.SHIM_V, DMAChannelDir.MM2S),
                ("q", n.SHIM_Q, DMAChannelDir.MM2S),
                ("g", n.SHIM_G, DMAChannelDir.MM2S),
                ("o", n.SHIM_OUT, DMAChannelDir.S2MM),
            ):
                if key == "g" and not n.HAS_GATE:
                    continue
                names[key, c] = f"apr_shim_{key}_{c}"
                shim_dma_allocation(names[key, c], shims[c], direction, channel)
        col_groups = [(groups - c + n.COLS - 1) // n.COLS if groups > c else 0 for c in range(n.COLS)]

        def linear(name, bd, buf, at, words, **kw):
            npu_dma_memcpy_nd(
                metadata=name,
                bd_id=bd,
                mem=buf,
                offsets=[0, 0, 0, at],
                sizes=[1, 1, 1, words],
                strides=[0, 0, 0, 1],
                **kw,
            )

        hdr_t = vector(2 * n.HDR_WORDS, np.int32)
        q_t = vector(groups * n.TOKENS * row_words, np.int32)
        gate_t = vector(groups * n.TOKENS * gate_words, np.int32)
        cache_t = vector(n.KV_HEADS * mx_head_words, np.int32)
        scratch_t = vector(dump_at + n.DUMP_WORDS, np.int32)

        def push_q(c, h, q, gate, scratch):
            ng = col_groups[c]
            pad = -ng % n.ROWS
            npu_dma_memcpy_nd(
                metadata=names["q", c],
                bd_id=n.SHIM_BD_Q,
                mem=q,
                offsets=[0, 0, 0, c * n.TOKENS * row_words + h * n.QM_WORDS],
                sizes=[ng, 1, n.TOKENS, n.QM_WORDS],
                strides=[step * row_words, 0, row_words, 1],
            )
            if n.HAS_GATE:
                npu_dma_memcpy_nd(
                    metadata=names["g", c],
                    bd_id=n.SHIM_BD_GATE,
                    mem=gate,
                    offsets=[0, 0, 0, c * n.TOKENS * gate_words + h * n.QM_WORDS],
                    sizes=[ng, 1, n.TOKENS, n.QM_WORDS],
                    strides=[step * gate_words, 0, gate_words, 1],
                )
            if pad:
                linear(names["q", c], n.SHIM_BD_Q + 1, scratch, dump_at, pad * n.QM_CORE_WORDS)
                if n.HAS_GATE:
                    linear(names["g", c], n.SHIM_BD_GATE + 1, scratch, dump_at, pad * n.QM_CORE_WORDS)

        def body(hdr, q, gate, k, v, scratch, out):
            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):
                npu_dma_memcpy_nd(
                    metadata=names["k", c],
                    bd_id=n.SHIM_BD_HDR,
                    mem=hdr,
                    offsets=[0, 0, 0, 0],
                    sizes=[1, 1, 2 * n.BLK, n.MX_POP_WORDS],
                    strides=[0, 0, n.MX_POP_WORDS, 1],
                )
            # Phase 1: V -> bf16 V^T in scratch
            for c in range(n.COLS):
                cnt = (blocks - c + n.COLS - 1) // n.COLS
                pad_dq = (n.DQ_GROUP - (n.KV_HEADS * cnt) % n.DQ_GROUP) % n.DQ_GROUP
                for h in range(n.KV_HEADS):
                    npu_dma_memcpy_nd(
                        metadata=names["k", c],
                        bd_id=n.SHIM_BD_V_IN + h,
                        mem=v,
                        offsets=[0, 0, 0, h * mx_head_words + c * n.MX_BLOCK_WORDS],
                        sizes=[cnt, 1, 2 * n.BLK, n.MX_POP_WORDS],
                        strides=[n.COLS * n.MX_BLOCK_WORDS, 0, n.MX_POP_WORDS, 1],
                    )
                    out_cnt = cnt + (pad_dq if h == n.KV_HEADS - 1 else 0)
                    npu_dma_memcpy_nd(
                        metadata=names["o", c],
                        bd_id=n.SHIM_BD_VT_OUT + h,
                        mem=scratch,
                        offsets=[0, 0, 0, h * cap_words + c * n.SBLOCK_WORDS],
                        sizes=[out_cnt, 1, 16, n.SBLOCK_WORDS // 16],
                        strides=[n.COLS * n.SBLOCK_WORDS, 0, n.SBLOCK_WORDS // 16, 1],
                        issue_token=(h == n.KV_HEADS - 1),
                    )
            for c in range(n.COLS):
                for _ in range(n.KV_HEADS):
                    npu_dma_wait(names["o", c])
            # Phase 2: attention rounds
            for h in range(n.KV_HEADS):
                for c in range(n.COLS):
                    ng = col_groups[c]
                    if not ng:
                        continue
                    rounds = -(-ng // n.ROWS)
                    push_q(c, h, q, gate, scratch)
                    npu_dma_memcpy_nd(
                        metadata=names["k", c],
                        bd_id=n.SHIM_BD_K,
                        mem=k,
                        offsets=[0, 0, 0, h * mx_head_words],
                        sizes=[rounds, blocks, 2 * n.BLK, n.MX_POP_WORDS],
                        strides=[0, n.MX_BLOCK_WORDS, n.MX_POP_WORDS, 1],
                    )
                    for r_i in range(rounds):
                        npu_dma_memcpy_nd(
                            metadata=names["v", c],
                            bd_id=n.SHIM_BD_VT + r_i,
                            mem=scratch,
                            offsets=[0, 0, 0, h * cap_words],
                            sizes=[blocks // n.PASS, n.TILES, n.PASS, n.PIECE_WORDS],
                            strides=[n.PASS * n.SBLOCK_WORDS, n.OUT_CHUNK_WORDS, n.SBLOCK_WORDS, 1],
                        )
                    npu_dma_memcpy_nd(
                        metadata=names["o", c],
                        bd_id=n.SHIM_BD_OUT,
                        mem=out,
                        offsets=[0, 0, 0, c * n.TOKENS * row_words + h * n.QM_WORDS],
                        sizes=[ng, 1, n.TOKENS, n.QM_WORDS],
                        strides=[step * row_words, 0, row_words, 1],
                        issue_token=True,
                    )
                    if -ng % n.ROWS:
                        linear(names["o", c], n.SHIM_BD_OUT + 1, scratch, dump_at, (-ng % n.ROWS) * n.QM_CORE_WORDS, issue_token=True)
                for c in range(n.COLS):
                    if col_groups[c]:
                        npu_dma_wait(names["o", c])
                        if -col_groups[c] % n.ROWS:
                            npu_dma_wait(names["o", c])

        if n.HAS_GATE:
            @runtime_sequence(hdr_t, q_t, gate_t, cache_t, cache_t, scratch_t, q_t)
            def sequence(hdr, q, gate, k, v, scratch, out):
                body(hdr, q, gate, k, v, scratch, out)
        else:
            @runtime_sequence(hdr_t, q_t, cache_t, cache_t, scratch_t, q_t)
            def sequence(hdr, q, k, v, scratch, out):
                body(hdr, q, None, k, v, scratch, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default attn_prefill/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write attn_prefill_mx_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="trace buffer bytes (make trace); 0: no trace")
    args = ap.parse_args()
    numbers = make_numbers(args.config)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers, args.trace_size)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main()
