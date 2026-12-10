#!/usr/bin/env python3
#===- vision_attn_fused_design.py - all-12-core fused vision attention -*- Python -*-===#
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# All 12 cores (3 cols x 4 rows) run attention (`GROUP_ROWS = 256`).
# Per column c (0..2):
#   - Core 2 (c, 4): reads param + raw K rows from Shim MM2S 0 (AXI 0) -> S2MM 1,
#     packs 1 header chunk (k0 + meta) + 3*blocks K chunks to Core MS 0 -> MT_S2MM_4.
#   - Core 3 (c, 5): reads param + raw V rows from Shim MM2S 3 (AXI 1) -> S2MM 1,
#     transposes V -> V^T and streams 3*blocks V^T chunks to Core MS 0 -> MT_S2MM_6.
#   - Both K and V pack in parallel directly into the interleaved [hdr, K_pass, VT_pass]
#     layout in MemTile kv_store, then all 4 cores run attention on every round of that head.
#   - All 4 cores receive raw Q via static ring Shim MM2S 2 -> MT_S2MM_5 -> MT_MM2S_1..4 ->
#     Core S2MM 0, and emit O via hardware DMA Core MM2S 0 -> MT_S2MM_0..3 -> MT_MM2S_5 ->
#     Shim S2MM 0 (100% circuit-switched, zero packetflow on data paths).
#
#===----------------------------------------------------------------------===#

import argparse
import os
import sys

import numpy as np

from aie.ir import AttrBuilder
from launch_routes import launch_routes
from aie.dialects.aie import (
    AIEDevice,
    DMAChannelDir,
    LockAction,
    WireBundle,
    dma_bd,
    dma_start,
    end,
    next_bd,
    use_lock,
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
from aie.helpers.dialects.scf import _for as range_
from aie.ir import IntegerAttr, IntegerType
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector

import vision_attn_row_design as row_design

ATTN_CORES = 4
STACK_BYTES = 2048
L1_BYTES = 128 * 1024
MT_WORDS = 3 * 1024 * 1024 // 4

CORE_LOCK_BASE = 48
LOCK_Q_PROD, LOCK_Q_CONS = 0, 1
LOCK_O_PROD, LOCK_O_CONS = 2, 3
LOCK_KV_PROD, LOCK_KV_CONS = 4, 5

CT_S2MM_Q = 0
CT_S2MM_KV = 1
CT_MM2S_O = 0
CT_PORT_KV_IN = 1
CT_PORT_KV_OUT = 0

MT_S2MM_O0 = 0
MT_S2MM_K = 4
MT_S2MM_Q = 5
MT_S2MM_V = 6
MT_MM2S_KV = 0
MT_MM2S_Q0 = 1
MT_MM2S_O = 5

# 2-slot BD layout on MT_S2MM_K (5 BDs/slot: +0 hdr, +1 p4, +2 p4_end, +3 tail1, +4 tail_end),
# MT_S2MM_V (6 BDs/slot: +0 p4_alone, +1 p4_head, +2 t_alone, +3 t1_head, +4 t1_mid, +5 t_end),
# and MT_MM2S_KV (pkt 20 = all 4 cores, pkt 21 = cores 0..1 only for last-round overlap).
BD_K_S0 = 1
BD_K_S1 = 6
BD_V_S0 = 1
BD_V_S1 = 7
BD_KV_S0_WHOLE = 1    # 1: hdr, 2: body
BD_KV_S0_SPLIT = 3    # 3: hdr, 4: body
BD_KV_PAIR_OVLP = 5   # 5: s0_hdr, 6: s0_a, 7: s0_b, 8: s1_hdr, 9: s1_a, 10: s1_b
BD_KV_S0_OVLP = 11    # 11: s0_hdr, 12: s0_a, 13: s0_b
BD_KV_S1_SPLIT = 14   # 14: s1_hdr, 15: s1_body


def params(cfg_path):
    rn = row_design.make_numbers(cfg_path, cols=3, rows=ATTN_CORES)
    n = Numbers("vision_attn_fused", f"vision_attn/iron/{os.path.basename(__file__)}")
    skip = {"PKG_NAME", "PROGRAM", "PP_IDX_Q", "PP_LEN", "SHIM_KV", "SHIM_Q", "SHIM_O",
            "BD_KV", "BD_Q", "BD_O", "COL_SEGS", "KV_FIFO_LEN", "TRACE_R", "TRACE_O_ROW"}
    for it in rn._items:
        if it.name not in skip:
            n.add(it.name, it.value, it.doc)
    n.add("PROGRAM", "vision_attn_fused", "Program name of the fused attention image.")
    D = n.HEAD_DIM
    if D % 8 != 0:
        sys.exit(f"vision_attn_fused: HEAD_DIM must be a multiple of 8, got {D}")
    n.add("ATTN_CORES", ATTN_CORES, "All 4 cores per column run attention.")
    n.add("HEAD_WORDS", D // 2, "int32 words of one raw row (HEAD_DIM bf16).")
    n.add("ROW_WORDS", n.DQ // 2, "int32 words of one padded row in L1 (DQ bf16).")
    n.add("REC_ROWS", n.QROWS, "Rows of one raw q/k/v block.")
    n.add("SEND_WORDS", n.REC_ROWS * n.HEAD_WORDS, "int32 words of one raw 64-row block on the wire.")
    n.add("REC_WORDS", n.REC_ROWS * n.ROW_WORDS, "int32 words of one padded 64-row block in L1.")
    n.add("OCTETS", D // 8, "Groups of 8 head-dim lanes for 128-bit vrec8 V transpose.")
    n.add("VT1_ROWS", n.L_LANE + 1, "Active rows of Tile 1 V^T per key half (tail + ones lane).")
    n.add("VT_BLOCK_WORDS", (2 * 64 + 2 * n.VT1_ROWS) * 32 // 2, "int32 words of one V^T block in core 3 L1.")
    n.add("CHUNK_WORDS", n.IMG_WORDS, "int32 words of one 4 KiB stream image chunk.")
    n.add("HDR_WORDS", 64, "int32 words of core header buffer (48 k0 + 16 meta = 256 B).")
    n.add("META_IDX_S", 0, "Header meta word: S (real token count).")
    n.add("META_IDX_BLOCKS", 1, "Header meta word: key blocks.")
    n.add("META_IDX_Q0", 2, "Header meta word: starting Q item of this head on this column.")
    n.add("META_IDX_ROUNDS", 3, "Header meta word: attention rounds of this head on this column.")

    n.add("PARAM_WORDS", 16, "int32 words in runtime param record.")
    n.add("PARAM_IDX_S", 0, "Param word: S.")
    n.add("PARAM_IDX_BLOCKS", 1, "Param word: key blocks.")
    n.add("PARAM_IDX_ITEMS", 2, "Param word: padded Q items (multiple of ATTN_CORES).")
    n.add("PARAM_IDX_WHOLE", 3, "Param word: whole heads per column.")
    n.add("PARAM_IDX_REM", 4, "Param word: remainder heads split across columns.")
    n.add("PARAM_IDX_SPLIT_Q0", 5, "Param words [5..7]: starting Q item of remainder head per column.")
    n.add("PARAM_IDX_SPLIT_ITEMS", 8, "Param words [8..10]: Q items of remainder head per column.")

    base_heads = n.HEADS // n.COLS
    rem_heads = n.HEADS % n.COLS
    n.add("BASE_HEADS", base_heads, "Whole heads owned by each column.")
    n.add("REM_HEADS", rem_heads, "Remainder heads split across columns by Q-rounds.")
    assert rem_heads < n.COLS

    o_words_total = ATTN_CORES * 2 * n.O_WORDS
    q_words_total = ATTN_CORES * 2 * n.SEND_WORDS
    kv_avail = MT_WORDS - o_words_total - q_words_total
    max_blocks = ((kv_avail // 2) - n.HDR_WORDS) // n.BLOCK_WORDS
    max_blocks = min(max_blocks, 1023 // (n.BLOCK_WORDS // n.CHUNK_WORDS))
    n.add("MAX_BLOCKS", max_blocks, "Maximum key blocks fitting 2 MemTile kv_store slots and 10-bit wrap.")
    n.add("KV_SLOT_STRIDE", n.HDR_WORDS + max_blocks * n.BLOCK_WORDS,
          "Word stride between double-buffered kv_store[0] and kv_store[1].")
    n.add("MAX_N4", max_blocks // 4, "D2 wrap count for p4 2D BDs.")
    n.add("KV_AT", 0, "int32 offset of kv_store in MemTile.")
    n.add("MQ_AT", kv_avail, "int32 offset of raw Q ring in MemTile.")
    n.add("MO_AT", kv_avail + q_words_total, "int32 offset of O ring in MemTile.")
    assert n.MO_AT + o_words_total == MT_WORDS

    n.add("BANK_WORDS", 8192, "int32 words of one 32 KiB L1 bank.")
    n.add("B2_VT3_OFF", n.SEND_WORDS, "int32 offset of vt[3] inside core 3 Bank 2 (after vrec).")
    n.add("B3_Q_OFF", n.REC_WORDS, "int32 offset of q_packed inside Bank 3 (after o).")
    assert 3 * n.VT_BLOCK_WORDS <= n.BANK_WORDS
    assert n.SEND_WORDS + n.VT_BLOCK_WORDS <= n.BANK_WORDS
    assert n.REC_WORDS + n.Q_WORDS <= n.BANK_WORDS

    n.add("PP_IDX_Q", 0, "Ping-pong word 0: raw Q slot (0 or 1).")
    n.add("PP_IDX_KV", 1, "Ping-pong word 1: raw K (core 2) or V (core 3) slot (0 or 1).")
    n.add("PP_LEN", 4, "int32 words of core ping-pong buffer.")

    for name, lid in (("Q_PROD", LOCK_Q_PROD), ("Q_CONS", LOCK_Q_CONS),
                      ("O_PROD", LOCK_O_PROD), ("O_CONS", LOCK_O_CONS),
                      ("KV_PROD", LOCK_KV_PROD), ("KV_CONS", LOCK_KV_CONS)):
        n.add(f"CORE_LOCK_{name}", CORE_LOCK_BASE + lid, f"Hardware lock id of {name}.")

    n.add("MT_S2MM_K", MT_S2MM_K, "MemTile S2MM channel from core 2 K pack.")
    n.add("MT_S2MM_V", MT_S2MM_V, "MemTile S2MM channel from core 3 V pack.")
    n.add("MT_MM2S_KV", MT_MM2S_KV, "MemTile MM2S channel for KV broadcast replay.")
    for name, val in (("BD_K_S0", BD_K_S0), ("BD_K_S1", BD_K_S1),
                      ("BD_V_S0", BD_V_S0), ("BD_V_S1", BD_V_S1),
                      ("BD_KV_S0_WHOLE", BD_KV_S0_WHOLE), ("BD_KV_S0_SPLIT", BD_KV_S0_SPLIT),
                      ("BD_KV_PAIR_OVLP", BD_KV_PAIR_OVLP), ("BD_KV_S0_OVLP", BD_KV_S0_OVLP),
                      ("BD_KV_S1_SPLIT", BD_KV_S1_SPLIT)):
        n.add(name, val, f"MemTile BD index {name}.")

    n.add("SHIM_MM2S_K", 0, "Shim MM2S channel (AXI 0) for param and K rows.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel (AXI 0) for output O.")
    n.add("SHIM_MM2S_Q", 2, "Shim MM2S channel (AXI 1) for raw Q rows.")
    n.add("SHIM_MM2S_V", 3, "Shim MM2S channel (AXI 1) for param and V rows.")
    n.add("SHIM_BD_PARAM_K", 0, "Shim BD (AXI 0) for core 2 param record.")
    n.add("SHIM_BD_K", 1, "Shim BD (AXI 0) for whole heads K.")
    n.add("SHIM_BD_K_SPLIT", 2, "First shim BD (AXI 0) for split heads K (up to 2).")
    n.add("SHIM_BD_OUT_WHOLE", 8, "Shim BD (AXI 0) for whole heads O.")
    n.add("SHIM_BD_OUT_SPLIT", 9, "First shim BD (AXI 0) for split heads O (up to 2).")
    n.add("SHIM_BD_Q", 16, "Shim BD (AXI 1) for whole heads Q.")
    n.add("SHIM_BD_Q_SPLIT", 17, "First shim BD (AXI 1) for split heads Q (up to 2).")
    n.add("SHIM_BD_PARAM_V", 20, "Shim BD (AXI 1) for core 3 param record.")
    n.add("SHIM_BD_V", 21, "Shim BD (AXI 1) for whole heads V.")
    n.add("SHIM_BD_V_SPLIT", 22, "First shim BD (AXI 1) for split heads V (up to 2).")
    return n


def design(n):
    qin_ty = vector(2 * n.REC_WORDS, np.int32)
    hdr_ty = vector(n.HDR_WORDS, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    bank_ty = vector(n.BANK_WORDS, np.int32)
    arena_ty = vector(MT_WORDS, np.int32)

    rec = dict(length=n.SEND_WORDS, sizes=(n.REC_ROWS, n.HEAD_WORDS), strides=(n.ROW_WORDS, 1))
    vrec = dict(length=n.SEND_WORDS, sizes=(n.REC_ROWS, n.OCTETS, 4), strides=(4, 4 * n.REC_ROWS, 1))

    def make_core_buffers(ct, tag):
        at = STACK_BYTES
        q_in = buffer(ct, qin_ty, name=f"vf_qin_{tag}", address=at)
        at = (at + 4 * 2 * n.REC_WORDS + 127) // 128 * 128
        hdr = buffer(ct, hdr_ty, name=f"vf_hdr_{tag}", address=at)
        at = (at + 4 * n.HDR_WORDS + 127) // 128 * 128
        pp = buffer(ct, pp_ty, name=f"vf_pp_{tag}", address=at)
        at = (at + 4 * n.PP_LEN + 127) // 128 * 128
        assert at <= 0x08000, f"Bank 0 overflow on {tag}: {at}"
        b1 = buffer(ct, bank_ty, name=f"vf_b1_{tag}", address=0x08000)
        b2 = buffer(ct, bank_ty, name=f"vf_b2_{tag}", address=0x10000)
        b3 = buffer(ct, bank_ty, name=f"vf_b3_{tag}", address=0x18000)
        return q_in, hdr, pp, b1, b2, b3

    def core_pack_tile(ct, c, r, run_fn, init_fn, kv_bd_kw):
        q_in, hdr, pp, b1, b2, b3 = make_core_buffers(ct, f"{c}_{r}")
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        o_prod = lock(ct, lock_id=LOCK_O_PROD, init=1)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)
        kv_prod = lock(ct, lock_id=LOCK_KV_PROD, init=0)
        kv_cons = lock(ct, lock_id=LOCK_KV_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            init_fn(pp)
            for _ in range_(sys.maxsize):
                run_fn(q_in, hdr, b1, pp, constant(c))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_Q, [
                    Bd(q_in, q_prod, q_cons, offset=s * n.REC_WORDS, **rec) for s in range(2)]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_O, [Bd(b3, o_cons, o_prod, offset=0, packet=(0, 16 + r), **rec)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_KV, [
                    Bd(b3, kv_prod, kv_cons, offset=0, **kv_bd_kw),
                    Bd(b2, kv_prod, kv_cons, offset=0, **kv_bd_kw),
                ]),
            ])

    def coren_tile(ct, c, r, run_cn, init_cn):
        q_in, hdr, pp, b1, b2, b3 = make_core_buffers(ct, f"{c}_{r}")
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        o_prod = lock(ct, lock_id=LOCK_O_PROD, init=1)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            init_cn(pp)
            for _ in range_(sys.maxsize):
                run_cn(q_in, hdr, b1, pp, constant(r))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_Q, [
                    Bd(q_in, q_prod, q_cons, offset=s * n.REC_WORDS, **rec) for s in range(2)]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_O, [Bd(b3, o_cons, o_prod, offset=0, packet=(0, 16 + r), **rec)]),
            ])

    def mem_tile(mt, c):
        arena = buffer(mt, arena_ty, name=f"vf_mt_{c}", address=0)
        kv_free = [lock(mt, init=2), lock(mt, init=2)]
        kv_ready = [lock(mt, init=0), lock(mt, init=0)]
        never = lock(mt, init=0)
        mq_prod = [lock(mt, init=2) for _ in range(ATTN_CORES)]
        mq_cons = [lock(mt, init=0) for _ in range(ATTN_CORES)]
        mo_prod = [lock(mt, init=2) for _ in range(ATTN_CORES)]
        mo_cons = [lock(mt, init=0) for _ in range(ATTN_CORES)]

        park_at = iter(range(16))
        def park():
            return ([Bd(arena, never, None, offset=next(park_at) * 16, length=16)], False)

        hdr_w = n.HDR_WORDS
        half_blk = n.BLOCK_WORDS // 2
        p4_half = 4 * half_blk
        p4_stride = 4 * n.BLOCK_WORDS
        max_n4 = n.MAX_N4
        p4_kw = dict(length=max_n4 * p4_half,
                     sizes=(max_n4, p4_half // n.CHUNK_WORDS, n.CHUNK_WORDS),
                     strides=(p4_stride, n.CHUNK_WORDS, 1))

        # 2-slot MT_S2MM_K: 5 BDs per slot (1..5 = slot 0, 6..10 = slot 1)
        k_chains = [park()]
        for s in range(2):
            base = n.KV_AT + s * n.KV_SLOT_STRIDE
            k_chains.append(([
                Bd(arena, kv_free[s], None, offset=base, length=hdr_w),                  # +0 hdr
                Bd(arena, None, None, offset=base + hdr_w, **p4_kw),                     # +1 p4
            ], False))
            k_chains.append(([
                Bd(arena, None, kv_ready[s], offset=base + hdr_w + 64, **p4_kw),         # +2 p4_end
            ], False))
            k_chains.append(([
                Bd(arena, None, None, offset=base + hdr_w + p4_stride, length=3 * half_blk),                          # +3 tail1
                Bd(arena, None, kv_ready[s], offset=base + hdr_w + p4_stride + 3 * n.BLOCK_WORDS, length=2 * half_blk), # +4 tail_end
            ], False))

        # 2-slot MT_S2MM_V: 6 BDs per slot (1..6 = slot 0, 7..12 = slot 1)
        v_chains = [park()]
        for s in range(2):
            base = n.KV_AT + s * n.KV_SLOT_STRIDE
            v_chains.append(([Bd(arena, kv_free[s], kv_ready[s], offset=base + hdr_w + p4_half, **p4_kw)], False))  # +0
            v_chains.append(([Bd(arena, kv_free[s], None, offset=base + hdr_w + p4_half + 64, **p4_kw)], False))    # +1
            v_chains.append(([Bd(arena, kv_free[s], kv_ready[s], offset=base + hdr_w + 2 * half_blk, length=2 * half_blk)], False)) # +2
            v_chains.append(([Bd(arena, kv_free[s], None, offset=base + hdr_w + 3 * half_blk, length=3 * half_blk)], False))        # +3
            v_chains.append(([
                Bd(arena, None, None, offset=base + hdr_w + p4_stride + 3 * half_blk, length=3 * half_blk),                           # +4
                Bd(arena, None, kv_ready[s], offset=base + hdr_w + p4_stride + 3 * n.BLOCK_WORDS + 2 * half_blk, length=2 * half_blk), # +5
            ], False))

        init_len = 2 * 2 * n.BLOCK_WORDS
        s0, s1 = n.KV_AT, n.KV_AT + n.KV_SLOT_STRIDE
        b0, b1 = s0 + hdr_w, s1 + hdr_w
        # MT_MM2S_KV: 16 BDs (0..15). HDR (64 words = 4 vecs) sent ONCE per head, BODY replayed rds times!
        # pkt 20 = all 4 cores, pkt 21 = cores 0..1 only
        kv_chains = [
            park(),                                                                                                     # 0
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 1
                Bd(arena, None, kv_free[0], offset=b0, length=init_len, release_count=2, packet=(0, 20)),               # 2
            ], False),
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 3
                Bd(arena, None, kv_free[0], offset=b0, length=init_len + 1024, release_count=2, packet=(0, 20)),        # 4
            ], False),
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 5
                Bd(arena, None, None, offset=b0, length=init_len, packet=(0, 20)),                                      # 6
                Bd(arena, None, kv_free[0], offset=b0, length=init_len, release_count=2, packet=(0, 21)),               # 7
                Bd(arena, kv_ready[1], None, offset=s1, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 8
                Bd(arena, None, None, offset=b1, length=init_len, packet=(0, 20)),                                      # 9
                Bd(arena, None, kv_free[1], offset=b1, length=init_len, release_count=2, packet=(0, 21)),               # 10
            ], False),
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 11
                Bd(arena, None, None, offset=b0, length=init_len + 2048, packet=(0, 20)),                               # 12
                Bd(arena, None, kv_free[0], offset=b0, length=init_len + 2048, release_count=2, packet=(0, 21)),        # 13
            ], False),
            ([
                Bd(arena, kv_ready[1], None, offset=s1, length=hdr_w, acquire_count=2, packet=(0, 20)),                 # 14
                Bd(arena, None, kv_free[1], offset=b1, length=init_len + 3072, release_count=2, packet=(0, 20)),        # 15
            ], False),
        ]

        channels = [
            (DMAChannelDir.S2MM, MT_S2MM_K, k_chains),
            (DMAChannelDir.S2MM, MT_S2MM_V, v_chains),
            (DMAChannelDir.MM2S, MT_MM2S_KV, kv_chains),
            (DMAChannelDir.S2MM, MT_S2MM_Q, [(
                [Bd(arena, mq_prod[r], mq_cons[r],
                    offset=n.MQ_AT + (r * 2 + s) * n.SEND_WORDS, length=n.SEND_WORDS)
                 for s in range(2) for r in range(ATTN_CORES)], True)]),
            (DMAChannelDir.MM2S, MT_MM2S_O, [(
                [Bd(arena, mo_cons[r], mo_prod[r],
                    offset=n.MO_AT + (r * 2 + s) * n.O_WORDS, length=n.O_WORDS)
                 for s in range(2) for r in range(ATTN_CORES)], True)]),
        ]
        for r in range(ATTN_CORES):
            channels.append((DMAChannelDir.MM2S, MT_MM2S_Q0 + r, [(
                [Bd(arena, mq_cons[r], mq_prod[r],
                    offset=n.MQ_AT + (r * 2 + s) * n.SEND_WORDS, length=n.SEND_WORDS)
                 for s in range(2)], True)]))
            channels.append((DMAChannelDir.S2MM, MT_S2MM_O0 + r, [(
                [Bd(arena, mo_prod[r], mo_cons[r],
                    offset=n.MO_AT + (r * 2 + s) * n.O_WORDS, length=n.O_WORDS)
                 for s in range(2)], True)]))

        @memtile_dma(mt)
        def _(block):
            at = 0
            for direction, channel, chains in channels:
                for bds, ring in chains:
                    first, stop = at + 1, at + 1 + len(bds)
                    if at == 0:
                        dma_start(direction, channel, dest=block[first], chain=block[stop])
                    else:
                        with block[at]:
                            dma_start(direction, channel, dest=block[first], chain=block[stop])
                    for i, b in enumerate(bds):
                        with block[first + i]:
                            if b.acq is not None:
                                use_lock(b.acq, LockAction.AcquireGreaterEqual, value=b.acquire_count)
                            bd_kw = dict(offset=b.offset, transfer_len=b.length)
                            if b.sizes:
                                bd_kw["sizes"] = b.sizes
                                bd_kw["strides"] = b.strides
                            if b.packet is not None:
                                bd_kw["packet"] = b.packet
                            dma_bd(b.buf, **bd_kw)
                            if b.rel is not None:
                                use_lock(b.rel, LockAction.Release, value=b.release_count)
                            if i + 1 < len(bds):
                                next_bd(block[first + i + 1])
                            elif ring:
                                next_bd(block[first])
                            else:
                                end()
                    at = stop
            with block[at]:
                end()

    i32 = IntegerType.get_signless(32)
    def constant(v):
        from aie.dialects.arith import constant as arith_const
        return arith_const(i32, IntegerAttr.get(i32, v))

    @device(AIEDevice.npu3)
    def body():
        run_ck = external_func("vision_attn_fused_ck", inputs=[qin_ty, hdr_ty, bank_ty, pp_ty, i32], link_with="vision_attn_fused_ck.o")
        init_ck = external_func("vision_attn_fused_ck_init", inputs=[pp_ty], link_with="vision_attn_fused_ck.o")
        run_cv = external_func("vision_attn_fused_cv", inputs=[qin_ty, hdr_ty, bank_ty, pp_ty, i32], link_with="vision_attn_fused_cv.o")
        init_cv = external_func("vision_attn_fused_cv_init", inputs=[pp_ty], link_with="vision_attn_fused_cv.o")
        run_cn = external_func("vision_attn_fused_cn", inputs=[qin_ty, hdr_ty, bank_ty, pp_ty, i32], link_with="vision_attn_fused_cn.o")
        init_cn = external_func("vision_attn_fused_cn_init", inputs=[pp_ty], link_with="vision_attn_fused_cn.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, 2 + r) for r in range(ATTN_CORES)] for c in range(n.COLS)]
        for c in range(n.COLS):
            coren_tile(cores[c][0], c, 0, run_cn, init_cn)
            coren_tile(cores[c][1], c, 1, run_cn, init_cn)
            core_pack_tile(cores[c][2], c, 2, run_ck, init_ck, rec)
            core_pack_tile(cores[c][3], c, 3, run_cv, init_cv, vrec)
            mem_tile(mems[c], c)

        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_MM2S_K, cores[c][2], CT_S2MM_KV)
            dma_flow(shims[c], n.SHIM_MM2S_V, cores[c][3], CT_S2MM_KV)
            flow(cores[c][2], WireBundle.Core, CT_PORT_KV_OUT, mems[c], WireBundle.DMA, MT_S2MM_K)
            flow(cores[c][3], WireBundle.Core, CT_PORT_KV_OUT, mems[c], WireBundle.DMA, MT_S2MM_V)
            packetflow(20, mems[c], WireBundle.DMA, MT_MM2S_KV,
                       [{"dest": cores[c][r], "port": WireBundle.Core, "channel": CT_PORT_KV_IN} for r in range(ATTN_CORES)],
                       keep_pkt_header=False)
            packetflow(21, mems[c], WireBundle.DMA, MT_MM2S_KV,
                       [{"dest": cores[c][r], "port": WireBundle.Core, "channel": CT_PORT_KV_IN} for r in range(2)],
                       keep_pkt_header=False)
            dma_flow(shims[c], n.SHIM_MM2S_Q, mems[c], MT_S2MM_Q)
            for r in range(ATTN_CORES):
                dma_flow(mems[c], MT_MM2S_Q0 + r, cores[c][r], CT_S2MM_Q)
            for r in range(ATTN_CORES):
                packetflow(16 + r, cores[c][r], WireBundle.DMA, CT_MM2S_O,
                           [{"dest": mems[c], "port": WireBundle.DMA, "channel": MT_S2MM_O0 + r}],
                           keep_pkt_header=False)
            dma_flow(mems[c], MT_MM2S_O, shims[c], n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(here, "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
    args = ap.parse_args()
    n = params(args.config)
    if args.header:
        n.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(n)
        ctx.module.operation.verify()
        print(ctx.module)


if __name__ == "__main__":
    main()
