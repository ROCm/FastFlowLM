#!/usr/bin/env python3
#===- vision_attn_ovlp_design.py - 3-attn + 1-pack overlapped vision_attn ---===#
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===#
"""3 attention cores (rows 0..2) + 1 dedicated K/V pack core (row 3) per column.

Core 3 packs K and V in exact replay order (hdr -> [K, V0, V1] per pass) over a
single MS 0 stream into a 2-slot double-buffered MemTile kv_store[0..1].
Cores 0..2 attend to head h while Core 3 packs head h+1 in parallel (100% overlap
for heads 1..total-1). Optimal for small/medium S (blocks <= 6, e.g. S=64, 264).
"""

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

ATTN_CORES = 3
STACK_BYTES = 4096
MT_WORDS = 3 * 1024 * 1024 // 4

CORE_LOCK_BASE = 48
# Attention cores (0..2)
LOCK_Q_PROD = 0
LOCK_Q_CONS = 1
LOCK_O_PROD = 2
LOCK_O_CONS = 3
# Pack core (3)
LOCK_K_PROD = 0
LOCK_K_CONS = 1
LOCK_V_PROD = 2
LOCK_V_CONS = 3

CT_S2MM_Q = 0
CT_MM2S_O = 0
CT_S2MM_K = 0
CT_S2MM_V = 1
CT_PORT_KV_IN = 1
CT_PORT_KV_OUT = 0

# MemTile channels (5 S2MM, 5 MM2S <= 6 HW limit)
MT_S2MM_KV = 0
MT_S2MM_Q = 1
MT_S2MM_O0 = 2   # 2..4 for attn cores 0..2

MT_MM2S_KV = 0
MT_MM2S_Q0 = 1   # 1..3 for attn cores 0..2
MT_MM2S_O = 4

# MT_S2MM_KV BD IDs (4 BDs: 0=park, 1..2=pair s0->s1, 3=single s0)
BD_PK_PAIR = 1
BD_PK_S0 = 3

# MT_MM2S_KV BD IDs (11 BDs: 0=park, 1..4=pair, 5..6=s0_whole, 7..8=s1_split, 9..10=s0_split)
BD_KV_PAIR = 1
BD_KV_S0_WHOLE = 5
BD_KV_S1_SPLIT = 7
BD_KV_S0_SPLIT = 9


def params(cfg_path):
    rn = row_design.make_numbers(cfg_path, cols=3, rows=ATTN_CORES)
    n = Numbers("vision_attn_ovlp", f"vision_attn/iron/{os.path.basename(__file__)}")
    skip = {"PKG_NAME", "PROGRAM", "PP_IDX_Q", "PP_LEN", "SHIM_KV", "SHIM_Q", "SHIM_O",
            "BD_KV", "BD_Q", "BD_O", "COL_SEGS", "KV_FIFO_LEN", "TRACE_R", "TRACE_O_ROW"}
    for it in rn._items:
        if it.name not in skip:
            n.add(it.name, it.value, it.doc)
    n.add("PROGRAM", "vision_attn_ovlp", "Program name of the overlapped 3+1 attention image.")
    D = n.HEAD_DIM
    if D % 8 != 0:
        sys.exit(f"vision_attn_ovlp: HEAD_DIM must be a multiple of 8, got {D}")
    n.add("ATTN_CORES", ATTN_CORES, "3 dedicated attention cores (rows 0..2) per column.")
    n.add("HEAD_WORDS", D // 2, "int32 words of one raw row (HEAD_DIM bf16).")
    n.add("ROW_WORDS", n.DQ // 2, "int32 words of one padded row in L1 (DQ bf16).")
    n.add("REC_ROWS", n.QROWS, "Rows of one raw q/k/v block.")
    n.add("SEND_WORDS", n.REC_ROWS * n.HEAD_WORDS, "int32 words of one raw 64-row block on the wire.")
    n.add("REC_WORDS", n.REC_ROWS * n.ROW_WORDS, "int32 words of one padded 64-row block in L1.")
    n.add("OCTETS", D // 8, "Groups of 8 head-dim lanes for 128-bit vrec8 V transpose.")
    n.add("VT1_ROWS", n.L_LANE + 1, "Active rows of Tile 1 V^T per key half.")
    n.add("CHUNK_WORDS", n.IMG_WORDS, "int32 words of one 4 KiB stream image chunk.")
    n.add("HDR_WORDS", 64, "64 int32 words (4 vecs = 256 B) header (k0 + meta), sent once per head.")
    n.add("META_IDX_S", 0, "Header meta word: S.")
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
    n.add("MAX_BLOCKS", max_blocks, "Max key blocks fitting 2 MemTile kv_store slots and 10-bit wrap.")
    n.add("KV_SLOT_STRIDE", n.HDR_WORDS + max_blocks * n.BLOCK_WORDS, "Word stride between kv_store[0] and kv_store[1].")
    n.add("KV_AT", 0, "int32 offset of kv_store in MemTile.")
    n.add("MQ_AT", kv_avail, "int32 offset of raw Q ring in MemTile.")
    n.add("MO_AT", kv_avail + q_words_total, "int32 offset of O ring in MemTile.")
    assert n.MO_AT + o_words_total == MT_WORDS

    n.add("BANK_WORDS", 8192, "int32 words of one 32 KiB L1 bank.")
    n.add("B3_O_OFF", 2048, "int32 offset of o_buf inside attn Bank 3 (after 5th P block at 0..2047).")
    n.add("B3_Q_OFF", 2048 + n.REC_WORDS, "int32 offset of q_packed inside attn Bank 3 (after o).")
    assert 2 * n.REC_WORDS <= n.BANK_WORDS
    assert 2 * n.SEND_WORDS <= n.BANK_WORDS
    assert n.B3_Q_OFF + n.Q_WORDS <= n.BANK_WORDS

    n.add("PP_IDX_Q", 0, "Attn core ping-pong word 0: raw Q slot (0 or 1).")
    n.add("PP_IDX_K", 0, "Pack core ping-pong word 0: raw K slot (0 or 1).")
    n.add("PP_IDX_V", 1, "Pack core ping-pong word 1: raw V slot (0 or 1).")
    n.add("PP_LEN", 4, "int32 words of core ping-pong buffer.")

    for name, lid in (("Q_PROD", LOCK_Q_PROD), ("Q_CONS", LOCK_Q_CONS),
                      ("O_PROD", LOCK_O_PROD), ("O_CONS", LOCK_O_CONS),
                      ("K_PROD", LOCK_K_PROD), ("K_CONS", LOCK_K_CONS),
                      ("V_PROD", LOCK_V_PROD), ("V_CONS", LOCK_V_CONS)):
        n.add(f"CORE_LOCK_{name}", CORE_LOCK_BASE + lid, f"Hardware lock id of {name}.")

    n.add("MT_S2MM_KV", MT_S2MM_KV, "MemTile S2MM channel from Core 3 K+V packer.")
    n.add("MT_MM2S_KV", MT_MM2S_KV, "MemTile MM2S channel for KV broadcast replay to Cores 0..2.")
    for name, val in (("BD_PK_PAIR", BD_PK_PAIR), ("BD_PK_S0", BD_PK_S0),
                      ("BD_KV_PAIR", BD_KV_PAIR), ("BD_KV_S0_WHOLE", BD_KV_S0_WHOLE),
                      ("BD_KV_S1_SPLIT", BD_KV_S1_SPLIT), ("BD_KV_S0_SPLIT", BD_KV_S0_SPLIT)):
        n.add(name, val, f"MemTile BD index {name}.")

    n.add("SHIM_MM2S_K", 0, "Shim MM2S channel (AXI 0) for param and K rows -> Core 3.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel (AXI 0) for output O.")
    n.add("SHIM_MM2S_Q", 2, "Shim MM2S channel (AXI 1) for raw Q rows.")
    n.add("SHIM_MM2S_V", 3, "Shim MM2S channel (AXI 1) for V rows -> Core 3.")
    n.add("SHIM_BD_PARAM_K", 0, "Shim BD (AXI 0) for Core 3 param record.")
    n.add("SHIM_BD_K", 1, "Shim BD (AXI 0) for whole heads K.")
    n.add("SHIM_BD_K_SPLIT", 2, "First shim BD (AXI 0) for split heads K.")
    n.add("SHIM_BD_OUT_WHOLE", 8, "Shim BD (AXI 0) for whole heads O.")
    n.add("SHIM_BD_OUT_SPLIT", 9, "First shim BD (AXI 0) for split heads O.")
    n.add("SHIM_BD_Q", 16, "Shim BD (AXI 1) for whole heads Q.")
    n.add("SHIM_BD_Q_SPLIT", 17, "First shim BD (AXI 1) for split heads Q.")
    n.add("SHIM_BD_V", 21, "Shim BD (AXI 1) for whole heads V.")
    n.add("SHIM_BD_V_SPLIT", 22, "First shim BD (AXI 1) for split heads V.")
    return n


def design(n):
    qin_ty = vector(2 * n.REC_WORDS, np.int32)
    hdr_ty = vector(n.HDR_WORDS, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    bank_ty = vector(n.BANK_WORDS, np.int32)
    arena_ty = vector(MT_WORDS, np.int32)

    rec = dict(length=n.SEND_WORDS, sizes=(n.REC_ROWS, n.HEAD_WORDS), strides=(n.ROW_WORDS, 1))
    vrec = dict(length=n.SEND_WORDS, sizes=(n.REC_ROWS, n.OCTETS, 4), strides=(4, 4 * n.REC_ROWS, 1))

    def attn_core_tile(ct, c, r, run_cn, init_cn):
        at = STACK_BYTES
        q_in = buffer(ct, qin_ty, name=f"vo_qin_{c}_{r}", address=at)
        at = (at + 4 * 2 * n.REC_WORDS + 127) // 128 * 128
        hdr = buffer(ct, hdr_ty, name=f"vo_hdr_{c}_{r}", address=at)
        at = (at + 4 * n.HDR_WORDS + 127) // 128 * 128
        pp = buffer(ct, pp_ty, name=f"vo_pp_{c}_{r}", address=at)
        at = (at + 4 * n.PP_LEN + 127) // 128 * 128
        assert at <= 0x08000, f"Bank 0 overflow on {c}_{r}: {at}"
        b1 = buffer(ct, bank_ty, name=f"vo_b1_{c}_{r}", address=0x08000)
        b2 = buffer(ct, bank_ty, name=f"vo_b2_{c}_{r}", address=0x10000)
        b3 = buffer(ct, bank_ty, name=f"vo_b3_{c}_{r}", address=0x18000)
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
                Chain(DMAChannelDir.MM2S, CT_MM2S_O, [Bd(b3, o_cons, o_prod, offset=n.B3_O_OFF, packet=(0, 16 + r), **rec)]),
            ])

    def pack_core_tile(ct, c, run_pk, init_pk):
        at = STACK_BYTES
        hdr = buffer(ct, hdr_ty, name=f"vo_hdr_{c}_3", address=at)
        at = (at + 4 * n.HDR_WORDS + 127) // 128 * 128
        pp = buffer(ct, pp_ty, name=f"vo_pp_{c}_3", address=at)
        at = (at + 4 * n.PP_LEN + 127) // 128 * 128
        assert at <= 0x08000
        b1 = buffer(ct, bank_ty, name=f"vo_b1_{c}_3", address=0x08000)  # k_in[0..1]
        b2 = buffer(ct, bank_ty, name=f"vo_b2_{c}_3", address=0x10000)  # v_in[0..1]
        b3 = buffer(ct, bank_ty, name=f"vo_b3_{c}_3", address=0x18000)  # vt1_buf
        k_prod = lock(ct, lock_id=LOCK_K_PROD, init=2)
        k_cons = lock(ct, lock_id=LOCK_K_CONS, init=0)
        v_prod = lock(ct, lock_id=LOCK_V_PROD, init=2)
        v_cons = lock(ct, lock_id=LOCK_V_CONS, init=0)

        @core(ct, stack_size=STACK_BYTES)
        def _():
            init_pk(pp)
            for _ in range_(sys.maxsize):
                run_pk(hdr, b1, pp, constant(c))

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_K, [
                    Bd(b1, k_prod, k_cons, offset=s * n.REC_WORDS, **rec) for s in range(2)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_V, [
                    Bd(b2, v_prod, v_cons, offset=s * n.SEND_WORDS, **vrec) for s in range(2)]),
            ])

    def mem_tile(mt, c):
        arena = buffer(mt, arena_ty, name=f"vo_mt_{c}", address=0)
        kv_free = [lock(mt, init=1), lock(mt, init=1)]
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
        s0, s1 = n.KV_AT, n.KV_AT + n.KV_SLOT_STRIDE
        b0, b1 = s0 + hdr_w, s1 + hdr_w
        init_head_w = hdr_w + 2 * n.BLOCK_WORDS
        init_body_w = 2 * 2 * n.BLOCK_WORDS

        # MT_S2MM_KV: 4 BDs (0=park, 1..2=pair s0->s1, 3=single s0)
        pk_chains = [
            park(),                                                                          # 0
            ([
                Bd(arena, kv_free[0], kv_ready[0], offset=s0, length=init_head_w),           # 1
                Bd(arena, kv_free[1], kv_ready[1], offset=s1, length=init_head_w),           # 2
            ], False),
            ([
                Bd(arena, kv_free[0], kv_ready[0], offset=s0, length=init_head_w + 64),      # 3
            ], False),
        ]

        # MT_MM2S_KV: 11 BDs (0=park, 1..4=pair, 5..6=s0_whole, 7..8=s1_split, 9..10=s0_split)
        kv_chains = [
            park(),                                                                          # 0
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w),                       # 1
                Bd(arena, None, kv_free[0], offset=b0, length=init_body_w),                  # 2
                Bd(arena, kv_ready[1], None, offset=s1, length=hdr_w),                       # 3
                Bd(arena, None, kv_free[1], offset=b1, length=init_body_w),                  # 4
            ], False),
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w),                       # 5
                Bd(arena, None, kv_free[0], offset=b0, length=init_body_w + 1024),           # 6
            ], False),
            ([
                Bd(arena, kv_ready[1], None, offset=s1, length=hdr_w),                       # 7
                Bd(arena, None, kv_free[1], offset=b1, length=init_body_w + 2048),           # 8
            ], False),
            ([
                Bd(arena, kv_ready[0], None, offset=s0, length=hdr_w),                       # 9
                Bd(arena, None, kv_free[0], offset=b0, length=init_body_w + 3072),           # 10
            ], False),
        ]

        channels = [
            (DMAChannelDir.S2MM, MT_S2MM_KV, pk_chains),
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
        run_cn = external_func("vision_attn_ovlp_cn", inputs=[qin_ty, hdr_ty, bank_ty, pp_ty, i32], link_with="vision_attn_ovlp_cn.o")
        init_cn = external_func("vision_attn_ovlp_cn_init", inputs=[pp_ty], link_with="vision_attn_ovlp_cn.o")
        run_pk = external_func("vision_attn_ovlp_pack", inputs=[hdr_ty, bank_ty, pp_ty, i32], link_with="vision_attn_ovlp_pack.o")
        init_pk = external_func("vision_attn_ovlp_pack_init", inputs=[pp_ty], link_with="vision_attn_ovlp_pack.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, 2 + r) for r in range(4)] for c in range(n.COLS)]
        for c in range(n.COLS):
            for r in range(ATTN_CORES):
                attn_core_tile(cores[c][r], c, r, run_cn, init_cn)
            pack_core_tile(cores[c][3], c, run_pk, init_pk)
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
            dma_flow(shims[c], n.SHIM_MM2S_K, cores[c][3], CT_S2MM_K)
            dma_flow(shims[c], n.SHIM_MM2S_V, cores[c][3], CT_S2MM_V)
            flow(cores[c][3], WireBundle.Core, CT_PORT_KV_OUT, mems[c], WireBundle.DMA, MT_S2MM_KV)
            for r in range(ATTN_CORES):
                flow(mems[c], WireBundle.DMA, MT_MM2S_KV, cores[c][r], WireBundle.Core, CT_PORT_KV_IN)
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
