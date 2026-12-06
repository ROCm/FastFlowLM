#
# gdn_prefill/iron/gdn_prefill_q8_design.py -- Q8_1 gated delta rule over L tokens on 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The gdn_prefill_q8 design (Q8_1 qkv in, Q8_1 o out, fp32 S in/out).

  python3 gdn_prefill_q8_design.py [--config PATH]                 print the design (MLIR)
  python3 gdn_prefill_q8_design.py [--config PATH] --header PATH   write gdn_prefill_q8_params.hpp

Q8_1 layout (288 B = 72 int32 words per 256 values):
  [0..255]: int8 qs[256] (8 x 32); [256..271]: bf16 d[8]; [272..287]: bf16 s[8].
  - qkv row (8192 values = 32 Q8_1 blocks = 2304 words): q [8 blk] | k [8 blk] | v [16 blk].
  - o row (4096 values = 16 Q8_1 blocks = 1152 words): 1 Q8_1 block per V-head pair (2m, 2m+1).

Round m computes V-heads 2m and 2m+1 across the 4 cores of a column (64 V-cols each).
After gdn_sub_asm, each core quantizes its 32 tokens x 64 fp32 cols into 4 x 144-word slices
(8 tokens per core owner), runs a 6-hop 4-core stream ring (0->1->2->3->0) over CT_MM2S_PEER->SS0
so core r holds 8 complete 72-word Q8_1 rows (tokens 8r..8r+7 = 576 words = OUT_WORDS),
and streams 576 words on MS0 -> MT_S2MM_OUT[r] -> MT_MM2S_OUT -> SHIM_S2MM_OUT.
"""

import argparse
import math
import os
import sys
import tomllib

import numpy as np
from ml_dtypes import bfloat16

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
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "D": (int, "Hidden size. An ab_w record of a head has D + 16 words (gdn_decode's pack_ab_w)."),
    "V_HEADS": (int, "v heads of the linear attention."),
    "QK_HEADS": (int, "q, k heads: V_HEADS / 2 (two v heads share one q, k head) or V_HEADS."),
    "DK": (int, "Size of a q, k head."),
    "DV": (int, "Size of a v head."),
    "L2_EPS": (float, "Epsilon of the l2 norm of q and k."),
    "CHUNK": (int, "Tokens of a chunk (the matrix products on the MMAC; only 32 is supported)."),
}

FIRST_ROW = 2
MT_SLOTS = 2

CT_S2MM_S = 0
CT_S2MM_IN = 1
CT_MM2S_PEER = 0  # 4-core ring: core r MM2S 0 -> core (r+1)%4 SS0

LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS, LOCK_PEER_PROD, LOCK_PEER_CONS = range(6)


def make_numbers(config):
    n = Numbers("gdn_prefill_q8", "gdn_prefill/iron/gdn_prefill_q8_design.py")
    with open(config, "rb") as f:
        has_chunk = "CHUNK" in tomllib.load(f)
    n.load_config(config, CONFIG if has_chunk else {k: v for k, v in CONFIG.items() if k != "CHUNK"})
    if not has_chunk:
        n.add("CHUNK", 32, CONFIG["CHUNK"][1])

    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("LANES", 32, "fp32 lanes of a kernel vector.")
    n.add("T", 16, "Tokens in an input block.")
    n.add("VC", n.DV // 2, "Columns of the state in a unit.")
    assert n.V_HEADS % n.QK_HEADS == 0 and n.V_HEADS // n.QK_HEADS in (1, 2)
    n.add("GROUP", n.V_HEADS // n.QK_HEADS, "v heads that share one q, k head.")
    n.add("QK_ROUND", 2 // n.GROUP, "q, k heads of a round (the 2 v heads of a round).")
    assert n.CORES == 2 * (n.DV // n.VC)
    assert n.DK == 4 * n.LANES and n.VC == 2 * n.LANES
    assert n.T <= n.LANES and n.V_HEADS % 2 == 0 and n.QK_HEADS % 2 == 0

    rounds = n.V_HEADS // 2
    nr = tuple(rounds // n.COLS + (c < rounds % n.COLS) for c in range(n.COLS))
    n.add("COL_NR", nr, "Rounds of column c.")
    n.add("COL_M0", tuple(sum(nr[:c]) for c in range(n.COLS)), "First round of column c.")
    n.add("NR_MIN", min(nr), "Fewest rounds of a column.")
    n.add("NR_MAX", max(nr), "Most rounds of a column.")
    n.add("HEAD_STEP", 2, "v heads from one round of a core to the next.")

    n.add("S_WORDS", n.DK * n.VC, "Words of the state of a unit.")
    n.add("S_HALF_WORDS", n.S_WORDS // 2, "Words of a half-state slot of a core.")

    # Q8_1 geometry (288 B = 72 int32 words per 256 values)
    n.add("Q8_VALS", 256, "Values per Q8_1 block.")
    n.add("Q8_BLOCK_BYTES", 288, "Bytes per Q8_1 block (256 int8 + 8 bf16 d + 8 bf16 s).")
    n.add("Q8_BLOCK_WORDS", 72, "int32 words per Q8_1 block.")
    assert (n.QK_HEADS * n.DK) % n.Q8_VALS == 0 and (n.V_HEADS * n.DV) % n.Q8_VALS == 0
    q_words = (n.QK_HEADS * n.DK // n.Q8_VALS) * n.Q8_BLOCK_WORDS
    v_words_row = (n.V_HEADS * n.DV // n.Q8_VALS) * n.Q8_BLOCK_WORDS
    n.add("QKV_ROW_WORDS", 2 * q_words + v_words_row, "Words of a Q8_1 qkv row (2304).")
    n.add("QKV_K_OFF", q_words, "Word offset of k in a Q8_1 qkv row (576).")
    n.add("QKV_V_OFF", 2 * q_words, "Word offset of v in a Q8_1 qkv row (1152).")
    n.add("O_ROW_WORDS", v_words_row, "Words of a Q8_1 o row (1152).")
    n.add("AB_ROW_WORDS", n.V_HEADS, "Words of an ab row: a [V_HEADS] | b [V_HEADS] bf16.")

    # Input block of a round: T tokens of [q_blk (288 B) | k_blk (288 B)], [v_blk (288 B)], [ab (V_HEADS words)]
    n.add("QK_TOK_BYTES", 2 * n.Q8_BLOCK_BYTES, "Bytes of a q|k token in an input block (576 B).")
    n.add("QK_K_OFF", n.Q8_BLOCK_BYTES, "Byte offset of k in a q|k token (288 B).")
    n.add("QK_WORDS", n.T * n.QK_TOK_BYTES // 4, "Words of q|k in an input block (2304).")
    n.add("V_TOK_BYTES", n.Q8_BLOCK_BYTES, "Bytes of a v token in an input block (288 B = 2 V-heads).")
    n.add("V_WORDS", n.T * n.V_TOK_BYTES // 4, "Words of v in an input block (1152).")
    n.add("AB_WORDS", n.T * n.V_HEADS, "Words of ab in an input block (512).")
    n.add("V_OFF", n.QK_WORDS, "Word offset of v in an input block (2304).")
    n.add("AB_OFF", n.QK_WORDS + n.V_WORDS, "Word offset of ab in an input block (3456).")
    n.add("IN_WORDS", n.QK_WORDS + n.V_WORDS + n.AB_WORDS, "Words of an input block (3968).")

    # ab_w record (gdn_decode::pack_ab_w)
    n.add("ABW_A", n.D, "Word of A in an ab_w record.")
    n.add("ABW_DT", n.D + 1, "Word of dt_bias in an ab_w record.")
    n.add("ABW_VALID", n.D + 2, "Word of valid rows in head 0's ab_w record (0 = all L).")
    n.add("ABW_WORDS", n.D + 16, "Words of an ab_w record.")
    n.add("PRE_STRIDE", n.ABW_WORDS - n.ABW_A, "Words per head in pre block.")
    assert n.V_HEADS * n.PRE_STRIDE == n.AB_WORDS

    # Output slot on MS0: 8 complete Q8_1 o rows per core (8 * 72 = 576 words = 36 x 64 B),
    # or one 64-B-aligned overlapping slice of a unit state ([2][8] slices of 576 words covering 8192 words).
    n.add("O_TOKS_CORE", n.CHUNK // n.CORES, "Output Q8_1 tokens assembled per core per chunk (8).")
    n.add("PEER_SLICE_WORDS", n.O_TOKS_CORE * 18, "Words per 4-core peer ring transfer (8 * 18 = 144 words = 9 x 64 B).")
    n.add("OUT_WORDS", n.O_TOKS_CORE * n.Q8_BLOCK_WORDS, "Words of an MS0 output slot (8 * 72 = 576 words = 36 x 64 B).")
    n.add("S_OUT_D3", 2, "Outer dimension of state output slots.")
    n.add("S_OUT_D2", 8, "Inner dimension of state output slots per half.")
    n.add("S_SLOTS", n.S_OUT_D3 * n.S_OUT_D2, "Output slots of a unit state (16).")
    n.add("S_OUT_S2", 512, "Word stride between consecutive state slots within a half (32 x 64 B).")
    n.add("S_OUT_S3", n.S_WORDS - n.OUT_WORDS - (n.S_OUT_D2 - 1) * n.S_OUT_S2,
          "Word stride between the two state half-groups (4032 words = 252 x 64 B).")
    assert n.OUT_WORDS % 16 == 0 and n.S_OUT_S2 % 16 == 0 and n.S_OUT_S3 % 16 == 0
    assert (n.S_OUT_D3 - 1) * n.S_OUT_S3 + (n.S_OUT_D2 - 1) * n.S_OUT_S2 + n.OUT_WORDS == n.S_WORDS

    if n.CHUNK != n.LANES or n.CHUNK != 2 * n.T or n.DK != 128 or n.DV != 128:
        sys.exit("gdn_prefill_q8: only CHUNK=32, DK=128, DV=128 supported")
    n.add("KB", n.DK // n.LANES, "k blocks of a key (4).")
    n.add("ROWS", 2 * n.CHUNK, "vec rows of a chunk (64).")
    n.add("MAT", 2 * n.LANES * n.LANES, "bf16 of an MMAC matrix (2048).")
    n.add("PT_WORDS", max(n.KB * n.MAT // 2, n.ROWS * n.VC), "Words of a piece buffer (4096).")
    n.add("U_PIECES", 1, "bf16 pieces of u' in state update.")
    n.add("S0_PIECES", 1, "bf16 pieces of state S0.")
    n.add("CK_VB", n.KB * n.MAT // 2, "Word of v rows in chunk buffer.")
    n.add("TQ_WORDS", n.T * n.DK, "Words of dequantized q|k buffer / peer ring scratch (2048).")
    n.add("TQ_PEER_TX_OFF", 4 * n.PEER_SLICE_WORDS, "Word offset of CT_MM2S_PEER TX slice in tq (576).")
    n.add("CK_WORDS", n.KB * n.MAT // 2 + n.CHUNK * n.VC // 2 + 32, "Words of chunk buffer (5152).")

    for i, (name, doc) in enumerate((("A", "a"), ("B", "b"), ("DECAY", "decay d"), ("BETA", "beta"),
                                     ("G", "G_i"), ("BG", "beta_i G_i"),
                                     ("R", "G_C / G_i"), ("IQ", "1 / |q|"), ("IK", "1 / |k|"))):
        n.add(f"SCR_{name}", i * n.LANES, f"Word of {doc} in scratch.")
    n.add("SCR_ONEHOT", 9 * n.LANES, "Word of one-hot vecs [32][32] bf16 in scratch.")
    n.add("SCR_WORDS", n.SCR_ONEHOT + n.LANES * n.LANES // 2 + 32, "Words of scratch (832).")
    assert (n.SCR_ONEHOT * 4) % 128 == 0 and (n.SCR_WORDS * 4) % 128 == 0

    n.add("Q_SCALE", float(bfloat16(1.0 / math.sqrt(n.DK))), "Scale of q: 1 / sqrt(DK) in bf16.")
    n.add("RTP_IDX_L", 0, "RTP index: tokens (L) of this launch.")
    n.add("RTP_LEN", 1, "int32 in RTP buffer.")
    n.add("RTP_BUF_NAME", "gpq_rtp", "RTP buffer name prefix.")
    n.add("RTP_LOCK_NAME", "gpq_rtp_lock", "RTP lock name prefix.")

    n.add("BD_WRAP_MAX", 4095, "12-bit wrap field limit.")
    n.add("PASS_ROWS", n.BD_WRAP_MAX // n.CHUNK * n.CHUNK, "Tokens per pass (4064).")
    n.add("STACK_BYTES", 2048, "Stack of a core.")
    n.add("S_HALF_SLOTS", 2, "Half-state slots of a core.")
    n.add("IN_SLOTS", 1, "Input slots of a core (15.5 KiB fits Bank 0 with tq + stack).")
    n.add("PP_IDX_S", 0, "Ping-pong index: state.")
    n.add("PP_IDX_IN", 1, "Ping-pong index: input.")
    n.add("PP_LEN", 2, "int32 in ping-pong buffer.")

    # Shim DMA channels and BDs (AXI 0: 0..15; AXI 1: 16..31)
    n.add("SHIM_MM2S_S", 0, "Shim MM2S channel of state (AXI 0).")
    n.add("SHIM_MM2S_QK", 1, "Shim MM2S channel of q|k (AXI 0).")
    n.add("SHIM_MM2S_V", 2, "Shim MM2S channel of v (AXI 1).")
    n.add("SHIM_MM2S_AB", 3, "Shim MM2S channel of ab (AXI 1).")
    n.add("SHIM_S2MM_OUT", 1, "Shim S2MM channel of o and state (AXI 1).")

    n.add("SHIM_BD_S", 0, "Shim BD of state (MM2S 0).")
    n.add("SHIM_BD_QK_PRE", 1, "Shim BD of filler q|k block (MM2S 1).")
    n.add("SHIM_BD_QK", 2, "First shim BD of q|k per round (MM2S 1): + j for round j.")
    assert n.SHIM_BD_QK + n.NR_MAX <= 16, "q|k round BDs fit in 0..15"
    n.add("SHIM_BD_V", 16, "Shim BD of v of the rounds (MM2S 2).")
    n.add("SHIM_BD_V_PRE", 31, "Shim BD of filler v block (MM2S 2).")
    n.add("SHIM_BD_AB_PRE", 17, "Shim BD of A, dt_bias (MM2S 3).")
    n.add("SHIM_BD_AB", 18, "Shim BD of a|b of the rounds (MM2S 3).")
    n.add("SHIM_BD_OUT", 19, "Shim BD of o of round 0 (S2MM 1); state is +1; round j is +2j.")
    assert n.SHIM_BD_OUT + 2 * n.NR_MAX <= n.SHIM_BD_V_PRE
    return n


def design(n):
    half_ty = vector(n.S_HALF_WORDS, np.int32)
    s_ty = vector(n.S_WORDS, np.int32)
    in_ty = vector(n.IN_WORDS, np.int32)
    out_ty = vector(n.OUT_WORDS, np.int32)
    scr_ty = vector(n.SCR_WORDS, np.int32)
    qk_ty = vector(n.QK_WORDS, np.int32)
    v_ty = vector(n.V_WORDS, np.int32)
    ab_ty = vector(n.AB_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    pt_ty = vector(n.PT_WORDS, np.int32)
    ck_ty = vector(n.CK_WORDS, np.int32)
    tq_ty = vector(n.TQ_WORDS, np.int32)

    MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB = 0, 1, 4, 5
    MT_MM2S_BCAST = 5
    MT_S2MM_OUT = (2, 3, 6, 7)
    MT_MM2S_OUT = 4

    def core_tile(ct, c, r, gdn_prefill_q8_core, gdn_prefill_q8_init):
        tag = f"{c}_{r}"
        s = [buffer(ct, half_ty, name=f"gpq_s{i}_{tag}", mem_bank=2 + i % 2) for i in range(n.S_HALF_SLOTS)]
        inb = [buffer(ct, in_ty, name=f"gpq_in{i}_{tag}", mem_bank=0) for i in range(n.IN_SLOTS)]
        scr = buffer(ct, scr_ty, name=f"gpq_scr_{tag}", mem_bank=1)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r), mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"gpq_pp_{tag}", mem_bank=0)
        pt = [buffer(ct, pt_ty, name=f"gpq_pt{i}_{tag}", mem_bank=2 + i) for i in range(2)]
        ck = buffer(ct, ck_ty, name=f"gpq_ck_{tag}", mem_bank=1)
        tq = buffer(ct, tq_ty, name=f"gpq_tq_{tag}", mem_bank=0)

        s_prod = lock(ct, lock_id=LOCK_S_PROD, init=n.S_HALF_SLOTS)
        s_cons = lock(ct, lock_id=LOCK_S_CONS, init=0)
        in_prod = lock(ct, lock_id=LOCK_IN_PROD, init=n.IN_SLOTS)
        in_cons = lock(ct, lock_id=LOCK_IN_CONS, init=0)
        peer_prod = lock(ct, lock_id=LOCK_PEER_PROD, init=0)
        peer_cons = lock(ct, lock_id=LOCK_PEER_CONS, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))

        nr = n.COL_NR[c]
        head0 = n.HEAD_STEP * n.COL_M0[c] + r // 2
        vcol = (r // 2) * n.DV + (r % 2) * n.VC

        @core(ct, stack_size=n.STACK_BYTES)
        def _():
            gdn_prefill_q8_init(scr, pp)
            for _ in range_(sys.maxsize):
                acquire(rtp_lock)
                gdn_prefill_q8_core(*s, inb[0], pt[0], pt[1], ck, tq, scr, rtp, pp,
                                    constant(nr), constant(head0), constant(vcol),
                                    *[constant(CORE_LOCK_BASE + i) for i in
                                      (LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS,
                                       LOCK_PEER_PROD, LOCK_PEER_CONS)])

        @mem(ct)
        def _(block):
            chains = [
                Chain(DMAChannelDir.S2MM, CT_S2MM_S, [Bd(b, s_prod, s_cons) for b in s]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [Bd(b, in_prod, in_cons) for b in inb]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_PEER,
                      [Bd(tq, peer_cons, peer_prod, offset=n.TQ_PEER_TX_OFF, length=n.PEER_SLICE_WORDS)]),
            ]
            dma_chains(block, chains)

        return rtp_lock

    def mem_tile(mt, c):
        cores = range(n.CORES)
        slots = range(MT_SLOTS)
        mt_step = 131264
        sb = [[buffer(mt, s_ty, name=f"gpq_mt_s{r}_{i}_{c}", address=(2 * r + i) * mt_step) for i in slots] for r in cores]
        qk = [buffer(mt, qk_ty, name=f"gpq_mt_qk{i}_{c}", address=(8 + i) * mt_step) for i in slots]
        vb = [buffer(mt, v_ty, name=f"gpq_mt_v{i}_{c}", address=(10 + i) * mt_step) for i in slots]
        ab = [buffer(mt, ab_ty, name=f"gpq_mt_ab{i}_{c}", address=(12 + i) * mt_step) for i in slots]
        ob = [[buffer(mt, out_ty, name=f"gpq_mt_o{r}_{i}_{c}", address=(14 + 2 * r + i) * mt_step) for i in slots] for r in cores]

        def pair():
            return lock(mt, init=1), lock(mt, init=0)

        s_lk = [[pair() for _ in slots] for _ in cores]
        qk_lk = [pair() for _ in slots]
        v_lk = [pair() for _ in slots]
        ab_lk = [pair() for _ in slots]
        o_lk = [[pair() for _ in slots] for _ in cores]

        def fill(b, lk):
            return Bd(b, lk[0], lk[1])

        def drain(b, lk):
            return Bd(b, lk[1], lk[0])

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_S, [fill(sb[r][i], s_lk[r][i]) for i in slots for r in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_QK, [fill(qk[i], qk_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [fill(vb[i], v_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_AB, [fill(ab[i], ab_lk[i]) for i in slots]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_BCAST,
                  [bd for i in slots
                   for bd in (drain(qk[i], qk_lk[i]), drain(vb[i], v_lk[i]), drain(ab[i], ab_lk[i]))]),
        ]
        for r in cores:
            chains.append(Chain(DMAChannelDir.MM2S, r, [drain(sb[r][i], s_lk[r][i]) for i in slots]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r], [fill(ob[r][i], o_lk[r][i]) for i in slots]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [drain(ob[r][i], o_lk[r][i]) for i in slots for r in cores]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

        return MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB

    @device(AIEDevice.npu3)
    def _():
        gdn_prefill_q8_core = external_func(
            "gdn_prefill_q8_core",
            inputs=[half_ty] * 2 + [in_ty, pt_ty, pt_ty, ck_ty, tq_ty, scr_ty, rtp_ty, pp_ty] + [np.int32] * 9,
            link_with="gdn_prefill_q8.o")
        gdn_prefill_q8_init = external_func("gdn_prefill_q8_init", inputs=[scr_ty, pp_ty], link_with="gdn_prefill_q8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.CORES)] for c in range(n.COLS)]

        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.CORES):
                core_tile(cores[c][r], c, r, gdn_prefill_q8_core, gdn_prefill_q8_init)
            mt_in = mem_tile(mems[c], c)

            for shim_ch, mt_ch in zip((n.SHIM_MM2S_S, n.SHIM_MM2S_QK, n.SHIM_MM2S_V, n.SHIM_MM2S_AB), mt_in):
                dma_flow(shims[c], shim_ch, mems[c], mt_ch)
            for r in range(n.CORES):
                dma_flow(mems[c], r, cores[c][r], CT_S2MM_S)
                dma_flow(mems[c], MT_MM2S_BCAST, cores[c][r], CT_S2MM_IN)
                flow(cores[c][r], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT[r])
                # 4-core peer ring: 0->1->2->3->0
                flow(cores[c][r], WireBundle.DMA, CT_MM2S_PEER, cores[c][(r + 1) % n.CORES], WireBundle.Core, 0)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write gdn_prefill_q8_params.hpp")
    args = ap.parse_args()
    numbers = make_numbers(args.config)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main()
