#
# attn_fused/iron/attn_fused_q8_design.py -- decode attention on a Q8_1 KV cache, with q / k norm and
# rope in the attention cores.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The attn_fused_q8 design. It is the only place of the numbers.

  python3 attn_fused_q8_design.py [--config PATH]                 print the design (MLIR)
  python3 attn_fused_q8_design.py [--config PATH] --header PATH   write attn_fused_q8_params.hpp

The KV cache is Q8_1: a row of a head (HEAD_DIM = 256) is one 288 B Q8_1 group (Q8_ROW_WORDS = 72 int32).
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

CONFIG = {
    "HEAD_DIM": (int, "Dimension of a head (q, k and v)."),
    "Q_HEADS": (int, "Query heads."),
    "KV_HEADS": (int, "Key / value heads."),
    "ROPE_DIM": (int, "Dimensions of a head that get the rope; bf16 in a rope row [cos | sin]."),
    "EPS": (float, "The epsilon of the RMS norm."),
    "HAS_QK_NORM": (bool, "q and k get the RMS norm before the rope; false: rope only."),
    "HAS_GATE": (bool, "The qkv row has a gate after q and the output is sigmoid(gate) * attention."),
}

FIRST_ROW = 2
STACK_BYTES = 4096

CT_S2MM_KV = 1
CT_S2MM_PY = 0
CT_MM2S_OUT = 0
MT_S2MM_IN = (0, 1, 4, 5)

(LOCK_P_FREE, LOCK_P_FULL, LOCK_H_FREE, LOCK_H_FULL, LOCK_KV_PROD, LOCK_KV_CONS, LOCK_PY_FREE, LOCK_PY_FULL,
 LOCK_O_FREE, LOCK_O_FULL, LOCK_O_PASS1, LOCK_O_PASS2, LOCK_LEN, LOCK_RTP, LOCK_BDW) = range(15)


def is_attn(n, c, r):
    return (r & 1) < n.COL_UNITS[c]


def has_last(n, c):
    return n.COL_UNITS[c] > 0 and n.COL_UNIT0[c] == 0


def next_in_chain(n, c, r):
    if r & 1:
        return (c, r - 1)
    return (c - 1, r + n.COL_UNITS[c - 1] - 1)


def unit_of(n, c, r):
    return n.COL_UNIT0[c] + (r & 1)


def make_numbers(config):
    n = Numbers("attn_fused_q8", "attn_fused/iron/attn_fused_q8_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "attn_fused_q8", "The name of this program in the package.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    if n.HEAD_DIM != 256 or n.KV_HEADS not in (2, 4):
        sys.exit(f"attn_fused_q8: HEAD_DIM {n.HEAD_DIM}, KV_HEADS {n.KV_HEADS}: supports HEAD_DIM 256, KV_HEADS 2 or 4")
    n.add("COL_HEADS", 2, "kv heads of a column with attention cores.")
    if n.KV_HEADS == 2:
        units, col_head0, col_unit0, col_units = 5, (0, 0, 0), (0, 2, 4), (2, 2, 1)
    else:
        units, col_head0, col_unit0, col_units = 2, (0, 2, 0), (0, 0, 0), (2, 2, 0)
    n.add("UNITS", units, "Units of a kv head. Block b goes to unit b mod UNITS.")
    n.add("COL_HEAD0", col_head0, "kv head h of column c is COL_HEAD0[c] + h.")
    n.add("COL_UNIT0", col_unit0, "The first unit of column c.")
    n.add("COL_UNITS", col_units, "Units of column c; 0: no attention.")
    n.add("BDW_ROW", 1, "Core (c, BDW_ROW) of a column with unit 0 writes the BDW words.")
    n.add("GROUP", n.Q_HEADS // n.KV_HEADS, "q heads of a kv head.")
    n.add("BLK", 64, "Keys of a block.")
    n.add("SUB", 8, "Blocks summed from zero before merging into the partial of the unit.")
    n.add("Y_M", n.GROUP * n.HEAD_DIM, "fp32 index of the max (GROUP) in a partial.")
    n.add("Y_L", n.Y_M + n.GROUP, "fp32 index of the sum (GROUP) in a partial.")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(n.HEAD_DIM), "Score scale: log2(e) / sqrt(HEAD_DIM).")
    n.add("NEG_INF", -1.0e30, "The score of a masked key.")
    n.add("VEC", 32, "bf16 in a norm kernel step.")
    n.add("MAX_HEADS", 16, "Most heads in one norm call.")
    assert n.HEAD_DIM % n.VEC == 0 and n.ROPE_DIM == 2 * n.VEC and n.GROUP <= n.MAX_HEADS
    n.add("ROPE_HALF", n.ROPE_DIM // 2, "bf16 of cos (then of sin) in a rope row.")
    n.add("ROW_WORDS", n.HEAD_DIM // 2, "int32 of one bf16 head row in the header.")
    n.add("Q8_GRP", 256, "Values of a Q8_1 group.")
    n.add("Q8_GRP_BYTES", 288, "Bytes of a Q8_1 group.")
    n.add("Q8_ROW_BYTES", n.HEAD_DIM // n.Q8_GRP * n.Q8_GRP_BYTES, "Bytes of a Q8_1 cache row.")
    n.add("Q8_ROW_WORDS", n.Q8_ROW_BYTES // 4, "int32 of a Q8_1 cache row.")
    n.add("BLOCK_WORDS", n.BLK * n.Q8_ROW_WORDS, "int32 of a K (or V) block (Q8_1 rows).")
    n.add("DT", n.HEAD_DIM // 64, "d tiles of the output (64 d each).")
    n.add("Q_WORDS", n.GROUP * n.HEAD_DIM // 2, "int32 of the q (or gate, or out) of one kv head.")
    n.add("QALL_WORDS", n.KV_HEADS * n.Q_WORDS, "int32 of all q (or gate, or out).")
    n.add("QKV_WORDS", (2 if n.HAS_GATE else 1) * n.QALL_WORDS + 2 * n.KV_HEADS * n.ROW_WORDS,
          "int32 of the qkv row.")
    n.add("Y_WORDS", -(-(n.Y_L + n.GROUP) // 32) * 32, "int32 of a partial: y, max, sum (padded).")
    n.add("S_WORDS", n.GROUP * n.BLK // 2, "int32 of the scores of a block.")
    n.add("EYE_WORDS", 32 * 32 // 2, "int32 of the 32 x 32 bf16 identity for transpose_v.")
    n.add("HDR_IDX_Q", 0, "Index in the header: q of all q heads.")
    n.add("HDR_IDX_OUT", n.QALL_WORDS if n.HAS_GATE else 0, "Index in the header: output of all q heads.")
    n.add("HDR_IDX_K", (2 if n.HAS_GATE else 1) * n.QALL_WORDS, "Index in the header: k of all kv heads.")
    n.add("HDR_IDX_V", n.HDR_IDX_K + n.KV_HEADS * n.ROW_WORDS, "Index in the header: v of all kv heads.")
    n.add("HDR_IDX_NORM", n.QKV_WORDS, "Index in the header: q_norm, then k_norm.")
    n.add("HDR_WORDS", n.QKV_WORDS + (2 * n.ROW_WORDS if n.HAS_QK_NORM else 0), "int32 of the header.")
    n.add("PARAM_WORDS", 16, "int32 of the param in front of the rope row.")
    n.add("PARAM_IDX_POS", 0, "Index in the param: the position of the token.")
    n.add("PARAM_IDX_ROPE_OFFSET", 1, "Index in the param: rope row minus pos.")
    n.add("PARAM_IDX_ROPE", n.PARAM_WORDS, "Index in the pos buffer: the rope row of the token.")
    n.add("POS_WORDS", n.PARAM_WORDS + n.ROPE_DIM // 2, "int32 of the pos buffer.")
    n.add("RTP_IDX_KV_ROWS", 0, "Index in the RTP buffer: rows of a head in the KV cache.")
    n.add("RTP_IDX_K_BD", 2, "Index in the RTP buffer: BD words 1, 0 of the K cache.")
    n.add("RTP_IDX_V_BD", 4, "Index in the RTP buffer: BD words 1, 0 of the V cache.")
    n.add("RTP_LEN", 8, "int32 in the RTP buffer.")
    n.add("RTP_BUF_NAME", "afq8_rtp", "The RTP buffer of core (c, BDW_ROW) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("RTP_LOCK_NAME", "afq8_rtp_lock", "The RTP lock of core (c, BDW_ROW) is <RTP_LOCK_NAME>_<c>_<r>.")
    n.add("BDW_IDX_ROW", 0, "Index in the BDW buffer: BD words 0, 1 of row pos.")
    n.add("BDW_LEN", 16, "int32 in the BDW buffer.")
    n.add("BDW_BUF_NAME", "afq8_bdw", "The BDW buffer of core (c, BDW_ROW) is <BDW_BUF_NAME>_<c>_<r>.")
    n.add("BDW_LOCK_NAME", "afq8_bdw_lock", "The BDW lock of core (c, BDW_ROW) is <BDW_LOCK_NAME>_<c>_<r>.")
    n.add("LEN_IDX_WORDS", 0, "Index in the LEN buffer: the length (int32 words) of the K / V streams.")
    n.add("LEN_LEN", 8, "int32 in the LEN buffer.")
    n.add("LEN_BUF_NAME", "afq8_len", "The LEN buffer of core (c, 0) is <LEN_BUF_NAME>_<c>_0.")
    n.add("LEN_LOCK_NAME", "afq8_len_lock", "The LEN lock of core (c, 0) is <LEN_LOCK_NAME>_<c>_0.")
    n.add("PP_IDX_KV", 0, "Index in the ping-pong buffer: the kv buffer of the next block.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer.")
    n.add("SHIM_BD_PARAM", 0, "Shim BD of the param and rope row (MM2S 0).")
    n.add("SHIM_BD_HDR", 1, "First shim BD of the header (MM2S 0).")
    n.add("SHIM_BD_KV", (3, 4, 16, 17), "Shim BD of K, V of h 0, K, V of h 1 of a column (MM2S 0..3).")
    n.add("SHIM_BD_ROW", (5, 18), "First shim BD of cache rows of h (S2MM h).")
    n.add("SHIM_BD_OUT", (7, 20), "Shim BD of out of h (S2MM h).")
    return n


def design(n):
    blk_ty = vector(n.BLOCK_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    hdr_ty = vector(n.HDR_WORDS, np.int32)
    s_ty = vector(n.S_WORDS, np.int32)
    eye_ty = vector(n.EYE_WORDS, np.int32)
    p_ty = vector(n.POS_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    bdw_ty = vector(n.BDW_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    len_ty = vector(n.LEN_LEN, np.int32)

    def attn_tile(ct, c, r, kernel, zero_int32, make_eye):
        tag = f"{c}_{r}"
        head = n.COL_HEAD0[c] + (r >> 1)
        first, last = unit_of(n, c, r) == n.UNITS - 1, unit_of(n, c, r) == 0
        writes_bdw = has_last(n, c) and r == n.BDW_ROW
        kv = [buffer(ct, blk_ty, name=f"afq8_kv{i}_{tag}") for i in range(2)]
        ym = buffer(ct, y_ty, name=f"afq8_ym_{tag}")
        y = buffer(ct, y_ty, name=f"afq8_y_{tag}")
        py = buffer(ct, y_ty, name=f"afq8_py_{tag}")
        hdr = buffer(ct, hdr_ty, name=f"afq8_hdr_{tag}")
        s = buffer(ct, s_ty, name=f"afq8_s_{tag}")
        eye = buffer(ct, eye_ty, name=f"afq8_eye_{tag}")
        param = buffer(ct, p_ty, name=f"afq8_param_{tag}")
        pp = buffer(ct, pp_ty, name=f"afq8_pp_{tag}")
        len_buf = buffer(ct, len_ty, name=core_name(n.LEN_BUF_NAME, c, r))
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        bdw = buffer(ct, bdw_ty, name=core_name(n.BDW_BUF_NAME, c, r))

        p_free = lock(ct, lock_id=LOCK_P_FREE, init=1)
        p_full = lock(ct, lock_id=LOCK_P_FULL, init=0)
        h_free = lock(ct, lock_id=LOCK_H_FREE, init=1)
        h_full = lock(ct, lock_id=LOCK_H_FULL, init=0)
        kv_prod = lock(ct, lock_id=LOCK_KV_PROD, init=2)
        kv_cons = lock(ct, lock_id=LOCK_KV_CONS, init=0)
        py_free = lock(ct, lock_id=LOCK_PY_FREE, init=1)
        py_full = lock(ct, lock_id=LOCK_PY_FULL, init=0)
        o_free = lock(ct, lock_id=LOCK_O_FREE, init=1)
        o_full = lock(ct, lock_id=LOCK_O_FULL, init=0)
        o_pass1 = lock(ct, lock_id=LOCK_O_PASS1, init=0)
        o_pass2 = lock(ct, lock_id=LOCK_O_PASS2, init=0)
        lock(ct, lock_id=LOCK_LEN, init=0, sym_name=core_name(n.LEN_LOCK_NAME, c, r))
        rtp_lock = lock(ct, lock_id=LOCK_RTP, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))
        lock(ct, lock_id=LOCK_BDW, init=0, sym_name=core_name(n.BDW_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)
            make_eye(eye)
            for _ in range_(sys.maxsize):
                kernel(param, hdr, kv[0], kv[1], ym, y, py, s, eye, pp, len_buf, rtp, bdw,
                       constant(head), constant(unit_of(n, c, r)), constant(int(first)), constant(int(last)),
                       constant(int(r == 0)), constant(int(writes_bdw)),
                       constant(n.COL_UNIT0[c]), constant(n.COL_UNITS[c]),
                       *[constant(CORE_LOCK_BASE + i) for i in
                         (LOCK_P_FULL, LOCK_H_FULL, LOCK_KV_PROD, LOCK_KV_CONS, LOCK_PY_FULL, LOCK_O_FULL,
                          LOCK_LEN, LOCK_RTP, LOCK_BDW)])

        head_bds = [Bd(param, p_free, p_full), Bd(hdr, h_free, h_full)]
        if last:
            out = [Bd(hdr, o_full, o_pass1, offset=n.HDR_IDX_K + head * n.ROW_WORDS, length=n.Q8_ROW_WORDS),
                   Bd(hdr, o_pass1, o_pass2, offset=n.HDR_IDX_V + head * n.ROW_WORDS, length=n.Q8_ROW_WORDS),
                   Bd(hdr, o_pass2, o_free, offset=n.HDR_IDX_OUT + head * n.Q_WORDS, length=n.Q_WORDS)]
        else:
            out = [Bd(ym, o_full, o_free)]
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_KV, head_bds + [Bd(b, kv_prod, kv_cons) for b in kv],
                  loop_from=len(head_bds)),
            Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, out),
        ]
        if not first:
            chains.append(Chain(DMAChannelDir.S2MM, CT_S2MM_PY, [Bd(py, py_free, py_full)]))

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

        return rtp_lock

    def mem_tile(mt, c):
        units = n.COL_UNITS[c]
        n_slots = 2 * units
        slots = range(n_slots)
        att_rows = [r for r in range(n.ROWS) if is_attn(n, c, r)]
        mparam = buffer(mt, p_ty, name=f"afq8_mparam_{c}")
        mhdr = buffer(mt, hdr_ty, name=f"afq8_mhdr_{c}")
        ring = [[buffer(mt, blk_ty, name=f"afq8_ring{t}_{i}_{c}") for i in slots] for t in range(4)]
        mp_free = lock(mt, init=1)
        mp_full = lock(mt, init=0)
        mh_free = lock(mt, init=1)
        mh_full = lock(mt, init=0)
        free = [[lock(mt, init=1) for _ in slots] for t in range(4)]
        full = [[lock(mt, init=0) for _ in slots] for t in range(4)]
        rings = [[Bd(ring[t][i], free[t][i], full[t][i]) for i in slots] for t in range(4)]
        head_in = [Bd(mparam, mp_free, mp_full, release_count=len(att_rows)),
                   Bd(mhdr, mh_free, mh_full, release_count=len(att_rows))]
        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_IN[0], head_in + rings[0], loop_from=len(head_in))]
        chains += [Chain(DMAChannelDir.S2MM, MT_S2MM_IN[t], rings[t]) for t in range(1, 4)]
        for r in att_rows:
            hd, p = r >> 1, r & 1
            head_out = [Bd(mparam, mp_full, mp_free), Bd(mhdr, mh_full, mh_free)]
            body = []
            for i in range(p, n_slots, units):
                body.append(Bd(ring[2 * hd][i], full[2 * hd][i], free[2 * hd][i]))
                body.append(Bd(ring[2 * hd + 1][i], full[2 * hd + 1][i], free[2 * hd + 1][i]))
            chains.append(Chain(DMAChannelDir.MM2S, r, head_out + body, loop_from=len(head_out)))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        kernel = external_func("afq8_attn",
                               inputs=[p_ty, hdr_ty, blk_ty, blk_ty, y_ty, y_ty, y_ty, s_ty, eye_ty,
                                       pp_ty, len_ty, rtp_ty, bdw_ty] + [np.int32] * 17, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_eye = external_func("make_eye", inputs=[eye_ty], link_with=obj)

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
            if not n.COL_UNITS[c]:
                continue
            for r in range(n.ROWS):
                if is_attn(n, c, r):
                    attn_tile(cores[c][r], c, r, kernel, zero_int32, make_eye)
            mem_tile(mems[c], c)
            for t in range(4):
                dma_flow(shims[c], t, mems[c], MT_S2MM_IN[t])
            for r in range(n.ROWS):
                if is_attn(n, c, r):
                    dma_flow(mems[c], r, cores[c][r], CT_S2MM_KV)
        for c in range(n.COLS):
            for r in range(n.ROWS):
                if not is_attn(n, c, r):
                    continue
                if unit_of(n, c, r) == 0:
                    dma_flow(cores[c][r], CT_MM2S_OUT, shims[c], r >> 1)
                else:
                    nc, nr = next_in_chain(n, c, r)
                    dma_flow(cores[c][r], CT_MM2S_OUT, cores[nc][nr], CT_S2MM_PY)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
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
