#
# qk_norm_rope/iron/qk_norm_rope_q8_design.py -- q / k RMSNorm + rope, and k and
# v into a Q8_1 KV cache, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The qk_norm_rope_q8 design. It is the only place of the numbers.

  python3 qk_norm_rope_q8_design.py [--config PATH]                 print the design (MLIR)
  python3 qk_norm_rope_q8_design.py [--config PATH] --header PATH   write qk_norm_rope_q8_params.hpp

A launch: L rows of qkv (Q8_1) at positions pos .. pos + L - 1.
  q rows = Q8_1(rope(rmsnorm(q) q_norm))  -> [L][Q_LEN / 256][288 B]
  k rows = Q8_1(rope(rmsnorm(k) k_norm))  -> K cache [KV_HEADS][kv_rows][HEAD_DIM / 256 * 288 B]
  v rows = v (Q8_1 pass-through)          -> V cache [KV_HEADS][kv_rows][HEAD_DIM / 256 * 288 B]
"""

import argparse
import os
import sys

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
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "HEAD_DIM": (int, "Values in one head."),
    "Q_HEADS": (int, "q heads in a row."),
    "KV_HEADS": (int, "k heads in a row, and v heads in a row."),
    "ROPE_DIM": (int, "Dimensions of a head that get the rope; bf16 in a rope row [cos | sin]."),
    "EPS": (float, "The epsilon of the RMS norm."),
}

FIRST_ROW = 2
CT_S2MM_IN = 0
CT_S2MM_AUX = 1
CT_STREAM_OUT = 0

LOCK_K_FULL, LOCK_K_DONE, LOCK_ROPE_FREE, LOCK_ROPE_FULL, LOCK_BDW = range(5)
LOCK_K_FREE = LOCK_K_DONE
LOCK_Q_FREE = LOCK_K_DONE


def make_numbers(config):
    n = Numbers("qk_norm_rope_q8", "qk_norm_rope/iron/qk_norm_rope_q8_design.py")
    n.load_config(config, CONFIG)
    n.add("VEC", 32, "bf16 in a kernel step.")
    n.add("Q8_GRP", 256, "Values in a Q8_1 group.")
    n.add("Q8_GRP_BYTES", 288, "Bytes of a Q8_1 group: [256 int8][8 bf16 d][8 bf16 s].")
    assert n.HEAD_DIM % 256 == 0, "HEAD_DIM must be a multiple of 256 for Q8_1"
    n.add("Q8_ROW_BYTES", n.HEAD_DIM // n.Q8_GRP * n.Q8_GRP_BYTES, "Bytes of a Q8_1 K / V cache row (one head).")
    n.add("Q8_ROW_WORDS", n.Q8_ROW_BYTES // 4, "32-bit words of a Q8_1 K / V cache row.")
    n.add("MAX_HEADS", 16, "Most heads in one kernel call (the lanes of one rsqrt vector).")
    assert n.ROPE_DIM == 2 * n.VEC
    assert n.Q_HEADS <= n.MAX_HEADS and n.KV_HEADS <= n.MAX_HEADS
    n.add("ROPE_HALF", n.ROPE_DIM // 2, "bf16 of cos (then of sin) in a rope row.")
    n.add("Q_LEN", n.Q_HEADS * n.HEAD_DIM, "Values of the q heads of a row.")
    n.add("QQ8_ROW_BYTES", n.Q_LEN // n.Q8_GRP * n.Q8_GRP_BYTES, "Bytes of a Q8_1 q output row.")
    n.add("QQ8_ROW_WORDS", n.QQ8_ROW_BYTES // 4, "32-bit words of a Q8_1 q output row.")
    n.add("K_AT", 2 * n.Q_HEADS * n.HEAD_DIM, "Value index of k in a qkv row.")
    n.add("V_AT", n.K_AT + n.KV_HEADS * n.HEAD_DIM, "Value index of v in a qkv row.")
    n.add("ROW", n.V_AT + n.KV_HEADS * n.HEAD_DIM, "Values in a qkv row.")
    n.add("QKV_ROW_WORDS", (n.ROW // n.Q8_GRP * n.Q8_GRP_BYTES) // 4, "32-bit words of a Q8_1 qkv row.")
    n.add("K_AT_WORDS", (n.K_AT // n.Q8_GRP * n.Q8_GRP_BYTES) // 4, "Word index of k in a Q8_1 qkv row.")
    n.add("HEAD_Q8_WORDS", n.Q8_ROW_WORDS, "32-bit words of a Q8_1 head.")
    n.add("Q_Q8_OFFSET", n.Q_LEN - n.QQ8_ROW_BYTES // 2, "bf16 index in a q slot of the Q8_1 q row (the tail).")
    n.add("HEAD_Q8_OFFSET", n.HEAD_DIM - n.HEAD_Q8_WORDS * 2, "bf16 index in a k ring row of the Q8_1 head (the tail).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("RUN_COLS", 3, "Columns that a launch of more than TWO_COL_ROWS rows uses.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("Q_CORES", 3, "Cores of a column that do q rows: 0 .. Q_CORES - 1.")
    n.add("K_CORE", 3, "The core of a column that does the k and v rows.")
    n.add("Q_SLOTS", 2, "q row slots of a q core.")
    n.add("K_BLOCK_ROWS", 4, "Rows (HEAD_DIM) in a BD of the k core ring.")
    n.add("K_BLOCKS", 4, "BDs of the k core ring.")
    n.add("K_SLOTS", n.K_BLOCK_ROWS * n.K_BLOCKS, "Row slots of the k core ring.")
    n.add("ROPE_BLOCK_ROWS", 2, "Rope rows in a BD of the k core ring.")
    n.add("ROPE_BLOCKS", 4, "BDs of the k core rope ring.")
    n.add("ROPE_SLOTS_K", n.ROPE_BLOCK_ROWS * n.ROPE_BLOCKS, "Rope row slots of the k core ring.")
    n.add("K_BATCH", 8, "Most rows of a k batch: at most MAX_HEADS.")
    assert n.K_BATCH <= n.MAX_HEADS and 2 * n.K_BLOCKS + n.ROPE_BLOCKS <= 16
    assert (2 * n.KV_HEADS) % n.K_BLOCK_ROWS == 0 and n.KV_HEADS % n.ROPE_BLOCK_ROWS == 0
    n.add("ROPE_SLOTS", 2, "Rope row slots of a q core.")
    n.add("MT_Q_SLOTS", 6, "q row (and rope row) slots of a mem tile.")
    n.add("MT_OUT_SLOTS", 2, "Output slots of a mem tile for each q core.")
    n.add("PARAM_IDX_POS", 0, "Index in the pos param: the cache row of row 0.")
    n.add("PARAM_IDX_ROPE_OFFSET", 1, "Index in the pos param: the rope row of row 0 minus pos (signed).")
    n.add("PARAM_LEN", 8, "int32 of the pos param that the k core reads.")
    n.add("W_PIECES", n.HEAD_DIM // n.ROPE_DIM, "Rope items of a norm table (q_norm, k_norm) in the header.")
    n.add("K_HDR_PARAM_ROWS", 2, "Rope items of the k header before k_norm: [pos param | pad].")
    n.add("K_HDR_ROWS", n.K_HDR_PARAM_ROWS + n.W_PIECES, "Rope items of the k header.")
    n.add("K_HDR_PAD_LEN", n.K_HDR_PARAM_ROWS * n.ROPE_DIM - 2 * n.PARAM_LEN,
          "bf16 of the pad of the k header.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of this column.")
    n.add("RTP_IDX_KV_ROWS", 1, "Index in the RTP buffer: rows of a head in the KV cache.")
    n.add("RTP_IDX_ROW0", 2, "Index in the RTP buffer: ROW0(L, c), the first row of this column.")
    n.add("RTP_IDX_ROPE_BD", n.RTP_IDX_ROW0 + 1, "Index in the RTP buffer: BD words 1, 0 of the rope rows.")
    n.add("RTP_IDX_K_BD", n.RTP_IDX_ROPE_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the K cache.")
    n.add("RTP_IDX_V_BD", n.RTP_IDX_K_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the V cache.")
    n.add("RTP_LEN", n.RTP_IDX_V_BD + 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "qrq8_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("BD_ROWS_MAX", 4095, "Largest D1 size (12-bit wrap) of a shim BD.")
    n.add("ONE_COL_ROWS", 24, "A launch of up to this many rows runs on column 0 only.")
    n.add("TWO_COL_ROWS", 64, "A launch of ONE_COL_ROWS + 1 .. TWO_COL_ROWS rows runs on 2 columns.")
    n.add("BDW_IDX_ROPE", 0, "Index in the BDW words: the rope rows.")
    n.add("BDW_IDX_OUT", 2, "Index in the BDW words: output i (K heads, then V heads) at BDW_IDX_OUT + 2 i.")
    n.add("BDW_LEN", n.BDW_IDX_OUT + 2 * 2 * n.KV_HEADS, "int32 in the BDW buffer of a k core.")
    n.add("BDW_BUF_NAME", "qrq8_bdw", "The BDW buffer of core (c, K_CORE) is <BDW_BUF_NAME>_<c>_<K_CORE>.")
    n.add("BDW_LOCK_NAME", "qrq8_bdw_lock", "The BDW lock of core (c, K_CORE) is <BDW_LOCK_NAME>_<c>_<K_CORE>.")
    n.add("PP_IDX_SLOT", 0, "Index in the ping-pong buffer: the slot of the next row.")
    n.add("PP_IDX_ROPE", 1, "Index in the ping-pong buffer: the slot of the next rope row.")
    n.add("PP_IDX_PHASE", 2, "Index in the ping-pong buffer (q core): rows of the column so far, mod Q_CORES.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    n.add("SHIM_MM2S_Q", 0, "Shim MM2S channel of the q rows (AXI interface 0).")
    n.add("SHIM_MM2S_Q_AUX", 1, "Shim MM2S channel of q_norm and the q rope rows (AXI interface 0).")
    n.add("SHIM_MM2S_K", 2, "Shim MM2S channel of the k rows and the v rows (AXI interface 1).")
    n.add("SHIM_MM2S_K_AUX", 3, "Shim MM2S channel of the pos param, k_norm and the k rope rows (AXI interface 1).")
    n.add("SHIM_S2MM_KV", 0, "Shim S2MM channel of the K and V cache rows (AXI interface 0).")
    n.add("SHIM_S2MM_Q", 1, "Shim S2MM channel of the q output (AXI interface 1).")
    n.add("BD_BANK", 16, "First shim BD id of bank 1.")
    n.add("BD_Q", 0, "Shim BD id: q rows.")
    n.add("BD_Q_NORM", 1, "Shim BD id: q_norm.")
    n.add("BD_ROPE_Q", 2, "Shim BD id: the rope rows of the q rows.")
    n.add("BD_OUT", 4, "Shim BD id: K cache heads, then V cache heads: BD_OUT + i.")
    n.add("BD_PARAM", n.BD_BANK, "Shim BD id: the pos param.")
    n.add("BD_KV", n.BD_BANK + 1, "Shim BD id: k rows then v rows.")
    n.add("BD_K_NORM", n.BD_BANK + 2, "Shim BD id: pad + k_norm.")
    n.add("BD_ROPE_K", n.BD_BANK + 3, "Shim BD id: rope rows of k rows.")
    n.add("BD_Q_OUT", n.BD_BANK + 4, "Shim BD id: q output.")
    return n


def design(n):
    q_ty = vector(n.Q_LEN, bfloat16)
    qq8_ty = vector(n.QQ8_ROW_WORDS, np.int32)
    h_ty = vector(n.HEAD_DIM, bfloat16)
    r_ty = vector(n.ROPE_DIM, bfloat16)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    bdw_ty = vector(n.BDW_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    kring_ty = vector(n.K_SLOTS * n.HEAD_DIM, bfloat16)
    rring_ty = vector(n.ROPE_SLOTS_K * n.ROPE_DIM, bfloat16)

    MT_S2MM_Q = 2
    MT_S2MM_AUX = 3
    MT_S2MM_OUT = (0, 1, 4)
    MT_MM2S_Q0 = 0
    MT_MM2S_AUX0 = 5
    MT_MM2S_OUT = 4

    def q_core(ct, c, r, qr_q, init_fn):
        tag = f"{c}_{r}"
        qa = [buffer(ct, q_ty, name=f"qrq8_q{i}_{tag}", mem_bank=i) for i in range(n.Q_SLOTS)]
        w = buffer(ct, h_ty, name=f"qrq8_w_{tag}", mem_bank=2)
        ro = [buffer(ct, r_ty, name=f"qrq8_rope{i}_{tag}", mem_bank=3) for i in range(n.ROPE_SLOTS)]
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        pp = buffer(ct, pp_ty, name=f"qrq8_pp_{tag}")
        q_free = lock(ct, lock_id=LOCK_Q_FREE, init=n.Q_SLOTS)
        q_full = lock(ct, lock_id=LOCK_K_FULL, init=0)
        r_free = lock(ct, lock_id=LOCK_ROPE_FREE, init=n.ROPE_SLOTS)
        r_full = lock(ct, lock_id=LOCK_ROPE_FULL, init=0)

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                qr_q(*qa, w, *ro, rtp, pp, constant(r),
                     *[constant(CORE_LOCK_BASE + i) for i in (LOCK_K_FULL, LOCK_Q_FREE, LOCK_ROPE_FREE, LOCK_ROPE_FULL)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,
                      [Bd(b, q_free, q_full, offset=n.Q_Q8_OFFSET, length=n.QQ8_ROW_BYTES // 2) for b in qa]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX, [Bd(b, r_free, r_full) for b in ro]),
            ])

    def k_core(ct, c, qr_kv, init_fn):
        tag = f"{c}_{n.K_CORE}"
        ka = buffer(ct, kring_ty, name=f"qrq8_k_{tag}", mem_bank=0)
        w = buffer(ct, h_ty, name=f"qrq8_w_{tag}", mem_bank=2)
        ro = buffer(ct, rring_ty, name=f"qrq8_rope_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, n.K_CORE))
        bdw = buffer(ct, bdw_ty, name=core_name(n.BDW_BUF_NAME, c, n.K_CORE))
        pp = buffer(ct, pp_ty, name=f"qrq8_pp_{tag}")
        k_free = lock(ct, lock_id=LOCK_K_FREE, init=n.K_SLOTS)
        k_full = lock(ct, lock_id=LOCK_K_FULL, init=0)
        r_free = lock(ct, lock_id=LOCK_ROPE_FREE, init=n.ROPE_SLOTS_K)
        r_full = lock(ct, lock_id=LOCK_ROPE_FULL, init=0)
        lock(ct, lock_id=LOCK_BDW, init=0, sym_name=core_name(n.BDW_LOCK_NAME, c, n.K_CORE))

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                qr_kv(ka, w, ro, rtp, bdw, pp,
                      *[constant(CORE_LOCK_BASE + i)
                        for i in (LOCK_K_FULL, LOCK_K_FREE, LOCK_ROPE_FREE, LOCK_ROPE_FULL, LOCK_BDW)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,
                      [Bd(ka, k_free, k_full, offset=i * n.K_BLOCK_ROWS * n.HEAD_DIM + n.HEAD_Q8_OFFSET,
                          length=n.K_BLOCK_ROWS * n.HEAD_Q8_WORDS * 2, sizes=(n.K_BLOCK_ROWS, n.HEAD_Q8_WORDS * 2),
                          strides=(n.HEAD_DIM, 1), acquire_count=n.K_BLOCK_ROWS, release_count=n.K_BLOCK_ROWS)
                       for i in range(n.K_BLOCKS)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX,
                      [Bd(ro, r_free, r_full, offset=i * n.ROPE_BLOCK_ROWS * n.ROPE_DIM,
                          length=n.ROPE_BLOCK_ROWS * n.ROPE_DIM, acquire_count=n.ROPE_BLOCK_ROWS,
                          release_count=n.ROPE_BLOCK_ROWS) for i in range(n.ROPE_BLOCKS)]),
            ])

    def mem_tile(mt, c):
        NS = n.MT_Q_SLOTS
        mt_step = 131264
        mq = [buffer(mt, qq8_ty, name=f"qrq8_mt_q{i}_{c}", address=i * mt_step) for i in range(NS)]
        mo = [[buffer(mt, qq8_ty, name=f"qrq8_mt_out{r}_{s}_{c}",
                      address=(NS + r * n.MT_OUT_SLOTS + s) * mt_step) for s in range(n.MT_OUT_SLOTS)]
              for r in range(n.Q_CORES)]
        mr = [buffer(mt, r_ty, name=f"qrq8_mt_rope{i}_{c}",
                     address=(NS + n.Q_CORES * n.MT_OUT_SLOTS + i) * mt_step) for i in range(NS)]
        mq_free = [lock(mt, init=1) for _ in range(NS)]
        mq_full = [lock(mt, init=0) for _ in range(NS)]
        mr_free = [lock(mt, init=1) for _ in range(NS)]
        mr_full = [lock(mt, init=0) for _ in range(NS)]
        mo_free = [[lock(mt, init=1) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]
        mo_full = [[lock(mt, init=0) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q, [Bd(mq[i], mq_free[i], mq_full[i]) for i in range(NS)]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_AUX, [Bd(mr[i], mr_free[i], mr_full[i]) for i in range(NS)]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT,
                  [Bd(mo[r][s], mo_full[r][s], mo_free[r][s]) for s in range(n.MT_OUT_SLOTS) for r in range(n.Q_CORES)]),
        ]
        for r in range(n.Q_CORES):
            mine = range(r, NS, n.Q_CORES)
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q0 + r, [Bd(mq[i], mq_full[i], mq_free[i]) for i in mine]))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_AUX0 + r, [Bd(mr[i], mr_full[i], mr_free[i]) for i in mine]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r],
                                [Bd(mo[r][s], mo_free[r][s], mo_full[r][s]) for s in range(n.MT_OUT_SLOTS)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        qr_q = external_func("qrq8_q", inputs=[q_ty] * n.Q_SLOTS + [h_ty] + [r_ty] * n.ROPE_SLOTS +
                             [rtp_ty, pp_ty] + [np.int32] * 5, link_with="qk_norm_rope_q8.o")
        qr_kv = external_func("qrq8_kv", inputs=[kring_ty, h_ty, rring_ty, rtp_ty, bdw_ty, pp_ty] + [np.int32] * 5,
                              link_with="qk_norm_rope_q8.o")
        init_fn = external_func("qk_norm_rope_q8_init", inputs=[pp_ty, np.int32], link_with="qk_norm_rope_q8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.Q_CORES):
                q_core(cores[c][r], c, r, qr_q, init_fn)
            k_core(cores[c][n.K_CORE], c, qr_kv, init_fn)
            mem_tile(mems[c], c)

            shim, mt, kc = shims[c], mems[c], cores[c][n.K_CORE]
            dma_flow(shim, n.SHIM_MM2S_Q, mt, MT_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_Q_AUX, mt, MT_S2MM_AUX)
            for r in range(n.Q_CORES):
                dma_flow(mt, MT_MM2S_Q0 + r, cores[c][r], CT_S2MM_IN)
                dma_flow(mt, MT_MM2S_AUX0 + r, cores[c][r], CT_S2MM_AUX)
                flow(cores[c][r], WireBundle.Core, CT_STREAM_OUT, mt, WireBundle.DMA, MT_S2MM_OUT[r])
            dma_flow(mt, MT_MM2S_OUT, shim, n.SHIM_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_K, kc, CT_S2MM_IN)
            dma_flow(shim, n.SHIM_MM2S_K_AUX, kc, CT_S2MM_AUX)
            flow(kc, WireBundle.Core, CT_STREAM_OUT, shim, WireBundle.DMA, n.SHIM_S2MM_KV)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write qk_norm_rope_q8_params.hpp to PATH, not the design")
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
