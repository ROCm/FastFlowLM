#
# mvm/iron/mvm_dot_mxint8_design.py -- L=1 small/general-(K, N) BF16-W projection on npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Dedicated L=1 mvm_dot_mxint8 design configured via config_dot.toml (K, N, [io])."""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aie import AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, flow, lock, \
    mem, memtile_dma, tile
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_

from act_codes import add_act_codes
from aie4_hw import CORE_LOCK_BASE
from mvm_dot_common import CT_S2MM_W, CT_S2MM_X, FIRST_ROW, MT_MM2S_OUT, MT_MM2S_W, MT_MM2S_X, MT_S2MM_OUT, \
    MT_S2MM_W, MT_S2MM_X, choose_mvm_plan
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, setup_array_routes, vector

CONFIG = {
    "K": (int, "Values in x and in each row of W."),
    "N": (int, "Output rows (rows of W)."),
}


def make_numbers(config):
    n = Numbers("mvm_dot_mxint8", "mvm/iron/mvm_dot_mxint8_design.py")
    n.load_config(config, CONFIG)
    if n.K % 128 or n.K < 128:
        sys.exit(f"mvm_dot_mxint8: K {n.K} must be a multiple of 128 (132 B MX33 load)")
    io = n.load_io(config, {"out": "bf16_word"})
    out_bf16 = io["out"] == "bf16"
    x_bytes = n.K // 128 * 132
    x_words = n.K // 128 * 33
    rc, rk, n_step, w_slots, col_b = choose_mvm_plan("mvm_dot_mxint8", n.K, n.N, out_bf16, x_bytes)
    out_ws = n_step // 2 if out_bf16 else n_step
    out_wt = n.N // 2 if out_bf16 else n.N
    n.add("X_ROW_BYTES", x_bytes, "Bytes of x (L=1).")
    n.add("X_ROW_WORDS", x_words, "32-bit words of x (L=1).")
    n.add("ID_BYTES", 32 * 132, "Bytes of the identity MX matrix (32 units of 132 B).")
    n.add("OUT_BF16", out_bf16, "True when out is packed bf16 [N], false when bf16_word [N] int32.")
    n.add("COLS", 3, "Columns of the array (including spare launch_routes columns).")
    n.add("RUN_COLS", rc, "Active columns in L=1 execution.")
    n.add("RUN_CORES", rk, "Active cores per active column.")
    n.add("N_STEP", n_step, "Rows of W processed per core per W batch.")
    n.add("W_SLOTS", w_slots, "Ping-pong slots of W in core L1 (1 or 2).")
    n.add("COL_BATCHES", col_b, "W batches executed on columns 0, 1, 2.")
    n.add("OUT_WORDS_STEP", out_ws, "int32 words emitted per core per W batch.")
    n.add("OUT_WORDS_TOTAL", out_wt, "Total int32 words written to out.")
    add_act_codes(n, "RTP field act", sigmoid=True)
    n.add("PP_IDX_W", 0, "Index in the ping-pong buffer: next W slot.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ACT", 0, "Index in the RTP buffer: activation code.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "mvm_dot_mxint8_rtp", "RTP buffer prefix <RTP_BUF_NAME>_<c>_<k>.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_MM2S_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel of out.")
    n.add("SHIM_BD_X", 0, "Shim BD id of x.")
    n.add("SHIM_BD_W", 1, "Shim BD id of W.")
    n.add("SHIM_BD_OUT", 2, "Shim BD id of out.")
    return n


def design(n):
    x_ty = vector(n.X_ROW_WORDS, np.int32)
    w_ty = vector(n.N_STEP * n.K, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    large_x = n.X_ROW_BYTES > 16384

    def core_tile(ct, c, k, run_fn, init_fn):
        tag = f"{c}_{k}"
        if large_x:
            x = buffer(ct, x_ty, name=f"md_x_{tag}", address=0x4000)
            if n.W_SLOTS == 2:
                w0 = buffer(ct, w_ty, name=f"md_w0_{tag}", address=0xC000)
                w1 = buffer(ct, w_ty, name=f"md_w1_{tag}", address=0xE000)
            else:
                w0 = buffer(ct, w_ty, name=f"md_w0_{tag}", address=0xC000)
                w1 = w0
        else:
            x = buffer(ct, x_ty, name=f"md_x_{tag}", mem_bank=1)
            if n.W_SLOTS == 2:
                w0 = buffer(ct, w_ty, name=f"md_w0_{tag}", mem_bank=2)
                w1 = buffer(ct, w_ty, name=f"md_w1_{tag}", mem_bank=3)
            else:
                w0 = buffer(ct, w_ty, name=f"md_w0_{tag}", address=0x8000)
                w1 = w0
        ident = buffer(ct, vector(n.ID_BYTES // 4, np.int32), name=f"md_id_{tag}", mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"md_pp_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        x_prod, x_cons = lock(ct, lock_id=0, init=1), lock(ct, lock_id=1, init=0)
        w_prod, w_cons = lock(ct, lock_id=2, init=n.W_SLOTS), lock(ct, lock_id=3, init=0)

        @core(ct, stack_size=4096)
        def _():
            init_fn(pp, ident)
            for _ in range_(sys.maxsize):
                acquire(x_cons)
                run_fn(x, w0, w1, rtp, pp, constant(n.COL_BATCHES[c]),
                       constant(CORE_LOCK_BASE + 2), constant(CORE_LOCK_BASE + 3))
                release(x_prod)

        @mem(ct)
        def _(block):
            w_bds = [Bd(w0, w_prod, w_cons), Bd(w1, w_prod, w_cons)] if n.W_SLOTS == 2 else [Bd(w0, w_prod, w_cons)]
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(x, x_prod, x_cons)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, w_bds),
            ])

    def mem_tile(mt, c):
        rk = range(n.RUN_CORES)
        mt_x = [buffer(mt, x_ty, name=f"md_mt_x{i}_{c}", address=i * 32768 + i * 192) for i in range(2)]
        x_free, x_full = lock(mt, init=2), lock(mt, init=0)
        mt_w = [buffer(mt, vector(n.RUN_CORES * n.N_STEP * n.K, bfloat16), name=f"md_mt_w{i}_{c}",
                       address=65536 + i * 131072 + (2 + i) * 192) for i in range(n.W_SLOTS)]
        w_free = [lock(mt, init=n.W_SLOTS) for _ in rk]
        w_full = [lock(mt, init=0) for _ in rk]
        mt_out = [buffer(mt, vector(n.RUN_CORES * n.OUT_WORDS_STEP, np.int32), name=f"md_mt_out{i}_{c}",
                         address=393216 + i * 4096 + (4 + i) * 192) for i in range(2)]
        out_free, out_full = [lock(mt, init=2) for _ in rk], [lock(mt, init=0) for _ in rk]

        def w_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.N_STEP * n.K, length=n.N_STEP * n.K)

        def out_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_WORDS_STEP, length=n.OUT_WORDS_STEP)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [Bd(b, x_free, x_full) for b in mt_x]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_X, [Bd(b, x_full, x_free) for b in mt_x]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [w_part(b, k, w_free, w_full) for b in mt_w for k in rk]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [out_part(b, k, out_full, out_free) for b in mt_out for k in rk]),
        ]
        for k in rk:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_W + k, [w_part(b, k, w_full, w_free) for b in mt_w]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k], [out_part(b, k, out_free, out_full) for b in mt_out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        run_fn = external_func("mvm_dot_mxint8_run", inputs=[x_ty, w_ty, w_ty, rtp_ty, pp_ty, np.int32, np.int32, np.int32], link_with="mvm_dot_mxint8.o")
        init_fn = external_func("mvm_dot_mxint8_init", inputs=[pp_ty, vector(n.ID_BYTES // 4, np.int32)], link_with="mvm_dot_mxint8.o")

        shims = [tile(c, 0) for c in range(n.RUN_COLS)]
        mems = [tile(c, 1) for c in range(n.RUN_COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(4)] for c in range(n.RUN_COLS)]
        setup_array_routes(shims, mems, cores)

        for c in range(n.RUN_COLS):
            for k in range(n.RUN_CORES):
                core_tile(cores[c][k], c, k, run_fn, init_fn)
            if n.RUN_CORES == 1:
                dma_flow(shims[c], n.SHIM_MM2S_X, cores[c][0], CT_S2MM_X)
                dma_flow(shims[c], n.SHIM_MM2S_W, cores[c][0], CT_S2MM_W)
                flow(cores[c][0], WireBundle.Core, 0, shims[c], WireBundle.DMA, n.SHIM_S2MM_OUT)
            else:
                mem_tile(mems[c], c)
                dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
                dma_flow(shims[c], n.SHIM_MM2S_W, mems[c], MT_S2MM_W)
                for k in range(n.RUN_CORES):
                    dma_flow(mems[c], MT_MM2S_X, cores[c][k], CT_S2MM_X)
                    dma_flow(mems[c], MT_MM2S_W + k, cores[c][k], CT_S2MM_W)
                    flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT[k])
                dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config_dot.toml"))
    ap.add_argument("--header", metavar="PATH", help="write mvm_dot_mxint8_params.hpp to PATH, not the design")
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
