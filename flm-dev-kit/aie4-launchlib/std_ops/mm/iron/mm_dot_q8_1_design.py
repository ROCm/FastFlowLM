#
# mm/iron/mm_dot_q8_1_design.py -- y = act(x W), x Q8_1, small N, over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The mm_dot_q8_1 design. It is the only place of the numbers.

  python3 mm_dot_q8_1_design.py [--config PATH]                 print the design (MLIR)
  python3 mm_dot_q8_1_design.py [--config PATH] --header PATH   write mm_dot_q8_1_params.hpp
"""

import argparse
import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aie import AIEDevice, DMAChannelDir, WireBundle, buffer, core, device, external_func, flow, lock, \
    mem, memtile_dma, packetflow, tile
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from act_codes import add_act_codes
from aie4_hw import CORE_LOCK_BASE
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "K": (int, "Values in a row of x and of W (the dot length)."),
    "N": (int, "Outputs of a row (rows of W)."),
}

L1_BYTES = 56 * 1024
MT_BYTES = 448 * 1024
FIRST_ROW = 2
SLOTS = 2

CT_S2MM_X, CT_S2MM_W = 0, 1
MT_S2MM_X = (0, 4)
MT_S2MM_W = 1
MT_S2MM_OUT = (2, 3, 6, 7)
MT_MM2S_X, MT_MM2S_W, MT_MM2S_OUT = 0, 4, 8


def make_numbers(config):
    n = Numbers("mm_dot_q8_1", "mm/iron/mm_dot_q8_1_design.py")
    n.load_config(config, CONFIG)
    io = n.load_io(config, {"out": "bf16_word"})
    out_bf16 = io["out"] == "bf16"
    if out_bf16 and n.N % 2 != 0:
        sys.exit(f"mm_dot_q8_1: [io].out = 'bf16' requires N ({n.N}) to be even")
    out_wl = n.N // 2 if out_bf16 else n.N
    n.add("OUT_BF16", out_bf16, "True when out is packed bf16 [L][N], false when bf16_word [L][N] int32.")
    n.add("OUT_WORDS_LOCAL", out_wl, "int32 words emitted per core per row.")
    n.add("OUT_WORDS_ROW", out_wl, "int32 words emitted per row.")
    if n.K % 256 or n.K < 256:
        sys.exit(f"mm_dot_q8_1: K {n.K} is not supported: K must be a multiple of 256 (a 288 B Q8_1 group)")
    n.add("X_ROW_BYTES", n.K // 256 * 288, "Bytes of x in a row (Q8_1).")
    n.add("X_ROW_WORDS", n.K // 256 * 72, "32-bit words of x in a row.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("HALVES", 2, "Half-columns per column (one per shim AXI interface).")
    n.add("HALF_CORES", 2, "Cores per half-column.")
    l1 = SLOTS * n.X_ROW_BYTES + 2 * n.N * n.K + 64
    mt = SLOTS * n.CORES * (n.X_ROW_BYTES + 4 * n.OUT_WORDS_LOCAL) + n.CORES * 2 * n.N * n.K
    if n.N < 1 or l1 > L1_BYTES or mt > MT_BYTES:
        sys.exit(f"mm_dot_q8_1: N {n.N} at K {n.K} is not supported: W must fit the L1 of a core "
                 f"({l1} of {L1_BYTES} B) and the mem tile ({mt} of {MT_BYTES} B).")
    add_act_codes(n, "RTP field act", sigmoid=True)
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_IDX_ACT", 1, "Index in the RTP buffer: the activation code.")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "vdq8_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("SHIM_MM2S_X0", 0, "Shim MM2S channel of cores 0,1 x rows (AXI 0).")
    n.add("SHIM_MM2S_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_MM2S_X1", 2, "Shim MM2S channel of cores 2,3 x rows (AXI 1).")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel of the y rows.")
    n.add("SHIM_BD_X0_PAD", 0, "Shim BD of cores 0,1 pad rows (bank 0).")
    n.add("SHIM_BD_X0_Q", 1, "Shim BD of cores 0,1 full-wrap x chunks (bank 0).")
    n.add("SHIM_BD_X0", 2, "Shim BD of cores 0,1 x rows (bank 0).")
    n.add("SHIM_BD_W", 3, "Shim BD of W, CORES times (bank 0).")
    n.add("SHIM_BD_OUT_PAD", 4, "Shim BD of pad y rows (bank 0).")
    n.add("SHIM_BD_OUT", 5, "Shim BD of y rows (bank 0).")
    n.add("SHIM_BD_X1_PAD", 16, "Shim BD of cores 2,3 pad rows (bank 1).")
    n.add("SHIM_BD_X1_Q", 17, "Shim BD of cores 2,3 full-wrap x chunks (bank 1).")
    n.add("SHIM_BD_X1", 18, "Shim BD of cores 2,3 x rows (bank 1).")
    return n


def design(n):
    x_ty = vector(n.X_ROW_WORDS, np.int32)
    w_ty = vector(n.N * n.K, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)

    def core_tile(ct, c, k, row_fn, init_fn):
        tag = f"{c}_{k}"
        x = [buffer(ct, x_ty, name=f"vdq8_x{i}_{tag}", mem_bank=1 + i) for i in range(2)]
        w = buffer(ct, w_ty, name=f"vdq8_w_{tag}", mem_bank=3)
        pp = buffer(ct, pp_ty, name=f"vdq8_pp_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        x_prod, x_cons = lock(ct, lock_id=0, init=2), lock(ct, lock_id=1, init=0)
        w_prod, w_cons = lock(ct, lock_id=2, init=1), lock(ct, lock_id=3, init=0)

        @core(ct, stack_size=4096)
        def _():
            init_fn(pp)
            for _ in range_(sys.maxsize):
                acquire(w_cons)
                row_fn(x[0], x[1], w, rtp, pp, constant(CORE_LOCK_BASE + 0), constant(CORE_LOCK_BASE + 1))
                release(w_prod)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w, w_prod, w_cons)]),
            ])

    def mem_tile(mt, c):
        cores = range(n.CORES)
        x = [[buffer(mt, vector(n.HALF_CORES * n.X_ROW_WORDS, np.int32), name=f"vdq8_mt_x{h}_{i}_{c}",
                     address=(2 * h + i) * 131072 + (2 * h + i) * 192)
              for i in range(SLOTS)] for h in range(n.HALVES)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        w = buffer(mt, vector(n.CORES * n.N * n.K, bfloat16), name=f"vdq8_mt_w_{c}", address=4 * 131072 + 4 * 192)
        w_free, w_full = [lock(mt, init=1) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * n.OUT_WORDS_LOCAL, np.int32), name=f"vdq8_mt_out{i}_{c}",
                      address=(6 + i) * 131072 + (5 + i) * 192) for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]

        def x_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=(k % n.HALF_CORES) * n.X_ROW_WORDS, length=n.X_ROW_WORDS)

        def w_part(k, acq, rel):
            return Bd(w, acq[k], rel[k], offset=k * n.N * n.K, length=n.N * n.K)

        def out_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_WORDS_LOCAL, length=n.OUT_WORDS_LOCAL)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [w_part(k, w_free, w_full) for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [out_part(b, k, out_full, out_free) for b in out for k in cores]),
        ]
        for h in range(n.HALVES):
            hc = range(h * n.HALF_CORES, (h + 1) * n.HALF_CORES)
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_X[h], [x_part(b, k, x_free, x_full) for b in x[h] for k in hc]))
        for k in cores:
            h = k // n.HALF_CORES
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [x_part(b, k, x_full, x_free) for b in x[h]]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_W + k, [w_part(k, w_full, w_free)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k], [out_part(b, k, out_free, out_full) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        row_fn = external_func("mm_dot_q8_1_rows", inputs=[x_ty, x_ty, w_ty, rtp_ty, pp_ty, np.int32, np.int32],
                               link_with="mm_dot_q8_1.o")
        init_fn = external_func("mm_dot_q8_1_init", inputs=[pp_ty], link_with="mm_dot_q8_1.o")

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
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, row_fn, init_fn)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X0, mems[c], MT_S2MM_X[0])
            dma_flow(shims[c], n.SHIM_MM2S_X1, mems[c], MT_S2MM_X[1])
            dma_flow(shims[c], n.SHIM_MM2S_W, mems[c], MT_S2MM_W)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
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
    ap.add_argument("--header", metavar="PATH", help="write mm_dot_q8_1_params.hpp to PATH, not the design")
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
