#
# rms_add/iron/rms_add_q8_1_design.py -- rms_add with a Q8_1 y, over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_add_q8_1 design. It is the only place of the numbers.

  python3 rms_add_q8_1_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_add_q8_1_design.py [--config PATH] --header PATH   write rms_add_q8_1_params.hpp

For each row: h = bf16(x + r), y = Q8_1(h w s) with s = 1 / rms(h) in fp32.
Supports [io] r = "bf16" (default) or "q8_1" (dequantized on core),
and [io] out_h = "bf16" (default) or "none" (core only streams y on MS0, skipping h DDR writes).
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
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from formats import FORMAT_SPEC
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "D": (int, "Hidden size: values in a row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_D = 4096
FIRST_ROW = 2
SLOTS = 2

CT_S2MM_X, CT_S2MM_R = 0, 1


def make_numbers(config):
    n = Numbers("rms_add_q8_1", "rms_add/iron/rms_add_q8_1_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "rms_add_q8_1", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG)
    n.add("FMT_NONE", FORMAT_SPEC["none"][0], "Format code for disabled port (none).")
    n.add("FMT_BF16", FORMAT_SPEC["bf16"][0], "Format code for bfloat16.")
    n.add("FMT_Q8_1", FORMAT_SPEC["q8_1"][0], "Format code for Q8_1 (288 B per 256 values).")
    n.load_io(config, {"x": "bf16", "r": "bf16", "w": "bf16", "y": "q8_1", "out_h": "bf16", "yh": "none"})
    if (n.io["x"] != "bf16" or n.io["w"] != "bf16" or n.io["y"] != "q8_1"
            or n.io["r"] not in ("bf16", "q8_1") or n.io["out_h"] not in ("bf16", "none")
            or n.io["yh"] not in ("none", "yh_q8_1")):
        sys.exit(f"rms_add_q8_1: unsupported [io] {n.io} (expected x/w=bf16, r=bf16|q8_1, y=q8_1, out_h=bf16|none)")
    if n.D % 256 or not 256 <= n.D <= MAX_D:
        sys.exit(f"rms_add_q8_1: D {n.D} is not supported: D must be a multiple of 256 and at most {MAX_D} (L1)")
    write_h = int(n.io["out_h"] != "none")
    r_q8 = int(n.io["r"] == "q8_1")
    y_bytes = n.D // 256 * 288
    r_bytes = y_bytes if r_q8 else 2 * n.D
    n.add("WRITE_H", write_h, "1 when out_h writes bf16 h to DDR, 0 when out_h is none.")
    n.add("Y_ROW_BYTES", y_bytes, "Bytes of y in a row: D / 256 Q8_1 groups of 288 B.")
    n.add("R_ROW_BYTES", r_bytes, "Bytes of r in a row (2 * D for bf16, D / 256 * 288 for q8_1).")
    n.add("H_ROW_BYTES", 2 * n.D, "Bytes of h in a row (bf16).")
    n.add("OUT_ROW_BYTES", (2 * n.D if write_h else 0) + y_bytes,
          "Bytes a core sends for a row on its stream: [h | y] when WRITE_H, [y] when out_h is none.")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rq8_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x (AXI 0).")
    n.add("SHIM_MM2S_R", 2 if write_h else 1, "Shim MM2S channel of r.")
    n.add("SHIM_S2MM_OUT_Y", 0 if write_h else 1, "Shim S2MM channel of the y rows.")
    n.add("SHIM_S2MM_OUT_H", 1, "Shim S2MM channel of the h rows (AXI 1).")
    n.add("SHIM_BD_W", 0, "Shim BD of w, CORES + PAD times (on SHIM_MM2S_X).")
    n.add("SHIM_BD_X", 1, "Shim BD of the x rows (on SHIM_MM2S_X).")
    n.add("SHIM_BD_R", 18 if write_h else 2, "Shim BD of the r rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y", 3 if write_h else 16, "Shim BD of the y rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_R_PAD", 19 if write_h else 4, "Shim BD of the r pad rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y_PAD", 5 if write_h else 17, "Shim BD of the y of the pad rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_OUT_H", 16, "Shim BD of the h rows (on SHIM_S2MM_OUT_H, bank 1).")
    n.add("SHIM_BD_OUT_H_PAD", 17, "Shim BD of the h of the pad rows (on SHIM_S2MM_OUT_H, bank 1).")
    return n


def design(n):
    r_q8 = n.FMT_R == n.FMT_Q8_1
    r_words = n.R_ROW_BYTES // 4
    out_words = n.OUT_ROW_BYTES // 4
    y_words = n.Y_ROW_BYTES // 4
    h_words = n.H_ROW_BYTES // 4
    row_ty = vector(n.D, bfloat16)
    r_ty = vector(r_words, np.int32) if r_q8 else row_ty
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    MT_S2MM_X = 0
    MT_S2MM_R = 4 if n.WRITE_H else 1
    MT_S2MM_OUT = (2, 3, 6, 7)
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES
    MT_MM2S_OUT_Y, MT_MM2S_OUT_H = (MT_MM2S_OUT, MT_MM2S_OUT + 1) if n.WRITE_H else (MT_MM2S_OUT + 1, MT_MM2S_OUT)

    def core_tile(ct, c, k, row_fn, take_w, init_fn):
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"rq8_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, r_ty, name=f"rq8_r{i}_{tag}", mem_bank=2) for i in range(2)]
        h = buffer(ct, row_ty, name=f"rq8_h_{tag}", mem_bank=3)
        w = buffer(ct, row_ty, name=f"rq8_w_{tag}", mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"rq8_pp_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = lock(ct, init=2), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                acquire(x_cons)
                take_w(x[0], x[1], w, pp)
                release(x_prod)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    acquire(x_cons)
                    acquire(r_cons)
                    row_fn(x[0], x[1], r[0], r[1], h, w, pp)
                    release(r_prod)
                    release(x_prod)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_R, [Bd(b, r_prod, r_cons) for b in r]),
            ])

    def mem_tile(mt, c):
        cores = range(n.CORES)
        x = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"rq8_mt_x{i}_{c}",
                    address=i * 131072 + i * 192) for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        r_mt_ty = vector(n.CORES * r_words, np.int32) if r_q8 else vector(n.CORES * n.D, bfloat16)
        r_elem = r_words if r_q8 else n.D
        r = [buffer(mt, r_mt_ty, name=f"rq8_mt_r{i}_{c}",
                    address=(2 + i) * 131072 + (2 + i) * 192) for i in range(SLOTS)]
        r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * out_words, np.int32), name=f"rq8_mt_out{i}_{c}",
                      address=(4 + i) * 131072 + (4 + i) * 192) for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out_mid = [lock(mt, init=0) for _ in cores] if n.WRITE_H else None

        def x_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.D, length=n.D)

        def r_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * r_elem, length=r_elem)

        def out_part(b, k, acq, rel, off, length):
            return Bd(b, acq[k], rel[k], offset=k * out_words + off, length=length)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [x_part(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_R, [r_part(b, k, r_free, r_full) for b in r for k in cores]),
        ]
        if n.WRITE_H:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                      [out_part(b, k, out_full, out_mid, h_words, y_words) for b in out for k in cores]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H,
                      [out_part(b, k, out_mid, out_free, 0, h_words) for b in out for k in cores]),
            ]
        else:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                      [out_part(b, k, out_full, out_free, 0, y_words) for b in out for k in cores]),
            ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [x_part(b, k, x_full, x_free) for b in x]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_R + k, [r_part(b, k, r_full, r_free) for b in r]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k],
                      [out_part(b, k, out_free, out_full, 0, out_words) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        if r_q8:
            row_fn = external_func("rms_add_q8_1_rq8_row",
                                   inputs=[row_ty, row_ty, r_ty, r_ty, row_ty, row_ty, pp_ty],
                                   link_with="rms_add_q8_1.o")
        else:
            row_fn = external_func("rms_add_q8_1_row",
                                   inputs=[row_ty] * 6 + [pp_ty],
                                   link_with="rms_add_q8_1.o")
        init_fn = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add_q8_1.o")
        take_w = external_func("rms_add_q8_1_take_w", inputs=[row_ty, row_ty, row_ty, pp_ty],
                               link_with="rms_add_q8_1.o")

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
                core_tile(cores[c][k], c, k, row_fn, take_w, init_fn)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT[k])
            dma_flow(mems[c], MT_MM2S_OUT_Y, shims[c], n.SHIM_S2MM_OUT_Y)
            if n.WRITE_H:
                dma_flow(mems[c], MT_MM2S_OUT_H, shims[c], n.SHIM_S2MM_OUT_H)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write rms_add_q8_1_params.hpp to PATH, not the design")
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
