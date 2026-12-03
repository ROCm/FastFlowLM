#
# rms_add/iron/rms_add_design.py -- rms_add over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_add design. It is the only place of the numbers.

  python3 rms_add_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_add_design.py [--config PATH] --header PATH   write rms_add_params.hpp
  python3 rms_add_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the trace
                                                            units of column 0, and a runtime sequence of one
                                                            call of TRACE_L rows (a copy of host/rms_add_seq.hpp)

The config (default rms_add/config.toml) has D, EPS, and optional [io] out_h = "bf16" | "none".
For each row: h = x + r, y = rmsnorm(h) w.
When WRITE_H = 1 (out_h = "bf16"), each core writes [y | h] (2 * D bf16) and the mem tile sends y and h on two shim
S2MM channels. When WRITE_H = 0 (out_h = "none"), each core keeps h in L1 scratch and only sends y (D bf16).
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
    lock,
    mem,
    memtile_dma,
    packetflow,
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from formats import FORMAT_SPEC
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "D": (int, "Hidden size: bf16 in a row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_D = 4096
FIRST_ROW = 2
SLOTS = 2

CT_S2MM_X, CT_S2MM_R = 0, 1
CT_MM2S_OUT = 0


def make_numbers(config):
    n = Numbers("rms_add", "rms_add/iron/rms_add_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "rms_add", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG)
    n.add("FMT_NONE", FORMAT_SPEC["none"][0], "Format code for disabled port (none).")
    n.add("FMT_BF16", FORMAT_SPEC["bf16"][0], "Format code for bfloat16.")
    n.load_io(config, {"x": "bf16", "r": "bf16", "w": "bf16", "y": "bf16", "out_h": "bf16"})
    if any(n.io[p] != "bf16" for p in ("x", "r", "w", "y")) or n.io["out_h"] not in ("bf16", "none"):
        sys.exit(f"rms_add: unsupported [io] {n.io} (expected bf16 x/r/w/y and out_h in bf16|none)")
    if n.D % 64 or not 64 <= n.D <= MAX_D:
        sys.exit(f"rms_add: D {n.D} is not supported: D must be a multiple of 64 (the kernel does 64 bf16 a step) "
                 f"and at most {MAX_D} (L1)")
    write_h = int(n.io["out_h"] != "none")
    n.add("WRITE_H", write_h, "1 when out_h writes bf16 h to DDR, 0 when out_h is none.")
    n.add("OUT_LEN", (2 if write_h else 1) * n.D, "bf16 in the out buffer of a row: y, then h (when WRITE_H).")
    n.add("OUT_H_OFFSET", n.D if write_h else 0, "Offset of h in the out buffer of a row (bf16).")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r.")
    n.add("PP_IDX_OUT", 2, "Index in the ping-pong buffer: the slot of the next out.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "ra_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # When WRITE_H == 0: AXI 0 reads (x on MM2S 0, r on MM2S 1) while AXI 1 writes (y on S2MM 1).
    # When WRITE_H == 1: AXI 0 does x read + y write (MM2S 0, S2MM 0) while AXI 1 does r read + h write (MM2S 2, S2MM 1).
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
    n.add("TRACE_L", 96, "L of the traced call (host/trace_rms_add.cpp).")
    return n


def design(n, trace_size=0):
    row_ty = vector(n.D, bfloat16)
    out_ty = vector(n.OUT_LEN, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)

    MT_S2MM_X = 0
    MT_S2MM_R = 4 if n.WRITE_H else 1
    MT_S2MM_OUT = (2, 3, 6, 7)
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES
    MT_MM2S_OUT_Y, MT_MM2S_OUT_H = (MT_MM2S_OUT, MT_MM2S_OUT + 1) if n.WRITE_H else (MT_MM2S_OUT + 1, MT_MM2S_OUT)

    def core_tile(ct, c, k, row_fn, rms_add_take_w, zero_int32):
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"ra_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, row_ty, name=f"ra_r{i}_{tag}", mem_bank=2) for i in range(2)]
        out = [buffer(ct, out_ty, name=f"ra_out{i}_{tag}", mem_bank=3 if n.WRITE_H else 0) for i in range(2)]
        h = None if n.WRITE_H else buffer(ct, row_ty, name=f"ra_h_{tag}", mem_bank=3)
        w = buffer(ct, row_ty, name=f"ra_w_{tag}", mem_bank=1)
        pp = buffer(ct, pp_ty, name=f"ra_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = lock(ct, init=2), lock(ct, init=0)
        out_prod, out_cons = lock(ct, init=2), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                acquire(x_cons)
                rms_add_take_w(x[0], x[1], w, pp)
                release(x_prod)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    acquire(x_cons)
                    acquire(r_cons)
                    acquire(out_prod)
                    if n.WRITE_H:
                        row_fn(x[0], x[1], r[0], r[1], out[0], out[1], w, pp)
                    else:
                        row_fn(x[0], x[1], r[0], r[1], out[0], out[1], h, w, pp)
                    release(r_prod)
                    release(x_prod)
                    release(out_cons)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_R, [Bd(b, r_prod, r_cons) for b in r]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, out_cons, out_prod) for b in out]),
            ])

    def mem_tile(mt, c):
        cores = range(n.CORES)
        x = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_x{i}_{c}",
                    address=i * 131072 + i * 192) for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        r = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_r{i}_{c}",
                    address=(2 + i) * 131072 + (2 + i) * 192) for i in range(SLOTS)]
        r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * n.OUT_LEN, bfloat16), name=f"ra_mt_out{i}_{c}",
                      address=(4 + i) * 131072 + (4 + i) * 192) for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out_mid = [lock(mt, init=0) for _ in cores] if n.WRITE_H else None

        def d_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.D, length=n.D)

        def out_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_LEN, length=n.OUT_LEN)

        def out_half(b, k, acq, rel, h):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_LEN + h * n.OUT_H_OFFSET, length=n.D)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [d_part(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_R, [d_part(b, k, r_free, r_full) for b in r for k in cores]),
        ]
        if n.WRITE_H:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y, [out_half(b, k, out_full, out_mid, 0) for b in out for k in cores]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H, [out_half(b, k, out_mid, out_free, 1) for b in out for k in cores]),
            ]
        else:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y, [out_part(b, k, out_full, out_free) for b in out for k in cores]),
            ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [d_part(b, k, x_full, x_free) for b in x]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_R + k, [d_part(b, k, r_full, r_free) for b in r]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k], [out_part(b, k, out_free, out_full) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        if n.WRITE_H:
            row_fn = external_func("rms_add_row",
                                   inputs=[row_ty, row_ty, row_ty, row_ty, out_ty, out_ty, row_ty, pp_ty],
                                   link_with="rms_add.o")
        else:
            row_fn = external_func("rms_add_noh_row",
                                   inputs=[row_ty, row_ty, row_ty, row_ty, out_ty, out_ty, row_ty, row_ty, pp_ty],
                                   link_with="rms_add.o")
        rms_add_take_w = external_func("rms_add_take_w", inputs=[row_ty, row_ty, row_ty, pp_ty], link_with="rms_add.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, row_fn, rms_add_take_w, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                dma_flow(cores[c][k], CT_MM2S_OUT, mems[c], MT_S2MM_OUT[k])
            dma_flow(mems[c], MT_MM2S_OUT_Y, shims[c], n.SHIM_S2MM_OUT_Y)
            if n.WRITE_H:
                dma_flow(mems[c], MT_MM2S_OUT_H, shims[c], n.SHIM_S2MM_OUT_H)

        if not trace_size:
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        from design.common import trace_api as ptrace
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_X, MT_MM2S_X), first_packet_id=16)
        L = n.TRACE_L
        groups = (L + n.CORES - 1) // n.CORES
        for c in range(n.COLS):
            shim_dma_allocation(f"ra_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"ra_shim_r_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_R)
            shim_dma_allocation(f"ra_shim_out_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_Y)
            if n.WRITE_H:
                shim_dma_allocation(f"ra_shim_out_h_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_H)

        @runtime_sequence(vector(L * n.D, bfloat16), vector(L * n.D, bfloat16), vector(n.D, bfloat16),
                          vector((2 if n.WRITE_H else 1) * L * n.D, bfloat16))
        def sequence(x, r, w, out):
            ptrace.start_traces(trace_size, traces)
            counts = []
            for c in range(n.COLS):
                base, extra = groups // n.COLS, groups % n.COLS
                g0 = c * base + min(c, extra)
                first = min(L, g0 * n.CORES)
                count = min(L, (g0 + base + (c < extra)) * n.CORES) - first
                counts.append(count)
                if not count:
                    continue
                at = first * n.D
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_W, mem=w,
                                  sizes=[1, 1, n.CORES + pad, n.D], strides=[0, 0, 0, 1])
                if pad:
                    npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R_PAD, mem=r, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y_PAD, mem=out,
                                      offsets=[0, 0, 0, at], sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                    if n.WRITE_H:
                        npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H_PAD, mem=out,
                                          offsets=[0, 0, 0, L * n.D + at], sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=x, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R, mem=r, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y, mem=out, offsets=[0, 0, 0, at],
                                  sizes=[1, 1, count, n.D], strides=[0, 0, n.D, 1], issue_token=True)
                if n.WRITE_H:
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H, mem=out,
                                      offsets=[0, 0, 0, L * n.D + at], sizes=[1, 1, count, n.D], strides=[0, 0, n.D, 1],
                                      issue_token=True)
            for c in range(n.COLS):
                if counts[c]:
                    npu_dma_wait(f"ra_shim_out_y_{c}")
                    if n.WRITE_H:
                        npu_dma_wait(f"ra_shim_out_h_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_add/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write rms_add_params.hpp to PATH, not the design")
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
