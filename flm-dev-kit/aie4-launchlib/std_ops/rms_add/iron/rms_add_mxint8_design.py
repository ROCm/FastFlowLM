#
# rms_add/mxint8/iron/rms_add_mxint8_design.py -- rms_add with an MXINT8 y, over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_add_mxint8 design. It is the only place of the numbers.

  python3 rms_add_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_add_mxint8_design.py [--config PATH] --header PATH   write rms_add_mxint8_params.hpp
  python3 rms_add_mxint8_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the
                                                                   trace units of column 0 and a sequence of one
                                                                   call of TRACE_L rows (a copy of host/rms_add_mxint8_seq.hpp)

For each row: h = bf16(x + r) (bf16 out), y = MXINT8(h w s) with s = 1 / rms(h) in fp32.
y of a row is the MX36 edge: D / 32 units of 36 B, 4 x [E8M0 E][8 int8], the same E 4 times (Y_ROW_BYTES bytes).
The core writes y to its L1 buffer y with fifo_st_push_conv_v64mxint8_ebs32 (64 fp32 lanes -> 72 B), then sends
each row on its output stream as [h (2 D bytes) | y (Y_ROW_BYTES)].

COLS columns, CORES cores each. Per column (as rms_add, but the out path):

  DDR w, x --shim MM2S 0--> mem S2MM 0 --> mem MM2S k --> core k S2MM 0 (w, then x)
  DDR r    --shim MM2S 1--> mem S2MM 1 --> mem MM2S CORES+k --> core k S2MM 1
  core k output stream --> mem S2MM 2+k (a slot is [h | y] in bytes)
      --> mem MM2S 2*CORES (y part of each core in turn) --> shim S2MM 0 (y rows: plane 0 of out)
      --> mem MM2S 2*CORES + 1 (h part of each core in turn) --> shim S2MM 1 (h rows: plane 1 of out)

Locks: core x, r: prod (init 2) / cons (init 0). Mem tile x, r: free / full per core; out: free, full, mid.
PAD rows, RTP and the BD rules are those of rms_add (see rms_add/iron/rms_add_design.py).
Ping-pong: PP_IDX_X, PP_IDX_R (the kernel reads and flips them).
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
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, npu_rtp_write, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "D": (int, "Hidden size: values in a row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_D = 4096   # L1: 2 slots of x and r, w, h and y: 52.5 KiB at 4096
FIRST_ROW = 2
SLOTS = 2

CT_S2MM_X, CT_S2MM_R = 0, 1


def make_numbers(config):
    n = Numbers("rms_add_mxint8", "rms_add_mxint8/iron/rms_add_mxint8_design.py")
    n.load_config(config, CONFIG)
    if n.D % 128 or not 128 <= n.D <= MAX_D:
        sys.exit(f"rms_add_mxint8: D {n.D} is not supported: D must be a multiple of 128 (an MX buffer holds "
                 f"a multiple of 128 values; the kernel does 64 a step) and at most {MAX_D} (L1)")
    n.add("Y_ROW_BYTES", n.D // 32 * 36, "Bytes of y in a row: D / 32 MX36 units of 36 B (4 x [E][8 int8]).")
    n.add("H_ROW_BYTES", 2 * n.D, "Bytes of h in a row (bf16).")
    n.add("OUT_ROW_BYTES", 2 * n.D + n.D // 32 * 36, "Bytes a core sends for a row on its stream: h, then y.")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rx_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # make trace
    n.add("TRACE_L", 96, "L of the traced call (host/trace_rms_add_mxint8.cpp).")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x.")
    n.add("SHIM_MM2S_R", 1, "Shim MM2S channel of r.")
    n.add("SHIM_S2MM_OUT_Y", 0, "Shim S2MM channel of the y rows.")
    n.add("SHIM_S2MM_OUT_H", 1, "Shim S2MM channel of the h rows.")
    n.add("SHIM_BD_W", 0, "Shim BD of w, CORES + PAD times (on SHIM_MM2S_X).")
    n.add("SHIM_BD_X", 1, "Shim BD of the x rows (on SHIM_MM2S_X).")
    n.add("SHIM_BD_R", 2, "Shim BD of the r rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y", 3, "Shim BD of the y rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_R_PAD", 4, "Shim BD of the r pad rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y_PAD", 5, "Shim BD of the y of the pad rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_OUT_H", 16, "Shim BD of the h rows (on SHIM_S2MM_OUT_H, bank 1).")
    n.add("SHIM_BD_OUT_H_PAD", 17, "Shim BD of the h of the pad rows (on SHIM_S2MM_OUT_H, bank 1).")
    return n


def design(n, trace_size=0):
    row_ty = vector(n.D, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    MT_S2MM_X, MT_S2MM_R, MT_S2MM_OUT = 0, 1, 2
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES
    MT_MM2S_OUT_Y, MT_MM2S_OUT_H = MT_MM2S_OUT, MT_MM2S_OUT + 1

    def core_tile(ct, c, k, row_fn, take_w, zero_int32):
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"rx_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, row_ty, name=f"rx_r{i}_{tag}", mem_bank=2) for i in range(2)]
        h = buffer(ct, row_ty, name=f"rx_h_{tag}", mem_bank=3)
        w = buffer(ct, row_ty, name=f"rx_w_{tag}", mem_bank=3)
        y = buffer(ct, vector(n.Y_ROW_BYTES, np.int8), name=f"rx_y_{tag}", mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"rx_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = lock(ct, init=2), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                acquire(x_cons)
                take_w(x[0], x[1], w, pp)
                release(x_prod)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    acquire(x_cons)
                    acquire(r_cons)
                    row_fn(x[0], x[1], r[0], r[1], h, w, y, pp)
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
        x = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"rx_mt_x{i}_{c}") for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        r = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"rx_mt_r{i}_{c}") for i in range(SLOTS)]
        r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        # out slots in bytes: core k at k * OUT_ROW_BYTES, [h | y]
        out = [buffer(mt, vector(n.CORES * n.OUT_ROW_BYTES, np.int8), name=f"rx_mt_out{i}_{c}") for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out_mid = [lock(mt, init=0) for _ in cores]

        def d_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.D, length=n.D)

        def out_part(b, k, acq, rel, off, length):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_ROW_BYTES + off, length=length)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [d_part(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_R, [d_part(b, k, r_free, r_full) for b in r for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                  [out_part(b, k, out_full, out_mid, n.H_ROW_BYTES, n.Y_ROW_BYTES) for b in out for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H,
                  [out_part(b, k, out_mid, out_free, 0, n.H_ROW_BYTES) for b in out for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [d_part(b, k, x_full, x_free) for b in x]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_R + k, [d_part(b, k, r_full, r_free) for b in r]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT + k,
                      [out_part(b, k, out_free, out_full, 0, n.OUT_ROW_BYTES) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        row_fn = external_func("rms_add_mxint8_row", inputs=[row_ty] * 6 + [vector(n.Y_ROW_BYTES, np.int8), pp_ty], link_with="rms_add_mxint8.o")
        take_w = external_func("rms_add_mxint8_take_w", inputs=[row_ty, row_ty, row_ty, pp_ty],
                               link_with="rms_add_mxint8.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add_mxint8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]
        # Tokens of all columns to the controller of column 0 (single uC), before the launch routes.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, row_fn, take_w, zero_int32)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT + k)
            dma_flow(mems[c], MT_MM2S_OUT_Y, shims[c], n.SHIM_S2MM_OUT_Y)
            dma_flow(mems[c], MT_MM2S_OUT_H, shims[c], n.SHIM_S2MM_OUT_H)

        if not trace_size:
            # The host makes the sequence (host/rms_add_mxint8_seq.hpp). aiebu-asm needs one: an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/rms_add_mxint8_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24 (the token flows use 0..COLS-1).
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_X, MT_MM2S_X), first_packet_id=16)
        L = n.TRACE_L
        groups = (L + n.CORES - 1) // n.CORES
        for c in range(n.COLS):
            shim_dma_allocation(f"ra_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"ra_shim_r_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_R)
            shim_dma_allocation(f"ra_shim_out_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_Y)
            shim_dma_allocation(f"ra_shim_out_h_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_H)
        YW, HW = n.Y_ROW_BYTES // 4, n.D // 2  # words of y and of h in a row; out is in words

        @runtime_sequence(vector(L * n.D, bfloat16), vector(L * n.D, bfloat16), vector(n.D, bfloat16),
                          vector(L * n.D, np.int32))
        def sequence(x, r, w, out):
            ptrace.start_traces(trace_size, traces)
            counts = []
            for c in range(n.COLS):  # column_rows(): groups of CORES rows, split over the columns
                base, extra = groups // n.COLS, groups % n.COLS
                g0 = c * base + min(c, extra)
                first = min(L, g0 * n.CORES)
                count = min(L, (g0 + base + (c < extra)) * n.CORES) - first
                counts.append(count)
                if not count:
                    continue
                at, y_at, h_at = first * n.D, first * YW, L * HW + first * HW
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_W, mem=w,
                                  sizes=[1, 1, n.CORES + pad, n.D], strides=[0, 0, 0, 1])
                if pad:  # the pad rows first: r row `first` again; their y and h to the place of row `first`
                    npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R_PAD, mem=r, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y_PAD, mem=out,
                                      offsets=[0, 0, 0, y_at], sizes=[1, 1, pad, YW], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H_PAD, mem=out,
                                      offsets=[0, 0, 0, h_at], sizes=[1, 1, pad, HW], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=x, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R, mem=r, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                # the y rows (MX36) from word 0 of out, the h rows (bf16) from word L D / 2: one BD each
                npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y, mem=out,
                                  offsets=[0, 0, 0, y_at], sizes=[1, count, 1, YW], strides=[0, YW, 0, 1],
                                  issue_token=True)
                npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H, mem=out,
                                  offsets=[0, 0, 0, h_at], sizes=[1, count, 1, HW], strides=[0, HW, 0, 1],
                                  issue_token=True)
            for c in range(n.COLS):  # one wait for each S2MM BD that has a token
                if counts[c]:
                    npu_dma_wait(f"ra_shim_out_y_{c}")
                    npu_dma_wait(f"ra_shim_out_h_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write rms_add_mxint8_params.hpp to PATH, not the design")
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
