#
# rms_add/iron/rms_add_mxint8_design.py -- rms_add with MXINT8 y over L rows on 12 cores.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_add_mxint8 design. It is the only place of the numbers.

  python3 rms_add_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_add_mxint8_design.py [--config PATH] --header PATH   write rms_add_mxint8_params.hpp
  python3 rms_add_mxint8_design.py [--config PATH] --trace-size N  the `make trace` build

Config keys: D, EPS, optional GROUPS (default 1).
Optional [io]:
  r     = "bf16" (default) | "mx33" | "none" (pure grouped RMSNorm)
  scale = "none" (default) | "bf16_word" (broadcast r[L, D] * (scale_mult * scale[L, GROUPS]))
  out_h = "bf16" (default) | "none"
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

from formats import FORMAT_SPEC
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "D": (int, "Hidden size: values in a group row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}
OPTIONAL_CONFIG = {
    "GROUPS": (int, 1, "Independent RMSNorm groups per token (default 1; e.g. 4 for MHC)."),
}

MAX_D = 4096
FIRST_ROW = 2
SLOTS = 2
ID_BYTES = 32 * 132

CT_S2MM_X, CT_S2MM_R = 0, 1


def make_numbers(config):
    n = Numbers("rms_add_mxint8", "rms_add/iron/rms_add_mxint8_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "rms_add_mxint8", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG, optional=OPTIONAL_CONFIG)
    n.add("FMT_NONE", FORMAT_SPEC["none"][0], "Format code for disabled port (none).")
    n.add("FMT_BF16", FORMAT_SPEC["bf16"][0], "Format code for bfloat16.")
    n.add("FMT_BF16_WORD", FORMAT_SPEC["bf16_word"][0], "Format code for bf16_word (bf16 << 16 in int32).")
    n.add("FMT_MX33", FORMAT_SPEC["mx33"][0], "Format code for MX33 (33 B per 32 values).")
    n.load_io(config, {"x": "bf16", "r": "bf16", "scale": "none", "w": "bf16", "y": "mx33", "out_h": "bf16", "yh": "none"})
    if (n.io["x"] != "bf16" or n.io["w"] != "bf16" or n.io["y"] != "mx33"
            or n.io["r"] not in ("bf16", "mx33", "none")
            or n.io["scale"] not in ("none", "bf16_word")
            or n.io["out_h"] not in ("bf16", "none")
            or n.io["yh"] not in ("none", "yh_mx33")):
        sys.exit(f"rms_add_mxint8: unsupported [io] {n.io}")
    if n.io["r"] == "none" and (n.io["scale"] != "none" or n.io["out_h"] != "none"):
        sys.exit(f"rms_add_mxint8: r = none requires scale = none and out_h = none (got {n.io})")
    if n.D % 128 or not 128 <= n.D <= MAX_D:
        sys.exit(f"rms_add_mxint8: D {n.D} must be a multiple of 128 and at most {MAX_D}")
    if n.GROUPS < 1 or n.GROUPS * 2 * n.D > 16384:
        sys.exit(f"rms_add_mxint8: GROUPS={n.GROUPS} * 2*D={2*n.D} must fit in one 16 KiB L1 bank")

    has_r = int(n.io["r"] != "none")
    has_scale = int(n.io["scale"] != "none")
    write_h = int(n.io["out_h"] != "none")
    r_mx = int(n.io["r"] == "mx33")
    y_bytes = n.D // 32 * 33
    r_bytes = y_bytes if r_mx else (2 * n.D if has_r else 0)
    n.add("HAS_R", has_r, "1 when residual input r is present, 0 for pure RMSNorm (r = none).")
    n.add("HAS_SCALE", has_scale, "1 when broadcast r is scaled by scale[L][GROUPS] bf16_word.")
    n.add("WRITE_H", write_h, "1 when out_h writes bf16 h to DDR, 0 when out_h is none.")
    n.add("Y_ROW_BYTES", y_bytes, "Bytes of y in a group row: D / 32 MX33 blocks of 33 B.")
    n.add("R_ROW_BYTES", r_bytes, "Bytes of r in a group row (0 when r = none).")
    n.add("H_ROW_BYTES", 2 * n.D, "Bytes of h in a group row (bf16).")
    n.add("OUT_ROW_BYTES", (2 * n.D if write_h else 0) + y_bytes,
          "Bytes a core sends per group on MS0: [h | y] when WRITE_H, [y] when !WRITE_H.")
    n.add("ID_BYTES", ID_BYTES, "Bytes of the identity MX matrix of the dequantizing MMAC.")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r (and scale).")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: tokens of the core in this launch (pad tokens too).")
    n.add("RTP_IDX_SCALE_MULT", 1, "Index in the RTP buffer: fp32 bits of scale_mult (used when HAS_SCALE).")
    n.add("RTP_LEN", 2 if has_scale else 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rx_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("TRACE_L", 96, "L of the traced call (host/trace_rms_add_mxint8.cpp).")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x (AXI 0).")
    n.add("SHIM_MM2S_R", 2 if write_h else 1, "Shim MM2S channel of r.")
    n.add("SHIM_MM2S_S", 3, "Shim MM2S channel of scale (when HAS_SCALE, AXI 1).")
    n.add("SHIM_S2MM_OUT_Y", 0 if write_h else 1, "Shim S2MM channel of y.")
    n.add("SHIM_S2MM_OUT_H", 1, "Shim S2MM channel of h (AXI 1).")
    n.add("SHIM_BD_W", 0, "Shim BD of w, CORES + PAD times (on SHIM_MM2S_X).")
    n.add("SHIM_BD_X", 1, "Shim BD of x (on SHIM_MM2S_X).")
    n.add("SHIM_BD_R", 18 if write_h else 2, "Shim BD of r (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y", 3 if write_h else 16, "Shim BD of y (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_R_PAD", 19 if write_h else 4, "Shim BD of r pad rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y_PAD", 5 if write_h else 17, "Shim BD of y pad rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_OUT_H", 16, "Shim BD of h (on SHIM_S2MM_OUT_H, bank 1).")
    n.add("SHIM_BD_OUT_H_PAD", 17, "Shim BD of h pad rows (on SHIM_S2MM_OUT_H, bank 1).")
    n.add("SHIM_BD_S", 20, "Shim BD of scale (on SHIM_MM2S_S, bank 1).")
    n.add("SHIM_BD_S_PAD", 21, "Shim BD of scale pad rows (on SHIM_MM2S_S, bank 1).")
    return n


def design(n, trace_size=0):
    r_mx = n.FMT_R == n.FMT_MX33
    r_words = n.R_ROW_BYTES // 4
    out_words = n.OUT_ROW_BYTES // 4
    y_words = n.Y_ROW_BYTES // 4
    h_words = n.H_ROW_BYTES // 4
    row_ty = vector(n.D, bfloat16)
    w_ty = vector(n.GROUPS * n.D, bfloat16)
    r_ty = vector(r_words, np.int32) if r_mx else row_ty
    s_ty = vector(n.GROUPS, np.int32)
    id_ty = vector(n.ID_BYTES // 4, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    MT_S2MM_X = 0
    MT_S2MM_R = 4 if n.WRITE_H else 1
    MT_S2MM_S = 5
    MT_S2MM_OUT = (2, 3, 6, 7)
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES
    MT_MM2S_OUT_Y, MT_MM2S_OUT_H = (MT_MM2S_OUT, MT_MM2S_OUT + 1) if n.WRITE_H else (MT_MM2S_OUT + 1, MT_MM2S_OUT)

    def core_tile(ct, c, k, row_fn, take_w, init_fn):
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"rx_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, r_ty, name=f"rx_r{i}_{tag}", mem_bank=2) for i in range(2)] if n.HAS_R else None
        s = [buffer(ct, s_ty, name=f"rx_s{i}_{tag}", mem_bank=0) for i in range(2)] if n.HAS_SCALE else None
        h = buffer(ct, row_ty, name=f"rx_h_{tag}", mem_bank=0) if n.HAS_R else None
        w = buffer(ct, w_ty, name=f"rx_w_{tag}", mem_bank=3)
        ident = buffer(ct, id_ty, name=f"rx_id_{tag}", mem_bank=0) if r_mx else None
        pp = buffer(ct, pp_ty, name=f"rx_pp_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = (lock(ct, init=2), lock(ct, init=0)) if n.HAS_R else (None, None)
        r_mid = lock(ct, init=0) if n.HAS_SCALE else None

        @core(ct, stack_size=2048)
        def _():
            if r_mx:
                init_fn(pp, ident)
            else:
                init_fn(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                for g in range_(n.GROUPS):
                    acquire(x_cons)
                    take_w(x[0], x[1], w, g, pp)
                    release(x_prod)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    if n.HAS_SCALE:
                        acquire(r_cons)
                        for g in range_(n.GROUPS):
                            acquire(x_cons)
                            row_fn(x[0], x[1], r[0], r[1], s[0], s[1], h, w, g, pp, rtp)
                            release(x_prod)
                        release(r_prod)
                    elif n.HAS_R:
                        for g in range_(n.GROUPS):
                            acquire(x_cons)
                            acquire(r_cons)
                            row_fn(x[0], x[1], r[0], r[1], h, w, g, pp)
                            release(r_prod)
                            release(x_prod)
                    else:
                        for g in range_(n.GROUPS):
                            acquire(x_cons)
                            row_fn(x[0], x[1], w, g, pp)
                            release(x_prod)

        @mem(ct)
        def _(block):
            chains = [Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x])]
            if n.HAS_SCALE:
                chains.append(Chain(DMAChannelDir.S2MM, CT_S2MM_R, [
                    Bd(r[0], r_prod, r_mid), Bd(s[0], r_mid, r_cons),
                    Bd(r[1], r_prod, r_mid), Bd(s[1], r_mid, r_cons),
                ]))
            elif n.HAS_R:
                chains.append(Chain(DMAChannelDir.S2MM, CT_S2MM_R, [Bd(b, r_prod, r_cons) for b in r]))
            dma_chains(block, chains)

    def mem_tile(mt, c):
        cores = range(n.CORES)
        addr = 0
        chains = []

        tok_x = n.GROUPS * n.D
        slot_x = max(65536, ((n.CORES * tok_x * 2 + 65535) // 65536) * 65536)
        x = [buffer(mt, vector(n.CORES * tok_x, bfloat16), name=f"rx_mt_x{i}_{c}",
                    address=addr + i * (slot_x + 192)) for i in range(SLOTS)]
        addr += SLOTS * (slot_x + 192)
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                            [Bd(b, x_free[k], x_full[k], offset=k * tok_x, length=tok_x)
                             for b in x for k in cores]))
        for k in cores:
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X + k,
                                [Bd(b, x_full[k], x_free[k], offset=k * tok_x, length=tok_x) for b in x]))

        if n.HAS_R:
            r_elem = r_words if r_mx else n.D
            tok_r = r_elem if n.HAS_SCALE else n.GROUPS * r_elem
            r_elem_bytes = 4 if r_mx else 2
            slot_r = max(65536, ((n.CORES * tok_r * r_elem_bytes + 65535) // 65536) * 65536)
            r_mt_ty = vector(n.CORES * tok_r, np.int32) if r_mx else vector(n.CORES * tok_r, bfloat16)
            r = [buffer(mt, r_mt_ty, name=f"rx_mt_r{i}_{c}",
                        address=addr + i * (slot_r + 192)) for i in range(SLOTS)]
            addr += SLOTS * (slot_r + 192)
            r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_R,
                                [Bd(b, r_free[k], r_full[k], offset=k * tok_r, length=tok_r)
                                 for b in r for k in cores]))
            if n.HAS_SCALE:
                slot_s = 4096
                s = [buffer(mt, vector(n.CORES * n.GROUPS, np.int32), name=f"rx_mt_s{i}_{c}",
                            address=addr + i * (slot_s + 192)) for i in range(SLOTS)]
                addr += SLOTS * (slot_s + 192)
                s_free, s_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
                chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_S,
                                    [Bd(b, s_free[k], s_full[k], offset=k * n.GROUPS, length=n.GROUPS)
                                     for b in s for k in cores]))
                for k in cores:
                    chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_R + k, [
                        bd for i in range(SLOTS) for bd in (
                            Bd(r[i], r_full[k], r_free[k], offset=k * tok_r, length=tok_r),
                            Bd(s[i], s_full[k], s_free[k], offset=k * n.GROUPS, length=n.GROUPS),
                        )
                    ]))
            else:
                for k in cores:
                    chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_R + k,
                                        [Bd(b, r_full[k], r_free[k], offset=k * tok_r, length=tok_r) for b in r]))

        tok_out = n.GROUPS * out_words
        slot_out = max(65536, ((n.CORES * tok_out * 4 + 65535) // 65536) * 65536)
        out = [buffer(mt, vector(n.CORES * tok_out, np.int32), name=f"rx_mt_out{i}_{c}",
                      address=addr + i * (slot_out + 192)) for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out_mid = [lock(mt, init=0) for _ in cores] if n.WRITE_H else None

        if n.WRITE_H:
            if n.GROUPS == 1:
                chains += [
                    Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                          [Bd(b, out_full[k], out_mid[k], offset=k * tok_out + h_words, length=y_words)
                           for b in out for k in cores]),
                    Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H,
                          [Bd(b, out_mid[k], out_free[k], offset=k * tok_out, length=h_words)
                           for b in out for k in cores]),
                ]
            else:
                chains += [
                    Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                          [Bd(b, out_full[k], out_mid[k], offset=k * tok_out + h_words,
                              length=n.GROUPS * y_words, sizes=(n.GROUPS, y_words), strides=(out_words, 1))
                           for b in out for k in cores]),
                    Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H,
                          [Bd(b, out_mid[k], out_free[k], offset=k * tok_out,
                              length=n.GROUPS * h_words, sizes=(n.GROUPS, h_words), strides=(out_words, 1))
                           for b in out for k in cores]),
                ]
        else:
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y,
                                [Bd(b, out_full[k], out_free[k], offset=k * tok_out, length=tok_out)
                                 for b in out for k in cores]))
        for k in cores:
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[k],
                                [Bd(b, out_free[k], out_full[k], offset=k * tok_out, length=tok_out) for b in out]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        if r_mx:
            init_fn = external_func("rms_add_mxint8_init", inputs=[pp_ty, id_ty], link_with="rms_add_mxint8.o")
        else:
            init_fn = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add_mxint8.o")

        if n.HAS_SCALE:
            fn_name = "rms_add_mxint8_scaled_rmx_row" if r_mx else "rms_add_mxint8_scaled_row"
            row_fn = external_func(fn_name,
                                   inputs=[row_ty, row_ty, r_ty, r_ty, s_ty, s_ty, row_ty, w_ty, np.int32, pp_ty, rtp_ty],
                                   link_with="rms_add_mxint8.o")
        elif n.HAS_R:
            fn_name = "rms_add_mxint8_rmx_row" if r_mx else "rms_add_mxint8_row"
            row_fn = external_func(fn_name,
                                   inputs=[row_ty, row_ty, r_ty, r_ty, row_ty, w_ty, np.int32, pp_ty],
                                   link_with="rms_add_mxint8.o")
        else:
            row_fn = external_func("rms_add_mxint8_norm_only_row",
                                   inputs=[row_ty, row_ty, w_ty, np.int32, pp_ty],
                                   link_with="rms_add_mxint8.o")
        take_w = external_func("rms_add_mxint8_take_w", inputs=[row_ty, row_ty, w_ty, np.int32, pp_ty],
                               link_with="rms_add_mxint8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, row_fn, take_w, init_fn)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            if n.HAS_R:
                dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            if n.HAS_SCALE:
                dma_flow(shims[c], n.SHIM_MM2S_S, mems[c], MT_S2MM_S)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                if n.HAS_R:
                    dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT[k])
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
            shim_dma_allocation(f"rx_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            if n.HAS_R:
                shim_dma_allocation(f"rx_shim_r_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_R)
            shim_dma_allocation(f"rx_shim_out_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_Y)
            if n.WRITE_H:
                shim_dma_allocation(f"rx_shim_out_h_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_H)

        r_seq_ty = vector(L * r_words, np.int32) if r_mx else vector(L * n.D, bfloat16)

        @runtime_sequence(vector(L * n.D, bfloat16), r_seq_ty, vector(n.D, bfloat16),
                          vector(L * y_words, np.int32), vector(L * n.D, bfloat16))
        def sequence(x, r, w, y, h):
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
                r_at = first * r_words if r_mx else at
                r_step = r_words if r_mx else n.D
                y_at = first * y_words
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"rx_shim_x_{c}", bd_id=n.SHIM_BD_W, mem=w,
                                  sizes=[1, 1, n.CORES + pad, n.D], strides=[0, 0, 0, 1])
                if pad:
                    if n.HAS_R:
                        npu_dma_memcpy_nd(metadata=f"rx_shim_r_{c}", bd_id=n.SHIM_BD_R_PAD, mem=r, offsets=[0, 0, 0, r_at],
                                          sizes=[1, 1, pad, r_step], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"rx_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y_PAD, mem=y,
                                      offsets=[0, 0, 0, y_at], sizes=[1, 1, pad, y_words], strides=[0, 0, 0, 1])
                    if n.WRITE_H:
                        npu_dma_memcpy_nd(metadata=f"rx_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H_PAD, mem=h,
                                          offsets=[0, 0, 0, at], sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"rx_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=x, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                if n.HAS_R:
                    npu_dma_memcpy_nd(metadata=f"rx_shim_r_{c}", bd_id=n.SHIM_BD_R, mem=r, offsets=[0, 0, 0, r_at],
                                      sizes=[1, count, 1, r_step], strides=[0, r_step, 0, 1])
                npu_dma_memcpy_nd(metadata=f"rx_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y, mem=y, offsets=[0, 0, 0, y_at],
                                  sizes=[1, 1, count, y_words], strides=[0, 0, y_words, 1], issue_token=True)
                if n.WRITE_H:
                    npu_dma_memcpy_nd(metadata=f"rx_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H, mem=h, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, count, n.D], strides=[0, 0, n.D, 1], issue_token=True)
            for c in range(n.COLS):
                if counts[c]:
                    npu_dma_wait(f"rx_shim_out_y_{c}")
                    if n.WRITE_H:
                        npu_dma_wait(f"rx_shim_out_h_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_add/config.toml")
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
