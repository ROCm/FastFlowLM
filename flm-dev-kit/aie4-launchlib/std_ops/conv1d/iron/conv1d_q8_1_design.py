#
# conv1d/iron/conv1d_q8_1_design.py -- causal depthwise conv1d (+ SiLU) on the 12 cores of npu3,
# Q8_1 x in, Q8_1 y out.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The conv1d_q8_1 design. It is the only place of the numbers.

  python3 conv1d_q8_1_design.py [--config PATH]                 print the design (MLIR)
  python3 conv1d_q8_1_design.py [--config PATH] --header PATH   write conv1d_q8_1_params.hpp

y[t][c] = act(sum_k w[k][c] xs[t + k][c]), xs = [state (STATE_ROWS rows); x]. w, state bf16.
x and y are Q8_1 (288 B / 256 values = 72 int32 words). Each core handles a multiple of 256 channels.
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
    "D": (int, "Channels of the conv (q | k | v): D / 256 Q8_1 groups in a row of x and y."),
    "TAPS": (int, "Taps of the conv: rows of w."),
    "ACTIVATION": (str, "Function after the conv: \"silu\" or \"none\" (y = the sum)."),
}
OPTIONAL_CONFIG = {
    "DILATION": (int, 1, "Tap spacing (dilation) of the conv in tokens (1 = contiguous)."),
}

ACTIVATIONS = ("none", "silu")

FIRST_ROW = 2
MT_SLOTS = 4
Q8_GRP = 256
Q8_GRP_BYTES = 288
CH_UNIT = 256

CT_S2MM_HDR = 0
CT_S2MM_X = 1
LOCK_X_PROD, LOCK_X_CONS, LOCK_H_PROD, LOCK_H_CONS = range(4)


def make_numbers(config):
    n = Numbers("conv1d_q8_1", "conv1d/iron/conv1d_q8_1_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "conv1d_q8_1", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG, optional=OPTIONAL_CONFIG)
    assert n.TAPS >= 2, f"TAPS {n.TAPS} must be >= 2"
    assert n.DILATION >= 1, f"DILATION {n.DILATION} must be >= 1"
    assert n.ACTIVATION in ACTIVATIONS, f"ACTIVATION {n.ACTIVATION!r} is not one of {ACTIVATIONS}"
    n.add("ACT_NONE", ACTIVATIONS.index("none"), "ACT: y is the conv sum, quantized to Q8_1.")
    n.add("ACT_SILU", ACTIVATIONS.index("silu"), "ACT: y = silu(the conv sum), quantized to Q8_1.")
    n.add("ACT", ACTIVATIONS.index(n.ACTIVATION), "The function after the conv (ACT_NONE or ACT_SILU), from ACTIVATION.")
    n.add("STATE_ROWS", (n.TAPS - 1) * n.DILATION, "Rows of the state: (TAPS - 1) * DILATION.")
    n.add("VEC", 32, "bf16 in a kernel step.")
    n.add("RING", 8, "x row slots (Q8_1) of the input ring of a core.")
    n.add("STEP_ROWS", 4, "Rows of a kernel step: rows of the fp32 work buffers.")
    xb_need = n.STATE_ROWS + n.STEP_ROWS
    xb_rows = ((xb_need + n.RING - 1) // n.RING) * n.RING
    n.add("XB", xb_rows, "bf16 rows of the kernel's own ring (multiple of RING, >= STATE_ROWS + STEP_ROWS).")
    n.add("XB_OFF", (4 - n.STATE_ROWS % 4) & 3, "Slot offset in xb so x(STATE_ROWS + 4j) starts on a 4-row boundary.")
    assert n.XB >= n.STATE_ROWS + n.STEP_ROWS
    assert n.XB % n.RING == 0 and n.RING >= n.STEP_ROWS
    assert 2 + n.RING <= 16
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.CORES == 4
    if n.D % (CH_UNIT * n.CORES):
        sys.exit(f"conv1d_q8_1: D {n.D} must be a multiple of {CH_UNIT * n.CORES} (256-channel bands on 4 cores)")
    units = n.D // (CH_UNIT * n.CORES)
    width = tuple(CH_UNIT * (units // n.COLS + (c < units % n.COLS)) for c in range(n.COLS))
    base = tuple(n.CORES * sum(width[:c]) for c in range(n.COLS))
    n.add("COL_WIDTH", width, "Channels of a core of column c (a multiple of 256).")
    n.add("COL_BASE", base, "First channel of column c.")
    n.add("W_MIN", min(width), "Fewest channels of a core.")
    n.add("W_MAX", max(width), "Most channels of a core: the row stride of the ring.")
    n.add("Q8_GRP_BYTES", Q8_GRP_BYTES, "Bytes of a 256-value Q8_1 group (288 B).")
    n.add("Y_ROW_BYTES", n.D // Q8_GRP * Q8_GRP_BYTES, "Bytes of a y row (D / 256 Q8_1 groups of 288 B).")
    n.add("X_ROW_BYTES", n.D // Q8_GRP * Q8_GRP_BYTES, "Bytes of an x row (D / 256 Q8_1 groups of 288 B).")
    xs_max = max(width) // Q8_GRP * Q8_GRP_BYTES
    n.add("XS_MAX", xs_max, "Bytes of the largest x slot (an x band of a core, 32 B aligned).")
    n.add("RING_BYTES", ((n.RING * xs_max + 63) // 64) * 64, "Bytes of the L1 x ring buffer.")
    banks = (
        ("Bank 0 (s + st + rtp + pp)", n.STEP_ROWS * n.W_MAX * 4 + n.STATE_ROWS * n.W_MAX * 2 + 64, 32768),
        ("Bank 1 (xb)", n.XB * n.W_MAX * 2, 32768),
        ("Bank 2 (ring + w)", n.RING_BYTES + n.TAPS * n.W_MAX * 2, 32768),
        ("Bank 3 (d + stack)", n.STEP_ROWS * n.W_MAX * 4 + 2048, 32768),
    )
    for bname, used, cap in banks:
        if used > cap:
            sys.exit(f"conv1d_q8_1: {bname} needs {used} B > {cap} B (D={n.D}, TAPS={n.TAPS}, DILATION={n.DILATION}, XB={n.XB})")
    col_y_words = tuple(w // Q8_GRP * Q8_GRP_BYTES // 4 for w in width)
    n.add("COL_Y_WORDS", col_y_words,
          "32-bit words of an x/y band of a core of column c (72 * W / 256), or one state piece.")
    n.add("Y_UNIT_MAX", max(col_y_words) * 4, "Bytes of the largest x/y unit (mem tile slot).")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the x rows processed in this launch.")
    n.add("RTP_IDX_VALID", 1, "Index in the RTP buffer: valid token count (state_out captured at row valid).")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "cq8_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("PP_IDX_RING", 0, "Index in the ping-pong buffer: the x ring slot of the next x row.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of the x rows (AXI-MM Intf 0, 4 U words a row).")
    n.add("SHIM_MM2S_HDR", 1, "Shim MM2S channel of w and state_in (AXI-MM Intf 0, 4 W bf16 a row).")
    n.add("SHIM_S2MM_Y", 1, "Shim S2MM channel of y and state_out (AXI-MM Intf 1, 4 U words a row).")
    n.add("PKT_HDR", (8, 9, 10, 11), "Packet id of w and state_in of core k (mem MM2S to core S2MM CT_S2MM_HDR).")
    n.add("SHIM_BD_X", 0, "Shim BD of the x rows, on SHIM_MM2S_X (AXI-MM Intf 0).")
    n.add("SHIM_BD_W", 1, "Shim BD of w, on SHIM_MM2S_HDR (AXI-MM Intf 0).")
    n.add("SHIM_BD_STATE_IN", 2, "Shim BD of state_in, on SHIM_MM2S_HDR (AXI-MM Intf 0).")
    n.add("SHIM_BD_Y", 16, "Shim BD of the y rows, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    n.add("SHIM_BD_STATE_OUT", 17, "Shim BD of state_out, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    return n


def design(n):
    ring_ty = vector(n.RING_BYTES, np.int8)
    xb_ty = vector(n.XB * n.W_MAX, bfloat16)
    w_ty = vector(n.TAPS * n.W_MAX, bfloat16)
    st_ty = vector(n.STATE_ROWS * n.W_MAX, bfloat16)
    unit_ty = vector(n.Y_UNIT_MAX // 4, np.int32)
    work_ty = vector(n.STEP_ROWS * n.W_MAX, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    MT_S2MM_X = 0
    MT_S2MM_HDR = 1
    MT_MM2S_X = (0, 1, 2, 3)
    MT_S2MM_Y = (2, 3, 6, 7)
    MT_MM2S_Y = 4
    MT_MM2S_HDR = 5

    def core_tile(ct, c, k, conv1d_core, zero_int32):
        tag = f"{c}_{k}"
        width = n.COL_WIDTH[c]
        xs = width // Q8_GRP * Q8_GRP_BYTES
        s = buffer(ct, work_ty, name=f"cq8_s_{tag}", mem_bank=0)
        st = buffer(ct, st_ty, name=f"cq8_st_{tag}", mem_bank=0)
        xb = buffer(ct, xb_ty, name=f"cq8_xb_{tag}", mem_bank=1)
        ring = buffer(ct, ring_ty, name=f"cq8_ring_{tag}", mem_bank=2)
        w = buffer(ct, w_ty, name=f"cq8_w_{tag}", mem_bank=2)
        d = buffer(ct, work_ty, name=f"cq8_d_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"cq8_pp_{tag}", mem_bank=0)

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=n.RING)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        h_prod = lock(ct, lock_id=LOCK_H_PROD, init=2)
        h_cons = lock(ct, lock_id=LOCK_H_CONS, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                conv1d_core(ring, xb, w, st, s, d, rtp, pp, constant(width),
                            *[constant(CORE_LOCK_BASE + i) for i in (LOCK_X_PROD, LOCK_X_CONS, LOCK_H_PROD,
                                                                     LOCK_H_CONS)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_HDR,
                      [Bd(w, h_prod, h_cons, length=n.TAPS * width),
                       Bd(st, h_prod, h_cons, length=n.STATE_ROWS * width)]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_X,
                      [Bd(ring, x_prod, x_cons, offset=i * xs, length=xs) for i in range(n.RING)]),
            ])

    def mem_tile(mt, c):
        width = n.COL_WIDTH[c]
        u_words = n.COL_Y_WORDS[c]
        cores = range(n.CORES)
        mt_step = 131264
        mt_sub = 4160
        mt_x = [[buffer(mt, unit_ty, name=f"cq8_mt_x{k}_{i}_{c}", address=i * mt_step + k * mt_sub)
                 for i in range(MT_SLOTS)] for k in cores]
        mt_y = [[buffer(mt, unit_ty, name=f"cq8_mt_y{k}_{i}_{c}", address=(MT_SLOTS + i) * mt_step + k * mt_sub)
                 for i in range(MT_SLOTS)] for k in cores]
        mt_w = [buffer(mt, vector(n.TAPS * width, bfloat16), name=f"cq8_mt_w{k}_{c}",
                       address=(2 * MT_SLOTS + k) * mt_step) for k in cores]
        mt_st = [buffer(mt, vector(n.STATE_ROWS * width, bfloat16), name=f"cq8_mt_st{k}_{c}",
                        address=(2 * MT_SLOTS + n.CORES + k) * mt_step) for k in cores]
        w_free = [lock(mt, init=1) for _ in cores]
        w_full = [lock(mt, init=0) for _ in cores]
        st_free = [lock(mt, init=1) for _ in cores]
        st_full = [lock(mt, init=0) for _ in cores]
        x_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        x_full = [lock(mt, init=0) for _ in cores]
        y_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        y_full = [lock(mt, init=0) for _ in cores]

        hdr_s2mm = ([Bd(mt_w[k], w_free[k], w_full[k], length=n.TAPS * width) for k in cores]
                    + [Bd(mt_st[k], st_free[k], st_full[k], length=n.STATE_ROWS * width) for k in cores])
        hdr_mm2s = ([Bd(mt_w[k], w_full[k], w_free[k], length=n.TAPS * width,
                        sizes=(width // n.VEC, n.TAPS, n.VEC), strides=(n.VEC, width, 1),
                        packet=(0, n.PKT_HDR[k])) for k in cores]
                    + [Bd(mt_st[k], st_full[k], st_free[k], length=n.STATE_ROWS * width,
                          packet=(0, n.PKT_HDR[k])) for k in cores])

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(mt_x[k][i], x_free[k], x_full[k], length=u_words) for i in range(MT_SLOTS) for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_HDR, hdr_s2mm),
            Chain(DMAChannelDir.MM2S, MT_MM2S_HDR, hdr_mm2s),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                  [Bd(mt_y[k][i], y_full[k], y_free[k], length=u_words) for i in range(MT_SLOTS) for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X[k],
                      [Bd(mt_x[k][i], x_full[k], x_free[k], length=u_words) for i in range(MT_SLOTS)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k],
                      [Bd(mt_y[k][i], y_free[k], y_full[k], length=u_words) for i in range(MT_SLOTS)]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        conv1d_core = external_func(
            "conv1d_q8_1_core",
            inputs=[ring_ty, xb_ty, w_ty, st_ty, work_ty, work_ty, rtp_ty, pp_ty] + [np.int32] * 5,
            link_with="conv1d_q8_1.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="conv1d_q8_1.o")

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
                core_tile(cores[c][k], c, k, conv1d_core, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_HDR, mems[c], MT_S2MM_HDR)
            for k in range(n.CORES):
                packetflow(n.PKT_HDR[k], mems[c], WireBundle.DMA, MT_MM2S_HDR,
                           [{"dest": cores[c][k], "port": WireBundle.DMA, "channel": CT_S2MM_HDR}])
                dma_flow(mems[c], MT_MM2S_X[k], cores[c][k], CT_S2MM_X)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y[k])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write conv1d_q8_1_params.hpp to PATH, not the design")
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
