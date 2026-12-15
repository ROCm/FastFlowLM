#
# rms_gated/iron/rms_gated_q8_1_design.py -- the gated norm with Q8_1 x, z and y on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_gated_q8_1 design. It is the only place of the numbers.

  python3 rms_gated_q8_1_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_gated_q8_1_design.py [--config PATH] --header PATH   write rms_gated_q8_1_params.hpp

For each head of each row: y = rmsnorm_HEAD(x) w silu(z). x, z and y are Q8_1:
288 B per 256 values ([256 int8][8 bf16 d][8 bf16 s]). w (ssm_norm) is bf16.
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

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "HEAD": (int, "Values in a head."),
    "HEADS": (int, "Heads in a row of x, z and y."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_CHUNK_LEN = 2048
FIRST_ROW = 2
SLOTS = 4

CT_S2MM_XZ, CT_S2MM_W = 0, 1


def make_numbers(config):
    n = Numbers("rms_gated_q8_1", "rms_gated/iron/rms_gated_q8_1_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "rms_gated_q8_1", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG)
    if n.HEAD % 64 or not 64 <= n.HEAD <= MAX_CHUNK_LEN or n.HEADS < 1:
        sys.exit(f"rms_gated_q8_1: HEAD {n.HEAD} x HEADS {n.HEADS} is not supported")
    heads = [h for h in range(1, n.HEADS + 1)
             if n.HEADS % h == 0 and h * n.HEAD <= MAX_CHUNK_LEN and h * n.HEAD % 256 == 0]
    if not heads:
        sys.exit(f"rms_gated_q8_1: HEAD {n.HEAD} x HEADS {n.HEADS}: no chunk of whole heads is a multiple of 256")
    chunk_heads = max(heads)
    chunk_len = chunk_heads * n.HEAD
    chunk_bytes = chunk_len // 256 * 288
    n.add("CHUNK_HEADS", chunk_heads, "Heads in a chunk (the most that divide HEADS and fit in L1).")
    n.add("CHUNK_LEN", chunk_len, "Values in a chunk.")
    n.add("CHUNK_BYTES", chunk_bytes, "Bytes of a Q8_1 chunk (x, z, y): CHUNK_LEN / 256 groups of 288 B.")
    n.add("CHUNK_WORDS", chunk_bytes // 4, "32-bit words of a Q8_1 chunk.")
    n.add("CHUNKS_PER_ROW", n.HEADS // chunk_heads, "Chunks in a row.")
    n.add("RTP_IDX_CHUNK_COUNT", 0, "Index in the RTP buffer: the chunks of the core in this launch (pad chunks too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rgq8_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_Z", 1, "Index in the ping-pong buffer: the slot of the next z.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of x (AXI 0).")
    n.add("SHIM_MM2S_Z", 1, "Shim MM2S channel of z (AXI 0).")
    n.add("SHIM_MM2S_W", 2, "Shim MM2S channel of w (AXI 1).")
    n.add("SHIM_S2MM_Y", 1, "Shim S2MM channel of y (AXI 1).")
    n.add("SHIM_BD_W", 16, "Shim BD of w (on SHIM_MM2S_W).")
    n.add("SHIM_BD_X", 1, "Shim BD of the x chunks (on SHIM_MM2S_X).")
    n.add("SHIM_BD_Z", 2, "Shim BD of the z chunks (on SHIM_MM2S_Z).")
    n.add("SHIM_BD_Y", 17, "Shim BD of the y chunks (on SHIM_S2MM_Y, bank 1).")
    n.add("SHIM_BD_X_PAD", 4, "Shim BD of the x pad chunks (on SHIM_MM2S_X).")
    n.add("SHIM_BD_Z_PAD", 5, "Shim BD of the z pad chunks (on SHIM_MM2S_Z).")
    n.add("SHIM_BD_Y_PAD", 18, "Shim BD of the y of the pad chunks (on SHIM_S2MM_Y, bank 1).")
    return n


def design(n):
    q8_ty = vector(n.CHUNK_WORDS, np.int32)
    f_ty = vector(n.CHUNK_LEN, np.float32)
    b_ty = vector(n.CHUNK_LEN, bfloat16)
    w_ty = vector(n.HEAD, bfloat16)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    MT_S2MM_X, MT_S2MM_Z = 0, 1
    MT_S2MM_Y = (2, 3, 6, 7)
    MT_MM2S_XZ, MT_MM2S_Y = 0, 9
    q8_stride = (n.CHUNK_BYTES + 127) & ~127

    def core_tile(ct, c, k, chunk_fn, take_w, init_fn):
        tag = f"{c}_{k}"
        b0 = 4096
        x = [buffer(ct, q8_ty, name=f"rgq8_x{i}_{tag}", address=b0 + i * q8_stride) for i in range(2)]
        xf = buffer(ct, f_ty, name=f"rgq8_xf_{tag}", address=32768)
        zh = buffer(ct, f_ty, name=f"rgq8_zh_{tag}", address=65536)
        wb = buffer(ct, b_ty, name=f"rgq8_wb_{tag}", address=98304)
        z_base = 98304 + ((2 * n.CHUNK_LEN + 127) & ~127)
        z = [buffer(ct, q8_ty, name=f"rgq8_z{i}_{tag}", address=z_base + i * q8_stride) for i in range(2)]
        w_base = b0 + 2 * q8_stride
        w_in = buffer(ct, w_ty, name=f"rgq8_w_in_{tag}", address=w_base)
        rtp_base = w_base + ((2 * n.HEAD + 127) & ~127)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), address=rtp_base)
        pp = buffer(ct, pp_ty, name=f"rgq8_pp_{tag}", address=rtp_base + 128)

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        z_prod, z_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)

        @core(ct, stack_size=4096)
        def _():
            init_fn(pp, n.PP_LEN)
            for _ in range_(sys.maxsize):
                acquire(w_cons)
                take_w(w_in, wb)
                for _ in range_(rtp[n.RTP_IDX_CHUNK_COUNT]):
                    acquire(x_cons)
                    acquire(z_cons)
                    chunk_fn(x[0], x[1], z[0], z[1], wb, xf, zh, pp)
                    release(z_prod)
                    release(x_prod)
                release(w_prod)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_XZ,
                      [bd for i in range(2) for bd in (Bd(x[i], x_prod, x_cons), Bd(z[i], z_prod, z_cons))]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w_in, w_prod, w_cons)]),
            ])

    def mem_tile(mt, c):
        cores = range(n.CORES)
        mt_ty = vector(n.CORES * n.CHUNK_WORDS, np.int32)
        x = [buffer(mt, mt_ty, name=f"rgq8_mt_x{i}_{c}",
                    address=i * 131072 + i * 192) for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        z = [buffer(mt, mt_ty, name=f"rgq8_mt_z{i}_{c}",
                    address=(SLOTS + i) * 131072 + (SLOTS + i) * 192) for i in range(SLOTS)]
        z_free, z_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        y = [buffer(mt, mt_ty, name=f"rgq8_mt_y{i}_{c}",
                    address=(2 * SLOTS + i) * 131072 + (2 * SLOTS + i) * 192) for i in range(SLOTS)]
        y_free, y_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]

        def chunk(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.CHUNK_WORDS, length=n.CHUNK_WORDS)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [chunk(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_Z, [chunk(b, k, z_free, z_full) for b in z for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [chunk(b, k, y_full, y_free) for b in y for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_XZ + k,
                      [bd for i in range(SLOTS) for bd in (chunk(x[i], k, x_full, x_free), chunk(z[i], k, z_full, z_free))]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k], [chunk(b, k, y_free, y_full) for b in y]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        chunk_fn = external_func("rms_gated_q8_1_chunk",
                                 inputs=[q8_ty] * 4 + [b_ty, f_ty, f_ty, pp_ty],
                                 link_with="rms_gated_q8_1.o")
        take_w = external_func("rms_gated_q8_1_take_w", inputs=[w_ty, b_ty], link_with="rms_gated_q8_1.o")
        init_fn = external_func("rms_gated_q8_1_init", inputs=[pp_ty, np.int32], link_with="rms_gated_q8_1.o")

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
                core_tile(cores[c][k], c, k, chunk_fn, take_w, init_fn)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_Z, mems[c], MT_S2MM_Z)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_XZ + k, cores[c][k], CT_S2MM_XZ)
                dma_flow(shims[c], n.SHIM_MM2S_W, cores[c][k], CT_S2MM_W)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y[k])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write rms_gated_q8_1_params.hpp to PATH, not the design")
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
