#
# vec_dot_proj/mxint8/iron/vec_dot_proj_mxint8_design.py -- y = act(x W), x MX36, small N, over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The vec_dot_proj_mxint8 design. It is the only place of the numbers.

  python3 vec_dot_proj_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 vec_dot_proj_mxint8_design.py [--config PATH] --header PATH   write vec_dot_proj_mxint8_params.hpp

For each row t and output n < N: d = dot(x[t], W[n]) in fp32 (lane order: see the kernel), y[t][n] = bf16(act(d)).
x [L] rows of K / 32 MX36 units (36 B each, rows packed), W [N][K] bf16, out [L][N] int32: each word is the bf16 bits of y << 16 (a 4 B word a value: the
DMA unit, and the sw word of moe_combine). act is an RTP code (common/act_codes.py): none, GELU, silu, sigmoid.

COLS columns, CORES cores each. The rows are split as in rms_add (groups of CORES rows over the columns; in a
column, core k takes rows k, k + CORES, ...; the pad rows come first and are copies of row `first`).

  DDR x --shim MM2S 0--> mem S2MM 0 (a slot a core) --> mem MM2S k --> core k S2MM 0 (x, 2 slots)
  DDR W --shim MM2S 1 (CORES times)--> mem S2MM 1 (a part a core) --> mem MM2S CORES+k --> core k S2MM 1 (W)
  core k output stream (N words a row) --> mem S2MM 2+k --> mem MM2S 2*CORES (each core in turn) --> shim S2MM 0

Locks: core x prod (init 2) / cons; core W prod (init 1) / cons (taken once a launch). Mem tile: free / full a core.
Ping-pong: PP_IDX_X (the kernel reads and flips it).
The kernel dequantizes the x row into xb [K] bf16 with an identity MX MMAC (exact: int8 times a power of 2
is a bf16), then runs the dot of vec_dot_proj/bf16 (the same lane order).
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
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from act_codes import add_act_codes  # common/act_codes.py: the codes of act
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

CONFIG = {
    "K": (int, "Values in a row of x and of W (the dot length)."),
    "N": (int, "Outputs of a row (rows of W)."),
}

L1_BYTES = 56 * 1024     # core buffers (x slots, W, xb, identity, pp, rtp); the stack (2 KiB) is apart
MT_BYTES = 448 * 1024    # mem tile buffers
FIRST_ROW = 2
SLOTS = 2

CT_S2MM_X, CT_S2MM_W = 0, 1


def make_numbers(config):
    n = Numbers("vec_dot_proj_mxint8", "vec_dot_proj/mxint8/iron/vec_dot_proj_mxint8_design.py")
    n.load_config(config, CONFIG)
    if n.K % 128 or n.K < 128:
        sys.exit(f"vec_dot_proj_mxint8: K {n.K} is not supported: K must be a multiple of 128 (a 144 B MX36 load)")
    n.add("X_ROW_BYTES", n.K // 32 * 36, "Bytes of x in a row (MX36).")
    n.add("X_ROW_WORDS", n.K // 32 * 9, "32-bit words of x in a row.")
    n.add("ID_BYTES", 32 * 132, "Bytes of the identity MX matrix of the dequantizing MMAC (32 units of 132 B).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    l1 = SLOTS * n.X_ROW_BYTES + 2 * n.N * n.K + 2 * n.K + n.ID_BYTES + 64
    mt = SLOTS * n.CORES * (n.X_ROW_BYTES + 4 * n.N) + n.CORES * 2 * n.N * n.K
    if n.N < 1 or l1 > L1_BYTES or mt > MT_BYTES:
        sys.exit(f"vec_dot_proj_mxint8: N {n.N} at K {n.K} is not supported: W must fit the L1 of a core "
                 f"({l1} of {L1_BYTES} B) and the mem tile ({mt} of {MT_BYTES} B). A larger N needs passes (open item)")
    add_act_codes(n, "RTP field act", sigmoid=True)
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_LEN", 1, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_IDX_ACT", 1, "Index in the RTP buffer: the activation code.")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "vdm_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of the x rows.")
    n.add("SHIM_MM2S_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel of the y rows.")
    n.add("SHIM_BD_X", 0, "Shim BD of the x rows (on SHIM_MM2S_X).")
    n.add("SHIM_BD_X_PAD", 1, "Shim BD of the pad rows: x row `first` again (on SHIM_MM2S_X).")
    n.add("SHIM_BD_W", 2, "Shim BD of W, CORES times (on SHIM_MM2S_W).")
    n.add("SHIM_BD_OUT", 3, "Shim BD of the y rows (on SHIM_S2MM_OUT).")
    n.add("SHIM_BD_OUT_PAD", 4, "Shim BD of the y of the pad rows, to the place of row `first` (on SHIM_S2MM_OUT).")
    return n


def design(n):
    x_ty = vector(n.X_ROW_WORDS, np.int32)
    xb_ty = vector(n.K, bfloat16)
    id_ty = vector(n.ID_BYTES // 4, np.int32)
    w_ty = vector(n.N * n.K, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    MT_S2MM_X, MT_S2MM_W, MT_S2MM_OUT = 0, 1, 2
    MT_MM2S_X, MT_MM2S_W, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES

    def core_tile(ct, c, k, row_fn, init_fn):
        tag = f"{c}_{k}"
        x = [buffer(ct, x_ty, name=f"vdm_x{i}_{tag}", mem_bank=1 + i) for i in range(2)]
        w = buffer(ct, w_ty, name=f"vdm_w_{tag}", mem_bank=3)
        xb = buffer(ct, xb_ty, name=f"vdm_xb_{tag}")
        ident = buffer(ct, id_ty, name=f"vdm_id_{tag}")
        pp = buffer(ct, pp_ty, name=f"vdm_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            init_fn(pp, ident)
            for _ in range_(sys.maxsize):
                acquire(w_cons)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    acquire(x_cons)
                    row_fn(x[0], x[1], xb, w, rtp, pp)
                    release(x_prod)
                release(w_prod)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w, w_prod, w_cons)]),
            ])

    def mem_tile(mt, c):
        cores = range(n.CORES)
        x = [buffer(mt, vector(n.CORES * n.X_ROW_WORDS, np.int32), name=f"vdm_mt_x{i}_{c}") for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        w = buffer(mt, vector(n.CORES * n.N * n.K, bfloat16), name=f"vdm_mt_w_{c}")
        w_free, w_full = [lock(mt, init=1) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * n.N, np.int32), name=f"vdm_mt_out{i}_{c}") for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]

        def x_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.X_ROW_WORDS, length=n.X_ROW_WORDS)

        def w_part(k, acq, rel):
            return Bd(w, acq[k], rel[k], offset=k * n.N * n.K, length=n.N * n.K)

        def out_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.N, length=n.N)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [x_part(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_W, [w_part(k, w_free, w_full) for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [out_part(b, k, out_full, out_free) for b in out for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [x_part(b, k, x_full, x_free) for b in x]),
                Chain(DMAChannelDir.MM2S, MT_MM2S_W + k, [w_part(k, w_full, w_free)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT + k, [out_part(b, k, out_free, out_full) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        row_fn = external_func("vec_dot_proj_mxint8_row", inputs=[x_ty, x_ty, xb_ty, w_ty, rtp_ty, pp_ty],
                               link_with="vec_dot_proj_mxint8.o")
        init_fn = external_func("vec_dot_proj_mxint8_init", inputs=[pp_ty, id_ty], link_with="vec_dot_proj_mxint8.o")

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
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, row_fn, init_fn)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_W, mems[c], MT_S2MM_W)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_W + k, cores[c][k], CT_S2MM_W)
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_OUT + k)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        # The host makes the sequence (host/vec_dot_proj_mxint8_seq.hpp). aiebu-asm needs one: an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help="write vec_dot_proj_mxint8_params.hpp to PATH, not the design")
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
