#
# rms_gated/iron/rms_gated_mxint8_design.py -- the gated norm with MX33 x, z and y on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_gated_mxint8 design. It is the only place of the numbers.

  python3 rms_gated_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_gated_mxint8_design.py [--config PATH] --header PATH   write rms_gated_mxint8_params.hpp
  python3 rms_gated_mxint8_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the
                                                                     trace units of column 0 and a sequence of one
                                                                     call of TRACE_L rows (a copy of host/rms_gated_mxint8_seq.hpp)

The config (default rms_gated/config.toml) has the model numbers: HEAD, HEADS, EPS.

For each head of each row: y = rmsnorm_HEAD(x) w silu(z), as rms_gated. x (o in the model), z and y are
MX33: a row is HEADS * HEAD / 32 blocks of 33 B ([E8M0][32 int8]). w (ssm_norm) is bf16.
The math is fp32 (kernel/rms_gated_mxint8.cc has the order of operations). A chunk is CHUNK_HEADS heads (CHUNK_LEN
values, CHUNK_BYTES bytes); a row is CHUNKS_PER_ROW chunks. The chunks of all rows are in a line.

COLS columns, CORES cores each. Per column (y streams directly out of Core MS0 -> MemTile S2MM):

  DDR x    --shim MM2S 0 (AXI 0)--> mem S2MM 0: x chunks core by core
  DDR z    --shim MM2S 1 (AXI 0)--> mem S2MM 1: z chunks core by core
                                    mem MM2S k --> core k S2MM 0 (x chunk, z chunk, in turn)
  DDR w    --shim MM2S 2 (AXI 1)--> core k S2MM 1, all cores of the column at once (a broadcast): HEAD bf16
  core k MS0 stream --> mem S2MM 2+k --> mem MM2S 9 (cores in turn) --> shim S2MM 1 (AXI 1)

The kernel streams y as MX33 on MS0 (put_ms_v32mxint8_ebs32 / vmov.conv.mxint8.fp32 ms). Locks, pads, RTP and
ping-pong are as rms_gated (PP: x and z).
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

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "HEAD": (int, "Values in a head."),
    "HEADS": (int, "Heads in a row of x, z and y."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_CHUNK_LEN = 2048  # most values in a chunk: L1 has x, z (2 slots MX33), w, xb, zb, and the identity
FIRST_ROW = 2         # array row of the first core
SLOTS = 4             # mem tile slots for each core and stream

# Core DMA channels (y streams directly out of Core MS0 -> MemTile S2MM)
CT_S2MM_XZ, CT_S2MM_W = 0, 1


def make_numbers(config):
    n = Numbers("rms_gated_mxint8", "rms_gated/iron/rms_gated_mxint8_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "rms_gated_mxint8", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG)
    if n.HEAD % 64 or not 64 <= n.HEAD <= MAX_CHUNK_LEN or n.HEADS < 1:
        sys.exit(f"rms_gated_mxint8: HEAD {n.HEAD} x HEADS {n.HEADS} is not supported: HEAD must be a multiple "
                 f"of 64 (2 MX blocks a dequant) and at most {MAX_CHUNK_LEN} (a chunk must fit in L1)")
    # A chunk is a multiple of 128 values: 4 blocks = 132 B (one 1D vlda.pop dequant load).
    heads = [h for h in range(1, n.HEADS + 1)
             if n.HEADS % h == 0 and h * n.HEAD <= MAX_CHUNK_LEN and h * n.HEAD % 128 == 0]
    if not heads:
        sys.exit(f"rms_gated_mxint8: HEAD {n.HEAD} x HEADS {n.HEADS}: no chunk of whole heads is a multiple of 128")
    chunk_heads = max(heads)
    chunk_len = chunk_heads * n.HEAD
    chunk_bytes = chunk_len // 32 * 33
    n.add("CHUNK_HEADS", chunk_heads, "Heads in a chunk (the most that divide HEADS and fit in L1).")
    n.add("CHUNK_LEN", chunk_len, "Values in a chunk.")
    n.add("CHUNK_BYTES", chunk_bytes, "Bytes of an MX33 chunk (x, z, y): CHUNK_LEN / 32 blocks of 33 B.")
    n.add("CHUNK_WORDS", chunk_bytes // 4, "32-bit words of an MX33 chunk.")
    n.add("CHUNKS_PER_ROW", n.HEADS // chunk_heads, "Chunks in a row.")
    n.add("ID_BYTES", 4224, "Bytes of the identity matrix of the MX dequant (32 rows of 132 B).")
    n.add("RTP_IDX_CHUNK_COUNT", 0, "Index in the RTP buffer: the chunks of the core in this launch (pad chunks too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rgm_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_Z", 1, "Index in the ping-pong buffer: the slot of the next z.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # make trace
    n.add("TRACE_L", 64, "L of the traced call (host/trace_rms_gated_mxint8.cpp).")
    # Shim DMA: x, z read on AXI 0 (MM2S 0, 1); w and y use AXI 1 (MM2S 2, S2MM 1).
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of x (AXI 0).")
    n.add("SHIM_MM2S_Z", 1, "Shim MM2S channel of z (AXI 0).")
    n.add("SHIM_MM2S_W", 2, "Shim MM2S channel of w (AXI 1).")
    n.add("SHIM_S2MM_Y", 1, "Shim S2MM channel of y (AXI 1).")
    # Shim BDs of a column: MM2S 0, 1 and S2MM 0 use BDs 0..15, MM2S 2, 3 and S2MM 1 use BDs 16..31 (AIE4 spec S0512)
    n.add("SHIM_BD_W", 16, "Shim BD of w (on SHIM_MM2S_W).")
    n.add("SHIM_BD_X", 1, "Shim BD of the x chunks (on SHIM_MM2S_X).")
    n.add("SHIM_BD_Z", 2, "Shim BD of the z chunks (on SHIM_MM2S_Z).")
    n.add("SHIM_BD_Y", 17, "Shim BD of the y chunks (on SHIM_S2MM_Y, bank 1).")
    n.add("SHIM_BD_X_PAD", 4, "Shim BD of the x pad chunks (on SHIM_MM2S_X).")
    n.add("SHIM_BD_Z_PAD", 5, "Shim BD of the z pad chunks (on SHIM_MM2S_Z).")
    n.add("SHIM_BD_Y_PAD", 18, "Shim BD of the y of the pad chunks (on SHIM_S2MM_Y, bank 1).")
    return n


def design(n, trace_size=0):
    mx_ty = vector(n.CHUNK_WORDS, np.int32)
    b_ty = vector(n.CHUNK_LEN, bfloat16)
    id_ty = vector(n.ID_BYTES, np.int8)
    w_ty = vector(n.HEAD, bfloat16)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    MT_S2MM_X, MT_S2MM_Z = 0, 1
    MT_S2MM_Y = (2, 3, 6, 7)                    # MS0 stream of core k on 512-bit North ports
    MT_MM2S_XZ, MT_MM2S_Y = 0, 9               # MT_MM2S 9 connects directly to South 1 (SHIM_S2MM 1)
    mx_stride = (n.CHUNK_BYTES + 128 + 127) & ~127  # 128-B aligned stride + 128-B FIFO read-ahead guard

    def core_tile(ct, c, k, chunk_fn, take_w, init_fn):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        # Bank 0: stack [0..4096), x[0..1], ident, w_in, rtp, pp. Bank 1: xb. Bank 2: zb. Bank 3: wb, z[0..1].
        b0 = 4096
        x = [buffer(ct, mx_ty, name=f"rgm_x{i}_{tag}", address=b0 + i * mx_stride) for i in range(2)]
        xb = buffer(ct, b_ty, name=f"rgm_xb_{tag}", address=32768)
        zb = buffer(ct, b_ty, name=f"rgm_zb_{tag}", address=65536)
        wb = buffer(ct, b_ty, name=f"rgm_wb_{tag}", address=98304)
        z_base = 98304 + ((2 * n.CHUNK_LEN + 127) & ~127)
        z = [buffer(ct, mx_ty, name=f"rgm_z{i}_{tag}", address=z_base + i * mx_stride) for i in range(2)]
        id_base = b0 + 2 * mx_stride
        ident = buffer(ct, id_ty, name=f"rgm_id_{tag}", address=id_base)
        w_base = id_base + ((n.ID_BYTES + 127) & ~127)
        w_in = buffer(ct, w_ty, name=f"rgm_w_in_{tag}", address=w_base)
        rtp_base = w_base + ((2 * n.HEAD + 127) & ~127)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), address=rtp_base)
        pp = buffer(ct, pp_ty, name=f"rgm_pp_{tag}", address=rtp_base + 128)

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        z_prod, z_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)

        @core(ct, stack_size=4096)
        def _():
            init_fn(pp, n.PP_LEN, ident)   # one time: pp = 0 and stage E=126 MX identity
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(w_cons)
                take_w(w_in, wb)
                for _ in range_(rtp[n.RTP_IDX_CHUNK_COUNT]):
                    acquire(x_cons)
                    acquire(z_cons)
                    chunk_fn(x[0], x[1], z[0], z[1], wb, xb, zb, pp)
                    release(z_prod)
                    release(x_prod)
                release(w_prod)            # the w of the next launch can come

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_XZ,
                      [bd for i in range(2) for bd in (Bd(x[i], x_prod, x_cons), Bd(z[i], z_prod, z_cons))]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w_in, w_prod, w_cons)]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: x, z and y each have SLOTS buffers of CORES MX33 chunks (words)."""
        cores = range(n.CORES)
        mt_ty = vector(n.CORES * n.CHUNK_WORDS, np.int32)
        x = [buffer(mt, mt_ty, name=f"rgm_mt_x{i}_{c}",
                    address=i * 131072 + i * 192) for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        z = [buffer(mt, mt_ty, name=f"rgm_mt_z{i}_{c}",
                    address=(SLOTS + i) * 131072 + (SLOTS + i) * 192) for i in range(SLOTS)]
        z_free, z_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        y = [buffer(mt, mt_ty, name=f"rgm_mt_y{i}_{c}",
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
        chunk_fn = external_func("rms_gated_mxint8_chunk", inputs=[mx_ty] * 4 + [b_ty, b_ty, b_ty, pp_ty],
                                 link_with="rms_gated_mxint8.o")
        take_w = external_func("rms_gated_mxint8_take_w", inputs=[w_ty, b_ty], link_with="rms_gated_mxint8.o")
        init_fn = external_func("rms_gated_mxint8_init", inputs=[pp_ty, np.int32, id_ty], link_with="rms_gated_mxint8.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0 (uC 0; packet id = column),
        # on the two Control32 channels. Make all token flows before the launch routes.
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
                core_tile(cores[c][k], c, k, chunk_fn, take_w, init_fn)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_Z, mems[c], MT_S2MM_Z)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_XZ + k, cores[c][k], CT_S2MM_XZ)
                dma_flow(shims[c], n.SHIM_MM2S_W, cores[c][k], CT_S2MM_W)  # one source, CORES sinks
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y[k])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        if not trace_size:
            # The host makes the sequence (host/rms_gated_mxint8_seq.hpp). aiebu-asm needs one: an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/rms_gated_mxint8_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24 (the token flows use 0..COLS-1).
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_X, MT_MM2S_XZ), first_packet_id=16)
        L = n.TRACE_L
        total = L * n.CHUNKS_PER_ROW  # chunks
        groups = (total + n.CORES - 1) // n.CORES
        for c in range(n.COLS):
            shim_dma_allocation(f"rgm_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"rgm_shim_z_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_Z)
            shim_dma_allocation(f"rgm_shim_w_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_W)
            shim_dma_allocation(f"rgm_shim_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_Y)
        row_words = n.CHUNKS_PER_ROW * n.CHUNK_WORDS
        W = n.CHUNK_WORDS

        @runtime_sequence(vector(L * row_words, np.int32), vector(L * row_words, np.int32), vector(n.HEAD, bfloat16),
                          vector(L * row_words, np.int32))
        def sequence(x, z, w, y):
            ptrace.start_traces(trace_size, traces)
            counts = []
            for c in range(n.COLS):  # column_chunks(): groups of CORES chunks, split over the columns
                base, extra = groups // n.COLS, groups % n.COLS
                g0 = c * base + min(c, extra)
                first = min(total, g0 * n.CORES)
                count = min(total, (g0 + base + (c < extra)) * n.CORES) - first
                counts.append(count)
                if not count:
                    continue
                at = first * W
                sizes, strides = [1, count, 1, W], [0, W, 0, 1]
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):  # the chunk count of each core, before the BDs
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_CHUNK_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"rgm_shim_w_{c}", bd_id=n.SHIM_BD_W, mem=w, sizes=[1, 1, 1, n.HEAD])
                if pad:  # the pad chunks first: chunk `first` again; their y to the place of chunk `first`
                    for name, bd, t in (("x", n.SHIM_BD_X_PAD, x), ("z", n.SHIM_BD_Z_PAD, z), ("y", n.SHIM_BD_Y_PAD, y)):
                        npu_dma_memcpy_nd(metadata=f"rgm_shim_{name}_{c}", bd_id=bd, mem=t, offsets=[0, 0, 0, at],
                                          sizes=[1, 1, pad, W], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"rgm_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=x,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides)
                npu_dma_memcpy_nd(metadata=f"rgm_shim_z_{c}", bd_id=n.SHIM_BD_Z, mem=z,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides)
                npu_dma_memcpy_nd(metadata=f"rgm_shim_y_{c}", bd_id=n.SHIM_BD_Y, mem=y,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides, issue_token=True)
            for c in range(n.COLS):
                if counts[c]:
                    npu_dma_wait(f"rgm_shim_y_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_gated/mxint8/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write rms_gated_mxint8_params.hpp to PATH, not the design")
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
