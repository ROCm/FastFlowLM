#
# rms_gated/iron/rms_gated_design.py -- the gated norm over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_gated design. It is the only place of the numbers.

  python3 rms_gated_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_gated_design.py [--config PATH] --header PATH   write rms_gated_params.hpp
  python3 rms_gated_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the trace
                                                              units of column 0, and a runtime sequence of one
                                                              call of TRACE_L rows (a copy of host/rms_gated_seq.hpp)

The config (default rms_gated/config.toml) has the model numbers: HEAD,
HEADS, EPS. This file adds the design numbers. The kernel
(kernel/rms_gated.cc) and the host (host/rms_gated_seq.hpp) include
rms_gated_params.hpp. Do not write its numbers again in C++.

For each head of each row: y = rmsnorm_HEAD(x) w silu(z). x is the
attention output (o in the model). A row has HEADS heads. A chunk is
CHUNK_HEADS heads (CHUNK_LEN bf16); a row is CHUNKS_PER_ROW chunks. A core
does one chunk at a time. The chunks of all rows are in a line.

COLS columns, CORES cores each. Per column:

  DDR x    --shim MM2S 0--> mem S2MM 0: x chunks core by core
  DDR z    --shim MM2S 1--> mem S2MM 1: z chunks core by core
                            mem MM2S k        --> core k S2MM 0 (x chunk, z chunk, in turn)
  DDR w    --shim MM2S 2--> core k S2MM 1, all cores of the column at once (a broadcast): HEAD bf16
  core k MM2S 0 --> mem S2MM 2+k --> mem MM2S CORES (cores in turn) --> shim S2MM 0

Locks (counting semaphores):
  core: x, z, y: prod (init 2: two slots) and cons (init 0)
        w:       prod (init 1) and cons (init 0): a ring of one BD, w comes in each launch
  mem:  x, z, y: free (init SLOTS) and full (init 0) per core

A launch of a column (the same sequence each time, so `rerun` works: no BD runs only once):
  w channel: w (HEAD bf16, one DDR run) to all cores of the column
  x, z:      PAD chunks (the first chunk again), then the chunks
  y:         PAD chunks (to the place of the first chunk; the real chunk comes later and stays), then the chunks
PAD = (CORES - chunks % CORES) % CORES: the mem tile rings deal the chunks to the cores in turn and never
restart under `rerun`, so each launch must end at core 0. Each core of the column waits for w
(rms_gated_take_w copies it CHUNK_HEADS times into the L1 w chunk), does rtp[RTP_IDX_CHUNK_COUNT] chunks
(the same count for each core: (PAD + chunks) / CORES), then frees its w buffer. The host writes the RTP
word before it starts the BDs: no RTP lock. A pad chunk is a normal chunk for the core (its result is
written first and then overwritten).
w as a chunk in the x stream (CHUNK_HEADS DDR runs of HEAD for each core) cost 5-9 us a column (HW, 2026-11-11).

Ping-pong: each core has PP_LEN int32 words, one for each of x, z and y
(PP_IDX_X, PP_IDX_Z, PP_IDX_Y). A word is the slot (0 or 1) of the next
buffer. The kernel reads the word, uses that slot, then flips the word. The core sets
the words to 0 (zero_int32) one time, before its launch loop: the BD chains
also start at slot 0 only when the DMA starts. Thus the words stay in step
with the BD chains also when a launch does not reset the core.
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

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "HEAD": (int, "bf16 in a head."),
    "HEADS": (int, "Heads in a row of x, z and y."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_CHUNK_LEN = 2048  # most bf16 in a chunk: L1 has 2 slots of x, z, y, plus w
FIRST_ROW = 2        # array row of the first core
SLOTS = 2            # mem tile slots for each core and stream

# Core DMA channels
CT_S2MM_XZ, CT_S2MM_W = 0, 1
CT_MM2S_Y = 0


def make_numbers(config):
    n = Numbers("rms_gated", "rms_gated/iron/rms_gated_design.py")
    n.load_config(config, CONFIG)
    if n.HEAD % 32 or not 32 <= n.HEAD <= MAX_CHUNK_LEN or n.HEADS < 1:
        sys.exit(f"rms_gated: HEAD {n.HEAD} x HEADS {n.HEADS} is not supported: HEAD must be a multiple of 32 "
                 f"(the kernel does 32 bf16 a vector) and at most {MAX_CHUNK_LEN} (a chunk must fit in L1)")
    # Names: *_LEN = element count of a buffer, *_IDX_* = index of a word in
    # a buffer, *_NAME = symbol name prefix.
    chunk_heads = max(h for h in range(1, n.HEADS + 1) if n.HEADS % h == 0 and h * n.HEAD <= MAX_CHUNK_LEN)
    n.add("CHUNK_HEADS", chunk_heads, "Heads in a chunk (the most that divide HEADS and fit in L1).")
    n.add("CHUNK_LEN", chunk_heads * n.HEAD, "bf16 in the x, z, y and w buffers of a chunk.")
    n.add("CHUNKS_PER_ROW", n.HEADS // chunk_heads, "Chunks in a row.")
    n.add("TAB_LEN", 6 * 32 + chunk_heads * n.HEAD,
          "fp32 in the scratch of the asm gate loop: 128 B to align it, 5 constant vectors, a ring of a chunk.")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_CHUNK_COUNT", 0, "Index in the RTP buffer: the chunks of the core in this launch (pad chunks too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rg_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32): the slot (0 or 1) of the next x, z, y
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_Z", 1, "Index in the ping-pong buffer: the slot of the next z.")
    n.add("PP_IDX_Y", 2, "Index in the ping-pong buffer: the slot of the next y.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # Shim DMA channels: x and z read on AXI interface 0 (MM2S 0, 1); w and y use AXI interface 1
    # (MM2S 2 and S2MM 1), eliminating AXI 0 read/write turnaround stalls.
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
    # make trace
    n.add("TRACE_L", 64, "L of the traced call (host/trace_rms_gated.cpp).")
    return n


def design(n, trace_size=0):
    chunk_ty = vector(n.CHUNK_LEN, bfloat16)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. MT_MM2S 9 connects directly to South 1 (SHIM_S2MM 1) on the 512-bit crossbar.
    MT_S2MM_X, MT_S2MM_Z, MT_S2MM_Y = 0, 1, 2  # y of core k on MT_S2MM_Y + k
    MT_MM2S_XZ, MT_MM2S_Y = 0, 9               # x and z to core k on MT_MM2S_XZ + k
    w_ty = vector(n.HEAD, bfloat16)

    def core_tile(ct, c, k, rms_gated_chunk, rms_gated_take_w, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        x = [buffer(ct, chunk_ty, name=f"rg_x{i}_{tag}", mem_bank=1) for i in range(2)]
        z = [buffer(ct, chunk_ty, name=f"rg_z{i}_{tag}", mem_bank=2) for i in range(2)]
        y = [buffer(ct, chunk_ty, name=f"rg_y{i}_{tag}", mem_bank=3) for i in range(2)]
        w = buffer(ct, chunk_ty, name=f"rg_w_{tag}", mem_bank=0)  # w in bank 0 (separate from x/z/y banks 1/2/3)
        w_in = buffer(ct, w_ty, name=f"rg_w_in_{tag}", mem_bank=0)
        tab = buffer(ct, vector(n.TAB_LEN, np.float32), name=f"rg_tab_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"rg_pp_{tag}", mem_bank=0)

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        z_prod, z_cons = lock(ct, init=2), lock(ct, init=0)
        y_prod, y_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)     # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(w_cons)
                rms_gated_take_w(w_in, w)
                for _ in range_(rtp[n.RTP_IDX_CHUNK_COUNT]):
                    acquire(x_cons)
                    acquire(z_cons)
                    acquire(y_prod)
                    rms_gated_chunk(x[0], x[1], z[0], z[1], y[0], y[1], w, tab, pp)
                    release(z_prod)
                    release(x_prod)
                    release(y_cons)
                release(w_prod)            # the w of the next launch can come

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_XZ,
                      [bd for i in range(2) for bd in (Bd(x[i], x_prod, x_cons), Bd(z[i], z_prod, z_cons))]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w_in, w_prod, w_cons)]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod) for b in y]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c.

        x, z and y each have SLOTS buffers of CORES chunks. Core k uses chunk k
        of each buffer, with its own free / full lock pair. The shim side goes
        through the cores in turn: slot 0 of core 0..CORES-1, then slot 1.
        Core k gets its x chunk and its z chunk in turn on one channel. w does not stop here."""
        cores = range(n.CORES)
        mt_ty = vector(n.CORES * n.CHUNK_LEN, bfloat16)
        x = [buffer(mt, mt_ty, name=f"rg_mt_x{i}_{c}",
                    address=i * 131072 + i * 192) for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        z = [buffer(mt, mt_ty, name=f"rg_mt_z{i}_{c}",
                    address=(SLOTS + i) * 131072 + (SLOTS + i) * 192) for i in range(SLOTS)]
        z_free, z_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        y = [buffer(mt, mt_ty, name=f"rg_mt_y{i}_{c}",
                    address=(2 * SLOTS + i) * 131072 + (2 * SLOTS + i) * 192) for i in range(SLOTS)]
        y_free, y_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]

        def chunk(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.CHUNK_LEN, length=n.CHUNK_LEN)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [chunk(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_Z, [chunk(b, k, z_free, z_full) for b in z for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [chunk(b, k, y_full, y_free) for b in y for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_XZ + k,
                      [bd for i in range(SLOTS) for bd in (chunk(x[i], k, x_full, x_free), chunk(z[i], k, z_full, z_free))]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y + k, [chunk(b, k, y_free, y_full) for b in y]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        rms_gated_chunk = external_func(
            "rms_gated_chunk",
            inputs=[chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty,
                    vector(n.TAB_LEN, np.float32), pp_ty],
            link_with="rms_gated.o")
        rms_gated_take_w = external_func("rms_gated_take_w", inputs=[w_ty, chunk_ty], link_with="rms_gated.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_gated.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0
        # (uC 0; packet id = column), on the two Control32 channels (shim BDs
        # 16..31 report on channel 1): the sequence runs on uC 0 only. Make all token
        # flows before the launch routes: when they are mixed, the router finds no routing.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0]
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, rms_gated_chunk, rms_gated_take_w, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_Z, mems[c], MT_S2MM_Z)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_XZ + k, cores[c][k], CT_S2MM_XZ)
                dma_flow(shims[c], n.SHIM_MM2S_W, cores[c][k], CT_S2MM_W)  # one source, CORES sinks
                dma_flow(cores[c][k], CT_MM2S_Y, mems[c], MT_S2MM_Y + k)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        if not trace_size:
            # The host makes the sequence (host/rms_gated_seq.hpp). With no
            # sequence, aiebu-asm crashes on the full ELF of aiecc (not used):
            # an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/rms_gated_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. The token flows use
        # ids 0..COLS-1. The ids start at 16: aligned blocks need few packet rules in the mem tile (4 at most).
        # Mem tile unit: S2MM x (shim MM2S 0), MM2S x of core 0.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_X, MT_MM2S_XZ), first_packet_id=16)
        L = n.TRACE_L
        total = L * n.CHUNKS_PER_ROW  # chunks
        groups = (total + n.CORES - 1) // n.CORES
        for c in range(n.COLS):
            shim_dma_allocation(f"rg_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"rg_shim_z_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_Z)
            shim_dma_allocation(f"rg_shim_w_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_W)
            shim_dma_allocation(f"rg_shim_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_Y)
        row_len = n.HEADS * n.HEAD

        @runtime_sequence(vector(L * row_len, bfloat16), vector(L * row_len, bfloat16), vector(n.HEAD, bfloat16),
                          vector(L * row_len, bfloat16))
        def sequence(o, z, w, y):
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
                at = first * n.CHUNK_LEN
                sizes, strides = [1, count, 1, n.CHUNK_LEN], [0, n.CHUNK_LEN, 0, 1]
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):  # the chunk count of each core, before the BDs
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_CHUNK_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"rg_shim_w_{c}", bd_id=n.SHIM_BD_W, mem=w, sizes=[1, 1, 1, n.HEAD])
                if pad:  # the pad chunks first: chunk `first` again; their y to the place of chunk `first`
                    npu_dma_memcpy_nd(metadata=f"rg_shim_x_{c}", bd_id=n.SHIM_BD_X_PAD, mem=o, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.CHUNK_LEN], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"rg_shim_z_{c}", bd_id=n.SHIM_BD_Z_PAD, mem=z, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.CHUNK_LEN], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"rg_shim_y_{c}", bd_id=n.SHIM_BD_Y_PAD, mem=y, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.CHUNK_LEN], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"rg_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=o,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides)
                npu_dma_memcpy_nd(metadata=f"rg_shim_z_{c}", bd_id=n.SHIM_BD_Z, mem=z,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides)
                npu_dma_memcpy_nd(metadata=f"rg_shim_y_{c}", bd_id=n.SHIM_BD_Y, mem=y,
                                  offsets=[0, 0, 0, at], sizes=sizes, strides=strides, issue_token=True)
            for c in range(n.COLS):
                if counts[c]:
                    npu_dma_wait(f"rg_shim_y_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_gated/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write rms_gated_params.hpp to PATH, not the design")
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
