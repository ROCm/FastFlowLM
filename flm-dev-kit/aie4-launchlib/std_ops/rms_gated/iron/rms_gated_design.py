#
# rms_gated/iron/rms_gated_design.py -- the gated norm over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_gated design. It is the only place of the numbers.

  python3 rms_gated_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_gated_design.py [--config PATH] --header PATH   write rms_gated_params.hpp

The config (default rms_gated/config.toml) has the model numbers: HEAD,
HEADS, EPS. This file adds the design numbers. The kernel
(kernel/rms_gated.cc) and the host (host/rms_gated_seq.hpp) include
rms_gated_params.hpp. Do not write its numbers again in C++.

For each head of each row: y = rmsnorm_HEAD(x) w silu(z). x is the
attention output (o in the model). A row has HEADS heads. A chunk is
CHUNK_HEADS heads (CHUNK_LEN bf16); a row is CHUNKS_PER_ROW chunks. A core
does one chunk at a time. The chunks of all rows are in a line.

COLS columns, CORES cores each. Per column:

  DDR w, x --shim MM2S 0--> mem S2MM 0: w once, then x chunks core by core
                            mem MM2S k        --> core k S2MM 0 (w, then x)
  DDR z    --shim MM2S 1--> mem S2MM 1: z chunks core by core
                            mem MM2S CORES+k  --> core k S2MM 1
  core k MM2S 0 --> mem S2MM 2+k --> mem MM2S 2*CORES (cores in turn) --> shim S2MM 0

Locks (counting semaphores):
  core: x, z, y: prod (init 2: two slots) and cons (init 0)
        w:       prod (init 1) and cons (init 0); the core takes w once a launch
        rtp:     init 0; the host sets it to 1 after it writes the RTP words
  mem:  x, z, y: free (init SLOTS) and full (init 0) per core
        w:       free (init 1) and full (init 0); the w BD releases full by CORES

A launch: the host writes the RTP word and the RTP lock of each core that
has chunks. The core waits for the RTP lock, takes w, then does
rtp[RTP_IDX_CHUNK_COUNT] chunks.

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
    tile,
)
from aie.dialects.aiex import runtime_sequence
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

MAX_CHUNK_LEN = 2048  # most bf16 in a chunk: L1 has 2 slots of x, z, y, plus w and e (fp32)
FIRST_ROW = 2        # array row of the first core
SLOTS = 2            # mem tile slots for each core and stream

# Core DMA channels
CT_S2MM_X, CT_S2MM_Z = 0, 1
CT_MM2S_Y = 0


def make_numbers(config):
    n = Numbers("rms_gated", "rms_gated/iron/rms_gated_design.py")
    n.load_config(config, CONFIG)
    assert n.HEAD % 64 == 0 and n.HEAD <= MAX_CHUNK_LEN, "the kernel does 64 bf16 a step"
    # Names: *_LEN = element count of a buffer, *_IDX_* = index of a word in
    # a buffer, *_NAME = symbol name prefix.
    chunk_heads = max(h for h in range(1, n.HEADS + 1) if n.HEADS % h == 0 and h * n.HEAD <= MAX_CHUNK_LEN)
    n.add("CHUNK_HEADS", chunk_heads, "Heads in a chunk (the most that divide HEADS and fit in L1).")
    n.add("CHUNK_LEN", chunk_heads * n.HEAD, "bf16 in the x, z, y and w buffers of a chunk.")
    n.add("CHUNKS_PER_ROW", n.HEADS // chunk_heads, "Chunks in a row.")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_CHUNK_COUNT", 0, "Index in the RTP buffer: the chunks of the core in this launch.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "rg_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "rg_rtp_lock", "The RTP lock of core (c, k) is <RTP_LOCK_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32): the slot (0 or 1) of the next x, z, y
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_Z", 1, "Index in the ping-pong buffer: the slot of the next z.")
    n.add("PP_IDX_Y", 2, "Index in the ping-pong buffer: the slot of the next y.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # Shim DMA channels
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x.")
    n.add("SHIM_MM2S_Z", 1, "Shim MM2S channel of z.")
    n.add("SHIM_S2MM_Y", 0, "Shim S2MM channel of y.")
    return n


def design(n):
    chunk_ty = vector(n.CHUNK_LEN, bfloat16)
    e_ty = vector(n.CHUNK_LEN, np.float32)
    s_ty = vector(n.CHUNK_HEADS, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. They are not on the 32-bit stream network (op.mk
    # checks it).
    MT_S2MM_X, MT_S2MM_Z, MT_S2MM_Y = 0, 1, 2                  # y of core k on MT_S2MM_Y + k
    MT_MM2S_X, MT_MM2S_Z, MT_MM2S_Y = 0, n.CORES, 2 * n.CORES  # x, z to core k on + k

    def core_tile(ct, c, k, rms_gated_chunk, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        x = [buffer(ct, chunk_ty, name=f"rg_x{i}_{tag}", mem_bank=1) for i in range(2)]
        z = [buffer(ct, chunk_ty, name=f"rg_z{i}_{tag}", mem_bank=2) for i in range(2)]
        y = [buffer(ct, chunk_ty, name=f"rg_y{i}_{tag}", mem_bank=3) for i in range(2)]
        w = buffer(ct, chunk_ty, name=f"rg_w_{tag}", mem_bank=1)
        # e, s: scratch of the kernel. A static is .bss, which each launch
        # writes into data memory.
        e = buffer(ct, e_ty, name=f"rg_e_{tag}", mem_bank=2)
        s = buffer(ct, s_ty, name=f"rg_s_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        pp = buffer(ct, pp_ty, name=f"rg_pp_{tag}")

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        z_prod, z_cons = lock(ct, init=2), lock(ct, init=0)
        y_prod, y_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, k))

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)     # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                acquire(w_cons)
                for _ in range_(rtp[n.RTP_IDX_CHUNK_COUNT]):
                    acquire(x_cons)
                    acquire(z_cons)
                    acquire(y_prod)
                    rms_gated_chunk(x[0], x[1], z[0], z[1], y[0], y[1], w, e, s, pp)
                    release(z_prod)
                    release(x_prod)
                    release(y_cons)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X,
                      [Bd(w, w_prod, w_cons)] + [Bd(b, x_prod, x_cons) for b in x], loop_from=1),
                Chain(DMAChannelDir.S2MM, CT_S2MM_Z, [Bd(b, z_prod, z_cons) for b in z]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod) for b in y]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c.

        x, z and y each have SLOTS buffers of CORES chunks. Core k uses chunk k
        of each buffer, with its own free / full lock pair. The shim side goes
        through the cores in turn: slot 0 of core 0..CORES-1, then slot 1.
        w comes one time for all cores."""
        cores = range(n.CORES)
        mt_ty = vector(n.CORES * n.CHUNK_LEN, bfloat16)
        mt_w = buffer(mt, chunk_ty, name=f"rg_mt_w_{c}")
        x = [buffer(mt, mt_ty, name=f"rg_mt_x{i}_{c}") for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        z = [buffer(mt, mt_ty, name=f"rg_mt_z{i}_{c}") for i in range(SLOTS)]
        z_free, z_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        y = [buffer(mt, mt_ty, name=f"rg_mt_y{i}_{c}") for i in range(SLOTS)]
        y_free, y_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        w_free, w_full = lock(mt, init=1), lock(mt, init=0)

        def chunk(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.CHUNK_LEN, length=n.CHUNK_LEN)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(mt_w, w_free, w_full, release_count=n.CORES)]
                  + [chunk(b, k, x_free, x_full) for b in x for k in cores], loop_from=1),
            Chain(DMAChannelDir.S2MM, MT_S2MM_Z, [chunk(b, k, z_free, z_full) for b in z for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [chunk(b, k, y_full, y_free) for b in y for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k,
                      [Bd(mt_w, w_full, w_free)] + [chunk(b, k, x_full, x_free) for b in x], loop_from=1),
                Chain(DMAChannelDir.MM2S, MT_MM2S_Z + k, [chunk(b, k, z_full, z_free) for b in z]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y + k, [chunk(b, k, y_free, y_full) for b in y]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        rms_gated_chunk = external_func(
            "rms_gated_chunk",
            inputs=[chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty, chunk_ty, e_ty, s_ty, pp_ty],
            link_with="rms_gated.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_gated.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        # The task-complete tokens of each column go to the controller of
        # column 0 (packet id = column), on the two Control32 channels (shim
        # BDs 16..31 report on channel 1). Make all token flows before the
        # launch routes: when they are mixed, the router finds no routing.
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
                core_tile(cores[c][k], c, k, rms_gated_chunk, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_Z, mems[c], MT_S2MM_Z)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_Z + k, cores[c][k], CT_S2MM_Z)
                dma_flow(cores[c][k], CT_MM2S_Y, mems[c], MT_S2MM_Y + k)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        # The host makes the sequence (host/rms_gated_seq.hpp). With no
        # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
        # empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_gated/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write rms_gated_params.hpp to PATH, not the design")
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
