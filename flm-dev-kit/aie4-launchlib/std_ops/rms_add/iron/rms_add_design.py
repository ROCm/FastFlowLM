#
# rms_add/iron/rms_add_design.py -- rms_add over L rows on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The rms_add design. It is the only place of the numbers.

  python3 rms_add_design.py [--config PATH]                 print the design (MLIR)
  python3 rms_add_design.py [--config PATH] --header PATH   write rms_add_params.hpp

The config (default rms_add/config.toml) has the model numbers: D, EPS. This
file adds the design numbers. The kernel (kernel/rms_add.cc) and the host
(host/rms_add_seq.hpp) include rms_add_params.hpp. Do not write its numbers
again in C++.

For each row: h = x + r, y = rmsnorm(h) w. A core does one row at a time.
It writes y and h of the row into one out buffer: [y | h], 2 * D bf16.

COLS columns, CORES cores each. Per column:

  DDR w, x --shim MM2S 0--> mem S2MM 0: w once, then x rows core by core
                            mem MM2S k        --> core k S2MM 0 (w, then x)
  DDR r    --shim MM2S 1--> mem S2MM 1: r rows core by core
                            mem MM2S CORES+k  --> core k S2MM 1
  core k MM2S 0 --> mem S2MM 2+k --> mem MM2S 2*CORES (cores in turn) --> shim S2MM 0

Locks (counting semaphores):
  core: x, r, out: prod (init 2: two slots) and cons (init 0)
        w:       prod (init 1) and cons (init 0); the core takes w once a launch
        rtp:     init 0; the host sets it to 1 after it writes the RTP words
  mem:  x, r, out: free (init SLOTS) and full (init 0) per core
        w:       free (init 1) and full (init 0); the w BD releases full by CORES

A launch: the host writes the RTP word and the RTP lock of each core that
has rows. The core waits for the RTP lock, takes w, then does
rtp[RTP_IDX_ROW_COUNT] rows.

Ping-pong: each core has PP_LEN int32 words, one for each of x, r and out
(PP_IDX_X, PP_IDX_R, PP_IDX_OUT). A word is the slot (0 or 1) of the next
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
    "D": (int, "Hidden size: bf16 in a row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}

FIRST_ROW = 2  # array row of the first core
SLOTS = 2      # mem tile slots for each core and stream

# Core DMA channels
CT_S2MM_X, CT_S2MM_R = 0, 1
CT_MM2S_OUT = 0


def make_numbers(config):
    n = Numbers("rms_add", "rms_add/iron/rms_add_design.py")
    n.load_config(config, CONFIG)
    assert n.D % 64 == 0, "the kernel does 64 bf16 a step"
    # Names: *_LEN = element count of a buffer, *_IDX_* = index of a word in
    # a buffer, *_OFFSET = element offset, *_NAME = symbol name prefix.
    n.add("OUT_LEN", 2 * n.D, "bf16 in the out buffer of a row: y, then h.")
    n.add("OUT_H_OFFSET", n.D, "Offset of h in the out buffer of a row (bf16).")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "ra_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "ra_rtp_lock", "The RTP lock of core (c, k) is <RTP_LOCK_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32): the slot (0 or 1) of the next x, r, out
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r.")
    n.add("PP_IDX_OUT", 2, "Index in the ping-pong buffer: the slot of the next out.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # Shim DMA channels
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x.")
    n.add("SHIM_MM2S_R", 1, "Shim MM2S channel of r.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel of out.")
    return n


def design(n):
    row_ty = vector(n.D, bfloat16)
    out_ty = vector(n.OUT_LEN, bfloat16)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. They are not on the 32-bit stream network (op.mk
    # checks it).
    MT_S2MM_X, MT_S2MM_R, MT_S2MM_OUT = 0, 1, 2                  # out of core k on MT_S2MM_OUT + k
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES  # x, r to core k on + k

    def core_tile(ct, c, k, rms_add_row, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"ra_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, row_ty, name=f"ra_r{i}_{tag}", mem_bank=2) for i in range(2)]
        out = [buffer(ct, out_ty, name=f"ra_out{i}_{tag}", mem_bank=3) for i in range(2)]
        w = buffer(ct, row_ty, name=f"ra_w_{tag}", mem_bank=1)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        pp = buffer(ct, pp_ty, name=f"ra_pp_{tag}")

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = lock(ct, init=2), lock(ct, init=0)
        out_prod, out_cons = lock(ct, init=2), lock(ct, init=0)
        w_prod, w_cons = lock(ct, init=1), lock(ct, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, k))

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)     # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                acquire(w_cons)
                for _ in range_(rtp[n.RTP_IDX_ROW_COUNT]):
                    acquire(x_cons)
                    acquire(r_cons)
                    acquire(out_prod)
                    rms_add_row(x[0], x[1], r[0], r[1], out[0], out[1], w, pp)
                    release(r_prod)
                    release(x_prod)
                    release(out_cons)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_X,
                      [Bd(w, w_prod, w_cons)] + [Bd(b, x_prod, x_cons) for b in x], loop_from=1),
                Chain(DMAChannelDir.S2MM, CT_S2MM_R, [Bd(b, r_prod, r_cons) for b in r]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, out_cons, out_prod) for b in out]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c.

        x, r and out each have SLOTS buffers of CORES parts. Core k uses part k
        of each buffer, with its own free / full lock pair. The shim side goes
        through the cores in turn: slot 0 of core 0..CORES-1, then slot 1.
        w comes one time for all cores."""
        cores = range(n.CORES)
        mt_w = buffer(mt, row_ty, name=f"ra_mt_w_{c}")
        x = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_x{i}_{c}") for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        r = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_r{i}_{c}") for i in range(SLOTS)]
        r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * n.OUT_LEN, bfloat16), name=f"ra_mt_out{i}_{c}") for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        w_free, w_full = lock(mt, init=1), lock(mt, init=0)

        def d_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.D, length=n.D)

        def out_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_LEN, length=n.OUT_LEN)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(mt_w, w_free, w_full, release_count=n.CORES)]
                  + [d_part(b, k, x_free, x_full) for b in x for k in cores], loop_from=1),
            Chain(DMAChannelDir.S2MM, MT_S2MM_R, [d_part(b, k, r_free, r_full) for b in r for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT, [out_part(b, k, out_full, out_free) for b in out for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k,
                      [Bd(mt_w, w_full, w_free)] + [d_part(b, k, x_full, x_free) for b in x], loop_from=1),
                Chain(DMAChannelDir.MM2S, MT_MM2S_R + k, [d_part(b, k, r_full, r_free) for b in r]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_OUT + k, [out_part(b, k, out_free, out_full) for b in out]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        rms_add_row = external_func(
            "rms_add_row",
            inputs=[row_ty, row_ty, row_ty, row_ty, out_ty, out_ty, row_ty, pp_ty],
            link_with="rms_add.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add.o")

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
                core_tile(cores[c][k], c, k, rms_add_row, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                dma_flow(cores[c][k], CT_MM2S_OUT, mems[c], MT_S2MM_OUT + k)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        # The host makes the sequence (host/rms_add_seq.hpp). With no sequence,
        # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default rms_add/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write rms_add_params.hpp to PATH, not the design")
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
