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

The config (default rms_add/config.toml) has the model numbers: D, EPS. This
file adds the design numbers. The kernel (kernel/rms_add.cc) and the host
(host/rms_add_seq.hpp) include rms_add_params.hpp. Do not write its numbers
again in C++.

For each row: h = x + r, y = rmsnorm(h) w. A core does one row at a time.
It writes y and h of the row into one out buffer: [y | h], 2 * D bf16.

COLS columns, CORES cores each. Per column:

  DDR w, x --shim MM2S 0--> mem S2MM 0: w for each core, then x rows, core by core
                            mem MM2S k        --> core k S2MM 0 (w, then x)
  DDR r    --shim MM2S 1--> mem S2MM 1: r rows core by core
                            mem MM2S CORES+k  --> core k S2MM 1
  core k MM2S 0 --> mem S2MM 2+k --> mem MM2S 2*CORES (y part of each core in turn) --> shim S2MM 0 (the y rows)
                                     mem MM2S 2*CORES + 1 (h part of each core in turn) --> shim S2MM 1 (the h rows)

The y rows and the h rows go on their own shim channels, each as one linear BD. In DDR the two are L rows apart
(out[0] = y, out[1] = h). One BD that alternates y and h needs a BD step of L * D / 2 words, and a step has 22 bits:
that BD ends at L = 4095. Two linear BDs have no field that depends on L (the 32-bit byte offset of the h BD is the
only limit). The mem tile reads the y part of a slot, then the h part (a lock between the two reads).
The rows of a column go to the cores in turn: row i to core i % CORES.

Locks (counting semaphores):
  core: x, r, out: prod (init 2: two slots) and cons (init 0)
  mem:  x, r, out: free (init SLOTS) and full (init 0) per core; out: mid (init 0) between the y read and the h read

A launch of a column (the same sequence each time, so `rerun` works: no BD runs only once):
  x channel: w CORES times (one for each core), then PAD rows (w again), then the rows of the column
  r channel: PAD rows (the first r row again), then the rows
  out y, h:  PAD rows each (to the place of the first row of its plane; the real row comes later and stays), then the rows
PAD = (CORES - rows % CORES) % CORES: the mem tile rings deal the buffers to the cores in turn and never
restart under `rerun`, so each launch must end at core 0. Each core of the column takes its first x buffer
as w (rms_add_take_w copies it to the L1 w buffer), then does rtp[RTP_IDX_ROW_COUNT] rows (the same count
for each core: (PAD + rows) / CORES). The host writes the RTP word before it starts the BDs: no RTP lock.
A pad row is a normal row for the core (its result is written first and then overwritten).

Ping-pong: each core has PP_LEN int32 words, one for each of x, r and out
(PP_IDX_X, PP_IDX_R, PP_IDX_OUT). A word is the slot (0 or 1) of the next
buffer. The kernel reads the word, uses that slot, then flips the word. The core sets
the words to 0 (zero_int32) one time, at its start: the BD chains also start at slot 0
when the DMA starts.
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
    "D": (int, "Hidden size: bf16 in a row of x, r, w, y and h."),
    "EPS": (float, "Epsilon of the norm."),
}

MAX_D = 4096   # most bf16 in a row (L1: 2 slots of x, r and [y | h], plus w: 72 KiB at 4096; aiecc stops if L1 is short).
               # Tested on the NPU: 2048 (the 35B, Qwen3.5-2B), 2560 (Qwen3.5-4B, 2026-11-16)
FIRST_ROW = 2  # array row of the first core
SLOTS = 2      # mem tile slots for each core and stream (3 was not faster; 4 needs 17 BDs: a mem tile channel has 16)

# Core DMA channels
CT_S2MM_X, CT_S2MM_R = 0, 1
CT_MM2S_OUT = 0


def make_numbers(config):
    n = Numbers("rms_add", "rms_add/iron/rms_add_design.py")
    n.load_config(config, CONFIG)
    if n.D % 64 or not 64 <= n.D <= MAX_D:
        sys.exit(f"rms_add: D {n.D} is not supported: D must be a multiple of 64 (the kernel does 64 bf16 a step) "
                 f"and at most {MAX_D} (L1)")
    # Names: *_LEN = element count of a buffer, *_IDX_* = index of a word in
    # a buffer, *_OFFSET = element offset, *_NAME = symbol name prefix.
    n.add("OUT_LEN", 2 * n.D, "bf16 in the out buffer of a row: y, then h.")
    n.add("OUT_H_OFFSET", n.D, "Offset of h in the out buffer of a row (bf16).")
    # Ping-pong buffer of a core (int32): the slot (0 or 1) of the next x, r, out
    n.add("PP_IDX_X", 0, "Index in the ping-pong buffer: the slot of the next x.")
    n.add("PP_IDX_R", 1, "Index in the ping-pong buffer: the slot of the next r.")
    n.add("PP_IDX_OUT", 2, "Index in the ping-pong buffer: the slot of the next out.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    # RTP buffer of a core (int32): the host writes it for each launch, before the BDs
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of the core in this launch (pad rows too).")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "ra_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    # Shim DMA channels: all on AXI interface 0 (MM2S 0, 1 and S2MM 0). r on MM2S 2 (interface 1, BDs 16, 17)
    # was not faster (HW A/B, 2026-11-11: the DDR write rate is the bound, not the reads).
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of w and x.")
    n.add("SHIM_MM2S_R", 1, "Shim MM2S channel of r.")
    n.add("SHIM_S2MM_OUT_Y", 0, "Shim S2MM channel of the y rows (out[0]).")
    n.add("SHIM_S2MM_OUT_H", 1, "Shim S2MM channel of the h rows (out[1]).")
    # Shim BDs of a column: MM2S 0, 1 and S2MM 0 use BDs 0..15, MM2S 2, 3 and S2MM 1 use BDs 16..31 (AIE4 spec S0512)
    n.add("SHIM_BD_W", 0, "Shim BD of w, CORES + PAD times (on SHIM_MM2S_X).")
    n.add("SHIM_BD_X", 1, "Shim BD of the x rows (on SHIM_MM2S_X).")
    n.add("SHIM_BD_R", 2, "Shim BD of the r rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y", 3, "Shim BD of the y rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_R_PAD", 4, "Shim BD of the r pad rows (on SHIM_MM2S_R).")
    n.add("SHIM_BD_OUT_Y_PAD", 5, "Shim BD of the y of the pad rows (on SHIM_S2MM_OUT_Y).")
    n.add("SHIM_BD_OUT_H", 16, "Shim BD of the h rows (on SHIM_S2MM_OUT_H, bank 1).")
    n.add("SHIM_BD_OUT_H_PAD", 17, "Shim BD of the h of the pad rows (on SHIM_S2MM_OUT_H, bank 1).")
    # make trace
    n.add("TRACE_L", 96, "L of the traced call (host/trace_rms_add.cpp).")
    return n


def design(n, trace_size=0):
    row_ty = vector(n.D, bfloat16)
    out_ty = vector(n.OUT_LEN, bfloat16)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)

    # Mem tile DMA channels. They are not on the 32-bit stream network (op.mk
    # checks it).
    MT_S2MM_X, MT_S2MM_R, MT_S2MM_OUT = 0, 1, 2                  # out of core k on MT_S2MM_OUT + k
    MT_MM2S_X, MT_MM2S_R, MT_MM2S_OUT = 0, n.CORES, 2 * n.CORES  # x, r to core k on + k; out: y, then h
    MT_MM2S_OUT_Y, MT_MM2S_OUT_H = MT_MM2S_OUT, MT_MM2S_OUT + 1

    def core_tile(ct, c, k, rms_add_row, rms_add_take_w, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        x = [buffer(ct, row_ty, name=f"ra_x{i}_{tag}", mem_bank=1) for i in range(2)]
        r = [buffer(ct, row_ty, name=f"ra_r{i}_{tag}", mem_bank=2) for i in range(2)]
        out = [buffer(ct, out_ty, name=f"ra_out{i}_{tag}", mem_bank=3) for i in range(2)]
        w = buffer(ct, row_ty, name=f"ra_w_{tag}", mem_bank=1)
        pp = buffer(ct, pp_ty, name=f"ra_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))

        x_prod, x_cons = lock(ct, init=2), lock(ct, init=0)
        r_prod, r_cons = lock(ct, init=2), lock(ct, init=0)
        out_prod, out_cons = lock(ct, init=2), lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(x_cons)            # the first x buffer of a launch is w
                rms_add_take_w(x[0], x[1], w, pp)
                release(x_prod)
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
                Chain(DMAChannelDir.S2MM, CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_R, [Bd(b, r_prod, r_cons) for b in r]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, out_cons, out_prod) for b in out]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c.

        x, r and out each have SLOTS buffers of CORES parts. Core k uses part k
        of each buffer, with its own free / full lock pair. The shim side goes
        through the cores in turn: slot 0 of core 0..CORES-1, then slot 1.
        w is an x buffer for the mem tile (the first one of each core in a launch)."""
        cores = range(n.CORES)
        x = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_x{i}_{c}") for i in range(SLOTS)]
        x_free, x_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        r = [buffer(mt, vector(n.CORES * n.D, bfloat16), name=f"ra_mt_r{i}_{c}") for i in range(SLOTS)]
        r_free, r_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out = [buffer(mt, vector(n.CORES * n.OUT_LEN, bfloat16), name=f"ra_mt_out{i}_{c}") for i in range(SLOTS)]
        out_free, out_full = [lock(mt, init=SLOTS) for _ in cores], [lock(mt, init=0) for _ in cores]
        out_mid = [lock(mt, init=0) for _ in cores]  # the y part of the slot is read, the h part is next

        def d_part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * n.D, length=n.D)

        def out_part(b, k, acq, rel):  # the whole [y | h] of core k (the S2MM side)
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_LEN, length=n.OUT_LEN)

        def out_half(b, k, acq, rel, h):  # the y part (h = 0) or the h part (h = 1) of the [y | h] of core k
            return Bd(b, acq[k], rel[k], offset=k * n.OUT_LEN + h * n.OUT_H_OFFSET, length=n.D)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [d_part(b, k, x_free, x_full) for b in x for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_R, [d_part(b, k, r_free, r_full) for b in r for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_Y, [out_half(b, k, out_full, out_mid, 0) for b in out for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT_H, [out_half(b, k, out_mid, out_free, 1) for b in out for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X + k, [d_part(b, k, x_full, x_free) for b in x]),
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
        rms_add_take_w = external_func("rms_add_take_w", inputs=[row_ty, row_ty, row_ty, pp_ty], link_with="rms_add.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="rms_add.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(n.CORES)] for c in range(n.COLS)]

        # The task-complete tokens of column c go to the controller of column c
        # (uC 2c; packet id = column), on the two Control32 channels (shim BDs
        # 16..31 report on channel 1). make trace: all go to column 0, because the
        # aiecc sequence waits on uC 0 only. Make all token flows before the
        # launch routes: when they are mixed, the router finds no routing.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            dest = shims[0] if trace_size else shim
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": dest, "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, rms_add_row, rms_add_take_w, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_R, mems[c], MT_S2MM_R)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X + k, cores[c][k], CT_S2MM_X)
                dma_flow(mems[c], MT_MM2S_R + k, cores[c][k], CT_S2MM_R)
                dma_flow(cores[c][k], CT_MM2S_OUT, mems[c], MT_S2MM_OUT + k)
            dma_flow(mems[c], MT_MM2S_OUT_Y, shims[c], n.SHIM_S2MM_OUT_Y)
            dma_flow(mems[c], MT_MM2S_OUT_H, shims[c], n.SHIM_S2MM_OUT_H)

        if not trace_size:
            # The host makes the sequence (host/rms_add_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/rms_add_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. The token flows use
        # ids 0..COLS-1. The ids start at 16: aligned blocks need few packet rules in the mem tile (4 at most).
        # Mem tile unit: S2MM x (shim MM2S 0), MM2S x of core 0.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_X, MT_MM2S_X), first_packet_id=16)
        L = n.TRACE_L
        groups = (L + n.CORES - 1) // n.CORES
        for c in range(n.COLS):
            shim_dma_allocation(f"ra_shim_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"ra_shim_r_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_R)
            shim_dma_allocation(f"ra_shim_out_y_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_Y)
            shim_dma_allocation(f"ra_shim_out_h_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT_H)

        @runtime_sequence(vector(L * n.D, bfloat16), vector(L * n.D, bfloat16), vector(n.D, bfloat16),
                          vector(2 * L * n.D, bfloat16))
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
                at = first * n.D
                pad = (n.CORES - count % n.CORES) % n.CORES
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, (pad + count) // n.CORES)
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_W, mem=w,
                                  sizes=[1, 1, n.CORES + pad, n.D], strides=[0, 0, 0, 1])
                if pad:  # the pad rows first: r row `first` again; their y and h to the place of row `first`
                    npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R_PAD, mem=r, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y_PAD, mem=out,
                                      offsets=[0, 0, 0, at], sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H_PAD, mem=out,
                                      offsets=[0, 0, 0, L * n.D + at], sizes=[1, 1, pad, n.D], strides=[0, 0, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_x_{c}", bd_id=n.SHIM_BD_X, mem=x, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                npu_dma_memcpy_nd(metadata=f"ra_shim_r_{c}", bd_id=n.SHIM_BD_R, mem=r, offsets=[0, 0, 0, at],
                                  sizes=[1, count, 1, n.D], strides=[0, n.D, 0, 1])
                # the y rows to out[0], the h rows to out[1] (L rows later): two linear BDs
                npu_dma_memcpy_nd(metadata=f"ra_shim_out_y_{c}", bd_id=n.SHIM_BD_OUT_Y, mem=out, offsets=[0, 0, 0, at],
                                  sizes=[1, 1, count, n.D], strides=[0, 0, n.D, 1], issue_token=True)
                npu_dma_memcpy_nd(metadata=f"ra_shim_out_h_{c}", bd_id=n.SHIM_BD_OUT_H, mem=out,
                                  offsets=[0, 0, 0, L * n.D + at], sizes=[1, 1, count, n.D], strides=[0, 0, n.D, 1],
                                  issue_token=True)
            for c in range(n.COLS):  # one wait for each S2MM BD that has a token
                if counts[c]:
                    npu_dma_wait(f"ra_shim_out_y_{c}")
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
