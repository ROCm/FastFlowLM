#
# conv1d/iron/conv1d_design.py -- causal depthwise conv1d (+ SiLU) on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The conv1d design. It is the only place of the numbers.

  python3 conv1d_design.py [--config PATH]                 print the design (MLIR)
  python3 conv1d_design.py [--config PATH] --header PATH   write conv1d_params.hpp
  python3 conv1d_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the trace
                                                           units of column 0, and a runtime sequence of one
                                                           call of TRACE_L rows (a copy of host/conv1d_seq.hpp)

The config (default conv1d/config.toml) has the model numbers: D, TAPS, ACTIVATION. This
file adds the design numbers. The kernel (kernel/conv1d.cc) and the host
(host/conv1d_seq.hpp) include conv1d_params.hpp. Do not write its numbers
again in C++.

y[t][c] = act(sum_k w[k][c] xs[t + k][c]), xs = [state (STATE_ROWS rows); x].
act is chosen by ACTIVATION in the config (a build time choice, one kernel a build): "silu" or "none" (y is the
sum, rounded to bf16). The last STATE_ROWS rows of xs go out as the new state.

COLS columns, CORES cores each. Core k of column c does COL_WIDTH[c] channels
from COL_BASE[c] + k * COL_WIDTH[c]: the channels of the 4 cores of a column are adjacent, thus their
rows side by side are one run of 4 W channels (5.6 KB) of a y row. One DDR run of 4 W channels a row
is what the DDR likes: with 2 runs of 2 W (2 shim S2MM a column) the writes were 25 to 40 % slower and
noisy (conv1d/NOTES.md).
Per column:

  DDR w, state, x --shim MM2S k--> core k S2MM 0: a ring of RING row slots
                                   (TAPS rows of w, state rows, then x rows)
  core k MM2S 0 --> L y rows, then STATE_ROWS state rows
                --> mem S2MM MT_S2MM_Y[k] (2 slots)
  mem MM2S MT_MM2S_Y --> rows of cores 0 .. 3 in turn --> shim S2MM SHIM_S2MM_Y

w comes as [W / VEC][TAPS][VEC] (the shim BD reads the blocks of VEC channels one after the other) in the
first TAPS ring rows of a launch. The kernel copies them to its w buffer and reads the 4 taps of a block of
channels with one walking pointer. All BDs of the design are rings: a `rerun` works. The STEP_ROWS y slots are one
buffer, side by side (slot i at i * W), so the last loop of the kernel writes the rows of a step in
one run. s, d, r0 and c are the fp32 rows of STEP_ROWS rows between the loops of the kernel (kernel/conv1d.cc);
each loop reads and writes other banks.

Locks (counting semaphores):
  core: x:   prod (init RING) and cons (init 0)
        y:   prod (init STEP_ROWS: one slot a row of a step) and cons (init 0)
  mem:  y:   free (init 1) and full (init 0) per core and slot

The kernel does the x and y locks: it takes the rows in steps of STEP_ROWS (then 2 and 1) and gives
back a variable count of ring slots (2 after each conv of 2 rows). The core body gives it the lock values
(CORE_LOCK_BASE + lock id).

A launch: the host writes the RTP word of each core, then it pushes the BDs. The kernel (one call a
launch) waits for the w rows, then reads the RTP word: no RTP lock. Each column has its own uC (uC 2c): the
task-complete tokens of shim c go to its own Controller32 (make trace: all to column 0, because the
aiecc sequence waits on uC 0 only), and host/conv1d_seq.hpp splits the sequence per column.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_RING is the ring slot of
the next input row. PP_IDX_Y is the slot (0 .. STEP_ROWS - 1) of the next y. The kernel
reads the words and writes them back. The core sets the words to 0
(zero_int32) one time, before its launch loop: the BD chains also start at
slot 0 only when the DMA starts.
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
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Channels of the conv (q | k | v): bf16 in a row of x, y and state."),
    "TAPS": (int, "Taps of the conv: rows of w."),
    "ACTIVATION": (str, "Function after the conv: \"silu\" or \"none\" (y = the sum)."),
}
OPTIONAL_CONFIG = {
    "DILATION": (int, 1, "Tap spacing (dilation) of the conv in tokens (1 = contiguous)."),
}

ACTIVATIONS = ("none", "silu")  # the value of ACT is the index

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 4   # mem tile slots for each core (x in and y out)

# Core DMA channels
CT_S2MM_IN = 0
CT_MM2S_Y = 0

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS = range(4)


def make_numbers(config):
    n = Numbers("conv1d", "conv1d/iron/conv1d_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "conv1d", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG, optional=OPTIONAL_CONFIG)
    assert n.TAPS >= 2, f"TAPS {n.TAPS} must be >= 2"
    assert n.DILATION >= 1, f"DILATION {n.DILATION} must be >= 1"
    assert n.ACTIVATION in ACTIVATIONS, f"ACTIVATION {n.ACTIVATION!r} is not one of {ACTIVATIONS}"
    n.add("ACT_NONE", ACTIVATIONS.index("none"), "ACT: y is the conv sum, rounded to bf16.")
    n.add("ACT_SILU", ACTIVATIONS.index("silu"), "ACT: y = silu(the conv sum).")
    n.add("ACT", ACTIVATIONS.index(n.ACTIVATION), "The function after the conv (ACT_NONE or ACT_SILU), from ACTIVATION.")
    n.add("STATE_ROWS", (n.TAPS - 1) * n.DILATION, "Rows of the state: (TAPS - 1) * DILATION.")
    n.add("VEC", 32, "bf16 in a kernel step.")
    n.add("STEP_ROWS", 2, "Rows of a kernel step: rows of the fp32 work buffers (4 was slower: NOTES.md).")
    ring_need = max(8, n.TAPS, n.STATE_ROWS + 2 * n.STEP_ROWS)
    ring_slots = 1 << (ring_need - 1).bit_length()
    n.add("RING", ring_slots, "Row slots of the input ring of a core (power of 2, holds window + prefetch).")
    n.add("Y_SLOTS", 4, "Row slots of the L1 y buffer (2 x STEP_ROWS ping-pong).")
    assert n.RING >= n.STATE_ROWS + n.STEP_ROWS + 1, "a step holds STATE_ROWS + STEP_ROWS rows of the ring"
    assert n.RING >= n.TAPS, "the TAPS rows of w are in the ring at one time"
    assert n.RING <= 63, f"RING {n.RING} exceeds 6-bit AIE4 semaphore lock limit (63)"
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.CORES == 4, "the mem tile channels (MT_S2MM_Y) are for 4 cores"
    assert n.D % (n.VEC * n.CORES) == 0, "D must split into whole steps on the cores of a column"
    # Channels: steps of a column (for each core), split as equally as possible
    steps = n.D // (n.VEC * n.CORES)
    width = tuple(n.VEC * (steps // n.COLS + (c < steps % n.COLS)) for c in range(n.COLS))
    base = tuple(n.CORES * sum(width[:c]) for c in range(n.COLS))
    n.add("COL_WIDTH", width, "Channels of a core of column c.")
    n.add("COL_BASE", base, "First channel of column c.")
    n.add("W_MIN", min(width), "Fewest channels of a core.")
    n.add("W_MAX", max(width), "Most channels of a core: the row stride of the ring.")
    # Verify per-bank L1 budget (AIE4 core tile: 4 banks x 32 KiB, Bank 3 holds 2 KiB stack).
    banks = (
        ("Bank 0 (st + s + rtp + pp)", n.STATE_ROWS * n.W_MAX * 2 + n.STEP_ROWS * n.W_MAX * 4 + 64, 32768),
        ("Bank 1 (ring + c)", n.RING * n.W_MAX * 2 + n.W_MAX * 4, 32768),
        ("Bank 2 (w + r0)", n.TAPS * n.W_MAX * 2 + n.W_MAX * 4, 32768),
        ("Bank 3 (y + d + stack)", n.Y_SLOTS * n.W_MAX * 2 + n.STEP_ROWS * n.W_MAX * 4 + 2048, 32768),
    )
    for bname, used, cap in banks:
        if used > cap:
            sys.exit(f"conv1d: {bname} needs {used} B > {cap} B (D={n.D}, TAPS={n.TAPS}, DILATION={n.DILATION}, RING={n.RING})")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the x rows processed in this launch.")
    n.add("RTP_IDX_VALID", 1, "Index in the RTP buffer: valid token count (state_out captured at row valid).")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "cv_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_RING", 0, "Index in the ping-pong buffer: the ring slot of the next input row.")
    n.add("PP_IDX_Y", 1, "Index in the ping-pong buffer: the slot of the next y.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Dual-AXI shim split: SHIM_MM2S_X = 0 on AXI-MM Intf 0 (BDs 0..15, 4 W channels a row)
    # and SHIM_S2MM_Y = 1 on AXI-MM Intf 1 (BDs 16..31, 4 W channels a row).
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel on AXI-MM Intf 0 (4 W channels a row).")
    n.add("SHIM_S2MM_Y", 1, "Shim S2MM channel of y and state_out (AXI-MM Intf 1, 4 W channels a row).")
    n.add("SHIM_BD_W", 0, "Shim BD of w on SHIM_MM2S_X (AXI-MM Intf 0).")
    n.add("SHIM_BD_STATE_IN", 1, "Shim BD of state_in on SHIM_MM2S_X (AXI-MM Intf 0).")
    n.add("SHIM_BD_X", 2, "Shim BD of the x rows on SHIM_MM2S_X (AXI-MM Intf 0).")
    n.add("SHIM_BD_Y", 16, "Shim BD of the y rows, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    n.add("SHIM_BD_STATE_OUT", 17, "Shim BD of state_out, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    # make trace
    n.add("TRACE_L", 256, "L of the traced call (host/trace_conv1d.cpp).")
    return n


def design(n, trace_size=0):
    ring_ty = vector(n.RING * n.W_MAX, bfloat16)
    w_ty = vector(n.TAPS * n.W_MAX, bfloat16)
    st_ty = vector(n.STATE_ROWS * n.W_MAX, bfloat16)
    y_ty = vector(n.Y_SLOTS * n.W_MAX, bfloat16)
    work_ty = vector(n.STEP_ROWS * n.W_MAX, np.float32)
    work1_ty = vector(n.W_MAX, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels: S2MM 0 receives 4 W linear input rows from SHIM_MM2S_X
    # and MM2S 0..3 fan out W channels to cores 0..3; S2MM (2, 3, 6, 7) collect y from
    # cores 0..3 and MM2S 4 drains 4 W output rows to SHIM_S2MM_Y (spec Figure 6-7).
    MT_S2MM_X = 0
    MT_MM2S_X = (0, 1, 2, 3)
    MT_S2MM_Y = (2, 3, 6, 7)  # y of core k
    MT_MM2S_Y = 4             # y of the 4 cores, row by row (reaches south port 1: shim S2MM 1)

    def core_tile(ct, c, k, conv1d_core, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        width = n.COL_WIDTH[c]
        ring = buffer(ct, ring_ty, name=f"cv_ring_{tag}", mem_bank=1)
        w = buffer(ct, w_ty, name=f"cv_w_{tag}", mem_bank=2)
        st = buffer(ct, st_ty, name=f"cv_st_{tag}", mem_bank=0)
        # The STEP_ROWS y slots side by side (slot i at i * width): the last pass writes the rows in one loop.
        y = buffer(ct, y_ty, name=f"cv_y_{tag}", mem_bank=3)
        # fp32 rows of STEP_ROWS rows between the passes (kernel/conv1d.cc). Each pass reads and writes other
        # banks: s 0, d 3, r0 2, c 1 (the last pass reads s, r0, c and writes y).
        s = buffer(ct, work_ty, name=f"cv_s_{tag}", mem_bank=0)
        d = buffer(ct, work_ty, name=f"cv_d_{tag}", mem_bank=3)
        r0 = buffer(ct, work1_ty, name=f"cv_r0_{tag}", mem_bank=2)
        c_ = buffer(ct, work1_ty, name=f"cv_c_{tag}", mem_bank=1)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        pp = buffer(ct, pp_ty, name=f"cv_pp_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=n.RING)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=n.Y_SLOTS)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch: the kernel waits for the w rows
                conv1d_core(ring, w, st, y, s, d, r0, c_, rtp, pp, constant(width),
                            *[constant(CORE_LOCK_BASE + i) for i in
                              (LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS)])

        @mem(ct)
        def _(block):
            ring_bds = (
                [Bd(ring, x_prod, x_cons, offset=i * n.W_MAX, length=width) for i in range(n.RING)]
                if n.RING + n.Y_SLOTS <= 16 else
                [Bd(ring, x_prod, x_cons, offset=0, length=width, iteration=(n.RING, n.W_MAX, 0))]
            )
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, ring_bds),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y,
                      [Bd(y, y_cons, y_prod, offset=i * width, length=width) for i in range(n.Y_SLOTS)]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: fans out 4 W linear input rows to the 4 cores and merges
        the 4 cores' y rows into 4 W output runs across MT_SLOTS buffers in disjoint banks."""
        width = n.COL_WIDTH[c]
        cores = range(n.CORES)
        mt_row_ty = vector(n.CORES * width, bfloat16)
        mt_step = 131264  # 128 KiB + 192 B (coprime to 24 64-B banks)
        mt_x = [buffer(mt, mt_row_ty, name=f"cv_mt_x{i}_{c}", address=i * mt_step) for i in range(MT_SLOTS)]
        x_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        x_full = [lock(mt, init=0) for _ in cores]
        mt_y = [buffer(mt, mt_row_ty, name=f"cv_mt_y{i}_{c}", address=(MT_SLOTS + i) * mt_step)
                for i in range(MT_SLOTS)]
        y_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        y_full = [lock(mt, init=0) for _ in cores]

        def part(b, k, acq, rel):
            return Bd(b, acq[k], rel[k], offset=k * width, length=width)

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X, [part(b, k, x_free, x_full) for b in mt_x for k in cores]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [part(b, k, y_full, y_free) for b in mt_y for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X[k], [part(b, k, x_full, x_free) for b in mt_x]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k], [part(b, k, y_free, y_full) for b in mt_y]),
            ]

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        conv1d_core = external_func(
            "conv1d_core",
            inputs=[ring_ty, w_ty, st_ty, y_ty, work_ty, work_ty, work1_ty, work1_ty, rtp_ty, pp_ty] + [np.int32] * 5,
            link_with="conv1d.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="conv1d.o")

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
                core_tile(cores[c][k], c, k, conv1d_core, zero_int32)
            mem_tile(mems[c], c)

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_X[k], cores[c][k], CT_S2MM_IN)
                dma_flow(cores[c][k], CT_MM2S_Y, mems[c], MT_S2MM_Y[k])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        if not trace_size:
            # The host makes the sequence (host/conv1d_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/conv1d_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. The token flows use
        # ids 0..COLS-1. Mem tile unit: S2MM y of core 0, MM2S of y.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_Y[0], MT_MM2S_Y), first_packet_id=16)
        L, D = n.TRACE_L, n.D
        for c in range(n.COLS):
            shim_dma_allocation(f"cv_shim_mm2s_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"cv_shim_s2mm_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_Y)

        @runtime_sequence(vector(L * D, bfloat16), vector(n.TAPS * D, bfloat16), vector(n.STATE_ROWS * D, bfloat16),
                          vector(L * D, bfloat16), vector(n.STATE_ROWS * D, bfloat16))
        def sequence(x, w, state_in, y, state_out):
            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):  # the RTP words before the first push
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, L)
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_VALID, L)
            for c in range(n.COLS):
                width = n.COL_WIDTH[c]
                ch_in = f"cv_shim_mm2s_{c}"
                at = n.COL_BASE[c]
                for src, rows, shim_bd in ((w, n.TAPS, n.SHIM_BD_W),
                                           (state_in, n.STATE_ROWS, n.SHIM_BD_STATE_IN),
                                           (x, L, n.SHIM_BD_X)):
                    npu_dma_memcpy_nd(metadata=ch_in, bd_id=shim_bd, mem=src, offsets=[0, 0, 0, at],
                                      sizes=[1, 1, rows, n.CORES * width], strides=[0, 0, D, 1])
                ch_out = f"cv_shim_s2mm_{c}"
                at = n.COL_BASE[c]
                npu_dma_memcpy_nd(metadata=ch_out, bd_id=n.SHIM_BD_Y, mem=y, offsets=[0, 0, 0, at],
                                  sizes=[1, 1, L, n.CORES * width], strides=[0, 0, D, 1], issue_token=True)
                npu_dma_memcpy_nd(metadata=ch_out, bd_id=n.SHIM_BD_STATE_OUT, mem=state_out,
                                  offsets=[0, 0, 0, at], sizes=[1, 1, n.STATE_ROWS, n.CORES * width],
                                  strides=[0, 0, D, 1], issue_token=True)
            for c in range(n.COLS):
                npu_dma_wait(f"cv_shim_s2mm_{c}")
                npu_dma_wait(f"cv_shim_s2mm_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default conv1d/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write conv1d_params.hpp to PATH, not the design")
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
