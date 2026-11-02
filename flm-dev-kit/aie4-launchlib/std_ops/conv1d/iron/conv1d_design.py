#
# conv1d/iron/conv1d_design.py -- causal conv1d + SiLU on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The conv1d design. It is the only place of the numbers.

  python3 conv1d_design.py [--config PATH]                 print the design (MLIR)
  python3 conv1d_design.py [--config PATH] --header PATH   write conv1d_params.hpp

The config (default conv1d/config.toml) has the model numbers: D, TAPS. This
file adds the design numbers. The kernel (kernel/conv1d.cc) and the host
(host/conv1d_seq.hpp) include conv1d_params.hpp. Do not write its numbers
again in C++.

y[t][c] = silu(sum_k w[k][c] xs[t + k][c]), xs = [state (STATE_ROWS rows); x].
The last STATE_ROWS rows of xs go out as the new state.

COLS columns, CORES cores each. Core k of column c does COL_WIDTH[c] channels
from COL_BASE[c] + k * COL_WIDTH[c]. Cores 2p and 2p + 1 are pair p: their
channels are adjacent, thus their rows side by side are one run of a y row.
Per column:

  DDR w, state, x --shim MM2S k--> core k S2MM 0: w once, then a ring of
                                   RING row slots (state rows, then x rows)
  core k MM2S 0 --> L y rows, then STATE_ROWS state rows
                --> mem S2MM MT_S2MM_Y[k] (2 slots)
  mem MM2S MT_MM2S_PAIR[p] --> rows of cores 2p, 2p + 1 in turn --> shim S2MM p

Locks (counting semaphores):
  core: x:   prod (init RING) and cons (init 0)
        y:   prod (init 2: two slots) and cons (init 0)
        w:   prod (init 1) and cons (init 0); the core takes w once a launch
        rtp: init 0; the host sets it to 1 after it writes the RTP word
  mem:  y:   free (init 1) and full (init 0) per core and slot

The kernel does the x, y and w locks: it takes the rows in pairs and gives
back a variable count of ring slots. The core body gives it the lock values
(CORE_LOCK_BASE + lock id). The core body does the RTP lock.

A launch: the host writes the RTP word and the RTP lock of each core. The
core waits for the RTP lock, then calls the kernel one time.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_RING is the ring slot of
the next input row. PP_IDX_Y is the slot (0 or 1) of the next y. The kernel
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
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Channels of the conv (q | k | v): bf16 in a row of x, y and state."),
    "TAPS": (int, "Taps of the conv: rows of w."),
}

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 2   # mem tile slots for each core

# Core DMA channels
CT_S2MM_IN = 0
CT_MM2S_Y = 0

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_W_PROD, LOCK_W_CONS = range(6)


def make_numbers(config):
    n = Numbers("conv1d", "conv1d/iron/conv1d_design.py")
    n.load_config(config, CONFIG)
    assert n.TAPS == 4, "the kernel does 4 taps"
    n.add("STATE_ROWS", n.TAPS - 1, "Rows of the state.")
    n.add("VEC", 32, "bf16 in a kernel step.")
    n.add("RING", 8, "Row slots of the input ring of a core (TAPS in the window, the rest prefetch).")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.CORES == 4, "two pairs of cores in a column"
    assert n.D % (n.VEC * n.CORES) == 0, "D must split into whole steps on the cores of a column"
    # Channels: steps of a column (for each core), split as equally as possible
    steps = n.D // (n.VEC * n.CORES)
    width = tuple(n.VEC * (steps // n.COLS + (c < steps % n.COLS)) for c in range(n.COLS))
    base = tuple(n.CORES * sum(width[:c]) for c in range(n.COLS))
    n.add("COL_WIDTH", width, "Channels of a core of column c.")
    n.add("COL_BASE", base, "First channel of column c.")
    n.add("W_MIN", min(width), "Fewest channels of a core.")
    n.add("W_MAX", max(width), "Most channels of a core: the row stride of the ring.")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the x rows (L) of this launch.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "cv_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "cv_rtp_lock", "The RTP lock of core (c, k) is <RTP_LOCK_NAME>_<c>_<k>.")
    n.add("MAX_ROWS", 4095, "Most x rows (L) of a launch (shim BD size).")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_RING", 0, "Index in the ping-pong buffer: the ring slot of the next input row.")
    n.add("PP_IDX_Y", 1, "Index in the ping-pong buffer: the slot of the next y.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_CORE0", 0, "Shim MM2S channel of core 0; core k uses SHIM_MM2S_CORE0 + k.")
    n.add("SHIM_S2MM_PAIR0", 0, "Shim S2MM channel of pair 0; pair p uses SHIM_S2MM_PAIR0 + p.")
    return n


def design(n):
    ring_ty = vector(n.RING * n.W_MAX, bfloat16)
    w_ty = vector(n.TAPS * n.W_MAX, bfloat16)
    row_ty = vector(n.W_MAX, bfloat16)
    conv_ty = vector(2 * n.W_MAX, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. From the cores (mem north 0..3) the mem switch
    # reaches S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7} only (AIE4 spec
    # Figure 6-7): 2, 3, 6, 7 is one match. MM2S 4 and 9 reach each south port.
    MT_S2MM_Y = (2, 3, 6, 7)  # y of core k
    MT_MM2S_PAIR = (4, 9)     # y of pair p

    def core_tile(ct, c, k, conv1d_silu, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        width = n.COL_WIDTH[c]
        ring = buffer(ct, ring_ty, name=f"cv_ring_{tag}", mem_bank=1)
        w = buffer(ct, w_ty, name=f"cv_w_{tag}", mem_bank=2)
        y = [buffer(ct, row_ty, name=f"cv_y{i}_{tag}", mem_bank=3) for i in range(2)]
        conv_out = buffer(ct, conv_ty, name=f"cv_conv_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        pp = buffer(ct, pp_ty, name=f"cv_pp_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=n.RING)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=1)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, k))

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                conv1d_silu(ring, w, y[0], y[1], conv_out, rtp, pp, constant(width),
                            *[constant(CORE_LOCK_BASE + i) for i in
                              (LOCK_X_PROD, LOCK_X_CONS, LOCK_Y_PROD, LOCK_Y_CONS, LOCK_W_PROD, LOCK_W_CONS)])

        @mem(ct)
        def _(block):
            slots = [Bd(ring, x_prod, x_cons, offset=i * n.W_MAX, length=width) for i in range(n.RING)]
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,
                      [Bd(w, w_prod, w_cons, length=n.TAPS * width)] + slots, loop_from=1),
                Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod, length=width) for b in y]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: the y rows of each core into MT_SLOTS
        slots, then out pair by pair, the rows of the two cores in turn."""
        width = n.COL_WIDTH[c]
        cores = range(n.CORES)
        mt_y = [[buffer(mt, row_ty, name=f"cv_mt_y{k}_{i}_{c}") for i in range(MT_SLOTS)] for k in cores]
        y_free = [[lock(mt, init=1) for _ in range(MT_SLOTS)] for _ in cores]
        y_full = [[lock(mt, init=0) for _ in range(MT_SLOTS)] for _ in cores]
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k],
                  [Bd(mt_y[k][i], y_free[k][i], y_full[k][i], length=width) for i in range(MT_SLOTS)])
            for k in cores
        ]
        for p, channel in enumerate(MT_MM2S_PAIR):
            chains.append(Chain(DMAChannelDir.MM2S, channel,
                                [Bd(mt_y[k][i], y_full[k][i], y_free[k][i], length=width)
                                 for i in range(MT_SLOTS) for k in (2 * p, 2 * p + 1)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        conv1d_silu = external_func(
            "conv1d_silu",
            inputs=[ring_ty, w_ty, row_ty, row_ty, conv_ty, rtp_ty, pp_ty] + [np.int32] * 7,
            link_with="conv1d.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="conv1d.o")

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
                core_tile(cores[c][k], c, k, conv1d_silu, zero_int32)
            mem_tile(mems[c], c)

            for k in range(n.CORES):
                dma_flow(shims[c], n.SHIM_MM2S_CORE0 + k, cores[c][k], CT_S2MM_IN)
                dma_flow(cores[c][k], CT_MM2S_Y, mems[c], MT_S2MM_Y[k])
            for p, channel in enumerate(MT_MM2S_PAIR):
                dma_flow(mems[c], channel, shims[c], n.SHIM_S2MM_PAIR0 + p)

        # The host makes the sequence (host/conv1d_seq.hpp). With no sequence,
        # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default conv1d/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write conv1d_params.hpp to PATH, not the design")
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
