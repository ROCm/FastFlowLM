#
# conv1d/mxint8/iron/conv1d_mxint8_design.py -- causal depthwise conv1d (+ SiLU) on the 12 cores of npu3,
# MX36 x in, MXINT8 y out.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The conv1d_mxint8 design. It is the only place of the numbers.

  python3 conv1d_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 conv1d_mxint8_design.py [--config PATH] --header PATH   write conv1d_mxint8_params.hpp
  python3 conv1d_mxint8_design.py [--config PATH] --trace-size N  the `make trace` build: no launch routes, the
                                                                  trace units of column 0 and one plain call of
                                                                  TRACE_L rows (a copy of host/conv1d_mxint8_seq.hpp)

The config (default conv1d/mxint8/config.toml) has the model numbers: D, TAPS, ACTIVATION.

y[t][c] = act(sum_k w[k][c] xs[t + k][c]), xs = [state (STATE_ROWS rows); x]. w, state bf16.
x is MX36 (the y of dqmm_mxint8): per 32 channels one 36 B unit, 4 x [E][8 int8] with the same E (ebs32
values in the ebs8 memory form); a x row is D / 32 units (X_ROW_BYTES). The core makes each x row bf16
(exact: an int8 times 2^E fits bf16) with an identity MX MMAC.
y is MXINT8 (OCP, block 32 along the channels, 33 B a block [E8M0][32 int8]): a y row is D / 32 blocks
(Y_ROW_BYTES), the qkv row of gdn_prefill_mxint8. The core quantizes the fp32 y in its output stream port
(put_ms_v32mxint8_ebs32; no bf16 step).
The last STATE_ROWS rows of xs go out as the new state (bf16, [STATE_ROWS][D]).

COLS columns, CORES cores each. Core k of column c does COL_WIDTH[c] channels from COL_BASE[c] + k * COL_WIDTH[c].
COL_WIDTH is a multiple of 128 channels (4 MX blocks = 132 B): a y band of a core is a whole number of 32-bit words,
so the mem tile and the shim can place it. Per column:

  DDR w, state --shim MM2S k (packet PKT_HDR[k])--> core k S2MM CT_S2MM_HDR: the w buffer, then the st buffer
  DDR x (MX36) --shim MM2S k (packet PKT_X[k])--> core k S2MM CT_S2MM_X: a ring of RING x row slots
  core k output stream (put_ms) --> mem S2MM MT_S2MM_Y[k] (MT_SLOTS slots of Y_UNIT bytes)
       L y rows (MXINT8, Y_UNIT bytes each), then 2 STATE_ROWS state pieces (bf16 bytes, Y_UNIT each)
  mem MM2S MT_MM2S_Y --> the units of cores 0 .. 3 in turn --> shim S2MM SHIM_S2MM_Y

The state pieces: a state row of a core is 2 W bytes; piece 0 is its bytes [0, Y_UNIT), piece 1 its bytes
[2 W - Y_UNIT, 2 W). The two overlap by W / 16 bytes (same data written twice). So every unit of the stream has
one size and the shim BD of state_out is affine: [row][piece][core][Y_UNIT].
The mem tile has 4 north input ports: one stream a core, so y and the state share it.

One shim MM2S channel a core sends both streams as packets (3 BDs a core, as the bf16 design). The kernel
keeps its own ring of XB bf16 rows (state rows, then the dequantized x rows): the conv reads it.

Locks (counting semaphores):
  core: h:   prod (init 2) and cons (init 0): w and st; the kernel frees them at the end of the launch.
        x:   prod (init RING) and cons (init 0). The output stream has no lock (it stalls the core when full).
  mem:  y:   free (init 1) and full (init 0) per core and slot

A launch: the host writes the RTP word of each core, then it pushes the BDs. The kernel (one call a launch)
waits for w and st, then reads the RTP word: no RTP lock. The sequence runs on uC 0 only.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_RING is the x ring slot of the next x row. PP_IDX_ID: the
identity matrix bytes of the dequant are built (the kernel builds them in its first launch). The core sets the
words to 0 (zero_int32) one time, before its launch loop.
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
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Channels of the conv (q | k | v): bf16 in a row of x and state, D / 32 MXINT8 blocks in a row of y."),
    "TAPS": (int, "Taps of the conv: rows of w."),
    "ACTIVATION": (str, "Function after the conv: \"silu\" or \"none\" (y = the sum)."),
}

ACTIVATIONS = ("none", "silu")  # the value of ACT is the index

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 2   # mem tile slots for each core
MX_BLOCK = 32  # values of an MXINT8 block
MX_BLOCK_BYTES = 33
X_UNIT_BYTES = 36  # MX36: 4 x [E][8 int8] a 32-channel unit
CH_UNIT = 128  # channels of a core band step: 4 y blocks = 132 B (whole words), one 144 B x pop
ID_BYTES = 32 * 132  # the identity MX matrix of the dequant (32 staged units of 132 B)

# Core DMA channels
CT_S2MM_HDR = 0  # w, then st (bf16)
CT_S2MM_X = 1    # the x ring (MX36)

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_X_PROD, LOCK_X_CONS, LOCK_H_PROD, LOCK_H_CONS = range(4)


def make_numbers(config):
    n = Numbers("conv1d_mxint8", "conv1d_mxint8/iron/conv1d_mxint8_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "conv1d_mxint8", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG)
    assert n.TAPS == 4, "the kernel does 4 taps"
    assert n.ACTIVATION in ACTIVATIONS, f"ACTIVATION {n.ACTIVATION!r} is not one of {ACTIVATIONS}"
    n.add("ACT_NONE", ACTIVATIONS.index("none"), "ACT: y is the conv sum, rounded to bf16, then MXINT8.")
    n.add("ACT_SILU", ACTIVATIONS.index("silu"), "ACT: y = silu(the conv sum), rounded to bf16, then MXINT8.")
    n.add("ACT", ACTIVATIONS.index(n.ACTIVATION), "The function after the conv (ACT_NONE or ACT_SILU), from ACTIVATION.")
    n.add("STATE_ROWS", n.TAPS - 1, "Rows of the state.")
    n.add("VEC", 32, "bf16 in a kernel step (one MXINT8 block).")
    n.add("RING", 8, "x row slots (MX36) of the input ring of a core.")
    n.add("XB", 8, "bf16 rows of the kernel's own ring: STATE_ROWS + STEP_ROWS in a step, the rest free.")
    n.add("STEP_ROWS", 4, "Rows of a kernel step: rows of the fp32 work buffers.")
    assert n.XB >= n.STATE_ROWS + n.STEP_ROWS
    assert n.RING >= n.STEP_ROWS, "a step dequantizes STEP_ROWS x rows"
    assert n.RING + 2 <= 16, "a core tile has 16 BDs: the ring slots, w and st"
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.CORES == 4, "the mem tile channels (MT_S2MM_Y) are for 4 cores"
    if n.D % (CH_UNIT * n.CORES):
        sys.exit(f"conv1d_mxint8: D {n.D} must be a multiple of {CH_UNIT * n.CORES} (128-channel bands on 4 cores)")
    # Channels: 128-channel units of a column (for each core), split as equally as possible
    units = n.D // (CH_UNIT * n.CORES)
    width = tuple(CH_UNIT * (units // n.COLS + (c < units % n.COLS)) for c in range(n.COLS))
    base = tuple(n.CORES * sum(width[:c]) for c in range(n.COLS))
    n.add("COL_WIDTH", width, "Channels of a core of column c (a multiple of 128).")
    n.add("COL_BASE", base, "First channel of column c.")
    n.add("W_MIN", min(width), "Fewest channels of a core.")
    n.add("W_MAX", max(width), "Most channels of a core: the row stride of the ring.")
    n.add("MX_BLOCK_BYTES", MX_BLOCK_BYTES, "Bytes of an MXINT8 block: E8M0 E, then 32 int8.")
    n.add("Y_ROW_BYTES", n.D // MX_BLOCK * MX_BLOCK_BYTES, "Bytes of a y row (D / 32 blocks).")
    n.add("X_UNIT_BYTES", X_UNIT_BYTES, "Bytes of an MX36 x unit (32 channels).")
    n.add("X_ROW_BYTES", n.D // MX_BLOCK * X_UNIT_BYTES, "Bytes of a x row (D / 32 MX36 units).")
    n.add("XS_MAX", max(width) // MX_BLOCK * X_UNIT_BYTES, "Bytes of the largest x slot (a x band of a core).")
    n.add("ID_BYTES", ID_BYTES, "Bytes of the identity MX matrix of the dequant.")
    n.add("COL_Y_WORDS", tuple(w // MX_BLOCK * MX_BLOCK_BYTES // 4 for w in width),
          "32-bit words of a unit of the output stream of a core of column c: a y band, or a state piece.")
    n.add("Y_UNIT_MAX", max(width) // MX_BLOCK * MX_BLOCK_BYTES, "Bytes of the largest unit (mem tile slot).")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the x rows processed in this launch.")
    n.add("RTP_IDX_VALID", 1, "Index in the RTP buffer: valid token count (state_out captured at row valid).")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "cm_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_RING", 0, "Index in the ping-pong buffer: the x ring slot of the next x row.")
    n.add("PP_IDX_ID", 1, "Index in the ping-pong buffer: not 0 when the identity bytes of the dequant are built.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_CORE0", 0, "Shim MM2S channel of core 0; core k uses SHIM_MM2S_CORE0 + k.")
    n.add("SHIM_S2MM_Y", 0, "Shim S2MM channel of y and state_out (the units of the 4 cores of a column in turn).")
    # Shim BDs. MM2S 0, 1 and S2MM 0 use BDs 0..15 (they report on Control32 channel 0), MM2S 2, 3 and S2MM 1 use
    # BDs 16..31 (channel 1): core k takes SHIM_BD_BANK * (k // 2) + SHIM_BDS_MM2S * (k % 2) + SHIM_BD_*, S2MM 0
    # takes SHIM_BD_*.
    n.add("SHIM_BD_BANK", 16, "BDs in a shim BD bank.")
    n.add("SHIM_BDS_MM2S", 3, "BDs of a shim MM2S channel (w, state_in, x); the next channel of a bank starts after them.")
    n.add("PKT_HDR", (8, 9, 10, 11), "Packet id of w and state_in of core k (shim MM2S to core S2MM CT_S2MM_HDR).")
    n.add("PKT_X", (12, 13, 14, 15), "Packet id of the x rows of core k (shim MM2S to core S2MM CT_S2MM_X).")
    n.add("SHIM_BD_W", 0, "Shim BD of w, on the MM2S channel of a core (from the start of its BDs).")
    n.add("SHIM_BD_STATE_IN", 1, "Shim BD of state_in, on the MM2S channel of a core.")
    n.add("SHIM_BD_X", 2, "Shim BD of the x rows, on the MM2S channel of a core.")
    n.add("SHIM_BD_Y", 2 * 3, "Shim BD of the y rows, on S2MM SHIM_S2MM_Y (after the 2 MM2S channels of a bank).")
    n.add("SHIM_BD_STATE_OUT", 2 * 3 + 1, "Shim BD of state_out, on S2MM SHIM_S2MM_Y.")
    # make trace
    n.add("TRACE_L", 256, "L of the traced call (host/trace_conv1d_mxint8.cpp).")
    return n


def design(n, trace_size=0):
    ring_ty = vector(n.RING * n.XS_MAX, np.int8)
    xb_ty = vector(n.XB * n.W_MAX, bfloat16)
    w_ty = vector(n.TAPS * n.W_MAX, bfloat16)
    st_ty = vector(n.STATE_ROWS * n.W_MAX, bfloat16)
    id_ty = vector(n.ID_BYTES, np.int8)
    unit_ty = vector(n.Y_UNIT_MAX, np.int8)
    work_ty = vector(n.STEP_ROWS * n.W_MAX, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. From the cores (mem north 0..3) the mem switch
    # reaches S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7} only (AIE4 spec
    # Figure 6-7): 2, 3, 6, 7 is one match. MM2S 4 and 9 reach each south port.
    MT_S2MM_Y = (2, 3, 6, 7)  # output stream of core k
    MT_MM2S_Y = 4             # the units of the 4 cores in turn (reaches south port 0: shim S2MM 0)

    def core_tile(ct, c, k, conv1d_core, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        width = n.COL_WIDTH[c]
        xs = width // MX_BLOCK * X_UNIT_BYTES  # bytes of a x slot
        ring = buffer(ct, ring_ty, name=f"cm_ring_{tag}", mem_bank=2)
        xb = buffer(ct, xb_ty, name=f"cm_xb_{tag}", mem_bank=1)
        w = buffer(ct, w_ty, name=f"cm_w_{tag}", mem_bank=2)
        st = buffer(ct, st_ty, name=f"cm_st_{tag}", mem_bank=0)
        ident = buffer(ct, id_ty, name=f"cm_id_{tag}", mem_bank=3)
        # fp32 rows of STEP_ROWS rows between the passes (kernel/conv1d_mxint8.cc). Each pass reads and writes
        # other banks: s 0, d 3.
        s = buffer(ct, work_ty, name=f"cm_s_{tag}", mem_bank=0)
        d = buffer(ct, work_ty, name=f"cm_d_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k))
        pp = buffer(ct, pp_ty, name=f"cm_pp_{tag}")

        x_prod = lock(ct, lock_id=LOCK_X_PROD, init=n.RING)
        x_cons = lock(ct, lock_id=LOCK_X_CONS, init=0)
        h_prod = lock(ct, lock_id=LOCK_H_PROD, init=2)
        h_cons = lock(ct, lock_id=LOCK_H_CONS, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch: the kernel waits for w and st
                conv1d_core(ring, xb, w, st, ident, s, d, rtp, pp, constant(width),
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
        """The mem tile of column c: the units of each core into MT_SLOTS slots, then out in one stream,
        the units of the 4 cores in turn (a y row: one run of 4 bands)."""
        unit = 4 * n.COL_Y_WORDS[c]
        cores = range(n.CORES)
        mt_y = [[buffer(mt, unit_ty, name=f"cm_mt_y{k}_{i}_{c}") for i in range(MT_SLOTS)] for k in cores]
        y_free = [[lock(mt, init=1) for _ in range(MT_SLOTS)] for _ in cores]
        y_full = [[lock(mt, init=0) for _ in range(MT_SLOTS)] for _ in cores]
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k],
                  [Bd(mt_y[k][i], y_free[k][i], y_full[k][i], length=unit) for i in range(MT_SLOTS)])
            for k in cores
        ]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                            [Bd(mt_y[k][i], y_full[k][i], y_free[k][i], length=unit)
                             for i in range(MT_SLOTS) for k in cores]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        conv1d_core = external_func(
            "conv1d_core",
            inputs=[ring_ty, xb_ty, w_ty, st_ty, id_ty, work_ty, work_ty, rtp_ty, pp_ty] + [np.int32] * 5,
            link_with="conv1d_mxint8.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="conv1d_mxint8.o")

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
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        if not trace_size:  # the trace build runs with plain XRT: no launch library
            for c in range(n.COLS):
                launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for k in range(n.CORES):
                core_tile(cores[c][k], c, k, conv1d_core, zero_int32)
            mem_tile(mems[c], c)

            for k in range(n.CORES):
                for pid, ch in ((n.PKT_HDR[k], CT_S2MM_HDR), (n.PKT_X[k], CT_S2MM_X)):
                    packetflow(pid, shims[c], WireBundle.DMA, n.SHIM_MM2S_CORE0 + k,
                               [{"dest": cores[c][k], "port": WireBundle.DMA, "channel": ch}])
                flow(cores[c][k], WireBundle.Core, 0, mems[c], WireBundle.DMA, MT_S2MM_Y[k])
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_Y)

        if not trace_size:
            # The host makes the sequence (host/conv1d_mxint8_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/conv1d_mxint8_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. Data packets use ids 8..15,
        # the token flows 0..COLS-1. Mem tile unit: S2MM y of core 0, MM2S of y.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_Y[0], MT_MM2S_Y), first_packet_id=16)
        L, D = n.TRACE_L, n.D
        for c in range(n.COLS):
            for k in range(n.CORES):
                shim_dma_allocation(f"cm_shim_mm2s{k}_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_CORE0 + k)
            shim_dma_allocation(f"cm_shim_s2mm_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_Y)

        @runtime_sequence(vector(L * n.X_ROW_BYTES // 4, np.int32), vector(n.TAPS * D, bfloat16),
                          vector(n.STATE_ROWS * D, bfloat16), vector(L * n.Y_ROW_BYTES // 4, np.int32),
                          vector(n.STATE_ROWS * D // 2, np.int32))
        def sequence(x, w, state_in, y, state_out):
            def nd(ch, bd, mem, offset, sizes, strides, packet=None, token=False):
                """One shim BD: sizes / strides [d3, d2, d1, d0] (the 5-entry form: repeat 1 in front)."""
                npu_dma_memcpy_nd(metadata=ch, bd_id=bd, mem=mem, offsets=[0, 0, 0, 0, offset], sizes=[1] + sizes,
                                  strides=[0] + strides, packet=packet, issue_token=token)

            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):  # the RTP words before the first push
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, L)
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_VALID, L)
            for c in range(n.COLS):
                W = n.COL_WIDTH[c]
                for k in range(n.CORES):
                    ch = f"cm_shim_mm2s{k}_{c}"
                    bd = n.SHIM_BD_BANK * (k // 2) + n.SHIM_BDS_MM2S * (k % 2)
                    at = n.COL_BASE[c] + k * W
                    hdr, px = (0, n.PKT_HDR[k]), (0, n.PKT_X[k])
                    nd(ch, bd + n.SHIM_BD_W, w, at, [1, W // n.VEC, n.TAPS, n.VEC], [0, n.VEC, D, 1], hdr)
                    nd(ch, bd + n.SHIM_BD_STATE_IN, state_in, at, [1, 1, n.STATE_ROWS, W], [0, 0, D, 1], hdr)
                    nd(ch, bd + n.SHIM_BD_X, x, at // 32 * n.X_UNIT_BYTES // 4, [L, 1, 1, W // 32 * n.X_UNIT_BYTES // 4],
                       [n.X_ROW_BYTES // 4, 0, 0, 1], px)
                ch, U = f"cm_shim_s2mm_{c}", n.COL_Y_WORDS[c]
                nd(ch, n.SHIM_BD_Y, y, n.COL_BASE[c] // 32 * n.MX_BLOCK_BYTES // 4, [L, 1, 1, n.CORES * U],
                   [n.Y_ROW_BYTES // 4, 0, 0, 1])
                nd(ch, n.SHIM_BD_STATE_OUT, state_out, n.COL_BASE[c] // 2, [n.STATE_ROWS, 2, n.CORES, U],
                   [D // 2, W // 2 - U, W // 2, 1], token=True)
            for c in range(n.COLS):
                npu_dma_wait(f"cm_shim_s2mm_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default conv1d/mxint8/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write conv1d_mxint8_params.hpp to PATH, not the design")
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
