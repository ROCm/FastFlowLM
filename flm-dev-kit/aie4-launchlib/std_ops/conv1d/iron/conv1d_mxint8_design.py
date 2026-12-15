#
# conv1d/iron/conv1d_mxint8_design.py -- causal depthwise conv1d (+ SiLU) on the 12 cores of npu3,
# MX33 x in, MX33 y out.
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

The config (default conv1d/config.toml) has the model numbers: D, TAPS, ACTIVATION.

y[t][c] = act(sum_k w[k][c] xs[t + k][c]), xs = [state (STATE_ROWS rows); x]. w, state bf16.
x is MX33 (OCP MXINT8, block 32 along the channels, 33 B a block [E8M0][32 int8]): an x row is D / 32 blocks
(X_ROW_BYTES). The core makes each x row bf16 (exact: an int8 times 2^E fits bf16) with an identity MX MMAC.
y is MX33 (OCP MXINT8, block 32 along the channels, 33 B a block [E8M0][32 int8]): a y row is D / 32 blocks
(Y_ROW_BYTES), the qkv row of gdn_prefill_mxint8. The core quantizes the fp32 y in its output stream port
(put_ms_v32mxint8_ebs32; no bf16 step, no L1 y bounce).
The last STATE_ROWS rows of xs go out as the new state (bf16, [STATE_ROWS][D]).

COLS columns, CORES cores each. Core k of column c does COL_WIDTH[c] channels from COL_BASE[c] + k * COL_WIDTH[c].
COL_WIDTH is a multiple of 128 channels (4 MX33 blocks = 132 B = 33 words): an x or y band of a core is a whole
number of 32-bit words, so the mem tile and the shim place it linearly across Dual-AXI Shim channels. Per column:

  DDR w, state --shim MM2S 1 (AXI 0)--> mem S2MM 1 -> mem MM2S 5 (w transposed, PKT_HDR[k]) -> core k S2MM CT_S2MM_HDR
  DDR x (MX33) --shim MM2S 0 (AXI 0)--> mem S2MM 0 -> mem MM2S k -> core k S2MM CT_S2MM_X (RING x row slots)
  core k output stream (put_ms) --> mem S2MM MT_S2MM_Y[k] (MT_SLOTS slots of Y_UNIT bytes)
       L y rows (MX33, Y_UNIT bytes each), then 2 STATE_ROWS state pieces (bf16 bytes, Y_UNIT each)
  mem MM2S MT_MM2S_Y --> the units of cores 0 .. 3 in turn --> shim S2MM 1 (AXI 1)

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
OPTIONAL_CONFIG = {
    "DILATION": (int, 1, "Tap spacing (dilation) of the conv in tokens (1 = contiguous)."),
}

ACTIVATIONS = ("none", "silu")  # the value of ACT is the index

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 4   # mem tile slots for each core (x in and y out)
MX_BLOCK = 32  # values of an MX33 block
MX_BLOCK_BYTES = 33  # OCP MX33: [E8M0][32 int8] = 33 B a 32-channel block
CH_UNIT = 128        # channels of a core band step: 4 MX33 blocks = 132 B = 33 words
ID_BYTES = 32 * 132  # the identity MX matrix of the dequant (32 staged units of 132 B)

# Core DMA channels
CT_S2MM_HDR = 0  # w, then st (bf16)
CT_S2MM_X = 1    # the x ring (MX33)

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_X_PROD, LOCK_X_CONS, LOCK_H_PROD, LOCK_H_CONS = range(4)


def make_numbers(config):
    n = Numbers("conv1d_mxint8", "conv1d/iron/conv1d_mxint8_design.py")
    if not hasattr(n, "PKG_NAME"):
        n.add("PKG_NAME", "conv1d_mxint8", "Package instance name under the images/ root.")
    n.load_config(config, CONFIG, optional=OPTIONAL_CONFIG)
    assert n.TAPS >= 2, f"TAPS {n.TAPS} must be >= 2"
    assert n.DILATION >= 1, f"DILATION {n.DILATION} must be >= 1"
    assert n.ACTIVATION in ACTIVATIONS, f"ACTIVATION {n.ACTIVATION!r} is not one of {ACTIVATIONS}"
    n.add("ACT_NONE", ACTIVATIONS.index("none"), "ACT: y is the conv sum, quantized to MX33.")
    n.add("ACT_SILU", ACTIVATIONS.index("silu"), "ACT: y = silu(the conv sum), quantized to MX33.")
    n.add("ACT", ACTIVATIONS.index(n.ACTIVATION), "The function after the conv (ACT_NONE or ACT_SILU), from ACTIVATION.")
    n.add("STATE_ROWS", (n.TAPS - 1) * n.DILATION, "Rows of the state: (TAPS - 1) * DILATION.")
    n.add("VEC", 32, "bf16 in a kernel step (one MX33 block).")
    n.add("RING", 8, "x row slots (MX33) of the input ring of a core.")
    n.add("STEP_ROWS", 4, "Rows of a kernel step: rows of the fp32 work buffers.")
    xb_need = n.STATE_ROWS + n.STEP_ROWS
    xb_rows = ((xb_need + n.RING - 1) // n.RING) * n.RING
    n.add("XB", xb_rows, "bf16 rows of the kernel's own ring (multiple of RING, >= STATE_ROWS + STEP_ROWS).")
    n.add("XB_OFF", (4 - n.STATE_ROWS % 4) & 3, "Slot offset in xb so x(STATE_ROWS + 4j) starts on a 4-row boundary.")
    assert n.XB >= n.STATE_ROWS + n.STEP_ROWS
    assert n.XB % n.RING == 0 and n.RING >= n.STEP_ROWS, "one step table of XB / 4 covers both ring and xb"
    assert 2 + n.RING <= 16, "a core tile has 16 BDs: 2 hdr, RING x (y goes out on MS0)"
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
    n.add("MX_BLOCK_BYTES", MX_BLOCK_BYTES, "Bytes of an MX33 block: [E8M0][32 int8] = 33 B.")
    n.add("Y_ROW_BYTES", n.D // MX_BLOCK * MX_BLOCK_BYTES, "Bytes of a y row (D / 32 MX33 blocks of 33 B).")
    n.add("X_ROW_BYTES", n.D // MX_BLOCK * MX_BLOCK_BYTES, "Bytes of an x row (D / 32 MX33 blocks of 33 B).")
    xs_max = max(width) // MX_BLOCK * MX_BLOCK_BYTES
    n.add("XS_MAX", xs_max, "Bytes of the largest x slot (an x band of a core, 4 B aligned).")
    n.add("RING_BYTES", ((n.RING * xs_max + 128 + 63) // 64) * 64,
          "Bytes of the L1 x ring buffer (contiguous xs slots + 128 B FIFO guard).")
    n.add("ID_BYTES", ID_BYTES, "Bytes of the identity MX matrix of the dequant.")
    banks = (
        ("Bank 0 (s + st + rtp + pp)", n.STEP_ROWS * n.W_MAX * 4 + n.STATE_ROWS * n.W_MAX * 2 + 64, 32768),
        ("Bank 1 (xb)", n.XB * n.W_MAX * 2, 32768),
        ("Bank 2 (ring + w)", n.RING_BYTES + n.TAPS * n.W_MAX * 2, 32768),
        ("Bank 3 (d + ident + stack)", n.STEP_ROWS * n.W_MAX * 4 + ID_BYTES + 2048, 32768),
    )
    for bname, used, cap in banks:
        if used > cap:
            sys.exit(f"conv1d_mxint8: {bname} needs {used} B > {cap} B (D={n.D}, TAPS={n.TAPS}, DILATION={n.DILATION}, XB={n.XB})")
    col_y_words = tuple(w // MX_BLOCK * MX_BLOCK_BYTES // 4 for w in width)
    n.add("COL_Y_WORDS", col_y_words,
          "32-bit words of an x/y band of a core of column c (33 * W / 128), or one state piece.")
    n.add("Y_UNIT_MAX", max(col_y_words) * 4, "Bytes of the largest x/y unit (mem tile slot).")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the x rows processed in this launch.")
    n.add("RTP_IDX_VALID", 1, "Index in the RTP buffer: valid token count (state_out captured at row valid).")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "cm_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_RING", 0, "Index in the ping-pong buffer: the x ring slot of the next x row.")
    n.add("PP_IDX_ID", 1, "Index in the ping-pong buffer: not 0 when the identity bytes of the dequant are built.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Dual-AXI shim split: SHIM_MM2S_X = 0 and SHIM_MM2S_HDR = 1 on AXI-MM Intf 0 (BDs 0..15)
    # and SHIM_S2MM_Y = 1 on AXI-MM Intf 1 (BDs 16..31).
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of the x rows (AXI-MM Intf 0, 4 U words a row).")
    n.add("SHIM_MM2S_HDR", 1, "Shim MM2S channel of w and state_in (AXI-MM Intf 0, 4 W bf16 a row).")
    n.add("SHIM_S2MM_Y", 1, "Shim S2MM channel of y and state_out (AXI-MM Intf 1, 4 U words a row).")
    n.add("PKT_HDR", (8, 9, 10, 11), "Packet id of w and state_in of core k (mem MM2S to core S2MM CT_S2MM_HDR).")
    n.add("SHIM_BD_X", 0, "Shim BD of the x rows, on SHIM_MM2S_X (AXI-MM Intf 0).")
    n.add("SHIM_BD_W", 1, "Shim BD of w, on SHIM_MM2S_HDR (AXI-MM Intf 0).")
    n.add("SHIM_BD_STATE_IN", 2, "Shim BD of state_in, on SHIM_MM2S_HDR (AXI-MM Intf 0).")
    n.add("SHIM_BD_Y", 16, "Shim BD of the y rows, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    n.add("SHIM_BD_STATE_OUT", 17, "Shim BD of state_out, on SHIM_S2MM_Y (AXI-MM Intf 1, BDs 16..31).")
    # make trace
    n.add("TRACE_L", 256, "L of the traced call (host/trace_conv1d_mxint8.cpp).")
    return n


def design(n, trace_size=0):
    ring_ty = vector(n.RING_BYTES, np.int8)
    xb_ty = vector(n.XB * n.W_MAX, bfloat16)
    w_ty = vector(n.TAPS * n.W_MAX, bfloat16)
    st_ty = vector(n.STATE_ROWS * n.W_MAX, bfloat16)
    id_ty = vector(n.ID_BYTES, np.int8)
    unit_ty = vector(n.Y_UNIT_MAX // 4, np.int32)
    work_ty = vector(n.STEP_ROWS * n.W_MAX, np.float32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    MT_S2MM_X = 0
    MT_S2MM_HDR = 1
    MT_MM2S_X = (0, 1, 2, 3)
    MT_S2MM_Y = (2, 3, 6, 7)  # MS0 stream of core k
    MT_MM2S_Y = 4             # the units of the 4 cores in turn (reaches south port 1: shim S2MM 1)
    MT_MM2S_HDR = 5           # transposed w + state_in packets to cores 0..3

    def core_tile(ct, c, k, conv1d_core, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        width = n.COL_WIDTH[c]
        xs = width // MX_BLOCK * MX_BLOCK_BYTES  # bytes of an x slot (132 B * width / 128)
        # Disjoint L1 banks across every hot loop:
        #   Bank 0: s, st   (cv_conv4 writes s; rcy_deq_put reads s)
        #   Bank 1: xb      (cv_conv4 reads xb; rcy_deq_put writes xb)
        #   Bank 2: ring, w (cv_conv4 reads w; rcy_deq_put pops ring)
        #   Bank 3: d, ident (+ stack; pass_d writes d; rcy_deq_put reads d)
        s = buffer(ct, work_ty, name=f"cm_s_{tag}", mem_bank=0)
        st = buffer(ct, st_ty, name=f"cm_st_{tag}", mem_bank=0)
        xb = buffer(ct, xb_ty, name=f"cm_xb_{tag}", mem_bank=1)
        ring = buffer(ct, ring_ty, name=f"cm_ring_{tag}", mem_bank=2)
        w = buffer(ct, w_ty, name=f"cm_w_{tag}", mem_bank=2)
        d = buffer(ct, work_ty, name=f"cm_d_{tag}", mem_bank=3)
        ident = buffer(ct, id_ty, name=f"cm_id_{tag}", mem_bank=3)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, k), mem_bank=0)
        pp = buffer(ct, pp_ty, name=f"cm_pp_{tag}", mem_bank=0)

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
        """The mem tile of column c: fans out linear w, state_in and MX33 x rows to the 4 cores,
        and merges the 4 cores' MX33 MS0 y / state_out units into 4 U output runs in disjoint banks."""
        width = n.COL_WIDTH[c]
        u_words = n.COL_Y_WORDS[c]
        cores = range(n.CORES)
        mt_step = 131264  # 128 KiB + 192 B (coprime to 24 64-B banks)
        mt_sub = 4160     # 65 * 64 B (coprime to 24 64-B banks)
        mt_x = [[buffer(mt, unit_ty, name=f"cm_mt_x{k}_{i}_{c}", address=i * mt_step + k * mt_sub)
                 for i in range(MT_SLOTS)] for k in cores]
        mt_y = [[buffer(mt, unit_ty, name=f"cm_mt_y{k}_{i}_{c}", address=(MT_SLOTS + i) * mt_step + k * mt_sub)
                 for i in range(MT_SLOTS)] for k in cores]
        mt_w = [buffer(mt, vector(n.TAPS * width, bfloat16), name=f"cm_mt_w{k}_{c}",
                       address=(2 * MT_SLOTS + k) * mt_step) for k in cores]
        mt_st = [buffer(mt, vector(n.STATE_ROWS * width, bfloat16), name=f"cm_mt_st{k}_{c}",
                        address=(2 * MT_SLOTS + n.CORES + k) * mt_step) for k in cores]
        w_free = [lock(mt, init=1) for _ in cores]
        w_full = [lock(mt, init=0) for _ in cores]
        st_free = [lock(mt, init=1) for _ in cores]
        st_full = [lock(mt, init=0) for _ in cores]
        x_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        x_full = [lock(mt, init=0) for _ in cores]
        y_free = [lock(mt, init=MT_SLOTS) for _ in cores]
        y_full = [lock(mt, init=0) for _ in cores]

        hdr_s2mm = ([Bd(mt_w[k], w_free[k], w_full[k], length=n.TAPS * width) for k in cores]
                    + [Bd(mt_st[k], st_free[k], st_full[k], length=n.STATE_ROWS * width) for k in cores])
        hdr_mm2s = ([Bd(mt_w[k], w_full[k], w_free[k], length=n.TAPS * width,
                        sizes=(width // n.VEC, n.TAPS, n.VEC), strides=(n.VEC, width, 1),
                        packet=(0, n.PKT_HDR[k])) for k in cores]
                    + [Bd(mt_st[k], st_full[k], st_free[k], length=n.STATE_ROWS * width,
                          packet=(0, n.PKT_HDR[k])) for k in cores])

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_X,
                  [Bd(mt_x[k][i], x_free[k], x_full[k], length=u_words) for i in range(MT_SLOTS) for k in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_HDR, hdr_s2mm),
            Chain(DMAChannelDir.MM2S, MT_MM2S_HDR, hdr_mm2s),
            Chain(DMAChannelDir.MM2S, MT_MM2S_Y,
                  [Bd(mt_y[k][i], y_full[k], y_free[k], length=u_words) for i in range(MT_SLOTS) for k in cores]),
        ]
        for k in cores:
            chains += [
                Chain(DMAChannelDir.MM2S, MT_MM2S_X[k],
                      [Bd(mt_x[k][i], x_full[k], x_free[k], length=u_words) for i in range(MT_SLOTS)]),
                Chain(DMAChannelDir.S2MM, MT_S2MM_Y[k],
                      [Bd(mt_y[k][i], y_free[k], y_full[k], length=u_words) for i in range(MT_SLOTS)]),
            ]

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

            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_MM2S_HDR, mems[c], MT_S2MM_HDR)
            for k in range(n.CORES):
                packetflow(n.PKT_HDR[k], mems[c], WireBundle.DMA, MT_MM2S_HDR,
                           [{"dest": cores[c][k], "port": WireBundle.DMA, "channel": CT_S2MM_HDR}])
                dma_flow(mems[c], MT_MM2S_X[k], cores[c][k], CT_S2MM_X)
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
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. Data packets use ids 8..11,
        # the token flows 0..COLS-1. Mem tile unit: S2MM y of core 0, MM2S of y.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_Y[0], MT_MM2S_Y), first_packet_id=16)
        L, D = n.TRACE_L, n.D
        for c in range(n.COLS):
            shim_dma_allocation(f"cm_shim_mm2s_x_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_X)
            shim_dma_allocation(f"cm_shim_mm2s_hdr_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_HDR)
            shim_dma_allocation(f"cm_shim_s2mm_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_Y)

        @runtime_sequence(vector(L * n.X_ROW_BYTES // 4, np.int32), vector(n.TAPS * D, bfloat16),
                          vector(n.STATE_ROWS * D, bfloat16), vector(L * n.Y_ROW_BYTES // 4, np.int32),
                          vector(n.STATE_ROWS * D // 2, np.int32))
        def sequence(x, w, state_in, y, state_out):
            def nd(ch, bd, mem, offset, sizes, strides, token=False):
                """One shim BD: sizes / strides [d3, d2, d1, d0] (the 5-entry form: repeat 1 in front)."""
                npu_dma_memcpy_nd(metadata=ch, bd_id=bd, mem=mem, offsets=[0, 0, 0, 0, offset], sizes=[1] + sizes,
                                  strides=[0] + strides, issue_token=token)

            ptrace.start_traces(trace_size, traces)
            for c in range(n.COLS):  # the RTP words before the first push
                for k in range(n.CORES):
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_ROW_COUNT, L)
                    npu_rtp_write(core_name(n.RTP_BUF_NAME, c, k), n.RTP_IDX_VALID, L)
            for c in range(n.COLS):
                W, U = n.COL_WIDTH[c], n.COL_Y_WORDS[c]
                at = n.COL_BASE[c]
                ch_hdr, ch_x, ch_y = f"cm_shim_mm2s_hdr_{c}", f"cm_shim_mm2s_x_{c}", f"cm_shim_s2mm_{c}"
                nd(ch_hdr, n.SHIM_BD_W, w, at, [1, n.CORES, n.TAPS, W], [0, W, D, 1])
                nd(ch_hdr, n.SHIM_BD_STATE_IN, state_in, at, [1, n.CORES, n.STATE_ROWS, W], [0, W, D, 1])
                nd(ch_x, n.SHIM_BD_X, x, at // 32 * n.MX_BLOCK_BYTES // 4, [L, 1, 1, n.CORES * U],
                   [n.X_ROW_BYTES // 4, 0, 0, 1])
                nd(ch_y, n.SHIM_BD_Y, y, at // 32 * n.MX_BLOCK_BYTES // 4, [L, 1, 1, n.CORES * U],
                   [n.Y_ROW_BYTES // 4, 0, 0, 1], token=True)
                nd(ch_y, n.SHIM_BD_STATE_OUT, state_out, at // 2, [n.STATE_ROWS, 2, n.CORES, U],
                   [D // 2, W // 2 - U, W // 2, 1], token=True)
            for c in range(n.COLS):
                npu_dma_wait(f"cm_shim_s2mm_{c}")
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
