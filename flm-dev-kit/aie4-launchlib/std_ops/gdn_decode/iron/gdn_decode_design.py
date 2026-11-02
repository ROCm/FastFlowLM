#
# gdn_decode/iron/gdn_decode_design.py -- the middle of a linear-attention
# layer for one decode token, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The gdn_decode design. It is the only place of the numbers.

  python3 gdn_decode_design.py [--config PATH]                 print the design (MLIR)
  python3 gdn_decode_design.py [--config PATH] --header PATH   write gdn_decode_params.hpp

The config (default gdn_decode/config.toml) has the model numbers. This file
adds the design numbers. The kernel (kernel/gdn_decode.cc) and the host
(host/gdn_decode_seq.hpp) include gdn_decode_params.hpp. Do not write its
numbers again in C++.

One call does conv1d + SiLU, the gated delta rule and the gated norm (see
README.md).

Floorplan: core r of column c does the v heads COL_HEAD0[c] + r + CORES i,
i < COL_NH[c]. Quad i of a column is the heads COL_HEAD0[c] + CORES i .. + 3.
Pair p (cores 2p, 2p + 1) has two v heads of a quad. They share one q, k
head. Per column:

  shim MM2S SHIM_MM2S_CORE0 / SHIM_MM2S_CORE3 --> core 0 / 3 S2MM CT_S2MM_W:
      ab_w, then the state slabs
  shim MM2S SHIM_MM2S_QK --> mem S2MM 1: the q|k rows of the column;
      ab_w and state of core 1 --> mem MM2S 0 --> core 1 S2MM CT_S2MM_W
  shim MM2S SHIM_MM2S_V --> mem S2MM 4: the v rows (+ z) of the column, x,
      ssm_norm; ab_w and state of core 2 --> mem MM2S 1 --> core 2
  mem MM2S 2 / 3 (pair 0 / 1) --> x, ssm_norm, the q|k and v rows of the
      pair --> S2MM CT_S2MM_IN of the two cores
  core r stream --> per head 4 S' slabs, then a tail (y, its share of the
      new conv state) --> mem S2MM 2, 3, 6, 7
  mem MM2S 9 --> per quad slab j of cores 0..3 in turn --> shim S2MM SHIM_S2MM_S
  mem MM2S 4 --> per quad y of cores 0..3, then the conv state shares
      --> shim S2MM SHIM_S2MM_TAIL

Locks (counting semaphores):
  core: w:  prod (init 1) and cons (init 0)
        s:  prod (init SLABS) and cons (init 0): the state slab ring
        in: prod (init 1) and cons (init 0)
  mem:  free and full for each buffer. A buffer with two readers has free
        init 2: the writer takes 2, each reader gives back 1.

The kernel does the core locks. The core body gives it the lock values
(CORE_LOCK_BASE + lock id). There is no RTP: the heads of a core are
constants, and the kernel waits for its inputs.

Each BD chain has the BDs of one launch and makes a ring of them. Thus each
launch starts at BD 0 and at slab slot 0. A core needs no ping-pong words.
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
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "D": (int, "Hidden size: bf16 in a row of x."),
    "V_HEADS": (int, "v heads."),
    "QK_HEADS": (int, "q, k heads. Two v heads share one q, k head."),
    "DK": (int, "Size of a q, k head."),
    "DV": (int, "Size of a v head."),
    "TAPS": (int, "Taps of the conv: rows of conv_w."),
    "L2_EPS": (float, "Epsilon of the l2 norm of q and k."),
    "RN_EPS": (float, "Epsilon of the gated rms norm."),
}

FIRST_ROW = 2  # array row of the first core

# Core DMA channels
CT_S2MM_W = 0   # ab_w, then the state slabs
CT_S2MM_IN = 1  # x, ssm_norm, the q|k and v rows

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_W_PROD, LOCK_W_CONS, LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS = range(6)


def make_numbers(config):
    n = Numbers("gdn_decode", "gdn_decode/iron/gdn_decode_design.py")
    n.load_config(config, CONFIG)
    assert n.TAPS == 4, "the kernel does 4 taps"
    assert n.DK == n.DV, "a q|k row and a v row of a pair have the same size"
    assert n.V_HEADS == 2 * n.QK_HEADS, "two v heads share one q, k head"
    n.add("Q_SCALE", float(bfloat16(1.0 / np.sqrt(n.DK))), "bf16(1 / sqrt(DK)): the scale of q.")
    n.add("LANES", 32, "fp32 in a vector: v rows of a state slab.")
    n.add("HEAD_SLABS", n.DV // n.LANES, "State slabs of a head.")
    n.add("SLAB_WORDS", n.DK * n.LANES, "fp32 in a state slab: [k DK][v LANES].")
    n.add("SLABS", 3, "Slab slots of the state ring of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    assert n.CORES == 4, "two pairs of cores in a column"
    assert n.V_HEADS % n.CORES == 0
    quads = n.V_HEADS // n.CORES
    nh = tuple(quads // n.COLS + (c < quads % n.COLS) for c in range(n.COLS))
    n.add("COL_NH", nh, "Heads of a core of column c (quads of the column).")
    n.add("COL_HEAD0", tuple(n.CORES * sum(nh[:c]) for c in range(n.COLS)), "First v head of column c.")
    n.add("NH_MAX", max(nh), "Most heads of a core.")
    assert n.NH_MAX <= n.LANES, "the decay and beta of the heads of a core fit in a vector"
    # ab_w record of a head (words): alpha | beta (bf16 [D] each), A, dt_bias, pad to 64 bytes
    n.add("ABW_A", n.D, "Word of A in an ab_w record.")
    n.add("ABW_DT", n.D + 1, "Word of dt_bias in an ab_w record.")
    n.add("ABW_WORDS", n.D + 16, "Words of the ab_w record of a head.")
    n.add("W_WORDS", n.NH_MAX * n.ABW_WORDS, "Words of the ab_w buffer of a core.")
    # Rows of a channel set: 256 channels (a q|k head, or the v of a pair)
    n.add("ROW_CH", 2 * n.DK, "bf16 in a row of a channel set.")
    n.add("STATE_ROWS", n.TAPS - 1, "Rows of the conv state.")
    n.add("ROW_RAW", 0, "Row of the raw row.")
    n.add("ROW_STATE", n.ROW_RAW + 1, "Row of the first conv state row.")
    n.add("ROW_W", 1 + n.STATE_ROWS, "Row of the first conv weight row.")
    n.add("QK_ROWS", 1 + n.STATE_ROWS + n.TAPS, "Rows of a q|k channel set: raw, state, w.")
    n.add("ROW_Z", n.QK_ROWS, "Row of z in a v channel set.")
    n.add("V_ROWS", n.QK_ROWS + 1, "Rows of a v channel set: raw, state, w, z.")
    # The input buffer of a core (words): x, ssm_norm, then the rows of each head
    n.add("X_WORDS", n.D // 2, "Words of x.")
    n.add("NORM_WORDS", n.DV // 2, "Words of ssm_norm.")
    n.add("IN_QK", n.X_WORDS + n.NORM_WORDS, "Word of the first q|k row in the input buffer.")
    n.add("IN_WORDS_MAX", n.IN_QK + n.NH_MAX * (n.QK_ROWS + n.V_ROWS) * n.ROW_CH // 2,
          "Words of the input buffer of a core.")
    # The stream tail of a head (words): y, then the share of the new conv state
    n.add("Y_WORDS", n.DV // 2, "Words of y of a head.")
    n.add("ST_WORDS", n.STATE_ROWS * n.ROW_CH // 2, "Words of the new conv state share of a head.")
    # Scratch of a core (words)
    n.add("SCR_AB", 0, "Scratch: a | b | A | dt_bias of the heads, fp32 [4][LANES].")
    n.add("SCR_DB", 4 * n.LANES, "Scratch: decay | beta, fp32 [2][LANES].")
    n.add("SCR_O", n.SCR_DB + 2 * n.LANES, "Scratch: o of a head, bf16 [DV].")
    n.add("SCR_QK", n.SCR_O + n.DV // 2, "Scratch: the conv of a q|k channel set, bf16 [ROW_CH].")
    n.add("SCR_V", n.SCR_QK + n.ROW_CH // 2, "Scratch: the conv of a v channel set, bf16 [ROW_CH].")
    n.add("SCR_Y", n.SCR_V + n.ROW_CH // 2, "Scratch: y of a head, bf16 [DV].")
    n.add("SCR_WORDS", n.SCR_Y + n.DV // 2, "Words of the scratch of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_CORE0", 0, "Shim MM2S channel: ab_w and state of core 0.")
    n.add("SHIM_MM2S_QK", 1, "Shim MM2S channel: q|k rows; ab_w and state of core 1.")
    n.add("SHIM_MM2S_V", 2, "Shim MM2S channel: v rows, z, x, ssm_norm; ab_w and state of core 2.")
    n.add("SHIM_MM2S_CORE3", 3, "Shim MM2S channel: ab_w and state of core 3.")
    n.add("SHIM_S2MM_TAIL", 0, "Shim S2MM channel: y and the new conv state.")
    n.add("SHIM_S2MM_S", 1, "Shim S2MM channel: the new state S.")
    return n


def design(n):
    w32 = np.int32
    in_ty = vector(n.IN_WORDS_MAX, w32)
    w_ty = vector(n.W_WORDS, w32)
    ring_ty = vector(n.SLABS * n.SLAB_WORDS, w32)
    scr_ty = vector(n.SCR_WORDS, w32)
    SW = n.SLAB_WORDS
    RW = n.ROW_CH // 2  # words of a row of a channel set
    XW = n.X_WORDS + n.NORM_WORDS

    # Mem tile DMA channels. From the cores (mem north 0..3) the mem switch
    # reaches S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7} only (AIE4 spec
    # Figure 6-7): 2, 3, 6, 7 is one match. MM2S 4 and 9 reach each south port.
    MT_S2MM_QK, MT_S2MM_V = 1, 4    # from the shim
    MT_MM2S_FEED = (0, 1)           # ab_w and state of core 1 / 2
    MT_MM2S_PAIR = (2, 3)           # x, ssm_norm and rows of pair p
    MT_S2MM_CORE = (2, 3, 6, 7)     # the stream of core r
    MT_MM2S_TAIL, MT_MM2S_S = 4, 9  # to the shim

    def core_tile(ct, c, r, gdn_decode):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        nh = n.COL_NH[c]
        in_words = XW + nh * (n.QK_ROWS + n.V_ROWS) * RW
        inb = buffer(ct, in_ty, name=f"gd_in_{tag}")
        w = buffer(ct, w_ty, name=f"gd_w_{tag}")
        ring = buffer(ct, ring_ty, name=f"gd_ring_{tag}")
        scr = buffer(ct, scr_ty, name=f"gd_scr_{tag}")

        w_prod = lock(ct, lock_id=LOCK_W_PROD, init=1)
        w_cons = lock(ct, lock_id=LOCK_W_CONS, init=0)
        s_prod = lock(ct, lock_id=LOCK_S_PROD, init=n.SLABS)
        s_cons = lock(ct, lock_id=LOCK_S_CONS, init=0)
        in_prod = lock(ct, lock_id=LOCK_IN_PROD, init=1)
        in_cons = lock(ct, lock_id=LOCK_IN_CONS, init=0)

        @core(ct, stack_size=4096)
        def _():
            for _ in range_(sys.maxsize):  # one iteration a launch
                gdn_decode(inb, w, ring, scr, constant(nh), constant(n.COL_HEAD0[c] + r),
                           *[constant(CORE_LOCK_BASE + i) for i in
                             (LOCK_W_PROD, LOCK_W_CONS, LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS)])

        @mem(ct)
        def _(block):
            # one launch: ab_w, then the n.HEAD_SLABS slabs of each head in the ring
            slabs = [Bd(ring, s_prod, s_cons, offset=(j % n.SLABS) * SW, length=SW)
                     for j in range(nh * n.HEAD_SLABS)]
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_W, [Bd(w, w_prod, w_cons, length=nh * n.ABW_WORDS)] + slabs),
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [Bd(inb, in_prod, in_cons, length=in_words)]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c."""
        nh = n.COL_NH[c]
        cores = range(n.CORES)

        def pair(readers=1):
            """(free, full) locks of a buffer with `readers` readers."""
            return lock(mt, init=readers), lock(mt, init=0)

        qkm = buffer(mt, vector(n.QK_ROWS * nh * RW * 2, w32), name=f"gd_mt_qk_{c}")
        vm = buffer(mt, vector(n.V_ROWS * nh * RW * 2, w32), name=f"gd_mt_v_{c}")
        xm = buffer(mt, vector(XW, w32), name=f"gd_mt_x_{c}")
        wm = [buffer(mt, w_ty, name=f"gd_mt_w{k}_{c}") for k in range(2)]
        fs = [[buffer(mt, vector(SW, w32), name=f"gd_mt_fs{k}_{i}_{c}") for i in range(2)] for k in range(2)]
        ss = [[buffer(mt, vector(SW, w32), name=f"gd_mt_ss{r}_{i}_{c}") for i in range(2)] for r in cores]
        tl = [buffer(mt, vector(n.Y_WORDS + n.ST_WORDS, w32), name=f"gd_mt_tail{r}_{c}") for r in cores]
        qk_lk, v_lk, x_lk = pair(2), pair(2), pair(2)  # each read by the two pairs
        w_lk = [pair() for _ in range(2)]
        fs_lk = [[pair() for _ in range(2)] for _ in range(2)]
        ss_lk = [[pair() for _ in range(2)] for _ in cores]
        tl_lk = [pair(2) for _ in cores]  # a tail is read in two parts: y, state

        def fill(b, lk, readers=1, **kw):
            return Bd(b, lk[0], lk[1], acquire_count=readers, release_count=readers, **kw)

        def drain(b, lk, **kw):
            return Bd(b, lk[1], lk[0], **kw)

        # ab_w and the slabs of core 1 / 2, for one launch
        feed_in = [[fill(wm[k], w_lk[k], length=nh * n.ABW_WORDS)] +
                   [fill(fs[k][j % 2], fs_lk[k][j % 2]) for j in range(nh * n.HEAD_SLABS)] for k in range(2)]
        feed_out = [[drain(wm[k], w_lk[k], length=nh * n.ABW_WORDS)] +
                    [drain(fs[k][j % 2], fs_lk[k][j % 2]) for j in range(nh * n.HEAD_SLABS)] for k in range(2)]
        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_QK, [fill(qkm, qk_lk, 2)] + feed_in[0]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [fill(vm, v_lk, 2), fill(xm, x_lk, 2)] + feed_in[1]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_FEED[0], feed_out[0]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_FEED[1], feed_out[1]),
        ]
        for p, channel in enumerate(MT_MM2S_PAIR):
            # the q|k head of the pair per quad, and its 2 v heads per quad
            qk_g = drain(qkm, qk_lk, offset=p * RW // 2, length=nh * n.QK_ROWS * RW,
                         sizes=(nh, n.QK_ROWS, 2, RW // 2), strides=(RW, nh * RW * 2, nh * RW, 1))
            v_g = drain(vm, v_lk, offset=p * RW, length=nh * n.V_ROWS * RW,
                        sizes=(nh, n.V_ROWS, RW), strides=(2 * RW, nh * RW * 2, 1))
            chains.append(Chain(DMAChannelDir.MM2S, channel, [drain(xm, x_lk), qk_g, v_g]))
        for r in cores:
            # per head: n.HEAD_SLABS slabs, then the tail
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_CORE[r],
                                [fill(ss[r][j % 2], ss_lk[r][j % 2]) for j in range(n.HEAD_SLABS)] +
                                [fill(tl[r], tl_lk[r], 2)]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_S,
                            [drain(ss[r][j % 2], ss_lk[r][j % 2]) for j in range(n.HEAD_SLABS) for r in cores]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_TAIL,
                            [drain(tl[r], tl_lk[r], length=n.Y_WORDS) for r in cores] +
                            [drain(tl[r], tl_lk[r], offset=n.Y_WORDS, length=n.ST_WORDS) for r in (0, 2, 1, 3)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        gdn_decode = external_func(
            "gdn_decode_core", inputs=[in_ty, w_ty, ring_ty, scr_ty] + [np.int32] * 8, link_with="gdn_decode.o")

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.CORES)] for c in range(n.COLS)]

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
            shim, mt, col = shims[c], mems[c], cores[c]
            for r in range(n.CORES):
                core_tile(col[r], c, r, gdn_decode)
            mem_tile(mt, c)

            dma_flow(shim, n.SHIM_MM2S_CORE0, col[0], CT_S2MM_W)
            dma_flow(shim, n.SHIM_MM2S_CORE3, col[3], CT_S2MM_W)
            dma_flow(shim, n.SHIM_MM2S_QK, mt, MT_S2MM_QK)
            dma_flow(shim, n.SHIM_MM2S_V, mt, MT_S2MM_V)
            dma_flow(mt, MT_MM2S_FEED[0], col[1], CT_S2MM_W)
            dma_flow(mt, MT_MM2S_FEED[1], col[2], CT_S2MM_W)
            for r in range(n.CORES):
                dma_flow(mt, MT_MM2S_PAIR[r // 2], col[r], CT_S2MM_IN)
                flow(col[r], WireBundle.Core, 0, mt, WireBundle.DMA, MT_S2MM_CORE[r])
            dma_flow(mt, MT_MM2S_TAIL, shim, n.SHIM_S2MM_TAIL)
            dma_flow(mt, MT_MM2S_S, shim, n.SHIM_S2MM_S)

        # The host makes the sequence (host/gdn_decode_seq.hpp). With no
        # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
        # empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default gdn_decode/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write gdn_decode_params.hpp to PATH, not the design")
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
