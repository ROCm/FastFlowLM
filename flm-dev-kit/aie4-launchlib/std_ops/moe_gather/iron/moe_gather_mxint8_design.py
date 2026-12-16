#
# moe_gather/mxint8/iron/moe_gather_mxint8_design.py -- the prefill MoE's gather on the NPU.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The moe_gather_mxint8 design.

  python3 moe_gather_mxint8_design.py [--config PATH]                 print the design (MLIR)
  python3 moe_gather_mxint8_design.py [--config PATH] --header PATH   write moe_gather_mxint8_params.hpp

  pool set q (SET_ROWS rows) = x[tok_q,0], .., x[tok_q,7]   for the sets q of the table

x: the post-attention norm rows (by token, MX33); pool: the expert jobs' rows (MX33).
A row is D / 32 MX33 blocks (33 B: [E8M0][32 int8]); the core never reads the bytes. Both are
read and written at data-dependent rows, so one core a column (row FIRST_ROW)
writes the shim BD addresses itself and pushes them (control packets, id CTRL_ID,
to the shim's TileControl); the sets pass through it.

Per column, its table (TAB_COL_WORDS int32): header [sets n, scratch set], then per
set [pool set, SET_ROWS tokens]. Iteration i = 0 .. n:
  1. steer set i (i < n): the addresses of shim MM2S SHIM_SRC BDs SRC_BD0 + SET_ROWS (i % 2)
     + s (chained, one packet each), then one push of the set's first BD: its rows
     come to core S2MM 0, slot i % 2 of the core's two set slots;
  2. send set i - 1 (i > 0; iteration 0: one set of nothing to the scratch set):
     the address of shim S2MM SHIM_DST BD DST_BD0 + i % DST_RING, its push (the
     last asks a token: the sequence waits for it), then the set's rows (DATA_ID).
The sets of a column are thus pipelined one deep: set i's 8 reads are in flight
while set i - 1 goes out. A ring BD of SHIM_DST is rewritten DST_RING sets after
its use.

Core MM2S chain (packets): cw[0..SET_ROWS-1] (send -> a), cp, dcw, dcp (a -> ctrl_free),
then the set (fwd -> in_prod): one BD with BD iteration 2 over the two slots,
starting at slot 1 (the scratch set of iteration 0 reads slot 1 while set 0 fills
slot 0). Core S2MM 0: one BD, iteration 2 from slot 0 (in_prod -> in_cons);
in_prod starts at 1: the scratch set gives the second slot.
"""

import argparse
import os
import sys

import numpy as np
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
    packetflow,
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

CONFIG = {
    "D": (int, "Hidden size: values in a row of x and of the pool (MX33: 33 B a block of 32)."),
    "SETS": (int, "The most sets of one column in one call (the column's table is in L1)."),
}

FIRST_ROW = 2
CT_S2MM_SRC, CT_S2MM_TAB, CT_MM2S = 0, 1, 0
# Core lock ids (the kernel gets CORE_LOCK_BASE + id)
(LOCK_IN_PROD, LOCK_IN_CONS, LOCK_TAB_PROD, LOCK_TAB_CONS, LOCK_SEND, LOCK_A, LOCK_CTRL_FREE, LOCK_FWD,
 LOCK_RTP) = range(9)


def make_numbers(config):
    n = Numbers("moe_gather_mxint8", "moe_gather/iron/moe_gather_mxint8_design.py")
    n.load_config(config, CONFIG)
    if n.D % 128:
        sys.exit(f"moe_gather_mxint8: D = {n.D} is not a multiple of 128 (an MX33 row must be whole 32-bit words)")
    n.add("BLK", 32, "Values in an MX33 block (33 B: [E8M0][32 int8]).")
    n.add("ROW_BYTES", n.D // 32 * 33, "Bytes in an MX33 row.")
    n.add("ROW_WORDS", n.D // 128 * 33, "32-bit words in an MX33 row.")

    n.add("SET_ROWS", 8, "Rows of a set: the chained BDs of one push.")
    n.add("SET_WORDS", 1 + n.SET_ROWS, "int32 of a set in the table: its pool set, then its tokens.")
    n.add("HDR_WORDS", 2, "int32 of a column's table header.")
    n.add("HDR_SETS", 0, "Header word: the column's sets n (at least 1).")
    n.add("HDR_SCRATCH", 1, "Header word: the pool set that takes iteration 0's set of nothing.")
    n.add("TAB_COL_WORDS", n.HDR_WORDS + n.SETS * n.SET_WORDS, "int32 of a column's table.")
    n.add("SRC_BD0", 16, "The first steered shim MM2S BD: 2 sets of SET_ROWS (16..31: MM2S 2/3, S2MM 1).")
    n.add("DST_BD0", 8, "The first steered shim S2MM BD (0..15: MM2S 0/1, S2MM 0).")
    n.add("DST_RING", 8, "Shim S2MM BDs the core rewrites in turn.")
    n.add("BD_TAB", 0, "Shim MM2S SHIM_TAB BD of the table.")
    n.add("CTRL_ID", 16, "Packet id of the control packets to the shim.")
    n.add("DATA_ID", 17, "Packet id of the sets to the shim S2MM.")
    n.add("CTRL_WRITE_WORDS", 3, "A BD address packet: control word, address high, address low.")
    n.add("CTRL_PUSH_WORDS", 2, "A queue push packet: control word, queue word.")
    n.add("RTP_IDX_SRC_LO", 0, "The patched DDR address of BD SRC_BD0 (x row 0), low word.")
    n.add("RTP_IDX_SRC_HI", 1, "High word.")
    n.add("RTP_IDX_DST_LO", 2, "The patched DDR address of BD DST_BD0 (pool row 0), low word.")
    n.add("RTP_IDX_DST_HI", 3, "High word.")
    n.add("RTP_IDX_SRC_BD", 4, "Shim-local byte address of word 0 of BD SRC_BD0.")
    n.add("RTP_IDX_DST_BD", 5, "Shim-local byte address of word 0 of BD DST_BD0.")
    n.add("RTP_IDX_BD_STRIDE", 6, "Bytes from one shim BD to the next.")
    n.add("RTP_IDX_SRC_QUEUE", 7, "Shim-local byte address of the MM2S SHIM_SRC queue.")
    n.add("RTP_IDX_DST_QUEUE", 8, "Shim-local byte address of the S2MM SHIM_DST queue.")
    n.add("RTP_LEN", 9, "int32 in the RTP buffer.")
    n.add("RTP_BUF_NAME", "mg_rtp", "The RTP buffer of column c is <RTP_BUF_NAME>_<c>_0.")
    n.add("RTP_LOCK_NAME", "mg_rtp_lock", "The RTP lock of column c is <RTP_LOCK_NAME>_<c>_0.")
    n.add("COLS", 3, "Columns of the design.")
    n.add("SHIM_TAB", 0, "Shim MM2S channel of the table.")
    n.add("SHIM_SRC", 2, "Shim MM2S channel of the steered x rows.")
    n.add("SHIM_DST", 0, "Shim S2MM channel of the steered pool sets.")
    return n


def design(n):
    set_words = n.SET_ROWS * n.ROW_WORDS
    slot_stride = max(set_words, 8192) if 32768 + 4 * (max(set_words, 8192) + set_words) <= 131072 else set_words
    sets_addr = 32768 if 32768 + 4 * (slot_stride + set_words) <= 131072 else None
    sets_ty = vector(slot_stride + set_words, np.int32)
    tab_ty = vector(n.TAB_COL_WORDS, np.int32)
    cw_ty = vector(n.CTRL_WRITE_WORDS, np.int32)
    cp_ty = vector(n.CTRL_PUSH_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)

    def core_tile(ct, c, kernel):
        tag = f"{c}"
        sets = (buffer(ct, sets_ty, name=f"mg_sets_{tag}", address=sets_addr)
                if sets_addr is not None else buffer(ct, sets_ty, name=f"mg_sets_{tag}"))
        tab = buffer(ct, tab_ty, name=f"mg_tab_{tag}", mem_bank=0)
        cw = [buffer(ct, cw_ty, name=f"mg_cw{s}_{tag}", mem_bank=0) for s in range(n.SET_ROWS)]
        cp = buffer(ct, cp_ty, name=f"mg_cp_{tag}", mem_bank=0)
        dcw = buffer(ct, cw_ty, name=f"mg_dcw_{tag}", mem_bank=0)
        dcp = buffer(ct, cp_ty, name=f"mg_dcp_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, 0), mem_bank=0)
        in_prod, in_cons = lock(ct, lock_id=LOCK_IN_PROD, init=1), lock(ct, lock_id=LOCK_IN_CONS, init=0)
        tab_prod, tab_cons = lock(ct, lock_id=LOCK_TAB_PROD, init=1), lock(ct, lock_id=LOCK_TAB_CONS, init=0)
        send, a = lock(ct, lock_id=LOCK_SEND, init=0), lock(ct, lock_id=LOCK_A, init=0)
        ctrl_free = lock(ct, lock_id=LOCK_CTRL_FREE, init=1)
        fwd = lock(ct, lock_id=LOCK_FWD, init=0)
        rtp_lock = lock(ct, lock_id=LOCK_RTP, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, 0))

        @core(ct, stack_size=1024)
        def _():
            for _ in range_(sys.maxsize):  # one iteration a call
                acquire(rtp_lock)
                kernel(tab, *cw, cp, dcw, dcp, rtp,
                       *[constant(CORE_LOCK_BASE + i) for i in (LOCK_IN_CONS, LOCK_TAB_PROD, LOCK_TAB_CONS,
                                                                LOCK_SEND, LOCK_CTRL_FREE, LOCK_FWD)])

        @mem(ct)
        def _(block):
            mm2s = [Bd(cw[0], send, a, packet=(0, n.CTRL_ID))]
            mm2s += [Bd(cw[s], None, None, packet=(0, n.CTRL_ID)) for s in range(1, n.SET_ROWS)]
            mm2s += [Bd(cp, None, None, packet=(0, n.CTRL_ID)),
                     Bd(dcw, None, None, packet=(0, n.CTRL_ID)),
                     Bd(dcp, a, ctrl_free, packet=(0, n.CTRL_ID)),
                     Bd(sets, fwd, in_prod, length=set_words, packet=(0, n.DATA_ID), iteration=(2, slot_stride, 1))]
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_SRC,
                      [Bd(sets, in_prod, in_cons, length=set_words, iteration=(2, slot_stride, 0))]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_TAB, [Bd(tab, tab_prod, tab_cons)]),
                Chain(DMAChannelDir.MM2S, CT_MM2S, mm2s),
            ])

    @device(AIEDevice.npu3)
    def _():
        kernel = external_func(
            "moe_gather_sets",
            inputs=[tab_ty] + [cw_ty] * n.SET_ROWS + [cp_ty, cw_ty, cp_ty, rtp_ty] + [np.int32] * 6,
            link_with="moe_gather.o")
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + k) for k in range(4)] for c in range(n.COLS)]
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)
        for c in range(n.COLS):
            ct = cores[c][0]
            core_tile(ct, c, kernel)
            dma_flow(shims[c], n.SHIM_SRC, ct, CT_S2MM_SRC)
            dma_flow(shims[c], n.SHIM_TAB, ct, CT_S2MM_TAB)
            packetflow(n.CTRL_ID, ct, WireBundle.DMA, CT_MM2S,
                       [{"dest": shims[c], "port": WireBundle.TileControl, "channel": 0}], keep_pkt_header=False)
            packetflow(n.DATA_ID, ct, WireBundle.DMA, CT_MM2S,
                       [{"dest": shims[c], "port": WireBundle.DMA, "channel": n.SHIM_DST}], keep_pkt_header=False)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH")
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
