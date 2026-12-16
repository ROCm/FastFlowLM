#
# moe_route/iron/moe_route_design.py -- the top-k experts of each row and their
# softmax, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The moe_route design. It is the only place of the numbers.

  python3 moe_route_design.py [--config PATH]                 print the design (MLIR)
  python3 moe_route_design.py [--config PATH] --header PATH   write moe_route_params.hpp
  python3 moe_route_design.py [--config PATH] --trace-size N  the `make trace` build: no launch
                                                              routes, the trace units of column 0,
                                                              and a runtime sequence of one call

The config (default moe_route/config.toml) has the model numbers: EXPERTS,
TOP_K. This file adds the design numbers. The kernel (kernel/moe_route.cc)
and the host (host/moe_route_seq.hpp) include moe_route_params.hpp. Do not
write its numbers again in C++.

A core does one block of BLOCK_ROWS rows a step. For each row of the block,
it finds the TOP_K largest logits of EXPERTS (largest first; of equal logits
the lower expert first) and their softmax. The out row of a row is
OUT_WORDS 32-bit words: TOP_K expert ids (int32), then TOP_K weights (fp32).

COLS columns, CORES cores each. Per column:

  DDR logits --shim MM2S SHIM_MM2S_IN + q--> mem S2MM q (in blocks of the cores 2q, 2q + 1)
  mem MM2S k --> core k S2MM 0
  core k MM2S 0 --> mem S2MM IN_STREAMS + k --> mem MM2S CORES (cores in turn) --> shim S2MM SHIM_S2MM_OUT

Only shim MM2S 0 and 1 are on the fast network (2 and 3 are on the 32-bit
one): two in streams feed the four cores through the mem tile.

The core DMAs do the transposes. The in block arrives as [row][word]; the
core S2MM writes it as [word pair][row][2 words], so that a bf16 vector of
VLANES = 64 lanes has 4 experts of each of 16 rows (lane 4r + q = expert
4 pair + q). The innermost dimension of a tile BD is always linear (KB spec
3.5.6: D0 has no step; aiecc also drops a dimension of size 1), thus the
transpose moves pairs of words. The core MM2S reads the out block, which the
kernel wrote as [word pair][row][2 words], as [row][word].

Core L1 (4 banks of 32 KB): the level loop of the kernel stores a vector one cycle before it loads one, and a bank
takes 2 cycles for it (measured: a stall of 1 cycle each). Thus the values go from tx0 to tx1 to tx0 ... (level k
reads the buffer that level k - 1 wrote), and the 4 buffers of a level are in different banks: tx0 bank 2, tx1 bank 1,
ti and tab bank 3 (the loop reads the experts from ti and writes them to ti: one load and one store 2 cycles apart),
in0 and the stack bank 0, in1 bank 1, out bank 2 (numbers: NOTES.md).

Locks (counting semaphores):
  core: in, out: prod (init 2: two slots) and cons (init 0)
  mem:  in:  free (init SLOTS) and full (init 0) per core
        out: free (init SLOTS) and full (init 0) per core

The core does blocks for all time: it has no RTP. The host gives each core
of a used column the same count of blocks (spare blocks, if necessary), thus
the mem tile can take the out blocks of the cores in turn.

Ping-pong: each core has PP_LEN int32 words, one for each of in and out
(PP_IDX_IN, PP_IDX_OUT). A word is the slot (0 or 1) of the next buffer. The
kernel reads the word, uses that slot, then flips the word. The core sets the
words to 0 (zero_int32) one time, before its loop: the BD chains also start
at slot 0 only when the DMA starts.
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
    memtile_dma,
    packetflow,
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, acquire, dma_chains, dma_flow, release, vector

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "EXPERTS": (int, "Experts: the router logits of a row that the op reads (bf16)."),
    "TOP_K": (int, "Experts that the op selects for each row."),
    "ROUTER_X": (str, "Router x of the engine: mx33 or bf16 (the op does not read it)."),
}

FIRST_ROW = 2  # array row of the first core
SLOTS = 2      # mem tile slots for each core and in / out

# Core DMA channels
CT_S2MM_IN = 0
CT_MM2S_OUT = 0

# Core locks
LOCK_IN_PROD, LOCK_IN_CONS, LOCK_OUT_PROD, LOCK_OUT_CONS = 0, 1, 2, 3


def make_numbers(config):
    n = Numbers("moe_route", "moe_route/iron/moe_route_design.py")
    n.load_config(config, CONFIG)
    assert n.ROUTER_X in ("mx33", "bf16"), "ROUTER_X is mx33 or bf16"
    assert n.EXPERTS % 4 == 0, "the DMA moves pairs of words: 4 experts"
    assert 0 < n.TOP_K <= n.EXPERTS and n.TOP_K & (n.TOP_K - 1) == 0, "the kernel merges with a bitonic network"
    assert n.TOP_K % 2 == 0, "the out words go in pairs"
    # Names: *_LEN = element count of a buffer, *_WORDS = 32-bit word count,
    # *_IDX_* = index of a word in a buffer.
    n.add("BLOCK_ROWS", 32, "Rows in a block: the rows of one kernel call.")
    n.add("VLANES", 64, "bf16 lanes of the kernel vectors (1024 bits).")
    n.add("LANES_PER_ROW", 4, "Lanes of a row in a vector: the experts of a row mod LANES_PER_ROW.")
    assert n.VLANES % n.LANES_PER_ROW == 0 and n.BLOCK_ROWS % (n.VLANES // n.LANES_PER_ROW) == 0
    n.add("WORD_PAIRS", n.EXPERTS // n.LANES_PER_ROW, "Steps of a level over the in block: LANES_PER_ROW experts of a row each.")
    n.add("ELEMS", n.BLOCK_ROWS * n.LANES_PER_ROW // n.VLANES * n.WORD_PAIRS,
          "Vectors of the stream of a level: BLOCK_ROWS LANES_PER_ROW / VLANES (rows 0..15, 16..31) for each word pair.")
    n.add("IN_WORDS", n.BLOCK_ROWS * n.EXPERTS // 2, "32-bit words in the in buffer of a block (bf16 [BLOCK_ROWS][EXPERTS]).")
    n.add("OUT_WORDS", 2 * n.TOP_K, "32-bit words in the out row of a row: TOP_K ids, then TOP_K weights.")
    n.add("OUT_BLOCK_WORDS", n.BLOCK_ROWS * n.OUT_WORDS, "32-bit words in the out buffer of a block.")
    n.add("STREAM_LEN", n.ELEMS * n.VLANES, "int16 in a stream buffer of a core: tx0 / tx1 (the values of a level, two buffers), ti (their experts), tab (the experts of level 0).")
    n.add("NEWTON_STEPS", 7, "Newton steps of 1 / sum in the softmax (from 1 / TOP_K).")
    n.add("STACK_BYTES", 9216, "Stack of a core (llvm-readelf --stack-sizes: 8576 B for moe_route_block: the level states and the 4 lists of keys).")
    # Ping-pong buffer of a core (int32): the slot (0 or 1) of the next in, out
    n.add("PP_IDX_IN", 0, "Index in the ping-pong buffer: the slot of the next in.")
    n.add("PP_IDX_OUT", 1, "Index in the ping-pong buffer: the slot of the next out.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("IN_STREAMS", 2, "Shim MM2S channels of in blocks for each column: the fast ones, 0 and 1.")
    assert n.CORES % n.IN_STREAMS == 0
    n.add("CORES_PER_STREAM", n.CORES // n.IN_STREAMS, "Cores that one in stream feeds: the blocks of its cores go in turn.")
    # Shim DMA channels and BDs
    n.add("SHIM_MM2S_IN", 0, "Shim MM2S channel of in stream 0; stream q: SHIM_MM2S_IN + q.")
    n.add("SHIM_S2MM_OUT", 0, "Shim S2MM channel of out.")
    n.add("SHIM_BD_IN", 0, "Shim BD of in stream q: SHIM_BD_IN + 3 q + (0: full rounds, 1: a half round, 2: spare blocks).")
    n.add("SHIM_BD_OUT", 6, "Shim BD of the real out blocks of a column.")
    n.add("SHIM_BD_OUT_SPARE", 7, "Shim BD of the spare out blocks of a column.")
    # make trace
    n.add("TRACE_L", 1024, "L of the traced call (host/trace_moe_route.cpp).")
    n.add("TRACE_COLS", 512, "bf16 in a logits row of the traced call (the router's output row).")
    assert n.TRACE_COLS >= n.EXPERTS and n.TRACE_COLS % 2 == 0
    return n


def design(n, trace_size=0):
    in_ty = vector(n.IN_WORDS, np.int32)
    out_ty = vector(n.OUT_BLOCK_WORDS, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    stream_ty = vector(n.STREAM_LEN, np.int16)

    # Mem tile DMA channels
    MT_S2MM_IN = 0                 # in stream q on MT_S2MM_IN + q
    MT_S2MM_OUT = n.IN_STREAMS     # out of core k on MT_S2MM_OUT + k
    MT_MM2S_IN = 0                 # in of core k on MT_MM2S_IN + k
    MT_MM2S_OUT = n.CORES
    # Mem tile locks: in free k, in full k, out free k, out full k
    MT_LOCK_IN_FREE, MT_LOCK_IN_FULL = 0, n.CORES
    MT_LOCK_OUT_FREE, MT_LOCK_OUT_FULL = 2 * n.CORES, 3 * n.CORES

    def core_tile(ct, c, k, moe_route_block, moe_route_init, zero_int32):
        """Core k of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{k}"
        # Banks (32 KB each). The core reads a stream (x, xi) and writes (lo, loi) back, a store of a vector one cycle before
        # a load of one: a bank takes 2 cycles for it, so the 4 buffers of a level (tx source, tx destination, ti
        # and, at level 0, tab / in) are in different banks, apart from the pairs that the loop does not touch next to each other.
        inb = [buffer(ct, in_ty, name=f"mr_in{i}_{tag}", mem_bank=i) for i in range(2)]
        out = [buffer(ct, out_ty, name=f"mr_out{i}_{tag}", mem_bank=2) for i in range(2)]
        pp = buffer(ct, pp_ty, name=f"mr_pp_{tag}", mem_bank=0)
        tx = [buffer(ct, stream_ty, name=f"mr_tx{i}_{tag}", mem_bank=2 - i) for i in range(2)]
        ti = buffer(ct, stream_ty, name=f"mr_ti_{tag}", mem_bank=3)
        tab = buffer(ct, stream_ty, name=f"mr_tab_{tag}", mem_bank=3)

        in_prod, in_cons = lock(ct, lock_id=LOCK_IN_PROD, init=2), lock(ct, lock_id=LOCK_IN_CONS, init=0)
        out_prod, out_cons = lock(ct, lock_id=LOCK_OUT_PROD, init=2), lock(ct, lock_id=LOCK_OUT_CONS, init=0)

        @core(ct, stack_size=n.STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)       # one time: the BD chains start at slot 0
            moe_route_init(tab)            # one time: the experts of level 0
            for _ in range_(sys.maxsize):  # one iteration a block
                acquire(in_cons)
                acquire(out_prod)
                moe_route_block(inb[0], inb[1], out[0], out[1], pp, tx[0], tx[1], ti, tab)
                release(in_prod)
                release(out_cons)

        @mem(ct)
        def _(block):
            # in: [row][word] from the stream, written as [word pair][row][2 words];
            # out: [word pair][row][2 words] from the kernel, read as [row][word].
            # The innermost dimension of a tile BD is linear: it is the pair of words.
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [
                    Bd(b, in_prod, in_cons, sizes=(n.BLOCK_ROWS, n.WORD_PAIRS, 2),
                       strides=(2, 2 * n.BLOCK_ROWS, 1)) for b in inb]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [
                    Bd(b, out_cons, out_prod, sizes=(n.BLOCK_ROWS, n.OUT_WORDS // 2, 2),
                       strides=(2, 2 * n.BLOCK_ROWS, 1)) for b in out]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: SLOTS in and out buffers for each core,
        with a free / full lock pair for each core and direction. In stream q
        goes through the cores 2q, 2q + 1 in turn (slot 0 of each, then slot
        1). The shim side of out goes through the cores in turn: slot 0 of
        core 0..CORES-1, then slot 1."""
        cores = range(n.CORES)
        inb = [[buffer(mt, in_ty, name=f"mr_mt_in{i}_{c}_{k}") for i in range(SLOTS)] for k in cores]
        in_free = [lock(mt, lock_id=MT_LOCK_IN_FREE + k, init=SLOTS) for k in cores]
        in_full = [lock(mt, lock_id=MT_LOCK_IN_FULL + k, init=0) for k in cores]
        out = [[buffer(mt, out_ty, name=f"mr_mt_out{i}_{c}_{k}") for i in range(SLOTS)] for k in cores]
        out_free = [lock(mt, lock_id=MT_LOCK_OUT_FREE + k, init=SLOTS) for k in cores]
        out_full = [lock(mt, lock_id=MT_LOCK_OUT_FULL + k, init=0) for k in cores]
        chains = []
        for q in range(n.IN_STREAMS):
            pair = range(q * n.CORES_PER_STREAM, (q + 1) * n.CORES_PER_STREAM)
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_IN + q,
                                [Bd(inb[k][i], in_free[k], in_full[k]) for i in range(SLOTS) for k in pair]))
        for k in cores:
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_IN + k,
                                [Bd(inb[k][i], in_full[k], in_free[k]) for i in range(SLOTS)]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT + k,
                                [Bd(b, out_free[k], out_full[k]) for b in out[k]]))
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_OUT,
                            [Bd(out[k][i], out_full[k], out_free[k]) for i in range(SLOTS) for k in cores]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        moe_route_block = external_func(
            "moe_route_block", inputs=[in_ty, in_ty, out_ty, out_ty, pp_ty, stream_ty, stream_ty, stream_ty, stream_ty],
            link_with="moe_route.o")
        moe_route_init = external_func("moe_route_init", inputs=[stream_ty], link_with="moe_route.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="moe_route.o")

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
                core_tile(cores[c][k], c, k, moe_route_block, moe_route_init, zero_int32)
            mem_tile(mems[c], c)

            for q in range(n.IN_STREAMS):
                dma_flow(shims[c], n.SHIM_MM2S_IN + q, mems[c], MT_S2MM_IN + q)
            for k in range(n.CORES):
                dma_flow(mems[c], MT_MM2S_IN + k, cores[c][k], CT_S2MM_IN)
                dma_flow(cores[c][k], CT_MM2S_OUT, mems[c], MT_S2MM_OUT + k)
            dma_flow(mems[c], MT_MM2S_OUT, shims[c], n.SHIM_S2MM_OUT)

        if not trace_size:
            # The host makes the sequence (host/moe_route_seq.hpp). With no sequence,
            # aiebu-asm crashes on the full ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the units, and one call of TRACE_L rows (a copy of host/moe_route_seq.hpp) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        # Column 0: 4 cores (core unit + mem unit each) and its mem tile, ids 16..24. The token flows use
        # ids 0..COLS-1. The ids start at 16: aligned blocks need few packet rules in the mem tile (4 at most).
        # Mem tile unit: S2MM of in stream 0 (shim MM2S 0), MM2S in of core 0.
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_IN, MT_MM2S_IN), first_packet_id=16)
        L = n.TRACE_L
        row_words = n.TRACE_COLS // 2  # a logits row of the trace call, in 32-bit words
        blocks = (L + n.BLOCK_ROWS - 1) // n.BLOCK_ROWS
        rounds = (blocks + n.CORES - 1) // n.CORES
        block_in = n.BLOCK_ROWS * row_words
        L_pad = blocks * n.BLOCK_ROWS
        for c in range(n.COLS):
            for q in range(n.IN_STREAMS):
                shim_dma_allocation(f"mr_shim_in{q}_{c}", shims[c], DMAChannelDir.MM2S, n.SHIM_MM2S_IN + q)
            shim_dma_allocation(f"mr_shim_out_{c}", shims[c], DMAChannelDir.S2MM, n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(L_pad * row_words, np.int32), vector(L_pad * n.OUT_WORDS, np.int32))
        def sequence(logits, out):
            ptrace.start_traces(trace_size, traces)
            used = []
            first = 0
            for c in range(n.COLS):
                cnt = rounds // n.COLS + (1 if c < rounds % n.COLS else 0)
                if not cnt:
                    continue
                used.append(c)
                for q in range(n.IN_STREAMS):
                    # block of stream position s: CORES (first + s // CPS) + CPS q + s % CPS
                    def blk(s):
                        return n.CORES * (first + s // n.CORES_PER_STREAM) + n.CORES_PER_STREAM * q + s % n.CORES_PER_STREAM
                    total = n.CORES_PER_STREAM * cnt
                    real = 0
                    while real < total and blk(real) < blocks:
                        real += 1
                    full, rem, spares = real // n.CORES_PER_STREAM, real % n.CORES_PER_STREAM, total - real
                    ch = f"mr_shim_in{q}_{c}"
                    bd = n.SHIM_BD_IN + 3 * q
                    if full:
                        npu_dma_memcpy_nd(metadata=ch, bd_id=bd, mem=logits, offsets=[0, 0, 0, blk(0) * block_in],
                                          sizes=[1, full, n.CORES_PER_STREAM * n.BLOCK_ROWS, n.EXPERTS // 2],
                                          strides=[0, n.CORES * block_in, row_words, 1])
                    if rem:
                        npu_dma_memcpy_nd(metadata=ch, bd_id=bd + 1, mem=logits,
                                          offsets=[0, 0, 0, blk(full * n.CORES_PER_STREAM) * block_in],
                                          sizes=[1, 1, rem * n.BLOCK_ROWS, n.EXPERTS // 2], strides=[0, 0, row_words, 1])
                    if spares:
                        npu_dma_memcpy_nd(metadata=ch, bd_id=bd + 2, mem=logits, offsets=[0, 0, 0, (blocks - 1) * block_in],
                                          sizes=[1, spares, n.BLOCK_ROWS, n.EXPERTS // 2], strides=[0, 0, row_words, 1])
                last = min(blocks, n.CORES * (first + cnt))
                spare_out = n.CORES * (first + cnt) - last
                och = f"mr_shim_out_{c}"
                npu_dma_memcpy_nd(metadata=och, bd_id=n.SHIM_BD_OUT, mem=out,
                                  offsets=[0, 0, 0, n.CORES * first * n.OUT_BLOCK_WORDS],
                                  sizes=[1, 1, 1, (last - n.CORES * first) * n.OUT_BLOCK_WORDS], issue_token=not spare_out)
                if spare_out:
                    npu_dma_memcpy_nd(metadata=och, bd_id=n.SHIM_BD_OUT_SPARE, mem=out,
                                      offsets=[0, 0, 0, (blocks - 1) * n.OUT_BLOCK_WORDS],
                                      sizes=[1, 1, spare_out, n.OUT_BLOCK_WORDS], strides=[0, 0, 0, 1], issue_token=True)
                first += cnt
            for c in used:
                npu_dma_wait(f"mr_shim_out_{c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default moe_route/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write moe_route_params.hpp to PATH, not the design")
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
