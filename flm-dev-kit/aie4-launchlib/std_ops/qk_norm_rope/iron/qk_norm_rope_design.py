#
# qk_norm_rope/iron/qk_norm_rope_design.py -- q / k RMSNorm + rope, and k and
# v into the KV cache, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The qk_norm_rope design. It is the only place of the numbers.

  python3 qk_norm_rope_design.py [--config PATH]                 print the design (MLIR)
  python3 qk_norm_rope_design.py [--config PATH] --header PATH   write qk_norm_rope_params.hpp

The config (default qk_norm_rope/config.toml) has the model numbers. This
file adds the design numbers. The kernel (kernel/qk_norm_rope.cc) and the
host (host/qk_norm_rope_seq.hpp) include qk_norm_rope_params.hpp. Do not
write its numbers again in C++.

A launch: L rows of qkv at the positions pos .. pos + L - 1.
  q rows = rope(rmsnorm(q) q_norm)  -> the q output
  k rows = rope(rmsnorm(k) k_norm)  -> the K cache, rows pos ..  (head-major)
  v rows = v                        -> the V cache, rows pos ..
The rope is on dims 0 .. ROPE_DIM - 1 (rotate-half). A rope row is
[cos | sin] (ROPE_DIM bf16) of one position.

Column c does the rows [ROW0(L, c), ROW0(L, c) + ROWS(L, c)) (the host
splits them). Cores 0 .. Q_CORES - 1 do its q rows (core r: rows
Q_CORES j + r). Core K_CORE does its k rows of head 0, of head 1, ... and
then its v rows of each head (a copy). Per column:

  shim MM2S SHIM_MM2S_Q     -> q rows       -> mem S2MM 2 (MT_Q_SLOTS) -> MM2S r     -> core r S2MM 0
  shim MM2S SHIM_MM2S_Q_AUX -> q_norm, rope -> mem S2MM 3 (MT_Q_SLOTS) -> MM2S 5 + r -> core r S2MM 1
  core r MM2S 0 -> q row -> mem S2MM 0 / 1 / 4 -> MM2S 4 (core 0, 1, 2 in turn) -> shim S2MM SHIM_S2MM_Q
  shim MM2S SHIM_MM2S_K     -> pos param, k rows, v rows -> core K_CORE S2MM 0
  shim MM2S SHIM_MM2S_K_AUX -> k_norm, rope rows         -> core K_CORE S2MM 1
  core K_CORE MM2S 0 -> k rows, v rows -> shim S2MM SHIM_S2MM_KV

The rope rows that a launch reads and the cache rows that it writes depend
on pos, which is in device memory. Core (0, K_CORE) calculates these shim
BD addresses from pos and from the BD base addresses (RTP words). It writes
them to its BDW buffer and releases the BDW lock. The controller waits for
the BDW lock, copies the words into the BDs and pushes the BDs.

Locks (counting semaphores):
  q core:  q slots: free (init Q_SLOTS), full and done (init 0)
           rope:    free (init ROPE_SLOTS) and full (init 0)
           w:       free (init 1) and full (init 0); w comes one time
  k core:  the same (K_SLOTS k slots), and
           param:   free (init 1) and full (init 0)
           rtp:     init 0; the host sets it to 1 after it writes the RTP words
           bdw:     init 0; core (0, K_CORE) sets it to 1 after it writes the BDW words
  mem:     a free (init 1) and a full (init 0) lock for each slot

The core body of a q core does its locks. The k core kernel does its row
locks (the k rows use a rope row, the v rows do not); the core body gives it
the lock values (CORE_LOCK_BASE + lock id). The core body does the param,
w, RTP and BDW locks.

Ping-pong: each core has PP_LEN int32 words. PP_IDX_SLOT is the slot of the
next row, PP_IDX_ROPE the slot of the next rope row. The kernel reads the
words and writes them back. The core sets the words to 0 (zero_int32) one
time, before its loop.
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
from placed import Bd, Chain, Numbers, acquire, core_name, dma_chains, dma_flow, release, vector
from aie4_hw import CORE_LOCK_BASE

# The model numbers in the config: {key: (type, doc)}
CONFIG = {
    "HEAD_DIM": (int, "bf16 in one head."),
    "Q_HEADS": (int, "q heads in a row."),
    "KV_HEADS": (int, "k heads in a row, and v heads in a row."),
    "ROPE_DIM": (int, "Dimensions of a head that get the rope; bf16 in a rope row [cos | sin]."),
    "EPS": (float, "The epsilon of the RMS norm."),
}

FIRST_ROW = 2  # array row of the first core

# Core DMA channels
CT_S2MM_IN = 0
CT_S2MM_AUX = 1
CT_MM2S_OUT = 0

# Core lock ids of the k core locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_K_FULL, LOCK_K_DONE, LOCK_ROPE_FREE, LOCK_ROPE_FULL = range(4)


def make_numbers(config):
    n = Numbers("qk_norm_rope", "qk_norm_rope/iron/qk_norm_rope_design.py")
    n.load_config(config, CONFIG)
    n.add("VEC", 32, "bf16 in a kernel step.")
    n.add("MAX_HEADS", 16, "Most heads in one kernel call (the lanes of one rsqrt vector).")
    assert n.HEAD_DIM % n.VEC == 0, "HEAD_DIM must be whole vectors"
    assert n.ROPE_DIM == 2 * n.VEC, "the kernel does the rope halves as one vector each"
    assert n.Q_HEADS <= n.MAX_HEADS and n.KV_HEADS <= n.MAX_HEADS
    n.add("ROPE_HALF", n.ROPE_DIM // 2, "bf16 of cos (then of sin) in a rope row.")
    # A qkv row: [q Q_HEADS | gate Q_HEADS | k KV_HEADS | v KV_HEADS] heads
    n.add("Q_LEN", n.Q_HEADS * n.HEAD_DIM, "bf16 of the q heads of a row.")
    n.add("K_AT", 2 * n.Q_HEADS * n.HEAD_DIM, "bf16 index of k in a qkv row.")
    n.add("V_AT", n.K_AT + n.KV_HEADS * n.HEAD_DIM, "bf16 index of v in a qkv row.")
    n.add("ROW", n.V_AT + n.KV_HEADS * n.HEAD_DIM, "bf16 in a qkv row.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("Q_CORES", 3, "Cores of a column that do q rows: 0 .. Q_CORES - 1.")
    n.add("K_CORE", 3, "The core of a column that does the k and v rows.")
    assert n.Q_CORES == 3 and n.K_CORE == 3, "the mem tile channels below are for 3 q cores"
    # Slots
    n.add("Q_SLOTS", 2, "q row slots of a q core.")
    n.add("K_SLOTS", 3, "Row slots of the k core.")
    n.add("ROPE_SLOTS", 2, "Rope row slots of a core.")
    n.add("MT_Q_SLOTS", 6, "q row (and rope row) slots of a mem tile: MT_Q_SLOTS / Q_CORES for each q core.")
    n.add("MT_OUT_SLOTS", 2, "Output slots of a mem tile for each q core.")
    assert n.MT_Q_SLOTS % n.Q_CORES == 0
    # The pos param (int32): word 0 is pos (the cache row), word 1 the rope offset
    n.add("PARAM_IDX_POS", 0, "Index in the pos param: the cache row of row 0.")
    n.add("PARAM_IDX_ROPE_OFFSET", 1, "Index in the pos param: the rope row of row 0 minus pos (signed).")
    n.add("PARAM_LEN", 8, "int32 of the pos param that the k core reads.")
    # RTP buffer of a k core (int32): the host writes it for each launch
    n.add("RTP_IDX_ROW_COUNT", 0, "Index in the RTP buffer: the rows of this column (ROWS(L, c)).")
    n.add("RTP_IDX_KV_ROWS", 1, "Index in the RTP buffer: rows of a head in the KV cache. Core (0, K_CORE) only.")
    n.add("RTP_IDX_ROW0", 2, "Index in the RTP buffer: ROW0(L, c) of column c at RTP_IDX_ROW0 + c. Core (0, K_CORE) only.")
    n.add("RTP_IDX_ROPE_BD", n.RTP_IDX_ROW0 + n.COLS,
          "Index in the RTP buffer: BD words 1, 0 of the rope rows of column 0. Core (0, K_CORE) only.")
    n.add("RTP_IDX_K_BD", n.RTP_IDX_ROPE_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the K cache. Core (0, K_CORE) only.")
    n.add("RTP_IDX_V_BD", n.RTP_IDX_K_BD + 2, "Index in the RTP buffer: BD words 1, 0 of the V cache. Core (0, K_CORE) only.")
    n.add("RTP_LEN", n.RTP_IDX_V_BD + 2, "int32 in the RTP buffer of a k core.")
    n.add("RTP_BUF_NAME", "qr_rtp", "The RTP buffer of core (c, K_CORE) is <RTP_BUF_NAME>_<c>_<K_CORE>.")
    n.add("RTP_LOCK_NAME", "qr_rtp_lock", "The RTP lock of core (c, K_CORE) is <RTP_LOCK_NAME>_<c>_<K_CORE>.")
    n.add("MAX_ROWS", 4095, "Most rows (L) of a launch (shim BD size).")
    # BDW buffer of core (0, K_CORE) (int32): the pos-dependent BD words 0, 1
    n.add("BDW_IDX_ROPE", 0, "Index in the BDW words of a column: the rope rows.")
    n.add("BDW_IDX_OUT", 2, "Index in the BDW words of a column: output i (K heads, then V heads) at BDW_IDX_OUT + 2 i.")
    n.add("BDW_COL_LEN", n.BDW_IDX_OUT + 2 * 2 * n.KV_HEADS, "int32 of the BDW words of a column.")
    n.add("BDW_LEN", n.COLS * n.BDW_COL_LEN, "int32 in the BDW buffer: column c at c * BDW_COL_LEN.")
    n.add("BDW_BUF_NAME", "qr_bdw", "The BDW buffer of core (0, K_CORE) is <BDW_BUF_NAME>_0_<K_CORE>.")
    n.add("BDW_LOCK_NAME", "qr_bdw_lock", "The BDW lock of core (0, K_CORE) is <BDW_LOCK_NAME>_0_<K_CORE>.")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_SLOT", 0, "Index in the ping-pong buffer: the slot of the next row.")
    n.add("PP_IDX_ROPE", 1, "Index in the ping-pong buffer: the slot of the next rope row.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_Q", 0, "Shim MM2S channel of the q rows.")
    n.add("SHIM_MM2S_Q_AUX", 1, "Shim MM2S channel of q_norm and the q rope rows.")
    n.add("SHIM_MM2S_K", 2, "Shim MM2S channel of the pos param, the k rows and the v rows.")
    n.add("SHIM_MM2S_K_AUX", 3, "Shim MM2S channel of k_norm and the k rope rows.")
    n.add("SHIM_S2MM_Q", 0, "Shim S2MM channel of the q output.")
    n.add("SHIM_S2MM_KV", 1, "Shim S2MM channel of the K and V cache rows.")
    return n


def design(n):
    q_ty = vector(n.Q_LEN, bfloat16)
    h_ty = vector(n.HEAD_DIM, bfloat16)
    r_ty = vector(n.ROPE_DIM, bfloat16)
    param_ty = vector(n.PARAM_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    bdw_ty = vector(n.BDW_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. From the shim: south 0 reaches S2MM {0, 2, 3},
    # south 1 {1, 2, 3}. From the cores: S2MM 0, 1 from each north port, 4
    # from north 2 and 3 (AIE4 spec Figure 6-7).
    MT_S2MM_Q = 2              # q rows
    MT_S2MM_AUX = 3            # q_norm, then rope rows
    MT_S2MM_OUT = (0, 1, 4)    # q output of core r
    MT_MM2S_Q0 = 0             # q rows to core r: MT_MM2S_Q0 + r
    MT_MM2S_AUX0 = 5           # q_norm and rope rows to core r: MT_MM2S_AUX0 + r
    MT_MM2S_OUT = 4            # q output to the shim

    def q_core(ct, c, r, qr_q_row, zero_int32):
        """q core r of column c: one q row (all heads) a call."""
        tag = f"{c}_{r}"
        qa = [buffer(ct, q_ty, name=f"qr_q{i}_{tag}") for i in range(n.Q_SLOTS)]
        w = buffer(ct, h_ty, name=f"qr_w_{tag}")
        ro = [buffer(ct, r_ty, name=f"qr_rope{i}_{tag}") for i in range(n.ROPE_SLOTS)]
        pp = buffer(ct, pp_ty, name=f"qr_pp_{tag}")
        q_free = lock(ct, init=n.Q_SLOTS)
        q_full = lock(ct, init=0)
        q_done = lock(ct, init=0)
        r_free = lock(ct, init=n.ROPE_SLOTS)
        r_full = lock(ct, init=0)
        w_free = lock(ct, init=1)
        w_full = lock(ct, init=0)

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            acquire(w_full)           # w comes one time
            for _ in range_(sys.maxsize):  # one iteration a row
                acquire(r_full)
                acquire(q_full)
                qr_q_row(*qa, w, *ro, pp)
                release(q_done)
                release(r_free)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [Bd(b, q_free, q_full) for b in qa]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX,
                      [Bd(w, w_free, w_full)] + [Bd(b, r_free, r_full) for b in ro], loop_from=1),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, q_done, q_free) for b in qa]),
            ])

    def k_core(ct, c, qr_kv, qr_bd_words, zero_int32):
        """The k core of column c: its k rows and v rows a launch."""
        tag = f"{c}_{n.K_CORE}"
        param = buffer(ct, param_ty, name=f"qr_param_{tag}")
        ka = [buffer(ct, h_ty, name=f"qr_k{i}_{tag}") for i in range(n.K_SLOTS)]
        w = buffer(ct, h_ty, name=f"qr_w_{tag}")
        ro = [buffer(ct, r_ty, name=f"qr_rope{i}_{tag}") for i in range(n.ROPE_SLOTS)]
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, n.K_CORE))
        bdw = buffer(ct, bdw_ty, name=core_name(n.BDW_BUF_NAME, c, n.K_CORE))
        pp = buffer(ct, pp_ty, name=f"qr_pp_{tag}")
        k_free = lock(ct, init=n.K_SLOTS)
        k_full = lock(ct, lock_id=LOCK_K_FULL, init=0)
        k_done = lock(ct, lock_id=LOCK_K_DONE, init=0)
        r_free = lock(ct, lock_id=LOCK_ROPE_FREE, init=n.ROPE_SLOTS)
        r_full = lock(ct, lock_id=LOCK_ROPE_FULL, init=0)
        w_free = lock(ct, init=1)
        w_full = lock(ct, init=0)
        p_free = lock(ct, init=1)
        p_full = lock(ct, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, n.K_CORE))
        bdw_lock = lock(ct, init=0, sym_name=core_name(n.BDW_LOCK_NAME, c, n.K_CORE))

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                acquire(p_full)
                if c == 0:
                    qr_bd_words(param, rtp, bdw)
                    release(bdw_lock)
                acquire(w_full)
                qr_kv(*ka, w, *ro, rtp, pp,
                      *[constant(CORE_LOCK_BASE + i) for i in (LOCK_K_FULL, LOCK_K_DONE, LOCK_ROPE_FREE, LOCK_ROPE_FULL)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN,
                      [Bd(param, p_free, p_full)] + [Bd(b, k_free, k_full) for b in ka], loop_from=1),
                Chain(DMAChannelDir.S2MM, CT_S2MM_AUX,
                      [Bd(w, w_free, w_full)] + [Bd(b, r_free, r_full) for b in ro], loop_from=1),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, k_done, k_free) for b in ka]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c: q rows and rope rows dealt to the q
        cores in turn, and their q rows back in the same order."""
        NS = n.MT_Q_SLOTS
        mq = [buffer(mt, q_ty, name=f"qr_mt_q{i}_{c}") for i in range(NS)]
        mr = [buffer(mt, r_ty, name=f"qr_mt_rope{i}_{c}") for i in range(NS)]
        mw = buffer(mt, h_ty, name=f"qr_mt_w_{c}")
        mo = [[buffer(mt, q_ty, name=f"qr_mt_out{r}_{s}_{c}") for s in range(n.MT_OUT_SLOTS)]
              for r in range(n.Q_CORES)]
        mq_free = [lock(mt, init=1) for _ in range(NS)]
        mq_full = [lock(mt, init=0) for _ in range(NS)]
        mr_free = [lock(mt, init=1) for _ in range(NS)]
        mr_full = [lock(mt, init=0) for _ in range(NS)]
        mw_free = lock(mt, init=1)
        mw_full = lock(mt, init=0)
        mo_free = [[lock(mt, init=1) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]
        mo_full = [[lock(mt, init=0) for _ in range(n.MT_OUT_SLOTS)] for _ in range(n.Q_CORES)]

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q, [Bd(mq[i], mq_free[i], mq_full[i]) for i in range(NS)]),
            # q_norm one time (Q_CORES readers), then the rope rows
            Chain(DMAChannelDir.S2MM, MT_S2MM_AUX,
                  [Bd(mw, mw_free, mw_full, release_count=n.Q_CORES)] +
                  [Bd(mr[i], mr_free[i], mr_full[i]) for i in range(NS)], loop_from=1),
            # The q cores in turn, slot by slot: the rows of the column in order
            Chain(DMAChannelDir.MM2S, MT_MM2S_OUT,
                  [Bd(mo[r][s], mo_full[r][s], mo_free[r][s]) for s in range(n.MT_OUT_SLOTS) for r in range(n.Q_CORES)]),
        ]
        for r in range(n.Q_CORES):
            mine = range(r, NS, n.Q_CORES)
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Q0 + r, [Bd(mq[i], mq_full[i], mq_free[i]) for i in mine]))
            # The writer of q_norm runs one time: each reader gives back a free count
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_AUX0 + r,
                                [Bd(mw, mw_full, mw_free)] + [Bd(mr[i], mr_full[i], mr_free[i]) for i in mine],
                                loop_from=1))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r],
                                [Bd(mo[r][s], mo_free[r][s], mo_full[r][s]) for s in range(n.MT_OUT_SLOTS)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        qr_q_row = external_func("qr_q_row", inputs=[q_ty] * n.Q_SLOTS + [h_ty] + [r_ty] * n.ROPE_SLOTS + [pp_ty],
                                 link_with="qk_norm_rope.o")
        qr_kv = external_func(
            "qr_kv", inputs=[h_ty] * n.K_SLOTS + [h_ty] + [r_ty] * n.ROPE_SLOTS + [rtp_ty, pp_ty] + [np.int32] * 4,
            link_with="qk_norm_rope.o")
        qr_bd_words = external_func("qr_bd_words", inputs=[param_ty, rtp_ty, bdw_ty], link_with="qk_norm_rope.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="qk_norm_rope.o")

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
            for r in range(n.Q_CORES):
                q_core(cores[c][r], c, r, qr_q_row, zero_int32)
            k_core(cores[c][n.K_CORE], c, qr_kv, qr_bd_words, zero_int32)
            mem_tile(mems[c], c)

            shim, mt, kc = shims[c], mems[c], cores[c][n.K_CORE]
            dma_flow(shim, n.SHIM_MM2S_Q, mt, MT_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_Q_AUX, mt, MT_S2MM_AUX)
            for r in range(n.Q_CORES):
                dma_flow(mt, MT_MM2S_Q0 + r, cores[c][r], CT_S2MM_IN)
                dma_flow(mt, MT_MM2S_AUX0 + r, cores[c][r], CT_S2MM_AUX)
                dma_flow(cores[c][r], CT_MM2S_OUT, mt, MT_S2MM_OUT[r])
            dma_flow(mt, MT_MM2S_OUT, shim, n.SHIM_S2MM_Q)
            dma_flow(shim, n.SHIM_MM2S_K, kc, CT_S2MM_IN)
            dma_flow(shim, n.SHIM_MM2S_K_AUX, kc, CT_S2MM_AUX)
            dma_flow(kc, CT_MM2S_OUT, shim, n.SHIM_S2MM_KV)

        # The host makes the sequence (host/qk_norm_rope_seq.hpp). With no
        # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
        # empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default qk_norm_rope/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write qk_norm_rope_params.hpp to PATH, not the design")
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
