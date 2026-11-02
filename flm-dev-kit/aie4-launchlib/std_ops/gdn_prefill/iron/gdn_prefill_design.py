#
# gdn_prefill/iron/gdn_prefill_design.py -- the gated delta rule over L tokens on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The gdn_prefill design. It is the only place of the numbers.

  python3 gdn_prefill_design.py [--config PATH]                 print the design (MLIR)
  python3 gdn_prefill_design.py [--config PATH] --header PATH   write gdn_prefill_params.hpp

The config (default gdn_prefill/config.toml) has the model numbers: D,
V_HEADS, QK_HEADS, DK, DV, L2_EPS. This file adds the design numbers. The
kernel (kernel/gdn_prefill.cc) and the host (host/gdn_prefill_seq.hpp)
include gdn_prefill_params.hpp. Do not write its numbers again in C++.

For each v head h and token t (q, k l2-normed, q also times Q_SCALE):
  S = exp(g_t) S;  S += k_t (beta_t (v_t - S^T k_t))^T;  o_t = S^T q_t
with g = -exp(A) softplus(a + dt_bias), beta = sigmoid(b).

A unit is VC columns of the state of one v head: a head has DV / VC = 2
units. Round m is the 4 units of q, k head m (v heads 2m and 2m + 1): core
r does v head 2m + r / 2, columns (r % 2) VC. Column c does COL_NR[c] rounds
from round COL_M0[c]. The tokens go in blocks of T.

Per column:

  DDR S  --shim MM2S 0--> mem S2MM 0: the unit states, round by round, core
                          by core (2 slots for each core)
         --mem MM2S r--> core r S2MM 0: 4 half-state slots (2 units)
  DDR qkv, ab, ab_w --shim MM2S 1, 2, 3--> mem S2MM 1, 4, 5 (2 slots each)
         --mem MM2S 5 (a q|k, v, ab block in turn)--> each core S2MM 1
                          (2 input slots of IN_WORDS)
  core r MM2S 0 --> for each unit: the o blocks, then S_SLOTS state slots
                --> mem S2MM MT_S2MM_OUT[r] (2 slots)
  mem MM2S MT_MM2S_PAIR[p] --> the slots of cores 2p, 2p + 1 in turn
                           --> shim S2MM p

The pre block: each launch sends one input block first. Its ab part is the A
and dt_bias of each v head (PRE_STRIDE words for each head, from ab_w). Its
q|k and v parts are dummy data. Thus each ring of input blocks has one
block type and all the rings continue from launch to launch.

Locks (counting semaphores):
  core: s:   prod (init 4: half-state slots) and cons (init 0)
        in:  prod (init 2) and cons (init 0)
        out: prod (init 2) and cons (init 0)
        rtp: init 0; the host sets it to 1 after it writes the RTP word
  mem:  free (init 1) and full (init 0) for each slot

The kernel does the s, in and out locks. The core body gives it the lock
values (CORE_LOCK_BASE + lock id). The core body does the RTP lock.

A launch: the host writes the RTP word and the RTP lock of each core. The
core waits for the RTP lock, then calls the kernel one time.

Ping-pong: each core has PP_LEN int32 words, the slot (0 or 1) of the next
state unit, input block and output slot. The kernel reads the words and
writes them back. The core sets the words to 0 (zero_int32) one time, before
its launch loop: the BD chains also start at slot 0 only when the DMA starts.
"""

import argparse
import math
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
    "D": (int, "Hidden size. An ab_w record of a head has D + 16 words (gdn_decode's pack_ab_w)."),
    "V_HEADS": (int, "v heads of the linear attention."),
    "QK_HEADS": (int, "q, k heads. Two v heads share one q, k head."),
    "DK": (int, "Size of a q, k head."),
    "DV": (int, "Size of a v head."),
    "L2_EPS": (float, "Epsilon of the l2 norm of q and k."),
}

FIRST_ROW = 2  # array row of the first core
MT_SLOTS = 2   # mem tile slots for each ring

# Core DMA channels
CT_S2MM_S = 0
CT_S2MM_IN = 1
CT_MM2S_OUT = 0

# Core lock ids of the locks that the kernel uses (it gets CORE_LOCK_BASE + id)
LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS, LOCK_OUT_PROD, LOCK_OUT_CONS = range(6)


def make_numbers(config):
    n = Numbers("gdn_prefill", "gdn_prefill/iron/gdn_prefill_design.py")
    n.load_config(config, CONFIG)
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("CORES", 4, "Cores in a column.")
    n.add("LANES", 32, "fp32 lanes of a kernel vector.")
    n.add("T", 16, "Tokens in a block.")
    n.add("VC", n.DV // 2, "Columns of the state in a unit.")
    assert n.V_HEADS == 2 * n.QK_HEADS, "two v heads for each q, k head"
    assert n.CORES == 2 * (n.DV // n.VC), "a round is the 4 units of 2 v heads"
    assert n.DK == 4 * n.LANES and n.VC == 2 * n.LANES, "the kernel does DK = 128, VC = 64"
    assert n.T <= n.LANES and n.V_HEADS == n.LANES, "the kernel keeps a and b of a block in one vector"
    # Rounds of a column, split as equally as possible
    nr = tuple(n.QK_HEADS // n.COLS + (c < n.QK_HEADS % n.COLS) for c in range(n.COLS))
    n.add("COL_NR", nr, "Rounds of column c.")
    n.add("COL_M0", tuple(sum(nr[:c]) for c in range(n.COLS)), "First round of column c.")
    n.add("NR_MIN", min(nr), "Fewest rounds of a column.")
    n.add("NR_MAX", max(nr), "Most rounds of a column.")
    n.add("HEAD_STEP", n.V_HEADS // n.QK_HEADS, "v heads from one round of a core to the next.")
    # State of a unit: [DK k][VC v] fp32, a low and a high half of DK / 2 k rows
    n.add("S_WORDS", n.DK * n.VC, "Words of the state of a unit.")
    n.add("S_HALF_WORDS", n.S_WORDS // 2, "Words of a half-state slot of a core.")
    # qkv row: q [QK_HEADS][DK] | k [QK_HEADS][DK] | v [V_HEADS][DV] bf16
    n.add("QKV_ROW_WORDS", (2 * n.QK_HEADS * n.DK + n.V_HEADS * n.DV) // 2, "Words of a qkv row.")
    n.add("QKV_K_OFF", n.QK_HEADS * n.DK // 2, "Word of k in a qkv row.")
    n.add("QKV_V_OFF", n.QK_HEADS * n.DK, "Word of v in a qkv row.")
    n.add("O_ROW_WORDS", n.V_HEADS * n.DV // 2, "Words of an o row.")
    n.add("AB_ROW_WORDS", n.V_HEADS, "Words of an ab row: a [V_HEADS] | b [V_HEADS] bf16.")
    # An input block of a round: q|k [T][2][DK], v [T][2 DV] bf16, ab [T][2 V_HEADS] bf16
    n.add("QK_WORDS", n.T * n.DK, "Words of the q|k part of an input block.")
    n.add("V_WORDS", n.T * n.DV, "Words of the v part of an input block.")
    n.add("AB_WORDS", n.T * n.V_HEADS, "Words of the ab part of an input block.")
    n.add("V_OFF", n.QK_WORDS, "Word of v in an input block.")
    n.add("AB_OFF", n.QK_WORDS + n.V_WORDS, "Word of ab in an input block.")
    n.add("IN_WORDS", n.QK_WORDS + n.V_WORDS + n.AB_WORDS, "Words of an input block.")
    # ab_w record of a head (gdn_decode's pack_ab_w): alpha | beta [D] bf16, A, dt_bias fp32
    n.add("ABW_A", n.D, "Word of A in an ab_w record.")
    n.add("ABW_DT", n.D + 1, "Word of dt_bias in an ab_w record.")
    n.add("ABW_WORDS", n.D + 16, "Words of an ab_w record.")
    n.add("PRE_STRIDE", n.ABW_WORDS - n.ABW_A, "Words of a head in the ab part of the pre block.")
    assert n.V_HEADS * n.PRE_STRIDE == n.AB_WORDS, "the A, dt_bias of all the heads fill one ab part"
    # Output slot: T o rows of a unit (bf16), or 1 / S_SLOTS of a unit state
    n.add("OUT_WORDS", n.T * n.VC // 2, "Words of an output slot.")
    n.add("S_SLOTS", n.S_WORDS // n.OUT_WORDS, "Output slots of a unit state.")
    assert n.S_HALF_WORDS % n.OUT_WORDS == 0
    # Scratch of a core (fp32): q, k of a token (k twice), 1 / norms, a, b, gate table
    n.add("SCR_Q", 0, "Word of q in the scratch.")
    n.add("SCR_K", n.DK, "Word of k in the scratch (2 DK).")
    n.add("SCR_IQ", 3 * n.DK, "Word of 1 / |q| of the tokens in the scratch.")
    n.add("SCR_IK", 3 * n.DK + n.LANES, "Word of 1 / |k| of the tokens in the scratch.")
    n.add("SCR_A", 3 * n.DK + 2 * n.LANES, "Word of a of the tokens in the scratch.")
    n.add("SCR_B", 3 * n.DK + 3 * n.LANES, "Word of b of the tokens in the scratch.")
    n.add("SCR_TAB", 3 * n.DK + 4 * n.LANES, "Word of the gate table in the scratch (3 LANES).")
    n.add("SCR_WORDS", 3 * n.DK + 7 * n.LANES, "Words of the scratch.")
    n.add("Q_SCALE", float(bfloat16(1.0 / math.sqrt(n.DK))), "Scale of q: 1 / sqrt(DK) in bf16.")
    n.add("SCALE_MIN", 2.0 ** -64, "Smallest state scale before the kernel folds it into S.")
    # RTP buffer of a core (int32): the host writes it for each launch
    n.add("RTP_IDX_L", 0, "Index in the RTP buffer: the tokens (L) of this launch.")
    n.add("RTP_LEN", 1, "int32 in the RTP buffer of a core.")
    n.add("RTP_BUF_NAME", "gp_rtp", "The RTP buffer of core (c, k) is <RTP_BUF_NAME>_<c>_<k>.")
    n.add("RTP_LOCK_NAME", "gp_rtp_lock", "The RTP lock of core (c, k) is <RTP_LOCK_NAME>_<c>_<k>.")
    n.add("MAX_L", 2048, "Most tokens (L) of a launch (the shim BD sizes hold Lp rows).")
    # Ping-pong buffer of a core (int32)
    n.add("PP_IDX_S", 0, "Index in the ping-pong buffer: the slot of the next state unit.")
    n.add("PP_IDX_IN", 1, "Index in the ping-pong buffer: the slot of the next input block.")
    n.add("PP_IDX_OUT", 2, "Index in the ping-pong buffer: the slot of the next output.")
    n.add("PP_LEN", 3, "int32 in the ping-pong buffer of a core.")
    # Shim DMA channels
    n.add("SHIM_MM2S_S", 0, "Shim MM2S channel of the state.")
    n.add("SHIM_MM2S_QK", 1, "Shim MM2S channel of q|k.")
    n.add("SHIM_MM2S_V", 2, "Shim MM2S channel of v.")
    n.add("SHIM_MM2S_AB", 3, "Shim MM2S channel of ab (and A, dt_bias).")
    n.add("SHIM_S2MM_PAIR0", 0, "Shim S2MM channel of pair 0; pair p uses SHIM_S2MM_PAIR0 + p.")
    return n


def design(n):
    half_ty = vector(n.S_HALF_WORDS, np.int32)
    s_ty = vector(n.S_WORDS, np.int32)
    in_ty = vector(n.IN_WORDS, np.int32)
    out_ty = vector(n.OUT_WORDS, np.int32)
    scr_ty = vector(n.SCR_WORDS, np.int32)
    qk_ty = vector(n.QK_WORDS, np.int32)
    v_ty = vector(n.V_WORDS, np.int32)
    ab_ty = vector(n.AB_WORDS, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)

    # Mem tile DMA channels. From the shim (mem south 0..3) the mem switch
    # reaches S2MM {0,2,3} {1,2,3} {4,6,7} {5,6,7}; from the cores (mem north
    # 0..3) S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7} (AIE4 spec Figure
    # 6-7). MM2S 4 and 9 reach each south port.
    MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB = 0, 1, 4, 5
    MT_MM2S_BCAST = 5
    MT_S2MM_OUT = (2, 3, 6, 7)  # output of core r
    MT_MM2S_PAIR = (4, 9)       # output of pair p

    def core_tile(ct, c, r, gdn_prefill_core, zero_int32):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        # The low halves of a unit in bank 2, the high halves in bank 3
        s = [buffer(ct, half_ty, name=f"gp_s{i}_{tag}", mem_bank=2 + i % 2) for i in range(4)]
        inb = [buffer(ct, in_ty, name=f"gp_in{i}_{tag}", mem_bank=i) for i in range(2)]
        out = [buffer(ct, out_ty, name=f"gp_out{i}_{tag}", mem_bank=i) for i in range(2)]
        scr = buffer(ct, scr_ty, name=f"gp_scr_{tag}", mem_bank=0)
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        pp = buffer(ct, pp_ty, name=f"gp_pp_{tag}")

        s_prod = lock(ct, lock_id=LOCK_S_PROD, init=4)
        s_cons = lock(ct, lock_id=LOCK_S_CONS, init=0)
        in_prod = lock(ct, lock_id=LOCK_IN_PROD, init=2)
        in_cons = lock(ct, lock_id=LOCK_IN_CONS, init=0)
        out_prod = lock(ct, lock_id=LOCK_OUT_PROD, init=2)
        out_cons = lock(ct, lock_id=LOCK_OUT_CONS, init=0)
        rtp_lock = lock(ct, init=0, sym_name=core_name(n.RTP_LOCK_NAME, c, r))

        nr = n.COL_NR[c]
        head0 = n.HEAD_STEP * n.COL_M0[c] + r // 2
        # bf16 offset of the v columns of the unit in a v token (HEAD_STEP heads)
        vcol = (r // 2) * n.DV + (r % 2) * n.VC

        @core(ct, stack_size=2048)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            for _ in range_(sys.maxsize):  # one iteration a launch
                acquire(rtp_lock)
                gdn_prefill_core(*s, inb[0], inb[1], out[0], out[1], scr, rtp, pp,
                                 constant(nr), constant(head0), constant(vcol),
                                 *[constant(CORE_LOCK_BASE + i) for i in
                                   (LOCK_S_PROD, LOCK_S_CONS, LOCK_IN_PROD, LOCK_IN_CONS,
                                    LOCK_OUT_PROD, LOCK_OUT_CONS)])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, CT_S2MM_S, [Bd(b, s_prod, s_cons) for b in s]),
                Chain(DMAChannelDir.S2MM, CT_S2MM_IN, [Bd(b, in_prod, in_cons) for b in inb]),
                Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(b, out_cons, out_prod) for b in out]),
            ])

    def mem_tile(mt, c):
        """The mem tile of column c."""
        cores = range(n.CORES)
        slots = range(MT_SLOTS)
        sb = [[buffer(mt, s_ty, name=f"gp_mt_s{r}_{i}_{c}") for i in slots] for r in cores]
        qk = [buffer(mt, qk_ty, name=f"gp_mt_qk{i}_{c}") for i in slots]
        vb = [buffer(mt, v_ty, name=f"gp_mt_v{i}_{c}") for i in slots]
        ab = [buffer(mt, ab_ty, name=f"gp_mt_ab{i}_{c}") for i in slots]
        ob = [[buffer(mt, out_ty, name=f"gp_mt_o{r}_{i}_{c}") for i in slots] for r in cores]

        def pair():
            return lock(mt, init=1), lock(mt, init=0)  # free, full

        s_lk = [[pair() for _ in slots] for _ in cores]
        qk_lk = [pair() for _ in slots]
        v_lk = [pair() for _ in slots]
        ab_lk = [pair() for _ in slots]
        o_lk = [[pair() for _ in slots] for _ in cores]

        def fill(b, lk):
            return Bd(b, lk[0], lk[1])

        def drain(b, lk):
            return Bd(b, lk[1], lk[0])

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_S, [fill(sb[r][i], s_lk[r][i]) for i in slots for r in cores]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_QK, [fill(qk[i], qk_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [fill(vb[i], v_lk[i]) for i in slots]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_AB, [fill(ab[i], ab_lk[i]) for i in slots]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_BCAST,
                  [bd for i in slots
                   for bd in (drain(qk[i], qk_lk[i]), drain(vb[i], v_lk[i]), drain(ab[i], ab_lk[i]))]),
        ]
        for r in cores:
            chains.append(Chain(DMAChannelDir.MM2S, r, [drain(sb[r][i], s_lk[r][i]) for i in slots]))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_OUT[r], [fill(ob[r][i], o_lk[r][i]) for i in slots]))
        for p, channel in enumerate(MT_MM2S_PAIR):
            chains.append(Chain(DMAChannelDir.MM2S, channel,
                                [drain(ob[r][i], o_lk[r][i]) for i in slots for r in (2 * p, 2 * p + 1)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

        return MT_S2MM_S, MT_S2MM_QK, MT_S2MM_V, MT_S2MM_AB

    @device(AIEDevice.npu3)
    def _():
        gdn_prefill_core = external_func(
            "gdn_prefill_core",
            inputs=[half_ty] * 4 + [in_ty, in_ty, out_ty, out_ty, scr_ty, rtp_ty, pp_ty] + [np.int32] * 9,
            link_with="gdn_prefill.o")
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with="gdn_prefill.o")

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
            for r in range(n.CORES):
                core_tile(cores[c][r], c, r, gdn_prefill_core, zero_int32)
            mt_in = mem_tile(mems[c], c)

            for shim_ch, mt_ch in zip((n.SHIM_MM2S_S, n.SHIM_MM2S_QK, n.SHIM_MM2S_V, n.SHIM_MM2S_AB), mt_in):
                dma_flow(shims[c], shim_ch, mems[c], mt_ch)
            for r in range(n.CORES):
                dma_flow(mems[c], r, cores[c][r], CT_S2MM_S)
                dma_flow(mems[c], MT_MM2S_BCAST, cores[c][r], CT_S2MM_IN)
                dma_flow(cores[c][r], CT_MM2S_OUT, mems[c], MT_S2MM_OUT[r])
            for p, channel in enumerate(MT_MM2S_PAIR):
                dma_flow(mems[c], channel, shims[c], n.SHIM_S2MM_PAIR0 + p)

        # The host makes the sequence (host/gdn_prefill_seq.hpp). With no
        # sequence, aiebu-asm crashes on the full ELF of aiecc (not used): an
        # empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default gdn_prefill/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write gdn_prefill_params.hpp to PATH, not the design")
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
