#
# attn_prefill/iron/attn_prefill_row_design.py -- prefill attention (causal) with ROWS_Q q rows a core and
# stream-fed MMAC leaves, for each pos + L up to the cache rows, on the 12 cores of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The attn_prefill_row design. It is the only place of the numbers.

  python3 attn_prefill_row_design.py [--config PATH]                 print the design (MLIR)
  python3 attn_prefill_row_design.py [--config PATH] --header PATH   write attn_prefill_row_params.hpp

The config (default attn_prefill/config.toml) has the model numbers. The kernel (kernel/attn_prefill_row.cc,
kernel/asm_row/gen_attn_asm.py) and the host (host/attn_prefill_seq.hpp, namespace attn_prefill_row) include
attn_prefill_row_params.hpp.

Sizes: TUNED for HEAD_DIM 256, Q_HEADS 16, KV_HEADS 2. GENERAL (the same kernel, sizes from the config): HEAD_DIM 256,
Q_HEADS / KV_HEADS in 4, 8, 16 (a core holds ROWS_Q = 64 q rows = TOKENS tokens x GROUP q heads), KV_HEADS 1 to 4.
Other sizes: this file stops with a message.

L tokens at pos .. pos + L - 1 against the cache rows 0 .. pos + L - 1. The key count is a run-time value: the host
puts pos, L, the key blocks of the call (`blocks` of BLK keys, a multiple of ROWS, pos + L <= BLK blocks) and the
lengths of the shim BDs that depend on them in a header block (HDR_WORDS words), the first block on the K channel.
Core (c, 0) keeps the first words in L1 and releases the header lock; the uC of column c copies the lengths into the
shim BDs. One sequence a L.

A round = ROWS token groups of TOKENS tokens, one a core: column c has the groups c, c + COLS, ..; core r of round
j has group c + COLS (ROWS j + r). For each kv head the column does: the transposer (V^T of the head into the
scratch buffer in DDR), then its rounds. The rounds of a column are in at most K_CLASSES classes of rounds in a row
(a shim BD each, by L only). A round reads the K blocks and the V^T pass units that the last token of its class can
see (host: class_blocks).

Per column:
  shim MM2S SHIM_K: header block, natural V blocks, K blocks --> mem S2MM MT_S2MM_K (two block slots) --> mem MM2S
                  MT_MM2S_K (gather to image order) --> stream port 0 of the four cores (broadcast)
  shim MM2S SHIM_V: V^T pass units from the scratch buffer --> mem S2MM MT_S2MM_V (two slots) --> mem MM2S
                  MT_MM2S_V (gather to image order) --> stream port 1 of the four cores (broadcast)
  shim MM2S SHIM_Q: q  --> mem S2MM MT_S2MM_Q (two item slots)
  shim MM2S SHIM_G: gate --> mem S2MM MT_S2MM_G (two item slots)      (HAS_GATE only)
                  --> mem MM2S MT_MM2S_QG[r] (q of core r in step order, then its gate) --> core r S2MM CT_S2MM_QG
                  (no HAS_GATE: q only; the finalize writes y / l into the P buffer, which is the out chunk)
  core r MM2S CT_MM2S_OUT (out chunks; V^T chunks of the transposer) --> mem S2MM MT_S2MM_O[r] --> mem MM2S
                  MT_MM2S_O (cores 0..3 in turn) --> shim S2MM SHIM_OUT

Locks (counting semaphores):
  core: header: ready (init 0: core (c, 0) releases it when the header is in L1; the uC of the column takes it)
        q:     prod (init 0: the kernel opens it) and cons (init 0)
        gate:  prod (init 0: the kernel opens the P buffer for a gate chunk) and cons (init 0)   (HAS_GATE only)
        out:   cons (init 0: a chunk in the P buffer is ready) and done (init 0: it is sent)
  mem:  K, V, q, gate and out: free and full of each slot
All DMA chains are rings and a launch leaves them where the next one starts: `rerun` works.
"""

import argparse
import math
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
    flow,
    lock,
    mem,
    memtile_dma,
    packetflow,
    shim_dma_allocation,
    tile,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, runtime_sequence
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
    "HEAD_DIM": (int, "Dimension of a head (q, k and v)."),
    "Q_HEADS": (int, "Query heads."),
    "KV_HEADS": (int, "Key / value heads."),
    "HAS_GATE": (bool, "The output is gated: out = sigmoid(gate) x attention. false: no gate channel, BD, buffer or "
                       "argument, and the finalize is y / l."),
}

FIRST_ROW = 2  # array row of the first core
STACK_BYTES = 3072

# Explicit Core L1 byte addresses (4 banks of 32 KiB: 0x00000, 0x08000, 0x10000, 0x18000;
# P in Bank 0, y[0..3] in Banks 1 & 2, q in Bank 3 -> zero Core L1 bank conflicts in QK, PV, and attn_fin_asm)
L1_IMG_ADDR = 0x01C00   # 4096 B  (0x1000, Bank 0)
L1_XB_ADDR = 0x02C00    # 4096 B  (0x1000, Bank 0)
L1_OL_ADDR = 0x03C00    # 512 B   (0x0200, Bank 0)
L1_HDR_ADDR = 0x03E00   # 128 B   (0x0080, Bank 0)
L1_P_ADDR = 0x04000     # 16384 B (0x4000, Bank 0)
L1_Y_ADDRS = (0x08000, 0x0C000, 0x10000, 0x14000)  # 4 x 16 KiB across Banks 1 & 2
L1_Q_ADDR = 0x18000     # 32768 B (0x8000, Bank 3)

# Core DMA channels
CT_S2MM_QG = 0   # q, then the gate chunks of each round
CT_MM2S_OUT = 0  # the out chunks of each round (and the V^T chunks of the transposer)
# Core stream ports
PORT_K = 0       # header block, natural V images, K images
PORT_V = 1       # V^T images

# Mem tile DMA channels
MT_S2MM_K = 0
MT_S2MM_V = 1
MT_S2MM_Q = 4
MT_S2MM_G = 5
MT_S2MM_O = (2, 3, 6, 7)   # the output of core r (north port r reaches it)
MT_MM2S_K = 0
MT_MM2S_V = 6
MT_MM2S_O = 4
MT_MM2S_QG = (1, 2, 3, 5)  # q and gate of core r (each reaches each core row)

# Core lock ids (the kernel gets CORE_LOCK_BASE + id)
LOCK_Q_PROD, LOCK_Q_CONS, LOCK_G_PROD, LOCK_G_CONS, LOCK_O_CONS, LOCK_O_DONE, LOCK_HDR = range(7)


def make_numbers(config):
    n = Numbers("attn_prefill_row", "attn_prefill/iron/attn_prefill_row_design.py")
    n.load_config(config, CONFIG)
    n.add("PROGRAM", "attn_prefill_row", "The name of this program in the package.")
    # Array
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column (a power of 2).")
    # Sizes that the kernel supports
    if n.HEAD_DIM != 256:
        sys.exit(f"attn_prefill_row: HEAD_DIM {n.HEAD_DIM} is not supported (only 256. The kernel is written for "
                 "multiples of 64 from 128 on, but no other size was built: the old design of this op takes 256 only)")
    if n.Q_HEADS % n.KV_HEADS or n.Q_HEADS // n.KV_HEADS not in (4, 8, 16):
        sys.exit(f"attn_prefill_row: Q_HEADS {n.Q_HEADS} / KV_HEADS {n.KV_HEADS} is not supported (the q heads of a kv "
                 "head must be 4, 8 or 16: a core holds 64 q rows of whole tokens, a shim BD run is at most 4095 words)")
    if not 1 <= n.KV_HEADS <= 4:
        sys.exit(f"attn_prefill_row: KV_HEADS {n.KV_HEADS} is not supported (1 to 4; more heads were not built)")
    n.add("GROUP", n.Q_HEADS // n.KV_HEADS, "q heads of a kv head.")
    n.add("ROWS_Q", 64, "q rows of a core: the rows of an MMAC tile.")
    n.add("TOKENS", n.ROWS_Q // n.GROUP, "Tokens of a core in a round (a token group).")
    n.add("BLK", 64, "Keys of a block: the lanes of an MMAC tile.")
    n.add("STEPS", n.HEAD_DIM // 32, "MMAC steps of the QK tile (32 d each).")
    n.add("TILES", n.HEAD_DIM // 64, "d tiles of the PV product (64 d each).")
    n.add("PASS", 2, "Key blocks of a pass: QK + exp2 of PASS blocks (P in L1), then PV of these blocks.")
    n.add("CHUNK_ROWS", n.ROWS_Q // 2, "q rows of a gate / out chunk (2 chunks a q block; whole tokens).")
    n.add("CHUNK_TILES", n.TILES // 2, "V^T d tiles of an out chunk of the transposer (2 chunks a key block).")
    n.add("SCORE_SCALE", math.log2(math.e) / math.sqrt(n.HEAD_DIM),
          "Score scale: log2(e) / sqrt(HEAD_DIM) (the softmax is in base 2).")
    n.add("BIAS0", (895.0 + 1.0 / 2048) / n.SCORE_SCALE,
          "Row bias of the scores before the scale: the exp2 unit takes 895 + x; minus the reference score of the row.")
    n.add("NEG_INF", -1.0e30, "A score that the row maximum ignores.")
    n.add("MASK_LANE", 1, "Lane of token 0 in a bias x row and a bias image piece (lane 0 is the row bias).")
    assert n.MASK_LANE + n.TOKENS <= 32
    # Buffers (int32 words)
    n.add("ROW_WORDS", n.HEAD_DIM // 2, "int32 of one key (or value) row.")
    n.add("BLOCK_WORDS", n.BLK * n.ROW_WORDS, "int32 of a K (or V, or V^T) block.")
    n.add("BLOCK_SHIFT", n.BLOCK_WORDS.bit_length() - 1, "log2(BLOCK_WORDS): the kernel makes blocks from a BD length.")
    assert 1 << n.BLOCK_SHIFT == n.BLOCK_WORDS
    n.add("Q_WORDS", n.GROUP * n.HEAD_DIM // 2, "int32 of the q (or gate, or out) of a token and a kv head.")
    if n.Q_WORDS > 4095:
        sys.exit(f"attn_prefill_row: Q_HEADS / KV_HEADS x HEAD_DIM = {2 * n.Q_WORDS} is not supported (a shim BD run is at "
                 "most 4095 words)")
    n.add("CORE_WORDS", n.TOKENS * n.Q_WORDS, "int32 of the q (or gate, or out) of a core in a round (= BLOCK_WORDS).")
    assert n.CORE_WORDS == n.BLOCK_WORDS
    n.add("ITEM_WORDS", n.ROWS * n.CORE_WORDS, "int32 of the q (or gate, or out) of a round.")
    n.add("CHUNK_WORDS", n.CORE_WORDS // 2, "int32 of a gate / out chunk (and of a V^T chunk of the transposer).")
    n.add("P_WORDS", n.PASS * 2048, "int32 of the P buffer (PASS key blocks x 64 rows x 64 bf16).")
    assert n.CHUNK_WORDS <= n.P_WORDS
    n.add("VT_PASS_WORDS", n.PASS * n.BLOCK_WORDS, "int32 of the V^T of a pass ([d tile][block][64 d][64 keys]).")
    n.add("Y_WORDS", n.ROWS_Q * 64, "int32 of a d tile of y (fp32 [row][64]).")
    n.add("OL_ELEMS", 256, "bf16 of the ones + l buffer: 32 ones, pad, l (fp32) at fp32 index L_AT, the rescale "
          "counts of the rows (16 bit) at index CNT_AT.")
    n.add("L_AT", 32, "fp32 index of l in the ones + l buffer.")
    n.add("CNT_AT", 192, "16-bit index of the ROWS_Q rescale counts in the ones + l buffer.")
    assert 2 * n.L_AT + 2 * n.ROWS_Q <= n.CNT_AT and n.CNT_AT + n.ROWS_Q <= n.OL_ELEMS
    # Softmax range: a row whose l is above L_LIMIT is scaled by 2^-(SCORE_SCALE RESCALE_RAW) (y, l), and one more
    # lane (from RS_LANE) of its bias x row gets a 1; the bias image has -RESCALE_RAW in these lanes (exact in bf16).
    n.add("RS_LANE", n.MASK_LANE + n.TOKENS, "First lane of the rescale count in a bias x row and a bias image piece.")
    assert n.RS_LANE <= 24
    n.add("RESCALE_RAW", 256.0, "Step of the row bias (raw score units) of a rescale.")
    n.add("RESCALE", 2.0 ** -(n.SCORE_SCALE * n.RESCALE_RAW), "Factor of y and l of a rescale.")
    n.add("L_LIMIT", 2.0 ** 24, "l of a row above this value: rescale.")
    # Header block (the first block of the K channel of a launch)
    n.add("HDR_IDX_POS", 0, "Index in the header: the position of the first token.")
    n.add("HDR_IDX_L", 1, "Index in the header: L, the tokens of the call.")
    n.add("HDR_IDX_BLOCKS", 2, "Index in the header: key blocks of the call (a multiple of ROWS; pos + L <= BLK blocks).")
    n.add("HDR_IDX_ROUNDS", 3, "Index in the header: the rounds of column 0; + column.")
    n.add("K_CLASSES", 7, "Largest number of classes of rounds of a column (a shim BD each on K and on V^T).")
    n.add("HDR_IDX_PER", 3 + n.COLS, "Index in the header: the rounds of a class (rounds in a row with one block count).")
    n.add("HDR_IDX_CAP", 4 + n.COLS, "Index in the header: words of the V (and V^T) blocks of a kv head (a BD length).")
    n.add("HDR_IDX_LEN", 5 + n.COLS, "Index in the header: words of the K blocks of a round of class 0 of column 0 "
          "(a BD length); + K_CLASSES column + class.")
    n.add("HDR_IDX_HEADS", 5 + n.COLS + n.COLS * n.K_CLASSES, "Index in the header: the kv heads that a column runs "
          "(KV_HEADS; 1 in a short call: column c runs kv head c).")
    n.add("HDR_IDX_GSTRIDE", 6 + n.COLS + n.COLS * n.K_CLASSES, "Index in the header: token groups from a core to the "
          "next one (COLS: column c has the groups c, c + COLS, ..; 1 in a short call: each column has all groups).")
    n.add("HDR_BUF_WORDS", 32, "int32 of the header buffer of a core (one stream word: the words 0..15 of the key "
          "rows 0 and 1 of the header block; host: hdr_at).")
    assert n.HDR_IDX_GSTRIDE < n.HDR_BUF_WORDS
    n.add("HDR_WORDS", n.BLOCK_WORDS, "int32 of the header buffer of the host (one block; the first HDR_BUF_WORDS count).")
    n.add("HDR_PAIRS", n.STEPS * 16 - 1, "attn_hdr argument: the header block is 2 + 2 HDR_PAIRS stream words of 128 B.")
    # Core locks: the kernel uses the lock numbers (ids from CORE_LOCK_BASE), not arguments (program memory)
    for name, lock_id, doc in (("Q_PROD", LOCK_Q_PROD, "the q block can come"), ("Q_CONS", LOCK_Q_CONS, "the q block is in L1"),
                               ("G_PROD", LOCK_G_PROD, "a gate chunk can come"), ("G_CONS", LOCK_G_CONS, "the gate chunk is in L1"),
                               ("O_CONS", LOCK_O_CONS, "an out chunk is ready"), ("O_DONE", LOCK_O_DONE, "the out chunk is sent"),
                               ("HDR", LOCK_HDR, "the header is in L1 (core (c, 0); the uC takes it)")):
        n.add(f"CORE_LOCK_{name}", CORE_LOCK_BASE + lock_id, f"Core lock: {doc}.")
    n.add("HDR_BUF_NAME", "apr_hdr", "The header buffer of core (c, r) is <HDR_BUF_NAME>_<c>_<r>.")
    n.add("HDR_LOCK_NAME", "apr_hdr_lock", "The header lock of core (c, r) is <HDR_LOCK_NAME>_<c>_<r>.")
    # Shim channels: split K (AXI 0: MM2S 0/1, BDs 0..15) and V^T (AXI 1: MM2S 2/3 + S2MM 1, BDs 16..31)
    n.add("SHIM_K", 0, "Shim MM2S (AXI 0) of the header block, the natural V blocks and the K blocks.")
    n.add("SHIM_Q", 1, "Shim MM2S (AXI 0) of q.")
    n.add("SHIM_V", 2, "Shim MM2S (AXI 1) of the V^T pass units (from the scratch buffer).")
    n.add("SHIM_G", 3, "Shim MM2S (AXI 1) of the gate.")
    n.add("SHIM_OUT", 1, "Shim S2MM (AXI 1) of the output and of the V^T blocks (to the scratch buffer).")
    # Shim BDs: MM2S 0 / 1 and S2MM 0 have BDs 0..15, MM2S 2 / 3 and S2MM 1 16..31
    n.add("SHIM_BD_HDR", 0, "Shim BD of the header block (SHIM_K).")
    n.add("SHIM_BD_VNAT", 1, "Shim BD of the natural V blocks of a kv head (SHIM_K).")
    n.add("SHIM_BD_K", 2, "First shim BD of the K blocks (SHIM_K): + class of rounds.")
    n.add("SHIM_BD_Q", 12, "Shim BD of q (SHIM_Q): the groups; + 1: the dump pad.")
    assert n.SHIM_BD_K + n.K_CLASSES <= n.SHIM_BD_Q and n.SHIM_BD_Q + 2 <= 16
    n.add("SHIM_BD_GATE", 16, "Shim BD of the gate (SHIM_G): the groups; + 1: the dump pad.")
    n.add("SHIM_BD_OUT", 18, "Shim BD of the V^T blocks to the scratch (SHIM_OUT); + 1: the output of the groups; "
          "+ 2: the dump pad.")
    n.add("SHIM_BD_VT", 21, "First shim BD of the V^T pass units (SHIM_V): + class of rounds.")
    assert n.SHIM_BD_OUT + 3 <= n.SHIM_BD_VT and n.SHIM_BD_VT + n.K_CLASSES <= 32
    # make trace: one call (the sequence at the end of design(); host/trace_attn_prefill.cpp runs it)
    n.add("TRACE_L", 256, "Tokens of the traced call.")
    n.add("TRACE_POS", 1000, "pos of the traced call.")
    n.add("TRACE_BLOCKS", -(-(n.TRACE_POS + n.TRACE_L) // (n.BLK * n.ROWS)) * n.ROWS, "Key blocks of the traced call.")
    n.add("TRACE_KV_ROWS", n.TRACE_BLOCKS * n.BLK, "Rows of a head in the cache of the traced call.")
    return n


def design(n, trace_size=0):
    q_ty = vector(n.CORE_WORDS, np.int32)
    y_ty = vector(n.Y_WORDS, np.int32)
    ol_ty = vector(n.OL_ELEMS // 2, np.int32)
    p_ty = vector(n.P_WORDS, np.int32)
    img_ty = vector(1024, np.int32)
    hdr_ty = vector(n.HDR_BUF_WORDS, np.int32)
    blk_ty = vector(n.BLOCK_WORDS, np.int32)
    vt_ty = vector(n.VT_PASS_WORDS, np.int32)
    item_ty = vector(n.ITEM_WORDS, np.int32)

    step_dims = dict(sizes=[n.STEPS, n.BLK, 16], strides=[16, n.ROW_WORDS, 1])  # natural rows -> image / step order
    # V^T d tiles [64 d][64 keys] of a pass unit -> image order [half][64 d][32 keys] a tile
    vt_dims = dict(sizes=[n.TILES * n.PASS, 2, 64, 16], strides=[n.BLOCK_WORDS // n.TILES, 16, 32, 1])

    def core_tile(ct, c, r, kernel):
        """Core r of column c: L1 buffers, locks, the core body and its DMA."""
        tag = f"{c}_{r}"
        q = buffer(ct, q_ty, name=f"apr_q_{tag}", address=L1_Q_ADDR)
        y = [buffer(ct, y_ty, name=f"apr_y{t}_{tag}", address=L1_Y_ADDRS[t]) for t in range(n.TILES)]
        ol = buffer(ct, ol_ty, name=f"apr_ol_{tag}", address=L1_OL_ADDR)
        p = buffer(ct, p_ty, name=f"apr_p_{tag}", address=L1_P_ADDR)
        img = buffer(ct, img_ty, name=f"apr_img_{tag}", address=L1_IMG_ADDR)
        xb = buffer(ct, img_ty, name=f"apr_xb_{tag}", address=L1_XB_ADDR)
        hdr = buffer(ct, hdr_ty, name=f"{n.HDR_BUF_NAME}_{tag}", address=L1_HDR_ADDR)
        q_prod = lock(ct, lock_id=LOCK_Q_PROD, init=0)
        q_cons = lock(ct, lock_id=LOCK_Q_CONS, init=0)
        if n.HAS_GATE:  # no gate: the kernel never takes these locks
            g_prod = lock(ct, lock_id=LOCK_G_PROD, init=0)
            g_cons = lock(ct, lock_id=LOCK_G_CONS, init=0)
        o_cons = lock(ct, lock_id=LOCK_O_CONS, init=0)
        o_done = lock(ct, lock_id=LOCK_O_DONE, init=0)
        lock(ct, lock_id=LOCK_HDR, init=0, sym_name=f"{n.HDR_LOCK_NAME}_{tag}")

        @core(ct, stack_size=STACK_BYTES)
        def _():
            for _ in range_(sys.maxsize):  # one iteration a launch
                kernel(q, *[y[t % n.TILES] for t in range(4)], ol, p, img, xb, hdr, constant(c), constant(r))

        chunk = dict(length=n.CHUNK_WORDS)
        qg = [Bd(q, q_prod, q_cons)]  # the q block, then (gate) the 2 gate chunks into P
        if n.HAS_GATE:
            qg += [Bd(p, g_prod, g_cons, **chunk), Bd(p, g_prod, g_cons, **chunk)]
        chains = [
            Chain(DMAChannelDir.S2MM, CT_S2MM_QG, qg),
            Chain(DMAChannelDir.MM2S, CT_MM2S_OUT, [Bd(p, o_cons, o_done, **chunk)]),
        ]

        @mem(ct)
        def _(block):
            dma_chains(block, chains)

    def mem_tile(mt, c):
        """The mem tile of column c: the K block and V^T pass slots, the q, gate and out items."""
        kb = [buffer(mt, blk_ty, name=f"apr_kb{i}_{c}") for i in range(2)]
        vb = [buffer(mt, vt_ty, name=f"apr_vb{i}_{c}") for i in range(2)]
        mq = [buffer(mt, item_ty, name=f"apr_mq{i}_{c}") for i in range(2)]
        mg = [buffer(mt, item_ty, name=f"apr_mg{i}_{c}") for i in range(2)] if n.HAS_GATE else []
        mo = [[buffer(mt, q_ty, name=f"apr_mo{r}_{i}_{c}") for i in range(2)] for r in range(n.ROWS)]
        k_prod = lock(mt, init=2)
        k_cons = lock(mt, init=0)
        v_prod = lock(mt, init=2)
        v_cons = lock(mt, init=0)
        mq_free = [lock(mt, init=n.ROWS) for _ in range(2)]
        mq_full = [lock(mt, init=0) for _ in range(2)]
        mg_free = [lock(mt, init=n.ROWS) for _ in range(2)] if n.HAS_GATE else []
        mg_full = [lock(mt, init=0) for _ in range(2)] if n.HAS_GATE else []
        mo_free = [[lock(mt, init=1) for _ in range(2)] for _ in range(n.ROWS)]
        mo_full = [[lock(mt, init=0) for _ in range(2)] for _ in range(n.ROWS)]

        chains = [
            Chain(DMAChannelDir.S2MM, MT_S2MM_K, [Bd(b, k_prod, k_cons) for b in kb]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_V, [Bd(b, v_prod, v_cons) for b in vb]),
            Chain(DMAChannelDir.S2MM, MT_S2MM_Q,
                  [Bd(mq[i], mq_free[i], mq_full[i], acquire_count=n.ROWS, release_count=n.ROWS) for i in range(2)]),
        ]
        if n.HAS_GATE:
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_G, [Bd(mg[i], mg_free[i], mg_full[i], acquire_count=n.ROWS,
                                                                  release_count=n.ROWS) for i in range(2)]))
        chains += [
            Chain(DMAChannelDir.MM2S, MT_MM2S_K, [Bd(b, k_cons, k_prod, **step_dims) for b in kb]),
            Chain(DMAChannelDir.MM2S, MT_MM2S_V, [Bd(b, v_cons, v_prod, **vt_dims) for b in vb]),
            # cores 0..3 of each round in turn
            Chain(DMAChannelDir.MM2S, MT_MM2S_O,
                  [Bd(mo[r][i], mo_full[r][i], mo_free[r][i]) for i in range(2) for r in range(n.ROWS)]),
        ]
        for r in range(n.ROWS):
            mine = dict(offset=r * n.CORE_WORDS, length=n.CORE_WORDS)
            qg = []
            for i in range(2):
                qg.append(Bd(mq[i], mq_full[i], mq_free[i], **mine, **step_dims))
                if n.HAS_GATE:
                    qg.append(Bd(mg[i], mg_full[i], mg_free[i], **mine))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_QG[r], qg))
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_O[r],
                                [Bd(mo[r][i], mo_free[r][i], mo_full[r][i]) for i in range(2)]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        kernel = external_func("attn_prefill_row_core",
                               inputs=[q_ty, y_ty, y_ty, y_ty, y_ty, ol_ty, p_ty, img_ty, img_ty, hdr_ty]
                               + [np.int32] * 2, link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0 (packet id = column), on the two
        # Control32 channels: the sequence runs on uC 0 only. Make all token flows before the launch routes.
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
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, kernel)
            mem_tile(mems[c], c)
        # The broadcast flows first: they are the hardest to place.
        for c in range(n.COLS):
            for r in range(n.ROWS):
                flow(mems[c], WireBundle.DMA, MT_MM2S_K, cores[c][r], WireBundle.Core, PORT_K)
                flow(mems[c], WireBundle.DMA, MT_MM2S_V, cores[c][r], WireBundle.Core, PORT_V)
        for c in range(n.COLS):
            dma_flow(shims[c], n.SHIM_K, mems[c], MT_S2MM_K)
            dma_flow(shims[c], n.SHIM_V, mems[c], MT_S2MM_V)
            dma_flow(shims[c], n.SHIM_Q, mems[c], MT_S2MM_Q)
            if n.HAS_GATE:
                dma_flow(shims[c], n.SHIM_G, mems[c], MT_S2MM_G)
            for r in range(n.ROWS):
                dma_flow(mems[c], MT_MM2S_QG[r], cores[c][r], CT_S2MM_QG)
                dma_flow(cores[c][r], CT_MM2S_OUT, mems[c], MT_S2MM_O[r])
            dma_flow(mems[c], MT_MM2S_O, shims[c], n.SHIM_OUT)

        if not trace_size:
            # The host makes the sequence (host/attn_prefill_seq.hpp). With no sequence, aiebu-asm crashes on the full
            # ELF of aiecc (not used): an empty one.
            @runtime_sequence(vector(1, np.int32))
            def _(_unused):
                pass
            return

        # ---- make trace: the column 0 cores and its mem tile, and one call of TRACE_L tokens at TRACE_POS (a copy of
        # prefill in host/attn_prefill_seq.hpp on one uC: the columns go phase by phase; the header block is the start
        # of the scratch buffer, so the call has 6 buffers as the old program: trace.toml; no gate: 5 buffers, no `gate`:
        # trace_nogate.toml) ----
        from design.common import trace_api as ptrace  # NPU_Visualization (trace.mk sets PYTHONPATH)
        traces = ptrace.add_traces(trace_size, cores=cores[0], memtiles=mems[:1],
                                   memtile_channel=(MT_S2MM_K, MT_MM2S_K), first_packet_id=16)
        L, blocks, kv_rows = n.TRACE_L, n.TRACE_BLOCKS, n.TRACE_KV_ROWS
        groups = -(-L // n.TOKENS)
        head_words, cap_words = kv_rows * n.ROW_WORDS, blocks * n.BLOCK_WORDS
        row_words = n.KV_HEADS * n.Q_WORDS
        gate_row_words = (2 * n.Q_HEADS + 2 * n.KV_HEADS) * n.HEAD_DIM // 2  # a qkv row; the gate is its second part
        gate_at = n.Q_HEADS * n.HEAD_DIM // 2
        step = n.COLS * n.TOKENS
        tile_words = n.BLOCK_WORDS // n.TILES
        vt_at = n.HDR_WORDS                      # the V^T of the kv heads in the scratch buffer
        dump = vt_at + n.KV_HEADS * cap_words    # the dump area
        names = {}
        for c in range(n.COLS):
            for key, channel, direction in (
                    ("k", n.SHIM_K, DMAChannelDir.MM2S), ("v", n.SHIM_V, DMAChannelDir.MM2S),
                    ("q", n.SHIM_Q, DMAChannelDir.MM2S), ("g", n.SHIM_G, DMAChannelDir.MM2S),
                    ("o", n.SHIM_OUT, DMAChannelDir.S2MM)):
                if key == "g" and not n.HAS_GATE:
                    continue
                names[key, c] = f"apr_shim_{key}_{c}"
                shim_dma_allocation(names[key, c], shims[c], direction, channel)
        col_groups = [(groups - c + n.COLS - 1) // n.COLS if groups > c else 0 for c in range(n.COLS)]
        cols = [c for c in range(n.COLS) if col_groups[c]]

        def linear(name, bd, buf, at, words, **kw):
            npu_dma_memcpy_nd(metadata=name, bd_id=bd, mem=buf, offsets=[0, 0, 0, at], sizes=[1, 1, 1, words],
                              strides=[0, 0, 0, 1], **kw)

        q_t = vector(groups * n.TOKENS * row_words, np.int32)
        gate_t = vector(groups * n.TOKENS * gate_row_words, np.int32)
        cache_t = vector(n.KV_HEADS * head_words, np.int32)
        scratch_t = vector(dump + (n.ROWS - 1) * n.CORE_WORDS, np.int32)

        def body(q, gate, k, v, scratch, out):  # gate: None without HAS_GATE
            ptrace.start_traces(trace_size, traces)
            for c in cols:
                linear(names["k", c], n.SHIM_BD_HDR, scratch, 0, n.HDR_WORDS)
            for h in range(n.KV_HEADS):
                for c in cols:
                    ng = col_groups[c]
                    rounds = -(-ng // n.ROWS)
                    pad = rounds * n.ROWS - ng
                    at = c * n.TOKENS * row_words + h * n.Q_WORDS
                    linear(names["k", c], n.SHIM_BD_VNAT, v, h * head_words, cap_words)
                    linear(names["o", c], n.SHIM_BD_OUT, scratch, vt_at + h * cap_words, cap_words, issue_token=True)
                    npu_dma_memcpy_nd(metadata=names["k", c], bd_id=n.SHIM_BD_K, mem=k, offsets=[0, 0, 0, h * head_words],
                                      sizes=[rounds, 1, 1, cap_words], strides=[0, 0, 0, 1])
                    npu_dma_memcpy_nd(metadata=names["q", c], bd_id=n.SHIM_BD_Q, mem=q, offsets=[0, 0, 0, at],
                                      sizes=[ng, 1, n.TOKENS, n.Q_WORDS], strides=[step * row_words, 0, row_words, 1])
                    if n.HAS_GATE:
                        npu_dma_memcpy_nd(metadata=names["g", c], bd_id=n.SHIM_BD_GATE, mem=gate,
                                          offsets=[0, 0, 0, gate_at + c * n.TOKENS * gate_row_words + h * n.Q_WORDS],
                                          sizes=[ng, 1, n.TOKENS, n.Q_WORDS],
                                          strides=[step * gate_row_words, 0, gate_row_words, 1])
                    if pad:
                        linear(names["q", c], n.SHIM_BD_Q + 1, scratch, dump, pad * n.CORE_WORDS)
                        if n.HAS_GATE:
                            linear(names["g", c], n.SHIM_BD_GATE + 1, scratch, dump, pad * n.CORE_WORDS)
                for c in cols:
                    npu_dma_wait(names["o", c])  # the V^T of the head is in the scratch buffer
                for c in cols:
                    ng = col_groups[c]
                    rounds = -(-ng // n.ROWS)
                    pad = rounds * n.ROWS - ng
                    at = c * n.TOKENS * row_words + h * n.Q_WORDS
                    npu_dma_memcpy_nd(metadata=names["v", c], bd_id=n.SHIM_BD_VT, mem=scratch,
                                      offsets=[0, 0, 0, 0, vt_at + h * cap_words],
                                      sizes=[rounds, blocks // n.PASS, n.TILES, n.PASS, tile_words],
                                      strides=[0, n.PASS * n.BLOCK_WORDS, tile_words, n.BLOCK_WORDS, 1])
                    npu_dma_memcpy_nd(metadata=names["o", c], bd_id=n.SHIM_BD_OUT + 1, mem=out, offsets=[0, 0, 0, at],
                                      sizes=[ng, 1, n.TOKENS, n.Q_WORDS], strides=[step * row_words, 0, row_words, 1],
                                      issue_token=pad == 0)
                    if pad:
                        linear(names["o", c], n.SHIM_BD_OUT + 2, scratch, dump, pad * n.CORE_WORDS, issue_token=True)
                # aiecc makes each S2MM BD send a token (issue_token or not): one wait for the out BD, one for the pad
                # BD. A token that stays would end the V^T wait of the next kv head too early.
                for c in cols:
                    npu_dma_wait(names["o", c])
                    if -col_groups[c] % n.ROWS:
                        npu_dma_wait(names["o", c])

        if n.HAS_GATE:
            @runtime_sequence(q_t, gate_t, cache_t, cache_t, scratch_t, q_t)
            def sequence(q, gate, k, v, scratch, out):
                body(q, gate, k, v, scratch, out)
        else:
            @runtime_sequence(q_t, cache_t, cache_t, scratch_t, q_t)
            def sequence(q, k, v, scratch, out):
                body(q, None, k, v, scratch, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the model config (TOML); default attn_prefill/config.toml")
    ap.add_argument("--header", metavar="PATH", help="write attn_prefill_row_params.hpp to PATH, not the design")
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


if __name__ == "__main__":
    main()
