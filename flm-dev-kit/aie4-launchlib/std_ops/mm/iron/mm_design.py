#
# mm/iron/mm_design.py -- y = act(x W^T + b) with M, K and N chosen at run time, 3 columns of npu3.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The images of the op `mm` (bf16 W): one design for the LLM projections and the vision tower. This file is the only place of
their numbers, and it is the image `mm` (4 cores a column) too.

  python3 <image>_design.py [--config PATH]                 print the design (MLIR)
  python3 <image>_design.py [--config PATH] --header PATH   write <image>_params.hpp

An image fixes only the cores of a column that work (ROWS) and GLU (PROGRAMS below). Everything else is a number of the call:
M (L), K, N, the bias, the activation, the y group, the split, the W buffers (2 or 3) and the y buffers (1 or 2).
The header of the image `mm` has the namespace `mm_img` (`mm` is the namespace of the host, host/mm_seq.hpp). The other images
have a small <image>_design.py that calls main(<image>), and the namespace <image>.
The config (mm/config.toml) has the granules M_PAD, K_PAD, N_PAD, X_K (the largest K of a call) and X_ROWS (the rows of the largest x block).

Splits (SPLITS). A split is how a call cuts its work: the passes (L tiles a core does against one W panel: the x block has
SEG_ROWS = 64 x ROWS x passes rows) and the parts (1: a W buffer holds a panel; 2: half a panel, for a K that whole panels do
not fit). s = 1 pass, whole panels; m = 2 passes; b = half panels. An image has a list of splits. The host (plan) takes the
split, the y group and the image with the least model cost (COSTS) among the ones whose buffers fit the mem tile for K.

Run time. The array is static. The host writes for each call (host/mm_seq.hpp, mem_tile_writes):
  - the mem tile: the reset of its channels, the start values of the `free` locks (a fill BD that waits for data HOLDS its free
    lock: the reset does not return it), the BD words of the call, and one task on each channel. The mem tile is ONE buffer
    [y group buffers | x block | W buffers]: every base address, length, step and wrap that depends on the call is written.
    Only the lock ids and the steps that never change are static.
  - the cores: the RTP word (groups, tiles of a group = G x passes, act) and the steps of a tile, then the lock `go`.

Bias and K padding. A row of the x block is [HEAD | x row]: HEAD = (1, 0 x 31) when the call has a bias, then K_PAD' - K zeros
(K_PAD' = K up to a multiple of K_PAD). The W stream has the same k order: step 0 is the bias step, then K_PAD' / 32 steps. So the
accumulators start at b, with no change of the leaf. The head columns come from DDR one time a segment (the head block at the start
of the weight buffer, HEAD_ROWS = X_ROWS rows). The mem tile has two x BDs: BD 0 the head, BD 1 the x rows. A call with no head
columns starts the channel at BD 1 (BD 1 then makes a ring of its own). A row of x with more than 4095 words has 3 dimensions.

  core      one call of the kernel (kernel/mm.cc) a launch: it runs the y groups. A y group is G x passes tiles of 64 rows x 64 n.
            x on stream port 0, W on port 1, the tile in the accumulators. y: 2 L1 slots, core MM2S.
  x         shim MM2S SHIM_MM2S_X -> mem S2MM MT_S2MM_X: the head columns, then the x block (SEG_ROWS rows) one time a segment.
            Mem MM2S MT_MM2S_X0 + r replays it to core r: for each W piece, tile ROWS i + r for each pass i (one BD: the passes
            are its 4th dimension, step ROWS x 64 rows).
  W         shim MM2S SHIM_MM2S_WA / _WB -> mem S2MM MT_S2MM_WA / _WB: the W pieces (panels or half panels) in turn into the W
            buffers of the call (2 or 3): piece q goes to buffer q mod W_BUFS; the even pieces on channel A, the odd ones on B.
            Mem MM2S MT_MM2S_W sends a buffer to the cores of the column (one broadcast), `passes` times in one BD (a dimension
            of step 0). A fill gives TOKENS = ROWS + 1 tokens: one to the W replay BD, one to the x replay BD of each core.
  y         core r MM2S -> mem S2MM MT_S2MM_Y0 + r: into a y group buffer [pass][panel][64 x ROWS rows][N_OUT / 2 words] (panel
            major: the steps of the S2MM BD do not depend on G). Mem MM2S MT_MM2S_Y -> shim S2MM SHIM_S2MM_OUT: the buffer row by
            row (the panels of a row in turn). y buffer 0 is at 0, y buffer 1 at Y_WORDS_MAX: so their base words are static.

The replay rings have TURNS_MAX = 6 BDs: BD t holds W buffer t mod 3 (its lock ids). Every call uses a prefix of the ring: whole panels
with 3 or 2 buffers take BDs 0..2 or 0..1, half panels take 0..5 (3 buffers) or 0..1 (2 buffers). The fill rings: A [0, 2, 1], B [1, 0, 2];
a call with 2 buffers takes BD 0 of each. The y rings: 2 BDs, a call with 1 y buffer takes BD 0. So no lock id is written at run time.

GLU (the image mm_glu: knob `glu`). A panel of W is 32 gate rows over 32 up rows; y is half as wide (N_OUT = 32 columns a panel). A tile
is one call of the asm leaf into the L1 buffer [gate | up], then a C epilogue (kernel/mm_glu.cc) writes h = bf16(bf16(act(gate)) up).

X_K and X_ROWS. A call has K up to X_K. The build stops with a message when no split of an image holds X_K (2 W buffers, 1 y buffer,
y group 4), or when a split has a block larger than X_ROWS. No image takes a lower K by itself.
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
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

# The IRON side of the launch library (aie4-launchlib/launchlib/iron)
from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE
from act_codes import ACT_BITS, add_act_codes  # common/act_codes.py: the codes of act

# The numbers of the config: {key: (type, doc)}.
CONFIG = {
    "M_PAD": (int, "Granule of M (L): the rows of a tile. A multiple of 64. The host does not round L."),
    "K_PAD": (int, "Granule of K: the host pads K (the head columns of x, the zeros of W) up to a multiple of it. A multiple of 32."),
    "N_PAD": (int, "Granule of N: the host rounds N up to a multiple of it. A multiple of 64 (a panel)."),
    "X_K": (int, "K of the x store: the largest K of a call (after the rounding to K_PAD). An image that cannot hold it stops the build."),
    "X_ROWS": (int, "Rows of x in the largest block of any image (a multiple of 64). A split with a larger block stops the build."),
}
# A key of an old config and its new name: the config reader says "K_MAX is now X_K".
RENAMED = {"K_MAX": "X_K"}

# The images: the cores of a column that work (`rows`), the splits that the host may take, and GLU. The largest y group of an image is the
# largest group of its splits (COSTS). Why more than one image: the W broadcast goes to every core of the column (an idle core would stop it),
# so the cores of a column are fixed. mm_t8 (1 core): faster for a short L (one 64-row tile: the fixed time of 1 core is less).
PROGRAMS = {
    "mm_t8": dict(rows=1, splits="sb"),
    "mm_h6": dict(rows=2, splits="sb"),
    "mm": dict(rows=4, splits="smb"),
    "mm_glu": dict(rows=4, splits="smb", glu=1),
    "mm_w": dict(rows=4, splits="qpt", w_bcast=1, group_max=32),
    "mm_glu_w": dict(rows=4, splits="qpt", glu=1, w_bcast=1, group_max=32),
}
# The namespace of the params header (default: the image name). `mm` is the namespace of the host.
NAMESPACES = {"mm": "mm_img"}
# The splits: (passes, parts). s: (1,1); m: (2,1); b: (1,2); q: (4,1); p: (2,3); t: (1,3).
SPLITS = {"s": (1, 1), "m": (2, 1), "b": (1, 2), "q": (4, 1), "p": (2, 3), "t": (1, 3)}
SPLIT_SLOTS = 3  # splits in the header (unused ones have PASSES 0)
# The cost model of plan() (host/mm_seq.hpp cost_us): for each image, split and y group G (4, 6, 8) the numbers (fixed_us, panel_ns, k_ns, row_ns):
# the time of a call is fixed_us + (panel_ns + k_ns K / 2048 + row_ns R / 64) ns for each panel of the busiest column in each segment.
# The numbers are the ones of the old images (step 2, calib.py): mm s = mm_s8, mm m = mm_m6, mm b = mm_b4 (G 4) and mm_b6 (G 6).
COSTS = {
    ("mm_t8", "s"): {4: (33.3, 52, 5646, 890), 6: (37.9, 9, 5698, 581), 8: (35.9, 98, 5508, 720)},
    ("mm_t8", "b"): {4: (36.0, 200, 5800, 900), 6: (39.0, 150, 5850, 620)},
    ("mm_h6", "s"): {4: (43.5, 0, 5431, 900), 6: (41.6, 0, 5591, 690)},
    ("mm_h6", "b"): {4: (46.0, 250, 5600, 900), 6: (44.0, 200, 5750, 700)},
    ("mm", "s"): {4: (48.6, 943, 5887, 256), 6: (46.7, 45, 6111, 621), 8: (44.7, 412, 5881, 311)},
    ("mm", "m"): {4: (66.8, 241, 7617, 400), 6: (66.1, 792, 7153, 387)},
    ("mm", "b"): {4: (71.6, 1515, 4420, 633), 6: (57.6, 546, 5659, 464)},
    ("mm_glu", "s"): {4: (48.0, 900, 6200, 260), 6: (46.5, 250, 6350, 380), 8: (45.0, 420, 6150, 260)},
    ("mm_glu", "m"): {4: (66.0, 350, 8200, 360), 6: (65.5, 320, 7950, 350)},
    ("mm_glu", "b"): {4: (50.0, 2589, 4854, 746), 6: (49.8, 509, 6939, 752)},
    ("mm_w", "q"): {4: (70.0, 60, 13800, 145), 6: (70.0, 60, 13800, 145), 8: (70.0, 60, 13800, 145)},
    ("mm_w", "p"): {4: (65.0, 60, 6900, 145), 6: (65.0, 60, 6900, 145), 8: (65.0, 60, 6900, 145)},
    ("mm_w", "t"): {4: (58.0, 80, 3500, 145), 6: (58.0, 80, 3500, 145), 8: (58.0, 80, 3500, 145)},
    ("mm_glu_w", "q"): {4: (70.0, 80, 14400, 160), 6: (70.0, 80, 14400, 160), 8: (70.0, 80, 14400, 160)},
    ("mm_glu_w", "p"): {4: (65.0, 80, 7200, 160), 6: (65.0, 80, 7200, 160), 8: (65.0, 80, 7200, 160)},
    ("mm_glu_w", "t"): {4: (58.0, 100, 3700, 160), 6: (58.0, 100, 3700, 160), 8: (58.0, 100, 3700, 160)},
}

FIRST_ROW = 2            # array row of the first core
STACK_BYTES = 4096
MT_BYTES = 3 << 20       # data memory of a mem tile
MT_BDS = 16              # BDs of a mem tile channel
MT_WRAP_MAX = 4095       # a mem tile BD wrap has 12 bits
LOCK_MAX = 63            # largest lock value
W_BUFS_MIN = 2           # W buffers every call has room for (the check of the build is for them)
W_BUFS_MAX = 3           # W buffers (rings) declared; a call has 2 or 3
Y_BUFS_MAX = 2           # y group buffers declared; a call has 1 or 2
POOL_MAX = 3             # mem tiles in a shared x wave (1: local only; 2, 3: cyclic inter-MEM read across columns)
TURNS_MAX = max(W_BUFS_MAX * POOL_MAX, math.lcm(W_BUFS_MAX, 2))  # BDs of a replay ring (up to 9 turns)
N_TILE = L_TILE = 64
K_INNER = 32
STEP_WORDS = N_TILE * K_INNER // 2   # int32 of a W step ([64 n][32 k] bf16)
MIN_STEPS = 5            # the asm leaf needs at least 5 MMAC steps
GROUP_MIN = 4            # the smallest y group

# The RTP word of a core: groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles << RTP_ACT_BITS | act. The codes of act: common/act_codes.py (mvm has the same).
RTP_ACT_BITS = 4
assert RTP_ACT_BITS >= ACT_BITS
RTP_TILES_BITS = 8       # the RTP word: groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles of a y group << RTP_ACT_BITS | act

# Core stream input ports and the DMA channel of y
CORE_PORT_X = 0
CORE_PORT_W = 1
CT_MM2S_Y = 0
# Core lock ids (the kernel gets CORE_LOCK_BASE + id). LOCK_GO: the host gives it for each call, after the RTP words.
LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GU, LOCK_GO = 0, 1, 2, 3   # LOCK_GU: GLU only, the private lock of the gu buffer

# Mem tile DMA channels. MM2S (0, 2, 5, 7) put each core on its own East/West inter-MEM read port (Spec Table 6-8).
# MM2S 3 broadcasts local W; MM2S 4 drains local y to the south port; S2MM 2..5 take the 4 cores.
MT_S2MM_X = 0
MT_S2MM_WA = 1
MT_S2MM_W1 = 6
MT_S2MM_WB = 7
MT_S2MM_W_BCAST = (MT_S2MM_WA, MT_S2MM_W1, MT_S2MM_WB)
MT_S2MM_Y0 = 2
MT_MM2S_X = (0, 2, 5, 7)
MT_MM2S_W = 3
MT_MM2S_Y = 4
MT_WFREE_ID0 = 0
MT_WREADY_ID0 = 6
MT_YFREE_ID0 = 12
MT_YFULL_ID0 = 14
W_LOCKS_BCAST = 6
TURNS_BCAST = 12


def mt_bytes(steps, seg_rows, parts, run_words, w_bufs, y_bufs):
    """Bytes of the mem tile buffers of a call with 1 y buffer (2 y buffers: buffer 1 is at Y_WORDS_MAX): the y group buffer (rows of
    run_words), the x block (rows of `steps` x 32 bf16), the W buffers (a panel or 1/parts of a panel). host/mm_seq.hpp arena() has the same sum."""
    assert y_bufs == 1
    steps_a = steps if parts == 1 else (steps + parts - 1) // parts
    return 4 * (y_bufs * seg_rows * run_words + seg_rows * steps * (K_INNER // 2) + w_bufs * steps_a * STEP_WORDS)


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(NAMESPACES.get(program, program), f"mm/iron/{program}_design.py")
    n.load_config(config, CONFIG, RENAMED)
    n.add("PROGRAM", program, "The name of this image in the package.")
    if n.M_PAD % L_TILE or n.N_PAD % N_TILE or n.K_PAD % K_INNER or n.K_PAD <= 0:
        sys.exit(f"{config}: M_PAD {n.M_PAD} must be a multiple of {L_TILE}, N_PAD {n.N_PAD} of {N_TILE}, K_PAD {n.K_PAD} of {K_INNER}")
    if n.X_K <= 0 or n.X_K % n.K_PAD or n.X_ROWS <= 0 or n.X_ROWS % L_TILE:
        sys.exit(f"{config}: X_K {n.X_K} must be a positive multiple of K_PAD {n.K_PAD}, X_ROWS {n.X_ROWS} a positive multiple of {L_TILE}")
    rows, splits, glu, w_bcast = knobs["rows"], knobs["splits"], int(knobs.get("glu", 0)), int(knobs.get("w_bcast", 0))
    n_out = N_TILE // 2 if glu else N_TILE
    if not 1 <= rows <= 4 or not 1 <= len(splits) <= SPLIT_SLOTS:
        sys.exit(f"{program}: rows {rows} must be 1 .. 4, splits '{splits}' 1 .. {SPLIT_SLOTS}")
    group = int(knobs.get("group_max", max(max(COSTS[(program, s)]) for s in splits)))
    # Each split: its block fits the head block (X_ROWS rows); the largest K it holds with 2 W buffers (3 for w_bcast), 1 y buffer and y group 4
    steps_x = n.X_K // K_INNER + 1  # the steps of X_K with the bias step
    req_w = W_BUFS_MAX if w_bcast else W_BUFS_MIN
    k_holds = {}
    for s in splits:
        passes, parts = SPLITS[s]
        seg = L_TILE * rows * passes
        if not w_bcast and seg > n.X_ROWS:
            sys.exit(f"{program}: split {s}: the x block of {seg} rows is larger than X_ROWS {n.X_ROWS} of {config}: set X_ROWS to at least {seg}")
        eff_pool = 1 if w_bcast else POOL_MAX
        if group * passes * eff_pool >= 1 << RTP_TILES_BITS or parts not in (1, 2, 3) or (parts == 2 and passes != 1) or (parts == 3 and passes > 2):
            sys.exit(f"{program}: split {s}: passes {passes} parts {parts}")
        st = steps_x
        while st >= MIN_STEPS and mt_bytes(st, seg, parts, GROUP_MIN * n_out // 2, req_w, 1) > MT_BYTES:
            st -= n.K_PAD // K_INNER
        k_holds[s] = max(0, (st - 1) * K_INNER)
    if max(k_holds.values()) < n.X_K:
        sys.exit(f"{program}: no split ({', '.join(f'{s}: K {k}' for s, k in k_holds.items())}) holds K {n.X_K} (X_K of {config}) in the mem tile "
                 f"(3 MiB, 2 W buffers, 1 y buffer, y group {GROUP_MIN}). Set X_K to at most {max(k_holds.values())}, or add a split (a design change)")
    n.add("K_INNER", K_INNER, "k of an MMAC step.")
    n.add("MIN_STEPS", MIN_STEPS, "The asm leaf needs at least 5 MMAC steps.")
    n.add("STEP_WORDS", STEP_WORDS, "int32 of a W step ([64 n][32 k] bf16).")
    n.add("N_TILE", N_TILE, "Output features of a panel (n of a tile).")
    n.add("L_TILE", L_TILE, "Rows of a tile.")
    n.add("HEAD_CAP", 1, "1: the image takes a bias and any K (head columns in the x block).")
    n.add("STEPS_MAX", steps_x, "The most MMAC steps of a call: X_K / 32 and the bias step.")
    n.add("ROWS", rows, "Cores of a column that work (rows of the array from FIRST_ROW).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("GROUP_MAX", group, "The largest y group of the image (panels): the largest of its splits.")
    n.add("GROUP_MIN", GROUP_MIN, "The smallest y group (panels). A call takes an even group from it up to the group of its split.")
    n.add("GLU", glu, "1: a panel is N_TILE / 2 gate rows over N_TILE / 2 up rows; y is h = act(gate) up, N_TILE / 2 wide a panel (the image mm_glu).")
    n.add("W_BCAST", w_bcast, "1: M-partitioned local x across 3 columns + 3-shim stream-broadcast W on SHIM_MM2S_WA.")
    n.add("N_OUT", n_out, "y columns of a panel.")
    n.add("SPLIT_COUNT", len(splits), "Splits of the image (SPLIT<i>_*: i < SPLIT_COUNT).")
    for i in range(SPLIT_SLOTS):
        s = splits[i] if i < len(splits) else ""
        passes, parts = SPLITS.get(s, (0, 0))
        costs = COSTS.get((program, s), {})
        n.add(f"SPLIT{i}_NAME", s, f"Split {i}: its name (s, m, b; empty: none).")
        n.add(f"SPLIT{i}_PASSES", passes, f"Split {i}: L tiles a core does against one W piece (the x block has 64 x ROWS x PASSES rows).")
        n.add(f"SPLIT{i}_PARTS", parts, f"Split {i}: W pieces of a panel (1: whole panels; 2: halves; 3: thirds).")
        s_gmax = group if (w_bcast and costs) else (max(costs) if costs else 0)
        n.add(f"SPLIT{i}_GROUP_MAX", s_gmax, f"Split {i}: the largest y group (panels).")
        for g in (4, 6, 8):
            fixed, panel, k_ns, row_ns = (tuple(costs.get(g, (0.0, 0.0, 0.0))) + (0.0,))[:4]
            n.add(f"SPLIT{i}_COST_FIXED_US_{g}", float(fixed), f"plan(), split {i}, y group {g}: the time of a call with no work, in us (0: no such group). Fitted (calib.py).")
            n.add(f"SPLIT{i}_COST_PANEL_NS_{g}", float(panel), f"plan(), split {i}, y group {g}: ns of a panel of the busiest column in one segment, the part that does not depend on K.")
            n.add(f"SPLIT{i}_COST_K_NS_{g}", float(k_ns), f"plan(), split {i}, y group {g}: ns of a panel of the busiest column in one segment for K 2048 (grows with K).")
            n.add(f"SPLIT{i}_COST_ROW_NS_{g}", float(row_ns), f"plan(), split {i}, y group {g}: ns of a panel of the busiest column for each 64 rows that the call moves.")
    n.add("PASSES_MAX", max(SPLITS[s][0] for s in splits), "The most passes of a split of the image (above 1: the W replay, y in and y out "
          "BDs have a pass dimension, and the host writes their wraps for each call).")
    y_words_max = max(L_TILE * rows * SPLITS[s][0] * max(COSTS[(program, s)]) * n_out // 2 for s in splits)
    n.add("Y_WORDS_MAX", y_words_max, "int32 of the largest y group buffer of the image. y buffer 1 starts there (a call with 2 y buffers).")
    n.add("W_BUFS_MAX", W_BUFS_MAX, "W buffers (rings) of the image. W piece q goes to buffer q mod W_BUFS of the call; the even pieces come from "
          "shim channel A, the odd ones from B.")
    n.add("W_BUFS_MIN", W_BUFS_MIN, "W buffers of a call when 3 do not fit the mem tile.")
    n.add("Y_BUFS_MAX", Y_BUFS_MAX, "y group buffers (rings) of the image. A call has 2 when they fit (a group fills while the one before goes out), else 1.")
    n.add("POOL_MAX", POOL_MAX, "Mem tiles in a shared x wave (1: local only; 2, 3: cyclic inter-MEM read across columns).")
    n.add("TURNS_MAX", TURNS_MAX, "BDs of a replay ring: a call uses a prefix.")
    n.add("MT_BYTES", MT_BYTES, "Bytes of the data memory of a mem tile: one buffer [y group buffers | x block | W buffers].")
    n.add("TOKENS", rows + 1, "Tokens of a W buffer fill: one to the W replay BD and one to the x replay BD of each core.")
    n.add("HEAD_ROWS", n.X_ROWS, "Rows of the head block at the start of the weight buffer: the largest x block of all images.")
    n.add("Y_TILE_WORDS", L_TILE * n_out // 2, "int32 of a y tile: a y slot of a core.")
    n.add("GU_WORDS", L_TILE * N_TILE // 2, "int32 of the bf16 tile [gate | up] of the leaf (GLU: the scratch in L1 of a core).")
    n.add("MT_WRAP_MAX", MT_WRAP_MAX, "Largest wrap of a mem tile BD dimension (12 bits).")
    assert all(g % 2 == 0 for s in splits for g in COSTS[(program, s)]), "the y slots must be back at slot 0 after a group; the W pieces of a group go half to each channel"
    # Shim DMA channels and BD ids (host/mm_seq.hpp)
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of x (and of the head block).")
    n.add("SHIM_MM2S_WA", 1, "Shim MM2S channel of the W pieces A (AXI interface 0).")
    n.add("SHIM_MM2S_WB", 2, "Shim MM2S channel of the W pieces B (AXI interface 1).")
    n.add("SHIM_S2MM_OUT", 1, "Shim S2MM channel of y (AXI interface 1, BDs 16..31).")
    n.add("SLOTS", 2, "y groups in flight in a column.")
    n.add("SHIM_BD_X", 0, "Shim BD ids of the x block: SHIM_BD_X (the rows again), + 1 (the rest rows).")
    n.add("SHIM_BD_HEAD", 2, "Shim BD id of the head block.")
    n.add("SHIM_BD_WA", 3, "Shim BD ids of the W pieces A: SHIM_BD_WA + slot.")
    # a shim channel reaches only its half of the BDs: 0..15 for MM2S 0, 1 and S2MM 0; 16..31 for MM2S 2, 3 and S2MM 1
    n.add("SHIM_BD_WB", 16, "Shim BD ids of the W pieces B: SHIM_BD_WB + slot (MM2S 2: the BDs 16..31).")
    n.add("SHIM_BD_OUT", 20, "Shim BD ids of y on S2MM 1: SHIM_BD_OUT + 3 slot, + 1, + 2 (BDs 20..25).")
    # The RTP words of a core: its buffer and the lock `go` (the symbols of core (c, r) are <NAME>_<c>_<r>)
    n.add("RTP_BUF_NAME", "mm_rtp", "The RTP buffer (2 int32) of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "mm_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>: the host gives it after the RTP words.")
    n.add("RTP_IDX_PARAMS", 0, "Index in the RTP buffer: the word groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles << RTP_ACT_BITS | act.")
    n.add("RTP_IDX_STEPS", 1, "Index in the RTP buffer: the MMAC steps of a tile (the bias step and K / 32, K rounded up to K_PAD).")
    n.add("MT_WFREE_NAME", "mm_mt_wfree", "The mem tile lock `free` of W buffer j of column c is <MT_WFREE_NAME>_<c>_<j> (start value TOKENS).")
    n.add("MT_WREADY_NAME", "mm_mt_wready", "The mem tile lock `ready` of W buffer j of column c is <MT_WREADY_NAME>_<c>_<j> (start value 0).")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM channel of x (BD 0: the head columns, BD 1: the x rows).")
    n.add("MT_S2MM_WA", MT_S2MM_WA, "Mem tile S2MM channel of the W pieces A (or shim 0 W broadcast in w_bcast).")
    n.add("MT_S2MM_W1", MT_S2MM_W1, "Mem tile S2MM channel of shim 1 W broadcast in w_bcast.")
    n.add("MT_S2MM_WB", MT_S2MM_WB, "Mem tile S2MM channel of the W pieces B (or shim 2 W broadcast in w_bcast).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channels of the x replay to cores 0..3 (1 channel per inter-MEM port).")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S channel of the W replay.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y out (the BDs of the y group buffers).")
    n.add("MT_S2MM_Y0", MT_S2MM_Y0, "Mem tile S2MM channel of y from core 0 of the column (core r: + r).")
    n.add("MT_WFREE_ID0", MT_WFREE_ID0, "First local mem tile lock id of W free.")
    n.add("MT_WREADY_ID0", MT_WREADY_ID0, "First local mem tile lock id of W ready.")
    n.add("MT_YFREE_NAME", "mm_mt_yfree", "The mem tile lock `free` of y group buffer j of column c is <MT_YFREE_NAME>_<c>_<j> (start value ROWS).")
    n.add("MT_YFULL_NAME", "mm_mt_yfull", "The mem tile lock `full` of y group buffer j of column c is <MT_YFULL_NAME>_<c>_<j> (start value 0).")
    n.add("RTP_TILES_BITS", RTP_TILES_BITS, "Bits of the tiles of a y group in the RTP word (above the activation); above them: the y groups of the core.")
    n.add("RTP_ACT_BITS", RTP_ACT_BITS, "Bits of the activation in the RTP word; above them the tiles of a y group, then the y groups of the core in this call.")
    add_act_codes(
        n,
        "RTP activation",
        none_note=" (y = x W^T + b; the GLU image: h = gate up)",
        silu_note=". Only the GLU image computes it (h = silu(gate) up); the plain images do not (the host refuses it)",
    )
    return n


def design(n):
    # act 1 (GELU): the asm epilogue does whole batches of 3 vectors (129 for the 128 of a tile): room for one vector more
    y_ty = vector(n.Y_TILE_WORDS + 16, np.int32)
    sums_ty = vector(n.L_TILE * n.N_TILE + 32, np.int32)  # fp32 sums of a tile (GELU)
    gu_ty = vector(n.GU_WORDS, np.int32)                  # bf16 tile [gate | up] (GLU)
    rtp_ty = vector(2, np.int32)                          # word 0: groups and act; word 1: the MMAC steps of a tile
    arena_ty = vector(n.MT_BYTES // 4, np.int32)
    R, G = n.ROWS, n.GROUP_MAX
    half_out = n.N_OUT // 2  # int32 of the y of a row and panel
    # The static BD values are the ones of a small reference call; the host writes every word that depends on the call
    T = n.Y_TILE_WORDS
    steps_ref = MIN_STEPS + 4
    pitch_ref = steps_ref * (K_INNER // 2)        # int32 between the rows of the x block
    seg_ref = L_TILE * R                          # rows of the x block (1 pass)
    head_ref, x_ref = K_INNER // 2, (steps_ref - 1) * (K_INNER // 2)
    G_ref = min(G, 8)
    y_ref_words = 4 * G_ref * R * T if n.W_BCAST else max(n.Y_WORDS_MAX, 4 * G_ref * R * T)
    y_at = [j * y_ref_words for j in range(Y_BUFS_MAX)]
    x_at = Y_BUFS_MAX * y_ref_words
    w_words_ref = steps_ref * STEP_WORDS
    w_at = [x_at + seg_ref * pitch_ref + 64 + j * w_words_ref for j in range(W_BUFS_MAX)]
    assert w_at[-1] + w_words_ref <= n.MT_BYTES // 4, "the mem tile does not hold the reference call"

    def core_tile(ct, c, r, call):
        """Core r of column c: the RTP buffer and the lock go, the 2 y slots, their locks (the kernel takes and gives
        them), the body, the y DMA."""
        tag = f"{c}_{r}"
        y = [buffer(ct, y_ty, name=f"mm_y{i}_{tag}") for i in range(2)]
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        if n.GLU:  # the tile of the leaf: only the kernel uses it; the leaf takes 1 of its lock and gives 1
            scratch = buffer(ct, gu_ty, name=f"mm_gu_{tag}")
            lock(ct, lock_id=LOCK_GU, init=1)
        else:
            scratch = buffer(ct, sums_ty, name=f"mm_sums_{tag}")
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            call[1]()  # rounding mode, constants
            for _ in range_(sys.maxsize):  # one call an iteration: the kernel waits for `go`
                locks = [LOCK_Y_PROD, LOCK_Y_CONS] + ([LOCK_GU] if n.GLU else []) + [LOCK_GO]
                call[0](rtp, y[0], y[1], scratch, *[constant(CORE_LOCK_BASE + lk) for lk in locks])

        @mem(ct)
        def _(block):
            dma_chains(block, [Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod, length=n.Y_TILE_WORDS) for b in y])])

    def mem_tile(mt, c):
        """The mem tile of column c: one buffer [y group buffers | x block | W buffers] and the BD rings on it."""
        arena = buffer(mt, arena_ty, name=f"mm_mt_x_{c}")  # all of the mem tile (the host writes addresses)
        w_lks = W_LOCKS_BCAST if n.W_BCAST else W_BUFS_MAX
        # Explicit lock ids so the host can program BD lock words across any (parts, w_bufs, pool) turn ring.
        w_free = [lock(mt, lock_id=MT_WFREE_ID0 + j, init=n.TOKENS, sym_name=f"{n.MT_WFREE_NAME}_{c}_{j}") for j in range(w_lks)]
        w_ready = [lock(mt, lock_id=MT_WREADY_ID0 + j, init=0, sym_name=f"{n.MT_WREADY_NAME}_{c}_{j}") for j in range(w_lks)]
        y_free = [lock(mt, lock_id=MT_YFREE_ID0 + j, init=R, sym_name=f"{n.MT_YFREE_NAME}_{c}_{j}") for j in range(Y_BUFS_MAX)]
        y_full = [lock(mt, lock_id=MT_YFULL_ID0 + j, init=0, sym_name=f"{n.MT_YFULL_NAME}_{c}_{j}") for j in range(Y_BUFS_MAX)]
        # x in, no lock (the host waits for the x BD before it sends the first W of channel A): BD 0 head, BD 1 x rows.
        chains = [Chain(DMAChannelDir.S2MM, MT_S2MM_X, [
            Bd(arena, None, None, offset=x_at, length=seg_ref * head_ref, sizes=(seg_ref, head_ref), strides=(pitch_ref, 1)),
            Bd(arena, None, None, offset=x_at + head_ref, length=seg_ref * x_ref, sizes=(seg_ref, x_ref), strides=(pitch_ref, 1))])]
        if n.W_BCAST:
            # 3-shim stream-broadcast W: shims 0, 1, 2 feed MT_S2MM (1, 6, 7), 2 ping-pong BDs per shim -> 6 W locks, up to 12 replay BDs.
            chains += [Chain(DMAChannelDir.S2MM, ch, [
                Bd(arena, w_free[2 * k + s], w_ready[2 * k + s], offset=w_at[k] + s, length=w_words_ref - s,
                   acquire_count=n.TOKENS, release_count=n.TOKENS)
                for s in range(2)])
                for k, ch in enumerate(MT_S2MM_W_BCAST)]
            st_w = [max(1, steps_ref - t // 2) for t in range(TURNS_BCAST)]
            for r in range(R):
                chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X[r], [
                    Bd(arena, w_ready[t % w_lks], w_free[t % w_lks], offset=x_at + t + r * L_TILE * pitch_ref,
                       length=st_w[t] * L_TILE * (K_INNER // 2), sizes=(st_w[t], L_TILE, K_INNER // 2), strides=(K_INNER // 2, pitch_ref, 1))
                    for t in range(TURNS_BCAST)]))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, [
                Bd(arena, w_ready[t % w_lks], w_free[t % w_lks], offset=w_at[t % W_BUFS_MAX] + t,
                   length=2 * st_w[t] * STEP_WORDS, sizes=(2, st_w[t], STEP_WORDS), strides=(1, STEP_WORDS, 1))
                for t in range(TURNS_BCAST)]))
        else:
            # W in: channel A has the even pieces (buffers 2 i mod 3: 0, 2, 1), channel B the odd ones (1, 0, 2)
            chains += [Chain(DMAChannelDir.S2MM, ch, [Bd(arena, w_free[j], w_ready[j], offset=w_at[j], length=w_words_ref,
                                                         acquire_count=n.TOKENS, release_count=n.TOKENS)
                                                      for j in [(2 * i + side) % W_BUFS_MAX for i in range(W_BUFS_MAX)]])
                       for side, ch in enumerate((MT_S2MM_WA, MT_S2MM_WB))]
            # Each BD t has a distinct static st[t] and offset so aiecc never merges two BDs; the host writes all active BD words.
            st = [steps_ref - t // W_BUFS_MAX for t in range(TURNS_MAX)]
            for r in range(R):
                chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_X[r], [
                    Bd(arena, w_ready[t % W_BUFS_MAX], w_free[t % W_BUFS_MAX], offset=x_at + t + r * L_TILE * pitch_ref,
                       length=st[t] * L_TILE * (K_INNER // 2), sizes=(st[t], L_TILE, K_INNER // 2), strides=(K_INNER // 2, pitch_ref, 1))
                    for t in range(TURNS_MAX)]))
            chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_W, [
                Bd(arena, w_ready[t % W_BUFS_MAX], w_free[t % W_BUFS_MAX], offset=w_at[t % W_BUFS_MAX] + t,
                   length=2 * st[t] * STEP_WORDS, sizes=(2, st[t], STEP_WORDS), strides=(1, STEP_WORDS, 1))
                for t in range(TURNS_MAX)]))
        # y in from core r: 4D [panel G][u POOL][pass P][T] -> laid out in y_buf as [u][pass][panel][R][T].
        for r in range(R):
            chains.append(Chain(DMAChannelDir.S2MM, MT_S2MM_Y0 + r, [
                Bd(arena, y_free[j], y_full[j], offset=y_at[j] + r * T, length=G_ref * 4 * T,
                   sizes=(G_ref, 2, 2, T), strides=(R * T, 2 * G_ref * R * T, G_ref * R * T, 1))
                for j in range(Y_BUFS_MAX)]))
        # y out: 4D [u * pass][rows_p][G][half_out]; w_bcast reserves 10 BDs (5 starting at y0, 5 at y1) for TLAST-suppressed wave runs.
        rows_p = R * L_TILE
        y_out_slots = [(s ^ (k & 1), i) for i, (s, k) in enumerate([(s, k) for s in range(2) for k in range(5)])] if n.W_BCAST else [(j, j) for j in range(Y_BUFS_MAX)]
        chains.append(Chain(DMAChannelDir.MM2S, MT_MM2S_Y, [
            Bd(arena, y_full[j], y_free[j], acquire_count=R, release_count=R, offset=y_at[j] + idx, length=4 * rows_p * G_ref * half_out,
               sizes=(4, rows_p, G_ref, half_out), strides=(G_ref * R * T, half_out, R * T, 1))
            for j, idx in y_out_slots]))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        if n.GLU:
            obj = "mm_glu.o"
            call = (external_func("mm_call_glu", inputs=[rtp_ty, y_ty, y_ty, gu_ty] + [np.int32] * 4, link_with=obj),
                    external_func("mm_glu_init", inputs=[], link_with=obj))
        else:
            obj = "mm.o"
            call = (external_func("mm_call", inputs=[rtp_ty, y_ty, y_ty, sums_ty] + [np.int32] * 3, link_with=obj),
                    external_func("mm_init", inputs=[], link_with=obj))
        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        # All 4 core rows of a column are routed, also in an image with fewer cores: the PM of the next app of a chain goes through
        # the routes of the app that runs (launch library), so an image with 1 core a column must reach the cores of a 4-core image.
        cores = [[tile(c, FIRST_ROW + r) for r in range(4)] for c in range(n.COLS)]

        # The task-complete tokens of all columns go to the controller of column 0 (packet id = column), on the two
        # Control32 channels: the sequence runs on uC 0 only. Make all token flows before the launch routes.
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(R):
                core_tile(cores[c][r], c, r, call)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            if n.W_BCAST:
                for sc, wch in enumerate(MT_S2MM_W_BCAST):
                    flow(shims[sc], WireBundle.DMA, n.SHIM_MM2S_WA, mems[c], WireBundle.DMA, wch)
            else:
                dma_flow(shims[c], n.SHIM_MM2S_WA, mems[c], MT_S2MM_WA)
                dma_flow(shims[c], n.SHIM_MM2S_WB, mems[c], MT_S2MM_WB)
            for r in range(R):
                flow(mems[c], WireBundle.DMA, MT_MM2S_X[r], cores[c][r], WireBundle.Core, CORE_PORT_X)
                flow(mems[c], WireBundle.DMA, MT_MM2S_W, cores[c][r], WireBundle.Core, CORE_PORT_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_OUT)

        # The host makes the sequence (host/mm_seq.hpp). With no sequence, aiebu-asm crashes on the full ELF of aiecc (not used):
        # an empty one.
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"),
                    help="the config (TOML); default mm/config.toml")
    ap.add_argument("--header", metavar="PATH", help=f"write {program}_params.hpp to PATH, not the design")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config)
    if args.header:
        numbers.write_header(args.header)
    else:
        with mlir_mod_ctx() as ctx:
            design(numbers)
            res = ctx.module.operation.verify()
            if res is not True:
                sys.exit(f"verify: {res}")
            print(ctx.module)


if __name__ == "__main__":
    main("mm")
