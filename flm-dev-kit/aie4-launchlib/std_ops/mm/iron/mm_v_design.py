#
# mm/iron/mm_v_design.py -- y = act(x W^T + b) for many rows of a fixed K: the rows split over the 3 columns, W read once.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The images of the op `vmm` (bf16): the matmul of the vision tower. An image has ONE K (a key of the config).

  python3 <image>_design.py [--config PATH]                 print the design (MLIR)
  python3 <image>_design.py [--config PATH] --header PATH   write <image>_params.hpp

Why not `mm`: a call of mm writes 400 .. 600 mem tile registers a column and reads W from DDR again for every 256 .. 512 rows.
Here the BD chains are static and they END (no rings): the host pushes tasks with a repeat count, and after a call every lock
has its start value again. A wave is up to 3 x 4 x PASSES x 64 rows: W comes from DDR one time a wave.

  rows      column c holds its own rows of x (the x block in its mem tile). Core r does the tiles r, r + 4, .. of the column
            (`passes` tiles for each W panel). All cores of all columns do the same number of tiles: a core with no rows
            computes on old memory, and its rows are not sent out.
  x         shim MM2S 0 -> mem S2MM 0: the head tiles (first wave of a call), then the rows. The mem tile holds a tile block
            of x in STREAM order, [step][64 rows][16 words]: the S2MM BD does the reorder one time (a scatter). So every
            replay is a sequential read. Why: the mem tile has 24 single-port banks. Channels that all walk the memory
            line by line fall into different banks and stay there; a channel that gathers (a line of each row) changes
            bank all the time, and 4 of them and W stall each other (measured: tiles 1.9 x slower).
            Mem MM2S (0, 2, 5, 7)[r] -> core r port 0: for each pass [head tile | x tile] (the head tile is the bias
            step: rows of 1, 0, ..). One task replays the chain `panels` times.
  W         shim s MM2S 1 -> mem tile S2MM (1, 6, 7)[s] of EVERY column (a broadcast): stream s holds the W pieces s, s + 3,
            .. (PARTS 1: a piece is a panel; PARTS 3: piece s is third s of each panel). Piece buffer s of each mem tile.
            Mem MM2S 3 -> port 1 of the 4 cores: the pieces in order (a panel `passes` times: the host writes that).
  y         core r MM2S -> mem S2MM 2 + r: the tiles of a y group (GROUP panels), each tile whole. Two group buffers in turn.
            Mem MM2S 4 -> shim S2MM 1: the valid rows of a group, row major (a gather). The last group of a wave has
            fewer panels. The group of a call is a run-time number (the host writes the y BDs): as many panels as the mem
            tile holds, because the DDR write is slow when a row gets only a short piece at a time (512 B pieces at a row
            pitch of 6912 B: 1.45 x the time of a call).

Static starts. aiecc starts each channel at its first BD. That BD waits for the lock `never` (it does nothing). The host
resets the channels at the start of a call and pushes tasks.
"""

import argparse
import os
import sys

import numpy as np

from aie.dialects.aie import (
    AIEDevice,
    DMAChannelDir,
    EndOp,
    LockAction,
    WireBundle,
    buffer,
    core,
    device,
    dma_bd,
    dma_start,
    external_func,
    flow,
    lock,
    mem,
    memtile_dma,
    next_bd,
    packetflow,
    tile,
    use_lock,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from placed import Bd, Chain, Numbers, core_name, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE
from act_codes import add_act_codes

CONFIG = {"X_K": (int, "Max K of resident images."), "X_ROWS": (int, "X rows."), "K_PAD": (int, "K pad."), "M_PAD": (int, "M pad."), "N_PAD": (int, "N pad.")}

# The images: the config key of K, the W pieces of a panel, the most passes.
PROGRAMS = {
    "mm_vp": dict(k_key="K_PANEL", parts=1, passes=3),
    "mm_vt": dict(k_key="K_THIRD", parts=3, passes=1),
}

FIRST_ROW = 2
STACK_BYTES = 4096
MT_BYTES = 3 << 20
MT_BDS = 16
N_TILE = L_TILE = 64
K_INNER = 32
STEP_WORDS = N_TILE * K_INNER // 2    # int32 of a W step ([64 n][32 k] bf16)
HEAD_WORDS = L_TILE * K_INNER // 2    # int32 of a head tile: 64 rows of (1, 0 x 31)
LINE_WORDS = 16                       # a 64-byte line of the mem tile
CORES = 4
COLS = 3
GROUP = 2                             # panels of a y group in the static BDs
PIECES = 3                            # W piece buffers of a mem tile (one for each shim stream)
Y_BUFS = 2

CORE_PORT_X, CORE_PORT_W, CT_MM2S_Y = 0, 1, 0
LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO = 0, 1, 3

MT_S2MM_X = 0
MT_S2MM_W = (1, 6, 7)        # from shim 0, 1, 2
MT_S2MM_Y0 = 2
MT_MM2S_X = (0, 2, 5, 7)
MT_MM2S_W = 3
MT_MM2S_Y = 4
# Mem tile lock ids
LK_WFREE, LK_WREADY, LK_YFREE, LK_YFULL, LK_NEVER = 0, 3, 6, 8, 10

# BD ids of a channel (the order in which the design declares them). BD 0 is always the parking BD.
BD_XIN_HEAD, BD_XIN_ROWS = 1, 2
BD_WIN = 1
BD_WOUT_RING, BD_WOUT_ONE, BD_WOUT_TWO = 1, 4, 5     # ring: 3 pieces; one / two: the last 1 or 2 panels (PARTS 1)
BD_Y_PAIR, BD_Y_SINGLE, BD_Y_LAST = 1, 3, 4          # y in and y out: pair (buffers 0, 1), single (buffer 0), last (4: buffer 0, 5: buffer 1)


def make_numbers(program, config):
    knobs = PROGRAMS[program]
    n = Numbers(program, f"vmm/iron/{program}_design.py")
    n.load_config(config, CONFIG)
    n.add("K_PANEL", 1152, "K of mm_vp.")
    n.add("K_THIRD", 4352, "K of mm_vt.")
    k, parts, passes = getattr(n, knobs["k_key"]), knobs["parts"], knobs["passes"]
    if k <= 0 or k % K_INNER:
        sys.exit(f"{config}: {knobs['k_key']} {k} must be a positive multiple of {K_INNER}")
    x_steps = k // K_INNER
    steps = x_steps + 1
    piece_steps = [steps] * PIECES if parts == 1 else [(steps + 2) // 3, (steps + 1) // 3, steps // 3]
    row_words = k // 2
    tile_words = L_TILE * row_words
    block_words = tile_words
    rows_max = L_TILE * CORES * passes
    y_row_words = GROUP * N_TILE // 2
    y_words = L_TILE * CORES * max(passes, 2) * y_row_words   # the static BDs have at least 2 passes
    # [W pieces | head tiles | x blocks | y group buffers]. The host puts the y buffers of a call right after the x blocks
    # that the call uses, with the largest y group that fits: Y_AT is only the place of the static BDs (GROUP panels).
    w_at = [sum(piece_steps[:j]) * STEP_WORDS for j in range(PIECES)]
    head_at = w_at[-1] + piece_steps[-1] * STEP_WORDS
    head_pitch = HEAD_WORDS + LINE_WORDS
    x_at = head_at + CORES * head_pitch
    y_at = [x_at + CORES * passes * block_words + j * y_words for j in range(Y_BUFS)]
    end = y_at[-1] + y_words
    if end > MT_BYTES // 4:
        sys.exit(f"{program}: K {k} with {passes} passes needs {end * 4} bytes of the mem tile ({MT_BYTES})")
    n.add("PROGRAM", program, "The name of this image in the package.")
    n.add("K", k, "K of the image: the only K of its calls.")
    n.add("PARTS", parts, "W pieces of a panel (1: whole panels; 3: thirds).")
    n.add("PASSES_MAX", passes, "The most tiles a core does against one W panel.")
    n.add("STEPS", steps, "MMAC steps of a tile: the bias step and K / 32.")
    n.add("X_STEPS", x_steps, "MMAC steps of a tile without the bias step.")
    n.add("PIECE_STEPS", tuple(piece_steps), "MMAC steps of the W pieces 0, 1, 2 (PARTS 1: all a whole panel).")
    n.add("ROWS_MAX", rows_max, "The most rows of x a column holds in a wave.")
    n.add("ROW_WORDS", row_words, "int32 of a row of x.")
    n.add("BLOCK_WORDS", block_words, "int32 of a tile block of x ([step][64 rows][16 words]).")
    n.add("Y_AT", tuple(y_at), "int32 offset of the y group buffers of the static BDs (the host writes the ones of a call).")
    n.add("MT_WORDS", MT_BYTES // 4, "int32 of the data memory of a mem tile.")
    n.add("W_AT", tuple(w_at), "int32 offset of the W piece buffers in the mem tile.")
    n.add("HEAD_AT", head_at, "int32 offset of the head tiles (one a core) in the mem tile.")
    n.add("HEAD_PITCH", head_pitch, "int32 from a head tile to the next.")
    n.add("X_AT", x_at, "int32 offset of the x block in the mem tile.")
    n.add("K_INNER", K_INNER, "k of an MMAC step.")
    n.add("STEP_WORDS", STEP_WORDS, "int32 of a W step ([64 n][32 k] bf16).")
    n.add("HEAD_WORDS", HEAD_WORDS, "int32 of a head tile.")
    n.add("N_TILE", N_TILE, "Output features of a panel.")
    n.add("L_TILE", L_TILE, "Rows of a tile.")
    n.add("CORES", CORES, "Cores of a column.")
    n.add("COLS", COLS, "Columns of the design.")
    n.add("GROUP", GROUP, "Panels of a y group in the static BDs. A call has the largest group that fits (the host writes it).")
    n.add("Y_TILE_WORDS", L_TILE * N_TILE // 2, "int32 of a y tile.")
    n.add("SHIM_MM2S_X", 0, "Shim MM2S channel of the head tiles and x.")
    n.add("SHIM_MM2S_W", 1, "Shim MM2S channel of the W stream of the shim.")
    n.add("SHIM_S2MM_OUT", 1, "Shim S2MM channel of y.")
    n.add("SHIM_BD_HEAD", 0, "Shim BD id of the head tiles.")
    n.add("SHIM_BD_X", 1, "Shim BD id of the x rows.")
    n.add("SHIM_BD_W", 2, "Shim BD id of the W stream.")
    n.add("SHIM_BD_OUT", 16, "Shim BD ids of y: + 0 the full groups, + 1 the last group.")
    n.add("RTP_BUF_NAME", "vmm_rtp", "The RTP buffer (5 int32) of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "vmm_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("RTP_IDX_ACT", 0, "Index in the RTP buffer: the activation.")
    n.add("RTP_IDX_STEPS", 1, "Index in the RTP buffer: the MMAC steps of a tile.")
    n.add("RTP_IDX_TILES", 2, "Index in the RTP buffer: the tiles of the core in a full wave.")
    n.add("RTP_IDX_WAVES", 3, "Index in the RTP buffer: the full waves of the call.")
    n.add("RTP_IDX_REST", 4, "Index in the RTP buffer: the tiles of the core in the wave after the full waves (0: none).")
    n.add("MT_S2MM_X", MT_S2MM_X, "Mem tile S2MM channel of x.")
    n.add("MT_S2MM_W", MT_S2MM_W, "Mem tile S2MM channels of the W streams of shim 0, 1, 2.")
    n.add("MT_S2MM_Y0", MT_S2MM_Y0, "Mem tile S2MM channel of y from core 0 (core r: + r).")
    n.add("MT_MM2S_X", MT_MM2S_X, "Mem tile MM2S channels of the x replay to cores 0..3.")
    n.add("MT_MM2S_W", MT_MM2S_W, "Mem tile MM2S channel of the W replay.")
    n.add("MT_MM2S_Y", MT_MM2S_Y, "Mem tile MM2S channel of y out.")
    n.add("LK_WFREE", LK_WFREE, "Mem tile lock id of `free` of W piece buffer 0 (start 1).")
    n.add("LK_WREADY", LK_WREADY, "Mem tile lock id of `ready` of W piece buffer 0 (start 0).")
    n.add("LK_YFREE", LK_YFREE, "Mem tile lock id of `free` of y group buffer 0 (start CORES).")
    n.add("LK_YFULL", LK_YFULL, "Mem tile lock id of `full` of y group buffer 0 (start 0).")
    n.add("BD_XIN_HEAD", BD_XIN_HEAD, "x in: the BD of the head tiles (it goes on to the rows).")
    n.add("BD_XIN_ROWS", BD_XIN_ROWS, "x in: the BD of the rows.")
    n.add("BD_WIN", BD_WIN, "W in: the BD of the piece buffer.")
    n.add("BD_WOUT_RING", BD_WOUT_RING, "W replay: the chain of the 3 piece buffers.")
    n.add("BD_WOUT_ONE", BD_WOUT_ONE, "W replay: piece buffer 0 alone (the last panel, PARTS 1).")
    n.add("BD_WOUT_TWO", BD_WOUT_TWO, "W replay: the chain of piece buffers 0, 1 (the last 2 panels, PARTS 1).")
    n.add("BD_Y_PAIR", BD_Y_PAIR, "y in and y out: the chain of the group buffers 0, 1.")
    n.add("BD_Y_SINGLE", BD_Y_SINGLE, "y in and y out: group buffer 0 alone.")
    n.add("BD_Y_LAST", BD_Y_LAST, "y in and y out: the last group of a wave in buffer 0; + 1: in buffer 1.")
    add_act_codes(n, "RTP activation")
    return n


def design(n):
    y_ty = vector(n.Y_TILE_WORDS + 16, np.int32)          # GELU: one vector more (as mm)
    sums_ty = vector(L_TILE * N_TILE + 32, np.int32)      # fp32 sums of a tile (GELU)
    rtp_ty = vector(5, np.int32)
    arena_ty = vector(MT_BYTES // 4, np.int32)
    passes = n.PASSES_MAX
    tile_y = n.Y_TILE_WORDS

    def core_tile(ct, c, r, call):
        tag = f"{c}_{r}"
        y = [buffer(ct, y_ty, name=f"vmm_y{i}_{tag}") for i in range(2)]
        rtp = buffer(ct, rtp_ty, name=core_name(n.RTP_BUF_NAME, c, r))
        sums = buffer(ct, sums_ty, name=f"vmm_sums_{tag}")
        y_prod = lock(ct, lock_id=LOCK_Y_PROD, init=2)
        y_cons = lock(ct, lock_id=LOCK_Y_CONS, init=0)
        lock(ct, lock_id=LOCK_GO, init=0, sym_name=core_name(n.GO_LOCK_NAME, c, r))

        @core(ct, stack_size=STACK_BYTES)
        def _():
            call[1]()
            for _ in range_(sys.maxsize):
                call[0](rtp, y[0], y[1], sums, *[constant(CORE_LOCK_BASE + lk) for lk in (LOCK_Y_PROD, LOCK_Y_CONS, LOCK_GO)])

        @mem(ct)
        def _(block):
            dma_chains(block, [Chain(DMAChannelDir.MM2S, CT_MM2S_Y, [Bd(b, y_cons, y_prod, length=tile_y) for b in y])])

    def mem_tile(mt, c):
        arena = buffer(mt, arena_ty, name=f"vmm_mt_{c}")
        w_free = [lock(mt, lock_id=LK_WFREE + j, init=1) for j in range(PIECES)]
        w_ready = [lock(mt, lock_id=LK_WREADY + j, init=0) for j in range(PIECES)]
        y_free = [lock(mt, lock_id=LK_YFREE + j, init=CORES) for j in range(Y_BUFS)]
        y_full = [lock(mt, lock_id=LK_YFULL + j, init=0) for j in range(Y_BUFS)]
        never = lock(mt, lock_id=LK_NEVER, init=0)

        # A channel: (direction, channel, [chain, ..]); a chain is a list of BDs that ends. Each chain gets its own start, and
        # the first chain of every channel is the parking BD. The BD ids of a channel follow the order here.
        # One parking BD a channel, each at its own line: identical BDs merge into one, and one BD cannot be in two
        # channel BD pools. The parking BD never moves data (lock `never`), so its offset does not matter.
        park_at = iter(range(MT_BDS * 2 * 8))
        def park():
            return [Bd(arena, never, None, offset=next(park_at) * LINE_WORDS, length=LINE_WORDS)]
        channels = []
        # x in: [head tiles -> rows]
        channels.append((DMAChannelDir.S2MM, MT_S2MM_X, [park(), [
            Bd(arena, None, None, offset=n.HEAD_AT, length=CORES * HEAD_WORDS, sizes=(CORES, HEAD_WORDS), strides=(n.HEAD_PITCH, 1)),
            Bd(arena, None, None, offset=n.X_AT, length=CORES * passes * L_TILE * n.ROW_WORDS,
               sizes=(CORES * passes, L_TILE, n.X_STEPS, K_INNER // 2), strides=(n.BLOCK_WORDS, K_INNER // 2, HEAD_WORDS, 1))]]))
        # W in from shim s: piece buffer s
        for s, ch in enumerate(MT_S2MM_W):
            channels.append((DMAChannelDir.S2MM, ch, [park(), [
                Bd(arena, w_free[s], w_ready[s], offset=n.W_AT[s], length=n.PIECE_STEPS[s] * STEP_WORDS)]]))
        # W replay: the ring of 3, buffer 0 alone, buffers 0 and 1
        w_out = [Bd(arena, w_ready[j], w_free[j], offset=n.W_AT[j], length=n.PIECE_STEPS[j] * STEP_WORDS) for j in range(PIECES)]
        channels.append((DMAChannelDir.MM2S, MT_MM2S_W, [park(), w_out, [w_out[0]], w_out[:2]]))
        # x replay to core r: for P passes the chain [head, tile r, head, tile r + 4, ..]; the chain of P starts at BD 1 + P (P - 1)
        for r in range(CORES):
            head = Bd(arena, None, None, offset=n.HEAD_AT + r * n.HEAD_PITCH, length=HEAD_WORDS)
            tiles = [Bd(arena, None, None, offset=n.X_AT + (r + CORES * p) * n.BLOCK_WORDS, length=n.X_STEPS * HEAD_WORDS) for p in range(passes)]
            chains = [park()]
            for p_count in range(1, passes + 1):
                chains.append([bd for p in range(p_count) for bd in (head, tiles[p])])
            channels.append((DMAChannelDir.MM2S, MT_MM2S_X[r], chains))
        # y in from core r: whole tiles, [pass][panel][core][64 rows][32 words] in a group buffer (a scatter of small pieces into the
        # mem tile is slow; a gather out of it is free). The host writes the pass wrap and the length.
        p_ref = max(passes, 2)
        group_words = GROUP * CORES * tile_y              # int32 of one pass of a y group
        for r in range(CORES):
            y_in = [Bd(arena, y_free[j], y_full[j], offset=n.Y_AT[j] + r * tile_y, length=GROUP * p_ref * tile_y,
                       sizes=(GROUP, p_ref, tile_y), strides=(CORES * tile_y, group_words, 1)) for j in range(Y_BUFS)]
            # the last group: the host writes its length (the static one differs, so no tool takes it for a copy of `single`)
            y_in_last = [Bd(arena, y_free[j], y_full[j], offset=n.Y_AT[j] + r * tile_y, length=(GROUP - 1) * p_ref * tile_y,
                            sizes=(GROUP - 1, p_ref, tile_y), strides=(CORES * tile_y, group_words, 1)) for j in range(Y_BUFS)]
            channels.append((DMAChannelDir.S2MM, MT_S2MM_Y0 + r, [park(), y_in, [y_in[0]], [y_in_last[0]], [y_in_last[1]]]))
        # y out: row major, [pass][256 rows][panel][32 words]. The host writes the length; for the last group the panel wrap too.
        pass_rows = CORES * L_TILE
        y_out = [Bd(arena, y_full[j], y_free[j], acquire_count=CORES, release_count=CORES, offset=n.Y_AT[j], length=n.ROWS_MAX * GROUP * N_TILE // 2,
                    sizes=(passes, pass_rows, GROUP, N_TILE // 2), strides=(group_words, N_TILE // 2, CORES * tile_y, 1)) for j in range(Y_BUFS)]
        y_last = [Bd(arena, y_full[j], y_free[j], acquire_count=CORES, release_count=CORES, offset=n.Y_AT[j], length=n.ROWS_MAX * (GROUP - 1) * N_TILE // 2,
                     sizes=(passes, pass_rows, GROUP - 1, N_TILE // 2), strides=(group_words, N_TILE // 2, CORES * tile_y, 1)) for j in range(Y_BUFS)]
        channels.append((DMAChannelDir.MM2S, MT_MM2S_Y, [park(), y_out, [y_out[0]], [y_last[0]], [y_last[1]]]))

        @memtile_dma(mt)
        def _(block):
            at = 0
            for direction, channel, chains in channels:
                assert sum(len(chain) for chain in chains) <= MT_BDS, f"channel {channel}: more than {MT_BDS} BDs"
                for chain in chains:
                    first, end = at + 1, at + 1 + len(chain)
                    if at == 0:
                        dma_start(direction, channel, dest=block[first], chain=block[end])
                    else:
                        with block[at]:
                            dma_start(direction, channel, dest=block[first], chain=block[end])
                    for i, b in enumerate(chain):
                        with block[first + i]:
                            if b.acq is not None:
                                use_lock(b.acq, LockAction.AcquireGreaterEqual, value=b.acquire_count)
                            pattern = {"transfer_len": b.length}
                            if b.sizes is not None:
                                pattern["sizes"] = list(b.sizes)
                                pattern["strides"] = list(b.strides)
                            dma_bd(b.buf, offset=b.offset, **pattern)
                            if b.rel is not None:
                                use_lock(b.rel, LockAction.Release, value=b.release_count)
                            if i + 1 < len(chain):
                                next_bd(block[first + i + 1])
                            else:
                                EndOp()
                    at = end
            with block[at]:
                EndOp()

    @device(AIEDevice.npu3)
    def _():
        obj = "mm_v.o"
        call = (external_func("vmm_call", inputs=[rtp_ty, y_ty, y_ty, sums_ty] + [np.int32] * 3, link_with=obj),
                external_func("vmm_init", inputs=[], link_with=obj))
        shims = [tile(c, 0) for c in range(COLS)]
        mems = [tile(c, 1) for c in range(COLS)]
        cores = [[tile(c, FIRST_ROW + r) for r in range(CORES)] for c in range(COLS)]
        # the task tokens of all columns go to the controller of column 0 (as mm)
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel,
                           [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(COLS):
            for r in range(CORES):
                core_tile(cores[c][r], c, r, call)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_MM2S_X, mems[c], MT_S2MM_X)
            for s, ch in enumerate(MT_S2MM_W):
                flow(shims[s], WireBundle.DMA, n.SHIM_MM2S_W, mems[c], WireBundle.DMA, ch)
            for r in range(CORES):
                flow(mems[c], WireBundle.DMA, MT_MM2S_X[r], cores[c][r], WireBundle.Core, CORE_PORT_X)
                flow(mems[c], WireBundle.DMA, MT_MM2S_W, cores[c][r], WireBundle.Core, CORE_PORT_W)
                dma_flow(cores[c][r], CT_MM2S_Y, mems[c], MT_S2MM_Y0 + r)
            dma_flow(mems[c], MT_MM2S_Y, shims[c], n.SHIM_S2MM_OUT)

        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main(program):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help=f"write {program}_params.hpp to PATH, not the design")
    args = ap.parse_args()
    numbers = make_numbers(program, args.config)
    if args.header:
        numbers.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(numbers)
        res = ctx.module.operation.verify()
        if res is not True:
            sys.exit(f"verify: {res}")
        print(ctx.module)
