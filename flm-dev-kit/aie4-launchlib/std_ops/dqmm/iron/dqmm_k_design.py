#
# dqmm/iron/dqmm_k_design.py -- the run-time image dqmm_k: y = x W^T (Q4_K) with no limit on K; x goes through the mem tile in K parts.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""The image dqmm_k (streamed K). The images dqmm and dqmm_s keep the whole x block (all of K) in the mem tile: K <= X_K.
dqmm_k has no such limit: K is any multiple of 256 (one Q4_K chunk) from 512 up. The call gives K, L, N and GLU.

  python3 dqmm_k_design.py [--config PATH]                 print the design (MLIR)
  python3 dqmm_k_design.py [--config PATH] --header PATH   write dqmm_k_params.hpp

Work: as the image dqmm, but an item is one L block (B = 32 M_TILES rows, M tiles 2 or 4 of the call) against ONE round (one panel on
each of the 4 cores of a column). The items go to the 3 columns in turn. N: a multiple of 64, at least 256; the last round of an L block
starts at panel N / 64 - 4 (it recomputes panels of the round before it: the same bytes to the same place).

Loop order (core): for each panel: for each K chunk kc: dequant chunk kc (one time), then for each M tile: acc[tile] += x[tile, kc] W[kc]^T.
The fp32 partial sums of the M tiles stay in L1 over all the K chunks (the kernel of the image dqmm, with the K chunks in a second RTP word).
The order of the additions is the one of the image dqmm: y is bit-equal to it at the same K.

x path: the mem tile holds X_BUFS parts of x. A part is B rows x KP k (KP = X_PART_CHUNKS 256 or less: the largest divisor of the K chunks
of the call that is at most X_PART_CHUNKS). The shim sends the x of an item part by part (one BD: [part][row][KP]); the mem tile sends each
part one time to the 4 cores of the column (a broadcast), [chunk][M tile][M rows][256 k]. A part buffer is free again after its one send.
So x goes through the mem tile in K parts: the mem tile needs X_BUFS B KP bf16, not B K.

  shim MM2S SHIM_X --> mem S2MM 0: a ring of X_BUFS part buffers --> mem MM2S 0 --> the 4 cores (S2MM CT_S2MM_X)
  shim MM2S SHIM_W --> mem S2MM 1: W [K chunk][core] --> mem MM2S MT_MM2S_W[r] --> core r
  core r MM2S CT_MM2S_Y --> mem S2MM 2 + r --> mem MM2S 4 (core by core, M tile by M tile) --> shim S2MM SHIM_Y

DDR bytes of an item (B rows, one round of 4 panels): x 2 B K, W 4 (K / 256) 9472 = 148 K, y 2 B 256. The image dqmm reads x one time
for 2 rounds (B K a round). B = 128: 404 K a round here, 276 K for dqmm (+46 %); B = 64: 276 K against 212 K (+30 %). The core time of a
round is about K / 256 x 3.5 us (4 M tiles; 2.15 us with 2): about 30 GB/s for each column, 90 GB/s for the 3 (DDR read: 137 GB/s).
The op stays core-bound: the expected time is the one of the image dqmm at the same K and L, plus the first x part of a call (B KP 2 B).

RTP of core (c, r): word RTP_IDX_SHAPE = M tiles (2 or 4) | GLU << 3 | the panels of the core in this call << 4; word RTP_IDX_K_CHUNKS =
the K chunks (no limit). The host writes them and gives the lock `go` once a call (host/dqmm_seq.hpp, section dqmm_k).
The call writes the mem tile words that depend on the part, on B and on the M tiles (reset of the x and y channels, lock values, BD words).

Ping-pong (per core int32 buffer): PP_IDX_Y the y slot, PP_IDX_Q the q slot of the next chunk (the K chunks of a panel may be odd).
The x slot of an M tile is its index & 1 (the M tiles of a chunk are even: 2 or 4).
"""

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
    tile,
)
from aie.dialects.aiex import runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects.arith import constant
from aie.helpers.dialects.scf import _for as range_
from aie.ir import AttrBuilder

from launch_routes import launch_routes
from act_codes import add_act_codes
from placed import Bd, Chain, Numbers, dma_chains, dma_flow, vector
from aie4_hw import CORE_LOCK_BASE

import dqmm_design as dq

PROGRAM = "dqmm_k"
X_PART_CHUNKS = 4  # the most K chunks of an x part (KP = 1024 k): 256 KB a part buffer at 128 rows
X_BUFS = 4         # x part buffers of the ring in a mem tile


def make_numbers(config):
    n = Numbers(PROGRAM, f"dqmm/iron/{PROGRAM}_design.py")
    dq.read_config(n, config)
    n.add("PROGRAM", PROGRAM, "The name of this program in the package.")
    dq.add_chunk_numbers(n)
    n.add("M", 32, "Rows of an M tile.")
    if n.X_ROWS < 2 * n.M:
        sys.exit(f"{config}: X_ROWS {n.X_ROWS}: the image dqmm_k needs 64 or 128 (its kernel takes 2 or 4 M tiles of 32 rows)")
    n.add("M_TILES", n.X_ROWS // n.M, "The most M tiles of a call (the L1 sums, the y chain and the x part buffers are built for it).")
    n.add("X_PART_CHUNKS", X_PART_CHUNKS, "The most K chunks of an x part in the mem tile.")
    n.add("X_BUFS", X_BUFS, "x part buffers of the ring in a mem tile.")
    n.add("K_TOTAL", n.X_PART_CHUNKS * n.K_CHUNK, "k of the largest x part (the mem tile x buffers).")
    n.add("K_CHUNKS", n.X_PART_CHUNKS, "K chunks of the largest x part.")
    n.add("K_MIN", n.K_CHUNK, "The smallest K of a call (1 Q4_K chunk = 256).")
    n.add("GLU", 0, "The kernel is built with the 64-wide y slot; GLU is a word of the call.")
    n.add("BF16W", 0, "Q4_K only.")
    n.add("N_OUT", n.N_TILE, "y columns of a panel in the y slot (GLU: h in the second half).")
    n.add("CHUNK_WORDS", n.Q4_CHUNK_WORDS, "int32 of a W chunk.")
    n.add("L_BLOCK", n.M * n.M_TILES, "Rows of the largest L block.")
    n.add("Y_SLOTS", 1 if n.M_TILES == 4 else 2, "y slots of a core (4 M tiles: L1 has room for one).")
    n.add("PP_IDX_Y", 0, "Index in the ping-pong buffer: the y slot of the next M tile.")
    n.add("PP_IDX_Q", 1, "Index in the ping-pong buffer: the q slot of the next K chunk.")
    n.add("PP_LEN", 2, "int32 in the ping-pong buffer of a core.")
    n.add("RTP_LEN", 2, "int32 in the RTP buffer of a core.")
    n.add("RTP_IDX_SHAPE", 0, "RTP word: M tiles | GLU << 3 | panels << 4.")
    n.add("RTP_IDX_K_CHUNKS", 1, "RTP word: the K chunks of the call.")
    n.add("RTP_ACT_SHIFT", 29, "RTP_IDX_SHAPE: shift of 2-bit output act (0=none, 1=GELU, 2=SiLU, 3=sigmoid).")
    add_act_codes(n, "RTP_ACT_SHIFT", sigmoid=True)
    n.add("RTP_BUF_NAME", "dk_rtp", "The RTP buffer of core (c, r) is <RTP_BUF_NAME>_<c>_<r>.")
    n.add("GO_LOCK_NAME", "dk_go", "The lock `go` of core (c, r) is <GO_LOCK_NAME>_<c>_<r>.")
    n.add("MT_XFREE_NAME", "dk_mt_xfree", "The mem tile lock `x free` of column c is <MT_XFREE_NAME>_<c>.")
    n.add("MT_XREADY_NAME", "dk_mt_xready", "The mem tile lock `x ready` of column c is <MT_XREADY_NAME>_<c>.")
    n.add("MT_S2MM_X", dq.MT_S2MM_X, "Mem tile S2MM channel of x (its X_BUFS BDs: the part fills).")
    n.add("MT_MM2S_X", dq.MT_MM2S_X, "Mem tile MM2S channel of x (its X_BUFS BDs: the part sends).")
    n.add("MT_MM2S_Y", dq.MT_MM2S_Y, "Mem tile MM2S channel of y (its ring of 4 max(2, M_TILES) BDs: core by core, tile by tile).")
    n.add("COLS", 3, "Columns of the design.")
    n.add("ROWS", 4, "Cores in a column.")
    n.add("ROUND_COLS", n.N_TILE * n.ROWS, "Output features of a round.")
    n.add("SLOTS", 2, "Items in flight in a column (3 shim BDs each: x, W, y).")
    n.add("SHIM_X", 0, "Shim MM2S channel of x.")
    n.add("SHIM_W", 1, "Shim MM2S channel of W.")
    n.add("SHIM_Y", 0, "Shim S2MM channel of y.")
    mt = (n.X_BUFS * n.X_ROWS * n.K_TOTAL * 2 + 2 * n.ROWS * n.CHUNK_WORDS * 4 + 2 * n.ROWS * (n.M * n.N_OUT // 2) * 4)
    if mt > dq.MT_BYTES:
        sys.exit(f"{PROGRAM}: the mem tile buffers need {mt} B, a mem tile has {dq.MT_BYTES} B")
    return n


def design(n):
    x_ty = vector(n.M * n.K_CHUNK // 2, np.int32)            # one M tile of a K chunk
    qw_ty = vector(n.CHUNK_WORDS, np.int32)
    y_ty = vector(n.M * n.N_OUT // 2, np.int32)              # one M tile of the panel's y
    w_ty = vector(n.N_TILE * n.K_CHUNK // 2, np.int32)
    acc_ty = vector(max(2, n.M_TILES) * n.M * n.N_TILE, np.int32)
    scale_ty = vector(n.SCALE_WORDS, np.int32)
    pick_ty = vector(n.PICK_LANES * n.PICK_LANES // 2, np.int32)
    pp_ty = vector(n.PP_LEN, np.int32)
    rtp_ty = vector(n.RTP_LEN, np.int32)
    x_rows, MT = n.X_ROWS, n.M_TILES
    xp_row, x_chunk = n.K_TOTAL // 2, n.K_CHUNK // 2
    x_l2_ty = vector(x_rows * xp_row, np.int32)

    def core_tile(ct, c, r, panel, zero_int32, make_pick):
        tag = f"{c}_{r}"
        x = [buffer(ct, x_ty, name=f"dk_x{i}_{tag}") for i in range(2)]
        qw = [buffer(ct, qw_ty, name=f"dk_qw{i}_{tag}") for i in range(2)]
        y = [buffer(ct, y_ty, name=f"dk_y{i}_{tag}") for i in range(n.Y_SLOTS)]
        w = buffer(ct, w_ty, name=f"dk_w_{tag}")
        acc = buffer(ct, acc_ty, name=f"dk_acc_{tag}")
        scale = buffer(ct, scale_ty, name=f"dk_scale_{tag}")
        pick = buffer(ct, pick_ty, name=f"dk_pick_{tag}")
        pp = buffer(ct, pp_ty, name=f"dk_pp_{tag}")
        rtp = buffer(ct, rtp_ty, name=f"{n.RTP_BUF_NAME}_{tag}")
        lock(ct, lock_id=dq.LOCK_GO, init=0, sym_name=f"{n.GO_LOCK_NAME}_{tag}")
        x_prod = lock(ct, lock_id=dq.LOCK_X_PROD, init=2)
        x_cons = lock(ct, lock_id=dq.LOCK_X_CONS, init=0)
        q_prod = lock(ct, lock_id=dq.LOCK_Q_PROD, init=2)
        q_cons = lock(ct, lock_id=dq.LOCK_Q_CONS, init=0)
        y_prod = lock(ct, lock_id=dq.LOCK_Y_PROD, init=n.Y_SLOTS)
        y_cons = lock(ct, lock_id=dq.LOCK_Y_CONS, init=0)

        @core(ct, stack_size=dq.STACK_BYTES)
        def _():
            zero_int32(pp, n.PP_LEN)  # one time: the BD chains start at slot 0
            make_pick(pick)
            for _ in range_(sys.maxsize):  # one iteration a panel
                ids = [dq.LOCK_X_PROD, dq.LOCK_X_CONS, dq.LOCK_Q_PROD, dq.LOCK_Q_CONS, dq.LOCK_Y_PROD, dq.LOCK_Y_CONS, dq.LOCK_GO]
                panel(rtp, x[0], x[1], qw[0], qw[1], y[0], y[-1], w, acc, scale, pick, pp, *[constant(CORE_LOCK_BASE + i) for i in ids])

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, dq.CT_S2MM_X, [Bd(b, x_prod, x_cons) for b in x]),
                Chain(DMAChannelDir.S2MM, dq.CT_S2MM_W, [Bd(b, q_prod, q_cons) for b in qw]),
                Chain(DMAChannelDir.MM2S, dq.CT_MM2S_Y, [Bd(b, y_cons, y_prod) for b in y]),
            ])

    def mem_tile(mt, c):
        rows = range(n.ROWS)
        x_l2 = [buffer(mt, x_l2_ty, name=f"dk_mt_x{i}_{c}") for i in range(n.X_BUFS)]
        w_l2 = [[buffer(mt, qw_ty, name=f"dk_mt_w{r}_{i}_{c}") for i in range(2)] for r in rows]
        y_l2 = [[buffer(mt, y_ty, name=f"dk_mt_y{r}_{i}_{c}") for i in range(2)] for r in rows]
        # the sequence sets both x locks at the start of a call, after it reset the two x channels
        x_free = lock(mt, init=n.X_BUFS, sym_name=f"{n.MT_XFREE_NAME}_{c}")
        x_ready = lock(mt, init=0, sym_name=f"{n.MT_XREADY_NAME}_{c}")
        w_free = [lock(mt, init=2) for _ in rows]
        w_ready = [lock(mt, init=0) for _ in rows]
        y_free = [lock(mt, init=2) for _ in rows]
        y_ready = [lock(mt, init=0) for _ in rows]
        # a part to the cores: chunk, M tile, M rows of K_CHUNK (the call writes the length, the row steps and the M tiles)
        send = dict(length=x_rows * xp_row, sizes=(n.X_PART_CHUNKS, x_rows // n.M, n.M, x_chunk),
                    strides=(x_chunk, n.M * xp_row, xp_row, 1))
        chains = [
            Chain(DMAChannelDir.S2MM, dq.MT_S2MM_X, [Bd(b, x_free, x_ready) for b in x_l2]),
            Chain(DMAChannelDir.S2MM, dq.MT_S2MM_W, [Bd(w_l2[r][i], w_free[r], w_ready[r]) for i in range(2) for r in rows]),
        ]
        chains += [Chain(DMAChannelDir.S2MM, dq.MT_S2MM_Y0 + r, [Bd(y_l2[r][i], y_free[r], y_ready[r]) for i in range(2)]) for r in rows]
        chains.append(Chain(DMAChannelDir.MM2S, dq.MT_MM2S_X, [Bd(b, x_ready, x_free, **send) for b in x_l2]))
        chains += [Chain(DMAChannelDir.MM2S, dq.MT_MM2S_W[r], [Bd(w_l2[r][i], w_ready[r], w_free[r]) for i in range(2)]) for r in rows]
        y_bds = []
        for j in range(max(2, MT) * n.ROWS):
            q, rest = divmod(j, n.ROWS * MT)
            r, t = divmod(rest, MT)
            y_bds.append(Bd(y_l2[r][(q * MT + t) % 2], y_ready[r], y_free[r]))
        chains.append(Chain(DMAChannelDir.MM2S, dq.MT_MM2S_Y, y_bds))

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, chains)

    @device(AIEDevice.npu3)
    def _():
        obj = f"{n.PROGRAM}.o"
        args = [rtp_ty, x_ty, x_ty, qw_ty, qw_ty, y_ty, y_ty, w_ty, acc_ty, scale_ty, pick_ty, pp_ty] + [np.int32] * 7
        panel = external_func("dequant_mm_panel_k", inputs=args, link_with=obj)
        zero_int32 = external_func("zero_int32", inputs=[pp_ty, np.int32], link_with=obj)
        make_pick = external_func("make_pick", inputs=[pick_ty], link_with=obj)

        shims = [tile(c, 0) for c in range(n.COLS)]
        mems = [tile(c, 1) for c in range(n.COLS)]
        cores = [[tile(c, dq.FIRST_ROW + r) for r in range(n.ROWS)] for c in range(n.COLS)]
        # the task-complete tokens of all columns go to the controller of column 0 (the sequence runs on uC 0 only); all token flows
        # before the launch routes
        for c, shim in enumerate(shims):
            shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, c])
        for c, shim in enumerate(shims):
            for channel in (0, 1):
                packetflow(c, shim, WireBundle.Control32, channel, [{"dest": shims[0], "port": WireBundle.Controller32, "channel": 0}])
        for c in range(n.COLS):
            launch_routes(shims[c], mems[c], cores[c], c)

        for c in range(n.COLS):
            for r in range(n.ROWS):
                core_tile(cores[c][r], c, r, panel, zero_int32, make_pick)
            mem_tile(mems[c], c)
            dma_flow(shims[c], n.SHIM_X, mems[c], dq.MT_S2MM_X)
            dma_flow(shims[c], n.SHIM_W, mems[c], dq.MT_S2MM_W)
            for r in range(n.ROWS):
                dma_flow(mems[c], dq.MT_MM2S_X, cores[c][r], dq.CT_S2MM_X)
                dma_flow(mems[c], dq.MT_MM2S_W[r], cores[c][r], dq.CT_S2MM_W)
                dma_flow(cores[c][r], dq.CT_MM2S_Y, mems[c], dq.MT_S2MM_Y0 + r)
            dma_flow(mems[c], dq.MT_MM2S_Y, shims[c], n.SHIM_Y)

        # the host makes the sequence (host/dqmm_seq.hpp); aiebu-asm needs one: an empty one
        @runtime_sequence(vector(1, np.int32))
        def _(_unused):
            pass


def main():
    import argparse
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", metavar="PATH", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.toml"))
    ap.add_argument("--header", metavar="PATH", help=f"write {PROGRAM}_params.hpp to PATH, not the design")
    ap.add_argument("--trace-size", type=int, default=0, help="not supported for dqmm_k (make trace: use the image dqmm)")
    args = ap.parse_args()
    if args.trace_size:
        sys.exit(f"{PROGRAM}: no trace build (make trace TRACE_PROGRAM=dqmm traces the same kernel loop)")
    numbers = make_numbers(args.config)
    if args.header:
        numbers.write_header(args.header)
        return
    with mlir_mod_ctx() as ctx:
        design(numbers)
        res = ctx.module.operation.verify()
        if res is not True:
            sys.exit(f"verify: {res}")
        print(ctx.module)


if __name__ == "__main__":
    main()
