# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Qwen4-35B-A3B verify overlay (8 tokens at once; the decode overlay's layout without its glue cores). Core rows 3
# and 4 of every column are stream cores: shim MM2S channel r of column j feeds core (j, 3 + r) directly, one
# 4736-byte unit at a time (see kernel/decode_core.cc), and the core's y units go back on shim S2MM channel r.
# A stream core keeps the 8 tokens' x tiles in a buffer of its neighbour tile (row 2 under row 3, row 5 over row 4;
# for core (0, 4) the hub tile (0, 5)), its work areas in its own tile.
# Expert slot e is column e: its two cores exchange h through landing zones in both cores' work areas (locks 4-7
# of the row 3 tile), and core (0, 4) passes the host's commands to the hub above (buffer tk, locks 13-15 of the
# hub tile), which drives the shims' BDs (the persistent protocol of kernel/hub.cc).

import numpy as np

from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
try:  # mlir-aie as pinned by CI
    from aie.helpers.dialects.scf import _for as range_
except ImportError:  # newer mlir-aie moved it
    from aie.helpers.dialects.scf import _for as range_

from utils import connect_dma, core_link_kwargs, dma_bd_compat, generate_tile_map, lock_acquire, lock_release, NEW_LINK_API

COLS = 8
UNIT = 4736          # bytes: one Q4_K block of 32 x 256
RING = 4             # units in flight per core
W_BASE = 16384       # bytes: a stream core's ring units, then wrap
WRAP = 4352          # bytes: the head of ring unit 0 when a packed Q8_0 half block wraps around
Y_UNIT = 96          # floats
STACK = 8192         # bytes
SC_BYTES = 16192     # a stream core's work areas (kernel/decode_core.cc)
XT_BYTES = 33024     # the 8 tokens' x as int8 tiles, K up to 4096, then their scales
TK = 1152            # words of the hub's tk buffer
TKD = 16             # words of the dummy tk of the other stream cores


def stream_core(ct, unit_ty, y_ty, wrap_ty, fn, sc, scp, xt, tk, row, obj):
    # the ring units back to back and wrap right after them: a packed Q8_0 half block runs in place across two units
    w = [aie.buffer(ct.tile, unit_ty, name=f"w{i}_{ct.row}_{ct.col}", address=W_BASE + i * UNIT) for i in range(RING)]
    wrap = aie.buffer(ct.tile, wrap_ty, name=f"wrap_{ct.row}_{ct.col}", address=W_BASE + RING * UNIT)
    y = [aie.buffer(ct.tile, y_ty, name=f"y{i}_{ct.row}_{ct.col}") for i in range(2)]
    w_prod = aie.lock(ct.tile, lock_id=0, init=RING)
    w_cons = aie.lock(ct.tile, lock_id=1, init=0)
    y_prod = aie.lock(ct.tile, lock_id=2, init=2)
    y_cons = aie.lock(ct.tile, lock_id=3, init=0)

    @aie.core(ct.tile, stack_size=STACK, **core_link_kwargs(obj))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            fn(*w, *y, wrap, sc, scp, xt, tk, row)

    @aie.mem(ct.tile)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel=1, dest=block[1], chain=block[1 + RING])
        for i in range(RING):
            with block[1 + i]:
                lock_acquire(w_prod, 1)
                dma_bd_compat(w[i])
                lock_release(w_cons, 1)
                aie.next_bd(block[1 + (i + 1) % RING])
        with block[1 + RING]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=0, dest=block[2 + RING], chain=block[4 + RING])
        for i in range(2):
            with block[2 + RING + i]:
                lock_acquire(y_cons, 1)
                dma_bd_compat(y[i])
                lock_release(y_prod, 1)
                aie.next_bd(block[2 + RING + (i + 1) % 2])
        with block[4 + RING]:
            aie.EndOp()


HUB_COL, HUB_ROW = 0, 3     # CT index: core (0, 5)
# fixed addresses (the host writes args), high in the tile: the x tiles of core (0, 4) live below them
HUB_OUT, HUB_IN, HUB_ARGS, HUB_TR = 0xF000, 0xF100, 0xF200, 0xF300
HUB_STACK = 4096
# Control packet ids, hub -> shim j, and the read responses (kernel/hub.cc has the same table). Found by search:
# aiecc merges the rules of flows that leave a switch the same way into one mask/match pair, and the switch takes
# the first matching rule, so most id sets send some shims' packets the wrong way (check_routes.py catches it).
CTRL_IDS = [16, 17, 0, 8, 12, 14, 6, 7]
RESP_ID = 28


def hub_core(ct):
    u32 = np.dtype[np.uint32]
    out = aie.buffer(ct.tile, np.ndarray[(8,), u32], name="hub_out", address=HUB_OUT)
    inp = aie.buffer(ct.tile, np.ndarray[(4,), u32], name="hub_in", address=HUB_IN)
    args = aie.buffer(ct.tile, np.ndarray[(16,), np.dtype[np.int32]], name="hub_args", address=HUB_ARGS)
    out_prod = aie.lock(ct.tile, lock_id=6, init=1)
    out_cons = aie.lock(ct.tile, lock_id=7, init=0)
    in_prod = aie.lock(ct.tile, lock_id=8, init=1)
    in_cons = aie.lock(ct.tile, lock_id=9, init=0)
    aie.lock(ct.tile, lock_id=10, init=0)   # start, set by the host
    tr = aie.buffer(ct.tile, np.ndarray[(4,), u32], name="hub_tr", address=HUB_TR)
    tr_prod = aie.lock(ct.tile, lock_id=11, init=1)
    tr_cons = aie.lock(ct.tile, lock_id=12, init=0)
    # the command block from core (0, 4) below
    tk = aie.buffer(ct.tile, np.ndarray[(TK,), np.dtype[np.float32]], name="hub_tk")
    aie.lock(ct.tile, lock_id=13, init=1)   # TK_PROD
    aie.lock(ct.tile, lock_id=14, init=0)   # TK_CONS
    aie.lock(ct.tile, lock_id=15, init=0)   # TK_DONE
    ty = [np.ndarray[(8,), u32], np.ndarray[(4,), u32], np.ndarray[(16,), np.dtype[np.int32]], np.ndarray[(4,), u32],
          np.ndarray[(TK,), np.dtype[np.float32]]]
    if NEW_LINK_API:
        fn = aie.external_func("hub", ty, link_with="hub.o")
    else:
        fn = aie.external_func("hub", ty)

    @aie.core(ct.tile, stack_size=HUB_STACK, **core_link_kwargs("hub.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            fn(out, inp, args, tr, tk)

    @aie.mem(ct.tile)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel=1, dest=block[1], chain=block[2])
        with block[1]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(inp, offset=0, transfer_len=1, bd_id=11)
            lock_release(in_cons, 1)
            aie.next_bd(block[1])
        with block[2]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=1, dest=block[3], chain=block[4])
        with block[3]:
            lock_acquire(out_cons, 1)
            aie.dma_bd(out, offset=0, transfer_len=1, bd_id=10)   # length set per packet by the kernel
            lock_release(out_prod, 1)
            aie.next_bd(block[3])
        with block[4]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel=0, dest=block[5], chain=block[6])
        with block[5]:
            lock_acquire(tr_cons, 1)
            aie.dma_bd(tr, offset=0, transfer_len=1)
            lock_release(tr_prod, 1)
            aie.next_bd(block[5])
        with block[6]:
            aie.EndOp()
    return tk


def design():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, COLS)
            unit_ty = np.ndarray[(UNIT,), np.dtype[np.uint8]]
            wrap_ty = np.ndarray[(WRAP,), np.dtype[np.uint8]]
            y_ty = np.ndarray[(Y_UNIT,), np.dtype[np.float32]]
            sc_ty = np.ndarray[(SC_BYTES,), np.dtype[np.uint8]]
            xt_ty = np.ndarray[(XT_BYTES,), np.dtype[np.uint8]]
            tk_ty = np.ndarray[(TK,), np.dtype[np.float32]]
            tkd_ty = np.ndarray[(TKD,), np.dtype[np.int32]]
            head = [unit_ty] * RING + [y_ty] * 2 + [wrap_ty, sc_ty, sc_ty, xt_ty]

            def ext(name, ty):
                return aie.external_func(name, ty, link_with=f"{name}.o") if NEW_LINK_API else aie.external_func(name, ty)
            fn = ext("decode_core", head + [tkd_ty, T.i32()])
            fn_hn = ext("decode_core_hn", head + [tk_ty, T.i32()])
            hub = CT[HUB_ROW][HUB_COL]
            hub_tk = hub_core(hub)
            for j in range(COLS):
                st = [CT[1][j], CT[2][j]]
                scb = [aie.buffer(st[r].tile, sc_ty, name=f"sc_{st[r].row}_{j}") for r in range(2)]
                aie.lock(CT[1][j].tile, lock_id=4, init=0)   # HB_H2: row 3 wrote its half
                aie.lock(CT[1][j].tile, lock_id=5, init=0)   # HB_H3: row 4 wrote its half
                aie.lock(CT[1][j].tile, lock_id=6, init=1)   # HB_C2: row 3 took the whole h
                aie.lock(CT[1][j].tile, lock_id=7, init=1)   # HB_C3: row 4 took the whole h
                xts = [aie.buffer(CT[0][j].tile, xt_ty, name=f"xt_2_{j}"), aie.buffer(CT[3][j].tile, xt_ty, name=f"xt_5_{j}")]
                for r in range(2):
                    hn = j == HUB_COL and r == 1
                    tk = hub_tk if hn else aie.buffer(st[r].tile, tkd_ty, name=f"tkd_{st[r].row}_{j}")
                    stream_core(st[r], unit_ty, y_ty, wrap_ty, fn_hn if hn else fn, scb[r], scb[1 - r], xts[r], tk, j + COLS * r,
                                "decode_core_hn.o" if hn else "decode_core.o")
                    connect_dma(IT[j], st[r], r, 1)
                    connect_dma(st[r], IT[j], 0, r)
            for j in range(COLS):
                # Upstream mlir-aie takes one `dests` list in place of dest / dest_port / dest_channel.
                aie.packetflow(pkt_id=CTRL_IDS[j], source=hub.tile, source_port=aie.WireBundle.DMA, source_channel=1,
                               dests=[{"dest": IT[j].tile, "port": aie.WireBundle.TileControl, "channel": 0}])
            aie.packetflow(pkt_id=RESP_ID, source=IT[0].tile, source_port=aie.WireBundle.TileControl, source_channel=0,
                           dests=[{"dest": hub.tile, "port": aie.WireBundle.DMA, "channel": 1}])
        print(ctx.module)


if __name__ == "__main__":
    design()
