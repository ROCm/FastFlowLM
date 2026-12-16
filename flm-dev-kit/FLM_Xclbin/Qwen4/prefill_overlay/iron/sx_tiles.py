# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""sx: Q8_0 x bfp16 matmul with the acc16 structure (kernel/sx.h) -- DMA chains and locks, on arenas.

Per column and 256 k slice the 8 Q8_0 units of the column's 128 n (4736 B each) arrive in the mem tile (a ring of
2 slices); MM2S 2 sends units 0, 2, 4, 6 to both even cores of the column, MM2S 3 units 1, 3, 5, 7 to both odd
cores, one unit per core buffer. x: one m8 row group x 256 k of bfp16 A tiles (2304 B) per chunk, broadcast along
a core row from MT[2 r]. y: each core sends 4 m8 groups x 128 n (8 KB) per chunk into the mem tile of its row
half, which joins the 4 cores into 32 rows x 512 n for the shim.

Core BDs 8..14, mem tile BDs 12..23 (even channels) and 32..41 (odd channels): none of dq's.
"""
import aie.dialects.aie as aie

from utils import lock_acquire, lock_release
from layout import CT_SX, MT_SX
from dq_tiles import bd

UNIT = 4736                         # one padded Q8_0 unit (16 rows x 256 k), bytes
X_CHUNK = 2304                      # one m8 group x 256 k of bfp16 A tiles, bytes
Y_CHUNK = 4 * 16 * 64               # one core output chunk: 4 m8 groups x 16 n8 tiles (bf16 elements)
YN = 512                            # n of a mem tile's y buffer (4 cores x 128)
QW_SLICE = 8 * UNIT                 # the column's units of one k slice, bytes

CT_BD = dict(x=(8, 9), qw=10, y=(11, 12, 13, 14))
MT_BD = dict(x_in=(12, 13), x_out=(14, 15),
             y_in=((32, 33), (16, 17), (34, 35), (18, 19)), y_out=(36, 37),
             qw_in=(38, 39), qw_e=(20, 21), qw_o=(40, 41))


def sx_core(arena, tile):
    """chains + locks of one core (both cores of a pair alike: each tile holds its own parity's unit)"""
    x_prod = aie.lock(tile, lock_id=0, init=2)
    x_cons = aie.lock(tile, lock_id=1, init=0)
    # one unit buffer read by both cores of the pair: 2 credits
    qw_prod = aie.lock(tile, lock_id=2, init=2)
    qw_cons = aie.lock(tile, lock_id=3, init=0)
    y_prod = aie.lock(tile, lock_id=4, init=4)
    y_cons = aie.lock(tile, lock_id=5, init=0)
    aie.lock(tile, lock_id=6, init=0)        # sync, used by the cores only

    @aie.mem(tile)
    def mem(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        for i, buf in enumerate(("x0", "x1")):
            with block[1 + i]:
                lock_acquire(x_prod, 1)
                bd(arena, CT_SX[buf], X_CHUNK // 2, bd_id=CT_BD["x"][i])
                lock_release(x_cons, 1)
                aie.next_bd(block[2 - i])
        with block[3]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4], chain=block[5])
        with block[4]:
            lock_acquire(qw_prod, 2)
            bd(arena, CT_SX["qw"], UNIT // 2, bd_id=CT_BD["qw"])
            lock_release(qw_cons, 2)
            aie.next_bd(block[4])
        with block[5]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[6], chain=block[10])
        for i in range(4):
            with block[6 + i]:
                lock_acquire(y_cons, 1)
                bd(arena, CT_SX["y_acc"] + 2 * i * Y_CHUNK, Y_CHUNK, bd_id=CT_BD["y"][i])
                lock_release(y_prod, 1)
                aie.next_bd(block[6 + (i + 1) % 4])
        with block[10]:
            aie.EndOp()


def sx_memtile(arena, tile, with_x):
    """mem tile chains + locks: x to a core row (with_x: MT[2 r]), y from 4 cores, the column's Q8_0 units"""
    M = MT_SX
    if with_x:
        x_prod = aie.lock(tile, lock_id=0, init=2)
        x_cons = aie.lock(tile, lock_id=1, init=0)
    # y join: each of the 4 S2MM channels takes one of the 4 producer credits of a buffer and adds one consumer
    # credit; the output waits for all 4
    y_prod = [aie.lock(tile, lock_id=5, init=4), aie.lock(tile, lock_id=6, init=4)]
    y_cons = [aie.lock(tile, lock_id=7, init=0), aie.lock(tile, lock_id=8, init=0)]
    # unit slices: written once, read by the two MM2S (one credit each)
    qw_prod = [aie.lock(tile, lock_id=10, init=2), aie.lock(tile, lock_id=12, init=2)]
    qw_cons = [aie.lock(tile, lock_id=11, init=0), aie.lock(tile, lock_id=13, init=0)]

    xl = 4 * X_CHUNK // 2                                   # 4 chunks (32 rows), bf16 elements
    y_in_dims = [(4, 8 * YN), (16, 8), (8, YN), (8, 1)]     # [g 4][n8 16][r 8][n 8] -> rows 8 g + r, n 8 t + n
    hu = UNIT // 2                                          # one unit, bf16 elements
    qw_dims = [(4, 2 * hu), (8, hu // 8), (hu // 8, 1)]     # every other unit (sizes <= 1023 words per dimension)

    @aie.memtile_dma(tile)
    def body(block):
        nb = 1
        heads = []

        def chain(dirn, ch, bufs):
            """one channel's BD ring from block nb: bufs = [(acquire, n, off, len, dims, release, bd_id)]"""
            nonlocal nb
            head = nb
            heads.append((dirn, ch, head))
            for i, (acq, na, off, length, dims, rel, bd_id) in enumerate(bufs):
                with block[head + i]:
                    lock_acquire(acq, na)
                    bd(arena, off, length, dims, bd_id=bd_id)
                    lock_release(rel, na)
                    aie.next_bd(block[head + (i + 1) % len(bufs)])
            nb += len(bufs)

        if with_x:
            chain(aie.DMAChannelDir.S2MM, 0,
                  [(x_prod, 1, M["x0"], xl, None, x_cons, MT_BD["x_in"][0]),
                   (x_prod, 1, M["x1"], xl, None, x_cons, MT_BD["x_in"][1])])
            chain(aie.DMAChannelDir.MM2S, 0,
                  [(x_cons, 1, M["x0"], xl, None, x_prod, MT_BD["x_out"][0]),
                   (x_cons, 1, M["x1"], xl, None, x_prod, MT_BD["x_out"][1])])
        for q in range(4):
            chain(aie.DMAChannelDir.S2MM, 1 + q,
                  [(y_prod[i], 1, M[buf] + 2 * 128 * q, Y_CHUNK, y_in_dims, y_cons[i], MT_BD["y_in"][q][i])
                   for i, buf in enumerate(("y0", "y1"))])
        chain(aie.DMAChannelDir.MM2S, 1,
              [(y_cons[i], 4, M[buf], 32 * YN, None, y_prod[i], MT_BD["y_out"][i])
               for i, buf in enumerate(("y0", "y1"))])
        chain(aie.DMAChannelDir.S2MM, 5,
              [(qw_prod[i], 2, M[buf], QW_SLICE // 2, None, qw_cons[i], MT_BD["qw_in"][i])
               for i, buf in enumerate(("qw0", "qw1"))])
        chain(aie.DMAChannelDir.MM2S, 2,
              [(qw_cons[i], 1, M[buf], 4 * hu, qw_dims, qw_prod[i], MT_BD["qw_e"][i])
               for i, buf in enumerate(("qw0", "qw1"))])
        chain(aie.DMAChannelDir.MM2S, 3,
              [(qw_cons[i], 1, M[buf] + UNIT, 4 * hu, qw_dims, qw_prod[i], MT_BD["qw_o"][i])
               for i, buf in enumerate(("qw0", "qw1"))])
        end = nb
        # channel starts: block 0 starts the first chain, each start block chains to the next
        starts = list(range(end + 1, end + 1 + len(heads) - 1))
        with block[end]:
            aie.EndOp()
        for j, (dirn, ch, head) in enumerate(heads):
            if j == 0:
                aie.dma_start(dirn, ch, dest=block[head], chain=block[starts[0]] if starts else block[end])
            else:
                with block[starts[j - 1]]:
                    aie.dma_start(dirn, ch, dest=block[head],
                                  chain=block[starts[j]] if j < len(starts) else block[end])
