# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""bfp16 dequant_mm (FLM_Xclbin/dequant_mm_bfp16_rtm2_glu_512x512x512) DMA chains and locks, on arenas.

Same chains, locks and dimensions as that design's dequant_mm_tile.py; every
buffer is (arena, offset) from layout.py instead of its own aie.buffer. Only
built into the "dq" variant (its configuration is replayed by the host).

The host shortens a dispatch to m rows per core row by rewriting memtile BDs
(rtm_rearm in the engine), so the memtile BD ids are pinned to the standalone
design's: x S2MM0 0, 1; x MM2S0 2..5; y S2MM1 24, 25; S2MM2 6, 7; S2MM3 26, 27;
S2MM4 8, 9; y MM2S1 28, 29; qw S2MM5 30, 31; qw MM2S2 10, 11. Memtile BDs
from 14 / 36 and core BDs from 8 are free for another op. The dqx variant (xbfp=True) is the same
with x as bfp16 A tiles (see dq_memtile / x_chain).
"""
import aie.dialects.aie as aie

from utils import lock_acquire, lock_release
from layout import CT_DQ_E, CT_DQ_O, MT_DQ, XB_BYTES, XB_RING, elems

# shapes (bf16 elements unless noted), kernel/dq/common.hpp
m, k, n = 128, 512, 64
m_slice, y_slice = 16, 256
QW_BYTES = 4736                     # one q4_k block (32 rows x 256)
X_CT = m_slice * 128                # x chunk per core buffer

MT_BD = dict(x_in=(0, 1), x_out=(2, 3, 4, 5),
             y_in=((24, 25), (6, 7), (26, 27), (8, 9)), y_out=(28, 29),
             qw_in=(30, 31), qw_out=(10, 11))


def bd(arena, off_bytes, length, dims=None, bd_id=None):
    """aie.dma_bd on a bf16 arena at a byte offset"""
    kw = {} if bd_id is None else dict(bd_id=bd_id)
    if dims is None:
        aie.dma_bd(arena, offset=elems(off_bytes), transfer_len=length, **kw)
    else:
        aie.dma_bd(arena, offset=elems(off_bytes), transfer_len=length,
                   sizes=[dim[0] for dim in dims], strides=[dim[1] for dim in dims], **kw)


# dqx (xbfp): x arrives as bfp16 A tiles, a ring of XB_RING linear chunks (core BDs 0, 1 and 6 / 4)
XB_BD = dict(e=(0, 1, 6), o=(0, 1, 4))


def x_chain(block, first, arena, base, x_prod, x_cons, xbfp, side):
    """the core's x S2MM chain from block[first]: dq's ping / pong re-tiling, or dqx's linear ring"""
    if not xbfp:
        x_dims = [(m_slice, 8), (128 // 8, m_slice * 8), (8, 1)]
        bufs = [(base["x0"], X_CT, x_dims, 0), (base["x1"], X_CT, x_dims, 1)]
    else:
        bufs = [(base["x0"] + i * XB_BYTES, XB_BYTES // 2, None, XB_BD[side][i]) for i in range(XB_RING)]
    for i, (off, length, dims, bd_id) in enumerate(bufs):
        with block[first + i]:
            lock_acquire(x_prod, 1)
            bd(arena, off, length, dims, bd_id=bd_id)
            lock_release(x_cons, 1)
            aie.next_bd(block[first + (i + 1) % len(bufs)])
    return first + len(bufs)


def dq_core_pair(arena_e, arena_o, tile_e, tile_o, xbfp=False):
    """chains + locks of one (even, odd) core pair; core BDs 0..5 (dqx: + 6)"""
    x_init = XB_RING if xbfp else 2
    x_prod = aie.lock(tile_e, lock_id=0, init=x_init)
    x_cons = aie.lock(tile_e, lock_id=1, init=0)
    # one producer / consumer pair per weight buffer: each core reads and frees
    # either buffer on its own (Q4_K: qw0 then qw1; Q8_0: both at once)
    qw_prod = [aie.lock(tile_e, lock_id=2, init=2), aie.lock(tile_e, lock_id=7, init=2)]
    qw_cons = [aie.lock(tile_e, lock_id=3, init=0), aie.lock(tile_e, lock_id=8, init=0)]
    y_prod = aie.lock(tile_e, lock_id=4, init=2)
    y_cons = aie.lock(tile_e, lock_id=5, init=0)
    aie.lock(tile_e, lock_id=6, init=0)      # sync, used by the cores only
    x_prod_o = aie.lock(tile_o, lock_id=0, init=x_init)
    x_cons_o = aie.lock(tile_o, lock_id=1, init=0)
    y_prod_o = aie.lock(tile_o, lock_id=4, init=2)
    y_cons_o = aie.lock(tile_o, lock_id=5, init=0)
    aie.lock(tile_o, lock_id=6, init=0)      # sync

    E = CT_DQ_E

    @aie.mem(tile_e)
    def mem_e(block):
        nx = XB_RING if xbfp else 2
        h = 1 + nx                      # block of the next chain head
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[h])
        x_chain(block, 1, arena_e, E, x_prod, x_cons, xbfp, "e")
        with block[h]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[h + 1], chain=block[h + 3])
        # every block is read by both cores of the pair: 2 credits per buffer
        with block[h + 1]:
            lock_acquire(qw_prod[0], 2)
            bd(arena_e, E["qw0"], QW_BYTES // 2, bd_id=2)
            lock_release(qw_cons[0], 2)
            aie.next_bd(block[h + 2])
        with block[h + 2]:
            lock_acquire(qw_prod[1], 2)
            bd(arena_e, E["qw1"], QW_BYTES // 2, bd_id=3)
            lock_release(qw_cons[1], 2)
            aie.next_bd(block[h + 1])
        with block[h + 3]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[h + 4], chain=block[h + 6])
        with block[h + 4]:
            lock_acquire(y_cons, 1)
            bd(arena_e, E["y0"], y_slice, bd_id=4)
            lock_release(y_prod, 1)
            aie.next_bd(block[h + 5])
        with block[h + 5]:
            lock_acquire(y_cons, 1)
            bd(arena_e, E["y1"], y_slice, bd_id=5)
            lock_release(y_prod, 1)
            aie.next_bd(block[h + 4])
        with block[h + 6]:
            aie.EndOp()

    O = CT_DQ_O

    @aie.mem(tile_o)
    def mem_o(block):
        nx = XB_RING if xbfp else 2
        h = 1 + nx
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[h])
        x_chain(block, 1, arena_o, O, x_prod_o, x_cons_o, xbfp, "o")
        with block[h]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[h + 1], chain=block[h + 3])
        with block[h + 1]:
            lock_acquire(y_cons_o, 1)
            bd(arena_o, O["y0"], y_slice, bd_id=2)
            lock_release(y_prod_o, 1)
            aie.next_bd(block[h + 2])
        with block[h + 2]:
            lock_acquire(y_cons_o, 1)
            bd(arena_o, O["y1"], y_slice, bd_id=3)
            lock_release(y_prod_o, 1)
            aie.next_bd(block[h + 1])
        with block[h + 3]:
            aie.EndOp()


def dq_memtile(arena, tile, xbfp=False):
    """mem tile chains + locks (x to a core row, y from 4 cores, q4_k weights)

    xbfp (dqx): the x slab is bfp16 A tiles, [m16 group][4 chunks of 128 k][2304 B] (host/xbfp.hpp), so a k half
    of a group is 2 contiguous chunks; same BDs and locks as dq"""
    M = MT_DQ
    x_prod = aie.lock(tile, lock_id=0, init=2)
    x_cons = [aie.lock(tile, lock_id=i, init=0) for i in (1, 2)]
    aie.lock(tile, lock_id=3, init=0)     # the standalone design's, unused; rtm_rearm resets 0..4
    aie.lock(tile, lock_id=4, init=0)
    # y join: each of the 4 S2MM channels takes one of the 4 producer credits of
    # a buffer and adds one consumer credit; the output waits for all 4
    y_prod = [aie.lock(tile, lock_id=5, init=4), aie.lock(tile, lock_id=6, init=4)]
    y_cons = [aie.lock(tile, lock_id=7, init=0), aie.lock(tile, lock_id=8, init=0)]
    qw_prod = aie.lock(tile, lock_id=10, init=2)
    qw_cons = aie.lock(tile, lock_id=11, init=0)

    if not xbfp:
        x_in_len, x_out_len = m * k, m * k // 2
        x_out_dims = [(m // 16, 16 * k), (2, 128), (16, k), (128, 1)]
        x_half = lambda s: s * k                                     # bytes: k bf16 = half a row of 512 k
    else:
        cb = XB_BYTES // 2                                           # one chunk, in bf16 elements
        x_in_len, x_out_len = (m // 16) * 4 * cb, (m // 16) * 2 * cb
        x_out_dims = [(m // 16, 4 * cb), (8, cb // 4), (cb // 4, 1)]  # sizes <= 512 per dimension
        x_half = lambda s: s * 2 * XB_BYTES
    y_in_dims = [(m // 8, 8 * n), (8, 8), (8, n), (8, 1)]

    @aie.memtile_dma(tile)
    def body(block):
        # x in: whole 128 x 512 slab, ping / pong
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        for i, buf in enumerate(("x0", "x1")):
            with block[1 + i]:
                lock_acquire(x_prod, 1)
                bd(arena, M[buf], x_in_len, bd_id=MT_BD["x_in"][i])
                lock_release(x_cons[0], 1)
                aie.next_bd(block[2 - i])
        # x out: one send per k half of each slab (both n slices of a k slice are
        # resident in the cores, so every x chunk is consumed once)
        with block[3]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[4], chain=block[8])
        for b, buf in enumerate(("x0", "x1")):
            for s in range(2):
                idx = 4 + 2 * b + s
                with block[idx]:
                    lock_acquire(x_cons[s], 1)
                    bd(arena, M[buf] + x_half(s), x_out_len, x_out_dims, bd_id=MT_BD["x_out"][2 * b + s])
                    lock_release(x_cons[1] if s == 0 else x_prod, 1)
                    aie.next_bd(block[idx + 1] if idx < 7 else block[4])
        # y in from the 4 cores of a row (S2MM 1..4), each a quarter of the slab
        heads = [8, 11, 14, 17]
        for q in range(4):
            head = heads[q]
            with block[head]:
                aie.dma_start(aie.DMAChannelDir.S2MM, 1 + q, dest=block[head + 1],
                              chain=block[head + 3] if q < 3 else block[20])
            for i, buf in enumerate(("y0", "y1")):
                with block[head + 1 + i]:
                    lock_acquire(y_prod[i], 1)
                    bd(arena, M[buf] + 2 * q * m * n, m * n, y_in_dims, bd_id=MT_BD["y_in"][q][i])
                    lock_release(y_cons[i], 1)
                    aie.next_bd(block[head + 2 - i])
        # y out to the shim
        with block[20]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 1, dest=block[21], chain=block[23])
        for i, buf in enumerate(("y0", "y1")):
            with block[21 + i]:
                lock_acquire(y_cons[i], 4)
                bd(arena, M[buf], 4 * m * n, [(m, n), (4, m * n), (n, 1)], bd_id=MT_BD["y_out"][i])
                lock_release(y_prod[i], 4)
                aie.next_bd(block[22 - i])
        # q4_k weights in / out
        with block[23]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 5, dest=block[24], chain=block[26])
        for i, buf in enumerate(("qw0", "qw1")):
            with block[24 + i]:
                lock_acquire(qw_prod, 1)
                bd(arena, M[buf], QW_BYTES // 2, bd_id=MT_BD["qw_in"][i])
                lock_release(qw_cons, 1)
                aie.next_bd(block[25 - i])
        with block[26]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 2, dest=block[27], chain=block[29])
        for i, buf in enumerate(("qw0", "qw1")):
            with block[27 + i]:
                lock_acquire(qw_cons, 1)
                bd(arena, M[buf], QW_BYTES // 2, bd_id=MT_BD["qw_out"][i])
                lock_release(qw_prod, 1)
                aie.next_bd(block[28 - i])
        with block[29]:
            aie.EndOp()
