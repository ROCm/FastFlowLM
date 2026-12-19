# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Prefill attention DMA chains and locks, on arenas: Gemma 4's sliding layers
(head dim 256, 16 q heads, 8 kv heads, window 1024).

The chains of the Hy-Memory overlay's attention (Hy_mem_30BA3B/attention_prefill)
with d = 256; every buffer is (arena, offset) from layout.py. Only built into the
"attn" variant.
"""
import aie.dialects.aie as aie

from utils import lock_acquire, lock_release
from layout import CT_AT, CT_AG, CT_AGO, MT_AT_EVEN, MT_AT_ODD, MT_AG, elems, bfp

d = 256           # head dim
lq = 16
lk = 16
lk_mt = 128
lq_mt = 64
lq_ct = 32
# K and V arrive host-packed as bfp16 tiles of 16 keys (bf16 units below: bfp(values) // 2)
kv_tile = bfp(lk * d) // 2


def bd(arena, off_bytes, length, dims=None, bd_id=None):
    if dims is None:
        aie.dma_bd(arena, offset=elems(off_bytes), transfer_len=length, bd_id=bd_id)
    else:
        aie.dma_bd(arena, offset=elems(off_bytes), transfer_len=length, sizes = [dim[0] for dim in dims], strides = [dim[1] for dim in dims], bd_id=bd_id)


class BdIds:
    """Fixed BD ids for attention, away from the ones aiecc gives dequant_mm
    (which counts up from 0 / 24). Then most BDs of both ops can stay loaded
    and a switch rewrites only the ids both ops use (host: overlay_host.hpp).
    A mem tile's even channels use BDs 0..23, its odd channels 24..47."""

    def __init__(self, even_first, odd_first):
        self.next = {0: even_first, 1: odd_first}

    def take(self, channel):
        i = self.next[channel % 2]
        self.next[channel % 2] += 1
        return i


CT_BD_FIRST = 8                           # dequant_mm's core BDs are 0..5
MT_EVEN_BD_FIRST = dict(even=14, odd=36)  # attn_memtile_even uses 10 + 12
MT_ODD_BD_FIRST = dict(even=16, odd=40)   # attn_memtile_odd uses 8 + 8


def attn_core(arena, tile):
    q_prod = aie.lock(tile, lock_id=0, init=1)
    q_cons = aie.lock(tile, lock_id=1, init=0)
    in_prod = aie.lock(tile, lock_id=2, init=2)
    in_cons = aie.lock(tile, lock_id=3, init=0)
    o_prod = aie.lock(tile, lock_id=4, init=2)
    o_cons = aie.lock(tile, lock_id=5, init=0)
    A = CT_AT
    ids = iter(range(CT_BD_FIRST, CT_BD_FIRST + 5))

    @aie.mem(tile)
    def body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[2])
        with block[1]:
            lock_acquire(q_prod, 1)
            bd(arena, A["q"], lq_ct * d, bd_id=next(ids))
            lock_release(q_cons, 1)
            aie.next_bd(block[1])
        with block[2]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[3], chain=block[5])
        for i, buf in enumerate(("in0", "in1")):
            with block[3 + i]:
                lock_acquire(in_prod, 1)
                bd(arena, A[buf], kv_tile, bd_id=next(ids))
                lock_release(in_cons, 1)
                aie.next_bd(block[4 - i])
        with block[5]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[6], chain=block[8])
        for i, buf in enumerate(("o0", "o1")):
            with block[6 + i]:
                lock_acquire(o_cons, 1)
                bd(arena, A[buf], 64, bd_id=next(ids))
                lock_release(o_prod, 1)
                aie.next_bd(block[7 - i])
        with block[8]:
            aie.EndOp()


def _o_in_chains(block, first, arena, M, o_prod, o_cons, end_chain, ids):
    """o from 4 cores (S2MM 2..5) into the two o buffers, then o out on MM2S 5"""
    o_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]
    heads = [first, first + 3, first + 6, first + 9]
    for q in range(4):
        head = heads[q]
        with block[head]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 2 + q, dest=block[head + 1], chain=block[head + 3])
        acq = o_prod[q]
        rel = o_prod[q + 1] if q < 3 else o_cons
        for i, buf in enumerate(("o0", "o1")):
            with block[head + 1 + i]:
                lock_acquire(acq, 1)
                bd(arena, M[buf] + 2 * q * lq * d, lq * d, o_dims, bd_id=ids.take(2 + q))
                lock_release(rel, 1)
                aie.next_bd(block[head + 2 - i])
    out = first + 12
    with block[out]:
        aie.dma_start(aie.DMAChannelDir.MM2S, 5, dest=block[out + 1], chain=block[end_chain])
    for i, buf in enumerate(("o0", "o1")):
        with block[out + 1 + i]:
            lock_acquire(o_cons, 1)
            bd(arena, M[buf], 4 * lq * d, bd_id=ids.take(5))
            lock_release(o_prod[0], 1)
            aie.next_bd(block[out + 2 - i])


def attn_memtile_even(arena, tile):
    """q in (S2MM 0, 1) -> 4 core slices (MM2S 0..3); o back from 4 cores"""
    M = MT_AT_EVEN
    q_prod_0 = aie.lock(tile, lock_id=0, init=2)
    q_cons_0 = aie.lock(tile, lock_id=1, init=0)
    q_cons_1 = aie.lock(tile, lock_id=3, init=0)
    q_prod_1 = aie.lock(tile, lock_id=4, init=2)
    q_cons_2 = aie.lock(tile, lock_id=5, init=0)
    q_cons_3 = aie.lock(tile, lock_id=6, init=0)
    o_prod = [aie.lock(tile, lock_id=7, init=2)] + [aie.lock(tile, lock_id=i, init=0) for i in (8, 9, 10)]
    o_cons = aie.lock(tile, lock_id=11, init=0)
    q_dims = [(lq_ct // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]
    ids = BdIds(MT_EVEN_BD_FIRST["even"], MT_EVEN_BD_FIRST["odd"])

    @aie.memtile_dma(tile)
    def body(block):
        # q in: first half (S2MM 0) and second half (S2MM 1) of each buffer
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        for i, buf in enumerate(("q0", "q1")):
            with block[1 + i]:
                lock_acquire(q_prod_0, 1)
                bd(arena, M[buf], lq_mt * d, bd_id=ids.take(0))
                lock_release(q_cons_0, 1)
                aie.next_bd(block[2 - i])
        with block[3]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
        for i, buf in enumerate(("q0", "q1")):
            with block[4 + i]:
                lock_acquire(q_prod_1, 1)
                bd(arena, M[buf] + 2 * lq_mt * d, lq_mt * d, bd_id=ids.take(1))
                lock_release(q_cons_2, 1)
                aie.next_bd(block[5 - i])
        # q out: quarter s of each buffer on MM2S s, chained cons_0 -> cons_1 -> prod_0, cons_2 -> cons_3 -> prod_1
        steps = [(q_cons_0, q_cons_1), (q_cons_1, q_prod_0), (q_cons_2, q_cons_3), (q_cons_3, q_prod_1)]
        for s in range(4):
            head = 6 + 3 * s
            with block[head]:
                aie.dma_start(aie.DMAChannelDir.MM2S, s, dest=block[head + 1], chain=block[head + 3])
            acq, rel = steps[s]
            for i, buf in enumerate(("q0", "q1")):
                with block[head + 1 + i]:
                    lock_acquire(acq, 1)
                    bd(arena, M[buf] + 2 * s * lq_ct * d, lq_ct * d, q_dims, bd_id=ids.take(s))
                    lock_release(rel, 1)
                    aie.next_bd(block[head + 2 - i])
        _o_in_chains(block, 18, arena, M, o_prod, o_cons, 33, ids)
        with block[33]:
            aie.EndOp()


def attn_memtile_odd(arena, tile):
    """k / v in (S2MM 0, 1; 8 bfp16 16-key tiles each) -> broadcast to the cores (MM2S 0); o back from 4 cores"""
    M = MT_AT_ODD
    in_prod = aie.lock(tile, lock_id=0, init=4)
    in_cons = aie.lock(tile, lock_id=1, init=0)
    o_prod = [aie.lock(tile, lock_id=2, init=2)] + [aie.lock(tile, lock_id=i, init=0) for i in (3, 4, 5)]
    o_cons = aie.lock(tile, lock_id=6, init=0)
    blk = lk_mt // lk * kv_tile       # one 128-key block of K (or V), bf16 units
    ids = BdIds(MT_ODD_BD_FIRST["even"], MT_ODD_BD_FIRST["odd"])

    @aie.memtile_dma(tile)
    def body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        for i, buf in enumerate(("in0", "in1")):
            with block[1 + i]:
                lock_acquire(in_prod, 1)
                bd(arena, M[buf], blk, bd_id=ids.take(0))
                lock_release(in_cons, 1)
                aie.next_bd(block[2 - i])
        with block[3]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
        for i, buf in enumerate(("in0", "in1")):
            with block[4 + i]:
                lock_acquire(in_prod, 1)
                bd(arena, M[buf] + 2 * blk, blk, bd_id=ids.take(1))
                lock_release(in_cons, 1)
                aie.next_bd(block[5 - i])
        with block[6]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
        for i, buf in enumerate(("in0", "in1")):
            with block[7 + i]:
                lock_acquire(in_cons, 2)
                bd(arena, M[buf], 2 * blk, bd_id=ids.take(0))
                lock_release(in_prod, 2)
                aie.next_bd(block[8 - i])
        _o_in_chains(block, 9, arena, M, o_prod, o_cons, 24, ids)
        with block[24]:
            aie.EndOp()


# ---- global attention (attn_g): Gemma 4's global layers, head dim 512 -----------------
# A core pair per 16 query rows: the even core (core rows 0, 2) Q K^T + softmax, the
# north (odd) core P V + o (kernel/attn/attn.cc attn_g_qk / attn_g_pv).
# Column c works on q rows 32 (c % 4) .. + 31 of the round (core pair 0 the first 16,
# pair 1 the next 16); columns 0-3 one q head, 4-7 the next. Memtile 3 streams K to
# the 16 even cores and V to the 16 odd ones: both heads of a run share their kv head.
dg = 512
lq_g_mt = 32       # q rows per column and round
kv_half = 64       # K / V rows per memtile buffer (half a 128-row block)
kv_tile_g = bfp(lk * dg) // 2     # one bfp16 16-key K or V tile, bf16 units

DQ_MT_BDS = set(range(0, 4)) | set(range(6, 12)) | set(range(24, 32))   # dequant_mm's memtile BDs
CT_G_BDS = [6, 7, 13, 14, 15]                                             # free of dq (0..5) and attn (8..12)
AG_S_PROD, AG_S_CONS = 6, 7    # even core: free / filled s slots (the kernel's g_s_*_lock)


class BdPool:
    """Memtile BD ids for attn_g: first the ids no other op uses on this column,
    then attn's (a BD two ops use is rewritten at every switch to either; dequant_mm's
    never, so its switches stay as cheap as before)."""

    def __init__(self, col):
        first = MT_EVEN_BD_FIRST if col % 2 == 0 else MT_ODD_BD_FIRST
        n_even, n_odd = (10, 12) if col % 2 == 0 else (8, 8)
        attn = set(range(first["even"], first["even"] + n_even)) | set(range(first["odd"], first["odd"] + n_odd))
        self.free = {}
        for parity, ids in ((0, range(0, 24)), (1, range(24, 48))):
            ids = [i for i in ids if i not in DQ_MT_BDS]
            self.free[parity] = [i for i in ids if i not in attn] + [i for i in ids if i in attn]

    def take(self, channel):
        return self.free[channel % 2].pop(0)


def attn_g_core(arena, tile):
    """even core: S2MM 0 q (16 x 512), S2MM 1 K tiles; the s slot locks (no DMA)"""
    q_prod = aie.lock(tile, lock_id=0, init=1)
    q_cons = aie.lock(tile, lock_id=1, init=0)
    in_prod = aie.lock(tile, lock_id=2, init=2)
    in_cons = aie.lock(tile, lock_id=3, init=0)
    aie.lock(tile, lock_id=AG_S_PROD, init=2)
    aie.lock(tile, lock_id=AG_S_CONS, init=0)
    A = CT_AG
    ids = iter(CT_G_BDS)

    @aie.mem(tile)
    def body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[2])
        with block[1]:
            lock_acquire(q_prod, 1)
            bd(arena, A["q"], lq * dg, bd_id=next(ids))
            lock_release(q_cons, 1)
            aie.next_bd(block[1])
        with block[2]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[3], chain=block[5])
        for i, buf in enumerate(("in0", "in1")):
            with block[3 + i]:
                lock_acquire(in_prod, 1)
                bd(arena, A[buf], kv_tile_g, bd_id=next(ids))
                lock_release(in_cons, 1)
                aie.next_bd(block[4 - i])
        with block[5]:
            aie.EndOp()


def attn_g_core_odd(arena, tile):
    """odd core: S2MM 1 V tiles, MM2S 0 o pieces (8 x 8)"""
    in_prod = aie.lock(tile, lock_id=2, init=2)
    in_cons = aie.lock(tile, lock_id=3, init=0)
    o_prod = aie.lock(tile, lock_id=4, init=2)
    o_cons = aie.lock(tile, lock_id=5, init=0)
    A = CT_AGO
    ids = iter(CT_G_BDS)

    @aie.mem(tile)
    def body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[1], chain=block[3])
        for i, buf in enumerate(("in0", "in1")):
            with block[1 + i]:
                lock_acquire(in_prod, 1)
                bd(arena, A[buf], kv_tile_g, bd_id=next(ids))
                lock_release(in_cons, 1)
                aie.next_bd(block[2 - i])
        with block[3]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
        for i, buf in enumerate(("o0", "o1")):
            with block[4 + i]:
                lock_acquire(o_cons, 1)
                bd(arena, A[buf], 64, bd_id=next(ids))
                lock_release(o_prod, 1)
                aie.next_bd(block[5 - i])
        with block[6]:
            aie.EndOp()


def attn_g_memtile(arena, tile, col, has_kv):
    """q in (S2MM 0) -> core rows 0 / 2 (MM2S 0 / 1); o from core rows 1 / 3 (S2MM 2 / 3)
    -> shim (MM2S 5). has_kv: K in (S2MM 4) -> the 16 even cores (MM2S 2), V in (S2MM 5)
    -> the 16 odd cores (MM2S 3), 64-row halves of each 128-row block."""
    M = MT_AG
    d = dg
    ids = BdPool(col)
    q_prod = aie.lock(tile, lock_id=0, init=2)
    q_cons = [aie.lock(tile, lock_id=1, init=0), aie.lock(tile, lock_id=2, init=0)]
    o_prod = [aie.lock(tile, lock_id=3, init=2), aie.lock(tile, lock_id=4, init=0)]
    o_cons = aie.lock(tile, lock_id=5, init=0)
    q_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]
    o_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]
    kv_len = kv_half // lk * kv_tile_g     # 4 bfp16 16-key tiles, as packed by the host
    S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
    # (direction, channel, [(byte offset, length, dims, acquire, release)] in loop order)
    chans = [
        (S2MM, 0, [(M[b], lq_g_mt * d, None, q_prod, q_cons[0]) for b in ("q0", "q1")]),
        (MM2S, 0, [(M[b], lq * d, q_dims, q_cons[0], q_cons[1]) for b in ("q0", "q1")]),
        (MM2S, 1, [(M[b] + 2 * lq * d, lq * d, q_dims, q_cons[1], q_prod) for b in ("q0", "q1")]),
        (S2MM, 2, [(M[b], lq * d, o_dims, o_prod[0], o_prod[1]) for b in ("o0", "o1")]),
        (S2MM, 3, [(M[b] + 2 * lq * d, lq * d, o_dims, o_prod[1], o_cons) for b in ("o0", "o1")]),
        (MM2S, 5, [(M[b], lq_g_mt * d, None, o_cons, o_prod[0]) for b in ("o0", "o1")]),
    ]
    if has_kv:
        k_prod = aie.lock(tile, lock_id=6, init=2)
        k_cons = aie.lock(tile, lock_id=7, init=0)
        v_prod = aie.lock(tile, lock_id=8, init=2)
        v_cons = aie.lock(tile, lock_id=9, init=0)
        chans += [
            (S2MM, 4, [(M[b], kv_len, None, k_prod, k_cons) for b in ("k0", "k1")]),
            (S2MM, 5, [(M[b], kv_len, None, v_prod, v_cons) for b in ("v0", "v1")]),
            (MM2S, 2, [(M[b], kv_len, None, k_cons, k_prod) for b in ("k0", "k1")]),
            (MM2S, 3, [(M[b], kv_len, None, v_cons, v_prod) for b in ("v0", "v1")]),
        ]

    @aie.memtile_dma(tile)
    def body(block):
        pos = 0          # the block that starts the next channel (0: the entry block)
        for direction, channel, bufs in chans:
            first, nxt = pos + 1, pos + 1 + len(bufs)
            if pos == 0:
                aie.dma_start(direction, channel, dest=block[first], chain=block[nxt])
            else:
                with block[pos]:
                    aie.dma_start(direction, channel, dest=block[first], chain=block[nxt])
            for i, (off, length, dims, acq, rel) in enumerate(bufs):
                with block[first + i]:
                    lock_acquire(acq, 1)
                    bd(arena, off, length, dims, bd_id=ids.take(channel))
                    lock_release(rel, 1)
                    aie.next_bd(block[first + (i + 1) % len(bufs)])
            pos = nxt
        with block[pos]:
            aie.EndOp()
