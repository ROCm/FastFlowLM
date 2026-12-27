# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import numpy as np
from aie.ir import IntegerAttr, IntegerType

from aie.dialects.aie import *
from aie.dialects.aiex import *
try:  # mlir-aie as pinned by CI
    from aie.helpers.dialects.ext.scf import _for as range_
except ImportError:  # newer mlir-aie moved it
    from aie.helpers.dialects.scf import _for as range_
from utils import core_link_kwargs, dma_bd_compat, mlir_context, tile_with_location, lock_acquire, lock_release

# Core data memory, identical on both tiles of a pair (bytes; the stack is the first 2 KB, ~1.6 KB used).
# The memory is 4 logical banks of 16 KB (pairs of interleaved 8 KB single-port banks, round-robin arbitration
# per bank). The w stream of the MAC loop is the critical path, so w (and the second table) takes the top of
# banks 2 / 3 alone, while x, qw, the RTPs and the stack share bank 0; y_acc (read and written once per 128
# MMULs) fills the space between.
TAB_A_ADDR = 2048        # dequant tables of one group, bf16 [8][64] = 1 KB
X0_ADDR = 3072           # one m8 x 256 k chunk of bfp16 tiles = 2304 B
K_DIV_K_ADDR = 5376      # RTPs, written by the host sequence
RTP_ACT_ADDR = 5440      # -> 5504
QW_ADDR = 5504           # one Q4_K block = 4736 B -> 10240
X1_ADDR = 10240          # -> 12544
Y_ACC_ADDR = 12544       # bf16 [m8 16][n8 16][64] = 32 KB -> 45312
W_ADDR = 45312           # 4 half regions [kt 16][n8 4] of bfp16 tiles = 18432 B -> 63744
TAB_B_ADDR = 63744       # the other table of the ping-pong pair -> 64768
HX_ADDR = 64768          # SHARE: act 6 conv history hand-over (hU / hL), addressed by the kernel -> 65536
# SHARE: split y_acc into two 16 KB halves so x_0 (BG0), x_1 (BG1), qw (BG2), and w (89% BG3) live in
# separate 16 KB bank-groups with zero bank-group contention between active x read, next x DMA, qw DMA, and w read.
S_TAB_A_ADDR = 2048      # 1 KB -> 3072 (BG0)
S_X0_ADDR = 3072         # 2304 B -> 5376 (BG0)
# K_DIV_K_ADDR = 5376, RTP_ACT_ADDR = 5440 -> 5504 (BG0, unchanged host RTP addresses)
S_Y0_ADDR = 5504         # 16 KB -> 21888 (BG0 + BG1)
S_X1_ADDR = 21888        # 2304 B -> 24192 (BG1)
S_Y1_ADDR = 24192        # 16 KB -> 40576 (BG1 + BG2)
S_QW_ADDR = 40576        # 4736 B (Q4_K -> 45312) or 5120 B (Q4_0 -> 45696) (BG2)
S_TAB_B_ADDR = 45312     # 1 KB -> 46336 (BG2)
S_TAB_B_Q4_0_ADDR = 45696  # 1 KB -> 46720 (BG2, leaves 384 B before S_W_ADDR)
S_HX_ADDR = 46336        # 768 B -> 47104 (BG2, CV_HX = -768 from S_W_ADDR)
S_W_ADDR = 47104         # 18432 B -> 65536 (BG2 2 KB + BG3 16 KB)
# VISION: no qw / dequant tables, bf16 x chunks (4 KB); the RTPs stay where the text build has them
V_BTAB_ADDR = 2048       # the biases in the y_acc lane order, bf16 [16][64] = 2 KB -> 4096
V_X0_ADDR = 5504         # one m8 x 256 k chunk of bf16 = 4096 B -> 9600
V_X1_ADDR = 9600         # -> 13696
V_Y_ACC_ADDR = 13696     # -> 46464
V_W_ADDR = 46464         # 4 half regions + the 128 biases = 18688 B -> 65152
STACK_SIZE = 2048


def _pin_rtp(mctx, row, col, kdiv, act):
    i32 = IntegerType.get_signless(32)
    for name, address in (("K_div_k", kdiv), ("rtp_act", act)):
        mctx.buffers[f"{name}_{row}_{col}"].owner.attributes["address"] = IntegerAttr.get(i32, address)


def _pinned_buffers(mctx, ct, row, col):
    def pinned(ty, name, address):
        return aie.buffer(tile = ct, datatype = ty, name = f"{name}_{row}_{col}", address = address)
    if mctx.vision:
        y_acc = pinned(mctx.y_acc_ty, "y_acc", V_Y_ACC_ADDR)
        w = pinned(mctx.w_ty, "w", V_W_ADDR)
        x_0 = pinned(mctx.x_ty, "x_0", V_X0_ADDR)
        x_1 = pinned(mctx.x_ty, "x_1", V_X1_ADDR)
        btab = pinned(mctx.btab_ty, "btab", V_BTAB_ADDR)
        _pin_rtp(mctx, row, col, K_DIV_K_ADDR, RTP_ACT_ADDR)
        return y_acc, w, x_0, x_1, btab, None, None
    if mctx.share:
        y_acc0 = pinned(mctx.y_acc_half_ty, "y_acc0", S_Y0_ADDR)
        y_acc1 = pinned(mctx.y_acc_half_ty, "y_acc1", S_Y1_ADDR)
        w = pinned(mctx.w_ty, "w", S_W_ADDR)
        x_0 = pinned(mctx.x_ty, "x_0", S_X0_ADDR)
        x_1 = pinned(mctx.x_ty, "x_1", S_X1_ADDR)
        qw = pinned(mctx.qw_ty, "qw", S_QW_ADDR)
        tab_a = pinned(mctx.tab_ty, "tab_a", S_TAB_A_ADDR)
        tab_b = pinned(mctx.tab_ty, "tab_b", S_TAB_B_Q4_0_ADDR if mctx.q4_0 else S_TAB_B_ADDR)
        _pin_rtp(mctx, row, col, K_DIV_K_ADDR, RTP_ACT_ADDR)
        return (y_acc0, y_acc1), w, x_0, x_1, qw, tab_a, tab_b
    y_acc = pinned(mctx.y_acc_ty, "y_acc", Y_ACC_ADDR)
    w = pinned(mctx.w_ty, "w", W_ADDR)
    x_0 = pinned(mctx.x_ty, "x_0", X0_ADDR)
    x_1 = pinned(mctx.x_ty, "x_1", X1_ADDR)
    qw = pinned(mctx.qw_ty, "qw", QW_ADDR)
    tab_a = pinned(mctx.tab_ty, "tab_a", TAB_A_ADDR)
    tab_b = pinned(mctx.tab_ty, "tab_b", TAB_B_ADDR)
    _pin_rtp(mctx, row, col, K_DIV_K_ADDR, RTP_ACT_ADDR)
    return y_acc, w, x_0, x_1, qw, tab_a, tab_b


def _core_locks(ct, vision):
    return dict(
        x_prod = aie.lock(ct, lock_id = 0, init = 2),
        x_cons = aie.lock(ct, lock_id = 1, init = 0),
        # one Q4_K block, consumed by both cores of the pair (one credit each); vision: this core's k half of
        # the slice's weights, released by this core once both cores have read it
        qw_prod = aie.lock(ct, lock_id = 2, init = 1 if vision else 2),
        qw_cons = aie.lock(ct, lock_id = 3, init = 0),
        # the 4 output chunks of y_acc (4 m8 groups each)
        y_prod = aie.lock(ct, lock_id = 4, init = 4),
        y_cons = aie.lock(ct, lock_id = 5, init = 0),
        # pair barrier, released by the neighbour core
        sync = aie.lock(ct, lock_id = 6, init = 0),
    )


def _core_dma(ct, locks, y_acc, x_0, x_1, qw, mctx, x_credits = 1, qw_credits = None, y_acc1 = None):
    x_len = mctx.x_chunk_bytes
    y_chunk = mctx.y_chunk
    x1_prod = locks.get("x1_prod", locks["x_prod"])
    x1_cons = locks.get("x1_cons", locks["x_cons"])

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest = block[1], chain = block[3])

        with block[1]:
            lock_acquire(locks["x_prod"], x_credits)
            dma_bd_compat(x_0, offset = 0, len = x_len)
            lock_release(locks["x_cons"], x_credits)
            aie.next_bd(block[2])

        with block[2]:
            lock_acquire(x1_prod, x_credits)
            dma_bd_compat(x_1, offset = 0, len = x_len)
            lock_release(x1_cons, x_credits)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1, dest = block[4], chain = block[5])

        with block[4]:
            credits = qw_credits if qw_credits is not None else (1 if mctx.vision else 2)
            lock_acquire(locks["qw_prod"], credits)
            dma_bd_compat(qw, offset = 0, len = mctx.w_bytes if mctx.vision else mctx.qw_block_bytes)
            lock_release(locks["qw_cons"], credits)
            aie.next_bd(block[11] if mctx.q8_0 else block[4])

        if mctx.q8_0:
            with block[11]:
                lock_acquire(locks["qw_prod"], qw_credits)
                dma_bd_compat(qw, offset = 0, len = mctx.qw_tail_bytes)
                lock_release(locks["qw_cons"], qw_credits)
                aie.next_bd(block[4])

        with block[5]:
            aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest = block[6], chain = block[10])

        if getattr(mctx, "q4_0_glu", False):
            # Disjoint core BD 10 (mm uses 0..6) so cold_mm / attn_then_mm pre-load both and mm <-> mm_glu writes ZERO BDs!
            with block[6]:
                lock_acquire(locks["y_cons"], 1)
                dma_bd_compat(y_acc, offset = 0, len = y_chunk, bd_id = 10)
                lock_release(locks["y_prod"], 1)
                aie.next_bd(block[6])
            for c in range(1, 4):
                with block[6 + c]:
                    aie.EndOp()
        else:
            for c in range(4):
                with block[6 + c]:
                    lock_acquire(locks["y_cons"], 1)
                    if y_acc1 is not None:
                        dma_bd_compat(y_acc if c < 2 else y_acc1, offset = (c % 2) * y_chunk, len = y_chunk)
                    else:
                        dma_bd_compat(y_acc, offset = c * y_chunk, len = y_chunk)
                    lock_release(locks["y_prod"], 1)
                    aie.next_bd(block[6 + (c + 1) % 4])

        with block[10]:
            aie.EndOp()


def dequant_mm_tile(tile_e: tile_with_location, tile_o: tile_with_location, mctx: mlir_context):
    """One row pair of a column: the even tile (below) and the odd tile (above) each hold their own y_acc,
    x chunks and RTPs, one qw block buffer (even: blocks 0 / 2, odd: blocks 1 / 3 of a k slice) and their
    own k half of the dequantised weights; both cores read both qw buffers and both w regions."""
    ct_e, row_e, col_e = tile_e.tile, tile_e.row, tile_e.col
    ct_o, row_o, col_o = tile_o.tile, tile_o.row, tile_o.col

    y_acc_e, w_e, x0_e, x1_e, qw_e, ta_e, tb_e = _pinned_buffers(mctx, ct_e, row_e, col_e)
    y_acc_o, w_o, x0_o, x1_o, qw_o, ta_o, tb_o = _pinned_buffers(mctx, ct_o, row_o, col_o)
    kdiv_e = mctx.buffers[f"K_div_k_{row_e}_{col_e}"]
    act_e = mctx.buffers[f"rtp_act_{row_e}_{col_e}"]
    kdiv_o = mctx.buffers[f"K_div_k_{row_o}_{col_o}"]
    act_o = mctx.buffers[f"rtp_act_{row_o}_{col_o}"]

    locks_e = _core_locks(ct_e, mctx.vision)
    locks_o = _core_locks(ct_o, mctx.vision)

    if mctx.vision:
        # y_acc, x chunks, btab = qw slot; the tile DMA writes the weights into w (the qw slot of _core_dma)
        @aie.core(ct_e, stack_size = STACK_SIZE, **core_link_kwargs("dequant_mm_e.o"))
        def core_body():
            for _ in range_(0xFFFFFFFF):
                mctx.dequant_mm_e(y_acc_e, x0_e, x1_e, qw_e, w_e, w_o, kdiv_e, act_e)

        _core_dma(ct_e, locks_e, y_acc_e, x0_e, x1_e, w_e, mctx)

        @aie.core(ct_o, stack_size = STACK_SIZE, **core_link_kwargs("dequant_mm_o.o"))
        def core_body():
            for _ in range_(0xFFFFFFFF):
                mctx.dequant_mm_o(y_acc_o, x0_o, x1_o, qw_o, w_e, w_o, kdiv_o, act_o)

        _core_dma(ct_o, locks_o, y_acc_o, x0_o, x1_o, w_o, mctx)
        return

    @aie.core(ct_e, stack_size = STACK_SIZE, **core_link_kwargs("dequant_mm_e.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            mctx.dequant_mm_e(y_acc_e, x0_e, x1_e, qw_e, qw_o, w_e, w_o, kdiv_e, act_e, ta_e, tb_e)

    _core_dma(ct_e, locks_e, y_acc_e, x0_e, x1_e, qw_e, mctx)

    @aie.core(ct_o, stack_size = STACK_SIZE, **core_link_kwargs("dequant_mm_o.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            mctx.dequant_mm_o(y_acc_o, x0_o, x1_o, qw_e, qw_o, w_e, w_o, kdiv_o, act_o, ta_o, tb_o)

    _core_dma(ct_o, locks_o, y_acc_o, x0_o, x1_o, qw_o, mctx)


def _share_core(tile, r, func, args):
    @aie.core(tile, stack_size = STACK_SIZE, **core_link_kwargs(f"dequant_mm_r{r}.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            func(*args)


def dequant_mm_share_col(tiles, mctx: mlir_context):
    """SHARE: the 4 cores of a column (kernel/dequant_mm_share.h). Core row r reads the w copy of tile
    READ[r], dequantises into the copies of tiles DST[r], shares its x chunks with tile PARTNER[r]; rows 3 / 4
    also hold a qw credit of each other's tile."""
    READ = (0, 2, 1, 3)
    # Local-first: every core dequantises into its own tile's w copy (zero DM bank conflicts), then copies to partner.
    DST = ((0, 1), (1, 0), (2, 3), (3, 2))
    PARTNER = (1, 0, 3, 2)
    QW_OTHER = (0, 2, 1, 3)
    bufs = [_pinned_buffers(mctx, t.tile, t.row, t.col) for t in tiles]   # (y_acc0, y_acc1), w, x_0, x_1, qw, tab_a, tab_b
    if not mctx.q4_0 and not mctx.q8_0:
        for t in tiles:
            aie.buffer(tile = t.tile, datatype = mctx.hx_ty, name = f"hx_{t.row}_{t.col}", address = S_HX_ADDR)
    for r, t in enumerate(tiles):
        qw_credits = 2 if r in (1, 2) else 1
        locks = dict(
            # separate ping (x_0: locks 0/1) and pong (x_1: locks 9/10) lock pairs; each core acquires its own x_cons
            # and syncs with its partner via sync (lock 6) before releasing the previous buffer's x_prod
            x_prod = aie.lock(t.tile, lock_id = 0, init = 1),
            x_cons = aie.lock(t.tile, lock_id = 1, init = 0),
            qw_prod = aie.lock(t.tile, lock_id = 2, init = qw_credits),
            qw_cons = aie.lock(t.tile, lock_id = 3, init = 0),
            y_prod = aie.lock(t.tile, lock_id = 4, init = 1 if getattr(mctx, "q4_0_glu", False) else 4),
            y_cons = aie.lock(t.tile, lock_id = 5, init = 0),
            sync = aie.lock(t.tile, lock_id = 6, init = 0),
            bar = aie.lock(t.tile, lock_id = 7, init = 0),
            barx = aie.lock(t.tile, lock_id = 8, init = 0),
            x1_prod = aie.lock(t.tile, lock_id = 9, init = 1),
            x1_cons = aie.lock(t.tile, lock_id = 10, init = 0),
        )
        (y_acc0, y_acc1), w, x_0, x_1, qw, tab_a, tab_b = bufs[r]
        p = bufs[PARTNER[r]]
        args = (y_acc0, y_acc1, x_0, x_1, p[2], p[3], qw, bufs[QW_OTHER[r]][4], bufs[READ[r]][1],
                bufs[DST[r][0]][1], bufs[DST[r][1]][1],
                mctx.buffers[f"K_div_k_{t.row}_{t.col}"], mctx.buffers[f"rtp_act_{t.row}_{t.col}"], tab_a, tab_b)
        _share_core(t.tile, r, getattr(mctx, f"dequant_mm_r{r}"), args)
        _core_dma(t.tile, locks, y_acc0, x_0, x_1, qw, mctx, x_credits = 1, qw_credits = qw_credits, y_acc1 = y_acc1)


def dequant_mm_memtile(tile: tile_with_location, mctx: mlir_context, has_x: bool):
    """Column j: the weights of n 128 j .. 128 j + 127 for both row pairs, the y join of 4 cores of one
    core row (512 n), and on even columns the x of one core row (broadcast to its 8 cores)."""
    mt, mt_row, mt_col = tile.tile, tile.row, tile.col
    m_core = mctx.m_core
    n_core = mctx.n_core
    y_mem_n = 4 * n_core
    qw_slice = mctx.qw_slice_words
    qw_block = qw_slice // 4

    y_buffers = [aie.buffer(tile = mt, datatype = mctx.y_mem_ty, name = f"y_{b}_{mt_row}_{mt_col}") for b in range(2)]
    qw_buffers = [aie.buffer(tile = mt, datatype = mctx.qw_mem_ty, name = f"qw_{b}_{mt_row}_{mt_col}") for b in range(2)]
    if has_x:
        x_buffers = [aie.buffer(tile = mt, datatype = mctx.x_mem_ty, name = f"x_{b}_{mt_row}_{mt_col}") for b in range(2)]
        x_prod_lock = aie.lock(mt, lock_id = 0, init = 2)
        x_cons_lock = aie.lock(mt, lock_id = 1, init = 0)

    # y join: each core's S2MM channel takes one of the 4 producer credits of a buffer and adds one consumer
    # credit; the output DMA waits for all 4 and gives the 4 back
    y_prod = [aie.lock(mt, lock_id = 5, init = 4), aie.lock(mt, lock_id = 6, init = 4)]
    y_cons = [aie.lock(mt, lock_id = 7, init = 0), aie.lock(mt, lock_id = 8, init = 0)]
    # one k slice of the column's 4 Q4_K blocks; the even and the odd core rows each take one credit
    # (SHARE: each of the 4 core rows one block)
    qw_readers = 4 if mctx.share else 2
    qw_prod = [aie.lock(mt, lock_id = 10, init = qw_readers), aie.lock(mt, lock_id = 12, init = qw_readers)]
    qw_cons = [aie.lock(mt, lock_id = 11, init = 0), aie.lock(mt, lock_id = 13, init = 0)]

    # every channel runs a ping/pong pair of BDs: 3 blocks per channel (start, ping, pong), then EndOp
    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        nb = 0

        def ping_pong(channel_dir, channel_index, bodies):
            nonlocal nb
            start = nb
            aie.dma_start(channel_dir = channel_dir, channel_index = channel_index, dest = block[start + 1], chain = block[start + 3])
            for b in range(2):
                with block[start + 1 + b]:
                    bodies[b]()
                    aie.next_bd(block[start + 1 + (b + 1) % 2])
            nb = start + 3
            return block[nb]

        channels = []
        if has_x:
            def x_in(b):
                def f():
                    lock_acquire(x_prod_lock, 1)
                    dma_bd_compat(x_buffers[b], offset = 0, len = mctx.x_slice_words)
                    lock_release(x_cons_lock, 1)
                return f

            # VISION (x in bf16): a buffer holds 16 m8 groups x [r 8][k 256] bf16 (128 words a row); each chunk
            # goes out as [kt 32][r 8][k 8]
            def x_out(b):
                def f():
                    lock_acquire(x_cons_lock, 1)
                    if mctx.x_bf16:
                        dma_bd_compat(x_buffers[b], offset = 0, len = mctx.x_slice_words,
                                      dimensions = [(m_core // 8, 8 * 128), (32, 4), (8, 128), (4, 1)])
                    elif mctx.share:
                        # Way 1: each MemTile holds all 32 m8 groups of one k half (16 kt); send 16 m-pairs
                        # [pair 16][kt 16][m2 2][18 words] so each 2304 B core chunk feeds a 2m x 2n MAC.
                        dma_bd_compat(x_buffers[b], offset = 0, len = mctx.x_slice_words,
                                      dimensions = [(16, 2 * 16 * 18), (16, 18), (2, 16 * 18), (18, 1)])
                    else:
                        dma_bd_compat(x_buffers[b], offset = 0, len = mctx.x_slice_words)
                    lock_release(x_prod_lock, 1)
                return f
            channels.append((aie.DMAChannelDir.S2MM, 0, [x_in(0), x_in(1)]))
            channels.append((aie.DMAChannelDir.MM2S, 0, [x_out(0), x_out(1)]))

        # SHARE: 256 m x 256 n, core c = 2 jj + h (column jj of the pair, n half h of the column) has
        # 256 m x 64 n at n 128 jj + 64 h
        if getattr(mctx, "q4_0_glu", False):
            ym, yn, cm, cn = 72, 256, 72, 64
            y_off = lambda c: 128 * (c // 2) + 64 * (c % 2)
        elif mctx.share:
            ym, yn, cm, cn = 256, 256, 256, 64
            y_off = lambda c: 128 * (c // 2) + 64 * (c % 2)
        else:
            ym, yn, cm, cn = m_core, y_mem_n, m_core, n_core
            y_off = lambda c: c * n_core

        glu_bd = getattr(mctx, "q4_0_glu", False)
        # Disjoint memtile y BD IDs for mm_glu (even ch 2,4 -> 18..21; odd ch 1,3,y_out -> 40..45)
        glu_yin_bd = [(40, 41), (18, 19), (42, 43), (20, 21)]
        glu_yout_bd = (44, 45)

        def y_in(c, b):
            def f():
                lock_acquire(y_prod[b], 1)
                dma_bd_compat(y_buffers[b], offset = y_off(c), len = cm * cn,
                              dimensions = [(cm // 8, 8 * yn), (cn // 8, 8), (8, yn), (8, 1)],
                              bd_id = glu_yin_bd[c][b] if glu_bd else None)
                lock_release(y_cons[b], 1)
            return f

        def y_out(b):
            def f():
                lock_acquire(y_cons[b], 4)
                dma_bd_compat(y_buffers[b], offset = 0, len = ym * yn,
                              bd_id = glu_yout_bd[b] if glu_bd else None)
                lock_release(y_prod[b], 4)
            return f

        for c in range(4):
            channels.append((aie.DMAChannelDir.S2MM, 1 + c, [y_in(c, 0), y_in(c, 1)]))
        channels.append((aie.DMAChannelDir.MM2S, 1, [y_out(0), y_out(1)]))

        def qw_in(b):
            def f():
                lock_acquire(qw_prod[b], qw_readers)
                dma_bd_compat(qw_buffers[b], offset = 0, len = qw_slice)
                lock_release(qw_cons[b], qw_readers)
            return f

        # SHARE: block s to core row s (SHARE_Q8_0: qw_block = 2 x 1184 = 2368 words, 8 x 296 <= 512)
        def qw_slot(s, b):
            def f():
                lock_acquire(qw_cons[b], 1)
                if mctx.q8_0:    # 2176 words, one contiguous block
                    dma_bd_compat(qw_buffers[b], offset = s * qw_block, len = qw_block)
                else:
                    dma_bd_compat(qw_buffers[b], offset = s * qw_block, len = qw_block,
                                  dimensions = [(4, qw_block // 4), (qw_block // 4, 1)])
                lock_release(qw_prod[b], 1)
            return f

        # blocks of parity p (0, 2 or 1, 3) to the even or the odd core rows; dimension sizes
        # stop at 512 in this toolchain, so a block (1184 words) goes as 4 x 296
        # vision: k half p (w + bias, contiguous) to the even or the odd core rows
        def qw_out(p, b):
            def f():
                lock_acquire(qw_cons[b], 1)
                if mctx.vision:
                    dma_bd_compat(qw_buffers[b], offset = p * (qw_slice // 2), len = qw_slice // 2)
                else:
                    dma_bd_compat(qw_buffers[b], offset = p * qw_block, len = 2 * qw_block,
                                  dimensions = [(2, 2 * qw_block), (4, qw_block // 4), (qw_block // 4, 1)])
                lock_release(qw_prod[b], 1)
            return f

        channels.append((aie.DMAChannelDir.S2MM, 5, [qw_in(0), qw_in(1)]))
        if mctx.share:
            for s in range(4):
                channels.append((aie.DMAChannelDir.MM2S, 2 + s, [qw_slot(s, 0), qw_slot(s, 1)]))
        else:
            channels.append((aie.DMAChannelDir.MM2S, 2, [qw_out(0, 0), qw_out(0, 1)]))
            channels.append((aie.DMAChannelDir.MM2S, 3, [qw_out(1, 0), qw_out(1, 1)]))

        for i, (d, ch, bodies) in enumerate(channels):
            if i == 0:
                nxt = ping_pong(d, ch, bodies)
            else:
                with nxt:
                    nxt = ping_pong(d, ch, bodies)
        with nxt:
            aie.EndOp()
