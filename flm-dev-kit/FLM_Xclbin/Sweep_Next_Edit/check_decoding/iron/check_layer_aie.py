# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import generate_tile_map, mlir_context, connect_dma, lock_acquire, lock_release
from q4k_mm import _build_dma_chains

MODEL = os.environ.get('CL_MODEL', 'SWEEP_NEXT_EDIT_1_5B')
ROWS = int(os.environ.get('CL_ROWS', '9'))
ATTN = os.environ.get('CL_ATTN', '0') == '1'

DIMS = {
    'SWEEP_NEXT_EDIT_1_5B': dict(D=1536, DQ=1536, DK=512, DH=128, FFN=9216, KVH=4),
    'SWEEP_NEXT_EDIT_0_5B': dict(D=1024, DQ=1024, DK=256, DH=64, FFN=5120, KVH=4),
}[MODEL]
D, DQ, DK, DH, FFN, KVH = (DIMS[k] for k in ('D', 'DQ', 'DK', 'DH', 'FFN', 'KVH'))
DV = DK
QP = KVH * 8 * DH
RW = DK + DV + DQ + DH + DK
GLU_SLICE = 1024

RB = 32
CB = 256
W_BLOCK = RB * CB * 17 // 16 // 2

PROJ_COLS = [0, 1, 6, 7]
X_MT_COL = 2


def bf16_ty(n):
    return np.ndarray[(n,), np.dtype[bfloat16]]


def core_tile(tile, func, args, stack, link_with, chains, locks):
    ct = tile.tile
    lk = {name: aie.lock(ct, lock_id = i, init = init) for i, (name, init) in enumerate(locks)}

    @aie.core(ct, link_with = link_with, stack_size = stack)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            func(*args)

    @aie.mem(ct)
    def mem_body(block):
        _build_dma_chains(block, chains(lk))


def proj_core(tile, mctx):
    ct = tile.tile
    n = f"{tile.row}_{tile.col}"
    x = [aie.buffer(ct, bf16_ty(ROWS * CB), name = f"px{i}_{n}") for i in range(2)]
    w = [aie.buffer(ct, bf16_ty(W_BLOCK), name = f"pw{i}_{n}") for i in range(2)]
    y = [aie.buffer(ct, bf16_ty(ROWS * RB), name = f"py{i}_{n}") for i in range(2)]
    mode = aie.buffer(ct, np.ndarray[(8,), np.dtype[np.int32]], name = f"RTP_P_cl_proj_{n}")
    S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
    core_tile(tile, mctx.cl_proj, [y[0], y[1], w[0], w[1], x[0], x[1], mode], 2048, "cl_proj.o",
              lambda lk: [
                  (S2MM, 0, [(b, 0, None, lk['x_prod'], lk['x_cons']) for b in x]),
                  (S2MM, 1, [(b, 0, None, lk['w_prod'], lk['w_cons']) for b in w]),
                  (MM2S, 0, [(b, 0, None, lk['y_cons'], lk['y_prod']) for b in y]),
              ],
              [('x_prod', 2), ('x_cons', 0), ('w_prod', 2), ('w_cons', 0), ('y_prod', 2), ('y_cons', 0)])


def proj_memtile(tile):
    mt = tile.tile
    n = f"{tile.row}_{tile.col}"
    wa = [aie.buffer(mt, bf16_ty(2 * W_BLOCK), name = f"wa{i}_{n}") for i in range(2)]
    wb = [aie.buffer(mt, bf16_ty(2 * W_BLOCK), name = f"wb{i}_{n}") for i in range(2)]
    Y = ROWS * RB
    yb = [aie.buffer(mt, bf16_ty(4 * Y), name = f"my{i}_{n}") for i in range(2)]
    wa_prod = aie.lock(mt, lock_id = 0, init = 2)
    wa_c0 = aie.lock(mt, lock_id = 1, init = 0)
    wa_c1 = aie.lock(mt, lock_id = 2, init = 0)
    wb_prod = aie.lock(mt, lock_id = 3, init = 2)
    wb_c0 = aie.lock(mt, lock_id = 4, init = 0)
    wb_c1 = aie.lock(mt, lock_id = 5, init = 0)
    y0 = aie.lock(mt, lock_id = 6, init = 2)
    y1 = aie.lock(mt, lock_id = 7, init = 0)
    y2 = aie.lock(mt, lock_id = 8, init = 0)
    y3 = aie.lock(mt, lock_id = 9, init = 0)
    yc = aie.lock(mt, lock_id = 10, init = 0)
    S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
    chains = [
        (S2MM, 0, [(b, 0, None, wa_prod, wa_c0) for b in wa]),
        (MM2S, 1, [(b, 0, W_BLOCK, wa_c0, wa_c1) for b in wa]),
        (MM2S, 2, [(b, W_BLOCK, W_BLOCK, wa_c1, wa_prod) for b in wa]),
        (S2MM, 1, [(b, 0, None, wb_prod, wb_c0) for b in wb]),
        (MM2S, 3, [(b, 0, W_BLOCK, wb_c0, wb_c1) for b in wb]),
        (MM2S, 4, [(b, W_BLOCK, W_BLOCK, wb_c1, wb_prod) for b in wb]),
        (S2MM, 2, [(b, 0, Y, y0, y1) for b in yb]),
        (S2MM, 3, [(b, Y, Y, y1, y2) for b in yb]),
        (S2MM, 4, [(b, 2 * Y, Y, y2, y3) for b in yb]),
        (S2MM, 5, [(b, 3 * Y, Y, y3, yc) for b in yb]),
        (MM2S, 5, [(b, 0, None, yc, y0) for b in yb]),
    ]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        _build_dma_chains(block, chains)


def x_memtile(tile):
    mt = tile.tile
    xs = [aie.buffer(mt, bf16_ty(ROWS * CB), name = f"xs{i}") for i in range(2)]
    x_prod = aie.lock(mt, lock_id = 0, init = 2)
    x_cons = aie.lock(mt, lock_id = 1, init = 0)
    S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
    chains = [
        (S2MM, 0, [(b, 0, None, x_prod, x_cons) for b in xs]),
        (MM2S, 0, [(b, 0, None, x_cons, x_prod) for b in xs]),
    ]

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        _build_dma_chains(block, chains)


def weights_then_rows(w, rows, out_chains):
    """Input ring of one dispatch: the weight buffer once, then ROWS rows in the two row buffers."""
    S2MM = aie.DMAChannelDir.S2MM

    def chains(lk):
        ring = [(w, 0, None, lk['w_prod'], lk['w_cons'])]
        for t in range(ROWS):
            ring.append((rows[t % 2], 0, None, lk['r_prod'], lk['r_cons']))
        return [(S2MM, 0, ring)] + out_chains(lk)
    return chains


def two_buf_out(ch, bufs, prod, cons):
    MM2S = aie.DMAChannelDir.MM2S
    return (MM2S, ch, [(b, 0, None, cons, prod) for b in bufs])


def chains_nd(block, chains):
    """Like q4k_mm._build_dma_chains, with a dims list per bd: (buffer, offset, length, acquire, release, dims)."""
    starts = [0]
    bd_ids = []
    next_id = 1
    for _, _, bds in chains:
        bd_ids.append(list(range(next_id, next_id + len(bds))))
        next_id += len(bds)
        starts.append(next_id)
        next_id += 1
    end_id = starts.pop()
    for ci, (direction, channel, bds) in enumerate(chains):
        nxt = block[starts[ci + 1]] if ci + 1 < len(chains) else block[end_id]
        if ci == 0:
            aie.dma_start(channel_dir = direction, channel_index = channel, dest = block[bd_ids[ci][0]], chain = nxt)
        else:
            with block[starts[ci]]:
                aie.dma_start(channel_dir = direction, channel_index = channel, dest = block[bd_ids[ci][0]], chain = nxt)
        for bi, (buf, offset, length, acq, rel, dims) in enumerate(bds):
            with block[bd_ids[ci][bi]]:
                lock_acquire(acq, 1)
                if length is None:
                    aie.dma_bd(buf)
                elif dims is None:
                    aie.dma_bd(buf, offset = offset, len = length)
                else:
                    aie.dma_bd(buf, offset = offset, len = length, dimensions = dims)
                lock_release(rel, 1)
                aie.next_bd(block[bd_ids[ci][(bi + 1) % len(bds)]])
    with block[end_id]:
        aie.EndOp()


# attention: one (qk, kv) core pair per KV head; kv sits right above qk (the qk core writes S into kv's memory)
ATT_PAIRS = [((1, 2), (2, 2)), ((1, 3), (2, 3)), ((2, 4), (3, 4)), ((1, 5), (2, 5))]
ATT_HPC = DQ // DH // KVH
ATT_LANES = ROWS * ATT_HPC
ATT_GROUPS = (ATT_LANES + 7) // 8
ATT_S = ATT_GROUPS * 8 * 16 + ATT_GROUPS * 8 * 2 + 16
if int(os.environ.get('CL_ATTN_QKB', '0')) >= 4:
    ATT_LANES_PADDED = (ATT_GROUPS * 8 + 15) // 16 * 16
    ATT_S += ATT_LANES_PADDED * 32 + ATT_LANES_PADDED * 4
ATT_NB = int(os.environ.get('CL_ATT_NB', '2'))
ATT_KV_STACK = 6144
ATT_DEDUP = os.environ.get('CL_ATT_DEDUP', '0') == '1'
ATT_SRC = 2 if ATT_DEDUP else KVH
KV_ROW = ATT_SRC * DH
# KV_SPLIT: no BD stride spans the cache's regions (any MAX_L). K/V rows go to the cache through MT3, which reorders
# them per region (4 linear shim BDs); attention reads region 0 and region 1 as two linear streams into two rings
# (region 0 = KV heads 0-1 -> CUs 0-1, region 1 = heads 2-3 -> CUs 2-3). Region 1 comes in on the shim channels of the
# RoPE and GLU inputs, which are idle during attention, as packet flows.
KV_SPLIT = os.environ.get('CL_KV_SPLIT', '0') == '1'
assert not (KV_SPLIT and ATT_DEDUP)
HT = DK // 2
PKT_ROPE, PKT_K1, PKT_GLU, PKT_V1 = 1, 2, 3, 4


def attention(IT, MT, CT, mctx, rope_tile):
    S2MM, MM2S = aie.DMAChannelDir.S2MM, aie.DMAChannelDir.MM2S
    vQ = bf16_ty(ROWS * ATT_HPC * DH)
    vK = bf16_ty(16 * DH)
    vS = bf16_ty(ATT_S)
    vL = np.ndarray[(8,), np.dtype[np.int32]]
    vQP = bf16_ty(ATT_GROUPS * 8 * DH)
    vY = np.ndarray[(ATT_GROUPS * 8 * DH,), np.dtype[np.float32]]
    vYB = bf16_ty(8 * DH)
    mctx.func("cl_attn_qk", [vQ, vK, vK, vS, vS, vL, vQP])
    vW = bf16_ty(4 * 8 * DH)
    mctx.func("cl_attn_kv", [vS, vS, vK, vK, vQ, vY, vYB, vK, vW])

    # K memtile (MT3): key rows [K heads 0..3] in, per-CU [DH/8][16 keys][8] out (decode's k_order)
    # V memtile (MT4): same rows of V, per-CU [2 halves][DH/8][8 keys][8] out (decode's v_order)
    def kv_memtile(t, name, order):
        bufs = [aie.buffer(t.tile, bf16_ty(16 * KV_ROW), name = f"{name}{i}") for i in range(ATT_NB)]
        prod = aie.lock(t.tile, lock_id = 0, init = ATT_NB)
        cons = [aie.lock(t.tile, lock_id = 1 + h, init = 0) for h in range(ATT_SRC)]
        chains = [(S2MM, 0, [(b, 0, None, prod, cons[0], None) for b in bufs])]
        for h in range(ATT_SRC):
            rel = cons[h + 1] if h + 1 < ATT_SRC else prod
            chains.append((MM2S, h, [(b, h * DH, 16 * DH, cons[h], rel, order) for b in bufs]))

        @aie.memtile_dma(t.tile)
        def body(block):
            chains_nd(block, chains)

    # KV_SPLIT: two rings of [16 keys][HT] per memtile, one per cache region; CU h reads head h % 2 of ring h // 2
    def kv_memtile_split(t, name, order, extra):
        chains = []
        lock_id = 0
        for r in range(2):
            bufs = [aie.buffer(t.tile, bf16_ty(16 * HT), name = f"{name}{r}_{i}") for i in range(ATT_NB)]
            prod = aie.lock(t.tile, lock_id = lock_id, init = ATT_NB)
            cons = [aie.lock(t.tile, lock_id = lock_id + 1 + j, init = 0) for j in range(2)]
            lock_id += 3
            chains.append((S2MM, r, [(b, 0, None, prod, cons[0], None) for b in bufs]))
            for j in range(2):
                rel = cons[1] if j == 0 else prod
                chains.append((MM2S, 2 * r + j, [(b, j * DH, 16 * DH, cons[j], rel, order) for b in bufs]))
        chains += extra(lock_id)

        @aie.memtile_dma(t.tile)
        def body(block):
            chains_nd(block, chains)

    if KV_SPLIT:
        # MT3 also takes the RoPE core's [k01 | k23 | v01 | v23] rows and sends them out region by region
        def kv_write(lock_id):
            kvw = aie.buffer(MT[3].tile, bf16_ty(ROWS * 4 * HT), name = "kvw")
            kw_prod = aie.lock(MT[3].tile, lock_id = lock_id, init = 1)
            kw_cons = aie.lock(MT[3].tile, lock_id = lock_id + 1, init = 0)
            return [(S2MM, 2, [(kvw, 0, None, kw_prod, kw_cons, None)]),
                    (MM2S, 4, [(kvw, 0, ROWS * 4 * HT, kw_cons, kw_prod, [(4, HT), (ROWS, 4 * HT), (HT, 1)])])]
        kv_memtile_split(MT[3], "kmt", [(DH // 8, 8), (16, HT), (8, 1)], kv_write)
        kv_memtile_split(MT[4], "vmt", [(2, 8 * HT), (DH // 8, 8), (8, HT), (8, 1)], lambda lock_id: [])
    else:
        kv_memtile(MT[3], "kmt", [(DH // 8, 8), (16, KV_ROW), (8, 1)])
        kv_memtile(MT[4], "vmt", [(2, 8 * KV_ROW), (DH // 8, 8), (8, KV_ROW), (8, 1)])

    # MT5: q rows from RoPE in (padded [KVH][8][DH] per row), per-CU [row][head][DH] out; the 4 outputs in, [row][DQ] out
    t5 = MT[5].tile
    qb = aie.buffer(t5, bf16_ty(ROWS * QP), name = "qmt")
    ob = aie.buffer(t5, bf16_ty(ROWS * DQ), name = "omt")
    q_prod = aie.lock(t5, lock_id = 0, init = 1)
    q_cons = [aie.lock(t5, lock_id = 1 + h, init = 0) for h in range(KVH)]
    o_part = [aie.lock(t5, lock_id = 5 + h, init = 1 if h == 0 else 0) for h in range(KVH)]
    o_full = aie.lock(t5, lock_id = 9, init = 0)
    chains = [(S2MM, 0, [(qb, 0, None, q_prod, q_cons[0], None)])]
    for h in range(KVH):
        rel = q_cons[h + 1] if h + 1 < KVH else q_prod
        chains.append((MM2S, h, [(qb, h * 8 * DH, ROWS * ATT_HPC * DH, q_cons[h], rel,
                                  [(ROWS, QP), (ATT_HPC, DH), (DH, 1)])]))
    for h in range(KVH):
        rel = o_part[h + 1] if h + 1 < KVH else o_full
        chains.append((S2MM, 1 + h, [(ob, h * ATT_HPC * DH, ROWS * ATT_HPC * DH, o_part[h], rel,
                                      [(ROWS, DQ), (ATT_HPC * DH, 1)])]))
    chains.append((MM2S, 4, [(ob, 0, None, o_full, o_part[0], None)]))

    @aie.memtile_dma(t5)
    def mt5_body(block):
        chains_nd(block, chains)

    connect_dma(IT[3], MT[3], 1, 0)
    connect_dma(IT[5], MT[4], 1, 0)
    if KV_SPLIT:
        connect_dma(IT[3], MT[3], 0, 1, pkt_id = PKT_K1)
        connect_dma(IT[5], MT[4], 0, 1, pkt_id = PKT_V1)
        connect_dma(rope_tile, MT[3], 0, 2)
        connect_dma(MT[3], IT[3], 4, 0)
    connect_dma(rope_tile, MT[5], 1, 0)
    connect_dma(MT[5], IT[5], 4, 1)

    for h, ((qr, qc), (kr, kc)) in enumerate(ATT_PAIRS):
        qt, kt = CT[qr][qc], CT[kr][kc]
        assert qc == kc and kr == qr + 1
        # kv tile: S buffers (written by the qk core below), V ping/pong, output
        s = [aie.buffer(kt.tile, vS, name = f"att_s{i}_{h}") for i in range(2)]
        v = [aie.buffer(kt.tile, vK, name = f"att_v{i}_{h}") for i in range(2)]
        o = aie.buffer(kt.tile, vQ, name = f"att_o_{h}")
        y = aie.buffer(kt.tile, vY, name = f"att_y_{h}")
        yb = aie.buffer(kt.tile, vYB, name = f"att_yb_{h}")
        vt = aie.buffer(kt.tile, vK, name = f"att_vt_{h}")
        wk = aie.buffer(kt.tile, vW, name = f"att_w_{h}")
        o_prod = aie.lock(kt.tile, lock_id = 0, init = 1)
        o_cons = aie.lock(kt.tile, lock_id = 1, init = 0)
        v_prod = aie.lock(kt.tile, lock_id = 2, init = 2)
        v_cons = aie.lock(kt.tile, lock_id = 3, init = 0)

        # qk tile: q, K ping/pong, the row-0 position (RTP), and the S locks
        q = aie.buffer(qt.tile, vQ, name = f"att_q_{h}")
        k = [aie.buffer(qt.tile, vK, name = f"att_k{i}_{h}") for i in range(2)]
        rtp = aie.buffer(qt.tile, vL, name = f"RTP_L_cl_qk_{h}")
        qp = aie.buffer(qt.tile, vQP, name = f"att_qp_{h}")
        q_prod_c = aie.lock(qt.tile, lock_id = 0, init = 1)
        q_cons_c = aie.lock(qt.tile, lock_id = 1, init = 0)
        k_prod = aie.lock(qt.tile, lock_id = 2, init = 2)
        k_cons = aie.lock(qt.tile, lock_id = 3, init = 0)
        aie.lock(qt.tile, lock_id = 4, init = 2)
        aie.lock(qt.tile, lock_id = 5, init = 0)

        @aie.core(kt.tile, link_with = "cl_attn_kv.o", stack_size = ATT_KV_STACK)
        def kv_body():
            for _ in range_(0xFFFFFFFF):
                mctx.cl_attn_kv(s[0], s[1], v[0], v[1], o, y, yb, vt, wk)

        @aie.mem(kt.tile)
        def kv_mem(block):
            _build_dma_chains(block, [
                (S2MM, 0, [(b, 0, None, v_prod, v_cons) for b in v]),
                (MM2S, 0, [(o, 0, None, o_cons, o_prod)]),
            ])

        @aie.core(qt.tile, link_with = "cl_attn_qk.o", stack_size = 2048)
        def qk_body():
            for _ in range_(0xFFFFFFFF):
                mctx.cl_attn_qk(q, k[0], k[1], s[0], s[1], rtp, qp)

        @aie.mem(qt.tile)
        def qk_mem(block):
            _build_dma_chains(block, [
                (S2MM, 0, [(q, 0, None, q_prod_c, q_cons_c)]),
                (S2MM, 1, [(b, 0, None, k_prod, k_cons) for b in k]),
            ])

        connect_dma(MT[5], qt, h, 0)
        src = h // 2 if ATT_DEDUP else h
        connect_dma(MT[3], qt, src, 1)
        connect_dma(MT[4], kt, src, 0)
        connect_dma(kt, MT[5], 0, 1 + h)


def check_layer_top():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = generate_tile_map(6, 8)
            mctx = mlir_context()

            px = bf16_ty(ROWS * CB)
            pw = bf16_ty(W_BLOCK)
            py = bf16_ty(ROWS * RB)
            mctx.func("cl_proj", [py, py, pw, pw, px, px, np.ndarray[(8,), np.dtype[np.int32]]])
            vD, v2D = bf16_ty(D), bf16_ty(2 * D)
            mctx.func("cl_rms_in", [vD, vD, vD, vD, vD])
            mctx.func("cl_rms_mid", [vD, v2D, v2D, v2D, v2D])
            mctx.func("cl_res_out", [v2D, v2D, vD, vD])
            vB, vR, vKV, vQ = bf16_ty(DQ + DV), bf16_ty(RW), bf16_ty(DK + DV), bf16_ty(QP)
            mctx.func("cl_rope", [vB, vR, vR, vKV, vKV, vQ, vQ])
            vGi, vGo = bf16_ty(GLU_SLICE), bf16_ty(GLU_SLICE // 2)
            mctx.func("cl_glu", [vGo, vGo, vGi, vGi])

            # projections: 16 cores in the decode's columns, weights per column, x from one memtile
            x_memtile(MT[X_MT_COL])
            connect_dma(IT[X_MT_COL], MT[X_MT_COL], 0, 0)
            for c in PROJ_COLS:
                proj_memtile(MT[c])
                connect_dma(IT[c], MT[c], 1, 0)
                connect_dma(IT[c], MT[c], 0, 1)
                for i in range(4):
                    proj_core(CT[i][c], mctx)
                    connect_dma(MT[X_MT_COL], CT[i][c], 0, 0)
                    connect_dma(MT[c], CT[i][c], i + 1, 1)
                    connect_dma(CT[i][c], MT[c], 0, i + 2)
                connect_dma(MT[c], IT[c], 5, 0)

            locks_in_out = [('w_prod', 1), ('w_cons', 0), ('r_prod', 2), ('r_cons', 0), ('o_prod', 2), ('o_cons', 0)]

            # RMS in: w1, then x rows -> normed rows
            t = CT[0][2]
            w = aie.buffer(t.tile, vD, name = "rin_w")
            r = [aie.buffer(t.tile, vD, name = f"rin_r{i}") for i in range(2)]
            o = [aie.buffer(t.tile, vD, name = f"rin_o{i}") for i in range(2)]
            core_tile(t, mctx.cl_rms_in, [w, r[0], r[1], o[0], o[1]], 4096, "cl_rms.o",
                      weights_then_rows(w, r, lambda lk: [two_buf_out(0, o, lk['o_prod'], lk['o_cons'])]), locks_in_out)
            connect_dma(IT[2], t, 1, 0)
            connect_dma(t, IT[2], 0, 0)

            # RoPE: bq|bv, then rows [k|v|q|cos sin|k_shift] -> [k|v] rows and padded q rows
            t = CT[0][3]
            b = aie.buffer(t.tile, vB, name = "rope_b")
            r = [aie.buffer(t.tile, vR, name = f"rope_r{i}") for i in range(2)]
            kv = [aie.buffer(t.tile, vKV, name = f"rope_kv{i}") for i in range(2)]
            q = [aie.buffer(t.tile, vQ, name = f"rope_q{i}") for i in range(2)]
            core_tile(t, mctx.cl_rope, [b, r[0], r[1], kv[0], kv[1], q[0], q[1]], 4096, "cl_rope.o",
                      weights_then_rows(b, r, lambda lk: [two_buf_out(0, kv, lk['o_prod'], lk['o_cons']),
                                                          two_buf_out(1, q, lk['q_prod'], lk['q_cons'])]),
                      locks_in_out + [('q_prod', 2), ('q_cons', 0)])
            connect_dma(IT[3], t, 0, 0, pkt_id = PKT_ROPE if (ATTN and KV_SPLIT) else -1)
            if not (ATTN and KV_SPLIT):
                connect_dma(t, IT[3], 0, 0)
            connect_dma(t, IT[3], 1, 1)
            if ATTN:
                attention(IT, MT, CT, mctx, t)

            # RMS mid: w2, then rows [o|resid] -> [normed|h1]
            t = CT[0][4]
            w = aie.buffer(t.tile, vD, name = "rmid_w")
            r = [aie.buffer(t.tile, v2D, name = f"rmid_r{i}") for i in range(2)]
            o = [aie.buffer(t.tile, v2D, name = f"rmid_o{i}") for i in range(2)]
            core_tile(t, mctx.cl_rms_mid, [w, r[0], r[1], o[0], o[1]], 4096, "cl_rms.o",
                      weights_then_rows(w, r, lambda lk: [two_buf_out(0, o, lk['o_prod'], lk['o_cons'])]), locks_in_out)
            connect_dma(IT[4], t, 0, 0)
            connect_dma(t, IT[4], 0, 0)

            # residual out: rows [down|h1] -> out rows
            t = CT[1][4]
            r = [aie.buffer(t.tile, v2D, name = f"rout_r{i}") for i in range(2)]
            o = [aie.buffer(t.tile, vD, name = f"rout_o{i}") for i in range(2)]
            S2MM = aie.DMAChannelDir.S2MM
            core_tile(t, mctx.cl_res_out, [r[0], r[1], o[0], o[1]], 4096, "cl_rms.o",
                      lambda lk: [(S2MM, 0, [(bb, 0, None, lk['r_prod'], lk['r_cons']) for bb in r]),
                                  two_buf_out(0, o, lk['o_prod'], lk['o_cons'])],
                      [('r_prod', 2), ('r_cons', 0), ('o_prod', 2), ('o_cons', 0)])
            connect_dma(IT[4], t, 1, 0)
            connect_dma(t, IT[4], 0, 1)

            # GLU: slices [up|gate] -> act(gate) * up
            t = CT[0][5]
            gi = [aie.buffer(t.tile, vGi, name = f"glu_i{i}") for i in range(2)]
            go = [aie.buffer(t.tile, vGo, name = f"glu_o{i}") for i in range(2)]
            core_tile(t, mctx.cl_glu, [go[0], go[1], gi[0], gi[1]], 1024, "cl_glu.o",
                      lambda lk: [(S2MM, 0, [(bb, 0, None, lk['r_prod'], lk['r_cons']) for bb in gi]),
                                  two_buf_out(0, go, lk['o_prod'], lk['o_cons'])],
                      [('r_prod', 2), ('r_cons', 0), ('o_prod', 2), ('o_cons', 0)])
            connect_dma(IT[5], t, 0, 0, pkt_id = PKT_GLU if (ATTN and KV_SPLIT) else -1)
            connect_dma(t, IT[5], 0, 0)

        print(ctx.module)


if __name__ == '__main__':
    check_layer_top()
