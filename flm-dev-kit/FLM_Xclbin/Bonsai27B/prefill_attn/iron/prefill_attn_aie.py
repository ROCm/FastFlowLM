# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""IRON design for Ternary Bonsai 2.5 27B causal flash attention (head_dim=256, T=256, 24 Q / 4 KV heads).

Single xclbin (`prefill_attn.xclbin`) serves every cached window tier L via per-tier TXN instruction streams.
"""

from __future__ import annotations

import os
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.arith import index_cast
from aie.extras import types as MLIR_T
from aie.iron import GlobalBuffer, Kernel, LocalBuffer, ObjectFifo, Program, Runtime, Worker, WorkerRuntimeBarrier
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.iron.placers import SequentialPlacer
from aie.helpers.taplib import TensorAccessPattern

T = 256
TQ = 16
LKP = 64
DC = 32
HD = 256
HALF = HD // 2
NDCH = HD // DC
HCH = HALF // DC
REC = 64
N_GROUPS = 2
GROUP_COLS = 4
N_ROWS = 4
CORES = GROUP_COLS * N_ROWS
Q_BLOCKS = T // LKP
HEADS = 24
KV_HEADS = 4
KV_LD = 2 * KV_HEADS * HD  # 2048 bf16 = 4096 B per KV row
RTP_PASSES, RTP_CHUNKS = 0, 1
RTP_LEN = 8
ST_LEN = 2 * TQ * 8 + 16


def _block_dims(rows, cols, blk=8):
    return [(cols // blk, blk), (rows // blk, blk * cols), (blk, cols), (blk, 1)]


def build_mlir(window_l: int, max_rows: int = 262144):
    assert window_l > 0 and window_l % 256 == 0 and window_l <= max_rows
    hpg = HEADS // N_GROUPS               # 12
    queries_per_kv = HEADS // KV_HEADS    # 6
    qw = HEADS * HD                       # 6144
    qh_elems = (REC + T) * HD             # 320 * 256 = 81920
    n_chunks = window_l // LKP

    blk_ty = np.ndarray[(LKP, HALF), np.dtype[bfloat16]]
    elem_ty = np.ndarray[(LKP, DC), np.dtype[bfloat16]]
    q_ty = np.ndarray[(NDCH * TQ * DC,), np.dtype[bfloat16]]
    g_ty = np.ndarray[(TQ * LKP,), np.dtype[np.float32]]
    st_ty = np.ndarray[(ST_LEN,), np.dtype[np.float32]]
    o_l1_ty = np.ndarray[(TQ * HD,), np.dtype[np.float32]]
    o_l2_ty = np.ndarray[(N_ROWS * TQ * HD,), np.dtype[np.float32]]
    rtp_ty = np.ndarray[(RTP_LEN,), np.dtype[np.int32]]

    obj = "attn_fa256.o"
    k_meta = Kernel("af_meta", obj, [elem_ty, st_ty])
    k_cap = Kernel("af_capture", obj, [elem_ty, q_ty, np.int32, np.int32])
    k_init = Kernel("af_init", obj, [o_l1_ty, st_ty])
    k_qk = Kernel("af_qk", obj, [q_ty, elem_ty, g_ty, st_ty, np.int32, np.int32, np.int32])
    k_sm = Kernel("af_sm", obj, [g_ty, st_ty, o_l1_ty, np.int32, np.int32])
    k_pv = Kernel("af_pv", obj, [g_ty, elem_ty, o_l1_ty, st_ty, np.int32])
    k_fin = Kernel("af_fin", obj, [o_l1_ty, st_ty])

    def core_tile(g, i):
        return Tile(g * GROUP_COLS + i // N_ROWS, 2 + i % N_ROWS)

    a_l3l2, b_l3l2, a_l1, b_l1 = [], [], [], []
    for g in range(N_GROUPS):
        fa = ObjectFifo(blk_ty, name=f"A_L3L2_{g}", depth=2)
        fb = ObjectFifo(blk_ty, name=f"B_L3L2_{g}", depth=2)
        a_l3l2.append(fa)
        b_l3l2.append(fb)
        a2 = fa.cons().forward(
            placement=Tile(g * GROUP_COLS, 1),
            obj_type=elem_ty,
            depth=2,
            name=f"A_L2L1_{g}",
            dims_to_stream=_block_dims(LKP, HALF),
        )
        b2 = fb.cons().forward(
            placement=Tile(g * GROUP_COLS + 1, 1),
            obj_type=elem_ty,
            depth=2,
            name=f"B_L2L1_{g}",
            dims_to_stream=_block_dims(LKP, HALF),
        )
        a_l1.append([a2.cons(depth=3) for _ in range(CORES)])
        b_l1.append([b2.cons(depth=3) for _ in range(CORES)])

    out_dims = [(TQ, 8), (HD // 8, TQ * 8), (8, 1)]
    o_l2l3, o_l1 = [], {}
    for c in range(N_GROUPS * GROUP_COLS):
        f = ObjectFifo(o_l2_ty, name=f"O_L2L3_{c}", depth=2, dims_to_stream=out_dims)
        o_l2l3.append(f)
        parts = f.prod().join(
            [r * TQ * HD for r in range(N_ROWS)],
            placement=Tile(c, 1),
            obj_types=[o_l1_ty] * N_ROWS,
            names=[f"O_L1L2_{c}_{r}" for r in range(N_ROWS)],
            depths=[1] * N_ROWS,
        )
        for r in range(N_ROWS):
            o_l1[(c, r)] = parts[r]

    rtp_bufs, barriers = {}, {}

    def make_core_fn(i):
        tok0 = i * TQ

        def core_fn(a_in, b_in, o_out, meta, cap, init, qk, sm, pv, fin, my_rtp, barrier):
            q_buf = LocalBuffer(q_ty)
            g_buf = LocalBuffer(g_ty)
            st = LocalBuffer(st_ty)
            barrier.wait_for_value(1)
            n_pass = my_rtp[RTP_PASSES]
            n_ch = my_rtp[RTP_CHUNKS]
            for _ in range_(n_pass):
                o = o_out.acquire(1)
                for d in range(HCH):
                    for f in (a_in, b_in):
                        e = f.acquire(1)
                        if d == 0 and f is a_in:
                            meta(e, st)
                        f.release(1)
                for b in range(Q_BLOCKS):
                    for d in range(HCH):
                        for h, f in enumerate((a_in, b_in)):
                            e = f.acquire(1)
                            if b == i // 4:
                                cap(e, q_buf, h * HCH + d, i % 4)
                            f.release(1)
                init(o, st)
                for c in range_(n_ch):
                    c_i32 = index_cast(MLIR_T.i32(), c)
                    for d in range(HCH):
                        for h, f in enumerate((a_in, b_in)):
                            k = f.acquire(1)
                            qk(q_buf, k, g_buf, st, h * HCH + d, tok0, c_i32)
                            f.release(1)
                    sm(g_buf, st, o, tok0, c_i32)
                    for d in range(HCH):
                        for h, f in enumerate((a_in, b_in)):
                            v = f.acquire(1)
                            pv(g_buf, v, o, st, h * HCH + d)
                            f.release(1)
                fin(o, st)
                o_out.release(1)
            barrier.release_with_value(1)

        return core_fn

    workers = []
    for g in range(N_GROUPS):
        for i in range(CORES):
            t = core_tile(g, i)
            c, r = t.col, t.row - 2
            rtp_bufs[(g, i)] = GlobalBuffer(
                rtp_ty,
                initial_value=np.zeros(RTP_LEN, dtype=np.int32),
                name=f"rtp_{g}_{i}",
                use_write_rtp=True,
            )
            barriers[(g, i)] = WorkerRuntimeBarrier()
            workers.append(
                Worker(
                    make_core_fn(i),
                    fn_args=[
                        a_l1[g][i],
                        b_l1[g][i],
                        o_l1[(c, r)].prod(),
                        k_meta,
                        k_cap,
                        k_init,
                        k_qk,
                        k_sm,
                        k_pv,
                        k_fin,
                        rtp_bufs[(g, i)],
                        barriers[(g, i)],
                    ],
                    placement=t,
                    stack_size=0x1000,
                )
            )

    q_total = HEADS * qh_elems
    kv_total = max_rows * KV_LD
    o_total = T * qw
    q_io_ty = np.ndarray[(q_total,), np.dtype[bfloat16]]
    kv_io_ty = np.ndarray[(kv_total,), np.dtype[bfloat16]]
    o_io_ty = np.ndarray[(o_total,), np.dtype[np.float32]]

    def write_all_rtps(bufs, passes_val, chunks_val):
        for buf in bufs.values():
            buf[RTP_PASSES] = passes_val
            buf[RTP_CHUNKS] = chunks_val

    rt = Runtime()
    with rt.sequence(q_io_ty, kv_io_ty, o_io_ty) as (q_in, kv_in, o_out):
        rt.start(*workers)
        rt.inline_ops(write_all_rtps, [rtp_bufs, hpg, n_chunks])
        for b in barriers.values():
            rt.set_barrier(b, 1)
        for k in range(hpg):
            tq = rt.task_group()
            for g in range(N_GROUPS):
                for half, fifos, col_off in ((0, a_l3l2, 0), (1, b_l3l2, 1)):
                    tap = TensorAccessPattern(
                        (1, q_total),
                        (g * hpg + k) * qh_elems + half * HALF,
                        [1, 1, REC + T, HALF],
                        [0, 0, HD, 1],
                    )
                    rt.fill(fifos[g].prod(), q_in, tap=tap, task_group=tq, placement=Tile(g * GROUP_COLS + col_off, 0))
            pending = []
            for chunk0 in range(0, n_chunks, 64):
                count = min(64, n_chunks - chunk0)
                ts = rt.task_group()
                for g in range(N_GROUPS):
                    kv_head = (g * hpg + k) // queries_per_kv
                    for half, fifos, col_off in ((0, a_l3l2, 0), (1, b_l3l2, 1)):
                        tap = TensorAccessPattern(
                            (1, kv_total),
                            chunk0 * LKP * KV_LD + kv_head * HD + half * HALF,
                            [count, 2, LKP, HALF],
                            [LKP * KV_LD, KV_HEADS * HD, KV_LD, 1],
                        )
                        rt.fill(
                            fifos[g].prod(),
                            kv_in,
                            tap=tap,
                            task_group=ts,
                            wait=True,
                            placement=Tile(g * GROUP_COLS + col_off, 0),
                        )
                pending.append(ts)
                if len(pending) == 2:
                    rt.finish_task_group(pending.pop(0))
                    if tq is not None:
                        rt.finish_task_group(tq)
                        tq = None
            td = rt.task_group()
            for g in range(N_GROUPS):
                h = g * hpg + k
                for cc in range(GROUP_COLS):
                    col = g * GROUP_COLS + cc
                    row0 = cc * N_ROWS * TQ
                    tap = TensorAccessPattern(
                        (1, o_total),
                        row0 * qw + h * HD,
                        [1, 1, N_ROWS * TQ, HD],
                        [0, 0, qw, 1],
                    )
                    rt.drain(o_l2l3[col].cons(), o_out, tap=tap, task_group=td, wait=True, placement=Tile(col, 0))
            for ts in pending:
                rt.finish_task_group(ts)
            if tq is not None:
                rt.finish_task_group(tq)
            rt.finish_task_group(td)

    return Program(NPU2(), rt).resolve_program(SequentialPlacer())


def main():
    window_l = int(os.environ.get("AF_L", sys.argv[1] if len(sys.argv) > 1 else 1024))
    max_rows = int(os.environ.get("AF_MAX_ROWS", sys.argv[2] if len(sys.argv) > 2 else 262144))
    print(build_mlir(window_l, max_rows))


if __name__ == "__main__":
    main()
